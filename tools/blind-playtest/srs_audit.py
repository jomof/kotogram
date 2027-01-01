#!/usr/bin/env python3
"""Hidden D46 harness SRS-delta logger, #2004 taught/placed tracker, and 5 mechanical anomaly detectors."""

from __future__ import annotations

import json
import os
from typing import Any

from safety import check_safe_state_db
from turn_reward import ProjectionResult

POSITIVE_EVIDENCE = {
    "unaided_correct",
    "vocab_standalone_recall",
    "implicit_hard",
    "implicit_good",
}
ERROR_EVIDENCE = {
    "unaided_error",
    "vocab_standalone_error",
}
EXPOSED_EVIDENCE = {
    "exposed_only",
    "vocab_standalone_exposed",
}
PLACEMENT_CREDIT_TIERS = {
    "placement_direct_pass",
    "placement_dag_credit",
    "placement_stratum_credit",
    "placement_vocab_pass",
}

STARTER_LPs: tuple[str, ...] = ("sym.lp.bootstrap",)


def extract_taught_or_placed_lps_from_redb(
    db_path: str,
    profile_id: str | None = None,
) -> dict[str, Any]:
    """Read-only scan of an isolated `.redb` file to recover previously taught/placed LPs.

    Refuses live `sidecar_data` paths via `check_safe_state_db`.
    """
    safe_db = check_safe_state_db(db_path)
    if not os.path.isfile(safe_db):
        return {
            "taught_or_placed_lps": [],
            "placed_lps": [],
            "vocab_lps": [],
            "events_scanned": 0,
        }

    with open(safe_db, "rb") as fh:
        data = fh.read()

    decoder = json.JSONDecoder()
    events: list[dict[str, Any]] = []
    seen_seqs: set[int] = set()
    needle = b'{"seq":'
    pos = 0
    while True:
        idx = data.find(needle, pos)
        if idx == -1:
            break
        pos = idx + len(needle)
        chunk = data[idx : idx + 262144].decode("utf-8", errors="ignore")
        try:
            obj, _ = decoder.raw_decode(chunk)
        except Exception:
            continue
        if not isinstance(obj, dict) or "seq" not in obj or "payload" not in obj:
            continue
        if profile_id and obj.get("profile_id") != profile_id:
            continue
        seq = obj.get("seq")
        if isinstance(seq, int):
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
        events.append(obj)

    events.sort(key=lambda e: int(e.get("seq", 0)))

    taught_or_placed: set[str] = set()
    placed_lps: set[str] = set()
    vocab_lps: set[str] = set()

    pending_targets: list[str] = []
    pending_in_teach = False
    pending_had_progress = False

    for ev in events:
        payload = ev.get("payload") or {}
        ptype = payload.get("type")
        if ptype == "prompt_assigned":
            pending_targets = [
                lp for lp in (payload.get("target_lp_ids") or []) if isinstance(lp, str) and lp
            ]
            pending_in_teach = False
            pending_had_progress = False
        elif ptype in ("attempt_applied", "hint_issued", "attempt_submitted"):
            pending_had_progress = True
            if ptype == "attempt_submitted" and payload.get("completed"):
                for lp in pending_targets:
                    taught_or_placed.add(lp)
                pending_targets = []
        elif ptype == "prompt_given_up":
            if not pending_in_teach or pending_had_progress:
                for lp in pending_targets:
                    taught_or_placed.add(lp)
            pending_targets = []
        elif ptype == "feedback_submitted":
            if payload.get("kind") == "unseen_alt_challenge":
                pending_targets = []
        elif ptype == "preview_command":
            action = payload.get("action")
            arg = payload.get("argument")
            if action == "core_deal" and arg == "teach":
                pending_in_teach = True
            elif action == "placement:turn_recorded" and isinstance(arg, str):
                try:
                    rec = json.loads(arg)
                    if rec.get("outcome") in ("PlacementDirectPass", "PlacementVocabPass"):
                        lp = rec.get("lp_id")
                        if isinstance(lp, str) and lp:
                            placed_lps.add(lp)
                            taught_or_placed.add(lp)
                except Exception:
                    pass
            elif action == "placement:completed" and isinstance(arg, str):
                try:
                    comp = json.loads(arg)
                    for item in comp.get("items") or []:
                        tier = str(item.get("tier") or "")
                        lp = item.get("lp_id")
                        if tier in PLACEMENT_CREDIT_TIERS and isinstance(lp, str) and lp:
                            placed_lps.add(lp)
                            taught_or_placed.add(lp)
                except Exception:
                    pass
            elif action == "vocab:graded" and isinstance(arg, str):
                try:
                    vg = json.loads(arg)
                    lp = vg.get("lp_id")
                    if vg.get("completed") and not vg.get("abstained") and isinstance(lp, str) and lp:
                        vocab_lps.add(lp)
                        taught_or_placed.add(lp)
                except Exception:
                    pass

    return {
        "taught_or_placed_lps": sorted(taught_or_placed),
        "placed_lps": sorted(placed_lps),
        "vocab_lps": sorted(vocab_lps),
        "events_scanned": len(events),
    }


def detect_clean_accept_unexpected_lapse(
    turn_ctx: dict[str, Any],
    last_question: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """1. Clean current-turn accept with no visible rejection/warning yet lapse recorded."""
    if not isinstance(last_question, dict):
        return []
    if not turn_ctx.get("clean_accept_this_turn"):
        return []
    if turn_ctx.get("had_rejection_or_warning") or turn_ctx.get("had_hint"):
        return []

    hits: list[dict[str, Any]] = []
    for item in last_question.get("affected_lps") or []:
        if not isinstance(item, dict):
            continue
        ev = str(item.get("evidence") or "")
        rating = item.get("srs_rating")
        direction = str(item.get("direction") or "")
        if ev in ERROR_EVIDENCE or rating == "again" or direction == "down":
            hits.append(
                {
                    "detector": "clean_accept_unexpected_lapse",
                    "severity": "high",
                    "lp_id": item.get("lp_id"),
                    "role": item.get("role"),
                    "evidence": ev,
                    "srs_rating": rating,
                    "direction": direction,
                    "outcome": last_question.get("outcome"),
                }
            )
    return hits


def detect_omitted_subject_or_alt_penalized_support(
    turn_ctx: dict[str, Any],
    last_question: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """2. Full-credit alternate / omitted-subject completion penalizing a supporting item."""
    if not isinstance(last_question, dict):
        return []
    outcome = str(last_question.get("outcome") or "")
    credit_bps = int(last_question.get("credit_bps") or 0)
    feedback_code = str(turn_ctx.get("last_feedback_code") or "")
    is_full_credit_completion = (
        outcome == "clean_one_shot"
        or credit_bps >= 10_000
        or feedback_code == "ACCEPTED_OFF_TARGET"
    )
    if not is_full_credit_completion:
        return []

    hits: list[dict[str, Any]] = []
    for item in last_question.get("affected_lps") or []:
        if not isinstance(item, dict) or item.get("role") != "support":
            continue
        ev = str(item.get("evidence") or "")
        rating = item.get("srs_rating")
        direction = str(item.get("direction") or "")
        s_delta = item.get("stability_delta_days")
        s_before = item.get("stability_days_before")
        s_after = item.get("stability_days_after")
        stab_drop = (
            (isinstance(s_delta, (int, float)) and s_delta < -1e-6)
            or (
                isinstance(s_before, (int, float))
                and isinstance(s_after, (int, float))
                and s_after < s_before - 1e-6
            )
        )
        if ev in ERROR_EVIDENCE or rating == "again" or direction == "down" or stab_drop:
            hits.append(
                {
                    "detector": "omitted_subject_or_alt_penalized_support",
                    "severity": "high",
                    "lp_id": item.get("lp_id"),
                    "feedback_code": feedback_code,
                    "credit_bps": credit_bps,
                    "evidence": ev,
                    "srs_rating": rating,
                    "direction": direction,
                    "stability_delta_days": s_delta,
                }
            )
    return hits


def detect_exposed_only_mutated_srs(
    last_question: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """3. Any `exposed_only` item mutating `stability` or `difficulty`."""
    if not isinstance(last_question, dict):
        return []
    hits: list[dict[str, Any]] = []
    for item in last_question.get("affected_lps") or []:
        if not isinstance(item, dict):
            continue
        ev = str(item.get("evidence") or "")
        if ev not in EXPOSED_EVIDENCE:
            continue
        s_b = item.get("stability_days_before")
        s_a = item.get("stability_days_after")
        s_d = item.get("stability_delta_days")
        d_b = item.get("difficulty_before")
        d_a = item.get("difficulty_after")
        direction = str(item.get("direction") or "flat")

        stab_changed = (
            (s_b is None and s_a is not None)
            or (
                isinstance(s_b, (int, float))
                and isinstance(s_a, (int, float))
                and abs(s_a - s_b) > 1e-9
            )
            or (isinstance(s_d, (int, float)) and abs(s_d) > 1e-9)
        )
        diff_changed = (d_b is None and d_a is not None) or (
            isinstance(d_b, (int, float))
            and isinstance(d_a, (int, float))
            and abs(d_a - d_b) > 1e-9
        )
        if stab_changed or diff_changed or direction != "flat":
            hits.append(
                {
                    "detector": "exposed_only_mutated_srs",
                    "severity": "high",
                    "lp_id": item.get("lp_id"),
                    "evidence": ev,
                    "direction": direction,
                    "stability_days_before": s_b,
                    "stability_days_after": s_a,
                    "difficulty_before": d_b,
                    "difficulty_after": d_a,
                }
            )
    return hits


def detect_stability_direction_mismatch(
    last_question: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """4. Stability moving opposite to recorded evidence."""
    if not isinstance(last_question, dict):
        return []
    hits: list[dict[str, Any]] = []
    for item in last_question.get("affected_lps") or []:
        if not isinstance(item, dict):
            continue
        ev = str(item.get("evidence") or "")
        rating = item.get("srs_rating")
        direction = str(item.get("direction") or "flat")
        s_b = item.get("stability_days_before")
        s_a = item.get("stability_days_after")
        s_d = item.get("stability_delta_days")

        grew = (
            direction == "up"
            or (isinstance(s_d, (int, float)) and s_d > 1e-6)
            or (
                isinstance(s_b, (int, float))
                and isinstance(s_a, (int, float))
                and s_a > s_b + 1e-6
            )
        )
        shrank = (
            direction == "down"
            or (isinstance(s_d, (int, float)) and s_d < -1e-6)
            or (
                isinstance(s_b, (int, float))
                and isinstance(s_a, (int, float))
                and s_a < s_b - 1e-6
            )
        )

        is_pos = ev in POSITIVE_EVIDENCE or rating in ("hard", "good")
        is_err = ev in ERROR_EVIDENCE or rating == "again"

        if is_pos and shrank:
            hits.append(
                {
                    "detector": "stability_direction_mismatch",
                    "severity": "high",
                    "lp_id": item.get("lp_id"),
                    "evidence": ev,
                    "srs_rating": rating,
                    "direction": direction,
                    "stability_days_before": s_b,
                    "stability_days_after": s_a,
                    "expected": "non-decreasing",
                }
            )
        elif is_err and grew:
            hits.append(
                {
                    "detector": "stability_direction_mismatch",
                    "severity": "high",
                    "lp_id": item.get("lp_id"),
                    "evidence": ev,
                    "srs_rating": rating,
                    "direction": direction,
                    "stability_days_before": s_b,
                    "stability_days_after": s_a,
                    "expected": "non-increasing",
                }
            )
    return hits


def _load_canonical_support_by_prompt(pack_path: str | None) -> dict[str, set[str]]:
    if not pack_path or not os.path.isfile(pack_path):
        return {}
    try:
        with open(pack_path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except Exception:
        return {}
    out: dict[str, set[str]] = {}
    for item in doc.get("items") or []:
        if not isinstance(item, dict):
            continue
        pid = item.get("id")
        if isinstance(pid, str) and pid:
            out[pid] = {
                str(lp) for lp in (item.get("support_lps") or []) if isinstance(lp, str) and lp
            }
    return out


def detect_review_before_lesson(
    turn_ctx: dict[str, Any],
    last_question: dict[str, Any] | None,
    taught_or_placed_lps: set[str],
    canonical_support_lps: set[str] | None = None,
) -> list[dict[str, Any]]:
    """5. #2004: Flag review sentence (target + supporting) or standalone vocab quiz for untaught LPs."""
    if turn_ctx.get("is_placement"):
        return []
    origin_deal_mode = str(turn_ctx.get("origin_deal_mode") or "")
    activity_channel = str(
        (last_question or {}).get("activity_channel")
        or turn_ctx.get("activity_channel")
        or ""
    )
    if origin_deal_mode == "teach":
        return []

    is_vocab = activity_channel == "vocab_standalone"
    is_review_sentence = origin_deal_mode == "review" and not is_vocab
    if not (is_vocab or is_review_sentence):
        return []

    if canonical_support_lps is None:
        raw_support = turn_ctx.get("canonical_support_lps")
        if isinstance(raw_support, (set, list, tuple)):
            canonical_support_lps = {str(lp) for lp in raw_support if isinstance(lp, str) and lp}

    hits: list[dict[str, Any]] = []
    if isinstance(last_question, dict) and (last_question.get("affected_lps") or []):
        for item in last_question.get("affected_lps") or []:
            if not isinstance(item, dict):
                continue
            lp_id = str(item.get("lp_id") or "")
            if not lp_id:
                continue
            role = str(item.get("role") or "")
            if lp_id in taught_or_placed_lps:
                continue
            if role == "target":
                hits.append(
                    {
                        "detector": "review_before_lesson",
                        "severity": "high",
                        "subkind": "untaught_vocab_target" if is_vocab else "untaught_review_target",
                        "lp_id": lp_id,
                        "role": role,
                        "activity_channel": activity_channel,
                        "origin_deal_mode": origin_deal_mode,
                    }
                )
            elif is_review_sentence and role == "support":
                evidence = str(item.get("evidence") or "")
                if (
                    evidence == "exposed_only"
                    and canonical_support_lps is not None
                    and lp_id not in canonical_support_lps
                ):
                    continue
                hits.append(
                    {
                        "detector": "review_before_lesson",
                        "severity": "medium",
                        "subkind": "untaught_review_support",
                        "lp_id": lp_id,
                        "role": role,
                        "activity_channel": activity_channel,
                        "origin_deal_mode": origin_deal_mode,
                    }
                )
    else:
        active_lp = str(turn_ctx.get("active_lp_id") or "")
        if active_lp and active_lp not in taught_or_placed_lps:
            hits.append(
                {
                    "detector": "review_before_lesson",
                    "severity": "high",
                    "subkind": "untaught_vocab_target" if is_vocab else "untaught_review_target",
                    "lp_id": active_lp,
                    "role": "target",
                    "activity_channel": activity_channel,
                    "origin_deal_mode": origin_deal_mode,
                }
            )
    return hits


class HiddenSrsAudit:
    """Manages hidden `harness_audit_state.json`, `srs-deltas.jsonl`, and `anomalies.jsonl`."""

    def __init__(
        self,
        rail: str,
        state_dir: str,
        state_db: str,
        profile_id: str,
        pack_path: str | None = None,
    ) -> None:
        self.rail = rail
        self.state_dir = os.path.realpath(state_dir)
        self.state_db = check_safe_state_db(state_db)
        self.profile_id = profile_id
        self.canonical_support_by_prompt = _load_canonical_support_by_prompt(pack_path)

        os.makedirs(self.state_dir, exist_ok=True)
        self.audit_state_path = os.path.join(self.state_dir, "harness_audit_state.json")
        self.deltas_path = os.path.join(self.state_dir, "srs-deltas.jsonl")
        self.anomalies_path = os.path.join(self.state_dir, "anomalies.jsonl")
        self.state = self._load_state()
        self._bootstrap_baseline()

    def _load_state(self) -> dict[str, Any]:
        if os.path.isfile(self.audit_state_path):
            with open(self.audit_state_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            data.setdefault("taught_or_placed_lps", [])
            data.setdefault("active_turn", None)
            data.setdefault("baseline_loaded", False)
            return data
        return {
            "rail": self.rail,
            "taught_or_placed_lps": sorted(STARTER_LPs),
            "baseline_loaded": False,
            "active_turn": None,
        }

    def _save_state(self) -> None:
        tmp = f"{self.audit_state_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, self.audit_state_path)

    def _bootstrap_baseline(self) -> None:
        changed = False
        known = set(self.state.get("taught_or_placed_lps") or [])
        for lp in STARTER_LPs:
            if lp not in known:
                known.add(lp)
                changed = True

        scout_init_path = os.path.join(self.state_dir, "scout_init.json")
        if os.path.isfile(scout_init_path):
            with open(scout_init_path, "r", encoding="utf-8") as fh:
                scout_meta = json.load(fh)
            for lp in scout_meta.get("baseline_lps") or []:
                if isinstance(lp, str) and lp and lp not in known:
                    known.add(lp)
                    changed = True

        if not self.state.get("baseline_loaded") and os.path.isfile(self.state_db):
            scanned = extract_taught_or_placed_lps_from_redb(
                self.state_db, profile_id=self.profile_id
            )
            for lp in scanned.get("taught_or_placed_lps") or []:
                if lp not in known:
                    known.add(lp)
                    changed = True
            self.state["baseline_loaded"] = True
            changed = True

        if changed:
            self.state["taught_or_placed_lps"] = sorted(known)
            self._save_state()

    def taught_set(self) -> set[str]:
        return set(self.state.get("taught_or_placed_lps") or [])

    def add_taught_or_placed(self, lp_ids: list[str]) -> None:
        known = self.taught_set()
        added = False
        for lp in lp_ids:
            if isinstance(lp, str) and lp and lp not in known:
                known.add(lp)
                added = True
        if added:
            self.state["taught_or_placed_lps"] = sorted(known)
            self._save_state()

    def _append_jsonl(self, path: str, row: dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def on_card_dealt(
        self,
        turn_id: str | None,
        inspector: dict[str, Any] | None,
        is_placement: bool,
        now_ms: int,
        sim_day: int,
    ) -> None:
        sel = (inspector or {}).get("selection") or {}
        active_lp = sel.get("active_lp_id")
        prompt_id = sel.get("active_prompt_id")
        deal_mode = sel.get("deal_mode")
        activity_channel = sel.get("activity_channel")

        existing = self.state.get("active_turn")
        if isinstance(existing, dict) and turn_id and existing.get("turn_id") == turn_id:
            if active_lp and not existing.get("active_lp_id"):
                existing["active_lp_id"] = active_lp
            if prompt_id and not existing.get("prompt_id"):
                existing["prompt_id"] = prompt_id
            self._save_state()
            return

        ctx = {
            "turn_id": turn_id,
            "prompt_id": prompt_id,
            "active_lp_id": active_lp,
            "origin_deal_mode": "placement" if is_placement else deal_mode,
            "activity_channel": activity_channel,
            "is_placement": bool(is_placement),
            "had_rejection_or_warning": False,
            "had_hint": False,
            "clean_accept_this_turn": False,
            "last_feedback_code": None,
            "flagged_on_deal_lp": None,
        }

        # Flag review_before_lesson immediately at deal time if target LP is untaught
        if not is_placement and (deal_mode == "review" or activity_channel == "vocab_standalone"):
            if active_lp and active_lp not in self.taught_set():
                ctx["flagged_on_deal_lp"] = active_lp
                self._append_jsonl(
                    self.anomalies_path,
                    {
                        "ts_virtual_ms": now_ms,
                        "sim_day": sim_day,
                        "rail": self.rail,
                        "turn_id": turn_id,
                        "prompt_id": prompt_id,
                        "detector": "review_before_lesson",
                        "severity": "high",
                        "subkind": (
                            "untaught_vocab_on_deal"
                            if activity_channel == "vocab_standalone"
                            else "untaught_review_on_deal"
                        ),
                        "lp_id": active_lp,
                        "deal_mode": deal_mode,
                        "activity_channel": activity_channel,
                    },
                )
        self.state["active_turn"] = ctx
        self._save_state()

    def on_teach_next(self) -> None:
        ctx = self.state.get("active_turn")
        if isinstance(ctx, dict) and ctx.get("active_lp_id"):
            self.add_taught_or_placed([str(ctx["active_lp_id"])])

    def on_attempt_open(self, res: dict[str, Any]) -> None:
        ctx = self.state.get("active_turn")
        if not isinstance(ctx, dict):
            return
        accepted = bool(res.get("accepted", False))
        fb = res.get("feedback_code")
        ctx["last_feedback_code"] = fb
        if (
            not accepted
            or res.get("near_miss_hint")
            or res.get("confusable_near_miss")
            or res.get("off_target")
        ):
            ctx["had_rejection_or_warning"] = True
        self._save_state()

    def on_hint(self) -> None:
        ctx = self.state.get("active_turn")
        if not isinstance(ctx, dict):
            return
        ctx["had_hint"] = True
        self._save_state()

    def on_card_abstained(self) -> None:
        self.state["active_turn"] = None
        self._save_state()

    def on_card_settled(
        self,
        inspector: dict[str, Any] | None,
        proj: ProjectionResult,
        closed_prompt_id: str | None,
        turn_id: str | None,
        clean_accept_this_turn: bool,
        last_feedback_code: str | None,
        placement_completed: bool,
        now_ms: int,
        sim_day: int,
    ) -> list[dict[str, Any]]:
        ctx = self.state.get("active_turn")
        if not isinstance(ctx, dict):
            ctx = {
                "turn_id": turn_id,
                "prompt_id": closed_prompt_id,
                "active_lp_id": None,
                "origin_deal_mode": None,
                "activity_channel": None,
                "is_placement": False,
                "had_rejection_or_warning": False,
                "had_hint": False,
            }
        ctx["clean_accept_this_turn"] = bool(clean_accept_this_turn)
        ctx["last_feedback_code"] = last_feedback_code

        last_q = (inspector or {}).get("last_question")
        if isinstance(last_q, dict) and last_q.get("side_effects"):
            if any(str(se) == "Placement turn" for se in last_q.get("side_effects") or []):
                ctx["is_placement"] = True

        # Check #2004 BEFORE adding current teach/placement LPs? Wait:
        # - For `teach` cards (`origin_deal_mode == "teach"`), detect_review_before_lesson returns [].
        # - For `review` / `vocab_standalone`, check against LPs taught BEFORE this turn!
        anomalies: list[dict[str, Any]] = []
        anomalies.extend(proj.anomalies)
        anomalies.extend(detect_clean_accept_unexpected_lapse(ctx, last_q))
        anomalies.extend(detect_omitted_subject_or_alt_penalized_support(ctx, last_q))
        anomalies.extend(detect_exposed_only_mutated_srs(last_q))
        anomalies.extend(detect_stability_direction_mismatch(last_q))
        prompt_id = (last_q or {}).get("prompt_id") or closed_prompt_id or ctx.get("prompt_id")
        canonical_support_lps = (
            self.canonical_support_by_prompt.get(str(prompt_id)) if prompt_id else None
        )
        rbl_hits = detect_review_before_lesson(
            ctx,
            last_q,
            self.taught_set(),
            canonical_support_lps=canonical_support_lps,
        )
        flagged_deal_lp = ctx.get("flagged_on_deal_lp")
        for hit in rbl_hits:
            if (
                flagged_deal_lp
                and hit.get("role") == "target"
                and hit.get("lp_id") == flagged_deal_lp
            ):
                continue
            anomalies.append(hit)

        # Update taught_or_placed_lps AFTER #2004 check
        new_lps: list[str] = []
        if ctx.get("origin_deal_mode") == "teach":
            if ctx.get("active_lp_id"):
                new_lps.append(str(ctx["active_lp_id"]))
            if isinstance(last_q, dict) and last_q.get("outcome") != "given_up":
                for item in last_q.get("affected_lps") or []:
                    if isinstance(item, dict) and item.get("role") == "target" and item.get("lp_id"):
                        new_lps.append(str(item["lp_id"]))
        elif ctx.get("is_placement") and isinstance(last_q, dict):
            for item in last_q.get("affected_lps") or []:
                if isinstance(item, dict) and item.get("evidence") in (
                    "unaided_correct",
                    "vocab_standalone_recall",
                ):
                    if item.get("lp_id"):
                        new_lps.append(str(item["lp_id"]))

        if placement_completed and os.path.isfile(self.state_db):
            scanned = extract_taught_or_placed_lps_from_redb(
                self.state_db, profile_id=self.profile_id
            )
            new_lps.extend(scanned.get("placed_lps") or [])

        if new_lps:
            self.add_taught_or_placed(new_lps)

        # Log full hidden SRS delta record
        delta_row = {
            "ts_virtual_ms": now_ms,
            "sim_day": sim_day,
            "rail": self.rail,
            "turn_id": turn_id,
            "prompt_id": (last_q or {}).get("prompt_id") or closed_prompt_id,
            "origin_deal_mode": ctx.get("origin_deal_mode"),
            "activity_channel": (last_q or {}).get("activity_channel")
            or ctx.get("activity_channel"),
            "outcome": (last_q or {}).get("outcome"),
            "card": (proj.turn_reward or {}).get("card") if proj.turn_reward else None,
            "is_placement": bool(ctx.get("is_placement")),
            "fallback_used": proj.fallback_used,
            "withheld_count": len(proj.withheld_items),
            "affected_lps": (last_q or {}).get("affected_lps") or [],
            "side_effects": (last_q or {}).get("side_effects") or [],
            "level_before": (last_q or {}).get("level_before"),
            "level_after": (last_q or {}).get("level_after"),
            "turn_reward": proj.turn_reward,
        }
        self._append_jsonl(self.deltas_path, delta_row)

        for anom in anomalies:
            row = {
                "ts_virtual_ms": now_ms,
                "sim_day": sim_day,
                "rail": self.rail,
                "turn_id": turn_id,
                "prompt_id": (last_q or {}).get("prompt_id") or closed_prompt_id,
                **anom,
            }
            self._append_jsonl(self.anomalies_path, row)

        self.state["active_turn"] = None
        self._save_state()
        return anomalies
