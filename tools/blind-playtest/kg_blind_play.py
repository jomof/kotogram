#!/usr/bin/env python3
"""Strictly blind thin CLI wrapper + persistent Unix-socket daemon for D45/D46 playtests.

Supports the 3 locked learner rails (`day1`, `placement`, `scout`):
- Unique Unix socket `/tmp/kg-blind-play-<uid>-<rail>.sock` (or state-dir hashed when overridden).
- Unique state dir `<rails_root>/<rail>/` (`clock_state.json`, `session_state.json`,
  `play-notes.jsonl`, plus hidden harness-only `srs-deltas.jsonl`, `anomalies.jsonl`,
  and `harness_audit_state.json`).
- Unique DB `/usr/local/google/home/jomof/.cache/kotogram-d40-playtest/learner-<rail>.redb`.
- Hardcoded live-learner.redb kill-switch (exits 2 if path resolves inside sidecar_data).
- One persistent `kg rpc --engine core --strict-server --enable-admin-inspector --virtual-clock-ms <MS>`
  child so the hidden harness can build `D46` coarse `turn_reward` and log `srs-deltas.jsonl` /
  `anomalies.jsonl` without EVER exposing raw `admin.srs_inspector` or FSRS data to the player.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from safety import (  # noqa: E402
    DEFAULT_DB_DIR,
    DEFAULT_PLUGIN_PACK,
    LEAK_PATTERNS,
    BlindHarnessError,
    check_safe_state_db,
    resolve_kg_bin,
    safe_write_stderr,
    sanitize_outbound,
    sanitize_text_for_leak,
    validate_rail_name,
)
from srs_audit import HiddenSrsAudit  # noqa: E402
from turn_reward import project_turn_reward  # noqa: E402

MS_PER_DAY = 86_400_000
DEFAULT_INITIAL_MS = 1_700_000_000_000  # 2023-11-14T22:13:20Z (Day 1)
DEFAULT_RAILS_ROOT = os.path.expanduser(
    "~/.gemini/jetski/brain/cc304341-6cc8-47f9-8f34-08f0b90d5258/scratch/llm-playtest/rails"
)


def _sock_stem(rail: str, state_dir: str) -> str:
    default_rail_dir = os.path.realpath(os.path.join(DEFAULT_RAILS_ROOT, rail))
    resolved_dir = os.path.realpath(state_dir)
    if resolved_dir == default_rail_dir:
        return f"kg-blind-play-{os.getuid()}-{rail}"
    digest = hashlib.sha256(resolved_dir.encode("utf-8")).hexdigest()[:8]
    return f"kg-blind-play-{os.getuid()}-{rail}-{digest}"


def socket_path_for(rail: str, state_dir: str) -> str:
    return f"/tmp/{_sock_stem(rail, state_dir)}.sock"


def pid_path_for(rail: str, state_dir: str) -> str:
    return f"/tmp/{_sock_stem(rail, state_dir)}.pid"


def format_duration_human(delta_ms: int | None) -> str | None:
    if delta_ms is None:
        return None
    if delta_ms <= 0:
        return "now"
    secs = delta_ms // 1000
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins, s = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if mins:
        parts.append(f"{mins}m")
    if not parts:
        parts.append(f"{s}s")
    return " ".join(parts)


def sim_day_of(now_ms: int, start_ms: int) -> int:
    return (now_ms // MS_PER_DAY) - (start_ms // MS_PER_DAY) + 1


def utc_iso_of(now_ms: int) -> str:
    return dt.datetime.fromtimestamp(now_ms / 1000.0, tz=dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def allowlist_teaching(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in (
        "explanation",
        "explanation_ruby",
        "example",
        "example_en",
        "example_ja",
        "example_reading",
        "example_ruby",
        "target_surface",
        "target_reading",
        "target_ruby",
        "support",
    ):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    return out


def allowlist_off_target(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("answers", "cue_step", "focus", "message", "hint"):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    return out


def allowlist_placement(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in (
        "active",
        "completed",
        "track",
        "turns_spent",
        "max_turns",
        "reason",
        "grammar_lo",
        "vocab_lo",
        "placed_count",
        "dismissed",
        "dismiss_count",
        "cooldown_until_ms",
    ):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    return out


def compute_time_skip_recommended(
    *,
    is_placement: bool,
    due_lp_count: int,
    vocab_due_count: int,
    daily_new_cap_reached: bool,
) -> bool:
    return (
        not is_placement
        and due_lp_count == 0
        and vocab_due_count == 0
        and daily_new_cap_reached
    )


def allowlist_prompt_card(
    prompt_obj: dict[str, Any],
    envelope: dict[str, Any],
    now_ms: int,
    start_ms: int,
    turn_counter: int,
    include_teaching_if_teach: bool = True,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pacing = envelope.get("pacing") or {}
    next_due_in_ms = pacing.get("next_due_in_ms")
    deal_mode = prompt_obj.get("deal_mode") or envelope.get("deal_mode")
    stage = prompt_obj.get("stage") or envelope.get("stage")
    status = prompt_obj.get("status")
    is_placement = deal_mode == "placement" or stage == "placement"
    cap_reached = bool(pacing.get("daily_new_cap_reached", False))
    if isinstance(summary, dict):
        sched = summary.get("scheduler") or {}
        sum_pacing = summary.get("pacing") or {}
        due_lp_count = int(sched.get("due_lp_count", 0))
        vocab_due_count = int(summary.get("vocab_due_count", sched.get("vocab_due_lp_count", 0)))
        cap_reached = cap_reached or bool(sum_pacing.get("daily_new_cap_reached", False))
        time_skip_recommended = compute_time_skip_recommended(
            is_placement=bool(pacing.get("placement_active", is_placement)),
            due_lp_count=due_lp_count,
            vocab_due_count=vocab_due_count,
            daily_new_cap_reached=cap_reached,
        )
    else:
        time_skip_recommended = False
    out: dict[str, Any] = {
        "sim_day": sim_day_of(now_ms, start_ms),
        "turn_counter": turn_counter,
        "turn_id": prompt_obj.get("turn_id"),
        "status": status,
        "stage": stage,
        "activity_channel": prompt_obj.get("activity_channel") or envelope.get("activity_channel"),
        "deal_mode": deal_mode,
        "reteach": bool(prompt_obj.get("reteach", envelope.get("reteach", False))),
        "prompt_en": prompt_obj.get("prompt") or prompt_obj.get("cue_code") or "",
        "required_register": prompt_obj.get("required_register"),
        "locked_register": prompt_obj.get("locked_register"),
        "band": prompt_obj.get("band"),
        "vocab_quiz_kind": prompt_obj.get("vocab_quiz_kind") or envelope.get("vocab_quiz_kind"),
        "placed_fragments": prompt_obj.get("placed_fragments", []),
        "placed_fragments_ruby": prompt_obj.get("placed_fragments_ruby"),
        "collapsed_partial": prompt_obj.get("collapsed_partial"),
        "more_needed": prompt_obj.get("more_needed"),
        "ready_to_submit": prompt_obj.get("ready_to_submit"),
        "hints_used": prompt_obj.get("hints_used", 0),
        "hints_exhausted": prompt_obj.get("hints_exhausted"),
        "hint_next": prompt_obj.get("hint_next"),
        "hint_cues": prompt_obj.get("hint_cues"),
        "hint_cues_ruby": prompt_obj.get("hint_cues_ruby"),
        "off_target": allowlist_off_target(prompt_obj.get("off_target")),
        "placement_active": bool(pacing.get("placement_active", is_placement)),
        "placement_offer": bool(pacing.get("placement_offer", False)),
        "placement": allowlist_placement(envelope.get("placement")),
        "early_consolidation": bool(pacing.get("early_consolidation", False)),
        "time_skip_recommended": time_skip_recommended,
        "daily_new_cap_reached": cap_reached,
        "new_introduced_today": pacing.get("new_introduced_today"),
        "daily_new_cap": pacing.get("daily_new_cap"),
        "next_due_in_human": format_duration_human(next_due_in_ms),
        "level": envelope.get("level"),
        "level_progress_bps": envelope.get("level_progress_bps"),
        "xp": envelope.get("xp"),
        "xp_to_next_level": envelope.get("xp_to_next_level"),
        "score": envelope.get("score"),
    }
    if not is_placement and include_teaching_if_teach and (deal_mode == "teach" or status == "teaching"):
        teaching = allowlist_teaching(prompt_obj.get("teaching"))
        if teaching is not None:
            out["teaching"] = teaching
        if prompt_obj.get("support") is not None and (
            teaching is None or "support" not in teaching
        ):
            out["support"] = prompt_obj.get("support")
    return {k: v for k, v in out.items() if v is not None}


class KgRpcDaemon:
    def __init__(
        self,
        rail: str,
        state_dir: str,
        state_db: str,
        pack_path: str,
        kg_bin: str,
        profile_id: str,
        session_id: str,
        initial_ms: int,
    ) -> None:
        self.rail = rail
        self.state_dir = os.path.realpath(state_dir)
        self.state_db = check_safe_state_db(state_db)
        self.pack_path = os.path.realpath(pack_path)
        self.kg_bin = kg_bin
        self.profile_id = profile_id
        self.session_id = session_id
        self.initial_ms = initial_ms

        os.makedirs(self.state_dir, exist_ok=True)
        self.clock_file = os.path.join(self.state_dir, "clock_state.json")
        self.session_file = os.path.join(self.state_dir, "session_state.json")
        self.notes_file = os.path.join(self.state_dir, "play-notes.jsonl")
        self.sock_path = socket_path_for(self.rail, self.state_dir)
        self.pid_path = pid_path_for(self.rail, self.state_dir)

        self.clock_state = self._load_clock_state()
        self.session_state = self._load_session_state()
        self.audit = HiddenSrsAudit(
            rail=self.rail,
            state_dir=self.state_dir,
            state_db=self.state_db,
            profile_id=self.profile_id,
            pack_path=self.pack_path,
        )
        self._rpc_id = 0
        self.proc: subprocess.Popen[str] | None = None
        self.running = True

    def _load_clock_state(self) -> dict[str, Any]:
        if os.path.isfile(self.clock_file):
            with open(self.clock_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            start_ms = int(data.get("start_ms", self.initial_ms))
            now_ms = int(data.get("now_ms", start_ms))
            if now_ms < start_ms:
                now_ms = start_ms
            return {
                "start_ms": start_ms,
                "now_ms": now_ms,
                "turns": int(data.get("turns", 0)),
                "settled_turns": int(data.get("settled_turns", 0)),
            }
        state = {
            "start_ms": self.initial_ms,
            "now_ms": self.initial_ms,
            "turns": 0,
            "settled_turns": 0,
        }
        self._atomic_write(self.clock_file, state)
        return state

    def _save_clock_state(self) -> None:
        self._atomic_write(self.clock_file, self.clock_state)

    def _load_session_state(self) -> dict[str, Any]:
        if os.path.isfile(self.session_file):
            with open(self.session_file, "r", encoding="utf-8") as fh:
                return json.load(fh)
        state = {
            "rail": self.rail,
            "session_id": self.session_id,
            "session_rev": 0,
            "turn_id": None,
            "prompt_en": None,
            "activity_channel": None,
            "deal_mode": None,
            "last_input": None,
            "last_feedback_code": None,
            "placed_fragments": [],
            "last_closed_prompt_id": None,
            "last_closed_target_lp": None,
            "last_closed_turn_id": None,
            "note_seq": 0,
        }
        self._atomic_write(self.session_file, state)
        return state

    def _save_session_state(self) -> None:
        self._atomic_write(self.session_file, self.session_state)

    @staticmethod
    def _atomic_write(path: str, payload: dict[str, Any]) -> None:
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)

    def start_child(self) -> None:
        if not os.path.isfile(self.pack_path):
            raise BlindHarnessError("content pack is missing")
        now_ms = int(self.clock_state["now_ms"])
        cmd = [
            self.kg_bin,
            "rpc",
            "--engine",
            "core",
            "--strict-server",
            "--enable-admin-inspector",
            "--state-db",
            self.state_db,
            "--pack",
            self.pack_path,
            "--profile",
            self.profile_id,
            "--virtual-clock-ms",
            str(now_ms),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._rpc_resume()

    def stop_child(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=5)
            finally:
                self.proc = None

    def rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self.start_child()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self._rpc_id += 1
        req = {
            "jsonrpc": "2.0",
            "id": self._rpc_id,
            "method": method,
            "params": params,
        }
        line = json.dumps(req, ensure_ascii=False)
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            stderr_txt = ""
            if self.proc.stderr is not None:
                stderr_txt = self.proc.stderr.read().strip()
            raise BlindHarnessError(f"engine terminated unexpectedly: {stderr_txt or 'eof'}")
        resp = json.loads(resp_line)
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            raise BlindHarnessError(f"RPC error ({err.get('code')}): {err.get('message')}")
        return resp["result"]

    def _inspect(self) -> dict[str, Any] | None:
        """Query internal `admin.srs_inspector` (NEVER returned to player)."""
        try:
            return self.rpc("admin.srs_inspector", {"session_id": self.session_id})
        except Exception:
            return None

    def _rpc_resume(self) -> dict[str, Any]:
        res = self.rpc("session.resume", {"session_id": self.session_id})
        if "session_rev" in res:
            self.session_state["session_rev"] = int(res["session_rev"])
        ap = res.get("active_prompt")
        if isinstance(ap, dict):
            self.session_state["turn_id"] = ap.get("turn_id")
            self.session_state["prompt_en"] = ap.get("prompt") or ap.get("cue_code")
            self.session_state["activity_channel"] = ap.get("activity_channel")
            self.session_state["deal_mode"] = ap.get("deal_mode") or res.get("deal_mode")
            self.session_state["placed_fragments"] = ap.get("placed_fragments", [])
        self._save_session_state()
        return res

    @staticmethod
    def _is_placement_active_payload(payload: dict[str, Any]) -> bool:
        pacing = payload.get("pacing") or {}
        placement = payload.get("placement") or {}
        ap = payload.get("active_prompt") or {}
        return bool(
            pacing.get("placement_active")
            or placement.get("active")
            or payload.get("deal_mode") == "placement"
            or ap.get("deal_mode") == "placement"
        )

    def _record_closed_metadata(self, res: dict[str, Any]) -> str | None:
        self.session_state["last_closed_turn_id"] = res.get("turn_id")
        closed_pid = res.get("prompt_id")
        self.session_state["last_closed_prompt_id"] = closed_pid
        target_lp = None
        for ev_src in (res.get("closure_evidence"), res.get("recorded_evidence")):
            if isinstance(ev_src, list) and ev_src:
                first = ev_src[0]
                if isinstance(first, dict) and first.get("lp_id"):
                    target_lp = first["lp_id"]
                    break
        self.session_state["last_closed_target_lp"] = target_lp
        self.clock_state["settled_turns"] = int(self.clock_state["settled_turns"]) + 1
        self._save_clock_state()
        self._save_session_state()
        return closed_pid

    def _settle_reward_and_audit(
        self,
        res: dict[str, Any],
        closed_prompt_id: str | None,
        clean_accept_this_turn: bool,
        placement_completed: bool,
    ) -> dict[str, Any] | None:
        inspector = self._inspect()
        last_q = (inspector or {}).get("last_question")
        proj = project_turn_reward(last_q, closed_prompt_id=closed_prompt_id)
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        self.audit.on_card_settled(
            inspector=inspector,
            proj=proj,
            closed_prompt_id=closed_prompt_id,
            turn_id=res.get("turn_id"),
            clean_accept_this_turn=clean_accept_this_turn,
            last_feedback_code=res.get("feedback_code"),
            placement_completed=placement_completed,
            now_ms=now_ms,
            sim_day=sim_day_of(now_ms, start_ms),
        )
        return proj.turn_reward

    def _enrich_summary_into_card(self, card: dict[str, Any], summary: dict[str, Any]) -> None:
        for k in ("level", "level_progress_bps", "xp", "xp_to_next_level", "score"):
            if card.get(k) is None and summary.get(k) is not None:
                card[k] = summary[k]
        sched = summary.get("scheduler") or {}
        pacing = summary.get("pacing") or {}
        due_lp_count = int(sched.get("due_lp_count", 0))
        vocab_due_count = int(summary.get("vocab_due_count", sched.get("vocab_due_lp_count", 0)))
        cap_reached = bool(
            card.get("daily_new_cap_reached", pacing.get("daily_new_cap_reached", False))
        )
        is_placement = bool(card.get("placement_active", False)) or card.get("deal_mode") == "placement"
        card["due_lp_count"] = due_lp_count
        card["vocab_due_count"] = vocab_due_count
        card["time_skip_recommended"] = compute_time_skip_recommended(
            is_placement=is_placement,
            due_lp_count=due_lp_count,
            vocab_due_count=vocab_due_count,
            daily_new_cap_reached=cap_reached,
        )

    def _record_dealt_prompt(
        self,
        prompt_obj: dict[str, Any],
        envelope: dict[str, Any],
        increment_turns: bool = True,
    ) -> None:
        if increment_turns:
            self.clock_state["turns"] = int(self.clock_state["turns"]) + 1
        self.session_state["turn_id"] = prompt_obj.get("turn_id")
        self.session_state["prompt_en"] = prompt_obj.get("prompt") or prompt_obj.get("cue_code")
        self.session_state["activity_channel"] = prompt_obj.get("activity_channel") or envelope.get(
            "activity_channel"
        )
        self.session_state["deal_mode"] = prompt_obj.get("deal_mode") or envelope.get("deal_mode")
        self.session_state["last_input"] = None
        self.session_state["last_feedback_code"] = None
        self.session_state["placed_fragments"] = prompt_obj.get("placed_fragments", [])
        self._save_clock_state()
        self._save_session_state()

        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        deal_mode = prompt_obj.get("deal_mode") or envelope.get("deal_mode")
        stage = prompt_obj.get("stage") or envelope.get("stage")
        is_placement = deal_mode == "placement" or stage == "placement"
        inspector = self._inspect()
        self.audit.on_card_dealt(
            turn_id=prompt_obj.get("turn_id"),
            inspector=inspector,
            is_placement=is_placement,
            now_ms=now_ms,
            sim_day=sim_day_of(now_ms, start_ms),
        )

    def _placement_completed_view(
        self,
        res: dict[str, Any],
        summary: dict[str, Any],
        now_ms: int,
        start_ms: int,
    ) -> dict[str, Any]:
        self.session_state["turn_id"] = None
        self.session_state["prompt_en"] = None
        self.session_state["deal_mode"] = None
        self.session_state["placed_fragments"] = []
        self._save_session_state()
        pacing = res.get("pacing") or {}
        placement_info = allowlist_placement(res.get("placement"))
        if placement_info and placement_info.get("completed"):
            self.audit.on_card_abstained()
            self.audit.add_taught_or_placed([])
            # Sync placement items into taught_or_placed_lps if DB was updated
            from srs_audit import extract_taught_or_placed_lps_from_redb

            if os.path.isfile(self.state_db):
                scanned = extract_taught_or_placed_lps_from_redb(
                    self.state_db, profile_id=self.profile_id
                )
                self.audit.add_taught_or_placed(scanned.get("placed_lps") or [])

        out: dict[str, Any] = {
            "sim_day": sim_day_of(now_ms, start_ms),
            "turn_counter": int(self.clock_state["turns"]),
            "settled_turns": int(self.clock_state["settled_turns"]),
            "status": res.get("status", "placement_completed"),
            "stage": "placement",
            "placement_active": bool(pacing.get("placement_active", False)),
            "placement_offer": bool(pacing.get("placement_offer", False)),
            "placement": placement_info,
            "level": res.get("level", summary.get("level")),
            "level_progress_bps": res.get("level_progress_bps", summary.get("level_progress_bps")),
            "xp": res.get("xp", summary.get("xp")),
            "xp_to_next_level": res.get("xp_to_next_level", summary.get("xp_to_next_level")),
            "leveled_up": res.get("leveled_up"),
            "score": res.get("score", summary.get("score")),
        }
        return {k: v for k, v in out.items() if v is not None}

    def cmd_placement_start(self, confirm_rerun: bool = False) -> dict[str, Any]:
        resume = self._rpc_resume()
        if self._is_placement_active_payload(resume):
            raise BlindHarnessError("placement is already active in this session")
        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        params: dict[str, Any] = {
            "request_id": str(uuid.uuid4()),
            "session_rev": rev,
            "session_id": self.session_id,
        }
        if confirm_rerun:
            params["confirm_rerun"] = True

        res = self.rpc("placement.start", params)
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        summary = self.rpc("profile.summary", {})
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])

        prompt_obj = res.get("prompt")
        if not isinstance(prompt_obj, dict):
            return self._placement_completed_view(res, summary, now_ms, start_ms)

        self._record_dealt_prompt(prompt_obj, res, increment_turns=True)
        card = allowlist_prompt_card(
            prompt_obj,
            res,
            now_ms,
            start_ms,
            int(self.clock_state["turns"]),
            include_teaching_if_teach=False,
        )
        self._enrich_summary_into_card(card, summary)
        return card

    def cmd_placement_dismiss(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "placement.dismiss_offer",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        self._save_session_state()
        pacing = res.get("pacing") or {}
        out: dict[str, Any] = {
            "status": "placement_offer_dismissed",
            "placement": allowlist_placement(res.get("placement")),
            "placement_offer": bool(pacing.get("placement_offer", False)),
            "early_consolidation": bool(pacing.get("early_consolidation", False)),
            "score": res.get("score"),
        }
        return {k: v for k, v in out.items() if v is not None}

    def cmd_placement_exit(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        if not self._is_placement_active_payload(resume):
            raise BlindHarnessError("no active placement session")
        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "placement.exit",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        summary = self.rpc("profile.summary", {})
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        return self._placement_completed_view(res, summary, now_ms, start_ms)

    def cmd_start(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        summary = self.rpc("profile.summary", {})
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])

        ap = resume.get("active_prompt")
        if isinstance(ap, dict):
            self._record_dealt_prompt(ap, resume, increment_turns=False)
            card = allowlist_prompt_card(
                ap,
                resume,
                now_ms,
                start_ms,
                int(self.clock_state["turns"]),
                include_teaching_if_teach=True,
            )
            self._enrich_summary_into_card(card, summary)
            return card

        is_placement_active = self._is_placement_active_payload(resume)
        sched = summary.get("scheduler") or {}
        pacing = summary.get("pacing") or {}
        due_lp_count = int(sched.get("due_lp_count", 0))
        vocab_due_count = int(summary.get("vocab_due_count", sched.get("vocab_due_lp_count", 0)))
        cap_reached = bool(pacing.get("daily_new_cap_reached", False))

        if not is_placement_active and due_lp_count == 0 and vocab_due_count == 0 and cap_reached:
            return {
                "sim_day": sim_day_of(now_ms, start_ms),
                "turn_counter": int(self.clock_state["turns"]),
                "status": "idle_time_skip_ready",
                "early_consolidation": True,
                "time_skip_recommended": True,
                "daily_new_cap_reached": True,
                "new_introduced_today": pacing.get("new_introduced_today"),
                "daily_new_cap": pacing.get("daily_new_cap"),
                "next_due_in_human": format_duration_human(pacing.get("next_due_in_ms")),
                "placement_offer": bool(pacing.get("placement_offer", False)),
                "due_lp_count": due_lp_count,
                "vocab_due_count": vocab_due_count,
                "level": summary.get("level"),
                "level_progress_bps": summary.get("level_progress_bps"),
                "xp": summary.get("xp"),
                "xp_to_next_level": summary.get("xp_to_next_level"),
                "score": summary.get("score"),
            }

        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        nxt = self.rpc(
            "session.next",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
            },
        )
        self.session_state["session_rev"] = int(nxt.get("session_rev", rev + 1))
        prompt_obj = nxt.get("prompt")
        if not isinstance(prompt_obj, dict):
            if nxt.get("status") == "placement_completed" or (
                isinstance(nxt.get("placement"), dict) and nxt["placement"].get("completed")
            ):
                return self._placement_completed_view(nxt, summary, now_ms, start_ms)
            self._save_session_state()
            nxt_pacing = nxt.get("pacing") or pacing
            nxt_cap_reached = bool(nxt_pacing.get("daily_new_cap_reached", cap_reached))
            return {
                "sim_day": sim_day_of(now_ms, start_ms),
                "turn_counter": int(self.clock_state["turns"]),
                "status": "idle_time_skip_ready",
                "early_consolidation": True,
                "time_skip_recommended": compute_time_skip_recommended(
                    is_placement=False,
                    due_lp_count=due_lp_count,
                    vocab_due_count=vocab_due_count,
                    daily_new_cap_reached=nxt_cap_reached,
                ),
                "daily_new_cap_reached": nxt_cap_reached,
                "new_introduced_today": nxt_pacing.get("new_introduced_today"),
                "daily_new_cap": nxt_pacing.get("daily_new_cap"),
                "next_due_in_human": format_duration_human(nxt_pacing.get("next_due_in_ms")),
                "placement_offer": bool(nxt_pacing.get("placement_offer", False)),
                "due_lp_count": due_lp_count,
                "vocab_due_count": vocab_due_count,
                "level": summary.get("level"),
                "level_progress_bps": summary.get("level_progress_bps"),
                "xp": summary.get("xp"),
                "xp_to_next_level": summary.get("xp_to_next_level"),
                "score": nxt.get("score", summary.get("score")),
            }

        self._record_dealt_prompt(prompt_obj, nxt, increment_turns=True)
        card = allowlist_prompt_card(
            prompt_obj,
            nxt,
            now_ms,
            start_ms,
            int(self.clock_state["turns"]),
            include_teaching_if_teach=True,
        )
        self._enrich_summary_into_card(card, summary)
        return card

    def cmd_status(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        summary = self.rpc("profile.summary", {})
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        sched = summary.get("scheduler") or {}
        pacing = resume.get("pacing") or summary.get("pacing") or {}

        out: dict[str, Any] = {
            "rail": self.rail,
            "sim_day": sim_day_of(now_ms, start_ms),
            "sim_time_utc": utc_iso_of(now_ms),
            "turn_counter": int(self.clock_state["turns"]),
            "settled_turns": int(self.clock_state["settled_turns"]),
            "total_prompts_completed": summary.get("total_prompts_completed", 0),
            "vocab_completed": summary.get("vocab_standalone_completed_count", 0),
            "due_lp_count": sched.get("due_lp_count", 0),
            "vocab_due_count": summary.get("vocab_due_count", sched.get("vocab_due_lp_count", 0)),
            "level": summary.get("level"),
            "level_progress_bps": summary.get("level_progress_bps"),
            "xp": summary.get("xp"),
            "xp_to_next_level": summary.get("xp_to_next_level"),
            "durable_count": summary.get("durable_count"),
            "total_edition_lps": summary.get("total_edition_lps"),
            "score": summary.get("score"),
            "daily_new_cap_reached": bool(pacing.get("daily_new_cap_reached", False)),
            "new_introduced_today": pacing.get("new_introduced_today"),
            "daily_new_cap": pacing.get("daily_new_cap"),
            "next_due_in_human": format_duration_human(pacing.get("next_due_in_ms")),
            "placement_active": bool(pacing.get("placement_active", False)),
            "placement_offer": bool(pacing.get("placement_offer", False)),
            "placement": allowlist_placement(resume.get("placement")),
        }
        ap = resume.get("active_prompt")
        if isinstance(ap, dict):
            include_teach = ap.get("status") == "teaching"
            card = allowlist_prompt_card(
                ap,
                resume,
                now_ms,
                start_ms,
                int(self.clock_state["turns"]),
                include_teaching_if_teach=include_teach,
                summary=summary,
            )
            self._enrich_summary_into_card(card, summary)
            out["active_card"] = card
        else:
            out["active_card"] = None
        return {k: v for k, v in out.items() if v is not None or k == "active_card"}

    def cmd_teach_next(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        ap = resume.get("active_prompt")
        if not isinstance(ap, dict) or ap.get("status") != "teaching":
            raise BlindHarnessError("teach-next is only valid when active card status is 'teaching'")

        if not isinstance(self.audit.state.get("active_turn"), dict):
            self._record_dealt_prompt(ap, resume, increment_turns=False)
        self.audit.on_teach_next()

        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "attempt.submit",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        self.session_state["last_feedback_code"] = res.get("feedback_code")
        self._save_session_state()

        prompt_obj = res.get("prompt") if isinstance(res.get("prompt"), dict) else {}
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        out: dict[str, Any] = {
            "sim_day": sim_day_of(now_ms, start_ms),
            "turn_id": res.get("turn_id") or prompt_obj.get("turn_id"),
            "status": res.get("status", "in_progress"),
            "feedback_code": res.get("feedback_code"),
            "prompt_en": prompt_obj.get("prompt")
            or prompt_obj.get("cue_code")
            or self.session_state.get("prompt_en"),
            "placed_fragments": res.get("placed_fragments", []),
            "collapsed_partial": res.get("collapsed_partial"),
            "more_needed": res.get("more_needed"),
            "ready_to_submit": res.get("ready_to_submit"),
            "required_register": res.get("required_register") or prompt_obj.get("required_register"),
            "locked_register": res.get("locked_register") or prompt_obj.get("locked_register"),
            "hint_next": prompt_obj.get("hint_next"),
            "hints_exhausted": prompt_obj.get("hints_exhausted"),
            "hint_cues": prompt_obj.get("hint_cues"),
            "level": res.get("level"),
            "level_progress_bps": res.get("level_progress_bps"),
            "xp": res.get("xp"),
            "xp_to_next_level": res.get("xp_to_next_level"),
            "score": res.get("score"),
        }
        return {k: v for k, v in out.items() if v is not None}

    def cmd_submit(self, text: str) -> dict[str, Any]:
        resume = self._rpc_resume()
        ap = resume.get("active_prompt")
        if not isinstance(ap, dict):
            raise BlindHarnessError("no active prompt; run 'start' or 'next' first")
        if ap.get("status") == "teaching":
            raise BlindHarnessError("card is on the Teach screen; run 'teach-next' first")

        if not isinstance(self.audit.state.get("active_turn"), dict):
            self._record_dealt_prompt(ap, resume, increment_turns=False)

        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "attempt.submit",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
                "input": text,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        self.session_state["last_input"] = text
        self.session_state["last_feedback_code"] = res.get("feedback_code")
        self.session_state["placed_fragments"] = res.get("placed_fragments", [])
        self._save_session_state()

        completed = bool(res.get("completed", False))
        pacing = res.get("pacing") or {}
        placement_info = allowlist_placement(res.get("placement"))
        if completed:
            closed_pid = self._record_closed_metadata(res)
            summary = self.rpc("profile.summary", {})
            raw_cs = res.get("completed_sentence")
            raw_aa = res.get("accepted_answer")
            raw_cd = res.get("canonical_display")
            completed_sentence = (
                (raw_cs if isinstance(raw_cs, str) and raw_cs.strip() else None)
                or raw_aa
                or raw_cd
            )
            accepted_answer = (
                raw_aa
                or (raw_cs if isinstance(raw_cs, str) and raw_cs.strip() else None)
                or raw_cd
            )

            clean_accept_this_turn = (
                bool(res.get("accepted", False))
                and not bool(res.get("near_miss_hint"))
                and not bool(res.get("confusable_near_miss"))
            )
            reward = self._settle_reward_and_audit(
                res=res,
                closed_prompt_id=closed_pid,
                clean_accept_this_turn=clean_accept_this_turn,
                placement_completed=bool((placement_info or {}).get("completed")),
            )

            out: dict[str, Any] = {
                "turn_id": res.get("turn_id"),
                "accepted": bool(res.get("accepted", True)),
                "completed": True,
                "status": res.get("status", "completed"),
                "deal_mode": res.get("deal_mode"),
                "activity_channel": res.get("activity_channel"),
                "feedback_code": res.get("feedback_code"),
                "completed_sentence": completed_sentence,
                "accepted_answer": accepted_answer,
                "answer_ruby": res.get("answer_ruby"),
                "answer_glosses": res.get("answer_glosses"),
                "placed_fragments": res.get("placed_fragments"),
                "placed_fragments_ruby": res.get("placed_fragments_ruby"),
                "one_shot_complete": res.get("one_shot_complete", res.get("first_attempt_clean")),
                "iterative_partial_credit": res.get("iterative_partial_credit"),
                "credit_tier": res.get("credit_tier"),
                "credit_bps": res.get("credit_bps"),
                "score_delta": res.get("score_delta"),
                "score": res.get("score", summary.get("score")),
                "level": res.get("level", summary.get("level")),
                "level_progress_bps": res.get(
                    "level_progress_bps", summary.get("level_progress_bps")
                ),
                "xp": res.get("xp", summary.get("xp")),
                "xp_to_next_level": res.get("xp_to_next_level", summary.get("xp_to_next_level")),
                "leveled_up": res.get("leveled_up"),
                "settled_turns": int(self.clock_state["settled_turns"]),
                "turn_reward": reward,
            }
            if placement_info is not None:
                out["placement"] = placement_info
                out["placement_active"] = bool(pacing.get("placement_active", False))
                out["placement_offer"] = bool(pacing.get("placement_offer", False))
        else:
            out = {
                "turn_id": res.get("turn_id"),
                "accepted": bool(res.get("accepted", False)),
                "duplicate_noop": bool(res.get("duplicate_noop", False)),
                "completed": False,
                "status": res.get("status", "in_progress"),
                "deal_mode": res.get("deal_mode"),
                "stage": res.get("stage"),
                "feedback_code": res.get("feedback_code"),
                "typed": res.get("typed"),
                "placed_fragments": res.get("placed_fragments", []),
                "placed_fragments_ruby": res.get("placed_fragments_ruby"),
                "collapsed_partial": res.get("collapsed_partial"),
                "more_needed": res.get("more_needed"),
                "ready_to_submit": res.get("ready_to_submit"),
                "required_register": res.get("required_register"),
                "locked_register": res.get("locked_register"),
                "expected_register": res.get("expected_register"),
                "detected_register": res.get("detected_register"),
                "near_miss_hint": res.get("near_miss_hint"),
                "near_miss_hint_ruby": res.get("near_miss_hint_ruby"),
                "confusable_near_miss": res.get("confusable_near_miss"),
                "off_target": allowlist_off_target(res.get("off_target")),
                "hint_cues": res.get("hint_cues"),
                "hints_exhausted": res.get("hints_exhausted"),
                "hint_next": res.get("hint_next"),
            }
            if placement_info is not None:
                out["placement"] = placement_info
            self.audit.on_attempt_open(out)
        return {k: v for k, v in out.items() if v is not None}

    def cmd_hint(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        ap = resume.get("active_prompt")
        if not isinstance(ap, dict):
            raise BlindHarnessError("no active prompt; run 'start' or 'next' first")
        if self._is_placement_active_payload(resume):
            raise BlindHarnessError("hints are disabled during placement")
        if ap.get("status") == "teaching":
            raise BlindHarnessError("card is on the Teach screen; run 'teach-next' first")

        if not isinstance(self.audit.state.get("active_turn"), dict):
            self._record_dealt_prompt(ap, resume, increment_turns=False)

        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "session.hint",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        self.session_state["last_feedback_code"] = res.get("cue_code")
        self._save_session_state()
        self.audit.on_hint()

        out = {
            "turn_id": res.get("turn_id"),
            "hint_level": res.get("hint_level"),
            "hint_applied": res.get("hint_applied"),
            "cue_code": res.get("cue_code"),
            "hint_text": res.get("hint_text"),
            "hint_ruby": res.get("hint_ruby"),
            "hint_cues": res.get("hint_cues"),
            "hint_cues_ruby": res.get("hint_cues_ruby"),
            "hints_exhausted": res.get("hints_exhausted"),
            "hint_next": res.get("hint_next"),
            "collapsed_partial": res.get("collapsed_partial"),
            "more_needed": res.get("more_needed"),
            "status": res.get("status"),
            "off_target": allowlist_off_target(res.get("off_target")),
        }
        return {k: v for k, v in out.items() if v is not None}

    def cmd_reveal_answer(self, placement_only: bool = False) -> dict[str, Any]:
        resume = self._rpc_resume()
        ap = resume.get("active_prompt")
        if placement_only and not self._is_placement_active_payload(resume):
            raise BlindHarnessError("placement-skip is only valid during an active placement session")
        if not isinstance(ap, dict):
            raise BlindHarnessError("no active prompt; run 'start' or 'next' first")

        if not isinstance(self.audit.state.get("active_turn"), dict):
            self._record_dealt_prompt(ap, resume, increment_turns=False)

        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "session.give_up",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
                "move_on": False,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        self.session_state["last_feedback_code"] = res.get("feedback_code")
        closed_pid = self._record_closed_metadata(res)
        summary = self.rpc("profile.summary", {})

        pacing = res.get("pacing") or {}
        placement_info = allowlist_placement(res.get("placement"))
        reward = self._settle_reward_and_audit(
            res=res,
            closed_prompt_id=closed_pid,
            clean_accept_this_turn=False,
            placement_completed=bool((placement_info or {}).get("completed")),
        )

        out: dict[str, Any] = {
            "turn_id": res.get("turn_id"),
            "given_up": True,
            "status": res.get("status", "given_up"),
            "deal_mode": res.get("deal_mode"),
            "feedback_code": res.get("feedback_code"),
            "accepted_answer": res.get("accepted_answer"),
            "answer_ruby": res.get("answer_ruby"),
            "answer_glosses": res.get("answer_glosses"),
            "tried_attempts": res.get("tried_attempts"),
            "attempt_diffs": res.get("attempt_diffs"),
            "teaching": allowlist_teaching(res.get("teaching")),
            "score": res.get("score", summary.get("score")),
            "level": res.get("level", summary.get("level")),
            "level_progress_bps": res.get(
                "level_progress_bps", summary.get("level_progress_bps")
            ),
            "xp": res.get("xp", summary.get("xp")),
            "xp_to_next_level": res.get("xp_to_next_level", summary.get("xp_to_next_level")),
            "leveled_up": res.get("leveled_up"),
            "settled_turns": int(self.clock_state["settled_turns"]),
            "turn_reward": reward,
        }
        if placement_info is not None:
            out["placement"] = placement_info
            out["placement_active"] = bool(pacing.get("placement_active", False))
            out["placement_offer"] = bool(pacing.get("placement_offer", False))
        return {k: v for k, v in out.items() if v is not None}

    def cmd_move_on(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        ap = resume.get("active_prompt")
        if not isinstance(ap, dict):
            raise BlindHarnessError("no active prompt; run 'start' or 'next' first")
        if not ap.get("off_target"):
            raise BlindHarnessError("move-on is only valid when off_target is active")

        if not isinstance(self.audit.state.get("active_turn"), dict):
            self._record_dealt_prompt(ap, resume, increment_turns=False)

        rev = int(resume.get("session_rev", self.session_state["session_rev"]))
        res = self.rpc(
            "session.give_up",
            {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
                "move_on": True,
            },
        )
        self.session_state["session_rev"] = int(res.get("session_rev", rev + 1))
        self.session_state["last_feedback_code"] = res.get("feedback_code")
        closed_pid = self._record_closed_metadata(res)
        reward = self._settle_reward_and_audit(
            res=res,
            closed_prompt_id=closed_pid,
            clean_accept_this_turn=False,
            placement_completed=False,
        )
        out = {
            "turn_id": res.get("turn_id"),
            "given_up": True,
            "status": "moved_on",
            "feedback_code": res.get("feedback_code", "ATTEMPT_MOVED_ON"),
            "settled_turns": int(self.clock_state["settled_turns"]),
            "turn_reward": reward,
        }
        return {k: v for k, v in out.items() if v is not None}

    def cmd_note(
        self,
        reason: str,
        category: str | None = None,
        challenge: bool = False,
        ux_note: bool = False,
    ) -> dict[str, Any]:
        reason_clean = reason.strip()
        if not reason_clean:
            raise BlindHarnessError("note reason must not be empty")

        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        sim_day = sim_day_of(now_ms, start_ms)

        resume = self._rpc_resume() if (challenge or ux_note) else None
        ap = resume.get("active_prompt") if isinstance(resume, dict) else None
        is_teaching = isinstance(ap, dict) and ap.get("status") == "teaching"

        note_seq = int(self.session_state.get("note_seq", 0)) + 1
        self.session_state["note_seq"] = note_seq

        turn_id = self.session_state.get("turn_id") or self.session_state.get("last_closed_turn_id")
        prompt_id = None
        target_lp = None
        if turn_id and turn_id == self.session_state.get("last_closed_turn_id"):
            prompt_id = self.session_state.get("last_closed_prompt_id")
            target_lp = self.session_state.get("last_closed_target_lp")

        if category:
            resolved_cat = category
        elif challenge and is_teaching:
            resolved_cat = "teach_challenge"
        elif challenge:
            resolved_cat = "natural_alt_rejected"
        elif ux_note:
            resolved_cat = "ux_friction"
        else:
            resolved_cat = "observation"

        record = {
            "rail": self.rail,
            "note_seq": note_seq,
            "ts_virtual_ms": now_ms,
            "sim_day": sim_day,
            "turn_id": turn_id,
            "prompt_id": prompt_id,
            "target_lp": target_lp,
            "prompt_en": self.session_state.get("prompt_en"),
            "activity_channel": self.session_state.get("activity_channel"),
            "deal_mode": self.session_state.get("deal_mode"),
            "last_input": self.session_state.get("last_input"),
            "last_feedback_code": self.session_state.get("last_feedback_code"),
            "placed_fragments": self.session_state.get("placed_fragments", []),
            "category": resolved_cat,
            "during_teaching": bool(is_teaching),
            "note": reason_clean,
        }
        with open(self.notes_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        feedback_submitted = False
        card_closed = False
        if (challenge or ux_note) and (turn_id or prompt_id):
            assert isinstance(resume, dict)
            rev = int(resume.get("session_rev", self.session_state["session_rev"]))
            # D45/D46 fix: During `teaching`, sending `unseen_alt_challenge` causes
            # `core_engine.rs` to close `state.active` and skip the Teach card. Record as
            # `ux_note` with a `[teach-challenge]` prefix so the Teach card stays open!
            if challenge and is_teaching:
                kind = "ux_note"
                fb_note = f"[teach-challenge] {reason_clean}"
            elif challenge:
                kind = "unseen_alt_challenge"
                fb_note = reason_clean
            else:
                kind = "ux_note"
                fb_note = reason_clean

            fb_params: dict[str, Any] = {
                "request_id": str(uuid.uuid4()),
                "session_rev": rev,
                "session_id": self.session_id,
                "kind": kind,
                "note": fb_note,
            }
            if turn_id:
                fb_params["turn_id"] = turn_id
            elif prompt_id:
                fb_params["prompt_id"] = prompt_id
            fb_res = self.rpc("feedback.submit", fb_params)
            self.session_state["session_rev"] = int(fb_res.get("session_rev", rev + 1))
            feedback_submitted = True
            if fb_res.get("abstained"):
                card_closed = True
                self.session_state["turn_id"] = None
                self.session_state["last_closed_turn_id"] = turn_id
                self.audit.on_card_abstained()

        self._save_session_state()
        out: dict[str, Any] = {
            "logged": True,
            "note_seq": note_seq,
            "sim_day": sim_day,
            "turn_id": turn_id,
        }
        if feedback_submitted:
            out["feedback_submitted"] = True
        if is_teaching:
            out["during_teaching"] = True
        if card_closed:
            out["card_closed"] = True
        return out

    def cmd_time_skip(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        ap = resume.get("active_prompt")
        pacing_resume = resume.get("pacing") or {}
        if isinstance(ap, dict) and not pacing_resume.get("early_consolidation", False):
            raise BlindHarnessError(
                "cannot time-skip while a non-consolidation prompt is open; finish, reveal-answer, skip, move-on, or placement-exit first"
            )
        pre_summary = self.rpc("profile.summary", {})
        pre_sched = pre_summary.get("scheduler") or {}
        pre_due = int(pre_sched.get("due_lp_count", 0))
        pre_vocab_due = int(
            pre_summary.get("vocab_due_count", pre_sched.get("vocab_due_lp_count", 0))
        )
        if pre_due > 0 or pre_vocab_due > 0:
            raise BlindHarnessError(
                f"cannot time-skip while dealable due items remain (due_lp_count={pre_due}, vocab_due_count={pre_vocab_due})"
            )

        orig_now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        prev_day = sim_day_of(orig_now_ms, start_ms)
        now_ms = orig_now_ms
        hops_taken = 0

        after_summary: dict[str, Any] = {}
        for hop in range(3):
            summary = self.rpc("profile.summary", {})
            pacing = summary.get("pacing") or {}
            sched = summary.get("scheduler") or {}
            due_lp_count = int(sched.get("due_lp_count", 0))
            vocab_due_count = int(
                summary.get("vocab_due_count", sched.get("vocab_due_lp_count", 0))
            )
            cap_reached = bool(pacing.get("daily_new_cap_reached", False)) or (
                int(pacing.get("new_introduced_today", 0)) >= int(pacing.get("daily_new_cap", 1))
            )
            if hop > 0 and (due_lp_count > 0 or vocab_due_count > 0 or not cap_reached):
                after_summary = summary
                break

            next_due_ms = pacing.get("next_due_at_ms")
            next_utc_day_ms = ((now_ms // MS_PER_DAY) + 1) * MS_PER_DAY

            candidates: list[int] = []
            if next_due_ms is not None and int(next_due_ms) > now_ms:
                candidates.append(int(next_due_ms) + 1_000)
            if cap_reached or bool(pacing_resume.get("early_consolidation", False)):
                candidates.append(next_utc_day_ms + 1_000)
            if not candidates:
                candidates.append(now_ms + MS_PER_DAY)

            target_ms = min(candidates)
            if target_ms <= now_ms:
                target_ms = next_utc_day_ms + 1_000 if cap_reached else (now_ms + MS_PER_DAY)

            adv = self.rpc("admin.clock_advance", {"target_unix_ms": target_ms})
            now_ms = int(adv["now_ms"])
            self.clock_state["now_ms"] = now_ms
            self._save_clock_state()
            hops_taken += 1
            after_summary = self.rpc("profile.summary", {})
            after_sched = after_summary.get("scheduler") or {}
            after_pacing = after_summary.get("pacing") or {}
            after_due = int(after_sched.get("due_lp_count", 0))
            after_vocab_due = int(
                after_summary.get("vocab_due_count", after_sched.get("vocab_due_lp_count", 0))
            )
            after_cap = bool(after_pacing.get("daily_new_cap_reached", False))
            if after_due > 0 or after_vocab_due > 0 or not after_cap:
                break

        after_sched = after_summary.get("scheduler") or {}
        after_pacing = after_summary.get("pacing") or {}
        return {
            "prev_sim_day": prev_day,
            "new_sim_day": sim_day_of(now_ms, start_ms),
            "sim_time_utc": utc_iso_of(now_ms),
            "advanced_by": format_duration_human(now_ms - orig_now_ms),
            "hops": hops_taken,
            "due_lp_count": after_sched.get("due_lp_count", 0),
            "vocab_due_count": after_summary.get(
                "vocab_due_count", after_sched.get("vocab_due_lp_count", 0)
            ),
            "daily_new_cap_reached": bool(after_pacing.get("daily_new_cap_reached", False)),
            "new_introduced_today": after_pacing.get("new_introduced_today", 0),
            "daily_new_cap": after_pacing.get("daily_new_cap"),
        }

    def cmd_summary(self) -> dict[str, Any]:
        resume = self._rpc_resume()
        summary = self.rpc("profile.summary", {})
        now_ms = int(self.clock_state["now_ms"])
        start_ms = int(self.clock_state["start_ms"])
        notes_logged = 0
        if os.path.isfile(self.notes_file):
            with open(self.notes_file, "r", encoding="utf-8") as fh:
                notes_logged = sum(1 for line in fh if line.strip())
        sim_day = sim_day_of(now_ms, start_ms)
        out: dict[str, Any] = {
            "rail": self.rail,
            "sim_day": sim_day,
            "elapsed_sim_days": sim_day - 1,
            "sim_time_utc": utc_iso_of(now_ms),
            "turn_counter": int(self.clock_state["turns"]),
            "settled_turns": int(self.clock_state["settled_turns"]),
            "total_prompts_completed": summary.get("total_prompts_completed", 0),
            "vocab_completed": summary.get("vocab_standalone_completed_count", 0),
            "score": summary.get("score"),
            "level": summary.get("level"),
            "level_progress_bps": summary.get("level_progress_bps"),
            "xp": summary.get("xp"),
            "xp_to_next_level": summary.get("xp_to_next_level"),
            "durable_count": summary.get("durable_count"),
            "total_edition_lps": summary.get("total_edition_lps"),
            "placement": allowlist_placement(resume.get("placement")),
            "notes_logged": notes_logged,
        }
        return {k: v for k, v in out.items() if v is not None}

    def handle_command(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        if cmd == "_stop":
            self.running = False
            return {"stopped": True}
        if cmd == "placement-start":
            return self.cmd_placement_start(confirm_rerun=bool(req.get("confirm_rerun", False)))
        if cmd == "placement-dismiss":
            return self.cmd_placement_dismiss()
        if cmd == "placement-exit":
            return self.cmd_placement_exit()
        if cmd in ("start", "next"):
            return self.cmd_start()
        if cmd == "status":
            return self.cmd_status()
        if cmd == "teach-next":
            return self.cmd_teach_next()
        if cmd == "submit":
            return self.cmd_submit(str(req.get("text", "")))
        if cmd == "hint":
            return self.cmd_hint()
        if cmd in ("reveal-answer", "skip", "dont-know"):
            return self.cmd_reveal_answer(placement_only=False)
        if cmd == "placement-skip":
            return self.cmd_reveal_answer(placement_only=True)
        if cmd == "move-on":
            return self.cmd_move_on()
        if cmd == "note":
            return self.cmd_note(
                reason=str(req.get("reason", "")),
                category=req.get("category"),
                challenge=bool(req.get("challenge", False)),
                ux_note=bool(req.get("ux_note", False)),
            )
        if cmd == "time-skip":
            return self.cmd_time_skip()
        if cmd == "summary":
            return self.cmd_summary()
        raise BlindHarnessError(f"unknown command: {cmd}")

    def serve_forever(self) -> None:
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)
        self.start_child()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.sock_path)
        os.chmod(self.sock_path, 0o600)
        srv.listen(8)
        srv.settimeout(0.5)
        with open(self.pid_path, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))

        def _sig_handler(_signum: int, _frame: Any) -> None:
            self.running = False

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        try:
            while self.running:
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                with conn:
                    raw = b""
                    while b"\n" not in raw:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        raw += chunk
                    if not raw:
                        continue
                    try:
                        req = json.loads(raw.decode("utf-8").strip())
                        result = self.handle_command(req)
                        safe = sanitize_outbound(result)
                        resp = {"ok": True, "result": safe}
                    except BlindHarnessError as exc:
                        resp = {"ok": False, "error": sanitize_text_for_leak(str(exc))}
                    except Exception as exc:
                        resp = {"ok": False, "error": f"internal wrapper error: {type(exc).__name__}"}
                    payload_str = json.dumps(resp, ensure_ascii=False)
                    for pat in LEAK_PATTERNS:
                        if pat.search(payload_str):
                            payload_str = json.dumps(
                                {"ok": False, "error": "blocked internal identifier in response"}
                            )
                            break
                    conn.sendall((payload_str + "\n").encode("utf-8"))
        finally:
            srv.close()
            self.stop_child()
            for p in (self.sock_path, self.pid_path):
                try:
                    if os.path.exists(p):
                        os.unlink(p)
                except OSError:
                    pass


def _is_pid_alive(pid_path: str) -> bool:
    if not os.path.isfile(pid_path):
        return False
    try:
        with open(pid_path, "r", encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _send_socket_request(sock_path: str, req: dict[str, Any]) -> dict[str, Any]:
    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    cli.settimeout(30.0)
    cli.connect(sock_path)
    try:
        cli.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = cli.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8").strip())
    finally:
        cli.close()


def _default_db_filename(rail: str) -> str:
    if rail == "day1":
        return "learner-hydrogen.redb"
    return f"learner-{rail}.redb"


def resolve_rail_config(args: argparse.Namespace) -> tuple[str, str, str, str, str, str]:
    rail = validate_rail_name(args.rail)
    state_dir = os.path.realpath(
        args.state_dir
        or os.environ.get("KG_BLIND_STATE_DIR")
        or os.path.join(DEFAULT_RAILS_ROOT, rail)
    )
    state_db = check_safe_state_db(
        args.state_db
        or os.environ.get("KG_BLIND_STATE_DB")
        or os.path.join(DEFAULT_DB_DIR, _default_db_filename(rail))
    )
    local_pack = os.path.join(state_dir, "pack.json")
    default_pack = local_pack if os.path.isfile(local_pack) else DEFAULT_PLUGIN_PACK
    pack_path = os.path.realpath(args.pack or os.environ.get("KG_BLIND_PACK") or default_pack)
    default_profile = "local" if rail == "scout" else f"hydrogen-{rail}"
    default_session = "local-main" if rail == "scout" else f"{rail}-main"
    profile_id = args.profile or os.environ.get("KG_BLIND_PROFILE") or default_profile
    session_id = args.session_id or os.environ.get("KG_BLIND_SESSION_ID") or default_session
    return rail, state_dir, state_db, pack_path, profile_id, session_id


def ensure_daemon_and_send(args: argparse.Namespace, req: dict[str, Any]) -> dict[str, Any]:
    rail, state_dir, state_db, pack_path, profile_id, session_id = resolve_rail_config(args)
    kg_bin = resolve_kg_bin(args.kg_bin)
    sock_path = socket_path_for(rail, state_dir)
    pid_path = pid_path_for(rail, state_dir)

    if req.get("cmd") == "stop-daemon":
        if not os.path.exists(sock_path):
            return {"ok": True, "result": {"stopped": False, "status": "not_running"}}
        try:
            resp = _send_socket_request(sock_path, {"cmd": "_stop"})
            for _ in range(40):
                if not os.path.exists(sock_path):
                    break
                time.sleep(0.05)
            return resp
        except OSError:
            for p in (sock_path, pid_path):
                if os.path.exists(p):
                    os.unlink(p)
            return {"ok": True, "result": {"stopped": False, "status": "cleaned_stale_socket"}}

    if os.path.exists(sock_path):
        try:
            return _send_socket_request(sock_path, req)
        except OSError:
            if not _is_pid_alive(pid_path):
                for p in (sock_path, pid_path):
                    if os.path.exists(p):
                        os.unlink(p)

    daemon_cmd = [
        sys.executable,
        os.path.realpath(__file__),
        "--rail",
        rail,
        "--state-dir",
        state_dir,
        "--state-db",
        state_db,
        "--pack",
        pack_path,
        "--kg-bin",
        kg_bin,
        "--profile",
        profile_id,
        "--session-id",
        session_id,
        "--initial-ms",
        str(args.initial_ms),
        "_daemon",
    ]
    subprocess.Popen(
        daemon_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if os.path.exists(sock_path):
            try:
                return _send_socket_request(sock_path, req)
            except OSError:
                pass
        time.sleep(0.05)
    raise BlindHarnessError("timed out waiting for playtest daemon startup")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-play",
        description="Blind learner playtest CLI for day1, placement, and scout rails.",
    )
    parser.add_argument(
        "--rail",
        default=os.environ.get("KG_BLIND_RAIL", "placement"),
        help="Isolated playtest rail name (day1, placement, scout).",
    )
    parser.add_argument("--state-dir", default=None, help="Harness state directory override.")
    parser.add_argument(
        "--state-db",
        default=None,
        help="Isolated learner database path override (must be outside sidecar_data).",
    )
    parser.add_argument("--pack", default=None, help="Compiled content pack path override.")
    parser.add_argument("--kg-bin", default=os.environ.get("KG_BIN"), help="Path to kg binary.")
    parser.add_argument("--profile", default=None, help="Learner profile ID override.")
    parser.add_argument("--session-id", default=None, help="Session ID override.")
    parser.add_argument(
        "--initial-ms",
        type=int,
        default=int(os.environ.get("KG_BLIND_INITIAL_MS", DEFAULT_INITIAL_MS)),
        help="Initial virtual Unix ms timestamp.",
    )

    sub = parser.add_subparsers(dest="command", required=True)
    p_pstart = sub.add_parser("placement-start", help="Start adaptive placement assessment.")
    p_pstart.add_argument(
        "--confirm-rerun",
        action="store_true",
        help="Confirm rerunning placement when organic progress already exists.",
    )
    sub.add_parser("placement-dismiss", help="Dismiss an active placement offer.")
    sub.add_parser("placement-exit", help="Exit an active placement run early.")

    sub.add_parser("start", help="Start or resume the active prompt.")
    sub.add_parser("next", help="Deal the next prompt (or resume active prompt).")
    sub.add_parser("status", help="Show active card, placement status, and learner progress.")
    sub.add_parser("teach-next", help="Advance from a Teach screen to practice input.")

    p_submit = sub.add_parser("submit", help="Submit a Japanese or romaji attempt.")
    p_submit.add_argument("text", help="Japanese or romaji input text.")

    sub.add_parser("hint", help="Request the next progressive hint (disabled in placement).")
    sub.add_parser("reveal-answer", help="Give up and reveal the accepted answer.")
    sub.add_parser("skip", help="Skip the current prompt (reveals answer / marks miss in placement).")
    sub.add_parser("placement-skip", help="Skip the current placement prompt.")
    sub.add_parser("dont-know", help="Mark the current prompt as don't know / reveal answer.")
    sub.add_parser("move-on", help="Move on when off-target without revealing answer.")

    p_note = sub.add_parser("note", help="Log a structured learner observation.")
    p_note.add_argument("reason", help="Learner rationale or friction description.")
    p_note.add_argument("--category", default=None, help="Optional note category.")
    p_note.add_argument("--challenge", action="store_true", help="Also submit challenge feedback.")
    p_note.add_argument("--ux-note", action="store_true", help="Also submit ux_note feedback.")

    sub.add_parser("time-skip", help="Advance simulated clock to next due review or UTC day.")
    sub.add_parser("summary", help="Show overall learner session summary.")
    sub.add_parser("stop-daemon", help="Shut down the background RPC daemon.")
    sub.add_parser("_daemon", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        rail, state_dir, state_db, pack_path, profile_id, session_id = resolve_rail_config(args)
    except BlindHarnessError as exc:
        safe_write_stderr(f"ERROR: {exc}")
        return 1

    if args.command == "_daemon":
        daemon = KgRpcDaemon(
            rail=rail,
            state_dir=state_dir,
            state_db=state_db,
            pack_path=pack_path,
            kg_bin=resolve_kg_bin(args.kg_bin),
            profile_id=profile_id,
            session_id=session_id,
            initial_ms=args.initial_ms,
        )
        daemon.serve_forever()
        return 0

    req: dict[str, Any] = {"cmd": args.command}
    if args.command == "placement-start":
        req["confirm_rerun"] = args.confirm_rerun
    elif args.command == "submit":
        req["text"] = args.text
    elif args.command == "note":
        req["reason"] = args.reason
        req["category"] = args.category
        req["challenge"] = args.challenge
        req["ux_note"] = args.ux_note

    try:
        resp = ensure_daemon_and_send(args, req)
    except BlindHarnessError as exc:
        safe_write_stderr(f"ERROR: {exc}")
        return 1

    if not resp.get("ok"):
        safe_write_stderr(f"ERROR: {resp.get('error', 'command failed')}")
        return 1

    out_text = json.dumps(resp["result"], ensure_ascii=False, indent=2)
    for pat in LEAK_PATTERNS:
        if pat.search(out_text):
            safe_write_stderr("ERROR: blocked internal identifier in output")
            return 1
    sys.stdout.write(out_text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
