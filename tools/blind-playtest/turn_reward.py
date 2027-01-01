#!/usr/bin/env python3
"""D46 / D47 Section 4-6.5 coarse `turn_reward` projection and schema validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_CARDS = {
    "one_shot",
    "clean_partial",
    "assisted",
    "shown",
    "moved_on",
    "set_aside",
}

VALID_TIERS = {
    "nudged",
    "stronger",
    "solid",
    "durable_mastery",
    "back_soon",
}

TIER_CHIP_TEXT = {
    "nudged": "a little stronger",
    "stronger": "stronger",
    "solid": "solid",
    "durable_mastery": "long term",
    "back_soon": "back soon",
}

VALID_REASONS = {
    "one_shot",
    "clean_partial",
    "clean_slot",
    "implicit_supporting",
    "lapse_this_turn",
    "lapse_prior_try",
    "hint_or_reveal",
}

OUTCOME_TO_CARD = {
    "clean_one_shot": "one_shot",
    "partial": "clean_partial",
    "assisted": "assisted",
    "given_up": "shown",
    "moved_on": "moved_on",
    "abstained": "set_aside",
}

CARD_OPENING = {
    "one_shot": "Complete.",
    "assisted": "Complete.",
    "clean_partial": "Complete in parts.",
    "shown": "Shown.",
}

SUPPORTING_GAIN_SORT_RANK = {
    "durable_mastery": 1,
    "solid": 2,
    "stronger": 3,
    "nudged": 4,
}

VALID_RATINGS = {"again", "hard", "good"}

TOP_LEVEL_KEYS = {"v", "card", "summary", "detail", "changes", "more_supporting"}
CHANGE_KEYS = {"role", "label", "tier", "text", "reason", "durable_promoted"}


@dataclass
class ProjectionResult:
    turn_reward: dict[str, Any] | None
    anomalies: list[dict[str, Any]] = field(default_factory=list)
    withheld_items: list[dict[str, Any]] = field(default_factory=list)
    fallback_used: bool = False


def _has_internal_label_prefix(label: str) -> bool:
    low = label.strip().lower()
    return not low or low.startswith("lp:") or low.startswith("st:")


def _fallback_rating(evidence: str, outcome: str) -> str | None:
    if evidence == "implicit_hard":
        return "hard"
    if evidence == "implicit_good":
        return "good"
    if evidence in ("unaided_correct", "vocab_standalone_recall"):
        return "hard" if outcome == "partial" else "good"
    if evidence in ("unaided_error", "vocab_standalone_error"):
        return "again"
    return None


def _compute_gain_tier(
    item: dict[str, Any],
    rating: str,
    evidence: str,
) -> str:
    mastery_before = str(item.get("mastery_before") or "")
    mastery_after = str(item.get("mastery_after") or "")
    track = str(item.get("track") or "")
    is_vocab_drill = track == "standalone_vocab" or evidence == "vocab_standalone_recall"

    # Section 4: Vocabulary drills never reach durable_mastery.
    if not is_vocab_drill and mastery_after == "durable" and mastery_before != "durable":
        return "durable_mastery"

    s_before = item.get("stability_days_before")
    s_after = item.get("stability_days_after")
    small_growth = (
        isinstance(s_before, (int, float))
        and s_before > 0
        and isinstance(s_after, (int, float))
        and s_after < 1.25 * s_before
    )
    if rating == "hard" or small_growth:
        return "nudged"

    # Section 4: Supporting vocabulary credit (D43, Good) lowers solid -> stronger.
    if (
        rating == "good"
        and isinstance(s_after, (int, float))
        and s_after >= 7.0
        and evidence != "implicit_good"
    ):
        return "solid"

    return "stronger"


def _compute_lapse_reason(
    item: dict[str, Any],
    card: str,
    activity_channel: str,
) -> tuple[str, bool]:
    lapse_source = item.get("lapse_source")
    if lapse_source == "reveal":
        return "hint_or_reveal", False
    if lapse_source == "try":
        return ("lapse_this_turn" if card == "shown" else "lapse_prior_try"), False

    # Section 6.2 Step 8 fallback when lapse_source is absent
    is_vocab = item.get("track") == "standalone_vocab" or activity_channel == "vocab_standalone"
    is_sentence_target = not is_vocab and item.get("role") == "target"
    if card == "shown":
        if is_sentence_target:
            return "hint_or_reveal", True
        return "lapse_this_turn", True
    return "lapse_prior_try", True


def validate_turn_reward_schema(obj: dict[str, Any] | None) -> None:
    """Validate strictly against Section 6.1 JSON schema."""
    if obj is None:
        return
    if not isinstance(obj, dict):
        raise ValueError("turn_reward must be dict or None")
    if set(obj.keys()) != TOP_LEVEL_KEYS:
        raise ValueError(f"unexpected turn_reward keys: {sorted(obj.keys())}")
    if obj["v"] != 1 or type(obj["v"]) is not int:
        raise ValueError("turn_reward.v must be 1")
    if obj["card"] not in VALID_CARDS:
        raise ValueError(f"invalid turn_reward.card: {obj['card']!r}")
    summary = obj["summary"]
    if not isinstance(summary, str) or not (1 <= len(summary) <= 120):
        raise ValueError("turn_reward.summary must be 1..120 chars")
    detail = obj["detail"]
    if detail is not None and (not isinstance(detail, str) or len(detail) > 120):
        raise ValueError("turn_reward.detail must be None or <= 120 chars")
    changes = obj["changes"]
    if not isinstance(changes, list) or len(changes) > 3:
        raise ValueError("turn_reward.changes must be list with <= 3 items")
    more = obj["more_supporting"]
    if type(more) is not int or more < 0:
        raise ValueError("turn_reward.more_supporting must be non-negative int")
    for ch in changes:
        if not isinstance(ch, dict) or set(ch.keys()) != CHANGE_KEYS:
            raise ValueError(f"invalid change keys: {ch!r}")
        if ch["role"] not in ("primary", "supporting"):
            raise ValueError(f"invalid change role: {ch['role']!r}")
        label = ch["label"]
        if not isinstance(label, str) or not (1 <= len(label) <= 24):
            raise ValueError(f"invalid change label: {label!r}")
        tier = ch["tier"]
        if tier not in VALID_TIERS:
            raise ValueError(f"invalid change tier: {tier!r}")
        expected_text = f"{label} · {TIER_CHIP_TEXT[tier]}"
        if ch["text"] != expected_text:
            raise ValueError(f"change.text mismatch: {ch['text']!r} != {expected_text!r}")
        if ch["reason"] not in VALID_REASONS:
            raise ValueError(f"invalid change reason: {ch['reason']!r}")
        if type(ch["durable_promoted"]) is not bool or ch["durable_promoted"] != (
            tier == "durable_mastery"
        ):
            raise ValueError("invalid change.durable_promoted")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def project_turn_reward(
    last_question: dict[str, Any] | None,
    closed_prompt_id: str | None = None,
) -> ProjectionResult:
    """Project `last_question` from `admin.srs_inspector` into coarse `turn_reward`."""
    if not isinstance(last_question, dict):
        return ProjectionResult(
            turn_reward=None,
            anomalies=[{"detector": "missing_last_question", "reason": "last_question is absent"}],
        )

    lq_prompt_id = last_question.get("prompt_id")
    if closed_prompt_id is not None and lq_prompt_id != closed_prompt_id:
        return ProjectionResult(
            turn_reward=None,
            anomalies=[
                {
                    "detector": "prompt_id_mismatch",
                    "closed_prompt_id": closed_prompt_id,
                    "last_question_prompt_id": lq_prompt_id,
                }
            ],
        )

    side_effects = last_question.get("side_effects") or []
    if any(str(se) == "Placement turn" for se in side_effects):
        return ProjectionResult(turn_reward=None)

    outcome = str(last_question.get("outcome") or "")
    card = OUTCOME_TO_CARD.get(outcome)
    if card is None:
        return ProjectionResult(
            turn_reward=None,
            anomalies=[{"detector": "unknown_outcome", "outcome": outcome}],
        )

    if card == "moved_on":
        out = {
            "v": 1,
            "card": "moved_on",
            "summary": "Moved on.",
            "detail": None,
            "changes": [],
            "more_supporting": 0,
        }
        validate_turn_reward_schema(out)
        return ProjectionResult(turn_reward=out)

    if card == "set_aside":
        out = {
            "v": 1,
            "card": "set_aside",
            "summary": "Set aside for review.",
            "detail": None,
            "changes": [],
            "more_supporting": 0,
        }
        validate_turn_reward_schema(out)
        return ProjectionResult(turn_reward=out)

    activity_channel = str(last_question.get("activity_channel") or "")
    affected_lps = last_question.get("affected_lps") or []

    fallback_used = False
    withheld_items: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    assigned_primary = False

    for idx, item in enumerate(affected_lps):
        if not isinstance(item, dict):
            continue
        evidence = str(item.get("evidence") or "")
        direction = str(item.get("direction") or "flat")
        if direction == "flat":
            continue
        raw_rating = item.get("srs_rating")
        if raw_rating in VALID_RATINGS:
            rating: str | None = str(raw_rating)
        else:
            if evidence not in ("exposed_only", "unobserved", "vocab_standalone_exposed"):
                fallback_used = True
            rating = _fallback_rating(evidence, outcome)

        label = str(item.get("label") or "")
        if _has_internal_label_prefix(label):
            withheld_items.append({"item": item, "reason": "internal_or_missing_label"})
            anomalies.append(
                {
                    "detector": "internal_or_missing_label",
                    "lp_id": item.get("lp_id"),
                    "label": label,
                }
            )
            continue

        if rating == "again" and direction == "down":
            tier = "back_soon"
            reason, lapse_fb = _compute_lapse_reason(item, card, activity_channel)
            if lapse_fb:
                fallback_used = True
        elif rating in ("hard", "good") and direction == "up":
            tier = _compute_gain_tier(item, rating, evidence)
            if evidence in ("implicit_hard", "implicit_good"):
                reason = "implicit_supporting"
            elif card == "one_shot":
                reason = "one_shot"
            elif card == "clean_partial":
                reason = "clean_partial"
            else:
                reason = "clean_slot"
        else:
            withheld_items.append({"item": item, "reason": "direction_contradicts_evidence"})
            anomalies.append(
                {
                    "detector": "withheld_direction_mismatch",
                    "lp_id": item.get("lp_id"),
                    "evidence": evidence,
                    "rating": rating,
                    "direction": direction,
                }
            )
            continue

        raw_role = str(item.get("role") or "")
        if raw_role == "target" and not assigned_primary:
            role = "primary"
            assigned_primary = True
        else:
            role = "supporting"

        safe_label = _truncate(label, 24)
        kept.append(
            {
                "role": role,
                "label": safe_label,
                "tier": tier,
                "text": f"{safe_label} · {TIER_CHIP_TEXT[tier]}",
                "reason": reason,
                "durable_promoted": tier == "durable_mastery",
                "_engine_idx": idx,
            }
        )

    def _sort_key(entry: dict[str, Any]) -> tuple[int, int, int]:
        if entry["role"] == "primary":
            return (0, 0, entry["_engine_idx"])
        if entry["tier"] == "back_soon":
            return (1, 0, entry["_engine_idx"])
        return (2, SUPPORTING_GAIN_SORT_RANK[entry["tier"]], entry["_engine_idx"])

    kept.sort(key=_sort_key)

    changes: list[dict[str, Any]] = []
    used_labels: set[str] = set()
    supporting_kept = 0
    more_supporting = 0

    for entry in kept:
        lbl = entry["label"]
        if lbl in used_labels:
            continue
        clean_entry = {
            "role": entry["role"],
            "label": lbl,
            "tier": entry["tier"],
            "text": entry["text"],
            "reason": entry["reason"],
            "durable_promoted": entry["durable_promoted"],
        }
        if entry["role"] == "primary":
            used_labels.add(lbl)
            changes.append(clean_entry)
        else:
            if supporting_kept < 2:
                used_labels.add(lbl)
                changes.append(clean_entry)
                supporting_kept += 1
            else:
                more_supporting += 1

    opening = CARD_OPENING[card]
    detail: str | None = None

    first_lapse = next((c for c in changes if c["tier"] == "back_soon"), None)
    first_durable = next((c for c in changes if c["tier"] == "durable_mastery"), None)

    if first_lapse is not None and first_lapse["reason"] == "lapse_prior_try":
        summary = f"{opening} {first_lapse['label']} comes back soon: an earlier try missed it."
        detail = "Your finished answer was right. The schedule keeps the earlier miss."
    elif first_lapse is not None:
        summary = f"{opening} {first_lapse['label']} comes back soon."
    elif first_durable is not None:
        summary = f"{opening} {first_durable['label']} is now remembered long term."
    elif changes and changes[0]["reason"] == "clean_partial":
        summary = f"{opening} Lighter boost for {changes[0]['label']}."
        detail = "Long term needs the whole answer in one go."
    elif changes:
        ch0 = changes[0]
        summary = f"{opening} {ch0['label']} is {TIER_CHIP_TEXT[ch0['tier']]}."
    elif withheld_items:
        summary = opening
    else:
        summary = f"{opening} No review change."

    out = {
        "v": 1,
        "card": card,
        "summary": _truncate(summary, 120),
        "detail": _truncate(detail, 120) if detail is not None else None,
        "changes": changes,
        "more_supporting": more_supporting,
    }
    validate_turn_reward_schema(out)
    return ProjectionResult(
        turn_reward=out,
        anomalies=anomalies,
        withheld_items=withheld_items,
        fallback_used=fallback_used,
    )
