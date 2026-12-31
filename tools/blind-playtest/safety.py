#!/usr/bin/env python3
"""Shared safety boundaries, allowlists, and live-DB kill-switches for blind playtesting."""

from __future__ import annotations

import os
import re
import shutil
import sys
from typing import Any

SUPPORTED_RAILS = ("day1", "placement", "scout")

DEFAULT_DB_DIR = "/usr/local/google/home/jomof/.cache/kotogram-d40-playtest"
DEFAULT_PLUGIN_BIN = os.path.expanduser("~/.gemini/config/plugins/kotogram/bin/kg")
DEFAULT_PLUGIN_PACK = os.path.expanduser("~/.gemini/config/plugins/kotogram/data/pack.json")
DEFAULT_RELEASE_BIN = "/usr/local/google/home/jomof/.cache/kotogram-w-impl-d40-harness/release/kg"

LIVE_SIDECAR_DB = os.path.realpath(
    os.path.expanduser("~/.gemini/jetski/sidecar_data/kotogram/kotogram/data/learner.redb")
)
LIVE_SIDECAR_DIR = os.path.dirname(LIVE_SIDECAR_DB)

FORBIDDEN_KEYS = {
    "prompt_id",
    "lp_id",
    "target_lp",
    "lp_evidence",
    "recorded_evidence",
    "closure_evidence",
    "profile_id",
    "session_id",
    "session_rev",
    "corpus_ticket_id",
    "recent_action_request_ids",
    "symbolic_fixture",
    "rubric_points",
    "rubric_points_eligible",
    "fixture_kind",
    "placement_id",
    "seed_salt",
    "items",
    # D46: internal SRS / FSRS / inspector fields that must never reach the player
    "affected_lps",
    "side_effects",
    "last_question",
    "active_lp_fsrs",
    "srs_update_eligible",
    "srs_rating",
    "lapse_source",
    "mastery_before",
    "mastery_after",
    "stability",
    "stability_days_before",
    "stability_days_after",
    "stability_delta_days",
    "difficulty",
    "difficulty_before",
    "difficulty_after",
    "retrievability",
    "due_at_ms_before",
    "due_at_ms_after",
    "next_due_at_ms",
    "last_review_at_ms",
    "lapses",
    "reviews",
    "evidence",
    "direction",
    "track",
}

# Note: "track" is used inside allowlisted `placement` metadata (`placement.track`: "grammar"/"vocab"),
# so FORBIDDEN_KEYS cannot blindly ban "track" inside `placement`! Keep `placement.track` safe by
# checking context or keeping "track" out of global FORBIDDEN_KEYS and banning raw SRS keys explicitly.
FORBIDDEN_KEYS.discard("track")

LEAK_PATTERNS = [
    re.compile(r"\blp:[a-z0-9_.-]+", re.IGNORECASE),
    re.compile(r"\bst:[a-z0-9_./-]+", re.IGNORECASE),
    re.compile(r"\.redb\b", re.IGNORECASE),
    re.compile(r"pack\.json", re.IGNORECASE),
    re.compile(r"/projects/kotogram", re.IGNORECASE),
    re.compile(r"sidecar_data", re.IGNORECASE),
    re.compile(r"\bplc_[a-z0-9_-]+", re.IGNORECASE),
]

RAIL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


class BlindHarnessError(Exception):
    """Sanitized wrapper error safe to emit to the blind player."""


def sanitize_text_for_leak(text: str) -> str:
    for pat in LEAK_PATTERNS:
        if pat.search(text):
            return "blocked internal identifier in output"
    return text


def safe_write_stderr(msg: str) -> None:
    clean = sanitize_text_for_leak(msg.strip())
    if not clean.startswith("ERROR:"):
        clean = f"ERROR: {clean}"
    sys.stderr.write(clean + "\n")


def validate_rail_name(rail: str, restrict_supported: bool = True) -> str:
    cleaned = rail.strip()
    if not RAIL_NAME_RE.match(cleaned):
        raise BlindHarnessError("invalid rail name")
    if restrict_supported and cleaned not in SUPPORTED_RAILS:
        raise BlindHarnessError(
            f"unsupported rail {cleaned!r}; allowed rails: {', '.join(SUPPORTED_RAILS)}"
        )
    return cleaned


def is_unsafe_live_db_path(path: str) -> bool:
    expanded = os.path.expanduser(path)
    resolved = os.path.realpath(expanded)
    raw_norm = os.path.normpath(os.path.abspath(expanded))
    for candidate in (resolved, raw_norm):
        low = candidate.lower()
        if candidate == LIVE_SIDECAR_DB or candidate == LIVE_SIDECAR_DIR:
            return True
        if "sidecar_data" in low:
            return True
        # Parent-directory or sibling-file trick inside live sidecar data dir
        if candidate.startswith(LIVE_SIDECAR_DIR + os.sep):
            return True
    return False


def check_safe_state_db(state_db: str) -> str:
    if is_unsafe_live_db_path(state_db):
        safe_write_stderr("ERROR: refused target state path (live-DB safety guard)")
        sys.exit(2)
    return os.path.realpath(os.path.expanduser(state_db))


def check_safe_ledger(path: str) -> str:
    resolved = os.path.realpath(os.path.expanduser(path))
    if "mistake-mining" in resolved.lower() or "sidecar_data" in resolved.lower():
        safe_write_stderr("ERROR: refused live mistake-mining ledger path")
        sys.exit(2)
    return resolved


def resolve_kg_bin(explicit: str | None = None) -> str:
    candidates = [
        explicit,
        os.environ.get("KG_BIN"),
        DEFAULT_PLUGIN_BIN,
        DEFAULT_RELEASE_BIN,
        shutil.which("kg"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise BlindHarnessError("engine binary is unavailable")


def sanitize_outbound(obj: Any) -> Any:
    """Enforce zero-leak regex guard and forbidden-key check across all outbound JSON."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise BlindHarnessError(f"blocked forbidden outbound field: {k}")
            out[k] = sanitize_outbound(v)
        return out
    if isinstance(obj, list):
        return [sanitize_outbound(item) for item in obj]
    if isinstance(obj, str):
        for pat in LEAK_PATTERNS:
            if pat.search(obj):
                raise BlindHarnessError("blocked internal identifier in outbound payload")
        return obj
    return obj
