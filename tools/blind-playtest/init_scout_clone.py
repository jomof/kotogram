#!/usr/bin/env python3
"""Safe read-only live-DB cloner and Rail 3 (`scout`) initializer.

Strictly:
- NEVER opens or mutates live `~/.gemini/jetski/sidecar_data/kotogram/kotogram/data/learner.redb`.
- Copies it via `shutil.copy2` to an isolated target DB outside `sidecar_data` and verifies
  the source file's mtime, size, and SHA-256 are unchanged.
- Enforces the live-DB kill-switch (exit 2 if target matches live DB or contains `sidecar_data`).
- Probes ONLY a temporary `/tmp/` copy of the cloned DB to detect `profile_id`, `session_id`,
  and `latest_event_ms` so the unplayed clone keeps the exact source SHA-256.
- Extracts `baseline_lps` from the cloned DB for `#2004` (`review_before_lesson`) and writes
  `scout_init.json`, `harness_audit_state.json`, and `player/kg-play` (`chmod +x`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from safety import (  # noqa: E402
    DEFAULT_DB_DIR,
    DEFAULT_PLUGIN_PACK,
    LIVE_SIDECAR_DB,
    check_safe_state_db,
    resolve_kg_bin,
)
from srs_audit import STARTER_LPs, extract_taught_or_placed_lps_from_redb  # noqa: E402

DEFAULT_TARGET_DB = os.path.join(DEFAULT_DB_DIR, "learner-scout.redb")
DEFAULT_RAILS_ROOT = os.path.expanduser(
    "~/.gemini/jetski/brain/cc304341-6cc8-47f9-8f34-08f0b90d5258/scratch/llm-playtest/rails"
)

PROFILE_RE = re.compile(rb'"profile_id"\s*:\s*"([^"\\]{1,128})"')
SESSION_RE = re.compile(rb'"session_id"\s*:\s*"([^"\\]{1,128})"')
TS_MS_RE = re.compile(rb'"server_timestamp_ms"\s*:\s*(\d{10,16})')


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def scan_cloned_db_metadata(cloned_db: str) -> tuple[list[str], list[str], int | None]:
    profiles: dict[str, int] = {}
    sessions: dict[str, int] = {}
    max_ts: int | None = None
    with open(cloned_db, "rb") as fh:
        data = fh.read()

    for m in PROFILE_RE.finditer(data):
        val = m.group(1).decode("utf-8", errors="ignore")
        if val:
            profiles[val] = profiles.get(val, 0) + 1
    for m in SESSION_RE.finditer(data):
        val = m.group(1).decode("utf-8", errors="ignore")
        if val:
            sessions[val] = sessions.get(val, 0) + 1
    for m in TS_MS_RE.finditer(data):
        ts = int(m.group(1))
        if max_ts is None or ts > max_ts:
            max_ts = ts

    ordered_profiles = [k for k, _ in sorted(profiles.items(), key=lambda kv: (-kv[1], kv[0]))]
    ordered_sessions = [k for k, _ in sorted(sessions.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ordered_profiles, ordered_sessions, max_ts


def probe_with_kg_rpc(
    kg_bin: str,
    cloned_db: str,
    pack_path: str,
    candidate_profiles: list[str],
    candidate_sessions: list[str],
) -> tuple[str, str, int | None, dict[str, Any]]:
    probe_db = f"/tmp/d46-scout-probe-{os.getpid()}.redb"
    shutil.copy2(cloned_db, probe_db)
    try:
        profiles_to_try = list(dict.fromkeys([*candidate_profiles, "local"]))
        sessions_to_try = list(dict.fromkeys([*candidate_sessions, "local-main"]))
        best: tuple[int, str, str, int | None, dict[str, Any]] | None = None

        for prof in profiles_to_try:
            cmd = [
                kg_bin,
                "rpc",
                "--engine",
                "core",
                "--strict-server",
                "--enable-admin-inspector",
                "--state-db",
                probe_db,
                "--pack",
                pack_path,
                "--profile",
                prof,
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None
                rpc_id = 0

                def call(method: str, params: dict[str, Any]) -> dict[str, Any]:
                    nonlocal rpc_id
                    rpc_id += 1
                    req = {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"kg rpc EOF on {method}")
                    resp = json.loads(line)
                    if resp.get("error") is not None:
                        raise RuntimeError(f"kg rpc error on {method}: {resp['error']}")
                    return resp["result"]

                summary = call("profile.summary", {})
                total_events = int(summary.get("total_events", 0))
                chosen_session = sessions_to_try[0]
                best_sess_score = -1
                insp_ts: int | None = None

                for sid in sessions_to_try:
                    res = call("session.resume", {"session_id": sid})
                    exists = 1 if res.get("exists") else 0
                    rev = int(res.get("session_rev", 0))
                    score = exists * 1_000_000 + rev
                    if score > best_sess_score:
                        best_sess_score = score
                        chosen_session = sid

                insp = call("admin.srs_inspector", {"session_id": chosen_session})
                for deal in insp.get("recent_deals") or []:
                    ts = deal.get("timestamp_ms")
                    if isinstance(ts, int) and (insp_ts is None or ts > insp_ts):
                        insp_ts = ts
                last_q = insp.get("last_question")
                if isinstance(last_q, dict) and isinstance(last_q.get("timestamp_ms"), int):
                    qts = int(last_q["timestamp_ms"])
                    if insp_ts is None or qts > insp_ts:
                        insp_ts = qts

                sched = summary.get("scheduler") or {}
                safe_summary = {
                    "total_events": total_events,
                    "last_event_seq": summary.get("last_event_seq"),
                    "session_count": summary.get("session_count"),
                    "total_prompts_completed": summary.get("total_prompts_completed"),
                    "vocab_standalone_completed_count": summary.get(
                        "vocab_standalone_completed_count"
                    ),
                    "due_lp_count": sched.get("due_lp_count"),
                    "vocab_due_count": summary.get("vocab_due_count"),
                    "level": summary.get("level"),
                    "level_progress_bps": summary.get("level_progress_bps"),
                    "xp": summary.get("xp"),
                    "xp_to_next_level": summary.get("xp_to_next_level"),
                    "durable_count": summary.get("durable_count"),
                    "score": summary.get("score"),
                }
                if best is None or total_events > best[0]:
                    best = (total_events, prof, chosen_session, insp_ts, safe_summary)
            finally:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=5)

        if best is None:
            raise RuntimeError("failed to probe cloned database")
        _, prof, sess, insp_ts, safe_summary = best
        return prof, sess, insp_ts, safe_summary
    finally:
        if os.path.exists(probe_db):
            os.unlink(probe_db)


def clone_scout_db(
    source_db: str,
    target_db: str,
    pack_path: str,
    kg_bin: str,
    scout_dir: str,
    cli_entrypoint: str | None = None,
) -> dict[str, Any]:
    source_resolved = os.path.realpath(os.path.expanduser(source_db))
    if not os.path.isfile(source_resolved):
        raise FileNotFoundError(f"source DB does not exist: {source_resolved}")

    safe_target = check_safe_state_db(target_db)
    resolved_pack = os.path.realpath(os.path.expanduser(pack_path))
    if not os.path.isfile(resolved_pack):
        raise FileNotFoundError(f"pack.json not found: {resolved_pack}")

    st_before = os.stat(source_resolved)
    src_sha_before = sha256_file(source_resolved)

    os.makedirs(os.path.dirname(safe_target), exist_ok=True)
    shutil.copy2(source_resolved, safe_target)

    st_after = os.stat(source_resolved)
    src_sha_after = sha256_file(source_resolved)
    clone_sha = sha256_file(safe_target)

    if (
        st_before.st_mtime_ns != st_after.st_mtime_ns
        or st_before.st_size != st_after.st_size
        or src_sha_before != src_sha_after
    ):
        raise RuntimeError("live DB changed during copy")
    if clone_sha != src_sha_after:
        raise RuntimeError("cloned DB SHA-256 mismatch")

    cand_profiles, cand_sessions, scanned_latest_ms = scan_cloned_db_metadata(safe_target)
    profile_id, session_id, insp_latest_ms, safe_summary = probe_with_kg_rpc(
        kg_bin=kg_bin,
        cloned_db=safe_target,
        pack_path=resolved_pack,
        candidate_profiles=cand_profiles,
        candidate_sessions=cand_sessions,
    )

    scanned_lps = extract_taught_or_placed_lps_from_redb(safe_target, profile_id=profile_id)
    baseline_lps = sorted(set(STARTER_LPs) | set(scanned_lps.get("taught_or_placed_lps") or []))

    latest_event_ms = max(
        v for v in (scanned_latest_ms, insp_latest_ms, 0) if v is not None
    )
    current_wall_ms = int(time.time() * 1000)
    initial_ms = max(latest_event_ms + 1_000, current_wall_ms)
    cloned_at_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    scout_dir = os.path.realpath(scout_dir)
    player_dir = os.path.join(scout_dir, "player")
    os.makedirs(player_dir, exist_ok=True)

    init_meta = {
        "rail": "scout",
        "profile_id": profile_id,
        "session_id": session_id,
        "latest_event_ms": latest_event_ms,
        "current_wall_ms": current_wall_ms,
        "initial_ms": initial_ms,
        "source_clone_sha256": clone_sha,
        "cloned_at_utc": cloned_at_utc,
        "baseline_lp_count": len(baseline_lps),
        "baseline_lps": baseline_lps,
        "baseline_vocab_lps": scanned_lps.get("vocab_lps") or [],
        "baseline_placed_lps": scanned_lps.get("placed_lps") or [],
        "probe_summary": safe_summary,
    }
    init_path = os.path.join(scout_dir, "scout_init.json")
    with open(init_path, "w", encoding="utf-8") as fh:
        json.dump(init_meta, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    audit_state_path = os.path.join(scout_dir, "harness_audit_state.json")
    audit_state = {
        "rail": "scout",
        "taught_or_placed_lps": baseline_lps,
        "baseline_loaded": True,
        "active_turn": None,
    }
    with open(audit_state_path, "w", encoding="utf-8") as fh:
        json.dump(audit_state, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    cli_script = os.path.realpath(
        cli_entrypoint or os.path.join(SCRIPT_DIR, "kg_blind_play.py")
    )
    kg_play_path = os.path.join(player_dir, "kg-play")
    kg_play_script = f"""#!/usr/bin/env bash
set -euo pipefail

exec python3 {json.dumps(cli_script)} \\
  --rail scout \\
  --state-dir {json.dumps(scout_dir)} \\
  --state-db {json.dumps(safe_target)} \\
  --pack {json.dumps(resolved_pack)} \\
  --kg-bin {json.dumps(kg_bin)} \\
  --profile {json.dumps(profile_id)} \\
  --session-id {json.dumps(session_id)} \\
  --initial-ms {initial_ms} \\
  "$@"
"""
    with open(kg_play_path, "w", encoding="utf-8") as fh:
        fh.write(kg_play_script)
    os.chmod(kg_play_path, 0o755)

    if sha256_file(safe_target) != clone_sha:
        raise RuntimeError("cloned DB modified unexpectedly")

    return init_meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone live learner DB read-only for Rail 3 (scout).")
    parser.add_argument("--source-db", default=LIVE_SIDECAR_DB)
    parser.add_argument("--target-db", default=DEFAULT_TARGET_DB)
    parser.add_argument("--pack", default=DEFAULT_PLUGIN_PACK)
    parser.add_argument("--kg-bin", default=None)
    parser.add_argument("--scout-dir", default=os.path.join(DEFAULT_RAILS_ROOT, "scout"))
    args = parser.parse_args()

    kg_bin = resolve_kg_bin(args.kg_bin)
    init_meta = clone_scout_db(
        source_db=args.source_db,
        target_db=args.target_db,
        pack_path=args.pack,
        kg_bin=kg_bin,
        scout_dir=args.scout_dir,
    )
    print(json.dumps(init_meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
