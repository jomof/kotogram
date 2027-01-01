#!/usr/bin/env python3
"""Gate-tied refresh helper for the 3 blind playtest rails (`day1`, `placement`, `scout`).

Stops any running rail daemons cleanly, refreshes wrappers onto the target Gate's
`pack.json` and `kg` binary, optionally performs a safe read-only re-clone of
`scout` from live `learner.redb`, and records per-rail `rail_manifest.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from init_scout_clone import clone_scout_db, sha256_file  # noqa: E402
from safety import (  # noqa: E402
    DEFAULT_DB_DIR,
    DEFAULT_PLUGIN_PACK,
    LIVE_SIDECAR_DB,
    SUPPORTED_RAILS,
    check_safe_state_db,
    resolve_kg_bin,
    validate_rail_name,
)

DEFAULT_RAILS_ROOT = os.path.expanduser(
    "~/.gemini/jetski/brain/cc304341-6cc8-47f9-8f34-08f0b90d5258/scratch/llm-playtest/rails"
)
DEFAULT_INITIAL_MS = 1_700_000_000_000


def _stop_daemon(
    cli_script: str,
    rail: str,
    state_dir: str,
    state_db: str,
    pack_path: str,
    kg_bin: str,
) -> None:
    subprocess.run(
        [
            sys.executable,
            cli_script,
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
            "stop-daemon",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def _write_wrapper(
    player_dir: str,
    cli_script: str,
    rail: str,
    state_dir: str,
    state_db: str,
    pack_path: str,
    kg_bin: str,
    profile_id: str,
    session_id: str,
    initial_ms: int,
) -> str:
    os.makedirs(player_dir, exist_ok=True)
    kg_play_path = os.path.join(player_dir, "kg-play")
    script = f"""#!/usr/bin/env bash
set -euo pipefail

exec python3 {json.dumps(cli_script)} \\
  --rail {json.dumps(rail)} \\
  --state-dir {json.dumps(state_dir)} \\
  --state-db {json.dumps(state_db)} \\
  --pack {json.dumps(pack_path)} \\
  --kg-bin {json.dumps(kg_bin)} \\
  --profile {json.dumps(profile_id)} \\
  --session-id {json.dumps(session_id)} \\
  --initial-ms {initial_ms} \\
  "$@"
"""
    with open(kg_play_path, "w", encoding="utf-8") as fh:
        fh.write(script)
    os.chmod(kg_play_path, 0o755)
    return kg_play_path


def _clear_rail_state_files(state_dir: str) -> None:
    for fname in (
        "clock_state.json",
        "session_state.json",
        "harness_audit_state.json",
        "srs-deltas.jsonl",
        "anomalies.jsonl",
    ):
        fpath = os.path.join(state_dir, fname)
        if os.path.exists(fpath):
            os.unlink(fpath)


def refresh_rails(
    rails: list[str],
    rails_root: str,
    db_dir: str,
    pack_path: str,
    kg_bin: str,
    reclone_scout: bool = False,
    reset_fresh: bool = False,
    source_db: str = LIVE_SIDECAR_DB,
) -> dict[str, Any]:
    validated = [validate_rail_name(r) for r in rails]
    resolved_pack = os.path.realpath(os.path.expanduser(pack_path))
    if not os.path.isfile(resolved_pack):
        raise FileNotFoundError(f"pack.json not found: {resolved_pack}")
    resolved_bin = resolve_kg_bin(kg_bin)
    cli_script = os.path.realpath(os.path.join(SCRIPT_DIR, "kg_blind_play.py"))
    rails_root = os.path.realpath(os.path.expanduser(rails_root))
    db_dir = os.path.realpath(os.path.expanduser(db_dir))

    pack_sha = sha256_file(resolved_pack)
    bin_sha = sha256_file(resolved_bin)
    refreshed_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_rails: dict[str, Any] = {}
    for rail in validated:
        state_dir = os.path.join(rails_root, rail)
        db_name = "learner-hydrogen.redb" if rail == "day1" else f"learner-{rail}.redb"
        state_db = check_safe_state_db(os.path.join(db_dir, db_name))
        os.makedirs(state_dir, exist_ok=True)
        os.makedirs(os.path.dirname(state_db), exist_ok=True)

        _stop_daemon(cli_script, rail, state_dir, state_db, resolved_pack, resolved_bin)

        if rail == "scout" and reclone_scout:
            _clear_rail_state_files(state_dir)
            scout_meta = clone_scout_db(
                source_db=source_db,
                target_db=state_db,
                pack_path=resolved_pack,
                kg_bin=resolved_bin,
                scout_dir=state_dir,
                cli_entrypoint=cli_script,
            )
            profile_id = scout_meta["profile_id"]
            session_id = scout_meta["session_id"]
            initial_ms = int(scout_meta["initial_ms"])
        else:
            if reset_fresh and rail in ("day1", "placement"):
                _clear_rail_state_files(state_dir)
                if os.path.exists(state_db):
                    os.unlink(state_db)

            if rail == "scout":
                scout_init_path = os.path.join(state_dir, "scout_init.json")
                if os.path.isfile(scout_init_path):
                    with open(scout_init_path, "r", encoding="utf-8") as fh:
                        sm = json.load(fh)
                    profile_id = str(sm.get("profile_id") or "local")
                    session_id = str(sm.get("session_id") or "local-main")
                    initial_ms = int(sm.get("initial_ms") or DEFAULT_INITIAL_MS)
                else:
                    profile_id = "local"
                    session_id = "local-main"
                    initial_ms = DEFAULT_INITIAL_MS
            else:
                profile_id = f"hydrogen-{rail}"
                session_id = f"{rail}-main"
                initial_ms = DEFAULT_INITIAL_MS

        wrapper_path = _write_wrapper(
            player_dir=os.path.join(state_dir, "player"),
            cli_script=cli_script,
            rail=rail,
            state_dir=state_dir,
            state_db=state_db,
            pack_path=resolved_pack,
            kg_bin=resolved_bin,
            profile_id=profile_id,
            session_id=session_id,
            initial_ms=initial_ms,
        )

        manifest = {
            "rail": rail,
            "state_dir": state_dir,
            "state_db": state_db,
            "wrapper": wrapper_path,
            "pack_path": resolved_pack,
            "pack_sha256": pack_sha,
            "kg_bin": resolved_bin,
            "kg_bin_sha256": bin_sha,
            "profile_id": profile_id,
            "session_id": session_id,
            "initial_ms": initial_ms,
            "recloned_scout": bool(rail == "scout" and reclone_scout),
            "reset_fresh": bool(reset_fresh and rail in ("day1", "placement")),
            "refreshed_at_utc": refreshed_at,
        }
        with open(os.path.join(state_dir, "rail_manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        out_rails[rail] = manifest

    return {
        "refreshed_at_utc": refreshed_at,
        "pack_sha256": pack_sha,
        "kg_bin_sha256": bin_sha,
        "rails": out_rails,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate-tied refresh helper for day1, placement, and scout playtest rails."
    )
    parser.add_argument("--rails", nargs="+", default=list(SUPPORTED_RAILS))
    parser.add_argument("--rails-root", default=DEFAULT_RAILS_ROOT)
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR)
    parser.add_argument("--pack", default=DEFAULT_PLUGIN_PACK)
    parser.add_argument("--kg-bin", default=None)
    parser.add_argument("--source-db", default=LIVE_SIDECAR_DB)
    parser.add_argument(
        "--reclone-scout",
        action="store_true",
        help="Safely re-clone live learner.redb (read-only) for the scout rail.",
    )
    parser.add_argument(
        "--reset-fresh",
        action="store_true",
        help="Reset day1/placement isolated DB and harness state for a fresh post-gate run.",
    )
    args = parser.parse_args()

    result = refresh_rails(
        rails=args.rails,
        rails_root=args.rails_root,
        db_dir=args.db_dir,
        pack_path=args.pack,
        kg_bin=args.kg_bin or resolve_kg_bin(None),
        reclone_scout=args.reclone_scout,
        reset_fresh=args.reset_fresh,
        source_db=args.source_db,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
