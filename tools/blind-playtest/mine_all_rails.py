#!/usr/bin/env python3
"""Shared D25 + D34 + D46 multi-rail miner across `day1`, `placement`, and `scout`.

Runs BOTH:
- `kg corpus export-mistakes` -> `mining/mistakes-<rail>.json` (seen ledger: `mining/seen-<rail>.json`)
- `kg corpus mine-play --now-ms <rail_now_ms>` -> `mining/play-mine-<rail>.json`
  (seen ledger: `mining/play-seen-<rail>.json`)
AND aggregates hidden D46 `anomalies.jsonl` + `srs-deltas.jsonl` summaries per rail into
`combined-mining-summary.json` for post-gate triage.

Strictly NEVER touches live `learner.redb` or live `mistake-mining/seen.json`.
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

from safety import (  # noqa: E402
    DEFAULT_DB_DIR,
    DEFAULT_PLUGIN_PACK,
    SUPPORTED_RAILS,
    check_safe_ledger,
    check_safe_state_db,
    resolve_kg_bin,
    validate_rail_name,
)

DEFAULT_RAILS_ROOT = os.path.expanduser(
    "~/.gemini/jetski/brain/cc304341-6cc8-47f9-8f34-08f0b90d5258/scratch/llm-playtest/rails"
)


def read_rail_now_ms(rail: str, state_dir: str, fallback_ms: int | None = None) -> int:
    clock_file = os.path.join(state_dir, "clock_state.json")
    if os.path.isfile(clock_file):
        with open(clock_file, "r", encoding="utf-8") as fh:
            return int(json.load(fh)["now_ms"])
    if rail == "scout":
        scout_init = os.path.join(state_dir, "scout_init.json")
        if os.path.isfile(scout_init):
            with open(scout_init, "r", encoding="utf-8") as fh:
                return int(json.load(fh)["initial_ms"])
    if fallback_ms is not None:
        return fallback_ms
    return 1_700_000_000_000


def summarize_rail_audit(state_dir: str, max_examples: int = 10) -> dict[str, Any]:
    deltas_path = os.path.join(state_dir, "srs-deltas.jsonl")
    anomalies_path = os.path.join(state_dir, "anomalies.jsonl")

    settled_logged = 0
    fallback_used_count = 0
    withheld_total = 0
    if os.path.isfile(deltas_path):
        with open(deltas_path, "r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                settled_logged += 1
                if row.get("fallback_used"):
                    fallback_used_count += 1
                withheld_total += int(row.get("withheld_count") or 0)

    anomalies_count = 0
    by_detector: dict[str, int] = {}
    samples: list[dict[str, Any]] = []
    seen_sample_keys: set[tuple[str, str, str]] = set()
    if os.path.isfile(anomalies_path):
        with open(anomalies_path, "r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                anomalies_count += 1
                det = str(row.get("detector") or "unknown")
                by_detector[det] = by_detector.get(det, 0) + 1
                sample_key = (det, str(row.get("lp_id") or ""), str(row.get("subkind") or ""))
                if sample_key not in seen_sample_keys and len(samples) < max_examples:
                    seen_sample_keys.add(sample_key)
                    samples.append(
                        {
                            "detector": det,
                            "severity": row.get("severity"),
                            "turn_id": row.get("turn_id"),
                            "prompt_id": row.get("prompt_id"),
                            "lp_id": row.get("lp_id"),
                            "subkind": row.get("subkind"),
                        }
                    )

    return {
        "settled_deltas_logged": settled_logged,
        "fallback_used_count": fallback_used_count,
        "withheld_items_total": withheld_total,
        "anomalies_count": anomalies_count,
        "anomalies_by_detector": by_detector,
        "sample_anomalies": samples,
    }


def mine_rail(
    rail: str,
    state_dir: str,
    db_path: str,
    pack_path: str,
    mining_dir: str,
    kg_bin: str,
    min_profiles: int,
) -> dict[str, Any]:
    db_path = check_safe_state_db(db_path)
    audit_summary = summarize_rail_audit(state_dir)
    if not os.path.isfile(db_path):
        return {
            "rail": rail,
            "status": "skipped_missing_db",
            "db_path": db_path,
            "audit": audit_summary,
        }

    now_ms = read_rail_now_ms(rail, state_dir)
    seen_mistakes = check_safe_ledger(os.path.join(mining_dir, f"seen-{rail}.json"))
    mistakes_out = os.path.join(mining_dir, f"mistakes-{rail}.json")
    seen_play = check_safe_ledger(os.path.join(mining_dir, f"play-seen-{rail}.json"))
    play_out = os.path.join(mining_dir, f"play-mine-{rail}.json")

    cmd_mistakes = [
        kg_bin,
        "corpus",
        "export-mistakes",
        "--db",
        db_path,
        "--pack",
        pack_path,
        "--min-profiles",
        str(min_profiles),
        "--seen-ledger",
        seen_mistakes,
        "--update-seen-ledger",
        "--out",
        mistakes_out,
    ]
    cmd_play = [
        kg_bin,
        "corpus",
        "mine-play",
        "--db",
        db_path,
        "--pack",
        pack_path,
        "--min-profiles",
        str(min_profiles),
        "--now-ms",
        str(now_ms),
        "--lookahead-hours",
        "72",
        "--recency-days",
        "14",
        "--recency-turns",
        "50",
        "--max-pairs",
        "25",
        "--seen-ledger",
        seen_play,
        "--update-seen-ledger",
        "--out",
        play_out,
    ]

    r1 = subprocess.run(cmd_mistakes, check=False, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"[{rail}] export-mistakes failed:\n{r1.stderr}\n{r1.stdout}")

    r2 = subprocess.run(cmd_play, check=False, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"[{rail}] mine-play failed:\n{r2.stderr}\n{r2.stdout}")

    with open(mistakes_out, "r", encoding="utf-8") as fh:
        m_data = json.load(fh)
    with open(play_out, "r", encoding="utf-8") as fh:
        p_data = json.load(fh)

    return {
        "rail": rail,
        "status": "ok",
        "now_ms": now_ms,
        "db_path": db_path,
        "mistakes_export": {
            "out": mistakes_out,
            "seen_ledger": seen_mistakes,
            "cluster_count": m_data.get("cluster_count", len(m_data.get("clusters", []))),
            "total_rejects": m_data.get("total_rejects", 0),
        },
        "play_mine": {
            "out": play_out,
            "seen_ledger": seen_play,
            "anti_repetition_count": len(p_data.get("anti_repetition", [])),
            "co_target_pairs_count": len(p_data.get("co_target_pairs", [])),
            "friction_hotspots_count": len(p_data.get("friction_hotspots", [])),
        },
        "audit": audit_summary,
    }


def rail_locations(rail: str, rails_root: str, db_dir: str) -> tuple[str, str]:
    if rail == "day1":
        # Support either `<rails_root>/day1` or legacy parent dir if present
        day1_dir = os.path.join(rails_root, "day1")
        if os.path.isdir(day1_dir) or not os.path.isfile(
            os.path.join(os.path.dirname(rails_root), "clock_state.json")
        ):
            state_dir = day1_dir
        else:
            state_dir = os.path.dirname(rails_root)
        return state_dir, os.path.join(db_dir, "learner-hydrogen.redb")
    return os.path.join(rails_root, rail), os.path.join(db_dir, f"learner-{rail}.redb")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-rail D25 + D34 + D46 miner across day1, placement, scout."
    )
    parser.add_argument("--rails", nargs="+", default=list(SUPPORTED_RAILS))
    parser.add_argument("--rails-root", default=DEFAULT_RAILS_ROOT)
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR)
    parser.add_argument("--pack", default=DEFAULT_PLUGIN_PACK)
    parser.add_argument("--min-profiles", type=int, default=1)
    parser.add_argument("--kg-bin", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    validated_rails = [validate_rail_name(r) for r in args.rails]
    kg_bin = resolve_kg_bin(args.kg_bin)
    pack_path = os.path.realpath(os.path.expanduser(args.pack))
    rails_root = os.path.realpath(os.path.expanduser(args.rails_root))
    mining_dir = os.path.join(rails_root, "mining")
    os.makedirs(mining_dir, exist_ok=True)

    results: dict[str, Any] = {}
    anomalies_by_detector: dict[str, int] = {}
    totals = {
        "rails_mined": 0,
        "rails_skipped": 0,
        "total_mistake_clusters": 0,
        "total_rejects": 0,
        "total_anti_repetition": 0,
        "total_co_target_pairs": 0,
        "total_friction_hotspots": 0,
        "total_settled_deltas_logged": 0,
        "total_fallback_used": 0,
        "total_anomalies": 0,
        "anomalies_by_detector": anomalies_by_detector,
    }

    for rail in validated_rails:
        state_dir, db_path = rail_locations(rail, rails_root, args.db_dir)
        res = mine_rail(
            rail=rail,
            state_dir=state_dir,
            db_path=db_path,
            pack_path=pack_path,
            mining_dir=mining_dir,
            kg_bin=kg_bin,
            min_profiles=args.min_profiles,
        )
        results[rail] = res
        audit = res.get("audit") or {}
        totals["total_settled_deltas_logged"] += int(audit.get("settled_deltas_logged") or 0)
        totals["total_fallback_used"] += int(audit.get("fallback_used_count") or 0)
        totals["total_anomalies"] += int(audit.get("anomalies_count") or 0)
        for det, cnt in (audit.get("anomalies_by_detector") or {}).items():
            anomalies_by_detector[det] = anomalies_by_detector.get(det, 0) + int(cnt)

        if res["status"] == "ok":
            totals["rails_mined"] += 1
            totals["total_mistake_clusters"] += int(res["mistakes_export"]["cluster_count"] or 0)
            totals["total_rejects"] += int(res["mistakes_export"]["total_rejects"] or 0)
            totals["total_anti_repetition"] += int(res["play_mine"]["anti_repetition_count"] or 0)
            totals["total_co_target_pairs"] += int(res["play_mine"]["co_target_pairs_count"] or 0)
            totals["total_friction_hotspots"] += int(
                res["play_mine"]["friction_hotspots_count"] or 0
            )
        else:
            totals["rails_skipped"] += 1

    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totals": totals,
        "rails": results,
    }
    out_path = os.path.realpath(
        args.out or os.path.join(rails_root, "combined-mining-summary.json")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
