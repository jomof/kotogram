"""CLI tests (note --challenge during teaching, refresh_rails, mine_all_rails) + live smoke test."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from kg_blind_play import KgRpcDaemon  # noqa: E402
from mine_all_rails import summarize_rail_audit  # noqa: E402
from refresh_rails import refresh_rails  # noqa: E402
from safety import DEFAULT_PLUGIN_BIN, DEFAULT_PLUGIN_PACK, LEAK_PATTERNS  # noqa: E402
from srs_audit import HiddenSrsAudit  # noqa: E402
from turn_reward import validate_turn_reward_schema  # noqa: E402


class TestCliAndSmoke(unittest.TestCase):
    def test_note_challenge_during_teaching_keeps_card_open(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kg-teach-note-") as tmpdir:
            daemon = KgRpcDaemon.__new__(KgRpcDaemon)
            daemon.rail = "placement"
            daemon.state_dir = tmpdir
            daemon.state_db = os.path.join(tmpdir, "learner.redb")
            daemon.pack_path = os.path.join(tmpdir, "pack.json")
            daemon.kg_bin = "/bin/true"
            daemon.profile_id = "hydrogen-placement"
            daemon.session_id = "placement-main"
            daemon.initial_ms = 1_700_000_000_000
            daemon.clock_file = os.path.join(tmpdir, "clock_state.json")
            daemon.session_file = os.path.join(tmpdir, "session_state.json")
            daemon.notes_file = os.path.join(tmpdir, "play-notes.jsonl")
            daemon.clock_state = {
                "start_ms": 1_700_000_000_000,
                "now_ms": 1_700_000_000_000,
                "turns": 1,
                "settled_turns": 0,
            }
            daemon.session_state = {
                "rail": "placement",
                "session_id": "placement-main",
                "session_rev": 5,
                "turn_id": "turn_196",
                "prompt_en": "Say you know",
                "activity_channel": "sentence_production",
                "deal_mode": "teach",
                "last_input": None,
                "last_feedback_code": None,
                "placed_fragments": [],
                "last_closed_prompt_id": None,
                "last_closed_target_lp": None,
                "last_closed_turn_id": None,
                "note_seq": 0,
            }
            daemon.audit = HiddenSrsAudit("placement", tmpdir, daemon.state_db, "hydrogen-placement")

            rpc_calls: list[tuple[str, dict]] = []
            teach_still_active = True

            def fake_rpc(method: str, params: dict) -> dict:
                nonlocal teach_still_active
                rpc_calls.append((method, params))
                if method == "session.resume":
                    return {
                        "session_rev": 5,
                        "active_prompt": (
                            {
                                "turn_id": "turn_196",
                                "status": "teaching",
                                "deal_mode": "teach",
                                "prompt": "Say you know",
                                "placed_fragments": [],
                            }
                            if teach_still_active
                            else None
                        ),
                    }
                if method == "feedback.submit":
                    if params.get("kind") == "unseen_alt_challenge":
                        teach_still_active = False
                    return {"session_rev": 6, "abstained": False}
                if method == "attempt.submit":
                    return {
                        "session_rev": 7,
                        "turn_id": "turn_196",
                        "status": "in_progress",
                        "prompt": {"turn_id": "turn_196", "prompt": "Say you know"},
                    }
                if method == "admin.srs_inspector":
                    return {"selection": {"deal_mode": "teach", "active_lp_id": "lp:lex.shiru.know"}}
                raise AssertionError(f"unexpected RPC {method}")

            daemon.rpc = fake_rpc  # type: ignore[method-assign]

            res = daemon.cmd_note("Example contradicts register", challenge=True)
            self.assertTrue(res["logged"])
            self.assertTrue(res["feedback_submitted"])
            self.assertTrue(res["during_teaching"])
            self.assertNotIn("card_closed", res)

            # Verify feedback.submit used ux_note (not unseen_alt_challenge) and teach-next still works!
            fb_calls = [p for m, p in rpc_calls if m == "feedback.submit"]
            self.assertEqual(len(fb_calls), 1)
            self.assertEqual(fb_calls[0]["kind"], "ux_note")
            self.assertTrue(str(fb_calls[0]["note"]).startswith("[teach-challenge] "))

            tn = daemon.cmd_teach_next()
            self.assertEqual(tn["status"], "in_progress")
            self.assertEqual(tn["turn_id"], "turn_196")

            with open(daemon.notes_file, "r", encoding="utf-8") as fh:
                note_row = json.loads(fh.readline())
            self.assertTrue(note_row["during_teaching"])
            self.assertEqual(note_row["category"], "teach_challenge")

    def test_refresh_rails_and_audit_aggregation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kg-refresh-") as tmpdir:
            rails_root = os.path.join(tmpdir, "rails")
            db_dir = os.path.join(tmpdir, "dbs")
            fake_pack = os.path.join(tmpdir, "pack.json")
            fake_bin = os.path.join(tmpdir, "kg")
            with open(fake_pack, "w", encoding="utf-8") as fh:
                fh.write("{}\n")
            with open(fake_bin, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/sh\nexit 0\n")
            os.chmod(fake_bin, 0o755)

            out = refresh_rails(
                rails=["day1", "placement", "scout"],
                rails_root=rails_root,
                db_dir=db_dir,
                pack_path=fake_pack,
                kg_bin=fake_bin,
                reclone_scout=False,
                reset_fresh=False,
            )
            self.assertEqual(set(out["rails"].keys()), {"day1", "placement", "scout"})
            for r in ("day1", "placement", "scout"):
                wrapper = os.path.join(rails_root, r, "player", "kg-play")
                manifest = os.path.join(rails_root, r, "rail_manifest.json")
                self.assertTrue(os.path.isfile(wrapper))
                self.assertTrue(os.access(wrapper, os.X_OK))
                self.assertTrue(os.path.isfile(manifest))

            # Verify summarize_rail_audit aggregates srs-deltas.jsonl + anomalies.jsonl
            day1_dir = os.path.join(rails_root, "day1")
            with open(os.path.join(day1_dir, "srs-deltas.jsonl"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"fallback_used": True, "withheld_count": 1}) + "\n")
            with open(os.path.join(day1_dir, "anomalies.jsonl"), "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "detector": "review_before_lesson",
                            "severity": "high",
                            "turn_id": "turn_5",
                            "prompt_id": "st:x/1",
                            "lp_id": "lp:x",
                            "subkind": "untaught_review_support",
                        }
                    )
                    + "\n"
                )
            audit_summary = summarize_rail_audit(day1_dir)
            self.assertEqual(audit_summary["settled_deltas_logged"], 1)
            self.assertEqual(audit_summary["fallback_used_count"], 1)
            self.assertEqual(audit_summary["withheld_items_total"], 1)
            self.assertEqual(audit_summary["anomalies_count"], 1)
            self.assertEqual(audit_summary["anomalies_by_detector"]["review_before_lesson"], 1)

    def test_reclone_scout_clears_stale_audit_logs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kg-reclone-scout-") as tmpdir:
            rails_root = os.path.join(tmpdir, "rails")
            db_dir = os.path.join(tmpdir, "dbs")
            fake_pack = os.path.join(tmpdir, "pack.json")
            fake_bin = os.path.join(tmpdir, "kg")
            source_db = os.path.join(tmpdir, "source.redb")
            for p, content in ((fake_pack, "{}\n"), (fake_bin, "#!/bin/sh\nexit 0\n"), (source_db, "db")):
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(content)
            os.chmod(fake_bin, 0o755)

            scout_dir = os.path.join(rails_root, "scout")
            os.makedirs(scout_dir, exist_ok=True)
            for fname, line in (
                ("anomalies.jsonl", '{"turn_id":"turn_735","detector":"internal_or_missing_label"}\n'),
                ("srs-deltas.jsonl", '{"turn_id":"turn_735","fallback_used":false}\n'),
                ("clock_state.json", '{"now_ms":1800000000000}\n'),
                ("session_state.json", '{"session_rev":99}\n'),
            ):
                with open(os.path.join(scout_dir, fname), "w", encoding="utf-8") as fh:
                    fh.write(line)

            def fake_clone(**kwargs):
                with open(os.path.join(kwargs["scout_dir"], "harness_audit_state.json"), "w", encoding="utf-8") as fh:
                    json.dump({"rail": "scout", "taught_or_placed_lps": [], "baseline_loaded": True, "active_turn": None}, fh)
                return {"profile_id": "local", "session_id": "local-main", "initial_ms": 1_801_000_000_000}

            with patch("refresh_rails.clone_scout_db", side_effect=fake_clone):
                out = refresh_rails(
                    rails=["scout"],
                    rails_root=rails_root,
                    db_dir=db_dir,
                    pack_path=fake_pack,
                    kg_bin=fake_bin,
                    reclone_scout=True,
                    source_db=source_db,
                )

            self.assertTrue(out["rails"]["scout"]["recloned_scout"])
            for fname in ("anomalies.jsonl", "srs-deltas.jsonl", "clock_state.json", "session_state.json"):
                self.assertFalse(os.path.exists(os.path.join(scout_dir, fname)), f"{fname} must be cleared")
            audit_summary = summarize_rail_audit(scout_dir)
            self.assertEqual(audit_summary["anomalies_count"], 0)
            self.assertEqual(audit_summary["settled_deltas_logged"], 0)

    @unittest.skipUnless(
        os.path.isfile(DEFAULT_PLUGIN_BIN) and os.path.isfile(DEFAULT_PLUGIN_PACK),
        "prebuilt plugin kg binary and pack.json required for live smoke test",
    )
    def test_live_smoke_against_prebuilt_kg_and_pack(self) -> None:
        cli_path = os.path.join(TOOLS_DIR, "kg_blind_play.py")
        with tempfile.TemporaryDirectory(prefix="kg-live-smoke-") as tmpdir:
            state_dir = os.path.join(tmpdir, "day1")
            state_db = os.path.join(tmpdir, "learner-smoke.redb")

            def run_cli(*args: str) -> dict:
                proc = subprocess.run(
                    [
                        sys.executable,
                        cli_path,
                        "--rail",
                        "day1",
                        "--state-dir",
                        state_dir,
                        "--state-db",
                        state_db,
                        "--pack",
                        DEFAULT_PLUGIN_PACK,
                        "--kg-bin",
                        DEFAULT_PLUGIN_BIN,
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"{args} failed: {proc.stderr}\n{proc.stdout}")
                for pat in LEAK_PATTERNS:
                    self.assertIsNone(pat.search(proc.stdout), msg=f"leak in stdout: {proc.stdout}")
                    self.assertIsNone(pat.search(proc.stderr), msg=f"leak in stderr: {proc.stderr}")
                return json.loads(proc.stdout)

            try:
                card = run_cli("start")
                self.assertNotIn("turn_reward", card)
                self.assertEqual(card["status"], "teaching")

                # Bug fix check: note --challenge during teaching must keep Teach card open!
                note_res = run_cli("note", "smoke teach challenge", "--challenge")
                self.assertTrue(note_res["logged"])
                self.assertTrue(note_res["during_teaching"])
                self.assertTrue(note_res["feedback_submitted"])

                # teach-next must succeed because note --challenge kept the Teach card open!
                tn = run_cli("teach-next")
                self.assertNotIn("turn_reward", tn)
                self.assertEqual(tn["status"], "in_progress")

                # reveal-answer settles the card and emits coarse turn_reward
                rev = run_cli("reveal-answer")
                self.assertTrue(rev["given_up"])
                self.assertIn("turn_reward", rev)
                validate_turn_reward_schema(rev["turn_reward"])

                # Deal next card, teach-next, and submit a valid answer (using revealed/known or next teach)
                card2 = run_cli("next")
                self.assertNotIn("turn_reward", card2)
                if card2.get("status") == "teaching":
                    run_cli("teach-next")
                sub = run_cli("submit", "ありがとうございます")
                if not sub.get("completed"):
                    sub = run_cli("reveal-answer")
                self.assertIn("turn_reward", sub)
                validate_turn_reward_schema(sub["turn_reward"])

                # Verify placement turn omits turn_reward (null dropped at top level)
                p_dir = os.path.join(tmpdir, "placement")
                p_db = os.path.join(tmpdir, "learner-placement-smoke.redb")
                p_args = [
                    sys.executable,
                    cli_path,
                    "--rail",
                    "placement",
                    "--state-dir",
                    p_dir,
                    "--state-db",
                    p_db,
                    "--pack",
                    DEFAULT_PLUGIN_PACK,
                    "--kg-bin",
                    DEFAULT_PLUGIN_BIN,
                ]
                try:
                    p1 = subprocess.run([*p_args, "placement-start"], capture_output=True, text=True, check=True)
                    self.assertNotIn("turn_reward", json.loads(p1.stdout))
                    p2 = subprocess.run([*p_args, "placement-skip"], capture_output=True, text=True, check=True)
                    p2_json = json.loads(p2.stdout)
                    self.assertNotIn("turn_reward", p2_json)
                finally:
                    subprocess.run([*p_args, "stop-daemon"], capture_output=True, check=False)

                # Verify hidden harness logs exist in state_dir
                deltas_file = os.path.join(state_dir, "srs-deltas.jsonl")
                self.assertTrue(os.path.isfile(deltas_file))
                with open(deltas_file, "r", encoding="utf-8") as fh:
                    rows = [json.loads(line) for line in fh if line.strip()]
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(not r["fallback_used"] for r in rows))
                self.assertEqual(rows[0]["turn_reward"], rev["turn_reward"])
                self.assertEqual(rows[1]["turn_reward"], sub["turn_reward"])
            finally:
                subprocess.run(
                    [
                        sys.executable,
                        cli_path,
                        "--rail",
                        "day1",
                        "--state-dir",
                        state_dir,
                        "--state-db",
                        state_db,
                        "--pack",
                        DEFAULT_PLUGIN_PACK,
                        "--kg-bin",
                        DEFAULT_PLUGIN_BIN,
                        "stop-daemon",
                    ],
                    capture_output=True,
                    check=False,
                )


if __name__ == "__main__":
    unittest.main()
