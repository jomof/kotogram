"""Tests for blind-playtest allowlist, zero-leak guard, rail lock, and live-DB kill-switch."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from safety import (  # noqa: E402
    FORBIDDEN_KEYS,
    LIVE_SIDECAR_DB,
    BlindHarnessError,
    is_unsafe_live_db_path,
    sanitize_outbound,
    validate_rail_name,
)


class TestSafetyBoundaries(unittest.TestCase):
    def test_forbidden_keys_blocks_items_and_internal_fields_but_allows_changes(self) -> None:
        self.assertIn("items", FORBIDDEN_KEYS)
        self.assertIn("lp_id", FORBIDDEN_KEYS)
        self.assertIn("prompt_id", FORBIDDEN_KEYS)
        self.assertIn("affected_lps", FORBIDDEN_KEYS)
        self.assertIn("last_question", FORBIDDEN_KEYS)
        self.assertNotIn("changes", FORBIDDEN_KEYS)

        with self.assertRaises(BlindHarnessError):
            sanitize_outbound({"items": []})
        with self.assertRaises(BlindHarnessError):
            sanitize_outbound({"nested": {"lp_id": "x"}})

        clean = {
            "completed": True,
            "placement": {"active": True, "track": "grammar"},
            "turn_reward": {
                "v": 1,
                "card": "one_shot",
                "summary": "Complete. 昨日 is stronger.",
                "detail": None,
                "changes": [
                    {
                        "role": "primary",
                        "label": "昨日",
                        "tier": "stronger",
                        "text": "昨日 · stronger",
                        "reason": "one_shot",
                        "durable_promoted": False,
                    }
                ],
                "more_supporting": 0,
            },
        }
        self.assertEqual(sanitize_outbound(clean), clean)

    def test_zero_leak_regex_rejects_internal_identifiers(self) -> None:
        for bad in (
            "lp:lex.mizu.water",
            "st:lex.mizu.water/intro",
            "/tmp/foo.redb",
            "see pack.json",
            "/projects/kotogram/crates",
            "sidecar_data/kotogram",
            "plc_12345",
        ):
            with self.assertRaises(BlindHarnessError, msg=f"expected leak rejection for {bad!r}"):
                sanitize_outbound({"summary": bad})

    def test_rail_name_strictly_locked_to_three_personas(self) -> None:
        for ok in ("day1", "placement", "scout"):
            self.assertEqual(validate_rail_name(ok), ok)
        for bad in ("speedrunner", "casual", "n1_veteran", "day2", "../etc"):
            with self.assertRaises(BlindHarnessError):
                validate_rail_name(bad)

    def test_live_db_kill_switch_paths_and_symlinks(self) -> None:
        self.assertTrue(is_unsafe_live_db_path(LIVE_SIDECAR_DB))
        self.assertTrue(
            is_unsafe_live_db_path("~/.gemini/jetski/sidecar_data/kotogram/kotogram/data/learner.redb")
        )
        self.assertTrue(
            is_unsafe_live_db_path(
                os.path.join(os.path.dirname(LIVE_SIDECAR_DB), "..", "data", "learner.redb")
            )
        )
        self.assertTrue(is_unsafe_live_db_path(os.path.dirname(LIVE_SIDECAR_DB)))

        with tempfile.TemporaryDirectory(prefix="kg-bp-test-") as tmpdir:
            link_path = os.path.join(tmpdir, "tricky-link.redb")
            os.symlink(LIVE_SIDECAR_DB, link_path)
            self.assertTrue(is_unsafe_live_db_path(link_path))

            safe_path = os.path.join(tmpdir, "isolated-learner.redb")
            self.assertFalse(is_unsafe_live_db_path(safe_path))

    def test_cli_live_db_kill_switch_exits_2(self) -> None:
        cli_path = os.path.join(TOOLS_DIR, "kg_blind_play.py")
        proc = subprocess.run(
            [
                sys.executable,
                cli_path,
                "--rail",
                "day1",
                "--state-db",
                LIVE_SIDECAR_DB,
                "status",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("refused target state path", proc.stderr)
        self.assertNotIn("sidecar_data", proc.stderr)
        self.assertNotIn(".redb", proc.stderr)

        init_path = os.path.join(TOOLS_DIR, "init_scout_clone.py")
        proc2 = subprocess.run(
            [
                sys.executable,
                init_path,
                "--target-db",
                LIVE_SIDECAR_DB,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 2)
        self.assertIn("refused target state path", proc2.stderr)


if __name__ == "__main__":
    unittest.main()
