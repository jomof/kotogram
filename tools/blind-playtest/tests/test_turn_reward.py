"""All 8 D46/D47 contract tests from `turn-reward.md` Section 8 + Section 7 worked examples."""

from __future__ import annotations

import json
import os
import sys
import unittest

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from kg_blind_play import KgRpcDaemon  # noqa: E402
from safety import sanitize_outbound  # noqa: E402
from turn_reward import project_turn_reward, validate_turn_reward_schema  # noqa: E402


class TestTurnRewardContract(unittest.TestCase):
    def test_1_worked_example_7_1_one_shot_with_supporting(self) -> None:
        last_q = {
            "prompt_id": "st:lex.kinou.yesterday/intro",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:lex.kinou.yesterday",
                    "label": "昨日",
                    "role": "target",
                    "track": "production",
                    "evidence": "unaided_correct",
                    "srs_rating": "good",
                    "mastery_before": "learning",
                    "mastery_after": "learning",
                    "stability_days_before": 2.4,
                    "stability_days_after": 5.1,
                    "direction": "up",
                },
                {
                    "lp_id": "lp:gram.ga.subject",
                    "label": "が",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_hard",
                    "srs_rating": "hard",
                    "mastery_before": "learning",
                    "mastery_after": "learning",
                    "stability_days_before": 0.4530,
                    "stability_days_after": 0.5532,
                    "direction": "up",
                },
                {
                    "lp_id": "lp:lex.yobu.call",
                    "label": "呼びました",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_good",
                    "srs_rating": "good",
                    "mastery_before": "learning",
                    "mastery_after": "learning",
                    "stability_days_before": 1.2661,
                    "stability_days_after": 2.3323,
                    "direction": "up",
                },
            ],
        }
        expected = {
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
                },
                {
                    "role": "supporting",
                    "label": "呼びました",
                    "tier": "stronger",
                    "text": "呼びました · stronger",
                    "reason": "implicit_supporting",
                    "durable_promoted": False,
                },
                {
                    "role": "supporting",
                    "label": "が",
                    "tier": "nudged",
                    "text": "が · a little stronger",
                    "reason": "implicit_supporting",
                    "durable_promoted": False,
                },
            ],
            "more_supporting": 0,
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:lex.kinou.yesterday/intro")
        self.assertFalse(res.fallback_used)
        self.assertEqual(json.dumps(res.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

        # Also test Section 6.5 fallback when srs_rating is absent
        for item in last_q["affected_lps"]:
            del item["srs_rating"]
        res_fb = project_turn_reward(last_q, closed_prompt_id="st:lex.kinou.yesterday/intro")
        self.assertTrue(res_fb.fallback_used)
        self.assertEqual(json.dumps(res_fb.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_1_worked_example_7_2_clean_in_parts(self) -> None:
        last_q = {
            "prompt_id": "st:lex.kinou.yesterday/delayed_1",
            "activity_channel": "sentence_production",
            "outcome": "partial",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:lex.kinou.yesterday",
                    "label": "昨日",
                    "role": "target",
                    "track": "production",
                    "evidence": "unaided_correct",
                    "srs_rating": "hard",
                    "mastery_before": "learning",
                    "mastery_after": "learning",
                    "stability_days_before": 2.4,
                    "stability_days_after": 3.1,
                    "direction": "up",
                }
            ],
        }
        expected = {
            "v": 1,
            "card": "clean_partial",
            "summary": "Complete in parts. Lighter boost for 昨日.",
            "detail": "Long term needs the whole answer in one go.",
            "changes": [
                {
                    "role": "primary",
                    "label": "昨日",
                    "tier": "nudged",
                    "text": "昨日 · a little stronger",
                    "reason": "clean_partial",
                    "durable_promoted": False,
                }
            ],
            "more_supporting": 0,
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:lex.kinou.yesterday/delayed_1")
        self.assertEqual(json.dumps(res.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_1_worked_example_7_3_durable_milestone(self) -> None:
        last_q = {
            "prompt_id": "st:gram.ni.time/delayed_2",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:gram.ni.time",
                    "label": "に",
                    "role": "target",
                    "track": "production",
                    "evidence": "unaided_correct",
                    "srs_rating": "good",
                    "mastery_before": "learning",
                    "mastery_after": "durable",
                    "stability_days_before": 12.0,
                    "stability_days_after": 27.0,
                    "direction": "up",
                }
            ],
        }
        expected = {
            "v": 1,
            "card": "one_shot",
            "summary": "Complete. に is now remembered long term.",
            "detail": None,
            "changes": [
                {
                    "role": "primary",
                    "label": "に",
                    "tier": "durable_mastery",
                    "text": "に · long term",
                    "reason": "one_shot",
                    "durable_promoted": True,
                }
            ],
            "more_supporting": 0,
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:gram.ni.time/delayed_2")
        self.assertEqual(json.dumps(res.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_1_worked_example_7_4_miss_then_show_answer_vocab(self) -> None:
        last_q = {
            "prompt_id": "vocab:lex.atatakai.warm",
            "activity_channel": "vocab_standalone",
            "outcome": "given_up",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:lex.atatakai.warm",
                    "label": "暖かい",
                    "role": "target",
                    "track": "standalone_vocab",
                    "evidence": "vocab_standalone_error",
                    "srs_rating": "again",
                    "lapse_source": "try",
                    "mastery_before": "learning",
                    "mastery_after": "learning",
                    "stability_days_before": 3.0,
                    "stability_days_after": 0.4,
                    "direction": "down",
                }
            ],
        }
        expected = {
            "v": 1,
            "card": "shown",
            "summary": "Shown. 暖かい comes back soon.",
            "detail": None,
            "changes": [
                {
                    "role": "primary",
                    "label": "暖かい",
                    "tier": "back_soon",
                    "text": "暖かい · back soon",
                    "reason": "lapse_this_turn",
                    "durable_promoted": False,
                }
            ],
            "more_supporting": 0,
        }
        res = project_turn_reward(last_q, closed_prompt_id="vocab:lex.atatakai.warm")
        self.assertEqual(json.dumps(res.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

        # Also verify fallback without srs_rating / lapse_source matches §7.4
        del last_q["affected_lps"][0]["srs_rating"]
        del last_q["affected_lps"][0]["lapse_source"]
        res_fb = project_turn_reward(last_q, closed_prompt_id="vocab:lex.atatakai.warm")
        self.assertTrue(res_fb.fallback_used)
        self.assertEqual(json.dumps(res_fb.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_1_worked_example_7_5_earlier_miss_then_right_answer(self) -> None:
        last_q = {
            "prompt_id": "st:lex.miru.watch/delayed_1",
            "activity_channel": "sentence_production",
            "outcome": "assisted",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:gram.wa.topic",
                    "label": "は",
                    "role": "support",
                    "track": "production",
                    "evidence": "unaided_error",
                    "srs_rating": "again",
                    "lapse_source": "try",
                    "mastery_before": "learning",
                    "mastery_after": "learning",
                    "stability_days_before": 6.0,
                    "stability_days_after": 0.7,
                    "direction": "down",
                }
            ],
        }
        expected = {
            "v": 1,
            "card": "assisted",
            "summary": "Complete. は comes back soon: an earlier try missed it.",
            "detail": "Your finished answer was right. The schedule keeps the earlier miss.",
            "changes": [
                {
                    "role": "supporting",
                    "label": "は",
                    "tier": "back_soon",
                    "text": "は · back soon",
                    "reason": "lapse_prior_try",
                    "durable_promoted": False,
                }
            ],
            "more_supporting": 0,
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:lex.miru.watch/delayed_1")
        self.assertEqual(json.dumps(res.turn_reward, sort_keys=True), json.dumps(expected, sort_keys=True))

    def test_2_open_card_responses_omit_turn_reward(self) -> None:
        """Open-card commands (start/next/status/teach-next/hint/open-submit) must never emit turn_reward."""
        import tempfile

        with tempfile.TemporaryDirectory(prefix="kg-open-card-") as tmpdir:
            daemon = KgRpcDaemon.__new__(KgRpcDaemon)
            daemon.rail = "day1"
            daemon.state_dir = tmpdir
            daemon.state_db = os.path.join(tmpdir, "db.redb")
            daemon.pack_path = os.path.join(tmpdir, "pack.json")
            daemon.kg_bin = "/bin/true"
            daemon.profile_id = "hydrogen-day1"
            daemon.session_id = "day1-main"
            daemon.initial_ms = 1_700_000_000_000
            daemon.clock_file = os.path.join(tmpdir, "clock_state.json")
            daemon.session_file = os.path.join(tmpdir, "session_state.json")
            daemon.notes_file = os.path.join(tmpdir, "play-notes.jsonl")
            daemon.clock_state = {"start_ms": 1_700_000_000_000, "now_ms": 1_700_000_000_000, "turns": 1, "settled_turns": 0}
            daemon.session_state = {"session_rev": 2, "turn_id": "turn_1", "placed_fragments": []}
            from srs_audit import HiddenSrsAudit

            daemon.audit = HiddenSrsAudit("day1", tmpdir, daemon.state_db, "hydrogen-day1")

            def fake_rpc(method: str, params: dict) -> dict:
                if method == "session.resume":
                    return {
                        "session_rev": 2,
                        "active_prompt": {
                            "turn_id": "turn_1",
                            "status": "in_progress",
                            "deal_mode": "review",
                            "prompt": "Water",
                            "placed_fragments": [],
                        },
                    }
                if method == "profile.summary":
                    return {"level": 1, "level_progress_bps": 0, "score": 0}
                if method == "attempt.submit":
                    return {
                        "session_rev": 3,
                        "turn_id": "turn_1",
                        "accepted": False,
                        "completed": False,
                        "status": "in_progress",
                        "feedback_code": "REJECT_UNMATCHED_TOKEN",
                        "placed_fragments": [],
                    }
                if method == "session.hint":
                    return {
                        "session_rev": 3,
                        "turn_id": "turn_1",
                        "hint_level": 1,
                        "hint_applied": True,
                        "cue_code": "HINT_1",
                        "hint_text": "み___",
                        "status": "in_progress",
                    }
                if method == "admin.srs_inspector":
                    return {"selection": {"deal_mode": "review", "active_lp_id": "lp:lex.mizu.water"}}
                raise AssertionError(f"unexpected method {method}")

            daemon.rpc = fake_rpc  # type: ignore[method-assign]
            daemon.audit.add_taught_or_placed(["lp:lex.mizu.water"])

            for out in (daemon.cmd_start(), daemon.cmd_status(), daemon.cmd_submit("foo"), daemon.cmd_hint()):
                self.assertNotIn("turn_reward", out)

    def test_3_stale_last_question_prompt_id_mismatch_returns_null(self) -> None:
        last_q = {
            "prompt_id": "st:old/card",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": [],
            "affected_lps": [],
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:new/card")
        self.assertIsNone(res.turn_reward)
        self.assertTrue(any(a["detector"] == "prompt_id_mismatch" for a in res.anomalies))

    def test_4_placement_returns_null_and_moved_on_empty_changes(self) -> None:
        placement_q = {
            "prompt_id": "st:b1/probe",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": ["Placement turn"],
            "affected_lps": [
                {
                    "lp_id": "lp:lex.x",
                    "label": "X",
                    "role": "target",
                    "track": "production",
                    "evidence": "unaided_correct",
                    "direction": "flat",
                }
            ],
        }
        res_p = project_turn_reward(placement_q, closed_prompt_id="st:b1/probe")
        self.assertIsNone(res_p.turn_reward)

        moved_on_q = {
            "prompt_id": "st:x/1",
            "activity_channel": "sentence_production",
            "outcome": "moved_on",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:x",
                    "label": "水",
                    "role": "target",
                    "track": "production",
                    "evidence": "exposed_only",
                    "direction": "flat",
                }
            ],
        }
        res_m = project_turn_reward(moved_on_q, closed_prompt_id="st:x/1")
        self.assertEqual(
            res_m.turn_reward,
            {
                "v": 1,
                "card": "moved_on",
                "summary": "Moved on.",
                "detail": None,
                "changes": [],
                "more_supporting": 0,
            },
        )

    def test_5_exposed_only_only_gives_no_review_change(self) -> None:
        last_q = {
            "prompt_id": "st:x/1",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": ["Exposure only (schedule unchanged)"],
            "affected_lps": [
                {
                    "lp_id": "lp:x",
                    "label": "水",
                    "role": "target",
                    "track": "production",
                    "evidence": "exposed_only",
                    "direction": "flat",
                }
            ],
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:x/1")
        self.assertIsNotNone(res.turn_reward)
        assert res.turn_reward is not None
        self.assertEqual(res.turn_reward["summary"], "Complete. No review change.")
        self.assertEqual(res.turn_reward["changes"], [])

    def test_6_unaided_correct_with_direction_down_withheld_and_logged(self) -> None:
        last_q = {
            "prompt_id": "st:x/1",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:x",
                    "label": "水",
                    "role": "target",
                    "track": "production",
                    "evidence": "unaided_correct",
                    "srs_rating": "good",
                    "stability_days_before": 5.0,
                    "stability_days_after": 2.0,
                    "direction": "down",
                }
            ],
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:x/1")
        self.assertIsNotNone(res.turn_reward)
        assert res.turn_reward is not None
        self.assertEqual(res.turn_reward["summary"], "Complete.")
        self.assertEqual(res.turn_reward["changes"], [])
        self.assertEqual(len(res.withheld_items), 1)
        self.assertTrue(any(a["detector"] == "withheld_direction_mismatch" for a in res.anomalies))

    def test_7_four_supporting_gains_and_supporting_lapse_never_trimmed(self) -> None:
        # Four supporting gains -> 2 chips + more_supporting: 2
        gains_q = {
            "prompt_id": "st:x/4sup",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:s1",
                    "label": "私",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_good",
                    "stability_days_before": 2.0,
                    "stability_days_after": 9.0,  # lowered from solid -> stronger per §4
                    "direction": "up",
                },
                {
                    "lp_id": "lp:s2",
                    "label": "は",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_hard",
                    "stability_days_before": 1.0,
                    "stability_days_after": 1.2,
                    "direction": "up",
                },
                {
                    "lp_id": "lp:s3",
                    "label": "毎日",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_good",
                    "stability_days_before": 1.5,
                    "stability_days_after": 3.0,
                    "direction": "up",
                },
                {
                    "lp_id": "lp:s4",
                    "label": "飲む",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_good",
                    "stability_days_before": 1.0,
                    "stability_days_after": 2.5,
                    "direction": "up",
                },
            ],
        }
        res = project_turn_reward(gains_q, closed_prompt_id="st:x/4sup")
        self.assertIsNotNone(res.turn_reward)
        assert res.turn_reward is not None
        self.assertEqual(len(res.turn_reward["changes"]), 2)
        self.assertEqual(res.turn_reward["more_supporting"], 2)
        self.assertEqual(res.turn_reward["changes"][0]["tier"], "stronger")

        # Now add a supporting lapse at the end -> lapse must sort first and NEVER be trimmed
        gains_q["affected_lps"].append(
            {
                "lp_id": "lp:s5",
                "label": "に",
                "role": "support",
                "track": "production",
                "evidence": "unaided_error",
                "srs_rating": "again",
                "lapse_source": "try",
                "stability_days_before": 4.0,
                "stability_days_after": 0.5,
                "direction": "down",
            }
        )
        res2 = project_turn_reward(gains_q, closed_prompt_id="st:x/4sup")
        self.assertIsNotNone(res2.turn_reward)
        assert res2.turn_reward is not None
        self.assertEqual(len(res2.turn_reward["changes"]), 2)
        self.assertEqual(res2.turn_reward["changes"][0]["label"], "に")
        self.assertEqual(res2.turn_reward["changes"][0]["tier"], "back_soon")
        self.assertEqual(res2.turn_reward["more_supporting"], 3)

    def test_8_no_internal_labels_or_extra_keys_ever_emitted(self) -> None:
        last_q = {
            "prompt_id": "st:x/leak",
            "activity_channel": "sentence_production",
            "outcome": "clean_one_shot",
            "side_effects": [],
            "affected_lps": [
                {
                    "lp_id": "lp:lex.bad",
                    "label": "lp:lex.bad",
                    "role": "target",
                    "track": "production",
                    "evidence": "unaided_correct",
                    "direction": "up",
                },
                {
                    "lp_id": "lp:gram.good",
                    "label": "を",
                    "role": "support",
                    "track": "production",
                    "evidence": "implicit_good",
                    "stability_days_before": 1.0,
                    "stability_days_after": 2.0,
                    "direction": "up",
                },
            ],
        }
        res = project_turn_reward(last_q, closed_prompt_id="st:x/leak")
        validate_turn_reward_schema(res.turn_reward)
        sanitize_outbound({"turn_reward": res.turn_reward})
        assert res.turn_reward is not None
        self.assertEqual(len(res.turn_reward["changes"]), 1)
        self.assertEqual(res.turn_reward["changes"][0]["label"], "を")
        self.assertTrue(any(a["detector"] == "internal_or_missing_label" for a in res.anomalies))


if __name__ == "__main__":
    unittest.main()
