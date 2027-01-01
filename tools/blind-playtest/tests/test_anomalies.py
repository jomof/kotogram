"""Dedicated unit tests for all 5 D46 mechanical anomaly detectors (including #2004)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from kg_blind_play import compute_time_skip_recommended  # noqa: E402
from turn_reward import project_turn_reward  # noqa: E402
from srs_audit import (  # noqa: E402
    STARTER_LPs,
    HiddenSrsAudit,
    detect_clean_accept_unexpected_lapse,
    detect_exposed_only_mutated_srs,
    detect_omitted_subject_or_alt_penalized_support,
    detect_review_before_lesson,
    detect_stability_direction_mismatch,
    extract_taught_or_placed_lps_from_redb,
)


class TestMechanicalAnomalyDetectors(unittest.TestCase):
    def test_1_clean_accept_unexpected_lapse_positive_and_negative(self) -> None:
        last_q = {
            "prompt_id": "st:lex.miru.watch/delayed_1",
            "outcome": "assisted",
            "affected_lps": [
                {
                    "lp_id": "lp:gram.wa.topic",
                    "role": "support",
                    "evidence": "unaided_error",
                    "srs_rating": "again",
                    "direction": "down",
                }
            ],
        }
        # Clean accept on current turn (e.g. reload/pack-switch carried prior try) -> MUST FLAG
        hits = detect_clean_accept_unexpected_lapse(
            {
                "clean_accept_this_turn": True,
                "had_rejection_or_warning": False,
                "had_hint": False,
            },
            last_q,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["detector"], "clean_accept_unexpected_lapse")

        # Visible rejection earlier on the SAME turn -> NOT unexpected
        hits_neg = detect_clean_accept_unexpected_lapse(
            {
                "clean_accept_this_turn": True,
                "had_rejection_or_warning": True,
                "had_hint": False,
            },
            last_q,
        )
        self.assertEqual(hits_neg, [])

    def test_2_omitted_subject_or_alt_penalized_support(self) -> None:
        last_q = {
            "prompt_id": "st:lex.miru.watch/delayed_1",
            "outcome": "clean_one_shot",
            "credit_bps": 10000,
            "affected_lps": [
                {
                    "lp_id": "lp:lex.miru.watch",
                    "role": "target",
                    "evidence": "unaided_correct",
                    "direction": "up",
                    "stability_delta_days": 2.0,
                },
                {
                    "lp_id": "lp:gram.wa.topic",
                    "role": "support",
                    "evidence": "unaided_error",
                    "direction": "down",
                    "stability_delta_days": -3.5,
                },
            ],
        }
        hits = detect_omitted_subject_or_alt_penalized_support(
            {"last_feedback_code": "ACCEPTED_OFF_TARGET"},
            last_q,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["detector"], "omitted_subject_or_alt_penalized_support")
        self.assertEqual(hits[0]["lp_id"], "lp:gram.wa.topic")

        # Supporting credit (no penalty) must NOT flag
        last_q["affected_lps"][1] = {
            "lp_id": "lp:gram.wa.topic",
            "role": "support",
            "evidence": "implicit_hard",
            "direction": "up",
            "stability_delta_days": 0.2,
        }
        self.assertEqual(
            detect_omitted_subject_or_alt_penalized_support(
                {"last_feedback_code": "ACCEPTED_OFF_TARGET"},
                last_q,
            ),
            [],
        )

    def test_3_exposed_only_mutated_srs(self) -> None:
        bad_q = {
            "affected_lps": [
                {
                    "lp_id": "lp:gram.wa.topic",
                    "evidence": "exposed_only",
                    "stability_days_before": 2.0,
                    "stability_days_after": 2.5,
                    "difficulty_before": 5.0,
                    "difficulty_after": 5.0,
                    "direction": "flat",
                },
                {
                    "lp_id": "lp:lex.mizu.water",
                    "evidence": "vocab_standalone_exposed",
                    "stability_days_before": 1.0,
                    "stability_days_after": 1.0,
                    "difficulty_before": 4.0,
                    "difficulty_after": 4.4,
                    "direction": "flat",
                },
            ]
        }
        hits = detect_exposed_only_mutated_srs(bad_q)
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(h["detector"] == "exposed_only_mutated_srs" for h in hits))

        flat_q = {
            "affected_lps": [
                {
                    "lp_id": "lp:gram.wa.topic",
                    "evidence": "exposed_only",
                    "stability_days_before": 2.0,
                    "stability_days_after": 2.0,
                    "difficulty_before": 5.0,
                    "difficulty_after": 5.0,
                    "direction": "flat",
                }
            ]
        }
        self.assertEqual(detect_exposed_only_mutated_srs(flat_q), [])

    def test_4_stability_direction_mismatch(self) -> None:
        bad_q = {
            "affected_lps": [
                {
                    "lp_id": "lp:lex.nomu.drink",
                    "evidence": "unaided_correct",
                    "stability_days_before": 5.0,
                    "stability_days_after": 3.0,
                    "direction": "down",
                },
                {
                    "lp_id": "lp:lex.taberu.eat",
                    "evidence": "vocab_standalone_error",
                    "stability_days_before": 2.0,
                    "stability_days_after": 4.5,
                    "direction": "up",
                },
            ]
        }
        hits = detect_stability_direction_mismatch(bad_q)
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(h["detector"] == "stability_direction_mismatch" for h in hits))

        good_q = {
            "affected_lps": [
                {
                    "lp_id": "lp:lex.nomu.drink",
                    "evidence": "unaided_correct",
                    "stability_days_before": 5.0,
                    "stability_days_after": 8.0,
                    "direction": "up",
                }
            ]
        }
        self.assertEqual(detect_stability_direction_mismatch(good_q), [])

    def test_5_review_before_lesson_2004_target_and_support_and_baselines(self) -> None:
        taught = set(STARTER_LPs) | {"lp:taught.target", "lp:placed.item", "lp:scout.baseline"}

        # (a) Untaught target LP in review sentence -> FLAGGED
        hits_target = detect_review_before_lesson(
            {"origin_deal_mode": "review", "activity_channel": "sentence_production", "is_placement": False},
            {
                "activity_channel": "sentence_production",
                "affected_lps": [
                    {"lp_id": "lp:untaught.target", "role": "target"},
                ],
            },
            taught,
        )
        self.assertEqual(len(hits_target), 1)
        self.assertEqual(hits_target[0]["subkind"], "untaught_review_target")

        # (b) Untaught target LP in standalone vocab quiz -> FLAGGED
        hits_vocab = detect_review_before_lesson(
            {"origin_deal_mode": "review", "activity_channel": "vocab_standalone", "is_placement": False},
            {
                "activity_channel": "vocab_standalone",
                "affected_lps": [
                    {"lp_id": "lp:untaught.vocab", "role": "target"},
                ],
            },
            taught,
        )
        self.assertEqual(len(hits_vocab), 1)
        self.assertEqual(hits_vocab[0]["subkind"], "untaught_vocab_target")

        # (c) Taught target + untaught supporting LP in review sentence -> supporting FLAGGED
        hits_support = detect_review_before_lesson(
            {"origin_deal_mode": "review", "activity_channel": "sentence_production", "is_placement": False},
            {
                "activity_channel": "sentence_production",
                "affected_lps": [
                    {"lp_id": "lp:taught.target", "role": "target"},
                    {"lp_id": "lp:untaught.support", "role": "support"},
                ],
            },
            taught,
        )
        self.assertEqual(len(hits_support), 1)
        self.assertEqual(hits_support[0]["subkind"], "untaught_review_support")
        self.assertEqual(hits_support[0]["lp_id"], "lp:untaught.support")

        # (d) Taught / placed / starter / scout baseline LPs must NOT false-positive
        ok_q = {
            "activity_channel": "sentence_production",
            "affected_lps": [
                {"lp_id": "lp:taught.target", "role": "target"},
                {"lp_id": "lp:placed.item", "role": "support"},
                {"lp_id": "lp:scout.baseline", "role": "support"},
                {"lp_id": "sym.lp.bootstrap", "role": "support"},
            ],
        }
        self.assertEqual(
            detect_review_before_lesson(
                {"origin_deal_mode": "review", "activity_channel": "sentence_production", "is_placement": False},
                ok_q,
                taught,
            ),
            [],
        )

        # (e) Teach deal mode itself is never flagged as review_before_lesson
        self.assertEqual(
            detect_review_before_lesson(
                {"origin_deal_mode": "teach", "activity_channel": "sentence_production", "is_placement": False},
                {"affected_lps": [{"lp_id": "lp:brand.new", "role": "target"}]},
                taught,
            ),
            [],
        )

    def test_5_redb_baseline_extraction_recovers_taught_placed_vocab_and_ignores_exposed_only(self) -> None:
        events = [
            {
                "seq": 1,
                "profile_id": "local",
                "payload": {
                    "type": "prompt_assigned",
                    "target_lp_ids": ["lp:baseline.taught"],
                },
            },
            {
                "seq": 2,
                "profile_id": "local",
                "payload": {
                    "type": "attempt_submitted",
                    "completed": True,
                    "evidence": [
                        {"lp_id": "lp:baseline.taught", "kind": "unaided_correct"},
                        {"lp_id": "lp:merely.exposed", "kind": "exposed_only"},
                    ],
                },
            },
            {
                "seq": 3,
                "profile_id": "local",
                "payload": {
                    "type": "preview_command",
                    "action": "placement:completed",
                    "argument": json.dumps(
                        {
                            "items": [
                                {"lp_id": "lp:placed.stratum", "tier": "placement_stratum_credit"},
                                {"lp_id": "lp:not.placed", "tier": "placement_direct_miss"},
                            ]
                        }
                    ),
                },
            },
            {
                "seq": 4,
                "profile_id": "local",
                "payload": {
                    "type": "preview_command",
                    "action": "vocab:graded",
                    "argument": json.dumps(
                        {"lp_id": "lp:baseline.vocab", "completed": True, "abstained": False}
                    ),
                },
            },
            {
                "seq": 5,
                "profile_id": "local",
                "payload": {
                    "type": "prompt_assigned",
                    "target_lp_ids": ["lp:abandoned.teach"],
                },
            },
            {
                "seq": 6,
                "profile_id": "local",
                "payload": {
                    "type": "preview_command",
                    "action": "core_deal",
                    "argument": "teach",
                },
            },
            {
                "seq": 7,
                "profile_id": "local",
                "payload": {
                    "type": "prompt_given_up",
                    "evidence": [],
                },
            },
        ]
        with tempfile.TemporaryDirectory(prefix="kg-redb-scan-") as tmpdir:
            fake_db = os.path.join(tmpdir, "fake.redb")
            with open(fake_db, "wb") as fh:
                for ev in events:
                    fh.write(b"\x00\x01" + json.dumps(ev).encode("utf-8") + b"\xff")

            out = extract_taught_or_placed_lps_from_redb(fake_db, profile_id="local")
            found = set(out["taught_or_placed_lps"])
            self.assertIn("lp:baseline.taught", found)
            self.assertIn("lp:placed.stratum", found)
            self.assertIn("lp:baseline.vocab", found)
            self.assertNotIn("lp:merely.exposed", found)
            self.assertNotIn("lp:not.placed", found)
            self.assertNotIn("lp:abandoned.teach", found)

    def test_5_review_before_lesson_2c_canonical_vs_volunteered_alt_exposed_only(self) -> None:
        taught = set(STARTER_LPs) | {"lp:taught.target", "lp:gram.wa.topic"}

        # True positive (Cause A): untaught LP IS in canonical support_lps -> MUST STILL BE FLAGGED
        # even when evidence is exposed_only.
        canonical_hit = detect_review_before_lesson(
            {
                "origin_deal_mode": "review",
                "activity_channel": "sentence_production",
                "is_placement": False,
            },
            {
                "prompt_id": "st:vw4.lex.semai.cramped/probe",
                "activity_channel": "sentence_production",
                "affected_lps": [
                    {"lp_id": "lp:taught.target", "role": "target", "evidence": "unaided_correct"},
                    {"lp_id": "lp:lex.uchi.my-home", "role": "support", "evidence": "exposed_only"},
                ],
            },
            taught,
            canonical_support_lps={"lp:gram.wa.topic", "lp:lex.uchi.my-home"},
        )
        self.assertEqual(len(canonical_hit), 1)
        self.assertEqual(canonical_hit[0]["subkind"], "untaught_review_support")
        self.assertEqual(canonical_hit[0]["lp_id"], "lp:lex.uchi.my-home")

        # True negative (Cause C): learner volunteered a sentence_alternative whose extra
        # exposed_only LP is NOT in canonical support_lps -> MUST NOT BE FLAGGED.
        alt_hits = detect_review_before_lesson(
            {
                "origin_deal_mode": "review",
                "activity_channel": "sentence_production",
                "is_placement": False,
            },
            {
                "prompt_id": "st:vw1.lex.watashi.i/delayed_2",
                "activity_channel": "sentence_production",
                "affected_lps": [
                    {"lp_id": "lp:taught.target", "role": "target", "evidence": "unaided_correct"},
                    {"lp_id": "lp:gram.ni-suru.decide-on", "role": "support", "evidence": "exposed_only"},
                ],
            },
            taught,
            canonical_support_lps={"lp:gram.wa.topic"},
        )
        self.assertEqual(alt_hits, [])

        # End-to-end HiddenSrsAudit with pack.json support_lps check
        with tempfile.TemporaryDirectory(prefix="kg-srs-audit-2c-") as tmpdir:
            pack_path = os.path.join(tmpdir, "pack.json")
            with open(pack_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "items": [
                            {
                                "id": "st:vw1.lex.watashi.i/delayed_2",
                                "support_lps": ["lp:gram.wa.topic"],
                            },
                            {
                                "id": "st:vw4.lex.semai.cramped/probe",
                                "support_lps": ["lp:gram.wa.topic", "lp:lex.uchi.my-home"],
                            },
                        ]
                    },
                    fh,
                )
            audit = HiddenSrsAudit(
                "scout",
                tmpdir,
                os.path.join(tmpdir, "scout.redb"),
                "local",
                pack_path=pack_path,
            )
            self.assertEqual(
                audit.canonical_support_by_prompt["st:vw1.lex.watashi.i/delayed_2"],
                {"lp:gram.wa.topic"},
            )
            self.assertEqual(
                audit.canonical_support_by_prompt["st:vw4.lex.semai.cramped/probe"],
                {"lp:gram.wa.topic", "lp:lex.uchi.my-home"},
            )

    def test_6_time_skip_recommended_requires_zero_due_and_cap_reached(self) -> None:
        self.assertFalse(
            compute_time_skip_recommended(
                is_placement=False,
                due_lp_count=29,
                vocab_due_count=22,
                daily_new_cap_reached=True,
            )
        )
        self.assertFalse(
            compute_time_skip_recommended(
                is_placement=False,
                due_lp_count=0,
                vocab_due_count=1,
                daily_new_cap_reached=True,
            )
        )
        self.assertFalse(
            compute_time_skip_recommended(
                is_placement=False,
                due_lp_count=0,
                vocab_due_count=0,
                daily_new_cap_reached=False,
            )
        )
        self.assertFalse(
            compute_time_skip_recommended(
                is_placement=True,
                due_lp_count=0,
                vocab_due_count=0,
                daily_new_cap_reached=True,
            )
        )
        self.assertTrue(
            compute_time_skip_recommended(
                is_placement=False,
                due_lp_count=0,
                vocab_due_count=0,
                daily_new_cap_reached=True,
            )
        )

    def test_7_srs_audit_fallback_used_precision(self) -> None:
        # Non-mutating exposed_only / unobserved / vocab_standalone_exposed / assisted_or_hint
        # items legitimately have srs_rating=None and direction="flat" -> fallback_used MUST be False.
        with tempfile.TemporaryDirectory(prefix="kg-srs-fallback-") as tmpdir:
            audit = HiddenSrsAudit("day1", tmpdir, os.path.join(tmpdir, "db.redb"), "hydrogen-day1")
            audit.add_taught_or_placed(["lp:lex.mizu.water", "lp:gram.wo"])

            non_mutating_q = {
                "prompt_id": "st:lex.mizu.water/delayed_1",
                "activity_channel": "sentence_production",
                "outcome": "clean_one_shot",
                "side_effects": [],
                "affected_lps": [
                    {
                        "lp_id": "lp:lex.mizu.water",
                        "label": "水",
                        "role": "target",
                        "track": "production",
                        "evidence": "unaided_correct",
                        "srs_rating": "good",
                        "stability_days_before": 1.0,
                        "stability_days_after": 3.0,
                        "direction": "up",
                    },
                    {
                        "lp_id": "lp:gram.wo",
                        "label": "を",
                        "role": "support",
                        "track": "production",
                        "evidence": "exposed_only",
                        "srs_rating": None,
                        "direction": "flat",
                    },
                    {
                        "lp_id": "lp:lex.other",
                        "label": "茶",
                        "role": "support",
                        "track": "production",
                        "evidence": "unobserved",
                        "srs_rating": None,
                        "direction": "flat",
                    },
                ],
            }
            proj_ok = project_turn_reward(non_mutating_q, closed_prompt_id="st:lex.mizu.water/delayed_1")
            self.assertFalse(proj_ok.fallback_used)
            audit.on_card_settled(
                inspector={"last_question": non_mutating_q},
                proj=proj_ok,
                closed_prompt_id="st:lex.mizu.water/delayed_1",
                turn_id="turn_1",
                clean_accept_this_turn=True,
                last_feedback_code="ATTEMPT_COMPLETED",
                placement_completed=False,
                now_ms=1_700_000_000_000,
                sim_day=1,
            )

            vocab_exposed_q = {
                "prompt_id": "vocab:lex.mizu.water",
                "activity_channel": "vocab_standalone",
                "outcome": "given_up",
                "side_effects": ["Exposure only (schedule unchanged)"],
                "affected_lps": [
                    {
                        "lp_id": "lp:lex.mizu.water",
                        "label": "水",
                        "role": "target",
                        "track": "standalone_vocab",
                        "evidence": "vocab_standalone_exposed",
                        "srs_rating": None,
                        "direction": "flat",
                    }
                ],
            }
            proj_vexp = project_turn_reward(vocab_exposed_q, closed_prompt_id="vocab:lex.mizu.water")
            self.assertFalse(proj_vexp.fallback_used)

            # Mutating LP missing srs_rating -> fallback_used MUST be True
            missing_rating_q = {
                "prompt_id": "st:lex.mizu.water/delayed_1",
                "activity_channel": "sentence_production",
                "outcome": "clean_one_shot",
                "side_effects": [],
                "affected_lps": [
                    {
                        "lp_id": "lp:lex.mizu.water",
                        "label": "水",
                        "role": "target",
                        "track": "production",
                        "evidence": "unaided_correct",
                        "srs_rating": None,
                        "stability_days_before": 1.0,
                        "stability_days_after": 3.0,
                        "direction": "up",
                    }
                ],
            }
            proj_fb = project_turn_reward(missing_rating_q, closed_prompt_id="st:lex.mizu.water/delayed_1")
            self.assertTrue(proj_fb.fallback_used)

            with open(os.path.join(tmpdir, "srs-deltas.jsonl"), "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]["fallback_used"])


if __name__ == "__main__":
    unittest.main()
