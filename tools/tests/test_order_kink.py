"""Unit tests and live smoke test for `tools/order_kink.py`."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import order_kink  # noqa: E402


def _make_item(
    item_id: str,
    target_lp: str,
    support_lps: list[str] | None = None,
    prereq_lps: list[str] | None = None,
    prereq_any_of: list[list[str]] | None = None,
    band: str = "N5",
    is_tail: bool = False,
    surface: str = "",
) -> dict:
    return {
        "id": item_id,
        "target_lp": target_lp,
        "support_lps": support_lps or [],
        "prereq_lps": prereq_lps or [],
        "prereq_any_of": prereq_any_of or [],
        "band": band,
        "is_tail": is_tail,
        "target_surface": surface,
    }


def _reference_slow_sim(
    pack: dict,
    known0: set[str] | None = None,
) -> dict[str, int]:
    """Direct unindexed scalar simulation using `is_pack_prompt_meta_eligible` for parity tests."""
    known = set(known0 or ())
    utils = pack["lp_utilities"]
    by_target: dict[str, list[dict]] = {}
    for it in pack["items"]:
        by_target.setdefault(it["target_lp"], []).append(it)
    remaining = set(by_target) - known
    order: dict[str, int] = {}
    step = 0
    while remaining:
        ready = [
            lp
            for lp in remaining
            if any(
                order_kink.is_pack_prompt_meta_eligible(it, known, check_prereqs=True)
                for it in by_target[lp]
            )
        ]
        if not ready:
            break
        ready.sort(key=lambda lp: (-utils[lp], lp))
        pick = ready[0]
        step += 1
        order[pick] = step
        known.add(pick)
        remaining.remove(pick)
    return order


class TestOrderKinkEligibilityAndParity(unittest.TestCase):
    def test_is_pack_prompt_meta_eligible_support_prereq_and_or_groups(self) -> None:
        item = _make_item(
            "st:x/intro",
            "lp:lex.x",
            support_lps=["lp:sup.a", "lp:sup.b"],
            prereq_lps=["lp:pre.req"],
            prereq_any_of=[["lp:br.1a", "lp:br.1b"], ["lp:br.2"]],
        )
        # Missing support
        self.assertFalse(
            order_kink.is_pack_prompt_meta_eligible(
                item, {"lp:sup.a", "lp:pre.req", "lp:br.2"}, check_prereqs=True
            )
        )
        # Support met, check_prereqs=False -> eligible (mirrors Rust known-anchor behavior)
        self.assertTrue(
            order_kink.is_pack_prompt_meta_eligible(
                item, {"lp:sup.a", "lp:sup.b"}, check_prereqs=False
            )
        )
        # Missing prereq_lps
        self.assertFalse(
            order_kink.is_pack_prompt_meta_eligible(
                item, {"lp:sup.a", "lp:sup.b", "lp:br.2"}, check_prereqs=True
            )
        )
        # Partial OR branch 1 fails
        self.assertFalse(
            order_kink.is_pack_prompt_meta_eligible(
                item, {"lp:sup.a", "lp:sup.b", "lp:pre.req", "lp:br.1a"}, check_prereqs=True
            )
        )
        # Complete OR branch 2 succeeds
        self.assertTrue(
            order_kink.is_pack_prompt_meta_eligible(
                item, {"lp:sup.a", "lp:sup.b", "lp:pre.req", "lp:br.2"}, check_prereqs=True
            )
        )
        # Empty / starter item eligible with empty known set
        starter = _make_item("st:start/intro", "lp:gram.wa.topic")
        self.assertTrue(order_kink.is_pack_prompt_meta_eligible(starter, set(), True))

    def test_fast_sim_matches_scalar_reference_with_or_groups_and_prereq_lps(self) -> None:
        pack = {
            "lp_utilities": {
                "lp:a": 0.9,
                "lp:b": 0.8,
                "lp:c": 0.7,
                "lp:d": 0.6,
                "lp:e": 0.5,
                "lp:unreach": 0.95,
            },
            "items": [
                _make_item("i1", "lp:a"),
                _make_item("i2", "lp:b", support_lps=["lp:a"]),
                _make_item(
                    "i3",
                    "lp:c",
                    support_lps=["lp:b"],
                    prereq_lps=["lp:a"],
                    prereq_any_of=[["lp:missing"], ["lp:a", "lp:b"]],
                ),
                _make_item("i4", "lp:d", prereq_any_of=[["lp:c"]]),
                _make_item("i5", "lp:e", support_lps=["lp:d"]),
                _make_item("i6", "lp:unreach", support_lps=["lp:not_in_pack"]),
            ],
        }
        sim = order_kink.OrderKinkSimulator(pack, ordering="pure-utility")
        fast_order = sim.run()
        ref_order = _reference_slow_sim(pack)
        for idx, lp in enumerate(sim.idx_to_lp):
            self.assertEqual(fast_order[idx], ref_order.get(lp, 0), msg=f"mismatch for {lp}")

    def test_prereq_respecting_bypass_waits_for_late_prereq(self) -> None:
        # `lp:late_target` has highest utility (0.99), blocked by `lp:sup_unreach` in support_lps,
        # and declares a late prereq `lp:late_prereq` that only unlocks after a 3-step chain.
        pack = {
            "lp_utilities": {
                "lp:s1": 0.80,
                "lp:s2": 0.70,
                "lp:s3": 0.60,
                "lp:late_prereq": 0.50,
                "lp:late_target": 0.99,
            },
            "items": [
                _make_item("p1", "lp:s1"),
                _make_item("p2", "lp:s2", support_lps=["lp:s1"]),
                _make_item("p3", "lp:s3", support_lps=["lp:s2"]),
                _make_item("p4", "lp:late_prereq", support_lps=["lp:s3"]),
                _make_item(
                    "p5",
                    "lp:late_target",
                    support_lps=["lp:missing_word"],
                    prereq_any_of=[["lp:late_prereq"]],
                ),
            ],
        }
        sim = order_kink.OrderKinkSimulator(pack, ordering="pure-utility")
        target_idx = sim.lp_to_idx["lp:late_target"]
        prereq_idx = sim.lp_to_idx["lp:late_prereq"]

        # Baseline: unreachable
        base = sim.run()
        self.assertEqual(base[target_idx], 0)
        self.assertEqual(base[prereq_idx], 4)

        # Honest prereq-respecting bypass: drops support wait, STILL waits for `lp:late_prereq` (step 5)
        honest = sim.run(bypass_idxs={target_idx}, ignore_prereqs=False)
        self.assertEqual(honest[prereq_idx], 4)
        self.assertEqual(honest[target_idx], 5)

        # Ignore-prereqs mode (contrast test): jumps immediately to step 1
        unsafe = sim.run(bypass_idxs={target_idx}, ignore_prereqs=True)
        self.assertEqual(unsafe[target_idx], 1)

    def test_core_engine_tail_quota_and_tie_ranks(self) -> None:
        # 11 LPs: 10 non-tail + 1 tail with low utility; at step 10 deficit reaches 1.0 -> tail picked!
        utils = {f"lp:lex.core{i:02d}": 0.90 - i * 0.01 for i in range(10)}
        utils["lp:gram.tail"] = 0.10
        items = [
            _make_item(f"c{i}", f"lp:lex.core{i:02d}", band="N5", is_tail=False)
            for i in range(10)
        ]
        items.append(_make_item("t0", "lp:gram.tail", band="N1", is_tail=True))
        pack = {"lp_utilities": utils, "items": items}

        sim_core = order_kink.OrderKinkSimulator(pack, ordering="core-engine", tail_quota=0.10)
        o_core = sim_core.run()
        self.assertEqual(o_core[sim_core.lp_to_idx["lp:gram.tail"]], 10)

        sim_pure = order_kink.OrderKinkSimulator(pack, ordering="pure-utility")
        o_pure = sim_pure.run()
        self.assertEqual(o_pure[sim_pure.lp_to_idx["lp:gram.tail"]], 11)


class TestMetricsRankingAndMapping(unittest.TestCase):
    def test_exact_metrics_and_unreach_penalty(self) -> None:
        # 3 LPs: ideal order is a(1), b(2), c(3).
        # Actual order: c requires nothing (step 1), a requires c (step 2), b is unreachable (0).
        pack = {
            "lp_utilities": {"lp:a": 0.9, "lp:b": 0.8, "lp:c": 0.5},
            "items": [
                _make_item("ia", "lp:a", support_lps=["lp:c"]),
                _make_item("ib", "lp:b", support_lps=["lp:missing"]),
                _make_item("ic", "lp:c"),
            ],
        }
        sim = order_kink.OrderKinkSimulator(pack, ordering="pure-utility")
        order = sim.run()
        # ideal: a=1 (act=2, d=+1), b=2 (act=0, d=2500-2=2498), c=3 (act=1, d=-2)
        m = sim.metrics(order, top_k=3, unreach_penalty=2500)
        self.assertEqual(m["reached"], 2)
        self.assertEqual(m["unreach"], 1)
        self.assertEqual(m["med_delay"], 1)  # sorted([-2, 1, 2498])[1]
        self.assertEqual(m["p90_delay"], 2498)
        self.assertEqual(m["pushed_gt_500"], 1)
        self.assertEqual(m["pushed_gt_1000"], 1)
        self.assertEqual(m["sum_delay"], 1 + 2498)
        expected_util_sum = round(0.9 * 1 + 0.8 * 2498, 3)
        self.assertAlmostEqual(m["utility_sum_delay"], expected_util_sum, places=3)

        m_pen = sim.metrics(order, top_k=3, unreach_penalty=100)
        self.assertEqual(m_pen["sum_delay"], 1 + (100 - 2))

    def test_greedy_ranking_determinism_home_pack_and_bridge_b_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            staged = root / "data" / "staged"
            (staged / "batch1").mkdir(parents=True)
            (staged / "bridge-b").mkdir(parents=True)
            (staged / "batch1" / "lp-graph.json").write_text(
                json.dumps({"nodes": {"lp:lex.early": {"id": "lp:lex.early"}, "lp:lex.high": {"id": "lp:lex.high"}}}),
                encoding="utf-8",
            )
            (staged / "bridge-b" / "lp-graph.json").write_text(
                json.dumps({"nodes": {"lp:gram.bb": {"id": "lp:gram.bb"}}}),
                encoding="utf-8",
            )
            pack = {
                "lp_utilities": {
                    "lp:lex.high": 0.95,
                    "lp:gram.bb": 0.90,
                    "lp:lex.early": 0.50,
                },
                "items": [
                    _make_item("i1", "lp:lex.early", surface="はやい"),
                    _make_item("i2", "lp:lex.high", support_lps=["lp:missing_a"], surface="たかい"),
                    _make_item("i3", "lp:gram.bb", support_lps=["lp:missing_b"]),
                ],
            }
            pack_path = root / "pack.json"
            pack_path.write_text(json.dumps(pack), encoding="utf-8")

            r1 = order_kink.run_analysis(
                pack_path=pack_path,
                staged_dir=staged,
                top_k=2,
                objective="top200",
                unreach_penalty=2500,
                ordering="pure-utility",
            )
            r2 = order_kink.run_analysis(
                pack_path=pack_path,
                staged_dir=staged,
                top_k=2,
                objective="top200",
                unreach_penalty=2500,
                ordering="pure-utility",
            )
            self.assertEqual(r1["keystones"], r2["keystones"])
            self.assertEqual([k["lp_id"] for k in r1["keystones"]], ["lp:lex.high", "lp:gram.bb"])
            self.assertEqual(r1["bridge_b_count"], 1)
            self.assertEqual(r1["bridge_b_lps"], ["lp:gram.bb"])
            self.assertFalse(r1["keystones"][0]["is_bridge_b"])
            self.assertEqual(r1["keystones"][0]["home_packs"], ["batch1"])
            self.assertTrue(r1["keystones"][1]["is_bridge_b"])
            self.assertEqual(r1["keystones"][1]["home_packs"], ["bridge-b"])


class TestDbReadOnlyTmpCopySafety(unittest.TestCase):
    def test_db_tmp_copy_never_mutates_source_and_cleans_up_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = pathlib.Path(td) / "learner.redb"
            events = [
                {
                    "seq": 1,
                    "payload": {
                        "type": "prompt_assigned",
                        "target_lp_ids": ["lp:lex.done"],
                    },
                },
                {
                    "seq": 2,
                    "payload": {"type": "attempt_submitted", "completed": True},
                },
                {
                    "seq": 3,
                    "payload": {
                        "type": "prompt_assigned",
                        "target_lp_ids": ["lp:lex.abandoned_teach"],
                    },
                },
                {
                    "seq": 4,
                    "payload": {
                        "type": "preview_command",
                        "action": "core_deal",
                        "argument": "teach",
                    },
                },
                {
                    "seq": 5,
                    "payload": {"type": "prompt_given_up"},
                },
            ]
            payload_bytes = b"\n".join(json.dumps(e).encode("utf-8") for e in events)
            db_path.write_bytes(b"HEADER" + payload_bytes + b"FOOTER")
            before = os.stat(db_path)

            seen_tmp_paths: list[pathlib.Path] = []

            def record_tmp(p: pathlib.Path) -> None:
                seen_tmp_paths.append(p)
                self.assertTrue(str(p).startswith("/tmp/"))
                self.assertTrue(p.is_file())

            known_core, meta = order_kink.load_known_from_db(
                db_path, mode="core-engine", _test_hook_after_copy=record_tmp
            )
            self.assertEqual(known_core, {"lp:lex.done"})
            self.assertTrue(meta["source_untouched"])
            self.assertEqual(len(seen_tmp_paths), 1)
            self.assertFalse(seen_tmp_paths[0].exists())
            self.assertFalse(seen_tmp_paths[0].parent.exists())

            after = os.stat(db_path)
            self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
            self.assertEqual(before.st_size, after.st_size)

            # Error mid-flight must still unlink the `/tmp/` copy in `finally:`
            err_tmp_paths: list[pathlib.Path] = []

            def fail_after_copy(p: pathlib.Path) -> None:
                err_tmp_paths.append(p)
                raise ValueError("simulated parse failure")

            with self.assertRaises(ValueError):
                order_kink.load_known_from_db(
                    db_path, mode="core-engine", _test_hook_after_copy=fail_after_copy
                )
            self.assertEqual(len(err_tmp_paths), 1)
            self.assertFalse(err_tmp_paths[0].exists())
            self.assertFalse(err_tmp_paths[0].parent.exists())


class TestCliAndLiveSmoke(unittest.TestCase):
    def test_cli_json_and_simulate_pack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            p1 = root / "base.json"
            p2 = root / "cand.json"
            base_pack = {
                "lp_utilities": {"lp:a": 0.9, "lp:b": 0.5},
                "items": [
                    _make_item("ia", "lp:a", support_lps=["lp:b"]),
                    _make_item("ib", "lp:b"),
                ],
            }
            cand_pack = {
                "lp_utilities": {"lp:a": 0.9, "lp:b": 0.5},
                "items": [
                    _make_item("ia", "lp:a"),
                    _make_item("ib", "lp:b"),
                ],
            }
            p1.write_text(json.dumps(base_pack), encoding="utf-8")
            p2.write_text(json.dumps(cand_pack), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "order_kink.py"),
                    "--pack",
                    str(p1),
                    "--simulate-pack",
                    str(p2),
                    "--top-k",
                    "1",
                    "--json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["baseline"]["top200"]["sum_delay"], 1)
            self.assertEqual(parsed["simulated_pack"]["baseline"]["top200"]["sum_delay"], 0)

    @unittest.skipUnless(
        order_kink.DEFAULT_PACK_PATH.is_file(),
        "Live installed pack.json is absent",
    )
    def test_live_pack_day1_smoke_under_one_second(self) -> None:
        pack = order_kink.load_pack(order_kink.DEFAULT_PACK_PATH)
        sim = order_kink.OrderKinkSimulator(pack, known0=set(), ordering="core-engine")
        import time

        t0 = time.perf_counter()
        order = sim.run()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0)
        m200 = sim.metrics(order, 200)
        self.assertEqual(m200["evaluated"], 200)
        self.assertGreater(m200["reached"], 190)


if __name__ == "__main__":
    unittest.main()
