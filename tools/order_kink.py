#!/usr/bin/env python3
"""Simulator and greedy keystone ranker for kotogram LP introduction order kinks.

Models `core_engine.rs` `is_pack_prompt_meta_eligible` (`support_lps`, `prereq_lps`,
and `prereq_any_of`) and `kg-schedule/src/policy.rs` frontier selection ordering
(`tail_quota=0.10`, `anchor_order_ranks`) using a fast `heapq` + inverted-index
simulator. Supports both Day-1 (empty known set) and read-only learner DB snapshots
via disposable `/tmp/` copies.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

DEFAULT_PACK_PATH = pathlib.Path.home() / ".gemini/config/plugins/kotogram/data/pack.json"
DEFAULT_UNREACH_PENALTY = 2500
DEFAULT_TOP_K = 40
DEFAULT_TAIL_QUOTA = 0.10

PLACEMENT_CREDIT_TIERS = {
    "placement_direct_pass",
    "placement_dag_credit",
    "placement_stratum_credit",
    "placement_vocab_pass",
}


def find_repo_root(start: pathlib.Path | None = None) -> pathlib.Path | None:
    """Locate the kotogram repository root containing `data/staged`."""
    candidates = []
    if start is not None:
        candidates.extend([start, *start.parents])
    here = pathlib.Path(__file__).resolve()
    candidates.extend([here.parent, *here.parents])
    cwd = pathlib.Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    for cand in candidates:
        if (cand / "data" / "staged").is_dir():
            return cand
    return None


def is_pack_prompt_meta_eligible(
    item: dict[str, Any],
    known_lps: set[str],
    check_prereqs: bool = True,
) -> bool:
    """Exact Python equivalent of `core_engine.rs::is_pack_prompt_meta_eligible`."""
    for sup in item.get("support_lps") or ():
        if sup not in known_lps:
            return False
    if check_prereqs:
        for pre in item.get("prereq_lps") or ():
            if pre not in known_lps:
                return False
        pany = item.get("prereq_any_of") or ()
        if pany and not any(all(x in known_lps for x in branch) for branch in pany):
            return False
    return True


def load_pack(pack_path: pathlib.Path) -> dict[str, Any]:
    """Load and validate minimal structure of a `kotogram-dev-preview/v1` pack."""
    raw = pack_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict) or "items" not in data:
        raise ValueError(f"Invalid pack JSON structure: {pack_path}")
    return data


def load_pack_owners(staged_dir: pathlib.Path | None) -> dict[str, list[str]]:
    """Map LP ID -> sorted list of staged pack directories defining it in `lp-graph.json`."""
    owners: dict[str, set[str]] = defaultdict(set)
    if staged_dir is None or not staged_dir.is_dir():
        return {}
    for p in sorted(staged_dir.glob("*/lp-graph.json")):
        pack_name = p.parent.name
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(g, dict):
            continue
        lps = g.get("learning_points") or g.get("lps") or g.get("nodes") or []
        if isinstance(lps, dict):
            for k in lps:
                owners[k].add(pack_name)
        elif isinstance(lps, list):
            for node in lps:
                if isinstance(node, dict):
                    nid = node.get("id") or node.get("lp_id")
                    if isinstance(nid, str) and nid:
                        owners[nid].add(pack_name)
    return {k: sorted(v) for k, v in owners.items()}


def load_vocab_tiers(vocab_obligations_path: pathlib.Path | None) -> dict[str, str]:
    """Map vocab LP ID -> tier (`core`, `mid`, `low`, `idiom`, `unweighted_tail`)."""
    if vocab_obligations_path is None or not vocab_obligations_path.is_file():
        return {}
    try:
        doc = json.loads(vocab_obligations_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    tiers: dict[str, str] = {}
    for entry in doc.get("obligations") or []:
        if isinstance(entry, dict):
            lp_id = entry.get("lp_id")
            tier = entry.get("tier")
            if isinstance(lp_id, str) and isinstance(tier, str):
                tiers[lp_id] = tier
    return tiers


def _scan_redb_events(tmp_db_path: pathlib.Path, profile_id: str | None = None) -> list[dict[str, Any]]:
    """Read event JSON objects from an already-isolated `/tmp/` `.redb` copy."""
    with open(tmp_db_path, "rb") as fh:
        data = fh.read()
    decoder = json.JSONDecoder()
    events: list[dict[str, Any]] = []
    seen_seqs: set[int] = set()
    needle = b'{"seq":'
    pos = 0
    while True:
        idx = data.find(needle, pos)
        if idx == -1:
            break
        chunk = data[idx : idx + 262144].decode("utf-8", errors="ignore")
        try:
            obj, end = decoder.raw_decode(chunk)
        except Exception:
            pos = idx + len(needle)
            continue
        pos = idx + max(len(needle), end)
        if not isinstance(obj, dict) or "seq" not in obj or "payload" not in obj:
            continue
        if profile_id and obj.get("profile_id") != profile_id:
            continue
        seq = obj.get("seq")
        if isinstance(seq, int):
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
        events.append(obj)
    events.sort(key=lambda e: int(e.get("seq", 0)))
    return events


def _extract_known_from_events(events: list[dict[str, Any]], mode: str) -> set[str]:
    """Extract known sentence-gate LPs matching `core-engine` or `prototype` semantics."""
    if mode not in ("core-engine", "prototype"):
        raise ValueError(f"Unsupported db-known-mode: {mode}")

    known: set[str] = set()
    if mode == "prototype":
        for ev in events:
            p = ev.get("payload") or {}
            ptype = p.get("type")
            if ptype == "prompt_assigned":
                for lp in p.get("target_lp_ids") or ():
                    if isinstance(lp, str) and lp:
                        known.add(lp)
            elif ptype == "preview_command" and p.get("action") in ("vocab:deal", "vocab:graded"):
                arg = p.get("argument")
                if isinstance(arg, str):
                    try:
                        parsed = json.loads(arg)
                        lp = parsed.get("lp_id")
                        if isinstance(lp, str) and lp:
                            known.add(lp)
                    except Exception:
                        pass
            elif ptype == "preview_command" and p.get("action") == "placement:completed":
                arg = p.get("argument")
                if isinstance(arg, str):
                    try:
                        comp = json.loads(arg)
                        for item in comp.get("items") or ():
                            if item.get("track_p_eligible") and isinstance(item.get("lp_id"), str):
                                known.add(item["lp_id"])
                    except Exception:
                        pass
        return known

    # `core-engine` parity: mirrors `core_engine.rs::mark_known_lp` call sites.
    pending_targets: list[str] = []
    pending_in_teach = False
    pending_had_progress = False
    for ev in events:
        p = ev.get("payload") or {}
        ptype = p.get("type")
        if ptype == "prompt_assigned":
            pending_targets = [
                lp for lp in (p.get("target_lp_ids") or ()) if isinstance(lp, str) and lp
            ]
            pending_in_teach = False
            pending_had_progress = False
        elif ptype in ("attempt_applied", "hint_issued"):
            pending_had_progress = True
        elif ptype == "attempt_submitted":
            pending_had_progress = True
            if p.get("completed"):
                known.update(pending_targets)
                pending_targets = []
        elif ptype == "prompt_given_up":
            if not pending_in_teach or pending_had_progress:
                known.update(pending_targets)
            pending_targets = []
        elif ptype == "prompt_moved_on":
            if not pending_in_teach:
                known.update(pending_targets)
            pending_targets = []
        elif ptype == "evidence_ingested":
            for lp in p.get("updated_lps") or ():
                if isinstance(lp, str) and lp:
                    known.add(lp)
        elif ptype == "preview_command":
            action = p.get("action")
            arg = p.get("argument")
            if action == "core_deal" and arg == "teach":
                pending_in_teach = True
            elif action == "placement:completed" and isinstance(arg, str):
                try:
                    comp = json.loads(arg)
                    for item in comp.get("items") or ():
                        lp = item.get("lp_id")
                        if not isinstance(lp, str) or not lp:
                            continue
                        tier = str(item.get("tier") or "")
                        track_p = item.get("track_p_eligible")
                        if track_p is True or (track_p is None and tier in PLACEMENT_CREDIT_TIERS and not lp.startswith("lp:lex.")):
                            known.add(lp)
                except Exception:
                    pass
    return known


def load_known_from_db(
    db_path: pathlib.Path,
    mode: str = "core-engine",
    profile_id: str | None = None,
    _test_hook_after_copy: Any = None,
) -> tuple[set[str], dict[str, Any]]:
    """Safely load known LPs by copying `db_path` to a disposable `/tmp/` directory.

    NEVER opens `db_path` directly for parsing; verifies source `mtime_ns` and `size`
    remain untouched and always removes the `/tmp/` copy in `finally:`.
    """
    src = db_path.expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Learner DB snapshot not found: {src}")

    before_stat = os.stat(src)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(dir="/tmp", prefix="order_kink_db_"))
    tmp_db = tmp_dir / "snapshot.redb"
    try:
        shutil.copy2(src, tmp_db)
        if _test_hook_after_copy is not None:
            _test_hook_after_copy(tmp_db)
        events = _scan_redb_events(tmp_db, profile_id=profile_id)
        known = _extract_known_from_events(events, mode=mode)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        after_stat = os.stat(src)
        if (
            after_stat.st_mtime_ns != before_stat.st_mtime_ns
            or after_stat.st_size != before_stat.st_size
        ):
            raise RuntimeError(
                "Source DB metadata changed during read-only snapshot inspection"
            )

    meta = {
        "events_scanned": len(events),
        "known_count": len(known),
        "db_known_mode": mode,
        "source_untouched": True,
        "source_size": before_stat.st_size,
        "source_mtime_ns": before_stat.st_mtime_ns,
    }
    return known, meta


@dataclass(frozen=True)
class KeystoneResult:
    rank: int
    lp_id: str
    label: str
    band: str
    is_tail: bool
    tier: str | None
    home_packs: list[str]
    is_bridge_b: bool
    utility: float
    ideal_unseen_rank: int
    current_step: int | None
    post_bypass_step: int
    final_step: int
    marginal_gain: float
    prereqs: list[dict[str, Any]]
    late_prereq_flag: bool
    late_prereq_reason: str | None
    early_word_pool: list[dict[str, Any]]


class OrderKinkSimulator:
    """Fast `heapq` + inverted-index LP introduction simulator."""

    def __init__(
        self,
        pack: dict[str, Any],
        known0: set[str] | None = None,
        ordering: str = "core-engine",
        tail_quota: float = DEFAULT_TAIL_QUOTA,
        seed: int | None = None,
    ) -> None:
        if ordering not in ("core-engine", "pure-utility"):
            raise ValueError(f"Unsupported ordering mode: {ordering}")
        self.ordering = ordering
        self.tail_quota = tail_quota
        self.items: list[dict[str, Any]] = pack.get("items") or []
        raw_utils: dict[str, float] = pack.get("lp_utilities") or {}
        self.known0: set[str] = set(known0 or ())

        # Match `core_engine.rs`: gather all target LPs & utilities (fallback 1.0 if omitted).
        utils: dict[str, float] = {}
        for lp, val in raw_utils.items():
            if isinstance(val, (int, float)) and val > 0.0:
                utils[lp] = float(val)
        for it in self.items:
            t_lp = it["target_lp"]
            if t_lp not in utils:
                utils[t_lp] = 1.0
        self.utils = utils

        # Catalog indices matching `core_engine.rs::build_catalog_indices`.
        raw_seed = pack.get("seed") if seed is None else seed
        seed_val = int(raw_seed) if raw_seed is not None else 0
        n_prompts = len(self.items)
        shift = (seed_val % n_prompts) if n_prompts > 0 else 0
        self.anchor_order_ranks: dict[str, int] = {}
        self.tail_lps: set[str] = set()
        self.band_of: dict[str, str] = {}
        self.items_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, it in enumerate(self.items):
            lp = it["target_lp"]
            self.items_by_target[lp].append(it)
            if lp not in self.anchor_order_ranks:
                self.anchor_order_ranks[lp] = (idx + n_prompts - shift) % n_prompts
            if it.get("is_tail") or str(it.get("band", "")).upper() == "N1":
                self.tail_lps.add(lp)
            if lp not in self.band_of and it.get("band"):
                self.band_of[lp] = str(it["band"])

        # Ideal ranking among all LPs and among unseen LPs.
        self.all_ranked = sorted(utils.items(), key=lambda kv: (-kv[1], kv[0]))
        self.ideal_global = {lp: i + 1 for i, (lp, _) in enumerate(self.all_ranked)}
        self.unseen_ranked = [lp for lp, _ in self.all_ranked if lp not in self.known0]
        self.ideal_unseen = {lp: i + 1 for i, lp in enumerate(self.unseen_ranked)}

        self.lp_to_idx = {lp: i for i, lp in enumerate(self.unseen_ranked)}
        self.idx_to_lp = list(self.unseen_ranked)
        self.M = len(self.unseen_ranked)
        self.util_arr = [utils[lp] for lp in self.unseen_ranked]
        self.known_count = len(self.known0)

        self.is_tail_arr = [lp in self.tail_lps for lp in self.idx_to_lp]
        self.is_vocab_arr = [lp.startswith("lp:lex.") for lp in self.idx_to_lp]
        self.rot_rank_arr = [self.anchor_order_ranks.get(lp, i) for i, lp in enumerate(self.idx_to_lp)]

        self.base_clause_target: list[int] = []
        self.base_clause_rem: list[int] = []
        self.watchers: list[list[int]] = [[] for _ in range(self.M)]
        self.init_ready: list[int] = []
        self.init_ready_set: set[int] = set()
        self.bypass_prereqs: list[list[frozenset[int]]] = [[] for _ in range(self.M)]
        self.has_items = [False] * self.M

        seen_clauses: list[set[frozenset[int]]] = [set() for _ in range(self.M)]
        seen_prereqs: list[set[frozenset[int]]] = [set() for _ in range(self.M)]

        for it in self.items:
            t_lp = it["target_lp"]
            t_idx = self.lp_to_idx.get(t_lp)
            if t_idx is None:
                continue
            self.has_items[t_idx] = True
            sups = it.get("support_lps") or []
            plps = it.get("prereq_lps") or []
            pany = it.get("prereq_any_of") or []

            # Pre-check prereq_lps + prereq_any_of branches for prereq-respecting bypasses.
            plps_ok = all((x in self.known0) or (x in self.lp_to_idx) for x in plps)
            plps_idx = frozenset(self.lp_to_idx[x] for x in plps if x not in self.known0) if plps_ok else None

            if plps_ok and plps_idx is not None and t_idx not in plps_idx:
                if not pany:
                    seen_prereqs[t_idx].add(plps_idx)
                else:
                    for br in pany:
                        if all((x in self.known0) or (x in self.lp_to_idx) for x in br):
                            br_idx = plps_idx | frozenset(
                                self.lp_to_idx[x] for x in br if x not in self.known0
                            )
                            if t_idx not in br_idx:
                                seen_prereqs[t_idx].add(br_idx)

            # Full item eligibility: support_lps + prereq_lps + prereq_any_of.
            if not plps_ok or plps_idx is None:
                continue
            if not all((s in self.known0) or (s in self.lp_to_idx) for s in sups):
                continue
            sup_and_pre = {self.lp_to_idx[s] for s in sups if s not in self.known0} | plps_idx
            branches = pany if pany else [[]]
            for br in branches:
                if not all((x in self.known0) or (x in self.lp_to_idx) for x in br):
                    continue
                req = frozenset(sup_and_pre | {self.lp_to_idx[x] for x in br if x not in self.known0})
                if t_idx in req:
                    continue
                seen_clauses[t_idx].add(req)

        for t_idx in range(self.M):
            if not self.has_items[t_idx]:
                continue
            for req in seen_clauses[t_idx]:
                if not req:
                    if t_idx not in self.init_ready_set:
                        self.init_ready_set.add(t_idx)
                        self.init_ready.append(t_idx)
                else:
                    cid = len(self.base_clause_target)
                    self.base_clause_target.append(t_idx)
                    self.base_clause_rem.append(len(req))
                    for dep in req:
                        self.watchers[dep].append(cid)
            self.bypass_prereqs[t_idx] = list(seen_prereqs[t_idx])

        heapq.heapify(self.init_ready)

    def run(
        self,
        bypass_idxs: set[int] | None = None,
        ignore_prereqs: bool = False,
    ) -> list[int]:
        """Run the simulation and return 1-based introduction step per unseen LP (0 if unreachable)."""
        if self.ordering == "pure-utility":
            return self._run_pure_utility(bypass_idxs=bypass_idxs, ignore_prereqs=ignore_prereqs)
        return self._run_core_engine(bypass_idxs=bypass_idxs, ignore_prereqs=ignore_prereqs)

    def _build_bypass_clauses(
        self,
        bypass_idxs: set[int],
        ready: bytearray,
        ignore_prereqs: bool,
    ) -> tuple[list[int], dict[int, list[int]] | None, list[int], list[int]]:
        """Return (newly_ready_targets, extra_watchers, ext_rem, ext_target)."""
        newly_ready: list[int] = []
        if ignore_prereqs:
            for t in bypass_idxs:
                if self.has_items[t] and not ready[t]:
                    ready[t] = 1
                    newly_ready.append(t)
            return newly_ready, None, [], []

        extra_watchers: dict[int, list[int]] = defaultdict(list)
        ext_rem: list[int] = []
        ext_target: list[int] = []
        for t in bypass_idxs:
            if ready[t]:
                continue
            prereqs = self.bypass_prereqs[t]
            if not prereqs:
                continue
            if any(len(br) == 0 for br in prereqs):
                ready[t] = 1
                newly_ready.append(t)
            else:
                for br in prereqs:
                    eid = len(ext_rem)
                    ext_rem.append(len(br))
                    ext_target.append(t)
                    for dep in br:
                        extra_watchers[dep].append(eid)
        return newly_ready, (extra_watchers if ext_rem else None), ext_rem, ext_target

    def _run_pure_utility(
        self,
        bypass_idxs: set[int] | None = None,
        ignore_prereqs: bool = False,
    ) -> list[int]:
        M = self.M
        rem = self.base_clause_rem[:]
        ctarget = self.base_clause_target
        watchers = self.watchers
        ready = bytearray(M)
        heap = self.init_ready[:]
        for t in heap:
            ready[t] = 1

        extra_watchers = None
        ext_rem: list[int] = []
        ext_target: list[int] = []
        if bypass_idxs:
            newly_ready, extra_watchers, ext_rem, ext_target = self._build_bypass_clauses(
                bypass_idxs, ready, ignore_prereqs
            )
            for t in newly_ready:
                heapq.heappush(heap, t)

        order = [0] * M
        step = 0
        heappop = heapq.heappop
        heappush = heapq.heappush

        while heap:
            pick = heappop(heap)
            step += 1
            order[pick] = step
            for cid in watchers[pick]:
                r = rem[cid] - 1
                rem[cid] = r
                if r == 0:
                    t = ctarget[cid]
                    if not ready[t]:
                        ready[t] = 1
                        heappush(heap, t)
            if extra_watchers:
                ecids = extra_watchers.get(pick)
                if ecids:
                    for eid in ecids:
                        r = ext_rem[eid] - 1
                        ext_rem[eid] = r
                        if r == 0:
                            t = ext_target[eid]
                            if not ready[t]:
                                ready[t] = 1
                                heappush(heap, t)
        return order

    def _run_core_engine(
        self,
        bypass_idxs: set[int] | None = None,
        ignore_prereqs: bool = False,
    ) -> list[int]:
        """Exact frontier selection ordering matching `core_engine.rs` + `policy.rs`."""
        M = self.M
        rem = self.base_clause_rem[:]
        ctarget = self.base_clause_target
        watchers = self.watchers
        ready = bytearray(M)
        init_list = self.init_ready[:]
        for t in init_list:
            ready[t] = 1

        extra_watchers = None
        ext_rem: list[int] = []
        ext_target: list[int] = []
        if bypass_idxs:
            newly_ready, extra_watchers, ext_rem, ext_target = self._build_bypass_clauses(
                bypass_idxs, ready, ignore_prereqs
            )
            init_list.extend(newly_ready)

        util_arr = self.util_arr
        is_tail_arr = self.is_tail_arr
        is_vocab_arr = self.is_vocab_arr
        rot_rank_arr = self.rot_rank_arr
        idx_to_lp = self.idx_to_lp

        reg_heap = [(-util_arr[t], 0, rot_rank_arr[t], idx_to_lp[t], t) for t in init_list]
        tail_g = []
        tail_v = []
        for t in init_list:
            if is_tail_arr[t]:
                entry = (0, rot_rank_arr[t], idx_to_lp[t], t)
                (tail_v if is_vocab_arr[t] else tail_g).append(entry)

        heapq.heapify(reg_heap)
        heapq.heapify(tail_g)
        heapq.heapify(tail_v)

        picked = bytearray(M)
        order = [0] * M
        step = 0
        deficit = 0.0
        last_kind: str | None = None
        tail_quota = self.tail_quota
        heappop = heapq.heappop
        heappush = heapq.heappush

        def pop_tail(q: list[tuple[int, int, str, int]]) -> int:
            while q:
                _, _, _, t_idx = heappop(q)
                if not picked[t_idx]:
                    return t_idx
            return -1

        def push_ready(t_idx: int, unlock_step: int) -> None:
            ready[t_idx] = 1
            heappush(reg_heap, (-util_arr[t_idx], unlock_step, rot_rank_arr[t_idx], idx_to_lp[t_idx], t_idx))
            if is_tail_arr[t_idx]:
                heappush(
                    tail_v if is_vocab_arr[t_idx] else tail_g,
                    (unlock_step, rot_rank_arr[t_idx], idx_to_lp[t_idx], t_idx),
                )

        while reg_heap:
            deficit += tail_quota
            while tail_g and picked[tail_g[0][3]]:
                heappop(tail_g)
            while tail_v and picked[tail_v[0][3]]:
                heappop(tail_v)
            has_tail = bool(tail_g or tail_v)
            pick = -1
            if tail_quota > 0.0 and deficit + 1e-12 >= 1.0 and has_tail:
                pref = "V" if last_kind == "G" else "G"
                if pref == "V" and tail_v:
                    pick = pop_tail(tail_v)
                elif pref == "G" and tail_g:
                    pick = pop_tail(tail_g)
                elif tail_v:
                    pick = pop_tail(tail_v)
                elif tail_g:
                    pick = pop_tail(tail_g)
                if pick != -1:
                    deficit = max(0.0, deficit - 1.0)
                    last_kind = "V" if is_vocab_arr[pick] else "G"

            if pick == -1:
                if not has_tail and deficit > 1.0:
                    deficit = 1.0
                while reg_heap:
                    _, _, _, _, cand = heappop(reg_heap)
                    if not picked[cand]:
                        pick = cand
                        break
                if pick == -1:
                    break
                if is_tail_arr[pick]:
                    deficit = max(0.0, deficit - 1.0)
                    last_kind = "V" if is_vocab_arr[pick] else "G"

            picked[pick] = 1
            step += 1
            order[pick] = step

            for cid in watchers[pick]:
                r = rem[cid] - 1
                rem[cid] = r
                if r == 0:
                    t = ctarget[cid]
                    if not ready[t]:
                        push_ready(t, step)
            if extra_watchers:
                ecids = extra_watchers.get(pick)
                if ecids:
                    for eid in ecids:
                        r = ext_rem[eid] - 1
                        ext_rem[eid] = r
                        if r == 0:
                            t = ext_target[eid]
                            if not ready[t]:
                                push_ready(t, step)

        return order

    def metrics(
        self,
        order: list[int],
        top_k: int,
        unreach_penalty: int = DEFAULT_UNREACH_PENALTY,
    ) -> dict[str, Any]:
        """Compute delay metrics over the top-`top_k` unseen LPs by ideal utility rank."""
        n = min(top_k, self.M)
        if n == 0:
            return {
                "top_k": top_k,
                "evaluated": 0,
                "reached": 0,
                "unreach": 0,
                "med_delay": 0,
                "p90_delay": 0,
                "pushed_gt_500": 0,
                "pushed_gt_1000": 0,
                "sum_delay": 0,
                "utility_sum_delay": 0.0,
            }

        delays: list[int] = []
        unreach = 0
        p500 = 0
        p1000 = 0
        pos_sum = 0
        util_sum = 0.0
        u_arr = self.util_arr
        for i in range(n):
            act = order[i]
            ideal = i + 1
            if act == 0:
                unreach += 1
                d = unreach_penalty - ideal
                delays.append(d)
                p500 += 1
                p1000 += 1
                if d > 0:
                    pos_sum += d
                    util_sum += u_arr[i] * d
            else:
                d = act - ideal
                delays.append(d)
                if act > 500:
                    p500 += 1
                if act > 1000:
                    p1000 += 1
                if d > 0:
                    pos_sum += d
                    util_sum += u_arr[i] * d

        ds = sorted(delays)
        return {
            "top_k": top_k,
            "evaluated": n,
            "reached": n - unreach,
            "unreach": unreach,
            "med_delay": ds[n // 2],
            "p90_delay": ds[min(n - 1, int(n * 0.9))],
            "pushed_gt_500": p500,
            "pushed_gt_1000": p1000,
            "sum_delay": pos_sum,
            "utility_sum_delay": round(util_sum, 3),
        }

    def eval_objective(
        self,
        order: list[int],
        objective: str,
        unreach_penalty: int = DEFAULT_UNREACH_PENALTY,
    ) -> float:
        """Evaluate scalar minimization objective (`top400`, `top200`, or `utility`)."""
        if objective == "top200":
            lim = min(200, self.M)
            weighted = False
        elif objective == "top400":
            lim = min(400, self.M)
            weighted = False
        elif objective == "utility":
            lim = min(500, self.M)
            weighted = True
        else:
            raise ValueError(f"Unsupported objective: {objective}")

        total = 0.0
        u_arr = self.util_arr
        for i in range(lim):
            act = order[i]
            ideal = i + 1
            d = (unreach_penalty - ideal) if act == 0 else (act - ideal)
            if d > 0:
                total += (u_arr[i] * d) if weighted else float(d)
        return total


def build_lp_word_info(pack: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Build clean surface/gloss lookup from pack metadata (zero paths or PII)."""
    info: dict[str, dict[str, str]] = {}
    for v in pack.get("vocab_items") or ():
        lp = v.get("lp_id")
        if isinstance(lp, str) and lp and lp not in info:
            surf = str(v.get("canonical_display") or "").strip()
            gloss = str(v.get("prompt_token") or "").strip()
            info[lp] = {"surface": surf, "gloss": gloss}
    for it in pack.get("items") or ():
        lp = it.get("target_lp")
        if isinstance(lp, str) and lp and lp not in info:
            surf = str(it.get("target_surface") or "").strip()
            info[lp] = {"surface": surf, "gloss": ""}
    return info


def extract_prereqs_for_lp(
    sim: OrderKinkSimulator,
    lp_id: str,
    base_order: list[int],
    final_order: list[int],
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Summarize declared prereqs (`prereq_lps` & `prereq_any_of`) and late-prereq flags."""
    items = sim.items_by_target.get(lp_id, [])
    seen_sigs: set[tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]] = set()
    prereq_entries: list[dict[str, Any]] = []

    def step_of(dep_lp: str, order: list[int]) -> int | str:
        if dep_lp in sim.known0:
            return 0
        idx = sim.lp_to_idx.get(dep_lp)
        if idx is None:
            return "NOT_IN_CATALOG"
        st = order[idx]
        return "UNREACH" if st == 0 else st

    for it in items:
        plps = tuple(it.get("prereq_lps") or ())
        pany = tuple(tuple(br) for br in (it.get("prereq_any_of") or ()))
        sig = (plps, pany)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        if not plps and not pany:
            prereq_entries.append({"prereq_lps": [], "prereq_any_of": [], "all_known_at_start": True})
            continue
        entry: dict[str, Any] = {
            "prereq_lps": [
                {
                    "lp_id": dep,
                    "baseline_step": step_of(dep, base_order),
                    "post_k_step": step_of(dep, final_order),
                }
                for dep in plps
            ],
            "prereq_any_of": [
                [
                    {
                        "lp_id": dep,
                        "baseline_step": step_of(dep, base_order),
                        "post_k_step": step_of(dep, final_order),
                    }
                    for dep in br
                ]
                for br in pany
            ],
        }
        prereq_entries.append(entry)

    idx = sim.lp_to_idx[lp_id]
    final_step = final_order[idx]
    late_reasons: list[str] = []
    if final_step == 0:
        late_reasons.append("remains_unreachable_after_bypass")
    elif final_step > 500:
        late_reasons.append(f"post_bypass_step_gt_500 (+{final_step})")

    # Check if every satisfiable prereq branch still relies on a late (>500 or UNREACH) LP.
    has_early_prereq = False
    for it in items:
        plps = it.get("prereq_lps") or []
        pany = it.get("prereq_any_of") or []
        plps_early = all(
            (d in sim.known0) or (d in sim.lp_to_idx and 0 < final_order[sim.lp_to_idx[d]] <= 500)
            for d in plps
        )
        if not plps_early:
            continue
        if not pany:
            has_early_prereq = True
            break
        for br in pany:
            if all(
                (d in sim.known0) or (d in sim.lp_to_idx and 0 < final_order[sim.lp_to_idx[d]] <= 500)
                for d in br
            ):
                has_early_prereq = True
                break
        if has_early_prereq:
            break

    if not has_early_prereq and items:
        late_reasons.append("declared_prereq_unlocked_after_step_500")

    late_flag = bool(late_reasons)
    return prereq_entries, late_flag, ("; ".join(late_reasons) if late_reasons else None)


def build_early_word_pool(
    sim: OrderKinkSimulator,
    final_order: list[int],
    target_step: int,
    word_info: dict[str, dict[str, str]],
    limit: int = 120,
) -> list[dict[str, Any]]:
    """Return early/core `lp:lex.*` words guaranteed known before `target_step`."""
    pool: list[dict[str, Any]] = []
    # Include already-known vocab LPs first, then newly unlocked vocab LPs before `target_step`.
    for lp in sorted(sim.known0):
        if not lp.startswith("lp:lex."):
            continue
        meta = word_info.get(lp, {})
        pool.append(
            {
                "lp_id": lp,
                "surface": meta.get("surface", ""),
                "gloss": meta.get("gloss", ""),
                "step": 0,
            }
        )

    unlocked_before: list[tuple[int, int, str]] = []
    for idx, step in enumerate(final_order):
        if step == 0 or (target_step > 0 and step >= target_step):
            continue
        lp = sim.idx_to_lp[idx]
        if lp.startswith("lp:lex."):
            unlocked_before.append((step, idx, lp))
    unlocked_before.sort()
    for step, _, lp in unlocked_before:
        meta = word_info.get(lp, {})
        pool.append(
            {
                "lp_id": lp,
                "surface": meta.get("surface", ""),
                "gloss": meta.get("gloss", ""),
                "step": step,
            }
        )
    return pool[:limit]


def greedy_select_keystones(
    sim: OrderKinkSimulator,
    top_k: int = DEFAULT_TOP_K,
    objective: str = "top400",
    unreach_penalty: int = DEFAULT_UNREACH_PENALTY,
    pool_size: int | None = None,
) -> dict[str, Any]:
    """Select top-K prereq-respecting bypass keystones by greedy marginal gain."""
    if pool_size is None:
        if objective == "top200":
            pool_size = 300
        elif objective == "utility":
            pool_size = 600
        else:
            pool_size = 500
    eff_pool = sim.M if pool_size <= 0 else min(pool_size, sim.M)

    base_order = sim.run()
    cur_order = base_order
    cur_val = sim.eval_objective(cur_order, objective, unreach_penalty=unreach_penalty)

    selected: set[int] = set()
    raw_picked: list[tuple[int, float, int, int]] = []
    checkpoints: dict[int, dict[str, Any]] = {}

    for step_num in range(1, top_k + 1):
        cands = [
            i
            for i in range(eff_pool)
            if i not in selected
            and sim.bypass_prereqs[i]
            and (cur_order[i] == 0 or cur_order[i] > i + 1 + 10)
        ]
        best_i = -1
        best_gain = -1.0
        best_order: list[int] | None = None
        for i in cands:
            selected.add(i)
            cand_order = sim.run(selected)
            selected.remove(i)
            cand_val = sim.eval_objective(
                cand_order, objective, unreach_penalty=unreach_penalty
            )
            gain = cur_val - cand_val
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_i = i
                best_order = cand_order
            elif abs(gain - best_gain) <= 1e-12 and best_i != -1:
                # Deterministic tie-break: higher utility (smaller idx), then lp_id.
                if (i, sim.idx_to_lp[i]) < (best_i, sim.idx_to_lp[best_i]):
                    best_gain = gain
                    best_i = i
                    best_order = cand_order

        if best_i == -1 or best_gain <= 0.0 or best_order is None:
            break
        old_step = cur_order[best_i]
        new_step = best_order[best_i]
        selected.add(best_i)
        cur_order = best_order
        cur_val -= best_gain
        raw_picked.append((best_i, best_gain, old_step, new_step))

        if step_num in (20, 25, 30, 35, 40, top_k):
            checkpoints[step_num] = {
                "top100": sim.metrics(cur_order, 100, unreach_penalty),
                "top200": sim.metrics(cur_order, 200, unreach_penalty),
                "top400": sim.metrics(cur_order, 400, unreach_penalty),
            }

    return {
        "base_order": base_order,
        "final_order": cur_order,
        "raw_picked": raw_picked,
        "checkpoints": checkpoints,
    }


def enrich_keystones(
    sim: OrderKinkSimulator,
    selection: dict[str, Any],
    owners: dict[str, list[str]],
    tiers: dict[str, str],
    word_info: dict[str, dict[str, str]],
    include_word_pool: bool = True,
) -> list[KeystoneResult]:
    """Attach home staged pack, `bridge-b/` flag, band, tier, prereqs, and word pools."""
    base_order = selection["base_order"]
    final_order = selection["final_order"]
    results: list[KeystoneResult] = []
    for rank, (idx, gain, _, post_bypass_step) in enumerate(selection["raw_picked"], 1):
        lp_id = sim.idx_to_lp[idx]
        home_packs = owners.get(lp_id, [])
        is_bridge_b = "bridge-b" in home_packs
        prereqs, late_flag, late_reason = extract_prereqs_for_lp(
            sim, lp_id, base_order, final_order
        )
        base_step_val = base_order[idx]
        final_step_val = final_order[idx]
        early_pool = (
            build_early_word_pool(sim, final_order, final_step_val, word_info)
            if include_word_pool
            else []
        )
        meta = word_info.get(lp_id, {})
        results.append(
            KeystoneResult(
                rank=rank,
                lp_id=lp_id,
                label=meta.get("surface") or meta.get("gloss") or "",
                band=sim.band_of.get(lp_id, "?"),
                is_tail=sim.is_tail_arr[idx],
                tier=tiers.get(lp_id),
                home_packs=home_packs,
                is_bridge_b=is_bridge_b,
                utility=round(sim.util_arr[idx], 6),
                ideal_unseen_rank=idx + 1,
                current_step=None if base_step_val == 0 else base_step_val,
                post_bypass_step=post_bypass_step,
                final_step=final_step_val,
                marginal_gain=round(gain, 3),
                prereqs=prereqs,
                late_prereq_flag=late_flag,
                late_prereq_reason=late_reason,
                early_word_pool=early_pool,
            )
        )
    return results


def summarize_baseline(
    sim: OrderKinkSimulator,
    order: list[int],
    unreach_penalty: int,
) -> dict[str, Any]:
    """Compute top-100, top-200, and top-400 summaries for a simulation run."""
    return {
        "top100": sim.metrics(order, 100, unreach_penalty),
        "top200": sim.metrics(order, 200, unreach_penalty),
        "top400": sim.metrics(order, 400, unreach_penalty),
    }


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise human-readable Markdown summary from analysis payload."""
    lines: list[str] = []
    cfg = payload["config"]
    lines.append(
        f"# Order Kink Analysis (`{cfg['mode']}`, ordering=`{cfg['ordering']}`, "
        f"objective=`{cfg['objective']}`, K={cfg['top_k']})"
    )
    lines.append("")
    lines.append(
        f"- **Catalog**: {cfg['total_lps']} LPs, {cfg['total_items']} items, "
        f"known0={cfg['known_count']}, unseen={cfg['unseen_count']}"
    )
    lines.append(f"- **Single sim runtime**: {payload['timing']['single_sim_ms']:.2f} ms")
    lines.append(f"- **Bridge-B count in top-{len(payload['keystones'])}**: {payload['bridge_b_count']}")
    lines.append("")
    lines.append("## Baseline vs Post-Bypass Checkpoints")
    lines.append("")
    lines.append(
        "| Checkpoint | Top-100 sum (med / p90) | Top-200 sum (med / p90 / >500 / >1k) | "
        "Top-400 sum (med / p90 / unreach) | Top-400 utility_sum |"
    )
    lines.append("|---|---:|---:|---:|---:|")

    def row(label: str, summary: dict[str, Any]) -> str:
        m100 = summary["top100"]
        m200 = summary["top200"]
        m400 = summary["top400"]
        return (
            f"| {label} | "
            f"{m100['sum_delay']} ({m100['med_delay']:+d} / {m100['p90_delay']:+d}) | "
            f"{m200['sum_delay']} ({m200['med_delay']:+d} / {m200['p90_delay']:+d} / {m200['pushed_gt_500']} / {m200['pushed_gt_1000']}) | "
            f"{m400['sum_delay']} ({m400['med_delay']:+d} / {m400['p90_delay']:+d} / {m400['unreach']}) | "
            f"{m400['utility_sum_delay']:.1f} |"
        )

    lines.append(row("Baseline", payload["baseline"]))
    for k_str, cp in sorted(payload["checkpoints"].items(), key=lambda kv: int(kv[0])):
        lines.append(row(f"K={k_str}", cp))
    if "simulated_pack" in payload:
        lines.append(row("Simulated Pack", payload["simulated_pack"]["baseline"]))

    lines.append("")
    lines.append("## Top Keystone Candidates")
    lines.append("")
    lines.append(
        "| # | LP ID | Label | Band | Tier | Home Pack | Ideal | Step (Base -> K) | Gain | Flags |"
    )
    lines.append("|---:|---|---|---|---|---|---:|---|---:|---|")
    for ks in payload["keystones"]:
        base_s = "UNREACH" if ks["current_step"] is None else f"+{ks['current_step']}"
        packs = ",".join(ks["home_packs"]) or "-"
        tier = ks["tier"] or "-"
        flags = []
        if ks["is_bridge_b"]:
            flags.append("BRIDGE-B")
        if ks["late_prereq_flag"]:
            flags.append(f"LATE_PREREQ({ks['late_prereq_reason']})")
        flag_s = "; ".join(flags) if flags else "-"
        lines.append(
            f"| {ks['rank']} | `{ks['lp_id']}` | {ks['label'] or '-'} | {ks['band']} | "
            f"{tier} | `{packs}` | #{ks['ideal_unseen_rank']} | "
            f"{base_s} -> +{ks['final_step']} | -{ks['marginal_gain']:.0f} | {flag_s} |"
        )
    return "\n".join(lines) + "\n"


def run_analysis(
    pack_path: pathlib.Path,
    db_path: pathlib.Path | None = None,
    staged_dir: pathlib.Path | None = None,
    vocab_obligations_path: pathlib.Path | None = None,
    simulate_pack_path: pathlib.Path | None = None,
    top_k: int = DEFAULT_TOP_K,
    objective: str = "top400",
    unreach_penalty: int = DEFAULT_UNREACH_PENALTY,
    pool_size: int | None = None,
    ordering: str = "core-engine",
    db_known_mode: str = "core-engine",
    starter_lps: list[str] | None = None,
    include_word_pool: bool = True,
) -> dict[str, Any]:
    """Run full baseline + greedy keystone analysis and optional `--simulate-pack` comparison."""
    t_start = time.perf_counter()
    pack = load_pack(pack_path)
    known0: set[str] = set(starter_lps or ())
    db_meta: dict[str, Any] | None = None
    if db_path is not None:
        db_known, db_meta = load_known_from_db(db_path, mode=db_known_mode)
        known0 |= db_known

    owners = load_pack_owners(staged_dir)
    tiers = load_vocab_tiers(vocab_obligations_path)
    word_info = build_lp_word_info(pack)

    sim = OrderKinkSimulator(pack, known0=known0, ordering=ordering)
    t_sim0 = time.perf_counter()
    base_order = sim.run()
    single_sim_ms = (time.perf_counter() - t_sim0) * 1000.0

    selection = greedy_select_keystones(
        sim,
        top_k=top_k,
        objective=objective,
        unreach_penalty=unreach_penalty,
        pool_size=pool_size,
    )
    keystones = enrich_keystones(
        sim,
        selection,
        owners=owners,
        tiers=tiers,
        word_info=word_info,
        include_word_pool=include_word_pool,
    )

    bridge_b_lps = [ks.lp_id for ks in keystones if ks.is_bridge_b]
    late_prereq_lps = [ks.lp_id for ks in keystones if ks.late_prereq_flag]

    out: dict[str, Any] = {
        "config": {
            "mode": "db_snapshot" if db_path is not None else "day1",
            "ordering": ordering,
            "objective": objective,
            "top_k": top_k,
            "unreach_penalty": unreach_penalty,
            "total_lps": len(sim.utils),
            "total_items": len(sim.items),
            "known_count": len(known0),
            "unseen_count": sim.M,
            "db_meta": db_meta,
        },
        "timing": {
            "single_sim_ms": round(single_sim_ms, 3),
            "total_elapsed_s": round(time.perf_counter() - t_start, 3),
        },
        "baseline": summarize_baseline(sim, base_order, unreach_penalty),
        "checkpoints": {str(k): v for k, v in selection["checkpoints"].items()},
        "bridge_b_count": len(bridge_b_lps),
        "bridge_b_lps": bridge_b_lps,
        "late_prereq_count": len(late_prereq_lps),
        "late_prereq_lps": late_prereq_lps,
        "keystones": [
            {
                "rank": ks.rank,
                "lp_id": ks.lp_id,
                "label": ks.label,
                "band": ks.band,
                "is_tail": ks.is_tail,
                "tier": ks.tier,
                "home_packs": ks.home_packs,
                "is_bridge_b": ks.is_bridge_b,
                "utility": ks.utility,
                "ideal_unseen_rank": ks.ideal_unseen_rank,
                "current_step": ks.current_step,
                "post_bypass_step": ks.post_bypass_step,
                "final_step": ks.final_step,
                "marginal_gain": ks.marginal_gain,
                "prereqs": ks.prereqs,
                "late_prereq_flag": ks.late_prereq_flag,
                "late_prereq_reason": ks.late_prereq_reason,
                "early_word_pool": ks.early_word_pool,
            }
            for ks in keystones
        ],
    }

    if simulate_pack_path is not None:
        sim_pack = load_pack(simulate_pack_path)
        sim2 = OrderKinkSimulator(sim_pack, known0=known0, ordering=ordering)
        sim2_order = sim2.run()
        out["simulated_pack"] = {
            "total_lps": len(sim2.utils),
            "total_items": len(sim2.items),
            "unseen_count": sim2.M,
            "baseline": summarize_baseline(sim2, sim2_order, unreach_penalty),
        }

    out["timing"]["total_elapsed_s"] = round(time.perf_counter() - t_start, 3)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast LP introduction-order kink simulator & greedy keystone ranker."
    )
    parser.add_argument(
        "--pack",
        type=pathlib.Path,
        default=DEFAULT_PACK_PATH,
        help="Path to pack.json (default: installed plugin pack.json).",
    )
    parser.add_argument(
        "--simulate-pack",
        type=pathlib.Path,
        default=None,
        help="Optional candidate pack.json to simulate & compare against --pack baseline.",
    )
    parser.add_argument(
        "--db",
        type=pathlib.Path,
        default=None,
        help="Optional learner.redb snapshot (automatically copied to /tmp/ read-only).",
    )
    parser.add_argument(
        "--db-known-mode",
        choices=("core-engine", "prototype"),
        default="core-engine",
        help="How to extract known LPs from --db (default: core-engine).",
    )
    parser.add_argument(
        "--ordering",
        choices=("core-engine", "pure-utility"),
        default="core-engine",
        help="Frontier selection ordering (default: core-engine).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of greedy keystone candidates to rank (default: 40).",
    )
    parser.add_argument(
        "--objective",
        choices=("top400", "top200", "utility"),
        default="top400",
        help="Greedy marginal-gain objective (default: top400).",
    )
    parser.add_argument(
        "--unreach-penalty",
        type=int,
        default=DEFAULT_UNREACH_PENALTY,
        help="Penalty step assigned to unreachable LPs (default: 2500).",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=None,
        help="Candidate pool size (0 = all unseen LPs).",
    )
    parser.add_argument(
        "--staged-dir",
        type=pathlib.Path,
        default=None,
        help="Path to data/staged/ directory (auto-detected if omitted).",
    )
    parser.add_argument(
        "--vocab-obligations",
        type=pathlib.Path,
        default=None,
        help="Path to data/obligations/vocab-v1.json (auto-detected if omitted).",
    )
    parser.add_argument(
        "--starter-lp",
        action="append",
        default=[],
        help="Optional explicit initial known LP (repeatable).",
    )
    parser.add_argument(
        "--no-word-pool",
        action="store_true",
        help="Omit per-keystone early_word_pool from JSON output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON to stdout instead of Markdown table.",
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=None,
        help="Optional path to write JSON report.",
    )
    parser.add_argument(
        "--out-md",
        type=pathlib.Path,
        default=None,
        help="Optional path to write Markdown report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = find_repo_root(args.pack.parent if args.pack else None)
    staged_dir = args.staged_dir or (repo_root / "data" / "staged" if repo_root else None)
    vocab_obl = args.vocab_obligations or (
        repo_root / "data" / "obligations" / "vocab-v1.json" if repo_root else None
    )

    payload = run_analysis(
        pack_path=args.pack,
        db_path=args.db,
        staged_dir=staged_dir,
        vocab_obligations_path=vocab_obl,
        simulate_pack_path=args.simulate_pack,
        top_k=args.top_k,
        objective=args.objective,
        unreach_penalty=args.unreach_penalty,
        pool_size=args.pool_size,
        ordering=args.ordering,
        db_known_mode=args.db_known_mode,
        starter_lps=args.starter_lp,
        include_word_pool=not args.no_word_pool,
    )

    md_text = format_markdown_report(payload)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text, encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    if args.json:
        sys.stdout.write(json_text)
    else:
        sys.stdout.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
