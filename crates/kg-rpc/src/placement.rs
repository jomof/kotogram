//! D17 adaptive fast-forward / placement curriculum & event-sourced state machine
//! (`docs/spec/placement-fast-forward.md`).
//!
//! Zero learner-facing UI prose: emits strictly symbolic codes and structured RPC payloads.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use kg_contracts::JlptBand;
use kg_core::{PromptCatalog, VocabCatalog};
use kg_schedule::{PlacementEvidenceKind, assign_staggered_placement_targets};
use serde::{Deserialize, Serialize};

pub const PLACEMENT_ACTION_STARTED: &str = "placement:started";
pub const PLACEMENT_ACTION_DEAL: &str = "placement:deal";
pub const PLACEMENT_ACTION_INPUT: &str = "placement:input";
pub const PLACEMENT_ACTION_TURN_RECORDED: &str = "placement:turn_recorded";
pub const PLACEMENT_ACTION_COMPLETED: &str = "placement:completed";
pub const PLACEMENT_ACTION_OFFER_DISMISSED: &str = "placement:offer_dismissed";
pub const PLACEMENT_ACTION_EXITED: &str = "placement:exited";

pub const PLACEMENT_TOTAL_MAX_TURNS: usize = 20;
pub const PLACEMENT_GRAMMAR_MAX_TURNS: usize = 12;
pub const PLACEMENT_VOCAB_MAX_TURNS: usize = 8;
pub const PLACEMENT_PRS_THRESHOLD: u32 = 6;
pub const PLACEMENT_PRS_MAX_TURN_SECS: f64 = 18.0;
pub const PLACEMENT_OFFER_MAX_ORGANIC_ACTIVE_LPS: usize = 30;
pub const PLACEMENT_RERUN_CONFIRM_THRESHOLD: usize = 50;
pub const PLACEMENT_DISMISS_COOLDOWN_SECS: i64 = 7 * 86_400;
pub const PLACEMENT_DISMISS_MIN_TURNS: u64 = 50;
pub const PLACEMENT_MAX_DISMISS_COUNT: u32 = 2;
pub const PLACEMENT_DAG_MAX_DEPTH: usize = 2;
pub const PLACEMENT_STRATUM_SAFETY_FACTOR: f64 = 0.85;
pub const PLACEMENT_ABSTAIN_MAX_REDRAWS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementDomain {
    Grammar,
    Vocab,
}

impl PlacementDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Grammar => "grammar",
            Self::Vocab => "vocab",
        }
    }

    pub const fn key(self) -> u8 {
        match self {
            Self::Grammar => 0,
            Self::Vocab => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PlacementPromptInput {
    pub prompt_id: String,
    pub target_lp: String,
    pub pack_order_idx: usize,
    pub domain: Option<String>,
    pub band: Option<JlptBand>,
    pub role: Option<String>,
    pub is_holdout: bool,
    pub support_lps: Vec<String>,
    pub prereq_lps: Vec<String>,
    pub prereq_any_of: Vec<Vec<String>>,
}

#[derive(Debug, Clone)]
pub(crate) struct PlacementPromptMeta {
    pub id: String,
    pub is_intro: bool,
    pub inpack_support_lps: Vec<String>,
    pub has_unstaged_support: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PlacementLpMeta {
    pub id: String,
    pub domain: PlacementDomain,
    pub band_rank: u8,
    pub pack_order_idx: usize,
    pub topo_idx: usize,
    pub prereq_wave: usize,
    pub prereq_component: usize,
    pub inpack_prereq_branches: Vec<Vec<String>>,
    pub prompts: Vec<PlacementPromptMeta>,
    pub has_standalone_vocab: bool,
    pub has_promptable_sentence: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PlacementCurriculum {
    pub lps: Vec<PlacementLpMeta>,
    pub id_to_idx: BTreeMap<String, usize>,
    pub grammar_order: Vec<usize>,
    pub vocab_order: Vec<usize>,
}

fn band_rank_of(band: JlptBand) -> u8 {
    match band {
        JlptBand::N5 => 0,
        JlptBand::N4 => 1,
        JlptBand::N3 => 2,
        JlptBand::N2 => 3,
        JlptBand::N1 => 4,
        JlptBand::Cross => 5,
        JlptBand::Unbanded => 255,
    }
}

fn infer_domain_from_lp_id(lp_id: &str) -> PlacementDomain {
    if lp_id.starts_with("lp:lex.")
        || lp_id.starts_with("lp:coll.")
        || lp_id.starts_with("lp:ortho.")
        || lp_id.starts_with("sym.lp.v.")
        || lp_id.starts_with("lp:sym.v.")
    {
        PlacementDomain::Vocab
    } else {
        PlacementDomain::Grammar
    }
}

fn parse_domain_str(raw: &str) -> Option<PlacementDomain> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower == "vocab" || lower == "vocabulary" {
        Some(PlacementDomain::Vocab)
    } else if lower == "grammar" {
        Some(PlacementDomain::Grammar)
    } else {
        None
    }
}

fn extract_inpack_dnf_branches(
    prereq_any_of: &[Vec<String>],
    prereq_lps: &[String],
    in_pack: &BTreeSet<String>,
    target_lp: &str,
) -> Vec<Vec<String>> {
    let mut raw_branches: Vec<Vec<String>> = Vec::new();
    for b in prereq_any_of {
        let cleaned: Vec<String> = b
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|d| !d.is_empty() && d != target_lp)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        raw_branches.push(cleaned);
    }
    if raw_branches.is_empty() && !prereq_lps.is_empty() {
        let cleaned: Vec<String> = prereq_lps
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|d| !d.is_empty() && d != target_lp)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !cleaned.is_empty() {
            raw_branches.push(cleaned);
        }
    }

    if raw_branches.is_empty() {
        return Vec::new();
    }

    let mut bundles = Vec::new();
    let mut seen = BTreeSet::new();
    let mut has_purely_external = false;
    for b in raw_branches {
        let filtered: Vec<String> = b.into_iter().filter(|d| in_pack.contains(d)).collect();
        if filtered.is_empty() {
            has_purely_external = true;
            continue;
        }
        if seen.insert(filtered.clone()) {
            bundles.push(filtered);
        }
    }
    if has_purely_external {
        return Vec::new();
    }
    bundles
}

impl PlacementCurriculum {
    pub(crate) fn build(
        catalog: &PromptCatalog,
        vocab_catalog: &VocabCatalog,
        pack_inputs: &[PlacementPromptInput],
    ) -> Self {
        let mut in_pack_ids = BTreeSet::new();
        for p in &catalog.prompts {
            in_pack_ids.insert(p.anchor_lp.as_str().to_owned());
        }
        for inp in pack_inputs {
            in_pack_ids.insert(inp.target_lp.clone());
        }
        for v in vocab_catalog.eligible_items() {
            in_pack_ids.insert(v.lp_id.as_str().to_owned());
        }

        if in_pack_ids.is_empty() {
            return Self::default();
        }

        struct TempLp {
            domain: PlacementDomain,
            explicit_band: Option<u8>,
            pack_order_idx: usize,
            inpack_prereq_branches: Vec<Vec<String>>,
            prompts: Vec<PlacementPromptMeta>,
            has_standalone_vocab: bool,
        }

        let mut vocab_by_lp: BTreeMap<String, (PlacementDomain, u8)> = BTreeMap::new();
        for v in vocab_catalog.eligible_items() {
            let domain = if v.lp_kind.is_vocab() {
                PlacementDomain::Vocab
            } else {
                PlacementDomain::Grammar
            };
            vocab_by_lp
                .entry(v.lp_id.as_str().to_owned())
                .or_insert((domain, band_rank_of(v.band)));
        }

        let mut temps: BTreeMap<String, TempLp> = BTreeMap::new();
        for (idx, p) in catalog.prompts.iter().enumerate() {
            let lp_id = p.anchor_lp.as_str().to_owned();
            let vocab_info = vocab_by_lp.get(&lp_id);
            let domain = vocab_info
                .map(|(d, _)| *d)
                .unwrap_or_else(|| infer_domain_from_lp_id(&lp_id));
            let explicit_band = (p.band != JlptBand::Unbanded)
                .then(|| band_rank_of(p.band))
                .or_else(|| vocab_info.and_then(|(_, b)| (*b != 255).then_some(*b)));
            let entry = temps.entry(lp_id.clone()).or_insert_with(|| TempLp {
                domain,
                explicit_band,
                pack_order_idx: idx,
                inpack_prereq_branches: Vec::new(),
                prompts: Vec::new(),
                has_standalone_vocab: vocab_info.is_some(),
            });
            if pack_inputs.is_empty() {
                entry.prompts.push(PlacementPromptMeta {
                    id: p.prompt_id.as_str().to_owned(),
                    is_intro: p.prompt_id.as_str().ends_with("/intro"),
                    inpack_support_lps: Vec::new(),
                    has_unstaged_support: false,
                });
            }
        }

        if !pack_inputs.is_empty() {
            for entry in temps.values_mut() {
                entry.prompts.clear();
            }
            for inp in pack_inputs {
                let vocab_info = vocab_by_lp.get(&inp.target_lp);
                let domain = inp
                    .domain
                    .as_deref()
                    .and_then(parse_domain_str)
                    .or_else(|| vocab_info.map(|(d, _)| *d))
                    .unwrap_or_else(|| infer_domain_from_lp_id(&inp.target_lp));
                let explicit_band = inp
                    .band
                    .filter(|b| *b != JlptBand::Unbanded)
                    .map(band_rank_of)
                    .or_else(|| vocab_info.and_then(|(_, b)| (*b != 255).then_some(*b)));
                let entry = temps
                    .entry(inp.target_lp.clone())
                    .or_insert_with(|| TempLp {
                        domain,
                        explicit_band,
                        pack_order_idx: inp.pack_order_idx,
                        inpack_prereq_branches: Vec::new(),
                        prompts: Vec::new(),
                        has_standalone_vocab: vocab_info.is_some(),
                    });
                entry.pack_order_idx = entry.pack_order_idx.min(inp.pack_order_idx);
                if entry.explicit_band.is_none() {
                    entry.explicit_band = explicit_band;
                }
                if entry.inpack_prereq_branches.is_empty()
                    && (!inp.prereq_any_of.is_empty() || !inp.prereq_lps.is_empty())
                {
                    entry.inpack_prereq_branches = extract_inpack_dnf_branches(
                        &inp.prereq_any_of,
                        &inp.prereq_lps,
                        &in_pack_ids,
                        &inp.target_lp,
                    );
                }
                if !inp.is_holdout {
                    let is_intro = inp
                        .role
                        .as_deref()
                        .map(|r| r == "intro")
                        .unwrap_or_else(|| inp.prompt_id.ends_with("/intro"));
                    let inpack_support_lps: Vec<String> = inp
                        .support_lps
                        .iter()
                        .filter(|s| s.as_str() != inp.target_lp && in_pack_ids.contains(*s))
                        .cloned()
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    let has_unstaged_support = inp
                        .support_lps
                        .iter()
                        .any(|s| s.as_str() != inp.target_lp && !in_pack_ids.contains(s));
                    entry.prompts.push(PlacementPromptMeta {
                        id: inp.prompt_id.clone(),
                        is_intro,
                        inpack_support_lps,
                        has_unstaged_support,
                    });
                }
            }
        }

        for (lp_id, (domain, band)) in &vocab_by_lp {
            temps.entry(lp_id.clone()).or_insert_with(|| TempLp {
                domain: *domain,
                explicit_band: (*band != 255).then_some(*band),
                pack_order_idx: usize::MAX / 2,
                inpack_prereq_branches: Vec::new(),
                prompts: Vec::new(),
                has_standalone_vocab: true,
            });
        }

        // Fill missing band ranks cleanly by scanning in pack order so compiled
        // packs without explicit per-item `band` inherit their band stratum cleanly.
        let mut by_pack_order: Vec<String> = temps.keys().cloned().collect();
        by_pack_order.sort_by_key(|id| (temps[id].pack_order_idx, id.clone()));
        let mut carry_band = 0u8;
        let mut resolved_band: BTreeMap<String, u8> = BTreeMap::new();
        for id in &by_pack_order {
            if let Some(b) = temps[id].explicit_band {
                carry_band = b;
            }
            resolved_band.insert(id.clone(), temps[id].explicit_band.unwrap_or(carry_band));
        }

        // Kahn topological sort over in-pack prereq branches.
        let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (id, t) in &temps {
            for branch in &t.inpack_prereq_branches {
                for dep in branch {
                    dependents.entry(dep.clone()).or_default().push(id.clone());
                }
            }
        }

        let sort_key = |id: &str| -> (u8, usize, String) {
            let t = &temps[id];
            (resolved_band[id], t.pack_order_idx, id.to_owned())
        };

        let is_ready = |id: &str, emitted: &BTreeSet<String>| -> bool {
            let branches = &temps[id].inpack_prereq_branches;
            branches.is_empty()
                || branches
                    .iter()
                    .any(|b| b.iter().all(|dep| emitted.contains(dep)))
        };

        let mut ready_heap: BinaryHeap<Reverse<(u8, usize, String)>> = BinaryHeap::new();
        let mut in_heap = BTreeSet::new();
        let mut emitted = BTreeSet::new();
        for id in temps.keys() {
            if temps[id].inpack_prereq_branches.is_empty() {
                ready_heap.push(Reverse(sort_key(id)));
                in_heap.insert(id.clone());
            }
        }

        let mut topo_order = Vec::with_capacity(temps.len());
        while topo_order.len() < temps.len() {
            while let Some(Reverse((_, _, id))) = ready_heap.pop() {
                if !emitted.insert(id.clone()) {
                    continue;
                }
                topo_order.push(id.clone());
                if let Some(deps) = dependents.get(&id) {
                    for child in deps {
                        if !emitted.contains(child)
                            && !in_heap.contains(child)
                            && is_ready(child, &emitted)
                        {
                            ready_heap.push(Reverse(sort_key(child)));
                            in_heap.insert(child.clone());
                        }
                    }
                }
            }
            if topo_order.len() < temps.len() {
                // Deterministic cycle/deadlock breaker on unemitted nodes.
                if let Some(next_id) = temps
                    .keys()
                    .filter(|id| !emitted.contains(*id))
                    .min_by_key(|id| sort_key(id))
                    .cloned()
                {
                    ready_heap.push(Reverse(sort_key(&next_id)));
                    in_heap.insert(next_id);
                } else {
                    break;
                }
            }
        }

        let mut lps: Vec<PlacementLpMeta> = Vec::with_capacity(topo_order.len());
        let mut id_to_idx = BTreeMap::new();
        for (topo_idx, id) in topo_order.into_iter().enumerate() {
            let t = temps.remove(&id).expect("id from temps");
            let band_rank = resolved_band[&id];
            let has_promptable_sentence = t.prompts.iter().any(|p| !p.has_unstaged_support);
            id_to_idx.insert(id.clone(), topo_idx);
            lps.push(PlacementLpMeta {
                id,
                domain: t.domain,
                band_rank,
                pack_order_idx: t.pack_order_idx,
                topo_idx,
                prereq_wave: 0,
                prereq_component: 0,
                inpack_prereq_branches: t.inpack_prereq_branches,
                prompts: t.prompts,
                has_standalone_vocab: t.has_standalone_vocab,
                has_promptable_sentence,
            });
        }

        // Compute DNF prereq wave depth.
        for idx in 0..lps.len() {
            if lps[idx].inpack_prereq_branches.is_empty() {
                lps[idx].prereq_wave = 0;
            } else {
                let min_branch_wave = lps[idx]
                    .inpack_prereq_branches
                    .iter()
                    .filter_map(|b| {
                        b.iter()
                            .filter_map(|d| id_to_idx.get(d).copied())
                            .filter(|&d_idx| d_idx < idx)
                            .map(|d_idx| lps[d_idx].prereq_wave)
                            .max()
                    })
                    .min()
                    .unwrap_or(0);
                lps[idx].prereq_wave = min_branch_wave.saturating_add(1);
            }
        }

        // Compute undirected connected components over in-pack prereq edges.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); lps.len()];
        for (u, lp) in lps.iter().enumerate() {
            for b in &lp.inpack_prereq_branches {
                for dep in b {
                    if let Some(&v) = id_to_idx.get(dep) {
                        adj[u].push(v);
                        adj[v].push(u);
                    }
                }
            }
        }
        let mut visited = vec![false; lps.len()];
        let mut comp_id = 0usize;
        for start in 0..lps.len() {
            if visited[start] {
                continue;
            }
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                lps[u].prereq_component = comp_id;
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            comp_id += 1;
        }

        let mut grammar_order: Vec<usize> = lps
            .iter()
            .enumerate()
            .filter(|(_, lp)| lp.domain == PlacementDomain::Grammar && !lp.prompts.is_empty())
            .map(|(idx, _)| idx)
            .collect();
        grammar_order.sort_by_key(|&idx| {
            let lp = &lps[idx];
            (lp.band_rank, lp.prereq_wave, lp.pack_order_idx, lp.topo_idx)
        });

        let mut vocab_order: Vec<usize> = lps
            .iter()
            .enumerate()
            .filter(|(_, lp)| {
                lp.domain == PlacementDomain::Vocab
                    && (!lp.prompts.is_empty() || lp.has_standalone_vocab)
            })
            .map(|(idx, _)| idx)
            .collect();
        vocab_order.sort_by_key(|&idx| {
            let lp = &lps[idx];
            (lp.band_rank, lp.prereq_wave, lp.pack_order_idx, lp.topo_idx)
        });

        Self {
            lps,
            id_to_idx,
            grammar_order,
            vocab_order,
        }
    }

    pub(crate) fn pick_blind_prompt(
        &self,
        lp_idx: usize,
        confirmed_grammar: &BTreeSet<String>,
        require_known_grammar_support: bool,
        excluded_prompts: &BTreeSet<String>,
    ) -> Option<&PlacementPromptMeta> {
        let lp = self.lps.get(lp_idx)?;
        let mut candidates: Vec<&PlacementPromptMeta> = lp
            .prompts
            .iter()
            .filter(|p| !p.is_intro && !p.has_unstaged_support && !excluded_prompts.contains(&p.id))
            .collect();
        if candidates.is_empty() {
            candidates = lp
                .prompts
                .iter()
                .filter(|p| !p.has_unstaged_support && !excluded_prompts.contains(&p.id))
                .collect();
        }
        if candidates.is_empty() {
            candidates = lp
                .prompts
                .iter()
                .filter(|p| !p.is_intro && !excluded_prompts.contains(&p.id))
                .collect();
        }
        if candidates.is_empty() {
            candidates = lp
                .prompts
                .iter()
                .filter(|p| !excluded_prompts.contains(&p.id))
                .collect();
        }
        if candidates.is_empty() {
            return None;
        }
        if require_known_grammar_support {
            return candidates
                .into_iter()
                .filter(|p| {
                    p.inpack_support_lps.iter().all(|sid| {
                        self.id_to_idx.get(sid).is_none_or(|&s_idx| {
                            self.lps[s_idx].domain != PlacementDomain::Grammar
                                || confirmed_grammar.contains(sid)
                        })
                    })
                })
                .min_by_key(|p| (p.inpack_support_lps.len(), &p.id));
        }

        candidates.into_iter().min_by_key(|p| {
            let later_sups = p
                .inpack_support_lps
                .iter()
                .filter(|sid| {
                    self.id_to_idx
                        .get(*sid)
                        .is_some_and(|&s_idx| self.lps[s_idx].topo_idx > lp.topo_idx)
                })
                .count();
            (later_sups, p.inpack_support_lps.len(), &p.id)
        })
    }

    pub(crate) fn prereq_satisfied_by(
        &self,
        lp_idx: usize,
        confirmed_grammar: &BTreeSet<String>,
    ) -> bool {
        let Some(lp) = self.lps.get(lp_idx) else {
            return false;
        };
        if lp.inpack_prereq_branches.is_empty() {
            return true;
        }
        lp.inpack_prereq_branches.iter().any(|b| {
            b.iter().all(|dep| {
                self.id_to_idx.get(dep).is_none_or(|&d_idx| {
                    self.lps[d_idx].domain != PlacementDomain::Grammar
                        || confirmed_grammar.contains(dep)
                })
            })
        })
    }

    pub(crate) fn collect_dag_credit(
        &self,
        root_lp_idx: usize,
        prompt_id_opt: Option<&str>,
    ) -> Vec<usize> {
        let Some(t_lp) = self.lps.get(root_lp_idx) else {
            return Vec::new();
        };
        let mut credited = BTreeSet::new();
        let mut q = VecDeque::new();

        if let Some(pid) = prompt_id_opt
            && let Some(p_meta) = t_lp.prompts.iter().find(|p| p.id == pid)
        {
            for sup_id in &p_meta.inpack_support_lps {
                if let Some(&s_idx) = self.id_to_idx.get(sup_id) {
                    let s_lp = &self.lps[s_idx];
                    if s_lp.band_rank <= t_lp.band_rank
                        && s_lp.topo_idx < t_lp.topo_idx
                        && credited.insert(s_idx)
                    {
                        q.push_back((s_idx, 1usize));
                    }
                }
            }
        }

        q.push_front((root_lp_idx, 0usize));
        while let Some((u, depth)) = q.pop_front() {
            if depth >= PLACEMENT_DAG_MAX_DEPTH {
                continue;
            }
            let u_lp = &self.lps[u];
            if let Some(branch) = u_lp.inpack_prereq_branches.iter().min_by_key(|b| {
                b.iter()
                    .filter_map(|d| self.id_to_idx.get(d).copied())
                    .max()
                    .unwrap_or(0)
            }) {
                for dep_id in branch {
                    if let Some(&dep_idx) = self.id_to_idx.get(dep_id)
                        && dep_idx != root_lp_idx
                        && credited.insert(dep_idx)
                    {
                        q.push_back((dep_idx, depth + 1));
                    }
                }
            }
        }

        credited.into_iter().collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PlacementTrack {
    Grammar,
    Vocab,
}

impl PlacementTrack {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Grammar => "grammar",
            Self::Vocab => "vocab",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PlacementPhase {
    Exponential,
    Bisect,
    SpotCheck,
    Done,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementTrackState {
    pub len: usize,
    pub budget: usize,
    pub epsilon: usize,
    pub turns: usize,
    pub passes: usize,
    pub misses: usize,
    pub lo: usize,
    pub hi: usize,
    pub delta: usize,
    pub cur_pos: usize,
    pub phase: PlacementPhase,
    pub consec_misses: usize,
    pub any_pass: bool,
    pub turn1_slip_pending: bool,
    pub turn1_orig_pos: usize,
    pub turn1_orig_delta: usize,
    pub probed_pos: BTreeSet<usize>,
    pub passed_components: BTreeSet<usize>,
    pub passed_records: Vec<(usize, Option<String>, bool)>,
    pub spot_idx: usize,
    pub bracket_redraws: usize,
    pub excluded_prompts: BTreeSet<String>,
    #[serde(default)]
    pub pending_redraw_pos: Option<usize>,
}

impl PlacementTrackState {
    fn new(len: usize, budget: usize) -> Self {
        if len == 0 || budget == 0 {
            return Self {
                len,
                budget,
                epsilon: 8,
                turns: 0,
                passes: 0,
                misses: 0,
                lo: 0,
                hi: 0,
                delta: 8,
                cur_pos: 0,
                phase: PlacementPhase::Done,
                consec_misses: 0,
                any_pass: false,
                turn1_slip_pending: false,
                turn1_orig_pos: 0,
                turn1_orig_delta: 8,
                probed_pos: BTreeSet::new(),
                passed_components: BTreeSet::new(),
                passed_records: Vec::new(),
                spot_idx: 0,
                bracket_redraws: 0,
                excluded_prompts: BTreeSet::new(),
                pending_redraw_pos: None,
            };
        }
        let epsilon = (len / 32).max(8);
        let delta = (len / 28).max(8);
        let cur_pos = delta.min(len - 1);
        Self {
            len,
            budget,
            epsilon,
            turns: 0,
            passes: 0,
            misses: 0,
            lo: 0,
            hi: len,
            delta,
            cur_pos,
            phase: PlacementPhase::Exponential,
            consec_misses: 0,
            any_pass: false,
            turn1_slip_pending: false,
            turn1_orig_pos: 0,
            turn1_orig_delta: delta,
            probed_pos: BTreeSet::new(),
            passed_components: BTreeSet::new(),
            passed_records: Vec::new(),
            spot_idx: 0,
            bracket_redraws: 0,
            excluded_prompts: BTreeSet::new(),
            pending_redraw_pos: None,
        }
    }

    fn settled_lo(&self) -> usize {
        if self.any_pass { self.lo } else { 0 }
    }

    fn finish(&mut self) {
        self.phase = PlacementPhase::Done;
    }

    fn maybe_enter_spot_check(&mut self) {
        if self.any_pass
            && self.len > 0
            && self.lo >= self.len / 5
            && self.turns < self.budget
            && self.spot_idx < 2
        {
            self.phase = PlacementPhase::SpotCheck;
            self.consec_misses = 0;
        } else {
            self.phase = PlacementPhase::Done;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ActivePlacementDeal {
    pub turn_id: String,
    pub track: PlacementTrack,
    pub pos: usize,
    pub lp_id: String,
    pub prompt_or_vocab_id: String,
    pub is_vocab_standalone: bool,
    pub is_spot_check: bool,
    pub dealt_at_ms: i64,
    #[serde(default)]
    pub had_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementStartedPayload {
    pub placement_id: String,
    pub seed_salt: u64,
    pub max_turns: usize,
    pub grammar_len: usize,
    pub vocab_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementDealPayload {
    pub turn_id: String,
    pub track: PlacementTrack,
    pub pos: usize,
    pub lp_id: String,
    pub prompt_or_vocab_id: String,
    pub is_vocab_standalone: bool,
    pub is_spot_check: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementInputPayload {
    pub turn_id: String,
    pub had_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementTurnRecordedPayload {
    pub turn_id: String,
    pub track: PlacementTrack,
    pub pos: usize,
    pub lp_id: String,
    pub prompt_or_vocab_id: String,
    pub is_vocab_standalone: bool,
    pub is_spot_check: bool,
    pub outcome: PlacementEvidenceKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementCreditEntry {
    pub lp_id: String,
    pub tier: PlacementEvidenceKind,
    pub target_s90_days: f32,
    pub difficulty: f32,
    pub sf_ratio: f32,
    pub track_p_eligible: bool,
    pub domain: PlacementDomain,
    pub band_rank: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementCompletedPayload {
    pub placement_id: String,
    pub reason: String,
    pub seed_salt: u64,
    pub turns_spent: usize,
    pub grammar_lo: usize,
    pub vocab_lo: usize,
    pub items: Vec<PlacementCreditEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementOfferDismissedPayload {
    pub dismissed_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PlacementExitedPayload {
    pub placement_id: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub(crate) struct PlacementRunState {
    pub placement_id: String,
    pub seed_salt: u64,
    pub turns_spent: usize,
    pub max_turns: usize,
    pub track: PlacementTrack,
    pub grammar: PlacementTrackState,
    pub vocab: PlacementTrackState,
    pub confirmed_grammar: BTreeSet<String>,
    pub active_deal: Option<ActivePlacementDeal>,
    pub closed_turns: BTreeMap<String, String>,
    pub next_turn_seq: u64,
}

impl PlacementRunState {
    pub(crate) fn new(
        placement_id: String,
        seed_salt: u64,
        grammar_len: usize,
        vocab_len: usize,
    ) -> Self {
        let g_budget = if grammar_len == 0 {
            0
        } else {
            PLACEMENT_GRAMMAR_MAX_TURNS.min(PLACEMENT_TOTAL_MAX_TURNS)
        };
        let v_budget = if grammar_len == 0 {
            PLACEMENT_VOCAB_MAX_TURNS.min(PLACEMENT_TOTAL_MAX_TURNS)
        } else {
            PLACEMENT_VOCAB_MAX_TURNS
        };
        let track = if grammar_len > 0 {
            PlacementTrack::Grammar
        } else {
            PlacementTrack::Vocab
        };
        Self {
            placement_id,
            seed_salt,
            turns_spent: 0,
            max_turns: PLACEMENT_TOTAL_MAX_TURNS,
            track,
            grammar: PlacementTrackState::new(grammar_len, g_budget),
            vocab: PlacementTrackState::new(vocab_len, v_budget),
            confirmed_grammar: BTreeSet::new(),
            active_deal: None,
            closed_turns: BTreeMap::new(),
            next_turn_seq: 0,
        }
    }

    pub(crate) fn is_finished(&self) -> bool {
        if self.turns_spent >= self.max_turns {
            return true;
        }
        self.grammar.phase == PlacementPhase::Done && self.vocab.phase == PlacementPhase::Done
    }

    pub(crate) fn completion_reason(&self) -> &'static str {
        if self.turns_spent >= self.max_turns {
            "turn_cap"
        } else if self.grammar.passes == 0 && self.vocab.passes == 0 {
            "true_beginner"
        } else {
            "converged"
        }
    }

    pub(crate) fn finalize_grammar_and_prepare_vocab(&mut self, curriculum: &PlacementCurriculum) {
        self.confirmed_grammar.clear();
        if self.grammar.passes >= 2 {
            let g_safe = ((self.grammar.settled_lo() as f64) * PLACEMENT_STRATUM_SAFETY_FACTOR)
                .floor() as usize;
            for &lp_idx in curriculum.grammar_order.iter().take(g_safe + 1) {
                self.confirmed_grammar
                    .insert(curriculum.lps[lp_idx].id.clone());
            }
        }
        for (lp_idx, prompt_opt, _) in &self.grammar.passed_records {
            self.confirmed_grammar
                .insert(curriculum.lps[*lp_idx].id.clone());
            for dep_idx in curriculum.collect_dag_credit(*lp_idx, prompt_opt.as_deref()) {
                if curriculum.lps[dep_idx].domain == PlacementDomain::Grammar {
                    self.confirmed_grammar
                        .insert(curriculum.lps[dep_idx].id.clone());
                }
            }
        }

        let remaining = self.max_turns.saturating_sub(self.turns_spent);
        if self.vocab.len == 0 || remaining == 0 {
            self.vocab.finish();
            return;
        }
        let v_budget = if curriculum.grammar_order.is_empty() {
            PLACEMENT_VOCAB_MAX_TURNS.min(remaining)
        } else if self.grammar.passes == 0 {
            1.min(remaining)
        } else if self.grammar.passes < 2 {
            // When grammar earned zero stratum credit (`grammar_stratum == 0`), keep
            // vocab bounded to its normal track budget without starving probes.
            PLACEMENT_VOCAB_MAX_TURNS.min(remaining)
        } else {
            remaining
        };
        self.vocab.budget = v_budget;
        if v_budget == 0 {
            self.vocab.finish();
        }
        self.track = PlacementTrack::Vocab;
    }

    pub(crate) fn next_probe_spec(
        &mut self,
        curriculum: &PlacementCurriculum,
        vocab_catalog: &VocabCatalog,
    ) -> Option<PlacementDealPayload> {
        loop {
            if self.turns_spent >= self.max_turns {
                self.grammar.finish();
                self.vocab.finish();
                return None;
            }
            match self.track {
                PlacementTrack::Grammar => {
                    if self.grammar.phase == PlacementPhase::Done {
                        self.finalize_grammar_and_prepare_vocab(curriculum);
                        continue;
                    }
                    if let Some(deal) = Self::pick_probe_for_track(
                        &mut self.grammar,
                        PlacementTrack::Grammar,
                        &curriculum.grammar_order,
                        curriculum,
                        vocab_catalog,
                        &self.confirmed_grammar,
                        self.next_turn_seq + 1,
                    ) {
                        return Some(deal);
                    }
                    self.grammar.finish();
                    self.finalize_grammar_and_prepare_vocab(curriculum);
                }
                PlacementTrack::Vocab => {
                    if self.vocab.phase == PlacementPhase::Done {
                        return None;
                    }
                    if let Some(deal) = Self::pick_probe_for_track(
                        &mut self.vocab,
                        PlacementTrack::Vocab,
                        &curriculum.vocab_order,
                        curriculum,
                        vocab_catalog,
                        &self.confirmed_grammar,
                        self.next_turn_seq + 1,
                    ) {
                        return Some(deal);
                    }
                    self.vocab.finish();
                    return None;
                }
            }
        }
    }

    fn pick_probe_for_track(
        st: &mut PlacementTrackState,
        track: PlacementTrack,
        order: &[usize],
        curriculum: &PlacementCurriculum,
        vocab_catalog: &VocabCatalog,
        confirmed_grammar: &BTreeSet<String>,
        next_seq: u64,
    ) -> Option<PlacementDealPayload> {
        let n = order.len();
        if n == 0 || st.turns >= st.budget || st.consec_misses >= 2 {
            if st.phase != PlacementPhase::SpotCheck {
                st.maybe_enter_spot_check();
            } else {
                st.finish();
            }
        }

        loop {
            if st.phase == PlacementPhase::Done || st.turns >= st.budget {
                st.finish();
                return None;
            }

            let is_spot_check = st.phase == PlacementPhase::SpotCheck;
            if is_spot_check && (!st.any_pass || st.lo < n / 5 || st.spot_idx >= 2) {
                st.finish();
                return None;
            }
            let cand_pos = if let Some(redraw_pos) = st
                .pending_redraw_pos
                .take()
                .filter(|&p| p < n && !st.probed_pos.contains(&p))
            {
                redraw_pos
            } else {
                match st.phase {
                    PlacementPhase::Exponential => {
                        if st.consec_misses >= 2 {
                            st.maybe_enter_spot_check();
                            continue;
                        }
                        let mut p = st.cur_pos.min(n - 1);
                        while st.probed_pos.contains(&p) && p + 1 < st.hi {
                            p += 1;
                        }
                        if st.probed_pos.contains(&p) {
                            st.phase = PlacementPhase::Bisect;
                            continue;
                        }
                        p
                    }
                    PlacementPhase::Bisect => {
                        if st.consec_misses >= 2 || st.hi.saturating_sub(st.lo) <= st.epsilon {
                            st.maybe_enter_spot_check();
                            continue;
                        }
                        let mut p = st.lo + (st.hi - st.lo) / 2;
                        while st.probed_pos.contains(&p) && p + 1 < st.hi {
                            p += 1;
                        }
                        if st.probed_pos.contains(&p) {
                            st.maybe_enter_spot_check();
                            continue;
                        }
                        p
                    }
                    PlacementPhase::SpotCheck => {
                        let frac = if st.spot_idx == 0 { 0.55_f64 } else { 0.80_f64 };
                        let target_pos = ((st.lo as f64) * frac).round() as usize;
                        let mut best_pos = None;
                        for offset in 0..=16usize {
                            for cand in [
                                target_pos.saturating_add(offset),
                                target_pos.saturating_sub(offset),
                            ] {
                                if cand < st.lo && !st.probed_pos.contains(&cand) {
                                    let c_lp = &curriculum.lps[order[cand]];
                                    if !st.passed_components.contains(&c_lp.prereq_component) {
                                        best_pos = Some(cand);
                                        break;
                                    } else if best_pos.is_none() {
                                        best_pos = Some(cand);
                                    }
                                }
                            }
                            if let Some(bp) = best_pos
                                && !st
                                    .passed_components
                                    .contains(&curriculum.lps[order[bp]].prereq_component)
                            {
                                break;
                            }
                        }
                        let Some(s_pos) = best_pos else {
                            st.spot_idx += 1;
                            continue;
                        };
                        s_pos
                    }
                    PlacementPhase::Done => return None,
                }
            };

            st.probed_pos.insert(cand_pos);
            let lp_idx = order[cand_pos];
            let lp = &curriculum.lps[lp_idx];
            let selected = match track {
                PlacementTrack::Grammar => curriculum
                    .pick_blind_prompt(lp_idx, confirmed_grammar, false, &st.excluded_prompts)
                    .map(|p| (p.id.clone(), false)),
                PlacementTrack::Vocab => {
                    if let Some(p) = curriculum.pick_blind_prompt(
                        lp_idx,
                        confirmed_grammar,
                        true,
                        &st.excluded_prompts,
                    ) {
                        Some((p.id.clone(), false))
                    } else if lp.has_standalone_vocab
                        && let Some(vspec) = vocab_catalog
                            .eligible_items()
                            .into_iter()
                            .find(|v| v.lp_id.as_str() == lp.id)
                    {
                        Some((vspec.vocab_item_id.as_str().to_owned(), true))
                    } else {
                        curriculum
                            .pick_blind_prompt(
                                lp_idx,
                                confirmed_grammar,
                                false,
                                &st.excluded_prompts,
                            )
                            .map(|p| (p.id.clone(), false))
                    }
                }
            };

            if let Some((prompt_or_vocab_id, is_vocab_standalone)) = selected {
                return Some(PlacementDealPayload {
                    turn_id: format!("pl_{next_seq}"),
                    track,
                    pos: cand_pos,
                    lp_id: lp.id.clone(),
                    prompt_or_vocab_id,
                    is_vocab_standalone,
                    is_spot_check,
                });
            }

            if is_spot_check {
                st.spot_idx += 1;
            }
        }
    }

    pub(crate) fn apply_deal(&mut self, deal: &PlacementDealPayload, timestamp_ms: i64) {
        self.next_turn_seq = self.next_turn_seq.saturating_add(1);
        self.track = deal.track;
        let st = match deal.track {
            PlacementTrack::Grammar => &mut self.grammar,
            PlacementTrack::Vocab => &mut self.vocab,
        };
        st.probed_pos.insert(deal.pos);
        self.active_deal = Some(ActivePlacementDeal {
            turn_id: deal.turn_id.clone(),
            track: deal.track,
            pos: deal.pos,
            lp_id: deal.lp_id.clone(),
            prompt_or_vocab_id: deal.prompt_or_vocab_id.clone(),
            is_vocab_standalone: deal.is_vocab_standalone,
            is_spot_check: deal.is_spot_check,
            dealt_at_ms: timestamp_ms,
            had_error: false,
        });
    }

    pub(crate) fn apply_turn_outcome(
        &mut self,
        curriculum: &PlacementCurriculum,
        rec: &PlacementTurnRecordedPayload,
    ) {
        self.active_deal = None;
        self.closed_turns
            .insert(rec.turn_id.clone(), rec.prompt_or_vocab_id.clone());

        let (order, st) = match rec.track {
            PlacementTrack::Grammar => (&curriculum.grammar_order, &mut self.grammar),
            PlacementTrack::Vocab => (&curriculum.vocab_order, &mut self.vocab),
        };
        let n = order.len();
        let Some(&lp_idx) = order.get(rec.pos) else {
            return;
        };

        if rec.outcome == PlacementEvidenceKind::PlacementAbstain {
            st.excluded_prompts.insert(rec.prompt_or_vocab_id.clone());
            st.bracket_redraws = st.bracket_redraws.saturating_add(1);
            if st.bracket_redraws <= PLACEMENT_ABSTAIN_MAX_REDRAWS {
                let lp = &curriculum.lps[lp_idx];
                let has_alternate = lp
                    .prompts
                    .iter()
                    .any(|p| !st.excluded_prompts.contains(&p.id));
                if has_alternate {
                    st.probed_pos.remove(&rec.pos);
                    st.cur_pos = rec.pos;
                    st.pending_redraw_pos = Some(rec.pos);
                    return;
                }
            }
            st.bracket_redraws = 0;
            st.excluded_prompts.clear();
            if rec.pos > 0 {
                let prev = rec.pos - 1;
                st.probed_pos.remove(&prev);
                st.cur_pos = prev;
                st.pending_redraw_pos = Some(prev);
            } else {
                st.pending_redraw_pos = None;
                st.finish();
            }
            return;
        }

        self.turns_spent = self.turns_spent.saturating_add(1);
        st.turns = st.turns.saturating_add(1);
        st.bracket_redraws = 0;
        st.excluded_prompts.clear();
        st.pending_redraw_pos = None;

        if rec.outcome.grants_memory() {
            st.consec_misses = 0;
            st.passes = st.passes.saturating_add(1);
            st.any_pass = true;
            st.passed_components
                .insert(curriculum.lps[lp_idx].prereq_component);
            let prompt_opt = (!rec.is_vocab_standalone).then(|| rec.prompt_or_vocab_id.clone());
            st.passed_records
                .push((lp_idx, prompt_opt, rec.is_vocab_standalone));

            if rec.is_spot_check {
                st.spot_idx += 1;
                if st.spot_idx >= 2 || st.turns >= st.budget {
                    st.finish();
                }
            } else if st.turn1_slip_pending {
                st.turn1_slip_pending = false;
                st.lo = rec.pos;
                st.cur_pos = st
                    .turn1_orig_pos
                    .saturating_add(st.turn1_orig_delta)
                    .min(n.saturating_sub(1));
            } else if st.phase == PlacementPhase::Exponential {
                st.lo = rec.pos;
                st.delta = st.delta.saturating_mul(2);
                if rec.pos + 1 >= n {
                    st.maybe_enter_spot_check();
                } else {
                    st.cur_pos = rec.pos.saturating_add(st.delta).min(n - 1);
                }
            } else {
                st.lo = rec.pos;
                if st.hi.saturating_sub(st.lo) <= st.epsilon || st.turns >= st.budget {
                    st.maybe_enter_spot_check();
                }
            }
        } else {
            st.misses = st.misses.saturating_add(1);
            st.consec_misses = st.consec_misses.saturating_add(1);
            if rec.is_spot_check {
                st.lo = st.lo.min(rec.pos.saturating_sub(st.epsilon / 2));
                st.finish();
            } else if st.turn1_slip_pending {
                st.turn1_slip_pending = false;
                st.lo = 0;
                st.any_pass = false;
                st.finish();
            } else if st.phase == PlacementPhase::Exponential
                && st.turns == 1
                && st.turns < st.budget
            {
                let root_probe = (n / 100).max(2).min(rec.pos.saturating_sub(1));
                if root_probe < rec.pos && !st.probed_pos.contains(&root_probe) {
                    st.turn1_slip_pending = true;
                    st.turn1_orig_pos = rec.pos;
                    st.turn1_orig_delta = st.delta;
                    st.cur_pos = root_probe;
                } else {
                    st.hi = rec.pos;
                    st.phase = PlacementPhase::Bisect;
                    if st.hi.saturating_sub(st.lo) <= st.epsilon {
                        st.maybe_enter_spot_check();
                    }
                }
            } else {
                st.hi = rec.pos;
                st.phase = PlacementPhase::Bisect;
                if st.consec_misses >= 2
                    || st.hi.saturating_sub(st.lo) <= st.epsilon
                    || st.turns >= st.budget
                {
                    st.maybe_enter_spot_check();
                }
            }
        }

        if rec.track == PlacementTrack::Grammar
            && (st.phase == PlacementPhase::Done || self.turns_spent >= self.max_turns)
        {
            self.finalize_grammar_and_prepare_vocab(curriculum);
        }
        if self.turns_spent >= self.max_turns {
            self.grammar.finish();
            self.vocab.finish();
        }
    }

    pub(crate) fn build_completed_payload(
        &mut self,
        curriculum: &PlacementCurriculum,
        reason: &str,
    ) -> PlacementCompletedPayload {
        if self.confirmed_grammar.is_empty() && self.grammar.passes > 0 {
            self.finalize_grammar_and_prepare_vocab(curriculum);
        }

        let mut direct_and_vocab: Vec<(String, PlacementEvidenceKind)> = Vec::new();
        let mut seen = BTreeSet::new();
        let mut dag_lps: Vec<String> = Vec::new();
        let mut stratum_lps: Vec<String> = Vec::new();
        let mut track_p_map: BTreeMap<String, bool> = BTreeMap::new();

        for (lp_idx, prompt_opt, is_vocab_standalone) in self
            .grammar
            .passed_records
            .iter()
            .chain(self.vocab.passed_records.iter())
        {
            let lp_id = curriculum.lps[*lp_idx].id.clone();
            if seen.insert(lp_id.clone()) {
                let tier = if *is_vocab_standalone {
                    PlacementEvidenceKind::PlacementVocabPass
                } else {
                    PlacementEvidenceKind::PlacementDirectPass
                };
                let track_p_ok = curriculum.lps[*lp_idx].has_promptable_sentence
                    && (!*is_vocab_standalone
                        || curriculum.prereq_satisfied_by(*lp_idx, &self.confirmed_grammar));
                track_p_map.insert(lp_id.clone(), track_p_ok);
                direct_and_vocab.push((lp_id, tier));
            }
            if !*is_vocab_standalone {
                for dep_idx in curriculum.collect_dag_credit(*lp_idx, prompt_opt.as_deref()) {
                    let dep_id = curriculum.lps[dep_idx].id.clone();
                    if seen.insert(dep_id.clone()) {
                        track_p_map.insert(
                            dep_id.clone(),
                            curriculum.lps[dep_idx].has_promptable_sentence,
                        );
                        dag_lps.push(dep_id);
                    }
                }
            }
        }

        if self.grammar.passes >= 2 {
            let g_safe = ((self.grammar.settled_lo() as f64) * PLACEMENT_STRATUM_SAFETY_FACTOR)
                .floor() as usize;
            for &lp_idx in curriculum.grammar_order.iter().take(g_safe + 1) {
                let lp_id = curriculum.lps[lp_idx].id.clone();
                if seen.insert(lp_id.clone()) {
                    track_p_map.insert(
                        lp_id.clone(),
                        curriculum.lps[lp_idx].has_promptable_sentence,
                    );
                    stratum_lps.push(lp_id);
                }
            }
        }
        if (curriculum.grammar_order.is_empty() || self.grammar.passes >= 2)
            && self.vocab.passes >= 2
        {
            let v_safe = ((self.vocab.settled_lo() as f64) * PLACEMENT_STRATUM_SAFETY_FACTOR)
                .floor() as usize;
            for &lp_idx in curriculum.vocab_order.iter().take(v_safe + 1) {
                let lp_id = curriculum.lps[lp_idx].id.clone();
                if seen.contains(&lp_id) {
                    continue;
                }
                let prereq_ok = curriculum.prereq_satisfied_by(lp_idx, &self.confirmed_grammar);
                let track_p_ok = curriculum.lps[lp_idx].has_promptable_sentence && prereq_ok;
                if (prereq_ok || curriculum.lps[lp_idx].has_standalone_vocab)
                    && seen.insert(lp_id.clone())
                {
                    track_p_map.insert(lp_id.clone(), track_p_ok);
                    stratum_lps.push(lp_id);
                }
            }
        }

        let staggered = assign_staggered_placement_targets(
            self.seed_salt,
            &direct_and_vocab,
            &dag_lps,
            &stratum_lps,
        );
        let items = staggered
            .into_iter()
            .filter_map(|st| {
                let idx = curriculum.id_to_idx.get(&st.lp_id).copied()?;
                let meta = &curriculum.lps[idx];
                Some(PlacementCreditEntry {
                    lp_id: st.lp_id.clone(),
                    tier: st.tier,
                    target_s90_days: st.target_s90_days,
                    difficulty: st.difficulty,
                    sf_ratio: st.sf_ratio,
                    track_p_eligible: track_p_map.get(&st.lp_id).copied().unwrap_or(true),
                    domain: meta.domain,
                    band_rank: meta.band_rank,
                })
            })
            .collect();

        PlacementCompletedPayload {
            placement_id: self.placement_id.clone(),
            reason: reason.to_owned(),
            seed_salt: self.seed_salt,
            turns_spent: self.turns_spent,
            grammar_lo: self.grammar.settled_lo(),
            vocab_lo: self.vocab.settled_lo(),
            items,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PlacedItemMeta {
    pub tier: PlacementEvidenceKind,
    pub domain: PlacementDomain,
    pub band_rank: u8,
    pub track_p_seeded: bool,
    pub verified: bool,
    pub demoted: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PlacementProfileState {
    pub prs_streak: u32,
    pub turns_since_dismiss: u64,
    pub dismiss_count: u32,
    pub cooldown_until_sec: i64,
    pub placement_completed: bool,
    pub completed_runs: u32,
    pub last_turns_spent: usize,
    pub last_grammar_lo: usize,
    pub last_vocab_lo: usize,
    pub placed_items: BTreeMap<String, PlacedItemMeta>,
    pub rechecked_neighbors_count: u64,
    pub active_run_by_session: BTreeMap<String, PlacementRunState>,
    pub last_organic_turn_start_ms_by_session: BTreeMap<String, i64>,
    pub organic_turn_had_error_by_session: BTreeMap<String, bool>,
    pub organic_turn_hints_by_session: BTreeMap<String, u32>,
}

impl PlacementProfileState {
    pub(crate) fn is_offer_eligible(
        &self,
        session_id: &str,
        organic_active_lps_count: usize,
        now_sec: i64,
    ) -> bool {
        if self.active_run_by_session.contains_key(session_id) {
            return false;
        }
        self.prs_streak >= PLACEMENT_PRS_THRESHOLD
            && !self.placement_completed
            && self.placed_items.is_empty()
            && organic_active_lps_count <= PLACEMENT_OFFER_MAX_ORGANIC_ACTIVE_LPS
            && self.dismiss_count < PLACEMENT_MAX_DISMISS_COUNT
            && now_sec >= self.cooldown_until_sec
            && (self.dismiss_count == 0 || self.turns_since_dismiss >= PLACEMENT_DISMISS_MIN_TURNS)
    }

    pub(crate) fn note_organic_turn_completed(
        &mut self,
        session_id: &str,
        one_shot_complete: bool,
        hints_used: u32,
        had_error: bool,
        completed_at_ms: i64,
    ) {
        if self.dismiss_count > 0 {
            self.turns_since_dismiss = self.turns_since_dismiss.saturating_add(1);
        }
        let start_ms = self
            .last_organic_turn_start_ms_by_session
            .remove(session_id)
            .unwrap_or(completed_at_ms);
        let prior_err = self
            .organic_turn_had_error_by_session
            .remove(session_id)
            .unwrap_or(false);
        let prior_hints = self
            .organic_turn_hints_by_session
            .remove(session_id)
            .unwrap_or(0);
        let active_secs = (completed_at_ms.saturating_sub(start_ms).max(0) as f64) / 1_000.0;
        let clean = one_shot_complete
            && hints_used == 0
            && prior_hints == 0
            && !had_error
            && !prior_err
            && active_secs <= PLACEMENT_PRS_MAX_TURN_SECS;
        if clean {
            self.prs_streak = self.prs_streak.saturating_add(1);
        } else {
            self.prs_streak = 0;
        }
    }

    pub(crate) fn note_organic_turn_interrupted(&mut self, session_id: &str, count_turn: bool) {
        self.prs_streak = 0;
        self.last_organic_turn_start_ms_by_session
            .remove(session_id);
        self.organic_turn_had_error_by_session.remove(session_id);
        self.organic_turn_hints_by_session.remove(session_id);
        if count_turn && self.dismiss_count > 0 {
            self.turns_since_dismiss = self.turns_since_dismiss.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use kg_contracts::{FixtureKind, LpId, PromptId};
    use kg_core::{PromptSpec, SlotSpec, SlotVariant};

    use super::*;

    fn build_abstain_test_curriculum(
        count: usize,
        prompts_per_lp: usize,
    ) -> (PlacementCurriculum, VocabCatalog) {
        let mut prompts = Vec::with_capacity(count * prompts_per_lp);
        let mut pack_inputs = Vec::with_capacity(count * prompts_per_lp);
        for i in 0..count {
            let lp_str = format!("lp:gram.g_{i:02}");
            let lp_id = LpId::new(&lp_str).unwrap();
            for v in 0..prompts_per_lp {
                let pid_str = format!("st:g_{i:02}/probe_{v}");
                let pid = PromptId::new(&pid_str).unwrap();
                prompts.push(PromptSpec {
                    prompt_id: pid,
                    fixture_kind: FixtureKind::SymbolicFixture,
                    rubric_points_eligible: false,
                    band: JlptBand::N5,
                    anchor_lp: lp_id.clone(),
                    prompt_token: format!("P_{i}_{v}"),
                    required_register: None,
                    slots: vec![SlotSpec {
                        slot_id: format!("S_{i}_{v}"),
                        label: "slot".to_owned(),
                        hint_cues: Vec::new(),
                        variants: vec![SlotVariant {
                            accepted_token: format!("あ_{i}"),
                            display_token: format!("あ_{i}"),
                            register: None,
                            probed_lps: vec![lp_id.clone()],
                        }],
                    }],
                });
                pack_inputs.push(PlacementPromptInput {
                    prompt_id: pid_str,
                    target_lp: lp_str.clone(),
                    domain: Some("grammar".to_owned()),
                    band: Some(JlptBand::N5),
                    role: Some("probe".to_owned()),
                    is_holdout: false,
                    pack_order_idx: i * prompts_per_lp + v,
                    prereq_any_of: Vec::new(),
                    prereq_lps: Vec::new(),
                    support_lps: Vec::new(),
                });
            }
        }
        let catalog = PromptCatalog { prompts };
        let vocab = VocabCatalog::default();
        let curriculum = PlacementCurriculum::build(&catalog, &vocab, &pack_inputs);
        (curriculum, vocab)
    }

    fn record_turn(
        run: &mut PlacementRunState,
        curriculum: &PlacementCurriculum,
        deal: &PlacementDealPayload,
        outcome: PlacementEvidenceKind,
    ) {
        run.apply_deal(deal, 1_000);
        run.apply_turn_outcome(
            curriculum,
            &PlacementTurnRecordedPayload {
                turn_id: deal.turn_id.clone(),
                track: deal.track,
                pos: deal.pos,
                lp_id: deal.lp_id.clone(),
                prompt_or_vocab_id: deal.prompt_or_vocab_id.clone(),
                is_vocab_standalone: deal.is_vocab_standalone,
                is_spot_check: deal.is_spot_check,
                outcome,
            },
        );
    }

    #[test]
    fn placement_abstain_prev_fallback_honored_uniformly_in_bisect_and_spot_check() {
        let (curriculum, vocab) = build_abstain_test_curriculum(40, 1);
        let mut run = PlacementRunState::new("plc_nb1".to_owned(), 7, 40, 0);

        // Drive Exponential -> Bisect: pass pos 8, pass pos 24, miss pos 39 -> Bisect [24, 39).
        let d1 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d1.pos, 8);
        record_turn(
            &mut run,
            &curriculum,
            &d1,
            PlacementEvidenceKind::PlacementDirectPass,
        );
        let d2 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d2.pos, 24);
        record_turn(
            &mut run,
            &curriculum,
            &d2,
            PlacementEvidenceKind::PlacementDirectPass,
        );
        let d3 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d3.pos, 39);
        record_turn(
            &mut run,
            &curriculum,
            &d3,
            PlacementEvidenceKind::PlacementDirectMiss,
        );
        assert_eq!(run.grammar.phase, PlacementPhase::Bisect);

        // In Bisect, mid = 31. Abstaining with no alternate must fall back to prev = 30, then 29.
        let d4 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d4.pos, 31);
        record_turn(
            &mut run,
            &curriculum,
            &d4,
            PlacementEvidenceKind::PlacementAbstain,
        );
        assert_eq!(run.grammar.pending_redraw_pos, Some(30));

        let d5 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d5.pos, 30);
        assert_eq!(run.grammar.pending_redraw_pos, None);
        record_turn(
            &mut run,
            &curriculum,
            &d5,
            PlacementEvidenceKind::PlacementAbstain,
        );
        assert_eq!(run.grammar.pending_redraw_pos, Some(29));

        let d6 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d6.pos, 29);
        record_turn(
            &mut run,
            &curriculum,
            &d6,
            PlacementEvidenceKind::PlacementDirectPass,
        );

        // Pass mid = 34 to shrink [34, 39) <= epsilon(8) and enter SpotCheck.
        let d7 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert_eq!(d7.pos, 34);
        record_turn(
            &mut run,
            &curriculum,
            &d7,
            PlacementEvidenceKind::PlacementDirectPass,
        );
        assert_eq!(run.grammar.phase, PlacementPhase::SpotCheck);

        // In SpotCheck, target_pos = round(34 * 0.55) = 19. Abstain -> must probe prev = 18!
        let sc1 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert!(sc1.is_spot_check);
        assert_eq!(sc1.pos, 19);
        record_turn(
            &mut run,
            &curriculum,
            &sc1,
            PlacementEvidenceKind::PlacementAbstain,
        );
        assert_eq!(run.grammar.pending_redraw_pos, Some(18));

        let sc_prev = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert!(sc_prev.is_spot_check);
        assert_eq!(sc_prev.pos, 18);
        assert_eq!(run.grammar.pending_redraw_pos, None);
        record_turn(
            &mut run,
            &curriculum,
            &sc_prev,
            PlacementEvidenceKind::PlacementDirectPass,
        );
        assert_eq!(run.grammar.spot_idx, 1);

        // Also verify redraw budget overflow (> PLACEMENT_ABSTAIN_MAX_REDRAWS) in SpotCheck falls back to prev.
        let (multi_curr, multi_vocab) = build_abstain_test_curriculum(40, 4);
        let mut run2 = PlacementRunState::new("plc_nb1_redraw".to_owned(), 11, 40, 0);
        run2.grammar.lo = 34;
        run2.grammar.hi = 39;
        run2.grammar.any_pass = true;
        run2.grammar.passes = 2;
        run2.grammar.phase = PlacementPhase::SpotCheck;

        let first = run2.next_probe_spec(&multi_curr, &multi_vocab).unwrap();
        assert_eq!(first.pos, 19);
        let mut cur = first;
        for _ in 0..=PLACEMENT_ABSTAIN_MAX_REDRAWS {
            record_turn(
                &mut run2,
                &multi_curr,
                &cur,
                PlacementEvidenceKind::PlacementAbstain,
            );
            cur = run2.next_probe_spec(&multi_curr, &multi_vocab).unwrap();
        }
        assert_eq!(cur.pos, 18);
        assert!(cur.is_spot_check);

        // Verify serde(default) accepts serialized PlacementTrackState missing `pending_redraw_pos`.
        let mut val = serde_json::to_value(&run2.grammar).unwrap();
        val.as_object_mut().unwrap().remove("pending_redraw_pos");
        let decoded: PlacementTrackState = serde_json::from_value(val).unwrap();
        assert_eq!(decoded.pending_redraw_pos, None);
    }

    #[test]
    fn spot_check_resets_consec_misses_on_entry_and_terminates_on_spot_check_miss() {
        let (curriculum, vocab) = build_abstain_test_curriculum(100, 1);
        let mut run = PlacementRunState::new("plc_spot_reset".to_owned(), 3, 100, 0);

        // Pass pos=8, pos=24, pos=56 (lo=56 >= 100/5=20), then miss pos=99 and pos=77 (consec_misses=2).
        for (expected_pos, outcome) in [
            (8, PlacementEvidenceKind::PlacementDirectPass),
            (24, PlacementEvidenceKind::PlacementDirectPass),
            (56, PlacementEvidenceKind::PlacementDirectPass),
            (99, PlacementEvidenceKind::PlacementDirectMiss),
            (77, PlacementEvidenceKind::PlacementDirectMiss),
        ] {
            let deal = run.next_probe_spec(&curriculum, &vocab).unwrap();
            assert_eq!(deal.pos, expected_pos);
            record_turn(&mut run, &curriculum, &deal, outcome);
        }

        // Entering SpotCheck after 2 consecutive misses must reset `consec_misses` to 0
        // and deal actual SpotCheck probes instead of exiting with 0 probes.
        assert_eq!(run.grammar.phase, PlacementPhase::SpotCheck);
        assert_eq!(run.grammar.consec_misses, 0);

        let sc1 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert!(sc1.is_spot_check, "first spot check probe must be dealt");
        record_turn(
            &mut run,
            &curriculum,
            &sc1,
            PlacementEvidenceKind::PlacementDirectPass,
        );
        assert_eq!(run.grammar.spot_idx, 1);

        let sc2 = run.next_probe_spec(&curriculum, &vocab).unwrap();
        assert!(sc2.is_spot_check, "second spot check probe must be dealt");
        // Missing a SpotCheck probe clamps `lo` and terminates the track cleanly.
        record_turn(
            &mut run,
            &curriculum,
            &sc2,
            PlacementEvidenceKind::PlacementDirectMiss,
        );
        assert_eq!(run.grammar.phase, PlacementPhase::Done);
        assert!(run.grammar.settled_lo() <= sc2.pos);
    }

    #[test]
    fn grammar_stratum_zero_bounds_vocab_without_starving_probes_or_inflating_standalone_stratum() {
        use kg_contracts::{LpKind, VocabItemId, VocabQuizKind};
        use kg_core::VocabItemSpec;

        let mut prompts = Vec::new();
        let mut pack_inputs = Vec::new();
        let mut vocab_specs = Vec::new();

        for i in 0..80 {
            let lp_str = format!("lp:gram.g_{i:02}");
            let lp_id = LpId::new(&lp_str).unwrap();
            let pid_str = format!("st:g_{i:02}/probe");
            let pid = PromptId::new(&pid_str).unwrap();
            prompts.push(PromptSpec {
                prompt_id: pid,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                anchor_lp: lp_id.clone(),
                prompt_token: format!("PG_{i:02}"),
                required_register: None,
                slots: vec![SlotSpec {
                    slot_id: format!("SG_{i:02}"),
                    label: "slot".to_owned(),
                    hint_cues: Vec::new(),
                    variants: vec![SlotVariant {
                        accepted_token: format!("あ_{i}"),
                        display_token: format!("あ_{i}"),
                        register: None,
                        probed_lps: vec![lp_id.clone()],
                    }],
                }],
            });
            pack_inputs.push(PlacementPromptInput {
                prompt_id: pid_str,
                target_lp: lp_str,
                domain: Some("grammar".to_owned()),
                band: Some(JlptBand::N5),
                role: Some("probe".to_owned()),
                is_holdout: false,
                pack_order_idx: i,
                prereq_any_of: Vec::new(),
                prereq_lps: Vec::new(),
                support_lps: Vec::new(),
            });
        }

        for j in 0..80 {
            let lp_str = format!("lp:lex.v_{j:02}");
            let lp_id = LpId::new(&lp_str).unwrap();
            vocab_specs.push(VocabItemSpec {
                vocab_item_id: VocabItemId::new(format!("vocab:v_{j:02}")).unwrap(),
                lp_id,
                lp_kind: LpKind::LexemeSense,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: if j < 40 { JlptBand::N5 } else { JlptBand::N3 },
                quiz_kind: VocabQuizKind::MeaningToSurface,
                prompt_token: format!("PV_{j:02}"),
                required_register: None,
                accepted_surfaces: vec![format!("か_{j}")],
                canonical_display: format!("か_{j}"),
                canonical_reading: Some(format!("か_{j}")),
                accepted_readings: vec![format!("か_{j}")],
                hint_cues: Vec::new(),
                confusables: Vec::new(),
                is_holdout: false,
                is_tail: false,
                is_root: j == 0,
            });
        }

        let catalog = PromptCatalog { prompts };
        let vocab_catalog = VocabCatalog { items: vocab_specs };
        let curriculum = PlacementCurriculum::build(&catalog, &vocab_catalog, &pack_inputs);
        let mut run = PlacementRunState::new("plc_g0_stratum".to_owned(), 9, 80, 80);

        // Pass 1st grammar probe (`pos=8`), then miss next 2 (`passes=1 < 2`, so grammar_stratum==0).
        let g1 = run.next_probe_spec(&curriculum, &vocab_catalog).unwrap();
        assert_eq!(g1.track, PlacementTrack::Grammar);
        record_turn(
            &mut run,
            &curriculum,
            &g1,
            PlacementEvidenceKind::PlacementDirectPass,
        );
        for _ in 0..2 {
            let g_miss = run.next_probe_spec(&curriculum, &vocab_catalog).unwrap();
            assert_eq!(g_miss.track, PlacementTrack::Grammar);
            record_turn(
                &mut run,
                &curriculum,
                &g_miss,
                PlacementEvidenceKind::PlacementDirectMiss,
            );
        }
        assert_eq!(run.grammar.passes, 1);

        // Vocab must NOT be starved to 1 turn; it keeps its track budget (8) and probes vocab.
        let v1 = run.next_probe_spec(&curriculum, &vocab_catalog).unwrap();
        assert_eq!(v1.track, PlacementTrack::Vocab);
        assert_eq!(run.vocab.budget, PLACEMENT_VOCAB_MAX_TURNS);

        // Pass 4 vocab probes (`pos=8, 24, 56, 79`), triggering SpotCheck on vocab too.
        let mut cur = v1;
        let mut vocab_turns = 0usize;
        while run.track == PlacementTrack::Vocab && !run.is_finished() {
            vocab_turns += 1;
            let outcome = if cur.is_spot_check || cur.pos < 60 {
                PlacementEvidenceKind::PlacementVocabPass
            } else {
                PlacementEvidenceKind::PlacementDirectMiss
            };
            record_turn(&mut run, &curriculum, &cur, outcome);
            let Some(next) = run.next_probe_spec(&curriculum, &vocab_catalog) else {
                break;
            };
            cur = next;
        }
        assert!(
            vocab_turns >= 4,
            "expected vocab probes not to be starved, ran {vocab_turns}"
        );

        // When grammar earned 0 stratum credit (`grammar.passes < 2`), unconfirmed standalone
        // vocab must NOT receive bulk PlacementStratumCredit (`items` stays bounded to direct passes).
        let payload = run.build_completed_payload(&curriculum, "converged");
        let stratum_count = payload
            .items
            .iter()
            .filter(|e| e.tier == PlacementEvidenceKind::PlacementStratumCredit)
            .count();
        assert_eq!(
            stratum_count, 0,
            "grammar_stratum==0 must not grant bulk standalone vocab stratum credit: {payload:#?}"
        );
    }
}
