//! Deterministic diagnostic cycle detection over draft and partially-unapproved
//! LP graphs.
//!
//! `solve_teachability` excludes nodes that fail the introduction or prompt
//! approval gates (and drops any prerequisite bundle containing an out-of-graph
//! `MissingReference`) before invoking residual SCC analysis. On unratified
//! staged packs, `report.blockers` therefore reports zero
//! `UnsatisfiableAndOrCycle` blockers even when a genuine cycle is present.
//!
//! [`detect_draft_cycles`] reuses the solver's exact AND/OR residual analyzer
//! (`diagnose_residual`: GFP pruning + iterative Tarjan SCC + OR-escape test)
//! over a relaxed structural view where:
//! - every LP node in `graph.nodes` is active regardless of `IntroStatus` or
//!   intro metadata,
//! - non-holdout, non-target-scaffolded `ImmediateProbe` / `DelayedReview`
//!   prompts with `ApprovalStatus::Approved | ApprovalStatus::Draft` participate
//!   (nodes without any allowed production prompt receive no prompt barrier so
//!   their prerequisite edges are still checked),
//! - genuinely empty prerequisite bundles (`required.is_empty()`) are ignored so
//!   they never act as spurious OR-escapes, and
//! - out-of-graph LP references (`MissingReference`) are treated as hypothetically
//!   satisfied external anchors so partial staged packs catch AND-cycles
//!   alongside unstaged IDs without falsely flagging cross-pack OR-escapes.
//!
//! Output is strictly diagnostic and never grants teachability, witness
//! emission, or rubric eligibility.

use crate::schema::{
    ApprovalStatus, LpGraph, LpId, PromptId, PromptRecord, PromptRole, RootKind, ScaffoldId,
};
use crate::solver::{
    Blocker, CompiledBundle, CompiledGraph, CompiledPrompt, CycleKind, diagnose_residual,
    prompt_allowed_for_owner,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Unsatisfiable AND/OR cycle found on the draft-relaxed structural graph.
///
/// Mirrors `Blocker::UnsatisfiableAndOrCycle` without altering `SolveReport`
/// teachability or frozen blocker sets.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DraftStructuralCycle {
    pub members: Vec<LpId>,
    pub cycle_kind: CycleKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eliminated_or_blockers: Vec<LpId>,
}

/// Detects unsatisfiable AND/OR prerequisite, prompt-support, and mixed cycles
/// across all nodes in `graph`, treating `Draft` nodes and draft production
/// prompts as structurally active solely for diagnostic reporting.
pub fn detect_draft_cycles(graph: &LpGraph) -> Vec<DraftStructuralCycle> {
    if graph.nodes.is_empty() {
        return Vec::new();
    }

    let (combined_cg, has_empty_only_prereq) = compile_draft_graph(graph, true);
    let mut cycles = extract_cycles(&combined_cg);

    // If any node declares only empty prerequisite bundles, a prompt referencing
    // it would drop the target during combined GFP pruning and could hide an
    // independent prerequisite cycle on that target.
    if has_empty_only_prereq {
        let covered_nodes: BTreeSet<LpId> = cycles
            .iter()
            .flat_map(|cycle| cycle.members.iter().cloned())
            .collect();
        let (prereq_cg, _) = compile_draft_graph(graph, false);
        for cycle in extract_cycles(&prereq_cg) {
            if !cycle.members.iter().all(|id| covered_nodes.contains(id)) {
                cycles.push(cycle);
            }
        }
    }

    cycles.sort();
    cycles.dedup();
    cycles
}

fn is_draft_production_eligible(prompt: &PromptRecord) -> bool {
    matches!(
        prompt.status,
        ApprovalStatus::Approved | ApprovalStatus::Draft
    ) && !prompt.is_holdout
        && matches!(
            prompt.role,
            PromptRole::ImmediateProbe | PromptRole::DelayedReview
        )
        && !prompt.scaffolds_target
}

fn compile_draft_graph(graph: &LpGraph, include_prompts: bool) -> (CompiledGraph, bool) {
    let ids: Vec<LpId> = graph.nodes.keys().cloned().collect();
    let n = ids.len();
    let id_to_idx: BTreeMap<LpId, usize> = ids
        .iter()
        .enumerate()
        .map(|(idx, id)| (id.clone(), idx))
        .collect();

    let mut in_scaffold_pool = vec![false; n];
    let mut has_declared_prereqs = vec![false; n];
    let mut is_atomic_root = vec![false; n];
    let mut is_provided_scaffold = vec![false; n];
    let mut is_locally_viable = vec![false; n];
    let mut bundles = Vec::new();
    let mut node_bundles = vec![Vec::new(); n];
    let mut rev_bundle = vec![Vec::new(); n];
    let mut has_empty_only_prereq = false;

    for (u, id) in ids.iter().enumerate() {
        let node = &graph.nodes[id];
        in_scaffold_pool[u] = node.is_in_scaffold_pool();
        has_declared_prereqs[u] = !node.prereqs.is_empty();
        is_atomic_root[u] = node.root == Some(RootKind::AtomicUtterance);
        is_provided_scaffold[u] = node.root == Some(RootKind::ProvidedScaffold);

        for bundle in &node.prereqs {
            if bundle.required.is_empty() {
                continue;
            }
            let req_idx: Vec<usize> = bundle
                .required
                .iter()
                .filter_map(|req| id_to_idx.get(req).copied())
                .collect();
            let b_idx = bundles.len();
            for &r_u in &req_idx {
                rev_bundle[r_u].push(b_idx);
            }
            bundles.push(CompiledBundle {
                owner: u,
                bundle_id: bundle.bundle_id.clone(),
                required: req_idx,
            });
            node_bundles[u].push(b_idx);
        }

        let prereq_struct_ok = !has_declared_prereqs[u] || !node_bundles[u].is_empty();
        if !prereq_struct_ok {
            has_empty_only_prereq = true;
        }
        is_locally_viable[u] = prereq_struct_ok;
    }

    let mut prompts = Vec::new();
    let mut node_prompts = vec![Vec::new(); n];
    let mut rev_prompt_unscaff = vec![Vec::new(); n];
    let mut rev_prompt_all = vec![Vec::new(); n];

    if include_prompts {
        let mut prompts_for: Vec<Vec<&PromptRecord>> = vec![Vec::new(); n];
        for prompt in graph.prompts.values() {
            if let Some(&owner) = id_to_idx.get(&prompt.target_lp)
                && is_draft_production_eligible(prompt)
            {
                prompts_for[owner].push(prompt);
            }
        }

        for u in 0..n {
            for prompt in &prompts_for[u] {
                let mut all_req = Vec::with_capacity(prompt.required_support.len());
                let mut unscaff_req = Vec::new();
                let mut has_provided_scaffold_root = false;

                for req in &prompt.required_support {
                    if let Some(&r_u) = id_to_idx.get(req) {
                        all_req.push(r_u);
                        let validly_scaffolded = r_u != u
                            && prompt.scaffolded_support.contains(req)
                            && in_scaffold_pool[r_u];
                        if validly_scaffolded {
                            if is_provided_scaffold[r_u] {
                                has_provided_scaffold_root = true;
                            }
                        } else {
                            unscaff_req.push(r_u);
                        }
                    } else if !prompt.scaffolded_support.contains(req) {
                        // Out-of-graph unscaffolded support acts as an external anchor.
                        has_provided_scaffold_root = true;
                    }
                }

                let external_scaffolds: Vec<ScaffoldId> = prompt
                    .external_scaffolds
                    .iter()
                    .filter(|ext| graph.external_scaffolds.contains(*ext))
                    .cloned()
                    .collect();
                let anchored = !unscaff_req.is_empty()
                    || has_provided_scaffold_root
                    || !external_scaffolds.is_empty();
                let allow_atomic_zero_support =
                    is_atomic_root[u] && all_req.is_empty() && prompt.is_unscaffolded();
                if !has_declared_prereqs[u] && !anchored && !allow_atomic_zero_support {
                    continue;
                }

                let p_idx = prompts.len();
                for &r_u in &all_req {
                    rev_prompt_all[r_u].push(p_idx);
                }
                for &r_u in &unscaff_req {
                    rev_prompt_unscaff[r_u].push(p_idx);
                }
                prompts.push(CompiledPrompt {
                    owner: u,
                    id: prompt.id.clone(),
                    all_required: all_req,
                    unscaffolded_required: unscaff_req,
                    scaffolded_support: prompt.scaffolded_support.iter().cloned().collect(),
                    external_scaffolds,
                    has_provided_scaffold_root,
                    is_unscaffolded: prompt.is_unscaffolded(),
                });
                node_prompts[u].push(p_idx);
            }
        }
    }

    // Nodes without any allowed production prompt are treated as having no prompt
    // barrier so missing/unanchored prompts never suppress prerequisite cycle checks.
    for (u, id) in ids.iter().enumerate() {
        if node_prompts[u].is_empty() {
            let p_idx = prompts.len();
            prompts.push(CompiledPrompt {
                owner: u,
                id: PromptId::from(format!("__draft_unconstrained:{id}")),
                all_required: Vec::new(),
                unscaffolded_required: Vec::new(),
                scaffolded_support: Vec::new(),
                external_scaffolds: Vec::new(),
                has_provided_scaffold_root: true,
                is_unscaffolded: true,
            });
            node_prompts[u].push(p_idx);
        }
    }

    (
        CompiledGraph {
            ids,
            id_to_idx,
            has_declared_prereqs,
            is_atomic_root,
            is_provided_scaffold,
            is_locally_viable,
            bundles,
            node_bundles,
            prompts,
            node_prompts,
            rev_bundle,
            rev_prompt_unscaff,
            rev_prompt_all,
        },
        has_empty_only_prereq,
    )
}

fn compute_draft_bootstrapped(cg: &CompiledGraph) -> Vec<bool> {
    let n = cg.ids.len();
    let mut in_b = vec![false; n];
    let mut bundle_rem: Vec<usize> = cg.bundles.iter().map(|b| b.required.len()).collect();
    let mut prompt_rem: Vec<usize> = cg
        .prompts
        .iter()
        .map(|p| p.unscaffolded_required.len())
        .collect();
    let mut sat_bundles = vec![0usize; n];
    let mut sat_prompts = vec![0usize; n];

    for (b_idx, bundle) in cg.bundles.iter().enumerate() {
        if bundle_rem[b_idx] == 0 {
            sat_bundles[bundle.owner] += 1;
        }
    }
    for (p_idx, prompt) in cg.prompts.iter().enumerate() {
        if prompt_rem[p_idx] == 0 && prompt_allowed_for_owner(cg, prompt.owner, p_idx) {
            sat_prompts[prompt.owner] += 1;
        }
    }

    let mut queue = VecDeque::new();
    for u in 0..n {
        if cg.is_locally_viable[u]
            && (!cg.has_declared_prereqs[u] || sat_bundles[u] > 0)
            && sat_prompts[u] > 0
        {
            in_b[u] = true;
            queue.push_back(u);
        }
    }

    while let Some(u) = queue.pop_front() {
        for &bi in &cg.rev_bundle[u] {
            if bundle_rem[bi] > 0 {
                bundle_rem[bi] -= 1;
                if bundle_rem[bi] == 0 {
                    let owner = cg.bundles[bi].owner;
                    sat_bundles[owner] += 1;
                    if !in_b[owner] && cg.is_locally_viable[owner] && sat_prompts[owner] > 0 {
                        in_b[owner] = true;
                        queue.push_back(owner);
                    }
                }
            }
        }
        for &pi in &cg.rev_prompt_unscaff[u] {
            if prompt_rem[pi] > 0 {
                prompt_rem[pi] -= 1;
                let owner = cg.prompts[pi].owner;
                if prompt_rem[pi] == 0 && prompt_allowed_for_owner(cg, owner, pi) {
                    sat_prompts[owner] += 1;
                    if !in_b[owner]
                        && cg.is_locally_viable[owner]
                        && (!cg.has_declared_prereqs[owner] || sat_bundles[owner] > 0)
                    {
                        in_b[owner] = true;
                        queue.push_back(owner);
                    }
                }
            }
        }
    }

    in_b
}

fn extract_cycles(cg: &CompiledGraph) -> Vec<DraftStructuralCycle> {
    let in_b = compute_draft_bootstrapped(cg);
    let mut blockers = Vec::new();
    diagnose_residual(cg, &in_b, &mut blockers);
    let mut cycles: Vec<DraftStructuralCycle> = blockers
        .into_iter()
        .filter_map(|blocker| match blocker {
            Blocker::UnsatisfiableAndOrCycle {
                members,
                cycle_kind,
                eliminated_or_blockers,
            } => Some(DraftStructuralCycle {
                members,
                cycle_kind,
                eliminated_or_blockers,
            }),
            _ => None,
        })
        .collect();
    cycles.sort();
    cycles.dedup();
    cycles
}
