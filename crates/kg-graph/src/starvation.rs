//! Static bounded-frontier / utility-ordering starvation analyzer.
//!
//! **Important epistemic caveat:** This module performs a *static* frontier simulation
//! (no forgetting, lapses, or review-debt damping). It detects structural crowding-out
//! of rare-tail LPs under greedy utility ranking and verifies that a reserved tail slot
//! bounds wait lag on the static graph. Dynamic scheduler non-starvation under FSRS
//! forgetting and finite session budgets must be verified in `kg-sim`.

use crate::schema::{LpGraph, LpId};
use crate::solver::{SolveConfig, compile_graph, prompt_allowed_for_owner};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Which value of `UtilityEstimate` drives greedy frontier ranking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtilityKey {
    #[default]
    Point,
    LowerBound,
    UpperBound,
}

/// Configuration for [`simulate_frontier_starvation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarvationConfig {
    /// `None` = pure greedy utility picker (no fairness guard).
    /// `Some(k)` (`k >= 1`) = every `k`-th admission step, if at least one `is_tail` LP
    /// is unlocked in the frontier, select the longest-waiting tail LP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_reserve_every_k: Option<usize>,
    /// Maximum allowed steps between a tail LP entering the unlocked frontier and being admitted.
    pub max_acceptable_tail_lag: usize,
    /// Optional finite budget of introduction steps (models a truncated horizon).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_limit: Option<usize>,
    pub utility_key: UtilityKey,
    pub solve_config: SolveConfig,
}

impl Default for StarvationConfig {
    fn default() -> Self {
        Self {
            tail_reserve_every_k: Some(5),
            max_acceptable_tail_lag: 20,
            window_limit: None,
            utility_key: UtilityKey::Point,
            solve_config: SolveConfig::default(),
        }
    }
}

/// Wait-lag and structural bottleneck record for one admitted `is_tail` LP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TailLagRecord {
    pub lp: LpId,
    pub unlocked_at: usize,
    pub admitted_at: usize,
    pub lag: usize,
    pub utility_value: f64,
    pub min_prereq_fan_in: usize,
    pub distinct_prompt_count: usize,
}

/// Result of [`simulate_frontier_starvation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarvationReport {
    /// Always `true`: distinguishes static frontier analysis from dynamic `kg-sim` self-play.
    pub is_static_simulation_only: bool,
    pub total_admitted: usize,
    pub tail_lps_total: usize,
    pub tail_lps_admitted: usize,
    /// Tail LPs that were unlocked before `window_limit` expired yet never admitted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tail_lps_starved_out_of_window: Vec<LpId>,
    /// Tail LPs never unlocked at all (unreachable due to graph blockers or truncated horizon).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tail_lps_never_unlocked: Vec<LpId>,
    pub max_tail_lag: usize,
    pub mean_tail_lag: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lag_violations: Vec<TailLagRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub all_tail_records: Vec<TailLagRecord>,
    /// Admitted LPs backed by only a single locally valid production-eligible prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub single_prompt_bottlenecks: Vec<LpId>,
    pub admitted_order: Vec<LpId>,
    pub passed: bool,
}

fn utility_score(graph: &LpGraph, id: &LpId, key: UtilityKey) -> f64 {
    let u = &graph.nodes[id].utility;
    let v = match key {
        UtilityKey::Point => u.point,
        UtilityKey::LowerBound => u.lower,
        UtilityKey::UpperBound => u.upper,
    };
    if v.is_finite() { v } else { f64::NEG_INFINITY }
}

/// Simulates single-LP-per-step Phase-1 admission from the unlocked frontier under
/// greedy utility ranking with an optional deterministic tail-fairness reserve.
pub fn simulate_frontier_starvation(
    graph: &LpGraph,
    config: &StarvationConfig,
) -> StarvationReport {
    let mut ignored_blockers = Vec::new();
    let cg = compile_graph(graph, &config.solve_config, &mut ignored_blockers);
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
    for (pi, p) in cg.prompts.iter().enumerate() {
        if prompt_rem[pi] == 0 && prompt_allowed_for_owner(&cg, p.owner, pi) {
            sat_prompts[p.owner] += 1;
        }
    }

    // frontier maps node index -> step when it first became unlocked.
    let mut frontier: BTreeMap<usize, usize> = BTreeMap::new();
    for (u, &sp) in sat_prompts.iter().enumerate() {
        if !cg.is_locally_viable[u] {
            continue;
        }
        if cg.is_atomic_root[u] || (!cg.has_declared_prereqs[u] && sp > 0) {
            frontier.insert(u, 0);
        }
    }

    let mut admitted_order = Vec::new();
    let mut all_tail_records = Vec::new();
    let mut single_prompt_bottlenecks = Vec::new();
    let reserve_k = config.tail_reserve_every_k.filter(|&k| k >= 1);
    let mut step = 0usize;

    while !frontier.is_empty() {
        if config.window_limit.is_some_and(|lim| step >= lim) {
            break;
        }
        let is_tail_slot = reserve_k.is_some_and(|k| (step + 1).is_multiple_of(k));
        let tail_exists = frontier.keys().any(|&u| graph.nodes[&cg.ids[u]].is_tail);

        let chosen = if is_tail_slot && tail_exists {
            // Longest-waiting tail LP; tie-break lowest utility, then LpId.
            *frontier
                .iter()
                .filter(|&(&u, _)| graph.nodes[&cg.ids[u]].is_tail)
                .min_by(|&(&a, &ua), &(&b, &ub)| {
                    ua.cmp(&ub)
                        .then_with(|| {
                            let sa = utility_score(graph, &cg.ids[a], config.utility_key);
                            let sb = utility_score(graph, &cg.ids[b], config.utility_key);
                            sa.total_cmp(&sb)
                        })
                        .then_with(|| cg.ids[a].cmp(&cg.ids[b]))
                })
                .map(|(u, _)| u)
                .unwrap()
        } else {
            // Highest utility LP; tie-break longest-waiting, then LpId.
            *frontier
                .iter()
                .min_by(|&(&a, &ua), &(&b, &ub)| {
                    let sa = utility_score(graph, &cg.ids[a], config.utility_key);
                    let sb = utility_score(graph, &cg.ids[b], config.utility_key);
                    match sb.total_cmp(&sa) {
                        Ordering::Equal => ua.cmp(&ub).then_with(|| cg.ids[a].cmp(&cg.ids[b])),
                        other => other,
                    }
                })
                .map(|(u, _)| u)
                .unwrap()
        };

        let unlocked_at = frontier.remove(&chosen).unwrap();
        in_b[chosen] = true;
        let id = cg.ids[chosen].clone();
        admitted_order.push(id.clone());

        if cg.node_prompts[chosen].len() == 1 {
            single_prompt_bottlenecks.push(id.clone());
        }
        if graph.nodes[&id].is_tail {
            let min_fan_in = cg.node_bundles[chosen]
                .iter()
                .map(|&bi| cg.bundles[bi].required.len())
                .min()
                .unwrap_or(0);
            all_tail_records.push(TailLagRecord {
                lp: id,
                unlocked_at,
                admitted_at: step,
                lag: step.saturating_sub(unlocked_at),
                utility_value: utility_score(graph, &cg.ids[chosen], config.utility_key),
                min_prereq_fan_in: min_fan_in,
                distinct_prompt_count: cg.node_prompts[chosen].len(),
            });
        }

        let next_step = step + 1;
        for &bi in &cg.rev_bundle[chosen] {
            if bundle_rem[bi] > 0 {
                bundle_rem[bi] -= 1;
                if bundle_rem[bi] == 0 {
                    let owner = cg.bundles[bi].owner;
                    sat_bundles[owner] += 1;
                    if !in_b[owner]
                        && !frontier.contains_key(&owner)
                        && cg.is_locally_viable[owner]
                        && !cg.is_atomic_root[owner]
                        && sat_prompts[owner] > 0
                    {
                        frontier.insert(owner, next_step);
                    }
                }
            }
        }
        for &pi in &cg.rev_prompt_unscaff[chosen] {
            if prompt_rem[pi] > 0 {
                prompt_rem[pi] -= 1;
                let owner = cg.prompts[pi].owner;
                if prompt_rem[pi] == 0 && prompt_allowed_for_owner(&cg, owner, pi) {
                    sat_prompts[owner] += 1;
                    if !in_b[owner]
                        && !frontier.contains_key(&owner)
                        && cg.is_locally_viable[owner]
                        && !cg.is_atomic_root[owner]
                        && (!cg.has_declared_prereqs[owner] || sat_bundles[owner] > 0)
                    {
                        frontier.insert(owner, next_step);
                    }
                }
            }
        }
        step = next_step;
    }

    let tail_lps_starved_out_of_window: Vec<LpId> = frontier
        .keys()
        .filter(|&&u| graph.nodes[&cg.ids[u]].is_tail)
        .map(|&u| cg.ids[u].clone())
        .collect();
    let tail_lps_never_unlocked: Vec<LpId> = (0..n)
        .filter(|&u| !in_b[u] && !frontier.contains_key(&u) && graph.nodes[&cg.ids[u]].is_tail)
        .map(|u| cg.ids[u].clone())
        .collect();

    let tail_lps_total = (0..n).filter(|&u| graph.nodes[&cg.ids[u]].is_tail).count();
    let tail_lps_admitted = all_tail_records.len();
    let max_tail_lag = all_tail_records.iter().map(|r| r.lag).max().unwrap_or(0);
    let mean_tail_lag = if tail_lps_admitted > 0 {
        all_tail_records.iter().map(|r| r.lag as f64).sum::<f64>() / tail_lps_admitted as f64
    } else {
        0.0
    };
    let lag_violations: Vec<TailLagRecord> = all_tail_records
        .iter()
        .filter(|r| r.lag > config.max_acceptable_tail_lag)
        .cloned()
        .collect();
    single_prompt_bottlenecks.sort();

    let passed = tail_lps_starved_out_of_window.is_empty()
        && lag_violations.is_empty()
        && (config.window_limit.is_some() || tail_lps_never_unlocked.is_empty());

    StarvationReport {
        is_static_simulation_only: true,
        total_admitted: admitted_order.len(),
        tail_lps_total,
        tail_lps_admitted,
        tail_lps_starved_out_of_window,
        tail_lps_never_unlocked,
        max_tail_lag,
        mean_tail_lag,
        lag_violations,
        all_tail_records,
        single_prompt_bottlenecks,
        admitted_order,
        passed,
    }
}
