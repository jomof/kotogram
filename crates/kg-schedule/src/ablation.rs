//! Deterministic offline ablation harnesses (`docs/spec/srs-scheduler.md` §2.1,
//! §3.2, §4, §8; `R8-ABL-11..13`).
//!
//! Every report emitted by this module is tagged with `fixture_kind` (default
//! `FixtureKind::SymbolicFixture`) and `contains_human_efficacy_claim: false`.
//! Offline simulation and replay numbers are strictly engineering diagnostics
//! and never constitute causal human efficacy claims.

use std::collections::{BTreeMap, BTreeSet};

use fsrs::{
    COST_ADR_POLICY_VERSION, CostAdrEvaluationConfig, CostAdrPolicy, CostAdrTrainingConfig,
    DEFAULT_PARAMETERS, FSRS, FSRS6_DEFAULT_PARAMETERS, ModelVersion, SimulatorConfig,
};
use kg_contracts::FixtureKind;
use serde::{Deserialize, Serialize};

use crate::eval::{
    ChronologicalDataset, PrefixMetadata, ReviewObservation, TimeSeriesSplit, compute_dual_metrics,
    predict_fsrs_indices,
};
use crate::mastery::{
    MasteryConfig, MasteryObservation, MasteryState, MasteryStatus, StabilitySnapshot,
};
use crate::{
    ActiveLp, ArmId, CandidateNewLp, ClockTick, DEFAULT_DESIRED_RETENTION, DebtBudget,
    DebtDampingConfig, DueDebtItem, Fsrs6, Fsrs7, HybridOverflowConfig, LpMacroKind, Rating,
    SECONDS_PER_DAY, ScheduleError, ScheduledAction, Scheduler, SchedulerState, SelectionInput,
    SelectorConfig, TailFairnessCursor, project_7d_debt_minutes, select_action,
};

const DAY_SECS: i64 = 86_400;

/// Small deterministic PRNG (SplitMix64) so offline ablations stay pure and
/// reproducible with zero external crates or wall-clock entropy.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// Configuration for the `CostAdrPolicy` (`B+ADR`, `C+ADR`) vs fixed-DR ablation (`R8-ABL-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostAdrAblationConfig {
    pub deck_size: usize,
    pub learn_span_days: usize,
    pub max_cost_per_day: f32,
    pub cost_weights: Vec<f32>,
    pub baseline_desired_retentions: Vec<f32>,
    pub seed: u64,
    /// Optional explicit 15-coefficient `CostAdrPolicy` vector; defaults to
    /// `fsrs::CostAdrTrainingConfig::default().initial_coefficients`.
    pub coefficients: Option<Vec<f32>>,
}

impl Default for CostAdrAblationConfig {
    fn default() -> Self {
        Self {
            deck_size: 80,
            learn_span_days: 60,
            max_cost_per_day: 600.0,
            cost_weights: vec![4.0, 16.0, 64.0],
            baseline_desired_retentions: vec![0.80, 0.85, 0.90],
            seed: 42,
            coefficients: None,
        }
    }
}

/// Single evaluated point in the `CostAdrPolicy` frontier.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostAdrPointSummary {
    pub label_value: f32,
    pub memorized_average: f32,
    pub time_average: f32,
    pub memorized_per_minute: f32,
    pub total_reviews: usize,
    pub total_lapses: u32,
    pub average_desired_retention: Option<f32>,
    pub same_target_time_saved_percent: Option<f32>,
}

/// Per-arm comparison (`B` vs `B+ADR` or `C` vs `C+ADR`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostAdrArmComparison {
    pub base_arm: ArmId,
    pub policy_version: u32,
    pub baseline_hypervolume: f32,
    pub adr_hypervolume: f32,
    pub hypervolume_delta: f32,
    pub retention_low_difficulty: f32,
    pub retention_high_difficulty: f32,
    pub fixed_dr_points: Vec<CostAdrPointSummary>,
    pub adr_points: Vec<CostAdrPointSummary>,
}

/// Full `CostAdrPolicy` ablation report (`R8-ABL-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostAdrAblationReport {
    pub fixture_kind: FixtureKind,
    pub contains_human_efficacy_claim: bool,
    pub seed: u64,
    pub fsrs6_comparison: CostAdrArmComparison,
    pub fsrs7_comparison: CostAdrArmComparison,
}

/// Run the deterministic `CostAdrPolicy` (`B+ADR`, `C+ADR`) vs fixed-DR offline ablation.
pub fn run_cost_adr_ablation(
    config: &CostAdrAblationConfig,
    fixture_kind: FixtureKind,
) -> Result<CostAdrAblationReport, ScheduleError> {
    if config.deck_size == 0
        || config.learn_span_days == 0
        || config.cost_weights.is_empty()
        || config.baseline_desired_retentions.is_empty()
    {
        return Err(ScheduleError::InvalidConfig {
            reason: "CostAdrAblationConfig requires positive sizes and non-empty grids".to_string(),
        });
    }
    let coeffs = config
        .coefficients
        .clone()
        .unwrap_or_else(|| CostAdrTrainingConfig::default().initial_coefficients);
    let policy = CostAdrPolicy::new(coeffs).map_err(|e| ScheduleError::FsrsEngine {
        detail: format!("{e:?}"),
    })?;

    let sim_cfg = SimulatorConfig {
        deck_size: config.deck_size,
        learn_span: config.learn_span_days,
        max_cost_perday: config.max_cost_per_day,
        ..SimulatorConfig::default()
    };
    let eval_cfg = CostAdrEvaluationConfig {
        cost_weights: config.cost_weights.clone(),
        baseline_desired_retentions: config.baseline_desired_retentions.clone(),
        seed: Some(config.seed),
    };

    let fsrs6_comparison = eval_cost_adr_arm(
        ArmId::Fsrs6,
        &FSRS6_DEFAULT_PARAMETERS,
        &policy,
        &sim_cfg,
        &eval_cfg,
    )?;
    let fsrs7_comparison = eval_cost_adr_arm(
        ArmId::Fsrs7,
        &DEFAULT_PARAMETERS,
        &policy,
        &sim_cfg,
        &eval_cfg,
    )?;

    Ok(CostAdrAblationReport {
        fixture_kind,
        contains_human_efficacy_claim: false,
        seed: config.seed,
        fsrs6_comparison,
        fsrs7_comparison,
    })
}

fn eval_cost_adr_arm(
    base_arm: ArmId,
    parameters: &[f32],
    policy: &CostAdrPolicy,
    sim_cfg: &SimulatorConfig,
    eval_cfg: &CostAdrEvaluationConfig,
) -> Result<CostAdrArmComparison, ScheduleError> {
    let res = policy
        .evaluate(sim_cfg, parameters, eval_cfg)
        .map_err(|e| ScheduleError::FsrsEngine {
            detail: format!("{e:?}"),
        })?;

    // Probe cost-conditioned adaptive retention variation via next_states & evaluate_retention.
    let fsrs = FSRS::new(parameters).map_err(|e| ScheduleError::FsrsEngine {
        detail: format!("{e:?}"),
    })?;
    let probe_weight = eval_cfg.cost_weights[eval_cfg.cost_weights.len() / 2];
    let probe_next = policy
        .next_states(&fsrs, None, probe_weight, 0.0)
        .map_err(|e| ScheduleError::FsrsEngine {
            detail: format!("{e:?}"),
        })?;
    let retention_low_difficulty = probe_next.easy.desired_retention;
    let retention_high_difficulty = probe_next.again.desired_retention;

    let fixed_dr_points = eval_cfg
        .baseline_desired_retentions
        .iter()
        .zip(res.baseline_metrics.iter())
        .map(|(&dr, m)| CostAdrPointSummary {
            label_value: dr,
            memorized_average: m.memorized_average,
            time_average: m.time_average,
            memorized_per_minute: m.memorized_per_minute,
            total_reviews: m.total_reviews,
            total_lapses: m.total_lapses,
            average_desired_retention: Some(dr),
            same_target_time_saved_percent: Some(0.0),
        })
        .collect();

    let adr_points = res
        .scheduler_metrics
        .iter()
        .map(|pt| CostAdrPointSummary {
            label_value: pt.goal_cost_weight,
            memorized_average: pt.metrics.memorized_average,
            time_average: pt.metrics.time_average,
            memorized_per_minute: pt.metrics.memorized_per_minute,
            total_reviews: pt.metrics.total_reviews,
            total_lapses: pt.metrics.total_lapses,
            average_desired_retention: pt.average_desired_retention,
            same_target_time_saved_percent: pt.same_target_time_saved_percent,
        })
        .collect();

    Ok(CostAdrArmComparison {
        base_arm,
        policy_version: COST_ADR_POLICY_VERSION,
        baseline_hypervolume: res.baseline_hypervolume,
        adr_hypervolume: res.scheduler_hypervolume,
        hypervolume_delta: res.hypervolume_delta,
        retention_low_difficulty,
        retention_high_difficulty,
        fixed_dr_points,
        adr_points,
    })
}

/// Configuration for the example-diversity (`K = 2 vs 4 vs 6`) ablation (`R8-ABL-12`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiversityAblationConfig {
    pub k_values: Vec<usize>,
    pub lp_count: usize,
    pub reviews_per_lp: usize,
    pub review_spacing_days: f32,
    pub seeds: Vec<u64>,
}

impl Default for DiversityAblationConfig {
    fn default() -> Self {
        Self {
            k_values: vec![2, 4, 6],
            lp_count: 24,
            reviews_per_lp: 8,
            review_spacing_days: 4.0,
            seeds: vec![11, 22, 33, 44, 55],
        }
    }
}

/// Metrics for one distinct-context pool size `K` (total reviews held fixed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiversityArmSummary {
    pub k: usize,
    pub total_reviews_per_seed: usize,
    pub mean_distinct_contexts_seen: f64,
    pub context_repeat_rate: f64,
    pub mean_heldout_transfer_recall: f64,
    pub durable_mastery_rate: f64,
}

/// Full `K`-diversity ablation report (`R8-ABL-12`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiversityAblationReport {
    pub fixture_kind: FixtureKind,
    pub contains_human_efficacy_claim: bool,
    pub seed_count: usize,
    pub by_k: BTreeMap<usize, DiversityArmSummary>,
    /// Pairwise transfer-recall deltas keyed by `(k_high, k_low)` (`recall(k_high) - recall(k_low)`).
    pub transfer_recall_deltas: BTreeMap<(usize, usize), f64>,
}

/// Run a deterministic within-learner `K`-diversity micro-ablation holding total
/// reviews fixed (`srs-scheduler.md` §8).
///
/// Uses a synthetic surface-vs-generalized transfer model where seeing the exact
/// same sentence context boosts familiar-context recall while held-out novel-context
/// transfer grows with the number of distinct non-intro contexts mastered.
pub fn run_k_diversity_ablation(
    config: &DiversityAblationConfig,
    fixture_kind: FixtureKind,
) -> Result<DiversityAblationReport, ScheduleError> {
    if config.k_values.is_empty()
        || config.k_values.contains(&0)
        || config.lp_count == 0
        || config.reviews_per_lp == 0
        || config.seeds.is_empty()
    {
        return Err(ScheduleError::InvalidConfig {
            reason:
                "DiversityAblationConfig requires positive k_values, lp_count, reviews, and seeds"
                    .to_string(),
        });
    }

    let scheduler = Fsrs7::new(DEFAULT_DESIRED_RETENTION)?;
    let mastery_cfg = MasteryConfig::default();
    let spacing_secs = (f64::from(config.review_spacing_days.max(1.0)) * SECONDS_PER_DAY) as i64;
    let total_reviews_per_seed = config.lp_count * config.reviews_per_lp;
    let mut by_k = BTreeMap::new();

    for &k in &config.k_values {
        let mut distinct_sum = 0.0_f64;
        let mut transfer_sum = 0.0_f64;
        let mut durable_sum = 0.0_f64;
        let mut repeat_reviews = 0_usize;
        let total_lps = config.lp_count * config.seeds.len();
        let total_reviews = total_reviews_per_seed * config.seeds.len();

        for &seed in &config.seeds {
            let mut rng = SplitMix64::new(seed ^ ((k as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
            for lp_idx in 0..config.lp_count {
                let mut state: Option<SchedulerState> = None;
                let mut seen_contexts: BTreeSet<usize> = BTreeSet::new();
                let mut mastery = MasteryState::new();
                let mut tick = ClockTick::from_secs(1_700_000_000);
                let mut last_tick: Option<ClockTick> = None;

                for step in 0..config.reviews_per_lp {
                    let ctx_idx = step % k;
                    let is_repeat = !seen_contexts.insert(ctx_idx);
                    if is_repeat {
                        repeat_reviews += 1;
                    }
                    let dt_secs = match last_tick {
                        Some(prev) => tick.elapsed_secs_since(prev),
                        None => 0,
                    };
                    let dt_days = (dt_secs as f64 / SECONDS_PER_DAY) as f32;
                    let base_r = match &state {
                        Some(st) => f64::from(scheduler.current_retrievability(st, dt_days)?),
                        None => 0.72,
                    };
                    // Repeated templates give a modest familiar-surface cue bonus.
                    let cue_bonus = if is_repeat { 0.06 } else { 0.0 };
                    let p_recall = (base_r + cue_bonus).clamp(0.05, 0.98);
                    let recalled = rng.next_f64() < p_recall;
                    let rating = if recalled {
                        Rating::Good
                    } else {
                        Rating::Again
                    };
                    let kind = if recalled {
                        crate::EvidenceKind::UnaidedCorrect
                    } else {
                        crate::EvidenceKind::UnaidedError
                    };

                    let out = scheduler.schedule(state.as_ref(), rating, dt_days, tick)?;
                    state = Some(out.state);
                    last_tick = Some(tick);

                    let _ = mastery.record(
                        &mastery_cfg,
                        &MasteryObservation {
                            opportunity_id: format!("sym.div.{seed}.{k}.{lp_idx}.{step}"),
                            context_id: format!("sym.ctx.{lp_idx}.{ctx_idx}"),
                            is_intro_context: false,
                            kind,
                            tick,
                            delta_t_secs: dt_secs,
                        },
                        StabilitySnapshot::Fsrs {
                            s90_days: out.s90_days,
                            instantaneous_r: base_r as f32,
                        },
                    )?;

                    // Widen later spacing so long-horizon delayed mastery is testable.
                    let step_gap = if step + 2 == config.reviews_per_lp {
                        spacing_secs.max(7 * DAY_SECS)
                    } else {
                        spacing_secs
                    };
                    tick = tick.add_secs(step_gap);
                }

                // Evaluate held-out novel-context transfer at +7 days.
                let final_r = match &state {
                    Some(st) => f64::from(scheduler.current_retrievability(st, 7.0)?),
                    None => 0.0,
                };
                let d = seen_contexts.len() as f64;
                // Monotonic diminishing-returns generalization factor in synthetic model.
                let generalization = 0.55 + 0.45 * (1.0 - (-0.45 * d).exp());
                transfer_sum += (final_r * generalization).clamp(0.0, 1.0);
                distinct_sum += d;
                if mastery.status == MasteryStatus::Durable {
                    durable_sum += 1.0;
                }
            }
        }

        by_k.insert(
            k,
            DiversityArmSummary {
                k,
                total_reviews_per_seed,
                mean_distinct_contexts_seen: distinct_sum / total_lps as f64,
                context_repeat_rate: repeat_reviews as f64 / total_reviews as f64,
                mean_heldout_transfer_recall: transfer_sum / total_lps as f64,
                durable_mastery_rate: durable_sum / total_lps as f64,
            },
        );
    }

    let keys: Vec<usize> = by_k.keys().copied().collect();
    let mut transfer_recall_deltas = BTreeMap::new();
    for i in 0..keys.len() {
        for j in (i + 1)..keys.len() {
            let lo = keys[i];
            let hi = keys[j];
            let delta =
                by_k[&hi].mean_heldout_transfer_recall - by_k[&lo].mean_heldout_transfer_recall;
            transfer_recall_deltas.insert((hi, lo), delta);
        }
    }

    Ok(DiversityAblationReport {
        fixture_kind,
        contains_human_efficacy_claim: false,
        seed_count: config.seeds.len(),
        by_k,
        transfer_recall_deltas,
    })
}

/// Configuration for the debt-damping / novelty-cap ON-vs-OFF ablation (`R8-ABL-12`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DebtDampingAblationConfig {
    pub days: usize,
    pub daily_budget_min: f64,
    pub secs_per_review: f64,
    pub secs_per_intro: f64,
    pub candidate_pool_size: usize,
    pub lapse_spike_start_day: usize,
    pub lapse_spike_end_day: usize,
    pub lapse_spike_penalty: f64,
    pub initial_lapse_ewma: f64,
    pub seeds: Vec<u64>,
}

impl Default for DebtDampingAblationConfig {
    fn default() -> Self {
        Self {
            days: 40,
            daily_budget_min: 10.0,
            secs_per_review: 18.0,
            secs_per_intro: 30.0,
            candidate_pool_size: 400,
            lapse_spike_start_day: 15,
            lapse_spike_end_day: 21,
            lapse_spike_penalty: 0.40,
            initial_lapse_ewma: 0.10,
            seeds: vec![101, 202, 303, 404, 505],
        }
    }
}

/// Aggregate simulation metrics for either `damping_enabled = true` or `false`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebtDampingRunSummary {
    pub damping_enabled: bool,
    pub mean_peak_7d_debt_min: f64,
    pub mean_peak_rho: f64,
    pub mean_days_in_backlog_recovery: f64,
    pub mean_total_overdue_lp_days: f64,
    pub mean_total_new_introduced: f64,
    pub mean_lapse_spike_new_introduced: f64,
    pub mean_total_reviews_completed: f64,
}

/// Comparison of debt-damping / novelty-cap ON vs OFF (`R8-ABL-12`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DebtDampingAblationReport {
    pub fixture_kind: FixtureKind,
    pub contains_human_efficacy_claim: bool,
    pub seed_count: usize,
    pub damping_on: DebtDampingRunSummary,
    pub damping_off: DebtDampingRunSummary,
    /// `damping_off.mean_peak_7d_debt_min - damping_on.mean_peak_7d_debt_min`.
    pub peak_debt_reduction_min: f64,
    /// `damping_off.mean_lapse_spike_new_introduced - damping_on.mean_lapse_spike_new_introduced`.
    pub spike_intro_reduction: f64,
    /// `damping_off.mean_total_overdue_lp_days - damping_on.mean_total_overdue_lp_days`.
    pub overdue_lp_days_reduction: f64,
}

/// Run a deterministic multi-seed simulation comparing `DebtDampingConfig` ON vs OFF
/// through the real [`select_action`] and [`project_7d_debt_minutes`] functions.
pub fn run_debt_damping_ablation(
    config: &DebtDampingAblationConfig,
    fixture_kind: FixtureKind,
) -> Result<DebtDampingAblationReport, ScheduleError> {
    if config.days == 0 || config.seeds.is_empty() || config.daily_budget_min <= 0.0 {
        return Err(ScheduleError::InvalidConfig {
            reason: "DebtDampingAblationConfig requires positive days, seeds, and daily budget"
                .to_string(),
        });
    }
    let damping_on = simulate_debt_damping_arm(config, true)?;
    let damping_off = simulate_debt_damping_arm(config, false)?;
    Ok(DebtDampingAblationReport {
        fixture_kind,
        contains_human_efficacy_claim: false,
        seed_count: config.seeds.len(),
        peak_debt_reduction_min: damping_off.mean_peak_7d_debt_min
            - damping_on.mean_peak_7d_debt_min,
        spike_intro_reduction: damping_off.mean_lapse_spike_new_introduced
            - damping_on.mean_lapse_spike_new_introduced,
        overdue_lp_days_reduction: damping_off.mean_total_overdue_lp_days
            - damping_on.mean_total_overdue_lp_days,
        damping_on,
        damping_off,
    })
}

fn simulate_debt_damping_arm(
    config: &DebtDampingAblationConfig,
    damping_enabled: bool,
) -> Result<DebtDampingRunSummary, ScheduleError> {
    let scheduler = Fsrs7::new(DEFAULT_DESIRED_RETENTION)?;
    let selector_cfg = if damping_enabled {
        SelectorConfig {
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        }
    } else {
        SelectorConfig {
            debt: DebtDampingConfig {
                min_weekly_budget_min: 35.0,
                rho_warn: 1_000.0,
                rho_stop: 2_000.0,
                lambda_warn: 1_000.0,
                lambda_stop: 2_000.0,
            },
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        }
    };
    let reference_damping_cfg = DebtDampingConfig::default();

    let n_seeds = config.seeds.len() as f64;
    let mut peak_debt_sum = 0.0;
    let mut peak_rho_sum = 0.0;
    let mut backlog_days_sum = 0.0;
    let mut overdue_sum = 0.0;
    let mut new_sum = 0.0;
    let mut spike_new_sum = 0.0;
    let mut reviews_sum = 0.0;

    for &seed in &config.seeds {
        let mut rng = SplitMix64::new(seed ^ if damping_enabled { 0x1111 } else { 0x2222 });
        let t0 = ClockTick::from_secs(1_700_000_000);
        let mut active: BTreeMap<String, ActiveLp> = BTreeMap::new();
        let mut candidates: BTreeMap<String, CandidateNewLp> = (0..config.candidate_pool_size)
            .map(|i| {
                let id = format!("sym.lp.{i:04}");
                (
                    id.clone(),
                    CandidateNewLp {
                        lp_id: id,
                        macro_kind: if i % 2 == 0 {
                            LpMacroKind::Grammar
                        } else {
                            LpMacroKind::Vocabulary
                        },
                        utility: 1.0 - (i as f64 / (config.candidate_pool_size as f64 + 10.0)),
                        is_tail: i >= (config.candidate_pool_size * 4) / 5,
                        unlocked_at: t0,
                    },
                )
            })
            .collect();

        let mut cursor = TailFairnessCursor::new();
        let mut lapse_ewma = config.initial_lapse_ewma.clamp(0.0, 1.0);
        let mut peak_debt = 0.0_f64;
        let mut peak_rho = 0.0_f64;
        let mut backlog_days = 0_usize;
        let mut overdue_lp_days = 0_usize;
        let mut total_new = 0_usize;
        let mut spike_new = 0_usize;
        let mut total_reviews = 0_usize;

        for day in 0..config.days {
            let mut now = t0.add_secs(day as i64 * DAY_SECS);
            let mut remaining_secs = config.daily_budget_min * 60.0;
            let mut new_today = 0_u32;
            let in_spike = day >= config.lapse_spike_start_day && day <= config.lapse_spike_end_day;

            let debt_items_start: Vec<DueDebtItem<'_>> = active
                .values()
                .map(|lp| DueDebtItem {
                    state: &lp.state,
                    last_review_at: lp.last_review_at,
                    due_at: lp.raw_due_at,
                    expected_active_secs: config.secs_per_review,
                })
                .collect();
            let d7_start = project_7d_debt_minutes(&scheduler, &debt_items_start, now, 1.0)?;
            let ref_eval = reference_damping_cfg.evaluate(&DebtBudget {
                projected_7d_debt_min: d7_start,
                daily_budget_min: config.daily_budget_min,
                recent_lapse_rate: lapse_ewma,
                new_base_override: None,
            });
            peak_debt = peak_debt.max(d7_start);
            peak_rho = peak_rho.max(ref_eval.rho);
            if ref_eval.backlog_recovery {
                backlog_days += 1;
            }
            overdue_lp_days += active.values().filter(|lp| now >= lp.raw_due_at).count();

            // Simulate the day's budget-capped session.
            while remaining_secs >= config.secs_per_review {
                let debt_items: Vec<DueDebtItem<'_>> = active
                    .values()
                    .map(|lp| DueDebtItem {
                        state: &lp.state,
                        last_review_at: lp.last_review_at,
                        due_at: lp.raw_due_at,
                        expected_active_secs: config.secs_per_review,
                    })
                    .collect();
                let d7 = project_7d_debt_minutes(&scheduler, &debt_items, now, 1.0)?;
                let active_vec: Vec<ActiveLp> = active.values().cloned().collect();
                let cand_vec: Vec<CandidateNewLp> = candidates.values().cloned().collect();

                let sel = select_action(
                    &scheduler,
                    &selector_cfg,
                    &SelectionInput {
                        now,
                        approved_content_count: config.candidate_pool_size,
                        active_lps: &active_vec,
                        eligible_new_lps: &cand_vec,
                        debt_budget: DebtBudget {
                            projected_7d_debt_min: d7,
                            daily_budget_min: config.daily_budget_min,
                            recent_lapse_rate: lapse_ewma,
                            new_base_override: if damping_enabled { None } else { Some(25) },
                        },
                        new_introduced_today: new_today,
                        tail_cursor: cursor,
                    },
                )?;
                cursor = sel.next_cursor;

                match sel.action {
                    ScheduledAction::DueReview { lp_id, .. } => {
                        let lp = active.get(&lp_id).unwrap().clone();
                        let dt_days = now.elapsed_days_since(lp.last_review_at);
                        let base_r =
                            f64::from(scheduler.current_retrievability(&lp.state, dt_days)?);
                        let penalty = if in_spike {
                            config.lapse_spike_penalty
                        } else {
                            0.0
                        };
                        let p = (base_r - penalty).clamp(0.05, 0.98);
                        let recalled = rng.next_f64() < p;
                        let rating = if recalled {
                            Rating::Good
                        } else {
                            Rating::Again
                        };
                        if dt_days >= 1.0 {
                            let err = if recalled { 0.0 } else { 1.0 };
                            lapse_ewma = 0.92 * lapse_ewma + 0.08 * err;
                        }
                        let out = scheduler.schedule(Some(&lp.state), rating, dt_days, now)?;
                        active.insert(
                            lp_id.clone(),
                            ActiveLp {
                                lp_id,
                                state: out.state,
                                last_review_at: now,
                                raw_due_at: out.raw_due_at,
                                next_eligible_at: out.next_eligible_at,
                                utility: lp.utility,
                            },
                        );
                        total_reviews += 1;
                        remaining_secs -= config.secs_per_review;
                        now = now.add_secs(config.secs_per_review as i64);
                    }
                    ScheduledAction::IntroduceNew { lp_id, .. } => {
                        if remaining_secs < config.secs_per_intro {
                            break;
                        }
                        let cand = candidates.remove(&lp_id).unwrap();
                        let penalty = if in_spike {
                            config.lapse_spike_penalty
                        } else {
                            0.0
                        };
                        let p = (0.72 - penalty).clamp(0.10, 0.95);
                        let rating = if rng.next_f64() < p {
                            Rating::Good
                        } else {
                            Rating::Again
                        };
                        let out = scheduler.schedule(None, rating, 0.0, now)?;
                        active.insert(
                            lp_id.clone(),
                            ActiveLp {
                                lp_id,
                                state: out.state,
                                last_review_at: now,
                                raw_due_at: out.raw_due_at,
                                next_eligible_at: out.next_eligible_at,
                                utility: cand.utility,
                            },
                        );
                        new_today += 1;
                        total_new += 1;
                        if in_spike {
                            spike_new += 1;
                        }
                        remaining_secs -= config.secs_per_intro;
                        now = now.add_secs(config.secs_per_intro as i64);
                    }
                    ScheduledAction::EarlyConsolidation { .. }
                    | ScheduledAction::DeploymentMisconfigured { .. } => {
                        // Stop at the soft stop cue for the day.
                        break;
                    }
                }
            }
        }

        peak_debt_sum += peak_debt;
        peak_rho_sum += peak_rho;
        backlog_days_sum += backlog_days as f64;
        overdue_sum += overdue_lp_days as f64;
        new_sum += total_new as f64;
        spike_new_sum += spike_new as f64;
        reviews_sum += total_reviews as f64;
    }

    Ok(DebtDampingRunSummary {
        damping_enabled,
        mean_peak_7d_debt_min: peak_debt_sum / n_seeds,
        mean_peak_rho: peak_rho_sum / n_seeds,
        mean_days_in_backlog_recovery: backlog_days_sum / n_seeds,
        mean_total_overdue_lp_days: overdue_sum / n_seeds,
        mean_total_new_introduced: new_sum / n_seeds,
        mean_lapse_spike_new_introduced: spike_new_sum / n_seeds,
        mean_total_reviews_completed: reviews_sum / n_seeds,
    })
}

/// Configuration for latency/typo-gated `Hard(2)` / `Easy(4)` ratings (`R8-ABL-13`).
///
/// **Off by default** (`enabled: false`, `srs-scheduler.md` §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardEasyGateConfig {
    pub enabled: bool,
    pub typo_repair_max_secs: f64,
    pub easy_fast_z_rt_max: f64,
    pub min_log_loss_improvement: f64,
}

impl Default for HardEasyGateConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            typo_repair_max_secs: 2.0,
            easy_fast_z_rt_max: -1.0,
            min_log_loss_improvement: 0.002,
        }
    }
}

/// Objective behavioral signals for a single unaided first-attempt probe.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradedAttemptSignals {
    pub is_correct: bool,
    /// Seconds to repair an initial minor typo (`<= 2.0 s` -> `Hard` when enabled).
    pub typo_repaired_within_secs: Option<f64>,
    /// Standardized response-time z-score (`< -1.0` -> `Easy` when enabled).
    pub z_rt: Option<f64>,
}

/// Map objective attempt signals to an FSRS [`Rating`] under `config`.
///
/// Returns `Again` on incorrect attempts and `Good` on all correct attempts when
/// `config.enabled` is `false`.
pub fn map_rating_with_hard_easy_gate(
    signals: GradedAttemptSignals,
    config: &HardEasyGateConfig,
) -> Rating {
    if !signals.is_correct {
        return Rating::Again;
    }
    if !config.enabled {
        return Rating::Good;
    }
    if signals
        .typo_repaired_within_secs
        .is_some_and(|s| s.is_finite() && s >= 0.0 && s <= config.typo_repair_max_secs)
    {
        return Rating::Hard;
    }
    if signals
        .z_rt
        .is_some_and(|z| z.is_finite() && z < config.easy_fast_z_rt_max)
    {
        return Rating::Easy;
    }
    Rating::Good
}

/// One unaided observation paired with behavioral latency/typo signals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignaledReviewObservation {
    pub base: ReviewObservation,
    pub signals: GradedAttemptSignals,
}

/// Result of comparing binary (`Again`/`Good`) vs latency/typo-gated (`Hard`/`Easy`)
/// ratings on chronological holdout folds (`R8-ABL-13`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardEasyAblationReport {
    pub fixture_kind: FixtureKind,
    pub contains_human_efficacy_claim: bool,
    pub model_version: u8,
    pub n_splits: usize,
    pub hard_count: usize,
    pub easy_count: usize,
    pub binary_holdout_log_loss: f64,
    pub graded_holdout_log_loss: f64,
    /// `binary_holdout_log_loss - graded_holdout_log_loss` (positive = graded improves).
    pub log_loss_improvement: f64,
    pub min_required_improvement: f64,
    pub gate_passed: bool,
    pub recommended_enabled: bool,
}

/// Run the offline `Hard(2)` / `Easy(4)` holdout log-loss ablation gate.
pub fn run_hard_easy_ablation(
    observations: &[SignaledReviewObservation],
    version: ModelVersion,
    n_splits: usize,
    gate_config: &HardEasyGateConfig,
    fixture_kind: FixtureKind,
) -> Result<HardEasyAblationReport, ScheduleError> {
    let binary_cfg = HardEasyGateConfig {
        enabled: false,
        ..*gate_config
    };
    let graded_cfg = HardEasyGateConfig {
        enabled: true,
        ..*gate_config
    };

    let mut binary_obs = Vec::with_capacity(observations.len());
    let mut graded_obs = Vec::with_capacity(observations.len());
    let mut hard_count = 0_usize;
    let mut easy_count = 0_usize;

    for item in observations {
        let mut b = item.base.clone();
        b.rating = map_rating_with_hard_easy_gate(item.signals, &binary_cfg);
        binary_obs.push(b);

        let mut g = item.base.clone();
        g.rating = map_rating_with_hard_easy_gate(item.signals, &graded_cfg);
        if g.rating == Rating::Hard {
            hard_count += 1;
        } else if g.rating == Rating::Easy {
            easy_count += 1;
        }
        graded_obs.push(g);
    }

    let binary_ds = ChronologicalDataset::from_observations(&binary_obs)?;
    let graded_ds = ChronologicalDataset::from_observations(&graded_obs)?;

    let (model, version_u8) = match version {
        ModelVersion::Fsrs6 => (Fsrs6::default().inner_fsrs().clone(), 6_u8),
        ModelVersion::Fsrs7 => (Fsrs7::default().inner_fsrs().clone(), 7_u8),
    };

    let binary_ll = pooled_holdout_log_loss(&model, &binary_ds, n_splits)?;
    let graded_ll = pooled_holdout_log_loss(&model, &graded_ds, n_splits)?;
    let improvement = binary_ll - graded_ll;
    let gate_passed = improvement >= gate_config.min_log_loss_improvement;

    Ok(HardEasyAblationReport {
        fixture_kind,
        contains_human_efficacy_claim: false,
        model_version: version_u8,
        n_splits,
        hard_count,
        easy_count,
        binary_holdout_log_loss: binary_ll,
        graded_holdout_log_loss: graded_ll,
        log_loss_improvement: improvement,
        min_required_improvement: gate_config.min_log_loss_improvement,
        gate_passed,
        recommended_enabled: gate_passed,
    })
}

fn pooled_holdout_log_loss(
    model: &FSRS,
    dataset: &ChronologicalDataset,
    n_splits: usize,
) -> Result<f64, ScheduleError> {
    let folds = TimeSeriesSplit::split(dataset, n_splits)?;
    let mut preds = Vec::new();
    let mut meta: Vec<&PrefixMetadata> = Vec::new();
    for fold in &folds {
        let fold_preds = predict_fsrs_indices(
            model,
            dataset,
            &fold.test_indices,
            crate::eval::DEFAULT_FIRST_REVIEW_PRIOR_P,
        )?;
        preds.extend(fold_preds);
        meta.extend(fold.test_indices.iter().map(|&i| &dataset.metadata[i]));
    }
    Ok(compute_dual_metrics(&preds, &meta)?.unweighted.log_loss)
}
