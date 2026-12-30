use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    ClockTick, DEFAULT_T_MIN_SAME_DAY_SECS, LpMacroKind, SECONDS_PER_DAY, ScheduleError, Scheduler,
    SchedulerState,
};

const SEVEN_DAYS_SECS: i64 = 7 * 86_400;
const DEFICIT_EPS: f64 = 1e-12;

/// Piecewise-linear debt-forecast damping thresholds (`srs-scheduler.md` §4.1, `[prov]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebtDampingConfig {
    pub min_weekly_budget_min: f64,
    pub rho_warn: f64,
    pub rho_stop: f64,
    pub lambda_warn: f64,
    pub lambda_stop: f64,
}

impl Default for DebtDampingConfig {
    fn default() -> Self {
        Self {
            min_weekly_budget_min: 35.0,
            rho_warn: 0.55,
            rho_stop: 0.80,
            lambda_warn: 0.18,
            lambda_stop: 0.30,
        }
    }
}

impl DebtDampingConfig {
    /// Validate monotonic damping thresholds and positive budget floor.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        let valid = self.min_weekly_budget_min.is_finite()
            && self.min_weekly_budget_min > 0.0
            && self.rho_warn.is_finite()
            && self.rho_stop.is_finite()
            && self.rho_warn < self.rho_stop
            && self.lambda_warn.is_finite()
            && self.lambda_stop.is_finite()
            && self.lambda_warn < self.lambda_stop;
        if valid {
            Ok(())
        } else {
            Err(ScheduleError::InvalidConfig {
                reason: "debt damping thresholds must be finite with warn < stop and budget > 0"
                    .to_string(),
            })
        }
    }

    /// Evaluate `D_7 / B_7`, `f_debt`, `f_lapse`, `m_damp`, and `n_new_cap`.
    pub fn evaluate(&self, budget: &DebtBudget) -> DebtDamping {
        let daily = finite_non_neg(budget.daily_budget_min);
        let projected_debt_min = finite_non_neg(budget.projected_7d_debt_min);
        let lapse_rate = finite_non_neg(budget.recent_lapse_rate);

        let weekly_budget_min = (7.0 * daily).max(self.min_weekly_budget_min);
        let rho = projected_debt_min / weekly_budget_min;

        let f_debt = ((self.rho_stop - rho) / (self.rho_stop - self.rho_warn)).clamp(0.0, 1.0);
        let f_lapse = ((self.lambda_stop - lapse_rate) / (self.lambda_stop - self.lambda_warn))
            .clamp(0.0, 1.0);
        let damping_multiplier = f_debt * f_lapse;
        let new_base = budget
            .new_base_override
            .unwrap_or_else(|| default_new_base(daily));
        let new_cap = ((damping_multiplier * f64::from(new_base)) + DEFICIT_EPS).floor() as u32;

        DebtDamping {
            weekly_budget_min,
            rho,
            f_debt,
            f_lapse,
            damping_multiplier,
            new_base,
            new_cap,
            backlog_recovery: rho > 1.0,
        }
    }
}

/// Default base daily new-LP allowance from `srs-scheduler.md` §4.1 (`[prov]`).
pub fn default_new_base(daily_budget_min: f64) -> u32 {
    let raw = (finite_non_neg(daily_budget_min) / 3.5).floor() as i64 + 1;
    raw.clamp(2, 10) as u32
}

/// Inputs to the 7-day debt-forecast damping formula (`srs-scheduler.md` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebtBudget {
    pub projected_7d_debt_min: f64,
    pub daily_budget_min: f64,
    pub recent_lapse_rate: f64,
    /// Optional explicit learner-chosen base ceiling overriding `default_new_base`.
    pub new_base_override: Option<u32>,
}

/// Evaluated debt-forecast damping factors and resulting daily new-LP cap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebtDamping {
    pub weekly_budget_min: f64,
    pub rho: f64,
    pub f_debt: f64,
    pub f_lapse: f64,
    pub damping_multiplier: f64,
    pub new_base: u32,
    pub new_cap: u32,
    pub backlog_recovery: bool,
}

/// One active LP contribution to `D_7` (`srs-scheduler.md` §4.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DueDebtItem<'a> {
    pub state: &'a SchedulerState,
    pub last_review_at: ClockTick,
    pub due_at: ClockTick,
    pub expected_active_secs: f64,
}

/// Compute projected 7-day review debt `D_7` in active minutes (`srs-scheduler.md` §4.1).
pub fn project_7d_debt_minutes<S: Scheduler + ?Sized>(
    scheduler: &S,
    items: &[DueDebtItem<'_>],
    now: ClockTick,
    lapse_cost_multiplier: f64,
) -> Result<f64, ScheduleError> {
    project_7d_debt_minutes_iter(scheduler, items.iter().copied(), now, lapse_cost_multiplier)
}

/// Iterator variant of [`project_7d_debt_minutes`] avoiding temporary `Vec` allocation.
pub fn project_7d_debt_minutes_iter<'a, S, I>(
    scheduler: &S,
    items: I,
    now: ClockTick,
    lapse_cost_multiplier: f64,
) -> Result<f64, ScheduleError>
where
    S: Scheduler + ?Sized,
    I: IntoIterator<Item = DueDebtItem<'a>>,
{
    let horizon = now.add_secs(SEVEN_DAYS_SECS);
    let c_lapse = finite_non_neg(lapse_cost_multiplier);
    let mut total_min = 0.0_f64;

    for item in items {
        if item.due_at > horizon {
            continue;
        }
        let eval_at = item.due_at.max(now);
        let dt_days = eval_at.elapsed_days_since(item.last_review_at);
        let r = f64::from(scheduler.current_retrievability(item.state, dt_days)?).clamp(0.0, 1.0);
        let secs = finite_non_neg(item.expected_active_secs);
        total_min += (secs / 60.0) * (1.0 + (1.0 - r) * c_lapse);
    }

    Ok(total_min)
}

/// Persistent deficit-round-robin cursor for safe-slot tail fairness (`srs-scheduler.md` §6.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TailFairnessCursor {
    pub deficit: f64,
    pub last_kind: Option<LpMacroKind>,
}

impl TailFairnessCursor {
    pub const fn new() -> Self {
        Self {
            deficit: 0.0,
            last_kind: None,
        }
    }

    /// Preferred macro-kind for the next reserved tail pick (alternates `G` / `V`).
    pub const fn next_preferred_kind(&self) -> LpMacroKind {
        match self.last_kind {
            Some(prev) => prev.opposite(),
            None => LpMacroKind::Grammar,
        }
    }
}

/// Configuration for Option C steady-state hybrid new-LP overflow (`srs-scheduler.md` §4.1 / §7.1, `[prov]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridOverflowConfig {
    /// Enable Option C auto-overflow when `EarlyConsolidation` would otherwise fire.
    pub enabled: bool,
    /// Soft 7-day projected debt ratio ceiling (`rho < soft_rho_limit`, `0.70 [prov]`).
    pub soft_rho_limit: f64,
    /// Batch increment for auto-admitted overflow steps (`3 [prov]`).
    pub batch_size: u32,
    /// Hard daily auto-admission ceiling (`15 [prov]`); manual boosts above this still apply.
    pub hard_daily_cap: u32,
}

impl Default for HybridOverflowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            soft_rho_limit: 0.70,
            batch_size: 3,
            hard_daily_cap: 15,
        }
    }
}

impl HybridOverflowConfig {
    /// Strict non-overflow policy (`EarlyConsolidation` fires immediately at `damping.new_cap`).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            soft_rho_limit: 0.70,
            batch_size: 3,
            hard_daily_cap: 15,
        }
    }

    pub fn validate(&self) -> Result<(), ScheduleError> {
        if !self.soft_rho_limit.is_finite() || self.soft_rho_limit < 0.0 {
            return Err(ScheduleError::InvalidConfig {
                reason: format!(
                    "hybrid_overflow.soft_rho_limit must be finite and >= 0, got {}",
                    self.soft_rho_limit
                ),
            });
        }
        Ok(())
    }
}

/// Configuration for the minimal deterministic action selector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SelectorConfig {
    pub t_min_same_day_secs: i64,
    pub debt: DebtDampingConfig,
    /// Fraction of admitted new-LP slots reserved for tail LPs (`0.10 [prov]`).
    pub tail_quota: f64,
    /// Smooth aging weight for non-reserved new-LP utility (`0.50 [prov]`).
    pub new_age_alpha: f64,
    /// Maximum retrievability for standard `EarlyConsolidation` (`0.98 [prov]`).
    pub early_consolidation_max_r: f32,
    /// Minimum elapsed seconds before voluntary refresh updates SRS (`6 h [prov]`).
    pub voluntary_refresh_min_srs_secs: i64,
    /// Recoverability threshold in backlog triage (`0.25 [prov]`).
    pub recoverable_min_r: f32,
    /// Option C steady-state hybrid overflow policy (`C_soft70_cap15`, batch `3`).
    #[serde(default)]
    pub hybrid_overflow: HybridOverflowConfig,
}

impl Default for SelectorConfig {
    fn default() -> Self {
        Self {
            t_min_same_day_secs: DEFAULT_T_MIN_SAME_DAY_SECS,
            debt: DebtDampingConfig::default(),
            tail_quota: 0.10,
            new_age_alpha: 0.50,
            early_consolidation_max_r: 0.98,
            voluntary_refresh_min_srs_secs: 6 * 3_600,
            recoverable_min_r: 0.25,
            hybrid_overflow: HybridOverflowConfig::default(),
        }
    }
}

impl SelectorConfig {
    pub fn validate(&self) -> Result<(), ScheduleError> {
        self.debt.validate()?;
        self.hybrid_overflow.validate()?;
        if self.t_min_same_day_secs < 0 {
            return Err(ScheduleError::InvalidCooldown {
                seconds: self.t_min_same_day_secs,
            });
        }
        if !self.tail_quota.is_finite() || !(0.0..=1.0).contains(&self.tail_quota) {
            return Err(ScheduleError::InvalidConfig {
                reason: format!("tail_quota must be in [0, 1], got {}", self.tail_quota),
            });
        }
        if !self.new_age_alpha.is_finite() || self.new_age_alpha < 0.0 {
            return Err(ScheduleError::InvalidConfig {
                reason: format!(
                    "new_age_alpha must be finite and >= 0, got {}",
                    self.new_age_alpha
                ),
            });
        }
        if self.voluntary_refresh_min_srs_secs < 0 {
            return Err(ScheduleError::InvalidConfig {
                reason: "voluntary_refresh_min_srs_secs must be >= 0".to_string(),
            });
        }
        Ok(())
    }

    /// Returns `true` when Option C hybrid overflow is permitted to admit a batch beyond `damping.new_cap`.
    pub fn can_auto_overflow(&self, damping: &DebtDamping, new_introduced_today: u32) -> bool {
        self.hybrid_overflow.enabled
            && self.hybrid_overflow.batch_size > 0
            && damping.new_cap > 0
            && damping.new_base > 0
            && damping.f_lapse > 0.0
            && damping.rho < self.hybrid_overflow.soft_rho_limit
            && new_introduced_today < self.hybrid_overflow.hard_daily_cap
    }

    /// Effective daily new-LP cap accounting for Option C (`C_soft70_cap15`, batch `3`)
    /// and upward manual boosts above `hard_daily_cap`.
    pub fn effective_daily_new_cap(&self, damping: &DebtDamping, new_introduced_today: u32) -> u32 {
        let base_cap = damping.new_cap;
        if !self.hybrid_overflow.enabled || base_cap == 0 {
            return base_cap;
        }
        if new_introduced_today < base_cap {
            return base_cap;
        }
        if self.can_auto_overflow(damping, new_introduced_today) {
            let batch = self.hybrid_overflow.batch_size;
            let step = (new_introduced_today - base_cap) / batch + 1;
            return base_cap
                .saturating_add(step.saturating_mul(batch))
                .min(self.hybrid_overflow.hard_daily_cap);
        }
        base_cap.max(new_introduced_today.min(self.hybrid_overflow.hard_daily_cap))
    }

    /// Effective daily new-LP cap when `EarlyConsolidation` was selected (for example when
    /// `rho >= soft_rho_limit`, `new_introduced_today >= hard_daily_cap`, or no new LPs exist).
    pub fn effective_daily_new_cap_at_consolidation(
        &self,
        damping: &DebtDamping,
        new_introduced_today: u32,
    ) -> u32 {
        let base_cap = damping.new_cap;
        if !self.hybrid_overflow.enabled || base_cap == 0 {
            return base_cap;
        }
        base_cap.max(new_introduced_today.min(self.hybrid_overflow.hard_daily_cap))
    }
}

/// Active (already-introduced) LP input for action selection.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveLp {
    pub lp_id: String,
    pub state: SchedulerState,
    pub last_review_at: ClockTick,
    pub raw_due_at: ClockTick,
    pub next_eligible_at: ClockTick,
    pub utility: f64,
}

/// Unlocked, sentence-supplied, unintroduced LP candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateNewLp {
    pub lp_id: String,
    pub macro_kind: LpMacroKind,
    pub utility: f64,
    pub is_tail: bool,
    pub unlocked_at: ClockTick,
}

/// Input snapshot to [`select_action`].
#[derive(Debug, Clone, PartialEq)]
pub struct SelectionInput<'a> {
    pub now: ClockTick,
    pub approved_content_count: usize,
    pub active_lps: &'a [ActiveLp],
    pub eligible_new_lps: &'a [CandidateNewLp],
    pub debt_budget: DebtBudget,
    pub new_introduced_today: u32,
    pub tail_cursor: TailFairnessCursor,
}

/// Reason an `EarlyConsolidation` fallback turn was emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsolidationReason {
    LowRetrievability,
    VoluntaryRefresh,
    CooldownRefresh,
    ExposureOnlyWhilePaused,
}

/// Reason `DeploymentMisconfigured` was emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MisconfigurationReason {
    ZeroApprovedContent,
    NoActiveOrCandidateLps,
}

/// Next scheduled turn emitted by [`select_action`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ScheduledAction {
    DueReview {
        lp_id: String,
        backlog_recovery: bool,
        stop_cue: bool,
    },
    IntroduceNew {
        lp_id: String,
        macro_kind: LpMacroKind,
        is_tail: bool,
        tail_reserved: bool,
        stop_cue: bool,
    },
    EarlyConsolidation {
        lp_id: String,
        reason: ConsolidationReason,
        cooldown_active: bool,
        srs_update_eligible: bool,
        stop_cue: bool,
    },
    DeploymentMisconfigured {
        reason: MisconfigurationReason,
    },
}

/// Pure output of [`select_action`], including the updated tail cursor and damping state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionResult {
    pub action: ScheduledAction,
    pub next_cursor: TailFairnessCursor,
    pub damping: DebtDamping,
    /// Effective daily new-LP cap after Option C hybrid overflow (equals `damping.new_cap` when
    /// overflow is disabled or paused).
    pub effective_new_cap: u32,
    /// True when Option C hybrid overflow admitted this `IntroduceNew` turn past `damping.new_cap`.
    pub auto_overflow_active: bool,
}

/// Deterministically select the next action without reading any wall clock or
/// depending on input slice ordering.
///
/// Order of precedence (`srs-scheduler.md` §4–§7):
/// - `DeploymentMisconfigured` when `approved_content_count == 0` (or when no
///   active or candidate LPs exist to schedule).
/// - `DueReview` for overdue/due active LPs past `t_min_same_day` cooldown.
/// - `IntroduceNew` (at most 1 LP) when `new_introduced_today < effective_new_cap`
///   (where Option C advances `effective_new_cap` in batches of `3` up to `15` while
///   `rho < 0.70`, `new_base > 0`, and `f_lapse > 0`), applying safe-slot
///   deficit-round-robin tail fairness with `G`/`V` alternation.
/// - `EarlyConsolidation` no-idle fallback (with `stop_cue = true`).
pub fn select_action<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    input: &SelectionInput<'_>,
) -> Result<SelectionResult, ScheduleError> {
    select_action_inner(scheduler, config, input, None)
}

/// Variant of [`select_action`] that uses `tie_ranks` (smaller rank wins) as the final
/// deterministic tie-breaker before lexicographical `lp_id` ordering when utility and
/// unlock/due timestamps tie.
pub fn select_action_with_tie_ranks<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    input: &SelectionInput<'_>,
    tie_ranks: &BTreeMap<String, usize>,
) -> Result<SelectionResult, ScheduleError> {
    select_action_inner(scheduler, config, input, Some(tie_ranks))
}

fn cmp_tie_rank_asc(tie_ranks: Option<&BTreeMap<String, usize>>, a: &str, b: &str) -> Ordering {
    match tie_ranks {
        Some(ranks) => {
            let ra = ranks.get(a).copied().unwrap_or(usize::MAX);
            let rb = ranks.get(b).copied().unwrap_or(usize::MAX);
            ra.cmp(&rb)
        }
        None => Ordering::Equal,
    }
}

fn select_action_inner<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    input: &SelectionInput<'_>,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> Result<SelectionResult, ScheduleError> {
    config.validate()?;
    let damping = config.debt.evaluate(&input.debt_budget);
    let cursor = sanitize_cursor(input.tail_cursor);
    let effective_new_cap = config.effective_daily_new_cap(&damping, input.new_introduced_today);

    if input.approved_content_count == 0 {
        return Ok(SelectionResult {
            action: ScheduledAction::DeploymentMisconfigured {
                reason: MisconfigurationReason::ZeroApprovedContent,
            },
            next_cursor: cursor,
            damping,
            effective_new_cap,
            auto_overflow_active: false,
        });
    }

    if input.active_lps.is_empty() && input.eligible_new_lps.is_empty() {
        return Ok(SelectionResult {
            action: ScheduledAction::DeploymentMisconfigured {
                reason: MisconfigurationReason::NoActiveOrCandidateLps,
            },
            next_cursor: cursor,
            damping,
            effective_new_cap,
            auto_overflow_active: false,
        });
    }

    if let Some(due_lp_id) = pick_due_review(
        scheduler,
        config,
        input,
        damping.backlog_recovery,
        tie_ranks,
    )? {
        return Ok(SelectionResult {
            action: ScheduledAction::DueReview {
                lp_id: due_lp_id,
                backlog_recovery: damping.backlog_recovery,
                stop_cue: false,
            },
            next_cursor: cursor,
            damping,
            effective_new_cap,
            auto_overflow_active: false,
        });
    }

    if input.new_introduced_today < effective_new_cap && !input.eligible_new_lps.is_empty() {
        let auto_overflow_active = input.new_introduced_today >= damping.new_cap;
        let (action, next_cursor) = pick_introduce_new(config, input, cursor, tie_ranks);
        return Ok(SelectionResult {
            action,
            next_cursor,
            damping,
            effective_new_cap,
            auto_overflow_active,
        });
    }

    let consolidation_cap =
        config.effective_daily_new_cap_at_consolidation(&damping, input.new_introduced_today);
    let fallback = pick_early_consolidation(scheduler, config, input, tie_ranks)?;
    Ok(SelectionResult {
        action: fallback,
        next_cursor: cursor,
        damping,
        effective_new_cap: consolidation_cap,
        auto_overflow_active: false,
    })
}

fn pick_due_review<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    input: &SelectionInput<'_>,
    backlog_recovery: bool,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> Result<Option<String>, ScheduleError> {
    struct ScoredDue<'a> {
        lp_id: &'a str,
        recoverable: bool,
        priority: f64,
        raw_due_at: ClockTick,
    }

    let mut eligible = Vec::new();
    for lp in input.active_lps {
        let elapsed_secs = input.now.elapsed_secs_since(lp.last_review_at);
        let due_now = input.now >= lp.raw_due_at;
        let cooldown_ok =
            input.now >= lp.next_eligible_at && elapsed_secs >= config.t_min_same_day_secs;
        if !(due_now && cooldown_ok) {
            continue;
        }
        let dt_days = input.now.elapsed_days_since(lp.last_review_at);
        let r_now = scheduler.current_retrievability(&lp.state, dt_days)?;
        let overdue_days = input.now.elapsed_secs_since(lp.raw_due_at) as f64 / SECONDS_PER_DAY;
        let age_boost = if overdue_days > 7.0 {
            (1.0 + 0.1 * (overdue_days - 7.0)).min(5.0)
        } else {
            1.0
        };
        let utility = finite_non_neg(lp.utility);
        let priority = if backlog_recovery {
            utility * age_boost * f64::from(r_now).clamp(0.0, 1.0)
        } else {
            utility * age_boost
        };
        eligible.push(ScoredDue {
            lp_id: &lp.lp_id,
            recoverable: !backlog_recovery || r_now >= config.recoverable_min_r,
            priority,
            raw_due_at: lp.raw_due_at,
        });
    }

    eligible.sort_by(|a, b| {
        b.recoverable
            .cmp(&a.recoverable)
            .then_with(|| b.priority.total_cmp(&a.priority))
            .then_with(|| a.raw_due_at.cmp(&b.raw_due_at))
            .then_with(|| cmp_tie_rank_asc(tie_ranks, a.lp_id, b.lp_id))
            .then_with(|| a.lp_id.cmp(b.lp_id))
    });

    Ok(eligible.first().map(|item| item.lp_id.to_string()))
}

fn pick_introduce_new(
    config: &SelectorConfig,
    input: &SelectionInput<'_>,
    mut cursor: TailFairnessCursor,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> (ScheduledAction, TailFairnessCursor) {
    cursor.deficit += config.tail_quota;

    let tail_candidates: Vec<&CandidateNewLp> = input
        .eligible_new_lps
        .iter()
        .filter(|c| c.is_tail)
        .collect();

    if cursor.deficit + DEFICIT_EPS >= 1.0 && !tail_candidates.is_empty() {
        let preferred = cursor.next_preferred_kind();
        let has_preferred = tail_candidates.iter().any(|c| c.macro_kind == preferred);
        let target_kind = if has_preferred {
            preferred
        } else {
            preferred.opposite()
        };

        let chosen = tail_candidates
            .into_iter()
            .filter(|c| c.macro_kind == target_kind)
            .min_by(|a, b| {
                a.unlocked_at
                    .cmp(&b.unlocked_at)
                    .then_with(|| cmp_tie_rank_asc(tie_ranks, &a.lp_id, &b.lp_id))
                    .then_with(|| a.lp_id.cmp(&b.lp_id))
            })
            .expect("non-empty tail pool contains at least one candidate");

        cursor.deficit = (cursor.deficit - 1.0).max(0.0);
        cursor.last_kind = Some(chosen.macro_kind);

        return (
            ScheduledAction::IntroduceNew {
                lp_id: chosen.lp_id.clone(),
                macro_kind: chosen.macro_kind,
                is_tail: true,
                tail_reserved: true,
                stop_cue: false,
            },
            cursor,
        );
    }

    if tail_candidates.is_empty() && cursor.deficit > 1.0 {
        cursor.deficit = 1.0;
    }

    let chosen = input
        .eligible_new_lps
        .iter()
        .max_by(|a, b| cmp_regular_new(a, b, input.now, config.new_age_alpha, tie_ranks))
        .expect("caller ensured eligible_new_lps is non-empty");

    if chosen.is_tail {
        cursor.deficit = (cursor.deficit - 1.0).max(0.0);
        cursor.last_kind = Some(chosen.macro_kind);
    }

    (
        ScheduledAction::IntroduceNew {
            lp_id: chosen.lp_id.clone(),
            macro_kind: chosen.macro_kind,
            is_tail: chosen.is_tail,
            tail_reserved: false,
            stop_cue: false,
        },
        cursor,
    )
}

fn cmp_regular_new(
    a: &CandidateNewLp,
    b: &CandidateNewLp,
    now: ClockTick,
    age_alpha: f64,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> Ordering {
    let score_a = aged_new_utility(a, now, age_alpha);
    let score_b = aged_new_utility(b, now, age_alpha);
    score_a
        .total_cmp(&score_b)
        .then_with(|| b.unlocked_at.cmp(&a.unlocked_at))
        .then_with(|| cmp_tie_rank_asc(tie_ranks, &b.lp_id, &a.lp_id))
        .then_with(|| b.lp_id.cmp(&a.lp_id))
}

fn aged_new_utility(candidate: &CandidateNewLp, now: ClockTick, age_alpha: f64) -> f64 {
    let wait_days = now.elapsed_secs_since(candidate.unlocked_at) as f64 / SECONDS_PER_DAY;
    let multiplier = 1.0 + age_alpha * (wait_days / 30.0).min(4.0);
    finite_non_neg(candidate.utility) * multiplier
}

fn pick_early_consolidation<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    input: &SelectionInput<'_>,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> Result<ScheduledAction, ScheduleError> {
    if input.active_lps.is_empty() {
        let chosen = input
            .eligible_new_lps
            .iter()
            .min_by(|a, b| {
                a.unlocked_at
                    .cmp(&b.unlocked_at)
                    .then_with(|| cmp_tie_rank_asc(tie_ranks, &a.lp_id, &b.lp_id))
                    .then_with(|| a.lp_id.cmp(&b.lp_id))
            })
            .expect("caller ensured at least one active or candidate LP");
        return Ok(ScheduledAction::EarlyConsolidation {
            lp_id: chosen.lp_id.clone(),
            reason: ConsolidationReason::ExposureOnlyWhilePaused,
            cooldown_active: false,
            srs_update_eligible: false,
            stop_cue: true,
        });
    }

    struct ScoredActive<'a> {
        lp_id: &'a str,
        elapsed_secs: i64,
        cooldown_active: bool,
        below_max_r: bool,
        s90: f32,
        r_now: f32,
        last_review_at: ClockTick,
    }

    let mut scored = Vec::with_capacity(input.active_lps.len());
    for lp in input.active_lps {
        let elapsed_secs = input.now.elapsed_secs_since(lp.last_review_at);
        let dt_days = input.now.elapsed_days_since(lp.last_review_at);
        let s90 = scheduler.s90(&lp.state)?;
        let r_now = scheduler.current_retrievability(&lp.state, dt_days)?;
        let cooldown_active = elapsed_secs < config.t_min_same_day_secs;
        scored.push(ScoredActive {
            lp_id: &lp.lp_id,
            elapsed_secs,
            cooldown_active,
            below_max_r: r_now < config.early_consolidation_max_r,
            s90,
            r_now,
            last_review_at: lp.last_review_at,
        });
    }

    scored.sort_by(|a, b| {
        a.cooldown_active.cmp(&b.cooldown_active).then_with(|| {
            if a.cooldown_active {
                // Inside cooldown, pick the oldest-reviewed LP to maximize spacing.
                a.last_review_at
                    .cmp(&b.last_review_at)
                    .then_with(|| cmp_tie_rank_asc(tie_ranks, a.lp_id, b.lp_id))
                    .then_with(|| a.lp_id.cmp(b.lp_id))
            } else {
                b.below_max_r
                    .cmp(&a.below_max_r)
                    .then_with(|| a.s90.total_cmp(&b.s90))
                    .then_with(|| a.r_now.total_cmp(&b.r_now))
                    .then_with(|| a.last_review_at.cmp(&b.last_review_at))
                    .then_with(|| cmp_tie_rank_asc(tie_ranks, a.lp_id, b.lp_id))
                    .then_with(|| a.lp_id.cmp(b.lp_id))
            }
        })
    });

    let chosen = &scored[0];
    let (reason, srs_update_eligible) = if chosen.cooldown_active {
        (ConsolidationReason::CooldownRefresh, false)
    } else if chosen.below_max_r {
        (ConsolidationReason::LowRetrievability, true)
    } else {
        (
            ConsolidationReason::VoluntaryRefresh,
            chosen.elapsed_secs >= config.voluntary_refresh_min_srs_secs,
        )
    };

    Ok(ScheduledAction::EarlyConsolidation {
        lp_id: chosen.lp_id.to_string(),
        reason,
        cooldown_active: chosen.cooldown_active,
        srs_update_eligible,
        stop_cue: true,
    })
}

fn sanitize_cursor(cursor: TailFairnessCursor) -> TailFairnessCursor {
    TailFairnessCursor {
        deficit: finite_non_neg(cursor.deficit),
        last_kind: cursor.last_kind,
    }
}

fn finite_non_neg(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ControlExpanding, ExpandingState, Rating};

    #[test]
    fn default_new_base_clamps_to_spec_bounds() {
        assert_eq!(default_new_base(0.0), 2);
        assert_eq!(default_new_base(15.0), 5);
        assert_eq!(default_new_base(20.0), 6);
        assert_eq!(default_new_base(100.0), 10);
    }

    #[test]
    fn tail_deficit_clamps_to_one_when_tail_pool_empty() {
        let ctrl = ControlExpanding::new();
        let cfg = SelectorConfig::default();
        let t0 = ClockTick::from_secs(0);
        let head_only = [CandidateNewLp {
            lp_id: "sym.head.only".to_string(),
            macro_kind: LpMacroKind::Grammar,
            utility: 5.0,
            is_tail: false,
            unlocked_at: t0,
        }];
        let res = select_action(
            &ctrl,
            &cfg,
            &SelectionInput {
                now: t0,
                approved_content_count: 1,
                active_lps: &[],
                eligible_new_lps: &head_only,
                debt_budget: DebtBudget {
                    projected_7d_debt_min: 0.0,
                    daily_budget_min: 15.0,
                    recent_lapse_rate: 0.05,
                    new_base_override: Some(5),
                },
                new_introduced_today: 0,
                tail_cursor: TailFairnessCursor {
                    deficit: 0.95,
                    last_kind: None,
                },
            },
        )
        .unwrap();
        assert_eq!(res.next_cursor.deficit, 1.0);
        assert!(matches!(
            res.action,
            ScheduledAction::IntroduceNew {
                tail_reserved: false,
                ..
            }
        ));
    }

    #[test]
    fn backlog_recovery_prioritizes_recoverable_lp_over_deeply_forgotten() {
        let ctrl = ControlExpanding::new();
        let cfg = SelectorConfig::default();
        let t0 = ClockTick::from_secs(0);
        // Box 0 ladder = 1 d: R(100 d) = 0.9^100 << 0.25 (unrecoverable).
        // Box 7 ladder = 365 d: R(400 d) = 0.9^(400/365) ~ 0.89 (recoverable).
        let now = t0.add_secs(400 * 86_400);
        let active = [
            ActiveLp {
                lp_id: "sym.lp.deep_lapse".to_string(),
                state: SchedulerState::ControlExpanding(ExpandingState {
                    box_index: 0,
                    last_was_lapse: false,
                }),
                last_review_at: t0.add_secs(300 * 86_400),
                raw_due_at: t0.add_secs(301 * 86_400),
                next_eligible_at: t0.add_secs(301 * 86_400),
                utility: 10.0,
            },
            ActiveLp {
                lp_id: "sym.lp.recoverable".to_string(),
                state: SchedulerState::ControlExpanding(ExpandingState {
                    box_index: 7,
                    last_was_lapse: false,
                }),
                last_review_at: t0,
                raw_due_at: t0.add_secs(365 * 86_400),
                next_eligible_at: t0.add_secs(365 * 86_400),
                utility: 1.0,
            },
        ];
        let res = select_action(
            &ctrl,
            &cfg,
            &SelectionInput {
                now,
                approved_content_count: 2,
                active_lps: &active,
                eligible_new_lps: &[],
                debt_budget: DebtBudget {
                    projected_7d_debt_min: 180.0,
                    daily_budget_min: 15.0,
                    recent_lapse_rate: 0.20,
                    new_base_override: Some(5),
                },
                new_introduced_today: 0,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(
            res.action,
            ScheduledAction::DueReview {
                lp_id: "sym.lp.recoverable".to_string(),
                backlog_recovery: true,
                stop_cue: false,
            }
        );
    }

    #[test]
    fn paused_with_no_active_falls_back_to_exposure_only_and_empty_both_is_misconfigured() {
        let ctrl = ControlExpanding::new();
        let cfg = SelectorConfig::default();
        let t0 = ClockTick::from_secs(0);
        let paused = DebtBudget {
            projected_7d_debt_min: 100.0,
            daily_budget_min: 10.0,
            recent_lapse_rate: 0.35,
            new_base_override: Some(4),
        };
        let cands = [CandidateNewLp {
            lp_id: "sym.lp.new".to_string(),
            macro_kind: LpMacroKind::Vocabulary,
            utility: 1.0,
            is_tail: false,
            unlocked_at: t0,
        }];
        let exp = select_action(
            &ctrl,
            &cfg,
            &SelectionInput {
                now: t0,
                approved_content_count: 1,
                active_lps: &[],
                eligible_new_lps: &cands,
                debt_budget: paused,
                new_introduced_today: 0,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(
            exp.action,
            ScheduledAction::EarlyConsolidation {
                lp_id: "sym.lp.new".to_string(),
                reason: ConsolidationReason::ExposureOnlyWhilePaused,
                cooldown_active: false,
                srs_update_eligible: false,
                stop_cue: true,
            }
        );

        let empty = select_action(
            &ctrl,
            &cfg,
            &SelectionInput {
                now: t0,
                approved_content_count: 1,
                active_lps: &[],
                eligible_new_lps: &[],
                debt_budget: paused,
                new_introduced_today: 0,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(
            empty.action,
            ScheduledAction::DeploymentMisconfigured {
                reason: MisconfigurationReason::NoActiveOrCandidateLps,
            }
        );
    }

    #[test]
    fn hybrid_overflow_strict_disabled_vs_c_soft70_cap15_and_guards() {
        let ctrl = ControlExpanding::new();
        let t0 = ClockTick::from_secs(10_000);
        let init = ctrl.schedule(None, Rating::Good, 0.0, t0).unwrap();
        let active = [ActiveLp {
            lp_id: "sym.active.0".to_string(),
            state: init.state,
            last_review_at: t0,
            raw_due_at: init.raw_due_at,
            next_eligible_at: init.next_eligible_at,
            utility: 1.0,
        }];
        let cands = [CandidateNewLp {
            lp_id: "sym.new.1".to_string(),
            macro_kind: LpMacroKind::Grammar,
            utility: 1.0,
            is_tail: false,
            unlocked_at: t0,
        }];

        // Strict disabled mode stops at base cap 5.
        let strict_cfg = SelectorConfig {
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        };
        let healthy = DebtBudget {
            projected_7d_debt_min: 10.0,
            daily_budget_min: 15.0,
            recent_lapse_rate: 0.08,
            new_base_override: None,
        };
        let strict_res = select_action(
            &ctrl,
            &strict_cfg,
            &SelectionInput {
                now: t0.add_secs(300),
                approved_content_count: 10,
                active_lps: &active,
                eligible_new_lps: &cands,
                debt_budget: healthy,
                new_introduced_today: 5,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(strict_res.effective_new_cap, 5);
        assert!(!strict_res.auto_overflow_active);
        assert!(matches!(
            strict_res.action,
            ScheduledAction::EarlyConsolidation { stop_cue: true, .. }
        ));

        // Default C_soft70_cap15 advances 5 -> 8 -> 11 -> 14 -> 15 while rho < 0.70, then stops at 15.
        let default_cfg = SelectorConfig::default();
        let expected_caps = [
            (0_u32, 5_u32, false),
            (4, 5, false),
            (5, 8, true),
            (7, 8, true),
            (8, 11, true),
            (11, 14, true),
            (14, 15, true),
        ];
        for (introduced, expected_cap, expected_overflow) in expected_caps {
            let res = select_action(
                &ctrl,
                &default_cfg,
                &SelectionInput {
                    now: t0.add_secs(300),
                    approved_content_count: 20,
                    active_lps: &active,
                    eligible_new_lps: &cands,
                    debt_budget: healthy,
                    new_introduced_today: introduced,
                    tail_cursor: TailFairnessCursor::new(),
                },
            )
            .unwrap();
            assert_eq!(
                res.effective_new_cap, expected_cap,
                "introduced={introduced}"
            );
            assert_eq!(
                res.auto_overflow_active, expected_overflow,
                "introduced={introduced}"
            );
            assert!(
                matches!(res.action, ScheduledAction::IntroduceNew { .. }),
                "expected IntroduceNew at introduced={introduced}, got {:?}",
                res.action
            );
        }

        // At hard cap 15, EarlyConsolidation fires with stop_cue = true.
        let at_cap15 = select_action(
            &ctrl,
            &default_cfg,
            &SelectionInput {
                now: t0.add_secs(300),
                approved_content_count: 20,
                active_lps: &active,
                eligible_new_lps: &cands,
                debt_budget: healthy,
                new_introduced_today: 15,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(at_cap15.effective_new_cap, 15);
        assert!(!at_cap15.auto_overflow_active);
        assert!(matches!(
            at_cap15.action,
            ScheduledAction::EarlyConsolidation { stop_cue: true, .. }
        ));

        // Soft debt ceiling rho >= 0.70 halts auto-overflow cleanly before 15.
        let rho_70 = DebtBudget {
            projected_7d_debt_min: 73.5, // 73.5 / 105 = 0.70
            daily_budget_min: 15.0,
            recent_lapse_rate: 0.08,
            new_base_override: None,
        };
        let stopped_by_rho = select_action(
            &ctrl,
            &default_cfg,
            &SelectionInput {
                now: t0.add_secs(300),
                approved_content_count: 20,
                active_lps: &active,
                eligible_new_lps: &cands,
                debt_budget: rho_70,
                new_introduced_today: 8,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(stopped_by_rho.effective_new_cap, 8);
        assert!(!stopped_by_rho.auto_overflow_active);
        assert!(matches!(
            stopped_by_rho.action,
            ScheduledAction::EarlyConsolidation { stop_cue: true, .. }
        ));

        // Mode-disabled (new_base_override = Some(0)) keeps 0 new intros even when rho < 0.70.
        let mode_zero = DebtBudget {
            projected_7d_debt_min: 10.0,
            daily_budget_min: 15.0,
            recent_lapse_rate: 0.08,
            new_base_override: Some(0),
        };
        let res_mode_zero = select_action(
            &ctrl,
            &default_cfg,
            &SelectionInput {
                now: t0.add_secs(300),
                approved_content_count: 20,
                active_lps: &active,
                eligible_new_lps: &cands,
                debt_budget: mode_zero,
                new_introduced_today: 0,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(res_mode_zero.effective_new_cap, 0);
        assert!(matches!(
            res_mode_zero.action,
            ScheduledAction::EarlyConsolidation { stop_cue: true, .. }
        ));

        // Profile E safety: severe lapse spike (lambda >= 0.30, f_lapse == 0.0) keeps 0 new intros.
        let profile_e = DebtBudget {
            projected_7d_debt_min: 50.0,
            daily_budget_min: 30.0,
            recent_lapse_rate: 0.32,
            new_base_override: None,
        };
        let res_profile_e = select_action(
            &ctrl,
            &default_cfg,
            &SelectionInput {
                now: t0.add_secs(300),
                approved_content_count: 20,
                active_lps: &active,
                eligible_new_lps: &cands,
                debt_budget: profile_e,
                new_introduced_today: 0,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(res_profile_e.damping.f_lapse, 0.0);
        assert_eq!(res_profile_e.effective_new_cap, 0);
        assert!(matches!(
            res_profile_e.action,
            ScheduledAction::EarlyConsolidation { stop_cue: true, .. }
        ));

        // Manual upward boost beyond 15 (base 5 + 15 boost = 20) takes precedence above hard cap 15.
        let boosted_20 = DebtBudget {
            projected_7d_debt_min: 10.0,
            daily_budget_min: 15.0,
            recent_lapse_rate: 0.08,
            new_base_override: Some(20),
        };
        let res_boosted = select_action(
            &ctrl,
            &default_cfg,
            &SelectionInput {
                now: t0.add_secs(300),
                approved_content_count: 25,
                active_lps: &active,
                eligible_new_lps: &cands,
                debt_budget: boosted_20,
                new_introduced_today: 15,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .unwrap();
        assert_eq!(res_boosted.damping.new_cap, 20);
        assert_eq!(res_boosted.effective_new_cap, 20);
        assert!(!res_boosted.auto_overflow_active);
        assert!(matches!(
            res_boosted.action,
            ScheduledAction::IntroduceNew { .. }
        ));
    }
}
