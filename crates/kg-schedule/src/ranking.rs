//! Marginal utility-per-active-second sentence ranker (`docs/spec/srs-scheduler.md`
//! §5.1–§5.2, `R8-ABL-09`).
//!
//! Ranks constraint-valid candidate sentences by:
//!
//! `Score(s) = (DeltaU(s) + gamma_u * Unlock(s) - gamma_i * Interf(s) - gamma_c * DeltaCost(s)) / max(E[t_sec(s)], t_floor)`
//!
//! with deterministic tie-breaking:
//! `(Score desc, max_wait_age_secs desc, anchor_lp_id asc, sentence_id asc)`.
//!
//! Inside an explicit Tier-4 contrast drill (when at least one member of the
//! confusable pair has `>= 2` delayed `unaided_correct`s), `gamma_i` is set to `0.0`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{
    ClockTick, LpMacroKind, Rating, SECONDS_PER_DAY, ScheduleError, Scheduler, SchedulerState,
    TailFairnessCursor,
};

const DEFICIT_EPS: f64 = 1e-12;

/// Weights and defaults for the marginal utility-per-active-second ranker (`[prov]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RankingConfig {
    pub gamma_unlock: f64,
    pub gamma_interf: f64,
    pub gamma_cost: f64,
    pub horizon_days: f32,
    pub t_floor_secs: f64,
    pub p_init_new: f64,
    pub unlock_cap: f64,
    pub confusable_window_secs: i64,
    pub default_confusable_weight: f64,
    pub intro_overhead_secs: f64,
    pub new_lp_amortized_cost_min: f64,
    pub base_sec_per_mora: f64,
    pub base_sec_per_slot: f64,
    pub new_age_alpha: f64,
    pub min_contrast_delayed_correct: u32,
    pub tail_quota: f64,
}

impl Default for RankingConfig {
    fn default() -> Self {
        Self {
            gamma_unlock: 0.25,
            gamma_interf: 0.30,
            gamma_cost: 0.15,
            horizon_days: 30.0,
            t_floor_secs: 3.0,
            p_init_new: 0.70,
            unlock_cap: 2.0,
            confusable_window_secs: 48 * 3_600,
            default_confusable_weight: 0.35,
            intro_overhead_secs: 12.0,
            new_lp_amortized_cost_min: 0.35,
            base_sec_per_mora: 0.55,
            base_sec_per_slot: 2.5,
            new_age_alpha: 0.50,
            min_contrast_delayed_correct: 2,
            tail_quota: 0.10,
        }
    }
}

impl RankingConfig {
    pub fn validate(&self) -> Result<(), ScheduleError> {
        let valid = self.gamma_unlock.is_finite()
            && self.gamma_unlock >= 0.0
            && self.gamma_interf.is_finite()
            && self.gamma_interf >= 0.0
            && self.gamma_cost.is_finite()
            && self.gamma_cost >= 0.0
            && self.horizon_days.is_finite()
            && self.horizon_days > 0.0
            && self.t_floor_secs.is_finite()
            && self.t_floor_secs > 0.0
            && self.p_init_new.is_finite()
            && (0.0..=1.0).contains(&self.p_init_new)
            && self.unlock_cap.is_finite()
            && self.unlock_cap >= 0.0
            && self.confusable_window_secs >= 0
            && self.default_confusable_weight.is_finite()
            && (0.0..=1.0).contains(&self.default_confusable_weight)
            && self.intro_overhead_secs.is_finite()
            && self.intro_overhead_secs >= 0.0
            && self.new_age_alpha.is_finite()
            && self.new_age_alpha >= 0.0
            && self.tail_quota.is_finite()
            && (0.0..=1.0).contains(&self.tail_quota);
        if valid {
            Ok(())
        } else {
            Err(ScheduleError::InvalidConfig {
                reason: "ranking config parameters must be finite and within valid bounds"
                    .to_string(),
            })
        }
    }
}

/// Pre-computed component terms for one candidate sentence (`srs-scheduler.md` §5.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SentenceComponents {
    pub sentence_id: String,
    pub anchor_lp_id: String,
    pub delta_u: f64,
    pub unlock: f64,
    pub interf: f64,
    pub delta_cost_min: f64,
    pub expected_active_secs: f64,
    pub max_wait_age_secs: i64,
    /// When `true` (Tier-4 contrast drill), `gamma_i` is overridden to `0.0`.
    pub is_contrast_drill: bool,
    pub is_tail: bool,
    pub is_new_intro: bool,
    pub macro_kind: LpMacroKind,
    pub unlocked_at: ClockTick,
}

/// Scored and ranked candidate sentence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedSentence {
    pub sentence_id: String,
    pub anchor_lp_id: String,
    pub delta_u: f64,
    pub unlock: f64,
    pub interf: f64,
    pub effective_gamma_interf: f64,
    pub delta_cost_min: f64,
    pub numerator: f64,
    pub effective_secs: f64,
    pub score_per_sec: f64,
    pub equivalent_per_hour: f64,
    pub max_wait_age_secs: i64,
    pub is_tail: bool,
    pub is_new_intro: bool,
    pub macro_kind: LpMacroKind,
    pub unlocked_at: ClockTick,
}

/// One downstream dependent LP AND-bundle waiting on a probed LP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DependentBundle {
    pub dependent_lp_id: String,
    pub dependent_utility: f64,
    /// Number of unsatisfied members remaining in the AND-bundle (must be `>= 1`).
    pub remaining_in_bundle: usize,
}

/// Recency status of a confusable sibling LP for interference scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfusableStatus {
    New,
    Lapsed,
    Stable,
}

/// Directed confusable edge `lp -> sibling` with weight `w_ik in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfusableEdge {
    pub source_lp_id: String,
    pub sibling_lp_id: String,
    pub weight: f64,
}

/// Known state of a sibling LP for confusable interference checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfusableSiblingState {
    pub status: ConfusableStatus,
    pub last_seen_at: Option<ClockTick>,
    pub delayed_unaided_correct: u32,
}

/// One LP probed by a candidate sentence.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbedLpInput {
    pub lp_id: String,
    /// Frozen frequency/dispersion utility `u_freq` (excluding unlock value).
    pub u_freq: f64,
    /// `None` when the LP is brand new (not yet introduced).
    pub state: Option<SchedulerState>,
    pub last_review_at: Option<ClockTick>,
    pub is_missing_or_rusty_prereq: bool,
    pub dependents: Vec<DependentBundle>,
    pub wait_age_secs: i64,
    pub delayed_unaided_correct: u32,
}

/// Full structured candidate sentence whose components are computed via `Scheduler`.
#[derive(Debug, Clone, PartialEq)]
pub struct SentenceCandidate {
    pub sentence_id: String,
    pub anchor_lp_id: String,
    pub probed_lps: Vec<ProbedLpInput>,
    pub mora_count: usize,
    pub open_slot_count: usize,
    pub is_new_intro: bool,
    pub is_contrast_drill: bool,
    pub is_tail: bool,
    pub macro_kind: LpMacroKind,
    pub unlocked_at: ClockTick,
}

/// Estimate expected active seconds `E[t_sec(s)]` (`srs-scheduler.md` §5.1).
pub fn estimate_active_seconds(
    config: &RankingConfig,
    mora_count: usize,
    open_slot_count: usize,
    typing_speed_multiplier: f64,
    is_new_intro: bool,
) -> f64 {
    let mult = if typing_speed_multiplier.is_finite() {
        typing_speed_multiplier.clamp(0.5, 3.0)
    } else {
        1.0
    };
    let base = (mora_count as f64) * config.base_sec_per_mora
        + (open_slot_count as f64) * config.base_sec_per_slot;
    let intro = if is_new_intro {
        config.intro_overhead_secs
    } else {
        0.0
    };
    (base * mult + intro).max(config.t_floor_secs)
}

/// Compute `Unlock(i)` capped at `config.unlock_cap` (`2.0 [prov]`).
pub fn compute_unlock_bonus(config: &RankingConfig, probed_lps: &[ProbedLpInput]) -> f64 {
    let mut total = 0.0_f64;
    for lp in probed_lps {
        if !lp.is_missing_or_rusty_prereq {
            continue;
        }
        let mut lp_unlock = 0.0_f64;
        for dep in &lp.dependents {
            if dep.remaining_in_bundle == 0 || !dep.dependent_utility.is_finite() {
                continue;
            }
            let denom = (dep.remaining_in_bundle as f64).powi(2);
            lp_unlock += dep.dependent_utility.max(0.0) / denom;
        }
        total += lp_unlock.min(config.unlock_cap);
    }
    total.min(config.unlock_cap)
}

/// Compute `Interf(s)` across probed LPs and confusable edges (`srs-scheduler.md` §5.1).
pub fn compute_interference_penalty(
    config: &RankingConfig,
    probed_lp_ids: &BTreeSet<&str>,
    edges: &[ConfusableEdge],
    sibling_states: &BTreeMap<String, ConfusableSiblingState>,
    now: ClockTick,
) -> f64 {
    let mut total = 0.0_f64;
    for edge in edges {
        if !probed_lp_ids.contains(edge.source_lp_id.as_str()) {
            continue;
        }
        if edge.source_lp_id == edge.sibling_lp_id {
            continue;
        }
        let co_probed = probed_lp_ids.contains(edge.sibling_lp_id.as_str());
        let recently_fragile = sibling_states.get(&edge.sibling_lp_id).is_some_and(|st| {
            match (st.status, st.last_seen_at) {
                (ConfusableStatus::New | ConfusableStatus::Lapsed, Some(last)) => {
                    now.elapsed_secs_since(last) < config.confusable_window_secs
                }
                _ => false,
            }
        });
        if co_probed || recently_fragile {
            let w = if edge.weight.is_finite() {
                edge.weight.clamp(0.0, 1.0)
            } else {
                config.default_confusable_weight
            };
            total += w;
        }
    }
    total
}

/// Check whether a Tier-4 contrast drill is eligible to relax `gamma_i = 0.0`
/// (at least one member of a confusable pair has `>= 2` delayed `unaided_correct`s).
pub fn contrast_drill_eligible(
    config: &RankingConfig,
    probed_lps: &[ProbedLpInput],
    edges: &[ConfusableEdge],
    sibling_states: &BTreeMap<String, ConfusableSiblingState>,
) -> bool {
    let probed_map: BTreeMap<&str, u32> = probed_lps
        .iter()
        .map(|lp| (lp.lp_id.as_str(), lp.delayed_unaided_correct))
        .collect();
    for edge in edges {
        if let Some(&src_delayed) = probed_map.get(edge.source_lp_id.as_str()) {
            let sib_delayed = probed_map
                .get(edge.sibling_lp_id.as_str())
                .copied()
                .or_else(|| {
                    sibling_states
                        .get(&edge.sibling_lp_id)
                        .map(|s| s.delayed_unaided_correct)
                })
                .unwrap_or(0);
            if src_delayed >= config.min_contrast_delayed_correct
                || sib_delayed >= config.min_contrast_delayed_correct
            {
                return true;
            }
        }
    }
    false
}

/// Compute expected delayed utility gain `Delta U(s)` over `config.horizon_days`
/// and approximate marginal future review cost `Delta Cost(s)` (minutes).
pub fn compute_delta_u_and_cost<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &RankingConfig,
    probed_lps: &[ProbedLpInput],
    now: ClockTick,
) -> Result<(f64, f64), ScheduleError> {
    let h = config.horizon_days;
    let mut delta_u = 0.0_f64;
    let mut delta_cost = 0.0_f64;

    for lp in probed_lps {
        let u = if lp.u_freq.is_finite() {
            lp.u_freq.max(0.0)
        } else {
            0.0
        };
        let (p_now, r_skip, elapsed_days) = match (&lp.state, lp.last_review_at) {
            (Some(st), Some(last)) => {
                let dt = now.elapsed_days_since(last);
                let p = f64::from(scheduler.current_retrievability(st, dt)?).clamp(0.0, 1.0);
                let rs = f64::from(scheduler.current_retrievability(st, dt + h)?).clamp(0.0, 1.0);
                (p, rs, dt)
            }
            (Some(st), None) => {
                let p = f64::from(scheduler.current_retrievability(st, 0.0)?).clamp(0.0, 1.0);
                let rs = f64::from(scheduler.current_retrievability(st, h)?).clamp(0.0, 1.0);
                (p, rs, 0.0)
            }
            (None, _) => (config.p_init_new, 0.0, 0.0),
        };

        let out_good = scheduler.schedule(lp.state.as_ref(), Rating::Good, elapsed_days, now)?;
        let out_again = scheduler.schedule(lp.state.as_ref(), Rating::Again, elapsed_days, now)?;
        let r_h_good =
            f64::from(scheduler.current_retrievability(&out_good.state, h)?).clamp(0.0, 1.0);
        let r_h_again =
            f64::from(scheduler.current_retrievability(&out_again.state, h)?).clamp(0.0, 1.0);

        let expected_r_h = p_now * r_h_good + (1.0 - p_now) * r_h_again;
        delta_u += u * (expected_r_h - r_skip).max(0.0);

        if lp.state.is_none() {
            delta_cost += config.new_lp_amortized_cost_min.max(0.0);
        } else {
            let expected_ivl = (p_now * f64::from(out_good.interval_days.max(0.0))
                + (1.0 - p_now) * f64::from(out_again.interval_days.max(0.0)))
            .max(1.0);
            let reviews_in_h = (f64::from(h) / expected_ivl).min(30.0);
            let lapse_risk = (1.0 - expected_r_h).clamp(0.0, 1.0);
            delta_cost += (0.02 * reviews_in_h + 0.08 * lapse_risk).max(0.0);
        }
    }

    Ok((delta_u, delta_cost))
}

/// Score a single sentence from pre-computed component terms (`srs-scheduler.md` §5.1–§5.2).
pub fn score_sentence_components(
    config: &RankingConfig,
    candidate: &SentenceComponents,
) -> Result<RankedSentence, ScheduleError> {
    config.validate()?;
    let delta_u = finite_or_err(candidate.delta_u, "delta_u")?;
    let unlock = finite_or_err(candidate.unlock, "unlock")?;
    let interf = finite_or_err(candidate.interf, "interf")?;
    let delta_cost_min = finite_or_err(candidate.delta_cost_min, "delta_cost_min")?.max(0.0);
    let expected_secs =
        finite_or_err(candidate.expected_active_secs, "expected_active_secs")?.max(0.0);

    let effective_gamma_interf = if candidate.is_contrast_drill {
        0.0
    } else {
        config.gamma_interf
    };
    let numerator = delta_u + config.gamma_unlock * unlock
        - effective_gamma_interf * interf
        - config.gamma_cost * delta_cost_min;
    let effective_secs = expected_secs.max(config.t_floor_secs);
    let score_per_sec = numerator / effective_secs;

    Ok(RankedSentence {
        sentence_id: candidate.sentence_id.clone(),
        anchor_lp_id: candidate.anchor_lp_id.clone(),
        delta_u,
        unlock,
        interf,
        effective_gamma_interf,
        delta_cost_min,
        numerator,
        effective_secs,
        score_per_sec,
        equivalent_per_hour: score_per_sec * 3_600.0,
        max_wait_age_secs: candidate.max_wait_age_secs,
        is_tail: candidate.is_tail,
        is_new_intro: candidate.is_new_intro,
        macro_kind: candidate.macro_kind,
        unlocked_at: candidate.unlocked_at,
    })
}

/// Score and deterministically sort pre-computed sentence candidates.
pub fn rank_sentence_components(
    config: &RankingConfig,
    candidates: &[SentenceComponents],
) -> Result<Vec<RankedSentence>, ScheduleError> {
    let mut ranked = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        ranked.push(score_sentence_components(config, candidate)?);
    }
    sort_ranked_sentences(&mut ranked);
    Ok(ranked)
}

/// Compute all §5.1 components from a `Scheduler` and graph inputs, then sort
/// candidates deterministically.
///
/// Rejects `is_contrast_drill = true` if no probed confusable pair has a member
/// with at least `config.min_contrast_delayed_correct` delayed `unaided_correct`s.
pub fn rank_sentences<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &RankingConfig,
    candidates: &[SentenceCandidate],
    edges: &[ConfusableEdge],
    sibling_states: &BTreeMap<String, ConfusableSiblingState>,
    typing_speed_multiplier: f64,
    now: ClockTick,
) -> Result<Vec<RankedSentence>, ScheduleError> {
    config.validate()?;
    let mut components = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if cand.is_contrast_drill
            && !contrast_drill_eligible(config, &cand.probed_lps, edges, sibling_states)
        {
            return Err(ScheduleError::InvalidConfig {
                reason: format!(
                    "sentence {} marked as Tier-4 contrast drill without >= {} delayed unaided_correct",
                    cand.sentence_id, config.min_contrast_delayed_correct
                ),
            });
        }
        let (delta_u, delta_cost_min) =
            compute_delta_u_and_cost(scheduler, config, &cand.probed_lps, now)?;
        let unlock = compute_unlock_bonus(config, &cand.probed_lps);
        let probed_ids: BTreeSet<&str> =
            cand.probed_lps.iter().map(|lp| lp.lp_id.as_str()).collect();
        let interf = compute_interference_penalty(config, &probed_ids, edges, sibling_states, now);
        let expected_active_secs = estimate_active_seconds(
            config,
            cand.mora_count,
            cand.open_slot_count,
            typing_speed_multiplier,
            cand.is_new_intro,
        );
        let max_wait_age_secs = cand
            .probed_lps
            .iter()
            .map(|lp| lp.wait_age_secs)
            .max()
            .unwrap_or(0);
        components.push(SentenceComponents {
            sentence_id: cand.sentence_id.clone(),
            anchor_lp_id: cand.anchor_lp_id.clone(),
            delta_u,
            unlock,
            interf,
            delta_cost_min,
            expected_active_secs,
            max_wait_age_secs,
            is_contrast_drill: cand.is_contrast_drill,
            is_tail: cand.is_tail,
            is_new_intro: cand.is_new_intro,
            macro_kind: cand.macro_kind,
            unlocked_at: cand.unlocked_at,
        });
    }
    rank_sentence_components(config, &components)
}

/// Result of selecting a new-intro sentence with deficit-round-robin tail fairness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FairSentenceSelection {
    pub chosen: RankedSentence,
    pub tail_reserved: bool,
    pub next_cursor: TailFairnessCursor,
}

/// Select the next new-intro sentence from `ranked` while enforcing §6.1 tail
/// fairness (`TailFairnessCursor`) and smooth bounded aging on non-reserved picks.
pub fn select_intro_sentence_with_tail_fairness(
    config: &RankingConfig,
    candidates: &[SentenceComponents],
    cursor: TailFairnessCursor,
    now: ClockTick,
) -> Result<Option<FairSentenceSelection>, ScheduleError> {
    config.validate()?;
    let ranked = rank_sentence_components(config, candidates)?;
    if ranked.is_empty() {
        return Ok(None);
    }

    let mut next_cursor = TailFairnessCursor {
        deficit: if cursor.deficit.is_finite() {
            cursor.deficit.max(0.0)
        } else {
            0.0
        },
        last_kind: cursor.last_kind,
    };
    next_cursor.deficit += config.tail_quota;

    let tail_pool: Vec<&RankedSentence> = ranked.iter().filter(|s| s.is_tail).collect();
    if next_cursor.deficit + DEFICIT_EPS >= 1.0 && !tail_pool.is_empty() {
        let preferred = next_cursor.next_preferred_kind();
        let target_kind = if tail_pool.iter().any(|s| s.macro_kind == preferred) {
            preferred
        } else {
            preferred.opposite()
        };
        let chosen = tail_pool
            .into_iter()
            .filter(|s| s.macro_kind == target_kind)
            .min_by(|a, b| {
                a.unlocked_at
                    .cmp(&b.unlocked_at)
                    .then_with(|| a.anchor_lp_id.cmp(&b.anchor_lp_id))
                    .then_with(|| a.sentence_id.cmp(&b.sentence_id))
            })
            .expect("non-empty tail pool has at least one matching candidate")
            .clone();
        next_cursor.deficit = (next_cursor.deficit - 1.0).max(0.0);
        next_cursor.last_kind = Some(chosen.macro_kind);
        return Ok(Some(FairSentenceSelection {
            chosen,
            tail_reserved: true,
            next_cursor,
        }));
    }

    if tail_pool.is_empty() && next_cursor.deficit > 1.0 {
        next_cursor.deficit = 1.0;
    }

    let chosen = ranked
        .into_iter()
        .max_by(|a, b| {
            let sa = aged_score(a, config, now);
            let sb = aged_score(b, config, now);
            sa.total_cmp(&sb)
                .then_with(|| a.max_wait_age_secs.cmp(&b.max_wait_age_secs))
                .then_with(|| b.anchor_lp_id.cmp(&a.anchor_lp_id))
                .then_with(|| b.sentence_id.cmp(&a.sentence_id))
        })
        .expect("ranked is non-empty");

    if chosen.is_tail {
        next_cursor.deficit = (next_cursor.deficit - 1.0).max(0.0);
        next_cursor.last_kind = Some(chosen.macro_kind);
    }

    Ok(Some(FairSentenceSelection {
        chosen,
        tail_reserved: false,
        next_cursor,
    }))
}

fn aged_score(s: &RankedSentence, config: &RankingConfig, now: ClockTick) -> f64 {
    if !s.is_new_intro {
        return s.score_per_sec;
    }
    let wait_days = now.elapsed_secs_since(s.unlocked_at) as f64 / SECONDS_PER_DAY;
    let mult = 1.0 + config.new_age_alpha * (wait_days / 30.0).min(4.0);
    if s.numerator >= 0.0 {
        (s.numerator * mult) / s.effective_secs
    } else {
        s.score_per_sec
    }
}

fn sort_ranked_sentences(ranked: &mut [RankedSentence]) {
    ranked.sort_by(|a, b| {
        b.score_per_sec
            .total_cmp(&a.score_per_sec)
            .then_with(|| b.max_wait_age_secs.cmp(&a.max_wait_age_secs))
            .then_with(|| a.anchor_lp_id.cmp(&b.anchor_lp_id))
            .then_with(|| a.sentence_id.cmp(&b.sentence_id))
    });
}

fn finite_or_err(value: f64, field: &'static str) -> Result<f64, ScheduleError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ScheduleError::InvalidConfig {
            reason: format!("{field} must be finite, got {value}"),
        })
    }
}
