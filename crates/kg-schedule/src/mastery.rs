//! Durable LP mastery state machine separated from instantaneous retrievability
//! (`docs/spec/srs-scheduler.md` §3.3, `R8-ABL-10`).
//!
//! Because a learner cannot simultaneously maintain instantaneous `R >= 0.90`
//! across thousands of LPs without unbounded review, durable mastery requires:
//! 1. `>= 3` `unaided_correct` observations.
//! 2. `>= 2` distinct non-intro approved contexts (at least `1` delayed `>= 1 d`).
//! 3. Time span `>= 14 d` from first to latest `unaided_correct`, with at least
//!    one `unaided_correct` at `delta_t >= 7 d`.
//! 4. Current `s90 >= 14.0 d` (or `ControlExpanding` box `>= 3`).
//!
//! Soft, non-punitive demotion: `2` consecutive delayed (`delta_t >= 1 d`)
//! `unaided_error`s transition `Durable -> Rusty` without clearing
//! `ever_achieved_durable`. A single delayed `unaided_correct` at `delta_t >= 7 d`
//! restores `Durable`.

use std::collections::BTreeSet;

use kg_contracts::EvidenceChannel;
use serde::{Deserialize, Serialize};

use crate::{ClockTick, EvidenceKind, ScheduleError, ScheduleEvidenceChannel};

const DAY_SECS: i64 = 86_400;

/// Thresholds for durable LP mastery promotion and soft demotion (`[prov]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MasteryConfig {
    pub min_unaided_correct: u32,
    pub min_clean_one_shot_for_durable: u32,
    pub min_delayed_clean_one_shot_for_durable: u32,
    pub min_distinct_contexts: usize,
    pub min_span_secs: i64,
    pub min_delayed_correct_secs: i64,
    pub min_s90_days: f32,
    pub min_control_box: u8,
    pub min_delayed_gap_secs: i64,
    pub rusty_consecutive_delayed_lapses: u32,
    pub restore_delayed_correct_secs: i64,
}

impl Default for MasteryConfig {
    fn default() -> Self {
        Self {
            min_unaided_correct: 3,
            min_clean_one_shot_for_durable: 2,
            min_delayed_clean_one_shot_for_durable: 1,
            min_distinct_contexts: 2,
            min_span_secs: 14 * DAY_SECS,
            min_delayed_correct_secs: 7 * DAY_SECS,
            min_s90_days: 14.0,
            min_control_box: 3,
            min_delayed_gap_secs: DAY_SECS,
            rusty_consecutive_delayed_lapses: 2,
            restore_delayed_correct_secs: 7 * DAY_SECS,
        }
    }
}

impl MasteryConfig {
    pub fn validate(&self) -> Result<(), ScheduleError> {
        let valid = self.min_unaided_correct >= 1
            && self.min_clean_one_shot_for_durable >= 1
            && self.min_delayed_clean_one_shot_for_durable <= self.min_clean_one_shot_for_durable
            && self.min_distinct_contexts >= 1
            && self.min_span_secs >= 0
            && self.min_delayed_correct_secs >= 0
            && self.min_s90_days.is_finite()
            && self.min_s90_days > 0.0
            && self.min_delayed_gap_secs >= 0
            && self.rusty_consecutive_delayed_lapses >= 1
            && self.restore_delayed_correct_secs >= 0;
        if valid {
            Ok(())
        } else {
            Err(ScheduleError::InvalidConfig {
                reason: "mastery config thresholds must be finite and positive".to_string(),
            })
        }
    }
}

/// Durable mastery stage for one LP (distinct from instantaneous `R(t)`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MasteryStatus {
    #[default]
    Learning,
    Durable,
    Rusty,
}

/// Scheduler stability snapshot paired with instantaneous retrievability `R(t)`.
///
/// `instantaneous_r` is recorded strictly for diagnostic visibility and never
/// grants or substitutes for durable mastery.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "arm", rename_all = "snake_case")]
pub enum StabilitySnapshot {
    Fsrs { s90_days: f32, instantaneous_r: f32 },
    ControlExpanding { box_index: u8, instantaneous_r: f32 },
}

impl StabilitySnapshot {
    pub fn meets_durable_threshold(self, config: &MasteryConfig) -> bool {
        match self {
            Self::Fsrs { s90_days, .. } => s90_days.is_finite() && s90_days >= config.min_s90_days,
            Self::ControlExpanding { box_index, .. } => box_index >= config.min_control_box,
        }
    }

    pub const fn instantaneous_r(self) -> f32 {
        match self {
            Self::Fsrs {
                instantaneous_r, ..
            }
            | Self::ControlExpanding {
                instantaneous_r, ..
            } => instantaneous_r,
        }
    }
}

/// One evidence observation fed into [`MasteryState::record`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MasteryObservation {
    pub opportunity_id: String,
    pub context_id: String,
    pub is_intro_context: bool,
    pub kind: EvidenceKind,
    pub tick: ClockTick,
    /// Elapsed seconds since the previous SRS-updating review of this LP (`0` on first).
    pub delta_t_secs: i64,
}

/// Per-LP durable mastery tracker.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MasteryState {
    pub status: MasteryStatus,
    pub unaided_correct_count: u32,
    #[serde(default)]
    pub dedicated_unaided_correct_count: u32,
    #[serde(default)]
    pub clean_one_shot_count: u32,
    #[serde(default)]
    pub delayed_clean_one_shot_count: u32,
    pub distinct_non_intro_contexts: BTreeSet<String>,
    pub delayed_non_intro_contexts: BTreeSet<String>,
    pub first_unaided_correct_at: Option<ClockTick>,
    pub latest_unaided_correct_at: Option<ClockTick>,
    pub has_delayed_correct_7d: bool,
    pub consecutive_delayed_lapses: u32,
    /// Preserved across soft `Durable -> Rusty` transitions so earned lifetime
    /// badges are never deleted.
    pub ever_achieved_durable: bool,
    pub last_snapshot: Option<StabilitySnapshot>,
    seen_opportunities: BTreeSet<String>,
}

impl MasteryState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_for_channel(
        &mut self,
        config: &MasteryConfig,
        channel: EvidenceChannel,
        obs: &MasteryObservation,
        snapshot: StabilitySnapshot,
    ) -> Result<MasteryStatus, ScheduleError> {
        self.record_for_schedule_channel(config, channel.into(), obs, snapshot)
    }

    /// Record one observation under [`ScheduleEvidenceChannel`], ignoring both
    /// `VocabStandalone` and `Placement` so neither grants `Durable` mastery.
    pub fn record_for_schedule_channel(
        &mut self,
        config: &MasteryConfig,
        channel: ScheduleEvidenceChannel,
        obs: &MasteryObservation,
        snapshot: StabilitySnapshot,
    ) -> Result<MasteryStatus, ScheduleError> {
        if matches!(
            channel,
            ScheduleEvidenceChannel::VocabStandalone | ScheduleEvidenceChannel::Placement
        ) {
            config.validate()?;
            return Ok(self.status);
        }
        self.record(config, obs, snapshot)
    }

    /// Record one observation and the resulting post-review scheduler stability snapshot.
    ///
    /// Duplicate `opportunity_id` entries and non-unaided `EvidenceKind`s are no-ops
    /// on mastery counters and status.
    pub fn record(
        &mut self,
        config: &MasteryConfig,
        obs: &MasteryObservation,
        snapshot: StabilitySnapshot,
    ) -> Result<MasteryStatus, ScheduleError> {
        self.record_with_policy_flags(config, obs, snapshot, false, true)
    }

    /// Record one observation, distinguishing dedicated target reviews (`is_implicit = false`)
    /// from D43 implicit supporting-LP credits (`is_implicit = true`).
    ///
    /// Solo-promotion lock (`Policy D-guarded`): implicit supporting credits never graduate
    /// `Learning -> Durable` or restore `Rusty -> Durable` on an implicit turn and never
    /// satisfy the `dedicated_unaided_correct_count >= 1` requirement on their own.
    pub fn record_with_implicit_flag(
        &mut self,
        config: &MasteryConfig,
        obs: &MasteryObservation,
        snapshot: StabilitySnapshot,
        is_implicit: bool,
    ) -> Result<MasteryStatus, ScheduleError> {
        self.record_with_policy_flags(config, obs, snapshot, is_implicit, !is_implicit)
    }

    /// Record one observation with explicit D43 (`is_implicit`) and D44 (`is_one_shot`)
    /// policy flags.
    ///
    /// Clean iterative partial completions (`is_one_shot = false`) advance `Learning`
    /// stability/counts via `Hard(2)`, but cannot increment clean one-shot counters and
    /// cannot promote `Learning -> Durable` or restore `Rusty -> Durable`.
    pub fn record_with_policy_flags(
        &mut self,
        config: &MasteryConfig,
        obs: &MasteryObservation,
        snapshot: StabilitySnapshot,
        is_implicit: bool,
        is_one_shot: bool,
    ) -> Result<MasteryStatus, ScheduleError> {
        config.validate()?;
        if !self.seen_opportunities.insert(obs.opportunity_id.clone()) {
            return Ok(self.status);
        }

        let dt = obs.delta_t_secs.max(0);
        self.last_snapshot = Some(snapshot);

        match obs.kind {
            EvidenceKind::UnaidedCorrect => {
                self.unaided_correct_count = self.unaided_correct_count.saturating_add(1);
                if !is_implicit {
                    self.dedicated_unaided_correct_count =
                        self.dedicated_unaided_correct_count.saturating_add(1);
                    if is_one_shot {
                        self.clean_one_shot_count = self.clean_one_shot_count.saturating_add(1);
                        if dt >= config.min_delayed_gap_secs {
                            self.delayed_clean_one_shot_count =
                                self.delayed_clean_one_shot_count.saturating_add(1);
                        }
                    }
                }
                if self.first_unaided_correct_at.is_none()
                    || self.first_unaided_correct_at.is_some_and(|t| obs.tick < t)
                {
                    self.first_unaided_correct_at = Some(obs.tick);
                }
                if self.latest_unaided_correct_at.is_none()
                    || self.latest_unaided_correct_at.is_some_and(|t| obs.tick > t)
                {
                    self.latest_unaided_correct_at = Some(obs.tick);
                }

                if !obs.is_intro_context {
                    self.distinct_non_intro_contexts
                        .insert(obs.context_id.clone());
                    if dt >= config.min_delayed_gap_secs {
                        self.delayed_non_intro_contexts
                            .insert(obs.context_id.clone());
                    }
                }

                if dt >= config.min_delayed_correct_secs {
                    self.has_delayed_correct_7d = true;
                }

                // Only a delayed correct resets the consecutive delayed-lapse counter
                // so a same-day repair cannot mask two consecutive delayed lapses.
                if dt >= config.min_delayed_gap_secs {
                    self.consecutive_delayed_lapses = 0;
                }

                match self.status {
                    MasteryStatus::Learning => {
                        if !is_implicit
                            && is_one_shot
                            && self.qualifies_for_durable(config, snapshot)
                        {
                            self.status = MasteryStatus::Durable;
                            self.ever_achieved_durable = true;
                        }
                    }
                    MasteryStatus::Rusty => {
                        if !is_implicit
                            && is_one_shot
                            && dt >= config.restore_delayed_correct_secs
                        {
                            self.status = MasteryStatus::Durable;
                            self.consecutive_delayed_lapses = 0;
                        }
                    }
                    MasteryStatus::Durable => {}
                }
            }
            EvidenceKind::UnaidedError => {
                if !is_implicit
                    && self.status == MasteryStatus::Durable
                    && dt >= config.min_delayed_gap_secs
                {
                    self.consecutive_delayed_lapses =
                        self.consecutive_delayed_lapses.saturating_add(1);
                    if self.consecutive_delayed_lapses >= config.rusty_consecutive_delayed_lapses {
                        self.status = MasteryStatus::Rusty;
                    }
                }
            }
            EvidenceKind::AssistedOrHint
            | EvidenceKind::ExposedOnly
            | EvidenceKind::Unobserved
            | EvidenceKind::AbstainUnseenAlt => {}
        }

        Ok(self.status)
    }

    /// Elapsed span in seconds between the first and latest `unaided_correct`.
    pub fn unaided_correct_span_secs(&self) -> i64 {
        match (
            self.first_unaided_correct_at,
            self.latest_unaided_correct_at,
        ) {
            (Some(first), Some(latest)) => latest.elapsed_secs_since(first),
            _ => 0,
        }
    }

    /// Whether all durable-mastery promotion criteria hold for `snapshot`.
    pub fn qualifies_for_durable(
        &self,
        config: &MasteryConfig,
        snapshot: StabilitySnapshot,
    ) -> bool {
        self.unaided_correct_count >= config.min_unaided_correct
            && self.dedicated_unaided_correct_count >= 1
            && self.clean_one_shot_count >= config.min_clean_one_shot_for_durable
            && self.delayed_clean_one_shot_count >= config.min_delayed_clean_one_shot_for_durable
            && self.distinct_non_intro_contexts.len() >= config.min_distinct_contexts
            && !self.delayed_non_intro_contexts.is_empty()
            && self.unaided_correct_span_secs() >= config.min_span_secs
            && self.has_delayed_correct_7d
            && snapshot.meets_durable_threshold(config)
    }
}
