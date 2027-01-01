//! Server/native-only spaced-repetition scheduler adapter for Kotogram (`kg`).
//!
//! Grounded in `docs/spec/srs-scheduler.md` and pinned to `fsrs = "=7.0.0"`.
//! This crate intentionally fails to compile on `wasm32` targets because
//! `fsrs 7.0.0` exposes zero feature flags and pulls in unconditional
//! `rayon`, `ndarray`, `rand`, and `getrandom` dependencies.
//!
//! # Contract & API-Trap Guards
//! - Always passes fractional days (`elapsed_seconds as f64 / 86_400.0` as `f32`)
//!   to `FSRS::next_states_with_elapsed_days`; never calls `FSRS::next_states`
//!   (which truncates `days_elapsed` to `u32`).
//! - Always queries `FSRS::s90` and `FSRS::next_interval_for_state`; never
//!   conflates `MemoryState::stability` with `s90` and never calls the scalar
//!   `FSRS::next_interval` overload.
//! - Always calls the method `FSRS::current_retrievability`; never calls the
//!   free function `fsrs::current_retrievability`.
//! - Wraps `fsrs::MemoryState` (which derives `Serialize` only) in an owned
//!   [`MemoryStateDto`] with `Serialize + Deserialize` and finiteness checks.
//! - Rejects empty/mismatched parameter counts on typed [`Fsrs6`] and [`Fsrs7`]
//!   constructors instead of relying on `FSRS::default()` silently picking FSRS-7.
//! - Enforces `t_min_same_day = 120 s` (`[prov]`) cooldown at the scheduling
//!   layer while preserving exact unrounded model `interval_days`.
//! - Strictly maps only [`EvidenceKind::UnaidedCorrect`] (`Good = 3`) and
//!   [`EvidenceKind::UnaidedError`] (`Again = 1`) to memory updates, deduplicated
//!   by `(opportunity_id, lp_id)`.
//! - Uses an injected UTC-epoch-seconds [`ClockTick`] and deterministic ordering
//!   with zero wall-clock or environment-variable reads.
//!
//! # Third-Party License Notice (`fsrs 7.0.0`, `BSD-3-Clause`)
//!
//! ```text
//! BSD 3-Clause License
//!
//! Copyright (c) 2023, Open Spaced Repetition
//!
//! Redistribution and use in source and binary forms, with or without
//! modification, are permitted provided that the following conditions are met:
//!
//! 1. Redistributions of source code must retain the above copyright notice, this
//!    list of conditions and the following disclaimer.
//!
//! 2. Redistributions in binary form must reproduce the above copyright notice,
//!    this list of conditions and the following disclaimer in the documentation
//!    and/or other materials provided with the distribution.
//!
//! 3. Neither the name of the copyright holder nor the names of its
//!    contributors may be used to endorse or promote products derived from
//!    this software without specific prior written permission.
//!
//! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
//! AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//! IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//! DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
//! FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//! DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//! SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//! CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
//! OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
//! OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//! ```

#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
compile_error!(
    "kg-schedule depends on fsrs =7.0.0 (unconditional rayon/getrandom) and is \
     server/native-only; do not link it into wasm32 targets"
);

pub mod ablation;
pub mod error;
pub mod eval;
pub mod ingestion;
pub mod level;
pub mod mastery;
pub mod placement;
pub mod policy;
pub mod ranking;
pub mod replay;
pub mod scheduler;
pub mod types;
pub mod vocab;

pub use ablation::{
    CostAdrAblationConfig, CostAdrAblationReport, CostAdrArmComparison, CostAdrPointSummary,
    DebtDampingAblationConfig, DebtDampingAblationReport, DebtDampingRunSummary,
    DiversityAblationConfig, DiversityAblationReport, DiversityArmSummary, GradedAttemptSignals,
    HardEasyAblationReport, HardEasyGateConfig, SignaledReviewObservation,
    map_rating_with_hard_easy_gate, run_cost_adr_ablation, run_debt_damping_ablation,
    run_hard_easy_ablation, run_k_diversity_ablation,
};
pub use error::ScheduleError;
pub use eval::{
    CalibrationMetrics, ChronologicalDataset, ChronologicalFold, ControlBoxDecayModel,
    DEFAULT_ECE_BINS, DEFAULT_FIRST_REVIEW_PRIOR_P, DEFAULT_TIME_SERIES_FOLDS, DeltaTRegime,
    DualCalibrationMetrics, FoldBenchmarkReport, LOG_LOSS_EPS, NativeFsrsEval,
    PersonalizationConfig, PersonalizationDecision, PersonalizationTier, PrefixMetadata,
    ReviewObservation, ReviewStage, ScoredPrediction, StratifiedCalibration,
    ThreeArmBenchmarkReport, TimeSeriesSplit, UniversalMetricsPair, blend_parameters,
    check_fsrs_no_outlier_unset, compute_calibration_metrics, compute_dual_metrics,
    compute_stratified_calibration, cross_calibration_rmse, evaluate_personalization_decision,
    evaluate_three_arms, fit_personalization_eb, fsrs_upstream_universal_metrics,
    personalization_tier, predict_fsrs_indices, r_matrix_bin, recency_weight, shrinkage_alpha,
};
pub use ingestion::{EvidenceIngestor, IngestionOutcome, LpRecord};
pub use kg_contracts::{
    ClockTick as ContractClockTick, ContractError, EvidenceKind as ContractEvidenceKind,
    EvidenceRecord, FixtureKind, JlptBand, LpId, LpKind,
};
pub use level::{
    DURABLE_S90_DAYS, LEVEL_CURVE_K, LEVEL_MAX, LEVEL_MIN, LEVEL_PROGRESS_BPS_MAX, LevelBreakdown,
    LevelLpInput, LevelProgress, WEIGHT_DURABLE, WEIGHT_INTRODUCED_NO_PASS, WEIGHT_LEARNING_BASE,
    WEIGHT_LEARNING_SPAN, WEIGHT_PLACED, WEIGHT_RUSTY, WEIGHT_UNSEEN, XP_MAX,
    compute_level_breakdown, compute_level_progress, lp_progress_weight,
};
pub use mastery::{
    MasteryConfig, MasteryObservation, MasteryState, MasteryStatus, StabilitySnapshot,
};
pub use placement::{
    NeighborRecheckCandidate, NeighborRecheckPull, PLACEMENT_DAG_DIFFICULTY,
    PLACEMENT_DAG_S90_MAX_DAYS, PLACEMENT_DAG_S90_MIN_DAYS, PLACEMENT_DAG_SF_RATIO,
    PLACEMENT_DIRECT_DIFFICULTY, PLACEMENT_DIRECT_S90_MAX_DAYS, PLACEMENT_DIRECT_S90_MIN_DAYS,
    PLACEMENT_DIRECT_SF_RATIO, PLACEMENT_INCIDENTAL_VERIFY_MIN_AGE_SECS,
    PLACEMENT_MIN_RECHECK_DUE_SECS, PLACEMENT_NEIGHBOR_RECHECK_MAX, PLACEMENT_SOLVER_STEPS,
    PLACEMENT_STRATUM_DIFFICULTY, PLACEMENT_STRATUM_LARGE_THRESHOLD,
    PLACEMENT_STRATUM_S90_MAX_DAYS, PLACEMENT_STRATUM_S90_MIN_DAYS,
    PLACEMENT_STRATUM_S90_SMALL_MAX_DAYS, PLACEMENT_STRATUM_SF_RATIO, PlacementEvidenceKind,
    PlacementLineageOp, ScheduleEvidenceChannel, StaggeredTarget, apply_placement_lineage,
    assign_staggered_placement_targets, build_placed_lp_record, placement_unit_hash,
    select_neighbor_rechecks, solve_fsrs7_state_for_s90,
};
pub use policy::{
    ActiveLp, CandidateNewLp, ConsolidationReason, DebtBudget, DebtDamping, DebtDampingConfig,
    DueDebtItem, HybridOverflowConfig, MisconfigurationReason, ScheduledAction, SelectionInput,
    SelectionResult, SelectorConfig, TailFairnessCursor, project_7d_debt_minutes,
    project_7d_debt_minutes_iter, select_action, select_action_with_tie_ranks,
};
pub use ranking::{
    ConfusableEdge, ConfusableSiblingState, ConfusableStatus, DependentBundle,
    FairSentenceSelection, ProbedLpInput, RankedSentence, RankingConfig, SentenceCandidate,
    SentenceComponents, compute_delta_u_and_cost, compute_interference_penalty,
    compute_unlock_bonus, contrast_drill_eligible, estimate_active_seconds,
    rank_sentence_components, rank_sentences, score_sentence_components,
    select_intro_sentence_with_tail_fairness,
};
pub use replay::{
    AppliedReclassification, ChallengeReclassification, CuratorResolution, LoggedEvidenceEvent,
    ReclassificationReport, replay_with_reclassifications,
};
pub use scheduler::{
    CONTROL_EXPANDING_INTERVALS_DAYS, CONTROL_LAPSE_COOLDOWN_SECS, ControlExpanding,
    DEFAULT_DESIRED_RETENTION, Fsrs6, Fsrs7, FsrsScheduler, Scheduler,
};
pub use types::{
    ArmId, ClockTick, DEFAULT_T_MIN_SAME_DAY_SECS, EvidenceEvent, EvidenceKind, ExpandingState,
    LpMacroKind, MemoryStateDto, Rating, SECONDS_PER_DAY, ScheduleOutcome, SchedulerState,
};
pub use vocab::{
    ChannelReviewObservation, CombinedDebtProjection, DEFAULT_CONFUSABLE_SPACING_SECS,
    DEFAULT_CONTEXTUAL_EXPECTED_ACTIVE_SECS, DEFAULT_DEDUP_MIN_SUPPRESSION_SECS,
    DEFAULT_MIN_CONTRAST_DELAYED_RECALLS, DEFAULT_MIN_INTERVENING_TURNS_SAME_LP,
    DEFAULT_MIN_SENTENCES_BETWEEN_VOCAB, DEFAULT_REINFORCEMENT_BONUS_WEIGHT,
    DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD, DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS, DualTrackIngestor,
    InterleaveConfig, InterleaveSkipReason, InterleaveVocabDecision, InterleaveVocabInput,
    VocabCadenceMeta, VocabConfusableGuard, VocabDualMemoryState, VocabEvidenceEvent,
    VocabIngestionOutcome, VocabSelectionInput, VocabSelectionResult, confusable_spacing_until,
    is_blocked_by_confusable_spacing, partition_datasets_by_channel,
    partition_observations_by_channel, select_interleaved_vocab_action,
    select_interleaved_vocab_action_with_tail_cursor,
    select_interleaved_vocab_action_with_tail_cursor_and_tie_ranks, select_vocab_action,
    select_vocab_action_with_tail_cursor, select_vocab_action_with_tail_cursor_and_tie_ranks,
    vocab_evidence_to_rating,
};
