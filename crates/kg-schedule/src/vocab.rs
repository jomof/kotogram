//! Decoupled dual-track FSRS-7 memory state for standalone vocabulary quiz/review
//! (`docs/spec/standalone-vocab-mode.md` §3–§4, Principal Ruling D10).
//!
//! Track P (`production`) is updated strictly by `EvidenceChannel::SentenceProduction`
//! observations (`UnaidedCorrect` / `UnaidedError`).
//! Track L (`standalone_vocab`) is updated strictly by `EvidenceChannel::VocabStandalone`
//! observations (`VocabStandaloneRecall` / `VocabStandaloneError`).
//!
//! Standalone vocabulary recall NEVER mutates Track P's `LpRecord`, NEVER pushes back
//! contextual `raw_due_at`, and NEVER contributes to `MasteryStatus::Durable`.

use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{EvidenceChannel, VocabEvidenceKind};
use serde::{Deserialize, Serialize};

use crate::{
    ActiveLp, CandidateNewLp, ChronologicalDataset, ClockTick, ConfusableSiblingState,
    ConfusableStatus, DebtBudget, DebtDamping, DueDebtItem, EvidenceEvent, EvidenceIngestor,
    EvidenceKind, IngestionOutcome, LpMacroKind, LpRecord, Rating, ReviewObservation,
    SECONDS_PER_DAY, ScheduleError, ScheduleOutcome, ScheduledAction, Scheduler, SelectionInput,
    SelectorConfig, TailFairnessCursor, project_7d_debt_minutes_iter, select_action,
    select_action_with_tie_ranks,
};

/// Empirical expected active seconds per standalone vocabulary turn (`5.0 s [prov]`).
pub const DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS: f64 = 5.0;

/// Calibrated expected active seconds per contextual sentence turn (`24.0 s [prov]`, D16).
///
/// Replaces the uncalibrated `12.0 s` placeholder so `D_7` and `rho` track realistic
/// 22–30 s Japanese production turn durations (with multi-LP piggybacking) and engage
/// `DebtDampingConfig` (`rho_warn = 0.55`, Option C `rho < 0.70`) on 15–20 min/day learners.
pub const DEFAULT_CONTEXTUAL_EXPECTED_ACTIVE_SECS: f64 = 24.0;

/// Minimum contextual-to-standalone deduplication suppression window (`24 h [prov]`).
pub const DEFAULT_DEDUP_MIN_SUPPRESSION_SECS: i64 = 86_400;

/// Minimum consecutive Track L lapses before emitting a bounded contextual reinforcement bonus.
pub const DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD: u32 = 2;

/// Bounded additive utility weight for contextual reinforcement after Track L lapses (`[prov]`).
pub const DEFAULT_REINFORCEMENT_BONUS_WEIGHT: f64 = 0.15;

/// Minimum intervening session turns between standalone drills of the same LP (`[prov]`).
pub const DEFAULT_MIN_INTERVENING_TURNS_SAME_LP: u64 = 2;

/// Minimum contextual sentence turns between auto-interleaved standalone vocab turns (`[prov]`).
pub const DEFAULT_MIN_SENTENCES_BETWEEN_VOCAB: u64 = 1;

/// Interference spacing window for fragile confusable siblings on Track L (`48 h [prov]`).
pub const DEFAULT_CONFUSABLE_SPACING_SECS: i64 = 48 * 3_600;

/// Minimum delayed unaided recalls required on at least one sibling to relax confusable spacing
/// inside an explicit `ConfusableDisambiguation` drill (§4.3 #3).
pub const DEFAULT_MIN_CONTRAST_DELAYED_RECALLS: u32 = 2;

/// Strict binary rating mapping for standalone vocabulary evidence (Track L).
///
/// Only `VocabStandaloneRecall` (`Good = 3`) and `VocabStandaloneError` (`Again = 1`)
/// update Track L memory; assisted, exposed, and abstain records are telemetry/neutral only.
pub const fn vocab_evidence_to_rating(kind: VocabEvidenceKind) -> Option<Rating> {
    match kind {
        VocabEvidenceKind::VocabStandaloneRecall => Some(Rating::Good),
        VocabEvidenceKind::VocabStandaloneError => Some(Rating::Again),
        VocabEvidenceKind::VocabStandaloneAssisted
        | VocabEvidenceKind::VocabStandaloneExposed
        | VocabEvidenceKind::VocabStandaloneAbstain => None,
    }
}

/// Single standalone vocabulary evidence observation keyed by `(opportunity_id, lp_id)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabEvidenceEvent {
    pub opportunity_id: String,
    pub lp_id: String,
    pub kind: VocabEvidenceKind,
    pub tick: ClockTick,
}

/// Disjoint dual-track FSRS memory snapshot for a single LP.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VocabDualMemoryState {
    /// Track P: Primary contextual sentence-production state.
    pub production: Option<LpRecord>,
    /// Track L: Standalone lexical recall state.
    pub standalone_vocab: Option<LpRecord>,
    /// Advisory freshness timestamp of the latest contextual `UnaidedCorrect` on this LP
    /// (used strictly to suppress redundant standalone nags, never to fabricate Track L ratings).
    pub last_contextual_unaided_correct_at: Option<ClockTick>,
    /// Consecutive Track L `VocabStandaloneError` count since the last `VocabStandaloneRecall`.
    #[serde(default)]
    pub consecutive_vocab_lapses: u32,
}

/// Outcome returned by [`DualTrackIngestor::ingest_vocab`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VocabIngestionOutcome {
    /// Track L memory state was updated from unaided standalone recall or error.
    Updated {
        rating: Rating,
        elapsed_days: f32,
        outcome: ScheduleOutcome,
    },
    /// Assisted, exposed, or abstain observation recorded for deduplication without updating Track L.
    IgnoredNonEvidence { kind: VocabEvidenceKind },
    /// Duplicate `(opportunity_id, lp_id, VocabStandalone)` ignored (first-attempt immutability).
    Duplicate {
        first_kind: VocabEvidenceKind,
        ignored_kind: VocabEvidenceKind,
    },
}

/// Projected 7-day active review debt split by channel (`D_7,total = D_7,sentence + D_7,vocab`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CombinedDebtProjection {
    pub sentence_minutes: f64,
    pub vocab_standalone_minutes: f64,
    pub total_minutes: f64,
}

/// Deterministic, idempotent dual-track evidence reducer isolating Track P from Track L.
///
/// Deduplication keys are effectively `(opportunity_id, lp_id, channel)`: Track P and
/// Track L maintain completely disjoint deduplication tables and `LpRecord` maps so
/// an observation in one channel can never overwrite, deduplicate, or inflate the other.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DualTrackIngestor {
    production: EvidenceIngestor,
    seen_vocab: BTreeMap<(String, String), VocabEvidenceKind>,
    standalone_records: BTreeMap<String, LpRecord>,
    last_contextual_unaided_correct_at: BTreeMap<String, ClockTick>,
    consecutive_vocab_lapses: BTreeMap<String, u32>,
}

impl DualTrackIngestor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingest a contextual sentence-production observation into Track P only.
    pub fn ingest_production<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &EvidenceEvent,
    ) -> Result<IngestionOutcome, ScheduleError> {
        self.ingest_production_with_policy(scheduler, event, None, false)
    }

    /// Ingest a contextual sentence-production observation into Track P only with D35 policy controls.
    pub fn ingest_production_with_policy<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &EvidenceEvent,
        rating_override: Option<Rating>,
        allow_assisted_to_error: bool,
    ) -> Result<IngestionOutcome, ScheduleError> {
        let outcome = self.production.ingest_with_policy(
            scheduler,
            event,
            rating_override,
            allow_assisted_to_error,
        )?;
        if matches!(outcome, IngestionOutcome::Updated { .. })
            && event.kind == EvidenceKind::UnaidedCorrect
        {
            self.last_contextual_unaided_correct_at
                .entry(event.lp_id.clone())
                .and_modify(|prev| {
                    if event.tick > *prev {
                        *prev = event.tick;
                    }
                })
                .or_insert(event.tick);
        }
        Ok(outcome)
    }

    /// Ingest a D43 implicit supporting-LP credit into Track P and refresh
    /// `last_contextual_unaided_correct_at` so redundant standalone drills stay suppressed.
    pub fn ingest_production_implicit_credit<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &EvidenceEvent,
        rating: Rating,
    ) -> Result<IngestionOutcome, ScheduleError> {
        let outcome = self
            .production
            .ingest_implicit_credit(scheduler, event, rating)?;
        if matches!(outcome, IngestionOutcome::Updated { .. }) {
            self.last_contextual_unaided_correct_at
                .entry(event.lp_id.clone())
                .and_modify(|prev| {
                    if event.tick > *prev {
                        *prev = event.tick;
                    }
                })
                .or_insert(event.tick);
        }
        Ok(outcome)
    }

    /// Ingest a standalone vocabulary observation into Track L only.
    ///
    /// Guarantees Track P (`self.production`) remains bit-for-bit identical.
    pub fn ingest_vocab<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &VocabEvidenceEvent,
    ) -> Result<VocabIngestionOutcome, ScheduleError> {
        let key = (event.opportunity_id.clone(), event.lp_id.clone());
        if let Some(&first_kind) = self.seen_vocab.get(&key) {
            return Ok(VocabIngestionOutcome::Duplicate {
                first_kind,
                ignored_kind: event.kind,
            });
        }

        let Some(rating) = vocab_evidence_to_rating(event.kind) else {
            self.seen_vocab.insert(key, event.kind);
            return Ok(VocabIngestionOutcome::IgnoredNonEvidence { kind: event.kind });
        };

        let (previous_state, elapsed_days) = match self.standalone_records.get(&event.lp_id) {
            Some(record) => (
                Some(&record.state),
                event.tick.elapsed_days_since(record.last_review_at),
            ),
            None => (None, 0.0),
        };

        let outcome = scheduler.schedule(previous_state, rating, elapsed_days, event.tick)?;

        let (review_count, unaided_correct_count, unaided_error_count) =
            match self.standalone_records.get(&event.lp_id) {
                Some(prev) => (
                    prev.review_count + 1,
                    prev.unaided_correct_count + u64::from(rating == Rating::Good),
                    prev.unaided_error_count + u64::from(rating == Rating::Again),
                ),
                None => (
                    1,
                    u64::from(rating == Rating::Good),
                    u64::from(rating == Rating::Again),
                ),
            };

        match rating {
            Rating::Again => {
                let entry = self
                    .consecutive_vocab_lapses
                    .entry(event.lp_id.clone())
                    .or_insert(0);
                *entry = entry.saturating_add(1);
            }
            Rating::Good | Rating::Hard | Rating::Easy => {
                self.consecutive_vocab_lapses.insert(event.lp_id.clone(), 0);
            }
        }

        self.seen_vocab.insert(key, event.kind);
        self.standalone_records.insert(
            event.lp_id.clone(),
            LpRecord {
                state: outcome.state,
                last_review_at: event.tick,
                raw_due_at: outcome.raw_due_at,
                next_eligible_at: outcome.next_eligible_at,
                last_interval_days: outcome.interval_days,
                last_s90_days: outcome.s90_days,
                review_count,
                unaided_correct_count,
                unaided_error_count,
            },
        );

        Ok(VocabIngestionOutcome::Updated {
            rating,
            elapsed_days,
            outcome,
        })
    }

    /// Borrow the contextual Track P ingestor.
    pub fn production(&self) -> &EvidenceIngestor {
        &self.production
    }

    /// Look up the Track P contextual record for `lp_id`.
    pub fn production_record(&self, lp_id: &str) -> Option<&LpRecord> {
        self.production.record(lp_id)
    }

    /// Look up the Track L standalone vocab record for `lp_id`.
    pub fn standalone_record(&self, lp_id: &str) -> Option<&LpRecord> {
        self.standalone_records.get(lp_id)
    }

    /// All Track L standalone vocab records in deterministic `lp_id` order.
    pub fn standalone_records(&self) -> &BTreeMap<String, LpRecord> {
        &self.standalone_records
    }

    /// Seed a placed Track P record only if `lp_id` has no existing organic record.
    pub fn seed_placement_production(&mut self, lp_id: &str, record: LpRecord) -> bool {
        self.production.seed_placed_record_if_absent(lp_id, record)
    }

    /// Seed a placed Track L standalone vocab record only if `lp_id` has no existing organic record.
    pub fn seed_placement_vocab(&mut self, lp_id: &str, record: LpRecord) -> bool {
        if self.standalone_records.contains_key(lp_id) {
            return false;
        }
        self.standalone_records.insert(lp_id.to_owned(), record);
        true
    }

    /// Pull `raw_due_at` forward on Track P for bounded placement neighbor re-check.
    pub fn pull_production_due_forward(&mut self, lp_id: &str, new_raw_due_at: ClockTick) -> bool {
        self.production.pull_due_forward(lp_id, new_raw_due_at)
    }

    /// Return the first recorded standalone vocab evidence kind for `(opportunity_id, lp_id)`.
    pub fn seen_vocab_kind(&self, opportunity_id: &str, lp_id: &str) -> Option<VocabEvidenceKind> {
        self.seen_vocab
            .get(&(opportunity_id.to_string(), lp_id.to_string()))
            .copied()
    }

    /// Materialize the combined disjoint [`VocabDualMemoryState`] snapshot for `lp_id`.
    pub fn dual_state(&self, lp_id: &str) -> VocabDualMemoryState {
        VocabDualMemoryState {
            production: self.production.record(lp_id).cloned(),
            standalone_vocab: self.standalone_records.get(lp_id).cloned(),
            last_contextual_unaided_correct_at: self
                .last_contextual_unaided_correct_at
                .get(lp_id)
                .copied(),
            consecutive_vocab_lapses: self
                .consecutive_vocab_lapses
                .get(lp_id)
                .copied()
                .unwrap_or(0),
        }
    }

    /// Count Track L LPs currently due and past `next_eligible_at`.
    pub fn due_vocab_count(&self, now: ClockTick) -> usize {
        self.standalone_records
            .values()
            .filter(|rec| now >= rec.raw_due_at && now >= rec.next_eligible_at)
            .count()
    }

    /// Count Track L LPs that are currently dealable (due, past cooldown, and not suppressed
    /// by a recent contextual production pass).
    pub fn dealable_due_vocab_count(
        &self,
        now: ClockTick,
        t_min_same_day_secs: i64,
        suppress_recent_production: bool,
    ) -> usize {
        self.standalone_records
            .iter()
            .filter(|(lp_id, rec)| {
                now >= rec.raw_due_at
                    && now >= rec.next_eligible_at
                    && now.elapsed_secs_since(rec.last_review_at) >= t_min_same_day_secs
                    && (!suppress_recent_production
                        || !self.is_suppressed_by_recent_production(lp_id, now))
            })
            .count()
    }

    /// Earliest tick when a recent-production suppression window expires for `lp_id`, if any.
    pub fn recent_production_suppression_until(&self, lp_id: &str) -> Option<ClockTick> {
        let last_prod = self.last_contextual_unaided_correct_at.get(lp_id).copied()?;
        let half_interval_secs = self
            .standalone_records
            .get(lp_id)
            .map(|rec| {
                if rec.last_interval_days.is_finite() && rec.last_interval_days > 0.0 {
                    (0.5 * f64::from(rec.last_interval_days) * SECONDS_PER_DAY).round() as i64
                } else {
                    0
                }
            })
            .unwrap_or(0);
        let window_secs = DEFAULT_DEDUP_MIN_SUPPRESSION_SECS.max(half_interval_secs);
        Some(last_prod.add_secs(window_secs))
    }

    /// Bounded contextual-to-standalone deduplication suppression (§4.3 #1).
    ///
    /// Returns `true` if `last_contextual_unaided_correct_at` is within
    /// `max(24 h, 0.5 * standalone_vocab.last_interval_days)` of `now`.
    /// Suppresses redundant standalone cards without fabricating a Track L rating.
    pub fn is_suppressed_by_recent_production(&self, lp_id: &str, now: ClockTick) -> bool {
        let Some(&last_prod) = self.last_contextual_unaided_correct_at.get(lp_id) else {
            return false;
        };
        if now < last_prod {
            return false;
        }
        self.recent_production_suppression_until(lp_id)
            .is_some_and(|until| now < until)
    }

    /// Bounded standalone-to-contextual reinforcement hint (§4.3 #2).
    ///
    /// Returns `+0.15 * utility` when Track L recorded `>= 2` consecutive
    /// `VocabStandaloneError` lapses on `lp_id`, without mutating Track P memory.
    pub fn contextual_reinforcement_bonus(&self, lp_id: &str, utility: f64) -> f64 {
        if !utility.is_finite() || utility <= 0.0 {
            return 0.0;
        }
        let lapses = self
            .consecutive_vocab_lapses
            .get(lp_id)
            .copied()
            .unwrap_or(0);
        if lapses >= DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD {
            DEFAULT_REINFORCEMENT_BONUS_WEIGHT * utility
        } else {
            0.0
        }
    }

    /// Project combined 7-day active review debt across both channels (§4.4).
    pub fn project_combined_7d_debt_minutes<S: Scheduler + ?Sized>(
        &self,
        scheduler: &S,
        now: ClockTick,
        lapse_cost_multiplier: f64,
        sentence_expected_secs: f64,
        vocab_expected_secs: f64,
    ) -> Result<CombinedDebtProjection, ScheduleError> {
        let sentence_minutes = project_7d_debt_minutes_iter(
            scheduler,
            self.production.records().values().map(|rec| DueDebtItem {
                state: &rec.state,
                last_review_at: rec.last_review_at,
                due_at: rec.raw_due_at,
                expected_active_secs: sentence_expected_secs,
            }),
            now,
            lapse_cost_multiplier,
        )?;
        let vocab_standalone_minutes = project_7d_debt_minutes_iter(
            scheduler,
            self.standalone_records.values().map(|rec| DueDebtItem {
                state: &rec.state,
                last_review_at: rec.last_review_at,
                due_at: rec.raw_due_at,
                expected_active_secs: vocab_expected_secs,
            }),
            now,
            lapse_cost_multiplier,
        )?;
        Ok(CombinedDebtProjection {
            sentence_minutes,
            vocab_standalone_minutes,
            total_minutes: sentence_minutes + vocab_standalone_minutes,
        })
    }
}

/// Offline review observation tagged with its [`EvidenceChannel`] for stratified calibration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelReviewObservation {
    pub channel: EvidenceChannel,
    pub observation: ReviewObservation,
}

/// Partition observations into disjoint `(sentence_production, vocab_standalone)` vectors
/// so standalone flashcard accuracy never mixes into contextual calibration strata (§4.2 #4).
pub fn partition_observations_by_channel(
    observations: &[ChannelReviewObservation],
) -> (Vec<ReviewObservation>, Vec<ReviewObservation>) {
    let mut sentence = Vec::new();
    let mut vocab = Vec::new();
    for item in observations {
        match item.channel {
            EvidenceChannel::SentenceProduction => sentence.push(item.observation.clone()),
            EvidenceChannel::VocabStandalone => vocab.push(item.observation.clone()),
        }
    }
    (sentence, vocab)
}

/// Build separate [`ChronologicalDataset`] instances for Track P and Track L (§4.2 #4).
pub fn partition_datasets_by_channel(
    observations: &[ChannelReviewObservation],
) -> Result<(ChronologicalDataset, ChronologicalDataset), ScheduleError> {
    let (sentence_obs, vocab_obs) = partition_observations_by_channel(observations);
    Ok((
        ChronologicalDataset::from_observations(&sentence_obs)?,
        ChronologicalDataset::from_observations(&vocab_obs)?,
    ))
}

/// Input snapshot for deterministic standalone vocabulary action selection (§4.3–§4.4).
#[derive(Debug, Clone, PartialEq)]
pub struct VocabSelectionInput<'a> {
    pub now: ClockTick,
    pub approved_vocab_count: usize,
    pub active_vocab_lps: &'a [ActiveLp],
    pub eligible_new_vocab_lps: &'a [CandidateNewLp],
    /// Combined debt budget (`projected_7d_debt_min` includes `D_7,sentence + D_7,vocab`).
    pub combined_debt_budget: DebtBudget,
    /// Combined new LPs already introduced today across both channels.
    pub combined_new_introduced_today: u32,
    /// When `true` (`MixedInterleaved`), suppress due Track L LPs with recent contextual pass.
    pub suppress_recent_production: bool,
    /// Contextual `TailFairnessCursor` passed in and returned untouched (§4.4).
    pub contextual_tail_cursor: TailFairnessCursor,
}

/// Output of [`select_vocab_action`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabSelectionResult {
    pub action: ScheduledAction,
    /// LPs suppressed due to a recent contextual `UnaidedCorrect` (in deterministic order).
    pub suppressed_by_recent_production: BTreeSet<String>,
    /// True when served strictly as optional practice while `n_new_cap == 0` or in backlog recovery.
    pub optional_practice: bool,
    /// Exact unmodified contextual `TailFairnessCursor` (standalone vocab never consumes it).
    pub contextual_tail_cursor: TailFairnessCursor,
    pub damping: DebtDamping,
    /// Effective daily new-LP cap after Option C hybrid overflow.
    pub effective_new_cap: u32,
    /// True when Option C hybrid overflow admitted this turn past `damping.new_cap`.
    pub auto_overflow_active: bool,
}

/// Deterministically select the next standalone vocabulary action on Track L without
/// mutating the contextual [`TailFairnessCursor`] or bypassing the combined `n_new_cap`.
pub fn select_vocab_action<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    ingestor: &DualTrackIngestor,
    input: &VocabSelectionInput<'_>,
) -> Result<VocabSelectionResult, ScheduleError> {
    let (res, _) = select_vocab_action_with_tail_cursor(
        scheduler,
        config,
        ingestor,
        input,
        TailFairnessCursor::new(),
    )?;
    Ok(res)
}

/// Variant of [`select_vocab_action`] that threads a standalone Track L [`TailFairnessCursor`]
/// while keeping `input.contextual_tail_cursor` untouched.
pub fn select_vocab_action_with_tail_cursor<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    ingestor: &DualTrackIngestor,
    input: &VocabSelectionInput<'_>,
    standalone_tail_cursor: TailFairnessCursor,
) -> Result<(VocabSelectionResult, TailFairnessCursor), ScheduleError> {
    select_vocab_action_with_tail_cursor_inner(
        scheduler,
        config,
        ingestor,
        input,
        standalone_tail_cursor,
        None,
    )
}

/// Variant of [`select_vocab_action_with_tail_cursor`] using `tie_ranks` as the final
/// deterministic tie-breaker when utility and unlock/due timestamps tie.
pub fn select_vocab_action_with_tail_cursor_and_tie_ranks<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    ingestor: &DualTrackIngestor,
    input: &VocabSelectionInput<'_>,
    standalone_tail_cursor: TailFairnessCursor,
    tie_ranks: &BTreeMap<String, usize>,
) -> Result<(VocabSelectionResult, TailFairnessCursor), ScheduleError> {
    select_vocab_action_with_tail_cursor_inner(
        scheduler,
        config,
        ingestor,
        input,
        standalone_tail_cursor,
        Some(tie_ranks),
    )
}

fn select_vocab_action_with_tail_cursor_inner<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    ingestor: &DualTrackIngestor,
    input: &VocabSelectionInput<'_>,
    standalone_tail_cursor: TailFairnessCursor,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> Result<(VocabSelectionResult, TailFairnessCursor), ScheduleError> {
    let mut suppressed = BTreeSet::new();
    let filtered_active: Vec<ActiveLp> = input
        .active_vocab_lps
        .iter()
        .filter(|lp| {
            if input.suppress_recent_production
                && ingestor.is_suppressed_by_recent_production(&lp.lp_id, input.now)
            {
                suppressed.insert(lp.lp_id.clone());
                false
            } else {
                true
            }
        })
        .cloned()
        .collect();

    let vocab_only_new: Vec<CandidateNewLp> = input
        .eligible_new_vocab_lps
        .iter()
        .filter(|c| {
            if c.macro_kind != LpMacroKind::Vocabulary {
                return false;
            }
            if input.suppress_recent_production
                && ingestor.is_suppressed_by_recent_production(&c.lp_id, input.now)
            {
                suppressed.insert(c.lp_id.clone());
                false
            } else {
                true
            }
        })
        .cloned()
        .collect();

    let selection_input = SelectionInput {
        now: input.now,
        approved_content_count: input.approved_vocab_count,
        active_lps: &filtered_active,
        eligible_new_lps: &vocab_only_new,
        debt_budget: input.combined_debt_budget,
        new_introduced_today: input.combined_new_introduced_today,
        // Standalone vocab never consumes the contextual G/V tail reservation cursor.
        tail_cursor: standalone_tail_cursor,
    };
    let result = match tie_ranks {
        Some(ranks) => select_action_with_tie_ranks(scheduler, config, &selection_input, ranks)?,
        None => select_action(scheduler, config, &selection_input)?,
    };

    let optional_practice = matches!(result.action, ScheduledAction::EarlyConsolidation { .. });
    Ok((
        VocabSelectionResult {
            action: result.action,
            suppressed_by_recent_production: suppressed,
            optional_practice,
            contextual_tail_cursor: input.contextual_tail_cursor,
            damping: result.damping,
            effective_new_cap: result.effective_new_cap,
            auto_overflow_active: result.auto_overflow_active,
        },
        result.next_cursor,
    ))
}

/// Bounded cadence and interference-spacing policy for automatic vocab interleaving (§4.1–§4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterleaveConfig {
    /// Minimum intervening turns between standalone drills of the same LP (`>= 2`).
    pub min_intervening_turns_same_lp: u64,
    /// Minimum contextual sentence turns between auto-interleaved standalone vocab turns.
    pub min_sentences_between_vocab: u64,
    /// Spacing window (seconds) keeping fragile confusable siblings apart on Track L (`48 h`).
    pub confusable_spacing_secs: i64,
    /// Minimum delayed recalls on at least one sibling to allow `ConfusableDisambiguation`.
    pub min_contrast_delayed_recalls: u32,
}

impl Default for InterleaveConfig {
    fn default() -> Self {
        Self {
            min_intervening_turns_same_lp: DEFAULT_MIN_INTERVENING_TURNS_SAME_LP,
            min_sentences_between_vocab: DEFAULT_MIN_SENTENCES_BETWEEN_VOCAB,
            confusable_spacing_secs: DEFAULT_CONFUSABLE_SPACING_SECS,
            min_contrast_delayed_recalls: DEFAULT_MIN_CONTRAST_DELAYED_RECALLS,
        }
    }
}

impl InterleaveConfig {
    pub fn validate(&self) -> Result<(), ScheduleError> {
        if self.confusable_spacing_secs < 0 {
            return Err(ScheduleError::InvalidConfig {
                reason: "confusable_spacing_secs must be >= 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Confusable-sibling spacing metadata for a candidate standalone vocabulary LP (§4.3 #3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VocabConfusableGuard {
    pub sibling_lp_ids: BTreeSet<String>,
    pub is_contrast_disambiguation: bool,
    pub self_delayed_recalls: u32,
}

/// Per-LP cadence metadata consulted by [`select_interleaved_vocab_action`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VocabCadenceMeta {
    /// 1-based session turn index of the most recent standalone vocab deal for this LP.
    pub last_standalone_turn: Option<u64>,
    /// Most recent timestamp this LP was dealt as standalone vocab or graded contextually.
    pub last_touched_at: Option<ClockTick>,
    pub confusable: VocabConfusableGuard,
}

/// Returns the earliest [`ClockTick`] when `guard`'s fragile-confusable 48 h spacing window
/// expires across all blocking siblings (§4.3 #3), or `None` if no sibling blocks `guard`.
pub fn confusable_spacing_until(
    config: &InterleaveConfig,
    guard: &VocabConfusableGuard,
    sibling_states: &BTreeMap<String, ConfusableSiblingState>,
) -> Option<ClockTick> {
    if config.confusable_spacing_secs <= 0 || guard.sibling_lp_ids.is_empty() {
        return None;
    }
    let mut max_until: Option<ClockTick> = None;
    for sib_id in &guard.sibling_lp_ids {
        let Some(st) = sibling_states.get(sib_id) else {
            continue;
        };
        if guard.is_contrast_disambiguation
            && (guard.self_delayed_recalls >= config.min_contrast_delayed_recalls
                || st.delayed_unaided_correct >= config.min_contrast_delayed_recalls)
        {
            continue;
        }
        if matches!(st.status, ConfusableStatus::New | ConfusableStatus::Lapsed)
            && let Some(last) = st.last_seen_at
        {
            let until = last.add_secs(config.confusable_spacing_secs);
            max_until = Some(max_until.map_or(until, |cur| cur.max(until)));
        }
    }
    max_until
}

/// Returns `true` when `guard` violates the fragile-confusable 48 h spacing window (§4.3 #3).
pub fn is_blocked_by_confusable_spacing(
    config: &InterleaveConfig,
    guard: &VocabConfusableGuard,
    sibling_states: &BTreeMap<String, ConfusableSiblingState>,
    now: ClockTick,
) -> bool {
    confusable_spacing_until(config, guard, sibling_states).is_some_and(|until| now < until)
}

/// Input snapshot for deterministic automatic vocab interleaving (§4.1–§4.4).
#[derive(Debug, Clone, PartialEq)]
pub struct InterleaveVocabInput<'a> {
    pub selection: VocabSelectionInput<'a>,
    /// Contextual sentence turns served since the last standalone vocab turn in this session.
    pub sentences_since_last_vocab: u64,
    /// Total turns (sentence + standalone vocab) served so far in this session.
    pub total_turns_in_session: u64,
    /// True when the immediately preceding turn in this session was a standalone vocab turn.
    pub last_deal_was_vocab: bool,
    /// True when at least one contextual sentence prompt is available to deal instead.
    pub sentence_content_available: bool,
    /// True when available contextual sentences have active work (`DueReview` / `IntroduceNew`),
    /// rather than only `EarlyConsolidation` fallback.
    pub sentence_has_active_work: bool,
    /// When `true` and contextual sentences are available, `EarlyConsolidation` defers back
    /// to contextual sentences so only genuinely due or newly eligible Track L LPs interleave.
    pub defer_early_consolidation_to_sentences: bool,
    pub cadence_by_lp: &'a BTreeMap<String, VocabCadenceMeta>,
    pub sibling_states: &'a BTreeMap<String, ConfusableSiblingState>,
}

/// Reason [`select_interleaved_vocab_action`] deferred back to contextual sentence production.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterleaveSkipReason {
    CadenceRatio,
    NoEligibleVocab,
    EarlyConsolidationDeferred,
}

/// Deterministic decision emitted by [`select_interleaved_vocab_action`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterleaveVocabDecision {
    pub deal_vocab: bool,
    pub skip_reason: Option<InterleaveSkipReason>,
    pub selection: Option<VocabSelectionResult>,
    pub blocked_by_cadence: BTreeSet<String>,
    pub blocked_by_confusable: BTreeSet<String>,
}

/// Deterministically decide whether the next turn should be an auto-interleaved standalone
/// vocabulary drill and, if so, which Track L LP to serve via [`select_vocab_action`].
///
/// Enforces bounded vocab-to-sentence cadence (no back-to-back vocab storms), `t_min_same_day`
/// cooldown, `>= 2` intervening turns between standalone drills of the same LP, `ConfusableLink`
/// 48 h spacing, contextual-pass suppression, combined `D_7,total` / `n_new_cap`, and strict
/// `TailFairnessCursor` preservation.
pub fn select_interleaved_vocab_action<S: Scheduler + ?Sized>(
    scheduler: &S,
    selector_config: &SelectorConfig,
    interleave_config: &InterleaveConfig,
    ingestor: &DualTrackIngestor,
    input: &InterleaveVocabInput<'_>,
) -> Result<InterleaveVocabDecision, ScheduleError> {
    let (decision, _) = select_interleaved_vocab_action_with_tail_cursor(
        scheduler,
        selector_config,
        interleave_config,
        ingestor,
        input,
        TailFairnessCursor::new(),
    )?;
    Ok(decision)
}

/// Variant of [`select_interleaved_vocab_action`] that threads a persistent standalone-vocab
/// [`TailFairnessCursor`] across interleaved vocab admissions while leaving the contextual G/V
/// tail reservation cursor untouched.
pub fn select_interleaved_vocab_action_with_tail_cursor<S: Scheduler + ?Sized>(
    scheduler: &S,
    selector_config: &SelectorConfig,
    interleave_config: &InterleaveConfig,
    ingestor: &DualTrackIngestor,
    input: &InterleaveVocabInput<'_>,
    standalone_tail_cursor: TailFairnessCursor,
) -> Result<(InterleaveVocabDecision, TailFairnessCursor), ScheduleError> {
    select_interleaved_vocab_action_with_tail_cursor_inner(
        scheduler,
        selector_config,
        interleave_config,
        ingestor,
        input,
        standalone_tail_cursor,
        None,
    )
}

/// Variant of [`select_interleaved_vocab_action_with_tail_cursor`] using `tie_ranks` as the
/// final deterministic tie-breaker when utility and unlock/due timestamps tie.
pub fn select_interleaved_vocab_action_with_tail_cursor_and_tie_ranks<S: Scheduler + ?Sized>(
    scheduler: &S,
    selector_config: &SelectorConfig,
    interleave_config: &InterleaveConfig,
    ingestor: &DualTrackIngestor,
    input: &InterleaveVocabInput<'_>,
    standalone_tail_cursor: TailFairnessCursor,
    tie_ranks: &BTreeMap<String, usize>,
) -> Result<(InterleaveVocabDecision, TailFairnessCursor), ScheduleError> {
    select_interleaved_vocab_action_with_tail_cursor_inner(
        scheduler,
        selector_config,
        interleave_config,
        ingestor,
        input,
        standalone_tail_cursor,
        Some(tie_ranks),
    )
}

fn select_interleaved_vocab_action_with_tail_cursor_inner<S: Scheduler + ?Sized>(
    scheduler: &S,
    selector_config: &SelectorConfig,
    interleave_config: &InterleaveConfig,
    ingestor: &DualTrackIngestor,
    input: &InterleaveVocabInput<'_>,
    standalone_tail_cursor: TailFairnessCursor,
    tie_ranks: Option<&BTreeMap<String, usize>>,
) -> Result<(InterleaveVocabDecision, TailFairnessCursor), ScheduleError> {
    selector_config.validate()?;
    interleave_config.validate()?;

    let active_sentences = input.sentence_content_available && input.sentence_has_active_work;
    if active_sentences
        && (input.last_deal_was_vocab
            || input.sentences_since_last_vocab < interleave_config.min_sentences_between_vocab)
    {
        return Ok((
            InterleaveVocabDecision {
                deal_vocab: false,
                skip_reason: Some(InterleaveSkipReason::CadenceRatio),
                selection: None,
                blocked_by_cadence: BTreeSet::new(),
                blocked_by_confusable: BTreeSet::new(),
            },
            standalone_tail_cursor,
        ));
    }

    let mut blocked_by_cadence = BTreeSet::new();
    let mut blocked_by_confusable = BTreeSet::new();

    let mut allow_lp = |lp_id: &str| -> bool {
        let Some(meta) = input.cadence_by_lp.get(lp_id) else {
            return true;
        };
        if active_sentences
            && let Some(last_turn) = meta.last_standalone_turn
            && input.total_turns_in_session.saturating_sub(last_turn)
                < interleave_config.min_intervening_turns_same_lp
        {
            blocked_by_cadence.insert(lp_id.to_owned());
            return false;
        }
        if let Some(touched) = meta.last_touched_at
            && input.selection.now.elapsed_secs_since(touched) < selector_config.t_min_same_day_secs
        {
            blocked_by_cadence.insert(lp_id.to_owned());
            return false;
        }
        if is_blocked_by_confusable_spacing(
            interleave_config,
            &meta.confusable,
            input.sibling_states,
            input.selection.now,
        ) {
            blocked_by_confusable.insert(lp_id.to_owned());
            return false;
        }
        true
    };

    let mut filtered_active: Vec<ActiveLp> = input
        .selection
        .active_vocab_lps
        .iter()
        .filter(|lp| allow_lp(&lp.lp_id))
        .cloned()
        .collect();
    let mut filtered_new: Vec<CandidateNewLp> = input
        .selection
        .eligible_new_vocab_lps
        .iter()
        .filter(|c| allow_lp(&c.lp_id))
        .cloned()
        .collect();

    if filtered_active.is_empty() && filtered_new.is_empty() {
        if input.sentence_content_available
            || (input.selection.active_vocab_lps.is_empty()
                && input.selection.eligible_new_vocab_lps.is_empty())
        {
            return Ok((
                InterleaveVocabDecision {
                    deal_vocab: false,
                    skip_reason: Some(InterleaveSkipReason::NoEligibleVocab),
                    selection: None,
                    blocked_by_cadence,
                    blocked_by_confusable,
                },
                standalone_tail_cursor,
            ));
        }
        // Sentence catalog is empty and all vocab items are inside cooldown/spacing:
        // allow `select_vocab_action` to fall back to `EarlyConsolidation` instead of idling.
        filtered_active = input.selection.active_vocab_lps.to_vec();
        filtered_new = input.selection.eligible_new_vocab_lps.to_vec();
    }

    let mut filtered_selection = input.selection.clone();
    filtered_selection.active_vocab_lps = &filtered_active;
    filtered_selection.eligible_new_vocab_lps = &filtered_new;

    let (result, next_tail_cursor) = select_vocab_action_with_tail_cursor_inner(
        scheduler,
        selector_config,
        ingestor,
        &filtered_selection,
        standalone_tail_cursor,
        tie_ranks,
    )?;
    let (deal_vocab, skip_reason) = match result.action {
        ScheduledAction::DueReview { .. } | ScheduledAction::IntroduceNew { .. } => (true, None),
        ScheduledAction::EarlyConsolidation { .. } => {
            if input.sentence_content_available && input.defer_early_consolidation_to_sentences {
                (
                    false,
                    Some(InterleaveSkipReason::EarlyConsolidationDeferred),
                )
            } else {
                (true, None)
            }
        }
        ScheduledAction::DeploymentMisconfigured { .. } => {
            (false, Some(InterleaveSkipReason::NoEligibleVocab))
        }
    };

    Ok((
        InterleaveVocabDecision {
            deal_vocab,
            skip_reason,
            selection: Some(result),
            blocked_by_cadence,
            blocked_by_confusable,
        },
        next_tail_cursor,
    ))
}
