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
    ActiveLp, CandidateNewLp, ChronologicalDataset, ClockTick, DebtBudget, DebtDamping,
    DueDebtItem, EvidenceEvent, EvidenceIngestor, EvidenceKind, IngestionOutcome, LpMacroKind,
    LpRecord, Rating, ReviewObservation, SECONDS_PER_DAY, ScheduleError, ScheduleOutcome,
    ScheduledAction, Scheduler, SelectionInput, SelectorConfig, TailFairnessCursor,
    project_7d_debt_minutes, select_action,
};

/// Empirical expected active seconds per standalone vocabulary turn (`5.0 s [prov]`).
pub const DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS: f64 = 5.0;

/// Empirical expected active seconds per contextual sentence turn (`12.0 s [prov]`).
pub const DEFAULT_CONTEXTUAL_EXPECTED_ACTIVE_SECS: f64 = 12.0;

/// Minimum contextual-to-standalone deduplication suppression window (`24 h [prov]`).
pub const DEFAULT_DEDUP_MIN_SUPPRESSION_SECS: i64 = 86_400;

/// Minimum consecutive Track L lapses before emitting a bounded contextual reinforcement bonus.
pub const DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD: u32 = 2;

/// Bounded additive utility weight for contextual reinforcement after Track L lapses (`[prov]`).
pub const DEFAULT_REINFORCEMENT_BONUS_WEIGHT: f64 = 0.15;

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
        let outcome = self.production.ingest(scheduler, event)?;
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
        now.elapsed_secs_since(last_prod) < window_secs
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
        let sentence_items: Vec<DueDebtItem<'_>> = self
            .production
            .records()
            .values()
            .map(|rec| DueDebtItem {
                state: &rec.state,
                last_review_at: rec.last_review_at,
                due_at: rec.raw_due_at,
                expected_active_secs: sentence_expected_secs,
            })
            .collect();
        let vocab_items: Vec<DueDebtItem<'_>> = self
            .standalone_records
            .values()
            .map(|rec| DueDebtItem {
                state: &rec.state,
                last_review_at: rec.last_review_at,
                due_at: rec.raw_due_at,
                expected_active_secs: vocab_expected_secs,
            })
            .collect();
        let sentence_minutes =
            project_7d_debt_minutes(scheduler, &sentence_items, now, lapse_cost_multiplier)?;
        let vocab_standalone_minutes =
            project_7d_debt_minutes(scheduler, &vocab_items, now, lapse_cost_multiplier)?;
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
}

/// Deterministically select the next standalone vocabulary action on Track L without
/// mutating the contextual [`TailFairnessCursor`] or bypassing the combined `n_new_cap`.
pub fn select_vocab_action<S: Scheduler + ?Sized>(
    scheduler: &S,
    config: &SelectorConfig,
    ingestor: &DualTrackIngestor,
    input: &VocabSelectionInput<'_>,
) -> Result<VocabSelectionResult, ScheduleError> {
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
        .filter(|c| c.macro_kind == LpMacroKind::Vocabulary)
        .cloned()
        .collect();

    let result = select_action(
        scheduler,
        config,
        &SelectionInput {
            now: input.now,
            approved_content_count: input.approved_vocab_count,
            active_lps: &filtered_active,
            eligible_new_lps: &vocab_only_new,
            debt_budget: input.combined_debt_budget,
            new_introduced_today: input.combined_new_introduced_today,
            // Standalone vocab never consumes the contextual G/V tail reservation cursor.
            tail_cursor: TailFairnessCursor::new(),
        },
    )?;

    let optional_practice = matches!(result.action, ScheduledAction::EarlyConsolidation { .. });
    Ok(VocabSelectionResult {
        action: result.action,
        suppressed_by_recent_production: suppressed,
        optional_practice,
        contextual_tail_cursor: input.contextual_tail_cursor,
        damping: result.damping,
    })
}
