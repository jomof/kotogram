use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    ClockTick, EvidenceEvent, EvidenceKind, Rating, ScheduleError, ScheduleOutcome, Scheduler,
    SchedulerState,
};

/// Materialized per-LP scheduling record stored by [`EvidenceIngestor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LpRecord {
    pub state: SchedulerState,
    pub last_review_at: ClockTick,
    pub raw_due_at: ClockTick,
    pub next_eligible_at: ClockTick,
    pub last_interval_days: f32,
    pub last_s90_days: f32,
    pub review_count: u64,
    pub unaided_correct_count: u64,
    pub unaided_error_count: u64,
}

/// Outcome returned by [`EvidenceIngestor::ingest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum IngestionOutcome {
    /// Memory state was updated from an unaided observation.
    Updated {
        rating: Rating,
        elapsed_days: f32,
        outcome: ScheduleOutcome,
    },
    /// Non-evidence kind recorded in the deduplication table without touching memory.
    IgnoredNonEvidence { kind: EvidenceKind },
    /// Duplicate `(opportunity_id, lp_id)` rejected to enforce idempotency and
    /// retry immutability (`srs-scheduler.md` §3.1).
    Duplicate {
        first_kind: EvidenceKind,
        ignored_kind: EvidenceKind,
    },
}

/// Deterministic, idempotent evidence reducer keyed by `(opportunity_id, lp_id)`.
///
/// Distinct prompt instances (such as an introductory example vs. its immediate
/// independent probe) must use distinct `opportunity_id` values. Once an
/// `(opportunity_id, lp_id)` pair is observed, subsequent events with the same
/// key are ignored so retries and hints cannot erase or upgrade the first record.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EvidenceIngestor {
    seen: BTreeMap<(String, String), EvidenceKind>,
    records: BTreeMap<String, LpRecord>,
}

impl EvidenceIngestor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingest one evidence event against `scheduler`.
    pub fn ingest<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &EvidenceEvent,
    ) -> Result<IngestionOutcome, ScheduleError> {
        self.ingest_with_policy(scheduler, event, None, false)
    }

    /// Ingest one evidence event against `scheduler` with explicit D35 policy controls.
    ///
    /// - `rating_override`: when `Some(rating)` and `event.kind.to_rating().is_some()`,
    ///   steps `scheduler` using `rating` (e.g. `Rating::Hard` on post-struggle `UnaidedCorrect`).
    /// - `allow_assisted_to_error`: when `true`, an existing `AssistedOrHint` entry for
    ///   `(opportunity_id, lp_id)` may be upgraded to `UnaidedError` (since `AssistedOrHint`
    ///   never touched `records`), while `UnaidedCorrect` and `UnaidedError` remain immutable.
    pub fn ingest_with_policy<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &EvidenceEvent,
        rating_override: Option<Rating>,
        allow_assisted_to_error: bool,
    ) -> Result<IngestionOutcome, ScheduleError> {
        let key = (event.opportunity_id.clone(), event.lp_id.clone());
        if let Some(&first_kind) = self.seen.get(&key) {
            let allow_upgrade = allow_assisted_to_error
                && first_kind == EvidenceKind::AssistedOrHint
                && event.kind == EvidenceKind::UnaidedError;
            if !allow_upgrade {
                return Ok(IngestionOutcome::Duplicate {
                    first_kind,
                    ignored_kind: event.kind,
                });
            }
        }

        let Some(base_rating) = event.kind.to_rating() else {
            self.seen.insert(key, event.kind);
            return Ok(IngestionOutcome::IgnoredNonEvidence { kind: event.kind });
        };
        let rating = rating_override.unwrap_or(base_rating);

        let (previous_state, elapsed_days) = match self.records.get(&event.lp_id) {
            Some(record) => (
                Some(&record.state),
                event.tick.elapsed_days_since(record.last_review_at),
            ),
            None => (None, 0.0),
        };

        let outcome = scheduler.schedule(previous_state, rating, elapsed_days, event.tick)?;

        let is_pass = rating != Rating::Again;
        let is_error = rating == Rating::Again;
        let (review_count, unaided_correct_count, unaided_error_count) =
            match self.records.get(&event.lp_id) {
                Some(prev) => (
                    prev.review_count + 1,
                    prev.unaided_correct_count + u64::from(is_pass),
                    prev.unaided_error_count + u64::from(is_error),
                ),
                None => (1, u64::from(is_pass), u64::from(is_error)),
            };

        self.seen.insert(key, event.kind);
        self.records.insert(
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

        Ok(IngestionOutcome::Updated {
            rating,
            elapsed_days,
            outcome,
        })
    }

    /// Ingest a D43 implicit credit for an overdue, cleanly-filled supporting LP (`ExposedOnly`).
    ///
    /// Never initializes a brand-new `LpRecord` when none exists and never accepts
    /// `Rating::Again`. Preserves `event.kind` in `seen` for auditability.
    pub fn ingest_implicit_credit<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        event: &EvidenceEvent,
        rating: Rating,
    ) -> Result<IngestionOutcome, ScheduleError> {
        if rating == Rating::Again {
            return Err(ScheduleError::InvalidConfig {
                reason: "implicit supporting credit must not apply Rating::Again".to_string(),
            });
        }
        let key = (event.opportunity_id.clone(), event.lp_id.clone());
        if let Some(&first_kind) = self.seen.get(&key) {
            return Ok(IngestionOutcome::Duplicate {
                first_kind,
                ignored_kind: event.kind,
            });
        }
        let Some(prev) = self.records.get(&event.lp_id) else {
            self.seen.insert(key, event.kind);
            return Ok(IngestionOutcome::IgnoredNonEvidence { kind: event.kind });
        };

        let elapsed_days = event.tick.elapsed_days_since(prev.last_review_at);
        let outcome = scheduler.schedule(Some(&prev.state), rating, elapsed_days, event.tick)?;
        let updated = LpRecord {
            state: outcome.state,
            last_review_at: event.tick,
            raw_due_at: outcome.raw_due_at,
            next_eligible_at: outcome.next_eligible_at,
            last_interval_days: outcome.interval_days,
            last_s90_days: outcome.s90_days,
            review_count: prev.review_count + 1,
            unaided_correct_count: prev.unaided_correct_count + 1,
            unaided_error_count: prev.unaided_error_count,
        };
        self.seen.insert(key, event.kind);
        self.records.insert(event.lp_id.clone(), updated);

        Ok(IngestionOutcome::Updated {
            rating,
            elapsed_days,
            outcome,
        })
    }

    /// Ingest a shared [`kg_contracts::EvidenceRecord`] under `opportunity_id`.
    pub fn ingest_contract_record<S: Scheduler + ?Sized>(
        &mut self,
        scheduler: &S,
        opportunity_id: impl Into<String>,
        record: &kg_contracts::EvidenceRecord,
    ) -> Result<IngestionOutcome, ScheduleError> {
        let event = EvidenceEvent::from_contract_record(opportunity_id, record);
        self.ingest(scheduler, &event)
    }

    /// Look up the materialized scheduling record for `lp_id`.
    pub fn record(&self, lp_id: &str) -> Option<&LpRecord> {
        self.records.get(lp_id)
    }

    /// Look up the materialized scheduling record for a typed [`kg_contracts::LpId`].
    pub fn record_by_lp(&self, lp_id: &kg_contracts::LpId) -> Option<&LpRecord> {
        self.records.get(lp_id.as_str())
    }

    /// All materialized LP records in deterministic `lp_id` order.
    pub fn records(&self) -> &BTreeMap<String, LpRecord> {
        &self.records
    }

    /// Seed a placed LP record only when `lp_id` has no existing organic record
    /// (`organic-wins` invariant: never overwrites organic memory).
    pub fn seed_placed_record_if_absent(&mut self, lp_id: &str, record: LpRecord) -> bool {
        if self.records.contains_key(lp_id) {
            return false;
        }
        self.records.insert(lp_id.to_owned(), record);
        true
    }

    /// Pull `raw_due_at` forward for an existing placed LP during bounded neighbor re-check.
    pub fn pull_due_forward(&mut self, lp_id: &str, new_raw_due_at: ClockTick) -> bool {
        let Some(rec) = self.records.get_mut(lp_id) else {
            return false;
        };
        if new_raw_due_at < rec.raw_due_at {
            rec.raw_due_at = new_raw_due_at;
            return true;
        }
        false
    }

    /// Number of distinct `(opportunity_id, lp_id)` keys seen.
    pub fn seen_count(&self) -> usize {
        self.seen.len()
    }

    /// Return the first recorded `EvidenceKind` for `(opportunity_id, lp_id)`.
    pub fn seen_kind(&self, opportunity_id: &str, lp_id: &str) -> Option<EvidenceKind> {
        self.seen
            .get(&(opportunity_id.to_string(), lp_id.to_string()))
            .copied()
    }
}
