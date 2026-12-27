//! Deterministic event-replay reclassification for `abstain_unseen_alt` challenges
//! (`docs/spec/srs-scheduler.md` §3.1, `R8-SRS-14`).
//!
//! When a learner challenges an unparsed alternative, the event log records
//! [`EvidenceKind::AbstainUnseenAlt`] (neutral, zero SRS update). If a curator
//! later approves the alternative, this module deterministically replays the
//! append-only log in `(tick, event_seq)` order, substituting only the approved
//! `AbstainUnseenAlt` entry with [`EvidenceKind::UnaidedCorrect`] (or
//! [`EvidenceKind::ExposedOnly`] when the target LP was bypassed) and rebuilding
//! all downstream `MemoryState` records from scratch.
//!
//! Non-`AbstainUnseenAlt` records (including `UnaidedError`) are strictly
//! rejected so reclassification can never launder retries or erase lapses.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{EvidenceEvent, EvidenceIngestor, EvidenceKind, ScheduleError, Scheduler};

/// Append-only evidence log entry carrying a unique monotonic `event_seq`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoggedEvidenceEvent {
    pub event_seq: u64,
    pub event: EvidenceEvent,
}

impl LoggedEvidenceEvent {
    /// Construct from a shared [`kg_contracts::EvidenceRecord`].
    pub fn from_contract_record(
        event_seq: u64,
        opportunity_id: impl Into<String>,
        record: &kg_contracts::EvidenceRecord,
    ) -> Self {
        Self {
            event_seq,
            event: EvidenceEvent::from_contract_record(opportunity_id, record),
        }
    }
}

/// Curator adjudication outcome for a pending `abstain_unseen_alt` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuratorResolution {
    /// Approved alternative satisfied the probed target LP -> `unaided_correct`.
    ApprovedTargetUnaided,
    /// Approved alternative bypassed the probed target LP -> `exposed_only`.
    ApprovedTargetBypassed,
    /// Still pending or rejected -> remains neutral `abstain_unseen_alt`.
    PendingOrRejected,
}

impl CuratorResolution {
    /// Target [`EvidenceKind`] emitted during replay.
    pub const fn to_evidence_kind(self) -> EvidenceKind {
        match self {
            Self::ApprovedTargetUnaided => EvidenceKind::UnaidedCorrect,
            Self::ApprovedTargetBypassed => EvidenceKind::ExposedOnly,
            Self::PendingOrRejected => EvidenceKind::AbstainUnseenAlt,
        }
    }
}

/// Reclassification decision targeting a single `(opportunity_id, lp_id)` pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChallengeReclassification {
    pub opportunity_id: String,
    pub lp_id: String,
    pub resolution: CuratorResolution,
    /// Sequence number ordering multiple decisions for the same challenge key.
    pub decided_at_seq: u64,
}

/// Record of one reclassification resolved during replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedReclassification {
    pub opportunity_id: String,
    pub lp_id: String,
    pub original_kind: EvidenceKind,
    pub reclassified_kind: EvidenceKind,
    pub resolution: CuratorResolution,
    pub decided_at_seq: u64,
}

/// Output of [`replay_with_reclassifications`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReclassificationReport {
    /// Materialized ingestor state rebuilt deterministically from the full log.
    pub ingestor: EvidenceIngestor,
    /// Effective reclassifications sorted by `(opportunity_id, lp_id)`.
    pub applied: Vec<AppliedReclassification>,
    /// LPs whose effective first `EvidenceKind` changed (triggering downstream rebuild).
    pub rebuilt_lp_ids: BTreeSet<String>,
}

/// Deterministically replay `log` in `(event.tick, event_seq)` order, applying
/// validated curator `reclassifications` and rebuilding downstream `MemoryState`.
///
/// Errors if:
/// - `log` contains duplicate `event_seq` values.
/// - `reclassifications` contains two entries with the same
///   `(opportunity_id, lp_id, decided_at_seq)` and differing resolutions.
/// - A reclassification targets an `(opportunity_id, lp_id)` absent from `log`.
/// - A reclassification targets an `(opportunity_id, lp_id)` whose first recorded
///   kind is not [`EvidenceKind::AbstainUnseenAlt`].
pub fn replay_with_reclassifications<S: Scheduler + ?Sized>(
    scheduler: &S,
    log: &[LoggedEvidenceEvent],
    reclassifications: &[ChallengeReclassification],
) -> Result<ReclassificationReport, ScheduleError> {
    let mut sorted: Vec<&LoggedEvidenceEvent> = log.iter().collect();
    sorted.sort_by(|a, b| {
        a.event
            .tick
            .cmp(&b.event.tick)
            .then_with(|| a.event_seq.cmp(&b.event_seq))
    });

    let mut seen_seqs = BTreeSet::new();
    for entry in &sorted {
        if !seen_seqs.insert(entry.event_seq) {
            return Err(ScheduleError::InvalidReclassification {
                reason: format!("duplicate event_seq {} in evidence log", entry.event_seq),
            });
        }
    }

    // Resolve the latest decision per (opportunity_id, lp_id).
    let mut effective_decisions: BTreeMap<(String, String), (u64, CuratorResolution)> =
        BTreeMap::new();
    for decision in reclassifications {
        let key = (decision.opportunity_id.clone(), decision.lp_id.clone());
        match effective_decisions.get(&key).copied() {
            Some((prev_seq, prev_res)) if prev_seq == decision.decided_at_seq => {
                if prev_res != decision.resolution {
                    return Err(ScheduleError::InvalidReclassification {
                        reason: format!(
                            "conflicting resolutions for ({}, {}) at decided_at_seq {}",
                            decision.opportunity_id, decision.lp_id, decision.decided_at_seq
                        ),
                    });
                }
            }
            Some((prev_seq, _)) if decision.decided_at_seq < prev_seq => {}
            _ => {
                effective_decisions.insert(key, (decision.decided_at_seq, decision.resolution));
            }
        }
    }

    // Validate every decision against the first canonical event for its key.
    let mut first_kinds: BTreeMap<(String, String), EvidenceKind> = BTreeMap::new();
    for entry in &sorted {
        let key = (
            entry.event.opportunity_id.clone(),
            entry.event.lp_id.clone(),
        );
        first_kinds.entry(key).or_insert(entry.event.kind);
    }

    let mut applied = Vec::with_capacity(effective_decisions.len());
    let mut rebuilt_lp_ids = BTreeSet::new();
    for ((opportunity_id, lp_id), (decided_at_seq, resolution)) in &effective_decisions {
        let key = (opportunity_id.clone(), lp_id.clone());
        let Some(&original_kind) = first_kinds.get(&key) else {
            return Err(ScheduleError::InvalidReclassification {
                reason: format!(
                    "reclassification target ({opportunity_id}, {lp_id}) not found in log"
                ),
            });
        };
        if original_kind != EvidenceKind::AbstainUnseenAlt {
            return Err(ScheduleError::InvalidReclassification {
                reason: format!(
                    "cannot reclassify ({opportunity_id}, {lp_id}): first recorded kind is \
                     {original_kind:?}, expected AbstainUnseenAlt"
                ),
            });
        }
        let reclassified_kind = resolution.to_evidence_kind();
        if reclassified_kind != original_kind {
            rebuilt_lp_ids.insert(lp_id.clone());
        }
        applied.push(AppliedReclassification {
            opportunity_id: opportunity_id.clone(),
            lp_id: lp_id.clone(),
            original_kind,
            reclassified_kind,
            resolution: *resolution,
            decided_at_seq: *decided_at_seq,
        });
    }

    let mut ingestor = EvidenceIngestor::new();
    for entry in sorted {
        let key = (
            entry.event.opportunity_id.clone(),
            entry.event.lp_id.clone(),
        );
        let mut effective_event = entry.event.clone();
        if let Some(&(_, resolution)) = effective_decisions.get(&key) {
            // Only the first occurrence matters because EvidenceIngestor deduplicates
            // subsequent events with the same (opportunity_id, lp_id).
            effective_event.kind = resolution.to_evidence_kind();
        }
        ingestor.ingest(scheduler, &effective_event)?;
    }

    Ok(ReclassificationReport {
        ingestor,
        applied,
        rebuilt_lp_ids,
    })
}
