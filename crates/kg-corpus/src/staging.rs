use crate::error::CorpusError;
use crate::snapshot::{ApprovedSentence, CorpusSnapshot, HoldoutWall};
use crate::ticket::TicketQueue;
use crate::types::{
    canonical_content_hash, validate_span_bindings, ContentHash, ContentOrigin, DataRightsTag,
    DraftId, EditionId, Formality, LinguisticValidity, LpId, LpSpanBinding, PoolKind, Provenance,
    ReviewChecklist, SentenceId, SnapshotDigest, TicketId,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Candidate sentence submitted to the mutable staging queue awaiting independent review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftCandidate {
    pub draft_id: DraftId,
    pub ticket_id: Option<TicketId>,
    pub sentence_id: SentenceId,
    pub edition: EditionId,
    pub pool: PoolKind,
    pub surface: String,
    pub anchor_lps: BTreeSet<LpId>,
    pub lp_bindings: Vec<LpSpanBinding>,
    pub formality: Formality,
    pub stance_tags: BTreeSet<String>,
    pub linguistic_validity: LinguisticValidity,
    pub origin: ContentOrigin,
    pub rights: DataRightsTag,
}

/// Specific gate failures causing a staged draft to be rejected and quarantined.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RejectionReason {
    SelfApprovalForbidden {
        actor_id: String,
    },
    UnauthorizedAuthorForProduction,
    RestrictedDataRights {
        source_dataset: String,
        reason: String,
    },
    HoldoutWallViolation {
        detail: String,
    },
    LinguisticValidityFailed {
        actual: LinguisticValidity,
    },
    InvalidSpanProof {
        detail: String,
    },
    DuplicateContentInLiveOrStaging {
        existing_id: SentenceId,
    },
    DuplicateSentenceId {
        sentence_id: SentenceId,
    },
    IncompleteReviewChecklist {
        missing: Vec<String>,
    },
    EditionMismatch {
        expected: EditionId,
        actual: EditionId,
    },
    ReviewerRejected {
        note: String,
    },
}

/// Lifecycle state of a draft inside the mutable staging queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum DraftState {
    PendingReview,
    RejectedQuarantined {
        reviewer_id: String,
        reasons: Vec<RejectionReason>,
    },
    ApprovedForPromotion {
        reviewer_id: String,
        review_checks: ReviewChecklist,
    },
    Promoted {
        snapshot_version: u64,
        snapshot_digest: SnapshotDigest,
    },
}

/// Stored staging record keeping full audit lineage (including quarantined rejections).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedRecord {
    pub candidate: DraftCandidate,
    pub content_hash: ContentHash,
    pub state: DraftState,
}

/// Summary returned by the single-publisher promotion transaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionReport {
    pub previous_version: u64,
    pub new_version: u64,
    pub new_digest: SnapshotDigest,
    pub promoted_sentence_ids: Vec<SentenceId>,
    pub fulfilled_ticket_ids: Vec<TicketId>,
    pub quarantined_during_promotion: Vec<DraftId>,
}

/// Mutable staging & promotion queue strictly segregated from immutable live snapshots.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagingQueue {
    records: BTreeMap<DraftId, StagedRecord>,
}

impl StagingQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a newly generated draft into staging (`PendingReview`).
    /// Does NOT touch the immutable live snapshot.
    pub fn submit_draft(
        &mut self,
        candidate: DraftCandidate,
        tickets: &mut TicketQueue,
    ) -> Result<DraftId, CorpusError> {
        if self.records.contains_key(&candidate.draft_id) {
            return Err(CorpusError::DuplicateDraftId {
                draft_id: candidate.draft_id,
            });
        }
        let draft_id = candidate.draft_id.clone();
        if let Some(ticket_id) = &candidate.ticket_id {
            tickets.attach_draft(ticket_id, draft_id.clone());
        }
        let content_hash = canonical_content_hash(&candidate.surface);
        self.records.insert(
            draft_id.clone(),
            StagedRecord {
                candidate,
                content_hash,
                state: DraftState::PendingReview,
            },
        );
        Ok(draft_id)
    }

    /// Explicitly rejects a pending draft and quarantines it in staging.
    /// Reopens any linked ticket that has no remaining pending drafts.
    pub fn reject_draft(
        &mut self,
        draft_id: &DraftId,
        reviewer_id: impl Into<String>,
        reasons: Vec<RejectionReason>,
        tickets: &mut TicketQueue,
    ) -> Result<(), CorpusError> {
        let reviewer_id = reviewer_id.into();
        if reviewer_id.trim().is_empty() {
            return Err(CorpusError::EmptyReviewerId);
        }
        let record = self
            .records
            .get_mut(draft_id)
            .ok_or_else(|| CorpusError::DraftNotFound {
                draft_id: draft_id.clone(),
            })?;
        if !matches!(record.state, DraftState::PendingReview) {
            return Err(CorpusError::InvalidDraftTransition {
                draft_id: draft_id.clone(),
                current: state_label(&record.state).to_string(),
                attempted: "rejected_quarantined".to_string(),
            });
        }
        let final_reasons = if reasons.is_empty() {
            vec![RejectionReason::ReviewerRejected {
                note: "rejected by independent reviewer".to_string(),
            }]
        } else {
            reasons
        };
        record.state = DraftState::RejectedQuarantined {
            reviewer_id,
            reasons: final_reasons,
        };
        if let Some(ticket_id) = &record.candidate.ticket_id {
            tickets.on_draft_rejected(ticket_id, draft_id);
        }
        Ok(())
    }

    /// Independently reviews and approves a pending draft for the next snapshot promotion.
    ///
    /// Enforces all hard gates (independent reviewer != author, review checklist, edition,
    /// holdout wall, linguistic validity, rights, policy, span proofs, and deduplication).
    /// Any gate violation atomically quarantines the draft and returns `Err(reasons)`.
    pub fn approve_draft(
        &mut self,
        draft_id: &DraftId,
        reviewer_id: impl Into<String>,
        checklist: ReviewChecklist,
        live_snapshot: &CorpusSnapshot,
        holdout: &HoldoutWall,
        tickets: &mut TicketQueue,
    ) -> Result<(), CorpusError> {
        let reviewer_id = reviewer_id.into();
        if reviewer_id.trim().is_empty() {
            return Err(CorpusError::EmptyReviewerId);
        }

        // Snapshot existing approved-for-promotion sentence IDs and content hashes to catch
        // intra-batch collisions before taking mutable borrow of target record.
        let mut staged_approved_ids: BTreeSet<SentenceId> = BTreeSet::new();
        let mut staged_approved_hashes: BTreeMap<ContentHash, SentenceId> = BTreeMap::new();
        for (id, rec) in &self.records {
            if id != draft_id && matches!(rec.state, DraftState::ApprovedForPromotion { .. }) {
                staged_approved_ids.insert(rec.candidate.sentence_id.clone());
                staged_approved_hashes
                    .insert(rec.content_hash.clone(), rec.candidate.sentence_id.clone());
            }
        }

        let record = self
            .records
            .get_mut(draft_id)
            .ok_or_else(|| CorpusError::DraftNotFound {
                draft_id: draft_id.clone(),
            })?;
        if !matches!(record.state, DraftState::PendingReview) {
            return Err(CorpusError::InvalidDraftTransition {
                draft_id: draft_id.clone(),
                current: state_label(&record.state).to_string(),
                attempted: "approved_for_promotion".to_string(),
            });
        }

        let failures = evaluate_approval_gates(
            &record.candidate,
            &record.content_hash,
            &reviewer_id,
            &checklist,
            live_snapshot,
            holdout,
            &staged_approved_ids,
            &staged_approved_hashes,
        );

        if !failures.is_empty() {
            record.state = DraftState::RejectedQuarantined {
                reviewer_id,
                reasons: failures.clone(),
            };
            if let Some(ticket_id) = &record.candidate.ticket_id {
                tickets.on_draft_rejected(ticket_id, draft_id);
            }
            return Err(CorpusError::PromotionBlocked {
                draft_id: draft_id.clone(),
                reasons: failures,
            });
        }

        record.state = DraftState::ApprovedForPromotion {
            reviewer_id,
            review_checks: checklist,
        };
        Ok(())
    }

    /// Single-publisher transaction: promotes all `ApprovedForPromotion` drafts into
    /// a brand-new immutable `CorpusSnapshot` (`version + 1`).
    ///
    /// Re-verifies every draft against the live snapshot and holdout wall before publishing.
    /// Any draft invalidated since approval (e.g., new holdout added) is quarantined without
    /// corrupting the snapshot.
    pub fn promote_approved(
        &mut self,
        current_snapshot: &CorpusSnapshot,
        holdout: &HoldoutWall,
        tickets: &mut TicketQueue,
    ) -> Result<(CorpusSnapshot, PromotionReport), CorpusError> {
        let mut to_promote: Vec<(DraftId, ApprovedSentence, Option<TicketId>)> = Vec::new();
        let mut quarantined_during_promotion: Vec<DraftId> = Vec::new();
        let mut batch_ids: BTreeSet<SentenceId> = BTreeSet::new();
        let mut batch_hashes: BTreeMap<ContentHash, SentenceId> = BTreeMap::new();

        let approved_keys: Vec<DraftId> = self
            .records
            .iter()
            .filter(|(_, rec)| matches!(rec.state, DraftState::ApprovedForPromotion { .. }))
            .map(|(id, _)| id.clone())
            .collect();

        for draft_id in approved_keys {
            let record = self.records.get_mut(&draft_id).expect("draft_id exists");
            let (reviewer_id, review_checks) = match &record.state {
                DraftState::ApprovedForPromotion {
                    reviewer_id,
                    review_checks,
                } => (reviewer_id.clone(), review_checks.clone()),
                _ => continue,
            };

            let failures = evaluate_approval_gates(
                &record.candidate,
                &record.content_hash,
                &reviewer_id,
                &review_checks,
                current_snapshot,
                holdout,
                &batch_ids,
                &batch_hashes,
            );

            if !failures.is_empty() {
                record.state = DraftState::RejectedQuarantined {
                    reviewer_id,
                    reasons: failures,
                };
                if let Some(ticket_id) = &record.candidate.ticket_id {
                    tickets.on_draft_rejected(ticket_id, &draft_id);
                }
                quarantined_during_promotion.push(draft_id);
                continue;
            }

            batch_ids.insert(record.candidate.sentence_id.clone());
            batch_hashes.insert(
                record.content_hash.clone(),
                record.candidate.sentence_id.clone(),
            );

            let approved = ApprovedSentence {
                id: record.candidate.sentence_id.clone(),
                edition: record.candidate.edition.clone(),
                pool: record.candidate.pool,
                surface: record.candidate.surface.clone(),
                content_hash: record.content_hash.clone(),
                anchor_lps: record.candidate.anchor_lps.clone(),
                lp_bindings: record.candidate.lp_bindings.clone(),
                formality: record.candidate.formality,
                stance_tags: record.candidate.stance_tags.clone(),
                linguistic_validity: record.candidate.linguistic_validity,
                provenance: Provenance {
                    origin: record.candidate.origin.clone(),
                    rights: record.candidate.rights.clone(),
                    source_ticket_id: record.candidate.ticket_id.clone(),
                    reviewer_id,
                    review_checks,
                },
            };
            to_promote.push((draft_id, approved, record.candidate.ticket_id.clone()));
        }

        if to_promote.is_empty() {
            return Ok((
                current_snapshot.clone(),
                PromotionReport {
                    previous_version: current_snapshot.version(),
                    new_version: current_snapshot.version(),
                    new_digest: current_snapshot.digest().clone(),
                    promoted_sentence_ids: Vec::new(),
                    fulfilled_ticket_ids: Vec::new(),
                    quarantined_during_promotion,
                },
            ));
        }

        let sentences_only: Vec<ApprovedSentence> =
            to_promote.iter().map(|(_, s, _)| s.clone()).collect();
        let new_snapshot = current_snapshot.with_promoted(sentences_only, holdout)?;

        let mut promoted_sentence_ids = Vec::with_capacity(to_promote.len());
        let mut fulfilled_ticket_ids = Vec::new();
        for (draft_id, sentence, ticket_id) in to_promote {
            if let Some(rec) = self.records.get_mut(&draft_id) {
                rec.state = DraftState::Promoted {
                    snapshot_version: new_snapshot.version(),
                    snapshot_digest: new_snapshot.digest().clone(),
                };
            }
            if let Some(tid) = ticket_id {
                if tickets.mark_fulfilled(&tid, sentence.id.clone(), new_snapshot.version()) {
                    fulfilled_ticket_ids.push(tid);
                }
            }
            promoted_sentence_ids.push(sentence.id);
        }

        let report = PromotionReport {
            previous_version: current_snapshot.version(),
            new_version: new_snapshot.version(),
            new_digest: new_snapshot.digest().clone(),
            promoted_sentence_ids,
            fulfilled_ticket_ids,
            quarantined_during_promotion,
        };
        Ok((new_snapshot, report))
    }

    pub fn get(&self, draft_id: &DraftId) -> Option<&StagedRecord> {
        self.records.get(draft_id)
    }

    pub fn quarantined_count(&self) -> usize {
        self.records
            .values()
            .filter(|r| matches!(r.state, DraftState::RejectedQuarantined { .. }))
            .count()
    }

    pub fn pending_count(&self) -> usize {
        self.records
            .values()
            .filter(|r| matches!(r.state, DraftState::PendingReview))
            .count()
    }

    pub fn approved_ready_count(&self) -> usize {
        self.records
            .values()
            .filter(|r| matches!(r.state, DraftState::ApprovedForPromotion { .. }))
            .count()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Verifies that map keys and stored normalized content hashes match staged candidates.
    pub fn verify_integrity(&self) -> Result<(), CorpusError> {
        for (key, record) in &self.records {
            if key != &record.candidate.draft_id {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "staging_queue",
                    detail: format!(
                        "map key `{key}` does not match draft_id `{}`",
                        record.candidate.draft_id
                    ),
                });
            }
            let recomputed = canonical_content_hash(&record.candidate.surface);
            if recomputed != record.content_hash {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "staging_queue",
                    detail: format!("draft `{key}` stored content_hash does not match surface"),
                });
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_approval_gates(
    candidate: &DraftCandidate,
    content_hash: &ContentHash,
    reviewer_id: &str,
    checklist: &ReviewChecklist,
    live_snapshot: &CorpusSnapshot,
    holdout: &HoldoutWall,
    staged_approved_ids: &BTreeSet<SentenceId>,
    staged_approved_hashes: &BTreeMap<ContentHash, SentenceId>,
) -> Vec<RejectionReason> {
    let mut failures = Vec::new();

    if reviewer_id == candidate.origin.author_id() {
        failures.push(RejectionReason::SelfApprovalForbidden {
            actor_id: reviewer_id.to_string(),
        });
    }

    let missing_checks = checklist.missing_checks();
    if !missing_checks.is_empty() {
        failures.push(RejectionReason::IncompleteReviewChecklist {
            missing: missing_checks.into_iter().map(str::to_string).collect(),
        });
    }

    if &candidate.edition != live_snapshot.edition() {
        failures.push(RejectionReason::EditionMismatch {
            expected: live_snapshot.edition().clone(),
            actual: candidate.edition.clone(),
        });
    }

    if candidate.pool != PoolKind::LiveTraining {
        failures.push(RejectionReason::HoldoutWallViolation {
            detail: "candidate pool is HoldoutEvaluation; cannot promote to live snapshot"
                .to_string(),
        });
    }

    if holdout.contains_leak(&candidate.sentence_id, content_hash) {
        failures.push(RejectionReason::HoldoutWallViolation {
            detail: "candidate sentence_id or normalized content matches HoldoutWall".to_string(),
        });
    }

    if candidate.linguistic_validity != LinguisticValidity::VerifiedValid {
        failures.push(RejectionReason::LinguisticValidityFailed {
            actual: candidate.linguistic_validity,
        });
    }

    let allow_symbolic = live_snapshot.policy().allows_symbolic_fixtures();
    if !allow_symbolic && candidate.origin.is_symbolic_fixture() {
        failures.push(RejectionReason::UnauthorizedAuthorForProduction);
    }

    match &candidate.rights {
        DataRightsTag::OriginalKotogramMit => {}
        DataRightsTag::PersonalUseCataloged {
            source_dataset,
            catalog_ref,
            data_card_ref,
            source_sha256,
        } => {
            if let Err(reason) = crate::types::validate_personal_use_catalog_entry(
                source_dataset,
                catalog_ref,
                data_card_ref,
                source_sha256,
            ) {
                failures.push(RejectionReason::RestrictedDataRights {
                    source_dataset: source_dataset.clone(),
                    reason,
                });
            }
        }
        DataRightsTag::SymbolicFixtureOnly if allow_symbolic => {}
        DataRightsTag::SymbolicFixtureOnly => {
            failures.push(RejectionReason::UnauthorizedAuthorForProduction);
        }
        DataRightsTag::RestrictedQuarantine {
            source_dataset,
            reason,
        } => {
            failures.push(RejectionReason::RestrictedDataRights {
                source_dataset: source_dataset.clone(),
                reason: reason.clone(),
            });
        }
    }

    if let Err(detail) = validate_span_bindings(
        &candidate.surface,
        &candidate.anchor_lps,
        &candidate.lp_bindings,
    ) {
        failures.push(RejectionReason::InvalidSpanProof { detail });
    }

    if live_snapshot.get(&candidate.sentence_id).is_some()
        || staged_approved_ids.contains(&candidate.sentence_id)
    {
        failures.push(RejectionReason::DuplicateSentenceId {
            sentence_id: candidate.sentence_id.clone(),
        });
    }

    if let Some(existing_id) = live_snapshot
        .find_by_content_hash(content_hash)
        .or_else(|| staged_approved_hashes.get(content_hash))
    {
        failures.push(RejectionReason::DuplicateContentInLiveOrStaging {
            existing_id: existing_id.clone(),
        });
    }

    failures
}

fn state_label(state: &DraftState) -> &'static str {
    match state {
        DraftState::PendingReview => "pending_review",
        DraftState::RejectedQuarantined { .. } => "rejected_quarantined",
        DraftState::ApprovedForPromotion { .. } => "approved_for_promotion",
        DraftState::Promoted { .. } => "promoted",
    }
}
