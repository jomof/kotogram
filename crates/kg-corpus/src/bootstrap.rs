use crate::error::CorpusError;
use crate::selector::{CorpusHealth, CorpusService, DeploymentMode, SelectionOutcome};
use crate::snapshot::{CorpusSnapshot, HoldoutWall, SnapshotPolicy};
use crate::staging::{DraftCandidate, PromotionReport, RejectionReason};
use crate::ticket::GenerationTicket;
use crate::types::{
    DraftId, EditionId, LpId, NoveltyHistory, ReviewChecklist, SentenceConstraints, TicketId,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One target slot in a starter-pack bootstrap plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarterPackTarget {
    pub anchor_lp: LpId,
    /// Optional bounded co-target LPs (`<= MAX_CO_TARGET_LPS`) to cover alongside `anchor_lp`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub co_target_lps: BTreeSet<LpId>,
    pub allowed_support: BTreeSet<LpId>,
    pub forbidden_untaught: BTreeSet<LpId>,
    pub constraints: SentenceConstraints,
}

impl StarterPackTarget {
    pub fn new(
        anchor_lp: LpId,
        allowed_support: BTreeSet<LpId>,
        forbidden_untaught: BTreeSet<LpId>,
        constraints: SentenceConstraints,
    ) -> Self {
        Self {
            anchor_lp,
            co_target_lps: BTreeSet::new(),
            allowed_support,
            forbidden_untaught,
            constraints,
        }
    }

    /// Attaches bounded co-target LPs to this starter-pack target.
    pub fn with_co_target_lps(mut self, co_target_lps: BTreeSet<LpId>) -> Self {
        self.co_target_lps = co_target_lps;
        self
    }
}

/// Summary of privacy-safe generation tickets emitted while planning a starter pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapTicketBatch {
    pub tickets: Vec<GenerationTicket>,
    pub newly_created: usize,
    pub deduplicated: usize,
    pub already_covered: usize,
}

/// A candidate draft paired with its independent-review sign-off for batch ingestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarterPackReview {
    pub candidate: DraftCandidate,
    pub reviewer_id: String,
    pub checklist: ReviewChecklist,
}

/// Outcome of ingesting and independently reviewing a batch of starter-pack drafts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapIngestReport {
    pub submitted: usize,
    pub approved: Vec<DraftId>,
    pub quarantined: Vec<(DraftId, Vec<RejectionReason>)>,
}

impl CorpusService {
    /// Creates an empty version-0 `CorpusService` in `DeploymentMode::BootstrapGrowth`.
    pub fn bootstrap_empty(
        edition: EditionId,
        policy: SnapshotPolicy,
        holdout_wall: HoldoutWall,
    ) -> Result<Self, CorpusError> {
        let snapshot = CorpusSnapshot::empty(edition, policy);
        Self::new(snapshot, holdout_wall, DeploymentMode::BootstrapGrowth)
    }

    /// Evaluates every starter-pack target against the live snapshot in `BootstrapGrowth`
    /// mode and returns the deduplicated set of generation tickets for uncovered targets.
    pub fn request_starter_pack(
        &mut self,
        targets: &[StarterPackTarget],
    ) -> Result<BootstrapTicketBatch, CorpusError> {
        if self.deployment_mode() != DeploymentMode::BootstrapGrowth {
            return Err(CorpusError::InvalidDeploymentMode {
                expected: "bootstrap_growth",
                actual: "production_serve",
            });
        }

        let empty_novelty = NoveltyHistory::new();
        let mut by_id: BTreeMap<TicketId, GenerationTicket> = BTreeMap::new();
        let mut newly_created = 0usize;
        let mut deduplicated = 0usize;
        let mut already_covered = 0usize;

        for target in targets {
            match self.select_or_request_with_co_targets(
                &target.anchor_lp,
                &target.co_target_lps,
                &[],
                &target.allowed_support,
                &target.forbidden_untaught,
                &target.constraints,
                &empty_novelty,
            )? {
                SelectionOutcome::Hit { .. } => {
                    already_covered = already_covered.saturating_add(1);
                }
                SelectionOutcome::Miss {
                    ticket,
                    ticket_created,
                    ..
                } => {
                    if ticket_created {
                        newly_created = newly_created.saturating_add(1);
                    } else {
                        deduplicated = deduplicated.saturating_add(1);
                    }
                    by_id.insert(ticket.id.clone(), *ticket);
                }
                SelectionOutcome::MisconfiguredZeroContent { .. } => {
                    return Err(CorpusError::InvalidDeploymentMode {
                        expected: "bootstrap_growth",
                        actual: "production_serve",
                    });
                }
            }
        }

        let mut tickets: Vec<GenerationTicket> = by_id.into_values().collect();
        tickets.sort_by_key(|t| t.created_seq);

        Ok(BootstrapTicketBatch {
            tickets,
            newly_created,
            deduplicated,
            already_covered,
        })
    }

    /// Submits and independently reviews a batch of starter-pack drafts.
    ///
    /// Gate failures (`CorpusError::PromotionBlocked`) quarantine the offending draft and
    /// record its rejection reasons without aborting valid siblings. Structural errors
    /// (such as duplicate draft IDs or empty reviewer IDs) abort immediately.
    pub fn ingest_starter_pack_drafts(
        &mut self,
        submissions: Vec<StarterPackReview>,
    ) -> Result<BootstrapIngestReport, CorpusError> {
        let mut submitted = 0usize;
        let mut approved = Vec::new();
        let mut quarantined = Vec::new();

        for review in submissions {
            if review.reviewer_id.trim().is_empty() {
                return Err(CorpusError::EmptyReviewerId);
            }
            let draft_id = self.submit_draft(review.candidate)?;
            submitted = submitted.saturating_add(1);

            match self.approve_draft(&draft_id, review.reviewer_id, review.checklist) {
                Ok(()) => approved.push(draft_id),
                Err(CorpusError::PromotionBlocked { draft_id, reasons }) => {
                    quarantined.push((draft_id, reasons));
                }
                Err(other) => return Err(other),
            }
        }

        Ok(BootstrapIngestReport {
            submitted,
            approved,
            quarantined,
        })
    }

    /// Switches the service to `DeploymentMode::ProductionServe` after verifying snapshot
    /// integrity and confirming at least one approved sentence is present.
    pub fn transition_to_production(&mut self) -> Result<CorpusHealth, CorpusError> {
        let snapshot = self.snapshot();
        snapshot.verify_integrity(self.holdout_wall())?;
        if snapshot.is_empty() {
            return Err(CorpusError::CannotServeEmptyCorpus);
        }
        self.set_deployment_mode(DeploymentMode::ProductionServe);
        Ok(self.diagnose_health())
    }

    /// Promotes all approved staged drafts and transitions the service into
    /// `DeploymentMode::ProductionServe`.
    ///
    /// If the snapshot remains empty after promotion, returns
    /// `Err(CorpusError::CannotServeEmptyCorpus)` and leaves the deployment mode unchanged.
    pub fn finalize_bootstrap_to_production(
        &mut self,
    ) -> Result<(PromotionReport, CorpusHealth), CorpusError> {
        let report = self.promote_staged()?;
        let health = self.transition_to_production()?;
        Ok((report, health))
    }
}
