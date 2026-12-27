use crate::error::CorpusError;
use crate::snapshot::{ApprovedSentence, CorpusSnapshot, HoldoutEntry, HoldoutWall};
use crate::staging::{DraftCandidate, PromotionReport, RejectionReason, StagingQueue};
use crate::ticket::{
    sanitize_co_target_lps, CanonicalNeed, GenerationTicket, TicketQueue, TicketReason,
    MAX_CO_TARGET_LPS,
};
use crate::types::{
    validate_span_bindings, DraftId, EditionId, LinguisticValidity, LpId, NoveltyHistory, PoolKind,
    ReviewChecklist, SentenceConstraints, SnapshotDigest, SpanProof, WeightedDueLp,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Distinguishes production gameplay serving from explicit empty-corpus bootstrap growth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentMode {
    /// Live serving: 0 approved sentences in the snapshot is reported as a deployment
    /// misconfiguration (`ZeroApprovedContent`), never conflated with no-idle.
    ProductionServe,
    /// Bootstrap/growth mode: starting from an empty snapshot is expected and emits
    /// privacy-safe generation tickets to populate the starter pack from zero.
    BootstrapGrowth,
}

/// Diagnostic health of the live immutable snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CorpusHealth {
    Healthy {
        approved_count: usize,
        snapshot_version: u64,
    },
    EmptyBootstrap {
        edition: EditionId,
        snapshot_version: u64,
    },
    MisconfiguredZeroContent {
        edition: EditionId,
        snapshot_version: u64,
        snapshot_digest: SnapshotDigest,
    },
}

/// Relaxation level applied during selection.
///
/// Only optional due coverage and learner novelty may ever be relaxed; untaught
/// prerequisites, register/formality, stance constraints, linguistic validity,
/// and the holdout wall are NEVER relaxed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelaxationApplied {
    None,
    OptionalDueRelaxed,
    NoveltyRelaxed,
    OptionalDueAndNoveltyRelaxed,
}

/// An approved live sentence paired with its auditable span proof and relaxation metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovedMatch {
    pub sentence: ApprovedSentence,
    pub span_proof: SpanProof,
    pub relaxation: RelaxationApplied,
    pub matched_due_weight: f64,
}

/// Why an immediate non-blocking fallback sentence was chosen while generation runs asynchronously.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackReason {
    DueReviewWhileGenerating,
    ConsolidationWhileGenerating,
}

/// Non-blocking fallback lesson served immediately on an anchor miss.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackMatch {
    pub approved: ApprovedMatch,
    pub reason: FallbackReason,
}

/// Outcome returned by `CorpusService::select_or_request`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SelectionOutcome {
    /// Approved sentence matching the requested anchor LP and all hard constraints.
    Hit {
        matched: Box<ApprovedMatch>,
        corpus_health: CorpusHealth,
    },
    /// No approved sentence satisfies hard constraints for `anchor_lp`.
    /// Enqueues (or deduplicates) a privacy-safe generation ticket and, when available,
    /// returns an immediate non-blocking fallback from other approved sentences.
    Miss {
        ticket: Box<GenerationTicket>,
        ticket_created: bool,
        fallback: Option<Box<FallbackMatch>>,
        corpus_health: CorpusHealth,
    },
    /// Production deployment error: the active snapshot contains 0 approved sentences.
    /// Explicitly separated from normal misses and the no-idle invariant.
    MisconfiguredZeroContent {
        edition: EditionId,
        snapshot_version: u64,
        snapshot_digest: SnapshotDigest,
        diagnostic: String,
    },
}

/// Coordinator holding the immutable live `CorpusSnapshot`, segregated `HoldoutWall`,
/// mutable deduplicated `TicketQueue`, and mutable `StagingQueue`.
#[derive(Debug, Clone)]
pub struct CorpusService {
    snapshot: Arc<CorpusSnapshot>,
    holdout_wall: HoldoutWall,
    ticket_queue: TicketQueue,
    staging_queue: StagingQueue,
    deployment_mode: DeploymentMode,
}

impl CorpusService {
    pub fn new(
        snapshot: CorpusSnapshot,
        holdout_wall: HoldoutWall,
        deployment_mode: DeploymentMode,
    ) -> Result<Self, CorpusError> {
        Self::from_parts(
            snapshot,
            holdout_wall,
            TicketQueue::new(),
            StagingQueue::new(),
            deployment_mode,
        )
    }

    /// Reconstructs a `CorpusService` from persisted components after verifying all invariants.
    pub fn from_parts(
        snapshot: CorpusSnapshot,
        holdout_wall: HoldoutWall,
        ticket_queue: TicketQueue,
        staging_queue: StagingQueue,
        deployment_mode: DeploymentMode,
    ) -> Result<Self, CorpusError> {
        holdout_wall.verify_integrity()?;
        snapshot.verify_integrity(&holdout_wall)?;
        ticket_queue.verify_integrity()?;
        staging_queue.verify_integrity()?;
        Ok(Self {
            snapshot: Arc::new(snapshot),
            holdout_wall,
            ticket_queue,
            staging_queue,
            deployment_mode,
        })
    }

    pub fn snapshot(&self) -> Arc<CorpusSnapshot> {
        Arc::clone(&self.snapshot)
    }

    pub fn holdout_wall(&self) -> &HoldoutWall {
        &self.holdout_wall
    }

    pub fn ticket_queue(&self) -> &TicketQueue {
        &self.ticket_queue
    }

    pub fn staging_queue(&self) -> &StagingQueue {
        &self.staging_queue
    }

    pub fn deployment_mode(&self) -> DeploymentMode {
        self.deployment_mode
    }

    pub fn set_deployment_mode(&mut self, mode: DeploymentMode) {
        self.deployment_mode = mode;
    }

    /// Registers an evaluation holdout entry on the segregated `HoldoutWall`.
    ///
    /// Fails if the entry already collides with an approved sentence in the live snapshot,
    /// preserving bidirectional isolation between live training and evaluation holdouts.
    pub fn register_holdout(&mut self, entry: HoldoutEntry) -> Result<(), CorpusError> {
        if self.snapshot.get(&entry.id).is_some()
            || self
                .snapshot
                .find_by_content_hash(&entry.content_hash)
                .is_some()
        {
            return Err(CorpusError::HoldoutWallViolation {
                sentence_id: entry.id,
                reason: "cannot register holdout that already exists in live snapshot".to_string(),
            });
        }
        self.holdout_wall.insert_holdout(entry);
        Ok(())
    }

    /// Diagnoses whether the live corpus snapshot is healthy, bootstrapping from empty,
    /// or misconfigured with zero approved content in production mode.
    pub fn diagnose_health(&self) -> CorpusHealth {
        if self.snapshot.is_empty() {
            match self.deployment_mode {
                DeploymentMode::ProductionServe => CorpusHealth::MisconfiguredZeroContent {
                    edition: self.snapshot.edition().clone(),
                    snapshot_version: self.snapshot.version(),
                    snapshot_digest: self.snapshot.digest().clone(),
                },
                DeploymentMode::BootstrapGrowth => CorpusHealth::EmptyBootstrap {
                    edition: self.snapshot.edition().clone(),
                    snapshot_version: self.snapshot.version(),
                },
            }
        } else {
            CorpusHealth::Healthy {
                approved_count: self.snapshot.len(),
                snapshot_version: self.snapshot.version(),
            }
        }
    }

    /// Selects an approved sentence + span proof for `anchor_lp` under strict relaxation,
    /// OR enqueues/deduplicates a privacy-safe generation ticket with optional non-blocking fallback.
    ///
    /// Hard invariants (NEVER relaxed):
    /// 1. `forbidden_untaught` LPs must never appear (takes precedence over `allowed_support`
    ///    and `optional_weighted_due`).
    /// 2. Unknown/unlisted LPs not in `allowed_support ∪ {anchor_lp}` fail closed.
    /// 3. Register/formality, stance, length, and structural `constraints`.
    /// 4. `LinguisticValidity::VerifiedValid`, valid `SpanProof`, promotable rights, and `HoldoutWall`.
    ///
    /// Strict relaxation order (among hard-valid candidates only):
    /// 1. Strict: novel (unseen) AND covers >= 1 optional due LP (when due list is non-empty).
    /// 2. Relax optional due: novel, 0 due LPs required.
    /// 3. Relax novelty: already-seen candidate with lowest exposure count & oldest turn.
    pub fn select_or_request(
        &mut self,
        anchor_lp: &LpId,
        optional_weighted_due: &[WeightedDueLp],
        allowed_support: &BTreeSet<LpId>,
        forbidden_untaught: &BTreeSet<LpId>,
        constraints: &SentenceConstraints,
        novelty_history: &NoveltyHistory,
    ) -> Result<SelectionOutcome, CorpusError> {
        self.select_or_request_with_co_targets(
            anchor_lp,
            &BTreeSet::new(),
            optional_weighted_due,
            allowed_support,
            forbidden_untaught,
            constraints,
            novelty_history,
        )
    }

    /// Selects an approved sentence covering `anchor_lp` AND every sanitized LP in
    /// `co_target_lps` (bounded to [`MAX_CO_TARGET_LPS`]), or enqueues/deduplicates a
    /// privacy-safe multi-LP generation ticket with optional non-blocking fallback.
    ///
    /// When `co_target_lps` is empty (after stripping `anchor_lp` and `forbidden_untaught`),
    /// behavior is identical to [`Self::select_or_request`].
    #[allow(clippy::too_many_arguments)]
    pub fn select_or_request_with_co_targets(
        &mut self,
        anchor_lp: &LpId,
        co_target_lps: &BTreeSet<LpId>,
        optional_weighted_due: &[WeightedDueLp],
        allowed_support: &BTreeSet<LpId>,
        forbidden_untaught: &BTreeSet<LpId>,
        constraints: &SentenceConstraints,
        novelty_history: &NoveltyHistory,
    ) -> Result<SelectionOutcome, CorpusError> {
        if forbidden_untaught.contains(anchor_lp) {
            return Err(CorpusError::AnchorInForbiddenSet {
                anchor_lp: anchor_lp.clone(),
            });
        }

        // Distinguish zero-content deployment misconfiguration in ProductionServe mode.
        let health = self.diagnose_health();
        if let CorpusHealth::MisconfiguredZeroContent {
            edition,
            snapshot_version,
            snapshot_digest,
        } = health
        {
            return Ok(SelectionOutcome::MisconfiguredZeroContent {
                edition,
                snapshot_version,
                snapshot_digest,
                diagnostic: "live corpus snapshot contains 0 approved sentences in production_serve mode; bootstrap and publish a verified starter pack before serving".to_string(),
            });
        }

        let sanitized_co = sanitize_co_target_lps(anchor_lp, co_target_lps, forbidden_untaught);

        // Fail-closed sanitization: forbidden_untaught always wins over allowed_support, due, and co-targets.
        let mut effective_allowed: BTreeSet<LpId> = allowed_support
            .iter()
            .filter(|lp| !forbidden_untaught.contains(*lp))
            .cloned()
            .collect();
        effective_allowed.insert(anchor_lp.clone());
        effective_allowed.extend(sanitized_co.iter().cloned());

        let effective_due = sanitize_due_weights(
            optional_weighted_due,
            &effective_allowed,
            forbidden_untaught,
            anchor_lp,
        );

        let anchor_candidates = self.snapshot.candidates_for_anchor(anchor_lp);
        let anchor_pool_empty = anchor_candidates.is_empty();

        let filtered_candidates: Vec<&ApprovedSentence> = if sanitized_co.is_empty() {
            anchor_candidates.clone()
        } else {
            anchor_candidates
                .iter()
                .copied()
                .filter(|sentence| sentence_covers_all(sentence, &sanitized_co))
                .collect()
        };

        if let Some(matched) = select_best_from_candidates(
            &self.snapshot,
            &self.holdout_wall,
            anchor_lp,
            &filtered_candidates,
            &effective_allowed,
            forbidden_untaught,
            &effective_due,
            constraints,
            novelty_history,
        ) {
            return Ok(SelectionOutcome::Hit {
                matched: Box::new(matched),
                corpus_health: health,
            });
        }

        // Miss: emit deduplicated, privacy-safe generation ticket (zero learner PII / history / due weights).
        let reason = if anchor_pool_empty {
            TicketReason::AnchorPoolEmpty
        } else {
            TicketReason::NoHardConstraintMatch
        };
        let need = CanonicalNeed::new_with_co_targets(
            self.snapshot.edition().clone(),
            anchor_lp.clone(),
            &sanitized_co,
            allowed_support,
            forbidden_untaught,
            constraints.clone(),
            reason,
        );
        let (ticket, ticket_created) = self.ticket_queue.enqueue_or_dedup(need);

        // Non-blocking fallback: serve another admissible approved lesson immediately while
        // generation runs asynchronously. Still enforces ALL hard constraints & holdout wall.
        let mut fallback = select_non_blocking_fallback(
            &self.snapshot,
            &self.holdout_wall,
            anchor_lp,
            &effective_allowed,
            forbidden_untaught,
            &effective_due,
            constraints,
            novelty_history,
        );
        // On a multi-LP miss, if no other due/consolidation anchor is available, allow an
        // anchor-only approved sentence as a non-blocking consolidation fallback.
        if fallback.is_none() && !sanitized_co.is_empty() {
            fallback = select_best_from_candidates(
                &self.snapshot,
                &self.holdout_wall,
                anchor_lp,
                &anchor_candidates,
                &effective_allowed,
                forbidden_untaught,
                &effective_due,
                constraints,
                novelty_history,
            )
            .map(|approved| FallbackMatch {
                approved,
                reason: FallbackReason::ConsolidationWhileGenerating,
            });
        }
        let fallback = fallback.map(Box::new);

        Ok(SelectionOutcome::Miss {
            ticket: Box::new(ticket),
            ticket_created,
            fallback,
            corpus_health: health,
        })
    }

    /// Submits a candidate draft into the mutable staging queue without altering the live snapshot.
    pub fn submit_draft(&mut self, candidate: DraftCandidate) -> Result<DraftId, CorpusError> {
        self.staging_queue
            .submit_draft(candidate, &mut self.ticket_queue)
    }

    /// Rejects and quarantines a staged draft without touching the live snapshot.
    pub fn reject_draft(
        &mut self,
        draft_id: &DraftId,
        reviewer_id: impl Into<String>,
        reasons: Vec<RejectionReason>,
    ) -> Result<(), CorpusError> {
        self.staging_queue
            .reject_draft(draft_id, reviewer_id, reasons, &mut self.ticket_queue)
    }

    /// Runs independent review and approval gates on a staged draft.
    /// Does not modify the live snapshot until `promote_staged` publishes a new immutable version.
    pub fn approve_draft(
        &mut self,
        draft_id: &DraftId,
        reviewer_id: impl Into<String>,
        checklist: ReviewChecklist,
    ) -> Result<(), CorpusError> {
        self.staging_queue.approve_draft(
            draft_id,
            reviewer_id,
            checklist,
            &self.snapshot,
            &self.holdout_wall,
            &mut self.ticket_queue,
        )
    }

    /// Single-publisher step: promotes all approved staged drafts into a new immutable snapshot.
    pub fn promote_staged(&mut self) -> Result<PromotionReport, CorpusError> {
        let (new_snapshot, report) = self.staging_queue.promote_approved(
            &self.snapshot,
            &self.holdout_wall,
            &mut self.ticket_queue,
        )?;
        self.snapshot = Arc::new(new_snapshot);
        Ok(report)
    }
}

/// Deterministically selects up to `max_co_targets.min(MAX_CO_TARGET_LPS)` admissible due LPs
/// as an unweighted, privacy-safe `BTreeSet<LpId>` (dropping exact learner due weights).
///
/// Ranks by highest finite positive weight first, tie-breaking lexicographically by `LpId`,
/// and strips `anchor_lp`, `forbidden_untaught`, and LPs absent from `allowed_support`.
pub fn pick_bounded_co_targets(
    anchor_lp: &LpId,
    optional_weighted_due: &[WeightedDueLp],
    allowed_support: &BTreeSet<LpId>,
    forbidden_untaught: &BTreeSet<LpId>,
    max_co_targets: usize,
) -> BTreeSet<LpId> {
    let cap = max_co_targets.min(MAX_CO_TARGET_LPS);
    if cap == 0 {
        return BTreeSet::new();
    }
    let effective_due = sanitize_due_weights(
        optional_weighted_due,
        allowed_support,
        forbidden_untaught,
        anchor_lp,
    );
    let mut ranked: Vec<(&LpId, f64)> = effective_due.iter().map(|(lp, &w)| (lp, w)).collect();
    ranked.sort_by(|(lp_a, wa), (lp_b, wb)| {
        wb.partial_cmp(wa)
            .unwrap_or(Ordering::Equal)
            .then_with(|| lp_a.cmp(lp_b))
    });
    ranked
        .into_iter()
        .take(cap)
        .map(|(lp, _)| lp.clone())
        .collect()
}

fn sentence_covers_all(sentence: &ApprovedSentence, co_target_lps: &BTreeSet<LpId>) -> bool {
    co_target_lps
        .iter()
        .all(|lp| sentence.anchor_lps.contains(lp) || sentence.binding_for(lp).is_some())
}

fn sanitize_due_weights(
    optional_weighted_due: &[WeightedDueLp],
    effective_allowed: &BTreeSet<LpId>,
    forbidden_untaught: &BTreeSet<LpId>,
    anchor_lp: &LpId,
) -> BTreeMap<LpId, f64> {
    let mut map = BTreeMap::new();
    for item in optional_weighted_due {
        if &item.lp_id == anchor_lp {
            continue;
        }
        if forbidden_untaught.contains(&item.lp_id) || !effective_allowed.contains(&item.lp_id) {
            continue;
        }
        if !item.weight.is_finite() || item.weight <= 0.0 {
            continue;
        }
        map.entry(item.lp_id.clone())
            .and_modify(|w: &mut f64| {
                if item.weight > *w {
                    *w = item.weight;
                }
            })
            .or_insert(item.weight);
    }
    map
}

struct EvaluatedCandidate<'a> {
    sentence: &'a ApprovedSentence,
    span_proof: SpanProof,
    matched_due_weight: f64,
    matched_due_count: usize,
    is_novel: bool,
    exposure_count: u32,
    last_seen_turn: u64,
    support_count: usize,
}

#[allow(clippy::too_many_arguments)]
fn select_best_from_candidates(
    snapshot: &CorpusSnapshot,
    holdout_wall: &HoldoutWall,
    anchor_lp: &LpId,
    candidates: &[&ApprovedSentence],
    effective_allowed: &BTreeSet<LpId>,
    forbidden_untaught: &BTreeSet<LpId>,
    effective_due: &BTreeMap<LpId, f64>,
    constraints: &SentenceConstraints,
    novelty_history: &NoveltyHistory,
) -> Option<ApprovedMatch> {
    let mut hard_valid = Vec::new();
    for &sentence in candidates {
        if let Some(eval) = evaluate_hard_candidate(
            snapshot,
            holdout_wall,
            anchor_lp,
            sentence,
            effective_allowed,
            forbidden_untaught,
            effective_due,
            constraints,
            novelty_history,
        ) {
            hard_valid.push(eval);
        }
    }
    if hard_valid.is_empty() {
        return None;
    }

    let due_requested = !effective_due.is_empty();

    // Tier 0: Strict — novel AND matches >= 1 optional due LP (when due list is non-empty).
    let tier0: Vec<&EvaluatedCandidate<'_>> = hard_valid
        .iter()
        .filter(|c| c.is_novel && (!due_requested || c.matched_due_count > 0))
        .collect();
    if let Some(best) = pick_best_novel(&tier0) {
        return Some(into_approved_match(best, RelaxationApplied::None));
    }

    // Tier 1: Relax optional due — novel, 0 due LPs matched (only reachable when due_requested).
    let tier1: Vec<&EvaluatedCandidate<'_>> = hard_valid.iter().filter(|c| c.is_novel).collect();
    if let Some(best) = pick_best_novel(&tier1) {
        let relaxation = if due_requested {
            RelaxationApplied::OptionalDueRelaxed
        } else {
            RelaxationApplied::None
        };
        return Some(into_approved_match(best, relaxation));
    }

    // Tier 2: Relax novelty — all hard-valid candidates were previously seen.
    // Prefer candidates still covering due LPs if due_requested, while prioritizing lowest
    // exposure count and oldest last_seen_turn.
    let all_refs: Vec<&EvaluatedCandidate<'_>> = hard_valid.iter().collect();
    let best = pick_best_relaxed_novelty(&all_refs)?;
    let relaxation = if due_requested && best.matched_due_count == 0 {
        RelaxationApplied::OptionalDueAndNoveltyRelaxed
    } else {
        RelaxationApplied::NoveltyRelaxed
    };
    Some(into_approved_match(best, relaxation))
}

#[allow(clippy::too_many_arguments)]
fn select_non_blocking_fallback(
    snapshot: &CorpusSnapshot,
    holdout_wall: &HoldoutWall,
    missing_anchor_lp: &LpId,
    effective_allowed: &BTreeSet<LpId>,
    forbidden_untaught: &BTreeSet<LpId>,
    effective_due: &BTreeMap<LpId, f64>,
    constraints: &SentenceConstraints,
    novelty_history: &NoveltyHistory,
) -> Option<FallbackMatch> {
    // Pass A: Prefer fallback anchored on a due LP (highest due weight first).
    // Preserve all session-level hard constraints (register, stance, length), while clearing
    // anchor-specific `require_discontinuous_anchor` so unrelated fallback LPs remain servable.
    let mut fallback_constraints = constraints.clone();
    fallback_constraints.require_discontinuous_anchor = false;

    let mut due_anchors: Vec<(&LpId, f64)> = effective_due.iter().map(|(lp, &w)| (lp, w)).collect();
    due_anchors.sort_by(|(lp_a, wa), (lp_b, wb)| {
        wb.partial_cmp(wa)
            .unwrap_or(Ordering::Equal)
            .then_with(|| lp_a.cmp(lp_b))
    });

    for (due_anchor, _) in due_anchors {
        let candidates = snapshot.candidates_for_anchor(due_anchor);
        if let Some(approved) = select_best_from_candidates(
            snapshot,
            holdout_wall,
            due_anchor,
            &candidates,
            effective_allowed,
            forbidden_untaught,
            effective_due,
            &fallback_constraints,
            novelty_history,
        ) {
            return Some(FallbackMatch {
                approved,
                reason: FallbackReason::DueReviewWhileGenerating,
            });
        }
    }

    // Pass B: Consolidation fallback on any other allowed LP (strictly obeying hard constraints).
    let mut consolidation_anchors: Vec<&LpId> = effective_allowed
        .iter()
        .filter(|lp| *lp != missing_anchor_lp && !effective_due.contains_key(*lp))
        .collect();
    consolidation_anchors.sort();

    for anchor in consolidation_anchors {
        let candidates = snapshot.candidates_for_anchor(anchor);
        if let Some(approved) = select_best_from_candidates(
            snapshot,
            holdout_wall,
            anchor,
            &candidates,
            effective_allowed,
            forbidden_untaught,
            effective_due,
            &fallback_constraints,
            novelty_history,
        ) {
            return Some(FallbackMatch {
                approved,
                reason: FallbackReason::ConsolidationWhileGenerating,
            });
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn evaluate_hard_candidate<'a>(
    snapshot: &CorpusSnapshot,
    holdout_wall: &HoldoutWall,
    anchor_lp: &LpId,
    sentence: &'a ApprovedSentence,
    effective_allowed: &BTreeSet<LpId>,
    forbidden_untaught: &BTreeSet<LpId>,
    effective_due: &BTreeMap<LpId, f64>,
    constraints: &SentenceConstraints,
    novelty_history: &NoveltyHistory,
) -> Option<EvaluatedCandidate<'a>> {
    // Defense-in-depth hard invariants: holdout wall, linguistic validity, rights.
    if sentence.pool != PoolKind::LiveTraining {
        return None;
    }
    if holdout_wall.contains_leak(&sentence.id, &sentence.content_hash) {
        return None;
    }
    if sentence.linguistic_validity != LinguisticValidity::VerifiedValid {
        return None;
    }
    if !sentence
        .provenance
        .rights
        .is_promotable(snapshot.policy().allows_symbolic_fixtures())
    {
        return None;
    }
    if !sentence.anchor_lps.contains(anchor_lp) {
        return None;
    }

    // Untaught prerequisite wall (NEVER relaxed; fail-closed against unknown LPs).
    for lp in sentence.all_bound_lps() {
        if forbidden_untaught.contains(lp) {
            return None;
        }
    }
    for req_lp in sentence.required_lps() {
        if !effective_allowed.contains(req_lp) {
            return None;
        }
    }

    // Validate span proof integrity against sentence surface.
    validate_span_bindings(
        &sentence.surface,
        &sentence.anchor_lps,
        &sentence.lp_bindings,
    )
    .ok()?;
    let anchor_binding = sentence.binding_for(anchor_lp)?;

    // Register, stance, length, and structural constraints (NEVER relaxed).
    if !constraints.matches_attributes(
        &sentence.surface,
        sentence.formality,
        &sentence.stance_tags,
        anchor_binding.spans.len(),
    ) {
        return None;
    }

    let mut matched_due_weight = 0.0;
    let mut matched_optional_due = Vec::new();
    for binding in &sentence.lp_bindings {
        if &binding.lp_id == anchor_lp {
            continue;
        }
        if let Some(&weight) = effective_due.get(&binding.lp_id) {
            matched_due_weight += weight;
            matched_optional_due.push(binding.lp_id.clone());
        }
    }
    matched_optional_due.sort();

    let support_bindings: Vec<_> = sentence
        .lp_bindings
        .iter()
        .filter(|b| &b.lp_id != anchor_lp)
        .cloned()
        .collect();

    let span_proof = SpanProof {
        sentence_id: sentence.id.clone(),
        snapshot_digest: snapshot.digest().clone(),
        anchor_lp: anchor_lp.clone(),
        anchor_spans: anchor_binding.spans.clone(),
        support_bindings: support_bindings.clone(),
        matched_optional_due: matched_optional_due.clone(),
        provenance_digest: sentence.provenance.digest(),
    };

    let exposure = novelty_history.exposure(&sentence.id);

    Some(EvaluatedCandidate {
        sentence,
        span_proof,
        matched_due_weight,
        matched_due_count: matched_optional_due.len(),
        is_novel: novelty_history.is_novel(&sentence.id),
        exposure_count: exposure.exposure_count,
        last_seen_turn: exposure.last_seen_turn,
        support_count: support_bindings.len(),
    })
}

fn pick_best_novel<'a>(
    candidates: &[&'a EvaluatedCandidate<'a>],
) -> Option<&'a EvaluatedCandidate<'a>> {
    candidates.iter().copied().min_by(|a, b| {
        // Higher due weight first -> fewer extraneous supports -> deterministic sentence ID.
        b.matched_due_weight
            .partial_cmp(&a.matched_due_weight)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.support_count.cmp(&b.support_count))
            .then_with(|| a.sentence.id.cmp(&b.sentence.id))
    })
}

fn pick_best_relaxed_novelty<'a>(
    candidates: &[&'a EvaluatedCandidate<'a>],
) -> Option<&'a EvaluatedCandidate<'a>> {
    candidates.iter().copied().min_by(|a, b| {
        // Lowest exposure count -> oldest turn seen -> highest due weight -> deterministic ID.
        a.exposure_count
            .cmp(&b.exposure_count)
            .then_with(|| a.last_seen_turn.cmp(&b.last_seen_turn))
            .then_with(|| {
                b.matched_due_weight
                    .partial_cmp(&a.matched_due_weight)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.sentence.id.cmp(&b.sentence.id))
    })
}

fn into_approved_match(
    eval: &EvaluatedCandidate<'_>,
    relaxation: RelaxationApplied,
) -> ApprovedMatch {
    ApprovedMatch {
        sentence: eval.sentence.clone(),
        span_proof: eval.span_proof.clone(),
        relaxation,
        matched_due_weight: eval.matched_due_weight,
    }
}
