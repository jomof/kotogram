//! Constrained realization lattice partial-credit grading engine.
//!
//! Core guarantees enforced here:
//! 1. **Out-of-order incremental fills** slot into canonical surface positions (`きのう ＿＿ のみました`).
//! 2. **Single-turn multi-slot / full-sentence fills** obey directed DAG ordering constraints.
//! 3. **Register & branch locking** keeps multi-slot realizations mutually consistent and separates
//!    allowed alternates (`meaning_ok`, zero preferred-register credit) from required-register
//!    mismatches (rejected with `UnaidedError`).
//! 4. **Lone-fragment rejection** blocks bare particles (`を`) and partial stubs (`みず`, `ました`)
//!    from receiving relational LP credit.
//! 5. **No duplicate credit on repeat Enter** (already-filled slots and finalized sessions are no-ops
//!    with `score_delta == 0` and empty `newly_recorded_evidence`).
//! 6. **Retry never erases `UnaidedError`** (monotone evidence ledger).
//! 7. **Neutral `AbstainUnseenAlt`** via Challenge flow records zero failure penalty and emits a
//!    structured adjudication ticket for Curator review and future replay.

use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{NoOpReason, RejectReason};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::orthography::{
    canonicalize_orthography_chars, expand_orthography_surfaces, match_surface_prefix_lengths,
    matches_surface_exact,
};
use crate::types::{
    evidence_map_to_contract_records, is_bare_particle, ContractError, EvidenceKind,
    EvidenceRecord, HostStemPartial, LatticeValidationError, LpId, Realization, RealizationId,
    RealizationLattice, Register, RegisterPolicy, SentenceAlternative, SlotId, SlotSpec,
};

/// Current lifecycle status of a grading session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SessionStatus {
    InProgress,
    Completed,
    Abstained,
    GivenUp,
}

/// Structured machine-readable feedback codes (zero learner-facing prose).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "code", rename_all = "snake_case"))]
pub enum FeedbackCode {
    SlotFilled {
        slot_ids: Vec<SlotId>,
        repaired_after_error: bool,
    },
    AcceptedAlternateMeaning {
        slot_ids: Vec<SlotId>,
        chosen_register: Option<Register>,
        uncredited_target_lps: Vec<LpId>,
    },
    SentenceCompleted {
        meaning_ok: bool,
        used_alternate_register: bool,
    },
    AlreadyFilledNoOp {
        slot_id: SlotId,
    },
    EmptyInputNoOp,
    SessionAlreadyFinalized {
        status: SessionStatus,
    },
    RegisterMismatch {
        slot_id: SlotId,
        required: Register,
        actual: Register,
    },
    BranchConflict {
        slot_id: SlotId,
        branch_key: String,
        locked_value: String,
        attempted_value: String,
    },
    ContrastNearMiss {
        slot_id: SlotId,
        contrast_code: Option<String>,
    },
    OrderingViolation {
        must_precede: SlotId,
        must_follow: SlotId,
    },
    LoneFragmentRejected {
        fragment: String,
    },
    UnrecognizedInput,
    AbstainedUnseenAlt,
    HintApplied {
        slot_id: SlotId,
    },
    GivenUp,
}

/// Detailed outcome of a single grading turn.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
pub enum TurnOutcome {
    Filled {
        filled_slots: Vec<SlotId>,
        is_alternate_meaning: bool,
        repaired_after_error: bool,
        completed_sentence: bool,
    },
    AlreadyFilledNoOp {
        slot_id: SlotId,
    },
    EmptyInputNoOp,
    SessionAlreadyFinalized {
        status: SessionStatus,
    },
    RejectedRegisterMismatch {
        slot_id: SlotId,
        required: Register,
        actual: Register,
        failed_lps: Vec<LpId>,
    },
    RejectedBranchConflict {
        slot_id: SlotId,
        branch_key: String,
        locked_value: String,
        attempted_value: String,
    },
    RejectedContrastNearMiss {
        slot_id: SlotId,
        failed_lps: Vec<LpId>,
    },
    RejectedOrderingViolation {
        before: SlotId,
        after: SlotId,
    },
    RejectedLoneFragment {
        fragment: String,
    },
    Unrecognized {
        normalized_input: String,
    },
}

impl TryFrom<&TurnOutcome> for RejectReason {
    type Error = ContractError;

    fn try_from(outcome: &TurnOutcome) -> Result<Self, Self::Error> {
        match outcome {
            TurnOutcome::RejectedRegisterMismatch { .. } => Ok(Self::RegisterMismatch),
            TurnOutcome::RejectedBranchConflict { branch_key, .. } if branch_key == "register" => {
                Ok(Self::RegisterMismatch)
            }
            TurnOutcome::RejectedLoneFragment { .. } => Ok(Self::LoneFragment),
            TurnOutcome::Unrecognized { .. } => Ok(Self::UnmatchedToken),
            other => Err(ContractError::InvalidFormat {
                field: "turn_outcome",
                reason: format!(
                    "TurnOutcome variant {other:?} has no lossless kg_contracts::RejectReason mapping"
                ),
            }),
        }
    }
}

impl TryFrom<&TurnOutcome> for NoOpReason {
    type Error = ContractError;

    fn try_from(outcome: &TurnOutcome) -> Result<Self, Self::Error> {
        match outcome {
            TurnOutcome::AlreadyFilledNoOp { .. } => Ok(Self::AlreadyFilled),
            TurnOutcome::EmptyInputNoOp => Ok(Self::EmptyInput),
            TurnOutcome::SessionAlreadyFinalized { .. } => Ok(Self::AlreadyCompleted),
            other => Err(ContractError::InvalidFormat {
                field: "turn_outcome",
                reason: format!(
                    "TurnOutcome variant {other:?} has no lossless kg_contracts::NoOpReason mapping"
                ),
            }),
        }
    }
}

/// Leak-free learner projection (UX #17/#20, Principal Ruling D9): exposes ONLY
/// placed fragments in canonical surface order, `more_needed: bool`, and
/// `collapsed_partial` (each contiguous run of 1+ unfilled required slots
/// collapsed to a single unspaced `___`), never unfilled `slot_id`s, unfilled
/// slot counts, or construction-naming `lattice_id`s.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LearnerView {
    pub placed_fragments: Vec<String>,
    pub more_needed: bool,
    /// D9 collapsed partial-fill display (`___`, `[partial]___`, `___[partial]___`,
    /// `___[partial1]___[partial2]___`; optional unfilled slots never produce `___`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub collapsed_partial: String,
    pub completed_sentence: Option<String>,
    pub status: SessionStatus,
}

/// Full one-shot credit in basis points (100%).
pub const FULL_ONE_SHOT_CREDIT_BPS: u16 = 10_000;
/// Clean multi-turn iterative partial credit in basis points (70%).
pub const ITERATIVE_PARTIAL_CREDIT_BPS: u16 = 7_000;
/// Assisted or post-error partial credit in basis points (50%).
pub const ASSISTED_PARTIAL_CREDIT_BPS: u16 = 5_000;

/// Explicit D9 completion credit tier separating clean one-shot full credit
/// from iterative multi-turn and assisted/repaired partial credit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CreditTier {
    /// Session is in progress, abstained, or given up (no completion credit).
    #[default]
    None,
    /// All required slots completed cleanly in a single submission turn (100% credit).
    FullOneShot,
    /// Completed cleanly across >=2 turns after partial-fill display (partial credit).
    IterativePartial,
    /// Completed after an error, hint, or unattributed rejection (damped partial credit).
    AssistedPartial,
}

/// Structured adjudication ticket emitted when a learner flags a plausible unseen alternative.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AdjudicationTicket {
    pub lattice_id: String,
    pub candidate_surface: String,
    pub filled_slots: BTreeMap<SlotId, String>,
    pub open_slots: Vec<SlotId>,
    pub locked_branches: BTreeMap<String, String>,
}

/// Separate fluency metrics tracked independently of SRS LP mastery (Kotogram plan §7, D9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FluencyMetrics {
    pub independent_first_attempt: bool,
    pub assisted_completion: bool,
    pub one_shot_sentence_fluency: bool,
    /// D9 full-credit flag: `true` ONLY when all required slots were completed
    /// cleanly in a single submission turn (no prior partial-fill display, no
    /// error, no hint, no feedback taint, no give-up).
    #[cfg_attr(feature = "serde", serde(default))]
    pub one_shot_complete: bool,
    /// `true` when completed via multi-turn iterative fill or after assistance/error.
    #[cfg_attr(feature = "serde", serde(default))]
    pub iterative_partial_credit: bool,
    /// Count of turns that filled >=1 slot while leaving required slots open.
    #[cfg_attr(feature = "serde", serde(default))]
    pub partial_fill_turns: u32,
    /// Explicit D9 credit tier (`none`, `full_one_shot`, `iterative_partial`, `assisted_partial`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub credit_tier: CreditTier,
    /// Completion credit weight in basis points (`0`, `5_000`, `7_000`, or `10_000`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub credit_bps: u16,
    /// Legacy raw per-slot score sum (`10` per filled slot; preserved for frozen tests).
    pub total_score: u32,
    /// D9 credit-weighted completion score (`total_score * credit_bps / 10_000`; `0` until completed).
    #[cfg_attr(feature = "serde", serde(default))]
    pub effective_score: u32,
}

/// Immutable turn result returned by [`GradeSession::submit`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TurnResult {
    pub outcome: TurnOutcome,
    pub feedback: Vec<FeedbackCode>,
    /// Current partial or completed display string (e.g. `きのう ＿＿ のみました`).
    pub partial_display: String,
    /// Zero-leak learner view (placed fragments + `more_needed: bool`, zero slot IDs/counts).
    pub learner_view: LearnerView,
    /// Evidence entries added or updated during THIS turn (empty on no-op repeat Enter).
    pub turn_evidence: BTreeMap<LpId, EvidenceKind>,
    /// Full authoritative monotone evidence ledger across the session so far.
    pub cumulative_evidence: BTreeMap<LpId, EvidenceKind>,
    /// Non-farmable score awarded on this turn (`0` on repeat Enter / errors / no-ops).
    pub score_delta: u32,
    pub status: SessionStatus,
    pub locked_branches: BTreeMap<String, String>,
    pub metrics: FluencyMetrics,
}

impl TurnResult {
    /// Convert [`Self::turn_evidence`] into validated shared [`EvidenceRecord`]s.
    pub fn turn_evidence_records(
        &self,
        tick_ms: i64,
    ) -> Result<Vec<EvidenceRecord>, ContractError> {
        evidence_map_to_contract_records(&self.turn_evidence, None, tick_ms)
    }

    /// Convert [`Self::cumulative_evidence`] into validated shared [`EvidenceRecord`]s.
    pub fn cumulative_evidence_records(
        &self,
        tick_ms: i64,
    ) -> Result<Vec<EvidenceRecord>, ContractError> {
        evidence_map_to_contract_records(&self.cumulative_evidence, None, tick_ms)
    }
}

/// Recorded state for a single filled slot.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FilledSlot {
    pub slot_id: SlotId,
    pub realization_id: RealizationId,
    pub canonical_display: String,
    pub chosen_register: Option<Register>,
    pub is_alternate_meaning: bool,
    pub filled_on_turn: u32,
    #[cfg_attr(feature = "serde", serde(default))]
    pub after_partial_fill: bool,
    pub had_prior_error: bool,
    pub had_hint: bool,
}

/// Audit trail record proving retry/repair history without erasing `UnaidedError`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AuditEntry {
    pub turn: u32,
    pub normalized_input: String,
    pub outcome: TurnOutcome,
}

/// Stateful partial-credit grading session for one [`RealizationLattice`].
#[derive(Debug, Clone)]
pub struct GradeSession {
    lattice: RealizationLattice,
    host_partials: BTreeMap<SlotId, Vec<HostStemPartial>>,
    sentence_alts: Vec<SentenceAlternative>,
    expanded_real_surfaces: BTreeMap<(SlotId, RealizationId), Vec<String>>,
    expanded_host_surfaces: BTreeMap<Vec<String>, Vec<String>>,
    expanded_alt_surfaces: BTreeMap<RealizationId, Vec<String>>,
    completed_alt: Option<SentenceAlternative>,
    status: SessionStatus,
    turn_count: u32,
    partial_fill_turns: u32,
    filled_slots: BTreeMap<SlotId, FilledSlot>,
    partial_hosts: BTreeMap<SlotId, HostStemPartial>,
    locked_branches: BTreeMap<String, String>,
    hinted_slots: BTreeSet<SlotId>,
    errored_slots: BTreeSet<SlotId>,
    /// Slots that were still open when an unrecognized input was rejected.
    /// Subsequent fills of these slots (and `lp_bindings` referencing them) record
    /// `AssistedOrHint` so feedback-dependent repairs cannot launder into
    /// `UnaidedCorrect`, without fabricating `UnaidedError` or tainting
    /// already-settled independent choices.
    feedback_tainted_slots: BTreeSet<SlotId>,
    credit_awarded_slots: BTreeSet<SlotId>,
    evidence: BTreeMap<LpId, EvidenceKind>,
    last_rejected_input: Option<String>,
    last_contrast_near_misses: Vec<(SlotId, Realization)>,
    had_any_error: bool,
    had_any_hint: bool,
    used_alternate_register: bool,
    metrics: FluencyMetrics,
    adjudication_ticket: Option<AdjudicationTicket>,
    audit_log: Vec<AuditEntry>,
}

const SCORE_PER_SLOT: u32 = 10;

impl GradeSession {
    /// Validate the lattice and construct a fresh grading session.
    pub fn new(lattice: RealizationLattice) -> Result<Self, LatticeValidationError> {
        Self::with_host_partials(lattice, Vec::new())
    }

    /// Validate the lattice and optional host-stem partial-placement specs, and construct a session.
    pub fn with_host_partials(
        lattice: RealizationLattice,
        host_partials: Vec<HostStemPartial>,
    ) -> Result<Self, LatticeValidationError> {
        Self::with_side_tables(lattice, host_partials, Vec::new())
    }

    /// Validate the lattice, optional host-stem partial specs, and sentence-level
    /// alternative paths, and construct a fresh grading session.
    pub fn with_side_tables(
        lattice: RealizationLattice,
        host_partials: Vec<HostStemPartial>,
        sentence_alts: Vec<SentenceAlternative>,
    ) -> Result<Self, LatticeValidationError> {
        lattice.validate()?;
        lattice.validate_host_partials(&host_partials)?;
        lattice.validate_sentence_alternatives(&sentence_alts)?;
        let mut expanded_real_surfaces = BTreeMap::new();
        for slot in &lattice.slots {
            for real in &slot.realizations {
                let exp = expand_orthography_surfaces(
                    &real.accepted_surfaces,
                    Some(real.canonical_display.as_str()),
                );
                expanded_real_surfaces.insert((slot.id.clone(), real.id.clone()), exp);
            }
        }
        let mut expanded_host_surfaces = BTreeMap::new();
        for partial in &host_partials {
            expanded_host_surfaces
                .entry(partial.host_surfaces.clone())
                .or_insert_with(|| {
                    expand_orthography_surfaces(
                        &partial.host_surfaces,
                        Some(partial.host_display.as_str()),
                    )
                });
        }
        let mut expanded_alt_surfaces = BTreeMap::new();
        for alt in &sentence_alts {
            let exp = expand_orthography_surfaces(
                &alt.accepted_surfaces,
                Some(alt.canonical_display.as_str()),
            );
            expanded_alt_surfaces.insert(alt.id.clone(), exp);
        }
        let mut by_slot: BTreeMap<SlotId, Vec<HostStemPartial>> = BTreeMap::new();
        for partial in host_partials {
            by_slot
                .entry(partial.slot_id.clone())
                .or_default()
                .push(partial);
        }
        Ok(Self {
            lattice,
            host_partials: by_slot,
            sentence_alts,
            expanded_real_surfaces,
            expanded_host_surfaces,
            expanded_alt_surfaces,
            completed_alt: None,
            status: SessionStatus::InProgress,
            turn_count: 0,
            partial_fill_turns: 0,
            filled_slots: BTreeMap::new(),
            partial_hosts: BTreeMap::new(),
            locked_branches: BTreeMap::new(),
            hinted_slots: BTreeSet::new(),
            errored_slots: BTreeSet::new(),
            feedback_tainted_slots: BTreeSet::new(),
            credit_awarded_slots: BTreeSet::new(),
            evidence: BTreeMap::new(),
            last_rejected_input: None,
            last_contrast_near_misses: Vec::new(),
            had_any_error: false,
            had_any_hint: false,
            used_alternate_register: false,
            metrics: FluencyMetrics::default(),
            adjudication_ticket: None,
            audit_log: Vec::new(),
        })
    }

    pub fn status(&self) -> SessionStatus {
        self.status
    }

    pub fn evidence(&self) -> &BTreeMap<LpId, EvidenceKind> {
        &self.evidence
    }

    pub fn locked_branches(&self) -> &BTreeMap<String, String> {
        &self.locked_branches
    }

    pub fn metrics(&self) -> FluencyMetrics {
        self.metrics
    }

    /// Returns `true` iff the learner completed all required slots cleanly in a
    /// single submission turn (Principal Ruling D9 full-credit condition).
    pub fn one_shot_complete(&self) -> bool {
        self.metrics.one_shot_complete
    }

    /// Returns the explicit D9 credit tier for this session.
    pub fn credit_tier(&self) -> CreditTier {
        self.metrics.credit_tier
    }

    /// D9 SRS/evidence-damped view of the authoritative evidence ledger:
    /// - Clean one-shot completions preserve every `UnaidedCorrect` LP verbatim.
    /// - Any LP whose slot(s) or discontinuous `LpSpanBinding` were filled on a
    ///   subsequent turn after a prior partial-fill display (`after_partial_fill`)
    ///   is damped from `UnaidedCorrect` to `AssistedOrHint`, while initial-turn
    ///   unaided recalls (produced before seeing any `___` partial-fill display)
    ///   and sticky `UnaidedError` records are preserved unchanged.
    pub fn damped_srs_evidence(&self) -> BTreeMap<LpId, EvidenceKind> {
        if self.partial_fill_turns == 0 {
            return self.evidence.clone();
        }
        let mut pre_partial_lps = BTreeSet::new();
        let mut post_partial_lps = BTreeSet::new();
        for (slot_id, filled) in &self.filled_slots {
            if !filled.after_partial_fill {
                if let Some(slot) = self.lattice.slots.iter().find(|s| &s.id == slot_id) {
                    if let Some(real) = slot
                        .realizations
                        .iter()
                        .find(|r| r.id == filled.realization_id)
                    {
                        for lp in &real.probed_lps {
                            pre_partial_lps.insert(lp.clone());
                        }
                    }
                }
            }
        }
        for (slot_id, filled) in &self.filled_slots {
            if filled.after_partial_fill {
                if let Some(alt) = self
                    .completed_alt
                    .as_ref()
                    .filter(|a| a.id == filled.realization_id)
                {
                    for lp in &alt.probed_lps {
                        if !pre_partial_lps.contains(lp) {
                            post_partial_lps.insert(lp.clone());
                        }
                    }
                    continue;
                }
                if let Some(slot) = self.lattice.slots.iter().find(|s| &s.id == slot_id) {
                    if let Some(real) = slot
                        .realizations
                        .iter()
                        .find(|r| r.id == filled.realization_id)
                    {
                        for lp in &real.probed_lps {
                            post_partial_lps.insert(lp.clone());
                        }
                    }
                }
            }
        }
        for binding in &self.lattice.lp_bindings {
            let any_post_partial = binding.required_slots.iter().any(|sid| {
                self.filled_slots
                    .get(sid)
                    .is_some_and(|f| f.after_partial_fill)
            });
            if any_post_partial {
                post_partial_lps.insert(binding.lp_id.clone());
            }
        }

        let mut out = self.evidence.clone();
        for lp in post_partial_lps {
            if let Some(kind) = out.get_mut(&lp) {
                if *kind == EvidenceKind::UnaidedCorrect {
                    *kind = EvidenceKind::AssistedOrHint;
                }
            }
        }
        out
    }

    pub fn adjudication_ticket(&self) -> Option<&AdjudicationTicket> {
        self.adjudication_ticket.as_ref()
    }

    pub fn audit_log(&self) -> &[AuditEntry] {
        &self.audit_log
    }

    pub fn filled_slots(&self) -> &BTreeMap<SlotId, FilledSlot> {
        &self.filled_slots
    }

    pub fn hinted_slots(&self) -> &BTreeSet<SlotId> {
        &self.hinted_slots
    }

    pub fn errored_slots(&self) -> &BTreeSet<SlotId> {
        &self.errored_slots
    }

    pub fn feedback_tainted_slots(&self) -> &BTreeSet<SlotId> {
        &self.feedback_tainted_slots
    }

    pub fn completed_alt(&self) -> Option<&SentenceAlternative> {
        self.completed_alt.as_ref()
    }

    pub fn had_any_error(&self) -> bool {
        self.had_any_error
    }

    pub fn had_any_hint(&self) -> bool {
        self.had_any_hint
    }

    pub fn partial_hosts(&self) -> &BTreeMap<SlotId, HostStemPartial> {
        &self.partial_hosts
    }

    pub fn lattice(&self) -> &RealizationLattice {
        &self.lattice
    }

    pub fn sentence_alternatives(&self) -> &[SentenceAlternative] {
        &self.sentence_alts
    }

    /// Convert the full authoritative monotone evidence ledger into validated shared
    /// [`EvidenceRecord`]s.
    pub fn evidence_records(&self, tick_ms: i64) -> Result<Vec<EvidenceRecord>, ContractError> {
        evidence_map_to_contract_records(&self.evidence, None, tick_ms)
    }

    /// Deterministically replay one or more previously accepted slot fills by exact
    /// `(slot_id, realization_id)` as a single turn, failing closed on unknown IDs,
    /// already-filled or duplicate slots, contrast near-misses, finalized sessions,
    /// or policy/branch conflicts.
    pub fn replay_slot_fills(
        &mut self,
        fills: &[(SlotId, RealizationId)],
    ) -> Result<TurnResult, ContractError> {
        if self.status != SessionStatus::InProgress {
            return Err(ContractError::InvalidFormat {
                field: "fills",
                reason: format!("cannot replay fills on finalized session {:?}", self.status),
            });
        }
        if fills.is_empty() {
            return Err(ContractError::EmptyField { field: "fills" });
        }
        let mut seen_slots = BTreeSet::new();
        let mut resolved = Vec::with_capacity(fills.len());
        for (slot_id, realization_id) in fills {
            if !seen_slots.insert(slot_id.clone()) {
                return Err(ContractError::InvalidFormat {
                    field: "slot_id",
                    reason: format!("duplicate slot_id in replay_slot_fills: {slot_id}"),
                });
            }
            if self.filled_slots.contains_key(slot_id) {
                return Err(ContractError::InvalidFormat {
                    field: "slot_id",
                    reason: format!("slot already filled during replay: {slot_id}"),
                });
            }
            let slot = self
                .lattice
                .slots
                .iter()
                .find(|s| &s.id == slot_id)
                .ok_or_else(|| ContractError::InvalidFormat {
                    field: "slot_id",
                    reason: format!("unknown slot_id during replay: {slot_id}"),
                })?;
            let real = slot
                .realizations
                .iter()
                .find(|r| &r.id == realization_id)
                .ok_or_else(|| ContractError::InvalidFormat {
                    field: "realization_id",
                    reason: format!(
                        "unknown realization_id {} for slot {}",
                        realization_id.0, slot_id
                    ),
                })?;
            if real.is_contrast_near_miss {
                return Err(ContractError::InvalidFormat {
                    field: "realization_id",
                    reason: format!(
                        "cannot replay contrast near-miss realization {}",
                        realization_id.0
                    ),
                });
            }
            resolved.push((slot_id.clone(), real.clone()));
        }
        if let Err(rej) = self.check_sequence_policy_and_branches(&resolved) {
            let reason = match rej {
                PolicyOrBranchRejection::RegisterMismatch {
                    slot_id,
                    required,
                    actual,
                    ..
                } => format!(
                    "replay register mismatch on slot {slot_id}: required {required:?}, got {actual:?}"
                ),
                PolicyOrBranchRejection::BranchConflict {
                    slot_id,
                    branch_key,
                    locked_value,
                    attempted_value,
                } => format!(
                    "replay branch conflict on slot {slot_id} ({branch_key}): locked {locked_value}, got {attempted_value}"
                ),
            };
            return Err(ContractError::InvalidFormat {
                field: "fills",
                reason,
            });
        }

        let summary_input = resolved
            .iter()
            .map(|(_, r)| r.canonical_display.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        self.turn_count += 1;
        let res = self.commit_fills(resolved);
        self.audit_log.push(AuditEntry {
            turn: self.turn_count,
            normalized_input: summary_input,
            outcome: res.outcome.clone(),
        });
        Ok(res)
    }

    /// Leak-free learner view exposing only placed fragments in canonical order
    /// plus `more_needed: bool` (never unfilled slot IDs, slot counts, or `lattice_id`).
    pub fn learner_view(&self) -> LearnerView {
        if let Some(alt) = &self.completed_alt {
            return LearnerView {
                placed_fragments: alt_fragments(alt),
                more_needed: false,
                collapsed_partial: self.render_collapsed_partial(),
                completed_sentence: Some(self.render_partial_display()),
                status: self.status,
            };
        }
        let mut ordered: Vec<&SlotSpec> = self.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let mut placed_fragments = Vec::new();
        let mut more_needed = false;
        for slot in ordered {
            if let Some(filled) = self.filled_slots.get(&slot.id) {
                placed_fragments.push(filled.canonical_display.clone());
            } else if let Some(partial) = self.partial_hosts.get(&slot.id) {
                placed_fragments.push(partial.host_display.clone());
                if !slot.optional {
                    more_needed = true;
                }
            } else if !slot.optional {
                more_needed = true;
            }
        }
        let completed_sentence = if self.status == SessionStatus::Completed {
            Some(self.render_partial_display())
        } else {
            None
        };
        LearnerView {
            placed_fragments,
            more_needed,
            collapsed_partial: self.render_collapsed_partial(),
            completed_sentence,
            status: self.status,
        }
    }

    /// Render the D9 collapsed partial-fill display: each contiguous run of 1+
    /// unfilled required slots collapses to a single unspaced `___` (zero
    /// slot-count leak; optional unfilled slots never produce `___`).
    ///
    /// Examples:
    /// - No filled slots: `___`
    /// - Leading filled, trailing missing: `[partial]___`
    /// - Leading missing, middle filled, trailing missing: `___[partial]___`
    /// - Multiple islands with missing runs: `___[partial1]___[partial2]___`
    pub fn render_collapsed_partial(&self) -> String {
        if let Some(alt) = &self.completed_alt {
            let mut rendered = alt_fragments(alt).concat();
            if self.status == SessionStatus::Completed
                && !self.lattice.terminal_punctuation.is_empty()
            {
                rendered.push_str(&self.lattice.terminal_punctuation);
            }
            return rendered;
        }
        let mut ordered: Vec<&SlotSpec> = self.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let mut rendered = String::new();
        let mut in_missing_run = false;

        for slot in ordered {
            if let Some(filled) = self.filled_slots.get(&slot.id) {
                if in_missing_run {
                    rendered.push_str("___");
                    in_missing_run = false;
                }
                rendered.push_str(&filled.canonical_display);
            } else if let Some(partial) = self.partial_hosts.get(&slot.id) {
                if in_missing_run {
                    rendered.push_str("___");
                }
                rendered.push_str(&partial.host_display);
                in_missing_run = true;
            } else if !slot.optional {
                in_missing_run = true;
            }
        }
        if in_missing_run {
            rendered.push_str("___");
        }
        if self.status == SessionStatus::Completed && !self.lattice.terminal_punctuation.is_empty()
        {
            rendered.push_str(&self.lattice.terminal_punctuation);
        }
        rendered
    }

    /// Render current partial or completed sentence using canonical `display_order`.
    pub fn render_partial_display(&self) -> String {
        if let Some(alt) = &self.completed_alt {
            let mut rendered = alt_fragments(alt).join(" ");
            if self.status == SessionStatus::Completed
                && !self.lattice.terminal_punctuation.is_empty()
            {
                rendered.push_str(&self.lattice.terminal_punctuation);
            }
            return rendered;
        }
        let mut ordered: Vec<&SlotSpec> = self.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let mut parts: Vec<String> = Vec::new();
        for slot in ordered {
            if let Some(filled) = self.filled_slots.get(&slot.id) {
                parts.push(filled.canonical_display.clone());
            } else if let Some(partial) = self.partial_hosts.get(&slot.id) {
                let placeholder = if slot.placeholder.is_empty() {
                    "＿＿"
                } else {
                    slot.placeholder.as_str()
                };
                parts.push(format!("{}{}", partial.host_display, placeholder));
            } else if !slot.optional {
                parts.push(slot.placeholder.clone());
            }
        }
        let mut rendered = parts.join(" ");
        if self.status == SessionStatus::Completed && !self.lattice.terminal_punctuation.is_empty()
        {
            rendered.push_str(&self.lattice.terminal_punctuation);
        }
        rendered
    }

    /// Mark an open slot as assisted/hinted. Subsequent completion of this slot records
    /// `AssistedOrHint` (unless an LP already recorded `UnaidedError`, which is preserved).
    /// Already-filled slots are a no-op so a later hint cannot erase an earlier independent proof.
    pub fn apply_hint(&mut self, slot_id: &SlotId) -> Option<FeedbackCode> {
        if self.status != SessionStatus::InProgress {
            return Some(FeedbackCode::SessionAlreadyFinalized {
                status: self.status,
            });
        }
        if self.filled_slots.contains_key(slot_id) {
            return Some(FeedbackCode::AlreadyFilledNoOp {
                slot_id: slot_id.clone(),
            });
        }
        if self.lattice.slots.iter().any(|s| &s.id == slot_id) {
            self.hinted_slots.insert(slot_id.clone());
            self.had_any_hint = true;
            Some(FeedbackCode::HintApplied {
                slot_id: slot_id.clone(),
            })
        } else {
            None
        }
    }

    /// Trigger the neutral *Challenge / Mark valid?* flow for an unseen plausible Japanese
    /// alternative. Emits `EvidenceKind::AbstainUnseenAlt` for unresolved/challenged target
    /// LPs (zero penalty), preserves already-earned `UnaidedCorrect` on previously filled
    /// slots, never erases earlier confirmed `UnaidedError`s from prior turns, and emits a
    /// structured [`AdjudicationTicket`] for Curator review.
    pub fn challenge_unseen_alt(
        &mut self,
        candidate_surface: Option<&str>,
    ) -> Option<AdjudicationTicket> {
        if self.status != SessionStatus::InProgress {
            return self.adjudication_ticket.clone();
        }
        let surface = match candidate_surface {
            Some(s) => normalize_surface(s),
            None => self.last_rejected_input.clone().unwrap_or_default(),
        };

        // All target LPs not already finalized (e.g. UnaidedCorrect, AssistedOrHint,
        // or an earlier confirmed UnaidedError) become neutral AbstainUnseenAlt.
        // Unrecognized inputs never insert UnaidedError, so challenging one is
        // automatically neutral without needing rollback or risking laundering.
        for lp in self.lattice.all_target_lps() {
            self.evidence
                .entry(lp)
                .or_insert(EvidenceKind::AbstainUnseenAlt);
        }

        let open_slots: Vec<SlotId> = self
            .lattice
            .slots
            .iter()
            .filter(|s| !self.filled_slots.contains_key(&s.id))
            .map(|s| s.id.clone())
            .collect();
        let filled_map: BTreeMap<SlotId, String> = self
            .filled_slots
            .iter()
            .map(|(k, v)| (k.clone(), v.canonical_display.clone()))
            .collect();

        let ticket = AdjudicationTicket {
            lattice_id: self.lattice.lattice_id.clone(),
            candidate_surface: surface,
            filled_slots: filled_map,
            open_slots,
            locked_branches: self.locked_branches.clone(),
        };
        self.adjudication_ticket = Some(ticket.clone());
        self.status = SessionStatus::Abstained;
        Some(ticket)
    }

    /// Abandon the current prompt without signaling an answer reveal: records
    /// `Unobserved` on all untouched/unprobed target LPs while preserving any prior
    /// confirmed `UnaidedError`, `UnaidedCorrect`, `AssistedOrHint`, or `ExposedOnly`.
    pub fn give_up(&mut self) -> BTreeMap<LpId, EvidenceKind> {
        self.give_up_with_reveal(false)
    }

    /// Abandon the current prompt, marking untouched/unprobed target LPs as
    /// `ExposedOnly` when `answer_revealed` is `true` and `Unobserved` otherwise.
    /// Already-recorded evidence (such as confirmed `UnaidedError` or settled
    /// independent `UnaidedCorrect`) is always preserved.
    pub fn give_up_with_reveal(&mut self, answer_revealed: bool) -> BTreeMap<LpId, EvidenceKind> {
        if self.status != SessionStatus::InProgress {
            return self.evidence.clone();
        }

        let fallback = if answer_revealed {
            EvidenceKind::ExposedOnly
        } else {
            EvidenceKind::Unobserved
        };
        for lp in self.lattice.all_target_lps() {
            self.evidence.entry(lp).or_insert(fallback);
        }

        self.status = SessionStatus::GivenUp;
        self.evidence.clone()
    }

    /// Returns the `(slot_id, realization)` pairs matched when the most recent `submit()`
    /// rejected with `TurnOutcome::RejectedContrastNearMiss` (empty otherwise).
    pub fn last_contrast_near_misses(&self) -> &[(SlotId, Realization)] {
        &self.last_contrast_near_misses
    }

    /// Submit one user turn (already converted to kana/kanji via `kg-input` or OS IME).
    pub fn submit(&mut self, raw_input: &str) -> TurnResult {
        self.last_contrast_near_misses.clear();
        if self.status != SessionStatus::InProgress {
            return self.make_result(
                TurnOutcome::SessionAlreadyFinalized {
                    status: self.status,
                },
                vec![FeedbackCode::SessionAlreadyFinalized {
                    status: self.status,
                }],
                BTreeMap::new(),
                0,
            );
        }

        let normalized = normalize_surface(raw_input);
        if normalized.is_empty() {
            return self.make_result(
                TurnOutcome::EmptyInputNoOp,
                vec![FeedbackCode::EmptyInputNoOp],
                BTreeMap::new(),
                0,
            );
        }

        self.turn_count += 1;

        // 0. Prefer primary (full-credit) sentence-level alternatives so valid
        //    omitted-slot or extra-slot sentences complete immediately instead of
        //    leaving an omitted canonical slot open.
        if let Some(res) = self.try_sentence_alternative(&normalized, false) {
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized,
                outcome: res.outcome.clone(),
            });
            return res;
        }

        // 1. Try single open slot match.
        if let Some(res) = self.try_single_open_slot(&normalized) {
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized,
                outcome: res.outcome.clone(),
            });
            return res;
        }

        // 2. Try single-turn multi-slot / full-sentence match (respecting DAG ordering).
        if let Some(res) = self.try_multi_slot(&normalized) {
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized,
                outcome: res.outcome.clone(),
            });
            return res;
        }

        // 3. Try alternate-meaning / register-tagged sentence-level alternatives.
        if let Some(res) = self.try_sentence_alternative(&normalized, true) {
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized,
                outcome: res.outcome.clone(),
            });
            return res;
        }

        // 3. Repeat-Enter guard: if input matches already-filled slot(s) consistently,
        //    return no-op with 0 credit and empty turn_evidence; if it contradicts a
        //    committed filled slot (branch/register conflict or contrast near-miss),
        //    reject cleanly without granting credit or clobbering settled evidence.
        if let Some(res) = self.try_filled_slot_match(&normalized) {
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized,
                outcome: res.outcome.clone(),
            });
            return res;
        }

        // 4. Prompt-independent lone-fragment guard (bare particles & detached auxiliaries
        //    decided strictly by token class so every bare particle gets the exact same
        //    non-penalizing, non-crediting reply with zero per-prompt oracle leak).
        if self.is_lone_fragment_token_class(&normalized) {
            let outcome = TurnOutcome::RejectedLoneFragment {
                fragment: normalized.clone(),
            };
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized.clone(),
                outcome: outcome.clone(),
            });
            return self.make_result(
                outcome,
                vec![FeedbackCode::LoneFragmentRejected {
                    fragment: normalized,
                }],
                BTreeMap::new(),
                0,
            );
        }

        // 5. Unrecognized input (typo, unknown surface, or plausible unseen alternative).
        // Never emit `UnaidedError` (even when only one required slot remains open):
        // unrecognized input is not a confidently diagnosed failure on any LP.
        // Taint all currently-open slots so subsequent feedback-dependent repairs
        // downgrade to `AssistedOrHint` instead of laundering into `UnaidedCorrect`,
        // leaving already-settled independent choices completely untouched.
        self.last_rejected_input = Some(normalized.clone());
        for slot in &self.lattice.slots {
            if !self.filled_slots.contains_key(&slot.id) {
                self.feedback_tainted_slots.insert(slot.id.clone());
            }
        }

        let outcome = TurnOutcome::Unrecognized {
            normalized_input: normalized.clone(),
        };
        self.audit_log.push(AuditEntry {
            turn: self.turn_count,
            normalized_input: normalized,
            outcome: outcome.clone(),
        });
        self.make_result(
            outcome,
            vec![FeedbackCode::UnrecognizedInput],
            BTreeMap::new(),
            0,
        )
    }

    fn try_single_open_slot(&mut self, normalized: &str) -> Option<TurnResult> {
        let mut matching_candidates: Vec<(SlotId, Realization)> = Vec::new();
        for slot in &self.lattice.slots {
            if self.filled_slots.contains_key(&slot.id) {
                continue;
            }
            let placed_partial = self.partial_hosts.get(&slot.id);
            for real in &slot.realizations {
                if let Some(partial) = placed_partial {
                    if !self.realization_compatible_with_partial(&slot.id, real, partial) {
                        continue;
                    }
                }
                if self.realization_matches_surface(&slot.id, real, normalized) {
                    matching_candidates.push((slot.id.clone(), real.clone()));
                }
            }
        }
        if !matching_candidates.is_empty() {
            return Some(self.resolve_single_slot_candidates(matching_candidates));
        }

        // Check suffix completion on slots that already have a placed host stem.
        let mut suffix_candidates: Vec<(SlotId, Realization)> = Vec::new();
        for slot in &self.lattice.slots {
            if self.filled_slots.contains_key(&slot.id) {
                continue;
            }
            let Some(placed_partial) = self.partial_hosts.get(&slot.id) else {
                continue;
            };
            for real in &slot.realizations {
                if self.realization_matches_partial_suffix(
                    &slot.id,
                    real,
                    placed_partial,
                    normalized,
                ) {
                    suffix_candidates.push((slot.id.clone(), real.clone()));
                }
            }
        }
        if !suffix_candidates.is_empty() {
            return Some(self.resolve_single_slot_candidates(suffix_candidates));
        }

        // Check host-stem partial placement on completely open slots.
        if !self.host_partials.is_empty() {
            let compact_input = canonicalize_orthography_chars(normalized);
            if !compact_input.is_empty() {
                for slot in &self.lattice.slots {
                    if self.filled_slots.contains_key(&slot.id)
                        || self.partial_hosts.contains_key(&slot.id)
                    {
                        continue;
                    }
                    if let Some(partials) = self.host_partials.get(&slot.id) {
                        if let Some(partial) = partials
                            .iter()
                            .find(|p| self.partial_matches_compact(p, &compact_input))
                        {
                            return Some(self.commit_turn_steps(
                                Vec::new(),
                                vec![(slot.id.clone(), partial.clone())],
                            ));
                        }
                    }
                }
            }
        }

        None
    }

    fn resolve_single_slot_candidates(
        &mut self,
        matching_candidates: Vec<(SlotId, Realization)>,
    ) -> TurnResult {
        // Prefer a valid fillable realization compatible with policy & locked branches first.
        for (slot_id, real) in &matching_candidates {
            if real.is_contrast_near_miss {
                continue;
            }
            if self.check_policy_and_branches(slot_id, real).is_ok() {
                return self.commit_fills(vec![(slot_id.clone(), real.clone())]);
            }
        }

        // Otherwise report the first structured rejection (contrast, register mismatch, or branch lock).
        let (slot_id, real) = matching_candidates
            .into_iter()
            .next()
            .expect("non-empty candidates");
        if real.is_contrast_near_miss {
            return self.apply_contrast_near_miss_rejection(vec![(slot_id, real)]);
        }

        match self.check_policy_and_branches(&slot_id, &real) {
            Err(rejection) => self.apply_branch_or_register_rejection(rejection),
            Ok(()) => unreachable!("compatible candidate already returned above"),
        }
    }

    fn try_multi_slot(&mut self, normalized: &str) -> Option<TurnResult> {
        if self.lattice.slots.len() < 2 || self.filled_slots.len() == self.lattice.slots.len() {
            return None;
        }

        // Segment across all lattice slots (already-filled + partially-placed + open) so
        // retyping a full or partial sentence after an earlier fill succeeds cleanly when
        // already-settled slots remain consistent with their committed realizations/branches.
        let compact = canonicalize_orthography_chars(normalized);
        if compact.is_empty() {
            return None;
        }
        let mut results: Vec<Vec<MultiStep>> = Vec::new();
        let mut used = BTreeSet::new();
        let mut current = Vec::new();
        self.segment_multi_slot(
            &compact,
            &self.lattice.slots,
            false,
            true,
            &mut used,
            &mut current,
            &mut results,
        );

        let mut first_ordering_err: Option<(SlotId, SlotId)> = None;
        let mut first_policy_err: Option<PolicyOrBranchRejection> = None;
        let mut non_completing_fallback: Option<Vec<(SlotId, Realization)>> = None;
        let mut partial_fallback: Option<Vec<MultiStep>> = None;

        // 1. Prefer a 0-partial-host fillable segmentation (covering >= 1 new fill) that
        //    satisfies DAG ordering, RegisterPolicy, and branch/filled consistency.
        //    Complete canonical fills commit immediately; non-completing fills defer to
        //    explicit `is_alternate_only` SentenceAlternatives (D37) before committing as partial.
        for seq in results {
            if !self.seq_has_new_work(&seq) {
                continue;
            }
            let new_partial_count = self.seq_new_partial_count(&seq);
            let seq_uses_partial = seq
                .iter()
                .any(|step| matches!(step, MultiStep::PartialHost(..)));
            let step_slots = step_slot_ids(&seq);
            if let Err((before, after)) = self.check_linear_ordering(&step_slots) {
                if first_ordering_err.is_none() {
                    first_ordering_err = Some((before, after));
                }
                continue;
            }
            let full_seq = full_steps(&seq);
            match self.check_sequence_policy_and_branches(&full_seq) {
                Ok(()) => {
                    if new_partial_count == 0 && !seq_uses_partial {
                        let new_fills: Vec<(SlotId, Realization)> = full_seq
                            .into_iter()
                            .filter(|(sid, _)| !self.filled_slots.contains_key(sid))
                            .collect();
                        if self.would_complete_all_required(&new_fills) {
                            return Some(self.commit_fills(new_fills));
                        } else if non_completing_fallback.is_none() {
                            non_completing_fallback = Some(new_fills);
                        }
                    } else if partial_fallback.is_none() {
                        partial_fallback = Some(seq);
                    }
                }
                Err(rej) => {
                    if new_partial_count == 0 && !seq_uses_partial && first_policy_err.is_none() {
                        first_policy_err = Some(rej);
                    }
                }
            }
        }

        if let Some(new_fills) = non_completing_fallback {
            if let Some(res) = self.try_sentence_alternative(normalized, true) {
                return Some(res);
            }
            return Some(self.commit_fills(new_fills));
        }

        if let Some(rej) = first_policy_err {
            return Some(self.apply_branch_or_register_rejection(rej));
        }

        // 2. Check segmentations containing contrast near-misses BEFORE accepting any
        //    partial-host fallback, so a contrast near-miss is never bypassed by splitting.
        let has_any_contrast = self
            .lattice
            .slots
            .iter()
            .any(|s| s.realizations.iter().any(|r| r.is_contrast_near_miss));
        if has_any_contrast {
            let mut contrast_results: Vec<Vec<MultiStep>> = Vec::new();
            used.clear();
            current.clear();
            self.segment_multi_slot(
                &compact,
                &self.lattice.slots,
                true,
                false,
                &mut used,
                &mut current,
                &mut contrast_results,
            );
            let mut first_contrast_policy_err: Option<PolicyOrBranchRejection> = None;
            for seq in contrast_results {
                let full_seq = full_steps(&seq);
                if !full_seq.iter().any(|(_, r)| r.is_contrast_near_miss)
                    || !full_seq
                        .iter()
                        .any(|(sid, _)| !self.filled_slots.contains_key(sid))
                {
                    continue;
                }
                let step_slots = step_slot_ids(&seq);
                if let Err((before, after)) = self.check_linear_ordering(&step_slots) {
                    if first_ordering_err.is_none() {
                        first_ordering_err = Some((before, after));
                    }
                    continue;
                }
                let non_contrast: Vec<(SlotId, Realization)> = full_seq
                    .iter()
                    .filter(|(_, r)| !r.is_contrast_near_miss)
                    .cloned()
                    .collect();
                match self.check_sequence_policy_and_branches(&non_contrast) {
                    Ok(()) => {
                        let misses: Vec<(SlotId, Realization)> = full_seq
                            .into_iter()
                            .filter(|(_, r)| r.is_contrast_near_miss)
                            .collect();
                        return Some(self.apply_contrast_near_miss_rejection(misses));
                    }
                    Err(rej) => {
                        if first_contrast_policy_err.is_none() {
                            first_contrast_policy_err = Some(rej);
                        }
                    }
                }
            }
            if let Some(rej) = first_contrast_policy_err {
                return Some(self.apply_branch_or_register_rejection(rej));
            }
        }

        if partial_fallback.is_some() || first_ordering_err.is_some() {
            if let Some(res) = self.try_sentence_alternative(normalized, true) {
                return Some(res);
            }
        }

        if let Some(seq) = partial_fallback {
            let mut new_fills = Vec::new();
            let mut new_partials = Vec::new();
            for step in seq {
                match step {
                    MultiStep::Full(sid, real) => {
                        if !self.filled_slots.contains_key(&sid) {
                            new_fills.push((sid, real));
                        }
                    }
                    MultiStep::PartialHost(sid, partial) => {
                        if !self.filled_slots.contains_key(&sid)
                            && !self.partial_hosts.contains_key(&sid)
                        {
                            new_partials.push((sid, partial));
                        }
                    }
                }
            }
            return Some(self.commit_turn_steps(new_fills, new_partials));
        }

        if let Some((before, after)) = first_ordering_err {
            self.had_any_error = true;
            return Some(self.make_result(
                TurnOutcome::RejectedOrderingViolation {
                    before: before.clone(),
                    after: after.clone(),
                },
                vec![FeedbackCode::OrderingViolation {
                    must_precede: before,
                    must_follow: after,
                }],
                BTreeMap::new(),
                0,
            ));
        }
        None
    }

    fn would_complete_all_required(&self, new_fills: &[(SlotId, Realization)]) -> bool {
        let all_required_covered = self.lattice.slots.iter().filter(|s| !s.optional).all(|s| {
            self.filled_slots.contains_key(&s.id) || new_fills.iter().any(|(sid, _)| sid == &s.id)
        });
        let all_partials_cleared = self
            .partial_hosts
            .keys()
            .all(|sid| new_fills.iter().any(|(fill_sid, _)| fill_sid == sid));
        all_required_covered && all_partials_cleared
    }

    fn commit_fills(&mut self, fills: Vec<(SlotId, Realization)>) -> TurnResult {
        self.commit_turn_steps(fills, Vec::new())
    }

    fn commit_turn_steps(
        &mut self,
        fills: Vec<(SlotId, Realization)>,
        new_partials: Vec<(SlotId, HostStemPartial)>,
    ) -> TurnResult {
        let mut filled_ids = Vec::with_capacity(fills.len() + new_partials.len());
        let mut turn_evidence = BTreeMap::new();
        let mut feedback = Vec::new();
        let mut score_delta = 0u32;
        let mut any_repaired = false;
        let mut any_alternate = false;

        for (slot_id, real) in fills {
            self.partial_hosts.remove(&slot_id);
            let had_prior_error = self.errored_slots.contains(&slot_id);
            let had_hint = self.hinted_slots.contains(&slot_id);
            let had_feedback_taint = self.feedback_tainted_slots.contains(&slot_id);
            // `FilledSlot.had_prior_error` reflects only confirmed diagnostic errors,
            // while turn-level `repaired_after_error` also flags repairs after an
            // unrecognized-input rejection.
            if had_prior_error || had_feedback_taint {
                any_repaired = true;
            }

            let is_alt_register = self.is_realization_alternate_register(&real);
            let is_alt = real.is_alternate_only || is_alt_register;
            if is_alt {
                any_alternate = true;
            }
            if is_alt_register {
                self.used_alternate_register = true;
            }

            // Lock register & branch constraints.
            if let Some(reg) = real.register {
                self.locked_branches
                    .insert("register".to_string(), reg.as_branch_value().to_string());
            }
            for (k, v) in &real.branch_constraints {
                self.locked_branches.insert(k.clone(), v.clone());
            }

            // Record slot fill.
            let after_partial_fill = self.partial_fill_turns > 0;
            self.filled_slots.insert(
                slot_id.clone(),
                FilledSlot {
                    slot_id: slot_id.clone(),
                    realization_id: real.id.clone(),
                    canonical_display: real.canonical_display.clone(),
                    chosen_register: real.register,
                    is_alternate_meaning: is_alt,
                    filled_on_turn: self.turn_count,
                    after_partial_fill,
                    had_prior_error,
                    had_hint,
                },
            );
            filled_ids.push(slot_id.clone());

            // Non-farmable score: awarded at most once per slot.
            if self.credit_awarded_slots.insert(slot_id.clone()) {
                score_delta += SCORE_PER_SLOT;
            }

            // Record per-LP evidence for this realization's probed LPs.
            let candidate_kind = if had_hint || had_feedback_taint {
                EvidenceKind::AssistedOrHint
            } else {
                EvidenceKind::UnaidedCorrect
            };
            for lp in &real.probed_lps {
                // Note: if `lp` ALREADY has `UnaidedError` (e.g. from prior register mismatch),
                // `record_evidence_monotone` preserves `UnaidedError` and refuses to overwrite!
                if self.record_evidence_monotone(lp.clone(), candidate_kind) {
                    turn_evidence.insert(lp.clone(), candidate_kind);
                }
            }
            for lp in &real.exposed_lps {
                if !self.evidence.contains_key(lp) {
                    self.evidence.insert(lp.clone(), EvidenceKind::ExposedOnly);
                    turn_evidence.insert(lp.clone(), EvidenceKind::ExposedOnly);
                }
            }

            // If an allowed alternate register was chosen under PreferredAllowAlternate,
            // ensure preferred-only target LPs get ZERO credit (Unobserved, unless already UnaidedError).
            // Non-register `is_alternate_only` realizations (e.g. lexical/particle alternates)
            // report `AcceptedAlternateMeaning` without flipping `used_alternate_register` or
            // prematurely marking unrelated preferred-register target LPs as `Unobserved`.
            if is_alt_register {
                if let RegisterPolicy::PreferredAllowAlternate {
                    preferred_target_lps,
                    ..
                } = &self.lattice.register_policy
                {
                    let mut uncredited = Vec::new();
                    for lp in preferred_target_lps.clone() {
                        if !real.probed_lps.contains(&lp) {
                            uncredited.push(lp.clone());
                            if !self.evidence.contains_key(&lp) {
                                self.evidence.insert(lp.clone(), EvidenceKind::Unobserved);
                                turn_evidence.insert(lp, EvidenceKind::Unobserved);
                            }
                        }
                    }
                    feedback.push(FeedbackCode::AcceptedAlternateMeaning {
                        slot_ids: vec![slot_id.clone()],
                        chosen_register: real.register,
                        uncredited_target_lps: uncredited,
                    });
                }
            } else if real.is_alternate_only {
                let uncredited = self
                    .lattice
                    .slots
                    .iter()
                    .find(|s| s.id == slot_id)
                    .map(|s| {
                        self.primary_target_lps_for_slot(s)
                            .into_iter()
                            .filter(|lp| !real.probed_lps.contains(lp))
                            .collect()
                    })
                    .unwrap_or_default();
                feedback.push(FeedbackCode::AcceptedAlternateMeaning {
                    slot_ids: vec![slot_id.clone()],
                    chosen_register: real.register,
                    uncredited_target_lps: uncredited,
                });
            }
        }

        for (slot_id, partial) in new_partials {
            if self.errored_slots.contains(&slot_id)
                || self.feedback_tainted_slots.contains(&slot_id)
            {
                any_repaired = true;
            }
            self.partial_hosts.insert(slot_id.clone(), partial);
            filled_ids.push(slot_id);
        }

        // Resolve multi-slot / discontinuous LP span bindings once ALL required slots are filled.
        for binding in self.lattice.lp_bindings.clone() {
            let all_filled = binding
                .required_slots
                .iter()
                .all(|sid| self.filled_slots.contains_key(sid));
            if !all_filled {
                continue;
            }
            let branch_compatible = binding
                .required_branch
                .iter()
                .all(|(k, v)| self.locked_branches.get(k) == Some(v));
            if !branch_compatible {
                if !self.evidence.contains_key(&binding.lp_id) {
                    self.evidence
                        .insert(binding.lp_id.clone(), EvidenceKind::Unobserved);
                    turn_evidence.insert(binding.lp_id.clone(), EvidenceKind::Unobserved);
                }
                continue;
            }
            let any_slot_errored = binding
                .required_slots
                .iter()
                .any(|sid| self.errored_slots.contains(sid));
            let any_slot_assisted = binding.required_slots.iter().any(|sid| {
                self.hinted_slots.contains(sid) || self.feedback_tainted_slots.contains(sid)
            });
            let resolved = if any_slot_errored {
                EvidenceKind::UnaidedError
            } else if any_slot_assisted {
                EvidenceKind::AssistedOrHint
            } else {
                EvidenceKind::UnaidedCorrect
            };
            if self.record_evidence_monotone(binding.lp_id.clone(), resolved) {
                turn_evidence.insert(binding.lp_id, resolved);
            }
        }

        if !any_alternate {
            feedback.push(FeedbackCode::SlotFilled {
                slot_ids: filled_ids.clone(),
                repaired_after_error: any_repaired,
            });
        }

        self.metrics.total_score += score_delta;

        let all_required_filled = self
            .lattice
            .slots
            .iter()
            .filter(|s| !s.optional)
            .all(|s| self.filled_slots.contains_key(&s.id))
            && self.partial_hosts.is_empty();

        if all_required_filled {
            self.status = SessionStatus::Completed;
            // Any remaining target LPs not observed on the chosen branch become Unobserved.
            for lp in self.lattice.all_target_lps() {
                if !self.evidence.contains_key(&lp) {
                    self.evidence.insert(lp.clone(), EvidenceKind::Unobserved);
                    turn_evidence.insert(lp, EvidenceKind::Unobserved);
                }
            }
            let clean =
                !self.had_any_error && !self.had_any_hint && self.feedback_tainted_slots.is_empty();
            let one_shot = clean && self.partial_fill_turns == 0 && self.turn_count == 1;
            let (credit_tier, credit_bps) = if one_shot {
                (CreditTier::FullOneShot, FULL_ONE_SHOT_CREDIT_BPS)
            } else if clean {
                (CreditTier::IterativePartial, ITERATIVE_PARTIAL_CREDIT_BPS)
            } else {
                (CreditTier::AssistedPartial, ASSISTED_PARTIAL_CREDIT_BPS)
            };
            self.metrics.independent_first_attempt = clean;
            self.metrics.assisted_completion = !clean;
            self.metrics.one_shot_sentence_fluency = one_shot;
            self.metrics.one_shot_complete = one_shot;
            self.metrics.iterative_partial_credit = !one_shot;
            self.metrics.partial_fill_turns = self.partial_fill_turns;
            self.metrics.credit_tier = credit_tier;
            self.metrics.credit_bps = credit_bps;
            self.metrics.effective_score = self
                .metrics
                .total_score
                .saturating_mul(u32::from(credit_bps))
                / 10_000;
            feedback.push(FeedbackCode::SentenceCompleted {
                meaning_ok: true,
                used_alternate_register: self.used_alternate_register,
            });
        } else {
            self.partial_fill_turns = self.partial_fill_turns.saturating_add(1);
            self.metrics.partial_fill_turns = self.partial_fill_turns;
        }

        self.make_result(
            TurnOutcome::Filled {
                filled_slots: filled_ids,
                is_alternate_meaning: any_alternate,
                repaired_after_error: any_repaired,
                completed_sentence: all_required_filled,
            },
            feedback,
            turn_evidence,
            score_delta,
        )
    }

    /// Monotone evidence recorder:
    /// - `UnaidedError` is absorbing/sticky: NEVER overwritten by `UnaidedCorrect` or `AssistedOrHint`.
    /// - `AssistedOrHint` is never upgraded to `UnaidedCorrect`.
    /// - `UnaidedCorrect` is never silently downgraded except by explicit `UnaidedError`? Wait:
    ///   within a single prompt, once an LP succeeded unaided on its completed span, subsequent
    ///   turns on *other* slots don't touch it; if a discontinuous multi-slot LP fails on part 2,
    ///   `UnaidedError` takes precedence.
    ///
    /// Returns `true` iff the ledger entry changed or was newly inserted.
    fn record_evidence_monotone(&mut self, lp: LpId, incoming: EvidenceKind) -> bool {
        match self.evidence.get(&lp).copied() {
            None => {
                self.evidence.insert(lp, incoming);
                true
            }
            Some(existing) => {
                let merged = merge_evidence(existing, incoming);
                if merged != existing {
                    self.evidence.insert(lp, merged);
                    true
                } else {
                    false
                }
            }
        }
    }

    fn check_register_policy_and_locked(
        &self,
        slot_id: &SlotId,
        register: Option<Register>,
    ) -> Result<(), PolicyOrBranchRejection> {
        if let Some(actual) = register {
            match &self.lattice.register_policy {
                RegisterPolicy::Any => {}
                RegisterPolicy::PreferredAllowAlternate {
                    preferred,
                    allowed_alternates,
                    ..
                } => {
                    if actual != *preferred && !allowed_alternates.contains(&actual) {
                        return Err(PolicyOrBranchRejection::RegisterMismatch {
                            slot_id: slot_id.clone(),
                            required: *preferred,
                            actual,
                            failed_lps: Vec::new(),
                        });
                    }
                }
                RegisterPolicy::Required {
                    required,
                    required_target_lps,
                } => {
                    if actual != *required {
                        return Err(PolicyOrBranchRejection::RegisterMismatch {
                            slot_id: slot_id.clone(),
                            required: *required,
                            actual,
                            failed_lps: required_target_lps.clone(),
                        });
                    }
                }
            }
            if let Some(locked) = self.locked_branches.get("register") {
                let attempted = actual.as_branch_value();
                if locked != attempted {
                    return Err(PolicyOrBranchRejection::BranchConflict {
                        slot_id: slot_id.clone(),
                        branch_key: "register".to_string(),
                        locked_value: locked.clone(),
                        attempted_value: attempted.to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    fn check_policy_and_branches(
        &self,
        slot_id: &SlotId,
        real: &Realization,
    ) -> Result<(), PolicyOrBranchRejection> {
        self.check_register_policy_and_locked(slot_id, real.register)?;
        for (k, v) in &real.branch_constraints {
            if let Some(locked) = self.locked_branches.get(k) {
                if locked != v {
                    return Err(PolicyOrBranchRejection::BranchConflict {
                        slot_id: slot_id.clone(),
                        branch_key: k.clone(),
                        locked_value: locked.clone(),
                        attempted_value: v.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    fn check_filled_slot_consistency(
        &self,
        slot_id: &SlotId,
        existing: &FilledSlot,
        real: &Realization,
    ) -> Result<(), PolicyOrBranchRejection> {
        self.check_policy_and_branches(slot_id, real)?;
        if real.id == existing.realization_id {
            return Ok(());
        }
        if real.register != existing.chosen_register {
            return Err(PolicyOrBranchRejection::BranchConflict {
                slot_id: slot_id.clone(),
                branch_key: "register".to_string(),
                locked_value: existing
                    .chosen_register
                    .map_or("none", Register::as_branch_value)
                    .to_string(),
                attempted_value: real
                    .register
                    .map_or("none", Register::as_branch_value)
                    .to_string(),
            });
        }
        if let Some(prev) = self
            .lattice
            .slots
            .iter()
            .find(|s| &s.id == slot_id)
            .and_then(|s| {
                s.realizations
                    .iter()
                    .find(|r| r.id == existing.realization_id)
            })
        {
            if real.branch_constraints != prev.branch_constraints {
                let (branch_key, locked_value, attempted_value) =
                    first_branch_diff(&prev.branch_constraints, &real.branch_constraints);
                return Err(PolicyOrBranchRejection::BranchConflict {
                    slot_id: slot_id.clone(),
                    branch_key,
                    locked_value,
                    attempted_value,
                });
            }
            let prev_lps: BTreeSet<&LpId> = prev.probed_lps.iter().collect();
            let curr_lps: BTreeSet<&LpId> = real.probed_lps.iter().collect();
            if real.is_alternate_only != prev.is_alternate_only || curr_lps != prev_lps {
                return Err(PolicyOrBranchRejection::BranchConflict {
                    slot_id: slot_id.clone(),
                    branch_key: "realization".to_string(),
                    locked_value: prev.id.0.clone(),
                    attempted_value: real.id.0.clone(),
                });
            }
        }
        Ok(())
    }

    fn check_sequence_policy_and_branches(
        &self,
        seq: &[(SlotId, Realization)],
    ) -> Result<(), PolicyOrBranchRejection> {
        let mut simulated_branches = self.locked_branches.clone();
        for (slot_id, real) in seq {
            if let Some(existing) = self.filled_slots.get(slot_id) {
                self.check_filled_slot_consistency(slot_id, existing, real)?;
                continue;
            }
            self.check_policy_and_branches(slot_id, real)?;
            if let Some(actual) = real.register {
                let attempted = actual.as_branch_value().to_string();
                if let Some(locked) = simulated_branches.get("register") {
                    if locked != &attempted {
                        return Err(PolicyOrBranchRejection::BranchConflict {
                            slot_id: slot_id.clone(),
                            branch_key: "register".to_string(),
                            locked_value: locked.clone(),
                            attempted_value: attempted,
                        });
                    }
                } else {
                    simulated_branches.insert("register".to_string(), attempted);
                }
            }
            for (k, v) in &real.branch_constraints {
                if let Some(locked) = simulated_branches.get(k) {
                    if locked != v {
                        return Err(PolicyOrBranchRejection::BranchConflict {
                            slot_id: slot_id.clone(),
                            branch_key: k.clone(),
                            locked_value: locked.clone(),
                            attempted_value: v.clone(),
                        });
                    }
                } else {
                    simulated_branches.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(())
    }

    fn check_linear_ordering(&self, seq: &[SlotId]) -> Result<(), (SlotId, SlotId)> {
        let mut pos = BTreeMap::new();
        for (idx, sid) in seq.iter().enumerate() {
            pos.insert(sid, idx);
        }
        // Compute transitive reachability in the DAG so ordering constraints like
        // A -> B -> C still enforce A before C even when B was filled on an earlier turn.
        let mut adj: BTreeMap<&SlotId, Vec<&SlotId>> = BTreeMap::new();
        for edge in &self.lattice.ordering {
            adj.entry(&edge.before).or_default().push(&edge.after);
        }
        for (idx_b, sid_b) in seq.iter().enumerate() {
            let mut visited = BTreeSet::new();
            let mut stack = vec![sid_b];
            while let Some(curr) = stack.pop() {
                if let Some(nexts) = adj.get(curr) {
                    for &nxt in nexts {
                        if visited.insert(nxt) {
                            if let Some(&idx_a) = pos.get(nxt) {
                                if idx_b > idx_a {
                                    return Err((sid_b.clone(), nxt.clone()));
                                }
                            }
                            stack.push(nxt);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_contrast_near_miss_rejection(
        &mut self,
        misses: Vec<(SlotId, Realization)>,
    ) -> TurnResult {
        self.last_contrast_near_misses = misses.clone();
        self.had_any_error = true;
        let primary_slot_id = misses
            .iter()
            .find(|(sid, _)| !self.filled_slots.contains_key(sid))
            .unwrap_or(&misses[0])
            .0
            .clone();
        let mut failed_lps = Vec::new();
        let mut seen_failed = BTreeSet::new();
        let mut turn_evidence = BTreeMap::new();
        let mut feedback = Vec::new();

        for (slot_id, real) in misses {
            // Only record UnaidedError on still-open slots so a contradictory re-entry
            // never retroactively clobbers an already-settled slot's evidence.
            if !self.filled_slots.contains_key(&slot_id) {
                self.errored_slots.insert(slot_id.clone());
                for lp in &real.contrast_failed_lps {
                    if seen_failed.insert(lp.clone()) {
                        failed_lps.push(lp.clone());
                    }
                    if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError) {
                        turn_evidence.insert(lp.clone(), EvidenceKind::UnaidedError);
                    }
                }
            }
            feedback.push(FeedbackCode::ContrastNearMiss {
                slot_id,
                contrast_code: real.contrast_code,
            });
        }

        self.make_result(
            TurnOutcome::RejectedContrastNearMiss {
                slot_id: primary_slot_id,
                failed_lps,
            },
            feedback,
            turn_evidence,
            0,
        )
    }

    fn apply_branch_or_register_rejection(&mut self, rej: PolicyOrBranchRejection) -> TurnResult {
        self.had_any_error = true;
        match rej {
            PolicyOrBranchRejection::RegisterMismatch {
                slot_id,
                required,
                actual,
                failed_lps,
            } => {
                let mut turn_evidence = BTreeMap::new();
                let recorded_failed_lps = if !self.filled_slots.contains_key(&slot_id) {
                    self.errored_slots.insert(slot_id.clone());
                    for lp in &failed_lps {
                        if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError) {
                            turn_evidence.insert(lp.clone(), EvidenceKind::UnaidedError);
                        }
                    }
                    failed_lps
                } else {
                    Vec::new()
                };
                self.make_result(
                    TurnOutcome::RejectedRegisterMismatch {
                        slot_id: slot_id.clone(),
                        required,
                        actual,
                        failed_lps: recorded_failed_lps,
                    },
                    vec![FeedbackCode::RegisterMismatch {
                        slot_id,
                        required,
                        actual,
                    }],
                    turn_evidence,
                    0,
                )
            }
            PolicyOrBranchRejection::BranchConflict {
                slot_id,
                branch_key,
                locked_value,
                attempted_value,
            } => {
                let mut turn_evidence = BTreeMap::new();
                if !self.filled_slots.contains_key(&slot_id) {
                    self.errored_slots.insert(slot_id.clone());
                    if let Some(slot) = self.lattice.slots.iter().find(|s| s.id == slot_id) {
                        for lp in self.primary_target_lps_for_slot(slot) {
                            if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError)
                            {
                                turn_evidence.insert(lp, EvidenceKind::UnaidedError);
                            }
                        }
                    }
                }
                self.make_result(
                    TurnOutcome::RejectedBranchConflict {
                        slot_id: slot_id.clone(),
                        branch_key: branch_key.clone(),
                        locked_value: locked_value.clone(),
                        attempted_value: attempted_value.clone(),
                    },
                    vec![FeedbackCode::BranchConflict {
                        slot_id,
                        branch_key,
                        locked_value,
                        attempted_value,
                    }],
                    turn_evidence,
                    0,
                )
            }
        }
    }

    fn is_register_alternate(&self, reg: Option<Register>) -> bool {
        if let RegisterPolicy::PreferredAllowAlternate {
            preferred,
            allowed_alternates,
            ..
        } = &self.lattice.register_policy
        {
            if let Some(reg) = reg {
                return reg != *preferred && allowed_alternates.contains(&reg);
            }
        }
        false
    }

    fn is_realization_alternate_register(&self, real: &Realization) -> bool {
        self.is_register_alternate(real.register)
    }

    fn alt_rejection_slot_id(&self) -> SlotId {
        self.lattice
            .slots
            .iter()
            .rev()
            .find(|s| !s.optional && !self.filled_slots.contains_key(&s.id))
            .or_else(|| self.lattice.slots.last())
            .expect("validated lattice has >= 1 slot")
            .id
            .clone()
    }

    fn alt_matches_session(&self, alt: &SentenceAlternative, compact_input: &str) -> bool {
        if compact_input.is_empty() {
            return false;
        }
        if self.filled_slots.is_empty() && self.partial_hosts.is_empty() {
            return self.alt_matches_compact(alt, compact_input);
        }
        if !alt.is_alternate_only && self.filled_slots.values().any(|f| f.is_alternate_meaning) {
            return false;
        }
        let mut ordered: Vec<&SlotSpec> = self.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let alt_canon_compact = canonicalize_orthography_chars(&alt.canonical_display);
        if self.alt_matches_compact(alt, compact_input) {
            let mut cursor = 0usize;
            let all_present_in_order = ordered.iter().all(|slot| {
                if let Some(filled) = self.filled_slots.get(&slot.id) {
                    let frag = compact_for_match(&filled.canonical_display);
                    if frag.is_empty() {
                        return false;
                    }
                    if let Some(pos) = alt_canon_compact[cursor..].find(&frag) {
                        cursor += pos + frag.len();
                        true
                    } else {
                        false
                    }
                } else if let Some(partial) = self.partial_hosts.get(&slot.id) {
                    let best_match = std::iter::once(&partial.host_display)
                        .chain(partial.host_surfaces.iter())
                        .filter_map(|surf| {
                            let frag = compact_for_match(surf);
                            (!frag.is_empty())
                                .then(|| {
                                    alt_canon_compact[cursor..]
                                        .find(&frag)
                                        .map(|pos| (pos, frag.len()))
                                })
                                .flatten()
                        })
                        .min_by_key(|(pos, _)| *pos);
                    if let Some((pos, len)) = best_match {
                        cursor += pos + len;
                        true
                    } else {
                        false
                    }
                } else {
                    true
                }
            });
            if all_present_in_order {
                return true;
            }
        }

        if !self.partial_hosts.is_empty() {
            return false;
        }

        let mut prefix_slot_surfs: Vec<Vec<String>> = Vec::new();
        let mut saw_unfilled = false;
        for slot in &ordered {
            if let Some(filled) = self.filled_slots.get(&slot.id) {
                if saw_unfilled {
                    return false;
                }
                let mut surfs = Vec::new();
                if let Some(real) = slot
                    .realizations
                    .iter()
                    .find(|r| r.id == filled.realization_id)
                {
                    for c in self.real_expanded_surfaces(&slot.id, real) {
                        if !c.is_empty() && !surfs.contains(c) {
                            surfs.push(c.clone());
                        }
                    }
                }
                let disp = canonicalize_orthography_chars(&filled.canonical_display);
                if !disp.is_empty() && !surfs.contains(&disp) {
                    surfs.push(disp);
                }
                if surfs.is_empty() {
                    return false;
                }
                prefix_slot_surfs.push(surfs);
            } else if !slot.optional {
                saw_unfilled = true;
            }
        }
        if !prefix_slot_surfs.is_empty() {
            return self.alt_expanded_surfaces(alt).iter().any(|compact_surf| {
                strip_filled_prefix(compact_surf, &prefix_slot_surfs)
                    .is_some_and(|tail| tail == compact_input)
            });
        }
        false
    }

    fn try_sentence_alternative(
        &mut self,
        normalized: &str,
        allow_alternate_only: bool,
    ) -> Option<TurnResult> {
        if self.sentence_alts.is_empty() {
            return None;
        }
        let compact = canonicalize_orthography_chars(normalized);
        if compact.is_empty() {
            return None;
        }
        let rej_slot = self.alt_rejection_slot_id();
        let matching: Vec<SentenceAlternative> = self
            .sentence_alts
            .iter()
            .filter(|alt| {
                (allow_alternate_only || !alt.is_alternate_only)
                    && self.alt_matches_session(alt, &compact)
            })
            .cloned()
            .collect();
        if matching.is_empty() {
            return None;
        }
        for alt in &matching {
            if self
                .check_register_policy_and_locked(&rej_slot, alt.register)
                .is_ok()
            {
                return Some(self.commit_sentence_alternative(alt.clone()));
            }
        }
        if !allow_alternate_only {
            return None;
        }
        let alt = matching.into_iter().next().expect("non-empty matching");
        match self.check_register_policy_and_locked(&rej_slot, alt.register) {
            Err(rej) => Some(self.apply_branch_or_register_rejection(rej)),
            Ok(()) => unreachable!("compatible alt already returned above"),
        }
    }

    fn commit_sentence_alternative(&mut self, alt: SentenceAlternative) -> TurnResult {
        self.partial_hosts.clear();
        let mut filled_ids = Vec::new();
        let mut turn_evidence = BTreeMap::new();
        let mut feedback = Vec::new();
        let mut score_delta = 0u32;

        let any_repaired = self.had_any_error || !self.feedback_tainted_slots.is_empty();
        let any_assisted = self.had_any_hint
            || !self.hinted_slots.is_empty()
            || !self.feedback_tainted_slots.is_empty();
        let is_alt_register = self.is_register_alternate(alt.register);
        let is_alt = alt.is_alternate_only || is_alt_register;
        if is_alt_register {
            self.used_alternate_register = true;
        }
        if let Some(reg) = alt.register {
            self.locked_branches
                .insert("register".to_string(), reg.as_branch_value().to_string());
        }

        let after_partial_fill = self.partial_fill_turns > 0;
        let mut target_slots: Vec<SlotId> = self
            .lattice
            .slots
            .iter()
            .filter(|s| !s.optional && !self.filled_slots.contains_key(&s.id))
            .map(|s| s.id.clone())
            .collect();
        if target_slots.is_empty() {
            target_slots = self
                .lattice
                .slots
                .iter()
                .filter(|s| !self.filled_slots.contains_key(&s.id))
                .map(|s| s.id.clone())
                .collect();
        }
        if target_slots.is_empty() {
            if let Some(first) = self.lattice.slots.first() {
                target_slots.push(first.id.clone());
            }
        }

        for slot_id in target_slots {
            let had_prior_error = self.errored_slots.contains(&slot_id);
            let had_hint = self.hinted_slots.contains(&slot_id);
            self.filled_slots.insert(
                slot_id.clone(),
                FilledSlot {
                    slot_id: slot_id.clone(),
                    realization_id: alt.id.clone(),
                    canonical_display: alt.canonical_display.clone(),
                    chosen_register: alt.register,
                    is_alternate_meaning: is_alt,
                    filled_on_turn: self.turn_count,
                    after_partial_fill,
                    had_prior_error,
                    had_hint,
                },
            );
            filled_ids.push(slot_id.clone());
            if self.credit_awarded_slots.insert(slot_id) {
                score_delta += SCORE_PER_SLOT;
            }
        }

        let candidate_kind = if any_assisted {
            EvidenceKind::AssistedOrHint
        } else {
            EvidenceKind::UnaidedCorrect
        };
        for lp in &alt.probed_lps {
            if self.record_evidence_monotone(lp.clone(), candidate_kind) {
                turn_evidence.insert(lp.clone(), candidate_kind);
            }
        }
        for lp in &alt.exposed_lps {
            if !self.evidence.contains_key(lp) {
                self.evidence.insert(lp.clone(), EvidenceKind::ExposedOnly);
                turn_evidence.insert(lp.clone(), EvidenceKind::ExposedOnly);
            }
        }

        if is_alt {
            let uncredited: Vec<LpId> = self
                .lattice
                .all_target_lps()
                .into_iter()
                .filter(|lp| !alt.probed_lps.contains(lp))
                .collect();
            for lp in &uncredited {
                if !self.evidence.contains_key(lp) {
                    self.evidence.insert(lp.clone(), EvidenceKind::Unobserved);
                    turn_evidence.insert(lp.clone(), EvidenceKind::Unobserved);
                }
            }
            feedback.push(FeedbackCode::AcceptedAlternateMeaning {
                slot_ids: filled_ids.clone(),
                chosen_register: alt.register,
                uncredited_target_lps: uncredited,
            });
        } else {
            feedback.push(FeedbackCode::SlotFilled {
                slot_ids: filled_ids.clone(),
                repaired_after_error: any_repaired,
            });
        }

        self.completed_alt = Some(alt);
        self.metrics.total_score += score_delta;
        self.status = SessionStatus::Completed;
        for lp in self.lattice.all_target_lps() {
            if !self.evidence.contains_key(&lp) {
                self.evidence.insert(lp.clone(), EvidenceKind::Unobserved);
                turn_evidence.insert(lp, EvidenceKind::Unobserved);
            }
        }
        let clean =
            !self.had_any_error && !self.had_any_hint && self.feedback_tainted_slots.is_empty();
        let one_shot = clean && self.partial_fill_turns == 0 && self.turn_count == 1;
        let (credit_tier, credit_bps) = if one_shot {
            (CreditTier::FullOneShot, FULL_ONE_SHOT_CREDIT_BPS)
        } else if clean {
            (CreditTier::IterativePartial, ITERATIVE_PARTIAL_CREDIT_BPS)
        } else {
            (CreditTier::AssistedPartial, ASSISTED_PARTIAL_CREDIT_BPS)
        };
        self.metrics.independent_first_attempt = clean;
        self.metrics.assisted_completion = !clean;
        self.metrics.one_shot_sentence_fluency = one_shot;
        self.metrics.one_shot_complete = one_shot;
        self.metrics.iterative_partial_credit = !one_shot;
        self.metrics.partial_fill_turns = self.partial_fill_turns;
        self.metrics.credit_tier = credit_tier;
        self.metrics.credit_bps = credit_bps;
        self.metrics.effective_score = self
            .metrics
            .total_score
            .saturating_mul(u32::from(credit_bps))
            / 10_000;
        feedback.push(FeedbackCode::SentenceCompleted {
            meaning_ok: true,
            used_alternate_register: self.used_alternate_register,
        });

        self.make_result(
            TurnOutcome::Filled {
                filled_slots: filled_ids,
                is_alternate_meaning: is_alt,
                repaired_after_error: any_repaired,
                completed_sentence: true,
            },
            feedback,
            turn_evidence,
            score_delta,
        )
    }

    fn is_realization_primary_target(&self, real: &Realization) -> bool {
        if real.is_contrast_near_miss || real.is_alternate_only {
            return false;
        }
        match &self.lattice.register_policy {
            RegisterPolicy::Any => true,
            RegisterPolicy::PreferredAllowAlternate { preferred, .. } => {
                real.register.is_none() || real.register == Some(*preferred)
            }
            RegisterPolicy::Required { required, .. } => {
                real.register.is_none() || real.register == Some(*required)
            }
        }
    }

    fn primary_target_lps_for_slot(&self, slot: &SlotSpec) -> Vec<LpId> {
        let mut lps = BTreeSet::new();
        for real in &slot.realizations {
            if self.is_realization_primary_target(real) {
                for lp in &real.probed_lps {
                    lps.insert(lp.clone());
                }
            }
        }
        for binding in &self.lattice.lp_bindings {
            if binding.required_slots.contains(&slot.id) {
                lps.insert(binding.lp_id.clone());
            }
        }
        lps.into_iter().collect()
    }

    fn try_filled_slot_match(&mut self, normalized: &str) -> Option<TurnResult> {
        if self.filled_slots.is_empty() && self.partial_hosts.is_empty() {
            return None;
        }
        let compact = canonicalize_orthography_chars(normalized);
        if compact.is_empty() {
            return None;
        }
        let mut first_policy_err: Option<PolicyOrBranchRejection> = None;
        let mut first_contrast: Option<(SlotId, Realization)> = None;

        for slot in &self.lattice.slots {
            if let Some(partial) = self.partial_hosts.get(&slot.id) {
                if self.partial_matches_compact(partial, &compact) {
                    let slot_id = slot.id.clone();
                    return Some(self.make_result(
                        TurnOutcome::AlreadyFilledNoOp {
                            slot_id: slot_id.clone(),
                        },
                        vec![FeedbackCode::AlreadyFilledNoOp { slot_id }],
                        BTreeMap::new(),
                        0,
                    ));
                }
            }
            let Some(existing) = self.filled_slots.get(&slot.id) else {
                continue;
            };
            for real in &slot.realizations {
                if !self.realization_matches_surface(&slot.id, real, normalized) {
                    continue;
                }
                if real.is_contrast_near_miss {
                    if first_contrast.is_none() {
                        first_contrast = Some((slot.id.clone(), real.clone()));
                    }
                    continue;
                }
                match self.check_filled_slot_consistency(&slot.id, existing, real) {
                    Ok(()) => {
                        let slot_id = slot.id.clone();
                        return Some(self.make_result(
                            TurnOutcome::AlreadyFilledNoOp {
                                slot_id: slot_id.clone(),
                            },
                            vec![FeedbackCode::AlreadyFilledNoOp { slot_id }],
                            BTreeMap::new(),
                            0,
                        ));
                    }
                    Err(rej) => {
                        if first_policy_err.is_none() {
                            first_policy_err = Some(rej);
                        }
                    }
                }
            }
        }

        // Also catch re-submission of a multi-slot sequence consisting purely of
        // already-filled or already-host-placed slots.
        let settled_specs: Vec<SlotSpec> = self
            .lattice
            .slots
            .iter()
            .filter(|s| {
                self.filled_slots.contains_key(&s.id) || self.partial_hosts.contains_key(&s.id)
            })
            .cloned()
            .collect();
        if settled_specs.len() >= 2 {
            let mut used = BTreeSet::new();
            let mut current = Vec::new();
            let mut matches: Vec<Vec<MultiStep>> = Vec::new();
            self.segment_multi_slot_settled_only(
                &compact,
                &settled_specs,
                false,
                &mut used,
                &mut current,
                &mut matches,
            );
            for seq in matches {
                let full_seq = full_steps(&seq);
                match self.check_sequence_policy_and_branches(&full_seq) {
                    Ok(()) => {
                        let slot_id = step_slot_ids(&seq)[0].clone();
                        return Some(self.make_result(
                            TurnOutcome::AlreadyFilledNoOp {
                                slot_id: slot_id.clone(),
                            },
                            vec![FeedbackCode::AlreadyFilledNoOp { slot_id }],
                            BTreeMap::new(),
                            0,
                        ));
                    }
                    Err(rej) => {
                        if first_policy_err.is_none() {
                            first_policy_err = Some(rej);
                        }
                    }
                }
            }

            if first_policy_err.is_none()
                && settled_specs
                    .iter()
                    .any(|s| s.realizations.iter().any(|r| r.is_contrast_near_miss))
            {
                let mut contrast_matches: Vec<Vec<MultiStep>> = Vec::new();
                used.clear();
                current.clear();
                self.segment_multi_slot_settled_only(
                    &compact,
                    &settled_specs,
                    true,
                    &mut used,
                    &mut current,
                    &mut contrast_matches,
                );
                for seq in contrast_matches {
                    let full_seq = full_steps(&seq);
                    if !full_seq.iter().any(|(_, r)| r.is_contrast_near_miss) {
                        continue;
                    }
                    let non_contrast: Vec<(SlotId, Realization)> = full_seq
                        .iter()
                        .filter(|(_, r)| !r.is_contrast_near_miss)
                        .cloned()
                        .collect();
                    match self.check_sequence_policy_and_branches(&non_contrast) {
                        Ok(()) => {
                            let misses: Vec<(SlotId, Realization)> = full_seq
                                .into_iter()
                                .filter(|(_, r)| r.is_contrast_near_miss)
                                .collect();
                            return Some(self.apply_contrast_near_miss_rejection(misses));
                        }
                        Err(rej) => {
                            if first_policy_err.is_none() {
                                first_policy_err = Some(rej);
                            }
                        }
                    }
                }
            }
        }

        if let Some(rej) = first_policy_err {
            return Some(self.apply_branch_or_register_rejection(rej));
        }
        if let Some(miss) = first_contrast {
            return Some(self.apply_contrast_near_miss_rejection(vec![miss]));
        }
        None
    }

    fn seq_has_new_work(&self, seq: &[MultiStep]) -> bool {
        seq.iter().any(|step| match step {
            MultiStep::Full(sid, _) => !self.filled_slots.contains_key(sid),
            MultiStep::PartialHost(sid, _) => {
                !self.filled_slots.contains_key(sid) && !self.partial_hosts.contains_key(sid)
            }
        })
    }

    fn seq_new_partial_count(&self, seq: &[MultiStep]) -> usize {
        seq.iter()
            .filter(|step| {
                matches!(
                    step,
                    MultiStep::PartialHost(sid, _)
                        if !self.filled_slots.contains_key(sid)
                            && !self.partial_hosts.contains_key(sid)
                )
            })
            .count()
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_multi_slot(
        &self,
        remaining: &str,
        slots: &[SlotSpec],
        include_contrast: bool,
        allow_new_partials: bool,
        used: &mut BTreeSet<SlotId>,
        current: &mut Vec<MultiStep>,
        out: &mut Vec<Vec<MultiStep>>,
    ) {
        if remaining.is_empty() {
            if current.len() >= 2 {
                out.push(current.clone());
            }
            return;
        }
        for slot in slots {
            if used.contains(&slot.id) {
                continue;
            }
            let placed_partial = self.partial_hosts.get(&slot.id);
            for real in &slot.realizations {
                if real.is_contrast_near_miss && !include_contrast {
                    continue;
                }
                if let Some(partial) = placed_partial {
                    if !self.realization_compatible_with_partial(&slot.id, real, partial) {
                        continue;
                    }
                }
                let mut seen_lengths: Vec<usize> = Vec::new();
                let real_exp = self.real_expanded_surfaces(&slot.id, real);
                for len in match_surface_prefix_lengths(
                    remaining,
                    real_exp,
                    &real.accepted_surfaces,
                    Some(&real.canonical_display),
                ) {
                    if !seen_lengths.contains(&len) {
                        seen_lengths.push(len);
                        used.insert(slot.id.clone());
                        current.push(MultiStep::Full(slot.id.clone(), real.clone()));
                        self.segment_multi_slot(
                            &remaining[len..],
                            slots,
                            include_contrast,
                            allow_new_partials,
                            used,
                            current,
                            out,
                        );
                        current.pop();
                        used.remove(&slot.id);
                    }
                }
                if let Some(partial) = placed_partial {
                    let host_exp = self.host_expanded_surfaces(partial);
                    for candidate in real_exp {
                        for host_compact in host_exp {
                            if let Some(suffix) = candidate.strip_prefix(host_compact.as_str()) {
                                if !suffix.is_empty()
                                    && !seen_lengths.contains(&suffix.len())
                                    && remaining.starts_with(suffix)
                                {
                                    seen_lengths.push(suffix.len());
                                    used.insert(slot.id.clone());
                                    current.push(MultiStep::Full(slot.id.clone(), real.clone()));
                                    self.segment_multi_slot(
                                        &remaining[suffix.len()..],
                                        slots,
                                        include_contrast,
                                        allow_new_partials,
                                        used,
                                        current,
                                        out,
                                    );
                                    current.pop();
                                    used.remove(&slot.id);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(partial) = placed_partial {
                let mut seen_lengths: Vec<usize> = Vec::new();
                let host_exp = self.host_expanded_surfaces(partial);
                for len in match_surface_prefix_lengths(
                    remaining,
                    host_exp,
                    &partial.host_surfaces,
                    Some(&partial.host_display),
                ) {
                    if !seen_lengths.contains(&len) {
                        seen_lengths.push(len);
                        used.insert(slot.id.clone());
                        current.push(MultiStep::PartialHost(slot.id.clone(), partial.clone()));
                        self.segment_multi_slot(
                            &remaining[len..],
                            slots,
                            include_contrast,
                            allow_new_partials,
                            used,
                            current,
                            out,
                        );
                        current.pop();
                        used.remove(&slot.id);
                    }
                }
            } else if allow_new_partials
                && !include_contrast
                && !self.filled_slots.contains_key(&slot.id)
            {
                if let Some(partials) = self.host_partials.get(&slot.id) {
                    let mut seen_lengths: Vec<usize> = Vec::new();
                    for partial in partials {
                        let host_exp = self.host_expanded_surfaces(partial);
                        for len in match_surface_prefix_lengths(
                            remaining,
                            host_exp,
                            &partial.host_surfaces,
                            Some(&partial.host_display),
                        ) {
                            if !seen_lengths.contains(&len) {
                                seen_lengths.push(len);
                                used.insert(slot.id.clone());
                                current
                                    .push(MultiStep::PartialHost(slot.id.clone(), partial.clone()));
                                self.segment_multi_slot(
                                    &remaining[len..],
                                    slots,
                                    include_contrast,
                                    allow_new_partials,
                                    used,
                                    current,
                                    out,
                                );
                                current.pop();
                                used.remove(&slot.id);
                            }
                        }
                    }
                }
            }
        }
    }

    fn segment_multi_slot_settled_only(
        &self,
        remaining: &str,
        slots: &[SlotSpec],
        include_contrast: bool,
        used: &mut BTreeSet<SlotId>,
        current: &mut Vec<MultiStep>,
        out: &mut Vec<Vec<MultiStep>>,
    ) {
        if remaining.is_empty() {
            if current.len() >= 2 {
                out.push(current.clone());
            }
            return;
        }
        for slot in slots {
            if used.contains(&slot.id) {
                continue;
            }
            if let Some(partial) = self.partial_hosts.get(&slot.id) {
                let mut seen_lengths: Vec<usize> = Vec::new();
                let host_exp = self.host_expanded_surfaces(partial);
                for len in match_surface_prefix_lengths(
                    remaining,
                    host_exp,
                    &partial.host_surfaces,
                    Some(&partial.host_display),
                ) {
                    if !seen_lengths.contains(&len) {
                        seen_lengths.push(len);
                        used.insert(slot.id.clone());
                        current.push(MultiStep::PartialHost(slot.id.clone(), partial.clone()));
                        self.segment_multi_slot_settled_only(
                            &remaining[len..],
                            slots,
                            include_contrast,
                            used,
                            current,
                            out,
                        );
                        current.pop();
                        used.remove(&slot.id);
                    }
                }
                continue;
            }
            for real in &slot.realizations {
                if real.is_contrast_near_miss && !include_contrast {
                    continue;
                }
                let mut seen_lengths: Vec<usize> = Vec::new();
                let real_exp = self.real_expanded_surfaces(&slot.id, real);
                for len in match_surface_prefix_lengths(
                    remaining,
                    real_exp,
                    &real.accepted_surfaces,
                    Some(&real.canonical_display),
                ) {
                    if !seen_lengths.contains(&len) {
                        seen_lengths.push(len);
                        used.insert(slot.id.clone());
                        current.push(MultiStep::Full(slot.id.clone(), real.clone()));
                        self.segment_multi_slot_settled_only(
                            &remaining[len..],
                            slots,
                            include_contrast,
                            used,
                            current,
                            out,
                        );
                        current.pop();
                        used.remove(&slot.id);
                    }
                }
            }
        }
    }

    /// Prompt-independent lone-fragment classification by token class (UX #17):
    /// any bare particle or detached auxiliary gets the exact same `RejectedLoneFragment`
    /// reply regardless of which particles appear in this prompt, preventing oracle leaks.
    fn is_lone_fragment_token_class(&self, normalized: &str) -> bool {
        let compact = compact_for_match(normalized);
        !compact.is_empty() && is_bare_particle(&compact)
    }

    fn real_expanded_surfaces<'a>(&'a self, slot_id: &SlotId, real: &'a Realization) -> &'a [String] {
        self.expanded_real_surfaces
            .get(&(slot_id.clone(), real.id.clone()))
            .map(Vec::as_slice)
            .unwrap_or(&real.accepted_surfaces)
    }

    fn host_expanded_surfaces<'a>(&'a self, partial: &'a HostStemPartial) -> &'a [String] {
        self.expanded_host_surfaces
            .get(&partial.host_surfaces)
            .map(Vec::as_slice)
            .unwrap_or(&partial.host_surfaces)
    }

    fn alt_expanded_surfaces<'a>(&'a self, alt: &'a SentenceAlternative) -> &'a [String] {
        self.expanded_alt_surfaces
            .get(&alt.id)
            .map(Vec::as_slice)
            .unwrap_or(&alt.accepted_surfaces)
    }

    fn realization_matches_surface(
        &self,
        slot_id: &SlotId,
        real: &Realization,
        normalized_input: &str,
    ) -> bool {
        let compact_input = canonicalize_orthography_chars(normalized_input);
        matches_surface_exact(
            &compact_input,
            self.real_expanded_surfaces(slot_id, real),
            &real.accepted_surfaces,
            Some(&real.canonical_display),
        )
    }

    fn alt_matches_compact(&self, alt: &SentenceAlternative, compact_input: &str) -> bool {
        matches_surface_exact(
            compact_input,
            self.alt_expanded_surfaces(alt),
            &alt.accepted_surfaces,
            Some(&alt.canonical_display),
        )
    }

    fn partial_matches_compact(&self, partial: &HostStemPartial, compact_input: &str) -> bool {
        matches_surface_exact(
            compact_input,
            self.host_expanded_surfaces(partial),
            &partial.host_surfaces,
            Some(&partial.host_display),
        )
    }

    fn realization_compatible_with_partial(
        &self,
        slot_id: &SlotId,
        real: &Realization,
        partial: &HostStemPartial,
    ) -> bool {
        let real_exp = self.real_expanded_surfaces(slot_id, real);
        let host_exp = self.host_expanded_surfaces(partial);
        real_exp.iter().any(|compact_surf| {
            host_exp
                .iter()
                .any(|compact_host| !compact_host.is_empty() && compact_surf.starts_with(compact_host))
        })
    }

    fn realization_matches_partial_suffix(
        &self,
        slot_id: &SlotId,
        real: &Realization,
        partial: &HostStemPartial,
        normalized_input: &str,
    ) -> bool {
        let compact_input = canonicalize_orthography_chars(normalized_input);
        if compact_input.is_empty() {
            return false;
        }
        let real_exp = self.real_expanded_surfaces(slot_id, real);
        let host_exp = self.host_expanded_surfaces(partial);
        real_exp.iter().any(|compact_surf| {
            host_exp.iter().any(|compact_host| {
                compact_surf
                    .strip_prefix(compact_host.as_str())
                    .is_some_and(|suffix| !suffix.is_empty() && suffix == compact_input)
            })
        })
    }

    fn make_result(
        &self,
        outcome: TurnOutcome,
        feedback: Vec<FeedbackCode>,
        turn_evidence: BTreeMap<LpId, EvidenceKind>,
        score_delta: u32,
    ) -> TurnResult {
        TurnResult {
            outcome,
            feedback,
            partial_display: self.render_partial_display(),
            learner_view: self.learner_view(),
            turn_evidence,
            cumulative_evidence: self.evidence.clone(),
            score_delta,
            status: self.status,
            locked_branches: self.locked_branches.clone(),
            metrics: self.metrics,
        }
    }
}

enum PolicyOrBranchRejection {
    RegisterMismatch {
        slot_id: SlotId,
        required: Register,
        actual: Register,
        failed_lps: Vec<LpId>,
    },
    BranchConflict {
        slot_id: SlotId,
        branch_key: String,
        locked_value: String,
        attempted_value: String,
    },
}

/// Monotone evidence merge rule within a single prompt attempt.
/// `UnaidedError` is sticky and NEVER erased by a later retry or hint.
fn merge_evidence(existing: EvidenceKind, incoming: EvidenceKind) -> EvidenceKind {
    use EvidenceKind::*;
    match (existing, incoming) {
        // UnaidedError is absorbing — retry never erases it.
        (UnaidedError, _) | (_, UnaidedError) => UnaidedError,
        // AssistedOrHint cannot be promoted to UnaidedCorrect.
        (AssistedOrHint, UnaidedCorrect) | (UnaidedCorrect, AssistedOrHint) => AssistedOrHint,
        // Stronger observed evidence supersedes ExposedOnly / Unobserved.
        (ExposedOnly | Unobserved, other) => other,
        (other, ExposedOnly | Unobserved) => other,
        (a, _) => a,
    }
}

/// Normalize a user or lattice surface string:
/// NFC normalization, trim ASCII & fullwidth spaces, strip trailing sentence punctuation.
pub fn normalize_surface(raw: &str) -> String {
    let nfc: String = raw.nfc().collect();
    let trimmed = nfc.trim_matches(|c: char| c.is_whitespace() || c == '\u{3000}');
    trimmed
        .trim_end_matches(['。', '！', '？', '.', '!', '?'])
        .trim_matches(|c: char| c.is_whitespace() || c == '\u{3000}')
        .to_string()
}

/// Soft punctuation ignored during surface matching (NFC + whitespace-folded):
/// sentence-ending marks, commas, and Japanese corner quotes.
/// Deliberately excludes phonemic `ー` (U+30FC), middle dot `・`, and wave dash `〜`.
const MATCH_IGNORED_PUNCT: &[char] = &[
    '。', '！', '？', '.', '!', '?', '、', ',', '「', '」', '『', '』',
];

fn compact_for_match(s: &str) -> String {
    s.nfc()
        .filter(|&c| !c.is_whitespace() && c != '\u{3000}' && !MATCH_IGNORED_PUNCT.contains(&c))
        .collect()
}

fn strip_filled_prefix<'a>(surface: &'a str, prefix_slots: &[Vec<String>]) -> Option<&'a str> {
    if prefix_slots.is_empty() {
        return Some(surface);
    }
    for surf in &prefix_slots[0] {
        if let Some(rest) = surface.strip_prefix(surf.as_str()) {
            if let Some(tail) = strip_filled_prefix(rest, &prefix_slots[1..]) {
                return Some(tail);
            }
        }
    }
    None
}

fn alt_fragments(alt: &SentenceAlternative) -> Vec<String> {
    if alt.slot_readings.is_empty() {
        vec![alt.canonical_display.clone()]
    } else {
        alt.slot_readings.clone()
    }
}

#[derive(Clone)]
enum MultiStep {
    Full(SlotId, Realization),
    PartialHost(SlotId, HostStemPartial),
}

fn step_slot_ids(seq: &[MultiStep]) -> Vec<SlotId> {
    seq.iter()
        .map(|s| match s {
            MultiStep::Full(sid, _) | MultiStep::PartialHost(sid, _) => sid.clone(),
        })
        .collect()
}

fn full_steps(seq: &[MultiStep]) -> Vec<(SlotId, Realization)> {
    seq.iter()
        .filter_map(|s| match s {
            MultiStep::Full(sid, real) => Some((sid.clone(), real.clone())),
            MultiStep::PartialHost(..) => None,
        })
        .collect()
}

fn first_branch_diff(
    locked: &BTreeMap<String, String>,
    attempted: &BTreeMap<String, String>,
) -> (String, String, String) {
    let keys: BTreeSet<&String> = locked.keys().chain(attempted.keys()).collect();
    for key in keys {
        let l = locked.get(key).map(String::as_str);
        let a = attempted.get(key).map(String::as_str);
        if l != a {
            return (
                key.clone(),
                l.unwrap_or("none").to_string(),
                a.unwrap_or("none").to_string(),
            );
        }
    }
    unreachable!("first_branch_diff called on equal maps")
}
