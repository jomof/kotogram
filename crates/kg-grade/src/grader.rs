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

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::types::{
    is_bare_particle, EvidenceKind, LatticeValidationError, LpId, Realization, RealizationId,
    RealizationLattice, Register, RegisterPolicy, SlotId, SlotSpec,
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

/// Leak-free learner projection (UX #17/#20): exposes ONLY placed fragments in
/// canonical surface order plus `more_needed: bool`, never unfilled `slot_id`s,
/// unfilled slot counts, or construction-naming `lattice_id`s.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LearnerView {
    pub placed_fragments: Vec<String>,
    pub more_needed: bool,
    pub completed_sentence: Option<String>,
    pub status: SessionStatus,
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

/// Separate fluency metrics tracked independently of SRS LP mastery (Kotogram plan §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FluencyMetrics {
    pub independent_first_attempt: bool,
    pub assisted_completion: bool,
    pub one_shot_sentence_fluency: bool,
    pub total_score: u32,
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
    status: SessionStatus,
    turn_count: u32,
    filled_slots: BTreeMap<SlotId, FilledSlot>,
    locked_branches: BTreeMap<String, String>,
    hinted_slots: BTreeSet<SlotId>,
    errored_slots: BTreeSet<SlotId>,
    credit_awarded_slots: BTreeSet<SlotId>,
    evidence: BTreeMap<LpId, EvidenceKind>,
    /// Tracks errors added ONLY by the immediately preceding unrecognized turn so
    /// an immediate `challenge_unseen_alt` can neutralize them without laundering
    /// any earlier confirmed `UnaidedError`.
    last_turn_unrecognized_errors: Vec<LpId>,
    /// Set when an unrecognized wrong attempt occurred while >1 required slot was open;
    /// binds `UnaidedError` to the next filled slot so `wrong, wrong, right` can never
    /// launder into `UnaidedCorrect`. Cleared cleanly on immediate Challenge.
    pending_unattributed_error: bool,
    last_rejected_input: Option<String>,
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
        lattice.validate()?;
        Ok(Self {
            lattice,
            status: SessionStatus::InProgress,
            turn_count: 0,
            filled_slots: BTreeMap::new(),
            locked_branches: BTreeMap::new(),
            hinted_slots: BTreeSet::new(),
            errored_slots: BTreeSet::new(),
            credit_awarded_slots: BTreeSet::new(),
            evidence: BTreeMap::new(),
            last_turn_unrecognized_errors: Vec::new(),
            pending_unattributed_error: false,
            last_rejected_input: None,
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

    pub fn adjudication_ticket(&self) -> Option<&AdjudicationTicket> {
        self.adjudication_ticket.as_ref()
    }

    pub fn audit_log(&self) -> &[AuditEntry] {
        &self.audit_log
    }

    pub fn filled_slots(&self) -> &BTreeMap<SlotId, FilledSlot> {
        &self.filled_slots
    }

    /// Leak-free learner view exposing only placed fragments in canonical order
    /// plus `more_needed: bool` (never unfilled slot IDs, slot counts, or `lattice_id`).
    pub fn learner_view(&self) -> LearnerView {
        let mut ordered: Vec<&SlotSpec> = self.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let mut placed_fragments = Vec::new();
        let mut more_needed = false;
        for slot in ordered {
            if let Some(filled) = self.filled_slots.get(&slot.id) {
                placed_fragments.push(filled.canonical_display.clone());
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
            completed_sentence,
            status: self.status,
        }
    }

    /// Render current partial or completed sentence using canonical `display_order`.
    pub fn render_partial_display(&self) -> String {
        let mut ordered: Vec<&SlotSpec> = self.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));

        let mut parts = Vec::new();
        for slot in ordered {
            if let Some(filled) = self.filled_slots.get(&slot.id) {
                parts.push(filled.canonical_display.as_str());
            } else if !slot.optional {
                parts.push(slot.placeholder.as_str());
            }
        }
        let mut rendered = parts.join(" ");
        if self.status == SessionStatus::Completed && !self.lattice.terminal_punctuation.is_empty()
        {
            rendered.push_str(&self.lattice.terminal_punctuation);
        }
        rendered
    }

    /// Mark a slot as assisted/hinted. Subsequent completion of this slot records
    /// `AssistedOrHint` (unless an LP already recorded `UnaidedError`, which is preserved).
    pub fn apply_hint(&mut self, slot_id: &SlotId) -> Option<FeedbackCode> {
        if self.status != SessionStatus::InProgress {
            return Some(FeedbackCode::SessionAlreadyFinalized {
                status: self.status,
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

        // Neutralize ONLY errors introduced exclusively by the immediately preceding
        // unrecognized turn (if the user is challenging that exact rejected input).
        let challenging_last_rejected =
            candidate_surface.is_none() || self.last_rejected_input.as_deref() == Some(&surface);
        if challenging_last_rejected {
            for lp in self.last_turn_unrecognized_errors.drain(..) {
                self.evidence.insert(lp, EvidenceKind::AbstainUnseenAlt);
            }
            self.pending_unattributed_error = false;
        } else {
            self.last_turn_unrecognized_errors.clear();
        }

        // All target LPs not already finalized as UnaidedCorrect or an earlier confirmed error
        // become neutral AbstainUnseenAlt.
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

    /// Abandon the current prompt: records `UnaidedError` on all unfilled required target LPs
    /// while preserving any `UnaidedCorrect` already produced before giving up.
    pub fn give_up(&mut self) -> BTreeMap<LpId, EvidenceKind> {
        if self.status != SessionStatus::InProgress {
            return self.evidence.clone();
        }
        self.last_turn_unrecognized_errors.clear();
        self.had_any_error = true;

        // Collect LPs from open required slots & bindings whose required slots aren't all filled.
        let mut to_fail = Vec::new();
        for slot in &self.lattice.slots {
            if slot.optional || self.filled_slots.contains_key(&slot.id) {
                continue;
            }
            for real in &slot.realizations {
                if real.is_contrast_near_miss || real.is_alternate_only {
                    continue;
                }
                if !self.is_realization_primary_target(real) {
                    continue;
                }
                for lp in &real.probed_lps {
                    to_fail.push(lp.clone());
                }
            }
        }
        for lp in to_fail {
            self.record_evidence_monotone(lp, EvidenceKind::UnaidedError);
        }
        if let RegisterPolicy::Required {
            required_target_lps,
            ..
        } = &self.lattice.register_policy
        {
            for lp in required_target_lps.clone() {
                if !matches!(
                    self.evidence.get(&lp),
                    Some(EvidenceKind::UnaidedCorrect | EvidenceKind::AssistedOrHint)
                ) {
                    self.record_evidence_monotone(lp, EvidenceKind::UnaidedError);
                }
            }
        }
        for binding in self.lattice.lp_bindings.clone() {
            let all_filled = binding
                .required_slots
                .iter()
                .all(|sid| self.filled_slots.contains_key(sid));
            if !all_filled {
                self.record_evidence_monotone(binding.lp_id, EvidenceKind::UnaidedError);
            }
        }

        self.status = SessionStatus::GivenUp;
        self.evidence.clone()
    }

    /// Submit one user turn (already converted to kana/kanji via `kg-input` or OS IME).
    pub fn submit(&mut self, raw_input: &str) -> TurnResult {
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
        // A new submission supersedes the prior turn's pending unrecognized-error buffer.
        self.last_turn_unrecognized_errors.clear();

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

        // 3. Repeat-Enter guard: if input matches an already-filled slot (or filled sequence),
        //    return no-op with 0 credit and empty turn_evidence.
        if let Some(slot_id) = self.find_matching_filled_slot(&normalized) {
            let outcome = TurnOutcome::AlreadyFilledNoOp {
                slot_id: slot_id.clone(),
            };
            self.audit_log.push(AuditEntry {
                turn: self.turn_count,
                normalized_input: normalized,
                outcome: outcome.clone(),
            });
            return self.make_result(
                outcome,
                vec![FeedbackCode::AlreadyFilledNoOp { slot_id }],
                BTreeMap::new(),
                0,
            );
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

        // 5. Unrecognized input.
        self.had_any_error = true;
        self.last_rejected_input = Some(normalized.clone());
        let mut turn_evidence = BTreeMap::new();

        let open_required: Vec<&SlotSpec> = self
            .lattice
            .slots
            .iter()
            .filter(|s| !s.optional && !self.filled_slots.contains_key(&s.id))
            .collect();
        if open_required.len() == 1 {
            let only_slot = open_required[0];
            let slot_id = only_slot.id.clone();
            let target_lps = self.primary_target_lps_for_slot(only_slot);
            self.errored_slots.insert(slot_id);
            for lp in target_lps {
                let existed_as_error =
                    self.evidence.get(&lp) == Some(&EvidenceKind::UnaidedError);
                if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError) {
                    turn_evidence.insert(lp.clone(), EvidenceKind::UnaidedError);
                    if !existed_as_error {
                        self.last_turn_unrecognized_errors.push(lp);
                    }
                }
            }
        } else {
            // Multiple slots remain open: arm pending_unattributed_error so `wrong, wrong, right`
            // cannot launder into `UnaidedCorrect` on the repaired slot.
            self.pending_unattributed_error = true;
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
            turn_evidence,
            0,
        )
    }

    fn try_single_open_slot(&mut self, normalized: &str) -> Option<TurnResult> {
        let mut matching_candidates: Vec<(SlotId, Realization)> = Vec::new();
        for slot in &self.lattice.slots {
            if self.filled_slots.contains_key(&slot.id) {
                continue;
            }
            for real in &slot.realizations {
                if realization_matches_surface(real, normalized) {
                    matching_candidates.push((slot.id.clone(), real.clone()));
                }
            }
        }
        if matching_candidates.is_empty() {
            return None;
        }

        // Prefer a valid fillable realization compatible with policy & locked branches first.
        for (slot_id, real) in &matching_candidates {
            if real.is_contrast_near_miss {
                continue;
            }
            if self.check_policy_and_branches(slot_id, real).is_ok() {
                return Some(self.commit_fills(vec![(slot_id.clone(), real.clone())]));
            }
        }

        // Otherwise report the first structured rejection (contrast, register mismatch, or branch lock).
        let (slot_id, real) = matching_candidates.into_iter().next()?;
        if real.is_contrast_near_miss {
            self.had_any_error = true;
            self.errored_slots.insert(slot_id.clone());
            let mut turn_evidence = BTreeMap::new();
            for lp in &real.contrast_failed_lps {
                if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError) {
                    turn_evidence.insert(lp.clone(), EvidenceKind::UnaidedError);
                }
            }
            return Some(self.make_result(
                TurnOutcome::RejectedContrastNearMiss {
                    slot_id: slot_id.clone(),
                    failed_lps: real.contrast_failed_lps.clone(),
                },
                vec![FeedbackCode::ContrastNearMiss {
                    slot_id,
                    contrast_code: real.contrast_code,
                }],
                turn_evidence,
                0,
            ));
        }

        match self.check_policy_and_branches(&slot_id, &real) {
            Err(rejection) => Some(self.apply_branch_or_register_rejection(rejection)),
            Ok(()) => unreachable!("compatible candidate already returned above"),
        }
    }

    fn try_multi_slot(&mut self, normalized: &str) -> Option<TurnResult> {
        let open_slots: Vec<SlotSpec> = self
            .lattice
            .slots
            .iter()
            .filter(|s| !self.filled_slots.contains_key(&s.id))
            .cloned()
            .collect();
        if open_slots.len() < 2 {
            return None;
        }

        // Collect all valid segmentations of `normalized` (with or without spaces) into >= 2 distinct open slots.
        let compact = strip_whitespace(normalized);
        let mut results: Vec<Vec<(SlotId, Realization)>> = Vec::new();
        let mut used = BTreeSet::new();
        let mut current = Vec::new();
        segment_multi_slot(&compact, &open_slots, &mut used, &mut current, &mut results);

        if results.is_empty() {
            return None;
        }

        // 1. Prefer a segmentation that satisfies DAG ordering, RegisterPolicy, and mutual branch consistency.
        let mut first_ordering_err: Option<(SlotId, SlotId)> = None;
        let mut first_policy_err: Option<PolicyOrBranchRejection> = None;

        for seq in results {
            if let Err((before, after)) = self.check_linear_ordering(&seq) {
                if first_ordering_err.is_none() {
                    first_ordering_err = Some((before, after));
                }
                continue;
            }
            match self.check_sequence_policy_and_branches(&seq) {
                Ok(()) => return Some(self.commit_fills(seq)),
                Err(rej) => {
                    if first_policy_err.is_none() {
                        first_policy_err = Some(rej);
                    }
                }
            }
        }

        if let Some(rej) = first_policy_err {
            return Some(self.apply_branch_or_register_rejection(rej));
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

    fn commit_fills(&mut self, fills: Vec<(SlotId, Realization)>) -> TurnResult {
        let mut filled_ids = Vec::with_capacity(fills.len());
        let mut turn_evidence = BTreeMap::new();
        let mut feedback = Vec::new();
        let mut score_delta = 0u32;
        let mut any_repaired = false;
        let mut any_alternate = false;
        let mut alternate_register = None;

        let consumed_unattributed_error = self.pending_unattributed_error;
        self.pending_unattributed_error = false;

        for (slot_id, real) in fills {
            if consumed_unattributed_error {
                self.errored_slots.insert(slot_id.clone());
            }
            let had_prior_error = self.errored_slots.contains(&slot_id);
            let had_hint = self.hinted_slots.contains(&slot_id);
            if had_prior_error {
                any_repaired = true;
            }

            let is_alt = self.is_realization_alternate(&real);
            if is_alt {
                any_alternate = true;
                self.used_alternate_register = true;
                alternate_register = real.register;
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
            self.filled_slots.insert(
                slot_id.clone(),
                FilledSlot {
                    slot_id: slot_id.clone(),
                    realization_id: real.id.clone(),
                    canonical_display: real.canonical_display.clone(),
                    chosen_register: real.register,
                    is_alternate_meaning: is_alt,
                    filled_on_turn: self.turn_count,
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
            let candidate_kind = if consumed_unattributed_error {
                EvidenceKind::UnaidedError
            } else if had_hint {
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
            if is_alt {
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
                        chosen_register: alternate_register,
                        uncredited_target_lps: uncredited,
                    });
                }
            }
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
            let any_slot_hinted = binding
                .required_slots
                .iter()
                .any(|sid| self.hinted_slots.contains(sid));
            let resolved = if any_slot_errored {
                EvidenceKind::UnaidedError
            } else if any_slot_hinted {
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
            .all(|s| self.filled_slots.contains_key(&s.id));

        if all_required_filled {
            self.status = SessionStatus::Completed;
            // Any remaining target LPs not observed on the chosen branch become Unobserved.
            for lp in self.lattice.all_target_lps() {
                if !self.evidence.contains_key(&lp) {
                    self.evidence.insert(lp.clone(), EvidenceKind::Unobserved);
                    turn_evidence.insert(lp, EvidenceKind::Unobserved);
                }
            }
            let clean = !self.had_any_error && !self.had_any_hint;
            self.metrics.independent_first_attempt = clean;
            self.metrics.assisted_completion = !clean;
            self.metrics.one_shot_sentence_fluency = clean && self.turn_count == 1;
            feedback.push(FeedbackCode::SentenceCompleted {
                meaning_ok: true,
                used_alternate_register: self.used_alternate_register,
            });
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

    fn check_policy_and_branches(
        &self,
        slot_id: &SlotId,
        real: &Realization,
    ) -> Result<(), PolicyOrBranchRejection> {
        // 1. Check prompt-level RegisterPolicy.
        if let Some(actual) = real.register {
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
        }

        // 2. Check already-locked branches (including locked "register").
        if let Some(actual) = real.register {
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

    fn check_sequence_policy_and_branches(
        &self,
        seq: &[(SlotId, Realization)],
    ) -> Result<(), PolicyOrBranchRejection> {
        let mut simulated_branches = self.locked_branches.clone();
        for (slot_id, real) in seq {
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

    fn check_linear_ordering(
        &self,
        seq: &[(SlotId, Realization)],
    ) -> Result<(), (SlotId, SlotId)> {
        let mut pos = BTreeMap::new();
        for (idx, (sid, _)) in seq.iter().enumerate() {
            pos.insert(sid, idx);
        }
        // Compute transitive reachability in the DAG so ordering constraints like
        // A -> B -> C still enforce A before C even when B was filled on an earlier turn.
        let mut adj: BTreeMap<&SlotId, Vec<&SlotId>> = BTreeMap::new();
        for edge in &self.lattice.ordering {
            adj.entry(&edge.before).or_default().push(&edge.after);
        }
        for (idx_b, (sid_b, _)) in seq.iter().enumerate() {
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

    fn apply_branch_or_register_rejection(
        &mut self,
        rej: PolicyOrBranchRejection,
    ) -> TurnResult {
        self.had_any_error = true;
        match rej {
            PolicyOrBranchRejection::RegisterMismatch {
                slot_id,
                required,
                actual,
                failed_lps,
            } => {
                self.errored_slots.insert(slot_id.clone());
                let mut turn_evidence = BTreeMap::new();
                for lp in &failed_lps {
                    if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError) {
                        turn_evidence.insert(lp.clone(), EvidenceKind::UnaidedError);
                    }
                }
                self.make_result(
                    TurnOutcome::RejectedRegisterMismatch {
                        slot_id: slot_id.clone(),
                        required,
                        actual,
                        failed_lps,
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
                self.errored_slots.insert(slot_id.clone());
                let mut turn_evidence = BTreeMap::new();
                if let Some(slot) = self.lattice.slots.iter().find(|s| s.id == slot_id) {
                    for lp in self.primary_target_lps_for_slot(slot) {
                        if self.record_evidence_monotone(lp.clone(), EvidenceKind::UnaidedError) {
                            turn_evidence.insert(lp, EvidenceKind::UnaidedError);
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

    fn is_realization_alternate(&self, real: &Realization) -> bool {
        if real.is_alternate_only {
            return true;
        }
        if let RegisterPolicy::PreferredAllowAlternate { preferred, .. } =
            &self.lattice.register_policy
        {
            if let Some(reg) = real.register {
                return reg != *preferred;
            }
        }
        false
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

    fn find_matching_filled_slot(&self, normalized: &str) -> Option<SlotId> {
        for slot in &self.lattice.slots {
            if !self.filled_slots.contains_key(&slot.id) {
                continue;
            }
            for real in &slot.realizations {
                if !real.is_contrast_near_miss && realization_matches_surface(real, normalized) {
                    return Some(slot.id.clone());
                }
            }
        }
        // Also catch re-submission of a multi-slot sequence consisting purely of already-filled slots.
        let filled_specs: Vec<SlotSpec> = self
            .lattice
            .slots
            .iter()
            .filter(|s| self.filled_slots.contains_key(&s.id))
            .cloned()
            .collect();
        if filled_specs.len() >= 2 {
            let compact = strip_whitespace(normalized);
            let mut used = BTreeSet::new();
            let mut current = Vec::new();
            let mut matches = Vec::new();
            segment_multi_slot(&compact, &filled_specs, &mut used, &mut current, &mut matches);
            if let Some(first_seq) = matches.first() {
                if let Some((first_slot_id, _)) = first_seq.first() {
                    return Some(first_slot_id.clone());
                }
            }
        }
        None
    }

    /// Prompt-independent lone-fragment classification by token class (UX #17):
    /// any bare particle or detached auxiliary gets the exact same `RejectedLoneFragment`
    /// reply regardless of which particles appear in this prompt, preventing oracle leaks.
    fn is_lone_fragment_token_class(&self, normalized: &str) -> bool {
        is_bare_particle(normalized)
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

fn strip_whitespace(s: &str) -> String {
    s.chars()
        .filter(|&c| !c.is_whitespace() && c != '\u{3000}')
        .collect()
}

fn realization_matches_surface(real: &Realization, normalized_input: &str) -> bool {
    let compact_input = strip_whitespace(normalized_input);
    real.accepted_surfaces.iter().any(|surf| {
        let norm_surf = normalize_surface(surf);
        norm_surf == normalized_input || strip_whitespace(&norm_surf) == compact_input
    })
}

fn segment_multi_slot(
    remaining: &str,
    open_slots: &[SlotSpec],
    used: &mut BTreeSet<SlotId>,
    current: &mut Vec<(SlotId, Realization)>,
    out: &mut Vec<Vec<(SlotId, Realization)>>,
) {
    if remaining.is_empty() {
        if current.len() >= 2 {
            out.push(current.clone());
        }
        return;
    }
    for slot in open_slots {
        if used.contains(&slot.id) {
            continue;
        }
        for real in &slot.realizations {
            if real.is_contrast_near_miss {
                continue;
            }
            for surf in &real.accepted_surfaces {
                let candidate = strip_whitespace(&normalize_surface(surf));
                if !candidate.is_empty() && remaining.starts_with(&candidate) {
                    used.insert(slot.id.clone());
                    current.push((slot.id.clone(), real.clone()));
                    segment_multi_slot(&remaining[candidate.len()..], open_slots, used, current, out);
                    current.pop();
                    used.remove(&slot.id);
                    // Avoid duplicate branches when two surfaces of the same realization share prefix.
                    break;
                }
            }
        }
    }
}
