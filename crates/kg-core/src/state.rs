use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{
    AttemptId, CorpusTicket, EditionRef, Event, EvidenceChannel, EvidenceKind, EvidenceRecord,
    FeedbackCategory, FeedbackTone, FixtureKind, LpId, NoOpReason, PlacedFragment, ProfileSummary,
    PromptId, PromptView, RegisterFormality, RejectReason, RequestId, SessionMode, SessionRev,
    StudyActivityMode, View, ViewFeedback, VocabEvidenceKind, VocabEvidenceRecord, VocabItemId,
    VocabQuizKind, FEEDBACK_VOCAB_ABSTAIN_CHALLENGED, FEEDBACK_VOCAB_ASSISTED_COMPLETE,
    FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS, FEEDBACK_VOCAB_MODE_ACTIVE,
    FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS, FEEDBACK_VOCAB_RECALL_CORRECT, FEEDBACK_VOCAB_RECALL_ERROR,
};
use serde::{Deserialize, Serialize};

use crate::{PromptCatalog, VocabCatalog};

/// Active (or just-finished) attempt tracked inside `SessionState`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveAttemptState {
    pub attempt_id: AttemptId,
    pub prompt_id: PromptId,
    pub fixture_kind: FixtureKind,
    pub filled_slots: BTreeMap<String, Option<RegisterFormality>>,
    pub locked_register: Option<RegisterFormality>,
    pub hints_used: u8,
    pub hint_cues: Vec<String>,
    pub erred_lps: BTreeSet<LpId>,
    pub had_error: bool,
    pub had_unattributed_error: bool,
    pub completed: bool,
    pub abstained: bool,
    pub given_up: bool,
    pub evidence: Vec<EvidenceRecord>,
    /// Ordered grading-relevant events for the active attempt only (cleared on
    /// `SessionAdvanced`), enabling deterministic `kg_grade::GradeSession` replay.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) attempt_events: Vec<Event>,
}

/// Active (or just-finished) standalone vocabulary attempt tracked inside `SessionState`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveVocabAttemptState {
    pub attempt_id: AttemptId,
    pub vocab_item_id: VocabItemId,
    pub quiz_kind: VocabQuizKind,
    pub fixture_kind: FixtureKind,
    pub started_at_ms: i64,
    pub hints_used: u8,
    pub hint_cues: Vec<String>,
    pub had_error: bool,
    pub primary_evidence_recorded: bool,
    pub completed: bool,
    pub abstained: bool,
    pub given_up: bool,
}

/// Pure, event-sourced learner session state (zero wall-clock fields, deterministic ordering).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionState {
    pub session_rev: SessionRev,
    pub edition: EditionRef,
    #[serde(default)]
    pub activity_mode: StudyActivityMode,
    pub active: Option<ActiveAttemptState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_vocab: Option<ActiveVocabAttemptState>,
    pub no_approved_content: bool,
    pub prompts_served: u64,
    #[serde(default)]
    pub vocab_items_served: u64,
    pub completed_attempts: u64,
    pub first_attempt_clean_count: u64,
    #[serde(default)]
    pub one_shot_complete_count: u64,
    pub assisted_completion_count: u64,
    pub unaided_error_count: u64,
    pub abstain_count: u64,
    #[serde(default)]
    pub vocab_standalone_completed_count: u64,
    #[serde(default)]
    pub vocab_standalone_unaided_count: u64,
    pub score: u32,
    pub last_feedback: Option<ViewFeedback>,
    pub seen_request_ids: BTreeSet<RequestId>,
    pub pending_tickets: BTreeMap<String, CorpusTicket>,
    pub evidence_log: Vec<EvidenceRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_evidence_log: Vec<VocabEvidenceRecord>,
}

impl Default for SessionState {
    fn default() -> Self {
        Self::new(EditionRef::unratified())
    }
}

impl SessionState {
    pub fn new(edition: EditionRef) -> Self {
        Self {
            session_rev: SessionRev(0),
            edition,
            activity_mode: StudyActivityMode::SentenceProduction,
            active: None,
            active_vocab: None,
            no_approved_content: false,
            prompts_served: 0,
            vocab_items_served: 0,
            completed_attempts: 0,
            first_attempt_clean_count: 0,
            one_shot_complete_count: 0,
            assisted_completion_count: 0,
            unaided_error_count: 0,
            abstain_count: 0,
            vocab_standalone_completed_count: 0,
            vocab_standalone_unaided_count: 0,
            score: 0,
            last_feedback: None,
            seen_request_ids: BTreeSet::new(),
            pending_tickets: BTreeMap::new(),
            evidence_log: Vec::new(),
            vocab_evidence_log: Vec::new(),
        }
    }
}

fn record_evidence(state: &mut SessionState, records: &[EvidenceRecord]) {
    for rec in records {
        match rec.kind {
            EvidenceKind::UnaidedError => state.unaided_error_count += 1,
            EvidenceKind::AbstainUnseenAlt => state.abstain_count += 1,
            _ => {}
        }
        state.evidence_log.push(rec.clone());
    }
}

/// Apply one append-only domain event to produce the next `SessionState`.
pub fn apply_event(state: &SessionState, event: &Event) -> SessionState {
    let mut next = state.clone();
    match event {
        Event::SessionAdvanced {
            session_rev,
            request_id,
            edition,
            attempt_id,
            prompt_id,
            fixture_kind,
            ..
        } => {
            next.session_rev = *session_rev;
            next.edition = edition.clone();
            next.seen_request_ids.insert(request_id.clone());
            next.no_approved_content = false;
            next.prompts_served += 1;
            next.active_vocab = None;
            next.active = Some(ActiveAttemptState {
                attempt_id: attempt_id.clone(),
                prompt_id: prompt_id.clone(),
                fixture_kind: *fixture_kind,
                filled_slots: BTreeMap::new(),
                locked_register: None,
                hints_used: 0,
                hint_cues: Vec::new(),
                erred_lps: BTreeSet::new(),
                had_error: false,
                had_unattributed_error: false,
                completed: false,
                abstained: false,
                given_up: false,
                evidence: Vec::new(),
                attempt_events: Vec::new(),
            });
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Info,
                code: "PROMPT_STARTED".to_string(),
            });
        }
        Event::SessionResumed {
            session_rev,
            request_id,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Info,
                code: "SESSION_RESUMED".to_string(),
            });
        }
        Event::SlotFilled {
            session_rev,
            request_id,
            slot_id,
            branch_locked,
            evidence,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            record_evidence(&mut next, evidence);
            if let Some(active) = &mut next.active {
                active.filled_slots.insert(slot_id.clone(), *branch_locked);
                if let Some(reg) = branch_locked {
                    if active.locked_register.is_none() {
                        active.locked_register = Some(*reg);
                    }
                }
                for rec in evidence {
                    if rec.kind == EvidenceKind::UnaidedError {
                        active.had_error = true;
                        active.erred_lps.insert(rec.lp_id.clone());
                    }
                }
                active.evidence.extend(evidence.iter().cloned());
                active.attempt_events.push(event.clone());
            }
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Success,
                code: "SLOT_FILLED".to_string(),
            });
        }
        Event::AttemptRejected {
            session_rev,
            request_id,
            reason,
            evidence,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            record_evidence(&mut next, evidence);
            if let Some(active) = &mut next.active {
                match reason {
                    RejectReason::LoneFragment => {
                        // Non-punitive coaching for an unfinished bare fragment:
                        // must not penalize score or trigger retry-laundering flags.
                    }
                    RejectReason::RegisterMismatch => {
                        active.had_error = true;
                    }
                    RejectReason::UnmatchedToken => {
                        active.had_error = true;
                        if evidence.is_empty() {
                            active.had_unattributed_error = true;
                        }
                    }
                    RejectReason::ConfusableNearMiss => {
                        active.had_error = true;
                    }
                }
                for rec in evidence {
                    if rec.kind == EvidenceKind::UnaidedError {
                        active.erred_lps.insert(rec.lp_id.clone());
                    }
                }
                active.evidence.extend(evidence.iter().cloned());
                active.attempt_events.push(event.clone());
            } else if let Some(av) = &mut next.active_vocab {
                if !matches!(reason, RejectReason::LoneFragment) {
                    av.had_error = true;
                }
            }
            let is_vocab = next.active.is_none() && next.active_vocab.is_some();
            let (tone, code) = match reason {
                RejectReason::RegisterMismatch => {
                    (FeedbackTone::Warning, "REJECT_REGISTER_MISMATCH")
                }
                RejectReason::LoneFragment => (FeedbackTone::Info, "REJECT_LONE_FRAGMENT"),
                RejectReason::UnmatchedToken if is_vocab => {
                    (FeedbackTone::Warning, FEEDBACK_VOCAB_RECALL_ERROR)
                }
                RejectReason::UnmatchedToken => (FeedbackTone::Warning, "REJECT_UNMATCHED_TOKEN"),
                RejectReason::ConfusableNearMiss => {
                    (FeedbackTone::Warning, FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS)
                }
            };
            next.last_feedback = Some(ViewFeedback {
                tone,
                code: code.to_string(),
            });
        }
        Event::AttemptNoOp {
            session_rev,
            request_id,
            reason,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            let code = match reason {
                NoOpReason::DuplicateRequestId => "NOOP_DUPLICATE_REQUEST_ID",
                NoOpReason::AlreadyFilled => "NOOP_ALREADY_FILLED",
                NoOpReason::NoActiveAttempt => "NOOP_NO_ACTIVE_ATTEMPT",
                NoOpReason::EmptyInput => "NOOP_EMPTY_INPUT",
                NoOpReason::AlreadyCompleted => "NOOP_ALREADY_COMPLETED",
                NoOpReason::NoMoreHints => "NOOP_NO_MORE_HINTS",
            };
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Info,
                code: code.to_string(),
            });
        }
        Event::AttemptCompleted {
            session_rev,
            request_id,
            score_delta,
            assisted,
            first_attempt_clean,
            one_shot_complete,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            next.score = next.score.saturating_add(*score_delta);
            next.completed_attempts += 1;
            if *first_attempt_clean {
                next.first_attempt_clean_count += 1;
            }
            if *one_shot_complete {
                next.one_shot_complete_count += 1;
            }
            if *assisted {
                next.assisted_completion_count += 1;
            }
            if let Some(active) = &mut next.active {
                active.completed = true;
            }
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Success,
                code: "ATTEMPT_COMPLETED".to_string(),
            });
        }
        Event::HintIssued {
            session_rev,
            request_id,
            hint_level,
            cue_code,
            evidence,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            record_evidence(&mut next, evidence);
            if let Some(active) = &mut next.active {
                active.hints_used = *hint_level;
                active.hint_cues.push(cue_code.clone());
                active.evidence.extend(evidence.iter().cloned());
                active.attempt_events.push(event.clone());
            } else if let Some(av) = &mut next.active_vocab {
                av.hints_used = *hint_level;
                av.hint_cues.push(cue_code.clone());
            }
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Info,
                code: "HINT_ISSUED".to_string(),
            });
        }
        Event::AttemptGivenUp {
            session_rev,
            request_id,
            evidence,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            record_evidence(&mut next, evidence);
            if let Some(active) = &mut next.active {
                active.given_up = true;
                active.completed = true;
                for rec in evidence {
                    if rec.kind == EvidenceKind::UnaidedError {
                        active.had_error = true;
                        active.erred_lps.insert(rec.lp_id.clone());
                    }
                }
                active.evidence.extend(evidence.iter().cloned());
                active.attempt_events.push(event.clone());
            } else if let Some(av) = &mut next.active_vocab {
                av.given_up = true;
                av.completed = true;
            }
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Warning,
                code: "ATTEMPT_GIVEN_UP".to_string(),
            });
        }
        Event::FeedbackRecorded {
            session_rev,
            request_id,
            category,
            abstained_evidence,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            record_evidence(&mut next, abstained_evidence);
            if *category == FeedbackCategory::UnseenValidAlt {
                if let Some(active) = &mut next.active {
                    if !active.completed {
                        active.abstained = true;
                        active.completed = true;
                        active.evidence.extend(abstained_evidence.iter().cloned());
                        active.attempt_events.push(event.clone());
                    }
                } else if let Some(av) = &mut next.active_vocab {
                    if !av.completed {
                        av.abstained = true;
                        av.completed = true;
                    }
                }
                let code = if next.active.is_none() && next.active_vocab.is_some() {
                    FEEDBACK_VOCAB_ABSTAIN_CHALLENGED
                } else {
                    "FEEDBACK_ABSTAIN_UNSEEN_ALT"
                };
                next.last_feedback = Some(ViewFeedback {
                    tone: FeedbackTone::NeutralAbstain,
                    code: code.to_string(),
                });
            } else {
                next.last_feedback = Some(ViewFeedback {
                    tone: FeedbackTone::Info,
                    code: "FEEDBACK_RECORDED".to_string(),
                });
            }
        }
        Event::CorpusTicketRequested {
            session_rev,
            request_id,
            ticket,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            next.no_approved_content = true;
            next.pending_tickets
                .entry(ticket.dedup_key.clone())
                .or_insert_with(|| ticket.clone());
            let is_vocab_empty = ticket
                .need
                .constraints
                .get("reason")
                .is_some_and(|r| r == "no_eligible_vocab_items");
            if is_vocab_empty {
                next.active = None;
                next.active_vocab = None;
            }
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Warning,
                code: if is_vocab_empty {
                    FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS.to_string()
                } else {
                    "NO_APPROVED_CONTENT_TICKET_QUEUED".to_string()
                },
            });
        }
        Event::ActivityModeChanged {
            session_rev,
            request_id,
            mode,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            next.activity_mode = *mode;
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Info,
                code: if *mode == StudyActivityMode::SentenceProduction {
                    "ACTIVITY_MODE_CHANGED".to_string()
                } else {
                    FEEDBACK_VOCAB_MODE_ACTIVE.to_string()
                },
            });
        }
        Event::VocabQuizDealt {
            session_rev,
            request_id,
            tick_ms,
            edition,
            attempt_id,
            vocab_item_id,
            quiz_kind,
            fixture_kind,
            ..
        } => {
            next.session_rev = *session_rev;
            next.edition = edition.clone();
            next.seen_request_ids.insert(request_id.clone());
            next.no_approved_content = false;
            next.vocab_items_served += 1;
            next.active = None;
            next.active_vocab = Some(ActiveVocabAttemptState {
                attempt_id: attempt_id.clone(),
                vocab_item_id: vocab_item_id.clone(),
                quiz_kind: *quiz_kind,
                fixture_kind: *fixture_kind,
                started_at_ms: *tick_ms,
                hints_used: 0,
                hint_cues: Vec::new(),
                had_error: false,
                primary_evidence_recorded: false,
                completed: false,
                abstained: false,
                given_up: false,
            });
            next.last_feedback = Some(ViewFeedback {
                tone: FeedbackTone::Info,
                code: FEEDBACK_VOCAB_MODE_ACTIVE.to_string(),
            });
        }
        Event::VocabAttemptGraded {
            session_rev,
            request_id,
            tick_ms,
            lp_id,
            evidence,
            ..
        } => {
            next.session_rev = *session_rev;
            next.seen_request_ids.insert(request_id.clone());
            next.vocab_evidence_log.push(VocabEvidenceRecord {
                lp_id: lp_id.clone(),
                kind: *evidence,
                tick_ms: *tick_ms,
            });
            if let Some(av) = &mut next.active_vocab {
                av.primary_evidence_recorded = true;
                match evidence {
                    VocabEvidenceKind::VocabStandaloneRecall
                    | VocabEvidenceKind::VocabStandaloneAssisted => {
                        av.completed = true;
                    }
                    VocabEvidenceKind::VocabStandaloneError => {
                        av.had_error = true;
                    }
                    VocabEvidenceKind::VocabStandaloneExposed => {
                        av.given_up = true;
                        av.completed = true;
                    }
                    VocabEvidenceKind::VocabStandaloneAbstain => {
                        av.abstained = true;
                        av.completed = true;
                    }
                }
            }
            match evidence {
                VocabEvidenceKind::VocabStandaloneRecall => {
                    next.vocab_standalone_completed_count += 1;
                    next.vocab_standalone_unaided_count += 1;
                }
                VocabEvidenceKind::VocabStandaloneAssisted => {
                    next.vocab_standalone_completed_count += 1;
                }
                VocabEvidenceKind::VocabStandaloneError
                | VocabEvidenceKind::VocabStandaloneExposed
                | VocabEvidenceKind::VocabStandaloneAbstain => {}
            }
            let (tone, code) = match evidence {
                VocabEvidenceKind::VocabStandaloneRecall => {
                    (FeedbackTone::Success, FEEDBACK_VOCAB_RECALL_CORRECT)
                }
                VocabEvidenceKind::VocabStandaloneError => {
                    (FeedbackTone::Warning, FEEDBACK_VOCAB_RECALL_ERROR)
                }
                VocabEvidenceKind::VocabStandaloneAssisted => {
                    (FeedbackTone::Success, FEEDBACK_VOCAB_ASSISTED_COMPLETE)
                }
                VocabEvidenceKind::VocabStandaloneExposed => {
                    (FeedbackTone::Warning, "ATTEMPT_GIVEN_UP")
                }
                VocabEvidenceKind::VocabStandaloneAbstain => (
                    FeedbackTone::NeutralAbstain,
                    FEEDBACK_VOCAB_ABSTAIN_CHALLENGED,
                ),
            };
            next.last_feedback = Some(ViewFeedback {
                tone,
                code: code.to_string(),
            });
        }
    }
    next
}

/// Purely fold a slice of events onto a base `SessionState`.
pub fn apply_events(state: &SessionState, events: &[Event]) -> SessionState {
    events
        .iter()
        .fold(state.clone(), |acc, ev| apply_event(&acc, ev))
}

/// Project the learner-safe `View` from `SessionState` and `PromptCatalog`.
///
/// Leak-prevention invariants:
/// - Omits `prompt_id` (exposes opaque `attempt_id` only).
/// - Emits only already-placed fragments plus `more_needed: bool` (never unfilled
///   slot IDs, labels, or total slot count before a hint).
pub fn project_view(state: &SessionState, catalog: &PromptCatalog) -> View {
    project_view_with_vocab(state, catalog, &VocabCatalog::empty())
}

/// Project the learner-safe `View` from `SessionState`, `PromptCatalog`, and `VocabCatalog`.
pub fn project_view_with_vocab(
    state: &SessionState,
    catalog: &PromptCatalog,
    vocab_catalog: &VocabCatalog,
) -> View {
    let active_prompt = if let Some(active) = &state.active {
        catalog.find(&active.prompt_id).map(|spec| {
            let mut placed_fragments: Vec<PlacedFragment> = Vec::new();
            let mut collapsed_partial = String::new();
            let mut in_missing_run = false;
            for slot in &spec.slots {
                if let Some(reg) = active.filled_slots.get(&slot.slot_id) {
                    if let Some(display) = slot
                        .variants
                        .iter()
                        .find(|v| v.register == *reg)
                        .or_else(|| slot.variants.first())
                        .map(|v| v.display_token.clone())
                    {
                        if in_missing_run {
                            collapsed_partial.push_str("___");
                            in_missing_run = false;
                        }
                        collapsed_partial.push_str(&display);
                        placed_fragments.push(PlacedFragment {
                            slot_id: slot.slot_id.clone(),
                            display,
                        });
                    }
                } else {
                    in_missing_run = true;
                }
            }
            if in_missing_run {
                collapsed_partial.push_str("___");
            }
            let more_needed = active.filled_slots.len() < spec.slots.len() && !active.completed;
            PromptView {
                attempt_id: active.attempt_id.clone(),
                fixture_kind: active.fixture_kind,
                rubric_points_eligible: active.fixture_kind.rubric_points_eligible(),
                band: spec.band,
                prompt_token: spec.prompt_token.clone(),
                required_register: spec.required_register,
                locked_register: active.locked_register,
                placed_fragments,
                more_needed,
                collapsed_partial,
                hints_used: active.hints_used,
                hint_cues: active.hint_cues.clone(),
                had_error: active.had_error,
                abstained: active.abstained,
                given_up: active.given_up,
                activity_channel: EvidenceChannel::SentenceProduction,
                vocab_quiz_kind: None,
            }
        })
    } else if let Some(av) = &state.active_vocab {
        vocab_catalog.find(&av.vocab_item_id).map(|spec| {
            let solved = av.completed && !av.given_up && !av.abstained;
            let (placed_fragments, collapsed_partial) = if solved {
                (
                    vec![PlacedFragment {
                        slot_id: "vocab".to_string(),
                        display: spec.canonical_display.clone(),
                    }],
                    spec.canonical_display.clone(),
                )
            } else if !av.completed {
                (Vec::new(), "___".to_string())
            } else {
                (Vec::new(), String::new())
            };
            PromptView {
                attempt_id: av.attempt_id.clone(),
                fixture_kind: av.fixture_kind,
                rubric_points_eligible: av.fixture_kind.rubric_points_eligible(),
                band: spec.band,
                prompt_token: spec.prompt_token.clone(),
                required_register: spec.required_register,
                locked_register: None,
                placed_fragments,
                more_needed: !av.completed,
                collapsed_partial,
                hints_used: av.hints_used,
                hint_cues: av.hint_cues.clone(),
                had_error: av.had_error,
                abstained: av.abstained,
                given_up: av.given_up,
                activity_channel: EvidenceChannel::VocabStandalone,
                vocab_quiz_kind: Some(av.quiz_kind),
            }
        })
    } else {
        None
    };

    let mode = if state.no_approved_content && active_prompt.is_none() {
        SessionMode::NoApprovedContent
    } else if let Some(active) = &state.active {
        if active.completed {
            SessionMode::CompletedAttempt
        } else {
            SessionMode::ActiveAttempt
        }
    } else if let Some(av) = &state.active_vocab {
        if av.completed {
            SessionMode::CompletedAttempt
        } else {
            SessionMode::ActiveAttempt
        }
    } else {
        SessionMode::Idle
    };

    View {
        session_rev: state.session_rev,
        edition: state.edition.clone(),
        mode,
        activity_mode: state.activity_mode,
        active_prompt,
        last_feedback: state.last_feedback.clone(),
        score: state.score,
        completed_attempts: state.completed_attempts,
        first_attempt_clean_count: state.first_attempt_clean_count,
        one_shot_complete_count: state.one_shot_complete_count,
        assisted_completion_count: state.assisted_completion_count,
        pending_tickets: state.pending_tickets.len(),
    }
}

/// Project read-only `ProfileSummary` (strictly decoupled from developer rubric score).
pub fn profile_summary(state: &SessionState) -> ProfileSummary {
    ProfileSummary {
        session_rev: state.session_rev,
        edition: state.edition.clone(),
        score: state.score,
        completed_attempts: state.completed_attempts,
        first_attempt_clean_count: state.first_attempt_clean_count,
        one_shot_complete_count: state.one_shot_complete_count,
        assisted_completion_count: state.assisted_completion_count,
        unaided_error_count: state.unaided_error_count,
        abstain_count: state.abstain_count,
        pending_tickets: state.pending_tickets.len(),
        vocab_standalone_completed_count: state.vocab_standalone_completed_count,
        vocab_standalone_unaided_count: state.vocab_standalone_unaided_count,
    }
}
