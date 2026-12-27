//! Shared standalone vocabulary replay and grading helpers for `kg-rpc` engines.
//!
//! Persists standalone vocabulary mode transitions, deals, and Track L grading events via
//! `LearnerEventPayload::PreviewCommand` so contextual `ProfileProjection::lp_evidence`,
//! `SessionProjection::prompts_completed`, and Track P FSRS-7 memory remain 100% isolated.

use std::collections::BTreeMap;

use kg_contracts::{
    EvidenceChannel, FEEDBACK_VOCAB_ABSTAIN_CHALLENGED, FEEDBACK_VOCAB_ASSISTED_COMPLETE,
    FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS, FEEDBACK_VOCAB_MODE_ACTIVE,
    FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS, FEEDBACK_VOCAB_RECALL_CORRECT, FEEDBACK_VOCAB_RECALL_ERROR,
    FixtureKind, StudyActivityMode, VocabEvidenceKind, VocabItemId, VocabQuizKind,
};
use kg_core::{VocabCatalog, VocabGradeOutcome, VocabItemSpec, grade_vocab_input};
use kg_schedule::{
    ClockTick as ScheduleClockTick, DualTrackIngestor, Scheduler, VocabEvidenceEvent,
};
use kg_store::{LearnerEventPayload, StoredEvent};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::{EngineError, EngineOutput, events_since_last_reset};
use crate::protocol::{FeedbackKind, SessionMode};

pub const ACTION_ACTIVITY_MODE: &str = "vocab:activity_mode";
pub const ACTION_VOCAB_DEAL: &str = "vocab:deal";
pub const ACTION_VOCAB_HINT: &str = "vocab:hint";
pub const ACTION_VOCAB_GRADED: &str = "vocab:graded";
pub const ACTION_VOCAB_REJECT: &str = "vocab:reject";
pub const ACTION_VOCAB_NOOP: &str = "vocab:noop";

const VOCAB_PACK_TAG: &str = "standalone_vocab";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DealRecord {
    turn_id: String,
    vocab_item_id: String,
    quiz_kind: VocabQuizKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HintRecord {
    turn_id: String,
    cue: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GradedRecord {
    turn_id: String,
    lp_id: String,
    evidence: VocabEvidenceKind,
    completed: bool,
    given_up: bool,
    abstained: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RejectRecord {
    turn_id: String,
    confusable: bool,
}

#[derive(Debug, Clone)]
pub struct ActiveRpcVocabTurn {
    pub turn_id: String,
    pub vocab_item_id: String,
    pub quiz_kind: VocabQuizKind,
    pub hints_used: u32,
    pub hint_cues: Vec<String>,
    pub had_error: bool,
    pub primary_recorded: bool,
}

#[derive(Debug, Default)]
pub struct ReplayedVocabState {
    pub activity_mode: StudyActivityMode,
    pub sentence_served_in_session: u64,
    pub vocab_served_in_session: u64,
    pub active: Option<ActiveRpcVocabTurn>,
    pub last_deal_was_vocab: bool,
    pub turns: BTreeMap<String, (String, bool)>,
    pub profile_completed_count: u64,
    pub profile_unaided_count: u64,
}

fn parse_activity_mode(raw: &str) -> Option<StudyActivityMode> {
    match raw {
        "sentence_production" => Some(StudyActivityMode::SentenceProduction),
        "vocab_standalone" => Some(StudyActivityMode::VocabStandalone),
        "mixed_interleaved" => Some(StudyActivityMode::MixedInterleaved),
        _ => None,
    }
}

pub fn replay_vocab_state(events: &[StoredEvent], session_id: &str) -> ReplayedVocabState {
    let mut state = ReplayedVocabState::default();
    for ev in events_since_last_reset(events) {
        let same_session = ev.session_id == session_id;
        match &ev.payload {
            LearnerEventPayload::PromptAssigned { .. } if same_session => {
                state.sentence_served_in_session += 1;
                state.last_deal_was_vocab = false;
                if let Some(active) = state.active.take()
                    && let Some(entry) = state.turns.get_mut(&active.turn_id)
                {
                    entry.1 = true;
                }
            }
            LearnerEventPayload::PreviewCommand {
                action, argument, ..
            } => match action.as_str() {
                ACTION_ACTIVITY_MODE if same_session => {
                    if let Some(mode) = argument.as_deref().and_then(parse_activity_mode) {
                        state.activity_mode = mode;
                    }
                }
                ACTION_VOCAB_DEAL if same_session => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<DealRecord>(s).ok())
                    {
                        state.vocab_served_in_session += 1;
                        state.last_deal_was_vocab = true;
                        state
                            .turns
                            .insert(rec.turn_id.clone(), (rec.vocab_item_id.clone(), false));
                        state.active = Some(ActiveRpcVocabTurn {
                            turn_id: rec.turn_id,
                            vocab_item_id: rec.vocab_item_id,
                            quiz_kind: rec.quiz_kind,
                            hints_used: 0,
                            hint_cues: Vec::new(),
                            had_error: false,
                            primary_recorded: false,
                        });
                    }
                }
                ACTION_VOCAB_HINT if same_session => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<HintRecord>(s).ok())
                        && let Some(active) = state.active.as_mut()
                        && active.turn_id == rec.turn_id
                    {
                        active.hints_used += 1;
                        active.hint_cues.push(rec.cue);
                    }
                }
                ACTION_VOCAB_REJECT if same_session => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<RejectRecord>(s).ok())
                        && let Some(active) = state.active.as_mut()
                        && active.turn_id == rec.turn_id
                    {
                        let _ = rec.confusable;
                        active.had_error = true;
                    }
                }
                ACTION_VOCAB_GRADED => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<GradedRecord>(s).ok())
                    {
                        match rec.evidence {
                            VocabEvidenceKind::VocabStandaloneRecall => {
                                state.profile_completed_count += 1;
                                state.profile_unaided_count += 1;
                            }
                            VocabEvidenceKind::VocabStandaloneAssisted => {
                                state.profile_completed_count += 1;
                            }
                            VocabEvidenceKind::VocabStandaloneError
                            | VocabEvidenceKind::VocabStandaloneExposed
                            | VocabEvidenceKind::VocabStandaloneAbstain => {}
                        }
                        if same_session
                            && let Some(active) = state.active.as_mut()
                            && active.turn_id == rec.turn_id
                        {
                            active.primary_recorded = true;
                            if rec.evidence == VocabEvidenceKind::VocabStandaloneError {
                                active.had_error = true;
                            }
                            if rec.completed {
                                if let Some(entry) = state.turns.get_mut(&rec.turn_id) {
                                    entry.1 = true;
                                }
                                state.active = None;
                            }
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    state
}

pub fn replay_vocab_into_dual_ingestor<S: Scheduler + ?Sized>(
    events: &[StoredEvent],
    scheduler: &S,
    dual: &mut DualTrackIngestor,
) {
    for ev in events_since_last_reset(events) {
        if let LearnerEventPayload::PreviewCommand {
            action, argument, ..
        } = &ev.payload
            && action == ACTION_VOCAB_GRADED
            && let Some(rec) = argument
                .as_deref()
                .and_then(|s| serde_json::from_str::<GradedRecord>(s).ok())
        {
            let sched_ev = VocabEvidenceEvent {
                opportunity_id: format!("{}:{}", ev.session_id, rec.turn_id),
                lp_id: rec.lp_id,
                kind: rec.evidence,
                tick: ScheduleClockTick::from_millis_floor(ev.server_timestamp_ms),
            };
            let _ = dual.ingest_vocab(scheduler, &sched_ev);
        }
    }
}

pub fn should_deal_vocab(
    effective_mode: StudyActivityMode,
    state: &ReplayedVocabState,
    vocab_catalog: &VocabCatalog,
    sentence_catalog_empty: bool,
) -> bool {
    match effective_mode {
        StudyActivityMode::SentenceProduction => false,
        StudyActivityMode::VocabStandalone => true,
        StudyActivityMode::MixedInterleaved => {
            let total = state
                .sentence_served_in_session
                .saturating_add(state.vocab_served_in_session);
            let has_vocab = !vocab_catalog.eligible_items().is_empty();
            if !total.is_multiple_of(2) {
                has_vocab || sentence_catalog_empty
            } else {
                sentence_catalog_empty && has_vocab
            }
        }
    }
}

fn preview_ev(session_id: &str, action: &str, argument: Option<String>) -> LearnerEventPayload {
    LearnerEventPayload::PreviewCommand {
        session_id: session_id.to_owned(),
        pack_sha256: VOCAB_PACK_TAG.to_owned(),
        action: action.to_owned(),
        argument,
    }
}

fn lookup_item<'a>(
    catalog: &'a VocabCatalog,
    vocab_item_id: &str,
) -> Result<&'a VocabItemSpec, EngineError> {
    let id = VocabItemId::new(vocab_item_id)
        .map_err(|_| EngineError::InvalidInput("invalid active vocab item".to_owned()))?;
    catalog
        .find(&id)
        .ok_or_else(|| EngineError::InvalidInput("active vocab item unavailable".to_owned()))
}

pub fn build_pre_close_vocab_prompt_json(
    turn_id: &str,
    spec: &VocabItemSpec,
    hints_used: u32,
    hint_cues: &[String],
) -> Value {
    let mut obj = json!({
        "turn_id": turn_id,
        "cue_code": spec.prompt_token,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "vocab_quiz_kind": spec.quiz_kind,
        "status": "in_progress",
        "placed_fragments": [],
        "collapsed_partial": "___",
        "more_needed": true,
        "ready_to_submit": false,
        "hints_used": hints_used,
        "hints_exhausted": (hints_used as usize) >= spec.hint_cues.len(),
        "band": spec.band,
        "fixture_kind": spec.fixture_kind,
        "rubric_points_eligible": false,
    });
    if !hint_cues.is_empty()
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("hint_cues".to_owned(), json!(hint_cues));
    }
    obj
}

pub fn handle_set_activity_mode(
    edition: &str,
    session_id: &str,
    session_exists: bool,
    activity_mode: StudyActivityMode,
    next_session_rev: u64,
    is_symbolic: bool,
) -> EngineOutput {
    let mut events = Vec::new();
    if !session_exists {
        events.push(LearnerEventPayload::SessionStarted {
            session_id: session_id.to_owned(),
            content_edition: edition.to_owned(),
        });
    }
    events.push(preview_ev(
        session_id,
        ACTION_ACTIVITY_MODE,
        Some(activity_mode.as_str().to_owned()),
    ));
    let feedback_code = if activity_mode == StudyActivityMode::SentenceProduction {
        "ACTIVITY_MODE_CHANGED"
    } else {
        FEEDBACK_VOCAB_MODE_ACTIVE
    };
    let view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "activity_mode": activity_mode,
        "feedback_code": feedback_code,
        "content_edition": edition,
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
    });
    EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle_vocab_next(
    catalog: &VocabCatalog,
    edition: &str,
    seed: u64,
    session_id: &str,
    session_exists: bool,
    session_mode: SessionMode,
    activity_mode: StudyActivityMode,
    state: &ReplayedVocabState,
    next_session_rev: u64,
) -> EngineOutput {
    let eligible = catalog.eligible_items();
    let mut events = Vec::new();
    if !session_exists {
        events.push(LearnerEventPayload::SessionStarted {
            session_id: session_id.to_owned(),
            content_edition: edition.to_owned(),
        });
    }
    if eligible.is_empty() {
        events.push(preview_ev(
            session_id,
            ACTION_ACTIVITY_MODE,
            Some(activity_mode.as_str().to_owned()),
        ));
        let view = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "mode": session_mode,
            "activity_mode": activity_mode,
            "activity_channel": EvidenceChannel::VocabStandalone,
            "status": "no_approved_content",
            "feedback_code": FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS,
            "content_edition": edition,
            "symbolic_fixture": true,
            "rubric_points": 0,
            "prompt": null,
        });
        return EngineOutput {
            content_edition: edition.to_owned(),
            events,
            view,
        };
    }

    let idx = (seed.wrapping_add(state.vocab_served_in_session) % (eligible.len() as u64)) as usize;
    let spec = eligible[idx];
    let turn_id = format!("vturn_{}", state.vocab_served_in_session + 1);
    let rec = DealRecord {
        turn_id: turn_id.clone(),
        vocab_item_id: spec.vocab_item_id.as_str().to_owned(),
        quiz_kind: spec.quiz_kind,
    };
    events.push(preview_ev(
        session_id,
        ACTION_VOCAB_DEAL,
        serde_json::to_string(&rec).ok(),
    ));
    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
    let prompt_obj = build_pre_close_vocab_prompt_json(&turn_id, spec, 0, &[]);
    let view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "mode": session_mode,
        "activity_mode": activity_mode,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "vocab_quiz_kind": spec.quiz_kind,
        "content_edition": edition,
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
        "prompt": prompt_obj,
    });
    EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle_vocab_input(
    catalog: &VocabCatalog,
    edition: &str,
    session_id: &str,
    activity_mode: StudyActivityMode,
    active: &ActiveRpcVocabTurn,
    raw_input: &str,
    next_session_rev: u64,
    converter: Option<fn(&str) -> String>,
) -> Result<EngineOutput, EngineError> {
    let spec = lookup_item(catalog, &active.vocab_item_id)?;
    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
    let trimmed = raw_input.trim();
    let candidate = if !is_symbolic && let Some(conv) = converter {
        conv(trimmed)
    } else {
        trimmed.to_owned()
    };

    if candidate.is_empty() {
        let events = vec![preview_ev(session_id, ACTION_VOCAB_NOOP, None)];
        let view = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "turn_id": active.turn_id,
            "activity_mode": activity_mode,
            "activity_channel": EvidenceChannel::VocabStandalone,
            "vocab_quiz_kind": active.quiz_kind,
            "accepted": false,
            "completed": false,
            "status": "in_progress",
            "feedback_code": "NOOP_EMPTY_INPUT",
            "placed_fragments": [],
            "collapsed_partial": "___",
            "more_needed": true,
            "ready_to_submit": false,
            "symbolic_fixture": is_symbolic,
            "rubric_points": 0,
        });
        return Ok(EngineOutput {
            content_edition: edition.to_owned(),
            events,
            view,
        });
    }

    match grade_vocab_input(spec, &candidate) {
        VocabGradeOutcome::Matched => {
            let assisted = active.hints_used > 0 || active.had_error;
            let evidence = if assisted {
                VocabEvidenceKind::VocabStandaloneAssisted
            } else {
                VocabEvidenceKind::VocabStandaloneRecall
            };
            let feedback_code = if assisted {
                FEEDBACK_VOCAB_ASSISTED_COMPLETE
            } else {
                FEEDBACK_VOCAB_RECALL_CORRECT
            };
            let rec = GradedRecord {
                turn_id: active.turn_id.clone(),
                lp_id: spec.lp_id.as_str().to_owned(),
                evidence,
                completed: true,
                given_up: false,
                abstained: false,
            };
            let events = vec![preview_ev(
                session_id,
                ACTION_VOCAB_GRADED,
                serde_json::to_string(&rec).ok(),
            )];
            let view = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "turn_id": active.turn_id,
                "activity_mode": activity_mode,
                "activity_channel": EvidenceChannel::VocabStandalone,
                "vocab_quiz_kind": active.quiz_kind,
                "accepted": true,
                "completed": true,
                "status": "completed",
                "feedback_code": feedback_code,
                "placed_fragments": [spec.canonical_display],
                "collapsed_partial": spec.canonical_display,
                "accepted_answer": spec.canonical_display,
                "more_needed": false,
                "ready_to_submit": false,
                "first_attempt_clean": !assisted,
                "assisted": assisted,
                "evidence_channel": EvidenceChannel::VocabStandalone,
                "closure_evidence": [{
                    "lp_id": spec.lp_id.as_str(),
                    "kind": evidence,
                    "channel": EvidenceChannel::VocabStandalone,
                }],
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            Ok(EngineOutput {
                content_edition: edition.to_owned(),
                events,
                view,
            })
        }
        VocabGradeOutcome::LoneFragment => {
            let events = vec![preview_ev(session_id, ACTION_VOCAB_NOOP, None)];
            let view = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "turn_id": active.turn_id,
                "activity_mode": activity_mode,
                "activity_channel": EvidenceChannel::VocabStandalone,
                "vocab_quiz_kind": active.quiz_kind,
                "accepted": false,
                "completed": false,
                "status": "in_progress",
                "feedback_code": "REJECT_LONE_FRAGMENT",
                "placed_fragments": [],
                "collapsed_partial": "___",
                "more_needed": true,
                "ready_to_submit": false,
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            Ok(EngineOutput {
                content_edition: edition.to_owned(),
                events,
                view,
            })
        }
        outcome @ (VocabGradeOutcome::ConfusableNearMiss { .. } | VocabGradeOutcome::Unmatched) => {
            let is_confusable = matches!(outcome, VocabGradeOutcome::ConfusableNearMiss { .. });
            let mut events = Vec::new();
            if !active.primary_recorded {
                events.push(preview_ev(
                    session_id,
                    ACTION_VOCAB_GRADED,
                    serde_json::to_string(&GradedRecord {
                        turn_id: active.turn_id.clone(),
                        lp_id: spec.lp_id.as_str().to_owned(),
                        evidence: VocabEvidenceKind::VocabStandaloneError,
                        completed: false,
                        given_up: false,
                        abstained: false,
                    })
                    .ok(),
                ));
            } else {
                events.push(preview_ev(
                    session_id,
                    ACTION_VOCAB_REJECT,
                    serde_json::to_string(&RejectRecord {
                        turn_id: active.turn_id.clone(),
                        confusable: is_confusable,
                    })
                    .ok(),
                ));
            }
            let feedback_code = if is_confusable {
                FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS
            } else {
                FEEDBACK_VOCAB_RECALL_ERROR
            };
            let view = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "turn_id": active.turn_id,
                "activity_mode": activity_mode,
                "activity_channel": EvidenceChannel::VocabStandalone,
                "vocab_quiz_kind": active.quiz_kind,
                "accepted": false,
                "completed": false,
                "status": "in_progress",
                "feedback_code": feedback_code,
                "confusable_near_miss": is_confusable,
                "placed_fragments": [],
                "collapsed_partial": "___",
                "more_needed": true,
                "ready_to_submit": false,
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            Ok(EngineOutput {
                content_edition: edition.to_owned(),
                events,
                view,
            })
        }
    }
}

pub fn handle_vocab_hint(
    catalog: &VocabCatalog,
    edition: &str,
    session_id: &str,
    activity_mode: StudyActivityMode,
    active: &ActiveRpcVocabTurn,
    next_session_rev: u64,
) -> Result<EngineOutput, EngineError> {
    let spec = lookup_item(catalog, &active.vocab_item_id)?;
    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
    let next_cue = spec
        .hint_cues
        .iter()
        .find(|c| !active.hint_cues.contains(c));
    let (applied, hint_level, cue_code, mut cues) = match next_cue {
        Some(cue) => (
            true,
            active.hints_used + 1,
            cue.clone(),
            active.hint_cues.clone(),
        ),
        None => (
            false,
            active.hints_used,
            "NO_MORE_HINTS".to_owned(),
            active.hint_cues.clone(),
        ),
    };
    let events = if applied {
        cues.push(cue_code.clone());
        vec![preview_ev(
            session_id,
            ACTION_VOCAB_HINT,
            serde_json::to_string(&HintRecord {
                turn_id: active.turn_id.clone(),
                cue: cue_code.clone(),
            })
            .ok(),
        )]
    } else {
        vec![preview_ev(session_id, ACTION_VOCAB_NOOP, None)]
    };
    let view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "turn_id": active.turn_id,
        "activity_mode": activity_mode,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "vocab_quiz_kind": active.quiz_kind,
        "hint_level": hint_level,
        "hint_applied": applied,
        "cue_code": cue_code,
        "hint_cues": cues,
        "hints_exhausted": (hint_level as usize) >= spec.hint_cues.len(),
        "status": "in_progress",
        "collapsed_partial": "___",
        "more_needed": true,
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
    });
    Ok(EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    })
}

pub fn handle_vocab_give_up(
    catalog: &VocabCatalog,
    edition: &str,
    session_id: &str,
    activity_mode: StudyActivityMode,
    active: &ActiveRpcVocabTurn,
    next_session_rev: u64,
) -> Result<EngineOutput, EngineError> {
    let spec = lookup_item(catalog, &active.vocab_item_id)?;
    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
    let rec = GradedRecord {
        turn_id: active.turn_id.clone(),
        lp_id: spec.lp_id.as_str().to_owned(),
        evidence: VocabEvidenceKind::VocabStandaloneExposed,
        completed: true,
        given_up: true,
        abstained: false,
    };
    let events = vec![preview_ev(
        session_id,
        ACTION_VOCAB_GRADED,
        serde_json::to_string(&rec).ok(),
    )];
    let view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "turn_id": active.turn_id,
        "activity_mode": activity_mode,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "vocab_quiz_kind": active.quiz_kind,
        "given_up": true,
        "status": "given_up",
        "feedback_code": "ATTEMPT_GIVEN_UP",
        "accepted_answer": spec.canonical_display,
        "closure_evidence": [{
            "lp_id": spec.lp_id.as_str(),
            "kind": VocabEvidenceKind::VocabStandaloneExposed,
            "channel": EvidenceChannel::VocabStandalone,
        }],
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
    });
    Ok(EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn handle_vocab_feedback(
    catalog: &VocabCatalog,
    edition: &str,
    session_id: &str,
    activity_mode: StudyActivityMode,
    active: &ActiveRpcVocabTurn,
    turn_id: &str,
    kind: FeedbackKind,
    next_session_rev: u64,
    server_timestamp_ms: i64,
) -> Result<EngineOutput, EngineError> {
    let spec = lookup_item(catalog, &active.vocab_item_id)?;
    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
    let ticket_id = format!("tkt_{turn_id}_{server_timestamp_ms}");
    let is_challenge = kind == FeedbackKind::UnseenAltChallenge;
    let mut events = vec![LearnerEventPayload::FeedbackSubmitted {
        session_id: session_id.to_owned(),
        prompt_id: spec.vocab_item_id.as_str().to_owned(),
        kind: kind.as_str().to_owned(),
        ticket_id: ticket_id.clone(),
        evidence: Vec::new(),
    }];
    if is_challenge {
        events.push(preview_ev(
            session_id,
            ACTION_VOCAB_GRADED,
            serde_json::to_string(&GradedRecord {
                turn_id: turn_id.to_owned(),
                lp_id: spec.lp_id.as_str().to_owned(),
                evidence: VocabEvidenceKind::VocabStandaloneAbstain,
                completed: true,
                given_up: false,
                abstained: true,
            })
            .ok(),
        ));
    }
    let view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "turn_id": turn_id,
        "activity_mode": activity_mode,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "kind": kind,
        "ticket_id": ticket_id,
        "neutral_abstain_recorded": is_challenge,
        "abstained": is_challenge,
        "feedback_code": if is_challenge { FEEDBACK_VOCAB_ABSTAIN_CHALLENGED } else { "FEEDBACK_RECORDED" },
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
    });
    Ok(EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    })
}
