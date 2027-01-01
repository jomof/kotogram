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
use kg_grade::{
    ASSISTED_PARTIAL_CREDIT_BPS, FULL_ONE_SHOT_CREDIT_BPS, diff_attempt_against_paths, to_hiragana,
};
use kg_schedule::{
    ClockTick as ScheduleClockTick, DualTrackIngestor, Rating, Scheduler, TailFairnessCursor,
    VocabEvidenceEvent, VocabIngestionOutcome,
};
use kg_store::{LearnerEventPayload, StoredEvent};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::{EngineError, EngineOutput, events_since_last_reset};
use crate::pack::{AnswerGlossPart, RubySegment, is_kanji_for_ruby, split_ruby_segments};
use crate::placement::PLACEMENT_ACTION_STARTED;
use crate::protocol::{FeedbackKind, SessionMode};

pub const ACTION_ACTIVITY_MODE: &str = "vocab:activity_mode";
pub const ACTION_VOCAB_DEAL: &str = "vocab:deal";
pub const ACTION_VOCAB_HINT: &str = "vocab:hint";
pub const ACTION_VOCAB_GRADED: &str = "vocab:graded";
pub const ACTION_VOCAB_REJECT: &str = "vocab:reject";
pub const ACTION_VOCAB_NOOP: &str = "vocab:noop";

const VOCAB_PACK_TAG: &str = "standalone_vocab";

fn default_true() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DealRecord {
    turn_id: String,
    vocab_item_id: String,
    quiz_kind: VocabQuizKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lp_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    deal_mode: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    optional_practice: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    srs_update_eligible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    selection_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    consolidation_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    next_vocab_tail_cursor: Option<TailFairnessCursor>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    score_delta: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_input: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    normalized_input: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DecodedVocabDeal {
    pub vocab_item_id: String,
    pub lp_id: Option<String>,
    pub deal_mode: Option<String>,
    pub optional_practice: bool,
    pub selection_reason: Option<String>,
    pub consolidation_reason: Option<String>,
    pub next_vocab_tail_cursor: Option<TailFairnessCursor>,
}

#[derive(Debug, Clone)]
pub struct DecodedVocabGraded {
    pub turn_id: String,
    pub lp_id: String,
    pub evidence: VocabEvidenceKind,
    pub completed: bool,
    pub given_up: bool,
    pub abstained: bool,
    pub score_delta: u32,
}

pub const VOCAB_RECALL_SCORE_DELTA: u32 = 10;
pub const VOCAB_ASSISTED_SCORE_DELTA: u32 = 5;

pub fn vocab_graded_score_delta(
    evidence: VocabEvidenceKind,
    completed: bool,
    given_up: bool,
    abstained: bool,
    stored_delta: Option<u32>,
) -> u32 {
    if !completed || given_up || abstained {
        return 0;
    }
    if let Some(delta) = stored_delta {
        return delta;
    }
    match evidence {
        VocabEvidenceKind::VocabStandaloneRecall => VOCAB_RECALL_SCORE_DELTA,
        VocabEvidenceKind::VocabStandaloneAssisted => VOCAB_ASSISTED_SCORE_DELTA,
        VocabEvidenceKind::VocabStandaloneExposed
        | VocabEvidenceKind::VocabStandaloneError
        | VocabEvidenceKind::VocabStandaloneAbstain => 0,
    }
}

pub fn decode_vocab_deal(raw: &str) -> Option<DecodedVocabDeal> {
    let rec: DealRecord = serde_json::from_str(raw).ok()?;
    Some(DecodedVocabDeal {
        vocab_item_id: rec.vocab_item_id,
        lp_id: rec.lp_id,
        deal_mode: rec.deal_mode,
        optional_practice: rec.optional_practice,
        selection_reason: rec.selection_reason,
        consolidation_reason: rec.consolidation_reason,
        next_vocab_tail_cursor: rec.next_vocab_tail_cursor,
    })
}

pub fn decode_vocab_graded(raw: &str) -> Option<DecodedVocabGraded> {
    let rec: GradedRecord = serde_json::from_str(raw).ok()?;
    let score_delta = vocab_graded_score_delta(
        rec.evidence,
        rec.completed,
        rec.given_up,
        rec.abstained,
        rec.score_delta,
    );
    Some(DecodedVocabGraded {
        turn_id: rec.turn_id,
        lp_id: rec.lp_id,
        evidence: rec.evidence,
        completed: rec.completed,
        given_up: rec.given_up,
        abstained: rec.abstained,
        score_delta,
    })
}

pub fn replay_vocab_score(events: &[StoredEvent]) -> u64 {
    let mut score = 0u64;
    for ev in events_since_last_reset(events) {
        if let LearnerEventPayload::PreviewCommand {
            action, argument, ..
        } = &ev.payload
            && action == ACTION_VOCAB_GRADED
            && let Some(decoded) = argument.as_deref().and_then(decode_vocab_graded)
        {
            score = score.saturating_add(u64::from(decoded.score_delta));
        }
    }
    score
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RejectRecord {
    turn_id: String,
    confusable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    typed_input: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_input: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    normalized_input: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NoopTriedRecord {
    turn_id: String,
    raw_input: String,
    normalized_input: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabTriedAttempt {
    pub raw_input: String,
    pub normalized_input: String,
    pub dedup_key: String,
}

const MAX_VOCAB_TRIED_ATTEMPTS: usize = 5;

fn push_vocab_tried_dedup(
    list: &mut Vec<VocabTriedAttempt>,
    raw_input: String,
    normalized_input: String,
) {
    let raw_trimmed = raw_input.trim().to_owned();
    if raw_trimmed.is_empty() {
        return;
    }
    let norm_trimmed = normalized_input.trim().to_owned();
    let basis = if norm_trimmed.is_empty() {
        &raw_trimmed
    } else {
        &norm_trimmed
    };
    let hira = to_hiragana(basis);
    let dedup_key = if hira.is_empty() {
        basis.to_owned()
    } else {
        hira
    };
    if list.iter().any(|x| x.dedup_key == dedup_key) {
        return;
    }
    list.push(VocabTriedAttempt {
        raw_input: raw_trimmed,
        normalized_input: norm_trimmed,
        dedup_key,
    });
    if list.len() > MAX_VOCAB_TRIED_ATTEMPTS {
        let excess = list.len() - MAX_VOCAB_TRIED_ATTEMPTS;
        list.drain(..excess);
    }
}

#[derive(Debug, Clone)]
pub struct ActiveRpcVocabTurn {
    pub turn_id: String,
    pub vocab_item_id: String,
    pub quiz_kind: VocabQuizKind,
    pub deal_mode: Option<String>,
    pub optional_practice: bool,
    pub srs_update_eligible: bool,
    pub hints_used: u32,
    pub hint_cues: Vec<String>,
    pub had_error: bool,
    pub primary_recorded: bool,
    pub tried_attempts: Vec<VocabTriedAttempt>,
}

#[derive(Debug, Default, Clone)]
pub struct VocabSessionState {
    pub activity_mode: StudyActivityMode,
    pub activity_mode_explicit: bool,
    pub sentence_served_in_session: u64,
    pub vocab_served_in_session: u64,
    pub total_deals_in_session: u64,
    pub sentences_since_last_vocab: u64,
    pub active: Option<ActiveRpcVocabTurn>,
    pub last_deal_was_vocab: bool,
    pub turns: BTreeMap<String, (String, bool)>,
    pub last_vocab_turn_by_lp: BTreeMap<String, u64>,
    pub last_vocab_turn_by_item: BTreeMap<String, u64>,
}

#[derive(Debug, Default, Clone)]
pub struct VocabReplayAccumulator {
    pub sessions: BTreeMap<String, VocabSessionState>,
    pub last_vocab_dealt_ms_by_lp: BTreeMap<String, i64>,
    pub last_vocab_dealt_ms_by_item: BTreeMap<String, i64>,
    pub profile_completed_count: u64,
    pub profile_unaided_count: u64,
}

impl VocabReplayAccumulator {
    pub fn apply_event(&mut self, ev: &StoredEvent, catalog: Option<&VocabCatalog>) {
        let empty = BTreeMap::new();
        self.apply_event_with_aliases(ev, catalog, &empty);
    }

    pub fn apply_event_with_aliases(
        &mut self,
        ev: &StoredEvent,
        catalog: Option<&VocabCatalog>,
        aliases: &BTreeMap<String, String>,
    ) {
        let sid = ev.session_id.as_str();
        match &ev.payload {
            LearnerEventPayload::PromptAssigned { .. } => {
                let sess = self.sessions.entry(ev.session_id.clone()).or_default();
                sess.sentence_served_in_session += 1;
                sess.total_deals_in_session += 1;
                sess.sentences_since_last_vocab += 1;
                sess.last_deal_was_vocab = false;
                if let Some(active) = sess.active.take()
                    && let Some(entry) = sess.turns.get_mut(&active.turn_id)
                {
                    entry.1 = true;
                }
            }
            LearnerEventPayload::PreviewCommand {
                action, argument, ..
            } => match action.as_str() {
                ACTION_ACTIVITY_MODE => {
                    if let Some(mode) = argument.as_deref().and_then(parse_activity_mode) {
                        let sess = self.sessions.entry(ev.session_id.clone()).or_default();
                        sess.activity_mode = mode;
                        sess.activity_mode_explicit = true;
                    }
                }
                ACTION_VOCAB_DEAL => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<DealRecord>(s).ok())
                    {
                        let resolved_lp_id = rec
                            .lp_id
                            .clone()
                            .or_else(|| {
                                catalog.and_then(|cat| {
                                    VocabItemId::new(&rec.vocab_item_id)
                                        .ok()
                                        .and_then(|id| cat.find(&id))
                                        .map(|spec| spec.lp_id.as_str().to_owned())
                                })
                            })
                            .map(|lp| aliases.get(&lp).cloned().unwrap_or(lp));
                        self.last_vocab_dealt_ms_by_item
                            .entry(rec.vocab_item_id.clone())
                            .and_modify(|prev| {
                                if ev.server_timestamp_ms > *prev {
                                    *prev = ev.server_timestamp_ms;
                                }
                            })
                            .or_insert(ev.server_timestamp_ms);
                        if let Some(ref lp_id) = resolved_lp_id {
                            self.last_vocab_dealt_ms_by_lp
                                .entry(lp_id.clone())
                                .and_modify(|prev| {
                                    if ev.server_timestamp_ms > *prev {
                                        *prev = ev.server_timestamp_ms;
                                    }
                                })
                                .or_insert(ev.server_timestamp_ms);
                        }
                        let sess = self.sessions.entry(ev.session_id.clone()).or_default();
                        sess.vocab_served_in_session += 1;
                        sess.total_deals_in_session += 1;
                        sess.sentences_since_last_vocab = 0;
                        sess.last_deal_was_vocab = true;
                        sess.last_vocab_turn_by_item
                            .insert(rec.vocab_item_id.clone(), sess.total_deals_in_session);
                        if let Some(lp_id) = resolved_lp_id {
                            sess.last_vocab_turn_by_lp
                                .insert(lp_id, sess.total_deals_in_session);
                        }
                        sess.turns
                            .insert(rec.turn_id.clone(), (rec.vocab_item_id.clone(), false));
                        sess.active = Some(ActiveRpcVocabTurn {
                            turn_id: rec.turn_id,
                            vocab_item_id: rec.vocab_item_id,
                            quiz_kind: rec.quiz_kind,
                            deal_mode: rec.deal_mode,
                            optional_practice: rec.optional_practice,
                            srs_update_eligible: rec.srs_update_eligible,
                            hints_used: 0,
                            hint_cues: Vec::new(),
                            had_error: false,
                            primary_recorded: false,
                            tried_attempts: Vec::new(),
                        });
                    }
                }
                ACTION_VOCAB_HINT => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<HintRecord>(s).ok())
                        && let Some(sess) = self.sessions.get_mut(sid)
                        && let Some(active) = sess.active.as_mut()
                        && active.turn_id == rec.turn_id
                    {
                        active.hints_used += 1;
                        active.hint_cues.push(rec.cue);
                    }
                }
                ACTION_VOCAB_NOOP => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<NoopTriedRecord>(s).ok())
                        && let Some(sess) = self.sessions.get_mut(sid)
                        && let Some(active) = sess.active.as_mut()
                        && active.turn_id == rec.turn_id
                    {
                        push_vocab_tried_dedup(
                            &mut active.tried_attempts,
                            rec.raw_input,
                            rec.normalized_input,
                        );
                    }
                }
                ACTION_VOCAB_REJECT => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<RejectRecord>(s).ok())
                        && let Some(sess) = self.sessions.get_mut(sid)
                        && let Some(active) = sess.active.as_mut()
                        && active.turn_id == rec.turn_id
                    {
                        let _ = rec.confusable;
                        active.had_error = true;
                        if let Some(raw) = rec.raw_input {
                            let norm = rec.normalized_input.unwrap_or_else(|| raw.clone());
                            push_vocab_tried_dedup(&mut active.tried_attempts, raw, norm);
                        }
                    }
                }
                ACTION_VOCAB_GRADED => {
                    if let Some(rec) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<GradedRecord>(s).ok())
                    {
                        match rec.evidence {
                            VocabEvidenceKind::VocabStandaloneRecall => {
                                self.profile_completed_count += 1;
                                self.profile_unaided_count += 1;
                            }
                            VocabEvidenceKind::VocabStandaloneAssisted => {
                                self.profile_completed_count += 1;
                            }
                            VocabEvidenceKind::VocabStandaloneError
                            | VocabEvidenceKind::VocabStandaloneExposed
                            | VocabEvidenceKind::VocabStandaloneAbstain => {}
                        }
                        if let Some(sess) = self.sessions.get_mut(sid)
                            && let Some(active) = sess.active.as_mut()
                            && active.turn_id == rec.turn_id
                        {
                            active.primary_recorded = true;
                            if rec.evidence == VocabEvidenceKind::VocabStandaloneError
                                || !rec.completed
                            {
                                active.had_error = true;
                                if let Some(raw) = rec.raw_input {
                                    let norm = rec.normalized_input.unwrap_or_else(|| raw.clone());
                                    push_vocab_tried_dedup(&mut active.tried_attempts, raw, norm);
                                }
                            }
                            if rec.completed {
                                if let Some(entry) = sess.turns.get_mut(&rec.turn_id) {
                                    entry.1 = true;
                                }
                                sess.active = None;
                            }
                        }
                    }
                }
                PLACEMENT_ACTION_STARTED => {
                    if let Some(sess) = self.sessions.get_mut(sid) {
                        if let Some(active) = sess.active.take()
                            && let Some(entry) = sess.turns.get_mut(&active.turn_id)
                        {
                            entry.1 = true;
                        }
                        sess.last_deal_was_vocab = false;
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    pub fn to_replayed_vocab_state(&self, session_id: &str) -> ReplayedVocabState {
        let sess = self.sessions.get(session_id).cloned().unwrap_or_default();
        ReplayedVocabState {
            activity_mode: sess.activity_mode,
            vocab_served_in_session: sess.vocab_served_in_session,
            sentences_since_last_vocab: sess.sentences_since_last_vocab,
            active: sess.active,
            last_deal_was_vocab: sess.last_deal_was_vocab,
            profile_completed_count: self.profile_completed_count,
            profile_unaided_count: self.profile_unaided_count,
        }
    }
}

#[derive(Debug, Default)]
pub struct ReplayedVocabState {
    pub activity_mode: StudyActivityMode,
    pub vocab_served_in_session: u64,
    pub sentences_since_last_vocab: u64,
    pub active: Option<ActiveRpcVocabTurn>,
    pub last_deal_was_vocab: bool,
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
    replay_vocab_state_with_catalog(events, session_id, None)
}

pub fn replay_vocab_state_with_catalog(
    events: &[StoredEvent],
    session_id: &str,
    catalog: Option<&VocabCatalog>,
) -> ReplayedVocabState {
    let mut acc = VocabReplayAccumulator::default();
    for ev in events_since_last_reset(events) {
        acc.apply_event(ev, catalog);
    }
    acc.to_replayed_vocab_state(session_id)
}

pub fn replay_vocab_into_dual_ingestor<S: Scheduler + ?Sized>(
    events: &[StoredEvent],
    scheduler: &S,
    dual: &mut DualTrackIngestor,
) {
    let mut first_seen = BTreeMap::new();
    let mut delayed = BTreeMap::new();
    replay_vocab_into_dual_ingestor_with_meta(
        events,
        scheduler,
        dual,
        &mut first_seen,
        &mut delayed,
    );
}

pub fn replay_vocab_into_dual_ingestor_with_meta<S: Scheduler + ?Sized>(
    events: &[StoredEvent],
    scheduler: &S,
    dual: &mut DualTrackIngestor,
    vocab_first_seen_ms: &mut BTreeMap<String, i64>,
    delayed_recalls_by_lp: &mut BTreeMap<String, u32>,
) -> Option<Rating> {
    let empty = BTreeMap::new();
    replay_vocab_into_dual_ingestor_with_meta_and_aliases(
        events,
        scheduler,
        dual,
        vocab_first_seen_ms,
        delayed_recalls_by_lp,
        &empty,
    )
}

pub fn replay_vocab_into_dual_ingestor_with_meta_and_aliases<S: Scheduler + ?Sized>(
    events: &[StoredEvent],
    scheduler: &S,
    dual: &mut DualTrackIngestor,
    vocab_first_seen_ms: &mut BTreeMap<String, i64>,
    delayed_recalls_by_lp: &mut BTreeMap<String, u32>,
    aliases: &BTreeMap<String, String>,
) -> Option<Rating> {
    let mut last_rating = None;
    for ev in events_since_last_reset(events) {
        if let LearnerEventPayload::PreviewCommand {
            action, argument, ..
        } = &ev.payload
            && action == ACTION_VOCAB_GRADED
            && let Some(rec) = argument
                .as_deref()
                .and_then(|s| serde_json::from_str::<GradedRecord>(s).ok())
        {
            let lp_id = aliases.get(&rec.lp_id).cloned().unwrap_or(rec.lp_id);
            let sched_ev = VocabEvidenceEvent {
                opportunity_id: format!("{}:{}", ev.session_id, rec.turn_id),
                lp_id: lp_id.clone(),
                kind: rec.evidence,
                tick: ScheduleClockTick::from_millis_floor(ev.server_timestamp_ms),
            };
            if let Ok(VocabIngestionOutcome::Updated {
                rating,
                elapsed_days,
                ..
            }) = dual.ingest_vocab(scheduler, &sched_ev)
            {
                last_rating = Some(rating);
                vocab_first_seen_ms
                    .entry(lp_id.clone())
                    .or_insert(ev.server_timestamp_ms);
                if rating == Rating::Good && elapsed_days >= 1.0 {
                    let count = delayed_recalls_by_lp.entry(lp_id).or_insert(0);
                    *count = count.saturating_add(1);
                }
            }
        }
    }
    last_rating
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
            let has_vocab = !vocab_catalog.eligible_items().is_empty();
            if sentence_catalog_empty {
                has_vocab
            } else {
                has_vocab && !state.last_deal_was_vocab && state.sentences_since_last_vocab >= 1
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

pub fn current_vocab_credit_bps(active: &ActiveRpcVocabTurn) -> u16 {
    if active.hints_used > 0 || active.had_error {
        ASSISTED_PARTIAL_CREDIT_BPS
    } else {
        FULL_ONE_SHOT_CREDIT_BPS
    }
}

pub fn vocab_cues(spec: &VocabItemSpec) -> Vec<String> {
    let mut cues = spec.hint_cues.clone();
    if spec.fixture_kind == FixtureKind::SymbolicFixture {
        return cues;
    }
    let Some(reading) = canonical_vocab_reading(spec) else {
        return cues;
    };
    let mut chars = reading.chars();
    let Some(first) = chars.next() else {
        return cues;
    };
    let len = 1 + chars.count();
    let same_len = spec.accepted_readings.is_empty()
        || spec
            .accepted_readings
            .iter()
            .all(|r| r.trim().chars().count() == len);
    let generated = if len >= 3 {
        if same_len {
            Some(format!("Starts with {first}___, {len} kana in all."))
        } else {
            Some(format!("Starts with {first}___."))
        }
    } else if same_len {
        Some(format!("It's {len} kana long."))
    } else if len >= 2 {
        Some(format!("Starts with {first}___."))
    } else {
        None
    };
    if let Some(cue) = generated
        && !cues.contains(&cue)
    {
        cues.push(cue);
    }
    cues
}

pub fn build_pre_close_vocab_prompt_json(
    turn_id: &str,
    spec: &VocabItemSpec,
    hints_used: u32,
    hint_cues: &[String],
) -> Value {
    let all_cues = vocab_cues(spec);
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
        "hints_available": all_cues.len(),
        "hints_exhausted": (hints_used as usize) >= all_cues.len(),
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
    is_symbolic: bool,
) -> EngineOutput {
    let eligible = catalog.eligible_items();
    if eligible.is_empty() {
        return handle_vocab_next_empty(
            edition,
            session_id,
            session_exists,
            session_mode,
            activity_mode,
            next_session_rev,
            is_symbolic,
        );
    }

    let idx = (seed.wrapping_add(state.vocab_served_in_session) % (eligible.len() as u64)) as usize;
    handle_vocab_next_spec(
        eligible[idx],
        edition,
        session_id,
        session_exists,
        session_mode,
        activity_mode,
        state,
        next_session_rev,
        None,
        false,
        true,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn handle_vocab_next_empty(
    edition: &str,
    session_id: &str,
    session_exists: bool,
    session_mode: SessionMode,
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
    events.push(preview_ev(session_id, ACTION_VOCAB_NOOP, None));
    let view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "mode": session_mode,
        "activity_mode": activity_mode,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "status": "no_approved_content",
        "feedback_code": FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS,
        "content_edition": edition,
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
        "prompt": null,
    });
    EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle_vocab_next_spec(
    spec: &VocabItemSpec,
    edition: &str,
    session_id: &str,
    session_exists: bool,
    session_mode: SessionMode,
    activity_mode: StudyActivityMode,
    state: &ReplayedVocabState,
    next_session_rev: u64,
    deal_mode: Option<&str>,
    optional_practice: bool,
    srs_update_eligible: bool,
    selection_reason: Option<&str>,
    consolidation_reason: Option<&str>,
) -> EngineOutput {
    handle_vocab_next_spec_with_tail_cursor(
        spec,
        edition,
        session_id,
        session_exists,
        session_mode,
        activity_mode,
        state,
        next_session_rev,
        deal_mode,
        optional_practice,
        srs_update_eligible,
        selection_reason,
        consolidation_reason,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn handle_vocab_next_spec_with_tail_cursor(
    spec: &VocabItemSpec,
    edition: &str,
    session_id: &str,
    session_exists: bool,
    session_mode: SessionMode,
    activity_mode: StudyActivityMode,
    state: &ReplayedVocabState,
    next_session_rev: u64,
    deal_mode: Option<&str>,
    optional_practice: bool,
    srs_update_eligible: bool,
    selection_reason: Option<&str>,
    consolidation_reason: Option<&str>,
    next_vocab_tail_cursor: Option<TailFairnessCursor>,
) -> EngineOutput {
    handle_vocab_next_spec_for_served_count(
        spec,
        edition,
        session_id,
        session_exists,
        session_mode,
        activity_mode,
        state.vocab_served_in_session,
        next_session_rev,
        deal_mode,
        optional_practice,
        srs_update_eligible,
        selection_reason,
        consolidation_reason,
        next_vocab_tail_cursor,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_vocab_next_spec_for_served_count(
    spec: &VocabItemSpec,
    edition: &str,
    session_id: &str,
    session_exists: bool,
    session_mode: SessionMode,
    activity_mode: StudyActivityMode,
    vocab_served_in_session: u64,
    next_session_rev: u64,
    deal_mode: Option<&str>,
    optional_practice: bool,
    srs_update_eligible: bool,
    selection_reason: Option<&str>,
    consolidation_reason: Option<&str>,
    next_vocab_tail_cursor: Option<TailFairnessCursor>,
) -> EngineOutput {
    let mut events = Vec::new();
    if !session_exists {
        events.push(LearnerEventPayload::SessionStarted {
            session_id: session_id.to_owned(),
            content_edition: edition.to_owned(),
        });
    }
    let turn_id = format!("vturn_{}", vocab_served_in_session + 1);
    let rec = DealRecord {
        turn_id: turn_id.clone(),
        vocab_item_id: spec.vocab_item_id.as_str().to_owned(),
        quiz_kind: spec.quiz_kind,
        lp_id: Some(spec.lp_id.as_str().to_owned()),
        deal_mode: deal_mode.map(ToOwned::to_owned),
        optional_practice,
        srs_update_eligible,
        selection_reason: selection_reason.map(ToOwned::to_owned),
        consolidation_reason: consolidation_reason.map(ToOwned::to_owned),
        next_vocab_tail_cursor,
    };
    events.push(preview_ev(
        session_id,
        ACTION_VOCAB_DEAL,
        serde_json::to_string(&rec).ok(),
    ));
    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
    let prompt_obj = build_pre_close_vocab_prompt_json(&turn_id, spec, 0, &[]);
    let mut view = json!({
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
    if let Some(map) = view.as_object_mut() {
        if let Some(dm) = deal_mode {
            map.insert("deal_mode".to_owned(), json!(dm));
        }
        if optional_practice {
            map.insert("optional_practice".to_owned(), json!(true));
        }
        if optional_practice || !srs_update_eligible {
            map.insert("srs_update_eligible".to_owned(), json!(srs_update_eligible));
        }
    }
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
    record_tried: bool,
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
            "score_delta": 0,
            "symbolic_fixture": is_symbolic,
            "rubric_points": 0,
        });
        return Ok(EngineOutput {
            content_edition: edition.to_owned(),
            events,
            view,
        });
    }

    if !is_symbolic && converter.is_some() && candidate.chars().any(|c| c.is_ascii_alphabetic()) {
        let arg = record_tried.then(|| {
            serde_json::to_string(&NoopTriedRecord {
                turn_id: active.turn_id.clone(),
                raw_input: trimmed.to_owned(),
                normalized_input: candidate.clone(),
            })
            .ok()
        });
        let events = vec![preview_ev(session_id, ACTION_VOCAB_NOOP, arg.flatten())];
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
            "feedback_code": "unfinished",
            "typed": candidate,
            "placed_fragments": [],
            "collapsed_partial": "___",
            "more_needed": true,
            "ready_to_submit": false,
            "score_delta": 0,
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
            let evidence = if !active.srs_update_eligible {
                VocabEvidenceKind::VocabStandaloneExposed
            } else if assisted {
                VocabEvidenceKind::VocabStandaloneAssisted
            } else {
                VocabEvidenceKind::VocabStandaloneRecall
            };
            let feedback_code = if assisted {
                FEEDBACK_VOCAB_ASSISTED_COMPLETE
            } else {
                FEEDBACK_VOCAB_RECALL_CORRECT
            };
            let score_delta = if assisted {
                VOCAB_ASSISTED_SCORE_DELTA
            } else {
                VOCAB_RECALL_SCORE_DELTA
            };
            let rec = GradedRecord {
                turn_id: active.turn_id.clone(),
                lp_id: spec.lp_id.as_str().to_owned(),
                evidence,
                completed: true,
                given_up: false,
                abstained: false,
                score_delta: Some(score_delta),
                raw_input: None,
                normalized_input: None,
            };
            let events = vec![preview_ev(
                session_id,
                ACTION_VOCAB_GRADED,
                serde_json::to_string(&rec).ok(),
            )];
            let mut view = json!({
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
                "score_delta": score_delta,
                "evidence_channel": EvidenceChannel::VocabStandalone,
                "closure_evidence": [{
                    "lp_id": spec.lp_id.as_str(),
                    "kind": evidence,
                    "channel": EvidenceChannel::VocabStandalone,
                    "label": spec.canonical_display,
                }],
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            if let Some(map) = view.as_object_mut() {
                if let Some(ruby) = vocab_answer_ruby(spec, is_symbolic) {
                    map.insert("placed_fragments_ruby".to_owned(), json!([ruby.clone()]));
                    map.insert("answer_ruby".to_owned(), json!(ruby));
                }
                if !is_symbolic {
                    map.insert(
                        "answer_glosses".to_owned(),
                        json!(vocab_answer_glosses(spec)),
                    );
                }
                if active.optional_practice {
                    map.insert("optional_practice".to_owned(), json!(true));
                }
                if active.optional_practice || !active.srs_update_eligible {
                    map.insert(
                        "srs_update_eligible".to_owned(),
                        json!(active.srs_update_eligible),
                    );
                }
            }
            Ok(EngineOutput {
                content_edition: edition.to_owned(),
                events,
                view,
            })
        }
        VocabGradeOutcome::LoneFragment => {
            let arg = record_tried.then(|| {
                serde_json::to_string(&NoopTriedRecord {
                    turn_id: active.turn_id.clone(),
                    raw_input: trimmed.to_owned(),
                    normalized_input: candidate.clone(),
                })
                .ok()
            });
            let events = vec![preview_ev(session_id, ACTION_VOCAB_NOOP, arg.flatten())];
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
                "score_delta": 0,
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
                let evidence = if !active.srs_update_eligible {
                    VocabEvidenceKind::VocabStandaloneExposed
                } else {
                    VocabEvidenceKind::VocabStandaloneError
                };
                events.push(preview_ev(
                    session_id,
                    ACTION_VOCAB_GRADED,
                    serde_json::to_string(&GradedRecord {
                        turn_id: active.turn_id.clone(),
                        lp_id: spec.lp_id.as_str().to_owned(),
                        evidence,
                        completed: false,
                        given_up: false,
                        abstained: false,
                        score_delta: None,
                        raw_input: record_tried.then(|| trimmed.to_owned()),
                        normalized_input: record_tried.then(|| candidate.clone()),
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
                        typed_input: (!trimmed.is_empty()).then(|| trimmed.to_owned()),
                        raw_input: record_tried.then(|| trimmed.to_owned()),
                        normalized_input: record_tried.then(|| candidate.clone()),
                    })
                    .ok(),
                ));
            }
            let feedback_code = if is_confusable {
                FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS
            } else {
                FEEDBACK_VOCAB_RECALL_ERROR
            };
            let mut view = json!({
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
                "score_delta": 0,
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            if let Some(map) = view.as_object_mut() {
                if active.optional_practice {
                    map.insert("optional_practice".to_owned(), json!(true));
                }
                if active.optional_practice || !active.srs_update_eligible {
                    map.insert(
                        "srs_update_eligible".to_owned(),
                        json!(active.srs_update_eligible),
                    );
                }
            }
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
    let all_cues = vocab_cues(spec);
    let next_cue = all_cues.iter().find(|c| !active.hint_cues.contains(c));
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
        "hints_available": all_cues.len(),
        "hints_exhausted": (hint_level as usize) >= all_cues.len(),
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
        score_delta: Some(0),
        raw_input: None,
        normalized_input: None,
    };
    let events = vec![preview_ev(
        session_id,
        ACTION_VOCAB_GRADED,
        serde_json::to_string(&rec).ok(),
    )];
    let tried_attempts_raw: Vec<String> = active
        .tried_attempts
        .iter()
        .map(|t| t.raw_input.clone())
        .collect();
    let vocab_targets: Vec<String> = spec
        .accepted_readings
        .iter()
        .chain(spec.accepted_surfaces.iter())
        .map(|s| to_hiragana(s))
        .filter(|h| !h.is_empty())
        .collect();
    let attempt_diffs: Vec<_> = active
        .tried_attempts
        .iter()
        .map(|t| {
            let norm_hira = to_hiragana(&t.normalized_input);
            diff_attempt_against_paths(&t.raw_input, &norm_hira, &vocab_targets)
        })
        .collect();
    let mut view = json!({
        "session_id": session_id,
        "session_rev": next_session_rev,
        "turn_id": active.turn_id,
        "activity_mode": activity_mode,
        "activity_channel": EvidenceChannel::VocabStandalone,
        "vocab_quiz_kind": active.quiz_kind,
        "given_up": true,
        "status": "given_up",
        "feedback_code": "ATTEMPT_GIVEN_UP",
        "score_delta": 0,
        "accepted_answer": spec.canonical_display,
        "tried_attempts": tried_attempts_raw,
        "attempt_diffs": attempt_diffs,
        "closure_evidence": [{
            "lp_id": spec.lp_id.as_str(),
            "kind": VocabEvidenceKind::VocabStandaloneExposed,
            "channel": EvidenceChannel::VocabStandalone,
            "label": spec.canonical_display,
        }],
        "symbolic_fixture": is_symbolic,
        "rubric_points": 0,
    });
    if let Some(map) = view.as_object_mut() {
        if let Some(ruby) = vocab_answer_ruby(spec, is_symbolic) {
            map.insert("answer_ruby".to_owned(), json!(ruby));
        }
        if !is_symbolic {
            map.insert(
                "answer_glosses".to_owned(),
                json!(vocab_answer_glosses(spec)),
            );
        }
    }
    Ok(EngineOutput {
        content_edition: edition.to_owned(),
        events,
        view,
    })
}

pub(crate) fn canonical_vocab_reading(spec: &VocabItemSpec) -> Option<&str> {
    spec.canonical_reading
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .or_else(|| {
            (spec.accepted_readings.len() == 1)
                .then(|| spec.accepted_readings[0].trim())
                .filter(|r| !r.is_empty())
        })
}

pub(crate) fn vocab_answer_glosses(spec: &VocabItemSpec) -> Vec<AnswerGlossPart> {
    let reading = canonical_vocab_reading(spec)
        .filter(|r| *r != spec.canonical_display)
        .map(ToOwned::to_owned);
    let gloss = (!spec.prompt_token.trim().is_empty()).then(|| spec.prompt_token.clone());
    vec![AnswerGlossPart {
        surface: spec.canonical_display.clone(),
        reading,
        gloss,
        form_glosses: Vec::new(),
    }]
}

pub(crate) fn vocab_answer_ruby(
    spec: &VocabItemSpec,
    is_symbolic: bool,
) -> Option<Vec<RubySegment>> {
    if is_symbolic {
        return None;
    }
    if !spec.canonical_display.chars().any(is_kanji_for_ruby) {
        return Some(vec![RubySegment {
            text: spec.canonical_display.clone(),
            reading: None,
        }]);
    }
    canonical_vocab_reading(spec)
        .map(|reading| split_ruby_segments(&spec.canonical_display, reading))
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
                score_delta: Some(0),
                raw_input: None,
                normalized_input: None,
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
