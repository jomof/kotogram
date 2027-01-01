use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{EvidenceChannel, StudyActivityMode};
use kg_core::symbolic_vocab_catalog;
use kg_schedule::{
    ClockTick as ScheduleClockTick, DEFAULT_DESIRED_RETENTION, DualTrackIngestor, EvidenceEvent,
    EvidenceIngestor, EvidenceKind as ScheduleEvidenceKind, Fsrs7, IngestionOutcome, LevelLpInput,
    LevelProgress, MasteryConfig, MasteryObservation, MasteryState, Scheduler, StabilitySnapshot,
    compute_level_progress,
};
use kg_store::{
    EvidenceKind, LearnerEventPayload, LpEvidenceRecord, ProfileProjection, SessionProjection,
    StoredEvent,
};
use serde_json::{Value, json};
use thiserror::Error;
use uuid::Uuid;

use crate::protocol::{
    ClientCapabilities, ClientGradingMode, FeedbackKind, FlushBatchAction, SessionMode,
};
use crate::vocab_rpc::{
    build_pre_close_vocab_prompt_json, current_vocab_credit_bps, handle_set_activity_mode,
    handle_vocab_feedback, handle_vocab_give_up, handle_vocab_hint, handle_vocab_input,
    handle_vocab_next, replay_vocab_into_dual_ingestor, replay_vocab_score, replay_vocab_state,
    should_deal_vocab,
};

pub(crate) const CORE_BOOST_DAILY_NEW_ACTION: &str = "core:boost_daily_new";
pub(crate) const MS_PER_DAY_UTC: i64 = 86_400_000;
const SYMBOLIC_DEFAULT_DAILY_NEW_CAP: u32 = 5;

pub(crate) fn encode_boost_daily_new_arg(day_bucket: i64, delta: u32) -> String {
    format!("{day_bucket}:{delta}")
}

pub(crate) fn encode_boost_daily_new_arg_with_floor(
    day_bucket: i64,
    delta: u32,
    floor_cap: u32,
) -> String {
    format!("{day_bucket}:{delta}:{floor_cap}")
}

pub(crate) fn decode_boost_daily_new_arg(raw: &str) -> Option<(i64, u32)> {
    let (day, delta, _) = decode_boost_daily_new_arg_with_floor(raw)?;
    Some((day, delta))
}

pub(crate) fn decode_boost_daily_new_arg_with_floor(raw: &str) -> Option<(i64, u32, Option<u32>)> {
    let mut parts = raw.split(':');
    let day = parts.next()?.parse::<i64>().ok()?;
    let delta = parts.next()?.parse::<u32>().ok()?;
    let floor = match parts.next() {
        Some(raw_floor) => Some(raw_floor.parse::<u32>().ok()?),
        None => None,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((day, delta, floor))
}

/// Errors produced by a [`SessionEngine`] during pure state evaluation.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no active prompt in session '{session_id}'; call session.next first")]
    NoActivePrompt { session_id: String },

    #[error("invalid engine input: {0}")]
    InvalidInput(String),
}

/// Pure reducer command dispatched by `kg-rpc` into a [`SessionEngine`].
#[derive(Debug, Clone)]
pub enum EngineCommand {
    SessionNext {
        session_id: String,
        mode: SessionMode,
        activity_override: Option<StudyActivityMode>,
    },
    SessionSetActivityMode {
        session_id: String,
        activity_mode: StudyActivityMode,
    },
    AttemptApply {
        session_id: String,
        input: String,
    },
    AttemptSubmit {
        session_id: String,
        input: Option<String>,
    },
    SessionHint {
        session_id: String,
    },
    SessionGiveUp {
        session_id: String,
        move_on: bool,
    },
    FeedbackSubmit {
        session_id: String,
        turn_id: Option<String>,
        prompt_id: Option<String>,
        kind: FeedbackKind,
        note: Option<String>,
    },
    ProfileBoostDailyNew {
        session_id: String,
        delta: u32,
    },
    PlacementStart {
        session_id: String,
        confirm_rerun: bool,
    },
    PlacementDismissOffer {
        session_id: String,
    },
    PlacementExit {
        session_id: String,
    },
    SessionPrefetchBatch {
        session_id: String,
        count: u32,
        after_batch_id: Option<String>,
    },
    SessionFlushBatch {
        session_id: String,
        actions: Vec<FlushBatchAction>,
    },
}

/// Deterministic reducer output: events to commit + client-safe view payload.
#[derive(Debug, Clone)]
pub struct EngineOutput {
    pub content_edition: String,
    pub events: Vec<LearnerEventPayload>,
    /// Client-facing view JSON (MUST NEVER include answer keys, holdouts, or pre-close structure).
    pub view: Value,
}

/// Abstraction over Kotogram's deterministic reducer so `kg-rpc` stays decoupled from
/// curriculum/grading internals while enforcing storage and protocol invariants.
pub trait SessionEngine: Send + Sync {
    fn content_edition(&self) -> &str;

    fn evaluate(
        &self,
        projection: &ProfileProjection,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError>;

    /// Evaluate with the snapshot-consistent append-only event history matching `projection`
    /// and the client command's `request_id`. Engines that reconstruct per-attempt or
    /// scheduler state override this; the default delegates to [`Self::evaluate`].
    fn evaluate_with_events(
        &self,
        projection: &ProfileProjection,
        _events: &[StoredEvent],
        _request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate(projection, cmd, next_session_rev, server_timestamp_ms)
    }

    fn build_resume_view(
        &self,
        projection: &ProfileProjection,
        session_id: &str,
        current_session_rev: u64,
    ) -> Value;

    fn build_resume_view_with_events(
        &self,
        projection: &ProfileProjection,
        _events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        self.build_resume_view(projection, session_id, current_session_rev)
    }

    fn build_resume_view_with_events_at(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
        _server_timestamp_ms: i64,
    ) -> Value {
        self.build_resume_view_with_events(projection, events, session_id, current_session_rev)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_resume_view_with_capabilities(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
        server_timestamp_ms: i64,
        client_capabilities: Option<&ClientCapabilities>,
        strict_server: bool,
    ) -> Value {
        let _ = (client_capabilities, strict_server);
        let mut view = self.build_resume_view_with_events_at(
            projection,
            events,
            session_id,
            current_session_rev,
            server_timestamp_ms,
        );
        if let Some(map) = view.as_object_mut() {
            map.insert(
                "client_grading".to_owned(),
                json!(ClientGradingMode::StrictServer),
            );
            map.insert("batch_capable".to_owned(), json!(false));
        }
        view
    }

    fn build_profile_summary(&self, projection: &ProfileProjection) -> Value;

    fn build_profile_summary_with_events(
        &self,
        projection: &ProfileProjection,
        _events: &[StoredEvent],
        _server_timestamp_ms: i64,
    ) -> Value {
        self.build_profile_summary(projection)
    }

    /// Build the admin-only SRS inspector payload (`None` if unsupported by this engine).
    fn build_admin_srs_inspector(
        &self,
        _projection: &ProfileProjection,
        _events: &[StoredEvent],
        _session_id: &str,
        _server_timestamp_ms: i64,
    ) -> Option<Value> {
        None
    }
}

/// Return the slice of stored events strictly after the most recent `ProfileReset`.
pub(crate) fn events_since_last_reset(events: &[StoredEvent]) -> &[StoredEvent] {
    match events
        .iter()
        .rposition(|ev| matches!(ev.payload, LearnerEventPayload::ProfileReset { .. }))
    {
        Some(idx) => &events[idx + 1..],
        None => events,
    }
}

/// Format an opaque, session-local turn identifier (contains zero prompt/LP/slot info).
pub(crate) fn format_turn_id(turn_number: u64) -> String {
    format!("turn_{turn_number}")
}

/// Technical symbolic fixture prompt (ZERO Japanese prose, `rubric_points = 0`).
struct SymbolicPrompt {
    prompt_id: &'static str,
    cue_code: &'static str,
    slots: &'static [(&'static str, &'static str, &'static str)], // (slot_id, lp_id, expected_token)
}

const SYMBOLIC_PROMPTS: &[SymbolicPrompt] = &[
    SymbolicPrompt {
        prompt_id: "sym_prompt_001",
        cue_code: "SYMBOLIC_CUE_001",
        slots: &[
            ("slot_a", "lp:sym_a", "tok_a"),
            ("slot_b", "lp:sym_b", "tok_b"),
        ],
    },
    SymbolicPrompt {
        prompt_id: "sym_prompt_002",
        cue_code: "SYMBOLIC_CUE_002",
        slots: &[
            ("slot_c", "lp:sym_c", "tok_c"),
            ("slot_d", "lp:sym_d", "tok_d"),
        ],
    },
];

#[derive(Default)]
struct SymbolicSessionHistory {
    turn_count: u64,
    /// Maps opaque `turn_id` -> `(internal_prompt_id, closed)`.
    turns: BTreeMap<String, (String, bool)>,
    active_turn_id: Option<String>,
    active_evidence: Vec<LpEvidenceRecord>,
}

impl SymbolicSessionHistory {
    fn from_events(events: &[StoredEvent], session_id: &str) -> Self {
        let mut hist = Self::default();
        for ev in events_since_last_reset(events) {
            if ev.session_id != session_id {
                continue;
            }
            match &ev.payload {
                LearnerEventPayload::PromptAssigned { prompt_id, .. } => {
                    hist.turn_count += 1;
                    let tid = format_turn_id(hist.turn_count);
                    hist.turns.insert(tid.clone(), (prompt_id.clone(), false));
                    hist.active_turn_id = Some(tid);
                    hist.active_evidence.clear();
                }
                LearnerEventPayload::AttemptApplied { evidence, .. } => {
                    hist.active_evidence.extend(evidence.iter().cloned());
                }
                LearnerEventPayload::AttemptSubmitted {
                    completed,
                    evidence,
                    ..
                } => {
                    hist.active_evidence.extend(evidence.iter().cloned());
                    if *completed {
                        if let Some(tid) = hist.active_turn_id.take()
                            && let Some(entry) = hist.turns.get_mut(&tid)
                        {
                            entry.1 = true;
                        }
                        hist.active_evidence.clear();
                    }
                }
                LearnerEventPayload::PromptGivenUp { evidence, .. } => {
                    hist.active_evidence.extend(evidence.iter().cloned());
                    if let Some(tid) = hist.active_turn_id.take()
                        && let Some(entry) = hist.turns.get_mut(&tid)
                    {
                        entry.1 = true;
                    }
                    hist.active_evidence.clear();
                }
                LearnerEventPayload::FeedbackSubmitted {
                    ticket_id,
                    evidence,
                    ..
                } => {
                    if let Some(tid) = hist.active_turn_id.as_deref()
                        && ticket_matches_turn(ticket_id, tid)
                    {
                        hist.active_evidence.extend(evidence.iter().cloned());
                    }
                }
                LearnerEventPayload::SessionStarted { .. }
                | LearnerEventPayload::HintIssued { .. }
                | LearnerEventPayload::ProfileReset { .. }
                | LearnerEventPayload::PreviewCommand { .. } => {}
            }
        }
        hist
    }

    fn active_turn_or_fallback(&self, sess: &SessionProjection) -> String {
        self.active_turn_id
            .clone()
            .unwrap_or_else(|| format_turn_id(sess.prompts_completed + sess.given_up_count + 1))
    }

    fn has_closed_prompt(&self, prompt_id: &str) -> bool {
        self.turns
            .values()
            .any(|(pid, closed)| *closed && pid == prompt_id)
    }
}

pub(crate) fn ticket_matches_turn(ticket_id: &str, turn_id: &str) -> bool {
    ticket_id
        .strip_prefix("tkt_")
        .and_then(|rest| rest.strip_prefix(turn_id))
        .is_some_and(|rest| rest.starts_with('_'))
}

/// Deterministic technical fixture engine (`symbolic_fixture = true`, `rubric_points = 0`).
///
/// Contains ZERO learner-facing Japanese prose; emits strictly zero-leak opaque pre-close
/// views and `EvidenceKind::Unobserved` for untouched unfilled slots on `session.give_up`.
/// For real `kg-core` + `kg-grade` + `kg-schedule` execution, use [`crate::CoreSessionEngine`].
#[derive(Debug, Default)]
pub struct SymbolicFixtureEngine;

impl SymbolicFixtureEngine {
    pub const EDITION: &'static str = "symbolic_fixture-v0";

    fn prompt_by_id(prompt_id: &str) -> Option<&'static SymbolicPrompt> {
        SYMBOLIC_PROMPTS.iter().find(|p| p.prompt_id == prompt_id)
    }

    fn active_prompt<'a>(
        projection: &'a ProfileProjection,
        session_id: &str,
    ) -> Result<(&'a SessionProjection, &'static SymbolicPrompt), EngineError> {
        let sess =
            projection
                .sessions
                .get(session_id)
                .ok_or_else(|| EngineError::NoActivePrompt {
                    session_id: session_id.to_owned(),
                })?;
        let prompt_id =
            sess.active_prompt_id
                .as_deref()
                .ok_or_else(|| EngineError::NoActivePrompt {
                    session_id: session_id.to_owned(),
                })?;
        let prompt = Self::prompt_by_id(prompt_id).ok_or_else(|| {
            EngineError::InvalidInput("active prompt unavailable in current catalog".to_owned())
        })?;
        Ok((sess, prompt))
    }

    fn placed_fragments(prompt: &SymbolicPrompt, filled_slots: &[String]) -> Vec<&'static str> {
        prompt
            .slots
            .iter()
            .filter(|(slot_id, _, _)| filled_slots.iter().any(|s| s == slot_id))
            .map(|(_, _, expected_tok)| *expected_tok)
            .collect()
    }

    fn collapsed_partial(prompt: &SymbolicPrompt, filled_slots: &[String]) -> String {
        let mut out = String::new();
        let mut in_missing = false;
        for (slot_id, _, expected_tok) in prompt.slots {
            if filled_slots.iter().any(|s| s == slot_id) {
                if in_missing {
                    out.push_str("___");
                    in_missing = false;
                }
                out.push_str(expected_tok);
            } else {
                in_missing = true;
            }
        }
        if in_missing {
            out.push_str("___");
        }
        out
    }

    fn unique_prompt_lps(prompt: &SymbolicPrompt) -> Vec<&'static str> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for (_, lp_id, _) in prompt.slots {
            if seen.insert(*lp_id) {
                out.push(*lp_id);
            }
        }
        out
    }

    fn replay_score_and_boost(events: &[StoredEvent], today: i64) -> (u64, u32) {
        let mut score = replay_vocab_score(events);
        let mut boost_today = 0u32;
        let mut hints_by_session: BTreeMap<String, u32> = BTreeMap::new();
        for ev in events_since_last_reset(events) {
            match &ev.payload {
                LearnerEventPayload::PromptAssigned { .. } => {
                    hints_by_session.insert(ev.session_id.clone(), 0);
                }
                LearnerEventPayload::HintIssued { hint_level, .. } => {
                    hints_by_session.insert(ev.session_id.clone(), *hint_level);
                }
                LearnerEventPayload::AttemptSubmitted { completed, .. } => {
                    if *completed {
                        let hints = hints_by_session.remove(&ev.session_id).unwrap_or(0);
                        let delta = if hints > 0 { 5u64 } else { 10u64 };
                        score = score.saturating_add(delta);
                    }
                }
                LearnerEventPayload::PromptGivenUp { .. } => {
                    hints_by_session.remove(&ev.session_id);
                }
                LearnerEventPayload::PreviewCommand {
                    action, argument, ..
                } if action == CORE_BOOST_DAILY_NEW_ACTION => {
                    if let Some((day, delta)) =
                        argument.as_deref().and_then(decode_boost_daily_new_arg)
                        && day == today
                    {
                        boost_today = boost_today.saturating_add(delta);
                    }
                }
                _ => {}
            }
        }
        (score, boost_today)
    }

    fn symbolic_pacing(boost_today: u32) -> Value {
        let cap = SYMBOLIC_DEFAULT_DAILY_NEW_CAP.saturating_add(boost_today);
        json!({
            "early_consolidation": false,
            "daily_new_cap_reached": false,
            "new_introduced_today": 0,
            "daily_new_cap": cap,
            "daily_new_boost_today": boost_today,
            "next_due_at_ms": null,
            "next_due_in_ms": null,
        })
    }

    fn symbolic_edition_lp_ids() -> BTreeSet<String> {
        let mut ids = BTreeSet::new();
        for p in SYMBOLIC_PROMPTS {
            for (_, lp_id, _) in p.slots {
                ids.insert((*lp_id).to_owned());
            }
        }
        for v in symbolic_vocab_catalog().eligible_items() {
            ids.insert(v.lp_id.as_str().to_owned());
        }
        ids
    }

    fn to_schedule_evidence(kind: EvidenceKind) -> ScheduleEvidenceKind {
        match kind {
            EvidenceKind::UnaidedCorrect => ScheduleEvidenceKind::UnaidedCorrect,
            EvidenceKind::UnaidedError => ScheduleEvidenceKind::UnaidedError,
            EvidenceKind::AssistedOrHint => ScheduleEvidenceKind::AssistedOrHint,
            EvidenceKind::ExposedOnly => ScheduleEvidenceKind::ExposedOnly,
            EvidenceKind::Unobserved => ScheduleEvidenceKind::Unobserved,
            EvidenceKind::AbstainUnseenAlt => ScheduleEvidenceKind::AbstainUnseenAlt,
        }
    }

    fn replay_level(events: &[StoredEvent]) -> LevelProgress {
        let edition_lps = Self::symbolic_edition_lp_ids();
        let total = edition_lps.len() as u32;
        let Ok(sched) = Fsrs7::new(DEFAULT_DESIRED_RETENTION) else {
            return compute_level_progress(std::iter::empty(), total, false, 1);
        };
        let mastery_cfg = MasteryConfig::default();
        let mut ingestor = EvidenceIngestor::new();
        let mut mastery_by_lp: BTreeMap<String, MasteryState> = BTreeMap::new();
        let mut last_tick_by_lp: BTreeMap<String, ScheduleClockTick> = BTreeMap::new();
        let mut turn_counts: BTreeMap<String, u64> = BTreeMap::new();
        let mut current_opp: BTreeMap<String, String> = BTreeMap::new();
        let mut high_water = 1u32;

        for ev in events_since_last_reset(events) {
            let sid = &ev.session_id;
            let tick = ScheduleClockTick::from_millis_floor(ev.server_timestamp_ms);
            let (prompt_id, evidence): (&str, &[LpEvidenceRecord]) = match &ev.payload {
                LearnerEventPayload::PromptAssigned { .. } => {
                    let count = turn_counts.entry(sid.clone()).or_insert(0);
                    *count += 1;
                    current_opp.insert(sid.clone(), format!("{sid}:{}", format_turn_id(*count)));
                    continue;
                }
                LearnerEventPayload::AttemptApplied {
                    prompt_id,
                    evidence,
                    ..
                }
                | LearnerEventPayload::AttemptSubmitted {
                    prompt_id,
                    evidence,
                    ..
                }
                | LearnerEventPayload::PromptGivenUp {
                    prompt_id,
                    evidence,
                    ..
                }
                | LearnerEventPayload::FeedbackSubmitted {
                    prompt_id,
                    evidence,
                    ..
                } => (prompt_id.as_str(), evidence.as_slice()),
                _ => continue,
            };
            if evidence.is_empty() {
                continue;
            }
            let opp = current_opp
                .get(sid)
                .cloned()
                .unwrap_or_else(|| format!("{sid}:seq_{}", ev.seq));
            for rec in evidence {
                let prev_tick = last_tick_by_lp.get(&rec.lp_id).copied();
                let sched_ev = EvidenceEvent {
                    opportunity_id: opp.clone(),
                    lp_id: rec.lp_id.clone(),
                    kind: Self::to_schedule_evidence(rec.kind),
                    tick,
                };
                if let Ok(IngestionOutcome::Updated { outcome, .. }) =
                    ingestor.ingest(&sched, &sched_ev)
                {
                    last_tick_by_lp
                        .entry(rec.lp_id.clone())
                        .and_modify(|prev| {
                            if tick > *prev {
                                *prev = tick;
                            }
                        })
                        .or_insert(tick);
                    let dt = prev_tick.map_or(0, |prev| tick.elapsed_secs_since(prev));
                    let inst_r = sched
                        .current_retrievability(&outcome.state, 0.0)
                        .unwrap_or(1.0);
                    let obs = MasteryObservation {
                        opportunity_id: opp.clone(),
                        context_id: prompt_id.to_owned(),
                        is_intro_context: prompt_id.ends_with("/intro"),
                        kind: sched_ev.kind,
                        tick,
                        delta_t_secs: dt,
                    };
                    let _ = mastery_by_lp.entry(rec.lp_id.clone()).or_default().record(
                        &mastery_cfg,
                        &obs,
                        StabilitySnapshot::Fsrs {
                            s90_days: outcome.s90_days,
                            instantaneous_r: inst_r,
                        },
                    );
                }
            }
            let inputs: Vec<LevelLpInput> = edition_lps
                .iter()
                .map(|lp_id| {
                    LevelLpInput::from_states(
                        mastery_by_lp.get(lp_id),
                        ingestor.record(lp_id),
                        false,
                        false,
                    )
                })
                .collect();
            let prog = compute_level_progress(&inputs, total, false, high_water);
            high_water = high_water.max(prog.high_water_level);
        }

        let inputs: Vec<LevelLpInput> = edition_lps
            .iter()
            .map(|lp_id| {
                LevelLpInput::from_states(
                    mastery_by_lp.get(lp_id),
                    ingestor.record(lp_id),
                    false,
                    false,
                )
            })
            .collect();
        compute_level_progress(&inputs, total, false, high_water)
    }

    fn attach_level_fields(view: &mut Value, progress: &LevelProgress) {
        if let Some(map) = view.as_object_mut() {
            map.insert("level".to_owned(), json!(progress.level));
            map.insert(
                "level_progress_bps".to_owned(),
                json!(progress.level_progress_bps),
            );
            map.insert("xp".to_owned(), json!(progress.xp));
            map.insert(
                "xp_to_next_level".to_owned(),
                json!(progress.xp_to_next_level),
            );
            map.insert("durable_count".to_owned(), json!(progress.durable_count));
            map.insert(
                "total_edition_lps".to_owned(),
                json!(progress.total_edition_lps),
            );
            map.insert(
                "edition_ratified".to_owned(),
                json!(progress.edition_ratified),
            );
        }
    }

    fn attach_level_transition_fields(
        view: &mut Value,
        before: &LevelProgress,
        after: &LevelProgress,
        transitioned: bool,
    ) {
        Self::attach_level_fields(view, after);
        if let Some(map) = view.as_object_mut() {
            let leveled_up = transitioned && after.level > before.level;
            let previous_level = if transitioned {
                before.level
            } else {
                after.level
            };
            map.insert("leveled_up".to_owned(), json!(leveled_up));
            map.insert("previous_level".to_owned(), json!(previous_level));
        }
    }

    fn append_synthetic_events(
        events: &[StoredEvent],
        session_id: &str,
        out_events: &[LearnerEventPayload],
        server_timestamp_ms: i64,
    ) -> Vec<StoredEvent> {
        let mut combined = events.to_vec();
        let next_seq = combined.last().map_or(1, |e| e.seq + 1);
        for (idx, payload) in out_events.iter().enumerate() {
            combined.push(StoredEvent {
                seq: next_seq.saturating_add(idx as u64),
                profile_id: String::new(),
                session_id: session_id.to_owned(),
                session_rev: 0,
                request_id: Uuid::nil(),
                server_timestamp_ms,
                content_edition: Self::EDITION.to_owned(),
                payload: payload.clone(),
            });
        }
        combined
    }

    fn evaluate_inner(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY_UTC);
        let (running_score, boost_today) = Self::replay_score_and_boost(events, today);
        match cmd {
            EngineCommand::ProfileBoostDailyNew { session_id, delta } => {
                let clamped = (*delta).clamp(1, 20);
                let mut out_events = Vec::new();
                if !projection.sessions.contains_key(session_id) {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: Self::EDITION.to_owned(),
                    });
                }
                out_events.push(LearnerEventPayload::PreviewCommand {
                    session_id: session_id.clone(),
                    pack_sha256: String::new(),
                    action: CORE_BOOST_DAILY_NEW_ACTION.to_owned(),
                    argument: Some(encode_boost_daily_new_arg(today, clamped)),
                });
                let new_boost_today = boost_today.saturating_add(clamped);
                let new_cap = SYMBOLIC_DEFAULT_DAILY_NEW_CAP.saturating_add(new_boost_today);
                let view = json!({
                    "ok": true,
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "delta": clamped,
                    "daily_new_boost_today": new_boost_today,
                    "daily_new_cap": new_cap,
                    "new_introduced_today": 0,
                    "pacing": Self::symbolic_pacing(new_boost_today),
                    "score": running_score,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });
                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events: out_events,
                    view,
                })
            }
            EngineCommand::PlacementStart { .. }
            | EngineCommand::PlacementDismissOffer { .. }
            | EngineCommand::PlacementExit { .. } => Err(EngineError::InvalidInput(
                "adaptive placement requires CoreSessionEngine".to_owned(),
            )),
            EngineCommand::SessionPrefetchBatch { .. }
            | EngineCommand::SessionFlushBatch { .. } => Err(EngineError::InvalidInput(
                "wasm_batch requires CoreSessionEngine".to_owned(),
            )),
            EngineCommand::SessionSetActivityMode {
                session_id,
                activity_mode,
            } => {
                let exists = projection.sessions.contains_key(session_id);
                Ok(handle_set_activity_mode(
                    Self::EDITION,
                    session_id,
                    exists,
                    *activity_mode,
                    next_session_rev,
                    true,
                ))
            }

            EngineCommand::SessionNext {
                session_id,
                mode,
                activity_override,
            } => {
                let vocab_state = replay_vocab_state(events, session_id);
                let effective_mode = activity_override.unwrap_or(vocab_state.activity_mode);
                let vocab_catalog = symbolic_vocab_catalog();
                if should_deal_vocab(effective_mode, &vocab_state, &vocab_catalog, false) {
                    let mut out = handle_vocab_next(
                        &vocab_catalog,
                        Self::EDITION,
                        0,
                        session_id,
                        projection.sessions.contains_key(session_id),
                        *mode,
                        effective_mode,
                        &vocab_state,
                        next_session_rev,
                        true,
                    );
                    if let Some(map) = out.view.as_object_mut() {
                        map.insert("score".to_owned(), json!(running_score));
                        map.insert("pacing".to_owned(), Self::symbolic_pacing(boost_today));
                    }
                    Self::attach_level_fields(&mut out.view, &Self::replay_level(events));
                    return Ok(out);
                }
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let existing = projection.sessions.get(session_id);
                let completed_count = existing
                    .map(|s| s.prompts_completed + s.given_up_count)
                    .unwrap_or(0);
                let prompt = &SYMBOLIC_PROMPTS[(completed_count as usize) % SYMBOLIC_PROMPTS.len()];
                let target_lp_ids: Vec<String> = prompt
                    .slots
                    .iter()
                    .map(|(_, lp, _)| (*lp).to_owned())
                    .collect();
                let turn_id = format_turn_id(hist.turn_count.max(completed_count) + 1);
                let more_needed = !prompt.slots.is_empty();

                let mut out_events = Vec::new();
                if existing.is_none() {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: Self::EDITION.to_owned(),
                    });
                }
                out_events.push(LearnerEventPayload::PromptAssigned {
                    session_id: session_id.clone(),
                    prompt_id: prompt.prompt_id.to_owned(),
                    target_lp_ids,
                    is_symbolic_fixture: true,
                });

                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "mode": mode,
                    "activity_mode": effective_mode,
                    "activity_channel": EvidenceChannel::SentenceProduction,
                    "content_edition": Self::EDITION,
                    "score": running_score,
                    "pacing": Self::symbolic_pacing(boost_today),
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                    "prompt": {
                        "turn_id": turn_id,
                        "cue_code": prompt.cue_code,
                        "activity_channel": EvidenceChannel::SentenceProduction,
                        "status": "in_progress",
                        "placed_fragments": [],
                        "collapsed_partial": Self::collapsed_partial(prompt, &[]),
                        "more_needed": more_needed,
                        "ready_to_submit": !more_needed,
                        "hints_used": 0,
                    }
                });
                Self::attach_level_fields(&mut view, &Self::replay_level(events));

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events: out_events,
                    view,
                })
            }

            EngineCommand::AttemptApply { session_id, input } => {
                let vocab_state = replay_vocab_state(events, session_id);
                if let Some(ref active_vocab) = vocab_state.active {
                    let vocab_catalog = symbolic_vocab_catalog();
                    return handle_vocab_input(
                        &vocab_catalog,
                        Self::EDITION,
                        session_id,
                        vocab_state.activity_mode,
                        active_vocab,
                        input,
                        next_session_rev,
                        None,
                        false,
                    );
                }
                if vocab_state.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let (sess, prompt) = Self::active_prompt(projection, session_id)?;
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let turn_id = hist.active_turn_or_fallback(sess);

                let normalized = input.trim().to_ascii_lowercase();
                let mut filled = sess.applied_slots.clone();
                let mut matched_slot: Option<(&str, &str)> = None;
                let mut already_filled = false;

                for (slot_id, lp_id, expected_tok) in prompt.slots {
                    if normalized == *expected_tok {
                        if filled.iter().any(|s| s == slot_id) {
                            already_filled = true;
                        } else {
                            matched_slot = Some((slot_id, lp_id));
                        }
                        break;
                    }
                }

                let (slot_id, accepted, evidence) = if let Some((slot, lp)) = matched_slot {
                    filled.push(slot.to_owned());
                    let kind = if sess.hints_used_on_active > 0 {
                        EvidenceKind::AssistedOrHint
                    } else {
                        EvidenceKind::UnaidedCorrect
                    };
                    (
                        Some(slot.to_owned()),
                        true,
                        vec![LpEvidenceRecord {
                            lp_id: lp.to_owned(),
                            kind,
                        }],
                    )
                } else if already_filled {
                    // Repeat entry of already-filled slot is a no-op: zero duplicate SRS credit.
                    (None, false, Vec::new())
                } else {
                    // Wrong input records unaided_error on first remaining unfilled LP.
                    let first_unfilled_lp = prompt
                        .slots
                        .iter()
                        .find(|(slot_id, _, _)| !filled.iter().any(|s| s == slot_id))
                        .map(|(_, lp, _)| (*lp).to_owned());
                    let ev = first_unfilled_lp
                        .into_iter()
                        .map(|lp_id| LpEvidenceRecord {
                            lp_id,
                            kind: EvidenceKind::UnaidedError,
                        })
                        .collect();
                    (None, false, ev)
                };

                let all_slots_filled = filled.len() == prompt.slots.len();
                let placed = Self::placed_fragments(prompt, &filled);
                let collapsed = Self::collapsed_partial(prompt, &filled);
                let status = if all_slots_filled {
                    "ready_to_submit"
                } else {
                    "in_progress"
                };
                let feedback_code = if accepted {
                    "SLOT_FILLED"
                } else if already_filled {
                    "NOOP_ALREADY_FILLED"
                } else {
                    "REJECT_UNMATCHED_TOKEN"
                };

                let out_events = vec![LearnerEventPayload::AttemptApplied {
                    session_id: session_id.clone(),
                    prompt_id: prompt.prompt_id.to_owned(),
                    slot_id,
                    accepted,
                    display_mask: String::new(),
                    evidence,
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": turn_id,
                    "accepted": accepted,
                    "duplicate_noop": already_filled,
                    "status": status,
                    "feedback_code": feedback_code,
                    "placed_fragments": placed,
                    "collapsed_partial": collapsed,
                    "more_needed": !all_slots_filled,
                    "ready_to_submit": all_slots_filled,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events: out_events,
                    view,
                })
            }

            EngineCommand::AttemptSubmit { session_id, input } => {
                let vocab_state = replay_vocab_state(events, session_id);
                if let Some(ref active_vocab) = vocab_state.active {
                    let before_level = Self::replay_level(events);
                    let vocab_catalog = symbolic_vocab_catalog();
                    let mut out = handle_vocab_input(
                        &vocab_catalog,
                        Self::EDITION,
                        session_id,
                        vocab_state.activity_mode,
                        active_vocab,
                        input.as_deref().unwrap_or(""),
                        next_session_rev,
                        None,
                        true,
                    )?;
                    let delta = out
                        .view
                        .get("score_delta")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if let Some(map) = out.view.as_object_mut() {
                        map.insert(
                            "score".to_owned(),
                            json!(running_score.saturating_add(delta)),
                        );
                    }
                    let combined = Self::append_synthetic_events(
                        events,
                        session_id,
                        &out.events,
                        server_timestamp_ms,
                    );
                    let after_level = Self::replay_level(&combined);
                    let completed = out
                        .view
                        .get("completed")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    Self::attach_level_transition_fields(
                        &mut out.view,
                        &before_level,
                        &after_level,
                        completed,
                    );
                    return Ok(out);
                }
                if vocab_state.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let (sess, prompt) = Self::active_prompt(projection, session_id)?;
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let turn_id = hist.active_turn_or_fallback(sess);

                let mut filled = sess.applied_slots.clone();
                let mut evidence = Vec::new();
                let credit_kind = if sess.hints_used_on_active > 0 {
                    EvidenceKind::AssistedOrHint
                } else {
                    EvidenceKind::UnaidedCorrect
                };

                if let Some(raw) = input {
                    let tokens: Vec<String> = raw
                        .split_whitespace()
                        .map(|t| t.to_ascii_lowercase())
                        .collect();
                    for tok in tokens {
                        for (slot_id, lp_id, expected_tok) in prompt.slots {
                            if tok == *expected_tok && !filled.iter().any(|s| s == slot_id) {
                                filled.push((*slot_id).to_owned());
                                evidence.push(LpEvidenceRecord {
                                    lp_id: (*lp_id).to_owned(),
                                    kind: credit_kind,
                                });
                            }
                        }
                    }
                }

                let completed = filled.len() == prompt.slots.len();
                if !completed {
                    for (slot_id, lp_id, _) in prompt.slots {
                        if !filled.iter().any(|s| s == slot_id) {
                            evidence.push(LpEvidenceRecord {
                                lp_id: (*lp_id).to_owned(),
                                kind: EvidenceKind::UnaidedError,
                            });
                        }
                    }
                }

                let placed = Self::placed_fragments(prompt, &filled);
                let collapsed = Self::collapsed_partial(prompt, &filled);
                let out_events = vec![LearnerEventPayload::AttemptSubmitted {
                    session_id: session_id.clone(),
                    prompt_id: prompt.prompt_id.to_owned(),
                    completed,
                    display_mask: String::new(),
                    evidence: evidence.clone(),
                }];

                let score_delta: u64 = if completed {
                    if sess.hints_used_on_active > 0 { 5 } else { 10 }
                } else {
                    0
                };
                let new_score = running_score.saturating_add(score_delta);
                let before_level = Self::replay_level(events);
                let combined = Self::append_synthetic_events(
                    events,
                    session_id,
                    &out_events,
                    server_timestamp_ms,
                );
                let after_level = Self::replay_level(&combined);
                let mut view = if completed {
                    let mut closure_evidence = hist.active_evidence;
                    closure_evidence.extend(evidence.iter().cloned());
                    json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": turn_id,
                        "prompt_id": prompt.prompt_id,
                        "completed": true,
                        "status": "completed",
                        "feedback_code": "ATTEMPT_COMPLETED",
                        "placed_fragments": placed,
                        "collapsed_partial": collapsed,
                        "completed_sentence": placed.join(" "),
                        "more_needed": false,
                        "score_delta": score_delta,
                        "score": new_score,
                        "recorded_evidence": evidence,
                        "closure_evidence": closure_evidence,
                        "symbolic_fixture": true,
                        "rubric_points": 0,
                    })
                } else {
                    json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": turn_id,
                        "completed": false,
                        "status": "in_progress",
                        "feedback_code": "INCOMPLETE_ATTEMPT",
                        "placed_fragments": placed,
                        "collapsed_partial": collapsed,
                        "more_needed": true,
                        "ready_to_submit": false,
                        "score_delta": 0,
                        "score": running_score,
                        "symbolic_fixture": true,
                        "rubric_points": 0,
                    })
                };
                Self::attach_level_transition_fields(
                    &mut view,
                    &before_level,
                    &after_level,
                    completed,
                );

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionHint { session_id } => {
                let vocab_state = replay_vocab_state(events, session_id);
                if let Some(ref active_vocab) = vocab_state.active {
                    let vocab_catalog = symbolic_vocab_catalog();
                    return handle_vocab_hint(
                        &vocab_catalog,
                        Self::EDITION,
                        session_id,
                        vocab_state.activity_mode,
                        active_vocab,
                        next_session_rev,
                    );
                }
                if vocab_state.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let (sess, prompt) = Self::active_prompt(projection, session_id)?;
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let turn_id = hist.active_turn_or_fallback(sess);

                let hint_level = sess.hints_used_on_active + 1;
                let all_slots_filled = sess.applied_slots.len() == prompt.slots.len();
                let cue_code = format!("HINT_LEVEL_{hint_level}");

                let out_events = vec![LearnerEventPayload::HintIssued {
                    session_id: session_id.clone(),
                    prompt_id: prompt.prompt_id.to_owned(),
                    hint_level,
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": turn_id,
                    "hint_level": hint_level,
                    "hint_applied": true,
                    "cue_code": cue_code,
                    "status": if all_slots_filled { "ready_to_submit" } else { "in_progress" },
                    "more_needed": !all_slots_filled,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionGiveUp { session_id, .. } => {
                let vocab_state = replay_vocab_state(events, session_id);
                if let Some(ref active_vocab) = vocab_state.active {
                    let vocab_catalog = symbolic_vocab_catalog();
                    let mut out = handle_vocab_give_up(
                        &vocab_catalog,
                        Self::EDITION,
                        session_id,
                        vocab_state.activity_mode,
                        active_vocab,
                        next_session_rev,
                    )?;
                    if let Some(map) = out.view.as_object_mut() {
                        map.insert("score".to_owned(), json!(running_score));
                    }
                    let combined = Self::append_synthetic_events(
                        events,
                        session_id,
                        &out.events,
                        server_timestamp_ms,
                    );
                    Self::attach_level_fields(&mut out.view, &Self::replay_level(&combined));
                    return Ok(out);
                }
                if vocab_state.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let (sess, prompt) = Self::active_prompt(projection, session_id)?;
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let turn_id = hist.active_turn_or_fallback(sess);

                // Parity with `kg-core::handle_give_up` and `kg-grade::GradeSession::give_up`:
                // untouched unfilled target LPs settle as `Unobserved`, never `UnaidedError`,
                // while preserving any prior `UnaidedError` or filled-slot evidence already
                // recorded on this active attempt.
                let mut recorded_lps: BTreeSet<&str> = hist
                    .active_evidence
                    .iter()
                    .map(|rec| rec.lp_id.as_str())
                    .collect();
                for (slot_id, lp_id, _) in prompt.slots {
                    if sess.applied_slots.iter().any(|s| s == slot_id) {
                        recorded_lps.insert(*lp_id);
                    }
                }

                let mut evidence = Vec::new();
                for (slot_id, lp_id, _) in prompt.slots {
                    if !sess.applied_slots.iter().any(|s| s == slot_id)
                        && recorded_lps.insert(*lp_id)
                    {
                        evidence.push(LpEvidenceRecord {
                            lp_id: (*lp_id).to_owned(),
                            kind: EvidenceKind::Unobserved,
                        });
                    }
                }

                let mut closure_evidence = hist.active_evidence;
                closure_evidence.extend(evidence.iter().cloned());

                let out_events = vec![LearnerEventPayload::PromptGivenUp {
                    session_id: session_id.clone(),
                    prompt_id: prompt.prompt_id.to_owned(),
                    evidence: evidence.clone(),
                }];

                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": turn_id,
                    "prompt_id": prompt.prompt_id,
                    "given_up": true,
                    "status": "given_up",
                    "feedback_code": "ATTEMPT_GIVEN_UP",
                    "score_delta": 0,
                    "score": running_score,
                    "recorded_evidence": evidence,
                    "closure_evidence": closure_evidence,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });
                let combined = Self::append_synthetic_events(
                    events,
                    session_id,
                    &out_events,
                    server_timestamp_ms,
                );
                Self::attach_level_fields(&mut view, &Self::replay_level(&combined));

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events: out_events,
                    view,
                })
            }

            EngineCommand::FeedbackSubmit {
                session_id,
                turn_id,
                prompt_id,
                kind,
                note: _,
            } => {
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let vocab_state = replay_vocab_state(events, session_id);
                if let Some(tid) = turn_id
                    && let Some(ref active_vocab) = vocab_state.active
                    && active_vocab.turn_id == *tid
                {
                    let vocab_catalog = symbolic_vocab_catalog();
                    return handle_vocab_feedback(
                        &vocab_catalog,
                        Self::EDITION,
                        session_id,
                        vocab_state.activity_mode,
                        active_vocab,
                        tid,
                        *kind,
                        next_session_rev,
                        server_timestamp_ms,
                    );
                }
                let active_sess = projection.sessions.get(session_id);

                if let Some(tid) = turn_id {
                    let (resolved_prompt_id, is_closed) =
                        if let Some(entry) = hist.turns.get(tid.as_str()) {
                            entry.clone()
                        } else if let Some(sess) = active_sess
                            && let Some(active_pid) = sess.active_prompt_id.as_deref()
                            && hist.active_turn_or_fallback(sess) == *tid
                        {
                            (active_pid.to_owned(), false)
                        } else {
                            return Err(EngineError::InvalidInput("unknown turn_id".to_owned()));
                        };

                    let ticket_id = format!("tkt_{tid}_{server_timestamp_ms}");
                    let evidence = if *kind == FeedbackKind::UnseenAltChallenge {
                        Self::prompt_by_id(&resolved_prompt_id)
                            .map(|prompt| {
                                if is_closed {
                                    Self::unique_prompt_lps(prompt)
                                        .into_iter()
                                        .map(|lp_id| LpEvidenceRecord {
                                            lp_id: lp_id.to_owned(),
                                            kind: EvidenceKind::AbstainUnseenAlt,
                                        })
                                        .collect()
                                } else {
                                    let mut already: BTreeSet<&str> = hist
                                        .active_evidence
                                        .iter()
                                        .map(|r| r.lp_id.as_str())
                                        .collect();
                                    let filled = active_sess
                                        .map(|s| s.applied_slots.as_slice())
                                        .unwrap_or(&[]);
                                    for (slot_id, lp_id, _) in prompt.slots {
                                        if filled.iter().any(|s| s == slot_id) {
                                            already.insert(*lp_id);
                                        }
                                    }
                                    prompt
                                        .slots
                                        .iter()
                                        .filter(|(slot_id, lp_id, _)| {
                                            !filled.iter().any(|s| s == slot_id)
                                                && already.insert(*lp_id)
                                        })
                                        .map(|(_, lp_id, _)| LpEvidenceRecord {
                                            lp_id: (*lp_id).to_owned(),
                                            kind: EvidenceKind::AbstainUnseenAlt,
                                        })
                                        .collect()
                                }
                            })
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };

                    let out_events = vec![LearnerEventPayload::FeedbackSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: resolved_prompt_id,
                        kind: kind.as_str().to_owned(),
                        ticket_id: ticket_id.clone(),
                        evidence,
                    }];

                    let view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": tid,
                        "kind": kind,
                        "ticket_id": ticket_id,
                        "neutral_abstain_recorded": *kind == FeedbackKind::UnseenAltChallenge,
                        "abstained": false,
                        "symbolic_fixture": true,
                        "rubric_points": 0,
                    });

                    Ok(EngineOutput {
                        content_edition: Self::EDITION.to_owned(),
                        events: out_events,
                        view,
                    })
                } else {
                    let pid = prompt_id.as_deref().ok_or_else(|| {
                        EngineError::InvalidInput("turn_id or prompt_id is required".to_owned())
                    })?;
                    let is_currently_active = active_sess
                        .and_then(|s| s.active_prompt_id.as_deref())
                        .is_some_and(|active| active == pid);
                    // Never resolve an active prompt by caller-supplied `prompt_id` so guessing
                    // cannot act as an oracle or mutate an open turn before close.
                    let evidence = if *kind == FeedbackKind::UnseenAltChallenge
                        && !is_currently_active
                        && hist.has_closed_prompt(pid)
                    {
                        Self::prompt_by_id(pid)
                            .map(|prompt| {
                                Self::unique_prompt_lps(prompt)
                                    .into_iter()
                                    .map(|lp_id| LpEvidenceRecord {
                                        lp_id: lp_id.to_owned(),
                                        kind: EvidenceKind::AbstainUnseenAlt,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };

                    let ticket_id = format!("tkt_{pid}_{server_timestamp_ms}");
                    let out_events = vec![LearnerEventPayload::FeedbackSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: pid.to_owned(),
                        kind: kind.as_str().to_owned(),
                        ticket_id: ticket_id.clone(),
                        evidence,
                    }];

                    let view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "kind": kind,
                        "ticket_id": ticket_id,
                        "neutral_abstain_recorded": *kind == FeedbackKind::UnseenAltChallenge,
                        "abstained": false,
                        "symbolic_fixture": true,
                        "rubric_points": 0,
                    });

                    Ok(EngineOutput {
                        content_edition: Self::EDITION.to_owned(),
                        events: out_events,
                        view,
                    })
                }
            }
        }
    }

    fn resume_inner(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Value {
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY_UTC);
        let (running_score, boost_today) = Self::replay_score_and_boost(events, today);
        let pacing = Self::symbolic_pacing(boost_today);
        match projection.sessions.get(session_id) {
            Some(sess) => {
                let hist = SymbolicSessionHistory::from_events(events, session_id);
                let vocab_state = replay_vocab_state(events, session_id);
                let vocab_catalog = symbolic_vocab_catalog();
                let active_prompt = if let Some(ref av) = vocab_state.active {
                    kg_contracts::VocabItemId::new(&av.vocab_item_id)
                        .ok()
                        .and_then(|id| vocab_catalog.find(&id))
                        .map(|spec| {
                            let mut obj = build_pre_close_vocab_prompt_json(
                                &av.turn_id,
                                spec,
                                av.hints_used,
                                &av.hint_cues,
                            );
                            if let Some(map) = obj.as_object_mut() {
                                map.insert(
                                    "current_credit_bps".to_owned(),
                                    json!(current_vocab_credit_bps(av)),
                                );
                            }
                            obj
                        })
                } else if vocab_state.last_deal_was_vocab {
                    None
                } else {
                    sess.active_prompt_id.as_deref().and_then(|pid| {
                        Self::prompt_by_id(pid).map(|prompt| {
                            let placed = Self::placed_fragments(prompt, &sess.applied_slots);
                            let collapsed = Self::collapsed_partial(prompt, &sess.applied_slots);
                            let all_slots_filled = sess.applied_slots.len() == prompt.slots.len();
                            json!({
                                "turn_id": hist.active_turn_or_fallback(sess),
                                "cue_code": prompt.cue_code,
                                "activity_channel": EvidenceChannel::SentenceProduction,
                                "status": if all_slots_filled { "ready_to_submit" } else { "in_progress" },
                                "placed_fragments": placed,
                                "collapsed_partial": collapsed,
                                "more_needed": !all_slots_filled,
                                "ready_to_submit": all_slots_filled,
                                "hints_used": sess.hints_used_on_active,
                            })
                        })
                    })
                };
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": current_session_rev,
                    "exists": true,
                    "activity_mode": vocab_state.activity_mode,
                    "content_edition": sess.content_edition,
                    "active_prompt": active_prompt,
                    "prompts_completed": sess.prompts_completed,
                    "given_up_count": sess.given_up_count,
                    "score": running_score,
                    "pacing": pacing,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });
                Self::attach_level_fields(&mut view, &Self::replay_level(events));
                view
            }
            None => {
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": current_session_rev,
                    "exists": false,
                    "activity_mode": StudyActivityMode::SentenceProduction,
                    "content_edition": Self::EDITION,
                    "active_prompt": null,
                    "prompts_completed": 0,
                    "given_up_count": 0,
                    "score": running_score,
                    "pacing": pacing,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });
                Self::attach_level_fields(&mut view, &Self::replay_level(events));
                view
            }
        }
    }
}

impl SessionEngine for SymbolicFixtureEngine {
    fn content_edition(&self) -> &str {
        Self::EDITION
    }

    fn evaluate(
        &self,
        projection: &ProfileProjection,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate_inner(projection, &[], cmd, next_session_rev, server_timestamp_ms)
    }

    fn evaluate_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        _request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate_inner(
            projection,
            events,
            cmd,
            next_session_rev,
            server_timestamp_ms,
        )
    }

    fn build_resume_view(
        &self,
        projection: &ProfileProjection,
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        self.resume_inner(projection, &[], session_id, current_session_rev, 0)
    }

    fn build_resume_view_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        self.resume_inner(projection, events, session_id, current_session_rev, 0)
    }

    fn build_resume_view_with_events_at(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Value {
        self.resume_inner(
            projection,
            events,
            session_id,
            current_session_rev,
            server_timestamp_ms,
        )
    }

    fn build_profile_summary(&self, projection: &ProfileProjection) -> Value {
        self.build_profile_summary_with_events(projection, &[], 0)
    }

    fn build_profile_summary_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        server_timestamp_ms: i64,
    ) -> Value {
        let total_prompts_completed: u64 = projection
            .sessions
            .values()
            .map(|s| s.prompts_completed)
            .sum();
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY_UTC);
        let (running_score, boost_today) = Self::replay_score_and_boost(events, today);
        let vocab_state = replay_vocab_state(events, "");
        let vocab_due_count = Fsrs7::new(DEFAULT_DESIRED_RETENTION)
            .map(|sched| {
                let mut dual = DualTrackIngestor::new();
                replay_vocab_into_dual_ingestor(events, &sched, &mut dual);
                dual.due_vocab_count(ScheduleClockTick::from_millis_floor(server_timestamp_ms))
            })
            .unwrap_or(0);
        let level_progress = Self::replay_level(events);
        let mut view = json!({
            "profile_id": projection.profile_id,
            "content_edition": Self::EDITION,
            "symbolic_fixture": true,
            "rubric_points": 0,
            "score": running_score,
            "pacing": Self::symbolic_pacing(boost_today),
            "last_event_seq": projection.last_event_seq,
            "total_events": projection.total_events,
            "session_count": projection.sessions.len(),
            "total_prompts_completed": total_prompts_completed,
            "vocab_standalone_completed_count": vocab_state.profile_completed_count,
            "vocab_standalone_unaided_count": vocab_state.profile_unaided_count,
            "vocab_due_count": vocab_due_count,
            "feedback_submitted": projection.feedback_submitted,
            "lp_evidence": projection.lp_evidence,
        });
        Self::attach_level_fields(&mut view, &level_progress);
        view
    }
}
