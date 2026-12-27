use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{
    ClockTick as ContractClockTick, Command, CommandEnvelope, EditionRef, Event, FixtureKind,
    PromptId, Reducer, RegisterFormality, RequestId, Seed, SessionRev,
};
use kg_core::{CoreEngine, PromptCatalog, PromptSpec, SessionState, symbolic_smoke_catalog};
use kg_grade::{
    EvidenceKind as GradeEvidenceKind, GradeSession, LpId as GradeLpId, LpSpanBinding, Realization,
    RealizationId, RealizationLattice, Register, RegisterPolicy, SessionStatus, SlotId, SlotSpec,
    TurnOutcome,
};
use kg_schedule::{
    ActiveLp, CandidateNewLp, ClockTick as ScheduleClockTick, DEFAULT_DESIRED_RETENTION,
    DebtBudget, DueDebtItem, EvidenceEvent, EvidenceIngestor, EvidenceKind as ScheduleEvidenceKind,
    Fsrs7, LpMacroKind, ScheduledAction, Scheduler, SelectorConfig, TailFairnessCursor,
    project_7d_debt_minutes, select_action,
};
use kg_store::{
    EvidenceKind as StoreEvidenceKind, LearnerEventPayload, LpEvidenceRecord, ProfileProjection,
    StoredEvent,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::engine::{
    EngineCommand, EngineError, EngineOutput, SessionEngine, events_since_last_reset,
    format_turn_id, ticket_matches_turn,
};
use crate::protocol::{FeedbackKind, SessionMode};

const CORE_JOURNAL_PREFIX: &str = "\x1ekg_core_v1:";
const DEFAULT_DAILY_BUDGET_MIN: f64 = 15.0;
const DEFAULT_LAPSE_COST_MULTIPLIER: f64 = 1.0;
const DEFAULT_EXPECTED_ACTIVE_SECS: f64 = 12.0;
const LAPSE_PRIOR_RATE: f64 = 0.10;
const LAPSE_PRIOR_PSEUDOCOUNT: f64 = 10.0;
const MS_PER_DAY: i64 = 86_400_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum CoreJournalEntry {
    Input { input: String },
    LoneFragment,
    NoOp,
}

impl CoreJournalEntry {
    fn encode(&self) -> String {
        let body = serde_json::to_string(self).unwrap_or_else(|_| r#"{"op":"no_op"}"#.to_owned());
        format!("{CORE_JOURNAL_PREFIX}{body}")
    }

    fn decode(raw: &str) -> Option<Self> {
        raw.strip_prefix(CORE_JOURNAL_PREFIX)
            .and_then(|body| serde_json::from_str(body).ok())
    }
}

struct ActiveTurn {
    turn_id: String,
    prompt_id: String,
    session: GradeSession,
    ordered_slots: Vec<SlotId>,
    hinted_slots: BTreeSet<SlotId>,
    hints_used: u32,
}

impl ActiveTurn {
    fn next_unhinted_open_slot(&self) -> Option<SlotId> {
        self.ordered_slots
            .iter()
            .find(|sid| {
                !self.session.filled_slots().contains_key(*sid) && !self.hinted_slots.contains(*sid)
            })
            .cloned()
    }

    fn apply_next_hint(&mut self) -> bool {
        let Some(slot_id) = self.next_unhinted_open_slot() else {
            return false;
        };
        if self.session.apply_hint(&slot_id).is_some() {
            self.hinted_slots.insert(slot_id);
            self.hints_used += 1;
            true
        } else {
            false
        }
    }

    fn locked_register(&self) -> Option<&str> {
        self.session
            .locked_branches()
            .get("register")
            .map(String::as_str)
    }

    fn ready_to_submit(&self) -> bool {
        self.session.status() == SessionStatus::Completed
    }
}

#[derive(Default)]
struct ReplayedSession {
    turn_count: u64,
    turns: BTreeMap<String, (String, bool)>,
    prompts_served_in_session: u64,
    last_served_turn_by_prompt: BTreeMap<String, u64>,
    active: Option<ActiveTurn>,
}

impl ReplayedSession {
    fn has_closed_prompt(&self, prompt_id: &str) -> bool {
        self.turns
            .values()
            .any(|(pid, closed)| *closed && pid == prompt_id)
    }

    fn close_active(&mut self) {
        if let Some(active) = self.active.take()
            && let Some(entry) = self.turns.get_mut(&active.turn_id)
        {
            entry.1 = true;
        }
    }
}

/// Real [`SessionEngine`] adapter wiring `kg-core`, `kg-grade`, and `kg-schedule`.
///
/// Reconstructs per-attempt grading state and FSRS-7 scheduling state purely from the
/// append-only `kg-store` event log so crash/restart replay is deterministic with zero
/// client trust and zero pre-close answer-structure leaks.
#[derive(Debug, Clone)]
pub struct CoreSessionEngine {
    core: CoreEngine,
    edition: EditionRef,
    seed: Seed,
    scheduler: Fsrs7,
    selector_config: SelectorConfig,
    lattices: BTreeMap<String, (RealizationLattice, Vec<SlotId>)>,
}

impl Default for CoreSessionEngine {
    fn default() -> Self {
        Self::symbolic_smoke()
    }
}

impl CoreSessionEngine {
    /// Construct an engine backed by `kg-core`'s built-in symbolic smoke catalog
    /// (`FixtureKind::SymbolicFixture`, `rubric_points = 0`).
    pub fn symbolic_smoke() -> Self {
        Self::with_seed(0)
    }

    /// Construct an engine backed by `kg-core`'s symbolic smoke catalog and an explicit seed.
    pub fn with_seed(seed: u64) -> Self {
        Self::new(
            symbolic_smoke_catalog(),
            EditionRef::unratified(),
            Seed(seed),
        )
        .expect("built-in symbolic smoke catalog must produce valid lattices")
    }

    /// Construct an engine from a caller-provided `kg-core` catalog, edition, and seed,
    /// validating every derived `kg-grade::RealizationLattice` upfront.
    pub fn new(
        catalog: PromptCatalog,
        edition: EditionRef,
        seed: Seed,
    ) -> Result<Self, EngineError> {
        let mut lattices = BTreeMap::new();
        for spec in &catalog.prompts {
            let lattice = prompt_spec_to_lattice(spec);
            lattice.validate().map_err(|_| {
                EngineError::InvalidInput("invalid prompt lattice in catalog".to_owned())
            })?;
            let mut ordered: Vec<&SlotSpec> = lattice.slots.iter().collect();
            ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
            let ordered_ids = ordered.into_iter().map(|s| s.id.clone()).collect();
            lattices.insert(spec.prompt_id.as_str().to_owned(), (lattice, ordered_ids));
        }

        let scheduler = Fsrs7::new(DEFAULT_DESIRED_RETENTION).map_err(|_| {
            EngineError::InvalidInput("failed to initialize FSRS-7 scheduler".to_owned())
        })?;

        Ok(Self {
            core: CoreEngine::new(catalog),
            edition,
            seed,
            scheduler,
            selector_config: SelectorConfig::default(),
            lattices,
        })
    }

    pub fn catalog(&self) -> &PromptCatalog {
        self.core.catalog()
    }

    fn is_all_symbolic(&self) -> bool {
        self.catalog()
            .prompts
            .iter()
            .all(|p| p.fixture_kind == FixtureKind::SymbolicFixture)
    }

    fn new_active_turn(&self, turn_id: String, prompt_id: &str) -> Option<ActiveTurn> {
        let (lattice, ordered_slots) = self.lattices.get(prompt_id)?;
        let session = GradeSession::new(lattice.clone()).ok()?;
        Some(ActiveTurn {
            turn_id,
            prompt_id: prompt_id.to_owned(),
            session,
            ordered_slots: ordered_slots.clone(),
            hinted_slots: BTreeSet::new(),
            hints_used: 0,
        })
    }

    fn prompt_spec(&self, prompt_id: &str) -> Option<&PromptSpec> {
        let pid = PromptId::new(prompt_id).ok()?;
        self.catalog().find(&pid)
    }

    fn replay_session(&self, events: &[StoredEvent], session_id: &str) -> ReplayedSession {
        let mut state = ReplayedSession::default();
        for ev in events_since_last_reset(events) {
            if ev.session_id != session_id {
                continue;
            }
            match &ev.payload {
                LearnerEventPayload::PromptAssigned { prompt_id, .. } => {
                    state.turn_count += 1;
                    state.prompts_served_in_session += 1;
                    let turn_id = format_turn_id(state.turn_count);
                    state
                        .turns
                        .insert(turn_id.clone(), (prompt_id.clone(), false));
                    state
                        .last_served_turn_by_prompt
                        .insert(prompt_id.clone(), state.turn_count);
                    state.active = self.new_active_turn(turn_id, prompt_id);
                }
                LearnerEventPayload::AttemptApplied { display_mask, .. } => {
                    if let Some(active) = state.active.as_mut()
                        && let Some(entry) = CoreJournalEntry::decode(display_mask)
                    {
                        apply_journal_entry(&mut active.session, &entry);
                    }
                }
                LearnerEventPayload::AttemptSubmitted {
                    completed,
                    display_mask,
                    ..
                } => {
                    if let Some(active) = state.active.as_mut()
                        && let Some(entry) = CoreJournalEntry::decode(display_mask)
                    {
                        apply_journal_entry(&mut active.session, &entry);
                    }
                    if *completed {
                        state.close_active();
                    }
                }
                LearnerEventPayload::HintIssued { hint_level, .. } => {
                    if let Some(active) = state.active.as_mut() {
                        while active.hints_used < *hint_level {
                            if !active.apply_next_hint() {
                                active.hints_used = *hint_level;
                                break;
                            }
                        }
                    }
                }
                LearnerEventPayload::PromptGivenUp { .. } => {
                    if let Some(active) = state.active.as_mut() {
                        let _ = active.session.give_up();
                    }
                    state.close_active();
                }
                LearnerEventPayload::FeedbackSubmitted {
                    kind, ticket_id, ..
                } => {
                    if kind == FeedbackKind::UnseenAltChallenge.as_str()
                        && let Some(active) = state.active.as_mut()
                        && ticket_matches_turn(ticket_id, &active.turn_id)
                    {
                        let _ = active.session.challenge_unseen_alt(None);
                        state.close_active();
                    }
                }
                LearnerEventPayload::SessionStarted { .. }
                | LearnerEventPayload::ProfileReset { .. }
                | LearnerEventPayload::PreviewCommand { .. } => {}
            }
        }
        state
    }

    fn replay_scheduler(
        &self,
        events: &[StoredEvent],
    ) -> (EvidenceIngestor, BTreeMap<String, i64>) {
        let mut ingestor = EvidenceIngestor::new();
        let mut first_seen_ms: BTreeMap<String, i64> = BTreeMap::new();
        let mut session_turn_counts: BTreeMap<&str, u64> = BTreeMap::new();
        let mut session_opportunity: BTreeMap<&str, String> = BTreeMap::new();

        for ev in events_since_last_reset(events) {
            let sid = ev.session_id.as_str();
            match &ev.payload {
                LearnerEventPayload::PromptAssigned { .. } => {
                    let count = session_turn_counts.entry(sid).or_insert(0);
                    *count += 1;
                    session_opportunity.insert(sid, format!("{sid}:{}", format_turn_id(*count)));
                }
                LearnerEventPayload::AttemptApplied { evidence, .. }
                | LearnerEventPayload::AttemptSubmitted { evidence, .. }
                | LearnerEventPayload::PromptGivenUp { evidence, .. }
                | LearnerEventPayload::FeedbackSubmitted { evidence, .. } => {
                    let opp = session_opportunity
                        .get(sid)
                        .cloned()
                        .unwrap_or_else(|| format!("{sid}:seq_{}", ev.seq));
                    let tick = ScheduleClockTick::from_millis_floor(ev.server_timestamp_ms);
                    for rec in evidence {
                        let sched_ev = EvidenceEvent {
                            opportunity_id: opp.clone(),
                            lp_id: rec.lp_id.clone(),
                            kind: store_to_schedule_evidence(rec.kind),
                            tick,
                        };
                        if ingestor.ingest(&self.scheduler, &sched_ev).is_ok()
                            && sched_ev.kind.updates_memory()
                        {
                            first_seen_ms
                                .entry(rec.lp_id.clone())
                                .or_insert(ev.server_timestamp_ms);
                        }
                    }
                }
                LearnerEventPayload::SessionStarted { .. }
                | LearnerEventPayload::HintIssued { .. }
                | LearnerEventPayload::ProfileReset { .. }
                | LearnerEventPayload::PreviewCommand { .. } => {}
            }
        }

        (ingestor, first_seen_ms)
    }

    fn select_next_prompt_index(
        &self,
        events: &[StoredEvent],
        session: &ReplayedSession,
        mode: SessionMode,
        server_timestamp_ms: i64,
    ) -> Result<usize, EngineError> {
        let catalog = self.catalog();
        let len = catalog.len();
        let (ingestor, first_seen_ms) = self.replay_scheduler(events);
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);

        let catalog_anchors: BTreeSet<&str> = catalog
            .prompts
            .iter()
            .map(|p| p.anchor_lp.as_str())
            .collect();

        let mut active_lps = Vec::new();
        let mut due_items = Vec::new();
        let mut total_reviews = 0u64;
        let mut total_errors = 0u64;
        for (lp_id, rec) in ingestor.records() {
            total_reviews = total_reviews.saturating_add(rec.review_count);
            total_errors = total_errors.saturating_add(rec.unaided_error_count);
            if !catalog_anchors.contains(lp_id.as_str()) {
                continue;
            }
            active_lps.push(ActiveLp {
                lp_id: lp_id.clone(),
                state: rec.state,
                last_review_at: rec.last_review_at,
                raw_due_at: rec.raw_due_at,
                next_eligible_at: rec.next_eligible_at,
                utility: 1.0,
            });
            due_items.push(DueDebtItem {
                state: &rec.state,
                last_review_at: rec.last_review_at,
                due_at: rec.raw_due_at,
                expected_active_secs: DEFAULT_EXPECTED_ACTIVE_SECS,
            });
        }

        let shift = (self.seed.value() % (len as u64)) as usize;
        let mut seen_new_lps = BTreeSet::new();
        let mut eligible_new_lps = Vec::new();
        for (idx, spec) in catalog.prompts.iter().enumerate() {
            let lp_id = spec.anchor_lp.as_str();
            if ingestor.record(lp_id).is_some() || !seen_new_lps.insert(lp_id) {
                continue;
            }
            let rot_idx = (idx + len - shift) % len;
            let last_served = session
                .last_served_turn_by_prompt
                .get(spec.prompt_id.as_str())
                .copied()
                .unwrap_or(0);
            // Recently given-up unrecorded prompts sort behind never-served prompts without
            // removing them from eligibility.
            let utility = 1.0 / (1.0 + (last_served as f64));
            eligible_new_lps.push(CandidateNewLp {
                lp_id: lp_id.to_owned(),
                macro_kind: LpMacroKind::Grammar,
                utility,
                is_tail: false,
                unlocked_at: ScheduleClockTick::from_secs(rot_idx as i64),
            });
        }

        let projected_7d_debt_min = project_7d_debt_minutes(
            &self.scheduler,
            &due_items,
            now,
            DEFAULT_LAPSE_COST_MULTIPLIER,
        )
        .unwrap_or(0.0);
        // `srs-scheduler.md` §4.1: smooth lapse rate with a 10-probe prior at lambda_0 = 0.10
        // so a single early miss does not immediately freeze new-LP introduction.
        let recent_lapse_rate = (LAPSE_PRIOR_RATE * LAPSE_PRIOR_PSEUDOCOUNT
            + (total_errors as f64))
            / (LAPSE_PRIOR_PSEUDOCOUNT + (total_reviews as f64));
        let new_introduced_today = first_seen_ms
            .iter()
            .filter(|(lp_id, ts)| {
                catalog_anchors.contains(lp_id.as_str()) && ts.div_euclid(MS_PER_DAY) == today
            })
            .count() as u32;
        let new_base_override = match mode {
            SessionMode::Practice => None,
            SessionMode::Review | SessionMode::Consolidation => Some(0),
        };

        let selection = select_action(
            &self.scheduler,
            &self.selector_config,
            &kg_schedule::SelectionInput {
                now,
                approved_content_count: len,
                active_lps: &active_lps,
                eligible_new_lps: &eligible_new_lps,
                debt_budget: DebtBudget {
                    projected_7d_debt_min,
                    daily_budget_min: DEFAULT_DAILY_BUDGET_MIN,
                    recent_lapse_rate,
                    new_base_override,
                },
                new_introduced_today,
                tail_cursor: TailFairnessCursor::new(),
            },
        )
        .map_err(|_| EngineError::InvalidInput("scheduler selection failed".to_owned()))?;

        let target_lp = match selection.action {
            ScheduledAction::DueReview { lp_id, .. }
            | ScheduledAction::IntroduceNew { lp_id, .. }
            | ScheduledAction::EarlyConsolidation { lp_id, .. } => Some(lp_id),
            ScheduledAction::DeploymentMisconfigured { .. } => None,
        };

        if let Some(lp_id) = target_lp {
            let matching_anchor = catalog
                .prompts
                .iter()
                .enumerate()
                .filter(|(_, p)| p.anchor_lp.as_str() == lp_id)
                .min_by_key(|(idx, p)| {
                    (
                        session
                            .last_served_turn_by_prompt
                            .get(p.prompt_id.as_str())
                            .copied()
                            .unwrap_or(0),
                        (idx + len - shift) % len,
                    )
                })
                .map(|(idx, _)| idx);
            if let Some(idx) = matching_anchor {
                return Ok(idx);
            }
        }

        Ok((self
            .seed
            .value()
            .wrapping_add(session.prompts_served_in_session)
            % (len as u64)) as usize)
    }

    fn require_event_history(
        projection: &ProfileProjection,
        events: &[StoredEvent],
    ) -> Result<(), EngineError> {
        if projection.last_event_seq > 0 && events.is_empty() {
            return Err(EngineError::InvalidInput(
                "CoreSessionEngine requires event history; dispatch via RpcDispatcher".to_owned(),
            ));
        }
        Ok(())
    }

    fn evaluate_inner(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        Self::require_event_history(projection, events)?;
        let edition_str = self.content_edition().to_owned();

        match cmd {
            EngineCommand::SessionNext { session_id, mode } => {
                let mut replayed = self.replay_session(events, session_id);
                let existing = projection.sessions.get(session_id);

                if self.catalog().is_empty() {
                    let core_state = SessionState::new(self.edition.clone());
                    let req = RequestId::new(request_id.to_string()).map_err(|_| {
                        EngineError::InvalidInput("invalid request_id UUID".to_owned())
                    })?;
                    let env = CommandEnvelope {
                        request_id: req,
                        session_rev: SessionRev(0),
                        command: Command::SessionNext,
                    };
                    let (core_events, core_view) = self
                        .core
                        .reduce(
                            &core_state,
                            &env,
                            ContractClockTick(server_timestamp_ms),
                            self.seed,
                            &self.edition,
                        )
                        .map_err(|_| {
                            EngineError::InvalidInput(
                                "core reducer failed on empty catalog".to_owned(),
                            )
                        })?;
                    let ticket_id = core_events.iter().find_map(|ev| match ev {
                        Event::CorpusTicketRequested { ticket, .. } => {
                            Some(ticket.ticket_id.as_str().to_owned())
                        }
                        _ => None,
                    });
                    let out_events = vec![LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    }];
                    let view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "mode": mode,
                        "content_edition": edition_str,
                        "symbolic_fixture": true,
                        "rubric_points": 0,
                        "status": "no_approved_content",
                        "pending_tickets": core_view.pending_tickets,
                        "corpus_ticket_id": ticket_id,
                        "prompt": null,
                    });
                    return Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    });
                }

                let chosen_idx =
                    self.select_next_prompt_index(events, &replayed, *mode, server_timestamp_ms)?;
                // Drive `kg-core::CoreEngine` to emit the canonical `SessionAdvanced` event
                // and initial `PromptView` contract for the scheduled prompt index.
                let core_state = SessionState::new(self.edition.clone());
                let req = RequestId::new(request_id.to_string())
                    .map_err(|_| EngineError::InvalidInput("invalid request_id UUID".to_owned()))?;
                let env = CommandEnvelope {
                    request_id: req,
                    session_rev: SessionRev(0),
                    command: Command::SessionNext,
                };
                let (core_events, core_view) = self
                    .core
                    .reduce(
                        &core_state,
                        &env,
                        ContractClockTick(server_timestamp_ms),
                        Seed(chosen_idx as u64),
                        &self.edition,
                    )
                    .map_err(|_| {
                        EngineError::InvalidInput("core reducer failed on session.next".to_owned())
                    })?;
                let prompt_id = core_events
                    .iter()
                    .find_map(|ev| match ev {
                        Event::SessionAdvanced { prompt_id, .. } => {
                            Some(prompt_id.as_str().to_owned())
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        EngineError::InvalidInput("core reducer did not assign a prompt".to_owned())
                    })?;
                let spec = self.prompt_spec(&prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(
                        "active prompt unavailable in current catalog".to_owned(),
                    )
                })?;

                replayed.turn_count += 1;
                let turn_id = format_turn_id(replayed.turn_count);
                let target_lp_ids = self
                    .lattices
                    .get(&prompt_id)
                    .map(|(lat, _)| {
                        lat.all_target_lps()
                            .into_iter()
                            .map(|lp| lp.0)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;

                let mut out_events = Vec::new();
                if existing.is_none() {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    });
                }
                out_events.push(LearnerEventPayload::PromptAssigned {
                    session_id: session_id.clone(),
                    prompt_id,
                    target_lp_ids,
                    is_symbolic_fixture: is_symbolic,
                });

                let more_needed = core_view
                    .active_prompt
                    .as_ref()
                    .map(|p| p.more_needed)
                    .unwrap_or(!spec.slots.is_empty());
                let prompt_obj =
                    build_pre_close_prompt_json(&turn_id, spec, &[], more_needed, 0, None);
                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "mode": mode,
                    "content_edition": edition_str,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                    "prompt": prompt_obj,
                });

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::AttemptApply { session_id, input } => {
                let mut replayed = self.replay_session(events, session_id);
                let active =
                    replayed
                        .active
                        .as_mut()
                        .ok_or_else(|| EngineError::NoActivePrompt {
                            session_id: session_id.clone(),
                        })?;
                let spec = self.prompt_spec(&active.prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(
                        "active prompt unavailable in current catalog".to_owned(),
                    )
                })?;
                let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;

                let (accepted, duplicate_noop, feedback_code, filled_slot_ids, delta, journal) =
                    if is_symbolic_lone_fragment(input) {
                        (
                            false,
                            false,
                            "REJECT_LONE_FRAGMENT",
                            Vec::new(),
                            Vec::new(),
                            CoreJournalEntry::LoneFragment,
                        )
                    } else if active.ready_to_submit() {
                        (
                            false,
                            true,
                            "NOOP_ALREADY_COMPLETED",
                            Vec::new(),
                            Vec::new(),
                            CoreJournalEntry::NoOp,
                        )
                    } else {
                        let before = active.session.evidence().clone();
                        let turn = active.session.submit(input);
                        let delta = evidence_delta(&before, &turn.cumulative_evidence);
                        let (acc, dup, slots) = match &turn.outcome {
                            TurnOutcome::Filled { filled_slots, .. } => (
                                true,
                                false,
                                filled_slots.iter().map(|s| s.0.clone()).collect(),
                            ),
                            TurnOutcome::AlreadyFilledNoOp { .. } => (false, true, Vec::new()),
                            TurnOutcome::SessionAlreadyFinalized { .. } => {
                                (false, true, Vec::new())
                            }
                            _ => (false, false, Vec::new()),
                        };
                        let code = outcome_feedback_code(&turn.outcome);
                        (
                            acc,
                            dup,
                            code,
                            slots,
                            delta,
                            CoreJournalEntry::Input {
                                input: input.clone(),
                            },
                        )
                    };

                let mut out_events = Vec::new();
                if filled_slot_ids.is_empty() {
                    out_events.push(LearnerEventPayload::AttemptApplied {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        slot_id: None,
                        accepted,
                        display_mask: journal.encode(),
                        evidence: delta,
                    });
                } else {
                    let mut remaining_delta = Some(delta);
                    for (idx, sid) in filled_slot_ids.into_iter().enumerate() {
                        out_events.push(LearnerEventPayload::AttemptApplied {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            slot_id: Some(sid),
                            accepted: true,
                            display_mask: if idx == 0 {
                                journal.encode()
                            } else {
                                String::new()
                            },
                            evidence: remaining_delta.take().unwrap_or_default(),
                        });
                    }
                }

                let lv = active.session.learner_view();
                let ready = active.ready_to_submit();
                let status = if ready {
                    "ready_to_submit"
                } else {
                    "in_progress"
                };
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": active.turn_id,
                    "accepted": accepted,
                    "duplicate_noop": duplicate_noop,
                    "status": status,
                    "feedback_code": feedback_code,
                    "placed_fragments": lv.placed_fragments,
                    "more_needed": !ready,
                    "ready_to_submit": ready,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                attach_register_fields(&mut view, spec.required_register, active.locked_register());

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::AttemptSubmit { session_id, input } => {
                let mut replayed = self.replay_session(events, session_id);
                let active =
                    replayed
                        .active
                        .as_mut()
                        .ok_or_else(|| EngineError::NoActivePrompt {
                            session_id: session_id.clone(),
                        })?;
                let spec = self.prompt_spec(&active.prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(
                        "active prompt unavailable in current catalog".to_owned(),
                    )
                })?;
                let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;

                let mut out_events = Vec::new();
                let (feedback_code, delta, score_delta) = if active.ready_to_submit() {
                    out_events.push(LearnerEventPayload::AttemptSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        completed: true,
                        display_mask: String::new(),
                        evidence: Vec::new(),
                    });
                    ("ATTEMPT_COMPLETED", Vec::new(), 0)
                } else if let Some(raw) = input
                    && !raw.trim().is_empty()
                {
                    if is_symbolic_lone_fragment(raw) {
                        out_events.push(LearnerEventPayload::AttemptSubmitted {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            completed: false,
                            display_mask: CoreJournalEntry::LoneFragment.encode(),
                            evidence: Vec::new(),
                        });
                        ("REJECT_LONE_FRAGMENT", Vec::new(), 0)
                    } else {
                        let before = active.session.evidence().clone();
                        let turn = active.session.submit(raw);
                        let delta = evidence_delta(&before, &turn.cumulative_evidence);
                        let completed = active.ready_to_submit();
                        let journal = CoreJournalEntry::Input { input: raw.clone() }.encode();

                        if let TurnOutcome::Filled { filled_slots, .. } = &turn.outcome {
                            for (idx, sid) in filled_slots.iter().enumerate() {
                                out_events.push(LearnerEventPayload::AttemptApplied {
                                    session_id: session_id.clone(),
                                    prompt_id: active.prompt_id.clone(),
                                    slot_id: Some(sid.0.clone()),
                                    accepted: true,
                                    display_mask: if idx == 0 {
                                        journal.clone()
                                    } else {
                                        String::new()
                                    },
                                    evidence: Vec::new(),
                                });
                            }
                            out_events.push(LearnerEventPayload::AttemptSubmitted {
                                session_id: session_id.clone(),
                                prompt_id: active.prompt_id.clone(),
                                completed,
                                display_mask: String::new(),
                                evidence: delta.clone(),
                            });
                        } else {
                            out_events.push(LearnerEventPayload::AttemptSubmitted {
                                session_id: session_id.clone(),
                                prompt_id: active.prompt_id.clone(),
                                completed,
                                display_mask: journal,
                                evidence: delta.clone(),
                            });
                        }

                        let code = if completed {
                            "ATTEMPT_COMPLETED"
                        } else {
                            outcome_feedback_code(&turn.outcome)
                        };
                        (code, delta, turn.score_delta)
                    }
                } else {
                    out_events.push(LearnerEventPayload::AttemptSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        completed: false,
                        display_mask: CoreJournalEntry::NoOp.encode(),
                        evidence: Vec::new(),
                    });
                    ("INCOMPLETE_ATTEMPT", Vec::new(), 0)
                };

                let completed = active.ready_to_submit();
                let lv = active.session.learner_view();
                let view = if completed {
                    let closure_evidence = evidence_map_to_records(active.session.evidence());
                    json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": active.turn_id,
                        "prompt_id": active.prompt_id,
                        "completed": true,
                        "status": "completed",
                        "feedback_code": feedback_code,
                        "placed_fragments": lv.placed_fragments,
                        "completed_sentence": lv.completed_sentence.unwrap_or_else(|| active.session.render_partial_display()),
                        "more_needed": false,
                        "score_delta": score_delta,
                        "recorded_evidence": delta,
                        "closure_evidence": closure_evidence,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    })
                } else {
                    let mut v = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": active.turn_id,
                        "completed": false,
                        "status": "in_progress",
                        "feedback_code": feedback_code,
                        "placed_fragments": lv.placed_fragments,
                        "more_needed": true,
                        "ready_to_submit": false,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });
                    attach_register_fields(
                        &mut v,
                        spec.required_register,
                        active.locked_register(),
                    );
                    v
                };

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionHint { session_id } => {
                let mut replayed = self.replay_session(events, session_id);
                let active =
                    replayed
                        .active
                        .as_mut()
                        .ok_or_else(|| EngineError::NoActivePrompt {
                            session_id: session_id.clone(),
                        })?;
                let is_symbolic = self
                    .prompt_spec(&active.prompt_id)
                    .is_some_and(|s| s.fixture_kind == FixtureKind::SymbolicFixture);

                let applied = active.apply_next_hint();
                let hint_level = active.hints_used;
                let cue_code = if applied {
                    format!("HINT_LEVEL_{hint_level}")
                } else {
                    "NO_MORE_HINTS".to_owned()
                };
                let ready = active.ready_to_submit();

                let out_events = if applied {
                    vec![LearnerEventPayload::HintIssued {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        hint_level,
                    }]
                } else {
                    // `kg-store::commit_command` requires at least one domain event.
                    vec![LearnerEventPayload::AttemptApplied {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        slot_id: None,
                        accepted: false,
                        display_mask: CoreJournalEntry::NoOp.encode(),
                        evidence: Vec::new(),
                    }]
                };

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": active.turn_id,
                    "hint_level": hint_level,
                    "hint_applied": applied,
                    "cue_code": cue_code,
                    "status": if ready { "ready_to_submit" } else { "in_progress" },
                    "more_needed": !ready,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionGiveUp { session_id } => {
                let mut replayed = self.replay_session(events, session_id);
                let active =
                    replayed
                        .active
                        .as_mut()
                        .ok_or_else(|| EngineError::NoActivePrompt {
                            session_id: session_id.clone(),
                        })?;
                let is_symbolic = self
                    .prompt_spec(&active.prompt_id)
                    .is_some_and(|s| s.fixture_kind == FixtureKind::SymbolicFixture);

                let before = active.session.evidence().clone();
                let after = active.session.give_up();
                let delta = evidence_delta(&before, &after);
                let closure_evidence = evidence_map_to_records(&after);

                let out_events = vec![LearnerEventPayload::PromptGivenUp {
                    session_id: session_id.clone(),
                    prompt_id: active.prompt_id.clone(),
                    evidence: delta.clone(),
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": active.turn_id,
                    "prompt_id": active.prompt_id,
                    "given_up": true,
                    "status": "given_up",
                    "feedback_code": "ATTEMPT_GIVEN_UP",
                    "recorded_evidence": delta,
                    "closure_evidence": closure_evidence,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::FeedbackSubmit {
                session_id,
                turn_id,
                prompt_id,
                kind,
                note,
            } => {
                let mut replayed = self.replay_session(events, session_id);
                let is_symbolic = self.is_all_symbolic();

                if let Some(tid) = turn_id {
                    let (resolved_prompt_id, is_closed) =
                        replayed.turns.get(tid.as_str()).cloned().ok_or_else(|| {
                            EngineError::InvalidInput("unknown turn_id".to_owned())
                        })?;
                    let ticket_id = format!("tkt_{tid}_{server_timestamp_ms}");

                    let (evidence, abstained) = if *kind == FeedbackKind::UnseenAltChallenge {
                        if !is_closed
                            && let Some(active) = replayed.active.as_mut()
                            && active.turn_id == *tid
                        {
                            let before = active.session.evidence().clone();
                            let _ = active.session.challenge_unseen_alt(note.as_deref());
                            let delta = evidence_delta(&before, active.session.evidence());
                            (delta, true)
                        } else if let Some((lat, _)) = self.lattices.get(&resolved_prompt_id) {
                            let ev = lat
                                .all_target_lps()
                                .into_iter()
                                .map(|lp| LpEvidenceRecord {
                                    lp_id: lp.0,
                                    kind: StoreEvidenceKind::AbstainUnseenAlt,
                                })
                                .collect();
                            (ev, false)
                        } else {
                            (Vec::new(), false)
                        }
                    } else {
                        (Vec::new(), false)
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
                        "abstained": abstained,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });

                    Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    })
                } else {
                    let pid = prompt_id.as_deref().ok_or_else(|| {
                        EngineError::InvalidInput("turn_id or prompt_id is required".to_owned())
                    })?;
                    let is_currently_active =
                        replayed.active.as_ref().is_some_and(|a| a.prompt_id == pid);
                    // Never resolve an active prompt by caller-supplied `prompt_id` (no oracle).
                    let evidence = if *kind == FeedbackKind::UnseenAltChallenge
                        && !is_currently_active
                        && replayed.has_closed_prompt(pid)
                        && let Some((lat, _)) = self.lattices.get(pid)
                    {
                        lat.all_target_lps()
                            .into_iter()
                            .map(|lp| LpEvidenceRecord {
                                lp_id: lp.0,
                                kind: StoreEvidenceKind::AbstainUnseenAlt,
                            })
                            .collect()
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
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });

                    Ok(EngineOutput {
                        content_edition: edition_str,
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
    ) -> Value {
        let is_symbolic = self.is_all_symbolic();
        match projection.sessions.get(session_id) {
            Some(sess) => {
                let replayed = self.replay_session(events, session_id);
                let active_prompt = replayed.active.as_ref().and_then(|active| {
                    let spec = self.prompt_spec(&active.prompt_id)?;
                    let lv = active.session.learner_view();
                    let ready = active.ready_to_submit();
                    Some(build_pre_close_prompt_json(
                        &active.turn_id,
                        spec,
                        &lv.placed_fragments,
                        !ready,
                        active.hints_used,
                        active.locked_register(),
                    ))
                });
                json!({
                    "session_id": session_id,
                    "session_rev": current_session_rev,
                    "exists": true,
                    "content_edition": sess.content_edition,
                    "active_prompt": active_prompt,
                    "prompts_completed": sess.prompts_completed,
                    "given_up_count": sess.given_up_count,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                })
            }
            None => json!({
                "session_id": session_id,
                "session_rev": current_session_rev,
                "exists": false,
                "content_edition": self.content_edition(),
                "active_prompt": null,
                "prompts_completed": 0,
                "given_up_count": 0,
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            }),
        }
    }

    fn summary_inner(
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
        let (ingestor, _) = self.replay_scheduler(events);
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let due_lp_count = ingestor
            .records()
            .values()
            .filter(|rec| now >= rec.raw_due_at && now >= rec.next_eligible_at)
            .count();
        let next_due_at_ms = ingestor
            .records()
            .values()
            .map(|rec| {
                rec.raw_due_at
                    .max(rec.next_eligible_at)
                    .as_millis_saturating()
            })
            .min();

        json!({
            "profile_id": projection.profile_id,
            "content_edition": self.content_edition(),
            "symbolic_fixture": self.is_all_symbolic(),
            "rubric_points": 0,
            "last_event_seq": projection.last_event_seq,
            "total_events": projection.total_events,
            "session_count": projection.sessions.len(),
            "total_prompts_completed": total_prompts_completed,
            "feedback_submitted": projection.feedback_submitted,
            "lp_evidence": projection.lp_evidence,
            "scheduler": {
                "arm": self.scheduler.arm_id(),
                "tracked_lp_count": ingestor.records().len(),
                "due_lp_count": due_lp_count,
                "next_due_at_ms": next_due_at_ms,
            },
        })
    }
}

impl SessionEngine for CoreSessionEngine {
    fn content_edition(&self) -> &str {
        self.edition.edition.as_str()
    }

    fn evaluate(
        &self,
        projection: &ProfileProjection,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate_inner(
            projection,
            &[],
            Uuid::nil(),
            cmd,
            next_session_rev,
            server_timestamp_ms,
        )
    }

    fn evaluate_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate_inner(
            projection,
            events,
            request_id,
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
        self.resume_inner(projection, &[], session_id, current_session_rev)
    }

    fn build_resume_view_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        self.resume_inner(projection, events, session_id, current_session_rev)
    }

    fn build_profile_summary(&self, projection: &ProfileProjection) -> Value {
        self.summary_inner(projection, &[], 0)
    }

    fn build_profile_summary_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        server_timestamp_ms: i64,
    ) -> Value {
        self.summary_inner(projection, events, server_timestamp_ms)
    }
}

fn build_pre_close_prompt_json(
    turn_id: &str,
    spec: &PromptSpec,
    placed_fragments: &[String],
    more_needed: bool,
    hints_used: u32,
    locked_register: Option<&str>,
) -> Value {
    let mut obj = json!({
        "turn_id": turn_id,
        "cue_code": spec.prompt_token,
        "status": if more_needed { "in_progress" } else { "ready_to_submit" },
        "placed_fragments": placed_fragments,
        "more_needed": more_needed,
        "ready_to_submit": !more_needed,
        "hints_used": hints_used,
        "band": spec.band,
        "fixture_kind": spec.fixture_kind,
        "rubric_points_eligible": spec.fixture_kind.rubric_points_eligible(),
    });
    attach_register_fields(&mut obj, spec.required_register, locked_register);
    obj
}

fn attach_register_fields(
    obj: &mut Value,
    required: Option<RegisterFormality>,
    locked: Option<&str>,
) {
    let Some(map) = obj.as_object_mut() else {
        return;
    };
    if let Some(req) = required {
        map.insert("required_register".to_owned(), json!(req));
    }
    if let Some(reg) = locked {
        map.insert("locked_register".to_owned(), json!(reg));
    }
}

fn apply_journal_entry(session: &mut GradeSession, entry: &CoreJournalEntry) {
    match entry {
        CoreJournalEntry::Input { input } => {
            let _ = session.submit(input);
        }
        CoreJournalEntry::LoneFragment | CoreJournalEntry::NoOp => {}
    }
}

fn is_symbolic_lone_fragment(raw_input: &str) -> bool {
    raw_input.trim().starts_with("sym_frag_")
}

fn outcome_feedback_code(outcome: &TurnOutcome) -> &'static str {
    match outcome {
        TurnOutcome::Filled { .. } => "SLOT_FILLED",
        TurnOutcome::AlreadyFilledNoOp { .. } => "NOOP_ALREADY_FILLED",
        TurnOutcome::EmptyInputNoOp => "NOOP_EMPTY_INPUT",
        TurnOutcome::SessionAlreadyFinalized { .. } => "NOOP_ALREADY_COMPLETED",
        TurnOutcome::RejectedRegisterMismatch { .. } => "REJECT_REGISTER_MISMATCH",
        TurnOutcome::RejectedBranchConflict { .. } => "REJECT_BRANCH_CONFLICT",
        TurnOutcome::RejectedContrastNearMiss { .. } => "REJECT_CONTRAST_NEAR_MISS",
        TurnOutcome::RejectedOrderingViolation { .. } => "REJECT_ORDERING_VIOLATION",
        TurnOutcome::RejectedLoneFragment { .. } => "REJECT_LONE_FRAGMENT",
        TurnOutcome::Unrecognized { .. } => "REJECT_UNMATCHED_TOKEN",
    }
}

fn map_register(reg: RegisterFormality) -> Register {
    match reg {
        RegisterFormality::Casual => Register::Casual,
        RegisterFormality::Polite => Register::Polite,
        RegisterFormality::Formal => Register::Formal,
        RegisterFormality::Written => Register::Written,
        RegisterFormality::Kenjougo => Register::Kenjougo,
        RegisterFormality::Sonkeigo => Register::Sonkeigo,
    }
}

fn grade_to_store_evidence(kind: GradeEvidenceKind) -> StoreEvidenceKind {
    match kind {
        GradeEvidenceKind::UnaidedCorrect => StoreEvidenceKind::UnaidedCorrect,
        GradeEvidenceKind::UnaidedError => StoreEvidenceKind::UnaidedError,
        GradeEvidenceKind::AssistedOrHint => StoreEvidenceKind::AssistedOrHint,
        GradeEvidenceKind::ExposedOnly => StoreEvidenceKind::ExposedOnly,
        GradeEvidenceKind::Unobserved => StoreEvidenceKind::Unobserved,
        GradeEvidenceKind::AbstainUnseenAlt => StoreEvidenceKind::AbstainUnseenAlt,
    }
}

fn store_to_schedule_evidence(kind: StoreEvidenceKind) -> ScheduleEvidenceKind {
    match kind {
        StoreEvidenceKind::UnaidedCorrect => ScheduleEvidenceKind::UnaidedCorrect,
        StoreEvidenceKind::UnaidedError => ScheduleEvidenceKind::UnaidedError,
        StoreEvidenceKind::AssistedOrHint => ScheduleEvidenceKind::AssistedOrHint,
        StoreEvidenceKind::ExposedOnly => ScheduleEvidenceKind::ExposedOnly,
        StoreEvidenceKind::Unobserved => ScheduleEvidenceKind::Unobserved,
        StoreEvidenceKind::AbstainUnseenAlt => ScheduleEvidenceKind::AbstainUnseenAlt,
    }
}

fn evidence_delta(
    before: &BTreeMap<GradeLpId, GradeEvidenceKind>,
    after: &BTreeMap<GradeLpId, GradeEvidenceKind>,
) -> Vec<LpEvidenceRecord> {
    after
        .iter()
        .filter(|(lp, kind)| before.get(*lp) != Some(*kind))
        .map(|(lp, kind)| LpEvidenceRecord {
            lp_id: lp.0.clone(),
            kind: grade_to_store_evidence(*kind),
        })
        .collect()
}

fn evidence_map_to_records(map: &BTreeMap<GradeLpId, GradeEvidenceKind>) -> Vec<LpEvidenceRecord> {
    map.iter()
        .map(|(lp, kind)| LpEvidenceRecord {
            lp_id: lp.0.clone(),
            kind: grade_to_store_evidence(*kind),
        })
        .collect()
}

fn prompt_spec_to_lattice(spec: &PromptSpec) -> RealizationLattice {
    let required_reg = spec.required_register;

    // Identify discontinuous LPs spanning 2+ slots (in the matching register when required).
    let mut lp_slots: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut lp_all_required_reg: BTreeMap<String, bool> = BTreeMap::new();
    for slot in &spec.slots {
        for variant in &slot.variants {
            let matches_req = required_reg.is_none()
                || variant.register.is_none()
                || variant.register == required_reg;
            if !matches_req {
                continue;
            }
            for lp in &variant.probed_lps {
                lp_slots
                    .entry(lp.as_str().to_owned())
                    .or_default()
                    .insert(slot.slot_id.clone());
                let tagged_req = required_reg.is_some() && variant.register == required_reg;
                let entry = lp_all_required_reg
                    .entry(lp.as_str().to_owned())
                    .or_insert(true);
                if !tagged_req {
                    *entry = false;
                }
            }
        }
    }

    let mut bound_lps = BTreeSet::new();
    let mut lp_bindings = Vec::new();
    for (lp_id, slots) in &lp_slots {
        if slots.len() >= 2 {
            bound_lps.insert(lp_id.clone());
            let mut required_branch = BTreeMap::new();
            if let Some(req) = required_reg
                && lp_all_required_reg.get(lp_id).copied().unwrap_or(false)
            {
                required_branch.insert(
                    "register".to_owned(),
                    map_register(req).as_branch_value().to_owned(),
                );
            }
            lp_bindings.push(LpSpanBinding {
                lp_id: GradeLpId::new(lp_id.clone()),
                required_slots: slots.iter().cloned().map(SlotId::new).collect(),
                required_branch,
            });
        }
    }

    let register_policy = match required_reg {
        None => RegisterPolicy::Any,
        Some(req) => {
            let mut contrast_lps = BTreeSet::new();
            let mut fallback_lps = BTreeSet::new();
            for slot in &spec.slots {
                let mut target = BTreeSet::new();
                let mut other = BTreeSet::new();
                for variant in &slot.variants {
                    if variant.register == Some(req) {
                        for lp in &variant.probed_lps {
                            target.insert(lp.as_str().to_owned());
                        }
                    } else {
                        for lp in &variant.probed_lps {
                            other.insert(lp.as_str().to_owned());
                        }
                    }
                }
                for lp in target.difference(&other) {
                    contrast_lps.insert(lp.clone());
                }
                fallback_lps.extend(target);
            }
            let blamed = if contrast_lps.is_empty() {
                fallback_lps
            } else {
                contrast_lps
            };
            RegisterPolicy::Required {
                required: map_register(req),
                required_target_lps: blamed.into_iter().map(GradeLpId::new).collect(),
            }
        }
    };

    let slots = spec
        .slots
        .iter()
        .enumerate()
        .map(|(idx, slot)| {
            let realizations = slot
                .variants
                .iter()
                .enumerate()
                .map(|(v_idx, variant)| Realization {
                    id: RealizationId::new(format!("{}_{v_idx}", slot.slot_id)),
                    accepted_surfaces: vec![variant.accepted_token.clone()],
                    canonical_display: variant.display_token.clone(),
                    register: variant.register.map(map_register),
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: variant
                        .probed_lps
                        .iter()
                        .filter(|lp| !bound_lps.contains(lp.as_str()))
                        .map(|lp| GradeLpId::new(lp.as_str().to_owned()))
                        .collect(),
                    exposed_lps: Vec::new(),
                    is_contrast_near_miss: false,
                    contrast_failed_lps: Vec::new(),
                    contrast_code: None,
                })
                .collect();

            SlotSpec {
                id: SlotId::new(slot.slot_id.clone()),
                display_order: idx,
                optional: false,
                placeholder: "[___]".to_owned(),
                requires_bound_host: true,
                realizations,
            }
        })
        .collect();

    RealizationLattice {
        lattice_id: spec.prompt_id.as_str().to_owned(),
        is_symbolic_fixture: spec.fixture_kind == FixtureKind::SymbolicFixture,
        register_policy,
        terminal_punctuation: String::new(),
        slots,
        ordering: Vec::new(),
        lp_bindings,
    }
}
