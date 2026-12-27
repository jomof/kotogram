use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{
    AttemptId, ClockTick, Command, CommandEnvelope, ContractError, CorpusNeed, CorpusTicket,
    EditionRef, Event, EvidenceKind, EvidenceRecord, FeedbackCategory, FixtureKind, LpId,
    NoOpReason, PlacedFragment, PromptId, Reducer, RegisterFormality, RejectReason, RequestId,
    Seed, SessionRev, StudyActivityMode, View, VocabEvidenceKind, VocabItemId,
};
use kg_grade::{
    evidence_map_to_contract_records, GradeSession, LpId as GradeLpId, Realization, RealizationId,
    RealizationLattice, Register, RegisterPolicy, SlotId as GradeSlotId, SlotSpec as GradeSlotSpec,
    TurnOutcome, ASSISTED_PARTIAL_CREDIT_BPS, FULL_ONE_SHOT_CREDIT_BPS,
    ITERATIVE_PARTIAL_CREDIT_BPS,
};

use crate::catalog::{PromptCatalog, PromptSpec};
use crate::state::{
    apply_events, project_view_with_vocab, ActiveAttemptState, ActiveVocabAttemptState,
    SessionState,
};
use crate::vocab::{grade_vocab_input, VocabCatalog, VocabGradeOutcome};

/// Error returned by the pure reducer on concurrency conflict or inconsistent state.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ReduceError {
    #[error("session_rev conflict: expected {expected}, got {actual}")]
    SessionRevConflict {
        expected: SessionRev,
        actual: SessionRev,
    },

    #[error("active prompt {prompt_id} not found in catalog")]
    MissingCatalogPrompt { prompt_id: PromptId },

    #[error("active vocab item {vocab_item_id} not found in vocab catalog")]
    MissingVocabItem { vocab_item_id: VocabItemId },

    #[error("invalid realization lattice for prompt {prompt_id}: {reason}")]
    InvalidLattice { prompt_id: PromptId, reason: String },

    #[error("contract error: {0}")]
    Contract(#[from] ContractError),
}

/// Pure deterministic engine implementing `kg_contracts::Reducer`.
///
/// Delegates attempt grading, partial-credit slot locking, full-sentence retype,
/// contrast near-miss attribution, give-up, and unseen-alt abstention to
/// `kg_grade::GradeSession`.
///
/// Note on idempotency: `kg-core` deduplicates repeated `request_id`s purely from
/// the event-sourced `SessionState::seen_request_ids` set (returning zero new events
/// and the current `View` so retried RPCs never double-credit). Persistent payload-hash
/// `IDEMPOTENCY_CONFLICT` checking for mismatched commands with the same `request_id`
/// belongs in `kg-store`.
#[derive(Debug, Clone)]
pub struct CoreEngine {
    catalog: PromptCatalog,
    lattices: BTreeMap<PromptId, RealizationLattice>,
    vocab_catalog: VocabCatalog,
}

impl CoreEngine {
    pub fn new(catalog: PromptCatalog) -> Self {
        Self {
            catalog,
            lattices: BTreeMap::new(),
            vocab_catalog: VocabCatalog::empty(),
        }
    }

    pub fn with_empty_catalog() -> Self {
        Self {
            catalog: PromptCatalog::empty(),
            lattices: BTreeMap::new(),
            vocab_catalog: VocabCatalog::empty(),
        }
    }

    /// Attach a standalone vocabulary catalog (`VocabStandalone` / `MixedInterleaved`).
    pub fn with_vocab_catalog(mut self, vocab_catalog: VocabCatalog) -> Self {
        self.vocab_catalog = vocab_catalog;
        self
    }

    pub fn vocab_catalog(&self) -> &VocabCatalog {
        &self.vocab_catalog
    }

    /// Construct a `CoreEngine` with validated full [`RealizationLattice`] overrides
    /// keyed by [`PromptId`]. Prompts without an explicit entry lower from `PromptSpec`.
    pub fn with_lattices(
        catalog: PromptCatalog,
        lattices: BTreeMap<PromptId, RealizationLattice>,
    ) -> Result<Self, ReduceError> {
        for (prompt_id, lattice) in &lattices {
            validate_lattice(prompt_id, lattice)?;
        }
        Ok(Self {
            catalog,
            lattices,
            vocab_catalog: VocabCatalog::empty(),
        })
    }

    /// Validate and register a full [`RealizationLattice`] for `prompt_id`.
    pub fn register_lattice(
        &mut self,
        prompt_id: PromptId,
        lattice: RealizationLattice,
    ) -> Result<(), ReduceError> {
        validate_lattice(&prompt_id, &lattice)?;
        self.lattices.insert(prompt_id, lattice);
        Ok(())
    }

    pub fn catalog(&self) -> &PromptCatalog {
        &self.catalog
    }

    pub fn lattice_for(&self, prompt_id: &PromptId) -> Option<&RealizationLattice> {
        self.lattices.get(prompt_id)
    }

    /// Project the learner-safe `View`, using registered lattices for canonical display
    /// ordering and optional-slot `more_needed` accuracy.
    pub fn project_view(&self, state: &SessionState) -> View {
        project_view_with_catalogs(state, &self.catalog, &self.lattices, &self.vocab_catalog)
    }

    /// Reconstruct the current attempt's [`GradeSession`] from event-sourced state.
    pub fn active_grade_session(
        &self,
        state: &SessionState,
    ) -> Result<Option<GradeSession>, ReduceError> {
        active_grade_session(&self.catalog, &self.lattices, state)
    }
}

impl Reducer for CoreEngine {
    type State = SessionState;
    type Error = ReduceError;

    fn reduce(
        &self,
        state: &Self::State,
        cmd: &CommandEnvelope,
        clock: ClockTick,
        seed: Seed,
        edition: &EditionRef,
    ) -> Result<(Vec<Event>, View), Self::Error> {
        reduce_with_catalogs(
            &self.catalog,
            &self.lattices,
            &self.vocab_catalog,
            state,
            cmd,
            clock,
            seed,
            edition,
        )
    }
}

/// Standalone pure deterministic reducer:
/// `(state, cmd, clock, seed, edition) -> (events, view)` (parameterized by immutable `catalog`).
pub fn reduce(
    catalog: &PromptCatalog,
    state: &SessionState,
    cmd: &CommandEnvelope,
    clock: ClockTick,
    seed: Seed,
    edition: &EditionRef,
) -> Result<(Vec<Event>, View), ReduceError> {
    let empty = BTreeMap::new();
    reduce_with_lattices(catalog, &empty, state, cmd, clock, seed, edition)
}

/// Pure deterministic reducer parameterized by `catalog` and optional full
/// [`RealizationLattice`] overrides keyed by [`PromptId`].
pub fn reduce_with_lattices(
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    state: &SessionState,
    cmd: &CommandEnvelope,
    clock: ClockTick,
    seed: Seed,
    edition: &EditionRef,
) -> Result<(Vec<Event>, View), ReduceError> {
    let empty_vocab = VocabCatalog::empty();
    reduce_with_catalogs(
        catalog,
        lattices,
        &empty_vocab,
        state,
        cmd,
        clock,
        seed,
        edition,
    )
}

/// Pure deterministic reducer parameterized by sentence `catalog`, optional lattice overrides,
/// and standalone `vocab_catalog`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_with_catalogs(
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    vocab_catalog: &VocabCatalog,
    state: &SessionState,
    cmd: &CommandEnvelope,
    clock: ClockTick,
    seed: Seed,
    edition: &EditionRef,
) -> Result<(Vec<Event>, View), ReduceError> {
    // Idempotency check BEFORE session_rev check so retried requests carrying the
    // pre-mutation session_rev succeed safely without duplicating events or score.
    if state.seen_request_ids.contains(&cmd.request_id) {
        return Ok((
            Vec::new(),
            project_view_with_catalogs(state, catalog, lattices, vocab_catalog),
        ));
    }

    // Optimistic concurrency check on session_rev.
    if cmd.session_rev != state.session_rev {
        return Err(ReduceError::SessionRevConflict {
            expected: state.session_rev,
            actual: cmd.session_rev,
        });
    }

    let next_rev = state.session_rev.next();
    let tick_ms = clock.as_millis();
    let req_id = cmd.request_id.clone();

    let events = match &cmd.command {
        Command::SessionSetActivityMode { mode } => vec![Event::ActivityModeChanged {
            session_rev: next_rev,
            request_id: req_id,
            tick_ms,
            mode: *mode,
        }],
        Command::SessionNext => handle_session_next(
            catalog,
            vocab_catalog,
            state,
            next_rev,
            req_id,
            tick_ms,
            seed,
            edition,
        )?,
        Command::SessionResume => vec![Event::SessionResumed {
            session_rev: next_rev,
            request_id: req_id,
            tick_ms,
            active_attempt_id: state
                .active
                .as_ref()
                .map(|a| a.attempt_id.clone())
                .or_else(|| state.active_vocab.as_ref().map(|a| a.attempt_id.clone())),
        }],
        // Incremental romaji/prefix buffering lives in `kg-input`; both commands
        // delegate trimmed surface evaluation directly to `kg_grade::GradeSession`
        // (or whole-word vocab grading when an active standalone vocab turn is open).
        Command::AttemptApply { input } | Command::AttemptSubmit { input } => {
            if let Some(av) = &state.active_vocab {
                handle_vocab_attempt_input(vocab_catalog, av, next_rev, req_id, tick_ms, input)?
            } else {
                handle_attempt_input(catalog, lattices, state, next_rev, req_id, tick_ms, input)?
            }
        }
        Command::SessionHint => {
            if let Some(av) = &state.active_vocab {
                handle_vocab_hint(vocab_catalog, av, next_rev, req_id, tick_ms)?
            } else {
                handle_hint(catalog, state, next_rev, req_id, tick_ms)?
            }
        }
        Command::SessionGiveUp => {
            if let Some(av) = &state.active_vocab {
                handle_vocab_give_up(vocab_catalog, av, next_rev, req_id, tick_ms)?
            } else {
                handle_give_up(catalog, lattices, state, next_rev, req_id, tick_ms)?
            }
        }
        Command::FeedbackSubmit { category, note } => {
            if let Some(av) = &state.active_vocab {
                handle_vocab_feedback(
                    vocab_catalog,
                    av,
                    next_rev,
                    req_id,
                    tick_ms,
                    *category,
                    note.clone(),
                )?
            } else {
                handle_feedback(
                    catalog,
                    lattices,
                    state,
                    next_rev,
                    req_id,
                    tick_ms,
                    *category,
                    note.clone(),
                )?
            }
        }
    };

    let next_state = apply_events(state, &events);
    let view = project_view_with_catalogs(&next_state, catalog, lattices, vocab_catalog);
    Ok((events, view))
}

/// Project the learner-safe `View`, using registered [`RealizationLattice`] entries
/// for canonical display ordering and optional-slot `more_needed` accuracy.
pub fn project_view_with_lattices(
    state: &SessionState,
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
) -> View {
    project_view_with_catalogs(state, catalog, lattices, &VocabCatalog::empty())
}

/// Project the learner-safe `View` using both sentence lattices and `vocab_catalog`.
pub fn project_view_with_catalogs(
    state: &SessionState,
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    vocab_catalog: &VocabCatalog,
) -> View {
    let mut view = project_view_with_vocab(state, catalog, vocab_catalog);
    if let (Some(active), Some(prompt_view)) = (&state.active, &mut view.active_prompt) {
        if let Some(lattice) = lattices.get(&active.prompt_id) {
            if let Ok(session) = replay_grade_session(&active.prompt_id, lattice, active) {
                let mut ordered: Vec<&GradeSlotSpec> = lattice.slots.iter().collect();
                ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
                let mut placed = Vec::new();
                let mut more_needed = false;
                for slot in ordered {
                    if let Some(filled) = session.filled_slots().get(&slot.id) {
                        placed.push(PlacedFragment {
                            slot_id: slot.id.as_str().to_string(),
                            display: filled.canonical_display.clone(),
                        });
                    } else if !slot.optional {
                        more_needed = true;
                    }
                }
                prompt_view.placed_fragments = placed;
                prompt_view.more_needed = more_needed && !active.completed;
                prompt_view.collapsed_partial = session.render_collapsed_partial();
            }
        }
    }
    view
}

/// Reconstruct the active attempt's [`GradeSession`] from event-sourced `SessionState`.
pub fn active_grade_session(
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    state: &SessionState,
) -> Result<Option<GradeSession>, ReduceError> {
    let Some(active) = &state.active else {
        return Ok(None);
    };
    let spec =
        catalog
            .find(&active.prompt_id)
            .ok_or_else(|| ReduceError::MissingCatalogPrompt {
                prompt_id: active.prompt_id.clone(),
            })?;
    let lattice = resolve_lattice(spec, lattices);
    Ok(Some(replay_grade_session(
        &active.prompt_id,
        &lattice,
        active,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn handle_session_next(
    catalog: &PromptCatalog,
    vocab_catalog: &VocabCatalog,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    seed: Seed,
    edition: &EditionRef,
) -> Result<Vec<Event>, ReduceError> {
    let deal_vocab = match state.activity_mode {
        StudyActivityMode::SentenceProduction => false,
        StudyActivityMode::VocabStandalone => true,
        StudyActivityMode::MixedInterleaved => {
            // Pure reducer fallback (no `kg-schedule` link here; `kg-rpc::CoreSessionEngine`
            // runs full D10 dual-track FSRS-7 scheduling). Never deal vocab on Turn 1 or
            // back-to-back while contextual prompts remain available.
            let has_vocab = !vocab_catalog.eligible_items().is_empty();
            if catalog.is_empty() {
                has_vocab
            } else {
                has_vocab && state.prompts_served > 0 && state.active_vocab.is_none()
            }
        }
    };

    if deal_vocab {
        return handle_vocab_next(
            vocab_catalog,
            state,
            next_rev,
            request_id,
            tick_ms,
            seed,
            edition,
        );
    }

    if catalog.is_empty() {
        let mut constraints = BTreeMap::new();
        constraints.insert("reason".to_string(), "empty_catalog_bootstrap".to_string());
        let need = CorpusNeed {
            edition: edition.clone(),
            anchor_lp: LpId::new("sym.lp.bootstrap.root_01")?,
            optional_weighted_due: BTreeMap::new(),
            allowed_support: BTreeSet::new(),
            forbidden_untaught: BTreeSet::new(),
            required_register: None,
            constraints,
            relaxation_level: kg_contracts::RelaxationLevel::Strict,
        };
        let ticket = CorpusTicket::new_queued(need, FixtureKind::SymbolicFixture, tick_ms)?;
        return Ok(vec![Event::CorpusTicketRequested {
            session_rev: next_rev,
            request_id,
            tick_ms,
            ticket,
        }]);
    }

    let idx = (seed.value().wrapping_add(state.prompts_served) % (catalog.len() as u64)) as usize;
    let spec = &catalog.prompts[idx];
    let attempt_num = state.prompts_served + 1;
    let attempt_id = AttemptId::new(format!("att_{}_{}", seed.value(), attempt_num))?;

    Ok(vec![Event::SessionAdvanced {
        session_rev: next_rev,
        request_id,
        tick_ms,
        edition: edition.clone(),
        attempt_id,
        prompt_id: spec.prompt_id.clone(),
        fixture_kind: spec.fixture_kind,
        seed,
    }])
}

fn handle_attempt_input(
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    raw_input: &str,
) -> Result<Vec<Event>, ReduceError> {
    let Some(active) = &state.active else {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: None,
            reason: NoOpReason::NoActiveAttempt,
        }]);
    };

    if active.completed {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyCompleted,
        }]);
    }

    let token = raw_input.trim();
    if token.is_empty() {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::EmptyInput,
        }]);
    }

    let spec =
        catalog
            .find(&active.prompt_id)
            .ok_or_else(|| ReduceError::MissingCatalogPrompt {
                prompt_id: active.prompt_id.clone(),
            })?;

    // Prompt-independent lone-fragment guard for symbolic smoke tokens (decided
    // strictly by prefix before invoking `GradeSession` so open slots stay untainted).
    // Bare Japanese particles/auxiliaries are guarded inside `GradeSession::submit`.
    if is_lone_fragment_token(token) {
        return Ok(vec![Event::AttemptRejected {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: active.attempt_id.clone(),
            submitted_input: token.to_string(),
            reason: RejectReason::LoneFragment,
            evidence: Vec::new(),
        }]);
    }

    let lattice = resolve_lattice(spec, lattices);
    let mut session = replay_grade_session(&active.prompt_id, &lattice, active)?;
    let turn_result = session.submit(token);

    match &turn_result.outcome {
        TurnOutcome::Filled {
            filled_slots,
            completed_sentence,
            ..
        } => {
            let mut events =
                Vec::with_capacity(filled_slots.len() + usize::from(*completed_sentence));
            let mut emitted_lps: BTreeSet<GradeLpId> = BTreeSet::new();
            let last_idx = filled_slots.len().saturating_sub(1);

            for (idx, grade_slot_id) in filled_slots.iter().enumerate() {
                let filled = session.filled_slots().get(grade_slot_id);
                let real = filled
                    .and_then(|f| find_realization(&lattice, grade_slot_id, &f.realization_id));
                let branch_locked = filled
                    .and_then(|f| f.chosen_register)
                    .and_then(|reg| RegisterFormality::try_from(reg).ok());
                let mut slot_evidence = Vec::new();

                if let Some(real) = real {
                    for lp in &real.probed_lps {
                        if let Some(&kind) = turn_result.turn_evidence.get(lp) {
                            if emitted_lps.insert(lp.clone()) {
                                slot_evidence.push(EvidenceRecord {
                                    lp_id: LpId::try_from(lp)?,
                                    kind,
                                    slot_id: Some(grade_slot_id.as_str().to_string()),
                                    tick_ms,
                                });
                            }
                        } else if turn_result.cumulative_evidence.get(lp)
                            == Some(&EvidenceKind::UnaidedError)
                            && emitted_lps.insert(lp.clone())
                        {
                            // Preserve `kg-core`'s append-only event record of the assisted retry
                            // without erasing the prior `UnaidedError` (authoritative monotone
                            // evidence in `GradeSession` keeps `UnaidedError`).
                            slot_evidence.push(EvidenceRecord {
                                lp_id: LpId::try_from(lp)?,
                                kind: EvidenceKind::AssistedOrHint,
                                slot_id: Some(grade_slot_id.as_str().to_string()),
                                tick_ms,
                            });
                        }
                    }
                    for lp in &real.exposed_lps {
                        if let Some(&kind) = turn_result.turn_evidence.get(lp) {
                            if emitted_lps.insert(lp.clone()) {
                                slot_evidence.push(EvidenceRecord {
                                    lp_id: LpId::try_from(lp)?,
                                    kind,
                                    slot_id: Some(grade_slot_id.as_str().to_string()),
                                    tick_ms,
                                });
                            }
                        }
                    }
                }

                if idx == last_idx {
                    for (lp, &kind) in &turn_result.turn_evidence {
                        if emitted_lps.insert(lp.clone()) {
                            slot_evidence.push(EvidenceRecord {
                                lp_id: LpId::try_from(lp)?,
                                kind,
                                slot_id: None,
                                tick_ms,
                            });
                        }
                    }
                }

                events.push(Event::SlotFilled {
                    session_rev: next_rev,
                    request_id: request_id.clone(),
                    tick_ms,
                    attempt_id: active.attempt_id.clone(),
                    slot_id: grade_slot_id.as_str().to_string(),
                    branch_locked,
                    evidence: slot_evidence,
                });
            }

            if *completed_sentence {
                let assisted = active.hints_used > 0;
                let first_attempt_clean =
                    turn_result.metrics.independent_first_attempt && !assisted;
                let one_shot_complete = turn_result.metrics.one_shot_complete && !assisted;
                let credit_bps = if one_shot_complete {
                    FULL_ONE_SHOT_CREDIT_BPS
                } else if first_attempt_clean {
                    ITERATIVE_PARTIAL_CREDIT_BPS
                } else {
                    ASSISTED_PARTIAL_CREDIT_BPS
                };
                let score_delta = if first_attempt_clean {
                    10
                } else if assisted {
                    5
                } else {
                    7
                };
                events.push(Event::AttemptCompleted {
                    session_rev: next_rev,
                    request_id,
                    tick_ms,
                    attempt_id: active.attempt_id.clone(),
                    prompt_id: spec.prompt_id.clone(),
                    score_delta,
                    assisted,
                    first_attempt_clean,
                    one_shot_complete,
                    credit_bps,
                });
            }

            Ok(events)
        }
        TurnOutcome::AlreadyFilledNoOp { .. }
        | TurnOutcome::EmptyInputNoOp
        | TurnOutcome::SessionAlreadyFinalized { .. } => {
            let reason = NoOpReason::try_from(&turn_result.outcome)?;
            Ok(vec![Event::AttemptNoOp {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: Some(active.attempt_id.clone()),
                reason,
            }])
        }
        TurnOutcome::RejectedRegisterMismatch { slot_id, .. }
        | TurnOutcome::RejectedBranchConflict { slot_id, .. }
        | TurnOutcome::RejectedContrastNearMiss { slot_id, .. } => {
            // `kg_contracts::RejectReason` has only 3 variants; contrast near-misses and
            // non-register branch conflicts carry `UnmatchedToken` while preserving exact
            // `submitted_input` and attributed `UnaidedError` evidence for lossless replay.
            let reason = RejectReason::try_from(&turn_result.outcome)
                .unwrap_or(RejectReason::UnmatchedToken);
            let evidence = evidence_map_to_contract_records(
                &turn_result.turn_evidence,
                Some(slot_id),
                tick_ms,
            )?;
            Ok(vec![Event::AttemptRejected {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: active.attempt_id.clone(),
                submitted_input: token.to_string(),
                reason,
                evidence,
            }])
        }
        TurnOutcome::RejectedOrderingViolation { .. }
        | TurnOutcome::RejectedLoneFragment { .. }
        | TurnOutcome::Unrecognized { .. } => {
            let reason = RejectReason::try_from(&turn_result.outcome)
                .unwrap_or(RejectReason::UnmatchedToken);
            Ok(vec![Event::AttemptRejected {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: active.attempt_id.clone(),
                submitted_input: token.to_string(),
                reason,
                evidence: Vec::new(),
            }])
        }
    }
}

fn handle_hint(
    catalog: &PromptCatalog,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
) -> Result<Vec<Event>, ReduceError> {
    let Some(active) = &state.active else {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: None,
            reason: NoOpReason::NoActiveAttempt,
        }]);
    };
    if active.completed {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyCompleted,
        }]);
    }

    let spec =
        catalog
            .find(&active.prompt_id)
            .ok_or_else(|| ReduceError::MissingCatalogPrompt {
                prompt_id: active.prompt_id.clone(),
            })?;

    // First hint discloses total slot count (structure is withheld until hint);
    // subsequent hints disclose per-slot structural cues (never answer tokens).
    let structure_cue = format!("HINT:STRUCTURE:SLOTS={}", spec.slots.len());
    if !active.hint_cues.contains(&structure_cue) {
        let hint_level = active.hints_used.saturating_add(1);
        return Ok(vec![Event::HintIssued {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: active.attempt_id.clone(),
            hint_level,
            cue_code: structure_cue,
            evidence: vec![EvidenceRecord {
                lp_id: spec.anchor_lp.clone(),
                kind: EvidenceKind::AssistedOrHint,
                slot_id: None,
                tick_ms,
            }],
        }]);
    }

    let next_cue = spec
        .slots
        .iter()
        .filter(|s| !active.filled_slots.contains_key(&s.slot_id))
        .flat_map(|s| s.hint_cues.iter().map(move |c| (s, c)))
        .find(|(_, cue)| !active.hint_cues.contains(cue));

    let Some((slot, cue)) = next_cue else {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::NoMoreHints,
        }]);
    };

    let hint_level = active.hints_used.saturating_add(1);
    let evidence = slot
        .variants
        .iter()
        .find(|v| spec.required_register.is_none() || v.register == spec.required_register)
        .or_else(|| slot.variants.first())
        .map(|v| {
            v.probed_lps
                .iter()
                .map(|lp_id| EvidenceRecord {
                    lp_id: lp_id.clone(),
                    kind: EvidenceKind::AssistedOrHint,
                    slot_id: Some(slot.slot_id.clone()),
                    tick_ms,
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(vec![Event::HintIssued {
        session_rev: next_rev,
        request_id,
        tick_ms,
        attempt_id: active.attempt_id.clone(),
        hint_level,
        cue_code: cue.clone(),
        evidence,
    }])
}

fn handle_give_up(
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
) -> Result<Vec<Event>, ReduceError> {
    let Some(active) = &state.active else {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: None,
            reason: NoOpReason::NoActiveAttempt,
        }]);
    };
    if active.completed {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyCompleted,
        }]);
    }
    let spec =
        catalog
            .find(&active.prompt_id)
            .ok_or_else(|| ReduceError::MissingCatalogPrompt {
                prompt_id: active.prompt_id.clone(),
            })?;
    // Delegate to `GradeSession::give_up()` so untouched target LPs settle as
    // `Unobserved` (no answer reveal in `View`), preserving any LP already recorded on
    // this attempt (including structural-hint `AssistedOrHint` records).
    let lattice = resolve_lattice(spec, lattices);
    let mut session = replay_grade_session(&active.prompt_id, &lattice, active)?;
    let before = session.evidence().clone();
    let after = session.give_up();
    let recorded_lps: BTreeSet<&LpId> = active
        .erred_lps
        .iter()
        .chain(active.evidence.iter().map(|rec| &rec.lp_id))
        .collect();
    let mut evidence = Vec::new();
    for (lp, kind) in after {
        if before.get(&lp) != Some(&kind) {
            let contract_lp = LpId::try_from(lp)?;
            if !recorded_lps.contains(&contract_lp) {
                evidence.push(EvidenceRecord {
                    lp_id: contract_lp,
                    kind,
                    slot_id: None,
                    tick_ms,
                });
            }
        }
    }
    Ok(vec![Event::AttemptGivenUp {
        session_rev: next_rev,
        request_id,
        tick_ms,
        attempt_id: active.attempt_id.clone(),
        evidence,
    }])
}

#[allow(clippy::too_many_arguments)]
fn handle_feedback(
    catalog: &PromptCatalog,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    category: FeedbackCategory,
    note: Option<String>,
) -> Result<Vec<Event>, ReduceError> {
    let (attempt_id, abstained_evidence) = match &state.active {
        Some(active) if !active.completed && category == FeedbackCategory::UnseenValidAlt => {
            let spec = catalog.find(&active.prompt_id).ok_or_else(|| {
                ReduceError::MissingCatalogPrompt {
                    prompt_id: active.prompt_id.clone(),
                }
            })?;
            let lattice = resolve_lattice(spec, lattices);
            let mut session = replay_grade_session(&active.prompt_id, &lattice, active)?;
            let before = session.evidence().clone();
            let _ticket = session.challenge_unseen_alt(note.as_deref());
            let mut ev = Vec::new();
            for (lp, &kind) in session.evidence() {
                if before.get(lp) != Some(&kind) {
                    ev.push(EvidenceRecord {
                        lp_id: LpId::try_from(lp)?,
                        kind,
                        slot_id: None,
                        tick_ms,
                    });
                }
            }
            (Some(active.attempt_id.clone()), ev)
        }
        Some(active) => (Some(active.attempt_id.clone()), Vec::new()),
        None => (None, Vec::new()),
    };

    Ok(vec![Event::FeedbackRecorded {
        session_rev: next_rev,
        request_id,
        tick_ms,
        attempt_id,
        category,
        note,
        abstained_evidence,
    }])
}

fn validate_lattice(prompt_id: &PromptId, lattice: &RealizationLattice) -> Result<(), ReduceError> {
    lattice
        .validate()
        .map_err(|err| ReduceError::InvalidLattice {
            prompt_id: prompt_id.clone(),
            reason: format!("{err:?}"),
        })
}

fn resolve_lattice(
    spec: &PromptSpec,
    lattices: &BTreeMap<PromptId, RealizationLattice>,
) -> RealizationLattice {
    lattices
        .get(&spec.prompt_id)
        .cloned()
        .unwrap_or_else(|| spec.to_lattice())
}

fn find_realization<'a>(
    lattice: &'a RealizationLattice,
    slot_id: &GradeSlotId,
    realization_id: &RealizationId,
) -> Option<&'a Realization> {
    lattice
        .slots
        .iter()
        .find(|s| &s.id == slot_id)?
        .realizations
        .iter()
        .find(|r| &r.id == realization_id)
}

fn preferred_target_lp_set(lattice: &RealizationLattice) -> BTreeSet<&str> {
    match &lattice.register_policy {
        RegisterPolicy::PreferredAllowAlternate {
            preferred_target_lps,
            ..
        } => preferred_target_lps.iter().map(GradeLpId::as_str).collect(),
        RegisterPolicy::Any | RegisterPolicy::Required { .. } => BTreeSet::new(),
    }
}

fn realization_compatible_with_branches(
    real: &Realization,
    locked_branches: &BTreeMap<String, String>,
) -> bool {
    if let Some(reg) = real.register {
        if let Some(locked) = locked_branches.get("register") {
            if locked != reg.as_branch_value() {
                return false;
            }
        }
    }
    real.branch_constraints
        .iter()
        .all(|(k, v)| locked_branches.get(k).is_none_or(|locked| locked == v))
}

fn record_simulated_branches(real: &Realization, locked_branches: &mut BTreeMap<String, String>) {
    if let Some(reg) = real.register {
        locked_branches.insert("register".to_string(), reg.as_branch_value().to_string());
    }
    for (k, v) in &real.branch_constraints {
        locked_branches.insert(k.clone(), v.clone());
    }
}

fn select_realization<'a>(
    slot: &'a GradeSlotSpec,
    branch_locked: Option<RegisterFormality>,
    slot_evidence: &[EvidenceRecord],
    turn_evidence: &[&EvidenceRecord],
    locked_branches: &BTreeMap<String, String>,
    preferred_target_lps: &BTreeSet<&str>,
) -> Option<&'a Realization> {
    let fillable: Vec<&Realization> = slot
        .realizations
        .iter()
        .filter(|r| !r.is_contrast_near_miss)
        .collect();
    if fillable.is_empty() {
        return None;
    }

    let reg_matched: Vec<&Realization> = fillable
        .iter()
        .copied()
        .filter(|r| match branch_locked {
            Some(reg) => r.register == Some(Register::from(reg)),
            None => r.register.is_none() || r.register == Some(Register::Plain),
        })
        .collect();
    let pool = if reg_matched.is_empty() {
        fillable
    } else {
        reg_matched
    };

    let branch_matched: Vec<&Realization> = pool
        .iter()
        .copied()
        .filter(|r| realization_compatible_with_branches(r, locked_branches))
        .collect();
    let pool = if branch_matched.is_empty() {
        pool
    } else {
        branch_matched
    };
    if pool.len() == 1 {
        return Some(pool[0]);
    }

    let observed_lps: BTreeSet<&str> = slot_evidence
        .iter()
        .filter(|r| !matches!(r.kind, EvidenceKind::Unobserved | EvidenceKind::ExposedOnly))
        .map(|r| r.lp_id.as_str())
        .collect();
    let exposed_lps: BTreeSet<&str> = slot_evidence
        .iter()
        .filter(|r| r.kind == EvidenceKind::ExposedOnly)
        .map(|r| r.lp_id.as_str())
        .collect();
    let unobserved_turn_lps: BTreeSet<&str> = turn_evidence
        .iter()
        .filter(|r| r.kind == EvidenceKind::Unobserved)
        .map(|r| r.lp_id.as_str())
        .collect();
    let has_unobserved_preferred = !unobserved_turn_lps.is_disjoint(preferred_target_lps);

    pool.into_iter().max_by_key(|r| {
        let probed_match = r
            .probed_lps
            .iter()
            .filter(|lp| observed_lps.contains(lp.as_str()))
            .count() as isize;
        let probed_miss = r
            .probed_lps
            .iter()
            .filter(|lp| !observed_lps.contains(lp.as_str()))
            .count() as isize;
        let exposed_match = r
            .exposed_lps
            .iter()
            .filter(|lp| exposed_lps.contains(lp.as_str()))
            .count() as isize;
        let reg_bonus = if branch_locked.is_none()
            && r.register == Some(Register::Plain)
            && has_unobserved_preferred
        {
            10isize
        } else if r.register.is_none() {
            1isize
        } else {
            0isize
        };
        let primary_bonus = isize::from(!r.is_alternate_only);
        (
            probed_match,
            -probed_miss,
            exposed_match,
            reg_bonus,
            primary_bonus,
        )
    })
}

fn replay_grade_session(
    prompt_id: &PromptId,
    lattice: &RealizationLattice,
    active: &ActiveAttemptState,
) -> Result<GradeSession, ReduceError> {
    let mut session =
        GradeSession::new(lattice.clone()).map_err(|err| ReduceError::InvalidLattice {
            prompt_id: prompt_id.clone(),
            reason: format!("{err:?}"),
        })?;
    let preferred_target_lps = preferred_target_lp_set(lattice);

    // Fallback for legacy deserialized snapshots created before `attempt_events` existed.
    if active.attempt_events.is_empty()
        && (!active.filled_slots.is_empty() || active.hints_used > 0)
    {
        let mut simulated_locked = session.locked_branches().clone();
        let all_evidence: Vec<&EvidenceRecord> = active.evidence.iter().collect();
        let mut fills = Vec::new();
        for (slot_id, branch_locked) in &active.filled_slots {
            if let Some(slot) = lattice.slots.iter().find(|s| s.id.as_str() == slot_id) {
                let slot_ev: Vec<EvidenceRecord> = active
                    .evidence
                    .iter()
                    .filter(|r| r.slot_id.as_deref() == Some(slot_id.as_str()))
                    .cloned()
                    .collect();
                if let Some(real) = select_realization(
                    slot,
                    *branch_locked,
                    &slot_ev,
                    &all_evidence,
                    &simulated_locked,
                    &preferred_target_lps,
                ) {
                    record_simulated_branches(real, &mut simulated_locked);
                    fills.push((slot.id.clone(), real.id.clone()));
                }
            }
        }
        if !fills.is_empty() {
            session
                .replay_slot_fills(&fills)
                .map_err(|err| ReduceError::InvalidLattice {
                    prompt_id: prompt_id.clone(),
                    reason: format!("failed to replay legacy slot fills: {err}"),
                })?;
        }
        if active.hints_used > 0 {
            for slot in &lattice.slots {
                let _ = session.apply_hint(&slot.id);
            }
        }
        return Ok(session);
    }

    let mut idx = 0usize;
    while idx < active.attempt_events.len() {
        match &active.attempt_events[idx] {
            Event::SlotFilled { request_id, .. } => {
                let group_req = request_id;
                let start = idx;
                while idx < active.attempt_events.len() {
                    match &active.attempt_events[idx] {
                        Event::SlotFilled { request_id, .. } if request_id == group_req => idx += 1,
                        _ => break,
                    }
                }
                let group = &active.attempt_events[start..idx];
                let mut turn_evidence = Vec::new();
                for ev in group {
                    if let Event::SlotFilled { evidence, .. } = ev {
                        turn_evidence.extend(evidence.iter());
                    }
                }
                let mut simulated_locked = session.locked_branches().clone();
                let mut fills = Vec::with_capacity(group.len());
                for ev in group {
                    if let Event::SlotFilled {
                        slot_id,
                        branch_locked,
                        evidence,
                        ..
                    } = ev
                    {
                        let slot = lattice
                            .slots
                            .iter()
                            .find(|s| s.id.as_str() == slot_id)
                            .ok_or_else(|| ReduceError::InvalidLattice {
                                prompt_id: prompt_id.clone(),
                                reason: format!("unknown slot_id in attempt event: {slot_id}"),
                            })?;
                        let real = select_realization(
                            slot,
                            *branch_locked,
                            evidence,
                            &turn_evidence,
                            &simulated_locked,
                            &preferred_target_lps,
                        )
                        .ok_or_else(|| ReduceError::InvalidLattice {
                            prompt_id: prompt_id.clone(),
                            reason: format!("no fillable realization for slot_id: {slot_id}"),
                        })?;
                        record_simulated_branches(real, &mut simulated_locked);
                        fills.push((slot.id.clone(), real.id.clone()));
                    }
                }
                session
                    .replay_slot_fills(&fills)
                    .map_err(|err| ReduceError::InvalidLattice {
                        prompt_id: prompt_id.clone(),
                        reason: format!("failed to replay slot fills: {err}"),
                    })?;
            }
            Event::AttemptRejected {
                submitted_input, ..
            } => {
                if !is_lone_fragment_token(submitted_input) {
                    let _ = session.submit(submitted_input);
                }
                idx += 1;
            }
            Event::HintIssued {
                cue_code, evidence, ..
            } => {
                if cue_code.starts_with("HINT:STRUCTURE:") {
                    for slot in &lattice.slots {
                        let _ = session.apply_hint(&slot.id);
                    }
                } else {
                    let hinted: BTreeSet<&str> = evidence
                        .iter()
                        .filter_map(|r| r.slot_id.as_deref())
                        .collect();
                    if hinted.is_empty() {
                        for slot in &lattice.slots {
                            let _ = session.apply_hint(&slot.id);
                        }
                    } else {
                        for sid in hinted {
                            let _ = session.apply_hint(&GradeSlotId::new(sid));
                        }
                    }
                }
                idx += 1;
            }
            Event::AttemptGivenUp { .. } => {
                let _ = session.give_up();
                idx += 1;
            }
            Event::FeedbackRecorded {
                category: FeedbackCategory::UnseenValidAlt,
                note,
                ..
            } => {
                let _ = session.challenge_unseen_alt(note.as_deref());
                idx += 1;
            }
            _ => {
                idx += 1;
            }
        }
    }

    Ok(session)
}

/// Prompt-independent token-class check for bare lone fragments.
/// Returns `true` identically on every prompt so callers cannot probe which particle
/// belongs to the current sentence.
fn is_lone_fragment_token(token: &str) -> bool {
    token.starts_with("sym_frag_")
}

fn handle_vocab_next(
    vocab_catalog: &VocabCatalog,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    seed: Seed,
    edition: &EditionRef,
) -> Result<Vec<Event>, ReduceError> {
    let eligible = vocab_catalog.eligible_items();
    if eligible.is_empty() {
        let mut constraints = BTreeMap::new();
        constraints.insert("reason".to_string(), "no_eligible_vocab_items".to_string());
        constraints.insert("channel".to_string(), "vocab_standalone".to_string());
        let need = CorpusNeed {
            edition: edition.clone(),
            anchor_lp: LpId::new("sym.lp.v.bootstrap.root_01")?,
            optional_weighted_due: BTreeMap::new(),
            allowed_support: BTreeSet::new(),
            forbidden_untaught: BTreeSet::new(),
            required_register: None,
            constraints,
            relaxation_level: kg_contracts::RelaxationLevel::Strict,
        };
        let ticket = CorpusTicket::new_queued(need, FixtureKind::SymbolicFixture, tick_ms)?;
        return Ok(vec![Event::CorpusTicketRequested {
            session_rev: next_rev,
            request_id,
            tick_ms,
            ticket,
        }]);
    }
    let idx =
        (seed.value().wrapping_add(state.vocab_items_served) % (eligible.len() as u64)) as usize;
    let spec = eligible[idx];
    let attempt_num = state.vocab_items_served + 1;
    let attempt_id = AttemptId::new(format!("vatt_{}_{}", seed.value(), attempt_num))?;
    Ok(vec![Event::VocabQuizDealt {
        session_rev: next_rev,
        request_id,
        tick_ms,
        edition: edition.clone(),
        attempt_id,
        vocab_item_id: spec.vocab_item_id.clone(),
        quiz_kind: spec.quiz_kind,
        fixture_kind: spec.fixture_kind,
        seed,
    }])
}

fn handle_vocab_attempt_input(
    vocab_catalog: &VocabCatalog,
    active: &ActiveVocabAttemptState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    raw_input: &str,
) -> Result<Vec<Event>, ReduceError> {
    if active.completed {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyCompleted,
        }]);
    }
    let token = raw_input.trim();
    if token.is_empty() {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::EmptyInput,
        }]);
    }
    let spec =
        vocab_catalog
            .find(&active.vocab_item_id)
            .ok_or_else(|| ReduceError::MissingVocabItem {
                vocab_item_id: active.vocab_item_id.clone(),
            })?;
    let elapsed_active_ms = tick_ms.saturating_sub(active.started_at_ms).max(0) as u64;

    match grade_vocab_input(spec, token) {
        VocabGradeOutcome::Matched => {
            let assisted = active.hints_used > 0 || active.had_error;
            let first_attempt_clean = !assisted;
            let evidence = if first_attempt_clean {
                VocabEvidenceKind::VocabStandaloneRecall
            } else {
                VocabEvidenceKind::VocabStandaloneAssisted
            };
            Ok(vec![Event::VocabAttemptGraded {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: active.attempt_id.clone(),
                lp_id: spec.lp_id.clone(),
                evidence,
                first_attempt_clean,
                assisted,
                elapsed_active_ms,
            }])
        }
        VocabGradeOutcome::LoneFragment => Ok(vec![Event::AttemptRejected {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: active.attempt_id.clone(),
            submitted_input: token.to_string(),
            reason: RejectReason::LoneFragment,
            evidence: Vec::new(),
        }]),
        VocabGradeOutcome::ConfusableNearMiss { .. } => {
            let mut events = Vec::new();
            if !active.primary_evidence_recorded {
                events.push(Event::VocabAttemptGraded {
                    session_rev: next_rev,
                    request_id: request_id.clone(),
                    tick_ms,
                    attempt_id: active.attempt_id.clone(),
                    lp_id: spec.lp_id.clone(),
                    evidence: VocabEvidenceKind::VocabStandaloneError,
                    first_attempt_clean: false,
                    assisted: active.hints_used > 0,
                    elapsed_active_ms,
                });
            }
            events.push(Event::AttemptRejected {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: active.attempt_id.clone(),
                submitted_input: token.to_string(),
                reason: RejectReason::ConfusableNearMiss,
                evidence: Vec::new(),
            });
            Ok(events)
        }
        VocabGradeOutcome::Unmatched => {
            let mut events = Vec::new();
            if !active.primary_evidence_recorded {
                events.push(Event::VocabAttemptGraded {
                    session_rev: next_rev,
                    request_id: request_id.clone(),
                    tick_ms,
                    attempt_id: active.attempt_id.clone(),
                    lp_id: spec.lp_id.clone(),
                    evidence: VocabEvidenceKind::VocabStandaloneError,
                    first_attempt_clean: false,
                    assisted: active.hints_used > 0,
                    elapsed_active_ms,
                });
            }
            events.push(Event::AttemptRejected {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: active.attempt_id.clone(),
                submitted_input: token.to_string(),
                reason: RejectReason::UnmatchedToken,
                evidence: Vec::new(),
            });
            Ok(events)
        }
    }
}

fn handle_vocab_hint(
    vocab_catalog: &VocabCatalog,
    active: &ActiveVocabAttemptState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
) -> Result<Vec<Event>, ReduceError> {
    if active.completed {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyCompleted,
        }]);
    }
    let spec =
        vocab_catalog
            .find(&active.vocab_item_id)
            .ok_or_else(|| ReduceError::MissingVocabItem {
                vocab_item_id: active.vocab_item_id.clone(),
            })?;
    let Some(cue) = spec
        .hint_cues
        .iter()
        .find(|c| !active.hint_cues.contains(c))
    else {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::NoMoreHints,
        }]);
    };
    Ok(vec![Event::HintIssued {
        session_rev: next_rev,
        request_id,
        tick_ms,
        attempt_id: active.attempt_id.clone(),
        hint_level: active.hints_used.saturating_add(1),
        cue_code: cue.clone(),
        evidence: Vec::new(),
    }])
}

fn handle_vocab_give_up(
    vocab_catalog: &VocabCatalog,
    active: &ActiveVocabAttemptState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
) -> Result<Vec<Event>, ReduceError> {
    if active.completed {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyCompleted,
        }]);
    }
    let spec =
        vocab_catalog
            .find(&active.vocab_item_id)
            .ok_or_else(|| ReduceError::MissingVocabItem {
                vocab_item_id: active.vocab_item_id.clone(),
            })?;
    let elapsed_active_ms = tick_ms.saturating_sub(active.started_at_ms).max(0) as u64;
    Ok(vec![Event::VocabAttemptGraded {
        session_rev: next_rev,
        request_id,
        tick_ms,
        attempt_id: active.attempt_id.clone(),
        lp_id: spec.lp_id.clone(),
        evidence: VocabEvidenceKind::VocabStandaloneExposed,
        first_attempt_clean: false,
        assisted: active.hints_used > 0,
        elapsed_active_ms,
    }])
}

fn handle_vocab_feedback(
    vocab_catalog: &VocabCatalog,
    active: &ActiveVocabAttemptState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    category: FeedbackCategory,
    note: Option<String>,
) -> Result<Vec<Event>, ReduceError> {
    let mut events = vec![Event::FeedbackRecorded {
        session_rev: next_rev,
        request_id: request_id.clone(),
        tick_ms,
        attempt_id: Some(active.attempt_id.clone()),
        category,
        note,
        abstained_evidence: Vec::new(),
    }];
    if !active.completed && category == FeedbackCategory::UnseenValidAlt {
        let spec = vocab_catalog.find(&active.vocab_item_id).ok_or_else(|| {
            ReduceError::MissingVocabItem {
                vocab_item_id: active.vocab_item_id.clone(),
            }
        })?;
        let elapsed_active_ms = tick_ms.saturating_sub(active.started_at_ms).max(0) as u64;
        events.push(Event::VocabAttemptGraded {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: active.attempt_id.clone(),
            lp_id: spec.lp_id.clone(),
            evidence: VocabEvidenceKind::VocabStandaloneAbstain,
            first_attempt_clean: false,
            assisted: active.hints_used > 0,
            elapsed_active_ms,
        });
    }
    Ok(events)
}
