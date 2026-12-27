use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::{
    AttemptId, ClockTick, Command, CommandEnvelope, ContractError, CorpusNeed, CorpusTicket,
    EditionRef, Event, EvidenceKind, EvidenceRecord, FeedbackCategory, FixtureKind, LpId,
    NoOpReason, PromptId, Reducer, RejectReason, RequestId, Seed, SessionRev, View,
};

use crate::catalog::{PromptCatalog, PromptSpec, SlotSpec};
use crate::state::{apply_events, project_view, ActiveAttemptState, SessionState};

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

    #[error("contract error: {0}")]
    Contract(#[from] ContractError),
}

/// Pure deterministic engine implementing `kg_contracts::Reducer`.
///
/// Note on idempotency: `kg-core` deduplicates repeated `request_id`s purely from
/// the event-sourced `SessionState::seen_request_ids` set (returning zero new events
/// and the current `View` so retried RPCs never double-credit). Persistent payload-hash
/// `IDEMPOTENCY_CONFLICT` checking for mismatched commands with the same `request_id`
/// belongs in `kg-store`.
#[derive(Debug, Clone)]
pub struct CoreEngine {
    catalog: PromptCatalog,
}

impl CoreEngine {
    pub fn new(catalog: PromptCatalog) -> Self {
        Self { catalog }
    }

    pub fn with_empty_catalog() -> Self {
        Self {
            catalog: PromptCatalog::empty(),
        }
    }

    pub fn catalog(&self) -> &PromptCatalog {
        &self.catalog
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
        reduce(&self.catalog, state, cmd, clock, seed, edition)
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
    // 1. Idempotency check BEFORE session_rev check so retried requests carrying the
    //    pre-mutation session_rev succeed safely without duplicating events or score.
    if state.seen_request_ids.contains(&cmd.request_id) {
        return Ok((Vec::new(), project_view(state, catalog)));
    }

    // 2. Optimistic concurrency check on session_rev.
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
        Command::SessionNext => {
            handle_session_next(catalog, state, next_rev, req_id, tick_ms, seed, edition)?
        }
        Command::SessionResume => vec![Event::SessionResumed {
            session_rev: next_rev,
            request_id: req_id,
            tick_ms,
            active_attempt_id: state.active.as_ref().map(|a| a.attempt_id.clone()),
        }],
        // Minimal reducer evaluates trimmed tokens for both; incremental romaji/prefix
        // buffering (`kg-input`) and lattice partial grading (`kg-grade`) wire in here later.
        Command::AttemptApply { input } | Command::AttemptSubmit { input } => {
            handle_attempt_input(catalog, state, next_rev, req_id, tick_ms, input)?
        }
        Command::SessionHint => handle_hint(catalog, state, next_rev, req_id, tick_ms)?,
        Command::SessionGiveUp => handle_give_up(catalog, state, next_rev, req_id, tick_ms)?,
        Command::FeedbackSubmit { category, note } => handle_feedback(
            catalog,
            state,
            next_rev,
            req_id,
            tick_ms,
            *category,
            note.clone(),
        )?,
    };

    let next_state = apply_events(state, &events);
    let view = project_view(&next_state, catalog);
    Ok((events, view))
}

fn handle_session_next(
    catalog: &PromptCatalog,
    state: &SessionState,
    next_rev: SessionRev,
    request_id: RequestId,
    tick_ms: i64,
    seed: Seed,
    edition: &EditionRef,
) -> Result<Vec<Event>, ReduceError> {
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

    // 1. Prompt-independent lone-fragment guard: decided strictly by token class so
    //    `LoneFragment` vs `UnmatchedToken` never acts as an oracle for which particle
    //    belongs to the current prompt. Full Japanese token-class logic lives in `kg-grade`.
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

    // 2. Check whether this token matches any slot variant in the prompt (out-of-order fill).
    let mut matched = None;
    for slot in &spec.slots {
        for variant in &slot.variants {
            if variant.accepted_token == token {
                matched = Some((slot, variant));
                break;
            }
        }
        if matched.is_some() {
            break;
        }
    }

    let Some((slot, variant)) = matched else {
        // An unrecognized token or typo is NOT a confidently diagnosed failure on the
        // anchor LP (avoid false SRS penalties). Retain the private `submitted_input`
        // for replay/challenge review, and `apply_event` sets `had_unattributed_error`
        // so subsequent feedback-dependent fills downgrade to `AssistedOrHint` instead
        // of laundering into `UnaidedCorrect`.
        return Ok(vec![Event::AttemptRejected {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: active.attempt_id.clone(),
            submitted_input: token.to_string(),
            reason: RejectReason::UnmatchedToken,
            evidence: Vec::new(),
        }]);
    };

    // 3. Re-entering an already filled slot is a strict no-op (no duplicate SRS credit).
    if active.filled_slots.contains_key(&slot.slot_id) {
        return Ok(vec![Event::AttemptNoOp {
            session_rev: next_rev,
            request_id,
            tick_ms,
            attempt_id: Some(active.attempt_id.clone()),
            reason: NoOpReason::AlreadyFilled,
        }]);
    }

    // 4. Register gating (required register OR previously locked register branch).
    let expected_register = spec.required_register.or(active.locked_register);
    if let (Some(req_reg), Some(got_reg)) = (expected_register, variant.register) {
        if req_reg != got_reg {
            let evidence = register_mismatch_evidence(slot, req_reg, active, tick_ms);
            return Ok(vec![Event::AttemptRejected {
                session_rev: next_rev,
                request_id,
                tick_ms,
                attempt_id: active.attempt_id.clone(),
                submitted_input: token.to_string(),
                reason: RejectReason::RegisterMismatch,
                evidence,
            }]);
        }
    }

    // 5. Accepted fill: classify evidence per actually probed LP without erasing prior UnaidedError.
    let evidence: Vec<EvidenceRecord> = variant
        .probed_lps
        .iter()
        .map(|lp_id| {
            let kind = if active.hints_used > 0
                || active.had_unattributed_error
                || active.erred_lps.contains(lp_id)
            {
                EvidenceKind::AssistedOrHint
            } else {
                EvidenceKind::UnaidedCorrect
            };
            EvidenceRecord {
                lp_id: lp_id.clone(),
                kind,
                slot_id: Some(slot.slot_id.clone()),
                tick_ms,
            }
        })
        .collect();

    let mut events = vec![Event::SlotFilled {
        session_rev: next_rev,
        request_id: request_id.clone(),
        tick_ms,
        attempt_id: active.attempt_id.clone(),
        slot_id: slot.slot_id.clone(),
        branch_locked: variant.register,
        evidence,
    }];

    let newly_filled_count = active.filled_slots.len() + 1;
    if newly_filled_count == spec.slots.len() {
        let assisted = active.hints_used > 0;
        let first_attempt_clean = !active.had_error && !assisted;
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
        });
    }

    Ok(events)
}

fn register_mismatch_evidence(
    slot: &SlotSpec,
    required: kg_contracts::RegisterFormality,
    active: &ActiveAttemptState,
    tick_ms: i64,
) -> Vec<EvidenceRecord> {
    // Attribute UnaidedError specifically to the required-register LP(s) that differ from
    // other register variants in this slot (e.g. `polite_past_01`, not the shared verb stem).
    let mut target_lps = BTreeSet::new();
    let mut other_lps = BTreeSet::new();
    for v in &slot.variants {
        if v.register == Some(required) {
            target_lps.extend(v.probed_lps.iter().cloned());
        } else {
            other_lps.extend(v.probed_lps.iter().cloned());
        }
    }
    let contrast_lps: Vec<LpId> = target_lps.difference(&other_lps).cloned().collect();
    let blamed = if contrast_lps.is_empty() {
        target_lps.into_iter().collect()
    } else {
        contrast_lps
    };
    blamed
        .into_iter()
        .filter(|lp_id| !active.erred_lps.contains(lp_id))
        .map(|lp_id| EvidenceRecord {
            lp_id,
            kind: EvidenceKind::UnaidedError,
            slot_id: Some(slot.slot_id.clone()),
            tick_ms,
        })
        .collect()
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

fn unfilled_target_evidence(
    spec: &PromptSpec,
    active: &ActiveAttemptState,
    kind: EvidenceKind,
    tick_ms: i64,
) -> Vec<EvidenceRecord> {
    let mut out = Vec::new();
    let mut seen_lps = BTreeSet::new();
    let expected_reg = spec.required_register.or(active.locked_register);
    for slot in &spec.slots {
        if active.filled_slots.contains_key(&slot.slot_id) {
            continue;
        }
        let variant = slot
            .variants
            .iter()
            .find(|v| expected_reg.is_none() || v.register == expected_reg)
            .or_else(|| slot.variants.first());
        if let Some(v) = variant {
            for lp_id in &v.probed_lps {
                if !seen_lps.insert(lp_id.clone()) {
                    continue;
                }
                out.push(EvidenceRecord {
                    lp_id: lp_id.clone(),
                    kind,
                    slot_id: Some(slot.slot_id.clone()),
                    tick_ms,
                });
            }
        }
    }
    out
}

fn handle_give_up(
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
    // `Command::SessionGiveUp` and `Event::AttemptGivenUp` do not reveal answers in `View`,
    // so untouched target LPs settle as `Unobserved` (not `ExposedOnly` or `UnaidedError`),
    // matching `kg-grade::GradeSession::give_up()`. Preserve any LP already recorded on this
    // attempt (e.g. prior `UnaidedError`, `AssistedOrHint`, or `UnaidedCorrect` on a shared
    // discontinuous LP) without downgrading or double-recording.
    let recorded_lps: BTreeSet<&LpId> = active
        .erred_lps
        .iter()
        .chain(active.evidence.iter().map(|rec| &rec.lp_id))
        .collect();
    let evidence = unfilled_target_evidence(spec, active, EvidenceKind::Unobserved, tick_ms)
        .into_iter()
        .filter(|rec| !recorded_lps.contains(&rec.lp_id))
        .collect();
    Ok(vec![Event::AttemptGivenUp {
        session_rev: next_rev,
        request_id,
        tick_ms,
        attempt_id: active.attempt_id.clone(),
        evidence,
    }])
}

fn handle_feedback(
    catalog: &PromptCatalog,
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
            let ev =
                unfilled_target_evidence(spec, active, EvidenceKind::AbstainUnseenAlt, tick_ms);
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

/// Prompt-independent token-class check for bare lone fragments.
/// Returns `true` identically on every prompt so callers cannot probe which particle
/// belongs to the current sentence.
fn is_lone_fragment_token(token: &str) -> bool {
    token.starts_with("sym_frag_")
}
