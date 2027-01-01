#![forbid(unsafe_code)]

//! Stateless JSON-over-stdin/stdout `wasm32-wasip1` bridge (`wasm_abi: "v1"`).
//!
//! Exposes `input_apply`, `grade_card`, `grade_vocab`, and `diff_attempts`
//! using `kg-input` and `kg-grade` with zero unsafe code, zero wall-clock reads,
//! and deterministic canonical JSON output.

#[cfg(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde"))]
mod bridge {
    use std::collections::BTreeMap;
    use std::io::{self, Read, Write};

    use kg_contracts::{
        FEEDBACK_VOCAB_ASSISTED_COMPLETE, FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS,
        FEEDBACK_VOCAB_RECALL_CORRECT, FEEDBACK_VOCAB_RECALL_ERROR,
    };
    use kg_grade::wasm::WasmGradeSession;
    use kg_grade::{
        diff_attempt_against_lattice_with_alts, diff_attempt_against_paths, grade_vocab_input,
        normalize_text_with_orthography_readings, normalize_vocab_surface, to_hiragana,
        AdjudicationTicket, AttemptDiff, CreditTier, EvidenceKind, FeedbackCode, HostStemPartial,
        LpId, RealizationLattice, RegisterPolicy, SentenceAlternative, SessionStatus, SlotId,
        TurnOutcome, VocabGradeOutcome, VocabMatchSpec,
    };
    use kg_input::{InputConfig, InputEngine, InputEvent, InputSnapshot, ScriptMode};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};

    const WASM_ABI_V1: &str = "v1";
    const VOCAB_RECALL_SCORE_DELTA: u32 = 10;
    const VOCAB_ASSISTED_SCORE_DELTA: u32 = 5;

    fn default_true() -> bool {
        true
    }

    fn default_practice() -> String {
        "practice".to_owned()
    }

    #[derive(Debug, Deserialize)]
    struct BridgeEnvelope {
        #[serde(default)]
        wasm_abi: Option<String>,
        op: String,
    }

    #[derive(Debug, Deserialize)]
    struct InputApplyRequest {
        #[serde(default)]
        mode: ScriptMode,
        #[serde(default)]
        committed: String,
        #[serde(default)]
        pending_romaji: String,
        #[serde(default)]
        ime_composing: bool,
        #[serde(default)]
        ime_preedit: String,
        #[serde(default)]
        events: Vec<Value>,
    }

    #[derive(Debug, Serialize)]
    struct InputApplyResponse {
        ok: bool,
        wasm_abi: &'static str,
        snapshot: InputSnapshot,
        submitted: Option<String>,
    }

    #[derive(Debug, Clone, Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum GradeAction {
        Submit {
            #[serde(default)]
            input: String,
        },
        Hint {
            #[serde(default)]
            slot_ids: Vec<String>,
        },
        GiveUp {
            #[serde(default = "default_true")]
            answer_revealed: bool,
        },
        ChallengeUnseenAlt {
            #[serde(default)]
            candidate: Option<String>,
        },
    }

    #[derive(Debug, Deserialize)]
    struct GradeCardRequest {
        lattice: RealizationLattice,
        #[serde(default)]
        slot_host_partials: Vec<HostStemPartial>,
        #[serde(default)]
        sentence_alternatives: Vec<SentenceAlternative>,
        #[serde(default)]
        near_miss_hints: BTreeMap<String, BTreeMap<String, String>>,
        #[serde(default = "default_practice")]
        deal_mode: String,
        #[serde(default = "default_true")]
        srs_update_eligible: bool,
        #[serde(default)]
        in_teach_card: Option<bool>,
        #[serde(default)]
        convert_romaji: Option<bool>,
        #[serde(default)]
        history: Vec<GradeAction>,
        action: GradeAction,
    }

    #[derive(Debug, Serialize)]
    struct GradeCardResponse {
        ok: bool,
        wasm_abi: &'static str,
        accepted: bool,
        duplicate_noop: bool,
        completed: bool,
        given_up: bool,
        abstained: bool,
        status: SessionStatus,
        feedback_code: String,
        placed_fragments: Vec<String>,
        collapsed_partial: String,
        completed_sentence: Option<String>,
        more_needed: bool,
        ready_to_submit: bool,
        required_register: Option<String>,
        locked_register: Option<String>,
        expected_register: Option<String>,
        detected_register: Option<String>,
        near_miss_hint: Option<String>,
        typed: Option<String>,
        hints_used: u32,
        score_delta: u32,
        effective_score: u32,
        credit_tier: CreditTier,
        credit_bps: u16,
        one_shot_complete: bool,
        iterative_partial_credit: bool,
        damped_evidence: BTreeMap<LpId, EvidenceKind>,
        last_contrast_near_misses: Vec<(SlotId, String)>,
        #[serde(skip_serializing_if = "Option::is_none")]
        adjudication_ticket: Option<AdjudicationTicket>,
    }

    #[derive(Debug, Deserialize)]
    struct GradeVocabRequest {
        vocab_spec: VocabMatchSpec,
        raw_input: String,
        #[serde(default)]
        had_error: bool,
        #[serde(default)]
        hints_used: u32,
        #[serde(default)]
        is_symbolic: bool,
    }

    #[derive(Debug, Serialize)]
    struct GradeVocabResponse {
        ok: bool,
        wasm_abi: &'static str,
        accepted: bool,
        completed: bool,
        confusable_near_miss: bool,
        feedback_code: &'static str,
        normalized_input: String,
        score_delta: u32,
        typed: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        sibling_lp_id: Option<String>,
    }

    #[derive(Debug, Deserialize)]
    struct DiffAttemptInput {
        raw_input: String,
        #[serde(default)]
        normalized_input: Option<String>,
    }

    #[derive(Debug, Deserialize)]
    struct DiffAttemptsRequest {
        #[serde(default)]
        lattice: Option<RealizationLattice>,
        #[serde(default)]
        slot_host_partials: Vec<HostStemPartial>,
        #[serde(default)]
        sentence_alternatives: Vec<SentenceAlternative>,
        #[serde(default)]
        extra_readings: Vec<(String, String)>,
        #[serde(default)]
        vocab_targets: Option<Vec<String>>,
        attempts: Vec<DiffAttemptInput>,
    }

    #[derive(Debug, Serialize)]
    struct DiffAttemptsResponse {
        ok: bool,
        wasm_abi: &'static str,
        attempt_diffs: Vec<AttemptDiff>,
    }

    enum ConvertedInput {
        Unfinished {
            text: String,
        },
        Ready {
            text: String,
            converted_from_romaji: bool,
        },
    }

    struct ActionOutcomeFields {
        accepted: bool,
        duplicate_noop: bool,
        feedback_code: String,
        expected_register: Option<String>,
        detected_register: Option<String>,
        near_miss_hint: Option<String>,
        typed: Option<String>,
        score_delta: u32,
        adjudication_ticket: Option<AdjudicationTicket>,
    }

    fn convert_line_with_input_engine(line: &str) -> String {
        let mut engine = InputEngine::default();
        for ch in line.chars() {
            engine.apply(InputEvent::Key { ch });
        }
        engine
            .apply(InputEvent::Enter)
            .submitted
            .unwrap_or_default()
    }

    fn convert_pack_input(convert_romaji: bool, raw: &str) -> ConvertedInput {
        if convert_romaji {
            let converted = convert_line_with_input_engine(raw);
            if converted.chars().any(|c| c.is_ascii_alphabetic()) {
                return ConvertedInput::Unfinished { text: converted };
            }
            return ConvertedInput::Ready {
                converted_from_romaji: converted != raw,
                text: converted,
            };
        }
        ConvertedInput::Ready {
            text: raw.to_owned(),
            converted_from_romaji: false,
        }
    }

    fn parse_input_event(mut raw: Value) -> Result<InputEvent, String> {
        if let Some(obj) = raw.as_object_mut() {
            if !obj.contains_key("type") {
                if let Some(kind) = obj.remove("kind") {
                    obj.insert("type".to_owned(), kind);
                }
            }
        }
        serde_json::from_value(raw).map_err(|e| format!("invalid input event: {e}"))
    }

    fn handle_input_apply(raw_req: Value) -> Result<Value, String> {
        let req: InputApplyRequest =
            serde_json::from_value(raw_req).map_err(|e| format!("invalid input_apply req: {e}"))?;
        let mut session = InputEngine::new(InputConfig {
            initial_mode: req.mode,
            ..InputConfig::default()
        });
        if !req.committed.is_empty() {
            session.apply(InputEvent::CompositionEnd {
                text: req.committed,
            });
        }
        for ch in req.pending_romaji.chars() {
            session.apply(InputEvent::Key { ch });
        }
        if req.ime_composing {
            session.apply(InputEvent::CompositionStart);
            if !req.ime_preedit.is_empty() {
                session.apply(InputEvent::CompositionUpdate {
                    preedit: req.ime_preedit,
                });
            }
        }

        let mut submitted = None;
        for ev_val in req.events {
            let ev = parse_input_event(ev_val)?;
            let out = session.apply(ev);
            if out.submitted.is_some() {
                submitted = out.submitted;
            }
        }

        let resp = InputApplyResponse {
            ok: true,
            wasm_abi: WASM_ABI_V1,
            snapshot: session.snapshot(),
            submitted,
        };
        serde_json::to_value(resp).map_err(|e| format!("serialize input_apply resp: {e}"))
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

    fn outcome_register_mismatch(outcome: &TurnOutcome) -> (Option<String>, Option<String>) {
        match outcome {
            TurnOutcome::RejectedRegisterMismatch {
                required, actual, ..
            } => (
                Some(required.as_branch_value().to_owned()),
                Some(actual.as_branch_value().to_owned()),
            ),
            TurnOutcome::RejectedBranchConflict {
                branch_key,
                locked_value,
                attempted_value,
                ..
            } if branch_key == "register" => {
                (Some(locked_value.clone()), Some(attempted_value.clone()))
            }
            _ => (None, None),
        }
    }

    fn extract_near_miss_hint(
        near_miss_hints: &BTreeMap<String, BTreeMap<String, String>>,
        session: &WasmGradeSession,
        deal_mode: &str,
    ) -> Option<String> {
        if deal_mode == "placement" {
            return None;
        }
        for (slot_id, canon_disp) in session.last_contrast_near_misses() {
            if let Some(hint) = near_miss_hints
                .get(slot_id.as_str())
                .and_then(|by_surf| by_surf.get(&canon_disp))
            {
                return Some(hint.clone());
            }
        }
        None
    }

    fn compute_damped_evidence(
        session: &WasmGradeSession,
        deal_mode: &str,
        srs_update_eligible: bool,
    ) -> BTreeMap<LpId, EvidenceKind> {
        let mut evidence = session.damped_srs_evidence();
        if !srs_update_eligible {
            for kind in evidence.values_mut() {
                if matches!(
                    kind,
                    EvidenceKind::UnaidedCorrect
                        | EvidenceKind::UnaidedError
                        | EvidenceKind::AssistedOrHint
                ) {
                    *kind = EvidenceKind::ExposedOnly;
                }
            }
            return evidence;
        }
        if deal_mode == "teach" {
            for kind in evidence.values_mut() {
                if *kind == EvidenceKind::UnaidedCorrect {
                    *kind = EvidenceKind::AssistedOrHint;
                }
            }
        }
        evidence
    }

    fn apply_hint_action(
        session: &mut WasmGradeSession,
        ordered_slots: &[SlotId],
        slot_ids: &[String],
        hints_used: &mut u32,
    ) -> bool {
        if !slot_ids.is_empty() {
            let mut applied_any = false;
            for sid in slot_ids {
                if matches!(
                    session.apply_hint(sid),
                    Some(FeedbackCode::HintApplied { .. })
                ) {
                    applied_any = true;
                }
            }
            if applied_any {
                *hints_used += 1;
            }
            return applied_any;
        }
        if *hints_used > 0 {
            return false;
        }
        let mut applied_any = false;
        for sid in ordered_slots {
            if matches!(
                session.apply_hint(sid.as_str()),
                Some(FeedbackCode::HintApplied { .. })
            ) {
                applied_any = true;
            }
        }
        if applied_any {
            *hints_used = 1;
        }
        applied_any
    }

    fn execute_grade_action(
        session: &mut WasmGradeSession,
        ordered_slots: &[SlotId],
        near_miss_hints: &BTreeMap<String, BTreeMap<String, String>>,
        deal_mode: &str,
        convert_romaji: bool,
        in_teach_card: &mut bool,
        hints_used: &mut u32,
        action: GradeAction,
    ) -> ActionOutcomeFields {
        match action {
            GradeAction::Submit { input } => {
                let is_empty_input = input.trim().is_empty();
                if session.ready_to_submit() {
                    return ActionOutcomeFields {
                        accepted: true,
                        duplicate_noop: true,
                        feedback_code: "ATTEMPT_COMPLETED".to_owned(),
                        expected_register: None,
                        detected_register: None,
                        near_miss_hint: None,
                        typed: None,
                        score_delta: 0,
                        adjudication_ticket: None,
                    };
                }
                if *in_teach_card && is_empty_input {
                    *in_teach_card = false;
                    return ActionOutcomeFields {
                        accepted: false,
                        duplicate_noop: false,
                        feedback_code: "BEGIN_PRACTICE".to_owned(),
                        expected_register: None,
                        detected_register: None,
                        near_miss_hint: None,
                        typed: None,
                        score_delta: 0,
                        adjudication_ticket: None,
                    };
                }
                if is_empty_input {
                    return ActionOutcomeFields {
                        accepted: false,
                        duplicate_noop: false,
                        feedback_code: "INCOMPLETE_ATTEMPT".to_owned(),
                        expected_register: None,
                        detected_register: None,
                        near_miss_hint: None,
                        typed: None,
                        score_delta: 0,
                        adjudication_ticket: None,
                    };
                }
                if !convert_romaji && input.trim().starts_with("sym_frag_") {
                    return ActionOutcomeFields {
                        accepted: false,
                        duplicate_noop: false,
                        feedback_code: "REJECT_LONE_FRAGMENT".to_owned(),
                        expected_register: None,
                        detected_register: None,
                        near_miss_hint: None,
                        typed: None,
                        score_delta: 0,
                        adjudication_ticket: None,
                    };
                }
                match convert_pack_input(convert_romaji, &input) {
                    ConvertedInput::Unfinished { text } => ActionOutcomeFields {
                        accepted: false,
                        duplicate_noop: false,
                        feedback_code: "unfinished".to_owned(),
                        expected_register: None,
                        detected_register: None,
                        near_miss_hint: None,
                        typed: Some(text),
                        score_delta: 0,
                        adjudication_ticket: None,
                    },
                    ConvertedInput::Ready {
                        text: normalized_input,
                        converted_from_romaji,
                    } => {
                        *in_teach_card = false;
                        let turn = session.submit(&normalized_input);
                        let completed = session.ready_to_submit();
                        let (accepted, duplicate_noop, expected_register, detected_register) =
                            match &turn.outcome {
                                TurnOutcome::Filled { .. } => (true, false, None, None),
                                TurnOutcome::AlreadyFilledNoOp { .. }
                                | TurnOutcome::SessionAlreadyFinalized { .. } => {
                                    (false, true, None, None)
                                }
                                other => {
                                    let (exp, det) = outcome_register_mismatch(other);
                                    (false, false, exp, det)
                                }
                            };
                        let near_miss_hint =
                            if matches!(turn.outcome, TurnOutcome::RejectedContrastNearMiss { .. })
                            {
                                extract_near_miss_hint(near_miss_hints, session, deal_mode)
                            } else {
                                None
                            };
                        let typed = if !accepted && !duplicate_noop && converted_from_romaji {
                            Some(normalized_input)
                        } else {
                            None
                        };
                        let feedback_code = if completed {
                            "ATTEMPT_COMPLETED".to_owned()
                        } else {
                            outcome_feedback_code(&turn.outcome).to_owned()
                        };
                        let score_delta = if completed {
                            session.effective_score()
                        } else {
                            0
                        };
                        ActionOutcomeFields {
                            accepted,
                            duplicate_noop,
                            feedback_code,
                            expected_register,
                            detected_register,
                            near_miss_hint,
                            typed,
                            score_delta,
                            adjudication_ticket: None,
                        }
                    }
                }
            }
            GradeAction::Hint { slot_ids } => {
                let applied = apply_hint_action(session, ordered_slots, &slot_ids, hints_used);
                let feedback_code = if applied {
                    format!("HINT_LEVEL_{hints_used}")
                } else {
                    "NO_MORE_HINTS".to_owned()
                };
                ActionOutcomeFields {
                    accepted: applied,
                    duplicate_noop: !applied,
                    feedback_code,
                    expected_register: None,
                    detected_register: None,
                    near_miss_hint: None,
                    typed: None,
                    score_delta: 0,
                    adjudication_ticket: None,
                }
            }
            GradeAction::GiveUp { answer_revealed } => {
                let _ = session.give_up_with_reveal(answer_revealed);
                ActionOutcomeFields {
                    accepted: false,
                    duplicate_noop: false,
                    feedback_code: "ATTEMPT_GIVEN_UP".to_owned(),
                    expected_register: None,
                    detected_register: None,
                    near_miss_hint: None,
                    typed: None,
                    score_delta: 0,
                    adjudication_ticket: None,
                }
            }
            GradeAction::ChallengeUnseenAlt { candidate } => {
                let ticket = session.challenge_unseen_alt(candidate.as_deref());
                ActionOutcomeFields {
                    accepted: false,
                    duplicate_noop: false,
                    feedback_code: "ABSTAIN_UNSEEN_ALT".to_owned(),
                    expected_register: None,
                    detected_register: None,
                    near_miss_hint: None,
                    typed: None,
                    score_delta: 0,
                    adjudication_ticket: ticket,
                }
            }
        }
    }

    fn handle_grade_card(raw_req: Value) -> Result<Value, String> {
        let req: GradeCardRequest =
            serde_json::from_value(raw_req).map_err(|e| format!("invalid grade_card req: {e}"))?;
        let convert_romaji = req
            .convert_romaji
            .unwrap_or(!req.lattice.is_symbolic_fixture);
        let required_register = match &req.lattice.register_policy {
            RegisterPolicy::Required { required, .. } => {
                Some(required.as_branch_value().to_owned())
            }
            RegisterPolicy::Any | RegisterPolicy::PreferredAllowAlternate { .. } => None,
        };
        let mut ordered_slots: Vec<SlotId> =
            req.lattice.slots.iter().map(|s| s.id.clone()).collect();
        ordered_slots.sort_by(|a, b| {
            let ord_a = req
                .lattice
                .slots
                .iter()
                .find(|s| s.id == *a)
                .map_or(0, |s| s.display_order);
            let ord_b = req
                .lattice
                .slots
                .iter()
                .find(|s| s.id == *b)
                .map_or(0, |s| s.display_order);
            ord_a.cmp(&ord_b).then_with(|| a.as_str().cmp(b.as_str()))
        });

        let mut session = WasmGradeSession::with_side_tables(
            req.lattice,
            req.slot_host_partials,
            req.sentence_alternatives,
        )
        .map_err(|e| format!("invalid lattice/side-tables: {e:?}"))?;

        let mut in_teach_card = req.in_teach_card.unwrap_or(req.deal_mode == "teach");
        let mut hints_used = 0u32;

        for hist_action in req.history {
            let _ = execute_grade_action(
                &mut session,
                &ordered_slots,
                &req.near_miss_hints,
                &req.deal_mode,
                convert_romaji,
                &mut in_teach_card,
                &mut hints_used,
                hist_action,
            );
        }

        let outcome = execute_grade_action(
            &mut session,
            &ordered_slots,
            &req.near_miss_hints,
            &req.deal_mode,
            convert_romaji,
            &mut in_teach_card,
            &mut hints_used,
            req.action,
        );

        let status = session.status();
        let lv = session.learner_view();
        let metrics = session.metrics();
        let damped_evidence =
            compute_damped_evidence(&session, &req.deal_mode, req.srs_update_eligible);

        let resp = GradeCardResponse {
            ok: true,
            wasm_abi: WASM_ABI_V1,
            accepted: outcome.accepted,
            duplicate_noop: outcome.duplicate_noop,
            completed: status == SessionStatus::Completed,
            given_up: status == SessionStatus::GivenUp,
            abstained: status == SessionStatus::Abstained,
            status,
            feedback_code: outcome.feedback_code,
            placed_fragments: lv.placed_fragments,
            collapsed_partial: lv.collapsed_partial,
            completed_sentence: lv.completed_sentence,
            more_needed: lv.more_needed,
            ready_to_submit: session.ready_to_submit(),
            required_register,
            locked_register: session.locked_register().map(ToOwned::to_owned),
            expected_register: outcome.expected_register,
            detected_register: outcome.detected_register,
            near_miss_hint: outcome.near_miss_hint,
            typed: outcome.typed,
            hints_used,
            score_delta: outcome.score_delta,
            effective_score: session.effective_score(),
            credit_tier: metrics.credit_tier,
            credit_bps: session.credit_bps(),
            one_shot_complete: metrics.one_shot_complete,
            iterative_partial_credit: metrics.iterative_partial_credit,
            damped_evidence,
            last_contrast_near_misses: session.last_contrast_near_misses(),
            adjudication_ticket: outcome.adjudication_ticket,
        };
        serde_json::to_value(resp).map_err(|e| format!("serialize grade_card resp: {e}"))
    }

    fn handle_grade_vocab(raw_req: Value) -> Result<Value, String> {
        let req: GradeVocabRequest =
            serde_json::from_value(raw_req).map_err(|e| format!("invalid grade_vocab req: {e}"))?;
        let trimmed = req.raw_input.trim();
        let candidate = if !req.is_symbolic {
            convert_line_with_input_engine(trimmed)
        } else {
            trimmed.to_owned()
        };

        let resp = if candidate.is_empty() {
            GradeVocabResponse {
                ok: true,
                wasm_abi: WASM_ABI_V1,
                accepted: false,
                completed: false,
                confusable_near_miss: false,
                feedback_code: "NOOP_EMPTY_INPUT",
                normalized_input: String::new(),
                score_delta: 0,
                typed: None,
                sibling_lp_id: None,
            }
        } else if !req.is_symbolic && candidate.chars().any(|c| c.is_ascii_alphabetic()) {
            GradeVocabResponse {
                ok: true,
                wasm_abi: WASM_ABI_V1,
                accepted: false,
                completed: false,
                confusable_near_miss: false,
                feedback_code: "unfinished",
                normalized_input: candidate.clone(),
                score_delta: 0,
                typed: Some(candidate),
                sibling_lp_id: None,
            }
        } else {
            let normalized_input = normalize_vocab_surface(&candidate);
            match grade_vocab_input(&req.vocab_spec, &candidate) {
                VocabGradeOutcome::Matched => {
                    let assisted = req.hints_used > 0 || req.had_error;
                    GradeVocabResponse {
                        ok: true,
                        wasm_abi: WASM_ABI_V1,
                        accepted: true,
                        completed: true,
                        confusable_near_miss: false,
                        feedback_code: if assisted {
                            FEEDBACK_VOCAB_ASSISTED_COMPLETE
                        } else {
                            FEEDBACK_VOCAB_RECALL_CORRECT
                        },
                        normalized_input,
                        score_delta: if assisted {
                            VOCAB_ASSISTED_SCORE_DELTA
                        } else {
                            VOCAB_RECALL_SCORE_DELTA
                        },
                        typed: None,
                        sibling_lp_id: None,
                    }
                }
                VocabGradeOutcome::LoneFragment => GradeVocabResponse {
                    ok: true,
                    wasm_abi: WASM_ABI_V1,
                    accepted: false,
                    completed: false,
                    confusable_near_miss: false,
                    feedback_code: "REJECT_LONE_FRAGMENT",
                    normalized_input,
                    score_delta: 0,
                    typed: None,
                    sibling_lp_id: None,
                },
                VocabGradeOutcome::ConfusableNearMiss { sibling_lp_id } => GradeVocabResponse {
                    ok: true,
                    wasm_abi: WASM_ABI_V1,
                    accepted: false,
                    completed: false,
                    confusable_near_miss: true,
                    feedback_code: FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS,
                    normalized_input,
                    score_delta: 0,
                    typed: None,
                    sibling_lp_id: Some(sibling_lp_id.as_str().to_owned()),
                },
                VocabGradeOutcome::Unmatched => GradeVocabResponse {
                    ok: true,
                    wasm_abi: WASM_ABI_V1,
                    accepted: false,
                    completed: false,
                    confusable_near_miss: false,
                    feedback_code: FEEDBACK_VOCAB_RECALL_ERROR,
                    normalized_input,
                    score_delta: 0,
                    typed: None,
                    sibling_lp_id: None,
                },
            }
        };

        serde_json::to_value(resp).map_err(|e| format!("serialize grade_vocab resp: {e}"))
    }

    fn handle_diff_attempts(raw_req: Value) -> Result<Value, String> {
        let req: DiffAttemptsRequest = serde_json::from_value(raw_req)
            .map_err(|e| format!("invalid diff_attempts req: {e}"))?;

        let attempt_diffs = if let Some(targets) = req.vocab_targets {
            let vocab_targets: Vec<String> = targets
                .iter()
                .map(|t| to_hiragana(t))
                .filter(|h| !h.is_empty())
                .collect();
            req.attempts
                .iter()
                .map(|attempt| {
                    let norm_src = attempt
                        .normalized_input
                        .as_deref()
                        .unwrap_or(&attempt.raw_input);
                    let norm_hira =
                        normalize_text_with_orthography_readings(norm_src, &req.extra_readings);
                    diff_attempt_against_paths(&attempt.raw_input, &norm_hira, &vocab_targets)
                })
                .collect()
        } else if let Some(lattice) = req.lattice {
            req.attempts
                .iter()
                .map(|attempt| {
                    let norm_src = attempt
                        .normalized_input
                        .as_deref()
                        .unwrap_or(&attempt.raw_input);
                    diff_attempt_against_lattice_with_alts(
                        &attempt.raw_input,
                        norm_src,
                        &lattice,
                        &req.slot_host_partials,
                        &req.sentence_alternatives,
                        &req.extra_readings,
                    )
                })
                .collect()
        } else {
            return Err("diff_attempts requires either lattice or vocab_targets".to_owned());
        };

        let resp = DiffAttemptsResponse {
            ok: true,
            wasm_abi: WASM_ABI_V1,
            attempt_diffs,
        };
        serde_json::to_value(resp).map_err(|e| format!("serialize diff_attempts resp: {e}"))
    }

    fn dispatch_request(stdin_str: &str) -> Result<Value, String> {
        let raw_req: Value =
            serde_json::from_str(stdin_str).map_err(|e| format!("invalid JSON request: {e}"))?;
        let env: BridgeEnvelope = serde_json::from_value(raw_req.clone())
            .map_err(|e| format!("invalid request envelope: {e}"))?;

        if env.wasm_abi.as_deref() != Some(WASM_ABI_V1) {
            return Err(format!(
                "unsupported wasm_abi: expected {:?}, got {:?}",
                WASM_ABI_V1, env.wasm_abi
            ));
        }

        match env.op.as_str() {
            "input_apply" => handle_input_apply(raw_req),
            "grade_card" => handle_grade_card(raw_req),
            "grade_vocab" => handle_grade_vocab(raw_req),
            "diff_attempts" => handle_diff_attempts(raw_req),
            other => Err(format!("unknown wasm bridge op: {other}")),
        }
    }

    pub fn run() {
        let mut stdin_buf = String::new();
        if let Err(err) = io::stdin().read_to_string(&mut stdin_buf) {
            let _ = io::stderr().write_all(format!("failed to read stdin: {err}\n").as_bytes());
            std::process::exit(1);
        }

        let response = match dispatch_request(&stdin_buf) {
            Ok(val) => val,
            Err(err) => json!({
                "ok": false,
                "wasm_abi": WASM_ABI_V1,
                "error": err,
            }),
        };

        let serialized = serde_json::to_string(&response).unwrap_or_else(|e| {
            format!("{{\"ok\":false,\"wasm_abi\":\"v1\",\"error\":\"serialization error: {e}\"}}")
        });
        let mut stdout = io::stdout().lock();
        if stdout.write_all(serialized.as_bytes()).is_err()
            || stdout.write_all(b"\n").is_err()
            || stdout.flush().is_err()
        {
            std::process::exit(1);
        }
    }
}

#[cfg(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde"))]
fn main() {
    bridge::run();
}

#[cfg(not(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde")))]
fn main() {
    println!(
        "{{\"ok\":false,\"wasm_abi\":\"v1\",\"error\":\"kg_wasm_bridge requires features wasm and serde\"}}"
    );
    std::process::exit(1);
}
