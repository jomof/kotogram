use kg_contracts::{
    ClockTick, Command, CommandEnvelope, EditionRef, Event, EvidenceChannel, FeedbackCategory,
    FixtureKind, JlptBand, LpId, LpKind, Reducer, RejectReason, RequestId, Seed, SessionMode,
    SessionRev, StudyActivityMode, View, VocabEvidenceKind, VocabItemId, VocabQuizKind,
    FEEDBACK_VOCAB_ABSTAIN_CHALLENGED, FEEDBACK_VOCAB_ASSISTED_COMPLETE,
    FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS, FEEDBACK_VOCAB_MODE_ACTIVE,
    FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS, FEEDBACK_VOCAB_RECALL_CORRECT, FEEDBACK_VOCAB_RECALL_ERROR,
};
use kg_core::{
    apply_events, profile_summary, symbolic_smoke_catalog, symbolic_vocab_catalog, CoreEngine,
    SessionState, VocabCatalog, VocabItemSpec,
};

fn req(n: u64) -> RequestId {
    RequestId::new(format!("22222222-0000-4000-8000-{n:012x}")).unwrap()
}

fn env(n: u64, rev: u64, command: Command) -> CommandEnvelope {
    CommandEnvelope {
        request_id: req(n),
        session_rev: SessionRev(rev),
        command,
    }
}

fn assert_no_vocab_leak(view: &View, spec: &VocabItemSpec) {
    let raw = serde_json::to_string(view).unwrap();
    for secret in spec
        .all_secret_tokens()
        .into_iter()
        .chain([spec.vocab_item_id.as_str(), spec.lp_id.as_str()])
    {
        assert!(
            !raw.contains(secret),
            "LEAK: secret token {secret:?} appeared in pre-close View: {raw}"
        );
    }
}

#[test]
fn mode_switch_preserves_active_sentence_and_vocab_has_zero_leaks_or_contextual_pollution() {
    let vocab = symbolic_vocab_catalog();
    let engine = CoreEngine::new(symbolic_smoke_catalog()).with_vocab_catalog(vocab.clone());
    let edition = EditionRef::unratified();
    let seed = Seed(0);
    let mut state = SessionState::new(edition.clone());

    // Start a sentence attempt.
    let (ev, v1) = engine
        .reduce(
            &state,
            &env(1, 0, Command::SessionNext),
            ClockTick(100),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert_eq!(v1.activity_mode, StudyActivityMode::SentenceProduction);
    assert_eq!(
        v1.active_prompt.as_ref().unwrap().activity_channel,
        EvidenceChannel::SentenceProduction
    );

    // Switch to VocabStandalone mid-attempt: active sentence is NOT forfeited.
    let (ev, v2) = engine
        .reduce(
            &state,
            &env(
                2,
                1,
                Command::SessionSetActivityMode {
                    mode: StudyActivityMode::VocabStandalone,
                },
            ),
            ClockTick(200),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert_eq!(v2.activity_mode, StudyActivityMode::VocabStandalone);
    assert_eq!(
        v2.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_MODE_ACTIVE
    );
    assert!(state.active.is_some());
    assert_eq!(
        v2.active_prompt.as_ref().unwrap().activity_channel,
        EvidenceChannel::SentenceProduction
    );

    // Next deal enters VocabStandalone (item 0: MeaningToSurface).
    let (ev, v3) = engine
        .reduce(
            &state,
            &env(3, 2, Command::SessionNext),
            ClockTick(300),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let item0 = &vocab.items[0];
    let pv = v3.active_prompt.as_ref().unwrap();
    assert_eq!(pv.activity_channel, EvidenceChannel::VocabStandalone);
    assert_eq!(pv.vocab_quiz_kind, Some(VocabQuizKind::MeaningToSurface));
    assert_eq!(pv.collapsed_partial, "___");
    assert!(pv.more_needed);
    assert_no_vocab_leak(&v3, item0);

    // Bare fragment rejection is non-punitive (no VocabStandaloneError).
    let (ev, v_frag) = engine
        .reduce(
            &state,
            &env(
                4,
                3,
                Command::AttemptSubmit {
                    input: "sym_frag_x".to_string(),
                },
            ),
            ClockTick(400),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert!(!v_frag.active_prompt.as_ref().unwrap().had_error);
    assert!(state.vocab_evidence_log.is_empty());

    // Confusable sibling emits ConfusableNearMiss + VocabStandaloneError + zero leak.
    let (ev, v_conf) = engine
        .reduce(
            &state,
            &env(
                5,
                4,
                Command::AttemptSubmit {
                    input: "sym_word_a_conf".to_string(),
                },
            ),
            ClockTick(500),
            seed,
            &edition,
        )
        .unwrap();
    assert!(ev.iter().any(|e| matches!(
        e,
        Event::VocabAttemptGraded {
            evidence: VocabEvidenceKind::VocabStandaloneError,
            ..
        }
    )));
    assert!(ev.iter().any(|e| matches!(
        e,
        Event::AttemptRejected {
            reason: RejectReason::ConfusableNearMiss,
            ..
        }
    )));
    assert_eq!(
        v_conf.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS
    );
    assert_no_vocab_leak(&v_conf, item0);
    state = apply_events(&state, &ev);

    // Correct answer after confusable error -> VocabStandaloneAssisted (no retry laundering!).
    let (ev, v_retry) = engine
        .reduce(
            &state,
            &env(
                6,
                5,
                Command::AttemptSubmit {
                    input: "sym_word_a".to_string(),
                },
            ),
            ClockTick(650),
            seed,
            &edition,
        )
        .unwrap();
    assert!(matches!(
        ev.as_slice(),
        [Event::VocabAttemptGraded {
            evidence: VocabEvidenceKind::VocabStandaloneAssisted,
            first_attempt_clean: false,
            assisted: true,
            elapsed_active_ms: 350,
            ..
        }]
    ));
    assert_eq!(
        v_retry.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_ASSISTED_COMPLETE
    );
    assert_eq!(v_retry.mode, SessionMode::CompletedAttempt);
    state = apply_events(&state, &ev);

    // Item 1 (SurfaceToReading): rejects orthographic surface, then accepts reading on clean item 2.
    let (ev, v_deal1) = engine
        .reduce(
            &state,
            &env(7, 6, Command::SessionNext),
            ClockTick(700),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert_no_vocab_leak(&v_deal1, &vocab.items[1]);
    let (ev, v_ortho_err) = engine
        .reduce(
            &state,
            &env(
                8,
                7,
                Command::AttemptSubmit {
                    input: "sym_ortho_b".to_string(),
                },
            ),
            ClockTick(800),
            seed,
            &edition,
        )
        .unwrap();
    assert_eq!(
        v_ortho_err.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_RECALL_ERROR
    );
    state = apply_events(&state, &ev);
    // Give up records VocabStandaloneExposed.
    let (ev, v_gu) = engine
        .reduce(
            &state,
            &env(9, 8, Command::SessionGiveUp),
            ClockTick(900),
            seed,
            &edition,
        )
        .unwrap();
    assert!(matches!(
        ev.as_slice(),
        [Event::VocabAttemptGraded {
            evidence: VocabEvidenceKind::VocabStandaloneExposed,
            ..
        }]
    ));
    assert_eq!(v_gu.mode, SessionMode::CompletedAttempt);
    state = apply_events(&state, &ev);

    // Item 2 (ConfusableDisambiguation): clean first-attempt recall -> VocabStandaloneRecall.
    let (ev, v_deal2) = engine
        .reduce(
            &state,
            &env(10, 9, Command::SessionNext),
            ClockTick(1000),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert_no_vocab_leak(&v_deal2, &vocab.items[2]);
    let (ev, v_clean) = engine
        .reduce(
            &state,
            &env(
                11,
                10,
                Command::AttemptSubmit {
                    input: "sym_word_c".to_string(),
                },
            ),
            ClockTick(1100),
            seed,
            &edition,
        )
        .unwrap();
    assert!(matches!(
        ev.as_slice(),
        [Event::VocabAttemptGraded {
            evidence: VocabEvidenceKind::VocabStandaloneRecall,
            first_attempt_clean: true,
            assisted: false,
            ..
        }]
    ));
    assert_eq!(
        v_clean.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_RECALL_CORRECT
    );
    state = apply_events(&state, &ev);

    // Idempotent replay produces zero duplicate events and unchanged counts.
    let (ev_dup, _) = engine
        .reduce(
            &state,
            &env(
                11,
                10,
                Command::AttemptSubmit {
                    input: "sym_word_c".to_string(),
                },
            ),
            ClockTick(1150),
            seed,
            &edition,
        )
        .unwrap();
    assert!(ev_dup.is_empty());

    // Hint + unseen-alt abstain on next item.
    let (ev, _) = engine
        .reduce(
            &state,
            &env(12, 11, Command::SessionNext),
            ClockTick(1200),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let (ev, v_hint) = engine
        .reduce(
            &state,
            &env(13, 12, Command::SessionHint),
            ClockTick(1250),
            seed,
            &edition,
        )
        .unwrap();
    assert_no_vocab_leak(&v_hint, item0);
    state = apply_events(&state, &ev);
    let (ev, v_abs) = engine
        .reduce(
            &state,
            &env(
                14,
                13,
                Command::FeedbackSubmit {
                    category: FeedbackCategory::UnseenValidAlt,
                    note: None,
                },
            ),
            ClockTick(1300),
            seed,
            &edition,
        )
        .unwrap();
    assert!(ev.iter().any(|e| matches!(
        e,
        Event::VocabAttemptGraded {
            evidence: VocabEvidenceKind::VocabStandaloneAbstain,
            ..
        }
    )));
    assert_eq!(
        v_abs.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_ABSTAIN_CHALLENGED
    );
    state = apply_events(&state, &ev);

    // Zero contextual pollution.
    let summary = profile_summary(&state);
    assert_eq!(summary.completed_attempts, 0);
    assert_eq!(summary.first_attempt_clean_count, 0);
    assert_eq!(summary.unaided_error_count, 0);
    assert_eq!(summary.abstain_count, 0);
    assert_eq!(summary.score, 0);
    assert!(state.evidence_log.is_empty());
    assert_eq!(summary.vocab_standalone_completed_count, 2);
    assert_eq!(summary.vocab_standalone_unaided_count, 1);
    assert!(state
        .vocab_evidence_log
        .iter()
        .any(|r| r.kind == VocabEvidenceKind::VocabStandaloneError));
}

#[test]
fn holdout_and_grammar_items_are_excluded_and_mixed_interleaved_alternates() {
    let ineligible_catalog = VocabCatalog {
        items: vec![
            VocabItemSpec {
                vocab_item_id: VocabItemId::new("sym.vocab.holdout").unwrap(),
                lp_id: LpId::new("sym.lp.v.holdout").unwrap(),
                lp_kind: LpKind::LexemeSense,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                quiz_kind: VocabQuizKind::MeaningToSurface,
                prompt_token: "[SYM:HOLDOUT]".to_string(),
                required_register: None,
                accepted_surfaces: vec!["secret_holdout".to_string()],
                canonical_display: "SECRET_HOLDOUT".to_string(),
                canonical_reading: None,
                accepted_readings: Vec::new(),
                hint_cues: Vec::new(),
                confusables: Vec::new(),
                is_holdout: true,
                is_root: false,
                is_tail: false,
            },
            VocabItemSpec {
                vocab_item_id: VocabItemId::new("sym.vocab.grammar").unwrap(),
                lp_id: LpId::new("sym.lp.g.grammar").unwrap(),
                lp_kind: LpKind::Grammar,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                quiz_kind: VocabQuizKind::MeaningToSurface,
                prompt_token: "[SYM:GRAM]".to_string(),
                required_register: None,
                accepted_surfaces: vec!["secret_gram".to_string()],
                canonical_display: "SECRET_GRAM".to_string(),
                canonical_reading: None,
                accepted_readings: Vec::new(),
                hint_cues: Vec::new(),
                confusables: Vec::new(),
                is_holdout: false,
                is_root: false,
                is_tail: false,
            },
        ],
    };
    let engine = CoreEngine::new(symbolic_smoke_catalog()).with_vocab_catalog(ineligible_catalog);
    let edition = EditionRef::unratified();
    let mut state = SessionState::new(edition.clone());

    let (ev, _) = engine
        .reduce(
            &state,
            &env(
                1,
                0,
                Command::SessionSetActivityMode {
                    mode: StudyActivityMode::VocabStandalone,
                },
            ),
            ClockTick(10),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let (ev, view) = engine
        .reduce(
            &state,
            &env(2, 1, Command::SessionNext),
            ClockTick(20),
            Seed(0),
            &edition,
        )
        .unwrap();
    assert!(matches!(
        ev.as_slice(),
        [Event::CorpusTicketRequested { .. }]
    ));
    assert_eq!(view.mode, SessionMode::NoApprovedContent);
    assert_eq!(
        view.last_feedback.as_ref().unwrap().code,
        FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS
    );

    // MixedInterleaved alternates sentence -> vocab -> sentence -> vocab.
    let mixed_engine =
        CoreEngine::new(symbolic_smoke_catalog()).with_vocab_catalog(symbolic_vocab_catalog());
    let mut mstate = SessionState::new(edition.clone());
    let (ev, _) = mixed_engine
        .reduce(
            &mstate,
            &env(
                10,
                0,
                Command::SessionSetActivityMode {
                    mode: StudyActivityMode::MixedInterleaved,
                },
            ),
            ClockTick(10),
            Seed(0),
            &edition,
        )
        .unwrap();
    mstate = apply_events(&mstate, &ev);
    let expected = [
        EvidenceChannel::SentenceProduction,
        EvidenceChannel::VocabStandalone,
        EvidenceChannel::SentenceProduction,
        EvidenceChannel::VocabStandalone,
    ];
    for (idx, exp) in expected.into_iter().enumerate() {
        let (ev, v) = mixed_engine
            .reduce(
                &mstate,
                &env(20 + idx as u64, (idx + 1) as u64, Command::SessionNext),
                ClockTick(100 + idx as i64),
                Seed(0),
                &edition,
            )
            .unwrap();
        mstate = apply_events(&mstate, &ev);
        assert_eq!(v.active_prompt.as_ref().unwrap().activity_channel, exp);
    }
}

#[test]
fn particle_homophone_vocab_targets_and_confusables_precede_lone_fragment_guard() {
    use kg_core::{grade_vocab_input, VocabConfusable, VocabGradeOutcome};

    let target_tok = kg_grade::BARE_PARTICLES[0];
    let conf_tok = kg_grade::BARE_PARTICLES[1];
    let unrelated_tok = kg_grade::BARE_PARTICLES[2];
    let spec = VocabItemSpec {
        vocab_item_id: VocabItemId::new("sym.vocab.n5.homophone_01").unwrap(),
        lp_id: LpId::new("sym.lp.v.n5.homophone_01").unwrap(),
        lp_kind: LpKind::LexemeSense,
        fixture_kind: FixtureKind::SymbolicFixture,
        rubric_points_eligible: false,
        band: JlptBand::N5,
        quiz_kind: VocabQuizKind::MeaningToSurface,
        prompt_token: "[SYM:VOCAB:HOMO:001]".to_string(),
        required_register: None,
        accepted_surfaces: vec![target_tok.to_string(), "sym_frag_never_match".to_string()],
        canonical_display: "SYM_HOMO_01".to_string(),
        canonical_reading: None,
        accepted_readings: vec![target_tok.to_string()],
        hint_cues: Vec::new(),
        confusables: vec![VocabConfusable {
            sibling_lp_id: LpId::new("sym.lp.v.n5.homophone_sib").unwrap(),
            relation: "homophone".to_string(),
            accepted_surfaces: vec![conf_tok.to_string()],
        }],
        is_holdout: false,
        is_root: true,
        is_tail: false,
    };

    assert_eq!(
        grade_vocab_input(&spec, target_tok),
        VocabGradeOutcome::Matched
    );
    assert_eq!(
        grade_vocab_input(&spec, conf_tok),
        VocabGradeOutcome::ConfusableNearMiss {
            sibling_lp_id: LpId::new("sym.lp.v.n5.homophone_sib").unwrap(),
        }
    );
    assert_eq!(
        grade_vocab_input(&spec, unrelated_tok),
        VocabGradeOutcome::LoneFragment
    );
    // `sym_frag_` prefix guard remains first regardless of target table.
    assert_eq!(
        grade_vocab_input(&spec, "sym_frag_never_match"),
        VocabGradeOutcome::LoneFragment
    );
}

#[test]
fn vocab_leak_detector_and_no_back_to_back_vocab_after_mode_switch() {
    let vocab = symbolic_vocab_catalog();
    for item in &vocab.items {
        assert!(!item.has_pre_close_leak());
    }
    let mut leaky = vocab.items[0].clone();
    leaky.prompt_token = "Cue with SYM_WORD_A_ALT inside".to_string();
    assert!(leaky.has_pre_close_leak());

    let mut leaky_hint = vocab.items[0].clone();
    leaky_hint.hint_cues = vec!["Contains sym.lp.v.n5.lex_01".to_string()];
    assert!(leaky_hint.has_pre_close_leak());

    let mut leaky_sib = vocab.items[0].clone();
    leaky_sib.prompt_token = "Cue leaking SYM.LP.V.N5.LEX_02".to_string();
    assert!(leaky_sib.has_pre_close_leak());

    let mut leaky_sib_hint = vocab.items[0].clone();
    leaky_sib_hint.hint_cues = vec!["Hint leaking sym.lp.v.n5.lex_02".to_string()];
    assert!(leaky_sib_hint.has_pre_close_leak());

    let mut leaky_canon_reading = vocab.items[0].clone();
    leaky_canon_reading.canonical_reading = Some("sym_canon_secret".to_string());
    leaky_canon_reading.prompt_token = "Cue leaking SYM_CANON_SECRET".to_string();
    assert!(leaky_canon_reading.has_pre_close_leak());

    // Switching from VocabStandalone to MixedInterleaved immediately after a vocab deal
    // must deal a contextual sentence rather than a second back-to-back vocab turn.
    let engine = CoreEngine::new(symbolic_smoke_catalog()).with_vocab_catalog(vocab);
    let edition = EditionRef::unratified();
    let mut state = SessionState::new(edition.clone());
    let (ev, _) = engine
        .reduce(
            &state,
            &env(
                1,
                0,
                Command::SessionSetActivityMode {
                    mode: StudyActivityMode::VocabStandalone,
                },
            ),
            ClockTick(10),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let (ev, _) = engine
        .reduce(
            &state,
            &env(2, 1, Command::SessionNext),
            ClockTick(20),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let (ev, _) = engine
        .reduce(
            &state,
            &env(3, 2, Command::SessionNext),
            ClockTick(30),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    // total == 2 -> even; switching to MixedInterleaved must still deal sentence first.
    let (ev, _) = engine
        .reduce(
            &state,
            &env(
                4,
                3,
                Command::SessionSetActivityMode {
                    mode: StudyActivityMode::MixedInterleaved,
                },
            ),
            ClockTick(40),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let (_, v_after) = engine
        .reduce(
            &state,
            &env(5, 4, Command::SessionNext),
            ClockTick(50),
            Seed(0),
            &edition,
        )
        .unwrap();
    assert_eq!(
        v_after.active_prompt.as_ref().unwrap().activity_channel,
        EvidenceChannel::SentenceProduction
    );
}

#[test]
fn vocab_orthography_variants_match_in_core_with_reading_guard() {
    use kg_core::{grade_vocab_input, VocabGradeOutcome};

    let kodomo = VocabItemSpec {
        vocab_item_id: VocabItemId::new("vocab:lex.kodomo.child").unwrap(),
        lp_id: LpId::new("lp:lex.kodomo.child").unwrap(),
        lp_kind: LpKind::LexemeSense,
        fixture_kind: FixtureKind::Production,
        rubric_points_eligible: false,
        band: JlptBand::N5,
        quiz_kind: VocabQuizKind::MeaningToSurface,
        prompt_token: "A child".to_string(),
        required_register: None,
        accepted_surfaces: vec!["子供".to_string(), "こども".to_string()],
        canonical_display: "子供".to_string(),
        canonical_reading: Some("こども".to_string()),
        accepted_readings: vec!["こども".to_string()],
        hint_cues: Vec::new(),
        confusables: Vec::new(),
        is_holdout: false,
        is_root: true,
        is_tail: false,
    };
    assert_eq!(grade_vocab_input(&kodomo, "子ども"), VocabGradeOutcome::Matched);
    assert_eq!(grade_vocab_input(&kodomo, "小供"), VocabGradeOutcome::Unmatched);

    let iriguchi_reading = VocabItemSpec {
        vocab_item_id: VocabItemId::new("vocab:lex.iriguchi.reading").unwrap(),
        lp_id: LpId::new("lp:lex.iriguchi.entrance").unwrap(),
        lp_kind: LpKind::Orthography,
        fixture_kind: FixtureKind::Production,
        rubric_points_eligible: false,
        band: JlptBand::N5,
        quiz_kind: VocabQuizKind::SurfaceToReading,
        prompt_token: "入口".to_string(),
        required_register: None,
        accepted_surfaces: vec!["入口".to_string()],
        canonical_display: "いりぐち".to_string(),
        canonical_reading: Some("いりぐち".to_string()),
        accepted_readings: vec!["いりぐち".to_string()],
        hint_cues: Vec::new(),
        confusables: Vec::new(),
        is_holdout: false,
        is_root: true,
        is_tail: false,
    };
    assert_eq!(
        grade_vocab_input(&iriguchi_reading, "入り口"),
        VocabGradeOutcome::Unmatched
    );
    assert_eq!(
        grade_vocab_input(&iriguchi_reading, "いりぐち"),
        VocabGradeOutcome::Matched
    );

    // `電話` vs `電話する` (and similar N vs Nする / Nな / N的 pairs) must classify as near-miss / reject.
    use kg_core::VocabConfusable;
    let confusable_pairs = [
        ("vocab:lex.denwa-suru", "lp:lex.denwa-suru", "電話する", "電話し", "でんわする", "でんわし", "lp:lex.denwa", "電話", "でんわ"),
        ("vocab:lex.benkyou-suru", "lp:lex.benkyou-suru", "勉強する", "勉強し", "べんきょうする", "べんきょうし", "lp:lex.benkyou", "勉強", "べんきょう"),
        ("vocab:lex.shinpai-suru", "lp:lex.shinpai-suru", "心配する", "心配し", "しんぱいする", "しんぱいし", "lp:lex.shinpai", "心配", "しんぱい"),
        ("vocab:lex.shigoto-suru", "lp:lex.shigoto-suru", "仕事する", "仕事し", "しごとする", "しごとし", "lp:lex.shigoto", "仕事", "しごと"),
        ("vocab:lex.yakusoku-suru", "lp:lex.yakusoku-suru", "約束する", "約束し", "やくそくする", "やくそくし", "lp:lex.yakusoku", "約束", "やくそく"),
    ];
    for (vid, lid, lemma, stem, r_lemma, r_stem, sib_lid, noun, r_noun) in confusable_pairs {
        let sib_id = LpId::new(sib_lid).unwrap();
        let spec = VocabItemSpec {
            vocab_item_id: VocabItemId::new(vid).unwrap(),
            lp_id: LpId::new(lid).unwrap(),
            lp_kind: LpKind::LexemeSense,
            fixture_kind: FixtureKind::Production,
            rubric_points_eligible: false,
            band: JlptBand::N5,
            quiz_kind: VocabQuizKind::MeaningToSurface,
            prompt_token: "Action".to_string(),
            required_register: None,
            accepted_surfaces: vec![
                lemma.to_string(),
                stem.to_string(),
                r_lemma.to_string(),
                r_stem.to_string(),
            ],
            canonical_display: lemma.to_string(),
            canonical_reading: Some(r_lemma.to_string()),
            accepted_readings: vec![r_stem.to_string(), r_lemma.to_string()],
            hint_cues: Vec::new(),
            confusables: vec![VocabConfusable {
                sibling_lp_id: sib_id.clone(),
                relation: "morphological_syncretism".to_string(),
                accepted_surfaces: vec![noun.to_string(), r_noun.to_string()],
            }],
            is_holdout: false,
            is_root: true,
            is_tail: false,
        };
        assert_eq!(grade_vocab_input(&spec, lemma), VocabGradeOutcome::Matched);
        assert_eq!(
            grade_vocab_input(&spec, noun),
            VocabGradeOutcome::ConfusableNearMiss {
                sibling_lp_id: sib_id.clone(),
            }
        );
        assert_eq!(
            grade_vocab_input(&spec, r_noun),
            VocabGradeOutcome::ConfusableNearMiss {
                sibling_lp_id: sib_id,
            }
        );
        for non_match in [format!("{noun}な"), format!("{noun}的"), format!("{noun}だ")] {
            assert_eq!(
                grade_vocab_input(&spec, &non_match),
                VocabGradeOutcome::Unmatched
            );
        }
    }
}
