use kg_contracts::{
    AttemptId, Command, CommandEnvelope, EditionRef, Event, EvidenceChannel, EvidenceKind,
    FixtureKind, JlptBand, LpId, LpKind, PlacedFragment, ProfileSummary, PromptView, RejectReason,
    RequestId, RpcMethod, Seed, SessionMode, SessionRev, StudyActivityMode, View,
    VocabEvidenceKind, VocabEvidenceRecord, VocabItemId, VocabQuizKind,
    FEEDBACK_VOCAB_ABSTAIN_CHALLENGED, FEEDBACK_VOCAB_ASSISTED_COMPLETE,
    FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS, FEEDBACK_VOCAB_MODE_ACTIVE,
    FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS, FEEDBACK_VOCAB_RECALL_CORRECT, FEEDBACK_VOCAB_RECALL_ERROR,
};
use serde_json::{json, Value};

fn req() -> RequestId {
    RequestId::new("11111111-2222-4333-8444-555555555555").unwrap()
}

#[test]
fn evidence_kind_all_remains_exact_six_contextual_variants() {
    assert_eq!(EvidenceKind::ALL.len(), 6);
    assert_eq!(
        EvidenceKind::ALL,
        [
            EvidenceKind::UnaidedCorrect,
            EvidenceKind::UnaidedError,
            EvidenceKind::AssistedOrHint,
            EvidenceKind::ExposedOnly,
            EvidenceKind::Unobserved,
            EvidenceKind::AbstainUnseenAlt,
        ]
    );
}

#[test]
fn standalone_vocab_enums_and_rpc_method_roundtrip() {
    for (mode, wire) in [
        (StudyActivityMode::SentenceProduction, "sentence_production"),
        (StudyActivityMode::VocabStandalone, "vocab_standalone"),
        (StudyActivityMode::MixedInterleaved, "mixed_interleaved"),
    ] {
        assert_eq!(mode.as_str(), wire);
        assert_eq!(serde_json::to_value(mode).unwrap(), json!(wire));
        assert_eq!(
            serde_json::from_value::<StudyActivityMode>(json!(wire)).unwrap(),
            mode
        );
    }

    for (ch, wire) in [
        (EvidenceChannel::SentenceProduction, "sentence_production"),
        (EvidenceChannel::VocabStandalone, "vocab_standalone"),
    ] {
        assert_eq!(ch.as_str(), wire);
        assert_eq!(serde_json::to_value(ch).unwrap(), json!(wire));
        assert_eq!(
            serde_json::from_value::<EvidenceChannel>(json!(wire)).unwrap(),
            ch
        );
    }

    for (qk, wire) in [
        (VocabQuizKind::MeaningToSurface, "meaning_to_surface"),
        (VocabQuizKind::SurfaceToReading, "surface_to_reading"),
        (
            VocabQuizKind::ConfusableDisambiguation,
            "confusable_disambiguation",
        ),
    ] {
        assert_eq!(qk.as_str(), wire);
        assert_eq!(serde_json::to_value(qk).unwrap(), json!(wire));
        assert_eq!(
            serde_json::from_value::<VocabQuizKind>(json!(wire)).unwrap(),
            qk
        );
    }

    assert_eq!(VocabEvidenceKind::ALL.len(), 5);
    assert!(VocabEvidenceKind::VocabStandaloneRecall.updates_srs());
    assert!(VocabEvidenceKind::VocabStandaloneError.updates_srs());
    assert!(!VocabEvidenceKind::VocabStandaloneAssisted.updates_srs());
    assert!(!VocabEvidenceKind::VocabStandaloneExposed.updates_srs());
    assert!(!VocabEvidenceKind::VocabStandaloneAbstain.updates_srs());
    for kind in VocabEvidenceKind::ALL {
        assert!(!kind.can_be_erased_by_retry());
        let v = serde_json::to_value(kind).unwrap();
        assert_eq!(
            serde_json::from_value::<VocabEvidenceKind>(v).unwrap(),
            kind
        );
    }

    assert_eq!(RpcMethod::SessionSetMode.as_str(), "session.set_mode");
    assert!(RpcMethod::SessionSetMode.is_mutating());
    assert_eq!(
        serde_json::to_value(RpcMethod::SessionSetMode).unwrap(),
        json!("session.set_mode")
    );
    assert_eq!(
        serde_json::from_value::<RpcMethod>(json!("session.set_mode")).unwrap(),
        RpcMethod::SessionSetMode
    );

    assert_eq!(
        serde_json::to_value(RejectReason::ConfusableNearMiss).unwrap(),
        json!("confusable_near_miss")
    );

    assert!(LpKind::LexemeSense.is_vocab());
    assert!(LpKind::Collocation.is_vocab());
    assert!(LpKind::Orthography.is_vocab());
    assert!(!LpKind::Grammar.is_vocab());
    assert!(!LpKind::MorphologyRule.is_vocab());

    let codes = [
        FEEDBACK_VOCAB_MODE_ACTIVE,
        FEEDBACK_VOCAB_RECALL_CORRECT,
        FEEDBACK_VOCAB_RECALL_ERROR,
        FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS,
        FEEDBACK_VOCAB_ASSISTED_COMPLETE,
        FEEDBACK_VOCAB_ABSTAIN_CHALLENGED,
        FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS,
    ];
    assert_eq!(codes.len(), 7);
    assert!(codes.iter().all(|c| c.starts_with("VOCAB_")));
}

#[test]
fn additive_command_and_events_roundtrip_and_default_view_omits_vocab_fields() {
    let cmd = CommandEnvelope {
        request_id: req(),
        session_rev: SessionRev(1),
        command: Command::SessionSetActivityMode {
            mode: StudyActivityMode::MixedInterleaved,
        },
    };
    let cmd_json = serde_json::to_value(&cmd).unwrap();
    assert_eq!(cmd_json["command"]["type"], "session_set_activity_mode");
    assert_eq!(cmd_json["command"]["mode"], "mixed_interleaved");
    assert_eq!(
        serde_json::from_value::<CommandEnvelope>(cmd_json).unwrap(),
        cmd
    );

    let events = [
        Event::ActivityModeChanged {
            session_rev: SessionRev(2),
            request_id: req(),
            tick_ms: 100,
            mode: StudyActivityMode::VocabStandalone,
        },
        Event::VocabQuizDealt {
            session_rev: SessionRev(3),
            request_id: req(),
            tick_ms: 200,
            edition: EditionRef::unratified(),
            attempt_id: AttemptId::new("vatt_0_1").unwrap(),
            vocab_item_id: VocabItemId::new("sym.vocab.n5.lex_01").unwrap(),
            quiz_kind: VocabQuizKind::ConfusableDisambiguation,
            fixture_kind: FixtureKind::SymbolicFixture,
            seed: Seed(7),
        },
        Event::VocabAttemptGraded {
            session_rev: SessionRev(4),
            request_id: req(),
            tick_ms: 350,
            attempt_id: AttemptId::new("vatt_0_1").unwrap(),
            lp_id: LpId::new("sym.lp.v.n5.lex_01").unwrap(),
            evidence: VocabEvidenceKind::VocabStandaloneRecall,
            first_attempt_clean: true,
            assisted: false,
            elapsed_active_ms: 150,
        },
    ];
    for ev in &events {
        let encoded = serde_json::to_value(ev).unwrap();
        assert_eq!(serde_json::from_value::<Event>(encoded).unwrap(), *ev);
    }

    let rec = VocabEvidenceRecord {
        lp_id: LpId::new("sym.lp.v.n5.lex_01").unwrap(),
        kind: VocabEvidenceKind::VocabStandaloneError,
        tick_ms: 500,
    };
    assert_eq!(
        serde_json::from_value::<VocabEvidenceRecord>(serde_json::to_value(&rec).unwrap()).unwrap(),
        rec
    );

    let default_view = View {
        session_rev: SessionRev(1),
        edition: EditionRef::unratified(),
        mode: SessionMode::ActiveAttempt,
        activity_mode: StudyActivityMode::SentenceProduction,
        active_prompt: Some(PromptView {
            attempt_id: AttemptId::new("att_0_1").unwrap(),
            fixture_kind: FixtureKind::SymbolicFixture,
            rubric_points_eligible: false,
            band: JlptBand::N5,
            prompt_token: "[SYM:N5:001]".to_string(),
            required_register: None,
            locked_register: None,
            placed_fragments: vec![PlacedFragment {
                slot_id: "s1".to_string(),
                display: "D".to_string(),
            }],
            more_needed: false,
            collapsed_partial: String::new(),
            hints_used: 0,
            hint_cues: Vec::new(),
            had_error: false,
            abstained: false,
            given_up: false,
            activity_channel: EvidenceChannel::SentenceProduction,
            vocab_quiz_kind: None,
        }),
        last_feedback: None,
        score: 0,
        completed_attempts: 0,
        first_attempt_clean_count: 0,
        one_shot_complete_count: 0,
        assisted_completion_count: 0,
        pending_tickets: 0,
    };
    let val: Value = serde_json::to_value(&default_view).unwrap();
    assert!(val.get("activity_mode").is_none());
    assert!(val["active_prompt"].get("activity_channel").is_none());
    assert!(val["active_prompt"].get("vocab_quiz_kind").is_none());
    assert_eq!(serde_json::from_value::<View>(val).unwrap(), default_view);

    let legacy_summary = json!({
        "session_rev": 1,
        "edition": {"edition": "unratified", "digest": null},
        "score": 10,
        "completed_attempts": 1,
        "first_attempt_clean_count": 1,
        "assisted_completion_count": 0,
        "unaided_error_count": 0,
        "abstain_count": 0,
        "pending_tickets": 0
    });
    let parsed: ProfileSummary = serde_json::from_value(legacy_summary).unwrap();
    assert_eq!(parsed.vocab_standalone_completed_count, 0);
    assert_eq!(parsed.vocab_standalone_unaided_count, 0);
    let reencoded = serde_json::to_value(&parsed).unwrap();
    assert!(reencoded.get("vocab_standalone_completed_count").is_none());
    assert!(reencoded.get("vocab_standalone_unaided_count").is_none());
}
