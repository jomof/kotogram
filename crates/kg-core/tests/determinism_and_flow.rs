use std::fs;
use std::path::Path;

use kg_contracts::{
    ClockTick, Command, CommandEnvelope, EditionRef, Event, EvidenceKind, FeedbackCategory,
    FixtureKind, NoOpReason, Reducer, RegisterFormality, RejectReason, RequestId, Seed,
    SessionMode, SessionRev, View,
};
use kg_core::{
    apply_events, profile_summary, project_view, reduce, symbolic_smoke_catalog, CoreEngine,
    ReduceError, SessionState,
};

fn req(n: u64) -> RequestId {
    RequestId::new(format!("00000000-0000-4000-8000-{n:012x}")).unwrap()
}

fn env(n: u64, rev: u64, command: Command) -> CommandEnvelope {
    CommandEnvelope {
        request_id: req(n),
        session_rev: SessionRev(rev),
        command,
    }
}

fn assert_no_unfilled_answer_leak(
    view: &View,
    prompt_id: &kg_contracts::PromptId,
    engine: &CoreEngine,
) {
    let Some(prompt_view) = &view.active_prompt else {
        return;
    };
    let spec = engine.catalog().find(prompt_id).unwrap();
    let serialized = serde_json::to_string(view).unwrap();
    // 1. Opaque attempt_id only: prompt_id must never appear in View.
    assert!(
        !serialized.contains(spec.prompt_id.as_str()),
        "LEAK: prompt_id {:?} appeared in View: {}",
        spec.prompt_id.as_str(),
        serialized
    );
    // 2. Unfilled slot IDs, labels (before hints), accepted tokens, and display tokens must not appear.
    let placed_ids: std::collections::BTreeSet<&str> = prompt_view
        .placed_fragments
        .iter()
        .map(|f| f.slot_id.as_str())
        .collect();
    for slot_spec in &spec.slots {
        if placed_ids.contains(slot_spec.slot_id.as_str()) {
            continue;
        }
        if prompt_view.hints_used == 0 {
            assert!(
                !serialized.contains(&slot_spec.label),
                "LEAK: unfilled slot label {:?} appeared in View before hint: {}",
                slot_spec.label,
                serialized
            );
            assert!(
                !serialized.contains(&format!("\"{}\"", slot_spec.slot_id)),
                "LEAK: unfilled slot_id {:?} appeared in View before hint: {}",
                slot_spec.slot_id,
                serialized
            );
        }
        for variant in &slot_spec.variants {
            assert!(
                !serialized.contains(&variant.accepted_token),
                "LEAK: accepted_token {:?} appeared in active View for unfilled slot {:?}: {}",
                variant.accepted_token,
                slot_spec.slot_id,
                serialized
            );
            assert!(
                !serialized.contains(&variant.display_token),
                "LEAK: display_token {:?} appeared in active View for unfilled slot {:?}: {}",
                variant.display_token,
                slot_spec.slot_id,
                serialized
            );
        }
    }
}

#[test]
fn all_symbolic_smoke_fixtures_marked_zero_rubric_points() {
    let catalog = symbolic_smoke_catalog();
    assert_eq!(catalog.len(), 4);
    for prompt in &catalog.prompts {
        assert_eq!(prompt.fixture_kind, FixtureKind::SymbolicFixture);
        assert!(!prompt.rubric_points_eligible);
        assert!(prompt.prompt_id.as_str().starts_with("sym."));
        assert!(prompt.anchor_lp.is_symbolic_prefix());
    }
}

#[test]
fn out_of_order_register_lock_retry_no_erasure_and_noop() {
    let engine = CoreEngine::new(symbolic_smoke_catalog());
    let edition = EditionRef::unratified();
    let seed = Seed(1); // Starts directly on sym.prompt.n5.conj_pair_01
    let mut state = SessionState::new(edition.clone());

    let (ev, view) = engine
        .reduce(
            &state,
            &env(1, 0, Command::SessionNext),
            ClockTick(100),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let pid = state.active.as_ref().unwrap().prompt_id.clone();
    assert_eq!(pid.as_str(), "sym.prompt.n5.conj_pair_01");
    assert!(view
        .active_prompt
        .as_ref()
        .unwrap()
        .placed_fragments
        .is_empty());
    assert!(view.active_prompt.as_ref().unwrap().more_needed);
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    // Fill TIME out of order.
    let (ev, view) = engine
        .reduce(
            &state,
            &env(
                2,
                1,
                Command::AttemptSubmit {
                    input: "sym_time_past".into(),
                },
            ),
            ClockTick(200),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert_eq!(
        view.active_prompt.as_ref().unwrap().placed_fragments.len(),
        1
    );
    assert_eq!(
        view.active_prompt.as_ref().unwrap().placed_fragments[0].display,
        "SYM_TIME_PAST"
    );
    assert!(view.active_prompt.as_ref().unwrap().more_needed);
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    // Lone fragment rejected without crediting object slot AND without setting had_error
    let (ev, view) = engine
        .reduce(
            &state,
            &env(
                3,
                2,
                Command::AttemptSubmit {
                    input: "sym_frag_bare".into(),
                },
            ),
            ClockTick(300),
            seed,
            &edition,
        )
        .unwrap();
    assert!(matches!(
        ev[0],
        Event::AttemptRejected {
            reason: RejectReason::LoneFragment,
            ..
        }
    ));
    assert!(!view.active_prompt.as_ref().unwrap().had_error);
    state = apply_events(&state, &ev);
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    // Wrong register (`plain` when `polite` is required) records UnaidedError on polite_past_01
    let (ev, view) = engine
        .reduce(
            &state,
            &env(
                4,
                3,
                Command::AttemptSubmit {
                    input: "sym_pred_plain_past".into(),
                },
            ),
            ClockTick(400),
            seed,
            &edition,
        )
        .unwrap();
    match &ev[0] {
        Event::AttemptRejected {
            reason, evidence, ..
        } => {
            assert_eq!(*reason, RejectReason::RegisterMismatch);
            assert_eq!(evidence.len(), 1);
            assert_eq!(evidence[0].lp_id.as_str(), "sym.lp.n5.polite_past_01");
            assert_eq!(evidence[0].kind, EvidenceKind::UnaidedError);
        }
        other => panic!("expected AttemptRejected, got {other:?}"),
    }
    state = apply_events(&state, &ev);
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    // Retry with correct `polite` succeeds, locks polite branch, and NEVER erases UnaidedError
    let (ev, view) = engine
        .reduce(
            &state,
            &env(
                5,
                4,
                Command::AttemptSubmit {
                    input: "sym_pred_polite_past".into(),
                },
            ),
            ClockTick(500),
            seed,
            &edition,
        )
        .unwrap();
    match &ev[0] {
        Event::SlotFilled {
            branch_locked,
            evidence,
            ..
        } => {
            assert_eq!(*branch_locked, Some(RegisterFormality::Polite));
            let polite_ev = evidence
                .iter()
                .find(|e| e.lp_id.as_str() == "sym.lp.n5.polite_past_01")
                .unwrap();
            assert_eq!(polite_ev.kind, EvidenceKind::AssistedOrHint);
        }
        other => panic!("expected SlotFilled, got {other:?}"),
    }
    state = apply_events(&state, &ev);
    assert!(
        state.evidence_log.iter().any(|e| {
            e.lp_id.as_str() == "sym.lp.n5.polite_past_01" && e.kind == EvidenceKind::UnaidedError
        }),
        "UnaidedError must never be erased by retry"
    );
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    // Repeat Enter on already-filled slot is a no-op with zero duplicate evidence
    let ev_log_len = state.evidence_log.len();
    let (ev, _) = engine
        .reduce(
            &state,
            &env(
                6,
                5,
                Command::AttemptSubmit {
                    input: "sym_time_past".into(),
                },
            ),
            ClockTick(600),
            seed,
            &edition,
        )
        .unwrap();
    assert!(matches!(
        ev[0],
        Event::AttemptNoOp {
            reason: NoOpReason::AlreadyFilled,
            ..
        }
    ));
    state = apply_events(&state, &ev);
    assert_eq!(state.evidence_log.len(), ev_log_len);

    // Fill final OBJ slot -> completes attempt
    let (ev, view) = engine
        .reduce(
            &state,
            &env(
                7,
                6,
                Command::AttemptSubmit {
                    input: "sym_obj_bound".into(),
                },
            ),
            ClockTick(700),
            seed,
            &edition,
        )
        .unwrap();
    assert_eq!(ev.len(), 2);
    assert!(matches!(
        ev[1],
        Event::AttemptCompleted {
            first_attempt_clean: false,
            assisted: false,
            score_delta: 7,
            ..
        }
    ));
    state = apply_events(&state, &ev);
    assert_eq!(project_view(&state, engine.catalog()), view);
    assert_eq!(view.mode, SessionMode::CompletedAttempt);
    assert!(!view.active_prompt.as_ref().unwrap().more_needed);
    assert_eq!(view.score, 7);
}

#[test]
fn idempotent_request_id_and_stale_session_rev_and_replay_equivalence() {
    let catalog = symbolic_smoke_catalog();
    let edition = EditionRef::unratified();
    let seed = Seed(0);
    let s0 = SessionState::new(edition.clone());

    let c1 = env(10, 0, Command::SessionNext);
    let (e1_a, v1_a) = reduce(&catalog, &s0, &c1, ClockTick(1000), seed, &edition).unwrap();
    let (e1_b, v1_b) = reduce(&catalog, &s0, &c1, ClockTick(1000), seed, &edition).unwrap();
    assert_eq!(e1_a, e1_b);
    assert_eq!(v1_a, v1_b);

    let s1 = apply_events(&s0, &e1_a);
    assert_eq!(project_view(&s1, &catalog), v1_a);

    // Re-sending exact same request_id (even with old session_rev=0) is idempotent: 0 new events
    let (e_dup, v_dup) = reduce(&catalog, &s1, &c1, ClockTick(1050), seed, &edition).unwrap();
    assert!(e_dup.is_empty());
    assert_eq!(v_dup, v1_a);

    // Fresh request_id with stale session_rev=0 triggers SessionRevConflict
    let stale = env(11, 0, Command::SessionResume);
    let err = reduce(&catalog, &s1, &stale, ClockTick(1100), seed, &edition).unwrap_err();
    assert_eq!(
        err,
        ReduceError::SessionRevConflict {
            expected: SessionRev(1),
            actual: SessionRev(0),
        }
    );
}

#[test]
fn hint_and_unseen_alt_abstain_never_leak_or_penalize() {
    let engine = CoreEngine::new(symbolic_smoke_catalog());
    let edition = EditionRef::unratified();
    let seed = Seed(3); // N1 discontinuous prompt
    let mut state = SessionState::new(edition.clone());

    let (ev, view) = engine
        .reduce(
            &state,
            &env(1, 0, Command::SessionNext),
            ClockTick(10),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    let pid = state.active.as_ref().unwrap().prompt_id.clone();
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    let (ev, view) = engine
        .reduce(
            &state,
            &env(2, 1, Command::SessionHint),
            ClockTick(20),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);
    assert_eq!(view.active_prompt.as_ref().unwrap().hints_used, 1);
    assert_eq!(
        view.active_prompt.as_ref().unwrap().hint_cues[0],
        "HINT:STRUCTURE:SLOTS=3"
    );
    assert_no_unfilled_answer_leak(&view, &pid, &engine);

    let (ev, view) = engine
        .reduce(
            &state,
            &env(
                3,
                2,
                Command::FeedbackSubmit {
                    category: FeedbackCategory::UnseenValidAlt,
                    note: Some("alt_tok_candidate".into()),
                },
            ),
            ClockTick(30),
            seed,
            &edition,
        )
        .unwrap();
    match &ev[0] {
        Event::FeedbackRecorded { note, .. } => {
            assert_eq!(note.as_deref(), Some("alt_tok_candidate"));
        }
        other => panic!("expected FeedbackRecorded, got {other:?}"),
    }
    state = apply_events(&state, &ev);
    assert!(view.active_prompt.as_ref().unwrap().abstained);
    assert_eq!(view.score, 0);
    let summary = profile_summary(&state);
    assert_eq!(summary.unaided_error_count, 0);
    assert!(summary.abstain_count >= 1);
    // Discontinuous N1 LP probed across mid+tail should only be abstained once.
    let n1_abstains = state
        .evidence_log
        .iter()
        .filter(|e| {
            e.lp_id.as_str() == "sym.lp.n1.discont_clause_01"
                && e.kind == EvidenceKind::AbstainUnseenAlt
        })
        .count();
    assert_eq!(n1_abstains, 1);
}

#[test]
fn empty_catalog_emits_deduplicated_privacy_safe_ticket() {
    let engine = CoreEngine::with_empty_catalog();
    let edition = EditionRef::unratified();
    let seed = Seed(0);
    let mut state = SessionState::new(edition.clone());

    let (ev1, v1) = engine
        .reduce(
            &state,
            &env(1, 0, Command::SessionNext),
            ClockTick(500),
            seed,
            &edition,
        )
        .unwrap();
    assert_eq!(v1.mode, SessionMode::NoApprovedContent);
    assert_eq!(v1.pending_tickets, 1);
    if let Event::CorpusTicketRequested { ticket, .. } = &ev1[0] {
        ticket.validate().unwrap();
        assert_eq!(ticket.fixture_kind, FixtureKind::SymbolicFixture);
    } else {
        panic!("expected CorpusTicketRequested");
    }
    state = apply_events(&state, &ev1);

    // Second miss on empty catalog deduplicates to still 1 pending ticket.
    let (ev2, v2) = engine
        .reduce(
            &state,
            &env(2, 1, Command::SessionNext),
            ClockTick(900),
            seed,
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev2);
    assert_eq!(v2.pending_tickets, 1);
    assert_eq!(state.pending_tickets.len(), 1);
}

#[test]
fn lone_fragment_is_prompt_independent_and_non_punitive() {
    let engine = CoreEngine::new(symbolic_smoke_catalog());
    let edition = EditionRef::unratified();

    // Every prompt responds identically to any bare fragment token class (no particle oracle).
    for seed_val in 0..4 {
        let s0 = SessionState::new(edition.clone());
        let (ev, _) = engine
            .reduce(
                &s0,
                &env(1, 0, Command::SessionNext),
                ClockTick(10),
                Seed(seed_val),
                &edition,
            )
            .unwrap();
        let s1 = apply_events(&s0, &ev);
        let (ev_frag, v_frag) = engine
            .reduce(
                &s1,
                &env(
                    2,
                    1,
                    Command::AttemptSubmit {
                        input: "sym_frag_any_particle".into(),
                    },
                ),
                ClockTick(20),
                Seed(seed_val),
                &edition,
            )
            .unwrap();
        assert!(matches!(
            ev_frag[0],
            Event::AttemptRejected { reason: RejectReason::LoneFragment, ref evidence, .. }
            if evidence.is_empty()
        ));
        assert!(!v_frag.active_prompt.as_ref().unwrap().had_error);
        assert_eq!(
            v_frag.last_feedback.as_ref().unwrap().code,
            "REJECT_LONE_FRAGMENT"
        );
    }

    // Completing N5 copula cleanly after a lone fragment still earns full clean score (10).
    let mut state = SessionState::new(edition.clone());
    for (i, cmd) in [
        Command::SessionNext,
        Command::AttemptSubmit {
            input: "sym_frag_bare".into(),
        },
        Command::AttemptSubmit {
            input: "sym_topic_a".into(),
        },
        Command::AttemptSubmit {
            input: "sym_copula_polite".into(),
        },
    ]
    .into_iter()
    .enumerate()
    {
        let (ev, _) = engine
            .reduce(
                &state,
                &env(i as u64 + 1, i as u64, cmd),
                ClockTick(100 + i as i64),
                Seed(0),
                &edition,
            )
            .unwrap();
        state = apply_events(&state, &ev);
    }
    assert_eq!(state.score, 10);
    assert_eq!(state.first_attempt_clean_count, 1);
    assert_eq!(state.unaided_error_count, 0);
}

#[test]
fn unmatched_token_blocks_retry_laundering() {
    let engine = CoreEngine::new(symbolic_smoke_catalog());
    let edition = EditionRef::unratified();
    let mut state = SessionState::new(edition.clone());

    let (ev, _) = engine
        .reduce(
            &state,
            &env(1, 0, Command::SessionNext),
            ClockTick(10),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev);

    // wrong, wrong -> non-diagnostic rejection (retains private submitted_input,
    // emits NO UnaidedError so typos/unknown inputs never falsely penalize SRS).
    let (ev_w1, _) = engine
        .reduce(
            &state,
            &env(
                2,
                1,
                Command::AttemptSubmit {
                    input: "bogus_1".into(),
                },
            ),
            ClockTick(20),
            Seed(0),
            &edition,
        )
        .unwrap();
    match &ev_w1[0] {
        Event::AttemptRejected {
            reason: RejectReason::UnmatchedToken,
            submitted_input,
            evidence,
            ..
        } => {
            assert_eq!(submitted_input, "bogus_1");
            assert!(
                evidence.is_empty(),
                "unrecognized input must not fabricate UnaidedError: {evidence:?}"
            );
        }
        other => panic!("expected UnmatchedToken, got {other:?}"),
    }
    state = apply_events(&state, &ev_w1);

    let (ev_w2, _) = engine
        .reduce(
            &state,
            &env(
                3,
                2,
                Command::AttemptSubmit {
                    input: "bogus_2".into(),
                },
            ),
            ClockTick(30),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev_w2);
    assert_eq!(state.unaided_error_count, 0);

    // right, right -> MUST NOT emit UnaidedCorrect after unattributed rejections
    let (ev_r1, _) = engine
        .reduce(
            &state,
            &env(
                4,
                3,
                Command::AttemptSubmit {
                    input: "sym_topic_a".into(),
                },
            ),
            ClockTick(40),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev_r1);
    let (ev_r2, _) = engine
        .reduce(
            &state,
            &env(
                5,
                4,
                Command::AttemptSubmit {
                    input: "sym_copula_polite".into(),
                },
            ),
            ClockTick(50),
            Seed(0),
            &edition,
        )
        .unwrap();
    state = apply_events(&state, &ev_r2);

    assert!(
        !state
            .evidence_log
            .iter()
            .any(|e| e.kind == EvidenceKind::UnaidedCorrect),
        "wrong, wrong, right must never yield UnaidedCorrect: {:?}",
        state.evidence_log
    );
    assert!(
        state
            .evidence_log
            .iter()
            .all(|e| e.kind == EvidenceKind::AssistedOrHint),
        "corrected fills after unattributed rejection must downgrade to AssistedOrHint: {:?}",
        state.evidence_log
    );
    assert_eq!(state.first_attempt_clean_count, 0);
}

#[test]
fn core_and_contracts_have_zero_wall_clock_or_hashmap_reads() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dirs = [
        manifest_dir.join("src"),
        manifest_dir.join("../kg-contracts/src"),
    ];
    let forbidden = ["SystemTime", "Instant", "HashMap", "HashSet", "thread_rng"];
    for dir in dirs {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let src = fs::read_to_string(&path).unwrap();
            for (line_no, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                for pat in forbidden {
                    assert!(
                        !code.contains(pat),
                        "forbidden nondeterministic identifier {pat:?} in {}:{}",
                        path.display(),
                        line_no + 1
                    );
                }
            }
        }
    }
}
