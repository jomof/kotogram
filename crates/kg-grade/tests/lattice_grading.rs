//! Constrained realization lattice partial-credit grader tests.
//!
//! SYMBOLIC_FIXTURE: Every lattice and sentence trace in this file is marked
//! `is_symbolic_fixture = true` (technical engine test fixture earning 0 rubric
//! points; zero learner-facing prose).

use std::collections::BTreeMap;

use kg_grade::{
    EvidenceKind, FeedbackCode, GradeSession, LatticeValidationError, LpId, LpSpanBinding,
    OrderingConstraint, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SessionStatus, SlotId, SlotSpec, TurnOutcome,
};
use kg_input::{InputEngine, InputEvent};

fn type_and_enter(input: &mut InputEngine, romaji: &str) -> String {
    for ch in romaji.chars() {
        input.apply(InputEvent::Key { ch });
    }
    input
        .apply(InputEvent::Enter)
        .submitted
        .expect("Enter outside OS IME composition must submit")
}

/// Technical symbolic fixture corresponding to the Kotogram plan §7 trace:
/// `[TIME: きのう/昨日] [OBJ: みずを/水を] [PRED: のみました/飲みました | のんだ/飲んだ]`
fn build_drink_water_fixture(register_policy: RegisterPolicy) -> RealizationLattice {
    RealizationLattice {
        lattice_id: "symbolic_fixture:drink_water_past".to_string(),
        is_symbolic_fixture: true,
        register_policy,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("time"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: false,
                realizations: vec![Realization {
                    id: RealizationId::new("time_kinou"),
                    accepted_surfaces: vec!["きのう".to_string(), "昨日".to_string()],
                    canonical_display: "きのう".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex:kinou")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("obj"),
                display_order: 1,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("obj_mizu_wo"),
                    accepted_surfaces: vec!["みずを".to_string(), "水を".to_string()],
                    canonical_display: "みずを".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex:mizu"), LpId::new("lp:part:wo_object")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("pred"),
                display_order: 2,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("pred_nomimashita"),
                        accepted_surfaces: vec!["のみました".to_string(), "飲みました".to_string()],
                        canonical_display: "のみました".to_string(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![
                            LpId::new("lp:verb:nomu_godan_mu"),
                            LpId::new("lp:form:polite_past"),
                        ],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("pred_nonda"),
                        accepted_surfaces: vec!["のんだ".to_string(), "飲んだ".to_string()],
                        canonical_display: "のんだ".to_string(),
                        register: Some(Register::Plain),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![
                            LpId::new("lp:verb:nomu_godan_mu"),
                            LpId::new("lp:form:plain_past"),
                        ],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                ],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("time"),
                after: SlotId::new("pred"),
            },
            OrderingConstraint {
                before: SlotId::new("obj"),
                after: SlotId::new("pred"),
            },
        ],
        lp_bindings: vec![],
    }
}

#[test]
fn trace_out_of_order_fills_via_kg_input_and_no_duplicate_credit_on_repeat_enter() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut input = InputEngine::default();
    let mut session = GradeSession::new(lattice).expect("valid lattice");
    assert_eq!(session.render_partial_display(), "＿＿ ＿＿ ＿＿");

    // Turn 1: kinou + Enter -> きのう
    let t1_text = type_and_enter(&mut input, "kinou");
    assert_eq!(t1_text, "きのう");
    let r1 = session.submit(&t1_text);
    assert_eq!(r1.partial_display, "きのう ＿＿ ＿＿");
    assert_eq!(r1.learner_view.placed_fragments, vec!["きのう"]);
    assert!(r1.learner_view.more_needed);
    assert_eq!(r1.learner_view.completed_sentence, None);
    assert_eq!(
        r1.turn_evidence.get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(r1.score_delta, 10);

    // Turn 2 (out of order): nomimashita + Enter -> のみました
    let t2_text = type_and_enter(&mut input, "nomimashita");
    assert_eq!(t2_text, "のみました");
    let r2 = session.submit(&t2_text);
    assert_eq!(r2.partial_display, "きのう ＿＿ のみました");
    assert_eq!(
        r2.learner_view.placed_fragments,
        vec!["きのう", "のみました"]
    );
    assert!(r2.learner_view.more_needed);
    assert_eq!(
        r2.locked_branches.get("register").map(String::as_str),
        Some("polite")
    );
    assert_eq!(
        r2.turn_evidence.get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r2.turn_evidence.get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(r2.score_delta, 10);

    // Repeat Enter on already-filled kinou -> no-op, zero duplicate credit, empty turn_evidence
    let repeat_text = type_and_enter(&mut input, "kinou");
    let r_rep = session.submit(&repeat_text);
    assert_eq!(
        r_rep.outcome,
        TurnOutcome::AlreadyFilledNoOp {
            slot_id: SlotId::new("time")
        }
    );
    assert_eq!(r_rep.score_delta, 0);
    assert!(r_rep.turn_evidence.is_empty());

    // Repeat Enter on multi-slot already-filled sequence -> no-op, zero duplicate credit
    let r_rep_multi = session.submit("きのう のみました");
    assert!(matches!(
        r_rep_multi.outcome,
        TurnOutcome::AlreadyFilledNoOp { .. }
    ));
    assert_eq!(r_rep_multi.score_delta, 0);
    assert!(r_rep_multi.turn_evidence.is_empty());

    // Repeat empty Enter -> no-op, zero score, zero error
    let r_empty = session.submit("   ");
    assert_eq!(r_empty.outcome, TurnOutcome::EmptyInputNoOp);
    assert_eq!(r_empty.score_delta, 0);
    assert!(r_empty.turn_evidence.is_empty());

    // Turn 3: mizuwo + Enter -> みずを -> completes sentence
    let t3_text = type_and_enter(&mut input, "mizuwo");
    assert_eq!(t3_text, "みずを");
    let r3 = session.submit(&t3_text);
    assert_eq!(r3.status, SessionStatus::Completed);
    assert_eq!(r3.partial_display, "きのう みずを のみました。");
    assert_eq!(
        r3.cumulative_evidence.get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r3.cumulative_evidence.get(&LpId::new("lp:part:wo_object")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(r3.metrics.total_score, 30);
    assert!(r3.metrics.independent_first_attempt);
    assert!(!r3.metrics.assisted_completion);
    assert!(!r3.metrics.one_shot_sentence_fluency);

    // Post-completion repeat Enter cannot farm score or emit duplicate evidence
    let r_after = session.submit("きのう");
    assert_eq!(
        r_after.outcome,
        TurnOutcome::SessionAlreadyFinalized {
            status: SessionStatus::Completed
        }
    );
    assert_eq!(r_after.score_delta, 0);
    assert!(r_after.turn_evidence.is_empty());
    assert_eq!(r_after.metrics.total_score, 30);
}

#[test]
fn register_alternate_allowed_accepts_nonda_with_zero_polite_credit() {
    let lattice = build_drink_water_fixture(RegisterPolicy::PreferredAllowAlternate {
        preferred: Register::Polite,
        allowed_alternates: vec![Register::Plain],
        preferred_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut input = InputEngine::default();
    let mut session = GradeSession::new(lattice).expect("valid lattice");

    session.submit(&type_and_enter(&mut input, "kinou"));

    let t2 = type_and_enter(&mut input, "nonda");
    assert_eq!(t2, "のんだ");
    let r2 = session.submit(&t2);
    assert!(matches!(
        r2.outcome,
        TurnOutcome::Filled {
            is_alternate_meaning: true,
            ..
        }
    ));
    assert!(r2.feedback.iter().any(|f| matches!(
        f,
        FeedbackCode::AcceptedAlternateMeaning {
            chosen_register: Some(Register::Plain),
            ..
        }
    )));
    // Locks plain branch and gives ZERO credit for polite_past (Unobserved, NOT UnaidedCorrect or UnaidedError)
    assert_eq!(
        r2.locked_branches.get("register").map(String::as_str),
        Some("plain")
    );
    assert_eq!(
        r2.cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::Unobserved)
    );
    assert_eq!(
        r2.cumulative_evidence
            .get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    let r3 = session.submit(&type_and_enter(&mut input, "mizuwo"));
    assert_eq!(r3.status, SessionStatus::Completed);
    assert_eq!(r3.partial_display, "きのう みずを のんだ。");
    assert_eq!(
        r3.cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::Unobserved)
    );
}

#[test]
fn register_polite_required_rejects_nonda_and_retry_never_erases_unaided_error() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut input = InputEngine::default();
    let mut session = GradeSession::new(lattice).expect("valid lattice");

    session.submit(&type_and_enter(&mut input, "kinou"));

    // Turn 2: nonda rejected under polite-required policy -> UnaidedError on polite_past
    let r2 = session.submit(&type_and_enter(&mut input, "nonda"));
    assert_eq!(
        r2.outcome,
        TurnOutcome::RejectedRegisterMismatch {
            slot_id: SlotId::new("pred"),
            required: Register::Polite,
            actual: Register::Plain,
            failed_lps: vec![LpId::new("lp:form:polite_past")],
        }
    );
    assert_eq!(r2.score_delta, 0);
    assert_eq!(r2.partial_display, "きのう ＿＿ ＿＿");
    assert_eq!(
        r2.cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError)
    );

    // Turn 3 (retry): nomimashita fills slot, but MUST NEVER erase UnaidedError on polite_past
    let r3 = session.submit(&type_and_enter(&mut input, "nomimashita"));
    assert!(matches!(
        r3.outcome,
        TurnOutcome::Filled {
            repaired_after_error: true,
            ..
        }
    ));
    assert_eq!(r3.partial_display, "きのう ＿＿ のみました");
    assert_eq!(
        r3.cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError),
        "retry must NEVER erase unaided_error"
    );
    assert_eq!(
        r3.cumulative_evidence
            .get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // Complete sentence and verify evidence + fluency flags remain honest
    let r4 = session.submit(&type_and_enter(&mut input, "mizuwo"));
    assert_eq!(r4.status, SessionStatus::Completed);
    assert_eq!(r4.partial_display, "きのう みずを のみました。");
    assert_eq!(
        r4.cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert!(!r4.metrics.independent_first_attempt);
    assert!(r4.metrics.assisted_completion);
}

#[test]
fn cross_slot_register_branch_locking_prevents_mixed_register_sentence() {
    // Two-slot symbolic fixture where either Polite or Plain is allowed overall,
    // but both slots must agree on the locked register branch.
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:cross_slot_register_lock".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("clause1"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("c1_polite"),
                        accepted_surfaces: vec!["あめですが".to_string()],
                        canonical_display: "あめですが".to_string(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:copula:desu_ga")],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("c1_plain"),
                        accepted_surfaces: vec!["あめだが".to_string()],
                        canonical_display: "あめだが".to_string(),
                        register: Some(Register::Plain),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:copula:da_ga")],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                ],
            },
            SlotSpec {
                id: SlotId::new("clause2"),
                display_order: 1,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("c2_polite"),
                        accepted_surfaces: vec!["いきます".to_string()],
                        canonical_display: "いきます".to_string(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:verb:iku_polite")],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("c2_plain"),
                        accepted_surfaces: vec!["いく".to_string()],
                        canonical_display: "いく".to_string(),
                        register: Some(Register::Plain),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:verb:iku_plain")],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                ],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("clause1"),
            after: SlotId::new("clause2"),
        }],
        lp_bindings: vec![],
    };

    // Single-turn mixed polite + plain utterance is rejected
    let mut one_shot_mixed = GradeSession::new(lattice.clone()).unwrap();
    let r_mixed = one_shot_mixed.submit("あめですが いく");
    assert_eq!(
        r_mixed.outcome,
        TurnOutcome::RejectedBranchConflict {
            slot_id: SlotId::new("clause2"),
            branch_key: "register".to_string(),
            locked_value: "polite".to_string(),
            attempted_value: "plain".to_string(),
        }
    );

    // Multi-turn: Polite clause1 locks register=polite, rejecting plain clause2
    let mut session = GradeSession::new(lattice).unwrap();
    session.submit("あめですが");
    assert_eq!(
        session
            .locked_branches()
            .get("register")
            .map(String::as_str),
        Some("polite")
    );
    let r_bad = session.submit("いく");
    assert_eq!(
        r_bad.outcome,
        TurnOutcome::RejectedBranchConflict {
            slot_id: SlotId::new("clause2"),
            branch_key: "register".to_string(),
            locked_value: "polite".to_string(),
            attempted_value: "plain".to_string(),
        }
    );
    let r_ok = session.submit("いきます");
    assert_eq!(r_ok.status, SessionStatus::Completed);
    assert_eq!(r_ok.partial_display, "あめですが いきます。");
}

#[test]
fn lone_fragment_rejection_runtime_and_structural_validation() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut session = GradeSession::new(lattice).expect("valid lattice");

    // Prompt-independent bare particles & detached auxiliaries get the exact same
    // non-penalizing, non-crediting RejectedLoneFragment reply (zero per-prompt oracle leak).
    for fragment in ["を", "が", "は", "に", "ました", "ない"] {
        let r = session.submit(fragment);
        assert_eq!(
            r.outcome,
            TurnOutcome::RejectedLoneFragment {
                fragment: fragment.to_string(),
            },
            "expected prompt-independent lone fragment rejection for `{fragment}`"
        );
        assert_eq!(r.score_delta, 0);
        assert!(r.turn_evidence.is_empty());
        assert_eq!(r.partial_display, "＿＿ ＿＿ ＿＿");
    }

    // Lone fragment rejection must NOT penalize a subsequent clean first-attempt completion.
    session.submit("きのう");
    session.submit("のみました");
    let r_done = session.submit("みずを");
    assert_eq!(r_done.status, SessionStatus::Completed);
    assert!(r_done.metrics.independent_first_attempt);
    assert!(r_done
        .cumulative_evidence
        .values()
        .all(|&e| e == EvidenceKind::UnaidedCorrect));

    // Incomplete non-particle stub ("みず" without "を") must NOT grant credit or leak substring oracle;
    // it is rejected as Unrecognized (same as any wrong guess).
    let mut stub_session = GradeSession::new(build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    }))
    .unwrap();
    let r_stub = stub_session.submit("みず");
    assert!(matches!(r_stub.outcome, TurnOutcome::Unrecognized { .. }));
    assert_eq!(r_stub.score_delta, 0);
    assert!(stub_session.filled_slots().is_empty());

    // Structural validation rejects a bound slot whose accepted surface is a bare particle
    let bad_lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:invalid_bare_particle_slot".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![SlotSpec {
            id: SlotId::new("part_only"),
            display_order: 0,
            optional: false,
            placeholder: "＿＿".to_string(),
            requires_bound_host: true,
            realizations: vec![Realization {
                id: RealizationId::new("r_wo"),
                accepted_surfaces: vec!["を".to_string()],
                canonical_display: "を".to_string(),
                register: None,
                branch_constraints: BTreeMap::new(),
                is_alternate_only: false,
                probed_lps: vec![LpId::new("lp:part:wo_object")],
                exposed_lps: vec![],
                is_contrast_near_miss: false,
                contrast_failed_lps: vec![],
                contrast_code: None,
            }],
        }],
        ordering: vec![],
        lp_bindings: vec![],
    };
    assert!(matches!(
        GradeSession::new(bad_lattice),
        Err(LatticeValidationError::BareParticleAcceptedInBoundSlot { .. })
    ));

    // Structural validation rejects ordering cycles
    let mut cyclic = build_drink_water_fixture(RegisterPolicy::Any);
    cyclic.ordering.push(OrderingConstraint {
        before: SlotId::new("pred"),
        after: SlotId::new("time"),
    });
    assert_eq!(
        GradeSession::new(cyclic).unwrap_err(),
        LatticeValidationError::OrderingCycleDetected
    );
}

#[test]
fn one_shot_full_sentence_and_dag_linear_ordering_constraints() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });

    // Contiguous one-shot full sentence (no spaces) + NFD decomposed みす\u{3099}を
    let mut one_shot = GradeSession::new(lattice.clone()).unwrap();
    let r = one_shot.submit("きのうみす\u{3099}をのみました。");
    assert_eq!(r.status, SessionStatus::Completed);
    assert_eq!(r.partial_display, "きのう みずを のみました。");
    assert!(r.metrics.one_shot_sentence_fluency);
    assert!(r.metrics.independent_first_attempt);
    assert_eq!(r.metrics.total_score, 30);

    // Legal pre-verbal scrambling ([OBJ] [TIME] [PRED]) accepted
    let mut scrambled = GradeSession::new(lattice.clone()).unwrap();
    let r_scr = scrambled.submit("みずを きのう のみました");
    assert_eq!(r_scr.status, SessionStatus::Completed);
    assert!(r_scr.metrics.one_shot_sentence_fluency);

    // Illegal predicate-before-object order in a single turn rejected
    let mut bad_order = GradeSession::new(lattice).unwrap();
    let r_bad = bad_order.submit("のみました みずを");
    assert_eq!(
        r_bad.outcome,
        TurnOutcome::RejectedOrderingViolation {
            before: SlotId::new("obj"),
            after: SlotId::new("pred"),
        }
    );

    // Transitive ordering violation (A -> B -> C, fill B first, then submit C A in one turn)
    let chain = RealizationLattice {
        lattice_id: "symbolic_fixture:transitive_dag".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("a"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: false,
                realizations: vec![Realization {
                    id: RealizationId::new("ra"),
                    accepted_surfaces: vec!["あさ".to_string()],
                    canonical_display: "あさ".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:a")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("b"),
                display_order: 1,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: false,
                realizations: vec![Realization {
                    id: RealizationId::new("rb"),
                    accepted_surfaces: vec!["ぱんを".to_string()],
                    canonical_display: "ぱんを".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:b")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("c"),
                display_order: 2,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: false,
                realizations: vec![Realization {
                    id: RealizationId::new("rc"),
                    accepted_surfaces: vec!["たべた".to_string()],
                    canonical_display: "たべた".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:c")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("a"),
                after: SlotId::new("b"),
            },
            OrderingConstraint {
                before: SlotId::new("b"),
                after: SlotId::new("c"),
            },
        ],
        lp_bindings: vec![],
    };
    let mut s_chain = GradeSession::new(chain).unwrap();
    s_chain.submit("ぱんを");
    let r_trans = s_chain.submit("たべた あさ");
    assert_eq!(
        r_trans.outcome,
        TurnOutcome::RejectedOrderingViolation {
            before: SlotId::new("a"),
            after: SlotId::new("c"),
        }
    );
}

#[test]
fn neutral_abstain_unseen_alt_preserves_earned_credit_and_never_launders_prior_errors() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });

    // Scenario A: Clean progress on time & pred, then unseen alt おみずを on last open slot obj,
    // followed by immediate Challenge -> zero failure penalty on obj LPs, preserved UnaidedCorrect on time & pred!
    let mut s_clean = GradeSession::new(lattice.clone()).unwrap();
    s_clean.submit("きのう");
    s_clean.submit("のみました");
    let r_unrec = s_clean.submit("おみずを");
    assert!(matches!(r_unrec.outcome, TurnOutcome::Unrecognized { .. }));
    let ticket = s_clean
        .challenge_unseen_alt(None)
        .expect("challenge emits adjudication ticket");
    assert_eq!(s_clean.status(), SessionStatus::Abstained);
    assert_eq!(ticket.candidate_surface, "おみずを");
    assert_eq!(ticket.open_slots, vec![SlotId::new("obj")]);
    assert_eq!(
        s_clean.evidence().get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        s_clean.evidence().get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        s_clean.evidence().get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::AbstainUnseenAlt)
    );
    assert_eq!(
        s_clean.evidence().get(&LpId::new("lp:part:wo_object")),
        Some(&EvidenceKind::AbstainUnseenAlt)
    );
    assert!(
        !s_clean
            .evidence()
            .values()
            .any(|&e| e == EvidenceKind::UnaidedError),
        "neutral abstain on clean attempt must contain zero UnaidedError"
    );

    // Scenario B: Earlier confirmed register mismatch UnaidedError is NEVER laundered by a later Challenge
    let mut s_prior_err = GradeSession::new(lattice.clone()).unwrap();
    s_prior_err.submit("のんだ"); // confirmed UnaidedError on lp:form:polite_past
    s_prior_err.submit("さくじつ"); // unrecognized unseen alt for time
    s_prior_err.challenge_unseen_alt(None);
    assert_eq!(s_prior_err.status(), SessionStatus::Abstained);
    assert_eq!(
        s_prior_err
            .evidence()
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError),
        "earlier confirmed UnaidedError must NOT be erased by a later Challenge"
    );
    assert_eq!(
        s_prior_err.evidence().get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::AbstainUnseenAlt)
    );

    // Scenario C: Challenging an earlier unrecognized input (after a second unrecognized input)
    // stays neutral with zero UnaidedError because unrecognized turns never emit UnaidedError.
    let mut s_multi_unrec = GradeSession::new(lattice).unwrap();
    s_multi_unrec.submit("きのう");
    s_multi_unrec.submit("おみずを");
    s_multi_unrec.submit("いただきました");
    let ticket_c = s_multi_unrec
        .challenge_unseen_alt(Some("おみずを"))
        .expect("challenge emits ticket");
    assert_eq!(ticket_c.candidate_surface, "おみずを");
    assert_eq!(
        s_multi_unrec.evidence().get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert!(!s_multi_unrec
        .evidence()
        .values()
        .any(|&e| e == EvidenceKind::UnaidedError));
    assert_eq!(
        s_multi_unrec.evidence().get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::AbstainUnseenAlt)
    );
}

#[test]
fn discontinuous_span_binding_n1_and_hints_and_give_up() {
    // Symbolic N1 discontinuous construction: `[CLAUSE] と言っても 過言ではない`
    let n1_lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:n1_discontinuous_kagon".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("span_a"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r_to_ittemo"),
                    accepted_surfaces: vec!["といっても".to_string(), "と言っても".to_string()],
                    canonical_display: "と言っても".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("span_b"),
                display_order: 1,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r_kagon"),
                    accepted_surfaces: vec![
                        "かごんではない".to_string(),
                        "過言ではない".to_string(),
                    ],
                    canonical_display: "過言ではない".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("span_a"),
            after: SlotId::new("span_b"),
        }],
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai"),
            required_slots: vec![SlotId::new("span_a"), SlotId::new("span_b")],
            required_branch: BTreeMap::new(),
        }],
    };

    // Filling only span_a must NOT prematurely award UnaidedCorrect to the discontinuous LP
    let mut s1 = GradeSession::new(n1_lattice.clone()).unwrap();
    let r1 = s1.submit("といっても");
    assert!(!r1
        .cumulative_evidence
        .contains_key(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")));
    // Lone fragment on span_b is rejected
    let r_frag = s1.submit("ない");
    assert!(matches!(
        r_frag.outcome,
        TurnOutcome::RejectedLoneFragment { .. }
    ));
    // Filling span_b resolves the discontinuous LP to UnaidedCorrect
    let r2 = s1.submit("過言ではない");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(
        r2.cumulative_evidence
            .get(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // Hint on span_a causes discontinuous LP to resolve as AssistedOrHint
    let mut s_hint = GradeSession::new(n1_lattice.clone()).unwrap();
    s_hint.apply_hint(&SlotId::new("span_a"));
    s_hint.submit("といっても");
    let r_h2 = s_hint.submit("かごんではない");
    assert_eq!(
        r_h2.cumulative_evidence
            .get(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    // Give up after filling only span_a records Unobserved on the incomplete discontinuous LP
    let mut s_give = GradeSession::new(n1_lattice.clone()).unwrap();
    s_give.submit("といっても");
    let ev = s_give.give_up();
    assert_eq!(s_give.status(), SessionStatus::GivenUp);
    assert_eq!(
        ev.get(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")),
        Some(&EvidenceKind::Unobserved)
    );

    // Give up with explicit answer reveal records ExposedOnly on the incomplete discontinuous LP
    let mut s_reveal = GradeSession::new(n1_lattice).unwrap();
    s_reveal.submit("といっても");
    let ev_reveal = s_reveal.give_up_with_reveal(true);
    assert_eq!(s_reveal.status(), SessionStatus::GivenUp);
    assert_eq!(
        ev_reveal.get(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")),
        Some(&EvidenceKind::ExposedOnly)
    );
}

#[test]
fn contrast_near_miss_attributes_error_and_retry_keeps_error() {
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:wa_ga_contrast".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![SlotSpec {
            id: SlotId::new("subj"),
            display_order: 0,
            optional: false,
            placeholder: "＿＿".to_string(),
            requires_bound_host: true,
            realizations: vec![
                Realization {
                    id: RealizationId::new("subj_ga"),
                    accepted_surfaces: vec!["あめが".to_string()],
                    canonical_display: "あめが".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:part:ga_subject")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                },
                Realization {
                    id: RealizationId::new("subj_wa_distractor"),
                    accepted_surfaces: vec!["あめは".to_string()],
                    canonical_display: "あめは".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![],
                    exposed_lps: vec![],
                    is_contrast_near_miss: true,
                    contrast_failed_lps: vec![LpId::new("lp:part:ga_subject")],
                    contrast_code: Some("contrast_wa_instead_of_ga".to_string()),
                },
            ],
        }],
        ordering: vec![],
        lp_bindings: vec![],
    };

    let mut session = GradeSession::new(lattice).unwrap();
    let r1 = session.submit("あめは");
    assert_eq!(
        r1.outcome,
        TurnOutcome::RejectedContrastNearMiss {
            slot_id: SlotId::new("subj"),
            failed_lps: vec![LpId::new("lp:part:ga_subject")],
        }
    );
    assert_eq!(
        r1.cumulative_evidence.get(&LpId::new("lp:part:ga_subject")),
        Some(&EvidenceKind::UnaidedError)
    );

    // Retry with correct あめが completes slot, keeping UnaidedError intact
    let r2 = session.submit("あめが");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(
        r2.cumulative_evidence.get(&LpId::new("lp:part:ga_subject")),
        Some(&EvidenceKind::UnaidedError)
    );
}

#[test]
fn hint_after_unaided_error_never_downgrades_unaided_error() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut session = GradeSession::new(lattice).unwrap();
    session.submit("きのう");
    // Fail register requirement -> UnaidedError on polite_past
    session.submit("のんだ");
    // Request hint on pred, then submit correct nomimashita
    session.apply_hint(&SlotId::new("pred"));
    let r = session.submit("のみました");
    // polite_past MUST stay UnaidedError (never downgraded to AssistedOrHint),
    // while verb:nomu_godan_mu (not previously errored) records AssistedOrHint.
    assert_eq!(
        r.cumulative_evidence.get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(
        r.cumulative_evidence
            .get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::AssistedOrHint)
    );
}

#[test]
fn multi_slot_wrong_wrong_right_cannot_launder_into_unaided_correct() {
    // When >1 slot is open, unrecognized/typo inputs emit zero UnaidedError, and
    // subsequent feedback-dependent fills downgrade to AssistedOrHint (never
    // laundering into UnaidedCorrect or fabricating UnaidedError).
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut session = GradeSession::new(lattice).unwrap();

    let r1 = session.submit("たべました");
    assert!(matches!(r1.outcome, TurnOutcome::Unrecognized { .. }));
    assert!(r1.turn_evidence.is_empty());
    assert!(r1.cumulative_evidence.is_empty());

    let r2 = session.submit("のむました");
    assert!(matches!(r2.outcome, TurnOutcome::Unrecognized { .. }));
    assert!(r2.turn_evidence.is_empty());
    assert!(r2.cumulative_evidence.is_empty());

    // Repaired fill of [PRED] records AssistedOrHint (never UnaidedCorrect or UnaidedError)
    let r3 = session.submit("のみました");
    assert!(matches!(
        r3.outcome,
        TurnOutcome::Filled {
            repaired_after_error: true,
            ..
        }
    ));
    assert!(!session.filled_slots()[&SlotId::new("pred")].had_prior_error);
    assert_eq!(
        r3.cumulative_evidence
            .get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        r3.cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    // Remaining open slots that were open during the unattributed rejection also stay
    // AssistedOrHint so slot-burning cannot launder a targeted retry.
    session.submit("きのう");
    let r_done = session.submit("みずを");
    assert_eq!(r_done.status, SessionStatus::Completed);
    assert!(r_done
        .cumulative_evidence
        .values()
        .all(|&e| e == EvidenceKind::AssistedOrHint));
    assert!(!r_done.metrics.independent_first_attempt);
    assert!(r_done.metrics.assisted_completion);
    assert!(!r_done.metrics.one_shot_sentence_fluency);
}

#[test]
fn one_slot_unrecognized_typo_emits_no_error_and_repairs_as_assisted() {
    // 1. Standalone single-slot lattice
    let single = RealizationLattice {
        lattice_id: "symbolic_fixture:single_slot_typo".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![SlotSpec {
            id: SlotId::new("only"),
            display_order: 0,
            optional: false,
            placeholder: "＿＿".to_string(),
            requires_bound_host: true,
            realizations: vec![Realization {
                id: RealizationId::new("r_only"),
                accepted_surfaces: vec!["みずを".to_string()],
                canonical_display: "みずを".to_string(),
                register: None,
                branch_constraints: BTreeMap::new(),
                is_alternate_only: false,
                probed_lps: vec![LpId::new("lp:lex:mizu"), LpId::new("lp:part:wo_object")],
                exposed_lps: vec![],
                is_contrast_near_miss: false,
                contrast_failed_lps: vec![],
                contrast_code: None,
            }],
        }],
        ordering: vec![],
        lp_bindings: vec![],
    };
    let mut s_single = GradeSession::new(single).unwrap();
    let r_typo = s_single.submit("みすを");
    assert!(matches!(r_typo.outcome, TurnOutcome::Unrecognized { .. }));
    assert!(r_typo.turn_evidence.is_empty());
    assert!(r_typo.cumulative_evidence.is_empty());

    let r_fix = s_single.submit("みずを");
    assert_eq!(r_fix.status, SessionStatus::Completed);
    assert_eq!(
        r_fix.cumulative_evidence.get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        r_fix
            .cumulative_evidence
            .get(&LpId::new("lp:part:wo_object")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert!(!r_fix.metrics.independent_first_attempt);
    assert!(r_fix.metrics.assisted_completion);

    // 2. Three-slot lattice narrowed to one remaining open slot: prior settled slots stay UnaidedCorrect
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut s_three = GradeSession::new(lattice).unwrap();
    s_three.submit("きのう");
    s_three.submit("のみました");

    let r_unrec = s_three.submit("おみずを");
    assert!(matches!(r_unrec.outcome, TurnOutcome::Unrecognized { .. }));
    assert!(r_unrec.turn_evidence.is_empty());
    assert!(!r_unrec
        .cumulative_evidence
        .values()
        .any(|&e| e == EvidenceKind::UnaidedError));

    // Repeat Enter on already-filled slot & lone particle remain non-crediting no-ops
    let r_rep = s_three.submit("きのう");
    assert_eq!(
        r_rep.outcome,
        TurnOutcome::AlreadyFilledNoOp {
            slot_id: SlotId::new("time")
        }
    );
    assert_eq!(r_rep.score_delta, 0);
    assert!(r_rep.turn_evidence.is_empty());

    let r_frag = s_three.submit("を");
    assert!(matches!(
        r_frag.outcome,
        TurnOutcome::RejectedLoneFragment { .. }
    ));
    assert!(r_frag.turn_evidence.is_empty());

    // Repairing the final slot yields AssistedOrHint while preserving prior UnaidedCorrect
    let r_done = s_three.submit("みずを");
    assert_eq!(r_done.status, SessionStatus::Completed);
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done
            .cumulative_evidence
            .get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done
            .cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        r_done
            .cumulative_evidence
            .get(&LpId::new("lp:part:wo_object")),
        Some(&EvidenceKind::AssistedOrHint)
    );
}

#[test]
fn multi_slot_preserves_prior_settled_and_blocks_slot_burning_laundering() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let mut session = GradeSession::new(lattice).unwrap();
    session.submit("きのう");

    // Unrecognized attempt on `pred` while `obj` and `pred` are both open
    let r_bad = session.submit("のむました");
    assert!(r_bad.turn_evidence.is_empty());

    // Filling `obj` first cannot clear the unattributed taint before repairing `pred`
    let r_obj = session.submit("みずを");
    assert_eq!(
        r_obj.cumulative_evidence.get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    let r_pred = session.submit("のみました");
    assert_eq!(
        r_pred
            .cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    // Already-settled `time` stays UnaidedCorrect
    assert_eq!(
        r_pred.cumulative_evidence.get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert!(!r_pred
        .cumulative_evidence
        .values()
        .any(|&e| e == EvidenceKind::UnaidedError));
}

#[test]
fn give_up_marks_untouched_unobserved_preserves_prior_and_supports_reveal() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });

    // Cold give-up: every target LP is Unobserved, zero UnaidedError
    let mut s_cold = GradeSession::new(lattice.clone()).unwrap();
    let ev_cold = s_cold.give_up();
    assert_eq!(s_cold.status(), SessionStatus::GivenUp);
    assert_eq!(ev_cold.len(), 5);
    assert!(ev_cold.values().all(|&e| e == EvidenceKind::Unobserved));

    // Partial progress: confirmed UnaidedError + settled UnaidedCorrect + unrecognized typo -> give_up
    let mut s_mix = GradeSession::new(lattice.clone()).unwrap();
    s_mix.submit("きのう");
    s_mix.submit("のんだ"); // genuine RegisterMismatch -> UnaidedError on polite_past
    s_mix.submit("みすを"); // unrecognized -> no UnaidedError
    let ev_mix = s_mix.give_up();
    assert_eq!(
        ev_mix.get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        ev_mix.get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(
        ev_mix.get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::Unobserved)
    );
    assert_eq!(
        ev_mix.get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::Unobserved)
    );
    assert_eq!(
        ev_mix.get(&LpId::new("lp:part:wo_object")),
        Some(&EvidenceKind::Unobserved)
    );

    // Subsequent give_up_with_reveal on finalized session is a no-op
    assert_eq!(s_mix.give_up_with_reveal(true), ev_mix);

    // Explicit answer reveal: untouched LPs become ExposedOnly; prior outcomes preserved
    let mut s_rev = GradeSession::new(lattice).unwrap();
    s_rev.submit("きのう"); // UnaidedCorrect
    s_rev.apply_hint(&SlotId::new("obj"));
    s_rev.submit("みずを"); // AssistedOrHint
    s_rev.submit("のんだ"); // UnaidedError on polite_past
    let ev_rev = s_rev.give_up_with_reveal(true);
    assert_eq!(
        ev_rev.get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        ev_rev.get(&LpId::new("lp:lex:mizu")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        ev_rev.get(&LpId::new("lp:part:wo_object")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        ev_rev.get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(
        ev_rev.get(&LpId::new("lp:verb:nomu_godan_mu")),
        Some(&EvidenceKind::ExposedOnly)
    );
}

#[test]
fn discontinuous_binding_tainting_and_settled_binding_isolation() {
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:binding_taint_isolation".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("span_a"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("ra_ok"),
                        accepted_surfaces: vec!["あめが".to_string()],
                        canonical_display: "あめが".to_string(),
                        register: None,
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:a")],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("ra_miss"),
                        accepted_surfaces: vec!["あめは".to_string()],
                        canonical_display: "あめは".to_string(),
                        register: None,
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![],
                        exposed_lps: vec![],
                        is_contrast_near_miss: true,
                        contrast_failed_lps: vec![LpId::new("lp:ab")],
                        contrast_code: Some("wa_vs_ga".to_string()),
                    },
                ],
            },
            SlotSpec {
                id: SlotId::new("span_b"),
                display_order: 1,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("rb_ok"),
                    accepted_surfaces: vec!["ふっても".to_string()],
                    canonical_display: "ふっても".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:b")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("tail"),
                display_order: 2,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("rc_ok"),
                    accepted_surfaces: vec!["いく".to_string()],
                    canonical_display: "いく".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:c")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
        ],
        ordering: vec![],
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("lp:ab"),
            required_slots: vec![SlotId::new("span_a"), SlotId::new("span_b")],
            required_branch: BTreeMap::new(),
        }],
    };

    // A. Unrecognized between span_a and span_b taints lp:ab as AssistedOrHint (not UnaidedError),
    //    while span_a's independent lp:a stays UnaidedCorrect.
    let mut s_mid = GradeSession::new(lattice.clone()).unwrap();
    s_mid.submit("あめが");
    let r_typo = s_mid.submit("ふるても");
    assert!(r_typo.turn_evidence.is_empty());
    let r_b = s_mid.submit("ふっても");
    assert_eq!(
        r_b.cumulative_evidence.get(&LpId::new("lp:a")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_b.cumulative_evidence.get(&LpId::new("lp:b")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        r_b.cumulative_evidence.get(&LpId::new("lp:ab")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    // B. Already-settled binding (span_a + span_b) stays UnaidedCorrect after a later typo on tail
    let mut s_after = GradeSession::new(lattice.clone()).unwrap();
    s_after.submit("あめが");
    s_after.submit("ふっても");
    s_after.submit("いぐ");
    let r_done = s_after.submit("いく");
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:a")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:b")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:ab")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:c")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    // C. Genuine contrast near-miss on span_a keeps lp:ab as UnaidedError even after a later typo
    let mut s_err = GradeSession::new(lattice.clone()).unwrap();
    s_err.submit("あめは");
    s_err.submit("ふるても");
    s_err.submit("あめが");
    let r_err_b = s_err.submit("ふっても");
    assert_eq!(
        r_err_b.cumulative_evidence.get(&LpId::new("lp:ab")),
        Some(&EvidenceKind::UnaidedError)
    );

    // D. Hint on an already-filled slot is a no-op and does not downgrade lp:ab
    let mut s_hint = GradeSession::new(lattice).unwrap();
    s_hint.submit("あめが");
    assert_eq!(
        s_hint.apply_hint(&SlotId::new("span_a")),
        Some(FeedbackCode::AlreadyFilledNoOp {
            slot_id: SlotId::new("span_a")
        })
    );
    let r_hb = s_hint.submit("ふっても");
    assert_eq!(
        r_hb.cumulative_evidence.get(&LpId::new("lp:ab")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
}

#[test]
fn contrast_near_miss_spares_unrelated_lexeme_and_free_register_never_falsely_fails() {
    let contrast_lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:contrast_lexeme_isolation".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![SlotSpec {
            id: SlotId::new("subj"),
            display_order: 0,
            optional: false,
            placeholder: "＿＿".to_string(),
            requires_bound_host: true,
            realizations: vec![
                Realization {
                    id: RealizationId::new("subj_ga"),
                    accepted_surfaces: vec!["あめが".to_string()],
                    canonical_display: "あめが".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex:ame"), LpId::new("lp:part:ga_subject")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                },
                Realization {
                    id: RealizationId::new("subj_wa"),
                    accepted_surfaces: vec!["あめは".to_string()],
                    canonical_display: "あめは".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![],
                    exposed_lps: vec![],
                    is_contrast_near_miss: true,
                    contrast_failed_lps: vec![LpId::new("lp:part:ga_subject")],
                    contrast_code: Some("contrast_wa_instead_of_ga".to_string()),
                },
            ],
        }],
        ordering: vec![],
        lp_bindings: vec![],
    };

    let mut s_con = GradeSession::new(contrast_lattice.clone()).unwrap();
    let r_miss = s_con.submit("あめは");
    assert_eq!(
        r_miss
            .cumulative_evidence
            .get(&LpId::new("lp:part:ga_subject")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert!(!r_miss
        .cumulative_evidence
        .contains_key(&LpId::new("lp:lex:ame")));
    let r_fix = s_con.submit("あめが");
    assert_eq!(
        r_fix
            .cumulative_evidence
            .get(&LpId::new("lp:part:ga_subject")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(
        r_fix.cumulative_evidence.get(&LpId::new("lp:lex:ame")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // Challenge after a contrast near-miss preserves UnaidedError and is idempotent
    let mut s_chal = GradeSession::new(contrast_lattice).unwrap();
    s_chal.submit("あめは");
    let t1 = s_chal.challenge_unseen_alt(Some("あめは")).unwrap();
    let t2 = s_chal.challenge_unseen_alt(Some("あめも")).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(
        s_chal.evidence().get(&LpId::new("lp:part:ga_subject")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(
        s_chal.evidence().get(&LpId::new("lp:lex:ame")),
        Some(&EvidenceKind::AbstainUnseenAlt)
    );

    // Free register accepts plain alternate cleanly after typo without UnaidedError or polite credit
    let mut s_free = GradeSession::new(build_drink_water_fixture(RegisterPolicy::Any)).unwrap();
    s_free.submit("きのう");
    let r_typo = s_free.submit("のむだ");
    assert!(r_typo.turn_evidence.is_empty());
    s_free.submit("のんだ");
    let r_done = s_free.submit("みずを");
    assert_eq!(r_done.status, SessionStatus::Completed);
    assert_eq!(
        r_done.cumulative_evidence.get(&LpId::new("lp:lex:kinou")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        r_done
            .cumulative_evidence
            .get(&LpId::new("lp:form:plain_past")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        r_done
            .cumulative_evidence
            .get(&LpId::new("lp:form:polite_past")),
        Some(&EvidenceKind::Unobserved)
    );
    assert!(!r_done
        .cumulative_evidence
        .values()
        .any(|&e| e == EvidenceKind::UnaidedError));
}

#[cfg(feature = "serde")]
#[test]
fn lattice_and_turn_result_json_roundtrip() {
    let lattice = build_drink_water_fixture(RegisterPolicy::Required {
        required: Register::Polite,
        required_target_lps: vec![LpId::new("lp:form:polite_past")],
    });
    let json = serde_json::to_string_pretty(&lattice).expect("serialize lattice");
    let decoded: RealizationLattice = serde_json::from_str(&json).expect("deserialize lattice");
    assert_eq!(decoded, lattice);

    let mut session = GradeSession::new(decoded).unwrap();
    let result = session.submit("きのう");
    let res_json = serde_json::to_string(&result).expect("serialize TurnResult");
    let res_decoded: kg_grade::TurnResult =
        serde_json::from_str(&res_json).expect("deserialize TurnResult");
    assert_eq!(res_decoded, result);
}
