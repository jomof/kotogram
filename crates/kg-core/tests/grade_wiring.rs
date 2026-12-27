//! Integration tests verifying `kg-core` delegates grading to `kg-grade` (`R6-LAT-20`).
//!
//! SYMBOLIC_FIXTURE: Every prompt and lattice in this file is marked
//! `is_symbolic_fixture = true` / `FixtureKind::SymbolicFixture` (0 rubric points;
//! zero human-facing Japanese prose or English curriculum explanations).

use std::collections::BTreeMap;

use kg_contracts::{
    ClockTick, Command, CommandEnvelope, EditionRef, Event, EvidenceKind, FeedbackCategory,
    FixtureKind, JlptBand, LpId, PromptId, Reducer, RejectReason, RequestId, Seed, SessionMode,
    SessionRev, View,
};
use kg_core::{
    apply_events, profile_summary, CoreEngine, PromptCatalog, PromptSpec, ReduceError, SessionState,
};
use kg_grade::{
    GradeSession, LpId as GradeLpId, LpSpanBinding, OrderingConstraint, Realization, RealizationId,
    RealizationLattice, Register, RegisterPolicy, SessionStatus, SlotId, SlotSpec,
};

fn req(n: u64) -> RequestId {
    RequestId::new(format!("10000000-0000-4000-8000-{n:012x}")).unwrap()
}

fn env(n: u64, rev: u64, command: Command) -> CommandEnvelope {
    CommandEnvelope {
        request_id: req(n),
        session_rev: SessionRev(rev),
        command,
    }
}

fn pid(s: &str) -> PromptId {
    PromptId::new(s).unwrap()
}

fn lp(s: &str) -> LpId {
    LpId::new(s).unwrap()
}

fn glp(s: &str) -> GradeLpId {
    GradeLpId::new(s)
}

fn realization(
    id: &str,
    surfaces: &[&str],
    display: &str,
    register: Option<Register>,
    probed: &[&str],
) -> Realization {
    Realization {
        id: RealizationId::new(id),
        accepted_surfaces: surfaces.iter().map(|s| (*s).to_string()).collect(),
        canonical_display: display.to_string(),
        register,
        branch_constraints: BTreeMap::new(),
        is_alternate_only: false,
        probed_lps: probed.iter().map(|s| glp(s)).collect(),
        exposed_lps: Vec::new(),
        is_contrast_near_miss: false,
        contrast_failed_lps: Vec::new(),
        contrast_code: None,
    }
}

fn engine_for_lattice(prompt_id: &str, anchor: &str, lattice: RealizationLattice) -> CoreEngine {
    let prompt_id = pid(prompt_id);
    let spec = PromptSpec::from_lattice(
        prompt_id.clone(),
        JlptBand::N5,
        lp(anchor),
        format!("[SYM:{}]", lattice.lattice_id),
        &lattice,
    )
    .expect("valid lattice metadata");
    assert_eq!(spec.fixture_kind, FixtureKind::SymbolicFixture);
    assert!(!spec.rubric_points_eligible);
    let mut lattices = BTreeMap::new();
    lattices.insert(prompt_id, lattice);
    CoreEngine::with_lattices(
        PromptCatalog {
            prompts: vec![spec],
        },
        lattices,
    )
    .expect("valid engine with lattice")
}

fn three_slot_contrast_lattice() -> RealizationLattice {
    let mut b_miss = realization("r_b_miss", &["tok_b_miss"], "TOK_B_MISS", None, &[]);
    b_miss.is_contrast_near_miss = true;
    b_miss.contrast_failed_lps = vec![glp("sym.lp.b_contrast")];
    b_miss.contrast_code = Some("CONTRAST_B".to_string());

    RealizationLattice {
        lattice_id: "sym.lat.three_slot".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![glp("sym.lp.c_polite")],
        },
        terminal_punctuation: String::new(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s_a"),
                display_order: 0,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![realization(
                    "r_a",
                    &["tok_a", "tok_a_alt"],
                    "TOK_A",
                    None,
                    &["sym.lp.a"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s_b"),
                display_order: 1,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![
                    realization(
                        "r_b",
                        &["tok_b"],
                        "TOK_B",
                        None,
                        &["sym.lp.b_stem", "sym.lp.b_contrast"],
                    ),
                    b_miss,
                ],
            },
            SlotSpec {
                id: SlotId::new("s_c"),
                display_order: 2,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![
                    realization(
                        "r_c_pol",
                        &["tok_c_pol"],
                        "TOK_C_POL",
                        Some(Register::Polite),
                        &["sym.lp.c_stem", "sym.lp.c_polite"],
                    ),
                    realization(
                        "r_c_cas",
                        &["tok_c_cas"],
                        "TOK_C_CAS",
                        Some(Register::Casual),
                        &["sym.lp.c_stem", "sym.lp.c_casual"],
                    ),
                ],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("s_a"),
                after: SlotId::new("s_b"),
            },
            OrderingConstraint {
                before: SlotId::new("s_b"),
                after: SlotId::new("s_c"),
            },
        ],
        lp_bindings: Vec::new(),
    }
}

fn dispatch(
    engine: &CoreEngine,
    state: &mut SessionState,
    events_out: &mut Vec<Event>,
    seq: u64,
    command: Command,
) -> (Vec<Event>, View) {
    let edition = EditionRef::unratified();
    let (ev, view) = engine
        .reduce(
            state,
            &env(seq, state.session_rev.value(), command),
            ClockTick((seq as i64) * 100),
            Seed(0),
            &edition,
        )
        .expect("reduce succeeds");
    *state = apply_events(state, &ev);
    events_out.extend(ev.iter().cloned());
    (ev, view)
}

fn assert_view_has_no_lattice_leak(view: &View, lattice: &RealizationLattice, prompt_id: &str) {
    let Some(pv) = &view.active_prompt else {
        return;
    };
    let json = serde_json::to_string(view).unwrap();
    assert!(!json.contains(prompt_id), "prompt_id leaked: {json}");
    let placed: std::collections::BTreeSet<&str> = pv
        .placed_fragments
        .iter()
        .map(|f| f.slot_id.as_str())
        .collect();
    for slot in &lattice.slots {
        if placed.contains(slot.id.as_str()) {
            continue;
        }
        if pv.hints_used == 0 {
            assert!(
                !json.contains(&format!("\"{}\"", slot.id.as_str())),
                "unfilled slot_id leaked: {json}"
            );
        }
        for real in &slot.realizations {
            for surf in &real.accepted_surfaces {
                assert!(!json.contains(surf), "surface {surf:?} leaked: {json}");
            }
            assert!(
                !json.contains(&real.canonical_display),
                "display {:?} leaked: {json}",
                real.canonical_display
            );
        }
    }
}

#[test]
fn full_sentence_retype_after_partial_fill_matches_kg_grade() {
    let lattice = three_slot_contrast_lattice();
    let engine = engine_for_lattice("sym.prompt.retype_01", "sym.lp.a", lattice.clone());
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    let mut direct = GradeSession::new(lattice.clone()).unwrap();

    let (_, view) = dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);
    assert_view_has_no_lattice_leak(&view, &lattice, "sym.prompt.retype_01");

    let (ev1, view1) = dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "tok_a_alt".into(),
        },
    );
    direct.submit("tok_a_alt");
    assert_eq!(ev1.len(), 1);
    assert!(matches!(ev1[0], Event::SlotFilled { ref slot_id, .. } if slot_id == "s_a"));
    assert_view_has_no_lattice_leak(&view1, &lattice, "sym.prompt.retype_01");

    let (ev2, view2) = dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_a tok_b tok_c_pol".into(),
        },
    );
    let direct_res = direct.submit("tok_a tok_b tok_c_pol");
    assert_eq!(direct_res.status, SessionStatus::Completed);

    assert_eq!(ev2.len(), 3);
    assert!(matches!(ev2[0], Event::SlotFilled { ref slot_id, .. } if slot_id == "s_b"));
    assert!(matches!(ev2[1], Event::SlotFilled { ref slot_id, .. } if slot_id == "s_c"));
    assert!(matches!(
        ev2[2],
        Event::AttemptCompleted {
            first_attempt_clean: true,
            assisted: false,
            score_delta: 10,
            ..
        }
    ));
    assert_eq!(view2.mode, SessionMode::CompletedAttempt);
    assert!(!view2.active_prompt.as_ref().unwrap().more_needed);
    assert_eq!(
        state
            .evidence_log
            .iter()
            .filter(|e| e.lp_id.as_str() == "sym.lp.a")
            .count(),
        1
    );

    let replayed = engine.active_grade_session(&state).unwrap().unwrap();
    assert_eq!(replayed.evidence(), direct.evidence());
    assert_eq!(replayed.status(), SessionStatus::Completed);
}

#[test]
fn atomic_contrast_near_miss_inside_retype_blames_only_contrast_without_taint() {
    let lattice = three_slot_contrast_lattice();
    let engine = engine_for_lattice("sym.prompt.contrast_01", "sym.lp.a", lattice.clone());
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    let mut direct = GradeSession::new(lattice).unwrap();

    dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);
    dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "tok_a".into(),
        },
    );
    direct.submit("tok_a");

    let (ev_miss, view_miss) = dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_a tok_b_miss tok_c_pol".into(),
        },
    );
    direct.submit("tok_a tok_b_miss tok_c_pol");

    match &ev_miss[0] {
        Event::AttemptRejected {
            submitted_input,
            evidence,
            ..
        } => {
            assert_eq!(submitted_input, "tok_a tok_b_miss tok_c_pol");
            assert_eq!(evidence.len(), 1);
            assert_eq!(evidence[0].lp_id.as_str(), "sym.lp.b_contrast");
            assert_eq!(evidence[0].kind, EvidenceKind::UnaidedError);
        }
        other => panic!("expected AttemptRejected, got {other:?}"),
    }
    let active = state.active.as_ref().unwrap();
    assert!(!active.had_unattributed_error);
    assert_eq!(
        view_miss
            .active_prompt
            .as_ref()
            .unwrap()
            .placed_fragments
            .len(),
        1
    );

    let state_json = serde_json::to_string(&state).unwrap();
    state = serde_json::from_str(&state_json).unwrap();

    let (ev_fix, _) = dispatch(
        &engine,
        &mut state,
        &mut log,
        4,
        Command::AttemptSubmit {
            input: "tok_a tok_b tok_c_pol".into(),
        },
    );
    direct.submit("tok_a tok_b tok_c_pol");

    match &ev_fix[0] {
        Event::SlotFilled {
            slot_id, evidence, ..
        } => {
            assert_eq!(slot_id, "s_b");
            let by_lp: BTreeMap<&str, EvidenceKind> = evidence
                .iter()
                .map(|e| (e.lp_id.as_str(), e.kind))
                .collect();
            assert_eq!(
                by_lp.get("sym.lp.b_stem"),
                Some(&EvidenceKind::UnaidedCorrect)
            );
            assert_eq!(
                by_lp.get("sym.lp.b_contrast"),
                Some(&EvidenceKind::AssistedOrHint)
            );
        }
        other => panic!("expected SlotFilled for s_b, got {other:?}"),
    }
    match &ev_fix[1] {
        Event::SlotFilled {
            slot_id, evidence, ..
        } => {
            assert_eq!(slot_id, "s_c");
            assert!(evidence
                .iter()
                .all(|e| e.kind == EvidenceKind::UnaidedCorrect));
        }
        other => panic!("expected SlotFilled for s_c, got {other:?}"),
    }

    assert!(state.evidence_log.iter().any(|e| {
        e.lp_id.as_str() == "sym.lp.b_contrast" && e.kind == EvidenceKind::UnaidedError
    }));
    let replayed = engine.active_grade_session(&state).unwrap().unwrap();
    assert_eq!(replayed.evidence(), direct.evidence());
    assert_eq!(
        replayed.evidence().get(&glp("sym.lp.b_contrast")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(
        replayed.evidence().get(&glp("sym.lp.c_polite")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    let folded = apply_events(&SessionState::new(EditionRef::unratified()), &log);
    assert_eq!(folded, state);
}

#[test]
fn multi_slot_unrecognized_typo_taints_only_open_slots() {
    let lattice = three_slot_contrast_lattice();
    let engine = engine_for_lattice("sym.prompt.repair_01", "sym.lp.a", lattice.clone());
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    let mut direct = GradeSession::new(lattice).unwrap();

    dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);
    dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "tok_a".into(),
        },
    );
    direct.submit("tok_a");

    let (ev_typo, _) = dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_unrecognized".into(),
        },
    );
    direct.submit("tok_unrecognized");
    assert!(matches!(
        ev_typo[0],
        Event::AttemptRejected {
            reason: RejectReason::UnmatchedToken,
            ref evidence,
            ..
        } if evidence.is_empty()
    ));

    dispatch(
        &engine,
        &mut state,
        &mut log,
        4,
        Command::AttemptSubmit {
            input: "tok_b".into(),
        },
    );
    direct.submit("tok_b");
    let (ev_c, _) = dispatch(
        &engine,
        &mut state,
        &mut log,
        5,
        Command::AttemptSubmit {
            input: "tok_c_pol".into(),
        },
    );
    direct.submit("tok_c_pol");
    assert!(matches!(
        ev_c[1],
        Event::AttemptCompleted {
            first_attempt_clean: false,
            ..
        }
    ));
    assert_eq!(state.unaided_error_count, 0);

    let replayed = engine.active_grade_session(&state).unwrap().unwrap();
    assert_eq!(replayed.evidence(), direct.evidence());
    assert_eq!(
        replayed.evidence().get(&glp("sym.lp.a")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        replayed.evidence().get(&glp("sym.lp.b_stem")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        replayed.evidence().get(&glp("sym.lp.c_polite")),
        Some(&EvidenceKind::AssistedOrHint)
    );
}

#[test]
fn alternate_plain_register_marks_preferred_unobserved_and_locks_branch() {
    let lattice = RealizationLattice {
        lattice_id: "sym.lat.alt_reg".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::PreferredAllowAlternate {
            preferred: Register::Polite,
            allowed_alternates: vec![Register::Plain],
            preferred_target_lps: vec![glp("sym.lp.reg_polite")],
        },
        terminal_punctuation: String::new(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("p1"),
                display_order: 0,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![
                    realization(
                        "r_p1_pol",
                        &["tok_p1_pol"],
                        "DISP_P1_POL",
                        Some(Register::Polite),
                        &["sym.lp.p1", "sym.lp.reg_polite"],
                    ),
                    realization(
                        "r_p1_pln",
                        &["tok_p1_pln"],
                        "DISP_P1_PLN",
                        Some(Register::Plain),
                        &["sym.lp.p1", "sym.lp.p1_pln"],
                    ),
                ],
            },
            SlotSpec {
                id: SlotId::new("p2"),
                display_order: 1,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![
                    realization(
                        "r_p2_pol",
                        &["tok_p2_pol"],
                        "DISP_P2_POL",
                        Some(Register::Polite),
                        &["sym.lp.p2", "sym.lp.reg_polite"],
                    ),
                    realization(
                        "r_p2_pln",
                        &["tok_p2_pln"],
                        "DISP_P2_PLN",
                        Some(Register::Plain),
                        &["sym.lp.p2"],
                    ),
                ],
            },
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };

    let engine = engine_for_lattice("sym.prompt.alt_reg", "sym.lp.reg_polite", lattice.clone());
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    let mut direct = GradeSession::new(lattice).unwrap();

    dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);
    let (ev1, view1) = dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "tok_p1_pln".into(),
        },
    );
    direct.submit("tok_p1_pln");

    match &ev1[0] {
        Event::SlotFilled {
            branch_locked,
            evidence,
            ..
        } => {
            assert_eq!(*branch_locked, None);
            let by_lp: BTreeMap<&str, EvidenceKind> = evidence
                .iter()
                .map(|e| (e.lp_id.as_str(), e.kind))
                .collect();
            assert_eq!(
                by_lp.get("sym.lp.reg_polite"),
                Some(&EvidenceKind::Unobserved)
            );
            assert_eq!(by_lp.get("sym.lp.p1"), Some(&EvidenceKind::UnaidedCorrect));
        }
        other => panic!("expected SlotFilled, got {other:?}"),
    }
    assert_eq!(
        view1.active_prompt.as_ref().unwrap().placed_fragments[0].display,
        "DISP_P1_PLN"
    );
    assert_eq!(engine.project_view(&state), view1);
    assert_eq!(state.unaided_error_count, 0);

    let (ev_conflict, _) = dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_p2_pol".into(),
        },
    );
    direct.submit("tok_p2_pol");
    assert!(matches!(
        ev_conflict[0],
        Event::AttemptRejected {
            reason: RejectReason::RegisterMismatch,
            ..
        }
    ));

    let replayed = engine.active_grade_session(&state).unwrap().unwrap();
    assert_eq!(
        replayed
            .locked_branches()
            .get("register")
            .map(String::as_str),
        Some("plain")
    );
    assert_eq!(replayed.evidence(), direct.evidence());
}

#[test]
fn ordering_optional_slot_discontinuous_binding_and_lone_particle() {
    let lattice = RealizationLattice {
        lattice_id: "sym.lat.discont".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("opt"),
                display_order: 0,
                optional: true,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![realization(
                    "r_opt",
                    &["tok_opt"],
                    "DISP_OPT",
                    None,
                    &["sym.lp.opt"],
                )],
            },
            SlotSpec {
                id: SlotId::new("left"),
                display_order: 1,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![realization("r_l", &["tok_l"], "DISP_L", None, &[])],
            },
            SlotSpec {
                id: SlotId::new("right"),
                display_order: 2,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![realization("r_r", &["tok_r"], "DISP_R", None, &[])],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("left"),
            after: SlotId::new("right"),
        }],
        lp_bindings: vec![LpSpanBinding {
            lp_id: glp("sym.lp.discont"),
            required_slots: vec![SlotId::new("left"), SlotId::new("right")],
            required_branch: BTreeMap::new(),
        }],
    };

    let engine = engine_for_lattice("sym.prompt.discont", "sym.lp.discont", lattice);
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);

    let (ev_part, view_part) = dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "を".into()
        },
    );
    assert!(matches!(
        ev_part[0],
        Event::AttemptRejected {
            reason: RejectReason::LoneFragment,
            ref evidence,
            ..
        } if evidence.is_empty()
    ));
    assert!(!view_part.active_prompt.as_ref().unwrap().had_error);

    let (ev_l, view_l) = dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_l".into(),
        },
    );
    assert!(matches!(ev_l[0], Event::SlotFilled { ref evidence, .. } if evidence.is_empty()));
    assert!(view_l.active_prompt.as_ref().unwrap().more_needed);

    let (ev_r, view_r) = dispatch(
        &engine,
        &mut state,
        &mut log,
        4,
        Command::AttemptSubmit {
            input: "tok_r".into(),
        },
    );
    match &ev_r[0] {
        Event::SlotFilled { evidence, .. } => {
            assert_eq!(evidence.len(), 1);
            assert_eq!(evidence[0].lp_id.as_str(), "sym.lp.discont");
            assert_eq!(evidence[0].kind, EvidenceKind::UnaidedCorrect);
        }
        other => panic!("expected SlotFilled, got {other:?}"),
    }
    assert!(matches!(
        ev_r[1],
        Event::AttemptCompleted {
            first_attempt_clean: true,
            ..
        }
    ));
    assert!(!view_r.active_prompt.as_ref().unwrap().more_needed);
    assert_eq!(view_r.mode, SessionMode::CompletedAttempt);
}

#[test]
fn ordering_violation_does_not_taint_or_fill() {
    let lattice = three_slot_contrast_lattice();
    let engine = engine_for_lattice("sym.prompt.order", "sym.lp.a", lattice);
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);

    let (ev_ord, _) = dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "tok_c_pol tok_b".into(),
        },
    );
    assert!(
        matches!(ev_ord[0], Event::AttemptRejected { ref evidence, .. } if evidence.is_empty())
    );

    dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_a".into(),
        },
    );
    let replayed = engine.active_grade_session(&state).unwrap().unwrap();
    assert_eq!(
        replayed.evidence().get(&glp("sym.lp.a")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
}

#[test]
fn abstain_unseen_alt_and_give_up_preserve_prior_credit_and_errors() {
    let lattice = three_slot_contrast_lattice();
    let engine = engine_for_lattice("sym.prompt.abstain", "sym.lp.a", lattice.clone());
    let mut state = SessionState::new(EditionRef::unratified());
    let mut log = Vec::new();
    dispatch(&engine, &mut state, &mut log, 1, Command::SessionNext);
    dispatch(
        &engine,
        &mut state,
        &mut log,
        2,
        Command::AttemptSubmit {
            input: "tok_a".into(),
        },
    );
    dispatch(
        &engine,
        &mut state,
        &mut log,
        3,
        Command::AttemptSubmit {
            input: "tok_b_miss".into(),
        },
    );
    let (ev_abs, view_abs) = dispatch(
        &engine,
        &mut state,
        &mut log,
        4,
        Command::FeedbackSubmit {
            category: FeedbackCategory::UnseenValidAlt,
            note: Some("tok_alt_candidate".into()),
        },
    );
    match &ev_abs[0] {
        Event::FeedbackRecorded {
            abstained_evidence, ..
        } => {
            let lps: std::collections::BTreeSet<&str> = abstained_evidence
                .iter()
                .map(|e| e.lp_id.as_str())
                .collect();
            assert!(!lps.contains("sym.lp.a"));
            assert!(!lps.contains("sym.lp.b_contrast"));
            assert!(lps.contains("sym.lp.b_stem"));
            assert!(lps.contains("sym.lp.c_polite"));
            assert!(abstained_evidence
                .iter()
                .all(|e| e.kind == EvidenceKind::AbstainUnseenAlt));
        }
        other => panic!("expected FeedbackRecorded, got {other:?}"),
    }
    assert!(view_abs.active_prompt.as_ref().unwrap().abstained);
    let session = engine.active_grade_session(&state).unwrap().unwrap();
    assert_eq!(session.status(), SessionStatus::Abstained);
    assert_eq!(
        session.adjudication_ticket().unwrap().candidate_surface,
        "tok_alt_candidate"
    );
    assert_eq!(
        session.evidence().get(&glp("sym.lp.b_contrast")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(profile_summary(&state).unaided_error_count, 1);

    let mut gu_state = SessionState::new(EditionRef::unratified());
    let mut gu_log = Vec::new();
    let mut direct = GradeSession::new(lattice).unwrap();
    dispatch(
        &engine,
        &mut gu_state,
        &mut gu_log,
        10,
        Command::SessionNext,
    );
    dispatch(
        &engine,
        &mut gu_state,
        &mut gu_log,
        11,
        Command::AttemptSubmit {
            input: "tok_a".into(),
        },
    );
    direct.submit("tok_a");
    dispatch(
        &engine,
        &mut gu_state,
        &mut gu_log,
        12,
        Command::AttemptSubmit {
            input: "tok_b_miss".into(),
        },
    );
    direct.submit("tok_b_miss");
    let (ev_gu, _) = dispatch(
        &engine,
        &mut gu_state,
        &mut gu_log,
        13,
        Command::SessionGiveUp,
    );
    direct.give_up();
    match &ev_gu[0] {
        Event::AttemptGivenUp { evidence, .. } => {
            assert!(evidence.iter().all(|e| e.kind == EvidenceKind::Unobserved));
            let lps: std::collections::BTreeSet<&str> =
                evidence.iter().map(|e| e.lp_id.as_str()).collect();
            assert!(!lps.contains("sym.lp.a"));
            assert!(!lps.contains("sym.lp.b_contrast"));
            assert!(lps.contains("sym.lp.b_stem"));
            assert!(lps.contains("sym.lp.c_stem"));
            assert!(lps.contains("sym.lp.c_polite"));
        }
        other => panic!("expected AttemptGivenUp, got {other:?}"),
    }
    let gu_session = engine.active_grade_session(&gu_state).unwrap().unwrap();
    assert_eq!(gu_session.evidence(), direct.evidence());
    assert_eq!(gu_session.status(), SessionStatus::GivenUp);
}

#[test]
fn invalid_lattice_fails_closed() {
    let empty_lattice = RealizationLattice {
        lattice_id: "sym.lat.empty".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots: Vec::new(),
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let mut engine = CoreEngine::with_empty_catalog();
    let err = engine
        .register_lattice(pid("sym.prompt.bad"), empty_lattice)
        .unwrap_err();
    assert!(matches!(err, ReduceError::InvalidLattice { .. }));
}

#[test]
fn d9_collapsed_partial_and_oneshot_vs_iterative_credit_in_core() {
    let lattice = three_slot_contrast_lattice();
    let engine = engine_for_lattice("sym.prompt.d9_01", "sym.lp.a", lattice.clone());

    // 1. One-shot clean completion: full credit (one_shot_complete = true, credit_bps = 10_000).
    let mut s_one = SessionState::new(EditionRef::unratified());
    let mut log_one = Vec::new();
    let (_, v0) = dispatch(&engine, &mut s_one, &mut log_one, 1, Command::SessionNext);
    assert_eq!(v0.active_prompt.as_ref().unwrap().collapsed_partial, "___");
    assert_view_has_no_lattice_leak(&v0, &lattice, "sym.prompt.d9_01");

    let (ev_full, v_full) = dispatch(
        &engine,
        &mut s_one,
        &mut log_one,
        2,
        Command::AttemptSubmit {
            input: "tok_a tok_b tok_c_pol".into(),
        },
    );
    assert!(matches!(
        ev_full.last().unwrap(),
        Event::AttemptCompleted {
            first_attempt_clean: true,
            one_shot_complete: true,
            credit_bps: 10_000,
            score_delta: 10,
            ..
        }
    ));
    assert_eq!(v_full.one_shot_complete_count, 1);
    assert_eq!(profile_summary(&s_one).one_shot_complete_count, 1);
    assert_eq!(
        v_full.active_prompt.as_ref().unwrap().collapsed_partial,
        "TOK_ATOK_BTOK_C_POL"
    );

    // 2. Iterative multi-turn completion: collapsed `___` gaps + iterative partial credit (7_000 bps).
    let mut s_iter = SessionState::new(EditionRef::unratified());
    let mut log_iter = Vec::new();
    dispatch(
        &engine,
        &mut s_iter,
        &mut log_iter,
        10,
        Command::SessionNext,
    );
    // Middle slot first -> `___TOK_B___`
    let (_, v_mid) = dispatch(
        &engine,
        &mut s_iter,
        &mut log_iter,
        11,
        Command::AttemptSubmit {
            input: "tok_b".into(),
        },
    );
    assert_eq!(
        v_mid.active_prompt.as_ref().unwrap().collapsed_partial,
        "___TOK_B___"
    );
    assert_view_has_no_lattice_leak(&v_mid, &lattice, "sym.prompt.d9_01");

    // Fill remaining slots on Turn 2 -> `one_shot_complete: false, credit_bps: 7_000`.
    let (ev_done, v_done) = dispatch(
        &engine,
        &mut s_iter,
        &mut log_iter,
        12,
        Command::AttemptSubmit {
            input: "tok_a tok_b tok_c_pol".into(),
        },
    );
    assert!(matches!(
        ev_done.last().unwrap(),
        Event::AttemptCompleted {
            first_attempt_clean: true,
            one_shot_complete: false,
            credit_bps: 7_000,
            ..
        }
    ));
    assert_eq!(v_done.one_shot_complete_count, 0);
    assert_eq!(profile_summary(&s_iter).one_shot_complete_count, 0);

    // Pure replay from event log matches live state identically.
    let replayed_one = apply_events(&SessionState::new(EditionRef::unratified()), &log_one);
    assert_eq!(replayed_one, s_one);
    let replayed_iter = apply_events(&SessionState::new(EditionRef::unratified()), &log_iter);
    assert_eq!(replayed_iter, s_iter);
}
