#![forbid(unsafe_code)]

//! Unit and integration tests for bare-noun partial placement on merged
//! noun+particle slots (`HostStemPartial` in `kg-grade`).
//!
//! Runs under both `--all-features` and `--no-default-features`.
//! SYMBOLIC_FIXTURE: Technical engine fixtures only (0 rubric points; zero learner prose).

use std::collections::BTreeMap;

use kg_grade::{
    CreditTier, EvidenceKind, GradeSession, HostStemPartial, LatticeValidationError, LpId,
    OrderingConstraint, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SessionStatus, SlotId, SlotSpec, TurnOutcome, ASSISTED_PARTIAL_CREDIT_BPS,
    FULL_ONE_SHOT_CREDIT_BPS, ITERATIVE_PARTIAL_CREDIT_BPS,
};

fn make_realization(
    id: &str,
    surfaces: &[&str],
    canonical_display: &str,
    register: Option<Register>,
    probed_lps: &[&str],
) -> Realization {
    Realization {
        id: RealizationId::new(id),
        accepted_surfaces: surfaces.iter().map(|s| (*s).to_string()).collect(),
        canonical_display: canonical_display.to_string(),
        register,
        branch_constraints: BTreeMap::new(),
        is_alternate_only: false,
        probed_lps: probed_lps.iter().map(|lp| LpId::new(*lp)).collect(),
        exposed_lps: Vec::new(),
        is_contrast_near_miss: false,
        contrast_failed_lps: Vec::new(),
        contrast_code: None,
    }
}

fn build_yobu_lattice() -> (RealizationLattice, Vec<HostStemPartial>) {
    let mut obj_alt = make_realization(
        "s1_obj_alt",
        &["ともだちが", "友達が"],
        "ともだちが",
        None,
        &["lp:lex.tomodachi.friend"],
    );
    obj_alt.is_alternate_only = true;

    let mut obj_nm = make_realization(
        "s1_obj_nm",
        &["ともだちは", "友達は"],
        "ともだちは",
        None,
        &[],
    );
    obj_nm.is_contrast_near_miss = true;
    obj_nm.contrast_failed_lps = vec![LpId::new("lp:gram.wo.direct-object")];
    obj_nm.contrast_code = Some("wrong_particle_wa".to_string());

    let lattice = RealizationLattice {
        lattice_id: "sym:noun_partial:yobu".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:lex.yobu.call")],
        },
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_time"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s0_time_canon",
                    &["きのう", "昨日"],
                    "きのう",
                    None,
                    &[],
                )],
            },
            SlotSpec {
                id: SlotId::new("s1_obj"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![
                    make_realization(
                        "s1_obj_canon",
                        &["ともだちを", "友達を"],
                        "ともだちを",
                        None,
                        &["lp:gram.wo.direct-object"],
                    ),
                    obj_alt,
                    obj_nm,
                ],
            },
            SlotSpec {
                id: SlotId::new("s2_pred"),
                display_order: 2,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s2_pred_canon",
                    &["よびました", "呼びました"],
                    "よびました",
                    Some(Register::Polite),
                    &["lp:lex.yobu.call"],
                )],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("s0_time"),
                after: SlotId::new("s1_obj"),
            },
            OrderingConstraint {
                before: SlotId::new("s1_obj"),
                after: SlotId::new("s2_pred"),
            },
        ],
        lp_bindings: Vec::new(),
    };
    let partials = vec![HostStemPartial {
        slot_id: SlotId::new("s1_obj"),
        host_surfaces: vec!["ともだち".to_string(), "友達".to_string()],
        host_display: "ともだち".to_string(),
    }];
    (lattice, partials)
}

#[test]
fn bare_noun_places_host_and_accepts_particle_or_full_chunk_to_finish() {
    let (lattice, partials) = build_yobu_lattice();

    // Path A: bare noun -> particle only -> rest of sentence.
    let mut s_part = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    let r1 = s_part.submit("ともだち");
    assert_eq!(r1.status, SessionStatus::InProgress);
    assert_eq!(
        r1.outcome,
        TurnOutcome::Filled {
            filled_slots: vec![SlotId::new("s1_obj")],
            is_alternate_meaning: false,
            repaired_after_error: false,
            completed_sentence: false,
        }
    );
    assert_eq!(
        r1.learner_view.placed_fragments,
        vec!["ともだち".to_string()]
    );
    assert_eq!(r1.learner_view.collapsed_partial, "___ともだち___");
    assert!(r1.learner_view.more_needed);
    assert!(r1.turn_evidence.is_empty());
    assert!(r1.cumulative_evidence.is_empty());
    assert_eq!(r1.score_delta, 0);

    // Repeat Enter on placed host is a non-crediting no-op.
    let r_dup = s_part.submit("友達");
    assert_eq!(
        r_dup.outcome,
        TurnOutcome::AlreadyFilledNoOp {
            slot_id: SlotId::new("s1_obj")
        }
    );
    assert_eq!(r_dup.score_delta, 0);

    // Particle only finishes the merged slot.
    let r2 = s_part.submit("を");
    assert_eq!(r2.status, SessionStatus::InProgress);
    assert_eq!(
        r2.learner_view.placed_fragments,
        vec!["ともだちを".to_string()]
    );
    assert_eq!(r2.learner_view.collapsed_partial, "___ともだちを___");
    assert_eq!(
        r2.cumulative_evidence
            .get(&LpId::new("lp:gram.wo.direct-object")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    // D9 damping: completing the slot after partial-fill display damps SRS to AssistedOrHint.
    assert_eq!(
        s_part
            .damped_srs_evidence()
            .get(&LpId::new("lp:gram.wo.direct-object")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    s_part.submit("きのう");
    let r4 = s_part.submit("よびました");
    assert_eq!(r4.status, SessionStatus::Completed);
    assert!(!r4.metrics.one_shot_complete);
    assert_eq!(r4.metrics.credit_tier, CreditTier::IterativePartial);
    assert_eq!(r4.metrics.credit_bps, ITERATIVE_PARTIAL_CREDIT_BPS);

    // Path B: bare noun -> full merged chunk (`友達を`) finishes the slot.
    let mut s_full = GradeSession::with_host_partials(lattice, partials).unwrap();
    assert_eq!(
        s_full.submit("友達").learner_view.collapsed_partial,
        "___ともだち___"
    );
    let r_fin = s_full.submit("友達を");
    assert_eq!(
        r_fin.learner_view.placed_fragments,
        vec!["ともだちを".to_string()]
    );
    assert_eq!(r_fin.learner_view.collapsed_partial, "___ともだちを___");
    s_full.submit("きのう");
    let r_end = s_full.submit("呼びました");
    assert_eq!(r_end.status, SessionStatus::Completed);
    assert!(!r_end.metrics.one_shot_complete);
    assert_eq!(r_end.metrics.credit_tier, CreditTier::IterativePartial);
}

#[test]
fn bare_particle_before_host_is_blocked_and_one_shot_full_credit_is_preserved() {
    let (lattice, partials) = build_yobu_lattice();

    // Bare particle BEFORE host placement is rejected as LoneFragment (non-penalizing).
    let mut s_guard = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    for p in ["を", "が", "は", "に"] {
        let r = s_guard.submit(p);
        assert_eq!(
            r.outcome,
            TurnOutcome::RejectedLoneFragment {
                fragment: p.to_string()
            }
        );
        assert!(s_guard.partial_hosts().is_empty());
        assert!(s_guard.filled_slots().is_empty());
        assert_eq!(r.learner_view.collapsed_partial, "___");
    }

    // Lone-fragment rejections must not taint independent first-attempt evidence.
    let r_after_guard = s_guard.submit("昨日友達を呼びました");
    assert_eq!(r_after_guard.status, SessionStatus::Completed);
    assert!(r_after_guard.metrics.independent_first_attempt);
    assert_eq!(
        s_guard
            .damped_srs_evidence()
            .get(&LpId::new("lp:lex.yobu.call")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // One-shot full sentence on turn 1 preserves full D9 credit (10_000 bps) & UnaidedCorrect.
    let mut s_one = GradeSession::with_host_partials(lattice, partials).unwrap();
    let r_one = s_one.submit("昨日友達を呼びました");
    assert_eq!(r_one.status, SessionStatus::Completed);
    assert!(r_one.metrics.one_shot_complete);
    assert!(r_one.metrics.independent_first_attempt);
    assert_eq!(r_one.metrics.credit_tier, CreditTier::FullOneShot);
    assert_eq!(r_one.metrics.credit_bps, FULL_ONE_SHOT_CREDIT_BPS);
    assert_eq!(
        s_one
            .damped_srs_evidence()
            .get(&LpId::new("lp:lex.yobu.call")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        s_one
            .damped_srs_evidence()
            .get(&LpId::new("lp:gram.wo.direct-object")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
}

#[test]
fn multi_slot_partial_and_alternate_particle_and_contrast_near_miss() {
    let (lattice, partials) = build_yobu_lattice();

    // Multi-slot input `きのうともだち` places 昨日 + 友達 (leaving を blank).
    let mut s_multi = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    let r1 = s_multi.submit("きのうともだち");
    assert_eq!(r1.status, SessionStatus::InProgress);
    assert_eq!(
        r1.learner_view.placed_fragments,
        vec!["きのう".to_string(), "ともだち".to_string()]
    );
    assert_eq!(r1.learner_view.collapsed_partial, "きのうともだち___");

    // Retyping `きのうともだち` is a no-op.
    let r_dup = s_multi.submit("きのうともだち");
    assert!(matches!(
        r_dup.outcome,
        TurnOutcome::AlreadyFilledNoOp { .. }
    ));

    // Completing with particle + predicate `をよびました` finishes both remaining parts.
    let r2 = s_multi.submit("をよびました");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(
        r2.learner_view.collapsed_partial,
        "きのうともだちをよびました。"
    );
    assert!(!r2.metrics.one_shot_complete);

    // Alternate particle `が` accepted after host placement; contrast near-miss `は` rejected.
    let mut s_alt = GradeSession::with_host_partials(lattice, partials).unwrap();
    s_alt.submit("ともだち");
    let r_nm = s_alt.submit("は");
    assert!(matches!(
        r_nm.outcome,
        TurnOutcome::RejectedContrastNearMiss { .. }
    ));
    assert_eq!(
        r_nm.cumulative_evidence
            .get(&LpId::new("lp:gram.wo.direct-object")),
        Some(&EvidenceKind::UnaidedError)
    );
    assert_eq!(r_nm.learner_view.collapsed_partial, "___ともだち___");

    let r_ok_alt = s_alt.submit("が");
    assert!(matches!(
        r_ok_alt.outcome,
        TurnOutcome::Filled {
            is_alternate_meaning: true,
            repaired_after_error: true,
            ..
        }
    ));
    assert_eq!(r_ok_alt.learner_view.collapsed_partial, "___ともだちが___");

    s_alt.submit("きのう");
    let r_end = s_alt.submit("よびました");
    assert_eq!(r_end.status, SessionStatus::Completed);
    assert_eq!(r_end.metrics.credit_tier, CreditTier::AssistedPartial);
    assert_eq!(r_end.metrics.credit_bps, ASSISTED_PARTIAL_CREDIT_BPS);
}

#[test]
fn validate_host_partials_rejects_invalid_entries() {
    let (lattice, _) = build_yobu_lattice();
    assert!(matches!(
        GradeSession::with_host_partials(
            lattice.clone(),
            vec![HostStemPartial {
                slot_id: SlotId::new("missing"),
                host_surfaces: vec!["ともだち".to_string()],
                host_display: "ともだち".to_string(),
            }],
        ),
        Err(LatticeValidationError::InvalidHostPartial { .. })
    ));
    assert!(matches!(
        GradeSession::with_host_partials(
            lattice.clone(),
            vec![HostStemPartial {
                slot_id: SlotId::new("s1_obj"),
                host_surfaces: vec!["を".to_string()],
                host_display: "を".to_string(),
            }],
        ),
        Err(LatticeValidationError::InvalidHostPartial { .. })
    ));
    assert!(matches!(
        GradeSession::with_host_partials(
            lattice,
            vec![HostStemPartial {
                slot_id: SlotId::new("s1_obj"),
                host_surfaces: vec!["ちがう".to_string()],
                host_display: "ちがう".to_string(),
            }],
        ),
        Err(LatticeValidationError::InvalidHostPartial { .. })
    ));
}

#[test]
fn full_sentence_contrast_near_miss_is_never_bypassed_by_partial_host_split() {
    let (lattice, partials) = build_yobu_lattice();
    let mut session = GradeSession::with_host_partials(lattice, partials).unwrap();
    let res = session.submit("きのうともだちはよびました");
    assert!(
        matches!(res.outcome, TurnOutcome::RejectedContrastNearMiss { .. }),
        "expected RejectedContrastNearMiss, got {:?}",
        res.outcome
    );
    assert!(session.filled_slots().is_empty());
    assert!(session.partial_hosts().is_empty());
}

#[test]
fn missing_middle_particle_places_both_noun_host_and_following_predicate() {
    let mut subj_alt = make_realization(
        "s0_subj_alt",
        &["ともだちは", "友達は"],
        "ともだちは",
        None,
        &[],
    );
    subj_alt.is_alternate_only = true;

    let mut pred_alt = make_realization(
        "s1_pred_alt",
        &["のんだ", "飲んだ"],
        "のんだ",
        Some(Register::Casual),
        &[],
    );
    pred_alt.is_alternate_only = true;

    let lattice = RealizationLattice {
        lattice_id: "sym:noun_partial:ga_intro".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:gram.ga.subject")],
        },
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_subj"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![
                    make_realization(
                        "s0_subj_canon",
                        &["ともだちが", "友達が"],
                        "ともだちが",
                        None,
                        &["lp:gram.ga.subject"],
                    ),
                    subj_alt,
                ],
            },
            SlotSpec {
                id: SlotId::new("s1_pred"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![
                    make_realization(
                        "s1_pred_canon",
                        &["のみました", "飲みました"],
                        "のみました",
                        Some(Register::Polite),
                        &[],
                    ),
                    pred_alt,
                ],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("s0_subj"),
            after: SlotId::new("s1_pred"),
        }],
        lp_bindings: Vec::new(),
    };
    let partials = vec![HostStemPartial {
        slot_id: SlotId::new("s0_subj"),
        host_surfaces: vec!["ともだち".to_string(), "友達".to_string()],
        host_display: "ともだち".to_string(),
    }];

    let mut session = GradeSession::with_host_partials(lattice, partials).unwrap();
    let r1 = session.submit("ともだちのみました");
    assert_eq!(r1.status, SessionStatus::InProgress);
    assert_eq!(
        r1.learner_view.placed_fragments,
        vec!["ともだち".to_string(), "のみました".to_string()]
    );
    assert_eq!(r1.learner_view.collapsed_partial, "ともだち___のみました");
    assert!(r1.learner_view.more_needed);
    assert!(!r1.learner_view.collapsed_partial.contains('が'));
    assert!(r1.cumulative_evidence.is_empty());

    // Supplying `が` finishes the sentence with iterative partial credit & damped SRS.
    let r2 = session.submit("が");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(r2.learner_view.collapsed_partial, "ともだちがのみました。");
    assert!(!r2.metrics.one_shot_complete);
    assert_eq!(r2.metrics.credit_tier, CreditTier::IterativePartial);
    assert_eq!(
        session
            .damped_srs_evidence()
            .get(&LpId::new("lp:gram.ga.subject")),
        Some(&EvidenceKind::AssistedOrHint)
    );
}

#[test]
fn full_slot_plus_trailing_host_partial_and_ordering_and_guards() {
    use kg_grade::{is_bare_particle, BARE_PARTICLES};

    let lattice = RealizationLattice {
        lattice_id: "sym:noun_partial:kinou_chichi".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_time"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s0_time_canon",
                    &["きのう", "昨日"],
                    "きのう",
                    None,
                    &[],
                )],
            },
            SlotSpec {
                id: SlotId::new("s1_subj"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s1_subj_canon",
                    &["ちちが", "父が"],
                    "ちちが",
                    None,
                    &["lp:lex.chichi.my-father", "lp:gram.ga.subject"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s2_pred"),
                display_order: 2,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s2_pred_canon",
                    &["うたった", "歌った"],
                    "うたった",
                    None,
                    &["lp:lex.utau.sing"],
                )],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("s0_time"),
                after: SlotId::new("s1_subj"),
            },
            OrderingConstraint {
                before: SlotId::new("s1_subj"),
                after: SlotId::new("s2_pred"),
            },
        ],
        lp_bindings: Vec::new(),
    };
    let partials = vec![HostStemPartial {
        slot_id: SlotId::new("s1_subj"),
        host_surfaces: vec!["ちち".to_string(), "父".to_string()],
        host_display: "ちち".to_string(),
    }];

    // 1. Multi-chunk `きのうちち` (`full_slot` + trailing `HostStemPartial`) grades as partial progress.
    let mut s = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    let r1 = s.submit("きのうちち");
    assert_eq!(r1.status, SessionStatus::InProgress);
    assert_eq!(
        r1.outcome,
        TurnOutcome::Filled {
            filled_slots: vec![SlotId::new("s0_time"), SlotId::new("s1_subj")],
            is_alternate_meaning: false,
            repaired_after_error: false,
            completed_sentence: false,
        }
    );
    assert_eq!(r1.learner_view.collapsed_partial, "きのうちち___");

    // Retyping `きのうちち` is a clean no-op.
    let r_dup = s.submit("きのうちち");
    assert!(matches!(
        r_dup.outcome,
        TurnOutcome::AlreadyFilledNoOp { .. }
    ));

    // Completing with `がうたった` finishes cleanly.
    let r2 = s.submit("がうたった");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(r2.learner_view.collapsed_partial, "きのうちちがうたった。");

    // 2. If `s0_time` was already filled, `きのうちち` still places the trailing `HostStemPartial`.
    let mut s_already =
        GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    assert_eq!(s_already.submit("きのう").status, SessionStatus::InProgress);
    let r_tail = s_already.submit("きのうちち");
    assert_eq!(
        r_tail.outcome,
        TurnOutcome::Filled {
            filled_slots: vec![SlotId::new("s1_subj")],
            is_alternate_meaning: false,
            repaired_after_error: false,
            completed_sentence: false,
        }
    );
    assert_eq!(r_tail.learner_view.collapsed_partial, "きのうちち___");

    // 3. Ordering constraints stay enforced (`ちちきのう` violates `s0_time -> s1_subj`).
    let mut s_ord = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    let r_ord = s_ord.submit("ちちきのう");
    assert!(matches!(
        r_ord.outcome,
        TurnOutcome::RejectedOrderingViolation { .. }
    ));

    // 4. Bare particles & detached verb auxiliaries remain blocked by `BARE_PARTICLES`.
    assert!(!is_bare_particle("だ"));
    assert!(!is_bare_particle("です"));
    for blocked in [
        "は",
        "が",
        "を",
        "に",
        "で",
        "の",
        "ます",
        "ました",
        "ません",
        "ない",
        "なかった",
        "れる",
    ] {
        assert!(
            BARE_PARTICLES.contains(&blocked),
            "{blocked} must remain in BARE_PARTICLES"
        );
        let mut s_blk =
            GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
        assert_eq!(
            s_blk.submit(blocked).outcome,
            TurnOutcome::RejectedLoneFragment {
                fragment: blocked.to_string(),
            }
        );
    }
}

#[test]
fn standalone_copula_partials_before_noun_and_register_mismatch() {
    let mut cop_casual =
        make_realization("s2_cop_casual", &["だ"], "だ", Some(Register::Casual), &[]);
    cop_casual.is_alternate_only = true;

    let lattice = RealizationLattice {
        lattice_id: "sym:d26:standalone_copula".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:gram.desu.polite-copula")],
        },
        terminal_punctuation: "。".to_string(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_mod"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s0_mod_canon",
                    &["ともだちの", "友達の"],
                    "ともだちの",
                    None,
                    &["lp:gram.no.noun-link"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s1_n"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s1_n_canon",
                    &["せんせい", "先生"],
                    "せんせい",
                    None,
                    &["lp:lex.sensei.teacher"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s2_cop"),
                display_order: 2,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![
                    make_realization(
                        "s2_cop_canon",
                        &["です"],
                        "です",
                        Some(Register::Polite),
                        &["lp:gram.desu.polite-copula"],
                    ),
                    cop_casual,
                ],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("s0_mod"),
                after: SlotId::new("s1_n"),
            },
            OrderingConstraint {
                before: SlotId::new("s1_n"),
                after: SlotId::new("s2_cop"),
            },
        ],
        lp_bindings: Vec::new(),
    };
    let partials = vec![HostStemPartial {
        slot_id: SlotId::new("s0_mod"),
        host_surfaces: vec!["ともだち".to_string(), "友達".to_string()],
        host_display: "ともだち".to_string(),
    }];

    // Standalone `です` before its noun is accepted without RejectedLoneFragment.
    let mut s = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    let r_cop = s.submit("です");
    assert_eq!(r_cop.status, SessionStatus::InProgress);
    assert_eq!(r_cop.learner_view.collapsed_partial, "___です");
    let r_host = s.submit("ともだち");
    assert_eq!(r_host.learner_view.collapsed_partial, "ともだち___です");
    let r_n = s.submit("せんせい");
    assert_eq!(
        r_n.learner_view.collapsed_partial,
        "ともだち___せんせいです"
    );
    let r_p = s.submit("の");
    assert_eq!(r_p.status, SessionStatus::Completed);
    assert_eq!(
        r_p.learner_view.collapsed_partial,
        "ともだちのせんせいです。"
    );

    // Opposite register standalone `だ` rejects with RejectedRegisterMismatch.
    let mut s_reg = GradeSession::with_host_partials(lattice, partials).unwrap();
    let r_reg = s_reg.submit("だ");
    assert!(matches!(
        r_reg.outcome,
        TurnOutcome::RejectedRegisterMismatch {
            required: Register::Polite,
            actual: Register::Casual,
            ..
        }
    ));
}

#[test]
fn d38_predicate_sfp_partials_and_te_iru_and_guards() {
    let mut reg_nm = make_realization(
        "s2_pred_casual_nm",
        &["あるよ"],
        "あるよ",
        Some(Register::Casual),
        &[],
    );
    reg_nm.is_alternate_only = true;

    let lattice = RealizationLattice {
        lattice_id: "sym:d38:pred_sfp".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Casual,
            required_target_lps: vec![LpId::new("lp:gram.ni.static-existence")],
        },
        terminal_punctuation: "。".to_owned(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_loc"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s0_loc_canon",
                    &["いえに", "家に"],
                    "いえに",
                    None,
                    &["lp:gram.ni.static-existence"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s1_subj"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "s1_subj_canon",
                    &["くすりが", "薬が"],
                    "くすりが",
                    None,
                    &["lp:lex.kusuri.medicine"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s2_pred_sfp"),
                display_order: 2,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![
                    make_realization(
                        "s2_pred_canon",
                        &["あるよ"],
                        "あるよ",
                        Some(Register::Casual),
                        &["lp:lex.aru.exist"],
                    ),
                    reg_nm,
                ],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("s0_loc"),
                after: SlotId::new("s1_subj"),
            },
            OrderingConstraint {
                before: SlotId::new("s1_subj"),
                after: SlotId::new("s2_pred_sfp"),
            },
        ],
        lp_bindings: Vec::new(),
    };
    let partials = vec![
        HostStemPartial {
            slot_id: SlotId::new("s0_loc"),
            host_surfaces: vec!["いえ".to_owned(), "家".to_owned()],
            host_display: "いえ".to_owned(),
        },
        HostStemPartial {
            slot_id: SlotId::new("s1_subj"),
            host_surfaces: vec!["くすり".to_owned(), "薬".to_owned()],
            host_display: "くすり".to_owned(),
        },
        HostStemPartial {
            slot_id: SlotId::new("s2_pred_sfp"),
            host_surfaces: vec!["ある".to_owned()],
            host_display: "ある".to_owned(),
        },
    ];

    // Bare SFP `よ` before host placement is rejected as RejectedLoneFragment.
    let mut s = GradeSession::with_host_partials(lattice.clone(), partials.clone()).unwrap();
    assert_eq!(
        s.submit("よ").outcome,
        TurnOutcome::RejectedLoneFragment {
            fragment: "よ".to_owned(),
        }
    );

    // Typing `ある` places `___ある___`.
    let r1 = s.submit("ある");
    assert_eq!(r1.status, SessionStatus::InProgress);
    assert_eq!(r1.learner_view.collapsed_partial, "___ある___");
    assert!(s.partial_hosts().contains_key(&SlotId::new("s2_pred_sfp")));

    // Repeat Enter on placed predicate host is a non-crediting no-op.
    assert_eq!(
        s.submit("ある").outcome,
        TurnOutcome::AlreadyFilledNoOp {
            slot_id: SlotId::new("s2_pred_sfp"),
        }
    );

    // Typing `よ` completes the `s2_pred_sfp` slot cleanly.
    let r2 = s.submit("よ");
    assert_eq!(r2.status, SessionStatus::InProgress);
    assert_eq!(r2.learner_view.collapsed_partial, "___あるよ");
    assert!(s.partial_hosts().is_empty());

    // Remaining slots complete sentence with iterative partial credit.
    let r3 = s.submit("家に薬が");
    assert_eq!(r3.status, SessionStatus::Completed);
    assert_eq!(r3.metrics.credit_tier, CreditTier::IterativePartial);

    // Multi-slot predicate + SFP (`閉めます` -> `閉めます___` -> `よ`) and te-iru uncontracted (`寝ている` -> `寝てるね`).
    let te_lattice = RealizationLattice {
        lattice_id: "sym:d38:multislot_te_iru".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_owned(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_v"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "r_shime",
                    &["しめますよ", "閉めますよ"],
                    "しめますよ",
                    Some(Register::Polite),
                    &["lp:lex.shimeru"],
                )],
            },
            SlotSpec {
                id: SlotId::new("s1_te"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![make_realization(
                    "r_neteru",
                    &["ねてるね", "寝てるね", "ねているね", "寝ているね"],
                    "ねてるね",
                    Some(Register::Casual),
                    &["lp:gram.te-iru"],
                )],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("s0_v"),
            after: SlotId::new("s1_te"),
        }],
        lp_bindings: Vec::new(),
    };
    let te_partials = vec![
        HostStemPartial {
            slot_id: SlotId::new("s0_v"),
            host_surfaces: vec!["しめます".to_owned(), "閉めます".to_owned()],
            host_display: "しめます".to_owned(),
        },
        HostStemPartial {
            slot_id: SlotId::new("s1_te"),
            host_surfaces: vec![
                "ねてる".to_owned(),
                "寝てる".to_owned(),
                "ねている".to_owned(),
                "寝ている".to_owned(),
            ],
            host_display: "ねてる".to_owned(),
        },
    ];
    let mut s_multi =
        GradeSession::with_host_partials(te_lattice.clone(), te_partials.clone()).unwrap();
    let p1 = s_multi.submit("閉めます");
    assert_eq!(p1.learner_view.collapsed_partial, "しめます___");
    let p2 = s_multi.submit("よ");
    assert_eq!(p2.learner_view.collapsed_partial, "しめますよ___");

    let mut casual_te_lattice = te_lattice.clone();
    casual_te_lattice.slots[0].realizations[0].register = None;
    let mut s_te = GradeSession::with_host_partials(casual_te_lattice, te_partials).unwrap();
    let t1 = s_te.submit("寝ている");
    assert_eq!(t1.learner_view.collapsed_partial, "___ねてる___");
    let t2 = s_te.submit("ね");
    assert_eq!(t2.learner_view.collapsed_partial, "___ねてるね");
    let t3 = s_te.submit("閉めますよ");
    assert_eq!(t3.status, SessionStatus::Completed);
    assert_eq!(t3.learner_view.collapsed_partial, "しめますよねてるね。");

    // Validation guard: clipped/bare fragments cannot be registered as HostStemPartial.
    assert_eq!(
        te_lattice.validate_host_partials(&[HostStemPartial {
            slot_id: SlotId::new("s0_v"),
            host_surfaces: vec!["ます".to_owned()],
            host_display: "ます".to_owned(),
        }]),
        Err(LatticeValidationError::InvalidHostPartial {
            slot_id: SlotId::new("s0_v"),
        })
    );
}
