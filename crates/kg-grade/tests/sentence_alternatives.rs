#![forbid(unsafe_code)]

use std::collections::BTreeMap;

#[cfg(any(feature = "wasm", target_arch = "wasm32"))]
use kg_grade::wasm::WasmGradeSession;
use kg_grade::{
    diff_attempt_against_lattice_with_alts, CreditTier, EvidenceKind, FeedbackCode, GradeSession,
    HostStemPartial, LatticeValidationError, LpId, OrderingConstraint, Realization, RealizationId,
    RealizationLattice, Register, RegisterPolicy, SentenceAlternative, SessionStatus, SlotId,
    SlotSpec, TurnOutcome,
};

fn build_two_slot_lattice() -> RealizationLattice {
    RealizationLattice {
        lattice_id: "symbolic_fixture:two_slot_alts".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:target")],
        },
        terminal_punctuation: "。".to_owned(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r0"),
                    accepted_surfaces: vec!["おちゃは".to_owned(), "お茶は".to_owned()],
                    canonical_display: "おちゃは".to_owned(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![],
                    exposed_lps: vec![LpId::new("lp:lex.ocha")],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("s1"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r1"),
                    accepted_surfaces: vec!["つめたいです".to_owned(), "冷たいです".to_owned()],
                    canonical_display: "つめたいです".to_owned(),
                    register: Some(Register::Polite),
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:target")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("s0"),
            after: SlotId::new("s1"),
        }],
        lp_bindings: vec![],
    }
}

#[test]
fn sentence_alternatives_avoid_cross_product_and_honor_register_and_hints() {
    let lattice = build_two_slot_lattice();
    let alts = vec![
        SentenceAlternative {
            id: RealizationId::new("salt_omit_topic"),
            accepted_surfaces: vec!["つめたいです".to_owned(), "冷たいです".to_owned()],
            slot_readings: vec!["つめたいです".to_owned()],
            canonical_display: "つめたいです".to_owned(),
            register: Some(Register::Polite),
            is_alternate_only: false,
            probed_lps: vec![LpId::new("lp:target")],
            exposed_lps: vec![],
        },
        SentenceAlternative {
            id: RealizationId::new("salt_reorder"),
            accepted_surfaces: vec!["つめたいおちゃです".to_owned(), "冷たいお茶です".to_owned()],
            slot_readings: vec!["つめたい".to_owned(), "おちゃです".to_owned()],
            canonical_display: "つめたいおちゃです".to_owned(),
            register: Some(Register::Polite),
            is_alternate_only: false,
            probed_lps: vec![LpId::new("lp:target")],
            exposed_lps: vec![LpId::new("lp:lex.ocha")],
        },
        SentenceAlternative {
            id: RealizationId::new("salt_casual_reg"),
            accepted_surfaces: vec!["つめたい".to_owned(), "冷たい".to_owned()],
            slot_readings: vec!["つめたい".to_owned()],
            canonical_display: "つめたい".to_owned(),
            register: Some(Register::Casual),
            is_alternate_only: true,
            probed_lps: vec![LpId::new("lp:target")],
            exposed_lps: vec![],
        },
    ];

    let mut s_omit = GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    let r_omit = s_omit.submit("冷たいです。");
    assert_eq!(r_omit.status, SessionStatus::Completed);
    assert_eq!(r_omit.metrics.credit_tier, CreditTier::FullOneShot);
    assert_eq!(r_omit.learner_view.collapsed_partial, "つめたいです。");
    assert_eq!(r_omit.learner_view.placed_fragments, vec!["つめたいです"]);

    let mut s_reord =
        GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    let r_reord = s_reord.submit("冷たいお茶です");
    assert_eq!(r_reord.status, SessionStatus::Completed);
    assert_eq!(
        r_reord.learner_view.placed_fragments,
        vec!["つめたい", "おちゃです"]
    );
    assert_eq!(r_reord.partial_display, "つめたい おちゃです。");

    let mut s_cross =
        GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    assert_eq!(s_cross.submit("お茶は").status, SessionStatus::InProgress);
    let r_cross = s_cross.submit("冷たいお茶です");
    assert!(matches!(r_cross.outcome, TurnOutcome::Unrecognized { .. }));

    let mut s_reg = GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    let r_reg = s_reg.submit("冷たい");
    assert!(matches!(
        r_reg.outcome,
        TurnOutcome::RejectedRegisterMismatch {
            required: Register::Polite,
            actual: Register::Casual,
            ..
        }
    ));
    assert_eq!(
        r_reg.cumulative_evidence.get(&LpId::new("lp:target")),
        Some(&EvidenceKind::UnaidedError)
    );

    let mut s_hint = GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    assert!(matches!(
        s_hint.apply_hint(&SlotId::new("s0")),
        Some(FeedbackCode::HintApplied { .. })
    ));
    let r_hint = s_hint.submit("冷たいお茶です");
    assert_eq!(r_hint.status, SessionStatus::Completed);
    assert_eq!(r_hint.metrics.credit_tier, CreditTier::AssistedPartial);
    assert_eq!(
        r_hint.cumulative_evidence.get(&LpId::new("lp:target")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    let diff = diff_attempt_against_lattice_with_alts(
        "冷たいおちゃでし",
        "冷たいおちゃでし",
        &lattice,
        &[],
        &alts,
        &[],
    );
    assert!(diff.show_diff);
    assert_eq!(diff.aligned_target, "つめたいおちゃです");

    #[cfg(any(feature = "wasm", target_arch = "wasm32"))]
    {
        let mut wasm = WasmGradeSession::with_side_tables(lattice, vec![], alts).unwrap();
        let rw = wasm.submit("冷たいお茶です");
        assert_eq!(rw.status, SessionStatus::Completed);
        assert_eq!(wasm.collapsed_partial(), "つめたいおちゃです。");
    }
}

#[test]
fn validate_sentence_alternatives_rejects_duplicates_and_bare_particles() {
    let lattice = build_two_slot_lattice();
    let dup_id = SentenceAlternative {
        id: RealizationId::new("r0"),
        accepted_surfaces: vec!["つめたいです".to_owned()],
        slot_readings: vec!["つめたいです".to_owned()],
        canonical_display: "つめたいです".to_owned(),
        register: None,
        is_alternate_only: false,
        probed_lps: vec![],
        exposed_lps: vec![],
    };
    assert!(matches!(
        GradeSession::with_side_tables(lattice.clone(), vec![], vec![dup_id]),
        Err(LatticeValidationError::InvalidSentenceAlternative { .. })
    ));

    let bare_particle = SentenceAlternative {
        id: RealizationId::new("salt_bad"),
        accepted_surfaces: vec!["を".to_owned()],
        slot_readings: vec!["を".to_owned()],
        canonical_display: "を".to_owned(),
        register: None,
        is_alternate_only: false,
        probed_lps: vec![],
        exposed_lps: vec![],
    };
    assert!(matches!(
        GradeSession::with_side_tables(lattice, vec![], vec![bare_particle]),
        Err(LatticeValidationError::InvalidSentenceAlternative { .. })
    ));
}

fn build_watashi_ocha_lattice() -> (RealizationLattice, Vec<SentenceAlternative>) {
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:watashi_ocha_nomu".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Plain,
            required_target_lps: vec![LpId::new("lp:lex.watashi.i")],
        },
        terminal_punctuation: "。".to_owned(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0_watashi"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("r_watashi_ha"),
                        accepted_surfaces: vec!["わたしは".to_owned(), "私は".to_owned()],
                        canonical_display: "わたしは".to_owned(),
                        register: None,
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![
                            LpId::new("lp:lex.watashi.i"),
                            LpId::new("lp:gram.wa.topic"),
                        ],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("r_haha_ha_nm"),
                        accepted_surfaces: vec!["ははは".to_owned(), "母は".to_owned()],
                        canonical_display: "ははは".to_owned(),
                        register: None,
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![],
                        exposed_lps: vec![],
                        is_contrast_near_miss: true,
                        contrast_failed_lps: vec![LpId::new("lp:lex.watashi.i")],
                        contrast_code: Some("wrong_subject".to_owned()),
                    },
                ],
            },
            SlotSpec {
                id: SlotId::new("s1_ocha"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r_ocha_wo"),
                    accepted_surfaces: vec!["おちゃを".to_owned(), "お茶を".to_owned()],
                    canonical_display: "おちゃを".to_owned(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![
                        LpId::new("lp:lex.ocha.tea"),
                        LpId::new("lp:gram.wo.direct-object"),
                    ],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("s2_nomu"),
                display_order: 2,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r_nomu"),
                    accepted_surfaces: vec!["のむ".to_owned(), "飲む".to_owned()],
                    canonical_display: "のむ".to_owned(),
                    register: Some(Register::Plain),
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex.nomu.drink")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("s0_watashi"),
                after: SlotId::new("s1_ocha"),
            },
            OrderingConstraint {
                before: SlotId::new("s1_ocha"),
                after: SlotId::new("s2_nomu"),
            },
        ],
        lp_bindings: vec![],
    };

    let alts = vec![SentenceAlternative {
        id: RealizationId::new("salt_ocha_wo_nomu"),
        accepted_surfaces: vec!["おちゃをのむ".to_owned(), "お茶を飲む".to_owned()],
        slot_readings: vec!["おちゃを".to_owned(), "のむ".to_owned()],
        canonical_display: "おちゃをのむ".to_owned(),
        register: Some(Register::Plain),
        is_alternate_only: true,
        probed_lps: vec![],
        exposed_lps: vec![
            LpId::new("lp:lex.ocha.tea"),
            LpId::new("lp:gram.wo.direct-object"),
            LpId::new("lp:lex.nomu.drink"),
        ],
    }];

    (lattice, alts)
}

#[test]
fn strict_subset_is_alternate_only_sentence_alt_beats_non_completing_multi_slot_fill() {
    let (lattice, alts) = build_watashi_ocha_lattice();

    // 1. Strict-subset `is_alternate_only` SentenceAlternative (`お茶を飲む` / `お茶を飲む。`)
    //    must complete with `AcceptedAlternateMeaning` and zero target LP credit, instead
    //    of being intercepted as a non-completing multi-slot `SLOT_FILLED` (`___おちゃをのむ`).
    for input in ["お茶を飲む", "お茶を飲む。", "おちゃをのむ"] {
        let mut s = GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
        let res = s.submit(input);
        assert_eq!(res.status, SessionStatus::Completed, "input={input:?}");
        assert!(
            matches!(
                res.outcome,
                TurnOutcome::Filled {
                    is_alternate_meaning: true,
                    completed_sentence: true,
                    ..
                }
            ),
            "input={input:?} outcome={:?}",
            res.outcome
        );
        assert!(
            res.feedback.iter().any(|fb| matches!(
                fb,
                FeedbackCode::AcceptedAlternateMeaning {
                    uncredited_target_lps,
                    ..
                } if uncredited_target_lps.contains(&LpId::new("lp:lex.watashi.i"))
            )),
            "input={input:?} feedback={:?}",
            res.feedback
        );
        assert_eq!(
            res.cumulative_evidence.get(&LpId::new("lp:lex.watashi.i")),
            Some(&EvidenceKind::Unobserved),
            "input={input:?}"
        );
    }

    // 2. Ordinary partial slot fill (`お茶を`) still returns `SLOT_FILLED` (InProgress).
    let mut s_part = GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    let r_part = s_part.submit("お茶を");
    assert_eq!(r_part.status, SessionStatus::InProgress);
    assert!(matches!(
        r_part.outcome,
        TurnOutcome::Filled {
            completed_sentence: false,
            is_alternate_meaning: false,
            ..
        }
    ));
    assert_eq!(r_part.learner_view.collapsed_partial, "___おちゃを___");
    assert!(r_part
        .feedback
        .iter()
        .any(|fb| matches!(fb, FeedbackCode::SlotFilled { .. })));

    // 3. Full canonical completion (`私はお茶を飲む`) still wins with FullOneShot + credit.
    let mut s_canon =
        GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    let r_canon = s_canon.submit("私はお茶を飲む");
    assert_eq!(r_canon.status, SessionStatus::Completed);
    assert_eq!(r_canon.metrics.credit_tier, CreditTier::FullOneShot);
    assert!(matches!(
        r_canon.outcome,
        TurnOutcome::Filled {
            is_alternate_meaning: false,
            completed_sentence: true,
            ..
        }
    ));
    assert_eq!(
        r_canon
            .cumulative_evidence
            .get(&LpId::new("lp:lex.watashi.i")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // 4. Multi-turn continuation: filling `私は` first, then `お茶を飲む` completes
    //    the canonical sentence (NOT hijacked by `is_alternate_only`).
    let mut s_cont = GradeSession::with_side_tables(lattice.clone(), vec![], alts.clone()).unwrap();
    assert_eq!(s_cont.submit("私は").status, SessionStatus::InProgress);
    let r_cont = s_cont.submit("お茶を飲む");
    assert_eq!(r_cont.status, SessionStatus::Completed);
    assert_eq!(r_cont.metrics.credit_tier, CreditTier::IterativePartial);
    assert!(matches!(
        r_cont.outcome,
        TurnOutcome::Filled {
            is_alternate_meaning: false,
            completed_sentence: true,
            ..
        }
    ));
    assert_eq!(
        r_cont
            .cumulative_evidence
            .get(&LpId::new("lp:lex.watashi.i")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // 5. Contrast near-miss (`母はお茶を飲む`) still rejects cleanly.
    let mut s_nm = GradeSession::with_side_tables(lattice, vec![], alts).unwrap();
    let r_nm = s_nm.submit("母はお茶を飲む");
    assert!(matches!(
        r_nm.outcome,
        TurnOutcome::RejectedContrastNearMiss { .. }
    ));
    assert_eq!(
        r_nm.cumulative_evidence.get(&LpId::new("lp:lex.watashi.i")),
        Some(&EvidenceKind::UnaidedError)
    );
}

#[test]
fn single_slot_verb_first_partial_fill_still_preserved_over_one_slot_alt() {
    // Matches `alt_lattice_acceptance.rs:325-336` (`友達は帰りました。` / `帰りました`):
    // 2-slot `[私は, 飲みます]` with 1-slot `is_alternate_only` SentenceAlternative `飲みます`
    // keeps `try_single_open_slot` ahead so verb-first incremental fills remain `InProgress`.
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:two_slot_single_verb_partial".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:lex.watashi.i")],
        },
        terminal_punctuation: "。".to_owned(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s0"),
                display_order: 0,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r0"),
                    accepted_surfaces: vec!["わたしは".to_owned(), "私は".to_owned()],
                    canonical_display: "わたしは".to_owned(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex.watashi.i")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("s1"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r1"),
                    accepted_surfaces: vec!["のみます".to_owned(), "飲みます".to_owned()],
                    canonical_display: "のみます".to_owned(),
                    register: Some(Register::Polite),
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex.nomu.drink")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("s0"),
            after: SlotId::new("s1"),
        }],
        lp_bindings: vec![],
    };
    let alts = vec![SentenceAlternative {
        id: RealizationId::new("salt_nomimasu"),
        accepted_surfaces: vec!["のみます".to_owned(), "飲みます".to_owned()],
        slot_readings: vec!["のみます".to_owned()],
        canonical_display: "のみます".to_owned(),
        register: Some(Register::Polite),
        is_alternate_only: true,
        probed_lps: vec![],
        exposed_lps: vec![LpId::new("lp:lex.nomu.drink")],
    }];

    let mut s = GradeSession::with_side_tables(lattice, vec![], alts).unwrap();
    let t1 = s.submit("飲みます");
    assert_eq!(t1.status, SessionStatus::InProgress);
    assert_eq!(t1.learner_view.collapsed_partial, "___のみます");
    let t2 = s.submit("私は");
    assert_eq!(t2.status, SessionStatus::Completed);
    assert_eq!(t2.metrics.credit_tier, CreditTier::IterativePartial);
    assert_eq!(
        t2.cumulative_evidence.get(&LpId::new("lp:lex.watashi.i")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
}

#[test]
fn d38_plus_d37_partial_host_allows_sentence_alternative_completion() {
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:d38_d37_interaction".to_owned(),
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
                realizations: vec![Realization {
                    id: RealizationId::new("r0"),
                    accepted_surfaces: vec!["いえに".to_owned(), "家に".to_owned()],
                    canonical_display: "いえに".to_owned(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:gram.ni.static-existence")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("s1_subj"),
                display_order: 1,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r1"),
                    accepted_surfaces: vec!["くすりが".to_owned(), "薬が".to_owned()],
                    canonical_display: "くすりが".to_owned(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex.kusuri.medicine")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
            },
            SlotSpec {
                id: SlotId::new("s2_pred_sfp"),
                display_order: 2,
                optional: false,
                placeholder: String::new(),
                requires_bound_host: true,
                realizations: vec![Realization {
                    id: RealizationId::new("r2"),
                    accepted_surfaces: vec!["あるよ".to_owned()],
                    canonical_display: "あるよ".to_owned(),
                    register: Some(Register::Casual),
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex.aru.exist")],
                    exposed_lps: vec![],
                    is_contrast_near_miss: false,
                    contrast_failed_lps: vec![],
                    contrast_code: None,
                }],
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
        lp_bindings: vec![],
    };
    let partials = vec![HostStemPartial {
        slot_id: SlotId::new("s2_pred_sfp"),
        host_surfaces: vec!["ある".to_owned()],
        host_display: "ある".to_owned(),
    }];
    let alts = vec![
        SentenceAlternative {
            id: RealizationId::new("salt_ie_ni_kusuri_ga_aru"),
            accepted_surfaces: vec!["いえにくすりがある".to_owned(), "家に薬がある".to_owned()],
            slot_readings: vec![
                "いえに".to_owned(),
                "くすりが".to_owned(),
                "ある".to_owned(),
            ],
            canonical_display: "いえにくすりがある".to_owned(),
            register: Some(Register::Casual),
            is_alternate_only: true,
            probed_lps: vec![],
            exposed_lps: vec![
                LpId::new("lp:gram.ni.static-existence"),
                LpId::new("lp:lex.kusuri.medicine"),
                LpId::new("lp:lex.aru.exist"),
            ],
        },
        SentenceAlternative {
            id: RealizationId::new("salt_kusuri_wa_ie_ni_nai"),
            accepted_surfaces: vec!["くすりはいえにない".to_owned(), "薬は家にない".to_owned()],
            slot_readings: vec![
                "くすりは".to_owned(),
                "いえに".to_owned(),
                "ない".to_owned(),
            ],
            canonical_display: "くすりはいえにない".to_owned(),
            register: Some(Register::Casual),
            is_alternate_only: true,
            probed_lps: vec![],
            exposed_lps: vec![],
        },
    ];

    // 1. Place `ある` -> `___ある___`, then type full SentenceAlternative `家に薬がある` -> completes cleanly!
    let mut s =
        GradeSession::with_side_tables(lattice.clone(), partials.clone(), alts.clone()).unwrap();
    let t1 = s.submit("ある");
    assert_eq!(t1.status, SessionStatus::InProgress);
    assert_eq!(t1.learner_view.collapsed_partial, "___ある___");
    assert!(!s.partial_hosts().is_empty());

    let t2 = s.submit("家に薬がある");
    assert_eq!(t2.status, SessionStatus::Completed);
    assert!(s.partial_hosts().is_empty());
    assert_eq!(t2.learner_view.collapsed_partial, "いえにくすりがある。");
    assert!(matches!(
        t2.outcome,
        TurnOutcome::Filled {
            is_alternate_meaning: true,
            completed_sentence: true,
            ..
        }
    ));

    // 2. Place `家に薬が`, then `ある` -> stays `いえにくすりがある___` (waiting for `よ`), NOT prematurely closed!
    let mut s_wait =
        GradeSession::with_side_tables(lattice.clone(), partials.clone(), alts.clone()).unwrap();
    assert_eq!(s_wait.submit("家に薬が").status, SessionStatus::InProgress);
    let w2 = s_wait.submit("ある");
    assert_eq!(w2.status, SessionStatus::InProgress);
    assert_eq!(w2.learner_view.collapsed_partial, "いえにくすりがある___");
    let w3 = s_wait.submit("よ");
    assert_eq!(w3.status, SessionStatus::Completed);
    assert_eq!(w3.learner_view.collapsed_partial, "いえにくすりがあるよ。");

    // 3. Incompatible SentenceAlternative (omits already-placed `ある`) does NOT ignore placed partial host.
    let mut s_mismatch = GradeSession::with_side_tables(lattice, partials, alts).unwrap();
    assert_eq!(s_mismatch.submit("ある").status, SessionStatus::InProgress);
    let bad = s_mismatch.submit("薬は家にない");
    assert_eq!(bad.status, SessionStatus::InProgress);
    assert!(matches!(bad.outcome, TurnOutcome::Unrecognized { .. }));
}
