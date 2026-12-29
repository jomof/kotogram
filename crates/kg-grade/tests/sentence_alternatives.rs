#![forbid(unsafe_code)]

use std::collections::BTreeMap;

#[cfg(any(feature = "wasm", target_arch = "wasm32"))]
use kg_grade::wasm::WasmGradeSession;
use kg_grade::{
    diff_attempt_against_lattice_with_alts, CreditTier, EvidenceKind, FeedbackCode, GradeSession,
    LatticeValidationError, LpId, OrderingConstraint, Realization, RealizationId,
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
