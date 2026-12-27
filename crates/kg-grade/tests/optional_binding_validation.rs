//! Regression tests for `LatticeValidationError::OptionalSlotInLpBinding`.
//!
//! Runs under both `--all-features` and `--no-default-features`.
//! SYMBOLIC_FIXTURE: Technical fixtures only (0 rubric points; zero learner-facing prose).

use std::collections::BTreeMap;

use kg_grade::{
    EvidenceKind, GradeSession, LatticeValidationError, LpId, LpSpanBinding, Realization,
    RealizationId, RealizationLattice, RegisterPolicy, SessionStatus, SlotId, SlotSpec,
};

fn symbolic_slot(id: &str, display_order: usize, optional: bool, surface: &str) -> SlotSpec {
    SlotSpec {
        id: SlotId::new(id),
        display_order,
        optional,
        placeholder: "__".to_string(),
        requires_bound_host: false,
        realizations: vec![Realization {
            id: RealizationId::new(format!("r_{id}")),
            accepted_surfaces: vec![surface.to_string()],
            canonical_display: surface.to_string(),
            register: None,
            branch_constraints: BTreeMap::new(),
            is_alternate_only: false,
            probed_lps: Vec::new(),
            exposed_lps: Vec::new(),
            is_contrast_near_miss: false,
            contrast_failed_lps: Vec::new(),
            contrast_code: None,
        }],
    }
}

fn four_slot_binding_lattice(s2_optional: bool) -> RealizationLattice {
    RealizationLattice {
        lattice_id: "sym.lat.optional_binding".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots: vec![
            symbolic_slot("s0", 0, false, "tok_a"),
            symbolic_slot("s1", 1, false, "tok_b"),
            symbolic_slot("s2", 2, s2_optional, "tok_c"),
            symbolic_slot("s3", 3, false, "tok_d"),
        ],
        ordering: Vec::new(),
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("sym.lp.contrastive"),
            required_slots: vec![SlotId::new("s0"), SlotId::new("s2")],
            required_branch: BTreeMap::new(),
        }],
    }
}

#[test]
fn rejects_optional_slot_in_lp_binding_required_slots() {
    let lattice = four_slot_binding_lattice(true);
    let expected = LatticeValidationError::OptionalSlotInLpBinding {
        lp_id: LpId::new("sym.lp.contrastive"),
        slot_id: SlotId::new("s2"),
    };

    assert_eq!(lattice.validate(), Err(expected.clone()));
    assert_eq!(GradeSession::new(lattice).unwrap_err(), expected);
}

#[test]
fn rejects_single_optional_slot_in_lp_binding() {
    let lattice = RealizationLattice {
        lattice_id: "sym.lat.single_opt_binding".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots: vec![
            symbolic_slot("req", 0, false, "tok_req"),
            symbolic_slot("opt", 1, true, "tok_opt"),
        ],
        ordering: Vec::new(),
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("sym.lp.single_opt"),
            required_slots: vec![SlotId::new("opt")],
            required_branch: BTreeMap::new(),
        }],
    };

    assert_eq!(
        lattice.validate(),
        Err(LatticeValidationError::OptionalSlotInLpBinding {
            lp_id: LpId::new("sym.lp.single_opt"),
            slot_id: SlotId::new("opt"),
        })
    );
}

#[test]
fn rejects_optional_slot_in_later_lp_binding() {
    let lattice = RealizationLattice {
        lattice_id: "sym.lat.multi_binding".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots: vec![
            symbolic_slot("s0", 0, false, "tok_a"),
            symbolic_slot("s1", 1, false, "tok_b"),
            symbolic_slot("s_opt", 2, true, "tok_opt"),
        ],
        ordering: Vec::new(),
        lp_bindings: vec![
            LpSpanBinding {
                lp_id: LpId::new("sym.lp.valid"),
                required_slots: vec![SlotId::new("s0"), SlotId::new("s1")],
                required_branch: BTreeMap::new(),
            },
            LpSpanBinding {
                lp_id: LpId::new("sym.lp.invalid"),
                required_slots: vec![SlotId::new("s0"), SlotId::new("s_opt")],
                required_branch: BTreeMap::new(),
            },
        ],
    };

    assert_eq!(
        lattice.validate(),
        Err(LatticeValidationError::OptionalSlotInLpBinding {
            lp_id: LpId::new("sym.lp.invalid"),
            slot_id: SlotId::new("s_opt"),
        })
    );
}

#[test]
fn preserves_unknown_slot_vs_optional_slot_scan_order() {
    let mut unknown_first = four_slot_binding_lattice(true);
    unknown_first.lp_bindings[0].required_slots = vec![SlotId::new("missing"), SlotId::new("s2")];
    assert_eq!(
        unknown_first.validate(),
        Err(LatticeValidationError::UnknownSlotInLpBinding {
            lp_id: LpId::new("sym.lp.contrastive"),
            slot_id: SlotId::new("missing"),
        })
    );

    let mut optional_first = four_slot_binding_lattice(true);
    optional_first.lp_bindings[0].required_slots = vec![SlotId::new("s2"), SlotId::new("missing")];
    assert_eq!(
        optional_first.validate(),
        Err(LatticeValidationError::OptionalSlotInLpBinding {
            lp_id: LpId::new("sym.lp.contrastive"),
            slot_id: SlotId::new("s2"),
        })
    );
}

#[test]
fn accepts_optional_slot_not_in_lp_binding_required_slots() {
    let lattice = RealizationLattice {
        lattice_id: "sym.lat.unbound_optional".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots: vec![
            symbolic_slot("s_opt", 0, true, "tok_opt"),
            symbolic_slot("s0", 1, false, "tok_a"),
            symbolic_slot("s1", 2, false, "tok_b"),
        ],
        ordering: Vec::new(),
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("sym.lp.bound"),
            required_slots: vec![SlotId::new("s0"), SlotId::new("s1")],
            required_branch: BTreeMap::new(),
        }],
    };

    assert_eq!(lattice.validate(), Ok(()));

    let mut session = GradeSession::new(lattice).expect("unbound optional slot is valid");
    let t1 = session.submit("tok_b");
    assert_eq!(t1.status, SessionStatus::InProgress);
    let t2 = session.submit("tok_a");
    assert_eq!(t2.status, SessionStatus::Completed);
    assert_eq!(
        session.evidence().get(&LpId::new("sym.lp.bound")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
}

#[test]
fn accepts_non_optional_slots_in_lp_binding_required_slots() {
    let lattice = four_slot_binding_lattice(false);
    assert_eq!(lattice.validate(), Ok(()));

    let mut session = GradeSession::new(lattice).expect("non-optional bound slots are valid");
    assert_eq!(session.submit("tok_d").status, SessionStatus::InProgress);
    assert_eq!(session.submit("tok_b").status, SessionStatus::InProgress);
    assert_eq!(session.submit("tok_a").status, SessionStatus::InProgress);
    let final_turn = session.submit("tok_c");
    assert_eq!(final_turn.status, SessionStatus::Completed);
    assert_eq!(
        session.evidence().get(&LpId::new("sym.lp.contrastive")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
}

#[cfg(feature = "serde")]
#[test]
fn optional_slot_in_lp_binding_error_serde_roundtrip() {
    let err = LatticeValidationError::OptionalSlotInLpBinding {
        lp_id: LpId::new("sym.lp.contrastive"),
        slot_id: SlotId::new("s2"),
    };
    let encoded = serde_json::to_string(&err).expect("serialize LatticeValidationError");
    let decoded: LatticeValidationError =
        serde_json::from_str(&encoded).expect("deserialize LatticeValidationError");
    assert_eq!(decoded, err);
}
