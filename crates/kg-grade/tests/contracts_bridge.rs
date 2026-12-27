//! Contract unification and fail-closed bridge tests for `kg-grade <-> kg-contracts` (`R6-LAT-22`).
//!
//! Runs under both `--all-features` and `--no-default-features`.
//! SYMBOLIC_FIXTURE: Technical fixtures only (0 rubric points; zero learner-facing prose).

use std::any::TypeId;
use std::collections::BTreeMap;

use kg_contracts::{
    ContractError, EvidenceKind as ContractEvidenceKind, EvidenceRecord, FixtureKind,
    LpId as ContractLpId, NoOpReason, RegisterFormality, RejectReason,
};
use kg_grade::{
    evidence_map_to_contract_records, EvidenceKind, GradeSession, LpId, Realization, RealizationId,
    RealizationLattice, Register, RegisterPolicy, SessionStatus, SlotId, SlotSpec, TurnOutcome,
};

fn realization(
    id: &str,
    surface: &str,
    register: Option<Register>,
    probed_lps: &[&str],
) -> Realization {
    Realization {
        id: RealizationId::new(id),
        accepted_surfaces: vec![surface.to_string()],
        canonical_display: surface.to_uppercase(),
        register,
        branch_constraints: BTreeMap::new(),
        is_alternate_only: false,
        probed_lps: probed_lps.iter().map(|s| LpId::new(*s)).collect(),
        exposed_lps: Vec::new(),
        is_contrast_near_miss: false,
        contrast_failed_lps: Vec::new(),
        contrast_code: None,
    }
}

fn sample_symbolic_lattice(is_symbolic: bool) -> RealizationLattice {
    let mut miss = realization("r_b_miss", "tok_b_miss", None, &[]);
    miss.is_contrast_near_miss = true;
    miss.contrast_failed_lps = vec![LpId::new("sym.lp.b_contrast")];
    miss.contrast_code = Some("CONTRAST_SYM_B".to_string());

    RealizationLattice {
        lattice_id: "sym.lattice.bridge_01".to_string(),
        is_symbolic_fixture: is_symbolic,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("sym.lp.reg_polite")],
        },
        terminal_punctuation: String::new(),
        slots: vec![
            SlotSpec {
                id: SlotId::new("s_a"),
                display_order: 0,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![
                    realization(
                        "r_a_pol",
                        "tok_a_pol",
                        Some(Register::Polite),
                        &["sym.lp.a", "sym.lp.reg_polite"],
                    ),
                    realization(
                        "r_a_cas",
                        "tok_a_cas",
                        Some(Register::Casual),
                        &["sym.lp.a"],
                    ),
                ],
            },
            SlotSpec {
                id: SlotId::new("s_b"),
                display_order: 1,
                optional: false,
                placeholder: "__".to_string(),
                requires_bound_host: false,
                realizations: vec![realization("r_b_ok", "tok_b_ok", None, &["sym.lp.b"]), miss],
            },
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    }
}

#[test]
fn evidence_kind_is_identical_reexport_of_kg_contracts() {
    assert_eq!(
        TypeId::of::<EvidenceKind>(),
        TypeId::of::<ContractEvidenceKind>()
    );

    let expected = [
        (EvidenceKind::UnaidedCorrect, "\"unaided_correct\"", true),
        (EvidenceKind::UnaidedError, "\"unaided_error\"", true),
        (EvidenceKind::AssistedOrHint, "\"assisted_or_hint\"", false),
        (EvidenceKind::ExposedOnly, "\"exposed_only\"", false),
        (EvidenceKind::Unobserved, "\"unobserved\"", false),
        (
            EvidenceKind::AbstainUnseenAlt,
            "\"abstain_unseen_alt\"",
            false,
        ),
    ];

    assert_eq!(
        expected.iter().map(|(k, _, _)| *k).collect::<Vec<_>>(),
        ContractEvidenceKind::ALL.to_vec()
    );

    for (kind, wire, updates_srs) in expected {
        assert_eq!(kind.updates_srs(), updates_srs);
        assert_eq!(kind.is_unaided(), updates_srs);
        assert!(!kind.can_be_erased_by_retry());
        let encoded = serde_json::to_string(&kind).expect("serialize EvidenceKind");
        assert_eq!(encoded, wire);
        let decoded: ContractEvidenceKind =
            serde_json::from_str(&encoded).expect("deserialize ContractEvidenceKind");
        assert_eq!(decoded, kind);
    }
}

#[test]
fn lp_id_roundtrip_and_fail_closed_validation() {
    for raw in ["sym.lp.n5.01", "lp:lex:tok_a", "01J00000000000000000000000"] {
        let local = LpId::new(raw);
        let contract_ref = ContractLpId::try_from(&local).expect("valid &LpId");
        let contract_owned = ContractLpId::try_from(local.clone()).expect("valid LpId");
        assert_eq!(contract_ref, contract_owned);
        assert_eq!(local.to_contract().unwrap(), contract_ref);
        assert_eq!(local, contract_ref);
        assert_eq!(contract_ref, local);

        let back_ref = LpId::from(&contract_ref);
        let back_owned = LpId::from(contract_owned);
        assert_eq!(back_ref, local);
        assert_eq!(back_owned, local);
        assert_eq!(LpId::from_contract(&contract_ref), local);
        assert_eq!(local.is_symbolic_prefix(), raw.starts_with("sym."));
    }

    assert!(matches!(
        ContractLpId::try_from(&LpId::new("")),
        Err(ContractError::EmptyField { field: "lp_id" })
    ));
    for padded in [" ", "\t", " sym.lp.01", "sym.lp.01 ", "\nsym.lp.01"] {
        assert!(
            matches!(
                ContractLpId::try_from(&LpId::new(padded)),
                Err(ContractError::InvalidFormat { field: "lp_id", .. })
            ),
            "expected InvalidFormat for {padded:?}"
        );
    }
}

#[test]
fn register_roundtrip_and_plain_fails_closed() {
    let pairs = [
        (Register::Casual, RegisterFormality::Casual),
        (Register::Polite, RegisterFormality::Polite),
        (Register::Formal, RegisterFormality::Formal),
        (Register::Written, RegisterFormality::Written),
        (Register::Kenjougo, RegisterFormality::Kenjougo),
        (Register::Sonkeigo, RegisterFormality::Sonkeigo),
    ];

    for (local, contract) in pairs {
        assert_eq!(Register::from(contract), local);
        assert_eq!(Register::from_contract(contract), local);
        assert_eq!(RegisterFormality::try_from(local).unwrap(), contract);
        assert_eq!(local.to_contract().unwrap(), contract);
        assert_eq!(local, contract);
        assert_eq!(contract, local);
        assert_ne!(Register::Plain, contract);
        assert_ne!(contract, Register::Plain);
    }

    assert!(matches!(
        RegisterFormality::try_from(Register::Plain),
        Err(ContractError::InvalidFormat {
            field: "register",
            ..
        })
    ));
    assert!(Register::Plain.to_contract().is_err());
}

#[test]
fn fixture_kind_matches_symbolic_flag() {
    assert_eq!(
        sample_symbolic_lattice(true).fixture_kind(),
        FixtureKind::SymbolicFixture
    );
    assert!(!sample_symbolic_lattice(true)
        .fixture_kind()
        .rubric_points_eligible());
    assert_eq!(
        sample_symbolic_lattice(false).fixture_kind(),
        FixtureKind::Production
    );
}

#[test]
fn turn_outcome_contract_bridges_fail_closed() {
    let reg_mismatch = TurnOutcome::RejectedRegisterMismatch {
        slot_id: SlotId::new("s_a"),
        required: Register::Polite,
        actual: Register::Casual,
        failed_lps: vec![LpId::new("sym.lp.reg_polite")],
    };
    assert_eq!(
        RejectReason::try_from(&reg_mismatch).unwrap(),
        RejectReason::RegisterMismatch
    );
    assert!(NoOpReason::try_from(&reg_mismatch).is_err());

    let reg_branch_conflict = TurnOutcome::RejectedBranchConflict {
        slot_id: SlotId::new("s_a"),
        branch_key: "register".to_string(),
        locked_value: "polite".to_string(),
        attempted_value: "plain".to_string(),
    };
    assert_eq!(
        RejectReason::try_from(&reg_branch_conflict).unwrap(),
        RejectReason::RegisterMismatch
    );

    let other_branch_conflict = TurnOutcome::RejectedBranchConflict {
        slot_id: SlotId::new("s_a"),
        branch_key: "aspect".to_string(),
        locked_value: "a".to_string(),
        attempted_value: "b".to_string(),
    };
    assert!(RejectReason::try_from(&other_branch_conflict).is_err());

    let lone = TurnOutcome::RejectedLoneFragment {
        fragment: "を".to_string(),
    };
    assert_eq!(
        RejectReason::try_from(&lone).unwrap(),
        RejectReason::LoneFragment
    );

    let unrecognized = TurnOutcome::Unrecognized {
        normalized_input: "tok_unknown".to_string(),
    };
    assert_eq!(
        RejectReason::try_from(&unrecognized).unwrap(),
        RejectReason::UnmatchedToken
    );

    let contrast = TurnOutcome::RejectedContrastNearMiss {
        slot_id: SlotId::new("s_b"),
        failed_lps: vec![LpId::new("sym.lp.b_contrast")],
    };
    assert!(RejectReason::try_from(&contrast).is_err());

    let ordering = TurnOutcome::RejectedOrderingViolation {
        before: SlotId::new("s_a"),
        after: SlotId::new("s_b"),
    };
    assert!(RejectReason::try_from(&ordering).is_err());

    let already = TurnOutcome::AlreadyFilledNoOp {
        slot_id: SlotId::new("s_a"),
    };
    assert_eq!(
        NoOpReason::try_from(&already).unwrap(),
        NoOpReason::AlreadyFilled
    );
    assert!(RejectReason::try_from(&already).is_err());

    assert_eq!(
        NoOpReason::try_from(&TurnOutcome::EmptyInputNoOp).unwrap(),
        NoOpReason::EmptyInput
    );
    assert_eq!(
        NoOpReason::try_from(&TurnOutcome::SessionAlreadyFinalized {
            status: SessionStatus::Completed,
        })
        .unwrap(),
        NoOpReason::AlreadyCompleted
    );

    let filled = TurnOutcome::Filled {
        filled_slots: vec![SlotId::new("s_a")],
        is_alternate_meaning: false,
        repaired_after_error: false,
        completed_sentence: false,
    };
    assert!(RejectReason::try_from(&filled).is_err());
    assert!(NoOpReason::try_from(&filled).is_err());
}

#[test]
fn evidence_records_conversion_is_deterministic_and_fail_closed() {
    let mut map = BTreeMap::new();
    map.insert(LpId::new("sym.lp.z"), EvidenceKind::Unobserved);
    map.insert(LpId::new("sym.lp.a"), EvidenceKind::UnaidedCorrect);

    let records = evidence_map_to_contract_records(&map, Some(&SlotId::new("s_a")), 420)
        .expect("valid records");
    assert_eq!(
        records,
        vec![
            EvidenceRecord {
                lp_id: ContractLpId::new("sym.lp.a").unwrap(),
                kind: EvidenceKind::UnaidedCorrect,
                slot_id: Some("s_a".to_string()),
                tick_ms: 420,
            },
            EvidenceRecord {
                lp_id: ContractLpId::new("sym.lp.z").unwrap(),
                kind: EvidenceKind::Unobserved,
                slot_id: Some("s_a".to_string()),
                tick_ms: 420,
            },
        ]
    );

    map.insert(LpId::new(" sym.lp.bad"), EvidenceKind::UnaidedError);
    assert!(evidence_map_to_contract_records(&map, None, 420).is_err());

    let mut session = GradeSession::new(sample_symbolic_lattice(true)).unwrap();
    let res = session.submit("tok_a_pol");
    let turn_records = res.turn_evidence_records(100).unwrap();
    assert_eq!(turn_records.len(), 2);
    assert_eq!(res.cumulative_evidence_records(100).unwrap(), turn_records);
    assert_eq!(session.evidence_records(100).unwrap(), turn_records);
}

#[test]
fn replay_slot_fills_matches_submit_and_fails_closed() {
    let lattice = sample_symbolic_lattice(true);
    let mut live = GradeSession::new(lattice.clone()).unwrap();
    let live_res = live.submit("tok_a_pol tok_b_ok");

    let mut replayed = GradeSession::new(lattice.clone()).unwrap();
    assert!(replayed.replay_slot_fills(&[]).is_err());
    assert!(replayed
        .replay_slot_fills(&[(SlotId::new("missing"), RealizationId::new("r_a_pol"))])
        .is_err());
    assert!(replayed
        .replay_slot_fills(&[(SlotId::new("s_a"), RealizationId::new("missing"))])
        .is_err());
    assert!(replayed
        .replay_slot_fills(&[(SlotId::new("s_b"), RealizationId::new("r_b_miss"))])
        .is_err());
    assert!(replayed
        .replay_slot_fills(&[(SlotId::new("s_a"), RealizationId::new("r_a_cas"))])
        .is_err());
    assert!(replayed
        .replay_slot_fills(&[
            (SlotId::new("s_a"), RealizationId::new("r_a_pol")),
            (SlotId::new("s_a"), RealizationId::new("r_a_pol")),
        ])
        .is_err());

    let replay_res = replayed
        .replay_slot_fills(&[
            (SlotId::new("s_a"), RealizationId::new("r_a_pol")),
            (SlotId::new("s_b"), RealizationId::new("r_b_ok")),
        ])
        .expect("valid replay");
    assert_eq!(replay_res.status, live_res.status);
    assert_eq!(replay_res.cumulative_evidence, live_res.cumulative_evidence);
    assert_eq!(replay_res.locked_branches, live_res.locked_branches);
    assert_eq!(replay_res.metrics, live_res.metrics);
    assert!(replayed
        .replay_slot_fills(&[(SlotId::new("s_a"), RealizationId::new("r_a_pol"))])
        .is_err());
}

#[cfg(feature = "serde")]
#[test]
fn serde_wire_parity_between_kg_grade_and_kg_contracts() {
    let pairs = [
        (Register::Casual, RegisterFormality::Casual),
        (Register::Polite, RegisterFormality::Polite),
        (Register::Formal, RegisterFormality::Formal),
        (Register::Written, RegisterFormality::Written),
        (Register::Kenjougo, RegisterFormality::Kenjougo),
        (Register::Sonkeigo, RegisterFormality::Sonkeigo),
    ];
    for (local, contract) in pairs {
        let local_json = serde_json::to_string(&local).unwrap();
        let contract_json = serde_json::to_string(&contract).unwrap();
        assert_eq!(local_json, contract_json);
    }

    let local_id = LpId::new("sym.lp.wire.01");
    let contract_id = ContractLpId::new("sym.lp.wire.01").unwrap();
    assert_eq!(
        serde_json::to_string(&local_id).unwrap(),
        serde_json::to_string(&contract_id).unwrap()
    );
}
