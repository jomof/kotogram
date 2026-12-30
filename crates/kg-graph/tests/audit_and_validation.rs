//! Integration tests covering `R5-AU-22` cross-reference/lineage validation,
//! `kg-contracts` type alignment, and the `R5-AU-21` library audit report emitter.
//!
//! Kept separate from `fault_injection.rs` so the frozen `R5-AU-01..20` test file
//! retains its pinned SHA-256 digest in `frozen-subgates.json`.
//! All fixtures contain strictly opaque symbolic tokens (zero learner-facing prose).

use kg_contracts::{
    ActiveCap, AuditTarget, ContentDigest, EvidenceBundle, FixtureKind, HardCapKind, LoadedBundle,
    SubgateEvidence, SubgateId, evaluate_evidence_bundles, sha256_hex,
};
use kg_graph::*;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};

const UNRATIFIED_ED: &str = "unratified-sym-0";
const RATIFIED_ED: &str = "v1.1.0";
const SAMPLE_DIGEST: &str =
    "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn set_lp(items: &[&str]) -> BTreeSet<LpId> {
    items.iter().map(|s| LpId::from(*s)).collect()
}

fn approved_intro(tag: &str) -> IntroSpec {
    IntroSpec {
        status: IntroStatus::Approved,
        intro_id: Some(format!("intro:{tag}")),
        content_ref: Some(format!("fixture://symbolic/{tag}")),
        author_model_family: Some(AuthorModelFamily::ClaudeOpus),
        author_id: Some("sym-author".to_owned()),
        reviewer_id: Some("sym-reviewer".to_owned()),
        distinct_intro_prompt_id: None,
    }
}

fn make_node(
    id: &str,
    edition: &str,
    domain: LpDomain,
    band: Band,
    origin: FixtureOrigin,
) -> LpNode {
    LpNode {
        id: LpId::from(id),
        slug: id.replace([':', '.'], "-"),
        edition: EditionId::from(edition),
        domain,
        kind: match domain {
            LpDomain::Grammar => LpKind::Grammar,
            LpDomain::Vocab => LpKind::LexemeSense,
        },
        band,
        is_tail: false,
        root: None,
        allow_as_temp_scaffold: false,
        fixture_origin: origin,
        morphology_refs: Vec::new(),
        production_contrast: ProductionContrast {
            contrast_axis: ContrastAxis::Syntactic,
            target_choice_tag: format!("target_{id}"),
            default_or_distractor_tags: vec!["distractor_0".to_owned()],
            falsifiable_criterion: "sym_criterion".to_owned(),
        },
        prereqs: Vec::new(),
        soft_sequence: Vec::new(),
        co_practice: Vec::new(),
        confusables: Vec::new(),
        register_profile: RegisterProfile::default(),
        utility: UtilityEstimate {
            point: 0.5,
            lower: 0.4,
            upper: 0.6,
            confidence: 0.9,
            blend_tag: "symbolic_prior".to_owned(),
            provenance: Vec::new(),
        },
        evidence_rules: EvidenceRules {
            required_spans: vec![SpanRequirement {
                role: "target".to_owned(),
                span_kind: SpanKind::Continuous,
                host_required: false,
                attachment_constraint: None,
            }],
            discontinuous_groups: Vec::new(),
            lone_fragment_guard: false,
            register_branch_lock: false,
            accepts_unseen_alt_abstain: true,
            allowed_evidence_outcomes: [EvidenceKind::UnaidedCorrect].into_iter().collect(),
        },
        intro_spec: approved_intro(id),
        lineage: Lineage::created(),
        source_provenance: None,
    }
}

fn sym_node(id: &str, domain: LpDomain, band: Band) -> LpNode {
    make_node(
        id,
        UNRATIFIED_ED,
        domain,
        band,
        FixtureOrigin::SymbolicFixture,
    )
}

fn bundle(bid: &str, req: &[&str]) -> PrereqBundle {
    PrereqBundle {
        bundle_id: bid.to_owned(),
        required: set_lp(req),
        rationale_tag: None,
    }
}

fn add_prompt(g: &mut LpGraph, pid: &str, target: &str, req: &[&str]) {
    g.prompts.insert(
        PromptId::from(pid),
        PromptRecord {
            id: PromptId::from(pid),
            target_lp: LpId::from(target),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: false,
            required_support: set_lp(req),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );
}

fn sym_graph_with_root() -> LpGraph {
    let mut g = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r = sym_node("lp:sym:r0", LpDomain::Grammar, Band::N5);
    r.root = Some(RootKind::AtomicUtterance);
    g.nodes.insert(r.id.clone(), r);
    add_prompt(&mut g, "p:r0", "lp:sym:r0", &[]);
    g
}

fn ratified_pair_graph() -> LpGraph {
    let mut g = LpGraph::new(RATIFIED_ED, FixtureOrigin::EditionContent);
    g.edition_digest = Some(SAMPLE_DIGEST.to_owned());

    let mut r = make_node(
        "lp:01testroot0000000000000000",
        RATIFIED_ED,
        LpDomain::Grammar,
        Band::N5,
        FixtureOrigin::EditionContent,
    );
    r.root = Some(RootKind::AtomicUtterance);
    g.nodes.insert(r.id.clone(), r);
    add_prompt(&mut g, "p:root", "lp:01testroot0000000000000000", &[]);

    let mut v = make_node(
        "lp:01testvocab000000000000000",
        RATIFIED_ED,
        LpDomain::Vocab,
        Band::N4,
        FixtureOrigin::EditionContent,
    );
    v.prereqs
        .push(bundle("b1", &["lp:01testroot0000000000000000"]));
    g.nodes.insert(v.id.clone(), v);
    add_prompt(
        &mut g,
        "p:vocab",
        "lp:01testvocab000000000000000",
        &["lp:01testroot0000000000000000"],
    );
    g
}

#[test]
fn valid_advisory_links_confusables_and_lineage_pass_teachability() {
    let mut g = sym_graph_with_root();

    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N4);
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    a.soft_sequence.push(SoftSequenceHint {
        target: LpId::from("lp:sym:b"),
        weight: 0.4,
        reason_tag: "pair_order".to_owned(),
    });
    a.co_practice.push(CoPracticeLink {
        partner: LpId::from("lp:sym:b"),
        mode: CoPracticeMode::InterleaveContrast,
        weight: 0.8,
    });
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:b"),
        relation: ConfusableRelation::NearSynonym,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.7,
        disambiguation_axis: "scope".to_owned(),
    });
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:r0"),
        relation: ConfusableRelation::L1Transfer,
        direction: ConfusableDirection::Unidirectional,
        interference_weight: 0.3,
        disambiguation_axis: "transfer".to_owned(),
    });
    a.lineage = Lineage {
        origin: LineageOrigin::SplitFrom,
        parents: vec![LpId::from("lp:sym:r0")],
        status: LineageStatus::Active,
        superseded_by: Vec::new(),
        retired_reason: None,
        review_ticket: Some("rev-1".to_owned()),
    };

    let mut b = sym_node("lp:sym:b", LpDomain::Vocab, Band::N4);
    b.prereqs.push(bundle("r", &["lp:sym:r0"]));
    b.soft_sequence.push(SoftSequenceHint {
        target: LpId::from("lp:sym:a"),
        weight: 1.0,
        reason_tag: "advisory_cycle_allowed".to_owned(),
    });
    b.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:a"),
        relation: ConfusableRelation::NearSynonym,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.6,
        disambiguation_axis: "scope".to_owned(),
    });
    b.lineage = Lineage {
        origin: LineageOrigin::DerivedLegacy,
        parents: Vec::new(),
        status: LineageStatus::MergedInto,
        superseded_by: vec![LpId::from("lp:sym:a")],
        retired_reason: Some("merged_duplicate".to_owned()),
        review_ticket: None,
    };

    let mut c = sym_node("lp:sym:c", LpDomain::Grammar, Band::N3);
    c.prereqs.push(bundle("r", &["lp:sym:r0"]));
    c.lineage = Lineage {
        origin: LineageOrigin::MergedFrom,
        parents: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
        status: LineageStatus::Retired,
        superseded_by: Vec::new(),
        retired_reason: Some("out_of_scope".to_owned()),
        review_ticket: None,
    };

    g.nodes.insert(a.id.clone(), a);
    g.nodes.insert(b.id.clone(), b);
    g.nodes.insert(c.id.clone(), c);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"]);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:r0"]);
    add_prompt(&mut g, "p:c", "lp:sym:c", &["lp:sym:r0"]);

    let cfg = SolveConfig::default();
    let rep = solve_teachability(&g, &cfg);
    assert!(rep.teachable, "unexpected blockers: {:?}", rep.blockers);
    assert!(rep.blockers.is_empty());
    verify_witness(&g, rep.witness.as_ref().unwrap(), &cfg).unwrap();
}

#[test]
fn dangling_soft_sequence_co_practice_confusables_and_lineage_rejected() {
    let mut g = sym_graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N4);
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    a.soft_sequence.push(SoftSequenceHint {
        target: LpId::from("lp:sym:ghost_soft"),
        weight: 0.5,
        reason_tag: "hint".to_owned(),
    });
    a.co_practice.push(CoPracticeLink {
        partner: LpId::from("lp:sym:ghost_cop"),
        mode: CoPracticeMode::PairedDrill,
        weight: 0.5,
    });
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:ghost_conf"),
        relation: ConfusableRelation::Homophone,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.5,
        disambiguation_axis: "pitch".to_owned(),
    });
    a.lineage = Lineage {
        origin: LineageOrigin::SplitFrom,
        parents: vec![LpId::from("lp:sym:ghost_parent")],
        status: LineageStatus::MergedInto,
        superseded_by: vec![LpId::from("lp:sym:ghost_next")],
        retired_reason: Some("replaced".to_owned()),
        review_ticket: None,
    };
    g.nodes.insert(a.id.clone(), a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert!(rep.witness.is_none());
    assert_eq!(rep.summary.unscaffolded_lps, 2);

    for (field, target_id) in [
        ("soft_sequence.target", "lp:sym:ghost_soft"),
        ("co_practice.partner", "lp:sym:ghost_cop"),
        ("confusables.target", "lp:sym:ghost_conf"),
        ("lineage.parents", "lp:sym:ghost_parent"),
        ("lineage.superseded_by", "lp:sym:ghost_next"),
    ] {
        assert!(
            rep.blockers.contains(&Blocker::MissingReference {
                source: "lp:sym:a".to_owned(),
                field: field.to_owned(),
                target_id: target_id.to_owned(),
            }),
            "missing expected MissingReference for {field}: {:?}",
            rep.blockers
        );
    }
}

#[test]
fn self_references_invalid_weights_and_confusable_defects_rejected() {
    let mut g = sym_graph_with_root();

    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N4);
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    a.soft_sequence.push(SoftSequenceHint {
        target: LpId::from("lp:sym:a"),
        weight: 0.0,
        reason_tag: "self".to_owned(),
    });
    a.soft_sequence.push(SoftSequenceHint {
        target: LpId::from("lp:sym:r0"),
        weight: f64::NAN,
        reason_tag: "nan".to_owned(),
    });
    a.co_practice.push(CoPracticeLink {
        partner: LpId::from("lp:sym:a"),
        mode: CoPracticeMode::CompositionalChain,
        weight: 1.5,
    });
    a.co_practice.push(CoPracticeLink {
        partner: LpId::from("lp:sym:r0"),
        mode: CoPracticeMode::PairedDrill,
        weight: -0.1,
    });
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:a"),
        relation: ConfusableRelation::FalseFriend,
        direction: ConfusableDirection::Symmetric,
        interference_weight: f64::INFINITY,
        disambiguation_axis: "   ".to_owned(),
    });
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:b"),
        relation: ConfusableRelation::ParticleRoleOverlap,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.5,
        disambiguation_axis: "role".to_owned(),
    });
    a.lineage = Lineage {
        origin: LineageOrigin::SplitFrom,
        parents: vec![LpId::from("lp:sym:a")],
        status: LineageStatus::MergedInto,
        superseded_by: vec![LpId::from("lp:sym:a")],
        retired_reason: Some("self".to_owned()),
        review_ticket: None,
    };

    let mut b = sym_node("lp:sym:b", LpDomain::Vocab, Band::N4);
    b.prereqs.push(bundle("r", &["lp:sym:r0"]));
    b.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:a"),
        relation: ConfusableRelation::Homophone,
        direction: ConfusableDirection::Unidirectional,
        interference_weight: 0.5,
        disambiguation_axis: "role".to_owned(),
    });

    g.nodes.insert(a.id.clone(), a);
    g.nodes.insert(b.id.clone(), b);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"]);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:r0"]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    let lp_a = LpId::from("lp:sym:a");
    let lp_b = LpId::from("lp:sym:b");
    let lp_r0 = LpId::from("lp:sym:r0");

    for field in [
        "soft_sequence.target",
        "co_practice.partner",
        "confusables.target",
        "lineage.parents",
        "lineage.superseded_by",
    ] {
        assert!(
            rep.blockers.contains(&Blocker::SelfReferenceLink {
                lp: lp_a.clone(),
                field: field.to_owned(),
            }),
            "missing SelfReferenceLink for {field}: {:?}",
            rep.blockers
        );
    }
    for (field, target) in [
        ("soft_sequence.weight", &lp_a),
        ("soft_sequence.weight", &lp_r0),
        ("co_practice.weight", &lp_a),
        ("co_practice.weight", &lp_r0),
        ("confusables.interference_weight", &lp_a),
    ] {
        assert!(
            rep.blockers.contains(&Blocker::InvalidLinkWeight {
                lp: lp_a.clone(),
                field: field.to_owned(),
                target: target.clone(),
            }),
            "missing InvalidLinkWeight for {field} -> {target}"
        );
    }
    assert!(rep.blockers.contains(&Blocker::InvalidConfusable {
        lp: lp_a.clone(),
        target: lp_a.clone(),
        reason: "disambiguation_axis must not be empty".to_owned(),
    }));
    assert!(rep.blockers.contains(&Blocker::AsymmetricConfusable {
        lp: lp_a,
        target: lp_b,
    }));
}

#[test]
fn lineage_invariants_and_cycles_rejected() {
    let mut g = sym_graph_with_root();
    let specs = [
        (
            "lp:sym:bad_created",
            Lineage {
                origin: LineageOrigin::Created,
                parents: vec![LpId::from("lp:sym:r0")],
                status: LineageStatus::Active,
                superseded_by: Vec::new(),
                retired_reason: None,
                review_ticket: None,
            },
            LineageBlockerReason::UnexpectedParentsForOrigin,
        ),
        (
            "lp:sym:bad_legacy",
            Lineage {
                origin: LineageOrigin::DerivedLegacy,
                parents: vec![LpId::from("lp:sym:r0")],
                status: LineageStatus::Active,
                superseded_by: Vec::new(),
                retired_reason: None,
                review_ticket: None,
            },
            LineageBlockerReason::UnexpectedParentsForOrigin,
        ),
        (
            "lp:sym:bad_split",
            Lineage {
                origin: LineageOrigin::SplitFrom,
                parents: Vec::new(),
                status: LineageStatus::Active,
                superseded_by: Vec::new(),
                retired_reason: None,
                review_ticket: None,
            },
            LineageBlockerReason::MissingParentsForOrigin,
        ),
        (
            "lp:sym:bad_merge",
            Lineage {
                origin: LineageOrigin::MergedFrom,
                parents: Vec::new(),
                status: LineageStatus::Active,
                superseded_by: Vec::new(),
                retired_reason: None,
                review_ticket: None,
            },
            LineageBlockerReason::MissingParentsForOrigin,
        ),
        (
            "lp:sym:bad_active",
            Lineage {
                origin: LineageOrigin::Created,
                parents: Vec::new(),
                status: LineageStatus::Active,
                superseded_by: vec![LpId::from("lp:sym:r0")],
                retired_reason: None,
                review_ticket: None,
            },
            LineageBlockerReason::ActiveHasSupersededBy,
        ),
        (
            "lp:sym:bad_merged_into",
            Lineage {
                origin: LineageOrigin::Created,
                parents: Vec::new(),
                status: LineageStatus::MergedInto,
                superseded_by: Vec::new(),
                retired_reason: Some("reason".to_owned()),
                review_ticket: None,
            },
            LineageBlockerReason::MergedIntoMissingSupersededBy,
        ),
        (
            "lp:sym:bad_retired",
            Lineage {
                origin: LineageOrigin::Created,
                parents: Vec::new(),
                status: LineageStatus::Retired,
                superseded_by: Vec::new(),
                retired_reason: Some("   ".to_owned()),
                review_ticket: None,
            },
            LineageBlockerReason::MissingRetiredReason,
        ),
    ];
    for (id, lineage, _) in &specs {
        let mut node = sym_node(id, LpDomain::Grammar, Band::N3);
        node.prereqs.push(bundle("r", &["lp:sym:r0"]));
        node.lineage = lineage.clone();
        g.nodes.insert(node.id.clone(), node);
        add_prompt(&mut g, &format!("p:{id}"), id, &["lp:sym:r0"]);
    }

    let mut cyc_p1 = sym_node("lp:sym:cyc_p1", LpDomain::Grammar, Band::N2);
    cyc_p1.prereqs.push(bundle("r", &["lp:sym:r0"]));
    cyc_p1.lineage = Lineage {
        origin: LineageOrigin::SplitFrom,
        parents: vec![LpId::from("lp:sym:cyc_p2")],
        status: LineageStatus::Active,
        superseded_by: Vec::new(),
        retired_reason: None,
        review_ticket: None,
    };
    let mut cyc_p2 = sym_node("lp:sym:cyc_p2", LpDomain::Grammar, Band::N2);
    cyc_p2.prereqs.push(bundle("r", &["lp:sym:r0"]));
    cyc_p2.lineage = Lineage {
        origin: LineageOrigin::SplitFrom,
        parents: vec![LpId::from("lp:sym:cyc_p1")],
        status: LineageStatus::Active,
        superseded_by: Vec::new(),
        retired_reason: None,
        review_ticket: None,
    };

    let mut cyc_s1 = sym_node("lp:sym:cyc_s1", LpDomain::Vocab, Band::N2);
    cyc_s1.prereqs.push(bundle("r", &["lp:sym:r0"]));
    cyc_s1.lineage = Lineage {
        origin: LineageOrigin::Created,
        parents: Vec::new(),
        status: LineageStatus::MergedInto,
        superseded_by: vec![LpId::from("lp:sym:cyc_s2")],
        retired_reason: Some("merge".to_owned()),
        review_ticket: None,
    };
    let mut cyc_s2 = sym_node("lp:sym:cyc_s2", LpDomain::Vocab, Band::N2);
    cyc_s2.prereqs.push(bundle("r", &["lp:sym:r0"]));
    cyc_s2.lineage = Lineage {
        origin: LineageOrigin::Created,
        parents: Vec::new(),
        status: LineageStatus::MergedInto,
        superseded_by: vec![LpId::from("lp:sym:cyc_s1")],
        retired_reason: Some("merge".to_owned()),
        review_ticket: None,
    };

    for node in [cyc_p1, cyc_p2, cyc_s1, cyc_s2] {
        let id = node.id.clone();
        g.nodes.insert(id.clone(), node);
        add_prompt(&mut g, &format!("p:{}", id.0), &id.0, &["lp:sym:r0"]);
    }

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    for (id, _, reason) in specs {
        assert!(
            rep.blockers.contains(&Blocker::InvalidLineage {
                lp: LpId::from(id),
                reason,
            }),
            "missing InvalidLineage({reason:?}) for {id}: {:?}",
            rep.blockers
        );
    }
    assert!(rep.blockers.contains(&Blocker::LineageCycle {
        field: "lineage.parents".to_owned(),
        members: vec![LpId::from("lp:sym:cyc_p1"), LpId::from("lp:sym:cyc_p2")],
    }));
    assert!(rep.blockers.contains(&Blocker::LineageCycle {
        field: "lineage.superseded_by".to_owned(),
        members: vec![LpId::from("lp:sym:cyc_s1"), LpId::from("lp:sym:cyc_s2")],
    }));
}

#[test]
fn kg_contracts_type_alignment_and_roundtrip() {
    let kinds: [kg_contracts::LpKind; 8] = [
        LpKind::Grammar,
        LpKind::LexemeSense,
        LpKind::MorphologyRule,
        LpKind::LexicalException,
        LpKind::RegisterChoice,
        LpKind::Discourse,
        LpKind::Collocation,
        LpKind::Orthography,
    ];
    for kind in kinds {
        let encoded = serde_json::to_string(&kind).unwrap();
        let decoded: LpKind = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, kind);
    }

    let evidence: [kg_contracts::EvidenceKind; 6] = [
        EvidenceKind::UnaidedCorrect,
        EvidenceKind::UnaidedError,
        EvidenceKind::AssistedOrHint,
        EvidenceKind::ExposedOnly,
        EvidenceKind::Unobserved,
        EvidenceKind::AbstainUnseenAlt,
    ];
    assert_eq!(evidence, kg_contracts::EvidenceKind::ALL);

    let bands = [
        (Band::N5, JlptBand::N5, "\"n5\"", "\"N5\""),
        (Band::N4, JlptBand::N4, "\"n4\"", "\"N4\""),
        (Band::N3, JlptBand::N3, "\"n3\"", "\"N3\""),
        (Band::N2, JlptBand::N2, "\"n2\"", "\"N2\""),
        (Band::N1, JlptBand::N1, "\"n1\"", "\"N1\""),
        (Band::Cross, JlptBand::Cross, "\"cross\"", "\"cross\""),
        (
            Band::Unbanded,
            JlptBand::Unbanded,
            "\"unbanded\"",
            "\"unbanded\"",
        ),
    ];
    for (local, contract, local_json, contract_json) in bands {
        assert_eq!(JlptBand::from(local), contract);
        assert_eq!(Band::from(contract), local);
        assert_eq!(serde_json::to_string(&local).unwrap(), local_json);
        assert_eq!(serde_json::to_string(&contract).unwrap(), contract_json);
    }

    assert_eq!(
        FixtureKind::from(FixtureOrigin::EditionContent),
        FixtureKind::Production
    );
    assert_eq!(
        FixtureKind::from(FixtureOrigin::SymbolicFixture),
        FixtureKind::SymbolicFixture
    );
    assert_eq!(
        FixtureOrigin::from(FixtureKind::Production),
        FixtureOrigin::EditionContent
    );
    assert_eq!(
        FixtureOrigin::from(FixtureKind::SymbolicFixture),
        FixtureOrigin::SymbolicFixture
    );

    let cid = kg_contracts::LpId::try_from(&LpId::from("lp:sym:x")).unwrap();
    assert_eq!(LpId::from(&cid), LpId::from("lp:sym:x"));
    assert_eq!(LpId::from(cid), LpId::from("lp:sym:x"));
    assert!(kg_contracts::LpId::try_from(&LpId::from("")).is_err());
    assert!(kg_contracts::LpId::try_from(&LpId::from(" lp:sym:x")).is_err());
    assert!(kg_contracts::EditionId::try_from(&EditionId::from("v1.0.0 ")).is_err());
    assert!(kg_contracts::PromptId::try_from(&PromptId::from("")).is_err());

    let graph = ratified_pair_graph();
    let ed_ref = graph.to_edition_ref().unwrap();
    assert!(ed_ref.is_ratified());
    assert_eq!(ed_ref.edition.as_str(), RATIFIED_ED);

    let prod_node = &graph.nodes[&LpId::from("lp:01testvocab000000000000000")];
    let prod_ref = prod_node
        .to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
        .unwrap();
    assert_eq!(prod_ref.fixture_kind, FixtureKind::Production);
    assert_eq!(prod_ref.band, JlptBand::N4);
    assert_eq!(prod_ref.kind, kg_contracts::LpKind::LexemeSense);
    assert!(prod_ref.rubric_points_eligible);

    let no_digest_ref = prod_node
        .to_contract_ref(graph.fixture_origin, None)
        .unwrap();
    assert!(!no_digest_ref.rubric_points_eligible);

    let sym_graph_ref = prod_node
        .to_contract_ref(FixtureOrigin::SymbolicFixture, Some(SAMPLE_DIGEST))
        .unwrap();
    assert_eq!(sym_graph_ref.fixture_kind, FixtureKind::SymbolicFixture);
    assert!(!sym_graph_ref.rubric_points_eligible);

    let mut disguised_sym = make_node(
        "sym.lp.disguised",
        RATIFIED_ED,
        LpDomain::Grammar,
        Band::N5,
        FixtureOrigin::EditionContent,
    );
    let disguised_ref = disguised_sym
        .to_contract_ref(FixtureOrigin::EditionContent, Some(SAMPLE_DIGEST))
        .unwrap();
    assert_eq!(disguised_ref.fixture_kind, FixtureKind::SymbolicFixture);
    assert!(!disguised_ref.rubric_points_eligible);

    disguised_sym.id = LpId::from("lp:sym:disguised");
    let disguised_ref_2 = disguised_sym
        .to_contract_ref(FixtureOrigin::EditionContent, Some(SAMPLE_DIGEST))
        .unwrap();
    assert_eq!(disguised_ref_2.fixture_kind, FixtureKind::SymbolicFixture);
    assert!(!disguised_ref_2.rubric_points_eligible);
}

#[test]
fn symbolic_prefixes_and_invalid_identifiers_fail_closed() {
    for prefix in [SYMBOLIC_ID_PREFIX, CONTRACT_SYMBOLIC_ID_PREFIX] {
        let mut g = ratified_pair_graph();
        let id = format!("{prefix}leak_check");
        let mut node = make_node(
            &id,
            RATIFIED_ED,
            LpDomain::Grammar,
            Band::N5,
            FixtureOrigin::EditionContent,
        );
        node.prereqs
            .push(bundle("r", &["lp:01testroot0000000000000000"]));
        g.nodes.insert(node.id.clone(), node);
        add_prompt(&mut g, "p:leak", &id, &["lp:01testroot0000000000000000"]);

        let rep = solve_teachability(&g, &SolveConfig::default());
        assert!(rep.teachable);
        assert!(
            !rep.summary.rubric_eligible,
            "prefix {prefix} must keep rubric_eligible false"
        );
    }

    for unratified in ["unratified", "unratified-draft"] {
        let mut g = ratified_pair_graph();
        g.edition_id = EditionId::from(unratified);
        for node in g.nodes.values_mut() {
            node.edition = EditionId::from(unratified);
        }
        let rep = solve_teachability(&g, &SolveConfig::default());
        assert!(rep.teachable);
        assert!(!rep.summary.rubric_eligible);
    }

    let mut empty_bad = LpGraph::new(" ", FixtureOrigin::SymbolicFixture);
    empty_bad.edition_digest = Some(" sha256:abc".to_owned());
    empty_bad.external_scaffolds.insert(ScaffoldId::from(""));
    let empty_rep = solve_teachability(&empty_bad, &SolveConfig::default());
    assert!(!empty_rep.teachable);
    assert!(empty_rep.blockers.contains(&Blocker::EmptyGraph));
    for field in ["edition_id", "edition_digest", "external_scaffolds"] {
        assert!(
            empty_rep
                .blockers
                .iter()
                .any(|b| matches!(b, Blocker::InvalidIdentifier { field: f, .. } if f == field)),
            "missing InvalidIdentifier for {field}: {:?}",
            empty_rep.blockers
        );
    }

    let mut g = sym_graph_with_root();
    let mut bad_lp = sym_node(" lp:sym:padded", LpDomain::Grammar, Band::N5);
    bad_lp.slug = "   ".to_owned();
    bad_lp.prereqs.push(bundle("r", &["lp:sym:r0"]));
    g.nodes.insert(bad_lp.id.clone(), bad_lp);
    add_prompt(&mut g, "", "lp:sym:r0", &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert!(rep.blockers.iter().any(|b| matches!(
        b,
        Blocker::InvalidIdentifier { entity, field, .. } if entity == "lp" && field == "id"
    )));
    assert!(rep.blockers.iter().any(|b| matches!(
        b,
        Blocker::InvalidIdentifier { entity, field, .. }
            if entity == " lp:sym:padded" && field == "slug"
    )));
    assert!(rep.blockers.iter().any(|b| matches!(
        b,
        Blocker::InvalidIdentifier { entity, field, .. } if entity == "prompt" && field == "id"
    )));
}

#[test]
fn audit_graph_emits_verified_json_and_caps_on_blockers() {
    let cfg = AuditConfig {
        solve_config: SolveConfig::default(),
        starvation_config: Some(StarvationConfig::default()),
    };

    let sym = sym_graph_with_root();
    let sym_audit = audit_graph(&sym, &cfg);
    assert_eq!(sym_audit.schema_version, GRAPH_AUDIT_SCHEMA_VERSION);
    assert!(sym_audit.passed);
    assert_eq!(
        sym_audit.witness_verification,
        WitnessVerificationStatus::Verified
    );
    assert!(!sym_audit.rubric_eligible);
    assert!(!sym_audit.has_reachability_blocker_cap());
    assert!(sym_audit.fires_cap_89());
    assert_eq!(
        sym_audit.active_caps,
        vec![ActiveCap {
            cap: 89,
            reason: HardCapKind::ContentEditionUnratified.reason().to_owned(),
        }]
    );
    assert!(sym_audit.starvation.is_some());

    let compact = emit_audit_report_json(&sym, &cfg, false).unwrap();
    let decoded: GraphAuditReport = serde_json::from_str(&compact).unwrap();
    assert_eq!(decoded, sym_audit);

    let ratified = ratified_pair_graph();
    let ratified_audit = audit_graph(&ratified, &AuditConfig::default());
    assert!(ratified_audit.passed);
    assert_eq!(
        ratified_audit.witness_verification,
        WitnessVerificationStatus::Verified
    );
    assert!(ratified_audit.rubric_eligible);
    assert!(ratified_audit.hard_caps.is_empty());
    assert!(ratified_audit.active_caps.is_empty());
    assert!(!ratified_audit.fires_cap_89());
    assert!(ratified_audit.starvation.is_none());

    let mut blocked = ratified_pair_graph();
    let mut a = make_node(
        "lp:01testcyclea00000000000000",
        RATIFIED_ED,
        LpDomain::Grammar,
        Band::N2,
        FixtureOrigin::EditionContent,
    );
    a.prereqs
        .push(bundle("loop", &["lp:01testcyclea00000000000000"]));
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:01missingconfusable00000000"),
        relation: ConfusableRelation::NearSynonym,
        direction: ConfusableDirection::Unidirectional,
        interference_weight: 0.4,
        disambiguation_axis: "axis".to_owned(),
    });
    blocked.nodes.insert(a.id.clone(), a);
    add_prompt(
        &mut blocked,
        "p:cyclea",
        "lp:01testcyclea00000000000000",
        &["lp:01testroot0000000000000000"],
    );

    let blocked_audit = audit_graph(&blocked, &AuditConfig::default());
    assert!(!blocked_audit.passed);
    assert_eq!(
        blocked_audit.witness_verification,
        WitnessVerificationStatus::SkippedNotTeachable
    );
    assert!(blocked_audit.blocker_count >= 2);
    assert!(blocked_audit.has_reachability_blocker_cap());
    assert!(blocked_audit.fires_cap_89());
    assert_eq!(
        blocked_audit.active_caps,
        vec![ActiveCap {
            cap: 89,
            reason: HardCapKind::UnresolvedReachabilityBlocker
                .reason()
                .to_owned(),
        }]
    );

    let target = AuditTarget {
        captured_at: "2026-12-27T06:30:00Z".to_owned(),
        git_commit: "f573968".to_owned(),
        content_edition: kg_contracts::EditionId::new(RATIFIED_ED).unwrap(),
        edition_digest: Some(ContentDigest::new(SAMPLE_DIGEST).unwrap()),
        corpus_snapshot_digest: None,
    };
    let bundle_payload = EvidenceBundle {
        schema: kg_contracts::EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("graph-audit-smoke".to_owned()),
        git_commit: target.git_commit.clone(),
        content_edition: target.content_edition.clone(),
        edition_digest: target.edition_digest.clone(),
        corpus_snapshot_digest: None,
        captured_at: target.captured_at.clone(),
        verifier_id: "gate-verify".to_owned(),
        verifier_model: "test-verifier".to_owned(),
        author_ids: vec!["graph-fault-tests".to_owned()],
        seeds: Vec::new(),
        row1: None,
        subgates: vec![SubgateEvidence {
            subgate_id: SubgateId::Row5WitnessAudit,
            row_id: Some(5),
            subgate_weight: Some(3.0),
            denominator: Some(1),
            case_ids: vec!["R5-AU-21".to_owned()],
            passed_case_ids: vec!["R5-AU-21".to_owned()],
            failed_case_ids: Vec::new(),
            artifact_sha256: None,
            command_or_harness: "kg audit --graph".to_owned(),
            evidence_uri: "graph-audit.json".to_owned(),
            author_ids: Vec::new(),
        }],
        hard_caps: blocked_audit.hard_caps.clone(),
    };
    let bytes = serde_json::to_vec(&bundle_payload).unwrap();
    let snapshot = evaluate_evidence_bundles(
        &target,
        &[LoadedBundle {
            source: "bundle.json".to_owned(),
            raw_sha256: sha256_hex(&bytes),
            bundle: bundle_payload,
        }],
        &blocked_audit.active_caps,
        |_, _| Err("unused".to_owned()),
    )
    .unwrap();
    assert_eq!(snapshot.lowest_active_cap().map(|c| c.cap), Some(89));
    assert!(snapshot.active_caps.iter().any(|c| {
        c.cap == 89 && c.reason == HardCapKind::UnresolvedReachabilityBlocker.reason()
    }));
}

#[test]
fn audit_graph_json_str_and_file_roundtrip_and_errors() {
    let graph = sym_graph_with_root();
    let raw = serde_json::to_string_pretty(&graph).unwrap();
    let cfg = AuditConfig::default();

    let from_str = audit_graph_json_str(&raw, &cfg).unwrap();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "kg-graph-audit-test-{}-{seq}.json",
        std::process::id()
    ));
    std::fs::write(&path, &raw).unwrap();

    let from_file = audit_graph_file(&path, &cfg).unwrap();
    let emitted = emit_audit_report_json_from_file(&path, &cfg, true).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(from_file, from_str);
    assert_eq!(
        serde_json::from_str::<GraphAuditReport>(&emitted).unwrap(),
        from_str
    );

    let parse_err = audit_graph_json_str("{not valid json", &cfg).unwrap_err();
    assert!(matches!(parse_err, GraphAuditError::ParseJson { .. }));

    let io_err = audit_graph_file(path, &cfg).unwrap_err();
    assert!(matches!(io_err, GraphAuditError::Io { .. }));
}
