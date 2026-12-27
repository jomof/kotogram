//! Fault-injection, AND/OR hypergraph, scaffold-trap, starvation, and serialization tests.
//!
//! ALL fixtures in this file are strictly `FixtureOrigin::SymbolicFixture` (`lp:sym:*`,
//! earning 0 rubric points) and contain zero learner-facing Japanese prose.

use kg_graph::*;
use std::collections::BTreeSet;

const ED: &str = "unratified-sym-0";

fn set_lp(items: &[&str]) -> BTreeSet<LpId> {
    items.iter().map(|s| LpId::from(*s)).collect()
}

fn approved_intro(tag: &str) -> IntroSpec {
    IntroSpec {
        status: IntroStatus::Approved,
        intro_id: Some(format!("intro:sym:{tag}")),
        content_ref: Some(format!("fixture://symbolic/{tag}")),
        author_model_family: Some(AuthorModelFamily::ClaudeOpus),
        author_id: Some("sym-author".to_owned()),
        reviewer_id: Some("sym-reviewer".to_owned()),
        distinct_intro_prompt_id: None,
    }
}

fn sym_node(id: &str, domain: LpDomain, band: Band) -> LpNode {
    LpNode {
        id: LpId::from(id),
        slug: id.replace(':', "-"),
        edition: EditionId::from(ED),
        domain,
        kind: match domain {
            LpDomain::Grammar => LpKind::Grammar,
            LpDomain::Vocab => LpKind::LexemeSense,
        },
        band,
        is_tail: false,
        root: None,
        allow_as_temp_scaffold: false,
        fixture_origin: FixtureOrigin::SymbolicFixture,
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
            provenance: vec![UtilitySourceWeight {
                source_id: "symbolic".to_owned(),
                data_card_ref: "none".to_owned(),
                weight: 1.0,
                normalized_value: 0.5,
                dispersion: Some(0.5),
            }],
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
            allowed_evidence_outcomes: [
                EvidenceKind::UnaidedCorrect,
                EvidenceKind::UnaidedError,
                EvidenceKind::AssistedOrHint,
                EvidenceKind::ExposedOnly,
                EvidenceKind::Unobserved,
                EvidenceKind::AbstainUnseenAlt,
            ]
            .into_iter()
            .collect(),
        },
        intro_spec: approved_intro(id),
        lineage: Lineage::created(),
        source_provenance: None,
    }
}

fn bundle(bid: &str, req: &[&str]) -> PrereqBundle {
    PrereqBundle {
        bundle_id: bid.to_owned(),
        required: set_lp(req),
        rationale_tag: None,
    }
}

fn add_node(g: &mut LpGraph, node: LpNode) {
    g.nodes.insert(node.id.clone(), node);
}

fn add_prompt(g: &mut LpGraph, pid: &str, target: &str, req: &[&str], scaff: &[&str]) {
    g.prompts.insert(
        PromptId::from(pid),
        PromptRecord {
            id: PromptId::from(pid),
            target_lp: LpId::from(target),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: false,
            required_support: set_lp(req),
            scaffolded_support: set_lp(scaff),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );
}

fn graph_with_root() -> LpGraph {
    let mut g = LpGraph::new(ED, FixtureOrigin::SymbolicFixture);
    let mut r = sym_node("lp:sym:r0", LpDomain::Grammar, Band::N5);
    r.root = Some(RootKind::AtomicUtterance);
    add_node(&mut g, r);
    add_prompt(&mut g, "p:r0", "lp:sym:r0", &[], &[]);
    g
}

#[test]
fn valid_cross_level_graph_emits_verified_witness() {
    let mut g = graph_with_root();
    let mut v0 = sym_node("lp:sym:v0", LpDomain::Vocab, Band::N5);
    v0.prereqs.push(bundle("b1", &["lp:sym:r0"]));
    v0.allow_as_temp_scaffold = true;
    add_node(&mut g, v0);
    add_prompt(&mut g, "p:v0", "lp:sym:v0", &["lp:sym:r0"], &[]);

    let mut n1 = sym_node("lp:sym:n1_tail", LpDomain::Grammar, Band::N1);
    n1.is_tail = true;
    n1.prereqs.push(bundle("b1", &["lp:sym:r0", "lp:sym:v0"]));
    add_node(&mut g, n1);
    add_prompt(
        &mut g,
        "p:n1",
        "lp:sym:n1_tail",
        &["lp:sym:r0", "lp:sym:v0"],
        &[],
    );

    let cfg = SolveConfig::default();
    let rep = solve_teachability(&g, &cfg);
    assert!(rep.teachable, "unexpected blockers: {:?}", rep.blockers);
    assert_eq!(rep.summary.total_lps, 3);
    assert_eq!(rep.summary.unscaffolded_lps, 3);
    assert_eq!(rep.summary.macro_unscaffolded_ratio, Some(1.0));
    assert_eq!(rep.summary.tail_total, 1);
    assert_eq!(rep.summary.tail_unscaffolded, 1);
    assert!(
        !rep.summary.rubric_eligible,
        "symbolic fixture must never be rubric-eligible"
    );
    assert_eq!(rep.unlock_rounds[&LpId::from("lp:sym:r0")], 0);
    assert_eq!(rep.unlock_rounds[&LpId::from("lp:sym:v0")], 1);
    assert_eq!(rep.unlock_rounds[&LpId::from("lp:sym:n1_tail")], 2);

    let witness = rep.witness.expect("teachable graph must emit witness");
    verify_witness(&g, &witness, &cfg).expect("witness must self-verify");
}

#[test]
fn scc_with_or_escape_edge_is_teachable() {
    let mut g = graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N3);
    a.prereqs.push(bundle("via_b", &["lp:sym:b"]));
    a.prereqs.push(bundle("via_root", &["lp:sym:r0"])); // OR escape!
    add_node(&mut g, a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);

    let mut b = sym_node("lp:sym:b", LpDomain::Grammar, Band::N3);
    b.prereqs.push(bundle("via_a", &["lp:sym:a"]));
    add_node(&mut g, b);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:a"], &[]);

    let cfg = SolveConfig::default();
    let rep = solve_teachability(&g, &cfg);
    assert!(
        rep.teachable,
        "SCC with OR escape must NOT be rejected: {:?}",
        rep.blockers
    );
    verify_witness(&g, rep.witness.as_ref().unwrap(), &cfg).unwrap();
}

#[test]
fn scc_with_and_external_edge_is_rejected_as_cycle() {
    let mut g = graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N3);
    // Single AND-bundle requiring BOTH b AND r0: external edge does NOT escape the cycle.
    a.prereqs.push(bundle("both", &["lp:sym:b", "lp:sym:r0"]));
    add_node(&mut g, a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);

    let mut b = sym_node("lp:sym:b", LpDomain::Grammar, Band::N3);
    b.prereqs.push(bundle("via_a", &["lp:sym:a"]));
    add_node(&mut g, b);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:r0"], &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert!(rep.blockers.contains(&Blocker::UnsatisfiableAndOrCycle {
        members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: Vec::new(),
    }));
}

#[test]
fn self_loop_is_rejected_as_cycle() {
    let mut g = graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N2);
    a.prereqs.push(bundle("self", &["lp:sym:a"]));
    add_node(&mut g, a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert!(rep.blockers.contains(&Blocker::UnsatisfiableAndOrCycle {
        members: vec![LpId::from("lp:sym:a")],
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: Vec::new(),
    }));
}

#[test]
fn prompt_support_and_mixed_cycles_are_classified_precisely() {
    // Pure prompt-support cycle
    let mut g1 = graph_with_root();
    add_node(&mut g1, sym_node("lp:sym:a", LpDomain::Grammar, Band::N4));
    add_node(&mut g1, sym_node("lp:sym:b", LpDomain::Grammar, Band::N4));
    add_prompt(&mut g1, "p:a", "lp:sym:a", &["lp:sym:b"], &[]);
    add_prompt(&mut g1, "p:b", "lp:sym:b", &["lp:sym:a"], &[]);

    let rep1 = solve_teachability(&g1, &SolveConfig::default());
    assert!(!rep1.teachable);
    assert!(rep1.blockers.contains(&Blocker::UnsatisfiableAndOrCycle {
        members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
        cycle_kind: CycleKind::PromptSupport,
        eliminated_or_blockers: Vec::new(),
    }));

    // Mixed prereq + prompt-support cycle
    let mut g2 = graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N4);
    a.prereqs.push(bundle("needs_b", &["lp:sym:b"]));
    add_node(&mut g2, a);
    add_prompt(&mut g2, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);

    add_node(&mut g2, sym_node("lp:sym:b", LpDomain::Grammar, Band::N4));
    add_prompt(&mut g2, "p:b", "lp:sym:b", &["lp:sym:a"], &[]);

    let rep2 = solve_teachability(&g2, &SolveConfig::default());
    assert!(!rep2.teachable);
    assert!(rep2.blockers.contains(&Blocker::UnsatisfiableAndOrCycle {
        members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
        cycle_kind: CycleKind::Mixed,
        eliminated_or_blockers: Vec::new(),
    }));
}

#[test]
fn downstream_scc_with_or_escape_vs_and_dependency_on_dead_cycle() {
    let mut g = graph_with_root();
    // Root-cause dead cycle {a, b}
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N3);
    a.prereqs.push(bundle("b", &["lp:sym:b"]));
    add_node(&mut g, a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);
    let mut b = sym_node("lp:sym:b", LpDomain::Grammar, Band::N3);
    b.prereqs.push(bundle("a", &["lp:sym:a"]));
    add_node(&mut g, b);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:r0"], &[]);

    // Downstream {c, d} with OR-escape to a -> NOT an independent root-cause cycle
    let mut c = sym_node("lp:sym:c", LpDomain::Grammar, Band::N2);
    c.prereqs.push(bundle("d", &["lp:sym:d"]));
    c.prereqs.push(bundle("escape_a", &["lp:sym:a"]));
    add_node(&mut g, c);
    add_prompt(&mut g, "p:c", "lp:sym:c", &["lp:sym:r0"], &[]);
    let mut d = sym_node("lp:sym:d", LpDomain::Grammar, Band::N2);
    d.prereqs.push(bundle("c", &["lp:sym:c"]));
    add_node(&mut g, d);
    add_prompt(&mut g, "p:d", "lp:sym:d", &["lp:sym:r0"], &[]);

    // Downstream {e, f} with AND dependency on a -> STILL an independent root-cause cycle
    let mut e = sym_node("lp:sym:e", LpDomain::Grammar, Band::N1);
    e.prereqs.push(bundle("both", &["lp:sym:f", "lp:sym:a"]));
    add_node(&mut g, e);
    add_prompt(&mut g, "p:e", "lp:sym:e", &["lp:sym:r0"], &[]);
    let mut f = sym_node("lp:sym:f", LpDomain::Grammar, Band::N1);
    f.prereqs.push(bundle("e", &["lp:sym:e"]));
    add_node(&mut g, f);
    add_prompt(&mut g, "p:f", "lp:sym:f", &["lp:sym:r0"], &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    let cycles: Vec<&Vec<LpId>> = rep
        .blockers
        .iter()
        .filter_map(|bl| match bl {
            Blocker::UnsatisfiableAndOrCycle { members, .. } => Some(members),
            _ => None,
        })
        .collect();
    assert_eq!(
        cycles,
        vec![
            &vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
            &vec![LpId::from("lp:sym:e"), LpId::from("lp:sym:f")],
        ]
    );
    assert!(rep.blockers.iter().any(|bl| matches!(
        bl,
        Blocker::BlockedByUpstream { lp, .. } if lp == &LpId::from("lp:sym:c")
    )));
    assert!(rep.blockers.iter().any(|bl| matches!(
        bl,
        Blocker::BlockedByUpstream { lp, .. } if lp == &LpId::from("lp:sym:d")
    )));
}

#[test]
fn cycle_with_dead_or_branch_cites_eliminated_blocker() {
    let mut g = graph_with_root();
    let mut dead_c = sym_node("lp:sym:c", LpDomain::Grammar, Band::N4);
    dead_c.prereqs.push(bundle("r", &["lp:sym:r0"]));
    dead_c.intro_spec = IntroSpec::missing();
    add_node(&mut g, dead_c);
    add_prompt(&mut g, "p:c", "lp:sym:c", &["lp:sym:r0"], &[]);

    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N3);
    a.prereqs.push(bundle("b", &["lp:sym:b"]));
    a.prereqs.push(bundle("c", &["lp:sym:c"]));
    add_node(&mut g, a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);

    let mut b = sym_node("lp:sym:b", LpDomain::Grammar, Band::N3);
    b.prereqs.push(bundle("a", &["lp:sym:a"]));
    add_node(&mut g, b);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:r0"], &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(rep.blockers.contains(&Blocker::UnsatisfiableAndOrCycle {
        members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: vec![LpId::from("lp:sym:c")],
    }));
}

#[test]
fn missing_root_and_empty_graph_cases() {
    // Empty graph must not pass vacuously.
    let empty = LpGraph::new(ED, FixtureOrigin::SymbolicFixture);
    let rep_empty = solve_teachability(&empty, &SolveConfig::default());
    assert!(!rep_empty.teachable);
    assert!(rep_empty.blockers.contains(&Blocker::EmptyGraph));

    // Non-empty graph with zero declared roots (node tries to float from empty set).
    let mut no_root = LpGraph::new(ED, FixtureOrigin::SymbolicFixture);
    add_node(
        &mut no_root,
        sym_node("lp:sym:n", LpDomain::Grammar, Band::N5),
    );
    add_prompt(&mut no_root, "p:n", "lp:sym:n", &[], &[]);
    let rep_nr = solve_teachability(&no_root, &SolveConfig::default());
    assert!(!rep_nr.teachable);
    assert!(rep_nr.blockers.contains(&Blocker::MissingRoot {
        reason: MissingRootReason::NoDeclaredRoots,
    }));
    assert!(rep_nr.blockers.contains(&Blocker::UndeclaredRoot {
        lp: LpId::from("lp:sym:n"),
    }));

    // Declared root fails intro gate -> NoViableRoot.
    let mut bad_root = graph_with_root();
    bad_root
        .nodes
        .get_mut(&LpId::from("lp:sym:r0"))
        .unwrap()
        .intro_spec = IntroSpec::missing();
    let rep_br = solve_teachability(&bad_root, &SolveConfig::default());
    assert!(!rep_br.teachable);
    assert!(rep_br.blockers.contains(&Blocker::MissingRoot {
        reason: MissingRootReason::NoViableRoot,
    }));
    assert!(rep_br.blockers.contains(&Blocker::InvalidIntro {
        lp: LpId::from("lp:sym:r0"),
        reason: IntroBlockerReason::Missing,
    }));
}

#[test]
fn orphan_n1_variants_are_all_caught() {
    let mut g = graph_with_root();

    // 1. Undeclared-root floating N1
    add_node(
        &mut g,
        sym_node("lp:sym:n1_float", LpDomain::Grammar, Band::N1),
    );
    add_prompt(&mut g, "p:n1_float", "lp:sym:n1_float", &[], &[]);

    // 2. Missing-prompt N1
    let mut no_p = sym_node("lp:sym:n1_noprompt", LpDomain::Grammar, Band::N1);
    no_p.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, no_p);

    // 3. Dangling-prereq N1
    let mut dang = sym_node("lp:sym:n1_dangling", LpDomain::Grammar, Band::N1);
    dang.prereqs
        .push(bundle("ghost", &["lp:sym:does_not_exist"]));
    add_node(&mut g, dang);
    add_prompt(
        &mut g,
        "p:n1_dang",
        "lp:sym:n1_dangling",
        &["lp:sym:r0"],
        &[],
    );

    // 4. Downstream of missing-intro N1
    let mut mid = sym_node("lp:sym:n1_mid", LpDomain::Grammar, Band::N1);
    mid.prereqs.push(bundle("r", &["lp:sym:r0"]));
    mid.intro_spec = IntroSpec::missing();
    add_node(&mut g, mid);
    add_prompt(&mut g, "p:n1_mid", "lp:sym:n1_mid", &["lp:sym:r0"], &[]);

    let mut leaf = sym_node("lp:sym:n1_leaf", LpDomain::Grammar, Band::N1);
    leaf.prereqs.push(bundle("m", &["lp:sym:n1_mid"]));
    add_node(&mut g, leaf);
    add_prompt(&mut g, "p:n1_leaf", "lp:sym:n1_leaf", &["lp:sym:r0"], &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert!(rep.blockers.contains(&Blocker::UndeclaredRoot {
        lp: LpId::from("lp:sym:n1_float"),
    }));
    assert!(rep.blockers.contains(&Blocker::MissingSupportPrompt {
        lp: LpId::from("lp:sym:n1_noprompt"),
        reason: PromptBlockerReason::NoPrompts,
    }));
    assert!(rep.blockers.contains(&Blocker::MissingReference {
        source: "lp:sym:n1_dangling".to_owned(),
        field: "prereqs[ghost].required".to_owned(),
        target_id: "lp:sym:does_not_exist".to_owned(),
    }));
    assert!(rep.blockers.iter().any(|bl| matches!(
        bl,
        Blocker::BlockedByUpstream { lp, missing_prereqs, .. }
            if lp == &LpId::from("lp:sym:n1_leaf")
                && missing_prereqs == &vec![LpId::from("lp:sym:n1_mid")]
    )));
}

#[test]
fn intro_and_prompt_governance_gates() {
    let mut g = graph_with_root();
    let cases = [
        (
            "draft",
            IntroStatus::Draft,
            Some(AuthorModelFamily::ClaudeOpus),
            "a",
            "b",
            IntroBlockerReason::Draft,
        ),
        (
            "quar",
            IntroStatus::Quarantined,
            Some(AuthorModelFamily::ClaudeOpus),
            "a",
            "b",
            IntroBlockerReason::Quarantined,
        ),
        (
            "nonclaude",
            IntroStatus::Approved,
            Some(AuthorModelFamily::OtherUnapproved),
            "a",
            "b",
            IntroBlockerReason::UnapprovedAuthorFamily,
        ),
        (
            "selfrev",
            IntroStatus::Approved,
            Some(AuthorModelFamily::ClaudeFable),
            "same",
            "same",
            IntroBlockerReason::ReviewerEqualsAuthor,
        ),
    ];
    for (tag, status, fam, author, reviewer, _) in cases {
        let id = format!("lp:sym:i_{tag}");
        let mut node = sym_node(&id, LpDomain::Grammar, Band::N4);
        node.prereqs.push(bundle("r", &["lp:sym:r0"]));
        node.intro_spec = IntroSpec {
            status,
            intro_id: Some(format!("intro:{tag}")),
            content_ref: None,
            author_model_family: fam,
            author_id: Some(author.to_owned()),
            reviewer_id: Some(reviewer.to_owned()),
            distinct_intro_prompt_id: None,
        };
        add_node(&mut g, node);
        add_prompt(&mut g, &format!("p:i_{tag}"), &id, &["lp:sym:r0"], &[]);
    }

    // Holdout-only prompt must NOT count toward teachability.
    let mut ho = sym_node("lp:sym:p_holdout", LpDomain::Grammar, Band::N4);
    ho.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, ho);
    g.prompts.insert(
        PromptId::from("p:ho"),
        PromptRecord {
            id: PromptId::from("p:ho"),
            target_lp: LpId::from("lp:sym:p_holdout"),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: true,
            required_support: set_lp(&["lp:sym:r0"]),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );

    // Target-scaffolded-only prompt rejected.
    let mut ts = sym_node("lp:sym:p_tscaff", LpDomain::Grammar, Band::N4);
    ts.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, ts);
    g.prompts.insert(
        PromptId::from("p:ts"),
        PromptRecord {
            id: PromptId::from("p:ts"),
            target_lp: LpId::from("lp:sym:p_tscaff"),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: false,
            required_support: set_lp(&["lp:sym:r0"]),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: true,
        },
    );

    // Disallowed temporary scaffold on non-scaffoldable LP rejected.
    let mut ds = sym_node("lp:sym:p_disallowed", LpDomain::Grammar, Band::N4);
    ds.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, ds);
    add_prompt(
        &mut g,
        "p:ds",
        "lp:sym:p_disallowed",
        &["lp:sym:r0"],
        &["lp:sym:r0"],
    );

    let rep = solve_teachability(&g, &SolveConfig::default());
    for (tag, _, _, _, _, expected) in cases {
        assert!(rep.blockers.contains(&Blocker::InvalidIntro {
            lp: LpId::from(format!("lp:sym:i_{tag}")),
            reason: expected,
        }));
    }
    assert!(rep.blockers.contains(&Blocker::MissingSupportPrompt {
        lp: LpId::from("lp:sym:p_holdout"),
        reason: PromptBlockerReason::HoldoutOnly,
    }));
    assert!(rep.blockers.contains(&Blocker::MissingSupportPrompt {
        lp: LpId::from("lp:sym:p_tscaff"),
        reason: PromptBlockerReason::TargetScaffoldedOnly,
    }));
    assert!(rep.blockers.contains(&Blocker::DisallowedScaffold {
        prompt: PromptId::from("p:ds"),
        lp: LpId::from("lp:sym:p_disallowed"),
        scaffold: LpId::from("lp:sym:r0"),
    }));
}

#[test]
fn scaffold_only_trap_and_cascade_and_provided_scaffold_root() {
    let mut g = graph_with_root();
    let mut scaff_root = sym_node("lp:sym:s0", LpDomain::Vocab, Band::N5);
    scaff_root.root = Some(RootKind::ProvidedScaffold);
    add_node(&mut g, scaff_root);
    // Intentionally give s0 NO target prompt -> ProvidedScaffoldNeverProduced.

    let mut x = sym_node("lp:sym:x", LpDomain::Grammar, Band::N5);
    x.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, x);
    // x is introducible via scaffolding s0, but has NO unscaffolded prompt.
    add_prompt(
        &mut g,
        "p:x_scaff",
        "lp:sym:x",
        &["lp:sym:r0", "lp:sym:s0"],
        &["lp:sym:s0"],
    );

    let mut y = sym_node("lp:sym:y", LpDomain::Grammar, Band::N4);
    y.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, y);
    // y has an unscaffolded prompt, but it depends on trapped x!
    add_prompt(&mut g, "p:y", "lp:sym:y", &["lp:sym:x"], &[]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert_eq!(rep.summary.bootstrapped_lps, 3); // r0, x, y
    assert_eq!(rep.summary.unscaffolded_lps, 1); // only r0!
    assert!(
        rep.blockers
            .contains(&Blocker::ProvidedScaffoldNeverProduced {
                lp: LpId::from("lp:sym:s0"),
            })
    );
    assert!(rep.blockers.contains(&Blocker::ScaffoldOnlyTrap {
        lp: LpId::from("lp:sym:x"),
        reason: ScaffoldTrapReason::NoUnscaffoldedPrompt,
    }));
    assert!(rep.blockers.contains(&Blocker::ScaffoldOnlyTrap {
        lp: LpId::from("lp:sym:y"),
        reason: ScaffoldTrapReason::UnscaffoldedPromptNeedsTrappedSupport {
            missing: vec![LpId::from("lp:sym:x")],
        },
    }));
}

#[test]
fn mutual_bootstrap_allowed_by_default_and_rejected_in_strict_mode() {
    let mut g = graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N5);
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, a);
    let mut b = sym_node("lp:sym:b", LpDomain::Vocab, Band::N5);
    b.prereqs.push(bundle("r", &["lp:sym:r0"]));
    b.allow_as_temp_scaffold = true;
    add_node(&mut g, b);

    // a introduced scaffolding b; b introduced unscaffolded using a; a graduates unscaffolded using b.
    add_prompt(
        &mut g,
        "p:a_scaff",
        "lp:sym:a",
        &["lp:sym:b"],
        &["lp:sym:b"],
    );
    add_prompt(&mut g, "p:b_unscaff", "lp:sym:b", &["lp:sym:a"], &[]);
    add_prompt(&mut g, "p:a_unscaff", "lp:sym:a", &["lp:sym:b"], &[]);

    let default_cfg = SolveConfig::default();
    let rep_default = solve_teachability(&g, &default_cfg);
    assert!(
        rep_default.teachable,
        "default mode should accept mutual bootstrap: {:?}",
        rep_default.blockers
    );
    assert_eq!(
        rep_default.mutual_bootstrap_clusters,
        vec![vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")]]
    );
    assert_eq!(rep_default.summary.unscaffolded_lps, 3);
    assert_eq!(rep_default.summary.strict_unscaffolded_lps, 1);
    let witness = rep_default.witness.as_ref().unwrap();
    verify_witness(&g, witness, &default_cfg).unwrap();
    assert!(witness.steps.iter().any(|s| matches!(
        s,
        WitnessStep::GraduateUnscaffolded { lp, .. } if lp == &LpId::from("lp:sym:a")
    )));

    let strict_cfg = SolveConfig {
        graduation_mode: GraduationMode::StrictAcyclic,
        ..SolveConfig::default()
    };
    let rep_strict = solve_teachability(&g, &strict_cfg);
    assert!(!rep_strict.teachable);
    assert!(rep_strict.blockers.contains(&Blocker::ScaffoldOnlyTrap {
        lp: LpId::from("lp:sym:a"),
        reason: ScaffoldTrapReason::RequiresMutualBootstrapUnderStrictMode,
    }));
}

#[test]
fn structural_validation_and_single_domain_macro_ratio() {
    let mut g = graph_with_root();
    g.nodes
        .get_mut(&LpId::from("lp:sym:r0"))
        .unwrap()
        .prereqs
        .push(bundle("empty", &[]));
    let mut bad_u = sym_node("lp:sym:u", LpDomain::Grammar, Band::N5);
    bad_u.slug = g.nodes[&LpId::from("lp:sym:r0")].slug.clone(); // duplicate slug
    bad_u.utility.lower = 0.9; // lower > point (0.5)
    bad_u.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, bad_u);
    add_prompt(&mut g, "p:u", "lp:sym:u", &["lp:sym:u"], &["lp:sym:r0"]);

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(!rep.teachable);
    assert_eq!(rep.summary.macro_unscaffolded_ratio, None); // no vocab nodes!
    assert!(rep.blockers.contains(&Blocker::InvalidRootHasPrereqs {
        lp: LpId::from("lp:sym:r0"),
    }));
    assert!(rep.blockers.contains(&Blocker::EmptyPrereqBundle {
        lp: LpId::from("lp:sym:r0"),
        bundle_id: "empty".to_owned(),
    }));
    assert!(rep.blockers.contains(&Blocker::InvalidUtilityInterval {
        lp: LpId::from("lp:sym:u"),
    }));
    assert!(
        rep.blockers
            .iter()
            .any(|b| matches!(b, Blocker::DuplicateSlug { .. }))
    );
    assert!(rep.blockers.contains(&Blocker::TargetInRequiredSupport {
        prompt: PromptId::from("p:u"),
        lp: LpId::from("lp:sym:u"),
    }));
    assert!(
        rep.blockers
            .contains(&Blocker::ScaffoldNotInRequiredSupport {
                prompt: PromptId::from("p:u"),
                scaffold: LpId::from("lp:sym:r0"),
            })
    );
}

#[test]
fn witness_verifier_catches_tampered_order_and_missing_graduation() {
    let mut g = graph_with_root();
    let mut b = sym_node("lp:sym:b", LpDomain::Vocab, Band::N5);
    b.prereqs.push(bundle("r", &["lp:sym:r0"]));
    b.allow_as_temp_scaffold = true;
    add_node(&mut g, b);
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N5);
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, a);
    add_prompt(
        &mut g,
        "p:a_scaff",
        "lp:sym:a",
        &["lp:sym:b"],
        &["lp:sym:b"],
    );
    add_prompt(&mut g, "p:b_u", "lp:sym:b", &["lp:sym:a"], &[]);
    add_prompt(&mut g, "p:a_u", "lp:sym:a", &["lp:sym:b"], &[]);

    let cfg = SolveConfig::default();
    let mut witness = solve_teachability(&g, &cfg).witness.unwrap();
    // Drop graduation step.
    witness
        .steps
        .retain(|s| !matches!(s, WitnessStep::GraduateUnscaffolded { .. }));
    assert!(verify_witness(&g, &witness, &cfg).is_err());

    // Reverse introduction order (b before a, before r0).
    witness.steps.reverse();
    assert!(verify_witness(&g, &witness, &cfg).is_err());
}

#[test]
fn rare_tail_starvation_check_greedy_vs_fair_reserve() {
    let mut g = graph_with_root();
    for i in 0..30 {
        let id = format!("lp:sym:core_{i:02}");
        let mut node = sym_node(&id, LpDomain::Vocab, Band::N5);
        node.prereqs.push(bundle("r", &["lp:sym:r0"]));
        let u = 0.90 - (i as f64) * 0.01;
        node.utility.point = u;
        node.utility.lower = u - 0.05;
        node.utility.upper = u + 0.05;
        add_node(&mut g, node);
        add_prompt(&mut g, &format!("p:core_{i:02}"), &id, &["lp:sym:r0"], &[]);
    }
    for i in 0..2 {
        let id = format!("lp:sym:tail_{i:02}");
        let mut node = sym_node(&id, LpDomain::Grammar, Band::N1);
        node.is_tail = true;
        node.prereqs.push(bundle("r", &["lp:sym:r0"]));
        node.utility.point = 0.02 + (i as f64) * 0.005;
        node.utility.lower = 0.01;
        node.utility.upper = 0.05;
        add_node(&mut g, node);
        add_prompt(&mut g, &format!("p:tail_{i:02}"), &id, &["lp:sym:r0"], &[]);
    }

    // 1. Unreserved greedy inside finite window starves both tail LPs.
    let greedy_window = simulate_frontier_starvation(
        &g,
        &StarvationConfig {
            tail_reserve_every_k: None,
            max_acceptable_tail_lag: 10,
            window_limit: Some(15),
            ..StarvationConfig::default()
        },
    );
    assert!(greedy_window.is_static_simulation_only);
    assert!(!greedy_window.passed);
    assert_eq!(greedy_window.tail_lps_starved_out_of_window.len(), 2);

    // 2. Unreserved greedy over full graph violates lag bound (lag >= 30).
    let greedy_full = simulate_frontier_starvation(
        &g,
        &StarvationConfig {
            tail_reserve_every_k: None,
            max_acceptable_tail_lag: 10,
            window_limit: None,
            ..StarvationConfig::default()
        },
    );
    assert!(!greedy_full.passed);
    assert!(greedy_full.max_tail_lag >= 30);

    // 3. Fair reserve (1 tail slot every 3 steps) bounds lag well below 10.
    let fair = simulate_frontier_starvation(
        &g,
        &StarvationConfig {
            tail_reserve_every_k: Some(3),
            max_acceptable_tail_lag: 10,
            window_limit: Some(15),
            ..StarvationConfig::default()
        },
    );
    assert!(fair.passed, "expected fair reserve to pass: {fair:?}");
    assert_eq!(fair.tail_lps_admitted, 2);
    assert!(fair.max_tail_lag <= 10);
}

#[test]
fn serde_roundtrip_determinism_and_no_gender_field() {
    let mut g_fwd = graph_with_root();
    for i in 0..5 {
        let id = format!("lp:sym:n_{i}");
        let mut node = sym_node(&id, LpDomain::Vocab, Band::N4);
        node.prereqs.push(bundle("r", &["lp:sym:r0"]));
        node.register_profile.speaker_stance = SpeakerStance::SoftEmpathic;
        node.register_profile.addressee_politeness = AddresseePoliteness::Plain;
        add_node(&mut g_fwd, node);
        add_prompt(&mut g_fwd, &format!("p:n_{i}"), &id, &["lp:sym:r0"], &[]);
    }

    let mut g_rev = LpGraph::new(ED, FixtureOrigin::SymbolicFixture);
    for i in (0..5).rev() {
        let id = LpId::from(format!("lp:sym:n_{i}"));
        g_rev.nodes.insert(id.clone(), g_fwd.nodes[&id].clone());
        let pid = PromptId::from(format!("p:n_{i}"));
        g_rev
            .prompts
            .insert(pid.clone(), g_fwd.prompts[&pid].clone());
    }
    let rid = LpId::from("lp:sym:r0");
    g_rev.nodes.insert(rid.clone(), g_fwd.nodes[&rid].clone());
    let rpid = PromptId::from("p:r0");
    g_rev
        .prompts
        .insert(rpid.clone(), g_fwd.prompts[&rpid].clone());

    let json_graph = serde_json::to_string(&g_fwd).unwrap();
    assert!(
        !json_graph.to_ascii_lowercase().contains("gender"),
        "schema must not serialize any gender field"
    );
    let decoded: LpGraph = serde_json::from_str(&json_graph).unwrap();
    assert_eq!(decoded, g_fwd);

    let cfg = SolveConfig::default();
    let rep_fwd = serde_json::to_string(&solve_teachability(&g_fwd, &cfg)).unwrap();
    let rep_rev = serde_json::to_string(&solve_teachability(&g_rev, &cfg)).unwrap();
    assert_eq!(rep_fwd, rep_rev);
}

#[test]
fn provided_scaffold_only_root_bootstrap_and_disconnected_temp_scaffold_guard() {
    // 1. Valid bootstrap starting strictly from a ProvidedScaffold root (no AtomicUtterance root).
    let mut g = LpGraph::new(ED, FixtureOrigin::SymbolicFixture);
    let mut s = sym_node("lp:sym:s", LpDomain::Vocab, Band::N5);
    s.root = Some(RootKind::ProvidedScaffold);
    add_node(&mut g, s);
    add_node(&mut g, sym_node("lp:sym:a", LpDomain::Grammar, Band::N5));
    add_prompt(&mut g, "p:a1", "lp:sym:a", &["lp:sym:s"], &["lp:sym:s"]);
    add_prompt(&mut g, "p:s1", "lp:sym:s", &["lp:sym:a"], &[]);
    add_prompt(&mut g, "p:a2", "lp:sym:a", &["lp:sym:s"], &[]);

    let cfg = SolveConfig::default();
    let rep = solve_teachability(&g, &cfg);
    assert!(rep.teachable, "unexpected blockers: {:?}", rep.blockers);
    assert_eq!(
        rep.mutual_bootstrap_clusters,
        vec![vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:s")]]
    );
    verify_witness(&g, rep.witness.as_ref().unwrap(), &cfg).unwrap();

    // 2. Disconnected island using bare `allow_as_temp_scaffold` (NOT a declared root) must fail.
    let mut g2 = graph_with_root();
    let mut x = sym_node("lp:sym:x", LpDomain::Vocab, Band::N2);
    x.allow_as_temp_scaffold = true;
    add_node(&mut g2, x);
    add_node(&mut g2, sym_node("lp:sym:y", LpDomain::Grammar, Band::N2));
    add_prompt(&mut g2, "p:y1", "lp:sym:y", &["lp:sym:x"], &["lp:sym:x"]);
    add_prompt(&mut g2, "p:x1", "lp:sym:x", &["lp:sym:y"], &[]);
    add_prompt(&mut g2, "p:y2", "lp:sym:y", &["lp:sym:x"], &[]);

    let rep2 = solve_teachability(&g2, &cfg);
    assert!(!rep2.teachable);
    // p:y1 is ignored because bare `allow_as_temp_scaffold` cannot anchor from zero,
    // leaving p:y2 <-> p:x1 as an unsatisfiable prompt-support cycle.
    assert!(rep2.blockers.contains(&Blocker::UnsatisfiableAndOrCycle {
        members: vec![LpId::from("lp:sym:x"), LpId::from("lp:sym:y")],
        cycle_kind: CycleKind::PromptSupport,
        eliminated_or_blockers: Vec::new(),
    }));

    // 3. When y has ONLY p:y1 (no anchored prompt at all), it is explicitly UndeclaredRoot.
    g2.prompts.remove(&PromptId::from("p:y2"));
    let rep3 = solve_teachability(&g2, &cfg);
    assert!(!rep3.teachable);
    assert!(rep3.blockers.contains(&Blocker::UndeclaredRoot {
        lp: LpId::from("lp:sym:y"),
    }));
}

#[test]
fn strict_acyclic_delayed_graduation_and_external_scaffold() {
    let mut g = graph_with_root();
    g.external_scaffolds.insert(ScaffoldId::from("scaff:sym:0"));

    // z unlocks at round 1 unscaffolded; x unlocks at round 1 via external scaffold,
    // then graduates via z; y unlocks at round 2 unscaffolded using x (so y cannot
    // graduate strictly until after x graduates).
    let mut z = sym_node("lp:sym:z", LpDomain::Vocab, Band::N5);
    z.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, z);
    add_prompt(&mut g, "p:z", "lp:sym:z", &["lp:sym:r0"], &[]);

    let mut x = sym_node("lp:sym:x", LpDomain::Grammar, Band::N5);
    x.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, x);
    g.prompts.insert(
        PromptId::from("p:x_ext"),
        PromptRecord {
            id: PromptId::from("p:x_ext"),
            target_lp: LpId::from("lp:sym:x"),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: false,
            required_support: BTreeSet::new(),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: [ScaffoldId::from("scaff:sym:0")].into_iter().collect(),
            scaffolds_target: false,
        },
    );
    add_prompt(&mut g, "p:x_u", "lp:sym:x", &["lp:sym:z"], &[]);

    let mut y = sym_node("lp:sym:y", LpDomain::Grammar, Band::N4);
    y.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, y);
    add_prompt(&mut g, "p:y", "lp:sym:y", &["lp:sym:x"], &[]);

    let strict_cfg = SolveConfig {
        graduation_mode: GraduationMode::StrictAcyclic,
        ..SolveConfig::default()
    };
    let rep = solve_teachability(&g, &strict_cfg);
    assert!(rep.teachable, "unexpected blockers: {:?}", rep.blockers);
    verify_witness(&g, rep.witness.as_ref().unwrap(), &strict_cfg).unwrap();
}

#[test]
fn distinct_intro_prompt_holdout_and_draft_prompt_gates() {
    let mut g = graph_with_root();
    let mut a = sym_node("lp:sym:a", LpDomain::Grammar, Band::N5);
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    a.intro_spec.distinct_intro_prompt_id = Some(PromptId::from("p:ho_intro"));
    add_node(&mut g, a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);
    g.prompts.insert(
        PromptId::from("p:ho_intro"),
        PromptRecord {
            id: PromptId::from("p:ho_intro"),
            target_lp: LpId::from("lp:sym:a"),
            role: PromptRole::Holdout,
            status: ApprovalStatus::Approved,
            is_holdout: true,
            required_support: set_lp(&["lp:sym:r0"]),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );

    let mut b = sym_node("lp:sym:b", LpDomain::Grammar, Band::N5);
    b.prereqs.push(bundle("r", &["lp:sym:r0"]));
    add_node(&mut g, b);
    g.prompts.insert(
        PromptId::from("p:b_draft"),
        PromptRecord {
            id: PromptId::from("p:b_draft"),
            target_lp: LpId::from("lp:sym:b"),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Draft,
            is_holdout: false,
            required_support: set_lp(&["lp:sym:r0"]),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );

    let rep = solve_teachability(&g, &SolveConfig::default());
    assert!(rep.blockers.contains(&Blocker::InvalidIntro {
        lp: LpId::from("lp:sym:a"),
        reason: IntroBlockerReason::DistinctIntroPromptIsHoldout,
    }));
    assert!(rep.blockers.contains(&Blocker::MissingSupportPrompt {
        lp: LpId::from("lp:sym:b"),
        reason: PromptBlockerReason::DraftOrRejectedOnly,
    }));
}

#[test]
fn spec_json_example_deserializes_cleanly() {
    let spec_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/spec/lp-schema.md");
    let content = std::fs::read_to_string(spec_path).expect("read lp-schema.md");
    let start = content.find("```json\n").expect("json fence start") + "```json\n".len();
    let end = content[start..].find("\n```").expect("json fence end") + start;
    let parsed: LpGraph =
        serde_json::from_str(&content[start..end]).expect("spec JSON must match LpGraph schema");
    assert_eq!(parsed.schema_version, SCHEMA_VERSION);
    assert_eq!(parsed.fixture_origin, FixtureOrigin::SymbolicFixture);
    assert_eq!(parsed.nodes.len(), 1);
}
