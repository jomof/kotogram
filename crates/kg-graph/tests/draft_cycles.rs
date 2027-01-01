#![forbid(unsafe_code)]

//! Integration tests for draft-graph structural cycle detection (`detect_draft_cycles`
//! and `GraphAuditReport::draft_structural_cycles`).
//!
//! Synthetic fixtures contain strictly opaque symbolic tokens (zero learner-facing prose).

use kg_graph::{
    ApprovalStatus, AuditConfig, Band, Blocker, ContrastAxis, CycleKind, DraftStructuralCycle,
    EditionId, EvidenceKind, EvidenceRules, FixtureOrigin, GraduationMode, GraphAuditReport,
    IntroSpec, IntroStatus, Lineage, LpDomain, LpGraph, LpId, LpKind, LpNode, PrereqBundle,
    ProductionContrast, PromptId, PromptRecord, PromptRole, RegisterProfile, RootKind, ScaffoldId,
    SolveConfig, SpanKind, SpanRequirement, UtilityEstimate, WitnessVerificationStatus,
    audit_graph, audit_graph_file, detect_draft_cycles, emit_audit_report_json,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const UNRATIFIED_ED: &str = "unratified-draft-cycles";

const MIN_STAGED_PACKS: usize = 18;
const MIN_UNIQUE_STAGED_LPS: usize = 347;
const MIN_STAGED_PROMPTS: usize = 1418;

/// The 4 planned Batch 0 sentence-pooling LP overlaps (canonical node definition
/// lives in the listed support pack; prompts from both packs are pooled).
const BATCH0_PLANNED_OVERLAPS: &[(&str, &str)] = &[
    ("lp:gram.ni.passive-agent", "starter"),
    ("lp:gram.ni.source-giver", "starter"),
    ("lp:gram.no.noun-link", "p2a"),
    ("lp:gram.passive.adversative-indirect", "starter"),
];

/// The 14 planned Day-1 `atomic-roots-v2` overlay LP overlaps (Principal Ruling
/// D10 Option 1; `lp:lex.sensei` remains held). Canonical node definitions match
/// the listed base support pack verbatim; `probe_atomic` prompts are pooled.
const ATOMIC_ROOTS_V2_PLANNED_OVERLAPS: &[(&str, &str)] = &[
    ("lp:disc.arigatou-gozaimasu.polite-thanks", "starter"),
    ("lp:disc.konnichiwa.hello-daytime", "starter"),
    ("lp:disc.sumimasen.excuse-me-sorry", "starter"),
    ("lp:lex.mizu.water", "starter"),
    ("lp:lex.nomu.drink", "starter"),
    ("lp:lex.ame.rain", "p2a"),
    ("lp:lex.ashita.tomorrow", "p2a"),
    ("lp:lex.hon.book", "p2a"),
    ("lp:lex.isogashii.busy", "p2a"),
    ("lp:lex.kau.buy", "p2a"),
    ("lp:lex.miru.watch", "p2a"),
    ("lp:lex.neru.sleep", "p2a"),
    ("lp:lex.ocha.tea", "p2a"),
    ("lp:lex.yomu.read", "p2a"),
];

/// The 39 planned D51 `keystone-bypass-wave1` sentence-pooling LP overlaps
/// (canonical node definitions match the listed home pack verbatim; `bypass_1`
/// prompts are pooled alongside the home pack prompts).
const KEYSTONE_BYPASS_WAVE1_PLANNED_OVERLAPS: &[(&str, &str)] = &[
    ("lp:gram.ga.stative-object", "batch15"),
    ("lp:lex.tonari.next-to", "batch38"),
    ("lp:morph.i-adj.adv-ku", "batch7"),
    ("lp:gram.te-kudasai.polite-request", "batch36"),
    ("lp:gram.de.means-instrument", "batch11"),
    ("lp:lex.kore.this-thing", "batch2"),
    ("lp:morph.dict.godan", "batch1"),
    ("lp:lex.omoi.heavy", "vocab-wave2"),
    ("lp:gram.wa.contrastive", "batch8"),
    ("lp:gram.made.continuous-endpoint", "batch11"),
    ("lp:gram.e.direction", "batch38"),
    ("lp:gram.te.casual-request", "batch0"),
    ("lp:lex.ookii.big", "vocab-wave2"),
    ("lp:lex.suru.time-passes", "d22-orphans"),
    ("lp:lex.noru.board", "vocab-wave4"),
    ("lp:lex.ato.another-amount", "batch36"),
    ("lp:lex.au.meet", "vocab-wave3"),
    ("lp:lex.mou.one-more", "batch42"),
    ("lp:lex.ki-ni-suru.mind", "batch21"),
    ("lp:lex.naka.inside", "batch41"),
    ("lp:morph.plain-neg-past.nakatta", "batch33"),
    ("lp:lex.suru.cost", "batch9"),
    ("lp:lex.suru.play-sport", "batch9"),
    ("lp:gram.ni-suru.decide-on", "batch3"),
    ("lp:morph.polite-vol.mashou", "batch41"),
    ("lp:lex.mieru.be-visible", "batch11"),
    ("lp:gram.de.cause-reason", "batch11"),
    ("lp:lex.hitori-de.alone", "batch6"),
    ("lp:lex.mae.front", "batch41"),
    ("lp:gram.kara.because", "batch4"),
    ("lp:gram.ni.purpose", "batch22"),
    ("lp:lex.motto.more", "batch5"),
    ("lp:lex.deru.come-out", "vocab-wave3"),
    ("lp:gram.to.and", "batch9"),
    ("lp:morph.copula-desu.past", "d31-morph-split"),
    ("lp:gram.volitional-ka.shall-we", "batch23"),
    ("lp:morph.i-adj.kunai-negative", "batch0"),
    ("lp:morph.chain.desiderative-tai", "batch13"),
    ("lp:gram.te-mo-ii.permission", "batch22"),
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn lp_set(items: &[&str]) -> BTreeSet<LpId> {
    items.iter().map(|s| LpId::from(*s)).collect()
}

fn draft_node(id: &str) -> LpNode {
    LpNode {
        id: LpId::from(id),
        slug: id.replace([':', '.'], "-"),
        edition: EditionId::from(UNRATIFIED_ED),
        domain: LpDomain::Grammar,
        kind: LpKind::Grammar,
        band: Band::N5,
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
        intro_spec: IntroSpec {
            status: IntroStatus::Draft,
            intro_id: None,
            content_ref: None,
            author_model_family: None,
            author_id: None,
            reviewer_id: None,
            distinct_intro_prompt_id: None,
        },
        lineage: Lineage::created(),
        source_provenance: None,
    }
}

fn bundle(bid: &str, req: &[&str]) -> PrereqBundle {
    PrereqBundle {
        bundle_id: bid.to_owned(),
        required: lp_set(req),
        rationale_tag: None,
    }
}

fn add_draft_prompt(
    g: &mut LpGraph,
    pid: &str,
    target: &str,
    role: PromptRole,
    req: &[&str],
    scaff: &[&str],
) {
    g.prompts.insert(
        PromptId::from(pid),
        PromptRecord {
            id: PromptId::from(pid),
            target_lp: LpId::from(target),
            role,
            status: ApprovalStatus::Draft,
            is_holdout: role == PromptRole::Holdout,
            required_support: lp_set(req),
            scaffolded_support: lp_set(scaff),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );
}

fn draft_graph_with_root() -> LpGraph {
    let mut g = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r = draft_node("lp:sym:r0");
    r.root = Some(RootKind::AtomicUtterance);
    g.nodes.insert(r.id.clone(), r);
    add_draft_prompt(
        &mut g,
        "p:r0",
        "lp:sym:r0",
        PromptRole::ImmediateProbe,
        &[],
        &[],
    );
    g
}

fn assert_strict_cycle_blind_and_untrusted(report: &GraphAuditReport) {
    assert!(!report.passed, "draft graph must never pass audit");
    assert!(
        !report.rubric_eligible,
        "draft graph must never be rubric-eligible"
    );
    assert!(!report.report.teachable);
    assert!(report.report.witness.is_none());
    assert_eq!(
        report.witness_verification,
        WitnessVerificationStatus::SkippedNotTeachable
    );
    assert!(
        !report
            .report
            .blockers
            .iter()
            .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. })),
        "strict solver excludes draft nodes from report.blockers cycle diagnostics"
    );
}

fn assert_ratified_partial_graph_unblocked(report: &GraphAuditReport, expected_edition: &str) {
    assert_eq!(report.edition.as_str(), expected_edition);
    assert!(report.rubric_eligible);
    assert!(report.draft_structural_cycles.is_empty());
    assert!(
        !report
            .report
            .blockers
            .iter()
            .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. })),
        "ratified staged graph must have 0 UnsatisfiableAndOrCycle blockers"
    );
}

fn discover_staged_packs(staged_dir: &Path) -> Vec<String> {
    let entries = fs::read_dir(staged_dir)
        .unwrap_or_else(|e| panic!("failed to read staged dir {}: {e}", staged_dir.display()));
    let mut packs = Vec::new();

    for entry in entries {
        let entry = entry
            .unwrap_or_else(|e| panic!("failed to inspect entry in {}: {e}", staged_dir.display()));
        let path = entry.path();
        let meta = fs::metadata(&path)
            .unwrap_or_else(|e| panic!("failed to stat {}: {e}", path.display()));
        if !meta.is_dir() {
            continue;
        }
        let os_name = entry.file_name();
        let name = os_name
            .to_str()
            .unwrap_or_else(|| panic!("non-UTF-8 staged pack directory name: {os_name:?}"));
        let graph_path = path.join("lp-graph.json");
        match fs::metadata(&graph_path) {
            Ok(graph_meta) => {
                assert!(
                    graph_meta.is_file(),
                    "staged pack `{name}` lp-graph.json is not a regular file"
                );
                packs.push(name.to_owned());
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => panic!("failed to stat {}: {err}", graph_path.display()),
        }
    }

    packs.sort();
    assert!(
        !packs.is_empty(),
        "no staged packs containing lp-graph.json found in {}",
        staged_dir.display()
    );
    packs
}

fn load_staged_graph(pack: &str) -> LpGraph {
    let path = repo_root().join(format!("data/staged/{pack}/lp-graph.json"));
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()))
}

#[derive(Clone, Copy)]
enum OverlapPolicy {
    KeepSupportPack,
    KeepBatch0,
    UnionBundles,
}

fn build_merged_staged_graph(packs: &BTreeMap<String, LpGraph>, policy: OverlapPolicy) -> LpGraph {
    let overlap_map: BTreeMap<&str, &str> = BATCH0_PLANNED_OVERLAPS
        .iter()
        .chain(ATOMIC_ROOTS_V2_PLANNED_OVERLAPS.iter())
        .chain(KEYSTONE_BYPASS_WAVE1_PLANNED_OVERLAPS.iter())
        .copied()
        .collect();
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut seen_overlaps = BTreeSet::new();

    for (pack_name, graph) in packs {
        merged
            .external_scaffolds
            .extend(graph.external_scaffolds.iter().cloned());

        for (lp_id, node) in &graph.nodes {
            if let Some(existing) = merged.nodes.get_mut(lp_id) {
                let canonical_support = overlap_map
                    .get(lp_id.as_str())
                    .copied()
                    .unwrap_or_else(|| panic!("unexpected LP overlap `{lp_id}` in `{pack_name}`"));
                seen_overlaps.insert(lp_id.as_str().to_owned());
                match policy {
                    OverlapPolicy::KeepSupportPack => {
                        if pack_name.as_str() == canonical_support {
                            *existing = node.clone();
                        }
                    }
                    OverlapPolicy::KeepBatch0 => {
                        if pack_name == "batch0" {
                            *existing = node.clone();
                        }
                    }
                    OverlapPolicy::UnionBundles => {
                        let mut existing_sets: BTreeSet<BTreeSet<LpId>> = existing
                            .prereqs
                            .iter()
                            .map(|b| b.required.clone())
                            .collect();
                        for b in &node.prereqs {
                            if existing_sets.insert(b.required.clone()) {
                                let mut cloned = b.clone();
                                cloned.bundle_id = format!("{pack_name}_{}", cloned.bundle_id);
                                existing.prereqs.push(cloned);
                            }
                        }
                    }
                }
            } else {
                merged.nodes.insert(lp_id.clone(), node.clone());
            }
        }

        for (prompt_id, prompt) in &graph.prompts {
            let prev = merged.prompts.insert(prompt_id.clone(), prompt.clone());
            assert!(
                prev.is_none(),
                "unexpected prompt ID collision `{prompt_id}` in `{pack_name}`"
            );
        }
    }

    let expected_overlaps: BTreeSet<String> = overlap_map.keys().map(|s| (*s).to_owned()).collect();
    assert_eq!(seen_overlaps, expected_overlaps);
    merged
}

#[test]
fn planted_draft_prereq_cycles_are_caught_without_granting_teachability() {
    // Two-node AND prerequisite cycle: A <-> B (with AND external edge to root r0).
    let mut g_pair = draft_graph_with_root();
    let mut a = draft_node("lp:sym:a");
    a.prereqs.push(bundle("both", &["lp:sym:b", "lp:sym:r0"]));
    g_pair.nodes.insert(a.id.clone(), a);
    add_draft_prompt(
        &mut g_pair,
        "p:a",
        "lp:sym:a",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );
    let mut b = draft_node("lp:sym:b");
    b.prereqs.push(bundle("need_a", &["lp:sym:a"]));
    g_pair.nodes.insert(b.id.clone(), b);
    add_draft_prompt(
        &mut g_pair,
        "p:b",
        "lp:sym:b",
        PromptRole::DelayedReview,
        &["lp:sym:r0"],
        &[],
    );

    let expected_pair = vec![DraftStructuralCycle {
        members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: Vec::new(),
    }];
    assert_eq!(detect_draft_cycles(&g_pair), expected_pair);
    let audit_pair = audit_graph(&g_pair, &AuditConfig::default());
    assert_eq!(audit_pair.draft_structural_cycles, expected_pair);
    assert_strict_cycle_blind_and_untrusted(&audit_pair);

    // StrictAcyclic mode must also report the draft cycle.
    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    assert_eq!(
        audit_graph(&g_pair, &strict_cfg).draft_structural_cycles,
        expected_pair
    );

    // Self-loop: A -> A (even with zero prompts written yet).
    let mut g_self = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut s = draft_node("lp:sym:self");
    s.prereqs.push(bundle("self_loop", &["lp:sym:self"]));
    g_self.nodes.insert(s.id.clone(), s);

    let expected_self = vec![DraftStructuralCycle {
        members: vec![LpId::from("lp:sym:self")],
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: Vec::new(),
    }];
    assert_eq!(detect_draft_cycles(&g_self), expected_self);
    let audit_self = audit_graph(&g_self, &AuditConfig::default());
    assert_eq!(audit_self.draft_structural_cycles, expected_self);
    assert_strict_cycle_blind_and_untrusted(&audit_self);

    // SCC with dead OR-branch (both an empty malformed bundle and a branch to a dead
    // node whose only bundle is empty, plus a redundant branch staying inside the SCC).
    let mut g_dead_or = draft_graph_with_root();
    let mut dead_c = draft_node("lp:sym:dead_c");
    dead_c.prereqs.push(bundle("empty_only", &[]));
    g_dead_or.nodes.insert(dead_c.id.clone(), dead_c);
    add_draft_prompt(
        &mut g_dead_or,
        "p:dead_c",
        "lp:sym:dead_c",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );

    let mut x = draft_node("lp:sym:x");
    x.prereqs.push(bundle("via_y", &["lp:sym:y"]));
    x.prereqs
        .push(bundle("via_y_and_root", &["lp:sym:y", "lp:sym:r0"]));
    x.prereqs.push(bundle("malformed_empty", &[]));
    x.prereqs.push(bundle("via_dead_c", &["lp:sym:dead_c"]));
    g_dead_or.nodes.insert(x.id.clone(), x);
    add_draft_prompt(
        &mut g_dead_or,
        "p:x",
        "lp:sym:x",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );

    let mut y = draft_node("lp:sym:y");
    y.prereqs.push(bundle("via_x", &["lp:sym:x"]));
    g_dead_or.nodes.insert(y.id.clone(), y);
    add_draft_prompt(
        &mut g_dead_or,
        "p:y",
        "lp:sym:y",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );

    let expected_dead_or = vec![DraftStructuralCycle {
        members: vec![LpId::from("lp:sym:x"), LpId::from("lp:sym:y")],
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: vec![LpId::from("lp:sym:dead_c")],
    }];
    assert_eq!(detect_draft_cycles(&g_dead_or), expected_dead_or);
    let audit_dead_or = audit_graph(&g_dead_or, &AuditConfig::default());
    assert_eq!(audit_dead_or.draft_structural_cycles, expected_dead_or);
    assert_strict_cycle_blind_and_untrusted(&audit_dead_or);

    // Prereq cycle is NOT masked when a member's only prompt depends on a dead empty-bundle node.
    let mut g_masked = draft_graph_with_root();
    let mut dead_p = draft_node("lp:sym:dead_p");
    dead_p.prereqs.push(bundle("empty_only", &[]));
    g_masked.nodes.insert(dead_p.id.clone(), dead_p);
    let mut m1 = draft_node("lp:sym:m1");
    m1.prereqs.push(bundle("need_m2", &["lp:sym:m2"]));
    g_masked.nodes.insert(m1.id.clone(), m1);
    add_draft_prompt(
        &mut g_masked,
        "p:m1",
        "lp:sym:m1",
        PromptRole::ImmediateProbe,
        &["lp:sym:dead_p"],
        &[],
    );
    let mut m2 = draft_node("lp:sym:m2");
    m2.prereqs.push(bundle("need_m1", &["lp:sym:m1"]));
    g_masked.nodes.insert(m2.id.clone(), m2);
    add_draft_prompt(
        &mut g_masked,
        "p:m2",
        "lp:sym:m2",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );
    assert_eq!(
        detect_draft_cycles(&g_masked),
        vec![DraftStructuralCycle {
            members: vec![LpId::from("lp:sym:m1"), LpId::from("lp:sym:m2")],
            cycle_kind: CycleKind::Prereq,
            eliminated_or_blockers: Vec::new(),
        }]
    );
}

#[test]
fn valid_or_escape_and_downstream_or_escape_do_not_false_positive() {
    let mut g = draft_graph_with_root();
    let mut a = draft_node("lp:sym:a");
    a.prereqs.push(bundle("via_b", &["lp:sym:b"]));
    a.prereqs.push(bundle("escape_root", &["lp:sym:r0"]));
    g.nodes.insert(a.id.clone(), a);
    add_draft_prompt(
        &mut g,
        "p:a",
        "lp:sym:a",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );

    let mut b = draft_node("lp:sym:b");
    b.prereqs.push(bundle("via_a", &["lp:sym:a"]));
    g.nodes.insert(b.id.clone(), b);
    add_draft_prompt(
        &mut g,
        "p:b",
        "lp:sym:b",
        PromptRole::ImmediateProbe,
        &["lp:sym:a"],
        &[],
    );

    assert!(detect_draft_cycles(&g).is_empty());
    let audit = audit_graph(&g, &AuditConfig::default());
    assert!(audit.draft_structural_cycles.is_empty());
    assert_strict_cycle_blind_and_untrusted(&audit);

    // Acyclic JSON report must omit `draft_structural_cycles` for backwards compatibility.
    let raw_json = emit_audit_report_json(&g, &AuditConfig::default(), false).unwrap();
    assert!(!raw_json.contains("draft_structural_cycles"));
    let decoded: GraphAuditReport = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(decoded, audit);

    // Downstream SCC {c, d} with OR-escape to dead root-cause cycle {p, q} is NOT blamed;
    // downstream SCC {e, f} with AND dependency on p IS an independent root-cause cycle.
    let mut g_down = draft_graph_with_root();
    for (id, bundles) in [
        ("lp:sym:p", vec![bundle("b", &["lp:sym:q"])]),
        ("lp:sym:q", vec![bundle("b", &["lp:sym:p"])]),
        (
            "lp:sym:c",
            vec![bundle("d", &["lp:sym:d"]), bundle("esc", &["lp:sym:p"])],
        ),
        ("lp:sym:d", vec![bundle("c", &["lp:sym:c"])]),
        ("lp:sym:e", vec![bundle("both", &["lp:sym:f", "lp:sym:p"])]),
        ("lp:sym:f", vec![bundle("e", &["lp:sym:e"])]),
    ] {
        let mut node = draft_node(id);
        node.prereqs = bundles;
        g_down.nodes.insert(node.id.clone(), node);
        add_draft_prompt(
            &mut g_down,
            &format!("p:{id}"),
            id,
            PromptRole::ImmediateProbe,
            &["lp:sym:r0"],
            &[],
        );
    }
    let found = detect_draft_cycles(&g_down);
    let members: Vec<&[LpId]> = found.iter().map(|c| c.members.as_slice()).collect();
    assert_eq!(
        members,
        vec![
            &[LpId::from("lp:sym:e"), LpId::from("lp:sym:f")][..],
            &[LpId::from("lp:sym:p"), LpId::from("lp:sym:q")][..],
        ]
    );
}

#[test]
fn draft_prompt_support_mixed_holdout_and_scaffold_semantics() {
    // Pure draft prompt-support cycle; holdout and intro-only prompts must NOT break it.
    let mut g_sup = draft_graph_with_root();
    g_sup
        .external_scaffolds
        .insert(ScaffoldId::from("ext:sym:anchor"));
    g_sup
        .nodes
        .insert(LpId::from("lp:sym:a"), draft_node("lp:sym:a"));
    g_sup
        .nodes
        .insert(LpId::from("lp:sym:b"), draft_node("lp:sym:b"));
    add_draft_prompt(
        &mut g_sup,
        "p:a",
        "lp:sym:a",
        PromptRole::ImmediateProbe,
        &["lp:sym:b"],
        &[],
    );
    add_draft_prompt(
        &mut g_sup,
        "p:b",
        "lp:sym:b",
        PromptRole::DelayedReview,
        &["lp:sym:a"],
        &[],
    );
    // Holdout escape with no in-graph support must be ignored (holdout wall).
    add_draft_prompt(
        &mut g_sup,
        "p:a_holdout",
        "lp:sym:a",
        PromptRole::Holdout,
        &["lp:sym:r0"],
        &[],
    );
    // Intro-only and rejected prompts must also be ignored.
    add_draft_prompt(
        &mut g_sup,
        "p:a_intro",
        "lp:sym:a",
        PromptRole::IntroOnly,
        &["lp:sym:r0"],
        &[],
    );
    add_draft_prompt(
        &mut g_sup,
        "p:a_rejected",
        "lp:sym:a",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );
    g_sup
        .prompts
        .get_mut(&PromptId::from("p:a_rejected"))
        .unwrap()
        .status = ApprovalStatus::Rejected;

    assert_eq!(
        detect_draft_cycles(&g_sup),
        vec![DraftStructuralCycle {
            members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
            cycle_kind: CycleKind::PromptSupport,
            eliminated_or_blockers: Vec::new(),
        }]
    );

    // Mixed draft prereq + prompt-support cycle.
    let mut g_mixed = draft_graph_with_root();
    let mut ma = draft_node("lp:sym:a");
    ma.prereqs.push(bundle("need_b", &["lp:sym:b"]));
    g_mixed.nodes.insert(ma.id.clone(), ma);
    add_draft_prompt(
        &mut g_mixed,
        "p:a",
        "lp:sym:a",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );
    g_mixed
        .nodes
        .insert(LpId::from("lp:sym:b"), draft_node("lp:sym:b"));
    add_draft_prompt(
        &mut g_mixed,
        "p:b",
        "lp:sym:b",
        PromptRole::ImmediateProbe,
        &["lp:sym:a"],
        &[],
    );
    assert_eq!(
        detect_draft_cycles(&g_mixed),
        vec![DraftStructuralCycle {
            members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
            cycle_kind: CycleKind::Mixed,
            eliminated_or_blockers: Vec::new(),
        }]
    );

    // Valid mutual bootstrap via allowed temp scaffold is NOT flagged; disabling
    // `allow_as_temp_scaffold` turns it into a PromptSupport cycle.
    let mut g_boot = draft_graph_with_root();
    let mut ba = draft_node("lp:sym:a");
    ba.prereqs.push(bundle("r", &["lp:sym:r0"]));
    g_boot.nodes.insert(ba.id.clone(), ba);
    let mut bb = draft_node("lp:sym:b");
    bb.prereqs.push(bundle("r", &["lp:sym:r0"]));
    bb.allow_as_temp_scaffold = true;
    g_boot.nodes.insert(bb.id.clone(), bb);
    add_draft_prompt(
        &mut g_boot,
        "p:a_scaff",
        "lp:sym:a",
        PromptRole::ImmediateProbe,
        &["lp:sym:b"],
        &["lp:sym:b"],
    );
    add_draft_prompt(
        &mut g_boot,
        "p:b_unscaff",
        "lp:sym:b",
        PromptRole::ImmediateProbe,
        &["lp:sym:a"],
        &[],
    );
    assert!(detect_draft_cycles(&g_boot).is_empty());

    g_boot
        .nodes
        .get_mut(&LpId::from("lp:sym:b"))
        .unwrap()
        .allow_as_temp_scaffold = false;
    assert_eq!(
        detect_draft_cycles(&g_boot),
        vec![DraftStructuralCycle {
            members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
            cycle_kind: CycleKind::PromptSupport,
            eliminated_or_blockers: Vec::new(),
        }]
    );

    // Mixed intro statuses (Approved <-> Draft, Missing <-> Quarantined) are all checked.
    let mut g_statuses = draft_graph_with_root();
    let mut s1 = draft_node("lp:sym:s1");
    s1.intro_spec.status = IntroStatus::Approved;
    s1.prereqs.push(bundle("b", &["lp:sym:s2"]));
    let mut s2 = draft_node("lp:sym:s2");
    s2.intro_spec.status = IntroStatus::Draft;
    s2.prereqs.push(bundle("b", &["lp:sym:s1"]));
    let mut s3 = draft_node("lp:sym:s3");
    s3.intro_spec.status = IntroStatus::Missing;
    s3.prereqs.push(bundle("b", &["lp:sym:s4"]));
    let mut s4 = draft_node("lp:sym:s4");
    s4.intro_spec.status = IntroStatus::Quarantined;
    s4.prereqs.push(bundle("b", &["lp:sym:s3"]));
    for node in [s1, s2, s3, s4] {
        g_statuses.nodes.insert(node.id.clone(), node);
    }
    assert_eq!(
        detect_draft_cycles(&g_statuses),
        vec![
            DraftStructuralCycle {
                members: vec![LpId::from("lp:sym:s1"), LpId::from("lp:sym:s2")],
                cycle_kind: CycleKind::Prereq,
                eliminated_or_blockers: Vec::new(),
            },
            DraftStructuralCycle {
                members: vec![LpId::from("lp:sym:s3"), LpId::from("lp:sym:s4")],
                cycle_kind: CycleKind::Prereq,
                eliminated_or_blockers: Vec::new(),
            },
        ]
    );
}

#[test]
fn partial_pack_missing_refs_catch_and_cycles_without_flagging_or_escapes() {
    // AND alongside an out-of-graph missing ref must STILL be caught.
    let mut g_and = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut a = draft_node("lp:sym:a");
    a.prereqs
        .push(bundle("b0", &["lp:sym:b", "lp:sym:unstaged_other_pack"]));
    let mut b = draft_node("lp:sym:b");
    b.prereqs.push(bundle("b0", &["lp:sym:a"]));
    g_and.nodes.insert(a.id.clone(), a);
    g_and.nodes.insert(b.id.clone(), b);
    assert_eq!(
        detect_draft_cycles(&g_and),
        vec![DraftStructuralCycle {
            members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
            cycle_kind: CycleKind::Prereq,
            eliminated_or_blockers: Vec::new(),
        }]
    );

    // Separate OR-bundle referencing an out-of-graph LP is an external OR-escape
    // until that pack is merged in.
    let mut g_or = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut oa = draft_node("lp:sym:a");
    oa.prereqs.push(bundle("b0", &["lp:sym:b"]));
    oa.prereqs
        .push(bundle("b1", &["lp:sym:unstaged_other_pack"]));
    let mut ob = draft_node("lp:sym:b");
    ob.prereqs.push(bundle("b0", &["lp:sym:a"]));
    g_or.nodes.insert(oa.id.clone(), oa);
    g_or.nodes.insert(ob.id.clone(), ob);
    assert!(detect_draft_cycles(&g_or).is_empty());

    // Once the unstaged LP is merged in and requires `a`, the 3-node cycle is caught.
    let mut ext = draft_node("lp:sym:unstaged_other_pack");
    ext.prereqs.push(bundle("b0", &["lp:sym:a"]));
    g_or.nodes.insert(ext.id.clone(), ext);
    assert_eq!(
        detect_draft_cycles(&g_or),
        vec![DraftStructuralCycle {
            members: vec![
                LpId::from("lp:sym:a"),
                LpId::from("lp:sym:b"),
                LpId::from("lp:sym:unstaged_other_pack"),
            ],
            cycle_kind: CycleKind::Prereq,
            eliminated_or_blockers: Vec::new(),
        }]
    );
}

#[test]
fn all_staged_packs_individually_and_merged_have_zero_draft_cycles() {
    let staged_dir = repo_root().join("data/staged");
    let pack_names = discover_staged_packs(&staged_dir);
    assert!(
        pack_names.windows(2).all(|w| w[0] < w[1]),
        "discovered staged packs must be strictly sorted lexicographically: {pack_names:?}"
    );
    assert!(
        pack_names.len() >= MIN_STAGED_PACKS,
        "expected at least {MIN_STAGED_PACKS} staged packs in {}, found {}: {pack_names:?}",
        staged_dir.display(),
        pack_names.len()
    );

    let mut packs = BTreeMap::new();
    let mut total_per_pack_lps = 0usize;
    let mut total_prompts = 0usize;

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };

    for pack in &pack_names {
        let path = staged_dir.join(pack).join("lp-graph.json");
        let graph = load_staged_graph(pack);
        assert!(!graph.nodes.is_empty(), "{pack} must contain LPs");
        assert!(!graph.prompts.is_empty(), "{pack} must contain prompts");
        total_per_pack_lps += graph.nodes.len();
        total_prompts += graph.prompts.len();

        let cycles = detect_draft_cycles(&graph);
        assert!(
            cycles.is_empty(),
            "staged pack `{pack}` has draft structural cycles: {cycles:?}"
        );

        let expected_edition = "v1.1.0";
        let report_default = audit_graph_file(&path, &AuditConfig::default())
            .unwrap_or_else(|e| panic!("audit_graph_file({pack}) failed: {e}"));
        assert!(report_default.draft_structural_cycles.is_empty());
        assert_ratified_partial_graph_unblocked(&report_default, expected_edition);

        let report_strict = audit_graph(&graph, &strict_cfg);
        assert!(report_strict.draft_structural_cycles.is_empty());
        assert_ratified_partial_graph_unblocked(&report_strict, expected_edition);

        packs.insert(pack.clone(), graph);
    }

    // The 4 planned Batch 0 overlaps, 14 atomic-roots-v2 overlaps, and 39
    // keystone-bypass-wave1 overlaps reduce the unique LP count; prompt IDs never collide.
    let expected_unique_lps = total_per_pack_lps
        - BATCH0_PLANNED_OVERLAPS.len()
        - ATOMIC_ROOTS_V2_PLANNED_OVERLAPS.len()
        - KEYSTONE_BYPASS_WAVE1_PLANNED_OVERLAPS.len();
    assert!(
        expected_unique_lps >= MIN_UNIQUE_STAGED_LPS,
        "unexpected staged unique LP drop: got {expected_unique_lps}, expected >= {MIN_UNIQUE_STAGED_LPS}"
    );
    assert!(
        total_prompts >= MIN_STAGED_PROMPTS,
        "unexpected staged prompt drop: got {total_prompts}, expected >= {MIN_STAGED_PROMPTS}"
    );

    for (label, policy) in [
        ("keep_support_pack", OverlapPolicy::KeepSupportPack),
        ("keep_batch0", OverlapPolicy::KeepBatch0),
        ("union_bundles", OverlapPolicy::UnionBundles),
    ] {
        let merged = build_merged_staged_graph(&packs, policy);
        assert_eq!(
            merged.nodes.len(),
            expected_unique_lps,
            "{label} unique LP count"
        );
        assert_eq!(
            merged.prompts.len(),
            total_prompts,
            "{label} unique prompt count"
        );

        let cycles = detect_draft_cycles(&merged);
        assert!(
            cycles.is_empty(),
            "merged {}-pack graph ({label}) has draft structural cycles: {cycles:?}",
            packs.len()
        );
        let audit = audit_graph(&merged, &AuditConfig::default());
        assert!(audit.draft_structural_cycles.is_empty());
        assert_ratified_partial_graph_unblocked(&audit, "v1.1.0");
    }

    // Regression probe on a real partial staged pack: planting a 2-node cycle on
    // two `batch0` nodes whose existing bundles contain missing cross-pack refs
    // MUST still be caught in `draft_structural_cycles`.
    let mut batch0 = load_staged_graph("batch0");
    let first_two: Vec<LpId> = batch0.nodes.keys().take(2).cloned().collect();
    let (id_a, id_b) = (first_two[0].clone(), first_two[1].clone());
    for bundle in &mut batch0.nodes.get_mut(&id_a).unwrap().prereqs {
        bundle.required.insert(id_b.clone());
    }
    for bundle in &mut batch0.nodes.get_mut(&id_b).unwrap().prereqs {
        bundle.required.insert(id_a.clone());
    }
    let planted_audit = audit_graph(&batch0, &AuditConfig::default());
    assert!(!planted_audit.passed);
    assert!(
        planted_audit.draft_structural_cycles.iter().any(|c| {
            c.members == vec![id_a.clone(), id_b.clone()] && c.cycle_kind == CycleKind::Prereq
        }),
        "expected planted cycle [{id_a}, {id_b}] in {:?}",
        planted_audit.draft_structural_cycles
    );
}

#[test]
fn planted_cross_pack_batch0_batch9_draft_cycle_is_caught() {
    let staged_dir = repo_root().join("data/staged");
    let pack_names = discover_staged_packs(&staged_dir);
    assert!(
        pack_names.len() >= MIN_STAGED_PACKS,
        "expected at least {MIN_STAGED_PACKS} staged packs, found {}",
        pack_names.len()
    );

    let mut packs: BTreeMap<String, LpGraph> = pack_names
        .iter()
        .map(|pack| (pack.clone(), load_staged_graph(pack)))
        .collect();

    let planned_overlaps: BTreeSet<&str> = BATCH0_PLANNED_OVERLAPS
        .iter()
        .map(|(lp_id, _)| *lp_id)
        .collect();

    let b0_lp = packs
        .get("batch0")
        .expect("batch0 pack must be discovered")
        .nodes
        .iter()
        .find(|(id, node)| {
            !planned_overlaps.contains(id.as_str())
                && node.root.is_none()
                && !node.prereqs.is_empty()
        })
        .map(|(id, _)| id.clone())
        .expect("batch0 must contain a non-overlapping, non-root LP with prereqs");

    let b9_lp = packs
        .get("batch9")
        .expect("batch9 pack must be discovered")
        .nodes
        .iter()
        .find(|(id, node)| {
            !planned_overlaps.contains(id.as_str())
                && node.root.is_none()
                && !node.prereqs.is_empty()
        })
        .map(|(id, _)| id.clone())
        .expect("batch9 must contain a non-overlapping, non-root LP with prereqs");

    assert_ne!(b0_lp, b9_lp);

    {
        let batch0 = packs.get_mut("batch0").expect("batch0 pack");
        for prereq in &mut batch0.nodes.get_mut(&b0_lp).unwrap().prereqs {
            prereq.required.insert(b9_lp.clone());
        }
        // In isolation, the cross-pack edge targets an out-of-graph LP, so per-pack
        // analysis alone cannot see the cross-pack cycle.
        assert!(
            detect_draft_cycles(batch0).is_empty(),
            "batch0 in isolation must not falsely flag an external cross-pack ref"
        );
    }

    {
        let batch9 = packs.get_mut("batch9").expect("batch9 pack");
        for prereq in &mut batch9.nodes.get_mut(&b9_lp).unwrap().prereqs {
            prereq.required.insert(b0_lp.clone());
        }
        assert!(
            detect_draft_cycles(batch9).is_empty(),
            "batch9 in isolation must not falsely flag an external cross-pack ref"
        );
    }

    let mut expected_members = vec![b0_lp, b9_lp];
    expected_members.sort();
    let expected_cycle = vec![DraftStructuralCycle {
        members: expected_members,
        cycle_kind: CycleKind::Prereq,
        eliminated_or_blockers: Vec::new(),
    }];

    for policy in [
        OverlapPolicy::KeepSupportPack,
        OverlapPolicy::KeepBatch0,
        OverlapPolicy::UnionBundles,
    ] {
        let merged = build_merged_staged_graph(&packs, policy);
        assert_eq!(detect_draft_cycles(&merged), expected_cycle);
        let audit = audit_graph(&merged, &AuditConfig::default());
        assert_eq!(audit.draft_structural_cycles, expected_cycle);
        assert!(!audit.passed);
        assert!(
            audit
                .report
                .blockers
                .iter()
                .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. })),
            "ratified merged graph must also report planted cycle in blockers"
        );
    }
}

#[test]
fn atomic_utterance_with_additional_support_prompt_has_no_false_cycle() {
    let mut g = draft_graph_with_root();
    let mut w1 = draft_node("lp:sym:w1");
    w1.prereqs.push(bundle("need_r0", &["lp:sym:r0"]));
    g.nodes.insert(w1.id.clone(), w1);
    add_draft_prompt(
        &mut g,
        "p:w1",
        "lp:sym:w1",
        PromptRole::ImmediateProbe,
        &["lp:sym:r0"],
        &[],
    );
    // Secondary prompt on AtomicUtterance root r0 referencing w1 must not cause
    // detect_draft_cycles to ignore p:r0 (zero-support) and report a false cycle.
    add_draft_prompt(
        &mut g,
        "p:r0_extra",
        "lp:sym:r0",
        PromptRole::DelayedReview,
        &["lp:sym:w1"],
        &[],
    );

    assert!(detect_draft_cycles(&g).is_empty());
    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let report = audit_graph(&g, &strict_cfg);
    assert!(report.draft_structural_cycles.is_empty());
    assert!(
        !report
            .report
            .blockers
            .iter()
            .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. }))
    );
}
