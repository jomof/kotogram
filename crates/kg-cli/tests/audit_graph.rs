#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_contracts::{LetterGrade, ScorecardSnapshot, ALL_SUBGATE_SPECS};
use kg_graph::{
    ApprovalStatus, AuthorModelFamily, Band, ContrastAxis, CycleKind, DraftStructuralCycle,
    EditionId, EvidenceKind, EvidenceRules, FixtureOrigin, GraphAuditReport, IntroSpec,
    IntroStatus, Lineage, LpDomain, LpGraph, LpId, LpKind, LpNode, PrereqBundle,
    ProductionContrast, PromptId, PromptRecord, PromptRole, RegisterProfile, RootKind, SpanKind,
    SpanRequirement, UtilityEstimate, WitnessVerificationStatus,
};
use serde_json::{json, Value};
use tempfile::TempDir;

const COMMIT: &str = "39b10a0";
const CAPTURED_AT: &str = "2026-12-27T06:40:00Z";
const UNRATIFIED_ED: &str = "unratified-sym-0";
const RATIFIED_ED: &str = "v1.0.0";
const SAMPLE_DIGEST: &str =
    "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn lp_set(items: &[&str]) -> BTreeSet<LpId> {
    items.iter().map(|s| LpId::from(*s)).collect()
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
        intro_spec: IntroSpec {
            status: IntroStatus::Approved,
            intro_id: Some(format!("intro:{id}")),
            content_ref: Some(format!("fixture://symbolic/{id}")),
            author_model_family: Some(AuthorModelFamily::ClaudeOpus),
            author_id: Some("sym-author".to_owned()),
            reviewer_id: Some("sym-reviewer".to_owned()),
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

fn add_prompt(g: &mut LpGraph, pid: &str, target: &str, req: &[&str], scaff: &[&str]) {
    g.prompts.insert(
        PromptId::from(pid),
        PromptRecord {
            id: PromptId::from(pid),
            target_lp: LpId::from(target),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: false,
            required_support: lp_set(req),
            scaffolded_support: lp_set(scaff),
            external_scaffolds: BTreeSet::new(),
            scaffolds_target: false,
        },
    );
}

fn valid_symbolic_graph() -> LpGraph {
    let mut g = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r = make_node(
        "lp:sym:r0",
        UNRATIFIED_ED,
        LpDomain::Grammar,
        Band::N5,
        FixtureOrigin::SymbolicFixture,
    );
    r.root = Some(RootKind::AtomicUtterance);
    g.nodes.insert(r.id.clone(), r);
    add_prompt(&mut g, "p:r0", "lp:sym:r0", &[], &[]);
    g
}

fn blocked_cycle_graph() -> LpGraph {
    let mut g = valid_symbolic_graph();
    let mut a = make_node(
        "lp:sym:a",
        UNRATIFIED_ED,
        LpDomain::Grammar,
        Band::N5,
        FixtureOrigin::SymbolicFixture,
    );
    a.prereqs.push(bundle("ba", &["lp:sym:b"]));
    g.nodes.insert(a.id.clone(), a);
    add_prompt(&mut g, "p:a", "lp:sym:a", &["lp:sym:r0"], &[]);

    let mut b = make_node(
        "lp:sym:b",
        UNRATIFIED_ED,
        LpDomain::Vocab,
        Band::N5,
        FixtureOrigin::SymbolicFixture,
    );
    b.prereqs.push(bundle("bb", &["lp:sym:a"]));
    g.nodes.insert(b.id.clone(), b);
    add_prompt(&mut g, "p:b", "lp:sym:b", &["lp:sym:r0"], &[]);
    g
}

fn mutual_bootstrap_graph() -> LpGraph {
    let mut g = valid_symbolic_graph();
    let mut a = make_node(
        "lp:sym:a",
        UNRATIFIED_ED,
        LpDomain::Grammar,
        Band::N5,
        FixtureOrigin::SymbolicFixture,
    );
    a.prereqs.push(bundle("r", &["lp:sym:r0"]));
    g.nodes.insert(a.id.clone(), a);

    let mut b = make_node(
        "lp:sym:b",
        UNRATIFIED_ED,
        LpDomain::Vocab,
        Band::N5,
        FixtureOrigin::SymbolicFixture,
    );
    b.prereqs.push(bundle("r", &["lp:sym:r0"]));
    b.allow_as_temp_scaffold = true;
    g.nodes.insert(b.id.clone(), b);

    add_prompt(
        &mut g,
        "p:a_scaff",
        "lp:sym:a",
        &["lp:sym:b"],
        &["lp:sym:b"],
    );
    add_prompt(&mut g, "p:b_unscaff", "lp:sym:b", &["lp:sym:a"], &[]);
    add_prompt(&mut g, "p:a_unscaff", "lp:sym:a", &["lp:sym:b"], &[]);
    g
}

fn ratified_graph(with_orphan: bool) -> LpGraph {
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
    add_prompt(&mut g, "p:root", "lp:01testroot0000000000000000", &[], &[]);

    if with_orphan {
        let mut orphan = make_node(
            "lp:01testorphan00000000000000",
            RATIFIED_ED,
            LpDomain::Vocab,
            Band::N1,
            FixtureOrigin::EditionContent,
        );
        orphan
            .prereqs
            .push(bundle("missing", &["lp:01doesnotexist00000000000"]));
        g.nodes.insert(orphan.id.clone(), orphan);
        add_prompt(
            &mut g,
            "p:orphan",
            "lp:01testorphan00000000000000",
            &[],
            &[],
        );
    }
    g
}

fn write_json(dir: &Path, name: &str, value: &Value) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    path
}

fn write_graph(dir: &Path, name: &str, graph: &LpGraph) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec_pretty(graph).unwrap()).unwrap();
    path
}

fn run_audit_raw(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .arg("audit")
        .args(args)
        .output()
        .expect("run kg audit")
}

fn run_audit_json(args: &[&str]) -> ScorecardSnapshot {
    let mut cmd = Command::new(kg_bin());
    cmd.args([
        "audit",
        "--format",
        "json",
        "--captured-at",
        CAPTURED_AT,
        "--git-commit",
        COMMIT,
    ]);
    cmd.args(args);
    let out = cmd.output().expect("run kg audit --format json");
    assert!(
        out.status.success(),
        "kg audit failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let snap: ScorecardSnapshot =
        serde_json::from_slice(&out.stdout).expect("parse kotogram-scorecard/v1 JSON");
    snap.validate().expect("snapshot must validate");
    snap
}

fn full_ratified_bundle() -> Value {
    let subgates: Vec<Value> = ALL_SUBGATE_SPECS
        .iter()
        .filter(|spec| spec.key != "row8_human_efficacy")
        .map(|spec| {
            json!({
                "subgate_id": spec.key,
                "denominator": 1,
                "case_ids": ["ok"],
                "passed_case_ids": ["ok"],
                "failed_case_ids": [],
                "command_or_harness": "cargo test --offline",
                "evidence_uri": format!("logs/{}.log", spec.key)
            })
        })
        .collect();
    json!({
        "schema": "kotogram-evidence-bundle/v1",
        "git_commit": COMMIT,
        "content_edition": RATIFIED_ED,
        "edition_digest": SAMPLE_DIGEST,
        "corpus_snapshot_digest": "sha256:corp1",
        "captured_at": CAPTURED_AT,
        "verifier_id": "gate-verify",
        "verifier_model": "hydrogen-l-tf-high",
        "author_ids": ["curator-b1"],
        "row1": {
            "denominator": 1374,
            "audited_dispositions": 1374,
            "strict_imported_complete": 1374,
            "required_import_total": 1374,
            "quarantined": 0,
            "excluded_approved": 0,
            "split_sources_complete": 0,
            "split_sources_total": 0,
            "manifest_ref": "row1.json"
        },
        "subgates": subgates,
        "hard_caps": []
    })
}

#[test]
fn audit_graph_baseline_valid_and_blocked_cycle_with_report_out() {
    let tmp = TempDir::new().unwrap();
    let valid_path = write_graph(tmp.path(), "valid.json", &valid_symbolic_graph());
    let valid_out = tmp.path().join("reports/valid-report.json");

    let snap_ok = run_audit_json(&[
        "--graph",
        valid_path.to_str().unwrap(),
        "--graph-report-out",
        valid_out.to_str().unwrap(),
    ]);
    assert!(
        !snap_ok
            .active_caps
            .iter()
            .any(|c| c.reason == "unresolved_reachability_blocker"),
        "valid graph must not emit reachability blocker cap"
    );
    assert!(snap_ok.rows[4].failed_checks.is_empty());
    assert_eq!(
        snap_ok.rows[4].earned_points, 0.0,
        "must not self-certify Row 5 points"
    );

    let report_ok: GraphAuditReport =
        serde_json::from_slice(&fs::read(&valid_out).unwrap()).unwrap();
    assert_eq!(report_ok.schema_version, "kotogram-graph-audit/v1");
    assert!(report_ok.passed);
    assert_eq!(
        report_ok.witness_verification,
        WitnessVerificationStatus::Verified
    );
    assert!(!report_ok.rubric_eligible);

    // Text mode prints informational graph diagnostics without failing.
    let text_out = run_audit_raw(&[
        "--graph",
        valid_path.to_str().unwrap(),
        "--captured-at",
        CAPTURED_AT,
        "--git-commit",
        COMMIT,
    ]);
    assert!(text_out.status.success());
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(stdout.contains("LP Graph Audit Diagnostics"));
    assert!(stdout.contains("passed                         : true"));

    // Blocked cycle fires cap 89 without duplicating content_edition_unratified.
    let cycle_path = write_graph(tmp.path(), "cycle.json", &blocked_cycle_graph());
    let cycle_out = tmp.path().join("reports/cycle-report.json");
    let snap_bad = run_audit_json(&[
        "--graph",
        cycle_path.to_str().unwrap(),
        "--graph-report-out",
        cycle_out.to_str().unwrap(),
    ]);
    assert!(snap_bad
        .active_caps
        .iter()
        .any(|c| c.cap == 89 && c.reason == "unresolved_reachability_blocker"));
    let unratified_count = snap_bad
        .active_caps
        .iter()
        .filter(|c| c.reason == "content_edition_unratified")
        .count();
    assert_eq!(unratified_count, 1, "active_caps must be deduplicated");
    assert!(snap_bad.rows[4]
        .failed_checks
        .iter()
        .any(|c| c.contains("unresolved_reachability_blocker")));
    assert_eq!(snap_bad.rows[4].earned_points, 0.0);

    let report_bad: GraphAuditReport =
        serde_json::from_slice(&fs::read(&cycle_out).unwrap()).unwrap();
    assert!(!report_bad.passed);
    assert!(report_bad.blocker_count >= 1);
}

#[test]
fn audit_graph_evidence_mode_valid_and_blocked_orphan() {
    let tmp = TempDir::new().unwrap();
    let bundle_path = write_json(tmp.path(), "bundle.json", &full_ratified_bundle());
    let valid_path = write_graph(tmp.path(), "ratified-ok.json", &ratified_graph(false));
    let orphan_path = write_graph(tmp.path(), "ratified-orphan.json", &ratified_graph(true));

    let common = [
        "--evidence",
        bundle_path.to_str().unwrap(),
        "--content-edition",
        RATIFIED_ED,
        "--edition-digest",
        SAMPLE_DIGEST,
        "--corpus-snapshot-digest",
        "sha256:corp1",
    ];

    let mut ok_args = common.to_vec();
    ok_args.extend(["--graph", valid_path.to_str().unwrap()]);
    let snap_ok = run_audit_json(&ok_args);
    assert!(!snap_ok
        .active_caps
        .iter()
        .any(|c| c.reason == "unresolved_reachability_blocker"));
    assert!(snap_ok.rows[4].failed_checks.is_empty());

    let mut bad_args = common.to_vec();
    bad_args.extend(["--graph", orphan_path.to_str().unwrap()]);
    let snap_bad = run_audit_json(&bad_args);
    assert!(snap_bad
        .active_caps
        .iter()
        .any(|c| c.cap == 89 && c.reason == "unresolved_reachability_blocker"));
    assert!(snap_bad.rows[4]
        .failed_checks
        .iter()
        .any(|c| c.contains("unresolved_reachability_blocker")));
    assert_eq!(snap_bad.raw_total, 92.0);
    assert_eq!(snap_bad.effective_total, 89.0);
    assert_eq!(snap_bad.letter_grade, LetterGrade::B);
}

#[test]
fn audit_graph_strict_acyclic_and_error_cases() {
    let tmp = TempDir::new().unwrap();
    let mb_path = write_graph(tmp.path(), "mutual.json", &mutual_bootstrap_graph());

    let snap_default = run_audit_json(&["--graph", mb_path.to_str().unwrap()]);
    assert!(!snap_default
        .active_caps
        .iter()
        .any(|c| c.reason == "unresolved_reachability_blocker"));

    let snap_strict = run_audit_json(&["--graph", mb_path.to_str().unwrap(), "--strict-acyclic"]);
    assert!(snap_strict
        .active_caps
        .iter()
        .any(|c| c.cap == 89 && c.reason == "unresolved_reachability_blocker"));
    assert!(snap_strict.rows[4]
        .failed_checks
        .iter()
        .any(|c| c.contains("unresolved_reachability_blocker")));

    let missing = run_audit_raw(&["--graph", tmp.path().join("nope.json").to_str().unwrap()]);
    assert!(!missing.status.success());

    let malformed_path = tmp.path().join("bad.json");
    fs::write(&malformed_path, b"{not valid json").unwrap();
    let malformed = run_audit_raw(&["--graph", malformed_path.to_str().unwrap()]);
    assert!(!malformed.status.success());

    let strict_without_graph = run_audit_raw(&["--strict-acyclic"]);
    assert!(!strict_without_graph.status.success());

    let out_without_graph = run_audit_raw(&[
        "--graph-report-out",
        tmp.path().join("out.json").to_str().unwrap(),
    ]);
    assert!(!out_without_graph.status.success());
}

fn mark_graph_draft(graph: &mut LpGraph) {
    for node in graph.nodes.values_mut() {
        node.intro_spec = IntroSpec {
            status: IntroStatus::Draft,
            intro_id: None,
            content_ref: None,
            author_model_family: None,
            author_id: None,
            reviewer_id: None,
            distinct_intro_prompt_id: None,
        };
    }
    for prompt in graph.prompts.values_mut() {
        prompt.status = ApprovalStatus::Draft;
    }
}

#[test]
fn audit_graph_surfaces_draft_cycles_and_keeps_scorecard_json_valid() {
    let tmp = TempDir::new().unwrap();

    // Draft graph with a planted cycle: strict blockers show 0 cycles, draft diagnostics catch it.
    let mut draft_cycle = blocked_cycle_graph();
    mark_graph_draft(&mut draft_cycle);
    let draft_cycle_path = write_graph(tmp.path(), "draft-cycle.json", &draft_cycle);
    let draft_cycle_out = tmp.path().join("reports/draft-cycle-report.json");

    let text_out = run_audit_raw(&[
        "--graph",
        draft_cycle_path.to_str().unwrap(),
        "--strict-acyclic",
        "--graph-report-out",
        draft_cycle_out.to_str().unwrap(),
        "--captured-at",
        CAPTURED_AT,
        "--git-commit",
        COMMIT,
    ]);
    assert!(text_out.status.success());
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(stdout.contains("strict cycle blockers          : 0"));
    assert!(stdout.contains("draft structural cycles        : 1"));
    assert!(stdout.contains("WARNING (unapproved/draft LPs)"));
    assert!(stdout.contains("DRAFT STRUCTURAL CYCLES DETECTED:"));
    assert!(stdout.contains("[prereq] lp:sym:a, lp:sym:b"));

    let report: GraphAuditReport =
        serde_json::from_slice(&fs::read(&draft_cycle_out).unwrap()).unwrap();
    assert_eq!(report.schema_version, "kotogram-graph-audit/v1");
    assert!(!report.passed);
    assert!(!report.rubric_eligible);
    assert_eq!(
        report.draft_structural_cycles,
        vec![DraftStructuralCycle {
            members: vec![LpId::from("lp:sym:a"), LpId::from("lp:sym:b")],
            cycle_kind: CycleKind::Prereq,
            eliminated_or_blockers: Vec::new(),
        }]
    );

    // `--format json` remains strictly valid `kotogram-scorecard/v1` with cap 89 and 0 Row 5 pts.
    let snap = run_audit_json(&["--graph", draft_cycle_path.to_str().unwrap()]);
    assert!(snap
        .active_caps
        .iter()
        .any(|c| c.cap == 89 && c.reason == "unresolved_reachability_blocker"));
    assert_eq!(snap.rows[4].earned_points, 0.0);

    // Acyclic draft graph warns about draft LPs and omits `draft_structural_cycles` in JSON.
    let mut draft_ok = valid_symbolic_graph();
    mark_graph_draft(&mut draft_ok);
    let draft_ok_path = write_graph(tmp.path(), "draft-ok.json", &draft_ok);
    let draft_ok_out = tmp.path().join("reports/draft-ok-report.json");

    let ok_text = run_audit_raw(&[
        "--graph",
        draft_ok_path.to_str().unwrap(),
        "--graph-report-out",
        draft_ok_out.to_str().unwrap(),
        "--captured-at",
        CAPTURED_AT,
        "--git-commit",
        COMMIT,
    ]);
    assert!(ok_text.status.success());
    let ok_stdout = String::from_utf8(ok_text.stdout).unwrap();
    assert!(ok_stdout.contains("strict cycle blockers          : 0"));
    assert!(ok_stdout.contains("draft structural cycles        : 0"));
    assert!(ok_stdout.contains("WARNING (unapproved/draft LPs)"));
    assert!(!ok_stdout.contains("DRAFT STRUCTURAL CYCLES DETECTED:"));

    let ok_raw = fs::read_to_string(&draft_ok_out).unwrap();
    assert!(!ok_raw.contains("draft_structural_cycles"));
    let ok_report: GraphAuditReport = serde_json::from_str(&ok_raw).unwrap();
    assert!(ok_report.draft_structural_cycles.is_empty());
    assert!(!ok_report.passed);
}
