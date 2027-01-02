#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_contracts::{sha256_hex, ScorecardSnapshot};
use kg_graph::{
    ApprovalStatus, Band, ConfusableDirection, ConfusableLink, ConfusableRelation, ContrastAxis,
    EditionId, EvidenceKind, EvidenceRules, FixtureOrigin, IntroSpec, IntroStatus, Lineage,
    LpDomain, LpGraph, LpId, LpKind, LpNode, PrereqBundle, ProductionContrast, PromptId,
    PromptRecord, PromptRole, RegisterProfile, RootKind, ScaffoldId, SpanKind, SpanRequirement,
    UtilityEstimate,
};
use serde_json::{json, Value};
use tempfile::TempDir;

const UNRATIFIED_ED: &str = "unratified";

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn run_audit(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .arg("audit")
        .args(args)
        .output()
        .expect("run kg audit")
}

fn lp_set(items: &[&str]) -> BTreeSet<LpId> {
    items.iter().map(|s| LpId::from(*s)).collect()
}

fn draft_node(id: &str, domain: LpDomain, band: Band, is_tail: bool) -> LpNode {
    LpNode {
        id: LpId::from(id),
        slug: id.replace([':', '.'], "-"),
        edition: EditionId::from(UNRATIFIED_ED),
        domain,
        kind: match domain {
            LpDomain::Grammar => LpKind::Grammar,
            LpDomain::Vocab => LpKind::LexemeSense,
        },
        band,
        is_tail,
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
            intro_id: Some(format!("intro:{id}")),
            content_ref: Some(format!("fixture://symbolic/{id}")),
            author_model_family: None,
            author_id: Some("sym-author".to_owned()),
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
    graph: &mut LpGraph,
    pid: &str,
    target: &str,
    req: &[&str],
    scaff: &[&str],
    ext: &[&str],
) {
    for e in ext {
        graph.external_scaffolds.insert(ScaffoldId::from(*e));
    }
    graph.prompts.insert(
        PromptId::from(pid),
        PromptRecord {
            id: PromptId::from(pid),
            target_lp: LpId::from(target),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Draft,
            is_holdout: false,
            required_support: lp_set(req),
            scaffolded_support: lp_set(scaff),
            external_scaffolds: ext.iter().map(|s| ScaffoldId::from(*s)).collect(),
            scaffolds_target: false,
        },
    );
}

fn write_pack(staged_dir: &Path, pack_name: &str, graph: &LpGraph) -> PathBuf {
    let pack_dir = staged_dir.join(pack_name);
    fs::create_dir_all(&pack_dir).expect("create pack dir");
    let path = pack_dir.join("lp-graph.json");
    let bytes = serde_json::to_vec_pretty(graph).expect("serialize LpGraph");
    fs::write(&path, bytes).expect("write lp-graph.json");
    path
}

fn build_clean_two_pack_fixture(staged_dir: &Path) -> (String, String) {
    // Pack A: atomic root r0 (N5, Grammar) + vocab v0 (N4, Vocab, symmetric confusable with v1).
    let mut pack_a = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r0 = draft_node("lp:sym:r0", LpDomain::Grammar, Band::N5, false);
    r0.root = Some(RootKind::AtomicUtterance);
    pack_a.nodes.insert(r0.id.clone(), r0);
    add_draft_prompt(&mut pack_a, "p:sym:r0", "lp:sym:r0", &[], &[], &[]);

    let mut v0 = draft_node("lp:sym:v0", LpDomain::Vocab, Band::N4, false);
    v0.prereqs.push(bundle("need_r0", &["lp:sym:r0"]));
    v0.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:v1"),
        relation: ConfusableRelation::NearSynonym,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.5,
        disambiguation_axis: "sym_axis".to_owned(),
    });
    pack_a.nodes.insert(v0.id.clone(), v0);
    add_draft_prompt(
        &mut pack_a,
        "p:sym:v0",
        "lp:sym:v0",
        &["lp:sym:r0"],
        &[],
        &["ext:lp:sym:unstaged_anchor"],
    );

    // Pack B: overlaps v0 consistently (adds an alternate prereq bundle), defines v1 (N1, tail)
    // with reciprocal symmetric confusable to v0, plus a scaffold resolving to defined lp:sym:r0.
    let mut pack_b = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut v0_overlap = draft_node("lp:sym:v0", LpDomain::Vocab, Band::N4, false);
    v0_overlap.prereqs.push(bundle("need_r0", &["lp:sym:r0"]));
    pack_b.nodes.insert(v0_overlap.id.clone(), v0_overlap);
    add_draft_prompt(
        &mut pack_b,
        "p:sym:v0_b",
        "lp:sym:v0",
        &["lp:sym:r0"],
        &[],
        &["ext:lp:sym:r0"],
    );

    let mut v1 = draft_node("lp:sym:v1", LpDomain::Grammar, Band::N1, true);
    v1.prereqs.push(bundle("need_v0", &["lp:sym:v0"]));
    v1.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:v0"),
        relation: ConfusableRelation::NearSynonym,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.5,
        disambiguation_axis: "sym_axis".to_owned(),
    });
    pack_b.nodes.insert(v1.id.clone(), v1);
    add_draft_prompt(
        &mut pack_b,
        "p:sym:v1",
        "lp:sym:v1",
        &["lp:sym:v0"],
        &[],
        &["ext:lp:sym:unstaged_anchor", "ext:lp:sym:r0"],
    );

    let pa_path = write_pack(staged_dir, "pack_a", &pack_a);
    let pb_path = write_pack(staged_dir, "pack_b", &pack_b);
    let pa_sha = sha256_hex(&fs::read(&pa_path).unwrap());
    let pb_sha = sha256_hex(&fs::read(&pb_path).unwrap());
    (pa_sha, pb_sha)
}

#[test]
fn synthetic_multi_pack_staged_dir_passes_and_emits_deterministic_schema() {
    let tmp = TempDir::new().unwrap();
    let staged_dir = tmp.path().join("staged");
    fs::create_dir_all(&staged_dir).unwrap();
    fs::write(staged_dir.join("README.md"), b"ignored top-level file").unwrap();
    fs::create_dir_all(staged_dir.join("empty_notes_dir")).unwrap();

    let (pa_sha, pb_sha) = build_clean_two_pack_fixture(&staged_dir);
    let report_out = tmp.path().join("reports/staged-report.json");

    let out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--staged-report-out",
        report_out.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        out.status.success(),
        "expected PASS, got stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report_bytes = fs::read(&report_out).expect("read --staged-report-out");
    assert_eq!(
        out.stdout, report_bytes,
        "stdout JSON and --staged-report-out bytes must be identical"
    );
    let report_text = String::from_utf8(report_bytes.clone()).expect("UTF-8 report");
    assert!(
        !report_text.contains(tmp.path().to_str().unwrap()),
        "staged report must not leak local filesystem paths"
    );

    let doc: Value = serde_json::from_slice(&report_bytes).expect("parse staged audit JSON");
    assert_eq!(doc["schema"], "kotogram-staged-audit/v1");
    assert_eq!(doc["edition_id"], "unratified");
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(doc["passed"], true);
    assert_eq!(doc["pack_count"], 2);
    assert_eq!(doc["raw_lp_count"], 4);
    assert_eq!(doc["unique_lp_count"], 3);
    assert_eq!(doc["unique_prompt_count"], 4);
    assert_eq!(doc["duplicate_lp_ids"], json!(["lp:sym:v0"]));
    assert_eq!(
        doc["duplicate_lp_packs"],
        json!({ "lp:sym:v0": ["pack_a", "pack_b"] })
    );
    assert_eq!(doc["prompt_collisions"], json!([]));
    assert_eq!(
        doc["band_counts"],
        json!({ "N5": 1, "N4": 1, "N3": 0, "N2": 0, "N1": 1 })
    );
    assert_eq!(doc["domain_counts"], json!({ "grammar": 2, "vocab": 1 }));
    assert_eq!(doc["tail_lp_count"], 1);
    assert_eq!(
        doc["merged_external_scaffolds_count"], 1,
        "ext:lp:sym:r0 must be subtracted leaving only ext:lp:sym:unstaged_anchor"
    );
    assert_eq!(doc["merged_draft_structural_cycles"], json!([]));
    assert_eq!(doc["simulated_approved_cycle_count"], 0);
    assert_eq!(doc["simulated_approved_asymmetric_confusable_count"], 0);
    assert_eq!(doc["simulated_approved_asymmetric_confusables"], json!([]));

    let packs = doc["packs"].as_array().expect("packs array");
    assert_eq!(packs.len(), 2);
    assert_eq!(
        packs[0],
        json!({
            "name": "pack_a",
            "lp_count": 2,
            "prompt_count": 2,
            "sha256": pa_sha,
            "draft_structural_cycles_count": 0
        })
    );
    assert_eq!(
        packs[1],
        json!({
            "name": "pack_b",
            "lp_count": 2,
            "prompt_count": 2,
            "sha256": pb_sha,
            "draft_structural_cycles_count": 0
        })
    );

    // Byte-for-byte determinism across independent directory paths.
    let copy_dir = tmp.path().join("other_location/staged_copy");
    let _ = build_clean_two_pack_fixture(&copy_dir);
    let out_copy = run_audit(&[
        "--staged-dir",
        copy_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(out_copy.status.success());
    assert_eq!(out_copy.stdout, report_bytes);

    // Text mode emits clear unratified summary without error.
    let text_out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--format",
        "text",
    ]);
    assert!(text_out.status.success());
    let stdout = String::from_utf8(text_out.stdout).expect("UTF-8 stdout");
    assert!(stdout.contains("kotogram-staged-audit/v1"));
    assert!(stdout.contains("rubric_eligible                : false"));
    assert!(stdout.contains("passed                         : true"));
    assert!(stdout.contains("lp:sym:v0 (pack_a, pack_b)"));

    // Combining --staged-dir with --graph preserves kotogram-scorecard/v1 JSON output
    // while writing --staged-report-out and never self-certifying rubric points.
    let graph_path = staged_dir.join("pack_a/lp-graph.json");
    let combined_out_path = tmp.path().join("combined-staged.json");
    let combined = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--staged-report-out",
        combined_out_path.to_str().unwrap(),
        "--graph",
        graph_path.to_str().unwrap(),
        "--format",
        "json",
        "--captured-at",
        "2026-12-27T09:50:00Z",
        "--git-commit",
        "04e2e09",
    ]);
    assert!(combined.status.success());
    let snap: ScorecardSnapshot =
        serde_json::from_slice(&combined.stdout).expect("parse kotogram-scorecard/v1");
    snap.validate().expect("valid scorecard snapshot");
    assert_eq!(snap.raw_total, 0.0);
    assert_eq!(fs::read(&combined_out_path).unwrap(), report_bytes);
}

#[test]
fn rejects_cross_pack_prompt_id_collision() {
    let tmp = TempDir::new().unwrap();
    let staged_dir = tmp.path().join("staged");

    let mut pack_a = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r0 = draft_node("lp:sym:r0", LpDomain::Grammar, Band::N5, false);
    r0.root = Some(RootKind::AtomicUtterance);
    pack_a.nodes.insert(r0.id.clone(), r0);
    add_draft_prompt(
        &mut pack_a,
        "p:sym:colliding_prompt",
        "lp:sym:r0",
        &[],
        &[],
        &[],
    );

    let mut pack_b = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut b0 = draft_node("lp:sym:b0", LpDomain::Vocab, Band::N5, false);
    b0.prereqs.push(bundle("need_r0", &["lp:sym:r0"]));
    pack_b.nodes.insert(b0.id.clone(), b0);
    add_draft_prompt(
        &mut pack_b,
        "p:sym:colliding_prompt",
        "lp:sym:b0",
        &["lp:sym:r0"],
        &[],
        &[],
    );

    write_pack(&staged_dir, "pack_a", &pack_a);
    write_pack(&staged_dir, "pack_b", &pack_b);
    let report_out = tmp.path().join("collision-report.json");

    let out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--staged-report-out",
        report_out.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        !out.status.success(),
        "prompt ID collision must exit non-zero"
    );

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("p:sym:colliding_prompt")
            && stderr.contains("pack_a")
            && stderr.contains("pack_b"),
        "stderr must name colliding prompt ID and packs, got:\n{stderr}"
    );

    let doc: Value = serde_json::from_slice(&out.stdout).expect("parse failure JSON report");
    assert_eq!(doc["passed"], false);
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(
        doc["prompt_collisions"],
        json!([{
            "prompt_id": "p:sym:colliding_prompt",
            "packs": ["pack_a", "pack_b"]
        }])
    );
    assert_eq!(fs::read(&report_out).unwrap(), out.stdout);
}

#[test]
fn rejects_cross_pack_draft_structural_cycle() {
    // Prereq cross-pack cycle: pack_a LP -> pack_b LP -> pack_a LP.
    let tmp = TempDir::new().unwrap();
    let staged_dir = tmp.path().join("staged_prereq_cycle");

    let mut pack_a = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r0 = draft_node("lp:sym:r0", LpDomain::Grammar, Band::N5, false);
    r0.root = Some(RootKind::AtomicUtterance);
    pack_a.nodes.insert(r0.id.clone(), r0);
    add_draft_prompt(&mut pack_a, "p:sym:r0", "lp:sym:r0", &[], &[], &[]);

    let mut cyc_a = draft_node("lp:sym:cyc_a", LpDomain::Grammar, Band::N4, false);
    cyc_a.prereqs.push(bundle("need_b", &["lp:sym:cyc_b"]));
    pack_a.nodes.insert(cyc_a.id.clone(), cyc_a);
    add_draft_prompt(
        &mut pack_a,
        "p:sym:cyc_a",
        "lp:sym:cyc_a",
        &["lp:sym:r0"],
        &[],
        &[],
    );

    let mut pack_b = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut cyc_b = draft_node("lp:sym:cyc_b", LpDomain::Vocab, Band::N4, false);
    cyc_b.prereqs.push(bundle("need_a", &["lp:sym:cyc_a"]));
    pack_b.nodes.insert(cyc_b.id.clone(), cyc_b);
    add_draft_prompt(
        &mut pack_b,
        "p:sym:cyc_b",
        "lp:sym:cyc_b",
        &["lp:sym:r0"],
        &[],
        &[],
    );

    write_pack(&staged_dir, "pack_a", &pack_a);
    write_pack(&staged_dir, "pack_b", &pack_b);

    let out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        !out.status.success(),
        "cross-pack draft cycle must exit non-zero"
    );

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("lp:sym:cyc_a") && stderr.contains("lp:sym:cyc_b"),
        "stderr must report cycle members, got:\n{stderr}"
    );

    let doc: Value = serde_json::from_slice(&out.stdout).expect("parse JSON report");
    assert_eq!(doc["passed"], false);
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(doc["packs"][0]["draft_structural_cycles_count"], 0);
    assert_eq!(doc["packs"][1]["draft_structural_cycles_count"], 0);
    assert_eq!(
        doc["merged_draft_structural_cycles"],
        json!([{
            "members": ["lp:sym:cyc_a", "lp:sym:cyc_b"],
            "cycle_kind": "prereq"
        }])
    );
    assert_eq!(doc["simulated_approved_cycle_count"], 1);

    // Pure cross-pack prompt-support cycle (zero prereqs) must also be caught.
    let prompt_cycle_dir = tmp.path().join("staged_prompt_cycle");
    let mut pa = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut pr0 = draft_node("lp:sym:pr0", LpDomain::Grammar, Band::N5, false);
    pr0.root = Some(RootKind::AtomicUtterance);
    pa.nodes.insert(pr0.id.clone(), pr0);
    add_draft_prompt(&mut pa, "p:sym:pr0", "lp:sym:pr0", &[], &[], &[]);
    let sup_a = draft_node("lp:sym:sup_a", LpDomain::Grammar, Band::N5, false);
    pa.nodes.insert(sup_a.id.clone(), sup_a);
    add_draft_prompt(
        &mut pa,
        "p:sym:sup_a",
        "lp:sym:sup_a",
        &["lp:sym:sup_b"],
        &[],
        &[],
    );

    let mut pb = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let sup_b = draft_node("lp:sym:sup_b", LpDomain::Vocab, Band::N5, false);
    pb.nodes.insert(sup_b.id.clone(), sup_b);
    add_draft_prompt(
        &mut pb,
        "p:sym:sup_b",
        "lp:sym:sup_b",
        &["lp:sym:sup_a"],
        &[],
        &[],
    );
    write_pack(&prompt_cycle_dir, "pack_a", &pa);
    write_pack(&prompt_cycle_dir, "pack_b", &pb);

    let out_sup = run_audit(&[
        "--staged-dir",
        prompt_cycle_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(!out_sup.status.success());
    let sup_doc: Value = serde_json::from_slice(&out_sup.stdout).expect("parse JSON report");
    assert_eq!(sup_doc["passed"], false);
    assert_eq!(
        sup_doc["merged_draft_structural_cycles"],
        json!([{
            "members": ["lp:sym:sup_a", "lp:sym:sup_b"],
            "cycle_kind": "prompt_support"
        }])
    );
    assert_eq!(sup_doc["simulated_approved_cycle_count"], 1);
}

#[test]
fn rejects_cross_pack_asymmetric_confusable_and_fatal_input_errors() {
    let tmp = TempDir::new().unwrap();
    let staged_dir = tmp.path().join("staged_asym");

    let mut pack_a = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut r0 = draft_node("lp:sym:r0", LpDomain::Grammar, Band::N5, false);
    r0.root = Some(RootKind::AtomicUtterance);
    pack_a.nodes.insert(r0.id.clone(), r0);
    add_draft_prompt(&mut pack_a, "p:sym:r0", "lp:sym:r0", &[], &[], &[]);

    let mut a = draft_node("lp:sym:a", LpDomain::Grammar, Band::N3, false);
    a.prereqs.push(bundle("need_r0", &["lp:sym:r0"]));
    a.confusables.push(ConfusableLink {
        target: LpId::from("lp:sym:b"),
        relation: ConfusableRelation::NearSynonym,
        direction: ConfusableDirection::Symmetric,
        interference_weight: 0.6,
        disambiguation_axis: "contrast_axis".to_owned(),
    });
    pack_a.nodes.insert(a.id.clone(), a);
    add_draft_prompt(&mut pack_a, "p:sym:a", "lp:sym:a", &["lp:sym:r0"], &[], &[]);

    // pack_b defines lp:sym:b WITHOUT the reciprocal symmetric link to lp:sym:a.
    let mut pack_b = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut b = draft_node("lp:sym:b", LpDomain::Grammar, Band::N3, false);
    b.prereqs.push(bundle("need_r0", &["lp:sym:r0"]));
    pack_b.nodes.insert(b.id.clone(), b);
    add_draft_prompt(&mut pack_b, "p:sym:b", "lp:sym:b", &["lp:sym:r0"], &[], &[]);

    write_pack(&staged_dir, "pack_a", &pack_a);
    write_pack(&staged_dir, "pack_b", &pack_b);

    let out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        !out.status.success(),
        "asymmetric confusable across packs must exit non-zero"
    );

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("lp:sym:a -> lp:sym:b"),
        "stderr must report asymmetric confusable pair, got:\n{stderr}"
    );

    let doc: Value = serde_json::from_slice(&out.stdout).expect("parse JSON report");
    assert_eq!(doc["passed"], false);
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(doc["merged_draft_structural_cycles"], json!([]));
    assert_eq!(doc["simulated_approved_cycle_count"], 0);
    assert_eq!(doc["simulated_approved_asymmetric_confusable_count"], 1);
    assert_eq!(
        doc["simulated_approved_asymmetric_confusables"],
        json!([{ "lp": "lp:sym:a", "target": "lp:sym:b" }])
    );

    // Fatal fail-closed checks: missing dir, empty dir, malformed JSON, inconsistent LP overlap,
    // ratified edition in staged pack, and --staged-report-out without --staged-dir.
    let missing = run_audit(&[
        "--staged-dir",
        tmp.path().join("does-not-exist").to_str().unwrap(),
    ]);
    assert!(!missing.status.success());

    let empty_dir = tmp.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    let empty_out = run_audit(&["--staged-dir", empty_dir.to_str().unwrap()]);
    assert!(!empty_out.status.success());
    assert!(String::from_utf8_lossy(&empty_out.stderr).contains("no staged packs"));

    let bad_json_dir = tmp.path().join("bad_json");
    fs::create_dir_all(bad_json_dir.join("p0")).unwrap();
    fs::write(bad_json_dir.join("p0/lp-graph.json"), b"{bad json").unwrap();
    let bad_json_out = run_audit(&["--staged-dir", bad_json_dir.to_str().unwrap()]);
    assert!(!bad_json_out.status.success());
    assert!(String::from_utf8_lossy(&bad_json_out.stderr).contains("failed to parse staged pack"));

    let conflict_dir = tmp.path().join("conflict_overlap");
    let mut c1 = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut n1 = draft_node("lp:sym:dup", LpDomain::Grammar, Band::N5, false);
    n1.root = Some(RootKind::AtomicUtterance);
    c1.nodes.insert(n1.id.clone(), n1);
    add_draft_prompt(&mut c1, "p:sym:d1", "lp:sym:dup", &[], &[], &[]);
    let mut c2 = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::SymbolicFixture);
    let mut n2 = draft_node("lp:sym:dup", LpDomain::Vocab, Band::N4, false);
    n2.root = Some(RootKind::AtomicUtterance);
    c2.nodes.insert(n2.id.clone(), n2);
    add_draft_prompt(&mut c2, "p:sym:d2", "lp:sym:dup", &[], &[], &[]);
    write_pack(&conflict_dir, "pack_a", &c1);
    write_pack(&conflict_dir, "pack_b", &c2);
    let conflict_out = run_audit(&["--staged-dir", conflict_dir.to_str().unwrap()]);
    assert!(!conflict_out.status.success());
    assert!(
        String::from_utf8_lossy(&conflict_out.stderr).contains("inconsistent redefinition of LP")
    );

    let ratified_dir = tmp.path().join("ratified_staged");
    let mut rg = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    let mut rn = draft_node(
        "lp:01testratified0000000000",
        LpDomain::Grammar,
        Band::N5,
        false,
    );
    rn.edition = EditionId::from("v1.0.0");
    rn.fixture_origin = FixtureOrigin::EditionContent;
    rn.root = Some(RootKind::AtomicUtterance);
    rg.nodes.insert(rn.id.clone(), rn);
    write_pack(&ratified_dir, "pack_r", &rg);
    let ratified_out = run_audit(&["--staged-dir", ratified_dir.to_str().unwrap()]);
    assert!(!ratified_out.status.success());
    assert!(String::from_utf8_lossy(&ratified_out.stderr).contains("missing edition_digest"));

    let orphan_out = run_audit(&[
        "--staged-report-out",
        tmp.path().join("orphan.json").to_str().unwrap(),
    ]);
    assert!(!orphan_out.status.success());
}

fn ratified_approved_node(id: &str, domain: LpDomain, band: Band, is_tail: bool) -> LpNode {
    let mut node = draft_node(id, domain, band, is_tail);
    node.edition = EditionId::from("v1.0.0");
    node.fixture_origin = FixtureOrigin::EditionContent;
    node.intro_spec = IntroSpec {
        status: IntroStatus::Approved,
        intro_id: Some(format!("intro:{id}")),
        content_ref: Some(format!("data/staged/ratified/content.json#{id}#intro")),
        author_model_family: Some(kg_graph::AuthorModelFamily::ClaudeOpus),
        author_id: Some("curator-rat".to_owned()),
        reviewer_id: Some("review-rat".to_owned()),
        distinct_intro_prompt_id: None,
    };
    node
}

fn add_approved_prompt(
    graph: &mut LpGraph,
    pid: &str,
    target: &str,
    req: &[&str],
    scaff: &[&str],
    ext: &[&str],
) {
    add_draft_prompt(graph, pid, target, req, scaff, ext);
    graph.prompts.get_mut(&PromptId::from(pid)).unwrap().status = ApprovalStatus::Approved;
}

#[test]
fn ratified_v1_staged_dir_passes_and_rejects_mixed_or_invalid_cases() {
    const DIGEST: &str = "sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf";
    let tmp = TempDir::new().unwrap();

    // 1. Clean ratified multi-pack fixture passes with edition_id="v1.0.0" and rubric_eligible=true.
    let ok_dir = tmp.path().join("ratified_ok");
    let mut pa = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pa.edition_digest = Some(DIGEST.to_owned());
    let mut r0 = ratified_approved_node("lp:gram.rat.root0", LpDomain::Grammar, Band::N5, false);
    r0.root = Some(RootKind::AtomicUtterance);
    r0.allow_as_temp_scaffold = true;
    pa.nodes.insert(r0.id.clone(), r0);
    add_approved_prompt(
        &mut pa,
        "st:rat.root0/probe",
        "lp:gram.rat.root0",
        &[],
        &[],
        &[],
    );

    let mut pb = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pb.edition_digest = Some(DIGEST.to_owned());
    let mut n1 = ratified_approved_node("lp:lex.rat.word1", LpDomain::Vocab, Band::N5, false);
    n1.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    pb.nodes.insert(n1.id.clone(), n1);
    add_approved_prompt(
        &mut pb,
        "st:rat.word1/probe",
        "lp:lex.rat.word1",
        &["lp:gram.rat.root0"],
        &[],
        &[],
    );

    write_pack(&ok_dir, "pack_a", &pa);
    write_pack(&ok_dir, "pack_b", &pb);
    let ok_out = run_audit(&["--staged-dir", ok_dir.to_str().unwrap(), "--format", "json"]);
    assert!(
        ok_out.status.success(),
        "ratified clean staged dir failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_doc: Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(ok_doc["edition_id"], "v1.0.0");
    assert_eq!(ok_doc["rubric_eligible"], true);
    assert_eq!(ok_doc["passed"], true);
    assert!(ok_doc.get("ratified_audit_blockers").is_none());

    // 2. Mixed ratified + unratified fails closed.
    let mixed_dir = tmp.path().join("mixed");
    write_pack(&mixed_dir, "pack_a", &pa);
    let mut pu = LpGraph::new(UNRATIFIED_ED, FixtureOrigin::EditionContent);
    let mut ru = draft_node("lp:gram.unrat.r", LpDomain::Grammar, Band::N5, false);
    ru.root = Some(RootKind::AtomicUtterance);
    pu.nodes.insert(ru.id.clone(), ru);
    add_draft_prompt(
        &mut pu,
        "st:unrat.r/probe",
        "lp:gram.unrat.r",
        &[],
        &[],
        &[],
    );
    write_pack(&mixed_dir, "pack_u", &pu);
    let mixed_out = run_audit(&["--staged-dir", mixed_dir.to_str().unwrap()]);
    assert!(!mixed_out.status.success());
    assert!(String::from_utf8_lossy(&mixed_out.stderr).contains("disagree on edition_id"));

    // 3. Disagreeing edition_digest fails closed.
    let dig_dir = tmp.path().join("bad_digest");
    write_pack(&dig_dir, "pack_a", &pa);
    let mut pb_dig = pb.clone();
    pb_dig.edition_digest = Some(format!("sha256:{}", "a".repeat(64)));
    write_pack(&dig_dir, "pack_b", &pb_dig);
    let dig_out = run_audit(&["--staged-dir", dig_dir.to_str().unwrap()]);
    assert!(!dig_out.status.success());
    assert!(String::from_utf8_lossy(&dig_out.stderr).contains("disagree on edition_digest"));

    // 4. Draft node inside ratified pack fails closed.
    let draft_node_dir = tmp.path().join("draft_node");
    write_pack(&draft_node_dir, "pack_a", &pa);
    let mut pb_dn = pb.clone();
    pb_dn
        .nodes
        .get_mut(&LpId::from("lp:lex.rat.word1"))
        .unwrap()
        .intro_spec
        .status = IntroStatus::Draft;
    write_pack(&draft_node_dir, "pack_b", &pb_dn);
    let dn_out = run_audit(&["--staged-dir", draft_node_dir.to_str().unwrap()]);
    assert!(!dn_out.status.success());
    assert!(String::from_utf8_lossy(&dn_out.stderr).contains("unapproved intro_spec.status"));

    // 5. Draft prompt inside ratified pack fails closed.
    let draft_prompt_dir = tmp.path().join("draft_prompt");
    write_pack(&draft_prompt_dir, "pack_a", &pa);
    let mut pb_dp = pb.clone();
    pb_dp
        .prompts
        .get_mut(&PromptId::from("st:rat.word1/probe"))
        .unwrap()
        .status = ApprovalStatus::Draft;
    write_pack(&draft_prompt_dir, "pack_b", &pb_dp);
    let dp_out = run_audit(&["--staged-dir", draft_prompt_dir.to_str().unwrap()]);
    assert!(!dp_out.status.success());
    assert!(String::from_utf8_lossy(&dp_out.stderr).contains("unapproved status"));

    // 6. DisallowedScaffold inside ratified pack fails closed with rubric_eligible=false.
    let scaff_dir = tmp.path().join("disallowed_scaff");
    let mut pa_noscaff = pa.clone();
    pa_noscaff
        .nodes
        .get_mut(&LpId::from("lp:gram.rat.root0"))
        .unwrap()
        .allow_as_temp_scaffold = false;
    let mut pb_scaff = pb.clone();
    pb_scaff
        .prompts
        .get_mut(&PromptId::from("st:rat.word1/probe"))
        .unwrap()
        .scaffolded_support
        .insert(LpId::from("lp:gram.rat.root0"));
    write_pack(&scaff_dir, "pack_a", &pa_noscaff);
    write_pack(&scaff_dir, "pack_b", &pb_scaff);
    let scaff_out = run_audit(&[
        "--staged-dir",
        scaff_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(!scaff_out.status.success());
    assert!(String::from_utf8_lossy(&scaff_out.stderr).contains("DisallowedScaffold"));
    let scaff_doc: Value = serde_json::from_slice(&scaff_out.stdout).unwrap();
    assert_eq!(scaff_doc["passed"], false);
    assert_eq!(scaff_doc["rubric_eligible"], false);

    // 7. SymbolicFixture (even mixed into EditionContent dir) and lp:sym: never earn rubric_eligible=true.
    let sym_origin_dir = tmp.path().join("sym_origin");
    let mut pb_sym = pb.clone();
    pb_sym.fixture_origin = FixtureOrigin::SymbolicFixture;
    write_pack(&sym_origin_dir, "pack_a", &pa);
    write_pack(&sym_origin_dir, "pack_b", &pb_sym);
    let sym_origin_out = run_audit(&[
        "--staged-dir",
        sym_origin_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        sym_origin_out.status.success(),
        "clean symbolic graph audit failed unexpectedly: {}",
        String::from_utf8_lossy(&sym_origin_out.stderr)
    );
    let sym_origin_doc: Value = serde_json::from_slice(&sym_origin_out.stdout).unwrap();
    assert_eq!(sym_origin_doc["edition_id"], "v1.0.0");
    assert_eq!(sym_origin_doc["passed"], true);
    assert_eq!(sym_origin_doc["rubric_eligible"], false);

    let sym_id_dir = tmp.path().join("sym_id");
    let mut pa_sym_id = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pa_sym_id.edition_digest = Some(DIGEST.to_owned());
    let mut r_sym = ratified_approved_node("lp:sym:rat.r0", LpDomain::Grammar, Band::N5, false);
    r_sym.root = Some(RootKind::AtomicUtterance);
    pa_sym_id.nodes.insert(r_sym.id.clone(), r_sym);
    add_approved_prompt(
        &mut pa_sym_id,
        "st:sym.rat.r0/probe",
        "lp:sym:rat.r0",
        &[],
        &[],
        &[],
    );
    write_pack(&sym_id_dir, "pack_sym", &pa_sym_id);
    let sym_id_out = run_audit(&[
        "--staged-dir",
        sym_id_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        sym_id_out.status.success(),
        "clean lp:sym: audit failed unexpectedly: {}",
        String::from_utf8_lossy(&sym_id_out.stderr)
    );
    let sym_id_doc: Value = serde_json::from_slice(&sym_id_out.stdout).unwrap();
    assert_eq!(sym_id_doc["edition_id"], "v1.0.0");
    assert_eq!(sym_id_doc["passed"], true);
    assert_eq!(sym_id_doc["rubric_eligible"], false);

    // 8. MissingRoot inside ratified pack fails closed.
    let missing_root_dir = tmp.path().join("missing_root");
    let mut pa_no_root = pa.clone();
    pa_no_root
        .nodes
        .get_mut(&LpId::from("lp:gram.rat.root0"))
        .unwrap()
        .root = None;
    write_pack(&missing_root_dir, "pack_a", &pa_no_root);
    write_pack(&missing_root_dir, "pack_b", &pb);
    let missing_root_out = run_audit(&[
        "--staged-dir",
        missing_root_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(!missing_root_out.status.success());
    assert!(String::from_utf8_lossy(&missing_root_out.stderr).contains("MissingRoot"));
    let missing_root_doc: Value = serde_json::from_slice(&missing_root_out.stdout).unwrap();
    assert_eq!(missing_root_doc["passed"], false);
    assert_eq!(missing_root_doc["rubric_eligible"], false);

    // 9. UndeclaredRoot (zero prereqs, no RootKind) inside ratified pack fails closed.
    let undecl_root_dir = tmp.path().join("undeclared_root");
    let mut pb_undecl = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pb_undecl.edition_digest = Some(DIGEST.to_owned());
    let u1 = ratified_approved_node("lp:lex.rat.undecl1", LpDomain::Vocab, Band::N5, false);
    pb_undecl.nodes.insert(u1.id.clone(), u1);
    add_approved_prompt(
        &mut pb_undecl,
        "st:rat.undecl1/probe",
        "lp:lex.rat.undecl1",
        &[],
        &[],
        &[],
    );
    write_pack(&undecl_root_dir, "pack_a", &pa);
    write_pack(&undecl_root_dir, "pack_b", &pb_undecl);
    let undecl_out = run_audit(&[
        "--staged-dir",
        undecl_root_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(!undecl_out.status.success());
    assert!(String::from_utf8_lossy(&undecl_out.stderr).contains("UndeclaredRoot"));
    let undecl_doc: Value = serde_json::from_slice(&undecl_out.stdout).unwrap();
    assert_eq!(undecl_doc["passed"], false);
    assert_eq!(undecl_doc["rubric_eligible"], false);

    // 10a. Real in-graph ScaffoldOnlyTrap (NoUnscaffoldedPrompt, zero external_scaffolds) fails closed.
    let trap_dir = tmp.path().join("scaffold_trap_ingraph");
    let mut pb_trap = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pb_trap.edition_digest = Some(DIGEST.to_owned());
    let mut w_trap = ratified_approved_node("lp:lex.rat.word1", LpDomain::Vocab, Band::N5, false);
    w_trap.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    pb_trap.nodes.insert(w_trap.id.clone(), w_trap);
    add_approved_prompt(
        &mut pb_trap,
        "st:rat.word1/probe",
        "lp:lex.rat.word1",
        &["lp:gram.rat.root0"],
        &["lp:gram.rat.root0"],
        &[],
    );
    write_pack(&trap_dir, "pack_a", &pa);
    write_pack(&trap_dir, "pack_b", &pb_trap);
    let trap_out = run_audit(&[
        "--staged-dir",
        trap_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(!trap_out.status.success());
    assert!(String::from_utf8_lossy(&trap_out.stderr).contains("ScaffoldOnlyTrap"));
    let trap_doc: Value = serde_json::from_slice(&trap_out.stdout).unwrap();
    assert_eq!(trap_doc["passed"], false);
    assert_eq!(trap_doc["rubric_eligible"], false);

    // 10b. Mutual-bootstrap cycle under StrictAcyclic (RequiresMutualBootstrapUnderStrictMode) fails closed.
    let mutual_dir = tmp.path().join("scaffold_trap_mutual");
    let mut pb_mutual = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pb_mutual.edition_digest = Some(DIGEST.to_owned());
    let mut ma = ratified_approved_node("lp:lex.rat.muta", LpDomain::Vocab, Band::N5, false);
    ma.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    let mut mb = ratified_approved_node("lp:lex.rat.mutb", LpDomain::Vocab, Band::N5, false);
    mb.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    pb_mutual.nodes.insert(ma.id.clone(), ma);
    pb_mutual.nodes.insert(mb.id.clone(), mb);
    // Both have an in-graph scaffolded intro path AND mutually dependent unscaffolded prompts.
    add_approved_prompt(
        &mut pb_mutual,
        "st:rat.muta/probe",
        "lp:lex.rat.muta",
        &["lp:gram.rat.root0"],
        &["lp:gram.rat.root0"],
        &[],
    );
    add_approved_prompt(
        &mut pb_mutual,
        "st:rat.muta/delayed_1",
        "lp:lex.rat.muta",
        &["lp:lex.rat.mutb"],
        &[],
        &[],
    );
    add_approved_prompt(
        &mut pb_mutual,
        "st:rat.mutb/probe",
        "lp:lex.rat.mutb",
        &["lp:gram.rat.root0"],
        &["lp:gram.rat.root0"],
        &[],
    );
    add_approved_prompt(
        &mut pb_mutual,
        "st:rat.mutb/delayed_1",
        "lp:lex.rat.mutb",
        &["lp:lex.rat.muta"],
        &[],
        &[],
    );
    write_pack(&mutual_dir, "pack_a", &pa);
    write_pack(&mutual_dir, "pack_b", &pb_mutual);
    let mutual_out = run_audit(&[
        "--staged-dir",
        mutual_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(!mutual_out.status.success());
    assert!(String::from_utf8_lossy(&mutual_out.stderr)
        .contains("RequiresMutualBootstrapUnderStrictMode"));
    let mutual_doc: Value = serde_json::from_slice(&mutual_out.stdout).unwrap();
    assert_eq!(mutual_doc["passed"], false);
    assert_eq!(mutual_doc["rubric_eligible"], false);

    // 10c. External-scaffold partial-corpus NoUnscaffoldedPrompt passes ratified audit cleanly.
    let ext_partial_dir = tmp.path().join("scaffold_trap_external_partial");
    let mut pb_ext = pb.clone();
    pb_ext
        .external_scaffolds
        .insert(ScaffoldId::from("ext:lp:lex.future.anchor"));
    pb_ext
        .prompts
        .get_mut(&PromptId::from("st:rat.word1/probe"))
        .unwrap()
        .external_scaffolds
        .insert(ScaffoldId::from("ext:lp:lex.future.anchor"));
    write_pack(&ext_partial_dir, "pack_a", &pa);
    write_pack(&ext_partial_dir, "pack_b", &pb_ext);
    let ext_out = run_audit(&[
        "--staged-dir",
        ext_partial_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        ext_out.status.success(),
        "external-scaffold partial-corpus case should pass: {}",
        String::from_utf8_lossy(&ext_out.stderr)
    );
    let ext_doc: Value = serde_json::from_slice(&ext_out.stdout).unwrap();
    assert_eq!(ext_doc["edition_id"], "v1.0.0");
    assert_eq!(ext_doc["passed"], true);
    assert_eq!(ext_doc["rubric_eligible"], true);
}

#[test]
fn smoke_audits_repo_data_staged_with_non_brittle_bounds() {
    let root = repo_root();
    let staged_dir = root.join("data/staged");
    let tmp = TempDir::new().unwrap();
    let report_out = tmp.path().join("repo-staged-report.json");

    let json_out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--staged-report-out",
        report_out.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        json_out.status.success(),
        "kg audit --staged-dir data/staged failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&json_out.stdout),
        String::from_utf8_lossy(&json_out.stderr)
    );

    let doc: Value = serde_json::from_slice(&json_out.stdout).expect("parse data/staged JSON");
    assert_eq!(doc["schema"], "kotogram-staged-audit/v1");
    assert_eq!(doc["edition_id"], "v1.1.0");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(doc["passed"], true);

    let pack_count = doc["pack_count"].as_u64().expect("pack_count u64");
    let raw_lp_count = doc["raw_lp_count"].as_u64().expect("raw_lp_count u64");
    let unique_lp_count = doc["unique_lp_count"]
        .as_u64()
        .expect("unique_lp_count u64");
    let unique_prompt_count = doc["unique_prompt_count"]
        .as_u64()
        .expect("unique_prompt_count u64");

    assert!(
        pack_count >= 18,
        "expected pack_count >= 18, got {pack_count}"
    );
    assert!(
        unique_lp_count >= 347,
        "expected unique_lp_count >= 347, got {unique_lp_count}"
    );
    assert!(raw_lp_count >= unique_lp_count + 18);
    assert!(unique_prompt_count >= 1418);
    assert_eq!(doc["prompt_collisions"], json!([]));
    assert_eq!(doc["merged_draft_structural_cycles"], json!([]));
    assert_eq!(doc["simulated_approved_cycle_count"], 0);
    assert_eq!(doc["simulated_approved_asymmetric_confusable_count"], 0);

    let atomic_pack = doc["packs"]
        .as_array()
        .expect("packs array")
        .iter()
        .find(|p| p["name"].as_str() == Some("atomic-roots-v2"))
        .expect("atomic-roots-v2 pack must be present in data/staged");
    assert_eq!(atomic_pack["lp_count"], 14);
    assert_eq!(atomic_pack["prompt_count"], 14);
    assert_eq!(atomic_pack["draft_structural_cycles_count"], 0);
    assert!(
        doc["duplicate_lp_packs"].get("lp:lex.sensei").is_none(),
        "held lp:lex.sensei must not appear in atomic-roots-v2 overlaps"
    );

    let band_sum: u64 = doc["band_counts"]
        .as_object()
        .expect("band_counts object")
        .values()
        .map(|v| v.as_u64().expect("band count u64"))
        .sum();
    assert_eq!(band_sum, unique_lp_count);

    let domain_sum: u64 = doc["domain_counts"]
        .as_object()
        .expect("domain_counts object")
        .values()
        .map(|v| v.as_u64().expect("domain count u64"))
        .sum();
    assert_eq!(domain_sum, unique_lp_count);

    let packs = doc["packs"].as_array().expect("packs array");
    assert_eq!(packs.len() as u64, pack_count);
    let mut prev_name: Option<&str> = None;
    for pack in packs {
        let name = pack["name"].as_str().expect("pack name");
        if let Some(prev) = prev_name {
            assert!(
                prev < name,
                "packs must be sorted lexicographically: {prev} vs {name}"
            );
        }
        prev_name = Some(name);
        assert_eq!(pack["draft_structural_cycles_count"], 0);
    }

    assert_eq!(fs::read(&report_out).unwrap(), json_out.stdout);

    let text_out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--format",
        "text",
    ]);
    assert!(text_out.status.success());
    let stdout = String::from_utf8(text_out.stdout).expect("UTF-8 stdout");
    assert!(stdout.contains("kotogram-staged-audit/v1"));
    assert!(stdout.contains("passed                         : true"));
    assert!(stdout.contains("rubric_eligible                : true"));
    assert!(stdout.contains("merged strict unscaffolded     : 2707/2876"));
}

#[test]
fn partial_corpus_mutual_bootstrap_blocked_by_missing_ext_passes_while_complete_cycle_fails() {
    const DIGEST: &str = "sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf";
    let tmp = TempDir::new().unwrap();

    let mut pa = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pa.edition_digest = Some(DIGEST.to_owned());
    let mut r0 = ratified_approved_node("lp:gram.rat.root0", LpDomain::Grammar, Band::N5, false);
    r0.root = Some(RootKind::AtomicUtterance);
    r0.allow_as_temp_scaffold = true;
    pa.nodes.insert(r0.id.clone(), r0);
    add_approved_prompt(
        &mut pa,
        "st:rat.root0/probe",
        "lp:gram.rat.root0",
        &[],
        &[],
        &[],
    );

    // ma and mb mutually require each other on their in-graph unscaffolded delayed prompts,
    // while ma's immediate_probe is blocked only by an unstaged ext:lp:lex.future.escape.
    let mut pb = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pb.edition_digest = Some(DIGEST.to_owned());
    let mut ma = ratified_approved_node("lp:lex.rat.ma", LpDomain::Vocab, Band::N5, false);
    ma.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    let mut mb = ratified_approved_node("lp:lex.rat.mb", LpDomain::Vocab, Band::N5, false);
    mb.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    pb.nodes.insert(ma.id.clone(), ma);
    pb.nodes.insert(mb.id.clone(), mb);
    add_approved_prompt(
        &mut pb,
        "st:rat.ma/probe",
        "lp:lex.rat.ma",
        &["lp:gram.rat.root0"],
        &[],
        &["ext:lp:lex.future.escape"],
    );
    add_approved_prompt(
        &mut pb,
        "st:rat.ma/delayed_1",
        "lp:lex.rat.ma",
        &["lp:lex.rat.mb"],
        &[],
        &[],
    );
    add_approved_prompt(
        &mut pb,
        "st:rat.mb/probe",
        "lp:lex.rat.mb",
        &["lp:gram.rat.root0"],
        &["lp:gram.rat.root0"],
        &[],
    );
    add_approved_prompt(
        &mut pb,
        "st:rat.mb/delayed_1",
        "lp:lex.rat.mb",
        &["lp:lex.rat.ma"],
        &[],
        &[],
    );

    let partial_dir = tmp.path().join("partial_mutual");
    write_pack(&partial_dir, "pack_a", &pa);
    write_pack(&partial_dir, "pack_b", &pb);
    let merged_out = tmp.path().join("merged-partial.json");
    let partial_res = run_audit(&[
        "--staged-dir",
        partial_dir.to_str().unwrap(),
        "--merged-graph-out",
        merged_out.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        partial_res.status.success(),
        "partial-corpus mutual bootstrap with missing ext escape should pass: {}",
        String::from_utf8_lossy(&partial_res.stderr)
    );
    let partial_doc: Value = serde_json::from_slice(&partial_res.stdout).unwrap();
    assert_eq!(partial_doc["passed"], true);
    assert_eq!(partial_doc["rubric_eligible"], true);
    assert_eq!(
        partial_doc["merged_teachability"]["non_partial_scaffold_only_trap_count"],
        0
    );

    // Canonical --merged-graph-out feeds cleanly into `kg audit --graph --strict-acyclic`.
    let graph_out = Command::new(kg_bin())
        .args([
            "audit",
            "--graph",
            merged_out.to_str().unwrap(),
            "--strict-acyclic",
            "--format",
            "json",
        ])
        .output()
        .expect("run kg audit --graph on merged output");
    assert!(graph_out.status.success());

    // Passing --merged-graph-out without --staged-dir must fail closed.
    let orphan_merged = run_audit(&[
        "--merged-graph-out",
        tmp.path().join("orphan-merged.json").to_str().unwrap(),
    ]);
    assert!(!orphan_merged.status.success());

    // Regression guard (MF-1): a complete in-graph mutual-bootstrap cycle (muta <-> mutb)
    // MUST still fail closed even when root0 (already graduated in U_strict) carries an
    // unrelated external_scaffolds prompt AND muta has an extra prompt referencing root0.
    let mut pa_ext_root = pa.clone();
    pa_ext_root
        .external_scaffolds
        .insert(ScaffoldId::from("ext:lp:lex.unrelated.future"));
    add_approved_prompt(
        &mut pa_ext_root,
        "st:rat.root0/delayed_ext",
        "lp:gram.rat.root0",
        &[],
        &[],
        &["ext:lp:lex.unrelated.future"],
    );

    let mut pb_cycle = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    pb_cycle.edition_digest = Some(DIGEST.to_owned());
    let mut cyc_a = ratified_approved_node("lp:lex.rat.muta", LpDomain::Vocab, Band::N5, false);
    cyc_a.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    let mut cyc_b = ratified_approved_node("lp:lex.rat.mutb", LpDomain::Vocab, Band::N5, false);
    cyc_b.prereqs.push(bundle("b0", &["lp:gram.rat.root0"]));
    pb_cycle.nodes.insert(cyc_a.id.clone(), cyc_a);
    pb_cycle.nodes.insert(cyc_b.id.clone(), cyc_b);
    add_approved_prompt(
        &mut pb_cycle,
        "st:rat.muta/probe",
        "lp:lex.rat.muta",
        &["lp:gram.rat.root0"],
        &["lp:gram.rat.root0"],
        &[],
    );
    add_approved_prompt(
        &mut pb_cycle,
        "st:rat.muta/delayed_1",
        "lp:lex.rat.muta",
        &["lp:lex.rat.mutb"],
        &[],
        &[],
    );
    add_approved_prompt(
        &mut pb_cycle,
        "st:rat.muta/delayed_2",
        "lp:lex.rat.muta",
        &["lp:gram.rat.root0", "lp:lex.rat.mutb"],
        &[],
        &[],
    );
    add_approved_prompt(
        &mut pb_cycle,
        "st:rat.mutb/probe",
        "lp:lex.rat.mutb",
        &["lp:gram.rat.root0"],
        &["lp:gram.rat.root0"],
        &[],
    );
    add_approved_prompt(
        &mut pb_cycle,
        "st:rat.mutb/delayed_1",
        "lp:lex.rat.mutb",
        &["lp:lex.rat.muta"],
        &[],
        &[],
    );

    let non_partial_dir = tmp.path().join("non_partial_mutual_with_ext_root");
    write_pack(&non_partial_dir, "pack_a", &pa_ext_root);
    write_pack(&non_partial_dir, "pack_b", &pb_cycle);
    let non_partial_res = run_audit(&[
        "--staged-dir",
        non_partial_dir.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        !non_partial_res.status.success(),
        "complete mutual-bootstrap cycle touching U_strict external_scaffolds must fail closed"
    );
    assert!(String::from_utf8_lossy(&non_partial_res.stderr)
        .contains("RequiresMutualBootstrapUnderStrictMode"));
    let non_partial_doc: Value = serde_json::from_slice(&non_partial_res.stdout).unwrap();
    assert_eq!(non_partial_doc["passed"], false);
    assert_eq!(non_partial_doc["rubric_eligible"], false);
    assert!(
        non_partial_doc["merged_teachability"]["non_partial_scaffold_only_trap_count"]
            .as_u64()
            .unwrap()
            >= 2
    );
}

#[test]
fn staged_audit_live_crosswalk_aliases_boost_row5_without_cycles() {
    let repo = repo_root();
    let staged_dir = repo.join("data/staged");
    let tmp = TempDir::new().unwrap();
    let report_out = tmp.path().join("staged-report.json");
    let merged_out = tmp.path().join("merged-graph.json");

    let out = run_audit(&[
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--staged-report-out",
        report_out.to_str().unwrap(),
        "--merged-graph-out",
        merged_out.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        out.status.success(),
        "live staged audit failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&fs::read(&report_out).unwrap()).unwrap();
    assert_eq!(report["passed"], true);
    assert_eq!(report["simulated_approved_cycle_count"], 0);
    assert_eq!(report["prompt_collisions"].as_array().unwrap().len(), 0);
    let unscaffolded = report["merged_teachability"]["strict_unscaffolded_lps"]
        .as_u64()
        .unwrap();
    assert!(
        unscaffolded >= 2707,
        "expected Row 5 strict_unscaffolded_lps >= 2707, got {unscaffolded}"
    );

    let merged: LpGraph = serde_json::from_slice(&fs::read(&merged_out).unwrap()).unwrap();
    for legacy in [
        "lp:lex.michi.road",
        "lp:lex.keisan-suru.calculate",
        "lp:lex.shinpai.worry-noun",
        "lp:lex.kata.person-respectful",
        "lp:disc.arigatou-gozaimashita",
        "lp:morph.plain-neg.irreg-suru",
    ] {
        assert!(
            !merged
                .external_scaffolds
                .contains(&ScaffoldId::from(format!("ext:{legacy}"))),
            "merged external_scaffolds should have resolved ext:{legacy}"
        );
    }

    let strict_out = run_audit(&[
        "--graph",
        merged_out.to_str().unwrap(),
        "--strict-acyclic",
        "--format",
        "json",
    ]);
    assert!(
        strict_out.status.success(),
        "strict-acyclic graph audit failed:\n{}",
        String::from_utf8_lossy(&strict_out.stderr)
    );
}
