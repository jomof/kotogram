use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_contracts::{sha256_hex, LetterGrade, RowStatus, ScorecardSnapshot, ALL_SUBGATE_SPECS};
use serde_json::{json, Value};
use tempfile::TempDir;

const COMMIT: &str = "e419d77";
const CAPTURED_AT: &str = "2026-12-27T06:00:00Z";

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn write_json(dir: &Path, name: &str, value: &Value) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    path
}

fn run_audit_raw(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .arg("audit")
        .args(args)
        .output()
        .expect("run kg audit")
}

fn run_audit_json(evidence: &[&Path], extra: &[&str]) -> ScorecardSnapshot {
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
    for p in evidence {
        cmd.arg("--evidence").arg(p);
    }
    cmd.args(extra);
    let out = cmd.output().expect("run kg audit --evidence");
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

fn base_bundle() -> Value {
    json!({
        "schema": "kotogram-evidence-bundle/v1",
        "git_commit": COMMIT,
        "content_edition": "unratified",
        "edition_digest": null,
        "corpus_snapshot_digest": null,
        "captured_at": CAPTURED_AT,
        "verifier_id": "gate-verify",
        "verifier_model": "hydrogen-l-tf-high",
        "author_ids": ["audit-ingest", "repair-turns"],
        "subgates": []
    })
}

fn make_subgate_json(id: &str, case_ids: &[&str], passed: &[&str], failed: &[&str]) -> Value {
    json!({
        "subgate_id": id,
        "denominator": case_ids.len(),
        "case_ids": case_ids,
        "passed_case_ids": passed,
        "failed_case_ids": failed,
        "command_or_harness": "cargo test --offline",
        "evidence_uri": format!("logs/{id}.log")
    })
}

#[test]
fn missing_or_malformed_evidence_file_returns_clean_error() {
    let tmp = TempDir::new().unwrap();
    let missing = tmp.path().join("does-not-exist.json");
    let out = run_audit_raw(&["--evidence", missing.to_str().unwrap()]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("failed to read evidence file"),
        "unexpected stderr: {stderr}"
    );

    let bad_json = tmp.path().join("bad.json");
    fs::write(&bad_json, b"{not valid json").unwrap();
    let out = run_audit_raw(&["--evidence", bad_json.to_str().unwrap()]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed to parse evidence bundle"));

    let mut wrong_schema = base_bundle();
    wrong_schema["schema"] = json!("kotogram-evidence-bundle/v999");
    let p = write_json(tmp.path(), "wrong-schema.json", &wrong_schema);
    let out = run_audit_raw(&[
        "--evidence",
        p.to_str().unwrap(),
        "--git-commit",
        COMMIT,
        "--captured-at",
        CAPTURED_AT,
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed to evaluate evidence bundles"));

    let mut unknown_field = base_bundle();
    unknown_field["surprise"] = json!(true);
    let p_unk = write_json(tmp.path(), "unknown-field.json", &unknown_field);
    let out = run_audit_raw(&["--evidence", p_unk.to_str().unwrap()]);
    assert!(!out.status.success());

    // Ratified target without --edition-digest is rejected cleanly.
    let out = run_audit_raw(&["--content-edition", "v1.0.0"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("requires --edition-digest"));
}

#[test]
fn stale_commit_edition_and_digests_zero_credit_and_set_stale() {
    let tmp = TempDir::new().unwrap();

    // 1. Stale git_commit on Row 1 + Row 4.
    let mut b = base_bundle();
    b["git_commit"] = json!("deadbee");
    b["row1"] = json!({
        "audited_dispositions": 100,
        "strict_imported_complete": 100,
        "required_import_total": 100,
        "quarantined": 0,
        "excluded_approved": 0,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "row1.json"
    });
    b["subgates"] = json!([make_subgate_json(
        "row4_lifecycle",
        &["lc.1", "lc.2"],
        &["lc.1", "lc.2"],
        &[]
    )]);
    let p = write_json(tmp.path(), "stale-commit.json", &b);
    let snap = run_audit_json(&[&p], &[]);
    assert!(snap.rows[0].stale);
    assert_eq!(snap.rows[0].earned_points, 0.0);
    assert_eq!(snap.rows[0].numerator, Some(0));
    assert_eq!(snap.rows[0].denominator, Some(1374));
    assert!(snap.rows[3].stale);
    assert_eq!(snap.rows[3].earned_points, 0.0);
    assert_eq!(snap.raw_total, 0.0);

    // 2. Bundle tries to self-declare ratified edition against unratified target.
    let mut b_ed = base_bundle();
    b_ed["content_edition"] = json!("v1.0.0");
    b_ed["edition_digest"] = json!("sha256:1111");
    b_ed["subgates"] = json!([make_subgate_json(
        "row4_lifecycle",
        &["lc.1"],
        &["lc.1"],
        &[]
    )]);
    let p_ed = write_json(tmp.path(), "stale-edition.json", &b_ed);
    let snap_ed = run_audit_json(&[&p_ed], &[]);
    assert!(snap_ed.rows[3].stale);
    assert_eq!(snap_ed.rows[3].earned_points, 0.0);

    // 3. Edition/corpus digest mismatch when target specifies them.
    let mut b_dig = base_bundle();
    b_dig["content_edition"] = json!("v1.0.0");
    b_dig["edition_digest"] = json!("sha256:wrong");
    b_dig["corpus_snapshot_digest"] = json!("sha256:corpus-wrong");
    b_dig["subgates"] = json!([make_subgate_json(
        "row4_lifecycle",
        &["lc.1"],
        &["lc.1"],
        &[]
    )]);
    let p_dig = write_json(tmp.path(), "stale-digest.json", &b_dig);
    let snap_dig = run_audit_json(
        &[&p_dig],
        &[
            "--content-edition",
            "v1.0.0",
            "--edition-digest",
            "sha256:right",
            "--corpus-snapshot-digest",
            "sha256:corpus-right",
        ],
    );
    assert!(snap_dig.rows[3].stale);
    assert_eq!(snap_dig.rows[3].earned_points, 0.0);

    // 4. Mixed fresh + stale subgates in the same row -> entire row is marked stale & 0.0.
    let mut fresh = base_bundle();
    fresh["subgates"] = json!([make_subgate_json("row6_ime_golden", &["i1"], &["i1"], &[])]);
    let mut stale = base_bundle();
    stale["git_commit"] = json!("0000000");
    stale["subgates"] = json!([make_subgate_json(
        "row6_lattice_suite",
        &["l1"],
        &["l1"],
        &[]
    )]);
    let pf = write_json(tmp.path(), "fresh-r6.json", &fresh);
    let ps = write_json(tmp.path(), "stale-r6.json", &stale);
    let snap_mix = run_audit_json(&[&pf, &ps], &[]);
    assert!(snap_mix.rows[5].stale);
    assert_eq!(snap_mix.rows[5].earned_points, 0.0);
}

#[test]
fn fabricated_duplicate_overlap_and_zero_denominator_cases_are_rejected() {
    let tmp = TempDir::new().unwrap();
    let mut b = base_bundle();
    b["subgates"] = json!([
        // Fabricated passed case ID not in frozen set.
        make_subgate_json("row4_lifecycle", &["a", "b"], &["a", "invented"], &[]),
        // Duplicate frozen case ID.
        make_subgate_json("row5_witness_audit", &["a", "a"], &["a"], &[]),
        // Duplicate passed case IDs pushing numerator > denominator.
        {
            "subgate_id": "row6_ime_golden",
            "case_ids": ["a"],
            "passed_case_ids": ["a", "a"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "logs/ime.log"
        },
        // Case present in both passed and failed.
        make_subgate_json("row6_lattice_suite", &["a", "b"], &["a"], &["a"]),
        // Zero denominator (empty case_ids).
        make_subgate_json("row8_srs_replay_calibration", &[], &[], &[]),
        // Declared denominator mismatch.
        {
            "subgate_id": "row8_debt_damping_ablation",
            "denominator": 5,
            "case_ids": ["a", "b"],
            "passed_case_ids": ["a", "b"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "logs/ablation.log"
        },
        // Fabricated failed case ID.
        make_subgate_json("row9_cli_a11y", &["a"], &["a"], &["ghost"])
    ]);
    let p = write_json(tmp.path(), "fabricated.json", &b);
    let snap = run_audit_json(&[&p], &[]);

    assert_eq!(snap.raw_total, 0.0);
    assert!(snap.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("fabricated_passed_case_id")));
    assert!(snap.rows[4]
        .failed_checks
        .iter()
        .any(|c| c.contains("duplicate_frozen_case_id")));
    assert!(snap.rows[5]
        .failed_checks
        .iter()
        .any(|c| c.contains("duplicate_passed_case_id")));
    assert!(snap.rows[5]
        .failed_checks
        .iter()
        .any(|c| c.contains("passed_exceeds_denominator")));
    assert!(snap.rows[5]
        .failed_checks
        .iter()
        .any(|c| c.contains("case_in_both_passed_and_failed")));
    assert!(snap.rows[7]
        .failed_checks
        .iter()
        .any(|c| c.contains("zero_denominator")));
    assert!(snap.rows[7]
        .failed_checks
        .iter()
        .any(|c| c.contains("denominator_mismatch")));
    assert!(snap.rows[8]
        .failed_checks
        .iter()
        .any(|c| c.contains("fabricated_failed_case_id")));
}

#[test]
fn replay_duplicate_conflict_and_self_attestation_are_rejected() {
    let tmp = TempDir::new().unwrap();

    // 1. Same file passed twice (exact payload replay).
    let mut b1 = base_bundle();
    b1["subgates"] = json!([make_subgate_json("row4_lifecycle", &["c1"], &["c1"], &[])]);
    let p1 = write_json(tmp.path(), "b1.json", &b1);
    let snap = run_audit_json(&[&p1, &p1], &[]);
    assert_eq!(snap.rows[3].earned_points, 0.0);
    assert!(snap.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("replayed_subgate_evidence") || c.contains("replayed_bundle_payload")));

    // 2. Conflicting subgate across two bundles.
    let mut b2 = base_bundle();
    b2["subgates"] = json!([make_subgate_json("row4_lifecycle", &["c1"], &[], &["c1"])]);
    let p2 = write_json(tmp.path(), "b2.json", &b2);
    let snap_conf = run_audit_json(&[&p1, &p2], &[]);
    assert_eq!(snap_conf.rows[3].earned_points, 0.0);
    assert!(snap_conf.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("conflicting_subgate_evidence")));

    // 3. Conflicting bundle_id across distinct disjoint bundles rejects both.
    let mut id_a = base_bundle();
    id_a["bundle_id"] = json!("run-42");
    id_a["subgates"] = json!([make_subgate_json("row4_lifecycle", &["c1"], &["c1"], &[])]);
    let mut id_b = base_bundle();
    id_b["bundle_id"] = json!("run-42");
    id_b["subgates"] = json!([make_subgate_json(
        "row5_witness_audit",
        &["f1"],
        &["f1"],
        &[]
    )]);
    let pid_a = write_json(tmp.path(), "id-a.json", &id_a);
    let pid_b = write_json(tmp.path(), "id-b.json", &id_b);
    let snap_id = run_audit_json(&[&pid_a, &pid_b], &[]);
    assert_eq!(snap_id.raw_total, 0.0);
    assert!(snap_id.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("conflicting_bundle_id:run-42")));
    assert!(snap_id.rows[4]
        .failed_checks
        .iter()
        .any(|c| c.contains("conflicting_bundle_id:run-42")));

    // 4. Duplicate subgate within a single bundle.
    let mut dup_in = base_bundle();
    dup_in["subgates"] = json!([
        make_subgate_json("row4_lifecycle", &["c1"], &["c1"], &[]),
        make_subgate_json("row4_lifecycle", &["c1"], &["c1"], &[])
    ]);
    let p_dup = write_json(tmp.path(), "dup-in.json", &dup_in);
    let snap_dup = run_audit_json(&[&p_dup], &[]);
    assert_eq!(snap_dup.rows[3].earned_points, 0.0);
    assert!(snap_dup.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("duplicate_subgate_in_bundle")));

    // 5. Duplicate Row 1 across two bundles.
    let mut r1_a = base_bundle();
    r1_a["row1"] = json!({
        "audited_dispositions": 10,
        "strict_imported_complete": 10,
        "required_import_total": 10,
        "quarantined": 0,
        "excluded_approved": 0,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "m1.json"
    });
    let mut r1_b = base_bundle();
    r1_b["row1"] = json!({
        "audited_dispositions": 20,
        "strict_imported_complete": 20,
        "required_import_total": 20,
        "quarantined": 0,
        "excluded_approved": 0,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "m2.json"
    });
    let pr1_a = write_json(tmp.path(), "r1-a.json", &r1_a);
    let pr1_b = write_json(tmp.path(), "r1-b.json", &r1_b);
    let snap_r1 = run_audit_json(&[&pr1_a, &pr1_b], &[]);
    assert_eq!(snap_r1.rows[0].earned_points, 0.0);
    assert!(snap_r1.rows[0]
        .failed_checks
        .iter()
        .any(|c| c.contains("conflicting_row1_evidence")));

    // 6. Segregation of duties: verifier == author (case-insensitive) and empty author_ids.
    let mut self_cert = base_bundle();
    self_cert["verifier_id"] = json!("Audit-Ingest");
    self_cert["subgates"] = json!([make_subgate_json("row4_lifecycle", &["c1"], &["c1"], &[])]);
    let p_sc = write_json(tmp.path(), "self-cert.json", &self_cert);
    let snap_sc = run_audit_json(&[&p_sc], &[]);
    assert_eq!(snap_sc.rows[3].earned_points, 0.0);
    assert!(snap_sc.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("segregation_of_duties_violation")));

    // 7. Per-subgate author overlap rejects only the overlapping subgate.
    let mut partial_sod = base_bundle();
    partial_sod["subgates"] = json!([
        make_subgate_json("row6_ime_golden", &["i1"], &["i1"], &[]),
        {
            "subgate_id": "row6_lattice_suite",
            "case_ids": ["l1"],
            "passed_case_ids": ["l1"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "logs/lat.log",
            "author_ids": ["GATE-VERIFY"]
        }
    ]);
    let p_ps = write_json(tmp.path(), "partial-sod.json", &partial_sod);
    let snap_ps = run_audit_json(&[&p_ps], &[]);
    assert_eq!(snap_ps.rows[5].earned_points, 4.0);
    assert!(snap_ps.rows[5]
        .failed_checks
        .iter()
        .any(|c| c.contains("row6_lattice_suite:segregation_of_duties_violation")));

    // 8. Missing author_ids rejected.
    let mut no_auth = base_bundle();
    no_auth["author_ids"] = json!([]);
    no_auth["subgates"] = json!([make_subgate_json("row4_lifecycle", &["c1"], &["c1"], &[])]);
    let p_na = write_json(tmp.path(), "no-auth.json", &no_auth);
    let snap_na = run_audit_json(&[&p_na], &[]);
    assert_eq!(snap_na.rows[3].earned_points, 0.0);
    assert!(snap_na.rows[3]
        .failed_checks
        .iter()
        .any(|c| c.contains("missing_author_ids")));
}

#[test]
fn artifact_sha256_verification_accepts_matches_and_rejects_mismatches() {
    let tmp = TempDir::new().unwrap();
    let ok_bytes = b"verified test output\n";
    let ok_hash = sha256_hex(ok_bytes);
    let ok_path = tmp.path().join("ok.log");
    fs::write(&ok_path, ok_bytes).unwrap();

    let file_uri_bytes = b"file-uri artifact\n";
    let file_uri_hash = sha256_hex(file_uri_bytes);
    let file_uri_path = tmp.path().join("abs.log");
    fs::write(&file_uri_path, file_uri_bytes).unwrap();

    let bad_path = tmp.path().join("tampered.log");
    fs::write(&bad_path, b"tampered").unwrap();

    let manifest_bytes = b"{\"files\":[]}\n";
    let manifest_path = tmp.path().join("manifest.json");
    fs::write(&manifest_path, manifest_bytes).unwrap();

    let mut b = base_bundle();
    b["row1"] = json!({
        "audited_dispositions": 10,
        "strict_imported_complete": 10,
        "required_import_total": 10,
        "quarantined": 0,
        "excluded_approved": 0,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "manifest.json",
        "manifest_sha256": format!("sha256:{}", "0".repeat(64))
    });
    b["subgates"] = json!([
        {
            "subgate_id": "row4_lifecycle",
            "case_ids": ["c1"],
            "passed_case_ids": ["c1"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "ok.log",
            "artifact_sha256": format!("sha256:{ok_hash}")
        },
        {
            "subgate_id": "row5_witness_audit",
            "case_ids": ["f1"],
            "passed_case_ids": ["f1"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": format!("file://{}", file_uri_path.display()),
            "artifact_sha256": file_uri_hash.to_ascii_uppercase()
        },
        {
            "subgate_id": "row6_ime_golden",
            "case_ids": ["i1"],
            "passed_case_ids": ["i1"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "tampered.log",
            "artifact_sha256": ok_hash
        },
        {
            "subgate_id": "row9_cli_a11y",
            "case_ids": ["u1"],
            "passed_case_ids": ["u1"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "missing.log",
            "artifact_sha256": "a".repeat(64)
        },
        {
            "subgate_id": "row10_build_pure_rust",
            "case_ids": ["b1"],
            "passed_case_ids": ["b1"],
            "failed_case_ids": [],
            "command_or_harness": "cargo test",
            "evidence_uri": "https://example.com/log.txt",
            "artifact_sha256": "b".repeat(64)
        }
    ]);
    let p = write_json(tmp.path(), "digests.json", &b);
    let snap = run_audit_json(&[&p], &[]);

    assert_eq!(snap.rows[0].earned_points, 0.0);
    assert!(snap.rows[0]
        .failed_checks
        .iter()
        .any(|c| c.contains("row1_manifest_sha256_mismatch")));
    assert_eq!(snap.rows[3].earned_points, 3.0);
    assert_eq!(snap.rows[4].earned_points, 3.0);
    assert_eq!(snap.rows[5].earned_points, 0.0);
    assert!(snap.rows[5]
        .failed_checks
        .iter()
        .any(|c| c.contains("artifact_sha256_mismatch")));
    assert_eq!(snap.rows[8].earned_points, 0.0);
    assert!(snap.rows[8]
        .failed_checks
        .iter()
        .any(|c| c.contains("artifact_unreadable")));
    assert_eq!(snap.rows[9].earned_points, 0.0);
    assert!(snap.rows[9]
        .failed_checks
        .iter()
        .any(|c| c.contains("artifact_unreadable")));
}

#[test]
fn valid_row1_and_subgates_merge_deterministically_with_exact_truncation_and_caps() {
    let tmp = TempDir::new().unwrap();
    let manifest = tmp.path().join("row1-manifest.json");
    let manifest_bytes = b"{\"batch\":0}\n";
    fs::write(&manifest, manifest_bytes).unwrap();
    let manifest_hash = sha256_hex(manifest_bytes);

    let mut b_a = base_bundle();
    b_a["seeds"] = json!([42, 7]);
    b_a["row1"] = json!({
        "denominator": 1374,
        "audited_dispositions": 25,
        "strict_imported_complete": 15,
        "required_import_total": 20,
        "quarantined": 5,
        "excluded_approved": 5,
        "split_sources_complete": 1,
        "split_sources_total": 2,
        "manifest_ref": "row1-manifest.json",
        "manifest_sha256": format!("sha256:{manifest_hash}"),
        "exclusions": [
            {"file": "n5/dup1.yaml", "classification": "redundant", "reason": "duplicate", "approved_by": "jp-review"},
            {"file": "n5/dup2.yaml", "classification": "redundant", "reason": "duplicate", "approved_by": "jp-review"},
            {"file": "n5/dup3.yaml", "classification": "redundant", "reason": "duplicate", "approved_by": "jp-review"},
            {"file": "n4/bad1.yaml", "classification": "invalid", "reason": "broken", "approved_by": "jp-review"},
            {"file": "n3/bad2.yaml", "classification": "invalid", "reason": "broken", "approved_by": "jp-review"}
        ]
    });
    // Row 6 IME: 4.0 * 23 / 80 = 1.15 exact (IEEE 754 guard).
    let ime_cases: Vec<String> = (0..80).map(|i| format!("ime.{i}")).collect();
    let ime_passed = ime_cases[..23].to_vec();
    b_a["subgates"] = json!([
        {
            "subgate_id": "row6_ime_golden",
            "case_ids": ime_cases,
            "passed_case_ids": ime_passed,
            "command_or_harness": "cargo test -p kg-input",
            "evidence_uri": "logs/ime.log"
        },
        // Edition-gated while unratified -> must remain 0.0 / unmeasured.
        make_subgate_json("row2_grammar_n5", &["g1", "g2"], &["g1", "g2"], &[]),
        make_subgate_json("row3_vocab_tier_core", &["v1"], &["v1"], &[]),
        make_subgate_json("row4_sentence_supply_grammar", &["s1"], &["s1"], &[]),
        make_subgate_json("row8_human_efficacy", &["h1"], &["h1"], &[])
    ]);

    let mut b_b = base_bundle();
    b_b["seeds"] = json!([7, 99]);
    // Row 6 lattice: 5.0 * 1 / 3 = 1.666... -> 1.66 (never rounds up).
    // Row 4 lifecycle: 3.0 * 2 / 3 = 2.00 exact.
    b_b["subgates"] = json!([
        make_subgate_json("row6_lattice_suite", &["l1", "l2", "l3"], &["l1"], &["l2"]),
        make_subgate_json(
            "row4_lifecycle",
            &["c1", "c2", "c3"],
            &["c1", "c2"],
            &["c3"]
        )
    ]);

    let pa = write_json(tmp.path(), "a.json", &b_a);
    let pb = write_json(tmp.path(), "b.json", &b_b);

    let out_ab = Command::new(kg_bin())
        .args([
            "audit",
            "--format",
            "json",
            "--captured-at",
            CAPTURED_AT,
            "--git-commit",
            COMMIT,
            "--evidence",
            pa.to_str().unwrap(),
            "--evidence",
            pb.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let out_ba = Command::new(kg_bin())
        .args([
            "audit",
            "--format",
            "json",
            "--captured-at",
            CAPTURED_AT,
            "--git-commit",
            COMMIT,
            "--evidence",
            pb.to_str().unwrap(),
            "--evidence",
            pa.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_ab.status.success());
    assert_eq!(
        out_ab.stdout, out_ba.stdout,
        "merge must be order-invariant"
    );

    let snap: ScorecardSnapshot = serde_json::from_slice(&out_ab.stdout).unwrap();
    snap.validate().unwrap();
    assert_eq!(snap.seeds, vec![7, 42, 99]);
    // Row 1: floor(350 * 25 / 1374) + floor(150 * 15 / 20) = 6 + 112 = 118 cp -> 1.18
    assert_eq!(snap.rows[0].earned_points, 1.18);
    assert_eq!(snap.rows[0].numerator, Some(25));
    assert_eq!(snap.rows[0].denominator, Some(1374));
    assert_eq!(snap.rows[0].strict_imported, Some(15));
    assert_eq!(snap.rows[0].quarantined, Some(5));
    assert_eq!(snap.rows[0].excluded_approved, Some(5));
    // Rows 2, 3, 8 stayed unmeasured & 0.0.
    assert_eq!(snap.rows[1].status, RowStatus::Unmeasured);
    assert_eq!(snap.rows[1].earned_points, 0.0);
    assert_eq!(snap.rows[2].status, RowStatus::Unmeasured);
    assert_eq!(snap.rows[2].earned_points, 0.0);
    assert_eq!(snap.rows[7].status, RowStatus::Unmeasured);
    assert_eq!(snap.rows[7].earned_points, 0.0);
    // Row 4: lifecycle 2.00 measured, supply blocked.
    assert_eq!(snap.rows[3].status, RowStatus::Measured);
    assert_eq!(snap.rows[3].earned_points, 2.0);
    // Row 6: 1.15 + 1.66 = 2.81
    assert_eq!(snap.rows[5].earned_points, 2.81);
    // Raw: 1.18 + 2.00 + 2.81 = 5.99
    assert_eq!(snap.raw_total, 5.99);
    assert_eq!(snap.effective_total, 5.99);
    assert_eq!(snap.letter_grade, LetterGrade::F);
    assert!(snap
        .active_caps
        .iter()
        .any(|c| c.cap == 89 && c.reason == "content_edition_unratified"));

    // Verify text output renders 1.15 without float drift to 1.14.
    let txt = Command::new(kg_bin())
        .args([
            "audit",
            "--format",
            "text",
            "--captured-at",
            CAPTURED_AT,
            "--git-commit",
            COMMIT,
            "--evidence",
            pa.to_str().unwrap(),
            "--evidence",
            pb.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(txt.status.success());
    let stdout = String::from_utf8(txt.stdout).unwrap();
    assert!(stdout.contains("Raw Total: 5.99 / 100.00"), "{stdout}");
    assert!(stdout.contains("1.15/4.00"), "{stdout}");
    assert!(stdout.contains("1.66/5.00"), "{stdout}");
    assert!(stdout.contains("Active Hard Caps:"), "{stdout}");
}

#[test]
fn row1_rejects_shrunk_required_denominator_and_self_approved_exclusions() {
    let tmp = TempDir::new().unwrap();

    let mut shrunk = base_bundle();
    shrunk["row1"] = json!({
        "audited_dispositions": 100,
        "strict_imported_complete": 1,
        "required_import_total": 1,
        "quarantined": 0,
        "excluded_approved": 0,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "m.json"
    });
    let ps = write_json(tmp.path(), "shrunk.json", &shrunk);
    let snap_s = run_audit_json(&[&ps], &[]);
    assert_eq!(snap_s.rows[0].earned_points, 0.0);
    assert!(snap_s.rows[0]
        .failed_checks
        .iter()
        .any(|c| c.contains("row1_unaccounted_audited_files")));

    let mut self_ex = base_bundle();
    self_ex["row1"] = json!({
        "audited_dispositions": 1,
        "strict_imported_complete": 0,
        "required_import_total": 0,
        "quarantined": 0,
        "excluded_approved": 1,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "m.json",
        "exclusions": [
            {"file": "n5/x.yaml", "classification": "invalid", "reason": "bad", "approved_by": "audit-ingest"}
        ]
    });
    let pe = write_json(tmp.path(), "self-ex.json", &self_ex);
    let snap_e = run_audit_json(&[&pe], &[]);
    assert_eq!(snap_e.rows[0].earned_points, 0.0);
    assert!(snap_e.rows[0]
        .failed_checks
        .iter()
        .any(|c| c.contains("row1_exclusion_self_approved")));

    let mut excl_in_strict = base_bundle();
    excl_in_strict["row1"] = json!({
        "audited_dispositions": 10,
        "strict_imported_complete": 6,
        "required_import_total": 5,
        "quarantined": 0,
        "excluded_approved": 5,
        "split_sources_complete": 0,
        "split_sources_total": 0,
        "manifest_ref": "m.json"
    });
    let px = write_json(tmp.path(), "excl-strict.json", &excl_in_strict);
    let snap_x = run_audit_json(&[&px], &[]);
    assert_eq!(snap_x.rows[0].earned_points, 0.0);
    assert!(snap_x.rows[0]
        .failed_checks
        .iter()
        .any(|c| c.contains("row1_strict_imported_exceeds_audited_non_excluded")));
}

#[test]
fn ratified_cap_tiers_89_and_59_clamp_effective_total_preserving_raw() {
    let tmp = TempDir::new().unwrap();
    let mut subgates = Vec::new();
    for spec in ALL_SUBGATE_SPECS {
        if spec.key == "row8_human_efficacy" {
            continue;
        }
        subgates.push(make_subgate_json(spec.key, &["ok"], &["ok"], &[]));
    }
    let mut b = json!({
        "schema": "kotogram-evidence-bundle/v1",
        "git_commit": COMMIT,
        "content_edition": "v1.0.0",
        "edition_digest": "sha256:ed1",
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
    });
    let p = write_json(tmp.path(), "ratified-89.json", &b);
    let flags = [
        "--content-edition",
        "v1.0.0",
        "--edition-digest",
        "sha256:ed1",
        "--corpus-snapshot-digest",
        "sha256:corp1",
    ];
    let snap_89 = run_audit_json(&[&p], &flags);
    assert_eq!(snap_89.raw_total, 92.0);
    assert_eq!(snap_89.effective_total, 89.0);
    assert_eq!(snap_89.letter_grade, LetterGrade::B);

    b["hard_caps"] = json!([{"kind": "answer_or_holdout_leak", "detail": "test"}]);
    let p59 = write_json(tmp.path(), "ratified-59.json", &b);
    let snap_59 = run_audit_json(&[&p59], &flags);
    assert_eq!(snap_59.raw_total, 92.0);
    assert_eq!(snap_59.effective_total, 59.0);
    assert_eq!(snap_59.letter_grade, LetterGrade::F);
}

#[test]
fn row10_all_or_nothing_subgates_require_full_pass() {
    let tmp = TempDir::new().unwrap();
    let mut b = base_bundle();
    b["subgates"] = json!([
        make_subgate_json(
            "row10_build_pure_rust",
            &["b1", "b2", "b3"],
            &["b1", "b2"],
            &["b3"]
        ),
        make_subgate_json(
            "row10_load_p95",
            &["l1", "l2", "l3"],
            &["l1", "l2"],
            &["l3"]
        ),
        make_subgate_json(
            "row10_lfs_clean_clone",
            &["g1", "g2", "g3"],
            &["g1"],
            &["g2", "g3"]
        ),
        make_subgate_json("row10_storage_idempotency", &["s1", "s2"], &["s1"], &["s2"])
    ]);
    let p = write_json(tmp.path(), "r10-partial.json", &b);
    let snap = run_audit_json(&[&p], &[]);
    // Only proportional storage_idempotency (1/2 * 1.5 = 0.75) scores; the 3 all-or-nothing gates earn 0.00.
    assert_eq!(snap.rows[9].earned_points, 0.75);
    assert!(snap
        .active_caps
        .iter()
        .any(|c| c.cap == 99 && c.reason == "lfs_clean_clone_unverified"));
    assert!(snap
        .active_caps
        .iter()
        .any(|c| c.cap == 99 && c.reason == "load_target_missed"));

    // Full pass on build_pure_rust earns 1.50 -> 1.50 + 0.75 = 2.25.
    b["subgates"][0] = make_subgate_json(
        "row10_build_pure_rust",
        &["b1", "b2", "b3"],
        &["b1", "b2", "b3"],
        &[],
    );
    let p2 = write_json(tmp.path(), "r10-build-ok.json", &b);
    let snap2 = run_audit_json(&[&p2], &[]);
    assert_eq!(snap2.rows[9].earned_points, 2.25);
}

#[test]
fn tracked_redb_in_git_fires_cap_59_in_baseline_and_evidence_modes() {
    let repo_tmp = TempDir::new().unwrap();
    let repo_arg = repo_tmp.path().to_str().unwrap();
    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .args([
                "-C",
                repo_arg,
                "-c",
                "init.defaultBranch=main",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
            ])
            .args(args)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };

    run_git(&["init", "-q"]);
    let redb_path = repo_tmp.path().join("state/learner.redb");
    fs::create_dir_all(redb_path.parent().unwrap()).unwrap();
    // Dummy non-redb payload proves cap-59 triggers strictly on any tracked *.redb path.
    fs::write(&redb_path, b"dummy corrupt redb payload").unwrap();
    run_git(&["add", "-f", "state/learner.redb"]);
    run_git(&["commit", "-q", "-m", "track dummy redb"]);

    // Baseline mode fires cap 59.
    let base_snap = run_audit_json(&[], &["--repo-root", repo_arg]);
    assert!(base_snap
        .active_caps
        .iter()
        .any(|c| c.cap == 59 && c.reason == "private_learner_state_tracked_in_git"));
    assert_eq!(base_snap.lowest_active_cap().unwrap().cap, 59);
    assert!(base_snap.effective_total <= 59.0);
    assert_eq!(base_snap.letter_grade, LetterGrade::F);

    // Evidence mode clamps raw_total (92.0) down to 59.0 (F).
    let evidence_tmp = TempDir::new().unwrap();
    let subgates: Vec<Value> = ALL_SUBGATE_SPECS
        .iter()
        .filter(|spec| spec.key != "row8_human_efficacy")
        .map(|spec| make_subgate_json(spec.key, &["ok"], &["ok"], &[]))
        .collect();
    let bundle = json!({
        "schema": "kotogram-evidence-bundle/v1",
        "git_commit": COMMIT,
        "content_edition": "v1.0.0",
        "edition_digest": "sha256:ed1",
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
    });
    let bundle_path = write_json(evidence_tmp.path(), "ratified.json", &bundle);
    let ev_snap = run_audit_json(
        &[&bundle_path],
        &[
            "--repo-root",
            repo_arg,
            "--content-edition",
            "v1.0.0",
            "--edition-digest",
            "sha256:ed1",
            "--corpus-snapshot-digest",
            "sha256:corp1",
        ],
    );
    assert!(ev_snap
        .active_caps
        .iter()
        .any(|c| c.cap == 59 && c.reason == "private_learner_state_tracked_in_git"));
    assert_eq!(ev_snap.raw_total, 92.0);
    assert_eq!(ev_snap.effective_total, 59.0);
    assert_eq!(ev_snap.letter_grade, LetterGrade::F);

    // Removing the tracked *.redb (even with an untracked *.redb left behind) clears cap 59.
    run_git(&["rm", "-q", "state/learner.redb"]);
    run_git(&["commit", "-q", "-m", "remove tracked redb"]);
    let untracked = repo_tmp.path().join("state/untracked.redb");
    fs::create_dir_all(untracked.parent().unwrap()).unwrap();
    fs::write(&untracked, b"untracked").unwrap();
    let clean_snap = run_audit_json(&[], &["--repo-root", repo_arg]);
    assert!(!clean_snap
        .active_caps
        .iter()
        .any(|c| c.reason == "private_learner_state_tracked_in_git"));
}

#[test]
fn personal_use_cataloged_passes_audit_while_uncataloged_and_redb_enforce_cap_59() {
    use kg_contracts::audit_evidence::{
        evaluate_data_source_claims, DataClearanceStatus, DataRightsMode, DataSourceAuditClaim,
        LICENSING_CATALOG_REF,
    };

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let hash_repo_file = |rel: &str| {
        let bytes = fs::read(repo_root.join(rel)).expect("repo file readable");
        sha256_hex(&bytes)
    };
    let catalog_path = repo_root.join(LICENSING_CATALOG_REF);
    let catalog_sha = hash_repo_file(LICENSING_CATALOG_REF);

    let make_repo_claim = |card_id: &str, rel: &str, license: &str, src_ch: char| {
        let full = repo_root.join(rel);
        DataSourceAuditClaim {
            card_id: card_id.to_string(),
            data_card_ref: rel.to_string(),
            data_card_uri: Some(full.to_string_lossy().into_owned()),
            data_card_sha256: Some(hash_repo_file(rel)),
            catalog_ref: Some(LICENSING_CATALOG_REF.to_string()),
            catalog_uri: Some(catalog_path.to_string_lossy().into_owned()),
            catalog_sha256: Some(catalog_sha.clone()),
            license: license.to_string(),
            distribution_mode: DataRightsMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: DataClearanceStatus::Cleared,
            source_sha256: Some(std::iter::repeat_n(src_ch, 64).collect()),
        }
    };

    let read_disk_sha = |_src: &str, uri: &str| {
        fs::read(uri)
            .map(|bytes| sha256_hex(&bytes))
            .map_err(|e| format!("{uri}: {e}"))
    };

    // 1. Positive: all real on-disk cataloged personal-use dictionaries & frequency tables pass
    //    with zero UnlicensedContentInRepo caps, and CLI `kg audit --evidence` scores cleanly.
    let valid_claims = vec![
        make_repo_claim(
            "edrdg-jmdict",
            "docs/data-cards/jmdict-edrdg.md",
            "CC-BY-SA-4.0",
            '1',
        ),
        make_repo_claim(
            "ninjal-cejc",
            "docs/data-cards/cejc.md",
            "Proprietary-NINJAL-Research-Education",
            '2',
        ),
        make_repo_claim(
            "ninjal-bccwj",
            "docs/data-cards/bccwj.md",
            "Proprietary-NINJAL-Research-Education",
            '3',
        ),
        make_repo_claim(
            "ninjal-unidic",
            "docs/data-cards/unidic.md",
            "BSD-3-Clause",
            '4',
        ),
        make_repo_claim(
            "worksapp-sudachidict",
            "docs/data-cards/sudachidict.md",
            "Apache-2.0",
            '5',
        ),
    ];
    let ok_rights = evaluate_data_source_claims(&valid_claims, read_disk_sha);
    assert!(
        ok_rights.compliant,
        "expected compliant PersonalUseCataloged sources, got: {:?}",
        ok_rights.failed_checks
    );
    assert_eq!(ok_rights.personal_use_cataloged_count, 5);
    assert!(ok_rights.active_caps.is_empty());

    let tmp = TempDir::new().unwrap();
    let subgates: Vec<Value> = ALL_SUBGATE_SPECS
        .iter()
        .filter(|spec| spec.key != "row8_human_efficacy")
        .map(|spec| make_subgate_json(spec.key, &["ok"], &["ok"], &[]))
        .collect();
    let ratified_flags = [
        "--content-edition",
        "v1.0.0",
        "--edition-digest",
        "sha256:ed1",
        "--corpus-snapshot-digest",
        "sha256:corp1",
    ];
    let mut bundle = json!({
        "schema": "kotogram-evidence-bundle/v1",
        "git_commit": COMMIT,
        "content_edition": "v1.0.0",
        "edition_digest": "sha256:ed1",
        "corpus_snapshot_digest": "sha256:corp1",
        "captured_at": CAPTURED_AT,
        "verifier_id": "gate-verify",
        "verifier_model": "hydrogen-l-tf-high",
        "author_ids": ["revise-licensing"],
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
        "hard_caps": ok_rights.active_caps
    });
    let p_ok = write_json(tmp.path(), "personal-use-ok.json", &bundle);
    let snap_ok = run_audit_json(&[&p_ok], &ratified_flags);
    assert_eq!(snap_ok.raw_total, 92.0);
    assert_eq!(snap_ok.effective_total, 89.0);
    assert_eq!(snap_ok.letter_grade, LetterGrade::B);
    assert!(!snap_ok
        .active_caps
        .iter()
        .any(|c| c.reason == "unlicensed_content_in_repo"));

    // 2. Negative: uncataloged third-party source triggers UnlicensedContentInRepo (cap <= 59, F).
    let uncataloged_claim = DataSourceAuditClaim {
        card_id: "uncataloged-third-party-dict".to_string(),
        data_card_ref: "docs/data-cards/uncataloged-third-party-dict.md".to_string(),
        data_card_uri: None,
        data_card_sha256: Some("a".repeat(64)),
        catalog_ref: Some(LICENSING_CATALOG_REF.to_string()),
        catalog_uri: Some(catalog_path.to_string_lossy().into_owned()),
        catalog_sha256: Some(catalog_sha.clone()),
        license: "Unknown".to_string(),
        distribution_mode: DataRightsMode::PersonalUseCataloged,
        mit_repo_redistributable: false,
        clearance_status: DataClearanceStatus::Cleared,
        source_sha256: Some("b".repeat(64)),
    };
    let bad_rights = evaluate_data_source_claims(&[uncataloged_claim], read_disk_sha);
    assert!(!bad_rights.compliant);
    assert_eq!(bad_rights.active_caps.len(), 1);
    bundle["hard_caps"] = serde_json::to_value(&bad_rights.active_caps).unwrap();
    let p_bad = write_json(tmp.path(), "uncataloged-cap59.json", &bundle);
    let snap_bad = run_audit_json(&[&p_bad], &ratified_flags);
    assert_eq!(snap_bad.raw_total, 92.0);
    assert_eq!(snap_bad.effective_total, 59.0);
    assert_eq!(snap_bad.letter_grade, LetterGrade::F);
    assert!(snap_bad
        .active_caps
        .iter()
        .any(|c| c.cap == 59 && c.reason == "unlicensed_content_in_repo"));

    // 3. Negative: rejected Tatoeba source triggers UnlicensedContentInRepo (cap <= 59, F).
    let tatoeba_claim = make_repo_claim(
        "tatoeba-tanaka-rejected",
        "docs/data-cards/tatoeba-tanaka-rejected.md",
        "CC-BY-2.0-FR",
        '9',
    );
    let tat_rights = evaluate_data_source_claims(&[tatoeba_claim], read_disk_sha);
    assert!(!tat_rights.compliant);
    bundle["hard_caps"] = serde_json::to_value(&tat_rights.active_caps).unwrap();
    let p_tat = write_json(tmp.path(), "tatoeba-cap59.json", &bundle);
    let snap_tat = run_audit_json(&[&p_tat], &ratified_flags);
    assert_eq!(snap_tat.effective_total, 59.0);
    assert_eq!(snap_tat.letter_grade, LetterGrade::F);
    assert!(snap_tat
        .active_caps
        .iter()
        .any(|c| c.cap == 59 && c.reason == "unlicensed_content_in_repo"));

    // 4. Negative: PrivateLearnerStateInGit stays armed at cap 59 even with compliant sources.
    bundle["hard_caps"] = json!([{"kind": "private_learner_state_in_git", "detail": "state.redb"}]);
    let p_redb = write_json(tmp.path(), "redb-cap59.json", &bundle);
    let snap_redb = run_audit_json(&[&p_redb], &ratified_flags);
    assert_eq!(snap_redb.effective_total, 59.0);
    assert_eq!(snap_redb.letter_grade, LetterGrade::F);
    assert!(snap_redb
        .active_caps
        .iter()
        .any(|c| c.cap == 59 && c.reason == "private_learner_state_in_git"));
}
