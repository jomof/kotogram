#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_cli::dispositions::{
    CombinedDispositionsReport, COMBINED_DISPOSITIONS_SCHEMA, LEGACY_DISPOSITIONS_SCHEMA,
};
use kg_contracts::{
    sha256_hex, ExclusionKind, LetterGrade, RowStatus, ScorecardSnapshot, EVIDENCE_BUNDLE_SCHEMA,
    LEGACY_YAML_DENOMINATOR,
};
use serde_json::{json, Value};
use tempfile::TempDir;

const COMMIT: &str = "6da2680";
const CAPTURED_AT: &str = "2026-12-27T08:50:00Z";

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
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

fn sha_of(seed: &str) -> String {
    sha256_hex(seed.as_bytes())
}

fn make_file_entry(
    file: &str,
    sha256: &str,
    disposition: &str,
    status: &str,
    author: &str,
    reviewer: &str,
    exclusion_approval: Value,
) -> Value {
    json!({
        "file": file,
        "rel_path": format!("prior/data/grammar/{file}"),
        "sha256": sha256,
        "jlpt": "N5",
        "disposition": disposition,
        "status": status,
        "exclusion_approval": exclusion_approval,
        "author_ids": [author],
        "reviewer_id": reviewer,
    })
}

fn make_batch(
    index: u64,
    author: &str,
    reviewer: &str,
    files: Vec<Value>,
    exclusions: Vec<Value>,
) -> Value {
    let mut audited = 0_u64;
    let mut quarantined = 0_u64;
    let mut split_total = 0_u64;
    for f in &files {
        if f["status"] == "accepted" {
            audited += 1;
        } else if f["status"] == "quarantined" {
            quarantined += 1;
        }
        if f["disposition"] == "split_imported" {
            split_total += 1;
        }
    }
    let excluded = exclusions.len() as u64;
    let total = files.len() as u64;
    json!({
        "schema": LEGACY_DISPOSITIONS_SCHEMA,
        "batch": format!("batch{index}"),
        "edition": "unratified",
        "staged_content_rubric_eligible": false,
        "provenance": {
            "author_ids": [author],
            "reviewer_id": reviewer,
        },
        "summary": {
            "denominator": LEGACY_YAML_DENOMINATOR,
            "batch_files_total": total,
            "audited_dispositions": audited,
            "quarantined": quarantined,
            "excluded_approved": excluded,
            "required_import_total": LEGACY_YAML_DENOMINATOR - excluded,
            "strict_imported_complete": 0,
            "split_sources_total": split_total,
            "split_sources_complete": 0,
        },
        "exclusions": exclusions,
        "files": files,
    })
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn assert_fails_with(dir: &Path, extra_args: &[&str], needle: &str) {
    let tmp_out = TempDir::new().unwrap();
    let out_path = tmp_out.path().join("should-not-exist.json");
    let mut args = vec![
        "--dispositions-dir",
        dir.to_str().unwrap(),
        "--dispositions-out",
        out_path.to_str().unwrap(),
        "--format",
        "json",
        "--captured-at",
        CAPTURED_AT,
        "--git-commit",
        COMMIT,
    ];
    args.extend_from_slice(extra_args);
    let out = run_audit_raw(&args);
    assert!(
        !out.status.success(),
        "expected failure containing {needle:?}, but succeeded:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !out_path.exists(),
        "failed aggregation must not write --dispositions-out"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(needle),
        "expected stderr containing {needle:?}, got:\n{stderr}"
    );
}

#[test]
fn aggregates_committed_batches_without_self_certification_and_scores_via_evidence() {
    let root = repo_root();
    let disp_dir = root.join("data/dispositions");
    let grammar_doc: Value =
        serde_json::from_slice(&fs::read(root.join("data/obligations/grammar-v1.json")).unwrap())
            .unwrap();
    let edition_digest = format!("sha256:{}", grammar_doc["edition_digest"].as_str().unwrap());
    let tmp = TempDir::new().unwrap();
    let combined_path = tmp.path().join("reports/combined.json");

    let snap = run_audit_json(&[
        "--repo-root",
        root.to_str().unwrap(),
        "--content-edition",
        "v1.1.0",
        "--edition-digest",
        &edition_digest,
        "--dispositions-dir",
        disp_dir.to_str().unwrap(),
        "--dispositions-out",
        combined_path.to_str().unwrap(),
    ]);
    assert_eq!(snap.rows[0].status, RowStatus::Measured);
    assert_eq!(snap.rows[0].numerator, Some(0));
    assert_eq!(snap.rows[0].denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(snap.rows[0].earned_points, 0.0);
    assert_eq!(snap.raw_total, 0.0);
    assert_eq!(snap.effective_total, 0.0);
    assert_eq!(snap.letter_grade, LetterGrade::F);

    let combined_bytes = fs::read(&combined_path).expect("read combined.json");
    let combined_text = String::from_utf8(combined_bytes.clone()).expect("UTF-8 combined.json");
    assert!(!combined_text.contains(tmp.path().to_str().unwrap()));
    assert!(!combined_text.contains(root.to_str().unwrap()));

    let report: CombinedDispositionsReport =
        serde_json::from_slice(&combined_bytes).expect("parse combined report");
    assert_eq!(report.schema, COMBINED_DISPOSITIONS_SCHEMA);
    assert_eq!(report.edition.as_str(), "v1.1.0");
    assert_eq!(report.batch_count, 55);
    assert_eq!(report.batches.len(), 55);
    assert_eq!(report.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(report.total_files_processed, 1374);
    assert_eq!(report.audited_dispositions, 1374);
    assert_eq!(report.quarantined, 0);
    assert_eq!(report.excluded_approved, 1);
    assert_eq!(report.required_import_total, 1373);
    assert_eq!(report.strict_imported_complete, 1373);
    assert_eq!(report.split_sources_total, 214);
    assert_eq!(report.split_sources_complete, 214);
    assert!(!report.rubric_eligible);
    assert!(report.points_preview_note.contains("5.00/5.00"));
    assert!(report.points_preview_note.contains("NOT self-certified"));

    let expected_batches = [
        ("batch0.json", 25_u64, 0_u64, 0_u64, 7_u64),
        ("batch1.json", 25, 0, 1, 6),
        ("batch2.json", 25, 0, 0, 7),
        ("batch3.json", 25, 0, 0, 8),
        ("batch4.json", 25, 0, 0, 3),
        ("batch5.json", 25, 0, 0, 6),
        ("batch6.json", 25, 0, 0, 2),
        ("batch7.json", 25, 0, 0, 4),
        ("batch8.json", 25, 0, 0, 1),
        ("batch9.json", 25, 0, 0, 3),
        ("batch10.json", 25, 0, 0, 8),
        ("batch11.json", 25, 0, 0, 2),
        ("batch12.json", 25, 0, 0, 2),
        ("batch13.json", 25, 0, 0, 7),
        ("batch14.json", 25, 0, 0, 3),
        ("batch15.json", 25, 0, 0, 5),
        ("batch16.json", 25, 0, 0, 6),
        ("batch17.json", 25, 0, 0, 3),
        ("batch18.json", 25, 0, 0, 4),
        ("batch19.json", 25, 0, 0, 1),
        ("batch20.json", 25, 0, 0, 5),
        ("batch21.json", 25, 0, 0, 1),
        ("batch22.json", 25, 0, 0, 3),
        ("batch23.json", 25, 0, 0, 1),
        ("batch24.json", 25, 0, 0, 2),
        ("batch25.json", 25, 0, 0, 3),
        ("batch26.json", 25, 0, 0, 1),
        ("batch27.json", 25, 0, 0, 2),
        ("batch28.json", 25, 0, 0, 1),
        ("batch29.json", 25, 0, 0, 6),
        ("batch30.json", 25, 0, 0, 4),
        ("batch31.json", 25, 0, 0, 5),
        ("batch32.json", 25, 0, 0, 2),
        ("batch33.json", 25, 0, 0, 6),
        ("batch34.json", 25, 0, 0, 6),
        ("batch35.json", 25, 0, 0, 2),
        ("batch36.json", 25, 0, 0, 5),
        ("batch37.json", 25, 0, 0, 2),
        ("batch38.json", 25, 0, 0, 5),
        ("batch39.json", 25, 0, 0, 5),
        ("batch40.json", 25, 0, 0, 4),
        ("batch41.json", 25, 0, 0, 6),
        ("batch42.json", 25, 0, 0, 5),
        ("batch43.json", 25, 0, 0, 4),
        ("batch44.json", 25, 0, 0, 6),
        ("batch45.json", 25, 0, 0, 2),
        ("batch46.json", 25, 0, 0, 7),
        ("batch47.json", 25, 0, 0, 1),
        ("batch48.json", 25, 0, 0, 1),
        ("batch49.json", 25, 0, 0, 3),
        ("batch50.json", 25, 0, 0, 3),
        ("batch51.json", 25, 0, 0, 4),
        ("batch52.json", 25, 0, 0, 5),
        ("batch53.json", 25, 0, 0, 3),
        ("batch54.json", 24, 0, 0, 5),
    ];
    let mut digest_input = String::new();
    for (entry, (name, audited, quar, excl, split)) in
        report.batches.iter().zip(expected_batches.iter())
    {
        let raw_sha = sha256_hex(&fs::read(disp_dir.join(name)).unwrap());
        assert_eq!(entry.batch_file, *name);
        assert_eq!(entry.batch_sha256, raw_sha);
        assert_eq!(entry.audited_dispositions, *audited);
        assert_eq!(entry.quarantined, *quar);
        assert_eq!(entry.excluded_approved, *excl);
        assert_eq!(entry.split_sources_total, *split);
        digest_input.push_str(name);
        digest_input.push(':');
        digest_input.push_str(&raw_sha);
        digest_input.push('\n');
    }
    assert_eq!(report.combined_batches_sha256, sha_of(&digest_input));

    assert_eq!(
        report.author_ids,
        vec![
            "curator-b0-fix",
            "curator-b1",
            "curator-b1-fix",
            "curator-b10",
            "curator-b10-fix",
            "curator-b10-next",
            "curator-b11",
            "curator-b11-fix",
            "curator-b12",
            "curator-b13",
            "curator-b14",
            "curator-b15",
            "curator-b16",
            "curator-b17",
            "curator-b18",
            "curator-b19",
            "curator-b2",
            "curator-b2-fix",
            "curator-b20",
            "curator-b20-fix",
            "curator-b21",
            "curator-b22",
            "curator-b22-fix",
            "curator-b23",
            "curator-b24",
            "curator-b25",
            "curator-b26",
            "curator-b27",
            "curator-b28",
            "curator-b29",
            "curator-b29-fix",
            "curator-b3",
            "curator-b3-fix",
            "curator-b30",
            "curator-b31",
            "curator-b32",
            "curator-b33",
            "curator-b34",
            "curator-b35",
            "curator-b36",
            "curator-b37",
            "curator-b38",
            "curator-b38-fix",
            "curator-b39",
            "curator-b39-fix",
            "curator-b4",
            "curator-b4-fix",
            "curator-b40",
            "curator-b41",
            "curator-b42",
            "curator-b43",
            "curator-b44",
            "curator-b45",
            "curator-b46",
            "curator-b46-fix",
            "curator-b47",
            "curator-b48",
            "curator-b49",
            "curator-b5",
            "curator-b5-fix",
            "curator-b50",
            "curator-b51",
            "curator-b52",
            "curator-b53",
            "curator-b54",
            "curator-b6",
            "curator-b6-fixes",
            "curator-b7",
            "curator-b7-fixes",
            "curator-b8",
            "curator-b8-fixes",
            "curator-b9",
            "curator-b9-fixes",
            "curator-d22-orphans",
        ]
    );
    assert_eq!(
        report.reviewer_ids,
        vec![
            "review-b0-fixes",
            "review-b1-fixes",
            "review-b10",
            "review-b10-fix",
            "review-b11-fix",
            "review-b12",
            "review-b13",
            "review-b14",
            "review-b15",
            "review-b16",
            "review-b17",
            "review-b18",
            "review-b19",
            "review-b2-fixes",
            "review-b20-fix",
            "review-b21",
            "review-b22-fix",
            "review-b23",
            "review-b24",
            "review-b25",
            "review-b26",
            "review-b27",
            "review-b28",
            "review-b29-fix",
            "review-b3-fixes",
            "review-b30",
            "review-b31",
            "review-b32",
            "review-b33",
            "review-b34",
            "review-b35",
            "review-b36-v2",
            "review-b37",
            "review-b38-fix",
            "review-b39-fix",
            "review-b4-fixes",
            "review-b40",
            "review-b41",
            "review-b42",
            "review-b43",
            "review-b44",
            "review-b45",
            "review-b46-fix",
            "review-b47",
            "review-b48",
            "review-b49",
            "review-b5-fixes",
            "review-b50",
            "review-b51",
            "review-b52",
            "review-b53",
            "review-b54",
            "review-b6-fixes",
            "review-b7",
            "review-b7-b8-merges",
            "review-b7-fixes",
            "review-b8",
            "review-b8-fixes",
            "review-b9",
            "review-b9-fixes",
            "review-d22-orphans",
        ]
    );
    assert_eq!(report.exclusions.len(), 1);
    assert_eq!(
        report.exclusions[0].file,
        "prior/data/grammar/い-Adjective[stem] (stem).yaml"
    );
    assert_eq!(
        report.exclusions[0].classification,
        ExclusionKind::Redundant
    );

    // Output bytes must be deterministic even when copied into a different directory.
    let copy_dir = tmp.path().join("copied");
    fs::create_dir_all(&copy_dir).unwrap();
    for (name, _, _, _, _) in expected_batches {
        fs::copy(disp_dir.join(name), copy_dir.join(name)).unwrap();
    }
    let combined_copy_path = tmp.path().join("combined-copy.json");
    let _ = run_audit_json(&[
        "--content-edition",
        "v1.1.0",
        "--edition-digest",
        &edition_digest,
        "--dispositions-dir",
        copy_dir.to_str().unwrap(),
        "--dispositions-out",
        combined_copy_path.to_str().unwrap(),
    ]);
    assert_eq!(combined_bytes, fs::read(&combined_copy_path).unwrap());

    // Text mode prints informational diagnostics while keeping Row 1 at 0/1374.
    let text_out = run_audit_raw(&[
        "--repo-root",
        root.to_str().unwrap(),
        "--content-edition",
        "v1.1.0",
        "--edition-digest",
        &edition_digest,
        "--dispositions-dir",
        disp_dir.to_str().unwrap(),
        "--captured-at",
        CAPTURED_AT,
        "--git-commit",
        COMMIT,
    ]);
    assert!(text_out.status.success());
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(stdout.contains("Legacy Dispositions Aggregation Diagnostics"));
    assert!(stdout.contains("0/1374"));
    assert!(stdout.contains("audited dispositions           : 1374/1374"));
    assert!(stdout.contains("rubric eligible                : false"));

    // Independent EvidenceBundle referencing combined.json + SHA-256 scores 1000/1374 (3.63/5.00).
    let combined_sha = sha256_hex(&combined_bytes);
    let bundle_path = tmp.path().join("bundle.json");
    let bundle = json!({
        "schema": EVIDENCE_BUNDLE_SCHEMA,
        "bundle_id": "row1-combined-b0-b3",
        "git_commit": COMMIT,
        "content_edition": "v1.1.0",
        "edition_digest": edition_digest,
        "corpus_snapshot_digest": null,
        "captured_at": CAPTURED_AT,
        "verifier_id": "gate-verify-g3",
        "verifier_model": "gemini-4-neon-2-high",
        "author_ids": report.author_ids,
        "row1": {
            "denominator": report.denominator,
            "audited_dispositions": report.audited_dispositions,
            "strict_imported_complete": report.strict_imported_complete,
            "required_import_total": report.required_import_total,
            "quarantined": report.quarantined,
            "excluded_approved": report.excluded_approved,
            "split_sources_complete": report.split_sources_complete,
            "split_sources_total": report.split_sources_total,
            "manifest_ref": "reports/combined.json",
            "manifest_sha256": combined_sha,
            "evidence_uri": "reports/combined.json",
            "artifact_sha256": combined_sha,
            "exclusions": report.exclusions,
            "author_ids": report.author_ids,
        },
        "subgates": [],
        "hard_caps": [],
    });
    write_json(&bundle_path, &bundle);

    let scored = run_audit_json(&[
        "--repo-root",
        root.to_str().unwrap(),
        "--content-edition",
        "v1.1.0",
        "--edition-digest",
        &edition_digest,
        "--evidence",
        bundle_path.to_str().unwrap(),
    ]);
    let row1 = &scored.rows[0];
    assert_eq!(row1.id, 1);
    assert_eq!(row1.status, RowStatus::Measured);
    assert!(!row1.stale);
    assert!(row1.failed_checks.is_empty(), "{:?}", row1.failed_checks);
    assert_eq!(row1.numerator, Some(1374));
    assert_eq!(row1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(row1.strict_imported, Some(1373));
    assert_eq!(row1.quarantined, Some(0));
    assert_eq!(row1.excluded_approved, Some(1));
    assert!((row1.earned_points - 5.00).abs() < 1e-12);
    assert!((scored.raw_total - 5.00).abs() < 1e-12);
    assert!((scored.effective_total - 5.00).abs() < 1e-12);

    // Mutating combined.json invalidates its pinned SHA-256 and drops Row 1 to 0.0.
    let mut tampered = combined_bytes;
    tampered.push(b' ');
    fs::write(&combined_path, tampered).unwrap();
    let tampered_snap = run_audit_json(&[
        "--repo-root",
        root.to_str().unwrap(),
        "--content-edition",
        "v1.1.0",
        "--edition-digest",
        &edition_digest,
        "--evidence",
        bundle_path.to_str().unwrap(),
    ]);
    assert_eq!(tampered_snap.rows[0].earned_points, 0.0);
    assert!(tampered_snap.rows[0]
        .failed_checks
        .iter()
        .any(|c| c.contains("sha256_mismatch")));
}

#[test]
fn sorts_batches_numerically_and_ignores_non_batch_files() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("disp");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("README.md"), b"ignored").unwrap();

    for idx in [10_u64, 2, 0, 1] {
        let entry = make_file_entry(
            &format!("item_{idx}.yaml"),
            &sha_of(&format!("seed-{idx}")),
            if idx == 2 {
                "split_imported"
            } else {
                "imported"
            },
            "accepted",
            &format!("author-{idx}"),
            &format!("reviewer-{idx}"),
            Value::Null,
        );
        let mut batch = make_batch(
            idx,
            &format!("author-{idx}"),
            &format!("reviewer-{idx}"),
            vec![entry],
            vec![],
        );
        if idx == 0 {
            // Mirrors batch0.json omitting the top-level `exclusions` array.
            batch.as_object_mut().unwrap().remove("exclusions");
        }
        write_json(&dir.join(format!("batch{idx}.json")), &batch);
    }

    let out_path = tmp.path().join("combined.json");
    let _ = run_audit_json(&[
        "--dispositions-dir",
        dir.to_str().unwrap(),
        "--dispositions-out",
        out_path.to_str().unwrap(),
    ]);
    let report: CombinedDispositionsReport =
        serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
    let names: Vec<&str> = report
        .batches
        .iter()
        .map(|b| b.batch_file.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["batch0.json", "batch1.json", "batch2.json", "batch10.json"]
    );
    assert_eq!(report.batch_count, 4);
    assert_eq!(report.total_files_processed, 4);
    assert_eq!(report.audited_dispositions, 4);
    assert_eq!(report.split_sources_total, 1);

    let mut expected_input = String::new();
    for b in &report.batches {
        expected_input.push_str(&format!("{}:{}\n", b.batch_file, b.batch_sha256));
    }
    assert_eq!(report.combined_batches_sha256, sha_of(&expected_input));
}

#[test]
fn rejects_duplicate_file_rel_path_and_sha256() {
    // Duplicate legacy file across batches (distinct sha256).
    let tmp = TempDir::new().unwrap();
    let b0 = make_batch(
        0,
        "author-a",
        "reviewer-a",
        vec![make_file_entry(
            "dup.yaml",
            &sha_of("one"),
            "imported",
            "accepted",
            "author-a",
            "reviewer-a",
            Value::Null,
        )],
        vec![],
    );
    let b1 = make_batch(
        1,
        "author-b",
        "reviewer-b",
        vec![make_file_entry(
            "dup.yaml",
            &sha_of("two"),
            "imported",
            "accepted",
            "author-b",
            "reviewer-b",
            Value::Null,
        )],
        vec![],
    );
    write_json(&tmp.path().join("batch0.json"), &b0);
    write_json(&tmp.path().join("batch1.json"), &b1);
    assert_fails_with(tmp.path(), &[], "duplicate legacy file");

    // Duplicate legacy file basename with distinct rel_path across batches.
    let tmp_base = TempDir::new().unwrap();
    write_json(&tmp_base.path().join("batch0.json"), &b0);
    let mut b1_diff_dir = b1.clone();
    b1_diff_dir["files"][0]["rel_path"] = json!("prior/data/other/dup.yaml");
    write_json(&tmp_base.path().join("batch1.json"), &b1_diff_dir);
    assert_fails_with(tmp_base.path(), &[], "duplicate legacy file");

    // Duplicate sha256 across batches (distinct filenames).
    let tmp_sha = TempDir::new().unwrap();
    write_json(&tmp_sha.path().join("batch0.json"), &b0);
    let b1_same_sha = make_batch(
        1,
        "author-b",
        "reviewer-b",
        vec![make_file_entry(
            "other.yaml",
            &sha_of("one"),
            "imported",
            "accepted",
            "author-b",
            "reviewer-b",
            Value::Null,
        )],
        vec![],
    );
    write_json(&tmp_sha.path().join("batch1.json"), &b1_same_sha);
    assert_fails_with(tmp_sha.path(), &[], "duplicate legacy sha256");

    // Duplicate file within a single batch.
    let tmp_intra = TempDir::new().unwrap();
    let b_intra = make_batch(
        0,
        "author-a",
        "reviewer-a",
        vec![
            make_file_entry(
                "same.yaml",
                &sha_of("a"),
                "imported",
                "accepted",
                "author-a",
                "reviewer-a",
                Value::Null,
            ),
            make_file_entry(
                "same.yaml",
                &sha_of("b"),
                "imported",
                "accepted",
                "author-a",
                "reviewer-a",
                Value::Null,
            ),
        ],
        vec![],
    );
    write_json(&tmp_intra.path().join("batch0.json"), &b_intra);
    assert_fails_with(tmp_intra.path(), &[], "duplicate legacy file");
}

#[test]
fn rejects_shrunk_denominator_tampered_counts_and_sod_violations() {
    let valid_single = || {
        make_batch(
            0,
            "author-a",
            "reviewer-a",
            vec![
                make_file_entry(
                    "a.yaml",
                    &sha_of("a"),
                    "imported",
                    "accepted",
                    "author-a",
                    "reviewer-a",
                    Value::Null,
                ),
                make_file_entry(
                    "b.yaml",
                    &sha_of("b"),
                    "split_imported",
                    "quarantined",
                    "author-a",
                    "reviewer-a",
                    Value::Null,
                ),
            ],
            vec![],
        )
    };

    let check_case = |mutate: fn(&mut Value), needle: &str| {
        let tmp = TempDir::new().unwrap();
        let mut batch = valid_single();
        mutate(&mut batch);
        write_json(&tmp.path().join("batch0.json"), &batch);
        assert_fails_with(tmp.path(), &[], needle);
    };

    check_case(
        |b| b["summary"]["denominator"] = json!(1373),
        "denominator mismatch",
    );
    check_case(
        |b| b["summary"]["audited_dispositions"] = json!(2),
        "summary.audited_dispositions",
    );
    check_case(
        |b| b["summary"]["quarantined"] = json!(0),
        "summary.quarantined",
    );
    check_case(
        |b| b["summary"]["split_sources_total"] = json!(0),
        "summary.split_sources_total",
    );
    check_case(
        |b| {
            b["summary"]["excluded_approved"] = json!(1);
            b["summary"]["required_import_total"] = json!(1373);
        },
        "exclusions.len()",
    );
    check_case(
        |b| b["summary"]["required_import_total"] = json!(1373),
        "summary.required_import_total",
    );
    check_case(
        |b| b["summary"]["counts_by_disposition"] = json!({"imported": 2, "split_imported": 0}),
        "counts_by_disposition",
    );
    check_case(
        |b| b["provenance"]["reviewer_id"] = json!("AUTHOR-A"),
        "segregation of duties violation",
    );
    check_case(
        |b| b["files"][0]["reviewer_id"] = json!("Author-A"),
        "segregation of duties violation",
    );
    check_case(|b| b["edition"] = json!("v1.0.0"), "edition mismatch");
    check_case(
        |b| b["staged_content_rubric_eligible"] = json!(true),
        "staged_content_rubric_eligible",
    );
    check_case(
        |b| b["summary"]["strict_imported_complete"] = json!(1),
        "strict_imported_complete",
    );
    check_case(
        |b| b["batch"] = json!("batch9"),
        "does not match filename stem",
    );
    check_case(
        |b| b["files"][0]["sha256"] = json!(sha_of("a").to_ascii_uppercase()),
        "bare lowercase 64-hex",
    );
    check_case(
        |b| b["files"][0]["sha256"] = json!(format!("sha256:{}", sha_of("a"))),
        "bare lowercase 64-hex",
    );
    check_case(
        |b| b["files"][0]["rel_path"] = json!("/abs/a.yaml"),
        "invalid rel_path",
    );
    check_case(
        |b| b["files"][0]["rel_path"] = json!("prior/../a.yaml"),
        "invalid rel_path",
    );
}

#[test]
fn validates_exclusions_and_rejects_empty_or_malformed_inputs() {
    // Valid excluded_invalid disposition succeeds.
    let tmp_ok = TempDir::new().unwrap();
    let ex = json!({
        "file": "prior/data/grammar/bad.yaml",
        "classification": "invalid",
        "reason": "Corrupt stub with no grammar point.",
        "approved_by": "reviewer-a",
    });
    let batch_ok = make_batch(
        0,
        "author-a",
        "reviewer-a",
        vec![make_file_entry(
            "bad.yaml",
            &sha_of("bad"),
            "excluded_invalid",
            "accepted",
            "author-a",
            "reviewer-a",
            ex.clone(),
        )],
        vec![ex.clone()],
    );
    write_json(&tmp_ok.path().join("batch0.json"), &batch_ok);
    let out_ok = tmp_ok.path().join("out.json");
    let _ = run_audit_json(&[
        "--dispositions-dir",
        tmp_ok.path().to_str().unwrap(),
        "--dispositions-out",
        out_ok.to_str().unwrap(),
    ]);
    let report: CombinedDispositionsReport =
        serde_json::from_slice(&fs::read(&out_ok).unwrap()).unwrap();
    assert_eq!(report.excluded_approved, 1);
    assert_eq!(report.required_import_total, 1373);
    assert_eq!(report.exclusions[0].classification, ExclusionKind::Invalid);

    // Exclusion self-approval fails closed.
    let tmp_self = TempDir::new().unwrap();
    let mut batch_self = batch_ok.clone();
    batch_self["exclusions"][0]["approved_by"] = json!("AUTHOR-A");
    batch_self["files"][0]["exclusion_approval"]["approved_by"] = json!("AUTHOR-A");
    write_json(&tmp_self.path().join("batch0.json"), &batch_self);
    assert_fails_with(tmp_self.path(), &[], "segregation of duties violation");

    // Cross-batch exclusion approver overlapping another batch's author fails closed.
    let tmp_xbatch = TempDir::new().unwrap();
    write_json(&tmp_xbatch.path().join("batch0.json"), &batch_ok);
    let batch1_conflict = make_batch(
        1,
        "reviewer-a",
        "reviewer-b",
        vec![make_file_entry(
            "ok.yaml",
            &sha_of("ok"),
            "imported",
            "accepted",
            "reviewer-a",
            "reviewer-b",
            Value::Null,
        )],
        vec![],
    );
    write_json(&tmp_xbatch.path().join("batch1.json"), &batch1_conflict);
    assert_fails_with(tmp_xbatch.path(), &[], "segregation of duties violation");

    // Cross-entry SoD is order-independent within a batch.
    let tmp_order = TempDir::new().unwrap();
    let mut batch_order = make_batch(
        0,
        "author-a",
        "reviewer-a",
        vec![
            make_file_entry(
                "first.yaml",
                &sha_of("first"),
                "imported",
                "accepted",
                "author-a",
                "author-b",
                Value::Null,
            ),
            make_file_entry(
                "second.yaml",
                &sha_of("second"),
                "imported",
                "accepted",
                "author-b",
                "reviewer-a",
                Value::Null,
            ),
        ],
        vec![],
    );
    batch_order["provenance"]["author_ids"] = json!(["author-a"]);
    write_json(&tmp_order.path().join("batch0.json"), &batch_order);
    assert_fails_with(tmp_order.path(), &[], "segregation of duties violation");

    // Empty directory and README-only directory fail closed.
    let tmp_empty = TempDir::new().unwrap();
    assert_fails_with(tmp_empty.path(), &[], "no batch*.json");
    fs::write(tmp_empty.path().join("README.md"), b"docs only").unwrap();
    assert_fails_with(tmp_empty.path(), &[], "no batch*.json");

    // Missing directory fails closed.
    let missing = tmp_empty.path().join("does-not-exist");
    assert_fails_with(&missing, &[], "failed to read dispositions directory");

    // Malformed JSON fails closed.
    let tmp_bad_json = TempDir::new().unwrap();
    fs::write(tmp_bad_json.path().join("batch0.json"), b"{bad json").unwrap();
    assert_fails_with(
        tmp_bad_json.path(),
        &[],
        "failed to parse disposition manifest",
    );

    // Non-canonical batch filenames fail closed.
    let tmp_leading = TempDir::new().unwrap();
    write_json(&tmp_leading.path().join("batch01.json"), &batch_ok);
    assert_fails_with(tmp_leading.path(), &[], "canonical non-negative integer");

    let tmp_alpha = TempDir::new().unwrap();
    write_json(&tmp_alpha.path().join("batchfoo.json"), &batch_ok);
    assert_fails_with(tmp_alpha.path(), &[], "canonical non-negative integer");

    // --dispositions-out without --dispositions-dir is rejected by clap.
    let out = run_audit_raw(&[
        "--dispositions-out",
        tmp_ok.path().join("orphan.json").to_str().unwrap(),
    ]);
    assert!(!out.status.success());
}
