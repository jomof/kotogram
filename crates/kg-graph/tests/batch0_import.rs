//! Integration tests verifying the Batch 0 disposition manifest and staged
//! `kotogram-lp/v1` + verbatim companion content import.
//!
//! Kept in `kg-graph` (which already depends on `kg-contracts`, `serde`, and
//! `serde_json`, including `kg_contracts::sha256_hex`) so zero `Cargo.toml` or
//! `Cargo.lock` edits are required and the test runs cleanly on any offline
//! clone without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{
    AuditTarget, EVIDENCE_BUNDLE_SCHEMA, EditionId as ContractEditionId, EvidenceBundle,
    LEGACY_YAML_DENOMINATOR, LetterGrade, LoadedBundle, Row1DispositionEvidence, RowStatus,
    evaluate_evidence_bundles, normalize_sha256, sha256_hex,
};
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, IntroStatus,
    LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, SCHEMA_VERSION, audit_graph_file,
};
use serde::Deserialize;
use serde_json::Value;

const SOURCE_DISPOSITIONS_SHA256: &str =
    "0a32912a1a8d48a94782a9942fa8f74da7a058c2914c4aaf10c6e0a4d7042ca1";
const SOURCE_CONTENT_SHA256: &str =
    "ffb2d985db86132789cd51c39393ed0d685d1866e657beb13a7a00216db8958d";
const REVIEW_VERDICTS_SHA256: &str =
    "b50c5eca92822f43ec4cb56105af1fb795740b50542291789bbbde00d3977c7d";

const HELD_FILE: &str = "のは〜のことだ (emphasizing time or circumstance).yaml";
const HELD_LP_ID: &str = "lp:gram.no-wa-no-koto-da.time-cleft";
const HELD_ALT_TEXT: &str = "六十歳のことだ";

/// Canonical compact sorted-key UTF-8 JSON SHA-256 of the 34 accepted
/// `learning_points` entries after the mechanical `renyou` stem-tag migration
/// and 1-to-1 canonical LP ID drift reconciliation (0 prose edits).
const EXPECTED_LEARNING_POINTS_CANONICAL_SHA256: &str =
    "b2a7c5028455d1342888b8cc2db9f826c58ec1a9a68d2c027cd1930fa0bc1056";

const PRE_MIGRATION_LEARNING_POINTS_CANONICAL_SHA256: &str =
    "46f280e008ae80d6159c9e0cf341960a85382a7844d78581d55d15ff09755b3d";

const PRE_ID_DRIFT_LEARNING_POINTS_CANONICAL_SHA256: &str =
    "0f1912efef424208970661f5359fc1ec263503c202fed7741844069dad6457b6";

/// Canonical compact sorted-key UTF-8 JSON SHA-256 of `rules` copied verbatim
/// from `batch0-content-v2.json` (`ffb2d985...`).
const EXPECTED_RULES_CANONICAL_SHA256: &str =
    "a134d5e3ec3e9937bc50d6c72ed2ccf7cc5249375c6771c798aa0db4d2523f54";

/// Per-LP canonical sorted-key UTF-8 JSON SHA-256 digests after the mechanical
/// `renyou` stem-tag migration and 1-to-1 canonical LP ID drift reconciliation
/// (0 prose bytes edited).
const EXPECTED_PER_LP_CANONICAL_SHA256: [(&str, &str); 34] = [
    (
        "lp:lex.doko.where",
        "afdf387b62be4a78117b732051ef44b50d63648b0420b505de426b2b2ad96747",
    ),
    (
        "lp:morph.i-adj.kunai-negative",
        "909a2e6cf38e931f21c2ffa7fc081d4b2f1cfcd2a46764205ee42f9e7e016bc8",
    ),
    (
        "lp:gram.ga-jouzu.good-at",
        "37528d42741e014e077d95922bc9d5e87c5b934fa718266aa958212b63fe61d2",
    ),
    (
        "lp:gram.te.sequence",
        "292a0768ec5d80b4c1c6d7a428250a58ee96d12606e3ffb7c47f204daec31ca5",
    ),
    (
        "lp:gram.no.noun-link",
        "faf6c6c87877da34a2c999474d591c4d2a95a738fac981febc3212887673d2c5",
    ),
    (
        "lp:gram.ni.passive-agent",
        "98d01da8f3e93e8debd350368b89da4f74cd7b40a419b3d891ea0d633923f948",
    ),
    (
        "lp:gram.ni.source-giver",
        "573a2d4cf2158e2fc03b77b6b97abff5c8060a9fcdc06d23750440fb84dd711c",
    ),
    (
        "lp:gram.te.casual-request",
        "9436dd284c65028bd082d42292d955e6cae7d5fa2b6f5a56b6f67b6bd875b640",
    ),
    (
        "lp:gram.te-kure.blunt-request",
        "30c7f6427467cacfeab3e5ef97678eefca3a4a2ab5edc800b617d2b95551b8bd",
    ),
    (
        "lp:gram.te-yo.pressing-request",
        "a34a4362b70948ead15d0e8db6f335ae3911cf254352a7b1fd94155bc4be4dae",
    ),
    (
        "lp:gram.te-ne.gentle-reminder",
        "ea890a619414a07b7060aa9858f45bb9aedfd77ed0cb86e356d174390c497441",
    ),
    (
        "lp:morph.imperative.godan",
        "3682bed0dc8d765a9379eeb1764524b320bde43c8be08082e2925f07cb3d4a91",
    ),
    (
        "lp:morph.imperative.ichidan",
        "f7794f99b877f4b37d37675f706c5d51db9d6049114fe2e57a038cc5ee306736",
    ),
    (
        "lp:gram.te-shimau.completion-regret",
        "98a44e55eb8f617c146fe6857422e027c4a6ba94c49e6d6fabaaca3e0069042a",
    ),
    (
        "lp:morph.te-shimau.chau-jau",
        "c046686e3a632ce9312269a07bcf8b90fd715b6ac868a860ed3d24e4cf9f154c",
    ),
    (
        "lp:gram.no.nominalizer",
        "7164a163d4fc6b83342e6cbe55fba7d1b593a278d82482c73470c6f80c6177ac",
    ),
    (
        "lp:gram.passive.adversative-indirect",
        "ba75ad06ee3d0a1d61e0631a726a64b31606b7c0353120412effad20c4642d43",
    ),
    (
        "lp:gram.passive.possessor",
        "b98ba59ddd0b94fdc2a07768461d9d54adc7b486360228759e902a25dc438b1c",
    ),
    (
        "lp:disc.wa.sentence-final",
        "9260a962e63df80f3c897140aa3f88d3911b89e2b9a6035e2994d112fd207cd6",
    ),
    (
        "lp:gram.komi.included",
        "32ad7ed625ac1ca410a88fc7385e681006cc511c9836a1bc27cb226488736ac4",
    ),
    (
        "lp:gram.te-mo-nakute-mo.whether-or-not",
        "080ceae0ede7a177fb1fb939424fb2793534f2c2450bc998d1035f27740d7ef2",
    ),
    (
        "lp:gram.tokoro-wo.caught-mid-scene",
        "9dc69dbc0e928c011766dc352ca59070c2707812d8e90adae02eb20624e616d9",
    ),
    (
        "lp:disc.tokoro-wo.apologetic-preface",
        "2dcaffb85b48b45e093acba36134db0c881f63f4fff8790a6291e000b29f75c6",
    ),
    (
        "lp:gram.tokoro-wo.contrary-to-norm",
        "695c8ee8f0457727049ed3a41b7e5f036df107777c083c72eb0396b037e5152a",
    ),
    (
        "lp:gram.ka-to-iu-to.not-necessarily",
        "e9b1daeea86eacd2b0a7ffdc5e91b112a4b852cad695dd539761b6a11cbd3a11",
    ),
    (
        "lp:exc.na-adj-mi.felt-quality",
        "aaf4da90421c7cdf916104ee10592decda71576ca0628f18730cda6f2a1f6851",
    ),
    (
        "lp:gram.ni-wa-oyobanai.no-match",
        "6e5a5db6862a78551ccf1f0759e6a2c0e360be34067782c73ea99b4dbe16a7e8",
    ),
    (
        "lp:gram.ni-wa-oyobanai.no-need",
        "4b4a43a4e76534a17c752ae384b68ca066914f39e93faf3ee4df5657b700f036",
    ),
    (
        "lp:gram.ni-saishite.on-occasion",
        "70cd25ca0ae5d03e96d06d80676ccf200d0b634ff855008285288933a8d59702",
    ),
    (
        "lp:gram.to-ittemo-kagon-de-wa-nai.not-exaggeration",
        "6567429d9b35ba7598d516917808d6e5fd2ae4c25a1261257fd3560ab047be7b",
    ),
    (
        "lp:gram.taru-ya.when-it-comes-to",
        "d831a71ec615ca74b76bac438d9f52b6b5ffd3aada0c1cfa6935062bc9fd0bd3",
    ),
    (
        "lp:gram.nanra-nai.not-at-all",
        "7c90ab45b884f7fbbe5e4718a72366f5fd2a8348f15f8d30f4337816eea3e0f4",
    ),
    (
        "lp:gram.to-omoikiya.contrary-outcome",
        "1aa0c1cbe0f41a5b2148fb7b982e0ed74e89915c7c6ce1fc1bd755c3afcf198b",
    ),
    (
        "lp:disc.hiite-wa.and-by-extension",
        "8e6086af4e5dc9e7a854f69f125c2cf8f779a51e1edd47d9746a1d739f50ace6",
    ),
];

#[derive(Debug, Deserialize)]
struct DispositionManifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: DispositionProvenance,
    summary: DispositionSummary,
    files: Vec<DispositionEntry>,
}

#[derive(Debug, Deserialize)]
struct DispositionProvenance {
    author_ids: Vec<String>,
    reviewer_id: String,
    reviewer_is_human_native_jp: bool,
    reviewer_is_blind_to_keys: bool,
    review_verdicts_sha256: String,
    source_dispositions_sha256: String,
    source_content_sha256: String,
    source_manifest_sha256: String,
    legacy_prose_copied: bool,
}

#[derive(Debug, Deserialize)]
struct DispositionSummary {
    denominator: u64,
    batch_files_total: u64,
    audited_dispositions: u64,
    quarantined: u64,
    excluded_approved: u64,
    required_import_total: u64,
    strict_imported_complete: u64,
    split_sources_total: u64,
    split_sources_complete: u64,
    accepted_lp_count: u64,
    held_lp_count: u64,
    accepted_sentence_count: u64,
}

#[derive(Debug, Deserialize)]
struct DispositionEntry {
    file: String,
    rel_path: String,
    sha256: String,
    jlpt: String,
    disposition: String,
    status: String,
    disposition_verdict: String,
    ready_for_publish_batch_strict: bool,
    quarantine_reason: Option<String>,
    descendant_lp_ids: Vec<String>,
    descendant_lp_verdicts: BTreeMap<String, String>,
    author_ids: Vec<String>,
    reviewer_id: String,
    review_verdicts_sha256: String,
    source_rights_notes: SourceRightsNotes,
    merge_locks: Vec<MergeLock>,
}

#[derive(Debug, Deserialize)]
struct SourceRightsNotes {
    text_copied: String,
}

#[derive(Debug, Deserialize)]
struct MergeLock {
    file: String,
    batch: u64,
    sha256: String,
    verified_on_disk_and_plan: bool,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn assert_lower_sha256(digest: &str, label: &str) {
    let normalized =
        normalize_sha256(digest).unwrap_or_else(|e| panic!("{label}: invalid sha256: {e}"));
    assert_eq!(digest, normalized, "{label}: sha256 must be bare lowercase");
}

fn load_dispositions(root: &Path) -> (String, DispositionManifest) {
    let path = root.join("data/dispositions/batch0.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: DispositionManifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

#[test]
fn batch0_dispositions_manifest_invariants() {
    let root = repo_root();
    let (raw, manifest) = load_dispositions(&root);

    assert!(!raw.contains("/usr/local"), "no local absolute paths");
    assert!(!raw.contains("kotogram.hold"), "no kotogram.hold path");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch0");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b1", "curator-b0-fix"]);
    assert_eq!(prov.reviewer_id, "review-b0-fixes");
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.source_dispositions_sha256, SOURCE_DISPOSITIONS_SHA256);
    assert_eq!(prov.source_content_sha256, SOURCE_CONTENT_SHA256);
    assert_lower_sha256(&prov.source_manifest_sha256, "source_manifest_sha256");

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 25);
    assert_eq!(sum.split_sources_total, 7);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 35);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 140);

    assert_eq!(manifest.files.len(), 25);

    let mut seen_files = BTreeSet::new();
    let mut seen_rel_paths = BTreeSet::new();
    let mut seen_shas = BTreeSet::new();
    let mut accepted = 0_u64;
    let mut quarantined = 0_u64;
    let mut splits = 0_u64;
    let mut imported = 0_u64;
    let mut total_locks = 0_usize;

    let valid_bands = BTreeSet::from(["N5", "N4", "N3", "N2", "N1"]);

    for entry in &manifest.files {
        assert!(
            seen_files.insert(entry.file.as_str()),
            "duplicate file {}",
            entry.file
        );
        assert!(
            seen_rel_paths.insert(entry.rel_path.as_str()),
            "duplicate rel_path {}",
            entry.rel_path
        );
        assert_eq!(entry.rel_path, format!("prior/data/grammar/{}", entry.file));
        assert_lower_sha256(&entry.sha256, &entry.file);
        assert!(
            seen_shas.insert(entry.sha256.as_str()),
            "duplicate sha256 {}",
            entry.sha256
        );
        assert!(
            valid_bands.contains(entry.jlpt.as_str()),
            "unexpected jlpt {} on {}",
            entry.jlpt,
            entry.file
        );
        if entry.file == HELD_FILE {
            assert_eq!(
                entry.author_ids,
                vec!["curator-b1", "curator-b0-fix", "curator-d22-orphans"]
            );
            assert_eq!(entry.reviewer_id, "review-d22-orphans");
            assert_eq!(
                entry.review_verdicts_sha256,
                "1365e495a47ea2d181c9863ffc2904da4da43128015023c80875dc00cb0a552e"
            );
        } else {
            assert_eq!(entry.author_ids, vec!["curator-b1", "curator-b0-fix"]);
            assert_eq!(entry.reviewer_id, "review-b0-fixes");
            assert_eq!(entry.review_verdicts_sha256, REVIEW_VERDICTS_SHA256);
        }
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id)),
            "reviewer must be disjoint from authors on {}",
            entry.file
        );
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert_eq!(entry.disposition_verdict, "accept");

        match entry.disposition.as_str() {
            "imported" => {
                imported += 1;
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
            }
            "split_imported" => {
                splits += 1;
                assert!(entry.descendant_lp_ids.len() >= 2, "{}", entry.file);
            }
            other => panic!("unexpected disposition {other:?} on {}", entry.file),
        }

        match entry.status.as_str() {
            "accepted" => {
                accepted += 1;
                assert!(entry.ready_for_publish_batch_strict);
                assert!(entry.quarantine_reason.is_none());
                assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));
            }
            "quarantined" => {
                quarantined += 1;
                assert!(!entry.ready_for_publish_batch_strict);
                assert_eq!(entry.file, HELD_FILE);
                let reason = entry
                    .quarantine_reason
                    .as_deref()
                    .expect("quarantined entry needs reason");
                assert!(reason.contains("human_native_check"));
                assert_eq!(entry.descendant_lp_ids, vec![HELD_LP_ID]);
                assert_eq!(
                    entry
                        .descendant_lp_verdicts
                        .get(HELD_LP_ID)
                        .map(String::as_str),
                    Some("hold")
                );
            }
            other => panic!("unexpected status {other:?} on {}", entry.file),
        }

        for lock in &entry.merge_locks {
            total_locks += 1;
            assert!(!lock.file.is_empty());
            assert!(lock.batch > 0);
            assert!(lock.verified_on_disk_and_plan);
            assert_lower_sha256(&lock.sha256, &lock.file);
        }
    }

    assert_eq!(accepted, 25);
    assert_eq!(quarantined, 0);
    assert_eq!(imported, 18);
    assert_eq!(splits, 7);
    assert_eq!(total_locks, 4);
}

#[test]
fn batch0_row1_evidence_evaluates_honestly() {
    let root = repo_root();
    let (raw, manifest) = load_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let row1 = Row1DispositionEvidence {
        denominator: Some(sum.denominator),
        audited_dispositions: sum.audited_dispositions,
        strict_imported_complete: sum.strict_imported_complete,
        required_import_total: sum.required_import_total,
        quarantined: sum.quarantined,
        excluded_approved: sum.excluded_approved,
        split_sources_complete: sum.split_sources_complete,
        split_sources_total: sum.split_sources_total,
        manifest_ref: "data/dispositions/batch0.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch0.json".to_owned()),
        artifact_sha256: Some(manifest_sha),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };

    let target = AuditTarget {
        captured_at: "2026-12-27T07:20:00Z".to_owned(),
        git_commit: "test-head".to_owned(),
        content_edition: ContractEditionId::unratified(),
        edition_digest: None,
        corpus_snapshot_digest: None,
    };

    let bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch0-row1-test".to_owned()),
        git_commit: target.git_commit.clone(),
        content_edition: target.content_edition.clone(),
        edition_digest: None,
        corpus_snapshot_digest: None,
        captured_at: target.captured_at.clone(),
        verifier_id: manifest.provenance.reviewer_id.clone(),
        verifier_model: "gemini-4-neon-2-high".to_owned(),
        author_ids: manifest.provenance.author_ids.clone(),
        seeds: Vec::new(),
        row1: Some(row1),
        subgates: Vec::new(),
        hard_caps: Vec::new(),
    };
    let bundle_bytes = serde_json::to_vec(&bundle).expect("serialize bundle");
    let loaded = LoadedBundle {
        source: "memory://batch0-row1-test.json".to_owned(),
        raw_sha256: sha256_hex(&bundle_bytes),
        bundle,
    };

    let snapshot = evaluate_evidence_bundles(&target, &[loaded], &[], |_source, uri| {
        let bytes = fs::read(root.join(uri)).map_err(|e| e.to_string())?;
        Ok(sha256_hex(&bytes))
    })
    .expect("evaluate_evidence_bundles should succeed");

    let r1 = &snapshot.rows[0];
    assert_eq!(r1.id, 1);
    assert_eq!(r1.status, RowStatus::Measured);
    assert!(!r1.stale);
    assert!(r1.failed_checks.is_empty(), "{:?}", r1.failed_checks);
    assert_eq!(r1.numerator, Some(25));
    assert_eq!(r1.denominator, Some(1374));
    assert_eq!(r1.strict_imported, Some(25));
    assert_eq!(r1.quarantined, Some(0));
    assert_eq!(r1.excluded_approved, Some(0));

    // floor(350 * 24 / 1374) = floor(8400 / 1374) = 6 centipoints = 0.06 pts.
    assert!(
        (r1.earned_points - 0.08).abs() < 1e-12,
        "{}",
        r1.earned_points
    );
    assert!((snapshot.raw_total - 0.08).abs() < 1e-12);
    assert!((snapshot.effective_total - 0.08).abs() < 1e-12);
    assert_eq!(snapshot.letter_grade, LetterGrade::F);
    assert!(snapshot.lowest_active_cap().is_some_and(|c| c.cap <= 89));
    assert!(
        snapshot
            .active_caps
            .iter()
            .any(|c| c.cap == 89 && c.reason == "content_edition_unratified")
    );
}

#[test]
fn batch0_lp_graph_deserializes_and_audits_cleanly() {
    let root = repo_root();
    let (_, manifest) = load_dispositions(&root);

    let mut expected_lp_origin: BTreeMap<String, (String, String)> = BTreeMap::new();
    for entry in &manifest.files {
        if entry.status == "accepted" {
            for lid in &entry.descendant_lp_ids {
                let prev = expected_lp_origin.insert(
                    lid.clone(),
                    (entry.sha256.clone(), entry.disposition.clone()),
                );
                assert!(prev.is_none(), "duplicate descendant LP {lid}");
            }
        }
    }
    assert_eq!(expected_lp_origin.len(), 35);

    let graph_path = root.join("data/staged/batch0/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read lp-graph.json");
    assert!(!raw.contains("/usr/local"), "no local absolute paths");
    assert!(!raw.contains("kotogram.hold"), "no kotogram.hold path");
    assert!(!raw.contains(HELD_LP_ID), "held LP must be excluded");

    let graph: LpGraph = serde_json::from_str(&raw).expect("parse LpGraph");

    // Verify zero unknown fields anywhere in lp-graph.json, while keeping
    // explicit top-level `edition_digest: null`.
    let mut raw_val: Value = serde_json::from_str(&raw).expect("parse raw JSON");
    let top = raw_val.as_object_mut().expect("top-level object");
    assert_eq!(
        top.get("edition_digest"),
        Some(&Value::String(
            "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned()
        )),
        "edition_digest must be pinned on ratified v1.0.0"
    );
    let roundtrip_val = serde_json::to_value(&graph).expect("serialize LpGraph");
    assert_eq!(
        raw_val, roundtrip_val,
        "lp-graph.json must strictly match canonical LpGraph fields"
    );

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert!(!graph.edition_id.is_unratified());
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 34);
    assert_eq!(graph.prompts.len(), 136);
    assert!(!graph.nodes.contains_key(&LpId::from(HELD_LP_ID)));

    for (lid, node) in &graph.nodes {
        let (expected_sha, expected_disp) = expected_lp_origin
            .get(lid.as_str())
            .unwrap_or_else(|| panic!("unexpected node {lid}"));
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert_eq!(node.fixture_origin, FixtureOrigin::EditionContent);
        assert!(node.utility.is_valid(), "invalid utility on {lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-b0-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch0/content.json#{lid}#intro").as_str()),
            "{lid}"
        );
        let intro_pid = node
            .intro_spec
            .distinct_intro_prompt_id
            .as_ref()
            .expect("distinct_intro_prompt_id");
        assert!(graph.prompts.contains_key(intro_pid), "{intro_pid}");

        assert_eq!(node.lineage.origin, LineageOrigin::DerivedLegacy, "{lid}");
        assert!(node.lineage.parents.is_empty(), "{lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{lid}");
        assert!(node.lineage.superseded_by.is_empty(), "{lid}");

        let sp = node
            .source_provenance
            .as_ref()
            .expect("source_provenance present");
        assert_eq!(&sp.legacy_sha256, expected_sha, "{lid}");
        assert_eq!(&sp.disposition, expected_disp, "{lid}");
        assert_eq!(sp.data_card_ref, "data/dispositions/batch0.json", "{lid}");

        let contract_ref = node
            .to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
            .expect("valid contract ref");
        assert!(contract_ref.rubric_points_eligible, "{lid}");
    }

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    assert_eq!(graph.external_scaffolds.len(), 434);
    assert!(
        graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou-stem.godan")
    );
    assert!(
        graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou-stem.ichidan")
    );
    let conj_prompts: Vec<&str> = graph
        .prompts
        .iter()
        .filter(|(_, p)| {
            p.external_scaffolds
                .iter()
                .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive")
        })
        .map(|(pid, _)| pid.as_str())
        .collect();
    assert_eq!(
        conj_prompts,
        vec!["st:b0.disc.tokoro-wo.apologetic-preface/intro"]
    );

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file should succeed");
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.edition.as_str(), "v1.1.0");
    assert_eq!(
        report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(report.report.summary.total_lps, 34);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);

    for blocker in &report.report.blockers {
        match blocker {
            Blocker::UnsatisfiableAndOrCycle { .. }
            | Blocker::LineageCycle { .. }
            | Blocker::InvalidLineage { .. }
            | Blocker::InvalidSchemaVersion { .. }
            | Blocker::EmptyGraph
            | Blocker::KeyMismatch { .. }
            | Blocker::EditionMismatch { .. }
            | Blocker::DuplicateSlug { .. }
            | Blocker::InvalidIdentifier { .. }
            | Blocker::SelfReferenceLink { .. }
            | Blocker::InvalidLinkWeight { .. }
            | Blocker::InvalidConfusable { .. }
            | Blocker::AsymmetricConfusable { .. }
            | Blocker::EmptyPrereqBundle { .. }
            | Blocker::InvalidRootHasPrereqs { .. }
            | Blocker::InvalidUtilityInterval { .. }
            | Blocker::TargetInRequiredSupport { .. }
            | Blocker::ScaffoldNotInRequiredSupport { .. }
            | Blocker::DisallowedScaffold { .. } => {
                panic!("unexpected structural/cycle blocker: {blocker:?}");
            }
            Blocker::MissingRoot { .. }
            | Blocker::MissingReference { .. }
            | Blocker::InvalidIntro { .. }
            | Blocker::MissingSupportPrompt { .. }
            | Blocker::UndeclaredRoot { .. }
            | Blocker::InvalidAtomicRootNeedsSupport { .. }
            | Blocker::ProvidedScaffoldNeverProduced { .. }
            | Blocker::ScaffoldOnlyTrap { .. }
            | Blocker::BlockedByUpstream { .. } => {}
        }
    }
}

#[test]
fn batch0_staged_content_matches_pinned_verbatim_opus_digests() {
    let root = repo_root();
    let content_path = root.join("data/staged/batch0/content.json");
    let raw = fs::read_to_string(&content_path).expect("read content.json");
    assert!(!raw.contains("/usr/local"), "no local absolute paths");
    assert!(!raw.contains("kotogram.hold"), "no kotogram.hold path");
    assert!(!raw.contains(HELD_ALT_TEXT), "held alt must be excluded");

    let doc: Value = serde_json::from_str(&raw).expect("parse content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch0-content/v2");
    assert_eq!(doc["batch"], "batch0");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(doc["excluded_held_lp_ids"], serde_json::json!([]));

    let prov = &doc["provenance"];
    assert_eq!(prov["source_content_sha256"], SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    let mig = &prov["renyou_stem_migration"];
    assert_eq!(mig["mechanical_lp_id_only"], true);
    assert_eq!(mig["prose_characters_edited"], 0);
    assert_eq!(mig["rules_preserved_verbatim"], true);
    assert_eq!(mig["id_crosswalk_preserved_verbatim"], true);
    assert_eq!(
        mig["pre_migration_learning_points_canonical_sha256"],
        PRE_MIGRATION_LEARNING_POINTS_CANONICAL_SHA256
    );
    assert_eq!(mig["counts"]["migrated_slots"], 69);
    assert_eq!(mig["counts"]["retag_godan"], 32);
    assert_eq!(mig["counts"]["retag_ichidan"], 33);
    assert_eq!(mig["counts"]["drop_irregular"], 4);
    assert_eq!(mig["counts"]["kept_renyou_conjunctive"], 3);
    let rec = &prov["id_drift_reconciliation"];
    assert_eq!(rec["mechanical_lp_id_only"], true);
    assert_eq!(rec["prose_characters_edited"], 0);
    assert_eq!(rec["rules_preserved_verbatim"], true);
    assert_eq!(rec["id_crosswalk_preserved_verbatim"], true);
    assert_eq!(
        rec["pre_reconciliation_learning_points_canonical_sha256"],
        PRE_ID_DRIFT_LEARNING_POINTS_CANONICAL_SHA256
    );
    assert_eq!(rec["counts"]["content_alias_refs_migrated"], 105);
    assert_eq!(rec["counts"]["graph_alias_refs_migrated"], 39);
    let hyg = &prov["hygiene_sweep_b0_b9"];
    assert_eq!(hyg["mechanical_non_prose_only"], true);
    assert_eq!(hyg["prose_characters_edited"], 0);
    assert_eq!(hyg["rules_preserved_verbatim"], true);
    assert_eq!(hyg["id_crosswalk_preserved_verbatim"], true);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 34);
    assert_eq!(prov["sentences_count"], 136);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "c28a3e1e78c7ed94124b9072147d999b63b8d1fcca8cae629511ac424bc6abbf"
    );

    // `serde_json::Value` uses BTreeMap by default (sorted keys, compact UTF-8),
    // matching Python's `json.dumps(..., ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
    let rules_bytes = serde_json::to_vec(&doc["rules"]).expect("serialize rules");
    assert_eq!(sha256_hex(&rules_bytes), EXPECTED_RULES_CANONICAL_SHA256);

    let canonical_lps_vec: Vec<Value> = doc["learning_points"]
        .as_array()
        .expect("learning_points array")
        .iter()
        .map(|lp| {
            assert_eq!(lp["status"], "approved");
            let mut c = lp.clone();
            c["status"] = serde_json::json!("staged_pending_independent_review");
            c
        })
        .collect();
    let canonical_lps_val = Value::Array(canonical_lps_vec);
    let lps_val = &canonical_lps_val;
    let lps_bytes = serde_json::to_vec(lps_val).expect("serialize learning_points");
    assert_eq!(
        sha256_hex(&lps_bytes),
        EXPECTED_LEARNING_POINTS_CANONICAL_SHA256
    );

    let lps = lps_val.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_PER_LP_CANONICAL_SHA256.len());

    let graph_raw =
        fs::read_to_string(root.join("data/staged/batch0/lp-graph.json")).expect("read graph");
    let graph: LpGraph = serde_json::from_str(&graph_raw).expect("parse graph");

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (lp, (expected_id, expected_sha)) in lps.iter().zip(EXPECTED_PER_LP_CANONICAL_SHA256) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, expected_id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_ne!(lid, HELD_LP_ID);

        let lp_bytes = serde_json::to_vec(lp).expect("serialize lp");
        assert_eq!(sha256_hex(&lp_bytes), expected_sha, "drift on {lid}");

        assert_eq!(lp["intro_spec"]["status"], "draft");
        assert!(
            !lp["intro_spec"]["text"]
                .as_str()
                .expect("intro text")
                .is_empty()
        );

        let sents = lp["sentences"].as_array().expect("sentences array");
        assert_eq!(sents.len(), 4, "{lid}");
        for sent in sents {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
            if let Some(h) = sent["register"]["honorific"].as_str()
                && h != "none"
            {
                *honorific_counts.entry(h.to_owned()).or_insert(0) += 1;
            }
            for alt in sent["valid_alternatives"].as_array().expect("alts array") {
                if let Some(h) = alt["register"]["honorific"].as_str()
                    && h != "none"
                {
                    *honorific_counts.entry(h.to_owned()).or_insert(0) += 1;
                }
            }
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
    assert_eq!(content_sent_ids.len(), 136);

    assert_eq!(honorific_counts.get("kenjougo_i").copied(), Some(9));
    assert_eq!(honorific_counts.get("kenjougo_ii").copied(), Some(5));
    assert_eq!(honorific_counts.get("sonkeigo").copied(), Some(4));

    let godan = lps
        .iter()
        .find(|lp| lp["id"] == "lp:morph.imperative.godan")
        .expect("imperative.godan present");
    assert_eq!(
        godan["ending_coverage"]["refined_by"]
            .as_array()
            .expect("refined_by")
            .len(),
        9
    );
}
