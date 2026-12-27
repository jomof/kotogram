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
/// `learning_points` entries after the mechanical `renyou.conjunctive` ->
/// `renyou.stem.{godan,ichidan}` / irregular-drop tag migration (0 prose edits).
const EXPECTED_LEARNING_POINTS_CANONICAL_SHA256: &str =
    "0f1912efef424208970661f5359fc1ec263503c202fed7741844069dad6457b6";

const PRE_MIGRATION_LEARNING_POINTS_CANONICAL_SHA256: &str =
    "46f280e008ae80d6159c9e0cf341960a85382a7844d78581d55d15ff09755b3d";

/// Canonical compact sorted-key UTF-8 JSON SHA-256 of `rules` copied verbatim
/// from `batch0-content-v2.json` (`ffb2d985...`).
const EXPECTED_RULES_CANONICAL_SHA256: &str =
    "a134d5e3ec3e9937bc50d6c72ed2ccf7cc5249375c6771c798aa0db4d2523f54";

/// Per-LP canonical sorted-key UTF-8 JSON SHA-256 digests after the mechanical
/// `renyou` stem-tag migration (16 LPs updated, 18 unchanged, 0 prose bytes edited).
const EXPECTED_PER_LP_CANONICAL_SHA256: [(&str, &str); 34] = [
    (
        "lp:lex.doko.where",
        "df2aae0c5a9da3683e4f0922fe4f476d211f71d03d9bc4caf7ea9571fe8fca35",
    ),
    (
        "lp:morph.i-adj.kunai-negative",
        "de7c22a5b07f11a2cddc4a285bb8d980e76e8a9857a00ceccd7e823bd1572253",
    ),
    (
        "lp:gram.ga-jouzu.good-at",
        "caf92a0dc9a876c5b6512702fed97169f10208b829ce687187d54f2d26a6f398",
    ),
    (
        "lp:gram.te.sequence",
        "8e1a39e2f910a0c8c91682cb952d0b21cacaf243fd4a925987257928d8e101f8",
    ),
    (
        "lp:gram.no.noun-link",
        "8941fd42161bbfebfd5335dc98bc240882135e16d3cc474ccce3324183a59bb9",
    ),
    (
        "lp:gram.ni.passive-agent",
        "fad14461b7a278376679fcdefe7c74747e4a02d0420258620c47dd3ad1c8b2be",
    ),
    (
        "lp:gram.ni.source-giver",
        "c405a7f5543697b8efcb6cc99cc4d44ef46053d9db4b1417ff1a510f4dac8493",
    ),
    (
        "lp:gram.te.casual-request",
        "921ee45b6a2addbe877acff7371b0a667ce06ba800e7f224eb5de5acb5be341e",
    ),
    (
        "lp:gram.te-kure.blunt-request",
        "20f3b2fafaee6d33a3f323a68fce8c554fc340d652660332b51e3ddfe5e7c1d6",
    ),
    (
        "lp:gram.te-yo.pressing-request",
        "75a89ee18116873932fdd51d57ec1e7d40d073deb45d4633a2018d38d126f7cf",
    ),
    (
        "lp:gram.te-ne.gentle-reminder",
        "40f37d6445d6c7a18025cb5f599e5f15cfed9a402c35a3f0b5c13514213f0e72",
    ),
    (
        "lp:morph.imperative.godan",
        "ef68f79a3df135950474b6ae21d98c8c181009fca5c36270b6089cb52b8ec046",
    ),
    (
        "lp:morph.imperative.ichidan",
        "8f10294958975ea643fc63c952d91c8393cd1688f026ca728b8bc550ff667dae",
    ),
    (
        "lp:gram.te-shimau.completion-regret",
        "ef13fed38d043197fde26ccfb0767638f657461d9337f64c95a41fa201648c11",
    ),
    (
        "lp:morph.te-shimau.chau-jau",
        "dfc57c46b8d25fcd80a32072efa93e2715c1e67950abef40392a0d5d739afd66",
    ),
    (
        "lp:gram.no.nominalizer",
        "996e8ba0b4a67e21880521cd567a5f8ce373735fcb74b23f8b07ae0f6e3715b3",
    ),
    (
        "lp:gram.passive.adversative-indirect",
        "bd26f68b89924d911959bf8425b050bc4c40f004e15d6555938ae99b803bb865",
    ),
    (
        "lp:gram.passive.possessor",
        "162bdff9eb65a4bb9da6ead1a7755b7128aa1322fc9e9bd2a86a6402efea885e",
    ),
    (
        "lp:disc.wa.sentence-final",
        "5e38d2d4ed17bb9a78edbeffaffb992df07e310d88f87301be7e4572388edc33",
    ),
    (
        "lp:gram.komi.included",
        "32ad7ed625ac1ca410a88fc7385e681006cc511c9836a1bc27cb226488736ac4",
    ),
    (
        "lp:gram.te-mo-nakute-mo.whether-or-not",
        "d0d7ff3bdf291465d5cccf8a4683de2dfb278dc342bd079904cf7e2f85431dc3",
    ),
    (
        "lp:gram.tokoro-wo.caught-mid-scene",
        "a0e8fa057393229423064ffce952a6873a0451b1cfa6262fb9cfbfeb543f5f5a",
    ),
    (
        "lp:disc.tokoro-wo.apologetic-preface",
        "af7f7f48d4e647824938fcd78103690c787f10bc51bf6db7560f455b18c57b0d",
    ),
    (
        "lp:gram.tokoro-wo.contrary-to-norm",
        "a41778b3224e7c85ed2b9e884bf4b51c77c691c56e3ed6dd7f1b90fd954b105b",
    ),
    (
        "lp:gram.ka-to-iu-to.not-necessarily",
        "c1b8ae424086329200baf515986bf2fe4863c97910a9b7ae41fef3e9c3bf9920",
    ),
    (
        "lp:morph.na-adj.mi.felt-quality",
        "2f7b02fa9304158ff06595c2d6c5b882a6738c6f5432457fad9189f9f8b1aacc",
    ),
    (
        "lp:gram.ni-wa-oyobanai.no-match",
        "af7699b3367705db284ca2b1bdfed4b06dca4482380cbc5193891be93c3562fa",
    ),
    (
        "lp:gram.ni-wa-oyobanai.no-need",
        "c75fa92fc4a42a1ace9e93f86175e9ede5cc55dfb8052a8414f30da779225aef",
    ),
    (
        "lp:gram.ni-saishite.on-occasion",
        "04d2bd180fbe289e99e61b4ad8fcab9c1f956f7036f5298fd2832d257ba93811",
    ),
    (
        "lp:gram.to-ittemo-kagon-de-wa-nai",
        "84b0479cbcd961d6dae9d8b1c658eb691b72f9abb37f5c56d7ef5d847ee8c5d3",
    ),
    (
        "lp:gram.taru-ya.when-it-comes-to",
        "f8a1e76ddfd94d5ef2c18f46aeed807d06dfd1d61962cd118d6ebd945b6c2e62",
    ),
    (
        "lp:gram.nanra-nai.not-at-all",
        "530165dd2c52d175a11da888b8d6aca7e71d187499feb27fe4dbd90d091b55ee",
    ),
    (
        "lp:gram.to-omoikiya.contrary-outcome",
        "452b76f7ce7c773b294ea350f1735ed468f6508b4579f889e7ec460098446dd0",
    ),
    (
        "lp:gram.hiite-wa.and-by-extension",
        "ef74557cdeaf84de88521fa5be9f44a06a5d8d82528671d299258f3bd1d1a5a8",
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
    assert_eq!(manifest.edition, "unratified");
    assert!(!manifest.staged_content_rubric_eligible);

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
    assert_eq!(sum.audited_dispositions, 24);
    assert_eq!(sum.quarantined, 1);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 0);
    assert_eq!(sum.split_sources_total, 7);
    assert_eq!(sum.split_sources_complete, 0);
    assert_eq!(sum.accepted_lp_count, 34);
    assert_eq!(sum.held_lp_count, 1);
    assert_eq!(sum.accepted_sentence_count, 136);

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
        assert_eq!(entry.author_ids, vec!["curator-b1", "curator-b0-fix"]);
        assert_eq!(entry.reviewer_id, "review-b0-fixes");
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id)),
            "reviewer must be disjoint from authors on {}",
            entry.file
        );
        assert_eq!(entry.review_verdicts_sha256, REVIEW_VERDICTS_SHA256);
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

    assert_eq!(accepted, 24);
    assert_eq!(quarantined, 1);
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
    assert_eq!(r1.numerator, Some(24));
    assert_eq!(r1.denominator, Some(1374));
    assert_eq!(r1.strict_imported, Some(0));
    assert_eq!(r1.quarantined, Some(1));
    assert_eq!(r1.excluded_approved, Some(0));

    // floor(350 * 24 / 1374) = floor(8400 / 1374) = 6 centipoints = 0.06 pts.
    assert!(
        (r1.earned_points - 0.06).abs() < 1e-12,
        "{}",
        r1.earned_points
    );
    assert!((snapshot.raw_total - 0.06).abs() < 1e-12);
    assert!((snapshot.effective_total - 0.06).abs() < 1e-12);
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
    assert_eq!(expected_lp_origin.len(), 34);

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
        Some(&Value::Null),
        "edition_digest must be explicit null while unratified"
    );
    top.remove("edition_digest");
    let roundtrip_val = serde_json::to_value(&graph).expect("serialize LpGraph");
    assert_eq!(
        raw_val, roundtrip_val,
        "lp-graph.json must strictly match canonical LpGraph fields"
    );

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "unratified");
    assert!(graph.edition_id.is_unratified());
    assert!(graph.edition_digest.is_none());
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 34);
    assert_eq!(graph.prompts.len(), 136);
    assert!(!graph.nodes.contains_key(&LpId::from(HELD_LP_ID)));

    for (lid, node) in &graph.nodes {
        let (expected_sha, expected_disp) = expected_lp_origin
            .get(lid.as_str())
            .unwrap_or_else(|| panic!("unexpected node {lid}"));
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "unratified");
        assert_eq!(node.fixture_origin, FixtureOrigin::EditionContent);
        assert!(node.utility.is_valid(), "invalid utility on {lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Draft, "{lid}");
        assert!(node.intro_spec.reviewer_id.is_none(), "{lid}");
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
            .to_contract_ref(graph.fixture_origin, None)
            .expect("valid contract ref");
        assert!(!contract_ref.rubric_points_eligible, "{lid}");
    }

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Draft, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    assert_eq!(graph.external_scaffolds.len(), 431);
    assert!(
        graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.stem.godan")
    );
    assert!(
        graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.stem.ichidan")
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
    assert!(!report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.edition.as_str(), "unratified");
    assert!(report.edition_digest.is_none());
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
    assert_eq!(doc["edition"], "unratified");
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(doc["excluded_held_lp_ids"], serde_json::json!([HELD_LP_ID]));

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
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 34);
    assert_eq!(prov["sentences_count"], 136);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        EXPECTED_LEARNING_POINTS_CANONICAL_SHA256
    );

    // `serde_json::Value` uses BTreeMap by default (sorted keys, compact UTF-8),
    // matching Python's `json.dumps(..., ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
    let rules_bytes = serde_json::to_vec(&doc["rules"]).expect("serialize rules");
    assert_eq!(sha256_hex(&rules_bytes), EXPECTED_RULES_CANONICAL_SHA256);

    let lps_val = &doc["learning_points"];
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
