//! Integration tests verifying the Batch 3 v2 disposition manifest and staged
//! `kotogram-lp/v1` + verbatim companion content import.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs`..`batch2_import.rs`) so
//! zero `Cargo.toml` or `Cargo.lock` edits are required and all checks run
//! cleanly on an offline clone without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{
    AuditTarget, EVIDENCE_BUNDLE_SCHEMA, EditionId as ContractEditionId, EvidenceBundle,
    ExclusionApproval, LEGACY_YAML_DENOMINATOR, LetterGrade, LoadedBundle, Row1DispositionEvidence,
    RowStatus, evaluate_evidence_bundles, normalize_sha256, sha256_hex,
};
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, ConfusableDirection, FixtureOrigin,
    GraduationMode, IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, PromptId,
    ReferentHonorification, SCHEMA_VERSION, SolveConfig, audit_graph_file,
};
use serde::Deserialize;
use serde_json::{Value, json};

const B3_SOURCE_DISPOSITIONS_SHA256: &str =
    "d2356b9d8b0fac39bd54d19e8bf7f5cc66454776b82a8c0cac893b3743ef0261";
const B3_SOURCE_CONTENT_SHA256: &str =
    "f891b2d53b0e981e4d82f11ab922645751ec4f7c2ffeb0cd507a0d2e57f2f1d3";
const B3_REVIEW_VERDICTS_SHA256: &str =
    "ccfcf693040254dafc773930b2a410a34cb77955d016a5647655782a18a6b777";
const B3_REVIEW_REPORT_SHA256: &str =
    "98ebdf6ae5c60d0af243f0b406c87400307d58a1446e3a8d3414388c8d6b0d86";
const B3_SOURCE_MANIFEST_SHA256: &str =
    "6626cda7c5b6a2ded6a50ec95929f0e4852d1e6af7e5c8390da48df1601f25cd";

const P2A_SOURCE_CONTENT_SHA256: &str =
    "80f397df7062bb37b6c1e49d9d88b9a3f2c668b894dcfcb47ad7065563236312";
const P2A_REVIEW_REPORT_SHA256: &str =
    "7515d51054eeebe267e26fdbb5ae2605939c117cec7cb75b723a56120bd58807";
const B2_SOURCE_CONTENT_SHA256: &str =
    "b5ed82416753fe6130d8251d9f8e918315cd97042a21e1e967c64b50f9bd674d";
const B2_REVIEW_REPORT_SHA256: &str =
    "b03fe859e7406b566d7f056013a46c79e6335f0f7e5ed1218dc311a6d2d0f220";

const B3_QUAR_TO_FILE: &str = "と (with).yaml";
const B3_QUAR_NI_SURU_FILE: &str = "にする (to decide or make).yaml";
const B3_QUAR_SHIRU_FILE: &str = "知る (to know or find out).yaml";
const B3_PROMOTED_VOLITIONAL_FILE: &str = "Verb[よう] (volitional).yaml";
const B3_PROMOTED_NI_ADV_FILE: &str = "に (adverbializer).yaml";
const B3_PROMOTED_MO_BA_MO_FILE: &str = "も〜ば〜も (sometimes this・sometimes that).yaml";
const B3_QUAR_MOTTOMO_FILE: &str = "もっとも (most, extremely).yaml";

const QUARANTINED_FILE_LP_IDS: [&str; 0] = [];

const EXISTING_STAGED_PACKS: [&str; 8] = [
    "starter", "p1", "p2a", "p2b", "p3", "batch0", "batch1", "batch2",
];

const EXPECTED_B3_LEARNING_POINTS_SHA256: &str =
    "9d19843003d04eb78db17a9680e577ab6c1278ff7e4c7995399fa869aaccd530";
const EXPECTED_B3_RULES_SHA256: &str =
    "7556c11857bb41c3793ee4d0bd455b8e935a50c00db7ecb7910f637312ed1224";
const EXPECTED_B3_ID_CROSSWALK_SHA256: &str =
    "df931cc31c20fc6845242bbc907b4f7effb5d08671ff4e32f462464f17f4e88c";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B3_LP_PINS: [LpPin; 33] = [
    LpPin {
        id: "lp:lex.dore.which-one",
        sha256: "702b1ca4cf287299d0538190b7f644fc22f01b1a8d8b7b1825f6535022e5fe38",
        strings: 630,
        chars: 7531,
    },
    LpPin {
        id: "lp:morph.volitional.godan",
        sha256: "afeb2c87614ddbe2c3d3b359edf19b8c05d4661a53b1a6568595fc52a432bc66",
        strings: 669,
        chars: 8618,
    },
    LpPin {
        id: "lp:morph.volitional.ichidan",
        sha256: "2e6a67842b13580ac6460ef5cca6741d2e4475131206fc04bc4b5e805eb04d1c",
        strings: 582,
        chars: 7580,
    },
    LpPin {
        id: "lp:morph.na-adj.adverbial-ni",
        sha256: "e3687499afabd8d468cd34f7294646dcf05a43636750a93e591a66e6612beb19",
        strings: 770,
        chars: 9206,
    },
    LpPin {
        id: "lp:gram.ni.result-of-change",
        sha256: "f5449c4321151844ccc74da45837528bb899eaa54ea2ab064296ede864dfdea3",
        strings: 721,
        chars: 9230,
    },
    LpPin {
        id: "lp:gram.ni.given-as",
        sha256: "f88540b923e536cd8c257f2bcbfb943eca70d0cbdc40ef050134c471a217595a",
        strings: 772,
        chars: 9508,
    },
    LpPin {
        id: "lp:gram.ni.frequency-ratio",
        sha256: "268710ff0d1275d5f187c3e11d8599fcb60e786bcb46390ed7e8091102c92984",
        strings: 770,
        chars: 9407,
    },
    LpPin {
        id: "lp:gram.yori.formal-from",
        sha256: "33e0395921925211056a6e18a191421678f433130834176dbc9d30490a456037",
        strings: 687,
        chars: 8973,
    },
    LpPin {
        id: "lp:gram.yori.reference-boundary",
        sha256: "9eb989bbd11b850f6b95db83ba408d6bd3afdc1d55dc6a9f1b21b26784ba1b35",
        strings: 811,
        chars: 9782,
    },
    LpPin {
        id: "lp:gram.yori.comparative",
        sha256: "85df4ba671dfd5e9678c937f9cd3a1f2b04170e830303ea45cb592ddcd0e672a",
        strings: 813,
        chars: 9218,
    },
    LpPin {
        id: "lp:lex.jibun-de.by-own-effort",
        sha256: "ff67c5a987ca462c57e267e1e71ccae4100085269cf159dbb9532568fdc834c1",
        strings: 624,
        chars: 8378,
    },
    LpPin {
        id: "lp:lex.jibun-kara.own-initiative",
        sha256: "70d75a7e8c5b8d1ea17996b4b9ffec92dfbcabe5dfdd5e5d985f1f5dc94a59a6",
        strings: 730,
        chars: 9519,
    },
    LpPin {
        id: "lp:lex.maue.directly-above",
        sha256: "724505752f2195226e4fea98935bb28f9aa459b52055f3fdf670d3eedeb82c17",
        strings: 727,
        chars: 8640,
    },
    LpPin {
        id: "lp:gram.nikui.hard-to-do",
        sha256: "e46785c34d3d25446d2351a91687b4db44e4663fef6d22097e182aa657813bb2",
        strings: 708,
        chars: 8448,
    },
    LpPin {
        id: "lp:gram.te-shikata-ga-nai.unbearably",
        sha256: "163dc2357dbfd9af6bf71b0cef0aeee99aee221d4d22420f4babc1570492148b",
        strings: 797,
        chars: 10198,
    },
    LpPin {
        id: "lp:gram.o-kudasai.honorific-request",
        sha256: "63c40cd2dc572ae2276542c4cef1336e1d8c86385d2601aa607b7f958dbcb6cd",
        strings: 774,
        chars: 10103,
    },
    LpPin {
        id: "lp:gram.go-kudasai.honorific-request",
        sha256: "2cf5d707c2638bb2995ea809dd80536c77eba6d05139adfd35a7e64fab3f0f66",
        strings: 671,
        chars: 9413,
    },
    LpPin {
        id: "lp:lex.aikawarazu.as-ever",
        sha256: "52647d40a31eacf11c477d411b55d5b376e1381ea518e4d02cf7ec8207ff145b",
        strings: 666,
        chars: 8210,
    },
    LpPin {
        id: "lp:lex.nao.still-continuing",
        sha256: "2e0febacb0df73aaae710e9f6e55cf27ee64db555f25b0acf6635e8f75d8705b",
        strings: 838,
        chars: 9592,
    },
    LpPin {
        id: "lp:lex.nao.even-more",
        sha256: "2c1dc664aee9029b1dd6d121ac61a163d7da489daadc2d2529cedb18fe8710bb",
        strings: 788,
        chars: 8810,
    },
    LpPin {
        id: "lp:disc.nao.supplementary-note",
        sha256: "5acc3777e672526362ad38f415c7f41535d5ce3f8a2c53fa6d9aad91b21caad0",
        strings: 673,
        chars: 9118,
    },
    LpPin {
        id: "lp:gram.mo-ba-mo.on-top-of-that",
        sha256: "6cf3131549445db9caab2aa2094bad53483fbf5870cbda68ee797b42d7a4329a",
        strings: 1034,
        chars: 12273,
    },
    LpPin {
        id: "lp:lex.ten.aspect",
        sha256: "422f5ff5f5b0ffa393d7e495820f29f0d47c8e74c08af67c919a1503a705eafa",
        strings: 857,
        chars: 10011,
    },
    LpPin {
        id: "lp:gram.mama-ni.as-one-feels",
        sha256: "a787df2e1018744adda4ea41887879d46fc3274b1531a251e429b254ee9de768",
        strings: 781,
        chars: 9825,
    },
    LpPin {
        id: "lp:gram.izen.more-basic-problem",
        sha256: "3d3737717791aa1fef5b0687be307c9f5150f6a9d3d0c2b83f46fb745a86a981",
        strings: 862,
        chars: 11004,
    },
    LpPin {
        id: "lp:gram.nari-nari.either-suggestion",
        sha256: "09393a1efbead7b702a0bbb0ac12514a181c76f23e913c61589fb592ee52e431",
        strings: 1066,
        chars: 13072,
    },
    LpPin {
        id: "lp:gram.juju.ageru-yaru",
        sha256: "4b8f63c97115fad622087ca6819f62949a2ec3f584b1c646c4d58e91e9696da7",
        strings: 646,
        chars: 8416,
    },
    LpPin {
        id: "lp:lex.yaru.do-casual",
        sha256: "7c356ca61726a646cd0a6ac236004675e849e8eec1b523dd516432bedffea968",
        strings: 610,
        chars: 7945,
    },
    LpPin {
        id: "lp:gram.te-yaru.defiant-resolve",
        sha256: "b75428f6624f7ee1c2d81b09b3c936291f62a6d91b62fcde4904a08bfe6be64d",
        strings: 699,
        chars: 9142,
    },
    LpPin {
        id: "lp:gram.ni-suru.decide-on",
        sha256: "25c08db1b99ecc2e116005613b1b3243bcd6fd56bb0f0a615fb96b39c5e5402e",
        strings: 710,
        chars: 9257,
    },
    LpPin {
        id: "lp:gram.ni-suru.make-into",
        sha256: "add710e66cb470499953e64115998ba104a7c8cbe0524566f0e0d4a8e7c325d9",
        strings: 874,
        chars: 11162,
    },
    LpPin {
        id: "lp:lex.shiru.know",
        sha256: "9b8a21ce705d5ab79f251c4c4b9ea09d68e7da37a1b4b0710496ce4bebfb151d",
        strings: 693,
        chars: 8751,
    },
    LpPin {
        id: "lp:lex.mottomo.most",
        sha256: "4218faf93a737b6f175eef39399624fcb9b23c6c3afd9f14725ecf2cc01d7a56",
        strings: 826,
        chars: 9397,
    },
];

#[derive(Debug, Deserialize)]
struct Batch3Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch3Provenance,
    summary: Batch3Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch3Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch3Provenance {
    author_ids: Vec<String>,
    reviewer_id: String,
    reviewer_is_human_native_jp: bool,
    reviewer_is_blind_to_keys: bool,
    review_verdicts_sha256: String,
    review_report_sha256: String,
    source_dispositions_sha256: String,
    source_content_sha256: String,
    source_manifest_sha256: String,
    legacy_prose_copied: bool,
}

#[derive(Debug, Deserialize)]
struct Batch3Summary {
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
    staged_lp_count: u64,
    review_accepted_lp_count: u64,
    quarantined_file_accepted_lp_count: u64,
    held_lp_count: u64,
    accepted_sentence_count: u64,
    review_accepted_sentence_count: u64,
}

#[derive(Debug, Deserialize)]
struct Batch3Entry {
    file: String,
    rel_path: String,
    sha256: String,
    jlpt: String,
    disposition: String,
    merged_into_lp_id: Option<String>,
    merged_into_graph_ref: Option<String>,
    merge: Option<MergeMetadata>,
    status: String,
    disposition_verdict: String,
    ready_for_publish_batch_strict: bool,
    quarantine_reason: Option<String>,
    descendant_lp_ids: Vec<String>,
    owed_descendant_lp_ids: Vec<String>,
    exclusion_approval: Option<ExclusionApproval>,
    descendant_lp_verdicts: BTreeMap<String, String>,
    author_ids: Vec<String>,
    reviewer_id: String,
    review_verdicts_sha256: String,
    source_rights_notes: SourceRightsNotes,
    merge_locks: Vec<MergeLock>,
}

#[derive(Debug, Deserialize)]
struct MergeMetadata {
    target_lp: String,
    target_pack_sha256: String,
    target_sentences: Vec<String>,
    target_form_lps: Vec<String>,
    target_review: TargetReview,
}

#[derive(Debug, Deserialize)]
struct TargetReview {
    sha256: String,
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
    #[serde(default)]
    source_field: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PriorManifest {
    provenance: PriorProvenance,
    summary: PriorSummary,
    #[serde(default)]
    exclusions: Vec<ExclusionApproval>,
    files: Vec<PriorFileEntry>,
}

#[derive(Debug, Deserialize)]
struct PriorProvenance {
    author_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct PriorSummary {
    denominator: u64,
    audited_dispositions: u64,
    quarantined: u64,
    excluded_approved: u64,
    strict_imported_complete: u64,
    split_sources_total: u64,
    split_sources_complete: u64,
}

#[derive(Debug, Deserialize)]
struct PriorFileEntry {
    file: String,
    rel_path: String,
    sha256: String,
    descendant_lp_ids: Vec<String>,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn assert_no_local_paths(raw: &str, label: &str) {
    assert!(!raw.contains("/usr/local"), "{label}: local absolute path");
    assert!(!raw.contains("jomof"), "{label}: local username leak");
    assert!(
        !raw.contains("kotogram.hold"),
        "{label}: kotogram.hold path"
    );
}

fn assert_lower_sha256(digest: &str, label: &str) {
    let normalized =
        normalize_sha256(digest).unwrap_or_else(|e| panic!("{label}: invalid sha256: {e}"));
    assert_eq!(digest, normalized, "{label}: sha256 must be bare lowercase");
}

fn count_strings_and_chars(value: &Value) -> (usize, usize) {
    match value {
        Value::String(s) => (1, s.chars().count()),
        Value::Array(items) => items.iter().fold((0, 0), |(sc, cc), item| {
            let (s, c) = count_strings_and_chars(item);
            (sc + s, cc + c)
        }),
        Value::Object(map) => map.values().fold((0, 0), |(sc, cc), item| {
            let (s, c) = count_strings_and_chars(item);
            (sc + s, cc + c)
        }),
        Value::Null | Value::Bool(_) | Value::Number(_) => (0, 0),
    }
}

fn assert_no_structural_or_cycle_blockers(blockers: &[Blocker], label: &str) {
    for blocker in blockers {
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
                panic!("{label}: unexpected structural/cycle blocker: {blocker:?}");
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

fn load_and_roundtrip_graph(path: &Path) -> LpGraph {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_no_local_paths(&raw, &path.display().to_string());

    let graph: LpGraph =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));

    let mut raw_val: Value = serde_json::from_str(&raw).expect("parse raw JSON");
    let top = raw_val.as_object_mut().expect("top-level object");
    assert_eq!(
        top.get("edition_digest"),
        Some(&Value::String(
            "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned()
        )),
        "{}: edition_digest must be pinned on ratified v1.0.0",
        path.display()
    );
    let roundtrip_val = serde_json::to_value(&graph).expect("serialize LpGraph");
    assert_eq!(
        raw_val,
        roundtrip_val,
        "{}: must strictly match canonical LpGraph fields",
        path.display()
    );
    graph
}

fn load_batch3_dispositions(root: &Path) -> (String, Batch3Manifest) {
    let path = root.join("data/dispositions/batch3.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch3Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

#[test]
fn batch3_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch3_dispositions(&root);
    assert_no_local_paths(&raw, "batch3.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch3");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b4", "curator-b3-fix"]);
    assert_eq!(prov.reviewer_id, "review-b3-fixes");
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B3_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B3_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B3_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B3_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B3_SOURCE_MANIFEST_SHA256);

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 25);
    assert_eq!(sum.split_sources_total, 8);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 33);
    assert_eq!(sum.staged_lp_count, 33);
    assert_eq!(sum.review_accepted_lp_count, 33);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 132);
    assert_eq!(sum.review_accepted_sentence_count, 132);

    assert!(manifest.exclusions.is_empty());
    assert_eq!(manifest.files.len(), 25);

    let mut seen_files = BTreeSet::new();
    let mut seen_rel_paths = BTreeSet::new();
    let mut seen_shas = BTreeSet::new();
    let mut seen_lps = BTreeSet::new();
    let mut accepted = 0_u64;
    let mut quarantined = 0_u64;
    let mut imported_acc = 0_u64;
    let mut imported_quar = 0_u64;
    let mut split_acc = 0_u64;
    let mut split_quar = 0_u64;
    let mut merged_acc_count = 0_u64;
    let mut total_locks = 0_usize;
    let mut merge_not_practised_locks = 0_usize;
    let mut owed_slots_total = 0_usize;
    let mut quarantined_files = BTreeSet::new();
    let valid_bands = BTreeSet::from(["N5", "N4", "N3", "N2", "N1"]);

    for entry in &manifest.files {
        assert!(seen_files.insert(entry.file.as_str()), "{}", entry.file);
        assert!(
            seen_rel_paths.insert(entry.rel_path.as_str()),
            "{}",
            entry.rel_path
        );
        assert_eq!(entry.rel_path, format!("prior/data/grammar/{}", entry.file));
        assert_lower_sha256(&entry.sha256, &entry.file);
        assert!(seen_shas.insert(entry.sha256.as_str()), "{}", entry.sha256);
        assert!(valid_bands.contains(entry.jlpt.as_str()), "{}", entry.file);
        if matches!(entry.file.as_str(), B3_QUAR_TO_FILE | B3_QUAR_SHIRU_FILE) {
            assert_eq!(
                entry.author_ids,
                vec!["curator-b4", "curator-b3-fix", "curator-d22-orphans"]
            );
            assert_eq!(entry.reviewer_id, "review-d22-orphans");
            assert_eq!(
                entry.review_verdicts_sha256,
                "1365e495a47ea2d181c9863ffc2904da4da43128015023c80875dc00cb0a552e"
            );
        } else {
            assert_eq!(entry.author_ids, vec!["curator-b4", "curator-b3-fix"]);
            assert_eq!(entry.reviewer_id, "review-b3-fixes");
            assert_eq!(entry.review_verdicts_sha256, B3_REVIEW_VERDICTS_SHA256);
        }
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert_eq!(entry.disposition_verdict, "accept");
        assert!(entry.exclusion_approval.is_none());
        assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));

        for lid in &entry.descendant_lp_ids {
            assert!(seen_lps.insert(lid.as_str()), "duplicate LP {lid}");
        }
        owed_slots_total += entry.owed_descendant_lp_ids.len();

        match entry.status.as_str() {
            "accepted" => {
                accepted += 1;
                assert!(entry.ready_for_publish_batch_strict);
                assert!(entry.quarantine_reason.is_none());
                assert!(entry.owed_descendant_lp_ids.is_empty());
            }
            "quarantined" => {
                quarantined += 1;
                assert!(!entry.ready_for_publish_batch_strict);
                assert!(entry.quarantine_reason.is_some());
                assert!(!entry.owed_descendant_lp_ids.is_empty());
                quarantined_files.insert(entry.file.as_str());
            }
            other => panic!("unexpected status {other:?} on {}", entry.file),
        }

        match entry.disposition.as_str() {
            "imported" => {
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                assert!(entry.merge.is_none());
                if entry.status == "accepted" {
                    imported_acc += 1;
                } else {
                    imported_quar += 1;
                    match entry.file.as_str() {
                        B3_QUAR_SHIRU_FILE => {
                            assert_eq!(
                                entry.owed_descendant_lp_ids,
                                vec!["lp:exc.shitteiru.neg-shiranai"]
                            );
                        }
                        B3_QUAR_MOTTOMO_FILE => {
                            assert_eq!(
                                entry.owed_descendant_lp_ids,
                                vec!["lp:gram.no-mo-mottomo-da.only-natural"]
                            );
                        }
                        other => panic!("unexpected quarantined import {other}"),
                    }
                }
            }
            "split_imported" => {
                assert!(entry.descendant_lp_ids.len() >= 2, "{}", entry.file);
                assert!(entry.merge.is_none());
                if entry.status == "accepted" {
                    split_acc += 1;
                    if entry.file == B3_PROMOTED_VOLITIONAL_FILE {
                        assert_eq!(entry.descendant_lp_ids.len(), 2);
                    } else if entry.file == B3_PROMOTED_NI_ADV_FILE {
                        assert_eq!(entry.descendant_lp_ids.len(), 3);
                    }
                } else {
                    split_quar += 1;
                    match entry.file.as_str() {
                        B3_QUAR_NI_SURU_FILE => {
                            assert_eq!(entry.descendant_lp_ids.len(), 2);
                            assert_eq!(entry.owed_descendant_lp_ids.len(), 2);
                        }
                        other => panic!("unexpected quarantined split {other}"),
                    }
                }
            }
            "merged_into" => {
                assert!(entry.descendant_lp_ids.is_empty());
                let target_lp = entry.merged_into_lp_id.as_deref().expect("target_lp");
                let merge = entry.merge.as_ref().expect("merge metadata");
                assert_eq!(merge.target_lp, target_lp);
                assert_eq!(merge.target_sentences.len(), 4);
                assert!(merge.target_form_lps.is_empty());
                if entry.status == "accepted" {
                    merged_acc_count += 1;
                    match entry.file.as_str() {
                        B3_PROMOTED_MO_BA_MO_FILE => {
                            assert_eq!(target_lp, "lp:gram.mo-ba-mo.some-and-others");
                            assert_eq!(
                                entry.merged_into_graph_ref.as_deref(),
                                Some("data/staged/batch2/lp-graph.json")
                            );
                            assert_eq!(merge.target_pack_sha256, B2_SOURCE_CONTENT_SHA256);
                            assert_eq!(merge.target_review.sha256, B2_REVIEW_REPORT_SHA256);
                            assert!(entry.owed_descendant_lp_ids.is_empty());
                        }
                        B3_QUAR_TO_FILE => {
                            assert_eq!(target_lp, "lp:gram.to.with");
                            assert_eq!(
                                entry.merged_into_graph_ref.as_deref(),
                                Some("data/staged/p2a/lp-graph.json")
                            );
                            assert_eq!(merge.target_pack_sha256, P2A_SOURCE_CONTENT_SHA256);
                            assert_eq!(merge.target_review.sha256, P2A_REVIEW_REPORT_SHA256);
                            assert!(entry.owed_descendant_lp_ids.is_empty());
                        }
                        other => panic!("unexpected accepted merge {other}"),
                    }
                } else {
                    panic!("unexpected quarantined merge {}", entry.file);
                }
            }
            other => panic!("unexpected disposition {other:?} on {}", entry.file),
        }

        for lock in &entry.merge_locks {
            total_locks += 1;
            if lock.source_field.as_deref() == Some("merge.not_practised") {
                merge_not_practised_locks += 1;
            }
            assert!(!lock.file.is_empty());
            assert!(lock.batch > 0);
            assert!(lock.verified_on_disk_and_plan);
            assert_lower_sha256(&lock.sha256, &lock.file);
        }
    }

    let merged_acc = merged_acc_count;
    assert_eq!(accepted, 25);
    assert_eq!(quarantined, 0);
    assert_eq!(imported_acc, 15);
    assert_eq!(imported_quar, 0);
    assert_eq!(split_acc, 8);
    assert_eq!(split_quar, 0);
    assert_eq!(merged_acc, 2);
    assert_eq!(owed_slots_total, 0);
    assert_eq!(total_locks, 6);
    assert_eq!(merge_not_practised_locks, 2);
    assert_eq!(seen_lps.len(), 33);
    assert!(quarantined_files.is_empty());

    for prior_rel in [
        "data/dispositions/batch0.json",
        "data/dispositions/batch1.json",
        "data/dispositions/batch2.json",
    ] {
        let prior = load_prior_manifest(&root, prior_rel);
        for entry in &prior.files {
            assert!(
                !seen_files.contains(entry.file.as_str()),
                "{prior_rel} file overlap: {}",
                entry.file
            );
            assert!(
                !seen_rel_paths.contains(entry.rel_path.as_str()),
                "{prior_rel} rel_path overlap: {}",
                entry.rel_path
            );
            assert!(
                !seen_shas.contains(entry.sha256.as_str()),
                "{prior_rel} sha256 overlap: {}",
                entry.sha256
            );
            for lid in &entry.descendant_lp_ids {
                assert!(
                    !seen_lps.contains(lid.as_str()),
                    "{prior_rel} LP overlap: {lid}"
                );
            }
        }
    }
}

#[test]
fn batch3_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch3_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let target = AuditTarget {
        captured_at: "2026-12-27T08:40:00Z".to_owned(),
        git_commit: "test-head".to_owned(),
        content_edition: ContractEditionId::unratified(),
        edition_digest: None,
        corpus_snapshot_digest: None,
    };

    let standalone_row1 = Row1DispositionEvidence {
        denominator: Some(sum.denominator),
        audited_dispositions: sum.audited_dispositions,
        strict_imported_complete: sum.strict_imported_complete,
        required_import_total: sum.required_import_total,
        quarantined: sum.quarantined,
        excluded_approved: sum.excluded_approved,
        split_sources_complete: sum.split_sources_complete,
        split_sources_total: sum.split_sources_total,
        manifest_ref: "data/dispositions/batch3.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch3.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch3-row1-test".to_owned()),
        git_commit: target.git_commit.clone(),
        content_edition: target.content_edition.clone(),
        edition_digest: None,
        corpus_snapshot_digest: None,
        captured_at: target.captured_at.clone(),
        verifier_id: manifest.provenance.reviewer_id.clone(),
        verifier_model: "gemini-4-neon-2-high".to_owned(),
        author_ids: manifest.provenance.author_ids.clone(),
        seeds: Vec::new(),
        row1: Some(standalone_row1),
        subgates: Vec::new(),
        hard_caps: Vec::new(),
    };
    let standalone_bytes = serde_json::to_vec(&standalone_bundle).expect("serialize bundle");
    let standalone_loaded = LoadedBundle {
        source: "memory://batch3-row1-test.json".to_owned(),
        raw_sha256: sha256_hex(&standalone_bytes),
        bundle: standalone_bundle,
    };

    let snap = evaluate_evidence_bundles(&target, &[standalone_loaded], &[], |_source, uri| {
        let bytes = fs::read(root.join(uri)).map_err(|e| e.to_string())?;
        Ok(sha256_hex(&bytes))
    })
    .expect("standalone evaluate_evidence_bundles should succeed");

    let r1 = &snap.rows[0];
    assert_eq!(r1.id, 1);
    assert_eq!(r1.status, RowStatus::Measured);
    assert!(!r1.stale);
    assert!(r1.failed_checks.is_empty(), "{:?}", r1.failed_checks);
    assert_eq!(r1.numerator, Some(25));
    assert_eq!(r1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(r1.strict_imported, Some(25));
    assert_eq!(r1.quarantined, Some(0));
    assert_eq!(r1.excluded_approved, Some(0));
    // floor(350 * 25 / 1374) = floor(8750 / 1374) = 6 centipoints = 0.06 pts.
    assert!((r1.earned_points - 0.08).abs() < 1e-12);
    assert_eq!(snap.letter_grade, LetterGrade::F);
    assert!(snap.lowest_active_cap().is_some_and(|c| c.cap <= 89));

    let b0_raw = fs::read_to_string(root.join("data/dispositions/batch0.json")).expect("b0");
    let b1_raw = fs::read_to_string(root.join("data/dispositions/batch1.json")).expect("b1");
    let b2_raw = fs::read_to_string(root.join("data/dispositions/batch2.json")).expect("b2");
    let b0: PriorManifest = serde_json::from_str(&b0_raw).expect("parse b0");
    let b1: PriorManifest = serde_json::from_str(&b1_raw).expect("parse b1");
    let b2: PriorManifest = serde_json::from_str(&b2_raw).expect("parse b2");
    assert_eq!(b0.summary.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(b1.summary.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(b2.summary.denominator, LEGACY_YAML_DENOMINATOR);

    let combined_audited = b0.summary.audited_dispositions
        + b1.summary.audited_dispositions
        + b2.summary.audited_dispositions
        + sum.audited_dispositions;
    let combined_quarantined =
        b0.summary.quarantined + b1.summary.quarantined + b2.summary.quarantined + sum.quarantined;
    let combined_excluded = b0.summary.excluded_approved
        + b1.summary.excluded_approved
        + b2.summary.excluded_approved
        + sum.excluded_approved;
    let combined_strict = b0.summary.strict_imported_complete
        + b1.summary.strict_imported_complete
        + b2.summary.strict_imported_complete
        + sum.strict_imported_complete;
    let combined_splits = b0.summary.split_sources_total
        + b1.summary.split_sources_total
        + b2.summary.split_sources_total
        + sum.split_sources_total;
    let combined_splits_complete = b0.summary.split_sources_complete
        + b1.summary.split_sources_complete
        + b2.summary.split_sources_complete
        + sum.split_sources_complete;
    assert_eq!(combined_audited, 100);
    assert_eq!(combined_quarantined, 0);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 99);
    assert_eq!(combined_splits, 28);
    assert_eq!(combined_splits_complete, combined_splits);

    let mut all_authors: BTreeSet<String> = BTreeSet::new();
    all_authors.extend(b0.provenance.author_ids);
    all_authors.extend(b1.provenance.author_ids);
    all_authors.extend(b2.provenance.author_ids);
    all_authors.extend(manifest.provenance.author_ids.clone());
    let combined_authors: Vec<String> = all_authors.into_iter().collect();

    let mut combined_exclusions = Vec::new();
    combined_exclusions.extend(b0.exclusions);
    combined_exclusions.extend(b1.exclusions);
    combined_exclusions.extend(b2.exclusions);
    combined_exclusions.extend(manifest.exclusions.clone());

    let combined_digest_doc = json!({
        "batch0_sha256": sha256_hex(b0_raw.as_bytes()),
        "batch1_sha256": sha256_hex(b1_raw.as_bytes()),
        "batch2_sha256": sha256_hex(b2_raw.as_bytes()),
        "batch3_sha256": manifest_sha,
    });
    let combined_uri = "memory://combined-batch0-1-2-3.json";
    let combined_sha = sha256_hex(&serde_json::to_vec(&combined_digest_doc).expect("serialize"));

    let eval_combined = |required_import_total: u64| {
        let row1 = Row1DispositionEvidence {
            denominator: Some(LEGACY_YAML_DENOMINATOR),
            audited_dispositions: combined_audited,
            strict_imported_complete: combined_strict,
            required_import_total,
            quarantined: combined_quarantined,
            excluded_approved: combined_excluded,
            split_sources_complete: combined_splits_complete,
            split_sources_total: combined_splits,
            manifest_ref: combined_uri.to_owned(),
            manifest_sha256: Some(combined_sha.clone()),
            evidence_uri: Some(combined_uri.to_owned()),
            artifact_sha256: Some(combined_sha.clone()),
            exclusions: combined_exclusions.clone(),
            author_ids: combined_authors.clone(),
        };
        let bundle = EvidenceBundle {
            schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
            bundle_id: Some("combined-b0-b1-b2-b3-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b3-fixes".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b1-b2-b3-row1-test.json".to_owned(),
            raw_sha256: sha256_hex(&bytes),
            bundle,
        };
        evaluate_evidence_bundles(&target, &[loaded], &[], |_source, uri| {
            assert_eq!(uri, combined_uri);
            Ok(combined_sha.clone())
        })
        .expect("combined evaluate_evidence_bundles should succeed")
    };

    let combined_snap = eval_combined(LEGACY_YAML_DENOMINATOR - combined_excluded);
    let cr1 = &combined_snap.rows[0];
    assert_eq!(cr1.status, RowStatus::Measured);
    assert!(!cr1.stale);
    assert!(cr1.failed_checks.is_empty(), "{:?}", cr1.failed_checks);
    assert_eq!(cr1.numerator, Some(100));
    assert_eq!(cr1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(cr1.strict_imported, Some(99));
    assert_eq!(cr1.quarantined, Some(0));
    assert_eq!(cr1.excluded_approved, Some(1));
    // floor(350 * 100 / 1374) = floor(35000 / 1374) = 25 centipoints = 0.25 pts.
    assert!((cr1.earned_points - 0.35).abs() < 1e-12);
    assert_eq!(combined_snap.letter_grade, LetterGrade::F);
    assert!(
        combined_snap
            .lowest_active_cap()
            .is_some_and(|c| c.cap <= 89)
    );
    assert!(
        combined_snap
            .active_caps
            .iter()
            .any(|c| c.cap == 89 && c.reason == "content_edition_unratified")
    );

    let invalid_combined = eval_combined(LEGACY_YAML_DENOMINATOR);
    assert!(
        invalid_combined.rows[0]
            .failed_checks
            .iter()
            .any(|c| c.contains("row1_required_plus_excluded_exceeds_denominator")),
        "{:?}",
        invalid_combined.rows[0].failed_checks
    );
}

#[test]
fn batch3_lp_graph_audits_cleanly_and_is_disjoint_from_all_existing_staged_graphs() {
    let root = repo_root();
    let (_, manifest) = load_batch3_dispositions(&root);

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
    assert_eq!(expected_lp_origin.len(), 33);

    let graph_path = root.join("data/staged/batch3/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read batch3 lp-graph.json");
    for qid in QUARANTINED_FILE_LP_IDS {
        let slug = qid.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !raw.contains(&format!("st:b3.{slug}/")),
            "quarantined sentence leaked into graph: {qid}"
        );
    }
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 33);
    assert_eq!(graph.prompts.len(), 132);

    for qid in QUARANTINED_FILE_LP_IDS {
        assert!(
            !graph.nodes.contains_key(&LpId::from(qid)),
            "quarantined LP present as node: {qid}"
        );
    }

    let mut sonkeigo_nodes = BTreeSet::new();
    let mut symmetric_edges = 0_usize;
    let mut unidirectional_edges = 0_usize;

    for (lid, node) in &graph.nodes {
        let (expected_sha, expected_disp) = expected_lp_origin
            .get(lid.as_str())
            .unwrap_or_else(|| panic!("unexpected node {lid}"));
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert_eq!(node.fixture_origin, FixtureOrigin::EditionContent);
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-b3-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch3/content.json#{lid}#intro").as_str()),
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
        let sp = node.source_provenance.as_ref().expect("source_provenance");
        if matches!(
            lid.as_str(),
            "lp:gram.ni-suru.decide-on"
                | "lp:gram.ni-suru.make-into"
                | "lp:lex.shiru.know"
                | "lp:lex.mottomo.most"
        ) {
            assert_eq!(sp.disposition, "candidate", "{lid}");
            assert_eq!(sp.data_card_ref, "none", "{lid}");
        } else {
            assert_eq!(&sp.legacy_sha256, expected_sha, "{lid}");
            assert_eq!(&sp.disposition, expected_disp, "{lid}");
            assert_eq!(sp.data_card_ref, "data/dispositions/batch3.json", "{lid}");
        }
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );

        match node.register_profile.referent_honorification {
            ReferentHonorification::Sonkeigo => {
                sonkeigo_nodes.insert(lid.as_str());
            }
            ReferentHonorification::None => {}
            other => panic!("unexpected LP-level referent_honorification {other:?} on {lid}"),
        }

        for conf in &node.confusables {
            match conf.direction {
                ConfusableDirection::Symmetric => {
                    symmetric_edges += 1;
                    let target_node = graph.nodes.get(&conf.target).unwrap_or_else(|| {
                        panic!(
                            "symmetric confusable {lid} -> {} escapes batch3",
                            conf.target
                        )
                    });
                    assert!(
                        target_node.confusables.iter().any(|rev| {
                            &rev.target == lid
                                && rev.direction == ConfusableDirection::Symmetric
                                && rev.relation == conf.relation
                        }),
                        "missing reciprocal symmetric confusable {} -> {lid} ({:?})",
                        conf.target,
                        conf.relation
                    );
                }
                ConfusableDirection::Unidirectional => {
                    unidirectional_edges += 1;
                }
            }
        }
    }

    assert_eq!(
        sonkeigo_nodes,
        BTreeSet::from([
            "lp:gram.go-kudasai.honorific-request",
            "lp:gram.o-kudasai.honorific-request",
        ])
    );
    assert_eq!(symmetric_edges, 20);
    assert_eq!(unidirectional_edges, 112);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    let nikui = graph
        .nodes
        .get(&LpId::from("lp:gram.nikui.hard-to-do"))
        .expect("nikui node");
    let nikui_prereqs: Vec<Vec<&str>> = nikui
        .prereqs
        .iter()
        .map(|b| b.required.iter().map(LpId::as_str).collect())
        .collect();
    assert_eq!(
        nikui_prereqs,
        vec![
            vec!["lp:gram.i-adj.predicate", "lp:morph.renyou-stem.godan"],
            vec!["lp:gram.i-adj.predicate", "lp:morph.renyou-stem.ichidan"],
        ]
    );

    let okudasai = graph
        .nodes
        .get(&LpId::from("lp:gram.o-kudasai.honorific-request"))
        .expect("o-kudasai node");
    let okudasai_prereqs: Vec<Vec<&str>> = okudasai
        .prereqs
        .iter()
        .map(|b| b.required.iter().map(LpId::as_str).collect())
        .collect();
    assert_eq!(
        okudasai_prereqs,
        vec![
            vec![
                "lp:gram.te-kudasai.polite-request",
                "lp:morph.renyou-stem.godan",
            ],
            vec![
                "lp:gram.te-kudasai.polite-request",
                "lp:morph.renyou-stem.ichidan",
            ],
        ]
    );

    assert_eq!(graph.external_scaffolds.len(), 443);
    assert!(
        !graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch3 sole kept 連用中止形 slot is on an alternative, not a canonical sentence"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch3");
    assert!(default_report.rubric_eligible);
    assert!(!default_report.passed);
    assert!(default_report.fires_cap_89());
    assert_eq!(default_report.edition.as_str(), "v1.1.0");
    assert_eq!(
        default_report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(default_report.report.summary.total_lps, 33);
    assert_eq!(default_report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&default_report.report.blockers, "batch3-default");

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let strict_report = audit_graph_file(&graph_path, &strict_cfg)
        .expect("strict audit_graph_file should succeed for batch3");
    assert!(strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch3-strict");

    let mut staged_graphs: BTreeMap<&str, LpGraph> = BTreeMap::new();
    for pack in EXISTING_STAGED_PACKS {
        let prior =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        for lid in graph.nodes.keys() {
            assert!(
                !prior.nodes.contains_key(lid),
                "b3/{pack} LP overlap: {lid}"
            );
        }
        for qid in QUARANTINED_FILE_LP_IDS {
            assert!(
                !prior.nodes.contains_key(&LpId::from(qid)),
                "b3-quarantined/{pack} LP overlap: {qid}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b3/{pack} prompt overlap: {pid}"
            );
        }
        staged_graphs.insert(pack, prior);
    }

    for entry in manifest
        .files
        .iter()
        .filter(|e| e.disposition == "merged_into")
    {
        let graph_ref = entry
            .merged_into_graph_ref
            .as_deref()
            .expect("merged_into_graph_ref");
        let target_graph = match graph_ref {
            "data/staged/p2a/lp-graph.json" => &staged_graphs["p2a"],
            "data/staged/batch2/lp-graph.json" => &staged_graphs["batch2"],
            other => panic!("unexpected merged_into_graph_ref {other}"),
        };
        let tid = entry.merged_into_lp_id.as_deref().expect("target_lp");
        assert!(
            target_graph.nodes.contains_key(&LpId::from(tid)),
            "{}: missing target LP {tid} in {graph_ref}",
            entry.file
        );
        for sid in &entry.merge.as_ref().expect("merge").target_sentences {
            assert!(
                target_graph
                    .prompts
                    .contains_key(&PromptId::from(sid.as_str())),
                "{}: missing target sentence {sid} in {graph_ref}",
                entry.file
            );
        }
    }
}

#[test]
fn batch3_staged_content_matches_pinned_verbatim_opus_digests_and_renyou_rules() {
    const OLD_RENYOU: &str = "lp:morph.renyou.conjunctive";
    const ATTACHED_HOSTS: [&str; 19] = [
        "ます",
        "ました",
        "まして",
        "ません",
        "ましょう",
        "に",
        "そう",
        "はじめ",
        "なよ",
        "よう",
        "方",
        "にく",
        "づら",
        "やす",
        "くださ",
        "たい",
        "ながら",
        "すぎ",
        "過ぎ",
    ];

    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch3/content.json"))
        .expect("read batch3 content.json");
    assert_no_local_paths(&content_raw, "batch3 content.json");
    for qid in QUARANTINED_FILE_LP_IDS {
        let slug = qid.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !content_raw.contains(&format!("st:b3.{slug}/")),
            "quarantined sentence leaked into content.json: {qid}"
        );
    }

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch3 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch3-content/v2");
    assert_eq!(doc["batch"], "batch3");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_33_of_33"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(
        doc["excluded_quarantined_file_lp_ids"],
        json!(QUARANTINED_FILE_LP_IDS)
    );
    let quar_meta = doc["quarantined_file_lps"]
        .as_array()
        .expect("quarantined_file_lps array");
    assert_eq!(quar_meta.len(), 0);
    for item in quar_meta {
        assert_eq!(item["review_verdict"], "accept");
        assert!(
            item["owed_descendant_lp_ids"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
    }

    let crosswalk = doc["id_crosswalk"].as_array().expect("id_crosswalk array");
    for (idx, item) in crosswalk.iter().enumerate() {
        if let Some(obj) = item.as_object() {
            for (k, v) in obj {
                assert!(
                    v.is_string(),
                    "id_crosswalk[{idx}].{k} must be string-typed"
                );
            }
        } else {
            assert!(
                item.is_string(),
                "id_crosswalk[{idx}] must be string or string-valued object"
            );
        }
    }

    let prov = &doc["provenance"];
    assert_eq!(prov["author_ids"], json!(["curator-b4", "curator-b3-fix"]));
    assert_eq!(prov["reviewer_id"], "review-b3-fixes");
    assert_eq!(prov["review_lease"], "lse_98");
    assert_eq!(prov["review_fence"], 98);
    assert_eq!(prov["source_content_sha256"], B3_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B3_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B3_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B3_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    let rec = &prov["id_drift_reconciliation"];
    assert_eq!(rec["mechanical_lp_id_only"], true);
    assert_eq!(rec["prose_characters_edited"], 0);
    assert_eq!(rec["counts"]["content_alias_refs_migrated"], 9);
    assert_eq!(rec["counts"]["graph_alias_refs_migrated"], 3);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 29);
    assert_eq!(prov["sentences_count"], 116);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "6c792d4a761bb96ab8fa46be6a5a71c879720f6ce09a1153ba94de2a206d13ff"
    );
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B3_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B3_ID_CROSSWALK_SHA256
    );
    assert!(prov.get("renyou_stem_migration").is_none());

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B3_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B3_ID_CROSSWALK_SHA256
    );
    let canonical_lps = Value::Array(
        doc["learning_points"]
            .as_array()
            .expect("learning_points array")
            .iter()
            .map(|lp| {
                assert_eq!(lp["status"], "approved");
                let mut c = lp.clone();
                c["status"] = json!("staged_pending_independent_review");
                c
            })
            .collect(),
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&canonical_lps).expect("serialize lps")),
        EXPECTED_B3_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 24_879);
    assert_eq!(char_count, 309_737);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B3_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch3/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut kept_renyou: Vec<(String, String, String, String)> = Vec::new();

    for (lp, pin) in lps.iter().zip(EXPECTED_B3_LP_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            pin.sha256,
            "batch3 canonical SHA drift on {lid}"
        );
        match lid {
            "lp:gram.ni-suru.decide-on"
            | "lp:gram.ni-suru.make-into"
            | "lp:lex.shiru.know"
            | "lp:lex.mottomo.most" => {
                assert!(
                    prov["per_lp_canonical_sha256"].get(lid).is_none(),
                    "batch3 provenance per-LP sha unexpected for promoted {lid}"
                );
            }
            "lp:lex.ten.aspect" => {
                assert_eq!(
                    prov["per_lp_canonical_sha256"][lid],
                    "ecf87b409dc6e94a0b12523b6c586b6bed237c73c4de53d5ce60bbf46b129e9e",
                    "batch3 provenance per-LP sha drift on {lid}"
                );
            }
            _ => {
                let expected_prov_sha = match lid {
                    "lp:disc.nao.supplementary-note" => "5e3653c84214ef55f9f10aea77d406242c8895fd32671aaa0869a62a021b4013",
                    "lp:gram.go-kudasai.honorific-request" => "f93c395d805706543d9b3eb5d1b5e6996a7ab6a4daafe3cc684d90ea23bc610a",
                    "lp:gram.izen.more-basic-problem" => "3d3737717791aa1fef5b0687be307c9f5150f6a9d3d0c2b83f46fb745a86a981",
                    "lp:gram.juju.ageru-yaru" => "4b8f63c97115fad622087ca6819f62949a2ec3f584b1c646c4d58e91e9696da7",
                    "lp:gram.mama-ni.as-one-feels" => "cae8f8e1e506237ea98f5fda1a3add050dc8d1b649f0f33ec4cf142f5e2dd9a8",
                    "lp:gram.mo-ba-mo.on-top-of-that" => "6cf3131549445db9caab2aa2094bad53483fbf5870cbda68ee797b42d7a4329a",
                    "lp:gram.nari-nari.either-suggestion" => "9ef5a8f18a4263566950a0635b5eb34024873339d5469b8adfa0dac87549afb0",
                    "lp:gram.ni.frequency-ratio" => "268710ff0d1275d5f187c3e11d8599fcb60e786bcb46390ed7e8091102c92984",
                    "lp:gram.ni.given-as" => "b1aa4240b9aba690e4905be3b8362657dd9caa56ee15ae6a8eadd4fa61ca04c2",
                    "lp:gram.ni.result-of-change" => "1279b09a3ca78469fa8ee9dc4575965e1c0a2819cb5de5ae3b4a4325ef901bf1",
                    "lp:gram.nikui.hard-to-do" => "e46785c34d3d25446d2351a91687b4db44e4663fef6d22097e182aa657813bb2",
                    "lp:gram.o-kudasai.honorific-request" => "63c40cd2dc572ae2276542c4cef1336e1d8c86385d2601aa607b7f958dbcb6cd",
                    "lp:gram.te-shikata-ga-nai.unbearably" => "163dc2357dbfd9af6bf71b0cef0aeee99aee221d4d22420f4babc1570492148b",
                    "lp:gram.te-yaru.defiant-resolve" => "f6c7ad883cfba62858d532794ea404bdf101c2759403edd09e59c8072d93300f",
                    "lp:gram.yori.comparative" => "85df4ba671dfd5e9678c937f9cd3a1f2b04170e830303ea45cb592ddcd0e672a",
                    "lp:gram.yori.formal-from" => "cd94ce219b6a14f1f00ee4fdf0b6ba93eb12d28c43f6b72c1179714decee1dff",
                    "lp:gram.yori.reference-boundary" => "6f646de3f81bb008ba812012b318378580d997b714a6fbadbc3b8b093a2ed4ff",
                    "lp:lex.aikawarazu.as-ever" => "52647d40a31eacf11c477d411b55d5b376e1381ea518e4d02cf7ec8207ff145b",
                    "lp:lex.dore.which-one" => "702b1ca4cf287299d0538190b7f644fc22f01b1a8d8b7b1825f6535022e5fe38",
                    "lp:lex.jibun-de.by-own-effort" => "ff67c5a987ca462c57e267e1e71ccae4100085269cf159dbb9532568fdc834c1",
                    "lp:lex.jibun-kara.own-initiative" => "5824131abc54f9924c3fa2cae660fa6cb63c90fff299c0c0261ef38ecacab984",
                    "lp:lex.maue.directly-above" => "2dacb96462b0df62318deaca8b31325baa749f91c8e070ec56b423e9e91222cb",
                    "lp:lex.nao.even-more" => "2c1dc664aee9029b1dd6d121ac61a163d7da489daadc2d2529cedb18fe8710bb",
                    "lp:lex.nao.still-continuing" => "2e0febacb0df73aaae710e9f6e55cf27ee64db555f25b0acf6635e8f75d8705b",
                    "lp:lex.ten.aspect" => "ecf87b409dc6e94a0b12523b6c586b6bed237c73c4de53d5ce60bbf46b129e9e",
                    "lp:lex.yaru.do-casual" => "0f5854bb955505d12b14add57434a4d1233ebc14657dd0f05faa2adb0265952c",
                    "lp:morph.na-adj.adverbial-ni" => "e3687499afabd8d468cd34f7294646dcf05a43636750a93e591a66e6612beb19",
                    "lp:morph.volitional.godan" => "afeb2c87614ddbe2c3d3b359edf19b8c05d4661a53b1a6568595fc52a432bc66",
                    "lp:morph.volitional.ichidan" => "2e6a67842b13580ac6460ef5cca6741d2e4475131206fc04bc4b5e805eb04d1c",
                    _ => panic!("missing historical provenance sha for {lid}"),
                };
                assert_eq!(
                    prov["per_lp_canonical_sha256"][lid],
                    expected_prov_sha,
                    "batch3 provenance per-LP sha drift on {lid}"
                );
            }
        }
        let (lp_strings, lp_chars) = count_strings_and_chars(lp);
        assert_eq!(lp_strings, pin.strings, "string count drift on {lid}");
        assert_eq!(lp_chars, pin.chars, "char count drift on {lid}");

        let prereq_json = serde_json::to_string(&lp["prereqs"]).expect("serialize prereqs");
        assert!(
            !prereq_json.contains(OLD_RENYOU),
            "{lid}: prereqs still reference {OLD_RENYOU}"
        );

        for sent in lp["sentences"].as_array().expect("sentences array") {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
            let sup_set: BTreeSet<&str> = sent["support_lps"]
                .as_array()
                .expect("support_lps")
                .iter()
                .map(|r| r["lp"].as_str().expect("support lp"))
                .collect();
            assert!(
                !sup_set.contains(OLD_RENYOU),
                "{sid}: canonical support_lps still references {OLD_RENYOU}"
            );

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

            let mut utterances: Vec<(String, &Value)> = vec![(sid.to_owned(), sent)];
            for (a_idx, alt) in sent["valid_alternatives"]
                .as_array()
                .expect("valid_alternatives")
                .iter()
                .enumerate()
            {
                utterances.push((format!("{sid}#alt{}", a_idx + 1), alt));
            }

            for (uid, obj) in utterances {
                let jp = obj["japanese"].as_str().expect("japanese");
                let chars: Vec<char> = jp.chars().collect();
                let slots = obj["slots"].as_array().expect("slots");
                for (idx, slot) in slots.iter().enumerate() {
                    let text = slot["text"].as_str().expect("slot text");
                    let span_end = usize::try_from(slot["span"][1].as_u64().expect("span end"))
                        .expect("span end fits usize");
                    let tags: Vec<&str> = slot["lps"]
                        .as_array()
                        .expect("slot lps")
                        .iter()
                        .map(|t| t.as_str().expect("tag str"))
                        .collect();
                    for &tag in &tags {
                        if tag == "lp:morph.renyou-stem.godan" {
                            godan_slots += 1;
                        } else if tag == "lp:morph.renyou-stem.ichidan" {
                            ichidan_slots += 1;
                        } else if tag == "lp:exc.gozaru.defective" {
                            gozaru_slots += 1;
                        }
                    }
                    if tags.contains(&OLD_RENYOU) {
                        let next = slots
                            .get(idx + 1)
                            .unwrap_or_else(|| panic!("{uid}: dangling {OLD_RENYOU} on {text}"));
                        let next_start =
                            usize::try_from(next["span"][0].as_u64().expect("next span start"))
                                .expect("next span start fits usize");
                        let next_text = next["text"].as_str().expect("next text");
                        let gap: String = chars[span_end..next_start].iter().collect();
                        assert!(
                            !(gap.is_empty()
                                && ATTACHED_HOSTS.iter().any(|h| next_text.starts_with(h))),
                            "{uid}: false-credit verb stem {text}+{next_text} tagged {OLD_RENYOU}"
                        );
                        assert_eq!(
                            gap, "、",
                            "{uid}: {OLD_RENYOU} on {text} must link clauses with '、'"
                        );
                        kept_renyou.push((uid.clone(), text.to_owned(), next_text.to_owned(), gap));
                    }
                }
            }
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
    assert_eq!(content_sent_ids.len(), 132);
    assert_eq!(honorific_counts.get("kenjougo_ii").copied(), Some(3));
    assert_eq!(honorific_counts.get("sonkeigo").copied(), Some(19));
    assert_eq!(godan_slots, 54);
    assert_eq!(ichidan_slots, 45);
    assert_eq!(gozaru_slots, 1);
    assert_eq!(
        kept_renyou,
        vec![(
            "st:b3.gram.mo-ba-mo.on-top-of-that/delayed_2#alt1".to_owned(),
            "降り".to_owned(),
            "雷".to_owned(),
            "、".to_owned(),
        )]
    );
}
