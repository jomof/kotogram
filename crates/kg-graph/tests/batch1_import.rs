//! Integration tests verifying the Batch 1 disposition manifest, the co-staged
//! P1 v2 support pack, and the staged Batch 1 `kotogram-lp/v1` + verbatim
//! companion content imports.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs`) so zero `Cargo.toml` or
//! `Cargo.lock` edits are required and all checks run cleanly on an offline
//! clone without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{
    AuditTarget, EVIDENCE_BUNDLE_SCHEMA, EditionId as ContractEditionId, EvidenceBundle,
    ExclusionApproval, ExclusionKind, LEGACY_YAML_DENOMINATOR, LetterGrade, LoadedBundle,
    Row1DispositionEvidence, RowStatus, evaluate_evidence_bundles, normalize_sha256, sha256_hex,
};
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, IntroStatus,
    LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, SCHEMA_VERSION, audit_graph_file,
};
use serde::Deserialize;
use serde_json::{Value, json};

const B1_SOURCE_DISPOSITIONS_SHA256: &str =
    "f48b3be3f6c3fc8e965a9b6e067e7dd229861bc47af4e020842eb02b581c7e33";
const B1_SOURCE_CONTENT_SHA256: &str =
    "b384c89dfe3671f21dedd82dc47b0e2e49651003cac74e8b5ce947cd8a7561ce";
const B1_REVIEW_VERDICTS_SHA256: &str =
    "46145e920ed0c60da20d44f09f462dd151073723dcff1b2c9c6fe48a8d3e9266";
const B1_SOURCE_MANIFEST_SHA256: &str =
    "3f4a9fa0a9c75071d8a73736de7b7fa6e8c2440ae67cac7bad87121b1b7d74ad";

const P1_SOURCE_CONTENT_SHA256: &str =
    "bb03a638a03706790b2f5a20cb22efea9152704a843d61d2301027b53a2512b3";
const P1_REVIEW_VERDICTS_SHA256: &str =
    "20626586c58adcbb5b36ed47301af6705a3a3d4d42da2939f57bea54a639ee01";
const P1_REVIEW_REPORT_SHA256: &str =
    "ffae86be8302e4f3c34d70c7b9512dd03bab834f8dfc13750afac9c1e48797b6";
const P1_V3_SOURCE_CONTENT_SHA256: &str =
    "522f205dd41e22959465d560ea43712296348d120ac096e38505e8e4a0153a37";
const P1_V3_REVIEW_VERDICTS_SHA256: &str =
    "d731e06b9a85ceb3e38747e59ff4a896bd00db58b9f47c19658fe5eb28843e96";
const P1_V3_REVIEW_REPORT_SHA256: &str =
    "de8e67d33bef1899c9b74fe09111f610b30df71e1a19bc32851c5f5fbdfaa7bc";

const B1_HELD_FILE: &str = "はあれ (despite existing).yaml";
const B1_HELD_LP_ID: &str = "lp:gram.wa-are.granted-there-is";
const B1_HELD_ALT_TEXT: &str = "目標は一つです";

const B1_PROMOTED_SPLIT_FILE: &str = "Verb[えば] (conditional).yaml";
const B1_EXCLUDED_FILE: &str = "い-Adjective[stem] (stem).yaml";

const MORPH_BRIDGE_GRAPH_REF: &str = "data/staged/morph-bridge/lp-graph.json";
const MORPH_BRIDGE_GRAPH_SHA256: &str =
    "9dffcc5848ee0ae415ac09fbbf9c2779e5f853d1eb2b6833698816140d9227b6";
const MORPH_BRIDGE_SOURCE_CONTENT_SHA256: &str =
    "54d84aec570252f8036d8665e90dee755b52d9561d54bcd2fecaca75c20f4c19";
const MORPH_BRIDGE_REVIEW_VERDICTS_SHA256: &str =
    "dbdc92438e496d939a29b697dd87ee9a887a575ef58f0977a04510a3f0923d3d";
const MORPH_BRIDGE_REVIEW_REPORT_SHA256: &str =
    "05026c209fbc4f1b43e0dcb3857f4d7319a4b000215ff0e0961a975e463d904d";

const EXPECTED_P1_LEARNING_POINTS_SHA256: &str =
    "30f089dfa88542aad1aaab44c37e312565824b5f9da4aa554d2811f1e4a63e47";
const EXPECTED_P1_RULES_SHA256: &str =
    "d02ddbde0d05c7c815fae702dd33745fc7f5b150e9b791186eb979751c7f1d52";

const EXPECTED_P1_PER_LP_SHA256: [(&str, &str); 15] = [
    (
        "lp:lex.tomodachi.friend",
        "c4ed70574975a54b3e3975b767eb1435a754efb2ff0b8d54a97ec0d91a5ff606",
    ),
    (
        "lp:lex.kaeru.go-home",
        "c7a7d4f4cbb73892589823df5694173ad6cc2f9fc5a494996b9101503e9fe63d",
    ),
    (
        "lp:lex.iku.go",
        "23e0ee2a5f176edf11f51c64c203bc7ab429a4b776a70103429c789185d04f4f",
    ),
    (
        "lp:lex.taberu.eat",
        "6ad57ca7c63d1bb9e35ef373f483a2f0e058e2d9a2e0b26ffede4c49be2631a1",
    ),
    (
        "lp:lex.yobu.call",
        "637bcf686823cd5160c35cde0fcfe44cc8c64b97cf252f1e355fed7021ce106a",
    ),
    (
        "lp:lex.morau.receive",
        "709a2aedf9ce67e787213d78d205fac4b1279723d61fa147585b682822f06e33",
    ),
    (
        "lp:morph.polite-nonpast.ichidan",
        "d789a4023b74851d530dc98a871c88db26866a5d164c24388c9ad2a4b95ad338",
    ),
    (
        "lp:morph.plain-past.godan-ku",
        "4264a2dcdf4a995ee6718f68b98b7f90904050351b27d8d627516c11d0647528",
    ),
    (
        "lp:gram.wa.topic",
        "0aeb11171f400448817a58faa98d638cea845c8416adb1fab115a9d6e7c0c718",
    ),
    (
        "lp:gram.ga.subject",
        "43670788ac82e23e42124049ea0daa3c5cb8cf10e76521da942d602bd2921c37",
    ),
    (
        "lp:gram.da.plain-copula",
        "905df29b9e69b244130765f77314d48eedbc957816e40f568326fca88b910120",
    ),
    (
        "lp:gram.de-wa-nai.copula-negative",
        "05eebf5ce54222e6f1eec4abb7be1e75a41a0594c6713d876217ca44ac0b72a0",
    ),
    (
        "lp:gram.te-iru.progressive",
        "ae6b20c646fb67042de1ac6f226405b49d5dd6bfdbcaa3933973f34cd0edb2fa",
    ),
    (
        "lp:gram.te-mo.even-if",
        "47f4a3e5467405f458226486fa7ebede33ea3b38aba1709e448d8be7bbe53203",
    ),
    (
        "lp:gram.to.quotative",
        "a8bbbbe5cfd27ce49a7ee80ac3686b2fbed0149e1286ec61ecb5150ae127990c",
    ),
];

const EXPECTED_B1_LEARNING_POINTS_SHA256: &str =
    "af7c5ec0ffd8ffcec6e7f68fd0cd3ce0ec9ace23816ca3083493a0a84141ab45";
const PRE_MIGRATION_B1_LEARNING_POINTS_SHA256: &str =
    "d7b7e3bea312d61605d163c7560a5c1c9d67bcd51296ceed675cc4b4a3fde9d0";
const EXPECTED_B1_RULES_SHA256: &str =
    "3b2e85cc625dd2119309669ba52ffab9de6b8912ba7e59a85b1540da1fdc69c7";

const EXPECTED_B1_PER_LP_SHA256: [(&str, &str); 28] = [
    (
        "lp:morph.dict.godan",
        "e2db389bfb3bc4b99d9dbc392699e8b057c0db93b5cc28558aafe0a33816b57a",
    ),
    (
        "lp:morph.dict.ichidan",
        "49717291b16e0ace1a9791f6dfda544af12b16634cb750c02b3cfeb2916c40bd",
    ),
    (
        "lp:gram.i-adj.predicate",
        "d67f430bb54f7d91778f3d1d00cf3ce2df49593251662deb29941e1c2809fc9c",
    ),
    (
        "lp:lex.soko.there-by-you",
        "29104d7e2cd8d69b6fd0c8b05501100af5c7987cec05c62f47d7c0e3bed14bd7",
    ),
    (
        "lp:lex.soko.that-point",
        "dc6a06e0fe5f54d951d407d77ddd3cccbdf1115195a5e31098c94a2776373bc2",
    ),
    (
        "lp:morph.conditional-ba.godan",
        "2bf8f07601844098901b4fcdf713dabf521978d94515ec0dd0757426e4dd9252",
    ),
    (
        "lp:morph.conditional-ba.ichidan",
        "f175f86b44bb2a2dae4771bd0bf9d99f5122245cf93878385cb2f75de4254a76",
    ),
    (
        "lp:gram.te-kurete-arigatou.thanks-for-doing",
        "3e86ef07a615326fd0bce57ce70c30ff04afb2ae5f46857e70d9b10955f6a6f4",
    ),
    (
        "lp:morph.i-adj.past-negative",
        "499c0f3f3726d561fd4f38654a8e13433b43785dd3f1402e91583381651f0e8c",
    ),
    (
        "lp:gram.sou-da.hearsay",
        "110a17e9e35fc2088d02129f4596dd502f0892f317c4e241715480139652834c",
    ),
    (
        "lp:gram.sou-da.appearance",
        "cbc98d9fff507143360adce1ce21f18571946ffad1866a73697888834019eac4",
    ),
    (
        "lp:lex.jibun.oneself",
        "d90533ffee6b9be21590fb95701cfd0d18ca775fc19fe875e0b071a4661c2b9b",
    ),
    (
        "lp:lex.nikumu.hate",
        "05c0c66a344d83b649682adf588c630af2370658c4e090b051bf1426a2842477",
    ),
    (
        "lp:lex.ari.acceptable-option",
        "4140793723bf4d1b24668e7e8ea5a7603a233ac56181fec824785c9444fc64ea",
    ),
    (
        "lp:gram.ari.listed-available",
        "03dedeb6aafd2984f98c59f41b0c1c74578cf722b3b7b4c7ce784a8c9c9c9597",
    ),
    (
        "lp:lex.kizukai.consideration",
        "e45ca1a7dbbca827db0009f86536b88408c1e84c21dc906f69bca54c6e050a5d",
    ),
    (
        "lp:lex.haimen.rear-face",
        "73554ddcf2537904b610d9c748877b3da090d66b24f84feaa528b018986b795e",
    ),
    (
        "lp:lex.nazeka.for-some-reason",
        "2a691c245cb6cc4107c0e1aa938fa0426191e25929287593f044927357ff6c21",
    ),
    (
        "lp:gram.toka-de.reported-vague-reason",
        "c201aeebcae72442d0fa185684735e3de63100f6257c1846145eb29ad2bc20a5",
    ),
    (
        "lp:gram.mono-de-wa-nai.social-norm",
        "fc77996a167d6ae39f8602c3945b63d08f59dd94cab9bad731bc132e2d015a60",
    ),
    (
        "lp:gram.mono-de-wa-nai.not-that-easy",
        "9fea5a5dab9dfef7186b8dc91e39e1652f97b181b70e6b7d831298b71d1be959",
    ),
    (
        "lp:gram.ta-mono-de-wa-nai.unfit-to",
        "b8e4b2e08cd22ca4553e5aadc0ad73057cb7428f9d377dd42a9ab376b6a6fd54",
    ),
    (
        "lp:lex.yuusen.priority",
        "580613e92c5a861f8caaa212795498b824dcc04ec898ba5c70fa59d1565f69c6",
    ),
    (
        "lp:lex.ittai-zentai.what-on-earth",
        "9696d3bcbed1d2401f7795e8be362b434ae19456deebb3a06519dd71f8b07006",
    ),
    (
        "lp:gram.no-kiwami.height-of",
        "0fa847a3d9ef5225641fa4b5870854187455371d3543289ab8d4ee4449ac3c6d",
    ),
    (
        "lp:gram.de-nakute-nan-darou.what-else-but",
        "2235063d583d1d6b367204be35c9b16099157c0e4f59d9feba3ac73af0ab2f81",
    ),
    (
        "lp:lex.yuiitsu.sole",
        "1b47f7da01cfd31fa0e32e61e5ab42fa0934d238a6de5d87a5d053261aed1e19",
    ),
    (
        "lp:gram.wo-mune-to-suru.guiding-principle",
        "05734af8dd9f3844b13e30f46ed7039f398feff6b42f3aa67bdf05cb0d6c653c",
    ),
];

#[derive(Debug, Deserialize)]
struct Batch1Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch1Provenance,
    summary: Batch1Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch1Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch1Provenance {
    author_ids: Vec<String>,
    reviewer_id: String,
    reviewer_is_human_native_jp: bool,
    reviewer_is_blind_to_keys: bool,
    review_verdicts_sha256: String,
    source_dispositions_sha256: String,
    source_content_sha256: String,
    source_manifest_sha256: String,
    p1_support_pack_sha256: String,
    p1_review_verdicts_sha256: String,
    p1_review_report_sha256: String,
    legacy_prose_copied: bool,
}

#[derive(Debug, Deserialize)]
struct Batch1Summary {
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
struct Batch1Entry {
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
    #[serde(default)]
    staged_target_refs: Vec<StagedTargetRef>,
    covered_by_files: Vec<String>,
    exclusion_approval: Option<ExclusionApproval>,
    descendant_lp_verdicts: BTreeMap<String, String>,
    author_ids: Vec<String>,
    reviewer_id: String,
    review_verdicts_sha256: String,
    source_rights_notes: SourceRightsNotes,
    merge_locks: Vec<MergeLock>,
}

#[derive(Debug, Deserialize)]
struct StagedTargetRef {
    lp_id: String,
    graph_ref: String,
    graph_sha256: String,
    source_content_sha256: String,
    review_verdict: String,
    reviewer_id: String,
    review_verdicts_sha256: String,
    review_report_sha256: String,
    prompt_ids: Vec<String>,
    canonical_ba_prompt_id: String,
    formerly_owed: bool,
}

#[derive(Debug, Deserialize)]
struct MergeMetadata {
    target_lp: String,
    target_pack_sha256: String,
    target_sentences: Vec<String>,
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

#[derive(Debug, Deserialize)]
struct MinimalManifest {
    files: Vec<MinimalFileEntry>,
}

#[derive(Debug, Deserialize)]
struct MinimalFileEntry {
    file: String,
    rel_path: String,
    sha256: String,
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
        Some(&Value::Null),
        "{}: edition_digest must be explicit null while unratified",
        path.display()
    );
    top.remove("edition_digest");
    let roundtrip_val = serde_json::to_value(&graph).expect("serialize LpGraph");
    assert_eq!(
        raw_val,
        roundtrip_val,
        "{}: must strictly match canonical LpGraph fields",
        path.display()
    );
    graph
}

fn load_batch1_dispositions(root: &Path) -> (String, Batch1Manifest) {
    let path = root.join("data/dispositions/batch1.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch1Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

#[test]
fn batch1_dispositions_manifest_invariants_and_zero_overlap_with_batch0() {
    let root = repo_root();
    let (raw, manifest) = load_batch1_dispositions(&root);
    assert_no_local_paths(&raw, "batch1.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch1");
    assert_eq!(manifest.edition, "unratified");
    assert!(!manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b2", "curator-b1-fix"]);
    assert_eq!(prov.reviewer_id, "review-b1-fixes");
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B1_REVIEW_VERDICTS_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B1_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B1_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B1_SOURCE_MANIFEST_SHA256);
    assert_eq!(prov.p1_support_pack_sha256, P1_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.p1_review_verdicts_sha256, P1_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.p1_review_report_sha256, P1_REVIEW_REPORT_SHA256);

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 24);
    assert_eq!(sum.quarantined, 1);
    assert_eq!(sum.excluded_approved, 1);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR - 1);
    assert_eq!(
        sum.required_import_total + sum.excluded_approved,
        LEGACY_YAML_DENOMINATOR
    );
    assert_eq!(sum.strict_imported_complete, 0);
    assert_eq!(sum.split_sources_total, 6);
    assert_eq!(sum.split_sources_complete, 0);
    assert_eq!(sum.accepted_lp_count, 28);
    assert_eq!(sum.staged_lp_count, 28);
    assert_eq!(sum.review_accepted_lp_count, 28);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 1);
    assert_eq!(sum.accepted_sentence_count, 112);
    assert_eq!(sum.review_accepted_sentence_count, 115);

    assert_eq!(manifest.exclusions.len(), 1);
    let excl = &manifest.exclusions[0];
    assert_eq!(excl.file, format!("prior/data/grammar/{B1_EXCLUDED_FILE}"));
    assert_eq!(excl.classification, ExclusionKind::Redundant);
    assert!(!excl.reason.trim().is_empty());
    assert_eq!(excl.approved_by, "review-b1-fixes");

    assert_eq!(manifest.files.len(), 25);

    let mut seen_files = BTreeSet::new();
    let mut seen_rel_paths = BTreeSet::new();
    let mut seen_shas = BTreeSet::new();
    let mut accepted = 0_u64;
    let mut quarantined = 0_u64;
    let mut imported_acc = 0_u64;
    let mut split_acc = 0_u64;
    let mut merged_acc = 0_u64;
    let mut excluded_acc = 0_u64;
    let mut total_locks = 0_usize;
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
        assert_eq!(entry.author_ids, vec!["curator-b2", "curator-b1-fix"]);
        assert_eq!(entry.reviewer_id, "review-b1-fixes");
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.review_verdicts_sha256, B1_REVIEW_VERDICTS_SHA256);
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert_eq!(entry.disposition_verdict, "accept");

        match entry.status.as_str() {
            "accepted" => {
                accepted += 1;
                assert!(entry.ready_for_publish_batch_strict);
                assert!(entry.quarantine_reason.is_none());
                assert!(entry.owed_descendant_lp_ids.is_empty());
                assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));
            }
            "quarantined" => {
                quarantined += 1;
                assert!(!entry.ready_for_publish_batch_strict);
                assert!(entry.quarantine_reason.is_some());
                quarantined_files.insert(entry.file.as_str());
            }
            other => panic!("unexpected status {other:?} on {}", entry.file),
        }

        match entry.disposition.as_str() {
            "imported" => {
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                if entry.status == "accepted" {
                    imported_acc += 1;
                } else {
                    assert_eq!(entry.file, B1_HELD_FILE);
                    assert!(
                        entry
                            .quarantine_reason
                            .as_deref()
                            .is_some_and(|r| r.contains("human_native_check"))
                    );
                    assert_eq!(entry.descendant_lp_ids, vec![B1_HELD_LP_ID]);
                    assert_eq!(
                        entry
                            .descendant_lp_verdicts
                            .get(B1_HELD_LP_ID)
                            .map(String::as_str),
                        Some("hold")
                    );
                }
            }
            "split_imported" => {
                assert!(entry.descendant_lp_ids.len() >= 2, "{}", entry.file);
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                split_acc += 1;
                if entry.file == B1_PROMOTED_SPLIT_FILE {
                    assert_eq!(
                        entry.descendant_lp_ids,
                        vec![
                            "lp:morph.conditional-ba.godan",
                            "lp:morph.conditional-ba.ichidan"
                        ]
                    );
                    assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));
                    assert!(entry.owed_descendant_lp_ids.is_empty());
                    assert_eq!(entry.staged_target_refs.len(), 2);
                    let target_ids: Vec<&str> = entry
                        .staged_target_refs
                        .iter()
                        .map(|r| r.lp_id.as_str())
                        .collect();
                    assert_eq!(
                        target_ids,
                        vec!["lp:morph.irreg-suru.core", "lp:morph.irreg-kuru.core"]
                    );
                    for tref in &entry.staged_target_refs {
                        assert_eq!(tref.graph_ref, MORPH_BRIDGE_GRAPH_REF);
                        assert_eq!(tref.graph_sha256, MORPH_BRIDGE_GRAPH_SHA256);
                        assert_eq!(
                            tref.source_content_sha256,
                            MORPH_BRIDGE_SOURCE_CONTENT_SHA256
                        );
                        assert_eq!(tref.review_verdict, "accept");
                        assert_eq!(tref.reviewer_id, "review-morph-a-fixes");
                        assert_eq!(
                            tref.review_verdicts_sha256,
                            MORPH_BRIDGE_REVIEW_VERDICTS_SHA256
                        );
                        assert_eq!(tref.review_report_sha256, MORPH_BRIDGE_REVIEW_REPORT_SHA256);
                        assert_eq!(tref.prompt_ids.len(), 5);
                        assert!(tref.prompt_ids.contains(&tref.canonical_ba_prompt_id));
                        assert!(tref.formerly_owed);
                    }
                    assert_eq!(entry.merge_locks.len(), 1);
                    assert_eq!(entry.merge_locks[0].batch, 14);
                    assert_eq!(
                        entry.merge_locks[0].file,
                        "ば (conditional, if A then B).yaml"
                    );
                } else {
                    assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
                }
            }
            "merged_into" => {
                assert_eq!(entry.status, "accepted");
                assert!(entry.descendant_lp_ids.is_empty());
                assert_eq!(
                    entry.merged_into_graph_ref.as_deref(),
                    Some("data/staged/p1/lp-graph.json")
                );
                let target_lp = entry.merged_into_lp_id.as_deref().expect("target_lp");
                let merge = entry.merge.as_ref().expect("merge metadata");
                assert_eq!(merge.target_lp, target_lp);
                assert_eq!(merge.target_pack_sha256, P1_SOURCE_CONTENT_SHA256);
                assert_eq!(merge.target_sentences.len(), 4);
                merged_acc += 1;
            }
            "excluded_redundant" => {
                assert_eq!(entry.status, "accepted");
                assert_eq!(entry.file, B1_EXCLUDED_FILE);
                assert!(entry.descendant_lp_ids.is_empty());
                assert_eq!(entry.covered_by_files.len(), 11);
                assert_eq!(entry.exclusion_approval.as_ref(), Some(excl));
                excluded_acc += 1;
            }
            other => panic!("unexpected disposition {other:?} on {}", entry.file),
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
    assert_eq!(imported_acc, 15);
    assert_eq!(split_acc, 6);
    assert_eq!(merged_acc, 2);
    assert_eq!(excluded_acc, 1);
    assert_eq!(total_locks, 9);
    assert_eq!(quarantined_files, BTreeSet::from([B1_HELD_FILE]));

    // Verify 0 overlap with Batch 0 in filename, rel_path, or SHA-256.
    let b0_raw =
        fs::read_to_string(root.join("data/dispositions/batch0.json")).expect("read batch0.json");
    let b0: MinimalManifest = serde_json::from_str(&b0_raw).expect("parse batch0.json");
    for b0_entry in &b0.files {
        assert!(!seen_files.contains(b0_entry.file.as_str()));
        assert!(!seen_rel_paths.contains(b0_entry.rel_path.as_str()));
        assert!(!seen_shas.contains(b0_entry.sha256.as_str()));
    }
}

#[test]
fn batch1_row1_evidence_evaluates_honestly_with_exclusion() {
    let root = repo_root();
    let (raw, manifest) = load_batch1_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let make_snapshot = |required_import_total: u64| {
        let row1 = Row1DispositionEvidence {
            denominator: Some(sum.denominator),
            audited_dispositions: sum.audited_dispositions,
            strict_imported_complete: sum.strict_imported_complete,
            required_import_total,
            quarantined: sum.quarantined,
            excluded_approved: sum.excluded_approved,
            split_sources_complete: sum.split_sources_complete,
            split_sources_total: sum.split_sources_total,
            manifest_ref: "data/dispositions/batch1.json".to_owned(),
            manifest_sha256: Some(manifest_sha.clone()),
            evidence_uri: Some("data/dispositions/batch1.json".to_owned()),
            artifact_sha256: Some(manifest_sha.clone()),
            exclusions: manifest.exclusions.clone(),
            author_ids: manifest.provenance.author_ids.clone(),
        };

        let target = AuditTarget {
            captured_at: "2026-12-27T07:50:00Z".to_owned(),
            git_commit: "test-head".to_owned(),
            content_edition: ContractEditionId::unratified(),
            edition_digest: None,
            corpus_snapshot_digest: None,
        };

        let bundle = EvidenceBundle {
            schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
            bundle_id: Some("batch1-row1-test".to_owned()),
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
            source: "memory://batch1-row1-test.json".to_owned(),
            raw_sha256: sha256_hex(&bundle_bytes),
            bundle,
        };

        evaluate_evidence_bundles(&target, &[loaded], &[], |_source, uri| {
            let bytes = fs::read(root.join(uri)).map_err(|e| e.to_string())?;
            Ok(sha256_hex(&bytes))
        })
        .expect("evaluate_evidence_bundles should succeed")
    };

    let snap = make_snapshot(sum.required_import_total);
    let r1 = &snap.rows[0];
    assert_eq!(r1.id, 1);
    assert_eq!(r1.status, RowStatus::Measured);
    assert!(!r1.stale);
    assert!(r1.failed_checks.is_empty(), "{:?}", r1.failed_checks);
    assert_eq!(r1.numerator, Some(24));
    assert_eq!(r1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(r1.strict_imported, Some(0));
    assert_eq!(r1.quarantined, Some(1));
    assert_eq!(r1.excluded_approved, Some(1));
    // floor(350 * 24 / 1374) = floor(8400 / 1374) = 6 centipoints = 0.06 pts.
    assert!((r1.earned_points - 0.06).abs() < 1e-12);
    assert_eq!(snap.letter_grade, LetterGrade::F);
    assert!(
        snap.active_caps
            .iter()
            .any(|c| c.cap == 89 && c.reason == "content_edition_unratified")
    );

    // Passing 1374 with excluded_approved=1 fails validate_row1's invariant.
    let invalid = make_snapshot(LEGACY_YAML_DENOMINATOR);
    assert!(
        invalid.rows[0]
            .failed_checks
            .iter()
            .any(|c| c.contains("row1_required_plus_excluded_exceeds_denominator")),
        "{:?}",
        invalid.rows[0].failed_checks
    );
}

#[test]
fn p1_staged_graph_and_content_are_valid_and_verbatim() {
    let root = repo_root();
    let graph_path = root.join("data/staged/p1/lp-graph.json");
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "unratified");
    assert!(graph.edition_digest.is_none());
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 15);
    assert_eq!(graph.prompts.len(), 60);

    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "unratified");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Draft, "{lid}");
        assert!(node.intro_spec.reviewer_id.is_none(), "{lid}");
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/p1/content.json#{lid}#explanation").as_str()),
            "{lid}"
        );
        assert_eq!(node.lineage.origin, LineageOrigin::Created, "{lid}");
        assert!(node.lineage.parents.is_empty(), "{lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{lid}");
        assert!(node.source_provenance.is_none(), "{lid}");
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

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file should succeed for p1");
    assert!(!report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.report.summary.total_lps, 15);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "p1");

    let content_raw =
        fs::read_to_string(root.join("data/staged/p1/content.json")).expect("read p1 content.json");
    assert_no_local_paths(&content_raw, "p1 content.json");

    let doc: Value = serde_json::from_str(&content_raw).expect("parse p1 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-curator-support-pack/v1");
    assert_eq!(doc["batch"], "p1");
    assert_eq!(doc["edition"], "unratified");
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["quarantined_lps"].as_array().unwrap().len(), 0);
    assert_eq!(doc["provenance"]["prose_characters_edited"], 0);
    assert_eq!(
        doc["provenance"]["source_content_sha256"],
        P1_V3_SOURCE_CONTENT_SHA256
    );
    assert_eq!(
        doc["provenance"]["review_verdicts_sha256"],
        P1_V3_REVIEW_VERDICTS_SHA256
    );
    assert_eq!(
        doc["provenance"]["review_report_sha256"],
        P1_V3_REVIEW_REPORT_SHA256
    );
    assert_eq!(
        doc["provenance"]["prior_v2_staged_sha256"]["source_content_sha256"],
        P1_SOURCE_CONTENT_SHA256
    );
    assert_eq!(
        doc["provenance"]["prior_v2_staged_sha256"]["review_verdicts_sha256"],
        P1_REVIEW_VERDICTS_SHA256
    );
    assert_eq!(
        doc["provenance"]["prior_v2_staged_sha256"]["review_report_sha256"],
        P1_REVIEW_REPORT_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).unwrap()),
        EXPECTED_P1_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["learning_points"]).unwrap()),
        EXPECTED_P1_LEARNING_POINTS_SHA256
    );

    let lps = doc["learning_points"].as_array().unwrap();
    assert_eq!(lps.len(), EXPECTED_P1_PER_LP_SHA256.len());
    let (str_count, char_count) = count_strings_and_chars(&doc["learning_points"]);
    assert_eq!(str_count, 6114);
    assert_eq!(char_count, 85196);

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    for (lp, (expected_id, expected_sha)) in lps.iter().zip(EXPECTED_P1_PER_LP_SHA256) {
        let lid = lp["id"].as_str().unwrap();
        assert_eq!(lid, expected_id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).unwrap()),
            expected_sha,
            "p1 drift on {lid}"
        );
        for sent in lp["sentences"].as_array().unwrap() {
            assert!(content_sent_ids.insert(PromptId::from(sent["id"].as_str().unwrap())));
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
}

#[test]
fn batch1_lp_graph_audits_cleanly_and_resolves_p1_merges() {
    let root = repo_root();
    let (_, manifest) = load_batch1_dispositions(&root);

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
    assert_eq!(expected_lp_origin.len(), 28);

    let graph_path = root.join("data/staged/batch1/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read batch1 lp-graph.json");
    assert!(!raw.contains(B1_HELD_LP_ID), "held LP leaked into graph");
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "unratified");
    assert!(graph.edition_digest.is_none());
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 28);
    assert_eq!(graph.prompts.len(), 112);
    assert!(
        graph
            .nodes
            .contains_key(&LpId::from("lp:morph.conditional-ba.godan")),
        "promoted conditional-ba.godan missing from graph"
    );
    assert!(
        graph
            .nodes
            .contains_key(&LpId::from("lp:morph.conditional-ba.ichidan")),
        "promoted conditional-ba.ichidan missing from graph"
    );

    for (lid, node) in &graph.nodes {
        let (expected_sha, expected_disp) = expected_lp_origin
            .get(lid.as_str())
            .unwrap_or_else(|| panic!("unexpected node {lid}"));
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "unratified");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Draft, "{lid}");
        assert!(node.intro_spec.reviewer_id.is_none(), "{lid}");
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch1/content.json#{lid}#intro").as_str()),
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
        let sp = node.source_provenance.as_ref().expect("source_provenance");
        assert_eq!(&sp.legacy_sha256, expected_sha, "{lid}");
        assert_eq!(&sp.disposition, expected_disp, "{lid}");
        assert_eq!(sp.data_card_ref, "data/dispositions/batch1.json", "{lid}");
        assert!(
            !node
                .to_contract_ref(graph.fixture_origin, None)
                .unwrap()
                .rubric_points_eligible
        );
    }

    let sou_da = graph
        .nodes
        .get(&LpId::from("lp:gram.sou-da.appearance"))
        .expect("sou-da.appearance node");
    let sou_da_prereqs: Vec<Vec<&str>> = sou_da
        .prereqs
        .iter()
        .map(|b| b.required.iter().map(LpId::as_str).collect())
        .collect();
    assert_eq!(
        sou_da_prereqs,
        vec![
            vec!["lp:gram.i-adj.predicate"],
            vec!["lp:morph.renyou.stem.godan"],
            vec!["lp:morph.renyou.stem.ichidan"],
        ]
    );
    assert_eq!(graph.external_scaffolds.len(), 371);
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
        vec!["st:b1.gram.no-kiwami.height-of/delayed_2"]
    );

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file should succeed for batch1");
    assert!(!report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.report.summary.total_lps, 28);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "batch1");

    // Verify promoted Verb[えば] staged_target_refs resolve inside morph-bridge.
    let mb_path = root.join(MORPH_BRIDGE_GRAPH_REF);
    let mb_bytes = fs::read(&mb_path).expect("read morph-bridge lp-graph.json");
    assert_eq!(sha256_hex(&mb_bytes), MORPH_BRIDGE_GRAPH_SHA256);
    let mb_graph = load_and_roundtrip_graph(&mb_path);
    let eba_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B1_PROMOTED_SPLIT_FILE)
        .expect("Verb[えば] entry");
    for tref in &eba_entry.staged_target_refs {
        assert!(
            mb_graph
                .nodes
                .contains_key(&LpId::from(tref.lp_id.as_str())),
            "missing morph-bridge target LP {}",
            tref.lp_id
        );
        for pid in &tref.prompt_ids {
            assert!(
                mb_graph.prompts.contains_key(&PromptId::from(pid.as_str())),
                "missing morph-bridge prompt {pid}"
            );
        }
    }

    // Verify both merged_into targets and their 4 sentences resolve inside P1 staged graph.
    let p1_graph = load_and_roundtrip_graph(&root.join("data/staged/p1/lp-graph.json"));
    let mut resolved_targets = BTreeSet::new();
    for entry in &manifest.files {
        if entry.disposition == "merged_into" {
            let tid = entry.merged_into_lp_id.as_deref().unwrap();
            assert!(
                p1_graph.nodes.contains_key(&LpId::from(tid)),
                "missing P1 merge target {tid}"
            );
            for sid in &entry.merge.as_ref().unwrap().target_sentences {
                assert!(
                    p1_graph.prompts.contains_key(&PromptId::from(sid.as_str())),
                    "missing P1 merge target sentence {sid}"
                );
            }
            resolved_targets.insert(tid);
        }
    }
    assert_eq!(
        resolved_targets,
        BTreeSet::from([
            "lp:gram.da.plain-copula",
            "lp:gram.de-wa-nai.copula-negative"
        ])
    );

    // Verify 0 LP ID overlap across batch0, batch1, and p1 staged graphs.
    let b0_graph = load_and_roundtrip_graph(&root.join("data/staged/batch0/lp-graph.json"));
    for lid in graph.nodes.keys() {
        assert!(!b0_graph.nodes.contains_key(lid), "b0/b1 overlap: {lid}");
        assert!(!p1_graph.nodes.contains_key(lid), "b1/p1 overlap: {lid}");
    }
    for lid in p1_graph.nodes.keys() {
        assert!(!b0_graph.nodes.contains_key(lid), "b0/p1 overlap: {lid}");
    }
}

#[test]
fn batch1_staged_content_matches_pinned_verbatim_opus_digests() {
    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch1/content.json"))
        .expect("read batch1 content.json");
    assert_no_local_paths(&content_raw, "batch1 content.json");
    assert!(
        !content_raw.contains(B1_HELD_ALT_TEXT),
        "held alt text leaked"
    );

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch1 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch1-content/v2");
    assert_eq!(doc["batch"], "batch1");
    assert_eq!(doc["edition"], "unratified");
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_28_of_29"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([B1_HELD_LP_ID]));
    assert_eq!(doc["excluded_quarantined_file_lp_ids"], json!([]));
    assert_eq!(doc["quarantined_file_lps"], json!([]));

    let mut without_excl = doc.clone();
    without_excl
        .as_object_mut()
        .unwrap()
        .remove("excluded_held_lp_ids");
    assert!(
        !serde_json::to_string(&without_excl)
            .unwrap()
            .contains(B1_HELD_LP_ID),
        "held LP leaked outside excluded_held_lp_ids"
    );

    let prov = &doc["provenance"];
    assert_eq!(prov["source_content_sha256"], B1_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B1_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B1_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 28);
    assert_eq!(prov["sentences_count"], 112);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        EXPECTED_B1_LEARNING_POINTS_SHA256
    );
    let mig = &prov["renyou_stem_migration"];
    assert_eq!(mig["mechanical_lp_id_only"], true);
    assert_eq!(mig["prose_characters_edited"], 0);
    assert_eq!(mig["rules_preserved_verbatim"], true);
    assert_eq!(mig["id_crosswalk_preserved_verbatim"], true);
    assert_eq!(
        mig["pre_migration_learning_points_canonical_sha256"],
        PRE_MIGRATION_B1_LEARNING_POINTS_SHA256
    );
    assert_eq!(mig["counts"]["migrated_slots"], 58);
    assert_eq!(mig["counts"]["retag_godan"], 29);
    assert_eq!(mig["counts"]["retag_ichidan"], 17);
    assert_eq!(mig["counts"]["drop_irregular"], 12);
    assert_eq!(mig["counts"]["kept_renyou_conjunctive"], 2);
    assert_eq!(mig["counts"]["prereqs_edits"], 1);

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).unwrap()),
        EXPECTED_B1_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["learning_points"]).unwrap()),
        EXPECTED_B1_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&doc["learning_points"]);
    assert_eq!(str_count, 18417);
    assert_eq!(char_count, 237961);

    let lps = doc["learning_points"].as_array().unwrap();
    assert_eq!(lps.len(), EXPECTED_B1_PER_LP_SHA256.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch1/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (lp, (expected_id, expected_sha)) in lps.iter().zip(EXPECTED_B1_PER_LP_SHA256) {
        let lid = lp["id"].as_str().unwrap();
        assert_eq!(lid, expected_id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).unwrap()),
            expected_sha,
            "batch1 drift on {lid}"
        );
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_sha,
            "batch1 provenance per-LP sha drift on {lid}"
        );
        for sent in lp["sentences"].as_array().unwrap() {
            assert!(content_sent_ids.insert(PromptId::from(sent["id"].as_str().unwrap())));
            if let Some(h) = sent["register"]["honorific"].as_str()
                && h != "none"
            {
                *honorific_counts.entry(h.to_owned()).or_insert(0) += 1;
            }
            for alt in sent["valid_alternatives"].as_array().unwrap() {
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
    assert_eq!(honorific_counts.get("kenjougo_ii").copied(), Some(3));
    assert_eq!(honorific_counts.get("sonkeigo").copied(), Some(2));
}
