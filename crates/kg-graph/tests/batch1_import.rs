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
    "dbbb4da0a05e421bddb477f5b5e344e1f52d9fa7c3d7428b75ab473ac108f745";
const MORPH_BRIDGE_SOURCE_CONTENT_SHA256: &str =
    "54d84aec570252f8036d8665e90dee755b52d9561d54bcd2fecaca75c20f4c19";
const MORPH_BRIDGE_REVIEW_VERDICTS_SHA256: &str =
    "dbdc92438e496d939a29b697dd87ee9a887a575ef58f0977a04510a3f0923d3d";
const MORPH_BRIDGE_REVIEW_REPORT_SHA256: &str =
    "05026c209fbc4f1b43e0dcb3857f4d7319a4b000215ff0e0961a975e463d904d";

const EXPECTED_P1_LEARNING_POINTS_SHA256: &str =
    "2f9ccb80d26d067e777eb4cf7fdf7df1c5a21590cc242becb6a38ddd321c55ea";
const EXPECTED_P1_RULES_SHA256: &str =
    "d02ddbde0d05c7c815fae702dd33745fc7f5b150e9b791186eb979751c7f1d52";

const EXPECTED_P1_PER_LP_SHA256: [(&str, &str); 15] = [
    (
        "lp:lex.tomodachi.friend",
        "ce2708412e2f7fa6e34fb09b8b3e8849a1409321846f89a59cb9141607e15f9f",
    ),
    (
        "lp:lex.kaeru.go-home",
        "00d1fa51f53342317941c7066479ff6997c3d081c6239afbbd52463ac4cd660b",
    ),
    (
        "lp:lex.iku.go",
        "ffa93a48110eb3c1128c94307509b9ee1fd3d6c154a532c384b8d206615d2ae9",
    ),
    (
        "lp:lex.taberu.eat",
        "a956be9c27a7316a6e95733a7c1f7f43fd79e261a51abc1fe08527fbbce00ef2",
    ),
    (
        "lp:lex.yobu.call",
        "c5f19da9c56dfcc651594a8b0870752306a6276b2a9bf39b9b162275270ab211",
    ),
    (
        "lp:lex.morau.receive",
        "2ccf5a16e28579d8a3ff941c203066f51091d0618b83680cf850530e4e4dedbc",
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
        "b0185f781c594b584e09a8424a1356e3d12fe51f1ff68a90985251a5ca9107cd",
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
        "d72ddfebd460d07e3c51f83d8d708b0b1eeca473b68bd95133529ad50fb03a48",
    ),
    (
        "lp:gram.te-iru.progressive",
        "a96f61bfd94598250b472db023a0143b459dc45afc5f63013a0a61ce3149b613",
    ),
    (
        "lp:gram.te-mo.even-if",
        "9eaf9602d8caa8b18971a52a611402c7b22ba01c65de9cbbe89f27eb3b04c8a1",
    ),
    (
        "lp:gram.to.quotative",
        "64b37dca1e19bdee8827a9afc7da14d735f2f5c39aacf2f54b87ab9a01483da6",
    ),
];

const EXPECTED_B1_LEARNING_POINTS_SHA256: &str =
    "ef4dbc03198962d6a3762b14152d5148e7753ab7a2051d2c38fb74f1f7e82633";
const PRE_MIGRATION_B1_LEARNING_POINTS_SHA256: &str =
    "d7b7e3bea312d61605d163c7560a5c1c9d67bcd51296ceed675cc4b4a3fde9d0";
const EXPECTED_B1_RULES_SHA256: &str =
    "3b2e85cc625dd2119309669ba52ffab9de6b8912ba7e59a85b1540da1fdc69c7";

const EXPECTED_B1_PER_LP_SHA256: [(&str, &str); 28] = [
    (
        "lp:morph.dict.godan",
        "de87c05d96778edb6d956f75b5fd7283809ab3710f5aad4cacb6863b8159fa30",
    ),
    (
        "lp:morph.dict.ichidan",
        "e3d226e911f5b34bb81a9e1a4b1e7ed1a31aa2999e61105888da50dc1bca950f",
    ),
    (
        "lp:gram.i-adj.predicate",
        "d67f430bb54f7d91778f3d1d00cf3ce2df49593251662deb29941e1c2809fc9c",
    ),
    (
        "lp:lex.soko.there-by-you",
        "78f3ac37cb9470ebf9d8fabfad0ffb7e505fde768b6331c83fed4f468c5cd4ad",
    ),
    (
        "lp:lex.soko.that-point",
        "c0efbb454475517b001d71c408ffc8fddbbd9122c7285badb457747d564ce663",
    ),
    (
        "lp:morph.conditional-ba.godan",
        "2c4ea4314e982173a4b7e515941e91f8f173902246301b58ed1f64b9319801f6",
    ),
    (
        "lp:morph.conditional-ba.ichidan",
        "39031d62b5772980e58ef8d3ab99fd5128b8029cc160b1a4a5ec6494f5f39667",
    ),
    (
        "lp:gram.te-kurete-arigatou.thanks-for-doing",
        "866dbcc4659818b6fafd5b907bdaead19d1bd69d4b9ff50ec51ca43ad5c3b726",
    ),
    (
        "lp:morph.i-adj.past-negative",
        "499c0f3f3726d561fd4f38654a8e13433b43785dd3f1402e91583381651f0e8c",
    ),
    (
        "lp:gram.sou-da.hearsay",
        "9c1a23350115d10e4445204e319ee5fa25d71ad57ef908c369ca4e08429ce95f",
    ),
    (
        "lp:gram.sou-da.appearance",
        "61a52260dfad3c316c7843913b528e3f75c8c1a4a5166837e037d358cb3e3566",
    ),
    (
        "lp:lex.jibun.oneself",
        "1beb194aaac99d7ad9797c512d36b6c10eb5c14f8ddd4347484f108ac624714a",
    ),
    (
        "lp:lex.nikumu.hate",
        "de135a418ca03efdf1c8d551d1c4a04a2f9709dbc1fdb4f92dea9406b4c4ca61",
    ),
    (
        "lp:lex.ari.acceptable-option",
        "d690b50ed592511c8ac4890b54fccc9f034bd9218b8a3a1de09c5b13b59e63ea",
    ),
    (
        "lp:gram.ari.listed-available",
        "d937d19ae514262d230c29a89fe96e35a7b37254c9d3a1041faddfe4a19e6aa5",
    ),
    (
        "lp:lex.kizukai.consideration",
        "6cac1e76a5c04067ce0f76b1ede8efcafe92cda35cfc29fbe5052dd5c5ab4bf4",
    ),
    (
        "lp:lex.haimen.rear-face",
        "d12893d53f973756293dbfab06c9e8846ea430bbbb5d69e3b4c090a5a8c2d32d",
    ),
    (
        "lp:lex.nazeka.for-some-reason",
        "a7042482ab353c774e9c52c347881d0e55f0a2f8d0b2308efc1abd3b91a36969",
    ),
    (
        "lp:gram.toka-de.reported-vague-reason",
        "5badfbc302fbe4a909a84506e384d44a8effb0e0fefd07f55ceb3f9663405685",
    ),
    (
        "lp:gram.mono-de-wa-nai.social-norm",
        "aea2ff6c46f24a59f14b15c82a2e41de00df07e7f9c50bdccf25a1323c492fbf",
    ),
    (
        "lp:gram.mono-de-wa-nai.not-that-easy",
        "7c715168b8d28564823de73085897945b15e9db6672368a18e7f7d127240790f",
    ),
    (
        "lp:gram.ta-mono-de-wa-nai.unfit-to",
        "80604087634bbd1bb160be06a762bd9bc97a1d51d642bcc39bd0023878e7d214",
    ),
    (
        "lp:lex.yuusen.priority",
        "1addf8711fb8d0813756f4bb6a774097d895d88153ff2928963b65ff4eccf19d",
    ),
    (
        "lp:lex.ittai-zentai.what-on-earth",
        "b72d61c05b1a896e86a208e45445c7cdf36d1d82a3e59cf58ab824be5620efa0",
    ),
    (
        "lp:gram.no-kiwami.height-of",
        "5a2c0d9993bcfbe697406091f8c286e50bd5b67f1e3bea1b5215b51bbba92580",
    ),
    (
        "lp:gram.de-nakute-nan-darou.what-else-but",
        "2eb791fc33b1b9d23035c4b0af01181d4b340772eb123459cc1b5a5c3b760d8b",
    ),
    (
        "lp:lex.yuiitsu.sole",
        "84b8fa7f09772c118add6dd96f67fd6682a32062f605bf5bd56d9c39d9caf381",
    ),
    (
        "lp:gram.wo-mune-to-suru.guiding-principle",
        "473871200c58274081ec6296f2779a41062bcde26d293ebbd2151d59d722c7e6",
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
    #[serde(default)]
    source_content_sha256: Option<String>,
    review_verdict: String,
    reviewer_id: String,
    review_verdicts_sha256: String,
    #[serde(default)]
    review_report_sha256: Option<String>,
    prompt_ids: Vec<String>,
    #[serde(default)]
    canonical_ba_prompt_id: Option<String>,
    #[serde(default)]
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
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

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
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 1);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR - 1);
    assert_eq!(
        sum.required_import_total + sum.excluded_approved,
        LEGACY_YAML_DENOMINATOR
    );
    assert_eq!(sum.strict_imported_complete, 24);
    assert_eq!(sum.split_sources_total, 6);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 31);
    assert_eq!(sum.staged_lp_count, 28);
    assert_eq!(sum.review_accepted_lp_count, 28);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 124);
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
        if entry.file == B1_HELD_FILE {
            assert_eq!(
                entry.author_ids,
                vec!["curator-b2", "curator-b1-fix", "curator-d22-orphans"]
            );
            assert_eq!(entry.reviewer_id, "review-d22-orphans");
            assert_eq!(
                entry.review_verdicts_sha256,
                "1365e495a47ea2d181c9863ffc2904da4da43128015023c80875dc00cb0a552e"
            );
        } else {
            assert_eq!(entry.author_ids, vec!["curator-b2", "curator-b1-fix"]);
            assert_eq!(entry.reviewer_id, "review-b1-fixes");
            assert_eq!(entry.review_verdicts_sha256, B1_REVIEW_VERDICTS_SHA256);
        }
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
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
                        assert_eq!(tref.graph_ref, "data/staged/d31-morph-split/lp-graph.json");
                        assert_eq!(
                            tref.graph_sha256,
                            "0aca0de9613f3360ab28bbc99016cf7dcb28988bbccb16a44dc09fc74bcdfabd"
                        );
                        assert_eq!(
                            tref.source_content_sha256.as_deref(),
                            Some(MORPH_BRIDGE_SOURCE_CONTENT_SHA256)
                        );
                        assert_eq!(tref.review_verdict, "accept");
                        assert_eq!(tref.reviewer_id, "review-morph-a-fixes");
                        assert_eq!(
                            tref.review_verdicts_sha256,
                            MORPH_BRIDGE_REVIEW_VERDICTS_SHA256
                        );
                        assert_eq!(
                            tref.review_report_sha256.as_deref(),
                            Some(MORPH_BRIDGE_REVIEW_REPORT_SHA256)
                        );
                        assert_eq!(tref.prompt_ids.len(), 5);
                        assert!(
                            tref.canonical_ba_prompt_id
                                .as_deref()
                                .is_some_and(|p| tref.prompt_ids.contains(&p.to_owned()))
                        );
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

    assert_eq!(accepted, 25);
    assert_eq!(quarantined, 0);
    assert_eq!(imported_acc, 16);
    assert_eq!(split_acc, 6);
    assert_eq!(merged_acc, 2);
    assert_eq!(excluded_acc, 1);
    assert_eq!(total_locks, 9);
    assert!(quarantined_files.is_empty());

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
    assert_eq!(r1.numerator, Some(25));
    assert_eq!(r1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(r1.strict_imported, Some(24));
    assert_eq!(r1.quarantined, Some(0));
    assert_eq!(r1.excluded_approved, Some(1));
    // floor(350 * 24 / 1374) = floor(8400 / 1374) = 6 centipoints = 0.06 pts.
    assert!((r1.earned_points - 0.08).abs() < 1e-12);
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
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 15);
    assert_eq!(graph.prompts.len(), 60);

    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert!(
            matches!(
                node.intro_spec.reviewer_id.as_deref(),
                Some("review-p1-fixes" | "review-p1-v3")
            ),
            "{lid}"
        );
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

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file should succeed for p1");
    assert!(report.rubric_eligible);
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
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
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
        sha256_hex(&serde_json::to_vec(&canonical_lps).unwrap()),
        EXPECTED_P1_LEARNING_POINTS_SHA256
    );

    let lps = canonical_lps.as_array().unwrap();
    assert_eq!(lps.len(), EXPECTED_P1_PER_LP_SHA256.len());
    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 6198);
    assert_eq!(char_count, 87440);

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
    assert_eq!(expected_lp_origin.len(), 29);

    let graph_path = root.join("data/staged/batch1/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read batch1 lp-graph.json");
    assert!(!raw.contains(B1_HELD_LP_ID), "held LP leaked into graph");
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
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
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-b1-fixes"),
            "{lid}"
        );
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
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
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
            vec!["lp:morph.renyou-stem.godan"],
            vec!["lp:morph.renyou-stem.ichidan"],
        ]
    );
    assert_eq!(graph.external_scaffolds.len(), 373);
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
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.report.summary.total_lps, 28);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "batch1");

    // Verify morph-bridge loads cleanly, and promoted Verb[えば] staged_target_refs resolve inside d31-morph-split.
    let mb_path = root.join(MORPH_BRIDGE_GRAPH_REF);
    let mb_bytes = fs::read(&mb_path).expect("read morph-bridge lp-graph.json");
    assert_eq!(sha256_hex(&mb_bytes), MORPH_BRIDGE_GRAPH_SHA256);
    let _mb_graph = load_and_roundtrip_graph(&mb_path);
    let d31_graph = load_and_roundtrip_graph(&root.join("data/staged/d31-morph-split/lp-graph.json"));
    let eba_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B1_PROMOTED_SPLIT_FILE)
        .expect("Verb[えば] entry");
    for tref in &eba_entry.staged_target_refs {
        assert!(
            d31_graph
                .nodes
                .contains_key(&LpId::from(tref.lp_id.as_str())),
            "missing d31-morph-split target LP {}",
            tref.lp_id
        );
        for pid in &tref.prompt_ids {
            assert!(
                d31_graph.prompts.contains_key(&PromptId::from(pid.as_str())),
                "missing d31-morph-split prompt {pid}"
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
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_28_of_29"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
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
        "0bfc4cd84bf2ae5bced394d06eb6806101510b4505a46b69fda871f16f6a45f9"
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
        sha256_hex(&serde_json::to_vec(&canonical_lps).unwrap()),
        EXPECTED_B1_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 18479);
    assert_eq!(char_count, 238760);

    let lps = canonical_lps.as_array().unwrap();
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
        let expected_prov_sha = match lid {
            "lp:gram.ari.listed-available" => "d937d19ae514262d230c29a89fe96e35a7b37254c9d3a1041faddfe4a19e6aa5",
            "lp:gram.de-nakute-nan-darou.what-else-but" => "2eb791fc33b1b9d23035c4b0af01181d4b340772eb123459cc1b5a5c3b760d8b",
            "lp:gram.i-adj.predicate" => "d67f430bb54f7d91778f3d1d00cf3ce2df49593251662deb29941e1c2809fc9c",
            "lp:gram.mono-de-wa-nai.not-that-easy" => "7c715168b8d28564823de73085897945b15e9db6672368a18e7f7d127240790f",
            "lp:gram.mono-de-wa-nai.social-norm" => "fc77996a167d6ae39f8602c3945b63d08f59dd94cab9bad731bc132e2d015a60",
            "lp:gram.no-kiwami.height-of" => "87be7f1fb1ee89b1fc4b6da9985538287f48782cb7dcc76f353b1d4bc8db7455",
            "lp:gram.sou-da.appearance" => "472154269e586dd1207a97b777e6c5aa7a1b8efa070e95e7ea5e9596590bc1c6",
            "lp:gram.sou-da.hearsay" => "9c1a23350115d10e4445204e319ee5fa25d71ad57ef908c369ca4e08429ce95f",
            "lp:gram.ta-mono-de-wa-nai.unfit-to" => "b8e4b2e08cd22ca4553e5aadc0ad73057cb7428f9d377dd42a9ab376b6a6fd54",
            "lp:gram.te-kurete-arigatou.thanks-for-doing" => "866dbcc4659818b6fafd5b907bdaead19d1bd69d4b9ff50ec51ca43ad5c3b726",
            "lp:gram.toka-de.reported-vague-reason" => "c201aeebcae72442d0fa185684735e3de63100f6257c1846145eb29ad2bc20a5",
            "lp:gram.wo-mune-to-suru.guiding-principle" => "9223fcc56a07b4eeee9f8173275d4813b7305432c761ef8de4e5d550d13e62a1",
            "lp:lex.ari.acceptable-option" => "d690b50ed592511c8ac4890b54fccc9f034bd9218b8a3a1de09c5b13b59e63ea",
            "lp:lex.haimen.rear-face" => "8075bc26b630f7379a9831fbfbb3107be7f6a20b3de21f97cff7fc6341214cf3",
            "lp:lex.ittai-zentai.what-on-earth" => "b72d61c05b1a896e86a208e45445c7cdf36d1d82a3e59cf58ab824be5620efa0",
            "lp:lex.jibun.oneself" => "75b1cd7fe0fcd2f69fe75ae37b5e94da69fc4ac50b7cf9be09b5fd7c773043d3",
            "lp:lex.kizukai.consideration" => "6cac1e76a5c04067ce0f76b1ede8efcafe92cda35cfc29fbe5052dd5c5ab4bf4",
            "lp:lex.nazeka.for-some-reason" => "a7042482ab353c774e9c52c347881d0e55f0a2f8d0b2308efc1abd3b91a36969",
            "lp:lex.nikumu.hate" => "de135a418ca03efdf1c8d551d1c4a04a2f9709dbc1fdb4f92dea9406b4c4ca61",
            "lp:lex.soko.that-point" => "27007663e95087b76c94406a1f6709cbb02835b4825990dbcd7e83fc2f339917",
            "lp:lex.soko.there-by-you" => "78f3ac37cb9470ebf9d8fabfad0ffb7e505fde768b6331c83fed4f468c5cd4ad",
            "lp:lex.yuiitsu.sole" => "84b8fa7f09772c118add6dd96f67fd6682a32062f605bf5bd56d9c39d9caf381",
            "lp:lex.yuusen.priority" => "25becf516f3665d06edc10aa71c36a54bff7544d75e7eb0992044054d8e4b267",
            "lp:morph.conditional-ba.godan" => "2c4ea4314e982173a4b7e515941e91f8f173902246301b58ed1f64b9319801f6",
            "lp:morph.conditional-ba.ichidan" => "39031d62b5772980e58ef8d3ab99fd5128b8029cc160b1a4a5ec6494f5f39667",
            "lp:morph.dict.godan" => "de87c05d96778edb6d956f75b5fd7283809ab3710f5aad4cacb6863b8159fa30",
            "lp:morph.dict.ichidan" => "b28500c52a18101f10ba615a1b28105bef45c8de49bdd65b1bfe3424f549f397",
            "lp:morph.i-adj.past-negative" => "499c0f3f3726d561fd4f38654a8e13433b43785dd3f1402e91583381651f0e8c",
            _ => panic!("missing historical provenance sha for {lid}"),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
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
