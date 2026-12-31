//! Integration tests verifying the Batch 2 v2 disposition manifest and staged
//! `kotogram-lp/v1` + verbatim companion content import.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs` and `batch1_import.rs`) so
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
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, IntroStatus,
    LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, SCHEMA_VERSION, audit_graph_file,
};
use serde::Deserialize;
use serde_json::{Value, json};

const B2_SOURCE_DISPOSITIONS_SHA256: &str =
    "0887f5531c06470ba9742b17bf565873cfe50bba4dded2a2c73e37e804754ebc";
const B2_SOURCE_CONTENT_SHA256: &str =
    "b5ed82416753fe6130d8251d9f8e918315cd97042a21e1e967c64b50f9bd674d";
const B2_REVIEW_VERDICTS_SHA256: &str =
    "6ff4cfb1ccfd440475528fbe33e2a235285a19aecf264ac017f94ca004db7fc9";
const B2_REVIEW_REPORT_SHA256: &str =
    "b03fe859e7406b566d7f056013a46c79e6335f0f7e5ed1218dc311a6d2d0f220";
const B2_SOURCE_MANIFEST_SHA256: &str =
    "498322393905ea3e0dceb0437a9097eb31f6bd554843dab66984faec067db0eb";

const B0_SOURCE_CONTENT_SHA256: &str =
    "ffb2d985db86132789cd51c39393ed0d685d1866e657beb13a7a00216db8958d";
const STARTER_V2_CONTENT_SHA256: &str =
    "090ac3751cb6b3dddfdda2e9e58f48c40da449c3bc896b057c39026d1926abde";
const STARTER_GRAPH_REF: &str = "data/staged/starter/lp-graph.json";
const STARTER_GRAPH_SHA256: &str =
    "fc87be48e8bf747ef56dde7385ef90b2ebd29b1357746430a14ef1282bce4757";
const B8_GRAPH_REF: &str = "data/staged/batch8/lp-graph.json";
const B8_PRE_HYGIENE_GRAPH_SHA256: &str =
    "6b3b30a77cdf5e623d5291bb87008da644bba452243f54f48c6b0cffc502396b";
const B8_GRAPH_SHA256: &str = "b96b74db465e36fa07b129ad03c19d4f124acf46771fac0606066a86c77d713d";
const B8_CONTENT_SHA256: &str = "5dc8f3ff4bbb9072dd0ce140f40d98ca0bde8a6650adee992dc6a3a8f173bd1b";
const B8_CURRENT_CONTENT_SHA256: &str =
    "4e3c0e6353fb16c7a955d9db9623e539b84ee9a15b23a7120aa43f4315d7d8b9";
const B8_SOURCE_CONTENT_SHA256: &str =
    "35498c447aa4011195ca8d8b3627f1daf78c3fce39096e47e080f506043ee51e";
const B8_REVIEW_VERDICTS_SHA256: &str =
    "9f37afcb6f96564bf7842dd9a0b8dce71edeb8b16e2ed7431a3e17c5c0f074b9";
const B8_REVIEW_REPORT_SHA256: &str =
    "004d74d00dbab7136eb9ae74dc914a668a497a57abd48b67e91661699f57b8db";

const B2_ACCEPTED_MERGE_FILE: &str = "〜ても〜なくても (whether or not).yaml";
const B2_ACCEPTED_MERGE_TARGET: &str = "lp:gram.te-mo-nakute-mo.whether-or-not";
const B2_PROMOTED_DESU_FILE: &str = "です (polite copula).yaml";
const B2_PROMOTED_DESU_TARGET: &str = "lp:gram.desu.polite-copula";
const B2_PROMOTED_DESU_RESOLVED_LP: &str = "lp:morph.na-adj.predicative";
const B2_PROMOTED_PASSIVE_FILE: &str = "Verb[(ら)れる] (direct passive).yaml";
const B2_PROMOTED_PASSIVE_TARGET: &str = "lp:gram.passive.direct";
const B16_GRAPH_REF: &str = "data/staged/batch16/lp-graph.json";
const B16_GRAPH_SHA256: &str = "93b7f9a892748bb611813a865cb890d248f6a2a68a16ce0ddafb3bc590c09282";
const B16_CONTENT_SHA256: &str = "939fee8ef87478d58649f90a32c704c78853e4227307c5464c9119c7e7a17d9c";
const B16_SOURCE_CONTENT_SHA256: &str =
    "347aa61ec56981eb6c22897e9c0d3420faef44393cad5b01a7343543b7435bf8";
const B16_REVIEW_VERDICTS_SHA256: &str =
    "60e7e738d8aaedfb02c2188286bbcaf5afc85829a97cb66bf4e45aabf69ac829";
const B16_REVIEW_REPORT_SHA256: &str =
    "57bf226374a49b69163d0f13a62ecdfc0b96b3d4febacfa868338fe018873023";
const B2_QUAR_KAGIRI_FILE: &str = "限り (limit・extent).yaml";
const B2_PROMOTED_POTENTIAL_FILE: &str = "Verb[(ら)れる] (potential).yaml";
const B2_PROMOTED_BAKARI_FILE: &str = "ばかり (only・just, often with nuance of excess).yaml";

const QUARANTINED_FILE_LP_IDS: [&str; 0] = [];

const EXPECTED_B2_LEARNING_POINTS_SHA256: &str =
    "7e7ffdfbbc2b2196ef71968f00be48d72f9ef920052bae1999f6068560ddd682";
const PRE_MIGRATION_B2_LEARNING_POINTS_SHA256: &str =
    "69512c0fcfdabf14994e9fb773feb175dd621739b0add2df9d4bb68d62232877";
const EXPECTED_B2_RULES_SHA256: &str =
    "7556c11857bb41c3793ee4d0bd455b8e935a50c00db7ecb7910f637312ed1224";
const EXPECTED_B2_ID_CROSSWALK_SHA256: &str =
    "aca281daa65838298a373adcef6554584d2936aceddd51f850f8bfadd192bf64";

const EXPECTED_B2_PER_LP_SHA256: [(&str, &str); 33] = [
    (
        "lp:lex.koko.here",
        "74bb5abbbde8db2b3edd56de8020bda960bc729040d91d4edf85c090038bc3b9",
    ),
    (
        "lp:lex.asoko.over-there",
        "406a8372b42e651d7cfebd15954168514fcb9c9fb2823853c3b85eda26857e9e",
    ),
    (
        "lp:lex.kore.this-thing",
        "d13285ccd9bcc7e80245c9ec89d549e0a0fc9e6d17c9dad3cbd536d7c43d30fa",
    ),
    (
        "lp:lex.sore.that-thing",
        "4bee05b947e430830e9a3153987a24521b99853e6541e9089dd9f67f31939bcf",
    ),
    (
        "lp:lex.sore.that-just-said",
        "dc0098b8ae9205df3a41e47c8c3f2babb9982dae055ee395891e76aff19608e5",
    ),
    (
        "lp:lex.konna-ni.this-much",
        "409d6fadec205b357d286f7eb176ef814303032ffe8b06466ef4466e4befb1e5",
    ),
    (
        "lp:gram.te.cause-consequence",
        "188379c9cbb828c7c74c169a62f1c4b0ab05c9a8fbec226305c623febb0fe79d",
    ),
    (
        "lp:morph.potential.godan",
        "16f62c2d18fc05d5fdc8703577f1a2f5855b1b27c4e8165efbbdaa84f1c72114",
    ),
    (
        "lp:morph.potential.ichidan",
        "037f919532c7bbc48dc5a23de8ed1b7c258ad95c29622c89d34b972f736df0c2",
    ),
    (
        "lp:gram.te-mo-kamawanai.dont-mind",
        "8562bf392248f072de013db298baf6f9a9d107c84409aa3386bd5a5a222afafb",
    ),
    (
        "lp:gram.to-tomo-ni.together-with",
        "e9f5ee35280a3486a369ec156f6032b0703d4e3a47f2bd3c35034c5da03d1b76",
    ),
    (
        "lp:gram.to-tomo-ni.in-step-with",
        "61c7dc3d3fe76785560decc518f46681004daefc6f4c69b5d343b64ef2d67549",
    ),
    (
        "lp:gram.to-tomo-ni.and-at-once",
        "3c968d8200c1fe0219af9ec051c31e181ab15dbc3ff875340f644b45fd76ec65",
    ),
    (
        "lp:gram.bakari.nothing-but",
        "841104415e8ef77d2482b063263e348036768423bce20fb7a916432854eb5e19",
    ),
    (
        "lp:gram.te-bakari.always-doing",
        "abbd1f4b49cbd0f9d9d1d3d7f865e29862660eb6421b34992b7650c48044d8fa",
    ),
    (
        "lp:gram.bakari.approximate-quantity",
        "c721ff8b24a261b6f8852e54fd56d267383f2ae568e6bc1c77aa34af1080d165",
    ),
    (
        "lp:gram.bakari.all-but-ready",
        "51de6b2ca55b53ad72bb8a958f6c791f05a582a1ec0977f1f08a9d760efec2d4",
    ),
    (
        "lp:lex.iri.containing",
        "9baf00ed81aa3fc4afdbb2b02276fd92bbc18ac9a9517b90723b78d7237d5431",
    ),
    (
        "lp:lex.inai.within",
        "7c81a1a787265bdb7a9e74bd2394b94726197225af1b6a2a6c6f2c769c5018eb",
    ),
    (
        "lp:gram.darou-ni.if-only",
        "cfee75ee40ba5977ffbbbade5ecb1ad8553d989c345220d9f2cf6e667620d513",
    ),
    (
        "lp:gram.koto.written-rule",
        "067177d540f6814a35c8665cebde4ae5689d010ebc682bfb33d93f3d60c7d873",
    ),
    (
        "lp:gram.to-suru.suppose",
        "a400a61db6f61ab74f1b6e7a7b68996ea74be77a1cab7ef23980bfc15724b20b",
    ),
    (
        "lp:gram.to-suru.stipulate",
        "cc1a5a399ae3e01d2f79bf3a3c1119391ae2826f08f55bec89bef1fd311e64ac",
    ),
    (
        "lp:gram.you.way-of-doing",
        "d994a6965337610564243a8cfb12dcf959447bb67c1f7cef658ffb46ebe6aa05",
    ),
    (
        "lp:lex.seizei-no-tokoro.at-the-very-most",
        "346ee46efee6018cc0c48d1177a1b9c6bedbdcb9809e0ad7eaa369c69faa6aa4",
    ),
    (
        "lp:gram.mo-ba-mo.some-and-others",
        "089beabbdbe02ad3dce1b058298b0040a4792bbf78c5744d1f74f6af8ab4d7d3",
    ),
    (
        "lp:gram.to-iu.every-single",
        "bcc21eee17d7420eef67da9308a38cd9252ec0050f92ff32ee44e14406934d27",
    ),
    (
        "lp:gram.ni-shite.at-once-both",
        "572927e2a5518fd2e45050ed13fa6dd296f3eabf48b92cfc9ca214d3d30c038a",
    ),
    (
        "lp:gram.ni-shite.as-luck-has-it",
        "8323835bcde7ee27d6ed05d3c0346bad8d7c5259045b922108a20009710f3aed",
    ),
    (
        "lp:gram.ni-shite.at-the-stage",
        "8536c5b9a0ef8ce98d3540df2dbf6d1b61c3e6f454b65cebe44d6c1fd49055ff",
    ),
    (
        "lp:gram.kagiri.as-long-as",
        "050e0939746bdcc57a81627b87821607b1441d0be10ae59743b24435378a9a5c",
    ),
    (
        "lp:gram.kagiri.as-far-as",
        "575d8ae87818d16926109d53fffbf6aa25cb1f3a02aeebf9faa0fe7ab21c13d0",
    ),
    (
        "lp:gram.kagiri.to-the-limit",
        "064e28c950c714952de149b908a4aa3ad5934467e0c9b697869a31a059b1dd29",
    ),
];

#[derive(Debug, Deserialize)]
struct Batch2Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch2Provenance,
    summary: Batch2Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch2Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch2Provenance {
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
struct Batch2Summary {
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
struct Batch2Entry {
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
    content_sha256: String,
    source_content_sha256: String,
    review_verdict: String,
    reviewer_id: String,
    review_verdicts_sha256: String,
    review_report_sha256: String,
    prompt_ids: Vec<String>,
    #[serde(default)]
    canonical_desu_prompt_ids: Vec<String>,
    #[serde(default)]
    canonical_passive_prompt_ids: Vec<String>,
    formerly_owed: bool,
}

#[derive(Debug, Deserialize)]
struct MergeMetadata {
    target_lp: String,
    target_pack_sha256: String,
    target_sentences: Vec<String>,
    target_form_lps: Vec<String>,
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

fn load_batch2_dispositions(root: &Path) -> (String, Batch2Manifest) {
    let path = root.join("data/dispositions/batch2.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch2Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

#[test]
fn batch2_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch2_dispositions(&root);
    assert_no_local_paths(&raw, "batch2.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch2");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b3", "curator-b2-fix"]);
    assert_eq!(prov.reviewer_id, "review-b2-fixes");
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B2_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B2_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B2_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B2_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B2_SOURCE_MANIFEST_SHA256);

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
    let mut split_acc = 0_u64;
    let split_quar = 0_u64;
    let mut merged_acc = 0_u64;
    let merged_quar = 0_u64;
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
        assert_eq!(entry.author_ids, vec!["curator-b3", "curator-b2-fix"]);
        assert_eq!(entry.reviewer_id, "review-b2-fixes");
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.review_verdicts_sha256, B2_REVIEW_VERDICTS_SHA256);
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert_eq!(entry.disposition_verdict, "accept");
        assert!(entry.exclusion_approval.is_none());
        if entry.file != B2_PROMOTED_DESU_FILE
            && entry.file != B2_PROMOTED_PASSIVE_FILE
            && entry.file != B2_PROMOTED_POTENTIAL_FILE
            && entry.file != B2_PROMOTED_BAKARI_FILE
            && entry.file != B2_QUAR_KAGIRI_FILE
        {
            assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
        }
        assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));

        for lid in &entry.descendant_lp_ids {
            assert!(seen_lps.insert(lid.as_str()), "duplicate LP {lid}");
        }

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
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                assert!(entry.merge.is_none());
                imported_acc += 1;
            }
            "split_imported" => {
                assert!(entry.descendant_lp_ids.len() >= 2, "{}", entry.file);
                assert!(entry.merge.is_none());
                if entry.status == "accepted" {
                    split_acc += 1;
                } else {
                    panic!(
                        "unexpected quarantined split_imported {} after kagiri promotion",
                        entry.file
                    );
                }
            }
            "merged_into" => {
                assert!(entry.descendant_lp_ids.is_empty());
                let target_lp = entry.merged_into_lp_id.as_deref().expect("target_lp");
                let merge = entry.merge.as_ref().expect("merge metadata");
                assert_eq!(merge.target_lp, target_lp);
                assert_eq!(merge.target_sentences.len(), 4);
                if entry.status == "accepted" {
                    merged_acc += 1;
                    match entry.file.as_str() {
                        B2_ACCEPTED_MERGE_FILE => {
                            assert_eq!(target_lp, B2_ACCEPTED_MERGE_TARGET);
                            assert_eq!(
                                entry.merged_into_graph_ref.as_deref(),
                                Some("data/staged/batch0/lp-graph.json")
                            );
                            assert_eq!(merge.target_pack_sha256, B0_SOURCE_CONTENT_SHA256);
                            assert!(entry.staged_target_refs.is_empty());
                        }
                        B2_PROMOTED_DESU_FILE => {
                            assert_eq!(target_lp, B2_PROMOTED_DESU_TARGET);
                            assert_eq!(
                                entry.merged_into_graph_ref.as_deref(),
                                Some(STARTER_GRAPH_REF)
                            );
                            assert_eq!(merge.target_pack_sha256, STARTER_V2_CONTENT_SHA256);
                            assert!(entry.owed_descendant_lp_ids.is_empty());
                            assert_eq!(entry.staged_target_refs.len(), 1);
                            let tref = &entry.staged_target_refs[0];
                            assert_eq!(tref.lp_id, B2_PROMOTED_DESU_RESOLVED_LP);
                            assert_eq!(tref.graph_ref, B8_GRAPH_REF);
                            assert_eq!(tref.graph_sha256, B8_GRAPH_SHA256);
                            assert_eq!(tref.content_sha256, B8_CURRENT_CONTENT_SHA256);
                            assert_eq!(tref.source_content_sha256, B8_SOURCE_CONTENT_SHA256);
                            assert_eq!(tref.review_verdict, "accept");
                            assert_eq!(tref.reviewer_id, "review-b9");
                            assert_eq!(tref.review_verdicts_sha256, B8_REVIEW_VERDICTS_SHA256);
                            assert_eq!(tref.review_report_sha256, B8_REVIEW_REPORT_SHA256);
                            assert_eq!(tref.prompt_ids.len(), 4);
                            assert_eq!(tref.canonical_desu_prompt_ids.len(), 2);
                            for pid in &tref.canonical_desu_prompt_ids {
                                assert!(tref.prompt_ids.contains(pid), "missing {pid}");
                            }
                            assert!(tref.formerly_owed);
                            assert_eq!(entry.merge_locks.len(), 1);
                            assert_eq!(entry.merge_locks[0].batch, 8);
                            assert_eq!(
                                entry.merge_locks[0].file,
                                "な-Adjective (predicate form).yaml"
                            );
                        }
                        B2_PROMOTED_PASSIVE_FILE => {
                            assert_eq!(target_lp, B2_PROMOTED_PASSIVE_TARGET);
                            assert_eq!(
                                entry.merged_into_graph_ref.as_deref(),
                                Some(STARTER_GRAPH_REF)
                            );
                            assert_eq!(merge.target_pack_sha256, STARTER_V2_CONTENT_SHA256);
                            assert_eq!(
                                merge.target_form_lps,
                                vec!["lp:morph.passive.godan", "lp:morph.passive.ichidan"]
                            );
                            assert!(entry.owed_descendant_lp_ids.is_empty());
                            assert_eq!(entry.staged_target_refs.len(), 2);
                            let ref_lps: Vec<&str> = entry
                                .staged_target_refs
                                .iter()
                                .map(|r| r.lp_id.as_str())
                                .collect();
                            assert_eq!(
                                ref_lps,
                                vec!["lp:morph.irreg-suru.voice", "lp:morph.irreg-kuru.voice"]
                            );
                            for tref in &entry.staged_target_refs {
                                assert_eq!(
                                    tref.graph_ref,
                                    "data/staged/d31-morph-split/lp-graph.json"
                                );
                                assert_eq!(
                                    tref.graph_sha256,
                                    "0aca0de9613f3360ab28bbc99016cf7dcb28988bbccb16a44dc09fc74bcdfabd"
                                );
                                assert_eq!(
                                    tref.content_sha256,
                                    "d306051ef603677e5be290b82076aa0fda82c40ce73a560d36b4e38d39790f7e"
                                );
                                assert_eq!(tref.source_content_sha256, B16_SOURCE_CONTENT_SHA256);
                                assert_eq!(tref.review_verdict, "accept");
                                assert_eq!(tref.reviewer_id, "review-b16");
                                assert_eq!(tref.review_verdicts_sha256, B16_REVIEW_VERDICTS_SHA256);
                                assert_eq!(tref.review_report_sha256, B16_REVIEW_REPORT_SHA256);
                                assert_eq!(tref.prompt_ids.len(), 4);
                                assert!(!tref.canonical_passive_prompt_ids.is_empty());
                                for pid in &tref.canonical_passive_prompt_ids {
                                    assert!(tref.prompt_ids.contains(pid), "missing {pid}");
                                }
                                assert!(tref.formerly_owed);
                            }
                        }
                        other => panic!("unexpected accepted merge {other}"),
                    }
                } else {
                    panic!(
                        "unexpected quarantined merge {} after direct passive promotion",
                        entry.file
                    );
                }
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
    assert_eq!(imported_acc, 15);
    assert_eq!(split_acc, 7);
    assert_eq!(split_quar, 0);
    assert_eq!(merged_acc, 3);
    assert_eq!(merged_quar, 0);
    assert_eq!(total_locks, 6);
    assert_eq!(seen_lps.len(), 33);
    assert!(
        quarantined_files.is_empty(),
        "unexpected quarantined files: {quarantined_files:?}"
    );
    let _ = B2_QUAR_KAGIRI_FILE;

    // Verify zero overlap with Batch 0 and Batch 1 in filename, rel_path, SHA-256, and LP IDs.
    for prior_rel in [
        "data/dispositions/batch0.json",
        "data/dispositions/batch1.json",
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
fn batch2_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch2_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let target = AuditTarget {
        captured_at: "2026-12-27T08:10:00Z".to_owned(),
        git_commit: "test-head".to_owned(),
        content_edition: ContractEditionId::unratified(),
        edition_digest: None,
        corpus_snapshot_digest: None,
    };

    // Standalone Batch 2: 22 / 1374 = 0.05 pts.
    let standalone_row1 = Row1DispositionEvidence {
        denominator: Some(sum.denominator),
        audited_dispositions: sum.audited_dispositions,
        strict_imported_complete: sum.strict_imported_complete,
        required_import_total: sum.required_import_total,
        quarantined: sum.quarantined,
        excluded_approved: sum.excluded_approved,
        split_sources_complete: sum.split_sources_complete,
        split_sources_total: sum.split_sources_total,
        manifest_ref: "data/dispositions/batch2.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch2.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch2-row1-test".to_owned()),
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
        source: "memory://batch2-row1-test.json".to_owned(),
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

    // Combined Batch 0 + Batch 1 + Batch 2: 73 / 1374 = 0.18 pts.
    let b0_raw = fs::read_to_string(root.join("data/dispositions/batch0.json")).expect("b0");
    let b1_raw = fs::read_to_string(root.join("data/dispositions/batch1.json")).expect("b1");
    let b0: PriorManifest = serde_json::from_str(&b0_raw).expect("parse b0");
    let b1: PriorManifest = serde_json::from_str(&b1_raw).expect("parse b1");
    assert_eq!(b0.summary.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(b1.summary.denominator, LEGACY_YAML_DENOMINATOR);

    let combined_audited = b0.summary.audited_dispositions
        + b1.summary.audited_dispositions
        + sum.audited_dispositions;
    let combined_quarantined = b0.summary.quarantined + b1.summary.quarantined + sum.quarantined;
    let combined_excluded =
        b0.summary.excluded_approved + b1.summary.excluded_approved + sum.excluded_approved;
    let combined_strict = b0.summary.strict_imported_complete
        + b1.summary.strict_imported_complete
        + sum.strict_imported_complete;
    let combined_splits =
        b0.summary.split_sources_total + b1.summary.split_sources_total + sum.split_sources_total;
    let combined_splits_complete = b0.summary.split_sources_complete
        + b1.summary.split_sources_complete
        + sum.split_sources_complete;
    assert_eq!(combined_audited, 75);
    assert_eq!(combined_quarantined, 0);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 74);
    assert_eq!(combined_splits, 20);
    assert_eq!(combined_splits_complete, combined_splits);

    let mut all_authors: BTreeSet<String> = BTreeSet::new();
    all_authors.extend(b0.provenance.author_ids);
    all_authors.extend(b1.provenance.author_ids);
    all_authors.extend(manifest.provenance.author_ids.clone());
    let combined_authors: Vec<String> = all_authors.into_iter().collect();

    let mut combined_exclusions = Vec::new();
    combined_exclusions.extend(b0.exclusions);
    combined_exclusions.extend(b1.exclusions);
    combined_exclusions.extend(manifest.exclusions.clone());

    let combined_digest_doc = json!({
        "batch0_sha256": sha256_hex(b0_raw.as_bytes()),
        "batch1_sha256": sha256_hex(b1_raw.as_bytes()),
        "batch2_sha256": manifest_sha,
    });
    let combined_uri = "memory://combined-batch0-1-2.json";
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
            bundle_id: Some("combined-b0-b1-b2-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b2-fixes".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b1-b2-row1-test.json".to_owned(),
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
    assert_eq!(cr1.numerator, Some(75));
    assert_eq!(cr1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(cr1.strict_imported, Some(74));
    assert_eq!(cr1.quarantined, Some(0));
    assert_eq!(cr1.excluded_approved, Some(1));
    // floor(350 * 75 / 1374) = floor(26250 / 1374) = 19 centipoints = 0.19 pts.
    assert!((cr1.earned_points - 0.27).abs() < 1e-12);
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
fn batch2_lp_graph_audits_cleanly_and_resolves_batch0_merge() {
    let root = repo_root();
    let (_, manifest) = load_batch2_dispositions(&root);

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

    let graph_path = root.join("data/staged/batch2/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read batch2 lp-graph.json");
    for qid in QUARANTINED_FILE_LP_IDS {
        let slug = qid.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !raw.contains(&format!("st:b2.{slug}/")),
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
            Some("review-b2-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch2/content.json#{lid}#intro").as_str()),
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
        assert_eq!(&sp.legacy_sha256, expected_sha, "{lid}");
        assert_eq!(&sp.disposition, expected_disp, "{lid}");
        assert_eq!(sp.data_card_ref, "data/dispositions/batch2.json", "{lid}");
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );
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

    let you = graph
        .nodes
        .get(&LpId::from("lp:gram.you.way-of-doing"))
        .expect("you.way-of-doing node");
    let you_prereqs: Vec<Vec<&str>> = you
        .prereqs
        .iter()
        .map(|b| b.required.iter().map(LpId::as_str).collect())
        .collect();
    assert_eq!(
        you_prereqs,
        vec![
            vec!["lp:morph.renyou-stem.godan"],
            vec!["lp:morph.renyou-stem.ichidan"],
        ]
    );
    assert_eq!(graph.external_scaffolds.len(), 378);
    assert!(
        !graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch2 sole kept 連用中止形 slot is on an alternative, not a canonical sentence"
    );

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file should succeed for batch2");
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.edition.as_str(), "v1.1.0");
    assert_eq!(
        report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(report.report.summary.total_lps, 33);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "batch2");

    // Verify both accepted merged_into entries resolve their target LPs, prompts, and staged refs.
    let b0_graph = load_and_roundtrip_graph(&root.join("data/staged/batch0/lp-graph.json"));
    let merge_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B2_ACCEPTED_MERGE_FILE)
        .expect("accepted Batch 0 merged_into entry");
    assert_eq!(merge_entry.status, "accepted");
    let tid = merge_entry.merged_into_lp_id.as_deref().expect("target_lp");
    assert_eq!(tid, B2_ACCEPTED_MERGE_TARGET);
    assert!(
        b0_graph.nodes.contains_key(&LpId::from(tid)),
        "missing Batch 0 merge target {tid}"
    );
    for sid in &merge_entry.merge.as_ref().expect("merge").target_sentences {
        assert!(
            b0_graph.prompts.contains_key(&PromptId::from(sid.as_str())),
            "missing Batch 0 merge target sentence {sid}"
        );
    }

    let starter_path = root.join(STARTER_GRAPH_REF);
    assert_eq!(
        sha256_hex(&fs::read(&starter_path).expect("read starter lp-graph.json")),
        STARTER_GRAPH_SHA256
    );
    let starter_graph = load_and_roundtrip_graph(&starter_path);
    let b8_path = root.join(B8_GRAPH_REF);
    assert_eq!(
        sha256_hex(&fs::read(&b8_path).expect("read batch8 lp-graph.json")),
        B8_GRAPH_SHA256
    );
    let b8_content_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch8/content.json"))
            .expect("read batch8 content.json"),
    )
    .expect("parse batch8 content.json");
    let b8_hyg = &b8_content_doc["provenance"]["hygiene_sweep_b0_b9"];
    assert_eq!(
        b8_hyg["pre_hygiene_lp_graph_sha256"],
        B8_PRE_HYGIENE_GRAPH_SHA256
    );
    assert_eq!(b8_hyg["pre_hygiene_content_sha256"], B8_CONTENT_SHA256);
    assert_eq!(b8_hyg["prose_characters_edited"], 0);
    let b8_graph = load_and_roundtrip_graph(&b8_path);
    let desu_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B2_PROMOTED_DESU_FILE)
        .expect("promoted です entry");
    assert_eq!(desu_entry.status, "accepted");
    assert_eq!(
        desu_entry.merged_into_lp_id.as_deref(),
        Some(B2_PROMOTED_DESU_TARGET)
    );
    assert_eq!(
        desu_entry.merged_into_graph_ref.as_deref(),
        Some(STARTER_GRAPH_REF)
    );
    let desu_lp_key = LpId::from(B2_PROMOTED_DESU_TARGET);
    assert!(
        starter_graph.nodes.contains_key(&desu_lp_key),
        "missing Starter merge target {B2_PROMOTED_DESU_TARGET}"
    );
    let desu_target_sentences = &desu_entry.merge.as_ref().expect("merge").target_sentences;
    assert_eq!(desu_target_sentences.len(), 4);
    for sid in desu_target_sentences {
        let prompt = starter_graph
            .prompts
            .get(&PromptId::from(sid.as_str()))
            .unwrap_or_else(|| panic!("missing Starter merge target sentence {sid}"));
        assert_eq!(prompt.target_lp, desu_lp_key, "{sid}");
    }
    assert_eq!(desu_entry.staged_target_refs.len(), 1);
    let resolved_ref = &desu_entry.staged_target_refs[0];
    let resolved_lp_key = LpId::from(resolved_ref.lp_id.as_str());
    assert_eq!(resolved_ref.lp_id, B2_PROMOTED_DESU_RESOLVED_LP);
    assert!(
        b8_graph.nodes.contains_key(&resolved_lp_key),
        "missing Batch 8 resolved LP {B2_PROMOTED_DESU_RESOLVED_LP}"
    );
    assert_eq!(resolved_ref.prompt_ids.len(), 4);
    for pid in &resolved_ref.prompt_ids {
        let prompt = b8_graph
            .prompts
            .get(&PromptId::from(pid.as_str()))
            .unwrap_or_else(|| panic!("missing Batch 8 resolved prompt {pid}"));
        assert_eq!(prompt.target_lp, resolved_lp_key, "{pid}");
    }

    // Verify Batch 16 pins cleanly and promoted direct passive staged_target_refs resolve inside d31-morph-split.
    let b16_graph_path = root.join(B16_GRAPH_REF);
    assert_eq!(
        sha256_hex(&fs::read(&b16_graph_path).expect("read batch16 graph")),
        B16_GRAPH_SHA256
    );
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/batch16/content.json")).expect("read batch16 content")),
        B16_CONTENT_SHA256
    );
    let _b16_graph = load_and_roundtrip_graph(&b16_graph_path);
    let d31_graph = load_and_roundtrip_graph(&root.join("data/staged/d31-morph-split/lp-graph.json"));
    let passive_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B2_PROMOTED_PASSIVE_FILE)
        .expect("promoted direct passive entry");
    assert_eq!(passive_entry.status, "accepted");
    assert_eq!(passive_entry.staged_target_refs.len(), 2);
    for tref in &passive_entry.staged_target_refs {
        let lp_key = LpId::from(tref.lp_id.as_str());
        assert!(
            d31_graph.nodes.contains_key(&lp_key),
            "missing d31-morph-split resolved LP {}",
            tref.lp_id
        );
        let _ = &lp_key;
        for pid in &tref.prompt_ids {
            let prompt = d31_graph
                .prompts
                .get(&PromptId::from(pid.as_str()))
                .unwrap_or_else(|| panic!("missing d31-morph-split resolved prompt {pid}"));
            assert!(
                d31_graph.nodes.contains_key(&prompt.target_lp),
                "{pid}: target_lp {} missing from d31-morph-split",
                prompt.target_lp
            );
        }
    }

    let b1_graph = load_and_roundtrip_graph(&root.join("data/staged/batch1/lp-graph.json"));
    let p1_graph = load_and_roundtrip_graph(&root.join("data/staged/p1/lp-graph.json"));
    for (label, prior) in [
        ("batch0", &b0_graph),
        ("batch1", &b1_graph),
        ("p1", &p1_graph),
    ] {
        for lid in graph.nodes.keys() {
            assert!(
                !prior.nodes.contains_key(lid),
                "b2/{label} LP overlap: {lid}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b2/{label} prompt overlap: {pid}"
            );
        }
    }
}

#[test]
fn batch2_staged_content_matches_pinned_verbatim_opus_digests() {
    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch2/content.json"))
        .expect("read batch2 content.json");
    assert_no_local_paths(&content_raw, "batch2 content.json");
    for qid in QUARANTINED_FILE_LP_IDS {
        let slug = qid.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !content_raw.contains(&format!("st:b2.{slug}/")),
            "quarantined sentence leaked into content.json: {qid}"
        );
    }

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch2 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch2-content/v2");
    assert_eq!(doc["batch"], "batch2");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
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

    let prov = &doc["provenance"];
    assert_eq!(prov["author_ids"], json!(["curator-b3", "curator-b2-fix"]));
    assert_eq!(prov["reviewer_id"], "review-b2-fixes");
    assert_eq!(prov["source_content_sha256"], B2_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B2_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B2_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B2_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 33);
    assert_eq!(prov["sentences_count"], 132);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "d7c5ea2edd3cd76614dc7e67dd972e6c71f831817c1babb2e362bcd3e2dc4675"
    );
    let mig = &prov["renyou_stem_migration"];
    assert_eq!(mig["mechanical_lp_id_only"], true);
    assert_eq!(mig["prose_characters_edited"], 0);
    assert_eq!(mig["rules_preserved_verbatim"], true);
    assert_eq!(mig["id_crosswalk_preserved_verbatim"], true);
    assert_eq!(
        mig["pre_migration_learning_points_canonical_sha256"],
        PRE_MIGRATION_B2_LEARNING_POINTS_SHA256
    );
    assert_eq!(mig["counts"]["migrated_slots"], 76);
    assert_eq!(mig["counts"]["retag_godan"], 47);
    assert_eq!(mig["counts"]["retag_ichidan"], 29);
    assert_eq!(mig["counts"]["drop_irregular"], 0);
    assert_eq!(mig["counts"]["kept_renyou_conjunctive"], 1);
    assert_eq!(mig["counts"]["prereqs_edits"], 1);
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B2_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B2_ID_CROSSWALK_SHA256
    );

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B2_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B2_ID_CROSSWALK_SHA256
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
        EXPECTED_B2_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 23_898);
    assert_eq!(char_count, 297_864);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B2_PER_LP_SHA256.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch2/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (lp, (expected_id, expected_sha)) in lps.iter().zip(EXPECTED_B2_PER_LP_SHA256) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, expected_id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            expected_sha,
            "batch2 drift on {lid}"
        );
        let expected_prov_sha = match lid {
            "lp:gram.bakari.all-but-ready" => "51de6b2ca55b53ad72bb8a958f6c791f05a582a1ec0977f1f08a9d760efec2d4",
            "lp:gram.bakari.approximate-quantity" => "c721ff8b24a261b6f8852e54fd56d267383f2ae568e6bc1c77aa34af1080d165",
            "lp:gram.bakari.nothing-but" => "841104415e8ef77d2482b063263e348036768423bce20fb7a916432854eb5e19",
            "lp:gram.darou-ni.if-only" => "cfee75ee40ba5977ffbbbade5ecb1ad8553d989c345220d9f2cf6e667620d513",
            "lp:gram.kagiri.as-far-as" => "3ea1ae5d285d0e7720dd6f97b9ad3f6a981c7c3898357b6b9ce76cccc3a5a050",
            "lp:gram.kagiri.as-long-as" => "c8e41786152480867d4ffbaf22a82585fc765818081719a164d030fd83568868",
            "lp:gram.kagiri.to-the-limit" => "1eb3fb89e9c889932085fd4633a4c4e23209f419ed37ee3000a4f30d4103609c",
            "lp:gram.koto.written-rule" => "067177d540f6814a35c8665cebde4ae5689d010ebc682bfb33d93f3d60c7d873",
            "lp:gram.mo-ba-mo.some-and-others" => "089beabbdbe02ad3dce1b058298b0040a4792bbf78c5744d1f74f6af8ab4d7d3",
            "lp:gram.ni-shite.as-luck-has-it" => "66c6d37b459d3d51d6b6e43e339f2e60ea56a333b411097830befdb5c2107052",
            "lp:gram.ni-shite.at-once-both" => "572927e2a5518fd2e45050ed13fa6dd296f3eabf48b92cfc9ca214d3d30c038a",
            "lp:gram.ni-shite.at-the-stage" => "9da319ce7711fda63ea4e23aa827c22e3c0d1f006489bccc713cf3adb21d4dd5",
            "lp:gram.te-bakari.always-doing" => "abbd1f4b49cbd0f9d9d1d3d7f865e29862660eb6421b34992b7650c48044d8fa",
            "lp:gram.te-mo-kamawanai.dont-mind" => "8562bf392248f072de013db298baf6f9a9d107c84409aa3386bd5a5a222afafb",
            "lp:gram.te.cause-consequence" => "89f5eaa7e043761d3f0a7e88956b3e1911da9a35f7ea38fad57a2cbf37dda263",
            "lp:gram.to-iu.every-single" => "bcc21eee17d7420eef67da9308a38cd9252ec0050f92ff32ee44e14406934d27",
            "lp:gram.to-suru.stipulate" => "f05c0f6c5491ed2ae0a836c4582754c205fcc4cb423433f51dc051cc650e25a2",
            "lp:gram.to-suru.suppose" => "71d6eab5b0d5172ed4e178817d5e773a76a0cab7fcfbdfaee154d7ae43c58e50",
            "lp:gram.to-tomo-ni.and-at-once" => "3c968d8200c1fe0219af9ec051c31e181ab15dbc3ff875340f644b45fd76ec65",
            "lp:gram.to-tomo-ni.in-step-with" => "2c7cd3381d74dfaa2d5cfadc2a07038a40509698f9b86a7d6b9b1a721e2a8887",
            "lp:gram.to-tomo-ni.together-with" => "9a925ba86d253f3d1bc8a28d636c0dd0ee43e40e1f7a0b8d2dfe7e9d8c3b4d57",
            "lp:gram.you.way-of-doing" => "d994a6965337610564243a8cfb12dcf959447bb67c1f7cef658ffb46ebe6aa05",
            "lp:lex.asoko.over-there" => "406a8372b42e651d7cfebd15954168514fcb9c9fb2823853c3b85eda26857e9e",
            "lp:lex.inai.within" => "7dac7112d714ebd761ebb73d3cb8b89f1287ef578f47d503e90e66618819fba9",
            "lp:lex.iri.containing" => "9baf00ed81aa3fc4afdbb2b02276fd92bbc18ac9a9517b90723b78d7237d5431",
            "lp:lex.koko.here" => "cefc58e081e01fb4239da1ef52da87805387ab6294467487520b7a9d087e0b5f",
            "lp:lex.konna-ni.this-much" => "409d6fadec205b357d286f7eb176ef814303032ffe8b06466ef4466e4befb1e5",
            "lp:lex.kore.this-thing" => "d13285ccd9bcc7e80245c9ec89d549e0a0fc9e6d17c9dad3cbd536d7c43d30fa",
            "lp:lex.seizei-no-tokoro.at-the-very-most" => "346ee46efee6018cc0c48d1177a1b9c6bedbdcb9809e0ad7eaa369c69faa6aa4",
            "lp:lex.sore.that-just-said" => "c3b1086e2b6dda5e3e2a8f244c38e29216276d6df42c5a18147cffa35c73802c",
            "lp:lex.sore.that-thing" => "4bee05b947e430830e9a3153987a24521b99853e6541e9089dd9f67f31939bcf",
            "lp:morph.potential.godan" => "16f62c2d18fc05d5fdc8703577f1a2f5855b1b27c4e8165efbbdaa84f1c72114",
            "lp:morph.potential.ichidan" => "037f919532c7bbc48dc5a23de8ed1b7c258ad95c29622c89d34b972f736df0c2",
            _ => panic!("missing historical provenance sha for {lid}"),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
            "batch2 provenance per-LP sha drift on {lid}"
        );
        for sent in lp["sentences"].as_array().expect("sentences array") {
            assert!(
                content_sent_ids.insert(PromptId::from(sent["id"].as_str().expect("sentence id")))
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
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
    assert_eq!(content_sent_ids.len(), 132);
    assert_eq!(honorific_counts.get("kenjougo_i").copied(), Some(2));
    assert_eq!(honorific_counts.get("sonkeigo").copied(), Some(2));
}

#[test]
fn staged_batches_retain_only_six_renyou_chuushi_slots_and_zero_cycles() {
    const OLD: &str = "lp:morph.renyou.conjunctive";
    const EXT_OLD: &str = "ext:lp:morph.renyou.conjunctive";
    const RENYOU_TAGS: [&str; 4] = [
        OLD,
        "lp:morph.renyou-stem.godan",
        "lp:morph.renyou-stem.ichidan",
        "lp:exc.gozaru.defective",
    ];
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

    // P1 carries zero renyou tags.
    let p1_content =
        fs::read_to_string(root.join("data/staged/p1/content.json")).expect("read p1 content");
    assert!(!p1_content.contains(OLD), "p1 must remain free of {OLD}");
    let p1_graph =
        fs::read_to_string(root.join("data/staged/p1/lp-graph.json")).expect("read p1 graph");
    assert!(
        !p1_graph.contains(OLD),
        "p1 graph must remain free of {OLD}"
    );

    let mut kept_slots: Vec<(String, String, String, String)> = Vec::new();
    let mut graph_old_prompts: Vec<(String, String)> = Vec::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;

    for batch in ["batch0", "batch1", "batch2"] {
        let content_raw =
            fs::read_to_string(root.join(format!("data/staged/{batch}/content.json")))
                .unwrap_or_else(|e| panic!("read {batch} content.json: {e}"));
        let doc: Value = serde_json::from_str(&content_raw).expect("parse content.json");
        let lps = doc["learning_points"]
            .as_array()
            .expect("learning_points array");

        for lp in lps {
            let lid = lp["id"].as_str().expect("lp id");
            let prereq_json = serde_json::to_string(&lp["prereqs"]).expect("serialize prereqs");
            assert!(
                !prereq_json.contains(OLD),
                "{batch} {lid}: prereqs still reference {OLD}"
            );

            for sent in lp["sentences"].as_array().expect("sentences") {
                let sid = sent["id"].as_str().expect("sentence id");
                let sup_set: BTreeSet<&str> = sent["support_lps"]
                    .as_array()
                    .expect("support_lps")
                    .iter()
                    .map(|r| r["lp"].as_str().expect("support lp"))
                    .collect();

                let mut utterances: Vec<(String, &Value, bool)> =
                    vec![(sid.to_owned(), sent, true)];
                for (a_idx, alt) in sent["valid_alternatives"]
                    .as_array()
                    .expect("valid_alternatives")
                    .iter()
                    .enumerate()
                {
                    utterances.push((format!("{sid}#alt{}", a_idx + 1), alt, false));
                }

                for (in_id, obj, is_main) in utterances {
                    let jp = obj["japanese"].as_str().expect("japanese");
                    let chars: Vec<char> = jp.chars().collect();
                    let slots = obj["slots"].as_array().expect("slots");
                    let mut utt_lps: BTreeSet<&str> = BTreeSet::new();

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
                            utt_lps.insert(tag);
                            if tag == "lp:morph.renyou-stem.godan" {
                                godan_slots += 1;
                            } else if tag == "lp:morph.renyou-stem.ichidan" {
                                ichidan_slots += 1;
                            }
                        }

                        if tags.contains(&OLD) {
                            let next = slots
                                .get(idx + 1)
                                .unwrap_or_else(|| panic!("{in_id}: dangling {OLD} on {text}"));
                            let next_start =
                                usize::try_from(next["span"][0].as_u64().expect("next span start"))
                                    .expect("next span start fits usize");
                            let next_text = next["text"].as_str().expect("next text");
                            let gap: String = chars[span_end..next_start].iter().collect();
                            assert!(
                                !(gap.is_empty()
                                    && ATTACHED_HOSTS.iter().any(|h| next_text.starts_with(h))),
                                "{batch} {in_id}: false-credit verb stem {text}+{next_text} still tagged {OLD}"
                            );
                            assert_eq!(
                                gap, "、",
                                "{batch} {in_id}: {OLD} on {text} must link clauses with '、', got gap {gap:?}"
                            );
                            kept_slots.push((
                                batch.to_owned(),
                                in_id.clone(),
                                text.to_owned(),
                                next_text.to_owned(),
                            ));
                        }
                    }

                    if is_main {
                        for tag in RENYOU_TAGS {
                            let need = utt_lps.contains(tag) && tag != lid;
                            assert_eq!(
                                sup_set.contains(tag),
                                need,
                                "{batch} {sid}: support_lps mismatch for {tag}"
                            );
                        }
                    } else if let Some(extra) = obj.get("extra_support_lps") {
                        let extra_set: BTreeSet<&str> = extra
                            .as_array()
                            .expect("extra_support_lps")
                            .iter()
                            .map(|t| t.as_str().expect("extra tag"))
                            .collect();
                        for tag in RENYOU_TAGS {
                            let need =
                                utt_lps.contains(tag) && !sup_set.contains(tag) && tag != lid;
                            assert_eq!(
                                extra_set.contains(tag),
                                need,
                                "{batch} {in_id}: extra_support_lps mismatch for {tag}"
                            );
                        }
                    }
                }
            }
        }

        let graph_path = root.join(format!("data/staged/{batch}/lp-graph.json"));
        let graph = load_and_roundtrip_graph(&graph_path);
        for (lid, node) in &graph.nodes {
            for bundle in &node.prereqs {
                assert!(
                    !bundle.required.iter().any(|r| r.as_str() == OLD),
                    "{batch} graph {lid}: prereq still references {OLD}"
                );
            }
        }
        let mut batch_old_prompts = 0_usize;
        for (pid, prompt) in &graph.prompts {
            if prompt
                .external_scaffolds
                .iter()
                .any(|s| s.as_str() == EXT_OLD)
            {
                graph_old_prompts.push((batch.to_owned(), pid.as_str().to_owned()));
                batch_old_prompts += 1;
            }
        }
        assert_eq!(
            graph
                .external_scaffolds
                .iter()
                .any(|s| s.as_str() == EXT_OLD),
            batch_old_prompts > 0,
            "{batch}: graph external_scaffolds mismatch for {EXT_OLD}"
        );

        let audit = audit_graph_file(&graph_path, &AuditConfig::default())
            .unwrap_or_else(|e| panic!("audit {batch}: {e}"));
        assert_no_structural_or_cycle_blockers(&audit.report.blockers, batch);
    }

    assert_eq!(godan_slots, 120);
    assert_eq!(ichidan_slots, 100);

    let expected_kept: Vec<(String, String, String, String)> = [
        (
            "batch0",
            "st:b0.disc.tokoro-wo.apologetic-preface/intro",
            "いただき",
            "ありがとうございます",
        ),
        (
            "batch0",
            "st:b0.disc.tokoro-wo.apologetic-preface/intro#alt1",
            "いただき",
            "ありがとうございます",
        ),
        (
            "batch0",
            "st:b0.gram.tokoro-wo.contrary-to-norm/delayed_1#alt2",
            "なり",
            "申し訳ございません",
        ),
        (
            "batch1",
            "st:b1.gram.no-kiwami.height-of/delayed_2",
            "徹夜し",
            "疲労",
        ),
        (
            "batch1",
            "st:b1.gram.no-kiwami.height-of/delayed_2#alt2",
            "徹夜し",
            "限界",
        ),
        (
            "batch2",
            "st:b2.gram.mo-ba-mo.some-and-others/delayed_2#alt2",
            "あり",
            "昼",
        ),
    ]
    .into_iter()
    .map(|(b, i, t, n)| (b.to_owned(), i.to_owned(), t.to_owned(), n.to_owned()))
    .collect();
    assert_eq!(kept_slots, expected_kept);

    let expected_graph_prompts: Vec<(String, String)> = vec![
        (
            "batch0".to_owned(),
            "st:b0.disc.tokoro-wo.apologetic-preface/intro".to_owned(),
        ),
        (
            "batch1".to_owned(),
            "st:b1.gram.no-kiwami.height-of/delayed_2".to_owned(),
        ),
    ];
    assert_eq!(graph_old_prompts, expected_graph_prompts);
}
