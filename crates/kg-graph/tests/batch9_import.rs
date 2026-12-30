//! Integration tests verifying the Batch 9 disposition manifest and staged
//! `kotogram-lp/v1` + verbatim companion content import.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs`..`batch4_import.rs` and
//! `batch8_import.rs`) so zero `Cargo.toml` or `Cargo.lock` edits are required
//! and all checks run cleanly on an offline clone without referencing local
//! scratch paths.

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
    ApprovalStatus, AuditConfig, AuthorModelFamily, Band, Blocker, ConfusableDirection, CycleKind,
    FixtureOrigin, GraduationMode, IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId,
    PromptId, ReferentHonorification, RootKind, SCHEMA_VERSION, SolveConfig, audit_graph,
    audit_graph_file, detect_draft_cycles,
};
use serde::Deserialize;
use serde_json::{Value, json};

const B9_V1_REVIEW_VERDICTS_SHA256: &str =
    "b09745e243bed9432ee8ab8b9d6ea3627f9b298daad342d17b8fd891c5ec5a4e";
const B9_SOURCE_DISPOSITIONS_SHA256: &str =
    "5589cb2b8af976d7621dcb51201267323195d4ec1f8e9141be1492cb62dff910";
const B9_SOURCE_CONTENT_SHA256: &str =
    "8de56ef010f276eaaca6a200bfb426eaa38e7accf7513f3a30f12b09cd3b8870";
const B9_REVIEW_VERDICTS_SHA256: &str =
    "032e896499a4b228920121abb2bd0be13fb8953a642e7a8cc2c17f03e0e7599d";
const B9_REVIEW_REPORT_SHA256: &str =
    "ae462212be2d17408986647353ca5146b9c6df1dd5afbd23c1cbe4d873fa6d0a";
const B9_GRAPH_REF: &str = "data/staged/batch9/lp-graph.json";
const B9_GRAPH_SHA256: &str = "13fd0a096b0670a2521271c953a063b0dfaf40c48893ba200c9058ef291fd56a";
const B9_CONTENT_REF: &str = "data/staged/batch9/content.json";
const B9_CONTENT_SHA256: &str = "002c539507dfde3a1b013c62f1c1f197deb0d98ed6f686046151740f195aab42";
const B9_SOURCE_MANIFEST_SHA256: &str =
    "4df741e1fb953911d9140546e3a873476035cbe595460df619d0982fc6d479f7";

const P3_SOURCE_CONTENT_SHA256: &str =
    "da0d803e4c990c29afb92ff5422ca930417cdbdced1ed5e6c1be39ef839a2e6b";
const P3_REVIEW_REPORT_SHA256: &str =
    "08c0daed83faeed93cbecbd330197217286437b8261ca7c55f5ec997d539a481";
const BRIDGE_B_SOURCE_CONTENT_SHA256: &str =
    "a9ede436b22e2daf3a9e9a04295181fb20f1b550c0258a666983469839ad7c24";
const BRIDGE_B_REVIEW_REPORT_SHA256: &str =
    "e2b1149db1e61088da2606e9815e9574707a882df50bd7a49702597aca165d56";
const P1_SOURCE_CONTENT_SHA256: &str =
    "bb03a638a03706790b2f5a20cb22efea9152704a843d61d2301027b53a2512b3";
const P1_REVIEW_REPORT_SHA256: &str =
    "ffae86be8302e4f3c34d70c7b9512dd03bab834f8dfc13750afac9c1e48797b6";
const P1_REVIEW_VERDICTS_SHA256: &str =
    "20626586c58adcbb5b36ed47301af6705a3a3d4d42da2939f57bea54a639ee01";
const P1_GRAPH_REF: &str = "data/staged/p1/lp-graph.json";
const P1_GRAPH_SHA256: &str = "7df028feab844aba37ff52ef2b1e2cda60c39243c878fa59d734932633af6559";
const P1_LIVE_GRAPH_SHA256: &str =
    "502c7c7687813d223b34d68336d5e5611b195c6ef3bdd207d95e945eeabee36a";
const P1_CONTENT_REF: &str = "data/staged/p1/content.json";
const P1_CONTENT_SHA256: &str = "9c61ee0b62b83988298f9882119adbc68d8a9a4a3eec6712c1ef8945fae60bd5";
const P1_LIVE_CONTENT_SHA256: &str =
    "5a7a50152c4dacc20f675eb7102057cf57fccfe453d0343b6b5057c1e3af0dd6";
const P1_TO_QUOT_CANONICAL_SHA256: &str =
    "a8bbbbe5cfd27ce49a7ee80ac3686b2fbed0149e1286ec61ecb5150ae127990c";
const P1_LIVE_TO_QUOT_CANONICAL_SHA256: &str =
    "64b37dca1e19bdee8827a9afc7da14d735f2f5c39aacf2f54b87ab9a01483da6";

const B9_MERGE_DE_DEKIRU_FILE: &str = "でできる (made of).yaml";
const B9_MERGE_TO_QUOT_FILE: &str = "と (quotation marker).yaml";
const B9_SPLIT_CHUUI_FILE: &str = "注意する (to pay attention・to warn・to caution).yaml";
const B9_SPLIT_KIKOERU_FILE: &str = "聞こえる (to be audible).yaml";
const B9_SPLIT_WO_MOTTE_FILE: &str = "を以て・をもって (by means of・with).yaml";

const B9_QUAR_SURU_DO_FILE: &str = "する (to do・make).yaml";
const B9_QUAR_SURU_COST_FILE: &str = "する (cost).yaml";
const B9_MERGE_KAWARI_EXCHANGE_FILE: &str = "代わりに (instead of・in exchange for).yaml";
const B9_REPAIRED_V2_FILES: [&str; 5] = [
    "ようにする (make an effort to).yaml",
    B9_SPLIT_CHUUI_FILE,
    "代わりに (in return).yaml",
    B9_MERGE_KAWARI_EXCHANGE_FILE,
    "ものの (although・but).yaml",
];

const QUARANTINED_FILE_LP_IDS: [&str; 0] = [];

const EXISTING_STAGED_PACKS: [&str; 13] = [
    "starter",
    "p1",
    "p2a",
    "p2b",
    "p3",
    "bridge-b",
    "morph-bridge",
    "batch0",
    "batch1",
    "batch2",
    "batch3",
    "batch4",
    "batch8",
];

const BATCH0_PLANNED_OVERLAPS: [(&str, &str); 4] = [
    ("lp:gram.ni.passive-agent", "starter"),
    ("lp:gram.ni.source-giver", "starter"),
    ("lp:gram.no.noun-link", "p2a"),
    ("lp:gram.passive.adversative-indirect", "starter"),
];

const EXPECTED_B9_LEARNING_POINTS_SHA256: &str =
    "6ed6668502fefd6cf47a20b951a9f5fddb10653a46105f0528620c001c972c5a";
const EXPECTED_B9_RULES_SHA256: &str =
    "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba";
const EXPECTED_B9_ID_CROSSWALK_SHA256: &str =
    "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B9_LP_PINS: [LpPin; 25] = [
    LpPin {
        id: "lp:gram.to.and",
        sha256: "e42a6c0eef807a01e00935a949c75a017ce46fbda51906b94ae8612f808ba06a",
        strings: 901,
        chars: 10142,
    },
    LpPin {
        id: "lp:lex.suru.have-feature",
        sha256: "0e59ab91a262d2e8171a561438c39c4594df72f8e049d3deb9f5ae433fd5eb21",
        strings: 931,
        chars: 11464,
    },
    LpPin {
        id: "lp:gram.you-ni-suru.make-sure-to",
        sha256: "15da0b281e464a81bb52cebf5b0fdaaa9761dc96544ae6fc3a67d359209df23c",
        strings: 804,
        chars: 10703,
    },
    LpPin {
        id: "lp:lex.kawaru.change",
        sha256: "2284b74b3c0c922ecff7312fa27af4b8b0d347927e08e77693c5c4c79cd0ce62",
        strings: 797,
        chars: 9805,
    },
    LpPin {
        id: "lp:lex.chuui-suru.pay-attention",
        sha256: "db910dc42fc250f5be92079e6e3065b097ec790f1d9065ab5cf53e08f13e7c9e",
        strings: 1021,
        chars: 12109,
    },
    LpPin {
        id: "lp:lex.chuui-suru.warn",
        sha256: "e2c37ace85a404e2e30e841ef554239c87d42bd5e765f518e8cc5a8ffb286414",
        strings: 895,
        chars: 11542,
    },
    LpPin {
        id: "lp:lex.kikoeru.be-audible",
        sha256: "3c87e820a0601c051f1bf065c07e5bfe3e2fddf2f857a6e3fdf43d35d621e26a",
        strings: 826,
        chars: 10184,
    },
    LpPin {
        id: "lp:lex.kikoeru.sound-like",
        sha256: "08e332d799ffd7ff4f19e980cfb9e7ce92a34adcfcca7776d42467cdbd58b59c",
        strings: 861,
        chars: 10803,
    },
    LpPin {
        id: "lp:gram.kawari-ni.in-return",
        sha256: "9ffd7f4ad4d4059d12121bd9084a57b499f9ad22c439f5323935336d8d091c70",
        strings: 1078,
        chars: 13230,
    },
    LpPin {
        id: "lp:lex.zutto.by-far",
        sha256: "1b52901956c8beba6eddd65b918675d34fe0ffdd7c6ffc124b7bce594333e7ec",
        strings: 942,
        chars: 11108,
    },
    LpPin {
        id: "lp:gram.kawari-ni.in-place-of",
        sha256: "daaee8ceb5996e989397cae8d2ed7a68a54309b640aff7476b3159d98445f217",
        strings: 997,
        chars: 12592,
    },
    LpPin {
        id: "lp:gram.kawari-ni.trade-off",
        sha256: "c890d3dbf1649c0f9fa18cc46384f090ec7496f4513907ba99a41421d6ff2993",
        strings: 851,
        chars: 10040,
    },
    LpPin {
        id: "lp:gram.ni-tsuke.whenever-feel",
        sha256: "82296824b2c73adbc59e10a7570a76021a7ceb04c53821f845e95084260eb9ad",
        strings: 1182,
        chars: 14423,
    },
    LpPin {
        id: "lp:gram.mono-no.although",
        sha256: "5025115cd47b3170ec25cd01d3569063e1f64dca407725ada9a5f6bbcc9a12e9",
        strings: 1026,
        chars: 12040,
    },
    LpPin {
        id: "lp:gram.koto-dakara.knowing-them",
        sha256: "8c03bc11fbfa0461cdad3ca83bf83b2faa0aa440564c678a568c83749a385501",
        strings: 1295,
        chars: 16215,
    },
    LpPin {
        id: "lp:lex.man-ga-ichi.by-any-chance",
        sha256: "1a35ee1dfecd1a0e3d89116d0e6008a2aeea8947bd32404cb767d89feccc7b63",
        strings: 1011,
        chars: 12336,
    },
    LpPin {
        id: "lp:gram.te-demo.even-if-it-takes",
        sha256: "8cb454a6dbd7c890204133afbcae88406b9c02a06eda4ea772e5e0de77d649c0",
        strings: 1007,
        chars: 12850,
    },
    LpPin {
        id: "lp:gram.ni-itatte.only-when-it-came-to",
        sha256: "463e48bd16e43c986df1338b0965458d95581506f7b637847ccc5c6c8b97e106",
        strings: 1194,
        chars: 14501,
    },
    LpPin {
        id: "lp:gram.wo-motte.by-means-of",
        sha256: "4cfba5854ee7a474c0d5e1c58805f651169fc9079741d6f1668236236f22bd17",
        strings: 1059,
        chars: 13154,
    },
    LpPin {
        id: "lp:gram.wo-motte.as-of",
        sha256: "628668fbbb9f5e961d582657ba1356c2b912a2cc242aca139bc5a7c22b6b3920",
        strings: 955,
        chars: 11345,
    },
    LpPin {
        id: "lp:gram.koto-tote.excuse-reason",
        sha256: "3836951b818828667ae85ea4f15c3cc3ebfa7b400c0b792e3836d1421cc567e8",
        strings: 1016,
        chars: 12696,
    },
    LpPin {
        id: "lp:gram.to-ittara.speaking-of-awe",
        sha256: "ca3c64a0a2b58f11e8a87441c94defa066a5c35c06f4967d8e76448b9c21e224",
        strings: 1097,
        chars: 13647,
    },
    LpPin {
        id: "lp:gram.ba-koso.precisely-because",
        sha256: "6593ed3043673ba8ad3eac22d56a4dc35815d07dde90a48bcd3d7f137504f7f9",
        strings: 1119,
        chars: 14604,
    },
    LpPin {
        id: "lp:lex.suru.play-sport",
        sha256: "c000facc4e1ffd8049349f05199ff8d14269a112ef5e5067498fc99615dd6ae3",
        strings: 848,
        chars: 10501,
    },
    LpPin {
        id: "lp:lex.suru.cost",
        sha256: "a97b5c66ba7a850016502d39911bd485ad88570a1ec97cb7f3e1d917a67a1eee",
        strings: 733,
        chars: 9162,
    },
];

#[derive(Debug, Deserialize)]
struct Batch9Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch9Provenance,
    summary: Batch9Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch9Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch9Provenance {
    author_ids: Vec<String>,
    reviewer_id: String,
    reviewer_is_human_native_jp: bool,
    reviewer_is_blind_to_keys: bool,
    review_lease: String,
    review_fence: u64,
    review_verdicts_sha256: String,
    review_report_sha256: String,
    source_dispositions_sha256: String,
    source_content_sha256: String,
    source_manifest_sha256: String,
    legacy_prose_copied: bool,
    unquarantine_b9_to_quotative: UnquarantineB9ToQuotative,
}

#[derive(Debug, Deserialize)]
struct UnquarantineB9ToQuotative {
    applied_by: String,
    lease: String,
    fence: u64,
    file: String,
    merged_into_lp_id: String,
    merged_into_graph_ref: String,
    staged_target_graph_sha256: String,
    staged_target_content_sha256: String,
    lp_canonical_sha256: String,
    target_reviewer_id: String,
    target_review_verdicts_sha256: String,
    target_review_report_sha256: String,
    waiver_signed_by: String,
    waiver_decision: String,
    waiver_recommended_by: String,
}

#[derive(Debug, Deserialize)]
struct Batch9Summary {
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
    defect_lp_count: u64,
    accepted_sentence_count: u64,
    review_accepted_sentence_count: u64,
}

#[derive(Debug, Deserialize)]
struct Batch9Entry {
    file: String,
    rel_path: String,
    sha256: String,
    jlpt: String,
    disposition: String,
    merged_into_lp_id: Option<String>,
    merged_into_graph_ref: Option<String>,
    merge: Option<MergeMetadata>,
    other_lps_covering_part: Vec<OtherLpCoverage>,
    other_lps_covering_part_graph_refs: BTreeMap<String, String>,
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
    pack: String,
    graph_ref: String,
    graph_sha256: String,
    content_ref: String,
    content_sha256: String,
    lp_canonical_sha256: String,
    #[serde(default)]
    source_content_sha256: Option<String>,
    review_verdict: String,
    reviewer_id: String,
    review_verdicts_sha256: String,
    #[serde(default)]
    review_report_sha256: Option<String>,
    prompt_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct MergeMetadata {
    target_lp: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    target_pack_sha256: Option<String>,
    target_sentences: Vec<String>,
    #[serde(default)]
    target_review: Option<TargetReview>,
    #[serde(default)]
    not_practised: Vec<NotPractisedEntry>,
    #[serde(default)]
    also_needs: Vec<AlsoNeedsEntry>,
    #[serde(default)]
    covers_whole_table: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct NotPractisedEntry {
    owner: String,
    in_legacy_table: bool,
}

#[derive(Debug, Deserialize)]
struct AlsoNeedsEntry {
    lp: String,
    sentences: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct OtherLpCoverage {
    lp: String,
    covers: String,
    #[serde(default)]
    pack_sha256: Option<String>,
    sentences: Vec<String>,
    review: TargetReview,
}

#[derive(Debug, Deserialize)]
struct TargetReview {
    verdict: String,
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

#[derive(Clone, Copy)]
enum OverlapPolicy {
    KeepSupportPack,
    KeepBatch0,
    UnionBundles,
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
    let is_bridge_b = path.components().any(|c| c.as_os_str() == "bridge-b");
    let expected_digest = if is_bridge_b {
        "sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf"
    } else {
        "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334"
    };
    assert_eq!(
        top.get("edition_digest"),
        Some(&Value::String(expected_digest.to_owned())),
        "{}: edition_digest must be pinned on ratified edition",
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

fn build_merged_staged_graph(packs: &BTreeMap<&str, LpGraph>, policy: OverlapPolicy) -> LpGraph {
    let overlap_map: BTreeMap<&str, &str> = BATCH0_PLANNED_OVERLAPS.iter().copied().collect();
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut seen_overlaps = BTreeSet::new();

    for (&pack_name, graph) in packs {
        merged
            .external_scaffolds
            .extend(graph.external_scaffolds.iter().cloned());

        for (lp_id, node) in &graph.nodes {
            if let Some(existing) = merged.nodes.get_mut(lp_id) {
                let canonical_support = overlap_map
                    .get(lp_id.as_str())
                    .copied()
                    .unwrap_or_else(|| panic!("unexpected LP overlap `{lp_id}` in `{pack_name}`"));
                seen_overlaps.insert(lp_id.as_str().to_owned());
                let was_scaffold = existing.allow_as_temp_scaffold;
                match policy {
                    OverlapPolicy::KeepSupportPack => {
                        if pack_name == canonical_support {
                            *existing = node.clone();
                        }
                    }
                    OverlapPolicy::KeepBatch0 => {
                        if pack_name == "batch0" {
                            *existing = node.clone();
                        }
                    }
                    OverlapPolicy::UnionBundles => {
                        let mut existing_sets: BTreeSet<BTreeSet<LpId>> = existing
                            .prereqs
                            .iter()
                            .map(|b| b.required.clone())
                            .collect();
                        for b in &node.prereqs {
                            if existing_sets.insert(b.required.clone()) {
                                let mut cloned = b.clone();
                                cloned.bundle_id = format!("{pack_name}_{}", cloned.bundle_id);
                                existing.prereqs.push(cloned);
                            }
                        }
                    }
                }
                existing.allow_as_temp_scaffold |= was_scaffold || node.allow_as_temp_scaffold;
            } else {
                let mut cloned = node.clone();
                if pack_name == "bridge-b" {
                    cloned.edition = merged.edition_id.clone();
                }
                merged.nodes.insert(lp_id.clone(), cloned);
            }
        }

        for (prompt_id, prompt) in &graph.prompts {
            let prev = merged.prompts.insert(prompt_id.clone(), prompt.clone());
            assert!(
                prev.is_none(),
                "unexpected prompt ID collision `{prompt_id}` in `{pack_name}`"
            );
        }
    }

    let expected_overlaps: BTreeSet<String> = overlap_map.keys().map(|s| (*s).to_owned()).collect();
    assert_eq!(seen_overlaps, expected_overlaps);
    merged
}

fn build_simulated_approved_graph(source: &LpGraph) -> LpGraph {
    let mut sim = source.clone();
    let in_graph: BTreeSet<LpId> = sim.nodes.keys().cloned().collect();
    sim.external_scaffolds.clear();

    for node in sim.nodes.values_mut() {
        node.intro_spec.status = IntroStatus::Approved;
        node.intro_spec.reviewer_id = Some("sim-verifier".to_owned());
        let mut kept_bundles = Vec::new();
        for mut bundle in std::mem::take(&mut node.prereqs) {
            bundle.required.retain(|req| in_graph.contains(req));
            if !bundle.required.is_empty() {
                kept_bundles.push(bundle);
            }
        }
        node.prereqs = kept_bundles;
        if node.prereqs.is_empty() {
            node.root = Some(RootKind::AtomicUtterance);
        } else {
            node.root = None;
        }
    }

    for prompt in sim.prompts.values_mut() {
        prompt.status = ApprovalStatus::Approved;
        prompt.external_scaffolds.clear();
        prompt.required_support.retain(|s| in_graph.contains(s));
        prompt
            .scaffolded_support
            .retain(|s| prompt.required_support.contains(s));
        if sim
            .nodes
            .get(&prompt.target_lp)
            .is_some_and(|n| n.root == Some(RootKind::AtomicUtterance))
        {
            prompt.required_support.clear();
            prompt.scaffolded_support.clear();
        }
    }

    sim
}

fn load_batch9_dispositions(root: &Path) -> (String, Batch9Manifest) {
    let path = root.join("data/dispositions/batch9.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch9Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

#[test]
fn batch9_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch9_dispositions(&root);
    assert_no_local_paths(&raw, "batch9.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch9");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b10", "curator-b9-fixes"]);
    assert_eq!(prov.reviewer_id, "review-b9-fixes");
    assert_eq!(prov.review_lease, "lse_213");
    assert_eq!(prov.review_fence, 213);
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B9_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B9_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B9_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B9_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B9_SOURCE_MANIFEST_SHA256);
    let promo = &prov.unquarantine_b9_to_quotative;
    assert_eq!(promo.applied_by, "unquarantine-b7-b9");
    assert_eq!(promo.lease, "lse_168");
    assert_eq!(promo.fence, 168);
    assert_eq!(promo.file, B9_MERGE_TO_QUOT_FILE);
    assert_eq!(promo.merged_into_lp_id, "lp:gram.to.quotative");
    assert_eq!(promo.merged_into_graph_ref, P1_GRAPH_REF);
    assert_eq!(promo.staged_target_graph_sha256, P1_GRAPH_SHA256);
    assert_eq!(promo.staged_target_content_sha256, P1_CONTENT_SHA256);
    assert_eq!(promo.lp_canonical_sha256, P1_TO_QUOT_CANONICAL_SHA256);
    assert_eq!(promo.target_reviewer_id, "review-p1-fixes");
    assert_eq!(
        promo.target_review_verdicts_sha256,
        P1_REVIEW_VERDICTS_SHA256
    );
    assert_eq!(promo.target_review_report_sha256, P1_REVIEW_REPORT_SHA256);
    assert_eq!(promo.waiver_signed_by, "kg-head-2");
    assert_eq!(promo.waiver_decision, "DEC-3");
    assert_eq!(promo.waiver_recommended_by, "review-b10");

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 25);
    assert_eq!(sum.split_sources_total, 3);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 25);
    assert_eq!(sum.staged_lp_count, 25);
    assert_eq!(sum.review_accepted_lp_count, 25);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.defect_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 100);
    assert_eq!(sum.review_accepted_sentence_count, 100);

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
    let split_quar = 0_u64;
    let mut merged_acc = 0_u64;
    let merged_quar = 0_u64;
    let mut split_files = BTreeSet::new();
    let mut quarantined_files = BTreeSet::new();
    let mut seen_locks: BTreeSet<(&str, u64, &str)> = BTreeSet::new();
    let mut other_lp_files = BTreeSet::new();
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
        if B9_REPAIRED_V2_FILES.contains(&entry.file.as_str()) {
            assert_eq!(entry.author_ids, vec!["curator-b10", "curator-b9-fixes"]);
            assert_eq!(entry.reviewer_id, "review-b9-fixes");
            assert_eq!(entry.review_verdicts_sha256, B9_REVIEW_VERDICTS_SHA256);
        } else if entry.file == B9_QUAR_SURU_COST_FILE {
            assert_eq!(entry.author_ids, vec!["curator-b10", "curator-d22-orphans"]);
            assert_eq!(entry.reviewer_id, "review-b10");
            assert_eq!(entry.review_verdicts_sha256, B9_V1_REVIEW_VERDICTS_SHA256);
        } else {
            assert_eq!(entry.author_ids, vec!["curator-b10"]);
            assert_eq!(entry.reviewer_id, "review-b10");
            assert_eq!(entry.review_verdicts_sha256, B9_V1_REVIEW_VERDICTS_SHA256);
        }
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert!(entry.exclusion_approval.is_none(), "{}", entry.file);
        if !matches!(
            entry.file.as_str(),
            B9_MERGE_TO_QUOT_FILE | B9_MERGE_KAWARI_EXCHANGE_FILE | B9_QUAR_SURU_COST_FILE
        ) {
            assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
        }
        assert_eq!(
            entry.descendant_lp_verdicts.len(),
            entry.descendant_lp_ids.len(),
            "{}",
            entry.file
        );

        for lid in &entry.descendant_lp_ids {
            assert!(seen_lps.insert(lid.as_str()), "duplicate LP {lid}");
        }

        match entry.status.as_str() {
            "accepted" => {
                accepted += 1;
                assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
                assert!(entry.ready_for_publish_batch_strict, "{}", entry.file);
                assert!(entry.quarantine_reason.is_none(), "{}", entry.file);
                assert!(entry.owed_descendant_lp_ids.is_empty(), "{}", entry.file);
                assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));
            }
            "quarantined" => {
                quarantined += 1;
                assert!(!entry.ready_for_publish_batch_strict, "{}", entry.file);
                let reason = entry
                    .quarantine_reason
                    .as_deref()
                    .expect("quarantine_reason");
                assert!(
                    reason.contains("review-b10") && reason.contains("#362"),
                    "{}: quarantine_reason must cite review-b10 #362: {reason}",
                    entry.file
                );
                quarantined_files.insert(entry.file.as_str());
            }
            other => panic!("unexpected status {other:?} on {}", entry.file),
        }

        match entry.disposition.as_str() {
            "imported" => {
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                assert!(entry.merge.is_none(), "{}", entry.file);
                if entry.status == "accepted" {
                    imported_acc += 1;
                } else {
                    imported_quar += 1;
                    assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
                    match entry.file.as_str() {
                        B9_QUAR_SURU_DO_FILE => {
                            assert_eq!(
                                entry.owed_descendant_lp_ids,
                                vec!["lp:gram.ga-suru.sense", "lp:gram.koto-ni-suru.decide-to"]
                            );
                            assert_eq!(
                                entry
                                    .descendant_lp_verdicts
                                    .get("lp:lex.suru.play-sport")
                                    .map(String::as_str),
                                Some("accept")
                            );
                        }
                        B9_QUAR_SURU_COST_FILE => {
                            assert_eq!(
                                entry.owed_descendant_lp_ids,
                                vec!["lp:lex.suru.time-passes"]
                            );
                            assert_eq!(
                                entry
                                    .descendant_lp_verdicts
                                    .get("lp:lex.suru.cost")
                                    .map(String::as_str),
                                Some("accept")
                            );
                        }
                        other => panic!("unexpected quarantined imported entry {other}"),
                    }
                }
            }
            "split_imported" => {
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
                assert!(entry.merge.is_none(), "{}", entry.file);
                assert_eq!(entry.descendant_lp_ids.len(), 2, "{}", entry.file);
                assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));
                split_files.insert(entry.file.as_str());
                split_acc += 1;
            }
            "merged_into" => {
                assert!(entry.descendant_lp_ids.is_empty(), "{}", entry.file);
                let target_lp = entry.merged_into_lp_id.as_deref().expect("target_lp");
                let merge = entry.merge.as_ref().expect("merge metadata");
                assert_eq!(merge.target_lp, target_lp);
                assert_eq!(merge.target_sentences.len(), 4);
                match entry.file.as_str() {
                    B9_MERGE_DE_DEKIRU_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(target_lp, "lp:colloc.dekite-iru.be-made-of");
                        assert_eq!(
                            entry.merged_into_graph_ref.as_deref(),
                            Some("data/staged/p3/lp-graph.json")
                        );
                        assert_eq!(
                            merge.target_pack_sha256.as_deref(),
                            Some(P3_SOURCE_CONTENT_SHA256)
                        );
                        let tr = merge.target_review.as_ref().expect("p3 target_review");
                        assert_eq!(tr.verdict, "accept");
                        assert_eq!(tr.sha256, P3_REVIEW_REPORT_SHA256);
                        merged_acc += 1;
                    }
                    B9_MERGE_TO_QUOT_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(entry.disposition_verdict, "accept");
                        assert_eq!(target_lp, "lp:gram.to.quotative");
                        assert_eq!(entry.merged_into_graph_ref.as_deref(), Some(P1_GRAPH_REF));
                        assert_eq!(
                            merge.target_pack_sha256.as_deref(),
                            Some(P1_SOURCE_CONTENT_SHA256)
                        );
                        let tr = merge.target_review.as_ref().expect("p1 target_review");
                        assert_eq!(tr.verdict, "accept");
                        assert_eq!(tr.sha256, P1_REVIEW_REPORT_SHA256);
                        assert_eq!(merge.not_practised.len(), 1);
                        assert!(merge.not_practised[0].in_legacy_table);
                        assert!(
                            merge.not_practised[0]
                                .owner
                                .contains("kg-head-2 waived the non-言う matrix-verb gap")
                        );
                        assert!(merge.not_practised[0].owner.contains("DEC-3"));
                        assert!(merge.not_practised[0].owner.contains("P1 v3"));
                        assert_eq!(entry.staged_target_refs.len(), 1);
                        let tref = &entry.staged_target_refs[0];
                        assert_eq!(tref.lp_id, target_lp);
                        assert_eq!(tref.pack, "p1");
                        assert_eq!(tref.graph_ref, P1_GRAPH_REF);
                        assert_eq!(tref.graph_sha256, P1_LIVE_GRAPH_SHA256);
                        assert_eq!(tref.content_ref, P1_CONTENT_REF);
                        assert_eq!(tref.content_sha256, P1_LIVE_CONTENT_SHA256);
                        assert_eq!(tref.lp_canonical_sha256, P1_LIVE_TO_QUOT_CANONICAL_SHA256);
                        assert_eq!(
                            tref.source_content_sha256.as_deref(),
                            Some(P1_SOURCE_CONTENT_SHA256)
                        );
                        assert_eq!(tref.review_verdict, "accept");
                        assert_eq!(tref.reviewer_id, "review-p1-fixes");
                        assert_eq!(tref.review_verdicts_sha256, P1_REVIEW_VERDICTS_SHA256);
                        assert_eq!(
                            tref.review_report_sha256.as_deref(),
                            Some(P1_REVIEW_REPORT_SHA256)
                        );
                        assert_eq!(tref.prompt_ids.len(), 4);
                        merged_acc += 1;
                    }
                    B9_MERGE_KAWARI_EXCHANGE_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(entry.disposition_verdict, "accept");
                        assert_eq!(target_lp, "lp:gram.kawari-ni.trade-off");
                        assert_eq!(entry.merged_into_graph_ref.as_deref(), Some(B9_GRAPH_REF));
                        assert_eq!(merge.scope.as_deref(), Some("this_batch"));
                        assert_eq!(merge.covers_whole_table, Some(false));
                        assert_eq!(merge.not_practised.len(), 1);
                        assert!(merge.not_practised[0].in_legacy_table);
                        assert!(merge.not_practised[0].owner.contains("DEC-1"));
                        let also_lps: Vec<&str> =
                            merge.also_needs.iter().map(|a| a.lp.as_str()).collect();
                        assert_eq!(
                            also_lps,
                            vec![
                                "lp:gram.kawari-ni.in-return",
                                "lp:gram.kawari-ni.in-place-of",
                            ]
                        );
                        for also in &merge.also_needs {
                            assert_eq!(also.sentences.len(), 4);
                        }
                        assert_eq!(entry.staged_target_refs.len(), 3);
                        for tref in &entry.staged_target_refs {
                            assert_eq!(tref.pack, "batch9");
                            assert_eq!(tref.graph_ref, B9_GRAPH_REF);
                            assert_eq!(tref.graph_sha256, B9_GRAPH_SHA256);
                            assert_eq!(tref.content_ref, B9_CONTENT_REF);
                            assert_eq!(tref.content_sha256, B9_CONTENT_SHA256);
                            assert_eq!(
                                tref.source_content_sha256.as_deref(),
                                Some(B9_SOURCE_CONTENT_SHA256)
                            );
                            assert_eq!(tref.review_verdict, "accept");
                            assert_eq!(tref.prompt_ids.len(), 4);
                        }
                        assert_eq!(
                            entry.covered_by_files,
                            vec![
                                "代わりに (in return).yaml",
                                "代わりに (instead of choosing).yaml",
                                "代わりに (instead of in return for).yaml",
                            ]
                        );
                        merged_acc += 1;
                    }
                    other => panic!("unexpected merged_into entry {other}"),
                }
            }
            other => panic!("unexpected disposition {other:?} on {}", entry.file),
        }

        if !entry.other_lps_covering_part.is_empty() {
            other_lp_files.insert(entry.file.as_str());
            assert_eq!(entry.other_lps_covering_part.len(), 1, "{}", entry.file);
            let other = &entry.other_lps_covering_part[0];
            assert!(!other.covers.is_empty(), "{}", entry.file);
            assert_eq!(other.sentences.len(), 4, "{}", entry.file);
            assert_eq!(other.review.verdict, "accept", "{}", entry.file);
            match entry.file.as_str() {
                B9_MERGE_DE_DEKIRU_FILE => {
                    assert_eq!(other.lp, "lp:gram.de.material");
                    assert_eq!(other.pack_sha256.as_deref(), Some(P3_SOURCE_CONTENT_SHA256));
                    assert_eq!(other.review.sha256, P3_REVIEW_REPORT_SHA256);
                    assert_eq!(
                        entry
                            .other_lps_covering_part_graph_refs
                            .get("lp:gram.de.material")
                            .map(String::as_str),
                        Some("data/staged/p3/lp-graph.json")
                    );
                }
                B9_QUAR_SURU_DO_FILE => {
                    assert_eq!(other.lp, "lp:lex.suru.do");
                    assert_eq!(
                        other.pack_sha256.as_deref(),
                        Some(BRIDGE_B_SOURCE_CONTENT_SHA256)
                    );
                    assert_eq!(other.review.sha256, BRIDGE_B_REVIEW_REPORT_SHA256);
                    assert_eq!(
                        entry
                            .other_lps_covering_part_graph_refs
                            .get("lp:lex.suru.do")
                            .map(String::as_str),
                        Some("data/staged/bridge-b/lp-graph.json")
                    );
                }
                B9_QUAR_SURU_COST_FILE => {
                    assert_eq!(other.lp, "lp:lex.suru.time-passes");
                    assert_eq!(
                        entry
                            .other_lps_covering_part_graph_refs
                            .get("lp:lex.suru.time-passes")
                            .map(String::as_str),
                        Some("data/staged/d22-orphans/lp-graph.json")
                    );
                }
                unexpected => panic!("unexpected other_lps_covering_part on {unexpected}"),
            }
        } else {
            assert!(
                entry.other_lps_covering_part_graph_refs.is_empty(),
                "{}",
                entry.file
            );
        }

        for lock in &entry.merge_locks {
            assert!(!lock.file.is_empty());
            assert!(lock.batch > 0);
            assert!(lock.verified_on_disk_and_plan);
            assert_lower_sha256(&lock.sha256, &lock.file);
            assert!(
                seen_locks.insert((lock.file.as_str(), lock.batch, lock.sha256.as_str())),
                "duplicate merge_lock on {}",
                lock.file
            );
        }
    }

    assert_eq!(accepted, 25);
    assert_eq!(quarantined, 0);
    assert_eq!(imported_acc, 19);
    assert_eq!(imported_quar, 0);
    assert_eq!(split_acc, 3);
    assert_eq!(split_quar, 0);
    assert_eq!(merged_acc, 3);
    assert_eq!(merged_quar, 0);
    assert_eq!(seen_lps.len(), 25);
    assert_eq!(
        split_files,
        BTreeSet::from([
            B9_SPLIT_CHUUI_FILE,
            B9_SPLIT_KIKOERU_FILE,
            B9_SPLIT_WO_MOTTE_FILE,
        ])
    );
    assert!(quarantined_files.is_empty());
    assert_eq!(
        other_lp_files,
        BTreeSet::from([
            B9_MERGE_DE_DEKIRU_FILE,
            B9_QUAR_SURU_COST_FILE,
            B9_QUAR_SURU_DO_FILE,
        ])
    );
    assert_eq!(
        seen_locks,
        BTreeSet::from([(
            "[Verb-よう]にする (to make an effort to establish a habit).yaml",
            19,
            "62b33d824cf00d8bdcdd1432e57ee1afe33e98884068e6b11e3c6b5a56c72fbb",
        )])
    );

    for prior_rel in [
        "data/dispositions/batch0.json",
        "data/dispositions/batch1.json",
        "data/dispositions/batch2.json",
        "data/dispositions/batch3.json",
        "data/dispositions/batch4.json",
        "data/dispositions/batch8.json",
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
fn batch9_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch9_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let target = AuditTarget {
        captured_at: "2026-12-27T09:45:00Z".to_owned(),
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
        manifest_ref: "data/dispositions/batch9.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch9.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch9-row1-test".to_owned()),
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
        source: "memory://batch9-row1-test.json".to_owned(),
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
    let b3_raw = fs::read_to_string(root.join("data/dispositions/batch3.json")).expect("b3");
    let b4_raw = fs::read_to_string(root.join("data/dispositions/batch4.json")).expect("b4");
    let b8_raw = fs::read_to_string(root.join("data/dispositions/batch8.json")).expect("b8");
    let b0: PriorManifest = serde_json::from_str(&b0_raw).expect("parse b0");
    let b1: PriorManifest = serde_json::from_str(&b1_raw).expect("parse b1");
    let b2: PriorManifest = serde_json::from_str(&b2_raw).expect("parse b2");
    let b3: PriorManifest = serde_json::from_str(&b3_raw).expect("parse b3");
    let b4: PriorManifest = serde_json::from_str(&b4_raw).expect("parse b4");
    let b8: PriorManifest = serde_json::from_str(&b8_raw).expect("parse b8");
    for prior in [&b0, &b1, &b2, &b3, &b4, &b8] {
        assert_eq!(prior.summary.denominator, LEGACY_YAML_DENOMINATOR);
    }

    let combined_audited = b0.summary.audited_dispositions
        + b1.summary.audited_dispositions
        + b2.summary.audited_dispositions
        + b3.summary.audited_dispositions
        + b4.summary.audited_dispositions
        + b8.summary.audited_dispositions
        + sum.audited_dispositions;
    let combined_quarantined = b0.summary.quarantined
        + b1.summary.quarantined
        + b2.summary.quarantined
        + b3.summary.quarantined
        + b4.summary.quarantined
        + b8.summary.quarantined
        + sum.quarantined;
    let combined_excluded = b0.summary.excluded_approved
        + b1.summary.excluded_approved
        + b2.summary.excluded_approved
        + b3.summary.excluded_approved
        + b4.summary.excluded_approved
        + b8.summary.excluded_approved
        + sum.excluded_approved;
    let combined_strict = b0.summary.strict_imported_complete
        + b1.summary.strict_imported_complete
        + b2.summary.strict_imported_complete
        + b3.summary.strict_imported_complete
        + b4.summary.strict_imported_complete
        + b8.summary.strict_imported_complete
        + sum.strict_imported_complete;
    let combined_splits = b0.summary.split_sources_total
        + b1.summary.split_sources_total
        + b2.summary.split_sources_total
        + b3.summary.split_sources_total
        + b4.summary.split_sources_total
        + b8.summary.split_sources_total
        + sum.split_sources_total;
    let combined_splits_complete = b0.summary.split_sources_complete
        + b1.summary.split_sources_complete
        + b2.summary.split_sources_complete
        + b3.summary.split_sources_complete
        + b4.summary.split_sources_complete
        + b8.summary.split_sources_complete
        + sum.split_sources_complete;
    assert_eq!(combined_audited, 175);
    assert_eq!(combined_quarantined, 0);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 174);
    assert_eq!(combined_splits, 35);
    assert_eq!(combined_splits_complete, combined_splits);

    let mut all_authors: BTreeSet<String> = BTreeSet::new();
    for prior_authors in [
        b0.provenance.author_ids,
        b1.provenance.author_ids,
        b2.provenance.author_ids,
        b3.provenance.author_ids,
        b4.provenance.author_ids,
        b8.provenance.author_ids,
        manifest.provenance.author_ids.clone(),
    ] {
        all_authors.extend(prior_authors);
    }
    let combined_authors: Vec<String> = all_authors.into_iter().collect();

    let mut combined_exclusions = Vec::new();
    combined_exclusions.extend(b0.exclusions);
    combined_exclusions.extend(b1.exclusions);
    combined_exclusions.extend(b2.exclusions);
    combined_exclusions.extend(b3.exclusions);
    combined_exclusions.extend(b4.exclusions);
    combined_exclusions.extend(b8.exclusions);
    combined_exclusions.extend(manifest.exclusions.clone());

    let combined_digest_doc = json!({
        "batch0_sha256": sha256_hex(b0_raw.as_bytes()),
        "batch1_sha256": sha256_hex(b1_raw.as_bytes()),
        "batch2_sha256": sha256_hex(b2_raw.as_bytes()),
        "batch3_sha256": sha256_hex(b3_raw.as_bytes()),
        "batch4_sha256": sha256_hex(b4_raw.as_bytes()),
        "batch8_sha256": sha256_hex(b8_raw.as_bytes()),
        "batch9_sha256": manifest_sha,
    });
    let combined_uri = "memory://combined-batch0-1-2-3-4-8-9.json";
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
            bundle_id: Some("combined-b0-b1-b2-b3-b4-b8-b9-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b10".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b1-b2-b3-b4-b8-b9-row1-test.json".to_owned(),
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
    assert_eq!(cr1.numerator, Some(175));
    assert_eq!(cr1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(cr1.strict_imported, Some(174));
    assert_eq!(cr1.quarantined, Some(0));
    assert_eq!(cr1.excluded_approved, Some(1));
    // floor(350 * 175 / 1374) = floor(61250 / 1374) = 44 centipoints = 0.44 pts.
    assert!((cr1.earned_points - 0.63).abs() < 1e-12);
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
fn batch9_lp_graph_audits_cleanly_is_disjoint_and_has_zero_cycles_standalone_and_joined() {
    let root = repo_root();
    let (_, manifest) = load_batch9_dispositions(&root);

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
    assert_eq!(expected_lp_origin.len(), 25);

    let graph_path = root.join("data/staged/batch9/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read batch9 lp-graph.json");
    for excluded_id in QUARANTINED_FILE_LP_IDS {
        let slug = excluded_id.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !raw.contains(&format!("st:b9.{slug}/")),
            "excluded sentence leaked into lp-graph.json: {excluded_id}"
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
    assert_eq!(graph.nodes.len(), 25);
    assert_eq!(graph.prompts.len(), 100);

    for excluded_id in QUARANTINED_FILE_LP_IDS {
        assert!(
            !graph.nodes.contains_key(&LpId::from(excluded_id)),
            "excluded LP present as staged node: {excluded_id}"
        );
    }

    let mut temp_scaffold_nodes = BTreeSet::new();
    let mut n1_tail_nodes = BTreeSet::new();
    let mut unmarked_honorific_nodes = BTreeSet::new();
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
            Some("review-b9-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        let expected_author_id = match lid.as_str() {
            "lp:lex.suru.cost" | "lp:lex.suru.play-sport" => "curator-b10",
            _ => "curator-b10 (opus-5.6-high)",
        };
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some(expected_author_id),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch9/content.json#{lid}#intro").as_str()),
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
        if matches!(lid.as_str(), "lp:lex.suru.cost" | "lp:lex.suru.play-sport") {
            assert_eq!(sp.disposition, "candidate", "{lid}");
            assert_eq!(sp.data_card_ref, "none", "{lid}");
        } else {
            assert_eq!(&sp.legacy_sha256, expected_sha, "{lid}");
            assert_eq!(&sp.disposition, expected_disp, "{lid}");
            assert_eq!(sp.data_card_ref, "data/dispositions/batch9.json", "{lid}");
        }
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );

        if node.band == Band::N1 {
            assert!(node.is_tail, "N1 LP must preserve is_tail=true: {lid}");
            n1_tail_nodes.insert(lid.as_str());
        } else {
            assert!(!node.is_tail, "non-N1 LP should have is_tail=false: {lid}");
        }

        if node.allow_as_temp_scaffold {
            temp_scaffold_nodes.insert(lid.as_str());
        }
        match node.register_profile.referent_honorification {
            ReferentHonorification::None => {}
            ReferentHonorification::Unmarked => {
                unmarked_honorific_nodes.insert(lid.as_str());
            }
            other => panic!("unexpected LP-level honorific {other:?} on {lid}"),
        }

        for conf in &node.confusables {
            match conf.direction {
                ConfusableDirection::Symmetric => {
                    symmetric_edges += 1;
                    let target_node = graph.nodes.get(&conf.target).unwrap_or_else(|| {
                        panic!(
                            "symmetric confusable {lid} -> {} escapes batch9",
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
        n1_tail_nodes,
        BTreeSet::from([
            "lp:gram.ba-koso.precisely-because",
            "lp:gram.koto-tote.excuse-reason",
            "lp:gram.ni-itatte.only-when-it-came-to",
            "lp:gram.to-ittara.speaking-of-awe",
            "lp:gram.wo-motte.as-of",
            "lp:gram.wo-motte.by-means-of",
        ])
    );
    assert_eq!(
        temp_scaffold_nodes,
        BTreeSet::from(["lp:lex.kikoeru.be-audible"])
    );
    assert_eq!(
        unmarked_honorific_nodes,
        BTreeSet::from([
            "lp:gram.koto-tote.excuse-reason",
            "lp:gram.wo-motte.by-means-of",
        ])
    );
    assert_eq!(symmetric_edges, 14);
    assert_eq!(unidirectional_edges, 92);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    assert_eq!(graph.external_scaffolds.len(), 463);
    assert!(
        graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch9 must preserve ext:lp:morph.renyou.conjunctive for ni-itatte/delayed_1"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch9");
    assert!(default_report.rubric_eligible);
    assert!(!default_report.passed);
    assert!(default_report.fires_cap_89());
    assert_eq!(default_report.edition.as_str(), "v1.1.0");
    assert_eq!(
        default_report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(default_report.report.summary.total_lps, 25);
    assert_eq!(default_report.report.summary.unscaffolded_lps, 0);
    assert!(default_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&default_report.report.blockers, "batch9-default");

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let strict_report = audit_graph_file(&graph_path, &strict_cfg)
        .expect("strict audit_graph_file should succeed for batch9");
    assert!(strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert!(strict_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch9-strict");

    let sim_standalone = build_simulated_approved_graph(&graph);
    let sim_standalone_report = audit_graph(&sim_standalone, &strict_cfg);
    assert!(sim_standalone_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(
        &sim_standalone_report.report.blockers,
        "batch9-sim-approved-standalone",
    );
    assert_eq!(
        sim_standalone_report.report.summary.bootstrapped_lps, 25,
        "simulated-approved batch9 standalone should bootstrap 25/25 LPs"
    );

    let mut planted_standalone = sim_standalone.clone();
    let id_a = LpId::from("lp:gram.ba-koso.precisely-because");
    let id_b = LpId::from("lp:gram.to.and");
    planted_standalone.nodes.get_mut(&id_a).unwrap().root = None;
    planted_standalone.nodes.get_mut(&id_b).unwrap().root = None;
    planted_standalone
        .nodes
        .get_mut(&id_a)
        .unwrap()
        .prereqs
        .push(kg_graph::PrereqBundle {
            bundle_id: "planted".to_owned(),
            required: BTreeSet::from([id_b.clone()]),
            rationale_tag: None,
        });
    planted_standalone
        .nodes
        .get_mut(&id_b)
        .unwrap()
        .prereqs
        .push(kg_graph::PrereqBundle {
            bundle_id: "planted".to_owned(),
            required: BTreeSet::from([id_a.clone()]),
            rationale_tag: None,
        });
    let planted_report = audit_graph(&planted_standalone, &strict_cfg);
    assert!(
        planted_report
            .draft_structural_cycles
            .iter()
            .any(|c| c.members == vec![id_a.clone(), id_b.clone()]
                && c.cycle_kind == CycleKind::Prereq),
        "planted cycle must be caught in draft_structural_cycles"
    );
    assert!(
        planted_report
            .report
            .blockers
            .iter()
            .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. })),
        "planted cycle must be caught as UnsatisfiableAndOrCycle under simulated approval"
    );

    let mut staged_graphs: BTreeMap<&str, LpGraph> = BTreeMap::new();
    let mut raw_lp_count = graph.nodes.len();
    let mut unique_lps: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let mut unique_prompts: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();

    for pack in EXISTING_STAGED_PACKS {
        let prior =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        for lid in graph.nodes.keys() {
            assert!(
                !prior.nodes.contains_key(lid),
                "b9/{pack} LP overlap: {lid}"
            );
        }
        for excluded_id in QUARANTINED_FILE_LP_IDS {
            assert!(
                !prior.nodes.contains_key(&LpId::from(excluded_id)),
                "b9-excluded/{pack} LP overlap: {excluded_id}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b9/{pack} prompt overlap: {pid}"
            );
        }
        raw_lp_count += prior.nodes.len();
        unique_lps.extend(prior.nodes.keys().cloned());
        unique_prompts.extend(prior.prompts.keys().cloned());
        staged_graphs.insert(pack, prior);
    }

    assert_eq!(raw_lp_count, 313);
    assert_eq!(unique_lps.len(), 309);
    assert_eq!(unique_prompts.len(), 1252);

    let mut all_14_packs = staged_graphs.clone();
    all_14_packs.insert("batch9", graph.clone());
    for (label, policy) in [
        ("keep_support_pack", OverlapPolicy::KeepSupportPack),
        ("keep_batch0", OverlapPolicy::KeepBatch0),
        ("union_bundles", OverlapPolicy::UnionBundles),
    ] {
        let merged = build_merged_staged_graph(&all_14_packs, policy);
        assert_eq!(merged.nodes.len(), 309, "{label} unique LP count");
        assert_eq!(merged.prompts.len(), 1252, "{label} unique prompt count");
        assert!(
            detect_draft_cycles(&merged).is_empty(),
            "merged 14-pack graph ({label}) has draft structural cycles"
        );
        let merged_audit = audit_graph(&merged, &strict_cfg);
        assert!(
            merged_audit.draft_structural_cycles.is_empty(),
            "{label}: unexpected draft_structural_cycles"
        );
        assert_no_structural_or_cycle_blockers(&merged_audit.report.blockers, label);
    }

    let merged_keep = build_merged_staged_graph(&all_14_packs, OverlapPolicy::KeepSupportPack);
    let sim_joined = build_simulated_approved_graph(&merged_keep);
    let sim_joined_report = audit_graph(&sim_joined, &strict_cfg);
    assert!(sim_joined_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(
        &sim_joined_report.report.blockers,
        "joined-14-sim-approved",
    );
    assert_eq!(
        sim_joined_report.report.summary.bootstrapped_lps, 309,
        "simulated-approved joined 14-pack graph should bootstrap 309/309 LPs"
    );

    let mut planted_joined = sim_joined.clone();
    let cross_a = LpId::from("lp:gram.de.material");
    let cross_b = LpId::from("lp:gram.to.and");
    planted_joined.nodes.get_mut(&cross_a).unwrap().root = None;
    planted_joined.nodes.get_mut(&cross_b).unwrap().root = None;
    planted_joined.nodes.get_mut(&cross_a).unwrap().prereqs = vec![kg_graph::PrereqBundle {
        bundle_id: "planted_cross".to_owned(),
        required: BTreeSet::from([cross_b.clone()]),
        rationale_tag: None,
    }];
    planted_joined.nodes.get_mut(&cross_b).unwrap().prereqs = vec![kg_graph::PrereqBundle {
        bundle_id: "planted_cross".to_owned(),
        required: BTreeSet::from([cross_a.clone()]),
        rationale_tag: None,
    }];
    let planted_joined_report = audit_graph(&planted_joined, &strict_cfg);
    assert!(
        planted_joined_report
            .draft_structural_cycles
            .iter()
            .any(|c| c.members == vec![cross_a.clone(), cross_b.clone()]
                && c.cycle_kind == CycleKind::Prereq),
        "planted cross-pack cycle must be caught in draft_structural_cycles"
    );
    assert!(
        planted_joined_report
            .report
            .blockers
            .iter()
            .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. })),
        "planted cross-pack cycle must be caught as UnsatisfiableAndOrCycle"
    );

    let d22_orphans_graph =
        load_and_roundtrip_graph(&root.join("data/staged/d22-orphans/lp-graph.json"));
    let resolve_staged = |graph_ref: &str| -> &LpGraph {
        match graph_ref {
            P1_GRAPH_REF => &staged_graphs["p1"],
            "data/staged/p3/lp-graph.json" => &staged_graphs["p3"],
            "data/staged/bridge-b/lp-graph.json" => &staged_graphs["bridge-b"],
            "data/staged/d22-orphans/lp-graph.json" => &d22_orphans_graph,
            B9_GRAPH_REF => &graph,
            other => panic!("unexpected staged graph ref {other}"),
        }
    };

    let mut accepted_merges = 0_usize;
    for entry in manifest
        .files
        .iter()
        .filter(|e| e.disposition == "merged_into" && e.status == "accepted")
    {
        accepted_merges += 1;
        let graph_ref = entry
            .merged_into_graph_ref
            .as_deref()
            .expect("merged_into_graph_ref");
        let target_graph = resolve_staged(graph_ref);
        let tid = entry.merged_into_lp_id.as_deref().expect("target_lp");
        let tid_key = LpId::from(tid);
        assert!(
            target_graph.nodes.contains_key(&tid_key),
            "{}: missing target LP {tid} in {graph_ref}",
            entry.file
        );
        for sid in &entry.merge.as_ref().expect("merge").target_sentences {
            let prompt = target_graph
                .prompts
                .get(&PromptId::from(sid.as_str()))
                .unwrap_or_else(|| {
                    panic!(
                        "{}: missing target sentence {sid} in {graph_ref}",
                        entry.file
                    )
                });
            assert_eq!(prompt.target_lp, tid_key, "{sid}");
        }
        for tref in &entry.staged_target_refs {
            let tref_graph = resolve_staged(&tref.graph_ref);
            let tref_lp_key = LpId::from(tref.lp_id.as_str());
            assert!(
                tref_graph.nodes.contains_key(&tref_lp_key),
                "{}: missing staged_target_refs LP {} in {}",
                entry.file,
                tref.lp_id,
                tref.graph_ref
            );
            for pid in &tref.prompt_ids {
                let prompt = tref_graph
                    .prompts
                    .get(&PromptId::from(pid.as_str()))
                    .unwrap_or_else(|| {
                        panic!(
                            "{}: missing staged_target_refs prompt {pid} in {}",
                            entry.file, tref.graph_ref
                        )
                    });
                assert_eq!(prompt.target_lp, tref_lp_key, "{pid}");
            }
        }
    }
    assert_eq!(accepted_merges, 3);

    for entry in &manifest.files {
        for other in &entry.other_lps_covering_part {
            let graph_ref = entry
                .other_lps_covering_part_graph_refs
                .get(&other.lp)
                .map(String::as_str)
                .unwrap_or_else(|| {
                    panic!(
                        "{}: missing other_lps_covering_part_graph_refs for {}",
                        entry.file, other.lp
                    )
                });
            let target_graph = resolve_staged(graph_ref);
            let tid_key = LpId::from(other.lp.as_str());
            assert!(
                target_graph.nodes.contains_key(&tid_key),
                "{}: missing other_lps_covering_part LP {} in {graph_ref}",
                entry.file,
                other.lp
            );
            for sid in &other.sentences {
                let prompt = target_graph
                    .prompts
                    .get(&PromptId::from(sid.as_str()))
                    .unwrap_or_else(|| {
                        panic!(
                            "{}: missing other_lps_covering_part sentence {sid} in {graph_ref}",
                            entry.file
                        )
                    });
                assert_eq!(prompt.target_lp, tid_key, "{sid}");
            }
        }
    }
}

#[test]
fn batch9_staged_content_matches_pinned_verbatim_opus_digests_form_lps_and_renyou_rules() {
    const RENYOU_CONJ: &str = "lp:morph.renyou.conjunctive";

    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch9/content.json"))
        .expect("read batch9 content.json");
    assert_no_local_paths(&content_raw, "batch9 content.json");
    for excluded_id in QUARANTINED_FILE_LP_IDS {
        let slug = excluded_id.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !content_raw.contains(&format!("st:b9.{slug}/")),
            "excluded sentence leaked into content.json: {excluded_id}"
        );
    }

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch9 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch9-content/v2");
    assert_eq!(doc["batch"], "batch9");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_25_of_25"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["excluded_defect_lp_ids"], json!([]));
    assert_eq!(
        doc["excluded_quarantined_file_lp_ids"],
        json!(QUARANTINED_FILE_LP_IDS)
    );
    let quar_meta = doc["quarantined_file_lps"]
        .as_array()
        .expect("quarantined_file_lps array");
    assert!(quar_meta.is_empty());

    let crosswalk = doc["id_crosswalk"].as_array().expect("id_crosswalk array");
    assert_eq!(crosswalk.len(), 106);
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
    assert_eq!(
        prov["author_ids"],
        json!(["curator-b10", "curator-b9-fixes"])
    );
    assert_eq!(prov["reviewer_id"], "review-b9-fixes");
    assert_eq!(prov["review_lease"], "lse_213");
    assert_eq!(prov["review_fence"], 213);
    assert_eq!(prov["source_content_sha256"], B9_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B9_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B9_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B9_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 23);
    assert_eq!(prov["sentences_count"], 92);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "488b2e0cc9dff40f99152c23d323335d0e8927ef258590b604c96f1863abcf40"
    );
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B9_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B9_ID_CROSSWALK_SHA256
    );
    assert!(prov["pack_wide_findings_notes"]["PW-B9-1"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B9-2"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B9-3"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B9-6"].is_string());

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B9_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B9_ID_CROSSWALK_SHA256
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
        EXPECTED_B9_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 24_446);
    assert_eq!(char_count, 301_196);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B9_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch9/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut conjunctive_slots: Vec<(String, String)> = Vec::new();
    let mut conjunctive_support_sents: Vec<String> = Vec::new();
    let mut form_lps_desu_slots = 0_usize;
    let mut form_only_support_entries = 0_usize;

    for (lp, pin) in lps.iter().zip(EXPECTED_B9_LP_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            lp["intro_spec"]["author_id"].as_str(),
            Some("curator-b10 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            pin.sha256,
            "batch9 canonical SHA drift on {lid}"
        );
        if matches!(lid, "lp:lex.suru.cost" | "lp:lex.suru.play-sport") {
            assert!(
                prov["per_lp_canonical_sha256"].get(lid).is_none(),
                "batch9 provenance per-LP sha unexpected for promoted {lid}"
            );
        } else {
            let expected_prov_sha = match lid {
                "lp:gram.ba-koso.precisely-because" => "b77ba416a310d74c6532c6f6a66d6bdf4168edce921a19cbbe9879da907a9edf",
                "lp:gram.kawari-ni.in-place-of" => "6dac1ae185c3e584f5597fa4dabda2857f779b1bed778ef22b04bcbb7f6ee318",
                "lp:gram.kawari-ni.in-return" => "9d8d080e291b81adaa92ae9722b6531c6ec4ab9377346ba8ca0358d5b3b374bd",
                "lp:gram.kawari-ni.trade-off" => "c890d3dbf1649c0f9fa18cc46384f090ec7496f4513907ba99a41421d6ff2993",
                "lp:gram.koto-dakara.knowing-them" => "8c03bc11fbfa0461cdad3ca83bf83b2faa0aa440564c678a568c83749a385501",
                "lp:gram.koto-tote.excuse-reason" => "8e5d2e40f01ea6a394d960d1f135d4a394a009497a1f65555a99ab3940135302",
                "lp:gram.mono-no.although" => "5025115cd47b3170ec25cd01d3569063e1f64dca407725ada9a5f6bbcc9a12e9",
                "lp:gram.ni-itatte.only-when-it-came-to" => "463e48bd16e43c986df1338b0965458d95581506f7b637847ccc5c6c8b97e106",
                "lp:gram.ni-tsuke.whenever-feel" => "79afadbd4cf4f0acb8feb126b583b8cfc2be6edafc313c2549ba0a87a0becac7",
                "lp:gram.te-demo.even-if-it-takes" => "5273f2abda183267393f0e1831736b8b33db2b69d402f5bbc32dc060aed53df3",
                "lp:gram.to-ittara.speaking-of-awe" => "ca3c64a0a2b58f11e8a87441c94defa066a5c35c06f4967d8e76448b9c21e224",
                "lp:gram.to.and" => "7adc06f508faa41c2dbb30c30eb03b225905503316ac2aa13c06c54d5109f7e6",
                "lp:gram.wo-motte.as-of" => "628668fbbb9f5e961d582657ba1356c2b912a2cc242aca139bc5a7c22b6b3920",
                "lp:gram.wo-motte.by-means-of" => "ebfec3c676b32c1773ee447707b6bb0aebfa640876345b7a3476c7a6d21139ce",
                "lp:gram.you-ni-suru.make-sure-to" => "3edc96aba52ed0fcdc9f9edee106ba0baab9334435040ba0658f20ca1f59f300",
                "lp:lex.chuui-suru.pay-attention" => "937ad88c4bf6a4fc92fe9e0f4dca6690a938c5ba415eb1b0e85809339980d1ed",
                "lp:lex.chuui-suru.warn" => "93b23e43ae26a304d1dc93d498a1d6de37c09699d1186d5382075b0c1c029b44",
                "lp:lex.kawaru.change" => "2284b74b3c0c922ecff7312fa27af4b8b0d347927e08e77693c5c4c79cd0ce62",
                "lp:lex.kikoeru.be-audible" => "5d03bd8458d016fdf65f4810aa6d0e99f3ab6b576868a8f8a54c671b0e51a9f8",
                "lp:lex.kikoeru.sound-like" => "0cdf7d7241a52d692d0a843aa0fe5415d2d2095a816b3cc96d4a9aa3b917f162",
                "lp:lex.man-ga-ichi.by-any-chance" => "2d7fb139698c18377b69f3f412c33e33c60b8488718020775fd00b73ec7180ab",
                "lp:lex.suru.have-feature" => "074deb1632e1ffb74ae3207932f871847432707e8d6c13e61124f7820f895852",
                "lp:lex.zutto.by-far" => "1b52901956c8beba6eddd65b918675d34fe0ffdd7c6ffc124b7bce594333e7ec",
                _ => panic!("missing historical provenance sha for {lid}"),
            };
            assert_eq!(
                prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
                "batch9 provenance per-LP sha drift on {lid}"
            );
        }
        let (lp_strings, lp_chars) = count_strings_and_chars(lp);
        assert_eq!(lp_strings, pin.strings, "string count drift on {lid}");
        assert_eq!(lp_chars, pin.chars, "char count drift on {lid}");

        let prereq_json = serde_json::to_string(&lp["prereqs"]).expect("serialize prereqs");
        assert!(
            !prereq_json.contains(RENYOU_CONJ),
            "{lid}: prereqs unexpectedly reference {RENYOU_CONJ}"
        );

        for sent in lp["sentences"].as_array().expect("sentences array") {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
            let sup_arr = sent["support_lps"].as_array().expect("support_lps");
            for sup in sup_arr {
                if sup["lp"].as_str() == Some(RENYOU_CONJ) {
                    conjunctive_support_sents.push(sid.to_owned());
                }
                if sup["use"].as_str() == Some("form_only") {
                    assert_eq!(
                        sup["lp"].as_str(),
                        Some("lp:gram.desu.polite-copula"),
                        "{sid}: unexpected form_only LP"
                    );
                    form_only_support_entries += 1;
                }
            }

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
            for (idx, alt) in sent["valid_alternatives"]
                .as_array()
                .expect("valid_alternatives")
                .iter()
                .enumerate()
            {
                utterances.push((format!("{sid}#alt[{idx}]"), alt));
            }

            for (uid, obj) in utterances {
                let slots = obj["slots"].as_array().expect("slots");
                for slot in slots {
                    let lps_arr = slot["lps"].as_array().expect("slot lps");
                    if let Some(form_lps) = slot.get("form_lps").and_then(Value::as_array)
                        && !form_lps.is_empty()
                    {
                        assert!(
                            lps_arr.is_empty(),
                            "{uid}: non-empty form_lps slot must have empty lps"
                        );
                        assert_eq!(
                            form_lps,
                            &vec![json!("lp:gram.desu.polite-copula")],
                            "{uid}: unexpected form_lps contents"
                        );
                        form_lps_desu_slots += 1;
                    }
                    for tag in lps_arr {
                        match tag.as_str().expect("tag str") {
                            "lp:morph.renyou-stem.godan" => godan_slots += 1,
                            "lp:morph.renyou-stem.ichidan" => ichidan_slots += 1,
                            "lp:exc.gozaru.defective" => gozaru_slots += 1,
                            t if t == RENYOU_CONJ => {
                                conjunctive_slots.push((
                                    uid.clone(),
                                    slot["text"].as_str().expect("slot text").to_owned(),
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
    assert_eq!(content_sent_ids.len(), 100);
    assert_eq!(
        honorific_counts,
        BTreeMap::from([("kenjougo_i".to_owned(), 7), ("kenjougo_ii".to_owned(), 6)])
    );
    assert_eq!(form_lps_desu_slots, 6);
    assert_eq!(form_only_support_entries, 2);
    assert_eq!(godan_slots, 58);
    assert_eq!(ichidan_slots, 46);
    assert_eq!(godan_slots + ichidan_slots, 104);
    assert_eq!(gozaru_slots, 0);
    assert_eq!(
        conjunctive_slots,
        vec![
            (
                "st:b9.gram.ni-itatte.only-when-it-came-to/intro#alt[0]".to_owned(),
                "至り".to_owned()
            ),
            (
                "st:b9.gram.ni-itatte.only-when-it-came-to/delayed_1".to_owned(),
                "至り".to_owned()
            ),
            (
                "st:b9.gram.ni-itatte.only-when-it-came-to/delayed_2#alt[0]".to_owned(),
                "至り".to_owned()
            ),
        ]
    );
    assert_eq!(
        conjunctive_support_sents,
        vec!["st:b9.gram.ni-itatte.only-when-it-came-to/delayed_1".to_owned()]
    );
}
