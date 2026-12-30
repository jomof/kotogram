//! Integration tests verifying the Batch 7 disposition manifest and staged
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

const B7_V1_REVIEW_VERDICTS_SHA256: &str =
    "c5c7526ddf931b30b32352c1ad18a2ee71c4758149e5362d06c137bfd0b90ef6";
const B7_SOURCE_DISPOSITIONS_SHA256: &str =
    "a5715e1ccf3fd96d063e366412abd3787e3cb6c16f4f78862df1696c7e39a2f5";
const B7_SOURCE_CONTENT_SHA256: &str =
    "73e1198d9005f24382399e88dbf4437f0e1578d33b52271130e6628214aec0af";
const B7_REVIEW_VERDICTS_SHA256: &str =
    "dc2c315240d266cd7fed2797337f810a8e46cdefba09a922600eeeec431003d8";
const B7_REVIEW_REPORT_SHA256: &str =
    "56a5f6da24b378eec66e9a5a0e8065a5dcf4aecbc36027e3d003746b19a960b5";
const B7_SOURCE_MANIFEST_SHA256: &str =
    "7ca2c5b7c1919cd4a92d1203e87c5e963cc7a9f25d73c6a9625d8cf374e465dd";

const B0_SOURCE_CONTENT_SHA256: &str =
    "ffb2d985db86132789cd51c39393ed0d685d1866e657beb13a7a00216db8958d";
const B0_REVIEW_REPORT_SHA256: &str =
    "4cd6b2a6150b8a411d2420767023ad2617d82a4cdd857c1d63fab31b61bbdb56";
const B8_SOURCE_CONTENT_SHA256: &str =
    "35498c447aa4011195ca8d8b3627f1daf78c3fce39096e47e080f506043ee51e";
const B8_V2_SOURCE_CONTENT_SHA256: &str =
    "d9d0acff17bc6f04a4190e64067a4c373567a4e8ec05e9f9730d64f4a865acef";
const B8_GRAPH_REF: &str = "data/staged/batch8/lp-graph.json";
const B8_V1_GRAPH_SHA256: &str = "6b3b30a77cdf5e623d5291bb87008da644bba452243f54f48c6b0cffc502396b";
const B8_GRAPH_SHA256: &str = "b96b74db465e36fa07b129ad03c19d4f124acf46771fac0606066a86c77d713d";
const B8_CONTENT_REF: &str = "data/staged/batch8/content.json";
const B8_V1_CONTENT_SHA256: &str =
    "5dc8f3ff4bbb9072dd0ce140f40d98ca0bde8a6650adee992dc6a3a8f173bd1b";
const B8_CONTENT_SHA256: &str = "bccc1ffe1f68d4e4f3fb3a3c3a7c3a0171787d9da5aa4baf1a9d057e750bcf36";
const B8_REVIEW_VERDICTS_SHA256: &str =
    "9f37afcb6f96564bf7842dd9a0b8dce71edeb8b16e2ed7431a3e17c5c0f074b9";
const B8_REVIEW_REPORT_SHA256: &str =
    "004d74d00dbab7136eb9ae74dc914a668a497a57abd48b67e91661699f57b8db";
const B8_V2_REVIEW_VERDICTS_SHA256: &str =
    "d5ab12ff9c27839ab7bce9c21b5d92f6a4fb1a7edb06ea2b6721d166dea3c569";
const B8_V2_REVIEW_REPORT_SHA256: &str =
    "09fe9d9ae5a83e6e1d03831348c71043b164b007a19701055f56f08a9a42fa2f";
const B8_TE_OKU_CANONICAL_SHA256: &str =
    "fc2975d376ff460e4f0a4ca445e41509d693b2bf48d48c5d9f82525ed9fce75e";
const B8_TE_ARU_CANONICAL_SHA256: &str =
    "fe069043e1990c4516bfb9aa98b20e6ea76178dfa3b52f5a7fc4e10d7205f9c3";
const B8_TE_MIRU_CANONICAL_SHA256: &str =
    "9de80527c797471d2bba44b8b9caed55954c9f9f7fdca69660013569bb6cf5e3";
const B7_MERGE_REVIEW_VERDICTS_SHA256: &str =
    "7fa17d65ab7575947d05c3d38a82e58a8a433586e19ab7af295ccb94cca7565e";
const B7_MERGE_REVIEW_REPORT_SHA256: &str =
    "a31280abf4327275a79776a90182aa36c204230f64cffc9b447f940d1ee47e04";
const B6_SOURCE_CONTENT_SHA256: &str =
    "775bb9db95d550089ff8dd467a63395669e50b4ebedae20d65a3ccca370d721b";
const B6_V2_SOURCE_CONTENT_SHA256: &str =
    "bbc2db6ad2026a90080f84bd0484898045b68eae2d7fa6575f21a55347292f6a";
const B6_REVIEW_VERDICTS_SHA256: &str =
    "1161e8aef2283f81d533172a4a2c6f005dc1e28a4540ed7d50b3d7d253671ee3";
const B6_REVIEW_REPORT_SHA256: &str =
    "529ceb6f66c165216dd926961b114cef44a5cc277e740f8b27efd6fdaabc40c9";
const B6_V2_REVIEW_VERDICTS_SHA256: &str =
    "e2ff172737cb70b8a5caeee985cf3e2712fdb1428ed630e2902c61c954e29d5e";
const B6_V2_REVIEW_REPORT_SHA256: &str =
    "eda0d9eaec7a57b0bcbabd4dbb885480b9ff3ddb77b1066738eef3a855172c9a";
const B6_GRAPH_REF: &str = "data/staged/batch6/lp-graph.json";
const B6_GRAPH_SHA256: &str = "de9f2131502f2a114e760184386913df520e5b12011b36d3826ce511f34c3da9";
const B6_CONTENT_REF: &str = "data/staged/batch6/content.json";
const B6_CONTENT_SHA256: &str = "a108dca5161a98fe0d4c70672387a92f54786c851481b8b791b0db3a4237cd6a";
const B6_DATTE_EXCUSE_CANONICAL_SHA256: &str =
    "36768ba7706d2f8527e3884ac7bf986ffa396adbdb69ed57e0f3cadc452153c2";

const B7_MERGE_NO_POSSESSIVE_FILE: &str = "の (possessive).yaml";
const B7_MERGE_TE_ARU_FILE: &str = "てある (resultant state).yaml";
const B7_MERGE_TE_MIRU_FILE: &str = "Verb[てみる] (try doing).yaml";
const B7_MERGE_DATTE_BUT_FILE: &str = "だって (but, however).yaml";
const B7_SPLIT_MADE_FILE: &str = "まで (even to the extent).yaml";
const B7_SPLIT_I_ADJ_KU_FILE: &str = "い-Adjective (connecting and adverbial form).yaml";
const B7_SPLIT_KOTO_DE_MEANS_FILE: &str = "ことで (by means of).yaml";
const B7_SPLIT_ITTAN_FILE: &str = "一旦 (once・for the time being).yaml";

const B7_COSTAGED_TEOKU_TOKU_FILE: &str = "Verb[ておく・とく] (preparation・advance action).yaml";
const B7_REPAIRED_V2_FILES: [&str; 6] = [
    "くらい (approximate quantity or degree).yaml",
    "[Verb-て]あげる (to do for someone, outward).yaml",
    "ことで (because of).yaml",
    "ぬ (classical negative auxiliary).yaml",
    "にも〜ない (try but cannot).yaml",
    "をいいことに (taking advantage).yaml",
];
const B7_STANDALONE_LP_ID: &str = "lp:gram.datte.echo-disbelief";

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

const EXPECTED_B7_LEARNING_POINTS_SHA256: &str =
    "459f310beee74a79f038c5c3dc500cb7f807b8a8bee6fce861717c6be99dae02";
const EXPECTED_B7_RULES_SHA256: &str =
    "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba";
const EXPECTED_B7_ID_CROSSWALK_SHA256: &str =
    "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B7_LP_PINS: [LpPin; 26] = [
    LpPin {
        id: "lp:gram.no.pronoun-one",
        sha256: "3eee694b9424c1ee7e8ed9994f37ddb9a868db1e99a44cd7b4fffc1677ecba6a",
        strings: 717,
        chars: 8869,
    },
    LpPin {
        id: "lp:gram.no.owner-only",
        sha256: "3e5aa0c47f4824d40e03b0598f7f26ac6f531b43b05104242734051def940173",
        strings: 695,
        chars: 8067,
    },
    LpPin {
        id: "lp:gram.no.nominalizer-description",
        sha256: "8e878018a881def8231aed69d85536ab1da8e757754f2a9961f11280ca0de25a",
        strings: 817,
        chars: 9610,
    },
    LpPin {
        id: "lp:gram.kurai.about",
        sha256: "48001347be3230824ae611e0c76584129b8a363aa69173bd6ea44363bca69e70",
        strings: 831,
        chars: 10008,
    },
    LpPin {
        id: "lp:gram.made.even-including",
        sha256: "ac0ca4b70c7c8b876efe2e8d914a3a3682522b0af85e49a2a8544dab41524328",
        strings: 692,
        chars: 9269,
    },
    LpPin {
        id: "lp:gram.te-made.going-so-far",
        sha256: "c924173ed0394e192d194cb20b8b674c6be99a5b3fadf36cf01194e25d45d621",
        strings: 874,
        chars: 10976,
    },
    LpPin {
        id: "lp:gram.juju.te-ageru-sashiageru",
        sha256: "cc9af29d865ffe402bf69a40ab72cc83740563cac8ae9ced391af3156856d92c",
        strings: 831,
        chars: 10833,
    },
    LpPin {
        id: "lp:morph.contraction.teku-toku",
        sha256: "5af9c64c0f9aa8612934e77e707faa8462ca73fbc8813860ee95b4460d272bdc",
        strings: 622,
        chars: 8275,
    },
    LpPin {
        id: "lp:morph.i-adj.adv-ku",
        sha256: "8bcc016e943dd6ab228a87e14a1450044062d0e1ecdda7b70a6b002fdfacc9b3",
        strings: 680,
        chars: 8631,
    },
    LpPin {
        id: "lp:gram.i-adj.ku-linking",
        sha256: "f4f31146edfc7156559c1615d16db1460c7c6f5a7f27680b6a6685356920e197",
        strings: 1005,
        chars: 10401,
    },
    LpPin {
        id: "lp:gram.koto-de.cause",
        sha256: "6873188668d9efd177cf3071e5435188cecfb4f6379a00c8136156faf8e4aca7",
        strings: 992,
        chars: 11361,
    },
    LpPin {
        id: "lp:gram.koto-de.means",
        sha256: "df3d0b92dd826dd6d02a036a49c554af3ea02f522dd14522b9675cd010ede241",
        strings: 1078,
        chars: 12536,
    },
    LpPin {
        id: "lp:gram.no-koto-de.concerning",
        sha256: "fc829be8a6f8ec5559e571adeb96e01508211ade2ab5972cdb4d68e2b34fa361",
        strings: 860,
        chars: 10372,
    },
    LpPin {
        id: "lp:gram.datte.even",
        sha256: "267078ef7ca676b3999e4ecf816c47920e13bb27c3bdb7b74a4ad6e1cc0f04db",
        strings: 718,
        chars: 8479,
    },
    LpPin {
        id: "lp:gram.datte.echo-disbelief",
        sha256: "44cfece8eb05a1ea098f7fc23845bed61530837b043b9dd375a423b7a6013f3f",
        strings: 600,
        chars: 7896,
    },
    LpPin {
        id: "lp:gram.mo-mata.likewise",
        sha256: "ef7a2daab7e0996cd9368b50bdb2f394fc63764e207439cf08d014f659e1d10f",
        strings: 669,
        chars: 8327,
    },
    LpPin {
        id: "lp:morph.neg-nu.literary",
        sha256: "9bbd1f3a4fc6b0517a2c54d95c08a1ffcb4cecb6079ad8a129ab8365fa281b1d",
        strings: 758,
        chars: 9586,
    },
    LpPin {
        id: "lp:lex.ittan.once-committed",
        sha256: "3557ae0d0028dca1af71affe496614c173c2c3a3afdb6817ec4c54ce77445f84",
        strings: 948,
        chars: 11349,
    },
    LpPin {
        id: "lp:lex.ittan.for-now",
        sha256: "4989efce611fcd4dd8e55ec133a1d41085f0618422e404826b81b9984059ae9a",
        strings: 729,
        chars: 9088,
    },
    LpPin {
        id: "lp:gram.ageku.after-all-that",
        sha256: "7827398a5d381e25c2973431b2c5737243ea4860cd0aac55a02420ada7791e76",
        strings: 964,
        chars: 11825,
    },
    LpPin {
        id: "lp:gram.gake-ni.on-the-way",
        sha256: "ab874ebe3c03d1b5f0abeccb67149ed6523e3b94abaa1851e74f0989e5b6a7ca",
        strings: 937,
        chars: 11107,
    },
    LpPin {
        id: "lp:gram.tomo-naku.absentmindedly",
        sha256: "fc9277f5c3b4c8bcc7dde1d770c7e2a2a170ae0dc22d68a76022940b4905494e",
        strings: 928,
        chars: 11794,
    },
    LpPin {
        id: "lp:gram.nara-madashimo.might-be-fine-but",
        sha256: "9fd27fcc9905f5ff357240fa3e2133ecbaae47715071ac8adaedf10553a98235",
        strings: 1107,
        chars: 13525,
    },
    LpPin {
        id: "lp:gram.you-nimo-nai.cannot-even-if-wanting",
        sha256: "8a196ffc6e4f1ba7a80902b764500d9f82d929a89c43951159f5cdf27d8c575e",
        strings: 966,
        chars: 12644,
    },
    LpPin {
        id: "lp:gram.wo-ii-koto-ni.taking-advantage",
        sha256: "c1e554b272b2dbc480583641714d1dfba7f5f60682d47ed44a945e68e31a1a6d",
        strings: 1193,
        chars: 14419,
    },
    LpPin {
        id: "lp:gram.taritomo-nai.not-even-one",
        sha256: "a1e73f85d91d014d3ef9aae57e8fe6c1c59645990cca912973b18c0b812189f7",
        strings: 929,
        chars: 11244,
    },
];

#[derive(Debug, Deserialize)]
struct Batch7Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch7Provenance,
    summary: Batch7Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch7Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch7Provenance {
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
    unquarantine_b7_b8_merges: UnquarantineB7B8Merges,
    d13_reclassify_datte_but: D13ReclassifyDatteBut,
}

#[derive(Debug, Deserialize)]
struct D13ReclassifyDatteBut {
    applied_by: String,
    lease: String,
    fence: u64,
    ruling: String,
    file: String,
    file_sha256: String,
    reclassified_disposition_from: String,
    reclassified_disposition_to: String,
    merged_into_lp_id: String,
    merged_into_graph_ref: Option<String>,
    pending_staging_graph_ref: String,
    target_source_content_sha256: String,
    target_lp_canonical_sha256: String,
    target_reviewer_id: String,
    target_review_verdicts_sha256: String,
    target_review_report_sha256: String,
    standalone_detached_lps: Vec<StandaloneDetachedLp>,
    remaining_quarantined_files: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct StandaloneDetachedLp {
    lp_id: String,
    review_verdict: String,
}

#[derive(Debug, Deserialize)]
struct UnquarantineB7B8Merges {
    applied_by: String,
    lease: String,
    fence: u64,
    merge_reviewer_id: String,
    merge_review_lease: String,
    merge_review_fence: u64,
    merge_review_verdicts_sha256: String,
    merge_review_report_sha256: String,
    staged_target_graph_ref: String,
    staged_target_graph_sha256: String,
    staged_target_content_sha256: String,
    target_reviewer_id: String,
    target_review_verdicts_sha256: String,
    target_review_report_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Batch7Summary {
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
struct Batch7Entry {
    file: String,
    rel_path: String,
    sha256: String,
    jlpt: String,
    disposition: String,
    merged_into_lp_id: Option<String>,
    merged_into_graph_ref: Option<String>,
    merge: Option<MergeMetadata>,
    other_lps_covering_part: Vec<Value>,
    other_lps_covering_part_graph_refs: BTreeMap<String, String>,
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
    pack: String,
    graph_ref: String,
    graph_sha256: String,
    content_ref: String,
    content_sha256: String,
    lp_canonical_sha256: String,
    source_content_sha256: String,
    review_verdict: String,
    reviewer_id: String,
    review_verdicts_sha256: String,
    review_report_sha256: String,
    prompt_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct MergeMetadata {
    target_lp: String,
    target_pack_sha256: String,
    target_sentences: Vec<String>,
    target_review: TargetReview,
    not_practised: Vec<NotPractisedEntry>,
    covers_whole_table: bool,
    #[serde(default)]
    pending_staging_graph_ref: Option<String>,
}

#[derive(Debug, Deserialize)]
struct NotPractisedEntry {
    owner: String,
    in_legacy_table: bool,
}

#[derive(Debug, Deserialize)]
struct TargetReview {
    verdict: String,
    sha256: Option<String>,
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

fn load_batch7_dispositions(root: &Path) -> (String, Batch7Manifest) {
    let path = root.join("data/dispositions/batch7.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch7Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

#[test]
fn batch7_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch7_dispositions(&root);
    assert_no_local_paths(&raw, "batch7.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch7");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b8", "curator-b7-fixes"]);
    assert_eq!(prov.reviewer_id, "review-b7-fixes");
    assert_eq!(prov.review_lease, "lse_212");
    assert_eq!(prov.review_fence, 212);
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B7_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B7_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B7_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B7_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B7_SOURCE_MANIFEST_SHA256);
    let promo = &prov.unquarantine_b7_b8_merges;
    assert_eq!(promo.applied_by, "unquarantine-b7-b9");
    assert_eq!(promo.lease, "lse_168");
    assert_eq!(promo.fence, 168);
    assert_eq!(promo.merge_reviewer_id, "review-b7-b8-merges");
    assert_eq!(promo.merge_review_lease, "lse_164");
    assert_eq!(promo.merge_review_fence, 164);
    assert_eq!(
        promo.merge_review_verdicts_sha256,
        B7_MERGE_REVIEW_VERDICTS_SHA256
    );
    assert_eq!(
        promo.merge_review_report_sha256,
        B7_MERGE_REVIEW_REPORT_SHA256
    );
    assert_eq!(promo.staged_target_graph_ref, B8_GRAPH_REF);
    assert_eq!(promo.staged_target_graph_sha256, B8_V1_GRAPH_SHA256);
    assert_eq!(promo.staged_target_content_sha256, B8_V1_CONTENT_SHA256);
    assert_eq!(promo.target_reviewer_id, "review-b9");
    assert_eq!(
        promo.target_review_verdicts_sha256,
        B8_REVIEW_VERDICTS_SHA256
    );
    assert_eq!(promo.target_review_report_sha256, B8_REVIEW_REPORT_SHA256);
    let d13 = &prov.d13_reclassify_datte_but;
    assert_eq!(d13.applied_by, "apply-d11-d13");
    assert_eq!(d13.lease, "lse_192");
    assert_eq!(d13.fence, 192);
    assert!(d13.ruling.contains("D13"));
    assert_eq!(d13.file, B7_MERGE_DATTE_BUT_FILE);
    assert_eq!(
        d13.file_sha256,
        "2b1dc44f5e0df188d8ea416248bef633fa6b1ea3c51d8f1ad11b28a7e0563014"
    );
    assert_eq!(d13.reclassified_disposition_from, "imported");
    assert_eq!(d13.reclassified_disposition_to, "merged_into");
    assert_eq!(d13.merged_into_lp_id, "lp:disc.datte.excuse");
    assert!(d13.merged_into_graph_ref.is_none());
    assert_eq!(
        d13.pending_staging_graph_ref,
        "data/staged/batch6/lp-graph.json"
    );
    assert_eq!(d13.target_source_content_sha256, B6_SOURCE_CONTENT_SHA256);
    assert_eq!(
        d13.target_lp_canonical_sha256,
        B6_DATTE_EXCUSE_CANONICAL_SHA256
    );
    assert_eq!(d13.target_reviewer_id, "review-b7");
    assert_eq!(d13.target_review_verdicts_sha256, B6_REVIEW_VERDICTS_SHA256);
    assert_eq!(d13.target_review_report_sha256, B6_REVIEW_REPORT_SHA256);
    assert_eq!(d13.standalone_detached_lps.len(), 1);
    assert_eq!(
        d13.standalone_detached_lps[0].lp_id,
        "lp:gram.datte.echo-disbelief"
    );
    assert_eq!(d13.standalone_detached_lps[0].review_verdict, "defect");
    assert_eq!(d13.remaining_quarantined_files.len(), 7);

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 25);
    assert_eq!(sum.split_sources_total, 4);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 25);
    assert_eq!(sum.staged_lp_count, 26);
    assert_eq!(sum.review_accepted_lp_count, 26);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.defect_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 100);
    assert_eq!(sum.review_accepted_sentence_count, 104);

    assert!(manifest.exclusions.is_empty());
    assert_eq!(manifest.files.len(), 25);

    let mut seen_files = BTreeSet::new();
    let mut seen_rel_paths = BTreeSet::new();
    let mut seen_shas = BTreeSet::new();
    let mut seen_lps = BTreeSet::new();
    let mut accepted = 0_u64;
    let mut quarantined = 0_u64;
    let mut imported_acc = 0_u64;
    let imported_quar = 0_u64;
    let mut split_acc = 0_u64;
    let split_quar = 0_u64;
    let mut merged_acc = 0_u64;
    let merged_quar = 0_u64;
    let mut split_files = BTreeSet::new();
    let mut quarantined_files = BTreeSet::new();
    let mut seen_locks: BTreeSet<(&str, u64, &str)> = BTreeSet::new();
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
        if matches!(
            entry.file.as_str(),
            B7_MERGE_TE_ARU_FILE | B7_MERGE_TE_MIRU_FILE
        ) {
            assert_eq!(entry.author_ids, vec!["curator-b8"]);
            assert_eq!(entry.reviewer_id, "review-b7-b8-merges");
            assert_eq!(
                entry.review_verdicts_sha256,
                B7_MERGE_REVIEW_VERDICTS_SHA256
            );
        } else if B7_REPAIRED_V2_FILES.contains(&entry.file.as_str()) {
            assert_eq!(entry.author_ids, vec!["curator-b8", "curator-b7-fixes"]);
            assert_eq!(entry.reviewer_id, "review-b7-fixes");
            assert_eq!(entry.review_verdicts_sha256, B7_REVIEW_VERDICTS_SHA256);
            assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
        } else {
            assert_eq!(entry.author_ids, vec!["curator-b8"]);
            assert_eq!(entry.reviewer_id, "review-b8");
            assert_eq!(entry.review_verdicts_sha256, B7_V1_REVIEW_VERDICTS_SHA256);
            if !matches!(
                entry.file.as_str(),
                B7_COSTAGED_TEOKU_TOKU_FILE | B7_MERGE_DATTE_BUT_FILE
            ) {
                assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
            }
        }
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert!(entry.owed_descendant_lp_ids.is_empty(), "{}", entry.file);
        assert!(entry.exclusion_approval.is_none(), "{}", entry.file);
        assert!(entry.other_lps_covering_part.is_empty(), "{}", entry.file);
        assert!(
            entry.other_lps_covering_part_graph_refs.is_empty(),
            "{}",
            entry.file
        );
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
                    reason.contains("review-b8") && reason.contains("#351"),
                    "{}: quarantine_reason must cite review-b8 #351: {reason}",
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
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                imported_acc += 1;
                if entry.file == B7_COSTAGED_TEOKU_TOKU_FILE {
                    assert_eq!(entry.staged_target_refs.len(), 1);
                    let tref = &entry.staged_target_refs[0];
                    assert_eq!(tref.lp_id, "lp:gram.te-oku.preparatory");
                    assert_eq!(tref.pack, "batch8");
                    assert_eq!(tref.graph_ref, B8_GRAPH_REF);
                    assert_eq!(tref.graph_sha256, B8_GRAPH_SHA256);
                    assert_eq!(tref.content_ref, B8_CONTENT_REF);
                    assert_eq!(tref.content_sha256, B8_CONTENT_SHA256);
                    assert_eq!(tref.lp_canonical_sha256, B8_TE_OKU_CANONICAL_SHA256);
                    assert_eq!(tref.source_content_sha256, B8_V2_SOURCE_CONTENT_SHA256);
                    assert_eq!(tref.review_verdict, "accept");
                    assert_eq!(tref.reviewer_id, "review-b8-fixes");
                    assert_eq!(tref.review_verdicts_sha256, B8_V2_REVIEW_VERDICTS_SHA256);
                    assert_eq!(tref.review_report_sha256, B8_V2_REVIEW_REPORT_SHA256);
                    assert_eq!(tref.prompt_ids.len(), 4);
                }
            }
            "split_imported" => {
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
                assert!(entry.merge.is_none(), "{}", entry.file);
                assert_eq!(entry.descendant_lp_ids.len(), 2, "{}", entry.file);
                assert!(
                    entry.descendant_lp_verdicts.values().all(|v| v == "accept"),
                    "{}",
                    entry.file
                );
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
                    B7_MERGE_NO_POSSESSIVE_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(target_lp, "lp:gram.no.noun-link");
                        assert_eq!(
                            entry.merged_into_graph_ref.as_deref(),
                            Some("data/staged/batch0/lp-graph.json")
                        );
                        assert_eq!(merge.target_pack_sha256, B0_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.verdict, "accept");
                        assert_eq!(
                            merge.target_review.sha256.as_deref(),
                            Some(B0_REVIEW_REPORT_SHA256)
                        );
                        assert!(!merge.covers_whole_table);
                        assert_eq!(merge.not_practised.len(), 1);
                        assert!(merge.not_practised[0].in_legacy_table);
                        assert!(
                            merge.not_practised[0]
                                .owner
                                .contains("lp:gram.kara-no.particle-before-noun")
                        );
                        assert!(
                            merge.not_practised[0]
                                .owner
                                .contains("lp:gram.to-no.with-linking")
                        );
                        merged_acc += 1;
                    }
                    B7_MERGE_TE_ARU_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(entry.disposition_verdict, "accept");
                        assert_eq!(target_lp, "lp:gram.te-aru.intentional-result");
                        assert_eq!(entry.merged_into_graph_ref.as_deref(), Some(B8_GRAPH_REF));
                        assert_eq!(merge.target_pack_sha256, B8_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.verdict, "accept");
                        assert_eq!(
                            merge.target_review.sha256.as_deref(),
                            Some(B8_REVIEW_REPORT_SHA256)
                        );
                        assert!(merge.covers_whole_table);
                        assert_eq!(merge.not_practised.len(), 2);
                        assert!(merge.not_practised.iter().all(|np| !np.in_legacy_table));
                        assert_eq!(entry.staged_target_refs.len(), 1);
                        let tref = &entry.staged_target_refs[0];
                        assert_eq!(tref.lp_id, target_lp);
                        assert_eq!(tref.pack, "batch8");
                        assert_eq!(tref.graph_ref, B8_GRAPH_REF);
                        assert_eq!(tref.graph_sha256, B8_GRAPH_SHA256);
                        assert_eq!(tref.content_ref, B8_CONTENT_REF);
                        assert_eq!(tref.content_sha256, B8_CONTENT_SHA256);
                        assert_eq!(tref.lp_canonical_sha256, B8_TE_ARU_CANONICAL_SHA256);
                        assert_eq!(tref.source_content_sha256, B8_SOURCE_CONTENT_SHA256);
                        assert_eq!(tref.review_verdict, "accept");
                        assert_eq!(tref.reviewer_id, "review-b9");
                        assert_eq!(tref.review_verdicts_sha256, B8_REVIEW_VERDICTS_SHA256);
                        assert_eq!(tref.review_report_sha256, B8_REVIEW_REPORT_SHA256);
                        assert_eq!(tref.prompt_ids.len(), 4);
                        merged_acc += 1;
                    }
                    B7_MERGE_TE_MIRU_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(entry.disposition_verdict, "accept");
                        assert_eq!(target_lp, "lp:gram.te-miru.attempt");
                        assert_eq!(entry.merged_into_graph_ref.as_deref(), Some(B8_GRAPH_REF));
                        assert_eq!(merge.target_pack_sha256, B8_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.verdict, "accept");
                        assert_eq!(
                            merge.target_review.sha256.as_deref(),
                            Some(B8_REVIEW_REPORT_SHA256)
                        );
                        assert!(merge.covers_whole_table);
                        assert!(merge.not_practised.is_empty());
                        assert_eq!(entry.staged_target_refs.len(), 1);
                        let tref = &entry.staged_target_refs[0];
                        assert_eq!(tref.lp_id, target_lp);
                        assert_eq!(tref.pack, "batch8");
                        assert_eq!(tref.graph_ref, B8_GRAPH_REF);
                        assert_eq!(tref.graph_sha256, B8_GRAPH_SHA256);
                        assert_eq!(tref.content_ref, B8_CONTENT_REF);
                        assert_eq!(tref.content_sha256, B8_CONTENT_SHA256);
                        assert_eq!(tref.lp_canonical_sha256, B8_TE_MIRU_CANONICAL_SHA256);
                        assert_eq!(tref.source_content_sha256, B8_SOURCE_CONTENT_SHA256);
                        assert_eq!(tref.review_verdict, "accept");
                        assert_eq!(tref.reviewer_id, "review-b9");
                        assert_eq!(tref.review_verdicts_sha256, B8_REVIEW_VERDICTS_SHA256);
                        assert_eq!(tref.review_report_sha256, B8_REVIEW_REPORT_SHA256);
                        assert_eq!(tref.prompt_ids.len(), 4);
                        merged_acc += 1;
                    }
                    B7_MERGE_DATTE_BUT_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(entry.disposition_verdict, "accept");
                        assert_eq!(target_lp, "lp:disc.datte.excuse");
                        assert_eq!(entry.merged_into_graph_ref.as_deref(), Some(B6_GRAPH_REF));
                        assert!(merge.pending_staging_graph_ref.is_none());
                        assert_eq!(merge.target_pack_sha256, B6_V2_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.verdict, "accept");
                        assert_eq!(
                            merge.target_review.sha256.as_deref(),
                            Some(B6_V2_REVIEW_REPORT_SHA256)
                        );
                        assert!(!merge.covers_whole_table);
                        assert_eq!(merge.not_practised.len(), 1);
                        assert!(merge.not_practised[0].in_legacy_table);
                        assert!(
                            merge.not_practised[0]
                                .owner
                                .contains("lp:gram.datte.echo-disbelief")
                        );
                        assert!(merge.not_practised[0].owner.contains("D13"));
                        assert_eq!(entry.staged_target_refs.len(), 1);
                        let tref = &entry.staged_target_refs[0];
                        assert_eq!(tref.lp_id, target_lp);
                        assert_eq!(tref.pack, "batch6");
                        assert_eq!(tref.graph_ref, B6_GRAPH_REF);
                        assert_eq!(tref.graph_sha256, B6_GRAPH_SHA256);
                        assert_eq!(tref.content_ref, B6_CONTENT_REF);
                        assert_eq!(tref.content_sha256, B6_CONTENT_SHA256);
                        assert_eq!(tref.lp_canonical_sha256, B6_DATTE_EXCUSE_CANONICAL_SHA256);
                        assert_eq!(tref.source_content_sha256, B6_V2_SOURCE_CONTENT_SHA256);
                        assert_eq!(tref.review_verdict, "accept");
                        assert_eq!(tref.reviewer_id, "review-b6-fixes");
                        assert_eq!(tref.review_verdicts_sha256, B6_V2_REVIEW_VERDICTS_SHA256);
                        assert_eq!(tref.review_report_sha256, B6_V2_REVIEW_REPORT_SHA256);
                        assert_eq!(tref.prompt_ids.len(), 4);
                        merged_acc += 1;
                    }
                    other => panic!("unexpected merged_into entry {other}"),
                }
            }
            other => panic!("unexpected disposition {other:?} on {}", entry.file),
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
    assert_eq!(imported_acc, 17);
    assert_eq!(imported_quar, 0);
    assert_eq!(split_acc, 4);
    assert_eq!(split_quar, 0);
    assert_eq!(merged_acc, 4);
    assert_eq!(merged_quar, 0);
    assert_eq!(seen_lps.len(), 25);
    assert_eq!(
        split_files,
        BTreeSet::from([
            B7_SPLIT_MADE_FILE,
            B7_SPLIT_I_ADJ_KU_FILE,
            B7_SPLIT_KOTO_DE_MEANS_FILE,
            B7_SPLIT_ITTAN_FILE,
        ])
    );
    assert!(quarantined_files.is_empty());
    assert_eq!(
        seen_locks,
        BTreeSet::from([
            (
                "い-Adjective[く] (adverbial form).yaml",
                35,
                "db5c13a9519e86ed01ed51bb5492162784312d0671b5c053df4cc0de1603c383",
            ),
            (
                "ともなく (unintended action or unknown source).yaml",
                19,
                "aa91aac3f43b4166e7a144996f5ea5ae5323d60b065d4c1509c1c7d2810c04b2",
            ),
            (
                "のが (that which is described).yaml",
                31,
                "5b4e6d4c10fbd1772f9f74d7414e72eae1f9a27ff4b02aa06b04e8fc530324bf",
            ),
            (
                "のを (direct object nominalizer).yaml",
                40,
                "6f03eda49c1cba3502d0b922e24437293d7f2599899ede76041caf3ec8e7c25e",
            ),
            (
                "ようにも (cannot despite desire).yaml",
                20,
                "7e30b819df45efa599ea8f5a5c1fd7bad6edb3c8b874bffd03f817941d1bd718",
            ),
        ])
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
fn batch7_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch7_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let target = AuditTarget {
        captured_at: "2026-12-27T09:40:00Z".to_owned(),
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
        manifest_ref: "data/dispositions/batch7.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch7.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch7-row1-test".to_owned()),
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
        source: "memory://batch7-row1-test.json".to_owned(),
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
    assert_eq!(combined_splits, 36);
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
        "batch7_sha256": manifest_sha,
        "batch8_sha256": sha256_hex(b8_raw.as_bytes()),
    });
    let combined_uri = "memory://combined-batch0-1-2-3-4-7-8.json";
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
            bundle_id: Some("combined-b0-b1-b2-b3-b4-b7-b8-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b8".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b1-b2-b3-b4-b7-b8-row1-test.json".to_owned(),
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
fn batch7_lp_graph_audits_cleanly_is_disjoint_and_has_zero_cycles_standalone_and_joined() {
    let root = repo_root();
    let (_, manifest) = load_batch7_dispositions(&root);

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

    let graph_path = root.join("data/staged/batch7/lp-graph.json");
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 26);
    assert_eq!(graph.prompts.len(), 104);

    let mut temp_scaffold_nodes = BTreeSet::new();
    let mut is_tail_nodes = BTreeSet::new();
    let mut unmarked_honorific_nodes = BTreeSet::new();
    let mut symmetric_edges = 0_usize;
    let mut unidirectional_edges = 0_usize;

    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert_eq!(node.fixture_origin, FixtureOrigin::EditionContent);
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.is_tail, node.band == Band::N1, "{lid}");
        if node.is_tail {
            is_tail_nodes.insert(lid.as_str());
        }
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-b7-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-b8 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch7/content.json#{lid}#intro").as_str()),
            "{lid}"
        );
        let intro_pid = node
            .intro_spec
            .distinct_intro_prompt_id
            .as_ref()
            .expect("distinct_intro_prompt_id");
        assert!(graph.prompts.contains_key(intro_pid), "{intro_pid}");
        assert!(node.lineage.parents.is_empty(), "{lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{lid}");
        if lid.as_str() == B7_STANDALONE_LP_ID {
            assert_eq!(node.lineage.origin, LineageOrigin::Created, "{lid}");
            assert!(node.source_provenance.is_none(), "{lid}");
        } else {
            let (expected_sha, expected_disp) = expected_lp_origin
                .get(lid.as_str())
                .unwrap_or_else(|| panic!("unexpected node {lid}"));
            assert_eq!(node.lineage.origin, LineageOrigin::DerivedLegacy, "{lid}");
            let sp = node.source_provenance.as_ref().expect("source_provenance");
            assert_eq!(&sp.legacy_sha256, expected_sha, "{lid}");
            assert_eq!(&sp.disposition, expected_disp, "{lid}");
            assert_eq!(sp.data_card_ref, "data/dispositions/batch7.json", "{lid}");
        }
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );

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
                            "symmetric confusable {lid} -> {} escapes batch7",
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
        temp_scaffold_nodes,
        BTreeSet::from([
            "lp:gram.no.nominalizer-description",
            "lp:morph.i-adj.adv-ku",
        ])
    );
    assert_eq!(
        unmarked_honorific_nodes,
        BTreeSet::from(["lp:gram.juju.te-ageru-sashiageru"])
    );
    assert_eq!(
        is_tail_nodes,
        BTreeSet::from([
            "lp:gram.nara-madashimo.might-be-fine-but",
            "lp:gram.taritomo-nai.not-even-one",
            "lp:gram.tomo-naku.absentmindedly",
            "lp:gram.wo-ii-koto-ni.taking-advantage",
            "lp:gram.you-nimo-nai.cannot-even-if-wanting",
        ])
    );
    assert_eq!(symmetric_edges, 18);
    assert_eq!(unidirectional_edges, 76);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    assert_eq!(graph.external_scaffolds.len(), 405);
    assert!(
        !graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch7 carries zero lp:morph.renyou.conjunctive references"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch7");
    assert!(default_report.rubric_eligible);
    assert!(!default_report.passed);
    assert!(default_report.fires_cap_89());
    assert_eq!(default_report.edition.as_str(), "v1.1.0");
    assert_eq!(
        default_report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(default_report.report.summary.total_lps, 26);
    assert_eq!(default_report.report.summary.unscaffolded_lps, 0);
    assert!(default_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&default_report.report.blockers, "batch7-default");

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let strict_report = audit_graph_file(&graph_path, &strict_cfg)
        .expect("strict audit_graph_file should succeed for batch7");
    assert!(strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert!(strict_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch7-strict");

    let sim_standalone = build_simulated_approved_graph(&graph);
    let sim_standalone_report = audit_graph(&sim_standalone, &strict_cfg);
    assert!(sim_standalone_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(
        &sim_standalone_report.report.blockers,
        "batch7-sim-approved-standalone",
    );
    assert_eq!(
        sim_standalone_report.report.summary.bootstrapped_lps, 26,
        "simulated-approved batch7 standalone should bootstrap 26/26 LPs"
    );

    let mut planted_standalone = sim_standalone.clone();
    let id_a = LpId::from("lp:gram.ageku.after-all-that");
    let id_b = LpId::from("lp:gram.gake-ni.on-the-way");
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
                "b7/{pack} LP overlap: {lid}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b7/{pack} prompt overlap: {pid}"
            );
        }
        raw_lp_count += prior.nodes.len();
        unique_lps.extend(prior.nodes.keys().cloned());
        unique_prompts.extend(prior.prompts.keys().cloned());
        staged_graphs.insert(pack, prior);
    }

    assert_eq!(raw_lp_count, 314);
    assert_eq!(unique_lps.len(), 310);
    assert_eq!(unique_prompts.len(), 1_256);

    let mut all_14_packs = staged_graphs.clone();
    all_14_packs.insert("batch7", graph.clone());
    for (label, policy) in [
        ("keep_support_pack", OverlapPolicy::KeepSupportPack),
        ("keep_batch0", OverlapPolicy::KeepBatch0),
        ("union_bundles", OverlapPolicy::UnionBundles),
    ] {
        let merged = build_merged_staged_graph(&all_14_packs, policy);
        assert_eq!(merged.nodes.len(), 310, "{label} unique LP count");
        assert_eq!(merged.prompts.len(), 1_256, "{label} unique prompt count");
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
        sim_joined_report.report.summary.bootstrapped_lps, 310,
        "simulated-approved joined 14-pack graph should bootstrap 310/310 LPs"
    );

    let mut planted_joined = sim_joined.clone();
    let cross_a = LpId::from("lp:gram.no.noun-link");
    let cross_b = LpId::from("lp:gram.no.owner-only");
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

    let b6_graph = load_and_roundtrip_graph(&root.join(B6_GRAPH_REF));
    let mut accepted_merges = 0_usize;
    for entry in manifest
        .files
        .iter()
        .filter(|e| e.disposition == "merged_into" && e.status == "accepted")
    {
        accepted_merges += 1;
        let (expected_ref, target_graph) = match entry.file.as_str() {
            B7_MERGE_NO_POSSESSIVE_FILE => {
                ("data/staged/batch0/lp-graph.json", &staged_graphs["batch0"])
            }
            B7_MERGE_TE_ARU_FILE | B7_MERGE_TE_MIRU_FILE => {
                (B8_GRAPH_REF, &staged_graphs["batch8"])
            }
            B7_MERGE_DATTE_BUT_FILE => (B6_GRAPH_REF, &b6_graph),
            other => panic!("unexpected accepted merged_into entry {other}"),
        };
        assert_eq!(entry.merged_into_graph_ref.as_deref(), Some(expected_ref));
        let tid = entry.merged_into_lp_id.as_deref().expect("target_lp");
        let tid_key = LpId::from(tid);
        assert!(
            target_graph.nodes.contains_key(&tid_key),
            "missing target LP {tid} in {expected_ref}"
        );
        for sid in &entry.merge.as_ref().expect("merge").target_sentences {
            let prompt = target_graph
                .prompts
                .get(&PromptId::from(sid.as_str()))
                .unwrap_or_else(|| panic!("missing target sentence {sid} in {expected_ref}"));
            assert_eq!(prompt.target_lp, tid_key, "{sid}");
        }
        for tref in &entry.staged_target_refs {
            assert_eq!(tref.graph_ref, expected_ref);
            let tref_lp_key = LpId::from(tref.lp_id.as_str());
            assert!(
                target_graph.nodes.contains_key(&tref_lp_key),
                "missing staged_target_refs LP {} in {expected_ref}",
                tref.lp_id
            );
            for pid in &tref.prompt_ids {
                let prompt = target_graph
                    .prompts
                    .get(&PromptId::from(pid.as_str()))
                    .unwrap_or_else(|| {
                        panic!("missing staged_target_refs prompt {pid} in {expected_ref}")
                    });
                assert_eq!(prompt.target_lp, tref_lp_key, "{pid}");
            }
        }
    }
    assert_eq!(accepted_merges, 4);

    let b4_graph = &staged_graphs["batch4"];
    assert!(
        b4_graph
            .nodes
            .contains_key(&LpId::from("lp:gram.kara-no.particle-before-noun"))
    );
    assert!(
        b4_graph
            .nodes
            .contains_key(&LpId::from("lp:gram.to-no.with-linking"))
    );
}

#[test]
fn batch7_staged_content_matches_pinned_verbatim_opus_digests_form_lps_and_renyou_rules() {
    const OLD_RENYOU: &str = "lp:morph.renyou.conjunctive";

    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch7/content.json"))
        .expect("read batch7 content.json");
    assert_no_local_paths(&content_raw, "batch7 content.json");
    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch7 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch7-content/v2");
    assert_eq!(doc["batch"], "batch7");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_25_plus_1_standalone_26_of_26"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["excluded_defect_lp_ids"], json!([]));
    assert_eq!(doc["excluded_quarantined_file_lp_ids"], json!([]));
    let quar_meta = doc["quarantined_file_lps"]
        .as_array()
        .expect("quarantined_file_lps array");
    assert!(quar_meta.is_empty());
    let standalone = doc["standalone_lps"]
        .as_array()
        .expect("standalone_lps array");
    assert_eq!(standalone.len(), 1);
    assert_eq!(standalone[0]["lp"], B7_STANDALONE_LP_ID);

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
        json!(["curator-b8", "curator-b7-fixes"])
    );
    assert_eq!(prov["reviewer_id"], "review-b7-fixes");
    assert_eq!(prov["review_lease"], "lse_212");
    assert_eq!(prov["review_fence"], 212);
    assert_eq!(prov["source_content_sha256"], B7_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B7_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B7_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B7_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], true);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 26);
    assert_eq!(prov["sentences_count"], 104);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "01b6eb070a4ce8cd42c9c921d2a2945ed36bd62d349480ab8e1bd681c368a34f"
    );
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B7_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B7_ID_CROSSWALK_SHA256
    );
    assert!(prov["renyou_stem_note"].is_string());
    assert!(prov["form_lps_note"].is_string());
    assert!(prov["standalone_lp_note"].is_string());

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B7_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B7_ID_CROSSWALK_SHA256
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
        EXPECTED_B7_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 22_140);
    assert_eq!(char_count, 270_491);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B7_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch7/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut conjunctive_slots = 0_usize;
    let mut form_lps_desu_slots = 0_usize;
    let mut form_only_support_entries = 0_usize;

    for (lp, pin) in lps.iter().zip(EXPECTED_B7_LP_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            lp["intro_spec"]["author_id"].as_str(),
            Some("curator-b8 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            pin.sha256,
            "batch7 canonical SHA drift on {lid}"
        );
        let expected_prov_sha = match lid {
            "lp:gram.ageku.after-all-that" => "7827398a5d381e25c2973431b2c5737243ea4860cd0aac55a02420ada7791e76",
            "lp:gram.datte.echo-disbelief" => "44cfece8eb05a1ea098f7fc23845bed61530837b043b9dd375a423b7a6013f3f",
            "lp:gram.datte.even" => "d785807e37c743f33673ebeb0f525c05b4bd91ab1143e70bbc95d9bf5c996923",
            "lp:gram.gake-ni.on-the-way" => "ab874ebe3c03d1b5f0abeccb67149ed6523e3b94abaa1851e74f0989e5b6a7ca",
            "lp:gram.i-adj.ku-linking" => "f4f31146edfc7156559c1615d16db1460c7c6f5a7f27680b6a6685356920e197",
            "lp:gram.juju.te-ageru-sashiageru" => "8d273f9bad362acc25eb5ac076577701ede11e711012bbbd884033da23d3a029",
            "lp:gram.koto-de.cause" => "1887bd694aa1f72ef0c771f6321adf4b7318eedaa647d37a3af6b141b4a1f4db",
            "lp:gram.koto-de.means" => "7ad6b944708e55e93ada735ae67c06e764e1f1a1031cd17b8f239e0134cfb360",
            "lp:gram.kurai.about" => "48001347be3230824ae611e0c76584129b8a363aa69173bd6ea44363bca69e70",
            "lp:gram.made.even-including" => "5d6c072c6892affa13b28e12fe6091373dbd01dda6b448e2dbefe9be226d3603",
            "lp:gram.mo-mata.likewise" => "51584fa42b42144dd13ec3006fd032e6df144040deb3653d99c2509fbfb63eb8",
            "lp:gram.nara-madashimo.might-be-fine-but" => "9fd27fcc9905f5ff357240fa3e2133ecbaae47715071ac8adaedf10553a98235",
            "lp:gram.no-koto-de.concerning" => "02f1b625be4b7c6d54123e31a678114e8db1b4bb2ccf28ca53c61c93949821d2",
            "lp:gram.no.nominalizer-description" => "8e878018a881def8231aed69d85536ab1da8e757754f2a9961f11280ca0de25a",
            "lp:gram.no.owner-only" => "3e5aa0c47f4824d40e03b0598f7f26ac6f531b43b05104242734051def940173",
            "lp:gram.no.pronoun-one" => "3eee694b9424c1ee7e8ed9994f37ddb9a868db1e99a44cd7b4fffc1677ecba6a",
            "lp:gram.taritomo-nai.not-even-one" => "4fb8498b1e5f62fadf0b0fad2e3299c96a91c5f7c4cd88f0a6bea71238fbe708",
            "lp:gram.te-made.going-so-far" => "c924173ed0394e192d194cb20b8b674c6be99a5b3fadf36cf01194e25d45d621",
            "lp:gram.tomo-naku.absentmindedly" => "fc9277f5c3b4c8bcc7dde1d770c7e2a2a170ae0dc22d68a76022940b4905494e",
            "lp:gram.wo-ii-koto-ni.taking-advantage" => "e59d80ba66162a7088e92599be21c03f44c7543d8dc3de023a05e533e6b9295d",
            "lp:gram.you-nimo-nai.cannot-even-if-wanting" => "8a196ffc6e4f1ba7a80902b764500d9f82d929a89c43951159f5cdf27d8c575e",
            "lp:lex.ittan.for-now" => "4989efce611fcd4dd8e55ec133a1d41085f0618422e404826b81b9984059ae9a",
            "lp:lex.ittan.once-committed" => "c048e80f7c53c385d833364a00a76730431b346bd7c7411006dc7d3f7292d65b",
            "lp:morph.contraction.teku-toku" => "5af9c64c0f9aa8612934e77e707faa8462ca73fbc8813860ee95b4460d272bdc",
            "lp:morph.i-adj.adv-ku" => "d4b572d0da9cb50e199837658b2617327a8931f11b2880d6619fa2e64c3fcb55",
            "lp:morph.neg-nu.literary" => "eb580027c3c8dd94d933f43937aa19683fc767eb630d5045da4f992bad238672",
            _ => panic!("missing historical provenance sha for {lid}"),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
            "batch7 provenance per-LP sha drift on {lid}"
        );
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
            let sup_arr = sent["support_lps"].as_array().expect("support_lps");
            for sup in sup_arr {
                assert_ne!(
                    sup["lp"].as_str(),
                    Some(OLD_RENYOU),
                    "{sid}: canonical support_lps still references {OLD_RENYOU}"
                );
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

            let mut utterances: Vec<&Value> = vec![sent];
            utterances.extend(
                sent["valid_alternatives"]
                    .as_array()
                    .expect("valid_alternatives")
                    .iter(),
            );

            for obj in utterances {
                let slots = obj["slots"].as_array().expect("slots");
                for slot in slots {
                    let lps_arr = slot["lps"].as_array().expect("slot lps");
                    if let Some(form_lps) = slot.get("form_lps").and_then(Value::as_array)
                        && !form_lps.is_empty()
                    {
                        assert!(
                            lps_arr.is_empty(),
                            "{sid}: non-empty form_lps slot must have empty lps"
                        );
                        assert_eq!(
                            form_lps,
                            &vec![json!("lp:gram.desu.polite-copula")],
                            "{sid}: unexpected form_lps contents"
                        );
                        form_lps_desu_slots += 1;
                    }
                    for tag in lps_arr {
                        match tag.as_str().expect("tag str") {
                            "lp:morph.renyou-stem.godan" => godan_slots += 1,
                            "lp:morph.renyou-stem.ichidan" => ichidan_slots += 1,
                            "lp:exc.gozaru.defective" => gozaru_slots += 1,
                            t if t == OLD_RENYOU => conjunctive_slots += 1,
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
    assert_eq!(content_sent_ids.len(), 104);
    assert_eq!(
        honorific_counts,
        BTreeMap::from([("kenjougo_i".to_owned(), 3)])
    );
    assert_eq!(form_lps_desu_slots, 3);
    assert_eq!(form_only_support_entries, 1);
    assert_eq!(godan_slots, 36);
    assert_eq!(ichidan_slots, 42);
    assert_eq!(godan_slots + ichidan_slots, 78);
    assert_eq!(gozaru_slots, 0);
    assert_eq!(conjunctive_slots, 0);
}
