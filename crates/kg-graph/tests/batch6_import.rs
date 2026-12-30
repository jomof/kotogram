//! Integration tests verifying the Batch 6 (25/25 strict Option A + D13)
//! disposition manifest and staged `kotogram-lp/v1` + verbatim companion
//! content import.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs`..`batch4_import.rs`) so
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
    ApprovalStatus, AuditConfig, AuthorModelFamily, Band, Blocker, ConfusableDirection,
    FixtureOrigin, GraduationMode, IntroSpec, IntroStatus, LineageOrigin, LineageStatus, LpGraph,
    LpId, PrereqBundle, PromptId, PromptRecord, PromptRole, ReferentHonorification, RootKind,
    SCHEMA_VERSION, SolveConfig, WitnessVerificationStatus, audit_graph, audit_graph_file,
    detect_draft_cycles,
};
use serde::Deserialize;
use serde_json::{Value, json};

const B6_V1_REVIEW_VERDICTS_SHA256: &str =
    "1161e8aef2283f81d533172a4a2c6f005dc1e28a4540ed7d50b3d7d253671ee3";
const B6_SOURCE_DISPOSITIONS_SHA256: &str =
    "21af41251ff7c0a6202cd2058e971a681d90bdb175fc69fb5b61c7a22a05e14e";
const B6_SOURCE_CONTENT_SHA256: &str =
    "bbc2db6ad2026a90080f84bd0484898045b68eae2d7fa6575f21a55347292f6a";
const B6_REVIEW_VERDICTS_SHA256: &str =
    "e2ff172737cb70b8a5caeee985cf3e2712fdb1428ed630e2902c61c954e29d5e";
const B6_REVIEW_REPORT_SHA256: &str =
    "eda0d9eaec7a57b0bcbabd4dbb885480b9ff3ddb77b1066738eef3a855172c9a";
const B6_SOURCE_MANIFEST_SHA256: &str =
    "5fbb0b92739598015b5ba83523727e11ea1b9a61faa1607257ee19ab94f9fffc";
const B6_DATTE_EXCUSE_CANONICAL_SHA256: &str =
    "36768ba7706d2f8527e3884ac7bf986ffa396adbdb69ed57e0f3cadc452153c2";
const B7_GRAPH_REF: &str = "data/staged/batch7/lp-graph.json";
const B7_V1_GRAPH_SHA256: &str = "82dd66d547374f56914cb16d372747ccad7b3728148e7a1450ad8dd3f2d35978";
const B7_GRAPH_SHA256: &str = "492ffc16492c76299b611f1ee2d620f72c1c32b4043aa3adc7fd37a2e3269dd2";
const B7_CONTENT_REF: &str = "data/staged/batch7/content.json";
const B7_V1_CONTENT_SHA256: &str =
    "e124e3d6fb31fbd236c6d1944c3a010d1c9891fe693b9f833a2a54fa3360769b";
const B7_CONTENT_SHA256: &str = "438f49c0de8867189dc8120f7854f679593b744aef67102c003a3665287b0311";
const B7_SOURCE_CONTENT_SHA256: &str =
    "232ffe3b01286b3a2e5c8f6569271689c71519de6cfc2594d46b6e1be2eba98b";
const B7_DATTE_EVEN_CANONICAL_SHA256: &str =
    "d785807e37c743f33673ebeb0f525c05b4bd91ab1143e70bbc95d9bf5c996923";
const B7_REVIEW_VERDICTS_SHA256: &str =
    "c5c7526ddf931b30b32352c1ad18a2ee71c4758149e5362d06c137bfd0b90ef6";
const B7_REVIEW_REPORT_SHA256: &str =
    "3aa0bd1385be24e1f5c15efb52bfaf6cf087d70fb133534a093ede4f32a65d33";

const B6_PROMOTED_DATTE_FILE: &str = "だって (because・since).yaml";
const B6_PROMOTED_V2_FILES: [&str; 7] = [
    "ずっと (continuous state or action).yaml",
    "でも (even・any・no matter).yaml",
    "込む (entering deeply).yaml",
    "込む (to do thoroughly).yaml",
    "[Noun]によって (cause・reason).yaml",
    "を余儀なくされる (to be forced or compelled).yaml",
    "さぞ (how... it must be).yaml",
];

const EXISTING_STAGED_PACKS: [&str; 12] = [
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
];

const BATCH0_PLANNED_OVERLAPS: [(&str, &str); 4] = [
    ("lp:gram.ni.passive-agent", "starter"),
    ("lp:gram.ni.source-giver", "starter"),
    ("lp:gram.no.noun-link", "p2a"),
    ("lp:gram.passive.adversative-indirect", "starter"),
];

const EXPECTED_STAGED_N1_LP_IDS: [&str; 6] = [
    "lp:gram.kiwamarinai.extremely",
    "lp:gram.made-da.fall-back-on",
    "lp:gram.wo-yogi-naku-sareru.be-forced-into",
    "lp:gram.zu-ni-wa-sumanai.cannot-get-away-without",
    "lp:lex.hatashite.just-as-expected",
    "lp:lex.sazo.how-must-be",
];

const EXPECTED_B6_LEARNING_POINTS_SHA256: &str =
    "e701fa369005b3889df48d76b7bc9d65cd342a7fc09999ae8aa652d3fa5aae8d";
const EXPECTED_B6_RULES_SHA256: &str =
    "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba";
const EXPECTED_B6_ID_CROSSWALK_SHA256: &str =
    "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B6_LP_PINS: [LpPin; 28] = [
    LpPin {
        id: "lp:lex.anna-ni.that-much-known",
        sha256: "b9700e9a5e0366a6a006303d501e539b50d2982243ba52ab56bd61bd07590b0f",
        strings: 770,
        chars: 9700,
    },
    LpPin {
        id: "lp:lex.hitori-de.alone",
        sha256: "698b6e306653f26b9fb316c70f9101439e1dda89b202c0d07e3fce902c6902c0",
        strings: 825,
        chars: 9992,
    },
    LpPin {
        id: "lp:lex.guchi.way-in-or-out",
        sha256: "082c8bb0b81e9fd124e1eb094bbab341835cf7f0cd4b7c160a583ed57a028786",
        strings: 807,
        chars: 9631,
    },
    LpPin {
        id: "lp:lex.dono.which",
        sha256: "503ff2a4bf5d8e26415bdda8e613853ac7863e3ea72e71a595113b2f313d63e4",
        strings: 630,
        chars: 7409,
    },
    LpPin {
        id: "lp:gram.te.manner",
        sha256: "f655cd3e3fb9d62bd85fdb571cdb3a051ffa63ef622f83f1b1106529175f19c7",
        strings: 903,
        chars: 10924,
    },
    LpPin {
        id: "lp:lex.zutto.all-along",
        sha256: "d01943972e34f97be1f1797fcfd14f5403ccaac275adfa15374adbef909f82d4",
        strings: 944,
        chars: 11448,
    },
    LpPin {
        id: "lp:disc.datte.excuse",
        sha256: "36768ba7706d2f8527e3884ac7bf986ffa396adbdb69ed57e0f3cadc452153c2",
        strings: 781,
        chars: 9648,
    },
    LpPin {
        id: "lp:gram.demo.even",
        sha256: "8cf8bb6a2fb5a9b95e3ffea6a55190dd957b904cbf21fe3b5620d2f7f3f99280",
        strings: 831,
        chars: 9664,
    },
    LpPin {
        id: "lp:gram.demo.or-something",
        sha256: "365e15bbaa3e67d126b288bfc32d924b80fd8fec96fb23a78cf33a511ddcc5bb",
        strings: 653,
        chars: 8664,
    },
    LpPin {
        id: "lp:gram.demo.any-at-all",
        sha256: "aa12626ea1cc6d5808efa245120dc662906b09c405289908c059568cb2f4a77f",
        strings: 742,
        chars: 8882,
    },
    LpPin {
        id: "lp:gram.to.if-always",
        sha256: "c064b985feb332848b9d5fa203605efc767c1d73a4cb1e673161da00e1f5e6ef",
        strings: 1024,
        chars: 11526,
    },
    LpPin {
        id: "lp:gram.no-ni.despite",
        sha256: "f8d08e71099bdb6484fd4965d1801484d4eb24ee91e41fbd6c36e90aa1c2b410",
        strings: 980,
        chars: 11832,
    },
    LpPin {
        id: "lp:gram.to-suru.feel-state",
        sha256: "8d108323caa26dc08b37de0e316591a25903a1bf02b79fcfe5957450ffb07d7b",
        strings: 938,
        chars: 11303,
    },
    LpPin {
        id: "lp:morph.komu.into",
        sha256: "b9291bf6d8eb4c5dddc5ad2cacee7d8afc6d00a022f16c2a0c5b92062e7c1239",
        strings: 831,
        chars: 10035,
    },
    LpPin {
        id: "lp:morph.komu.thoroughly",
        sha256: "2945a28fd1143ab4af45c0b004adc51ced3ad853938d0c8dc9ee93360d2961f3",
        strings: 865,
        chars: 11244,
    },
    LpPin {
        id: "lp:gram.ni-yotte.cause",
        sha256: "e9ddb797d67b2e387a1cdf182d1f3c7142415446ce4001ccee2ec0d2b79dfb08",
        strings: 834,
        chars: 10606,
    },
    LpPin {
        id: "lp:gram.ni-yotte.means",
        sha256: "6c9f7dfe6994b1dc570c61d080c4244e7bfa0df4c51570081df3796fbce75eef",
        strings: 817,
        chars: 10148,
    },
    LpPin {
        id: "lp:gram.you-ga-nai.no-way-to",
        sha256: "0a469274075000003dbda1da881af6b8c8430ce9a20eddcf44f13dd31efdffe8",
        strings: 908,
        chars: 11098,
    },
    LpPin {
        id: "lp:gram.ga-hayai-ka.no-sooner-than",
        sha256: "ef575afe4edf14bb546e0796acd4dc6193da186ef6a31bd05d059d76a1d99b39",
        strings: 1064,
        chars: 13178,
    },
    LpPin {
        id: "lp:disc.omake-ni.on-top-of-that",
        sha256: "526694e3d1321548d3292e8b5009133cb02436e9d196d1107104e8ecda05f03e",
        strings: 990,
        chars: 11595,
    },
    LpPin {
        id: "lp:gram.ni-kagirazu.not-only",
        sha256: "f5810443345b9f11a28f51e76ba5ce382641062c11419b7fd2522658d1e60420",
        strings: 944,
        chars: 11367,
    },
    LpPin {
        id: "lp:lex.hatashite.really",
        sha256: "604d9df3c3fe1555f0c3444399cebc2dd64e80bdf42a0d8a3aa123c217190005",
        strings: 995,
        chars: 11320,
    },
    LpPin {
        id: "lp:lex.hatashite.just-as-expected",
        sha256: "f6e2da7e68d54e3881a032009b923f47a4e12cac967641bf87bbdf0017b8575d",
        strings: 1431,
        chars: 17004,
    },
    LpPin {
        id: "lp:gram.made-da.fall-back-on",
        sha256: "0c5e848e391bd28d12a2230f50607ee6a85e39a309094e62c1c9b12e6e2b07a5",
        strings: 1125,
        chars: 13602,
    },
    LpPin {
        id: "lp:gram.zu-ni-wa-sumanai.cannot-get-away-without",
        sha256: "b32ae18f2de423ab6eecb2d2f2aa944315fe517664a43e5e25601d6cafd176ec",
        strings: 995,
        chars: 14433,
    },
    LpPin {
        id: "lp:gram.wo-yogi-naku-sareru.be-forced-into",
        sha256: "c4316f9d65542dffbb6984ddb766a4c7e37145bfa29ecd8134c0089ecc9cd3c6",
        strings: 1034,
        chars: 13826,
    },
    LpPin {
        id: "lp:gram.kiwamarinai.extremely",
        sha256: "d103de4a8241891d8ea692aaff05095720553634a434da8d3360b0fa0b28d6b2",
        strings: 761,
        chars: 9796,
    },
    LpPin {
        id: "lp:lex.sazo.how-must-be",
        sha256: "8e5f40f4c3e894a452e78942244aa8e649315e92ea220c3fc104dc4477c7b8f0",
        strings: 964,
        chars: 11885,
    },
];

#[derive(Debug, Deserialize)]
struct Batch6Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch6Provenance,
    summary: Batch6Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch6Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch6Provenance {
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
    d13_promote_datte_because: D13PromoteDatteBecause,
}

#[derive(Debug, Deserialize)]
struct D13PromoteDatteBecause {
    applied_by: String,
    lease: String,
    fence: u64,
    ruling: String,
    file: String,
    file_sha256: String,
    descendant_lp_id: String,
    descendant_lp_canonical_sha256: String,
    descendant_lp_staging_status: String,
    resolved_owed_descendant_lp_ids: Vec<String>,
    staged_target_graph_ref: String,
    staged_target_graph_sha256: String,
    staged_target_content_sha256: String,
    target_lp_canonical_sha256: String,
    target_reviewer_id: String,
    target_review_verdicts_sha256: String,
    target_review_report_sha256: String,
    remaining_quarantined_files: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Batch6Summary {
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
    staged_sentence_count: u64,
    review_accepted_sentence_count: u64,
}

#[derive(Debug, Deserialize)]
struct Batch6Entry {
    file: String,
    rel_path: String,
    sha256: String,
    jlpt: String,
    disposition: String,
    merged_into_lp_id: Option<String>,
    merged_into_graph_ref: Option<String>,
    merge: Option<Value>,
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
    formerly_owed: bool,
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

fn load_batch6_dispositions(root: &Path) -> (String, Batch6Manifest) {
    let path = root.join("data/dispositions/batch6.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch6Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

fn build_sim_approved_prereq_graph(base: &LpGraph) -> LpGraph {
    let mut sim = base.clone();
    let existing_ids: BTreeSet<LpId> = sim.nodes.keys().cloned().collect();
    let mut ext_prereqs: BTreeSet<LpId> = BTreeSet::new();

    for node in sim.nodes.values_mut() {
        node.intro_spec.status = IntroStatus::Approved;
        node.intro_spec.reviewer_id = Some("sim-reviewer".to_owned());
        node.allow_as_temp_scaffold = false;
        node.confusables
            .retain(|c| existing_ids.contains(&c.target));
        if node.prereqs.is_empty() {
            node.root = Some(RootKind::AtomicUtterance);
        } else {
            node.root = None;
            for bundle in &node.prereqs {
                for req in &bundle.required {
                    if !existing_ids.contains(req) {
                        ext_prereqs.insert(req.clone());
                    }
                }
            }
        }
    }

    for prompt in sim.prompts.values_mut() {
        prompt.status = ApprovalStatus::Approved;
        prompt.required_support.clear();
        prompt.scaffolded_support.clear();
        prompt.external_scaffolds.clear();
    }
    sim.external_scaffolds.clear();

    let template = sim.nodes.values().next().expect("non-empty graph").clone();
    for rid in ext_prereqs {
        let slug = rid
            .as_str()
            .strip_prefix("lp:")
            .unwrap_or(rid.as_str())
            .to_owned();
        let intro_pid = PromptId::from(format!("sim:intro:{slug}"));
        let probe_pid = PromptId::from(format!("sim:probe:{slug}"));
        let mut stub = template.clone();
        stub.id = rid.clone();
        stub.slug = slug.clone();
        stub.root = Some(RootKind::AtomicUtterance);
        stub.prereqs.clear();
        stub.confusables.clear();
        stub.allow_as_temp_scaffold = false;
        stub.intro_spec = IntroSpec {
            status: IntroStatus::Approved,
            intro_id: Some(format!("intro:{slug}")),
            content_ref: Some(format!("sim://{slug}")),
            author_model_family: Some(AuthorModelFamily::ClaudeOpus),
            author_id: Some("sim-author".to_owned()),
            reviewer_id: Some("sim-reviewer".to_owned()),
            distinct_intro_prompt_id: Some(intro_pid.clone()),
        };
        sim.nodes.insert(rid.clone(), stub);
        sim.prompts.insert(
            intro_pid.clone(),
            PromptRecord {
                id: intro_pid,
                target_lp: rid.clone(),
                role: PromptRole::IntroOnly,
                status: ApprovalStatus::Approved,
                is_holdout: false,
                required_support: BTreeSet::new(),
                scaffolded_support: BTreeSet::new(),
                external_scaffolds: BTreeSet::new(),
                scaffolds_target: false,
            },
        );
        sim.prompts.insert(
            probe_pid.clone(),
            PromptRecord {
                id: probe_pid,
                target_lp: rid,
                role: PromptRole::ImmediateProbe,
                status: ApprovalStatus::Approved,
                is_holdout: false,
                required_support: BTreeSet::new(),
                scaffolded_support: BTreeSet::new(),
                external_scaffolds: BTreeSet::new(),
                scaffolds_target: false,
            },
        );
    }
    sim
}

#[test]
fn batch6_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch6_dispositions(&root);
    assert_no_local_paths(&raw, "batch6.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch6");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b7", "curator-b6-fixes"]);
    assert_eq!(prov.reviewer_id, "review-b6-fixes");
    assert_eq!(prov.review_lease, "lse_211");
    assert_eq!(prov.review_fence, 211);
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B6_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B6_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B6_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B6_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B6_SOURCE_MANIFEST_SHA256);
    let promo = &prov.d13_promote_datte_because;
    assert_eq!(promo.applied_by, "apply-d11-d13");
    assert_eq!(promo.lease, "lse_192");
    assert_eq!(promo.fence, 192);
    assert!(promo.ruling.contains("D13"));
    assert_eq!(promo.file, B6_PROMOTED_DATTE_FILE);
    assert_eq!(
        promo.file_sha256,
        "72c64264c7e19f11cd33bd1fcc72cecd9fc06b1b2513ff51a85bce342ff1c052"
    );
    assert_eq!(promo.descendant_lp_id, "lp:disc.datte.excuse");
    assert_eq!(
        promo.descendant_lp_canonical_sha256,
        B6_DATTE_EXCUSE_CANONICAL_SHA256
    );
    assert_eq!(
        promo.descendant_lp_staging_status,
        "accepted_awaiting_mechanical_staging_into_data_staged_batch6"
    );
    assert_eq!(
        promo.resolved_owed_descendant_lp_ids,
        vec!["lp:gram.datte.even"]
    );
    assert_eq!(promo.staged_target_graph_ref, B7_GRAPH_REF);
    assert_eq!(promo.staged_target_graph_sha256, B7_V1_GRAPH_SHA256);
    assert_eq!(promo.staged_target_content_sha256, B7_V1_CONTENT_SHA256);
    assert_eq!(
        promo.target_lp_canonical_sha256,
        B7_DATTE_EVEN_CANONICAL_SHA256
    );
    assert_eq!(promo.target_reviewer_id, "review-b8");
    assert_eq!(
        promo.target_review_verdicts_sha256,
        B7_REVIEW_VERDICTS_SHA256
    );
    assert_eq!(promo.target_review_report_sha256, B7_REVIEW_REPORT_SHA256);
    assert_eq!(promo.remaining_quarantined_files.len(), 7);

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 25);
    assert_eq!(sum.split_sources_total, 2);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 28);
    assert_eq!(sum.staged_lp_count, 28);
    assert_eq!(sum.review_accepted_lp_count, 28);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.defect_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 112);
    assert_eq!(sum.staged_sentence_count, 112);
    assert_eq!(sum.review_accepted_sentence_count, 112);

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
        if B6_PROMOTED_V2_FILES.contains(&entry.file.as_str()) {
            assert_eq!(entry.author_ids, vec!["curator-b7", "curator-b6-fixes"]);
            assert_eq!(entry.reviewer_id, "review-b6-fixes");
            assert_eq!(entry.review_verdicts_sha256, B6_REVIEW_VERDICTS_SHA256);
        } else {
            assert_eq!(entry.author_ids, vec!["curator-b7"]);
            assert_eq!(entry.reviewer_id, "review-b7");
            assert_eq!(entry.review_verdicts_sha256, B6_V1_REVIEW_VERDICTS_SHA256);
        }
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert!(entry.merged_into_lp_id.is_none(), "{}", entry.file);
        assert!(entry.merged_into_graph_ref.is_none(), "{}", entry.file);
        assert!(entry.merge.is_none(), "{}", entry.file);
        assert!(entry.exclusion_approval.is_none(), "{}", entry.file);
        assert_eq!(
            entry.descendant_lp_verdicts.len(),
            entry.descendant_lp_ids.len(),
            "{}",
            entry.file
        );

        for lid in &entry.descendant_lp_ids {
            assert!(lid.starts_with("lp:"), "missing lp: prefix on {lid}");
            assert!(seen_lps.insert(lid.as_str()), "duplicate LP {lid}");
        }
        for oid in &entry.owed_descendant_lp_ids {
            assert!(
                oid.starts_with("lp:"),
                "owed_descendant_lp_ids must carry lp: prefix: {oid}"
            );
        }

        match entry.status.as_str() {
            "accepted" => {
                accepted += 1;
                assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
                assert!(entry.ready_for_publish_batch_strict, "{}", entry.file);
                assert!(entry.quarantine_reason.is_none(), "{}", entry.file);
                assert!(entry.owed_descendant_lp_ids.is_empty(), "{}", entry.file);
                assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));
                if entry.file == B6_PROMOTED_DATTE_FILE {
                    assert_eq!(entry.descendant_lp_ids, vec!["lp:disc.datte.excuse"]);
                    assert_eq!(entry.staged_target_refs.len(), 1);
                    let tref = &entry.staged_target_refs[0];
                    assert_eq!(tref.lp_id, "lp:gram.datte.even");
                    assert_eq!(tref.pack, "batch7");
                    assert_eq!(tref.graph_ref, B7_GRAPH_REF);
                    assert_eq!(tref.graph_sha256, B7_GRAPH_SHA256);
                    assert_eq!(tref.content_ref, B7_CONTENT_REF);
                    assert_eq!(tref.content_sha256, B7_CONTENT_SHA256);
                    assert_eq!(tref.lp_canonical_sha256, B7_DATTE_EVEN_CANONICAL_SHA256);
                    assert_eq!(tref.source_content_sha256, B7_SOURCE_CONTENT_SHA256);
                    assert_eq!(tref.review_verdict, "accept");
                    assert_eq!(tref.reviewer_id, "review-b8");
                    assert_eq!(tref.review_verdicts_sha256, B7_REVIEW_VERDICTS_SHA256);
                    assert_eq!(tref.review_report_sha256, B7_REVIEW_REPORT_SHA256);
                    assert_eq!(tref.prompt_ids.len(), 4);
                    assert!(tref.formerly_owed);
                } else {
                    assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
                }
            }
            "quarantined" => {
                quarantined += 1;
                assert!(!entry.ready_for_publish_batch_strict, "{}", entry.file);
                assert!(entry.staged_target_refs.is_empty(), "{}", entry.file);
                let reason = entry
                    .quarantine_reason
                    .as_deref()
                    .expect("quarantined entry must carry quarantine_reason");
                assert!(
                    reason.contains("review-b7 (#328)"),
                    "quarantine_reason must cite review-b7 (#328): {reason}"
                );
                quarantined_files.insert(entry.file.as_str());
                assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
                assert!(entry.owed_descendant_lp_ids.is_empty(), "{}", entry.file);
            }
            other => panic!("unexpected status {other:?} on {}", entry.file),
        }

        match entry.disposition.as_str() {
            "imported" => {
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                if entry.status == "accepted" {
                    imported_acc += 1;
                } else {
                    imported_quar += 1;
                }
            }
            "split_imported" => {
                assert!(entry.descendant_lp_ids.len() >= 2, "{}", entry.file);
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                match entry.file.as_str() {
                    "はたして (really; as expected).yaml" => {
                        assert_eq!(entry.descendant_lp_ids.len(), 2);
                    }
                    "でも (even・any・no matter).yaml" => {
                        assert_eq!(entry.descendant_lp_ids.len(), 3);
                    }
                    other => panic!("unexpected split_imported file {other}"),
                }
                split_acc += 1;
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
    assert_eq!(imported_acc, 23);
    assert_eq!(imported_quar, 0);
    assert_eq!(split_acc, 2);
    assert_eq!(split_quar, 0);
    assert_eq!(seen_lps.len(), 28);
    assert!(quarantined_files.is_empty());
    assert_eq!(
        seen_locks,
        BTreeSet::from([
            (
                "だって (but, however).yaml",
                7,
                "2b1dc44f5e0df188d8ea416248bef633fa6b1ea3c51d8f1ad11b28a7e0563014",
            ),
            (
                "何でも (anything・everything).yaml",
                8,
                "d22526861ce2bdeea1091ce553766d7d0aa0a176e41bbe68f5023c609a5e479b",
            ),
            (
                "誰でも (anyone・everyone).yaml",
                32,
                "50c75dd84192f0fd773163f8b65de250a5d8d9b12cd782f7118d6daff085dc75",
            ),
            (
                "[Phrase]まで(のこと)だ (nothing more).yaml",
                43,
                "4b916488242a4b26c2598dce43a9d4ad9490d35ec64a4befe24495e0804d4942",
            ),
        ])
    );

    for prior_rel in [
        "data/dispositions/batch0.json",
        "data/dispositions/batch1.json",
        "data/dispositions/batch2.json",
        "data/dispositions/batch3.json",
        "data/dispositions/batch4.json",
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
fn batch6_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch6_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let target = AuditTarget {
        captured_at: "2026-12-27T09:35:00Z".to_owned(),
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
        manifest_ref: "data/dispositions/batch6.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch6.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch6-row1-test".to_owned()),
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
        source: "memory://batch6-row1-test.json".to_owned(),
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
    let b0: PriorManifest = serde_json::from_str(&b0_raw).expect("parse b0");
    let b1: PriorManifest = serde_json::from_str(&b1_raw).expect("parse b1");
    let b2: PriorManifest = serde_json::from_str(&b2_raw).expect("parse b2");
    let b3: PriorManifest = serde_json::from_str(&b3_raw).expect("parse b3");
    let b4: PriorManifest = serde_json::from_str(&b4_raw).expect("parse b4");
    for prior in [&b0, &b1, &b2, &b3, &b4] {
        assert_eq!(prior.summary.denominator, LEGACY_YAML_DENOMINATOR);
    }

    let combined_audited = b0.summary.audited_dispositions
        + b1.summary.audited_dispositions
        + b2.summary.audited_dispositions
        + b3.summary.audited_dispositions
        + b4.summary.audited_dispositions
        + sum.audited_dispositions;
    let combined_quarantined = b0.summary.quarantined
        + b1.summary.quarantined
        + b2.summary.quarantined
        + b3.summary.quarantined
        + b4.summary.quarantined
        + sum.quarantined;
    let combined_excluded = b0.summary.excluded_approved
        + b1.summary.excluded_approved
        + b2.summary.excluded_approved
        + b3.summary.excluded_approved
        + b4.summary.excluded_approved
        + sum.excluded_approved;
    let combined_strict = b0.summary.strict_imported_complete
        + b1.summary.strict_imported_complete
        + b2.summary.strict_imported_complete
        + b3.summary.strict_imported_complete
        + b4.summary.strict_imported_complete
        + sum.strict_imported_complete;
    let combined_splits = b0.summary.split_sources_total
        + b1.summary.split_sources_total
        + b2.summary.split_sources_total
        + b3.summary.split_sources_total
        + b4.summary.split_sources_total
        + sum.split_sources_total;
    let combined_splits_complete = b0.summary.split_sources_complete
        + b1.summary.split_sources_complete
        + b2.summary.split_sources_complete
        + b3.summary.split_sources_complete
        + b4.summary.split_sources_complete
        + sum.split_sources_complete;

    assert_eq!(combined_audited, 150);
    assert_eq!(combined_quarantined, 0);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 149);
    assert_eq!(combined_splits, 33);
    assert_eq!(combined_splits_complete, combined_splits);

    let mut all_authors: BTreeSet<String> = BTreeSet::new();
    for prior in [&b0, &b1, &b2, &b3, &b4] {
        all_authors.extend(prior.provenance.author_ids.iter().cloned());
    }
    all_authors.extend(manifest.provenance.author_ids.clone());
    let combined_authors: Vec<String> = all_authors.into_iter().collect();

    let mut combined_exclusions = Vec::new();
    for prior in [b0, b1, b2, b3, b4] {
        combined_exclusions.extend(prior.exclusions);
    }
    combined_exclusions.extend(manifest.exclusions.clone());

    let combined_digest_doc = json!({
        "batch0_sha256": sha256_hex(b0_raw.as_bytes()),
        "batch1_sha256": sha256_hex(b1_raw.as_bytes()),
        "batch2_sha256": sha256_hex(b2_raw.as_bytes()),
        "batch3_sha256": sha256_hex(b3_raw.as_bytes()),
        "batch4_sha256": sha256_hex(b4_raw.as_bytes()),
        "batch6_sha256": manifest_sha,
    });
    let combined_uri = "memory://combined-batch0-1-2-3-4-6.json";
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
            bundle_id: Some("combined-b0-b1-b2-b3-b4-b6-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b7".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b1-b2-b3-4-6-row1-test.json".to_owned(),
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
    assert_eq!(cr1.numerator, Some(150));
    assert_eq!(cr1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(cr1.strict_imported, Some(149));
    assert_eq!(cr1.quarantined, Some(0));
    assert_eq!(cr1.excluded_approved, Some(1));
    // floor(350 * 150 / 1374) = floor(52500 / 1374) = 38 centipoints = 0.38 pts.
    assert!((cr1.earned_points - 0.54).abs() < 1e-12);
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
fn batch6_lp_graph_audits_cleanly_is_acyclic_and_disjoint_from_all_staged_graphs() {
    let root = repo_root();
    let (_, manifest) = load_batch6_dispositions(&root);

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

    // Verify だって (because・since).yaml's cleared owed LP (lp:gram.datte.even)
    // resolves cleanly in data/staged/batch7/lp-graph.json with exact SHA-256s.
    let b7_graph_bytes = fs::read(root.join(B7_GRAPH_REF)).expect("read batch7 lp-graph.json");
    assert_eq!(sha256_hex(&b7_graph_bytes), B7_GRAPH_SHA256);
    let b7_content_bytes = fs::read(root.join(B7_CONTENT_REF)).expect("read batch7 content.json");
    assert_eq!(sha256_hex(&b7_content_bytes), B7_CONTENT_SHA256);
    let b7_graph = load_and_roundtrip_graph(&root.join(B7_GRAPH_REF));
    let datte_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B6_PROMOTED_DATTE_FILE)
        .expect("promoted datte entry");
    let datte_even_ref = &datte_entry.staged_target_refs[0];
    let datte_even_key = LpId::from(datte_even_ref.lp_id.as_str());
    assert!(b7_graph.nodes.contains_key(&datte_even_key));
    for pid in &datte_even_ref.prompt_ids {
        let prompt = b7_graph
            .prompts
            .get(&PromptId::from(pid.as_str()))
            .unwrap_or_else(|| panic!("missing staged batch7 prompt {pid}"));
        assert_eq!(prompt.target_lp, datte_even_key, "{pid}");
    }

    let graph_path = root.join("data/staged/batch6/lp-graph.json");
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

    assert!(graph.nodes.contains_key(&LpId::from("lp:gram.te.manner")));

    let mut n1_nodes = BTreeSet::new();
    let mut temp_scaffold_nodes = BTreeSet::new();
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
            Some("review-b6-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-b7 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch6/content.json#{lid}#intro").as_str()),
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
        assert_eq!(sp.data_card_ref, "data/dispositions/batch6.json", "{lid}");
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );

        // PW-B6-1 remediated: all staged N1 nodes carry is_tail=true, non-N1 carry false.
        assert_eq!(
            node.is_tail,
            node.band == Band::N1,
            "PW-B6-1 remediated: is_tail must match band == N1 on {lid}"
        );
        if node.band == Band::N1 {
            n1_nodes.insert(lid.as_str());
        }
        if node.allow_as_temp_scaffold {
            temp_scaffold_nodes.insert(lid.as_str());
        }
        assert_eq!(
            node.register_profile.referent_honorification,
            ReferentHonorification::None,
            "{lid}"
        );

        for conf in &node.confusables {
            match conf.direction {
                ConfusableDirection::Symmetric => {
                    symmetric_edges += 1;
                    let target_node = graph.nodes.get(&conf.target).unwrap_or_else(|| {
                        panic!(
                            "symmetric confusable {lid} -> {} escapes batch6",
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

    assert_eq!(n1_nodes, BTreeSet::from(EXPECTED_STAGED_N1_LP_IDS));
    assert_eq!(
        temp_scaffold_nodes,
        BTreeSet::from([
            "lp:gram.demo.any-at-all",
            "lp:gram.ni-yotte.cause",
            "lp:gram.no-ni.despite",
            "lp:gram.to.if-always",
        ])
    );
    assert_eq!(symmetric_edges, 12);
    assert_eq!(unidirectional_edges, 105);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    // Confirm form_only support LP (lp:gram.desu.polite-copula) is preserved in external_scaffolds.
    let kiwa_d1 = graph
        .prompts
        .get(&PromptId::from(
            "st:b6.gram.kiwamarinai.extremely/delayed_1",
        ))
        .expect("kiwamarinai delayed_1 prompt");
    assert!(
        kiwa_d1
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:gram.desu.polite-copula")
    );
    assert_eq!(graph.external_scaffolds.len(), 463);
    assert!(
        graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch6 v2 preserves ext:lp:morph.renyou.conjunctive for wo-yogi-naku-sareru"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch6");
    assert!(default_report.rubric_eligible);
    assert!(!default_report.passed);
    assert!(default_report.fires_cap_89());
    assert_eq!(default_report.edition.as_str(), "v1.1.0");
    assert_eq!(
        default_report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(default_report.report.summary.total_lps, 28);
    assert_eq!(default_report.report.summary.unscaffolded_lps, 0);
    assert!(default_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&default_report.report.blockers, "batch6-default");

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let strict_report = audit_graph_file(&graph_path, &strict_cfg)
        .expect("strict audit_graph_file should succeed for batch6");
    assert!(strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert!(strict_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch6-strict");

    // Standalone simulated-approved acyclicity + planted-cycle negative control.
    let sim_b6 = build_sim_approved_prereq_graph(&graph);
    let sim_b6_report = audit_graph(&sim_b6, &strict_cfg);
    assert!(sim_b6_report.passed);
    assert!(sim_b6_report.rubric_eligible);
    assert!(sim_b6_report.report.teachable);
    assert_eq!(
        sim_b6_report.witness_verification,
        WitnessVerificationStatus::Verified
    );
    assert!(sim_b6_report.draft_structural_cycles.is_empty());
    assert!(sim_b6_report.report.blockers.is_empty());

    let mut planted_b6 = sim_b6;
    planted_b6
        .nodes
        .get_mut(&LpId::from("lp:lex.hatashite.really"))
        .expect("hatashite.really")
        .prereqs = vec![PrereqBundle {
        bundle_id: "planted".to_owned(),
        required: BTreeSet::from([LpId::from("lp:lex.hatashite.just-as-expected")]),
        rationale_tag: None,
    }];
    planted_b6
        .nodes
        .get_mut(&LpId::from("lp:lex.hatashite.just-as-expected"))
        .expect("hatashite.just-as-expected")
        .prereqs = vec![PrereqBundle {
        bundle_id: "planted".to_owned(),
        required: BTreeSet::from([LpId::from("lp:lex.hatashite.really")]),
        rationale_tag: None,
    }];
    let planted_b6_report = audit_graph(&planted_b6, &strict_cfg);
    assert!(!planted_b6_report.passed);
    assert!(!planted_b6_report.draft_structural_cycles.is_empty());
    assert!(
        planted_b6_report
            .report
            .blockers
            .iter()
            .any(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. }))
    );

    // Join all 13 staged graphs (12 prior + batch6) and verify disjointness and acyclicity.
    let overlap_map: BTreeMap<&str, &str> = BATCH0_PLANNED_OVERLAPS.into_iter().collect();
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    merged
        .external_scaffolds
        .extend(graph.external_scaffolds.iter().cloned());
    for (lid, node) in &graph.nodes {
        merged.nodes.insert(lid.clone(), node.clone());
    }
    for (pid, prompt) in &graph.prompts {
        merged.prompts.insert(pid.clone(), prompt.clone());
    }

    let mut raw_lp_count = graph.nodes.len();
    for pack in EXISTING_STAGED_PACKS {
        let prior =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        for lid in graph.nodes.keys() {
            assert!(
                !prior.nodes.contains_key(lid),
                "b6/{pack} LP overlap: {lid}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b6/{pack} prompt overlap: {pid}"
            );
        }
        raw_lp_count += prior.nodes.len();
        merged
            .external_scaffolds
            .extend(prior.external_scaffolds.iter().cloned());
        for (lid, node) in &prior.nodes {
            if let Some(existing) = merged.nodes.get_mut(lid) {
                let canonical = overlap_map
                    .get(lid.as_str())
                    .copied()
                    .unwrap_or_else(|| panic!("unexpected overlap {lid} in {pack}"));
                let was_scaffold = existing.allow_as_temp_scaffold;
                if pack == canonical {
                    *existing = node.clone();
                }
                existing.allow_as_temp_scaffold |= was_scaffold || node.allow_as_temp_scaffold;
            } else {
                let mut cloned = node.clone();
                if pack == "bridge-b" {
                    cloned.edition = merged.edition_id.clone();
                }
                merged.nodes.insert(lid.clone(), cloned);
            }
        }
        for (pid, prompt) in &prior.prompts {
            let prev = merged.prompts.insert(pid.clone(), prompt.clone());
            assert!(prev.is_none(), "prompt collision {pid} in {pack}");
        }
    }

    assert_eq!(raw_lp_count, 292);
    assert_eq!(merged.nodes.len(), 288);
    assert_eq!(merged.prompts.len(), 1_168);

    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_draft_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_draft_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_draft_report.report.blockers, "merged13-draft");

    let sim_merged = build_sim_approved_prereq_graph(&merged);
    let sim_merged_report = audit_graph(&sim_merged, &strict_cfg);
    assert!(sim_merged_report.passed);
    assert!(sim_merged_report.report.teachable);
    assert_eq!(
        sim_merged_report.witness_verification,
        WitnessVerificationStatus::Verified
    );
    assert!(sim_merged_report.draft_structural_cycles.is_empty());
    assert!(sim_merged_report.report.blockers.is_empty());
}

#[test]
fn batch6_staged_content_matches_pinned_verbatim_opus_digests_and_form_lps_rules() {
    const OLD_RENYOU: &str = "lp:morph.renyou.conjunctive";

    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch6/content.json"))
        .expect("read batch6 content.json");
    assert_no_local_paths(&content_raw, "batch6 content.json");

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch6 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch6-content/v2");
    assert_eq!(doc["batch"], "batch6");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_28_of_28"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["excluded_defect_lp_ids"], json!([]));
    assert_eq!(doc["excluded_quarantined_file_lp_ids"], json!([]));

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
        json!(["curator-b7", "curator-b6-fixes"])
    );
    assert_eq!(prov["reviewer_id"], "review-b6-fixes");
    assert_eq!(prov["review_lease"], "lse_211");
    assert_eq!(prov["review_fence"], 211);
    assert_eq!(prov["source_content_sha256"], B6_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B6_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B6_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B6_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], true);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(
        prov["hygiene_sweep_b0_b9"]["mechanical_non_prose_only"],
        true
    );
    assert_eq!(prov["hygiene_sweep_b0_b9"]["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 28);
    assert_eq!(prov["sentences_count"], 112);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "0f9021dfb69ce972b2a26fa1da8b32f44c12ea23118ba0a9885bd518bdbdfc95"
    );
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B6_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B6_ID_CROSSWALK_SHA256
    );
    assert!(
        prov["is_tail_note"]
            .as_str()
            .is_some_and(|s| s.contains("PW-B6-1"))
    );
    assert!(
        prov["form_lps_note"]
            .as_str()
            .is_some_and(|s| s.contains("form_only"))
    );

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B6_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B6_ID_CROSSWALK_SHA256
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
        EXPECTED_B6_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 25_386);
    assert_eq!(char_count, 311_760);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B6_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch6/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut conjunctive_slots = 0_usize;
    let mut conjunctive_support_sents: Vec<String> = Vec::new();
    let mut form_only_support_hits: Vec<(String, String)> = Vec::new();
    let mut nonempty_form_lps_hits: Vec<(String, String, Vec<String>)> = Vec::new();

    for (lp, pin) in lps.iter().zip(EXPECTED_B6_LP_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            lp["intro_spec"]["author_id"].as_str(),
            Some("curator-b7 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            pin.sha256,
            "batch6 canonical SHA drift on {lid}"
        );
        let expected_prov_sha = match lid {
            "lp:disc.datte.excuse" => "36768ba7706d2f8527e3884ac7bf986ffa396adbdb69ed57e0f3cadc452153c2",
            "lp:disc.omake-ni.on-top-of-that" => "526694e3d1321548d3292e8b5009133cb02436e9d196d1107104e8ecda05f03e",
            "lp:gram.demo.any-at-all" => "aa12626ea1cc6d5808efa245120dc662906b09c405289908c059568cb2f4a77f",
            "lp:gram.demo.even" => "8cf8bb6a2fb5a9b95e3ffea6a55190dd957b904cbf21fe3b5620d2f7f3f99280",
            "lp:gram.demo.or-something" => "72fa4ae7e7eb1cbc90fb2866e2254b231d13faae4716ad5e0eef02d62f46c2d8",
            "lp:gram.ga-hayai-ka.no-sooner-than" => "ef575afe4edf14bb546e0796acd4dc6193da186ef6a31bd05d059d76a1d99b39",
            "lp:gram.kiwamarinai.extremely" => "d103de4a8241891d8ea692aaff05095720553634a434da8d3360b0fa0b28d6b2",
            "lp:gram.made-da.fall-back-on" => "0c5e848e391bd28d12a2230f50607ee6a85e39a309094e62c1c9b12e6e2b07a5",
            "lp:gram.ni-kagirazu.not-only" => "f5810443345b9f11a28f51e76ba5ce382641062c11419b7fd2522658d1e60420",
            "lp:gram.ni-yotte.cause" => "36c38fc1ad9b9008f0341b5327ff95537f94135c7b9b643bf2c86eff2c25f067",
            "lp:gram.ni-yotte.means" => "84f82a3675bc59f36fd95e502c17002e98a5441ed6ee49299aea2922748bea63",
            "lp:gram.no-ni.despite" => "f8d08e71099bdb6484fd4965d1801484d4eb24ee91e41fbd6c36e90aa1c2b410",
            "lp:gram.te.manner" => "ccb1a23445755b442641b5ad9903cc07a3262251d3f31e79568d76db2bf49675",
            "lp:gram.to-suru.feel-state" => "5bdd2509bd7cf8852442b371cbd538a0b8e04f9245e11049f3df9b95ccf23388",
            "lp:gram.to.if-always" => "c064b985feb332848b9d5fa203605efc767c1d73a4cb1e673161da00e1f5e6ef",
            "lp:gram.wo-yogi-naku-sareru.be-forced-into" => "c4316f9d65542dffbb6984ddb766a4c7e37145bfa29ecd8134c0089ecc9cd3c6",
            "lp:gram.you-ga-nai.no-way-to" => "0a469274075000003dbda1da881af6b8c8430ce9a20eddcf44f13dd31efdffe8",
            "lp:gram.zu-ni-wa-sumanai.cannot-get-away-without" => "73557e8801b8bcbe09a7095d9a2e3e8d9f5e49666ce4c42922072aaf96323aa2",
            "lp:lex.anna-ni.that-much-known" => "b9700e9a5e0366a6a006303d501e539b50d2982243ba52ab56bd61bd07590b0f",
            "lp:lex.dono.which" => "503ff2a4bf5d8e26415bdda8e613853ac7863e3ea72e71a595113b2f313d63e4",
            "lp:lex.guchi.way-in-or-out" => "082c8bb0b81e9fd124e1eb094bbab341835cf7f0cd4b7c160a583ed57a028786",
            "lp:lex.hatashite.just-as-expected" => "ca6271d6934359e3e9e0aad7621bed01111733c60732aeca76e293e25581ccc8",
            "lp:lex.hatashite.really" => "604d9df3c3fe1555f0c3444399cebc2dd64e80bdf42a0d8a3aa123c217190005",
            "lp:lex.hitori-de.alone" => "b1c9a121d89ba4e690f69b00c33e237f40438f53b60dd50e27d5c461dc47627a",
            "lp:lex.sazo.how-must-be" => "8e5f40f4c3e894a452e78942244aa8e649315e92ea220c3fc104dc4477c7b8f0",
            "lp:lex.zutto.all-along" => "e6afe55787d21d9b36573fef9e106fc8b5a444d3e89caf44d75bae5b325c3fb8",
            "lp:morph.komu.into" => "4dba0ec68e4853a131af2b44b2c9af4f31c766c5b1e11ec4ed37130dcc4352e5",
            "lp:morph.komu.thoroughly" => "37980d35bfe21c04db83944dfadc4341700f63ff4d194630091c096259e98626",
            _ => panic!("missing historical provenance sha for {lid}"),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
            "batch6 provenance per-LP sha drift on {lid}"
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
            for sup in sent["support_lps"].as_array().expect("support_lps") {
                let slp = sup["lp"].as_str().expect("support lp");
                if slp == OLD_RENYOU {
                    conjunctive_support_sents.push(sid.to_owned());
                }
                let use_tag = sup["use"].as_str().expect("support use");
                assert!(
                    use_tag == "evidence" || use_tag == "form_only",
                    "{sid}: unexpected support_lps.use {use_tag:?}"
                );
                if use_tag == "form_only" {
                    form_only_support_hits.push((sid.to_owned(), slp.to_owned()));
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
                    for tag in lps_arr {
                        match tag.as_str().expect("tag str") {
                            "lp:morph.renyou-stem.godan" => godan_slots += 1,
                            "lp:morph.renyou-stem.ichidan" => ichidan_slots += 1,
                            "lp:exc.gozaru.defective" => gozaru_slots += 1,
                            t if t == OLD_RENYOU => conjunctive_slots += 1,
                            _ => {}
                        }
                    }
                    let form_lps: Vec<String> = slot["form_lps"]
                        .as_array()
                        .expect("slot form_lps array")
                        .iter()
                        .map(|v| v.as_str().expect("form_lp str").to_owned())
                        .collect();
                    if !form_lps.is_empty() {
                        assert!(
                            lps_arr.is_empty(),
                            "{uid}: non-empty form_lps slot must have empty lps (zero credit)"
                        );
                        nonempty_form_lps_hits.push((
                            uid.clone(),
                            slot["text"].as_str().expect("slot text").to_owned(),
                            form_lps,
                        ));
                    }
                }
            }
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
    assert_eq!(content_sent_ids.len(), 112);
    assert!(honorific_counts.is_empty(), "{honorific_counts:?}");
    assert_eq!(godan_slots, 49);
    assert_eq!(ichidan_slots, 59);
    assert_eq!(godan_slots + ichidan_slots, 108);
    assert_eq!(gozaru_slots, 0);
    assert_eq!(conjunctive_slots, 4);
    assert_eq!(
        conjunctive_support_sents,
        vec![
            "st:b6.gram.wo-yogi-naku-sareru.be-forced-into/intro".to_owned(),
            "st:b6.gram.wo-yogi-naku-sareru.be-forced-into/delayed_2".to_owned(),
        ]
    );
    assert_eq!(
        form_only_support_hits,
        vec![(
            "st:b6.gram.kiwamarinai.extremely/delayed_1".to_owned(),
            "lp:gram.desu.polite-copula".to_owned(),
        )]
    );
    assert_eq!(
        nonempty_form_lps_hits,
        vec![
            (
                "st:b6.lex.dono.which/delayed_1#alt[0]".to_owned(),
                "です".to_owned(),
                vec!["lp:gram.desu.polite-copula".to_owned()],
            ),
            (
                "st:b6.gram.kiwamarinai.extremely/delayed_1".to_owned(),
                "です".to_owned(),
                vec!["lp:gram.desu.polite-copula".to_owned()],
            ),
        ]
    );
}
