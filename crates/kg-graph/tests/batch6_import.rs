//! Integration tests verifying the Batch 6 (18/25 strict Option A + D13)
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

const B6_SOURCE_DISPOSITIONS_SHA256: &str =
    "c803fc319ca870b9bfe05c98e10d55eb78e0fc87a9ebe26ea7ef57cbfa69322f";
const B6_SOURCE_CONTENT_SHA256: &str =
    "775bb9db95d550089ff8dd467a63395669e50b4ebedae20d65a3ccca370d721b";
const B6_REVIEW_VERDICTS_SHA256: &str =
    "1161e8aef2283f81d533172a4a2c6f005dc1e28a4540ed7d50b3d7d253671ee3";
const B6_REVIEW_REPORT_SHA256: &str =
    "529ceb6f66c165216dd926961b114cef44a5cc277e740f8b27efd6fdaabc40c9";
const B6_SOURCE_MANIFEST_SHA256: &str =
    "5fbb0b92739598015b5ba83523727e11ea1b9a61faa1607257ee19ab94f9fffc";
const B6_DATTE_EXCUSE_CANONICAL_SHA256: &str =
    "36768ba7706d2f8527e3884ac7bf986ffa396adbdb69ed57e0f3cadc452153c2";
const B7_GRAPH_REF: &str = "data/staged/batch7/lp-graph.json";
const B7_GRAPH_SHA256: &str = "82dd66d547374f56914cb16d372747ccad7b3728148e7a1450ad8dd3f2d35978";
const B7_CONTENT_REF: &str = "data/staged/batch7/content.json";
const B7_CONTENT_SHA256: &str = "e124e3d6fb31fbd236c6d1944c3a010d1c9891fe693b9f833a2a54fa3360769b";
const B7_SOURCE_CONTENT_SHA256: &str =
    "232ffe3b01286b3a2e5c8f6569271689c71519de6cfc2594d46b6e1be2eba98b";
const B7_DATTE_EVEN_CANONICAL_SHA256: &str =
    "d785807e37c743f33673ebeb0f525c05b4bd91ab1143e70bbc95d9bf5c996923";
const B7_REVIEW_VERDICTS_SHA256: &str =
    "c5c7526ddf931b30b32352c1ad18a2ee71c4758149e5362d06c137bfd0b90ef6";
const B7_REVIEW_REPORT_SHA256: &str =
    "3aa0bd1385be24e1f5c15efb52bfaf6cf087d70fb133534a093ede4f32a65d33";

const B6_QUAR_ZUTTO_FILE: &str = "ずっと (continuous state or action).yaml";
const B6_PROMOTED_DATTE_FILE: &str = "だって (because・since).yaml";
const B6_QUAR_DEMO_FILE: &str = "でも (even・any・no matter).yaml";
const B6_QUAR_KOMU_INTO_FILE: &str = "込む (entering deeply).yaml";
const B6_QUAR_KOMU_THOROUGHLY_FILE: &str = "込む (to do thoroughly).yaml";
const B6_QUAR_NI_YOTTE_CAUSE_FILE: &str = "[Noun]によって (cause・reason).yaml";
const B6_QUAR_YOGI_NAKU_FILE: &str = "を余儀なくされる (to be forced or compelled).yaml";
const B6_QUAR_SAZO_FILE: &str = "さぞ (how... it must be).yaml";

const QUARANTINED_FILE_ACCEPTED_LP_IDS: [&str; 2] = ["lp:disc.datte.excuse", "lp:gram.demo.even"];

const EXCLUDED_HELD_LP_IDS: [&str; 2] = ["lp:morph.komu.into", "lp:morph.komu.thoroughly"];

const EXCLUDED_DEFECT_LP_IDS: [&str; 6] = [
    "lp:gram.demo.any-at-all",
    "lp:gram.demo.or-something",
    "lp:gram.ni-yotte.cause",
    "lp:gram.wo-yogi-naku-sareru.be-forced-into",
    "lp:lex.sazo.how-must-be",
    "lp:lex.zutto.all-along",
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

const EXPECTED_STAGED_N1_LP_IDS: [&str; 4] = [
    "lp:gram.kiwamarinai.extremely",
    "lp:gram.made-da.fall-back-on",
    "lp:gram.zu-ni-wa-sumanai.cannot-get-away-without",
    "lp:lex.hatashite.just-as-expected",
];

const EXPECTED_B6_LEARNING_POINTS_SHA256: &str =
    "0886459a6d80e68b85e14369f7d48449f2a0c9d0245cd2701f8aca0fe0402ec1";
const EXPECTED_B6_RULES_SHA256: &str =
    "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba";
const EXPECTED_B6_ID_CROSSWALK_SHA256: &str =
    "9d3f75785794059cc0dad14d4650606e80ee7e897b641e2d31f4c9a5d19179f9";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B6_LP_PINS: [LpPin; 18] = [
    LpPin {
        id: "lp:lex.anna-ni.that-much-known",
        sha256: "a501776206140af4451831488474ac2980c6a9f79c66732904eaecb5520d3356",
        strings: 767,
        chars: 9_654,
    },
    LpPin {
        id: "lp:lex.hitori-de.alone",
        sha256: "55987c2d7256b50749586d3470b6eacba82e641618b43aef3f502c358cf6390f",
        strings: 822,
        chars: 9_930,
    },
    LpPin {
        id: "lp:lex.guchi.way-in-or-out",
        sha256: "8982aa53ec73224f386aa81325a18f42991ccffa506da470793a2b9ef06eb9f5",
        strings: 804,
        chars: 9_621,
    },
    LpPin {
        id: "lp:lex.dono.which",
        sha256: "0e425e7c9880ab32d76f46bf2b4865ddbe10bc24b0ed31c8c7fdc9690e576d7d",
        strings: 627,
        chars: 7_401,
    },
    LpPin {
        id: "lp:gram.te.manner",
        sha256: "f0840c193d7ac95d745fc75e72117f1d370ebffa990be485a536c8a9b8635d41",
        strings: 903,
        chars: 10_918,
    },
    LpPin {
        id: "lp:gram.to.if-always",
        sha256: "efb749a96b5d317dbdc08f682b964a0dd527902ef8ed298e6d72987d384118ce",
        strings: 1_024,
        chars: 11_526,
    },
    LpPin {
        id: "lp:gram.no-ni.despite",
        sha256: "2b0f6ac71bebc827807a980bb61f653152469e9556a0fe7fa0a9066752530a19",
        strings: 980,
        chars: 11_832,
    },
    LpPin {
        id: "lp:gram.to-suru.feel-state",
        sha256: "6b28739bfc5d34db5d4651c96db169017d7ddefe36cbeb20de28a7f05b988fbb",
        strings: 938,
        chars: 11_238,
    },
    LpPin {
        id: "lp:gram.ni-yotte.means",
        sha256: "89746d5605b459b1da4671d6fbbef84de16efb39face43b0a3d26fc02bd226aa",
        strings: 817,
        chars: 10_142,
    },
    LpPin {
        id: "lp:gram.you-ga-nai.no-way-to",
        sha256: "64583c1ee2ac5ff1843e999f0c7fa2e7d427a94c5ab4826ed702373b018bff0f",
        strings: 908,
        chars: 11_098,
    },
    LpPin {
        id: "lp:gram.ga-hayai-ka.no-sooner-than",
        sha256: "ef575afe4edf14bb546e0796acd4dc6193da186ef6a31bd05d059d76a1d99b39",
        strings: 1_064,
        chars: 13_178,
    },
    LpPin {
        id: "lp:disc.omake-ni.on-top-of-that",
        sha256: "526694e3d1321548d3292e8b5009133cb02436e9d196d1107104e8ecda05f03e",
        strings: 990,
        chars: 11_595,
    },
    LpPin {
        id: "lp:gram.ni-kagirazu.not-only",
        sha256: "dd45f6171963ea237b4710490e5d4f25861d37af585b758629a72593780e7c36",
        strings: 944,
        chars: 11_367,
    },
    LpPin {
        id: "lp:lex.hatashite.really",
        sha256: "64cfa1aa2e6c7408820bf45eda109ebf597d11f83325ec1f277b3ee740c16431",
        strings: 992,
        chars: 11_306,
    },
    LpPin {
        id: "lp:lex.hatashite.just-as-expected",
        sha256: "e9d50fb90581d3c1c7a4ad3957f728699f442e0fa996c38f5c53282fd875a714",
        strings: 1_428,
        chars: 16_963,
    },
    LpPin {
        id: "lp:gram.made-da.fall-back-on",
        sha256: "0c5e848e391bd28d12a2230f50607ee6a85e39a309094e62c1c9b12e6e2b07a5",
        strings: 1_125,
        chars: 13_602,
    },
    LpPin {
        id: "lp:gram.zu-ni-wa-sumanai.cannot-get-away-without",
        sha256: "6e69782926582f9fc47b76d93912c24c0a1f9ce091ea87674720801eff14a04e",
        strings: 995,
        chars: 14_423,
    },
    LpPin {
        id: "lp:gram.kiwamarinai.extremely",
        sha256: "276adc225c34fc8fdfd286c9d8c6193948851f16ef9dd8665db7836aaf52f37e",
        strings: 761,
        chars: 9_800,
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
    assert_eq!(manifest.edition, "unratified");
    assert!(!manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b7"]);
    assert_eq!(prov.reviewer_id, "review-b7");
    assert_eq!(prov.review_lease, "lse_122");
    assert_eq!(prov.review_fence, 122);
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
    assert_eq!(promo.staged_target_graph_sha256, B7_GRAPH_SHA256);
    assert_eq!(promo.staged_target_content_sha256, B7_CONTENT_SHA256);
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
    assert_eq!(sum.audited_dispositions, 18);
    assert_eq!(sum.quarantined, 7);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 0);
    assert_eq!(sum.split_sources_total, 2);
    assert_eq!(sum.split_sources_complete, 0);
    assert_eq!(sum.accepted_lp_count, 19);
    assert_eq!(sum.staged_lp_count, 18);
    assert_eq!(sum.review_accepted_lp_count, 20);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 1);
    assert_eq!(sum.held_lp_count, 2);
    assert_eq!(sum.defect_lp_count, 6);
    assert_eq!(sum.accepted_sentence_count, 76);
    assert_eq!(sum.staged_sentence_count, 72);
    assert_eq!(sum.review_accepted_sentence_count, 102);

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
        assert_eq!(entry.author_ids, vec!["curator-b7"]);
        assert_eq!(entry.reviewer_id, "review-b7");
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.review_verdicts_sha256, B6_REVIEW_VERDICTS_SHA256);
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
                if entry.status == "accepted" {
                    assert_eq!(entry.file, "はたして (really; as expected).yaml");
                    assert_eq!(entry.descendant_lp_ids.len(), 2);
                    split_acc += 1;
                } else {
                    assert_eq!(entry.file, B6_QUAR_DEMO_FILE);
                    assert_eq!(entry.descendant_lp_ids.len(), 3);
                    assert_eq!(
                        entry.descendant_lp_verdicts.get("lp:gram.demo.even"),
                        Some(&"accept".to_owned())
                    );
                    assert_eq!(
                        entry
                            .descendant_lp_verdicts
                            .get("lp:gram.demo.or-something"),
                        Some(&"defect".to_owned())
                    );
                    assert_eq!(
                        entry.descendant_lp_verdicts.get("lp:gram.demo.any-at-all"),
                        Some(&"defect".to_owned())
                    );
                    split_quar += 1;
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

    assert_eq!(accepted, 18);
    assert_eq!(quarantined, 7);
    assert_eq!(imported_acc, 17);
    assert_eq!(imported_quar, 6);
    assert_eq!(split_acc, 1);
    assert_eq!(split_quar, 1);
    assert_eq!(seen_lps.len(), 28);
    assert_eq!(
        quarantined_files,
        BTreeSet::from([
            B6_QUAR_ZUTTO_FILE,
            B6_QUAR_DEMO_FILE,
            B6_QUAR_KOMU_INTO_FILE,
            B6_QUAR_KOMU_THOROUGHLY_FILE,
            B6_QUAR_NI_YOTTE_CAUSE_FILE,
            B6_QUAR_YOGI_NAKU_FILE,
            B6_QUAR_SAZO_FILE,
        ])
    );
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
    assert_eq!(r1.numerator, Some(18));
    assert_eq!(r1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(r1.strict_imported, Some(0));
    assert_eq!(r1.quarantined, Some(7));
    assert_eq!(r1.excluded_approved, Some(0));
    // floor(350 * 18 / 1374) = floor(6300 / 1374) = 4 centipoints = 0.04 pts.
    assert!((r1.earned_points - 0.04).abs() < 1e-12);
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

    assert_eq!(combined_audited, 130);
    assert_eq!(combined_quarantined, 20);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 0);
    assert_eq!(combined_splits, 33);
    assert_eq!(combined_splits_complete, 0);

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
    assert_eq!(cr1.numerator, Some(130));
    assert_eq!(cr1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(cr1.strict_imported, Some(0));
    assert_eq!(cr1.quarantined, Some(20));
    assert_eq!(cr1.excluded_approved, Some(1));
    // floor(350 * 130 / 1374) = floor(45500 / 1374) = 33 centipoints = 0.33 pts.
    assert!((cr1.earned_points - 0.33).abs() < 1e-12);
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
    let mut d13_promoted_pending_staging = Vec::new();
    for entry in &manifest.files {
        if entry.status == "accepted" {
            for lid in &entry.descendant_lp_ids {
                if entry.file == B6_PROMOTED_DATTE_FILE {
                    // Promoted under D13 while data/staged/batch6/ remains untouched
                    // pending follow-on mechanical staging of lp:disc.datte.excuse.
                    d13_promoted_pending_staging.push(lid.clone());
                    continue;
                }
                let prev = expected_lp_origin.insert(
                    lid.clone(),
                    (entry.sha256.clone(), entry.disposition.clone()),
                );
                assert!(prev.is_none(), "duplicate descendant LP {lid}");
            }
        }
    }
    assert_eq!(expected_lp_origin.len(), 18);
    assert_eq!(d13_promoted_pending_staging, vec!["lp:disc.datte.excuse"]);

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

    let all_excluded_lps: Vec<&str> = QUARANTINED_FILE_ACCEPTED_LP_IDS
        .iter()
        .chain(EXCLUDED_HELD_LP_IDS.iter())
        .chain(EXCLUDED_DEFECT_LP_IDS.iter())
        .copied()
        .collect();
    assert_eq!(all_excluded_lps.len(), 10);

    let graph_path = root.join("data/staged/batch6/lp-graph.json");
    let raw = fs::read_to_string(&graph_path).expect("read batch6 lp-graph.json");
    for eid in &all_excluded_lps {
        let slug = eid.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !raw.contains(&format!("st:b6.{slug}/")),
            "excluded LP sentence leaked into graph: {eid}"
        );
    }
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "unratified");
    assert!(graph.edition_digest.is_none());
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 18);
    assert_eq!(graph.prompts.len(), 72);

    for eid in &all_excluded_lps {
        assert!(
            !graph.nodes.contains_key(&LpId::from(*eid)),
            "excluded LP present as node: {eid}"
        );
    }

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
        assert_eq!(node.edition.as_str(), "unratified");
        assert_eq!(node.fixture_origin, FixtureOrigin::EditionContent);
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Draft, "{lid}");
        assert!(node.intro_spec.reviewer_id.is_none(), "{lid}");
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
            !node
                .to_contract_ref(graph.fixture_origin, None)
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
        BTreeSet::from(["lp:gram.no-ni.despite", "lp:gram.to.if-always"])
    );
    assert_eq!(symmetric_edges, 2);
    assert_eq!(unidirectional_edges, 73);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Draft, "{pid}");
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
    assert_eq!(graph.external_scaffolds.len(), 343);
    assert!(
        !graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch6 staged 18 LPs carry zero lp:morph.renyou.conjunctive references"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch6");
    assert!(!default_report.rubric_eligible);
    assert!(!default_report.passed);
    assert!(default_report.fires_cap_89());
    assert_eq!(default_report.edition.as_str(), "unratified");
    assert!(default_report.edition_digest.is_none());
    assert_eq!(default_report.report.summary.total_lps, 18);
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
    assert!(!strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert!(strict_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch6-strict");

    // Standalone simulated-approved acyclicity + planted-cycle negative control.
    let sim_b6 = build_sim_approved_prereq_graph(&graph);
    let sim_b6_report = audit_graph(&sim_b6, &strict_cfg);
    assert!(sim_b6_report.passed);
    assert!(!sim_b6_report.rubric_eligible);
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
    let mut merged = LpGraph::new("unratified", FixtureOrigin::EditionContent);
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
        for eid in &all_excluded_lps {
            assert!(
                !prior.nodes.contains_key(&LpId::from(*eid)),
                "b6-excluded/{pack} LP overlap: {eid}"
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
                if pack == canonical {
                    *existing = node.clone();
                }
            } else {
                merged.nodes.insert(lid.clone(), node.clone());
            }
        }
        for (pid, prompt) in &prior.prompts {
            let prev = merged.prompts.insert(pid.clone(), prompt.clone());
            assert!(prev.is_none(), "prompt collision {pid} in {pack}");
        }
    }

    assert_eq!(raw_lp_count, 264);
    assert_eq!(merged.nodes.len(), 260);
    assert_eq!(merged.prompts.len(), 1_056);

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

    for eid in QUARANTINED_FILE_ACCEPTED_LP_IDS
        .iter()
        .chain(EXCLUDED_HELD_LP_IDS.iter())
        .chain(EXCLUDED_DEFECT_LP_IDS.iter())
    {
        let slug = eid.strip_prefix("lp:").expect("lp: prefix");
        assert!(
            !content_raw.contains(&format!("st:b6.{slug}/")),
            "excluded LP sentence leaked into content.json: {eid}"
        );
    }

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch6 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch6-content/v1");
    assert_eq!(doc["batch"], "batch6");
    assert_eq!(doc["edition"], "unratified");
    assert_eq!(doc["rubric_eligible"], false);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_18_of_28"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!(EXCLUDED_HELD_LP_IDS));
    assert_eq!(doc["excluded_defect_lp_ids"], json!(EXCLUDED_DEFECT_LP_IDS));
    assert_eq!(
        doc["excluded_quarantined_file_lp_ids"],
        json!(QUARANTINED_FILE_ACCEPTED_LP_IDS)
    );

    let quar_meta = doc["quarantined_file_lps"]
        .as_array()
        .expect("quarantined_file_lps array");
    assert_eq!(quar_meta.len(), 2);
    assert_eq!(quar_meta[0]["id"], "lp:disc.datte.excuse");
    assert_eq!(quar_meta[0]["review_verdict"], "accept");
    assert_eq!(quar_meta[0]["source_file"], B6_PROMOTED_DATTE_FILE);
    assert_eq!(
        quar_meta[0]["owed_descendant_lp_ids"],
        json!(["lp:gram.datte.even"])
    );
    assert_eq!(quar_meta[1]["id"], "lp:gram.demo.even");
    assert_eq!(quar_meta[1]["review_verdict"], "accept");
    assert_eq!(quar_meta[1]["source_file"], B6_QUAR_DEMO_FILE);
    assert_eq!(quar_meta[1]["owed_descendant_lp_ids"], json!([]));

    let crosswalk = doc["id_crosswalk"].as_array().expect("id_crosswalk array");
    assert_eq!(crosswalk.len(), 105);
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
    assert_eq!(prov["author_ids"], json!(["curator-b7"]));
    assert_eq!(prov["reviewer_id"], "review-b7");
    assert_eq!(prov["review_lease"], "lse_122");
    assert_eq!(prov["review_fence"], 122);
    assert_eq!(prov["source_content_sha256"], B6_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B6_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B6_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B6_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(
        prov["hygiene_sweep_b0_b9"]["mechanical_non_prose_only"],
        true
    );
    assert_eq!(prov["hygiene_sweep_b0_b9"]["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 18);
    assert_eq!(prov["sentences_count"], 72);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        EXPECTED_B6_LEARNING_POINTS_SHA256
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
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["learning_points"]).expect("serialize lps")),
        EXPECTED_B6_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&doc["learning_points"]);
    assert_eq!(str_count, 16_889);
    assert_eq!(char_count, 205_594);

    let lps = doc["learning_points"]
        .as_array()
        .expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B6_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch6/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut conjunctive_slots = 0_usize;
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
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], pin.sha256,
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
                assert_ne!(
                    slp, OLD_RENYOU,
                    "{sid}: canonical support_lps still references {OLD_RENYOU}"
                );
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
                            "lp:morph.renyou.stem.godan" => godan_slots += 1,
                            "lp:morph.renyou.stem.ichidan" => ichidan_slots += 1,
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
    assert_eq!(content_sent_ids.len(), 72);
    assert!(honorific_counts.is_empty(), "{honorific_counts:?}");
    assert_eq!(godan_slots, 31);
    assert_eq!(ichidan_slots, 28);
    assert_eq!(godan_slots + ichidan_slots, 59);
    assert_eq!(gozaru_slots, 0);
    assert_eq!(conjunctive_slots, 0);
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
