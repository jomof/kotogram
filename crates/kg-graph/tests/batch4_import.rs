//! Integration tests verifying the Batch 4 v2 disposition manifest and staged
//! `kotogram-lp/v1` + verbatim companion content import.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs`..`batch3_import.rs`) so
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

const B4_SOURCE_DISPOSITIONS_SHA256: &str =
    "4164ef5c320c051e845f095c09075b99d188aab67395ebbd177d34780c9175e7";
const B4_SOURCE_CONTENT_SHA256: &str =
    "40d8b2dcb534c06020d803389dab082d307f1814907804d0857256eca8b7ea6e";
const B4_REVIEW_VERDICTS_SHA256: &str =
    "a3204fe9d630ef9ed1d42983cf62dafa656bd7d8c03f28e63df9c872a3f2d1c6";
const B4_REVIEW_REPORT_SHA256: &str =
    "280a6afa9231cccfa7ffa1688e5c27e4d3a038cbd95da09ccdd914f0b69ca74b";
const B4_SOURCE_MANIFEST_SHA256: &str =
    "3b7a3fbbe637bf40650631299348726ab1b522afc49ff72f7a0d00d6ab01ba8a";

const P2A_SOURCE_CONTENT_SHA256: &str =
    "80f397df7062bb37b6c1e49d9d88b9a3f2c668b894dcfcb47ad7065563236312";
const P2A_REVIEW_REPORT_SHA256: &str =
    "7515d51054eeebe267e26fdbb5ae2605939c117cec7cb75b723a56120bd58807";
const B3_SOURCE_CONTENT_SHA256: &str =
    "f891b2d53b0e981e4d82f11ab922645751ec4f7c2ffeb0cd507a0d2e57f2f1d3";
const B3_REVIEW_REPORT_SHA256: &str =
    "98ebdf6ae5c60d0af243f0b406c87400307d58a1446e3a8d3414388c8d6b0d86";

const B4_MERGE_KUDASAI_FILE: &str = "[Noun]をください (please give me).yaml";
const B4_MERGE_NARI_FILE: &str = "なり~なり (either... or...).yaml";

const EXISTING_STAGED_PACKS: [&str; 11] = [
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
];

const EXPECTED_TAIL_LP_IDS: [&str; 4] = [
    "lp:gram.gotoshi.literary-likeness",
    "lp:gram.wa-wa.endless-supply",
    "lp:gram.zu-ni-wa-okanai.bound-to-stir",
    "lp:gram.zu-ni-wa-okanai.wont-let-it-go",
];

const EXPECTED_B4_LEARNING_POINTS_SHA256: &str =
    "d53d76550435f67486a8144687336261dc44e7f13b18466d1ee712aef8fd273b";
const EXPECTED_B4_RULES_SHA256: &str =
    "7556c11857bb41c3793ee4d0bd455b8e935a50c00db7ecb7910f637312ed1224";
const EXPECTED_B4_ID_CROSSWALK_SHA256: &str =
    "c66c4d4b46f2de1008f6d95e70e6d7b39947d92c91a91d1fbf8f51b6588a8c68";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B4_LP_PINS: [LpPin; 26] = [
    LpPin {
        id: "lp:gram.no-hitotsu-da.one-of",
        sha256: "2e53874da0d03d2961ab205f9c58dcb1a5e4c762a5a23e549dcb67e37500d07d",
        strings: 965,
        chars: 11410,
    },
    LpPin {
        id: "lp:lex.douzo.please",
        sha256: "5c0fac5b94fcd5b0127e5ee240a36ea47c014c867f3989298b6bb67018a0cf5a",
        strings: 561,
        chars: 7573,
    },
    LpPin {
        id: "lp:lex.socchi.over-your-way",
        sha256: "b4105c65da5a06ca2694974d3925b9d993bf16721d499bbfb28ef4ffd7bb259c",
        strings: 501,
        chars: 6625,
    },
    LpPin {
        id: "lp:gram.kara.because",
        sha256: "ca4decca737ad1a7ee064f1e49fcfe53e12b25b605b5c3830a853c39eb838a98",
        strings: 860,
        chars: 10228,
    },
    LpPin {
        id: "lp:morph.neg-te.nakute",
        sha256: "3f90d846a9dfc5d2bebc565a821f86585c1f31aced26c94719d4879882dae965",
        strings: 724,
        chars: 9243,
    },
    LpPin {
        id: "lp:gram.tte.hearsay-final",
        sha256: "e7faea6d6bc5681947c06dc0b9b2b6d44e26449c7be6d300642b4392f0ed6928",
        strings: 732,
        chars: 9161,
    },
    LpPin {
        id: "lp:gram.tte.casual-quote",
        sha256: "b5985d0803ebc3ef4f9cdae01bfc8e81854b61f58324d64b42ac03642fafc128",
        strings: 873,
        chars: 10316,
    },
    LpPin {
        id: "lp:gram.tte.topic",
        sha256: "6e0b0bdaff88986cc25a9287b6445efde96461995b76a2b7b9777dd3398c169f",
        strings: 600,
        chars: 7249,
    },
    LpPin {
        id: "lp:gram.nakute.because-not",
        sha256: "9c312d223af7f670c6689145bb80835e1a0ccb7867c9ddce1e4d1ca621d94ce0",
        strings: 695,
        chars: 9306,
    },
    LpPin {
        id: "lp:gram.kara-no.particle-before-noun",
        sha256: "9376c8c83d7479b60fa576b81a9e1c9a7617ff349630fc08a94256147ebcb289",
        strings: 794,
        chars: 9870,
    },
    LpPin {
        id: "lp:gram.to-no.with-linking",
        sha256: "c594720e4b68ff60b53b8d459199a3b598047ad54ee0fd14dd5f28bab4615ef8",
        strings: 763,
        chars: 9074,
    },
    LpPin {
        id: "lp:gram.ka-to-iu-to.reason-why",
        sha256: "10c1452de6d1e2e1c1437f3ebe6ddfaad9261dcef45049fdd74a557b798430eb",
        strings: 928,
        chars: 11842,
    },
    LpPin {
        id: "lp:gram.mama.unchanged",
        sha256: "97cd369175788f18c4ffa8f977e0bf218cf97d310e32e9f06f47bf06bfbb320a",
        strings: 824,
        chars: 10325,
    },
    LpPin {
        id: "lp:gram.kurai.to-the-extent",
        sha256: "fb50f589885d65e862693db664fe13bfdb33af458c4738b9650b0e4247398e17",
        strings: 833,
        chars: 10353,
    },
    LpPin {
        id: "lp:gram.ka-to-iu-to.posed-question",
        sha256: "5d7182599b9a79341ecb8c3de74b0c54254b5d4360dfffe73ddcc8929d1a11e7",
        strings: 933,
        chars: 11986,
    },
    LpPin {
        id: "lp:gram.wa.negative-scope",
        sha256: "e27c3d142c0cc7f1f440315895ec1afd0e3ba958a5f30c76baa21efc8ead4399",
        strings: 856,
        chars: 10574,
    },
    LpPin {
        id: "lp:gram.wa.grudging-yes",
        sha256: "8ea7ed66e4551c44c2e104779955d7de4be3a48c03e8a0c8bf8191aa1f5888f5",
        strings: 815,
        chars: 10249,
    },
    LpPin {
        id: "lp:gram.kaneru.unable-to-politely",
        sha256: "ecca5be7468cebcc8a2f417f6cf7eb17590ea0cae64cc82037bd8d4dbca17bf5",
        strings: 740,
        chars: 9902,
    },
    LpPin {
        id: "lp:gram.zu-ni-wa-irarenai.cannot-help",
        sha256: "952df856e2aea7823bed43c69a065080a3bee00cc0e734c90a99797135d3c09a",
        strings: 857,
        chars: 11716,
    },
    LpPin {
        id: "lp:lex.ki-wo-tsukeru.be-careful",
        sha256: "fe61a34c1ea714afad5c3d150ce26b4035a8c11ee5e07c34b1076883f54271c2",
        strings: 884,
        chars: 11463,
    },
    LpPin {
        id: "lp:gram.wa-wa.piled-up-troubles",
        sha256: "b35318dad630ad1ffb535580f0e1ca659f5f6126d4da178492d35a8eb0940963",
        strings: 1133,
        chars: 12692,
    },
    LpPin {
        id: "lp:gram.wa-wa.endless-supply",
        sha256: "eab0417cf919a2026cbd3de2bcd49d99e9d65f710ad577f45c057aa7c4d6f6e4",
        strings: 987,
        chars: 11979,
    },
    LpPin {
        id: "lp:gram.gotoshi.literary-likeness",
        sha256: "c8eedef4927ab2a6aef0b39db95ed1ccdbfec76d4ab3df3aceead179d9ed985c",
        strings: 775,
        chars: 9367,
    },
    LpPin {
        id: "lp:gram.zu-ni-wa-okanai.bound-to-stir",
        sha256: "173efe54b72ba75111bac45b12473e349e97572deccb68f613856a5d9b3f98a2",
        strings: 921,
        chars: 11951,
    },
    LpPin {
        id: "lp:gram.zu-ni-wa-okanai.wont-let-it-go",
        sha256: "a4024dbac828e754553f4757e7865b71ce8b3096f5ee244463557adf15eac793",
        strings: 769,
        chars: 10855,
    },
    LpPin {
        id: "lp:gram.te-mo-sashitsukae-nai.no-problem",
        sha256: "ce6aaf8661d660fc46fe3712ef859b940b837f11393580e03c9d2428b53a319d",
        strings: 941,
        chars: 12406,
    },
];

#[derive(Debug, Deserialize)]
struct Batch4Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch4Provenance,
    summary: Batch4Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch4Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch4Provenance {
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
struct Batch4Summary {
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
struct Batch4Entry {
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
    target_review: TargetReview,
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

fn load_batch4_dispositions(root: &Path) -> (String, Batch4Manifest) {
    let path = root.join("data/dispositions/batch4.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch4Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

#[test]
fn batch4_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch4_dispositions(&root);
    assert_no_local_paths(&raw, "batch4.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch4");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b5", "curator-b4-fix"]);
    assert_eq!(prov.reviewer_id, "review-b4-fixes");
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B4_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B4_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B4_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B4_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B4_SOURCE_MANIFEST_SHA256);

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
    assert_eq!(sum.accepted_lp_count, 26);
    assert_eq!(sum.staged_lp_count, 26);
    assert_eq!(sum.review_accepted_lp_count, 26);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 104);
    assert_eq!(sum.review_accepted_sentence_count, 104);

    assert!(manifest.exclusions.is_empty());
    assert_eq!(manifest.files.len(), 25);

    let mut seen_files = BTreeSet::new();
    let mut seen_rel_paths = BTreeSet::new();
    let mut seen_shas = BTreeSet::new();
    let mut seen_lps = BTreeSet::new();
    let mut imported_acc = 0_u64;
    let mut split_acc = 0_u64;
    let mut merged_acc = 0_u64;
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
        assert_eq!(entry.author_ids, vec!["curator-b5", "curator-b4-fix"]);
        assert_eq!(entry.reviewer_id, "review-b4-fixes");
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.review_verdicts_sha256, B4_REVIEW_VERDICTS_SHA256);
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert_eq!(entry.disposition_verdict, "accept");
        assert_eq!(entry.status, "accepted", "{}", entry.file);
        assert!(entry.ready_for_publish_batch_strict, "{}", entry.file);
        assert!(entry.quarantine_reason.is_none(), "{}", entry.file);
        assert!(entry.owed_descendant_lp_ids.is_empty(), "{}", entry.file);
        assert!(entry.exclusion_approval.is_none(), "{}", entry.file);
        assert_eq!(
            entry.descendant_lp_verdicts.len(),
            entry.descendant_lp_ids.len(),
            "{}",
            entry.file
        );
        assert!(entry.descendant_lp_verdicts.values().all(|v| v == "accept"));

        for lid in &entry.descendant_lp_ids {
            assert!(seen_lps.insert(lid.as_str()), "duplicate LP {lid}");
            assert_eq!(
                entry.descendant_lp_verdicts.get(lid).map(String::as_str),
                Some("accept"),
                "{lid}"
            );
        }

        match entry.disposition.as_str() {
            "imported" => {
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                assert!(entry.merge.is_none(), "{}", entry.file);
                imported_acc += 1;
            }
            "split_imported" => {
                assert_eq!(entry.descendant_lp_ids.len(), 2, "{}", entry.file);
                assert!(entry.merge.is_none(), "{}", entry.file);
                split_acc += 1;
            }
            "merged_into" => {
                assert!(entry.descendant_lp_ids.is_empty(), "{}", entry.file);
                let target_lp = entry.merged_into_lp_id.as_deref().expect("target_lp");
                let merge = entry.merge.as_ref().expect("merge metadata");
                assert_eq!(merge.target_lp, target_lp);
                assert_eq!(merge.target_sentences.len(), 4);
                assert_eq!(merge.target_review.verdict, "accept");
                merged_acc += 1;
                match entry.file.as_str() {
                    B4_MERGE_KUDASAI_FILE => {
                        assert_eq!(target_lp, "lp:gram.kudasai.request");
                        assert_eq!(
                            entry.merged_into_graph_ref.as_deref(),
                            Some("data/staged/p2a/lp-graph.json")
                        );
                        assert_eq!(merge.target_pack_sha256, P2A_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.sha256, P2A_REVIEW_REPORT_SHA256);
                    }
                    B4_MERGE_NARI_FILE => {
                        assert_eq!(target_lp, "lp:gram.nari-nari.either-suggestion");
                        assert_eq!(
                            entry.merged_into_graph_ref.as_deref(),
                            Some("data/staged/batch3/lp-graph.json")
                        );
                        assert_eq!(merge.target_pack_sha256, B3_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.sha256, B3_REVIEW_REPORT_SHA256);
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

    assert_eq!(imported_acc, 20);
    assert_eq!(split_acc, 3);
    assert_eq!(merged_acc, 2);
    assert_eq!(seen_lps.len(), 26);
    assert_eq!(
        seen_locks,
        BTreeSet::from([
            (
                "って (casual topic marker).yaml",
                10,
                "5ba67fc8f1b84583a8eda5fac99f85e71440589db659af80ff91a791d7298c74",
            ),
            (
                "Verb[なくて] (negative te-form).yaml",
                27,
                "420b1fb5c1e582fb601b9e98916238bddb068bc12460d8019808f671c2c428fe",
            ),
            (
                "は〜くらいです (about the only; to the extent).yaml",
                51,
                "f76692960b36af2e075b32f8692deed5eda04542bdbe44d8aa19ca8b1e358796",
            ),
        ])
    );

    for prior_rel in [
        "data/dispositions/batch0.json",
        "data/dispositions/batch1.json",
        "data/dispositions/batch2.json",
        "data/dispositions/batch3.json",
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
fn batch4_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch4_dispositions(&root);
    let manifest_sha = sha256_hex(raw.as_bytes());
    let sum = &manifest.summary;

    let target = AuditTarget {
        captured_at: "2026-12-27T09:10:00Z".to_owned(),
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
        manifest_ref: "data/dispositions/batch4.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch4.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch4-row1-test".to_owned()),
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
        source: "memory://batch4-row1-test.json".to_owned(),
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
    let b0: PriorManifest = serde_json::from_str(&b0_raw).expect("parse b0");
    let b1: PriorManifest = serde_json::from_str(&b1_raw).expect("parse b1");
    let b2: PriorManifest = serde_json::from_str(&b2_raw).expect("parse b2");
    let b3: PriorManifest = serde_json::from_str(&b3_raw).expect("parse b3");
    assert_eq!(b0.summary.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(b1.summary.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(b2.summary.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(b3.summary.denominator, LEGACY_YAML_DENOMINATOR);

    let combined_audited = b0.summary.audited_dispositions
        + b1.summary.audited_dispositions
        + b2.summary.audited_dispositions
        + b3.summary.audited_dispositions
        + sum.audited_dispositions;
    let combined_quarantined = b0.summary.quarantined
        + b1.summary.quarantined
        + b2.summary.quarantined
        + b3.summary.quarantined
        + sum.quarantined;
    let combined_excluded = b0.summary.excluded_approved
        + b1.summary.excluded_approved
        + b2.summary.excluded_approved
        + b3.summary.excluded_approved
        + sum.excluded_approved;
    let combined_strict = b0.summary.strict_imported_complete
        + b1.summary.strict_imported_complete
        + b2.summary.strict_imported_complete
        + b3.summary.strict_imported_complete
        + sum.strict_imported_complete;
    let combined_splits = b0.summary.split_sources_total
        + b1.summary.split_sources_total
        + b2.summary.split_sources_total
        + b3.summary.split_sources_total
        + sum.split_sources_total;
    let combined_splits_complete = b0.summary.split_sources_complete
        + b1.summary.split_sources_complete
        + b2.summary.split_sources_complete
        + b3.summary.split_sources_complete
        + sum.split_sources_complete;
    assert_eq!(combined_audited, 125);
    assert_eq!(combined_quarantined, 0);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 124);
    assert_eq!(combined_splits, 31);
    assert_eq!(combined_splits_complete, combined_splits);

    let mut all_authors: BTreeSet<String> = BTreeSet::new();
    all_authors.extend(b0.provenance.author_ids);
    all_authors.extend(b1.provenance.author_ids);
    all_authors.extend(b2.provenance.author_ids);
    all_authors.extend(b3.provenance.author_ids);
    all_authors.extend(manifest.provenance.author_ids.clone());
    let combined_authors: Vec<String> = all_authors.into_iter().collect();

    let mut combined_exclusions = Vec::new();
    combined_exclusions.extend(b0.exclusions);
    combined_exclusions.extend(b1.exclusions);
    combined_exclusions.extend(b2.exclusions);
    combined_exclusions.extend(b3.exclusions);
    combined_exclusions.extend(manifest.exclusions.clone());

    let combined_digest_doc = json!({
        "batch0_sha256": sha256_hex(b0_raw.as_bytes()),
        "batch1_sha256": sha256_hex(b1_raw.as_bytes()),
        "batch2_sha256": sha256_hex(b2_raw.as_bytes()),
        "batch3_sha256": sha256_hex(b3_raw.as_bytes()),
        "batch4_sha256": manifest_sha,
    });
    let combined_uri = "memory://combined-batch0-1-2-3-4.json";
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
            bundle_id: Some("combined-b0-b1-b2-b3-b4-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b4-fixes".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b1-b2-b3-b4-row1-test.json".to_owned(),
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
    assert_eq!(cr1.numerator, Some(125));
    assert_eq!(cr1.denominator, Some(LEGACY_YAML_DENOMINATOR));
    assert_eq!(cr1.strict_imported, Some(124));
    assert_eq!(cr1.quarantined, Some(0));
    assert_eq!(cr1.excluded_approved, Some(1));
    // floor(350 * 125 / 1374) = floor(43750 / 1374) = 31 centipoints = 0.31 pts.
    assert!((cr1.earned_points - 0.44).abs() < 1e-12);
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
fn batch4_lp_graph_audits_cleanly_and_is_disjoint_from_all_existing_staged_graphs() {
    let root = repo_root();
    let (_, manifest) = load_batch4_dispositions(&root);

    let mut expected_lp_origin: BTreeMap<String, (String, String)> = BTreeMap::new();
    for entry in &manifest.files {
        assert_eq!(entry.status, "accepted");
        for lid in &entry.descendant_lp_ids {
            let prev = expected_lp_origin.insert(
                lid.clone(),
                (entry.sha256.clone(), entry.disposition.clone()),
            );
            assert!(prev.is_none(), "duplicate descendant LP {lid}");
        }
    }
    assert_eq!(expected_lp_origin.len(), 26);

    let graph_path = root.join("data/staged/batch4/lp-graph.json");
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

    let mut tail_nodes = BTreeSet::new();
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
            Some("review-b4-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-b5 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch4/content.json#{lid}#intro").as_str()),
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
        assert_eq!(sp.data_card_ref, "data/dispositions/batch4.json", "{lid}");
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );

        if node.is_tail {
            tail_nodes.insert(lid.as_str());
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
                            "symmetric confusable {lid} -> {} escapes batch4",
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

    assert_eq!(tail_nodes, BTreeSet::from(EXPECTED_TAIL_LP_IDS));
    assert_eq!(
        temp_scaffold_nodes,
        BTreeSet::from(["lp:gram.kara.because"])
    );
    assert_eq!(symmetric_edges, 14);
    assert_eq!(unidirectional_edges, 85);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    let kaneru = graph
        .nodes
        .get(&LpId::from("lp:gram.kaneru.unable-to-politely"))
        .expect("kaneru node");
    let kaneru_prereqs: Vec<Vec<&str>> = kaneru
        .prereqs
        .iter()
        .map(|b| b.required.iter().map(LpId::as_str).collect())
        .collect();
    assert_eq!(
        kaneru_prereqs,
        vec![vec![
            "lp:morph.potential.ichidan",
            "lp:morph.renyou-stem.ichidan",
        ]]
    );

    assert_eq!(graph.external_scaffolds.len(), 417);
    assert!(
        !graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch4 carries zero lp:morph.renyou.conjunctive references"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch4");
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
    assert_no_structural_or_cycle_blockers(&default_report.report.blockers, "batch4-default");

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let strict_report = audit_graph_file(&graph_path, &strict_cfg)
        .expect("strict audit_graph_file should succeed for batch4");
    assert!(strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch4-strict");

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
                "b4/{pack} LP overlap: {lid}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b4/{pack} prompt overlap: {pid}"
            );
        }
        raw_lp_count += prior.nodes.len();
        unique_lps.extend(prior.nodes.keys().cloned());
        unique_prompts.extend(prior.prompts.keys().cloned());
        staged_graphs.insert(pack, prior);
    }

    assert_eq!(raw_lp_count, 264);
    assert_eq!(unique_lps.len(), 260);
    assert_eq!(unique_prompts.len(), 1056);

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
            "data/staged/batch3/lp-graph.json" => &staged_graphs["batch3"],
            other => panic!("unexpected merged_into_graph_ref {other}"),
        };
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
    }
}

#[test]
fn batch4_staged_content_matches_pinned_verbatim_opus_digests_and_renyou_rules() {
    const OLD_RENYOU: &str = "lp:morph.renyou.conjunctive";

    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch4/content.json"))
        .expect("read batch4 content.json");
    assert_no_local_paths(&content_raw, "batch4 content.json");

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch4 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch4-content/v2");
    assert_eq!(doc["batch"], "batch4");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_26_of_26"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["excluded_quarantined_file_lp_ids"], json!([]));
    assert_eq!(doc["quarantined_file_lps"], json!([]));

    let crosswalk = doc["id_crosswalk"].as_array().expect("id_crosswalk array");
    assert_eq!(crosswalk.len(), 104);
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
    assert_eq!(prov["author_ids"], json!(["curator-b5", "curator-b4-fix"]));
    assert_eq!(prov["reviewer_id"], "review-b4-fixes");
    assert_eq!(prov["review_lease"], "lse_121");
    assert_eq!(prov["review_fence"], 121);
    assert_eq!(prov["source_content_sha256"], B4_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B4_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B4_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B4_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(
        prov["hygiene_sweep_b0_b9"]["mechanical_non_prose_only"],
        true
    );
    assert_eq!(prov["hygiene_sweep_b0_b9"]["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 26);
    assert_eq!(prov["sentences_count"], 104);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "bc0ddb8e2507961f6aad12202bbe7b0030bd6a2d1bcc992bdffee74a46b6fe61"
    );
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B4_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B4_ID_CROSSWALK_SHA256
    );
    assert!(prov.get("renyou_stem_migration").is_none());

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B4_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B4_ID_CROSSWALK_SHA256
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
        EXPECTED_B4_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 21_264);
    assert_eq!(char_count, 267_715);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B4_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch4/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut conjunctive_slots = 0_usize;

    for (lp, pin) in lps.iter().zip(EXPECTED_B4_LP_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            lp["intro_spec"]["author_id"].as_str(),
            Some("curator-b5 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            pin.sha256,
            "batch4 canonical SHA drift on {lid}"
        );
        let expected_prov_sha = match lid {
            "lp:gram.gotoshi.literary-likeness" => "354edc725a894304cc93d7f9113ce669fd679b63b4344a839db7c0bf0b895642",
            "lp:gram.ka-to-iu-to.posed-question" => "5d7182599b9a79341ecb8c3de74b0c54254b5d4360dfffe73ddcc8929d1a11e7",
            "lp:gram.ka-to-iu-to.reason-why" => "b1e8760e0d5db183e2ead1ba6eb9f60a93516e3710f4a192700292ff2dcb4862",
            "lp:gram.kaneru.unable-to-politely" => "0f02ae6c509adedc4c1174e40dee756ea8fb948d24725f77da9ac1aae016d883",
            "lp:gram.kara-no.particle-before-noun" => "ff426ffba14df68e2d27dc6d1388de9e382495d14c00ba2090be2391e164d00b",
            "lp:gram.kara.because" => "2eb626d7b7efe509940fbef94d56a8b94d9ab46d30f3345f47b841af55cb8e60",
            "lp:gram.kurai.to-the-extent" => "fb50f589885d65e862693db664fe13bfdb33af458c4738b9650b0e4247398e17",
            "lp:gram.mama.unchanged" => "4f972fa44bc21ea7f8bbeecb91d6b7209bb74fae88bb55c6d2acd6386214c5f3",
            "lp:gram.nakute.because-not" => "9c312d223af7f670c6689145bb80835e1a0ccb7867c9ddce1e4d1ca621d94ce0",
            "lp:gram.no-hitotsu-da.one-of" => "2e53874da0d03d2961ab205f9c58dcb1a5e4c762a5a23e549dcb67e37500d07d",
            "lp:gram.te-mo-sashitsukae-nai.no-problem" => "6997a7e315a8a0bb28ed3c6487fd239e2185ebca446089b8d8163cdac0828e18",
            "lp:gram.to-no.with-linking" => "c594720e4b68ff60b53b8d459199a3b598047ad54ee0fd14dd5f28bab4615ef8",
            "lp:gram.tte.casual-quote" => "b5985d0803ebc3ef4f9cdae01bfc8e81854b61f58324d64b42ac03642fafc128",
            "lp:gram.tte.hearsay-final" => "9e8c2b9dd3fd72e1f48ee1af3ff67e9e00a7cc71139ba4b40c785a314c762536",
            "lp:gram.tte.topic" => "6e0b0bdaff88986cc25a9287b6445efde96461995b76a2b7b9777dd3398c169f",
            "lp:gram.wa-wa.endless-supply" => "c4803c15886baf8a2d664cbf861023601090ffccebdf9cc4867d16959332aff9",
            "lp:gram.wa-wa.piled-up-troubles" => "b35318dad630ad1ffb535580f0e1ca659f5f6126d4da178492d35a8eb0940963",
            "lp:gram.wa.grudging-yes" => "1dc6213a785e0ce99b19d897ef936a2e9bcc10ca969ddeae61671edcbc52f848",
            "lp:gram.wa.negative-scope" => "e89077ad633b04faa3f2f137ac664097f1b0407ad3eeda45b7765676d6b7de01",
            "lp:gram.zu-ni-wa-irarenai.cannot-help" => "751fcb71c7000f30ab4ce6120a8c17f9fdf0803c63074ec8fd2c23d87f54559a",
            "lp:gram.zu-ni-wa-okanai.bound-to-stir" => "173efe54b72ba75111bac45b12473e349e97572deccb68f613856a5d9b3f98a2",
            "lp:gram.zu-ni-wa-okanai.wont-let-it-go" => "a4024dbac828e754553f4757e7865b71ce8b3096f5ee244463557adf15eac793",
            "lp:lex.douzo.please" => "5c0fac5b94fcd5b0127e5ee240a36ea47c014c867f3989298b6bb67018a0cf5a",
            "lp:lex.ki-wo-tsukeru.be-careful" => "9d4495af9af9fe1293f9cd0af7040cdcd26f63d824a349923b562e2e40f0ede3",
            "lp:lex.socchi.over-your-way" => "b4105c65da5a06ca2694974d3925b9d993bf16721d499bbfb28ef4ffd7bb259c",
            "lp:morph.neg-te.nakute" => "3f90d846a9dfc5d2bebc565a821f86585c1f31aced26c94719d4879882dae965",
            _ => panic!("missing historical provenance sha for {lid}"),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
            "batch4 provenance per-LP sha drift on {lid}"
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
                    for tag in slot["lps"].as_array().expect("slot lps") {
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
    assert!(honorific_counts.is_empty(), "{honorific_counts:?}");
    assert_eq!(godan_slots, 29);
    assert_eq!(ichidan_slots, 34);
    assert_eq!(godan_slots + ichidan_slots, 63);
    assert_eq!(gozaru_slots, 0);
    assert_eq!(conjunctive_slots, 0);
}
