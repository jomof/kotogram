//! Integration tests verifying the Batch 5 v2 disposition manifest and staged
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
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, ConfusableDirection, CycleKind,
    FixtureOrigin, GraduationMode, IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId,
    PromptId, ReferentHonorification, RootKind, SCHEMA_VERSION, SolveConfig, audit_graph,
    audit_graph_file, detect_draft_cycles,
};
use serde::Deserialize;
use serde_json::{Value, json};

const B5_SOURCE_DISPOSITIONS_SHA256: &str =
    "d95d3052571fa51ba1b6074653a9c9fed67872722905adf4beefea7fbb6b74cb";
const B5_SOURCE_CONTENT_SHA256: &str =
    "08ab87233fb9bcfc78451a8410eb0feef3d423768bbe21dbee1ef5b7e5f202ab";
const B5_REVIEW_VERDICTS_SHA256: &str =
    "c2dcdac890c0a08acca02df6a84a788746f3b5fcd1053bad91def7f501929f3c";
const B5_REVIEW_REPORT_SHA256: &str =
    "c7da9577b6d99340f4bd84656cd017ba997df53c30e2d3a5d0fb2f11ca7156e4";
const B5_SOURCE_MANIFEST_SHA256: &str =
    "15b0283afb28bf86ea7bc1631858710af4c22e59b3b2cd3cf78697a18ccde771";

const B2_SOURCE_CONTENT_SHA256: &str =
    "b5ed82416753fe6130d8251d9f8e918315cd97042a21e1e967c64b50f9bd674d";
const B2_REVIEW_REPORT_SHA256: &str =
    "b03fe859e7406b566d7f056013a46c79e6335f0f7e5ed1218dc311a6d2d0f220";
const B3_SOURCE_CONTENT_SHA256: &str =
    "f891b2d53b0e981e4d82f11ab922645751ec4f7c2ffeb0cd507a0d2e57f2f1d3";
const B3_REVIEW_REPORT_SHA256: &str =
    "98ebdf6ae5c60d0af243f0b406c87400307d58a1446e3a8d3414388c8d6b0d86";

const B5_MERGE_KAMAWANAI_FILE: &str = "てもかまわない (no objection).yaml";
const B5_MERGE_NA_ADJ_NI_FILE: &str = "[な-Adjective]に (adverbial form).yaml";
const B5_SA_CASUAL_EMPHASIS_FILE: &str = "さ (casual emphasis).yaml";
const B5_SA_CASUAL_ASSERTION_FILE: &str = "さ (casual assertion).yaml";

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

const EXPECTED_TAIL_LP_IDS: [&str; 6] = [
    "lp:gram.biru.having-the-air-of",
    "lp:gram.makuru.nonstop",
    "lp:gram.ni-taenai.painful-to-witness",
    "lp:gram.ni-taeru.good-enough-to",
    "lp:gram.ni-tarinai.not-worth",
    "lp:gram.wo-fumaete.taking-account",
];

const EXPECTED_B5_LEARNING_POINTS_SHA256: &str =
    "3afb1d0c87fe655461f067faec0fede371598d24d41b29a3a5dc9614897ff8d6";
const EXPECTED_B5_RULES_SHA256: &str =
    "52bd7effbcf1b8380ce7ff8f1ce018c0a6bd71c190ca35a7142b100f70fdc2a9";
const EXPECTED_B5_ID_CROSSWALK_SHA256: &str =
    "c66c4d4b46f2de1008f6d95e70e6d7b39947d92c91a91d1fbf8f51b6588a8c68";

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_B5_LP_PINS: [LpPin; 30] = [
    LpPin {
        id: "lp:morph.i-adj.past",
        sha256: "1ceaae828272179fa0d3a2d7ffe76d62ab3864f1463705bf281d439d8eda759b",
        strings: 686,
        chars: 8373,
    },
    LpPin {
        id: "lp:lex.chotto.a-bit",
        sha256: "58a39cb5b5320a48c43bb5a1438a365dc6988e63792e3e76a7fce174ccf21ed2",
        strings: 692,
        chars: 8375,
    },
    LpPin {
        id: "lp:disc.chotto.soft-refusal",
        sha256: "acc267a128b0ca29bfabec4d51204f8b78203f7ca04540f54326d0ca49815af8",
        strings: 749,
        chars: 9291,
    },
    LpPin {
        id: "lp:lex.totemo.very",
        sha256: "936c183a15da7854a8dc0e20c853eb79d45a291bdf58cced275f46b9f40aff33",
        strings: 793,
        chars: 9099,
    },
    LpPin {
        id: "lp:lex.motto.more",
        sha256: "b576b1e225bafe1dc6ca3f3e3612a45d02d8bc7ac24e323c0280a6a8c2dd3d13",
        strings: 746,
        chars: 8672,
    },
    LpPin {
        id: "lp:gram.de.scope-limit",
        sha256: "654f909472b3fc20d2bdd0855583f60c27bce8c5796cedf72f6f9f93da21a0ad",
        strings: 758,
        chars: 9065,
    },
    LpPin {
        id: "lp:gram.de.cut-off",
        sha256: "55fbf0168103ea0356018778b55d324c6188c39d3affcaa68f2f0b7d114c8794",
        strings: 885,
        chars: 10660,
    },
    LpPin {
        id: "lp:gram.de.total",
        sha256: "c6226677b0b744a44e43fd112a4a993c3ac879e66118d1ddd69d7b0ba651d0e2",
        strings: 645,
        chars: 7879,
    },
    LpPin {
        id: "lp:lex.daitai.roughly",
        sha256: "8dba76ef2f89ca72c575c6b114c86e1c997e6e12dfc314bf8131ba71d2e1d7a2",
        strings: 777,
        chars: 9387,
    },
    LpPin {
        id: "lp:disc.daitai.exasperated-root",
        sha256: "a58ebd5756c41ce119c8cc0f69213efb01b44d2e37e738eb2f7b9b4f67e51851",
        strings: 876,
        chars: 11374,
    },
    LpPin {
        id: "lp:morph.i-adj.nominal-sa-mi",
        sha256: "91e715a7853f0e357915e2104fbc39d8e9fa9a1379765ee460fd5d0dc63eabe2",
        strings: 751,
        chars: 9042,
    },
    LpPin {
        id: "lp:morph.na-adj-sa.degree",
        sha256: "f9e2d5cc6a386c33ff309ab9cfc163d7395631d62dd971480c54013f03234df2",
        strings: 853,
        chars: 10236,
    },
    LpPin {
        id: "lp:disc.saa.here-we-go",
        sha256: "ff7372a9c3ccb1d20e12af009f85ec6c53ca811be01768e4db8be2e2bf215538",
        strings: 723,
        chars: 8750,
    },
    LpPin {
        id: "lp:disc.saa.no-idea",
        sha256: "ad5ebb85450bbc3a9d12a17a7cceebc81a5c0b1ee57c7da7df0f8bbf47319393",
        strings: 744,
        chars: 9153,
    },
    LpPin {
        id: "lp:disc.sa.casual-emphasis",
        sha256: "f957b6a35615b836a5a9c24b2c101a5e375352e12d490f92200764209ea0595b",
        strings: 661,
        chars: 8393,
    },
    LpPin {
        id: "lp:disc.sa.pressing-question",
        sha256: "d4b08f449bd68928e7c61b6b55db16e29d01c06f2aec21adddc0df4a18827530",
        strings: 754,
        chars: 9317,
    },
    LpPin {
        id: "lp:disc.sa.phrase-filler",
        sha256: "b85645392ca4fa0e0b6a5c51bf425ef7682fb186ee0cdca27a280370e03163aa",
        strings: 843,
        chars: 10112,
    },
    LpPin {
        id: "lp:gram.nuku.right-to-the-end",
        sha256: "849688cf49a384a55bbae7ac703ba150853933df7463de36f29807bdeb5a3b95",
        strings: 878,
        chars: 11035,
    },
    LpPin {
        id: "lp:lex.ikasu.make-good-use",
        sha256: "67efbd5a17f4390426a3eaae0a0fa974b06fd227cdc9a53a9235a30c7159885d",
        strings: 917,
        chars: 11109,
    },
    LpPin {
        id: "lp:gram.dake-atte.fitting-result",
        sha256: "9ac1f7e95e4c0485f28a3613f258a2b5c013c2eee1cc2993b417e1e371719beb",
        strings: 950,
        chars: 11715,
    },
    LpPin {
        id: "lp:gram.dake-ni.all-the-more",
        sha256: "33c4b8fa44964a28961ef2c0f79f80765cea53335599b2bae915d3cd8e4358e4",
        strings: 927,
        chars: 11646,
    },
    LpPin {
        id: "lp:gram.dake-no-koto-wa-aru.lives-up-to",
        sha256: "d7ba3777bdd7e5cb5101fd68476e746d84ce46f8ab2e788b17eef29be3450fe3",
        strings: 1123,
        chars: 14025,
    },
    LpPin {
        id: "lp:gram.te-wa-irarenai.cannot-afford",
        sha256: "18585d21a9d286467db9972c3cf15bf3b656d15af65a46d81e96cdd801c58ad3",
        strings: 883,
        chars: 11706,
    },
    LpPin {
        id: "lp:gram.ni-hanshite.contrary-to",
        sha256: "cf0c4b536d1a1386655cdeb5c624d784b429ee63dd393d2902ffc85f53a65513",
        strings: 841,
        chars: 10026,
    },
    LpPin {
        id: "lp:gram.ni-taenai.painful-to-witness",
        sha256: "210476fa6029dcd6c315ceaf76cf5e368e8eee6ad5b22fff7b49f2f46aae946c",
        strings: 860,
        chars: 10929,
    },
    LpPin {
        id: "lp:gram.ni-taeru.good-enough-to",
        sha256: "2c341013f8aeb86d74fc4d57310cc73397240140a6c03d3c4a38aead30b330c3",
        strings: 934,
        chars: 11086,
    },
    LpPin {
        id: "lp:gram.ni-tarinai.not-worth",
        sha256: "879778984a41093c78aa0896192df87a0d38d845913144e7c22c6eb7a21c7b35",
        strings: 1011,
        chars: 11919,
    },
    LpPin {
        id: "lp:gram.wo-fumaete.taking-account",
        sha256: "faef897eef69ee66fae053165b15f296d839de33691763267246324d1db6e9d3",
        strings: 1018,
        chars: 12714,
    },
    LpPin {
        id: "lp:gram.biru.having-the-air-of",
        sha256: "dc68ac40bdd6a74b77b67816e76fd285d00d65b0e287291106928de0d65c1071",
        strings: 802,
        chars: 10111,
    },
    LpPin {
        id: "lp:gram.makuru.nonstop",
        sha256: "4b488b3024b32df2161365b3f303c77577c23796f10a824f09949e076fa9e1ce",
        strings: 814,
        chars: 10413,
    },
];

#[derive(Debug, Deserialize)]
struct Batch5Manifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: Batch5Provenance,
    summary: Batch5Summary,
    exclusions: Vec<ExclusionApproval>,
    files: Vec<Batch5Entry>,
}

#[derive(Debug, Deserialize)]
struct Batch5Provenance {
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
}

#[derive(Debug, Deserialize)]
struct Batch5Summary {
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
struct Batch5Entry {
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
    status: String,
    #[serde(default)]
    owed_descendant_lp_ids: Vec<String>,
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

fn load_batch5_dispositions(root: &Path) -> (String, Batch5Manifest) {
    let path = root.join("data/dispositions/batch5.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let manifest: Batch5Manifest = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    (raw, manifest)
}

fn load_prior_manifest(root: &Path, rel: &str) -> PriorManifest {
    let raw = fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

#[test]
fn batch5_dispositions_manifest_invariants_and_zero_overlap_with_prior_batches() {
    let root = repo_root();
    let (raw, manifest) = load_batch5_dispositions(&root);
    assert_no_local_paths(&raw, "batch5.json");

    assert_eq!(manifest.schema, "kotogram-legacy-dispositions/v1");
    assert_eq!(manifest.batch, "batch5");
    assert_eq!(manifest.edition, "v1.1.0");
    assert!(manifest.staged_content_rubric_eligible);

    let prov = &manifest.provenance;
    assert_eq!(prov.author_ids, vec!["curator-b6", "curator-b5-fix"]);
    assert_eq!(prov.reviewer_id, "review-b5-fixes");
    assert_eq!(prov.review_lease, "lse_134");
    assert_eq!(prov.review_fence, 134);
    assert!(!prov.reviewer_is_human_native_jp);
    assert!(!prov.reviewer_is_blind_to_keys);
    assert!(!prov.legacy_prose_copied);
    assert_eq!(prov.review_verdicts_sha256, B5_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov.review_report_sha256, B5_REVIEW_REPORT_SHA256);
    assert_eq!(
        prov.source_dispositions_sha256,
        B5_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov.source_content_sha256, B5_SOURCE_CONTENT_SHA256);
    assert_eq!(prov.source_manifest_sha256, B5_SOURCE_MANIFEST_SHA256);

    let sum = &manifest.summary;
    assert_eq!(sum.denominator, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.batch_files_total, 25);
    assert_eq!(sum.audited_dispositions, 25);
    assert_eq!(sum.quarantined, 0);
    assert_eq!(sum.excluded_approved, 0);
    assert_eq!(sum.required_import_total, LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum.strict_imported_complete, 25);
    assert_eq!(sum.split_sources_total, 6);
    assert_eq!(sum.split_sources_complete, sum.split_sources_total);
    assert_eq!(sum.accepted_lp_count, 30);
    assert_eq!(sum.staged_lp_count, 30);
    assert_eq!(sum.review_accepted_lp_count, 30);
    assert_eq!(sum.quarantined_file_accepted_lp_count, 0);
    assert_eq!(sum.held_lp_count, 0);
    assert_eq!(sum.defect_lp_count, 0);
    assert_eq!(sum.accepted_sentence_count, 120);
    assert_eq!(sum.review_accepted_sentence_count, 120);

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
    let mut merged_acc = 0_u64;
    let merged_quar = 0_u64;
    let mut quarantined_files: BTreeSet<&str> = BTreeSet::new();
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
        assert_eq!(entry.author_ids, vec!["curator-b6", "curator-b5-fix"]);
        assert_eq!(entry.reviewer_id, "review-b5-fixes");
        assert!(
            entry
                .author_ids
                .iter()
                .all(|a| !a.eq_ignore_ascii_case(&entry.reviewer_id))
        );
        assert_eq!(entry.review_verdicts_sha256, B5_REVIEW_VERDICTS_SHA256);
        assert_eq!(entry.source_rights_notes.text_copied, "none");
        assert_eq!(entry.disposition_verdict, "accept", "{}", entry.file);
        assert!(entry.owed_descendant_lp_ids.is_empty(), "{}", entry.file);
        assert!(entry.exclusion_approval.is_none(), "{}", entry.file);
        assert_eq!(
            entry.descendant_lp_verdicts.len(),
            entry.descendant_lp_ids.len(),
            "{}",
            entry.file
        );

        if entry.file == B5_SA_CASUAL_EMPHASIS_FILE {
            assert_eq!(entry.covered_by_files, vec![B5_SA_CASUAL_ASSERTION_FILE]);
        } else {
            assert!(entry.covered_by_files.is_empty(), "{}", entry.file);
        }

        for lid in &entry.descendant_lp_ids {
            assert!(seen_lps.insert(lid.as_str()), "duplicate LP {lid}");
        }

        match entry.status.as_str() {
            "accepted" => {
                accepted += 1;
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
                    reason.contains("review-b5-fixes")
                        && reason.contains("#359")
                        && reason.contains("quarantined_file_lps")
                        && reason.contains("lp:gram.ni.purpose"),
                    "{}: unexpected quarantine_reason: {reason}",
                    entry.file
                );
                quarantined_files.insert(entry.file.as_str());
            }
            other => panic!("unexpected status {other:?} on {}", entry.file),
        }

        match entry.disposition.as_str() {
            "imported" => {
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                assert_eq!(entry.descendant_lp_ids.len(), 1, "{}", entry.file);
                assert!(entry.merge.is_none(), "{}", entry.file);
                imported_acc += 1;
            }
            "split_imported" => {
                assert_eq!(entry.status, "accepted", "{}", entry.file);
                assert!(entry.descendant_lp_ids.len() >= 2, "{}", entry.file);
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
                match entry.file.as_str() {
                    B5_MERGE_KAMAWANAI_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(target_lp, "lp:gram.te-mo-kamawanai.dont-mind");
                        assert_eq!(
                            entry.merged_into_graph_ref.as_deref(),
                            Some("data/staged/batch2/lp-graph.json")
                        );
                        assert_eq!(merge.target_pack_sha256, B2_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.sha256, B2_REVIEW_REPORT_SHA256);
                        merged_acc += 1;
                    }
                    B5_MERGE_NA_ADJ_NI_FILE => {
                        assert_eq!(entry.status, "accepted");
                        assert_eq!(target_lp, "lp:morph.na-adj.adverbial-ni");
                        assert_eq!(
                            entry.merged_into_graph_ref.as_deref(),
                            Some("data/staged/batch3/lp-graph.json")
                        );
                        assert_eq!(merge.target_pack_sha256, B3_SOURCE_CONTENT_SHA256);
                        assert_eq!(merge.target_review.sha256, B3_REVIEW_REPORT_SHA256);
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
    assert_eq!(split_acc, 6);
    assert_eq!(merged_acc, 2);
    assert_eq!(merged_quar, 0);
    assert_eq!(seen_lps.len(), 30);
    assert!(quarantined_files.is_empty());
    assert_eq!(
        seen_locks,
        BTreeSet::from([
            (
                "い-Adjective (past negative).yaml",
                10,
                "49cf081838f83d4214e751b0ba277d8b4d5c20ab9bfddaef98d3328af72b952e",
            ),
            (
                "い-Adjective[さ] (nominalizer).yaml",
                41,
                "8da9ea9f0ee55aafcdef103e3bec921872879c70a5cee24f61260a767aa16809",
            ),
            (
                "い-Adjective[み] (abstract quality).yaml",
                48,
                "02df7cdcc4acfa5b98406418babb4bf87ed72c26b1838047ef7b9bbb93e6cc69",
            ),
            (
                "いい (good).yaml",
                16,
                "e95724b86c0f46fbd9768b0085f519eb855e9dcf88990bbe61652b4e0a09e507",
            ),
            (
                "でできる (made of).yaml",
                9,
                "0c13f44016a5ac2efb31d79086385794be07bc882498c163453e9acc46df3e8c",
            ),
            (
                "とても〜ない (cannot possibly ~).yaml",
                12,
                "824e23277590d2f594c951301fc23914153c40d5b11bf3f23e74a6fe74404c04",
            ),
            (
                "な-Adjective[さ] (nominalizer).yaml",
                39,
                "73e1ce4ed1b8d465ac050ca332be22e17c10598f61956baf86ef5dbe92130679",
            ),
            (
                "な-Adjective[でも] (concessive).yaml",
                39,
                "d52da2186ddc9dea6748b319c18c56167a5f9793851a395b920e856516f4bbab",
            ),
            (
                "生かす (to keep alive・to make good use of).yaml",
                14,
                "6bda038d2e5da78afc325667b4d85e5418d2dd8981fc4b092cc76f68a654a09a",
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
fn batch5_row1_evidence_evaluates_honestly_standalone_and_combined() {
    let root = repo_root();
    let (raw, manifest) = load_batch5_dispositions(&root);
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
        manifest_ref: "data/dispositions/batch5.json".to_owned(),
        manifest_sha256: Some(manifest_sha.clone()),
        evidence_uri: Some("data/dispositions/batch5.json".to_owned()),
        artifact_sha256: Some(manifest_sha.clone()),
        exclusions: Vec::new(),
        author_ids: manifest.provenance.author_ids.clone(),
    };
    let standalone_bundle = EvidenceBundle {
        schema: EVIDENCE_BUNDLE_SCHEMA.to_owned(),
        bundle_id: Some("batch5-row1-test".to_owned()),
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
        source: "memory://batch5-row1-test.json".to_owned(),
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
        + sum.audited_dispositions
        + b8.summary.audited_dispositions;
    let combined_quarantined = b0.summary.quarantined
        + b1.summary.quarantined
        + b2.summary.quarantined
        + b3.summary.quarantined
        + b4.summary.quarantined
        + sum.quarantined
        + b8.summary.quarantined;
    let combined_excluded = b0.summary.excluded_approved
        + b1.summary.excluded_approved
        + b2.summary.excluded_approved
        + b3.summary.excluded_approved
        + b4.summary.excluded_approved
        + sum.excluded_approved
        + b8.summary.excluded_approved;
    let combined_strict = b0.summary.strict_imported_complete
        + b1.summary.strict_imported_complete
        + b2.summary.strict_imported_complete
        + b3.summary.strict_imported_complete
        + b4.summary.strict_imported_complete
        + sum.strict_imported_complete
        + b8.summary.strict_imported_complete;
    let combined_splits = b0.summary.split_sources_total
        + b1.summary.split_sources_total
        + b2.summary.split_sources_total
        + b3.summary.split_sources_total
        + b4.summary.split_sources_total
        + sum.split_sources_total
        + b8.summary.split_sources_total;
    let combined_splits_complete = b0.summary.split_sources_complete
        + b1.summary.split_sources_complete
        + b2.summary.split_sources_complete
        + b3.summary.split_sources_complete
        + b4.summary.split_sources_complete
        + sum.split_sources_complete
        + b8.summary.split_sources_complete;
    assert_eq!(combined_audited, 175);
    assert_eq!(combined_quarantined, 0);
    assert_eq!(combined_excluded, 1);
    assert_eq!(combined_strict, 174);
    assert_eq!(combined_splits, 38);
    assert_eq!(combined_splits_complete, combined_splits);

    let mut all_authors: BTreeSet<String> = BTreeSet::new();
    for prior_authors in [
        b0.provenance.author_ids,
        b1.provenance.author_ids,
        b2.provenance.author_ids,
        b3.provenance.author_ids,
        b4.provenance.author_ids,
        manifest.provenance.author_ids.clone(),
        b8.provenance.author_ids,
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
    combined_exclusions.extend(manifest.exclusions.clone());
    combined_exclusions.extend(b8.exclusions);

    let combined_digest_doc = json!({
        "batch0_sha256": sha256_hex(b0_raw.as_bytes()),
        "batch1_sha256": sha256_hex(b1_raw.as_bytes()),
        "batch2_sha256": sha256_hex(b2_raw.as_bytes()),
        "batch3_sha256": sha256_hex(b3_raw.as_bytes()),
        "batch4_sha256": sha256_hex(b4_raw.as_bytes()),
        "batch5_sha256": manifest_sha,
        "batch8_sha256": sha256_hex(b8_raw.as_bytes()),
    });
    let combined_uri = "memory://combined-batch0-1-2-3-4-5-8.json";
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
            bundle_id: Some("combined-b0-b5-b8-row1-test".to_owned()),
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: None,
            corpus_snapshot_digest: None,
            captured_at: target.captured_at.clone(),
            verifier_id: "review-b5-fixes".to_owned(),
            verifier_model: "gemini-4-neon-2-high".to_owned(),
            author_ids: combined_authors.clone(),
            seeds: Vec::new(),
            row1: Some(row1),
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        };
        let bytes = serde_json::to_vec(&bundle).expect("serialize combined bundle");
        let loaded = LoadedBundle {
            source: "memory://combined-b0-b5-b8-row1-test.json".to_owned(),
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
fn batch5_lp_graph_audits_cleanly_is_disjoint_and_has_zero_cycles_standalone_and_joined() {
    let root = repo_root();
    let (_, manifest) = load_batch5_dispositions(&root);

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
    assert_eq!(expected_lp_origin.len(), 30);

    let graph_path = root.join("data/staged/batch5/lp-graph.json");
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 30);
    assert_eq!(graph.prompts.len(), 120);

    let mut temp_scaffold_nodes = BTreeSet::new();
    let mut tail_nodes = BTreeSet::new();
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
            Some("review-b5-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-b6 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/batch5/content.json#{lid}#intro").as_str()),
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
        assert_eq!(sp.data_card_ref, "data/dispositions/batch5.json", "{lid}");
        assert!(
            node.to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
                .expect("valid contract ref")
                .rubric_points_eligible
        );

        if node.allow_as_temp_scaffold {
            temp_scaffold_nodes.insert(lid.as_str());
        }
        if node.is_tail {
            tail_nodes.insert(lid.as_str());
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
                            "symmetric confusable {lid} -> {} escapes batch5",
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
            "lp:morph.i-adj.nominal-sa-mi",
            "lp:morph.i-adj.past",
            "lp:morph.na-adj-sa.degree",
        ])
    );
    assert_eq!(tail_nodes, BTreeSet::from(EXPECTED_TAIL_LP_IDS));
    assert_eq!(symmetric_edges, 32);
    assert_eq!(unidirectional_edges, 66);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid}: {ext}");
        }
    }

    assert_eq!(graph.external_scaffolds.len(), 430);
    assert!(
        !graph
            .external_scaffolds
            .iter()
            .any(|s| s.as_str() == "ext:lp:morph.renyou.conjunctive"),
        "batch5 lp-graph carries zero canonical lp:morph.renyou.conjunctive scaffolds"
    );

    let default_report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("default audit_graph_file should succeed for batch5");
    assert!(default_report.rubric_eligible);
    assert!(!default_report.passed);
    assert!(default_report.fires_cap_89());
    assert_eq!(default_report.edition.as_str(), "v1.1.0");
    assert_eq!(
        default_report.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(default_report.report.summary.total_lps, 30);
    assert_eq!(default_report.report.summary.unscaffolded_lps, 0);
    assert!(default_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&default_report.report.blockers, "batch5-default");

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };
    let strict_report = audit_graph_file(&graph_path, &strict_cfg)
        .expect("strict audit_graph_file should succeed for batch5");
    assert!(strict_report.rubric_eligible);
    assert!(!strict_report.passed);
    assert!(strict_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&strict_report.report.blockers, "batch5-strict");

    let sim_standalone = build_simulated_approved_graph(&graph);
    let sim_standalone_report = audit_graph(&sim_standalone, &strict_cfg);
    assert!(sim_standalone_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(
        &sim_standalone_report.report.blockers,
        "batch5-sim-approved-standalone",
    );
    assert_eq!(
        sim_standalone_report.report.summary.bootstrapped_lps, 30,
        "simulated-approved batch5 standalone should bootstrap 30/30 LPs"
    );

    let mut planted_standalone = sim_standalone.clone();
    let id_a = LpId::from("lp:disc.chotto.soft-refusal");
    let id_b = LpId::from("lp:lex.chotto.a-bit");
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
                "b5/{pack} LP overlap: {lid}"
            );
        }
        for pid in graph.prompts.keys() {
            assert!(
                !prior.prompts.contains_key(pid),
                "b5/{pack} prompt overlap: {pid}"
            );
        }
        raw_lp_count += prior.nodes.len();
        unique_lps.extend(prior.nodes.keys().cloned());
        unique_prompts.extend(prior.prompts.keys().cloned());
        staged_graphs.insert(pack, prior);
    }

    assert_eq!(raw_lp_count, 318);
    assert_eq!(unique_lps.len(), 314);
    assert_eq!(unique_prompts.len(), 1_272);

    let mut all_14_packs = staged_graphs.clone();
    all_14_packs.insert("batch5", graph.clone());
    for (label, policy) in [
        ("keep_support_pack", OverlapPolicy::KeepSupportPack),
        ("keep_batch0", OverlapPolicy::KeepBatch0),
        ("union_bundles", OverlapPolicy::UnionBundles),
    ] {
        let merged = build_merged_staged_graph(&all_14_packs, policy);
        assert_eq!(merged.nodes.len(), 314, "{label} unique LP count");
        assert_eq!(merged.prompts.len(), 1_272, "{label} unique prompt count");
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
        sim_joined_report.report.summary.bootstrapped_lps, 314,
        "simulated-approved joined 14-pack graph should bootstrap 314/314 LPs"
    );

    let mut planted_joined = sim_joined.clone();
    let cross_a = LpId::from("lp:morph.na-adj.attributive");
    let cross_b = LpId::from("lp:morph.na-adj-sa.degree");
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
            .any(|c| c.members == vec![cross_b.clone(), cross_a.clone()]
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

    let kamawanai_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B5_MERGE_KAMAWANAI_FILE)
        .expect("てもかまわない entry");
    assert_eq!(kamawanai_entry.status, "accepted");
    assert_eq!(
        kamawanai_entry.merged_into_graph_ref.as_deref(),
        Some("data/staged/batch2/lp-graph.json")
    );
    let b2_graph = &staged_graphs["batch2"];
    let kamawanai_lp = LpId::from("lp:gram.te-mo-kamawanai.dont-mind");
    assert!(b2_graph.nodes.contains_key(&kamawanai_lp));
    for sid in &kamawanai_entry
        .merge
        .as_ref()
        .expect("merge")
        .target_sentences
    {
        let prompt = b2_graph
            .prompts
            .get(&PromptId::from(sid.as_str()))
            .unwrap_or_else(|| panic!("missing Batch 2 merge target prompt {sid}"));
        assert_eq!(prompt.target_lp, kamawanai_lp);
    }

    let na_adj_ni_entry = manifest
        .files
        .iter()
        .find(|e| e.file == B5_MERGE_NA_ADJ_NI_FILE)
        .expect("[な-Adjective]に entry");
    assert_eq!(na_adj_ni_entry.status, "accepted");
    assert_eq!(
        na_adj_ni_entry.merged_into_graph_ref.as_deref(),
        Some("data/staged/batch3/lp-graph.json")
    );
    let b3_graph = &staged_graphs["batch3"];
    let na_adj_ni_lp = LpId::from("lp:morph.na-adj.adverbial-ni");
    assert!(
        b3_graph.nodes.contains_key(&na_adj_ni_lp),
        "lp:morph.na-adj.adverbial-ni must be present in data/staged/batch3/lp-graph.json"
    );
    for sid in &na_adj_ni_entry
        .merge
        .as_ref()
        .expect("merge")
        .target_sentences
    {
        let prompt = b3_graph
            .prompts
            .get(&PromptId::from(sid.as_str()))
            .unwrap_or_else(|| panic!("missing Batch 3 merge target prompt {sid}"));
        assert_eq!(prompt.target_lp, na_adj_ni_lp);
    }
    let b3_content_val: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch3/content.json")).expect("read b3 content"),
    )
    .expect("parse b3 content");
    assert!(
        b3_content_val["learning_points"]
            .as_array()
            .expect("b3 learning_points")
            .iter()
            .any(|lp| lp["id"] == "lp:morph.na-adj.adverbial-ni")
    );
    assert!(
        !b3_content_val["quarantined_file_lps"]
            .as_array()
            .expect("b3 quarantined_file_lps")
            .iter()
            .any(|item| item["id"] == "lp:morph.na-adj.adverbial-ni")
    );
    let b3_manifest = load_prior_manifest(&root, "data/dispositions/batch3.json");
    let b3_parent = b3_manifest
        .files
        .iter()
        .find(|e| e.file == "に (adverbializer).yaml")
        .expect("batch3 に (adverbializer) entry");
    assert_eq!(b3_parent.status, "accepted");
    assert!(b3_parent.owed_descendant_lp_ids.is_empty());
}

#[test]
fn batch5_staged_content_matches_pinned_verbatim_opus_digests_form_lps_and_renyou_rules() {
    const OLD_RENYOU: &str = "lp:morph.renyou.conjunctive";

    let root = repo_root();
    let content_raw = fs::read_to_string(root.join("data/staged/batch5/content.json"))
        .expect("read batch5 content.json");
    assert_no_local_paths(&content_raw, "batch5 content.json");

    let doc: Value = serde_json::from_str(&content_raw).expect("parse batch5 content.json");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-batch5-content/v2");
    assert_eq!(doc["batch"], "batch5");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(
        doc["staging_filter_policy"],
        "strict_accepted_file_dispositions_only_30_of_30"
    );
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["excluded_defect_lp_ids"], json!([]));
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
    assert_eq!(prov["author_ids"], json!(["curator-b6", "curator-b5-fix"]));
    assert_eq!(prov["reviewer_id"], "review-b5-fixes");
    assert_eq!(prov["review_lease"], "lse_134");
    assert_eq!(prov["review_fence"], 134);
    assert_eq!(prov["source_content_sha256"], B5_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B5_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B5_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B5_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], false);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(
        prov["hygiene_sweep_b0_b9"]["mechanical_non_prose_only"],
        true
    );
    assert_eq!(prov["hygiene_sweep_b0_b9"]["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 30);
    assert_eq!(prov["sentences_count"], 120);
    assert_eq!(
        prov["learning_points_canonical_sha256"],
        "b55e07947291ddbc1f56b710c1e34613073ff20756529fcf9aecd5fbc3f665d2"
    );
    assert_eq!(prov["rules_canonical_sha256"], EXPECTED_B5_RULES_SHA256);
    assert_eq!(
        prov["id_crosswalk_canonical_sha256"],
        EXPECTED_B5_ID_CROSSWALK_SHA256
    );
    assert!(prov["pack_wide_findings_notes"]["PW-B5-1"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B5-3"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B5-4i"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B5-5"].is_string());
    assert!(prov["pack_wide_findings_notes"]["PW-B5-7"].is_string());

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("serialize rules")),
        EXPECTED_B5_RULES_SHA256
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["id_crosswalk"]).expect("serialize crosswalk")),
        EXPECTED_B5_ID_CROSSWALK_SHA256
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
        EXPECTED_B5_LEARNING_POINTS_SHA256
    );

    let (str_count, char_count) = count_strings_and_chars(&canonical_lps);
    assert_eq!(str_count, 24_894);
    assert_eq!(char_count, 305_612);

    let lps = canonical_lps.as_array().expect("learning_points array");
    assert_eq!(lps.len(), EXPECTED_B5_LP_PINS.len());

    let graph = load_and_roundtrip_graph(&root.join("data/staged/batch5/lp-graph.json"));
    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    let mut honorific_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut godan_slots = 0_usize;
    let mut ichidan_slots = 0_usize;
    let mut gozaru_slots = 0_usize;
    let mut conjunctive_locs: Vec<String> = Vec::new();
    let mut form_lps_desu_slots = 0_usize;
    let mut form_lps_sents = BTreeSet::new();
    let mut form_lps_lps = BTreeSet::new();
    let mut form_only_support_entries = 0_usize;

    for (lp, pin) in lps.iter().zip(EXPECTED_B5_LP_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id);
        assert!(content_lp_ids.insert(LpId::from(lid)));
        assert_eq!(
            lp["intro_spec"]["author_id"].as_str(),
            Some("curator-b6 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(lp).expect("serialize lp")),
            pin.sha256,
            "batch5 canonical SHA drift on {lid}"
        );
        let expected_prov_sha = match lid {
            "lp:disc.chotto.soft-refusal" => "acc267a128b0ca29bfabec4d51204f8b78203f7ca04540f54326d0ca49815af8",
            "lp:disc.daitai.exasperated-root" => "5fb8dbb3a41dadfe74ea6ab1a38d0e347da0cb7772246c2f0302620944f7621f",
            "lp:disc.sa.casual-emphasis" => "f957b6a35615b836a5a9c24b2c101a5e375352e12d490f92200764209ea0595b",
            "lp:disc.sa.phrase-filler" => "e76035258126312e20b4ca8ef0e16d91f91f2a0f9f10461e0516d245f586cdfe",
            "lp:disc.sa.pressing-question" => "d4b08f449bd68928e7c61b6b55db16e29d01c06f2aec21adddc0df4a18827530",
            "lp:disc.saa.here-we-go" => "ff7372a9c3ccb1d20e12af009f85ec6c53ca811be01768e4db8be2e2bf215538",
            "lp:disc.saa.no-idea" => "0c8dbf05e19d345fb7af125eeb8aa506baf411674c570aebaab9f80585c428e6",
            "lp:gram.biru.having-the-air-of" => "95c91f16af1a652d2ca54db5cd161f3eb36c3769ce084ecd8fa5d587b3d4a97d",
            "lp:gram.dake-atte.fitting-result" => "9ac1f7e95e4c0485f28a3613f258a2b5c013c2eee1cc2993b417e1e371719beb",
            "lp:gram.dake-ni.all-the-more" => "409451cce97942cac0e720eaa6e296b2cf5b7143d7f8f98b8cd1467837604c90",
            "lp:gram.dake-no-koto-wa-aru.lives-up-to" => "d7ba3777bdd7e5cb5101fd68476e746d84ce46f8ab2e788b17eef29be3450fe3",
            "lp:gram.de.cut-off" => "55fbf0168103ea0356018778b55d324c6188c39d3affcaa68f2f0b7d114c8794",
            "lp:gram.de.scope-limit" => "2f44577444c638d7a7820eea889d221664d7cc46e206a6b1405424773da9b623",
            "lp:gram.de.total" => "fdfe2a2ebeb36914ffee50a54a870dce2f7ac5807ed678e5927f1067ee755611",
            "lp:gram.makuru.nonstop" => "d619a93ee34884b94c517c9dc8e6807b7f05587e7853dffb69070e65d62defc3",
            "lp:gram.ni-hanshite.contrary-to" => "cf0c4b536d1a1386655cdeb5c624d784b429ee63dd393d2902ffc85f53a65513",
            "lp:gram.ni-taenai.painful-to-witness" => "690d68b42e2b16c17b22b3aea931faf3cdfaeaa92ac02b6e61a5ad02de28bfc2",
            "lp:gram.ni-taeru.good-enough-to" => "2c341013f8aeb86d74fc4d57310cc73397240140a6c03d3c4a38aead30b330c3",
            "lp:gram.ni-tarinai.not-worth" => "879778984a41093c78aa0896192df87a0d38d845913144e7c22c6eb7a21c7b35",
            "lp:gram.nuku.right-to-the-end" => "849688cf49a384a55bbae7ac703ba150853933df7463de36f29807bdeb5a3b95",
            "lp:gram.te-wa-irarenai.cannot-afford" => "7b60ac1c69688dd2ae74a2952caa91607d9abc18df6ebd67e4e5f3d78d1f6582",
            "lp:gram.wo-fumaete.taking-account" => "35bd6f4e7d3348f8dc654d4a42609e262c5aad3886dba1c85da0b37095b25b4e",
            "lp:lex.chotto.a-bit" => "ee353ffb03ff8bdeb5048ad06c7c1f971b56771e5b582aecb713c6ad05609d2f",
            "lp:lex.daitai.roughly" => "8dba76ef2f89ca72c575c6b114c86e1c997e6e12dfc314bf8131ba71d2e1d7a2",
            "lp:lex.ikasu.make-good-use" => "67efbd5a17f4390426a3eaae0a0fa974b06fd227cdc9a53a9235a30c7159885d",
            "lp:lex.motto.more" => "b576b1e225bafe1dc6ca3f3e3612a45d02d8bc7ac24e323c0280a6a8c2dd3d13",
            "lp:lex.totemo.very" => "9bfb94d6a70f45de836559ad6e3dab121f302755c73939e60286d4bdfe098469",
            "lp:morph.i-adj.nominal-sa-mi" => "83207b0615632ba5b157fc9d68dbff2bc5c736bb7995fc30498abc5f494b5861",
            "lp:morph.i-adj.past" => "1ceaae828272179fa0d3a2d7ffe76d62ab3864f1463705bf281d439d8eda759b",
            "lp:morph.na-adj-sa.degree" => "f9e2d5cc6a386c33ff309ab9cfc163d7395631d62dd971480c54013f03234df2",
            _ => panic!("missing historical provenance sha for {lid}"),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid], expected_prov_sha,
            "batch5 provenance per-LP sha drift on {lid}"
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
                assert_ne!(
                    sup["use"].as_str(),
                    Some("form"),
                    "{sid}: bare use='form' must not remain"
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
                        form_lps_sents.insert(sid.to_owned());
                        form_lps_lps.insert(lid.to_owned());
                    }
                    for tag in lps_arr {
                        match tag.as_str().expect("tag str") {
                            "lp:morph.renyou-stem.godan" => godan_slots += 1,
                            "lp:morph.renyou-stem.ichidan" => ichidan_slots += 1,
                            "lp:exc.gozaru.defective" => gozaru_slots += 1,
                            t if t == OLD_RENYOU => {
                                assert_eq!(
                                    slot["text"].as_str(),
                                    Some("踏まえ"),
                                    "{uid}: unexpected {OLD_RENYOU} surface"
                                );
                                conjunctive_locs.push(uid.clone());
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
    assert_eq!(content_sent_ids.len(), 120);
    assert!(honorific_counts.is_empty(), "{honorific_counts:?}");
    assert_eq!(form_lps_desu_slots, 23);
    assert_eq!(form_lps_sents.len(), 9);
    assert_eq!(form_lps_lps.len(), 8);
    assert_eq!(form_only_support_entries, 6);
    assert_eq!(godan_slots, 65);
    assert_eq!(ichidan_slots, 41);
    assert_eq!(godan_slots + ichidan_slots, 106);
    assert_eq!(gozaru_slots, 0);
    assert_eq!(
        conjunctive_locs,
        vec![
            "st:b5.gram.wo-fumaete.taking-account/intro#alt[0]".to_owned(),
            "st:b5.gram.wo-fumaete.taking-account/probe#alt[0]".to_owned(),
        ]
    );
}
