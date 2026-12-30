//! Integration tests verifying the staged `renyou-stem` v2 `kotogram-lp/v1`
//! graph and verbatim companion `content.json` import.
//!
//! Kept in `kg-graph` (mirroring `bridge_b_import.rs` and
//! `morph_bridge_import.rs`) so zero `Cargo.toml` or `Cargo.lock` edits are
//! required and all checks run cleanly offline without referencing local
//! scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, IntroStatus,
    LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, RegisterGating, SCHEMA_VERSION,
    audit_graph_file,
};
use serde_json::{Value, json};

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_CONTENT_TOP_KEYS: [&str; 15] = [
    "batch",
    "dispositions_ref",
    "edition",
    "excluded_held_lp_ids",
    "graph_ref",
    "id_crosswalk",
    "learning_points",
    "overlaps",
    "provenance",
    "quarantined_lps",
    "rubric_eligible",
    "rules",
    "schema",
    "source_schema",
    "staging_status",
];

const SOURCE_CONTENT_SHA256: &str =
    "8d1e04ff8eadc57938da244eea5791e6abdec728e972b346a5a1c38f93f7ff03";
const REVIEW_VERDICTS_SHA256: &str =
    "68241dc4295f86152e0bcda808becd5930053a726c7fbdf19d660c1eb171798f";
const REVIEW_REPORT_SHA256: &str =
    "c04749a91d673faa3315e50775753847ad38bc0c3a522185e18315ce87b9b7a8";
const EXPECTED_RULES_SHA256: &str =
    "c0a53a93b305920bed12b628e780c2f182529430614eee2865e342891ad1d10e";
const EXPECTED_LPS_SHA256: &str =
    "1d63e51317f28c293b923e54fabfbedbe59012d3b4a9621aba14749479f97ad0";

const RENYOU_STEM_PINS: [LpPin; 2] = [
    LpPin {
        id: "lp:morph.renyou-stem.godan",
        sha256: "372150e943590e0e2b851b396219de48e503a1c3ef6ede5f3c1d392a66fdcbfc",
        strings: 690,
        chars: 10239,
    },
    LpPin {
        id: "lp:morph.renyou-stem.ichidan",
        sha256: "c3f234b356cd519c80ef82a78e7c4737aa229378b594f4ac5600be1f43820efb",
        strings: 694,
        chars: 10162,
    },
];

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

    let raw_val: Value = serde_json::from_str(&raw).expect("parse raw JSON");
    let is_bridge_b = path.components().any(|c| c.as_os_str() == "bridge-b");
    let expected_digest = if is_bridge_b {
        "sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf"
    } else {
        "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334"
    };
    assert_eq!(
        raw_val.get("edition_digest").and_then(Value::as_str),
        Some(expected_digest),
        "{}: edition_digest must match expected edition",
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

#[test]
fn renyou_stem_staged_graph_and_content_are_valid_and_verbatim() {
    let root = repo_root();
    let graph_path = root.join("data/staged/renyou-stem/lp-graph.json");
    let graph = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 2);
    assert_eq!(graph.prompts.len(), 8);
    assert_eq!(graph.external_scaffolds.len(), 28);

    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert!(node.root.is_none(), "unexpected root on {lid}");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-renyou-v2"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-renyou-v2 (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/renyou-stem/content.json#{lid}#explanation").as_str()),
            "{lid}"
        );
        let intro_pid = node
            .intro_spec
            .distinct_intro_prompt_id
            .as_ref()
            .expect("distinct_intro_prompt_id");
        assert!(graph.prompts.contains_key(intro_pid), "{intro_pid}");
        assert_eq!(node.lineage.origin, LineageOrigin::Created, "{lid}");
        assert!(node.lineage.parents.is_empty(), "{lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{lid}");
        assert_eq!(
            node.lineage.review_ticket.as_deref(),
            Some("review-renyou-v2:lse_214"),
            "{lid}"
        );
        assert!(node.source_provenance.is_none(), "{lid}");
        assert!(node.morphology_refs.is_empty(), "{lid}");
        assert_eq!(
            node.register_profile.register_gating,
            RegisterGating::RequiredExact,
            "{lid}"
        );
        let contract_ref = node
            .to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
            .expect("valid contract ref");
        assert!(contract_ref.rubric_points_eligible, "{lid}");
    }

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(!prompt.scaffolds_target, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(
                graph.external_scaffolds.contains(ext),
                "{pid} missing ext {ext}"
            );
        }
    }

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file failed for renyou-stem");
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.report.summary.total_lps, 2);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "renyou-stem");

    let content_raw = fs::read_to_string(root.join("data/staged/renyou-stem/content.json"))
        .expect("read renyou-stem content.json");
    assert_no_local_paths(&content_raw, "renyou-stem content.json");

    let doc: Value = serde_json::from_str(&content_raw).expect("parse content.json");
    let top_keys: Vec<&str> = doc
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(top_keys, EXPECTED_CONTENT_TOP_KEYS);
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-curator-support-pack/v1");
    assert_eq!(doc["batch"], "renyou-stem");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["graph_ref"], "data/staged/renyou-stem/lp-graph.json");
    assert_eq!(doc["dispositions_ref"], Value::Null);
    assert_eq!(doc["overlaps"], json!([]));
    assert_eq!(doc["id_crosswalk"], json!({}));
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(doc["quarantined_lps"], json!([]));

    let prov = &doc["provenance"];
    assert_eq!(prov["source_content_sha256"], SOURCE_CONTENT_SHA256);
    assert_eq!(prov["review_verdicts_sha256"], REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], REVIEW_REPORT_SHA256);
    assert_eq!(
        prov["author_ids"],
        json!(["curator-renyou", "curator-renyou-v2"])
    );
    assert_eq!(prov["reviewer_id"], "review-renyou-v2");
    assert_eq!(prov["review_lease"], "lse_214");
    assert_eq!(prov["review_fence"], 214);
    assert_eq!(prov["verbatim_filter_only"], true);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 2);
    assert_eq!(prov["sentences_count"], 8);
    assert_eq!(
        prov["stage_wave0_wave1"]["pack_prereq_patches_applied"],
        false
    );

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("ser rules")),
        EXPECTED_RULES_SHA256
    );
    assert_eq!(count_strings_and_chars(&doc["rules"]), (13, 1645));
    let restored_lps: Vec<Value> = doc["learning_points"]
        .as_array()
        .expect("learning_points array")
        .iter()
        .map(|lp| {
            assert_eq!(lp["status"], "approved");
            let mut copy = lp.clone();
            copy["status"] = json!("staged_pending_independent_review");
            copy
        })
        .collect();
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&restored_lps).expect("ser lps")),
        EXPECTED_LPS_SHA256
    );

    let lps = doc["learning_points"]
        .as_array()
        .expect("learning_points array");
    assert_eq!(lps.len(), RENYOU_STEM_PINS.len());
    assert_eq!(
        count_strings_and_chars(&Value::Array(restored_lps.clone())),
        (1384, 20401)
    );

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    for ((lp, restored_lp), pin) in lps.iter().zip(restored_lps.iter()).zip(RENYOU_STEM_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id, "LP order drift");
        assert!(content_lp_ids.insert(LpId::from(lid)));

        let actual_sha = sha256_hex(&serde_json::to_vec(restored_lp).expect("ser lp"));
        assert_eq!(actual_sha, pin.sha256, "canonical sha drift on {lid}");
        let (expected_prov_sha, expected_prov_strings) = match lid {
            "lp:morph.renyou-stem.ichidan" => (
                "1dfc7df060bc1d19c7872fd6ce43b8af2fcfe59bd0e1e8ea79e3b1b4553d5f84",
                682,
            ),
            _ => (pin.sha256, pin.strings),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid].as_str(),
            Some(expected_prov_sha),
            "provenance sha mismatch on {lid}"
        );

        let (sc, cc) = count_strings_and_chars(restored_lp);
        assert_eq!(sc, pin.strings, "string count drift on {lid}");
        assert_eq!(cc, pin.chars, "char count drift on {lid}");
        assert_eq!(
            prov["per_lp_string_counts"][lid].as_u64(),
            Some(expected_prov_strings as u64),
            "provenance string count mismatch on {lid}"
        );

        for sent in lp["sentences"].as_array().expect("sentences array") {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
}

#[test]
fn renyou_stem_has_zero_collisions_and_prereq_patches_stay_deferred() {
    let root = repo_root();
    let other_packs = [
        "atomic-roots-v2",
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
        "batch5",
        "batch6",
        "batch7",
        "batch8",
        "batch9",
    ];
    let renyou = load_and_roundtrip_graph(&root.join("data/staged/renyou-stem/lp-graph.json"));
    let rs_lps: BTreeSet<&LpId> = renyou.nodes.keys().collect();
    let rs_prompts: BTreeSet<&PromptId> = renyou.prompts.keys().collect();

    let mut raw_lp_records = renyou.nodes.len();
    let mut lp_owners: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut prompt_count = renyou.prompts.len();
    for lid in renyou.nodes.keys() {
        lp_owners
            .entry(lid.as_str().to_owned())
            .or_default()
            .push("renyou-stem");
    }

    for pack in other_packs {
        let g = load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        let lp_hits: Vec<&LpId> = g.nodes.keys().filter(|id| rs_lps.contains(id)).collect();
        let prompt_hits: Vec<&PromptId> = g
            .prompts
            .keys()
            .filter(|id| rs_prompts.contains(id))
            .collect();
        assert!(lp_hits.is_empty(), "LP collision with {pack}: {lp_hits:?}");
        assert!(
            prompt_hits.is_empty(),
            "prompt collision with {pack}: {prompt_hits:?}"
        );
        raw_lp_records += g.nodes.len();
        prompt_count += g.prompts.len();
        for lid in g.nodes.keys() {
            lp_owners
                .entry(lid.as_str().to_owned())
                .or_default()
                .push(pack);
        }
        // CP-10: pack_prereq_patches remain deferred for starter..p3.
        if matches!(pack, "starter" | "p1" | "p2a" | "p2b" | "p3") {
            for node in g.nodes.values() {
                for bundle in &node.prereqs {
                    for req in &bundle.required {
                        assert!(
                            !rs_lps.contains(req),
                            "{pack} node {} unexpectedly requires deferred {req}",
                            node.id
                        );
                    }
                }
            }
        }
    }

    assert_eq!(raw_lp_records, 413);
    assert_eq!(lp_owners.len(), 395);
    assert_eq!(prompt_count, 1610);
}
