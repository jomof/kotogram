//! Integration tests verifying staged `batch16` (`kotogram-lp/v1` + companion
//! `content.json`) and `data/dispositions/batch16.json`, verbatim canonical
//! SHA-256 integrity, countersigned D13 §2.2 waiver on `こそ`, the two D13 §2.5
//! mechanical link renames in `p2b` and `batch46`, `staged_target_refs` resolution,
//! and cycle-free 29-pack composition.
//!
//! Kept in `kg-graph` so zero `Cargo.toml` or `Cargo.lock` edits are required and all
//! checks run offline without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{LEGACY_YAML_DENOMINATOR, normalize_sha256, sha256_hex};
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Band, Blocker, ConfusableDirection,
    FixtureOrigin, GraduationMode, IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId,
    PromptId, SCHEMA_VERSION, SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::{Value, json};

const B16_SOURCE_CONTENT_SHA256: &str =
    "347aa61ec56981eb6c22897e9c0d3420faef44393cad5b01a7343543b7435bf8";
const B16_SOURCE_DISPOSITIONS_SHA256: &str =
    "8f0ebd5db57bcfd58257195bd4f7f6a18e248c8782d8d85391df9ff143710eba";
const B16_REVIEW_VERDICTS_SHA256: &str =
    "60e7e738d8aaedfb02c2188286bbcaf5afc85829a97cb66bf4e45aabf69ac829";
const B16_REVIEW_REPORT_SHA256: &str =
    "57bf226374a49b69163d0f13a62ecdfc0b96b3d4febacfa868338fe018873023";
const B16_CONTENT_SHA256: &str = "939fee8ef87478d58649f90a32c704c78853e4227307c5464c9119c7e7a17d9c";
const B16_GRAPH_SHA256: &str = "93b7f9a892748bb611813a865cb890d248f6a2a68a16ce0ddafb3bc590c09282";
const B16_LPS_SHA256: &str = "36caf1d0a4a50acfb83ef51a182620c5c09d072304312c9bad0cc2df2d1159e2";
const B16_RULES_SHA256: &str = "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba";
const B16_CROSSWALK_SHA256: &str =
    "0b2062ce79faba886cd208dafa930cd7557141f9d0456919c9e0cf5c401728ab";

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

fn load_and_roundtrip_graph(path: &Path) -> (String, LpGraph) {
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
    (raw, graph)
}

#[test]
fn batch16_staged_pack_dispositions_and_d13_renames_are_valid_and_cycle_free() {
    let root = repo_root();
    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        ..AuditConfig::default()
    };

    let mut graph_cache: BTreeMap<String, (String, LpGraph)> = BTreeMap::new();
    let mut content_sha_cache: BTreeMap<String, String> = BTreeMap::new();
    for entry in fs::read_dir(root.join("data/staged")).expect("read data/staged") {
        let path = entry.expect("dir entry").path();
        if !path.is_dir() {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let gp = path.join("lp-graph.json");
        let cp = path.join("content.json");
        if gp.is_file() && cp.is_file() {
            let g_bytes = fs::read(&gp).expect("read lp-graph");
            let (_, g) = load_and_roundtrip_graph(&gp);
            graph_cache.insert(name.clone(), (sha256_hex(&g_bytes), g));
            content_sha_cache.insert(name, sha256_hex(&fs::read(&cp).expect("read content")));
        }
    }
    assert_eq!(graph_cache.len(), 71);

    let b = "batch16";
    let g_path = root.join("data/staged/batch16/lp-graph.json");
    let c_path = root.join("data/staged/batch16/content.json");
    let d_path = root.join("data/dispositions/batch16.json");

    assert_eq!(graph_cache[b].0, B16_GRAPH_SHA256, "batch16 graph sha");
    assert_eq!(
        content_sha_cache[b], B16_CONTENT_SHA256,
        "batch16 content sha"
    );
    let graph = &graph_cache[b].1;

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 38);
    assert_eq!(graph.prompts.len(), 152);
    assert_eq!(graph.external_scaffolds.len(), 501);
    assert!(detect_draft_cycles(graph).is_empty());

    let report = audit_graph_file(&g_path, &strict_cfg).expect("audit_graph_file");
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_no_structural_or_cycle_blockers(&report.report.blockers, b);

    let mut band_counts: BTreeMap<Band, usize> = BTreeMap::new();
    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0", "{lid}");
        assert!(node.root.is_none(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-b16"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/{b}/content.json#{lid}#intro").as_str()),
            "{lid}"
        );
        assert_eq!(node.lineage.origin, LineageOrigin::DerivedLegacy);
        assert!(node.lineage.parents.is_empty());
        assert_eq!(node.lineage.status, LineageStatus::Active);
        assert_eq!(
            node.lineage.review_ticket.as_deref(),
            Some("review-b16:lse_279"),
            "{lid}"
        );
        *band_counts.entry(node.band).or_insert(0) += 1;
        if node.band == Band::N1 {
            assert!(node.is_tail, "N1 LP {lid} must have is_tail=true");
        } else {
            assert!(!node.is_tail, "non-N1 LP {lid} must have is_tail=false");
        }
        for conf in &node.confusables {
            if conf.direction == ConfusableDirection::Symmetric {
                let rev_node = graph.nodes.get(&conf.target).expect("symmetric target");
                assert!(
                    rev_node.confusables.iter().any(|r| {
                        &r.target == lid
                            && r.direction == ConfusableDirection::Symmetric
                            && r.relation == conf.relation
                    }),
                    "asymmetric confusable {lid} -> {}",
                    conf.target
                );
            }
        }
    }
    assert_eq!(
        band_counts,
        BTreeMap::from([
            (Band::N5, 7),
            (Band::N4, 13),
            (Band::N3, 5),
            (Band::N2, 6),
            (Band::N1, 7),
        ])
    );
    for (pid, prompt) in &graph.prompts {
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(graph.external_scaffolds.contains(ext), "{pid} {ext}");
        }
    }

    let c_raw = fs::read_to_string(&c_path).expect("read content");
    assert_no_local_paths(&c_raw, "batch16/content.json");
    let c_doc: Value = serde_json::from_str(&c_raw).expect("parse content");
    assert_eq!(c_doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(c_doc["edition"], "v1.1.0");
    assert_eq!(c_doc["rubric_eligible"], true);
    assert_eq!(c_doc["excluded_held_lp_ids"], json!([]));
    assert_eq!(c_doc["excluded_defect_lp_ids"], json!([]));
    assert_eq!(c_doc["excluded_quarantined_file_lp_ids"], json!([]));
    assert_eq!(c_doc["quarantined_file_lps"], json!([]));
    let prov = &c_doc["provenance"];
    assert_eq!(prov["author_ids"], json!(["curator-b16"]));
    assert_eq!(prov["reviewer_id"], "review-b16");
    assert_eq!(prov["review_lease"], "lse_279");
    assert_eq!(prov["review_fence"], 279);
    assert_eq!(prov["source_content_sha256"], B16_SOURCE_CONTENT_SHA256);
    assert_eq!(
        prov["source_dispositions_sha256"],
        B16_SOURCE_DISPOSITIONS_SHA256
    );
    assert_eq!(prov["review_verdicts_sha256"], B16_REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], B16_REVIEW_REPORT_SHA256);
    assert_eq!(prov["verbatim_filter_only"], true);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(
        sha256_hex(
            &serde_json::to_vec(
                &c_doc["learning_points"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|lp| {
                        assert_eq!(lp["status"], "approved");
                        let mut c = lp.clone();
                        c["status"] = json!("staged_pending_independent_review");
                        c
                    })
                    .collect::<Vec<Value>>()
            )
            .unwrap()
        ),
        B16_LPS_SHA256,
        "batch16 learning_points canonical sha"
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&c_doc["rules"]).unwrap()),
        B16_RULES_SHA256,
        "batch16 rules canonical sha"
    );
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&c_doc["id_crosswalk"]).unwrap()),
        B16_CROSSWALK_SHA256,
        "batch16 id_crosswalk canonical sha"
    );

    let d_raw = fs::read_to_string(&d_path).expect("read dispositions");
    assert_no_local_paths(&d_raw, "dispositions/batch16.json");
    let d_doc: Value = serde_json::from_str(&d_raw).expect("parse dispositions");
    assert_eq!(d_doc["schema"], "kotogram-legacy-dispositions/v1");
    assert_eq!(d_doc["batch"], b);
    assert_eq!(d_doc["edition"], "v1.1.0");
    assert_eq!(d_doc["staged_content_rubric_eligible"], true);
    let sum = &d_doc["summary"];
    assert_eq!(sum["denominator"], LEGACY_YAML_DENOMINATOR);
    assert_eq!(sum["batch_files_total"], 25);
    assert_eq!(sum["audited_dispositions"], 25);
    assert_eq!(sum["quarantined"], 0);
    assert_eq!(sum["excluded_approved"], 0);
    assert_eq!(sum["strict_imported_complete"], 25);
    assert_eq!(sum["split_sources_total"], 6);
    assert_eq!(sum["staged_lp_count"], 40);

    let mut waiver_files = 0_usize;
    let mut waiver_rows = 0_usize;
    for entry in d_doc["files"].as_array().expect("files array") {
        let fname = entry["file"].as_str().expect("file");
        assert_eq!(entry["status"], "accepted", "{fname}");
        assert_eq!(entry["ready_for_publish_batch_strict"], true, "{fname}");
        assert_eq!(entry["owed_descendant_lp_ids"], json!([]), "{fname}");
        assert_lower_sha256(entry["sha256"].as_str().unwrap(), fname);

        for lock in entry["merge_locks"].as_array().expect("merge_locks") {
            assert!(
                lock["batch"].as_u64().is_some_and(|n| n > 0),
                "{fname}: merge_lock.batch must be positive int"
            );
            assert_lower_sha256(lock["sha256"].as_str().unwrap(), "merge_lock.sha256");
            assert_eq!(lock["verified_on_disk_and_plan"], true);
        }
        if let Some(waiver) = entry.get("waiver") {
            assert_eq!(fname, "こそ (emphasis).yaml");
            assert_eq!(waiver["signed_by"], "kg-head-3", "{fname}");
            assert_eq!(waiver["decision"], "approved_d13_consensus", "{fname}");
            let rows = waiver["rows"].as_array().map_or(0, Vec::len);
            assert_eq!(rows, 2, "{fname}: waiver must list 2 rows");
            waiver_files += 1;
            waiver_rows += rows;
        }
        for tref in entry["staged_target_refs"]
            .as_array()
            .expect("staged_target_refs")
        {
            let tpack = tref["pack"].as_str().unwrap();
            let tlp = tref["lp_id"].as_str().unwrap();
            let (actual_g_sha, tg) = &graph_cache[tpack];
            assert_eq!(
                tref["graph_sha256"].as_str().unwrap(),
                actual_g_sha,
                "{fname} -> {tpack} graph_sha256"
            );
            assert_eq!(
                tref["content_sha256"].as_str().unwrap(),
                content_sha_cache[tpack],
                "{fname} -> {tpack} content_sha256"
            );
            assert!(
                tg.nodes.contains_key(&LpId::from(tlp)),
                "{fname}: missing target LP {tlp} in {tpack}"
            );
            for pid in tref["prompt_ids"].as_array().unwrap() {
                let ps = pid.as_str().unwrap();
                assert!(
                    tg.prompts.contains_key(&PromptId::from(ps)),
                    "{fname}: missing target prompt {ps} in {tpack}"
                );
            }
        }
    }
    assert_eq!(waiver_files, 1);
    assert_eq!(waiver_rows, 2);

    // Verify D13 §2.5 renames in p2b and batch46 eliminated both dangling IDs.
    let p2b_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/p2b/content.json")).expect("read p2b"),
    )
    .expect("parse p2b");
    let p2b_lps_str = serde_json::to_string(&p2b_doc["learning_points"]).unwrap();
    assert!(!p2b_lps_str.contains("lp:lex.nanimo.nothing"));
    assert!(p2b_lps_str.contains("lp:lex.nani-mo.nothing"));
    assert!(
        !fs::read_to_string(root.join("data/staged/p2b/lp-graph.json"))
            .unwrap()
            .contains("lp:lex.nanimo.nothing")
    );

    let b46_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch46/content.json")).expect("read batch46"),
    )
    .expect("parse batch46");
    let b46_lps_str = serde_json::to_string(&b46_doc["learning_points"]).unwrap();
    assert!(!b46_lps_str.contains("lp:gram.tabi-ni.each-time"));
    assert!(b46_lps_str.contains("lp:gram.tabi-ni.every-time"));
    assert!(
        !fs::read_to_string(root.join("data/staged/batch46/lp-graph.json"))
            .unwrap()
            .contains("lp:gram.tabi-ni.each-time")
    );

    // Verify zero LP/prompt collisions from batch16 across all 29 staged packs and 0 draft cycles.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let b16_lps: BTreeSet<String> = graph
        .nodes
        .keys()
        .map(|id| id.as_str().to_owned())
        .collect();
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        for (lid, node) in &g.nodes {
            if pack != b {
                assert!(
                    !b16_lps.contains(lid.as_str()),
                    "batch16 LP {lid} collides with {pack}"
                );
            }
            unique_lps.insert(lid.as_str().to_owned());
            merged.nodes.entry(lid.clone()).or_insert_with(|| {
                let mut cloned = node.clone();
                if pack == "bridge-b" {
                    cloned.edition = merged.edition_id.clone();
                }
                cloned
            });
        }
        for (pid, prompt) in &g.prompts {
            let prev = prompt_owners.insert(pid.as_str().to_owned(), pack.clone());
            assert!(prev.is_none(), "prompt collision {pid} in {pack}");
            merged.prompts.insert(pid.clone(), prompt.clone());
        }
    }
    assert_eq!(raw_lps, 2088);
    assert_eq!(unique_lps.len(), 2070);
    assert_eq!(prompt_owners.len(), 8_310);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged39");
}
