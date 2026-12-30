//! Integration tests verifying all three Wave 3A staged packs (`batch19`, `batch20`,
//! `batch39`) and their `kotogram-legacy-dispositions/v1` manifests, verbatim canonical
//! SHA-256 integrity, countersigned D13 §2.2 waivers (including Batch 20 #505's 7th waiver
//! and flipped `component_reviews`), `staged_target_refs` resolution, and cycle-free
//! 28-pack composition.
//!
//! Kept in `kg-graph` so zero `Cargo.toml` or `Cargo.lock` edits are required and all
//! checks run offline without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{LEGACY_YAML_DENOMINATOR, normalize_sha256, sha256_hex};
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, ConfusableDirection, FixtureOrigin,
    GraduationMode, IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, PromptId,
    SCHEMA_VERSION, SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::{Value, json};

struct Wave3aSpec {
    batch: &'static str,
    author_ids: &'static [&'static str],
    reviewer_id: &'static str,
    review_lease: &'static str,
    review_fence: u64,
    source_content_sha256: &'static str,
    source_dispositions_sha256: &'static str,
    review_verdicts_sha256: &'static str,
    review_report_sha256: &'static str,
    content_sha256: &'static str,
    graph_sha256: &'static str,
    lps_sha256: &'static str,
    rules_sha256: &'static str,
    crosswalk_sha256: &'static str,
    lp_count: usize,
    ext_scaffolds: usize,
    waiver_files: usize,
    waiver_rows: usize,
}

const WAVE3A_SPECS: [Wave3aSpec; 3] = [
    Wave3aSpec {
        batch: "batch19",
        author_ids: &["curator-b19"],
        reviewer_id: "review-b19",
        review_lease: "lse_254",
        review_fence: 254,
        source_content_sha256: "2e88236e6a334b23c429e6d44cede831ce73bf9d2d3a00eb516509911776c8a1",
        source_dispositions_sha256: "bac4b89834a8ce1ce470d7caeb6015b8cc45796753751fbd2fe6f2d55c8780a5",
        review_verdicts_sha256: "99dd61e5432d06eb9404f16961e173620d7c9e111fa8f0e6a21a84a43c452009",
        review_report_sha256: "f93bdca8c6dcc53caacee19b50b5726d584eadab0af2a2ac96602d09b3bc4576",
        content_sha256: "65e40b9864449566d99cb97722b9bf4a98dfd109c931125b72b99889d7e27386",
        graph_sha256: "1f5acb435c1ffa9fb844e86d7c9a4c6c327faa976077fabb14e228a9c915890f",
        lps_sha256: "5d02fe3a1e3b38f22b1f8d6909fc1b5ca309081c34fa7393712fbf74e893b532",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 23,
        ext_scaffolds: 329,
        waiver_files: 4,
        waiver_rows: 5,
    },
    Wave3aSpec {
        batch: "batch20",
        author_ids: &["curator-b20", "curator-b20-fix"],
        reviewer_id: "review-b20-fix",
        review_lease: "lse_262",
        review_fence: 262,
        source_content_sha256: "8146158a6ddf7bced534b206139e36fd1cb244f5536de8c7a14e3908c3ed366d",
        source_dispositions_sha256: "e95efe4c9cce5fa24e2ecaf256547ccdc9d64135a9c40281861b6f85bf6b1a37",
        review_verdicts_sha256: "d12268a86aafdfc1ae3b46c2d4f644a0942ad8b8d58806f8cdba2b2182b45c8b",
        review_report_sha256: "63414cfcb620e924e56f8474ac26ac6c02deef9824eb5db69e488a76ae30b5d5",
        content_sha256: "cdaf157b7a926371f62ae29b0b7796b8b7aa66c06ce497089181c622025bf84d",
        graph_sha256: "24814219f38bbf6dcef3dfe77a3116fba1ba13bfb71e51a274d7b2faa4932b73",
        lps_sha256: "a80c7a76c0bd68621ad89a49f9da270cc39997eb39f862bab29140803c5111cc",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 36,
        ext_scaffolds: 435,
        waiver_files: 7,
        waiver_rows: 10,
    },
    Wave3aSpec {
        batch: "batch39",
        author_ids: &["curator-b39", "curator-b39-fix"],
        reviewer_id: "review-b39-fix",
        review_lease: "lse_265",
        review_fence: 265,
        source_content_sha256: "ff9ff9af800c604d8b6a0178caa0bba12655dbbd0cf48fac9ae1c3cfcc3bfca4",
        source_dispositions_sha256: "538dad1d72c33c01832ea8160b45d77adc197174f626a462d6040d87da2fe863",
        review_verdicts_sha256: "4140610ae22ba142d4867467e57074a0b0850944a06d4a57d0a5da28cb1411cc",
        review_report_sha256: "3fd6f4d6885790661484431f1ff7b41f01746204a45371c096eefff3d11893d8",
        content_sha256: "5dc514d886915be790f302c7b6c685899ae914288ac70be6a3ecd30db205dd99",
        graph_sha256: "af2652a7d39570f27a7d5f55ab20bf0f53de491d32c4e0c519ef7a37e49cd770",
        lps_sha256: "889a766a3cc093a853be7a752b1eae2755ea9998f0c29891138a52bc52b2cfd8",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 34,
        ext_scaffolds: 445,
        waiver_files: 4,
        waiver_rows: 6,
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
fn wave3a_staged_packs_and_dispositions_are_valid_verbatim_and_countersigned() {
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
    assert_eq!(graph_cache.len(), 66);

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in WAVE3A_SPECS {
        let b = spec.batch;
        let g_path = root.join(format!("data/staged/{b}/lp-graph.json"));
        let c_path = root.join(format!("data/staged/{b}/content.json"));
        let d_path = root.join(format!("data/dispositions/{b}.json"));

        assert_eq!(graph_cache[b].0, spec.graph_sha256, "{b} graph sha");
        assert_eq!(content_sha_cache[b], spec.content_sha256, "{b} content sha");
        let graph = &graph_cache[b].1;

        assert_eq!(graph.schema_version, SCHEMA_VERSION);
        assert_eq!(graph.edition_id.as_str(), "v1.1.0");
        assert_eq!(
            graph.edition_digest.as_deref(),
            Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
        );
        assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
        assert_eq!(graph.nodes.len(), spec.lp_count, "{b} nodes");
        assert_eq!(graph.prompts.len(), spec.lp_count * 4, "{b} prompts");
        assert_eq!(
            graph.external_scaffolds.len(),
            spec.ext_scaffolds,
            "{b} ext_scaffolds"
        );
        assert!(detect_draft_cycles(graph).is_empty(), "{b} draft cycles");

        let report = audit_graph_file(&g_path, &strict_cfg).expect("audit_graph_file");
        assert!(report.rubric_eligible);
        assert!(!report.passed);
        assert!(report.fires_cap_89());
        assert_no_structural_or_cycle_blockers(&report.report.blockers, b);

        let expected_ticket = format!("{}:{}", spec.reviewer_id, spec.review_lease);
        for (lid, node) in &graph.nodes {
            assert_eq!(&node.id, lid);
            assert_eq!(node.edition.as_str(), "v1.1.0", "{b} {lid}");
            assert!(node.root.is_none(), "{b} {lid}");
            assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{b} {lid}");
            assert_eq!(
                node.intro_spec.reviewer_id.as_deref(),
                Some(spec.reviewer_id),
                "{b} {lid}"
            );
            assert_eq!(
                node.intro_spec.author_model_family,
                Some(AuthorModelFamily::ClaudeOpus),
                "{b} {lid}"
            );
            assert_eq!(
                node.intro_spec.content_ref.as_deref(),
                Some(format!("data/staged/{b}/content.json#{lid}#intro").as_str()),
                "{b} {lid}"
            );
            assert_eq!(node.lineage.origin, LineageOrigin::DerivedLegacy);
            assert!(node.lineage.parents.is_empty());
            assert_eq!(node.lineage.status, LineageStatus::Active);
            assert_eq!(
                node.lineage.review_ticket.as_deref(),
                Some(expected_ticket.as_str()),
                "{b} {lid}"
            );
            if node.band == kg_graph::Band::N1 {
                assert!(node.is_tail, "{b} N1 LP {lid} must have is_tail=true");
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
                        "{b}: asymmetric confusable {lid} -> {}",
                        conf.target
                    );
                }
            }
        }
        for (pid, prompt) in &graph.prompts {
            assert_eq!(prompt.status, ApprovalStatus::Approved, "{b} {pid}");
            assert!(!prompt.is_holdout, "{b} {pid}");
            for ext in &prompt.external_scaffolds {
                assert!(graph.external_scaffolds.contains(ext), "{b} {pid} {ext}");
            }
        }

        let c_raw = fs::read_to_string(&c_path).expect("read content");
        assert_no_local_paths(&c_raw, &format!("{b}/content.json"));
        let c_doc: Value = serde_json::from_str(&c_raw).expect("parse content");
        assert_eq!(c_doc["schema"], "kotogram-staged-content/v1");
        assert_eq!(c_doc["edition"], "v1.1.0");
        assert_eq!(c_doc["rubric_eligible"], true);
        assert_eq!(c_doc["excluded_held_lp_ids"], json!([]));
        assert_eq!(c_doc["excluded_defect_lp_ids"], json!([]));
        assert_eq!(c_doc["excluded_quarantined_file_lp_ids"], json!([]));
        assert_eq!(c_doc["quarantined_file_lps"], json!([]));
        let prov = &c_doc["provenance"];
        assert_eq!(prov["author_ids"], json!(spec.author_ids));
        assert_eq!(prov["reviewer_id"], spec.reviewer_id);
        assert_eq!(prov["review_lease"], spec.review_lease);
        assert_eq!(prov["review_fence"], spec.review_fence);
        assert_eq!(prov["source_content_sha256"], spec.source_content_sha256);
        assert_eq!(
            prov["source_dispositions_sha256"],
            spec.source_dispositions_sha256
        );
        assert_eq!(prov["review_verdicts_sha256"], spec.review_verdicts_sha256);
        assert_eq!(prov["review_report_sha256"], spec.review_report_sha256);
        assert_eq!(prov["verbatim_filter_only"], b != "batch19");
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
            spec.lps_sha256,
            "{b} learning_points canonical sha"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(&c_doc["rules"]).unwrap()),
            spec.rules_sha256,
            "{b} rules canonical sha"
        );
        assert_eq!(
            sha256_hex(&serde_json::to_vec(&c_doc["id_crosswalk"]).unwrap()),
            spec.crosswalk_sha256,
            "{b} id_crosswalk canonical sha"
        );

        let d_raw = fs::read_to_string(&d_path).expect("read dispositions");
        assert_no_local_paths(&d_raw, &format!("dispositions/{b}.json"));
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
        assert_eq!(sum["staged_lp_count"], spec.lp_count as u64);

        let mut b_waiver_files = 0_usize;
        let mut b_waiver_rows = 0_usize;
        for entry in d_doc["files"].as_array().expect("files array") {
            let fname = entry["file"].as_str().expect("file");
            assert_eq!(entry["status"], "accepted", "{b} {fname}");
            assert_eq!(entry["ready_for_publish_batch_strict"], true, "{b} {fname}");
            assert_eq!(entry["owed_descendant_lp_ids"], json!([]), "{b} {fname}");
            assert_lower_sha256(entry["sha256"].as_str().unwrap(), fname);

            for lock in entry["merge_locks"].as_array().expect("merge_locks") {
                assert!(
                    lock["batch"].as_u64().is_some_and(|n| n > 0),
                    "{b} {fname}: merge_lock.batch must be positive int"
                );
                assert_lower_sha256(lock["sha256"].as_str().unwrap(), "merge_lock.sha256");
                assert_eq!(lock["verified_on_disk_and_plan"], true);
            }
            if let Some(waiver) = entry.get("waiver") {
                assert_eq!(waiver["signed_by"], "kg-head-3", "{b} {fname}");
                assert_eq!(waiver["decision"], "approved_d13_consensus", "{b} {fname}");
                let rows = waiver["rows"].as_array().map_or(0, Vec::len);
                assert!(rows > 0, "{b} {fname}: waiver must list rows");
                b_waiver_files += 1;
                b_waiver_rows += rows;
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
                    "{b} {fname} -> {tpack} graph_sha256"
                );
                assert_eq!(
                    tref["content_sha256"].as_str().unwrap(),
                    content_sha_cache[tpack],
                    "{b} {fname} -> {tpack} content_sha256"
                );
                assert!(
                    tg.nodes.contains_key(&LpId::from(tlp)),
                    "{b} {fname}: missing target LP {tlp} in {tpack}"
                );
                for pid in tref["prompt_ids"].as_array().unwrap() {
                    let ps = pid.as_str().unwrap();
                    assert!(
                        tg.prompts.contains_key(&PromptId::from(ps)),
                        "{b} {fname}: missing target prompt {ps} in {tpack}"
                    );
                }
            }
        }
        assert_eq!(b_waiver_files, spec.waiver_files, "{b} waiver_files");
        assert_eq!(b_waiver_rows, spec.waiver_rows, "{b} waiver_rows");
        total_waiver_files += b_waiver_files;
        total_waiver_rows += b_waiver_rows;
    }

    assert_eq!(total_waiver_files, 15);
    assert_eq!(total_waiver_rows, 21);

    // Verify batch20 i-nuki-teru preserves nonstandard_colloquial=true.
    let teru = graph_cache["batch20"]
        .1
        .nodes
        .get(&LpId::from("lp:morph.contraction.i-nuki-teru"))
        .expect("i-nuki-teru in batch20");
    assert!(teru.register_profile.nonstandard_colloquial);

    // Verify batch20 #505 ([Verb-て]いる) co-staged merge resolution + 7th D13 §2.2 waiver.
    let b20_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch20.json")).expect("read batch20"),
    )
    .expect("parse batch20");
    let f505 = b20_doc["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| {
            f["file"] == "[Verb-て]いる (ongoing state・habitual action・resultant state).yaml"
        })
        .expect("#505 entry");
    assert_eq!(f505["status"], "accepted");
    assert_eq!(f505["merged_into_lp_id"], "lp:gram.te-iru.resultative");
    assert_eq!(
        f505["merged_into_graph_ref"],
        "data/staged/batch20/lp-graph.json"
    );
    for cr in f505["merge"]["component_reviews"].as_array().unwrap() {
        assert_eq!(cr["verdict"], "accept");
    }
    assert_eq!(f505["waiver"]["signed_by"], "kg-head-3");
    assert_eq!(f505["waiver"]["decision"], "approved_d13_consensus");

    // Verify batch39 integer lock batches [18, 37, 43, 51].
    let b39_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch39.json")).expect("read batch39"),
    )
    .expect("parse batch39");
    let mut lock_batches = BTreeSet::new();
    for f in b39_doc["files"].as_array().unwrap() {
        for lock in f["merge_locks"].as_array().unwrap() {
            lock_batches.insert(lock["batch"].as_u64().unwrap());
        }
    }
    assert_eq!(lock_batches, BTreeSet::from([18, 37, 43, 51]));

    // Verify zero LP/prompt collisions from Wave 3A across all 28 staged packs and 0 draft cycles.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut wave3a_lps: BTreeSet<String> = BTreeSet::new();
    for spec in WAVE3A_SPECS {
        for lid in graph_cache[spec.batch].1.nodes.keys() {
            assert!(
                wave3a_lps.insert(lid.as_str().to_owned()),
                "duplicate Wave 3A LP {lid}"
            );
        }
    }
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_w3a = WAVE3A_SPECS.iter().any(|s| s.batch == pack);
        for (lid, node) in &g.nodes {
            if !is_w3a {
                assert!(
                    !wave3a_lps.contains(lid.as_str()),
                    "Wave 3A LP {lid} collides with {pack}"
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
    assert_eq!(raw_lps, 1933);
    assert_eq!(unique_lps.len(), 1915);
    assert_eq!(prompt_owners.len(), 7_690);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged39");
}
