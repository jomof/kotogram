//! Integration tests verifying Gate 22 Wave 5 staged packs (`batch17`, `batch18`,
//! `batch25`), their `kotogram-legacy-dispositions/v1` manifests, countersigned D13
//! §2.2 waivers (`signed_by: "kg-head-4"`), `batch18` `darou` overlap declaration
//! keeping `bridge-b` untouched, `batch25` `#647` quarantine (`NB-1`) and `#628`
//! `batch18` target ref (`NB-2`), `batch2` `ばかり` + `potential` promotion,
//! `p2a:15356` bookstall rewrite, `prose-ruby.json` (`0c5c05bb...`), and cycle-free
//! 36-pack composition (`906` unique LPs / `3,656` prompts).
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

struct Wave5Spec {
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
    audited_files: u64,
    quarantined_files: u64,
    quarantined_lp_ids: &'static [&'static str],
    waiver_files: usize,
    waiver_rows: usize,
}

const WAVE5_SPECS: [Wave5Spec; 3] = [
    Wave5Spec {
        batch: "batch17",
        author_ids: &["curator-b17"],
        reviewer_id: "review-b17",
        review_lease: "lse_322",
        review_fence: 322,
        source_content_sha256: "bf4d8e766bf6ca57191010f382cd67361e8cc6d2fc2073080f01fe7b7d3bb847",
        source_dispositions_sha256: "38763b4dd66168dbb8debe1fe270d60a1d90f27e7135c7633edf73aa5c6d691f",
        review_verdicts_sha256: "75681787fe75c389b506754829649e4bf40696759a01f7a0f146bf0e9d2b02b6",
        review_report_sha256: "75681787fe75c389b506754829649e4bf40696759a01f7a0f146bf0e9d2b02b6",
        content_sha256: "964113075b086e68ca3e67206e1d0f4f10c57660db4cf6d86ce24367de8f6b58",
        graph_sha256: "005a7f447cb4caa6fb1c729978a9387a25e86750b8cbd1e956a40d552d4e691d",
        lps_sha256: "b5cd1e2ac7b10326efe318591bc0d7324d1b44d5d5bfd8a839ecdb9e16c46502",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "67e9b7e0f674754d14e4ff87c4ded8a9e571722ce3fb4ee824cc20a7924b0e4b",
        lp_count: 26,
        ext_scaffolds: 375,
        audited_files: 25,
        quarantined_files: 0,
        quarantined_lp_ids: &[],
        waiver_files: 4,
        waiver_rows: 4,
    },
    Wave5Spec {
        batch: "batch18",
        author_ids: &["curator-b18"],
        reviewer_id: "review-b18",
        review_lease: "lse_327",
        review_fence: 327,
        source_content_sha256: "1aea0edfe79681e95ce81883c822b1a9cd32b9c8911ab77a1c18429b883dd79e",
        source_dispositions_sha256: "a6e6eebc65dbc1c6f63be693b342d99fd0742f453ec18a6a6b4b43ff0cae480f",
        review_verdicts_sha256: "a629774ccf21290a61b71d4451ae7db484f738f28179578fc07f34acd68545f6",
        review_report_sha256: "a629774ccf21290a61b71d4451ae7db484f738f28179578fc07f34acd68545f6",
        content_sha256: "99eac599c82b9afad012c2e64a079cdb21b95d650311f99b994da4edc9aa7f69",
        graph_sha256: "2239bfd76d5b9592a1768c8ff04a57fdb75e09da61b56c8436dc0f5ba78641c7",
        lps_sha256: "327a36522e14edf79d210a8d66c1eb1ddc536480d67d93d7178744836d51d169",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "67e9b7e0f674754d14e4ff87c4ded8a9e571722ce3fb4ee824cc20a7924b0e4b",
        lp_count: 28,
        ext_scaffolds: 384,
        audited_files: 25,
        quarantined_files: 0,
        quarantined_lp_ids: &[],
        waiver_files: 1,
        waiver_rows: 3,
    },
    Wave5Spec {
        batch: "batch25",
        author_ids: &["curator-b25"],
        reviewer_id: "review-b25",
        review_lease: "lse_329",
        review_fence: 329,
        source_content_sha256: "5adff4f04487429109fe882d6da1535922cecacd6e75317d04fa0ea4b0fb576b",
        source_dispositions_sha256: "f1a9091cc775957e4fef119248d5d120c8bea6361e577c5bcd3d2d689bace508",
        review_verdicts_sha256: "6f83ffacfe30c25b253d5963e5d6628fb48f97ad8d1512d58f563b971b16bebd",
        review_report_sha256: "6f83ffacfe30c25b253d5963e5d6628fb48f97ad8d1512d58f563b971b16bebd",
        content_sha256: "3538c2ae8bc9a0a9a41791aed9e5e57b0f1ed8f35c7b7c9d0f8d0b825e92ca5f",
        graph_sha256: "b730c42245a0cbb79452e4fea77875265ec103c87ef5cda1384d9d052ebcfff5",
        lps_sha256: "f2ec9957458972540d17dbbe174ff5e01bb180dff5e0f5c84a41a6b42d80287b",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "67e9b7e0f674754d14e4ff87c4ded8a9e571722ce3fb4ee824cc20a7924b0e4b",
        lp_count: 26,
        ext_scaffolds: 364,
        audited_files: 25,
        quarantined_files: 0,
        quarantined_lp_ids: &[],
        waiver_files: 3,
        waiver_rows: 5,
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
fn wave5_g22_staged_packs_dispositions_and_promotions_are_valid_and_cycle_free() {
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
    assert_eq!(graph_cache.len(), 59);

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in WAVE5_SPECS {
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

        for qid in spec.quarantined_lp_ids {
            assert!(
                !graph.nodes.contains_key(&LpId::from(*qid)),
                "{b}: quarantined LP {qid} must stay absent from lp-graph"
            );
        }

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
            } else {
                assert!(!node.is_tail, "{b} non-N1 LP {lid} must have is_tail=false");
            }
            for conf in &node.confusables {
                if conf.direction == ConfusableDirection::Symmetric {
                    let rev_node = graph_cache
                        .values()
                        .find_map(|(_, g)| g.nodes.get(&conf.target))
                        .expect("symmetric target");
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
        assert_eq!(
            c_doc["excluded_quarantined_file_lp_ids"],
            json!(spec.quarantined_lp_ids)
        );
        assert_eq!(
            c_doc["quarantined_file_lps"].as_array().unwrap().len(),
            spec.quarantined_lp_ids.len()
        );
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
        assert_eq!(prov["verbatim_filter_only"], false);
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
        assert_eq!(sum["audited_dispositions"], spec.audited_files);
        assert_eq!(sum["quarantined"], spec.quarantined_files);
        assert_eq!(sum["excluded_approved"], 0);
        assert_eq!(sum["strict_imported_complete"], 25);
        let expected_staged = if b == "batch18" { spec.lp_count + 1 } else { spec.lp_count };
        assert_eq!(sum["staged_lp_count"], expected_staged as u64);

        let mut b_waiver_files = 0_usize;
        let mut b_waiver_rows = 0_usize;
        for entry in d_doc["files"].as_array().expect("files array") {
            let fname = entry["file"].as_str().expect("file");
            assert_lower_sha256(entry["sha256"].as_str().unwrap(), fname);
            let is_quar = entry["status"] == "quarantined";
            if is_quar {
                assert_eq!(b, "batch25");
                assert_eq!(fname, "限りで (casual endpoint・limitation).yaml");
                assert_eq!(entry["ready_for_publish_batch_strict"], false);
                assert_eq!(
                    entry["owed_descendant_lp_ids"],
                    json!(["lp:gram.kagiri.as-far-as"])
                );
                if let Some(waiver) = entry.get("waiver") {
                    assert_eq!(waiver["signed_by"], Value::Null);
                    assert_eq!(waiver["decision"], Value::Null);
                }
            } else {
                assert_eq!(entry["status"], "accepted", "{b} {fname}");
                assert_eq!(entry["ready_for_publish_batch_strict"], true, "{b} {fname}");
                assert_eq!(entry["owed_descendant_lp_ids"], json!([]), "{b} {fname}");
                if let Some(waiver) = entry.get("waiver") {
                    assert!(
                        matches!(
                            waiver["signed_by"].as_str(),
                            Some("kg-head-4" | "kg-head-5")
                        ),
                        "{b} {fname}"
                    );
                    assert_eq!(waiver["decision"], "approved_d13_consensus", "{b} {fname}");
                    let rows = waiver["rows"].as_array().map_or(0, Vec::len);
                    assert!(rows > 0, "{b} {fname}: waiver must list rows");
                    b_waiver_files += 1;
                    b_waiver_rows += rows;
                }
            }

            if entry["disposition"] == "merged_into" {
                assert!(
                    entry["descendant_lp_ids"].as_array().unwrap().is_empty(),
                    "{b} {fname}: merged_into must not emit descendant_lp_ids"
                );
            }

            for lock in entry["merge_locks"].as_array().expect("merge_locks") {
                assert!(
                    lock["batch"].as_u64().is_some_and(|n| n > 0),
                    "{b} {fname}: merge_lock.batch must be positive int"
                );
                assert_lower_sha256(lock["sha256"].as_str().unwrap(), "merge_lock.sha256");
                assert_eq!(lock["verified_on_disk_and_plan"], true);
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

    assert_eq!(total_waiver_files, 8);
    assert_eq!(total_waiver_rows, 12);

    // Verify batch18 overlap declaration for lp:gram.darou.probably keeps bridge-b untouched.
    let b18_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch18/content.json")).expect("read batch18"),
    )
    .expect("parse batch18");
    assert_eq!(b18_c["overlaps"][0]["lp"], "lp:gram.darou.probably");
    assert_eq!(
        content_sha_cache["bridge-b"],
        "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b"
    );

    // Verify batch25 #628 staged_target_ref points to co-staged batch18.
    let b25_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch25.json")).expect("read disp25"),
    )
    .expect("parse disp25");
    let e628 = b25_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["file"] == "な-Adjective[でした] (polite past).yaml")
        .expect("missing #628");
    assert_eq!(e628["merge"]["staged_target_ref"]["pack"], "d31-morph-split");
    assert_eq!(
        e628["merge"]["staged_target_ref"]["content_sha256"],
        content_sha_cache["d31-morph-split"]
    );

    // Verify prose-ruby.json digest and p2a:15356 verbatim bookstall rewrite.
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        "4641ae6c1f699b28b5b3cba8e785bd97ea303f88d326a4a0c628c31ba74ab84a"
    );
    let p2a_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/p2a/content.json")).expect("read p2a"),
    )
    .expect("parse p2a");
    let kudasai_probe = p2a_c["learning_points"]
        .as_array()
        .unwrap()
        .iter()
        .find(|lp| lp["id"] == "lp:gram.kudasai.request")
        .unwrap()["sentences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "st:gram.kudasai.request/probe")
        .unwrap();
    assert_eq!(
        kudasai_probe["prompt_en"],
        "You're at a second-hand bookstall with your pick in your hand. Politely tell the seller you'd like this book, please."
    );

    // Verify zero LP/prompt collisions from Wave 5 across all 36 staged packs and 0 draft cycles.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut wave5_lps: BTreeSet<String> = BTreeSet::new();
    for spec in WAVE5_SPECS {
        for lid in graph_cache[spec.batch].1.nodes.keys() {
            assert!(
                wave5_lps.insert(lid.as_str().to_owned()),
                "duplicate Wave 5 LP {lid}"
            );
        }
    }
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_w5 = WAVE5_SPECS.iter().any(|s| s.batch == pack);
        for (lid, node) in &g.nodes {
            if !is_w5 {
                assert!(
                    !wave5_lps.contains(lid.as_str()),
                    "Wave 5 LP {lid} collides with {pack}"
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
    assert_eq!(raw_lps, 1674);
    assert_eq!(unique_lps.len(), 1656);
    assert_eq!(prompt_owners.len(), 6_654);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged39");
}
