//! Integration tests verifying all six Wave 2 staged packs (`batch10`, `batch11`,
//! `batch22`, `batch29`, `batch38`, `batch46`) and their `kotogram-legacy-dispositions/v1`
//! manifests, verbatim canonical SHA-256 integrity, countersigned D13 §2.2 waivers,
//! `staged_target_refs` resolution, and cycle-free 25-pack composition.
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

struct Wave2Spec {
    batch: &'static str,
    author_ids: [&'static str; 2],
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

const WAVE2_SPECS: [Wave2Spec; 6] = [
    Wave2Spec {
        batch: "batch10",
        author_ids: ["curator-b10-next", "curator-b10-fix"],
        reviewer_id: "review-b10-fix",
        review_lease: "lse_246",
        review_fence: 246,
        source_content_sha256: "f2368e55ff155978311d0a2e4a3635d2db56420a62ce8ab8c0cea163a4b49dab",
        source_dispositions_sha256: "1b6a1abf97b41000279f94737c25f04c5de79be50b940065d8822a4e69860acf",
        review_verdicts_sha256: "27f5eb07a8597eef1e1233a0f3701356111913bf22e1ebbc6e1cf76428fa7dc6",
        review_report_sha256: "a415c8de46f5966657cdfc14424cf7cefec98c0c2c9d75342e3e9693f7508e93",
        content_sha256: "41b634a0997e4e840d1fe715091a5191bc774135d023d3623e9c776af6daa37e",
        graph_sha256: "a5816815f882bc50c40b84c128b1c734225c4b3bc5d0eea4b54754ef68f63a15",
        lps_sha256: "3f7a18dfcde6a0a342d5c2d64a64ebed8d2e5a67b5211aa7809aa1edfa5d33f8",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 35,
        ext_scaffolds: 469,
        waiver_files: 9,
        waiver_rows: 18,
    },
    Wave2Spec {
        batch: "batch11",
        author_ids: ["curator-b11", "curator-b11-fix"],
        reviewer_id: "review-b11-fix",
        review_lease: "lse_239",
        review_fence: 239,
        source_content_sha256: "fa47c67e953671e705682f4a3cdb10fc220e2c9637ace94737f7a92a9841ac60",
        source_dispositions_sha256: "9a3836d9e4dbc79479ac347971983f986a648085cf432859e0484460c94866c6",
        review_verdicts_sha256: "dd5ddda7985178bbd81aca37decb9dd95b6b3b5d930313da92874933d46e38aa",
        review_report_sha256: "26ac17e4587f58865d4008be7aab9e3f3bc91e12b9d99f6b665da54179a35798",
        content_sha256: "ab5ed334d9ef3658df0a8a7dbb1606782334986b3169c3ce2c91e1ba678e2055",
        graph_sha256: "aaab1cf1c0dfec4990ed292c18bb926245b68959f64ecc2984e76926a2fd196f",
        lps_sha256: "cf9d5666910b20076f0b5492ac215b9058ce2e2efd5ab8c5da594d4a637b95ec",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 26,
        ext_scaffolds: 443,
        waiver_files: 1,
        waiver_rows: 1,
    },
    Wave2Spec {
        batch: "batch22",
        author_ids: ["curator-b22", "curator-b22-fix"],
        reviewer_id: "review-b22-fix",
        review_lease: "lse_233",
        review_fence: 233,
        source_content_sha256: "0565aa7ab5d357feaea06d65433897f441e5f318c57a464b2f0df1afaf2124e8",
        source_dispositions_sha256: "b083e554e7dc6906e4bbdf68ba97abaebce6f428023ae5256b6456bf48e17040",
        review_verdicts_sha256: "7a1ba7d81e017a0542430b29c78710454aac545e9de284872d77b981d0e705f6",
        review_report_sha256: "f8fc32c20736bdb012dacce43ea228d2af54e9fe1ccf81b50d9942bb65a5ff88",
        content_sha256: "d00b8f9835a145bbb2983bdf6081280128dc8e68ad1c6470e2345ecd10709323",
        graph_sha256: "f085b31433156c077e04d7900421d1806db0643074c0c423b0dce6bb27a48635",
        lps_sha256: "9d02a7eb93297e1928a50488950021ef5f0408418f4d549f43169a0332a5cbd4",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 28,
        ext_scaffolds: 457,
        waiver_files: 7,
        waiver_rows: 8,
    },
    Wave2Spec {
        batch: "batch29",
        author_ids: ["curator-b29", "curator-b29-fix"],
        reviewer_id: "review-b29-fix",
        review_lease: "lse_243",
        review_fence: 243,
        source_content_sha256: "c968382ed82314896e0ff2b5ff094526a835747a47416ca01233b5717efb4f76",
        source_dispositions_sha256: "8dad059af57b8853c6d751dee665264c3c8f9e69f6b592ef310a6c423c8f29d9",
        review_verdicts_sha256: "f33b8e14df87e951c3f974f4dcd09ccf7eb610454645611495a182ec3ccd5c0e",
        review_report_sha256: "379ba3ad66cf68506b9aaa07c41066b6bff57c339ded5cf8802f2783e1cd92e1",
        content_sha256: "7ce8e1a894f3c1d2db3ebbdacaa67f2d1e957598ef6913e942e1f53ebd32c158",
        graph_sha256: "4ad31d4a39aeeb3bc769790e2e27fe6166f9a03ec183fcd8485c307c9ee35499",
        lps_sha256: "8df4c6836aed1cc40e8292712311753685638d9b1ad4ee438e1fbcd8bdde9950",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 29,
        ext_scaffolds: 408,
        waiver_files: 1,
        waiver_rows: 1,
    },
    Wave2Spec {
        batch: "batch38",
        author_ids: ["curator-b38", "curator-b38-fix"],
        reviewer_id: "review-b38-fix",
        review_lease: "lse_244",
        review_fence: 244,
        source_content_sha256: "e957d563ccb6fa70bacb49d71f58085e725d218b91b9dfe9341f1aefa70b773c",
        source_dispositions_sha256: "e14a7f6094964a620a7dd81a92670a4e0a17288927db3a4521f9470fc05ef276",
        review_verdicts_sha256: "64b6f9c81d3ac6a0f4d77e8e123f27dfffaf0061e9077e25c0bdf01183d9c64b",
        review_report_sha256: "a389ef6636f79f133d5a510f710a4195cebab8d07442eda51633ee18bd5921b8",
        content_sha256: "8a827ccc431fc99943bfa8b368b7d02bf78674c1e61fe45c52451230271a64c8",
        graph_sha256: "d9236f1263d8e547e5b86aa6484407fe8f5045e6590ad55d733e0db619593f55",
        lps_sha256: "1a06f83e80d579b47131c06b25f6e844f83e5695debb3fd1f3308baee1333e76",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 33,
        ext_scaffolds: 482,
        waiver_files: 4,
        waiver_rows: 8,
    },
    Wave2Spec {
        batch: "batch46",
        author_ids: ["curator-b46", "curator-b46-fix"],
        reviewer_id: "review-b46-fix",
        review_lease: "lse_248",
        review_fence: 248,
        source_content_sha256: "8b62be5a8c66a6ff1cb0fc95c95e419738f75bb7362ba2e8ee1eade0905131da",
        source_dispositions_sha256: "dbd56533fd94afd45808d59e7d4c4c646425bb64960a1bd895eae0c1e2fd62ac",
        review_verdicts_sha256: "87e463c3a2bb00e697941e0df404fafab4f12a86a5d4da04ad00202eeca0d25d",
        review_report_sha256: "d05e96753e2d5b4e2b97a43b4e076c2daeab7e18d4d2dd58bb5036626b443b25",
        content_sha256: "4b24e9c69fd811be11ec2eab8b223e80bcd769261b4d886add5b7bdd62d78ff6",
        graph_sha256: "6d14f2fb1d09071ca25bff0c808948bc955f56eb15ccff5e2b3317af2cc09dd2",
        lps_sha256: "9a56cf19b2d452ce870300424958f1de5f62a7e35c293b2c638f365cce3dd830",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e818ce5fa579b36a7c783ff8d5a9d6382ff3766be573f0e5343a2d846eea6e39",
        lp_count: 31,
        ext_scaffolds: 395,
        waiver_files: 2,
        waiver_rows: 2,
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
fn wave2_staged_packs_and_dispositions_are_valid_verbatim_and_countersigned() {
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

    for spec in WAVE2_SPECS {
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
        assert_eq!(
            prov["verbatim_filter_only"],
            !matches!(b, "batch38" | "batch46")
        );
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

    assert_eq!(total_waiver_files, 24);
    assert_eq!(total_waiver_rows, 38);

    // Verify batch9 D13 §2.5 rename eliminated lp:gram.sai.on-the-occasion from learning_points.
    let b9_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch9/content.json")).expect("read batch9"),
    )
    .expect("parse batch9");
    let b9_lps_str = serde_json::to_string(&b9_doc["learning_points"]).unwrap();
    assert!(!b9_lps_str.contains("lp:gram.sai.on-the-occasion"));
    assert!(b9_lps_str.contains("lp:gram.sai-ni.when-formal"));

    // Verify batch46 D13 §2.5 rename eliminated lp:gram.tabi-ni.each-time.
    let b46_c_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch46/content.json"))
            .expect("read batch46 content"),
    )
    .expect("parse batch46 content");
    let b46_lps_str = serde_json::to_string(&b46_c_doc["learning_points"]).unwrap();
    assert!(!b46_lps_str.contains("lp:gram.tabi-ni.each-time"));
    assert!(b46_lps_str.contains("lp:gram.tabi-ni.every-time"));

    // Verify batch46 #1152 の中で promoted against co-staged batch38.
    let b46_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch46.json")).expect("read batch46"),
    )
    .expect("parse batch46");
    let naka = b46_doc["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["file"] == "の中で (in, among, within).yaml")
        .expect("の中で entry");
    assert_eq!(naka["status"], "accepted");
    assert_eq!(naka["merged_into_lp_id"], "lp:gram.no-naka-de.within");
    assert_eq!(
        naka["merged_into_graph_ref"],
        "data/staged/batch38/lp-graph.json"
    );

    // Verify zero LP/prompt collisions from Wave 2 across all 25 staged packs and 0 draft cycles.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut wave2_lps: BTreeSet<String> = BTreeSet::new();
    for spec in WAVE2_SPECS {
        for lid in graph_cache[spec.batch].1.nodes.keys() {
            assert!(
                wave2_lps.insert(lid.as_str().to_owned()),
                "duplicate Wave 2 LP {lid}"
            );
        }
    }
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_w2 = WAVE2_SPECS.iter().any(|s| s.batch == pack);
        for (lid, node) in &g.nodes {
            if !is_w2 {
                assert!(
                    !wave2_lps.contains(lid.as_str()),
                    "Wave 2 LP {lid} collides with {pack}"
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
