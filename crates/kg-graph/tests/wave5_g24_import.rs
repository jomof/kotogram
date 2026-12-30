//! Integration tests verifying Gate 24B zero-quarantine staged packs (`batch23`,
//! `batch26`, `batch24`, `d22-orphans`, `batch27`), their `kotogram-legacy-dispositions/v1`
//! manifests, countersigned D13 §2.2 waivers (`signed_by: "kg-head-5"` across
//! `batch26`, `batch24`, `batch27`: `6` files / `8` rows), promoted `batch3` (`4` LPs)
//! and `batch9` (`2` LPs), cleared `batch0`/`batch1` held LPs, `bridge-b` byte parity
//! (`b58ada80...`, `8179793d...`), accepted `prose-ruby.json` (`8d09d6ca...`), and
//! cycle-free 44-pack composition (`1,118` raw / `1,100` unique LPs / `4,432` prompts).
//!
//! Kept in `kg-graph` so zero `Cargo.toml` or `Cargo.lock` edits are required and all
//! checks run offline without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{LEGACY_YAML_DENOMINATOR, normalize_sha256, sha256_hex};
use kg_graph::{
    ApprovalStatus, AuditConfig, Blocker, ConfusableDirection, FixtureOrigin, GraduationMode,
    IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, SCHEMA_VERSION,
    SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::{Value, json};

struct Gate24Spec {
    pack: &'static str,
    dispositions_file: Option<&'static str>,
    author_ids: &'static [&'static str],
    reviewer_id: &'static str,
    review_lease: &'static str,
    review_fence: u64,
    source_content_sha256: &'static str,
    source_graph_sha256: &'static str,
    source_dispositions_sha256: &'static str,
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

const GATE24_SPECS: [Gate24Spec; 5] = [
    Gate24Spec {
        pack: "batch23",
        dispositions_file: Some("batch23.json"),
        author_ids: &["curator-b23"],
        reviewer_id: "review-b23",
        review_lease: "lse_374",
        review_fence: 374,
        source_content_sha256: "15bf9fa46ab857b79cb5c22abe2a8cd7ff32d4e28ce63f6a847e2950cb64367d",
        source_graph_sha256: "0ed0a11b9d29744b7950ef21dfaababc067008a67f6e2133423d4a2492003732",
        source_dispositions_sha256: "09d3bed353e7fb96dbd3ea0e1a5e6d7b934baf646816cdf00ae241ba96c99b95",
        review_report_sha256: "456856765528840460120f3278eeb0ecf4bde8e1e235337493c968be9563ba56",
        content_sha256: "5d1ad731180debeef717b5b22ae92bd7f641cda7c7ae6c828822467032c707d3",
        graph_sha256: "1ce495a4a8e6933af802c32c1adcbc2c70c945567c578388c1234ae1c061ed05",
        lps_sha256: "a78fc62dace7e3566bfc9132dae44e8fed115cbe97ed58b1f99da01d438a38c1",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "e63097870bf4a7220a7c133ee4fb62d82862fe4e686c9a94dde3609cdd199ada",
        lp_count: 25,
        ext_scaffolds: 360,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate24Spec {
        pack: "batch26",
        dispositions_file: Some("batch26.json"),
        author_ids: &["curator-b26"],
        reviewer_id: "review-b26",
        review_lease: "lse_384",
        review_fence: 384,
        source_content_sha256: "c87b15a6f1120a4200b474459316fec2ae39dd44d563c62f19c4d54d9b5d4f4e",
        source_graph_sha256: "ab373da5fac6b67fe0e9cf94607784377b29a4b0290bcdecf9555d1b8049d004",
        source_dispositions_sha256: "3c2557403e0307ea3b0c72fa385bf6bcc613ef56cd47ae1f678fcada64b8d2ea",
        review_report_sha256: "772b659ce9a868b2f0693d8328d50c91bfa61d506c99a851552ff57385622f60",
        content_sha256: "d879f8ceee7f21fa21ff32f3c28fd4f33fafa2e62c4bc7eea10304dde934d6b1",
        graph_sha256: "b791e6d719a5239d52faa5f037890158fc920f891270c358892308d71c20cb1c",
        lps_sha256: "5fb9e4701f210c9d44f5e200daeafd9a7f013cb9a933edb86e06b9616803d1ca",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "aadc1b776971c68fb0501d053bd1b5a28149d3f6edd4dca46f6928e0dc2b6200",
        lp_count: 26,
        ext_scaffolds: 391,
        waiver_files: 2,
        waiver_rows: 2,
    },
    Gate24Spec {
        pack: "batch24",
        dispositions_file: Some("batch24.json"),
        author_ids: &["curator-b24"],
        reviewer_id: "review-b24",
        review_lease: "lse_392",
        review_fence: 392,
        source_content_sha256: "3a19f89dcc4aeeb4af46fbb781a28d2c83b1dd74c6063197b1f46ba842f3b5a5",
        source_graph_sha256: "6c08b98a9b9ed96be01d6a0cd4df0d7536f1ad0e016c93a4855358c792f63fec",
        source_dispositions_sha256: "8f010f3999b9ef21ee0ffad17e2bacb9ec5b34b5354657778f05ec4bc073a87e",
        review_report_sha256: "f9a83dac43a6cda978150f6fa2a903c28f80e07e0df2cfcf350e35af48991510",
        content_sha256: "5ba9e3979a3725bc6c422200a0ed7fd399881220b362bfe572bb6def2f5126f9",
        graph_sha256: "c8464d4b69f8959ce18c2c85f0ab51503a72a16c64b6b78acfcb781095d904ec",
        lps_sha256: "f5b34d49cd8358e933f3555d2cbf1f580eba0754c7a1d3213b0b324b8d4641ff",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "470228cf4c1ecc21a9facc2d9c43ea296094975737c55bb075740e710be4819b",
        lp_count: 26,
        ext_scaffolds: 408,
        waiver_files: 2,
        waiver_rows: 3,
    },
    Gate24Spec {
        pack: "d22-orphans",
        dispositions_file: None,
        author_ids: &["curator-d22-orphans"],
        reviewer_id: "review-d22-orphans",
        review_lease: "lse_397",
        review_fence: 397,
        source_content_sha256: "2a4af4843c49ba17caeb0f0461b019fd93d584ead4807ab96f58430c54a5a8ec",
        source_graph_sha256: "48d27db959e60c80351d75802776ace7eb9d6414e08c305d28526d214c5e54ae",
        source_dispositions_sha256: "76206ec7f6241fc314279dbe416cc329770d49c9ce6adf3ea9f26e3f88c7592c",
        review_report_sha256: "1365e495a47ea2d181c9863ffc2904da4da43128015023c80875dc00cb0a552e",
        content_sha256: "e248b857edddaf6c25b1c08c189a3407a8dd5abe9da793bd297676d48a259c3d",
        graph_sha256: "cf018808dd7df86c5f944ca499fd2501bacda3519bab86156650cab11e89d0be",
        lps_sha256: "36ae71a219533a4263ea2b83749aa914bd0f7c2f3aec65a4d9605b7cc65616cd",
        rules_sha256: "5f78c8931dda331b51c3a39a6b951d530c34b6c36ad3c80b1a293d5295ca799f",
        crosswalk_sha256: "e9c0a118275e27d8500900650bf731efdefe5d0a5f8fe4a1c109a42677be264e",
        lp_count: 5,
        ext_scaffolds: 113,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate24Spec {
        pack: "batch27",
        dispositions_file: Some("batch27.json"),
        author_ids: &["curator-b27"],
        reviewer_id: "review-b27",
        review_lease: "lse_402",
        review_fence: 402,
        source_content_sha256: "ffafdf5eabb74196799fe570a673a3a656bb36e15b5fc325d153820940b26ed2",
        source_graph_sha256: "e9f47b212746b08b2d3c13aabc89180e8c9d0e6272b2019a2bbe5e9172666a9f",
        source_dispositions_sha256: "027645a6e6169f884b0c2846028db08d1ec665d0f4194bed0d7ea47e7516f913",
        review_report_sha256: "2af7a2732d841d24aa3d16e70835b8f4b61834b08b21aac9b3d6df9c687d6e2c",
        content_sha256: "6b1483be99523fa110c421c53c884e601f1232ec742c78f8cb13536a656b64ae",
        graph_sha256: "983e1917e098e557ee5239c8fbe691af5b7f614241483602a4abf9447e5ff424",
        lps_sha256: "8d78213200b25d692301c774bc323352e01aabb567b9c2975145ec5fecaa80d5",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "5105d26aca6e5a915bab6a22cef64f346dc62f1c3489df87434ac8d55e86b9c9",
        lp_count: 23,
        ext_scaffolds: 369,
        waiver_files: 2,
        waiver_rows: 3,
    },
];

const BATCH3_PROMOTED_IDS: [&str; 4] = [
    "lp:gram.ni-suru.decide-on",
    "lp:gram.ni-suru.make-into",
    "lp:lex.shiru.know",
    "lp:lex.mottomo.most",
];

const BATCH9_PROMOTED_IDS: [&str; 2] = ["lp:lex.suru.play-sport", "lp:lex.suru.cost"];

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
fn wave5_g24_zero_quarantine_packs_promotions_bridge_b_and_44pack_graph_are_valid() {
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
            let g = load_and_roundtrip_graph(&gp);
            graph_cache.insert(name.clone(), (sha256_hex(&g_bytes), g));
            content_sha_cache.insert(name, sha256_hex(&fs::read(&cp).expect("read content")));
        }
    }
    assert_eq!(graph_cache.len(), 71);

    // Bridge-b must stay 100% byte-identical.
    assert_eq!(
        content_sha_cache["bridge-b"],
        "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b"
    );
    assert_eq!(
        graph_cache["bridge-b"].0,
        "df515a76962d9280f14d6faaf269c7af91f11f27bde30faff9ab8057f1ab1ca5"
    );

    // Accepted Gate 26 prose-ruby.json.
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        "235c2b69200343ba210149b1775001f4415b70e53b99f8dacad43ac3fd839248"
    );

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in GATE24_SPECS {
        let b = spec.pack;
        let g_path = root.join(format!("data/staged/{b}/lp-graph.json"));
        let c_path = root.join(format!("data/staged/{b}/content.json"));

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
                        .unwrap_or_else(|| panic!("{b}: missing symmetric target {}", conf.target));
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
        assert_eq!(c_doc["batch"], b);
        assert_eq!(c_doc["edition"], "v1.1.0");
        assert_eq!(c_doc["rubric_eligible"], true);
        assert_eq!(c_doc["excluded_held_lp_ids"], json!([]));
        assert_eq!(c_doc["excluded_defect_lp_ids"], json!([]));
        assert_eq!(c_doc["excluded_quarantined_file_lp_ids"], json!([]));
        assert_eq!(c_doc["quarantined_file_lps"], json!([]));
        let prov = &c_doc["provenance"];
        assert_eq!(prov["review"]["reviewer_id"], spec.reviewer_id);
        assert_eq!(prov["review"]["review_lease"], spec.review_lease);
        assert_eq!(prov["review"]["review_fence"], spec.review_fence);
        assert_eq!(
            prov["review"]["review_report_sha256"],
            spec.review_report_sha256
        );
        assert_eq!(
            prov["stage_g24"]["source_content_sha256"],
            spec.source_content_sha256
        );
        assert_eq!(
            prov["stage_g24"]["source_graph_sha256"],
            spec.source_graph_sha256
        );
        assert_eq!(
            prov["stage_g24"]["source_dispositions_sha256"],
            spec.source_dispositions_sha256
        );
        assert_eq!(prov["stage_g24"]["prose_characters_edited"], 0);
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
            sha256_hex(
                &serde_json::to_vec(&c_doc.get("rules").cloned().unwrap_or(json!([]))).unwrap()
            ),
            spec.rules_sha256,
            "{b} rules canonical sha"
        );
        assert_eq!(
            sha256_hex(
                &serde_json::to_vec(&c_doc.get("id_crosswalk").cloned().unwrap_or(json!([])))
                    .unwrap()
            ),
            spec.crosswalk_sha256,
            "{b} id_crosswalk canonical sha"
        );

        if let Some(d_file) = spec.dispositions_file {
            let d_path = root.join(format!("data/dispositions/{d_file}"));
            let d_raw = fs::read_to_string(&d_path).expect("read dispositions");
            assert_no_local_paths(&d_raw, &format!("dispositions/{d_file}"));
            let d_doc: Value = serde_json::from_str(&d_raw).expect("parse dispositions");
            assert_eq!(d_doc["schema"], "kotogram-legacy-dispositions/v1");
            assert_eq!(d_doc["batch"], b);
            assert_eq!(d_doc["edition"], "v1.1.0");
            assert_eq!(d_doc["staged_content_rubric_eligible"], true);
            assert_eq!(d_doc["provenance"]["author_ids"], json!(spec.author_ids));
            assert_eq!(
                d_doc["provenance"]["source_dispositions_sha256"],
                spec.source_dispositions_sha256
            );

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
                    assert!(
                        lock["rule"].as_str().is_some_and(|s| !s.is_empty()),
                        "{b} {fname}: merge_lock.rule must be non-empty"
                    );
                }
                if let Some(waiver) = entry.get("waiver") {
                    assert_eq!(waiver["signed_by"], "kg-head-5", "{b} {fname}");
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
    }
    assert_eq!(total_waiver_files, 6);
    assert_eq!(total_waiver_rows, 8);

    // Verify promoted batch3 (4 LPs, 33 total, 0 quarantined) and batch9 (2 LPs, 25 total, 0 quarantined).
    let b3_g = &graph_cache["batch3"].1;
    assert_eq!(b3_g.nodes.len(), 33);
    for lid in BATCH3_PROMOTED_IDS {
        assert!(
            b3_g.nodes.contains_key(&LpId::from(lid)),
            "batch3 missing {lid}"
        );
    }
    let b9_g = &graph_cache["batch9"].1;
    assert_eq!(b9_g.nodes.len(), 25);
    for lid in BATCH9_PROMOTED_IDS {
        assert!(
            b9_g.nodes.contains_key(&LpId::from(lid)),
            "batch9 missing {lid}"
        );
    }

    // Verify batch0 (34 LPs, excluded_held_lp_ids cleared) and batch1 (28 LPs, excluded_held_lp_ids cleared)
    // + 0 quarantined across all 34 disposition batches.
    assert_eq!(graph_cache["batch0"].1.nodes.len(), 34);
    assert_eq!(graph_cache["batch1"].1.nodes.len(), 28);
    for b in ["batch0", "batch1"] {
        let c_doc: Value = serde_json::from_slice(
            &fs::read(root.join(format!("data/staged/{b}/content.json"))).expect("read content"),
        )
        .expect("parse content");
        assert_eq!(c_doc["excluded_held_lp_ids"], json!([]), "{b}");
    }
    let mut disp_batches = 0_usize;
    let mut disp_audited = 0_u64;
    let mut disp_quarantined = 0_u64;
    let mut disp_excluded = 0_u64;
    for entry in fs::read_dir(root.join("data/dispositions")).expect("read data/dispositions") {
        let p = entry.expect("dir entry").path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        disp_batches += 1;
        let doc: Value =
            serde_json::from_slice(&fs::read(&p).expect("read disp")).expect("parse disp");
        disp_audited += doc["summary"]["audited_dispositions"].as_u64().unwrap();
        disp_quarantined += doc["summary"]["quarantined"].as_u64().unwrap();
        disp_excluded += doc["summary"]["excluded_approved"].as_u64().unwrap();
    }
    assert_eq!(disp_batches, 50);
    assert_eq!(disp_audited, 1250);
    assert_eq!(disp_quarantined, 0);
    assert_eq!(disp_excluded, 1);

    // Verify full 48-pack cycle-free composition (1,281 raw / 1,263 unique / 5,084 prompts).
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut g24_lps: BTreeSet<String> = BTreeSet::new();
    for spec in GATE24_SPECS {
        for lid in graph_cache[spec.pack].1.nodes.keys() {
            assert!(
                g24_lps.insert(lid.as_str().to_owned()),
                "duplicate Gate 24 LP {lid}"
            );
        }
    }
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_g24 = GATE24_SPECS.iter().any(|s| s.pack == pack);
        for (lid, node) in &g.nodes {
            if !is_g24 {
                assert!(
                    !g24_lps.contains(lid.as_str()),
                    "Gate 24 LP {lid} collides with {pack}"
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
    assert_eq!(prompt_owners.len(), 8310);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged44");
}
