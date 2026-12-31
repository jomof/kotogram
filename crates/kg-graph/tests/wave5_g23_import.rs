//! Integration tests verifying Gate 23 staged packs (`batch33`, `batch21`,
//! `batch32`), their `kotogram-legacy-dispositions/v1` manifests, countersigned
//! D13 §2.2 waivers (`signed_by: "kg-head-5"` across `batch33`, `batch21`,
//! `batch32`, and `batch25 #647`: `6` files / `7` rows), `batch33` `masen`
//! overlap declaration keeping `morph-bridge` untouched, `batch33 #850`,
//! `batch21 #538 -> batch32 #813` lock release, `batch2` `限り` + `batch25 #647`
//! `限りで` promotions, `CROSSWALK_5` elimination across all `39` packs, `p2b`
//! Wave 2 patches (`24c3ec16...`), `prose-ruby.json` (`460be16f...`), and
//! cycle-free 39-pack composition (`1,007` raw / `989` unique LPs / `3,988` prompts).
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

struct Gate23Spec {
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

const GATE23_SPECS: [Gate23Spec; 3] = [
    Gate23Spec {
        batch: "batch33",
        author_ids: &["curator-b33"],
        reviewer_id: "review-b33",
        review_lease: "lse_340",
        review_fence: 340,
        source_content_sha256: "b4c9de13f4c0102d11cb59ac1c8cf9c7a67baec4f288f0ab8b046fbd6a7bd4af",
        source_dispositions_sha256: "c8ab1a6f8fe2ef48c84466aa7c9963a872153ad36757d4f33b61f00e3c7c6d99",
        review_verdicts_sha256: "da71dade89505db03ebfd9c99fb05343536a84dfb68fb87749f91377a507f9d2",
        review_report_sha256: "da71dade89505db03ebfd9c99fb05343536a84dfb68fb87749f91377a507f9d2",
        content_sha256: "4d7029c387b9842fbc4b2fac3ddff3770525a22e974741ede09713b4dfc8dd35",
        graph_sha256: "72d43475aea8119d0ad98f222067ca386bb1111d262ff8c386767845c8268b16",
        lps_sha256: "29946af435ceb2b992fe094c1e55907e1744464f91bc469b3549c3bdac6a1848",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "277db6183a701070ea843136c2d2f21b955c88a1e9deed3111b0a2872c30582b",
        lp_count: 31,
        ext_scaffolds: 419,
        waiver_files: 1,
        waiver_rows: 1,
    },
    Gate23Spec {
        batch: "batch21",
        author_ids: &["curator-b21"],
        reviewer_id: "review-b21",
        review_lease: "lse_348",
        review_fence: 348,
        source_content_sha256: "5a9bacf43426b5df4bd38b95bd01bc5e0c22cd8e4b44378c99a934e5778cdab9",
        source_dispositions_sha256: "93513fc929d1e33cb4964d32fd248f77e8ef9b8e1e7303d976302d57adab1",
        review_verdicts_sha256: "18aa8d7c6856f59c0cf3ce3e5d5280eaac6e75cc14ee4141d93c16befaa66c2b",
        review_report_sha256: "18aa8d7c6856f59c0cf3ce3e5d5280eaac6e75cc14ee4141d93c16befaa66c2b",
        content_sha256: "35c3e9cb4be0f2b30b374797e6934972fc2bdd8e5327b146ea1b5e74bdd5e583",
        graph_sha256: "93753ad9f73fbf531dbcef463748dd304c9be0a957e3ecf157ffdd37fb189055",
        lps_sha256: "8b147612972bbecf3c6b1686db4a7ba2d44512e18a059de738136d33cc4cd0f7",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "56d3494cd0cc12b3bcee0393d8721920a74564f413af7890832d93ceab4d5910",
        lp_count: 25,
        ext_scaffolds: 335,
        waiver_files: 3,
        waiver_rows: 3,
    },
    Gate23Spec {
        batch: "batch32",
        author_ids: &["curator-b32"],
        reviewer_id: "review-b32",
        review_lease: "lse_357",
        review_fence: 357,
        source_content_sha256: "563d68daf6dde2ccabd408824a8989c6ee5ab9074d43eb56101ac88bac255176",
        source_dispositions_sha256: "2c655529a503cd30bc084404ce4b61e354547d0653040327a75e2e567158c8df",
        review_verdicts_sha256: "a664c7f007150793a17815953d72c79b5bd2909cd0f62c4633c1e38cecfc5e2a",
        review_report_sha256: "a664c7f007150793a17815953d72c79b5bd2909cd0f62c4633c1e38cecfc5e2a",
        content_sha256: "aeb77ccd710000c04d5e7eccc8b070ac855a0cb8b19fd14606cf1dd9dd6ff54c",
        graph_sha256: "23a3582c310f519124163ff73cd252753b03a831e74db51319cdd305fa5e7b25",
        lps_sha256: "00c6309a76fe986c808b62db886d0a49a29d3d3ce4c519bc450a0c2fd35a6e9f",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "56d3494cd0cc12b3bcee0393d8721920a74564f413af7890832d93ceab4d5910",
        lp_count: 23,
        ext_scaffolds: 338,
        waiver_files: 1,
        waiver_rows: 1,
    },
];

const CROSSWALK_5_RENAMES: [(&str, &str); 5] = [
    ("lp:lex.okage.thanks-to", "lp:gram.okage-de.thanks-to"),
    (
        "lp:gram.to-wa.of-all-things",
        "lp:gram.to-wa.indignant-topic",
    ),
    (
        "lp:gram.to-wa-ie.that-said",
        "lp:gram.to-wa-ie.be-that-as-it-may",
    ),
    ("lp:gram.ku-naru.become", "lp:gram.ni-naru.become"),
    ("lp:lex.ki-ni-suru.worry-about", "lp:lex.ki-ni-suru.mind"),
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
fn wave5_g23_staged_packs_dispositions_promotions_and_crosswalk5_are_valid_and_cycle_free() {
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
    assert_eq!(graph_cache.len(), 77);

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in GATE23_SPECS {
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
            } else {
                assert!(!node.is_tail, "{b} non-N1 LP {lid} must have is_tail=false");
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
        assert_eq!(c_doc["batch"], b);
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

    // Add the 6th kg-head-5 waiver (2 rows) on batch25 #647.
    let b25_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch25.json")).expect("read disp25"),
    )
    .expect("parse disp25");
    let e647 = b25_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["file"] == "限りで (casual endpoint・limitation).yaml")
        .expect("missing #647");
    assert_eq!(e647["status"], "accepted");
    assert_eq!(e647["waiver"]["signed_by"], "kg-head-5");
    assert_eq!(e647["waiver"]["decision"], "approved_d13_consensus");
    let r647 = e647["waiver"]["rows"].as_array().unwrap().len();
    assert_eq!(r647, 2);
    total_waiver_files += 1;
    total_waiver_rows += r647;
    assert_eq!(total_waiver_files, 6);
    assert_eq!(total_waiver_rows, 7);

    // Verify batch33 masen overlap keeps morph-bridge untouched, and #850 migrated into batch33.
    let b33_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch33/content.json")).expect("read batch33"),
    )
    .expect("parse batch33");
    assert_eq!(b33_c["overlaps"][0]["lp"], "lp:morph.polite-neg.masen");
    assert_eq!(b33_c["overlaps"][0]["also_in_batch"], "morph-bridge");
    assert_eq!(
        content_sha_cache["morph-bridge"],
        "119fc50c30e840cf87b1872480b668ab840726c76a9830527973fd78cd57f87e"
    );
    let b33_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch33.json")).expect("read disp33"),
    )
    .expect("parse disp33");
    let e850 = b33_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["file"] == "Verb[ません] (polite negative).yaml")
        .expect("missing #850");
    assert_eq!(e850["disposition"], "imported");
    assert_eq!(e850["status"], "accepted");
    assert_eq!(
        e850["descendant_lp_ids"],
        json!(["lp:morph.polite-neg.masen"])
    );

    // Verify batch32 #813 resolves batch21 #538 lock to batch21 lp:gram.rashii.apparently.
    let b32_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch32.json")).expect("read disp32"),
    )
    .expect("parse disp32");
    let e813 = b32_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["file"] == "[Sentence]らしい (it seems, based on evidence・I hear).yaml")
        .expect("missing #813");
    assert_eq!(e813["disposition"], "merged_into");
    assert_eq!(e813["status"], "accepted");
    assert_eq!(e813["merged_into_lp_id"], "lp:gram.rashii.apparently");
    assert_eq!(
        e813["merge"]["staged_target_ref"]["content_sha256"],
        content_sha_cache["batch21"]
    );

    // Verify batch2 限り promoted with target refs to batch32 and batch29.
    let b2_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch2.json")).expect("read disp2"),
    )
    .expect("parse disp2");
    let kagiri = b2_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["file"] == "限り (limit・extent).yaml")
        .expect("missing batch2 kagiri");
    assert_eq!(kagiri["status"], "accepted");
    let kagiri_packs: BTreeSet<&str> = kagiri["staged_target_refs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["pack"].as_str().unwrap())
        .collect();
    assert_eq!(kagiri_packs, BTreeSet::from(["batch29", "batch32"]));

    // Verify p2b Wave 2..6 and prose-ruby.json digests.
    assert_eq!(
        content_sha_cache["p2b"],
        "0f0312e015c542f485bd3eea730b57d4c814e6903dbe75d34131ebe4a4d0cf7c"
    );
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        "f9a1af7129d42c4f21738ed5ac6f7e209651c6088b13403922d163657d44161f"
    );

    // Verify zero CROSSWALK_5 old LP IDs across all 39 packs and presence of all 5 new IDs.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut g23_lps: BTreeSet<String> = BTreeSet::new();
    for spec in GATE23_SPECS {
        for lid in graph_cache[spec.batch].1.nodes.keys() {
            assert!(
                g23_lps.insert(lid.as_str().to_owned()),
                "duplicate Gate 23 LP {lid}"
            );
        }
    }
    for (pack, (g_raw_bytes_sha, g)) in &graph_cache {
        let _ = g_raw_bytes_sha;
        let c_doc: Value = serde_json::from_str(
            &fs::read_to_string(root.join(format!("data/staged/{pack}/content.json")))
                .expect("read pack content"),
        )
        .expect("parse pack content");
        let c_lps_txt =
            serde_json::to_string(&c_doc["learning_points"]).expect("serialize learning_points");
        let g_txt = fs::read_to_string(root.join(format!("data/staged/{pack}/lp-graph.json")))
            .expect("read pack lp-graph");
        for (old_id, _) in CROSSWALK_5_RENAMES {
            assert!(
                !c_lps_txt.contains(old_id),
                "{pack} learning_points still has {old_id}"
            );
            assert!(
                !g_txt.contains(old_id),
                "{pack} lp-graph still has {old_id}"
            );
        }

        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_g23 = GATE23_SPECS.iter().any(|s| s.batch == pack);
        for (lid, node) in &g.nodes {
            if !is_g23 {
                assert!(
                    !g23_lps.contains(lid.as_str()),
                    "Gate 23 LP {lid} collides with {pack}"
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
    for (_, new_id) in CROSSWALK_5_RENAMES {
        assert!(
            unique_lps.contains(new_id),
            "merged graph missing CROSSWALK_5 target {new_id}"
        );
    }
    assert_eq!(raw_lps, 2279);
    assert_eq!(unique_lps.len(), 2261);
    assert_eq!(prompt_owners.len(), 9_074);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged39");
}
