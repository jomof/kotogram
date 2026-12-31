//! Integration tests verifying all four Wave 4 staged packs (`batch12`, `batch13`,
//! `batch14`, `batch15`) and their `kotogram-legacy-dispositions/v1` manifests,
//! verbatim canonical SHA-256 integrity, countersigned D13 §2.2 waivers (`signed_by:
//! "kg-head-4"`), `batch14` `NB-1` `de-aru` overlap declaration (keeping `bridge-b`
//! untouched) and `NB-2` `#352`/`#368` normalization, `staged_target_refs` resolution,
//! and cycle-free 33-pack composition.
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

struct Wave4Spec {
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

const WAVE4_SPECS: [Wave4Spec; 4] = [
    Wave4Spec {
        batch: "batch12",
        author_ids: &["curator-b12"],
        reviewer_id: "review-b12",
        review_lease: "lse_317",
        review_fence: 317,
        source_content_sha256: "60d229a4f103dbcc4f2d52c1697ee0c4025c30e71b83996f337b3ab6fe6c17a3",
        source_dispositions_sha256: "480ed259227675b532288e2155df5b02ad479696dd613306a3eff5dd22bee714",
        review_verdicts_sha256: "df01267580ca62ae73ae1361c63d4a73c3a3ded2460f2d74ab45bdc70165adef",
        review_report_sha256: "df01267580ca62ae73ae1361c63d4a73c3a3ded2460f2d74ab45bdc70165adef",
        content_sha256: "df8e91ffaa046edd5e7af4399147b826180c9f92014c1ac1c021cf312702734c",
        graph_sha256: "13ad466cefc13b23ca0ed2ed611694acef1095d2c2675d3c8c79093d20bf821d",
        lps_sha256: "8e0cd6010ac3c64150bb3dafadf30aed9268c0f388db2a12f9968eb6129acf55",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "262f752f1598b732bbaff0294c75dc10875640d5229d339af457bc13cc61004b",
        lp_count: 26,
        ext_scaffolds: 383,
        waiver_files: 3,
        waiver_rows: 3,
    },
    Wave4Spec {
        batch: "batch13",
        author_ids: &["curator-b13"],
        reviewer_id: "review-b13",
        review_lease: "lse_313",
        review_fence: 313,
        source_content_sha256: "d0c4d2e5b004b586ecd63ffe238a69d32133ac170695779d9fb5f36d705513a2",
        source_dispositions_sha256: "f6de4213b29ee6c946bfc29d4a286ec69e9a91760deafad6de071bf115a0b667",
        review_verdicts_sha256: "94d289e150edd4d89473e6b07591d4a058769d9e65bab97eed9bd449ab51130e",
        review_report_sha256: "94d289e150edd4d89473e6b07591d4a058769d9e65bab97eed9bd449ab51130e",
        content_sha256: "6c91d1a468698298883a2e93c881874c60fe9e39e474dcbd70fca04222a74a60",
        graph_sha256: "85b87b20738f2dc041fb963206eb1697663ea7b43bfc9daf258933d47d986400",
        lps_sha256: "575d29959ef16a93ccca07efa94dafde68b767302c1b28f82898b1c7a4232c99",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "0b2062ce79faba886cd208dafa930cd7557141f9d0456919c9e0cf5c401728ab",
        lp_count: 31,
        ext_scaffolds: 436,
        waiver_files: 3,
        waiver_rows: 9,
    },
    Wave4Spec {
        batch: "batch14",
        author_ids: &["curator-b14"],
        reviewer_id: "review-b14",
        review_lease: "lse_315",
        review_fence: 315,
        source_content_sha256: "5593cc78c945d712aa7a510c9708e40ef70f0ac78d766dd032b2f2a8fd2da6dc",
        source_dispositions_sha256: "75c4e788573666a5a58a97a091d5d6006b1dc2310910ba64d1133a5c5da94d07",
        review_verdicts_sha256: "a5211c20d9d6838f281674fed802bde380cab5ebc90c15fc18631a31a2a10986",
        review_report_sha256: "a5211c20d9d6838f281674fed802bde380cab5ebc90c15fc18631a31a2a10986",
        content_sha256: "5abf3df15c704daf1b70d27211e5ab4778acd752b965eeb69b08cf917d942ec7",
        graph_sha256: "cd9ade8e42e2e1b2af348808b33e9ebb8fdcacc32d87052295339b98e3bcf887",
        lps_sha256: "888b47bb015e7c1c5b87864c55b0560a913c316f052928b8a99c0e024f0af325",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "77c1191a5289f98600d75a1de821f50a49e6bc10fe3834611c12377cb67180b9",
        lp_count: 29,
        ext_scaffolds: 417,
        waiver_files: 2,
        waiver_rows: 4,
    },
    Wave4Spec {
        batch: "batch15",
        author_ids: &["curator-b15"],
        reviewer_id: "review-b15",
        review_lease: "lse_320",
        review_fence: 320,
        source_content_sha256: "d65a571f261485dd5dd786e583882e8d90f14af8ff148f09a07e7b6c24d19dd3",
        source_dispositions_sha256: "2cf67127057f430b394a9e251bba62d537f43b46192539b2320c6b4b9580e637",
        review_verdicts_sha256: "4ef7d1dc0ebc86dfce01b914ef8768de6db5a916a8f0492de40c925f60dc6e4b",
        review_report_sha256: "4ef7d1dc0ebc86dfce01b914ef8768de6db5a916a8f0492de40c925f60dc6e4b",
        content_sha256: "036ffc21066dc8a5f9b483d60d2fe6ea0e622ff29fdd44a991ee2f2a3b9e6fd1",
        graph_sha256: "9eda0fdec2711dfb2c9630e54549a0014e7ac473b239f9af2439b6d71d93c337",
        lps_sha256: "c4392b4b00df14fafac8ab024931d2437cc9be20310abafb963d68a520d4bc56",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "67e9b7e0f674754d14e4ff87c4ded8a9e571722ce3fb4ee824cc20a7924b0e4b",
        lp_count: 36,
        ext_scaffolds: 461,
        waiver_files: 3,
        waiver_rows: 4,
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
fn wave4_staged_packs_and_dispositions_are_valid_verbatim_and_countersigned() {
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
    assert_eq!(graph_cache.len(), 81);

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in WAVE4_SPECS {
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
        assert_eq!(prov["verbatim_filter_only"], b == "batch12");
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
        let expected_staged = if b == "batch15" { spec.lp_count + 1 } else { spec.lp_count };
        assert_eq!(sum["staged_lp_count"], expected_staged as u64);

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
                assert_eq!(waiver["signed_by"], "kg-head-4", "{b} {fname}");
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

    assert_eq!(total_waiver_files, 11);
    assert_eq!(total_waiver_rows, 20);

    // Verify batch14 NB-1 (de-aru overlap declaration keeping bridge-b untouched) & NB-2 (#352/#368).
    let b14_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch14/content.json")).expect("read batch14"),
    )
    .expect("parse batch14");
    assert_eq!(
        b14_c["overlaps"][0]["lp"],
        "lp:reg.copula-de-aru.formal-written"
    );
    let b14_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch14.json")).expect("read disp14"),
    )
    .expect("parse disp14");
    for fname in [
        "Verb[たい] (desiderative).yaml",
        "生かす (to keep alive・to make good use of).yaml",
    ] {
        let entry = b14_d["files"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["file"] == fname)
            .unwrap_or_else(|| panic!("missing {fname}"));
        assert_eq!(entry["disposition"], "imported", "{fname}");
        assert_eq!(entry["descendant_lp_ids"].as_array().unwrap().len(), 1);
        assert!(
            !entry["other_lps_covering_part"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }

    // Verify zero LP/prompt collisions from Wave 4 across all 33 staged packs and 0 draft cycles.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut wave4_lps: BTreeSet<String> = BTreeSet::new();
    for spec in WAVE4_SPECS {
        for lid in graph_cache[spec.batch].1.nodes.keys() {
            assert!(
                wave4_lps.insert(lid.as_str().to_owned()),
                "duplicate Wave 4 LP {lid}"
            );
        }
    }
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_w4 = WAVE4_SPECS.iter().any(|s| s.batch == pack);
        for (lid, node) in &g.nodes {
            if !is_w4 {
                assert!(
                    !wave4_lps.contains(lid.as_str()),
                    "Wave 4 LP {lid} collides with {pack}"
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
    assert_eq!(raw_lps, 2448);
    assert_eq!(unique_lps.len(), 2430);
    assert_eq!(prompt_owners.len(), 9_750);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged39");
}
