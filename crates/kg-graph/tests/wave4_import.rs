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
        content_sha256: "9007a3198e6fc24c675c9b992685b8daf5c5258119d1272609457f6ac3ff55f9",
        graph_sha256: "e64d647ffb0776a09e9fb20412c15eda2404d2542070fd0bca0dc325a70dc0d4",
        lps_sha256: "5abee3a2955dafc2f64b768f18626d3fb0c06d86c3bebd1b7bfec118e4739914",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "262f752f1598b732bbaff0294c75dc10875640d5229d339af457bc13cc61004b",
        lp_count: 26,
        ext_scaffolds: 379,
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
        content_sha256: "39aaa38ee7ab8cb3c9b3072ec8f4358fbf332882aaa98cf01e77e59b7443c0b1",
        graph_sha256: "22ed1a7c93464545a60d95096ad146f35f9f321c00bee3a3aba468e15f63f7e1",
        lps_sha256: "d1cf2dcb7fa05febf75d767df3774a7f5fe3eb769347b68e487631ffb468fd83",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "0b2062ce79faba886cd208dafa930cd7557141f9d0456919c9e0cf5c401728ab",
        lp_count: 31,
        ext_scaffolds: 431,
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
        content_sha256: "e2995c4f5704645318f713f8ec184cc17a0e5f9f7e48c6ad99cdec73dd96177e",
        graph_sha256: "79380bdd6c46337dd0049116bb737a6744545d08963b1b2bcd48a37ed4175610",
        lps_sha256: "ad8df32692481494d2a390bd57b996ed6fcc36d6629b53332c0b4d798472de60",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "77c1191a5289f98600d75a1de821f50a49e6bc10fe3834611c12377cb67180b9",
        lp_count: 29,
        ext_scaffolds: 411,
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
        content_sha256: "f39729d9468743f2f77be3048665e1e19891e67438e03326880dabc6209d5010",
        graph_sha256: "75f7d846e51a3d0ee8aa7557c5a74be097d14e2e9261ebb9da0039066be15a16",
        lps_sha256: "23fa3ec08553442558dd29a247f8712345e7f837c1f72d86f738e766a4ad913e",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "67e9b7e0f674754d14e4ff87c4ded8a9e571722ce3fb4ee824cc20a7924b0e4b",
        lp_count: 37,
        ext_scaffolds: 463,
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
    assert_eq!(
        raw_val.get("edition_digest").and_then(Value::as_str),
        Some("sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf"),
        "{}: edition_digest must match v1.0.0",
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
    assert_eq!(graph_cache.len(), 54);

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
        assert_eq!(graph.edition_id.as_str(), "v1.0.0");
        assert_eq!(
            graph.edition_digest.as_deref(),
            Some("sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf")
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
            assert_eq!(node.edition.as_str(), "v1.0.0", "{b} {lid}");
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
        assert_eq!(c_doc["edition"], "v1.0.0");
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
        assert_eq!(d_doc["edition"], "v1.0.0");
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
    let mut merged = LpGraph::new("v1.0.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf".to_owned());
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
            merged
                .nodes
                .entry(lid.clone())
                .or_insert_with(|| node.clone());
        }
        for (pid, prompt) in &g.prompts {
            let prev = prompt_owners.insert(pid.as_str().to_owned(), pack.clone());
            assert!(prev.is_none(), "prompt collision {pid} in {pack}");
            merged.prompts.insert(pid.clone(), prompt.clone());
        }
    }
    assert_eq!(raw_lps, 1499);
    assert_eq!(unique_lps.len(), 1481);
    assert_eq!(prompt_owners.len(), 5_956);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged39");
}
