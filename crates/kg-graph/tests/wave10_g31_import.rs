//! Integration tests verifying Gate 31 staged packs (`vocab-wave11`, `batch45`,
//! `batch49`, `batch53`, `batch44`, `batch54`), their `v1.1.0`/`approved` metadata
//! and `kotogram-legacy-dispositions/v1` manifests (`1,374/1,374` audited = `100.0%`,
//! `0` quarantined), countersigned `D13 §2.2` waivers, `batch54` `#1372 及び` merge
//! into `batch44:lp:gram.oyobi.and-formal`, `mistake-wave9` (`26` patches across `7`
//! mutable packs), `bridge-b` byte parity (`d41cb3e7...` / `df515a76...`),
//! `prose-ruby-g31` (`f9a1af71...`), and cycle-free 77-pack composition (`2,279`
//! raw / `2,261` unique LPs / `9,074` prompts).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{LEGACY_YAML_DENOMINATOR, normalize_sha256, sha256_hex};
use kg_graph::{
    ApprovalStatus, AuditConfig, Band, Blocker, ConfusableDirection, FixtureOrigin, GraduationMode,
    IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, RootKind, SCHEMA_VERSION,
    SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::Value;

struct Gate31Spec {
    pack: &'static str,
    dispositions_file: Option<&'static str>,
    reviewer_id: &'static str,
    review_ticket: &'static str,
    expected_lineage_origin: LineageOrigin,
    content_sha256: &'static str,
    graph_sha256: &'static str,
    lp_count: usize,
    ext_scaffolds: usize,
    batch_files_total: u64,
    split_sources_total: u64,
    waiver_files: usize,
    waiver_rows: usize,
}

const GATE31_SPECS: [Gate31Spec; 6] = [
    Gate31Spec {
        pack: "vocab-wave11",
        dispositions_file: None,
        reviewer_id: "review-vocab-wave11",
        review_ticket: "review-vocab-wave11:lse_600",
        expected_lineage_origin: LineageOrigin::Created,
        content_sha256: "87388d45b5e7a9276c640487eb863c914112285099848551f98f9ad9b462ff8c",
        graph_sha256: "aaeac8da2e4e5993ad745a25cf5da2edf72becb258644d903d609c14364bb6a4",
        lp_count: 50,
        ext_scaffolds: 319,
        batch_files_total: 0,
        split_sources_total: 0,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate31Spec {
        pack: "batch45",
        dispositions_file: Some("batch45.json"),
        reviewer_id: "review-b45",
        review_ticket: "review-b45:lse_604",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "44d057de2266333acf69f7c5f20ed707f10bf4b86b115e9cabeed717e4018f04",
        graph_sha256: "a12354011c763a7f48508c438b0a7eba12d4e7b7431a871364f28765a4269e95",
        lp_count: 26,
        ext_scaffolds: 341,
        batch_files_total: 25,
        split_sources_total: 2,
        waiver_files: 2,
        waiver_rows: 4,
    },
    Gate31Spec {
        pack: "batch49",
        dispositions_file: Some("batch49.json"),
        reviewer_id: "review-b49",
        review_ticket: "review-b49:lse_606",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "86b4f7b97b22b15133c259efb26bd05c3f41311ccdaa19de1c0b433f53f1b0cb",
        graph_sha256: "f700f310889cb544dafbc1c3de4c253f34fd0bcf2ad97b84ba1a617a00f44f5f",
        lp_count: 26,
        ext_scaffolds: 343,
        batch_files_total: 25,
        split_sources_total: 3,
        waiver_files: 5,
        waiver_rows: 7,
    },
    Gate31Spec {
        pack: "batch53",
        dispositions_file: Some("batch53.json"),
        reviewer_id: "review-b53",
        review_ticket: "review-b53:lse_610",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "26ee6db766cd6635d1ca7a636b4174fdc776672c7ef4ca3350bb52341ef07c38",
        graph_sha256: "84ba80c814de95f211b618026d80abe06e22c12d4ca3ddc1f1dca629d955d3ea",
        lp_count: 29,
        ext_scaffolds: 367,
        batch_files_total: 25,
        split_sources_total: 3,
        waiver_files: 2,
        waiver_rows: 4,
    },
    Gate31Spec {
        pack: "batch44",
        dispositions_file: Some("batch44.json"),
        reviewer_id: "review-b44",
        review_ticket: "review-b44:lse_614",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "3904066ab587cb30ddf24f5d056796aca44de5c6ade0f0d9aec90851372a13a4",
        graph_sha256: "63af4eca49382c7f2bcfcaa514c6a0fe896e71ffe25aa03d741cba609ef732cf",
        lp_count: 32,
        ext_scaffolds: 342,
        batch_files_total: 25,
        split_sources_total: 6,
        waiver_files: 3,
        waiver_rows: 4,
    },
    Gate31Spec {
        pack: "batch54",
        dispositions_file: Some("batch54.json"),
        reviewer_id: "review-b54",
        review_ticket: "review-b54:#1758",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "d1d496c951a135c3e90b955d038511c764d80f2fd3abb3113a25ffcaa6ea2d63",
        graph_sha256: "99c498b1510b628b470293d2520080a9d1015b72d56394471e789403879b878a",
        lp_count: 28,
        ext_scaffolds: 305,
        batch_files_total: 24,
        split_sources_total: 5,
        waiver_files: 2,
        waiver_rows: 5,
    },
];

const WAVE9_PACK_SHAS: [(&str, &str); 7] = [
    (
        "batch1",
        "c53301d89343b115c12f8bcc8fc5f0e036eaa2d7b40f65071b24e1d339c7fdc8",
    ),
    (
        "batch8",
        "4e3c0e6353fb16c7a955d9db9623e539b84ee9a15b23a7120aa43f4315d7d8b9",
    ),
    (
        "d31-morph-split",
        "d306051ef603677e5be290b82076aa0fda82c40ce73a560d36b4e38d39790f7e",
    ),
    (
        "p1",
        "1110cda0546cdba4bc361400687f2da913cc9f881e597d7225b7b35f6e0d2a71",
    ),
    (
        "vocab-wave3",
        "ccff70a810df3603f588fe9da9c304781254929668764f9a3d56cb15c2d69f7f",
    ),
    (
        "vocab-wave4",
        "7b58aba64088759571fa00127e2019bc8e70c01236c950f1415b9f9d26108051",
    ),
    (
        "vocab-wave5",
        "f482ceb53212504974d2ee58e7aa49ae6b7f5bcb98a084ac0252186666b6e4e1",
    ),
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
    assert!(
        !raw.contains("pending-independent-review"),
        "{label}: unreviewed placeholder"
    );
    assert!(
        !raw.contains("staged_pending_independent_review"),
        "{label}: pending review status"
    );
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
        "{}: edition_digest mismatch",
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
fn wave10_g31_packs_dispositions_wave9_and_77pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 77);

    assert_eq!(
        content_sha_cache["bridge-b"],
        "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b"
    );
    assert_eq!(
        graph_cache["bridge-b"].0,
        "df515a76962d9280f14d6faaf269c7af91f11f27bde30faff9ab8057f1ab1ca5"
    );
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        "f9a1af7129d42c4f21738ed5ac6f7e209651c6088b13403922d163657d44161f"
    );

    for (pack, expected_sha) in WAVE9_PACK_SHAS {
        assert_eq!(
            content_sha_cache[pack], expected_sha,
            "mistake-wave9 {pack} content sha"
        );
    }

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;
    for spec in GATE31_SPECS {
        let b = spec.pack;
        let g_path = root.join(format!("data/staged/{b}/lp-graph.json"));
        let c_path = root.join(format!("data/staged/{b}/content.json"));

        assert_eq!(graph_cache[b].0, spec.graph_sha256, "{b} graph sha");
        assert_eq!(content_sha_cache[b], spec.content_sha256, "{b} content sha");
        let graph = &graph_cache[b].1;
        assert_eq!(graph.schema_version, SCHEMA_VERSION);
        assert_eq!(graph.edition_id.as_str(), "v1.1.0");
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

        for (lid, node) in &graph.nodes {
            assert_eq!(&node.id, lid);
            assert_eq!(node.edition.as_str(), "v1.1.0", "{b} {lid}");
            assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{b} {lid}");
            assert_eq!(
                node.intro_spec.reviewer_id.as_deref(),
                Some(spec.reviewer_id),
                "{b} {lid}"
            );
            assert_eq!(
                node.lineage.origin, spec.expected_lineage_origin,
                "{b} {lid}"
            );
            assert_eq!(node.lineage.status, LineageStatus::Active, "{b} {lid}");
            assert_eq!(
                node.lineage.review_ticket.as_deref(),
                Some(spec.review_ticket),
                "{b} {lid}"
            );
            if node.band == Band::N1 {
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
        assert_eq!(c_doc["edition"], "v1.1.0");
        assert_eq!(c_doc["rubric_eligible"], true);
        assert_eq!(c_doc["staging_status"], "ratified");
        assert_eq!(c_doc["provenance"]["status"], "approved");

        if let Some(d_file) = spec.dispositions_file {
            let d_path = root.join(format!("data/dispositions/{d_file}"));
            let d_raw = fs::read_to_string(&d_path).expect("read dispositions");
            assert_no_local_paths(&d_raw, &format!("dispositions/{d_file}"));
            let d_doc: Value = serde_json::from_str(&d_raw).expect("parse dispositions");
            assert_eq!(d_doc["edition"], "v1.1.0");
            assert_eq!(d_doc["staged_content_rubric_eligible"], true);
            assert_eq!(d_doc["provenance"]["status"], "approved");
            assert_eq!(d_doc["provenance"]["reviewer_id"], spec.reviewer_id);
            assert_eq!(d_doc["summary"]["denominator"], LEGACY_YAML_DENOMINATOR);
            assert_eq!(
                d_doc["summary"]["audited_dispositions"],
                spec.batch_files_total
            );
            assert_eq!(d_doc["summary"]["quarantined"], 0);
            assert_eq!(
                d_doc["summary"]["strict_imported_complete"],
                spec.batch_files_total
            );
            assert_eq!(
                d_doc["summary"]["split_sources_total"],
                spec.split_sources_total
            );
            let mut b_waiver_files = 0_usize;
            let mut b_waiver_rows = 0_usize;
            for entry in d_doc["files"].as_array().expect("files array") {
                let fname = entry["file"].as_str().expect("file");
                assert_eq!(entry["status"], "accepted", "{b} {fname}");
                assert_eq!(entry["review_state"], "approved", "{b} {fname}");
                assert_eq!(entry["disposition_verdict"], "accept", "{b} {fname}");
                assert_eq!(entry["reviewer_id"], spec.reviewer_id, "{b} {fname}");
                assert_eq!(
                    normalize_sha256(entry["sha256"].as_str().unwrap()).unwrap(),
                    entry["sha256"].as_str().unwrap()
                );
                if let Some(waiver) = entry.get("waiver").filter(|v| !v.is_null()) {
                    assert_eq!(waiver["signed_by"], spec.reviewer_id, "{b} {fname}");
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
                    assert_eq!(
                        tref["graph_sha256"].as_str().unwrap(),
                        graph_cache[tpack].0,
                        "{b} {fname} -> {tpack} graph_sha256"
                    );
                    assert_eq!(
                        tref["content_sha256"].as_str().unwrap(),
                        content_sha_cache[tpack],
                        "{b} {fname} -> {tpack} content_sha256"
                    );
                    assert!(graph_cache[tpack].1.nodes.contains_key(&LpId::from(tlp)));
                }
            }
            assert_eq!(b_waiver_files, spec.waiver_files, "{b} waiver_files");
            assert_eq!(b_waiver_rows, spec.waiver_rows, "{b} waiver_rows");
            total_waiver_files += b_waiver_files;
            total_waiver_rows += b_waiver_rows;
        }
    }
    assert_eq!(total_waiver_files, 14);
    assert_eq!(total_waiver_rows, 24);

    // Spot-check batch54 #1372 及び merge into batch44 (`lp:gram.oyobi.and-formal`).
    assert!(
        graph_cache["batch44"]
            .1
            .nodes
            .contains_key(&LpId::from("lp:gram.oyobi.and-formal"))
    );
    let b54_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch54.json"))
            .expect("read batch54 disp"),
    )
    .expect("parse batch54 disp");
    let oyobi_entry = b54_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["merged_into_lp_id"] == "lp:gram.oyobi.and-formal")
        .expect("batch54 #1372 merge entry");
    assert_eq!(oyobi_entry["merge_target_pack"], "batch44");
    assert_eq!(
        oyobi_entry["staged_target_refs"][0]["content_sha256"],
        content_sha_cache["batch44"]
    );
    assert_eq!(
        oyobi_entry["staged_target_refs"][0]["graph_sha256"],
        graph_cache["batch44"].0
    );

    // Verify 55/55 dispositions = 1,374/1,374 audited, 0 quarantined, 1 excluded.
    let mut disp_batches = 0_usize;
    let mut disp_audited = 0_u64;
    let mut disp_quar = 0_u64;
    let mut disp_strict = 0_u64;
    for entry in fs::read_dir(root.join("data/dispositions")).expect("read data/dispositions") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        disp_batches += 1;
        let doc: Value = serde_json::from_slice(&fs::read(&path).expect("read disp")).unwrap();
        disp_audited += doc["summary"]["audited_dispositions"].as_u64().unwrap();
        disp_quar += doc["summary"]["quarantined"].as_u64().unwrap();
        disp_strict += doc["summary"]["strict_imported_complete"].as_u64().unwrap();
    }
    assert_eq!(disp_batches, 55);
    assert_eq!(disp_audited, 1374);
    assert_eq!(disp_quar, 0);
    assert_eq!(disp_strict, 1373);

    // Verify 77-pack cycle-free composition and 0 ScaffoldOnlyTrap.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps = BTreeSet::new();
    let mut prompt_owners = BTreeMap::new();
    for (pack, (_, g)) in &graph_cache {
        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        for (lid, node) in &g.nodes {
            unique_lps.insert(lid.as_str().to_owned());
            if let Some(existing) = merged.nodes.get_mut(lid) {
                existing.allow_as_temp_scaffold |= node.allow_as_temp_scaffold;
                let mut existing_sets: BTreeSet<BTreeSet<LpId>> = existing
                    .prereqs
                    .iter()
                    .map(|b| b.required.clone())
                    .collect();
                for b in &node.prereqs {
                    if existing_sets.insert(b.required.clone()) {
                        let mut cloned = b.clone();
                        cloned.bundle_id = format!("{pack}_{}", cloned.bundle_id);
                        existing.prereqs.push(cloned);
                    }
                }
            } else {
                let mut cloned = node.clone();
                if pack == "bridge-b" {
                    cloned.edition = merged.edition_id.clone();
                }
                merged.nodes.insert(lid.clone(), cloned);
            }
        }
        for (pid, prompt) in &g.prompts {
            let prev = prompt_owners.insert(pid.as_str().to_owned(), pack.clone());
            assert!(prev.is_none(), "prompt collision {pid} in {pack}");
            merged.prompts.insert(pid.clone(), prompt.clone());
        }
    }
    assert_eq!(raw_lps, 2279);
    assert_eq!(unique_lps.len(), 2261);
    assert_eq!(prompt_owners.len(), 9074);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged77");

    for lid in graph_cache["atomic-roots-v2"].1.nodes.keys() {
        merged
            .nodes
            .get_mut(lid)
            .expect("atomic-roots-v2 node")
            .root = Some(RootKind::AtomicUtterance);
    }
    let defined_lps: BTreeSet<LpId> = merged.nodes.keys().cloned().collect();
    for prompt in merged.prompts.values_mut() {
        let mut resolved = Vec::new();
        for ext in &prompt.external_scaffolds {
            if let Some(raw_lp) = ext.as_str().strip_prefix("ext:") {
                let candidate = LpId::from(raw_lp);
                if defined_lps.contains(&candidate) && candidate != prompt.target_lp {
                    resolved.push(candidate);
                }
            }
        }
        prompt.required_support.extend(resolved);
        prompt.external_scaffolds.clear();
    }
    merged.external_scaffolds.clear();
    let isolated_report = audit_graph(&merged, &strict_cfg);
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated77");
    let scaffold_traps: Vec<&LpId> = isolated_report
        .report
        .blockers
        .iter()
        .filter_map(|b| match b {
            Blocker::ScaffoldOnlyTrap { lp, .. } => Some(lp),
            _ => None,
        })
        .collect();
    assert!(
        scaffold_traps.is_empty(),
        "unexpected ScaffoldOnlyTrap in 77-pack graph: {scaffold_traps:?}"
    );
}
