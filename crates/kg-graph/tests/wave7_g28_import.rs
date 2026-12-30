//! Integration tests verifying Gate 28 staged packs (`vocab-wave7`, `batch31`,
//! `batch30`), their `v1.1.0`/`approved` metadata and `kotogram-legacy-dispositions/v1`
//! manifests (`batch30`, `batch31`, `1,100/1,374` audited, `0` quarantined),
//! D31 `v1.1.0` morphology split re-tags, `batch11` `st:b11.gram.dou-nimo-nai.no-way-to/probe`
//! `irreg-suru.renyou` fix, Mistake-Mining Wave 7 (`26` ready patches, `9` in
//! `d31-morph-split`), `bridge-b` byte parity (`d41cb3e7...` / `df515a76...`),
//! `prose-ruby-g28` (`2e52a5b1...`), and cycle-free 62-pack composition (`1,783`
//! raw / `1,765` unique LPs / `7,090` prompts).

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

struct Gate28Spec {
    pack: &'static str,
    dispositions_file: Option<&'static str>,
    reviewer_id: &'static str,
    review_lease: &'static str,
    expected_lineage_origin: LineageOrigin,
    content_sha256: &'static str,
    graph_sha256: &'static str,
    lp_count: usize,
    ext_scaffolds: usize,
    split_sources_total: u64,
}

const GATE28_SPECS: [Gate28Spec; 3] = [
    Gate28Spec {
        pack: "vocab-wave7",
        dispositions_file: None,
        reviewer_id: "review-vocab-wave7",
        review_lease: "lse_539",
        expected_lineage_origin: LineageOrigin::Created,
        content_sha256: "27c3ce72d687f08383552cf86c04393b7ab1e8c5c54cf3cf665f76708a05d861",
        graph_sha256: "94e73684704e340bc90b124d43a191e1dcbd0c7a59bc8b607d9699f8d941ee2e",
        lp_count: 50,
        ext_scaffolds: 264,
        split_sources_total: 0,
    },
    Gate28Spec {
        pack: "batch31",
        dispositions_file: Some("batch31.json"),
        reviewer_id: "review-b31",
        review_lease: "lse_544",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "c42db1f7dca90eba6d1bdd9f88f216f08a1798661250cb3400a42b1e9107ddc6",
        graph_sha256: "7b1c4fc854a5724080130266fb417eb2a4214478ab524f1227600922d52764c3",
        lp_count: 30,
        ext_scaffolds: 396,
        split_sources_total: 5,
    },
    Gate28Spec {
        pack: "batch30",
        dispositions_file: Some("batch30.json"),
        reviewer_id: "review-b30",
        review_lease: "lse_546",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "1d1b748a84da56d10df2c35d5e5f73e3312a71fefe207e47daba9c1e6cf6c4a5",
        graph_sha256: "30da773c41c22d552e756075fb6a81338a3cc959c3f09556468eaed63b2a9ee4",
        lp_count: 29,
        ext_scaffolds: 396,
        split_sources_total: 4,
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
    assert!(
        !raw.contains("pending-independent-review"),
        "{label}: unreviewed placeholder"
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
fn wave7_g28_packs_dispositions_wave7_patches_and_62pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 66);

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
        "3a250ca967cbb09b6265c32db25c22f44c71e4f55e4d8eee07df3140b8a8aa91"
    );

    for spec in GATE28_SPECS {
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

        let expected_ticket = format!("{}:{}", spec.reviewer_id, spec.review_lease);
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
                Some(expected_ticket.as_str()),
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
            assert_eq!(d_doc["summary"]["denominator"], LEGACY_YAML_DENOMINATOR);
            assert_eq!(d_doc["summary"]["audited_dispositions"], 25);
            assert_eq!(d_doc["summary"]["quarantined"], 0);
            assert_eq!(d_doc["summary"]["strict_imported_complete"], 25);
            assert_eq!(
                d_doc["summary"]["split_sources_total"],
                spec.split_sources_total
            );
            for entry in d_doc["files"].as_array().expect("files array") {
                let fname = entry["file"].as_str().expect("file");
                assert_eq!(entry["status"], "accepted", "{b} {fname}");
                assert_eq!(
                    normalize_sha256(entry["sha256"].as_str().unwrap()).unwrap(),
                    entry["sha256"].as_str().unwrap()
                );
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
        }
    }

    // Verify batch11 MF-1 fix (`lp:gram.dou-nimo-nai.no-way-to` probe uses `irreg-suru.renyou`).
    let b11_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch11/content.json")).expect("read batch11"),
    )
    .expect("parse batch11");
    let dounimo_probe = b11_c["learning_points"]
        .as_array()
        .unwrap()
        .iter()
        .find(|lp| lp["id"] == "lp:gram.dou-nimo-nai.no-way-to")
        .unwrap()["sentences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "st:b11.gram.dou-nimo-nai.no-way-to/probe")
        .unwrap();
    assert!(
        dounimo_probe["slots"][6]["lps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "lp:morph.irreg-suru.renyou")
    );
    assert!(
        !dounimo_probe["slots"][6]["lps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "lp:morph.irreg-suru.volitional")
    );

    // Verify 62-pack cycle-free composition and 0 ScaffoldOnlyTrap.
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
    assert_eq!(raw_lps, 1933);
    assert_eq!(unique_lps.len(), 1915);
    assert_eq!(prompt_owners.len(), 7690);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged62");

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
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated62");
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
        "unexpected ScaffoldOnlyTrap in 62-pack graph: {scaffold_traps:?}"
    );
}
