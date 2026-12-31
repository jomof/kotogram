//! Integration tests verifying Gate 32 staged packs (`vocab-wave12`,
//! `gram-prereqs-w1`, `vocab-wave13`, `vocab-wave14`), their `v1.1.0`/`approved`
//! metadata and `review_ticket` lineage, `bridge-b` byte parity (`d41cb3e7...` /
//! `df515a76...`), `prose-ruby-g32` (`3afb9ab3...`), `55/55` legacy dispositions
//! (`1,374/1,374` audited, `0` quarantined), and cycle-free 81-pack composition
//! (`2,448` raw / `2,430` unique LPs / `9,750` prompts).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, Band, Blocker, ConfusableDirection, FixtureOrigin, GraduationMode,
    IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, RootKind, SCHEMA_VERSION,
    SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::Value;

struct Gate32Spec {
    pack: &'static str,
    reviewer_id: &'static str,
    review_ticket: &'static str,
    content_sha256: &'static str,
    graph_sha256: &'static str,
    lp_count: usize,
    ext_scaffolds: usize,
}

const GATE32_SPECS: [Gate32Spec; 4] = [
    Gate32Spec {
        pack: "vocab-wave12",
        reviewer_id: "review-vocab-wave12",
        review_ticket: "review-vocab-wave12:#1778",
        content_sha256: "709ca99fce16bc06ecc82bc57aa70dd546d04cc6df476079ad1546383fa592fd",
        graph_sha256: "57bd489a0cba4b0e054549c4dd84fc2612b968149c2748310d373b472bba19e0",
        lp_count: 50,
        ext_scaffolds: 317,
    },
    Gate32Spec {
        pack: "gram-prereqs-w1",
        reviewer_id: "review-gram-prereqs-w1",
        review_ticket: "review-gram-prereqs-w1:#1782",
        content_sha256: "11595a3ceaba60195bbea61f85f243ba93518a4ea987cfcdc4b11d4a55729c4e",
        graph_sha256: "0a47fc1dac87a43318d3a95e9b916caeef5f1484a502c3bf211e5e623eaa4c24",
        lp_count: 19,
        ext_scaffolds: 223,
    },
    Gate32Spec {
        pack: "vocab-wave13",
        reviewer_id: "review-vocab-wave13",
        review_ticket: "review-vocab-wave13:#1788",
        content_sha256: "596993561e2f3ace3a5ab919fe7232e500e67a3dee54284f1ab9104534495266",
        graph_sha256: "03d9f4d6ac3dd0a6f3b5a99f6dd78b0c8e8f58c7c6bea60b65483d20d1c0fb3b",
        lp_count: 50,
        ext_scaffolds: 323,
    },
    Gate32Spec {
        pack: "vocab-wave14",
        reviewer_id: "review-vocab-wave14",
        review_ticket: "review-vocab-wave14:#1813",
        content_sha256: "a505ff8336c8619b035248e567caf86fa027a6582dc5775631836e2fcfd9d021",
        graph_sha256: "9cda33f4eb1f0ec1f9cc93aa85b557d747da5ad7ab1380f57700b977033355bc",
        lp_count: 50,
        ext_scaffolds: 333,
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
fn wave11_g32_packs_prose_ruby_and_81pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 81);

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
        "3afb9ab348752e1069e087a7708163010552273c494c24cb370acff5423363a2"
    );

    for spec in GATE32_SPECS {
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
            assert_eq!(node.lineage.origin, LineageOrigin::Created, "{b} {lid}");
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
        assert_eq!(
            c_doc["provenance"]["independent_review"]["reviewer_id"],
            spec.reviewer_id
        );
        assert_eq!(
            c_doc["provenance"]["independent_review"]["verdict"],
            "accept"
        );
        assert_eq!(
            c_doc["provenance"]["stage_g32_v110"]["prose_characters_edited"],
            0
        );
    }

    // Verify 55/55 dispositions remain 1,374/1,374 audited, 0 quarantined, 1 excluded.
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

    // Verify 81-pack cycle-free composition and 0 ScaffoldOnlyTrap.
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
    assert_eq!(raw_lps, 2448);
    assert_eq!(unique_lps.len(), 2430);
    assert_eq!(prompt_owners.len(), 9750);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged81");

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
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated81");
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
        "unexpected ScaffoldOnlyTrap in 81-pack graph: {scaffold_traps:?}"
    );
}
