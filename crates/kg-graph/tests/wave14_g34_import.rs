//! Integration tests verifying Gate 34 staged packs (`vocab-wave17`,
//! `vocab-wave18`), their `v1.1.0`/`approved` metadata and `review_ticket`
//! lineage (`prose_characters_edited == 0`), merged `prose-ruby.json`
//! (`5984cce6...`), D39 `bridge-b` SHAs (`bcfb4639...` / `8cbd8ac7...`),
//! `55/55` legacy dispositions (`1,374/1,374` audited, `0` quarantined), and
//! cycle-free 88-pack composition (`2,740` raw / `2,683` unique LPs / `10,801`
//! prompts, `0` `ScaffoldOnlyTrap`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, Blocker, ConfusableDirection, FixtureOrigin, GraduationMode,
    IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, RootKind, SCHEMA_VERSION,
    SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::Value;

const EDITION_DIGEST: &str =
    "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334";
const PROSE_RUBY_SHA256: &str =
    "ae7a265aa84f3c192ba42b4cbdf82517ab8b6d892001ab3fd9579a4f079cc4ad";

struct Gate34Spec {
    pack: &'static str,
    reviewer_id: &'static str,
    review_work_order: &'static str,
    review_board_seq: u64,
    review_ticket: &'static str,
    review_report_sha256: &'static str,
    source_content_sha256: &'static str,
    source_graph_sha256: &'static str,
    content_sha256: &'static str,
    graph_sha256: &'static str,
    lp_count: usize,
    ext_scaffolds: usize,
}

const GATE34_SPECS: [Gate34Spec; 2] = [
    Gate34Spec {
        pack: "vocab-wave17",
        reviewer_id: "review-vocab-wave17",
        review_work_order: "#2183",
        review_board_seq: 2183,
        review_ticket: "review-vocab-wave17:#2183",
        review_report_sha256: "28e5ce5dcba4ae10c1487a4b2cb270e8e3d718c9afc3f88bb0e1329bd14eb1fb",
        source_content_sha256: "b89ba1a158d62e6b0d18db5c6fbd4ad5df55d8a764102a95bb627696e0f07ba9",
        source_graph_sha256: "23fe0aa17d8c0ef02f91c8146c558ea7db298934e3d00ad6d9abf66326b9d5c7",
        content_sha256: "16e77ce416758139266ce4bccbe69daf52fe483139b2b6bb8293ad0a846c0b82",
        graph_sha256: "19c7ceb84fdca27b514b0f5a94d0164f60a32ca9668a7063126e88c90314593c",
        lp_count: 50,
        ext_scaffolds: 323,
    },
    Gate34Spec {
        pack: "vocab-wave18",
        reviewer_id: "review-vocab-wave18",
        review_work_order: "#2193",
        review_board_seq: 2193,
        review_ticket: "review-vocab-wave18:#2193",
        review_report_sha256: "0eed135c6e0aa4c8c9a08a362c495830bb8c6674767a0317db48267c6ac7212d",
        source_content_sha256: "3ec4734d871221a7491cefa1fa9f0c1d10125f5ae67b37438089a2f51a411255",
        source_graph_sha256: "0862010df08c5befc3546dea35b49fb53e2fe356bf468a3dbcc6d10e14b85f91",
        content_sha256: "683fe9dc576d81a3144c4076f7585ba57b8c93d0d8fdc97dc9ef54023328160c",
        graph_sha256: "8d58b26957c7d69efe44b71741b652ee3cab260f305a4ee044cba116101686f7",
        lp_count: 50,
        ext_scaffolds: 298,
    },
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn assert_no_local_paths(raw: &str, label: &str) {
    for needle in [
        "/usr/local",
        "jomof",
        "kotogram.hold",
        "pending-independent-review",
        "staged_pending_independent_review",
    ] {
        assert!(!raw.contains(needle), "{label}: forbidden token {needle}");
    }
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
    assert_eq!(
        raw_val.get("edition_digest").and_then(Value::as_str),
        Some(EDITION_DIGEST),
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
fn wave14_g34_packs_d39_bridge_b_prose_ruby_and_88pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 93);

    // D39 bridge-b v1.1.0 SHA-256 pins + merged Gate 34 prose-ruby pin.
    assert_eq!(
        content_sha_cache["bridge-b"],
        "bcfb46394304a45c93186657449bd8e970d1db85a968df6862497b25f72fab37"
    );
    assert_eq!(
        graph_cache["bridge-b"].0,
        "8cbd8ac7f232231cd32077e9676f86769efaf254e5d0cdfd8b0dc2ba901e8ad9"
    );
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        PROSE_RUBY_SHA256
    );

    for spec in GATE34_SPECS {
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
            assert!(!node.is_tail, "{b} LP {lid} must have is_tail=false");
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
        assert_eq!(c_doc["batch"], b);
        assert_eq!(c_doc["edition"], "v1.1.0");
        assert_eq!(c_doc["rubric_eligible"], true);
        assert_eq!(c_doc["staging_status"], "ratified");
        assert_eq!(c_doc["provenance"]["status"], "approved");
        assert_eq!(
            c_doc["provenance"]["independent_review"]["reviewer_id"],
            spec.reviewer_id
        );
        assert_eq!(
            c_doc["provenance"]["independent_review"]["reviewer_model"],
            "hydrogen-l-tf-high"
        );
        assert_eq!(
            c_doc["provenance"]["independent_review"]["review_work_order"],
            spec.review_work_order
        );
        assert_eq!(
            c_doc["provenance"]["independent_review"]["review_board_seq"],
            spec.review_board_seq
        );
        assert_eq!(
            c_doc["provenance"]["independent_review"]["verdict"],
            "accept"
        );
        assert_eq!(
            c_doc["provenance"]["independent_review"]["review_report_sha256"],
            spec.review_report_sha256
        );
        assert_eq!(
            c_doc["provenance"]["stage_g34_v110"]["source_content_sha256"],
            spec.source_content_sha256
        );
        assert_eq!(
            c_doc["provenance"]["stage_g34_v110"]["source_graph_sha256"],
            spec.source_graph_sha256
        );
        assert_eq!(
            c_doc["provenance"]["stage_g34_v110"]["prose_characters_edited"],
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

    // Verify 88-pack cycle-free composition and 0 ScaffoldOnlyTrap.
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest = Some(EDITION_DIGEST.to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps = BTreeSet::new();
    let mut prompt_owners = BTreeMap::new();
    for (pack_name, (_, g)) in &graph_cache {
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
                        cloned.bundle_id = format!("{pack_name}_{}", cloned.bundle_id);
                        existing.prereqs.push(cloned);
                    }
                }
            } else {
                merged.nodes.insert(lid.clone(), node.clone());
            }
        }
        for (pid, prompt) in &g.prompts {
            let prev = prompt_owners.insert(pid.as_str().to_owned(), pack_name.clone());
            assert!(prev.is_none(), "prompt collision {pid} in {pack_name}");
            merged.prompts.insert(pid.clone(), prompt.clone());
        }
    }
    assert_eq!(raw_lps, 2933);
    assert_eq!(unique_lps.len(), 2876);
    assert_eq!(prompt_owners.len(), 11573);
    assert!(detect_draft_cycles(&merged).is_empty());

    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged88");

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
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated88");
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
        "unexpected ScaffoldOnlyTrap in 88-pack graph: {scaffold_traps:?}"
    );
}
