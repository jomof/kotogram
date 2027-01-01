//! Integration tests verifying D51 `keystone-bypass-wave1` staged pack,
//! `v1.1.0`/`approved` metadata and independent review provenance
//! (`prose_characters_edited == 0`), D39 `bridge-b` SHAs (`bcfb4639...` /
//! `8cbd8ac7...`), `55/55` legacy dispositions (`1,374/1,374` audited, `0`
//! quarantined), and cycle-free 86-pack composition (`2,640` raw / `2,583`
//! unique LPs / `10,401` prompts, `0` `ScaffoldOnlyTrap`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, Band, Blocker, FixtureOrigin, GraduationMode, IntroStatus,
    LineageStatus, LpGraph, LpId, RootKind, SCHEMA_VERSION, SolveConfig, audit_graph,
    audit_graph_file, detect_draft_cycles,
};
use serde_json::Value;

const EDITION_DIGEST: &str =
    "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334";
const KEYSTONE_CONTENT_SHA256: &str =
    "04877f88107fd6131e5c05299f92fd9bdef2c6bda6af377e2dd03f3922351da6";
const KEYSTONE_GRAPH_SHA256: &str =
    "7ffc87988fbc6d45ab1e33d49c4d9e1858add8b6ebc39255123a2b373f0db936";
const SOURCE_CONTENT_SHA256: &str =
    "aaa8c92802e65cb1303799c01960bf669dd7fe087e247d357e953901b8fdbd27";
const REVIEW_REPORT_SHA256: &str =
    "013d14bdc80214a6f4973139c42129260a55168575cb37d3b430f9aa7b9f7eb8";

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
fn wave13_d51_keystone_pack_d39_bridge_b_and_86pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 90);

    // D39 bridge-b v1.1.0 SHA-256 pins + prose-ruby pin.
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
        "faa69827f1c676145581c32378b8f78773083a5c97e4113eb83234b26ed20367"
    );

    // Verify keystone-bypass-wave1 lp-graph.json and content.json pins.
    let pack = "keystone-bypass-wave1";
    let g_path = root.join(format!("data/staged/{pack}/lp-graph.json"));
    let c_path = root.join(format!("data/staged/{pack}/content.json"));
    assert_eq!(graph_cache[pack].0, KEYSTONE_GRAPH_SHA256);
    assert_eq!(content_sha_cache[pack], KEYSTONE_CONTENT_SHA256);

    let kb_graph = &graph_cache[pack].1;
    assert_eq!(kb_graph.schema_version, SCHEMA_VERSION);
    assert_eq!(kb_graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(kb_graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(kb_graph.nodes.len(), 39);
    assert_eq!(kb_graph.prompts.len(), 39);
    assert!(kb_graph.external_scaffolds.is_empty());
    assert!(detect_draft_cycles(kb_graph).is_empty());

    let bridge_nodes = &graph_cache["bridge-b"].1.nodes;
    for (lid, node) in &kb_graph.nodes {
        assert_eq!(&node.id, lid);
        assert!(!bridge_nodes.contains_key(lid), "{lid} must not be in bridge-b");
        assert_eq!(node.edition.as_str(), "v1.1.0", "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{lid}");
        assert_eq!(node.is_tail, node.band == Band::N1, "{lid} is_tail");
    }
    for (pid, prompt) in &kb_graph.prompts {
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(prompt.external_scaffolds.is_empty(), "{pid}");
        assert!(prompt.scaffolded_support.is_empty(), "{pid}");
    }

    let kb_report = audit_graph_file(&g_path, &strict_cfg).expect("audit_graph_file");
    assert!(kb_report.rubric_eligible);
    assert_no_structural_or_cycle_blockers(&kb_report.report.blockers, pack);

    let c_raw = fs::read_to_string(&c_path).expect("read keystone content");
    assert_no_local_paths(&c_raw, "keystone-bypass-wave1/content.json");
    let c_doc: Value = serde_json::from_str(&c_raw).expect("parse keystone content");
    assert_eq!(c_doc["batch"], pack);
    assert_eq!(c_doc["edition"], "v1.1.0");
    assert_eq!(c_doc["rubric_eligible"], true);
    assert_eq!(c_doc["staging_status"], "ratified");
    assert_eq!(c_doc["provenance"]["author"], "curator-keystone-w1");
    assert_eq!(c_doc["provenance"]["status"], "approved");
    assert_eq!(
        c_doc["provenance"]["independent_review"]["reviewer_id"],
        "review-keystone-w1"
    );
    assert_eq!(
        c_doc["provenance"]["independent_review"]["reviewer_model"],
        "hydrogen-l-tf-high"
    );
    assert_eq!(
        c_doc["provenance"]["independent_review"]["review_work_order"],
        "#2129"
    );
    assert_eq!(
        c_doc["provenance"]["independent_review"]["review_board_seq"],
        2129
    );
    assert_eq!(
        c_doc["provenance"]["independent_review"]["verdict"],
        "accept"
    );
    assert_eq!(
        c_doc["provenance"]["independent_review"]["review_report_sha256"],
        REVIEW_REPORT_SHA256
    );
    assert_eq!(
        c_doc["provenance"]["stage_d51_v110"]["source_content_sha256"],
        SOURCE_CONTENT_SHA256
    );
    assert_eq!(
        c_doc["provenance"]["stage_d51_v110"]["source_graph_sha256"],
        KEYSTONE_GRAPH_SHA256
    );
    assert_eq!(
        c_doc["provenance"]["stage_d51_v110"]["prose_characters_edited"],
        0
    );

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

    // Verify 86-pack cycle-free composition and 0 ScaffoldOnlyTrap.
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
    assert_eq!(raw_lps, 2840);
    assert_eq!(unique_lps.len(), 2783);
    assert_eq!(prompt_owners.len(), 11201);
    assert!(detect_draft_cycles(&merged).is_empty());

    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged86");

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
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated86");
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
        "unexpected ScaffoldOnlyTrap in 86-pack graph: {scaffold_traps:?}"
    );
}
