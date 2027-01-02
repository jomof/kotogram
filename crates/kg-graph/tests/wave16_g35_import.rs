//! Integration tests verifying Gate 35 staged packs (`vocab-wave21`,
//! `c1-gram-disc-bridge`, `number-counters-wave1`), their `v1.1.0`/`approved`
//! metadata and `review_ticket` lineage (`prose_characters_edited == 0`),
//! merged `prose-ruby.json` (`ae7a265a...`), D39 `bridge-b` SHAs (`bcfb4639...`
//! / `8cbd8ac7...`), `55/55` legacy dispositions (`1,374/1,374` audited, `0`
//! quarantined), and cycle-free 93-pack composition (`2,933` raw / `2,876`
//! unique LPs / `11,573` prompts, `0` `ScaffoldOnlyTrap`).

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

struct Gate35Spec {
    pack: &'static str,
    reviewer_id: &'static str,
    review_work_order: &'static str,
    review_board_seq: u64,
    review_ticket: &'static str,
    source_content_sha256: &'static str,
    source_graph_sha256: &'static str,
    content_sha256: &'static str,
    graph_sha256: &'static str,
    lp_count: usize,
    ext_scaffolds: usize,
}

const GATE35_SPECS: [Gate35Spec; 3] = [
    Gate35Spec {
        pack: "vocab-wave21",
        reviewer_id: "review-vocab-wave21",
        review_work_order: "#2426",
        review_board_seq: 2428,
        review_ticket: "#2428",
        source_content_sha256: "916637844d39afec987c00dbde2c5229b7e3959cb7756f9180e25758e89cc255",
        source_graph_sha256: "4024300983812c87cdae7f59d6cfad76029e9afccf9100a8b0ea94bc321c6667",
        content_sha256: "90e442fb8cbf97d4519d7d0ff45725e2dd6e42c86e8117a4868e6855686c5d9b",
        graph_sha256: "72c3120b2d95bd5a8deeadfc8fccffa9862edaaeeb10f14f32e35197fdfdf323",
        lp_count: 50,
        ext_scaffolds: 347,
    },
    Gate35Spec {
        pack: "c1-gram-disc-bridge",
        reviewer_id: "review-c1-bridge",
        review_work_order: "#2437",
        review_board_seq: 2443,
        review_ticket: "#2443",
        source_content_sha256: "a4e769abb8a0207b78c9f39e5fb0fc7cbc2b417bc441eae399817e605ab71cf2",
        source_graph_sha256: "9ac946402e6ad73e679b808895916b09ba82c95295ce9eac020fbbf6e1912355",
        content_sha256: "28f374dd9dda85ac2f96ed5ca1c06ca59c6c52e37242a81e0626e0ae98145b87",
        graph_sha256: "975080eb7e985373906e433e77a2d3fe6fcf836e5d78237b7ed8c26ba2006808",
        lp_count: 11,
        ext_scaffolds: 169,
    },
    Gate35Spec {
        pack: "number-counters-wave1",
        reviewer_id: "review-number-counters",
        review_work_order: "#2454",
        review_board_seq: 2455,
        review_ticket: "#2455",
        source_content_sha256: "fd5a7abd327b122650801f60f374c9f12cf472cccd4bdb21e6fbe10b69ccd1aa",
        source_graph_sha256: "2ab14c7e0c5e0298c0d55b754de403a0de43169292d7292f2ea8ceeec79bfd20",
        content_sha256: "7649d144847308e1a9e7dae80a3e1092ab98ba4b8fb0a5325b704bdf198ef7f1",
        graph_sha256: "d27659505ee2629c221b85d9b77c442fc98c9e923cf2192fd6fadc0165368df7",
        lp_count: 32,
        ext_scaffolds: 189,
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
fn wave16_g35_packs_d39_bridge_b_prose_ruby_and_93pack_graph_are_valid() {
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

    // D39 bridge-b v1.1.0 SHA-256 pins + merged Gate 35 prose-ruby pin.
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

    for spec in GATE35_SPECS {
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
            c_doc["provenance"]["stage_g35_v110"]["source_content_sha256"],
            spec.source_content_sha256
        );
        assert_eq!(
            c_doc["provenance"]["stage_g35_v110"]["source_graph_sha256"],
            spec.source_graph_sha256
        );
        assert_eq!(
            c_doc["provenance"]["stage_g35_v110"]["prose_characters_edited"],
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

    // Verify 93-pack cycle-free composition and 0 ScaffoldOnlyTrap.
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
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged93");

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
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated93");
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
        "unexpected ScaffoldOnlyTrap in 93-pack graph: {scaffold_traps:?}"
    );
}
