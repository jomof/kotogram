//! Integration tests verifying Gate 30 staged packs (`vocab-wave10`, `batch52`,
//! `batch43`, `batch50`, `batch37`), their `v1.1.0`/`approved` metadata and
//! `kotogram-legacy-dispositions/v1` manifests (`batch52`, `batch43`, `batch50`,
//! `batch37`, `1,250/1,374` audited, `0` quarantined), `batch50` `#1264` merge into
//! `batch43:lp:lex.donna-ni.how-much`, `mistake-wave8` (`38` patches across `13`
//! mutable packs), `bridge-b` byte parity (`d41cb3e7...` / `df515a76...`),
//! `prose-ruby-g30` (`235c2b69...`), and cycle-free 71-pack composition (`2,088`
//! raw / `2,070` unique LPs / `8,310` prompts).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{normalize_sha256, sha256_hex, LEGACY_YAML_DENOMINATOR};
use kg_graph::{
    audit_graph, audit_graph_file, detect_draft_cycles, ApprovalStatus, AuditConfig, Band, Blocker,
    ConfusableDirection, FixtureOrigin, GraduationMode, IntroStatus, LineageOrigin, LineageStatus,
    LpGraph, LpId, RootKind, SolveConfig, SCHEMA_VERSION,
};
use serde_json::Value;

struct Gate30Spec {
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

const GATE30_SPECS: [Gate30Spec; 5] = [
    Gate30Spec {
        pack: "vocab-wave10",
        dispositions_file: None,
        reviewer_id: "review-vocab-wave10",
        review_lease: "lse_573",
        expected_lineage_origin: LineageOrigin::Created,
        content_sha256: "c45c4ab0d0b951d5fd145d6b408fe2d8579914a2c0b61eda3d82fb1e915044ae",
        graph_sha256: "c5f2c7ff5f9d220b9077731a6b78d4394233119a7c1ad1447850eebfc0d1ef3f",
        lp_count: 50,
        ext_scaffolds: 298,
        split_sources_total: 0,
    },
    Gate30Spec {
        pack: "batch52",
        dispositions_file: Some("batch52.json"),
        reviewer_id: "review-b52",
        review_lease: "lse_575",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "93f796ab7cfafc973533d1e8c45372c7d5eb5338da4aebe40cd03339759b9634",
        graph_sha256: "5d313dc9bc7b30b7c537488a985f37b409198600ecfbe64446c4978ab3a0211d",
        lp_count: 30,
        ext_scaffolds: 415,
        split_sources_total: 5,
    },
    Gate30Spec {
        pack: "batch43",
        dispositions_file: Some("batch43.json"),
        reviewer_id: "review-b43",
        review_lease: "lse_579",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "726d86f731f048d0f5d475e441364e46b37ff69b6bfee8ced775f6b774281c7f",
        graph_sha256: "98ce61882e16029135c46f5f90f06781ce1130bf0594f85ecc9ce173117102c3",
        lp_count: 26,
        ext_scaffolds: 378,
        split_sources_total: 4,
    },
    Gate30Spec {
        pack: "batch50",
        dispositions_file: Some("batch50.json"),
        reviewer_id: "review-b50",
        review_lease: "lse_583",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "1f0e7c04757d76ff35a9f60391b2c7153a01cbbaa67316225459ccf8a9790d32",
        graph_sha256: "a5e2cf2157eed245804e293e533f0e5d2d6d21ce1a53bd040a19aef924fc1fd3",
        lp_count: 26,
        ext_scaffolds: 356,
        split_sources_total: 3,
    },
    Gate30Spec {
        pack: "batch37",
        dispositions_file: Some("batch37.json"),
        reviewer_id: "review-b37",
        review_lease: "lse_587",
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        content_sha256: "59a0c90c4f1b2bcc1e1e13927cdf898d38e517826790a26170cf4d0730b27d6b",
        graph_sha256: "d94b59b856c6689b0812cdb294fca4c766ce7108d7bc8207d0db1b9efe3cd05e",
        lp_count: 23,
        ext_scaffolds: 327,
        split_sources_total: 2,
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
fn wave9_g30_packs_dispositions_wave8_and_71pack_graph_are_valid() {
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

    for spec in GATE30_SPECS {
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
            assert_eq!(d_doc["provenance"]["status"], "approved");
            assert_eq!(d_doc["provenance"]["reviewer_id"], spec.reviewer_id);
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
                assert_eq!(entry["review_state"], "approved", "{b} {fname}");
                assert_eq!(entry["disposition_verdict"], "accept", "{b} {fname}");
                assert_eq!(entry["reviewer_id"], spec.reviewer_id, "{b} {fname}");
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

    // Spot-check batch50 #1264 merge into batch43 (`lp:lex.donna-ni.how-much`).
    assert!(graph_cache["batch43"]
        .1
        .nodes
        .contains_key(&LpId::from("lp:lex.donna-ni.how-much")));
    let b50_d: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch50.json"))
            .expect("read batch50 disp"),
    )
    .expect("parse batch50 disp");
    let donnani_entry = b50_d["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["merged_into_lp_id"] == "lp:lex.donna-ni.how-much")
        .expect("batch50 #1264 merge entry");
    assert_eq!(donnani_entry["merge_target_pack"], "batch43");
    assert_eq!(
        donnani_entry["staged_target_refs"][0]["content_sha256"],
        content_sha_cache["batch43"]
    );

    // Verify 71-pack cycle-free composition and 0 ScaffoldOnlyTrap.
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
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged71");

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
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated71");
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
        "unexpected ScaffoldOnlyTrap in 71-pack graph: {scaffold_traps:?}"
    );
}
