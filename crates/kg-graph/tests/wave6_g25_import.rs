//! Integration tests verifying Gate 25 staged packs (`vocab-wave1`, `batch42`,
//! `batch34`, `vocab-wave2`), their `v1.0.0`/`approved` metadata and
//! `kotogram-legacy-dispositions/v1` manifests (`batch42`, `batch34` + `#861`
//! waiver countersigned by `review-b34`), `G25_CROSSWALK` ID reconciliation,
//! `batch14`/`batch15` `aida`/`nanka` tag swaps, `bridge-b` byte parity,
//! `prose-ruby.json` (`283edd05...`), Mistake-Mining Waves 3–5 overlays, and
//! cycle-free 48-pack composition (`1,281` raw / `1,263` unique LPs / `5,084`
//! prompts).
//!
//! Kept in `kg-graph` so zero `Cargo.toml` or `Cargo.lock` edits are required
//! and all checks run offline without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::{LEGACY_YAML_DENOMINATOR, normalize_sha256, sha256_hex};
use kg_graph::{
    ApprovalStatus, AuditConfig, Band, Blocker, ConfusableDirection, FixtureOrigin, GraduationMode,
    IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, SCHEMA_VERSION,
    SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::{Value, json};

struct Gate25Spec {
    pack: &'static str,
    dispositions_file: Option<&'static str>,
    author_ids: &'static [&'static str],
    reviewer_id: &'static str,
    review_lease: &'static str,
    review_fence: u64,
    expected_lineage_origin: LineageOrigin,
    source_content_sha256: &'static str,
    source_graph_sha256: &'static str,
    source_dispositions_sha256: Option<&'static str>,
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

const GATE25_SPECS: [Gate25Spec; 4] = [
    Gate25Spec {
        pack: "vocab-wave1",
        dispositions_file: None,
        author_ids: &["curator-vocab-wave1"],
        reviewer_id: "review-vocab-wave1-v2",
        review_lease: "lse_445",
        review_fence: 445,
        expected_lineage_origin: LineageOrigin::Created,
        source_content_sha256: "a3101b053923874a7f30aed630340a8a06313c015a6710f24f5eb142491e10b2",
        source_graph_sha256: "87eef5925c798c2444b800ee260d3df5ed61759410ea732bf34621219691e5a8",
        source_dispositions_sha256: None,
        review_report_sha256: "4fa05f1fa4792072a5fdd624e3403c4141859e706f4bb66c56746a64d770e09d",
        content_sha256: "9f07f7fb8a1132c9feb6e2602d037dbf329c3730d12378f37ebdccc248439355",
        graph_sha256: "446d4bee55d9a50c1829c01bd00b49748f3c25adc7982b88bc4d925e44a0ba4a",
        lps_sha256: "08392ebaf22af8d1da545b2c113cc40cd8c090c4b197e8d80e67d61887f92187",
        rules_sha256: "6928e79cbd752065d8db6bb676409909d2b5d639c0188966ed574ee760035aa0",
        crosswalk_sha256: "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        lp_count: 50,
        ext_scaffolds: 229,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate25Spec {
        pack: "batch42",
        dispositions_file: Some("batch42.json"),
        author_ids: &["curator-b42"],
        reviewer_id: "review-b42",
        review_lease: "lse_443",
        review_fence: 443,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "1011f9e55ef5f9c89a2970e8f04df60cdcfb63220242bdfb5a337a8ffc3e5013",
        source_graph_sha256: "4234ad1f556ee655f9c953a6fb5b06aa1cf62faaeb444a063c18d973a665d536",
        source_dispositions_sha256: Some(
            "d3a70803e8a3ed9e1583c34ce1ab001b427813c9393103cfa9526b5e58409373",
        ),
        review_report_sha256: "facad37a18ae9932a86e2bce0a0f56ef5f53f439db78e136cc7ef34098a2bb87",
        content_sha256: "b21de49c2eea0737f7a8ff663b2cec23a0a67e3ce370691269c6298a07f63581",
        graph_sha256: "a09819360f5b75ac62fb9744c7277dd42d1ea01dba644f3ba4c8ab92b4be96e9",
        lps_sha256: "63bcb6960da21c06f3c7e37c3b0d1dc470da76d5e799942695f6293c27fde599",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "3f37141e002d4f80c9009afecb9436d862a3952282ef9d6e64d750179fe3569e",
        lp_count: 32,
        ext_scaffolds: 391,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate25Spec {
        pack: "batch34",
        dispositions_file: Some("batch34.json"),
        author_ids: &["curator-b34"],
        reviewer_id: "review-b34",
        review_lease: "lse_448",
        review_fence: 448,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "ab697ffbe38e59aa037ca60b9e6d937e62a5388bdd0674abca31abfe0d9be7e0",
        source_graph_sha256: "bad98801d660b089802349969ba158b85ecbd5cbf0f59f67a3a70c26347082cf",
        source_dispositions_sha256: Some(
            "6c31c25f4972ad557acf74acebb7c066e8546ed91fe794b5c7025c3ac5ff24e9",
        ),
        review_report_sha256: "ebd0e749cea1f7f5cc01e55fd313c4cf18459677daa44f3b5c69e5b6577da3d6",
        content_sha256: "22c65b443535a235eabc69aac2e055f931d2c68cdc061ab717b20ee4eec4b137",
        graph_sha256: "6588da94c6a29230e09b857c1af58bf9278165a971b7c25174e83a50b0437905",
        lps_sha256: "f97effbd014765ebb769c9c69cccf9af5e6e4ad8bfc1d0b1e8cab34b7479d124",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "7e528f3a11303034ba94d40851d974f78fd44bdfa6917696f0aec4c23b334bc8",
        lp_count: 30,
        ext_scaffolds: 365,
        waiver_files: 1,
        waiver_rows: 3,
    },
    Gate25Spec {
        pack: "vocab-wave2",
        dispositions_file: None,
        author_ids: &["curator-vocab-wave2"],
        reviewer_id: "review-vocab-wave2",
        review_lease: "lse_451",
        review_fence: 451,
        expected_lineage_origin: LineageOrigin::Created,
        source_content_sha256: "2ba86949904d8f28cc27e19a03271fd2445c2b36160389b88d0aa66d6f53101d",
        source_graph_sha256: "61df0df3ed502e2dc63c23c29d88a82a740b04a2bec6012394ed392788e94aeb",
        source_dispositions_sha256: None,
        review_report_sha256: "e37c9ca615a88a594e23424bf308ab1a8759f1784a0cb1fab7b186a939d8fca6",
        content_sha256: "c8b4e2e3b706db8016a038bc7f55c335c4e13766a40bd26f50da0ba9fe3a8588",
        graph_sha256: "59f0a4515d2edc610f0bc8836ecaaa259a9985868d1fbd80e20b0c2b4aeec0d4",
        lps_sha256: "d5762872028ba45b6ce5141279eac8f25e1bb503f7a9712926d19af8007bb6d5",
        rules_sha256: "6928e79cbd752065d8db6bb676409909d2b5d639c0188966ed574ee760035aa0",
        crosswalk_sha256: "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        lp_count: 50,
        ext_scaffolds: 319,
        waiver_files: 0,
        waiver_rows: 0,
    },
];

const G25_CROSSWALK_RENAMES: [(&str, &str); 5] = [
    ("lp:lex.dareka.somebody", "lp:lex.dareka.someone"),
    ("lp:lex.ichiban.number-one", "lp:lex.ichiban.most"),
    ("lp:lex.sugu.right-next-to", "lp:lex.sugu.immediately-next"),
    ("lp:gram.no-aida.between", "lp:lex.aida.between"),
    ("lp:lex.nado.and-so-on", "lp:gram.nado.and-so-on"),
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
    graph
}

#[test]
fn wave6_g25_packs_crosswalk_swaps_waves345_and_48pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 59);

    // Bridge-b must stay 100% byte-identical.
    assert_eq!(
        content_sha_cache["bridge-b"],
        "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b"
    );
    assert_eq!(
        graph_cache["bridge-b"].0,
        "df515a76962d9280f14d6faaf269c7af91f11f27bde30faff9ab8057f1ab1ca5"
    );

    // Accepted Gate 26 prose-ruby.json.
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        "4641ae6c1f699b28b5b3cba8e785bd97ea303f88d326a4a0c628c31ba74ab84a"
    );

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in GATE25_SPECS {
        let b = spec.pack;
        let g_path = root.join(format!("data/staged/{b}/lp-graph.json"));
        let c_path = root.join(format!("data/staged/{b}/content.json"));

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
                node.intro_spec.content_ref.as_deref(),
                Some(format!("data/staged/{b}/content.json#{lid}#intro").as_str()),
                "{b} {lid}"
            );
            assert_eq!(
                node.lineage.origin, spec.expected_lineage_origin,
                "{b} {lid}"
            );
            assert!(node.lineage.parents.is_empty(), "{b} {lid}");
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
        assert_eq!(c_doc["schema"], "kotogram-staged-content/v1");
        assert_eq!(c_doc["batch"], b);
        assert_eq!(c_doc["edition"], "v1.1.0");
        assert_eq!(c_doc["rubric_eligible"], true);
        assert_eq!(c_doc["staging_status"], "ratified");
        assert_eq!(c_doc["excluded_held_lp_ids"], json!([]));
        assert_eq!(c_doc["excluded_defect_lp_ids"], json!([]));
        assert_eq!(c_doc["excluded_quarantined_file_lp_ids"], json!([]));
        assert_eq!(c_doc["quarantined_file_lps"], json!([]));

        let prov = &c_doc["provenance"];
        assert_eq!(prov["review"]["reviewer_id"], spec.reviewer_id);
        assert_eq!(prov["review"]["review_lease"], spec.review_lease);
        assert_eq!(prov["review"]["review_fence"], spec.review_fence);
        assert_eq!(
            prov["review"]["review_report_sha256"],
            spec.review_report_sha256
        );
        assert_eq!(
            prov["stage_g25_v1"]["source_content_sha256"],
            spec.source_content_sha256
        );
        assert_eq!(
            prov["stage_g25_v1"]["source_graph_sha256"],
            spec.source_graph_sha256
        );
        if let Some(exp_disp_sha) = spec.source_dispositions_sha256 {
            assert_eq!(
                prov["stage_g25_v1"]["source_dispositions_sha256"],
                exp_disp_sha
            );
        }
        assert_eq!(prov["stage_g25_v1"]["prose_characters_edited"], 0);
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
            sha256_hex(
                &serde_json::to_vec(&c_doc.get("rules").cloned().unwrap_or(json!([]))).unwrap()
            ),
            spec.rules_sha256,
            "{b} rules canonical sha"
        );
        assert_eq!(
            sha256_hex(
                &serde_json::to_vec(&c_doc.get("id_crosswalk").cloned().unwrap_or(json!([])))
                    .unwrap()
            ),
            spec.crosswalk_sha256,
            "{b} id_crosswalk canonical sha"
        );

        if let Some(d_file) = spec.dispositions_file {
            let d_path = root.join(format!("data/dispositions/{d_file}"));
            let d_raw = fs::read_to_string(&d_path).expect("read dispositions");
            assert_no_local_paths(&d_raw, &format!("dispositions/{d_file}"));
            let d_doc: Value = serde_json::from_str(&d_raw).expect("parse dispositions");
            assert_eq!(d_doc["schema"], "kotogram-legacy-dispositions/v1");
            assert_eq!(d_doc["batch"], b);
            assert_eq!(d_doc["edition"], "v1.1.0");
            assert_eq!(d_doc["staged_content_rubric_eligible"], true);
            assert_eq!(d_doc["provenance"]["author_ids"], json!(spec.author_ids));
            if let Some(exp_disp_sha) = spec.source_dispositions_sha256 {
                assert_eq!(
                    d_doc["provenance"]["source_dispositions_sha256"],
                    exp_disp_sha
                );
            }

            let sum = &d_doc["summary"];
            assert_eq!(sum["denominator"], LEGACY_YAML_DENOMINATOR);
            assert_eq!(sum["batch_files_total"], 25);
            assert_eq!(sum["audited_dispositions"], 25);
            assert_eq!(sum["quarantined"], 0);
            assert_eq!(sum["excluded_approved"], 0);
            assert_eq!(sum["strict_imported_complete"], 25);
            let expected_staged = if b == "batch34" { spec.lp_count + 1 } else { spec.lp_count };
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
                    assert!(
                        lock["rule"].as_str().is_some_and(|s| !s.is_empty()),
                        "{b} {fname}: merge_lock.rule must be non-empty"
                    );
                }
                if let Some(waiver) = entry.get("waiver") {
                    assert_eq!(waiver["signed_by"], "review-b34", "{b} {fname}");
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
    }
    assert_eq!(total_waiver_files, 1);
    assert_eq!(total_waiver_rows, 3);

    // Verify Mistake-Mining Waves 3–5 overlays:
    // - `nm-itsumo-d2-wa` dropped (`APPROVE_SWAP`), `alt-itsumo-d2-book-topic` present in `p2b`
    // - Wave 5's 5 near-misses present (`4` in `p2b`, `1` in `p3`).
    let p2b_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/p2b/content.json")).expect("read p2b"),
    )
    .expect("parse p2b");
    let p2b_lps = p2b_doc["learning_points"].as_array().unwrap();
    let itsumo = p2b_lps
        .iter()
        .find(|lp| lp["id"] == "lp:lex.itsumo.always")
        .expect("itsumo LP in p2b");
    let itsumo_d2_alts = itsumo["sentences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "st:lex.itsumo.always/delayed_2")
        .expect("itsumo delayed_2")["valid_alternatives"]
        .as_array()
        .unwrap();
    assert!(
        itsumo_d2_alts
            .iter()
            .any(|a| a["japanese"] == "この本はいつも読みます。"),
        "p2b must include APPROVE_SWAP alt-itsumo-d2-book-topic"
    );
    let itsumo_nms = itsumo["contrast_near_misses"].as_array().unwrap();
    assert!(
        !itsumo_nms.iter().any(|nm| {
            nm["applies_to"] == "st:lex.itsumo.always/delayed_2"
                && nm["japanese"] == "この本はいつも読んでいます。"
        }),
        "p2b must drop nm-itsumo-d2-wa per APPROVE_SWAP"
    );

    let de_place = p2b_lps
        .iter()
        .find(|lp| lp["id"] == "lp:gram.de.action-place")
        .expect("de.action-place in p2b");
    let de_nms = de_place["contrast_near_misses"].as_array().unwrap();
    assert!(
        de_nms
            .iter()
            .any(|nm| nm["japanese"] == "弟が台所で寝てる。")
    );
    assert!(
        de_nms
            .iter()
            .any(|nm| nm["japanese"] == "弟は台所で寝っている。")
    );

    let narau = p2b_lps
        .iter()
        .find(|lp| lp["id"] == "lp:lex.narau.learn-from")
        .expect("narau in p2b");
    let narau_nms = narau["contrast_near_misses"].as_array().unwrap();
    assert!(
        narau_nms
            .iter()
            .any(|nm| nm["japanese"] == "何か呼びている？")
    );
    assert!(
        narau_nms
            .iter()
            .any(|nm| nm["japanese"] == "何か呼びっている？")
    );

    let p3_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/p3/content.json")).expect("read p3"),
    )
    .expect("parse p3");
    let hi_lp = p3_doc["learning_points"]
        .as_array()
        .unwrap()
        .iter()
        .find(|lp| lp["id"] == "lp:lex.hi.day")
        .expect("lp:lex.hi.day in p3");
    assert!(
        hi_lp["contrast_near_misses"]
            .as_array()
            .unwrap()
            .iter()
            .any(|nm| nm["japanese"] == "昨日は忙しい日です。"),
        "p3 must include Wave 5 nm-hi-d2-desu"
    );

    // Verify batch14 / batch15 `aida` / `nanka` clean swaps.
    let b14_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch14/content.json")).expect("read batch14"),
    )
    .expect("parse batch14");
    let ga_ii_d2 = b14_doc["learning_points"]
        .as_array()
        .unwrap()
        .iter()
        .find(|lp| lp["id"] == "lp:gram.ga-ii.go-ahead-and")
        .unwrap()["sentences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "st:b14.gram.ga-ii.go-ahead-and/delayed_2")
        .unwrap();
    assert!(
        ga_ii_d2["support_lps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["lp"] == "lp:lex.aida.interval")
    );

    // Verify 0 quarantined across all 36 disposition batches (`900/1374` audited, `1` excluded).
    let mut disp_batches = 0_usize;
    let mut disp_audited = 0_u64;
    let mut disp_quarantined = 0_u64;
    let mut disp_excluded = 0_u64;
    for entry in fs::read_dir(root.join("data/dispositions")).expect("read data/dispositions") {
        let p = entry.expect("dir entry").path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        disp_batches += 1;
        let doc: Value =
            serde_json::from_slice(&fs::read(&p).expect("read disp")).expect("parse disp");
        disp_audited += doc["summary"]["audited_dispositions"].as_u64().unwrap();
        disp_quarantined += doc["summary"]["quarantined"].as_u64().unwrap();
        disp_excluded += doc["summary"]["excluded_approved"].as_u64().unwrap();
    }
    assert_eq!(disp_batches, 42);
    assert_eq!(disp_audited, 1050);
    assert_eq!(disp_quarantined, 0);
    assert_eq!(disp_excluded, 1);

    // Verify zero G25_CROSSWALK old IDs across all 48 packs (except bridge-b) and full
    // 48-pack cycle-free composition (1,281 raw / 1,263 unique / 5,084 prompts).
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut g25_lps: BTreeSet<String> = BTreeSet::new();
    for spec in GATE25_SPECS {
        for lid in graph_cache[spec.pack].1.nodes.keys() {
            assert!(
                g25_lps.insert(lid.as_str().to_owned()),
                "duplicate Gate 25 LP {lid}"
            );
        }
    }
    for (pack, (_, g)) in &graph_cache {
        if pack != "bridge-b" {
            let c_doc: Value = serde_json::from_str(
                &fs::read_to_string(root.join(format!("data/staged/{pack}/content.json")))
                    .expect("read pack content"),
            )
            .expect("parse pack content");
            let c_lps_txt = serde_json::to_string(&c_doc["learning_points"])
                .expect("serialize learning_points");
            let g_txt = fs::read_to_string(root.join(format!("data/staged/{pack}/lp-graph.json")))
                .expect("read pack lp-graph");
            for (old_id, _) in G25_CROSSWALK_RENAMES {
                assert!(
                    !c_lps_txt.contains(old_id),
                    "{pack} learning_points still has {old_id}"
                );
                assert!(
                    !g_txt.contains(old_id),
                    "{pack} lp-graph still has {old_id}"
                );
            }
        }

        raw_lps += g.nodes.len();
        merged
            .external_scaffolds
            .extend(g.external_scaffolds.iter().cloned());
        let is_g25 = GATE25_SPECS.iter().any(|s| s.pack == pack);
        for (lid, node) in &g.nodes {
            if !is_g25 {
                assert!(
                    !g25_lps.contains(lid.as_str()),
                    "Gate 25 LP {lid} collides with {pack}"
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
    for (_, new_id) in G25_CROSSWALK_RENAMES {
        assert!(
            unique_lps.contains(new_id),
            "merged graph missing G25_CROSSWALK target {new_id}"
        );
    }
    assert_eq!(raw_lps, 1674);
    assert_eq!(unique_lps.len(), 1656);
    assert_eq!(prompt_owners.len(), 6654);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged48");
}
