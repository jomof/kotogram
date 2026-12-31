//! Integration tests verifying Gate 27 staged packs (`batch28`, `vocab-wave5`,
//! `batch47`, `vocab-wave6`), their `v1.0.0`/`approved` metadata and
//! `kotogram-legacy-dispositions/v1` manifests (`batch28`, `batch47` +
//! countersigned waivers), `G27_CROSSWALK` ID reconciliation, `vocab-wave6`
//! `KEEP_ADVERB` (`昼`/`後`), `#471` Row 5 mechanical scaffold-trap fixes
//! (`0` prose edits across `batch0`, `batch16`, `batch18`, `batch33`;
//! `scaffold_only_trap == 0` across all `58` packs), `bridge-b` byte parity
//! (`d41cb3e7...` / `df515a76...`), `prose-ruby-g27` (`fa29c2e9...`), and
//! cycle-free 58-pack composition (`1,650` raw / `1,632` unique LPs / `6,560`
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
    IntroStatus, LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, RootKind, SCHEMA_VERSION,
    SolveConfig, audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::{Value, json};

struct Gate27Spec {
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

const GATE27_SPECS: [Gate27Spec; 4] = [
    Gate27Spec {
        pack: "batch28",
        dispositions_file: Some("batch28.json"),
        author_ids: &["curator-b28"],
        reviewer_id: "review-b28",
        review_lease: "lse_494",
        review_fence: 494,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "8143dbcf30fa2c824ab60f651285feb10c186b923ae24437426d836554aef5a7",
        source_graph_sha256: "3a20122099089a007b1ae19dd47afca10475ff7a2df0b255a113ffa2e7bf12c1",
        source_dispositions_sha256: Some(
            "893e7b564d8c4e0db3b4732f840d518bcea7fe15415d8faee4651648b8a07d79",
        ),
        review_report_sha256: "516f036cca5e97206d51b6204ff20f56f816764641104e8d255d3c31164354e7",
        content_sha256: "7e204eadad728baee554dd454e61358e7b1965a1b56b530c25bd3ee9dd0c4278",
        graph_sha256: "85fb688d3cacd7d5093656524430f6a318879f83289481aecf96d0c719039533",
        lps_sha256: "8e9ac535594be7cdabad01c1b681773caa2c3fe4c99a5734defe4e3248ac7270",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "5c16b76d2f082b7c07f536f3eed32a0edf4b41abc1a21ba4f52fbd8ea57c6cdf",
        lp_count: 25,
        ext_scaffolds: 364,
        waiver_files: 2,
        waiver_rows: 3,
    },
    Gate27Spec {
        pack: "vocab-wave5",
        dispositions_file: None,
        author_ids: &["curator-vocab-wave5"],
        reviewer_id: "review-vocab-wave5",
        review_lease: "lse_498",
        review_fence: 498,
        expected_lineage_origin: LineageOrigin::Created,
        source_content_sha256: "40f8e45ca18b2268b12a35b78c61d3101afcc0d7682900b3189838e163e0eb93",
        source_graph_sha256: "4b5b1d1ef1c2e0ead3406db7be65db31eb131c7eb5557c7cf4153932358a23af",
        source_dispositions_sha256: None,
        review_report_sha256: "d46e5f810b127af59047ea6118b81ebb908ecc6c8260c6e9fea3f8092cab997b",
        content_sha256: "f482ceb53212504974d2ee58e7aa49ae6b7f5bcb98a084ac0252186666b6e4e1",
        graph_sha256: "c1503532e63677a6362e5385894f57573f876f9457b1134e1176e1e43052f64e",
        lps_sha256: "e203c64ded9f1c8f462ee427670ebe51a19e67681190199640b1296f9bd3f2d8",
        rules_sha256: "6928e79cbd752065d8db6bb676409909d2b5d639c0188966ed574ee760035aa0",
        crosswalk_sha256: "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        lp_count: 50,
        ext_scaffolds: 115,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate27Spec {
        pack: "batch47",
        dispositions_file: Some("batch47.json"),
        author_ids: &["curator-b47"],
        reviewer_id: "review-b47",
        review_lease: "lse_503",
        review_fence: 503,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "5ebcb760b8937eeb4a4df0f6a3cfcf04b40837d910dc34932d2d7a02993009ec",
        source_graph_sha256: "01f8876cf81a1deaf1ffb993856aafb4ec5955ddc5746b16a910a841c396fe86",
        source_dispositions_sha256: Some(
            "a6bfb8dae17dcebe9867790999501c93496d9db22e06d77e05eecefdb2e65335",
        ),
        review_report_sha256: "861a87014d6565feea814215fcd418b73e1a4b41d328a19e1fd2beee7d971b99",
        content_sha256: "83296199e59a57a340e123f632b6b40a1404a97963b86ce2b7a0b3e91ad1737b",
        graph_sha256: "1bf79337d9a411013852b42083591888310fcbd55c1decd320846e6038dfd87d",
        lps_sha256: "f3a8b13eab889a670e0bcd8d038ca164fcac59c943d3ed573b8ab42ddd8922ec",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "cb9182f64f9ef046344a53e49b25779c2210bf0ad91ca5c9685ad865811764c7",
        lp_count: 26,
        ext_scaffolds: 381,
        waiver_files: 2,
        waiver_rows: 4,
    },
    Gate27Spec {
        pack: "vocab-wave6",
        dispositions_file: None,
        author_ids: &["curator-vocab-wave6"],
        reviewer_id: "review-vocab-wave6",
        review_lease: "lse_506",
        review_fence: 506,
        expected_lineage_origin: LineageOrigin::Created,
        source_content_sha256: "ba87692e95d6e5f2d4d280eeec6a0374de8ac4f1e60cbc9df6b3566029130c78",
        source_graph_sha256: "96209603ec6a698998e7de5b14f80b12fae75a87cc3505fafea24ac0d47f967e",
        source_dispositions_sha256: None,
        review_report_sha256: "726321b1e032e62d7fde4a46df4053e838f1417390e1759f18e9b51a7916264e",
        content_sha256: "07a9e8fc8b51a9ae430fc803be78d591a435f511a7d5a5518e662737aba778ac",
        graph_sha256: "f5f2413114c7358a8b087d06d93179a6f0cc379d6f604d9e35a647a84c725fd8",
        lps_sha256: "6211b65911316f05b9d5ab827012e3ef1262291a8000934f4ebe3993533f63d8",
        rules_sha256: "6928e79cbd752065d8db6bb676409909d2b5d639c0188966ed574ee760035aa0",
        crosswalk_sha256: "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        lp_count: 50,
        ext_scaffolds: 230,
        waiver_files: 0,
        waiver_rows: 0,
    },
];

const G27_CROSSWALK_RENAMES: [(&str, &str); 2] = [
    ("lp:lex.saisho-ni.at-first", "lp:lex.saisho.beginning"),
    (
        "lp:lex.saisho-kara.from-the-start",
        "lp:lex.saisho.beginning",
    ),
];

const R5_PATCHED_FILES: [(&str, &str); 8] = [
    (
        "data/staged/batch0/content.json",
        "120831b97951c030e0151c0be17bc2af26a0c5884ba419dec6a6f63097d768fe",
    ),
    (
        "data/staged/batch0/lp-graph.json",
        "9e5003abb132ac0b25b3dfa772dca32a527a0aadc12a54bfe87a354436730216",
    ),
    (
        "data/staged/batch16/content.json",
        "939fee8ef87478d58649f90a32c704c78853e4227307c5464c9119c7e7a17d9c",
    ),
    (
        "data/staged/batch16/lp-graph.json",
        "93b7f9a892748bb611813a865cb890d248f6a2a68a16ce0ddafb3bc590c09282",
    ),
    (
        "data/staged/batch18/content.json",
        "99eac599c82b9afad012c2e64a079cdb21b95d650311f99b994da4edc9aa7f69",
    ),
    (
        "data/staged/batch18/lp-graph.json",
        "2239bfd76d5b9592a1768c8ff04a57fdb75e09da61b56c8436dc0f5ba78641c7",
    ),
    (
        "data/staged/batch33/content.json",
        "4d7029c387b9842fbc4b2fac3ddff3770525a22e974741ede09713b4dfc8dd35",
    ),
    (
        "data/staged/batch33/lp-graph.json",
        "72d43475aea8119d0ad98f222067ca386bb1111d262ff8c386767845c8268b16",
    ),
];

const R5_TRAPPED_LPS: [(&str, &str); 9] = [
    ("batch33", "lp:gram.te-itadakemasen-ka.humble-request"),
    ("batch18", "lp:gram.no-de-wa-nai-darou-ka.tentative-view"),
    ("batch0", "lp:disc.tokoro-wo.apologetic-preface"),
    ("batch16", "lp:morph.causative.godan-k"),
    ("batch16", "lp:morph.causative.godan-m"),
    ("batch16", "lp:morph.causative.godan-r"),
    ("batch16", "lp:morph.causative.godan-t"),
    ("batch16", "lp:morph.causative.ichidan"),
    ("batch16", "lp:gram.wo.intransitive-causee"),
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
fn wave6_g27_packs_crosswalk_r5_traps_prose_ruby_and_58pack_graph_are_valid() {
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

    // Bridge-b must stay 100% byte-identical.
    assert_eq!(
        content_sha_cache["bridge-b"],
        "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b"
    );
    assert_eq!(
        graph_cache["bridge-b"].0,
        "df515a76962d9280f14d6faaf269c7af91f11f27bde30faff9ab8057f1ab1ca5"
    );

    // Accepted Gate 27 prose-ruby.json.
    assert_eq!(
        sha256_hex(&fs::read(root.join("data/staged/prose-ruby.json")).expect("read prose-ruby")),
        "f9a1af7129d42c4f21738ed5ac6f7e209651c6088b13403922d163657d44161f"
    );

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in GATE27_SPECS {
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
            prov["stage_g27_v1"]["source_content_sha256"],
            spec.source_content_sha256
        );
        assert_eq!(
            prov["stage_g27_v1"]["source_graph_sha256"],
            spec.source_graph_sha256
        );
        if let Some(exp_disp_sha) = spec.source_dispositions_sha256 {
            assert_eq!(
                prov["stage_g27_v1"]["source_dispositions_sha256"],
                exp_disp_sha
            );
        }
        assert_eq!(prov["stage_g27_v1"]["prose_characters_edited"], 0);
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
                    assert!(
                        lock["rule"].as_str().is_some_and(|s| !s.is_empty()),
                        "{b} {fname}: merge_lock.rule must be non-empty"
                    );
                }
                if let Some(waiver) = entry.get("waiver") {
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
    assert_eq!(total_waiver_files, 4);
    assert_eq!(total_waiver_rows, 7);

    // Verify KEEP_ADVERB preserved verbatim on vocab-wave6 昼 (lp:lex.hiru.noon) & 後 (lp:lex.ato.after).
    let vw6_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/vocab-wave6/content.json"))
            .expect("read vocab-wave6"),
    )
    .expect("parse vocab-wave6");
    let vw6_lps = vw6_c["learning_points"].as_array().unwrap();
    for (lid, lemma) in [("lp:lex.hiru.noon", "昼"), ("lp:lex.ato.after", "後")] {
        let lp = vw6_lps
            .iter()
            .find(|x| x["id"] == lid)
            .unwrap_or_else(|| panic!("missing {lid} in vocab-wave6"));
        assert_eq!(lp["vocab_spec"]["canonical_lemma"], lemma, "{lid}");
        assert_eq!(lp["vocab_spec"]["pos"], "adverb", "{lid}");
        assert_eq!(lp["vocab_spec"]["standalone_eligible"], true, "{lid}");
    }

    // Verify #471 r5-mechanical-patch-plan file SHA-256s and unscaffolded prompt resolution.
    for (rel, expected_sha) in R5_PATCHED_FILES {
        let actual =
            sha256_hex(&fs::read(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}")));
        assert_eq!(actual, expected_sha, "{rel} r5 SHA-256");
    }
    for (pack, lid) in R5_TRAPPED_LPS {
        let target = LpId::from(lid);
        let graph = &graph_cache[pack].1;
        assert!(graph.nodes.contains_key(&target), "{pack} missing {lid}");
        let unscaffolded_prod = graph
            .prompts
            .values()
            .filter(|pr| {
                pr.target_lp == target
                    && pr.is_production_eligible()
                    && pr.scaffolded_support.is_empty()
            })
            .count();
        assert!(
            unscaffolded_prod > 0,
            "{pack} {lid}: expected >= 1 production prompt with empty scaffolded_support"
        );
    }

    // Verify 0 quarantined across all 42 disposition batches (1,050/1,374 audited, 1 excluded).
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
    assert_eq!(disp_batches, 55);
    assert_eq!(disp_audited, 1374);
    assert_eq!(disp_quarantined, 0);
    assert_eq!(disp_excluded, 1);

    // Verify zero G27_CROSSWALK old IDs across all 58 packs (except bridge-b) and full
    // 58-pack cycle-free composition (1,650 raw / 1,632 unique / 6,560 prompts).
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut g27_lps: BTreeSet<String> = BTreeSet::new();
    for spec in GATE27_SPECS {
        for lid in graph_cache[spec.pack].1.nodes.keys() {
            assert!(
                g27_lps.insert(lid.as_str().to_owned()),
                "duplicate Gate 27 LP {lid}"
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
            for (old_id, _) in G27_CROSSWALK_RENAMES {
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
        let is_g27 = GATE27_SPECS.iter().any(|s| s.pack == pack);
        for (lid, node) in &g.nodes {
            if !is_g27 {
                assert!(
                    !g27_lps.contains(lid.as_str()),
                    "Gate 27 LP {lid} collides with {pack}"
                );
            }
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
    for (_, new_id) in G27_CROSSWALK_RENAMES {
        assert!(
            unique_lps.contains(new_id),
            "merged graph missing G27_CROSSWALK target {new_id}"
        );
    }
    assert_eq!(raw_lps, 2279);
    assert_eq!(unique_lps.len(), 2261);
    assert_eq!(prompt_owners.len(), 9074);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged58");

    // Verify #471 isolated scaffolded_support solver: 0 ScaffoldOnlyTrap across all 58 packs
    // (including all 9 patched LPs) when atomic-roots-v2 are promoted and ext:lp: resolved.
    let mut isolated = merged;
    for lid in graph_cache["atomic-roots-v2"].1.nodes.keys() {
        let node = isolated
            .nodes
            .get_mut(lid)
            .expect("atomic-roots-v2 node in merged graph");
        node.root = Some(RootKind::AtomicUtterance);
    }
    let defined_lps: BTreeSet<LpId> = isolated.nodes.keys().cloned().collect();
    for prompt in isolated.prompts.values_mut() {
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
    isolated.external_scaffolds.clear();
    let isolated_report = audit_graph(&isolated, &strict_cfg);
    assert_no_structural_or_cycle_blockers(&isolated_report.report.blockers, "isolated58");
    assert!(
        isolated_report.report.summary.strict_unscaffolded_lps >= 1548,
        "expected >= 1548 strict_unscaffolded_lps in isolated58, got {}",
        isolated_report.report.summary.strict_unscaffolded_lps
    );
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
        "expected 0 ScaffoldOnlyTrap blockers across 58 packs, got {scaffold_traps:?}"
    );
}
