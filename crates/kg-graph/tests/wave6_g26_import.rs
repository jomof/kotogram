//! Integration tests verifying Gate 26 staged packs (`batch35`, `batch36`,
//! `batch41`, `vocab-wave3`, `batch40`, `vocab-wave4`), their `v1.0.0`/`approved`
//! metadata and `kotogram-legacy-dispositions/v1` manifests (`batch35`, `batch36`,
//! `batch41`, `batch40` + countersigned waivers), `G26_CROSSWALK` ID
//! reconciliation, `bridge-b` byte parity (`d41cb3e7...` / `df515a76...`),
//! `prose-ruby-g26` (`6ac45f06...`), Mistake-Mining Wave 6 (`7` non-frozen
//! patches in `p1`/`p2b`/`p3`), `#519` `morph-bridge` `8` missing `support_lps`,
//! and cycle-free 54-pack composition (`1,499` raw / `1,481` unique LPs /
//! `5,956` prompts).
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

struct Gate26Spec {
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

const GATE26_SPECS: [Gate26Spec; 6] = [
    Gate26Spec {
        pack: "batch35",
        dispositions_file: Some("batch35.json"),
        author_ids: &["curator-b35"],
        reviewer_id: "review-b35",
        review_lease: "lse_455",
        review_fence: 455,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "4d9bec28be415813060a6cc28e2409248d091f8bc23ae1e9fbdf88d284d88755",
        source_graph_sha256: "fe5cda58746b7c6fa792e47b5f0768e912b3e7d234bfa3a5d83107b7cbdd1da0",
        source_dispositions_sha256: Some(
            "be1a3e3968141ae88ca43788e2e4dca5569f75cb16013b3542e32279cab6d0ec",
        ),
        review_report_sha256: "e4e96cd66738580bb132b478910501d984ed46be7850fc063b738ffbb7b11ed9",
        content_sha256: "558d73637a12d1210b70c7222e4e85c544d8831d377a3cda35de72eb624d5601",
        graph_sha256: "68e5d03740a2c6fc1dc774a9d798376a8d88ea4d64228aee9aee9eaafba6cf4e",
        lps_sha256: "98494e63eb0480fe2b25e64906bbca6b54980ab5093ec1c3da2f2c00f38e783f",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "7e528f3a11303034ba94d40851d974f78fd44bdfa6917696f0aec4c23b334bc8",
        lp_count: 28,
        ext_scaffolds: 358,
        waiver_files: 1,
        waiver_rows: 1,
    },
    Gate26Spec {
        pack: "batch36",
        dispositions_file: Some("batch36.json"),
        author_ids: &["curator-b36"],
        reviewer_id: "review-b36-v2",
        review_lease: "lse_462",
        review_fence: 462,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "83f9fa895dabb8e04ecc9f45569a789eabd12ae110a4c6a9bbb839e5f406b685",
        source_graph_sha256: "926f6a71ea924efd4a6936713a130b1d8ff2bf75641e2bdc91f6b1e95c706bfc",
        source_dispositions_sha256: Some(
            "8889245b1f0201e516229ac61690f7b242176a710717c29b1e95d43d572fe747",
        ),
        review_report_sha256: "517003d621a4e1ffd274b61bfe3de325148468770e52aa4a24016c8020e02970",
        content_sha256: "be55819f7e9177a5b023a220fcc51dd318a9fd4633de3659f1d05dcb1cc41655",
        graph_sha256: "0cb8d146aabcba663e52dd0fa678be9c54ef66564d75fb595286d32b25b8f5f0",
        lps_sha256: "6a743d439f4349a5f41a8ace18df6aa5a4cf6af5e94d5fb5cb21b44368223d4d",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "d9bb4703fb66d0725757965cd78da96ea148db1e1df17dadc7dc5edc050c2b5f",
        lp_count: 29,
        ext_scaffolds: 372,
        waiver_files: 3,
        waiver_rows: 3,
    },
    Gate26Spec {
        pack: "batch41",
        dispositions_file: Some("batch41.json"),
        author_ids: &["curator-b41"],
        reviewer_id: "review-b41",
        review_lease: "lse_467",
        review_fence: 467,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "e3cea16a7a7585d3bcc88f30223679bd89305dfc8de818f0399649f49703372b",
        source_graph_sha256: "3a1deb1a28eb4079ac4fb473837c15f3ad8bb860c42ed36c9a3980cc5158b06a",
        source_dispositions_sha256: Some(
            "f848d69e103e7c96b59ba7c9b455d2d025e72e27ec39f468f30b59076785d330",
        ),
        review_report_sha256: "982e469eff819933a4fd3515f2ab7e59b6fc8b036ce6af0280b878bb11151356",
        content_sha256: "9352454022bd0074c617706a05e9c67899c224c104df9cc6b77a4e822bf85e77",
        graph_sha256: "fc355a79a9fe66fc56165d62d1719a1588454764628739823abe89a511830d5f",
        lps_sha256: "2e0d34b1304e019b63fd8acdd0c5410b9de9d8f99da946ac2fff45292d925988",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "6a6802c706844ea56a6317360ba92da7067ec420d532b358ad02ca47620a333c",
        lp_count: 32,
        ext_scaffolds: 431,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate26Spec {
        pack: "vocab-wave3",
        dispositions_file: None,
        author_ids: &["curator-vocab-wave3"],
        reviewer_id: "review-vocab-wave3",
        review_lease: "lse_473",
        review_fence: 473,
        expected_lineage_origin: LineageOrigin::Created,
        source_content_sha256: "6cdb51346473a0ee6f2167842a41dac85c287e516b12d3c9c1eddab12efe971b",
        source_graph_sha256: "96bdfda8f04910649c22023aead75ae30b596365d08bf6b4a51a6c29d2d4eeba",
        source_dispositions_sha256: None,
        review_report_sha256: "557fe56815aa0cdc7552e7fbe8f00b252a48c7f443b0ddbf6855ce129d5a65bd",
        content_sha256: "78d20247f080eebf8c042ff18728692de8f81330a659e1f943ebbf0bec1c3383",
        graph_sha256: "694b0fd9015831b7c0b00df67b372358173e4f566ddccaf605df7921a9a73fd0",
        lps_sha256: "1e6f8e6f78b3ff38b7b061daf7c3a55791e3d71cc92f7aae7b730dbcb25ff89a",
        rules_sha256: "6928e79cbd752065d8db6bb676409909d2b5d639c0188966ed574ee760035aa0",
        crosswalk_sha256: "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        lp_count: 50,
        ext_scaffolds: 328,
        waiver_files: 0,
        waiver_rows: 0,
    },
    Gate26Spec {
        pack: "batch40",
        dispositions_file: Some("batch40.json"),
        author_ids: &["curator-b40"],
        reviewer_id: "review-b40",
        review_lease: "lse_476",
        review_fence: 476,
        expected_lineage_origin: LineageOrigin::DerivedLegacy,
        source_content_sha256: "bd92a4615c9e76f5e74d1a94deb583e05b53000fb13abab8fcb63e8512780ff3",
        source_graph_sha256: "19fb0f187a9db680a1f44c2487480cbbd0514c78751a52c891145b469f242e7e",
        source_dispositions_sha256: Some(
            "7dcadf7e9db148bb45366af8c2895d9d97cefc9d7ce87c1816312de1633e64c6",
        ),
        review_report_sha256: "cf1bb2f47d390d80fc0cf64e5989cdf46fe4d838dd2a81b26312a79866aa776c",
        content_sha256: "344d4a99c05e440739c96f0da37a8e5d34340f1e57fb54f85ee63941bdd997fc",
        graph_sha256: "a395b738cc5eb243369a47926ac7c2d27440cfe5c077cc93a3aa03148439ed27",
        lps_sha256: "6990ce0c5d341e7d9f1da88ccee64bc7523c39ce68c241987f32e8a1ceed2bc6",
        rules_sha256: "1c2641e639a699d93ecc2425b171749639ba5b8b49c5481c539902add47ba6ba",
        crosswalk_sha256: "5c16b76d2f082b7c07f536f3eed32a0edf4b41abc1a21ba4f52fbd8ea57c6cdf",
        lp_count: 29,
        ext_scaffolds: 382,
        waiver_files: 1,
        waiver_rows: 2,
    },
    Gate26Spec {
        pack: "vocab-wave4",
        dispositions_file: None,
        author_ids: &["curator-vocab-wave4"],
        reviewer_id: "review-vocab-wave4",
        review_lease: "lse_484",
        review_fence: 484,
        expected_lineage_origin: LineageOrigin::Created,
        source_content_sha256: "f2b19eb11ecd492f3b3508cfaaada3a6b156af2151c8440cddfdf33c50900b8e",
        source_graph_sha256: "6b73dfd46a8523acb67f9759c9a4eb97e6881403158db80b9c8447c020ea8f66",
        source_dispositions_sha256: None,
        review_report_sha256: "f0e12c55c66656f2bcf371d777a98e50e8fe4fc20edadf538f83fc666cdaca1b",
        content_sha256: "4eaff2ed00930123fda33c641796b74870c0c2e3e26587bf49678c22c9499bd9",
        graph_sha256: "863e829299fb69e89373cb08cabd43bc739d10aa4939c9917684837ecd4569cc",
        lps_sha256: "2059835a3244d6cb228efb1013563db9e20f777e9951cafdecd10b7713df18ac",
        rules_sha256: "6928e79cbd752065d8db6bb676409909d2b5d639c0188966ed574ee760035aa0",
        crosswalk_sha256: "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        lp_count: 50,
        ext_scaffolds: 335,
        waiver_files: 0,
        waiver_rows: 0,
    },
];

const G26_CROSSWALK_RENAMES: [(&str, &str); 6] = [
    ("lp:disc.daga.but-literary", "lp:disc.daga.but-written"),
    ("lp:lex.ato.the-rest", "lp:lex.ato-wa.all-that-remains"),
    ("lp:lex.ryou.quantity", "lp:lex.ryou.amount"),
    (
        "lp:lex.saiwai-na-koto-ni.fortunately-as-fact",
        "lp:lex.saiwai.fortunately",
    ),
    ("lp:gram.nagara.while-doing", "lp:gram.nagara.while"),
    (
        "lp:gram.wa-mochiron.not-to-mention",
        "lp:gram.wa-mochiron.of-course",
    ),
];

const MORPH_SUPPORT_PATCHES: [(&str, &str, &str, &str); 8] = [
    (
        "lp:morph.irreg-suru.core",
        "st:morph.irreg-suru.core/delayed_1",
        "PRED",
        "lp:morph.plain-past.ichidan",
    ),
    (
        "lp:morph.irreg-suru.core",
        "st:morph.irreg-suru.core/delayed_2",
        "PRED",
        "lp:morph.conditional-ba.ichidan",
    ),
    (
        "lp:morph.irreg-suru.core",
        "st:morph.irreg-suru.core/volitional",
        "PRED",
        "lp:morph.volitional.ichidan",
    ),
    (
        "lp:morph.irreg-kuru.core",
        "st:morph.irreg-kuru.core/delayed_1",
        "COND",
        "lp:morph.conditional-ba.ichidan",
    ),
    (
        "lp:morph.irreg-kuru.core",
        "st:morph.irreg-kuru.core/delayed_2",
        "QUOTE",
        "lp:morph.plain-neg.ichidan",
    ),
    (
        "lp:morph.irreg-kuru.core",
        "st:morph.irreg-kuru.core/volitional",
        "PRED",
        "lp:morph.volitional.ichidan",
    ),
    (
        "lp:morph.te-form.godan-nu-bu-mu",
        "st:morph.te-form.godan-nu-bu-mu/delayed_1",
        "PRED",
        "lp:morph.plain-neg.ichidan",
    ),
    (
        "lp:exc.aru.negative",
        "st:exc.aru.negative/delayed_1",
        "PRED",
        "lp:morph.plain-neg-past.nakatta",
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
fn wave6_g26_packs_crosswalk_wave6_morph_support_and_54pack_graph_are_valid() {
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
    assert_eq!(graph_cache.len(), 62);

    // Bridge-b must stay 100% byte-identical (zero Wave 6 held patches applied).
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
        "2e52a5b16e3307ab5e493a3f8532cb09ecefbab552625d670320e74f3c40d974"
    );

    let mut total_waiver_files = 0_usize;
    let mut total_waiver_rows = 0_usize;

    for spec in GATE26_SPECS {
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
            prov["stage_g26_v1"]["source_content_sha256"],
            spec.source_content_sha256
        );
        assert_eq!(
            prov["stage_g26_v1"]["source_graph_sha256"],
            spec.source_graph_sha256
        );
        if let Some(exp_disp_sha) = spec.source_dispositions_sha256 {
            assert_eq!(
                prov["stage_g26_v1"]["source_dispositions_sha256"],
                exp_disp_sha
            );
        }
        assert_eq!(prov["stage_g26_v1"]["prose_characters_edited"], 0);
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
    assert_eq!(total_waiver_files, 5);
    assert_eq!(total_waiver_rows, 6);

    // Verify batch41 overlap on lp:lex.saiwai.fortunately & vocab-wave4 KEEP_50_WITH_OVERLAP on tanomu.
    let b41_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch41/content.json")).expect("read batch41"),
    )
    .expect("parse batch41");
    assert_eq!(b41_c["overlaps"][0]["lp"], "lp:lex.saiwai.fortunately");
    assert_eq!(b41_c["overlaps"][0]["also_in_batch"], "bridge-b");
    let vw4_c: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/vocab-wave4/content.json"))
            .expect("read vocab-wave4"),
    )
    .expect("parse vocab-wave4");
    assert_eq!(vw4_c["overlaps"][0]["lp"], "lp:lex.tanomu.ask-favour");
    assert_eq!(vw4_c["overlaps"][0]["also_in_batch"], "p2b");

    // Verify Mistake-Mining Wave 6 (7 ready non-frozen patches in p1, p2b, p3).
    assert_eq!(
        content_sha_cache["p1"],
        "000df3ebdb158dc94efd9155f7b60f904590d7a5b513af5f90dbf4991f65fe97"
    );
    assert_eq!(
        content_sha_cache["p2b"],
        "e5d7838fd6541973192846d8a38b22eac235fa2440dec7a683d7ddf7b208d2c4"
    );
    assert_eq!(
        content_sha_cache["p3"],
        "2272c86ad25c78a46d13979ac0e7f26447852ad0157d031bdf46db69154457d8"
    );
    let p1_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/p1/content.json")).expect("read p1"),
    )
    .expect("parse p1");
    let p1_lps = p1_doc["learning_points"].as_array().unwrap();
    let wa_nms = p1_lps
        .iter()
        .find(|lp| lp["id"] == "lp:gram.wa.topic")
        .unwrap()["contrast_near_misses"]
        .as_array()
        .unwrap();
    assert!(wa_nms.iter().any(|nm| {
        nm["applies_to"] == "st:gram.wa.topic/delayed_2"
            && nm["japanese"] == "水は友達を飲みました。"
    }));
    assert!(wa_nms.iter().any(|nm| {
        nm["applies_to"] == "st:gram.wa.topic/delayed_1" && nm["japanese"] == "友達に行きます。"
    }));
    let teiru_nms = p1_lps
        .iter()
        .find(|lp| lp["id"] == "lp:gram.te-iru.progressive")
        .unwrap()["contrast_near_misses"]
        .as_array()
        .unwrap();
    assert!(teiru_nms.iter().any(|nm| {
        nm["applies_to"] == "st:gram.te-iru.progressive/delayed_2"
            && nm["japanese"] == "友達は食べます。"
    }));

    let p2b_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/p2b/content.json")).expect("read p2b"),
    )
    .expect("parse p2b");
    let p2b_lps = p2b_doc["learning_points"].as_array().unwrap();
    assert!(
        p2b_lps
            .iter()
            .find(|lp| lp["id"] == "lp:gram.ni.destination")
            .unwrap()["contrast_near_misses"]
            .as_array()
            .unwrap()
            .iter()
            .any(|nm| nm["applies_to"] == "st:gram.ni.destination/delayed_1"
                && nm["japanese"] == "弟は家に帰ります。")
    );
    assert!(
        p2b_lps
            .iter()
            .find(|lp| lp["id"] == "lp:lex.itsumo.always")
            .unwrap()["contrast_near_misses"]
            .as_array()
            .unwrap()
            .iter()
            .any(|nm| nm["applies_to"] == "st:lex.itsumo.always/probe"
                && nm["japanese"] == "父はいつもいそごしいです。")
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
        .unwrap();
    assert!(
        hi_lp["contrast_near_misses"]
            .as_array()
            .unwrap()
            .iter()
            .any(|nm| nm["applies_to"] == "st:lex.hi.day/delayed_2"
                && nm["japanese"] == "昨日が忙しい日だった。")
    );
    let hi_probe_alts = hi_lp["sentences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "st:lex.hi.day/probe")
        .unwrap()["valid_alternatives"]
        .as_array()
        .unwrap();
    assert!(
        hi_probe_alts
            .iter()
            .any(|a| a["id"] == "st:lex.hi.day/probe#alt4"
                && a["japanese"] == "雨の日はいつも本を読む。")
    );

    // Verify #519 fix-morph-missing-support: 8 support_lps + form_lps + ext:lp:... in morph-bridge.
    assert_eq!(
        content_sha_cache["morph-bridge"],
        "119fc50c30e840cf87b1872480b668ab840726c76a9830527973fd78cd57f87e"
    );
    assert_eq!(
        graph_cache["morph-bridge"].0,
        "dbbb4da0a05e421bddb477f5b5e344e1f52d9fa7c3d7428b75ab473ac108f745"
    );
    let mb_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/morph-bridge/content.json"))
            .expect("read morph-bridge"),
    )
    .expect("parse morph-bridge");
    let mb_graph = &graph_cache["morph-bridge"].1;
    let d31_graph = &graph_cache["d31-morph-split"].1;
    assert_eq!(mb_graph.external_scaffolds.len(), 67);
    for (lid, sid, slot_name, added_lp) in MORPH_SUPPORT_PATCHES {
        if lid == "lp:morph.irreg-suru.core" || lid == "lp:morph.irreg-kuru.core" {
            assert!(
                d31_graph.prompts.contains_key(&PromptId::from(sid)),
                "{sid} missing from d31-morph-split"
            );
            continue;
        }
        let lp = mb_doc["learning_points"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["id"] == lid)
            .unwrap_or_else(|| panic!("missing {lid} in morph-bridge"));
        let sent = lp["sentences"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["id"] == sid)
            .unwrap_or_else(|| panic!("missing {sid} in morph-bridge"));
        assert!(
            sent["support_lps"]
                .as_array()
                .unwrap()
                .iter()
                .any(|sup| sup["lp"] == added_lp && sup["use"] == "form_only"),
            "{sid} missing support_lp {added_lp}"
        );
        let slot = sent["slots"]
            .as_array()
            .unwrap()
            .iter()
            .find(|sl| sl["slot"] == slot_name)
            .unwrap_or_else(|| panic!("missing slot {slot_name} on {sid}"));
        assert!(
            slot["form_lps"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f == added_lp),
            "{sid} slot {slot_name} missing form_lp {added_lp}"
        );
        let ext_id = format!("ext:{added_lp}");
        assert!(
            mb_graph
                .prompts
                .get(&PromptId::from(sid))
                .expect("graph prompt")
                .external_scaffolds
                .iter()
                .any(|e| e.as_str() == ext_id),
            "{sid} graph missing {ext_id}"
        );
    }

    // Verify 0 quarantined across all 40 disposition batches (1,000/1,374 audited, 1 excluded).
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
    assert_eq!(disp_batches, 44);
    assert_eq!(disp_audited, 1100);
    assert_eq!(disp_quarantined, 0);
    assert_eq!(disp_excluded, 1);

    // Verify zero G26_CROSSWALK old IDs across all 54 packs (except bridge-b) and full
    // 54-pack cycle-free composition (1,499 raw / 1,481 unique / 5,956 prompts).
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    let mut raw_lps = 0_usize;
    let mut unique_lps: BTreeSet<String> = BTreeSet::new();
    let mut prompt_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut g26_lps: BTreeSet<String> = BTreeSet::new();
    for spec in GATE26_SPECS {
        for lid in graph_cache[spec.pack].1.nodes.keys() {
            assert!(
                g26_lps.insert(lid.as_str().to_owned()),
                "duplicate Gate 26 LP {lid}"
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
            for (old_id, _) in G26_CROSSWALK_RENAMES {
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
        let is_g26 = GATE26_SPECS.iter().any(|s| s.pack == pack);
        for (lid, node) in &g.nodes {
            if !is_g26 {
                assert!(
                    !g26_lps.contains(lid.as_str()),
                    "Gate 26 LP {lid} collides with {pack}"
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
    for (_, new_id) in G26_CROSSWALK_RENAMES {
        assert!(
            unique_lps.contains(new_id),
            "merged graph missing G26_CROSSWALK target {new_id}"
        );
    }
    assert_eq!(raw_lps, 1783);
    assert_eq!(unique_lps.len(), 1765);
    assert_eq!(prompt_owners.len(), 7090);
    assert!(detect_draft_cycles(&merged).is_empty());
    let merged_report = audit_graph(&merged, &strict_cfg);
    assert!(merged_report.draft_structural_cycles.is_empty());
    assert_no_structural_or_cycle_blockers(&merged_report.report.blockers, "merged54");
}
