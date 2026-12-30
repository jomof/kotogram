//! Integration tests verifying the staged Bridge-B `kotogram-lp/v1` graph and
//! verbatim companion `content.json` import.
//!
//! Kept in `kg-graph` (mirroring `support_packs_import.rs` and
//! `batch0_import.rs`..`batch2_import.rs`) so zero `Cargo.toml` or `Cargo.lock`
//! edits are required and all checks run cleanly offline without referencing
//! local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, IntroStatus,
    LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, RegisterGating, SCHEMA_VERSION,
    audit_graph_file,
};
use serde_json::{Value, json};

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

const EXPECTED_CONTENT_TOP_KEYS: [&str; 15] = [
    "batch",
    "dispositions_ref",
    "edition",
    "excluded_held_lp_ids",
    "graph_ref",
    "id_crosswalk",
    "learning_points",
    "overlaps",
    "provenance",
    "quarantined_lps",
    "rubric_eligible",
    "rules",
    "schema",
    "source_schema",
    "staging_status",
];

const SOURCE_CONTENT_SHA256: &str =
    "a9ede436b22e2daf3a9e9a04295181fb20f1b550c0258a666983469839ad7c24";
const REVIEW_VERDICTS_SHA256: &str =
    "7d0330675e8b238377c7fed0224a63e48cad4a3f7b355b410eafeecdd84a4567";
const REVIEW_REPORT_SHA256: &str =
    "e2b1149db1e61088da2606e9815e9574707a882df50bd7a49702597aca165d56";
const EXPECTED_RULES_SHA256: &str =
    "c2ff473b6b551508a3b4d961d456fe6e1fbf95580b0ee653106b353d282dc99a";
const EXPECTED_LPS_SHA256: &str =
    "8edd4225ae7899c1949b62751df63929f0db4cbd6312ce5d560472dc1942b75c";

const EXPECTED_UPSTREAM_COMPLETES_SHA256: [&str; 6] = [
    "090ac3751cb6b3dddfdda2e9e58f48c40da449c3bc896b057c39026d1926abde",
    "bb03a638a03706790b2f5a20cb22efea9152704a843d61d2301027b53a2512b3",
    "80f397df7062bb37b6c1e49d9d88b9a3f2c668b894dcfcb47ad7065563236312",
    "4cf63fa82c71e3e2dfa7068d59f8288d9df8c78b5965bb663140fced34f64aac",
    "da0d803e4c990c29afb92ff5422ca930417cdbdced1ed5e6c1be39ef839a2e6b",
    "ace6c2f06c1f67abf1f281cb5779633d62c751915035a264e09861a662022218",
];

const EXPECTED_HELD_IDS: [&str; 4] = [
    "lp:gram.darou.probably",
    "lp:lex.number-fun.minutes",
    "lp:lex.saiwai.fortunately",
    "lp:morph.copula.de-aru.formal-written",
];

const HELD_VERDICT_SENTENCE_TEXTS: [&str; 4] = [
    "友達は来るだろう。",
    "二十分踊りました。",
    "父は先生であった。",
    "幸い、明日は雨ではありません。",
];

const HELD_LP_SIBLING_SENTENCE_TEXTS: [&str; 12] = [
    "明日も雨だろう。",
    "先生は忙しいだろう。",
    "先生は明日は雨だろうと言いました。",
    "十五分です。",
    "三十分待ったよ。",
    "五分だけ寝た。",
    "水は薬である。",
    "雨の日は本の日である。",
    "この本は先生であり、友達である。",
    "幸い、父が来ました。",
    "幸い、薬がありました。",
    "幸い、友達が待ってくれました。",
];

const BRIDGE_B_PINS: [LpPin; 11] = [
    LpPin {
        id: "lp:lex.nani.what",
        sha256: "58f6fa0d5929ee442510c51a929fe60558a6f2d35b18669eb0f09eb6e6a19afd",
        strings: 563,
        chars: 6673,
    },
    LpPin {
        id: "lp:lex.aru.exist",
        sha256: "6e363374d508f002eec5949f5104312ae1c8ed580bcfaffa58ddad3ba7cf9e52",
        strings: 558,
        chars: 6932,
    },
    LpPin {
        id: "lp:gram.mo.also",
        sha256: "c3ed9c1777c496e87d4f6355253cc19a0473e2eda0171df1d83670ae3b25fdde",
        strings: 532,
        chars: 6456,
    },
    LpPin {
        id: "lp:gram.dake.only",
        sha256: "5c5fbe47c07201b145e3da187d33e4155fded19c1c7ce9dcfb89270bddd487cf",
        strings: 629,
        chars: 7633,
    },
    LpPin {
        id: "lp:lex.suru.do",
        sha256: "0a27559e2e6736a9516639de0b81b1a9f3383920aafe9eb1963f9cbcf11aa8dc",
        strings: 684,
        chars: 8469,
    },
    LpPin {
        id: "lp:gram.ni.static-existence",
        sha256: "003af08aaff391c1bafb0d48b4a83ed4f94123a8881279ce19b593e804d4a021",
        strings: 771,
        chars: 9336,
    },
    LpPin {
        id: "lp:gram.nakereba.if-not",
        sha256: "ac0f4fb9ece217f10e3f62fbc41baf303c9f51ebd64332eb3799b48418c0b376",
        strings: 764,
        chars: 9884,
    },
    LpPin {
        id: "lp:gram.ka.embedded-question",
        sha256: "79e90e660963db2dae8a96c53f837028040fed0a922ca0568abe434dee1f50dc",
        strings: 817,
        chars: 10350,
    },
    LpPin {
        id: "lp:gram.no.question",
        sha256: "e01f82280012157da602532e64f14036fe656113aa28838e2163e87d570a7f14",
        strings: 594,
        chars: 7312,
    },
    LpPin {
        id: "lp:gram.to-iu.called",
        sha256: "5c9a510109be7714e3a7e66db4fca362523f8184e465df6c12ef7ae30b596063",
        strings: 752,
        chars: 9011,
    },
    LpPin {
        id: "lp:gram.te-kureru.favour",
        sha256: "e9da43493b6107e984e060be9b43aae9af2bcf39b9e0c11cfa004500e489fcc0",
        strings: 681,
        chars: 10054,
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
}

fn assert_no_held_sentences(raw: &str, label: &str) {
    for text in HELD_VERDICT_SENTENCE_TEXTS
        .iter()
        .chain(HELD_LP_SIBLING_SENTENCE_TEXTS.iter())
    {
        assert!(
            !raw.contains(text),
            "{label}: held LP sentence text leaked: {text}"
        );
    }
}

fn count_strings_and_chars(value: &Value) -> (usize, usize) {
    match value {
        Value::String(s) => (1, s.chars().count()),
        Value::Array(items) => items.iter().fold((0, 0), |(sc, cc), item| {
            let (s, c) = count_strings_and_chars(item);
            (sc + s, cc + c)
        }),
        Value::Object(map) => map.values().fold((0, 0), |(sc, cc), item| {
            let (s, c) = count_strings_and_chars(item);
            (sc + s, cc + c)
        }),
        Value::Null | Value::Bool(_) | Value::Number(_) => (0, 0),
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

fn load_and_roundtrip_graph(path: &Path) -> (String, LpGraph) {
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
    (raw, graph)
}

#[test]
fn bridge_b_staged_graph_and_content_are_valid_and_verbatim() {
    let root = repo_root();
    let graph_path = root.join("data/staged/bridge-b/lp-graph.json");
    let (graph_raw, graph) = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.0.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 11);
    assert_eq!(graph.prompts.len(), 44);
    assert_eq!(graph.external_scaffolds.len(), 62);
    assert_no_held_sentences(&graph_raw, "bridge-b lp-graph.json");

    for held in EXPECTED_HELD_IDS {
        let slug = held.strip_prefix("lp:").expect("lp prefix");
        assert!(!graph.nodes.contains_key(&LpId::from(held)), "{held}");
        assert!(!graph_raw.contains(held), "held LP id {held} in lp-graph");
        assert!(!graph_raw.contains(slug), "held LP slug {slug} in lp-graph");
        for role in ["intro", "probe", "delayed_1", "delayed_2"] {
            let sid = format!("st:{slug}/{role}");
            assert!(
                !graph.prompts.contains_key(&PromptId::from(sid.as_str())),
                "held prompt {sid} leaked"
            );
        }
    }

    let expected_morph_refs: BTreeMap<&str, Vec<&str>> = BTreeMap::from([
        (
            "lp:gram.ni.static-existence",
            vec!["morph:particles:ni_static_loc"],
        ),
        (
            "lp:gram.te-kureru.favour",
            vec!["morph:juju_matrix:te_inward"],
        ),
    ]);

    let mut actual_morph_refs: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.0.0");
        assert!(node.root.is_none(), "unexpected root on {lid}");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-witness-bridge-b"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-bridge-b (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/bridge-b/content.json#{lid}#explanation").as_str()),
            "{lid}"
        );
        let intro_pid = node
            .intro_spec
            .distinct_intro_prompt_id
            .as_ref()
            .expect("distinct_intro_prompt_id");
        assert!(graph.prompts.contains_key(intro_pid), "{intro_pid}");
        assert_eq!(node.lineage.origin, LineageOrigin::Created, "{lid}");
        assert!(node.lineage.parents.is_empty(), "{lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{lid}");
        assert_eq!(
            node.lineage.review_ticket.as_deref(),
            Some("review-witness-bridge-b:lse_96"),
            "{lid}"
        );
        assert!(node.source_provenance.is_none(), "{lid}");
        assert_eq!(
            node.register_profile.register_gating,
            RegisterGating::RequiredExact,
            "{lid}"
        );
        if !node.morphology_refs.is_empty() {
            actual_morph_refs.insert(
                lid.as_str(),
                node.morphology_refs.iter().map(|r| r.as_str()).collect(),
            );
        }
        let contract_ref = node
            .to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
            .expect("valid contract ref");
        assert!(contract_ref.rubric_points_eligible, "{lid}");
    }
    assert_eq!(actual_morph_refs, expected_morph_refs);

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid);
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        assert!(!prompt.is_holdout, "{pid}");
        assert!(!prompt.scaffolds_target, "{pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pid}");
        for ext in &prompt.external_scaffolds {
            assert!(
                graph.external_scaffolds.contains(ext),
                "{pid} missing ext {ext}"
            );
        }
    }

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit_graph_file failed for bridge-b");
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.report.summary.total_lps, 11);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "bridge-b");

    let content_raw = fs::read_to_string(root.join("data/staged/bridge-b/content.json"))
        .expect("read bridge-b content.json");
    assert_no_local_paths(&content_raw, "bridge-b content.json");
    assert_no_held_sentences(&content_raw, "bridge-b content.json");

    let doc: Value = serde_json::from_str(&content_raw).expect("parse content.json");
    let top_keys: Vec<&str> = doc
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(top_keys, EXPECTED_CONTENT_TOP_KEYS);
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-curator-support-pack/v1");
    assert_eq!(doc["batch"], "bridge-b");
    assert_eq!(doc["edition"], "v1.0.0");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["graph_ref"], "data/staged/bridge-b/lp-graph.json");
    assert_eq!(doc["dispositions_ref"], Value::Null);
    assert_eq!(doc["overlaps"], json!([]));
    assert_eq!(doc["id_crosswalk"], json!({}));
    assert_eq!(doc["excluded_held_lp_ids"], json!(EXPECTED_HELD_IDS));

    let quar = doc["quarantined_lps"]
        .as_array()
        .expect("quarantined_lps array");
    assert_eq!(quar.len(), 4);
    let quar_ids: Vec<&str> = quar
        .iter()
        .map(|q| {
            assert_eq!(q["verdict"], "hold");
            assert_eq!(q["disposition"], "hold_for_human_jp_review");
            assert_eq!(
                q["sentence_verdict_counts"],
                json!({"accept": 3, "hold": 1, "defect": 0})
            );
            q["id"].as_str().expect("quar id")
        })
        .collect();
    assert_eq!(quar_ids, EXPECTED_HELD_IDS);

    let prov = &doc["provenance"];
    assert_eq!(prov["source_content_sha256"], SOURCE_CONTENT_SHA256);
    assert_eq!(prov["review_verdicts_sha256"], REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], REVIEW_REPORT_SHA256);
    assert_eq!(prov["author_ids"], json!(["curator-bridge-b"]));
    assert_eq!(prov["reviewer_id"], "review-witness-bridge-b");
    assert_eq!(prov["reviewer_worker_role"], "review-bridge-b");
    assert_eq!(prov["review_lease"], "lse_96");
    assert_eq!(prov["review_fence"], 96);
    assert_eq!(prov["verbatim_filter_only"], true);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 11);
    assert_eq!(prov["sentences_count"], 44);
    assert_eq!(
        prov["source_provenance"]["completes_sha256"],
        json!(EXPECTED_UPSTREAM_COMPLETES_SHA256)
    );
    let pin_note = prov["upstream_pin_note"]
        .as_str()
        .expect("upstream_pin_note");
    assert!(pin_note.contains("4cf63fa8"));
    assert!(pin_note.contains("ace6c2f0"));

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("ser rules")),
        EXPECTED_RULES_SHA256
    );
    assert_eq!(count_strings_and_chars(&doc["rules"]), (16, 2007));
    let restored_lps: Vec<Value> = doc["learning_points"]
        .as_array()
        .expect("learning_points array")
        .iter()
        .map(|lp| {
            assert_eq!(lp["status"], "approved");
            let mut copy = lp.clone();
            copy["status"] = json!("staged_pending_independent_review");
            copy
        })
        .collect();
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&restored_lps).expect("ser lps")),
        EXPECTED_LPS_SHA256
    );

    let lps_str = serde_json::to_string(&doc["learning_points"]).expect("ser lps str");
    let rules_str = serde_json::to_string(&doc["rules"]).expect("ser rules str");
    for held in EXPECTED_HELD_IDS {
        let slug = held.strip_prefix("lp:").expect("lp prefix");
        assert!(
            !lps_str.contains(held),
            "held LP id {held} in learning_points"
        );
        assert!(
            !lps_str.contains(slug),
            "held LP slug {slug} in learning_points"
        );
        assert!(!rules_str.contains(held), "held LP id {held} in rules");
        assert!(!rules_str.contains(slug), "held LP slug {slug} in rules");
    }

    let lps = doc["learning_points"]
        .as_array()
        .expect("learning_points array");
    assert_eq!(lps.len(), BRIDGE_B_PINS.len());
    assert_eq!(
        count_strings_and_chars(&Value::Array(restored_lps.clone())),
        (7345, 92110)
    );

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    for ((lp, restored_lp), pin) in lps.iter().zip(restored_lps.iter()).zip(BRIDGE_B_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id, "LP order drift");
        assert!(content_lp_ids.insert(LpId::from(lid)));

        let actual_sha = sha256_hex(&serde_json::to_vec(restored_lp).expect("ser lp"));
        assert_eq!(actual_sha, pin.sha256, "canonical sha drift on {lid}");
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid].as_str(),
            Some(pin.sha256),
            "provenance sha mismatch on {lid}"
        );

        let (sc, cc) = count_strings_and_chars(restored_lp);
        assert_eq!(sc, pin.strings, "string count drift on {lid}");
        assert_eq!(cc, pin.chars, "char count drift on {lid}");
        assert_eq!(
            prov["per_lp_string_counts"][lid].as_u64(),
            Some(pin.strings as u64),
            "provenance string count mismatch on {lid}"
        );

        for sent in lp["sentences"].as_array().expect("sentences array") {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
}

#[test]
fn bridge_b_has_zero_collisions_against_all_eight_existing_staged_graphs() {
    let root = repo_root();
    let existing_packs = [
        "starter", "p1", "p2a", "p2b", "p3", "batch0", "batch1", "batch2",
    ];
    let support_packs = ["starter", "p1", "p2a", "p2b", "p3", "bridge-b"];
    let all_packs = [
        "starter", "p1", "p2a", "p2b", "p3", "bridge-b", "batch0", "batch1", "batch2",
    ];

    let (_, bridge_b) = load_and_roundtrip_graph(&root.join("data/staged/bridge-b/lp-graph.json"));
    let bb_lps: BTreeSet<&LpId> = bridge_b.nodes.keys().collect();
    let bb_prompts: BTreeSet<&PromptId> = bridge_b.prompts.keys().collect();

    for pack in existing_packs {
        let (_, g) =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        let lp_hits: Vec<&LpId> = g.nodes.keys().filter(|id| bb_lps.contains(id)).collect();
        let prompt_hits: Vec<&PromptId> = g
            .prompts
            .keys()
            .filter(|id| bb_prompts.contains(id))
            .collect();
        assert!(lp_hits.is_empty(), "LP collision with {pack}: {lp_hits:?}");
        assert!(
            prompt_hits.is_empty(),
            "prompt collision with {pack}: {prompt_hits:?}"
        );
    }

    let mut support_lps = BTreeSet::new();
    let mut support_prompts = 0_usize;
    let mut support_held = 0_usize;
    for pack in support_packs {
        let (_, g) =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        for lid in g.nodes.keys() {
            assert!(
                support_lps.insert(lid.as_str().to_owned()),
                "support LP collision: {lid} in {pack}"
            );
        }
        support_prompts += g.prompts.len();
        let c: Value = serde_json::from_str(
            &fs::read_to_string(root.join(format!("data/staged/{pack}/content.json")))
                .expect("read support content"),
        )
        .expect("parse support content");
        support_held += c["excluded_held_lp_ids"].as_array().expect("held").len();
    }
    assert_eq!(support_lps.len(), 99);
    assert_eq!(support_prompts, 396);
    assert_eq!(support_held, 14);

    let mut lp_owners: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut prompt_owners: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut raw_lp_records = 0_usize;
    for pack in all_packs {
        let (_, g) =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        raw_lp_records += g.nodes.len();
        for lid in g.nodes.keys() {
            lp_owners
                .entry(lid.as_str().to_owned())
                .or_default()
                .push(pack);
        }
        for pid in g.prompts.keys() {
            prompt_owners
                .entry(pid.as_str().to_owned())
                .or_default()
                .push(pack);
        }
    }

    let prompt_collisions: BTreeMap<&str, &Vec<&str>> = prompt_owners
        .iter()
        .filter(|(_, owners)| owners.len() > 1)
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    assert!(
        prompt_collisions.is_empty(),
        "prompt collisions across 9 graphs: {prompt_collisions:?}"
    );
    assert_eq!(prompt_owners.len(), 776);

    // Only the 4 pre-existing declared Batch 0 sentence-pooling overlaps remain.
    let lp_collisions: BTreeMap<&str, Vec<&str>> = lp_owners
        .iter()
        .filter(|(_, owners)| owners.len() > 1)
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let expected_overlaps = BTreeMap::from([
        ("lp:gram.ni.passive-agent", vec!["starter", "batch0"]),
        ("lp:gram.ni.source-giver", vec!["starter", "batch0"]),
        ("lp:gram.no.noun-link", vec!["p2a", "batch0"]),
        (
            "lp:gram.passive.adversative-indirect",
            vec!["starter", "batch0"],
        ),
    ]);
    assert_eq!(lp_collisions, expected_overlaps);
    assert_eq!(raw_lp_records, 194);
    assert_eq!(lp_owners.len(), 190);
}
