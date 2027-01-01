//! Integration tests verifying the staged `morph-bridge` (`morph-bridge-pack-v2`)
//! `kotogram-lp/v1` graph and verbatim companion `content.json` import.
//!
//! Kept in `kg-graph` (mirroring `bridge_b_import.rs`, `support_packs_import.rs`,
//! and `batch0_import.rs`..`batch3_import.rs`) so zero `Cargo.toml` or `Cargo.lock`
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
    "54d84aec570252f8036d8665e90dee755b52d9561d54bcd2fecaca75c20f4c19";
const REVIEW_VERDICTS_SHA256: &str =
    "dbdc92438e496d939a29b697dd87ee9a887a575ef58f0977a04510a3f0923d3d";
const REVIEW_REPORT_SHA256: &str =
    "05026c209fbc4f1b43e0dcb3857f4d7319a4b000215ff0e0961a975e463d904d";
const EXPECTED_RULES_SHA256: &str =
    "2ed4566c171aebf633f5124660f9fe932e21000e83d7387c0d372caeadf76004";
const EXPECTED_LPS_SHA256: &str =
    "55da011b2e2cc4812dec228046204fd24127c0530fe34295316c6df27eda47a0";

const EXPECTED_HELD_IDS: [&str; 2] = ["lp:exc.iku.te-form", "lp:morph.polite-neg.masen"];

const HELD_VERDICT_SENTENCE_TEXTS: [&str; 2] =
    ["弟はいつも先生の家に行っています。", "薬は飲みません。"];

const HELD_LP_SIBLING_SENTENCE_TEXTS: [&str; 6] = [
    "行っても寝るよ。",
    "行っても踊りません。",
    "おばあちゃんは町に行っても本を読む。",
    "明日は行きません。",
    "父は家で食べません。",
    "祖母は冷たいお茶を飲みません。",
];

const EXPECTED_MASEN_SUPPORT_PROMPTS: [&str; 6] = [
    "st:lex.hanasu.speak/delayed_1",
    "st:morph.i-adj.te-form/delayed_2",
    "st:morph.te-form.godan-ku/delayed_1",
    "st:morph.te-form.godan-su/delayed_1",
    "st:morph.te-form.godan-u-tsu-ru/delayed_2",
    "st:morph.te-form.ichidan/probe",
];

const MORPH_BRIDGE_PINS: [LpPin; 11] = [
    LpPin {
        id: "lp:morph.te-form.ichidan",
        sha256: "24c21f596b31d85cc9ca249d5c5fa9d59d9143a5d9a424284656e403e6c853c5",
        strings: 1229,
        chars: 16024,
    },
    LpPin {
        id: "lp:morph.te-form.godan-u-tsu-ru",
        sha256: "e59d5f5041337754c4eb568131227d46d6adcb57196f233a0cea593faeb68e24",
        strings: 960,
        chars: 12927,
    },
    LpPin {
        id: "lp:morph.te-form.godan-nu-bu-mu",
        sha256: "9f7c80173e3c07f9d0713b823713bbd725643266967728b6392955dca4618fb8",
        strings: 772,
        chars: 10968,
    },
    LpPin {
        id: "lp:morph.te-form.godan-ku",
        sha256: "b11fa5e0cb6c80129a90d645b22a38536e3ebbbf3cb70d0d20e50104e441c60c",
        strings: 789,
        chars: 10661,
    },
    LpPin {
        id: "lp:lex.hanasu.speak",
        sha256: "02b3ac1b9801331db6114f54731db2b4cff0153007a42491c2910b99f5ada221",
        strings: 748,
        chars: 10348,
    },
    LpPin {
        id: "lp:morph.te-form.godan-su",
        sha256: "a869c217ca7c35fcf0b058c43f118c18f549ed2a8c490d2cd2573821a386ec54",
        strings: 971,
        chars: 12822,
    },
    LpPin {
        id: "lp:morph.i-adj.te-form",
        sha256: "2859fbaaaeb0dd223ce72cc9bafaf76a530b41e2781eef3d7b7e649b7dfa8e52",
        strings: 863,
        chars: 11441,
    },
    LpPin {
        id: "lp:exc.aru.negative",
        sha256: "8270a85a155ff344fe6d6abfe209c9155bbe3d5f3141e47493f96b88497ac11e",
        strings: 909,
        chars: 11219,
    },
    LpPin {
        id: "lp:disc.yo.informing",
        sha256: "4bed78c240e41935640db76f916da1756ab459cae1f877bf1a14cd7c6e703e22",
        strings: 911,
        chars: 12166,
    },
    LpPin {
        id: "lp:gram.ka.question",
        sha256: "9f0e0c9141a0feacbf3740cd219e1bed3d53a0f302f6b4de88d9279e3aeca2b2",
        strings: 777,
        chars: 10364,
    },
    LpPin {
        id: "lp:gram.ni.recipient",
        sha256: "91f8ea2cfc5da751681093aeaeb68eca2b3ce01871acd4c0122fc6ccf27a70fb",
        strings: 712,
        chars: 9402,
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
    let expected_digest = "sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334";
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
fn morph_bridge_staged_graph_and_content_are_valid_and_verbatim() {
    let root = repo_root();
    let graph_path = root.join("data/staged/morph-bridge/lp-graph.json");
    let (graph_raw, graph) = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 11);
    assert_eq!(graph.prompts.len(), 44);
    assert_eq!(graph.external_scaffolds.len(), 67);
    assert_no_held_sentences(&graph_raw, "morph-bridge lp-graph.json");

    for held in EXPECTED_HELD_IDS {
        let slug = held.strip_prefix("lp:").expect("lp prefix");
        assert!(!graph.nodes.contains_key(&LpId::from(held)), "{held}");
        for role in ["intro", "probe", "delayed_1", "delayed_2"] {
            let sid = format!("st:{slug}/{role}");
            assert!(
                !graph.prompts.contains_key(&PromptId::from(sid.as_str())),
                "held prompt {sid} leaked"
            );
            assert!(!graph_raw.contains(&sid), "held prompt id {sid} in graph");
        }
    }

    let ext_scaffolds: BTreeSet<&str> = graph
        .external_scaffolds
        .iter()
        .map(|s| s.as_str())
        .collect();
    assert!(ext_scaffolds.contains("ext:lp:morph.polite-neg.masen"));
    assert!(!ext_scaffolds.contains("ext:lp:exc.iku.te-form"));

    let masen_prompts: Vec<&str> = graph
        .prompts
        .values()
        .filter(|p| {
            p.external_scaffolds
                .iter()
                .any(|e| e.as_str() == "ext:lp:morph.polite-neg.masen")
        })
        .map(|p| p.id.as_str())
        .collect();
    assert_eq!(masen_prompts, EXPECTED_MASEN_SUPPORT_PROMPTS);

    let aru_node = graph
        .nodes
        .get(&LpId::from("lp:exc.aru.negative"))
        .expect("exc.aru.negative node");
    assert_eq!(aru_node.prereqs.len(), 1);
    assert_eq!(
        aru_node.prereqs[0]
            .required
            .iter()
            .map(|id| id.as_str())
            .collect::<Vec<_>>(),
        vec!["lp:morph.polite-neg.masen"]
    );

    let godan_ku = graph
        .nodes
        .get(&LpId::from("lp:morph.te-form.godan-ku"))
        .expect("te-form.godan-ku node");
    assert!(
        godan_ku
            .production_contrast
            .default_or_distractor_tags
            .iter()
            .any(|t| t == "lp:exc.iku.te-form")
    );
    assert!(
        godan_ku
            .confusables
            .iter()
            .any(|c| c.target.as_str() == "lp:exc.iku.te-form")
    );

    let (_, d31_graph) = load_and_roundtrip_graph(&root.join("data/staged/d31-morph-split/lp-graph.json"));
    for (target_id, ba_target_id, slug, ba_ref) in [
        (
            "lp:morph.irreg-suru.core",
            "lp:morph.irreg-suru.conditional-ba",
            "morph.irreg-suru.core",
            "morph:irreg_suru:ba",
        ),
        (
            "lp:morph.irreg-kuru.core",
            "lp:morph.irreg-kuru.conditional-ba",
            "morph.irreg-kuru.core",
            "morph:irreg_kuru:ba",
        ),
    ] {
        let lp_id = LpId::from(target_id);
        assert!(d31_graph.nodes.contains_key(&lp_id), "missing owed irregular target {target_id}");
        let ba_node = d31_graph
            .nodes
            .get(&LpId::from(ba_target_id))
            .unwrap_or_else(|| panic!("missing split conditional-ba target {ba_target_id}"));
        assert!(
            ba_node.morphology_refs.iter().any(|r| r.as_str() == ba_ref),
            "{ba_target_id} missing {ba_ref}"
        );
        for role in ["intro", "probe", "delayed_1", "delayed_2", "volitional"] {
            let pid = PromptId::from(format!("st:{slug}/{role}").as_str());
            let prompt = d31_graph.prompts.get(&pid).unwrap_or_else(|| panic!("missing prompt {pid}"));
            assert_eq!(prompt.status, ApprovalStatus::Approved, "{pid}");
        }
    }

    let expected_morph_refs: BTreeMap<&str, Vec<&str>> = BTreeMap::from([
        (
            "lp:exc.aru.negative",
            vec![
                "morph:exc_aru:nai",
                "morph:exc_aru:neg_past",
                "morph:exc_aru:neg_ba",
                "morph:exc_aru:zu",
            ],
        ),
        ("lp:gram.ni.recipient", vec!["morph:particles:ni_recipient"]),
        ("lp:morph.i-adj.te-form", vec!["morph:i_adj:te"]),
        ("lp:morph.te-form.godan-ku", vec!["morph:godan_k:te"]),
        (
            "lp:morph.te-form.godan-nu-bu-mu",
            vec!["morph:godan_n:te", "morph:godan_b:te", "morph:godan_m:te"],
        ),
        ("lp:morph.te-form.godan-su", vec!["morph:godan_s:te"]),
        (
            "lp:morph.te-form.godan-u-tsu-ru",
            vec!["morph:godan_w:te", "morph:godan_t:te", "morph:godan_r:te"],
        ),
        (
            "lp:morph.te-form.ichidan",
            vec!["morph:ichidan_kami:te", "morph:ichidan_shimo:te"],
        ),
    ]);

    let mut actual_morph_refs: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid);
        assert_eq!(node.edition.as_str(), "v1.1.0");
        assert!(node.root.is_none(), "unexpected root on {lid}");
        assert!(node.utility.is_valid(), "{lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Approved, "{lid}");
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some("review-morph-a-fixes"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.author_id.as_deref(),
            Some("curator-morph-a-fix (opus-5.6-high)"),
            "{lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/morph-bridge/content.json#{lid}#explanation").as_str()),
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
            Some("review-morph-a-fixes:lse_105"),
            "{lid}"
        );
        assert!(node.source_provenance.is_none(), "{lid}");
        assert_eq!(
            node.register_profile.register_gating,
            RegisterGating::RequiredExact,
            "{lid}"
        );
        if lid.as_str() != "lp:exc.aru.negative" {
            for bundle in &node.prereqs {
                assert!(
                    !bundle
                        .required
                        .iter()
                        .any(|r| EXPECTED_HELD_IDS.contains(&r.as_str())),
                    "unexpected held prereq on {lid}"
                );
            }
        }
        if lid.as_str() != "lp:morph.te-form.godan-ku" {
            assert!(
                !node
                    .confusables
                    .iter()
                    .any(|c| c.target.as_str() == "lp:exc.iku.te-form"),
                "unexpected held confusable on {lid}"
            );
        }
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
        .expect("audit_graph_file failed for morph-bridge");
    assert!(report.rubric_eligible);
    assert!(!report.passed);
    assert!(report.fires_cap_89());
    assert_eq!(report.report.summary.total_lps, 11);
    assert_eq!(report.report.summary.unscaffolded_lps, 0);
    assert_no_structural_or_cycle_blockers(&report.report.blockers, "morph-bridge");

    let content_raw = fs::read_to_string(root.join("data/staged/morph-bridge/content.json"))
        .expect("read morph-bridge content.json");
    assert_no_local_paths(&content_raw, "morph-bridge content.json");
    assert_no_held_sentences(&content_raw, "morph-bridge content.json");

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
    assert_eq!(doc["batch"], "morph-bridge");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(doc["graph_ref"], "data/staged/morph-bridge/lp-graph.json");
    assert_eq!(doc["dispositions_ref"], Value::Null);
    assert_eq!(doc["overlaps"], json!([]));
    assert_eq!(doc["id_crosswalk"], json!({}));
    assert_eq!(doc["excluded_held_lp_ids"], json!(EXPECTED_HELD_IDS));

    let quar = doc["quarantined_lps"]
        .as_array()
        .expect("quarantined_lps array");
    assert_eq!(quar.len(), 2);
    let expected_quar = [
        ("lp:exc.iku.te-form", "st:exc.iku.te-form/probe"),
        (
            "lp:morph.polite-neg.masen",
            "st:morph.polite-neg.masen/intro",
        ),
    ];
    for (q, (expected_id, expected_sid)) in quar.iter().zip(expected_quar) {
        assert_eq!(q["id"], expected_id);
        assert_eq!(q["verdict"], "hold");
        assert_eq!(q["disposition"], "hold_for_human_jp_review");
        assert_eq!(q["held_sentence_ids"], json!([expected_sid]));
        assert_eq!(
            q["sentence_verdict_counts"],
            json!({"accept": 3, "hold": 1, "defect": 0})
        );
    }

    let prov = &doc["provenance"];
    assert_eq!(prov["source_content_sha256"], SOURCE_CONTENT_SHA256);
    assert_eq!(prov["review_verdicts_sha256"], REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], REVIEW_REPORT_SHA256);
    assert_eq!(
        prov["author_ids"],
        json!([
            "curator-morph-a",
            "curator-morph-a-fix",
            "curator-b3-volitional"
        ])
    );
    assert_eq!(prov["reviewer_id"], "review-morph-a-fixes");
    assert_eq!(prov["reviewer_worker_role"], "review-morph-a-v2");
    assert_eq!(prov["review_lease"], "lse_105");
    assert_eq!(prov["review_fence"], 105);
    assert_eq!(prov["verbatim_filter_only"], true);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 13);
    assert_eq!(prov["sentences_count"], 54);

    let staged_upstream_shas: Vec<String> = ["starter", "p1", "p2a", "p2b", "p3"]
        .iter()
        .map(|up| {
            let v: Value = serde_json::from_str(
                &fs::read_to_string(root.join(format!("data/staged/{up}/content.json")))
                    .expect("read upstream content"),
            )
            .expect("parse upstream content");
            let sha_val = if *up == "p1" {
                &v["provenance"]["prior_v2_staged_sha256"]["source_content_sha256"]
            } else {
                &v["provenance"]["source_content_sha256"]
            };
            sha_val.as_str().expect("upstream sha").to_owned()
        })
        .collect();
    assert_eq!(
        prov["source_provenance"]["completes_sha256"],
        json!(staged_upstream_shas)
    );

    let held_note = prov["held_lp_reference_note"]
        .as_str()
        .expect("held_lp_reference_note");
    assert!(held_note.contains("lp:exc.iku.te-form"));
    assert!(held_note.contains("lp:morph.polite-neg.masen"));
    assert!(held_note.contains("ext:lp:morph.polite-neg.masen"));

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("ser rules")),
        EXPECTED_RULES_SHA256
    );
    assert_eq!(count_strings_and_chars(&doc["rules"]), (15, 1922));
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

    let rules_str = serde_json::to_string(&doc["rules"]).expect("ser rules str");
    for held in EXPECTED_HELD_IDS {
        let slug = held.strip_prefix("lp:").expect("lp prefix");
        assert!(!rules_str.contains(held), "held LP id {held} in rules");
        assert!(!rules_str.contains(slug), "held LP slug {slug} in rules");
    }

    let lps = doc["learning_points"]
        .as_array()
        .expect("learning_points array");
    assert_eq!(lps.len(), MORPH_BRIDGE_PINS.len());
    assert_eq!(
        count_strings_and_chars(&Value::Array(restored_lps.clone())),
        (9641, 128342)
    );

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    for ((lp, restored_lp), pin) in lps.iter().zip(restored_lps.iter()).zip(MORPH_BRIDGE_PINS) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id, "LP order drift");
        assert!(content_lp_ids.insert(LpId::from(lid)));

        let actual_sha = sha256_hex(&serde_json::to_vec(restored_lp).expect("ser lp"));
        assert_eq!(actual_sha, pin.sha256, "canonical sha drift on {lid}");
        let (expected_prov_sha, expected_prov_strings) = match lid {
            "lp:morph.te-form.ichidan" => (
                "57efacb843c4d100c14c2b6aa7946be1fb6e825a3aa33004832d0845a367937f",
                965,
            ),
            "lp:morph.te-form.godan-u-tsu-ru" => (
                "8c04a31ad2f17bc9307df778b9c980a7e75cfa95c29eee6a08343a5509efc2ec",
                947,
            ),
            "lp:morph.te-form.godan-nu-bu-mu" => (
                "8222495afa4085c44b8792183e7223ff65c1636291bd7d6e09366cb580359410",
                766,
            ),
            "lp:lex.hanasu.speak" => (
                "353c45bcaa10cc8928422abf8d7c796ae822d44a84215906f63e698b37a32331",
                700,
            ),
            "lp:morph.te-form.godan-su" => (
                "e7a1a8314a2af4c02e02b29c47327b8786c836bc40310fbfe3badc8dd26fc2b1",
                965,
            ),
            "lp:morph.i-adj.te-form" => (
                "4d61aae052a33089e54381372af7d7b51828c6895745036a698762d4759319e8",
                827,
            ),
            "lp:disc.yo.informing" => (
                "dd8a2d4b0eee385f32c7f8a44a89d8f681c204037d54de0e980b6c1029450ce6",
                683,
            ),
            "lp:gram.ni.recipient" => (
                "ccb553cd22c77d93e72f1b388ca67c02ee5ce0122338b02e32346aeac307adc1",
                712,
            ),
            "lp:gram.ka.question" => (
                "a597990c64b2e6054bd89e51fedd60b6c45e1dd34d81dee9eea2dfba63041392",
                701,
            ),
            _ => (pin.sha256, pin.strings),
        };
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid].as_str(),
            Some(expected_prov_sha),
            "provenance sha mismatch on {lid}"
        );

        let (sc, cc) = count_strings_and_chars(restored_lp);
        assert_eq!(sc, pin.strings, "string count drift on {lid}");
        assert_eq!(cc, pin.chars, "char count drift on {lid}");
        assert_eq!(
            prov["per_lp_string_counts"][lid].as_u64(),
            Some(expected_prov_strings as u64),
            "provenance string count mismatch on {lid}"
        );

        for sent in lp["sentences"].as_array().expect("sentences array") {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
        }
    }

    let d31_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/d31-morph-split/content.json"))
            .expect("read d31-morph-split content.json"),
    )
    .expect("parse d31-morph-split content.json");
    let d31_lps = d31_doc["learning_points"].as_array().expect("d31 lps");
    let suru_lp = d31_lps
        .iter()
        .find(|lp| lp["id"] == "lp:gram.ba.suggestion-why-not")
        .expect("ba.suggestion-why-not content");
    assert!(
        suru_lp["sentences"]
            .as_array()
            .expect("suru sents")
            .iter()
            .any(|s| s["id"] == "st:morph.irreg-suru.core/delayed_2"
                && s["japanese"] == "明日すれば？")
    );
    let kuru_lp = d31_lps
        .iter()
        .find(|lp| lp["id"] == "lp:morph.irreg-kuru.conditional-ba")
        .expect("irreg-kuru.conditional-ba content");
    assert!(
        kuru_lp["sentences"]
            .as_array()
            .expect("kuru sents")
            .iter()
            .any(|s| s["id"] == "st:morph.irreg-kuru.core/delayed_1"
                && s["japanese"] == "友達が来れば、行く。")
    );

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids);
    assert_eq!(content_sent_ids, graph_prompt_ids);
}

#[test]
fn morph_bridge_has_zero_collisions_against_all_ten_existing_staged_graphs() {
    let root = repo_root();
    let existing_packs = [
        "starter", "p1", "p2a", "p2b", "p3", "bridge-b", "batch0", "batch1", "batch2", "batch3",
    ];
    let support_packs = [
        "starter",
        "p1",
        "p2a",
        "p2b",
        "p3",
        "bridge-b",
        "morph-bridge",
    ];
    let all_packs = [
        "starter",
        "p1",
        "p2a",
        "p2b",
        "p3",
        "bridge-b",
        "morph-bridge",
        "batch0",
        "batch1",
        "batch2",
        "batch3",
    ];

    let (_, morph_bridge) =
        load_and_roundtrip_graph(&root.join("data/staged/morph-bridge/lp-graph.json"));
    let mb_lps: BTreeSet<&LpId> = morph_bridge.nodes.keys().collect();
    let mb_prompts: BTreeSet<&PromptId> = morph_bridge.prompts.keys().collect();

    for pack in existing_packs {
        let (_, g) =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        let lp_hits: Vec<&LpId> = g.nodes.keys().filter(|id| mb_lps.contains(id)).collect();
        let prompt_hits: Vec<&PromptId> = g
            .prompts
            .keys()
            .filter(|id| mb_prompts.contains(id))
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
    assert_eq!(support_lps.len(), 110);
    assert_eq!(support_prompts, 440);
    assert_eq!(support_held, 16);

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
        "prompt collisions across 11 graphs: {prompt_collisions:?}"
    );
    assert_eq!(prompt_owners.len(), 952);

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
    assert_eq!(raw_lp_records, 238);
    assert_eq!(lp_owners.len(), 234);
}
