//! Integration tests verifying the staged `atomic-roots-v2` overlay (`14/15`
//! Day-1 starter-word roots under Principal Ruling D10 Option 1; `lp:lex.sensei`
//! held for human native-JP & register-taxonomy review).
//!
//! Kept in `kg-graph` so zero `Cargo.toml` or `Cargo.lock` edits are required
//! and all checks run cleanly offline without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, GraduationMode,
    IntroStatus, LpGraph, LpId, PromptId, PromptRole, RootKind, SCHEMA_VERSION, SolveConfig,
    audit_graph, audit_graph_file, detect_draft_cycles,
};
use serde_json::{Value, json};

struct RootPin {
    id: &'static str,
    base_pack: &'static str,
    sentence_id: &'static str,
    lp_sha256: &'static str,
    sentence_sha256: &'static str,
    near_misses_sha256: &'static str,
    valid_alternatives: usize,
    near_misses: usize,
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

const SOURCE_OVERLAY_SHA256: &str =
    "318ed112cd1b7268432a310376791747eb24d45fb1dbed4751d75250a0064fbe";
const REVIEW_VERDICTS_SHA256: &str =
    "71606d258790712777ac917d5e2032e23f50e37d629b3369d6820ddd5080a0b4";
const REVIEW_REPORT_SHA256: &str =
    "ca4a1c6183f34d352bfed21116b842a10de7babd48c9a259f7251a0a67c1b1b6";
const EXPECTED_RULES_SHA256: &str =
    "9a0fadda5db37420d7af1e3c14cc475ff9618a93bcda46371259a58dfaab3e3f";
const EXPECTED_LPS_SHA256: &str =
    "9178350b8b50b6f304ac6fbd3dc63580bdb2c0bd392a5552518f53b161f6de3b";

const EXPECTED_TOTAL_STRINGS: usize = 1468;
const EXPECTED_TOTAL_CHARS: usize = 23073;

const HELD_LP_ID: &str = "lp:lex.sensei.teacher";
const HELD_SENTENCE_ID: &str = "st:lex.sensei/probe_atomic";

const HELD_SENSEI_PROSE_MARKERS: [&str; 7] = [
    "teacher's desk with a question",
    "calling them \"teacher\"",
    "先生。",
    "すみません、先生。",
    "先生、ちょっといいですか。",
    "教師。",
    "きょうし",
];

const ROOT_PINS: [RootPin; 14] = [
    RootPin {
        id: "lp:disc.konnichiwa.hello-daytime",
        base_pack: "starter",
        sentence_id: "st:disc.konnichiwa/probe_atomic",
        lp_sha256: "854ebe9a363341cb9abd0bb44d4a33dc398e98a92595f4521637b1f340414f99",
        sentence_sha256: "afe166a64ccaa154274a2753c938a689e93fd487bfa65f9d1137aead8d1e2354",
        near_misses_sha256: "f9fca2b2a32ba899e403782bb7096ea37c558f77567153e7fae5cc472081701d",
        valid_alternatives: 2,
        near_misses: 1,
    },
    RootPin {
        id: "lp:disc.sumimasen.excuse-me-sorry",
        base_pack: "starter",
        sentence_id: "st:disc.sumimasen/probe_atomic",
        lp_sha256: "c1804743665095a76cbe0cdcd7de8ee2324a1b0dda7519355b8bfddf6e72ef92",
        sentence_sha256: "8368c065df2c32c83a4a0c51eac089960b8ebdfecf59c3d2a983af38aecd4f22",
        near_misses_sha256: "a642da40e59b85be70bc503bb7a13d8f2fc44a3f5917a799ccf2db0cc43c11ad",
        valid_alternatives: 2,
        near_misses: 1,
    },
    RootPin {
        id: "lp:disc.arigatou-gozaimasu.polite-thanks",
        base_pack: "starter",
        sentence_id: "st:disc.arigatou-gozaimasu/probe_atomic",
        lp_sha256: "9c27a0eca5659e543ec1a8555260a94b574821a7cd667c3f1d851c1e09ff8c59",
        sentence_sha256: "9dfc2f367e39664e81a59c4fd8680f609871734ce096a9983d5ce1d3473de241",
        near_misses_sha256: "18288ea279a47f4369aebd6451f6af8afc1e927c6f837ef17810db69e6564387",
        valid_alternatives: 2,
        near_misses: 2,
    },
    RootPin {
        id: "lp:lex.mizu.water",
        base_pack: "starter",
        sentence_id: "st:lex.mizu.water/probe_atomic",
        lp_sha256: "659729fab0271392f75aa821c3582f59cd3ee2cae2dec630ff4a658d7e1a97b6",
        sentence_sha256: "61bd6a489de7b6fe43f7d8abf01f522c0a16421c93580cb408fd261e101956a4",
        near_misses_sha256: "150d2fe403fbaa0880c0b7d7bc43369d804b554c28e6e49ca3ae927372e44d98",
        valid_alternatives: 4,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.nomu.drink",
        base_pack: "starter",
        sentence_id: "st:lex.nomu.drink/probe_atomic",
        lp_sha256: "7fba58e16fdabb22d2ae34be36dab880fa2c2d3f8e844cddf6daeb6cb98281ac",
        sentence_sha256: "f34c562db2cd9e565c9d96c89393885af28b0a84d3d870f5d4f24a845ff6c780",
        near_misses_sha256: "646b1b4711e803215e2ff6a55bbcb550649f9c2b127e162c940a001af097877b",
        valid_alternatives: 4,
        near_misses: 2,
    },
    RootPin {
        id: "lp:lex.ame.rain",
        base_pack: "p2a",
        sentence_id: "st:lex.ame.rain/probe_atomic",
        lp_sha256: "24c396e85ba295baee7236a17ebc84d16d16ca1540931adf690d5e3c2d16cd3e",
        sentence_sha256: "81a25e5959e07c3ebc0482edf607d9a5f5730d93abae94019397a92c8b06514a",
        near_misses_sha256: "97671b58bef36d4c1ff5767d69112d86b899a62f6bfb538f34820f65943b70eb",
        valid_alternatives: 3,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.hon.book",
        base_pack: "p2a",
        sentence_id: "st:lex.hon.book/probe_atomic",
        lp_sha256: "5c37db125d427109d2d57214f97b287a0067a5136ca472d2b484a484466c2f02",
        sentence_sha256: "0bfc8a461b967820396b22cc44a67171310ee6651999205a0cb0acabbab0c0d4",
        near_misses_sha256: "697f054f9d3f77158676b1dee484accfed0ef48fd062fc936ce0dc0e9786b275",
        valid_alternatives: 3,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.yomu.read",
        base_pack: "p2a",
        sentence_id: "st:lex.yomu.read/probe_atomic",
        lp_sha256: "eb5b336606c18079455383d4bab19ab5cb737315dd66c5713d18a0e7ec76acb9",
        sentence_sha256: "d37972fea8de020dec37b286adefd5fa3ee4b5a8fe696f1c01a2a818ade41250",
        near_misses_sha256: "aab03a4305cb33b108989eb34fb5d66d00cb83f30dac4828ed90d29e6dd08d9f",
        valid_alternatives: 4,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.neru.sleep",
        base_pack: "p2a",
        sentence_id: "st:lex.neru.sleep/probe_atomic",
        lp_sha256: "6eb52a40eb06d2b1db19a1ec70392f7b8e3240c5620fc34eccb15211971eb807",
        sentence_sha256: "d746ca96b4074ba5200c397b43f9ebaf293f091e12984e427a1ba24eca61c01d",
        near_misses_sha256: "c167e9ab48af7b1df61bcb7966866f01d8307995a93cbf5ded2ca3c363638310",
        valid_alternatives: 4,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.miru.watch",
        base_pack: "p2a",
        sentence_id: "st:lex.miru.watch/probe_atomic",
        lp_sha256: "b6cd0d188b6837e1856c34ecef1fde4dd74ff0aa92e2c3923b9fc0592908346e",
        sentence_sha256: "d3e8889cc9fa6b817e107584c3f338680498d13e06e65dbf80dcee174a8a96af",
        near_misses_sha256: "cd93f3400c88a265a1e5f8f57f876617de94f363fdd9ce9d33e11e16436facc8",
        valid_alternatives: 3,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.ashita.tomorrow",
        base_pack: "p2a",
        sentence_id: "st:lex.ashita.tomorrow/probe_atomic",
        lp_sha256: "ff87f2f76a46821359660906e9e7fac32bd0d6762f502704b18c659a82619e53",
        sentence_sha256: "0b189a75e6f2ec7f10f51a5ffcea83bbf246b4e7e7bbf273685d17ae45b1c5fe",
        near_misses_sha256: "c869e381ae766697c9f7a115e9eb16b542a0c3bb98b91fae6b80dd6b2e0856fa",
        valid_alternatives: 3,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.kau.buy",
        base_pack: "p2a",
        sentence_id: "st:lex.kau.buy/probe_atomic",
        lp_sha256: "fed0283ca3ee62b178764de3c10ab139303d281f2109e16e0cbddb5bcf0fb370",
        sentence_sha256: "214acef3af949bbd982f246e6172a72cda90e50ac258aba384a3e60d542e2a3f",
        near_misses_sha256: "7a887be59cc496f4003e934c92c2839bc5ec9049e3b9b2b91949a10054e7ca1e",
        valid_alternatives: 3,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.isogashii.busy",
        base_pack: "p2a",
        sentence_id: "st:lex.isogashii.busy/probe_atomic",
        lp_sha256: "e256e3693d88e5172bcd7cac570f9bbdbe0e10104be877621eaf40695d9bda81",
        sentence_sha256: "99b6ac1377526828fa5a50a1704aa77bed19d5c1abe21b2013c93362aab71e0b",
        near_misses_sha256: "0c15275aaf8794c23864b65a551a78b21a45dcae4845269b050274400d1524f5",
        valid_alternatives: 3,
        near_misses: 1,
    },
    RootPin {
        id: "lp:lex.ocha.tea",
        base_pack: "p2a",
        sentence_id: "st:lex.ocha.tea/probe_atomic",
        lp_sha256: "c9d8861c9da6e91d644436025889482a161429725bab01921d5d94f5aaa3139d",
        sentence_sha256: "671cb954deecaf6a4365890910a2ad348034dfc849a15ef8bbfb89b500b77e3e",
        near_misses_sha256: "f59e50cf8e08444e896c2a07922aadd6a91067a9713a762537913459b7a48b75",
        valid_alternatives: 3,
        near_misses: 1,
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

fn discover_staged_pack_names(staged_dir: &Path) -> Vec<String> {
    let mut names = Vec::new();
    for entry in fs::read_dir(staged_dir).expect("read data/staged") {
        let entry = entry.expect("staged entry");
        let path = entry.path();
        if path.is_dir() && path.join("lp-graph.json").is_file() {
            names.push(
                entry
                    .file_name()
                    .to_str()
                    .expect("UTF-8 pack name")
                    .to_owned(),
            );
        }
    }
    names.sort();
    names
}

fn merge_staged_packs(staged_dir: &Path, pack_names: &[String]) -> LpGraph {
    let mut merged = LpGraph::new("v1.1.0", FixtureOrigin::EditionContent);
    merged.edition_digest =
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334".to_owned());
    for pack in pack_names {
        let (_, graph) = load_and_roundtrip_graph(&staged_dir.join(pack).join("lp-graph.json"));
        merged
            .external_scaffolds
            .extend(graph.external_scaffolds.iter().cloned());

        for (lp_id, node) in &graph.nodes {
            if let Some(existing) = merged.nodes.get_mut(lp_id) {
                assert_eq!(existing.slug, node.slug, "slug drift on {lp_id} in {pack}");
                assert_eq!(existing.domain, node.domain, "domain drift on {lp_id}");
                assert_eq!(existing.kind, node.kind, "kind drift on {lp_id}");
                assert_eq!(existing.band, node.band, "band drift on {lp_id}");
                assert_eq!(existing.is_tail, node.is_tail, "is_tail drift on {lp_id}");
                assert_eq!(existing.root, node.root, "root drift on {lp_id}");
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
                merged.nodes.insert(lp_id.clone(), cloned);
            }
        }

        for (prompt_id, prompt) in &graph.prompts {
            let prev = merged.prompts.insert(prompt_id.clone(), prompt.clone());
            assert!(
                prev.is_none(),
                "prompt ID collision `{prompt_id}` while merging `{pack}`"
            );
        }
    }
    merged
}

fn simulate_approved_graph(
    merged: &LpGraph,
    promote_14_atomic: bool,
    resolve_staged_ext_scaffolds: bool,
) -> LpGraph {
    let mut sim = merged.clone();
    let real_lps: BTreeSet<LpId> = sim.nodes.keys().cloned().collect();
    let staged_roots: BTreeSet<LpId> = ROOT_PINS.iter().map(|p| LpId::from(p.id)).collect();

    for (lp_id, node) in &mut sim.nodes {
        if node.intro_spec.status == IntroStatus::Draft {
            node.intro_spec.status = IntroStatus::Approved;
        }
        if node
            .intro_spec
            .intro_id
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
        {
            node.intro_spec.intro_id = Some(format!("sim-intro:{}", node.slug));
        }
        if node.intro_spec.author_model_family.is_none() {
            node.intro_spec.author_model_family = Some(AuthorModelFamily::ClaudeOpus);
        }
        if node
            .intro_spec
            .author_id
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
        {
            node.intro_spec.author_id = Some("sim-author".to_owned());
        }
        let author = node
            .intro_spec
            .author_id
            .as_deref()
            .unwrap_or("sim-author")
            .to_owned();
        if node
            .intro_spec
            .reviewer_id
            .as_deref()
            .is_none_or(|r| r.trim().is_empty() || r == author)
        {
            node.intro_spec.reviewer_id = Some("sim-verifier".to_owned());
        }
        node.confusables.retain(|c| real_lps.contains(&c.target));
        if promote_14_atomic && staged_roots.contains(lp_id) {
            node.root = Some(RootKind::AtomicUtterance);
        }
    }

    for prompt in sim.prompts.values_mut() {
        if prompt.status == ApprovalStatus::Draft {
            prompt.status = ApprovalStatus::Approved;
        }
        if resolve_staged_ext_scaffolds {
            let mut remaining_ext = BTreeSet::new();
            for ext in &prompt.external_scaffolds {
                let raw = ext.as_str();
                let stripped = raw.strip_prefix("ext:").unwrap_or(raw);
                let candidate = LpId::from(stripped);
                if real_lps.contains(&candidate) {
                    prompt.required_support.insert(candidate);
                } else {
                    remaining_ext.insert(ext.clone());
                }
            }
            prompt.external_scaffolds = remaining_ext;
        }
    }

    sim
}

#[test]
fn atomic_roots_v2_stages_14_of_15_verbatim_and_excludes_sensei() {
    let root = repo_root();
    let pack_dir = root.join("data/staged/atomic-roots-v2");
    let graph_path = pack_dir.join("lp-graph.json");
    let content_path = pack_dir.join("content.json");

    let (graph_raw, graph) = load_and_roundtrip_graph(&graph_path);
    assert_eq!(graph.schema_version, SCHEMA_VERSION);
    assert_eq!(graph.edition_id.as_str(), "v1.1.0");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert_eq!(graph.fixture_origin, FixtureOrigin::EditionContent);
    assert_eq!(graph.nodes.len(), 14);
    assert_eq!(graph.prompts.len(), 14);
    assert!(graph.external_scaffolds.is_empty());

    assert!(
        !graph.nodes.contains_key(&LpId::from(HELD_LP_ID)),
        "held LP {HELD_LP_ID} must be absent from atomic-roots-v2/lp-graph.json"
    );
    assert!(
        !graph
            .prompts
            .contains_key(&PromptId::from(HELD_SENTENCE_ID)),
        "held prompt {HELD_SENTENCE_ID} must be absent from atomic-roots-v2/lp-graph.json"
    );
    assert!(
        !graph_raw.contains(HELD_LP_ID) && !graph_raw.contains(HELD_SENTENCE_ID),
        "held sensei identifiers must not appear anywhere in lp-graph.json"
    );
    for marker in HELD_SENSEI_PROSE_MARKERS {
        assert!(
            !graph_raw.contains(marker),
            "held sensei prose marker {marker:?} leaked into lp-graph.json"
        );
    }

    let (_, starter_graph) =
        load_and_roundtrip_graph(&root.join("data/staged/starter/lp-graph.json"));
    let (_, p2a_graph) = load_and_roundtrip_graph(&root.join("data/staged/p2a/lp-graph.json"));

    let mut starter_count = 0usize;
    let mut p2a_count = 0usize;
    for pin in &ROOT_PINS {
        let lid = LpId::from(pin.id);
        let pid = PromptId::from(pin.sentence_id);
        let node = graph
            .nodes
            .get(&lid)
            .unwrap_or_else(|| panic!("missing root node {lid}"));
        let base_graph = match pin.base_pack {
            "starter" => {
                starter_count += 1;
                &starter_graph
            }
            "p2a" => {
                p2a_count += 1;
                &p2a_graph
            }
            other => panic!("unexpected base_pack {other}"),
        };
        let base_node = base_graph
            .nodes
            .get(&lid)
            .unwrap_or_else(|| panic!("missing base node {lid} in {}", pin.base_pack));
        assert_eq!(
            node, base_node,
            "overlapping node {lid} must preserve exact canonical base-pack LpNode definition"
        );
        assert_eq!(node.root, Some(RootKind::ProvidedScaffold));
        assert!(node.prereqs.is_empty());

        let prompt = graph
            .prompts
            .get(&pid)
            .unwrap_or_else(|| panic!("missing prompt {pid}"));
        assert_eq!(prompt.target_lp, lid);
        assert_eq!(prompt.role, PromptRole::ImmediateProbe);
        assert_eq!(prompt.status, ApprovalStatus::Approved);
        assert!(!prompt.is_holdout);
        assert!(prompt.required_support.is_empty());
        assert!(prompt.scaffolded_support.is_empty());
        assert!(prompt.external_scaffolds.is_empty());
        assert!(!prompt.scaffolds_target);
        assert!(prompt.is_unscaffolded());
    }
    assert_eq!(starter_count, 5);
    assert_eq!(p2a_count, 9);

    assert!(
        detect_draft_cycles(&graph).is_empty(),
        "atomic-roots-v2 standalone must have zero draft structural cycles"
    );
    let standalone_audit = audit_graph_file(&graph_path, &AuditConfig::default())
        .expect("audit atomic-roots-v2/lp-graph.json");
    assert!(standalone_audit.rubric_eligible);
    assert!(!standalone_audit.passed);
    assert!(standalone_audit.fires_cap_89());
    assert_eq!(standalone_audit.report.summary.total_lps, 14);
    assert_eq!(standalone_audit.report.summary.unscaffolded_lps, 0);
    assert!(standalone_audit.draft_structural_cycles.is_empty());

    let content_raw = fs::read_to_string(&content_path).expect("read atomic-roots-v2/content.json");
    assert_no_local_paths(&content_raw, "atomic-roots-v2/content.json");
    for marker in HELD_SENSEI_PROSE_MARKERS {
        assert!(
            !content_raw.contains(marker),
            "held sensei prose marker {marker:?} leaked into content.json"
        );
    }

    let doc: Value = serde_json::from_str(&content_raw).expect("parse content.json");
    let top_keys: Vec<&str> = doc
        .as_object()
        .expect("top-level object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(top_keys, EXPECTED_CONTENT_TOP_KEYS);
    assert_eq!(doc["schema"], "kotogram-staged-content/v1");
    assert_eq!(doc["source_schema"], "kotogram-atomic-roots-overlay/v1");
    assert_eq!(doc["batch"], "atomic-roots-v2");
    assert_eq!(doc["edition"], "v1.1.0");
    assert_eq!(doc["rubric_eligible"], true);
    assert_eq!(doc["staging_status"], "ratified");
    assert_eq!(
        doc["graph_ref"],
        "data/staged/atomic-roots-v2/lp-graph.json"
    );
    assert_eq!(doc["dispositions_ref"], Value::Null);
    assert_eq!(doc["excluded_held_lp_ids"], json!([]));

    let quar = doc["quarantined_lps"].as_array().expect("quarantined_lps");
    assert_eq!(quar.len(), 1);
    assert!(
        quar[0].get("id").is_none(),
        "quarantined_lps must not set `id` for lp:lex.sensei so p2a's 4 accepted base sentences remain valid"
    );
    assert_eq!(quar[0]["lp_ref"], HELD_LP_ID);
    assert_eq!(quar[0]["held_sentence_ids"], json!([HELD_SENTENCE_ID]));

    let prov = &doc["provenance"];
    assert_eq!(prov["source_content_sha256"], SOURCE_OVERLAY_SHA256);
    assert_eq!(prov["review_verdicts_sha256"], REVIEW_VERDICTS_SHA256);
    assert_eq!(prov["review_report_sha256"], REVIEW_REPORT_SHA256);
    assert_eq!(prov["reviewer_id"], "review-atomic-v2");
    assert_eq!(prov["review_lease"], "lse_109");
    assert_eq!(prov["review_fence"], 109);
    assert_eq!(prov["prose_characters_edited"], 0);
    assert_eq!(prov["legacy_prose_copied"], false);
    assert_eq!(prov["learning_points_count"], 14);
    assert_eq!(prov["sentences_count"], 14);

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("ser rules")),
        EXPECTED_RULES_SHA256
    );
    let restored_lps: Vec<Value> = doc["learning_points"]
        .as_array()
        .expect("learning_points")
        .iter()
        .map(|lp| {
            assert_eq!(lp["status"], "approved");
            let mut copy = lp.clone();
            copy["status"] = json!("staged_pending_independent_review");
            copy
        })
        .collect();
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&restored_lps).expect("ser learning_points")),
        EXPECTED_LPS_SHA256
    );

    let lps_str = serde_json::to_string(&doc["learning_points"]).expect("ser lps str");
    assert!(!lps_str.contains(HELD_LP_ID));
    assert!(!lps_str.contains(HELD_SENTENCE_ID));

    let (total_strings, total_chars) = count_strings_and_chars(&Value::Array(restored_lps.clone()));
    assert_eq!(total_strings, EXPECTED_TOTAL_STRINGS);
    assert_eq!(total_chars, EXPECTED_TOTAL_CHARS);

    let lps = doc["learning_points"].as_array().expect("learning_points");
    assert_eq!(lps.len(), ROOT_PINS.len());
    let mut total_alts = 0usize;
    let mut total_nms = 0usize;
    for ((lp, restored_lp), pin) in lps.iter().zip(restored_lps.iter()).zip(&ROOT_PINS) {
        assert_eq!(lp["id"].as_str(), Some(pin.id));
        assert_eq!(lp["root"], json!(true));
        let meta = &lp["atomic_root_overlay"];
        assert_eq!(meta["base_pack"], pin.base_pack);
        assert_eq!(meta["atomic_root"], true);
        assert_eq!(meta["repeats_intro_answer"], true);
        assert_eq!(meta["counts_as_distinct_sentence"], false);
        assert_eq!(meta["is_holdout"], false);

        assert_eq!(
            sha256_hex(&serde_json::to_vec(restored_lp).expect("ser lp")),
            pin.lp_sha256,
            "zero-prose canonical hash drift on {}",
            pin.id
        );

        let sents = lp["sentences"].as_array().expect("sentences");
        assert_eq!(sents.len(), 1);
        assert_eq!(sents[0]["id"].as_str(), Some(pin.sentence_id));
        assert_eq!(sents[0]["role"].as_str(), Some("probe"));
        assert_eq!(sents[0]["support_lps"], json!([]));
        assert_eq!(
            sha256_hex(&serde_json::to_vec(&sents[0]).expect("ser sent")),
            pin.sentence_sha256,
            "zero-prose sentence hash drift on {}",
            pin.sentence_id
        );
        assert_eq!(
            sents[0]["valid_alternatives"]
                .as_array()
                .expect("valid_alternatives")
                .len(),
            pin.valid_alternatives
        );
        total_alts += pin.valid_alternatives;

        let nms = lp["contrast_near_misses"]
            .as_array()
            .expect("contrast_near_misses");
        assert_eq!(nms.len(), pin.near_misses);
        assert_eq!(
            sha256_hex(&serde_json::to_vec(nms).expect("ser nms")),
            pin.near_misses_sha256,
            "zero-prose near-miss hash drift on {}",
            pin.id
        );
        total_nms += pin.near_misses;
    }
    assert_eq!(total_alts, 43);
    assert_eq!(total_nms, 16);
}

#[test]
fn atomic_roots_v2_lifts_simulated_strict_acyclic_reachability_with_zero_cycles() {
    let staged_dir = repo_root().join("data/staged");
    let all_packs = discover_staged_pack_names(&staged_dir);
    assert!(
        all_packs.iter().any(|p| p == "atomic-roots-v2"),
        "atomic-roots-v2 must be discovered under data/staged"
    );
    assert!(
        all_packs.len() >= 18,
        "expected >= 18 staged packs, found {}",
        all_packs.len()
    );

    let before_packs: Vec<String> = all_packs
        .iter()
        .filter(|p| p.as_str() != "atomic-roots-v2")
        .cloned()
        .collect();

    let merged_before = merge_staged_packs(&staged_dir, &before_packs);
    let merged_after = merge_staged_packs(&staged_dir, &all_packs);

    assert_eq!(
        merged_before.nodes.len(),
        merged_after.nodes.len(),
        "staging atomic-roots-v2 must add 0 new unique LPs (no denominator inflation)"
    );
    assert_eq!(
        merged_after.prompts.len(),
        merged_before.prompts.len() + 14,
        "staging atomic-roots-v2 must add strictly 14 probe_atomic prompts"
    );
    assert!(
        detect_draft_cycles(&merged_after).is_empty(),
        "merged 18-pack graph must have zero draft structural cycles"
    );

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        starvation_config: None,
    };

    // Ratified reachability on merged_after directly reaches the 14 atomic roots (+1 provided_scaffold = 15).
    let ratified_after = audit_graph(&merged_after, &strict_cfg);
    assert!(ratified_after.rubric_eligible);
    assert!(ratified_after.report.summary.strict_unscaffolded_lps >= 14);

    // Simulated-approved strict-acyclic lift on raw merged staged graph (provided_scaffold):
    // 1 -> 15 (+14 strict unscaffolded LPs, zero scaffolds stripped).
    let sim_raw_before = audit_graph(
        &simulate_approved_graph(&merged_before, false, false),
        &strict_cfg,
    );
    let sim_raw_after = audit_graph(
        &simulate_approved_graph(&merged_after, false, false),
        &strict_cfg,
    );
    assert!(sim_raw_after.rubric_eligible);
    assert!(
        sim_raw_after.report.summary.strict_unscaffolded_lps
            > sim_raw_before.report.summary.strict_unscaffolded_lps,
        "expected positive strict-acyclic reachability lift on raw merged graph: before={} after={}",
        sim_raw_before.report.summary.strict_unscaffolded_lps,
        sim_raw_after.report.summary.strict_unscaffolded_lps
    );
    assert_eq!(
        sim_raw_after.report.summary.strict_unscaffolded_lps
            - sim_raw_before.report.summary.strict_unscaffolded_lps,
        14
    );

    // Simulated-approved strict-acyclic lift with cross-pack staged external scaffolds
    // resolved in-graph and the 14 roots promoted to AtomicUtterance (zero external stubs):
    // demonstrates genuine transitive downstream unlock beyond the 14 roots themselves.
    let sim_trans_before = audit_graph(
        &simulate_approved_graph(&merged_before, true, true),
        &strict_cfg,
    );
    let sim_trans_after = audit_graph(
        &simulate_approved_graph(&merged_after, true, true),
        &strict_cfg,
    );
    assert!(sim_trans_after.rubric_eligible);
    assert_eq!(sim_trans_before.report.summary.strict_unscaffolded_lps, 0);
    assert!(
        sim_trans_after.report.summary.strict_unscaffolded_lps >= 34,
        "expected >= 34 transitive strict-acyclic LPs unlocked in-corpus, got {}",
        sim_trans_after.report.summary.strict_unscaffolded_lps
    );

    // Zero asymmetric confusables across the merged graph under simulated approval.
    let asym_count = sim_raw_after
        .report
        .blockers
        .iter()
        .filter(|b| matches!(b, Blocker::AsymmetricConfusable { .. }))
        .count();
    assert_eq!(asym_count, 0);

    // Verify all 14 root IDs are strictly graduated in the raw simulated-approved audit.
    let raw_trapped: BTreeSet<&LpId> = sim_raw_after
        .report
        .blockers
        .iter()
        .filter_map(|b| match b {
            Blocker::ScaffoldOnlyTrap { lp, .. } => Some(lp),
            _ => None,
        })
        .collect();
    let mut graduated_roots = BTreeMap::new();
    for pin in &ROOT_PINS {
        let lid = LpId::from(pin.id);
        let bootstrapped = sim_raw_after.report.unlock_rounds.contains_key(&lid);
        let graduated = bootstrapped && !raw_trapped.contains(&lid);
        graduated_roots.insert(pin.id, graduated);
    }
    assert!(
        graduated_roots.values().all(|&ok| ok),
        "all 14 staged roots must graduate strictly unscaffolded: {graduated_roots:?}"
    );
    assert!(
        raw_trapped.contains(&LpId::from(HELD_LP_ID)),
        "held lp:lex.sensei must remain ungraduated without its held probe_atomic"
    );
}
