//! Integration tests verifying the staged Starter v2, P2-A v2, P2-B v2, and
//! P3 `kotogram-lp/v1` graphs and verbatim companion `content.json` imports.
//!
//! Kept in `kg-graph` (mirroring `batch0_import.rs`..`batch2_import.rs`) so
//! zero `Cargo.toml` or `Cargo.lock` edits are required and all checks run
//! cleanly offline without referencing local scratch paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_contracts::sha256_hex;
use kg_graph::{
    ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker, FixtureOrigin, IntroStatus,
    LineageOrigin, LineageStatus, LpGraph, LpId, PromptId, RegisterGating, RootKind,
    SCHEMA_VERSION, audit_graph_file,
};
use serde_json::{Value, json};

struct LpPin {
    id: &'static str,
    sha256: &'static str,
    strings: usize,
    chars: usize,
}

struct PackSpec {
    name: &'static str,
    source_schema: &'static str,
    source_content_sha256: &'static str,
    review_verdicts_sha256: &'static str,
    review_report_sha256: &'static str,
    reviewer_id: &'static str,
    review_lease: &'static str,
    review_fence: u64,
    expected_nodes: usize,
    expected_prompts: usize,
    expected_roots: usize,
    expected_unscaffolded_lps: usize,
    expected_ext_scaffolds: usize,
    expected_held_ids: &'static [&'static str],
    expected_held_texts: &'static [&'static str],
    expected_batch0_overlaps: &'static [&'static str],
    expected_rules_sha256: &'static str,
    expected_lps_sha256: &'static str,
    expected_total_strings: usize,
    expected_total_chars: usize,
    check_no_held_id_in_staged_body: bool,
    pins: &'static [LpPin],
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

const STARTER_PINS: [LpPin; 20] = [
    LpPin {
        id: "lp:disc.konnichiwa.hello-daytime",
        sha256: "594c52006a60c8fecb89a34754f8b4ebd9d6f3e2a04ec8415423aa385a87f187",
        strings: 175,
        chars: 2980,
    },
    LpPin {
        id: "lp:disc.sumimasen.excuse-me-sorry",
        sha256: "a5b021a977d83218518ef33d7235747555182ceca8537c1e2a465280eb11bc1d",
        strings: 335,
        chars: 5054,
    },
    LpPin {
        id: "lp:disc.arigatou-gozaimasu.polite-thanks",
        sha256: "84a593cf539bf7e5551a734a26ddc0ee0315549a2e074647ea36211cd2698a9d",
        strings: 251,
        chars: 4201,
    },
    LpPin {
        id: "lp:lex.mizu.water",
        sha256: "c7f0c6ec13101ecea4cd4f714cdb91b1f0e900b377efe3b063151e8c456245a4",
        strings: 357,
        chars: 3933,
    },
    LpPin {
        id: "lp:lex.nomu.drink",
        sha256: "397c6110800e9e4adc8a2b882dd86d08dcf987429f49feb50fa6e04bf5f035e1",
        strings: 337,
        chars: 4157,
    },
    LpPin {
        id: "lp:gram.desu.polite-copula",
        sha256: "4a70c30e1492071b83ceed368c778bbc8dc62b2be5b79a52e584f5d979bcd379",
        strings: 231,
        chars: 3193,
    },
    LpPin {
        id: "lp:morph.polite-nonpast.godan",
        sha256: "89d6d95fbc85379c08bfeb3dbbe778a4a40877731e044d406830865855c854c4",
        strings: 494,
        chars: 7187,
    },
    LpPin {
        id: "lp:morph.polite-past.mashita",
        sha256: "2ff7c7d50d5186f87a99f85b4d71c91b36d58b7bb5419fc18f3225abd9deb7a6",
        strings: 511,
        chars: 7241,
    },
    LpPin {
        id: "lp:morph.plain-past.godan-nu-bu-mu",
        sha256: "ba6873ffdc41f97e99f936f0ee57c5b3d996a23b64477e979b4ab35deab41073",
        strings: 392,
        chars: 5673,
    },
    LpPin {
        id: "lp:lex.kinou.yesterday",
        sha256: "5e80dee49c4fea2b76bd4398202d7a6139aabc0db314601e755b6dfcabed7e5f",
        strings: 247,
        chars: 3393,
    },
    LpPin {
        id: "lp:gram.wo.direct-object",
        sha256: "ff496864ca2e6564f0a92d88e4d599ca27a8f74bb5e8ad629ffba1177a690ee3",
        strings: 526,
        chars: 6865,
    },
    LpPin {
        id: "lp:morph.plain-past.ichidan",
        sha256: "89bf29b0e18fa420d5d926c51a18802005487a0b51769bd003ea2a8aeea325c6",
        strings: 384,
        chars: 5189,
    },
    LpPin {
        id: "lp:morph.plain-past.godan-u-tsu-ru",
        sha256: "76e181d093967124220edb9a2069ed9f3d42f76e296cd780f34efd32052aadcc",
        strings: 261,
        chars: 3880,
    },
    LpPin {
        id: "lp:exc.iku.plain-past",
        sha256: "edef46dc08e86c60898c9cb3f13fb14e396b8e45a420ea952f51b6acee573479",
        strings: 230,
        chars: 3178,
    },
    LpPin {
        id: "lp:gram.ni.source-giver",
        sha256: "3f03eefaf36b16bbdb22a3c454238128e37be14f04e06bf6a5cab38e8edf524d",
        strings: 595,
        chars: 8639,
    },
    LpPin {
        id: "lp:morph.passive.godan",
        sha256: "c76670053e5970767f4cc5c38b1693c076bc6e8163740417f79eb361ef71ada5",
        strings: 277,
        chars: 4087,
    },
    LpPin {
        id: "lp:morph.passive.ichidan",
        sha256: "24adb35982c073523bf8ba88fb9f0f2701e413b2c662e99012389a94dacd9f5e",
        strings: 458,
        chars: 6509,
    },
    LpPin {
        id: "lp:gram.ni.passive-agent",
        sha256: "167c8240ce2464a5f758d4efca6dc3a84f079a337120e3294882cb4356b3c823",
        strings: 398,
        chars: 6314,
    },
    LpPin {
        id: "lp:gram.passive.direct",
        sha256: "025096ee8c9c0ef314bb5361df2e7374c6a6da60ede4e878aa74c19a7e218b8f",
        strings: 625,
        chars: 9355,
    },
    LpPin {
        id: "lp:gram.passive.adversative-indirect",
        sha256: "14f2f81639903d582c67352421f31c9d3409b71299e907a98699c33035beba29",
        strings: 430,
        chars: 7474,
    },
];

const P2A_PINS: [LpPin; 19] = [
    LpPin {
        id: "lp:lex.iu.say",
        sha256: "87b1f5b63c297259b853bb71e05f37818df8d94d59aecb626e6b7afe795f7422",
        strings: 623,
        chars: 8316,
    },
    LpPin {
        id: "lp:lex.kiku.ask",
        sha256: "f1c344ab4d5d18fd18d033fc9eb4da7a488bdf75a356ceca3729649e9beec2ec",
        strings: 594,
        chars: 8561,
    },
    LpPin {
        id: "lp:lex.sensei.teacher",
        sha256: "62027068764ca10c895099740c3ecee90a2709cf8d42fa1d008c44eac30703c8",
        strings: 464,
        chars: 6023,
    },
    LpPin {
        id: "lp:lex.ame.rain",
        sha256: "86eecb358c0164b85c3d54f11649e72bddec0223008ea405ff7f0d06b7fb4511",
        strings: 456,
        chars: 5804,
    },
    LpPin {
        id: "lp:lex.kono.this",
        sha256: "f371c9f9f2723cd40caaefc53a4a19dbe17b28cbf26a1b6803a57d30d46434a6",
        strings: 571,
        chars: 7046,
    },
    LpPin {
        id: "lp:lex.hon.book",
        sha256: "a29f5c2d60b0f9d9cbc8ed9569913e9e86d684194f9869f19f8c8a633e72d385",
        strings: 422,
        chars: 5312,
    },
    LpPin {
        id: "lp:gram.no.noun-link",
        sha256: "11c1edda24bcb40a8d403d382292b74693deedb98bd9835ca0c24c6ed8c7b87b",
        strings: 615,
        chars: 7981,
    },
    LpPin {
        id: "lp:gram.to.with",
        sha256: "fccb52696d5fdbad4599664589ea5f1c581d482d51c080e532f9a50d18b4f75e",
        strings: 659,
        chars: 7961,
    },
    LpPin {
        id: "lp:lex.yomu.read",
        sha256: "0242d1c7d83d1529dfe4ea528ab937afb7f24d8ac6f676861acd1a3170643684",
        strings: 405,
        chars: 5530,
    },
    LpPin {
        id: "lp:lex.neru.sleep",
        sha256: "b313ba0a96c4326c3fbd92628a1e4be163d717e00468cc1b93f40ff9d303ed8d",
        strings: 409,
        chars: 5406,
    },
    LpPin {
        id: "lp:lex.miru.watch",
        sha256: "0460ad1343203146c7af15554a8eb7a74c12138bd0ea80d4282a075256578cb9",
        strings: 376,
        chars: 5188,
    },
    LpPin {
        id: "lp:lex.ashita.tomorrow",
        sha256: "c535ac31501b4d677d0512c8dc93de161403d460d3a8f82708d9dd45157dd6d0",
        strings: 401,
        chars: 5419,
    },
    LpPin {
        id: "lp:lex.furu.fall-rain",
        sha256: "da887e42996c23ac14fdcbe2b82c1ba8a52aafabbfdf55c45cc0dd0a365da3d3",
        strings: 468,
        chars: 6336,
    },
    LpPin {
        id: "lp:gram.kudasai.request",
        sha256: "75b0cba009e519edab7eaf455f45a101a85bcbb0639a571185bc8d59e84c4c74",
        strings: 453,
        chars: 6548,
    },
    LpPin {
        id: "lp:lex.kau.buy",
        sha256: "c3040341914636972e93c189608394b1a5c16b43f82e22ac99e6114968fe047a",
        strings: 442,
        chars: 5642,
    },
    LpPin {
        id: "lp:lex.warau.laugh",
        sha256: "35b9ff03d3a2a4796b7643509a1a92ba22cca133ab3b54b8933ebade4870dd8c",
        strings: 472,
        chars: 6647,
    },
    LpPin {
        id: "lp:lex.tasukeru.rescue",
        sha256: "7cf8f6721e2add64a799746735d130f4f812e61cbd3fe4e1f31276d3539786ee",
        strings: 486,
        chars: 6706,
    },
    LpPin {
        id: "lp:lex.isogashii.busy",
        sha256: "ce9d74590398e78c923880646597cf2bafa70a80ef54e9d802237f17a722baf0",
        strings: 412,
        chars: 5917,
    },
    LpPin {
        id: "lp:lex.ocha.tea",
        sha256: "667870d84018ed69d034b00526fd8f7000a0b61b13c06494b07ddcdca1f5096d",
        strings: 438,
        chars: 5528,
    },
];

const P2B_PINS: [LpPin; 22] = [
    LpPin {
        id: "lp:lex.tsumetai.cold-touch",
        sha256: "5e50e3346562b5099d96d070e2c4e192bc7d6d17134e2d75f6126c6af543100d",
        strings: 475,
        chars: 6624,
    },
    LpPin {
        id: "lp:lex.naku.cry",
        sha256: "723cde39445868c4195d401312913efbe80ecb16c6873039e978d6e7b37a5a38",
        strings: 592,
        chars: 7699,
    },
    LpPin {
        id: "lp:gram.datta.plain-copula-past",
        sha256: "b160f2ec7b4af5b755ea16727d3b2b6d98547f795aa5b14309f3c95a210f18e4",
        strings: 722,
        chars: 9884,
    },
    LpPin {
        id: "lp:gram.ni.destination",
        sha256: "e463a575b211d5b916824fdf396a2cce1ac0454ac777e9231e2331e259839e9d",
        strings: 737,
        chars: 9710,
    },
    LpPin {
        id: "lp:gram.ni.time",
        sha256: "3a5d469e028789b091650aa3f9c9c584f3e38c0d225a5c9b050c043e496ae6a3",
        strings: 718,
        chars: 8945,
    },
    LpPin {
        id: "lp:gram.de.action-place",
        sha256: "bb5daeaa19b998e4a669506cd22ee68b3bf509088673e3280da40b6bda199ad6",
        strings: 708,
        chars: 10027,
    },
    LpPin {
        id: "lp:lex.nomu.take-medicine",
        sha256: "4b4b954319bbd2617c2457ef7b255989b6ef1ea3c1dae8d7426970a617f7e189",
        strings: 729,
        chars: 10227,
    },
    LpPin {
        id: "lp:lex.itsumo.always",
        sha256: "e996aba4b551797c7bb4bd7ae8e7ae992820134e5230b5f6f1c03725188ad96f",
        strings: 761,
        chars: 10114,
    },
    LpPin {
        id: "lp:lex.nanika.something",
        sha256: "c23c4e50a8593cd5da7e41fee08faf19f689327cd93b2c85fd280bd346174127",
        strings: 653,
        chars: 9386,
    },
    LpPin {
        id: "lp:lex.asobu.hang-out",
        sha256: "db0b2e870649422352bef883f37d27318a25a2751cf7943872d4244362199333",
        strings: 589,
        chars: 8021,
    },
    LpPin {
        id: "lp:lex.utau.sing",
        sha256: "69600d63ff2948f02181312f5a04110f9d8dae441d4d46a656b97b3ef01bfbe0",
        strings: 667,
        chars: 9040,
    },
    LpPin {
        id: "lp:lex.kusuri.medicine",
        sha256: "d24b3aa465fbbff7d98a60f334a9e133527ae8ad899e6349230cbc0a6ffaeab8",
        strings: 518,
        chars: 6782,
    },
    LpPin {
        id: "lp:lex.matsu.wait",
        sha256: "2e9aae80f25c1ef2a6142e5414e81b288ab7b9a0a7f4b4cf8655f4998a9f8d35",
        strings: 563,
        chars: 7625,
    },
    LpPin {
        id: "lp:lex.kariru.borrow",
        sha256: "d59098d20b1ea50a5d1d1eebfbc02af57f327122f0456f9aa720cb82d4253fe0",
        strings: 682,
        chars: 9174,
    },
    LpPin {
        id: "lp:lex.narau.learn-from",
        sha256: "63b422a29498370ef85c5cd83cfa17d49c3be6ff744254144df7be43d0915d61",
        strings: 685,
        chars: 9757,
    },
    LpPin {
        id: "lp:lex.sasou.invite",
        sha256: "b4534ad210ef1669e8c26148d9367882fe852486532ec0f5decf417e352b97b2",
        strings: 560,
        chars: 7691,
    },
    LpPin {
        id: "lp:lex.tatsu.stand",
        sha256: "11d795e17a30ed5e547629aaa12e6b8ffa5d82e6db2d4ff82c139fc146860654",
        strings: 601,
        chars: 8326,
    },
    LpPin {
        id: "lp:lex.komaru.be-stuck",
        sha256: "337ed45660994ae7b2d87806cc6c8cb30cc066493006f600fba3ad473a55cce0",
        strings: 552,
        chars: 7793,
    },
    LpPin {
        id: "lp:lex.chichi.my-father",
        sha256: "dc4efe6b3824fe9a3966d07a8fac5d2b4cb4de5b5bdc01c2f11758d4015a1d1d",
        strings: 595,
        chars: 8215,
    },
    LpPin {
        id: "lp:gram.de-wa-arimasen.polite-copula-negative",
        sha256: "b75fcb87c6cbcda68887b54e43585c9d868fb5edc733da9a222e43d35045f9c5",
        strings: 495,
        chars: 7905,
    },
    LpPin {
        id: "lp:lex.otouto.my-little-brother",
        sha256: "6f8c50bdbe2ba4499bb9714974d29b499b20f090d61d5a8fed6871a6a3b96d88",
        strings: 711,
        chars: 9679,
    },
    LpPin {
        id: "lp:lex.obaachan.grandma",
        sha256: "8f6113d8e1dbcf97465032aebce0304d837c940c5af84b350aa2dc3756ecddca",
        strings: 528,
        chars: 7234,
    },
];

const P3_PINS: [LpPin; 12] = [
    LpPin {
        id: "lp:lex.sobo.my-grandmother",
        sha256: "a000faaafb825c58df128e7fbd4acc5a2f6c7985e2f464cd55fcbe3919c13f83",
        strings: 675,
        chars: 9037,
    },
    LpPin {
        id: "lp:reg.o-prefix.polite",
        sha256: "cd2b0797dcbd29eefd4bc8521bcb084c4f6f2f9e0bbb7370b9bbedbe2a3aa294",
        strings: 715,
        chars: 10213,
    },
    LpPin {
        id: "lp:colloc.oyasumi-no.time-off",
        sha256: "c009275c80ba04375c39e1e1ed12d0a499606609b860ae33cc01ea9d9c7698a0",
        strings: 565,
        chars: 8153,
    },
    LpPin {
        id: "lp:lex.odoru.dance",
        sha256: "731577a43857530ad3d588e670c43327d7baa40619528ffd612aacf41b7436f0",
        strings: 590,
        chars: 7765,
    },
    LpPin {
        id: "lp:colloc.shiranai-hito.stranger",
        sha256: "119a9d473ff23ba6ad1efb688b5747b0c1dec064793dac67d23d8ecaf1d7708e",
        strings: 561,
        chars: 8313,
    },
    LpPin {
        id: "lp:lex.hi.day",
        sha256: "620bfd005d69eb55c3f802a7f75e30a5cf50e58f88c3cf4385f4d8fb4c316a65",
        strings: 767,
        chars: 9103,
    },
    LpPin {
        id: "lp:gram.de.material",
        sha256: "fd890f5871c2c780c82c7c86b3768ee43263af443e90208135c4f5580adfb1e4",
        strings: 614,
        chars: 8010,
    },
    LpPin {
        id: "lp:lex.daidokoro.kitchen",
        sha256: "999b53630428290ceae32ad88e89c342cede051f4dc27f511d3b2b618338e550",
        strings: 684,
        chars: 8987,
    },
    LpPin {
        id: "lp:colloc.dekite-iru.be-made-of",
        sha256: "f84e4d3a3bc5e70f2b6bf43194f1b84763a90f6bd5a9bcc247f759e2ac7245ae",
        strings: 738,
        chars: 9686,
    },
    LpPin {
        id: "lp:lex.ie.house",
        sha256: "e295b8138b4da49e046d378febc109a03dea35be727f83295461fd19f44244af",
        strings: 681,
        chars: 8853,
    },
    LpPin {
        id: "lp:lex.machi.town",
        sha256: "2d57a0caf3de74881e3253fd0c49817225e7d6596448457863071f18fec56647",
        strings: 803,
        chars: 9989,
    },
    LpPin {
        id: "lp:lex.saka.slope",
        sha256: "236bcb1dbfa615a173b965cbdc26f26b40e2349529a1f0a31b6ca8b9f78ebfe9",
        strings: 621,
        chars: 7746,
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

/// Pre-overlay `provenance` pins for LPs whose `content.json` received Gate 22
/// (`p2a:15356`) or mistake-mining pilot patches while keeping `provenance` intact.
fn original_provenance_pin(pack: &str, lid: &str) -> Option<(&'static str, usize)> {
    const OVERRIDES: &[(&str, &str, &str, usize)] = &[
        (
            "p2a",
            "lp:gram.no.noun-link",
            "488dd0be0322f3c5684d43ac0cb178ce9b102aa55ec3cfea3a436022ffb12efd",
            511,
        ),
        (
            "p2a",
            "lp:lex.isogashii.busy",
            "b2733229c3bc380c1993bb59c4120107739a427a7aed9c6257917f26fb3a1665",
            400,
        ),
        (
            "p2b",
            "lp:gram.ni.destination",
            "ef348c63b40f63a57d0c4d24cf9292ae4a2e59a7f078c51193b53da4c2f2f940",
            634,
        ),
        (
            "p2b",
            "lp:gram.de.action-place",
            "2978ad697d780650d48e2f67b8bfcb4f78d180f99df96b3ed51cb3afa9c1da87",
            641,
        ),
        (
            "p2b",
            "lp:lex.itsumo.always",
            "df3413af82f8db9755cee3a2d7adea79e7b071c2bd0c123968e61168961d2eee",
            619,
        ),
        (
            "p2b",
            "lp:lex.kariru.borrow",
            "2c4181fe3f1aa96e6ef131de8bcc3e3b6676079c68647fca4c20f017dea525e2",
            596,
        ),
        (
            "p2b",
            "lp:lex.narau.learn-from",
            "a2126ab2a57c334e952454118c80d84c818b5f1cffb03f76c583e8b5f8e9dc18",
            598,
        ),
        (
            "p2b",
            "lp:lex.tatsu.stand",
            "ac9fee9540cba0562069c0e11af5f3ad5c9dfd5506c616e6ade5c491415c8498",
            512,
        ),
        (
            "p2b",
            "lp:lex.chichi.my-father",
            "e91f147a2e2c14fd2fe0130418642a37e6d291a3a915c12c16dfb15e3fa723a6",
            589,
        ),
        (
            "p2b",
            "lp:lex.otouto.my-little-brother",
            "86d8094f1022f961eda53c9b69f3d204ad0432cad8963d684ca43adc85d8fbd8",
            601,
        ),
        (
            "p3",
            "lp:lex.hi.day",
            "7b4e81ae4b54fc8fda01879587e229c8b48620ce44ab18f5c8018bef66ee38f2",
            649,
        ),
        (
            "p3",
            "lp:lex.ie.house",
            "ca50337c8026662bfcbf9e3e657fe04e160c27f7283f5fb6a6a5ea15ec0b53d3",
            617,
        ),
        (
            "starter",
            "lp:lex.mizu.water",
            "d6f34298df74c91fc0c9e90892cff51ac5a1c6059a193802a874a084f130281b",
            312,
        ),
        (
            "starter",
            "lp:morph.polite-nonpast.godan",
            "cfb2a30f00b458a26a03ba339d393ade2fa29b2f26115111254ca6ac3f09aa15",
            307,
        ),
        (
            "starter",
            "lp:morph.polite-past.mashita",
            "ef075103560e9ef132511f44e13aed59e10cdfa8745ff7cf5f7ea23983e24bfe",
            466,
        ),
        (
            "starter",
            "lp:morph.plain-past.godan-nu-bu-mu",
            "220c4e2f44bcae33607f0d56aea9868fbda5a13fd21556878ee06a0b0be4428d",
            339,
        ),
        (
            "starter",
            "lp:gram.wo.direct-object",
            "532f87059dd3b45ed561652b15bb81213120304f9644b9a0f5b19b7bef498597",
            361,
        ),
        (
            "starter",
            "lp:morph.plain-past.ichidan",
            "b8af80a87b339ec0ea62cf4c2c3073221ee753e048ae57ab27ff0593430551ac",
            288,
        ),
        (
            "p2a",
            "lp:lex.kiku.ask",
            "b415872c9513a1060a6149b41b5a54e73f2c29c54d4a54e5990502c7d9142866",
            511,
        ),
        (
            "p2a",
            "lp:lex.sensei.teacher",
            "8e86c46e66258d3c64b9a27d57771a52a2409c994e2a8968142b7d220aa13a28",
            428,
        ),
        (
            "p2a",
            "lp:lex.hon.book",
            "ab8be4c655172a8b1b850f00b30ba774851815ed3994286b4c9b95197ac4d242",
            382,
        ),
        (
            "p2a",
            "lp:gram.to.with",
            "214918e87939b5239fdfbaf7b37a251ac51681669cff979892a48760ccb4ee5c",
            528,
        ),
        (
            "p2b",
            "lp:gram.ni.time",
            "7eb432de2633e987557e547894f54f9ca4973db9ba4360817a8064692ffa6b18",
            646,
        ),
        (
            "p2a",
            "lp:lex.iu.say",
            "6f7e7c1ee63819bbabc5e36341d3016dc6e16aac62191eff920dcb4c6b47b806",
            574,
        ),
        (
            "p2b",
            "lp:gram.datta.plain-copula-past",
            "c03f1b708708b6f93697117dd50d9eca92e1912408fb8899895524f634e00574",
            542,
        ),
        (
            "starter",
            "lp:morph.plain-past.godan-u-tsu-ru",
            "24f354c0286b2648c371438158f1083cbd1cb33479751ecf2bde993c1f29866a",
            214,
        ),
        (
            "p2a",
            "lp:lex.kono.this",
            "42a5ccbf96eb403e65890e347b79a0dff117ea3e397371ee535bdce1836f07d3",
            542,
        ),
        (
            "p2a",
            "lp:lex.neru.sleep",
            "76e50b7678cc7886ad1db426d88fde12e45cceaf257dfcba9b4437482f213f39",
            386,
        ),
        (
            "p2b",
            "lp:lex.tsumetai.cold-touch",
            "0037df878327f0b426bb21b6e8b6e717c3be8f25d959b7944f7e7fb8d9dd7fdc",
            469,
        ),
        (
            "p2b",
            "lp:gram.de-wa-arimasen.polite-copula-negative",
            "252ea372045ce502d5e3cb32e241dc1ca96b2a4b91bed6097baf2e8cf1f84717",
            439,
        ),
        (
            "p3",
            "lp:colloc.oyasumi-no.time-off",
            "1e224784506fe6836bc1a762dfb01b1d998428023a9b94e97fafabe5e476dfb1",
            565,
        ),
        (
            "p3",
            "lp:lex.machi.town",
            "5cefbd512d224c123f5bea45920c853fbcee35c943fc8c2f88b7a77ec1550339",
            618,
        ),
        (
            "starter",
            "lp:disc.arigatou-gozaimasu.polite-thanks",
            "7e97779ca2993ad049a7d5229f90be0041c402da79b30e787c4bb517b9a7876a",
            201,
        ),
        (
            "starter",
            "lp:exc.iku.plain-past",
            "820b1c9755008a22311aee18d27c866742ada7125645bbccf3326976c16f7f8d",
            201,
        ),
        (
            "p2a",
            "lp:gram.kudasai.request",
            "ed13e4d1746e59120e4408140f65e36477b584c4c338f3d97a85ab2d617763b5",
            421,
        ),
        (
            "p3",
            "lp:reg.o-prefix.polite",
            "ece75286f85138980344cf85e80dcb017a3f8a57815ca7144ff60f11425fee4a",
            525,
        ),
        (
            "p2b",
            "lp:lex.nomu.take-medicine",
            "68dbfda02137ba661740494e9f03b9e325e6b666257dd670902f32889d443983",
            564,
        ),
        (
            "p2b",
            "lp:lex.utau.sing",
            "f00f7349d100f88dad649cc19f60b2f197f40415c49065824e38188eb3246fc5",
            591,
        ),
        (
            "starter",
            "lp:gram.ni.source-giver",
            "7acfb22399e2532a3f37b06d1de066914480928c8eed49d2ebd61467fb22c539",
            553,
        ),
        (
            "p2b",
            "lp:lex.naku.cry",
            "da3b7fb6e15c5d6b5d9ba8ca5c26167d27e7d60862db2d1dba74967ba2751739",
            551,
        ),
        (
            "p3",
            "lp:lex.daidokoro.kitchen",
            "a4b92e1e3e08be034ba3018aa749e0c52232fb5e7941e078144ad4f48861947c",
            661,
        ),
    ];
    OVERRIDES
        .iter()
        .find(|(p, id, _, _)| *p == pack && *id == lid)
        .map(|(_, _, sha, strings)| (*sha, *strings))
}

fn verify_staged_pack(spec: &PackSpec) -> LpGraph {
    let root = repo_root();
    let pack = spec.name;
    let graph_path = root.join(format!("data/staged/{pack}/lp-graph.json"));
    let (graph_raw, graph) = load_and_roundtrip_graph(&graph_path);

    assert_eq!(graph.schema_version, SCHEMA_VERSION, "{pack}");
    assert_eq!(graph.edition_id.as_str(), "v1.1.0", "{pack}");
    assert_eq!(
        graph.edition_digest.as_deref(),
        Some("sha256:ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334"),
        "{pack}"
    );
    assert_eq!(
        graph.fixture_origin,
        FixtureOrigin::EditionContent,
        "{pack}"
    );
    assert_eq!(graph.nodes.len(), spec.expected_nodes, "{pack}");
    assert_eq!(graph.prompts.len(), spec.expected_prompts, "{pack}");
    assert_eq!(
        graph.external_scaffolds.len(),
        spec.expected_ext_scaffolds,
        "{pack}"
    );

    for held in spec.expected_held_ids {
        assert!(
            !graph.nodes.contains_key(&LpId::from(*held)),
            "{pack}: {held}"
        );
        let slug = held.strip_prefix("lp:").expect("lp prefix");
        for role in ["intro", "probe", "delayed_1", "delayed_2"] {
            let sid = format!("st:{slug}/{role}");
            assert!(
                !graph.prompts.contains_key(&PromptId::from(sid.as_str())),
                "{pack}: held prompt {sid} leaked"
            );
            assert!(
                !graph_raw.contains(&sid),
                "{pack}: held prompt id {sid} in raw graph"
            );
        }
        if spec.check_no_held_id_in_staged_body {
            assert!(
                !graph_raw.contains(held),
                "{pack}: held LP id {held} in raw graph"
            );
        }
    }
    for held_text in spec.expected_held_texts {
        assert!(
            !graph_raw.contains(held_text),
            "{pack}: held text leaked into lp-graph.json"
        );
    }

    let expected_ticket = format!("{}:{}", spec.reviewer_id, spec.review_lease);
    let mut provided_roots = 0_usize;
    for (lid, node) in &graph.nodes {
        assert_eq!(&node.id, lid, "{pack}: {lid}");
        assert_eq!(node.edition.as_str(), "v1.1.0", "{pack}: {lid}");
        assert!(node.utility.is_valid(), "{pack}: {lid}");
        assert_eq!(
            node.intro_spec.status,
            IntroStatus::Approved,
            "{pack}: {lid}"
        );
        assert_eq!(
            node.intro_spec.reviewer_id.as_deref(),
            Some(spec.reviewer_id),
            "{pack}: {lid}"
        );
        assert_eq!(
            node.intro_spec.author_model_family,
            Some(AuthorModelFamily::ClaudeOpus),
            "{pack}: {lid}"
        );
        assert_eq!(
            node.intro_spec.content_ref.as_deref(),
            Some(format!("data/staged/{pack}/content.json#{lid}#explanation").as_str()),
            "{pack}: {lid}"
        );
        let intro_pid = node
            .intro_spec
            .distinct_intro_prompt_id
            .as_ref()
            .expect("distinct_intro_prompt_id");
        assert!(graph.prompts.contains_key(intro_pid), "{pack}: {intro_pid}");
        assert_eq!(node.lineage.origin, LineageOrigin::Created, "{pack}: {lid}");
        assert!(node.lineage.parents.is_empty(), "{pack}: {lid}");
        assert_eq!(node.lineage.status, LineageStatus::Active, "{pack}: {lid}");
        assert_eq!(
            node.lineage.review_ticket.as_deref(),
            Some(expected_ticket.as_str()),
            "{pack}: {lid}"
        );
        assert!(node.source_provenance.is_none(), "{pack}: {lid}");
        if let Some(rk) = node.root {
            assert_eq!(rk, RootKind::ProvidedScaffold, "{pack}: {lid}");
            assert!(node.prereqs.is_empty(), "{pack}: root {lid} has prereqs");
            provided_roots += 1;
        }
        let contract_ref = node
            .to_contract_ref(graph.fixture_origin, graph.edition_digest.as_deref())
            .expect("valid contract ref");
        assert!(contract_ref.rubric_points_eligible, "{pack}: {lid}");
    }
    assert_eq!(provided_roots, spec.expected_roots, "{pack}");

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid, "{pack}: {pid}");
        assert_eq!(prompt.status, ApprovalStatus::Approved, "{pack}: {pid}");
        assert!(!prompt.is_holdout, "{pack}: {pid}");
        assert!(graph.nodes.contains_key(&prompt.target_lp), "{pack}: {pid}");
        for ext in &prompt.external_scaffolds {
            assert!(
                graph.external_scaffolds.contains(ext),
                "{pack}: {pid} missing ext {ext}"
            );
        }
    }

    let report = audit_graph_file(&graph_path, &AuditConfig::default())
        .unwrap_or_else(|e| panic!("audit_graph_file failed for {pack}: {e}"));
    assert!(report.rubric_eligible, "{pack}");
    assert!(!report.passed, "{pack}");
    assert!(report.fires_cap_89(), "{pack}");
    assert_eq!(
        report.report.summary.total_lps, spec.expected_nodes,
        "{pack}"
    );
    assert_eq!(
        report.report.summary.unscaffolded_lps, spec.expected_unscaffolded_lps,
        "{pack}"
    );
    assert_no_structural_or_cycle_blockers(&report.report.blockers, pack);

    let content_raw = fs::read_to_string(root.join(format!("data/staged/{pack}/content.json")))
        .unwrap_or_else(|e| panic!("read {pack} content.json: {e}"));
    assert_no_local_paths(&content_raw, &format!("{pack} content.json"));
    for held_text in spec.expected_held_texts {
        assert!(
            !content_raw.contains(held_text),
            "{pack}: held sentence text leaked into content.json"
        );
    }

    let doc: Value = serde_json::from_str(&content_raw).expect("parse content.json");
    let top_keys: Vec<&str> = doc
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(top_keys, EXPECTED_CONTENT_TOP_KEYS, "{pack} top keys");
    assert_eq!(doc["schema"], "kotogram-staged-content/v1", "{pack}");
    assert_eq!(doc["source_schema"], spec.source_schema, "{pack}");
    assert_eq!(doc["batch"], pack, "{pack}");
    assert_eq!(doc["edition"], "v1.1.0", "{pack}");
    assert_eq!(doc["rubric_eligible"], true, "{pack}");
    assert_eq!(doc["staging_status"], "ratified", "{pack}");
    assert_eq!(
        doc["graph_ref"],
        format!("data/staged/{pack}/lp-graph.json"),
        "{pack}"
    );
    assert_eq!(doc["dispositions_ref"], Value::Null, "{pack}");
    assert_eq!(
        doc["excluded_held_lp_ids"],
        json!(spec.expected_held_ids),
        "{pack}"
    );

    let quar = doc["quarantined_lps"]
        .as_array()
        .expect("quarantined_lps array");
    assert_eq!(quar.len(), spec.expected_held_ids.len(), "{pack}");
    let quar_ids: Vec<&str> = quar
        .iter()
        .map(|q| q["id"].as_str().expect("quar id"))
        .collect();
    assert_eq!(quar_ids, spec.expected_held_ids, "{pack}");

    let overlap_ids: Vec<&str> = doc["overlaps"]
        .as_array()
        .expect("overlaps array")
        .iter()
        .map(|o| o["lp"].as_str().expect("overlap lp"))
        .collect();
    assert_eq!(overlap_ids, spec.expected_batch0_overlaps, "{pack}");

    let prov = &doc["provenance"];
    assert_eq!(
        prov["source_content_sha256"], spec.source_content_sha256,
        "{pack}"
    );
    assert_eq!(
        prov["review_verdicts_sha256"], spec.review_verdicts_sha256,
        "{pack}"
    );
    assert_eq!(
        prov["review_report_sha256"], spec.review_report_sha256,
        "{pack}"
    );
    assert_eq!(prov["reviewer_id"], spec.reviewer_id, "{pack}");
    assert_eq!(prov["review_lease"], spec.review_lease, "{pack}");
    assert_eq!(prov["review_fence"], spec.review_fence, "{pack}");
    assert_eq!(prov["verbatim_filter_only"], false, "{pack}");
    assert_eq!(prov["prose_characters_edited"], 0, "{pack}");
    let rec = &prov["id_drift_reconciliation"];
    assert_eq!(rec["mechanical_lp_id_only"], true, "{pack}");
    assert_eq!(rec["prose_characters_edited"], 0, "{pack}");
    assert_eq!(prov["legacy_prose_copied"], false, "{pack}");
    assert_eq!(prov["learning_points_count"], spec.expected_nodes, "{pack}");
    assert_eq!(prov["sentences_count"], spec.expected_prompts, "{pack}");

    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["rules"]).expect("ser rules")),
        spec.expected_rules_sha256,
        "{pack} rules sha"
    );
    let restored_lps: Vec<Value> = doc["learning_points"]
        .as_array()
        .expect("learning_points array")
        .iter()
        .map(|lp| {
            assert_eq!(lp["status"], "approved", "{pack}");
            let mut copy = lp.clone();
            copy["status"] = json!("staged_pending_independent_review");
            copy
        })
        .collect();
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&restored_lps).expect("ser lps")),
        spec.expected_lps_sha256,
        "{pack} learning_points sha"
    );

    if spec.check_no_held_id_in_staged_body {
        let lps_str = serde_json::to_string(&doc["learning_points"]).expect("ser lps str");
        for held in spec.expected_held_ids {
            assert!(
                !lps_str.contains(held),
                "{pack}: held LP id {held} in learning_points"
            );
        }
    }

    let lps = doc["learning_points"]
        .as_array()
        .expect("learning_points array");
    assert_eq!(lps.len(), spec.pins.len(), "{pack}");
    let (total_strings, total_chars) = count_strings_and_chars(&Value::Array(restored_lps.clone()));
    assert_eq!(
        total_strings, spec.expected_total_strings,
        "{pack} total strings"
    );
    assert_eq!(total_chars, spec.expected_total_chars, "{pack} total chars");

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    for ((lp, restored_lp), pin) in lps.iter().zip(restored_lps.iter()).zip(spec.pins) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id, "{pack} LP order");
        assert!(content_lp_ids.insert(LpId::from(lid)));

        let actual_sha = sha256_hex(&serde_json::to_vec(restored_lp).expect("ser lp"));
        assert_eq!(
            actual_sha, pin.sha256,
            "{pack} canonical sha drift on {lid}"
        );
        let (expected_prov_sha, expected_prov_strings) =
            original_provenance_pin(pack, lid).unwrap_or((pin.sha256, pin.strings));
        assert_eq!(
            prov["per_lp_canonical_sha256"][lid].as_str(),
            Some(expected_prov_sha),
            "{pack} provenance sha mismatch on {lid}"
        );

        let (sc, cc) = count_strings_and_chars(restored_lp);
        assert_eq!(sc, pin.strings, "{pack} string count drift on {lid}");
        assert_eq!(cc, pin.chars, "{pack} char count drift on {lid}");
        assert_eq!(
            prov["per_lp_string_counts"][lid].as_u64(),
            Some(expected_prov_strings as u64),
            "{pack} provenance string count mismatch on {lid}"
        );

        for sent in lp["sentences"].as_array().expect("sentences array") {
            let sid = sent["id"].as_str().expect("sentence id");
            assert!(content_sent_ids.insert(PromptId::from(sid)));
        }
    }

    let graph_lp_ids: BTreeSet<LpId> = graph.nodes.keys().cloned().collect();
    let graph_prompt_ids: BTreeSet<PromptId> = graph.prompts.keys().cloned().collect();
    assert_eq!(content_lp_ids, graph_lp_ids, "{pack} LP ID set mismatch");
    assert_eq!(
        content_sent_ids, graph_prompt_ids,
        "{pack} prompt ID set mismatch"
    );

    graph
}

#[test]
fn starter_staged_graph_and_content_are_valid_and_verbatim() {
    let spec = PackSpec {
        name: "starter",
        source_schema: "kotogram-curator-starter-pack/v1",
        source_content_sha256: "090ac3751cb6b3dddfdda2e9e58f48c40da449c3bc896b057c39026d1926abde",
        review_verdicts_sha256: "f562f966d9f871057d142542e4df01d93eb96fb60d9c0f3addde2d79207f9cbb",
        review_report_sha256: "698fc82e503490b417bc720dd19c3499fece2146ec701ccce0c5c0c4d4c0c816",
        reviewer_id: "review-starter-patch",
        review_lease: "lse_50",
        review_fence: 50,
        expected_nodes: 20,
        expected_prompts: 80,
        expected_roots: 5,
        expected_unscaffolded_lps: 0,
        expected_ext_scaffolds: 82,
        expected_held_ids: &[
            "lp:disc.tokoro-wo.apologetic-preface",
            "lp:gram.to-ittemo-kagon-de-wa-nai.not-exaggeration",
            "lp:gram.tokoro-wo.caught-mid-scene",
        ],
        expected_held_texts: &[
            "遠いところをありがとうございます。",
            "このチームは彼女が支えていると言っても過言ではありません。",
            "寝ているところを友達に起こされました。",
        ],
        expected_batch0_overlaps: &[
            "lp:gram.ni.passive-agent",
            "lp:gram.ni.source-giver",
            "lp:gram.passive.adversative-indirect",
        ],
        expected_rules_sha256: "f0b60fc39620fa02a84d848bf511bd3731279163cca8949ed26a057bc89943ed",
        expected_lps_sha256: "7b0198ffb0d52b19557ec960ba001e224fc750a2d60060696c004fc0013de504",
        expected_total_strings: 7514,
        expected_total_chars: 108502,
        check_no_held_id_in_staged_body: true,
        pins: &STARTER_PINS,
    };
    let graph = verify_staged_pack(&spec);

    for (lid, node) in &graph.nodes {
        let expected_gating = if lid.as_str() == "lp:disc.konnichiwa.hello-daytime" {
            RegisterGating::FlexibleAlternateMeaning
        } else {
            RegisterGating::RequiredExact
        };
        assert_eq!(
            node.register_profile.register_gating, expected_gating,
            "{lid}"
        );
        assert!(!node.evidence_rules.required_spans.is_empty(), "{lid}");
    }

    let soft_seq_lps: BTreeSet<&str> = graph
        .nodes
        .iter()
        .filter(|(_, n)| !n.soft_sequence.is_empty())
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(
        soft_seq_lps,
        BTreeSet::from([
            "lp:exc.iku.plain-past",
            "lp:gram.ni.passive-agent",
            "lp:lex.kinou.yesterday",
            "lp:morph.polite-past.mashita",
        ])
    );
}

#[test]
fn p2a_staged_graph_and_content_are_valid_and_verbatim() {
    let spec = PackSpec {
        name: "p2a",
        source_schema: "kotogram-curator-support-pack/v1",
        source_content_sha256: "80f397df7062bb37b6c1e49d9d88b9a3f2c668b894dcfcb47ad7065563236312",
        review_verdicts_sha256: "ea3a27b285aca1ce07131d3c44b68df5ea2bddf0a15fcaa6e7429d4f83d6475d",
        review_report_sha256: "7515d51054eeebe267e26fdbb5ae2605939c117cec7cb75b723a56120bd58807",
        reviewer_id: "review-p2a-fixes",
        review_lease: "lse_55",
        review_fence: 55,
        expected_nodes: 19,
        expected_prompts: 76,
        expected_roots: 10,
        expected_unscaffolded_lps: 1,
        expected_ext_scaffolds: 38,
        expected_held_ids: &["lp:lex.toru.photograph"],
        expected_held_texts: &["撮ります。"],
        expected_batch0_overlaps: &["lp:gram.no.noun-link"],
        expected_rules_sha256: "72cd3a1a74ffec863659d31c3827fee488654cc83706a41c403be5476ddf334d",
        expected_lps_sha256: "96e9c96cb1d0ff8b88b3406d3037c2c1b3d29e06694e10aa2e0622d806a5e8b9",
        expected_total_strings: 9166,
        expected_total_chars: 121871,
        check_no_held_id_in_staged_body: false,
        pins: &P2A_PINS,
    };
    verify_staged_pack(&spec);
}

#[test]
fn p2b_staged_graph_and_content_are_valid_and_verbatim() {
    let spec = PackSpec {
        name: "p2b",
        source_schema: "kotogram-curator-support-pack/v1",
        source_content_sha256: "4f443458a160239166c025de12f79daaf7b5d781079810434fa27ac2ba6a3f66",
        review_verdicts_sha256: "f4b91b39628ef5e97286d99f2037fc91a25161fe3902377bbb881a53e25a16bb",
        review_report_sha256: "10a77f5fc94f38005e20ea89024c6422e0e82256cc395458e5ede413c3e60037",
        reviewer_id: "review-p2b-fixes",
        review_lease: "lse_89",
        review_fence: 89,
        expected_nodes: 22,
        expected_prompts: 88,
        expected_roots: 0,
        expected_unscaffolded_lps: 0,
        expected_ext_scaffolds: 52,
        expected_held_ids: &[
            "lp:lex.akeru.open-something",
            "lp:lex.tanomu.ask-favour",
            "lp:lex.yasumu.take-off",
        ],
        expected_held_texts: &["お茶を開けます。", "父が頼んでいます。", "明日休みます。"],
        expected_batch0_overlaps: &[],
        expected_rules_sha256: "b4e11d89b6d7755538af0a0a0f13e0a01eddc8c977b2dca4bb78b2cc4293d442",
        expected_lps_sha256: "8debe5d74b5409a1af69520270f015753e2356363464891549a612272151b9c1",
        expected_total_strings: 13841,
        expected_total_chars: 189858,
        check_no_held_id_in_staged_body: false,
        pins: &P2B_PINS,
    };
    verify_staged_pack(&spec);
}

#[test]
fn p3_staged_graph_and_content_are_valid_and_verbatim() {
    let spec = PackSpec {
        name: "p3",
        source_schema: "kotogram-curator-support-pack/v1",
        source_content_sha256: "da0d803e4c990c29afb92ff5422ca930417cdbdced1ed5e6c1be39ef839a2e6b",
        review_verdicts_sha256: "72a812e20cff57b8515645423b8e49671856d8f8ea780f149fc2946f85599d06",
        review_report_sha256: "08c0daed83faeed93cbecbd330197217286437b8261ca7c55f5ec997d539a481",
        reviewer_id: "review-support-p3",
        review_lease: "lse_64",
        review_fence: 64,
        expected_nodes: 12,
        expected_prompts: 48,
        expected_roots: 0,
        expected_unscaffolded_lps: 0,
        expected_ext_scaffolds: 57,
        expected_held_ids: &[
            "lp:lex.chuushin.centre",
            "lp:lex.douryou.coworker",
            "lp:lex.ryokou-chuu.during-trip",
        ],
        expected_held_texts: &[
            "祖母はいつも家の中心です。",
            "同僚は明日休みます。",
            "先生は旅行中です。",
        ],
        expected_batch0_overlaps: &[],
        expected_rules_sha256: "5eb9d08d27c02266c167d4757881b3964ddf8234df0aa90dc548746375cfd549",
        expected_lps_sha256: "fd0e9b306a19743ab70be2dca388cb0b507d6cac0e13c503f09421980966bc35",
        expected_total_strings: 8014,
        expected_total_chars: 105855,
        check_no_held_id_in_staged_body: true,
        pins: &P3_PINS,
    };
    verify_staged_pack(&spec);
}

#[test]
fn all_eight_staged_graphs_have_zero_unexpected_collisions() {
    let root = repo_root();
    let support_packs = ["starter", "p1", "p2a", "p2b", "p3"];
    let all_packs = [
        "starter", "p1", "p2a", "p2b", "p3", "batch0", "batch1", "batch2",
    ];

    let mut support_lps = BTreeSet::new();
    let mut support_prompts = 0_usize;
    let mut support_held_total = 0_usize;
    for pack in support_packs {
        let (_, g) =
            load_and_roundtrip_graph(&root.join(format!("data/staged/{pack}/lp-graph.json")));
        for lid in g.nodes.keys() {
            assert!(
                support_lps.insert(lid.as_str().to_owned()),
                "support overlap: {lid} in {pack}"
            );
        }
        support_prompts += g.prompts.len();
        let c: Value = serde_json::from_str(
            &fs::read_to_string(root.join(format!("data/staged/{pack}/content.json")))
                .expect("read support content"),
        )
        .expect("parse support content");
        support_held_total += c["excluded_held_lp_ids"].as_array().expect("held").len();
    }
    assert_eq!(support_lps.len(), 88);
    assert_eq!(support_prompts, 352);
    assert_eq!(support_held_total, 10);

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
        "unexpected prompt ID collisions: {prompt_collisions:?}"
    );
    assert_eq!(prompt_owners.len(), 732);

    // Exactly 4 accepted LP IDs intentionally overlap with batch0 under Batch 0's
    // declared sentence-pooling rule (distinct st: vs st:b0. prompt IDs).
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
    assert_eq!(raw_lp_records, 183);
    assert_eq!(lp_owners.len(), 179);

    // Cross-check all 4 against data/staged/batch0/content.json's overlaps array.
    let b0_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/batch0/content.json")).expect("read batch0"),
    )
    .expect("parse batch0");
    let b0_overlap_map: BTreeMap<&str, &Value> = b0_doc["overlaps"]
        .as_array()
        .expect("b0 overlaps")
        .iter()
        .filter(|o| matches!(o["also_in"].as_str(), Some("starter_pack" | "p2a_pack")))
        .map(|o| (o["lp"].as_str().expect("lp"), o))
        .collect();
    for (&lid, owners) in &expected_overlaps {
        let b0_entry = b0_overlap_map
            .get(lid)
            .unwrap_or_else(|| panic!("{lid} missing from batch0 overlaps"));
        let pack = owners[0];
        let p_doc: Value = serde_json::from_str(
            &fs::read_to_string(root.join(format!("data/staged/{pack}/content.json")))
                .expect("read pack content"),
        )
        .expect("parse pack content");
        let p_entry = p_doc["overlaps"]
            .as_array()
            .expect("pack overlaps")
            .iter()
            .find(|o| o["lp"].as_str() == Some(lid))
            .unwrap_or_else(|| panic!("{lid} missing from {pack} overlaps"));
        assert_eq!(
            p_entry["sentences_here"], b0_entry["sentences_there"],
            "{lid}"
        );
        assert_eq!(
            p_entry["sentences_there"], b0_entry["sentences_here"],
            "{lid}"
        );
    }
}

#[test]
fn batch2_starter_merge_targets_resolve_in_staged_starter_graph() {
    let root = repo_root();
    let (_, starter_graph) =
        load_and_roundtrip_graph(&root.join("data/staged/starter/lp-graph.json"));
    let starter_content: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/staged/starter/content.json"))
            .expect("read starter content"),
    )
    .expect("parse starter content");
    let starter_pack_sha = starter_content["provenance"]["source_content_sha256"]
        .as_str()
        .expect("starter sha");
    let starter_report_sha = starter_content["provenance"]["review_report_sha256"]
        .as_str()
        .expect("starter report sha");

    for required_lp in [
        "lp:gram.desu.polite-copula",
        "lp:gram.passive.direct",
        "lp:morph.passive.godan",
        "lp:morph.passive.ichidan",
    ] {
        assert!(
            starter_graph.nodes.contains_key(&LpId::from(required_lp)),
            "missing Batch 2 merge/form target {required_lp} in staged starter graph"
        );
    }

    let b2_disp: Value = serde_json::from_str(
        &fs::read_to_string(root.join("data/dispositions/batch2.json")).expect("read batch2 disp"),
    )
    .expect("parse batch2 disp");
    let mut checked_files = BTreeSet::new();
    for entry in b2_disp["files"].as_array().expect("files array") {
        if entry["disposition"].as_str() != Some("merged_into") {
            continue;
        }
        let merge = &entry["merge"];
        if merge["target_pack"].as_str()
            != Some("curator-starter-patch/revised-starter-pack-v2.json")
        {
            continue;
        }
        let fname = entry["file"].as_str().expect("file");
        checked_files.insert(fname);
        assert_eq!(
            merge["target_pack_sha256"].as_str(),
            Some(starter_pack_sha),
            "{fname}"
        );
        assert_eq!(
            merge["target_review"]["sha256"].as_str(),
            Some(starter_report_sha),
            "{fname}"
        );
        let target_lp = merge["target_lp"].as_str().expect("target_lp");
        assert!(
            starter_graph.nodes.contains_key(&LpId::from(target_lp)),
            "{fname}: missing {target_lp}"
        );
        for sid in merge["target_sentences"]
            .as_array()
            .expect("target_sentences")
        {
            let sid = sid.as_str().expect("sid");
            assert!(
                starter_graph.prompts.contains_key(&PromptId::from(sid)),
                "{fname}: missing prompt {sid}"
            );
        }
        for flp in merge["target_form_lps"]
            .as_array()
            .expect("target_form_lps")
        {
            let flp = flp.as_str().expect("flp");
            assert!(
                starter_graph.nodes.contains_key(&LpId::from(flp)),
                "{fname}: missing form LP {flp}"
            );
        }
    }
    assert_eq!(
        checked_files,
        BTreeSet::from([
            "Verb[(ら)れる] (direct passive).yaml",
            "です (polite copula).yaml",
        ])
    );
}
