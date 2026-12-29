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
        id: "lp:disc.konnichiwa",
        sha256: "f383f714004cb139d71100a5dc251152c3700dddcb8e9c4721de3b97026ad3bd",
        strings: 175,
        chars: 2812,
    },
    LpPin {
        id: "lp:disc.sumimasen",
        sha256: "5df44ea7acdc4618bb4617c5d4caddb46905bf77c066195f3e14ab6fe1508374",
        strings: 335,
        chars: 4743,
    },
    LpPin {
        id: "lp:disc.arigatou-gozaimasu",
        sha256: "e56d2d2d39e263d98b8465bff4fec8c33a3cbbd00100ba26b5436c1072b6ea71",
        strings: 201,
        chars: 3283,
    },
    LpPin {
        id: "lp:lex.mizu.water",
        sha256: "2ff4220f4cd0f7308e36b6515b58e0503b90c4a57e571a34a4f3d3802952b168",
        strings: 309,
        chars: 3445,
    },
    LpPin {
        id: "lp:lex.nomu.drink",
        sha256: "b58fccbb808d241b7f11a42ad8db5a940779b9d4f3e2a1f9f7e7a5c194b378cb",
        strings: 334,
        chars: 4143,
    },
    LpPin {
        id: "lp:gram.desu.polite-copula",
        sha256: "55db1acb61e34906917f424cf2444a1d8554b5ed56e69be70a70b784cb75205b",
        strings: 231,
        chars: 3169,
    },
    LpPin {
        id: "lp:morph.polite-nonpast.godan",
        sha256: "cfb2a30f00b458a26a03ba339d393ade2fa29b2f26115111254ca6ac3f09aa15",
        strings: 307,
        chars: 4583,
    },
    LpPin {
        id: "lp:morph.polite-past.mashita",
        sha256: "ef075103560e9ef132511f44e13aed59e10cdfa8745ff7cf5f7ea23983e24bfe",
        strings: 466,
        chars: 6728,
    },
    LpPin {
        id: "lp:morph.plain-past.godan-nu-bu-mu",
        sha256: "220c4e2f44bcae33607f0d56aea9868fbda5a13fd21556878ee06a0b0be4428d",
        strings: 339,
        chars: 4873,
    },
    LpPin {
        id: "lp:lex.kinou.yesterday",
        sha256: "a9db55765a280075259ecd29a969aca497e6428ae997e2210b80735c652fd063",
        strings: 244,
        chars: 3382,
    },
    LpPin {
        id: "lp:gram.wo.direct-object",
        sha256: "3413f88f2c475f139b47d3894a5a9f616e517cf6f3b36ba00de18c3b76e7f325",
        strings: 361,
        chars: 5052,
    },
    LpPin {
        id: "lp:morph.plain-past.ichidan",
        sha256: "b8af80a87b339ec0ea62cf4c2c3073221ee753e048ae57ab27ff0593430551ac",
        strings: 288,
        chars: 4139,
    },
    LpPin {
        id: "lp:morph.plain-past.godan-u-tsu-ru",
        sha256: "24f354c0286b2648c371438158f1083cbd1cb33479751ecf2bde993c1f29866a",
        strings: 214,
        chars: 3350,
    },
    LpPin {
        id: "lp:exc.iku.plain-past",
        sha256: "820b1c9755008a22311aee18d27c866742ada7125645bbccf3326976c16f7f8d",
        strings: 201,
        chars: 2865,
    },
    LpPin {
        id: "lp:gram.ni.source-giver",
        sha256: "7acfb22399e2532a3f37b06d1de066914480928c8eed49d2ebd61467fb22c539",
        strings: 553,
        chars: 8135,
    },
    LpPin {
        id: "lp:morph.passive.godan",
        sha256: "a17cdd961a44b9c9ebef116d99c233da5b88cdc88fe34f89f7cf7455a04e28e4",
        strings: 277,
        chars: 4078,
    },
    LpPin {
        id: "lp:morph.passive.ichidan",
        sha256: "9ca8f239f40c9403664f727babca8ee9279414286cd06e154833fb7afdeb8ac6",
        strings: 458,
        chars: 6500,
    },
    LpPin {
        id: "lp:gram.ni.passive-agent",
        sha256: "167c8240ce2464a5f758d4efca6dc3a84f079a337120e3294882cb4356b3c823",
        strings: 398,
        chars: 6314,
    },
    LpPin {
        id: "lp:gram.passive.direct",
        sha256: "85bc1172d3ea2c08b2d5cdb78c27bd698566170f8084bb7e22221721dc86243a",
        strings: 625,
        chars: 9343,
    },
    LpPin {
        id: "lp:gram.passive.adversative-indirect",
        sha256: "2ddbdce4eaddbc9d48bb716b9563067ff3429b32e0ed6321bd6b499ff64208d5",
        strings: 430,
        chars: 7465,
    },
];

const P2A_PINS: [LpPin; 19] = [
    LpPin {
        id: "lp:lex.iu.say",
        sha256: "0671da29d4df7dee721cf2d891d2cdc8df8de4651c8df91689af3e9fe309ec1f",
        strings: 571,
        chars: 7507,
    },
    LpPin {
        id: "lp:lex.kiku.ask",
        sha256: "924c9c098debd711e1615fe498491c214958aaabffa9d3a0a277fecd8f74323d",
        strings: 508,
        chars: 6980,
    },
    LpPin {
        id: "lp:lex.sensei",
        sha256: "f5b397404a879071a464440807483e7cb648da3f5ceef9b09611b6671987a2c7",
        strings: 425,
        chars: 5516,
    },
    LpPin {
        id: "lp:lex.ame.rain",
        sha256: "fa13bc08099dd4c0964f6457e539699808e955368b2eca0a88d0b26c1fa60cb4",
        strings: 453,
        chars: 5797,
    },
    LpPin {
        id: "lp:lex.kono.this",
        sha256: "844d14f1870bb6469936f9f3990f27a8b50c0541f01ad66d502e3e2ef3baaf18",
        strings: 539,
        chars: 6732,
    },
    LpPin {
        id: "lp:lex.hon.book",
        sha256: "e013f6f570201502b2401a445ce53ac424fcb07d6a9c38217a5fffdedacd75b7",
        strings: 379,
        chars: 4872,
    },
    LpPin {
        id: "lp:gram.no.noun-link",
        sha256: "589017455ccb4238330d1fbea3e718f4bab5e69f105bdc1628f8309180beb4af",
        strings: 511,
        chars: 6513,
    },
    LpPin {
        id: "lp:gram.to.with",
        sha256: "d2dcc586524716079c29278a439a7ca5b2047535da021c5d8b6535cdd023693e",
        strings: 528,
        chars: 6552,
    },
    LpPin {
        id: "lp:lex.yomu.read",
        sha256: "add5c8e0dfdc1c3cc9e19f5f774d88ad1d8a69291dcd997de8e645a00b1f7310",
        strings: 402,
        chars: 5484,
    },
    LpPin {
        id: "lp:lex.neru.sleep",
        sha256: "ae6ea04373952e71f59d50a8727d802ff29cd810ceff83f3f7b0e7f599c16081",
        strings: 383,
        chars: 5041,
    },
    LpPin {
        id: "lp:lex.miru.watch",
        sha256: "605adef14ae6be7e504ac979778523f37b2caad282ac77e3385cfd1f3f17803b",
        strings: 373,
        chars: 5140,
    },
    LpPin {
        id: "lp:lex.ashita.tomorrow",
        sha256: "5073ee667cf605cda4660511c52febeac3bcd3b27532f9147da88a8a5cb6f66c",
        strings: 398,
        chars: 5408,
    },
    LpPin {
        id: "lp:lex.furu.fall-rain",
        sha256: "0228965b2d89455bf138d2882fb855128eab9c0bb4d8bea48cc2fbceb5a44dc6",
        strings: 465,
        chars: 6322,
    },
    LpPin {
        id: "lp:gram.kudasai.request",
        sha256: "d5cea8d4e05fe19f446fd7c4ce7fb6693235da467d76b8899537fbc125f87787",
        strings: 421,
        chars: 5958,
    },
    LpPin {
        id: "lp:lex.kau.buy",
        sha256: "b8baf27767643f204f64c2e4dff0e1f59ee3877a194d553d19b8518fc79914cb",
        strings: 439,
        chars: 5628,
    },
    LpPin {
        id: "lp:lex.warau.laugh",
        sha256: "cf8c3f677f0dca9b952c056612d40230c7443df8c61342365927d1bef6bab981",
        strings: 469,
        chars: 6600,
    },
    LpPin {
        id: "lp:lex.tasukeru.rescue",
        sha256: "0b4ffc25b326f1b9f4d27c4f906a0abacc05c60564edfff8489eb22f7ab21be4",
        strings: 483,
        chars: 6615,
    },
    LpPin {
        id: "lp:lex.isogashii.busy",
        sha256: "eed06a43e22d534acfd7f6a825000d13937a95f0e7edb5b46d4a930a72c0d873",
        strings: 397,
        chars: 5574,
    },
    LpPin {
        id: "lp:lex.ocha.tea",
        sha256: "ba8044570cd6f57885460440f581bcf326e921341fe0316a9ace5619a95de6f5",
        strings: 435,
        chars: 5487,
    },
];

const P2B_PINS: [LpPin; 22] = [
    LpPin {
        id: "lp:lex.tsumetai.cold-touch",
        sha256: "d2313c2c50fda5c04263390963cb88a59211c9e6952565b6576dddf884d75181",
        strings: 466,
        chars: 6411,
    },
    LpPin {
        id: "lp:lex.naku.cry",
        sha256: "8d92a8bb01718ba791699b8f86a743c979fac2c86f84c66af8421c7c54e6b9c2",
        strings: 548,
        chars: 7075,
    },
    LpPin {
        id: "lp:gram.datta.plain-copula-past",
        sha256: "78d9702ac1d927b6a0055289da23354dd8b702d88548050c8d8629ebe88697ca",
        strings: 542,
        chars: 7532,
    },
    LpPin {
        id: "lp:gram.ni.destination",
        sha256: "ef348c63b40f63a57d0c4d24cf9292ae4a2e59a7f078c51193b53da4c2f2f940",
        strings: 634,
        chars: 8430,
    },
    LpPin {
        id: "lp:gram.ni.time",
        sha256: "7eb432de2633e987557e547894f54f9ca4973db9ba4360817a8064692ffa6b18",
        strings: 646,
        chars: 8037,
    },
    LpPin {
        id: "lp:gram.de.action-place",
        sha256: "2978ad697d780650d48e2f67b8bfcb4f78d180f99df96b3ed51cb3afa9c1da87",
        strings: 641,
        chars: 8886,
    },
    LpPin {
        id: "lp:lex.nomu.take-medicine",
        sha256: "c7ae96a96f2dd937bcd1134e6f1fd1ded9cf455c167ee7d0bc8f6b7e41deb23a",
        strings: 561,
        chars: 8009,
    },
    LpPin {
        id: "lp:lex.itsumo.always",
        sha256: "37ab8632b112a972f1722dca5d8e793377cc0ecb95a6313733126611acf4f126",
        strings: 616,
        chars: 8208,
    },
    LpPin {
        id: "lp:lex.nanika.something",
        sha256: "a654e4ece9b694f30359dc167aebb89527ead7fb9cfb93fb21bfb45bcd6d6348",
        strings: 650,
        chars: 9343,
    },
    LpPin {
        id: "lp:lex.asobu.hang-out",
        sha256: "7aa21ca93c6c8b146e47769137b26ab24ae55fe13a3c807faf5d7e43701ac56b",
        strings: 586,
        chars: 8006,
    },
    LpPin {
        id: "lp:lex.utau.sing",
        sha256: "6eb3f9b60889f0492d30181d21b1c023148ca5e27f297f824f0dcd692ccc83e0",
        strings: 588,
        chars: 8004,
    },
    LpPin {
        id: "lp:lex.kusuri.medicine",
        sha256: "2852030067bd311a2c55c683fc763b2f0ed3aa2263aab1937e7c55db4eb0b432",
        strings: 515,
        chars: 6774,
    },
    LpPin {
        id: "lp:lex.matsu.wait",
        sha256: "a885413a3d58accd0e44df2665a435eeee4c80085d2cec5cab75e728fc5f6c77",
        strings: 560,
        chars: 7611,
    },
    LpPin {
        id: "lp:lex.kariru.borrow",
        sha256: "d51d0196f72f130c1c3bee6fa3d58622b574071455dcdf51a7e1802cdf73eb19",
        strings: 593,
        chars: 7897,
    },
    LpPin {
        id: "lp:lex.narau.learn-from",
        sha256: "6bcfe9d7894fa398c6ef3a75ccf77f21ebfefb32c986b1134f202478cf0b7023",
        strings: 595,
        chars: 8363,
    },
    LpPin {
        id: "lp:lex.sasou.invite",
        sha256: "5d542fa81be0c17fdd4aeefb8a78aabd2f4801231b5633488984d3363fc0a9ed",
        strings: 557,
        chars: 7676,
    },
    LpPin {
        id: "lp:lex.tatsu.stand",
        sha256: "95ef74cbfd77930ff16fe0021fec2c028108a46806db143799d5cafd94963ccb",
        strings: 509,
        chars: 6859,
    },
    LpPin {
        id: "lp:lex.komaru.be-stuck",
        sha256: "e7d6b97a948c4e4e8228d685afa2078ffde9b131802da448786141330e415675",
        strings: 549,
        chars: 7778,
    },
    LpPin {
        id: "lp:lex.chichi.my-father",
        sha256: "c02dcddac90caf55633bdafa90f8f66467111f854cad89b1338579ac14189d4f",
        strings: 586,
        chars: 7983,
    },
    LpPin {
        id: "lp:gram.de-wa-arimasen.polite-copula-negative",
        sha256: "5fcdfecd83029f017ba2d3666de47b548fbb9bc16a28843def630adbe6149083",
        strings: 439,
        chars: 7183,
    },
    LpPin {
        id: "lp:lex.otouto.my-little-brother",
        sha256: "1c2bcb9ced327e6b3707f924cb55d9da72d794366076fba4e7ea2b2837a3dcd3",
        strings: 598,
        chars: 8302,
    },
    LpPin {
        id: "lp:lex.obaachan.grandma",
        sha256: "63898a21bf506c354edf524cb4bb88a448322873becdcf0d69cfb9083f552b74",
        strings: 525,
        chars: 7218,
    },
];

const P3_PINS: [LpPin; 12] = [
    LpPin {
        id: "lp:lex.sobo.my-grandmother",
        sha256: "ae85af6437f992e97c6ec89d9a93c25014f09090b9f02ac705816501768ee507",
        strings: 672,
        chars: 9029,
    },
    LpPin {
        id: "lp:lex.o-prefix.polite",
        sha256: "32f10004b8dabbdf7b4d0e2c059c60320b61a682c94428eed16c5ee4468ebcb2",
        strings: 525,
        chars: 7705,
    },
    LpPin {
        id: "lp:lex.oyasumi-no.time-off",
        sha256: "073010614924b42e053948fa7bc10700c57c97149a393b252ee06945d6febd73",
        strings: 562,
        chars: 7907,
    },
    LpPin {
        id: "lp:lex.odoru.dance",
        sha256: "c306df9fb766aa64198564c1c3fe28adfbb322a1b4a95abb1479ff0408646011",
        strings: 587,
        chars: 7710,
    },
    LpPin {
        id: "lp:lex.shiranai-hito.stranger",
        sha256: "a77f5d0162d4526ab01ec5accf64c165d72c83d3d649b6836faff9f235909459",
        strings: 558,
        chars: 8244,
    },
    LpPin {
        id: "lp:lex.hi.day",
        sha256: "5a0b388c3abbdd1688d8b1846ffedd9da218006915d6bbb42b4fd4c6b3b77851",
        strings: 646,
        chars: 7494,
    },
    LpPin {
        id: "lp:gram.de.material",
        sha256: "2052aff0a5892bf1ab65a68a9a8a9f31eaf5d2ad9e0a41671c6da31b74a6d5fb",
        strings: 614,
        chars: 7968,
    },
    LpPin {
        id: "lp:lex.daidokoro.kitchen",
        sha256: "b8915a7a765bff44151c1805fa7f404eb9ec29a2499c2174e922fb17231d4a6f",
        strings: 658,
        chars: 8810,
    },
    LpPin {
        id: "lp:lex.dekite-iru.be-made-of",
        sha256: "a69869bb7e976f67df7688103ab77f3563354072616bd1d8a6dffa6dc05180db",
        strings: 735,
        chars: 9589,
    },
    LpPin {
        id: "lp:lex.ie.house",
        sha256: "9ff39d9bf38e72c1de684f6f8298006fe84f3f704d27b6c8f560286fb3757bfa",
        strings: 614,
        chars: 7644,
    },
    LpPin {
        id: "lp:lex.machi.town",
        sha256: "ffc963aeba9d59456cbda2d391e06975f8319ecc9c30de8ad7f3607fd7360f2c",
        strings: 615,
        chars: 7411,
    },
    LpPin {
        id: "lp:lex.saka.slope",
        sha256: "4ef399d8ba7048fcdab29265b0227902e491cc69ca185e22e0b4e49da6b4f49d",
        strings: 618,
        chars: 7699,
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

    let mut raw_val: Value = serde_json::from_str(&raw).expect("parse raw JSON");
    let top = raw_val.as_object_mut().expect("top-level object");
    assert_eq!(
        top.get("edition_digest"),
        Some(&Value::Null),
        "{}: edition_digest must be explicit null while unratified",
        path.display()
    );
    top.remove("edition_digest");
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
            "starter",
            "lp:morph.polite-nonpast.godan",
            "19f404398d5b91ae44b47c711f4ea73a58a08aa504482a85604041f309be86d2",
            252,
        ),
        (
            "starter",
            "lp:morph.plain-past.ichidan",
            "7a0dbd46a4832c79ce0750908520d518b45c7acb82702962ee1873d5349adf2b",
            281,
        ),
        (
            "p2a",
            "lp:lex.kiku.ask",
            "29882502b73367f0d627ec9c4ba9544a04bcca3be5aba4ddabd7f1ba925f2edb",
            502,
        ),
        (
            "p2a",
            "lp:lex.kono.this",
            "f039b9a580be87cfed0a006514ef81a0941d9624bfc5c031c6fea2880c9333f1",
            516,
        ),
        (
            "p2a",
            "lp:gram.to.with",
            "56c1ed4f59892527fa54888afd243780a9fe9a9d04dba3252f24ecec6520e9f8",
            522,
        ),
        (
            "p2a",
            "lp:gram.kudasai.request",
            "6280695803cd0a461fbb4934a9adf696d4aa4cc36169fb0541c4bef83c32b95a",
            415,
        ),
        (
            "p2b",
            "lp:lex.tsumetai.cold-touch",
            "b69d4b885fb57938c4ba2c6bd2a5b794cffcbbd07fdfdf7a3e92f21e5e802caa",
            443,
        ),
        (
            "p2b",
            "lp:lex.itsumo.always",
            "844bd1dd25ddd0c5c4af638f2e0294f93b412259c34741049086f9acb40a7f85",
            609,
        ),
        (
            "p2b",
            "lp:lex.nanika.something",
            "5bc11c6514b3b58de32f3d2445cf32734eb471a3a9a3b3c1335ba1e8cbfff61d",
            632,
        ),
        (
            "p2b",
            "lp:lex.utau.sing",
            "eb0cd1698e13fffbb41f47f584a25860e0adf6928a025430fc08885ad0536919",
            540,
        ),
        (
            "p2b",
            "lp:lex.kusuri.medicine",
            "04c038e21e9faf996507f60de9e3f81457673e4e35b0af02429cff72c7e4b893",
            509,
        ),
        (
            "p2b",
            "lp:lex.kariru.borrow",
            "077037f487f6f4ae1bba96ed3b663104cbea100eb15cc502b42a73b9b67e11ba",
            550,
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
    assert_eq!(graph.edition_id.as_str(), "unratified", "{pack}");
    assert!(graph.edition_digest.is_none(), "{pack}");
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
        assert_eq!(node.edition.as_str(), "unratified", "{pack}: {lid}");
        assert!(node.utility.is_valid(), "{pack}: {lid}");
        assert_eq!(node.intro_spec.status, IntroStatus::Draft, "{pack}: {lid}");
        assert!(node.intro_spec.reviewer_id.is_none(), "{pack}: {lid}");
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
            .to_contract_ref(graph.fixture_origin, None)
            .expect("valid contract ref");
        assert!(!contract_ref.rubric_points_eligible, "{pack}: {lid}");
    }
    assert_eq!(provided_roots, spec.expected_roots, "{pack}");

    for (pid, prompt) in &graph.prompts {
        assert_eq!(&prompt.id, pid, "{pack}: {pid}");
        assert_eq!(prompt.status, ApprovalStatus::Draft, "{pack}: {pid}");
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
    assert!(!report.rubric_eligible, "{pack}");
    assert!(!report.passed, "{pack}");
    assert!(report.fires_cap_89(), "{pack}");
    assert_eq!(
        report.report.summary.total_lps, spec.expected_nodes,
        "{pack}"
    );
    assert_eq!(report.report.summary.unscaffolded_lps, 0, "{pack}");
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
    assert_eq!(doc["edition"], "unratified", "{pack}");
    assert_eq!(doc["rubric_eligible"], false, "{pack}");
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
    assert_eq!(
        sha256_hex(&serde_json::to_vec(&doc["learning_points"]).expect("ser lps")),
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
    let (total_strings, total_chars) = count_strings_and_chars(&doc["learning_points"]);
    assert_eq!(
        total_strings, spec.expected_total_strings,
        "{pack} total strings"
    );
    assert_eq!(total_chars, spec.expected_total_chars, "{pack} total chars");

    let mut content_lp_ids = BTreeSet::new();
    let mut content_sent_ids = BTreeSet::new();
    for (lp, pin) in lps.iter().zip(spec.pins) {
        let lid = lp["id"].as_str().expect("lp id");
        assert_eq!(lid, pin.id, "{pack} LP order");
        assert!(content_lp_ids.insert(LpId::from(lid)));

        let actual_sha = sha256_hex(&serde_json::to_vec(lp).expect("ser lp"));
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

        let (sc, cc) = count_strings_and_chars(lp);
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
        expected_ext_scaffolds: 82,
        expected_held_ids: &[
            "lp:disc.tokoro-wo.apologetic-preface",
            "lp:gram.to-ittemo-kagon-de-wa-nai",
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
        expected_lps_sha256: "b8c31a55bafc93ad6542f4ecb147b5cd839669c05b4fabfb725c953bc0f8697f",
        expected_total_strings: 6746,
        expected_total_chars: 98402,
        check_no_held_id_in_staged_body: true,
        pins: &STARTER_PINS,
    };
    let graph = verify_staged_pack(&spec);

    for (lid, node) in &graph.nodes {
        let expected_gating = if lid.as_str() == "lp:disc.konnichiwa" {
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
        expected_ext_scaffolds: 38,
        expected_held_ids: &["lp:lex.toru.photograph"],
        expected_held_texts: &["撮ります。"],
        expected_batch0_overlaps: &["lp:gram.no.noun-link"],
        expected_rules_sha256: "72cd3a1a74ffec863659d31c3827fee488654cc83706a41c403be5476ddf334d",
        expected_lps_sha256: "4562d885ae5135b18c08a90f1a82c452313c41e3407501f7aac17f0241c8d672",
        expected_total_strings: 8579,
        expected_total_chars: 113726,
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
        expected_ext_scaffolds: 52,
        expected_held_ids: &[
            "lp:lex.akeru.open-something",
            "lp:lex.tanomu.ask-favour",
            "lp:lex.yasumu.take-off",
        ],
        expected_held_texts: &["お茶を開けます。", "父が頼んでいます。", "明日休みます。"],
        expected_batch0_overlaps: &[],
        expected_rules_sha256: "b4e11d89b6d7755538af0a0a0f13e0a01eddc8c977b2dca4bb78b2cc4293d442",
        expected_lps_sha256: "9b0966fb78ba256347499a53bc7db49d94e37a0c8163af58495e960b6f313d19",
        expected_total_strings: 12504,
        expected_total_chars: 171585,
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
        expected_lps_sha256: "2b3e853663f4fe4b71b01c91d66c532d506bcddb393cb9fe4b820d4b5198f4e5",
        expected_total_strings: 7404,
        expected_total_chars: 97210,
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
