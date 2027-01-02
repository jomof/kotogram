#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use kg_contracts::sha256_hex;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn run_kg(args: &[&str], env_vars: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(kg_bin());
    cmd.args(args)
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .env_remove("RUST_BACKTRACE")
        .env_remove("RUST_LIB_BACKTRACE");
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    cmd.output().expect("execute kg binary")
}

fn send_rpc_ndjson(args: &[&str], lines: &[Value]) -> Vec<Value> {
    let mut child = Command::new(kg_bin())
        .arg("rpc")
        .args(args)
        .env_remove("KOTOGRAM_PROFILE_ID")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg rpc");
    {
        let stdin = child.stdin.as_mut().expect("rpc stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write NDJSON request");
        }
    }
    let out = child.wait_with_output().expect("wait kg rpc");
    assert!(
        out.status.success(),
        "kg rpc failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "unexpected kg rpc stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("rpc stdout UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("parse NDJSON response"))
        .collect()
}

fn assert_escape_and_spinner_free(bytes: &[u8], label: &str) {
    assert!(
        !bytes.contains(&0x1b),
        "{label}: found raw ESC (0x1b) byte in output"
    );
    let text = std::str::from_utf8(bytes)
        .unwrap_or_else(|e| panic!("{label}: output must be valid UTF-8: {e}"));
    for ch in text.chars() {
        let code = ch as u32;
        assert!(ch != '\r', "{label}: found carriage return '\\r'");
        if ch.is_control() {
            assert!(
                ch == '\n' || ch == '\t',
                "{label}: found disallowed control character U+{code:04X}"
            );
        }
        assert!(
            !(0x2800..=0x28FF).contains(&code),
            "{label}: found Braille spinner character U+{code:04X}"
        );
    }
}

fn assert_fail_closed_single_line(out: &Output, label: &str) -> String {
    assert_eq!(
        out.status.code(),
        Some(1),
        "{label}: expected exit code 1, got {:?}; stdout={:?}; stderr={:?}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.is_empty(),
        "{label}: failing CLI command must not write stdout, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_escape_and_spinner_free(&out.stderr, label);
    let stderr = String::from_utf8(out.stderr.clone()).expect("stderr UTF-8");
    assert_eq!(
        stderr.lines().count(),
        1,
        "{label}: expected single-line stderr, got: {stderr:?}"
    );
    assert!(
        stderr.starts_with("Error: "),
        "{label}: expected `Error: ` prefix, got: {stderr:?}"
    );
    for forbidden in [
        "Stack backtrace:",
        "stack backtrace",
        "Caused by:",
        "thread '",
        "panicked at",
        "crates/kg-",
    ] {
        assert!(
            !stderr.contains(forbidden),
            "{label}: leaked '{forbidden}' in stderr: {stderr:?}"
        );
    }
    stderr
}

fn write_minimal_staged_pack(staged_dir: &Path, pack_name: &str, content_json: &Value) -> PathBuf {
    let dir = staged_dir.join(pack_name);
    fs::create_dir_all(&dir).expect("create synthetic staged pack dir");
    let path = dir.join("content.json");
    fs::write(&path, serde_json::to_vec_pretty(content_json).unwrap()).expect("write content.json");
    path
}

fn minimal_unratified_content_pack() -> Value {
    json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "synth",
        "edition": "unratified",
        "rubric_eligible": false,
        "staging_status": "draft_staged_ai_triaged_not_ratified",
        "learning_points": [
            {
                "id": "lp:lex.synth.alpha",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "SYNTH_EXPLANATION_ALPHA",
                "production_contrast": "SYNTH_CONTRAST",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [
                    {
                        "japanese": "ぬね。",
                        "reading": "ぬね。",
                        "applies_to": "st:synth.alpha/intro",
                        "grading": "target_error",
                        "fails_lps": ["lp:lex.synth.alpha"],
                        "role": "wrong_form"
                    }
                ],
                "sentences": [
                    {
                        "id": "st:synth.alpha/intro",
                        "role": "intro",
                        "japanese": "ぱぴぽ。",
                        "reading": "ぱぴぽ。",
                        "prompt_en": "SYNTH_PROMPT_ALPHA",
                        "idiomatic": "SYNTH_IDIOM_ALPHA",
                        "literal": "SYNTH_LIT_ALPHA",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "plain",
                            "policy": "open"
                        },
                        "evidence": {
                            "optional_slots": [],
                            "target_slots": ["SUBJ"],
                            "host_slots": []
                        },
                        "slots": [
                            {
                                "slot": "SUBJ",
                                "text": "ぱぴぽ",
                                "reading": "ぱぴぽ",
                                "span": [0, 3],
                                "lps": ["lp:lex.synth.alpha"],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            }
        ]
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create copy dest dir");
    for entry in fs::read_dir(src).expect("read src dir") {
        let entry = entry.expect("dir entry");
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path);
        } else {
            fs::copy(&src_path, &dst_path).expect("copy file");
        }
    }
}

#[test]
fn corpus_help_lists_build_pack_and_audit_grammar_deterministically() {
    let cases: &[(&[&str], &[&str])] = &[
        (&["corpus", "--help"], &["build-pack", "audit-grammar"]),
        (
            &["corpus", "build-pack", "--help"],
            &[
                "--staged-dir",
                "--out",
                "--allow-unratified",
                "--edition-id",
            ],
        ),
        (
            &["corpus", "audit-grammar", "--help"],
            &[
                "--manifest",
                "--staged-dir",
                "--dispositions-dir",
                "--vocab-manifest",
            ],
        ),
    ];

    for (args, expected_needles) in cases {
        let out_a = run_kg(args, &[("NO_COLOR", "1"), ("TERM", "dumb")]);
        let out_b = run_kg(args, &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")]);
        assert!(out_a.status.success(), "{args:?} failed");
        assert!(out_b.status.success(), "{args:?} (color env) failed");
        assert!(out_a.stderr.is_empty());
        assert!(out_b.stderr.is_empty());
        assert_eq!(out_a.stdout, out_b.stdout);
        assert_escape_and_spinner_free(&out_a.stdout, &format!("kg {}", args.join(" ")));
        let text = String::from_utf8(out_a.stdout).expect("help UTF-8");
        for needle in *expected_needles {
            assert!(
                text.contains(needle),
                "expected '{needle}' in help for {args:?}, got:\n{text}"
            );
        }
    }
}

#[test]
fn build_pack_compiles_all_19_staged_packs_2x_byte_identical_verbatim_and_passes_play_and_rpc() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = repo_root().join("data/staged");
    let out_a = tmp.path().join("run_a/pack.json");
    let out_b = tmp.path().join("run_b/pack.json");

    let res_a = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_a.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1"), ("TERM", "dumb")],
    );
    let res_b = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_b.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")],
    );

    for (label, res) in [("run_a", &res_a), ("run_b", &res_b)] {
        assert!(
            res.status.success(),
            "{label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert!(res.stderr.is_empty(), "{label} wrote stderr");
        assert_escape_and_spinner_free(&res.stdout, label);
    }

    assert_eq!(
        res_a.stdout, res_b.stdout,
        "build-pack stdout summary must be 2x byte-identical"
    );
    let bytes_a = fs::read(&out_a).expect("read pack_a");
    let bytes_b = fs::read(&out_b).expect("read pack_b");
    assert_eq!(
        bytes_a, bytes_b,
        "compiled pack JSON must be 2x byte-identical"
    );
    assert!(bytes_a.ends_with(b"\n"));

    let expected_sha = sha256_hex(&bytes_a);
    let summary: Value = serde_json::from_slice(&res_a.stdout).expect("parse summary JSON");
    assert_eq!(summary["schema"], "kotogram-dev-preview/v1");
    assert_eq!(summary["edition_id"], "v1.1.0");
    assert_eq!(summary["pack_sha256"], expected_sha);
    assert_eq!(summary["pack_count"], 93);
    assert_eq!(summary["unique_lp_count"], 2876);
    assert_eq!(summary["item_count"], 11573);
    assert_eq!(summary["vocab_item_count"], 1560);
    assert_eq!(summary["slot_count"], 51869);
    assert_eq!(summary["verified_canonical_count"], 11573);
    assert_eq!(summary["false_nm_completions"], 0);
    assert_eq!(summary["alt_compiled_count"], 24561);
    assert_eq!(summary["alt_dropped_count"], 139);
    assert_eq!(summary["rubric_eligible"], true);

    let pack_doc: Value = serde_json::from_slice(&bytes_a).expect("parse compiled pack JSON");
    assert_eq!(pack_doc["schema"], "kotogram-dev-preview/v1");
    assert_eq!(pack_doc["edition_id"], "v1.1.0");
    assert_eq!(pack_doc["rubric_eligible"], true);
    assert_eq!(pack_doc["rubric_points"], 0);

    let items = pack_doc["items"].as_array().expect("items array");
    assert_eq!(items.len(), 11573);

    let vocab_items = pack_doc["vocab_items"]
        .as_array()
        .expect("vocab_items array");
    assert_eq!(vocab_items.len(), 1560);
    let mut seen_vocab_lps = BTreeSet::new();
    let mut seen_prompt_tokens = BTreeSet::new();
    let mut canon_by_lp: BTreeMap<String, String> = BTreeMap::new();
    let mut prompt_by_lp: BTreeMap<String, String> = BTreeMap::new();
    let mut hints_by_lp: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for vi in vocab_items {
        let vid = vi["vocab_item_id"].as_str().unwrap();
        let lid = vi["lp_id"].as_str().unwrap();
        assert!(
            seen_vocab_lps.insert(lid.to_owned()),
            "duplicate vocab LP {lid}"
        );
        let prompt = vi["prompt_token"].as_str().unwrap();
        assert!(
            seen_prompt_tokens.insert(prompt.to_ascii_lowercase()),
            "duplicate concise vocab prompt_token {prompt:?} on {vid} ({lid})"
        );
        canon_by_lp.insert(
            lid.to_owned(),
            vi["canonical_display"].as_str().unwrap().to_owned(),
        );
        prompt_by_lp.insert(lid.to_owned(), prompt.to_owned());
        hints_by_lp.insert(
            lid.to_owned(),
            vi["hint_cues"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_owned())
                .collect(),
        );
        assert!(matches!(
            vi["lp_kind"].as_str().unwrap(),
            "lexeme_sense" | "collocation" | "orthography"
        ));
        assert_eq!(vi["fixture_kind"], "production");
        assert_eq!(vi["rubric_points_eligible"], false);
        assert_eq!(vi["is_holdout"], false);
        let prompt = vi["prompt_token"].as_str().unwrap();
        assert!(!prompt.trim().is_empty(), "empty prompt_token on {vid}");
        assert!(
            !prompt.contains(lid) && !prompt.contains(vid),
            "vocab prompt_token leaked ID on {vid}"
        );
        assert!(
            !prompt.chars().any(|c| {
                ('\u{3006}'..='\u{3007}').contains(&c)
                    || ('\u{3040}'..='\u{309F}').contains(&c)
                    || ('\u{30A0}'..='\u{30FF}').contains(&c)
                    || ('\u{31F0}'..='\u{31FF}').contains(&c)
                    || ('\u{3400}'..='\u{4DBF}').contains(&c)
                    || ('\u{4E00}'..='\u{9FFF}').contains(&c)
                    || ('\u{F900}'..='\u{FAFF}').contains(&c)
                    || ('\u{FF01}'..='\u{FF5E}').contains(&c)
                    || ('\u{FF66}'..='\u{FF9F}').contains(&c)
                    || ('\u{20000}'..='\u{2FA1F}').contains(&c)
            }),
            "vocab prompt_token leaked Japanese script on {vid}: {prompt}"
        );
        for field in ["accepted_surfaces", "accepted_readings"] {
            for tok in vi[field].as_array().unwrap() {
                let s = tok.as_str().unwrap();
                assert!(
                    !prompt
                        .to_ascii_lowercase()
                        .contains(&s.to_ascii_lowercase()),
                    "vocab prompt_token leaked {s:?} on {vid}"
                );
            }
        }
        // MF-4: zero homophone or same-slug polysemous confusable near-miss collisions.
        let rec_slug = lid.split('.').nth(1).unwrap();
        for conf in vi["confusables"].as_array().unwrap() {
            let rel = conf["relation"].as_str().unwrap();
            let sib = conf["sibling_lp_id"].as_str().unwrap();
            assert!(
                !rel.eq_ignore_ascii_case("homophone"),
                "homophone confusable leaked on {vid} -> {sib}"
            );
            assert_ne!(
                sib.split('.').nth(1),
                Some(rec_slug),
                "same-slug polysemous confusable leaked on {vid} -> {sib}"
            );
            assert!(
                !prompt
                    .to_ascii_lowercase()
                    .contains(&sib.to_ascii_lowercase()),
                "vocab prompt_token leaked sibling_lp_id {sib} on {vid}"
            );
        }
        // MF-4: every compiled meaning_to_surface item accepts its canonical dictionary-form reading.
        if vi["quiz_kind"] == "meaning_to_surface" {
            let fold_yotsugana = |s: &str| -> String {
                kg_core::normalize_vocab_surface(s)
                    .chars()
                    .map(|c| match c {
                        'ぢ' => 'じ',
                        'づ' => 'ず',
                        _ => c,
                    })
                    .collect()
            };
            let norm_expected = match lid {
                "lp:lex.iru-need.need" => fold_yotsugana("いる"),
                "lp:lex.iku.turn-out" => fold_yotsugana("うまくいく"),
                "lp:lex.koohii.coffee" => fold_yotsugana("こーひー"),
                "lp:lex.chiimu.team" => fold_yotsugana("ちーむ"),
                "lp:lex.nanraka-no.some-kind-of" => fold_yotsugana("なんらか"),
                "lp:lex.ato-wa.all-that-remains" => fold_yotsugana("あとは"),
                "lp:lex.nyuusu.news" => fold_yotsugana("にゅーす"),
                "lp:lex.karee.curry" => fold_yotsugana("かれー"),
                "lp:lex.erebeetaa.lift" => fold_yotsugana("えれべーたー"),
                "lp:lex.takushii.taxi" => fold_yotsugana("たくしー"),
                "lp:lex.kaado.card" => fold_yotsugana("かーど"),
                "lp:lex.kaaten.curtain" => fold_yotsugana("かーてん"),
                "lp:lex.keeki.cake" => fold_yotsugana("けーき"),
                "lp:lex.suupu.soup" => fold_yotsugana("すーぷ"),
                "lp:lex.geemu.game" => fold_yotsugana("げーむ"),
                "lp:lex.genin.cause" => fold_yotsugana("げんいん"),
                "lp:lex.haninai.within-range" => fold_yotsugana("はんいない"),
                "lp:lex.konya.tonight" => fold_yotsugana("こんや"),
                "lp:lex.panya.bakery" => fold_yotsugana("ぱんや"),
                "lp:lex.gitaa.guitar" => fold_yotsugana("ぎたー"),
                "lp:lex.honya.bookshop" => fold_yotsugana("ほんや"),
                "lp:lex.nan-hon.how-many-long" => fold_yotsugana("なんぼん"),
                "lp:lex.konsaato.concert" => fold_yotsugana("こんさーと"),
                "lp:lex.repooto.report" => fold_yotsugana("れぽーと"),
                "lp:lex.kiru-cut.cut" => fold_yotsugana("きる"),
                "lp:lex.kinyoubi.friday" => fold_yotsugana("きんようび"),
                "lp:lex.paatii.party" => fold_yotsugana("ぱーてぃー"),
                "lp:lex.zenin.everyone" => fold_yotsugana("ぜんいん"),
                "lp:lex.deeta.data" => fold_yotsugana("でーた"),
                "lp:lex.peeji.page" => fold_yotsugana("ぺーじ"),
                "lp:lex.pa.in-a-flash" => fold_yotsugana("ぱっと"),
                "lp:lex.futsuu-nara.normally" => fold_yotsugana("ふつう"),
                "lp:lex.puuru.pool" => fold_yotsugana("ぷーる"),
                "lp:lex.jitsu-wa.actually" => fold_yotsugana("じつは"),
                "lp:lex.biiru.beer" => fold_yotsugana("びーる"),
                "lp:lex.nai-suffix.inside" => fold_yotsugana("ない"),
                "lp:lex.you-suffix.for-use" => fold_yotsugana("よう"),
                "lp:lex.tenin.shop-assistant" => fold_yotsugana("てんいん"),
                "lp:lex.keeburu.cable" => fold_yotsugana("けーぶる"),
                "lp:lex.purintaa.printer" => fold_yotsugana("ぷりんたー"),
                "lp:lex.shiite-wa.if-forced" => fold_yotsugana("しいて"),
                "lp:lex.seetaa.sweater" => fold_yotsugana("せーたー"),
                "lp:lex.chiizu.cheese" => fold_yotsugana("ちーず"),
                "lp:lex.minaosu.review" => fold_yotsugana("みなおし"),
                "lp:lex.tetsudai.help" => fold_yotsugana("おてつだい"),
                "lp:lex.meeru.email" => fold_yotsugana("めーる"),
                "lp:lex.nooto.notebook" => fold_yotsugana("のーと"),
                "lp:lex.month-name.march" => fold_yotsugana("さんがつ"),
                "lp:lex.month-name.april" => fold_yotsugana("しがつ"),
                "lp:lex.month-name.may" => fold_yotsugana("ごがつ"),
                "lp:lex.month-name.december" => fold_yotsugana("じゅうにがつ"),
                _ => {
                    let mut expected_kana = String::new();
                    for seg in rec_slug.split('-') {
                        let lower = seg.to_ascii_lowercase();
                        let bytes = lower.as_bytes();
                        let mut ime = String::new();
                        for (i, &b) in bytes.iter().enumerate() {
                            ime.push(b as char);
                            if b == b'n'
                                && i > 0
                                && bytes[i - 1] == b'n'
                                && (i < 2 || bytes[i - 2] != b'n')
                                && bytes.get(i + 1).is_some_and(|n| {
                                    matches!(n, b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
                                })
                            {
                                ime.push('n');
                            }
                        }
                        expected_kana
                            .push_str(&kg_input::to_kana(&ime, kg_input::ScriptMode::Hiragana));
                    }
                    fold_yotsugana(&expected_kana)
                }
            };
            let readings = vi["accepted_readings"].as_array().unwrap();
            assert!(
                readings
                    .iter()
                    .any(|r| fold_yotsugana(r.as_str().unwrap()) == norm_expected),
                "vocab item {vid} ({lid}) missing dictionary-form reading {norm_expected:?} in {readings:?}"
            );
        }
        assert!(!vi["accepted_surfaces"].as_array().unwrap().is_empty());
        assert!(!vi["canonical_display"].as_str().unwrap().is_empty());
    }
    for skipped in [
        "lp:lex.ma-prefix.completely",
        "lp:lex.ma-prefix.vivid-red-blue",
    ] {
        assert!(
            !seen_vocab_lps.contains(skipped),
            "{skipped} must be skipped from compiled vocab_items"
        );
    }
    for kept in [
        "lp:lex.anna-ni.that-much-known",
        "lp:lex.konna-ni.this-much",
        "lp:lex.kizukai.consideration",
        "lp:lex.kikoeru.sound-like",
        "lp:lex.suru.do",
        "lp:lex.itasu.do-humble",
        "lp:lex.iu.say",
        "lp:lex.narau.learn-from",
        "lp:lex.warau.laugh",
        "lp:lex.suru.have-feature",
        "lp:lex.ki-wo-tsukeru.be-careful",
        "lp:lex.kawaru.change",
        "lp:lex.chuui-suru.pay-attention",
        "lp:lex.chuui-suru.warn",
        "lp:lex.kikoeru.be-audible",
        "lp:lex.ikasu.make-good-use",
        "lp:lex.aru.have",
        "lp:lex.doumo.thanks",
        "lp:lex.doumo.very-set-phrase",
        "lp:lex.eikyou-wo-ukeru.be-influenced",
        "lp:lex.kirai.dislike",
        "lp:lex.kirau.dislike-verb",
    ] {
        assert!(
            seen_vocab_lps.contains(kept),
            "{kept} must remain compiled in vocab_items"
        );
    }
    for (lid, expected_canon) in [
        ("lp:lex.kiku.ask", "聞く"),
        ("lp:lex.tasukeru.rescue", "助ける"),
        ("lp:colloc.dekite-iru.be-made-of", "できている"),
        ("lp:lex.kikoeru.sound-like", "聞こえる"),
        ("lp:lex.nikumu.hate", "憎む"),
        ("lp:lex.kizukai.consideration", "気遣い"),
        ("lp:lex.yuusen.priority", "優先"),
    ] {
        assert_eq!(
            canon_by_lp.get(lid).map(String::as_str),
            Some(expected_canon),
            "canonical_display mismatch for {lid}"
        );
    }
    assert_eq!(
        prompt_by_lp.get("lp:lex.mizu.water").map(String::as_str),
        Some("Water")
    );
    assert_eq!(
        hints_by_lp.get("lp:lex.mizu.water"),
        Some(&vec![
            "Cool or room-temperature water. Hot water has its own word.".to_owned()
        ])
    );
    assert_eq!(
        prompt_by_lp
            .get("lp:lex.tsumetai.cold-touch")
            .map(String::as_str),
        Some("Cold when you touch or drink it")
    );
    let loaded_engine =
        kg_rpc::CoreSessionEngine::from_preview_pack_bytes(&bytes_a).expect("load compiled pack");
    assert_eq!(loaded_engine.vocab_catalog().len(), 1560);

    let mut kanji_vocab_count = 0usize;
    let mut multi_reading_kanji_vocab_count = 0usize;
    for spec in &loaded_engine.vocab_catalog().items {
        assert!(
            !spec.has_pre_close_leak(),
            "vocab item {} has pre-close leak",
            spec.vocab_item_id
        );
        let canon_read = spec
            .canonical_reading
            .as_deref()
            .expect("all compiled vocab items must carry canonical_reading");
        assert!(
            !canon_read.trim().is_empty(),
            "empty canonical_reading on {}",
            spec.vocab_item_id
        );
        if spec
            .canonical_display
            .chars()
            .any(kg_rpc::is_kanji_for_ruby)
        {
            kanji_vocab_count += 1;
            if spec.accepted_readings.len() > 1 {
                multi_reading_kanji_vocab_count += 1;
            }
            let segs = kg_rpc::split_ruby_segments(&spec.canonical_display, canon_read);
            assert!(
                segs.iter()
                    .any(|seg| seg.reading.as_deref().is_some_and(|r| !r.is_empty())),
                "kanji vocab item {} ({}) produced no furigana segments for reading {:?}: {:?}",
                spec.vocab_item_id,
                spec.canonical_display,
                canon_read,
                segs
            );
        }
    }
    assert_eq!(kanji_vocab_count, 1209);
    assert_eq!(multi_reading_kanji_vocab_count, 339);

    let spot_checks = [
        (
            "vocab:lex.tatsu.stand",
            "立つ",
            "たつ",
            json!([{ "text": "立", "reading": "た" }, { "text": "つ" }]),
        ),
        (
            "vocab:lex.taberu.eat",
            "食べる",
            "たべる",
            json!([{ "text": "食", "reading": "た" }, { "text": "べる" }]),
        ),
        (
            "vocab:lex.nani.what",
            "何",
            "なに",
            json!([{ "text": "何", "reading": "なに" }]),
        ),
        (
            "vocab:lex.kuru.come",
            "来る",
            "くる",
            json!([{ "text": "来", "reading": "く" }, { "text": "る" }]),
        ),
    ];
    for (vid, expected_display, expected_reading, expected_ruby) in spot_checks {
        let vi = vocab_items
            .iter()
            .find(|v| v["vocab_item_id"] == vid)
            .unwrap_or_else(|| panic!("missing spot-check vocab item {vid}"))
            .clone();
        assert_eq!(vi["canonical_display"], expected_display);
        assert_eq!(vi["canonical_reading"], expected_reading);

        let mut single_pack = pack_doc.clone();
        single_pack["vocab_items"] = json!([vi]);
        let single_bytes = serde_json::to_vec(&single_pack).unwrap();
        let single_engine = kg_rpc::CoreSessionEngine::from_preview_pack_bytes(&single_bytes)
            .expect("load single-vocab pack");
        let store = kg_store::RedbEventStore::open(tmp.path().join(format!("{vid}.redb"))).unwrap();
        let dispatcher = kg_rpc::RpcDispatcher::new(
            store,
            single_engine,
            kg_rpc::FixedClock::new(1_700_000_000_000),
        );
        let auth = kg_rpc::AuthContext::new("vocab-ruby-spot-check");
        let call = |id: u64, method: &str, params: Value| -> Value {
            dispatcher
                .handle_request(
                    &auth,
                    kg_rpc::JsonRpcRequest {
                        jsonrpc: kg_rpc::JSONRPC_VERSION.to_owned(),
                        id: Some(json!(id)),
                        method: method.to_owned(),
                        params: Some(params),
                    },
                )
                .result
                .expect("RPC result")
        };

        let next_gu = call(
            1,
            kg_rpc::METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "gu",
                "activity_override": "vocab_standalone"
            }),
        );
        let next_gu_wire = serde_json::to_string(&next_gu).unwrap();
        assert!(
            !next_gu_wire.contains("answer_ruby")
                && !next_gu_wire.contains("placed_fragments_ruby")
                && !next_gu_wire.contains("answer_glosses")
                && !next_gu_wire.contains(expected_reading),
            "pre-close leak in session.next for {vid}: {next_gu_wire}"
        );

        let give_up = call(
            2,
            kg_rpc::METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "gu"
            }),
        );
        assert_eq!(give_up["accepted_answer"], expected_display);
        assert_eq!(give_up["answer_ruby"], expected_ruby);
        assert_eq!(give_up["answer_glosses"][0]["surface"], expected_display);
        assert_eq!(give_up["answer_glosses"][0]["reading"], expected_reading);

        let _next_ok = call(
            3,
            kg_rpc::METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "ok",
                "activity_override": "vocab_standalone"
            }),
        );
        let done = call(
            4,
            kg_rpc::METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "ok",
                "input": expected_reading
            }),
        );
        assert_eq!(done["completed"], true);
        assert_eq!(done["accepted_answer"], expected_display);
        assert_eq!(done["answer_ruby"], expected_ruby);
        assert_eq!(done["placed_fragments_ruby"], json!([expected_ruby]));
        assert_eq!(done["answer_glosses"][0]["surface"], expected_display);
        assert_eq!(done["answer_glosses"][0]["reading"], expected_reading);
    }

    let soft_punct = [
        '。', '！', '？', '.', '!', '?', '、', ',', '「', '」', '『', '』',
    ];
    let mut unique_lps = BTreeSet::new();
    let mut optional_in_bindings = 0usize;
    let mut soft_punct_surfaces = 0usize;
    for item in items {
        unique_lps.insert(item["target_lp"].as_str().unwrap().to_owned());
        let lat = &item["lattice"];
        let slots = lat["slots"].as_array().unwrap();
        let opt_ids: BTreeSet<&str> = slots
            .iter()
            .filter(|s| s["optional"].as_bool().unwrap_or(false))
            .map(|s| s["id"].as_str().unwrap())
            .collect();
        for binding in lat["lp_bindings"].as_array().unwrap() {
            for sid in binding["required_slots"].as_array().unwrap() {
                if opt_ids.contains(sid.as_str().unwrap()) {
                    optional_in_bindings += 1;
                }
            }
        }
        for slot in slots {
            for real in slot["realizations"].as_array().unwrap() {
                for surf in real["accepted_surfaces"].as_array().unwrap() {
                    if surf
                        .as_str()
                        .unwrap()
                        .chars()
                        .any(|c| soft_punct.contains(&c))
                    {
                        soft_punct_surfaces += 1;
                    }
                }
            }
        }
    }
    assert_eq!(unique_lps.len(), 2876);
    assert_eq!(optional_in_bindings, 0);
    assert_eq!(soft_punct_surfaces, 0);

    // Independently verify 100% verbatim prose preservation against committed data/staged/*/content.json.
    let mut primary_explanation_by_lp: BTreeMap<String, String> = BTreeMap::new();
    let mut expected_prose_by_sid: BTreeMap<String, (String, String, String, String)> =
        BTreeMap::new();
    for batch in CANONICAL_BATCHES {
        let content_path = staged_dir.join(batch).join("content.json");
        let content: Value =
            serde_json::from_slice(&fs::read(&content_path).expect("read staged content"))
                .expect("parse staged content");
        for lp in content["learning_points"].as_array().unwrap() {
            let lid = lp["id"].as_str().unwrap().to_owned();
            let expl = lp
                .get("explanation")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    lp.get("intro_spec")
                        .and_then(|v| v.get("text"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                })
                .expect("LP explanation")
                .to_owned();
            let primary_expl = primary_explanation_by_lp
                .entry(lid.clone())
                .or_insert(expl)
                .clone();
            for sent in lp["sentences"].as_array().unwrap() {
                let sid = sent["id"].as_str().unwrap().to_owned();
                let prompt = sent["prompt_en"].as_str().unwrap().to_owned();
                let answer = sent["japanese"].as_str().unwrap().to_owned();
                let prev = expected_prose_by_sid.insert(
                    sid.clone(),
                    (lid.clone(), primary_expl.clone(), prompt, answer),
                );
                assert!(prev.is_none(), "unexpected duplicate staged sentence {sid}");
            }
        }
    }
    assert_eq!(expected_prose_by_sid.len(), 11573);
    assert!(
        !expected_prose_by_sid.contains_key("st:lex.sensei/probe_atomic"),
        "held st:lex.sensei/probe_atomic must remain excluded from compiled pack"
    );
    for item in items {
        let sid = item["id"].as_str().unwrap();
        let (exp_lp, exp_expl, exp_prompt, exp_answer) = expected_prose_by_sid
            .get(sid)
            .unwrap_or_else(|| panic!("compiled item {sid} missing from staged corpus"));
        assert_eq!(item["target_lp"].as_str().unwrap(), exp_lp.as_str());
        assert_eq!(item["explanation"].as_str().unwrap(), exp_expl.as_str());
        assert_eq!(item["prompt"].as_str().unwrap(), exp_prompt.as_str());
        assert_eq!(item["answer"].as_str().unwrap(), exp_answer.as_str());

        // Teach fields restate the flattened example and never the quizzed sentence.
        let example_ja = item["example_ja"].as_str().expect("example_ja");
        let example_reading = item["example_reading"].as_str().expect("example_reading");
        let example_en = item["example_en"].as_str().expect("example_en");
        assert_eq!(
            item["example"].as_str().unwrap(),
            format!("{example_ja} ({example_reading}) \"{example_en}\""),
            "structured example differs from flattened example on {sid}"
        );
        assert_ne!(
            example_ja, exp_answer,
            "Teach example restates answer of {sid}"
        );
        let target_surface = item["target_surface"].as_str().expect("target_surface");
        let mut rest = example_ja;
        for piece in target_surface.split('〜') {
            let at = rest.find(piece).unwrap_or_else(|| {
                panic!("target {target_surface:?} not found in {example_ja:?} for {sid}")
            });
            rest = &rest[at + piece.len()..];
        }
        assert_ne!(
            item.get("target_reading").and_then(Value::as_str),
            Some(target_surface),
            "redundant target_reading on {sid}"
        );

        let check_ruby = |segs: &[Value], expected: &str, field: &str| {
            assert!(!segs.is_empty(), "{sid}: {field} must be non-empty");
            let mut joined = String::new();
            for seg in segs {
                let text = seg["text"].as_str().unwrap();
                assert!(!text.is_empty(), "{sid}: empty {field} segment text");
                joined.push_str(text);
                if seg.get("reading").is_none() {
                    assert!(
                        !text.chars().any(kg_rpc::is_kanji_for_ruby),
                        "{sid}: {field} has kanji without reading in {text:?}"
                    );
                }
            }
            assert_eq!(joined, expected, "{sid}: {field} text concat mismatch");
        };

        let answer_ruby = item["answer_ruby"].as_array().expect("answer_ruby");
        check_ruby(answer_ruby, exp_answer, "answer_ruby");
        let target_ruby = item["target_ruby"].as_array().expect("target_ruby");
        check_ruby(target_ruby, target_surface, "target_ruby");
        let example_ruby = item["example_ruby"].as_array().expect("example_ruby");
        check_ruby(example_ruby, example_ja, "example_ruby");

        let slot_ruby = item["slot_ruby"].as_object().expect("slot_ruby");
        for slot in item["lattice"]["slots"].as_array().unwrap() {
            for real in slot["realizations"].as_array().unwrap() {
                if real
                    .get("is_contrast_near_miss")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    continue;
                }
                let disp = real["canonical_display"].as_str().unwrap();
                let segs = slot_ruby
                    .get(disp)
                    .and_then(Value::as_array)
                    .unwrap_or_else(|| panic!("{sid}: missing slot_ruby for {disp:?}"));
                assert!(!segs.is_empty());
                for seg in segs {
                    if seg.get("reading").is_none() {
                        let text = seg["text"].as_str().unwrap();
                        assert!(
                            !text.chars().any(kg_rpc::is_kanji_for_ruby),
                            "{sid}: slot_ruby {disp:?} has kanji without reading in {text:?}"
                        );
                    }
                }
            }
        }
    }

    let teach_fields = |sid: &str| {
        let item = items
            .iter()
            .find(|item| item["id"] == sid)
            .unwrap_or_else(|| panic!("compiled pack missing {sid}"));
        [
            "target_surface",
            "target_reading",
            "example_ja",
            "example_reading",
            "example_en",
        ]
        .map(|key| item.get(key).and_then(Value::as_str))
    };
    assert_eq!(
        teach_fields("st:disc.konnichiwa/intro"),
        [
            Some("こんにちは"),
            None,
            Some("先生、こんにちは。"),
            Some("せんせいこんにちは"),
            Some("Hello, sensei."),
        ]
    );
    let konnichiwa_item = items
        .iter()
        .find(|item| item["id"] == "st:disc.konnichiwa/intro")
        .unwrap();
    assert_eq!(
        konnichiwa_item["target_ruby"],
        json!([{ "text": "こんにちは" }])
    );
    assert_eq!(
        konnichiwa_item["example_ruby"],
        json!([
            { "text": "先生", "reading": "せんせい" },
            { "text": "、こんにちは。" }
        ])
    );

    for (sid, expected_target, expected_reading, expected_example) in [
        (
            "st:gram.te-iru.progressive/intro",
            "でいます",
            None,
            "友達が呼んでいます。",
        ),
        (
            "st:gram.te-iru.progressive/probe",
            "でいます",
            None,
            "飲んでいます。",
        ),
        (
            "st:b20.morph.contraction.i-nuki-teru/intro",
            "てる",
            None,
            "毎朝、駅まで歩いてるよ。",
        ),
        (
            "st:b5.gram.makuru.nonstop/intro",
            "まくってる",
            None,
            "姉は最近、パンを焼きまくってる。",
        ),
        (
            "st:b0.morph.te-shimau.chau-jau/intro",
            "じゃった",
            None,
            "ごめん、サングラス踏んじゃった。",
        ),
        (
            "st:b22.lex.kuru.come/probe",
            "来ます",
            Some("きます"),
            "今日の午後、学校に医者が来ます。",
        ),
        (
            "st:b0.gram.passive.possessor/probe",
            "を〜れました",
            None,
            "猿に眼鏡を取られました。",
        ),
        (
            "st:b46.gram.te-wa-te-wa.over-and-over/intro",
            "ては〜ては",
            None,
            "絵を描いては消し、描いては消していました。",
        ),
    ] {
        let fields = teach_fields(sid);
        assert_eq!(fields[0], Some(expected_target), "target_surface for {sid}");
        assert_eq!(fields[1], expected_reading, "target_reading for {sid}");
        assert_eq!(fields[2], Some(expected_example), "example_ja for {sid}");
    }
    let kuru_probe = items
        .iter()
        .find(|item| item["id"] == "st:b22.lex.kuru.come/probe")
        .unwrap();
    assert_eq!(
        kuru_probe["target_ruby"],
        json!([
            { "text": "来", "reading": "き" },
            { "text": "ます" }
        ])
    );

    // Verify `kg play --check-preview <pack> --json` passes with identical SHA-256.
    let check_out = run_kg(
        &["play", "--check-preview", out_a.to_str().unwrap(), "--json"],
        &[("NO_COLOR", "1")],
    );
    assert!(
        check_out.status.success(),
        "kg play --check-preview failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );
    assert!(check_out.stderr.is_empty());
    let check_json: Value =
        serde_json::from_slice(&check_out.stdout).expect("parse check-preview JSON");
    assert_eq!(check_json["ok"], true);
    assert_eq!(check_json["schema"], "kotogram-dev-preview/v1");
    assert_eq!(check_json["items"], 11573);
    assert_eq!(check_json["rubric_points"], 0);
    assert_eq!(check_json["sha256"], expected_sha);

    // Verify `kg rpc --pack` end-to-end roundtrip with zero pre-close leaks.
    let db_path = tmp.path().join("rpc-smoke.redb");
    let rpc_open = send_rpc_ndjson(
        &[
            "--state-db",
            db_path.to_str().unwrap(),
            "--profile",
            "pack-compiler-smoke",
            "--engine",
            "core",
            "--pack",
            out_a.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }
            }),
        ],
    );
    assert_eq!(rpc_open.len(), 2);
    assert_eq!(
        rpc_open[0]["result"]["content_edition"],
        format!("dev-preview:{expected_sha}")
    );
    assert_eq!(rpc_open[0]["result"]["deal_mode"], "teach");
    assert_eq!(rpc_open[0]["result"]["rubric_points"], 0);
    assert_eq!(rpc_open[1]["result"]["feedback_code"], "BEGIN_PRACTICE");
    assert_eq!(rpc_open[1]["result"]["deal_mode"], "practice");

    let dealt_explanation = rpc_open[0]["result"]["prompt"]["teaching"]["explanation"]
        .as_str()
        .expect("teaching explanation");
    let dealt_prompt = rpc_open[1]["result"]["prompt"]["prompt"]
        .as_str()
        .expect("practice prompt");
    let first_item = items
        .iter()
        .find(|it| {
            it["prompt"].as_str() == Some(dealt_prompt)
                && it["explanation"].as_str() == Some(dealt_explanation)
        })
        .expect("dealt item must exist in compiled pack");
    let first_answer = first_item["answer"].as_str().unwrap();
    let first_hint = first_item["hint"].as_str().unwrap();
    let first_explanation = first_item["explanation"].as_str().unwrap();
    let first_example = first_item["example"].as_str().unwrap();
    let first_lattice_id = first_item["lattice"]["lattice_id"].as_str().unwrap();
    let first_slot_ids: Vec<&str> = first_item["lattice"]["slots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["id"].as_str().unwrap())
        .collect();

    let rpc_rest = send_rpc_ndjson(
        &[
            "--state-db",
            db_path.to_str().unwrap(),
            "--profile",
            "pack-compiler-smoke",
            "--engine",
            "core",
            "--pack",
            out_a.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.apply",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 2,
                    "session_id": "s1",
                    "input": "ぱぴぷぺぽ"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.submit",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 3,
                    "session_id": "s1",
                    "input": first_answer
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }
            }),
        ],
    );
    assert_eq!(rpc_rest.len(), 3);
    assert_eq!(rpc_rest[0]["result"]["accepted"], false);

    // Pre-close responses must never leak answer, hint, explanation, example, lattice_id, slot IDs, or answer glosses/diffs.
    for (idx, resp) in [(1usize, &rpc_open[1]), (2usize, &rpc_rest[0])] {
        let serialized = serde_json::to_string(&resp["result"]).unwrap();
        for secret in [
            first_answer,
            first_hint,
            first_explanation,
            first_example,
            first_lattice_id,
        ] {
            assert!(
                !serialized.contains(secret),
                "pre-close RPC response[{idx}] leaked secret {secret:?}"
            );
        }
        for slot_id in &first_slot_ids {
            assert!(
                !serialized.contains(slot_id),
                "pre-close RPC response[{idx}] leaked slot_id {slot_id:?}"
            );
        }
        assert!(
            !serialized.contains("answer_ruby")
                && !serialized.contains("slot_ruby")
                && !serialized.contains("answer_glosses")
                && !serialized.contains("tried_attempts")
                && !serialized.contains("attempt_diffs"),
            "pre-close RPC response[{idx}] leaked post-close ruby/gloss/diff key"
        );
    }

    assert_eq!(rpc_rest[1]["result"]["completed"], true);
    assert_eq!(
        rpc_rest[1]["result"]["answer_ruby"],
        first_item["answer_ruby"]
    );
    assert_eq!(
        rpc_rest[1]["result"]["answer_glosses"],
        first_item["answer_glosses"]
    );
    assert!(
        rpc_rest[1]["result"]["placed_fragments_ruby"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "completed turn must expose placed_fragments_ruby"
    );
    let ce = rpc_rest[1]["result"]["closure_evidence"]
        .as_array()
        .expect("closure_evidence array");
    assert!(!ce.is_empty());
    for entry in ce {
        let lbl = entry["label"]
            .as_str()
            .expect("closure_evidence must carry learner-safe label");
        assert!(!lbl.trim().is_empty() && !lbl.starts_with("lp:"));
    }
    assert_eq!(rpc_rest[2]["result"]["deal_mode"], "teach");
}

const CANONICAL_BATCHES: [&str; 93] = [
    "starter",
    "p1",
    "p2a",
    "p2b",
    "p3",
    "bridge-b",
    "morph-bridge",
    "renyou-stem",
    "d31-morph-split",
    "batch0",
    "batch1",
    "batch2",
    "batch3",
    "batch4",
    "batch5",
    "batch6",
    "batch7",
    "batch8",
    "batch9",
    "batch10",
    "batch11",
    "batch12",
    "batch13",
    "batch14",
    "batch15",
    "batch16",
    "batch17",
    "batch18",
    "batch19",
    "batch20",
    "batch21",
    "batch22",
    "batch23",
    "batch24",
    "batch25",
    "batch26",
    "batch27",
    "batch28",
    "batch29",
    "batch30",
    "batch31",
    "batch32",
    "batch33",
    "batch34",
    "batch35",
    "batch36",
    "batch37",
    "batch38",
    "batch39",
    "batch40",
    "batch41",
    "batch42",
    "batch43",
    "batch44",
    "batch45",
    "batch46",
    "batch47",
    "batch48",
    "batch49",
    "batch50",
    "batch51",
    "batch52",
    "batch53",
    "batch54",
    "d22-orphans",
    "atomic-roots-v2",
    "vocab-wave1",
    "vocab-wave2",
    "vocab-wave3",
    "vocab-wave4",
    "vocab-wave5",
    "vocab-wave6",
    "vocab-wave7",
    "vocab-wave8",
    "vocab-wave9",
    "vocab-wave10",
    "vocab-wave11",
    "vocab-wave12",
    "gram-prereqs-w1",
    "vocab-wave13",
    "vocab-wave14",
    "gram-cross-w1",
    "vocab-wave15",
    "gram-clean-concrete-w1",
    "vocab-wave16",
    "keystone-bypass-wave1",
    "vocab-wave17",
    "vocab-wave18",
    "vocab-wave19",
    "vocab-wave20",
    "vocab-wave21",
    "c1-gram-disc-bridge",
    "number-counters-wave1",
];

fn collect_forbidden_target_glosses(sent: &Value, target_lp: &str) -> BTreeSet<String> {
    let has_lp = |obj: &Value, field: &str| {
        obj.get(field)
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(target_lp)))
    };
    let target_slots: BTreeSet<&str> = sent
        .pointer("/evidence/target_slots")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let gloss_of = |obj: &Value| {
        format!(
            "{} ({})",
            obj["text"].as_str().unwrap(),
            obj["reading"].as_str().unwrap()
        )
    };
    let mut forbidden = BTreeSet::new();
    for sl in sent["slots"].as_array().unwrap() {
        let slot_name = sl["slot"].as_str().unwrap();
        let is_target_slot = target_slots.contains(slot_name)
            || sl
                .get("group")
                .and_then(Value::as_str)
                .filter(|g| !g.is_empty())
                .is_some_and(|g| target_slots.contains(g))
            || has_lp(sl, "lps")
            || has_lp(sl, "form_lps");
        if is_target_slot {
            forbidden.insert(gloss_of(sl));
        }
        if let Some(parts) = sl.get("parts").and_then(Value::as_array) {
            for pt in parts {
                if is_target_slot || has_lp(pt, "lps") || has_lp(pt, "form_lps") {
                    forbidden.insert(gloss_of(pt));
                }
            }
        }
    }
    forbidden
}

#[test]
fn build_pack_support_glosses_exclude_target_slots_and_parts() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = repo_root().join("data/staged");
    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&out_path).expect("read compiled pack")).unwrap();
    let items = pack_doc["items"].as_array().expect("items array");
    assert_eq!(items.len(), 11573);

    let mut forbidden_by_sid: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for batch in CANONICAL_BATCHES {
        let content_path = staged_dir.join(batch).join("content.json");
        let content: Value =
            serde_json::from_slice(&fs::read(&content_path).expect("read staged content")).unwrap();
        for lp in content["learning_points"].as_array().unwrap() {
            let lid = lp["id"].as_str().unwrap();
            for sent in lp["sentences"].as_array().unwrap() {
                let sid = sent["id"].as_str().unwrap().to_owned();
                let forbidden = collect_forbidden_target_glosses(sent, lid);
                assert!(
                    forbidden_by_sid.insert(sid.clone(), forbidden).is_none(),
                    "unexpected duplicate staged sentence {sid}"
                );
            }
        }
    }
    assert_eq!(forbidden_by_sid.len(), 11573);

    let mut items_with_support = 0usize;
    let mut saw_mizu_intro = false;
    let mut saw_mizu_delayed_2 = false;
    for item in items {
        let sid = item["id"].as_str().unwrap();
        let support: Vec<&str> = item["support"]
            .as_array()
            .expect("support array")
            .iter()
            .map(|v| v.as_str().expect("support string"))
            .collect();
        if !support.is_empty() {
            items_with_support += 1;
        }
        let forbidden = forbidden_by_sid
            .get(sid)
            .unwrap_or_else(|| panic!("compiled item {sid} missing from staged corpus"));
        for entry in &support {
            assert!(
                !forbidden.contains(*entry),
                "compiled item {sid} leaked target gloss {entry:?} in support {support:?}"
            );
        }
        if sid == "st:lex.mizu.water/intro" {
            assert!(
                support.is_empty(),
                "st:lex.mizu.water/intro must have empty support (no 水 (みず)), got {support:?}"
            );
            saw_mizu_intro = true;
        } else if sid == "st:lex.mizu.water/delayed_2" {
            assert_eq!(support, vec!["冷たい (つめたい)", "飲み (のみ)"]);
            saw_mizu_delayed_2 = true;
        }
    }
    assert!(saw_mizu_intro, "missing st:lex.mizu.water/intro");
    assert!(saw_mizu_delayed_2, "missing st:lex.mizu.water/delayed_2");
    assert!(
        items_with_support > 0,
        "non-target support glosses must remain populated"
    );

    // Also cover synthetic target_slots-only, form_lps, mixed parts, and duplicate-surface cases.
    let mut synth = minimal_unratified_content_pack();
    synth["learning_points"][0]["contrast_near_misses"] = json!([]);
    synth["learning_points"][0]["sentences"] = json!([
        {
            "id": "st:synth.alpha/target-slot-only",
            "role": "intro",
            "japanese": "水、ぱぴ、茶。",
            "reading": "みずぱぴちゃ",
            "prompt_en": "SYNTH_PROMPT_1",
            "idiomatic": "SYNTH_IDIOM_1",
            "literal": "SYNTH_LIT_1",
            "register": {
                "honorific": "none",
                "channel": "spoken",
                "formality": "neutral",
                "politeness": "plain",
                "policy": "open"
            },
            "evidence": {
                "optional_slots": [],
                "target_slots": ["TGT"],
                "host_slots": []
            },
            "slots": [
                {
                    "slot": "TGT",
                    "text": "水",
                    "reading": "みず",
                    "span": [0, 1],
                    "lps": [],
                    "form_lps": [],
                    "parts": [
                        { "text": "水", "reading": "みず", "lps": [] }
                    ]
                },
                {
                    "slot": "MARKER",
                    "text": "ぱぴ",
                    "reading": "ぱぴ",
                    "span": [2, 4],
                    "lps": ["lp:lex.synth.alpha"],
                    "form_lps": []
                },
                {
                    "slot": "SUP",
                    "text": "茶",
                    "reading": "ちゃ",
                    "span": [5, 6],
                    "lps": ["lp:lex.synth.other"],
                    "form_lps": []
                }
            ],
            "valid_alternatives": []
        },
        {
            "id": "st:synth.alpha/form-lps-and-dup",
            "role": "probe",
            "japanese": "山、山、川。",
            "reading": "やまやまかわ",
            "prompt_en": "SYNTH_PROMPT_2",
            "idiomatic": "SYNTH_IDIOM_2",
            "literal": "SYNTH_LIT_2",
            "register": {
                "honorific": "none",
                "channel": "spoken",
                "formality": "neutral",
                "politeness": "plain",
                "policy": "open"
            },
            "slots": [
                {
                    "slot": "DUP_BEFORE",
                    "text": "山",
                    "reading": "やま",
                    "span": [0, 1],
                    "lps": ["lp:lex.synth.other"],
                    "form_lps": []
                },
                {
                    "slot": "TGT_FORM",
                    "text": "山",
                    "reading": "やま",
                    "span": [2, 3],
                    "lps": [],
                    "form_lps": ["lp:lex.synth.alpha"]
                },
                {
                    "slot": "SUP",
                    "text": "川",
                    "reading": "かわ",
                    "span": [4, 5],
                    "lps": ["lp:lex.synth.other"],
                    "form_lps": []
                }
            ],
            "valid_alternatives": []
        },
        {
            "id": "st:synth.alpha/mixed-parts",
            "role": "delayed_1",
            "japanese": "花火、森。",
            "reading": "はなびもり",
            "prompt_en": "SYNTH_PROMPT_3",
            "idiomatic": "SYNTH_IDIOM_3",
            "literal": "SYNTH_LIT_3",
            "register": {
                "honorific": "none",
                "channel": "spoken",
                "formality": "neutral",
                "politeness": "plain",
                "policy": "open"
            },
            "slots": [
                {
                    "slot": "MIX",
                    "text": "花火",
                    "reading": "はなび",
                    "span": [0, 2],
                    "lps": [],
                    "form_lps": [],
                    "parts": [
                        { "text": "花", "reading": "はな", "lps": ["lp:lex.synth.other"] },
                        { "text": "火", "reading": "び", "lps": ["lp:lex.synth.alpha"] }
                    ]
                },
                {
                    "slot": "SUP",
                    "text": "森",
                    "reading": "もり",
                    "span": [3, 4],
                    "lps": [],
                    "form_lps": [],
                    "parts": [
                        {
                            "text": "森",
                            "reading": "もり",
                            "lps": [],
                            "form_lps": ["lp:lex.synth.alpha"]
                        }
                    ]
                }
            ],
            "valid_alternatives": []
        }
    ]);
    let synth_dir = tmp.path().join("synth-support-staged");
    write_minimal_staged_pack(&synth_dir, "synth", &synth);
    let synth_out = tmp.path().join("synth-support.json");
    let synth_res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            synth_dir.to_str().unwrap(),
            "--out",
            synth_out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        synth_res.status.success(),
        "synthetic build-pack failed: {}",
        String::from_utf8_lossy(&synth_res.stderr)
    );
    let synth_doc: Value = serde_json::from_slice(&fs::read(&synth_out).unwrap()).unwrap();
    let support_by_id: BTreeMap<&str, &Value> = synth_doc["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|it| (it["id"].as_str().unwrap(), &it["support"]))
        .collect();
    assert_eq!(
        support_by_id["st:synth.alpha/target-slot-only"],
        &json!(["茶 (ちゃ)"])
    );
    assert_eq!(
        support_by_id["st:synth.alpha/form-lps-and-dup"],
        &json!(["川 (かわ)"])
    );
    assert_eq!(
        support_by_id["st:synth.alpha/mixed-parts"],
        &json!(["花 (はな)"])
    );
}

#[test]
fn build_pack_refuses_without_allow_unratified_and_refuses_redb_and_unsafe_inputs() {
    let tmp = TempDir::new().expect("tempdir");
    let bt_env = [
        ("RUST_BACKTRACE", "full"),
        ("RUST_LIB_BACKTRACE", "1"),
        ("NO_COLOR", "1"),
    ];

    // Refuses unratified staged drafts when --allow-unratified is omitted.
    let synth_dir = tmp.path().join("synth-staged");
    write_minimal_staged_pack(&synth_dir, "synth", &minimal_unratified_content_pack());
    let refused_out = tmp.path().join("should-not-exist.json");
    let res_no_flag = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            synth_dir.to_str().unwrap(),
            "--out",
            refused_out.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res_no_flag, "missing_allow_unratified");
    assert!(
        stderr.contains("--allow-unratified"),
        "expected --allow-unratified hint in {stderr:?}"
    );
    assert!(!refused_out.exists());

    // Refuses ratified --edition-id override on unratified drafts.
    let spoof_out = tmp.path().join("spoof.json");
    let res_spoof = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            synth_dir.to_str().unwrap(),
            "--out",
            spoof_out.to_str().unwrap(),
            "--allow-unratified",
            "--edition-id",
            "v1.0.0",
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res_spoof, "ratified_edition_spoof");
    assert!(!spoof_out.exists());

    // Accepts explicit `--allow-unratified --edition-id unratified` and stamps rubric_eligible: false.
    let synth_ok_out = tmp.path().join("synth-ok.json");
    let res_ok = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            synth_dir.to_str().unwrap(),
            "--out",
            synth_ok_out.to_str().unwrap(),
            "--allow-unratified",
            "--edition-id",
            "unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res_ok.status.success(),
        "synthetic build-pack failed: {}",
        String::from_utf8_lossy(&res_ok.stderr)
    );
    let synth_summary: Value = serde_json::from_slice(&res_ok.stdout).unwrap();
    assert_eq!(synth_summary["edition_id"], "unratified");
    assert_eq!(synth_summary["rubric_eligible"], false);
    assert_eq!(synth_summary["false_nm_completions"], 0);
    assert_eq!(synth_summary["verified_canonical_count"], 1);

    // Refuses .redb output paths (new, uppercase, bare .redb, and existing sentinel file).
    for redb_name in ["new-learner.redb", "UPPER.REDB", ".redb"] {
        let target = tmp.path().join("nested_redb").join(redb_name);
        let res = run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                synth_dir.to_str().unwrap(),
                "--out",
                target.to_str().unwrap(),
                "--allow-unratified",
            ],
            &bt_env,
        );
        let stderr = assert_fail_closed_single_line(&res, redb_name);
        assert!(stderr.contains(".redb"), "expected .redb in {stderr:?}");
        assert!(!target.exists());
    }

    let existing_redb = tmp.path().join("existing.redb");
    let sentinel = b"DO_NOT_OVERWRITE_PACK_REDB";
    fs::write(&existing_redb, sentinel).unwrap();
    let res_overwrite = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            synth_dir.to_str().unwrap(),
            "--out",
            existing_redb.to_str().unwrap(),
            "--allow-unratified",
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res_overwrite, "existing_redb");
    assert!(stderr.contains(".redb"));
    assert_eq!(fs::read(&existing_redb).unwrap(), sentinel);

    #[cfg(unix)]
    {
        let symlink_out = tmp.path().join("sneaky.json");
        std::os::unix::fs::symlink(&existing_redb, &symlink_out).unwrap();
        let res_sym = run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                synth_dir.to_str().unwrap(),
                "--out",
                symlink_out.to_str().unwrap(),
                "--allow-unratified",
            ],
            &bt_env,
        );
        let stderr = assert_fail_closed_single_line(&res_sym, "symlink_to_redb");
        assert!(stderr.contains(".redb"));
        assert_eq!(fs::read(&existing_redb).unwrap(), sentinel);
    }

    // Refuses duplicate JSON key in staged content.json before writing --out.
    let dup_dir = tmp.path().join("dup-key-staged/synth");
    fs::create_dir_all(&dup_dir).unwrap();
    let dup_raw = serde_json::to_string_pretty(&minimal_unratified_content_pack())
        .unwrap()
        .replacen(
            "\"edition\": \"unratified\",",
            "\"edition\": \"unratified\", \"edition\": \"unratified\",",
            1,
        );
    fs::write(dup_dir.join("content.json"), dup_raw).unwrap();
    let dup_out = tmp.path().join("dup-out.json");
    let res_dup = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            tmp.path().join("dup-key-staged").to_str().unwrap(),
            "--out",
            dup_out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res_dup, "dup_key_staged_content");
    assert!(stderr.contains("duplicate JSON key"));
    assert!(!dup_out.exists());

    // Refuses prerequisite cycle before writing --out.
    let mut cyclic = minimal_unratified_content_pack();
    cyclic["learning_points"][0]["prereqs"] = json!({
        "any_of": [{ "all_of": ["lp:lex.synth.alpha"] }]
    });
    let cyclic_dir = tmp.path().join("cyclic-staged");
    write_minimal_staged_pack(&cyclic_dir, "synth", &cyclic);
    let cyclic_out = tmp.path().join("cyclic-out.json");
    let res_cyclic = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            cyclic_dir.to_str().unwrap(),
            "--out",
            cyclic_out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res_cyclic, "prereq_cycle");
    assert!(stderr.contains("cycle"));
    assert!(!cyclic_out.exists());

    // Refuses false near-miss completion before writing --out.
    let mut bad_nm = minimal_unratified_content_pack();
    bad_nm["learning_points"][0]["contrast_near_misses"][0]["japanese"] = json!("ぱぴぽ。");
    bad_nm["learning_points"][0]["contrast_near_misses"][0]["reading"] = json!("ぱぴぽ。");
    let bad_nm_dir = tmp.path().join("bad-nm-staged");
    write_minimal_staged_pack(&bad_nm_dir, "synth", &bad_nm);
    let bad_nm_out = tmp.path().join("bad-nm-out.json");
    let res_bad_nm = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            bad_nm_dir.to_str().unwrap(),
            "--out",
            bad_nm_out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res_bad_nm, "false_nm_completion");
    assert!(
        stderr.contains("near-miss"),
        "expected near-miss failure in {stderr:?}"
    );
    assert!(!bad_nm_out.exists());

    // Refuses held LP leak before writing --out.
    let mut leaked_held = minimal_unratified_content_pack();
    leaked_held["excluded_held_lp_ids"] = json!(["lp:lex.synth.alpha"]);
    let leaked_dir = tmp.path().join("leaked-held-staged");
    write_minimal_staged_pack(&leaked_dir, "synth", &leaked_held);
    let leaked_out = tmp.path().join("leaked-out.json");
    let res_leaked = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            leaked_dir.to_str().unwrap(),
            "--out",
            leaked_out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res_leaked, "held_lp_leak");
    assert!(!leaked_out.exists());
}

#[test]
fn audit_grammar_passes_on_committed_manifest_and_live_cross_checks() {
    let root = repo_root();
    let manifest_path = root.join("data/obligations/grammar-v1.json");
    let staged_dir = root.join("data/staged");
    let dispositions_dir = root.join("data/dispositions");
    let vocab_manifest_path = root.join("data/obligations/vocab-v1.json");
    let expected_sha = sha256_hex(&fs::read(&manifest_path).expect("read grammar-v1.json"));

    let manifest_only = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            manifest_path.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        manifest_only.status.success(),
        "audit-grammar manifest-only failed: {}",
        String::from_utf8_lossy(&manifest_only.stderr)
    );
    assert!(manifest_only.stderr.is_empty());
    let summary_only: Value = serde_json::from_slice(&manifest_only.stdout).unwrap();
    assert_eq!(summary_only["passed"], true);
    assert_eq!(summary_only["edition_status"], "ratified");
    assert_eq!(summary_only["rubric_eligible"], true);
    assert_eq!(summary_only["manifest_sha256"], expected_sha);
    assert_eq!(summary_only["staged_dir_verified"], false);
    assert_eq!(summary_only["dispositions_dir_verified"], false);
    assert_eq!(summary_only["vocab_boundary_verified"], false);

    let full_args = [
        "corpus",
        "audit-grammar",
        "--manifest",
        manifest_path.to_str().unwrap(),
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--dispositions-dir",
        dispositions_dir.to_str().unwrap(),
        "--vocab-manifest",
        vocab_manifest_path.to_str().unwrap(),
    ];
    let out_a = run_kg(&full_args, &[("NO_COLOR", "1"), ("TERM", "dumb")]);
    let out_b = run_kg(&full_args, &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")]);

    assert!(
        out_a.status.success(),
        "audit-grammar full failed: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    assert!(out_b.status.success());
    assert!(out_a.stderr.is_empty());
    assert!(out_b.stderr.is_empty());
    assert_eq!(out_a.stdout, out_b.stdout);
    assert_escape_and_spinner_free(&out_a.stdout, "audit-grammar full");

    let summary: Value = serde_json::from_slice(&out_a.stdout).unwrap();
    assert_eq!(summary["passed"], true);
    assert_eq!(summary["edition_status"], "ratified");
    assert_eq!(summary["rubric_eligible"], true);
    assert_eq!(summary["manifest_sha256"], expected_sha);
    assert_eq!(summary["obligation_count"], 1629);
    assert_eq!(summary["staged_dir_verified"], true);
    assert_eq!(summary["staged_pack_count"], 93);
    assert_eq!(summary["dispositions_dir_verified"], true);
    assert_eq!(summary["disposition_batch_count"], 55);
    assert_eq!(summary["vocab_boundary_verified"], true);
}

#[test]
fn audit_grammar_fails_closed_on_tampered_counts_digests_cap59_and_cross_row_drift() {
    let tmp = TempDir::new().expect("tempdir");
    let root = repo_root();
    let manifest_path = root.join("data/obligations/grammar-v1.json");
    let staged_dir = root.join("data/staged");
    let dispositions_dir = root.join("data/dispositions");
    let vocab_manifest_path = root.join("data/obligations/vocab-v1.json");

    let committed_raw = fs::read_to_string(&manifest_path).expect("read grammar-v1.json");
    let committed_val: Value = serde_json::from_str(&committed_raw).unwrap();
    let vocab_val: Value =
        serde_json::from_str(&fs::read_to_string(&vocab_manifest_path).unwrap()).unwrap();

    let bt_env = [
        ("RUST_BACKTRACE", "full"),
        ("RUST_LIB_BACKTRACE", "1"),
        ("NO_COLOR", "1"),
    ];

    // Duplicate JSON key in grammar manifest fails closed.
    let dup_raw = committed_raw.replacen(
        "\"edition_status\": \"ratified\",",
        "\"edition_status\": \"ratified\", \"edition_status\": \"ratified\",",
        1,
    );
    let dup_path = tmp.path().join("dup-grammar.json");
    fs::write(&dup_path, dup_raw).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            dup_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "dup_key_grammar");
    assert!(stderr.contains("duplicate JSON key"));

    // Forbidden payload key (`bunpro_text`) triggers cap 59 firewall.
    let mut bunpro_payload = committed_val.clone();
    bunpro_payload["bunpro_text"] = json!("forbidden legacy writeup");
    let bunpro_path = tmp.path().join("bunpro-payload.json");
    fs::write(
        &bunpro_path,
        serde_json::to_vec_pretty(&bunpro_payload).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            bunpro_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "bunpro_payload");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Embedded JMdict XML dump marker in note triggers cap 59 firewall.
    let mut xml_payload = committed_val.clone();
    xml_payload["staging_inventory_snapshot"]["note"] =
        json!("<entry><gloss>leaked dump</gloss></entry>");
    let xml_path = tmp.path().join("xml-payload.json");
    fs::write(&xml_path, serde_json::to_vec_pretty(&xml_payload).unwrap()).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            xml_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "xml_payload");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Restricted Irodori source falsely marked MIT-distributable triggers cap 59.
    let mut restricted_mit = committed_val.clone();
    restricted_mit["source_data_cards"][0]["card_id"] = json!("jpf-jf-standard-irodori");
    restricted_mit["source_data_cards"][0]["distribution_mode"] = json!("mit_distributable");
    restricted_mit["source_data_cards"][0]["mit_repo_redistributable"] = json!(true);
    let restricted_path = tmp.path().join("restricted-mit.json");
    fs::write(
        &restricted_path,
        serde_json::to_vec_pretty(&restricted_mit).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            restricted_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "restricted_mit_grammar");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Unratified manifest claiming rubric_eligible: true fails closed.
    let mut false_rubric = committed_val.clone();
    false_rubric["edition_status"] = json!("unratified");
    false_rubric["edition_id"] = json!("unratified");
    false_rubric["edition_digest"] = json!(null);
    false_rubric["rubric_eligible"] = json!(true);
    let false_rubric_path = tmp.path().join("false-rubric-grammar.json");
    fs::write(
        &false_rubric_path,
        serde_json::to_vec_pretty(&false_rubric).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            false_rubric_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res, "false_rubric_grammar");

    // Row 3 vocab LP (`lp:lex.*`) inside Row 2 grammar obligations fails closed.
    let mut row3_leak = committed_val.clone();
    row3_leak["stratum_counts"] = json!({
        "n5": 1,
        "n4": 0,
        "n3": 0,
        "n2": 0,
        "n1": 0,
        "cross_extra": 0,
        "total_g": 1
    });
    row3_leak["kind_counts"] = json!({
        "grammar": 1,
        "morphology_rule": 0,
        "lexical_exception": 0,
        "register_choice": 0,
        "discourse": 0
    });
    row3_leak["obligations"] = json!([{
        "lp_id": "lp:lex.synth.leak",
        "slug": "synth-lex-leak",
        "domain": "grammar",
        "kind": "lexeme_sense",
        "fixture_kind": "production",
        "estimated_jlpt_band": "n5",
        "band_status": "verified",
        "stratum": "n5",
        "register_tags": ["unmarked"]
    }]);
    let row3_leak_path = tmp.path().join("row3-in-grammar.json");
    fs::write(
        &row3_leak_path,
        serde_json::to_vec_pretty(&row3_leak).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            row3_leak_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res, "row3_in_grammar_manifest");

    // Tampered staged lp-graph SHA-256 in manifest fails closed against live --staged-dir.
    let mut bad_sha = committed_val.clone();
    bad_sha["staging_inventory_snapshot"]["packs"][0]["lp_graph_sha256"] = json!("0".repeat(64));
    let bad_sha_path = tmp.path().join("bad-staged-sha.json");
    fs::write(&bad_sha_path, serde_json::to_vec_pretty(&bad_sha).unwrap()).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            bad_sha_path.to_str().unwrap(),
            "--staged-dir",
            staged_dir.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "tampered_manifest_staged_sha");
    assert!(
        stderr.contains("SHA-256 mismatch"),
        "expected SHA-256 mismatch in {stderr:?}"
    );

    // Tampered 1-byte live staged lp-graph.json fails closed against committed grammar-v1.json.
    let tmp_staged = tmp.path().join("tampered-staged");
    copy_dir_recursive(&staged_dir, &tmp_staged);
    let tampered_graph = tmp_staged.join("starter/lp-graph.json");
    let mut graph_bytes = fs::read(&tampered_graph).unwrap();
    graph_bytes.push(b'\n');
    fs::write(&tampered_graph, &graph_bytes).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--staged-dir",
            tmp_staged.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "tampered_live_staged_file");
    assert!(
        stderr.contains("SHA-256 mismatch"),
        "expected SHA-256 mismatch in {stderr:?}"
    );

    // Tampered staged counts in manifest fail closed against live --staged-dir.
    let mut bad_count = committed_val.clone();
    bad_count["staging_inventory_snapshot"]["grammar_domain_total"] = json!(239);
    bad_count["staging_inventory_snapshot"]["grammar_by_kind"]["grammar"] = json!(185);
    bad_count["staging_inventory_snapshot"]["grammar_by_stratum"]["n5"] = json!(61);
    bad_count["staging_inventory_snapshot"]["grammar_by_stratum"]["total_g"] = json!(239);
    bad_count["staging_inventory_snapshot"]["unique_total_nodes"] = json!(348);
    let bad_count_path = tmp.path().join("bad-staged-counts.json");
    fs::write(
        &bad_count_path,
        serde_json::to_vec_pretty(&bad_count).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            bad_count_path.to_str().unwrap(),
            "--staged-dir",
            staged_dir.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res, "tampered_staged_counts");

    // Tampered disposition accepted count in manifest fails closed against live --dispositions-dir.
    let mut bad_disp_manifest = committed_val.clone();
    bad_disp_manifest["legacy_crosswalk"]["dispositioned_files_accepted"] = json!(211);
    let bad_disp_manifest_path = tmp.path().join("bad-disp-manifest.json");
    fs::write(
        &bad_disp_manifest_path,
        serde_json::to_vec_pretty(&bad_disp_manifest).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            bad_disp_manifest_path.to_str().unwrap(),
            "--dispositions-dir",
            dispositions_dir.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "tampered_manifest_disp_count");
    assert!(
        stderr.contains("dispositioned_files_accepted"),
        "expected dispositioned_files_accepted in {stderr:?}"
    );

    // Tampered live disposition batch summary fails closed against committed grammar-v1.json.
    let tmp_disps = tmp.path().join("tampered-dispositions");
    copy_dir_recursive(&dispositions_dir, &tmp_disps);
    let batch0_path = tmp_disps.join("batch0.json");
    let mut batch0_val: Value = serde_json::from_slice(&fs::read(&batch0_path).unwrap()).unwrap();
    batch0_val["summary"]["audited_dispositions"] = json!(999);
    fs::write(
        &batch0_path,
        serde_json::to_vec_pretty(&batch0_val).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--dispositions-dir",
            tmp_disps.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "tampered_live_disp_file");
    assert!(
        stderr.contains("dispositioned_files_accepted"),
        "expected dispositioned_files_accepted in {stderr:?}"
    );

    // Tampered Row 3 vocab-v1.json cross-row counts fail closed against --vocab-manifest.
    let mut bad_vocab = vocab_val;
    bad_vocab["staging_inventory_snapshot"]["repo_staged_discourse_count"] = json!(19);
    let bad_vocab_path = tmp.path().join("bad-vocab.json");
    fs::write(
        &bad_vocab_path,
        serde_json::to_vec_pretty(&bad_vocab).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-grammar",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--vocab-manifest",
            bad_vocab_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "tampered_vocab_cross_row");
    assert!(
        stderr.contains("cross-row discourse count mismatch"),
        "expected cross-row discourse count mismatch in {stderr:?}"
    );
}

#[test]
fn build_pack_vocab_guards_homophone_same_slug_missing_dict_extended_jp_and_raw_hash() {
    let make_vocab_lp = |id: &str, cue: &str, confs: Value, sents: Value| -> Value {
        json!({
            "id": id,
            "kind": "lexeme_sense",
            "domain": "vocab",
            "band": "N5",
            "root": true,
            "status": "staged_pending_independent_review",
            "explanation": "SYNTH_EXP",
            "production_contrast": cue,
            "prereqs": { "any_of": [] },
            "confusables": confs,
            "contrast_near_misses": [],
            "sentences": sents
        })
    };
    let make_sent = |sid: &str, role: &str, lp_id: &str, surf: &str, read: &str| -> Value {
        json!({
            "id": sid,
            "role": role,
            "japanese": format!("{surf}。"),
            "reading": format!("{read}。"),
            "prompt_en": "SYNTH_PROMPT",
            "idiomatic": "SYNTH_IDIOM",
            "literal": "SYNTH_LIT",
            "register": { "honorific": "none", "channel": "spoken", "politeness": "plain" },
            "slots": [{
                "slot": "PRED",
                "text": surf,
                "reading": read,
                "span": [0, surf.chars().count()],
                "lps": [lp_id]
            }],
            "evidence": { "target_slots": ["PRED"] }
        })
    };

    let tmp = TempDir::new().unwrap();
    let staged = tmp.path().join("staged");
    let mut pack = minimal_unratified_content_pack();
    pack["learning_points"] = json!([
        // Kept: dictionary form appears on probe (intro is inflected) -> canonical prefers ぱぴ.
        make_vocab_lp(
            "lp:lex.papi.primary",
            "Primary alpha cue",
            json!([
                { "lp": "lp:lex.papi.secondary", "relation": "near_synonym" },
                { "lp": "lp:lex.mami.homo", "relation": "homophone" },
                { "lp": "lp:lex.pupo.distinct", "relation": "near_synonym" }
            ]),
            json!([
                make_sent(
                    "st:s.p/intro",
                    "intro",
                    "lp:lex.papi.primary",
                    "ぱぺ",
                    "ぱぺ"
                ),
                make_sent(
                    "st:s.p/probe",
                    "probe",
                    "lp:lex.papi.primary",
                    "ぱぴ",
                    "ぱぴ"
                )
            ])
        ),
        // Same-slug sibling (missing dict form -> skipped from compiled, must also not be confusable).
        make_vocab_lp(
            "lp:lex.papi.secondary",
            "Secondary alpha cue",
            json!([]),
            json!([make_sent(
                "st:s.p2/intro",
                "intro",
                "lp:lex.papi.secondary",
                "ぱぽ",
                "ぱぽ"
            )])
        ),
        // Different-slug sibling tagged `homophone` -> must not be confusable.
        make_vocab_lp(
            "lp:lex.mami.homo",
            "Homophone beta cue",
            json!([]),
            json!([make_sent(
                "st:s.m/intro",
                "intro",
                "lp:lex.mami.homo",
                "まみ",
                "まみ"
            )])
        ),
        // Distinct-slug non-homophone sibling -> kept as confusable.
        make_vocab_lp(
            "lp:lex.pupo.distinct",
            "Distinct gamma cue",
            json!([]),
            json!([make_sent(
                "st:s.pu/intro",
                "intro",
                "lp:lex.pupo.distinct",
                "ぷぽ",
                "ぷぽ"
            )])
        ),
        // Extended Japanese script chars in cue -> skipped (NB-2).
        make_vocab_lp(
            "lp:lex.nune.fullwidth",
            "Cue with fullwidth \u{FF21}",
            json!([]),
            json!([make_sent(
                "st:s.fw/intro",
                "intro",
                "lp:lex.nune.fullwidth",
                "ぬね",
                "ぬね"
            )])
        ),
        make_vocab_lp(
            "lp:lex.nono.cjkzero",
            "Cue with \u{3007}",
            json!([]),
            json!([make_sent(
                "st:s.z/intro",
                "intro",
                "lp:lex.nono.cjkzero",
                "のの",
                "のの"
            )])
        )
    ]);
    write_minimal_staged_pack(&staged, "synth", &pack);
    let out = tmp.path().join("out.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let doc: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    let vitems = doc["vocab_items"].as_array().unwrap();
    let ids: BTreeSet<&str> = vitems
        .iter()
        .map(|v| v["lp_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        BTreeSet::from([
            "lp:lex.mami.homo",
            "lp:lex.papi.primary",
            "lp:lex.pupo.distinct"
        ])
    );
    let primary = vitems
        .iter()
        .find(|v| v["lp_id"] == "lp:lex.papi.primary")
        .unwrap();
    assert_eq!(primary["canonical_display"], "ぱぴ");
    let confs = primary["confusables"].as_array().unwrap();
    assert_eq!(confs.len(), 1);
    assert_eq!(confs[0]["sibling_lp_id"], "lp:lex.pupo.distinct");

    // NB-2: raw staged production_contrast with leading/trailing whitespace fails closed.
    let staged_pad = tmp.path().join("staged_pad");
    let mut pad_pack = minimal_unratified_content_pack();
    pad_pack["learning_points"] = json!([make_vocab_lp(
        "lp:lex.papi.padded",
        "  Padded cue  ",
        json!([]),
        json!([make_sent(
            "st:s.pad/intro",
            "intro",
            "lp:lex.papi.padded",
            "ぱぴ",
            "ぱぴ"
        )])
    )]);
    write_minimal_staged_pack(&staged_pad, "synth", &pad_pack);
    let out_pad = tmp.path().join("out_pad.json");
    let res_pad = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_pad.to_str().unwrap(),
            "--out",
            out_pad.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    let stderr = assert_fail_closed_single_line(&res_pad, "padded_vocab_prose");
    assert!(
        stderr.contains("prose mutation detected on vocab item"),
        "expected raw prose hash mismatch, got {stderr:?}"
    );
}

#[test]
fn build_pack_exports_support_and_prereq_lps_and_gates_day1_session() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = repo_root().join("data/staged");
    let out_path = tmp.path().join("pack.json");

    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let raw_bytes = fs::read(&out_path).expect("read compiled pack");
    let pack_doc: Value = serde_json::from_slice(&raw_bytes).expect("parse pack JSON");
    let items = pack_doc["items"].as_array().expect("items array");

    struct PromptGateMeta<'a> {
        target_lp: &'a str,
        support_lps: Vec<String>,
        prereq_any_of: Vec<Vec<String>>,
        answer: String,
    }
    let mut meta_by_prompt: BTreeMap<String, PromptGateMeta<'_>> = BTreeMap::new();
    let mut item_by_id: BTreeMap<String, &Value> = BTreeMap::new();
    for item in items {
        let id = item["id"].as_str().unwrap().to_owned();
        let target_lp = item["target_lp"].as_str().unwrap();
        let answer = item["answer"].as_str().unwrap().to_owned();
        let prompt = item["prompt"].as_str().unwrap().to_owned();
        let sup: Vec<String> = item
            .get("support_lps")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_str().unwrap().to_owned()).collect())
            .unwrap_or_default();
        assert!(
            item.get("prereq_lps").is_none(),
            "{id} should emit DNF prereq_any_of rather than flat prereq_lps"
        );
        let pre_any_of: Vec<Vec<String>> = item
            .get("prereq_any_of")
            .and_then(Value::as_array)
            .map(|branches| {
                branches
                    .iter()
                    .map(|b| {
                        b.as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_str().unwrap().to_owned())
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();

        assert!(
            !sup.iter().any(|lp| lp == target_lp),
            "{id} self-blocked in support_lps"
        );
        for branch in &pre_any_of {
            assert!(!branch.is_empty(), "{id} empty branch in prereq_any_of");
            assert!(
                !branch.iter().any(|lp| lp == target_lp),
                "{id} self-blocked in prereq_any_of"
            );
            let mut sorted_branch = branch.clone();
            sorted_branch.sort();
            sorted_branch.dedup();
            assert_eq!(
                branch, &sorted_branch,
                "{id} prereq_any_of branch not sorted/deduped"
            );
        }
        let mut sorted_sup = sup.clone();
        sorted_sup.sort();
        sorted_sup.dedup();
        assert_eq!(sup, sorted_sup, "{id} support_lps not sorted/deduped");
        let mut sorted_pre = pre_any_of.clone();
        sorted_pre.sort();
        sorted_pre.dedup();
        assert_eq!(
            pre_any_of, sorted_pre,
            "{id} prereq_any_of branches not sorted/deduped"
        );

        item_by_id.insert(id.clone(), item);
        meta_by_prompt.entry(prompt).or_insert(PromptGateMeta {
            target_lp,
            support_lps: sup,
            prereq_any_of: pre_any_of,
            answer,
        });
    }

    // DNF regression assertions on multi-branch and split-branch staged LPs.
    assert_eq!(
        item_by_id["st:gram.de-wa-nai.copula-negative/intro"]["prereq_any_of"],
        json!([["lp:gram.da.plain-copula"], ["lp:gram.desu.polite-copula"]])
    );
    assert_eq!(
        item_by_id["st:gram.ni.static-existence/intro"]["prereq_any_of"],
        json!([
            ["lp:exc.aru.negative", "lp:gram.ni.destination"],
            ["lp:lex.aru.exist"]
        ])
    );
    assert_eq!(
        item_by_id["st:b7.lex.ittan.once-committed/intro"]["prereq_any_of"],
        json!([["lp:gram.tara.if-when"], ["lp:gram.to.if-always"]])
    );
    assert_eq!(
        item_by_id["st:b8.disc.nandemo.apparently/intro"]["prereq_any_of"],
        json!([["lp:gram.rashii.apparently"], ["lp:gram.sou-da.hearsay"]])
    );

    // Specific regression assertions on compiled 19-pack items.
    assert!(item_by_id["st:disc.konnichiwa/intro"]
        .get("support_lps")
        .is_none());
    assert_eq!(
        item_by_id["st:disc.konnichiwa/probe"]["support_lps"],
        json!(["lp:lex.sensei.teacher"])
    );
    assert_eq!(
        item_by_id["st:disc.arigatou-gozaimasu/delayed_2"]["support_lps"],
        json!(["lp:lex.itsumo.always"])
    );
    assert_eq!(
        item_by_id["st:lex.sensei/probe"]["support_lps"],
        json!([
            "lp:gram.wa.topic",
            "lp:lex.kaeru.go-home",
            "lp:morph.polite-nonpast.godan",
            "lp:morph.polite-past.mashita"
        ])
    );

    // Simulate a 30-turn Day-1 session with realistic per-turn pacing and verify zero untaught support/prereqs.
    let db_path = tmp.path().join("day1-30turns.redb");
    let auth = kg_rpc::AuthContext::new("track-a-day1");
    let base_engine = kg_rpc::CoreSessionEngine::from_preview_pack_bytes(&raw_bytes)
        .expect("load compiled pack in CoreSessionEngine");
    let t0 = 1_700_000_000_000i64;
    let mut rev = 0u64;
    let mut rpc_id = 1u64;
    let mut known_lps: BTreeSet<String> = BTreeSet::new();
    let mut saw_vocab_drill = false;
    let call_at = |ts: i64, method: &str, params: Value, rpc_id: &mut u64| -> Value {
        let store = kg_store::RedbEventStore::open(&db_path).expect("open redb");
        let dispatcher =
            kg_rpc::RpcDispatcher::new(store, base_engine.clone(), kg_rpc::FixedClock::new(ts));
        let resp = dispatcher.handle_request(
            &auth,
            kg_rpc::JsonRpcRequest {
                jsonrpc: kg_rpc::JSONRPC_VERSION.to_owned(),
                id: Some(json!(*rpc_id)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        *rpc_id += 1;
        resp.result.expect("RPC result")
    };

    for turn in 0..30 {
        let ts = t0 + (turn as i64) * 300_000;
        let next = call_at(
            ts,
            kg_rpc::METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1"
            }),
            &mut rpc_id,
        );
        rev += 1;
        let serialized = serde_json::to_string(&next).unwrap();
        assert!(
            !serialized.contains("support_lps")
                && !serialized.contains("prereq_lps")
                && !serialized.contains("prereq_any_of"),
            "pre-close leak on turn {turn}: {serialized}"
        );

        let channel = next["activity_channel"].as_str().unwrap();
        if channel == "vocab_standalone" {
            saw_vocab_drill = true;
            let cue = next["prompt"]["cue_code"].as_str().unwrap();
            let vocab_item = pack_doc["vocab_items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["prompt_token"] == cue)
                .expect("matching vocab item");
            let v_lp = vocab_item["lp_id"].as_str().unwrap();
            assert!(
                known_lps.contains(v_lp),
                "vocab drill dealt unintroduced LP {v_lp} on turn {turn}"
            );
            let ans = vocab_item["canonical_display"].as_str().unwrap();
            let sub = call_at(
                ts + 1_000,
                kg_rpc::METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": ans
                }),
                &mut rpc_id,
            );
            rev += 1;
            assert_eq!(sub["completed"], true);
            continue;
        }

        assert_eq!(channel, "sentence_production");
        let deal_mode = next["deal_mode"].as_str().unwrap();
        if turn == 0 {
            assert_eq!(deal_mode, "teach", "Day-1 Turn 1 must start on Teach");
        }
        if deal_mode == "teach" {
            let prac = call_at(
                ts + 1_000,
                kg_rpc::METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1"
                }),
                &mut rpc_id,
            );
            rev += 1;
            let p_ser = serde_json::to_string(&prac).unwrap();
            assert!(
                !p_ser.contains("support_lps")
                    && !p_ser.contains("prereq_lps")
                    && !p_ser.contains("prereq_any_of")
            );
            let prompt_str = prac["prompt"]["prompt"].as_str().unwrap();
            let meta = meta_by_prompt
                .get(prompt_str)
                .unwrap_or_else(|| panic!("unknown prompt {prompt_str:?}"));
            for dep in &meta.support_lps {
                assert!(
                    known_lps.contains(dep),
                    "turn {turn} ({}) required untaught support_lp {dep}",
                    meta.target_lp
                );
            }
            if !meta.prereq_any_of.is_empty() {
                assert!(
                    meta.prereq_any_of
                        .iter()
                        .any(|branch| branch.iter().all(|dep| known_lps.contains(dep))),
                    "turn {turn} ({}) had no satisfied prereq_any_of branch: {:?}",
                    meta.target_lp,
                    meta.prereq_any_of
                );
            }
            let close = call_at(
                ts + 2_000,
                kg_rpc::METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": meta.answer
                }),
                &mut rpc_id,
            );
            rev += 1;
            assert_eq!(close["completed"], true);
            for ev in close["closure_evidence"].as_array().unwrap() {
                if ev["kind"] != "exposed_only" {
                    known_lps.insert(ev["lp_id"].as_str().unwrap().to_owned());
                }
            }
            known_lps.insert(meta.target_lp.to_owned());
        } else {
            let prompt_str = next["prompt"]["prompt"].as_str().unwrap();
            let meta = meta_by_prompt
                .get(prompt_str)
                .unwrap_or_else(|| panic!("unknown prompt {prompt_str:?}"));
            for dep in &meta.support_lps {
                assert!(
                    known_lps.contains(dep),
                    "turn {turn} review/practice ({}) required untaught support_lp {dep}",
                    meta.target_lp
                );
            }
            let close = call_at(
                ts + 2_000,
                kg_rpc::METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": meta.answer
                }),
                &mut rpc_id,
            );
            rev += 1;
            assert_eq!(close["completed"], true);
            for ev in close["closure_evidence"].as_array().unwrap() {
                if ev["kind"] != "exposed_only" {
                    known_lps.insert(ev["lp_id"].as_str().unwrap().to_owned());
                }
            }
            known_lps.insert(meta.target_lp.to_owned());
        }
    }
    assert!(
        saw_vocab_drill,
        "expected standalone vocab drill to interleave cleanly during 30-turn Day-1 session"
    );
}

#[test]
fn build_pack_compiles_register_mismatch_realizations_and_rejects_end_to_end() {
    use kg_grade::{
        GradeSession, RealizationLattice, RegisterPolicy, SessionStatus, SlotSpec, TurnOutcome,
    };

    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = repo_root().join("data/staged");
    let out_path = tmp.path().join("pack.json");

    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: Value = serde_json::from_slice(&res.stdout).expect("parse summary");
    assert_eq!(summary["item_count"], 11573);
    assert_eq!(summary["false_nm_completions"], 0);

    let raw_bytes = fs::read(&out_path).expect("read compiled pack");
    let pack_doc: Value = serde_json::from_slice(&raw_bytes).expect("parse pack JSON");
    let items = pack_doc["items"].as_array().expect("items array");

    let mut covered_items = 0usize;
    let mut source1_items = 0usize;
    let mut source2_items = 0usize;

    for item in items {
        let sid = item["id"].as_str().unwrap();
        let lattice: RealizationLattice =
            serde_json::from_value(item["lattice"].clone()).expect("deserialize lattice");
        let RegisterPolicy::Required { required, .. } = lattice.register_policy else {
            continue;
        };

        let mut ordered_slots: Vec<&SlotSpec> = lattice.slots.iter().collect();
        ordered_slots.sort_by_key(|s| s.display_order);
        let canon_displays: Vec<&str> = ordered_slots
            .iter()
            .map(|slot| {
                slot.realizations
                    .iter()
                    .find(|r| !r.is_contrast_near_miss)
                    .map(|r| r.canonical_display.as_str())
                    .unwrap_or("")
            })
            .collect();

        let mut has_opp = false;
        let mut has_s1 = false;
        let mut has_s2 = false;
        for (slot_pos, slot) in ordered_slots.iter().enumerate() {
            for real in &slot.realizations {
                if real.is_contrast_near_miss {
                    continue;
                }
                let Some(actual_reg) = real.register else {
                    continue;
                };
                if actual_reg == required {
                    continue;
                }
                has_opp = true;
                if real.id.0.contains("_reg_nm_") {
                    has_s1 = true;
                } else if real.id.0.contains("_reg_morph") {
                    has_s2 = true;
                }

                for surf in &real.accepted_surfaces {
                    let mut single = GradeSession::new(lattice.clone()).expect("GradeSession");
                    let single_turn = single.submit(surf);
                    assert_eq!(
                        single_turn.status,
                        SessionStatus::InProgress,
                        "{sid}: opposite-register surface {surf:?} falsely completed session"
                    );
                    assert!(
                        single.filled_slots().is_empty(),
                        "{sid}: opposite-register surface {surf:?} filled a slot"
                    );
                    assert!(
                        matches!(
                            single_turn.outcome,
                            TurnOutcome::RejectedRegisterMismatch {
                                required: r,
                                actual: a,
                                ..
                            } if r == required && a == actual_reg
                        ),
                        "{sid}: expected RejectedRegisterMismatch({required:?}, {actual_reg:?}) for {surf:?}, got {:?}",
                        single_turn.outcome
                    );

                    if ordered_slots.len() >= 2 {
                        let mut full = String::new();
                        for (i, disp) in canon_displays.iter().enumerate() {
                            if i == slot_pos {
                                full.push_str(surf);
                            } else {
                                full.push_str(disp);
                            }
                        }
                        full.push_str(&lattice.terminal_punctuation);
                        let mut multi = GradeSession::new(lattice.clone()).expect("GradeSession");
                        let multi_turn = multi.submit(&full);
                        assert_eq!(
                            multi_turn.status,
                            SessionStatus::InProgress,
                            "{sid}: full opposite-register sentence {full:?} falsely completed"
                        );
                        assert!(
                            multi.filled_slots().is_empty(),
                            "{sid}: full opposite-register sentence {full:?} filled a slot"
                        );
                        assert!(
                            matches!(
                                multi_turn.outcome,
                                TurnOutcome::RejectedRegisterMismatch {
                                    required: r,
                                    actual: a,
                                    ..
                                } if r == required && a == actual_reg
                            ),
                            "{sid}: expected RejectedRegisterMismatch({required:?}, {actual_reg:?}) for {full:?}, got {:?}",
                            multi_turn.outcome
                        );
                    }
                }
            }
        }
        if has_opp {
            covered_items += 1;
        }
        if has_s1 {
            source1_items += 1;
        }
        if has_s2 {
            source2_items += 1;
        }
    }

    assert!(
        covered_items >= 1000,
        "expected >= 1000 register-mismatch covered items, got {covered_items}"
    );
    assert!(
        source1_items >= 7,
        "expected >= 7 Source 1 items, got {source1_items}"
    );
    assert!(
        source2_items >= 800,
        "expected >= 800 Source 2 items, got {source2_items}"
    );

    // Live RPC end-to-end verification on extracted real compiled items via `kg rpc --engine core`.
    let rpc_cases: &[(&str, &[&str], &str, &str, &str)] = &[
        (
            "st:disc.arigatou-gozaimasu/intro",
            &["ありがとう", "arigatou"],
            "ありがとうございます",
            "polite",
            "casual",
        ),
        (
            "st:disc.arigatou-gozaimasu/delayed_1",
            &["ありがとう", "先生、ありがとう"],
            "先生、ありがとうございます",
            "polite",
            "casual",
        ),
        (
            "st:exc.iku.plain-past/intro",
            &["行きました", "いきました"],
            "行った",
            "casual",
            "polite",
        ),
        (
            "st:lex.nomu.drink/intro",
            &["飲みます", "nomimasu"],
            "飲む",
            "casual",
            "polite",
        ),
    ];

    for (case_idx, (target_id, bad_inputs, good_input, expected_reg, detected_reg)) in
        rpc_cases.iter().enumerate()
    {
        let mut item = items
            .iter()
            .find(|it| it["id"] == *target_id)
            .unwrap_or_else(|| panic!("missing compiled item {target_id}"))
            .clone();
        if let Some(obj) = item.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        let mini_pack = json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": [item],
        });
        let mini_path = tmp.path().join(format!("mini_pack_{case_idx}.json"));
        fs::write(&mini_path, serde_json::to_vec(&mini_pack).unwrap()).expect("write mini pack");

        let mut reqs = vec![
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }
            }),
        ];
        let mut rev = 2u64;
        let mut id = 3u64;
        for bad in *bad_inputs {
            reqs.push(json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": bad }
            }));
            rev += 1;
            id += 1;
        }
        reqs.push(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "attempt.submit",
            "params": { "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": good_input }
        }));

        let db_path = tmp.path().join(format!("reg-mismatch-rpc-{case_idx}.redb"));
        let rpc_res = send_rpc_ndjson(
            &[
                "--state-db",
                db_path.to_str().unwrap(),
                "--profile",
                "reg-mismatch-e2e",
                "--engine",
                "core",
                "--pack",
                mini_path.to_str().unwrap(),
            ],
            &reqs,
        );
        assert_eq!(rpc_res.len(), reqs.len());
        for (bad_idx, bad_input) in bad_inputs.iter().enumerate() {
            let r = &rpc_res[2 + bad_idx]["result"];
            assert_eq!(r["accepted"], false, "{target_id} ({bad_input}): {r}");
            assert_eq!(r["completed"], false, "{target_id} ({bad_input}): {r}");
            assert_eq!(
                r["feedback_code"], "REJECT_REGISTER_MISMATCH",
                "{target_id} ({bad_input}): {r}"
            );
            assert_eq!(
                r["expected_register"], *expected_reg,
                "{target_id} ({bad_input}): {r}"
            );
            assert_eq!(
                r["detected_register"], *detected_reg,
                "{target_id} ({bad_input}): {r}"
            );
            assert_eq!(
                r["placed_fragments"],
                json!([]),
                "{target_id} ({bad_input}): {r}"
            );
        }
        let final_r = &rpc_res[2 + bad_inputs.len()]["result"];
        assert_eq!(final_r["completed"], true, "{target_id} repair: {final_r}");
    }
}

#[test]
fn teach_headline_expands_bound_stems_and_te_prefixes() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");
    let pack = json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "synth-teach",
        "edition": "unratified",
        "rubric_eligible": false,
        "staging_status": "draft_staged_ai_triaged_not_ratified",
        "learning_points": [
            {
                "id": "lp:gram.te-iru.progressive",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "SYNTH_TE_IRU_EXPLANATION",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": "st:synth.te-iru/intro",
                        "role": "intro",
                        "japanese": "食べています。",
                        "reading": "たべています",
                        "prompt_en": "SYNTH_TE_IRU_INTRO",
                        "idiomatic": "Eating.",
                        "literal": "Eating.",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED.IRU"], "host_slots": ["PRED.TE"] },
                        "slots": [
                            { "slot": "PRED.TE", "text": "食べて", "reading": "たべて", "span": [0, 3], "lps": ["lp:lex.taberu.eat"], "form_lps": ["lp:morph.te-form.ichidan"] },
                            { "slot": "PRED.IRU", "text": "い", "reading": "い", "span": [3, 4], "lps": ["lp:gram.te-iru.progressive", "lp:morph.polite-nonpast.ichidan"], "form_lps": [] },
                            { "slot": "PRED.POL", "text": "ます", "reading": "ます", "span": [4, 6], "lps": ["lp:morph.polite-nonpast.ichidan"], "form_lps": [] }
                        ],
                        "valid_alternatives": []
                    },
                    {
                        "id": "st:synth.te-iru/probe",
                        "role": "probe",
                        "japanese": "友達が呼んでいます。",
                        "reading": "ともだちがよんでいます",
                        "prompt_en": "SYNTH_TE_IRU_PROBE",
                        "idiomatic": "A friend is calling.",
                        "literal": "Friend is calling.",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED.IRU"], "host_slots": ["PRED.TE"] },
                        "slots": [
                            { "slot": "SUBJ.N", "text": "友達", "reading": "ともだち", "span": [0, 2], "lps": ["lp:lex.tomodachi.friend"], "form_lps": [] },
                            { "slot": "SUBJ.P", "text": "が", "reading": "が", "span": [2, 3], "lps": ["lp:gram.ga.subject"], "form_lps": [] },
                            { "slot": "PRED.TE", "text": "呼んで", "reading": "よんで", "span": [3, 6], "lps": ["lp:lex.yobu.call"], "form_lps": ["lp:morph.plain-past.godan-nu-bu-mu"] },
                            { "slot": "PRED.IRU", "text": "い", "reading": "い", "span": [6, 7], "lps": ["lp:gram.te-iru.progressive", "lp:morph.polite-nonpast.ichidan"], "form_lps": [] },
                            { "slot": "PRED.POL", "text": "ます", "reading": "ます", "span": [7, 9], "lps": ["lp:morph.polite-nonpast.ichidan"], "form_lps": [] }
                        ],
                        "valid_alternatives": []
                    },
                    {
                        "id": "st:synth.te-iru/delayed_1",
                        "role": "delayed_1",
                        "japanese": "本を読んでる。",
                        "reading": "ほんをよんでる",
                        "prompt_en": "SYNTH_TE_IRU_CASUAL",
                        "idiomatic": "Reading a book.",
                        "literal": "Book reading.",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "plain",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED.IRU"], "host_slots": ["PRED.TE"] },
                        "slots": [
                            { "slot": "OBJ.N", "text": "本", "reading": "ほん", "span": [0, 1], "lps": ["lp:lex.hon.book"], "form_lps": [] },
                            { "slot": "OBJ.P", "text": "を", "reading": "を", "span": [1, 2], "lps": ["lp:gram.wo.direct-object"], "form_lps": [] },
                            { "slot": "PRED.TE", "text": "読んで", "reading": "よんで", "span": [2, 5], "lps": ["lp:lex.yomu.read"], "form_lps": ["lp:morph.plain-past.godan-nu-bu-mu"] },
                            { "slot": "PRED.IRU", "text": "る", "reading": "る", "span": [5, 6], "lps": ["lp:gram.te-iru.progressive"], "form_lps": [] }
                        ],
                        "valid_alternatives": []
                    }
                ]
            },
            {
                "id": "lp:morph.renyou.stem.ichidan",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "SYNTH_RENYOU_EXPLANATION",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": "st:synth.renyou/intro",
                        "role": "intro",
                        "japanese": "食べます。",
                        "reading": "たべます",
                        "prompt_en": "SYNTH_RENYOU_INTRO",
                        "idiomatic": "Eat.",
                        "literal": "Eat.",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED.STEM"], "host_slots": ["PRED.POL"] },
                        "slots": [
                            { "slot": "PRED.STEM", "text": "食べ", "reading": "たべ", "span": [0, 2], "lps": ["lp:lex.taberu.eat", "lp:morph.renyou.stem.ichidan"], "form_lps": [] },
                            { "slot": "PRED.POL", "text": "ます", "reading": "ます", "span": [2, 4], "lps": ["lp:morph.polite-nonpast.ichidan"], "form_lps": [] }
                        ],
                        "valid_alternatives": []
                    },
                    {
                        "id": "st:synth.renyou/probe",
                        "role": "probe",
                        "japanese": "寝ます。",
                        "reading": "ねます",
                        "prompt_en": "SYNTH_RENYOU_PROBE",
                        "idiomatic": "Sleep.",
                        "literal": "Sleep.",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED.STEM"], "host_slots": ["PRED.POL"] },
                        "slots": [
                            { "slot": "PRED.STEM", "text": "寝", "reading": "ね", "span": [0, 1], "lps": ["lp:lex.neru.sleep", "lp:morph.renyou.stem.ichidan"], "form_lps": [] },
                            { "slot": "PRED.POL", "text": "ます", "reading": "ます", "span": [1, 3], "lps": ["lp:morph.polite-nonpast.ichidan"], "form_lps": [] }
                        ],
                        "valid_alternatives": []
                    }
                ]
            }
        ]
    });
    write_minimal_staged_pack(&staged_dir, "synth-teach", &pack);
    let out_path = tmp.path().join("pack.json");
    let out = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        out.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let compiled: Value =
        serde_json::from_slice(&fs::read(&out_path).expect("read compiled pack")).unwrap();
    let items = compiled["items"].as_array().unwrap();

    let intro = items
        .iter()
        .find(|i| i["id"] == "st:synth.te-iru/intro")
        .unwrap();
    assert_eq!(intro["target_surface"], "でいます");
    assert_ne!(intro["target_surface"], "い");
    assert_eq!(intro["example_ja"], "友達が呼んでいます。");
    assert_eq!(intro["target_ruby"], json!([{ "text": "でいます" }]));
    assert!(intro["example_ja"]
        .as_str()
        .unwrap()
        .contains(intro["target_surface"].as_str().unwrap()));

    let probe = items
        .iter()
        .find(|i| i["id"] == "st:synth.te-iru/probe")
        .unwrap();
    assert_eq!(probe["target_surface"], "ています");
    assert_eq!(probe["example_ja"], "食べています。");
    assert_eq!(probe["target_ruby"], json!([{ "text": "ています" }]));
    assert!(probe["example_ja"]
        .as_str()
        .unwrap()
        .contains(probe["target_surface"].as_str().unwrap()));

    // Renyou stem LPs deliberately isolate the verb stem rather than swallowing ます.
    let renyou_probe = items
        .iter()
        .find(|i| i["id"] == "st:synth.renyou/probe")
        .unwrap();
    assert_eq!(renyou_probe["target_surface"], "食べ");
    assert_eq!(
        renyou_probe["target_ruby"],
        json!([{ "text": "食", "reading": "た" }, { "text": "べ" }])
    );
}

#[test]
fn build_pack_desu_casual_distinguishes_hiragana_non_i_adj_from_true_i_adj() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");

    let make_desu_sent = |sid: &str, lp_id: &str, text: &str, reading: &str| -> Value {
        json!({
            "id": sid,
            "role": "intro",
            "japanese": format!("{text}です。"),
            "reading": format!("{reading}です。"),
            "prompt_en": format!("PROMPT_{sid}"),
            "idiomatic": format!("IDIOM_{sid}"),
            "literal": format!("LIT_{sid}"),
            "register": {
                "honorific": "none",
                "channel": "spoken",
                "formality": "neutral",
                "politeness": "polite",
                "policy": "required"
            },
            "evidence": { "optional_slots": [], "target_slots": ["PRED"], "host_slots": ["COP"] },
            "slots": [
                {
                    "slot": "PRED",
                    "text": text,
                    "reading": reading,
                    "span": [0, text.chars().count()],
                    "lps": [lp_id],
                    "form_lps": []
                },
                {
                    "slot": "COP",
                    "text": "です",
                    "reading": "です",
                    "span": [text.chars().count(), text.chars().count() + 2],
                    "lps": ["lp:gram.desu.polite-copula"],
                    "form_lps": []
                }
            ],
            "valid_alternatives": []
        })
    };

    let pack = json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "synth-nb3",
        "edition": "unratified",
        "rubric_eligible": false,
        "staging_status": "draft_staged_ai_triaged_not_ratified",
        "learning_points": [
            {
                "id": "lp:lex.kirei.pretty",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "EXP",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    make_desu_sent("st:nb3/kirei", "lp:lex.kirei.pretty", "きれい", "きれい"),
                    make_desu_sent("st:nb3/kirai", "lp:lex.kirei.pretty", "嫌い", "きらい"),
                    make_desu_sent("st:nb3/keitai", "lp:lex.kirei.pretty", "けいたい", "けいたい"),
                    make_desu_sent("st:nb3/butai", "lp:lex.kirei.pretty", "ぶたい", "ぶたい"),
                    make_desu_sent("st:nb3/sensei", "lp:lex.kirei.pretty", "せんせい", "せんせい"),
                    make_desu_sent("st:nb3/kurai_part", "lp:lex.kirei.pretty", "くらい", "くらい"),
                    make_desu_sent("st:nb3/kurai_adj", "lp:lex.kirei.pretty", "暗い", "くらい"),
                    make_desu_sent("st:nb3/tsumetai", "lp:lex.kirei.pretty", "冷たい", "つめたい")
                ]
            }
        ]
    });
    write_minimal_staged_pack(&staged_dir, "synth-nb3", &pack);
    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let compiled: Value =
        serde_json::from_slice(&fs::read(&out_path).expect("read compiled pack")).unwrap();
    let items = compiled["items"].as_array().unwrap();
    let opp_surfaces = |sid: &str| -> Vec<String> {
        let item = items.iter().find(|i| i["id"] == sid).unwrap();
        let mut out = Vec::new();
        for slot in item["lattice"]["slots"].as_array().unwrap() {
            for real in slot["realizations"].as_array().unwrap() {
                if real["register"].as_str() == Some("casual") {
                    for s in real["accepted_surfaces"].as_array().unwrap() {
                        out.push(s.as_str().unwrap().to_owned());
                    }
                }
            }
        }
        out
    };

    for (sid, expected_casual_da) in [
        ("st:nb3/kirei", true),
        ("st:nb3/kirai", true),
        ("st:nb3/keitai", true),
        ("st:nb3/butai", true),
        ("st:nb3/sensei", true),
        ("st:nb3/kurai_part", true),
        ("st:nb3/kurai_adj", false),
        ("st:nb3/tsumetai", false),
    ] {
        let surfs = opp_surfaces(sid);
        if expected_casual_da {
            assert!(
                surfs.iter().any(|s| s == "だ"),
                "{sid}: expected casual opposite-register copula \"だ\", got {surfs:?}"
            );
        } else {
            assert!(
                surfs.is_empty(),
                "{sid}: true i-adjective + です must not emit casual \"だ\", got {surfs:?}"
            );
        }
    }
}

#[test]
fn build_pack_without_prose_ruby_preserves_canonical_pack_sha256() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");
    copy_dir_recursive(&repo_root().join("data/staged"), &staged_dir);
    let copied_pr = staged_dir.join("prose-ruby.json");
    if copied_pr.exists() {
        fs::remove_file(&copied_pr).expect("remove copied prose-ruby.json");
    }
    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: Value = serde_json::from_slice(&res.stdout).expect("parse build-pack summary");
    assert_eq!(summary["edition_id"], "v1.1.0");
    assert_eq!(summary["rubric_eligible"], true);
    assert_eq!(
        summary["pack_sha256"],
        "e6a5e3940ca5ebf7e336168ad139816f032786d08d374d3b0d222b5c2d284c11"
    );
    let compiled_raw = fs::read_to_string(&out_path).expect("read compiled pack");
    assert!(!compiled_raw.contains("explanation_ruby"));
    assert!(!compiled_raw.contains("hint_ruby"));
    assert!(!compiled_raw.contains("near_miss_hints_ruby"));
    assert!(!compiled_raw.contains("off_target_notes_ruby"));
    let compiled: Value = serde_json::from_str(&compiled_raw).expect("parse compiled pack");
    let items = compiled["items"].as_array().expect("items array");
    assert_eq!(items.len(), 11573);
    assert!(
        items
            .iter()
            .all(|it| it.get("self_teach_example").is_some()),
        "all 11,201 items must carry self_teach_example"
    );
}

#[test]
fn build_pack_default_staged_prose_ruby_compiles_deterministically() {
    let staged_dir = repo_root().join("data/staged");
    assert!(
        staged_dir.join("prose-ruby.json").exists(),
        "data/staged/prose-ruby.json must be staged"
    );
    let tmp = TempDir::new().expect("tempdir");
    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack with default staged prose-ruby.json failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: Value = serde_json::from_slice(&res.stdout).expect("parse build-pack summary");
    assert_eq!(summary["edition_id"], "v1.1.0");
    assert_eq!(summary["rubric_eligible"], true);
    assert_eq!(
        summary["pack_sha256"],
        "82e241b4b8da89122ce1cb146084804bd053e8a78c45b11bfc6e45a3a9b89cb0"
    );
    let compiled: Value =
        serde_json::from_slice(&fs::read(&out_path).expect("read compiled pack")).unwrap();
    let items = compiled["items"].as_array().expect("items array");
    let expl_count = items
        .iter()
        .filter(|it| it.get("explanation_ruby").is_some())
        .count();
    let hint_count = items
        .iter()
        .filter(|it| it.get("hint_ruby").is_some())
        .count();
    let nm_ruby_count: usize = items
        .iter()
        .filter_map(|it| it.get("near_miss_hints_ruby").and_then(Value::as_object))
        .flat_map(|by_slot| by_slot.values())
        .filter_map(Value::as_object)
        .map(|by_surf| by_surf.len())
        .sum();
    assert_eq!(expl_count, 10914);
    assert_eq!(hint_count, 2706);
    assert_eq!(nm_ruby_count, 6115);
    assert_eq!(items.len(), 11573);
    for it in items {
        let ste = it
            .get("self_teach_example")
            .unwrap_or_else(|| panic!("missing self_teach_example on {}", it["id"]));
        assert!(ste["example"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(!it["answer"].as_str().unwrap_or("").is_empty());
        let ans_ruby_text: String = it["answer_ruby"]
            .as_array()
            .expect("answer_ruby")
            .iter()
            .map(|seg| seg["text"].as_str().unwrap())
            .collect();
        assert_eq!(ans_ruby_text, it["answer"].as_str().unwrap());
    }
}

#[test]
fn near_miss_hints_ruby_resolves_entries_and_skips_missing_without_consuming_contextual() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");

    let pack = json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "synth-nm-ruby",
        "edition": "unratified",
        "rubric_eligible": false,
        "staging_status": "draft_staged_ai_triaged_not_ratified",
        "learning_points": [
            {
                "id": "lp:lex.nmruby.alpha",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "Pure English explanation.",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [
                    {
                        "against": "st:nmruby/a1",
                        "japanese": "飲みます。",
                        "reading": "のみます。",
                        "expected_target_evidence": "unaided_error",
                        "fails_lps": ["lp:lex.nmruby.alpha"],
                        "why": "Use 食べる here."
                    },
                    {
                        "against": "st:nmruby/a1",
                        "japanese": "みます。",
                        "reading": "みます。",
                        "expected_target_evidence": "unaided_error",
                        "fails_lps": ["lp:lex.nmruby.alpha"],
                        "why": "Missing entry 飛ぶ here."
                    }
                ],
                "sentences": [
                    {
                        "id": "st:nmruby/a1",
                        "role": "intro",
                        "japanese": "行きます。",
                        "reading": "いきます。",
                        "prompt_en": "Go.",
                        "idiomatic": "Go.",
                        "literal": "Go.",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED"], "host_slots": [] },
                        "slots": [
                            {
                                "slot": "PRED",
                                "text": "行きます",
                                "reading": "いきます",
                                "span": [0, 4],
                                "lps": ["lp:lex.nmruby.alpha"],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            }
        ]
    });
    write_minimal_staged_pack(&staged_dir, "synth-nm-ruby", &pack);

    // Contextual override targeting `飛ぶ` on `hint` must NOT be used for `near_miss_hint`,
    // and missing `飛` must skip `near_miss_hints_ruby` cleanly instead of failing `build-pack`.
    let pr_path = tmp.path().join("prose-ruby.json");
    fs::write(
        &pr_path,
        serde_json::to_vec_pretty(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": {
                "食べる": [
                    { "text": "食", "reading": "た" },
                    { "text": "べる" }
                ]
            },
            "contextual": {}
        }))
        .unwrap(),
    )
    .unwrap();

    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--prose-ruby",
            pr_path.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack must skip missing kanji in near_miss_hints: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let compiled: Value = serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
    let nm_ruby = &compiled["items"][0]["near_miss_hints_ruby"]["s0_pred"];
    assert_eq!(
        nm_ruby["のみます"],
        json!([
            { "text": "Use " },
            { "text": "食", "reading": "た" },
            { "text": "べる here." }
        ])
    );
    assert!(nm_ruby.get("みます").is_none());
}

#[test]
fn build_pack_with_prose_ruby_resolves_entries_and_contextual_overrides() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");

    let expl_a = "Compare 方 (direction) and 〜直し方 (method) with お湯.";
    let hint_a1_lit = "Went home.";
    let hint_a1_summary = "行った is irregular.";
    let hint_a1_full = format!("{hint_a1_lit} — {hint_a1_summary}");
    let expl_b = "Pure English explanation with no kanji.";
    let hint_b1_lit = "Pure English hint.";

    let pack = json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "synth-pr",
        "edition": "unratified",
        "rubric_eligible": false,
        "staging_status": "draft_staged_ai_triaged_not_ratified",
        "learning_points": [
            {
                "id": "lp:lex.pr.alpha",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": expl_a,
                "production_contrast": { "summary": hint_a1_summary },
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": "st:pr/a1",
                        "role": "intro",
                        "japanese": "行きました。",
                        "reading": "いきました。",
                        "prompt_en": "Went.",
                        "idiomatic": hint_a1_lit,
                        "literal": hint_a1_lit,
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED"], "host_slots": [] },
                        "slots": [
                            {
                                "slot": "PRED",
                                "text": "行きました",
                                "reading": "いきました",
                                "span": [0, 5],
                                "lps": ["lp:lex.pr.alpha"],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            },
            {
                "id": "lp:lex.pr.beta",
                "band": "N5",
                "root": false,
                "status": "staged_pending_independent_review",
                "explanation": expl_b,
                "prereqs": { "any_of": ["lp:lex.pr.alpha"] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": "st:pr/b1",
                        "role": "intro",
                        "japanese": "みます。",
                        "reading": "みます。",
                        "prompt_en": "Look.",
                        "idiomatic": hint_b1_lit,
                        "literal": hint_b1_lit,
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "required"
                        },
                        "evidence": { "optional_slots": [], "target_slots": ["PRED"], "host_slots": [] },
                        "slots": [
                            {
                                "slot": "PRED",
                                "text": "みます",
                                "reading": "みます",
                                "span": [0, 3],
                                "lps": ["lp:lex.pr.beta"],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            }
        ]
    });
    write_minimal_staged_pack(&staged_dir, "synth-pr", &pack);

    let expl_a_sha = sha256_hex(expl_a.as_bytes());
    let hint_a1_sha = sha256_hex(hint_a1_full.as_bytes());
    let prose_ruby = json!({
        "schema": "kotogram-prose-ruby/v1",
        "entries": {
            "直し": [
                { "text": "直", "reading": "なお" },
                { "text": "し" }
            ],
            "お湯": [
                { "text": "お" },
                { "text": "湯", "reading": "ゆ" }
            ]
        },
        "contextual": {
            "lp:lex.pr.alpha": [
                {
                    "field": "explanation",
                    "item_id": null,
                    "sha256": expl_a_sha,
                    "run_occurrence_idx": 0,
                    "surface_occurrence_idx": 0,
                    "surface": "方",
                    "segments": [{ "text": "方", "reading": "ほう" }]
                },
                {
                    "field": "explanation",
                    "item_id": null,
                    "sha256": expl_a_sha,
                    "run_occurrence_idx": 1,
                    "surface_occurrence_idx": 0,
                    "surface": "方",
                    "segments": [{ "text": "方", "reading": "かた" }]
                },
                {
                    "field": "hint",
                    "item_id": "st:pr/a1",
                    "sha256": hint_a1_sha,
                    "run_occurrence_idx": 0,
                    "surface_occurrence_idx": 0,
                    "surface": "行った",
                    "segments": [
                        { "text": "行", "reading": "い" },
                        { "text": "った" }
                    ]
                }
            ]
        },
        "provenance": {
            "generator": "synthetic-test",
            "entry_sources": {
                "直し": { "source": "staged_unambiguous", "occurrence_count": 1 },
                "お湯": { "source": "curated", "occurrence_count": 1 }
            }
        }
    });
    let explicit_pr_path = tmp.path().join("custom-prose-ruby.json");
    fs::write(
        &explicit_pr_path,
        serde_json::to_vec_pretty(&prose_ruby).unwrap(),
    )
    .unwrap();

    // 1. Explicit `--prose-ruby <PATH>` resolves everything accurately and skips non-kanji prose.
    let out_explicit = tmp.path().join("pack-explicit.json");
    let res1 = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--prose-ruby",
            explicit_pr_path.to_str().unwrap(),
            "--out",
            out_explicit.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res1.status.success(),
        "build-pack with --prose-ruby failed: {}",
        String::from_utf8_lossy(&res1.stderr)
    );
    let compiled: Value =
        serde_json::from_slice(&fs::read(&out_explicit).expect("read compiled")).unwrap();
    let items = compiled["items"].as_array().unwrap();
    let item_a = items.iter().find(|i| i["id"] == "st:pr/a1").unwrap();
    let item_b = items.iter().find(|i| i["id"] == "st:pr/b1").unwrap();

    assert_eq!(
        item_a["explanation_ruby"],
        json!([
            { "text": "Compare " },
            { "text": "方", "reading": "ほう" },
            { "text": " (direction) and 〜" },
            { "text": "直", "reading": "なお" },
            { "text": "し" },
            { "text": "方", "reading": "かた" },
            { "text": " (method) with お" },
            { "text": "湯", "reading": "ゆ" },
            { "text": "." }
        ])
    );
    assert_eq!(
        item_a["hint_ruby"],
        json!([
            { "text": "Went home. — " },
            { "text": "行", "reading": "い" },
            { "text": "った is irregular." }
        ])
    );
    assert!(item_b.get("explanation_ruby").is_none());
    assert!(item_b.get("hint_ruby").is_none());

    // 2. Default `<staged-dir>/prose-ruby.json` discovery produces byte-identical output.
    fs::copy(&explicit_pr_path, staged_dir.join("prose-ruby.json")).unwrap();
    let out_default = tmp.path().join("pack-default.json");
    let res2 = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_default.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res2.status.success(),
        "build-pack with default staged prose-ruby.json failed: {}",
        String::from_utf8_lossy(&res2.stderr)
    );
    assert_eq!(
        fs::read(&out_explicit).unwrap(),
        fs::read(&out_default).unwrap()
    );
}

#[test]
fn build_pack_with_prose_ruby_fails_closed_on_missing_malformed_or_stale_entries() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");

    let mut base_pack = minimal_unratified_content_pack();
    base_pack["learning_points"][0]["explanation"] = json!("Use 飛ぶ here.");
    write_minimal_staged_pack(&staged_dir, "synth", &base_pack);

    let out_path = tmp.path().join("pack.json");

    // 1. Missing kanji run fails closed with lp_id, item_id/field, and surface.
    let missing_pr = tmp.path().join("missing.json");
    fs::write(
        &missing_pr,
        serde_json::to_vec(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": {},
            "contextual": {}
        }))
        .unwrap(),
    )
    .unwrap();
    let err1 = assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                missing_pr.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "missing prose-ruby entry",
    );
    assert!(err1.contains("lp:lex.synth.alpha"), "stderr={err1}");
    assert!(err1.contains("explanation"), "stderr={err1}");
    assert!(err1.contains("飛"), "stderr={err1}");

    // 2. Malformed concat(seg.text) != surface fails closed.
    let bad_concat_pr = tmp.path().join("bad-concat.json");
    fs::write(
        &bad_concat_pr,
        serde_json::to_vec(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": {
                "飛ぶ": [{ "text": "とぶ" }]
            },
            "contextual": {}
        }))
        .unwrap(),
    )
    .unwrap();
    let err2 = assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                bad_concat_pr.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "malformed concat prose-ruby entry",
    );
    assert!(err2.contains("飛ぶ"), "stderr={err2}");

    // 3. Stale contextual sha256 fails closed.
    let stale_pr = tmp.path().join("stale.json");
    fs::write(
        &stale_pr,
        serde_json::to_vec(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": {},
            "contextual": {
                "lp:lex.synth.alpha": [{
                    "field": "explanation",
                    "item_id": null,
                    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                    "run_occurrence_idx": 0,
                    "surface": "飛ぶ",
                    "segments": [
                        { "text": "飛", "reading": "と" },
                        { "text": "ぶ" }
                    ]
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let err3 = assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                stale_pr.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "stale sha256 contextual entry",
    );
    assert!(err3.contains("sha256 mismatch"), "stderr={err3}");

    // 4. Explicit nonexistent --prose-ruby fails closed.
    let nonexistent = tmp.path().join("does-not-exist.json");
    assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                nonexistent.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "nonexistent --prose-ruby",
    );
}

#[test]
fn build_pack_with_prose_ruby_fails_closed_on_unconsumed_or_explanation_scoped_contextual_overrides(
) {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");

    let mut base_pack = minimal_unratified_content_pack();
    let expl = "Use 飛ぶ here.";
    base_pack["learning_points"][0]["explanation"] = json!(expl);
    write_minimal_staged_pack(&staged_dir, "synth", &base_pack);

    let out_path = tmp.path().join("pack.json");
    let expl_sha = sha256_hex(expl.as_bytes());
    let fly_entry = json!([
        { "text": "飛", "reading": "と" },
        { "text": "ぶ" }
    ]);

    // 1. Contextual override targeting unknown lp_id fails closed after compile pass.
    let unknown_lp_pr = tmp.path().join("unknown-lp.json");
    fs::write(
        &unknown_lp_pr,
        serde_json::to_vec(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": { "飛ぶ": fly_entry },
            "contextual": {
                "lp:lex.synth.typo": [{
                    "field": "explanation",
                    "item_id": null,
                    "sha256": expl_sha,
                    "surface": "飛ぶ",
                    "segments": fly_entry
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let err_lp = assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                unknown_lp_pr.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "unknown lp_id contextual override",
    );
    assert!(err_lp.contains("unconsumed contextual"), "stderr={err_lp}");
    assert!(err_lp.contains("lp:lex.synth.typo"), "stderr={err_lp}");
    assert!(err_lp.contains("飛ぶ"), "stderr={err_lp}");

    // 2. Contextual override targeting unknown item_id fails closed after compile pass.
    let unknown_item_pr = tmp.path().join("unknown-item.json");
    fs::write(
        &unknown_item_pr,
        serde_json::to_vec(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": { "飛ぶ": fly_entry },
            "contextual": {
                "lp:lex.synth.alpha": [{
                    "field": "hint",
                    "item_id": "st:synth/nonexistent",
                    "sha256": expl_sha,
                    "surface": "飛ぶ",
                    "segments": fly_entry
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let err_item = assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                unknown_item_pr.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "unknown item_id contextual override",
    );
    assert!(
        err_item.contains("unconsumed contextual"),
        "stderr={err_item}"
    );
    assert!(
        err_item.contains("st:synth/nonexistent"),
        "stderr={err_item}"
    );
    assert!(err_item.contains("飛ぶ"), "stderr={err_item}");

    // 3. Contextual explanation override carrying item_id != null fails at load/validation time.
    let expl_with_item_pr = tmp.path().join("expl-with-item.json");
    fs::write(
        &expl_with_item_pr,
        serde_json::to_vec(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": { "飛ぶ": fly_entry },
            "contextual": {
                "lp:lex.synth.alpha": [{
                    "field": "explanation",
                    "item_id": "st:synth/1",
                    "sha256": expl_sha,
                    "surface": "飛ぶ",
                    "segments": fly_entry
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let err_expl_item = assert_fail_closed_single_line(
        &run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                staged_dir.to_str().unwrap(),
                "--prose-ruby",
                expl_with_item_pr.to_str().unwrap(),
                "--out",
                out_path.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        ),
        "explanation override with item_id",
    );
    assert!(
        err_expl_item.contains("must not specify item_id"),
        "stderr={err_expl_item}"
    );
}

#[test]
fn build_pack_with_prose_ruby_occurrence_aware_blocks_unused_override() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");

    let mut base_pack = minimal_unratified_content_pack();
    // Run 0 is "直し方" (should resolve via `entries["直し方"]` without being blocked),
    // Run 1 is standalone "方" (occ 0 via `entries["方"]`),
    // Run 2 is standalone "方" (occ 1 via contextual override without char_span/run_occurrence_idx).
    let expl = "Compare 直し方 with 方 and 方.";
    base_pack["learning_points"][0]["explanation"] = json!(expl);
    write_minimal_staged_pack(&staged_dir, "synth", &base_pack);

    let expl_sha = sha256_hex(expl.as_bytes());
    let prose_ruby = json!({
        "schema": "kotogram-prose-ruby/v1",
        "entries": {
            "直し方": [
                { "text": "直", "reading": "なお" },
                { "text": "し" },
                { "text": "方", "reading": "かた" }
            ],
            "方": [
                { "text": "方", "reading": "ほう" }
            ]
        },
        "contextual": {
            "lp:lex.synth.alpha": [{
                "field": "explanation",
                "item_id": null,
                "sha256": expl_sha,
                "occurrence": 1,
                "surface": "方",
                "segments": [{ "text": "方", "reading": "かた" }]
            }]
        }
    });
    let pr_path = tmp.path().join("occ-aware.json");
    fs::write(&pr_path, serde_json::to_vec_pretty(&prose_ruby).unwrap()).unwrap();

    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--prose-ruby",
            pr_path.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let compiled: Value = serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
    assert_eq!(
        compiled["items"][0]["explanation_ruby"],
        json!([
            { "text": "Compare " },
            { "text": "直", "reading": "なお" },
            { "text": "し" },
            { "text": "方", "reading": "かた" },
            { "text": " with " },
            { "text": "方", "reading": "ほう" },
            { "text": " and " },
            { "text": "方", "reading": "かた" },
            { "text": "." }
        ])
    );
}

#[test]
fn noun_partial_slot_yobu_delayed1_e2e_resume_idempotency_and_placement_guard() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("compiled-pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");
    let yobu_item = items
        .iter()
        .find(|it| it["id"] == "st:lex.yobu.call/delayed_1")
        .expect("st:lex.yobu.call/delayed_1 in compiled pack")
        .clone();

    let mut mini_item = yobu_item.clone();
    if let Some(obj) = mini_item.as_object_mut() {
        obj.remove("support_lps");
        obj.remove("prereq_lps");
        obj.remove("prereq_any_of");
    }
    let mini_pack = json!({
        "schema": pack_doc["schema"],
        "edition_id": pack_doc["edition_id"],
        "rubric_eligible": false,
        "author": pack_doc["author"],
        "rubric_points": 0,
        "labels": pack_doc["labels"],
        "items": [mini_item],
    });
    let mini_path = tmp.path().join("yobu-mini.json");
    fs::write(&mini_path, serde_json::to_vec(&mini_pack).unwrap()).unwrap();

    // 1. Bare particle BEFORE noun rejected, `tomodachi` places 友達 with zero particle leak,
    //    idempotent replay matches, SIGKILL/restart `session.resume` restores partial noun,
    //    and `を` finishes the slot with iterative partial credit (NOT one-shot full credit).
    let db_part = tmp.path().join("yobu-partial.redb");
    let req_apply_noun = Uuid::new_v4();
    let r_part_1 = send_rpc_ndjson(
        &[
            "--state-db",
            db_part.to_str().unwrap(),
            "--profile",
            "yobu-partial",
            "--engine",
            "core",
            "--pack",
            mini_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "を" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.apply",
                "params": { "request_id": req_apply_noun, "session_rev": 3, "session_id": "s1", "input": "tomodachi" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "attempt.apply",
                "params": { "request_id": req_apply_noun, "session_rev": 3, "session_id": "s1", "input": "tomodachi" }
            }),
        ],
    );
    assert_eq!(r_part_1[2]["result"]["accepted"], false);
    assert_eq!(
        r_part_1[2]["result"]["feedback_code"],
        "REJECT_LONE_FRAGMENT"
    );

    let apply_noun = &r_part_1[3]["result"];
    assert_eq!(apply_noun["accepted"], true);
    assert_eq!(apply_noun["status"], "in_progress");
    assert_eq!(apply_noun["more_needed"], true);
    assert_eq!(apply_noun["feedback_code"], "SLOT_FILLED");
    assert_eq!(apply_noun["placed_fragments"], json!(["ともだち"]));
    assert_eq!(apply_noun["collapsed_partial"], "___ともだち___");
    assert_eq!(
        apply_noun["placed_fragments_ruby"],
        json!([[{ "text": "友達", "reading": "ともだち" }]])
    );
    let serialized_noun = serde_json::to_string(apply_noun).unwrap();
    assert!(
        !serialized_noun.contains('を') && !serialized_noun.contains("呼びました"),
        "pre-close partial response leaked particle or answer: {serialized_noun}"
    );
    // Idempotent replay with same request_id returns identical payload with idempotent_replay: true.
    let mut replay_expected = apply_noun.clone();
    replay_expected["idempotent_replay"] = json!(true);
    assert_eq!(r_part_1[4]["result"], replay_expected);

    // Reopen fresh process against same .redb and verify `session.resume` + completion via `を`.
    let r_part_2 = send_rpc_ndjson(
        &[
            "--state-db",
            db_part.to_str().unwrap(),
            "--profile",
            "yobu-partial",
            "--engine",
            "core",
            "--pack",
            mini_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "session.resume",
                "params": { "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1", "input": "を" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1", "input": "きのう" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1", "input": "呼びました" }
            }),
        ],
    );
    let resumed = &r_part_2[0]["result"]["active_prompt"];
    assert_eq!(resumed["placed_fragments"], json!(["ともだち"]));
    assert_eq!(resumed["collapsed_partial"], "___ともだち___");
    assert_eq!(
        resumed["placed_fragments_ruby"],
        json!([[{ "text": "友達", "reading": "ともだち" }]])
    );

    let finish_slot = &r_part_2[1]["result"];
    assert_eq!(finish_slot["accepted"], true);
    assert_eq!(finish_slot["placed_fragments"], json!(["ともだちを"]));
    assert_eq!(finish_slot["collapsed_partial"], "___ともだちを___");

    let final_partial = &r_part_2[3]["result"];
    assert_eq!(final_partial["completed"], true);
    assert_eq!(final_partial["one_shot_complete"], false);
    assert_eq!(final_partial["credit_tier"], "iterative_partial");

    // 2. Typing full chunk `ともだちを` after placing `ともだち` also completes the slot.
    let db_retype = tmp.path().join("yobu-retype.redb");
    let r_retype = send_rpc_ndjson(
        &[
            "--state-db",
            db_retype.to_str().unwrap(),
            "--profile",
            "yobu-retype",
            "--engine",
            "core",
            "--pack",
            mini_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "ともだち" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1", "input": "ともだちを" }
            }),
        ],
    );
    assert_eq!(r_retype[3]["result"]["accepted"], true);
    assert_eq!(
        r_retype[3]["result"]["placed_fragments"],
        json!(["ともだちを"])
    );

    // 3. Full sentence in one shot preserves full D9 one-shot credit.
    let db_oneshot = tmp.path().join("yobu-oneshot.redb");
    let r_oneshot = send_rpc_ndjson(
        &[
            "--state-db",
            db_oneshot.to_str().unwrap(),
            "--profile",
            "yobu-oneshot",
            "--engine",
            "core",
            "--pack",
            mini_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "昨日友達を呼びました" }
            }),
        ],
    );
    assert_eq!(r_oneshot[2]["result"]["completed"], true);
    assert_eq!(r_oneshot[2]["result"]["one_shot_complete"], true);
    assert_eq!(r_oneshot[2]["result"]["credit_tier"], "full_one_shot");

    // 4. DealMode::Placement rejects bare noun `ともだち` without particle (zero partial scaffolding).
    let db_place = tmp.path().join("yobu-placement.redb");
    let r_place = send_rpc_ndjson(
        &[
            "--state-db",
            db_place.to_str().unwrap(),
            "--profile",
            "yobu-place",
            "--engine",
            "core",
            "--pack",
            mini_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "placement.start",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "ともだち" }
            }),
        ],
    );
    assert_eq!(r_place[0]["result"]["deal_mode"], "placement");
    assert_eq!(r_place[1]["result"]["deal_mode"], "placement");
    assert_eq!(r_place[1]["result"]["completed"], true);
    assert_eq!(r_place[1]["result"]["accepted"], false);
    assert_eq!(r_place[1]["result"]["placed_fragments"], json!([]));

    // 5. Missing middle particle on `st:gram.ga.subject/intro` (`ともだちのみました`)
    //    places BOTH `友達` and `飲みました`, leaving only `が` blank with zero leak.
    let ga_item = items
        .iter()
        .find(|it| it["id"] == "st:gram.ga.subject/intro")
        .expect("st:gram.ga.subject/intro in compiled pack")
        .clone();
    let mut ga_mini_item = ga_item;
    if let Some(obj) = ga_mini_item.as_object_mut() {
        obj.remove("support_lps");
        obj.remove("prereq_lps");
        obj.remove("prereq_any_of");
    }
    let ga_pack = json!({
        "schema": pack_doc["schema"],
        "edition_id": pack_doc["edition_id"],
        "rubric_eligible": false,
        "author": pack_doc["author"],
        "rubric_points": 0,
        "labels": pack_doc["labels"],
        "items": [ga_mini_item],
    });
    let ga_path = tmp.path().join("ga-mini.json");
    fs::write(&ga_path, serde_json::to_vec(&ga_pack).unwrap()).unwrap();
    let db_ga = tmp.path().join("ga-partial.redb");
    let r_ga = send_rpc_ndjson(
        &[
            "--state-db",
            db_ga.to_str().unwrap(),
            "--profile",
            "ga-partial",
            "--engine",
            "core",
            "--pack",
            ga_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "tomodachinomimashita" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "が" }
            }),
        ],
    );
    let mid_res = &r_ga[1]["result"];
    assert_eq!(mid_res["accepted"], true);
    assert_eq!(mid_res["completed"], false);
    assert_eq!(
        mid_res["placed_fragments"],
        json!(["ともだち", "のみました"])
    );
    assert_eq!(mid_res["collapsed_partial"], "ともだち___のみました");
    let mut mid_check = mid_res.clone();
    if let Some(obj) = mid_check.as_object_mut() {
        // Teach card carries the separate example sentence ("友達が行きました"), not the quizzed answer.
        obj.remove("teaching");
    }
    let mid_serialized = serde_json::to_string(&mid_check).unwrap();
    assert!(
        !mid_serialized.contains('が'),
        "pre-close response leaked missing particle が: {mid_serialized}"
    );
    let done_ga = &r_ga[2]["result"];
    assert_eq!(done_ga["completed"], true);
    assert_eq!(done_ga["one_shot_complete"], false);
    assert_eq!(done_ga["credit_tier"], "iterative_partial");
}

#[test]
fn compiled_pack_answer_glosses_near_miss_hints_teach_persistence_and_tried_diffs() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("compiled-pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: Value = serde_json::from_slice(&res.stdout).expect("parse build-pack summary");
    assert_eq!(summary["near_miss_hints_clean"], 10866);
    assert_eq!(summary["near_miss_hints_skipped"], 4);

    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");

    // 1. Verify `st:lex.yobu.call/delayed_1` answer_glosses & near_miss_hints.
    let yobu = items
        .iter()
        .find(|it| it["id"] == "st:lex.yobu.call/delayed_1")
        .expect("st:lex.yobu.call/delayed_1 in compiled pack")
        .clone();
    let glosses = yobu["answer_glosses"].as_array().expect("answer_glosses");
    let concat_surf: String = glosses
        .iter()
        .map(|g| g["surface"].as_str().unwrap())
        .collect();
    assert_eq!(concat_surf, yobu["answer"].as_str().unwrap());
    let non_punct: Vec<&Value> = glosses
        .iter()
        .filter(|g| g.get("gloss").is_some() || g.get("form_glosses").is_some())
        .collect();
    assert_eq!(non_punct.len(), 4);
    assert_eq!(non_punct[0]["surface"], "昨日");
    assert_eq!(non_punct[1]["surface"], "友達");
    assert_eq!(non_punct[2]["surface"], "を");
    assert_eq!(non_punct[3]["surface"], "呼びました");
    assert!(!non_punct[3]["form_glosses"].as_array().unwrap().is_empty());
    let serialized_glosses = serde_json::to_string(glosses).unwrap();
    assert!(!serialized_glosses.contains("lp:"));

    let mut yobu_mini = yobu.clone();
    if let Some(obj) = yobu_mini.as_object_mut() {
        obj.remove("support_lps");
        obj.remove("prereq_lps");
        obj.remove("prereq_any_of");
    }
    let yobu_pack = json!({
        "schema": pack_doc["schema"],
        "edition_id": pack_doc["edition_id"],
        "rubric_eligible": false,
        "author": pack_doc["author"],
        "rubric_points": 0,
        "labels": pack_doc["labels"],
        "items": [yobu_mini],
    });
    let yobu_path = tmp.path().join("yobu-nm.json");
    fs::write(&yobu_path, serde_json::to_vec(&yobu_pack).unwrap()).unwrap();

    let db_yobu = tmp.path().join("yobu-nm.redb");
    let r_yobu = send_rpc_ndjson(
        &[
            "--state-db",
            db_yobu.to_str().unwrap(),
            "--profile",
            "yobu-nm",
            "--engine",
            "core",
            "--pack",
            yobu_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "昨日、友達が呼びました" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session.give_up",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }
            }),
        ],
    );
    let nm_res = &r_yobu[1]["result"];
    assert_eq!(nm_res["accepted"], false);
    assert_eq!(nm_res["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    assert_eq!(
        nm_res["near_miss_hint"],
        "Turns it round: now your friend did the calling."
    );
    assert!(nm_res.get("answer_glosses").is_none());
    assert!(nm_res.get("tried_attempts").is_none());
    assert!(nm_res.get("attempt_diffs").is_none());

    let gu_yobu = &r_yobu[2]["result"];
    assert_eq!(gu_yobu["given_up"], true);
    assert_eq!(gu_yobu["answer_glosses"], yobu["answer_glosses"]);
    assert_eq!(gu_yobu["tried_attempts"], json!(["昨日、友達が呼びました"]));

    // 2. Verify `st:gram.ga.subject/intro` Teach persistence across rejected submit, resume, and give_up,
    //    plus `tried_attempts` / `attempt_diffs` with romaji `tomodachinomimashita`.
    let ga_item = items
        .iter()
        .find(|it| it["id"] == "st:gram.ga.subject/intro")
        .expect("st:gram.ga.subject/intro in compiled pack")
        .clone();
    let mut ga_mini = ga_item;
    if let Some(obj) = ga_mini.as_object_mut() {
        obj.remove("support_lps");
        obj.remove("prereq_lps");
        obj.remove("prereq_any_of");
    }
    let ga_pack = json!({
        "schema": pack_doc["schema"],
        "edition_id": pack_doc["edition_id"],
        "rubric_eligible": false,
        "author": pack_doc["author"],
        "rubric_points": 0,
        "labels": pack_doc["labels"],
        "items": [ga_mini],
    });
    let ga_path = tmp.path().join("ga-teach.json");
    fs::write(&ga_path, serde_json::to_vec(&ga_pack).unwrap()).unwrap();

    let db_ga = tmp.path().join("ga-teach.redb");
    let r_ga_1 = send_rpc_ndjson(
        &[
            "--state-db",
            db_ga.to_str().unwrap(),
            "--profile",
            "ga-teach",
            "--engine",
            "core",
            "--pack",
            ga_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "ぜんぜんちがう" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session.resume",
                "params": { "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "tomodachiwonomimashita" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session.give_up",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }
            }),
        ],
    );
    let next_teach = &r_ga_1[0]["result"]["prompt"]["teaching"];
    assert_eq!(r_ga_1[1]["result"]["accepted"], false);
    assert_eq!(r_ga_1[1]["result"]["stage"], "practice");
    assert_eq!(r_ga_1[1]["result"]["teaching"], *next_teach);
    assert_eq!(
        r_ga_1[2]["result"]["active_prompt"]["teaching"],
        *next_teach
    );
    assert_eq!(r_ga_1[4]["result"]["teaching"], *next_teach);
    assert_eq!(
        r_ga_1[4]["result"]["tried_attempts"],
        json!(["ぜんぜんちがう", "tomodachiwonomimashita"])
    );
    let diffs = r_ga_1[4]["result"]["attempt_diffs"].as_array().unwrap();
    assert_eq!(diffs.len(), 2);
    assert_eq!(diffs[0]["show_diff"], false);
    assert!(diffs[0]["diff_ops"].is_null());
    assert_eq!(diffs[1]["show_diff"], true);
    assert_eq!(diffs[1]["edit_distance"], 1);
}

#[test]
fn pred_boundary_uncollapses_te_iru_sentences_and_validates_end_to_end() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("compiled-pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");

    let slot_displays = |id: &str| -> Vec<String> {
        let item = items
            .iter()
            .find(|it| it["id"] == id)
            .unwrap_or_else(|| panic!("missing item {id}"));
        item["lattice"]["slots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                s["realizations"][0]["canonical_display"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect()
    };

    assert_eq!(
        slot_displays("st:gram.te-iru.progressive/delayed_1"),
        vec!["ほんを", "よんでる"]
    );
    assert_eq!(
        slot_displays("st:lex.ame.rain/delayed_1"),
        vec!["あめを", "みてる"]
    );
    assert_eq!(
        slot_displays("st:lex.yomu.read/delayed_2"),
        vec!["しんぶんを", "よんでいます"]
    );
    assert_eq!(
        slot_displays("st:lex.miru.watch/delayed_2"),
        vec!["せんせいが", "みてる"]
    );
    assert_eq!(
        slot_displays("st:lex.tomodachi.friend/delayed_1"),
        vec!["ともだちが", "のんでる"]
    );
    assert_eq!(
        slot_displays("st:morph.irreg-suru.core/probe"),
        vec!["そぼは", "だいどころで", "なにか", "して", "います"]
    );
    // Valid merges remain intact.
    assert_eq!(
        slot_displays("st:gram.da.plain-copula/intro"),
        vec!["みず", "だ"]
    );
    assert_eq!(
        slot_displays("st:lex.yobu.call/delayed_1"),
        vec!["きのう", "ともだちを", "よびました"]
    );
    assert_eq!(
        slot_displays("st:exc.aru.negative/intro"),
        vec!["おばあちゃんの", "くすりがない"]
    );

    let single_item_pack = |id: &str| -> Value {
        let mut it = items
            .iter()
            .find(|it| it["id"] == id)
            .unwrap_or_else(|| panic!("missing {id}"))
            .clone();
        if let Some(obj) = it.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": [it],
        })
    };

    // `st:gram.te-iru.progressive/delayed_1` (`本を読んでる。`):
    // Has 2 slots (`ほんを` + `よんでる`). Because `#alt2` (`本読んでる。`) is `full_credit`,
    // `ほん` directly fills slot 0 (`ほん___`), `ほんを` fills slot 0 (`ほんを___`),
    // and `ほんをかいます` is rejected with `REJECT_UNMATCHED_TOKEN` (no partial-prefix extraction in `kg-grade`;
    // `ほんをよむ` is now caught by `nm-teiru-d1-yomu` with `REJECT_CONTRAST_NEAR_MISS`).
    let prog_path = tmp.path().join("prog-mini.json");
    fs::write(
        &prog_path,
        serde_json::to_vec(&single_item_pack("st:gram.te-iru.progressive/delayed_1")).unwrap(),
    )
    .unwrap();

    for (label, input, expected_frag, expected_mask) in [
        ("bare_alt", "ほん", "ほん", "ほん___"),
        ("obj_particle", "ほんを", "ほんを", "ほんを___"),
    ] {
        let db = tmp.path().join(format!("prog-{label}.redb"));
        let res = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                prog_path.to_str().unwrap(),
            ],
            &[
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.next",
                    "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
                }),
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "attempt.apply",
                    "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": input }
                }),
            ],
        );
        let apply = &res[1]["result"];
        assert_eq!(apply["accepted"], true, "{label}: {apply}");
        assert_eq!(apply["placed_fragments"], json!([expected_frag]), "{label}");
        assert_eq!(apply["collapsed_partial"], expected_mask, "{label}");
    }

    let db_unmatched = tmp.path().join("prog-unmatched.redb");
    let res_unmatched = send_rpc_ndjson(
        &[
            "--state-db",
            db_unmatched.to_str().unwrap(),
            "--profile",
            "unmatched",
            "--engine",
            "core",
            "--pack",
            prog_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "ほんをかいます" }
            }),
        ],
    );
    assert_eq!(res_unmatched[1]["result"]["accepted"], false);
    assert_eq!(
        res_unmatched[1]["result"]["feedback_code"],
        "REJECT_UNMATCHED_TOKEN"
    );

    // `st:lex.yomu.read/delayed_2` (`新聞を読んでいます。`) has no bare-noun alt, so it
    // emits `slot_host_partials` and supports `noun-partial-slot` particle blanking.
    let yomu_path = tmp.path().join("yomu-mini.json");
    fs::write(
        &yomu_path,
        serde_json::to_vec(&single_item_pack("st:lex.yomu.read/delayed_2")).unwrap(),
    )
    .unwrap();
    let db_yomu = tmp.path().join("yomu-partial.redb");
    let res_yomu = send_rpc_ndjson(
        &[
            "--state-db",
            db_yomu.to_str().unwrap(),
            "--profile",
            "yomu-partial",
            "--engine",
            "core",
            "--pack",
            yomu_path.to_str().unwrap(),
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "しんぶん" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "を" }
            }),
        ],
    );
    assert_eq!(res_yomu[1]["result"]["accepted"], true);
    assert_eq!(
        res_yomu[1]["result"]["placed_fragments"],
        json!(["しんぶん"])
    );
    assert_eq!(res_yomu[1]["result"]["collapsed_partial"], "しんぶん___");
    assert_eq!(res_yomu[2]["result"]["accepted"], true);
    assert_eq!(
        res_yomu[2]["result"]["placed_fragments"],
        json!(["しんぶんを"])
    );
    assert_eq!(res_yomu[2]["result"]["collapsed_partial"], "しんぶんを___");
}

#[test]
fn te_iru_uncontracted_counterparts_auto_accepted_without_expanding_plain_verbs_or_i_nuki_target() {
    let staged_dir = repo_root().join("data/staged");
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: Value = serde_json::from_slice(&res.stdout).expect("parse build-pack summary");
    assert_eq!(summary["false_nm_completions"], 0);
    assert_eq!(summary["verified_canonical_count"], 11573);

    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");

    let single_item_pack = |id: &str| -> Value {
        let mut it = items
            .iter()
            .find(|it| it["id"] == id)
            .unwrap_or_else(|| panic!("missing {id}"))
            .clone();
        if let Some(obj) = it.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": [it],
        })
    };

    let submit_single = |item_id: &str, input: &str, label: &str| -> Value {
        let p = tmp.path().join(format!("{label}.json"));
        let db = tmp.path().join(format!("{label}.redb"));
        fs::write(&p, serde_json::to_vec(&single_item_pack(item_id)).unwrap()).unwrap();
        let res = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                p.to_str().unwrap(),
            ],
            &[
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.next",
                    "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
                }),
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "attempt.submit",
                    "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": input }
                }),
            ],
        );
        res[1]["result"].clone()
    };

    // 1. `st:lex.itsumo.always/intro` (`いつも見てる。`) accepts contracted AND uncontracted forms.
    for (idx, input) in ["いつもみてる", "いつもみている", "いつも見ている"]
        .iter()
        .enumerate()
    {
        let out = submit_single(
            "st:lex.itsumo.always/intro",
            input,
            &format!("itsumo_ok_{idx}"),
        );
        assert_eq!(out["accepted"], true, "input={input}: {out}");
        assert_eq!(out["status"], "completed", "input={input}: {out}");
    }

    // 2. Trailing SFP (`閉まってたよ`) and standalone i-nuki (`できてる`/`るよ`) accept uncontracted.
    let sfp_out = submit_single(
        "st:b1.gram.toka-de.reported-vague-reason/probe",
        "機械が壊れたとかで、カフェが閉まっていたよ。",
        "toka_uncontracted",
    );
    assert_eq!(sfp_out["accepted"], true, "{sfp_out}");
    assert_eq!(sfp_out["status"], "completed", "{sfp_out}");

    let raw_mat_out = submit_single(
        "st:b11.gram.kara.raw-material/probe",
        "この服、ペットボトルからできているよ。",
        "raw_mat_uncontracted",
    );
    assert_eq!(raw_mat_out["accepted"], true, "{raw_mat_out}");
    assert_eq!(raw_mat_out["status"], "completed", "{raw_mat_out}");

    // 3. Plain verbs ending in てる/でる (`捨てる`, `出る`) are NEVER expanded.
    let suteru_out = submit_single(
        "st:b3.gram.nari-nari.either-suggestion/delayed_1",
        "この雑誌、売るなり捨ているなりしたら？",
        "plain_suteru_rejected",
    );
    assert_eq!(suteru_out["accepted"], false, "{suteru_out}");
    assert_ne!(suteru_out["status"], "completed", "{suteru_out}");

    let deru_out = submit_single(
        "st:b1.morph.dict.ichidan/delayed_2",
        "家を出いる前に、地図を見ます。",
        "plain_deru_rejected",
    );
    assert_eq!(deru_out["accepted"], false, "{deru_out}");
    assert_ne!(deru_out["status"], "completed", "{deru_out}");

    // 4. `target_lp == lp:morph.contraction.i-nuki-teru` is NEVER auto-expanded;
    //    authored `meaning_ok_no_target_credit` `ごめん、寝ていた。` on `delayed_2`
    //    is accepted as off-target (D27: open question, `ACCEPTED_OFF_TARGET`, no
    //    target credit), while unauthored `毎朝、駅まで歩いているよ。` on `probe` is rejected.
    let inuki_past = submit_single(
        "st:b20.morph.contraction.i-nuki-teru/delayed_2",
        "ごめん、寝ていた。",
        "inuki_past_meaning_only",
    );
    assert_eq!(inuki_past["accepted"], true, "{inuki_past}");
    assert_eq!(inuki_past["completed"], false, "{inuki_past}");
    assert_eq!(inuki_past["status"], "in_progress", "{inuki_past}");
    assert_eq!(
        inuki_past["feedback_code"], "ACCEPTED_OFF_TARGET",
        "{inuki_past}"
    );
    assert_eq!(
        inuki_past["off_target"]["answers"],
        json!(["ごめん、寝ていた。"]),
        "{inuki_past}"
    );

    let inuki_pres = submit_single(
        "st:b20.morph.contraction.i-nuki-teru/probe",
        "毎朝、駅まで歩いているよ。",
        "inuki_pres_rejected",
    );
    assert_eq!(inuki_pres["accepted"], false, "{inuki_pres}");
    assert_ne!(inuki_pres["status"], "completed", "{inuki_pres}");
}

#[test]
fn mistake_mining_pilot_near_misses_and_alts_compile_with_zero_false_completions() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: Value = serde_json::from_slice(&res.stdout).expect("parse build-pack summary");
    assert_eq!(summary["false_nm_completions"], 0);
    assert_eq!(summary["near_miss_hints_clean"], 10866);
    assert_eq!(summary["verified_canonical_count"], 11573);

    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");

    let submit_single = |item_id: &str, input: &str, label: &str| -> Value {
        let mut mini = items
            .iter()
            .find(|it| it["id"] == item_id)
            .unwrap_or_else(|| panic!("missing item {item_id}"))
            .clone();
        if let Some(obj) = mini.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        let mini_pack = json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": [mini],
        });
        let p = tmp.path().join(format!("{label}.json"));
        let db = tmp.path().join(format!("{label}.redb"));
        fs::write(&p, serde_json::to_vec(&mini_pack).unwrap()).unwrap();
        let out = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                p.to_str().unwrap(),
            ],
            &[
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.next",
                    "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
                }),
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "attempt.submit",
                    "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": input }
                }),
            ],
        );
        out[1]["result"].clone()
    };

    for (idx, (item_id, input, expected_hint)) in [
        (
            "st:gram.te-iru.progressive/delayed_1",
            "ほんをよむ",
            "Says you read books, or that you're going to. Your friend asked what you're in the middle of.",
        ),
        (
            "st:gram.kudasai.request/probe",
            "この本をもらいました",
            "Says you've already got the book. You're still at the stall, asking for it.",
        ),
        (
            "st:lex.nomu.drink/probe_atomic",
            "みず",
            "That names the water. Now ask if they'll have a drink of it.",
        ),
    ]
    .iter()
    .enumerate()
    {
        let out = submit_single(item_id, input, &format!("pilot_nm_{idx}"));
        assert_eq!(out["accepted"], false, "{item_id} {input}: {out}");
        assert_eq!(
            out["feedback_code"], "REJECT_CONTRAST_NEAR_MISS",
            "{item_id}: {out}"
        );
        assert_eq!(out["near_miss_hint"], *expected_hint, "{item_id}: {out}");
    }

    // `nm-itsumo-d2-register` routes through the opposite-register path.
    let reg_nm = submit_single(
        "st:lex.itsumo.always/delayed_2",
        "いつもこの本を読んでいる。",
        "pilot_nm_register",
    );
    assert_eq!(reg_nm["accepted"], false, "{reg_nm}");
    assert_eq!(
        reg_nm["feedback_code"], "REJECT_REGISTER_MISMATCH",
        "{reg_nm}"
    );

    // All 6 newly staged pilot alternatives are accepted with full credit.
    for (idx, (item_id, input)) in [
        ("st:gram.wa.topic/delayed_2", "お水は友達が飲みました。"),
        ("st:lex.kono.this/probe", "この水を飲む？"),
        (
            "st:gram.te-iru.progressive/probe",
            "すみません、友達が呼んでいます。",
        ),
        ("st:lex.tsumetai.cold-touch/intro", "水、冷たい。"),
        ("st:morph.polite-nonpast.godan/intro", "お茶、飲みます。"),
        ("st:morph.polite-nonpast.godan/intro", "お茶を飲みます。"),
    ]
    .iter()
    .enumerate()
    {
        let out = submit_single(item_id, input, &format!("pilot_alt_{idx}"));
        assert_eq!(out["accepted"], true, "{item_id} {input}: {out}");
        assert_eq!(out["status"], "completed", "{item_id} {input}: {out}");
    }
}

#[test]
fn build_pack_ratifies_synthetic_all_approved_pack_while_keeping_mixed_fail_closed() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");
    let rat_dir = staged_dir.join("ratified-pack");
    fs::create_dir_all(&rat_dir).unwrap();

    let ratified_content = json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "ratified-pack",
        "edition": "v1.0.0",
        "rubric_eligible": true,
        "staging_status": "ratified",
        "learning_points": [{
            "id": "lp:gram.synth.alpha",
            "band": "N5",
            "root": true,
            "status": "approved",
            "explanation": "SYNTH_EXPLANATION_ALPHA",
            "production_contrast": "SYNTH_CONTRAST",
            "prereqs": { "any_of": [] },
            "contrast_near_misses": [],
            "sentences": [
                {
                    "id": "st:rat.alpha/intro",
                    "role": "intro",
                    "japanese": "ぱぴぽ。",
                    "reading": "ぱぴぽ。",
                    "prompt_en": "SYNTH_PROMPT_ALPHA",
                    "idiomatic": "SYNTH_IDIOM_ALPHA",
                    "literal": "SYNTH_LIT_ALPHA",
                    "register": {
                        "honorific": "none",
                        "channel": "spoken",
                        "formality": "neutral",
                        "politeness": "plain",
                        "policy": "open"
                    },
                    "evidence": {
                        "optional_slots": [],
                        "target_slots": ["SUBJ"],
                        "host_slots": []
                    },
                    "slots": [
                        {
                            "slot": "SUBJ",
                            "text": "ぱぴぽ",
                            "reading": "ぱぴぽ",
                            "span": [0, 3],
                            "lps": ["lp:gram.synth.alpha"],
                            "form_lps": []
                        }
                    ],
                    "valid_alternatives": []
                },
                {
                    "id": "st:rat.alpha/probe",
                    "role": "probe",
                    "japanese": "まみむ。",
                    "reading": "まみむ。",
                    "prompt_en": "SYNTH_PROMPT_BETA",
                    "idiomatic": "SYNTH_IDIOM_BETA",
                    "literal": "SYNTH_LIT_BETA",
                    "register": {
                        "honorific": "none",
                        "channel": "spoken",
                        "formality": "neutral",
                        "politeness": "plain",
                        "policy": "open"
                    },
                    "evidence": {
                        "optional_slots": [],
                        "target_slots": ["SUBJ"],
                        "host_slots": []
                    },
                    "slots": [
                        {
                            "slot": "SUBJ",
                            "text": "まみむ",
                            "reading": "まみむ",
                            "span": [0, 3],
                            "lps": ["lp:gram.synth.alpha"],
                            "form_lps": []
                        }
                    ],
                    "valid_alternatives": []
                }
            ]
        }]
    });
    fs::write(
        rat_dir.join("content.json"),
        serde_json::to_vec_pretty(&ratified_content).unwrap(),
    )
    .unwrap();

    let out_rat = tmp.path().join("ratified-pack.json");
    let res_rat = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_rat.to_str().unwrap(),
            "--edition-id",
            "v1.0.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res_rat.status.success(),
        "all-ratified synthetic build-pack failed: {}",
        String::from_utf8_lossy(&res_rat.stderr)
    );
    let summary: Value = serde_json::from_slice(&res_rat.stdout).unwrap();
    assert_eq!(summary["edition_id"], "v1.0.0");
    assert_eq!(summary["rubric_eligible"], true);

    let pack_doc: Value = serde_json::from_slice(&fs::read(&out_rat).unwrap()).unwrap();
    assert_eq!(pack_doc["edition_id"], "v1.0.0");
    assert_eq!(pack_doc["rubric_eligible"], true);
    assert_eq!(pack_doc["rubric_points"], 0);

    // Adding an unratified pack makes the mixed staged dir fail closed without --allow-unratified.
    let draft_dir = staged_dir.join("draft-pack");
    fs::create_dir_all(&draft_dir).unwrap();
    let draft_content = minimal_unratified_content_pack();
    fs::write(
        draft_dir.join("content.json"),
        serde_json::to_vec_pretty(&draft_content).unwrap(),
    )
    .unwrap();

    let out_mixed = tmp.path().join("mixed-pack.json");
    let res_mixed_strict = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_mixed.to_str().unwrap(),
            "--edition-id",
            "v1.0.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(!res_mixed_strict.status.success());

    let res_mixed_allow = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_mixed.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res_mixed_allow.status.success(),
        "mixed pack with --allow-unratified failed: {}",
        String::from_utf8_lossy(&res_mixed_allow.stderr)
    );
    let mixed_summary: Value = serde_json::from_slice(&res_mixed_allow.stdout).unwrap();
    assert_eq!(mixed_summary["edition_id"], "unratified");
    assert_eq!(mixed_summary["rubric_eligible"], false);
}

#[test]
fn d26_standalone_copula_and_466_multislot_host_partials_e2e_on_compiled_pack() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("d26-pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
            "--out",
            pack_path.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");

    let run_turns = |item_id: &str, inputs: &[&str], label: &str| -> Vec<Value> {
        let mut mini = items
            .iter()
            .find(|it| it["id"] == item_id)
            .unwrap_or_else(|| panic!("missing item {item_id}"))
            .clone();
        if let Some(obj) = mini.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        let mini_pack = json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": [mini],
        });
        let p = tmp.path().join(format!("{label}.json"));
        let db = tmp.path().join(format!("{label}.redb"));
        fs::write(&p, serde_json::to_vec(&mini_pack).unwrap()).unwrap();
        let mut reqs = vec![json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session.next",
            "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
        })];
        for (idx, inp) in inputs.iter().enumerate() {
            reqs.push(json!({
                "jsonrpc": "2.0",
                "id": (idx + 2) as u64,
                "method": "attempt.submit",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": (idx + 1) as u64,
                    "session_id": "s1",
                    "input": inp
                }
            }));
        }
        let out = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                p.to_str().unwrap(),
            ],
            &reqs,
        );
        out.into_iter()
            .skip(1)
            .map(|row| row["result"].clone())
            .collect()
    };

    // 1. Wave 3 Cluster 4 (`友達の先生です。`: `ともだち` then `せんせい` then `の` then `です`)
    let w3_c4 = run_turns(
        "st:gram.no.noun-link/probe",
        &["ともだち", "せんせい", "の", "です"],
        "w3_c4",
    );
    assert_eq!(w3_c4[0]["accepted"], true, "{w3_c4:?}");
    assert_eq!(w3_c4[1]["accepted"], true, "{w3_c4:?}");
    assert_eq!(w3_c4[1]["feedback_code"], "SLOT_FILLED");
    assert_eq!(w3_c4[3]["completed"], true, "{w3_c4:?}");

    // 2. Wave 3 Cluster 5 (`友達の先生です。`: `ともだちのせんせい`, then `です`)
    let w3_c5 = run_turns(
        "st:gram.no.noun-link/probe",
        &["ともだちのせんせい", "です"],
        "w3_c5",
    );
    assert_eq!(w3_c5[0]["accepted"], true, "{w3_c5:?}");
    assert_eq!(w3_c5[0]["feedback_code"], "SLOT_FILLED");
    assert_eq!(w3_c5[1]["completed"], true, "{w3_c5:?}");

    // 3. Standalone `です` before noun & `だ` -> `REJECT_REGISTER_MISMATCH` on `友達の先生です。`
    let cop_before = run_turns(
        "st:gram.no.noun-link/probe",
        &["です", "だ", "ともだちの", "せんせい"],
        "cop_before_noun",
    );
    assert_eq!(cop_before[0]["accepted"], true, "{cop_before:?}");
    assert_eq!(cop_before[0]["collapsed_partial"], "___です");
    assert_eq!(cop_before[1]["accepted"], false, "{cop_before:?}");
    assert_eq!(cop_before[1]["feedback_code"], "REJECT_REGISTER_MISMATCH");
    assert_eq!(cop_before[3]["completed"], true, "{cop_before:?}");

    // 4. Wave 3 Cluster 6 (`父です。`: `ちち` + `です`, `です` before `ちち`, and `だ` -> `REJECT_REGISTER_MISMATCH`)
    let w3_c6 = run_turns("st:lex.chichi.my-father/intro", &["ちち", "です"], "w3_c6");
    assert_eq!(w3_c6[0]["accepted"], true, "{w3_c6:?}");
    assert_eq!(w3_c6[1]["completed"], true, "{w3_c6:?}");
    let chichi_reg = run_turns(
        "st:lex.chichi.my-father/intro",
        &["です", "だ", "ちち"],
        "chichi_reg",
    );
    assert_eq!(chichi_reg[0]["accepted"], true, "{chichi_reg:?}");
    assert_eq!(chichi_reg[1]["feedback_code"], "REJECT_REGISTER_MISMATCH");
    assert_eq!(chichi_reg[2]["completed"], true, "{chichi_reg:?}");

    // 5. `昨日は忙しい日だった。`: standalone `だった` before `ひ`, `ひ` standalone, Wave 5 [4] & [5], `でした` register mismatch
    let hi_d2 = run_turns(
        "st:lex.hi.day/delayed_2",
        &["だった", "でした", "きのうは", "いそがしい", "ひ"],
        "hi_d2",
    );
    assert_eq!(hi_d2[0]["accepted"], true, "{hi_d2:?}");
    assert_eq!(hi_d2[1]["feedback_code"], "REJECT_REGISTER_MISMATCH");
    assert_eq!(hi_d2[4]["completed"], true, "{hi_d2:?}");

    let w5_c4 = run_turns(
        "st:lex.hi.day/delayed_2",
        &["きのう", "いそがしいのひ"],
        "w5_c4",
    );
    assert_eq!(w5_c4[0]["accepted"], true, "{w5_c4:?}");
    assert_eq!(w5_c4[1]["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    assert_eq!(
        w5_c4[1]["near_miss_hint"],
        "忙しい goes straight in front of 日, with no の."
    );

    let w5_c5 = run_turns(
        "st:lex.hi.day/delayed_2",
        &["きのうは", "いそがしい", "だった"],
        "w5_c5",
    );
    assert_eq!(w5_c5[2]["accepted"], true, "{w5_c5:?}");
    assert_eq!(w5_c5[2]["feedback_code"], "SLOT_FILLED");

    // 6. Standalone `じゃない` and `だ` on `水じゃない、お茶だ。`, plus `じゃありません` -> `REJECT_REGISTER_MISMATCH`
    let neg_cop = run_turns(
        "st:gram.da.plain-copula/delayed_2",
        &["じゃない", "じゃありません", "だ", "みず", "おちゃ"],
        "neg_cop",
    );
    assert_eq!(neg_cop[0]["accepted"], true, "{neg_cop:?}");
    assert_eq!(neg_cop[1]["feedback_code"], "REJECT_REGISTER_MISMATCH");
    assert_eq!(neg_cop[2]["accepted"], true, "{neg_cop:?}");
    assert_eq!(neg_cop[4]["completed"], true, "{neg_cop:?}");

    // 7. `#466` `full_slot + trailing host_partial` on `雨の日は本を読む。` (`あめのひ`) & bare-particle guard
    let multislot_partial = run_turns(
        "st:lex.hi.day/probe",
        &["を", "ます", "あめのひ", "はほん", "をよむ"],
        "multislot_partial",
    );
    assert_eq!(
        multislot_partial[0]["feedback_code"],
        "REJECT_LONE_FRAGMENT"
    );
    assert_eq!(
        multislot_partial[1]["feedback_code"],
        "REJECT_LONE_FRAGMENT"
    );
    assert_eq!(
        multislot_partial[2]["accepted"], true,
        "{multislot_partial:?}"
    );
    assert_eq!(multislot_partial[2]["collapsed_partial"], "あめのひ___");
    assert_eq!(
        multislot_partial[4]["completed"], true,
        "{multislot_partial:?}"
    );
}

#[test]
fn d32_lp_utilities_and_v1_1_0_first_20_sanity_and_tmp_degradation() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = repo_root().join("data/staged");
    let out_path = tmp.path().join("v1_1_0_pack.json");

    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let raw_bytes = fs::read(&out_path).expect("read compiled v1.1.0 pack");
    assert!(
        raw_bytes.len() < 128 * 1024 * 1024,
        "pack size {} exceeded 128 MiB",
        raw_bytes.len()
    );
    let pack_doc: Value = serde_json::from_slice(&raw_bytes).expect("parse compiled pack");
    let lp_utilities = pack_doc["lp_utilities"]
        .as_object()
        .expect("lp_utilities map");
    assert_eq!(lp_utilities.len(), 2876);
    for (lp, val) in lp_utilities {
        let u = val.as_f64().expect("finite utility float");
        assert!(u.is_finite() && u > 0.0, "invalid utility on {lp}: {u}");
    }
    let u_iku = lp_utilities["lp:lex.iku.go"].as_f64().unwrap();
    let u_odoru = lp_utilities["lp:lex.odoru.dance"].as_f64().unwrap();
    let u_obaachan = lp_utilities["lp:lex.obaachan.grandma"].as_f64().unwrap();
    assert!(
        u_iku > u_odoru && u_odoru > u_obaachan,
        "expected u_iku ({u_iku}) > u_odoru ({u_odoru}) > u_obaachan ({u_obaachan})"
    );

    // Check first 20 introduced LPs for a fresh learner on v1.1.0 pack.
    let db_path = tmp.path().join("first20.redb");
    let engine = kg_rpc::CoreSessionEngine::from_preview_pack_bytes(&raw_bytes)
        .expect("load pack into CoreSessionEngine");
    let store = kg_store::RedbEventStore::open(&db_path).expect("open redb");
    let clock = kg_rpc::FixedClock::new(1_700_000_000_000);
    let dispatcher = kg_rpc::RpcDispatcher::new(store, engine, clock);
    let auth = kg_rpc::AuthContext::new("d32-first20");

    let mut by_prompt: BTreeMap<String, (String, String, String, bool)> = BTreeMap::new();
    for it in pack_doc["items"].as_array().unwrap() {
        let prompt = it["prompt"].as_str().unwrap().to_owned();
        by_prompt.entry(prompt).or_insert_with(|| {
            (
                it["target_lp"].as_str().unwrap().to_owned(),
                it["answer"].as_str().unwrap().to_owned(),
                it["band"].as_str().unwrap().to_owned(),
                it["is_tail"].as_bool().unwrap_or(false),
            )
        });
    }
    let mut vocab_by_cue: BTreeMap<String, String> = BTreeMap::new();
    for vi in pack_doc["vocab_items"].as_array().unwrap() {
        vocab_by_cue.insert(
            vi["prompt_token"].as_str().unwrap().to_owned(),
            vi["canonical_display"].as_str().unwrap().to_owned(),
        );
    }

    let mut rev = 0u64;
    let mut rpc_id = 1u64;
    let mut call = |method: &str, params: Value| -> Value {
        let resp = dispatcher.handle_request(
            &auth,
            kg_rpc::JsonRpcRequest {
                jsonrpc: kg_rpc::JSONRPC_VERSION.to_owned(),
                id: Some(json!(rpc_id)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        rpc_id += 1;
        resp.result.expect("RPC result")
    };

    let boost = call(
        "profile.boost_daily_new",
        json!({ "request_id": Uuid::new_v4(), "session_id": "s1", "session_rev": rev, "delta": 25 }),
    );
    rev = boost["session_rev"].as_u64().unwrap();

    let mut seen_lps = BTreeSet::new();
    let mut introduced_20 = Vec::new();
    for _ in 0..60 {
        if introduced_20.len() >= 20 {
            break;
        }
        let next = call(
            kg_rpc::METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        );
        rev = next["session_rev"].as_u64().unwrap();
        if next["activity_channel"] == "vocab_standalone" {
            let cue = next["prompt"]["cue_code"].as_str().unwrap();
            let ans = &vocab_by_cue[cue];
            let sub = call(
                kg_rpc::METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans }),
            );
            rev = sub["session_rev"].as_u64().unwrap();
            continue;
        }
        let prompt_str = if next["deal_mode"] == "teach" {
            let prac = call(
                kg_rpc::METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            );
            rev = prac["session_rev"].as_u64().unwrap();
            prac["prompt"]["prompt"].as_str().unwrap().to_owned()
        } else {
            next["prompt"]["prompt"].as_str().unwrap().to_owned()
        };
        let (lp, ans, band, is_tail) = &by_prompt[&prompt_str];
        if seen_lps.insert(lp.clone()) {
            introduced_20.push((lp.clone(), band.clone(), *is_tail));
        }
        let close = call(
            kg_rpc::METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans }),
        );
        rev = close["session_rev"].as_u64().unwrap();
    }

    assert_eq!(introduced_20.len(), 20);
    for (idx, (lp, band, is_tail)) in introduced_20.iter().enumerate() {
        assert_eq!(
            band,
            "N5",
            "turn {} introduced non-N5 LP {lp} ({band})",
            idx + 1
        );
        assert!(
            !is_tail,
            "turn {} introduced tail LP {lp} outside tail_quota",
            idx + 1
        );
    }

    // Verify `/tmp/` staged-dir invocation without `obligations/` nearby degrades cleanly & deterministically.
    let tmp_staged = tmp.path().join("isolated/staged");
    let synth_pack = minimal_unratified_content_pack();
    write_minimal_staged_pack(&tmp_staged, "synth", &synth_pack);
    let out_iso_a = tmp.path().join("iso_a.json");
    let out_iso_b = tmp.path().join("iso_b.json");
    for out_iso in [&out_iso_a, &out_iso_b] {
        let iso_res = run_kg(
            &[
                "corpus",
                "build-pack",
                "--staged-dir",
                tmp_staged.to_str().unwrap(),
                "--out",
                out_iso.to_str().unwrap(),
                "--allow-unratified",
            ],
            &[("NO_COLOR", "1")],
        );
        assert!(
            iso_res.status.success(),
            "isolated /tmp build-pack failed: {}",
            String::from_utf8_lossy(&iso_res.stderr)
        );
    }
    let iso_bytes_a = fs::read(&out_iso_a).unwrap();
    let iso_bytes_b = fs::read(&out_iso_b).unwrap();
    assert_eq!(iso_bytes_a, iso_bytes_b);
    let iso_doc: Value = serde_json::from_slice(&iso_bytes_a).unwrap();
    assert!(iso_doc["lp_utilities"]["lp:lex.synth.alpha"]
        .as_f64()
        .is_some_and(|u| u.is_finite() && u > 0.0));
}

#[test]
fn d38_predicate_sfp_partials_e2e_on_compiled_pack() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("d38-pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
            "--out",
            pack_path.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let pack_doc: Value =
        serde_json::from_slice(&fs::read(&pack_path).expect("read pack")).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");

    // 1. Clipped predicate fragments must NEVER be emitted in `slot_host_partials`.
    let forbidden_hosts = [
        "る",
        "てる",
        "てた",
        "でる",
        "でた",
        "ろ",
        "くなかった",
        "くない",
        "ましょう",
        "たい",
        "たくない",
        "ちゃう",
        "ちゃった",
        "っこない",
        "ったらない",
        "かねない",
        "にくい",
        "っぽい",
        "えない",
        "まくった",
        "させた",
        "させられた",
        "すぎる",
        "すぎないで",
        "とく",
        "といた",
        "どいた",
        "ませんでした",
    ];
    for it in items {
        let id = it["id"].as_str().unwrap();
        if let Some(partials) = it.get("slot_host_partials").and_then(Value::as_array) {
            for p in partials {
                let disp = p["host_display"].as_str().unwrap();
                assert!(
                    !forbidden_hosts.contains(&disp),
                    "{id}: forbidden clipped host_display {disp:?}"
                );
            }
        }
    }

    // 2. Items whose host stem is already an accepted alt or near-miss must NOT emit colliding partials.
    for no_collide_id in [
        "st:disc.yo.informing/probe",
        "st:gram.no.question/probe",
        "st:b1.morph.i-adj.past-negative/delayed_2",
        "st:b12.gram.ni-iwasereba.if-you-ask/probe",
    ] {
        let item = items
            .iter()
            .find(|it| it["id"] == no_collide_id)
            .unwrap_or_else(|| panic!("missing {no_collide_id}"));
        let empty = vec![];
        let partials = item
            .get("slot_host_partials")
            .and_then(Value::as_array)
            .unwrap_or(&empty);
        assert!(
            partials.iter().all(|p| {
                let hd = p["host_display"].as_str().unwrap();
                !matches!(hd, "とります" | "よんでる" | "よ" | "すぎる")
            }),
            "{no_collide_id} unexpectedly emitted colliding partial: {partials:?}"
        );
    }

    let run_turns = |item_id: &str, inputs: &[&str], label: &str| -> Vec<Value> {
        let mut mini = items
            .iter()
            .find(|it| it["id"] == item_id)
            .unwrap_or_else(|| panic!("missing item {item_id}"))
            .clone();
        if let Some(obj) = mini.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        let mini_pack = json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": [mini],
        });
        let p = tmp.path().join(format!("{label}.json"));
        let db = tmp.path().join(format!("{label}.redb"));
        fs::write(&p, serde_json::to_vec(&mini_pack).unwrap()).unwrap();
        let mut reqs = vec![json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session.next",
            "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
        })];
        for (idx, inp) in inputs.iter().enumerate() {
            reqs.push(json!({
                "jsonrpc": "2.0",
                "id": (idx + 2) as u64,
                "method": "attempt.submit",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": (idx + 1) as u64,
                    "session_id": "s1",
                    "input": inp
                }
            }));
        }
        let out = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                p.to_str().unwrap(),
            ],
            &reqs,
        );
        out.into_iter()
            .skip(1)
            .map(|row| row["result"].clone())
            .collect()
    };

    // 3. `st:gram.ni.static-existence/probe` (`家に薬があるよ。` + D39 `#alt4` `家に薬がある。`):
    //    Since D39 made `家に薬がある。` full_credit, `ある` directly fills the predicate slot (`___ある`),
    //    and `家に` + `薬が` completes the sentence without waiting for optional `よ`.
    let aru_ie = run_turns(
        "st:gram.ni.static-existence/probe",
        &["ある", "家に", "薬が"],
        "aru_ie",
    );
    assert_eq!(aru_ie[0]["accepted"], true, "{aru_ie:?}");
    assert_eq!(aru_ie[0]["feedback_code"], "SLOT_FILLED");
    assert_eq!(aru_ie[0]["collapsed_partial"], "___ある");
    assert_eq!(aru_ie[2]["completed"], true, "{aru_ie:?}");

    // 4. Multi-slot batch pred+SFP `st:b14.gram.nara.given-that/probe` (`寒いなら、窓を閉めますよ。`):
    //    `閉めます` -> `___しめます___` -> `よ` -> complete.
    let shime_yo = run_turns(
        "st:b14.gram.nara.given-that/probe",
        &["閉めます", "よ", "寒いなら", "窓を"],
        "shime_yo",
    );
    assert_eq!(shime_yo[0]["accepted"], true, "{shime_yo:?}");
    assert_eq!(shime_yo[0]["feedback_code"], "SLOT_FILLED");
    assert_eq!(shime_yo[0]["collapsed_partial"], "___しめます___");
    assert_eq!(shime_yo[1]["accepted"], true, "{shime_yo:?}");
    assert_eq!(shime_yo[3]["completed"], true, "{shime_yo:?}");

    // 5. Copula+SFP `st:b0.lex.doko.where/intro`: `です` -> `___です___` -> `か`.
    let doko_desu = run_turns("st:b0.lex.doko.where/intro", &["です", "か"], "doko_desu");
    assert_eq!(doko_desu[0]["accepted"], true, "{doko_desu:?}");
    assert_eq!(doko_desu[0]["feedback_code"], "SLOT_FILLED");
    assert_eq!(doko_desu[0]["collapsed_partial"], "___です___");
    assert_eq!(doko_desu[1]["accepted"], true, "{doko_desu:?}");

    // 6. Near-miss protection: `飲みます` on `st:vw2.lex.maiasa.every-morning/delayed_1` (`毎朝この薬を飲みますか？`)
    //    must reject as `REJECT_CONTRAST_NEAR_MISS` and NEVER be swallowed by HostStemPartial!
    let nm_nomimasu = run_turns(
        "st:vw2.lex.maiasa.every-morning/delayed_1",
        &["飲みます"],
        "nm_nomimasu",
    );
    assert_eq!(nm_nomimasu[0]["accepted"], false, "{nm_nomimasu:?}");
    assert_eq!(nm_nomimasu[0]["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
}

#[test]
fn gloss_and_display_b1_through_b8_regressions_on_compiled_pack() {
    let tmp = TempDir::new().expect("tempdir");
    let pack_path = tmp.path().join("compiled-pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let pack_bytes = fs::read(&pack_path).expect("read compiled pack");
    let pack_doc: Value = serde_json::from_slice(&pack_bytes).expect("parse pack");
    let items = pack_doc["items"].as_array().expect("items");
    let vocab_items = pack_doc["vocab_items"].as_array().expect("vocab_items");

    // B5: `逃げた` (`st:b27.gram.you-to-suru.be-about-to/probe`) must NEVER promote
    // `る simply comes off` into top-level `gloss`; it stays strictly in `form_glosses`.
    let nigeta_item = items
        .iter()
        .find(|it| it["id"] == "st:b27.gram.you-to-suru.be-about-to/probe")
        .expect("nigeta item");
    let nigeta_part = nigeta_item["answer_glosses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["surface"] == "逃げた")
        .expect("逃げた part");
    assert!(
        nigeta_part.get("gloss").is_none(),
        "B5: 逃げた must not have morph note in gloss: {nigeta_part:?}"
    );
    assert_eq!(
        nigeta_part["form_glosses"],
        json!(["る simply comes off"])
    );

    // B7 part 1: dictionary-form verbs (`ある`, `見る`, `いる`) must suppress `morph.dict.*` notes.
    let otoko_item = items
        .iter()
        .find(|it| it["id"] == "st:vw4.lex.otoko.man/intro")
        .expect("otoko item");
    let iru_part = otoko_item["answer_glosses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["surface"] == "いる")
        .expect("いる part");
    assert!(
        iru_part
            .get("form_glosses")
            .and_then(Value::as_array)
            .is_none_or(|arr| arr.is_empty()),
        "B7: いる must not carry morph.dict note: {iru_part:?}"
    );
    let dict_note_hits = items
        .iter()
        .flat_map(|it| it["answer_glosses"].as_array().unwrap())
        .filter(|p| {
            let has_dict_in_forms = p
                .get("form_glosses")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|g| {
                        g == "Moving the last sound to the う row"
                            || g == "Keeping the verb as it is and adding る"
                    })
                });
            let has_dict_in_gloss = p.get("gloss").and_then(Value::as_str).is_some_and(|g| {
                g == "Moving the last sound to the う row"
                    || g == "Keeping the verb as it is and adding る"
            });
            has_dict_in_forms || has_dict_in_gloss
        })
        .count();
    assert_eq!(dict_note_hits, 0, "B7: 0 morph.dict.* notes pack-wide");

    // B7 part 2: polite `です` after i-adjective (`先生は忙しいです。`) gets top-level `gloss`.
    let isogashii_item = items
        .iter()
        .find(|it| it["id"] == "st:lex.isogashii.busy/probe")
        .expect("isogashii item");
    let desu_part = isogashii_item["answer_glosses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["surface"] == "です")
        .expect("です part");
    assert_eq!(
        desu_part["gloss"],
        "Naming what something is, politely, with no word for \"it\""
    );
    assert!(
        desu_part
            .get("form_glosses")
            .and_then(Value::as_array)
            .is_none_or(|arr| arr.is_empty()),
        "B7: です must not duplicate gloss in form_glosses: {desu_part:?}"
    );

    // B8: `vocab:lex.mada.still` (plus `沢山`, `色々`, `為さる`) displays kana while accepting both kanji and kana.
    for (vid, expected_kana, expected_kanji) in [
        ("vocab:lex.mada.still", "まだ", "未だ"),
        ("vocab:lex.takusan.many", "たくさん", "沢山"),
        ("vocab:lex.iroiro.various", "いろいろ", "色々"),
        ("vocab:lex.nasaru.do-respectful", "なさる", "為さる"),
    ] {
        let v = vocab_items
            .iter()
            .find(|v| v["vocab_item_id"] == vid)
            .unwrap_or_else(|| panic!("missing {vid}"));
        assert_eq!(v["canonical_display"], expected_kana, "{vid}");
        let accepted = v["accepted_surfaces"].as_array().unwrap();
        assert!(accepted.iter().any(|s| s == expected_kana), "{vid} missing kana");
        assert!(accepted.iter().any(|s| s == expected_kanji), "{vid} missing kanji");
        let spec: kg_core::VocabItemSpec = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(
            kg_core::grade_vocab_input(&spec, expected_kana),
            kg_core::VocabGradeOutcome::Matched,
            "{vid} kana grade"
        );
        assert_eq!(
            kg_core::grade_vocab_input(&spec, expected_kanji),
            kg_core::VocabGradeOutcome::Matched,
            "{vid} kanji grade"
        );
    }

    // End-to-end RPC checks on real compiled pack items for B1-B6 & B8:
    let seed_ids = [
        "st:gram.ni.time/intro",
        "st:gram.no.question/intro",
        "st:gram.wo.direct-object/intro",
    ];
    let clean_item = |pid: &str| -> Value {
        let mut it = items
            .iter()
            .find(|it| it["id"] == pid)
            .unwrap_or_else(|| panic!("missing {pid}"))
            .clone();
        if let Some(obj) = it.as_object_mut() {
            obj.remove("support_lps");
            obj.remove("prereq_lps");
            obj.remove("prereq_any_of");
        }
        it
    };
    let hito_vocab = vocab_items
        .iter()
        .find(|v| v["vocab_item_id"] == "vocab:lex.hito.person")
        .expect("vocab:lex.hito.person")
        .clone();
    let mada_vocab = vocab_items
        .iter()
        .find(|v| v["vocab_item_id"] == "vocab:lex.mada.still")
        .expect("vocab:lex.mada.still")
        .clone();

    let complete_prompt = |pid: &str, input: &str, label: &str| -> Value {
        let mut mini_items = vec![clean_item(pid)];
        for sid in seed_ids {
            if sid != pid {
                mini_items.push(clean_item(sid));
            }
        }
        let mini_pack = json!({
            "schema": pack_doc["schema"],
            "edition_id": pack_doc["edition_id"],
            "rubric_eligible": false,
            "author": pack_doc["author"],
            "rubric_points": 0,
            "labels": pack_doc["labels"],
            "items": mini_items,
            "vocab_items": [hito_vocab.clone(), mada_vocab.clone()],
        });
        let mini_path = tmp.path().join(format!("{label}-pack.json"));
        fs::write(&mini_path, serde_json::to_vec(&mini_pack).unwrap()).unwrap();
        let db = tmp.path().join(format!("{label}.redb"));
        let n = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                mini_path.to_str().unwrap(),
            ],
            &[json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            })],
        );
        let res = &n[0]["result"];
        assert_eq!(res["prompt"]["prompt"], mini_items[0]["prompt"], "{label}: {res:?}");
        let mut rev = res["session_rev"].as_u64().unwrap();
        let mut reqs = Vec::new();
        if res["deal_mode"] == "teach" {
            reqs.push(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }
            }));
            rev += 1;
        }
        reqs.push(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "attempt.submit",
            "params": { "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": input }
        }));
        let out = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                mini_path.to_str().unwrap(),
            ],
            &reqs,
        );
        let submit = out.last().unwrap()["result"].clone();
        assert_eq!(submit["completed"], true, "{pid} with {input}: {submit:?}");
        submit
    };

    // B1: `行ったよ`
    let r_ittayo = complete_prompt("st:exc.iku.plain-past/intro", "行ったよ", "ittayo");
    let g_ittayo = r_ittayo["answer_glosses"].as_array().unwrap();
    assert_eq!(g_ittayo[1]["surface"], "よ");
    assert_ne!(g_ittayo[1].get("gloss").and_then(Value::as_str), Some("Go"));

    // B1 + B2: `男の人が駅で歌っている。`
    let r_otoko = complete_prompt("st:vw4.lex.otoko.man/intro", "男の人が駅で歌っている", "otoko");
    let g_otoko = r_otoko["answer_glosses"].as_array().unwrap();
    assert_eq!(g_otoko[1]["surface"], "の");
    assert_ne!(
        g_otoko[1].get("gloss").and_then(Value::as_str),
        Some("In the middle of doing something")
    );
    assert_eq!(g_otoko[2]["surface"], "人");
    assert_eq!(g_otoko[3]["surface"], "が");

    // B3: `お水を` in `st:lex.mizu.water/probe`
    let r_mizu = complete_prompt("st:lex.mizu.water/probe", "お水をください", "mizu");
    let g_mizu = r_mizu["answer_glosses"].as_array().unwrap();
    assert_eq!(g_mizu[0]["surface"], "お水");
    assert_eq!(g_mizu[0]["gloss"], "Water");
    assert_eq!(g_mizu[1]["surface"], "を");

    // B2: `お水を` in `st:lex.morau.receive/delayed_2`
    let r_morau = complete_prompt("st:lex.morau.receive/delayed_2", "お水をもらいました", "morau");
    let g_morau = r_morau["answer_glosses"].as_array().unwrap();
    assert_eq!(g_morau[0]["surface"], "お水");
    assert_eq!(g_morau[0]["gloss"], "Water");
    assert_eq!(g_morau[1]["surface"], "を");
    assert_eq!(g_morau[1]["gloss"], "Marking the thing acted on");

    // B5: `逃げた` alt on `st:vw14.lex.pa.in-a-flash/intro` must not get `る simply comes off`
    let r_nigeta_alt = complete_prompt("st:vw14.lex.pa.in-a-flash/intro", "猫がぱっと逃げた", "nigeta_alt");
    let g_nigeta_alt = r_nigeta_alt["answer_glosses"].as_array().unwrap();
    let nigeta_alt_part = g_nigeta_alt.iter().find(|p| p["surface"] == "逃げた").unwrap();
    assert_ne!(
        nigeta_alt_part.get("gloss").and_then(Value::as_str),
        Some("る simply comes off")
    );

    // B6: `ながくなかった。` + `いくの？かえるの？`
    let r_nagaku = complete_prompt(
        "st:b1.morph.i-adj.past-negative/delayed_1",
        "今日の会議は長くなかった",
        "nagaku",
    );
    assert_eq!(r_nagaku["completed_sentence"], "今日の会議は長くなかった。");

    let r_kaeru = complete_prompt("st:lex.kaeru.go-home/probe", "行くの帰るの", "kaeru");
    assert_eq!(r_kaeru["completed_sentence"], "行くの？帰るの？");

    // B8 RPC end-to-end: `vocab:lex.mada.still` displays `まだ` while accepting both `まだ` and `未だ`.
    let mada_pack = json!({
        "schema": pack_doc["schema"],
        "edition_id": pack_doc["edition_id"],
        "rubric_eligible": false,
        "author": pack_doc["author"],
        "rubric_points": 0,
        "labels": pack_doc["labels"],
        "items": [clean_item("st:gram.ni.time/intro")],
        "vocab_items": [mada_vocab],
    });
    let mada_bytes = serde_json::to_vec(&mada_pack).unwrap();
    for (input, label) in [("まだ", "mada-kana"), ("未だ", "mada-kanji")] {
        let engine = kg_rpc::CoreSessionEngine::from_preview_pack_bytes(&mada_bytes)
            .expect("load mada pack");
        let store = kg_store::RedbEventStore::open(tmp.path().join(format!("{label}.redb"))).unwrap();
        let dispatcher = kg_rpc::RpcDispatcher::new(
            store,
            engine,
            kg_rpc::FixedClock::new(1_700_000_000_000),
        );
        let auth = kg_rpc::AuthContext::new(label);
        let next_res = dispatcher
            .handle_request(
                &auth,
                kg_rpc::JsonRpcRequest {
                    jsonrpc: kg_rpc::JSONRPC_VERSION.to_owned(),
                    id: Some(json!(1)),
                    method: kg_rpc::METHOD_SESSION_NEXT.to_owned(),
                    params: Some(json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": 0,
                        "session_id": "sv",
                        "activity_override": "vocab_standalone"
                    })),
                },
            )
            .result
            .unwrap();
        let rev = next_res["session_rev"].as_u64().unwrap();
        let done = dispatcher
            .handle_request(
                &auth,
                kg_rpc::JsonRpcRequest {
                    jsonrpc: kg_rpc::JSONRPC_VERSION.to_owned(),
                    id: Some(json!(2)),
                    method: kg_rpc::METHOD_ATTEMPT_SUBMIT.to_owned(),
                    params: Some(json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": "sv",
                        "input": input
                    })),
                },
            )
            .result
            .unwrap();
        assert_eq!(done["accepted"], true, "{label}: {done:?}");
        assert_eq!(done["completed"], true, "{label}: {done:?}");
        assert_eq!(done["accepted_answer"], "まだ", "{label}: {done:?}");
    }
}

#[test]
fn d53_off_target_notes_and_contextual_alt_note_ruby() {
    let tmp = TempDir::new().expect("tempdir");
    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            repo_root().join("data/staged").to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let doc: Value = serde_json::from_slice(&fs::read(&out_path).expect("read pack")).unwrap();
    let items = doc["items"].as_array().expect("items");

    // 1. Single-slot + multi-slot off_target_notes on st:gram.wa.topic/delayed_1.
    let wa = items
        .iter()
        .find(|it| it["id"] == "st:gram.wa.topic/delayed_1")
        .expect("st:gram.wa.topic/delayed_1");
    let wa_notes = wa["off_target_notes"]
        .as_object()
        .expect("delayed_1 off_target_notes");
    assert_eq!(
        wa_notes.get("part:ともだちが").and_then(Value::as_str),
        Some("Correct Japanese, but it answers \"who's going?\". は leaves room for \"but I'm not\".")
    );
    assert_eq!(
        wa_notes.get("ともだちがいきます").and_then(Value::as_str),
        Some("Correct Japanese, but it answers \"who's going?\". は leaves room for \"but I'm not\".")
    );
    assert_eq!(
        wa_notes.get("ともだちだけいきます").and_then(Value::as_str),
        Some("\"Only my friend is going.\" Clear and natural, without は.")
    );
    assert!(wa.get("off_target_notes_ruby").is_none());

    // 1b. Newly-promoted whole-sentence meaning_ok_no_target_credit alt on
    //     `st:gram.datta.plain-copula-past/delayed_1` preserves D53 `off_target_notes`.
    let datta = items
        .iter()
        .find(|it| it["id"] == "st:gram.datta.plain-copula-past/delayed_1")
        .expect("st:gram.datta.plain-copula-past/delayed_1");
    let datta_notes = datta["off_target_notes"]
        .as_object()
        .expect("datta delayed_1 off_target_notes");
    assert_eq!(
        datta_notes.get("おとうとのほんだよ").and_then(Value::as_str),
        Some("\"It's my little brother's book.\" Also natural, since the book hasn't changed hands.")
    );

    // 2. Contextual `alt_note` override resolved by `<sentence_id>#alt<n>` (1-based before filtering).
    let suruto = items
        .iter()
        .find(|it| it["id"] == "st:b52.disc.suruto.thereupon/delayed_1")
        .expect("st:b52.disc.suruto.thereupon/delayed_1");
    let key = "そぼにふるいしゃしんをみせたそのときそぼはわらった";
    assert_eq!(
        suruto["off_target_notes"][key],
        "その時 is \"at that moment\"."
    );
    assert_eq!(
        suruto["off_target_notes_ruby"][key],
        json!([
            { "text": "その" },
            { "text": "時", "reading": "とき" },
            { "text": " is \"at that moment\"." }
        ])
    );

    // 3. Synthetic 1-based `#alt<n>` index before sorting/filtering (`full_credit` at #alt1, `meaning_ok_no_target_credit` at #alt2).
    let synth_staged = tmp.path().join("synth-staged");
    let mut pack = minimal_unratified_content_pack();
    let note_kanji = "時が違います。";
    pack["learning_points"][0]["sentences"][0]["valid_alternatives"] = json!([
        {
            "japanese": "ともだちだけいきます。",
            "reading": "ともだちだけいきます。",
            "register": { "formality": "polite", "politeness": "masu" },
            "verdict": "full_credit",
            "slots": [
                { "slot": "SUBJ", "text": "ともだちだけ", "reading": "ともだちだけ", "lps": ["lp:sym.a"] },
                { "slot": "PRED", "text": "いきます", "reading": "いきます", "lps": [] }
            ]
        },
        {
            "japanese": "ともだちがいきます。",
            "reading": "ともだちがいきます。",
            "register": { "formality": "polite", "politeness": "masu" },
            "verdict": "meaning_ok_no_target_credit",
            "note": note_kanji,
            "slots": [
                { "slot": "SUBJ", "text": "ともだちが", "reading": "ともだちが", "lps": [] },
                { "slot": "PRED", "text": "いきます", "reading": "いきます", "lps": [] }
            ]
        }
    ]);
    write_minimal_staged_pack(&synth_staged, "synth-alt-note", &pack);
    let sent_id = pack["learning_points"][0]["sentences"][0]["id"]
        .as_str()
        .unwrap();
    let lp_id = pack["learning_points"][0]["id"].as_str().unwrap();
    let note_sha = sha256_hex(note_kanji.as_bytes());
    let pr_path = tmp.path().join("alt-note-pr.json");
    fs::write(
        &pr_path,
        serde_json::to_vec_pretty(&json!({
            "schema": "kotogram-prose-ruby/v1",
            "entries": {
                "違います": [{ "text": "違", "reading": "ちが" }, { "text": "います" }]
            },
            "contextual": {
                lp_id: [{
                    "field": "alt_note",
                    "item_id": format!("{sent_id}#alt2"),
                    "sha256": note_sha,
                    "surface": "時",
                    "segments": [{ "text": "時", "reading": "とき" }]
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let synth_out = tmp.path().join("synth-pack.json");
    let synth_res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            synth_staged.to_str().unwrap(),
            "--prose-ruby",
            pr_path.to_str().unwrap(),
            "--out",
            synth_out.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        synth_res.status.success(),
        "synthetic alt_note build-pack failed: {}",
        String::from_utf8_lossy(&synth_res.stderr)
    );
}

#[test]
fn multi_slot_credit_meaning_only_alt_grades_via_cli_and_rpc_without_branch_conflict() {
    let tmp = TempDir::new().expect("tempdir");
    let staged_dir = tmp.path().join("staged");
    let pack_dir = staged_dir.join("p2b-mini");
    fs::create_dir_all(&pack_dir).expect("create p2b-mini dir");

    let delayed_1 = json!({
        "id": "st:gram.datta.plain-copula-past/delayed_1",
        "role": "delayed_1",
        "prompt_en": "Casually say it was your little brother's book.",
        "register": {
            "politeness": "plain",
            "formality": "casual",
            "channel": "spoken",
            "honorific": "none",
            "policy": "required"
        },
        "japanese": "弟の本だった。",
        "reading": "おとうとのほんだった",
        "idiomatic": "It was my little brother's book.",
        "literal": "Was little brother's book.",
        "evidence": { "target_slots": ["COP"], "host_slots": ["N"] },
        "slots": [
            { "slot": "OWNER.N", "text": "弟", "reading": "おとうと", "span": [0, 1], "lps": [] },
            { "slot": "OWNER.P", "text": "の", "reading": "の", "span": [1, 2], "lps": [] },
            { "slot": "N", "text": "本", "reading": "ほん", "span": [2, 3], "lps": [] },
            { "slot": "COP", "text": "だった", "reading": "だった", "span": [3, 6], "lps": ["lp:gram.datta.plain-copula-past"] }
        ],
        "valid_alternatives": [
            {
                "id": "st:gram.datta.plain-copula-past/delayed_1#alt2",
                "japanese": "弟の本だよ。",
                "reading": "おとうとのほんだよ",
                "register": { "politeness": "plain", "formality": "casual", "channel": "spoken", "honorific": "none" },
                "verdict": "meaning_ok_no_target_credit",
                "slots": [
                    { "slot": "OWNER.N", "text": "弟", "reading": "おとうと", "span": [0, 1], "lps": [] },
                    { "slot": "OWNER.P", "text": "の", "reading": "の", "span": [1, 2], "lps": [] },
                    { "slot": "N", "text": "本", "reading": "ほん", "span": [2, 3], "lps": [] },
                    { "slot": "COP", "text": "だ", "reading": "だ", "span": [3, 4], "lps": [] },
                    { "slot": "SFP", "text": "よ", "reading": "よ", "span": [4, 5], "lps": [] }
                ]
            }
        ]
    });
    let doc = json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "p2b-mini",
        "edition": "v1.1.0",
        "rubric_eligible": true,
        "staging_status": "ratified_v1_1_0",
        "learning_points": [{
            "id": "lp:gram.datta.plain-copula-past",
            "band": "N5",
            "root": true,
            "status": "approved",
            "explanation": "Plain past copula.",
            "prereqs": { "any_of": [] },
            "contrast_near_misses": [],
            "sentences": [
                {
                    "id": "st:gram.datta.plain-copula-past/intro",
                    "role": "intro",
                    "prompt_en": "Casually say it was a book.",
                    "register": {
                        "politeness": "plain",
                        "formality": "casual",
                        "channel": "spoken",
                        "honorific": "none",
                        "policy": "required"
                    },
                    "japanese": "本だった。",
                    "reading": "ほんだった",
                    "idiomatic": "It was a book.",
                    "literal": "Was book.",
                    "evidence": { "target_slots": ["COP"], "host_slots": ["N"] },
                    "slots": [
                        { "slot": "N", "text": "本", "reading": "ほん", "span": [0, 1], "lps": [] },
                        { "slot": "COP", "text": "だった", "reading": "だった", "span": [1, 4], "lps": ["lp:gram.datta.plain-copula-past"] }
                    ],
                    "valid_alternatives": []
                },
                delayed_1
            ]
        }]
    });
    fs::write(
        pack_dir.join("content.json"),
        serde_json::to_vec_pretty(&doc).unwrap(),
    )
    .expect("write content.json");

    let pack_path = tmp.path().join("pack.json");
    let build = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            pack_path.to_str().unwrap(),
            "--allow-unratified",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        build.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let pack_bytes = fs::read(&pack_path).expect("read pack.json");
    let mut pack_val: Value = serde_json::from_slice(&pack_bytes).expect("parse pack.json");
    // Isolate `delayed_1` so `session.next` deals it immediately.
    pack_val["items"]
        .as_array_mut()
        .unwrap()
        .retain(|it| it["id"] == "st:gram.datta.plain-copula-past/delayed_1");
    let isolated_pack = tmp.path().join("isolated-pack.json");
    fs::write(&isolated_pack, serde_json::to_vec(&pack_val).unwrap()).unwrap();

    for (label, input) in [("jp", "弟の本だよ。"), ("kana", "おとうとのほんだよ")] {
        let db = tmp.path().join(format!("{label}.redb"));
        let next = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                isolated_pack.to_str().unwrap(),
            ],
            &[json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            })],
        );
        let mut rev = next[0]["result"]["session_rev"].as_u64().unwrap();
        let mut reqs = Vec::new();
        if next[0]["result"]["deal_mode"] == "teach" {
            reqs.push(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }
            }));
            rev += 1;
        }
        reqs.push(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "attempt.submit",
            "params": { "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": input }
        }));
        reqs.push(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "attempt.submit",
            "params": { "request_id": Uuid::new_v4(), "session_rev": rev + 1, "session_id": "s1", "input": "弟の本だった。" }
        }));
        let out = send_rpc_ndjson(
            &[
                "--state-db",
                db.to_str().unwrap(),
                "--profile",
                label,
                "--engine",
                "core",
                "--pack",
                isolated_pack.to_str().unwrap(),
            ],
            &reqs,
        );
        let off = &out[out.len() - 2]["result"];
        assert_eq!(off["accepted"], true, "{label}: {off:?}");
        assert_eq!(off["completed"], false, "{label}: {off:?}");
        assert_eq!(off["feedback_code"], "ACCEPTED_OFF_TARGET", "{label}: {off:?}");
        assert_ne!(off["feedback_code"], "REJECT_BRANCH_CONFLICT", "{label}: {off:?}");

        let done = &out[out.len() - 1]["result"];
        assert_eq!(done["completed"], true, "{label}: {done:?}");
        assert_eq!(done["feedback_code"], "ATTEMPT_COMPLETED", "{label}: {done:?}");
        assert_eq!(done["credit_tier"], "full_one_shot", "{label}: {done:?}");
        assert_eq!(done["credit_bps"], 10_000, "{label}: {done:?}");
        let target_ev = done["closure_evidence"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["lp_id"] == "lp:gram.datta.plain-copula-past")
            .expect("target LP evidence");
        assert!(
            matches!(
                target_ev["kind"].as_str(),
                Some("unaided_correct" | "assisted_or_hint")
            ),
            "{label}: {done:?}"
        );
    }
}

#[test]
fn compiled_pack_resolves_cat_a_aliases_and_unlocks_row7_blocked_lps() {
    let staged_dir = repo_root().join("data/staged");
    let tmp = TempDir::new().expect("tempdir");
    let out_path = tmp.path().join("pack.json");
    let res = run_kg(
        &[
            "corpus",
            "build-pack",
            "--staged-dir",
            staged_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--edition-id",
            "v1.1.0",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res.status.success(),
        "build-pack failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let doc: Value =
        serde_json::from_slice(&fs::read(&out_path).expect("read compiled pack")).unwrap();
    let items = doc["items"].as_array().expect("items array");
    let vocab_items = doc["vocab_items"].as_array().expect("vocab_items array");

    let mut all_refs: BTreeSet<String> = BTreeSet::new();
    let mut target_lps: BTreeSet<String> = BTreeSet::new();
    for it in items {
        target_lps.insert(it["target_lp"].as_str().unwrap().to_owned());
        if let Some(sups) = it.get("support_lps").and_then(Value::as_array) {
            for s in sups {
                all_refs.insert(s.as_str().unwrap().to_owned());
            }
        }
        if let Some(pres) = it.get("prereq_lps").and_then(Value::as_array) {
            for p in pres {
                all_refs.insert(p.as_str().unwrap().to_owned());
            }
        }
        if let Some(pany) = it.get("prereq_any_of").and_then(Value::as_array) {
            for br in pany {
                for p in br.as_array().unwrap() {
                    all_refs.insert(p.as_str().unwrap().to_owned());
                }
            }
        }
    }
    for legacy in [
        "lp:lex.michi.road",
        "lp:lex.keisan-suru.calculate",
        "lp:lex.shinpai.worry-noun",
        "lp:lex.kata.person-respectful",
        "lp:disc.arigatou-gozaimashita",
        "lp:morph.plain-neg.irreg-suru",
    ] {
        assert!(
            !all_refs.contains(legacy),
            "compiled pack should have canonicalized {legacy}"
        );
    }

    // Verify Row 7 monotone closure (Track-P + Track-L) reaches 2,846 / 2,876.
    let mut known: BTreeSet<String> = vocab_items
        .iter()
        .map(|v| v["lp_id"].as_str().unwrap().to_owned())
        .collect();
    loop {
        let mut added = BTreeSet::new();
        for it in items {
            let tlp = it["target_lp"].as_str().unwrap();
            if known.contains(tlp) {
                continue;
            }
            let sup_ok = it
                .get("support_lps")
                .and_then(Value::as_array)
                .is_none_or(|arr| arr.iter().all(|x| known.contains(x.as_str().unwrap())));
            let pre_ok = it
                .get("prereq_lps")
                .and_then(Value::as_array)
                .is_none_or(|arr| arr.iter().all(|x| known.contains(x.as_str().unwrap())));
            let pany = it.get("prereq_any_of").and_then(Value::as_array);
            let pany_ok = pany.is_none_or(|arr| {
                arr.is_empty()
                    || arr.iter().any(|br| {
                        br.as_array()
                            .unwrap()
                            .iter()
                            .all(|x| known.contains(x.as_str().unwrap()))
                    })
            });
            if sup_ok && pre_ok && pany_ok {
                added.insert(tlp.to_owned());
            }
        }
        if added.is_empty() {
            break;
        }
        known.extend(added);
    }

    let reached = target_lps.intersection(&known).count();
    assert_eq!(target_lps.len(), 2876);
    assert!(
        reached >= 2846,
        "expected Row 7 Track-P+L >= 2846 / 2876, got {reached}"
    );
    for expected_unlocked in [
        "lp:disc.hitotsu-wa.one-of-them-is",
        "lp:disc.tsukimashite-wa.accordingly-polite",
        "lp:gram.beku-shite.bound-to",
        "lp:gram.beku.in-order-to",
        "lp:gram.koso-are.if-anything",
        "lp:gram.to-natte-iru.is-set-as",
        "lp:gram.to-wa-iu-mono-no.although-granted",
    ] {
        assert!(
            known.contains(expected_unlocked),
            "expected Cat-A aliases to unlock {expected_unlocked} in Row 7"
        );
    }
}
