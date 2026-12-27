//! Extended golden keystroke regression tests for `kg-input` (`R6-IME-X01..X15`).
//!
//! SYMBOLIC_FIXTURE: Technical romaji/kana keystroke fixtures (0 rubric pts;
//! not learner-facing prose). Kept in a separate integration test file so the
//! frozen `crates/kg-input/tests/golden_transcripts.rs` digest pinned by
//! `frozen-subgates.json` (`R6-IME-01..11`) stays unchanged.
//!
//! NOTE: These tests run on the native host target (or whatever target `cargo
//! test` targets). Native `#[cfg(feature = "wasm")]` checks exercise the
//! `WasmInputSession` Rust wrapper only and do NOT verify
//! `wasm32-unknown-unknown` compilation (`R6-IME-15`) or cross-target CLI=WASM
//! execution parity (`R6-IME-16`).

use std::collections::BTreeSet;

use kg_input::table::{
    exact_match, hiragana_to_katakana, is_geminatable_consonant, is_strict_prefix, map_punctuation,
    ROMAJI_TABLE,
};
use kg_input::transcript::{verify_transcript, ExpectedStep, GoldenTranscript, TranscriptStep};
#[cfg(feature = "wasm")]
use kg_input::wasm::WasmInputSession;
use kg_input::{normalize_nfc, to_kana, InputConfig, InputEngine, InputEvent, ScriptMode};
use unicode_normalization::UnicodeNormalization;

fn step(event: InputEvent, display: &str) -> TranscriptStep {
    TranscriptStep {
        event,
        expect: ExpectedStep {
            display: display.to_string(),
            committed: None,
            pending_romaji: None,
            ime_preedit: None,
            submitted: None,
            mode: None,
        },
    }
}

fn step_full(
    event: InputEvent,
    display: &str,
    committed: &str,
    pending_romaji: &str,
    submitted: Option<&str>,
) -> TranscriptStep {
    TranscriptStep {
        event,
        expect: ExpectedStep {
            display: display.to_string(),
            committed: Some(committed.to_string()),
            pending_romaji: Some(pending_romaji.to_string()),
            ime_preedit: None,
            submitted: submitted.map(str::to_string),
            mode: None,
        },
    }
}

fn key_type_enter(config: InputConfig, s: &str) -> String {
    let mut engine = InputEngine::new(config);
    for ch in s.chars() {
        engine.push_key(ch);
    }
    engine
        .enter()
        .expect("enter must submit when not composing")
}

/// R6-IME-X01: `n` / `nn` / `n'` before vowels, `y`-glides, consonants, and `ny` fallbacks.
#[test]
fn r6_ime_x01_n_before_vowels_ny_glide_and_consonants() {
    let cases = [
        // Before vowels: bare n binds vowel; n' and nn commit ん eagerly.
        ("tani", "たに"),
        ("tan'i", "たんい"),
        ("tanni", "たんい"),
        ("tannni", "たんに"),
        ("an'a", "あんあ"),
        ("an'i", "あんい"),
        ("an'u", "あんう"),
        ("an'e", "あんえ"),
        ("an'o", "あんお"),
        ("anna", "あんあ"),
        ("anni", "あんい"),
        ("annu", "あんう"),
        ("anne", "あんえ"),
        ("anno", "あんお"),
        ("inori", "いのり"),
        ("in'ori", "いんおり"),
        ("innori", "いんおり"),
        ("innnori", "いんのり"),
        // y-glide: ny vs n'y vs nny vs nnny
        ("nya", "にゃ"),
        ("nyi", "にぃ"),
        ("nyu", "にゅ"),
        ("nye", "にぇ"),
        ("nyo", "にょ"),
        ("n'ya", "んや"),
        ("n'yu", "んゆ"),
        ("n'yo", "んよ"),
        ("nnya", "んや"),
        ("nnyu", "んゆ"),
        ("nnyo", "んよ"),
        ("nnnya", "んにゃ"),
        ("nnnyu", "んにゅ"),
        ("nnnyo", "んにょ"),
        ("kinyu", "きにゅ"),
        ("kin'yu", "きんゆ"),
        ("kinnyu", "きんゆ"),
        ("kinnnyu", "きんにゅ"),
        // nn + consonant, nn + apostrophe, n + double apostrophe
        ("nnka", "んか"),
        ("nn'", "ん'"),
        ("n''", "ん'"),
        // ny followed by non-vowel or boundary
        ("ny", "んy"),
        ("Ny", "ンy"),
        ("NY", "ンY"),
        ("nY", "んY"),
        ("ny'", "んy'"),
        ("ny-", "んyー"),
        ("nyna", "んyな"),
        ("nyn", "んyん"),
        ("nyya", "んyや"),
        ("nyltsa", "んylつぁ"),
        // Non-Hepburn mb/mp remain literal m
        ("shinbun", "しんぶん"),
        ("shimbun", "しmぶん"),
        ("enpitsu", "えんぴつ"),
        ("empitsu", "えmぴつ"),
    ];
    for (romaji, expected) in cases {
        assert_eq!(
            key_type_enter(InputConfig::default(), romaji),
            expected,
            "key-by-key mismatch for `{romaji}`"
        );
        assert_eq!(
            to_kana(romaji, ScriptMode::Auto),
            expected,
            "to_kana mismatch for `{romaji}`"
        );
    }

    // n before every ASCII consonant other than n/y commits ん immediately.
    for ch in 'a'..='z' {
        if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'n' | 'y') {
            continue;
        }
        let mut engine = InputEngine::default();
        engine.push_key('n');
        assert_eq!(engine.committed(), "");
        assert_eq!(engine.pending_romaji(), "n");
        engine.push_key(ch);
        assert_eq!(engine.committed(), "ん", "n before `{ch}` must commit ん");
        assert_eq!(engine.pending_romaji(), ch.to_string());
    }
}

/// R6-IME-X02: Step-by-step `kon'nichiha` / `konnnichiha` / `konnichiha` / `konnichiwa` (PW-5).
///
/// Under live-IME eager `nn` commit (`nn` -> `ん`), typing `konnichiha` yields
/// `こんいちは` and `konnichiwa` yields `こんいちわ`; learners type `kon'nichiha`
/// or `konnnichiha` for `こんにちは` (and `kon'nichiwa` / `konnnichiwa` for `こんにちわ`).
#[test]
fn r6_ime_x02_konnichiwa_konnichiha_variants_step_by_step() {
    let transcript = GoldenTranscript {
        name: "konnichiwa_konnichiha_variants".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // kon'nichiha -> こんにちは
            step_full(InputEvent::Key { ch: 'k' }, "k", "", "k", None),
            step_full(InputEvent::Key { ch: 'o' }, "こ", "こ", "", None),
            step_full(InputEvent::Key { ch: 'n' }, "こn", "こ", "n", None),
            step_full(InputEvent::Key { ch: '\'' }, "こん", "こん", "", None),
            step_full(InputEvent::Key { ch: 'n' }, "こんn", "こん", "n", None),
            step_full(InputEvent::Key { ch: 'i' }, "こんに", "こんに", "", None),
            step(InputEvent::Key { ch: 'c' }, "こんにc"),
            step(InputEvent::Key { ch: 'h' }, "こんにch"),
            step_full(
                InputEvent::Key { ch: 'i' },
                "こんにち",
                "こんにち",
                "",
                None,
            ),
            step(InputEvent::Key { ch: 'h' }, "こんにちh"),
            step_full(
                InputEvent::Key { ch: 'a' },
                "こんにちは",
                "こんにちは",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("こんにちは")),
            // konnnichiha -> こんにちは
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'o' }, "こ"),
            step(InputEvent::Key { ch: 'n' }, "こn"),
            step_full(InputEvent::Key { ch: 'n' }, "こん", "こん", "", None),
            step_full(InputEvent::Key { ch: 'n' }, "こんn", "こん", "n", None),
            step_full(InputEvent::Key { ch: 'i' }, "こんに", "こんに", "", None),
            step(InputEvent::Key { ch: 'c' }, "こんにc"),
            step(InputEvent::Key { ch: 'h' }, "こんにch"),
            step(InputEvent::Key { ch: 'i' }, "こんにち"),
            step(InputEvent::Key { ch: 'h' }, "こんにちh"),
            step(InputEvent::Key { ch: 'a' }, "こんにちは"),
            step_full(InputEvent::Enter, "", "", "", Some("こんにちは")),
            // konnichiwa -> こんいちわ (eager nn commit)
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'o' }, "こ"),
            step(InputEvent::Key { ch: 'n' }, "こn"),
            step_full(InputEvent::Key { ch: 'n' }, "こん", "こん", "", None),
            step_full(InputEvent::Key { ch: 'i' }, "こんい", "こんい", "", None),
            step(InputEvent::Key { ch: 'c' }, "こんいc"),
            step(InputEvent::Key { ch: 'h' }, "こんいch"),
            step(InputEvent::Key { ch: 'i' }, "こんいち"),
            step(InputEvent::Key { ch: 'w' }, "こんいちw"),
            step(InputEvent::Key { ch: 'a' }, "こんいちわ"),
            step_full(InputEvent::Enter, "", "", "", Some("こんいちわ")),
        ],
    };
    verify_transcript(&transcript).expect("konnichiwa/konnichiha transcript must pass");

    let variants = [
        ("konnichiha", "こんいちは"),
        ("konnichiwa", "こんいちわ"),
        ("kon'nichiha", "こんにちは"),
        ("konnnichiha", "こんにちは"),
        ("kon'nichiwa", "こんにちわ"),
        ("konnnichiwa", "こんにちわ"),
        ("KONNICHIHA", "コンイチハ"),
        ("KONNICHIWA", "コンイチワ"),
        ("KON'NICHIHA", "コンニチハ"),
        ("KONNNICHIWA", "コンニチワ"),
    ];
    for (romaji, expected) in variants {
        assert_eq!(to_kana(romaji, ScriptMode::Auto), expected, "{romaji}");
    }
}

/// R6-IME-X03: Trailing single `n`/`N` across boundaries, modes, and empty `Enter`.
#[test]
fn r6_ime_x03_trailing_n_across_boundaries_and_modes() {
    let mut engine = InputEngine::default();
    assert_eq!(engine.enter().as_deref(), Some(""));

    // Boundaries in Auto mode
    let boundary_cases = [
        ("n ", "ん "),
        ("n1", "ん1"),
        ("n-", "んー"),
        ("n.", "ん。"),
        ("nあ", "んあ"),
        ("N ", "ン "),
        ("N-", "ンー"),
        ("N.", "ン。"),
        ("Nn", "ん"),
        ("nN", "ん"),
        ("NN", "ン"),
        ("N'", "ン"),
        ("n'", "ん"),
    ];
    for (input, expected) in boundary_cases {
        assert_eq!(
            key_type_enter(InputConfig::default(), input),
            expected,
            "Auto boundary `{input}`"
        );
    }

    // Hiragana mode forces lowercase output even for uppercase N
    for (input, expected) in [
        ("N", "ん"),
        ("N'", "ん"),
        ("NN", "ん"),
        ("N-", "んー"),
        ("HON", "ほん"),
    ] {
        assert_eq!(
            to_kana(input, ScriptMode::Hiragana),
            expected,
            "Hiragana `{input}`"
        );
    }

    // Katakana mode forces katakana output even for lowercase n
    for (input, expected) in [
        ("n", "ン"),
        ("n'", "ン"),
        ("nn", "ン"),
        ("n-", "ンー"),
        ("hon", "ホン"),
    ] {
        assert_eq!(
            to_kana(input, ScriptMode::Katakana),
            expected,
            "Katakana `{input}`"
        );
    }

    // flush_pending_all commits trailing n without clearing committed buffer
    let mut keep = InputEngine::default();
    for ch in "kan".chars() {
        keep.push_key(ch);
    }
    keep.flush_pending_all();
    assert_eq!(keep.committed(), "かん");
    assert_eq!(keep.pending_romaji(), "");
    assert_eq!(keep.enter().as_deref(), Some("かん"));
}

/// R6-IME-X04: Doubled consonants, sokuon matrix, `tch`/`cch`, and fallback behavior.
#[test]
fn r6_ime_x04_doubled_consonants_and_sokuon_matrix() {
    let cases = [
        ("kitte", "きって"),
        ("zasshi", "ざっし"),
        ("matcha", "まっちゃ"),
        ("maccha", "まっちゃ"),
        ("kocchi", "こっち"),
        ("kotchi", "こっち"),
        ("tchatchitchutchetcho", "っちゃっちっちゅっちぇっちょ"),
        ("cchacchicchuccheccho", "っちゃっちっちゅっちぇっちょ"),
        ("ttya", "っちゃ"),
        ("ccya", "っちゃ"),
        ("hakkyou", "はっきょう"),
        ("ttsu", "っつ"),
        ("ddya", "っぢゃ"),
        ("ffya", "っふゃ"),
        ("ttsa", "っつぁ"),
        ("ssha", "っしゃ"),
        ("jja", "っじゃ"),
        ("hha", "っは"),
        ("bba", "っば"),
        ("ppa", "っぱ"),
        ("mma", "っま"),
        ("rra", "っら"),
        ("vva", "っゔぁ"),
        ("wwa", "っわ"),
        ("qqa", "っくぁ"),
        ("zza", "っざ"),
        ("KITTE", "キッテ"),
        ("ZASSHI", "ザッシ"),
        ("MATCHA", "マッチャ"),
        ("TCHA", "ッチャ"),
        ("Tcha", "っちゃ"),
        ("tCHA", "っちゃ"),
        ("Ppa", "っぱ"),
        ("PPa", "ッぱ"),
        ("pPA", "っパ"),
        // Non-geminating / invalid-prefix fallbacks
        ("tcca", "tっcあ"),
        ("tchka", "tchか"),
        ("ttcha", "っっちゃ"),
        ("tcya", "tちゃ"),
        ("shya", "sひゃ"),
        ("lla", "lぁ"),
        ("xxa", "xぁ"),
        ("yya", "yや"),
        ("nna", "んあ"),
    ];
    for (romaji, expected) in cases {
        assert_eq!(to_kana(romaji, ScriptMode::Auto), expected, "{romaji}");
    }

    let expected_geminatable = "bcdfghjkmpqrstvwz";
    for b in b'a'..=b'z' {
        let should = expected_geminatable.as_bytes().contains(&b);
        assert_eq!(
            is_geminatable_consonant(b),
            should,
            "is_geminatable_consonant({:?})",
            b as char
        );
    }
}

/// R6-IME-X05: Complete yoon contractions and extended loanword rows (lower & katakana).
#[test]
fn r6_ime_x05_yoon_contractions_complete_rows() {
    let cases = [
        ("kyakyikyukyokye", "きゃきぃきゅきょきぇ"),
        ("shashishushesho", "しゃししゅしぇしょ"),
        ("syasyisyusyesyo", "しゃしぃしゅしぇしょ"),
        ("chachichuchecho", "ちゃちちゅちぇちょ"),
        ("tyatyityutyetyo", "ちゃちぃちゅちぇちょ"),
        ("cyacyicyucyecyo", "ちゃちぃちゅちぇちょ"),
        ("jajijujejo", "じゃじじゅじぇじょ"),
        ("zyazyizyuzyezyo", "じゃじぃじゅじぇじょ"),
        ("jyajyijyujyejyo", "じゃじぃじゅじぇじょ"),
        ("dyadyidyudyedyo", "ぢゃぢぃぢゅぢぇぢょ"),
        ("pyapyipyupyepyo", "ぴゃぴぃぴゅぴぇぴょ"),
        ("fyafyifyufyefyo", "ふゃふぃふゅふぇふょ"),
        ("tsatsitsetso", "つぁつぃつぇつぉ"),
        ("fafifufefo", "ふぁふぃふふぇふぉ"),
        ("vavivuvevo", "ゔぁゔぃゔゔぇゔぉ"),
        ("vyavyuvyo", "ゔゃゔゅゔょ"),
        ("wiwewoye", "うぃうぇをいぇ"),
        ("thathithuthetho", "てゃてぃてゅてぇてょ"),
        ("dhadhidhudhedho", "でゃでぃでゅでぇでょ"),
        ("twatwitwutwetwo", "とぁとぃとぅとぇとぉ"),
        ("dwadwidwudwedwo", "どぁどぃどぅどぇどぉ"),
        ("kwakwikwukwekwo", "くぁくぃくぅくぇくぉ"),
        ("gwagwigwugwegwo", "ぐぁぐぃぐぅぐぇぐぉ"),
        ("swaswiswusweswo", "すぁすぃすぅすぇすぉ"),
        ("fwafwifwufwefwo", "ふぁふぃふぅふぇふぉ"),
        ("whawhiwhuwhewho", "うぁうぃううぇうぉ"),
        ("qaqiquqeqo", "くぁくぃくくぇくぉ"),
        ("dzidzu", "ぢづ"),
    ];
    for (romaji, expected) in cases {
        assert_eq!(
            to_kana(romaji, ScriptMode::Auto),
            expected,
            "lower `{romaji}`"
        );
        assert_eq!(
            to_kana(&romaji.to_ascii_uppercase(), ScriptMode::Auto),
            hiragana_to_katakana(expected),
            "UPPER `{romaji}`"
        );
    }
}

/// R6-IME-X06: Small kana `x`/`l` prefixes across all modes and partial-prefix fallbacks.
#[test]
fn r6_ime_x06_small_kana_x_and_l_all_modes_and_prefixes() {
    let cases = [
        ("xaxixuxexo", "ぁぃぅぇぉ", "ァィゥェォ"),
        ("lalilulelo", "ぁぃぅぇぉ", "ァィゥェォ"),
        ("xyaxyixyuxyexyo", "ゃぃゅぇょ", "ャィュェョ"),
        ("lyalyilyulyelyo", "ゃぃゅぇょ", "ャィュェョ"),
        ("xtuxtsultultsu", "っっっっ", "ッッッッ"),
        ("xwalwa", "ゎゎ", "ヮヮ"),
        ("xkalkaxkelke", "ヵヵヶヶ", "ヵヵヶヶ"),
    ];
    for (romaji, hira, kata) in cases {
        assert_eq!(to_kana(romaji, ScriptMode::Auto), hira);
        assert_eq!(to_kana(romaji, ScriptMode::Hiragana), hira);
        assert_eq!(to_kana(romaji, ScriptMode::Katakana), kata);
        assert_eq!(
            to_kana(&romaji.to_ascii_uppercase(), ScriptMode::Auto),
            kata
        );
        assert_eq!(
            to_kana(&romaji.to_ascii_uppercase(), ScriptMode::Hiragana),
            hira
        );
    }

    assert_eq!(to_kana("ltsa", ScriptMode::Auto), "lつぁ");
    assert_eq!(to_kana("xtska", ScriptMode::Auto), "xtsか");
    assert_eq!(to_kana("lka", ScriptMode::Auto), "ヵ");
    assert_eq!(to_kana("xke", ScriptMode::Auto), "ヶ");
}

/// R6-IME-X07: Long vowel `-` -> `ー`, punctuation mapping, and NFC (not NFKC) normalization.
#[test]
fn r6_ime_x07_long_vowel_punctuation_and_nfc_vs_nfkc() {
    let punct_pairs = [
        ('-', 'ー'),
        ('.', '。'),
        (',', '、'),
        ('[', '「'),
        (']', '」'),
        ('/', '・'),
        ('~', '〜'),
        ('!', '！'),
        ('?', '？'),
    ];
    for (ascii, jp) in punct_pairs {
        assert_eq!(map_punctuation(ascii, true), Some(jp));
        if ascii == '-' {
            assert_eq!(map_punctuation(ascii, false), Some('ー'));
        } else {
            assert_eq!(map_punctuation(ascii, false), None);
        }
    }

    // Apostrophe outside n' stays literal
    assert_eq!(to_kana("'", ScriptMode::Auto), "'");
    assert_eq!(to_kana("k'", ScriptMode::Auto), "k'");
    assert_eq!(to_kana("ka'i", ScriptMode::Auto), "か'い");

    // NFC (NOT NFKC): space, digits, unmapped ASCII punct, fullwidth forms, and
    // halfwidth katakana pass through without compatibility folding.
    let passthrough = " 0123456789:()ａＡ１\u{3000}ｶﾞ";
    assert_eq!(to_kana(passthrough, ScriptMode::Auto), passthrough);
    assert_eq!(normalize_nfc(passthrough), passthrough);

    // Cross-boundary NFC composition via keystroke, paste, and composition_end
    let mut engine = InputEngine::default();
    engine.push_key('k');
    engine.push_key('a');
    engine.push_key('\u{3099}');
    assert_eq!(engine.committed(), "が");
    assert_eq!(engine.enter().as_deref(), Some("が"));

    engine.paste("ウ");
    engine.paste("\u{3099}");
    assert_eq!(engine.enter().as_deref(), Some("ヴ"));

    engine.paste("ハ");
    engine.composition_start();
    engine.composition_end("\u{309A}");
    assert_eq!(engine.enter().as_deref(), Some("パ"));

    // Canonical combining class reordering (U+0327 CCC=202 before U+0301 CCC=230)
    engine.paste("a\u{0301}\u{0327}");
    let reordered = engine.enter().unwrap();
    let expected_nfc: String = "a\u{0301}\u{0327}".nfc().collect();
    assert_eq!(reordered, expected_nfc);
    assert_eq!(reordered.nfc().collect::<String>(), reordered);
}

/// R6-IME-X08: Katakana toggle restoration, PW-4 loanwords (`ドア`/`チーム`), and `hiragana_to_katakana`.
#[test]
fn r6_ime_x08_katakana_toggle_pw4_loanwords_and_mode_restore() {
    // PW-4 loanwords: UPPER / Katakana lock yield katakana; lowercase yields hiragana.
    assert_eq!(to_kana("DOA", ScriptMode::Auto), "ドア");
    assert_eq!(to_kana("CHI-MU", ScriptMode::Auto), "チーム");
    assert_eq!(to_kana("doa", ScriptMode::Katakana), "ドア");
    assert_eq!(to_kana("chi-mu", ScriptMode::Katakana), "チーム");
    assert_eq!(to_kana("doa", ScriptMode::Auto), "どあ");
    assert_eq!(to_kana("chi-mu", ScriptMode::Auto), "ちーむ");
    assert_eq!(hiragana_to_katakana("どあ"), "ドア");
    assert_eq!(hiragana_to_katakana("ちーむ"), "チーム");
    assert_eq!(
        hiragana_to_katakana("ゕゖゔっー漢字ABC"),
        "ヵヶヴッー漢字ABC"
    );

    // Hiragana -> ToggleKatakana -> Katakana -> ToggleKatakana -> Hiragana
    let mut engine = InputEngine::new(InputConfig {
        initial_mode: ScriptMode::Hiragana,
        ..InputConfig::default()
    });
    assert!(!engine.is_katakana_locked());
    engine.toggle_katakana();
    assert_eq!(engine.mode(), ScriptMode::Katakana);
    assert!(engine.is_katakana_locked());
    engine.paste("kkatcha");
    assert_eq!(engine.enter().as_deref(), Some("ッカッチャ"));
    engine.toggle_katakana();
    assert_eq!(engine.mode(), ScriptMode::Hiragana);
    assert!(!engine.is_katakana_locked());
    engine.paste("KKATCHA");
    assert_eq!(engine.enter().as_deref(), Some("っかっちゃ"));

    // initial_mode: Katakana toggles back to Auto
    let mut kata_init = InputEngine::new(InputConfig {
        initial_mode: ScriptMode::Katakana,
        ..InputConfig::default()
    });
    assert!(kata_init.is_katakana_locked());
    kata_init.toggle_katakana();
    assert_eq!(kata_init.mode(), ScriptMode::Auto);

    // Clear preserves mode and prev_non_katakana
    engine.set_mode(ScriptMode::Hiragana);
    engine.set_mode(ScriptMode::Katakana);
    engine.paste("doa");
    engine.clear();
    assert_eq!(engine.display_text(), "");
    assert_eq!(engine.mode(), ScriptMode::Katakana);
    engine.toggle_katakana();
    assert_eq!(engine.mode(), ScriptMode::Hiragana);
}

/// R6-IME-X09: Backspace over partial romaji, committed kana, multi-codepoint graphemes, and IME preedit.
#[test]
fn r6_ime_x09_backspace_partial_romaji_and_complex_graphemes() {
    let mut engine = InputEngine::default();
    for ch in "xts".chars() {
        engine.push_key(ch);
    }
    assert_eq!(engine.pending_romaji(), "xts");
    engine.backspace();
    assert_eq!(engine.pending_romaji(), "xt");
    engine.backspace();
    assert_eq!(engine.pending_romaji(), "x");
    engine.push_key('a');
    assert_eq!(engine.committed(), "ぁ");
    assert_eq!(engine.pending_romaji(), "");

    // Committed yoon deletes one kana grapheme at a time (ゃ then き)
    engine.clear();
    engine.paste("kya");
    assert_eq!(engine.committed(), "きゃ");
    engine.backspace();
    assert_eq!(engine.committed(), "き");
    engine.backspace();
    assert_eq!(engine.committed(), "");

    // Multi-codepoint extended grapheme clusters delete atomically
    for cluster in [
        "か\u{3099}", // NFC -> が
        "ハ\u{309A}", // NFC -> パ
        "ウ\u{3099}", // NFC -> ヴ
        "葛\u{E0100}",
        "が\u{0301}",
        "🇯🇵",
        "👨\u{200D}👩\u{200D}👧",
    ] {
        engine.clear();
        engine.paste("あ");
        engine.paste(cluster);
        engine.backspace();
        assert_eq!(
            engine.committed(),
            "あ",
            "single backspace must remove whole grapheme `{cluster:?}`"
        );
    }

    // Backspace during active composition trims preedit only and never erases committed text
    engine.clear();
    engine.paste("あ");
    engine.composition_start();
    engine.composition_update("か\u{3099}葛\u{E0100}");
    assert_eq!(engine.ime_preedit(), "が葛\u{E0100}");
    engine.backspace();
    assert_eq!(engine.ime_preedit(), "が");
    engine.backspace();
    assert_eq!(engine.ime_preedit(), "");
    engine.backspace();
    engine.backspace();
    assert_eq!(engine.committed(), "あ");
    assert!(engine.is_composing());
}

/// R6-IME-X10: Multi-char paste (romaji, kana/kanji, mixed) and empty-paste no-op regression.
#[test]
fn r6_ime_x10_paste_romaji_kana_kanji_and_empty_paste_noop() {
    // Regression: empty paste must NOT flush pending `n`
    let mut engine = InputEngine::default();
    for ch in "kan".chars() {
        engine.push_key(ch);
    }
    engine.paste("");
    assert_eq!(engine.committed(), "か");
    assert_eq!(engine.pending_romaji(), "n");
    engine.push_key('a');
    assert_eq!(engine.enter().as_deref(), Some("かな"));

    // Regression: empty paste during active IME composition must NOT commit preedit
    engine.composition_start();
    engine.composition_update("にほん");
    engine.paste("");
    assert!(engine.is_composing());
    assert_eq!(engine.ime_preedit(), "にほん");
    assert_eq!(engine.committed(), "");
    engine.composition_cancel();

    // Direct Japanese kana/kanji, romaji, and mixed pastes
    assert_eq!(
        to_kana("昨日水を飲みました。", ScriptMode::Auto),
        "昨日水を飲みました。"
    );
    assert_eq!(
        to_kana("kinou 水 wo nomimashita.", ScriptMode::Auto),
        "きのう 水 を のみました。"
    );
    assert_eq!(to_kana("DOA wo akeru", ScriptMode::Auto), "ドア を あける");

    // Pending `n` interaction with pasted stream
    let pending_n_cases = [
        ("a", "かな"),
        ("'a", "かんあ"),
        ("'", "かん"),
        ("yu", "かにゅ"),
        ("'yu", "かんゆ"),
        ("na", "かんあ"),
        ("じ", "かんじ"),
    ];
    for (pasted, expected) in pending_n_cases {
        engine.clear();
        for ch in "kan".chars() {
            engine.push_key(ch);
        }
        engine.paste(pasted);
        assert_eq!(engine.enter().as_deref(), Some(expected), "kan + {pasted}");
    }

    // Trailing `ny` stays pending after paste (only single `n` flushes)
    engine.clear();
    engine.paste("kony");
    assert_eq!(engine.committed(), "こ");
    assert_eq!(engine.pending_romaji(), "ny");
    engine.push_key('a');
    assert_eq!(engine.enter().as_deref(), Some("こにゃ"));

    // Paste during active composition commits preedit with cross-boundary NFC
    engine.clear();
    engine.composition_start();
    engine.composition_update("か");
    engine.paste("\u{3099}っこう");
    assert!(!engine.is_composing());
    assert_eq!(engine.ime_preedit(), "");
    assert_eq!(engine.enter().as_deref(), Some("がっこう"));

    // NFD Latin paste composes before romaji lookup (`e\u{0301}` -> `é`, not `え\u{0301}`)
    assert_eq!(to_kana("e\u{0301}", ScriptMode::Auto), "é");
    assert_eq!(to_kana("n\u{0303}", ScriptMode::Auto), "ñ");
}

/// R6-IME-X11: OS IME composition lifecycle, exact `submitted.is_none()`/`is_composing`,
/// and single-shot `composition_end` regression.
#[test]
fn r6_ime_x11_ime_composition_lifecycle_and_stray_end_regression() {
    // Regression: single-shot composition_end without composition_start flushes pending romaji first
    let mut engine = InputEngine::default();
    for ch in "kin".chars() {
        engine.push_key(ch);
    }
    let out = engine.apply(InputEvent::CompositionEnd {
        text: "日本".to_string(),
    });
    assert!(!out.snapshot.is_composing);
    assert_eq!(out.snapshot.committed, "きん日本");
    assert_eq!(out.snapshot.pending_romaji, "");
    assert_eq!(out.snapshot.display, "きん日本");
    assert_eq!(out.submitted, None);
    engine.push_key('a');
    assert_eq!(engine.enter().as_deref(), Some("きん日本あ"));

    // Single-shot composition_end with pending non-n consonant
    engine.push_key('k');
    engine.composition_end("本");
    assert_eq!(engine.committed(), "k本");
    assert_eq!(engine.pending_romaji(), "");
    engine.clear();

    // Stray empty composition_end while inactive does not flush pending `n`
    for ch in "kan".chars() {
        engine.push_key(ch);
    }
    engine.composition_end("");
    assert_eq!(engine.committed(), "か");
    assert_eq!(engine.pending_romaji(), "n");
    assert!(!engine.is_composing());

    // Stray composition_cancel while inactive does not disturb pending `n`
    engine.composition_cancel();
    assert_eq!(engine.pending_romaji(), "n");
    engine.clear();

    // composition_update without prior composition_start auto-starts, flushes pending `n`, NFC-normalizes
    for ch in "kan".chars() {
        engine.push_key(ch);
    }
    let out = engine.apply(InputEvent::CompositionUpdate {
        preedit: "か\u{3099}".to_string(),
    });
    assert!(out.snapshot.is_composing);
    assert_eq!(out.snapshot.committed, "かん");
    assert_eq!(out.snapshot.pending_romaji, "");
    assert_eq!(out.snapshot.ime_preedit, "が");
    assert_eq!(out.submitted, None);

    // Enter during composition returns exact None and preserves buffers
    let enter_out = engine.apply(InputEvent::Enter);
    assert_eq!(enter_out.submitted, None);
    assert!(enter_out.snapshot.is_composing);
    assert_eq!(enter_out.snapshot.display, "かんが");

    // Duplicate composition_start resets preedit without touching committed
    let dup_out = engine.apply(InputEvent::CompositionStart);
    assert!(dup_out.snapshot.is_composing);
    assert_eq!(dup_out.snapshot.committed, "かん");
    assert_eq!(dup_out.snapshot.ime_preedit, "");

    // Empty composition_end while composing exits cleanly without altering committed
    engine.composition_update("x");
    let empty_end = engine.apply(InputEvent::CompositionEnd {
        text: String::new(),
    });
    assert!(!empty_end.snapshot.is_composing);
    assert_eq!(empty_end.snapshot.ime_preedit, "");
    assert_eq!(empty_end.snapshot.committed, "かん");
    assert_eq!(empty_end.submitted, None);

    // Clear during composition exits composition and preserves script mode
    engine.set_mode(ScriptMode::Katakana);
    engine.composition_start();
    engine.composition_update("テスト");
    let cleared = engine.apply(InputEvent::Clear);
    assert!(!cleared.snapshot.is_composing);
    assert_eq!(cleared.snapshot.display, "");
    assert_eq!(cleared.snapshot.mode, ScriptMode::Katakana);
    assert_eq!(cleared.submitted, None);
}

/// R6-IME-X12: Programmatic `ROMAJI_TABLE` invariants, NFC outputs, and exhaustive reachable-prefix check.
#[test]
fn r6_ime_x12_table_invariants_and_all_entries_nfc() {
    let mut prefixes = BTreeSet::new();
    prefixes.insert(String::new());

    for &(romaji, kana) in ROMAJI_TABLE {
        assert!(!romaji.is_empty());
        assert!(
            romaji.bytes().all(|b| b.is_ascii_lowercase()),
            "non-lowercase romaji key: `{romaji}`"
        );
        assert_eq!(exact_match(romaji), Some(kana));
        assert!(
            !is_strict_prefix(romaji),
            "`{romaji}` cannot be a strict prefix"
        );
        assert_eq!(
            kana.nfc().collect::<String>(),
            kana,
            "table entry `{romaji}` -> `{kana}` must be NFC"
        );
        let kata = hiragana_to_katakana(kana);
        assert_eq!(
            kata.nfc().collect::<String>(),
            kata,
            "katakana `{romaji}` -> `{kata}` must be NFC"
        );
        assert_eq!(to_kana(romaji, ScriptMode::Hiragana), kana, "{romaji}");
        assert_eq!(to_kana(romaji, ScriptMode::Auto), kana, "{romaji}");
        assert_eq!(to_kana(romaji, ScriptMode::Katakana), kata, "{romaji}");
        assert_eq!(
            to_kana(&romaji.to_ascii_uppercase(), ScriptMode::Auto),
            kata,
            "{romaji}"
        );

        for len in 1..romaji.len() {
            let prefix = &romaji[..len];
            assert!(is_strict_prefix(prefix), "`{prefix}` must be strict prefix");
            assert_eq!(
                exact_match(prefix),
                None,
                "`{prefix}` must not have exact match"
            );
            prefixes.insert(prefix.to_string());
        }
    }

    assert!(!is_strict_prefix(""));

    // Exhaustively test every reachable pending prefix + next character.
    let probes: Vec<char> = ('a'..='z')
        .chain('A'..='Z')
        .chain(['\'', '-', ' ', '1', 'あ', '\u{3099}'])
        .collect();
    for mode in [ScriptMode::Auto, ScriptMode::Hiragana, ScriptMode::Katakana] {
        for prefix in &prefixes {
            for &ch in &probes {
                let mut engine = InputEngine::new(InputConfig {
                    initial_mode: mode,
                    ..InputConfig::default()
                });
                for p in prefix.chars() {
                    engine.push_key(p);
                }
                assert_eq!(engine.pending_romaji(), prefix);
                engine.push_key(ch);
                let pending_lower = engine.pending_romaji().to_ascii_lowercase();
                assert!(
                    pending_lower.is_empty() || is_strict_prefix(&pending_lower),
                    "pending `{}` after `{prefix}` + `{ch:?}` must be empty or strict prefix",
                    engine.pending_romaji()
                );
                assert_eq!(
                    engine.committed().nfc().collect::<String>(),
                    engine.committed(),
                    "committed must remain NFC after `{prefix}` + `{ch:?}`"
                );
                let submitted = engine.enter().unwrap();
                assert_eq!(submitted.nfc().collect::<String>(), submitted);
            }
        }
    }
}

/// R6-IME-X13: Native-host equivalence of key-by-key `InputEngine`, `to_kana`, and `WasmInputSession`.
///
/// NOTE: Runs on the host target only; does NOT satisfy `R6-IME-15`/`R6-IME-16` (`wasm32`).
#[test]
fn r6_ime_x13_key_by_key_matches_to_kana_and_wasm_session_native() {
    let inputs = [
        "kon'nichiha",
        "konnnichiha",
        "konnichiwa",
        "kitte",
        "zasshi",
        "matcha",
        "maccha",
        "kin'yu",
        "kinyu",
        "kinnyu",
        "ra-men",
        "KO-HI-",
        "DOA",
        "CHI-MU",
        "xtsu",
        "ltsu",
        "xka",
        "xke",
        "kya-sha-cha-ja-dya-pya-fya-tsa-fa-va-wi-we",
        "gakkou.,[]/~!?",
        "hon",
        "HON",
    ];
    for mode in [ScriptMode::Auto, ScriptMode::Hiragana, ScriptMode::Katakana] {
        for input in inputs {
            let via_keys = key_type_enter(
                InputConfig {
                    initial_mode: mode,
                    ..InputConfig::default()
                },
                input,
            );
            let via_fn = to_kana(input, mode);
            assert_eq!(via_keys, via_fn, "mode={mode:?} input={input}");

            #[cfg(feature = "wasm")]
            {
                let mut wasm = WasmInputSession::with_mode(mode);
                for ch in input.chars() {
                    wasm.apply(InputEvent::Key { ch });
                }
                let out = wasm.apply(InputEvent::Enter);
                assert_eq!(out.submitted.as_deref(), Some(via_keys.as_str()));
            }
        }
    }

    #[cfg(feature = "wasm")]
    {
        let events = [
            InputEvent::Key { ch: 'k' },
            InputEvent::Key { ch: 'a' },
            InputEvent::Key { ch: 'n' },
            InputEvent::Paste {
                text: String::new(),
            },
            InputEvent::CompositionStart,
            InputEvent::CompositionUpdate {
                preedit: "か\u{3099}".to_string(),
            },
            InputEvent::Backspace,
            InputEvent::Enter,
            InputEvent::CompositionEnd {
                text: "日本".to_string(),
            },
            InputEvent::ToggleKatakana,
            InputEvent::Key { ch: 'd' },
            InputEvent::Key { ch: 'o' },
            InputEvent::Key { ch: 'a' },
            InputEvent::Enter,
            InputEvent::Key { ch: 'n' },
            InputEvent::CompositionEnd {
                text: "語".to_string(),
            },
            InputEvent::Enter,
            InputEvent::Clear,
        ];
        let mut native = InputEngine::default();
        let mut wasm = WasmInputSession::new();
        for (i, ev) in events.into_iter().enumerate() {
            assert_eq!(native.apply(ev.clone()), wasm.apply(ev), "step {i}");
        }
    }
}

/// R6-IME-X14: `verify_transcript` reports exact mismatch fields and enforces `submitted` checks.
#[test]
fn r6_ime_x14_transcript_verifier_catches_mismatches() {
    let bad_cases: [(&str, ExpectedStep); 6] = [
        (
            "display",
            ExpectedStep {
                display: "wrong".to_string(),
                committed: None,
                pending_romaji: None,
                ime_preedit: None,
                submitted: None,
                mode: None,
            },
        ),
        (
            "committed",
            ExpectedStep {
                display: "k".to_string(),
                committed: Some("wrong".to_string()),
                pending_romaji: None,
                ime_preedit: None,
                submitted: None,
                mode: None,
            },
        ),
        (
            "pending_romaji",
            ExpectedStep {
                display: "k".to_string(),
                committed: None,
                pending_romaji: Some("x".to_string()),
                ime_preedit: None,
                submitted: None,
                mode: None,
            },
        ),
        (
            "ime_preedit",
            ExpectedStep {
                display: "k".to_string(),
                committed: None,
                pending_romaji: None,
                ime_preedit: Some("x".to_string()),
                submitted: None,
                mode: None,
            },
        ),
        (
            "submitted",
            ExpectedStep {
                display: "k".to_string(),
                committed: None,
                pending_romaji: None,
                ime_preedit: None,
                submitted: Some("k".to_string()),
                mode: None,
            },
        ),
        (
            "mode",
            ExpectedStep {
                display: "k".to_string(),
                committed: None,
                pending_romaji: None,
                ime_preedit: None,
                submitted: None,
                mode: Some(ScriptMode::Katakana),
            },
        ),
    ];

    for (expected_field, expect) in bad_cases {
        let t = GoldenTranscript {
            name: format!("mismatch_{expected_field}"),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![TranscriptStep {
                event: InputEvent::Key { ch: 'k' },
                expect,
            }],
        };
        let err = verify_transcript(&t).expect_err("mismatch must be rejected");
        assert_eq!(err.field, expected_field);
        assert_eq!(err.step_index, 0);
    }
}

/// R6-IME-X15: Serde JSON round-trip across all `InputEvent` variants and non-default `InputConfig`.
#[cfg(feature = "serde")]
#[test]
fn r6_ime_x15_serde_roundtrip_all_event_variants_and_config() {
    let transcript = GoldenTranscript {
        name: "all_events_roundtrip".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig {
            initial_mode: ScriptMode::Hiragana,
            convert_extended_punctuation: false,
            flush_trailing_n_on_paste: false,
        },
        steps: vec![
            step(InputEvent::Key { ch: 'n' }, "n"),
            step(InputEvent::Backspace, ""),
            step(InputEvent::ToggleKatakana, ""),
            step(
                InputEvent::Paste {
                    text: "hon".to_string(),
                },
                "ホn",
            ),
            step(InputEvent::CompositionStart, "ホン"),
            step(
                InputEvent::CompositionUpdate {
                    preedit: "日本".to_string(),
                },
                "ホン日本",
            ),
            step(
                InputEvent::CompositionEnd {
                    text: "日本".to_string(),
                },
                "ホン日本",
            ),
            step(InputEvent::CompositionCancel, "ホン日本"),
            step(
                InputEvent::SetMode {
                    mode: ScriptMode::Auto,
                },
                "ホン日本",
            ),
            step(InputEvent::Key { ch: '.' }, "ホン日本."),
            step_full(InputEvent::Enter, "", "", "", Some("ホン日本.")),
            step(InputEvent::Clear, ""),
        ],
    };

    let json = serde_json::to_string(&transcript).expect("serialize");
    let decoded: GoldenTranscript = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, transcript);
    let outcomes = verify_transcript(&decoded).expect("replay decoded transcript");
    assert_eq!(outcomes.len(), transcript.steps.len());
    for (idx, outcome) in outcomes.iter().enumerate() {
        if idx == 10 {
            assert_eq!(outcome.submitted.as_deref(), Some("ホン日本."));
        } else {
            assert_eq!(outcome.submitted, None, "unexpected submit at step {idx}");
        }
    }
}
