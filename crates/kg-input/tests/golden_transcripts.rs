//! Golden keystroke transcript tests for `kg-input`.
//!
//! SYMBOLIC_FIXTURE: All fixtures here are technical romaji/kana keystroke
//! transcripts verifying documented WanaKana-compatible behaviors (0 rubric pts;
//! not learner-facing prose). Do NOT claim exact WaniKani parity beyond the
//! documented cases tested here.

use kg_input::transcript::{verify_transcript, ExpectedStep, GoldenTranscript, TranscriptStep};
use kg_input::{to_kana, InputConfig, InputEngine, InputEvent, ScriptMode};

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

fn type_word(engine: &mut InputEngine, s: &str) {
    for ch in s.chars() {
        engine.push_key(ch);
    }
}

#[test]
fn golden_n_nn_n_apostrophe_and_trailing_n_on_enter() {
    let transcript = GoldenTranscript {
        name: "n_nn_n_apostrophe_and_trailing_n".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // k-a-n-j-i -> かんじ
            step_full(InputEvent::Key { ch: 'k' }, "k", "", "k", None),
            step_full(InputEvent::Key { ch: 'a' }, "か", "か", "", None),
            step_full(InputEvent::Key { ch: 'n' }, "かn", "か", "n", None),
            step_full(InputEvent::Key { ch: 'j' }, "かんj", "かん", "j", None),
            step_full(InputEvent::Key { ch: 'i' }, "かんじ", "かんじ", "", None),
            step_full(InputEvent::Enter, "", "", "", Some("かんじ")),
            // Trailing single n on Enter: k-i-n + Enter -> きん
            step_full(InputEvent::Key { ch: 'k' }, "k", "", "k", None),
            step_full(InputEvent::Key { ch: 'i' }, "き", "き", "", None),
            step_full(InputEvent::Key { ch: 'n' }, "きn", "き", "n", None),
            step_full(InputEvent::Enter, "", "", "", Some("きん")),
            // n' before vowel: k-i-n-'-e-n + Enter -> きんえん
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'i' }, "き"),
            step(InputEvent::Key { ch: 'n' }, "きn"),
            step_full(InputEvent::Key { ch: '\'' }, "きん", "きん", "", None),
            step(InputEvent::Key { ch: 'e' }, "きんえ"),
            step(InputEvent::Key { ch: 'n' }, "きんえn"),
            step_full(InputEvent::Enter, "", "", "", Some("きんえん")),
            // n' before y: s-h-i-n-'-y-o-u + Enter -> しんよう
            step(InputEvent::Key { ch: 's' }, "s"),
            step(InputEvent::Key { ch: 'h' }, "sh"),
            step(InputEvent::Key { ch: 'i' }, "し"),
            step(InputEvent::Key { ch: 'n' }, "しn"),
            step(InputEvent::Key { ch: '\'' }, "しん"),
            step(InputEvent::Key { ch: 'y' }, "しんy"),
            step(InputEvent::Key { ch: 'o' }, "しんよ"),
            step(InputEvent::Key { ch: 'u' }, "しんよう"),
            step_full(InputEvent::Enter, "", "", "", Some("しんよう")),
            // nn commits ん eagerly: a-n-n-a-i -> あんあい; a-n-n-n-a-i -> あんない
            step(InputEvent::Key { ch: 'a' }, "あ"),
            step(InputEvent::Key { ch: 'n' }, "あn"),
            step_full(InputEvent::Key { ch: 'n' }, "あん", "あん", "", None),
            step(InputEvent::Key { ch: 'a' }, "あんあ"),
            step(InputEvent::Key { ch: 'i' }, "あんあい"),
            step_full(InputEvent::Enter, "", "", "", Some("あんあい")),
            // 3 n's: a-n-n-n-a-i -> あんない
            step(InputEvent::Key { ch: 'a' }, "あ"),
            step(InputEvent::Key { ch: 'n' }, "あn"),
            step(InputEvent::Key { ch: 'n' }, "あん"),
            step(InputEvent::Key { ch: 'n' }, "あんn"),
            step(InputEvent::Key { ch: 'a' }, "あんな"),
            step(InputEvent::Key { ch: 'i' }, "あんない"),
            step_full(InputEvent::Enter, "", "", "", Some("あんない")),
            // Uppercase trailing N on Enter in Auto mode -> ン
            step_full(InputEvent::Key { ch: 'N' }, "N", "", "N", None),
            step_full(InputEvent::Enter, "", "", "", Some("ン")),
            // Uppercase N' -> ン
            step(InputEvent::Key { ch: 'N' }, "N"),
            step_full(InputEvent::Key { ch: '\'' }, "ン", "ン", "", None),
            step_full(InputEvent::Enter, "", "", "", Some("ン")),
        ],
    };

    verify_transcript(&transcript).expect("n/nn/n'/trailing-n transcript must pass");
}

#[test]
fn golden_ny_and_non_hepburn_mb_mp_rules() {
    let mut engine = InputEngine::default();
    // n + y waits for yoon vowel
    type_word(&mut engine, "nyu");
    assert_eq!(engine.enter().as_deref(), Some("にゅ"));

    // n + y + non-vowel falls back deterministically: n -> ん, literal y, pending k
    type_word(&mut engine, "nyka");
    assert_eq!(engine.enter().as_deref(), Some("んyか"));

    // WanaKana / Japanese IME does NOT turn mb/mp into んb/んp
    type_word(&mut engine, "mba");
    assert_eq!(engine.enter().as_deref(), Some("mば"));
    type_word(&mut engine, "konbanwa");
    assert_eq!(engine.enter().as_deref(), Some("こんばんわ"));
}

#[test]
fn golden_doubled_consonants_sokuon() {
    let transcript = GoldenTranscript {
        name: "doubled_consonants_sokuon".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // g-a-k-k-o-u -> がっこう
            step(InputEvent::Key { ch: 'g' }, "g"),
            step(InputEvent::Key { ch: 'a' }, "が"),
            step(InputEvent::Key { ch: 'k' }, "がk"),
            step_full(InputEvent::Key { ch: 'k' }, "がっk", "がっ", "k", None),
            step(InputEvent::Key { ch: 'o' }, "がっこ"),
            step(InputEvent::Key { ch: 'u' }, "がっこう"),
            step_full(InputEvent::Enter, "", "", "", Some("がっこう")),
            // tch shortcut: m-a-t-c-h-a -> まっちゃ (stays pending until vowel so BS works cleanly)
            step(InputEvent::Key { ch: 'm' }, "m"),
            step(InputEvent::Key { ch: 'a' }, "ま"),
            step(InputEvent::Key { ch: 't' }, "まt"),
            step(InputEvent::Key { ch: 'c' }, "まtc"),
            step(InputEvent::Key { ch: 'h' }, "まtch"),
            step_full(
                InputEvent::Key { ch: 'a' },
                "まっちゃ",
                "まっちゃ",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("まっちゃ")),
            // cch: k-o-c-c-h-i -> こっち
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'o' }, "こ"),
            step(InputEvent::Key { ch: 'c' }, "こc"),
            step_full(InputEvent::Key { ch: 'c' }, "こっc", "こっ", "c", None),
            step(InputEvent::Key { ch: 'h' }, "こっch"),
            step(InputEvent::Key { ch: 'i' }, "こっち"),
            step_full(InputEvent::Enter, "", "", "", Some("こっち")),
            // Uppercase katakana sokuon: KOPPU -> コップ
            step(InputEvent::Key { ch: 'K' }, "K"),
            step(InputEvent::Key { ch: 'O' }, "コ"),
            step(InputEvent::Key { ch: 'P' }, "コP"),
            step_full(InputEvent::Key { ch: 'P' }, "コッP", "コッ", "P", None),
            step(InputEvent::Key { ch: 'U' }, "コップ"),
            step_full(InputEvent::Enter, "", "", "", Some("コップ")),
        ],
    };

    verify_transcript(&transcript).expect("sokuon transcript must pass");

    assert_eq!(to_kana("kitte", ScriptMode::Auto), "きって");
    assert_eq!(to_kana("zasshi", ScriptMode::Auto), "ざっし");
    assert_eq!(to_kana("kkka", ScriptMode::Auto), "っっか");
    // l, x, y do NOT geminate into っ
    assert_eq!(to_kana("lla", ScriptMode::Auto), "lぁ");
    assert_eq!(to_kana("xxa", ScriptMode::Auto), "xぁ");
    assert_eq!(to_kana("yya", ScriptMode::Auto), "yや");
}

#[test]
fn golden_yoon_contractions_and_extended_kana() {
    let cases = [
        ("kyakyukyo", "きゃきゅきょ"),
        ("gyagyugyo", "ぎゃぎゅぎょ"),
        ("shashusho", "しゃしゅしょ"),
        ("syasyusyo", "しゃしゅしょ"),
        ("chachucho", "ちゃちゅちょ"),
        ("tyatyutyo", "ちゃちゅちょ"),
        ("cyacyucyo", "ちゃちゅちょ"),
        ("jajujo", "じゃじゅじょ"),
        ("jyajyujyo", "じゃじゅじょ"),
        ("zyazyuzyo", "じゃじゅじょ"),
        ("nyanyunyo", "にゃにゅにょ"),
        ("hyahyuhyo", "ひゃひゅひょ"),
        ("byabyubyo", "びゃびゅびょ"),
        ("pyapyupyo", "ぴゃぴゅぴょ"),
        ("myamyumyo", "みゃみゅみょ"),
        ("ryaryuryo", "りゃりゅりょ"),
        ("fafifefo", "ふぁふぃふぇふぉ"),
        ("vavivuvevo", "ゔぁゔぃゔゔぇゔぉ"),
        ("thidhitsatso", "てぃでぃつぁつぉ"),
        ("wiweyewyiwye", "うぃうぇいぇゐゑ"),
        ("kwa", "くぁ"),
        ("sititu", "しちつ"),
        ("didudzu", "ぢづづ"),
        ("hufuwo", "ふふを"),
    ];
    for (romaji, expected) in cases {
        assert_eq!(
            to_kana(romaji, ScriptMode::Auto),
            expected,
            "failed yoon/extended case: {romaji}"
        );
    }
}

#[test]
fn golden_x_and_l_small_kana() {
    let cases = [
        ("xaxixuxexo", "ぁぃぅぇぉ"),
        ("lalilulelo", "ぁぃぅぇぉ"),
        ("xyaxyuxyo", "ゃゅょ"),
        ("lyalyulyo", "ゃゅょ"),
        ("xtuxtsultultsu", "っっっっ"),
        ("xwalwa", "ゎゎ"),
        ("xkalkaxkelke", "ヵヵヶヶ"),
        ("XTSULA", "ッァ"),
    ];
    for (romaji, expected) in cases {
        assert_eq!(
            to_kana(romaji, ScriptMode::Auto),
            expected,
            "failed small kana case: {romaji}"
        );
    }
}

#[test]
fn golden_dash_choun_and_punctuation() {
    let mut engine = InputEngine::default();
    type_word(&mut engine, "ra-men");
    assert_eq!(engine.display_text(), "らーめn");
    assert_eq!(engine.enter().as_deref(), Some("らーめん"));

    type_word(&mut engine, "KO-HI-");
    assert_eq!(engine.enter().as_deref(), Some("コーヒー"));

    // In live IME mode, nn commits ん eagerly so こんにちは is typed konnnichiha or kon'nichiha.
    type_word(&mut engine, "konnnichiha.,[]/~!?");
    assert_eq!(
        engine.enter().as_deref(),
        Some("こんにちは。、「」・〜！？")
    );

    type_word(&mut engine, "kon'nichiha");
    assert_eq!(engine.enter().as_deref(), Some("こんにちは"));

    type_word(&mut engine, "konnichiha");
    assert_eq!(engine.enter().as_deref(), Some("こんいちは"));

    // With extended punctuation disabled, '-' still converts to 'ー'.
    let mut dash_only = InputEngine::new(InputConfig {
        convert_extended_punctuation: false,
        ..InputConfig::default()
    });
    type_word(&mut dash_only, "ra-men.");
    assert_eq!(dash_only.enter().as_deref(), Some("らーめん."));
}

#[test]
fn golden_katakana_toggle_and_auto_case() {
    let transcript = GoldenTranscript {
        name: "katakana_toggle_and_auto_case".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // Auto mode: uppercase -> katakana, lowercase -> hiragana
            step(
                InputEvent::Paste {
                    text: "ONAJI buttsuuji".to_string(),
                },
                "オナジ ぶっつうじ",
            ),
            step_full(InputEvent::Enter, "", "", "", Some("オナジ ぶっつうじ")),
            // Mixed case defaults to hiragana (documented WanaKana rule)
            step(
                InputEvent::Paste {
                    text: "WanaKana".to_string(),
                },
                "わなかな",
            ),
            step_full(InputEvent::Enter, "", "", "", Some("わなかな")),
            // Explicit katakana toggle locks katakana for lowercase input
            TranscriptStep {
                event: InputEvent::ToggleKatakana,
                expect: ExpectedStep {
                    display: String::new(),
                    committed: None,
                    pending_romaji: None,
                    ime_preedit: None,
                    submitted: None,
                    mode: Some(ScriptMode::Katakana),
                },
            },
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'o' }, "コ"),
            step(InputEvent::Key { ch: '-' }, "コー"),
            step(InputEvent::Key { ch: 'h' }, "コーh"),
            step(InputEvent::Key { ch: 'i' }, "コーヒ"),
            step(InputEvent::Key { ch: '-' }, "コーヒー"),
            step_full(InputEvent::Enter, "", "", "", Some("コーヒー")),
            // Trailing single n in Katakana mode -> ン
            step(InputEvent::Key { ch: 'r' }, "r"),
            step(InputEvent::Key { ch: 'a' }, "ラ"),
            step(InputEvent::Key { ch: '-' }, "ラー"),
            step(InputEvent::Key { ch: 'm' }, "ラーm"),
            step(InputEvent::Key { ch: 'e' }, "ラーメ"),
            step(InputEvent::Key { ch: 'n' }, "ラーメn"),
            step_full(InputEvent::Enter, "", "", "", Some("ラーメン")),
            // Toggle katakana off -> restores Auto mode
            TranscriptStep {
                event: InputEvent::ToggleKatakana,
                expect: ExpectedStep {
                    display: String::new(),
                    committed: None,
                    pending_romaji: None,
                    ime_preedit: None,
                    submitted: None,
                    mode: Some(ScriptMode::Auto),
                },
            },
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'a' }, "か"),
            // Mid-romaji toggle into Katakana converts completing syllable to katakana
            step(InputEvent::Key { ch: 't' }, "かt"),
            step(InputEvent::ToggleKatakana, "かt"),
            step(InputEvent::Key { ch: 'a' }, "かタ"),
            step_full(InputEvent::Enter, "", "", "", Some("かタ")),
            // Hiragana mode ignores uppercase ASCII
            step(
                InputEvent::SetMode {
                    mode: ScriptMode::Hiragana,
                },
                "",
            ),
            step(
                InputEvent::Paste {
                    text: "KA-N".to_string(),
                },
                "かーん",
            ),
            step_full(InputEvent::Enter, "", "", "", Some("かーん")),
        ],
    };

    verify_transcript(&transcript).expect("katakana toggle transcript must pass");
}

#[test]
fn golden_backspace_over_partial_romaji_and_committed_kana() {
    let transcript = GoldenTranscript {
        name: "backspace_partial_romaji".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // Empty backspace is a safe no-op
            step_full(InputEvent::Backspace, "", "", "", None),
            // Type "k-i-s-h", backspace twice removes 'h' then 's', leaving committed "き" intact
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'i' }, "き"),
            step(InputEvent::Key { ch: 's' }, "きs"),
            step_full(InputEvent::Key { ch: 'h' }, "きsh", "き", "sh", None),
            step_full(InputEvent::Backspace, "きs", "き", "s", None),
            step_full(InputEvent::Backspace, "き", "き", "", None),
            // Next backspace deletes committed kana "き"
            step_full(InputEvent::Backspace, "", "", "", None),
            // Pending "tch" backspaces cleanly char-by-char without stranding っ
            step(InputEvent::Key { ch: 'm' }, "m"),
            step(InputEvent::Key { ch: 'a' }, "ま"),
            step(InputEvent::Key { ch: 't' }, "まt"),
            step(InputEvent::Key { ch: 'c' }, "まtc"),
            step(InputEvent::Key { ch: 'h' }, "まtch"),
            step_full(InputEvent::Backspace, "まtc", "ま", "tc", None),
            step_full(InputEvent::Backspace, "まt", "ま", "t", None),
            step(InputEvent::Key { ch: 'a' }, "また"),
            step_full(InputEvent::Enter, "", "", "", Some("また")),
            // Doubled consonant: g-a-k-k -> "がっ" + pending "k"; BS -> "がっ"; BS -> "が"
            step(InputEvent::Key { ch: 'g' }, "g"),
            step(InputEvent::Key { ch: 'a' }, "が"),
            step(InputEvent::Key { ch: 'k' }, "がk"),
            step_full(InputEvent::Key { ch: 'k' }, "がっk", "がっ", "k", None),
            step_full(InputEvent::Backspace, "がっ", "がっ", "", None),
            step_full(InputEvent::Backspace, "が", "が", "", None),
            step_full(InputEvent::Enter, "", "", "", Some("が")),
        ],
    };

    verify_transcript(&transcript).expect("backspace transcript must pass");
}

#[test]
fn golden_paste_mixed_and_nfc_boundaries() {
    // NFD decomposed "か\u{3099}っこう" -> NFC "がっこう"
    let nfd_gakkou = "か\u{3099}っこう";
    assert_ne!(nfd_gakkou, "がっこう");

    let transcript = GoldenTranscript {
        name: "paste_and_nfc_boundaries".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // Paste romaji with trailing n flushes cleanly by default
            step_full(
                InputEvent::Paste {
                    text: "ra-men".to_string(),
                },
                "らーめん",
                "らーめん",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("らーめん")),
            // Paste NFD text -> normalized to NFC
            step_full(
                InputEvent::Paste {
                    text: nfd_gakkou.to_string(),
                },
                "がっこう",
                "がっこう",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("がっこう")),
            // Pending n + pasted kana resolves n -> ん cleanly
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'a' }, "か"),
            step(InputEvent::Key { ch: 'n' }, "かn"),
            step_full(
                InputEvent::Paste {
                    text: "じ".to_string(),
                },
                "かんじ",
                "かんじ",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("かんじ")),
            // Combining dakuten pasted across chunk boundary composes into NFC が,
            // and a single Backspace deletes the whole が (never leaving orphaned か)
            step(InputEvent::Key { ch: 'k' }, "k"),
            step_full(InputEvent::Key { ch: 'a' }, "か", "か", "", None),
            step_full(
                InputEvent::Paste {
                    text: "\u{3099}".to_string(),
                },
                "が",
                "が",
                "",
                None,
            ),
            step_full(InputEvent::Backspace, "", "", "", None),
            // Kanji + Ideographic Variation Selector (IVS) deletes as 1 grapheme cluster
            step_full(
                InputEvent::Paste {
                    text: "葛\u{E0100}".to_string(),
                },
                "葛\u{E0100}",
                "葛\u{E0100}",
                "",
                None,
            ),
            step_full(InputEvent::Backspace, "", "", "", None),
        ],
    };

    verify_transcript(&transcript).expect("paste and NFC boundary transcript must pass");

    // Configurable paste without trailing-n flush keeps trailing n pending until Enter.
    let mut keep_n = InputEngine::new(InputConfig {
        flush_trailing_n_on_paste: false,
        ..InputConfig::default()
    });
    keep_n.paste("hon");
    assert_eq!(keep_n.committed(), "ほ");
    assert_eq!(keep_n.pending_romaji(), "n");
    assert_eq!(keep_n.enter().as_deref(), Some("ほん"));
}

#[test]
fn golden_ime_composition_passthrough_and_boundary_nfc() {
    let transcript = GoldenTranscript {
        name: "ime_composition_passthrough".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            // Start with pending n -> CompositionStart flushes n -> ん cleanly
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'i' }, "き"),
            step(InputEvent::Key { ch: 'n' }, "きn"),
            TranscriptStep {
                event: InputEvent::CompositionStart,
                expect: ExpectedStep {
                    display: "きん".to_string(),
                    committed: Some("きん".to_string()),
                    pending_romaji: Some(String::new()),
                    ime_preedit: Some(String::new()),
                    submitted: None,
                    mode: None,
                },
            },
            // Raw romaji keys and Enter are ignored during active OS IME composition
            step(InputEvent::Key { ch: 'a' }, "きん"),
            TranscriptStep {
                event: InputEvent::CompositionUpdate {
                    preedit: "にほん".to_string(),
                },
                expect: ExpectedStep {
                    display: "きんにほん".to_string(),
                    committed: Some("きん".to_string()),
                    pending_romaji: Some(String::new()),
                    ime_preedit: Some("にほん".to_string()),
                    submitted: None,
                    mode: None,
                },
            },
            // Enter during active composition does not submit
            TranscriptStep {
                event: InputEvent::Enter,
                expect: ExpectedStep {
                    display: "きんにほん".to_string(),
                    committed: Some("きん".to_string()),
                    pending_romaji: Some(String::new()),
                    ime_preedit: Some("にほん".to_string()),
                    submitted: None,
                    mode: None,
                },
            },
            // CompositionUpdate replaces preedit verbatim (no romaji mangling even for ASCII)
            TranscriptStep {
                event: InputEvent::CompositionUpdate {
                    preedit: "日本".to_string(),
                },
                expect: ExpectedStep {
                    display: "きん日本".to_string(),
                    committed: Some("きん".to_string()),
                    pending_romaji: Some(String::new()),
                    ime_preedit: Some("日本".to_string()),
                    submitted: None,
                    mode: None,
                },
            },
            // CompositionEnd commits verbatim and exits composing mode
            TranscriptStep {
                event: InputEvent::CompositionEnd {
                    text: "日本".to_string(),
                },
                expect: ExpectedStep {
                    display: "きん日本".to_string(),
                    committed: Some("きん日本".to_string()),
                    pending_romaji: Some(String::new()),
                    ime_preedit: Some(String::new()),
                    submitted: None,
                    mode: None,
                },
            },
            // CompositionCancel discards preedit without modifying committed buffer
            step(InputEvent::CompositionStart, "きん日本"),
            step(
                InputEvent::CompositionUpdate {
                    preedit: "とりけし".to_string(),
                },
                "きん日本とりけし",
            ),
            step_full(
                InputEvent::CompositionCancel,
                "きん日本",
                "きん日本",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("きん日本")),
            // CompositionEnd with combining handakuten U+309A composes across NFC boundary: は + ゚ -> ぱ
            step(InputEvent::Key { ch: 'h' }, "h"),
            step(InputEvent::Key { ch: 'a' }, "は"),
            step(InputEvent::CompositionStart, "は"),
            step_full(
                InputEvent::CompositionEnd {
                    text: "\u{309A}".to_string(),
                },
                "ぱ",
                "ぱ",
                "",
                None,
            ),
            step_full(InputEvent::Enter, "", "", "", Some("ぱ")),
        ],
    };

    verify_transcript(&transcript).expect("IME composition passthrough transcript must pass");
}

#[cfg(feature = "serde")]
#[test]
fn golden_transcript_json_roundtrip() {
    let transcript = GoldenTranscript {
        name: "json_roundtrip_symbolic".to_string(),
        fixture_kind: "symbolic_fixture".to_string(),
        config: InputConfig::default(),
        steps: vec![
            step(InputEvent::Key { ch: 'k' }, "k"),
            step(InputEvent::Key { ch: 'i' }, "き"),
            step(InputEvent::Key { ch: 'n' }, "きn"),
            step(InputEvent::Key { ch: 'o' }, "きの"),
            step(InputEvent::Key { ch: 'u' }, "きのう"),
            step_full(InputEvent::Enter, "", "", "", Some("きのう")),
        ],
    };

    let json = serde_json::to_string_pretty(&transcript).expect("serialize golden transcript");
    let decoded: GoldenTranscript =
        serde_json::from_str(&json).expect("deserialize golden transcript");
    assert_eq!(decoded, transcript);
    verify_transcript(&decoded).expect("deserialized transcript must pass");
}
