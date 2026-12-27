#![forbid(unsafe_code)]

//! Deterministic CLI == WASM execution parity harness for `kg-input` (`R6-IME-16`).
//!
//! Runs the complete `golden_transcripts` keystroke, nasal disambiguation, sokuon,
//! yoon, small-kana, punctuation, katakana-toggle, backspace, paste, OS IME
//! composition, NFC boundary, and serde round-trip corpus through both
//! `kg_input::wasm::WasmInputSession` and `kg_input::InputEngine`, asserting
//! step-by-step equality and emitting canonical sorted JSON to stdout.
//!
//! SYMBOLIC_FIXTURE: Technical romaji/kana keystroke corpus only (0 rubric pts;
//! zero learner-facing prose).

#[cfg(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde"))]
mod parity {
    use kg_input::transcript::{verify_transcript, ExpectedStep, GoldenTranscript, TranscriptStep};
    use kg_input::wasm::WasmInputSession;
    use kg_input::{to_kana, InputConfig, InputEngine, InputEvent, ScriptMode};
    use serde_json::{json, Value};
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

    fn run_dual_transcript(transcript: &GoldenTranscript) -> (Value, u64) {
        assert!(
            transcript.config.convert_extended_punctuation
                && transcript.config.flush_trailing_n_on_paste,
            "dual transcript `{}` requires default punctuation/paste flags for WasmInputSession",
            transcript.name
        );

        let verified = verify_transcript(transcript)
            .unwrap_or_else(|e| panic!("verify_transcript failed on `{}`: {e:?}", transcript.name));

        let mut engine = InputEngine::new(transcript.config);
        let mut wasm = WasmInputSession::with_mode(transcript.config.initial_mode);
        assert_eq!(wasm.snapshot(), engine.snapshot());

        for (idx, step) in transcript.steps.iter().enumerate() {
            let native_out = engine.apply(step.event.clone());
            let wasm_out = wasm.apply(step.event.clone());
            assert_eq!(
                wasm_out, native_out,
                "WasmInputSession diverged from InputEngine on `{}` step {idx}",
                transcript.name
            );
            assert_eq!(
                wasm_out, verified[idx],
                "WasmInputSession diverged from verify_transcript on `{}` step {idx}",
                transcript.name
            );
            assert_eq!(
                wasm.snapshot(),
                engine.snapshot(),
                "snapshot mismatch on `{}` step {idx}",
                transcript.name
            );
        }

        let step_count = verified.len() as u64;
        let payload = json!({
            "name": transcript.name,
            "fixture_kind": transcript.fixture_kind,
            "initial_mode": serde_json::to_value(transcript.config.initial_mode)
                .expect("serialize ScriptMode"),
            "step_count": step_count,
            "outcomes": serde_json::to_value(&verified).expect("serialize outcomes"),
        });
        (payload, step_count)
    }

    fn run_dual_word_batch(name: &str, mode: ScriptMode, cases: &[(&str, &str)]) -> (Value, u64) {
        let mut records = Vec::with_capacity(cases.len());

        for &(romaji, expected) in cases {
            let mut engine = InputEngine::new(InputConfig {
                initial_mode: mode,
                ..InputConfig::default()
            });
            let mut wasm = WasmInputSession::with_mode(mode);

            for ch in romaji.chars() {
                let native_step = engine.apply(InputEvent::Key { ch });
                let wasm_step = wasm.apply(InputEvent::Key { ch });
                assert_eq!(
                    wasm_step, native_step,
                    "batch `{name}` key `{ch}` mismatch for `{romaji}`"
                );
            }
            let native_enter = engine.apply(InputEvent::Enter);
            let wasm_enter = wasm.apply(InputEvent::Enter);
            assert_eq!(
                wasm_enter, native_enter,
                "batch `{name}` Enter mismatch for `{romaji}`"
            );
            assert_eq!(
                wasm_enter.submitted.as_deref(),
                Some(expected),
                "batch `{name}` key-by-key mismatch for `{romaji}`"
            );
            assert_eq!(wasm.snapshot(), engine.snapshot());

            let mut paste_engine = InputEngine::new(InputConfig {
                initial_mode: mode,
                ..InputConfig::default()
            });
            let mut paste_wasm = WasmInputSession::with_mode(mode);
            let native_paste = paste_engine.apply(InputEvent::Paste {
                text: romaji.to_string(),
            });
            let wasm_paste = paste_wasm.apply(InputEvent::Paste {
                text: romaji.to_string(),
            });
            assert_eq!(
                wasm_paste, native_paste,
                "batch `{name}` paste mismatch for `{romaji}`"
            );
            let native_paste_enter = paste_engine.apply(InputEvent::Enter);
            let wasm_paste_enter = paste_wasm.apply(InputEvent::Enter);
            assert_eq!(
                wasm_paste_enter, native_paste_enter,
                "batch `{name}` paste+Enter mismatch for `{romaji}`"
            );
            assert_eq!(
                wasm_paste_enter.submitted.as_deref(),
                Some(expected),
                "batch `{name}` paste result mismatch for `{romaji}`"
            );

            let stateless = to_kana(romaji, mode);
            assert_eq!(stateless, expected, "batch `{name}` to_kana for `{romaji}`");
            let expected_nfc: String = expected.nfc().collect();
            assert_eq!(stateless, expected_nfc, "NFC invariant for `{romaji}`");

            records.push(json!({
                "input": romaji,
                "expected": expected,
                "key_submitted": wasm_enter.submitted,
                "paste_display": wasm_paste.snapshot.display,
                "paste_submitted": wasm_paste_enter.submitted,
                "to_kana": stateless,
            }));
        }

        let count = records.len() as u64;
        let payload = json!({
            "name": name,
            "mode": serde_json::to_value(mode).expect("serialize mode"),
            "case_count": count,
            "cases": records,
        });
        (payload, count)
    }

    fn transcript_n_nn_apostrophe() -> GoldenTranscript {
        GoldenTranscript {
            name: "n_nn_n_apostrophe_and_trailing_n".to_string(),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![
                step_full(InputEvent::Key { ch: 'k' }, "k", "", "k", None),
                step_full(InputEvent::Key { ch: 'a' }, "か", "か", "", None),
                step_full(InputEvent::Key { ch: 'n' }, "かn", "か", "n", None),
                step_full(InputEvent::Key { ch: 'j' }, "かんj", "かん", "j", None),
                step_full(InputEvent::Key { ch: 'i' }, "かんじ", "かんじ", "", None),
                step_full(InputEvent::Enter, "", "", "", Some("かんじ")),
                step_full(InputEvent::Key { ch: 'k' }, "k", "", "k", None),
                step_full(InputEvent::Key { ch: 'i' }, "き", "き", "", None),
                step_full(InputEvent::Key { ch: 'n' }, "きn", "き", "n", None),
                step_full(InputEvent::Enter, "", "", "", Some("きん")),
                step(InputEvent::Key { ch: 'k' }, "k"),
                step(InputEvent::Key { ch: 'i' }, "き"),
                step(InputEvent::Key { ch: 'n' }, "きn"),
                step_full(InputEvent::Key { ch: '\'' }, "きん", "きん", "", None),
                step(InputEvent::Key { ch: 'e' }, "きんえ"),
                step(InputEvent::Key { ch: 'n' }, "きんえn"),
                step_full(InputEvent::Enter, "", "", "", Some("きんえん")),
                step(InputEvent::Key { ch: 's' }, "s"),
                step(InputEvent::Key { ch: 'h' }, "sh"),
                step(InputEvent::Key { ch: 'i' }, "し"),
                step(InputEvent::Key { ch: 'n' }, "しn"),
                step(InputEvent::Key { ch: '\'' }, "しん"),
                step(InputEvent::Key { ch: 'y' }, "しんy"),
                step(InputEvent::Key { ch: 'o' }, "しんよ"),
                step(InputEvent::Key { ch: 'u' }, "しんよう"),
                step_full(InputEvent::Enter, "", "", "", Some("しんよう")),
                step(InputEvent::Key { ch: 'a' }, "あ"),
                step(InputEvent::Key { ch: 'n' }, "あn"),
                step_full(InputEvent::Key { ch: 'n' }, "あん", "あん", "", None),
                step(InputEvent::Key { ch: 'a' }, "あんあ"),
                step(InputEvent::Key { ch: 'i' }, "あんあい"),
                step_full(InputEvent::Enter, "", "", "", Some("あんあい")),
                step(InputEvent::Key { ch: 'a' }, "あ"),
                step(InputEvent::Key { ch: 'n' }, "あn"),
                step(InputEvent::Key { ch: 'n' }, "あん"),
                step(InputEvent::Key { ch: 'n' }, "あんn"),
                step(InputEvent::Key { ch: 'a' }, "あんな"),
                step(InputEvent::Key { ch: 'i' }, "あんない"),
                step_full(InputEvent::Enter, "", "", "", Some("あんない")),
                step_full(InputEvent::Key { ch: 'N' }, "N", "", "N", None),
                step_full(InputEvent::Enter, "", "", "", Some("ン")),
                step(InputEvent::Key { ch: 'N' }, "N"),
                step_full(InputEvent::Key { ch: '\'' }, "ン", "ン", "", None),
                step_full(InputEvent::Enter, "", "", "", Some("ン")),
            ],
        }
    }

    fn transcript_sokuon() -> GoldenTranscript {
        GoldenTranscript {
            name: "doubled_consonants_sokuon".to_string(),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![
                step(InputEvent::Key { ch: 'g' }, "g"),
                step(InputEvent::Key { ch: 'a' }, "が"),
                step(InputEvent::Key { ch: 'k' }, "がk"),
                step_full(InputEvent::Key { ch: 'k' }, "がっk", "がっ", "k", None),
                step(InputEvent::Key { ch: 'o' }, "がっこ"),
                step(InputEvent::Key { ch: 'u' }, "がっこう"),
                step_full(InputEvent::Enter, "", "", "", Some("がっこう")),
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
                step(InputEvent::Key { ch: 'k' }, "k"),
                step(InputEvent::Key { ch: 'o' }, "こ"),
                step(InputEvent::Key { ch: 'c' }, "こc"),
                step_full(InputEvent::Key { ch: 'c' }, "こっc", "こっ", "c", None),
                step(InputEvent::Key { ch: 'h' }, "こっch"),
                step(InputEvent::Key { ch: 'i' }, "こっち"),
                step_full(InputEvent::Enter, "", "", "", Some("こっち")),
                step(InputEvent::Key { ch: 'K' }, "K"),
                step(InputEvent::Key { ch: 'O' }, "コ"),
                step(InputEvent::Key { ch: 'P' }, "コP"),
                step_full(InputEvent::Key { ch: 'P' }, "コッP", "コッ", "P", None),
                step(InputEvent::Key { ch: 'U' }, "コップ"),
                step_full(InputEvent::Enter, "", "", "", Some("コップ")),
            ],
        }
    }

    fn transcript_katakana_toggle() -> GoldenTranscript {
        GoldenTranscript {
            name: "katakana_toggle_and_auto_case".to_string(),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![
                step(
                    InputEvent::Paste {
                        text: "ONAJI buttsuuji".to_string(),
                    },
                    "オナジ ぶっつうじ",
                ),
                step_full(InputEvent::Enter, "", "", "", Some("オナジ ぶっつうじ")),
                step(
                    InputEvent::Paste {
                        text: "WanaKana".to_string(),
                    },
                    "わなかな",
                ),
                step_full(InputEvent::Enter, "", "", "", Some("わなかな")),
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
                step(InputEvent::Key { ch: 'r' }, "r"),
                step(InputEvent::Key { ch: 'a' }, "ラ"),
                step(InputEvent::Key { ch: '-' }, "ラー"),
                step(InputEvent::Key { ch: 'm' }, "ラーm"),
                step(InputEvent::Key { ch: 'e' }, "ラーメ"),
                step(InputEvent::Key { ch: 'n' }, "ラーメn"),
                step_full(InputEvent::Enter, "", "", "", Some("ラーメン")),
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
                step(InputEvent::Key { ch: 't' }, "かt"),
                step(InputEvent::ToggleKatakana, "かt"),
                step(InputEvent::Key { ch: 'a' }, "かタ"),
                step_full(InputEvent::Enter, "", "", "", Some("かタ")),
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
        }
    }

    fn transcript_backspace() -> GoldenTranscript {
        GoldenTranscript {
            name: "backspace_partial_romaji".to_string(),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![
                step_full(InputEvent::Backspace, "", "", "", None),
                step(InputEvent::Key { ch: 'k' }, "k"),
                step(InputEvent::Key { ch: 'i' }, "き"),
                step(InputEvent::Key { ch: 's' }, "きs"),
                step_full(InputEvent::Key { ch: 'h' }, "きsh", "き", "sh", None),
                step_full(InputEvent::Backspace, "きs", "き", "s", None),
                step_full(InputEvent::Backspace, "き", "き", "", None),
                step_full(InputEvent::Backspace, "", "", "", None),
                step(InputEvent::Key { ch: 'm' }, "m"),
                step(InputEvent::Key { ch: 'a' }, "ま"),
                step(InputEvent::Key { ch: 't' }, "まt"),
                step(InputEvent::Key { ch: 'c' }, "まtc"),
                step(InputEvent::Key { ch: 'h' }, "まtch"),
                step_full(InputEvent::Backspace, "まtc", "ま", "tc", None),
                step_full(InputEvent::Backspace, "まt", "ま", "t", None),
                step(InputEvent::Key { ch: 'a' }, "また"),
                step_full(InputEvent::Enter, "", "", "", Some("また")),
                step(InputEvent::Key { ch: 'g' }, "g"),
                step(InputEvent::Key { ch: 'a' }, "が"),
                step(InputEvent::Key { ch: 'k' }, "がk"),
                step_full(InputEvent::Key { ch: 'k' }, "がっk", "がっ", "k", None),
                step_full(InputEvent::Backspace, "がっ", "がっ", "", None),
                step_full(InputEvent::Backspace, "が", "が", "", None),
                step_full(InputEvent::Enter, "", "", "", Some("が")),
            ],
        }
    }

    fn transcript_paste_and_nfc() -> GoldenTranscript {
        let nfd_gakkou = "か\u{3099}っこう";
        assert_ne!(nfd_gakkou, "がっこう");

        GoldenTranscript {
            name: "paste_and_nfc_boundaries".to_string(),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![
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
                step_full(InputEvent::Key { ch: 'k' }, "k", "", "k", None),
                step_full(
                    InputEvent::Paste {
                        text: String::new(),
                    },
                    "k",
                    "",
                    "k",
                    None,
                ),
                step_full(InputEvent::Clear, "", "", "", None),
            ],
        }
    }

    fn transcript_ime_composition() -> GoldenTranscript {
        GoldenTranscript {
            name: "ime_composition_passthrough".to_string(),
            fixture_kind: "symbolic_fixture".to_string(),
            config: InputConfig::default(),
            steps: vec![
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
                step(InputEvent::Key { ch: 'n' }, "n"),
                step_full(
                    InputEvent::CompositionEnd {
                        text: "語".to_string(),
                    },
                    "ん語",
                    "ん語",
                    "",
                    None,
                ),
                step_full(InputEvent::Enter, "", "", "", Some("ん語")),
            ],
        }
    }

    fn transcript_json_roundtrip() -> GoldenTranscript {
        let original = GoldenTranscript {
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
        let encoded = serde_json::to_string(&original).expect("serialize golden transcript");
        let decoded: GoldenTranscript =
            serde_json::from_str(&encoded).expect("deserialize golden transcript");
        assert_eq!(decoded, original);
        decoded
    }

    fn run_custom_config_engine_cases() -> Vec<Value> {
        let mut dash_only = InputEngine::new(InputConfig {
            convert_extended_punctuation: false,
            ..InputConfig::default()
        });
        let mut dash_steps = Vec::new();
        for ch in "ra-men.".chars() {
            dash_steps.push(dash_only.apply(InputEvent::Key { ch }));
        }
        let dash_enter = dash_only.apply(InputEvent::Enter);
        assert_eq!(dash_enter.submitted.as_deref(), Some("らーめん."));
        dash_steps.push(dash_enter);

        let mut keep_n = InputEngine::new(InputConfig {
            flush_trailing_n_on_paste: false,
            ..InputConfig::default()
        });
        let paste_out = keep_n.apply(InputEvent::Paste {
            text: "hon".to_string(),
        });
        assert_eq!(paste_out.snapshot.committed, "ほ");
        assert_eq!(paste_out.snapshot.pending_romaji, "n");
        let keep_enter = keep_n.apply(InputEvent::Enter);
        assert_eq!(keep_enter.submitted.as_deref(), Some("ほん"));

        vec![
            json!({
                "name": "dash_only_punctuation_disabled",
                "config": serde_json::to_value(InputConfig {
                    convert_extended_punctuation: false,
                    ..InputConfig::default()
                })
                .expect("serialize InputConfig"),
                "outcomes": serde_json::to_value(&dash_steps).expect("serialize outcomes"),
            }),
            json!({
                "name": "paste_keep_trailing_n",
                "config": serde_json::to_value(InputConfig {
                    flush_trailing_n_on_paste: false,
                    ..InputConfig::default()
                })
                .expect("serialize InputConfig"),
                "outcomes": serde_json::to_value(&[paste_out, keep_enter])
                    .expect("serialize outcomes"),
            }),
        ]
    }

    struct WordBatch<'a> {
        name: &'a str,
        mode: ScriptMode,
        cases: &'a [(&'a str, &'a str)],
    }

    pub fn run() {
        let transcripts = [
            transcript_n_nn_apostrophe(),
            transcript_sokuon(),
            transcript_katakana_toggle(),
            transcript_backspace(),
            transcript_paste_and_nfc(),
            transcript_ime_composition(),
            transcript_json_roundtrip(),
        ];

        let mut dual_transcripts = Vec::with_capacity(transcripts.len());
        let mut total_dual_steps = 0u64;
        for t in &transcripts {
            let (entry, steps) = run_dual_transcript(t);
            dual_transcripts.push(entry);
            total_dual_steps += steps;
        }

        let word_batches: &[WordBatch<'_>] = &[
            WordBatch {
                name: "ny_and_non_hepburn_mb_mp",
                mode: ScriptMode::Auto,
                cases: &[
                    ("nyu", "にゅ"),
                    ("nyka", "んyか"),
                    ("mba", "mば"),
                    ("konbanwa", "こんばんわ"),
                ],
            },
            WordBatch {
                name: "sokuon_edges_and_non_geminating",
                mode: ScriptMode::Auto,
                cases: &[
                    ("kitte", "きって"),
                    ("zasshi", "ざっし"),
                    ("kkka", "っっか"),
                    ("lla", "lぁ"),
                    ("xxa", "xぁ"),
                    ("yya", "yや"),
                ],
            },
            WordBatch {
                name: "yoon_contractions_and_extended_kana",
                mode: ScriptMode::Auto,
                cases: &[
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
                ],
            },
            WordBatch {
                name: "x_and_l_small_kana",
                mode: ScriptMode::Auto,
                cases: &[
                    ("xaxixuxexo", "ぁぃぅぇぉ"),
                    ("lalilulelo", "ぁぃぅぇぉ"),
                    ("xyaxyuxyo", "ゃゅょ"),
                    ("lyalyulyo", "ゃゅょ"),
                    ("xtuxtsultultsu", "っっっっ"),
                    ("xwalwa", "ゎゎ"),
                    ("xkalkaxkelke", "ヵヵヶヶ"),
                    ("XTSULA", "ッァ"),
                ],
            },
            WordBatch {
                name: "dash_choun_and_punctuation",
                mode: ScriptMode::Auto,
                cases: &[
                    ("ra-men", "らーめん"),
                    ("KO-HI-", "コーヒー"),
                    ("konnnichiha.,[]/~!?", "こんにちは。、「」・〜！？"),
                    ("kon'nichiha", "こんにちは"),
                    ("konnichiha", "こんいちは"),
                ],
            },
            WordBatch {
                name: "explicit_hiragana_mode",
                mode: ScriptMode::Hiragana,
                cases: &[("KA-N", "かーん"), ("KOPPU", "こっぷ"), ("XTSULA", "っぁ")],
            },
            WordBatch {
                name: "explicit_katakana_mode",
                mode: ScriptMode::Katakana,
                cases: &[
                    ("ko-hi-", "コーヒー"),
                    ("ra-men", "ラーメン"),
                    ("matcha", "マッチャ"),
                ],
            },
        ];

        let mut dual_word_batches = Vec::with_capacity(word_batches.len());
        let mut total_word_cases = 0u64;
        for batch in word_batches {
            let (entry, count) = run_dual_word_batch(batch.name, batch.mode, batch.cases);
            dual_word_batches.push(entry);
            total_word_cases += count;
        }

        let custom_config_cases = run_custom_config_engine_cases();
        let report = json!({
            "schema": "kg-input.wasm-parity.v1",
            "suite": "R6-IME-16",
            "dual_transcripts": dual_transcripts,
            "dual_word_batches": dual_word_batches,
            "custom_config_engine_cases": custom_config_cases,
            "totals": {
                "dual_transcript_count": transcripts.len() as u64,
                "dual_transcript_steps": total_dual_steps,
                "dual_word_batch_count": word_batches.len() as u64,
                "dual_word_case_count": total_word_cases,
                "custom_config_case_count": 2u64,
            }
        });

        let canonical = serde_json::to_string(&report).expect("serialize canonical parity JSON");
        println!("{canonical}");
    }
}

#[cfg(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde"))]
fn main() {
    parity::run();
}

#[cfg(not(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde")))]
fn main() -> std::process::ExitCode {
    eprintln!(
        "wasm_golden_parity requires default `serde` feature and `--features wasm` (or wasm32)"
    );
    std::process::ExitCode::FAILURE
}
