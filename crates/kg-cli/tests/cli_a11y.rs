//! Automated Row 9 CLI accessibility and anti-leak verification suite (`CLI-01..CLI-24`).
//!
//! Uses strictly synthetic labels (`LBL_*`, `SYM_*`) and non-lexical kana syllables
//! (`rubric_points: 0`). Never self-certifies manual checks (`CLI-09`, `CLI-12`, `CLI-17`)
//! or deferred checks that require dependencies/surfaces absent from `kg-cli` (`CLI-03`
//! POSIX signal handler, `CLI-16` OS `SIGWINCH` raw-TTY hook, `CLI-23` raw-mode `termios`
//! and signal restore hooks). Pure-Rust linear role prefixes (`CLI-07`), display-width
//! wrapping (`CLI-13`), cursor-column math (`CLI-14`), viewport resize buffer preservation
//! (`CLI-16`), and safe-Rust RAII/panic-hook terminal restoration (`CLI-23`) are verified
//! deterministically below while `row9_cli_a11y` remains uncredited (`rubric_points: 0`)
//! until ratified.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::io::{BufRead, Cursor, Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use kg_cli::preview::{
    active_ansi_restore_guard_count, char_display_width, cursor_column_after,
    cursor_position_after, grapheme_clusters, install_terminal_restore_panic_hook,
    parse_and_validate_pack_bytes, parse_display_columns, str_display_width, wrap_display_columns,
    CursorPosition, DealMode, LoadedPack, PreviewClock, PreviewEngine, PreviewOptions,
    PreviewStageSnapshot, PreviewViewport, TerminalRestoreConfig, TerminalRestoreGuard,
    LINEAR_ROLE_PREFIXES, TERMINAL_RESTORE_SEQUENCE,
};
use kg_grade::{SessionStatus, BARE_PARTICLES};
use kg_schedule::EvidenceKind as ScheduleEvidenceKind;
use kg_store::{EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{json, Value};
use tempfile::TempDir;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

struct TestClock {
    now_ms: Cell<i64>,
    step_ms: i64,
}

impl TestClock {
    fn new(start_ms: i64, step_ms: i64) -> Self {
        Self {
            now_ms: Cell::new(start_ms),
            step_ms,
        }
    }

    fn set(&self, ms: i64) {
        self.now_ms.set(ms);
    }
}

impl PreviewClock for TestClock {
    fn now_ms(&self) -> i64 {
        let cur = self.now_ms.get();
        self.now_ms.set(cur + self.step_ms);
        cur
    }
}

fn synthetic_labels() -> Value {
    json!({
        "preview": "LBL_PREVIEW",
        "teach": "LBL_TEACH",
        "example": "LBL_EXAMPLE",
        "practice": "LBL_PRACTICE",
        "so_far": "LBL_SO_FAR",
        "more_needed": "[LBL_MORE]",
        "placed": "LBL_PLACED",
        "not_placed": "LBL_NOT_PLACED",
        "duplicate": "LBL_DUPLICATE",
        "bind": "LBL_BIND",
        "register_mismatch": "LBL_REG_MISMATCH",
        "order": "LBL_ORDER",
        "complete": "LBL_COMPLETE",
        "hint": "LBL_HINT",
        "answer": "LBL_ANSWER",
        "challenge": "LBL_CHALLENGE",
        "actions": "LBL_ACTIONS :hint :giveup :challenge :next :quit",
        "continue": "LBL_CONTINUE",
        "stop": "LBL_STOP",
        "again": "LBL_AGAIN",
        "saved": "LBL_SAVED",
        "review": "LBL_REVIEW"
    })
}

fn synthetic_pack(items: Value) -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": synthetic_labels(),
        "items": items
    })
}

fn standard_items() -> Value {
    json!([
        {
            "id": "CANARY_ID_P01",
            "target_lp": "lp:CANARY_TARGET_P01",
            "explanation": "EXP_P01",
            "example": "EX_P01",
            "prompt": "PROMPT_P01",
            "support": ["SUP_P01"],
            "hint": "CANARY_HINT_P01",
            "answer": "CANARY_ANSWER_P01",
            "lattice": {
                "lattice_id": "sym:CANARY_LAT_P01",
                "is_symbolic_fixture": true,
                "register_policy": {
                    "kind": "required",
                    "required": "polite",
                    "required_target_lps": ["lp:CANARY_REQ_REG_P01"]
                },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "CANARY_SLOT_A",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "CANARY_REAL_A1",
                                "accepted_surfaces": ["ぱぴ"],
                                "canonical_display": "ぱぴ",
                                "probed_lps": ["lp:CANARY_PROBED_A"],
                                "exposed_lps": ["lp:CANARY_EXPOSED_A"]
                            },
                            {
                                "id": "CANARY_REAL_A_MISS",
                                "accepted_surfaces": ["ぷぱ"],
                                "canonical_display": "ぷぱ",
                                "is_contrast_near_miss": true,
                                "contrast_failed_lps": ["lp:CANARY_CONTRAST_A"],
                                "contrast_code": "CANARY_CONTRAST_CODE_A"
                            }
                        ]
                    },
                    {
                        "id": "CANARY_SLOT_B",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "CANARY_REAL_B_PLAIN",
                                "accepted_surfaces": ["ぷぺ"],
                                "canonical_display": "ぷぺ",
                                "register": "plain",
                                "probed_lps": ["lp:CANARY_PROBED_B_PLAIN"]
                            },
                            {
                                "id": "CANARY_REAL_B_POLITE",
                                "accepted_surfaces": ["ぽぱ"],
                                "canonical_display": "ぽぱ",
                                "register": "polite",
                                "probed_lps": ["lp:CANARY_TARGET_P01"]
                            }
                        ]
                    }
                ],
                "ordering": [
                    {"before": "CANARY_SLOT_A", "after": "CANARY_SLOT_B"}
                ],
                "lp_bindings": [
                    {
                        "lp_id": "lp:CANARY_BIND_P01",
                        "required_slots": ["CANARY_SLOT_A", "CANARY_SLOT_B"]
                    }
                ]
            }
        },
        {
            "id": "CANARY_ID_P02",
            "target_lp": "lp:CANARY_TARGET_P02",
            "explanation": "EXP_P02",
            "example": "EX_P02",
            "prompt": "PROMPT_P02",
            "support": [],
            "hint": "CANARY_HINT_P02",
            "answer": "CANARY_ANSWER_P02",
            "lattice": {
                "lattice_id": "sym:CANARY_LAT_P02",
                "is_symbolic_fixture": true,
                "register_policy": {"kind": "any"},
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "CANARY_SLOT_C",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "CANARY_REAL_C1",
                                "accepted_surfaces": ["ぬね"],
                                "canonical_display": "ぬね",
                                "probed_lps": ["lp:CANARY_TARGET_P02"]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        }
    ])
}

fn free_register_branch_item() -> Value {
    json!({
        "id": "p_branch",
        "target_lp": "lp:sym.branch",
        "explanation": "EXP_BR",
        "example": "EX_BR",
        "prompt": "PROMPT_BR",
        "support": [],
        "hint": "HINT_BR",
        "answer": "ANS_BR",
        "lattice": {
            "lattice_id": "sym:lat_br",
            "is_symbolic_fixture": true,
            "register_policy": {"kind": "any"},
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s1",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r1_pol",
                            "accepted_surfaces": ["ぱぴ"],
                            "canonical_display": "ぱぴ",
                            "register": "polite",
                            "probed_lps": ["lp:sym.br1"]
                        },
                        {
                            "id": "r1_pln",
                            "accepted_surfaces": ["ぷぺ"],
                            "canonical_display": "ぷぺ",
                            "register": "plain",
                            "probed_lps": ["lp:sym.br1"]
                        }
                    ]
                },
                {
                    "id": "s2",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r2_pol",
                            "accepted_surfaces": ["ぽぱ"],
                            "canonical_display": "ぽぱ",
                            "register": "polite",
                            "probed_lps": ["lp:sym.branch"]
                        },
                        {
                            "id": "r2_pln",
                            "accepted_surfaces": ["ぴぽ"],
                            "canonical_display": "ぴぽ",
                            "register": "plain",
                            "probed_lps": ["lp:sym.branch"]
                        }
                    ]
                }
            ],
            "ordering": [],
            "lp_bindings": []
        }
    })
}

fn load_pack(val: &Value) -> LoadedPack {
    let bytes = serde_json::to_vec(val).unwrap();
    parse_and_validate_pack_bytes(&bytes).unwrap()
}

fn write_pack(dir: &Path, name: &str, val: &Value) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, serde_json::to_vec_pretty(val).unwrap()).unwrap();
    path
}

fn run_engine(
    engine: &mut PreviewEngine,
    clock: &TestClock,
    script: &str,
    options: PreviewOptions,
) -> String {
    let mut input = Cursor::new(script.as_bytes());
    let mut out = Vec::new();
    engine
        .run_loop_with_options(clock, &mut input, &mut out, options)
        .unwrap();
    String::from_utf8(out).unwrap()
}

fn run_kg_preview(
    pack: &Path,
    state_db: Option<&Path>,
    extra_args: &[&str],
    envs: &[(&str, Option<&str>)],
    stdin_text: &str,
) -> Output {
    let mut cmd = Command::new(kg_bin());
    cmd.args(["play", "--preview"]).arg(pack);
    if let Some(db) = state_db {
        cmd.arg("--state-db").arg(db);
    }
    cmd.args(extra_args);
    cmd.env_remove("KG_UI");
    cmd.env_remove("NO_COLOR");
    for (key, val) in envs {
        match val {
            Some(v) => {
                cmd.env(key, v);
            }
            None => {
                cmd.env_remove(key);
            }
        }
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg play --preview");
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(stdin_text.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

fn read_until_contains(reader: &mut impl Read, buf: &mut Vec<u8>, needle: &[u8]) {
    let mut chunk = [0u8; 256];
    while !buf.windows(needle.len()).any(|w| w == needle) {
        let n = reader.read(&mut chunk).expect("read child stdout");
        assert!(
            n > 0,
            "child EOF before seeing {:?}; output so far:\n{}",
            String::from_utf8_lossy(needle),
            String::from_utf8_lossy(buf)
        );
        buf.extend_from_slice(&chunk[..n]);
    }
}

fn assert_no_control_or_spinner_chars(text: &str) {
    for ch in text.chars() {
        assert!(
            ch == '\n' || !ch.is_control(),
            "disallowed control char U+{:04X} in output:\n{text}",
            ch as u32
        );
        assert!(
            !('\u{2800}'..='\u{28FF}').contains(&ch),
            "disallowed braille spinner char U+{:04X} in output:\n{text}",
            ch as u32
        );
    }
}

fn assert_no_ansi_or_mode_escapes(bytes: &[u8]) {
    assert!(
        !bytes.contains(&0x1B),
        "found ESC byte in output:\n{}",
        String::from_utf8_lossy(bytes)
    );
    assert!(
        !bytes.windows(2).any(|w| w == [0xC2, 0x9B]),
        "found C1 CSI U+009B in output:\n{}",
        String::from_utf8_lossy(bytes)
    );
    assert!(
        !bytes.contains(&b'\r'),
        "found CR redraw byte in output:\n{}",
        String::from_utf8_lossy(bytes)
    );
}

#[test]
fn cli_01_empty_enter_digit_menu_reaches_every_preview_action() {
    let loaded = load_pack(&synthetic_pack(standard_items()));
    let clock = TestClock::new(1_700_000_000_000, 1_000);

    // Practice menu: 1 (resume), 2 (hint), 9 (invalid stays in menu), 5 (stop/save).
    let store = RedbEventStore::in_memory().unwrap();
    let mut engine = PreviewEngine::open(loaded.clone(), Some(Box::new(store))).unwrap();
    let out = run_engine(
        &mut engine,
        &clock,
        "\n\n1\npopa\n\n9\n2\n\n5\n",
        PreviewOptions::default(),
    );
    assert!(out.contains("  1  LBL_PRACTICE"));
    assert!(out.contains("  2  /hint (LBL_HINT)"));
    assert!(out.contains("  3  /show (LBL_ANSWER)"));
    assert!(out.contains("  4  /valid (LBL_CHALLENGE)"));
    assert!(out.contains("  5  /stop (LBL_STOP)"));
    assert!(out.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(out.contains("LBL_HINT: CANARY_HINT_P01"));
    assert!(out.contains("LBL_SAVED"));
    // open_teach, begin_practice, submit(ぽぱ), hint -> menu open/invalid/resume/quit persist 0.
    assert_eq!(engine.persisted_event_count().unwrap(), 4);

    // Practice menu: 4 (valid/challenge), then Resolved menu: 2 (show answer), 1 (next),
    // then p02 Practice menu: 3 (show/giveup), then Resolved menu: 1 (next -> OfferOptional),
    // then OfferOptional menu: 2 (optional practice), then Practice menu: 5 (stop).
    let mut engine2 = PreviewEngine::open(loaded.clone(), None).unwrap();
    let out2 = run_engine(
        &mut engine2,
        &clock,
        "\n\n4\n\n2\n\n1\n\n\n3\n\n1\n\n2\n\n5\n",
        PreviewOptions::default(),
    );
    assert!(out2.contains("LBL_CHALLENGE"));
    assert!(out2.contains("LBL_ANSWER: CANARY_ANSWER_P01"));
    assert!(out2.contains("LBL_ANSWER: CANARY_ANSWER_P02"));
    assert!(out2.contains("LBL_STOP"));
    assert!(out2.contains("[LBL_AGAIN]"));

    // OfferOptional menu: 1 (stop/save).
    let store3 = RedbEventStore::in_memory().unwrap();
    let mut engine3 = PreviewEngine::open(loaded, Some(Box::new(store3))).unwrap();
    let out3 = run_engine(
        &mut engine3,
        &clock,
        "\npapi\npopa\n/next\n\nnune\n/next\n\n1\n",
        PreviewOptions::default(),
    );
    assert!(out3.contains("LBL_STOP"));
    assert!(out3.contains("LBL_SAVED"));
    assert!(matches!(
        engine3.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));

    // Resolved menu: 3 (stop/save).
    let loaded4 = load_pack(&synthetic_pack(standard_items()));
    let store4 = RedbEventStore::in_memory().unwrap();
    let mut engine4 = PreviewEngine::open(loaded4, Some(Box::new(store4))).unwrap();
    let out4 = run_engine(
        &mut engine4,
        &clock,
        "\npapi\npopa\n\n3\n",
        PreviewOptions::default(),
    );
    assert!(out4.contains("LBL_SAVED"));
    assert!(matches!(
        engine4.stage_snapshot(),
        PreviewStageSnapshot::Resolved {
            status: SessionStatus::Completed,
            ..
        }
    ));
}

#[test]
fn cli_02_composing_letters_and_digits_never_trigger_commands() {
    let loaded = load_pack(&synthetic_pack(standard_items()));
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut engine = PreviewEngine::open(loaded, None).unwrap();

    // Send every ASCII/full-width digit, single shortcut-like letters, and mid-line slashes.
    let mut script = String::from("\n");
    for d in '0'..='9' {
        script.push(d);
        script.push('\n');
    }
    for d in '\u{FF10}'..='\u{FF19}' {
        script.push(d);
        script.push('\n');
    }
    for ch in ['a', 'h', 'q', 'n', 's', 'v', 'g', 'c', 'y', 'x'] {
        script.push(ch);
        script.push('\n');
    }
    script.push_str("か/stop\nぱぴ/quit\n");
    // Must still be in Practice on p01 (not exited, not hinted, not given up, not challenged).
    script.push_str("popa\n");

    let out = run_engine(&mut engine, &clock, &script, PreviewOptions::default());
    assert!(!out.contains("CANARY_HINT_P01"));
    assert!(!out.contains("CANARY_ANSWER_P01"));
    assert!(!out.contains("LBL_CHALLENGE"));
    assert!(out.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            item_idx: 0,
            hint_shown: false,
            ..
        }
    ));
}

#[test]
fn cli_03_partial_stop_and_eof_exit_every_state_and_sigint_preserves_db() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));

    let state_prefixes = [
        ("teach", ""),
        ("practice", "\n"),
        ("practice_after_hint", "\n/hint\n"),
        ("practice_menu", "\n\n"),
        ("resolved", "\npapi\n\npopa\n\n"),
        ("resolved_menu", "\npapi\n\npopa\n\n\n"),
        (
            "offer_optional",
            "\npapi\n\npopa\n\n/next\n\nnune\n\n/next\n",
        ),
        (
            "offer_optional_menu",
            "\npapi\n\npopa\n\n/next\n\nnune\n\n/next\n\n",
        ),
        ("practice_pending_confirm", "\nkan\n"),
    ];

    for (label, prefix) in state_prefixes {
        for (exit_name, terminator) in [
            ("slash_stop", "/stop\n"),
            ("fullwidth_stop", "／stop\n"),
            ("eof", ""),
        ] {
            let db = tmp.path().join(format!("{label}_{exit_name}.redb"));
            let script = format!("{prefix}{terminator}");
            let out = run_kg_preview(&pack, Some(&db), &["--linear"], &[], &script);
            assert!(
                out.status.success(),
                "{label}/{exit_name} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8(out.stdout).unwrap();
            assert!(
                stdout.contains("LBL_SAVED"),
                "{label}/{exit_name} missing LBL_SAVED:\n{stdout}"
            );
            assert!(db.exists(), "{label}/{exit_name} did not create db");
        }
    }

    // Symbolic interactive loop also honours /stop and full-width slash stop.
    for term in ["/stop\n", "／stop\n"] {
        let mut child = Command::new(kg_bin())
            .args(["play", "--seed", "0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(term.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
    }

    // Verify SIGINT exits cleanly (rc == 0), emits LBL_SAVED, and preserves committed redb state (CLI-03).
    #[cfg(unix)]
    {
        let db = tmp.path().join("sigint.redb");
        let mut child = Command::new(kg_bin())
            .args(["play", "--preview"])
            .arg(&pack)
            .arg("--state-db")
            .arg(&db)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        stdin.write_all(b"\npopa\n").unwrap();
        stdin.flush().unwrap();
        let mut captured = Vec::new();
        read_until_contains(&mut stdout, &mut captured, "LBL_SO_FAR: ___ぽぱ".as_bytes());
        let pid = child.id().to_string();
        let kill_status = Command::new("kill").args(["-INT", &pid]).status().unwrap();
        assert!(kill_status.success());
        let status = child.wait().unwrap();
        assert!(status.success(), "kg play should exit 0 on SIGINT");
        use std::io::Read as _;
        let mut tail = Vec::new();
        stdout.read_to_end(&mut tail).unwrap();
        captured.extend_from_slice(&tail);
        let sigint_out = String::from_utf8(captured).unwrap();
        assert!(
            sigint_out.contains("LBL_SAVED"),
            "SIGINT exit missing LBL_SAVED:\n{sigint_out}"
        );
        drop(stdin);

        let resumed = run_kg_preview(&pack, Some(&db), &[], &[], "/stop\n");
        assert!(resumed.status.success());
        let resumed_out = String::from_utf8(resumed.stdout).unwrap();
        assert!(!resumed_out.contains("[LBL_TEACH]"));
        assert!(resumed_out.contains("LBL_SO_FAR: ___ぽぱ"));
    }
}

#[test]
fn cli_04_stop_cue_has_no_default_ten_enters_do_not_dismiss() {
    let loaded = load_pack(&synthetic_pack(standard_items()));
    let store = RedbEventStore::in_memory().unwrap();
    let mut engine = PreviewEngine::open(loaded, Some(Box::new(store))).unwrap();
    let clock = TestClock::new(1_700_000_000_000, 1_000);

    let out = run_engine(
        &mut engine,
        &clock,
        "\npapi\npopa\n/next\n\nnune\n/next\n/stop\n",
        PreviewOptions::default(),
    );
    assert!(out.contains("LBL_STOP"));
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));
    let events_at_stop_cue = engine.persisted_event_count().unwrap();

    // Send 10 repeated empty Enters plus bogus text; stop cue must remain active with 0 events.
    let mut enters = "\n".repeat(10);
    enters.push_str("9\nzuzu\n/stop\n");
    let _ = run_engine(&mut engine, &clock, &enters, PreviewOptions::default());
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));
    assert_eq!(engine.persisted_event_count().unwrap(), events_at_stop_cue);

    // Explicit digit 2 enters optional practice.
    let opt_out = run_engine(&mut engine, &clock, "2\n/stop\n", PreviewOptions::default());
    assert!(opt_out.contains("[LBL_AGAIN]"));
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Optional,
            ..
        }
    ));
}

#[test]
fn cli_05_fullwidth_slash_and_fullwidth_digits_work_in_commands_and_menus() {
    let loaded = load_pack(&synthetic_pack(standard_items()));
    let store = RedbEventStore::in_memory().unwrap();
    let mut engine = PreviewEngine::open(loaded, Some(Box::new(store))).unwrap();
    let clock = TestClock::new(1_700_000_000_000, 1_000);

    // Full-width slash commands: ／hint, ／valid with full-width space U+3000, ／show, ／next, ／stop.
    let out = run_engine(
        &mut engine,
        &clock,
        "\n／hint\n／valid\u{3000}nune\n／show\n／next\n\n／show\n／next\n／stop\n",
        PreviewOptions::default(),
    );
    assert!(out.contains("LBL_HINT: CANARY_HINT_P01"));
    assert!(out.contains("LBL_CHALLENGE"));
    assert!(out.contains("LBL_ANSWER: CANARY_ANSWER_P01"));
    assert!(out.contains("LBL_ANSWER: CANARY_ANSWER_P02"));
    assert!(out.contains("LBL_STOP"));
    assert!(out.contains("LBL_SAVED"));

    // Full-width digits in Practice, Resolved, and OfferOptional menus.
    let loaded2 = load_pack(&synthetic_pack(standard_items()));
    let mut engine2 = PreviewEngine::open(loaded2, None).unwrap();
    let out2 = run_engine(
        &mut engine2,
        &clock,
        "\n\n０\n１\n\n２\n\n３\n\n１\n\n\n４\n\n１\n\n２\n\n５\n",
        PreviewOptions::default(),
    );
    assert!(out2.contains("LBL_HINT: CANARY_HINT_P01"));
    assert!(out2.contains("LBL_ANSWER: CANARY_ANSWER_P01"));
    assert!(out2.contains("LBL_CHALLENGE"));
    assert!(out2.contains("[LBL_AGAIN]"));
}

#[test]
fn cli_06_linear_output_has_no_escape_codes_cr_redraws_or_spinners() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));

    let script = "\n\x1b[31mbad\n\x07bell\nbad\u{009b}H\nbad\x08bs\npopa\n\n/hint\n\n1\n/stop\n";
    for (args, envs) in [
        (vec!["--linear", "--color=never"], vec![]),
        (vec![], vec![("KG_UI", Some("linear"))]),
        (vec![], vec![("TERM", Some("dumb"))]),
    ] {
        let out = run_kg_preview(&pack, None, &args, &envs, script);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_no_ansi_or_mode_escapes(&out.stdout);
        assert_no_ansi_or_mode_escapes(&out.stderr);
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_no_control_or_spinner_chars(&stdout);
        assert!(!stdout.contains("bell"));
        assert!(!stdout.contains("bad"));
    }

    let smoke = Command::new(kg_bin())
        .args(["play", "--smoke", "--linear", "--color=never"])
        .output()
        .unwrap();
    assert!(smoke.status.success());
    assert_no_ansi_or_mode_escapes(&smoke.stdout);
    assert_no_control_or_spinner_chars(&String::from_utf8(smoke.stdout).unwrap());
}

#[test]
fn cli_08_linear_mode_repeats_converted_kana_before_checking() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));

    // Both `--linear` and `KG_UI=linear` echo converted kana and wait for Enter confirmation.
    for (args, envs, db_name) in [
        (vec!["--linear"], vec![], "flag.redb"),
        (vec![], vec![("KG_UI", Some("linear"))], "env.redb"),
    ] {
        let db = tmp.path().join(db_name);
        // Type wrong romaji `zuzu`, discard by typing `popa`, confirm with empty Enter,
        // then type `kan` and quit via /stop without confirming `kan`.
        let out = run_kg_preview(
            &pack,
            Some(&db),
            &args,
            &envs,
            "\nzuzu\npopa\n\nkan\n/stop\n",
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.contains("  -> ずず"));
        assert!(stdout.contains("  -> ぽぱ"));
        assert!(stdout.contains("  -> かん"));
        assert!(
            !stdout.contains("LBL_NOT_PLACED"),
            "discarded unconfirmed inputs must not be graded:\n{stdout}"
        );
        assert!(stdout.contains("LBL_SO_FAR: ___ぽぱ"));

        let store = RedbEventStore::open(&db).unwrap();
        let submits: Vec<Option<String>> = store
            .read_events("dev-preview", 0)
            .unwrap()
            .into_iter()
            .filter_map(|ev| match ev.payload {
                LearnerEventPayload::PreviewCommand {
                    action, argument, ..
                } if action == "submit" => Some(argument),
                _ => None,
            })
            .collect();
        assert_eq!(submits, vec![Some("ぽぱ".to_string())]);
    }

    // Verify in-memory during a delayed Review that discarding unconfirmed `zuzu` does not
    // taint open slots (subsequent confirmed answer earns UnaidedCorrect).
    let loaded = load_pack(&synthetic_pack(json!([standard_items()[1].clone()])));
    let mut engine = PreviewEngine::open(loaded, None).unwrap();
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let linear = PreviewOptions {
        linear_confirm: true,
    };
    let _ = run_engine(&mut engine, &clock, "\nnune\n\n/next\n/stop\n", linear);
    assert!(engine.ingestor().record("lp:CANARY_TARGET_P02").is_none());

    clock.set(1_700_000_300_000);
    let _ = run_engine(&mut engine, &clock, "zuzu\nnune\n\n/stop\n", linear);
    let rec = engine.ingestor().record("lp:CANARY_TARGET_P02").unwrap();
    assert_eq!(rec.unaided_correct_count, 1);
    assert_eq!(rec.unaided_error_count, 0);
}

#[test]
fn cli_10_no_color_preserves_distinct_text_labels_for_every_feedback_code() {
    let tmp = TempDir::new().unwrap();
    let mut items = standard_items().as_array().unwrap().clone();
    items.push(free_register_branch_item());
    let pack = write_pack(
        tmp.path(),
        "pack.json",
        &synthetic_pack(Value::Array(items)),
    );

    // Exercise every feedback outcome in preview mode.
    let script = "\nwo\npopapapi\npupe\npupa\nzuzu\npopa\npopa\n/hint\npapi\n/next\n\n/valid\n/next\n\npapi\npipo\n/show\n/stop\n";
    let with_no_color = run_kg_preview(
        &pack,
        None,
        &["--color=never"],
        &[("NO_COLOR", Some("1"))],
        script,
    );
    let without_no_color = run_kg_preview(&pack, None, &[], &[], script);
    assert!(with_no_color.status.success());
    assert_eq!(with_no_color.stdout, without_no_color.stdout);
    assert_no_ansi_or_mode_escapes(&with_no_color.stdout);

    let stdout = String::from_utf8(with_no_color.stdout).unwrap();
    let expected_lines = [
        "LBL_BIND",
        "LBL_ORDER",
        "LBL_REG_MISMATCH (polite)",
        "LBL_NOT_PLACED",
        "LBL_PLACED",
        "LBL_DUPLICATE",
        "LBL_HINT: CANARY_HINT_P01",
        "LBL_COMPLETE",
        "LBL_CHALLENGE",
        "LBL_REG_MISMATCH",
        "LBL_ANSWER: ANS_BR",
    ];
    let mut distinct = BTreeSet::new();
    for line in expected_lines {
        assert!(
            stdout.lines().any(|l| l.trim_start_matches("> ") == line),
            "missing distinct feedback line {line:?} in:\n{stdout}"
        );
        assert!(distinct.insert(line));
    }
    assert_eq!(distinct.len(), expected_lines.len());

    // Symbolic smoke mode under NO_COLOR also emits distinct feedback codes with zero ANSI.
    let smoke = Command::new(kg_bin())
        .args(["play", "--smoke", "--seed", "0", "--color=never"])
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert!(smoke.status.success());
    assert_no_ansi_or_mode_escapes(&smoke.stdout);
    let smoke_out = String::from_utf8(smoke.stdout).unwrap();
    for code in [
        "PROMPT_STARTED",
        "SLOT_FILLED",
        "ATTEMPT_COMPLETED",
        "REJECT_LONE_FRAGMENT",
        "REJECT_REGISTER_MISMATCH",
        "NOOP_ALREADY_FILLED",
        "HINT_ISSUED",
        "FEEDBACK_ABSTAIN_UNSEEN_ALT",
    ] {
        assert!(smoke_out.contains(code), "missing smoke code {code}");
    }
}

#[test]
fn cli_11_only_16_terminal_colors_no_bg_fill_no_dim() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));
    let script = "\n\n1\npupe\npopa\npapi\n\n1\n\n/show\n/next\n/stop\n";
    let out = run_kg_preview(&pack, None, &[], &[], script);
    assert!(out.status.success());
    // Monochrome default emits 0 SGR sequences (strict subset of 16 colors; 0 dim; 0 bg fill).
    assert_no_ansi_or_mode_escapes(&out.stdout);
    assert_no_ansi_or_mode_escapes(&out.stderr);
}

#[test]
fn cli_15_interface_marks_use_only_unambiguous_width_ascii() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));
    let script = "\n\n1\npupe\npopa\n\n2\n/stop\n";
    let out = run_kg_preview(&pack, None, &["--linear"], &[], script);
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();

    // Strip the single expected synthetic kana surface (`ぷぺ`, `ぽぱ`) to inspect pure chrome.
    let chrome = stdout.replace("ぷぺ", "").replace("ぽぱ", "");
    for ch in chrome.chars() {
        assert!(
            ch == '\n' || (' '..='~').contains(&ch),
            "non-ASCII interface mark U+{:04X} ({ch:?}) in chrome:\n{stdout}",
            ch as u32
        );
        assert!(
            !matches!(
                ch,
                '─' | '·'
                    | '…'
                    | '●'
                    | '\u{2500}'..='\u{257F}'
                    | '\u{25A0}'..='\u{25FF}'
                    | '\u{2010}'..='\u{2027}'
            ),
            "ambiguous-width interface mark U+{:04X}",
            ch as u32
        );
    }

    let smoke = Command::new(kg_bin())
        .args(["play", "--smoke", "--seed", "0"])
        .output()
        .unwrap();
    assert!(smoke.status.success());
    for ch in String::from_utf8(smoke.stdout).unwrap().chars() {
        assert!(ch == '\n' || (' '..='~').contains(&ch));
    }
}

#[test]
fn cli_18_unconverted_letters_block_sending_and_final_n_converts() {
    let item_with_n = json!({
        "id": "p_n",
        "target_lp": "lp:sym.n",
        "explanation": "EXP_N",
        "example": "EX_N",
        "prompt": "PROMPT_N",
        "support": [],
        "hint": "HINT_N",
        "answer": "ANS_N",
        "lattice": {
            "lattice_id": "sym:lat_n",
            "is_symbolic_fixture": true,
            "register_policy": {"kind": "any"},
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s_n",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_n",
                            "accepted_surfaces": ["ぱぴん"],
                            "canonical_display": "ぱぴん",
                            "probed_lps": ["lp:sym.n"]
                        }
                    ]
                }
            ],
            "ordering": [],
            "lp_bindings": []
        }
    });

    let loaded = load_pack(&synthetic_pack(json!([item_with_n])));
    let store = RedbEventStore::in_memory().unwrap();
    let mut engine = PreviewEngine::open(loaded, Some(Box::new(store))).unwrap();
    let clock = TestClock::new(1_700_000_000_000, 1_000);

    // Advance past Teach to delayed Review where unaided evidence is tracked.
    let _ = run_engine(
        &mut engine,
        &clock,
        "\npapin\n/next\n/stop\n",
        PreviewOptions::default(),
    );
    clock.set(1_700_000_300_000);
    let _ = run_engine(&mut engine, &clock, "/stop\n", PreviewOptions::default());
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Review,
            ..
        }
    ));
    let events_before = engine.persisted_event_count().unwrap();
    let rev_before = engine.session_rev();

    // Unconverted ASCII letters must block sending, record 0 events, and not taint open slots.
    let blocked_script = "k\nq\nkak\nny\nsh\ntt\npapik\nk n\nk'\n/stop\n";
    let blocked_out = run_engine(
        &mut engine,
        &clock,
        blocked_script,
        PreviewOptions {
            linear_confirm: true,
        },
    );
    assert!(!blocked_out.contains("LBL_NOT_PLACED"));
    assert_eq!(engine.persisted_event_count().unwrap(), events_before);
    assert_eq!(engine.session_rev(), rev_before);

    // Trailing single `n` converts to `ん` (`papin` -> `ぱぴん`) and earns UnaidedCorrect.
    let ok_out = run_engine(
        &mut engine,
        &clock,
        "papin\n/stop\n",
        PreviewOptions::default(),
    );
    assert!(ok_out.contains("  -> ぱぴん"));
    assert!(ok_out.contains("LBL_COMPLETE"));
    let rec = engine.ingestor().record("lp:sym.n").unwrap();
    assert_eq!(rec.unaided_correct_count, 1);
    assert_eq!(rec.unaided_error_count, 0);

    // Trailing uppercase `N` converts to `ン` without being blocked.
    let loaded2 = load_pack(&synthetic_pack(json!([standard_items()[1].clone()])));
    let mut engine2 = PreviewEngine::open(loaded2, None).unwrap();
    let out_upper = run_engine(
        &mut engine2,
        &clock,
        "\nkaN\n/stop\n",
        PreviewOptions::default(),
    );
    assert!(out_upper.contains("  -> かン"));
    assert!(out_upper.contains("LBL_NOT_PLACED"));
}

#[test]
fn cli_19_no_planted_answer_or_internal_markers_before_close() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));

    // Interact through Teach, Practice, open menu, unplaced, bare particle, register mismatch,
    // and partial fill of slot B (leaving slot A surface `ぱぴ` untyped).
    let out = run_kg_preview(
        &pack,
        None,
        &[],
        &[],
        "\n\n1\nzuzu\nwo\npupe\npopa\npopa\n/stop\n",
    );
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    let combined = format!("{stdout}\n{stderr}");

    assert!(!combined.contains("\x1b]0;") && !combined.contains("\x1b]2;"));
    for marker in [
        "CANARY_ID_P01",
        "CANARY_TARGET_P01",
        "CANARY_HINT_P01",
        "CANARY_ANSWER_P01",
        "CANARY_LAT_P01",
        "CANARY_REQ_REG_P01",
        "CANARY_SLOT_A",
        "CANARY_SLOT_B",
        "CANARY_REAL_A1",
        "CANARY_REAL_A_MISS",
        "CANARY_REAL_B_PLAIN",
        "CANARY_REAL_B_POLITE",
        "CANARY_PROBED_A",
        "CANARY_EXPOSED_A",
        "CANARY_CONTRAST_A",
        "CANARY_CONTRAST_CODE_A",
        "CANARY_PROBED_B_PLAIN",
        "CANARY_BIND_P01",
        "CANARY_ID_P02",
        "CANARY_ANSWER_P02",
        "ぱぴ",
    ] {
        assert!(
            !combined.contains(marker),
            "leaked marker {marker:?} before close:\n{combined}"
        );
    }

    // Completing the item still keeps CANARY_ANSWER_P01 hidden unless /show is invoked.
    let completed = run_kg_preview(&pack, None, &[], &[], "\npapi\npopa\n/stop\n");
    assert!(completed.status.success());
    let completed_out = String::from_utf8(completed.stdout).unwrap();
    assert!(completed_out.contains("LBL_COMPLETE"));
    assert!(!completed_out.contains("CANARY_ANSWER_P01"));

    // Validation error on a control char inside `answer` must not echo the answer canary.
    let mut bad = synthetic_pack(standard_items());
    bad["items"][0]["answer"] = json!("CANARY_ANSWER_P01\x1b");
    let bad_pack = write_pack(tmp.path(), "bad.json", &bad);
    let err_out = Command::new(kg_bin())
        .args(["play", "--check-preview"])
        .arg(&bad_pack)
        .output()
        .unwrap();
    assert!(!err_out.status.success());
    let err_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&err_out.stdout),
        String::from_utf8_lossy(&err_out.stderr)
    );
    assert!(!err_text.contains("CANARY_ANSWER_P01"));
}

#[test]
fn cli_20_pre_hint_output_hides_count_order_and_category_of_missing_parts() {
    let make_item = |slot_surfaces: &[(&str, &str)]| {
        let slots: Vec<Value> = slot_surfaces
            .iter()
            .enumerate()
            .map(|(idx, (sid, surf))| {
                json!({
                    "id": sid,
                    "display_order": idx,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": format!("r_{idx}"),
                            "accepted_surfaces": [surf],
                            "canonical_display": surf,
                            "probed_lps": [format!("lp:s_{idx}")]
                        }
                    ]
                })
            })
            .collect();
        synthetic_pack(json!([{
            "id": "same_shape",
            "target_lp": "lp:s_0",
            "explanation": "SAME_EXP",
            "example": "SAME_EX",
            "prompt": "SAME_PROMPT",
            "support": ["SAME_SUP"],
            "hint": "HIDDEN_HINT",
            "answer": "HIDDEN_ANS",
            "lattice": {
                "lattice_id": "sym:same",
                "is_symbolic_fixture": true,
                "register_policy": {"kind": "any"},
                "terminal_punctuation": "。",
                "slots": slots,
                "ordering": [],
                "lp_bindings": []
            }
        }]))
    };

    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut e1 = PreviewEngine::open(load_pack(&make_item(&[("OBJ_SLOT", "ぱぴ")])), None).unwrap();
    let mut e2 = PreviewEngine::open(
        load_pack(&make_item(&[("TIME_SLOT", "ぱぴ"), ("VERB_SLOT", "ぽぱ")])),
        None,
    )
    .unwrap();
    let mut e4 = PreviewEngine::open(
        load_pack(&make_item(&[
            ("TOPIC_SLOT", "ぬね"),
            ("LOC_SLOT", "ぴぽ"),
            ("OBJ_SLOT", "ぷぺ"),
            ("VERB_SLOT", "ぱぴ"),
        ])),
        None,
    )
    .unwrap();

    // Pre-fill output must be byte-identical (`___`) regardless of 1, 2, or 4 slots and categories.
    let o1 = run_engine(&mut e1, &clock, "\n/stop\n", PreviewOptions::default());
    let o2 = run_engine(&mut e2, &clock, "\n/stop\n", PreviewOptions::default());
    let o4 = run_engine(&mut e4, &clock, "\n/stop\n", PreviewOptions::default());
    assert_eq!(o1, o2);
    assert_eq!(o2, o4);
    assert!(o4.contains("LBL_SO_FAR: ___"));
    assert!(!o4.contains("＿＿"));
    assert!(!o4.contains("[LBL_MORE]"));
    assert!(!o4.contains("TOPIC_SLOT"));

    // Leading filled with 1 vs 3 trailing missing slots collapses identically to `ぱぴ___`.
    let mut e4_lead = PreviewEngine::open(
        load_pack(&make_item(&[
            ("TOPIC_SLOT", "ぱぴ"),
            ("LOC_SLOT", "ぴぽ"),
            ("OBJ_SLOT", "ぷぺ"),
            ("VERB_SLOT", "ぬね"),
        ])),
        None,
    )
    .unwrap();
    let _ = run_engine(&mut e4_lead, &clock, "\n/stop\n", PreviewOptions::default());
    let f2_lead = run_engine(&mut e2, &clock, "ぱぴ\n/stop\n", PreviewOptions::default());
    let f4_lead = run_engine(
        &mut e4_lead,
        &clock,
        "ぱぴ\n/stop\n",
        PreviewOptions::default(),
    );
    assert_eq!(f2_lead, f4_lead);
    assert!(f4_lead.contains("LBL_SO_FAR: ぱぴ___"));

    // Trailing filled with 1 vs 3 leading missing slots collapses identically to `___ぱぴ`.
    let mut e2_tail = PreviewEngine::open(
        load_pack(&make_item(&[("OBJ_SLOT", "ぬね"), ("VERB_SLOT", "ぱぴ")])),
        None,
    )
    .unwrap();
    let _ = run_engine(&mut e2_tail, &clock, "\n/stop\n", PreviewOptions::default());
    let f2_tail = run_engine(
        &mut e2_tail,
        &clock,
        "ぱぴ\n/stop\n",
        PreviewOptions::default(),
    );
    let f4_tail = run_engine(&mut e4, &clock, "ぱぴ\n/stop\n", PreviewOptions::default());
    assert_eq!(f2_tail, f4_tail);
    assert!(f4_tail.contains("LBL_SO_FAR: ___ぱぴ"));

    // Middle filled with 1+1 vs 2+2 missing slots collapses identically to `___ぱぴ___`.
    let mut e3_mid = PreviewEngine::open(
        load_pack(&make_item(&[
            ("S0", "ぬね"),
            ("S1", "ぱぴ"),
            ("S2", "ぽぱ"),
        ])),
        None,
    )
    .unwrap();
    let mut e5_mid = PreviewEngine::open(
        load_pack(&make_item(&[
            ("S0", "ぬね"),
            ("S1", "ぴぽ"),
            ("S2", "ぱぴ"),
            ("S3", "ぷぺ"),
            ("S4", "ぽぱ"),
        ])),
        None,
    )
    .unwrap();
    let _ = run_engine(&mut e3_mid, &clock, "\n/stop\n", PreviewOptions::default());
    let _ = run_engine(&mut e5_mid, &clock, "\n/stop\n", PreviewOptions::default());
    let f3_mid = run_engine(
        &mut e3_mid,
        &clock,
        "ぱぴ\n/stop\n",
        PreviewOptions::default(),
    );
    let f5_mid = run_engine(
        &mut e5_mid,
        &clock,
        "ぱぴ\n/stop\n",
        PreviewOptions::default(),
    );
    assert_eq!(f3_mid, f5_mid);
    assert!(f5_mid.contains("LBL_SO_FAR: ___ぱぴ___"));

    // Multi-island `___ぱぴ___ぽぱ___` collapses adjacent missing runs identically (1 vs 2 missing per run).
    let mut e5_islands = PreviewEngine::open(
        load_pack(&make_item(&[
            ("S0", "ぬね"),
            ("S1", "ぱぴ"),
            ("S2", "ぴぽ"),
            ("S3", "ぽぱ"),
            ("S4", "まみ"),
        ])),
        None,
    )
    .unwrap();
    let mut e8_islands = PreviewEngine::open(
        load_pack(&make_item(&[
            ("S0", "ぬね"),
            ("S1", "にょ"),
            ("S2", "ぱぴ"),
            ("S3", "ぴぽ"),
            ("S4", "ぷぺ"),
            ("S5", "ぽぱ"),
            ("S6", "まみ"),
            ("S7", "むめ"),
        ])),
        None,
    )
    .unwrap();
    let _ = run_engine(
        &mut e5_islands,
        &clock,
        "\n/stop\n",
        PreviewOptions::default(),
    );
    let _ = run_engine(
        &mut e8_islands,
        &clock,
        "\n/stop\n",
        PreviewOptions::default(),
    );
    let f5_isl = run_engine(
        &mut e5_islands,
        &clock,
        "ぱぴ\nぽぱ\n/stop\n",
        PreviewOptions::default(),
    );
    let f8_isl = run_engine(
        &mut e8_islands,
        &clock,
        "ぱぴ\nぽぱ\n/stop\n",
        PreviewOptions::default(),
    );
    assert_eq!(f5_isl, f8_isl);
    assert!(f8_isl.contains("LBL_SO_FAR: ___ぱぴ___ぽぱ___"));
}

#[test]
fn cli_21_every_bare_particle_gets_identical_reply_across_prompts() {
    let make_pack = |surfaces: &[&str]| {
        let slots: Vec<Value> = surfaces
            .iter()
            .enumerate()
            .map(|(i, s)| {
                json!({
                    "id": format!("slot_{i}"),
                    "display_order": i,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": format!("r_{i}"),
                        "accepted_surfaces": [s],
                        "canonical_display": s,
                        "probed_lps": [format!("lp:bp_{i}")]
                    }]
                })
            })
            .collect();
        synthetic_pack(json!([{
            "id": "bp_item",
            "target_lp": "lp:bp_0",
            "explanation": "EXP",
            "example": "EX",
            "prompt": "PROMPT",
            "support": [],
            "hint": "HINT",
            "answer": surfaces.join(" "),
            "lattice": {
                "lattice_id": "sym:bp",
                "is_symbolic_fixture": true,
                "register_policy": {"kind": "any"},
                "terminal_punctuation": "。",
                "slots": slots,
                "ordering": [],
                "lp_bindings": []
            }
        }]))
    };

    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut ea = PreviewEngine::open(load_pack(&make_pack(&["ぱぴを", "ぽぱは"])), None).unwrap();
    let mut eb = PreviewEngine::open(load_pack(&make_pack(&["ぬねに", "ぴぽが"])), None).unwrap();
    let _ = run_engine(&mut ea, &clock, "\n/stop\n", PreviewOptions::default());
    let _ = run_engine(&mut eb, &clock, "\n/stop\n", PreviewOptions::default());

    let mut script = String::new();
    for particle in BARE_PARTICLES {
        script.push_str(particle);
        script.push('\n');
    }
    script.push_str("/stop\n");

    let out_a = run_engine(&mut ea, &clock, &script, PreviewOptions::default());
    let out_b = run_engine(&mut eb, &clock, &script, PreviewOptions::default());
    assert_eq!(out_a, out_b);

    let segments: Vec<&str> = out_a
        .split("> ")
        .skip(1)
        .take(BARE_PARTICLES.len())
        .collect();
    assert_eq!(segments.len(), BARE_PARTICLES.len());
    for seg in &segments {
        assert_eq!(seg, &segments[0]);
        assert!(seg.contains("LBL_BIND"));
    }

    // Bare-particle probing during delayed Review must not taint open slots.
    let mut er = PreviewEngine::open(load_pack(&make_pack(&["ぱぴを"])), None).unwrap();
    let _ = run_engine(
        &mut er,
        &clock,
        "\nぱぴを\n/next\n/stop\n",
        PreviewOptions::default(),
    );
    clock.set(1_700_000_300_000);
    let _ = run_engine(
        &mut er,
        &clock,
        "を\nが\nぱぴを\n/stop\n",
        PreviewOptions::default(),
    );
    let rec = er.ingestor().record("lp:bp_0").unwrap();
    assert_eq!(rec.unaided_correct_count, 1);
    assert_eq!(rec.unaided_error_count, 0);
}

#[test]
fn cli_22_valid_answer_action_appears_after_every_unplaced_text() {
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut engine =
        PreviewEngine::open(load_pack(&synthetic_pack(standard_items())), None).unwrap();
    let _ = run_engine(&mut engine, &clock, "\n/stop\n", PreviewOptions::default());

    let unplaced_inputs = [
        ("unrecognized", "ずず"),
        ("contrast_near_miss", "ぷぱ"),
        ("register_mismatch", "ぷぺ"),
        ("ordering_violation", "ぽぱぱぴ"),
        ("lone_fragment", "を"),
    ];
    let mut script = String::new();
    for (_, text) in &unplaced_inputs {
        script.push_str(text);
        script.push('\n');
    }
    // Placed and duplicate should NOT emit the unplaced `/valid (:challenge)` prompt line.
    script.push_str("ぽぱ\nぽぱ\n/stop\n");

    let out = run_engine(&mut engine, &clock, &script, PreviewOptions::default());
    let segments: Vec<&str> = out.split("> ").skip(1).take(7).collect();
    for (idx, (kind, _)) in unplaced_inputs.iter().enumerate() {
        assert!(
            segments[idx].contains("  /valid (:challenge)"),
            "{kind} missing /valid action:\n{}",
            segments[idx]
        );
        assert!(
            segments[idx].contains("LBL_ACTIONS"),
            "{kind} missing LBL_ACTIONS:\n{}",
            segments[idx]
        );
    }
    // Plausible contrast near-miss must be byte-identical to implausible unrecognized.
    assert_eq!(segments[0], segments[1]);
    assert!(!segments[5].contains("/valid (:challenge)"));
    assert!(!segments[6].contains("/valid (:challenge)"));

    // Branch conflict (register) also emits `/valid (:challenge)`.
    let mut eb = PreviewEngine::open(
        load_pack(&synthetic_pack(json!([free_register_branch_item()]))),
        None,
    )
    .unwrap();
    let out_b = run_engine(
        &mut eb,
        &clock,
        "\nぱぴ\nぴぽ\n/stop\n",
        PreviewOptions::default(),
    );
    let seg_conflict = out_b.split("> ").nth(3).unwrap();
    assert!(seg_conflict.contains("LBL_REG_MISMATCH"));
    assert!(seg_conflict.contains("  /valid (:challenge)"));
}

#[test]
fn cli_23_partial_no_terminal_mode_mutation_on_exit_and_signals() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));

    let normal = run_kg_preview(&pack, None, &[], &[], "/stop\n");
    assert!(normal.status.success());
    assert_no_ansi_or_mode_escapes(&normal.stdout);
    assert_no_ansi_or_mode_escapes(&normal.stderr);

    let eof = run_kg_preview(&pack, None, &[], &[], "");
    assert!(eof.status.success());
    assert_no_ansi_or_mode_escapes(&eof.stdout);
    assert_no_ansi_or_mode_escapes(&eof.stderr);

    let missing = Command::new(kg_bin())
        .args(["play", "--preview"])
        .arg(tmp.path().join("missing.json"))
        .output()
        .unwrap();
    assert!(!missing.status.success());
    assert_no_ansi_or_mode_escapes(&missing.stdout);
    assert_no_ansi_or_mode_escapes(&missing.stderr);

    #[cfg(unix)]
    for sig in ["-INT", "-TERM"] {
        let mut child = Command::new(kg_bin())
            .args(["play", "--preview"])
            .arg(&pack)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        stdin.write_all(b"\n").unwrap();
        stdin.flush().unwrap();
        let mut out_buf = Vec::new();
        read_until_contains(&mut stdout, &mut out_buf, b"PROMPT_P01");
        let pid = child.id().to_string();
        assert!(Command::new("kill")
            .args([sig, &pid])
            .status()
            .unwrap()
            .success());
        let _ = child.wait().unwrap();
        drop(stdin);
        let _ = stdout.read_to_end(&mut out_buf);
        let mut err_buf = Vec::new();
        let _ = stderr.read_to_end(&mut err_buf);
        assert_no_ansi_or_mode_escapes(&out_buf);
        assert_no_ansi_or_mode_escapes(&err_buf);
    }
}

#[test]
fn cli_24_resume_after_sigkill_preserves_item_placed_text_and_hint() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));
    let db = tmp.path().join("kill_resume.redb");

    let mut child = Command::new(kg_bin())
        .args(["play", "--preview"])
        .arg(&pack)
        .args(["--linear", "--state-db"])
        .arg(&db)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    // Advance to Practice, place `popa` (confirmed), request `/hint`, and type unconfirmed `zuzu`.
    stdin.write_all(b"\npopa\n\n/hint\nzuzu\n").unwrap();
    stdin.flush().unwrap();
    let mut captured = Vec::new();
    read_until_contains(&mut stdout, &mut captured, "  -> ずず".as_bytes());
    child.kill().unwrap();
    let _ = child.wait().unwrap();
    drop(stdin);

    // Unconfirmed `zuzu` draft must not have been persisted.
    {
        let store = RedbEventStore::open(&db).unwrap();
        let events = store.read_events("dev-preview", 0).unwrap();
        assert_eq!(events.len(), 4);
        assert!(!events.iter().any(|ev| match &ev.payload {
            LearnerEventPayload::PreviewCommand { argument, .. } =>
                argument.as_deref() == Some("ずず"),
            _ => false,
        }));
    }

    // Resume returns straight to Practice with `ぽぱ` and hint intact, then completes cleanly.
    let resumed = run_kg_preview(&pack, Some(&db), &["--linear"], &[], "papi\n\n/stop\n");
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let out = String::from_utf8(resumed.stdout).unwrap();
    assert!(!out.contains("[LBL_TEACH]"));
    assert!(out.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(out.contains("LBL_HINT: CANARY_HINT_P01"));
    assert!(out.contains("LBL_COMPLETE"));
    assert!(out.contains("  ぱぴ ぽぱ。"));
    assert!(out.contains("LBL_SAVED"));
}

#[test]
fn supplemental_repeat_enter_and_duplicate_are_non_farmable() {
    // Preview mode: delayed Review repeated duplicates & empty Enters do not inflate review_count.
    let loaded = load_pack(&synthetic_pack(json!([standard_items()[1].clone()])));
    let mut engine = PreviewEngine::open(loaded, None).unwrap();
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let _ = run_engine(
        &mut engine,
        &clock,
        "\nnune\n/next\n/stop\n",
        PreviewOptions::default(),
    );
    clock.set(1_700_000_300_000);
    let _ = run_engine(
        &mut engine,
        &clock,
        "\n1\n\n1\nnune\n/next\n2\nnune\n/next\n2\nnune\n/stop\n",
        PreviewOptions::default(),
    );
    let rec = engine.ingestor().record("lp:CANARY_TARGET_P02").unwrap();
    assert_eq!(rec.review_count, 1);
    assert_eq!(rec.unaided_correct_count, 1);
    assert_eq!(engine.last_finalized_mode(), Some(DealMode::Optional));

    // Symbolic interactive loop: repeated duplicate token and empty Enter cannot farm score.
    let mut child = Command::new(kg_bin())
        .args(["play", "--seed", "0", "--clock-ms", "1700000000000"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "sym_topic_a").unwrap();
        writeln!(stdin, ":status").unwrap();
        writeln!(stdin, "sym_topic_a").unwrap();
        writeln!(stdin, "sym_topic_a").unwrap();
        writeln!(stdin).unwrap();
        writeln!(stdin).unwrap();
        writeln!(stdin, ":status").unwrap();
        writeln!(stdin, "/stop").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let scores: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("[STATUS]"))
        .map(|l| {
            l.split_whitespace()
                .find(|t| t.starts_with("score="))
                .unwrap()
        })
        .collect();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0], scores[1], "duplicate/empty Enter farmed score");
}

#[test]
fn supplemental_redb_state_db_outside_repo_guard() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack(standard_items()));

    let repo_dir = tmp.path().join("repo");
    std::fs::create_dir_all(repo_dir.join(".git")).unwrap();
    let in_repo = repo_dir.join("sub/state.redb");
    assert!(!run_kg_preview(&pack, Some(&in_repo), &[], &[], "/stop\n")
        .status
        .success());
    assert!(!in_repo.exists());

    let wt_dir = tmp.path().join("worktree");
    std::fs::create_dir_all(&wt_dir).unwrap();
    std::fs::write(wt_dir.join(".git"), "gitdir: /nonexistent\n").unwrap();
    let in_wt = wt_dir.join("state.redb");
    assert!(!run_kg_preview(&pack, Some(&in_wt), &[], &[], "/stop\n")
        .status
        .success());
    assert!(!in_wt.exists());

    let traversal = tmp.path().join("outside/../repo/escape.redb");
    assert!(
        !run_kg_preview(&pack, Some(&traversal), &[], &[], "/stop\n")
            .status
            .success()
    );

    #[cfg(unix)]
    {
        let link_dir = tmp.path().join("link_to_repo");
        std::os::unix::fs::symlink(&repo_dir, &link_dir).unwrap();
        let via_link = link_dir.join("linked.redb");
        assert!(!run_kg_preview(&pack, Some(&via_link), &[], &[], "/stop\n")
            .status
            .success());
        assert!(!repo_dir.join("linked.redb").exists());
    }
}

#[test]
fn supplemental_direct_kana_matches_romaji_not_os_ime() {
    // Automated parity for direct UTF-8 kana vs romaji. Does NOT certify manual CLI-17,
    // which requires a real OS IME.
    let loaded = load_pack(&synthetic_pack(standard_items()));
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut e_romaji = PreviewEngine::open(loaded.clone(), None).unwrap();
    let mut e_kana = PreviewEngine::open(loaded, None).unwrap();

    let out_r = run_engine(
        &mut e_romaji,
        &clock,
        "\npopa\npapi\n/stop\n",
        PreviewOptions::default(),
    );
    let out_k = run_engine(
        &mut e_kana,
        &clock,
        "\nぽぱ\nぱぴ\n/stop\n",
        PreviewOptions::default(),
    );
    assert!(out_r.contains("LBL_COMPLETE"));
    assert!(out_k.contains("LBL_COMPLETE"));
    assert_eq!(
        e_romaji.last_finalized_evidence(),
        e_kana.last_finalized_evidence()
    );
    let opp = format!("preview:{}:1", e_romaji.loaded().sha256);
    assert_eq!(
        e_romaji.ingestor().seen_kind(&opp, "lp:CANARY_TARGET_P01"),
        Some(ScheduleEvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        e_kana.ingestor().seen_kind(&opp, "lp:CANARY_TARGET_P01"),
        Some(ScheduleEvidenceKind::AssistedOrHint)
    );
}

fn is_orphaned_cluster_continuation(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036F | 0x3099..=0x309A | 0xFE00..=0xFE0F | 0xFF9E..=0xFF9F | 0xE0100..=0xE01EF
    )
}

fn assert_lines_fit_width_without_splits(text: &str, max_cols: usize, label: &str) {
    for (idx, line) in text.lines().enumerate() {
        let width = str_display_width(line);
        assert!(
            width <= max_cols,
            "{label}: line {idx} overflowed {max_cols} cols (width={width}): {line:?}\nfull:\n{text}"
        );
        if let Some(first) = line.chars().next() {
            assert!(
                !is_orphaned_cluster_continuation(first),
                "{label}: line {idx} starts with orphaned combining/voiced mark U+{:04X}: {line:?}",
                first as u32
            );
        }
    }
}

fn wide_wrap_test_pack() -> Value {
    let mut labels = synthetic_labels();
    labels["saved"] =
        json!("LBL_SAVED_TOKEN_ALPHA_BETA_GAMMA_一二三四五六七八九十_か\u{3099}き\u{3099}_ｶﾞﾊﾟ");

    let mut items = standard_items();
    items[0]["explanation"] = json!(
        "SYM_EXP_WIDE_ALPHA_BETA 一二三四五六七八九十 ぱぴぷぺぽ か\u{3099}き\u{3099}は\u{309A} e\u{0301} ｱｲｳｴｵｶﾞｷﾞﾊﾟ SYM_TAIL_END"
    );
    items[0]["example"] =
        json!("SYM_EX_12345678901234567890123456789漢ぱぴぷぺぽか\u{3099}は\u{309A}ｶﾞﾊﾟ一二三四五。");
    items[0]["prompt"] = json!(
        "SYM_PROMPT_MIXED_WRAP_CHECK 一二三四五六七八九十 か\u{3099}き\u{3099}く\u{3099} ｱｲｳｴｵｶﾞﾊﾟ e\u{0301} SYM_PROMPT_SUFFIX"
    );
    items[0]["support"] = json!([
        "SYM_SUP_LONG_ENTRY_ALPHA_BETA 一二三四五六七八九十 ｶﾞｷﾞﾊﾟ か\u{3099}e\u{0301} SYM_SUP_END"
    ]);
    items[0]["hint"] = json!(
        "SYM_HINT_WIDE_LINE_CHECK 一二三四五六七八九十 か\u{3099}は\u{309A} ｶﾞﾊﾟ e\u{0301} SYM_HINT_TAIL"
    );
    items[0]["answer"] = json!(
        "SYM_ANSWER_WIDE_LINE_CHECK 一二三四五六七八九十 ぱぴ ぽぱ か\u{3099} ｶﾞﾊﾟ SYM_ANSWER_TAIL"
    );

    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels,
        "items": items
    })
}

#[test]
fn cli_13_at_40_columns_no_line_overflows_and_no_wide_char_or_grapheme_is_split() {
    let tmp = TempDir::new().unwrap();
    let pack_json = wide_wrap_test_pack();
    let pack = write_pack(tmp.path(), "wide_pack.json", &pack_json);
    let db = tmp.path().join("cli13.redb");

    // Exercise Teach, Practice, empty-Enter menu, long echoed romaji (>40 cols right after `> `),
    // unplaced text, hint, linear kana confirmation, completion, answer reveal, and saved banner
    // under `COLUMNS=40`.
    let script = "\n\n1\npapipupepopapipupepopapipupepopapipupepo\nzuzu\n\n/hint\npopa\n\npapi\n\n/show\n/stop\n";
    let wrapped = run_kg_preview(
        &pack,
        Some(&db),
        &["--linear"],
        &[("COLUMNS", Some("40"))],
        script,
    );
    assert!(
        wrapped.status.success(),
        "COLUMNS=40 run failed: {}",
        String::from_utf8_lossy(&wrapped.stderr)
    );
    assert_no_ansi_or_mode_escapes(&wrapped.stdout);
    assert_no_ansi_or_mode_escapes(&wrapped.stderr);
    let stdout = String::from_utf8(wrapped.stdout).unwrap();
    assert_no_control_or_spinner_chars(&stdout);
    assert_lines_fit_width_without_splits(&stdout, 40, "COLUMNS=40 preview");

    // Every NFD combining mark and half-width voiced mark must stay attached to its base.
    assert!(stdout.contains("か\u{3099}"));
    assert!(stdout.contains("き\u{3099}"));
    assert!(stdout.contains("は\u{309A}"));
    assert!(stdout.contains("e\u{0301}"));
    assert!(stdout.contains("ｶﾞ"));
    assert!(stdout.contains("ﾊﾟ"));
    assert_eq!(
        stdout.matches('\u{3099}').count(),
        stdout.matches("か\u{3099}").count()
            + stdout.matches("き\u{3099}").count()
            + stdout.matches("く\u{3099}").count(),
        "every combining dakuten U+3099 must remain attached to its base kana"
    );
    assert_eq!(
        stdout.matches('\u{309A}').count(),
        stdout.matches("は\u{309A}").count(),
        "every combining handakuten U+309A must remain attached to its base kana"
    );
    assert_eq!(
        stdout.matches('\u{0301}').count(),
        stdout.matches("e\u{0301}").count(),
        "every combining acute U+0301 must remain attached to its base letter"
    );
    assert_eq!(
        stdout.matches('\u{FF9E}').count(),
        stdout.matches("ｶﾞ").count() + stdout.matches("ｷﾞ").count(),
        "every half-width dakuten U+FF9E must remain attached to its base katakana"
    );
    assert_eq!(
        stdout.matches('\u{FF9F}').count(),
        stdout.matches("ﾊﾟ").count(),
        "every half-width handakuten U+FF9F must remain attached to its base katakana"
    );

    // Key lifecycle outputs remain intact and non-truncated.
    assert!(stdout.contains("LBL_COMPLETE"));
    assert!(stdout.contains("SYM_HINT_TAIL"));
    assert!(stdout.contains("SYM_ANSWER_TAIL"));
    assert!(stdout.contains("LBL_SAVED_TOKEN_ALPHA_BETA_GAMMA_"));

    // Unset COLUMNS preserves legacy unwrapped output (>40-col lines stay on one line).
    let unwrapped = run_kg_preview(&pack, None, &["--linear"], &[("COLUMNS", None)], script);
    assert!(unwrapped.status.success());
    let unwrapped_out = String::from_utf8(unwrapped.stdout).unwrap();
    assert!(
        unwrapped_out.lines().any(|l| str_display_width(l) > 40),
        "expected unwrapped output to retain >40-col lines when COLUMNS is unset"
    );

    // Direct boundary tests: wide char, NFD combining, half-width `ｶﾞ`, and IVS kanji
    // sitting at col `max_cols - 1` (odd boundary) must move intact to the next line.
    let prefix39 = "a".repeat(39);
    for (name, cluster) in [
        ("kanji", "漢"),
        ("nfd_dakuten", "か\u{3099}"),
        ("halfwidth_voiced", "ｶﾞ"),
        ("ivs_kanji", "葛\u{E0100}"),
    ] {
        let s = format!("{prefix39}{cluster}");
        let lines = wrap_display_columns(&s, 40);
        assert_eq!(lines.len(), 2, "{name} at col 39 must wrap onto line 2");
        assert_eq!(lines[0], prefix39);
        assert_eq!(lines[1], cluster);
        assert_eq!(str_display_width(&lines[0]), 39);
        assert_eq!(str_display_width(&lines[1]), 2);
    }

    // Exact 40-column fit with NFD and half-width voiced clusters stays on one line.
    let prefix38 = "a".repeat(38);
    for exact in [
        format!("{prefix38}か\u{3099}"),
        format!("{prefix38}ｶﾞ"),
        format!("{prefix38}葛\u{E0100}"),
    ] {
        let lines = wrap_display_columns(&exact, 40);
        assert_eq!(lines, vec![exact.clone()]);
        assert_eq!(str_display_width(&lines[0]), 40);
    }

    // Odd viewport width (39 cols) wraps continuous wide text at 38 cols per line.
    let continuous_jp = "一二三四五六七八九十あいうえおかきくけこさし";
    let odd_lines = wrap_display_columns(continuous_jp, 39);
    assert_eq!(odd_lines.len(), 2);
    assert_eq!(str_display_width(&odd_lines[0]), 38);
    assert_eq!(str_display_width(&odd_lines[1]), 6);
    assert_eq!(odd_lines.concat(), continuous_jp);

    // Environment parser clamps cleanly and ignores invalid/zero values.
    assert_eq!(parse_display_columns(""), None);
    assert_eq!(parse_display_columns("0"), None);
    assert_eq!(parse_display_columns("not-a-number"), None);
    assert_eq!(parse_display_columns("10"), Some(20));
    assert_eq!(parse_display_columns("40"), Some(40));
    assert_eq!(parse_display_columns(" 120 "), Some(120));
}

#[test]
fn cli_14_cursor_column_correct_after_mixed_kana_kanji_halfwidth_and_combining() {
    // Verify cell widths across ASCII, full-width kana/kanji/punctuation, half-width
    // katakana (including `ﾞ`/`ﾟ`), and zero-width combining/variation marks.
    assert_eq!(char_display_width('a'), 1);
    assert_eq!(char_display_width('>'), 1);
    assert_eq!(char_display_width('あ'), 2);
    assert_eq!(char_display_width('ア'), 2);
    assert_eq!(char_display_width('ー'), 2);
    assert_eq!(char_display_width('漢'), 2);
    assert_eq!(char_display_width('。'), 2);
    assert_eq!(char_display_width('　'), 2);
    assert_eq!(char_display_width('／'), 2);
    assert_eq!(char_display_width('０'), 2);
    assert_eq!(char_display_width('ｱ'), 1);
    assert_eq!(char_display_width('ｰ'), 1);
    assert_eq!(char_display_width('ﾞ'), 1);
    assert_eq!(char_display_width('ﾟ'), 1);
    assert_eq!(char_display_width('\u{3099}'), 0);
    assert_eq!(char_display_width('\u{309A}'), 0);
    assert_eq!(char_display_width('\u{0301}'), 0);
    assert_eq!(char_display_width('\u{FE0F}'), 0);
    assert_eq!(char_display_width('\u{E0100}'), 0);

    // Grapheme cluster preservation for NFD dakuten/handakuten, Latin acute, IVS, and `ｶﾞ`.
    assert_eq!(
        grapheme_clusters("か\u{3099}は\u{309A}e\u{0301}ｶﾞﾊﾟ葛\u{E0100}"),
        vec![
            "か\u{3099}",
            "は\u{309A}",
            "e\u{0301}",
            "ｶﾞ",
            "ﾊﾟ",
            "葛\u{E0100}"
        ]
    );

    // NFC and NFD forms occupy identical terminal display widths.
    let nfc = "がぎぐげごぱぴぷぺぽé";
    let nfd = "か\u{3099}き\u{3099}く\u{3099}け\u{3099}こ\u{3099}は\u{309A}ひ\u{309A}ふ\u{309A}へ\u{309A}ほ\u{309A}e\u{0301}";
    assert_eq!(str_display_width(nfc), 21);
    assert_eq!(str_display_width(nfd), 21);
    assert_eq!(
        cursor_position_after("> ", nfc, 40),
        cursor_position_after("> ", nfd, 40)
    );
    assert_eq!(cursor_column_after("> ", nfd, 40), 23);

    // Mixed ASCII + Hiragana + Katakana + Kanji + half-width katakana (`ｱｲｳｴｵ` + `ｶﾞ`)
    // + NFD combining marks (`か\u{3099}`, `e\u{0301}`).
    // Breakdown: `> `(2) + `ab`(2) + `あ`(2) + `ア`(2) + `漢`(2) + `ｱｲｳｴｵ`(5) + `ｶﾞ`(2)
    //          + `か\u{3099}`(2) + `e\u{0301}`(1) = 20 columns.
    let mixed = "abあア漢ｱｲｳｴｵｶﾞか\u{3099}e\u{0301}";
    assert_eq!(str_display_width(mixed), 18);
    for cols in [40, 80, 120] {
        assert_eq!(
            cursor_position_after("> ", mixed, cols),
            CursorPosition { row: 0, col: 20 }
        );
        assert_eq!(cursor_column_after("> ", mixed, cols), 20);
    }

    // Wide / indivisible 2-cell clusters at column 39 of a 40-col viewport wrap onto
    // row 1 starting at column 0 (ending at column 2, NOT naive `(39 + 2) % 40 == 1`).
    let fill37 = "a".repeat(37);
    assert_eq!(
        cursor_position_after("> ", &fill37, 40),
        CursorPosition { row: 0, col: 39 }
    );
    for cluster in ["漢", "あ", "か\u{3099}", "ｶﾞ", "葛\u{E0100}"] {
        let buf = format!("{fill37}{cluster}");
        assert_eq!(
            cursor_position_after("> ", &buf, 40),
            CursorPosition { row: 1, col: 2 },
            "cluster {cluster:?} at col 39 must wrap intact to (row=1, col=2)"
        );
        assert_eq!(cursor_column_after("> ", &buf, 40), 2);
    }

    // Half-width 1-cell kana fills column 39 cleanly to wrap to `(row=1, col=0)`.
    let fill37_hw = format!("{fill37}ｱ");
    assert_eq!(
        cursor_position_after("> ", &fill37_hw, 40),
        CursorPosition { row: 1, col: 0 }
    );

    // Exact 40-col fill with trailing NFD `か\u{3099}` matches NFC `が` at `(row=1, col=0)`.
    let exact_nfd = format!("{}か\u{3099}", "漢".repeat(18));
    let exact_nfc = format!("{}が", "漢".repeat(18));
    assert_eq!(
        cursor_position_after("> ", &exact_nfd, 40),
        CursorPosition { row: 1, col: 0 }
    );
    assert_eq!(
        cursor_position_after("> ", &exact_nfd, 40),
        cursor_position_after("> ", &exact_nfc, 40)
    );

    // Empty input and zero-width-only combining input keep cursor directly after prefix.
    assert_eq!(
        cursor_position_after("> ", "", 40),
        CursorPosition { row: 0, col: 2 }
    );
    assert_eq!(
        cursor_position_after("> ", "\u{0301}\u{3099}", 40),
        CursorPosition { row: 0, col: 2 }
    );

    // Multi-row wrapping across two 40-column boundaries with mixed wide/NFD/half-width text.
    // Row 0: `> `(2) + 37 `'a'`(37) = 39 -> `"漢"` wraps to Row 1 cols 0..2.
    // Row 1: `"漢"`(2) + 37 `'b'`(37) = 39 -> `"ｶﾞ"` wraps to Row 2 cols 0..2, plus `"e\u{0301}"`(1) -> col 3.
    let multi_row = format!("{}漢{}ｶﾞe\u{0301}", "a".repeat(37), "b".repeat(37));
    assert_eq!(
        cursor_position_after("> ", &multi_row, 40),
        CursorPosition { row: 2, col: 3 }
    );
    assert_eq!(cursor_column_after("> ", &multi_row, 40), 3);
}

#[test]
fn cli_16_resizing_40_to_120_cols_preserves_text_being_typed() {
    let loaded = load_pack(&wide_wrap_test_pack());
    let clock = TestClock::new(1_700_000_000_000, 1_000);

    // Live romaji typing (`committed` + `pending_romaji`) + placed slot + hint across
    // 40 -> 80 -> 120 -> 40 transitions must preserve all state byte-for-byte and
    // produce identical grading/evidence to an unresized session.
    let engine = PreviewEngine::open(loaded.clone(), None).unwrap();
    let mut viewport = PreviewViewport::new(engine, PreviewOptions::default(), 40);
    viewport.ensure_started(&clock).unwrap();

    let mut sink = Vec::new();
    // Advance Teach -> Practice, place slot B (`ぽぱ`), and request `/hint`.
    assert!(!viewport.submit_enter(&clock, &mut sink).unwrap());
    for ch in "popa".chars() {
        viewport.push_key(ch);
    }
    assert!(!viewport.submit_enter(&clock, &mut sink).unwrap());
    assert!(!viewport
        .submit_raw_line(&clock, "/hint", &mut sink)
        .unwrap());

    // Begin typing slot A (`ぱぴ`): type `"pap"` leaving `committed="ぱ"` & `pending_romaji="p"`.
    for ch in "pap".chars() {
        viewport.push_key(ch);
    }
    assert_eq!(viewport.input().committed(), "ぱ");
    assert_eq!(viewport.input().pending_romaji(), "p");
    assert_eq!(viewport.input().display_text(), "ぱp");

    let screen_40_initial = viewport.render_screen().unwrap();
    assert_lines_fit_width_without_splits(&screen_40_initial, 40, "initial 40 cols");
    assert!(screen_40_initial.contains("> ぱp"));
    assert!(screen_40_initial.contains("ぽぱ"));
    let rev_before_resize = viewport.engine().session_rev();

    let mut line_counts = Vec::new();
    for width in [80, 120, 40, 120, 40] {
        let rendered = viewport.resize(width).unwrap();
        assert_eq!(viewport.cols(), width);
        assert_lines_fit_width_without_splits(&rendered, width, &format!("resize {width}"));
        assert!(rendered.contains("> ぱp"));
        assert!(rendered.contains("ぽぱ"));
        assert_eq!(viewport.input().committed(), "ぱ");
        assert_eq!(viewport.input().pending_romaji(), "p");
        assert_eq!(viewport.input().display_text(), "ぱp");
        assert_eq!(
            viewport.cursor_position(),
            cursor_position_after("> ", "ぱp", width)
        );
        assert_eq!(viewport.engine().session_rev(), rev_before_resize);
        match viewport.engine().stage_snapshot() {
            PreviewStageSnapshot::Practice {
                item_idx,
                hint_shown,
                view,
                ..
            } => {
                assert_eq!(item_idx, 0);
                assert!(hint_shown);
                assert_eq!(view.placed_fragments, vec!["ぽぱ".to_string()]);
            }
            other => panic!("expected Practice stage after resize to {width}, got {other:?}"),
        }
        line_counts.push((width, rendered.lines().count()));
    }
    // 40-column rendering must wrap into strictly more lines than 120-column rendering.
    let lines_at_120 = line_counts.iter().find(|(w, _)| *w == 120).unwrap().1;
    let lines_at_40 = line_counts.iter().find(|(w, _)| *w == 40).unwrap().1;
    assert!(
        lines_at_40 > lines_at_120,
        "expected 40-col render ({lines_at_40} lines) to wrap more than 120-col ({lines_at_120} lines)"
    );

    // Finish typing `'i'` and submit; compare against unresized reference engine.
    viewport.push_key('i');
    assert_eq!(viewport.input().display_text(), "ぱぴ");
    let mut done_out = Vec::new();
    assert!(!viewport.submit_enter(&clock, &mut done_out).unwrap());
    let done_text = String::from_utf8(done_out).unwrap();
    assert_lines_fit_width_without_splits(&done_text, 40, "post-resize completion");
    assert!(done_text.contains("LBL_COMPLETE"));
    assert!(done_text.contains("ぱぴ ぽぱ。"));

    let mut ref_engine = PreviewEngine::open(loaded.clone(), None).unwrap();
    let ref_clock = TestClock::new(1_700_000_000_000, 1_000);
    let _ = run_engine(
        &mut ref_engine,
        &ref_clock,
        "\npopa\n/hint\npapi\n/stop\n",
        PreviewOptions::default(),
    );
    assert_eq!(
        viewport.engine().last_finalized_evidence(),
        ref_engine.last_finalized_evidence()
    );
    assert!(matches!(
        viewport.engine().stage_snapshot(),
        PreviewStageSnapshot::Resolved {
            status: SessionStatus::Completed,
            completed_sentence: Some(ref s),
            ..
        } if s == "ぱぴ ぽぱ。"
    ));

    // Linear confirmation buffer (`pending_confirm`) survives 40 -> 80 -> 120 -> 40 resize.
    let linear_engine = PreviewEngine::open(loaded.clone(), None).unwrap();
    let mut linear_vp = PreviewViewport::new(
        linear_engine,
        PreviewOptions {
            linear_confirm: true,
        },
        40,
    );
    let linear_clock = TestClock::new(1_700_000_000_000, 1_000);
    linear_vp.ensure_started(&linear_clock).unwrap();
    let mut lin_out = Vec::new();
    assert!(!linear_vp.submit_enter(&linear_clock, &mut lin_out).unwrap());
    assert!(!linear_vp
        .submit_raw_line(&linear_clock, "popa", &mut lin_out)
        .unwrap());
    assert_eq!(linear_vp.pending_confirm(), Some("ぽぱ"));

    for width in [80, 120, 40] {
        let rendered = linear_vp.resize(width).unwrap();
        assert_lines_fit_width_without_splits(&rendered, width, &format!("linear resize {width}"));
        assert_eq!(linear_vp.pending_confirm(), Some("ぽぱ"));
        assert!(rendered.contains("  -> ぽぱ"));
    }
    // Empty Enter confirms `ぽぱ` cleanly after resizes.
    let mut confirm_out = Vec::new();
    assert!(!linear_vp
        .submit_enter(&linear_clock, &mut confirm_out)
        .unwrap());
    assert_eq!(linear_vp.pending_confirm(), None);
    let confirm_text = String::from_utf8(confirm_out).unwrap();
    assert_lines_fit_width_without_splits(&confirm_text, 40, "post-resize linear confirm");
    assert!(confirm_text.contains("LBL_PLACED"));
    assert!(confirm_text.contains("ぽぱ"));

    // OS IME preedit text survives 40 -> 120 -> 40 resize intact and blocks Enter while composing.
    let ime_engine = PreviewEngine::open(loaded, None).unwrap();
    let mut ime_vp = PreviewViewport::new(ime_engine, PreviewOptions::default(), 40);
    let ime_clock = TestClock::new(1_700_000_000_000, 1_000);
    ime_vp.ensure_started(&ime_clock).unwrap();
    let mut ime_out = Vec::new();
    assert!(!ime_vp.submit_enter(&ime_clock, &mut ime_out).unwrap());
    ime_vp.composition_start();
    ime_vp.composition_update("か\u{3099}漢ｱｶﾞ");
    for width in [120, 40, 80, 40] {
        let rendered = ime_vp.resize(width).unwrap();
        assert_lines_fit_width_without_splits(&rendered, width, &format!("ime resize {width}"));
        assert!(ime_vp.input().is_composing());
        assert_eq!(ime_vp.input().ime_preedit(), "が漢ｱｶﾞ");
    }
    // Enter during active IME composition must not submit or clear preedit.
    assert!(!ime_vp.submit_enter(&ime_clock, &mut ime_out).unwrap());
    assert!(ime_vp.input().is_composing());
    assert_eq!(ime_vp.input().ime_preedit(), "が漢ｱｶﾞ");
    ime_vp.composition_end("ぽぱ");
    assert!(!ime_vp.input().is_composing());
    assert!(!ime_vp.submit_enter(&ime_clock, &mut ime_out).unwrap());
    match ime_vp.engine().stage_snapshot() {
        PreviewStageSnapshot::Practice { view, .. } => {
            assert_eq!(view.placed_fragments, vec!["ぽぱ".to_string()]);
        }
        other => panic!("expected Practice after IME commit, got {other:?}"),
    }
}

fn assert_every_linear_line_starts_with_role(text: &str, context: &str) {
    let mut non_empty_count = 0usize;
    for (idx, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        non_empty_count += 1;
        assert!(
            LINEAR_ROLE_PREFIXES.iter().any(|p| line.starts_with(p)),
            "{context}: line {idx} missing Opus CLI-07 role prefix ({LINEAR_ROLE_PREFIXES:?}): {line:?}\nfull output:\n{text}"
        );
    }
    assert!(
        non_empty_count > 0,
        "{context}: expected non-empty linear output"
    );
}

#[test]
fn cli_07_every_linear_line_starts_with_its_role() {
    let tmp = TempDir::new().unwrap();
    let pack_val = synthetic_pack(standard_items());
    let pack = write_pack(tmp.path(), "linear_roles.json", &pack_val);

    // Exercise every stage & interaction path across both `--linear` and `KG_UI=linear`:
    // banner, Teach (+ non-Enter feedback), Practice (required register), menu open/invalid/resume,
    // control char rejection, unconverted ASCII, romaji echo + discard, register mismatch,
    // lone particle + /valid cue, placement, duplicate, /hint, completion, Resolved menu + /show,
    // item 2 (free register: `Register: your choice.`), /valid abstain, OfferOptional + menu +
    // optional practice, and /stop with --state-db (Saved).
    let script = concat!(
        "ignored\n",
        "\n",
        "\n",
        "9\n",
        "1\n",
        "bad\x07\n",
        "k\n",
        "zuzu\n",
        "pupe\n",
        "\n",
        "wo\n",
        "\n",
        "popa\n",
        "\n",
        "popa\n",
        "\n",
        "/hint\n",
        "papi\n",
        "\n",
        "\n",
        "2\n",
        "/next\n",
        "\n",
        "/valid\n",
        "/next\n",
        "\n",
        "2\n",
        "/stop\n",
    );

    for (mode_name, args, envs, db_name) in [
        ("flag --linear", vec!["--linear"], vec![], "flag.redb"),
        (
            "env KG_UI=linear",
            vec![],
            vec![("KG_UI", Some("linear"))],
            "env.redb",
        ),
    ] {
        let db = tmp.path().join(db_name);
        let out = run_kg_preview(&pack, Some(&db), &args, &envs, script);
        assert!(
            out.status.success(),
            "{mode_name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_no_ansi_or_mode_escapes(&out.stdout);
        assert_no_ansi_or_mode_escapes(&out.stderr);
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_no_control_or_spinner_chars(&stdout);
        assert_every_linear_line_starts_with_role(&stdout, mode_name);

        // Verify all 5 verbatim Opus role prefixes are actually exercised.
        for prefix in LINEAR_ROLE_PREFIXES {
            assert!(
                stdout.lines().any(|l| l.starts_with(prefix)),
                "{mode_name}: expected at least one line starting with {prefix:?}:\n{stdout}"
            );
        }
        assert!(stdout.contains("Prompt: PROMPT_P01"));
        assert!(stdout.contains("Register: polite, required."));
        assert!(stdout.contains("Register: your choice."));
        assert!(stdout.contains("So far: LBL_SO_FAR: ___ぽぱ"));
        assert!(stdout.contains("Result: LBL_PLACED"));
        assert!(stdout.contains("Result: LBL_HINT: CANARY_HINT_P01"));
        assert!(stdout.contains("Result: LBL_ANSWER: CANARY_ANSWER_P01"));
        assert!(stdout.contains("Result: LBL_SAVED"));
    }

    // Real-Opus `labels.so_far == "So far"` avoids duplicating `"So far: So far:"`.
    let mut opus_so_far_pack = synthetic_pack(standard_items());
    opus_so_far_pack["labels"]["so_far"] = json!("So far");
    let loaded_opus = load_pack(&opus_so_far_pack);
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut engine = PreviewEngine::open(loaded_opus, None).unwrap();
    let opus_out = run_engine(
        &mut engine,
        &clock,
        "\npopa\n\n/stop\n",
        PreviewOptions {
            linear_confirm: true,
        },
    );
    assert_every_linear_line_starts_with_role(&opus_out, "opus so_far dedup");
    assert!(opus_out.contains("So far: ___ぽぱ"));
    assert!(!opus_out.contains("So far: So far:"));

    // PreferredAllowAlternate emits `Register: your choice.` and never leaks target LP IDs.
    let mut pref_items = standard_items();
    pref_items[0]["lattice"]["register_policy"] = json!({
        "kind": "preferred_allow_alternate",
        "preferred": "polite",
        "allowed_alternates": ["plain"],
        "preferred_target_lps": ["lp:CANARY_PREF_SECRET_LP"]
    });
    let mut pref_engine =
        PreviewEngine::open(load_pack(&synthetic_pack(pref_items)), None).unwrap();
    let pref_out = run_engine(
        &mut pref_engine,
        &clock,
        "\n/stop\n",
        PreviewOptions {
            linear_confirm: true,
        },
    );
    assert_every_linear_line_starts_with_role(&pref_out, "preferred register policy");
    assert!(pref_out.contains("Register: your choice."));
    assert!(!pref_out.contains("CANARY_PREF_SECRET_LP"));

    // PreviewViewport in linear mode also emits role-prefixed lines across screen & actions.
    let vp_engine = PreviewEngine::open(load_pack(&pack_val), None).unwrap();
    let mut vp = PreviewViewport::new(
        vp_engine,
        PreviewOptions {
            linear_confirm: true,
        },
        120,
    );
    vp.ensure_started(&clock).unwrap();
    let mut sink = Vec::new();
    assert!(!vp.submit_enter(&clock, &mut sink).unwrap());
    assert!(!vp.submit_raw_line(&clock, "popa", &mut sink).unwrap());
    let screen = vp.render_screen().unwrap();
    assert_every_linear_line_starts_with_role(&screen, "PreviewViewport linear render_screen");
    assert!(screen.contains("Register: polite, required."));
    assert!(screen.contains("Answer: "));
    assert_every_linear_line_starts_with_role(
        &String::from_utf8(sink).unwrap(),
        "PreviewViewport linear submit_raw_line",
    );

    // Non-linear default mode preserves legacy non-prefixed output.
    let mut non_linear = PreviewEngine::open(load_pack(&pack_val), None).unwrap();
    let non_linear_out = run_engine(
        &mut non_linear,
        &clock,
        "\npopa\n/stop\n",
        PreviewOptions::default(),
    );
    assert!(!non_linear_out.contains("Prompt: "));
    assert!(!non_linear_out.contains("Register: "));
    assert!(!non_linear_out.contains("Result: "));
    assert!(!non_linear_out.contains("Answer: "));
}

struct PanickingScriptReader {
    lines: Vec<String>,
    idx: usize,
}

impl Read for PanickingScriptReader {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

impl BufRead for PanickingScriptReader {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        Ok(&[])
    }

    fn consume(&mut self, _amt: usize) {}

    fn read_line(&mut self, buf: &mut String) -> std::io::Result<usize> {
        if let Some(line) = self.lines.get(self.idx) {
            self.idx += 1;
            buf.push_str(line);
            return Ok(line.len());
        }
        panic!("simulated preview loop panic for CLI-23 recovery test");
    }
}

#[test]
fn cli_23_safe_rust_panic_restore_guard_and_linear_escape_free_recovery() {
    install_terminal_restore_panic_hook();

    // 1. Policy checks: `--linear` and non-TTY stdout always disable ANSI restoration.
    assert!(!TerminalRestoreConfig::from_env(
        PreviewOptions {
            linear_confirm: true,
        },
        true
    )
    .allows_ansi_restore());
    assert!(
        !TerminalRestoreConfig::from_env(PreviewOptions::default(), false).allows_ansi_restore()
    );

    // 2. Interactive ANSI mode: monochrome normal exit emits 0 bytes; active ANSI or panic
    //    emits `\x1b[0m\x1b[?25h` cleanly and idempotently.
    let interactive_cfg = TerminalRestoreConfig {
        linear: false,
        no_color: false,
        interactive_ansi: true,
    };
    assert!(interactive_cfg.allows_ansi_restore());

    let mut clean_buf = Vec::new();
    {
        let mut guard = TerminalRestoreGuard::new(&mut clean_buf, interactive_cfg);
        guard.writer_mut().write_all(b"plain\n").unwrap();
    }
    assert_eq!(clean_buf, b"plain\n");
    assert_no_ansi_or_mode_escapes(&clean_buf);

    let mut dirty_buf = Vec::new();
    {
        let mut guard = TerminalRestoreGuard::new(&mut dirty_buf, interactive_cfg);
        guard.mark_ansi_active();
        guard.writer_mut().write_all(b"styled").unwrap();
        guard.restore_now();
    }
    assert_eq!(
        dirty_buf,
        format!("styled{TERMINAL_RESTORE_SEQUENCE}").as_bytes()
    );
    assert!(
        String::from_utf8(dirty_buf.clone())
            .unwrap()
            .contains("\x1b[0m"),
        "expected SGR reset \\x1b[0m on interactive restore"
    );

    let mut panic_interactive_buf = Vec::new();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = TerminalRestoreGuard::new(&mut panic_interactive_buf, interactive_cfg);
        guard.writer_mut().write_all(b"mid-frame").unwrap();
        panic!("simulated interactive panic");
    }));
    assert!(res.is_err());
    assert_eq!(
        panic_interactive_buf,
        format!("mid-frame{TERMINAL_RESTORE_SEQUENCE}").as_bytes()
    );

    // 3. Linear and NO_COLOR modes NEVER emit ANSI escapes on normal drop or panic unwind,
    //    even if `interactive_ansi` was set and `mark_ansi_active()` was called (CLI-06, CLI-10).
    for (name, cfg) in [
        (
            "linear",
            TerminalRestoreConfig {
                linear: true,
                no_color: false,
                interactive_ansi: true,
            },
        ),
        (
            "no_color",
            TerminalRestoreConfig {
                linear: false,
                no_color: true,
                interactive_ansi: true,
            },
        ),
    ] {
        assert!(!cfg.allows_ansi_restore(), "{name} must disallow ANSI");
        let mut buf = Vec::new();
        let panic_res = catch_unwind(AssertUnwindSafe(|| {
            let mut guard = TerminalRestoreGuard::new(&mut buf, cfg);
            guard.mark_ansi_active();
            guard.writer_mut().write_all(b"Prompt: test\n").unwrap();
            panic!("simulated {name} panic");
        }));
        assert!(panic_res.is_err());
        assert_eq!(buf, b"Prompt: test\n");
        assert_no_ansi_or_mode_escapes(&buf);
    }

    // 4. Process-wide stdout guard counter tracks interactive guards cleanly and stays 0
    //    under linear/NO_COLOR (including across panics).
    let base_count = active_ansi_restore_guard_count();
    {
        let guard = TerminalRestoreGuard::for_stdout(interactive_cfg);
        assert_eq!(active_ansi_restore_guard_count(), base_count + 1);
        drop(guard);
    }
    assert_eq!(active_ansi_restore_guard_count(), base_count);

    let linear_stdout_panic = catch_unwind(AssertUnwindSafe(|| {
        let _guard = TerminalRestoreGuard::for_stdout(TerminalRestoreConfig {
            linear: true,
            no_color: false,
            interactive_ansi: true,
        });
        assert_eq!(active_ansi_restore_guard_count(), base_count);
        panic!("simulated linear stdout panic");
    }));
    assert!(linear_stdout_panic.is_err());
    assert_eq!(active_ansi_restore_guard_count(), base_count);

    // 5. End-to-end linear PreviewEngine panic mid-session: clean unwind, zero ANSI leaks,
    //    valid role-prefixed linear lines before panic, and persisted redb state resumes intact.
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("panic_recovery.redb");
    let loaded = load_pack(&synthetic_pack(standard_items()));
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let mut captured_out = Vec::new();

    let loop_panic = catch_unwind(AssertUnwindSafe(|| {
        let store = RedbEventStore::open(&db_path).unwrap();
        let mut engine = PreviewEngine::open(loaded.clone(), Some(Box::new(store))).unwrap();
        let mut reader = PanickingScriptReader {
            lines: vec!["\n".to_owned(), "popa\n".to_owned(), "\n".to_owned()],
            idx: 0,
        };
        let _ = engine.run_loop_with_options(
            &clock,
            &mut reader,
            &mut captured_out,
            PreviewOptions {
                linear_confirm: true,
            },
        );
    }));
    assert!(loop_panic.is_err(), "expected simulated reader panic");
    assert_no_ansi_or_mode_escapes(&captured_out);
    let partial_text = String::from_utf8(captured_out).unwrap();
    assert_no_control_or_spinner_chars(&partial_text);
    assert_every_linear_line_starts_with_role(&partial_text, "linear mid-session panic");
    assert!(partial_text.contains("So far: LBL_SO_FAR: ___ぽぱ"));

    // Persisted store survived the panic cleanly and resumes at item 0 with `ぽぱ` placed.
    let reopened_store = RedbEventStore::open(&db_path).unwrap();
    let mut resumed = PreviewEngine::open(loaded, Some(Box::new(reopened_store))).unwrap();
    match resumed.stage_snapshot() {
        PreviewStageSnapshot::Practice { item_idx, view, .. } => {
            assert_eq!(item_idx, 0);
            assert_eq!(view.placed_fragments, vec!["ぽぱ".to_string()]);
        }
        other => panic!("expected Practice resume after panic, got {other:?}"),
    }
    let resumed_out = run_engine(
        &mut resumed,
        &clock,
        "papi\n\n/stop\n",
        PreviewOptions {
            linear_confirm: true,
        },
    );
    assert_no_ansi_or_mode_escapes(resumed_out.as_bytes());
    assert_every_linear_line_starts_with_role(&resumed_out, "post-panic linear resume");
    assert!(resumed_out.contains("Result: LBL_COMPLETE"));
    assert!(resumed_out.contains("Result: LBL_SAVED"));
}
