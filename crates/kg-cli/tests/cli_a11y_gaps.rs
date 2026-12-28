#![forbid(unsafe_code)]
//! Focused Row 9 CLI hardening tests for `CLI-03`, `CLI-16`, and `CLI-23` gaps
//! surfaced by `gate-inv-refresh-g9` (`CP-01`).
//!
//! Uses strictly synthetic labels and non-lexical kana syllables (`rubric_points: 0`)
//! with zero `unsafe` code and zero new crate dependencies.

use std::cell::Cell;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use kg_cli::preview::{
    install_terminal_restore_panic_hook, is_interrupt_or_eof_line, load_and_validate_pack,
    parse_and_validate_pack_bytes, parse_stty_size_columns, str_display_width, LoadedPack,
    PreviewClock, PreviewEngine, PreviewOptions, PreviewStageSnapshot, ShutdownSignal,
    TerminalRestoreConfig, TerminalRestoreGuard, TERMINAL_RESTORE_SEQUENCE,
};
use kg_store::RedbEventStore;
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
}

impl PreviewClock for TestClock {
    fn now_ms(&self) -> i64 {
        let cur = self.now_ms.get();
        self.now_ms.set(cur + self.step_ms);
        cur
    }
}

fn synthetic_pack() -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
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
        },
        "items": [
            {
                "id": "GAP_P01",
                "target_lp": "lp:GAP_TARGET_P01",
                "explanation": "EXP_ALPHA_BETA_GAMMA_DELTA_EPSILON_ZETA_ETA_THETA_IOTA_KAPPA_LAMBDA_MU",
                "example": "EX_P01",
                "prompt": "PROMPT_ONE_TWO_THREE_FOUR_FIVE_SIX_SEVEN_EIGHT_NINE_TEN_ELEVEN_TWELVE",
                "support": ["SUP_P01"],
                "hint": "HINT_ONE_TWO_THREE_FOUR_FIVE_SIX_SEVEN_EIGHT_NINE_TEN_ELEVEN_TWELVE",
                "answer": "CANARY_ANS_GAP_P01",
                "lattice": {
                    "lattice_id": "sym:GAP_LAT_P01",
                    "is_symbolic_fixture": true,
                    "register_policy": {"kind": "any"},
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "GAP_SLOT_A",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "GAP_REAL_A",
                                    "accepted_surfaces": ["ぱぴ"],
                                    "canonical_display": "ぱぴ",
                                    "probed_lps": ["lp:GAP_A"]
                                }
                            ]
                        },
                        {
                            "id": "GAP_SLOT_B",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "GAP_REAL_B",
                                    "accepted_surfaces": ["ぽぱ"],
                                    "canonical_display": "ぽぱ",
                                    "probed_lps": ["lp:GAP_TARGET_P01"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ]
    })
}

fn load_pack(val: &Value) -> LoadedPack {
    let bytes = serde_json::to_vec(val).expect("serialize pack");
    parse_and_validate_pack_bytes(&bytes).expect("validate pack")
}

fn write_pack(dir: &Path, val: &Value) -> PathBuf {
    let path = dir.join("gap_pack.json");
    std::fs::write(&path, serde_json::to_vec_pretty(val).expect("json")).expect("write pack");
    path
}

fn assert_no_escapes(bytes: &[u8], ctx: &str) {
    assert!(
        !bytes.contains(&0x1B),
        "{ctx}: unexpected ESC byte in output:\n{}",
        String::from_utf8_lossy(bytes)
    );
    assert!(
        !bytes.windows(2).any(|w| w == [0xC2, 0x9B]),
        "{ctx}: unexpected C1 CSI byte in output:\n{}",
        String::from_utf8_lossy(bytes)
    );
}

#[test]
fn cli_03_inband_ctrl_c_and_empty_ctrl_d_save_and_exit_every_state() {
    assert!(is_interrupt_or_eof_line("\x03"));
    assert!(is_interrupt_or_eof_line("partial\x03"));
    assert!(is_interrupt_or_eof_line("\x04"));
    assert!(is_interrupt_or_eof_line("\x04\x04"));
    assert!(!is_interrupt_or_eof_line(""));
    assert!(!is_interrupt_or_eof_line("partial\x04"));
    assert!(!is_interrupt_or_eof_line("\x04partial"));

    let tmp = TempDir::new().expect("tempdir");
    let pack = write_pack(tmp.path(), &synthetic_pack());
    let states = [
        ("teach", ""),
        ("practice", "\n"),
        ("practice_after_hint", "\n/hint\n"),
        ("practice_menu", "\n\n"),
        ("practice_pending_confirm", "\npap\npopa\n"),
        ("practice_after_unplaced", "\nzuzu\n\n"),
        ("resolved", "\npapi\n\npopa\n\n"),
        ("resolved_menu", "\npapi\n\npopa\n\n\n"),
        ("offer_optional", "\npapi\n\npopa\n\n/next\n"),
        ("offer_optional_menu", "\npapi\n\npopa\n\n/next\n\n"),
    ];

    for (label, prefix) in states {
        for (term_name, term) in [
            ("etx_ctrl_c", "\x03\n"),
            ("etx_mid_draft", "zuzu\x03\n"),
            ("eot_ctrl_d", "\x04\n"),
        ] {
            let db = tmp.path().join(format!("{label}_{term_name}.redb"));
            let mut child = Command::new(kg_bin())
                .args(["play", "--preview"])
                .arg(&pack)
                .args(["--linear", "--color=never", "--state-db"])
                .arg(&db)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn kg");
            {
                let stdin = child.stdin.as_mut().expect("stdin");
                stdin
                    .write_all(format!("{prefix}{term}").as_bytes())
                    .expect("write stdin");
            }
            let out = child.wait_with_output().expect("wait kg");
            assert!(
                out.status.success(),
                "{label}/{term_name} exited non-zero: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_no_escapes(&out.stdout, &format!("{label}/{term_name} stdout"));
            assert!(
                !out.stdout.contains(&0x03) && !out.stdout.contains(&0x04),
                "{label}/{term_name} echoed raw control byte"
            );
            let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
            assert!(
                stdout.contains("Result: LBL_SAVED"),
                "{label}/{term_name} missing saved line:\n{stdout}"
            );
            if label == "practice" && term_name == "etx_mid_draft" {
                assert!(
                    !stdout.contains("LBL_NOT_PLACED"),
                    "draft interrupted by Ctrl-C must not be graded:\n{stdout}"
                );
            }
        }
    }

    // Non-empty line containing Ctrl-D must not exit; follow-up `/stop` saves and exits.
    let db = tmp.path().join("nonempty_eot.redb");
    let mut child = Command::new(kg_bin())
        .args(["play", "--preview"])
        .arg(&pack)
        .args(["--state-db"])
        .arg(&db)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg");
    {
        child
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(b"\npopa\x04\npopa\n/stop\n")
            .expect("write");
    }
    let out = child.wait_with_output().expect("wait");
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    assert!(stdout.contains("LBL_NOT_PLACED"));
    assert!(stdout.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(stdout.contains("LBL_SAVED"));

    // Symbolic interactive loop also exits cleanly on Ctrl-C / empty Ctrl-D bytes.
    for term in [
        b"\x03\n".as_slice(),
        b"draft\x03\n".as_slice(),
        b"\x04\n".as_slice(),
    ] {
        let mut child = Command::new(kg_bin())
            .args(["play", "--seed", "0", "--color=never"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn symbolic kg");
        child
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(term)
            .expect("write");
        let out = child.wait_with_output().expect("wait");
        assert!(out.status.success());
        assert_no_escapes(&out.stdout, "symbolic stdout");
    }
}

enum ScriptStep {
    Line(&'static str),
    SpuriousEintr,
    SignalAndEintr,
    SignalBeforeNext,
}

struct InterruptingReader {
    steps: Vec<ScriptStep>,
    idx: usize,
    signal: ShutdownSignal,
}

impl Read for InterruptingReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Ok(0)
    }
}

impl BufRead for InterruptingReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        Ok(&[])
    }

    fn consume(&mut self, _amt: usize) {}

    fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
        let Some(step) = self.steps.get(self.idx) else {
            return Ok(0);
        };
        self.idx += 1;
        match step {
            ScriptStep::Line(s) => {
                buf.push_str(s);
                Ok(s.len())
            }
            ScriptStep::SpuriousEintr => Err(io::Error::from(io::ErrorKind::Interrupted)),
            ScriptStep::SignalAndEintr => {
                self.signal.request();
                Err(io::Error::from(io::ErrorKind::Interrupted))
            }
            ScriptStep::SignalBeforeNext => {
                self.signal.request();
                Ok(0)
            }
        }
    }
}

#[test]
fn cli_03_shutdown_signal_and_eintr_save_cleanly_while_ignoring_spurious_eintr() {
    let loaded = load_pack(&synthetic_pack());
    let clock = TestClock::new(1_700_000_000_000, 1_000);
    let signal = ShutdownSignal::new();
    let store = RedbEventStore::in_memory().expect("store");
    let mut engine = PreviewEngine::open(loaded, Some(Box::new(store))).expect("engine");
    let mut reader = InterruptingReader {
        steps: vec![
            ScriptStep::Line("\n"),
            ScriptStep::SpuriousEintr,
            ScriptStep::Line("popa\n"),
            ScriptStep::SignalAndEintr,
            ScriptStep::Line("papi\n"),
        ],
        idx: 0,
        signal: signal.clone(),
    };
    let mut out = Vec::new();
    engine
        .run_loop_with_signal(
            &clock,
            &mut reader,
            &mut out,
            PreviewOptions {
                linear_confirm: true,
            },
            &signal,
        )
        .expect("clean exit on signaled EINTR");
    assert!(signal.is_requested());
    assert_no_escapes(&out, "signaled linear exit");
    let text = String::from_utf8(out).expect("utf8");
    assert!(
        text.contains("  -> ぽぱ"),
        "spurious EINTR must not exit:\n{text}"
    );
    assert!(
        text.contains("Result: LBL_SAVED"),
        "missing saved banner:\n{text}"
    );
    assert!(
        !text.contains("LBL_COMPLETE"),
        "lines after signaled EINTR must not run:\n{text}"
    );
    // open_teach + begin_practice persisted; unconfirmed `ぽぱ` draft is not persisted.
    assert_eq!(engine.persisted_event_count().expect("count"), 2);

    // Pre-requested signal exits immediately without consuming buffered input.
    let loaded2 = load_pack(&synthetic_pack());
    let signal2 = ShutdownSignal::new();
    signal2.request();
    let store2 = RedbEventStore::in_memory().expect("store2");
    let mut engine2 = PreviewEngine::open(loaded2, Some(Box::new(store2))).expect("engine2");
    let mut reader2 = InterruptingReader {
        steps: vec![ScriptStep::SignalBeforeNext],
        idx: 0,
        signal: signal2.clone(),
    };
    let mut out2 = Vec::new();
    engine2
        .run_loop_with_signal(
            &clock,
            &mut reader2,
            &mut out2,
            PreviewOptions::default(),
            &signal2,
        )
        .expect("clean immediate exit");
    assert!(String::from_utf8(out2).expect("utf8").contains("LBL_SAVED"));
    assert_eq!(engine2.persisted_event_count().expect("count"), 1);
}

#[test]
fn cli_23_color_never_disables_ansi_restore_even_on_tty() {
    let cfg = TerminalRestoreConfig::from_env_with_color(PreviewOptions::default(), true, true);
    assert!(cfg.no_color);
    assert!(!cfg.interactive_ansi);
    assert!(!cfg.allows_ansi_restore());
}

#[test]
fn cli_16_parse_stty_size_columns_validates_and_clamps() {
    assert_eq!(parse_stty_size_columns("24 80\n"), Some(80));
    assert_eq!(parse_stty_size_columns("40 40"), Some(40));
    assert_eq!(parse_stty_size_columns("10 12\n"), Some(20));
    assert_eq!(parse_stty_size_columns("24 0\n"), None);
    assert_eq!(parse_stty_size_columns("24\n"), None);
    assert_eq!(parse_stty_size_columns("24 80 extra\n"), None);
    assert_eq!(parse_stty_size_columns("bad 80\n"), None);
    assert_eq!(parse_stty_size_columns(""), None);
}

#[cfg(unix)]
#[test]
fn cli_03_16_23_real_pty_termios_preservation_and_sigwinch_resize() {
    let tmp = TempDir::new().expect("tempdir");
    let pack = write_pack(tmp.path(), &synthetic_pack());
    let script_path = tmp.path().join("pty_probe.py");
    let script = r#"
import fcntl
import json
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time

kg_bin, pack, tmp_dir = sys.argv[1], sys.argv[2], sys.argv[3]

def set_winsize(fd, rows, cols):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

def read_until(fd, buf, needle, start=0, timeout=15.0):
    deadline = time.monotonic() + timeout
    while buf.find(needle, start) == -1:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(
                f"timed out waiting for {needle!r} from offset {start}; got {bytes(buf)!r}"
            )
        r, _, _ = select.select([fd], [], [], rem)
        if not r:
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
    return buf.find(needle, start) + len(needle)

def drain(fd, timeout=2.0):
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rem = max(0.02, deadline - time.monotonic())
        r, _, _ = select.select([fd], [], [], min(rem, 0.2))
        if not r:
            break
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)

def spawn_pty(db_path, extra_args, cols=40):
    master, slave = pty.openpty()
    set_winsize(master, 24, cols)
    before = termios.tcgetattr(slave)
    env = {k: v for k, v in os.environ.items() if k not in ("COLUMNS", "NO_COLOR", "KG_UI")}
    env["TERM"] = "xterm-256color"

    def preexec():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(
        [kg_bin, "play", "--preview", pack, "--state-db", db_path, *extra_args],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
        preexec_fn=preexec,
    )
    return master, slave, before, proc

results = {}

# 1. Exit / Ctrl-D / Ctrl-C (SIGINT) / SIGTERM / SIGKILL preserve termios & emit zero ESC.
for case in ("stop", "ctrl_d", "sigint_ctrl_c", "sigterm", "sigkill", "color_never"):
    db = os.path.join(tmp_dir, f"{case}.redb")
    args = ["--linear", "--color=never"] if case == "color_never" else ["--linear"]
    master, slave, before, proc = spawn_pty(db, args, cols=80)
    try:
        buf = bytearray()
        pos = read_until(master, buf, b"Answer: ", 0)
        os.write(master, b"\n")
        pos = read_until(master, buf, b"PROMPT_ONE_TWO", pos)
        pos = read_until(master, buf, b"Answer: ", pos)
        os.write(master, b"popa\n")
        pos = read_until(master, buf, b"Answer: ", pos)
        os.write(master, b"\n")
        pos = read_until(master, buf, b"LBL_PLACED", pos)
        pos = read_until(master, buf, b"Answer: ", pos)
        if case in ("stop", "color_never"):
            os.write(master, b"/stop\n")
        elif case == "ctrl_d":
            os.write(master, b"\x04")
        elif case == "sigint_ctrl_c":
            os.write(master, b"\x03")
        elif case == "sigterm":
            os.kill(proc.pid, signal.SIGTERM)
        elif case == "sigkill":
            os.kill(proc.pid, signal.SIGKILL)
        rc = proc.wait(timeout=15)
        buf.extend(drain(master))
        out = bytes(buf)
        after = termios.tcgetattr(slave)
        results[case] = {
            "rc": rc,
            "termios_equal": before == after,
            "has_esc": (0x1B in out) or (b"\xc2\x9b" in out),
            "has_saved": b"LBL_SAVED" in out,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)
        os.close(master)
        os.close(slave)

# 1b. Multi-state real-PTY SIGINT (\x03) and SIGTERM across teach, practice, hint, menu, resolved, offer_optional.
multi_state_results = {}
for state_name in ("teach", "practice", "practice_after_hint", "practice_menu", "resolved", "offer_optional"):
    for sig_name in ("sigint_ctrl_c", "sigterm"):
        key = f"{state_name}_{sig_name}"
        db = os.path.join(tmp_dir, f"ms_{key}.redb")
        master, slave, before, proc = spawn_pty(db, ["--linear", "--color=never"], cols=80)
        try:
            buf = bytearray()
            pos = read_until(master, buf, b"Answer: ", 0)
            if state_name in ("practice", "practice_after_hint", "practice_menu", "resolved", "offer_optional"):
                os.write(master, b"\n")
                pos = read_until(master, buf, b"PROMPT_ONE_TWO", pos)
                pos = read_until(master, buf, b"Answer: ", pos)
            if state_name == "practice_after_hint":
                os.write(master, b"/hint\n")
                pos = read_until(master, buf, b"HINT_ONE_TWO", pos)
                pos = read_until(master, buf, b"Answer: ", pos)
            elif state_name == "practice_menu":
                os.write(master, b"\n")
                pos = read_until(master, buf, b"/stop", pos)
                pos = read_until(master, buf, b"Answer: ", pos)
            elif state_name in ("resolved", "offer_optional"):
                os.write(master, b"papi\n")
                pos = read_until(master, buf, b"Answer: ", pos)
                os.write(master, b"\n")
                pos = read_until(master, buf, b"LBL_PLACED", pos)
                pos = read_until(master, buf, b"Answer: ", pos)
                os.write(master, b"popa\n")
                pos = read_until(master, buf, b"Answer: ", pos)
                os.write(master, b"\n")
                pos = read_until(master, buf, b"LBL_COMPLETE", pos)
                pos = read_until(master, buf, b"Answer: ", pos)
                if state_name == "offer_optional":
                    os.write(master, b"/next\n")
                    pos = read_until(master, buf, b"LBL_AGAIN", pos)
                    pos = read_until(master, buf, b"Answer: ", pos)
            if sig_name == "sigint_ctrl_c":
                os.write(master, b"\x03")
            else:
                os.kill(proc.pid, signal.SIGTERM)
            rc = proc.wait(timeout=15)
            buf.extend(drain(master))
            out = bytes(buf)
            after = termios.tcgetattr(slave)
            multi_state_results[key] = {
                "rc": rc,
                "termios_equal": before == after,
                "has_esc": (0x1B in out) or (b"\xc2\x9b" in out),
                "has_saved": b"LBL_SAVED" in out,
            }
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)
            os.close(master)
            os.close(slave)
results["multi_state"] = multi_state_results

# 1c. Default TTY color mode (--color=auto, without --linear/--color=never) across /stop, Ctrl-D, SIGINT, SIGTERM,
#     plus symbolic `kg play --seed 0` SIGINT/SIGTERM in a real PTY.
auto_color_results = {}
for case in ("stop", "ctrl_d", "sigint_ctrl_c", "sigterm"):
    db = os.path.join(tmp_dir, f"auto_{case}.redb")
    master, slave, before, proc = spawn_pty(db, [], cols=80)
    try:
        buf = bytearray()
        pos = read_until(master, buf, b"> ", 0)
        os.write(master, b"\n")
        pos = read_until(master, buf, b"PROMPT_ONE_TWO", pos)
        pos = read_until(master, buf, b"> ", pos)
        os.write(master, b"popa\n")
        pos = read_until(master, buf, b"LBL_PLACED", pos)
        pos = read_until(master, buf, b"> ", pos)
        if case == "stop":
            os.write(master, b"/stop\n")
        elif case == "ctrl_d":
            os.write(master, b"\x04")
        elif case == "sigint_ctrl_c":
            os.write(master, b"\x03")
        elif case == "sigterm":
            os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=15)
        buf.extend(drain(master))
        out = bytes(buf)
        after = termios.tcgetattr(slave)
        auto_color_results[case] = {
            "rc": rc,
            "termios_equal": before == after,
            "has_esc": (0x1B in out) or (b"\xc2\x9b" in out),
            "has_saved": b"LBL_SAVED" in out,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)
        os.close(master)
        os.close(slave)
results["auto_color"] = auto_color_results

symbolic_results = {}
for sig_name in ("sigint_ctrl_c", "sigterm"):
    master, slave = pty.openpty()
    set_winsize(master, 24, 80)
    before = termios.tcgetattr(slave)
    env = {k: v for k, v in os.environ.items() if k not in ("COLUMNS", "NO_COLOR", "KG_UI")}
    env["TERM"] = "xterm-256color"
    def preexec_sym():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
    proc = subprocess.Popen(
        [kg_bin, "play", "--seed", "0"],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
        preexec_fn=preexec_sym,
    )
    try:
        buf = bytearray()
        read_until(master, buf, b"placed: ___", 0)
        if sig_name == "sigint_ctrl_c":
            os.write(master, b"\x03")
        else:
            os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=15)
        buf.extend(drain(master))
        out = bytes(buf)
        after = termios.tcgetattr(slave)
        symbolic_results[sig_name] = {
            "rc": rc,
            "termios_equal": before == after,
            "has_esc": (0x1B in out) or (b"\xc2\x9b" in out),
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=15)
        os.close(master)
        os.close(slave)
results["symbolic"] = symbolic_results

# 2. SIGWINCH + TIOCSWINSZ resize (40 -> 80 -> 120 -> 40 -> 120) preserves typed text & updates width.
db_resize = os.path.join(tmp_dir, "resize.redb")
master, slave, before, proc = spawn_pty(db_resize, ["--linear"], cols=40)
try:
    buf = bytearray()
    p0 = read_until(master, buf, b"Answer: ", 0)
    os.write(master, b"\n")
    p1 = read_until(master, buf, b"Answer: ", p0)
    practice_40 = bytes(buf[p0:p1])
    # Type partial text without Enter, then resize across 40..120 cols.
    os.write(master, b"pap")
    time.sleep(0.05)
    for w in (80, 120, 40, 120):
        set_winsize(master, 24, w)
        os.kill(proc.pid, signal.SIGWINCH)
        time.sleep(0.02)
    os.write(master, b"i\n")
    p2 = read_until(master, buf, b"Answer: ", p1)
    after_resize_120 = bytes(buf[p1:p2])
    os.write(master, b"/hint\n")
    p3 = read_until(master, buf, b"Answer: ", p2)
    hint_120 = bytes(buf[p2:p3])
    set_winsize(master, 24, 40)
    os.kill(proc.pid, signal.SIGWINCH)
    time.sleep(0.02)
    os.write(master, b"/hint\n")
    p4 = read_until(master, buf, b"Answer: ", p3)
    hint_40 = bytes(buf[p3:p4])
    os.write(master, b"/stop\n")
    buf.extend(drain(master))
    rc = proc.wait(timeout=15)
    after = termios.tcgetattr(slave)
    all_bytes = bytes(buf)
    results["resize"] = {
        "rc": rc,
        "termios_equal": before == after,
        "has_esc": (0x1B in all_bytes) or (b"\xc2\x9b" in all_bytes),
        "has_saved": b"LBL_SAVED" in all_bytes,
        "preserved_kana": "ぱぴ".encode("utf-8") in after_resize_120,
        "practice_40": practice_40.decode("utf-8", errors="replace"),
        "hint_120": hint_120.decode("utf-8", errors="replace"),
        "hint_40": hint_40.decode("utf-8", errors="replace"),
    }
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=15)
    os.close(master)
    os.close(slave)

print(json.dumps(results))
"#;
    std::fs::write(&script_path, script).expect("write pty probe");

    let output = Command::new("python3")
        .arg(&script_path)
        .arg(kg_bin())
        .arg(&pack)
        .arg(tmp.path())
        .output()
        .expect("run python3 pty probe");
    assert!(
        output.status.success(),
        "pty probe failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: Value = serde_json::from_slice(&output.stdout).expect("parse pty json");

    for case in ["stop", "ctrl_d", "sigint_ctrl_c", "sigterm", "color_never"] {
        assert_eq!(parsed[case]["rc"], json!(0), "{case}: {parsed}");
        assert_eq!(parsed[case]["termios_equal"], json!(true), "{case}");
        assert_eq!(parsed[case]["has_esc"], json!(false), "{case}");
        assert_eq!(parsed[case]["has_saved"], json!(true), "{case}");
    }
    assert_eq!(parsed["sigkill"]["termios_equal"], json!(true), "sigkill");
    assert_eq!(parsed["sigkill"]["has_esc"], json!(false), "sigkill");
    for case in ["sigint_ctrl_c", "sigterm", "sigkill"] {
        // Verify committed redb state survived the signal intact with `ぽぱ` placed.
        let db = tmp.path().join(format!("{case}.redb"));
        let store = RedbEventStore::open(&db).expect("reopen db");
        let engine = PreviewEngine::open(
            load_and_validate_pack(&pack).expect("load pack"),
            Some(Box::new(store)),
        )
        .expect("replay engine");
        match engine.stage_snapshot() {
            PreviewStageSnapshot::Practice { view, .. } => {
                assert_eq!(view.placed_fragments, vec!["ぽぱ".to_string()], "{case}");
            }
            other => panic!("{case}: expected Practice stage after signal, got {other:?}"),
        }
    }

    for state_name in [
        "teach",
        "practice",
        "practice_after_hint",
        "practice_menu",
        "resolved",
        "offer_optional",
    ] {
        for sig_name in ["sigint_ctrl_c", "sigterm"] {
            let key = format!("{state_name}_{sig_name}");
            let entry = &parsed["multi_state"][&key];
            assert_eq!(entry["rc"], json!(0), "multi_state/{key}: {entry}");
            assert_eq!(
                entry["termios_equal"],
                json!(true),
                "multi_state/{key}: {entry}"
            );
            assert_eq!(entry["has_esc"], json!(false), "multi_state/{key}: {entry}");
            assert_eq!(
                entry["has_saved"],
                json!(true),
                "multi_state/{key}: {entry}"
            );
        }
    }

    for case in ["stop", "ctrl_d", "sigint_ctrl_c", "sigterm"] {
        let entry = &parsed["auto_color"][case];
        assert_eq!(entry["rc"], json!(0), "auto_color/{case}: {entry}");
        assert_eq!(
            entry["termios_equal"],
            json!(true),
            "auto_color/{case}: {entry}"
        );
        assert_eq!(entry["has_esc"], json!(false), "auto_color/{case}: {entry}");
        assert_eq!(
            entry["has_saved"],
            json!(true),
            "auto_color/{case}: {entry}"
        );
        let db = tmp.path().join(format!("auto_{case}.redb"));
        let store = RedbEventStore::open(&db).expect("reopen auto_color db");
        let engine = PreviewEngine::open(
            load_and_validate_pack(&pack).expect("load pack"),
            Some(Box::new(store)),
        )
        .expect("replay auto_color engine");
        match engine.stage_snapshot() {
            PreviewStageSnapshot::Practice { view, .. } => {
                assert_eq!(
                    view.placed_fragments,
                    vec!["ぽぱ".to_string()],
                    "auto_color/{case}"
                );
            }
            other => panic!("auto_color/{case}: expected Practice stage, got {other:?}"),
        }
    }

    for sig_name in ["sigint_ctrl_c", "sigterm"] {
        let entry = &parsed["symbolic"][sig_name];
        assert_eq!(entry["rc"], json!(0), "symbolic/{sig_name}: {entry}");
        assert_eq!(
            entry["termios_equal"],
            json!(true),
            "symbolic/{sig_name}: {entry}"
        );
        assert_eq!(
            entry["has_esc"],
            json!(false),
            "symbolic/{sig_name}: {entry}"
        );
    }

    let resize = &parsed["resize"];
    assert_eq!(resize["rc"], json!(0), "{resize}");
    assert_eq!(resize["termios_equal"], json!(true), "{resize}");
    assert_eq!(resize["has_esc"], json!(false), "{resize}");
    assert_eq!(resize["has_saved"], json!(true), "{resize}");
    assert_eq!(resize["preserved_kana"], json!(true), "{resize}");

    let hint_120 = resize["hint_120"].as_str().expect("hint_120");
    let hint_40 = resize["hint_40"].as_str().expect("hint_40");
    let hint_120_lines: Vec<&str> = hint_120
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| l.contains("HINT_ONE") || l.contains("TWELVE"))
        .collect();
    let hint_40_lines: Vec<&str> = hint_40
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| l.contains("HINT_ONE") || l.contains("TWELVE"))
        .collect();
    assert_eq!(
        hint_120_lines.len(),
        1,
        "expected unwrapped hint at 120 cols: {hint_120:?}"
    );
    assert!(
        hint_40_lines.len() >= 2,
        "expected wrapped hint at 40 cols: {hint_40:?}"
    );
    for line in hint_40.lines().map(|l| l.trim_end_matches('\r')) {
        if line == "/hint" || line.is_empty() {
            continue;
        }
        assert!(
            str_display_width(line) <= 40,
            "40-col resized line overflowed: {line:?} (width {})",
            str_display_width(line)
        );
    }
}

#[test]
fn cli_23_auto_color_tty_guard_restores_on_panic_while_linear_and_no_color_stay_escape_free() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    install_terminal_restore_panic_hook();

    let auto_tty = TerminalRestoreConfig {
        linear: false,
        no_color: false,
        interactive_ansi: true,
    };
    assert!(auto_tty.allows_ansi_restore());
    let mut ansi_buf = Vec::new();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = TerminalRestoreGuard::new(&mut ansi_buf, auto_tty);
        guard.writer_mut().write_all(b"frame").expect("write");
        panic!("simulated panic under auto tty");
    }));
    assert!(res.is_err());
    assert_eq!(
        ansi_buf,
        format!("frame{TERMINAL_RESTORE_SEQUENCE}").as_bytes()
    );

    let linear_tty = TerminalRestoreConfig::from_env_with_color(
        PreviewOptions {
            linear_confirm: true,
        },
        true,
        false,
    );
    assert!(!linear_tty.allows_ansi_restore());
    let mut linear_buf = Vec::new();
    let res_lin = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = TerminalRestoreGuard::new(&mut linear_buf, linear_tty);
        guard.writer_mut().write_all(b"linear").expect("write");
        panic!("simulated panic under linear tty");
    }));
    assert!(res_lin.is_err());
    assert_eq!(linear_buf, b"linear");
    assert_no_escapes(&linear_buf, "linear panic restore");
}
