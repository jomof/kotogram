use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn kg_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_kg"))
}

#[test]
fn kg_play_mode_vocab_and_in_session_switching() {
    let mut child = Command::new(kg_bin())
        .args([
            "play",
            "--mode",
            "vocab",
            "--linear",
            "--seed",
            "0",
            "--clock-ms",
            "1700000000000",
        ])
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg play --mode vocab");
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "sym_word_a_conf").unwrap();
        writeln!(stdin, "sym_word_a").unwrap();
        writeln!(stdin, ":status").unwrap();
        writeln!(stdin, ":mode sentence").unwrap();
        writeln!(stdin, ":next").unwrap();
        writeln!(stdin, ":mode mixed").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(!stdout.contains('\x1b'), "no ANSI escapes in linear mode");
    assert!(stdout.contains("[vocab_standalone:meaning_to_surface]"));
    assert!(stdout.contains("VOCAB_CONFUSABLE_NEAR_MISS"));
    assert!(stdout.contains("VOCAB_ASSISTED_COMPLETE"));
    assert!(stdout.contains("vocab_completed=1 vocab_unaided=0"));
    assert!(stdout.contains("completed=0 clean=0"));
    assert!(stdout.contains("ACTIVITY_MODE_CHANGED"));
    assert!(stdout.contains("[SYM:N5:001]"));
}

#[test]
fn kg_play_preview_rejects_explicit_mode_flag() {
    for mode in ["sentence", "vocab", "mixed"] {
        let out = Command::new(kg_bin())
            .args([
                "play",
                "--preview",
                "/nonexistent-pack.json",
                "--mode",
                mode,
            ])
            .output()
            .expect("run kg play --preview --mode");
        assert!(
            !out.status.success(),
            "--preview --mode {mode} must fail closed"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--mode") && stderr.contains("--preview"),
            "expected clap conflict mentioning --mode and --preview, got: {stderr}"
        );
    }
}
