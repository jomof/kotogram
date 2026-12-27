use std::io::Write;
use std::process::{Command, Stdio};

use kg_contracts::{LetterGrade, RowStatus, ScorecardSnapshot};
use serde_json::Value;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

#[test]
fn kg_audit_json_matches_valid_baseline_scorecard() {
    let out = Command::new(kg_bin())
        .args([
            "audit",
            "--format",
            "json",
            "--captured-at",
            "2026-12-26T23:55:00Z",
            "--git-commit",
            "81cce37",
        ])
        .output()
        .expect("run kg audit");
    assert!(
        out.status.success(),
        "kg audit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let snap: ScorecardSnapshot =
        serde_json::from_slice(&out.stdout).expect("parse scorecard JSON");
    snap.validate().expect("scorecard must validate");
    assert_eq!(snap.rows.len(), 10);
    assert_eq!(snap.rows[0].status, RowStatus::Measured);
    assert_eq!(snap.rows[0].numerator, Some(0));
    assert_eq!(snap.rows[0].denominator, Some(1374));
    assert_eq!(snap.rows[0].earned_points, 0.0);
    assert!(snap.rows[1..]
        .iter()
        .all(|r| r.status == RowStatus::Unmeasured && r.earned_points == 0.0));
    assert_eq!(snap.raw_total, 0.0);
    assert_eq!(snap.effective_total, 0.0);
    assert_eq!(snap.letter_grade, LetterGrade::F);
    assert_eq!(snap.lowest_active_cap().unwrap().cap, 89);
}

#[test]
fn kg_audit_text_displays_raw_cap_grade_and_no_self_certification() {
    let out = Command::new(kg_bin())
        .args([
            "audit",
            "--captured-at",
            "2026-12-26T23:55:00Z",
            "--git-commit",
            "81cce37",
        ])
        .output()
        .expect("run kg audit text");
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("Raw Total: 0.00 / 100.00"));
    assert!(stdout.contains("Active Cap: <= 89 (content_edition_unratified)"));
    assert!(stdout.contains("Grade: F"));
    assert!(stdout.contains("0/1374"));
    assert!(stdout.contains("does NOT self-certify"));
}

#[test]
fn kg_play_smoke_json_is_deterministic_and_symbolic_only() {
    let run = |seed: &str| {
        Command::new(kg_bin())
            .args([
                "play",
                "--smoke",
                "--json",
                "--seed",
                seed,
                "--clock-ms",
                "1700000000000",
            ])
            .output()
            .expect("run kg play --smoke")
    };
    let a = run("0");
    let b = run("0");
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    assert_eq!(a.stdout, b.stdout, "smoke output must be byte-identical");

    let val: Value = serde_json::from_slice(&a.stdout).unwrap();
    assert_eq!(val["fixture_kind"], "symbolic_fixture");
    assert_eq!(val["rubric_points_eligible"], false);
    assert_eq!(val["rubric_points_value"], 0);
    assert_eq!(val["summary"]["completed_attempts"], 3); // 4th prompt abstained
    assert_eq!(val["summary"]["first_attempt_clean_count"], 1);
    assert!(val["summary"]["unaided_error_count"].as_u64().unwrap() >= 1);
    assert!(val["summary"]["abstain_count"].as_u64().unwrap() >= 1);
    for step in val["steps"].as_array().unwrap() {
        let view_str = serde_json::to_string(&step["view"]).unwrap();
        assert!(
            !view_str.contains("\"prompt_id\""),
            "view leaked prompt_id: {view_str}"
        );
        assert!(
            !view_str.contains("\"slots\""),
            "view leaked slots: {view_str}"
        );
    }

    // Works with arbitrary non-zero seed too (same completion/error totals across all 4 prompts).
    let c = run("42");
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
    let val_c: Value = serde_json::from_slice(&c.stdout).unwrap();
    assert_eq!(val_c["summary"]["completed_attempts"], 3);
    assert_eq!(val_c["summary"]["first_attempt_clean_count"], 1);
}

#[test]
fn kg_play_interactive_stdin_loop() {
    let mut child = Command::new(kg_bin())
        .args(["play", "--seed", "0", "--clock-ms", "1700000000000"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg play");
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "sym_topic_a").unwrap();
        writeln!(stdin, "sym_copula_polite").unwrap();
        writeln!(stdin, ":status").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("SYMBOLIC_FIXTURE"));
    assert!(stdout.contains("ATTEMPT_COMPLETED"));
    assert!(stdout.contains("[STATUS]"));
}
