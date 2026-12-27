use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use kg_contracts::{baseline_snapshot, trunc_2dp, RowStatus, LEGACY_YAML_DENOMINATOR};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum OutputFormat {
    Text,
    Json,
}

#[derive(Debug, Args)]
pub struct AuditArgs {
    /// Output format (`text` includes repo/LFS diagnostics; `json` is strict `kotogram-scorecard/v1`).
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    pub format: OutputFormat,

    /// Repository root inspected read-only.
    #[arg(long, default_value = ".")]
    pub repo_root: PathBuf,

    /// Override `captured_at` RFC 3339 UTC timestamp (for deterministic snapshots).
    #[arg(long)]
    pub captured_at: Option<String>,

    /// Override `git_commit` short SHA (defaults to `git rev-parse --short HEAD`).
    #[arg(long)]
    pub git_commit: Option<String>,
}

struct RepoDiagnostics {
    corpus_attr_filter: String,
    git_lfs_on_path: bool,
    corpus_db_present: bool,
    curated_lp_files: u64,
    tracked_redb_files: Vec<String>,
}

pub fn run(args: AuditArgs) -> Result<()> {
    let captured_at = args.captured_at.unwrap_or_else(current_utc_rfc3339);
    let git_commit = args
        .git_commit
        .unwrap_or_else(|| read_git_short_head(&args.repo_root));

    let diag = inspect_repo(&args.repo_root);
    let mut snapshot = baseline_snapshot(captured_at, git_commit);

    // Row 1 remains `0/1374` (`0.00/5.00`) until independently verified dispositions are audited;
    // unverified files cannot be self-certified into earned_points.
    if let Some(row1) = snapshot.rows.first_mut() {
        row1.numerator = Some(0);
        row1.denominator = Some(LEGACY_YAML_DENOMINATOR);
        row1.earned_points = 0.0;
        if diag.curated_lp_files > 0 {
            row1.failed_checks.push(format!(
                "unverified_lp_files_present:{} (independent verifier signature required)",
                diag.curated_lp_files
            ));
        }
    }

    if !diag.tracked_redb_files.is_empty() {
        snapshot.active_caps.push(kg_contracts::ActiveCap {
            cap: 59,
            reason: "private_learner_state_tracked_in_git".to_string(),
        });
    }

    snapshot.recompute();
    snapshot
        .validate()
        .context("generated baseline snapshot failed contract validation")?;

    match args.format {
        OutputFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&snapshot)?);
        }
        OutputFormat::Text => {
            println!("Kotogram Rubric Baseline Audit ({})", snapshot.schema);
            println!("NOTE: Read-only baseline report; does NOT self-certify any rubric row.");
            println!(
                "git_commit={} | captured_at={} | content_edition={}",
                snapshot.git_commit, snapshot.captured_at, snapshot.content_edition
            );
            let cap_str = match snapshot.lowest_active_cap() {
                Some(c) => format!("<= {} ({})", c.cap, c.reason),
                None => "none".to_string(),
            };
            println!(
                "Raw Total: {:.2} / 100.00 | Active Cap: {} | Effective: {:.2} | Grade: {}",
                trunc_2dp(snapshot.raw_total),
                cap_str,
                trunc_2dp(snapshot.effective_total),
                snapshot.letter_grade
            );
            println!();
            println!(
                "{:<3} {:<44} {:<11} {:<12} {:>12} {:<5}",
                "#", "Dimension", "Status", "Ratio", "Earned/Max", "Stale"
            );
            println!("{}", "-".repeat(92));
            for row in &snapshot.rows {
                let status = match row.status {
                    RowStatus::Measured => "measured",
                    RowStatus::Unmeasured => "unmeasured",
                };
                let ratio = match (row.numerator, row.denominator) {
                    (Some(n), Some(d)) => format!("{n}/{d}"),
                    _ => "-".to_string(),
                };
                println!(
                    "{:<3} {:<44} {:<11} {:<12} {:>5.2}/{:<6.2} {:<5}",
                    row.id,
                    row.name,
                    status,
                    ratio,
                    trunc_2dp(row.earned_points),
                    row.max_points,
                    row.stale
                );
            }
            println!();
            println!("Repository & LFS Gate Diagnostics (informational):");
            println!(
                "  data/corpus.db git filter attr : {}",
                diag.corpus_attr_filter
            );
            println!(
                "  git-lfs binary on PATH         : {}",
                diag.git_lfs_on_path
            );
            println!(
                "  data/corpus.db file present    : {}",
                diag.corpus_db_present
            );
            println!(
                "  data/lp/ files (unverified)    : {}",
                diag.curated_lp_files
            );
            println!(
                "  tracked *.redb files           : {}",
                diag.tracked_redb_files.len()
            );
            println!(
                "  open principal decisions       : {}",
                snapshot.principal_decisions_open.join(", ")
            );
        }
    }

    Ok(())
}

fn inspect_repo(repo_root: &Path) -> RepoDiagnostics {
    let corpus_attr_filter = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["check-attr", "filter", "--", "data/corpus.db"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    let git_lfs_on_path = Command::new("git-lfs")
        .arg("version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    let corpus_db_present = repo_root.join("data/corpus.db").exists();
    let curated_lp_files = count_files_in_dir(&repo_root.join("data/lp"));

    let tracked_redb_files = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-files", "--", "*.redb"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| {
            s.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    RepoDiagnostics {
        corpus_attr_filter,
        git_lfs_on_path,
        corpus_db_present,
        curated_lp_files,
        tracked_redb_files,
    }
}

fn count_files_in_dir(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total += count_files_in_dir(&path);
        } else if path.is_file() {
            total += 1;
        }
    }
    total
}

fn read_git_short_head(repo_root: &Path) -> String {
    Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Format current wall-clock UTC time as RFC 3339 (CLI boundary only; never in `kg-core`).
fn current_utc_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Howard Hinnant's algorithm converting days since 1970-01-01 to proleptic Gregorian (Y, M, D).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}
