use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use kg_cli::dispositions::{aggregate_dispositions_dir, CombinedDispositionsReport};
use kg_cli::holdouts::{audit_holdout_manifest, HoldoutAuditOptions, HoldoutAuditReport};
use kg_contracts::{
    baseline_snapshot, evaluate_evidence_bundles, hex_lower, sha256_hex, trunc_2dp, ActiveCap,
    AuditTarget, ContentDigest, EditionId, EvidenceBundle, LoadedBundle, RowStatus,
    ScorecardSnapshot, LEGACY_YAML_DENOMINATOR,
};
use kg_graph::{
    audit_graph_file, AuditConfig, Blocker, CycleKind, GraduationMode, GraphAuditReport,
    IntroBlockerReason, JlptBand, LpDomain, LpId, PromptBlockerReason, SolveConfig,
    WitnessVerificationStatus,
};
use sha2::{Digest, Sha256};

use crate::staged::{audit_and_merge_staged_dir, audit_staged_dir, StagedAuditReport};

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

    /// Evidence bundle JSON file(s) (`kotogram-evidence-bundle/v1`). Repeatable.
    /// When omitted, emits the read-only baseline snapshot (`0/100`).
    #[arg(long = "evidence", value_name = "PATH")]
    pub evidence: Vec<PathBuf>,

    /// Target content edition ID (defaults to `unratified`).
    #[arg(long, value_name = "EDITION")]
    pub content_edition: Option<String>,

    /// Target edition digest (required when `--content-edition` is ratified).
    #[arg(long, value_name = "DIGEST")]
    pub edition_digest: Option<String>,

    /// Target corpus snapshot digest.
    #[arg(long, value_name = "DIGEST")]
    pub corpus_snapshot_digest: Option<String>,

    /// Optional LP graph manifest (`kotogram-lp/v1`) to audit via `kg-graph`.
    #[arg(long, value_name = "PATH")]
    pub graph: Option<PathBuf>,

    /// Enforce strictly acyclic unscaffolded graduation when auditing `--graph`.
    #[arg(long, requires = "graph")]
    pub strict_acyclic: bool,

    /// Optional output path for the standalone `kotogram-graph-audit/v1` JSON report.
    #[arg(long, value_name = "PATH", requires = "graph")]
    pub graph_report_out: Option<PathBuf>,

    /// Optional directory of `batch<N>.json` (`kotogram-legacy-dispositions/v1`) manifests
    /// to verify and aggregate deterministically (informational; no Row 1 self-certification).
    #[arg(long, value_name = "DIR")]
    pub dispositions_dir: Option<PathBuf>,

    /// Optional output path for the canonical `kotogram-combined-dispositions/v1` JSON report.
    #[arg(long, value_name = "PATH", requires = "dispositions_dir")]
    pub dispositions_out: Option<PathBuf>,

    /// Optional directory of staged pack subdirectories (`<DIR>/*/lp-graph.json`) to audit
    /// fail-closed for prompt collisions, draft structural cycles, and simulated-approved cycles
    /// and asymmetric confusables (`kotogram-staged-audit/v1`; always unratified).
    #[arg(long, value_name = "DIR")]
    pub staged_dir: Option<PathBuf>,

    /// Optional output path for the canonical `kotogram-staged-audit/v1` JSON report.
    #[arg(long, value_name = "PATH", requires = "staged_dir")]
    pub staged_report_out: Option<PathBuf>,

    /// Optional output path for the deterministic merged `kotogram-lp/v1` graph JSON
    /// (with defined `ext:<lp>` scaffolds promoted into `required_support`).
    #[arg(long, value_name = "PATH", requires = "staged_dir")]
    pub merged_graph_out: Option<PathBuf>,

    /// Audit a `kotogram-holdout-manifest/v1` file (or empty 0-authored-holdout scaffold when
    /// passed without a path) against `--staged-dir`, `--holdouts-pack`, and obligations.
    #[arg(long, value_name = "PATH", num_args = 0..=1)]
    pub holdouts: Option<Option<PathBuf>>,

    /// Optional compiled `kotogram-dev-preview/v1` pack JSON to scan for holdout leakage.
    #[arg(long, value_name = "PATH", requires = "holdouts")]
    pub holdouts_pack: Option<PathBuf>,

    /// Optional `kotogram-grammar-obligations/v1` manifest JSON for `G ∪ V` coverage checks.
    #[arg(long, value_name = "PATH", requires = "holdouts")]
    pub holdouts_grammar: Option<PathBuf>,

    /// Optional `kotogram-vocab-obligations/v1` manifest JSON for `G ∪ V` coverage checks.
    #[arg(long, value_name = "PATH", requires = "holdouts")]
    pub holdouts_vocab: Option<PathBuf>,

    /// Optional output path for the canonical `kotogram-holdouts-audit/v1` JSON report.
    #[arg(long, value_name = "PATH", requires = "holdouts")]
    pub holdouts_report_out: Option<PathBuf>,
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

    let explicit_edition = args.content_edition.is_some();
    let content_edition = match args.content_edition {
        Some(raw) => EditionId::new(raw).context("invalid --content-edition")?,
        None => EditionId::unratified(),
    };
    let edition_digest = args
        .edition_digest
        .map(|raw| ContentDigest::new(raw).context("invalid --edition-digest"))
        .transpose()?;
    let corpus_snapshot_digest = args
        .corpus_snapshot_digest
        .map(|raw| ContentDigest::new(raw).context("invalid --corpus-snapshot-digest"))
        .transpose()?;

    if content_edition.is_ratified() && edition_digest.is_none() {
        bail!(
            "--content-edition {:?} is ratified and requires --edition-digest",
            content_edition
        );
    }

    let graph_audit = if let Some(graph_path) = args.graph.as_deref() {
        let report = run_graph_audit(
            graph_path,
            args.strict_acyclic,
            args.graph_report_out.as_deref(),
        )?;
        Some((graph_path, report))
    } else {
        None
    };

    let dispositions_audit = if let Some(dir) = args.dispositions_dir.as_deref() {
        let report =
            run_dispositions_audit(dir, &content_edition, args.dispositions_out.as_deref())?;
        Some((dir, report))
    } else {
        None
    };

    let staged_audit = if let Some(dir) = args.staged_dir.as_deref().filter(|_| {
        args.holdouts.is_none()
            || args.staged_report_out.is_some()
            || args.merged_graph_out.is_some()
    }) {
        let report = run_staged_audit(
            dir,
            args.staged_report_out.as_deref(),
            args.merged_graph_out.as_deref(),
        )?;
        Some((dir, report))
    } else {
        None
    };

    let holdouts_audit = if let Some(holdouts_arg) = args.holdouts.as_ref() {
        let manifest_path = holdouts_arg.clone();
        let report = run_holdouts_audit(
            &HoldoutAuditOptions {
                manifest_path: manifest_path.clone(),
                staged_dir: args.staged_dir.clone(),
                pack_path: args.holdouts_pack.clone(),
                grammar_manifest_path: args.holdouts_grammar.clone(),
                vocab_manifest_path: args.holdouts_vocab.clone(),
                expected_edition: explicit_edition.then(|| content_edition.clone()),
                expected_edition_digest: edition_digest.clone(),
            },
            args.holdouts_report_out.as_deref(),
        )?;
        Some((manifest_path, report))
    } else {
        None
    };

    let standalone_holdouts_mode = holdouts_audit.is_some()
        && args.evidence.is_empty()
        && args.graph.is_none()
        && args.dispositions_dir.is_none()
        && staged_audit.is_none();

    if standalone_holdouts_mode {
        let (manifest_path, report) = holdouts_audit.as_ref().expect("holdouts_audit present");
        match args.format {
            OutputFormat::Json => {
                print!(
                    "{}",
                    report
                        .to_json_pretty()
                        .context("failed to serialize holdouts audit report")?
                );
            }
            OutputFormat::Text => print_holdouts_text_report(manifest_path.as_deref(), report),
        }
        if !report.passed {
            bail!("{}", report.failure_summary());
        }
        return Ok(());
    }

    let standalone_staged_mode = staged_audit.is_some()
        && args.evidence.is_empty()
        && args.graph.is_none()
        && args.dispositions_dir.is_none()
        && holdouts_audit.is_none();

    if standalone_staged_mode {
        let (dir, report) = staged_audit.as_ref().expect("staged_audit present");
        match args.format {
            OutputFormat::Json => {
                print!(
                    "{}",
                    report
                        .to_json_pretty()
                        .context("failed to serialize staged audit report")?
                );
            }
            OutputFormat::Text => print_staged_text_report(dir, report),
        }
        if !report.passed {
            bail!("{}", report.failure_summary());
        }
        return Ok(());
    }

    if let Some((_, report)) = staged_audit.as_ref() {
        if !report.passed {
            bail!("{}", report.failure_summary());
        }
    }
    if let Some((_, report)) = holdouts_audit.as_ref() {
        if !report.passed {
            bail!("{}", report.failure_summary());
        }
    }

    let diag = inspect_repo(&args.repo_root);
    let evidence_mode = !args.evidence.is_empty();

    let snapshot = if evidence_mode {
        let mut loaded = Vec::with_capacity(args.evidence.len());
        for path in &args.evidence {
            let bytes = std::fs::read(path)
                .with_context(|| format!("failed to read evidence file {}", path.display()))?;
            let raw_sha256 = sha256_hex(&bytes);
            let bundle: EvidenceBundle = serde_json::from_slice(&bytes)
                .with_context(|| format!("failed to parse evidence bundle {}", path.display()))?;
            loaded.push(LoadedBundle {
                source: path.to_string_lossy().into_owned(),
                raw_sha256,
                bundle,
            });
        }

        let mut extra_caps = Vec::new();
        if !diag.tracked_redb_files.is_empty() {
            extra_caps.push(ActiveCap {
                cap: 59,
                reason: "private_learner_state_tracked_in_git".to_string(),
            });
        }
        if let Some((_, report)) = graph_audit.as_ref().filter(|(_, r)| !r.passed) {
            extra_caps.extend(report.active_caps.iter().cloned());
        }
        if let Some((_, report)) = holdouts_audit.as_ref() {
            extra_caps.extend(report.active_caps.iter().cloned());
        }

        let target = AuditTarget {
            captured_at,
            git_commit,
            content_edition,
            edition_digest,
            corpus_snapshot_digest,
        };

        let mut snap = evaluate_evidence_bundles(&target, &loaded, &extra_caps, |source, uri| {
            let resolved = resolve_local_artifact_path(Path::new(source), uri)?;
            hash_file_sha256(&resolved)
        })
        .context("failed to evaluate evidence bundles")?;

        if diag.curated_lp_files > 0 && loaded.iter().all(|l| l.bundle.row1.is_none()) {
            if let Some(row1) = snap.rows.first_mut() {
                row1.failed_checks.push(format!(
                    "unverified_lp_files_present:{} (independent verifier signature required)",
                    diag.curated_lp_files
                ));
            }
        }
        if let Some((graph_path, report)) = graph_audit.as_ref().filter(|(_, r)| !r.passed) {
            record_graph_failure(&mut snap, graph_path, report);
        }
        snap
    } else {
        let mut snap = baseline_snapshot(captured_at, git_commit);
        snap.content_edition = content_edition;
        snap.edition_digest = edition_digest;
        snap.corpus_snapshot_digest = corpus_snapshot_digest;
        if snap.content_edition.is_ratified() {
            snap.active_caps
                .retain(|c| c.reason != "content_edition_unratified");
            snap.principal_decisions_open
                .retain(|d| d != "ratify_all_level_edition_boundary");
        }

        // Row 1 remains `0/1374` (`0.00/5.00`) until independently verified dispositions are audited;
        // unverified files cannot be self-certified into earned_points.
        if let Some(row1) = snap.rows.first_mut() {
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
            push_unique_cap(
                &mut snap.active_caps,
                ActiveCap {
                    cap: 59,
                    reason: "private_learner_state_tracked_in_git".to_string(),
                },
            );
        }
        if let Some((graph_path, report)) = graph_audit.as_ref().filter(|(_, r)| !r.passed) {
            for cap in &report.active_caps {
                push_unique_cap(&mut snap.active_caps, cap.clone());
            }
            record_graph_failure(&mut snap, graph_path, report);
        }
        if let Some((_, report)) = holdouts_audit.as_ref() {
            for cap in &report.active_caps {
                push_unique_cap(&mut snap.active_caps, cap.clone());
            }
        }
        snap.active_caps.sort();

        snap.recompute();
        snap.validate()
            .context("generated baseline snapshot failed contract validation")?;
        snap
    };

    match args.format {
        OutputFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&snapshot)?);
        }
        OutputFormat::Text => print_text_report(
            &snapshot,
            &diag,
            evidence_mode,
            graph_audit.as_ref(),
            dispositions_audit.as_ref(),
            staged_audit.as_ref(),
            holdouts_audit.as_ref(),
        ),
    }

    Ok(())
}

fn run_graph_audit(
    graph_path: &Path,
    strict_acyclic: bool,
    report_out: Option<&Path>,
) -> Result<GraphAuditReport> {
    let solve_config = SolveConfig {
        graduation_mode: if strict_acyclic {
            GraduationMode::StrictAcyclic
        } else {
            GraduationMode::AllowMutualBootstrap
        },
        ..SolveConfig::default()
    };
    let report = audit_graph_file(
        graph_path,
        &AuditConfig {
            solve_config,
            starvation_config: None,
        },
    )
    .with_context(|| format!("failed to audit LP graph {}", graph_path.display()))?;

    if let Some(out_path) = report_out {
        let json = report
            .to_json_pretty()
            .context("failed to serialize graph audit report")?;
        write_report_file(out_path, &json, "graph audit report")?;
    }

    Ok(report)
}

fn run_dispositions_audit(
    dir: &Path,
    expected_edition: &EditionId,
    report_out: Option<&Path>,
) -> Result<CombinedDispositionsReport> {
    let report = aggregate_dispositions_dir(dir, expected_edition)?;
    if let Some(out_path) = report_out {
        let json = report
            .to_json_pretty()
            .context("failed to serialize combined dispositions report")?;
        write_report_file(out_path, &json, "combined dispositions report")?;
    }
    Ok(report)
}

fn run_staged_audit(
    dir: &Path,
    report_out: Option<&Path>,
    merged_graph_out: Option<&Path>,
) -> Result<StagedAuditReport> {
    let report = if let Some(out_path) = merged_graph_out {
        let (report, merged_graph) = audit_and_merge_staged_dir(dir)?;
        let mut json = serde_json::to_string_pretty(&merged_graph)
            .context("failed to serialize merged staged LP graph")?;
        json.push('\n');
        write_report_file(out_path, &json, "merged LP graph")?;
        report
    } else {
        audit_staged_dir(dir)?
    };
    if let Some(out_path) = report_out {
        let json = report
            .to_json_pretty()
            .context("failed to serialize staged audit report")?;
        write_report_file(out_path, &json, "staged audit report")?;
    }
    Ok(report)
}

fn run_holdouts_audit(
    opts: &HoldoutAuditOptions,
    report_out: Option<&Path>,
) -> Result<HoldoutAuditReport> {
    let report = audit_holdout_manifest(opts)?;
    if let Some(out_path) = report_out {
        let json = report
            .to_json_pretty()
            .context("failed to serialize holdouts audit report")?;
        write_report_file(out_path, &json, "holdouts audit report")?;
    }
    Ok(report)
}

fn write_report_file(out_path: &Path, json: &str, label: &str) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }
    }
    std::fs::write(out_path, json)
        .with_context(|| format!("failed to write {label} {}", out_path.display()))?;
    Ok(())
}

fn push_unique_cap(caps: &mut Vec<ActiveCap>, cap: ActiveCap) {
    if !caps.contains(&cap) {
        caps.push(cap);
    }
}

fn witness_status_label(status: WitnessVerificationStatus) -> &'static str {
    match status {
        WitnessVerificationStatus::Verified => "verified",
        WitnessVerificationStatus::SkippedNotTeachable => "skipped_not_teachable",
        WitnessVerificationStatus::MissingWitness => "missing_witness",
        WitnessVerificationStatus::Failed => "failed",
    }
}

fn cycle_kind_label(kind: CycleKind) -> &'static str {
    match kind {
        CycleKind::Prereq => "prereq",
        CycleKind::PromptSupport => "prompt_support",
        CycleKind::Mixed => "mixed",
    }
}

fn join_lp_ids(ids: &[LpId]) -> String {
    ids.iter().map(LpId::as_str).collect::<Vec<_>>().join(", ")
}

fn print_graph_cycle_diagnostics(report: &GraphAuditReport) {
    let mut strict_cycles = 0usize;
    let mut draft_intros = 0usize;
    let mut other_invalid_intros = 0usize;
    let mut draft_only_prompts = 0usize;
    let mut missing_prereq_refs = 0usize;

    for blocker in &report.report.blockers {
        match blocker {
            Blocker::UnsatisfiableAndOrCycle { .. } => strict_cycles += 1,
            Blocker::InvalidIntro {
                reason: IntroBlockerReason::Draft,
                ..
            } => draft_intros += 1,
            Blocker::InvalidIntro { .. } => other_invalid_intros += 1,
            Blocker::MissingSupportPrompt {
                reason: PromptBlockerReason::DraftOrRejectedOnly,
                ..
            } => draft_only_prompts += 1,
            Blocker::MissingReference { field, .. } if field.starts_with("prereqs[") => {
                missing_prereq_refs += 1;
            }
            _ => {}
        }
    }

    println!("  strict cycle blockers          : {strict_cycles}");
    println!(
        "  draft structural cycles        : {}",
        report.draft_structural_cycles.len()
    );
    if draft_intros > 0 || other_invalid_intros > 0 || draft_only_prompts > 0 {
        println!(
            "  WARNING (unapproved/draft LPs) : {draft_intros} draft intro(s), \
{other_invalid_intros} other invalid/unapproved intro(s), {draft_only_prompts} \
draft/rejected-only prompt LP(s) are excluded from strict cycle detection in \
report.blockers; inspect draft structural cycles above (diagnostic only; does not \
grant teachability or rubric credit)."
        );
    }
    if missing_prereq_refs > 0 {
        println!(
            "  NOTE (partial-pack prereqs)    : {missing_prereq_refs} missing prereq ref(s) \
outside graph.nodes are treated as externally satisfiable during draft cycle check; \
audit the merged graph to verify cross-pack cycles."
        );
    }
    if !report.draft_structural_cycles.is_empty() {
        println!("  DRAFT STRUCTURAL CYCLES DETECTED:");
        for cycle in &report.draft_structural_cycles {
            let kind = cycle_kind_label(cycle.cycle_kind);
            let members = join_lp_ids(&cycle.members);
            if cycle.eliminated_or_blockers.is_empty() {
                println!("    - [{kind}] {members}");
            } else {
                let eliminated = join_lp_ids(&cycle.eliminated_or_blockers);
                println!("    - [{kind}] {members} (eliminated OR blockers: {eliminated})");
            }
        }
    }
}

fn record_graph_failure(
    snap: &mut ScorecardSnapshot,
    graph_path: &Path,
    report: &GraphAuditReport,
) {
    if let Some(row5) = snap.rows.iter_mut().find(|r| r.id == 5) {
        row5.failed_checks.push(format!(
            "unresolved_reachability_blocker:{} (blockers={}, witness={}, reachable={}/{})",
            graph_path.display(),
            report.blocker_count,
            witness_status_label(report.witness_verification),
            report.report.summary.unscaffolded_lps,
            report.report.summary.total_lps
        ));
    }
}

fn print_text_report(
    snapshot: &ScorecardSnapshot,
    diag: &RepoDiagnostics,
    evidence_mode: bool,
    graph_audit: Option<&(&Path, GraphAuditReport)>,
    dispositions_audit: Option<&(&Path, CombinedDispositionsReport)>,
    staged_audit: Option<&(&Path, StagedAuditReport)>,
    holdouts_audit: Option<&(Option<PathBuf>, HoldoutAuditReport)>,
) {
    if evidence_mode {
        println!("Kotogram Rubric Evidence Audit ({})", snapshot.schema);
        println!(
            "NOTE: Evidence-driven report; does NOT self-certify unverified or stale rubric rows."
        );
    } else {
        println!("Kotogram Rubric Baseline Audit ({})", snapshot.schema);
        println!("NOTE: Read-only baseline report; does NOT self-certify any rubric row.");
    }
    println!(
        "git_commit={} | captured_at={} | content_edition={}",
        snapshot.git_commit, snapshot.captured_at, snapshot.content_edition
    );
    let cap_str = match snapshot.lowest_active_cap() {
        Some(c) => format!("<= {} ({})", c.cap, c.reason),
        None => "none".to_string(),
    };
    let fmt_pts = |v: f64| {
        if evidence_mode {
            // Evidence mode emits exact centipoint values (`cp / 100.0`), already floored.
            format!("{v:.2}")
        } else {
            format!("{:.2}", trunc_2dp(v))
        }
    };
    println!(
        "Raw Total: {} / 100.00 | Active Cap: {} | Effective: {} | Grade: {}",
        fmt_pts(snapshot.raw_total),
        cap_str,
        fmt_pts(snapshot.effective_total),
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
            "{:<3} {:<44} {:<11} {:<12} {:>5}/{:<6.2} {:<5}",
            row.id,
            row.name,
            status,
            ratio,
            fmt_pts(row.earned_points),
            row.max_points,
            row.stale
        );
        if evidence_mode {
            for sg in &row.subgates {
                let state = if sg.accepted {
                    "ok"
                } else if sg.stale {
                    "stale"
                } else {
                    "rejected"
                };
                println!(
                    "      - {:<36} {:<9} {}/{:<9} {:>5}/{:<6.2}",
                    sg.subgate_id,
                    state,
                    sg.passed,
                    sg.denominator,
                    fmt_pts(sg.earned_points),
                    sg.max_points
                );
            }
            for check in &row.failed_checks {
                println!("      ! {check}");
            }
        }
    }
    if evidence_mode && !snapshot.active_caps.is_empty() {
        println!();
        println!("Active Hard Caps:");
        for cap in &snapshot.active_caps {
            println!("  <= {:>2} : {}", cap.cap, cap.reason);
        }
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
    if let Some((graph_path, report)) = graph_audit {
        println!();
        println!("LP Graph Audit Diagnostics (informational; no Row 5 self-certification):");
        println!(
            "  manifest path                  : {}",
            graph_path.display()
        );
        println!("  passed                         : {}", report.passed);
        println!(
            "  witness verification           : {}",
            witness_status_label(report.witness_verification)
        );
        println!(
            "  blockers                       : {}",
            report.blocker_count
        );
        println!(
            "  reachable unscaffolded LPs     : {}/{}",
            report.report.summary.unscaffolded_lps, report.report.summary.total_lps
        );
        println!(
            "  rubric eligible                : {}",
            report.rubric_eligible
        );
        print_graph_cycle_diagnostics(report);
    }
    if let Some((dir, report)) = dispositions_audit {
        println!();
        println!(
            "Legacy Dispositions Aggregation Diagnostics (informational; no Row 1 self-certification):"
        );
        println!("  dispositions dir               : {}", dir.display());
        println!("  schema                         : {}", report.schema);
        println!("  edition                        : {}", report.edition);
        println!("  batches aggregated             : {}", report.batch_count);
        println!(
            "  files processed                : {}/{}",
            report.total_files_processed, report.denominator
        );
        println!(
            "  audited dispositions           : {}/{}",
            report.audited_dispositions, report.denominator
        );
        println!("  quarantined                    : {}", report.quarantined);
        println!(
            "  excluded approved              : {}",
            report.excluded_approved
        );
        println!(
            "  required import total          : {}",
            report.required_import_total
        );
        println!(
            "  strict imported complete       : {}",
            report.strict_imported_complete
        );
        println!(
            "  split sources (complete/total) : {}/{}",
            report.split_sources_complete, report.split_sources_total
        );
        println!(
            "  combined batches sha256        : {}",
            report.combined_batches_sha256
        );
        println!(
            "  rubric eligible                : {}",
            report.rubric_eligible
        );
        println!(
            "  note                           : {}",
            report.points_preview_note
        );
    }
    if let Some((dir, report)) = staged_audit {
        println!();
        print_staged_text_report(dir, report);
    }
    if let Some((manifest_path, report)) = holdouts_audit {
        println!();
        print_holdouts_text_report(manifest_path.as_deref(), report);
    }
}

fn print_holdouts_text_report(manifest_path: Option<&Path>, report: &HoldoutAuditReport) {
    println!(
        "Kotogram Holdout Manifest Audit ({}) — honest Row 4 verifier (no self-certification):",
        report.schema
    );
    println!(
        "  manifest path                  : {}",
        manifest_path
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<built-in empty scaffold>".to_owned())
    );
    println!(
        "  manifest schema                : {}",
        report.manifest_schema
    );
    println!("  edition_id                     : {}", report.edition_id);
    println!(
        "  edition_digest                 : {}",
        report.edition_digest.as_deref().unwrap_or("null")
    );
    println!(
        "  rubric_eligible                : {}",
        report.rubric_eligible
    );
    println!("  passed                         : {}", report.passed);
    println!(
        "  scaffold_empty                 : {}",
        report.scaffold_empty
    );
    println!(
        "  authored_holdouts              : {}",
        report.authored_holdouts
    );
    println!(
        "  LP coverage (covered/expected) : {}/{}",
        report.covered_lp_count, report.expected_lp_count
    );
    println!("  leaks                          : {}", report.leaks.len());
    println!(
        "  overlap_violations             : {}",
        report.overlap_violations.len()
    );
    println!(
        "  rct_form_collisions            : {}",
        report.rct_form_collisions.len()
    );
    println!(
        "  pack_holdout_flag_leaks        : {}",
        report.pack_holdout_flag_leaks.len()
    );
    println!(
        "  manifest_sha256                : {}",
        report.manifest_sha256
    );
    println!(
        "  commitment_sha256              : {}",
        report.commitment_sha256
    );
}

fn print_staged_text_report(dir: &Path, report: &StagedAuditReport) {
    let posture = if report.edition_id == "unratified" {
        "unratified"
    } else {
        "ratified"
    };
    println!(
        "Kotogram Staged Packs Audit ({}) — honest {posture} gate (no rubric self-certification):",
        report.schema
    );
    println!("  staged dir                     : {}", dir.display());
    println!("  edition_id                     : {}", report.edition_id);
    println!(
        "  rubric_eligible                : {}",
        report.rubric_eligible
    );
    println!("  passed                         : {}", report.passed);
    println!("  pack_count                     : {}", report.pack_count);
    println!(
        "  LPs (raw / unique / tail)      : {} / {} / {}",
        report.raw_lp_count, report.unique_lp_count, report.tail_lp_count
    );
    println!(
        "  unique prompts                 : {}",
        report.unique_prompt_count
    );
    println!(
        "  duplicate LP IDs               : {}",
        report.duplicate_lp_ids.len()
    );
    println!(
        "  prompt ID collisions           : {}",
        report.prompt_collisions.len()
    );
    println!(
        "  bands (N5/N4/N3/N2/N1)         : {}/{}/{}/{}/{}",
        report.band_counts.get(&JlptBand::N5).copied().unwrap_or(0),
        report.band_counts.get(&JlptBand::N4).copied().unwrap_or(0),
        report.band_counts.get(&JlptBand::N3).copied().unwrap_or(0),
        report.band_counts.get(&JlptBand::N2).copied().unwrap_or(0),
        report.band_counts.get(&JlptBand::N1).copied().unwrap_or(0)
    );
    println!(
        "  domains (grammar / vocab)      : {} / {}",
        report
            .domain_counts
            .get(&LpDomain::Grammar)
            .copied()
            .unwrap_or(0),
        report
            .domain_counts
            .get(&LpDomain::Vocab)
            .copied()
            .unwrap_or(0)
    );
    println!(
        "  merged external scaffolds      : {}",
        report.merged_external_scaffolds_count
    );
    println!(
        "  merged strict unscaffolded     : {}/{} (G={}/{}, V={}/{}, T={}/{}, promoted_ext={}, atomic_roots={})",
        report.merged_teachability.strict_unscaffolded_lps,
        report.merged_teachability.total_lps,
        report.merged_teachability.grammar_unscaffolded,
        report.merged_teachability.grammar_total,
        report.merged_teachability.vocab_unscaffolded,
        report.merged_teachability.vocab_total,
        report.merged_teachability.tail_unscaffolded,
        report.merged_teachability.tail_total,
        report.merged_teachability.promoted_external_scaffold_refs_count,
        report.merged_teachability.promoted_atomic_roots_count
    );
    println!(
        "  merged draft cycles            : {}",
        report.merged_draft_structural_cycles.len()
    );
    println!(
        "  sim-approved cycles            : {}",
        report.simulated_approved_cycle_count
    );
    println!(
        "  sim-approved asym confusables  : {}",
        report.simulated_approved_asymmetric_confusable_count
    );
    println!(
        "  combined packs sha256          : {}",
        report.combined_packs_sha256
    );
    if !report.duplicate_lp_packs.is_empty() {
        println!("  Cross-Pack LP Overlaps:");
        for (lp_id, owners) in &report.duplicate_lp_packs {
            println!("    - {lp_id} ({})", owners.join(", "));
        }
    }
    if !report.prompt_collisions.is_empty() {
        println!("  PROMPT ID COLLISIONS DETECTED:");
        for collision in &report.prompt_collisions {
            println!(
                "    - {} ({})",
                collision.prompt_id,
                collision.packs.join(", ")
            );
        }
    }
    if !report.merged_draft_structural_cycles.is_empty() {
        println!("  MERGED DRAFT STRUCTURAL CYCLES DETECTED:");
        for cycle in &report.merged_draft_structural_cycles {
            let kind = cycle_kind_label(cycle.cycle_kind);
            let members = join_lp_ids(&cycle.members);
            if cycle.eliminated_or_blockers.is_empty() {
                println!("    - [{kind}] {members}");
            } else {
                let eliminated = join_lp_ids(&cycle.eliminated_or_blockers);
                println!("    - [{kind}] {members} (eliminated OR blockers: {eliminated})");
            }
        }
    }
    if !report.simulated_approved_asymmetric_confusables.is_empty() {
        println!("  SIMULATED-APPROVED ASYMMETRIC CONFUSABLES DETECTED:");
        for asym in &report.simulated_approved_asymmetric_confusables {
            println!("    - {} -> {}", asym.lp, asym.target);
        }
    }
    println!("  Packs:");
    for pack in &report.packs {
        println!(
            "    - {:<16} lps={:<4} prompts={:<4} draft_cycles={} sha256={}",
            pack.name,
            pack.lp_count,
            pack.prompt_count,
            pack.draft_structural_cycles_count,
            &pack.sha256[..12]
        );
    }
}

fn resolve_local_artifact_path(bundle_path: &Path, uri: &str) -> Result<PathBuf, String> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err("empty artifact URI".to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("file://") {
        let p = PathBuf::from(rest);
        if rest.is_empty() || !p.is_absolute() {
            return Err(format!("file:// URI must specify an absolute path: {uri}"));
        }
        return Ok(p);
    }
    if trimmed.contains("://") {
        return Err(format!(
            "unsupported non-local URI scheme for SHA-256 verification: {uri}"
        ));
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        Ok(bundle_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(p))
    }
}

fn hash_file_sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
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
