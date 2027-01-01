#![forbid(unsafe_code)]

//! CLI entrypoint for `kg-sim` virtual-clock self-play harness.
//!
//! Usage:
//!   kg-sim run [--seeds N] [--mode offline|growth|both] [--pretty]
//!   kg-sim repro-deadlock [--seed S] [--pretty]
//!   kg-sim [preview] --preview-pack <PATH> [--seeds 1,2,3,4,5] [--days N]
//!                    [--state-db-dir <DIR>] [--out <PATH>] [--pretty]

use std::path::PathBuf;

use kg_cli::kg_contracts::StudyActivityMode;
use kg_sim::core_rpc_backend::{default_core_rpc_jobs, run_core_rpc_suite_with_jobs};
use kg_sim::driver::{run_forced_deadlock_repro, run_multi_seed_suite, DEFAULT_SEEDS};
use kg_sim::protocol::SimMode;
use kg_sim::real_preview::run_real_preview_suite;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pretty = args.iter().any(|a| a == "--pretty");
    let first = args.first().map(String::as_str).unwrap_or("run");

    if first == "core-rpc" {
        if let Err(err) = run_core_rpc_cli(&args[1..], pretty) {
            eprintln!("error: {err:#}");
            std::process::exit(1);
        }
        return;
    }

    let has_preview_pack = args.iter().any(|a| a == "--preview-pack");
    if first == "preview" || has_preview_pack {
        let start = if first == "preview" || first == "run" {
            1
        } else {
            0
        };
        if let Err(err) = run_preview_cli(&args[start..], pretty) {
            eprintln!("error: {err:#}");
            std::process::exit(1);
        }
        return;
    }

    match first {
        "run" => {
            let mut seed_count = DEFAULT_SEEDS.len();
            let mut mode_arg = "both".to_string();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--seeds" => {
                        if let Some(v) = args.get(i + 1) {
                            seed_count = v.parse::<usize>().unwrap_or(DEFAULT_SEEDS.len()).max(1);
                            i += 1;
                        }
                    }
                    "--mode" => {
                        if let Some(v) = args.get(i + 1) {
                            mode_arg = v.clone();
                            i += 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            let seeds: Vec<u64> = (0..seed_count)
                .map(|idx| {
                    DEFAULT_SEEDS
                        .get(idx)
                        .copied()
                        .unwrap_or_else(|| 1000 + (idx as u64) * 17)
                })
                .collect();
            let modes = match mode_arg.as_str() {
                "offline" => vec![SimMode::FrozenOffline],
                "growth" => vec![SimMode::CorpusGrowth],
                _ => vec![SimMode::FrozenOffline, SimMode::CorpusGrowth],
            };
            let report = run_multi_seed_suite(&seeds, &modes);
            let json = report.to_json();
            if pretty {
                println!("{}", json.to_pretty_json());
            } else {
                println!("{}", json.to_compact_json());
            }
        }
        "repro-deadlock" => {
            let mut seed = 101u64;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--seed" {
                    if let Some(v) = args.get(i + 1) {
                        seed = v.parse::<u64>().unwrap_or(101);
                        i += 1;
                    }
                }
                i += 1;
            }
            let telemetry = run_forced_deadlock_repro(seed);
            let json = telemetry.to_json();
            if pretty {
                println!("{}", json.to_pretty_json());
            } else {
                println!("{}", json.to_compact_json());
            }
        }
        other => {
            eprintln!(
                "unknown subcommand '{other}'. expected: run | preview | core-rpc | repro-deadlock (or pass --preview-pack <PATH>)"
            );
            std::process::exit(2);
        }
    }
}

fn run_preview_cli(args: &[String], pretty: bool) -> anyhow::Result<()> {
    let mut pack_path: Option<PathBuf> = None;
    let mut seeds: Vec<u64> = vec![1, 2, 3, 4, 5];
    let mut days = 35u64;
    let mut out_path: Option<PathBuf> = None;
    let mut state_db_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preview-pack" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--preview-pack requires a path"))?;
                pack_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--seeds" => {
                let v = args.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("--seeds requires comma-separated u64 values")
                })?;
                seeds = parse_seed_list(v)?;
                i += 1;
            }
            "--days" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--days requires an integer"))?;
                days = v
                    .parse::<u64>()
                    .map_err(|e| anyhow::anyhow!("invalid --days value {v:?}: {e}"))?
                    .max(1);
                i += 1;
            }
            "--out" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--out requires a path"))?;
                out_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--state-db-dir" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--state-db-dir requires a directory path"))?;
                state_db_dir = Some(PathBuf::from(v));
                i += 1;
            }
            "--pretty" => {}
            unknown => anyhow::bail!("unknown argument {unknown:?} in preview mode"),
        }
        i += 1;
    }

    let pack_path =
        pack_path.ok_or_else(|| anyhow::anyhow!("preview mode requires --preview-pack <PATH>"))?;
    let report = run_real_preview_suite(&pack_path, &seeds, days, state_db_dir.as_deref())?;
    let encoded = if pretty || out_path.is_some() {
        serde_json::to_string_pretty(&report)?
    } else {
        serde_json::to_string(&report)?
    };

    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(&path, format!("{encoded}\n"))?;
    } else {
        println!("{encoded}");
    }
    Ok(())
}

fn parse_seed_list(raw: &str) -> anyhow::Result<Vec<u64>> {
    let mut seeds = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = trimmed
            .parse::<u64>()
            .map_err(|e| anyhow::anyhow!("invalid seed {trimmed:?}: {e}"))?;
        seeds.push(val);
    }
    if seeds.is_empty() {
        anyhow::bail!("--seeds must contain at least one integer");
    }
    Ok(seeds)
}

fn run_core_rpc_cli(args: &[String], pretty: bool) -> anyhow::Result<()> {
    let mut pack_path: Option<PathBuf> = None;
    let mut mode_arg = "both".to_string();
    let mut activity_arg = "mixed".to_string();
    let mut growth_holdback_per_batch = 1usize;
    let mut rpc_stdio = false;
    let mut kg_bin: Option<PathBuf> = None;
    let mut seeds: Vec<u64> = vec![1, 2, 3, 4, 5];
    let mut days = 35u64;
    let mut jobs = default_core_rpc_jobs();
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preview-pack" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--preview-pack requires a path"))?;
                pack_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--mode" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--mode requires offline|growth|both"))?;
                mode_arg = v.clone();
                i += 1;
            }
            "--activity" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--activity requires sentence|vocab|mixed"))?;
                activity_arg = v.clone();
                i += 1;
            }
            "--growth-holdback-per-batch" => {
                let v = args.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("--growth-holdback-per-batch requires an integer")
                })?;
                growth_holdback_per_batch = v.parse::<usize>()?;
                i += 1;
            }
            "--rpc-stdio" => {
                rpc_stdio = true;
            }
            "--kg-bin" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--kg-bin requires a path"))?;
                kg_bin = Some(PathBuf::from(v));
                i += 1;
            }
            "--seeds" => {
                let v = args.get(i + 1).ok_or_else(|| {
                    anyhow::anyhow!("--seeds requires comma-separated u64 values")
                })?;
                seeds = parse_seed_list(v)?;
                i += 1;
            }
            "--days" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--days requires an integer"))?;
                days = v.parse::<u64>()?.max(1);
                i += 1;
            }
            "--jobs" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--jobs requires a positive integer"))?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|e| anyhow::anyhow!("invalid --jobs value {v:?}: {e}"))?;
                if parsed == 0 {
                    anyhow::bail!("--jobs must be >= 1");
                }
                jobs = parsed;
                i += 1;
            }
            "--out" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--out requires a path"))?;
                out_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--pretty" => {}
            unknown => anyhow::bail!("unknown argument {unknown:?} in core-rpc mode"),
        }
        i += 1;
    }

    let pack_path =
        pack_path.ok_or_else(|| anyhow::anyhow!("core-rpc mode requires --preview-pack <PATH>"))?;
    let modes = match mode_arg.as_str() {
        "offline" => vec![SimMode::FrozenOffline],
        "growth" => vec![SimMode::CorpusGrowth],
        "both" => vec![SimMode::FrozenOffline, SimMode::CorpusGrowth],
        other => anyhow::bail!("invalid --mode {other:?}; expected offline|growth|both"),
    };
    let activity_mode = match activity_arg.as_str() {
        "sentence" => StudyActivityMode::SentenceProduction,
        "vocab" => StudyActivityMode::VocabStandalone,
        "mixed" => StudyActivityMode::MixedInterleaved,
        other => anyhow::bail!("invalid --activity {other:?}; expected sentence|vocab|mixed"),
    };
    let stdio_bin = if rpc_stdio {
        Some(kg_bin.unwrap_or_else(|| PathBuf::from("kg")))
    } else {
        None
    };

    let report = run_core_rpc_suite_with_jobs(
        &pack_path,
        &modes,
        activity_mode,
        &seeds,
        days,
        growth_holdback_per_batch,
        stdio_bin.as_deref(),
        jobs,
    )?;
    let encoded = if pretty || out_path.is_some() {
        serde_json::to_string_pretty(&report)?
    } else {
        serde_json::to_string(&report)?
    };
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(&path, format!("{encoded}\n"))?;
    } else {
        println!("{encoded}");
    }
    Ok(())
}
