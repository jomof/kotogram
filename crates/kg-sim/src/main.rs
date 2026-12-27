//! CLI entrypoint for `kg-sim` virtual-clock self-play harness.
//!
//! Usage:
//!   kg-sim run [--seeds N] [--mode offline|growth|both] [--pretty]
//!   kg-sim repro-deadlock [--seed S] [--pretty]

use kg_sim::driver::{run_forced_deadlock_repro, run_multi_seed_suite, DEFAULT_SEEDS};
use kg_sim::protocol::SimMode;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("run");
    let pretty = args.iter().any(|a| a == "--pretty");

    match cmd {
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
            eprintln!("unknown subcommand '{other}'. expected: run | repro-deadlock");
            std::process::exit(2);
        }
    }
}
