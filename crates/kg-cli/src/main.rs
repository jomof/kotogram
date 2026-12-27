mod audit;
mod play;
mod preview;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "kg",
    version,
    about = "Kotogram pure-Rust CLI (baseline audit & symbolic_fixture smoke loop)."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Emit an honest `kotogram-scorecard/v1` baseline report (read-only; no self-certification).
    Audit(audit::AuditArgs),
    /// Run the minimal cross-level smoke loop using ONLY `symbolic_fixture` test data (0 rubric pts).
    Play(play::PlayArgs),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Audit(args) => audit::run(args),
        Commands::Play(args) => play::run(args),
    }
}
