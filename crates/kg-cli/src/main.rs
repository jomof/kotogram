#![forbid(unsafe_code)]

mod audit;
mod corpus;
mod play;
mod rpc_cmd;

use anyhow::Result;
use clap::{Parser, Subcommand};
use kg_cli::{preview, serve};

#[derive(Debug, Parser)]
#[command(
    name = "kg",
    version,
    about = "Kotogram pure-Rust CLI (audit, symbolic_fixture play, corpus lifecycle, stdio RPC, HTTP serve)."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Emit an honest `kotogram-scorecard/v1` report (read-only; no self-certification).
    Audit(audit::AuditArgs),
    /// Manage digest-verified corpus bootstrap, ticket planning, staging ingest, and promotion.
    Corpus(corpus::CorpusArgs),
    /// Run the minimal cross-level smoke loop using ONLY `symbolic_fixture` test data (0 rubric pts).
    Play(play::PlayArgs),
    /// Serve NDJSON JSON-RPC 2.0 over stdio backed by a `redb` event store outside Git.
    Rpc(rpc_cmd::RpcArgs),
    /// Serve the standalone `<kg-play>` web shell and authenticated JSON-RPC 2.0 over loopback HTTP.
    Serve(serve::ServeArgs),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Audit(args) => audit::run(args),
        Commands::Corpus(args) => corpus::run(args),
        Commands::Play(args) => play::run(args),
        Commands::Rpc(args) => rpc_cmd::run(args),
        Commands::Serve(args) => serve::run(args),
    }
}
