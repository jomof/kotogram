#![forbid(unsafe_code)]

mod audit;
mod corpus;
mod pack_compiler;
mod play;
mod rpc_cmd;
mod staged;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use kg_cli::{preview, serve};
use kg_rpc::PackLoadError;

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

#[derive(Debug, Args)]
struct RpcCliArgs {
    #[command(flatten)]
    base: rpc_cmd::RpcArgs,

    /// Path to a `kotogram-dev-preview/v1` JSON pack (requires `--engine core`).
    #[arg(long, value_name = "PATH")]
    pack: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Emit an honest `kotogram-scorecard/v1` report (read-only; no self-certification).
    Audit(Box<audit::AuditArgs>),
    /// Manage digest-verified corpus bootstrap, ticket planning, staging ingest, and promotion.
    Corpus(corpus::CorpusArgs),
    /// Run the minimal cross-level smoke loop using ONLY `symbolic_fixture` test data (0 rubric pts).
    Play(play::PlayArgs),
    /// Serve NDJSON JSON-RPC 2.0 over stdio backed by a `redb` event store outside Git.
    Rpc(RpcCliArgs),
    /// Serve the standalone `<kg-play>` web shell and authenticated JSON-RPC 2.0 over loopback HTTP.
    Serve(serve::ServeArgs),
}

fn run_rpc_with_pack(args: rpc_cmd::RpcArgs, pack_path: &Path) -> Result<(), &'static str> {
    let _ = rpc_cmd::validate_common(&args)?;
    if args.engine != serve::EngineKind::Core {
        return Err("--pack requires --engine core");
    }
    let engine = serve::load_pack_engine(pack_path).map_err(PackLoadError::static_message)?;
    rpc_cmd::serve_with_engine(args, engine)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Rpc(args) => {
            let outcome = match args.pack {
                Some(ref pack_path) => run_rpc_with_pack(args.base, pack_path),
                None => rpc_cmd::run(args.base),
            };
            return match outcome {
                Ok(()) => ExitCode::SUCCESS,
                Err(code_msg) => {
                    // GAP-08: emit only static, sanitized failure categories on stderr
                    // (never prompt, answer, LP, or local filesystem path details).
                    let _ = writeln!(io::stderr(), "{code_msg}");
                    ExitCode::FAILURE
                }
            };
        }
        Commands::Audit(args) => audit::run(*args),
        Commands::Corpus(args) => corpus::run(args),
        Commands::Play(args) => play::run(args),
        Commands::Serve(args) => serve::run(args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            // GAP-08: use alternate Display (`{err:#}`) instead of Debug (`{err:?}`)
            // so `anyhow` emits a concise single-line cause chain and never dumps a
            // Rust `Stack backtrace:` under `RUST_BACKTRACE=1` / `RUST_BACKTRACE=full`.
            let _ = writeln!(io::stderr(), "Error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
