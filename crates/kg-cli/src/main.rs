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
use kg_rpc::{serve_stdio, AuthContext, PackLoadError, RpcDispatcher, SystemClock};
use kg_store::RedbEventStore;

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
    let profile_id = match args.profile {
        Some(profile) => profile,
        None => std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned()),
    };
    if profile_id.trim().is_empty() {
        return Err("profile id must not be empty");
    }
    if args.engine != serve::EngineKind::Core {
        return Err("--pack requires --engine core");
    }
    let admin_inspector = rpc_cmd::admin_inspector_opt_in(args.enable_admin_inspector);
    let engine = serve::load_pack_engine(pack_path).map_err(PackLoadError::static_message)?;
    let store = RedbEventStore::open(&args.state_db).map_err(|_| "failed to open state store")?;
    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let dispatcher = RpcDispatcher::new(store, engine, SystemClock)
        .with_admin_inspector(admin_inspector)
        .with_strict_server(args.strict_server);
    serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        .map_err(|_| "stdio transport I/O error")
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
