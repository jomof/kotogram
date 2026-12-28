#![forbid(unsafe_code)]

use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use kg_rpc::{
    AuthContext, CoreSessionEngine, RpcDispatcher, SymbolicFixtureEngine, SystemClock, serve_stdio,
};
use kg_store::RedbEventStore;

enum EngineKind {
    Symbolic,
    Core,
}

/// Minimal standalone stdio JSON-RPC 2.0 entrypoint (reference harness for `kg rpc`).
///
/// Usage:
///   kg-rpc-stdio --db <path-outside-git-repo> [--profile <id>] [--engine symbolic|core]
///   kg-rpc-stdio --in-memory [--profile <id>] [--engine symbolic|core]
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(code_msg) => {
            // GAP-08: emit only static, sanitized failure categories on stderr
            // (never prompt, answer, LP, or local filesystem path details).
            let _ = io::Write::write_all(&mut io::stderr(), format!("{code_msg}\n").as_bytes());
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(1);
    let mut db_path: Option<PathBuf> = None;
    let mut in_memory = false;
    let mut profile_id =
        std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned());
    let mut engine_kind = EngineKind::Symbolic;
    let mut enable_admin_inspector =
        std::env::var("KOTOGRAM_ADMIN_INSPECTOR").is_ok_and(|v| v == "1");

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--db" => {
                db_path = Some(PathBuf::from(args.next().ok_or("missing path after --db")?));
            }
            "--in-memory" => {
                in_memory = true;
            }
            "--profile" => {
                profile_id = args.next().ok_or("missing value after --profile")?;
            }
            "--engine" => {
                let value = args.next().ok_or("missing value after --engine")?;
                engine_kind = match value.as_str() {
                    "symbolic" => EngineKind::Symbolic,
                    "core" => EngineKind::Core,
                    _ => return Err("invalid --engine value (expected 'symbolic' or 'core')"),
                };
            }
            "--enable-admin-inspector" => {
                enable_admin_inspector = true;
            }
            _ => {
                return Err("unknown argument");
            }
        }
    }

    if profile_id.trim().is_empty() {
        return Err("profile id must not be empty");
    }

    let store = if in_memory {
        RedbEventStore::in_memory().map_err(|_| "failed to open in-memory state store")?
    } else {
        let path = db_path.ok_or("must pass --db <path> or --in-memory")?;
        RedbEventStore::open(path).map_err(|_| "failed to open state store")?
    };

    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    match engine_kind {
        EngineKind::Symbolic => {
            let dispatcher = RpcDispatcher::new(store, SymbolicFixtureEngine, SystemClock)
                .with_admin_inspector(enable_admin_inspector);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
        EngineKind::Core => {
            let dispatcher =
                RpcDispatcher::new(store, CoreSessionEngine::symbolic_smoke(), SystemClock)
                    .with_admin_inspector(enable_admin_inspector);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
    }
    .map_err(|_| "stdio transport I/O error")
}
