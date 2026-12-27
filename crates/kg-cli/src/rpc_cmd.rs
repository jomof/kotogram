use std::io;
use std::path::PathBuf;

use clap::Args;
use kg_cli::serve::EngineKind;
use kg_rpc::{
    serve_stdio, AuthContext, CoreSessionEngine, RpcDispatcher, SymbolicFixtureEngine, SystemClock,
};
use kg_store::RedbEventStore;

#[derive(Debug, Args)]
pub struct RpcArgs {
    /// Path to the private `redb` learner state database (must be outside any Git repository).
    #[arg(long = "state-db", alias = "db", value_name = "PATH")]
    pub state_db: PathBuf,

    /// Local learner profile ID (defaults to `KOTOGRAM_PROFILE_ID` or `"local"`).
    #[arg(long, value_name = "ID")]
    pub profile: Option<String>,

    /// Session engine backend (`core` or `symbolic`).
    #[arg(long, value_enum, value_name = "ENGINE", default_value_t = EngineKind::Core)]
    pub engine: EngineKind,
}

/// Runs the stdio NDJSON JSON-RPC 2.0 loop.
///
/// Returns only static, sanitized failure categories (`GAP-08`) so `kg rpc` never
/// echoes prompt, answer, LP, or local filesystem path details on stderr.
pub fn run(args: RpcArgs) -> Result<(), &'static str> {
    let profile_id = match args.profile {
        Some(profile) => profile,
        None => std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned()),
    };
    if profile_id.trim().is_empty() {
        return Err("profile id must not be empty");
    }

    let store = RedbEventStore::open(&args.state_db).map_err(|_| "failed to open state store")?;
    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    match args.engine {
        EngineKind::Core => {
            let dispatcher = RpcDispatcher::new(store, CoreSessionEngine::default(), SystemClock);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
        EngineKind::Symbolic => {
            let dispatcher = RpcDispatcher::new(store, SymbolicFixtureEngine, SystemClock);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
    }
    .map_err(|_| "stdio transport I/O error")
}
