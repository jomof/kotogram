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

    /// Opt in to internal `admin.srs_inspector` stdio RPC (fail-closed by default).
    #[arg(long)]
    pub enable_admin_inspector: bool,

    /// Disable `wasm_batch` client grading/batching and enforce `strict_server` mode.
    #[arg(long)]
    pub strict_server: bool,
}

pub fn admin_inspector_opt_in(flag: bool) -> bool {
    flag || std::env::var("KOTOGRAM_ADMIN_INSPECTOR").is_ok_and(|v| v == "1")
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

    let admin_inspector = admin_inspector_opt_in(args.enable_admin_inspector);
    let store = RedbEventStore::open(&args.state_db).map_err(|_| "failed to open state store")?;
    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    match args.engine {
        EngineKind::Core => {
            let dispatcher = RpcDispatcher::new(store, CoreSessionEngine::default(), SystemClock)
                .with_admin_inspector(admin_inspector)
                .with_strict_server(args.strict_server);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
        EngineKind::Symbolic => {
            let dispatcher = RpcDispatcher::new(store, SymbolicFixtureEngine, SystemClock)
                .with_admin_inspector(admin_inspector)
                .with_strict_server(args.strict_server);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
    }
    .map_err(|_| "stdio transport I/O error")
}
