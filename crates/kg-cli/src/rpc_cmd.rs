use std::io;
use std::path::PathBuf;

use clap::Args;
use kg_cli::serve::EngineKind;
use kg_rpc::{
    serve_stdio, AuthContext, CoreSessionEngine, FixedClock, RpcDispatcher, SessionEngine,
    SymbolicFixtureEngine, SystemClock,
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

    /// Opt-in monotonic virtual clock start timestamp in Unix ms (test/playtest only; disabled in `kg serve`).
    #[arg(long = "virtual-clock-ms", value_name = "MS", allow_hyphen_values = true)]
    pub virtual_clock_ms: Option<i64>,
}

pub fn admin_inspector_opt_in(flag: bool) -> bool {
    flag || std::env::var("KOTOGRAM_ADMIN_INSPECTOR").is_ok_and(|v| v == "1")
}

/// Validates `--profile` and `--virtual-clock-ms` before opening packs or state stores.
pub fn validate_common(args: &RpcArgs) -> Result<String, &'static str> {
    let profile_id = match &args.profile {
        Some(profile) => profile.clone(),
        None => std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned()),
    };
    if profile_id.trim().is_empty() {
        return Err("profile id must not be empty");
    }
    if let Some(ms) = args.virtual_clock_ms {
        if ms < 0 {
            return Err("virtual clock must be non-negative");
        }
    }
    Ok(profile_id)
}

/// Serves stdio NDJSON JSON-RPC 2.0 using the provided `SessionEngine`.
pub fn serve_with_engine<E: SessionEngine>(args: RpcArgs, engine: E) -> Result<(), &'static str> {
    let profile_id = validate_common(&args)?;
    let admin_inspector = admin_inspector_opt_in(args.enable_admin_inspector);
    let store = RedbEventStore::open(&args.state_db).map_err(|_| "failed to open state store")?;
    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let outcome = match args.virtual_clock_ms {
        Some(initial_ms) => {
            let dispatcher = RpcDispatcher::new(store, engine, FixedClock::new(initial_ms))
                .with_admin_inspector(admin_inspector)
                .with_virtual_clock(true)
                .with_strict_server(args.strict_server);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
        None => {
            let dispatcher = RpcDispatcher::new(store, engine, SystemClock)
                .with_admin_inspector(admin_inspector)
                .with_strict_server(args.strict_server);
            serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        }
    };
    outcome.map_err(|_| "stdio transport I/O error")
}

/// Runs the stdio NDJSON JSON-RPC 2.0 loop.
///
/// Returns only static, sanitized failure categories (`GAP-08`) so `kg rpc` never
/// echoes prompt, answer, LP, or local filesystem path details on stderr.
pub fn run(args: RpcArgs) -> Result<(), &'static str> {
    match args.engine {
        EngineKind::Core => serve_with_engine(args, CoreSessionEngine::default()),
        EngineKind::Symbolic => serve_with_engine(args, SymbolicFixtureEngine),
    }
}
