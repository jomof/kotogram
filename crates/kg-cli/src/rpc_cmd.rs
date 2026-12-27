use std::io;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use kg_rpc::{AuthContext, RpcDispatcher, SymbolicFixtureEngine, SystemClock};
use kg_store::RedbEventStore;

#[derive(Debug, Args)]
pub struct RpcArgs {
    /// Path to the private `redb` learner state database (must be outside any Git repository).
    #[arg(long = "state-db", alias = "db", value_name = "PATH")]
    pub state_db: PathBuf,

    /// Local learner profile ID (defaults to `KOTOGRAM_PROFILE_ID` or `"local"`).
    #[arg(long, value_name = "ID")]
    pub profile: Option<String>,
}

pub fn run(args: RpcArgs) -> Result<()> {
    let profile_id = match args.profile {
        Some(profile) => profile,
        None => std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned()),
    };
    if profile_id.trim().is_empty() {
        bail!("--profile (or KOTOGRAM_PROFILE_ID) must not be empty");
    }

    let store = RedbEventStore::open(&args.state_db).with_context(|| {
        format!(
            "failed to open learner state database {}",
            args.state_db.display()
        )
    })?;

    let dispatcher = RpcDispatcher::new(store, SymbolicFixtureEngine, SystemClock);
    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    kg_rpc::stdio::serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())
        .context("kg rpc stdio transport failed")?;
    Ok(())
}
