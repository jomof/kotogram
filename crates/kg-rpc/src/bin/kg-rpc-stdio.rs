use std::io;
use std::path::PathBuf;

use kg_rpc::{AuthContext, RpcDispatcher, SymbolicFixtureEngine, SystemClock, serve_stdio};
use kg_store::RedbEventStore;

/// Minimal standalone stdio JSON-RPC 2.0 entrypoint (reference harness for `kg rpc`).
///
/// Usage:
///   kg-rpc-stdio --db <path-outside-git-repo> [--profile <id>]
///   kg-rpc-stdio --in-memory [--profile <id>]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut db_path: Option<PathBuf> = None;
    let mut in_memory = false;
    let mut profile_id = std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned());

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--db" => {
                db_path = Some(PathBuf::from(
                    args.next().ok_or("missing path after --db")?,
                ));
            }
            "--in-memory" => {
                in_memory = true;
            }
            "--profile" => {
                profile_id = args.next().ok_or("missing value after --profile")?;
            }
            other => {
                return Err(format!("unknown argument: {other}").into());
            }
        }
    }

    let store = if in_memory {
        RedbEventStore::in_memory()?
    } else {
        let path = db_path.ok_or("must pass --db <path> or --in-memory")?;
        RedbEventStore::open(path)?
    };

    let dispatcher = RpcDispatcher::new(store, SymbolicFixtureEngine, SystemClock);
    let auth = AuthContext::new(profile_id);
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_stdio(&dispatcher, &auth, stdin.lock(), stdout.lock())?;
    Ok(())
}
