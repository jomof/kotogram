use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use kg_contracts::{CorpusTicket, FixtureKind};
use kg_corpus::{
    CorpusHealth, CorpusService, DeploymentMode, EditionId, GenerationTicket, HoldoutEntry,
    HoldoutWall, NoveltyHistory, PromotionReport, SnapshotDigest, SnapshotPolicy,
    StarterPackReview, StarterPackTarget,
};
use serde::de::DeserializeOwned;
use serde::Serialize;

#[derive(Debug, Args)]
pub struct CorpusArgs {
    #[command(subcommand)]
    pub command: CorpusCommand,
}

#[derive(Debug, Subcommand)]
pub enum CorpusCommand {
    /// Initialize an empty version-0 corpus directory in `bootstrap_growth` mode.
    Init {
        /// Directory where digest-verified corpus artifacts will be stored.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// Content edition ID (e.g. `unratified-sym-0` or `v1.0.0`).
        #[arg(long, value_name = "EDITION")]
        edition: String,

        /// Allow `symbolic_fixture` candidates (0 rubric points). Defaults to `production_only`.
        #[arg(long)]
        allow_symbolic_fixtures: bool,

        /// Optional JSON array of `HoldoutEntry` records to seed the holdout wall.
        #[arg(long, value_name = "PATH")]
        holdout: Option<PathBuf>,
    },

    /// Plan starter-pack targets in `bootstrap_growth` mode and emit privacy-safe tickets.
    Plan {
        /// Existing corpus state directory.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// JSON array of `StarterPackTarget` specifications.
        #[arg(long, value_name = "PATH")]
        targets: PathBuf,

        /// Optional edition digest embedded in emitted `kg-contracts` `CorpusTicket` records.
        #[arg(long, value_name = "DIGEST")]
        edition_digest: Option<String>,

        /// Optional Unix epoch millisecond timestamp for deterministic `CorpusTicket` emission.
        #[arg(long, value_name = "MS")]
        created_at_ms: Option<i64>,
    },

    /// Submit and independently review starter-pack draft candidates from JSON.
    Ingest {
        /// Existing corpus state directory.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// JSON array of `StarterPackReview` records.
        #[arg(long, value_name = "PATH")]
        reviews: PathBuf,
    },

    /// Promote approved staged drafts into a new immutable snapshot version.
    Promote {
        /// Existing corpus state directory.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// Transition to `production_serve` after verifying at least one approved sentence exists.
        #[arg(long)]
        enter_production: bool,
    },

    /// Read-only selection check against a persisted corpus directory (does not write state).
    Select {
        /// Existing corpus state directory.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// JSON file containing a single `StarterPackTarget`.
        #[arg(long, value_name = "PATH")]
        target: PathBuf,

        /// Deployment mode used when loading the persisted snapshot.
        #[arg(long, value_enum, default_value_t = CliDeploymentMode::ProductionServe)]
        mode: CliDeploymentMode,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliDeploymentMode {
    BootstrapGrowth,
    ProductionServe,
}

impl From<CliDeploymentMode> for DeploymentMode {
    fn from(value: CliDeploymentMode) -> Self {
        match value {
            CliDeploymentMode::BootstrapGrowth => Self::BootstrapGrowth,
            CliDeploymentMode::ProductionServe => Self::ProductionServe,
        }
    }
}

#[derive(Debug, Serialize)]
struct InitOutput {
    dir: String,
    edition: EditionId,
    policy: SnapshotPolicy,
    deployment_mode: DeploymentMode,
    snapshot_version: u64,
    snapshot_digest: SnapshotDigest,
    approved_count: usize,
    holdout_count: usize,
    health: CorpusHealth,
}

#[derive(Debug, Serialize)]
struct PlanOutput {
    newly_created: usize,
    deduplicated: usize,
    already_covered: usize,
    tickets: Vec<GenerationTicket>,
    contract_tickets: Vec<CorpusTicket>,
    snapshot_version: u64,
    snapshot_digest: SnapshotDigest,
    health: CorpusHealth,
}

#[derive(Debug, Serialize)]
struct PromoteOutput {
    promotion: PromotionReport,
    deployment_mode: DeploymentMode,
    health: CorpusHealth,
    snapshot_version: u64,
    snapshot_digest: SnapshotDigest,
    approved_count: usize,
}

pub fn run(args: CorpusArgs) -> Result<()> {
    match args.command {
        CorpusCommand::Init {
            dir,
            edition,
            allow_symbolic_fixtures,
            holdout,
        } => run_init(&dir, &edition, allow_symbolic_fixtures, holdout.as_deref()),
        CorpusCommand::Plan {
            dir,
            targets,
            edition_digest,
            created_at_ms,
        } => run_plan(&dir, &targets, edition_digest.as_deref(), created_at_ms),
        CorpusCommand::Ingest { dir, reviews } => run_ingest(&dir, &reviews),
        CorpusCommand::Promote {
            dir,
            enter_production,
        } => run_promote(&dir, enter_production),
        CorpusCommand::Select { dir, target, mode } => run_select(&dir, &target, mode.into()),
    }
}

fn run_init(
    dir: &Path,
    edition: &str,
    allow_symbolic_fixtures: bool,
    holdout_path: Option<&Path>,
) -> Result<()> {
    let validated_edition =
        kg_contracts::EditionId::new(edition).context("invalid --edition identifier")?;
    let policy = if allow_symbolic_fixtures {
        SnapshotPolicy::AllowSymbolicFixtures
    } else {
        SnapshotPolicy::ProductionOnly
    };
    let holdout_wall = match holdout_path {
        Some(path) => {
            let entries: Vec<HoldoutEntry> = read_json(path, "holdout entries")?;
            HoldoutWall::from_entries(entries)
        }
        None => HoldoutWall::new(),
    };
    let holdout_count = holdout_wall.len();

    let service = CorpusService::bootstrap_empty(
        EditionId::new(validated_edition.as_str()),
        policy,
        holdout_wall,
    )
    .context("failed to initialize empty corpus service")?;
    service
        .save_to_dir(dir)
        .with_context(|| format!("failed to save corpus directory {}", dir.display()))?;

    let snapshot = service.snapshot();
    print_json(&InitOutput {
        dir: dir.display().to_string(),
        edition: snapshot.edition().clone(),
        policy: snapshot.policy(),
        deployment_mode: service.deployment_mode(),
        snapshot_version: snapshot.version(),
        snapshot_digest: snapshot.digest().clone(),
        approved_count: snapshot.len(),
        holdout_count,
        health: service.diagnose_health(),
    })
}

fn run_plan(
    dir: &Path,
    targets_path: &Path,
    edition_digest: Option<&str>,
    created_at_ms: Option<i64>,
) -> Result<()> {
    let targets: Vec<StarterPackTarget> = read_json(targets_path, "starter-pack targets")?;
    let mut service = CorpusService::load_from_dir(dir, DeploymentMode::BootstrapGrowth)
        .with_context(|| format!("failed to load corpus directory {}", dir.display()))?;
    let batch = service
        .request_starter_pack(&targets)
        .context("failed to plan starter-pack targets")?;

    let fixture_kind = match service.snapshot().policy() {
        SnapshotPolicy::AllowSymbolicFixtures => FixtureKind::SymbolicFixture,
        SnapshotPolicy::ProductionOnly => FixtureKind::Production,
    };
    let timestamp_ms = created_at_ms.unwrap_or_else(current_utc_ms);
    let mut contract_tickets = Vec::with_capacity(batch.tickets.len());
    for ticket in &batch.tickets {
        contract_tickets.push(
            ticket
                .to_contract_ticket(edition_digest, fixture_kind, timestamp_ms)
                .with_context(|| format!("failed to map ticket {} to kg-contracts", ticket.id))?,
        );
    }

    service
        .save_to_dir(dir)
        .with_context(|| format!("failed to save corpus directory {}", dir.display()))?;

    let snapshot = service.snapshot();
    print_json(&PlanOutput {
        newly_created: batch.newly_created,
        deduplicated: batch.deduplicated,
        already_covered: batch.already_covered,
        tickets: batch.tickets,
        contract_tickets,
        snapshot_version: snapshot.version(),
        snapshot_digest: snapshot.digest().clone(),
        health: service.diagnose_health(),
    })
}

fn run_ingest(dir: &Path, reviews_path: &Path) -> Result<()> {
    let reviews: Vec<StarterPackReview> = read_json(reviews_path, "starter-pack reviews")?;
    let mut service = CorpusService::load_from_dir(dir, DeploymentMode::BootstrapGrowth)
        .with_context(|| format!("failed to load corpus directory {}", dir.display()))?;
    let report = service
        .ingest_starter_pack_drafts(reviews)
        .context("failed to ingest starter-pack drafts")?;
    service
        .save_to_dir(dir)
        .with_context(|| format!("failed to save corpus directory {}", dir.display()))?;

    print_json(&report)
}

fn run_promote(dir: &Path, enter_production: bool) -> Result<()> {
    let mut service = CorpusService::load_from_dir(dir, DeploymentMode::BootstrapGrowth)
        .with_context(|| format!("failed to load corpus directory {}", dir.display()))?;
    let (promotion, health) = if enter_production {
        service
            .finalize_bootstrap_to_production()
            .context("failed to finalize bootstrap corpus into production_serve")?
    } else {
        let report = service
            .promote_staged()
            .context("failed to promote staged drafts")?;
        let health = service.diagnose_health();
        (report, health)
    };
    service
        .save_to_dir(dir)
        .with_context(|| format!("failed to save corpus directory {}", dir.display()))?;

    let snapshot = service.snapshot();
    print_json(&PromoteOutput {
        promotion,
        deployment_mode: service.deployment_mode(),
        health,
        snapshot_version: snapshot.version(),
        snapshot_digest: snapshot.digest().clone(),
        approved_count: snapshot.len(),
    })
}

fn run_select(dir: &Path, target_path: &Path, mode: DeploymentMode) -> Result<()> {
    let target: StarterPackTarget = read_json(target_path, "selection target")?;
    let mut service = CorpusService::load_from_dir(dir, mode)
        .with_context(|| format!("failed to load corpus directory {}", dir.display()))?;
    let outcome = service
        .select_or_request(
            &target.anchor_lp,
            &[],
            &target.allowed_support,
            &target.forbidden_untaught,
            &target.constraints,
            &NoveltyHistory::new(),
        )
        .context("failed to select sentence for target")?;
    print_json(&outcome)
}

fn read_json<T: DeserializeOwned>(path: &Path, label: &str) -> Result<T> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read {label} from {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {label} JSON from {}", path.display()))
}

fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn current_utc_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
