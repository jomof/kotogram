use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use kg_contracts::{normalize_sha256, sha256_hex, CorpusTicket, FixtureKind};
use kg_corpus::freq::{
    audit_utility_artifacts_provenance, rank_and_partition_vocab,
    rank_and_partition_vocab_with_provenance, rank_and_partition_vocab_with_provenance_and_rule,
    rank_and_partition_vocab_with_rule, validate_utility_artifact_no_raw_text, AuditTier,
    FreqEngineConfig, FreqError, FrequencySourceProvenance, LpFrequencyInput, LpUtilityArtifact,
    SensitivityGridReport, LP_UTILITY_SCHEMA,
};
use kg_corpus::grammar_obligations::{
    is_valid_morph_cell_id, parse_and_validate_grammar_obligations_json,
    scan_grammar_json_for_embedded_payloads, verify_disjoint_strata, GrammarKindCounts,
    GrammarObligationViolation, GrammarObligationsManifest, GrammarStagingInventorySnapshot,
    GrammarStratumCounts, LegacyCrosswalkAccountability,
};
use kg_corpus::obligations::{
    is_vocab_kind, parse_and_validate_vocab_obligations_json,
    parse_and_validate_vocab_obligations_json_with_repo_root, scan_json_for_embedded_payloads,
    verify_disjoint_buckets, EditionStatus, ObligationViolation, TierPartitionRule,
    VocabObligationsManifest, VocabTier, VocabTierCounts,
};
use kg_corpus::{
    BootstrapIngestReport, CanonicalNeed, CorpusHealth, CorpusService, DeploymentMode,
    DraftCandidate, DraftId, EditionId, GenerationTicket, HoldoutEntry, HoldoutWall, LpId,
    NoveltyHistory, PromotionReport, ReviewChecklist, SentenceConstraints, SentenceId,
    SnapshotDigest, SnapshotPolicy, StarterPackReview, StarterPackTarget, TicketId, TicketReason,
    TicketStatus,
};
use kg_grade::{
    EvidenceKind as GradeEvidenceKind, GradeSession, LpId as GradeLpId, Realization, RealizationId,
    RealizationLattice, Register as GradeRegister, RegisterPolicy, SessionStatus, SlotId, SlotSpec,
    TurnOutcome,
};
use serde::de::{DeserializeOwned, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use kg_cli::{mistake_export, play_mine};

use crate::pack_compiler::{build_pack_to_file, BuildPackOptions};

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

    /// Export open `GenerationTicket`s as structured author-prompt JSON with LP constraints (zero PII).
    Tickets {
        /// Existing corpus state directory (read-only).
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// Optional destination path for the exported JSON document (refuses `.redb`).
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,

        /// Optional maximum number of open tickets to export (ordered by demand desc, seq asc, id asc).
        #[arg(long, value_name = "N")]
        limit: Option<usize>,

        /// Include tickets currently `in_staging` alongside strictly `open` tickets.
        #[arg(long)]
        include_in_staging: bool,
    },

    /// Fulfill an open `GenerationTicket` from a candidate draft + independent review JSON:
    /// enforces author != reviewer, ticket LP/constraint satisfaction, and `kg-grade` canonical
    /// verification, then runs `ingest` -> `promote` and emits a JSON report.
    Fulfill {
        /// Existing corpus state directory.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,

        /// Target ticket ID to fulfill (mutually exclusive with `--ticket-file`).
        #[arg(
            long,
            value_name = "ID",
            required_unless_present = "ticket_file",
            conflicts_with = "ticket_file"
        )]
        ticket: Option<String>,

        /// JSON file containing a `GenerationTicket`, exported author prompt, or `{"ticket_id": "..."}`.
        #[arg(
            long,
            value_name = "PATH",
            required_unless_present = "ticket",
            conflicts_with = "ticket"
        )]
        ticket_file: Option<PathBuf>,

        /// JSON file containing a `DraftCandidate` (or `{"candidate": ..., "lattice": ..., "canonical_input": ...}`).
        #[arg(long, value_name = "PATH")]
        draft: PathBuf,

        /// JSON file containing `{"reviewer_id": "...", "checklist": {...}}`.
        #[arg(long, value_name = "PATH")]
        review: PathBuf,

        /// Optional JSON file containing a `kg-grade` `RealizationLattice` for canonical verification.
        #[arg(long, value_name = "PATH")]
        lattice: Option<PathBuf>,

        /// Optional canonical input string fed to `kg-grade` (defaults to `draft.surface`).
        #[arg(long, value_name = "TEXT")]
        canonical_input: Option<String>,

        /// Transition to `production_serve` after promoting the fulfilled sentence.
        #[arg(long)]
        enter_production: bool,

        /// Optional destination path for the JSON report (refuses `.redb`).
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
    },

    /// Rank Row 3 vocabulary LPs, run the 7-point sensitivity grid, partition into 5 disjoint tiers,
    /// and write a deterministic `kotogram-lp-utility/v1` JSON artifact.
    RankVocab {
        /// Strictly typed JSON input file containing LP frequency counts and optional engine config.
        #[arg(long, value_name = "PATH")]
        input: PathBuf,

        /// Destination path for the canonical `kotogram-lp-utility/v1` JSON artifact (refuses `.redb`).
        #[arg(long, value_name = "PATH")]
        out: PathBuf,

        /// Optional deterministic PRNG seed overriding `config.seed`.
        #[arg(long, value_name = "U64")]
        seed: Option<u64>,

        /// Optional JSON file containing `FrequencySourceProvenance` to enforce D12
        /// source-rights and observation SHA-256 verification before ranking.
        #[arg(long, value_name = "PATH")]
        provenance: Option<PathBuf>,

        /// Optional repository root used with provenance to verify `docs/data-cards/*.md`
        /// digests and `LICENSING_CONSIDERATIONS.md` entries on disk.
        #[arg(long, value_name = "DIR")]
        repo_root: Option<PathBuf>,
    },

    /// Validate a Row 3 `VocabObligationsManifest` (and optional `kotogram-lp-utility/v1` artifact)
    /// fail-closed against schema, Row 2 boundary, disjoint cover, and raw-payload (`cap 59`) rules.
    AuditVocab {
        /// Path to a `kotogram-vocab-obligations/v1` JSON manifest.
        #[arg(long, value_name = "PATH")]
        manifest: PathBuf,

        /// Optional path to a `kotogram-lp-utility/v1` JSON artifact to validate and SHA-256 verify.
        #[arg(long, value_name = "PATH")]
        utility: Option<PathBuf>,

        /// Optional repository root used to verify `docs/data-cards/*.md` digests and
        /// `LICENSING_CONSIDERATIONS.md` entries on disk (`validate_with_repo_root`).
        #[arg(long, value_name = "DIR")]
        repo_root: Option<PathBuf>,
    },

    /// Compile staged `content.json` packs into a deterministic, `kg-grade`-verified
    /// `kotogram-dev-preview/v1` runtime pack JSON (refuses unratified drafts without
    /// `--allow-unratified` and refuses `.redb` output paths).
    BuildPack {
        /// Directory containing `<pack>/content.json` staged content packs.
        #[arg(long, value_name = "DIR")]
        staged_dir: PathBuf,

        /// Destination path for the compiled JSON pack (refuses `.redb`).
        #[arg(long, value_name = "PATH")]
        out: PathBuf,

        /// Explicitly allow compiling unratified drafts (always stamps `rubric_eligible: false`
        /// and `edition_id: "unratified"`).
        #[arg(long)]
        allow_unratified: bool,

        /// Optional edition identifier (must be omitted or `"unratified"` for unratified drafts).
        #[arg(long, value_name = "ID")]
        edition_id: Option<String>,

        /// Optional path to a `kotogram-prose-ruby/v1` JSON table for prose furigana
        /// (`explanation_ruby` / `hint_ruby`). Defaults to `<staged-dir>/prose-ruby.json`
        /// only when that file exists on disk.
        #[arg(long, value_name = "PATH")]
        prose_ruby: Option<PathBuf>,
    },

    /// Validate a Row 2 `GrammarObligationsManifest` fail-closed against duplicate keys,
    /// `cap 59` raw-payload firewall, disjoint strata cover, and optional live staged-pack,
    /// disposition, and Row 3 vocab-manifest cross-checks.
    AuditGrammar {
        /// Path to a `kotogram-grammar-obligations/v1` JSON manifest.
        #[arg(long, value_name = "PATH")]
        manifest: PathBuf,

        /// Optional staged directory (`<DIR>/*/lp-graph.json`) for live digest and inventory checks.
        #[arg(long, value_name = "DIR")]
        staged_dir: Option<PathBuf>,

        /// Optional dispositions directory (`<DIR>/*.json`) for live legacy-crosswalk checks.
        #[arg(long, value_name = "DIR")]
        dispositions_dir: Option<PathBuf>,

        /// Optional Row 3 `kotogram-vocab-obligations/v1` manifest for cross-row boundary checks.
        #[arg(long, value_name = "PATH")]
        vocab_manifest: Option<PathBuf>,
    },

    /// Export aggregated, strictly PII-free unexplained learner mistakes from `.redb` stores.
    ExportMistakes(mistake_export::ExportMistakesArgs),

    /// Mine offline play-session gaps (`anti_repetition`, `co_target_pairs`, `friction_hotspots`,
    /// and `mistakes_summary`) from `.redb` stores as strictly PII-free `kotogram-play-mine/v1` JSON.
    MinePlay(play_mine::MinePlayArgs),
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
        CorpusCommand::Tickets {
            dir,
            out,
            limit,
            include_in_staging,
        } => run_tickets(&dir, out.as_deref(), limit, include_in_staging),
        CorpusCommand::Fulfill {
            dir,
            ticket,
            ticket_file,
            draft,
            review,
            lattice,
            canonical_input,
            enter_production,
            out,
        } => run_fulfill(FulfillOptions {
            dir: &dir,
            ticket_id: ticket.as_deref(),
            ticket_file: ticket_file.as_deref(),
            draft_path: &draft,
            review_path: &review,
            lattice_path: lattice.as_deref(),
            canonical_input: canonical_input.as_deref(),
            enter_production,
            out_path: out.as_deref(),
        }),
        CorpusCommand::RankVocab {
            input,
            out,
            seed,
            provenance,
            repo_root,
        } => run_rank_vocab(
            &input,
            &out,
            seed,
            provenance.as_deref(),
            repo_root.as_deref(),
        ),
        CorpusCommand::AuditVocab {
            manifest,
            utility,
            repo_root,
        } => run_audit_vocab(&manifest, utility.as_deref(), repo_root.as_deref()),
        CorpusCommand::BuildPack {
            staged_dir,
            out,
            allow_unratified,
            edition_id,
            prose_ruby,
        } => run_build_pack(&staged_dir, &out, allow_unratified, edition_id, prose_ruby),
        CorpusCommand::AuditGrammar {
            manifest,
            staged_dir,
            dispositions_dir,
            vocab_manifest,
        } => run_audit_grammar(
            &manifest,
            staged_dir.as_deref(),
            dispositions_dir.as_deref(),
            vocab_manifest.as_deref(),
        ),
        CorpusCommand::ExportMistakes(export_args) => {
            mistake_export::run_export_mistakes(export_args)
        }
        CorpusCommand::MinePlay(mine_args) => play_mine::run_mine_play(mine_args),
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

const ROW2_PREFIXES: &[&str] = &["lp:disc.", "lp:gram.", "lp:morph.", "lp:exc.", "lp:reg."];

fn default_unratified_edition() -> String {
    kg_contracts::EditionId::UNRATIFIED.to_string()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RankVocabInput {
    #[serde(default = "default_unratified_edition")]
    edition: String,
    #[serde(default)]
    config: FreqEngineConfig,
    #[serde(default)]
    tier_partition_rule: Option<TierPartitionRule>,
    #[serde(default)]
    provenance: Option<FrequencySourceProvenance>,
    inputs: Vec<LpFrequencyInput>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LpUtilityBundle {
    schema: String,
    edition: String,
    rubric_eligible: bool,
    seed: u64,
    tier_counts: VocabTierCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provenance: Option<FrequencySourceProvenance>,
    sensitivity: SensitivityGridReport,
    artifacts: Vec<LpUtilityArtifact>,
}

#[derive(Debug, Serialize)]
struct RankVocabOutput {
    schema: &'static str,
    utility_artifact_sha256: String,
    lp_count: usize,
    tier_counts: VocabTierCounts,
    tail_count: u64,
    needs_sense_audit_count: usize,
    min_kendall_tau_b: Option<f64>,
    rubric_eligible: bool,
    provenance_verified: bool,
    repo_root_verified: bool,
}

#[derive(Debug, Serialize)]
struct AuditVocabOutput {
    passed: bool,
    edition_status: EditionStatus,
    rubric_eligible: bool,
    manifest_sha256: String,
    obligation_count: usize,
    tier_counts: VocabTierCounts,
    utility_sha256_verified: bool,
    repo_root_verified: bool,
}

struct DuplicateKeyGuard;

impl<'de> DeserializeSeed<'de> for DuplicateKeyGuard {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(DuplicateKeyVisitor)
    }
}

struct DuplicateKeyVisitor;

impl<'de> Visitor<'de> for DuplicateKeyVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_string<E>(self, _: String) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> std::result::Result<(), D::Error>
    where
        D: Deserializer<'de>,
    {
        DuplicateKeyGuard.deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element_seed(DuplicateKeyGuard)?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<(), A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key `{key}`"
                )));
            }
            map.next_value_seed(DuplicateKeyGuard)?;
        }
        Ok(())
    }
}

fn sanitize_single_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch.is_control() || ch == '\n' || ch == '\r' || ch == '\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn format_violations(violations: &[ObligationViolation]) -> String {
    const MAX_SHOWN: usize = 5;
    let shown: Vec<String> = violations
        .iter()
        .take(MAX_SHOWN)
        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| format!("{v:?}")))
        .collect();
    let joined = if violations.len() > MAX_SHOWN {
        format!(
            "{} (+{} more)",
            shown.join("; "),
            violations.len() - MAX_SHOWN
        )
    } else {
        shown.join("; ")
    };
    sanitize_single_line(&joined)
}

fn reject_duplicate_json_keys(raw: &str, label: &str) -> Result<()> {
    let mut de = serde_json::Deserializer::from_str(raw);
    DuplicateKeyGuard.deserialize(&mut de).map_err(|e| {
        anyhow!(
            "invalid {label} JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    de.end().map_err(|e| {
        anyhow!(
            "invalid {label} JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    Ok(())
}

fn scan_raw_json_for_payloads(raw: &str, label: &str) -> Result<serde_json::Value> {
    let value: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
        anyhow!(
            "invalid {label} JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    let payload_violations = scan_json_for_embedded_payloads(&value);
    if !payload_violations.is_empty() {
        bail!(
            "{label} failed raw-text payload firewall (cap 59; {} violation(s)): {}",
            payload_violations.len(),
            format_violations(&payload_violations)
        );
    }
    Ok(value)
}

fn is_redb_path(path: &Path) -> bool {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("redb"))
    {
        return true;
    }
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.to_ascii_lowercase().ends_with(".redb"))
}

fn ensure_safe_json_output_path(out_path: &Path) -> Result<()> {
    if is_redb_path(out_path) {
        bail!("refusing to create or overwrite .redb path");
    }
    if let Ok(target) = fs::read_link(out_path) {
        if is_redb_path(&target) {
            bail!("refusing to write through symlink targeting .redb path");
        }
    }
    if let Ok(canon) = fs::canonicalize(out_path) {
        if is_redb_path(&canon) {
            bail!("refusing to overwrite canonical .redb target");
        }
    }
    if out_path.is_dir() {
        bail!("--out path must be a file, not a directory");
    }
    Ok(())
}

fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

fn ensure_existing_dir(path: &Path, flag: &str) -> Result<()> {
    if !path.is_dir() {
        bail!("{flag} must be an existing directory");
    }
    Ok(())
}

fn load_frequency_provenance(path: &Path) -> Result<FrequencySourceProvenance> {
    let raw_bytes = fs::read(path)
        .with_context(|| format!("failed to read provenance file {}", path.display()))?;
    let raw = std::str::from_utf8(&raw_bytes).map_err(|e| {
        anyhow!(
            "provenance file is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    reject_duplicate_json_keys(raw, "provenance")?;
    let _ = scan_raw_json_for_payloads(raw, "provenance")?;
    serde_json::from_str(raw).map_err(|e| {
        anyhow!(
            "failed to deserialize provenance: {}",
            sanitize_single_line(&e.to_string())
        )
    })
}

fn run_rank_vocab(
    input_path: &Path,
    out_path: &Path,
    seed_override: Option<u64>,
    provenance_path: Option<&Path>,
    repo_root: Option<&Path>,
) -> Result<()> {
    ensure_safe_json_output_path(out_path)?;
    if let Some(root) = repo_root {
        ensure_existing_dir(root, "--repo-root")?;
    }

    let raw_bytes = fs::read(input_path)
        .with_context(|| format!("failed to read rank-vocab input {}", input_path.display()))?;
    let raw = std::str::from_utf8(&raw_bytes).map_err(|e| {
        anyhow!(
            "rank-vocab input is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;

    reject_duplicate_json_keys(raw, "rank-vocab input")?;
    let _ = scan_raw_json_for_payloads(raw, "rank-vocab input")?;

    let mut parsed: RankVocabInput = serde_json::from_str(raw).map_err(|e| {
        anyhow!(
            "failed to deserialize rank-vocab input: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;

    if parsed.inputs.is_empty() {
        bail!("rank-vocab input must contain at least one LP frequency entry");
    }

    let cli_provenance = provenance_path.map(load_frequency_provenance).transpose()?;
    let provenance = match (parsed.provenance.take(), cli_provenance) {
        (Some(_), Some(_)) => {
            bail!("provenance must be specified via --provenance or input.provenance, not both")
        }
        (Some(p), None) | (None, Some(p)) => Some(p.canonicalized()),
        (None, None) => None,
    };

    if repo_root.is_some() && provenance.is_none() {
        bail!("--repo-root requires provenance (via --provenance or input.provenance)");
    }

    if let Some(seed) = seed_override {
        parsed.config.seed = seed;
    }

    let edition = match (provenance.as_ref(), parsed.tier_partition_rule.as_ref()) {
        (Some(prov), Some(rule)) => rank_and_partition_vocab_with_provenance_and_rule(
            &parsed.inputs,
            prov,
            repo_root,
            &parsed.edition,
            &parsed.config,
            rule,
        ),
        (Some(prov), None) => rank_and_partition_vocab_with_provenance(
            &parsed.inputs,
            prov,
            repo_root,
            &parsed.edition,
            &parsed.config,
        ),
        (None, Some(rule)) => rank_and_partition_vocab_with_rule(
            &parsed.inputs,
            &parsed.edition,
            &parsed.config,
            rule,
        ),
        (None, None) => rank_and_partition_vocab(&parsed.inputs, &parsed.edition, &parsed.config),
    }
    .map_err(|e| match &e {
        FreqError::RightsViolation { .. } => anyhow!(
            "rank-vocab rights/provenance violation (cap 59): {}",
            sanitize_single_line(&e.to_string())
        ),
        _ => anyhow!(
            "rank-vocab failed: {}",
            sanitize_single_line(&e.to_string())
        ),
    })?;

    for artifact in &edition.artifacts {
        validate_utility_artifact_no_raw_text(artifact).map_err(|e| {
            anyhow!(
                "utility artifact failed raw-text guard (cap 59): {}",
                sanitize_single_line(&e.to_string())
            )
        })?;
    }

    let needs_sense_audit_count = edition
        .artifacts
        .iter()
        .filter(|a| a.audit_tier == AuditTier::NeedsSenseAudit)
        .count();
    let min_kendall_tau_b = edition
        .sensitivity
        .pairwise_correlations
        .iter()
        .filter_map(|p| p.kendall_tau_b)
        .min_by(|a, b| a.total_cmp(b))
        .map(normalize_zero);

    let provenance_verified = provenance.is_some();
    let repo_root_verified = provenance_verified && repo_root.is_some();
    let bundle = LpUtilityBundle {
        schema: LP_UTILITY_SCHEMA.to_string(),
        edition: parsed.edition,
        rubric_eligible: false,
        seed: parsed.config.seed,
        tier_counts: edition.partition.counts,
        provenance,
        sensitivity: edition.sensitivity,
        artifacts: edition.artifacts,
    };

    let bundle_val = serde_json::to_value(&bundle).map_err(|e| {
        anyhow!(
            "failed to serialize utility artifact value: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    let out_payload_violations = scan_json_for_embedded_payloads(&bundle_val);
    if !out_payload_violations.is_empty() {
        bail!(
            "utility artifact output failed raw-text payload firewall (cap 59; {} violation(s)): {}",
            out_payload_violations.len(),
            format_violations(&out_payload_violations)
        );
    }

    let mut artifact_json = serde_json::to_string_pretty(&bundle).map_err(|e| {
        anyhow!(
            "failed to serialize utility artifact JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    artifact_json.push('\n');

    let utility_artifact_sha256 = sha256_hex(artifact_json.as_bytes());

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }
    }
    fs::write(out_path, artifact_json.as_bytes())
        .with_context(|| format!("failed to write utility artifact {}", out_path.display()))?;

    print_json(&RankVocabOutput {
        schema: LP_UTILITY_SCHEMA,
        utility_artifact_sha256,
        lp_count: bundle.artifacts.len(),
        tier_counts: bundle.tier_counts,
        tail_count: bundle.tier_counts.unweighted_tail,
        needs_sense_audit_count,
        min_kendall_tau_b,
        rubric_eligible: false,
        provenance_verified,
        repo_root_verified,
    })
}

fn run_audit_vocab(
    manifest_path: &Path,
    utility_path: Option<&Path>,
    repo_root: Option<&Path>,
) -> Result<()> {
    if let Some(root) = repo_root {
        ensure_existing_dir(root, "--repo-root")?;
    }
    let manifest_bytes = fs::read(manifest_path).with_context(|| {
        format!(
            "failed to read vocab obligations manifest {}",
            manifest_path.display()
        )
    })?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let raw = std::str::from_utf8(&manifest_bytes).map_err(|e| {
        anyhow!(
            "vocab obligations manifest is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;

    reject_duplicate_json_keys(raw, "vocab obligations manifest")?;
    let _ = scan_raw_json_for_payloads(raw, "vocab obligations manifest")?;

    let parsed_res = parse_and_validate_vocab_obligations_json_with_repo_root(raw, repo_root);
    let (manifest, report) = match parsed_res {
        Ok(ok) => ok,
        Err(err) => {
            let clean_err = sanitize_single_line(&err.to_string());
            if let Ok(parsed) = serde_json::from_str::<VocabObligationsManifest>(raw) {
                let diag = match repo_root {
                    Some(root) => parsed.validate_with_repo_root(root),
                    None => parsed.validate(),
                };
                if diag
                    .violations
                    .iter()
                    .any(ObligationViolation::is_rights_or_payload_violation)
                {
                    bail!(
                        "vocab obligations rights/payload firewall violation (cap 59): {clean_err}"
                    );
                }
            }
            bail!("vocab obligations audit failed: {clean_err}");
        }
    };

    if !report.valid {
        bail!(
            "vocab obligations audit failed ({} violation(s)): {}",
            report.violations.len(),
            format_violations(&report.violations)
        );
    }

    let universe: BTreeSet<String> = manifest
        .obligations
        .iter()
        .map(|entry| entry.lp_id.clone())
        .collect();
    let bucket_violations = verify_disjoint_buckets(&universe, &manifest.partition_buckets());
    if !bucket_violations.is_empty() {
        bail!(
            "vocab obligations disjoint-cover verification failed ({} violation(s)): {}",
            bucket_violations.len(),
            format_violations(&bucket_violations)
        );
    }

    let utility_sha256_verified = match utility_path {
        Some(path) => validate_utility_file_against_manifest(path, &manifest, repo_root)?,
        None => false,
    };

    print_json(&AuditVocabOutput {
        passed: true,
        edition_status: report.edition_status,
        rubric_eligible: report.rubric_eligible,
        manifest_sha256,
        obligation_count: manifest.obligations.len(),
        tier_counts: report.tier_counts,
        utility_sha256_verified,
        repo_root_verified: repo_root.is_some(),
    })
}

fn validate_utility_file_against_manifest(
    utility_path: &Path,
    manifest: &VocabObligationsManifest,
    repo_root: Option<&Path>,
) -> Result<bool> {
    let utility_bytes = fs::read(utility_path)
        .with_context(|| format!("failed to read utility artifact {}", utility_path.display()))?;
    let actual_sha256 = sha256_hex(&utility_bytes);
    let raw = std::str::from_utf8(&utility_bytes).map_err(|e| {
        anyhow!(
            "utility artifact is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;

    reject_duplicate_json_keys(raw, "utility artifact")?;
    let raw_val = scan_raw_json_for_payloads(raw, "utility artifact")?;

    let (artifacts, expected_counts) = match &raw_val {
        serde_json::Value::Array(_) => {
            let list: Vec<LpUtilityArtifact> = serde_json::from_str(raw).map_err(|e| {
                anyhow!(
                    "failed to deserialize utility artifact array: {}",
                    sanitize_single_line(&e.to_string())
                )
            })?;
            (list, None)
        }
        serde_json::Value::Object(map) if map.contains_key("artifacts") => {
            let bundle: LpUtilityBundle = serde_json::from_str(raw).map_err(|e| {
                anyhow!(
                    "failed to deserialize utility artifact bundle: {}",
                    sanitize_single_line(&e.to_string())
                )
            })?;
            if bundle.schema != LP_UTILITY_SCHEMA {
                bail!(
                    "utility artifact schema mismatch: expected `{LP_UTILITY_SCHEMA}`, got `{}`",
                    sanitize_single_line(&bundle.schema)
                );
            }
            if bundle.rubric_eligible {
                bail!("utility artifact bundle must not claim rubric_eligible=true");
            }
            if let Some(prov) = bundle.provenance.as_ref() {
                let prov_report =
                    audit_utility_artifacts_provenance(&bundle.artifacts, prov, repo_root);
                if !prov_report.valid {
                    let is_cap59 = prov_report
                        .violations
                        .iter()
                        .any(ObligationViolation::is_rights_or_payload_violation);
                    if is_cap59 {
                        bail!(
                            "utility artifact provenance rights/payload violation (cap 59; {} violation(s)): {}",
                            prov_report.violations.len(),
                            format_violations(&prov_report.violations)
                        );
                    }
                    bail!(
                        "utility artifact provenance audit failed ({} violation(s)): {}",
                        prov_report.violations.len(),
                        format_violations(&prov_report.violations)
                    );
                }
            }
            (bundle.artifacts, Some(bundle.tier_counts))
        }
        serde_json::Value::Object(_) => {
            let single: LpUtilityArtifact = serde_json::from_str(raw).map_err(|e| {
                anyhow!(
                    "failed to deserialize utility artifact record: {}",
                    sanitize_single_line(&e.to_string())
                )
            })?;
            (vec![single], None)
        }
        _ => bail!("utility artifact must be a kotogram-lp-utility/v1 JSON object or array"),
    };

    if artifacts.is_empty() {
        bail!("utility artifact must contain at least one LP record");
    }

    let mut seen_ids = BTreeSet::new();
    let mut counted = VocabTierCounts::default();
    let u_min = manifest.tier_partition_rule.u_min;

    for art in &artifacts {
        if art.schema != LP_UTILITY_SCHEMA {
            bail!(
                "utility artifact record `{}` schema mismatch: expected `{LP_UTILITY_SCHEMA}`, got `{}`",
                sanitize_single_line(&art.lp_id),
                sanitize_single_line(&art.schema)
            );
        }
        validate_utility_artifact_no_raw_text(art).map_err(|e| {
            anyhow!(
                "utility artifact failed raw-text guard (cap 59): {}",
                sanitize_single_line(&e.to_string())
            )
        })?;
        if !seen_ids.insert(art.lp_id.as_str()) {
            bail!(
                "utility artifact contains duplicate lp_id `{}`",
                sanitize_single_line(&art.lp_id)
            );
        }
        if !is_vocab_kind(art.lp_kind)
            || ROW2_PREFIXES
                .iter()
                .any(|prefix| art.lp_id.starts_with(prefix))
        {
            bail!(
                "utility artifact record `{}` violates Row 2/Row 3 boundary",
                sanitize_single_line(&art.lp_id)
            );
        }
        if !art.u_freq.is_finite()
            || !art.u_freq_ci_lo.is_finite()
            || !art.u_freq_ci_hi.is_finite()
            || art.u_freq < u_min
            || art.u_freq_ci_lo < 0.0
            || art.u_freq_ci_lo > art.u_freq_ci_hi
        {
            bail!(
                "utility artifact record `{}` has invalid frequency scores",
                sanitize_single_line(&art.lp_id)
            );
        }
        let expected_tail = art.tier == VocabTier::UnweightedTail;
        if art.is_tail != expected_tail {
            bail!(
                "utility artifact record `{}` has inconsistent tier/is_tail flag",
                sanitize_single_line(&art.lp_id)
            );
        }
        match art.tier {
            VocabTier::Core => counted.core += 1,
            VocabTier::Mid => counted.mid += 1,
            VocabTier::Low => counted.low += 1,
            VocabTier::Idiom => counted.idiom += 1,
            VocabTier::UnweightedTail => counted.unweighted_tail += 1,
        }
        counted.total_v += 1;
    }

    if let Some(declared) = expected_counts {
        if declared != counted {
            bail!(
                "utility artifact tier_counts mismatch: declared total_v={}, actual={}",
                declared.total_v,
                counted.total_v
            );
        }
    }

    match manifest
        .frequency_provenance
        .utility_artifact_sha256
        .as_deref()
    {
        Some(expected_raw) => {
            let expected = normalize_sha256(expected_raw).map_err(|detail| {
                anyhow!(
                    "invalid manifest utility_artifact_sha256: {}",
                    sanitize_single_line(&detail)
                )
            })?;
            if actual_sha256 != expected {
                bail!(
                    "utility artifact SHA-256 mismatch: manifest expects {expected}, actual file is {actual_sha256}"
                );
            }
            Ok(true)
        }
        None => Ok(false),
    }
}

#[derive(Debug, Serialize)]
struct AuditGrammarOutput {
    passed: bool,
    edition_status: EditionStatus,
    rubric_eligible: bool,
    manifest_sha256: String,
    obligation_count: usize,
    stratum_counts: GrammarStratumCounts,
    kind_counts: GrammarKindCounts,
    staged_dir_verified: bool,
    staged_pack_count: usize,
    dispositions_dir_verified: bool,
    disposition_batch_count: usize,
    vocab_boundary_verified: bool,
}

fn format_grammar_violations(violations: &[GrammarObligationViolation]) -> String {
    const MAX_SHOWN: usize = 5;
    let shown: Vec<String> = violations
        .iter()
        .take(MAX_SHOWN)
        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| format!("{v:?}")))
        .collect();
    let joined = if violations.len() > MAX_SHOWN {
        format!(
            "{} (+{} more)",
            shown.join("; "),
            violations.len() - MAX_SHOWN
        )
    } else {
        shown.join("; ")
    };
    sanitize_single_line(&joined)
}

fn scan_raw_grammar_json_for_payloads(raw: &str, label: &str) -> Result<serde_json::Value> {
    let value: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
        anyhow!(
            "invalid {label} JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    let payload_violations = scan_grammar_json_for_embedded_payloads(&value);
    if !payload_violations.is_empty() {
        bail!(
            "{label} failed raw-text payload firewall (cap 59; {} violation(s)): {}",
            payload_violations.len(),
            format_grammar_violations(&payload_violations)
        );
    }
    Ok(value)
}

fn run_build_pack(
    staged_dir: &Path,
    out_path: &Path,
    allow_unratified: bool,
    edition_id: Option<String>,
    prose_ruby: Option<PathBuf>,
) -> Result<()> {
    let summary = build_pack_to_file(
        staged_dir,
        out_path,
        &BuildPackOptions {
            allow_unratified,
            edition_id,
            prose_ruby_path: prose_ruby,
        },
    )?;
    print_json(&summary)
}

fn run_audit_grammar(
    manifest_path: &Path,
    staged_dir: Option<&Path>,
    dispositions_dir: Option<&Path>,
    vocab_manifest_path: Option<&Path>,
) -> Result<()> {
    let manifest_bytes = fs::read(manifest_path).with_context(|| {
        format!(
            "failed to read grammar obligations manifest {}",
            manifest_path.display()
        )
    })?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let raw = std::str::from_utf8(&manifest_bytes).map_err(|e| {
        anyhow!(
            "grammar obligations manifest is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;

    reject_duplicate_json_keys(raw, "grammar obligations manifest")?;
    let _ = scan_raw_grammar_json_for_payloads(raw, "grammar obligations manifest")?;

    let (manifest, report) = match parse_and_validate_grammar_obligations_json(raw) {
        Ok(ok) => ok,
        Err(err) => {
            let clean_err = sanitize_single_line(&err.to_string());
            if let Ok(parsed) = serde_json::from_str::<GrammarObligationsManifest>(raw) {
                let diag = parsed.validate();
                if diag
                    .violations
                    .iter()
                    .any(GrammarObligationViolation::is_rights_or_payload_violation)
                {
                    bail!(
                        "grammar obligations rights/payload firewall violation (cap 59): {clean_err}"
                    );
                }
            }
            bail!("grammar obligations audit failed: {clean_err}");
        }
    };

    if !report.valid {
        bail!(
            "grammar obligations audit failed ({} violation(s)): {}",
            report.violations.len(),
            format_grammar_violations(&report.violations)
        );
    }

    let universe: BTreeSet<String> = manifest
        .obligations
        .iter()
        .map(|entry| entry.lp_id.clone())
        .collect();
    let strata_violations = verify_disjoint_strata(&universe, &manifest.stratum_buckets());
    if !strata_violations.is_empty() {
        bail!(
            "grammar obligations disjoint-strata verification failed ({} violation(s)): {}",
            strata_violations.len(),
            format_grammar_violations(&strata_violations)
        );
    }

    let (staged_dir_verified, staged_pack_count) = match staged_dir {
        Some(dir) => {
            let snap = manifest.staging_inventory_snapshot.as_ref().ok_or_else(|| {
                anyhow!("grammar manifest has no staging_inventory_snapshot to verify against --staged-dir")
            })?;
            let count = verify_grammar_snapshot_against_staged_dir(snap, dir)?;
            (true, count)
        }
        None => (false, 0),
    };

    let (dispositions_dir_verified, disposition_batch_count) = match dispositions_dir {
        Some(dir) => {
            let count =
                verify_grammar_crosswalk_against_dispositions_dir(&manifest.legacy_crosswalk, dir)?;
            (true, count)
        }
        None => (false, 0),
    };

    let vocab_boundary_verified = match vocab_manifest_path {
        Some(path) => {
            verify_grammar_against_vocab_manifest(&manifest, path)?;
            true
        }
        None => false,
    };

    print_json(&AuditGrammarOutput {
        passed: true,
        edition_status: report.edition_status,
        rubric_eligible: report.rubric_eligible,
        manifest_sha256,
        obligation_count: manifest.obligations.len(),
        stratum_counts: report.stratum_counts,
        kind_counts: report.kind_counts,
        staged_dir_verified,
        staged_pack_count,
        dispositions_dir_verified,
        disposition_batch_count,
        vocab_boundary_verified,
    })
}

fn verify_grammar_snapshot_against_staged_dir(
    snap: &GrammarStagingInventorySnapshot,
    staged_dir: &Path,
) -> Result<usize> {
    if snap.rubric_points != 0 {
        bail!(
            "staging_inventory_snapshot.rubric_points must be 0, got {}",
            snap.rubric_points
        );
    }

    let entries = fs::read_dir(staged_dir)
        .with_context(|| format!("failed to read staged directory {}", staged_dir.display()))?;
    let mut staged_packs: Vec<String> = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to inspect entry in staged directory {}",
                staged_dir.display()
            )
        })?;
        let path = entry.path();
        if !path.is_dir() || !path.join("lp-graph.json").is_file() {
            continue;
        }
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            bail!(
                "staged pack directory name {:?} in {} is not valid UTF-8",
                os_name,
                staged_dir.display()
            );
        };
        staged_packs.push(name.to_owned());
    }
    staged_packs.sort();
    if staged_packs.is_empty() {
        bail!(
            "no staged packs containing lp-graph.json found in {}",
            staged_dir.display()
        );
    }

    let snap_pack_ids: Vec<&str> = snap.packs.iter().map(|p| p.pack_id.as_str()).collect();
    let live_pack_ids: Vec<&str> = staged_packs.iter().map(String::as_str).collect();
    if snap_pack_ids != live_pack_ids {
        bail!(
            "staged pack list mismatch: manifest declares [{}], live --staged-dir has [{}]",
            snap_pack_ids.join(", "),
            live_pack_ids.join(", ")
        );
    }

    let mut unique_nodes: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    let mut raw_total = 0u64;
    let mut nodes_with_morph: BTreeSet<String> = BTreeSet::new();
    let mut unique_cells: BTreeSet<String> = BTreeSet::new();
    let mut unique_legacy_shas: BTreeSet<String> = BTreeSet::new();

    for pack in &staged_packs {
        let graph_path = staged_dir.join(pack).join("lp-graph.json");
        let bytes = fs::read(&graph_path)
            .with_context(|| format!("failed to read staged lp-graph {}", graph_path.display()))?;
        let sha = sha256_hex(&bytes);
        let raw = std::str::from_utf8(&bytes).map_err(|e| {
            anyhow!(
                "staged pack {:?} lp-graph.json is not valid UTF-8: {}",
                pack,
                sanitize_single_line(&e.to_string())
            )
        })?;
        reject_duplicate_json_keys(raw, &format!("staged pack {pack} lp-graph"))?;
        let parsed: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
            anyhow!(
                "failed to parse staged pack {:?} lp-graph.json: {}",
                pack,
                sanitize_single_line(&e.to_string())
            )
        })?;
        let nodes = parsed
            .get("nodes")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                anyhow!(
                    "staged pack {:?} lp-graph.json missing `nodes` object",
                    pack
                )
            })?;

        let mut p_gram = 0u64;
        let mut p_vocab = 0u64;
        for (id, node) in nodes {
            raw_total += 1;
            let dom = node
                .get("domain")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("staged node `{id}` in pack {pack:?} missing `domain`"))?;
            let kind_str = node
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("staged node `{id}` in pack {pack:?} missing `kind`"))?;
            let band_str = node
                .get("band")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("staged node `{id}` in pack {pack:?} missing `band`"))?;
            let meta = (dom.to_owned(), kind_str.to_owned(), band_str.to_owned());
            if let Some(prev) = unique_nodes.insert(id.clone(), meta.clone()) {
                if prev != meta {
                    bail!(
                        "conflicting cross-pack metadata for staged LP `{id}`: {prev:?} != {meta:?}"
                    );
                }
            }
            match dom {
                "grammar" => {
                    p_gram += 1;
                    if let Some(arr) = node.get("morphology_refs").and_then(|v| v.as_array()) {
                        if !arr.is_empty() {
                            nodes_with_morph.insert(id.clone());
                            for c in arr {
                                let cs = c.as_str().ok_or_else(|| {
                                    anyhow!("non-string morphology_ref on staged node `{id}`")
                                })?;
                                if !is_valid_morph_cell_id(cs) {
                                    bail!("invalid staged morphology cell `{cs}` on `{id}`");
                                }
                                unique_cells.insert(cs.to_owned());
                            }
                        }
                    }
                    if let Some(lsha) = node
                        .get("source_provenance")
                        .and_then(|v| v.get("legacy_sha256"))
                        .and_then(|v| v.as_str())
                    {
                        unique_legacy_shas.insert(lsha.to_owned());
                    }
                }
                "vocab" => {
                    p_vocab += 1;
                }
                other => {
                    bail!("unexpected staged domain `{other}` for LP `{id}` in pack {pack:?}");
                }
            }
        }

        let pack_ref = snap
            .packs
            .iter()
            .find(|p| p.pack_id == *pack)
            .ok_or_else(|| anyhow!("pack {pack:?} missing from staging_inventory_snapshot"))?;
        let expected_sha = normalize_sha256(&pack_ref.lp_graph_sha256).map_err(|detail| {
            anyhow!(
                "invalid manifest lp_graph_sha256 for pack {pack:?}: {}",
                sanitize_single_line(&detail)
            )
        })?;
        if expected_sha != sha {
            bail!(
                "staged pack {pack:?} lp-graph.json SHA-256 mismatch: manifest expects {expected_sha}, live file is {sha}"
            );
        }
        if pack_ref.total_nodes != nodes.len() as u64 {
            bail!(
                "staged pack {pack:?} total_nodes mismatch: manifest expects {}, live file has {}",
                pack_ref.total_nodes,
                nodes.len()
            );
        }
        if pack_ref.grammar_domain_nodes != p_gram {
            bail!(
                "staged pack {pack:?} grammar_domain_nodes mismatch: manifest expects {}, live file has {p_gram}",
                pack_ref.grammar_domain_nodes
            );
        }
        if pack_ref.vocab_domain_nodes != p_vocab {
            bail!(
                "staged pack {pack:?} vocab_domain_nodes mismatch: manifest expects {}, live file has {p_vocab}",
                pack_ref.vocab_domain_nodes
            );
        }
    }

    let mut grammar_total = 0u64;
    let mut vocab_total = 0u64;
    let mut actual_kinds = GrammarKindCounts::default();
    let mut actual_strata = GrammarStratumCounts::default();
    let mut pending_reconciliation = 0u64;

    for (id, (dom, kind_str, band_str)) in &unique_nodes {
        if dom == "grammar" {
            grammar_total += 1;
            match kind_str.as_str() {
                "grammar" => actual_kinds.grammar += 1,
                "morphology_rule" => actual_kinds.morphology_rule += 1,
                "lexical_exception" => actual_kinds.lexical_exception += 1,
                "register_choice" => actual_kinds.register_choice += 1,
                "discourse" => actual_kinds.discourse += 1,
                other => bail!("unexpected staged grammar kind `{other}` for `{id}`"),
            }
            match band_str.as_str() {
                "n5" => actual_strata.n5 += 1,
                "n4" => actual_strata.n4 += 1,
                "n3" => actual_strata.n3 += 1,
                "n2" => actual_strata.n2 += 1,
                "n1" => actual_strata.n1 += 1,
                "cross" | "unbanded" | "unestimated" => actual_strata.cross_extra += 1,
                other => bail!("unexpected staged grammar band `{other}` for `{id}`"),
            }
            actual_strata.total_g += 1;

            let segs: Vec<&str> = id.split('.').collect();
            let expected_pref = match kind_str.as_str() {
                "grammar" => "lp:gram",
                "morphology_rule" => "lp:morph",
                "lexical_exception" => "lp:exc",
                "register_choice" => "lp:reg",
                "discourse" => "lp:disc",
                other => bail!("unexpected staged grammar kind `{other}` for `{id}`"),
            };
            if segs.len() != 3 || segs[0] != expected_pref {
                pending_reconciliation += 1;
            }
        } else {
            if !matches!(
                kind_str.as_str(),
                "lexeme_sense" | "collocation" | "orthography"
            ) {
                bail!("unexpected staged vocab kind `{kind_str}` for `{id}`");
            }
            vocab_total += 1;
        }
    }

    let unique_count = unique_nodes.len() as u64;
    let overlap_count = raw_total.saturating_sub(unique_count);
    if snap.unique_total_nodes != unique_count {
        bail!(
            "staging_inventory_snapshot.unique_total_nodes mismatch: manifest expects {}, live staged has {unique_count}",
            snap.unique_total_nodes
        );
    }
    if snap.cross_pack_overlap_nodes != overlap_count {
        bail!(
            "staging_inventory_snapshot.cross_pack_overlap_nodes mismatch: manifest expects {}, live staged has {overlap_count}",
            snap.cross_pack_overlap_nodes
        );
    }
    if snap.grammar_domain_total != grammar_total {
        bail!(
            "staging_inventory_snapshot.grammar_domain_total mismatch: manifest expects {}, live staged has {grammar_total}",
            snap.grammar_domain_total
        );
    }
    if snap.excluded_vocab_row3_total != vocab_total {
        bail!(
            "staging_inventory_snapshot.excluded_vocab_row3_total mismatch: manifest expects {}, live staged has {vocab_total}",
            snap.excluded_vocab_row3_total
        );
    }
    if snap.grammar_by_kind != actual_kinds {
        bail!(
            "staging_inventory_snapshot.grammar_by_kind mismatch: manifest expects {:?}, live staged has {:?}",
            snap.grammar_by_kind,
            actual_kinds
        );
    }
    if snap.grammar_by_stratum != actual_strata {
        bail!(
            "staging_inventory_snapshot.grammar_by_stratum mismatch: manifest expects {:?}, live staged has {:?}",
            snap.grammar_by_stratum,
            actual_strata
        );
    }
    if snap.staged_nodes_with_morph_refs != nodes_with_morph.len() as u64 {
        bail!(
            "staging_inventory_snapshot.staged_nodes_with_morph_refs mismatch: manifest expects {}, live staged has {}",
            snap.staged_nodes_with_morph_refs,
            nodes_with_morph.len()
        );
    }
    if snap.staged_unique_morph_cells != unique_cells.len() as u64 {
        bail!(
            "staging_inventory_snapshot.staged_unique_morph_cells mismatch: manifest expects {}, live staged has {}",
            snap.staged_unique_morph_cells,
            unique_cells.len()
        );
    }
    if snap.staged_unique_legacy_sha256s != unique_legacy_shas.len() as u64 {
        bail!(
            "staging_inventory_snapshot.staged_unique_legacy_sha256s mismatch: manifest expects {}, live staged has {}",
            snap.staged_unique_legacy_sha256s,
            unique_legacy_shas.len()
        );
    }
    if snap.id_reconciliation_pending_count != pending_reconciliation {
        bail!(
            "staging_inventory_snapshot.id_reconciliation_pending_count mismatch: manifest expects {}, live staged has {pending_reconciliation}",
            snap.id_reconciliation_pending_count
        );
    }

    Ok(staged_packs.len())
}

fn verify_grammar_crosswalk_against_dispositions_dir(
    crosswalk: &LegacyCrosswalkAccountability,
    dispositions_dir: &Path,
) -> Result<usize> {
    let entries = fs::read_dir(dispositions_dir).with_context(|| {
        format!(
            "failed to read dispositions directory {}",
            dispositions_dir.display()
        )
    })?;
    let mut batch_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to inspect entry in dispositions directory {}",
                dispositions_dir.display()
            )
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            bail!(
                "disposition filename {:?} in {} is not valid UTF-8",
                os_name,
                dispositions_dir.display()
            );
        };
        if name.ends_with(".json") {
            batch_files.push((format!("data/dispositions/{name}"), path));
        }
    }
    batch_files.sort_by(|a, b| a.0.cmp(&b.0));
    if batch_files.is_empty() {
        bail!(
            "no disposition batch JSON files found in {}",
            dispositions_dir.display()
        );
    }

    let live_refs: Vec<String> = batch_files.iter().map(|(r, _)| r.clone()).collect();
    if crosswalk.committed_disposition_batches != live_refs {
        bail!(
            "legacy_crosswalk.committed_disposition_batches mismatch: manifest declares [{}], live --dispositions-dir has [{}]",
            crosswalk.committed_disposition_batches.join(", "),
            live_refs.join(", ")
        );
    }

    let mut disp_accepted = 0u64;
    let mut disp_quarantined = 0u64;
    let mut disp_excluded = 0u64;
    let mut disp_strict = 0u64;

    for (batch_ref, path) in &batch_files {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read disposition batch {}", path.display()))?;
        let raw = std::str::from_utf8(&bytes).map_err(|e| {
            anyhow!(
                "disposition batch {batch_ref:?} is not valid UTF-8: {}",
                sanitize_single_line(&e.to_string())
            )
        })?;
        reject_duplicate_json_keys(raw, &format!("disposition batch {batch_ref}"))?;
        let parsed: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
            anyhow!(
                "failed to parse disposition batch {batch_ref:?}: {}",
                sanitize_single_line(&e.to_string())
            )
        })?;
        let summary = parsed
            .get("summary")
            .ok_or_else(|| anyhow!("disposition batch {batch_ref:?} missing `summary` object"))?;
        let audited = summary
            .get("audited_dispositions")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                anyhow!(
                    "disposition batch {batch_ref:?} missing u64 `summary.audited_dispositions`"
                )
            })?;
        let quarantined = summary
            .get("quarantined")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                anyhow!("disposition batch {batch_ref:?} missing u64 `summary.quarantined`")
            })?;
        let excluded = summary
            .get("excluded_approved")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                anyhow!("disposition batch {batch_ref:?} missing u64 `summary.excluded_approved`")
            })?;
        let strict = summary
            .get("strict_imported_complete")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                anyhow!(
                    "disposition batch {batch_ref:?} missing u64 `summary.strict_imported_complete`"
                )
            })?;
        disp_accepted = disp_accepted
            .checked_add(audited)
            .ok_or_else(|| anyhow!("disposition accepted count overflow"))?;
        disp_quarantined = disp_quarantined
            .checked_add(quarantined)
            .ok_or_else(|| anyhow!("disposition quarantined count overflow"))?;
        disp_excluded = disp_excluded
            .checked_add(excluded)
            .ok_or_else(|| anyhow!("disposition excluded count overflow"))?;
        disp_strict = disp_strict
            .checked_add(strict)
            .ok_or_else(|| anyhow!("disposition strict count overflow"))?;
    }

    if crosswalk.dispositioned_files_accepted != disp_accepted {
        bail!(
            "legacy_crosswalk.dispositioned_files_accepted mismatch: manifest expects {}, live dispositions sum to {disp_accepted}",
            crosswalk.dispositioned_files_accepted
        );
    }
    if crosswalk.dispositioned_files_quarantined != disp_quarantined {
        bail!(
            "legacy_crosswalk.dispositioned_files_quarantined mismatch: manifest expects {}, live dispositions sum to {disp_quarantined}",
            crosswalk.dispositioned_files_quarantined
        );
    }
    if crosswalk.dispositioned_files_excluded_approved != disp_excluded {
        bail!(
            "legacy_crosswalk.dispositioned_files_excluded_approved mismatch: manifest expects {}, live dispositions sum to {disp_excluded}",
            crosswalk.dispositioned_files_excluded_approved
        );
    }
    let expected_required = crosswalk
        .total_legacy_yaml_files
        .checked_sub(disp_excluded)
        .ok_or_else(|| {
            anyhow!(
                "disposition excluded count ({disp_excluded}) exceeds total_legacy_yaml_files ({})",
                crosswalk.total_legacy_yaml_files
            )
        })?;
    if crosswalk.required_import_total != expected_required {
        bail!(
            "legacy_crosswalk.required_import_total mismatch: manifest expects {}, expected {expected_required}",
            crosswalk.required_import_total
        );
    }
    if crosswalk.strict_imported_complete != disp_strict {
        bail!(
            "legacy_crosswalk.strict_imported_complete mismatch: manifest expects {}, live dispositions sum to {disp_strict}",
            crosswalk.strict_imported_complete
        );
    }

    Ok(batch_files.len())
}

fn verify_grammar_against_vocab_manifest(
    grammar: &GrammarObligationsManifest,
    vocab_manifest_path: &Path,
) -> Result<()> {
    let vocab_bytes = fs::read(vocab_manifest_path).with_context(|| {
        format!(
            "failed to read vocab obligations manifest {}",
            vocab_manifest_path.display()
        )
    })?;
    let raw = std::str::from_utf8(&vocab_bytes).map_err(|e| {
        anyhow!(
            "vocab obligations manifest is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;

    reject_duplicate_json_keys(raw, "vocab obligations manifest")?;
    let _ = scan_raw_json_for_payloads(raw, "vocab obligations manifest")?;

    let (vocab, vocab_report) = parse_and_validate_vocab_obligations_json(raw).map_err(|e| {
        anyhow!(
            "vocab obligations manifest failed validation: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    if !vocab_report.valid {
        bail!(
            "vocab obligations manifest failed validation ({} violation(s)): {}",
            vocab_report.violations.len(),
            format_violations(&vocab_report.violations)
        );
    }

    let grammar_lps: BTreeSet<&str> = grammar
        .obligations
        .iter()
        .map(|entry| entry.lp_id.as_str())
        .collect();
    for v_entry in &vocab.obligations {
        if grammar_lps.contains(v_entry.lp_id.as_str()) {
            bail!(
                "cross-row LP overlap detected: `{}` appears in both grammar and vocab obligations",
                sanitize_single_line(&v_entry.lp_id)
            );
        }
    }

    if let Some(snap) = &grammar.staging_inventory_snapshot {
        let vsnap = vocab.staging_inventory_snapshot.as_ref().ok_or_else(|| {
            anyhow!(
                "vocab manifest missing staging_inventory_snapshot required for cross-row audit"
            )
        })?;
        if vsnap.rubric_points != 0 {
            bail!(
                "vocab staging_inventory_snapshot.rubric_points must be 0, got {}",
                vsnap.rubric_points
            );
        }
        if vsnap.repo_staged_vocab_count != snap.excluded_vocab_row3_total {
            bail!(
                "cross-row vocab count mismatch: vocab.repo_staged_vocab_count={} != grammar.excluded_vocab_row3_total={}",
                vsnap.repo_staged_vocab_count,
                snap.excluded_vocab_row3_total
            );
        }
        if vsnap.vocab_authored != snap.excluded_vocab_row3_total {
            bail!(
                "cross-row vocab authored mismatch: vocab.vocab_authored={} != grammar.excluded_vocab_row3_total={}",
                vsnap.vocab_authored,
                snap.excluded_vocab_row3_total
            );
        }
        if vsnap.repo_staged_discourse_count != snap.grammar_by_kind.discourse {
            bail!(
                "cross-row discourse count mismatch: vocab.repo_staged_discourse_count={} != grammar.grammar_by_kind.discourse={}",
                vsnap.repo_staged_discourse_count,
                snap.grammar_by_kind.discourse
            );
        }
        if vsnap.excluded_discourse_authored != snap.grammar_by_kind.discourse {
            bail!(
                "cross-row discourse authored mismatch: vocab.excluded_discourse_authored={} != grammar.grammar_by_kind.discourse={}",
                vsnap.excluded_discourse_authored,
                snap.grammar_by_kind.discourse
            );
        }
    }

    Ok(())
}

const AUTHOR_TICKETS_SCHEMA: &str = "kotogram-author-tickets/v1";
const FULFILL_REPORT_SCHEMA: &str = "kotogram-fulfill-report/v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AuthorTicketPrompt {
    ticket_id: TicketId,
    status: TicketStatus,
    demand_count: u64,
    created_seq: u64,
    edition: EditionId,
    anchor_lp: LpId,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    co_target_lps: BTreeSet<LpId>,
    target_lps: BTreeSet<LpId>,
    allowed_support: BTreeSet<LpId>,
    forbidden_untaught: BTreeSet<LpId>,
    constraints: SentenceConstraints,
    reason: TicketReason,
    required_pool: String,
    allow_symbolic_fixtures: bool,
    required_review_checks: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contract_dedup_key: Option<String>,
}

#[derive(Debug, Serialize)]
struct AuthorTicketsExport {
    schema: &'static str,
    edition: EditionId,
    policy: SnapshotPolicy,
    snapshot_version: u64,
    snapshot_digest: SnapshotDigest,
    total_open_tickets: usize,
    exported_count: usize,
    tickets: Vec<AuthorTicketPrompt>,
}

fn read_strict_json<T: DeserializeOwned>(path: &Path, label: &str) -> Result<T> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read {label} from {}", path.display()))?;
    let raw = std::str::from_utf8(&bytes).map_err(|e| {
        anyhow!(
            "{label} is not valid UTF-8: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    reject_duplicate_json_keys(raw, label)?;
    serde_json::from_str(raw).map_err(|e| {
        anyhow!(
            "failed to parse {label} JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })
}

fn write_pretty_json_if_requested<T: Serialize>(out_path: Option<&Path>, value: &T) -> Result<()> {
    let Some(path) = out_path else {
        return Ok(());
    };
    ensure_safe_json_output_path(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }
    }
    let mut encoded = serde_json::to_string_pretty(value)?;
    encoded.push('\n');
    fs::write(path, encoded.as_bytes())
        .with_context(|| format!("failed to write JSON output to {}", path.display()))?;
    Ok(())
}

fn run_tickets(
    dir: &Path,
    out_path: Option<&Path>,
    limit: Option<usize>,
    include_in_staging: bool,
) -> Result<()> {
    if let Some(path) = out_path {
        ensure_safe_json_output_path(path)?;
    }
    let service = CorpusService::load_from_dir(dir, DeploymentMode::BootstrapGrowth)
        .with_context(|| format!("failed to load corpus directory {}", dir.display()))?;
    let snapshot = service.snapshot();
    let allow_symbolic = snapshot.policy().allows_symbolic_fixtures();

    let mut open: Vec<&GenerationTicket> = service
        .ticket_queue()
        .open_tickets()
        .into_iter()
        .filter(|ticket| include_in_staging || matches!(ticket.status, TicketStatus::Open))
        .collect();
    open.sort_by(|a, b| {
        b.demand_count
            .cmp(&a.demand_count)
            .then_with(|| a.created_seq.cmp(&b.created_seq))
            .then_with(|| a.id.cmp(&b.id))
    });
    let total_open_tickets = open.len();
    if let Some(max) = limit {
        open.truncate(max);
    }

    let required_checks = vec![
        "naturalness_ok".to_owned(),
        "backtranslation_ok".to_owned(),
        "spans_verified".to_owned(),
        "dedup_checked".to_owned(),
        "rights_cleared".to_owned(),
    ];

    let prompts: Vec<AuthorTicketPrompt> = open
        .into_iter()
        .map(|ticket| AuthorTicketPrompt {
            ticket_id: ticket.id.clone(),
            status: ticket.status.clone(),
            demand_count: ticket.demand_count,
            created_seq: ticket.created_seq,
            edition: ticket.need.edition.clone(),
            anchor_lp: ticket.need.anchor_lp.clone(),
            co_target_lps: ticket.need.co_target_lps.clone(),
            target_lps: ticket.need.target_lps(),
            allowed_support: ticket.need.allowed_support.clone(),
            forbidden_untaught: ticket.need.forbidden_untaught.clone(),
            constraints: ticket.need.constraints.clone(),
            reason: ticket.need.reason,
            required_pool: "live_training".to_owned(),
            allow_symbolic_fixtures: allow_symbolic,
            required_review_checks: required_checks.clone(),
            contract_dedup_key: ticket
                .need
                .contract_dedup_key(None, kg_contracts::RelaxationLevel::Strict)
                .ok(),
        })
        .collect();

    let export = AuthorTicketsExport {
        schema: AUTHOR_TICKETS_SCHEMA,
        edition: snapshot.edition().clone(),
        policy: snapshot.policy(),
        snapshot_version: snapshot.version(),
        snapshot_digest: snapshot.digest().clone(),
        total_open_tickets,
        exported_count: prompts.len(),
        tickets: prompts,
    };
    write_pretty_json_if_requested(out_path, &export)?;
    print_json(&export)
}

struct FulfillOptions<'a> {
    dir: &'a Path,
    ticket_id: Option<&'a str>,
    ticket_file: Option<&'a Path>,
    draft_path: &'a Path,
    review_path: &'a Path,
    lattice_path: Option<&'a Path>,
    canonical_input: Option<&'a str>,
    enter_production: bool,
    out_path: Option<&'a Path>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TicketIdOnly {
    ticket_id: TicketId,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum FulfillTicketFile {
    Generation(Box<GenerationTicket>),
    AuthorPrompt(Box<AuthorTicketPrompt>),
    IdOnly(TicketIdOnly),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WrappedDraftInput {
    candidate: Box<DraftCandidate>,
    #[serde(default)]
    lattice: Option<RealizationLattice>,
    #[serde(default)]
    canonical_input: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum FulfillDraftInput {
    Wrapped(Box<WrappedDraftInput>),
    Direct(Box<DraftCandidate>),
}

fn default_approve_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FulfillReviewInput {
    reviewer_id: String,
    checklist: ReviewChecklist,
    #[serde(default = "default_approve_true")]
    approve: bool,
    #[serde(default)]
    #[allow(dead_code)]
    note: Option<String>,
}

#[derive(Debug, Serialize)]
struct FulfillGradeVerification {
    verified: bool,
    lattice_id: String,
    lattice_source: &'static str,
    canonical_input_sha256: String,
    one_shot_complete: bool,
    credit_bps: u16,
    credited_lps: Vec<String>,
}

#[derive(Debug, Serialize)]
struct FulfillOutput {
    schema: &'static str,
    fulfilled: bool,
    ticket_id: TicketId,
    draft_id: DraftId,
    sentence_id: SentenceId,
    author_id: String,
    reviewer_id: String,
    anchor_lp: LpId,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    co_target_lps: BTreeSet<LpId>,
    grade_verification: FulfillGradeVerification,
    ingest: BootstrapIngestReport,
    promotion: PromotionReport,
    deployment_mode: DeploymentMode,
    health: CorpusHealth,
    snapshot_version: u64,
    snapshot_digest: SnapshotDigest,
    approved_count: usize,
}

fn draft_to_verification_lattice(
    draft: &DraftCandidate,
    need: &CanonicalNeed,
) -> RealizationLattice {
    let reg = GradeRegister::from(kg_contracts::RegisterFormality::from(draft.formality));
    let mut probed: BTreeSet<GradeLpId> = need
        .target_lps()
        .into_iter()
        .map(|lp| GradeLpId::new(lp.as_str().to_owned()))
        .collect();
    for anchor in &draft.anchor_lps {
        probed.insert(GradeLpId::new(anchor.as_str().to_owned()));
    }
    let required_target_lps: Vec<GradeLpId> = probed.iter().cloned().collect();
    RealizationLattice {
        lattice_id: draft.sentence_id.as_str().to_owned(),
        is_symbolic_fixture: draft.origin.is_symbolic_fixture(),
        register_policy: RegisterPolicy::Required {
            required: reg,
            required_target_lps,
        },
        terminal_punctuation: String::new(),
        slots: vec![SlotSpec {
            id: SlotId::new("canonical_surface".to_owned()),
            display_order: 0,
            optional: false,
            placeholder: "[___]".to_owned(),
            requires_bound_host: false,
            realizations: vec![Realization {
                id: RealizationId::new("canonical_0".to_owned()),
                accepted_surfaces: vec![draft.surface.clone()],
                canonical_display: draft.surface.clone(),
                register: Some(reg),
                branch_constraints: BTreeMap::new(),
                is_alternate_only: false,
                probed_lps: probed.into_iter().collect(),
                exposed_lps: Vec::new(),
                is_contrast_near_miss: false,
                contrast_failed_lps: Vec::new(),
                contrast_code: None,
            }],
        }],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    }
}

fn verify_draft_matches_need(draft: &DraftCandidate, need: &CanonicalNeed) -> Result<()> {
    if !draft.anchor_lps.contains(&need.anchor_lp) {
        bail!(
            "draft `{}` does not declare ticket anchor_lp `{}`",
            sanitize_single_line(draft.draft_id.as_str()),
            sanitize_single_line(need.anchor_lp.as_str())
        );
    }
    let bound_lps: BTreeSet<&LpId> = draft.lp_bindings.iter().map(|b| &b.lp_id).collect();
    for co_lp in &need.co_target_lps {
        if !draft.anchor_lps.contains(co_lp) && !bound_lps.contains(co_lp) {
            bail!(
                "draft `{}` missing required co_target_lp `{}`",
                sanitize_single_line(draft.draft_id.as_str()),
                sanitize_single_line(co_lp.as_str())
            );
        }
    }
    for lp in draft.anchor_lps.iter().chain(bound_lps.iter().copied()) {
        if need.forbidden_untaught.contains(lp) {
            bail!(
                "draft `{}` uses forbidden_untaught LP `{}`",
                sanitize_single_line(draft.draft_id.as_str()),
                sanitize_single_line(lp.as_str())
            );
        }
    }
    let mut allowed: BTreeSet<&LpId> = need.allowed_support.iter().collect();
    allowed.insert(&need.anchor_lp);
    allowed.extend(need.co_target_lps.iter());
    for binding in &draft.lp_bindings {
        if binding.required && !allowed.contains(&binding.lp_id) {
            bail!(
                "draft `{}` requires unlisted LP `{}` outside ticket allowed_support",
                sanitize_single_line(draft.draft_id.as_str()),
                sanitize_single_line(binding.lp_id.as_str())
            );
        }
    }
    let anchor_span_count = draft
        .lp_bindings
        .iter()
        .find(|b| b.lp_id == need.anchor_lp)
        .map(|b| b.spans.len())
        .unwrap_or(0);
    if !need.constraints.matches_attributes(
        &draft.surface,
        draft.formality,
        &draft.stance_tags,
        anchor_span_count,
    ) {
        bail!(
            "draft `{}` violates ticket hard constraints",
            sanitize_single_line(draft.draft_id.as_str())
        );
    }
    Ok(())
}

fn verify_fulfill_with_kg_grade(
    lattice: &RealizationLattice,
    lattice_source: &'static str,
    canonical_input: &str,
    draft: &DraftCandidate,
    need: &CanonicalNeed,
) -> Result<FulfillGradeVerification> {
    let expected_symbolic = draft.origin.is_symbolic_fixture();
    if lattice.is_symbolic_fixture != expected_symbolic {
        bail!(
            "kg-grade lattice is_symbolic_fixture={} does not match draft origin is_symbolic_fixture={}",
            lattice.is_symbolic_fixture,
            expected_symbolic
        );
    }
    if lattice.lattice_id != draft.sentence_id.as_str() {
        bail!(
            "kg-grade lattice_id `{}` does not match draft sentence_id `{}`",
            sanitize_single_line(&lattice.lattice_id),
            sanitize_single_line(draft.sentence_id.as_str())
        );
    }
    lattice.validate().map_err(|err| {
        anyhow!(
            "kg-grade lattice validation failed: {}",
            sanitize_single_line(&format!("{err:?}"))
        )
    })?;
    let mut session = GradeSession::new(lattice.clone()).map_err(|err| {
        anyhow!(
            "kg-grade session init failed: {}",
            sanitize_single_line(&format!("{err:?}"))
        )
    })?;
    let turn = session.submit(canonical_input);
    if turn.status != SessionStatus::Completed {
        bail!(
            "kg-grade canonical verification failed to complete: status={:?} outcome={:?}",
            turn.status,
            turn.outcome
        );
    }
    match &turn.outcome {
        TurnOutcome::Filled {
            completed_sentence: true,
            is_alternate_meaning: false,
            ..
        } => {}
        other => {
            bail!("kg-grade canonical verification returned non-canonical outcome: {other:?}");
        }
    }
    if !turn.metrics.one_shot_sentence_fluency || !turn.metrics.independent_first_attempt {
        bail!("kg-grade canonical verification did not achieve one-shot independent fluency");
    }
    let anchor_grade_lp = GradeLpId::new(need.anchor_lp.as_str().to_owned());
    if turn.cumulative_evidence.get(&anchor_grade_lp) != Some(&GradeEvidenceKind::UnaidedCorrect) {
        bail!(
            "kg-grade canonical verification did not credit anchor_lp `{}` as unaided_correct",
            sanitize_single_line(need.anchor_lp.as_str())
        );
    }
    let lattice_targets = lattice.all_target_lps();
    for co_lp in &need.co_target_lps {
        let grade_lp = GradeLpId::new(co_lp.as_str().to_owned());
        if !lattice_targets.contains(&grade_lp) {
            bail!(
                "kg-grade lattice omits required co_target_lp `{}`",
                sanitize_single_line(co_lp.as_str())
            );
        }
        if turn.cumulative_evidence.get(&grade_lp) != Some(&GradeEvidenceKind::UnaidedCorrect) {
            bail!(
                "kg-grade canonical verification did not credit co_target_lp `{}` as unaided_correct",
                sanitize_single_line(co_lp.as_str())
            );
        }
    }
    let credited_lps: Vec<String> = turn
        .cumulative_evidence
        .iter()
        .filter(|(_, kind)| **kind == GradeEvidenceKind::UnaidedCorrect)
        .map(|(lp, _)| lp.0.clone())
        .collect();

    Ok(FulfillGradeVerification {
        verified: true,
        lattice_id: lattice.lattice_id.clone(),
        lattice_source,
        canonical_input_sha256: sha256_hex(canonical_input.as_bytes()),
        one_shot_complete: turn.metrics.one_shot_complete,
        credit_bps: turn.metrics.credit_bps,
        credited_lps,
    })
}

fn run_fulfill(opts: FulfillOptions<'_>) -> Result<()> {
    if let Some(path) = opts.out_path {
        ensure_safe_json_output_path(path)?;
    }

    let (ticket_id, file_need_anchor): (TicketId, Option<LpId>) =
        match (opts.ticket_id, opts.ticket_file) {
            (Some(raw_id), None) => {
                if raw_id.trim().is_empty() {
                    bail!("--ticket must not be empty");
                }
                (TicketId(raw_id.to_owned()), None)
            }
            (None, Some(path)) => {
                let parsed: FulfillTicketFile = read_strict_json(path, "ticket file")?;
                match parsed {
                    FulfillTicketFile::Generation(t) => (t.id, Some(t.need.anchor_lp)),
                    FulfillTicketFile::AuthorPrompt(p) => (p.ticket_id, Some(p.anchor_lp)),
                    FulfillTicketFile::IdOnly(id) => (id.ticket_id, None),
                }
            }
            _ => bail!("specify exactly one of --ticket or --ticket-file"),
        };

    let draft_input: FulfillDraftInput = read_strict_json(opts.draft_path, "draft candidate")?;
    let (mut draft, embedded_lattice, embedded_canonical) = match draft_input {
        FulfillDraftInput::Wrapped(w) => (*w.candidate, w.lattice, w.canonical_input),
        FulfillDraftInput::Direct(d) => (*d, None, None),
    };
    let review: FulfillReviewInput = read_strict_json(opts.review_path, "independent review")?;
    let cli_lattice: Option<RealizationLattice> = match opts.lattice_path {
        Some(path) => Some(read_strict_json(path, "realization lattice")?),
        None => None,
    };

    if !review.approve {
        bail!("review JSON specifies approve=false; refusing to promote candidate");
    }
    if review.reviewer_id.trim().is_empty() {
        bail!("reviewer_id must not be empty");
    }
    let author_id = draft.origin.author_id().to_owned();
    if review.reviewer_id.trim() == author_id.trim() {
        bail!(
            "self-approval forbidden: reviewer_id `{}` matches author_id",
            sanitize_single_line(&review.reviewer_id)
        );
    }
    let missing_checks = review.checklist.missing_checks();
    if !missing_checks.is_empty() {
        bail!(
            "incomplete review checklist; missing: {}",
            missing_checks.join(", ")
        );
    }

    let mut service = CorpusService::load_from_dir(opts.dir, DeploymentMode::BootstrapGrowth)
        .with_context(|| format!("failed to load corpus directory {}", opts.dir.display()))?;
    let ticket = service
        .ticket_queue()
        .get(&ticket_id)
        .cloned()
        .ok_or_else(|| {
            anyhow!(
                "ticket `{}` not found in corpus ticket queue",
                sanitize_single_line(ticket_id.as_str())
            )
        })?;
    if let Some(expected_anchor) = file_need_anchor {
        if expected_anchor != ticket.need.anchor_lp {
            bail!(
                "ticket file anchor_lp `{}` does not match queued ticket anchor_lp `{}`",
                sanitize_single_line(expected_anchor.as_str()),
                sanitize_single_line(ticket.need.anchor_lp.as_str())
            );
        }
    }
    if !matches!(
        ticket.status,
        TicketStatus::Open | TicketStatus::InStaging { .. }
    ) {
        bail!(
            "ticket `{}` is not open (status: {:?})",
            sanitize_single_line(ticket_id.as_str()),
            ticket.status
        );
    }

    match &draft.ticket_id {
        Some(existing) if existing != &ticket_id => {
            bail!(
                "draft ticket_id `{}` does not match target ticket `{}`",
                sanitize_single_line(existing.as_str()),
                sanitize_single_line(ticket_id.as_str())
            );
        }
        Some(_) => {}
        None => {
            draft.ticket_id = Some(ticket_id.clone());
        }
    }

    verify_draft_matches_need(&draft, &ticket.need)?;

    let (lattice, lattice_source) = match cli_lattice.or(embedded_lattice) {
        Some(explicit) => (explicit, "explicit"),
        None => (
            draft_to_verification_lattice(&draft, &ticket.need),
            "derived_from_draft",
        ),
    };
    let canonical_input_owned = opts
        .canonical_input
        .map(str::to_owned)
        .or(embedded_canonical)
        .unwrap_or_else(|| draft.surface.clone());
    let grade_verification = verify_fulfill_with_kg_grade(
        &lattice,
        lattice_source,
        &canonical_input_owned,
        &draft,
        &ticket.need,
    )?;

    let draft_id = draft.draft_id.clone();
    let sentence_id = draft.sentence_id.clone();
    let reviewer_id = review.reviewer_id.clone();

    let ingest = service
        .ingest_starter_pack_drafts(vec![StarterPackReview {
            candidate: draft,
            reviewer_id: review.reviewer_id,
            checklist: review.checklist,
        }])
        .context("failed to ingest candidate draft")?;
    if !ingest.quarantined.is_empty() || !ingest.approved.contains(&draft_id) {
        let reasons = ingest
            .quarantined
            .iter()
            .map(|(id, rs)| format!("{id}: {rs:?}"))
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "candidate draft `{}` failed approval gates and was quarantined: {}",
            sanitize_single_line(draft_id.as_str()),
            sanitize_single_line(&reasons)
        );
    }

    let (promotion, health) = if opts.enter_production {
        service
            .finalize_bootstrap_to_production()
            .context("failed to promote fulfilled draft and enter production_serve")?
    } else {
        let report = service
            .promote_staged()
            .context("failed to promote fulfilled draft")?;
        let health = service.diagnose_health();
        (report, health)
    };
    if !promotion.promoted_sentence_ids.contains(&sentence_id)
        || !promotion.fulfilled_ticket_ids.contains(&ticket_id)
    {
        bail!(
            "promotion did not publish sentence `{}` for ticket `{}`",
            sanitize_single_line(sentence_id.as_str()),
            sanitize_single_line(ticket_id.as_str())
        );
    }

    service
        .save_to_dir(opts.dir)
        .with_context(|| format!("failed to save corpus directory {}", opts.dir.display()))?;

    let snapshot = service.snapshot();
    let report = FulfillOutput {
        schema: FULFILL_REPORT_SCHEMA,
        fulfilled: true,
        ticket_id,
        draft_id,
        sentence_id,
        author_id,
        reviewer_id,
        anchor_lp: ticket.need.anchor_lp,
        co_target_lps: ticket.need.co_target_lps,
        grade_verification,
        ingest,
        promotion,
        deployment_mode: service.deployment_mode(),
        health,
        snapshot_version: snapshot.version(),
        snapshot_digest: snapshot.digest().clone(),
        approved_count: snapshot.len(),
    };
    write_pretty_json_if_requested(opts.out_path, &report)?;
    print_json(&report)
}
