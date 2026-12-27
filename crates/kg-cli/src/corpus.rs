use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use kg_contracts::{normalize_sha256, sha256_hex, CorpusTicket, FixtureKind};
use kg_corpus::freq::{
    rank_and_partition_vocab, rank_and_partition_vocab_with_rule,
    validate_utility_artifact_no_raw_text, AuditTier, FreqEngineConfig, LpFrequencyInput,
    LpUtilityArtifact, SensitivityGridReport, LP_UTILITY_SCHEMA,
};
use kg_corpus::obligations::{
    is_vocab_kind, parse_and_validate_vocab_obligations_json, scan_json_for_embedded_payloads,
    verify_disjoint_buckets, EditionStatus, ObligationViolation, TierPartitionRule,
    VocabObligationsManifest, VocabTier, VocabTierCounts,
};
use kg_corpus::{
    CorpusHealth, CorpusService, DeploymentMode, EditionId, GenerationTicket, HoldoutEntry,
    HoldoutWall, NoveltyHistory, PromotionReport, SnapshotDigest, SnapshotPolicy,
    StarterPackReview, StarterPackTarget,
};
use serde::de::{DeserializeOwned, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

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
        CorpusCommand::RankVocab { input, out, seed } => run_rank_vocab(&input, &out, seed),
        CorpusCommand::AuditVocab { manifest, utility } => {
            run_audit_vocab(&manifest, utility.as_deref())
        }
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

fn run_rank_vocab(input_path: &Path, out_path: &Path, seed_override: Option<u64>) -> Result<()> {
    ensure_safe_json_output_path(out_path)?;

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

    if let Some(seed) = seed_override {
        parsed.config.seed = seed;
    }

    let edition = match parsed.tier_partition_rule.as_ref() {
        Some(rule) => rank_and_partition_vocab_with_rule(
            &parsed.inputs,
            &parsed.edition,
            &parsed.config,
            rule,
        ),
        None => rank_and_partition_vocab(&parsed.inputs, &parsed.edition, &parsed.config),
    }
    .map_err(|e| {
        anyhow!(
            "rank-vocab failed: {}",
            sanitize_single_line(&e.to_string())
        )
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

    let bundle = LpUtilityBundle {
        schema: LP_UTILITY_SCHEMA.to_string(),
        edition: parsed.edition,
        rubric_eligible: false,
        seed: parsed.config.seed,
        tier_counts: edition.partition.counts,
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
    })
}

fn run_audit_vocab(manifest_path: &Path, utility_path: Option<&Path>) -> Result<()> {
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

    let (manifest, report) = match parse_and_validate_vocab_obligations_json(raw) {
        Ok(ok) => ok,
        Err(err) => {
            let clean_err = sanitize_single_line(&err.to_string());
            if let Ok(parsed) = serde_json::from_str::<VocabObligationsManifest>(raw) {
                let diag = parsed.validate();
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
        Some(path) => validate_utility_file_against_manifest(path, &manifest)?,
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
    })
}

fn validate_utility_file_against_manifest(
    utility_path: &Path,
    manifest: &VocabObligationsManifest,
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
