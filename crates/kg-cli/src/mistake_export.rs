use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;
use kg_contracts::sha256_hex;
use kg_grade::{GradeSession, SlotId, SlotSpec, TurnOutcome, normalize_surface};
use kg_rpc::{LoadedPreviewPack, PreviewPackItem, load_preview_pack};
use kg_store::{LearnerEventPayload, RedbEventStore, StoreError, StoredEvent};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

pub const MISTAKE_EXPORT_SCHEMA: &str = "kotogram-mistake-export/v1";
pub const SEEN_LEDGER_SCHEMA: &str = "kotogram-mistake-seen-ledger/v1";
const CORE_JOURNAL_PREFIX: &str = "\x1ekg_core_v1:";
const ACTION_VOCAB_DEAL: &str = "vocab:deal";
const PLACEMENT_ACTION_STARTED: &str = "placement:started";

#[derive(Debug, Args)]
pub struct ExportMistakesArgs {
    /// Path to a `.redb` file or directory scanned recursively for `*.redb` (including `archive/*.redb`).
    #[arg(long = "db", value_name = "PATH", required = true)]
    pub dbs: Vec<PathBuf>,

    /// Path to a compiled `kotogram-dev-preview/v1` `pack.json` to replay turns against.
    #[arg(long, value_name = "PATH")]
    pub pack: PathBuf,

    /// Minimum distinct profiles required per exported mistake cluster.
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub min_profiles: usize,

    /// Optional JSON ledger path outside Git tracking already-seen `(prompt_id, normalized_input)` keys.
    #[arg(long, value_name = "PATH")]
    pub seen_ledger: Option<PathBuf>,

    /// Record exported `(prompt_id, normalized_input)` keys into `--seen-ledger`.
    #[arg(long, requires = "seen_ledger")]
    pub update_seen_ledger: bool,

    /// Optional destination JSON file path (defaults to stdout; refuses paths inside `.git` or `.redb`).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Optional `mqctl` queue name (e.g. `kotogram/work`) to enqueue clean aggregated clusters.
    #[arg(long, value_name = "QUEUE")]
    pub enqueue_mq: Option<String>,

    /// Minimum cluster count before `--enqueue-mq` invokes `mqctl add` (unless `--flush` is set).
    #[arg(long, value_name = "N", default_value_t = 3)]
    pub min_batch: usize,

    /// Enqueue any non-empty exported batch even when `clusters.len() < --min-batch`.
    #[arg(long)]
    pub flush: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MistakeCluster {
    pub prompt_id: String,
    pub target_lp: String,
    pub prompt_en: String,
    pub expected_answer: String,
    pub normalized_input: String,
    pub placed_before: Vec<String>,
    pub reject_reason: String,
    pub count: u64,
    pub distinct_profiles: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MistakeExportReport {
    pub schema: String,
    pub min_profiles: usize,
    pub cluster_count: usize,
    pub total_rejects: u64,
    pub clusters: Vec<MistakeCluster>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SeenLedgerEntry {
    prompt_id: String,
    normalized_input: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SeenLedger {
    schema: String,
    entries: Vec<SeenLedgerEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum CoreJournalEntry {
    Input { input: String },
    LoneFragment,
    NoOp,
    BeginPractice,
    UnfinishedInput,
}

#[derive(Default)]
struct ClusterAccumulator {
    count: u64,
    profile_hashes: BTreeSet<[u8; 32]>,
    placed_before_counts: BTreeMap<Vec<String>, u64>,
    reject_reason_counts: BTreeMap<&'static str, u64>,
}

struct ActiveReplayTurn {
    prompt_id: String,
    session: GradeSession,
    ordered_slots: Vec<SlotId>,
    hints_used: u32,
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create() -> Result<Self> {
        let dir = env::temp_dir().join(format!(
            "kg-mistake-export-{}-{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create temporary directory {}", dir.display()))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn run_export_mistakes(args: ExportMistakesArgs) -> Result<()> {
    if args.min_profiles == 0 {
        bail!("--min-profiles must be >= 1");
    }
    if args.min_batch == 0 {
        bail!("--min-batch must be >= 1");
    }
    if let Some(ref queue) = args.enqueue_mq {
        if queue.trim().is_empty() {
            bail!("--enqueue-mq queue name must not be empty");
        }
    }
    if let Some(ref out_path) = args.out {
        ensure_safe_export_path(out_path)?;
    }
    if args.update_seen_ledger {
        if let Some(ref ledger_path) = args.seen_ledger {
            ensure_safe_export_path(ledger_path)?;
        }
    }

    let loaded_pack = load_preview_pack(&args.pack)
        .map_err(|err| anyhow!("failed to load --pack: {}", err.static_message()))?;
    let seen_keys = match args.seen_ledger.as_deref() {
        Some(path) => load_seen_ledger(path)?,
        None => BTreeSet::new(),
    };

    let db_files = discover_redb_files(&args.dbs)?;
    let db_events = read_redb_files_via_temp_copies(&db_files)?;
    let report = build_mistake_report_from_db_events(
        &loaded_pack,
        &db_events,
        args.min_profiles,
        &seen_keys,
    );

    let mut encoded = serde_json::to_string_pretty(&report)?;
    encoded.push('\n');

    if let Some(ref out_path) = args.out {
        write_file_ensuring_parent(out_path, encoded.as_bytes())?;
    }
    print!("{encoded}");

    if args.update_seen_ledger {
        if let Some(ref ledger_path) = args.seen_ledger {
            let mut updated = seen_keys;
            for cluster in &report.clusters {
                updated.insert((cluster.prompt_id.clone(), cluster.normalized_input.clone()));
            }
            write_seen_ledger(ledger_path, &updated)?;
        }
    }

    if let Some(ref queue) = args.enqueue_mq {
        if !report.clusters.is_empty() && (report.clusters.len() >= args.min_batch || args.flush) {
            enqueue_clusters_to_mq(queue.trim(), report.clusters.len(), &encoded)?;
        }
    }

    Ok(())
}

/// Safely temp-copies each `.redb` file into a disposable `/tmp` directory, opens read-only
/// (repairing only the disposable temp copy if needed), reads & sorts all events per profile,
/// and deletes all temp copies when returning.
pub fn read_redb_files_via_temp_copies(
    db_files: &[PathBuf],
) -> Result<Vec<BTreeMap<String, Vec<StoredEvent>>>> {
    let temp_dir = TempDirGuard::create()?;
    let mut per_db_events = Vec::with_capacity(db_files.len());

    for (idx, db_path) in db_files.iter().enumerate() {
        let copy_path = temp_dir.path().join(format!("db_{idx}.redb"));
        fs::copy(db_path, &copy_path)
            .with_context(|| format!("failed to stage read-only copy of {}", db_path.display()))?;
        let store = match RedbEventStore::open_read_only(&copy_path) {
            Ok(store) => store,
            Err(StoreError::DatabaseRepairAborted(_)) => {
                // Live-sidecar copies retain `recovery_required` in the redb header, causing
                // `open_read_only` to abort repair; repair only the disposable temp copy, never `db_path`.
                #[cfg(unix)]
                if let Ok(meta) = fs::metadata(&copy_path) {
                    use std::os::unix::fs::PermissionsExt;
                    let mut perms = meta.permissions();
                    let mode = perms.mode();
                    if mode & 0o200 == 0 {
                        perms.set_mode(mode | 0o200);
                        let _ = fs::set_permissions(&copy_path, perms);
                    }
                }
                RedbEventStore::open(&copy_path).with_context(|| {
                    format!("failed to repair/open redb copy of {}", db_path.display())
                })?
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to open redb store {}", db_path.display()));
            }
        };
        let mut all_events = store
            .read_all_events()
            .with_context(|| format!("failed to read events from {}", db_path.display()))?;
        for events in all_events.values_mut() {
            events.sort_by_key(|ev| ev.seq);
        }
        per_db_events.push(all_events);
    }

    Ok(per_db_events)
}

/// Computes a `kotogram-mistake-export/v1` report from already-loaded per-DB event maps.
pub fn build_mistake_report_from_db_events(
    loaded_pack: &LoadedPreviewPack,
    db_events: &[BTreeMap<String, Vec<StoredEvent>>],
    min_profiles: usize,
    seen_keys: &BTreeSet<(String, String)>,
) -> MistakeExportReport {
    let mut pack_items: BTreeMap<String, &PreviewPackItem> = BTreeMap::new();
    let mut ordered_slots_by_id: BTreeMap<String, Vec<SlotId>> = BTreeMap::new();
    for item in &loaded_pack.pack.items {
        let mut ordered: Vec<&SlotSpec> = item.lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
        let slot_ids = ordered.into_iter().map(|s| s.id.clone()).collect();
        ordered_slots_by_id.insert(item.id.clone(), slot_ids);
        pack_items.insert(item.id.clone(), item);
    }

    let mut accumulators: BTreeMap<(String, String), ClusterAccumulator> = BTreeMap::new();
    for all_events in db_events {
        for (profile_id, events) in all_events {
            let profile_hash = hash_profile_id(profile_id);
            replay_profile_mistakes(
                profile_hash,
                events,
                &pack_items,
                &ordered_slots_by_id,
                &mut accumulators,
            );
        }
    }

    let mut clusters = Vec::new();
    for ((prompt_id, normalized_input), acc) in accumulators {
        let distinct_profiles = acc.profile_hashes.len() as u64;
        if (distinct_profiles as usize) < min_profiles {
            continue;
        }
        let key = (prompt_id.clone(), normalized_input.clone());
        if seen_keys.contains(&key) {
            continue;
        }
        let Some(item) = pack_items.get(&prompt_id) else {
            continue;
        };
        let placed_before = pick_most_common_placed(&acc.placed_before_counts);
        let reject_reason = pick_most_common_reason(&acc.reject_reason_counts);
        clusters.push(MistakeCluster {
            prompt_id,
            target_lp: item.target_lp.clone(),
            prompt_en: item.prompt.clone(),
            expected_answer: item.answer.clone(),
            normalized_input,
            placed_before,
            reject_reason: reject_reason.to_owned(),
            count: acc.count,
            distinct_profiles,
        });
    }

    clusters.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.distinct_profiles.cmp(&a.distinct_profiles))
            .then_with(|| a.prompt_id.cmp(&b.prompt_id))
            .then_with(|| a.normalized_input.cmp(&b.normalized_input))
    });

    let total_rejects = clusters.iter().map(|c| c.count).sum();
    MistakeExportReport {
        schema: MISTAKE_EXPORT_SCHEMA.to_owned(),
        min_profiles,
        cluster_count: clusters.len(),
        total_rejects,
        clusters,
    }
}

fn replay_profile_mistakes(
    profile_hash: [u8; 32],
    events: &[StoredEvent],
    pack_items: &BTreeMap<String, &PreviewPackItem>,
    ordered_slots_by_id: &BTreeMap<String, Vec<SlotId>>,
    accumulators: &mut BTreeMap<(String, String), ClusterAccumulator>,
) {
    let mut active_turns: BTreeMap<String, ActiveReplayTurn> = BTreeMap::new();

    for ev in events {
        let sid = ev.session_id.as_str();
        match &ev.payload {
            LearnerEventPayload::ProfileReset { .. } => {
                active_turns.clear();
            }
            LearnerEventPayload::PromptAssigned {
                session_id,
                prompt_id,
                ..
            } => {
                let maybe_session = pack_items.get(prompt_id.as_str()).and_then(|item| {
                    GradeSession::with_side_tables(
                        item.lattice.clone(),
                        item.slot_host_partials.clone(),
                        item.sentence_alternatives.clone(),
                    )
                    .ok()
                });
                if let Some(session) = maybe_session {
                    let ordered_slots = ordered_slots_by_id
                        .get(prompt_id.as_str())
                        .cloned()
                        .unwrap_or_default();
                    active_turns.insert(
                        session_id.clone(),
                        ActiveReplayTurn {
                            prompt_id: prompt_id.clone(),
                            session,
                            ordered_slots,
                            hints_used: 0,
                        },
                    );
                } else {
                    active_turns.remove(session_id);
                }
            }
            LearnerEventPayload::PromptGivenUp { session_id, .. } => {
                active_turns.remove(session_id);
            }
            LearnerEventPayload::FeedbackSubmitted {
                session_id, kind, ..
            } => {
                if kind == "unseen_alt_challenge" {
                    active_turns.remove(session_id);
                }
            }
            LearnerEventPayload::PreviewCommand {
                session_id, action, ..
            } => {
                if action == ACTION_VOCAB_DEAL || action == PLACEMENT_ACTION_STARTED {
                    active_turns.remove(session_id);
                }
            }
            LearnerEventPayload::HintIssued {
                prompt_id,
                hint_level,
                ..
            } => {
                if *hint_level > 0 {
                    if let Some(turn) = active_turns.get_mut(sid) {
                        if turn.prompt_id == *prompt_id && turn.hints_used == 0 {
                            let mut applied = false;
                            for slot_id in &turn.ordered_slots {
                                if !turn.session.filled_slots().contains_key(slot_id)
                                    && turn.session.apply_hint(slot_id).is_some()
                                {
                                    applied = true;
                                }
                            }
                            if applied {
                                turn.hints_used = 1;
                            }
                        }
                    }
                }
            }
            LearnerEventPayload::AttemptApplied {
                prompt_id,
                display_mask,
                ..
            } => {
                if let Some(turn) = active_turns.get_mut(sid) {
                    if turn.prompt_id == *prompt_id {
                        if let Some(input) = decode_journal_input(display_mask) {
                            record_replay_input(turn, &input, profile_hash, accumulators);
                        }
                    }
                }
            }
            LearnerEventPayload::AttemptSubmitted {
                prompt_id,
                completed,
                display_mask,
                ..
            } => {
                if let Some(turn) = active_turns.get_mut(sid) {
                    if turn.prompt_id == *prompt_id {
                        if let Some(input) = decode_journal_input(display_mask) {
                            record_replay_input(turn, &input, profile_hash, accumulators);
                        }
                    }
                }
                if *completed {
                    active_turns.remove(sid);
                }
            }
            LearnerEventPayload::SessionStarted { .. } => {}
        }
    }
}

fn record_replay_input(
    turn: &mut ActiveReplayTurn,
    raw_input: &str,
    profile_hash: [u8; 32],
    accumulators: &mut BTreeMap<(String, String), ClusterAccumulator>,
) {
    let placed_before = turn.session.learner_view().placed_fragments;
    let grade_turn = turn.session.submit(raw_input);
    let Some(reject_reason) = classify_unexplained_reject(&grade_turn.outcome) else {
        return;
    };
    let normalized = normalize_surface(raw_input);
    if is_noise_input(&normalized) {
        return;
    }

    let key = (turn.prompt_id.clone(), normalized);
    let acc = accumulators.entry(key).or_default();
    acc.count += 1;
    acc.profile_hashes.insert(profile_hash);
    *acc.placed_before_counts.entry(placed_before).or_insert(0) += 1;
    *acc.reject_reason_counts.entry(reject_reason).or_insert(0) += 1;
}

fn decode_journal_input(display_mask: &str) -> Option<String> {
    let body = display_mask.strip_prefix(CORE_JOURNAL_PREFIX)?;
    match serde_json::from_str::<CoreJournalEntry>(body).ok()? {
        CoreJournalEntry::Input { input } => Some(input),
        CoreJournalEntry::LoneFragment
        | CoreJournalEntry::NoOp
        | CoreJournalEntry::BeginPractice
        | CoreJournalEntry::UnfinishedInput => None,
    }
}

fn classify_unexplained_reject(outcome: &TurnOutcome) -> Option<&'static str> {
    match outcome {
        TurnOutcome::RejectedBranchConflict { .. } => Some("REJECT_BRANCH_CONFLICT"),
        TurnOutcome::RejectedOrderingViolation { .. } => Some("REJECT_ORDERING_VIOLATION"),
        TurnOutcome::RejectedLoneFragment { .. } => Some("REJECT_LONE_FRAGMENT"),
        TurnOutcome::Unrecognized { .. } => Some("REJECT_UNMATCHED_TOKEN"),
        TurnOutcome::Filled { .. }
        | TurnOutcome::AlreadyFilledNoOp { .. }
        | TurnOutcome::EmptyInputNoOp
        | TurnOutcome::SessionAlreadyFinalized { .. }
        | TurnOutcome::RejectedRegisterMismatch { .. }
        | TurnOutcome::RejectedContrastNearMiss { .. } => None,
    }
}

fn is_noise_input(normalized: &str) -> bool {
    if normalized.is_empty() || normalized.chars().count() <= 1 {
        return true;
    }
    !normalized.chars().any(char::is_alphanumeric)
}

pub fn hash_profile_id(profile_id: &str) -> [u8; 32] {
    Sha256::digest(profile_id.as_bytes()).into()
}

fn pick_most_common_placed(counts: &BTreeMap<Vec<String>, u64>) -> Vec<String> {
    counts
        .iter()
        .max_by_key(|(placed, freq)| (**freq, Reverse(*placed)))
        .map(|(placed, _)| placed.clone())
        .unwrap_or_default()
}

fn pick_most_common_reason(counts: &BTreeMap<&'static str, u64>) -> &'static str {
    counts
        .iter()
        .max_by_key(|(reason, freq)| (**freq, Reverse(**reason)))
        .map(|(reason, _)| *reason)
        .unwrap_or("REJECT_UNMATCHED_TOKEN")
}

fn discover_redb_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    discover_redb_files_with_sibling_archive(inputs, false)
}

pub fn discover_redb_files_with_sibling_archive(
    inputs: &[PathBuf],
    include_sibling_archive: bool,
) -> Result<Vec<PathBuf>> {
    let mut seen_canonical: BTreeSet<PathBuf> = BTreeSet::new();
    let mut discovered: Vec<PathBuf> = Vec::new();

    for input in inputs {
        let meta = fs::symlink_metadata(input)
            .with_context(|| format!("--db path does not exist: {}", input.display()))?;
        if meta.file_type().is_dir() || input.is_dir() {
            collect_redb_recursive(input, &mut seen_canonical, &mut discovered)?;
        } else {
            let canon = fs::canonicalize(input).unwrap_or_else(|_| input.clone());
            if seen_canonical.insert(canon) {
                discovered.push(input.clone());
            }
            if include_sibling_archive {
                if let Some(parent) = input.parent() {
                    let archive_dir = parent.join("archive");
                    if archive_dir.is_dir() {
                        collect_redb_recursive(&archive_dir, &mut seen_canonical, &mut discovered)?;
                    }
                }
            }
        }
    }

    discovered.sort();
    Ok(discovered)
}

fn collect_redb_recursive(
    dir: &Path,
    seen_canonical: &mut BTreeSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    let mut entries = fs::read_dir(dir)
        .with_context(|| format!("failed to read --db directory {}", dir.display()))?
        .collect::<std::io::Result<Vec<_>>>()
        .with_context(|| format!("failed to list --db directory {}", dir.display()))?;
    entries.sort_by_key(|entry| entry.file_name());

    for entry in entries {
        let path = entry.path();
        if entry.file_name().to_str() == Some(".git") {
            continue;
        }
        let file_type = entry
            .file_type()
            .with_context(|| format!("failed to inspect entry type for {}", path.display()))?;
        if file_type.is_dir() {
            collect_redb_recursive(&path, seen_canonical, out)?;
        } else if file_type.is_file() && is_redb_filename(&path) {
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if seen_canonical.insert(canon) {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn is_redb_filename(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("redb"))
        || path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().ends_with(".redb"))
}

fn has_git_component(path: &Path) -> bool {
    path.components()
        .any(|comp| matches!(comp, Component::Normal(seg) if seg == ".git"))
}

pub fn ensure_safe_export_path(path: &Path) -> Result<()> {
    if is_redb_filename(path) {
        bail!("refusing to write to .redb path");
    }
    if has_git_component(path) {
        bail!("refusing to write inside .git directory");
    }
    if let Ok(target) = fs::read_link(path) {
        if is_redb_filename(&target) {
            bail!("refusing to write through symlink targeting .redb path");
        }
        if has_git_component(&target) {
            bail!("refusing to write through symlink targeting .git");
        }
    }
    if let Ok(canon) = fs::canonicalize(path) {
        if is_redb_filename(&canon) {
            bail!("refusing to overwrite canonical .redb target");
        }
        if has_git_component(&canon) {
            bail!("refusing to overwrite canonical path inside .git");
        }
    } else if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                if has_git_component(&canon_parent) {
                    bail!("refusing to write inside canonical .git directory");
                }
            }
        }
    }
    if path.is_dir() {
        bail!("output path must be a file, not a directory");
    }
    Ok(())
}

pub fn write_file_ensuring_parent(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }
    }
    fs::write(path, bytes).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

fn load_seen_ledger(path: &Path) -> Result<BTreeSet<(String, String)>> {
    if !path.exists() {
        return Ok(BTreeSet::new());
    }
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read --seen-ledger {}", path.display()))?;
    let ledger: SeenLedger = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse --seen-ledger JSON {}", path.display()))?;
    if ledger.schema != SEEN_LEDGER_SCHEMA {
        bail!(
            "unsupported --seen-ledger schema `{}`; expected `{SEEN_LEDGER_SCHEMA}`",
            ledger.schema
        );
    }
    Ok(ledger
        .entries
        .into_iter()
        .map(|entry| (entry.prompt_id, entry.normalized_input))
        .collect())
}

fn write_seen_ledger(path: &Path, keys: &BTreeSet<(String, String)>) -> Result<()> {
    let entries = keys
        .iter()
        .map(|(prompt_id, normalized_input)| SeenLedgerEntry {
            prompt_id: prompt_id.clone(),
            normalized_input: normalized_input.clone(),
        })
        .collect();
    let ledger = SeenLedger {
        schema: SEEN_LEDGER_SCHEMA.to_owned(),
        entries,
    };
    let mut encoded = serde_json::to_string_pretty(&ledger)?;
    encoded.push('\n');
    write_file_ensuring_parent(path, encoded.as_bytes())
}

fn enqueue_clusters_to_mq(queue: &str, cluster_count: usize, report_json: &str) -> Result<()> {
    let digest = sha256_hex(report_json.as_bytes());
    let short_hash = &digest[..12];
    let key = format!("mistake-mining-{short_hash}");
    let title = format!("Mine {cluster_count} unexplained learner mistake cluster(s)");
    let mqctl_bin = env::var_os("KOTOGRAM_MQCTL_BIN").unwrap_or_else(|| "mqctl".into());

    let output = Command::new(&mqctl_bin)
        .args(["add", "--key", &key, "--body", report_json, queue, &title])
        .output()
        .context("failed to execute mqctl add")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "mqctl add failed (status {}): {}",
            output.status,
            stderr.trim()
        );
    }
    Ok(())
}
