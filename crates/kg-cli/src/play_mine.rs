use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;
use kg_contracts::{JlptBand, LpKind, RegisterFormality, sha256_hex};
use kg_corpus::{Formality, SentenceConstraints};
use kg_grade::RegisterPolicy;
use kg_rpc::{
    CoreSessionEngine, LoadedPreviewPack, PreviewPackItem, ProfileReplayInspection,
    load_preview_pack,
};
use kg_store::{LearnerEventPayload, StoredEvent};
use serde::{Deserialize, Serialize};

use crate::mistake_export::{
    build_mistake_report_from_db_events, discover_redb_files_with_sibling_archive,
    ensure_safe_export_path, hash_profile_id, read_redb_files_via_temp_copies,
    write_file_ensuring_parent,
};

pub const PLAY_MINE_SCHEMA: &str = "kotogram-play-mine/v1";
pub const PLAY_SEEN_LEDGER_SCHEMA: &str = "kotogram-play-seen-ledger/v1";
const CORE_JOURNAL_PREFIX: &str = "\x1ekg_core_v1:";
const ACTION_VOCAB_DEAL: &str = "vocab:deal";
const PLACEMENT_ACTION_STARTED: &str = "placement:started";
const MS_PER_DAY: f64 = 86_400_000.0;
const MS_PER_HOUR: i64 = 3_600_000;
const MAX_ALLOWED_SUPPORT_SAMPLE: usize = 24;
const MAX_OPTIONAL_WEAVE_INS: usize = 5;
const MAX_MISTAKE_POINTERS: usize = 10;

#[derive(Debug, Args)]
pub struct MinePlayArgs {
    /// Path to a `.redb` file or directory scanned recursively for `*.redb` (plus sibling `archive/*.redb`).
    #[arg(long = "db", value_name = "PATH", required = true)]
    pub dbs: Vec<PathBuf>,

    /// Path to a compiled `kotogram-dev-preview/v1` `pack.json`.
    #[arg(long, value_name = "PATH")]
    pub pack: PathBuf,

    /// Minimum distinct profiles required per ticket or hotspot.
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub min_profiles: usize,

    /// Separate JSON ledger path outside Git tracking already-seen tickets (never `mistake-mining/seen.json`).
    #[arg(long, value_name = "PATH")]
    pub seen_ledger: Option<PathBuf>,

    /// Record newly emitted tickets into `--seen-ledger`.
    #[arg(long, requires = "seen_ledger")]
    pub update_seen_ledger: bool,

    /// Optional destination JSON file path (refuses `.redb` and `.git`).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Lookahead window in hours for upcoming FSRS due urgency.
    #[arg(long, value_name = "H", default_value_t = 72)]
    pub lookahead_hours: u64,

    /// Recency window in days for `anti_repetition` novelty pressure.
    #[arg(long, value_name = "D", default_value_t = 14)]
    pub recency_days: u64,

    /// Recency window in turns for `anti_repetition` novelty pressure.
    #[arg(long, value_name = "T", default_value_t = 50)]
    pub recency_turns: u64,

    /// Maximum number of `co_target_pairs` tickets emitted.
    #[arg(long, value_name = "N", default_value_t = 25)]
    pub max_pairs: usize,

    /// Optional deterministic Unix epoch milliseconds clock for replay & unit tests.
    #[arg(long, value_name = "MS")]
    pub now_ms: Option<i64>,

    /// Optional `mqctl` queue name to enqueue clean aggregated tickets.
    #[arg(long, value_name = "QUEUE")]
    pub enqueue_mq: Option<String>,

    /// Minimum actionable ticket count before `--enqueue-mq` invokes `mqctl add` (unless `--flush` is set).
    #[arg(long, value_name = "N", default_value_t = 3)]
    pub min_batch: usize,

    /// Enqueue any non-empty batch even when actionable ticket count < `--min-batch`.
    #[arg(long)]
    pub flush: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayMineReport {
    pub schema: String,
    pub now_ms: i64,
    pub min_profiles: usize,
    pub lookahead_hours: u64,
    pub recency_days: u64,
    pub recency_turns: u64,
    pub max_pairs: usize,
    pub profiles_scanned: usize,
    pub anti_repetition_count: usize,
    pub co_target_pairs_count: usize,
    pub friction_hotspots_count: usize,
    pub anti_repetition: Vec<AntiRepetitionTicket>,
    pub co_target_pairs: Vec<CoTargetPairTicket>,
    pub friction_hotspots: Vec<FrictionHotspot>,
    pub mistakes_summary: MistakesSummary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AntiRepetitionTicket {
    pub ticket_key: String,
    pub bucket: String,
    pub anchor_lp: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub co_target_lps: Vec<String>,
    pub milestone_tier: u32,
    pub register_hint: Option<String>,
    pub band_hint: Option<String>,
    pub constraints: SentenceConstraints,
    pub allowed_support_sample: Vec<String>,
    pub overused_support_lps: Vec<String>,
    pub avoid_overused_support: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub writer_hint: Option<String>,
    pub naturalness_first: bool,
    pub demand_profiles: usize,
    pub priority_score: f64,
    pub eligible_pool_size: usize,
    pub unseen_count: usize,
    pub min_exposures: u32,
    pub max_exposures: u32,
    pub oldest_last_seen_days: Option<f64>,
    pub oldest_last_seen_turns_ago: Option<u64>,
    pub recent_exposure_count: u64,
    pub due_within_lookahead: bool,
    pub struggle_weight: f64,
    pub trigger_reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoTargetPairTicket {
    pub ticket_key: String,
    pub bucket: String,
    pub anchor_lp: String,
    pub co_target_lps: Vec<String>,
    pub milestone_tier: u32,
    pub register_hint: Option<String>,
    pub band_hint: Option<String>,
    pub constraints: SentenceConstraints,
    pub allowed_support_sample: Vec<String>,
    pub optional_weave_ins: Vec<String>,
    pub allow_reject_or_split: bool,
    pub naturalness_first: bool,
    pub passed_standalone_missed_in_sentence: bool,
    pub grammar_due_or_struggling: bool,
    pub vocab_due_or_struggling: bool,
    pub demand_profiles: usize,
    pub priority_score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrictionHotspot {
    pub ticket_key: String,
    pub bucket: String,
    pub prompt_id: String,
    pub target_lp: Option<String>,
    pub milestone_tier: u32,
    pub reason_tags: Vec<String>,
    pub exposures: u64,
    pub off_target_count: u64,
    pub moved_on_count: u64,
    pub hint_count: u64,
    pub hint_turns: u64,
    pub hint_rate: f64,
    pub feedback_count: u64,
    pub unseen_alt_challenge_count: u64,
    pub distinct_profiles: usize,
    pub priority_score: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MistakeSummaryPointer {
    pub prompt_id: String,
    pub target_lp: String,
    pub reject_reason: String,
    pub count: u64,
    pub distinct_profiles: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MistakesSummary {
    pub source_command: String,
    pub schema: String,
    pub min_profiles: usize,
    pub cluster_count: usize,
    pub total_rejects: u64,
    pub top_clusters: Vec<MistakeSummaryPointer>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaySeenLedgerEntry {
    bucket: String,
    anchor_lp: String,
    co_targets: Vec<String>,
    register: String,
    milestone_tier: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaySeenLedger {
    schema: String,
    entries: Vec<PlaySeenLedgerEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum CoreJournalTag {
    OffTarget {},
    MovedOn,
    #[serde(other)]
    Other,
}

#[derive(Debug, Default)]
struct ProfileScanSignals {
    total_turns: u64,
    prompt_timestamps_ms: BTreeMap<String, Vec<i64>>,
    prompt_last_turn: BTreeMap<String, u64>,
    exposed_anchor_lps: BTreeSet<String>,
    support_co_occurrences_by_anchor: BTreeMap<String, BTreeMap<String, u64>>,
    hint_count_by_lp: BTreeMap<String, u64>,
    friction_by_prompt: BTreeMap<String, PromptFrictionCounts>,
}

#[derive(Debug, Default, Clone)]
struct PromptFrictionCounts {
    exposures: u64,
    off_target_count: u64,
    moved_on_count: u64,
    hint_count: u64,
    hint_turns: u64,
    feedback_count: u64,
    unseen_alt_challenge_count: u64,
}

struct PackIndex<'a> {
    items: &'a [PreviewPackItem],
    items_by_id: BTreeMap<String, usize>,
    items_by_target_lp: BTreeMap<String, Vec<usize>>,
    joint_items_by_pair: BTreeMap<(String, String), Vec<usize>>,
    vocab_lp_ids: BTreeSet<String>,
    vocab_required_registers: BTreeMap<String, Option<Formality>>,
    item_required_registers: Vec<Option<Formality>>,
    lp_registers: BTreeMap<String, BTreeSet<Formality>>,
    lp_allows_any_register: BTreeSet<String>,
    lp_bands: BTreeMap<String, BTreeSet<JlptBand>>,
}

struct AntiRepObservation {
    register_hint: Option<String>,
    band_hint: Option<String>,
    constraints: SentenceConstraints,
    allowed_support_sample: Vec<String>,
    overused_support_lps: Vec<String>,
    eligible_pool_size: usize,
    unseen_count: usize,
    min_exposures: u32,
    max_exposures: u32,
    oldest_last_seen_days: Option<f64>,
    oldest_last_seen_turns_ago: Option<u64>,
    recent_exposure_count: u64,
    due_within_lookahead: bool,
    struggle_weight: f64,
    priority_score: f64,
    trigger_reasons: Vec<String>,
}

#[derive(Default)]
struct AntiRepAggregate {
    profile_hashes: BTreeSet<[u8; 32]>,
    observations: Vec<AntiRepObservation>,
}

struct PairObservation {
    band_hint: Option<String>,
    constraints: SentenceConstraints,
    allowed_support_sample: Vec<String>,
    optional_weave_ins: Vec<String>,
    passed_standalone_missed_in_sentence: bool,
    grammar_due_or_struggling: bool,
    vocab_due_or_struggling: bool,
    priority_score: f64,
}

#[derive(Default)]
struct PairAggregate {
    profile_hashes: BTreeSet<[u8; 32]>,
    observations: Vec<PairObservation>,
}

#[derive(Default)]
struct FrictionAggregate {
    profile_hashes: BTreeSet<[u8; 32]>,
    exposures: u64,
    off_target_count: u64,
    moved_on_count: u64,
    hint_count: u64,
    hint_turns: u64,
    feedback_count: u64,
    unseen_alt_challenge_count: u64,
}

#[derive(Debug, Clone)]
struct CandidateLpState {
    lp_id: String,
    due_urgency: f64,
    struggle_weight: f64,
    passed_standalone_missed_in_sentence: bool,
    is_due_or_struggling: bool,
}

pub fn run_mine_play(args: MinePlayArgs) -> Result<()> {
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
    if let Some(ref ledger_path) = args.seen_ledger {
        ensure_not_mistake_seen_ledger(ledger_path)?;
        if args.update_seen_ledger {
            ensure_safe_export_path(ledger_path)?;
        }
    }

    let now_ms = match args.now_ms {
        Some(ms) => ms,
        None => SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system clock before UNIX_EPOCH")?
            .as_millis()
            .min(i64::MAX as u128) as i64,
    };

    let loaded_pack = load_preview_pack(&args.pack)
        .map_err(|err| anyhow!("failed to load --pack: {}", err.static_message()))?;
    let engine = CoreSessionEngine::from_preview_pack(loaded_pack.clone())
        .map_err(|err| anyhow!("failed to initialize engine: {}", err.static_message()))?;

    let seen_entries = match args.seen_ledger.as_deref() {
        Some(path) => load_play_seen_ledger(path)?,
        None => BTreeSet::new(),
    };

    let db_files = discover_redb_files_with_sibling_archive(&args.dbs, true)?;
    let db_events = read_redb_files_via_temp_copies(&db_files)?;

    // Build mistake export summary from the exact same read-only DB copies and loaded pack
    // without reading or mutating `mistake-mining/seen.json`.
    let mistake_report = build_mistake_report_from_db_events(
        &loaded_pack,
        &db_events,
        args.min_profiles,
        &BTreeSet::new(),
    );
    let mistakes_summary = MistakesSummary {
        source_command: "kg corpus export-mistakes".to_owned(),
        schema: mistake_report.schema,
        min_profiles: mistake_report.min_profiles,
        cluster_count: mistake_report.cluster_count,
        total_rejects: mistake_report.total_rejects,
        top_clusters: mistake_report
            .clusters
            .into_iter()
            .take(MAX_MISTAKE_POINTERS)
            .map(|c| MistakeSummaryPointer {
                prompt_id: c.prompt_id,
                target_lp: c.target_lp,
                reject_reason: c.reject_reason,
                count: c.count,
                distinct_profiles: c.distinct_profiles,
            })
            .collect(),
    };

    // Merge events per profile across live + archive stores, deduplicating identical snapshots.
    let merged_profiles = merge_events_by_profile(&db_events);
    let pack_index = PackIndex::build(&loaded_pack);

    let mut anti_rep_agg: BTreeMap<String, AntiRepAggregate> = BTreeMap::new();
    let mut pair_agg: BTreeMap<(String, String, Option<String>), PairAggregate> = BTreeMap::new();
    let mut friction_agg: BTreeMap<String, FrictionAggregate> = BTreeMap::new();

    for (profile_id, events) in &merged_profiles {
        let profile_hash = hash_profile_id(profile_id);
        let inspection = engine.inspect_profile_replay(events);
        let signals = scan_profile_signals(events, &pack_index);

        collect_profile_anti_repetition(
            profile_hash,
            &inspection,
            &signals,
            &pack_index,
            &args,
            now_ms,
            &mut anti_rep_agg,
        );
        collect_profile_co_target_pairs(
            profile_hash,
            &inspection,
            &signals,
            &pack_index,
            &args,
            now_ms,
            &mut pair_agg,
        );
        collect_profile_friction(profile_hash, &signals, &mut friction_agg);
    }

    let mut anti_repetition =
        finalize_anti_repetition(anti_rep_agg, args.min_profiles, &seen_entries);
    let mut co_target_pairs =
        finalize_co_target_pairs(pair_agg, args.min_profiles, args.max_pairs, &seen_entries);
    let mut friction_hotspots =
        finalize_friction_hotspots(friction_agg, &pack_index, args.min_profiles, &seen_entries);

    // Ensure strict determinism even if floating point rounding produced ties.
    sort_anti_repetition(&mut anti_repetition);
    sort_co_target_pairs(&mut co_target_pairs);
    sort_friction_hotspots(&mut friction_hotspots);

    let report = PlayMineReport {
        schema: PLAY_MINE_SCHEMA.to_owned(),
        now_ms,
        min_profiles: args.min_profiles,
        lookahead_hours: args.lookahead_hours,
        recency_days: args.recency_days,
        recency_turns: args.recency_turns,
        max_pairs: args.max_pairs,
        profiles_scanned: merged_profiles.len(),
        anti_repetition_count: anti_repetition.len(),
        co_target_pairs_count: co_target_pairs.len(),
        friction_hotspots_count: friction_hotspots.len(),
        anti_repetition,
        co_target_pairs,
        friction_hotspots,
        mistakes_summary,
    };

    let mut encoded = serde_json::to_string_pretty(&report)?;
    encoded.push('\n');

    if let Some(ref out_path) = args.out {
        write_file_ensuring_parent(out_path, encoded.as_bytes())?;
    }
    print!("{encoded}");

    if args.update_seen_ledger {
        if let Some(ref ledger_path) = args.seen_ledger {
            let mut updated = seen_entries;
            for t in &report.anti_repetition {
                updated.insert(PlaySeenLedgerEntry {
                    bucket: t.bucket.clone(),
                    anchor_lp: t.anchor_lp.clone(),
                    co_targets: sorted_vec(&t.co_target_lps),
                    register: t.register_hint.clone().unwrap_or_else(|| "any".to_owned()),
                    milestone_tier: t.milestone_tier,
                });
            }
            for t in &report.co_target_pairs {
                updated.insert(PlaySeenLedgerEntry {
                    bucket: t.bucket.clone(),
                    anchor_lp: t.anchor_lp.clone(),
                    co_targets: sorted_vec(&t.co_target_lps),
                    register: t.register_hint.clone().unwrap_or_else(|| "any".to_owned()),
                    milestone_tier: t.milestone_tier,
                });
            }
            for f in &report.friction_hotspots {
                updated.insert(PlaySeenLedgerEntry {
                    bucket: f.bucket.clone(),
                    anchor_lp: f.prompt_id.clone(),
                    co_targets: Vec::new(),
                    register: "any".to_owned(),
                    milestone_tier: f.milestone_tier,
                });
            }
            write_play_seen_ledger(ledger_path, &updated)?;
        }
    }

    let actionable_count = report.anti_repetition.len()
        + report.co_target_pairs.len()
        + report.friction_hotspots.len();
    if let Some(ref queue) = args.enqueue_mq {
        if actionable_count > 0 && (actionable_count >= args.min_batch || args.flush) {
            enqueue_play_tickets_to_mq(queue.trim(), actionable_count, &encoded)?;
        }
    }

    Ok(())
}

impl<'a> PackIndex<'a> {
    fn build(loaded: &'a LoadedPreviewPack) -> Self {
        let items = loaded.pack.items.as_slice();
        let mut items_by_id = BTreeMap::new();
        let mut items_by_target_lp: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut item_all_lps = Vec::with_capacity(items.len());
        let mut item_required_registers = Vec::with_capacity(items.len());
        let mut lp_registers: BTreeMap<String, BTreeSet<Formality>> = BTreeMap::new();
        let mut lp_allows_any_register = BTreeSet::new();
        let mut lp_bands: BTreeMap<String, BTreeSet<JlptBand>> = BTreeMap::new();

        let mut vocab_lp_ids = BTreeSet::new();
        let mut vocab_required_registers = BTreeMap::new();
        for v in &loaded.pack.vocab_items {
            if v.is_eligible() || LpKind::is_vocab(v.lp_kind) {
                let lp_str = v.lp_id.as_str().to_owned();
                vocab_lp_ids.insert(lp_str.clone());
                let req = v.required_register.map(register_to_formality);
                vocab_required_registers.insert(lp_str.clone(), req);
                match req {
                    Some(f) => {
                        lp_registers.entry(lp_str.clone()).or_default().insert(f);
                    }
                    None => {
                        lp_allows_any_register.insert(lp_str.clone());
                    }
                }
                lp_bands.entry(lp_str).or_default().insert(v.band);
            }
        }

        for (idx, item) in items.iter().enumerate() {
            items_by_id.insert(item.id.clone(), idx);
            items_by_target_lp
                .entry(item.target_lp.clone())
                .or_default()
                .push(idx);

            let mut all_lps = BTreeSet::new();
            all_lps.insert(item.target_lp.clone());
            for sup in &item.support_lps {
                all_lps.insert(sup.clone());
            }
            for lp in item.lattice.all_target_lps() {
                all_lps.insert(lp.0);
            }
            item_all_lps.push(all_lps);

            let reg = match &item.lattice.register_policy {
                RegisterPolicy::Required { required, .. } => {
                    Some(grade_register_to_formality(*required))
                }
                RegisterPolicy::PreferredAllowAlternate { preferred, .. } => {
                    Some(grade_register_to_formality(*preferred))
                }
                RegisterPolicy::Any => None,
            };
            item_required_registers.push(reg);
            match reg {
                Some(f) => {
                    lp_registers
                        .entry(item.target_lp.clone())
                        .or_default()
                        .insert(f);
                }
                None => {
                    lp_allows_any_register.insert(item.target_lp.clone());
                }
            }
            if let Some(band) = item.band {
                lp_bands
                    .entry(item.target_lp.clone())
                    .or_default()
                    .insert(band);
            }
        }

        let mut joint_items_by_pair: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        for (idx, all_lps) in item_all_lps.iter().enumerate() {
            let mut grammars = Vec::new();
            let mut vocabs = Vec::new();
            for lp in all_lps {
                if is_vocab_lp_with_set(lp, &vocab_lp_ids) {
                    vocabs.push(lp);
                } else {
                    grammars.push(lp);
                }
            }
            for g in &grammars {
                for v in &vocabs {
                    joint_items_by_pair
                        .entry(((*g).clone(), (*v).clone()))
                        .or_default()
                        .push(idx);
                }
            }
        }

        Self {
            items,
            items_by_id,
            items_by_target_lp,
            joint_items_by_pair,
            vocab_lp_ids,
            vocab_required_registers,
            item_required_registers,
            lp_registers,
            lp_allows_any_register,
            lp_bands,
        }
    }

    fn is_vocab_lp(&self, lp_id: &str) -> bool {
        is_vocab_lp_with_set(lp_id, &self.vocab_lp_ids)
    }

    fn constraints_for_lp(
        &self,
        lp_id: &str,
        eligible_indices: &[usize],
    ) -> (Option<String>, SentenceConstraints) {
        let mut regs: BTreeSet<Formality> = BTreeSet::new();
        let mut has_any = false;
        let indices: Vec<usize> = if !eligible_indices.is_empty() {
            eligible_indices.to_vec()
        } else {
            self.items_by_target_lp
                .get(lp_id)
                .cloned()
                .unwrap_or_default()
        };

        for idx in indices {
            match self.item_required_registers.get(idx).copied().flatten() {
                Some(f) => {
                    regs.insert(f);
                }
                None => {
                    has_any = true;
                }
            }
        }

        if regs.is_empty() && !has_any {
            if let Some(set) = self.lp_registers.get(lp_id) {
                regs.extend(set.iter().copied());
            }
        }

        if regs.len() == 1 && !has_any {
            let f = *regs.iter().next().expect("checked len == 1");
            (
                Some(formality_str(f).to_owned()),
                SentenceConstraints::with_formality(f),
            )
        } else if !regs.is_empty() && !has_any {
            let hint = regs
                .iter()
                .map(|f| formality_str(*f))
                .collect::<Vec<_>>()
                .join(",");
            let constraints = SentenceConstraints {
                allowed_formalities: regs,
                ..SentenceConstraints::default()
            };
            (Some(hint), constraints)
        } else {
            (None, SentenceConstraints::default())
        }
    }

    fn band_hint_for_lp(&self, lp_id: &str) -> Option<String> {
        let bands = self.lp_bands.get(lp_id)?;
        let concrete: BTreeSet<JlptBand> = bands
            .iter()
            .copied()
            .filter(|b| !matches!(b, JlptBand::Cross | JlptBand::Unbanded))
            .collect();
        if concrete.len() == 1 {
            Some(band_str(*concrete.iter().next()?).to_owned())
        } else if bands.len() == 1 {
            Some(band_str(*bands.iter().next()?).to_owned())
        } else {
            None
        }
    }
}

fn is_vocab_lp_with_set(lp_id: &str, vocab_lp_ids: &BTreeSet<String>) -> bool {
    vocab_lp_ids.contains(lp_id)
        || lp_id.starts_with("lp:lex.")
        || lp_id.starts_with("lp:colloc.")
        || lp_id.starts_with("lp:ortho.")
}

fn merge_events_by_profile(
    db_events: &[BTreeMap<String, Vec<StoredEvent>>],
) -> BTreeMap<String, Vec<StoredEvent>> {
    let mut by_profile: BTreeMap<String, Vec<StoredEvent>> = BTreeMap::new();
    for per_db in db_events {
        for (profile_id, events) in per_db {
            by_profile
                .entry(profile_id.clone())
                .or_default()
                .extend(events.iter().cloned());
        }
    }
    for events in by_profile.values_mut() {
        events.sort_by_key(|ev| (ev.seq, ev.server_timestamp_ms, ev.request_id));
        let mut seen_keys = BTreeSet::new();
        events.retain(|ev| seen_keys.insert((ev.seq, ev.request_id, ev.server_timestamp_ms)));
    }
    by_profile
}

fn events_since_last_reset(events: &[StoredEvent]) -> &[StoredEvent] {
    events
        .iter()
        .rposition(|ev| matches!(ev.payload, LearnerEventPayload::ProfileReset { .. }))
        .map_or(events, |idx| &events[idx + 1..])
}

fn scan_profile_signals(events: &[StoredEvent], pack: &PackIndex<'_>) -> ProfileScanSignals {
    let mut signals = ProfileScanSignals::default();
    let recent = events_since_last_reset(events);
    let mut hinted_turn_by_session: BTreeMap<String, bool> = BTreeMap::new();

    for ev in recent {
        match &ev.payload {
            LearnerEventPayload::PromptAssigned {
                session_id,
                prompt_id,
                target_lp_ids,
                ..
            } => {
                signals.total_turns = signals.total_turns.saturating_add(1);
                let turn_idx = signals.total_turns;
                signals
                    .prompt_timestamps_ms
                    .entry(prompt_id.clone())
                    .or_default()
                    .push(ev.server_timestamp_ms);
                signals.prompt_last_turn.insert(prompt_id.clone(), turn_idx);
                hinted_turn_by_session.insert(session_id.clone(), false);

                signals
                    .friction_by_prompt
                    .entry(prompt_id.clone())
                    .or_default()
                    .exposures += 1;

                if let Some(&item_idx) = pack.items_by_id.get(prompt_id) {
                    let item = &pack.items[item_idx];
                    signals.exposed_anchor_lps.insert(item.target_lp.clone());
                    let sup_counts = signals
                        .support_co_occurrences_by_anchor
                        .entry(item.target_lp.clone())
                        .or_default();
                    let unique_sups: BTreeSet<&str> =
                        item.support_lps.iter().map(String::as_str).collect();
                    for sup in unique_sups {
                        *sup_counts.entry(sup.to_owned()).or_insert(0) += 1;
                    }
                } else {
                    for lp in target_lp_ids {
                        signals.exposed_anchor_lps.insert(lp.clone());
                    }
                }
            }
            LearnerEventPayload::AttemptApplied {
                prompt_id,
                display_mask,
                ..
            } => {
                if let Some(tag) = decode_journal_tag(display_mask) {
                    if matches!(tag, CoreJournalTag::OffTarget {}) {
                        signals
                            .friction_by_prompt
                            .entry(prompt_id.clone())
                            .or_default()
                            .off_target_count += 1;
                    }
                }
            }
            LearnerEventPayload::AttemptSubmitted {
                session_id,
                prompt_id,
                completed,
                display_mask,
                ..
            } => {
                if let Some(tag) = decode_journal_tag(display_mask) {
                    match tag {
                        CoreJournalTag::OffTarget {} => {
                            signals
                                .friction_by_prompt
                                .entry(prompt_id.clone())
                                .or_default()
                                .off_target_count += 1;
                        }
                        CoreJournalTag::MovedOn => {
                            signals
                                .friction_by_prompt
                                .entry(prompt_id.clone())
                                .or_default()
                                .moved_on_count += 1;
                        }
                        CoreJournalTag::Other => {}
                    }
                }
                if *completed {
                    hinted_turn_by_session.remove(session_id);
                }
            }
            LearnerEventPayload::HintIssued {
                session_id,
                prompt_id,
                hint_level,
            } => {
                if *hint_level > 0 {
                    let entry = signals
                        .friction_by_prompt
                        .entry(prompt_id.clone())
                        .or_default();
                    entry.hint_count += 1;
                    let hinted = hinted_turn_by_session
                        .entry(session_id.clone())
                        .or_insert(false);
                    if !*hinted {
                        entry.hint_turns += 1;
                        *hinted = true;
                    }
                    if let Some(&item_idx) = pack.items_by_id.get(prompt_id) {
                        let target_lp = &pack.items[item_idx].target_lp;
                        *signals
                            .hint_count_by_lp
                            .entry(target_lp.clone())
                            .or_insert(0) += 1;
                    }
                }
            }
            LearnerEventPayload::PromptGivenUp { session_id, .. } => {
                hinted_turn_by_session.remove(session_id);
            }
            LearnerEventPayload::FeedbackSubmitted {
                session_id,
                prompt_id,
                kind,
                ..
            } => {
                let entry = signals
                    .friction_by_prompt
                    .entry(prompt_id.clone())
                    .or_default();
                entry.feedback_count += 1;
                if kind == "unseen_alt_challenge" {
                    entry.unseen_alt_challenge_count += 1;
                    hinted_turn_by_session.remove(session_id);
                }
            }
            LearnerEventPayload::PreviewCommand {
                session_id, action, ..
            } => {
                if action == ACTION_VOCAB_DEAL || action == PLACEMENT_ACTION_STARTED {
                    hinted_turn_by_session.remove(session_id);
                }
            }
            LearnerEventPayload::SessionStarted { .. }
            | LearnerEventPayload::ProfileReset { .. } => {}
        }
    }

    signals
}

fn decode_journal_tag(display_mask: &str) -> Option<CoreJournalTag> {
    let body = display_mask.strip_prefix(CORE_JOURNAL_PREFIX)?;
    serde_json::from_str::<CoreJournalTag>(body).ok()
}

fn known_lps_for_profile(inspection: &ProfileReplayInspection) -> BTreeSet<String> {
    let mut known = inspection.introduced_lps.clone();
    known.extend(inspection.dual.production().records().keys().cloned());
    known
}

fn is_item_eligible(item: &PreviewPackItem, known_lps: &BTreeSet<String>) -> bool {
    item.support_lps
        .iter()
        .all(|sup| known_lps.contains(sup.as_str()))
}

fn collect_profile_anti_repetition(
    profile_hash: [u8; 32],
    inspection: &ProfileReplayInspection,
    signals: &ProfileScanSignals,
    pack: &PackIndex<'_>,
    args: &MinePlayArgs,
    now_ms: i64,
    agg: &mut BTreeMap<String, AntiRepAggregate>,
) {
    let known_lps = known_lps_for_profile(inspection);
    let mut active_lps = known_lps.clone();
    active_lps.extend(signals.exposed_anchor_lps.iter().cloned());

    let recency_days_ms = (args.recency_days as i64).saturating_mul(86_400_000);
    let horizon_ms =
        now_ms.saturating_add((args.lookahead_hours as i64).saturating_mul(MS_PER_HOUR));

    for anchor_lp in &active_lps {
        let Some(item_indices) = pack.items_by_target_lp.get(anchor_lp) else {
            continue;
        };
        let eligible_indices: Vec<usize> = item_indices
            .iter()
            .copied()
            .filter(|&idx| is_item_eligible(&pack.items[idx], &known_lps))
            .collect();

        let eligible_pool_size = eligible_indices.len();
        let mut unseen_count = 0usize;
        let mut min_exposures = u32::MAX;
        let mut max_exposures = 0u32;
        let mut recent_exposure_count = 0u64;
        let mut oldest_seen: Option<(i64, u64)> = None;

        for &idx in &eligible_indices {
            let prompt_id = &pack.items[idx].id;
            let timestamps = signals.prompt_timestamps_ms.get(prompt_id);
            let exp_count = timestamps.map_or(0, Vec::len) as u32;
            if exp_count == 0 {
                unseen_count += 1;
            }
            min_exposures = min_exposures.min(exp_count);
            max_exposures = max_exposures.max(exp_count);

            if let Some(ts_list) = timestamps {
                for &ts in ts_list {
                    if ts <= now_ms && now_ms.saturating_sub(ts) <= recency_days_ms {
                        recent_exposure_count += 1;
                    }
                }
                if let Some(&last_ms) = ts_list.last() {
                    let last_turn = signals
                        .prompt_last_turn
                        .get(prompt_id)
                        .copied()
                        .unwrap_or(0);
                    oldest_seen = Some(match oldest_seen {
                        None => (last_ms, last_turn),
                        Some((cur_ms, cur_turn)) => {
                            if (last_ms, last_turn) < (cur_ms, cur_turn) {
                                (last_ms, last_turn)
                            } else {
                                (cur_ms, cur_turn)
                            }
                        }
                    });
                }
            }
        }

        if eligible_pool_size == 0 {
            min_exposures = 0;
        }

        let (oldest_last_seen_days, oldest_last_seen_turns_ago) =
            if unseen_count == 0 && eligible_pool_size > 0 {
                match oldest_seen {
                    Some((last_ms, last_turn)) => {
                        let age_days = (now_ms.saturating_sub(last_ms).max(0) as f64) / MS_PER_DAY;
                        let turns_ago = signals.total_turns.saturating_sub(last_turn);
                        (Some(round4(age_days)), Some(turns_ago))
                    }
                    None => (None, None),
                }
            } else {
                (None, None)
            };

        let mut trigger_reasons = Vec::new();
        if unseen_count <= 1 {
            trigger_reasons.push("unseen_exhausted".to_owned());
        }
        if min_exposures >= 2 {
            trigger_reasons.push("min_exposures_ge_2".to_owned());
        }
        let recency_triggered = unseen_count == 0
            && oldest_last_seen_days
                .zip(oldest_last_seen_turns_ago)
                .is_some_and(|(days, turns)| {
                    days < args.recency_days as f64 || turns < args.recency_turns
                });
        if recency_triggered {
            trigger_reasons.push("short_recency".to_owned());
        }

        if trigger_reasons.is_empty() {
            continue;
        }

        let overused_support_lps: Vec<String> = signals
            .support_co_occurrences_by_anchor
            .get(anchor_lp)
            .map(|counts| {
                counts
                    .iter()
                    .filter(|(_, &cnt)| cnt >= 2)
                    .map(|(lp, _)| lp.clone())
                    .collect()
            })
            .unwrap_or_default();

        let (due_within_lookahead, due_urgency, struggle_weight) = compute_lp_urgency_and_struggle(
            anchor_lp,
            false,
            inspection,
            signals,
            now_ms,
            horizon_ms,
            args.lookahead_hours,
        );

        let novelty_deficit = if unseen_count == 0 { 2.0 } else { 1.0 };
        let repetition_pressure = novelty_deficit
            + f64::from(min_exposures) * 1.5
            + (recent_exposure_count as f64) * 0.25;
        let recency_pressure = if recency_triggered {
            let days = oldest_last_seen_days.unwrap_or(0.0);
            let turns = oldest_last_seen_turns_ago.unwrap_or(0) as f64;
            let days_ratio =
                ((args.recency_days as f64 - days).max(0.0)) / (args.recency_days.max(1) as f64);
            let turns_ratio =
                ((args.recency_turns as f64 - turns).max(0.0)) / (args.recency_turns.max(1) as f64);
            days_ratio.max(turns_ratio) * 2.0
        } else {
            0.0
        };
        let priority_score =
            round4(repetition_pressure + recency_pressure + due_urgency + struggle_weight);

        let (register_hint, constraints) = pack.constraints_for_lp(anchor_lp, &eligible_indices);
        let band_hint = pack.band_hint_for_lp(anchor_lp);
        let overused_set: BTreeSet<&str> =
            overused_support_lps.iter().map(String::as_str).collect();
        let allowed_support_sample =
            sample_allowed_support(&known_lps, anchor_lp, &[], &overused_set, pack);

        let entry = agg.entry(anchor_lp.clone()).or_default();
        entry.profile_hashes.insert(profile_hash);
        entry.observations.push(AntiRepObservation {
            register_hint,
            band_hint,
            constraints,
            allowed_support_sample,
            overused_support_lps,
            eligible_pool_size,
            unseen_count,
            min_exposures,
            max_exposures,
            oldest_last_seen_days,
            oldest_last_seen_turns_ago,
            recent_exposure_count,
            due_within_lookahead,
            struggle_weight,
            priority_score,
            trigger_reasons,
        });
    }
}

fn compute_lp_urgency_and_struggle(
    lp_id: &str,
    is_vocab: bool,
    inspection: &ProfileReplayInspection,
    signals: &ProfileScanSignals,
    now_ms: i64,
    horizon_ms: i64,
    lookahead_hours: u64,
) -> (bool, f64, f64) {
    let prod_rec = inspection.dual.production_record(lp_id);
    let vocab_rec = inspection.dual.standalone_record(lp_id);
    let cooldown_ms = inspection.cooldown_ready_ms_by_lp.get(lp_id).copied();

    let mut earliest_due_ms: Option<i64> = None;
    if let Some(rec) = prod_rec {
        let mut due = rec
            .raw_due_at
            .max(rec.next_eligible_at)
            .as_millis_saturating();
        if let Some(cd) = cooldown_ms {
            due = due.max(cd);
        }
        earliest_due_ms = Some(due);
    } else if let Some(cd) = cooldown_ms {
        earliest_due_ms = Some(cd);
    }
    if is_vocab {
        if let Some(vrec) = vocab_rec {
            let vdue = vrec
                .raw_due_at
                .max(vrec.next_eligible_at)
                .as_millis_saturating();
            earliest_due_ms = Some(earliest_due_ms.map_or(vdue, |cur| cur.min(vdue)));
        }
    }

    let window_ms = (lookahead_hours.max(1) as i64).saturating_mul(MS_PER_HOUR) as f64;
    let (due_within_lookahead, due_urgency) = match earliest_due_ms {
        Some(due_ms) if due_ms <= now_ms => (true, 2.0),
        Some(due_ms) if due_ms <= horizon_ms => {
            let frac = (horizon_ms.saturating_sub(due_ms) as f64) / window_ms;
            (true, round4(1.0 + frac.clamp(0.0, 1.0)))
        }
        _ => (false, 0.0),
    };

    let lapse = inspection.lapse_by_lp.get(lp_id);
    let consecutive_failures = lapse.map_or(0, |l| l.consecutive_failures);
    let consecutive_move_ons = lapse.map_or(0, |l| l.consecutive_move_ons);
    let prod_errors = prod_rec.map_or(0, |r| r.unaided_error_count);
    let vocab_lapses = if is_vocab {
        inspection.dual.dual_state(lp_id).consecutive_vocab_lapses
    } else {
        0
    };
    let vocab_errors = if is_vocab {
        vocab_rec.map_or(0, |r| r.unaided_error_count)
    } else {
        0
    };
    let hints = signals.hint_count_by_lp.get(lp_id).copied().unwrap_or(0);

    let struggle_weight = round4(
        f64::from(consecutive_failures) * 1.5
            + f64::from(consecutive_move_ons) * 1.0
            + f64::from(vocab_lapses) * 1.25
            + (prod_errors.min(5) as f64) * 0.4
            + (vocab_errors.min(5) as f64) * 0.3
            + (hints.min(5) as f64) * 0.25,
    );

    (due_within_lookahead, due_urgency, struggle_weight)
}

fn sample_allowed_support(
    known_lps: &BTreeSet<String>,
    anchor_lp: &str,
    co_targets: &[&str],
    avoid_set: &BTreeSet<&str>,
    pack: &PackIndex<'_>,
) -> Vec<String> {
    let mut preferred_vocab: Vec<String> = known_lps
        .iter()
        .filter(|lp| {
            lp.as_str() != anchor_lp
                && !co_targets.contains(&lp.as_str())
                && !avoid_set.contains(lp.as_str())
                && pack.is_vocab_lp(lp)
        })
        .cloned()
        .collect();
    if preferred_vocab.is_empty() {
        preferred_vocab = known_lps
            .iter()
            .filter(|lp| {
                lp.as_str() != anchor_lp
                    && !co_targets.contains(&lp.as_str())
                    && !avoid_set.contains(lp.as_str())
            })
            .cloned()
            .collect();
    }
    preferred_vocab.truncate(MAX_ALLOWED_SUPPORT_SAMPLE);
    preferred_vocab
}

fn collect_profile_co_target_pairs(
    profile_hash: [u8; 32],
    inspection: &ProfileReplayInspection,
    signals: &ProfileScanSignals,
    pack: &PackIndex<'_>,
    args: &MinePlayArgs,
    now_ms: i64,
    agg: &mut BTreeMap<(String, String, Option<String>), PairAggregate>,
) {
    let known_lps = known_lps_for_profile(inspection);
    let horizon_ms =
        now_ms.saturating_add((args.lookahead_hours as i64).saturating_mul(MS_PER_HOUR));

    let mut all_candidate_lps: BTreeSet<String> = known_lps.clone();
    all_candidate_lps.extend(signals.exposed_anchor_lps.iter().cloned());
    all_candidate_lps.extend(inspection.dual.standalone_records().keys().cloned());

    let mut grammar_candidates = Vec::new();
    let mut vocab_candidates = Vec::new();

    for lp_id in &all_candidate_lps {
        let is_vocab = pack.is_vocab_lp(lp_id);
        let (due_within_lookahead, due_urgency, struggle_weight) = compute_lp_urgency_and_struggle(
            lp_id,
            is_vocab,
            inspection,
            signals,
            now_ms,
            horizon_ms,
            args.lookahead_hours,
        );
        let passed_standalone_missed_in_sentence = is_vocab
            && inspection
                .dual
                .standalone_record(lp_id)
                .is_some_and(|r| r.unaided_correct_count > 0)
            && inspection
                .dual
                .production_record(lp_id)
                .is_some_and(|r| r.unaided_error_count > 0);
        let is_due_or_struggling =
            due_within_lookahead || struggle_weight > 0.0 || passed_standalone_missed_in_sentence;

        let cand = CandidateLpState {
            lp_id: lp_id.clone(),
            due_urgency,
            struggle_weight,
            passed_standalone_missed_in_sentence,
            is_due_or_struggling,
        };
        if is_vocab {
            if is_due_or_struggling {
                vocab_candidates.push(cand);
            }
        } else if is_due_or_struggling {
            grammar_candidates.push(cand);
        }
    }

    for gram in &grammar_candidates {
        for voc in &vocab_candidates {
            let Some((register_hint, constraints)) =
                compatible_register_constraints(&gram.lp_id, &voc.lp_id, pack)
            else {
                continue;
            };
            let Some((band_hint, band_bonus)) = compatible_band(&gram.lp_id, &voc.lp_id, pack)
            else {
                continue;
            };

            let unseen_joint_eligible =
                count_unseen_joint_eligible(&gram.lp_id, &voc.lp_id, &known_lps, signals, pack);
            if unseen_joint_eligible > 0 {
                continue;
            }

            let optional_weave_ins = select_optional_weave_ins(
                &gram.lp_id,
                &voc.lp_id,
                &grammar_candidates,
                &vocab_candidates,
                &known_lps,
                pack,
            );
            let allowed_support_sample = sample_allowed_support(
                &known_lps,
                &gram.lp_id,
                &[voc.lp_id.as_str()],
                &BTreeSet::new(),
                pack,
            );
            let priority_score = round4(
                if voc.passed_standalone_missed_in_sentence {
                    10.0
                } else {
                    0.0
                } + gram.due_urgency
                    + gram.struggle_weight
                    + voc.due_urgency
                    + voc.struggle_weight
                    + band_bonus,
            );

            let key = (gram.lp_id.clone(), voc.lp_id.clone(), register_hint.clone());
            let entry = agg.entry(key).or_default();
            entry.profile_hashes.insert(profile_hash);
            entry.observations.push(PairObservation {
                band_hint,
                constraints,
                allowed_support_sample,
                optional_weave_ins,
                passed_standalone_missed_in_sentence: voc.passed_standalone_missed_in_sentence,
                grammar_due_or_struggling: gram.is_due_or_struggling,
                vocab_due_or_struggling: voc.is_due_or_struggling,
                priority_score,
            });
        }
    }
}

fn count_unseen_joint_eligible(
    grammar_lp: &str,
    vocab_lp: &str,
    known_lps: &BTreeSet<String>,
    signals: &ProfileScanSignals,
    pack: &PackIndex<'_>,
) -> usize {
    let Some(indices) = pack
        .joint_items_by_pair
        .get(&(grammar_lp.to_owned(), vocab_lp.to_owned()))
    else {
        return 0;
    };
    indices
        .iter()
        .filter(|&&idx| {
            let item = &pack.items[idx];
            is_item_eligible(item, known_lps)
                && !signals.prompt_timestamps_ms.contains_key(&item.id)
        })
        .count()
}

fn compatible_register_constraints(
    grammar_lp: &str,
    vocab_lp: &str,
    pack: &PackIndex<'_>,
) -> Option<(Option<String>, SentenceConstraints)> {
    let gram_regs = pack.lp_registers.get(grammar_lp);
    let gram_any = pack.lp_allows_any_register.contains(grammar_lp)
        || gram_regs.is_none_or(BTreeSet::is_empty);

    let vocab_explicit = pack
        .vocab_required_registers
        .get(vocab_lp)
        .copied()
        .flatten();
    let voc_regs = pack.lp_registers.get(vocab_lp);
    let voc_any = match vocab_explicit {
        Some(_) => false,
        None => {
            pack.lp_allows_any_register.contains(vocab_lp)
                || pack.vocab_required_registers.contains_key(vocab_lp)
                || voc_regs.is_none_or(BTreeSet::is_empty)
        }
    };

    let effective_regs: BTreeSet<Formality> = match (gram_any, voc_any) {
        (true, true) => BTreeSet::new(),
        (false, true) => gram_regs.cloned().unwrap_or_default(),
        (true, false) => {
            if let Some(f) = vocab_explicit {
                BTreeSet::from([f])
            } else {
                voc_regs.cloned().unwrap_or_default()
            }
        }
        (false, false) => {
            let gset = gram_regs?;
            let vset: BTreeSet<Formality> = if let Some(f) = vocab_explicit {
                BTreeSet::from([f])
            } else {
                voc_regs?.clone()
            };
            let inter: BTreeSet<Formality> = gset.intersection(&vset).copied().collect();
            if inter.is_empty() {
                return None;
            }
            inter
        }
    };

    if effective_regs.is_empty() {
        Some((None, SentenceConstraints::default()))
    } else if effective_regs.len() == 1 {
        let f = *effective_regs.iter().next().expect("checked len == 1");
        Some((
            Some(formality_str(f).to_owned()),
            SentenceConstraints::with_formality(f),
        ))
    } else {
        let hint = effective_regs
            .iter()
            .map(|f| formality_str(*f))
            .collect::<Vec<_>>()
            .join(",");
        Some((
            Some(hint),
            SentenceConstraints {
                allowed_formalities: effective_regs,
                ..SentenceConstraints::default()
            },
        ))
    }
}

fn band_rank(band: JlptBand) -> Option<i32> {
    match band {
        JlptBand::N5 => Some(0),
        JlptBand::N4 => Some(1),
        JlptBand::N3 => Some(2),
        JlptBand::N2 => Some(3),
        JlptBand::N1 => Some(4),
        JlptBand::Cross | JlptBand::Unbanded => None,
    }
}

fn compatible_band(
    grammar_lp: &str,
    vocab_lp: &str,
    pack: &PackIndex<'_>,
) -> Option<(Option<String>, f64)> {
    let g_ranks: Vec<(JlptBand, i32)> = pack
        .lp_bands
        .get(grammar_lp)
        .into_iter()
        .flatten()
        .filter_map(|&b| band_rank(b).map(|r| (b, r)))
        .collect();
    let v_ranks: Vec<(JlptBand, i32)> = pack
        .lp_bands
        .get(vocab_lp)
        .into_iter()
        .flatten()
        .filter_map(|&b| band_rank(b).map(|r| (b, r)))
        .collect();

    if g_ranks.is_empty() || v_ranks.is_empty() {
        let hint = pack
            .band_hint_for_lp(grammar_lp)
            .or_else(|| pack.band_hint_for_lp(vocab_lp));
        return Some((hint, 0.25));
    }

    let mut best: Option<(i32, JlptBand)> = None;
    for &(gb, gr) in &g_ranks {
        for &(_, vr) in &v_ranks {
            let dist = (gr - vr).abs();
            if dist <= 1 && best.is_none_or(|(bd, _)| dist < bd) {
                best = Some((dist, gb));
            }
        }
    }

    best.map(|(dist, band)| {
        let bonus = if dist == 0 { 0.5 } else { 0.25 };
        (Some(band_str(band).to_owned()), bonus)
    })
}

fn select_optional_weave_ins(
    grammar_lp: &str,
    vocab_lp: &str,
    grammar_candidates: &[CandidateLpState],
    vocab_candidates: &[CandidateLpState],
    known_lps: &BTreeSet<String>,
    pack: &PackIndex<'_>,
) -> Vec<String> {
    let mut ranked: Vec<(i64, String)> = Vec::new();
    for cand in grammar_candidates.iter().chain(vocab_candidates.iter()) {
        if cand.lp_id == grammar_lp || cand.lp_id == vocab_lp {
            continue;
        }
        if !known_lps.contains(&cand.lp_id) {
            continue;
        }
        if compatible_register_constraints(grammar_lp, &cand.lp_id, pack).is_none()
            || compatible_band(grammar_lp, &cand.lp_id, pack).is_none()
        {
            continue;
        }
        let score_milli = ((cand.due_urgency + cand.struggle_weight) * 1000.0).round() as i64;
        ranked.push((score_milli, cand.lp_id.clone()));
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .map(|(_, lp)| lp)
        .take(MAX_OPTIONAL_WEAVE_INS)
        .collect()
}

fn collect_profile_friction(
    profile_hash: [u8; 32],
    signals: &ProfileScanSignals,
    agg: &mut BTreeMap<String, FrictionAggregate>,
) {
    for (prompt_id, counts) in &signals.friction_by_prompt {
        if counts.off_target_count == 0
            && counts.moved_on_count == 0
            && counts.hint_count == 0
            && counts.feedback_count == 0
        {
            continue;
        }
        let entry = agg.entry(prompt_id.clone()).or_default();
        entry.profile_hashes.insert(profile_hash);
        entry.exposures = entry.exposures.saturating_add(counts.exposures);
        entry.off_target_count = entry
            .off_target_count
            .saturating_add(counts.off_target_count);
        entry.moved_on_count = entry.moved_on_count.saturating_add(counts.moved_on_count);
        entry.hint_count = entry.hint_count.saturating_add(counts.hint_count);
        entry.hint_turns = entry.hint_turns.saturating_add(counts.hint_turns);
        entry.feedback_count = entry.feedback_count.saturating_add(counts.feedback_count);
        entry.unseen_alt_challenge_count = entry
            .unseen_alt_challenge_count
            .saturating_add(counts.unseen_alt_challenge_count);
    }
}

fn finalize_anti_repetition(
    agg: BTreeMap<String, AntiRepAggregate>,
    min_profiles: usize,
    seen_entries: &BTreeSet<PlaySeenLedgerEntry>,
) -> Vec<AntiRepetitionTicket> {
    let mut out = Vec::new();
    for (anchor_lp, entry) in agg {
        let demand_profiles = entry.profile_hashes.len();
        if demand_profiles < min_profiles || entry.observations.is_empty() {
            continue;
        }
        let min_exposures = entry
            .observations
            .iter()
            .map(|o| o.min_exposures)
            .max()
            .unwrap_or(0);
        let max_exposures = entry
            .observations
            .iter()
            .map(|o| o.max_exposures)
            .max()
            .unwrap_or(0);
        let milestone_tier = anti_repetition_milestone_tier(min_exposures);

        let register_hints: BTreeSet<&str> = entry
            .observations
            .iter()
            .filter_map(|o| o.register_hint.as_deref())
            .collect();
        let register_hint = if register_hints.len() == 1 {
            Some((*register_hints.iter().next().expect("checked len == 1")).to_owned())
        } else {
            entry.observations[0].register_hint.clone()
        };
        let register_key = register_hint.clone().unwrap_or_else(|| "any".to_owned());

        let ledger_entry = PlaySeenLedgerEntry {
            bucket: "anti_repetition".to_owned(),
            anchor_lp: anchor_lp.clone(),
            co_targets: Vec::new(),
            register: register_key.clone(),
            milestone_tier,
        };
        if seen_entries.contains(&ledger_entry) {
            continue;
        }

        let unseen_count = entry
            .observations
            .iter()
            .map(|o| o.unseen_count)
            .min()
            .unwrap_or(0);
        let eligible_pool_size = entry
            .observations
            .iter()
            .map(|o| o.eligible_pool_size)
            .min()
            .unwrap_or(0);
        let oldest_last_seen_days = entry
            .observations
            .iter()
            .filter_map(|o| o.oldest_last_seen_days)
            .reduce(f64::min);
        let oldest_last_seen_turns_ago = entry
            .observations
            .iter()
            .filter_map(|o| o.oldest_last_seen_turns_ago)
            .min();
        let recent_exposure_count: u64 = entry
            .observations
            .iter()
            .map(|o| o.recent_exposure_count)
            .sum();
        let due_within_lookahead = entry.observations.iter().any(|o| o.due_within_lookahead);
        let struggle_weight = round4(
            entry
                .observations
                .iter()
                .map(|o| o.struggle_weight)
                .fold(0.0_f64, f64::max),
        );
        let avg_priority = entry
            .observations
            .iter()
            .map(|o| o.priority_score)
            .sum::<f64>()
            / (entry.observations.len() as f64);
        let priority_score =
            round4(avg_priority + 0.5 * (demand_profiles.saturating_sub(1) as f64));

        let mut overused_set = BTreeSet::new();
        let mut support_set = BTreeSet::new();
        let mut reason_set = BTreeSet::new();
        for obs in &entry.observations {
            overused_set.extend(obs.overused_support_lps.iter().cloned());
            support_set.extend(obs.allowed_support_sample.iter().cloned());
            reason_set.extend(obs.trigger_reasons.iter().cloned());
        }
        let overused_support_lps: Vec<String> = overused_set.into_iter().collect();
        let allowed_support_sample: Vec<String> = support_set
            .into_iter()
            .filter(|lp| !overused_support_lps.contains(lp))
            .take(MAX_ALLOWED_SUPPORT_SAMPLE)
            .collect();
        let writer_hint = if overused_support_lps.is_empty() {
            None
        } else {
            Some("vary / avoid if natural".to_owned())
        };

        let first_obs = &entry.observations[0];
        let ticket_key = format_ticket_key(
            "anti_repetition",
            &anchor_lp,
            &[],
            &register_key,
            milestone_tier,
        );

        out.push(AntiRepetitionTicket {
            ticket_key,
            bucket: "anti_repetition".to_owned(),
            anchor_lp,
            co_target_lps: Vec::new(),
            milestone_tier,
            register_hint,
            band_hint: first_obs.band_hint.clone(),
            constraints: first_obs.constraints.clone(),
            allowed_support_sample,
            avoid_overused_support: overused_support_lps.clone(),
            overused_support_lps,
            writer_hint,
            naturalness_first: true,
            demand_profiles,
            priority_score,
            eligible_pool_size,
            unseen_count,
            min_exposures,
            max_exposures,
            oldest_last_seen_days,
            oldest_last_seen_turns_ago,
            recent_exposure_count,
            due_within_lookahead,
            struggle_weight,
            trigger_reasons: reason_set.into_iter().collect(),
        });
    }
    out
}

fn finalize_co_target_pairs(
    agg: BTreeMap<(String, String, Option<String>), PairAggregate>,
    min_profiles: usize,
    max_pairs: usize,
    seen_entries: &BTreeSet<PlaySeenLedgerEntry>,
) -> Vec<CoTargetPairTicket> {
    let mut out = Vec::new();
    for ((grammar_lp, vocab_lp, register_hint), entry) in agg {
        let demand_profiles = entry.profile_hashes.len();
        if demand_profiles < min_profiles || entry.observations.is_empty() {
            continue;
        }
        let co_targets = vec![vocab_lp.clone()];
        let milestone_tier = 1;
        let register_key = register_hint.clone().unwrap_or_else(|| "any".to_owned());
        let ledger_entry = PlaySeenLedgerEntry {
            bucket: "co_target_pairs".to_owned(),
            anchor_lp: grammar_lp.clone(),
            co_targets: co_targets.clone(),
            register: register_key.clone(),
            milestone_tier,
        };
        if seen_entries.contains(&ledger_entry) {
            continue;
        }

        let passed_standalone_missed_in_sentence = entry
            .observations
            .iter()
            .any(|o| o.passed_standalone_missed_in_sentence);
        let grammar_due_or_struggling = entry
            .observations
            .iter()
            .any(|o| o.grammar_due_or_struggling);
        let vocab_due_or_struggling = entry.observations.iter().any(|o| o.vocab_due_or_struggling);

        let mut support_set = BTreeSet::new();
        let mut weave_set = BTreeSet::new();
        for obs in &entry.observations {
            support_set.extend(obs.allowed_support_sample.iter().cloned());
            weave_set.extend(obs.optional_weave_ins.iter().cloned());
        }
        let avg_priority = entry
            .observations
            .iter()
            .map(|o| o.priority_score)
            .sum::<f64>()
            / (entry.observations.len() as f64);
        let priority_score =
            round4(avg_priority + 0.5 * (demand_profiles.saturating_sub(1) as f64));
        let first_obs = &entry.observations[0];
        let ticket_key = format_ticket_key(
            "co_target_pairs",
            &grammar_lp,
            &co_targets,
            &register_key,
            milestone_tier,
        );

        out.push(CoTargetPairTicket {
            ticket_key,
            bucket: "co_target_pairs".to_owned(),
            anchor_lp: grammar_lp,
            co_target_lps: co_targets,
            milestone_tier,
            register_hint,
            band_hint: first_obs.band_hint.clone(),
            constraints: first_obs.constraints.clone(),
            allowed_support_sample: support_set
                .into_iter()
                .take(MAX_ALLOWED_SUPPORT_SAMPLE)
                .collect(),
            optional_weave_ins: weave_set.into_iter().take(MAX_OPTIONAL_WEAVE_INS).collect(),
            allow_reject_or_split: true,
            naturalness_first: true,
            passed_standalone_missed_in_sentence,
            grammar_due_or_struggling,
            vocab_due_or_struggling,
            demand_profiles,
            priority_score,
        });
    }

    sort_co_target_pairs(&mut out);
    out.truncate(max_pairs);
    out
}

fn finalize_friction_hotspots(
    agg: BTreeMap<String, FrictionAggregate>,
    pack: &PackIndex<'_>,
    min_profiles: usize,
    seen_entries: &BTreeSet<PlaySeenLedgerEntry>,
) -> Vec<FrictionHotspot> {
    let mut out = Vec::new();
    for (prompt_id, entry) in agg {
        let distinct_profiles = entry.profile_hashes.len();
        if distinct_profiles < min_profiles {
            continue;
        }
        let denom = entry.exposures.max(entry.hint_turns).max(1) as f64;
        let hint_rate = round4((entry.hint_turns as f64 / denom).min(1.0));

        let mut reason_tags = Vec::new();
        if entry.off_target_count >= 2 {
            reason_tags.push("repeated_off_target".to_owned());
        }
        if entry.moved_on_count >= 2 {
            reason_tags.push("repeated_moved_on".to_owned());
        }
        if entry.hint_turns >= 2 && hint_rate >= 0.4 {
            reason_tags.push("high_hint_rate".to_owned());
        }
        if entry.unseen_alt_challenge_count >= 1 || entry.feedback_count >= 2 {
            reason_tags.push("feedback_submitted".to_owned());
        }

        if reason_tags.is_empty() {
            continue;
        }

        let total_friction =
            entry.off_target_count + entry.moved_on_count + entry.hint_count + entry.feedback_count;
        let milestone_tier = if total_friction >= 10 {
            10
        } else if total_friction >= 5 {
            5
        } else if total_friction >= 3 {
            3
        } else {
            1
        };

        let ledger_entry = PlaySeenLedgerEntry {
            bucket: "friction_hotspots".to_owned(),
            anchor_lp: prompt_id.clone(),
            co_targets: Vec::new(),
            register: "any".to_owned(),
            milestone_tier,
        };
        if seen_entries.contains(&ledger_entry) {
            continue;
        }

        let target_lp = pack
            .items_by_id
            .get(&prompt_id)
            .map(|&idx| pack.items[idx].target_lp.clone());
        let other_feedback = entry
            .feedback_count
            .saturating_sub(entry.unseen_alt_challenge_count);
        let priority_score = round4(
            (entry.off_target_count as f64) * 2.0
                + (entry.moved_on_count as f64) * 2.5
                + (entry.unseen_alt_challenge_count as f64) * 4.0
                + (other_feedback as f64) * 1.5
                + (entry.hint_turns as f64) * 1.0
                + hint_rate * 2.0
                + 0.5 * (distinct_profiles.saturating_sub(1) as f64),
        );
        let ticket_key =
            format_ticket_key("friction_hotspots", &prompt_id, &[], "any", milestone_tier);

        out.push(FrictionHotspot {
            ticket_key,
            bucket: "friction_hotspots".to_owned(),
            prompt_id,
            target_lp,
            milestone_tier,
            reason_tags,
            exposures: entry.exposures,
            off_target_count: entry.off_target_count,
            moved_on_count: entry.moved_on_count,
            hint_count: entry.hint_count,
            hint_turns: entry.hint_turns,
            hint_rate,
            feedback_count: entry.feedback_count,
            unseen_alt_challenge_count: entry.unseen_alt_challenge_count,
            distinct_profiles,
            priority_score,
        });
    }
    out
}

fn anti_repetition_milestone_tier(min_exposures: u32) -> u32 {
    if min_exposures >= 5 {
        5
    } else if min_exposures >= 3 {
        3
    } else if min_exposures >= 2 {
        2
    } else {
        1
    }
}

fn format_ticket_key(
    bucket: &str,
    anchor_lp: &str,
    co_targets: &[String],
    register: &str,
    milestone_tier: u32,
) -> String {
    let sorted_co = sorted_vec(co_targets);
    format!(
        "{bucket}|{anchor_lp}|{}|{register}|tier:{milestone_tier}",
        sorted_co.join(",")
    )
}

fn sorted_vec(items: &[String]) -> Vec<String> {
    let set: BTreeSet<&str> = items.iter().map(String::as_str).collect();
    set.into_iter().map(str::to_owned).collect()
}

fn sort_anti_repetition(items: &mut [AntiRepetitionTicket]) {
    items.sort_by(|a, b| {
        b.demand_profiles
            .cmp(&a.demand_profiles)
            .then_with(|| score_milli(b.priority_score).cmp(&score_milli(a.priority_score)))
            .then_with(|| a.anchor_lp.cmp(&b.anchor_lp))
            .then_with(|| a.register_hint.cmp(&b.register_hint))
            .then_with(|| a.ticket_key.cmp(&b.ticket_key))
    });
}

fn sort_co_target_pairs(items: &mut [CoTargetPairTicket]) {
    items.sort_by(|a, b| {
        b.passed_standalone_missed_in_sentence
            .cmp(&a.passed_standalone_missed_in_sentence)
            .then_with(|| b.demand_profiles.cmp(&a.demand_profiles))
            .then_with(|| score_milli(b.priority_score).cmp(&score_milli(a.priority_score)))
            .then_with(|| a.anchor_lp.cmp(&b.anchor_lp))
            .then_with(|| a.co_target_lps.cmp(&b.co_target_lps))
            .then_with(|| a.register_hint.cmp(&b.register_hint))
            .then_with(|| a.ticket_key.cmp(&b.ticket_key))
    });
}

fn sort_friction_hotspots(items: &mut [FrictionHotspot]) {
    items.sort_by(|a, b| {
        b.distinct_profiles
            .cmp(&a.distinct_profiles)
            .then_with(|| score_milli(b.priority_score).cmp(&score_milli(a.priority_score)))
            .then_with(|| a.prompt_id.cmp(&b.prompt_id))
            .then_with(|| a.ticket_key.cmp(&b.ticket_key))
    });
}

fn score_milli(v: f64) -> i64 {
    if v.is_finite() {
        (v * 10_000.0).round() as i64
    } else {
        0
    }
}

fn round4(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn register_to_formality(r: RegisterFormality) -> Formality {
    match r {
        RegisterFormality::Casual => Formality::Casual,
        RegisterFormality::Polite => Formality::Polite,
        RegisterFormality::Formal => Formality::Formal,
        RegisterFormality::Written => Formality::Written,
        RegisterFormality::Kenjougo => Formality::Kenjougo,
        RegisterFormality::Sonkeigo => Formality::Sonkeigo,
    }
}

fn grade_register_to_formality(r: kg_grade::Register) -> Formality {
    match r {
        kg_grade::Register::Casual | kg_grade::Register::Plain => Formality::Casual,
        kg_grade::Register::Polite => Formality::Polite,
        kg_grade::Register::Formal => Formality::Formal,
        kg_grade::Register::Written => Formality::Written,
        kg_grade::Register::Kenjougo => Formality::Kenjougo,
        kg_grade::Register::Sonkeigo => Formality::Sonkeigo,
    }
}

fn formality_str(f: Formality) -> &'static str {
    match f {
        Formality::Casual => "casual",
        Formality::Polite => "polite",
        Formality::Formal => "formal",
        Formality::Written => "written",
        Formality::Kenjougo => "kenjougo",
        Formality::Sonkeigo => "sonkeigo",
    }
}

fn band_str(b: JlptBand) -> &'static str {
    match b {
        JlptBand::N5 => "N5",
        JlptBand::N4 => "N4",
        JlptBand::N3 => "N3",
        JlptBand::N2 => "N2",
        JlptBand::N1 => "N1",
        JlptBand::Cross => "cross",
        JlptBand::Unbanded => "unbanded",
    }
}

fn ensure_not_mistake_seen_ledger(path: &Path) -> Result<()> {
    let comps: Vec<&str> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .collect();
    if comps
        .windows(2)
        .any(|w| w == ["mistake-mining", "seen.json"])
    {
        bail!("refusing to use mistake-mining/seen.json as --seen-ledger for mine-play");
    }
    Ok(())
}

fn load_play_seen_ledger(path: &Path) -> Result<BTreeSet<PlaySeenLedgerEntry>> {
    if !path.exists() {
        return Ok(BTreeSet::new());
    }
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read --seen-ledger {}", path.display()))?;
    let ledger: PlaySeenLedger = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse --seen-ledger JSON {}", path.display()))?;
    if ledger.schema != PLAY_SEEN_LEDGER_SCHEMA {
        bail!(
            "unsupported --seen-ledger schema `{}`; expected `{PLAY_SEEN_LEDGER_SCHEMA}`",
            ledger.schema
        );
    }
    Ok(ledger
        .entries
        .into_iter()
        .map(|mut e| {
            e.co_targets = sorted_vec(&e.co_targets);
            e
        })
        .collect())
}

fn write_play_seen_ledger(path: &Path, entries: &BTreeSet<PlaySeenLedgerEntry>) -> Result<()> {
    let ledger = PlaySeenLedger {
        schema: PLAY_SEEN_LEDGER_SCHEMA.to_owned(),
        entries: entries.iter().cloned().collect(),
    };
    let mut encoded = serde_json::to_string_pretty(&ledger)?;
    encoded.push('\n');
    write_file_ensuring_parent(path, encoded.as_bytes())
}

fn enqueue_play_tickets_to_mq(queue: &str, ticket_count: usize, report_json: &str) -> Result<()> {
    let digest = sha256_hex(report_json.as_bytes());
    let short_hash = &digest[..12];
    let key = format!("play-mining-{short_hash}");
    let title = format!("Mine {ticket_count} offline play-mining ticket(s)");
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
