#![forbid(unsafe_code)]

//! D20 Row 7 simulation backend driven by `kg-rpc::CoreSessionEngine` + `RpcDispatcher`.
//!
//! Wires `CoreSessionEngine::from_preview_pack_with_seed` + `kg_input::InputEngine`
//! (`with_input_converter`) + `RedbEventStore` + `SharedVirtualClock` behind `SimBackend`
//! and a strictly segregated `PrivilegedOracle` across:
//! - `SentenceProduction` (including `slot_host_partials` and `#372` `sentence_alternatives`),
//! - `VocabStandalone` (Track L `vocab_items` + `answer_ruby`),
//! - `MixedInterleaved` (Track P + Track L),
//! - real-pack `CorpusGrowth` (`CorpusServiceSelector` -> miss -> ticket -> fallback -> promote -> hit),
//! - optional `CoreRpcStdioDriver` spawning `kg rpc --engine core --pack ...` over OS pipes.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use kg_cli::corpus_wire::CorpusServiceSelector;
use kg_cli::kg_contracts::{JlptBand, StudyActivityMode};
use kg_cli::kg_corpus::{
    canonical_content_hash, AuthorModelClass, ContentHash, ContentOrigin, CorpusService,
    DataRightsTag, DeploymentMode, DraftCandidate, DraftId, EditionId, Formality, GenerationTicket,
    HoldoutEntry, HoldoutWall, LinguisticValidity, LpId as CorpusLpId, LpSpanBinding, PoolKind,
    ReviewChecklist, SentenceId, SnapshotPolicy, SpanRole, TextSpan, TicketId, TicketStatus,
};
use kg_cli::kg_rpc::{
    load_preview_pack, parse_preview_pack_bytes, AuthContext, Clock, CoreSessionEngine,
    JsonRpcRequest, JsonRpcResponse, LoadedPreviewPack, PreviewPackItem, RpcDispatcher,
    ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_SESSION_REV_CONFLICT, JSONRPC_VERSION,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
    METHOD_FEEDBACK_SUBMIT, METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT,
    METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
};
use kg_grade::{Realization, Register, RegisterPolicy, SlotId};
use kg_input::{InputEngine, InputEvent};
use kg_store::{
    EventStore, EvidenceKind as StoreEvidenceKind, LearnerEventPayload, RedbEventStore, StoreConfig,
};
use serde::Serialize;
use serde_json::{json, Value};

use crate::blind_learner::BlindLearnerParams;
use crate::blind_preview::run_blind_preview_learner;
use crate::clock::{AttendanceRegime, SECONDS_PER_DAY};
use crate::privileged::{run_privileged_coverage, PrivilegedConfig};
use crate::protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, EvidenceKind, FeedbackKind, LpId, LpKind,
    OracleSnapshot, OracleStageSnapshot, PreviewDealMode, PreviewFeedbackSurface,
    PreviewPromptSurface, PrivilegedOracle, ProfileSummaryView, RequestId, RequestIdGen, RpcError,
    SessionNextResult, SessionRev, SimBackend, SimMode, StageCounts,
};
use crate::real_preview::{
    BlindBehaviorReport, DeadlockReproducerReport, FsrsRecordSummary, RealPreviewMetrics,
};
use crate::romaji::{feed_keystroke_stream, is_kana_or_punct, kana_to_romaji};

const DEFAULT_TICKET_LATENCY_SECS: u64 = 2 * 3_600;
const DEFAULT_MAX_TAIL_PEER_LAG: usize = 20;
const SIM_PROFILE_ID: &str = "sim-core-rpc-learner";
const SIM_SESSION_ID: &str = "sim-core-rpc-session";
const SIM_AUTHOR_ID: &str = "sim-core-rpc-author";
const SIM_REVIEWER_ID: &str = "sim-core-rpc-reviewer";

/// Explicit epistemic disclaimer attached to every `CoreRpcSimBackend` simulation report.
pub const CORE_RPC_EPISTEMIC_DISCLAIMER: &str =
    "CoreSessionEngine JSON-RPC pack simulation ONLY (rubric_points = 0): proves end-to-end \
     kg-input -> CoreSessionEngine -> kg-grade -> kg-schedule -> kg-corpus -> RedbEventStore \
     reachability, non-starvation, and zero-leakage mechanics; NOT empirical proof of human \
     learning.";

/// Pure `kg-input` romaji-to-kana converter injected into `CoreSessionEngine::with_input_converter`.
pub fn convert_with_input_engine(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut engine = InputEngine::default();
    for ch in trimmed.chars() {
        engine.apply(InputEvent::Key { ch });
    }
    engine
        .apply(InputEvent::Enter)
        .submitted
        .unwrap_or_default()
}

/// Shared deterministic virtual clock injected into `kg-rpc::RpcDispatcher`.
#[derive(Debug, Clone)]
struct SharedVirtualClock {
    now_ms: Arc<AtomicI64>,
}

impl SharedVirtualClock {
    fn new(initial_ms: i64) -> Self {
        Self {
            now_ms: Arc::new(AtomicI64::new(initial_ms)),
        }
    }

    fn set_ms(&self, ms: i64) {
        self.now_ms.store(ms, Ordering::SeqCst);
    }
}

impl Clock for SharedVirtualClock {
    fn now_ms(&self) -> i64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

/// Configuration for [`CoreRpcSimBackend`].
#[derive(Debug, Clone)]
pub struct CoreRpcSimConfig {
    pub seed: u64,
    pub mode: SimMode,
    pub activity_mode: StudyActivityMode,
    pub ticket_latency_secs: u64,
    pub required_unaided_correct_for_durable: u64,
    pub complete_when_all_durable: bool,
    pub serve_optional_when_caught_up: bool,
    pub vary_slot_order_by_seed: bool,
    pub enable_co_targets: bool,
    pub growth_holdback_per_batch: usize,
    pub max_tail_peer_lag: usize,
}

impl CoreRpcSimConfig {
    pub fn privileged(seed: u64, mode: SimMode, activity_mode: StudyActivityMode) -> Self {
        Self {
            seed,
            mode,
            activity_mode,
            ticket_latency_secs: DEFAULT_TICKET_LATENCY_SECS,
            required_unaided_correct_for_durable: 2,
            complete_when_all_durable: true,
            serve_optional_when_caught_up: false,
            vary_slot_order_by_seed: true,
            enable_co_targets: false,
            growth_holdback_per_batch: 1,
            max_tail_peer_lag: DEFAULT_MAX_TAIL_PEER_LAG,
        }
    }

    pub fn blind(seed: u64, mode: SimMode, activity_mode: StudyActivityMode) -> Self {
        Self {
            seed,
            mode,
            activity_mode,
            ticket_latency_secs: DEFAULT_TICKET_LATENCY_SECS,
            required_unaided_correct_for_durable: 2,
            complete_when_all_durable: false,
            serve_optional_when_caught_up: false,
            vary_slot_order_by_seed: false,
            enable_co_targets: false,
            growth_holdback_per_batch: 1,
            max_tail_peer_lag: DEFAULT_MAX_TAIL_PEER_LAG,
        }
    }
}

/// Quantitative tail-fairness and anti-starvation telemetry recorded per run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct TailStarvationMetrics {
    pub tail_lps_total: usize,
    pub tail_lps_unlocked: usize,
    pub tail_lps_admitted: usize,
    pub tail_unadmitted_count: usize,
    pub max_utility_peers_while_tail_waited: usize,
    pub max_consecutive_non_tail_while_tail_unlocked: usize,
    pub tail_starved_past_lag_count: usize,
    pub max_tail_peer_lag: usize,
    pub tail_reserved_admissions: u64,
    pub tail_starvation_ok: bool,
}

#[derive(Debug, Clone)]
struct ActiveCorePrompt {
    prompt_id: String,
    turn_id: String,
    lp_id: String,
    is_vocab: bool,
    deal_mode: PreviewDealMode,
    corpus_fallback_active: bool,
    good_stopping_point: bool,
    filled_slots: BTreeSet<SlotId>,
    locked_branches: BTreeMap<String, String>,
    placed_fragments: Vec<String>,
    hint_shown: bool,
    hint_text: Option<String>,
}

#[derive(Debug, Clone)]
enum CachedNextReply {
    Next(SessionRev, SessionNextResult),
}

#[derive(Debug, Clone)]
struct CachedNextEntry {
    fingerprint: String,
    reply: CachedNextReply,
}

#[derive(Debug, Clone, Default)]
struct TailTrackerState {
    unlocked_at_step: BTreeMap<LpId, usize>,
    admitted_at_step: BTreeMap<LpId, usize>,
    utility_peers_while_waited: BTreeMap<LpId, usize>,
    consecutive_non_tail: usize,
    max_consecutive_non_tail: usize,
    admitted_lps: BTreeSet<LpId>,
    tail_reserved_admissions: u64,
    step_counter: usize,
}

#[derive(Debug, Clone, Copy)]
struct CachedSrsTiming {
    rev: SessionRev,
    now_secs: u64,
    next_due_secs: Option<u64>,
    raw_next_due_secs: Option<u64>,
    cap_reached: bool,
}

/// Deterministic `SimBackend + PrivilegedOracle` backed by `CoreSessionEngine` +
/// `RpcDispatcher` + `RedbEventStore` + optional `CorpusService`.
pub struct CoreRpcSimBackend {
    loaded: Arc<LoadedPreviewPack>,
    config: CoreRpcSimConfig,
    now_secs: u64,
    clock: SharedVirtualClock,
    dispatcher: RpcDispatcher<RedbEventStore, CoreSessionEngine, SharedVirtualClock>,
    auth: AuthContext,
    corpus_service: Option<Arc<Mutex<CorpusService>>>,
    item_by_id: HashMap<String, usize>,
    items_by_lp: BTreeMap<String, Vec<usize>>,
    vocab_by_id: HashMap<String, usize>,
    vocab_by_lp: BTreeMap<String, Vec<usize>>,
    target_lps: Vec<LpId>,
    lp_kinds: BTreeMap<LpId, LpKind>,
    tail_lps: BTreeSet<LpId>,
    held_back_lps: BTreeSet<LpId>,
    staging_pool: BTreeMap<LpId, Vec<usize>>,
    scheduled_promotions: BTreeMap<String, u64>,
    seen_ticket_ids: BTreeSet<String>,
    promoted_sentence_ids: BTreeSet<String>,
    promoted_lps: BTreeSet<LpId>,
    next_draft_seq: u64,
    rev: SessionRev,
    rpc_seq: u64,
    activity_mode_sent: bool,
    active: Option<ActiveCorePrompt>,
    stages: OracleStageSnapshot,
    metrics: RealPreviewMetrics,
    early_consolidation_serves: u64,
    unexpected_idle_when_eligible: u64,
    misconfigured_empty_corpus_hits: u64,
    tail_tracker: TailTrackerState,
    next_cache: BTreeMap<String, CachedNextEntry>,
    last_synced_event_seq: u64,
    cached_event_count: usize,
    cached_lp_counts: BTreeMap<String, LpCounters>,
    target_lp_index: HashMap<String, usize>,
    cached_target_introduced: Vec<bool>,
    cached_target_durable: Vec<bool>,
    cached_target_progress: Vec<usize>,
    cached_introduced_lps: Vec<LpId>,
    cached_durable_lps: Vec<LpId>,
    cached_bounded_review_progress: usize,
    cached_known_lp_strings: BTreeSet<String>,
    cached_known_epoch: u64,
    cached_track_p_epoch: u64,
    cached_track_p_has_unintroduced: bool,
    events_dirty: bool,
    tail_tracker_checked_epoch: u64,
    tail_tracker_vocab_unlocked: bool,
    cached_engine_durable_count: usize,
    cached_engine_level_bps: usize,
    cached_srs_timing: Option<CachedSrsTiming>,
    last_dealt_prompt_id: Option<String>,
    last_dealt_lp_id: Option<String>,
    last_dealt_reason: Option<String>,
    last_turn_was_corpus_fallback: bool,
}

impl CoreRpcSimBackend {
    /// Opens a `kotogram-dev-preview/v1` pack from disk using an in-memory `RedbEventStore`.
    pub fn from_pack_path(path: &Path, config: CoreRpcSimConfig) -> Result<Self> {
        let loaded = load_preview_pack(path).map_err(|e| anyhow!("{e:?}"))?;
        let store = RedbEventStore::in_memory_with_config(StoreConfig {
            auto_checkpoint_every: 0,
            ..StoreConfig::default()
        })
        .context("failed to create in-memory redb store")?;
        Self::from_loaded_pack(loaded, store, config)
    }

    /// Opens a `kotogram-dev-preview/v1` pack from raw JSON bytes using an in-memory store.
    pub fn from_pack_bytes(bytes: &[u8], config: CoreRpcSimConfig) -> Result<Self> {
        let loaded = parse_preview_pack_bytes(bytes).map_err(|e| anyhow!("{e:?}"))?;
        let store = RedbEventStore::in_memory_with_config(StoreConfig {
            auto_checkpoint_every: 0,
            ..StoreConfig::default()
        })
        .context("failed to create in-memory redb store")?;
        Self::from_loaded_pack(loaded, store, config)
    }

    /// Builds a backend from an already-validated [`LoadedPreviewPack`] and [`RedbEventStore`].
    pub fn from_loaded_pack(
        loaded: LoadedPreviewPack,
        store: RedbEventStore,
        config: CoreRpcSimConfig,
    ) -> Result<Self> {
        Self::from_shared_loaded_pack(Arc::new(loaded), store, config)
    }

    /// Builds a backend sharing an immutable [`Arc<LoadedPreviewPack>`] across parallel runs.
    pub fn from_shared_loaded_pack(
        loaded: Arc<LoadedPreviewPack>,
        store: RedbEventStore,
        config: CoreRpcSimConfig,
    ) -> Result<Self> {
        let mut item_by_id = HashMap::new();
        let mut items_by_lp: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut vocab_by_id = HashMap::new();
        let mut vocab_by_lp: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut tail_lps = BTreeSet::new();
        let mut sentence_lps = BTreeSet::new();
        let mut vocab_lps = BTreeSet::new();

        for (idx, item) in loaded.pack.items.iter().enumerate() {
            if item.is_holdout == Some(true) {
                continue;
            }
            item_by_id.insert(item.id.clone(), idx);
            items_by_lp
                .entry(item.target_lp.clone())
                .or_default()
                .push(idx);
            sentence_lps.insert(LpId(item.target_lp.clone()));
            if item.is_tail.unwrap_or(item.band == Some(JlptBand::N1)) {
                tail_lps.insert(LpId(item.target_lp.clone()));
            }
        }
        for (idx, spec) in loaded.pack.vocab_items.iter().enumerate() {
            if !spec.is_eligible() {
                continue;
            }
            vocab_by_id.insert(spec.vocab_item_id.as_str().to_owned(), idx);
            vocab_by_lp
                .entry(spec.lp_id.as_str().to_owned())
                .or_default()
                .push(idx);
            vocab_lps.insert(LpId(spec.lp_id.as_str().to_owned()));
            if spec.is_tail || spec.band == JlptBand::N1 {
                tail_lps.insert(LpId(spec.lp_id.as_str().to_owned()));
            }
        }

        let target_set: BTreeSet<LpId> = match config.activity_mode {
            StudyActivityMode::SentenceProduction => sentence_lps.clone(),
            StudyActivityMode::VocabStandalone => vocab_lps.clone(),
            StudyActivityMode::MixedInterleaved => {
                sentence_lps.union(&vocab_lps).cloned().collect()
            }
        };
        tail_lps.retain(|lp| target_set.contains(lp));
        let target_lps: Vec<LpId> = target_set.into_iter().collect();

        let mut lp_kinds = BTreeMap::new();
        let mut stages = OracleStageSnapshot::default();
        for lp in &target_lps {
            let kind = if tail_lps.contains(lp) {
                LpKind::Tail
            } else if vocab_lps.contains(lp) {
                LpKind::Vocab
            } else {
                LpKind::Grammar
            };
            lp_kinds.insert(lp.clone(), kind);
            stage_mut(&mut stages, kind).total_lps += 1;
        }

        let mut engine =
            CoreSessionEngine::from_preview_pack_with_seed((*loaded).clone(), config.seed)
                .map_err(|e| anyhow!("failed to initialize CoreSessionEngine: {e:?}"))?
                .with_input_converter(convert_with_input_engine);

        let mut corpus_service = None;
        let mut held_back_lps = BTreeSet::new();
        let mut staging_pool: BTreeMap<LpId, Vec<usize>> = BTreeMap::new();
        let mut promoted_sentence_ids = BTreeSet::new();
        let mut promoted_lps = BTreeSet::new();
        let mut next_draft_seq = 0u64;

        if config.mode == SimMode::CorpusGrowth
            && config.activity_mode != StudyActivityMode::VocabStandalone
            && !loaded.pack.items.is_empty()
        {
            held_back_lps = select_growth_holdbacks(&loaded, config.growth_holdback_per_batch);
            let corpus_edition = EditionId::new(format!("unratified-sim-{}", &loaded.sha256[..12]));
            let mut holdout_entries = Vec::new();
            let mut initial_items = Vec::new();

            for (idx, item) in loaded.pack.items.iter().enumerate() {
                if item.is_holdout == Some(true) {
                    let mut targets = BTreeSet::new();
                    targets.insert(CorpusLpId::new(&item.target_lp));
                    holdout_entries.push(HoldoutEntry::new(
                        SentenceId::new(&item.id),
                        corpus_edition.clone(),
                        item.answer.clone(),
                        targets,
                    ));
                    continue;
                }
                let lp = LpId(item.target_lp.clone());
                if held_back_lps.contains(&lp) {
                    staging_pool.entry(lp).or_default().push(idx);
                } else {
                    initial_items.push(item);
                }
            }

            let policy = if loaded.pack.author == "symbolic_fixture" {
                SnapshotPolicy::AllowSymbolicFixtures
            } else {
                SnapshotPolicy::ProductionOnly
            };
            let mut service = CorpusService::bootstrap_empty(
                corpus_edition.clone(),
                policy,
                HoldoutWall::from_entries(holdout_entries),
            )
            .context("failed to initialize CorpusService for CoreRpcSimBackend")?;

            let mut required_formality_by_lp_hash: BTreeMap<(String, String), Formality> =
                BTreeMap::new();
            for item in &initial_items {
                if item.answer.trim().is_empty() {
                    continue;
                }
                if let RegisterPolicy::Required { required, .. } = &item.lattice.register_policy {
                    let norm_hash = kg_cli::kg_corpus::canonical_content_hash(&item.answer);
                    required_formality_by_lp_hash
                        .entry((item.target_lp.clone(), norm_hash.as_str().to_owned()))
                        .or_insert_with(|| register_to_formality(*required));
                }
            }

            let mut seen_hashes = BTreeSet::new();
            for item in &initial_items {
                if item.answer.trim().is_empty() {
                    continue;
                }
                let norm_hash = kg_cli::kg_corpus::canonical_content_hash(&item.answer);
                if !seen_hashes.insert(norm_hash.clone()) {
                    continue;
                }
                next_draft_seq += 1;
                let override_formality =
                    if matches!(item.lattice.register_policy, RegisterPolicy::Any) {
                        required_formality_by_lp_hash
                            .get(&(item.target_lp.clone(), norm_hash.as_str().to_owned()))
                            .copied()
                    } else {
                        None
                    };
                let draft = preview_item_to_draft(
                    item,
                    &corpus_edition,
                    &loaded.pack.author,
                    override_formality,
                    format!("sim-core-init-{next_draft_seq}"),
                    None,
                );
                if let Ok(did) = service.submit_draft(draft) {
                    if service
                        .approve_draft(&did, SIM_REVIEWER_ID, ReviewChecklist::all_passed())
                        .is_ok()
                    {
                        promoted_sentence_ids.insert(item.id.clone());
                        promoted_lps.insert(LpId(item.target_lp.clone()));
                    }
                }
            }
            // Promote the approved initial non-held-back items into the initial live corpus snapshot.
            if !promoted_sentence_ids.is_empty() {
                service
                    .promote_staged()
                    .context("failed to promote initial real-pack corpus snapshot")?;
            }
            service.set_deployment_mode(DeploymentMode::BootstrapGrowth);

            let shared_service = Arc::new(Mutex::new(service));
            let selector = Arc::new(CorpusServiceSelector::from_shared(Arc::clone(
                &shared_service,
            )));
            engine = engine
                .with_live_corpus(selector)
                .with_live_corpus_co_targets(config.enable_co_targets);
            corpus_service = Some(shared_service);
        }

        let clock = SharedVirtualClock::new(0);
        let dispatcher =
            RpcDispatcher::new(store, engine, clock.clone()).with_admin_inspector(true);

        let target_lp_index: HashMap<String, usize> = target_lps
            .iter()
            .enumerate()
            .map(|(idx, lp)| (lp.0.clone(), idx))
            .collect();
        let target_count = target_lps.len();

        let mut backend = Self {
            loaded,
            config,
            now_secs: 0,
            clock,
            dispatcher,
            auth: AuthContext::new(SIM_PROFILE_ID),
            corpus_service,
            item_by_id,
            items_by_lp,
            vocab_by_id,
            vocab_by_lp,
            target_lps,
            lp_kinds,
            tail_lps,
            held_back_lps,
            staging_pool,
            scheduled_promotions: BTreeMap::new(),
            seen_ticket_ids: BTreeSet::new(),
            promoted_sentence_ids,
            promoted_lps,
            next_draft_seq,
            rev: SessionRev(0),
            rpc_seq: 0,
            activity_mode_sent: false,
            active: None,
            stages,
            metrics: RealPreviewMetrics::default(),
            early_consolidation_serves: 0,
            unexpected_idle_when_eligible: 0,
            misconfigured_empty_corpus_hits: 0,
            tail_tracker: TailTrackerState::default(),
            next_cache: BTreeMap::new(),
            last_synced_event_seq: 0,
            cached_event_count: 0,
            cached_lp_counts: BTreeMap::new(),
            target_lp_index,
            cached_target_introduced: vec![false; target_count],
            cached_target_durable: vec![false; target_count],
            cached_target_progress: vec![0; target_count],
            cached_introduced_lps: Vec::new(),
            cached_durable_lps: Vec::new(),
            cached_bounded_review_progress: 0,
            cached_known_lp_strings: BTreeSet::new(),
            cached_known_epoch: 0,
            cached_track_p_epoch: u64::MAX,
            cached_track_p_has_unintroduced: false,
            events_dirty: true,
            tail_tracker_checked_epoch: u64::MAX,
            tail_tracker_vocab_unlocked: false,
            cached_engine_durable_count: 0,
            cached_engine_level_bps: 0,
            cached_srs_timing: None,
            last_dealt_prompt_id: None,
            last_dealt_lp_id: None,
            last_dealt_reason: None,
            last_turn_was_corpus_fallback: false,
        };
        backend.refresh_coverage_counts();
        Ok(backend)
    }

    pub fn loaded_pack(&self) -> &LoadedPreviewPack {
        &self.loaded
    }

    pub fn real_metrics(&self) -> Result<RealPreviewMetrics> {
        let mut m = self.metrics.clone();
        let delta = self
            .dispatcher
            .store()
            .read_events(SIM_PROFILE_ID, self.last_synced_event_seq)?;
        m.persisted_events = self.cached_event_count + delta.len();
        Ok(m)
    }

    pub fn early_consolidation_serves(&self) -> u64 {
        self.early_consolidation_serves
    }

    pub fn unexpected_idle_when_eligible(&self) -> u64 {
        self.unexpected_idle_when_eligible
    }

    pub fn misconfigured_empty_corpus_hits(&self) -> u64 {
        self.misconfigured_empty_corpus_hits
    }

    pub fn corpus_snapshot_version(&self) -> u64 {
        self.corpus_service
            .as_ref()
            .and_then(|s| s.lock().ok().map(|g| g.snapshot().version()))
            .unwrap_or(0)
    }

    pub fn tail_metrics(&self, require_all_admitted: bool) -> TailStarvationMetrics {
        let mut max_peers = 0usize;
        let mut starved_past_lag = 0usize;
        let mut unadmitted = 0usize;
        for tlp in &self.tail_lps {
            if !self.tail_tracker.admitted_at_step.contains_key(tlp) {
                unadmitted += 1;
            }
            if let Some(&waited) = self.tail_tracker.utility_peers_while_waited.get(tlp) {
                max_peers = max_peers.max(waited);
                let rank_k = if let Some(&u_step) = self.tail_tracker.unlocked_at_step.get(tlp) {
                    let a_step = self
                        .tail_tracker
                        .admitted_at_step
                        .get(tlp)
                        .copied()
                        .unwrap_or(usize::MAX);
                    let tlp_is_vocab = tlp.0.starts_with("lp:lex.");
                    let ahead = self
                        .tail_tracker
                        .admitted_at_step
                        .iter()
                        .filter(|(other, &oa)| {
                            other.0.starts_with("lp:lex.") == tlp_is_vocab
                                && oa >= u_step
                                && oa < a_step
                                && self
                                    .tail_tracker
                                    .unlocked_at_step
                                    .get(*other)
                                    .is_some_and(|&ou| ou <= u_step)
                        })
                        .count();
                    1 + ahead
                } else {
                    1
                };
                let allowed_lag = rank_k.saturating_mul(self.config.max_tail_peer_lag);
                if waited > allowed_lag {
                    starved_past_lag += 1;
                }
            }
        }
        let head_of_line_ok = self.tail_tracker.max_consecutive_non_tail
            <= self.config.max_tail_peer_lag
            && starved_past_lag == 0;
        let tail_starvation_ok = if require_all_admitted {
            unadmitted == 0 && head_of_line_ok
        } else {
            head_of_line_ok
        };
        TailStarvationMetrics {
            tail_lps_total: self.tail_lps.len(),
            tail_lps_unlocked: self.tail_tracker.unlocked_at_step.len(),
            tail_lps_admitted: self.tail_tracker.admitted_at_step.len(),
            tail_unadmitted_count: unadmitted,
            max_utility_peers_while_tail_waited: max_peers,
            max_consecutive_non_tail_while_tail_unlocked: self
                .tail_tracker
                .max_consecutive_non_tail,
            tail_starved_past_lag_count: starved_past_lag,
            max_tail_peer_lag: self.config.max_tail_peer_lag,
            tail_reserved_admissions: self.tail_tracker.tail_reserved_admissions,
            tail_starvation_ok,
        }
    }

    pub fn vocab_standalone_counts(&self) -> (usize, usize, usize) {
        let req = self.config.required_unaided_correct_for_durable.max(1);
        let counts = self.lp_evidence_counts();
        let total = self.vocab_by_lp.len();
        let mut reached = 0usize;
        let mut durable = 0usize;
        for lp in self.vocab_by_lp.keys() {
            if let Some(c) = counts.get(lp) {
                if c.vocab_introduced {
                    reached += 1;
                }
                if c.vocab_ok >= req {
                    durable += 1;
                }
            }
        }
        (total, reached, durable)
    }

    pub fn fsrs_summaries(&self) -> BTreeMap<String, FsrsRecordSummary> {
        let counts = self.lp_evidence_counts();
        self.target_lps
            .iter()
            .filter_map(|lp| {
                let c = counts.get(&lp.0)?;
                if c.reviews == 0 && c.ok == 0 && c.err == 0 {
                    return None;
                }
                Some((
                    lp.0.clone(),
                    FsrsRecordSummary {
                        review_count: c.reviews,
                        unaided_correct_count: c.ok,
                        unaided_error_count: c.err,
                        last_interval_days: 0.0,
                        last_s90_days: 0.0,
                    },
                ))
            })
            .collect()
    }

    /// Promotes any scheduled corpus tickets whose simulated latency has elapsed.
    pub fn promote_ready_tickets(&mut self) -> usize {
        if self.config.mode != SimMode::CorpusGrowth {
            return 0;
        }
        let Some(ref shared) = self.corpus_service else {
            return 0;
        };
        let ready_ids: Vec<String> = self
            .scheduled_promotions
            .iter()
            .filter(|(_, ready_at)| **ready_at <= self.now_secs)
            .map(|(tid, _)| tid.clone())
            .collect();
        if ready_ids.is_empty() {
            return 0;
        }

        let Ok(mut service) = shared.lock() else {
            return 0;
        };
        let edition = service.snapshot().edition().clone();
        let mut submitted_any = false;
        let mut fulfilled_ids = Vec::new();
        let mut batch_hashes: BTreeSet<ContentHash> = BTreeSet::new();

        for raw_tid in ready_ids {
            let tid = TicketId(raw_tid.clone());
            let Some(ticket) = service.ticket_queue().get(&tid).cloned() else {
                self.scheduled_promotions.remove(&raw_tid);
                continue;
            };
            if !matches!(
                ticket.status,
                TicketStatus::Open | TicketStatus::InStaging { .. }
            ) {
                self.scheduled_promotions.remove(&raw_tid);
                continue;
            }
            let anchor = LpId(ticket.need.anchor_lp.as_str().to_owned());
            let Some(pool) = self.staging_pool.get(&anchor) else {
                self.scheduled_promotions.remove(&raw_tid);
                continue;
            };
            let selected = select_ticket_pool_candidate(
                &self.loaded.pack.items,
                pool,
                &ticket,
                &self.promoted_sentence_ids,
                &service,
                &batch_hashes,
            );
            let Some((idx, override_formality)) = selected else {
                self.scheduled_promotions.remove(&raw_tid);
                continue;
            };
            let item = &self.loaded.pack.items[idx];
            batch_hashes.insert(canonical_content_hash(&item.answer));
            self.next_draft_seq += 1;
            let draft = preview_item_to_draft(
                item,
                &edition,
                &self.loaded.pack.author,
                override_formality,
                format!("sim-core-growth-{}", self.next_draft_seq),
                Some(tid.clone()),
            );
            if let Ok(did) = service.submit_draft(draft) {
                if service
                    .approve_draft(&did, SIM_REVIEWER_ID, ReviewChecklist::all_passed())
                    .is_ok()
                {
                    submitted_any = true;
                    fulfilled_ids.push((raw_tid, item.id.clone(), anchor));
                }
            }
        }

        if !submitted_any {
            return 0;
        }
        match service.promote_staged() {
            Ok(report) => {
                let promoted_set: BTreeSet<&str> = report
                    .promoted_sentence_ids
                    .iter()
                    .map(SentenceId::as_str)
                    .collect();
                let mut count = 0usize;
                for (raw_tid, sid, anchor) in fulfilled_ids {
                    if promoted_set.contains(sid.as_str()) {
                        self.promoted_sentence_ids.insert(sid);
                        self.promoted_lps.insert(anchor);
                        self.scheduled_promotions.remove(&raw_tid);
                        count += 1;
                    }
                }
                self.stages.corpus_tickets_promoted = self
                    .stages
                    .corpus_tickets_promoted
                    .saturating_add(count as u64);
                count
            }
            Err(_) => 0,
        }
    }

    fn call_rpc(
        &mut self,
        method: &str,
        params: Value,
        expected_rev: SessionRev,
        req_id: &RequestId,
    ) -> Result<(Value, bool), RpcError> {
        self.rpc_seq = self.rpc_seq.saturating_add(1);
        self.events_dirty = true;
        let resp: JsonRpcResponse = self.dispatcher.handle_request(
            &self.auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(self.rpc_seq)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        if let Some(err) = resp.error {
            return Err(match err.code {
                ERR_SESSION_REV_CONFLICT => RpcError::StaleSessionRev {
                    expected: expected_rev,
                    actual: self.rev,
                },
                ERR_IDEMPOTENCY_PAYLOAD_MISMATCH => RpcError::IdempotencyConflict {
                    request_id: req_id.0.clone(),
                },
                _ => RpcError::InvalidRequest(err.message),
            });
        }
        let result = resp
            .result
            .ok_or_else(|| RpcError::InvalidRequest("missing JSON-RPC result".to_owned()))?;
        let replayed = result
            .get("idempotent_replay")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if replayed {
            self.stages.duplicate_req_replays += 1;
        }
        Ok((result, replayed))
    }

    fn inspect_srs(&self) -> Option<Value> {
        let resp = self.dispatcher.handle_request(
            &self.auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(self.rpc_seq.saturating_add(1))),
                method: METHOD_ADMIN_SRS_INSPECTOR.to_owned(),
                params: Some(json!({ "session_id": SIM_SESSION_ID })),
            },
        );
        resp.result
    }

    fn is_lp_introduced_counter(&self, c: &LpCounters) -> bool {
        match self.config.activity_mode {
            StudyActivityMode::SentenceProduction => c.prod_introduced,
            StudyActivityMode::VocabStandalone => c.vocab_introduced,
            StudyActivityMode::MixedInterleaved => c.prod_introduced || c.vocab_introduced,
        }
    }

    fn is_lp_durable_counter(&self, lp_id: &str, c: &LpCounters, req: u64) -> bool {
        match self.config.activity_mode {
            StudyActivityMode::SentenceProduction => c.prod_ok >= req,
            StudyActivityMode::VocabStandalone => c.vocab_ok >= req,
            StudyActivityMode::MixedInterleaved => {
                if self.items_by_lp.contains_key(lp_id) {
                    c.prod_ok >= req
                } else {
                    c.vocab_ok >= req
                }
            }
        }
    }

    fn lp_bounded_progress_counter(&self, c: &LpCounters, req: u64) -> usize {
        let count = match self.config.activity_mode {
            StudyActivityMode::SentenceProduction => c.prod_ok,
            StudyActivityMode::VocabStandalone => c.vocab_ok,
            StudyActivityMode::MixedInterleaved => c.prod_ok.max(c.vocab_ok),
        };
        usize::try_from(count.min(req)).unwrap_or(usize::MAX)
    }

    fn has_unsynced_events(&self) -> bool {
        if !self.events_dirty {
            return false;
        }
        self.dispatcher
            .store()
            .latest_event_seq(SIM_PROFILE_ID)
            .is_ok_and(|seq| seq > self.last_synced_event_seq)
    }

    fn sync_event_counts(&mut self) {
        if !self.events_dirty {
            return;
        }
        let Ok(events) = self
            .dispatcher
            .store()
            .read_events(SIM_PROFILE_ID, self.last_synced_event_seq)
        else {
            return;
        };
        self.events_dirty = false;
        if events.is_empty() {
            return;
        }
        let mut touched_lps = Vec::new();
        for ev in &events {
            self.last_synced_event_seq = self.last_synced_event_seq.max(ev.seq);
            self.cached_event_count += 1;
            match &ev.payload {
                LearnerEventPayload::PromptAssigned {
                    prompt_id,
                    target_lp_ids,
                    ..
                } => {
                    self.last_dealt_prompt_id = Some(prompt_id.clone());
                    self.last_dealt_lp_id = self
                        .item_by_id
                        .get(prompt_id)
                        .map(|&idx| self.loaded.pack.items[idx].target_lp.clone())
                        .or_else(|| target_lp_ids.first().cloned());
                    self.last_dealt_reason = None;
                }
                LearnerEventPayload::PreviewCommand {
                    action, argument, ..
                } if action == "core:selection_meta" => {
                    if let Some(reason) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .and_then(|v| v.get("reason").and_then(Value::as_str).map(ToOwned::to_owned))
                    {
                        self.last_dealt_reason = Some(reason);
                    }
                }
                LearnerEventPayload::PreviewCommand {
                    action, argument, ..
                } if action == "vocab:deal" => {
                    if let Some(val) = argument
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    {
                        if let Some(vid) = val.get("vocab_item_id").and_then(Value::as_str) {
                            self.last_dealt_prompt_id = Some(vid.to_owned());
                        }
                        if let Some(lp) = val.get("lp_id").and_then(Value::as_str) {
                            self.last_dealt_lp_id = Some(lp.to_owned());
                        }
                        self.last_dealt_reason = val
                            .get("selection_reason")
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned);
                    }
                }
                _ => {}
            }
            apply_event_to_lp_counters_tracked(
                &ev.payload,
                &mut self.cached_lp_counts,
                Some(&mut touched_lps),
            );
        }
        let req = self.config.required_unaided_correct_for_durable.max(1);
        let mut intro_dirty = false;
        let mut durable_dirty = false;
        for lp in touched_lps {
            let Some(c) = self.cached_lp_counts.get(&lp) else {
                continue;
            };
            if (c.prod_introduced || c.vocab_introduced)
                && self.cached_known_lp_strings.insert(lp.clone())
            {
                self.cached_known_epoch = self.cached_known_epoch.saturating_add(1);
            }
            let Some(&idx) = self.target_lp_index.get(&lp) else {
                continue;
            };
            let new_intro = self.is_lp_introduced_counter(c);
            let new_durable = self.is_lp_durable_counter(&lp, c, req);
            let new_prog = self.lp_bounded_progress_counter(c, req);

            let kind = self
                .lp_kinds
                .get(&self.target_lps[idx])
                .copied()
                .unwrap_or(LpKind::Grammar);
            if new_intro != self.cached_target_introduced[idx] {
                self.cached_target_introduced[idx] = new_intro;
                let sc = stage_mut(&mut self.stages, kind);
                if new_intro {
                    sc.reached_lps += 1;
                } else {
                    sc.reached_lps = sc.reached_lps.saturating_sub(1);
                }
                intro_dirty = true;
            }
            if new_durable != self.cached_target_durable[idx] {
                self.cached_target_durable[idx] = new_durable;
                let sc = stage_mut(&mut self.stages, kind);
                if new_durable {
                    sc.durable_lps += 1;
                } else {
                    sc.durable_lps = sc.durable_lps.saturating_sub(1);
                }
                durable_dirty = true;
            }
            let old_prog = self.cached_target_progress[idx];
            if new_prog != old_prog {
                self.cached_target_progress[idx] = new_prog;
                self.cached_bounded_review_progress = self
                    .cached_bounded_review_progress
                    .saturating_add(new_prog)
                    .saturating_sub(old_prog);
            }
        }
        if intro_dirty {
            self.cached_introduced_lps = self
                .target_lps
                .iter()
                .zip(self.cached_target_introduced.iter())
                .filter(|&(_, &on)| on)
                .map(|(lp, _)| lp.clone())
                .collect();
        }
        if durable_dirty {
            self.cached_durable_lps = self
                .target_lps
                .iter()
                .zip(self.cached_target_durable.iter())
                .filter(|&(_, &on)| on)
                .map(|(lp, _)| lp.clone())
                .collect();
        }
    }

    fn lp_evidence_counts(&self) -> std::borrow::Cow<'_, BTreeMap<String, LpCounters>> {
        let Ok(delta) = self
            .dispatcher
            .store()
            .read_events(SIM_PROFILE_ID, self.last_synced_event_seq)
        else {
            return std::borrow::Cow::Borrowed(&self.cached_lp_counts);
        };
        if delta.is_empty() {
            return std::borrow::Cow::Borrowed(&self.cached_lp_counts);
        }
        let mut merged = self.cached_lp_counts.clone();
        for ev in &delta {
            apply_event_to_lp_counters(&ev.payload, &mut merged);
        }
        std::borrow::Cow::Owned(merged)
    }

    fn introduced_lps_from_counts(&self, counts: &BTreeMap<String, LpCounters>) -> Vec<LpId> {
        self.target_lps
            .iter()
            .filter(|lp| {
                counts
                    .get(&lp.0)
                    .is_some_and(|c| self.is_lp_introduced_counter(c))
            })
            .cloned()
            .collect()
    }

    fn durable_lps_from_counts(&self, counts: &BTreeMap<String, LpCounters>) -> Vec<LpId> {
        let req = self.config.required_unaided_correct_for_durable.max(1);
        self.target_lps
            .iter()
            .filter(|lp| {
                counts
                    .get(&lp.0)
                    .is_some_and(|c| self.is_lp_durable_counter(&lp.0, c, req))
            })
            .cloned()
            .collect()
    }

    fn refresh_coverage_counts(&mut self) {
        self.sync_event_counts();
    }

    fn known_lp_strings(&self, counts: &BTreeMap<String, LpCounters>) -> BTreeSet<String> {
        counts
            .iter()
            .filter(|(_, c)| c.prod_introduced || c.vocab_introduced)
            .map(|(lp, _)| lp.clone())
            .collect()
    }

    fn unblocked_unintroduced_lps(&self, counts: &BTreeMap<String, LpCounters>) -> Vec<LpId> {
        let known = self.known_lp_strings(counts);
        let mut out = Vec::new();
        for lp in &self.target_lps {
            if known.contains(&lp.0) {
                continue;
            }
            if self.config.mode == SimMode::CorpusGrowth
                && self.held_back_lps.contains(lp)
                && !self.promoted_lps.contains(lp)
            {
                continue;
            }
            let eligible = match self.config.activity_mode {
                StudyActivityMode::VocabStandalone => self.vocab_by_lp.contains_key(&lp.0),
                StudyActivityMode::SentenceProduction | StudyActivityMode::MixedInterleaved => {
                    let sentence_ok = self.items_by_lp.get(&lp.0).is_some_and(|indices| {
                        indices.iter().any(|&idx| {
                            item_is_structurally_eligible(&self.loaded.pack.items[idx], &known)
                        })
                    });
                    sentence_ok
                        || (self.config.activity_mode == StudyActivityMode::MixedInterleaved
                            && self.vocab_by_lp.contains_key(&lp.0))
                }
            };
            if eligible {
                out.push(lp.clone());
            }
        }
        out
    }

    fn update_engine_level_cache(&mut self, view: &Value, include_level_bps: bool) {
        if let Some(durable) = view.get("durable_count").and_then(Value::as_u64) {
            self.cached_engine_durable_count = usize::try_from(durable).unwrap_or(usize::MAX);
        }
        if include_level_bps {
            if let (Some(level), Some(bps)) = (
                view.get("level").and_then(Value::as_u64),
                view.get("level_progress_bps").and_then(Value::as_u64),
            ) {
                let combined = level
                    .saturating_sub(1)
                    .saturating_mul(10_000)
                    .saturating_add(bps);
                self.cached_engine_level_bps = usize::try_from(combined).unwrap_or(usize::MAX);
            }
        }
    }

    fn update_srs_timing_from_pacing(&mut self, pacing: &Value) {
        let raw_next_due_secs = pacing
            .get("next_due_at_ms")
            .and_then(Value::as_i64)
            .and_then(|ms| u64::try_from(ms.max(0) / 1_000).ok());
        let next_due_secs = raw_next_due_secs.map(|s| s.max(self.now_secs + 60));
        let cap_reached = pacing
            .get("daily_new_cap_reached")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| {
                pacing
                    .get("new_introduced_today")
                    .and_then(Value::as_u64)
                    .zip(pacing.get("daily_new_cap").and_then(Value::as_u64))
                    .is_some_and(|(used, cap)| used >= cap)
            });
        self.cached_srs_timing = Some(CachedSrsTiming {
            rev: self.rev,
            now_secs: self.now_secs,
            next_due_secs,
            raw_next_due_secs,
            cap_reached,
        });
    }

    fn update_srs_timing_from_inspector(&mut self, srs_info: &Value) {
        let raw_next_due_secs = srs_info["counts"]["next_due_at_ms"]
            .as_i64()
            .and_then(|ms| u64::try_from(ms.max(0) / 1_000).ok());
        let next_due_secs = raw_next_due_secs.map(|s| s.max(self.now_secs + 60));
        let cap_reached = srs_info["daily_budget"]["new_introduced_today"]
            .as_u64()
            .zip(srs_info["daily_budget"]["new_cap"].as_u64())
            .is_some_and(|(used, cap)| used >= cap);
        self.cached_srs_timing = Some(CachedSrsTiming {
            rev: self.rev,
            now_secs: self.now_secs,
            next_due_secs,
            raw_next_due_secs,
            cap_reached,
        });
        if let Some(level_obj) = srs_info.get("level") {
            let include_bps = self
                .active
                .as_ref()
                .is_none_or(|a| a.deal_mode != PreviewDealMode::Optional);
            self.update_engine_level_cache(level_obj, include_bps);
        }
    }

    fn track_p_has_unintroduced_eligible_sentence(&self) -> bool {
        self.items_by_lp.iter().any(|(lp, indices)| {
            !self.cached_known_lp_strings.contains(lp)
                && indices.iter().any(|&idx| {
                    item_is_structurally_eligible(
                        &self.loaded.pack.items[idx],
                        &self.cached_known_lp_strings,
                    )
                })
        })
    }

    fn ensure_track_p_has_unintroduced_eligible_sentence(&mut self) -> bool {
        if self.cached_track_p_epoch != self.cached_known_epoch {
            self.cached_track_p_has_unintroduced = self.track_p_has_unintroduced_eligible_sentence();
            self.cached_track_p_epoch = self.cached_known_epoch;
        }
        self.cached_track_p_has_unintroduced
    }

    fn update_tail_tracker_on_deal(
        &mut self,
        dealt_lp: &str,
        selection_reason: Option<&str>,
        srs_info: Option<&Value>,
    ) {
        self.tail_tracker.step_counter += 1;
        let step = self.tail_tracker.step_counter;

        self.sync_event_counts();

        let vocab_new_unlocked =
            if self.config.activity_mode == StudyActivityMode::MixedInterleaved {
                let due_production = srs_info
                    .and_then(|v| v["counts"]["due_production"].as_u64())
                    .unwrap_or(0);
                let intake_paused = srs_info
                    .and_then(|v| {
                        let new_cap = v["daily_budget"]["new_cap"].as_u64()?;
                        let backlog = v["daily_budget"]["backlog_recovery"]
                            .as_bool()
                            .unwrap_or(false);
                        Some(new_cap == 0 || backlog)
                    })
                    .unwrap_or(false);
                !intake_paused
                    && due_production == 0
                    && !self.ensure_track_p_has_unintroduced_eligible_sentence()
            } else {
                false
            };

        if self.tail_tracker_checked_epoch != self.cached_known_epoch
            || self.tail_tracker_vocab_unlocked != vocab_new_unlocked
        {
            self.tail_tracker_checked_epoch = self.cached_known_epoch;
            self.tail_tracker_vocab_unlocked = vocab_new_unlocked;
            for tlp in &self.tail_lps {
                if self.tail_tracker.unlocked_at_step.contains_key(tlp) {
                    continue;
                }
                if self.config.mode == SimMode::CorpusGrowth
                    && self.held_back_lps.contains(tlp)
                    && !self.promoted_lps.contains(tlp)
                {
                    continue;
                }
                let unlocked = match self.config.activity_mode {
                    StudyActivityMode::VocabStandalone => self.vocab_by_lp.contains_key(&tlp.0),
                    StudyActivityMode::SentenceProduction => {
                        self.items_by_lp.get(&tlp.0).is_some_and(|indices| {
                            indices.iter().any(|&idx| {
                                item_is_structurally_eligible(
                                    &self.loaded.pack.items[idx],
                                    &self.cached_known_lp_strings,
                                )
                            })
                        })
                    }
                    StudyActivityMode::MixedInterleaved => {
                        let sentence_unlocked =
                            self.items_by_lp.get(&tlp.0).is_some_and(|indices| {
                                indices.iter().any(|&idx| {
                                    item_is_structurally_eligible(
                                        &self.loaded.pack.items[idx],
                                        &self.cached_known_lp_strings,
                                    )
                                })
                            });
                        // Match CoreSessionEngine::select_vocab_for_session_next_excluding:
                        // while Track P has active work (or intake is paused), Track L cannot
                        // introduce vocab LPs not already introduced by Track P.
                        let vocab_unlocked = self.vocab_by_lp.contains_key(&tlp.0)
                            && (self.cached_known_lp_strings.contains(&tlp.0)
                                || vocab_new_unlocked);
                        sentence_unlocked || vocab_unlocked
                    }
                };
                if unlocked {
                    self.tail_tracker.unlocked_at_step.insert(tlp.clone(), step);
                }
            }
        }

        let dealt_id = LpId(dealt_lp.to_owned());
        if self.tail_tracker.admitted_lps.insert(dealt_id.clone()) {
            if self.tail_lps.contains(&dealt_id) {
                self.tail_tracker
                    .admitted_at_step
                    .entry(dealt_id)
                    .or_insert(step);
                self.tail_tracker.consecutive_non_tail = 0;
                if selection_reason == Some("IntroduceNew") {
                    self.tail_tracker.tail_reserved_admissions += 1;
                }
            } else {
                let mut any_waiting = false;
                for tlp in &self.tail_lps {
                    if self.tail_tracker.unlocked_at_step.contains_key(tlp)
                        && !self.tail_tracker.admitted_at_step.contains_key(tlp)
                    {
                        any_waiting = true;
                        *self
                            .tail_tracker
                            .utility_peers_while_waited
                            .entry(tlp.clone())
                            .or_insert(0) += 1;
                    }
                }
                if any_waiting {
                    self.tail_tracker.consecutive_non_tail += 1;
                    self.tail_tracker.max_consecutive_non_tail = self
                        .tail_tracker
                        .max_consecutive_non_tail
                        .max(self.tail_tracker.consecutive_non_tail);
                }
            }
        }
    }

    fn record_ticket_from_view(&mut self, view: &Value) {
        let mut created_ids: Vec<&str> = Vec::new();
        let created = view
            .get("corpus_ticket_created")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if created {
            if let Some(tid) = view.get("corpus_ticket_id").and_then(Value::as_str) {
                created_ids.push(tid);
            }
        }
        if let Some(arr) = view
            .get("corpus_created_ticket_ids")
            .and_then(Value::as_array)
        {
            for v in arr {
                if let Some(tid) = v.as_str() {
                    created_ids.push(tid);
                }
            }
        }
        for tid in created_ids {
            let needs_schedule = self.config.mode == SimMode::CorpusGrowth
                && !self.scheduled_promotions.contains_key(tid);
            let newly_seen = self.seen_ticket_ids.insert(tid.to_owned());
            if needs_schedule || newly_seen {
                self.stages.corpus_tickets_enqueued += 1;
                if self.config.mode == SimMode::CorpusGrowth {
                    let ready_at = self
                        .now_secs
                        .saturating_add(self.config.ticket_latency_secs);
                    self.scheduled_promotions
                        .entry(tid.to_owned())
                        .or_insert(ready_at);
                }
            }
        }
    }

    fn record_outcome_telemetry(&mut self, view: &Value, is_vocab: bool, is_give_up: bool) {
        let lp_id = self
            .active
            .as_ref()
            .map(|a| LpId(a.lp_id.clone()))
            .unwrap_or_else(|| LpId(String::new()));
        let deal_mode = self
            .active
            .as_ref()
            .map(|a| a.deal_mode)
            .unwrap_or(PreviewDealMode::Review);
        let bucket = self.lp_kinds.get(&lp_id).copied().unwrap_or(if is_vocab {
            LpKind::Vocab
        } else {
            LpKind::Grammar
        });

        let feedback_code = view
            .get("feedback_code")
            .and_then(Value::as_str)
            .unwrap_or("");
        if feedback_code == "REJECT_REGISTER_MISMATCH" {
            self.stages.register_mismatches += 1;
        }
        if feedback_code == "REJECT_LONE_FRAGMENT" {
            self.stages.lone_fragment_rejects += 1;
        }
        if view
            .get("duplicate_noop")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            self.stages.duplicate_slot_noops += 1;
        }
        if feedback_code == "REJECT_BRANCH_CONFLICT" {
            self.metrics.branch_conflicts += 1;
        }
        if feedback_code == "REJECT_CONTRAST_NEAR_MISS"
            || feedback_code == "VOCAB_CONFUSABLE_NEAR_MISS"
        {
            self.metrics.contrast_near_misses += 1;
        }
        if feedback_code == "REJECT_ORDERING" {
            self.metrics.ordering_violations += 1;
        }
        if feedback_code == "UNRECOGNIZED_INPUT" || feedback_code == "VOCAB_RECALL_ERROR" {
            self.metrics.unrecognized_inputs += 1;
        }

        let completed = view
            .get("completed")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || is_give_up
            || view
                .get("abstained")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        if !completed || deal_mode == PreviewDealMode::Optional {
            return;
        }

        let sc = stage_mut(&mut self.stages, bucket);
        if is_give_up {
            if deal_mode == PreviewDealMode::Review {
                self.metrics.review_attempts += 1;
                self.metrics.review_given_up += 1;
                sc.unaided_delayed_transfer_err += 1;
            } else {
                sc.first_attempt_err += 1;
            }
            return;
        }
        if view
            .get("abstained")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            if deal_mode == PreviewDealMode::Review {
                self.metrics.review_attempts += 1;
                self.metrics.review_abstained += 1;
            }
            sc.abstain_unseen_alt += 1;
            return;
        }

        let assisted = view
            .get("assisted")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || view
                .get("closure_evidence")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|rec| {
                        rec.get("kind").and_then(Value::as_str) == Some("assisted_or_hint")
                    })
                });
        let had_error = view
            .get("closure_evidence")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .any(|rec| rec.get("kind").and_then(Value::as_str) == Some("unaided_error"))
            });

        if deal_mode == PreviewDealMode::Review {
            self.metrics.review_attempts += 1;
            if assisted {
                self.metrics.review_assisted += 1;
                sc.assisted += 1;
            } else if had_error {
                sc.unaided_delayed_transfer_err += 1;
            } else {
                self.metrics.review_clean_ok += 1;
                sc.unaided_delayed_transfer_ok += 1;
            }
        } else if assisted {
            sc.assisted += 1;
        } else if had_error {
            sc.first_attempt_err += 1;
        } else {
            sc.first_attempt_ok += 1;
        }
    }

    fn ensure_activity_mode_initialized(&mut self, req_id: &RequestId) -> Result<(), RpcError> {
        if self.activity_mode_sent {
            return Ok(());
        }
        let sub_req = derive_request_id(req_id, "set_mode");
        let (res, _) = self.call_rpc(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": sub_req.0,
                "session_rev": self.rev.0,
                "session_id": SIM_SESSION_ID,
                "activity_mode": self.config.activity_mode,
            }),
            self.rev,
            &sub_req,
        )?;
        self.rev = SessionRev(
            res.get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0 + 1),
        );
        self.activity_mode_sent = true;
        Ok(())
    }

    fn current_active_optimal_inputs(&self) -> Vec<String> {
        self.active
            .as_ref()
            .and_then(|active| {
                if active.is_vocab {
                    let &idx = self.vocab_by_id.get(&active.prompt_id)?;
                    let spec = &self.loaded.pack.vocab_items[idx];
                    let target = match spec.quiz_kind {
                        kg_cli::kg_contracts::VocabQuizKind::SurfaceToReading => {
                            spec.accepted_readings.first()
                        }
                        _ => spec
                            .canonical_reading
                            .as_ref()
                            .or_else(|| spec.accepted_readings.first())
                            .or_else(|| spec.accepted_surfaces.first()),
                    }?;
                    Some(vec![if spec.fixture_kind
                        == kg_cli::kg_contracts::FixtureKind::SymbolicFixture
                    {
                        target.clone()
                    } else {
                        kana_to_romaji(target)
                    }])
                } else {
                    let &idx = self.item_by_id.get(&active.prompt_id)?;
                    let item = &self.loaded.pack.items[idx];
                    solve_core_optimal_inputs(
                        item,
                        &active.filled_slots,
                        &active.locked_branches,
                        self.config.seed,
                        self.config.vary_slot_order_by_seed,
                    )
                }
            })
            .unwrap_or_default()
    }

    fn current_next_ready_secs(&self, introduced_len: usize) -> Option<u64> {
        let ticket_ready = self.scheduled_promotions.values().copied().min();
        let (next_due_secs, raw_next_due_secs, cap_reached) = match self.cached_srs_timing {
            Some(t) if t.rev == self.rev && t.now_secs == self.now_secs => {
                (t.next_due_secs, t.raw_next_due_secs, t.cap_reached)
            }
            _ => {
                let srs_info = self.inspect_srs();
                let raw = srs_info
                    .as_ref()
                    .and_then(|v| v["counts"]["next_due_at_ms"].as_i64())
                    .and_then(|ms| u64::try_from(ms.max(0) / 1_000).ok());
                let next_due = raw.map(|s| s.max(self.now_secs + 60));
                let cap = srs_info
                    .as_ref()
                    .and_then(|v| {
                        let used = v["daily_budget"]["new_introduced_today"].as_u64()?;
                        let cap = v["daily_budget"]["new_cap"].as_u64()?;
                        Some(used >= cap)
                    })
                    .unwrap_or(false);
                (next_due, raw, cap)
            }
        };
        let effective_due_secs = if self.last_turn_was_corpus_fallback
            && ticket_ready.is_some_and(|t| t > self.now_secs)
            && raw_next_due_secs.is_some_and(|raw| raw <= self.now_secs)
        {
            None
        } else {
            next_due_secs
        };
        let next_day_secs =
            (introduced_len < self.target_lps.len() && cap_reached).then(|| {
                let cur_day = self.now_secs / SECONDS_PER_DAY;
                (cur_day + 1) * SECONDS_PER_DAY
            });

        [ticket_ready, effective_due_secs, next_day_secs]
            .into_iter()
            .flatten()
            .min()
    }
}

impl SimBackend for CoreRpcSimBackend {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let fp = "session.next".to_string();
        if let Some(entry) = self.next_cache.get(&req_id.0) {
            if entry.fingerprint != fp {
                return Err(RpcError::IdempotencyConflict {
                    request_id: req_id.0.clone(),
                });
            }
            self.stages.duplicate_req_replays += 1;
            let CachedNextReply::Next(rev, res) = &entry.reply;
            return Ok((*rev, res.clone()));
        }
        if expected_rev != self.rev {
            return Err(RpcError::StaleSessionRev {
                expected: expected_rev,
                actual: self.rev,
            });
        }

        self.promote_ready_tickets();

        if self.config.complete_when_all_durable && self.scheduled_promotions.is_empty() {
            self.sync_event_counts();
            if self.cached_durable_lps.len() == self.target_lps.len() {
                let res = SessionNextResult::SessionComplete {
                    reason: "all_core_rpc_target_lps_durable".to_string(),
                };
                return Ok((self.rev, res));
            }
        }

        self.ensure_activity_mode_initialized(req_id)?;

        let internal_next_req = derive_request_id(req_id, "next");
        let (mut result, replayed) = self.call_rpc(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": internal_next_req.0,
                "session_rev": self.rev.0,
                "session_id": SIM_SESSION_ID,
                "mode": "practice",
            }),
            self.rev,
            &internal_next_req,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );

        if !replayed {
            self.record_ticket_from_view(&result);
        }

        let status = result.get("status").and_then(Value::as_str);
        if status == Some("misconfigured_zero_content") {
            self.misconfigured_empty_corpus_hits += 1;
            return Err(RpcError::MisconfiguredEmptyCorpus(
                "core rpc corpus contains zero approved content".to_string(),
            ));
        }

        if result.get("prompt").is_none_or(Value::is_null) {
            self.active = None;
            self.last_turn_was_corpus_fallback = false;
            self.sync_event_counts();
            self.update_engine_level_cache(&result, true);
            let unblocked = self.unblocked_unintroduced_lps(&self.cached_lp_counts);
            let srs_info = self.inspect_srs();
            if let Some(ref info) = srs_info {
                self.update_srs_timing_from_inspector(info);
            }
            let due_count = srs_info
                .as_ref()
                .and_then(|v| {
                    v["counts"]["due_production"]
                        .as_u64()
                        .zip(v["counts"]["due_vocab"].as_u64())
                        .map(|(a, b)| a + b)
                })
                .unwrap_or(0);
            let waiting_on_tickets = !self.scheduled_promotions.is_empty();
            if !waiting_on_tickets && (!unblocked.is_empty() || due_count > 0) {
                self.unexpected_idle_when_eligible += 1;
                self.stages.idle_cues += 1;
            } else {
                self.early_consolidation_serves += 1;
            }
            let res = SessionNextResult::IdleNoContent {
                reason: if waiting_on_tickets {
                    "waiting_on_async_corpus_ticket".to_string()
                } else {
                    "no_approved_content".to_string()
                },
                suggested_fallback: "advance_clock".to_string(),
            };
            self.next_cache.insert(
                req_id.0.clone(),
                CachedNextEntry {
                    fingerprint: fp,
                    reply: CachedNextReply::Next(self.rev, res.clone()),
                },
            );
            return Ok((self.rev, res));
        }

        let early_consolidation = result["pacing"]["early_consolidation"]
            .as_bool()
            .unwrap_or(false)
            || result
                .get("optional_practice")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let fallback_active = result
            .get("corpus_fallback_active")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        if early_consolidation {
            self.early_consolidation_serves += 1;
            if !self.config.serve_optional_when_caught_up {
                self.active = None;
                self.last_turn_was_corpus_fallback = false;
                self.stages.good_stopping_cues += 1;
                self.update_engine_level_cache(&result, true);
                self.update_srs_timing_from_pacing(&result["pacing"]);
                let res = SessionNextResult::IdleNoContent {
                    reason: "early_consolidation_caught_up".to_string(),
                    suggested_fallback: "advance_clock".to_string(),
                };
                self.next_cache.insert(
                    req_id.0.clone(),
                    CachedNextEntry {
                        fingerprint: fp,
                        reply: CachedNextReply::Next(self.rev, res.clone()),
                    },
                );
                return Ok((self.rev, res));
            }
        }

        if fallback_active && !replayed {
            self.stages.corpus_fallback_serves += 1;
            self.stages.good_stopping_cues += 1;
        }

        let is_vocab = result["activity_channel"].as_str() == Some("vocab_standalone");
        let turn_id = result["prompt"]["turn_id"]
            .as_str()
            .unwrap_or("turn_1")
            .to_owned();

        self.sync_event_counts();
        self.update_srs_timing_from_pacing(&result["pacing"]);

        let needs_vocab_unlock_check = self.config.activity_mode
            == StudyActivityMode::MixedInterleaved
            && !self.ensure_track_p_has_unintroduced_eligible_sentence();
        let needs_deal_meta = !replayed
            && (self.last_dealt_prompt_id.is_none() || self.last_dealt_lp_id.is_none());
        let srs_info = if needs_vocab_unlock_check || needs_deal_meta || replayed {
            self.inspect_srs()
        } else {
            None
        };
        let (active_prompt_id, active_lp_id, selection_reason) = if let Some(ref info) = srs_info {
            (
                info["selection"]["active_prompt_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                info["selection"]["active_lp_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                info["selection"]["reason"].as_str().map(ToOwned::to_owned),
            )
        } else {
            (
                self.last_dealt_prompt_id.clone().unwrap_or_default(),
                self.last_dealt_lp_id.clone().unwrap_or_default(),
                self.last_dealt_reason.clone(),
            )
        };

        self.update_tail_tracker_on_deal(
            &active_lp_id,
            selection_reason.as_deref(),
            srs_info.as_ref(),
        );

        let mut explanation = None;
        let mut example = None;
        let mut support = Vec::new();
        let in_teach_card = result["prompt"]["status"].as_str() == Some("teaching")
            || result["stage"].as_str() == Some("teaching");

        if !is_vocab {
            if in_teach_card {
                let teaching = &result["prompt"]["teaching"];
                explanation = teaching["explanation"].as_str().map(ToOwned::to_owned);
                example = teaching["example"].as_str().map(ToOwned::to_owned);
                if let Some(arr) = teaching["support"].as_array() {
                    support = arr
                        .iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect();
                }
                let begin_req = derive_request_id(req_id, "begin_practice");
                let (begin_res, _) = self.call_rpc(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": begin_req.0,
                        "session_rev": self.rev.0,
                        "session_id": SIM_SESSION_ID,
                        "input": "",
                    }),
                    self.rev,
                    &begin_req,
                )?;
                self.rev = SessionRev(
                    begin_res
                        .get("session_rev")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.rev.0),
                );
                result = begin_res;
            } else if let Some(arr) = result["prompt"]["support"].as_array() {
                support = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
            }
        }

        let deal_mode = if fallback_active || early_consolidation {
            PreviewDealMode::Optional
        } else if in_teach_card || result["deal_mode"].as_str() == Some("teach") {
            PreviewDealMode::Teach
        } else {
            PreviewDealMode::Review
        };

        if deal_mode == PreviewDealMode::Teach {
            let bucket = self
                .lp_kinds
                .get(&LpId(active_lp_id.clone()))
                .copied()
                .unwrap_or(if is_vocab {
                    LpKind::Vocab
                } else {
                    LpKind::Grammar
                });
            stage_mut(&mut self.stages, bucket).intro += 1;
        }

        let prompt_text = if is_vocab {
            result["prompt"]["cue_code"]
                .as_str()
                .unwrap_or("")
                .to_owned()
        } else {
            result["prompt"]["prompt"].as_str().unwrap_or("").to_owned()
        };
        let placed_fragments = extract_string_array(&result["prompt"]["placed_fragments"]);
        let more_needed = result["prompt"]["more_needed"].as_bool().unwrap_or(true);
        let good_stopping_point = fallback_active
            || early_consolidation
            || result["pacing"]["daily_new_cap_reached"]
                .as_bool()
                .unwrap_or(false);

        let context_signature = if is_vocab {
            opaque_context_signature(&format!("vocab:{prompt_text}"))
        } else {
            opaque_context_signature(&prompt_text)
        };

        self.active = Some(ActiveCorePrompt {
            prompt_id: active_prompt_id,
            turn_id: turn_id.clone(),
            lp_id: active_lp_id,
            is_vocab,
            deal_mode,
            corpus_fallback_active: fallback_active,
            good_stopping_point,
            filled_slots: BTreeSet::new(),
            locked_branches: BTreeMap::new(),
            placed_fragments: placed_fragments.clone(),
            hint_shown: false,
            hint_text: None,
        });
        self.last_turn_was_corpus_fallback = fallback_active;

        let blind = BlindPromptView {
            prompt_id: turn_id,
            context_signature,
            is_intro: deal_mode == PreviewDealMode::Teach,
            intro_examples: Vec::new(),
            slots: Vec::new(),
            required_register: result["prompt"]["required_register"]
                .as_str()
                .map(ToOwned::to_owned),
            corpus_fallback_active: fallback_active,
            good_stopping_point,
            surface: Some(PreviewPromptSurface {
                mode: deal_mode,
                prompt: prompt_text,
                explanation,
                example,
                support: if deal_mode == PreviewDealMode::Review {
                    Vec::new()
                } else {
                    support
                },
                placed_fragments,
                more_needed,
                hint_shown: false,
                hint_text: None,
            }),
        };

        self.refresh_coverage_counts();
        self.update_engine_level_cache(&result, deal_mode != PreviewDealMode::Optional);
        if let Some(ref mut t) = self.cached_srs_timing {
            t.rev = self.rev;
        }
        if let Some(ref info) = srs_info {
            self.update_srs_timing_from_inspector(info);
        }
        let res = SessionNextResult::Prompt(blind);
        self.next_cache.insert(
            req_id.0.clone(),
            CachedNextEntry {
                fingerprint: fp,
                reply: CachedNextReply::Next(self.rev, res.clone()),
            },
        );
        Ok((self.rev, res))
    }

    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let (result, _) = self.call_rpc(
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
                "input": input_romaji,
            }),
            expected_rev,
            req_id,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        let active = self
            .active
            .as_ref()
            .cloned()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;
        let placed = extract_string_array(&result["placed_fragments"]);
        let more_needed = result["more_needed"].as_bool().unwrap_or(true);
        let fb = BlindFeedbackView {
            prompt_id: active.turn_id,
            filled_slots: Vec::new(),
            completed: false,
            accepted_this_turn: result["accepted"].as_bool().unwrap_or(false),
            duplicate_noop: result["duplicate_noop"].as_bool().unwrap_or(false),
            lone_fragment_rejected: result["feedback_code"].as_str()
                == Some("REJECT_LONE_FRAGMENT"),
            register_mismatch: result["feedback_code"].as_str() == Some("REJECT_REGISTER_MISMATCH"),
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: false,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: result["feedback_code"]
                    .as_str()
                    .unwrap_or("buffer_updated")
                    .to_owned(),
                status: result["status"]
                    .as_str()
                    .unwrap_or("in_progress")
                    .to_owned(),
                placed_fragments: placed,
                more_needed,
                required_register: result["required_register"].as_str().map(ToOwned::to_owned),
                hint_text: None,
                revealed_answer: None,
                completed_sentence: None,
            }),
        };
        Ok((self.rev, fb))
    }

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let ks = feed_keystroke_stream(input_romaji);
        self.metrics.romaji_keystrokes += ks.romaji_keystrokes;
        self.metrics.direct_non_ascii_chars += ks.direct_non_ascii_chars;
        self.metrics.input_submissions += 1;

        let (result, replayed) = self.call_rpc(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
                "input": input_romaji,
            }),
            expected_rev,
            req_id,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );

        let is_vocab = self.active.as_ref().is_some_and(|a| a.is_vocab)
            || result["activity_channel"].as_str() == Some("vocab_standalone");
        if !replayed {
            self.record_outcome_telemetry(&result, is_vocab, false);
        }

        let completed = result["completed"].as_bool().unwrap_or(false);
        let accepted = result["accepted"].as_bool().unwrap_or(false);
        let placed = extract_string_array(&result["placed_fragments"]);
        let more_needed = result["more_needed"].as_bool().unwrap_or(!completed);
        let feedback_code = result["feedback_code"].as_str().unwrap_or("").to_owned();
        let completed_sentence = if completed {
            if is_vocab {
                vocab_reading_from_view(&result)
            } else {
                result["completed_sentence"]
                    .as_str()
                    .map(ToOwned::to_owned)
                    .or_else(|| vocab_reading_from_view(&result))
            }
        } else {
            None
        };

        if let Some(ref mut active) = self.active {
            active.placed_fragments = placed.clone();
            if accepted && !active.is_vocab {
                if let Some(&idx) = self.item_by_id.get(&active.prompt_id) {
                    let item = &self.loaded.pack.items[idx];
                    sync_filled_slots_from_input(item, &ks.committed, active);
                }
            }
        }

        let active_meta = if completed {
            self.active.take()
        } else {
            self.active.clone()
        };
        let prompt_id = active_meta
            .as_ref()
            .map(|a| a.turn_id.clone())
            .unwrap_or_else(|| "turn_1".to_owned());
        let fallback_active = active_meta
            .as_ref()
            .is_some_and(|a| a.corpus_fallback_active);
        let good_stop = active_meta.as_ref().is_some_and(|a| a.good_stopping_point);

        let fb = BlindFeedbackView {
            prompt_id,
            filled_slots: Vec::new(),
            completed,
            accepted_this_turn: accepted,
            duplicate_noop: result["duplicate_noop"].as_bool().unwrap_or(false),
            lone_fragment_rejected: feedback_code == "REJECT_LONE_FRAGMENT",
            register_mismatch: feedback_code == "REJECT_REGISTER_MISMATCH",
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: fallback_active,
            good_stopping_point: completed && good_stop,
            surface: Some(PreviewFeedbackSurface {
                feedback_code,
                status: result["status"]
                    .as_str()
                    .unwrap_or(if completed {
                        "completed"
                    } else {
                        "in_progress"
                    })
                    .to_owned(),
                placed_fragments: placed,
                more_needed,
                required_register: result["required_register"].as_str().map(ToOwned::to_owned),
                hint_text: None,
                revealed_answer: None,
                completed_sentence,
            }),
        };
        self.refresh_coverage_counts();
        let include_bps = active_meta
            .as_ref()
            .is_none_or(|a| a.deal_mode != PreviewDealMode::Optional);
        self.update_engine_level_cache(&result, include_bps);
        self.cached_srs_timing = None;
        Ok((self.rev, fb))
    }

    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let (result, _) = self.call_rpc(
            METHOD_SESSION_HINT,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
            }),
            expected_rev,
            req_id,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        let hint_text = result["hint_text"]
            .as_str()
            .or_else(|| result["cue_code"].as_str())
            .map(ToOwned::to_owned);
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;
        active.hint_shown = true;
        active.hint_text = hint_text.clone();
        let fb = BlindFeedbackView {
            prompt_id: active.turn_id.clone(),
            filled_slots: Vec::new(),
            completed: false,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: false,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: "hint_shown".to_string(),
                status: result["status"]
                    .as_str()
                    .unwrap_or("in_progress")
                    .to_owned(),
                placed_fragments: active.placed_fragments.clone(),
                more_needed: result["more_needed"].as_bool().unwrap_or(true),
                required_register: None,
                hint_text,
                revealed_answer: None,
                completed_sentence: None,
            }),
        };
        Ok((self.rev, fb))
    }

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let (result, replayed) = self.call_rpc(
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
            }),
            expected_rev,
            req_id,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        let is_vocab = self.active.as_ref().is_some_and(|a| a.is_vocab)
            || result["activity_channel"].as_str() == Some("vocab_standalone");
        if !replayed {
            self.record_outcome_telemetry(&result, is_vocab, true);
        }
        let revealed_answer = if is_vocab {
            vocab_reading_from_view(&result)
        } else {
            result["accepted_answer"]
                .as_str()
                .map(ToOwned::to_owned)
                .or_else(|| vocab_reading_from_view(&result))
        };
        let active = self.active.take();
        let prompt_id = active
            .as_ref()
            .map(|a| a.turn_id.clone())
            .unwrap_or_else(|| "turn_1".to_owned());
        let fallback_active = active.as_ref().is_some_and(|a| a.corpus_fallback_active);
        let good_stop = active.as_ref().is_some_and(|a| a.good_stopping_point);
        let fb = BlindFeedbackView {
            prompt_id,
            filled_slots: Vec::new(),
            completed: true,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: fallback_active,
            good_stopping_point: good_stop,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: "given_up".to_string(),
                status: "given_up".to_string(),
                placed_fragments: Vec::new(),
                more_needed: false,
                required_register: None,
                hint_text: None,
                revealed_answer,
                completed_sentence: None,
            }),
        };
        self.refresh_coverage_counts();
        let include_bps = active
            .as_ref()
            .is_none_or(|a| a.deal_mode != PreviewDealMode::Optional);
        self.update_engine_level_cache(&result, include_bps);
        self.cached_srs_timing = None;
        Ok((self.rev, fb))
    }

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let (result, _) = self.call_rpc(
            METHOD_SESSION_RESUME,
            json!({
                "session_id": SIM_SESSION_ID,
            }),
            expected_rev,
            req_id,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        if let Some(ref active) = self.active {
            let prompt_val = &result["active_prompt"];
            let prompt_text = if active.is_vocab {
                prompt_val["cue_code"].as_str().unwrap_or("").to_owned()
            } else {
                prompt_val["prompt"].as_str().unwrap_or("").to_owned()
            };
            let placed = extract_string_array(&prompt_val["placed_fragments"]);
            let more_needed = prompt_val["more_needed"].as_bool().unwrap_or(true);
            return Ok((
                self.rev,
                SessionNextResult::Prompt(BlindPromptView {
                    prompt_id: active.turn_id.clone(),
                    context_signature: opaque_context_signature(&prompt_text),
                    is_intro: active.deal_mode == PreviewDealMode::Teach,
                    intro_examples: Vec::new(),
                    slots: Vec::new(),
                    required_register: None,
                    corpus_fallback_active: active.corpus_fallback_active,
                    good_stopping_point: active.good_stopping_point,
                    surface: Some(PreviewPromptSurface {
                        mode: active.deal_mode,
                        prompt: prompt_text,
                        explanation: None,
                        example: None,
                        support: Vec::new(),
                        placed_fragments: placed,
                        more_needed,
                        hint_shown: active.hint_shown,
                        hint_text: active.hint_text.clone(),
                    }),
                }),
            ));
        }
        Ok((
            self.rev,
            SessionNextResult::IdleNoContent {
                reason: "no_active_prompt".to_string(),
                suggested_fallback: "call_session_next".to_string(),
            },
        ))
    }

    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let turn_id = self
            .active
            .as_ref()
            .map(|a| a.turn_id.clone())
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;
        let kind_str = match kind {
            FeedbackKind::ChallengeUnseenAlt => "unseen_alt_challenge",
            FeedbackKind::ReportUnclearPrompt => "unclear_prompt",
        };
        let (result, replayed) = self.call_rpc(
            METHOD_FEEDBACK_SUBMIT,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
                "turn_id": turn_id,
                "kind": kind_str,
            }),
            expected_rev,
            req_id,
        )?;
        self.rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        let abstained = result
            .get("abstained")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_vocab = self.active.as_ref().is_some_and(|a| a.is_vocab);
        if !replayed && abstained {
            self.record_outcome_telemetry(&result, is_vocab, false);
        }
        let active = if abstained {
            self.active.take()
        } else {
            self.active.clone()
        };
        let fallback_active = active.as_ref().is_some_and(|a| a.corpus_fallback_active);
        let fb = BlindFeedbackView {
            prompt_id: turn_id,
            filled_slots: Vec::new(),
            completed: abstained,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: if abstained {
                vec![EvidenceKind::AbstainUnseenAlt]
            } else {
                Vec::new()
            },
            corpus_fallback_active: fallback_active,
            good_stopping_point: false,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: if abstained {
                    "abstained_unseen_alt"
                } else {
                    "feedback_recorded"
                }
                .to_string(),
                status: if abstained {
                    "abstained"
                } else {
                    "in_progress"
                }
                .to_string(),
                placed_fragments: Vec::new(),
                more_needed: !abstained,
                required_register: None,
                hint_text: None,
                revealed_answer: None,
                completed_sentence: None,
            }),
        };
        self.refresh_coverage_counts();
        let include_bps = active
            .as_ref()
            .is_none_or(|a| a.deal_mode != PreviewDealMode::Optional);
        self.update_engine_level_cache(&result, include_bps);
        self.cached_srs_timing = None;
        Ok((self.rev, fb))
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        let resp = self.dispatcher.handle_request(
            &self.auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(self.rpc_seq.saturating_add(1))),
                method: METHOD_PROFILE_SUMMARY.to_owned(),
                params: Some(json!({})),
            },
        );
        let result = resp
            .result
            .ok_or_else(|| RpcError::InvalidRequest("profile summary failed".to_string()))?;
        let counts = self.lp_evidence_counts();
        let introduced = self.introduced_lps_from_counts(&counts).len();
        let durable = self.durable_lps_from_counts(&counts).len();
        let pending_reviews = result["scheduler"]["due_lp_count"].as_u64().unwrap_or(0) as usize;
        let level_display = result["level"].as_u64().unwrap_or(1) as u32;
        Ok(ProfileSummaryView {
            completed_durable_count: durable,
            introduced_count: introduced,
            pending_reviews,
            projected_debt_minutes: 0.0,
            active_seconds_total: self.now_secs,
            new_intros_paused_for_debt: false,
            level_display,
        })
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        if new_now_secs < self.now_secs {
            return Err(RpcError::InvalidRequest(format!(
                "clock cannot move backwards: {} < {}",
                new_now_secs, self.now_secs
            )));
        }
        self.now_secs = new_now_secs;
        let ms = i64::try_from(new_now_secs)
            .unwrap_or(i64::MAX / 1_000)
            .saturating_mul(1_000);
        self.clock.set_ms(ms);
        self.cached_srs_timing = None;
        self.promote_ready_tickets();
        Ok(())
    }
}

impl PrivilegedOracle for CoreRpcSimBackend {
    fn oracle_snapshot(&self) -> OracleSnapshot {
        let (introduced_lps, durable_lps) = if !self.has_unsynced_events() {
            (
                self.cached_introduced_lps.clone(),
                self.cached_durable_lps.clone(),
            )
        } else {
            let counts = self.lp_evidence_counts();
            (
                self.introduced_lps_from_counts(&counts),
                self.durable_lps_from_counts(&counts),
            )
        };

        let active_optimal_inputs = self.current_active_optimal_inputs();
        let pending_ticket_count = self.scheduled_promotions.len();
        let next_ready_secs = self.current_next_ready_secs(introduced_lps.len());

        let lp_kinds: Vec<(LpId, LpKind)> = self
            .target_lps
            .iter()
            .map(|lp| {
                (
                    lp.clone(),
                    self.lp_kinds.get(lp).copied().unwrap_or(LpKind::Grammar),
                )
            })
            .collect();

        OracleSnapshot {
            total_lps: self.target_lps.len(),
            all_lp_ids: self.target_lps.clone(),
            lp_kinds,
            introduced_lps,
            durable_lps,
            prereq_bundles: Vec::new(),
            active_optimal_inputs,
            pending_ticket_count,
            next_ready_secs,
            stage_snapshot: self.stages.clone(),
        }
    }

    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis> {
        let counts = self.lp_evidence_counts();
        let known = self.known_lp_strings(&counts);
        let durable: BTreeSet<LpId> = self.durable_lps_from_counts(&counts).into_iter().collect();
        let mut out = Vec::new();
        for lp in &self.target_lps {
            if durable.contains(lp) {
                continue;
            }
            if let Some(indices) = self.items_by_lp.get(&lp.0) {
                let mut any_solvable = false;
                let mut any_eligible = false;
                let mut missing_external_support: BTreeSet<LpId> = BTreeSet::new();
                let mut untaught_in_pack_support: BTreeSet<LpId> = BTreeSet::new();
                let mut missing_prereqs: BTreeSet<LpId> = BTreeSet::new();

                for &idx in indices {
                    let item = &self.loaded.pack.items[idx];
                    if solve_core_optimal_inputs(
                        item,
                        &BTreeSet::new(),
                        &BTreeMap::new(),
                        self.config.seed,
                        false,
                    )
                    .is_none()
                    {
                        continue;
                    }
                    any_solvable = true;
                    if item_is_structurally_eligible(item, &known) {
                        any_eligible = true;
                        break;
                    }

                    for sup in &item.support_lps {
                        if !known.contains(sup) {
                            if self.items_by_lp.contains_key(sup) {
                                untaught_in_pack_support.insert(LpId(sup.clone()));
                            } else {
                                missing_external_support.insert(LpId(sup.clone()));
                            }
                        }
                    }

                    if !known.contains(&lp.0) {
                        for pre in &item.prereq_lps {
                            if !known.contains(pre) {
                                missing_prereqs.insert(LpId(pre.clone()));
                            }
                        }
                        if !item.prereq_any_of.is_empty()
                            && !item
                                .prereq_any_of
                                .iter()
                                .any(|branch| branch.iter().all(|p| known.contains(p)))
                        {
                            for branch in &item.prereq_any_of {
                                for pre in branch {
                                    if !known.contains(pre) {
                                        missing_prereqs.insert(LpId(pre.clone()));
                                    }
                                }
                            }
                        }
                    }
                }

                let (reason, related) = if !any_solvable {
                    ("no_satisfiable_target_realization".to_string(), Vec::new())
                } else if any_eligible {
                    ("target_lp_not_yet_durable".to_string(), Vec::new())
                } else {
                    let mut combined: BTreeSet<LpId> = BTreeSet::new();
                    combined.extend(missing_external_support.iter().cloned());
                    combined.extend(untaught_in_pack_support.iter().cloned());
                    combined.extend(missing_prereqs.iter().cloned());
                    let reason = if !missing_external_support.is_empty() {
                        "missing_support_lp".to_string()
                    } else if !untaught_in_pack_support.is_empty() {
                        "untaught_support_lp".to_string()
                    } else if !missing_prereqs.is_empty() {
                        "missing_prereq".to_string()
                    } else {
                        "target_lp_not_yet_durable".to_string()
                    };
                    (reason, combined.into_iter().collect())
                };
                out.push(BlockerDiagnosis {
                    lp_id: lp.clone(),
                    reason,
                    related_lps: related,
                });
            }
        }
        out
    }

    fn bounded_review_progress(&self) -> usize {
        let base = if !self.has_unsynced_events() {
            self.cached_bounded_review_progress
        } else {
            let counts = self.lp_evidence_counts();
            let req = self.config.required_unaided_correct_for_durable.max(1);
            self.target_lps
                .iter()
                .map(|lp| {
                    counts
                        .get(&lp.0)
                        .map_or(0, |c| self.lp_bounded_progress_counter(c, req))
                })
                .fold(0usize, usize::saturating_add)
        };
        base.saturating_add(self.cached_engine_durable_count)
            .saturating_add(self.cached_engine_level_bps)
    }

    fn oracle_active_optimal_inputs(&self) -> Vec<String> {
        self.current_active_optimal_inputs()
    }

    fn oracle_progress_counts(&self) -> (usize, usize) {
        if !self.has_unsynced_events() {
            (
                self.cached_introduced_lps.len(),
                self.cached_durable_lps.len(),
            )
        } else {
            let counts = self.lp_evidence_counts();
            (
                self.introduced_lps_from_counts(&counts).len(),
                self.durable_lps_from_counts(&counts).len(),
            )
        }
    }

    fn oracle_next_ready_secs(&self) -> Option<u64> {
        let introduced_len = if !self.has_unsynced_events() {
            self.cached_introduced_lps.len()
        } else {
            let counts = self.lp_evidence_counts();
            self.introduced_lps_from_counts(&counts).len()
        };
        self.current_next_ready_secs(introduced_len)
    }
}

// ---------------------------------------------------------------------------
// Seeded Suite Report & Runner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct CoreRpcRunReport {
    pub harness: &'static str,
    pub mode: String,
    pub activity_mode: String,
    pub seed: u64,
    pub regime: Option<String>,
    pub completed: bool,
    pub final_clock_secs: u64,
    pub final_clock_days: f64,
    pub steps_executed: u64,
    pub reached_lps: usize,
    pub durable_lps: usize,
    pub total_lps: usize,
    pub grammar_durable: usize,
    pub grammar_total: usize,
    pub vocab_durable: usize,
    pub vocab_total: usize,
    pub tail_durable: usize,
    pub tail_total: usize,
    pub vocab_standalone_total: usize,
    pub vocab_standalone_reached: usize,
    pub vocab_standalone_durable: usize,
    pub corpus_tickets_enqueued: u64,
    pub corpus_tickets_promoted: u64,
    pub corpus_fallback_serves: u64,
    pub corpus_snapshot_version: u64,
    pub early_consolidation_serves: u64,
    pub unexpected_idle_when_eligible: u64,
    pub misconfigured_empty_corpus_hits: u64,
    pub no_idle_ok: bool,
    pub tail_metrics: TailStarvationMetrics,
    pub delayed_recall_ok: u64,
    pub delayed_recall_err: u64,
    pub delayed_recall_rate: Option<f64>,
    pub abstain_unseen_alt: u64,
    pub input_metrics: RealPreviewMetrics,
    pub blind_behavior: Option<BlindBehaviorReport>,
    pub deadlock: Option<DeadlockReproducerReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CoreRpcStdioReport {
    pub passed: bool,
    pub sentence_turns_completed: usize,
    pub vocab_turns_completed: usize,
    pub resume_verified: bool,
    pub wire_responses: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CoreRpcSuiteSummary {
    pub privileged_runs: usize,
    pub privileged_all_completed: bool,
    pub blind_runs: usize,
    pub blind_all_completed: bool,
    pub all_no_idle_ok: bool,
    pub all_tail_starvation_ok: bool,
    pub deadlock_count: usize,
    pub total_romaji_keystrokes: u64,
    pub total_direct_non_ascii_chars: u64,
    pub total_persisted_events: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CoreRpcSuiteReport {
    pub schema: &'static str,
    pub pack_schema: String,
    pub pack_author: String,
    pub pack_sha256: String,
    pub pack_item_count: usize,
    pub pack_vocab_item_count: usize,
    pub rubric_points: u64,
    pub epistemic_disclaimer: &'static str,
    pub modes: Vec<String>,
    pub activity_mode: String,
    pub seeds: Vec<u64>,
    pub blind_total_days: u64,
    pub summary: CoreRpcSuiteSummary,
    pub privileged_runs: Vec<CoreRpcRunReport>,
    pub blind_runs: Vec<CoreRpcRunReport>,
    pub stdio_check: Option<CoreRpcStdioReport>,
}

/// Default bounded worker-thread count for parallel [`run_core_rpc_suite_loaded`] execution.
pub fn default_core_rpc_jobs() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 10)
}

#[derive(Debug, Clone, Copy)]
enum CoreRpcRunKind {
    Privileged,
    Blind(AttendanceRegime),
}

#[derive(Debug, Clone, Copy)]
struct CoreRpcSuiteTask {
    slot_idx: usize,
    mode: SimMode,
    seed: u64,
    kind: CoreRpcRunKind,
}

fn run_single_core_rpc_task(
    shared_loaded: &Arc<LoadedPreviewPack>,
    activity_mode: StudyActivityMode,
    blind_total_days: u64,
    growth_holdback_per_batch: usize,
    total_pack_slots: usize,
    task: CoreRpcSuiteTask,
) -> Result<CoreRpcRunReport> {
    match task.kind {
        CoreRpcRunKind::Privileged => {
            let mut priv_cfg = CoreRpcSimConfig::privileged(task.seed, task.mode, activity_mode);
            priv_cfg.growth_holdback_per_batch = growth_holdback_per_batch;
            let priv_store = RedbEventStore::in_memory_with_config(StoreConfig {
                auto_checkpoint_every: 0,
                ..StoreConfig::default()
            })?;
            let mut priv_backend = CoreRpcSimBackend::from_shared_loaded_pack(
                Arc::clone(shared_loaded),
                priv_store,
                priv_cfg,
            )?;
            let total_lps = priv_backend.target_lps.len();
            let mut cov_cfg = PrivilegedConfig::for_pack(
                format!("core-rpc:{}", &shared_loaded.sha256[..12]),
                task.mode,
                task.seed,
                total_lps,
                total_pack_slots,
            );
            cov_cfg.max_stalled_cycles = cov_cfg.max_stalled_cycles.max(64);
            let tel = run_privileged_coverage(&mut priv_backend, &cov_cfg);
            let oracle = priv_backend.oracle_snapshot();
            let metrics = priv_backend.real_metrics()?;
            let tail_metrics = priv_backend.tail_metrics(true);
            let vocab_counts = priv_backend.vocab_standalone_counts();
            Ok(build_core_run_report(
                "privileged_coverage",
                task.mode,
                activity_mode,
                task.seed,
                None,
                tel.completed,
                tel.final_clock_secs,
                tel.steps_executed,
                &oracle.stage_snapshot,
                vocab_counts,
                priv_backend.corpus_snapshot_version(),
                priv_backend.early_consolidation_serves(),
                priv_backend.unexpected_idle_when_eligible(),
                priv_backend.misconfigured_empty_corpus_hits(),
                tail_metrics,
                metrics,
                None,
                tel.deadlock.map(Into::into),
            ))
        }
        CoreRpcRunKind::Blind(regime) => {
            let mut blind_cfg = CoreRpcSimConfig::blind(task.seed, task.mode, activity_mode);
            blind_cfg.growth_holdback_per_batch = growth_holdback_per_batch;
            let blind_store = RedbEventStore::in_memory_with_config(StoreConfig {
                auto_checkpoint_every: 0,
                ..StoreConfig::default()
            })?;
            let mut blind_backend = CoreRpcSimBackend::from_shared_loaded_pack(
                Arc::clone(shared_loaded),
                blind_store,
                blind_cfg,
            )?;
            let params = BlindLearnerParams {
                regime,
                total_days: blind_total_days,
                ..BlindLearnerParams::default()
            };
            let outcome = run_blind_preview_learner(&mut blind_backend, task.seed, &params);
            let blind_oracle = blind_backend.oracle_snapshot();
            let blind_metrics = blind_backend.real_metrics()?;
            let blind_tail = blind_backend.tail_metrics(false);
            let blind_vocab = blind_backend.vocab_standalone_counts();
            let deadlock = outcome.error_or_deadlock.map(|reason| {
                let blocked = blind_oracle
                    .all_lp_ids
                    .iter()
                    .filter(|id| !blind_oracle.introduced_lps.contains(id))
                    .map(|id| id.0.clone())
                    .collect();
                DeadlockReproducerReport {
                    schema: "kg-sim-deadlock-repro/v1",
                    rubric_points: 0,
                    seed: task.seed,
                    failed_at_secs: outcome.final_clock_secs,
                    reason,
                    reachable_lps: blind_oracle
                        .introduced_lps
                        .iter()
                        .map(|id| id.0.clone())
                        .collect(),
                    blocked_lps: blocked,
                    diagnoses: Vec::new(),
                    minimal_commands: Vec::new(),
                }
            });
            Ok(build_core_run_report(
                "blind_imperfect_learner",
                task.mode,
                activity_mode,
                task.seed,
                Some(regime.as_str().to_string()),
                outcome.completed && deadlock.is_none(),
                outcome.final_clock_secs,
                outcome.behavior.total_turns,
                &blind_oracle.stage_snapshot,
                blind_vocab,
                blind_backend.corpus_snapshot_version(),
                blind_backend.early_consolidation_serves(),
                blind_backend.unexpected_idle_when_eligible(),
                blind_backend.misconfigured_empty_corpus_hits(),
                blind_tail,
                blind_metrics,
                Some(outcome.behavior.into()),
                deadlock,
            ))
        }
    }
}

/// Runs the D20 Row 7 `CoreRpcSimBackend` suite from a pack path on disk using [`default_core_rpc_jobs`].
pub fn run_core_rpc_suite(
    pack_path: &Path,
    modes: &[SimMode],
    activity_mode: StudyActivityMode,
    seeds: &[u64],
    blind_total_days: u64,
    growth_holdback_per_batch: usize,
    stdio_kg_bin: Option<&Path>,
) -> Result<CoreRpcSuiteReport> {
    run_core_rpc_suite_with_jobs(
        pack_path,
        modes,
        activity_mode,
        seeds,
        blind_total_days,
        growth_holdback_per_batch,
        stdio_kg_bin,
        default_core_rpc_jobs(),
    )
}

/// Runs the D20 Row 7 `CoreRpcSimBackend` suite from a pack path on disk with explicit worker thread count `jobs`.
#[allow(clippy::too_many_arguments)]
pub fn run_core_rpc_suite_with_jobs(
    pack_path: &Path,
    modes: &[SimMode],
    activity_mode: StudyActivityMode,
    seeds: &[u64],
    blind_total_days: u64,
    growth_holdback_per_batch: usize,
    stdio_kg_bin: Option<&Path>,
    jobs: usize,
) -> Result<CoreRpcSuiteReport> {
    let loaded = load_preview_pack(pack_path).map_err(|e| anyhow!("{e:?}"))?;
    let mut report = run_core_rpc_suite_loaded_with_jobs(
        &loaded,
        modes,
        activity_mode,
        seeds,
        blind_total_days,
        growth_holdback_per_batch,
        jobs,
    )?;
    if let Some(kg_bin) = stdio_kg_bin {
        report.stdio_check = Some(run_stdio_roundtrip_check(kg_bin, pack_path)?);
    }
    Ok(report)
}

/// Runs the D20 Row 7 `CoreRpcSimBackend` suite on an already-validated [`LoadedPreviewPack`] using [`default_core_rpc_jobs`].
pub fn run_core_rpc_suite_loaded(
    loaded: &LoadedPreviewPack,
    modes: &[SimMode],
    activity_mode: StudyActivityMode,
    seeds: &[u64],
    blind_total_days: u64,
    growth_holdback_per_batch: usize,
) -> Result<CoreRpcSuiteReport> {
    run_core_rpc_suite_loaded_with_jobs(
        loaded,
        modes,
        activity_mode,
        seeds,
        blind_total_days,
        growth_holdback_per_batch,
        default_core_rpc_jobs(),
    )
}

/// Runs the D20 Row 7 `CoreRpcSimBackend` suite on an already-validated [`LoadedPreviewPack`]
/// with bounded worker threads (`jobs == 1` executes strictly sequentially; `jobs > 1` executes
/// isolated `(mode, seed)` runs in parallel and collects results in deterministic `(mode, seed)` order).
pub fn run_core_rpc_suite_loaded_with_jobs(
    loaded: &LoadedPreviewPack,
    modes: &[SimMode],
    activity_mode: StudyActivityMode,
    seeds: &[u64],
    blind_total_days: u64,
    growth_holdback_per_batch: usize,
    jobs: usize,
) -> Result<CoreRpcSuiteReport> {
    if jobs == 0 {
        bail!("jobs must be >= 1");
    }

    let regimes = [
        AttendanceRegime::Regular5m,
        AttendanceRegime::WeekendHeavy,
        AttendanceRegime::MarathonCram,
        AttendanceRegime::Dropout {
            gap_start_day: 7,
            gap_days: 7,
        },
        AttendanceRegime::MixedRealistic,
    ];

    let total_pack_slots: usize = loaded
        .pack
        .items
        .iter()
        .map(|item| item.lattice.slots.len())
        .sum();

    let total_pairs = modes.len().saturating_mul(seeds.len());
    let mut tasks = Vec::with_capacity(total_pairs.saturating_mul(2));
    // Schedule privileged runs before blind runs so long-running coverage seeds start immediately
    // while deterministic output ordering is preserved via `(mode_idx, seed_idx)` slot indices.
    for (mode_idx, &mode) in modes.iter().enumerate() {
        for (seed_idx, &seed) in seeds.iter().enumerate() {
            let slot_idx = mode_idx * seeds.len() + seed_idx;
            tasks.push(CoreRpcSuiteTask {
                slot_idx,
                mode,
                seed,
                kind: CoreRpcRunKind::Privileged,
            });
        }
    }
    for (mode_idx, &mode) in modes.iter().enumerate() {
        for (seed_idx, &seed) in seeds.iter().enumerate() {
            let slot_idx = mode_idx * seeds.len() + seed_idx;
            let regime = regimes[seed_idx % regimes.len()];
            tasks.push(CoreRpcSuiteTask {
                slot_idx,
                mode,
                seed,
                kind: CoreRpcRunKind::Blind(regime),
            });
        }
    }

    let shared_loaded = Arc::new(loaded.clone());
    let mut privileged_runs = Vec::with_capacity(total_pairs);
    let mut blind_runs = Vec::with_capacity(total_pairs);

    if jobs == 1 || tasks.len() <= 1 {
        let mut priv_slots: Vec<Option<CoreRpcRunReport>> = vec![None; total_pairs];
        let mut blind_slots: Vec<Option<CoreRpcRunReport>> = vec![None; total_pairs];
        for task in tasks {
            let report = run_single_core_rpc_task(
                &shared_loaded,
                activity_mode,
                blind_total_days,
                growth_holdback_per_batch,
                total_pack_slots,
                task,
            )?;
            match task.kind {
                CoreRpcRunKind::Privileged => priv_slots[task.slot_idx] = Some(report),
                CoreRpcRunKind::Blind(_) => blind_slots[task.slot_idx] = Some(report),
            }
        }
        privileged_runs.extend(priv_slots.into_iter().flatten());
        blind_runs.extend(blind_slots.into_iter().flatten());
    } else {
        let thread_count = jobs.min(tasks.len());
        let priv_slots: Vec<Mutex<Option<Result<CoreRpcRunReport>>>> =
            (0..total_pairs).map(|_| Mutex::new(None)).collect();
        let blind_slots: Vec<Mutex<Option<Result<CoreRpcRunReport>>>> =
            (0..total_pairs).map(|_| Mutex::new(None)).collect();
        let next_task = AtomicUsize::new(0);

        std::thread::scope(|scope| {
            for _ in 0..thread_count {
                scope.spawn(|| loop {
                    let idx = next_task.fetch_add(1, Ordering::Relaxed);
                    let Some(&task) = tasks.get(idx) else {
                        break;
                    };
                    let res = run_single_core_rpc_task(
                        &shared_loaded,
                        activity_mode,
                        blind_total_days,
                        growth_holdback_per_batch,
                        total_pack_slots,
                        task,
                    );
                    let target = match task.kind {
                        CoreRpcRunKind::Privileged => &priv_slots[task.slot_idx],
                        CoreRpcRunKind::Blind(_) => &blind_slots[task.slot_idx],
                    };
                    if let Ok(mut guard) = target.lock() {
                        *guard = Some(res);
                    }
                });
            }
        });

        for slot in priv_slots {
            let res = slot
                .into_inner()
                .map_err(|_| anyhow!("privileged worker slot lock poisoned"))?
                .ok_or_else(|| anyhow!("missing privileged worker result"))?;
            privileged_runs.push(res?);
        }
        for slot in blind_slots {
            let res = slot
                .into_inner()
                .map_err(|_| anyhow!("blind worker slot lock poisoned"))?
                .ok_or_else(|| anyhow!("missing blind worker result"))?;
            blind_runs.push(res?);
        }
    }

    let summary = CoreRpcSuiteSummary {
        privileged_runs: privileged_runs.len(),
        privileged_all_completed: privileged_runs.iter().all(|r| r.completed),
        blind_runs: blind_runs.len(),
        blind_all_completed: blind_runs.iter().all(|r| r.completed),
        all_no_idle_ok: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .all(|r| r.no_idle_ok),
        all_tail_starvation_ok: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .all(|r| r.tail_metrics.tail_starvation_ok),
        deadlock_count: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .filter(|r| r.deadlock.is_some())
            .count(),
        total_romaji_keystrokes: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .map(|r| r.input_metrics.romaji_keystrokes)
            .sum(),
        total_direct_non_ascii_chars: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .map(|r| r.input_metrics.direct_non_ascii_chars)
            .sum(),
        total_persisted_events: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .map(|r| r.input_metrics.persisted_events)
            .sum(),
    };

    Ok(CoreRpcSuiteReport {
        schema: "kg-sim-core-rpc-report/v1",
        pack_schema: loaded.pack.schema.clone(),
        pack_author: loaded.pack.author.clone(),
        pack_sha256: loaded.sha256.clone(),
        pack_item_count: loaded.pack.items.len(),
        pack_vocab_item_count: loaded.pack.vocab_items.len(),
        rubric_points: loaded.pack.rubric_points,
        epistemic_disclaimer: CORE_RPC_EPISTEMIC_DISCLAIMER,
        modes: modes.iter().map(|m| m.as_str().to_string()).collect(),
        activity_mode: activity_mode.as_str().to_string(),
        seeds: seeds.to_vec(),
        blind_total_days,
        summary,
        privileged_runs,
        blind_runs,
        stdio_check: None,
    })
}

/// Spawns `kg rpc --engine core --pack <PACK_PATH> --state-db <TEMP_REDB>` over OS stdin/stdout
/// pipes for a same-session NDJSON round-trip verification (sentence + vocab + `session.resume`).
pub fn run_stdio_roundtrip_check(kg_bin: &Path, pack_path: &Path) -> Result<CoreRpcStdioReport> {
    let loaded = load_preview_pack(pack_path).map_err(|e| anyhow!("{e:?}"))?;
    let temp_root = std::env::temp_dir().join(format!(
        "kg-sim-stdio-{}-{}",
        std::process::id(),
        &loaded.sha256[..8]
    ));
    std::fs::create_dir_all(&temp_root)?;
    let db_path = temp_root.join("stdio.redb");
    if db_path.exists() {
        let _ = std::fs::remove_file(&db_path);
    }

    let mut child = Command::new(kg_bin)
        .args([
            "rpc",
            "--engine",
            "core",
            "--pack",
            pack_path
                .to_str()
                .ok_or_else(|| anyhow!("non-UTF8 pack path"))?,
            "--state-db",
            db_path
                .to_str()
                .ok_or_else(|| anyhow!("non-UTF8 db path"))?,
            "--profile",
            "sim-stdio",
            "--enable-admin-inspector",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {}", kg_bin.display()))?;

    let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("missing stdin"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("missing stdout"))?;
    let mut reader = BufReader::new(stdout);

    let mut ids = RequestIdGen::new(0x571D_0001);
    let mut rpc_id = 0u64;
    let mut rev = 0u64;
    let mut wire_responses = 0usize;

    let mut call = |method: &str, params: Value| -> Result<Value> {
        rpc_id += 1;
        let line = json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": rpc_id,
            "method": method,
            "params": params,
        });
        writeln!(stdin, "{line}")?;
        stdin.flush()?;
        let mut resp_line = String::new();
        let read = reader.read_line(&mut resp_line)?;
        if read == 0 {
            bail!("unexpected EOF from kg rpc stdout");
        }
        wire_responses += 1;
        let resp: Value = serde_json::from_str(&resp_line)?;
        if let Some(err) = resp.get("error").filter(|v| !v.is_null()) {
            bail!("RPC error on {method}: {err}");
        }
        Ok(resp["result"].clone())
    };

    let item_by_id: BTreeMap<&str, &PreviewPackItem> = loaded
        .pack
        .items
        .iter()
        .map(|it| (it.id.as_str(), it))
        .collect();
    let vocab_by_id: BTreeMap<&str, &kg_cli::kg_core::VocabItemSpec> = loaded
        .pack
        .vocab_items
        .iter()
        .map(|v| (v.vocab_item_id.as_str(), v))
        .collect();

    let mut sentence_turns_completed = 0usize;
    let mut vocab_turns_completed = 0usize;
    let mut resume_verified = false;

    // 1. Complete 1 sentence turn via MixedInterleaved/SentenceProduction, checking resume mid-turn.
    if !loaded.pack.items.is_empty() {
        let r = call(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": ids.next_id().0,
                "session_rev": rev,
                "session_id": "sim-stdio-session",
                "mode": "practice",
            }),
        )?;
        rev = r["session_rev"].as_u64().unwrap_or(rev);
        if r["prompt"]["status"].as_str() == Some("teaching") {
            let b = call(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": ids.next_id().0,
                    "session_rev": rev,
                    "session_id": "sim-stdio-session",
                    "input": "",
                }),
            )?;
            rev = b["session_rev"].as_u64().unwrap_or(rev);
        }
        let resumed = call(
            METHOD_SESSION_RESUME,
            json!({ "session_id": "sim-stdio-session" }),
        )?;
        rev = resumed["session_rev"].as_u64().unwrap_or(rev);
        resume_verified = !resumed["active_prompt"].is_null();

        let insp = call(
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "sim-stdio-session" }),
        )?;
        if let Some(pid) = insp["selection"]["active_prompt_id"].as_str() {
            if let Some(item) = item_by_id.get(pid) {
                if let Some(inputs) =
                    solve_core_optimal_inputs(item, &BTreeSet::new(), &BTreeMap::new(), 1, false)
                {
                    for inp in inputs {
                        let sub = call(
                            METHOD_ATTEMPT_SUBMIT,
                            json!({
                                "request_id": ids.next_id().0,
                                "session_rev": rev,
                                "session_id": "sim-stdio-session",
                                "input": inp,
                            }),
                        )?;
                        rev = sub["session_rev"].as_u64().unwrap_or(rev);
                        if sub["completed"].as_bool().unwrap_or(false) {
                            sentence_turns_completed += 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    // 2. If vocab items exist, switch to VocabStandalone and complete 1 vocab turn.
    if !loaded.pack.vocab_items.is_empty() {
        let mode_res = call(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": ids.next_id().0,
                "session_rev": rev,
                "session_id": "sim-stdio-session",
                "activity_mode": "vocab_standalone",
            }),
        )?;
        rev = mode_res["session_rev"].as_u64().unwrap_or(rev);

        let vnext = call(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": ids.next_id().0,
                "session_rev": rev,
                "session_id": "sim-stdio-session",
                "mode": "practice",
            }),
        )?;
        rev = vnext["session_rev"].as_u64().unwrap_or(rev);
        let insp = call(
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "sim-stdio-session" }),
        )?;
        if let Some(vid) = insp["selection"]["active_prompt_id"].as_str() {
            if let Some(spec) = vocab_by_id.get(vid) {
                if let Some(target) = spec
                    .canonical_reading
                    .as_ref()
                    .or_else(|| spec.accepted_readings.first())
                    .or_else(|| spec.accepted_surfaces.first())
                {
                    let inp = if spec.fixture_kind
                        == kg_cli::kg_contracts::FixtureKind::SymbolicFixture
                    {
                        target.clone()
                    } else {
                        kana_to_romaji(target)
                    };
                    let sub = call(
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": ids.next_id().0,
                            "session_rev": rev,
                            "session_id": "sim-stdio-session",
                            "input": inp,
                        }),
                    )?;
                    if sub["completed"].as_bool().unwrap_or(false) {
                        vocab_turns_completed += 1;
                    }
                }
            }
        }
    }

    drop(stdin);
    let out = child.wait_with_output()?;
    let _ = std::fs::remove_dir_all(&temp_root);
    if !out.status.success() {
        bail!(
            "kg rpc exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    Ok(CoreRpcStdioReport {
        passed: sentence_turns_completed >= 1
            && (loaded.pack.vocab_items.is_empty() || vocab_turns_completed >= 1)
            && resume_verified,
        sentence_turns_completed,
        vocab_turns_completed,
        resume_verified,
        wire_responses,
        error: None,
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct LpCounters {
    prod_introduced: bool,
    vocab_introduced: bool,
    prod_ok: u64,
    prod_err: u64,
    vocab_ok: u64,
    vocab_err: u64,
    ok: u64,
    err: u64,
    assisted: u64,
    abstain: u64,
    reviews: u64,
}

fn apply_event_to_lp_counters(
    payload: &LearnerEventPayload,
    out: &mut BTreeMap<String, LpCounters>,
) {
    apply_event_to_lp_counters_tracked(payload, out, None);
}

fn apply_event_to_lp_counters_tracked(
    payload: &LearnerEventPayload,
    out: &mut BTreeMap<String, LpCounters>,
    mut touched: Option<&mut Vec<String>>,
) {
    match payload {
        LearnerEventPayload::PromptAssigned { target_lp_ids, .. } => {
            for lp in target_lp_ids {
                out.entry(lp.clone()).or_default().prod_introduced = true;
                if let Some(ref mut t) = touched {
                    t.push(lp.clone());
                }
            }
        }
        LearnerEventPayload::AttemptSubmitted { evidence, .. }
        | LearnerEventPayload::PromptGivenUp { evidence, .. }
        | LearnerEventPayload::FeedbackSubmitted { evidence, .. } => {
            for rec in evidence {
                let e = out.entry(rec.lp_id.clone()).or_default();
                e.prod_introduced = true;
                match rec.kind {
                    StoreEvidenceKind::UnaidedCorrect => {
                        e.prod_ok += 1;
                        e.ok += 1;
                        e.reviews += 1;
                    }
                    StoreEvidenceKind::UnaidedError => {
                        e.prod_err += 1;
                        e.err += 1;
                        e.reviews += 1;
                    }
                    StoreEvidenceKind::AssistedOrHint => {
                        e.assisted += 1;
                        e.reviews += 1;
                    }
                    StoreEvidenceKind::AbstainUnseenAlt => {
                        e.abstain += 1;
                    }
                    StoreEvidenceKind::ExposedOnly | StoreEvidenceKind::Unobserved => {}
                }
                if let Some(ref mut t) = touched {
                    t.push(rec.lp_id.clone());
                }
            }
        }
        LearnerEventPayload::PreviewCommand {
            action, argument, ..
        } if action == "vocab:deal" => {
            if let Some(val) = argument
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
            {
                if let Some(lp) = val.get("lp_id").and_then(Value::as_str) {
                    out.entry(lp.to_owned()).or_default().vocab_introduced = true;
                    if let Some(ref mut t) = touched {
                        t.push(lp.to_owned());
                    }
                }
            }
        }
        LearnerEventPayload::PreviewCommand {
            action, argument, ..
        } if action == "vocab:graded" => {
            if let Some(val) = argument
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
            {
                if let Some(lp) = val.get("lp_id").and_then(Value::as_str) {
                let e = out.entry(lp.to_owned()).or_default();
                e.vocab_introduced = true;
                match val.get("evidence").and_then(Value::as_str) {
                    Some("vocab_standalone_recall") => {
                        e.vocab_ok += 1;
                        e.ok += 1;
                        e.reviews += 1;
                    }
                    Some("vocab_standalone_error") => {
                        e.vocab_err += 1;
                        e.err += 1;
                        e.reviews += 1;
                    }
                    Some("vocab_standalone_assisted") => {
                        e.assisted += 1;
                        e.reviews += 1;
                    }
                    Some("vocab_standalone_abstain") => {
                        e.abstain += 1;
                    }
                    _ => {}
                }
                if let Some(ref mut t) = touched {
                    t.push(lp.to_owned());
                }
                }
            }
        }
        _ => {}
    }
}

fn select_growth_holdbacks(loaded: &LoadedPreviewPack, max_per_batch: usize) -> BTreeSet<LpId> {
    if max_per_batch == 0 {
        return BTreeSet::new();
    }
    let mut prereq_referenced: BTreeSet<&str> = BTreeSet::new();
    for item in &loaded.pack.items {
        for sup in &item.support_lps {
            prereq_referenced.insert(sup.as_str());
        }
        for pre in &item.prereq_lps {
            prereq_referenced.insert(pre.as_str());
        }
        for branch in &item.prereq_any_of {
            for pre in branch {
                prereq_referenced.insert(pre.as_str());
            }
        }
    }
    // Group non-root leaf candidates by prefix (`batch` or LP namespace) to keep initial
    // snapshots well-formed while ensuring CorpusGrowth holds back >= 1 non-root LP.
    let mut seen_hashes = BTreeSet::new();
    let mut initial_hashes = BTreeSet::new();
    for item in &loaded.pack.items {
        if item.is_holdout == Some(true) || item.answer.trim().is_empty() {
            continue;
        }
        let h = kg_cli::kg_corpus::canonical_content_hash(&item.answer);
        if seen_hashes.insert(h.clone()) {
            initial_hashes.insert((item.target_lp.clone(), h));
        }
    }
    let _ = initial_hashes;

    let mut by_prefix: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in &loaded.pack.items {
        if item.is_holdout == Some(true) || item.answer.trim().is_empty() {
            continue;
        }
        let is_non_root = !item.prereq_lps.is_empty()
            || !item.prereq_any_of.is_empty()
            || !item.support_lps.is_empty();
        if !is_non_root || prereq_referenced.contains(item.target_lp.as_str()) {
            continue;
        }
        let prefix = item
            .id
            .split([':', '.', '/'])
            .nth(1)
            .unwrap_or("default")
            .to_owned();
        let list = by_prefix.entry(prefix).or_default();
        if !list.contains(&item.target_lp) {
            list.push(item.target_lp.clone());
        }
    }

    let mut held_back = BTreeSet::new();
    for (_prefix, lps) in by_prefix {
        for lp in lps.into_iter().take(max_per_batch) {
            held_back.insert(LpId(lp));
        }
    }
    // Ensure held_back leaves at least 1 initial root LP for fallback!
    if held_back.is_empty() {
        for item in &loaded.pack.items {
            if item.is_holdout != Some(true)
                && (!item.prereq_lps.is_empty() || !item.prereq_any_of.is_empty())
            {
                held_back.insert(LpId(item.target_lp.clone()));
                break;
            }
        }
    }
    held_back
}

fn select_ticket_pool_candidate(
    items: &[PreviewPackItem],
    pool: &[usize],
    ticket: &GenerationTicket,
    promoted_sentence_ids: &BTreeSet<String>,
    service: &CorpusService,
    batch_hashes: &BTreeSet<ContentHash>,
) -> Option<(usize, Option<Formality>)> {
    let snapshot = service.snapshot();
    let eligible_for = |idx: usize, override_formality: Option<Formality>| -> bool {
        let item = &items[idx];
        if promoted_sentence_ids.contains(&item.id) || item.answer.trim().is_empty() {
            return false;
        }
        if snapshot.get(&SentenceId::new(&item.id)).is_some() {
            return false;
        }
        let hash = canonical_content_hash(&item.answer);
        if snapshot.find_by_content_hash(&hash).is_some() || batch_hashes.contains(&hash) {
            return false;
        }
        let support_ok = item.support_lps.iter().all(|sup| {
            let sup_id = CorpusLpId::new(sup);
            sup_id == ticket.need.anchor_lp
                || (!ticket.need.forbidden_untaught.contains(&sup_id)
                    && (ticket.need.allowed_support.contains(&sup_id)
                        || ticket.need.co_target_lps.contains(&sup_id)))
        });
        if !support_ok {
            return false;
        }
        let co_target_ok = ticket.need.co_target_lps.iter().all(|co| {
            item.target_lp == co.as_str() || item.support_lps.iter().any(|s| s == co.as_str())
        });
        if !co_target_ok {
            return false;
        }
        let formality = override_formality.unwrap_or_else(|| match &item.lattice.register_policy {
            RegisterPolicy::Required { required, .. } => register_to_formality(*required),
            RegisterPolicy::PreferredAllowAlternate { preferred, .. } => {
                register_to_formality(*preferred)
            }
            RegisterPolicy::Any => Formality::Polite,
        });
        ticket
            .need
            .constraints
            .matches_attributes(&item.answer, formality, &BTreeSet::new(), 1)
    };

    if let Some(idx) = pool.iter().copied().find(|&idx| eligible_for(idx, None)) {
        return Some((idx, None));
    }
    if let Some(req) = ticket.need.constraints.required_formality {
        if let Some(idx) = pool.iter().copied().find(|&idx| {
            matches!(items[idx].lattice.register_policy, RegisterPolicy::Any)
                && eligible_for(idx, Some(req))
        }) {
            return Some((idx, Some(req)));
        }
    }
    None
}

fn preview_item_to_draft(
    item: &PreviewPackItem,
    edition: &EditionId,
    pack_author: &str,
    override_formality: Option<Formality>,
    draft_id: String,
    ticket_id: Option<TicketId>,
) -> DraftCandidate {
    let surface = item.answer.clone();
    let mut anchor_lps = BTreeSet::new();
    anchor_lps.insert(CorpusLpId::new(&item.target_lp));

    let mut lp_bindings = vec![LpSpanBinding {
        lp_id: CorpusLpId::new(&item.target_lp),
        spans: vec![TextSpan::new(0, surface.len(), SpanRole::AnchorPrimary)],
        required: true,
    }];
    let mut seen_sup = BTreeSet::new();
    seen_sup.insert(item.target_lp.clone());
    for sup in &item.support_lps {
        if seen_sup.insert(sup.clone()) {
            lp_bindings.push(LpSpanBinding {
                lp_id: CorpusLpId::new(sup),
                spans: vec![TextSpan::new(0, surface.len(), SpanRole::RequiredSupport)],
                required: true,
            });
        }
    }

    let formality = override_formality.unwrap_or_else(|| match &item.lattice.register_policy {
        RegisterPolicy::Required { required, .. } => register_to_formality(*required),
        RegisterPolicy::PreferredAllowAlternate { preferred, .. } => {
            register_to_formality(*preferred)
        }
        RegisterPolicy::Any => Formality::Polite,
    });

    let (origin, rights) = if pack_author == "symbolic_fixture" {
        (
            ContentOrigin::SymbolicFixture {
                author_id: SIM_AUTHOR_ID.to_owned(),
            },
            DataRightsTag::SymbolicFixtureOnly,
        )
    } else {
        (
            ContentOrigin::AuthoredProduction {
                author_id: SIM_AUTHOR_ID.to_owned(),
                model_class: AuthorModelClass::ClaudeOpus,
            },
            DataRightsTag::OriginalKotogramMit,
        )
    };

    DraftCandidate {
        draft_id: DraftId::new(draft_id),
        ticket_id,
        sentence_id: SentenceId::new(&item.id),
        edition: edition.clone(),
        pool: PoolKind::LiveTraining,
        surface,
        anchor_lps,
        lp_bindings,
        formality,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin,
        rights,
    }
}

fn register_to_formality(reg: Register) -> Formality {
    match reg {
        Register::Casual | Register::Plain => Formality::Casual,
        Register::Polite => Formality::Polite,
        Register::Formal => Formality::Formal,
        Register::Written => Formality::Written,
        Register::Kenjougo => Formality::Kenjougo,
        Register::Sonkeigo => Formality::Sonkeigo,
    }
}

fn item_is_structurally_eligible(item: &PreviewPackItem, known: &BTreeSet<String>) -> bool {
    if !item.support_lps.iter().all(|lp| known.contains(lp)) {
        return false;
    }
    if known.contains(&item.target_lp) {
        return true;
    }
    if !item.prereq_lps.iter().all(|lp| known.contains(lp)) {
        return false;
    }
    if !item.prereq_any_of.is_empty()
        && !item
            .prereq_any_of
            .iter()
            .any(|branch| branch.iter().all(|lp| known.contains(lp)))
    {
        return false;
    }
    true
}

fn solve_core_optimal_inputs(
    item: &PreviewPackItem,
    filled_slots: &BTreeSet<SlotId>,
    locked_branches: &BTreeMap<String, String>,
    seed: u64,
    vary_order: bool,
) -> Option<Vec<String>> {
    let lattice = &item.lattice;
    let mut required_branch = locked_branches.clone();
    let mut binding_slots: BTreeSet<SlotId> = BTreeSet::new();
    for binding in &lattice.lp_bindings {
        if binding.lp_id.as_str() == item.target_lp {
            for sid in &binding.required_slots {
                binding_slots.insert(sid.clone());
            }
            for (k, v) in &binding.required_branch {
                if let Some(existing) = required_branch.get(k) {
                    if existing != v {
                        return solve_from_sentence_alternatives(item, &required_branch);
                    }
                }
                required_branch.insert(k.clone(), v.clone());
            }
        }
    }

    let preferred_register = match &lattice.register_policy {
        RegisterPolicy::Any => None,
        RegisterPolicy::Required { required, .. } => {
            let val = required.as_branch_value().to_string();
            if let Some(existing) = required_branch.get("register") {
                if existing != &val {
                    return solve_from_sentence_alternatives(item, &required_branch);
                }
            }
            required_branch.insert("register".to_string(), val);
            Some(*required)
        }
        RegisterPolicy::PreferredAllowAlternate { preferred, .. } => Some(*preferred),
    };

    let mut open_slots: Vec<&kg_grade::SlotSpec> = lattice
        .slots
        .iter()
        .filter(|s| !filled_slots.contains(&s.id))
        .filter(|s| !s.optional || binding_slots.contains(&s.id))
        .collect();
    open_slots.sort_by(|a, b| {
        a.display_order
            .cmp(&b.display_order)
            .then_with(|| a.id.as_str().cmp(b.id.as_str()))
    });

    let mut chosen: Vec<&Realization> = Vec::with_capacity(open_slots.len());
    if !backtrack_core_slots(
        &open_slots,
        0,
        &item.target_lp,
        preferred_register,
        &lattice.register_policy,
        &mut required_branch,
        &mut chosen,
    ) {
        return solve_from_sentence_alternatives(item, &required_branch);
    }

    let surfaces: Vec<&str> = chosen.into_iter().filter_map(pick_best_surface).collect();
    if surfaces.is_empty() {
        return solve_from_sentence_alternatives(item, &required_branch);
    }
    let _ = (vary_order, seed);
    let joined: String = surfaces.concat();
    Some(vec![kana_to_romaji(&joined)])
}

fn solve_from_sentence_alternatives(
    item: &PreviewPackItem,
    locked_branches: &BTreeMap<String, String>,
) -> Option<Vec<String>> {
    let locked_reg = locked_branches.get("register").map(String::as_str);
    for alt in &item.sentence_alternatives {
        if alt.is_alternate_only {
            continue;
        }
        if let Some(req) = locked_reg {
            if let Some(reg) = alt.register {
                if reg.as_branch_value() != req {
                    continue;
                }
            }
        }
        if let Some(surf) = alt
            .accepted_surfaces
            .iter()
            .find(|s| is_kana_or_punct(s))
            .or_else(|| alt.accepted_surfaces.first())
        {
            return Some(vec![kana_to_romaji(surf)]);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn backtrack_core_slots<'a>(
    slots: &[&'a kg_grade::SlotSpec],
    idx: usize,
    target_lp: &str,
    preferred_register: Option<Register>,
    policy: &RegisterPolicy,
    locked: &mut BTreeMap<String, String>,
    chosen: &mut Vec<&'a Realization>,
) -> bool {
    if idx == slots.len() {
        return true;
    }
    let slot = slots[idx];
    let mut candidates: Vec<(usize, &'a Realization)> = slot
        .realizations
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_contrast_near_miss && !r.accepted_surfaces.is_empty())
        .collect();

    candidates.sort_by_key(|(orig_idx, r)| {
        let probes_target = !r.probed_lps.iter().any(|lp| lp.as_str() == target_lp);
        let alt_only = r.is_alternate_only;
        let not_preferred_reg = preferred_register.is_some_and(|pref| r.register != Some(pref));
        let not_kana = !r.accepted_surfaces.iter().any(|s| is_kana_or_punct(s));
        (
            probes_target,
            alt_only,
            not_preferred_reg,
            not_kana,
            *orig_idx,
        )
    });

    for (_, real) in candidates {
        let Some(added_keys) = try_apply_constraints(real, policy, locked) else {
            continue;
        };
        chosen.push(real);
        if backtrack_core_slots(
            slots,
            idx + 1,
            target_lp,
            preferred_register,
            policy,
            locked,
            chosen,
        ) {
            return true;
        }
        chosen.pop();
        for k in added_keys {
            locked.remove(&k);
        }
    }
    false
}

fn try_apply_constraints(
    real: &Realization,
    policy: &RegisterPolicy,
    locked: &mut BTreeMap<String, String>,
) -> Option<Vec<String>> {
    if let Some(reg) = real.register {
        match policy {
            RegisterPolicy::Any => {}
            RegisterPolicy::Required { required, .. } if reg != *required => return None,
            RegisterPolicy::PreferredAllowAlternate {
                preferred,
                allowed_alternates,
                ..
            } if reg != *preferred && !allowed_alternates.contains(&reg) => return None,
            _ => {}
        }
        let val = reg.as_branch_value();
        if let Some(existing) = locked.get("register") {
            if existing != val {
                return None;
            }
        }
    }
    for (k, v) in &real.branch_constraints {
        if let Some(existing) = locked.get(k) {
            if existing != v {
                return None;
            }
        }
    }

    let mut added = Vec::new();
    if let Some(reg) = real.register {
        if !locked.contains_key("register") {
            locked.insert("register".to_string(), reg.as_branch_value().to_string());
            added.push("register".to_string());
        }
    }
    for (k, v) in &real.branch_constraints {
        if !locked.contains_key(k) {
            locked.insert(k.clone(), v.clone());
            added.push(k.clone());
        }
    }
    Some(added)
}

fn pick_best_surface(real: &Realization) -> Option<&str> {
    if real.accepted_surfaces.is_empty() {
        return None;
    }
    let mut best: Option<&str> = None;
    for surf in &real.accepted_surfaces {
        if !is_kana_or_punct(surf) {
            continue;
        }
        let clean = !surf.ends_with('\u{3001}') && !surf.ends_with(',');
        let key = (!clean, surf.chars().count(), surf.as_str());
        if best.is_none_or(|b| {
            let b_clean = !b.ends_with('\u{3001}') && !b.ends_with(',');
            key < (!b_clean, b.chars().count(), b)
        }) {
            best = Some(surf.as_str());
        }
    }
    best.or_else(|| real.accepted_surfaces.first().map(String::as_str))
}

fn sync_filled_slots_from_input(
    item: &PreviewPackItem,
    committed: &str,
    active: &mut ActiveCorePrompt,
) {
    let norm = kg_grade::normalize_surface(committed);
    for slot in &item.lattice.slots {
        if active.filled_slots.contains(&slot.id) {
            continue;
        }
        for real in &slot.realizations {
            if real.is_contrast_near_miss {
                continue;
            }
            if real
                .accepted_surfaces
                .iter()
                .any(|s| kg_grade::normalize_surface(s) == norm)
            {
                active.filled_slots.insert(slot.id.clone());
                if let Some(reg) = real.register {
                    active
                        .locked_branches
                        .insert("register".to_owned(), reg.as_branch_value().to_owned());
                }
                for (k, v) in &real.branch_constraints {
                    active.locked_branches.insert(k.clone(), v.clone());
                }
                return;
            }
        }
    }
}

fn vocab_reading_from_view(view: &Value) -> Option<String> {
    if let Some(arr) = view.get("answer_ruby").and_then(Value::as_array) {
        let mut joined = String::new();
        for seg in arr {
            if let Some(reading) = seg.get("reading").and_then(Value::as_str) {
                joined.push_str(reading);
            } else if let Some(text) = seg.get("text").and_then(Value::as_str) {
                joined.push_str(text);
            }
        }
        if !joined.trim().is_empty() {
            return Some(joined);
        }
    }
    if let Some(arr) = view.get("answer_glosses").and_then(Value::as_array) {
        for part in arr {
            if let Some(r) = part.get("reading").and_then(Value::as_str) {
                if !r.trim().is_empty() {
                    return Some(r.to_owned());
                }
            }
        }
    }
    view.get("accepted_answer")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

fn extract_string_array(val: &Value) -> Vec<String> {
    val.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn derive_request_id(base: &RequestId, tag: &str) -> RequestId {
    let mut a = 0x9E37_79B9_7F4A_7C15u64;
    let mut b = 0x94D0_49BB_1331_11EBu64;
    for &byte in base.0.as_bytes().iter().chain(tag.as_bytes().iter()) {
        a = mix64(a.wrapping_add(u64::from(byte)));
        b = mix64(b ^ u64::from(byte).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    }
    RequestId(format!(
        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
        (a >> 32) as u32,
        ((a >> 16) & 0xffff) as u16,
        (a & 0x0fff) as u16,
        ((b >> 48) & 0x0fff) as u16,
        b & 0xffff_ffff_ffff
    ))
}

fn opaque_context_signature(prompt: &str) -> String {
    let mut a = 0x243F_6A88_85A3_08D3u64;
    let mut b = 0x1319_8A2E_0370_7344u64;
    for &byte in prompt.as_bytes() {
        a = mix64(a ^ u64::from(byte));
        b = mix64(b.wrapping_add(u64::from(byte).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    }
    format!("ctx-{a:016x}{b:016x}")
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn stage_mut(stages: &mut OracleStageSnapshot, kind: LpKind) -> &mut StageCounts {
    match kind {
        LpKind::Grammar => &mut stages.grammar,
        LpKind::Vocab => &mut stages.vocab,
        LpKind::Tail => &mut stages.tail,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_core_run_report(
    harness: &'static str,
    mode: SimMode,
    activity_mode: StudyActivityMode,
    seed: u64,
    regime: Option<String>,
    completed: bool,
    final_clock_secs: u64,
    steps_executed: u64,
    stages: &OracleStageSnapshot,
    vocab_standalone_counts: (usize, usize, usize),
    corpus_snapshot_version: u64,
    early_consolidation_serves: u64,
    unexpected_idle_when_eligible: u64,
    misconfigured_empty_corpus_hits: u64,
    tail_metrics: TailStarvationMetrics,
    input_metrics: RealPreviewMetrics,
    blind_behavior: Option<BlindBehaviorReport>,
    deadlock: Option<DeadlockReproducerReport>,
) -> CoreRpcRunReport {
    let sum = |f: fn(&StageCounts) -> u64| f(&stages.grammar) + f(&stages.vocab) + f(&stages.tail);
    let reached_lps =
        stages.grammar.reached_lps + stages.vocab.reached_lps + stages.tail.reached_lps;
    let durable_lps =
        stages.grammar.durable_lps + stages.vocab.durable_lps + stages.tail.durable_lps;
    let total_lps = stages.grammar.total_lps + stages.vocab.total_lps + stages.tail.total_lps;
    let delayed_ok = sum(|s| s.unaided_delayed_transfer_ok);
    let delayed_err = sum(|s| s.unaided_delayed_transfer_err);
    let scored_reviews = input_metrics
        .review_attempts
        .saturating_sub(input_metrics.review_abstained);
    let delayed_recall_rate = if scored_reviews > 0 {
        Some((input_metrics.review_clean_ok as f64) / (scored_reviews as f64))
    } else {
        None
    };
    let no_idle_ok = deadlock.is_none()
        && unexpected_idle_when_eligible == 0
        && misconfigured_empty_corpus_hits == 0;

    CoreRpcRunReport {
        harness,
        mode: mode.as_str().to_string(),
        activity_mode: activity_mode.as_str().to_string(),
        seed,
        regime,
        completed,
        final_clock_secs,
        final_clock_days: (final_clock_secs as f64) / (SECONDS_PER_DAY as f64),
        steps_executed,
        reached_lps,
        durable_lps,
        total_lps,
        grammar_durable: stages.grammar.durable_lps,
        grammar_total: stages.grammar.total_lps,
        vocab_durable: stages.vocab.durable_lps,
        vocab_total: stages.vocab.total_lps,
        tail_durable: stages.tail.durable_lps,
        tail_total: stages.tail.total_lps,
        vocab_standalone_total: vocab_standalone_counts.0,
        vocab_standalone_reached: vocab_standalone_counts.1,
        vocab_standalone_durable: vocab_standalone_counts.2,
        corpus_tickets_enqueued: stages.corpus_tickets_enqueued,
        corpus_tickets_promoted: stages.corpus_tickets_promoted,
        corpus_fallback_serves: stages.corpus_fallback_serves,
        corpus_snapshot_version,
        early_consolidation_serves,
        unexpected_idle_when_eligible,
        misconfigured_empty_corpus_hits,
        no_idle_ok,
        tail_metrics,
        delayed_recall_ok: delayed_ok,
        delayed_recall_err: delayed_err,
        delayed_recall_rate,
        abstain_unseen_alt: sum(|s| s.abstain_unseen_alt),
        input_metrics,
        blind_behavior,
        deadlock,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_reading_from_view_prefers_answer_ruby_over_kanji_accepted_answer() {
        let view = json!({
            "accepted_answer": "\u{98DF}\u{3079}\u{308B}",
            "answer_ruby": [
                {"text": "\u{98DF}", "reading": "\u{305F}"},
                {"text": "\u{3079}\u{308B}", "reading": null}
            ]
        });
        assert_eq!(
            vocab_reading_from_view(&view).as_deref(),
            Some("\u{305F}\u{3079}\u{308B}")
        );
    }

    #[test]
    fn vocab_reading_from_view_falls_back_to_answer_glosses_then_accepted_answer() {
        let gloss_view = json!({
            "accepted_answer": "\u{98DF}\u{3079}\u{308B}",
            "answer_glosses": [{"surface": "\u{98DF}\u{3079}\u{308B}", "reading": "\u{305F}\u{3079}\u{308B}"}]
        });
        assert_eq!(
            vocab_reading_from_view(&gloss_view).as_deref(),
            Some("\u{305F}\u{3079}\u{308B}")
        );

        let sym_view = json!({ "accepted_answer": "sym_word_a" });
        assert_eq!(
            vocab_reading_from_view(&sym_view).as_deref(),
            Some("sym_word_a")
        );
    }

    #[test]
    fn tail_metrics_requires_zero_starved_past_lag_even_when_consecutive_non_tail_is_bounded() {
        let pack_bytes = serde_json::to_vec(&json!({
            "schema": kg_cli::kg_rpc::PREVIEW_PACK_SCHEMA,
            "author": "symbolic_fixture",
            "rubric_points": 0,
            "labels": {
                "preview": "P", "teach": "T", "example": "E", "practice": "Pr",
                "so_far": "S", "more_needed": "M", "placed": "Pl", "not_placed": "Np",
                "duplicate": "D", "bind": "B", "register_mismatch": "R", "order": "O",
                "complete": "C", "hint": "H", "answer": "A", "challenge": "Ch",
                "actions": "Ac", "continue": "Co", "stop": "St", "again": "Ag",
                "saved": "Sa", "review": "Re"
            },
            "items": [{
                "id": "st:tail.a/intro",
                "target_lp": "lp:tail.a",
                "role": "intro",
                "band": "N1",
                "is_tail": true,
                "explanation": "E",
                "example": "EX",
                "prompt": "P",
                "support": [],
                "hint": "H",
                "answer": "ぱぴ。",
                "lattice": {
                    "lattice_id": "lat:tail_a",
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r0",
                            "accepted_surfaces": ["ぱぴ"],
                            "canonical_display": "ぱぴ",
                            "probed_lps": ["lp:tail.a"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }]
        }))
        .unwrap();
        let loaded = kg_cli::kg_rpc::parse_preview_pack_bytes(&pack_bytes).unwrap();
        let mut cfg = CoreRpcSimConfig::privileged(
            1,
            SimMode::FrozenOffline,
            kg_cli::kg_contracts::StudyActivityMode::SentenceProduction,
        );
        cfg.max_tail_peer_lag = 2;
        let store = RedbEventStore::in_memory().unwrap();
        let mut backend = CoreRpcSimBackend::from_loaded_pack(loaded, store, cfg).unwrap();
        backend.tail_tracker.max_consecutive_non_tail = 1;
        backend
            .tail_tracker
            .utility_peers_while_waited
            .insert(LpId("lp:tail.a".to_owned()), 3);

        let metrics = backend.tail_metrics(false);
        assert_eq!(metrics.tail_starved_past_lag_count, 1);
        assert!(!metrics.tail_starvation_ok);
    }

    #[test]
    fn tail_metrics_rank_scaled_quota_bound_catches_starvation_past_rank_limit_or_consec_limit() {
        let make_item = |id: &str, lp: &str| {
            json!({
                "id": id,
                "target_lp": lp,
                "role": "intro",
                "band": "N1",
                "is_tail": true,
                "explanation": "E",
                "example": "EX",
                "prompt": "P",
                "support": [],
                "hint": "H",
                "answer": "ぱぴ。",
                "lattice": {
                    "lattice_id": format!("lat:{id}"),
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r0",
                            "accepted_surfaces": ["ぱぴ"],
                            "canonical_display": "ぱぴ",
                            "probed_lps": [lp]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            })
        };
        let pack_bytes = serde_json::to_vec(&json!({
            "schema": kg_cli::kg_rpc::PREVIEW_PACK_SCHEMA,
            "author": "symbolic_fixture",
            "rubric_points": 0,
            "labels": {
                "preview": "P", "teach": "T", "example": "E", "practice": "Pr",
                "so_far": "S", "more_needed": "M", "placed": "Pl", "not_placed": "Np",
                "duplicate": "D", "bind": "B", "register_mismatch": "R", "order": "O",
                "complete": "C", "hint": "H", "answer": "A", "challenge": "Ch",
                "actions": "Ac", "continue": "Co", "stop": "St", "again": "Ag",
                "saved": "Sa", "review": "Re"
            },
            "items": [
                make_item("st:tail.a/intro", "lp:gram.tail_a"),
                make_item("st:tail.b/intro", "lp:gram.tail_b")
            ]
        }))
        .unwrap();
        let loaded = kg_cli::kg_rpc::parse_preview_pack_bytes(&pack_bytes).unwrap();
        let cfg = CoreRpcSimConfig::privileged(
            1,
            SimMode::FrozenOffline,
            kg_cli::kg_contracts::StudyActivityMode::SentenceProduction,
        );
        let store = RedbEventStore::in_memory().unwrap();
        let mut backend = CoreRpcSimBackend::from_loaded_pack(loaded, store, cfg).unwrap();

        let t_a = LpId("lp:gram.tail_a".to_owned());
        let t_b = LpId("lp:gram.tail_b".to_owned());
        backend.tail_tracker.unlocked_at_step.insert(t_a.clone(), 1);
        backend.tail_tracker.unlocked_at_step.insert(t_b.clone(), 1);
        backend.tail_tracker.admitted_at_step.insert(t_a.clone(), 10);
        backend.tail_tracker.admitted_at_step.insert(t_b.clone(), 50);
        backend.tail_tracker.max_consecutive_non_tail = 9;
        backend.tail_tracker.utility_peers_while_waited.insert(t_a, 9);
        // `t_b` is rank_k = 2 (`t_a` same-kind admitted ahead of it in [1, 50)), so bound = 2 * 20 = 40.
        backend
            .tail_tracker
            .utility_peers_while_waited
            .insert(t_b.clone(), 40);
        let ok_metrics = backend.tail_metrics(true);
        assert_eq!(ok_metrics.tail_starved_past_lag_count, 0);
        assert!(ok_metrics.tail_starvation_ok);

        // Starving past rank_k * 20 (`41 > 40`) MUST fail even when max_consecutive_non_tail <= 20.
        backend
            .tail_tracker
            .utility_peers_while_waited
            .insert(t_b.clone(), 41);
        let starved_metrics = backend.tail_metrics(true);
        assert_eq!(starved_metrics.tail_starved_past_lag_count, 1);
        assert!(!starved_metrics.tail_starvation_ok);

        // Exceeding max_consecutive_non_tail > 20 MUST also fail even if rank_k wait is within bound.
        backend
            .tail_tracker
            .utility_peers_while_waited
            .insert(t_b, 25);
        backend.tail_tracker.max_consecutive_non_tail = 21;
        let consec_fail = backend.tail_metrics(true);
        assert_eq!(consec_fail.tail_starved_past_lag_count, 0);
        assert!(!consec_fail.tail_starvation_ok);
    }

    #[test]
    fn record_ticket_from_view_reschedules_reopened_fulfilled_ticket() {
        let pack_bytes = serde_json::to_vec(&json!({
            "schema": kg_cli::kg_rpc::PREVIEW_PACK_SCHEMA,
            "author": "symbolic_fixture",
            "rubric_points": 0,
            "labels": {
                "preview": "P", "teach": "T", "example": "E", "practice": "Pr",
                "so_far": "S", "more_needed": "M", "placed": "Pl", "not_placed": "Np",
                "duplicate": "D", "bind": "B", "register_mismatch": "R", "order": "O",
                "complete": "C", "hint": "H", "answer": "A", "challenge": "Ch",
                "actions": "Ac", "continue": "Co", "stop": "St", "again": "Ag",
                "saved": "Sa", "review": "Re"
            },
            "items": [{
                "id": "st:root.a/intro",
                "target_lp": "lp:gram.root_a",
                "role": "intro",
                "band": "N5",
                "explanation": "E",
                "example": "EX",
                "prompt": "P",
                "support": [],
                "hint": "H",
                "answer": "ぱぴ。",
                "lattice": {
                    "lattice_id": "lat:root_a",
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r0",
                            "accepted_surfaces": ["ぱぴ"],
                            "canonical_display": "ぱぴ",
                            "probed_lps": ["lp:gram.root_a"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }]
        }))
        .unwrap();
        let loaded = kg_cli::kg_rpc::parse_preview_pack_bytes(&pack_bytes).unwrap();
        let cfg = CoreRpcSimConfig::privileged(
            1,
            SimMode::CorpusGrowth,
            kg_cli::kg_contracts::StudyActivityMode::MixedInterleaved,
        );
        let store = RedbEventStore::in_memory().unwrap();
        let mut backend = CoreRpcSimBackend::from_loaded_pack(loaded, store, cfg).unwrap();

        let view = json!({
            "corpus_ticket_id": "tkt_reopen_001",
            "corpus_ticket_created": true
        });
        backend.record_ticket_from_view(&view);
        assert_eq!(backend.stages.corpus_tickets_enqueued, 1);
        assert!(backend.scheduled_promotions.contains_key("tkt_reopen_001"));

        // Simulate fulfillment removing it from scheduled_promotions while seen_ticket_ids retains it.
        backend.scheduled_promotions.remove("tkt_reopen_001");
        backend.now_secs += 10_000;

        // Reopening the same ticket_id with corpus_ticket_created == true MUST reschedule it.
        backend.record_ticket_from_view(&view);
        assert_eq!(backend.stages.corpus_tickets_enqueued, 2);
        assert_eq!(
            backend.scheduled_promotions.get("tkt_reopen_001").copied(),
            Some(backend.now_secs + backend.config.ticket_latency_secs)
        );
    }
}
