#![forbid(unsafe_code)]

//! Live `CorpusService`-backed deterministic simulation backend for `kg-sim`.
//!
//! Wires the real `kg-corpus::CorpusService::select_or_request` (via
//! `kg_cli::corpus_wire::CorpusServiceSelector`) into `kg-rpc::CoreSessionEngine`,
//! `kg-rpc::RpcDispatcher`, and an in-memory `kg-store::RedbEventStore` under a
//! deterministic virtual clock (zero wall-clock reads, zero OS entropy, zero
//! human-facing learner prose).
//!
//! Governance & epistemic notice:
//! - Strictly `symbolic_fixture` (`rubric_points = 0`) when constructed from
//!   [`SymbolFixture`]; proves live corpus selection, non-blocking fallback,
//!   deduplicated generation-ticket emission, holdout-wall segregation, and
//!   staged promotion mechanics — NOT empirical human learning.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use kg_cli::corpus_wire::CorpusServiceSelector;
use kg_cli::kg_contracts::{
    EditionId as ContractEditionId, EditionRef, FixtureKind, JlptBand, LpId as ContractLpId,
    PromptId, RegisterFormality, Seed,
};
use kg_cli::kg_core::{PromptCatalog, PromptSpec, SlotSpec as CoreSlotSpec, SlotVariant};
use kg_cli::kg_corpus::{
    ContentOrigin, CorpusService, DataRightsTag, DeploymentMode, DraftCandidate, DraftId,
    EditionId, Formality, GenerationTicket, HoldoutEntry, HoldoutWall, LinguisticValidity,
    LpId as CorpusLpId, LpSpanBinding, PoolKind, ReviewChecklist, SentenceId, SnapshotPolicy,
    SpanRole, TextSpan, TicketId, TicketStatus,
};
use kg_cli::kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JsonRpcRequest, JsonRpcResponse, RpcDispatcher,
    ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_SESSION_REV_CONFLICT, JSONRPC_VERSION,
    METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT, METHOD_PROFILE_SUMMARY,
    METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT, METHOD_SESSION_RESUME,
};
use kg_store::{EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{json, Value};

use crate::fixtures::{SymbolFixture, SymbolLp, SymbolSentence};
use crate::protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, EvidenceKind, FeedbackKind, LpId, LpKind,
    OracleSnapshot, OracleStageSnapshot, PrivilegedOracle, ProfileSummaryView, RequestId, RpcError,
    SessionNextResult, SessionRev, SimBackend, SimMode, SlotCue, StageCounts,
};

const DEFAULT_TICKET_LATENCY_SECS: u64 = 2 * 3_600;
const SIM_PROFILE_ID: &str = "sim-corpus-learner";
const SIM_SESSION_ID: &str = "sim-corpus-session";
const SIM_AUTHOR_ID: &str = "sim-corpus-author";
const SIM_REVIEWER_ID: &str = "sim-corpus-reviewer";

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

/// Configuration for [`CorpusSimBackend`].
#[derive(Debug, Clone)]
pub struct CorpusSimConfig {
    pub seed: u64,
    /// Virtual-clock delay before an open generation ticket is fulfilled & promoted
    /// in [`SimMode::CorpusGrowth`] mode.
    pub ticket_latency_secs: u64,
    /// Minimum `unaided_correct` count per LP to treat the LP as durable.
    pub required_unaided_correct_for_durable: u64,
    /// Forward up to 2 currently due LPs as bounded `co_target_lps` on corpus requests.
    pub enable_co_targets: bool,
    /// Return `SessionComplete` once every LP in the fixture meets the durability count.
    pub complete_when_all_durable: bool,
}

impl Default for CorpusSimConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            ticket_latency_secs: DEFAULT_TICKET_LATENCY_SECS,
            required_unaided_correct_for_durable: 2,
            enable_co_targets: false,
            complete_when_all_durable: true,
        }
    }
}

impl CorpusSimConfig {
    pub fn with_seed(seed: u64) -> Self {
        Self {
            seed,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveSimPrompt {
    turn_id: String,
    prompt_id: String,
    corpus_fallback_active: bool,
    filled_by_slot: Vec<Option<String>>,
    good_stopping_point: bool,
}

/// Deterministic `SimBackend + PrivilegedOracle` driven by `CoreSessionEngine` +
/// live `CorpusService::select_or_request`.
pub struct CorpusSimBackend {
    fixture: SymbolFixture,
    mode: SimMode,
    config: CorpusSimConfig,
    now_secs: u64,
    clock: SharedVirtualClock,
    dispatcher: RpcDispatcher<RedbEventStore, CoreSessionEngine, SharedVirtualClock>,
    auth: AuthContext,
    corpus_service: Arc<Mutex<CorpusService>>,
    lp_map: BTreeMap<LpId, SymbolLp>,
    sentence_map: BTreeMap<String, SymbolSentence>,
    staging_pool: BTreeMap<LpId, Vec<SymbolSentence>>,
    scheduled_promotions: BTreeMap<String, u64>,
    seen_ticket_ids: BTreeSet<String>,
    promoted_sentence_ids: BTreeSet<String>,
    rev: SessionRev,
    rpc_seq: u64,
    active: Option<ActiveSimPrompt>,
    active_seconds_total: u64,
    stages: OracleStageSnapshot,
    next_draft_seq: u64,
}

impl CorpusSimBackend {
    /// Builds a `CorpusSimBackend` from a `SymbolFixture`.
    ///
    /// - Sentences with `is_holdout_transfer == true` are segregated on `HoldoutWall`
    ///   and excluded from both the live `CorpusSnapshot` and `PromptCatalog`.
    /// - Sentences with `initially_approved == true` (and non-holdout) are promoted into
    ///   the initial `CorpusSnapshot` through the real staging -> approval -> promotion flow.
    /// - Sentences with `initially_approved == false` (and non-holdout) wait in the
    ///   simulated async generator pool and are promoted via the real `CorpusService`
    ///   lifecycle after `config.ticket_latency_secs` in [`SimMode::CorpusGrowth`].
    pub fn from_symbol_fixture(
        fixture: SymbolFixture,
        mode: SimMode,
        config: CorpusSimConfig,
    ) -> Result<Self> {
        let edition_str = format!(
            "unratified-sim-{}",
            fixture
                .name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                        c
                    } else {
                        '-'
                    }
                })
                .collect::<String>()
        );
        let contract_edition = ContractEditionId::new(&edition_str)
            .map_err(|e| anyhow!("invalid fixture edition `{edition_str}`: {e}"))?;
        let corpus_edition = EditionId::new(&edition_str);

        let mut lp_map = BTreeMap::new();
        let mut stages = OracleStageSnapshot::default();
        for item in &fixture.lps {
            lp_map.insert(item.id.clone(), item.clone());
            stage_mut(&mut stages, item.kind).total_lps += 1;
        }

        let mut holdout_entries = Vec::new();
        let mut prompt_specs = Vec::new();
        let mut sentence_map = BTreeMap::new();
        let mut staging_pool: BTreeMap<LpId, Vec<SymbolSentence>> = BTreeMap::new();
        let mut initial_sentences = Vec::new();
        let mut promoted_sentence_ids = BTreeSet::new();

        for sentence in &fixture.sentences {
            if sentence.is_holdout_transfer {
                let surface = render_symbolic_surface(sentence, &lp_map, "HOLDOUT");
                let target_lps: BTreeSet<CorpusLpId> = std::iter::once(&sentence.anchor_lp)
                    .chain(sentence.slot_lps.iter())
                    .map(|lp| CorpusLpId::new(&lp.0))
                    .collect();
                holdout_entries.push(HoldoutEntry::new(
                    SentenceId::new(&sentence.id),
                    corpus_edition.clone(),
                    surface,
                    target_lps,
                ));
                continue;
            }
            if sentence.slot_lps.is_empty() {
                continue;
            }
            sentence_map.insert(sentence.id.clone(), sentence.clone());
            prompt_specs.push(sentence_to_prompt_spec(sentence, &lp_map)?);
            if sentence.initially_approved {
                initial_sentences.push(sentence.clone());
                promoted_sentence_ids.insert(sentence.id.clone());
            } else {
                staging_pool
                    .entry(sentence.anchor_lp.clone())
                    .or_default()
                    .push(sentence.clone());
            }
        }

        let holdout_wall = HoldoutWall::from_entries(holdout_entries);
        let mut service = CorpusService::bootstrap_empty(
            corpus_edition.clone(),
            SnapshotPolicy::AllowSymbolicFixtures,
            holdout_wall,
        )
        .context("failed to initialize corpus service for simulation")?;

        let mut next_draft_seq = 0u64;
        for sentence in &initial_sentences {
            next_draft_seq += 1;
            let draft = sentence_to_draft(
                sentence,
                &corpus_edition,
                &lp_map,
                format!("sim-init-draft-{next_draft_seq}"),
                None,
            );
            let did = service
                .submit_draft(draft)
                .context("failed to submit initial approved sim draft")?;
            service
                .approve_draft(&did, SIM_REVIEWER_ID, ReviewChecklist::all_passed())
                .context("failed to approve initial approved sim draft")?;
        }
        if !initial_sentences.is_empty() {
            service
                .promote_staged()
                .context("failed to promote initial approved sim snapshot")?;
        }
        // In FrozenOffline mode with 0 approved sentences, ProductionServe reports
        // MisconfiguredZeroContent cleanly instead of fabricating runtime tickets.
        if mode == SimMode::FrozenOffline {
            service.set_deployment_mode(DeploymentMode::ProductionServe);
        } else {
            service.set_deployment_mode(DeploymentMode::BootstrapGrowth);
        }

        let catalog_anchors: BTreeSet<&str> = prompt_specs
            .iter()
            .map(|spec| spec.anchor_lp.as_str())
            .collect();
        let extra_lps: BTreeSet<String> = fixture
            .lps
            .iter()
            .filter(|item| !catalog_anchors.contains(item.id.0.as_str()))
            .map(|item| item.id.0.clone())
            .collect();

        let shared_service = Arc::new(Mutex::new(service));
        let selector = Arc::new(CorpusServiceSelector::from_shared(Arc::clone(
            &shared_service,
        )));
        let engine = CoreSessionEngine::new(
            PromptCatalog {
                prompts: prompt_specs,
            },
            EditionRef {
                edition: contract_edition,
                digest: None,
            },
            Seed(config.seed),
        )
        .map_err(|e| anyhow!("failed to build CoreSessionEngine: {e}"))?
        .with_live_corpus(selector)
        .with_live_corpus_extra_lps(extra_lps)
        .with_live_corpus_co_targets(config.enable_co_targets);

        let clock = SharedVirtualClock::new(0);
        let store = RedbEventStore::in_memory().context("failed to open in-memory redb store")?;
        let dispatcher = RpcDispatcher::new(store, engine, clock.clone());

        Ok(Self {
            fixture,
            mode,
            config,
            now_secs: 0,
            clock,
            dispatcher,
            auth: AuthContext::new(SIM_PROFILE_ID),
            corpus_service: shared_service,
            lp_map,
            sentence_map,
            staging_pool,
            scheduled_promotions: BTreeMap::new(),
            seen_ticket_ids: BTreeSet::new(),
            promoted_sentence_ids,
            rev: SessionRev(0),
            rpc_seq: 0,
            active: None,
            active_seconds_total: 0,
            stages,
            next_draft_seq,
        })
    }

    /// Returns a handle to the live shared [`CorpusService`].
    pub fn corpus_service(&self) -> &Arc<Mutex<CorpusService>> {
        &self.corpus_service
    }

    /// Returns the current immutable snapshot version of the live [`CorpusService`].
    pub fn corpus_snapshot_version(&self) -> u64 {
        self.corpus_service
            .lock()
            .map(|g| g.snapshot().version())
            .unwrap_or(0)
    }

    /// Returns a cloned snapshot of all currently open generation tickets.
    pub fn open_tickets(&self) -> Vec<GenerationTicket> {
        self.corpus_service
            .lock()
            .map(|g| {
                g.ticket_queue()
                    .open_tickets()
                    .into_iter()
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Returns the fixture name.
    pub fn fixture_name(&self) -> &str {
        &self.fixture.name
    }

    /// Promotes any scheduled tickets whose virtual-clock latency has elapsed through
    /// the real `CorpusService::submit_draft -> approve_draft -> promote_staged` lifecycle.
    pub fn promote_ready_tickets(&mut self) -> usize {
        if self.mode != SimMode::CorpusGrowth {
            return 0;
        }
        let ready_ids: Vec<String> = self
            .scheduled_promotions
            .iter()
            .filter(|(_, ready_at)| **ready_at <= self.now_secs)
            .map(|(tid, _)| tid.clone())
            .collect();
        if ready_ids.is_empty() {
            return 0;
        }

        let Ok(mut service) = self.corpus_service.lock() else {
            return 0;
        };
        let edition = service.snapshot().edition().clone();
        let mut submitted_any = false;
        let mut fulfilled_ids = Vec::new();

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
            let candidate_opt = self.staging_pool.get(&anchor).and_then(|pool| {
                pool.iter()
                    .find(|s| {
                        !self.promoted_sentence_ids.contains(&s.id)
                            && sentence_matches_co_targets(s, &ticket.need.co_target_lps)
                    })
                    .or_else(|| {
                        pool.iter()
                            .find(|s| !self.promoted_sentence_ids.contains(&s.id))
                    })
                    .cloned()
            });
            let Some(sentence) = candidate_opt else {
                // Keep pending until externally fulfilled (e.g. via `kg corpus fulfill`).
                continue;
            };
            self.next_draft_seq += 1;
            let draft = sentence_to_draft(
                &sentence,
                &edition,
                &self.lp_map,
                format!("sim-growth-draft-{}", self.next_draft_seq),
                Some(tid.clone()),
            );
            if let Ok(did) = service.submit_draft(draft) {
                if service
                    .approve_draft(&did, SIM_REVIEWER_ID, ReviewChecklist::all_passed())
                    .is_ok()
                {
                    submitted_any = true;
                    fulfilled_ids.push((raw_tid, sentence.id.clone()));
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
                for (raw_tid, sid) in fulfilled_ids {
                    if promoted_set.contains(sid.as_str()) {
                        self.promoted_sentence_ids.insert(sid);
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

    fn latest_assigned_prompt_id(&self) -> Option<String> {
        let events = self
            .dispatcher
            .store()
            .read_events(SIM_PROFILE_ID, 0)
            .ok()?;
        events.iter().rev().find_map(|ev| match &ev.payload {
            LearnerEventPayload::PromptAssigned {
                session_id,
                prompt_id,
                ..
            } if session_id == SIM_SESSION_ID => Some(prompt_id.clone()),
            _ => None,
        })
    }

    fn record_ticket_from_view(&mut self, view: &Value) {
        let Some(tid) = view.get("corpus_ticket_id").and_then(Value::as_str) else {
            return;
        };
        let created = view
            .get("corpus_ticket_created")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if created && self.seen_ticket_ids.insert(tid.to_owned()) {
            self.stages.corpus_tickets_enqueued += 1;
            if self.mode == SimMode::CorpusGrowth {
                let ready_at = self
                    .now_secs
                    .saturating_add(self.config.ticket_latency_secs);
                self.scheduled_promotions
                    .entry(tid.to_owned())
                    .or_insert(ready_at);
            }
        }
    }

    fn lp_evidence_counts(&self) -> BTreeMap<String, (u64, u64, u64, u64, u64)> {
        let mut out = BTreeMap::new();
        let Ok(events) = self.dispatcher.store().read_events(SIM_PROFILE_ID, 0) else {
            return out;
        };
        for ev in events {
            let evidence = match ev.payload {
                LearnerEventPayload::AttemptApplied { evidence, .. }
                | LearnerEventPayload::AttemptSubmitted { evidence, .. }
                | LearnerEventPayload::PromptGivenUp { evidence, .. }
                | LearnerEventPayload::FeedbackSubmitted { evidence, .. } => evidence,
                _ => continue,
            };
            for rec in evidence {
                let entry = out.entry(rec.lp_id).or_insert((0, 0, 0, 0, 0));
                match rec.kind {
                    kg_store::EvidenceKind::UnaidedCorrect => entry.0 += 1,
                    kg_store::EvidenceKind::UnaidedError => entry.1 += 1,
                    kg_store::EvidenceKind::AssistedOrHint => entry.2 += 1,
                    kg_store::EvidenceKind::AbstainUnseenAlt => entry.3 += 1,
                    kg_store::EvidenceKind::ExposedOnly | kg_store::EvidenceKind::Unobserved => {
                        entry.4 += 1;
                    }
                }
            }
        }
        out
    }

    fn refresh_stage_counts(&mut self) {
        let counts = self.lp_evidence_counts();
        let req = self.config.required_unaided_correct_for_durable.max(1);
        self.stages.grammar.reached_lps = 0;
        self.stages.vocab.reached_lps = 0;
        self.stages.tail.reached_lps = 0;
        self.stages.grammar.durable_lps = 0;
        self.stages.vocab.durable_lps = 0;
        self.stages.tail.durable_lps = 0;
        self.stages.grammar.first_attempt_ok = 0;
        self.stages.vocab.first_attempt_ok = 0;
        self.stages.tail.first_attempt_ok = 0;
        self.stages.grammar.first_attempt_err = 0;
        self.stages.vocab.first_attempt_err = 0;
        self.stages.tail.first_attempt_err = 0;
        self.stages.grammar.assisted = 0;
        self.stages.vocab.assisted = 0;
        self.stages.tail.assisted = 0;
        self.stages.grammar.abstain_unseen_alt = 0;
        self.stages.vocab.abstain_unseen_alt = 0;
        self.stages.tail.abstain_unseen_alt = 0;

        for item in &self.fixture.lps {
            let sc = stage_mut(&mut self.stages, item.kind);
            if let Some(&(ok, err, assisted, abstain, _)) = counts.get(&item.id.0) {
                sc.reached_lps += 1;
                if ok >= req {
                    sc.durable_lps += 1;
                }
                sc.first_attempt_ok += ok;
                sc.first_attempt_err += err;
                sc.assisted += assisted;
                sc.abstain_unseen_alt += abstain;
            }
        }
    }

    fn all_lps_durable(&self) -> bool {
        let counts = self.lp_evidence_counts();
        let req = self.config.required_unaided_correct_for_durable.max(1);
        !self.fixture.lps.is_empty()
            && self
                .fixture
                .lps
                .iter()
                .all(|lp| counts.get(&lp.id.0).is_some_and(|c| c.0 >= req))
    }

    fn build_blind_prompt(&self, active: &ActiveSimPrompt) -> BlindPromptView {
        let sentence = self.sentence_map.get(&active.prompt_id);
        let slots: Vec<SlotCue> = match sentence {
            Some(sent) => sent
                .slot_lps
                .iter()
                .enumerate()
                .map(|(idx, lp_id)| SlotCue {
                    slot_index: idx,
                    cue_symbol: self
                        .lp_map
                        .get(lp_id)
                        .map(|l| l.cue_symbol.clone())
                        .unwrap_or_else(|| format!("cue:{}", lp_id.0)),
                    filled_text: active.filled_by_slot.get(idx).cloned().flatten(),
                    required_register: sent.required_register.clone(),
                })
                .collect(),
            None => Vec::new(),
        };
        let is_intro = sentence.is_some_and(|s| s.is_intro);
        let intro_examples = if is_intro {
            match sentence {
                Some(sent) => sent
                    .slot_lps
                    .iter()
                    .filter_map(|lp_id| {
                        self.lp_map
                            .get(lp_id)
                            .map(|l| (l.cue_symbol.clone(), l.canonical_input.clone()))
                    })
                    .collect(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        BlindPromptView {
            prompt_id: active.turn_id.clone(),
            context_signature: sentence
                .map(|s| s.context_signature.clone())
                .unwrap_or_else(|| "ctx:sim".to_owned()),
            is_intro,
            intro_examples,
            slots,
            required_register: sentence.and_then(|s| s.required_register.clone()),
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        }
    }

    fn sync_placed_fragments(active: &mut ActiveSimPrompt, view: &Value) {
        if let Some(placed) = view.get("placed_fragments").and_then(Value::as_array) {
            for (idx, val) in placed.iter().enumerate() {
                if let Some(text) = val.as_str() {
                    if idx < active.filled_by_slot.len() {
                        active.filled_by_slot[idx] = Some(text.to_owned());
                    }
                }
            }
        }
    }

    fn view_to_feedback(&self, active: &ActiveSimPrompt, view: &Value) -> BlindFeedbackView {
        let completed = view
            .get("completed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let accepted = view
            .get("accepted")
            .and_then(Value::as_bool)
            .unwrap_or(completed);
        let duplicate_noop = view
            .get("duplicate_noop")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let feedback_code = view
            .get("feedback_code")
            .and_then(Value::as_str)
            .unwrap_or("");
        let filled_slots: Vec<(usize, String)> = active
            .filled_by_slot
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|t| (i, t.clone())))
            .collect();
        let evidence_recorded = view
            .get("recorded_evidence")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.get("kind").and_then(Value::as_str))
                    .filter_map(parse_evidence_kind)
                    .collect()
            })
            .unwrap_or_default();
        let repair_reveal = if view
            .get("given_up")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            self.sentence_map
                .get(&active.prompt_id)
                .map(|sent| {
                    sent.slot_lps
                        .iter()
                        .filter_map(|lp_id| {
                            self.lp_map
                                .get(lp_id)
                                .map(|l| (l.cue_symbol.clone(), l.canonical_input.clone()))
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        BlindFeedbackView {
            prompt_id: active.turn_id.clone(),
            filled_slots,
            completed,
            accepted_this_turn: accepted,
            duplicate_noop,
            lone_fragment_rejected: feedback_code == "REJECT_LONE_FRAGMENT",
            register_mismatch: feedback_code == "REJECT_REGISTER_MISMATCH",
            hint_reveal: None,
            repair_reveal,
            evidence_recorded,
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        }
    }
}

impl SimBackend for CorpusSimBackend {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        self.promote_ready_tickets();

        if self.config.complete_when_all_durable
            && self.all_lps_durable()
            && self.scheduled_promotions.is_empty()
        {
            return Ok((
                self.rev,
                SessionNextResult::SessionComplete {
                    reason: "all_corpus_fixture_lps_durable".to_owned(),
                },
            ));
        }

        let (result, replayed) = self.call_rpc(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
                "mode": "practice",
            }),
            expected_rev,
            req_id,
        )?;
        let new_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = new_rev;

        if !replayed {
            self.record_ticket_from_view(&result);
        }

        let status = result.get("status").and_then(Value::as_str);
        if status == Some("misconfigured_zero_content") {
            return Err(RpcError::MisconfiguredEmptyCorpus(
                "live corpus snapshot contains zero approved content".to_owned(),
            ));
        }
        if result.get("prompt").is_none_or(Value::is_null) {
            self.active = None;
            if !replayed {
                self.stages.idle_cues += 1;
            }
            return Ok((
                new_rev,
                SessionNextResult::IdleNoContent {
                    reason: "waiting_on_async_corpus_ticket".to_owned(),
                    suggested_fallback: "advance_clock_or_fulfill_ticket".to_owned(),
                },
            ));
        }

        let turn_id = result["prompt"]["turn_id"]
            .as_str()
            .unwrap_or("turn_0")
            .to_owned();
        let fallback_active = result
            .get("corpus_fallback_active")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if fallback_active && !replayed {
            self.stages.corpus_fallback_serves += 1;
            self.stages.good_stopping_cues += 1;
        }
        let prompt_id = self.latest_assigned_prompt_id().unwrap_or_default();
        let slot_len = self
            .sentence_map
            .get(&prompt_id)
            .map(|s| s.slot_lps.len())
            .unwrap_or(0);
        let active = ActiveSimPrompt {
            turn_id,
            prompt_id,
            corpus_fallback_active: fallback_active,
            filled_by_slot: vec![None; slot_len],
            good_stopping_point: fallback_active,
        };
        let blind = self.build_blind_prompt(&active);
        self.active = Some(active);
        self.active_seconds_total = self.active_seconds_total.saturating_add(5);
        self.refresh_stage_counts();
        Ok((new_rev, SessionNextResult::Prompt(blind)))
    }

    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let (result, replayed) = self.call_rpc(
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
        let new_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = new_rev;
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_owned()))?;
        Self::sync_placed_fragments(active, &result);
        let snapshot_active = active.clone();
        let fb = self.view_to_feedback(&snapshot_active, &result);
        if !replayed {
            if fb.duplicate_noop {
                self.stages.duplicate_slot_noops += 1;
            }
            if fb.register_mismatch {
                self.stages.register_mismatches += 1;
            }
            if fb.lone_fragment_rejected {
                self.stages.lone_fragment_rejects += 1;
            }
        }
        self.refresh_stage_counts();
        Ok((new_rev, fb))
    }

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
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
        let new_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = new_rev;
        let snapshot_active = self.active.clone().unwrap_or(ActiveSimPrompt {
            turn_id: result
                .get("turn_id")
                .and_then(Value::as_str)
                .unwrap_or("turn_0")
                .to_owned(),
            prompt_id: String::new(),
            corpus_fallback_active: false,
            filled_by_slot: Vec::new(),
            good_stopping_point: false,
        });
        let mut updated = snapshot_active;
        Self::sync_placed_fragments(&mut updated, &result);
        let fb = self.view_to_feedback(&updated, &result);
        if fb.completed {
            self.active = None;
        } else {
            self.active = Some(updated);
        }
        if !replayed {
            if fb.duplicate_noop {
                self.stages.duplicate_slot_noops += 1;
            }
            if fb.register_mismatch {
                self.stages.register_mismatches += 1;
            }
            if fb.lone_fragment_rejected {
                self.stages.lone_fragment_rejects += 1;
            }
        }
        self.refresh_stage_counts();
        Ok((new_rev, fb))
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
        let new_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = new_rev;
        let snapshot_active = self
            .active
            .clone()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_owned()))?;
        let fb = self.view_to_feedback(&snapshot_active, &result);
        self.refresh_stage_counts();
        Ok((new_rev, fb))
    }

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let (result, _) = self.call_rpc(
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": req_id.0,
                "session_rev": expected_rev.0,
                "session_id": SIM_SESSION_ID,
            }),
            expected_rev,
            req_id,
        )?;
        let new_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = new_rev;
        let snapshot_active = self.active.take().unwrap_or(ActiveSimPrompt {
            turn_id: result
                .get("turn_id")
                .and_then(Value::as_str)
                .unwrap_or("turn_0")
                .to_owned(),
            prompt_id: String::new(),
            corpus_fallback_active: false,
            filled_by_slot: Vec::new(),
            good_stopping_point: false,
        });
        let fb = self.view_to_feedback(&snapshot_active, &result);
        self.refresh_stage_counts();
        Ok((new_rev, fb))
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
        let cur_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = cur_rev;
        if let Some(ref active) = self.active {
            Ok((
                cur_rev,
                SessionNextResult::Prompt(self.build_blind_prompt(active)),
            ))
        } else {
            Ok((
                cur_rev,
                SessionNextResult::IdleNoContent {
                    reason: "no_active_prompt".to_owned(),
                    suggested_fallback: "call_session_next".to_owned(),
                },
            ))
        }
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
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_owned()))?;
        let kind_str = match kind {
            FeedbackKind::ChallengeUnseenAlt => "unseen_alt_challenge",
            FeedbackKind::ReportUnclearPrompt => "unclear_prompt",
        };
        let (result, _) = self.call_rpc(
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
        let new_rev = SessionRev(
            result
                .get("session_rev")
                .and_then(Value::as_u64)
                .unwrap_or(self.rev.0),
        );
        self.rev = new_rev;
        let abstained = result
            .get("abstained")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let snapshot_active = if abstained {
            self.active.take()
        } else {
            self.active.clone()
        }
        .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_owned()))?;
        let fb = self.view_to_feedback(&snapshot_active, &result);
        self.refresh_stage_counts();
        Ok((new_rev, fb))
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
            .ok_or_else(|| RpcError::InvalidRequest("profile summary failed".to_owned()))?;
        let counts = self.lp_evidence_counts();
        let req = self.config.required_unaided_correct_for_durable.max(1);
        let durable = counts.values().filter(|c| c.0 >= req).count();
        let pending_reviews = result["scheduler"]["due_lp_count"].as_u64().unwrap_or(0) as usize;
        Ok(ProfileSummaryView {
            completed_durable_count: durable,
            introduced_count: counts.len(),
            pending_reviews,
            projected_debt_minutes: 0.0,
            active_seconds_total: self.active_seconds_total,
            new_intros_paused_for_debt: false,
            level_display: (durable as u32) + 1,
        })
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        if new_now_secs < self.now_secs {
            return Err(RpcError::InvalidRequest(
                "virtual clock cannot move backwards".to_owned(),
            ));
        }
        self.now_secs = new_now_secs;
        let ms = i64::try_from(new_now_secs)
            .unwrap_or(i64::MAX / 1_000)
            .saturating_mul(1_000);
        self.clock.set_ms(ms);
        self.promote_ready_tickets();
        Ok(())
    }
}

impl PrivilegedOracle for CorpusSimBackend {
    fn oracle_snapshot(&self) -> OracleSnapshot {
        let counts = self.lp_evidence_counts();
        let req = self.config.required_unaided_correct_for_durable.max(1);
        let all_lp_ids: Vec<LpId> = self.fixture.lps.iter().map(|l| l.id.clone()).collect();
        let lp_kinds: Vec<(LpId, LpKind)> = self
            .fixture
            .lps
            .iter()
            .map(|l| (l.id.clone(), l.kind))
            .collect();
        let introduced_lps: Vec<LpId> = self
            .fixture
            .lps
            .iter()
            .filter(|l| counts.contains_key(&l.id.0))
            .map(|l| l.id.clone())
            .collect();
        let durable_lps: Vec<LpId> = self
            .fixture
            .lps
            .iter()
            .filter(|l| counts.get(&l.id.0).is_some_and(|c| c.0 >= req))
            .map(|l| l.id.clone())
            .collect();
        let prereq_bundles = self
            .fixture
            .lps
            .iter()
            .map(|l| (l.id.clone(), l.prereqs.clone()))
            .collect();
        let active_optimal_inputs = self
            .active
            .as_ref()
            .and_then(|a| self.sentence_map.get(&a.prompt_id))
            .map(|sent| {
                sent.slot_lps
                    .iter()
                    .filter_map(|lp_id| self.lp_map.get(lp_id).map(|l| l.canonical_input.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let pending_ticket_count = self.open_tickets().len();
        let next_ready_secs = self.scheduled_promotions.values().copied().min();

        OracleSnapshot {
            total_lps: self.fixture.lps.len(),
            all_lp_ids,
            lp_kinds,
            introduced_lps,
            durable_lps,
            prereq_bundles,
            active_optimal_inputs,
            pending_ticket_count,
            next_ready_secs,
            stage_snapshot: self.stages.clone(),
        }
    }

    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis> {
        let mut blockers = Vec::new();
        for item in &self.fixture.lps {
            let has_approved = self
                .sentence_map
                .values()
                .any(|s| s.anchor_lp == item.id && self.promoted_sentence_ids.contains(&s.id));
            if !has_approved {
                blockers.push(BlockerDiagnosis {
                    lp_id: item.id.clone(),
                    reason: "no_approved_corpus_sentence".to_owned(),
                    related_lps: Vec::new(),
                });
            }
        }
        blockers
    }

    fn bounded_review_progress(&self) -> usize {
        let counts = self.lp_evidence_counts();
        let req = self.config.required_unaided_correct_for_durable.max(1);
        self.fixture
            .lps
            .iter()
            .map(|lp| {
                counts
                    .get(&lp.id.0)
                    .map_or(0, |c| usize::try_from(c.0.min(req)).unwrap_or(usize::MAX))
            })
            .fold(0usize, usize::saturating_add)
    }
}

fn stage_mut(stages: &mut OracleStageSnapshot, kind: LpKind) -> &mut StageCounts {
    match kind {
        LpKind::Grammar => &mut stages.grammar,
        LpKind::Vocab => &mut stages.vocab,
        LpKind::Tail => &mut stages.tail,
    }
}

fn parse_register(raw: Option<&str>) -> Option<RegisterFormality> {
    match raw? {
        "casual" | "plain" => Some(RegisterFormality::Casual),
        "polite" => Some(RegisterFormality::Polite),
        "formal" => Some(RegisterFormality::Formal),
        "written" => Some(RegisterFormality::Written),
        "kenjougo" => Some(RegisterFormality::Kenjougo),
        "sonkeigo" => Some(RegisterFormality::Sonkeigo),
        _ => None,
    }
}

fn parse_evidence_kind(raw: &str) -> Option<EvidenceKind> {
    match raw {
        "unaided_correct" => Some(EvidenceKind::UnaidedCorrect),
        "unaided_error" => Some(EvidenceKind::UnaidedError),
        "assisted_or_hint" => Some(EvidenceKind::AssistedOrHint),
        "exposed_only" => Some(EvidenceKind::ExposedOnly),
        "unobserved" => Some(EvidenceKind::Unobserved),
        "abstain_unseen_alt" => Some(EvidenceKind::AbstainUnseenAlt),
        _ => None,
    }
}

fn render_symbolic_surface(
    sentence: &SymbolSentence,
    lp_map: &BTreeMap<LpId, SymbolLp>,
    prefix: &str,
) -> String {
    let tokens: Vec<String> = sentence
        .slot_lps
        .iter()
        .map(|lp_id| {
            let tok = lp_map
                .get(lp_id)
                .map(|l| l.canonical_input.as_str())
                .unwrap_or(lp_id.0.as_str());
            format!("[{prefix}:{tok}]")
        })
        .collect();
    if tokens.is_empty() {
        format!("[{prefix}:{}]", sentence.id)
    } else {
        format!("{} [ID:{}]", tokens.join(" "), sentence.id)
    }
}

fn sentence_to_prompt_spec(
    sentence: &SymbolSentence,
    lp_map: &BTreeMap<LpId, SymbolLp>,
) -> Result<PromptSpec> {
    let prompt_id = PromptId::new(&sentence.id)
        .map_err(|e| anyhow!("invalid sentence id `{}`: {e}", sentence.id))?;
    let anchor_lp = ContractLpId::new(&sentence.anchor_lp.0)
        .map_err(|e| anyhow!("invalid anchor lp `{}`: {e}", sentence.anchor_lp.0))?;
    let required_register = parse_register(sentence.required_register.as_deref());

    let mut slots = Vec::with_capacity(sentence.slot_lps.len());
    for (idx, lp_id) in sentence.slot_lps.iter().enumerate() {
        let lp_meta = lp_map.get(lp_id);
        let canonical = lp_meta
            .map(|l| l.canonical_input.clone())
            .unwrap_or_else(|| format!("tok_{}", lp_id.0));
        let cue = lp_meta
            .map(|l| l.cue_symbol.clone())
            .unwrap_or_else(|| format!("cue:{}", lp_id.0));
        let probed = ContractLpId::new(&lp_id.0)
            .map_err(|e| anyhow!("invalid slot lp `{}`: {e}", lp_id.0))?;
        let mut variants = vec![SlotVariant {
            accepted_token: canonical.clone(),
            display_token: canonical,
            register: required_register,
            probed_lps: vec![probed.clone()],
        }];
        if let Some(alt) = lp_meta.and_then(|l| l.alternate_input.clone()) {
            let alt_reg = match required_register {
                Some(RegisterFormality::Polite) => Some(RegisterFormality::Casual),
                Some(RegisterFormality::Casual) => Some(RegisterFormality::Polite),
                _ => None,
            };
            variants.push(SlotVariant {
                accepted_token: alt.clone(),
                display_token: alt,
                register: alt_reg,
                probed_lps: vec![probed],
            });
        }
        slots.push(CoreSlotSpec {
            slot_id: format!("slot_{idx}"),
            label: cue.clone(),
            hint_cues: vec![cue],
            variants,
        });
    }

    Ok(PromptSpec {
        prompt_id,
        fixture_kind: FixtureKind::SymbolicFixture,
        rubric_points_eligible: false,
        band: JlptBand::Unbanded,
        anchor_lp,
        prompt_token: sentence.context_signature.clone(),
        required_register,
        slots,
    })
}

fn sentence_to_draft(
    sentence: &SymbolSentence,
    edition: &EditionId,
    lp_map: &BTreeMap<LpId, SymbolLp>,
    draft_id: String,
    ticket_id: Option<TicketId>,
) -> DraftCandidate {
    let surface = render_symbolic_surface(sentence, lp_map, "SYM");
    let mut anchor_lps = BTreeSet::new();
    anchor_lps.insert(CorpusLpId::new(&sentence.anchor_lp.0));

    let mut seen = BTreeSet::new();
    let mut lp_bindings = Vec::new();
    for lp_id in &sentence.slot_lps {
        if !seen.insert(lp_id.0.clone()) {
            continue;
        }
        let tok = lp_map
            .get(lp_id)
            .map(|l| l.canonical_input.as_str())
            .unwrap_or(lp_id.0.as_str());
        let needle = format!("[SYM:{tok}]");
        let start = surface.find(&needle).unwrap_or(0);
        let end = (start + needle.len()).min(surface.len()).max(start + 1);
        let role = if lp_id == &sentence.anchor_lp {
            SpanRole::AnchorPrimary
        } else {
            SpanRole::RequiredSupport
        };
        lp_bindings.push(LpSpanBinding {
            lp_id: CorpusLpId::new(&lp_id.0),
            spans: vec![TextSpan::new(start, end, role)],
            required: true,
        });
    }
    if !seen.contains(&sentence.anchor_lp.0) {
        lp_bindings.push(LpSpanBinding {
            lp_id: CorpusLpId::new(&sentence.anchor_lp.0),
            spans: vec![TextSpan::new(0, surface.len(), SpanRole::AnchorPrimary)],
            required: true,
        });
    }

    let formality = parse_register(sentence.required_register.as_deref())
        .map(Formality::from)
        .unwrap_or(Formality::Polite);

    DraftCandidate {
        draft_id: DraftId::new(draft_id),
        ticket_id,
        sentence_id: SentenceId::new(&sentence.id),
        edition: edition.clone(),
        pool: PoolKind::LiveTraining,
        surface,
        anchor_lps,
        lp_bindings,
        formality,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::SymbolicFixture {
            author_id: SIM_AUTHOR_ID.to_owned(),
        },
        rights: DataRightsTag::SymbolicFixtureOnly,
    }
}

fn sentence_matches_co_targets(
    sentence: &SymbolSentence,
    co_targets: &BTreeSet<CorpusLpId>,
) -> bool {
    co_targets.iter().all(|lp| {
        sentence.anchor_lp.0 == lp.as_str() || sentence.slot_lps.iter().any(|s| s.0 == lp.as_str())
    })
}
