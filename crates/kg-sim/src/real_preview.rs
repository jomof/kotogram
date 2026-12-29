//! Real preview-engine backend for `kg-sim`.
//!
//! Wires `kg_cli::preview::PreviewEngine` (`kg-input` romaji keystroke stream ->
//! `kg-grade` lattice grader -> `kg-schedule` FSRS-7 `EvidenceIngestor` ->
//! `kg-store` `RedbEventStore`) behind `SimBackend` + segregated `PrivilegedOracle`
//! with a deterministic injected virtual clock and deterministic request UUIDs
//! (zero wall-clock reads, zero `Uuid::new_v4()` OS entropy).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result};
use kg_cli::preview::{
    load_and_validate_pack, parse_and_validate_pack_bytes, DealMode, LoadedPack,
    PreviewAttemptOracle, PreviewClock, PreviewEngine, PreviewItem, PreviewStageSnapshot,
};
use kg_grade::{Realization, RegisterPolicy, SessionStatus, SlotId, TurnOutcome};
use kg_schedule::EvidenceKind as ScheduleEvidenceKind;
use kg_store::{EventStore, RedbEventStore};
use serde::Serialize;
use uuid::Uuid;

use crate::blind_learner::BlindLearnerParams;
use crate::blind_preview::run_blind_preview_learner;
use crate::clock::{AttendanceRegime, SECONDS_PER_DAY};
use crate::privileged::{run_privileged_coverage, PrivilegedConfig};
use crate::protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, FeedbackKind, LpId, LpKind,
    OracleSnapshot, OracleStageSnapshot, PreviewDealMode, PreviewFeedbackSurface,
    PreviewPromptSurface, PrivilegedOracle, ProfileSummaryView, RequestId, RpcError,
    SessionNextResult, SessionRev, SimBackend, SimMode, StageCounts,
};
use crate::rng::DetRng;
use crate::romaji::{feed_keystroke_stream, is_kana_or_punct, kana_to_romaji};
use crate::telemetry::BlindBehaviorCounters;

/// Explicit epistemic disclaimer attached to every real dev-preview simulation report.
pub const PREVIEW_EPISTEMIC_DISCLAIMER: &str =
    "dev-preview pack simulation ONLY (rubric_points = 0): proves reachability, mechanics, \
     romaji input conversion, lattice grading, FSRS-7 scheduling, and zero-deadlock feasibility \
     on this pack; NOT empirical evidence of human learning or scheduler efficacy.";

/// Configuration for [`RealPreviewBackend`].
#[derive(Debug, Clone)]
pub struct RealPreviewConfig {
    /// Deterministic seed used for optional slot-order variation in privileged coverage.
    pub seed: u64,
    /// Minimum `unaided_correct_count` in FSRS-7 required to count a target LP as durable.
    pub required_unaided_correct_for_durable: u64,
    /// When `true`, `session_next` returns `SessionComplete` once all target LPs are durable
    /// and no review is currently due.
    pub complete_when_all_durable: bool,
    /// When `true`, `session_next` serves an ungraded optional practice item (flagged with
    /// `good_stopping_point: true, corpus_fallback_active: true`) when caught up instead of idle.
    pub serve_optional_when_caught_up: bool,
    /// When `true`, odd seeds deterministically permute single-slot submission order in the
    /// privileged oracle to exercise out-of-order incremental fills.
    pub vary_slot_order_by_seed: bool,
}

impl RealPreviewConfig {
    pub fn privileged(seed: u64) -> Self {
        Self {
            seed,
            required_unaided_correct_for_durable: 2,
            complete_when_all_durable: true,
            serve_optional_when_caught_up: false,
            vary_slot_order_by_seed: true,
        }
    }

    pub fn blind(seed: u64) -> Self {
        Self {
            seed,
            required_unaided_correct_for_durable: 2,
            complete_when_all_durable: false,
            serve_optional_when_caught_up: true,
            vary_slot_order_by_seed: false,
        }
    }
}

/// Fixed virtual-clock snapshot implementing [`PreviewClock`] without wall-clock access.
#[derive(Debug, Clone, Copy)]
struct FixedClockMs(i64);

impl PreviewClock for FixedClockMs {
    fn now_ms(&self) -> i64 {
        self.0
    }
}

#[derive(Debug, Clone)]
enum CachedReply {
    Next(SessionRev, SessionNextResult),
    Feedback(SessionRev, BlindFeedbackView),
}

#[derive(Debug, Clone)]
struct CacheEntry {
    fingerprint: String,
    reply: CachedReply,
}

/// Extra real-engine metrics not present on the legacy `OracleStageSnapshot`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RealPreviewMetrics {
    pub romaji_keystrokes: u64,
    pub direct_non_ascii_chars: u64,
    pub input_submissions: u64,
    pub optional_serves: u64,
    pub ordering_violations: u64,
    pub branch_conflicts: u64,
    pub contrast_near_misses: u64,
    pub unrecognized_inputs: u64,
    pub review_attempts: u64,
    pub review_clean_ok: u64,
    pub review_assisted: u64,
    pub review_given_up: u64,
    pub review_abstained: u64,
    pub persisted_events: usize,
}

/// Deterministic `SimBackend + PrivilegedOracle` backed by the real `PreviewEngine`.
pub struct RealPreviewBackend {
    engine: PreviewEngine,
    config: RealPreviewConfig,
    now_secs: u64,
    rev: SessionRev,
    idempotency_cache: BTreeMap<String, CacheEntry>,
    stages: OracleStageSnapshot,
    metrics: RealPreviewMetrics,
    target_lps: Vec<LpId>,
    lp_kinds: BTreeMap<LpId, LpKind>,
    active_attempt_id: Option<String>,
    active_is_optional: bool,
}

impl RealPreviewBackend {
    /// Opens a `kotogram-dev-preview/v1` pack from disk using an in-memory `RedbEventStore`.
    pub fn from_pack_path(path: &Path, config: RealPreviewConfig) -> Result<Self> {
        let loaded = load_and_validate_pack(path)?;
        let store = RedbEventStore::in_memory().context("failed to create in-memory redb store")?;
        Self::from_loaded_pack(loaded, Box::new(store), config)
    }

    /// Opens a `kotogram-dev-preview/v1` pack from disk using a file-backed `RedbEventStore`.
    ///
    /// `db_path` MUST be outside any Git repository (enforced by `RedbEventStore::open`).
    pub fn from_pack_path_with_db(
        path: &Path,
        db_path: &Path,
        config: RealPreviewConfig,
    ) -> Result<Self> {
        let loaded = load_and_validate_pack(path)?;
        let store = RedbEventStore::open(db_path)
            .with_context(|| format!("failed to open redb store at {}", db_path.display()))?;
        Self::from_loaded_pack(loaded, Box::new(store), config)
    }

    /// Opens a `kotogram-dev-preview/v1` pack from raw UTF-8 JSON bytes using an in-memory store.
    pub fn from_pack_bytes(bytes: &[u8], config: RealPreviewConfig) -> Result<Self> {
        let loaded = parse_and_validate_pack_bytes(bytes)?;
        let store = RedbEventStore::in_memory().context("failed to create in-memory redb store")?;
        Self::from_loaded_pack(loaded, Box::new(store), config)
    }

    /// Wraps a validated [`LoadedPack`] and caller-provided [`EventStore`].
    pub fn from_loaded_pack(
        loaded: LoadedPack,
        store: Box<dyn EventStore>,
        config: RealPreviewConfig,
    ) -> Result<Self> {
        let mut unique_lps = BTreeSet::new();
        for item in &loaded.pack.items {
            unique_lps.insert(LpId(item.target_lp.clone()));
        }
        let target_lps: Vec<LpId> = unique_lps.into_iter().collect();
        let mut lp_kinds = BTreeMap::new();
        let mut stages = OracleStageSnapshot::default();
        for lp in &target_lps {
            let kind = classify_lp_kind(&lp.0);
            lp_kinds.insert(lp.clone(), kind);
            stage_mut(&mut stages, kind).total_lps += 1;
        }

        let engine = PreviewEngine::open(loaded, Some(store))?;
        let mut backend = Self {
            engine,
            config,
            now_secs: 0,
            rev: SessionRev(0),
            idempotency_cache: BTreeMap::new(),
            stages,
            metrics: RealPreviewMetrics::default(),
            target_lps,
            lp_kinds,
            active_attempt_id: None,
            active_is_optional: false,
        };
        backend.refresh_coverage_counts();
        Ok(backend)
    }

    /// Returns the loaded pack metadata.
    pub fn loaded_pack(&self) -> &LoadedPack {
        self.engine.loaded()
    }

    /// Returns extra real-engine metrics (keystrokes, submissions, persisted event count).
    pub fn real_metrics(&self) -> Result<RealPreviewMetrics> {
        let mut m = self.metrics.clone();
        m.persisted_events = self.engine.persisted_event_count()?;
        Ok(m)
    }

    /// Returns read-only FSRS-7 record summaries (for privileged post-run reporting only).
    pub fn fsrs_summaries(&self) -> BTreeMap<String, FsrsRecordSummary> {
        self.engine
            .ingestor()
            .records()
            .iter()
            .map(|(lp, rec)| {
                (
                    lp.clone(),
                    FsrsRecordSummary {
                        review_count: rec.review_count,
                        unaided_correct_count: rec.unaided_correct_count,
                        unaided_error_count: rec.unaided_error_count,
                        last_interval_days: rec.last_interval_days,
                        last_s90_days: rec.last_s90_days,
                    },
                )
            })
            .collect()
    }

    fn clock(&self) -> FixedClockMs {
        let ms = i64::try_from(self.now_secs)
            .unwrap_or(i64::MAX / 1_000)
            .saturating_mul(1_000);
        FixedClockMs(ms)
    }

    fn check_idempotency_next(
        &mut self,
        req_id: &RequestId,
        fp: &str,
    ) -> Result<Option<(SessionRev, SessionNextResult)>, RpcError> {
        if let Some(entry) = self.idempotency_cache.get(&req_id.0) {
            if entry.fingerprint != fp {
                return Err(RpcError::IdempotencyConflict {
                    request_id: req_id.0.clone(),
                });
            }
            if let CachedReply::Next(r, res) = &entry.reply {
                self.stages.duplicate_req_replays += 1;
                return Ok(Some((*r, res.clone())));
            }
            return Err(RpcError::IdempotencyConflict {
                request_id: req_id.0.clone(),
            });
        }
        Ok(None)
    }

    fn check_idempotency_fb(
        &mut self,
        req_id: &RequestId,
        fp: &str,
    ) -> Result<Option<(SessionRev, BlindFeedbackView)>, RpcError> {
        if let Some(entry) = self.idempotency_cache.get(&req_id.0) {
            if entry.fingerprint != fp {
                return Err(RpcError::IdempotencyConflict {
                    request_id: req_id.0.clone(),
                });
            }
            if let CachedReply::Feedback(r, fb) = &entry.reply {
                self.stages.duplicate_req_replays += 1;
                return Ok(Some((*r, fb.clone())));
            }
            return Err(RpcError::IdempotencyConflict {
                request_id: req_id.0.clone(),
            });
        }
        Ok(None)
    }

    fn check_rev(&self, expected: SessionRev) -> Result<(), RpcError> {
        if expected != self.rev {
            return Err(RpcError::StaleSessionRev {
                expected,
                actual: self.rev,
            });
        }
        Ok(())
    }

    fn cache_next(
        &mut self,
        req_id: &RequestId,
        fp: String,
        res: SessionNextResult,
    ) -> (SessionRev, SessionNextResult) {
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Next(self.rev, res.clone()),
            },
        );
        (self.rev, res)
    }

    fn cache_fb(
        &mut self,
        req_id: &RequestId,
        fp: String,
        fb: BlindFeedbackView,
    ) -> (SessionRev, BlindFeedbackView) {
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Feedback(self.rev, fb.clone()),
            },
        );
        (self.rev, fb)
    }

    fn introduced_lps(&self) -> Vec<LpId> {
        let mut set = BTreeSet::new();
        for item in &self.engine.loaded().pack.items {
            if self.engine.introduced_items().contains(&item.id) {
                set.insert(LpId(item.target_lp.clone()));
            }
        }
        set.into_iter().collect()
    }

    /// Returns strictly bounded review progress across all target LPs:
    /// `sum_{lp in target_lps} min(unaided_correct_count(lp), required_unaided_correct_for_durable)`.
    ///
    /// Bounded above by `target_lps.len() * required_unaided_correct_for_durable`, so already-durable
    /// re-reviews or non-target auxiliary LPs cannot mask a stuck target LP.
    pub fn bounded_review_progress(&self) -> usize {
        let req = self.config.required_unaided_correct_for_durable.max(1);
        self.target_lps
            .iter()
            .map(|lp| {
                self.engine.ingestor().record(&lp.0).map_or(0, |rec| {
                    usize::try_from(rec.unaided_correct_count.min(req)).unwrap_or(usize::MAX)
                })
            })
            .fold(0usize, usize::saturating_add)
    }

    fn durable_lps(&self) -> Vec<LpId> {
        let req = self.config.required_unaided_correct_for_durable.max(1);
        self.target_lps
            .iter()
            .filter(|lp| {
                self.engine
                    .ingestor()
                    .record(&lp.0)
                    .is_some_and(|rec| rec.unaided_correct_count >= req)
            })
            .cloned()
            .collect()
    }

    fn refresh_coverage_counts(&mut self) {
        let intro: BTreeSet<LpId> = self.introduced_lps().into_iter().collect();
        let durable: BTreeSet<LpId> = self.durable_lps().into_iter().collect();
        self.stages.grammar.reached_lps = 0;
        self.stages.vocab.reached_lps = 0;
        self.stages.tail.reached_lps = 0;
        self.stages.grammar.durable_lps = 0;
        self.stages.vocab.durable_lps = 0;
        self.stages.tail.durable_lps = 0;
        for lp in &self.target_lps {
            let kind = self.lp_kinds.get(lp).copied().unwrap_or(LpKind::Grammar);
            let sc = stage_mut(&mut self.stages, kind);
            if intro.contains(lp) {
                sc.reached_lps += 1;
            }
            if durable.contains(lp) {
                sc.durable_lps += 1;
            }
        }
    }

    fn record_finalized_telemetry(&mut self, status: SessionStatus, item_idx: usize) {
        let Some(mode) = self.engine.last_finalized_mode() else {
            return;
        };
        if mode == DealMode::Optional {
            return;
        }
        let target_lp = self.engine.loaded().pack.items[item_idx].target_lp.clone();
        let entries: Vec<(String, ScheduleEvidenceKind)> =
            self.engine.last_finalized_evidence().to_vec();
        if mode == DealMode::Review {
            self.metrics.review_attempts += 1;
            match status {
                SessionStatus::GivenUp => self.metrics.review_given_up += 1,
                SessionStatus::Abstained => self.metrics.review_abstained += 1,
                SessionStatus::Completed => {
                    let target_clean = entries.iter().any(|(lp, k)| {
                        lp == &target_lp && *k == ScheduleEvidenceKind::UnaidedCorrect
                    });
                    if target_clean {
                        self.metrics.review_clean_ok += 1;
                    } else {
                        self.metrics.review_assisted += 1;
                    }
                }
                SessionStatus::InProgress => {}
            }
        }
        for (lp_str, kind) in entries {
            let lp = LpId(lp_str);
            let bucket = self
                .lp_kinds
                .get(&lp)
                .copied()
                .unwrap_or_else(|| classify_lp_kind(&lp.0));
            let sc = stage_mut(&mut self.stages, bucket);
            match (mode, kind) {
                (DealMode::Teach, ScheduleEvidenceKind::UnaidedCorrect) => sc.first_attempt_ok += 1,
                (DealMode::Teach, ScheduleEvidenceKind::UnaidedError) => sc.first_attempt_err += 1,
                (DealMode::Review, ScheduleEvidenceKind::UnaidedCorrect) => {
                    sc.unaided_delayed_transfer_ok += 1;
                }
                (DealMode::Review, ScheduleEvidenceKind::UnaidedError) => {
                    sc.unaided_delayed_transfer_err += 1;
                }
                (_, ScheduleEvidenceKind::AssistedOrHint) => sc.assisted += 1,
                (_, ScheduleEvidenceKind::AbstainUnseenAlt) => sc.abstain_unseen_alt += 1,
                (DealMode::Optional, _)
                | (_, ScheduleEvidenceKind::ExposedOnly | ScheduleEvidenceKind::Unobserved) => {}
            }
        }
        self.refresh_coverage_counts();
    }

    #[allow(clippy::too_many_arguments)]
    fn build_blind_prompt_view(
        &self,
        attempt_seq: u64,
        item_idx: usize,
        mode: DealMode,
        hint_shown: bool,
        view: kg_grade::LearnerView,
        teach_card: Option<(String, String)>,
        good_stopping_point: bool,
    ) -> BlindPromptView {
        let item = &self.engine.loaded().pack.items[item_idx];
        let (explanation, example) = match teach_card {
            Some((exp, ex)) => (Some(exp), Some(ex)),
            None => (None, None),
        };
        let support = if mode == DealMode::Review {
            Vec::new()
        } else {
            item.support.clone()
        };
        let hint_text = if hint_shown {
            Some(item.hint.clone())
        } else {
            None
        };
        let prompt_id = format!("attempt-{attempt_seq}");
        let context_signature = opaque_context_signature(&item.prompt);

        BlindPromptView {
            prompt_id,
            context_signature,
            is_intro: mode == DealMode::Teach,
            intro_examples: Vec::new(),
            // Real LearnerView intentionally hides unfilled slot counts and slot_ids (UX #17/#20).
            slots: Vec::new(),
            required_register: None,
            corpus_fallback_active: mode == DealMode::Optional,
            good_stopping_point,
            surface: Some(PreviewPromptSurface {
                mode: map_deal_mode(mode),
                prompt: item.prompt.clone(),
                explanation,
                example,
                support,
                placed_fragments: view.placed_fragments,
                more_needed: view.more_needed,
                hint_shown,
                hint_text,
            }),
        }
    }

    fn active_item_structural_blocker(&self, item_idx: usize) -> Option<BlockerDiagnosis> {
        let item = &self.engine.loaded().pack.items[item_idx];
        let lp = LpId(item.target_lp.clone());
        let oracle = PreviewAttemptOracle {
            item_idx,
            mode: DealMode::Review,
            filled_slots: BTreeSet::new(),
            locked_branches: BTreeMap::new(),
        };
        if solve_optimal_inputs(item, &oracle, self.config.seed, false).is_none() {
            return Some(BlockerDiagnosis {
                lp_id: lp,
                reason: "no_satisfiable_target_realization".to_string(),
                related_lps: Vec::new(),
            });
        }
        let any_item_binds = self
            .engine
            .loaded()
            .pack
            .items
            .iter()
            .any(|it| item_can_credit_lp(it, &item.target_lp));
        if !any_item_binds {
            return Some(BlockerDiagnosis {
                lp_id: lp,
                reason: "target_lp_not_bound_in_lattice".to_string(),
                related_lps: Vec::new(),
            });
        }
        None
    }

    fn deal_or_resume(
        &mut self,
        req_id: &RequestId,
        advance_if_resolved: bool,
    ) -> Result<SessionNextResult, RpcError> {
        let clock = self.clock();
        let mut sub_seq = 1u64;
        let mut next_uuid = || {
            let u = derive_uuid(req_id, sub_seq);
            sub_seq += 1;
            u
        };

        match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Unstarted => {
                self.engine
                    .ensure_started(&clock, next_uuid())
                    .map_err(|e| RpcError::BackendDeadlock(e.to_string()))?;
            }
            PreviewStageSnapshot::Resolved { .. } if advance_if_resolved => {
                self.engine
                    .advance_after_resolved_id(&clock, next_uuid())
                    .map_err(|e| RpcError::BackendDeadlock(e.to_string()))?;
            }
            PreviewStageSnapshot::OfferOptional => {
                self.engine
                    .ensure_started(&clock, next_uuid())
                    .map_err(|e| RpcError::BackendDeadlock(e.to_string()))?;
            }
            _ => {}
        }

        // If still in OfferOptional, check completion / optional practice / idle wait.
        if matches!(
            self.engine.stage_snapshot(),
            PreviewStageSnapshot::OfferOptional
        ) {
            self.active_attempt_id = None;
            self.active_is_optional = false;
            let all_durable = self.durable_lps().len() == self.target_lps.len();
            if self.config.complete_when_all_durable && all_durable {
                return Ok(SessionNextResult::SessionComplete {
                    reason: "all_preview_target_lps_durable".to_string(),
                });
            }
            if self.config.serve_optional_when_caught_up {
                self.engine
                    .open_optional_next(&clock, next_uuid())
                    .map_err(|e| RpcError::BackendDeadlock(e.to_string()))?;
                self.metrics.optional_serves += 1;
                self.stages.corpus_fallback_serves += 1;
                self.stages.good_stopping_cues += 1;
            } else {
                // Check for structural deadlock before returning idle wait.
                let blockers: Vec<BlockerDiagnosis> = self
                    .diagnose_blockers()
                    .into_iter()
                    .filter(|d| d.reason != "target_lp_not_yet_durable")
                    .collect();
                if !blockers.is_empty() {
                    let blocker_lps = blockers.iter().map(|b| b.lp_id.clone()).collect();
                    let reason = blockers
                        .iter()
                        .map(|b| format!("{}:{}", b.lp_id, b.reason))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Ok(SessionNextResult::Deadlock {
                        reason,
                        blocker_lps,
                    });
                }
                self.stages.idle_cues += 1;
                return Ok(SessionNextResult::IdleNoContent {
                    reason: "all_introduced_waiting_for_review".to_string(),
                    suggested_fallback: "optional_practice".to_string(),
                });
            }
        }

        // If Teach, capture the explanation/example card and enter Practice immediately.
        let mut teach_card = None;
        if let PreviewStageSnapshot::Teach { item_idx, .. } = self.engine.stage_snapshot() {
            let item = &self.engine.loaded().pack.items[item_idx];
            teach_card = Some((item.explanation.clone(), item.example.clone()));
            let lp = LpId(item.target_lp.clone());
            let bucket = self.lp_kinds.get(&lp).copied().unwrap_or(LpKind::Grammar);
            stage_mut(&mut self.stages, bucket).intro += 1;
            self.engine
                .begin_practice(&clock, next_uuid())
                .map_err(|e| RpcError::BackendDeadlock(e.to_string()))?;
        }

        match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Practice {
                attempt_seq,
                item_idx,
                mode,
                hint_shown,
                view,
            } => {
                if self.config.complete_when_all_durable {
                    if let Some(diag) = self.active_item_structural_blocker(item_idx) {
                        return Ok(SessionNextResult::Deadlock {
                            reason: format!("{}:{}", diag.lp_id, diag.reason),
                            blocker_lps: vec![diag.lp_id],
                        });
                    }
                }
                let good_stopping_point = mode == DealMode::Optional
                    || (self.engine.introduced_items().len()
                        == self.engine.loaded().pack.items.len()
                        && !self.engine.has_due_review(clock.now_ms()));
                let prompt = self.build_blind_prompt_view(
                    attempt_seq,
                    item_idx,
                    mode,
                    hint_shown,
                    view,
                    teach_card,
                    good_stopping_point,
                );
                self.active_attempt_id = Some(prompt.prompt_id.clone());
                self.active_is_optional = mode == DealMode::Optional;
                Ok(SessionNextResult::Prompt(prompt))
            }
            PreviewStageSnapshot::Resolved { .. } => Ok(SessionNextResult::IdleNoContent {
                reason: "awaiting_next".to_string(),
                suggested_fallback: "call_session_next".to_string(),
            }),
            PreviewStageSnapshot::OfferOptional
            | PreviewStageSnapshot::Unstarted
            | PreviewStageSnapshot::Teach { .. } => Err(RpcError::BackendDeadlock(
                "unexpected preview stage after deal_or_resume".to_string(),
            )),
        }
    }
}

impl SimBackend for RealPreviewBackend {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let fp = "session.next".to_string();
        if let Some(cached) = self.check_idempotency_next(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let res = self.deal_or_resume(req_id, true)?;
        Ok(self.cache_next(req_id, fp, res))
    }

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let fp = "session.resume".to_string();
        if let Some(cached) = self.check_idempotency_next(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let res = self.deal_or_resume(req_id, false)?;
        Ok(self.cache_next(req_id, fp, res))
    }

    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = format!("attempt.apply:{input_romaji}");
        if let Some(cached) = self.check_idempotency_fb(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let PreviewStageSnapshot::Practice {
            attempt_seq,
            mode,
            view,
            ..
        } = self.engine.stage_snapshot()
        else {
            return Err(RpcError::InvalidRequest("no active prompt".to_string()));
        };
        let fb = BlindFeedbackView {
            prompt_id: format!("attempt-{attempt_seq}"),
            filled_slots: Vec::new(),
            completed: false,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: mode == DealMode::Optional,
            good_stopping_point: false,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: "buffer_updated".to_string(),
                status: status_str(view.status).to_string(),
                placed_fragments: view.placed_fragments,
                more_needed: view.more_needed,
                required_register: None,
                hint_text: None,
                revealed_answer: None,
                completed_sentence: None,
            }),
        };
        Ok(self.cache_fb(req_id, fp, fb))
    }

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = format!("attempt.submit:{input_romaji}");
        if let Some(cached) = self.check_idempotency_fb(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let prompt_id = match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Practice { attempt_seq, .. } => format!("attempt-{attempt_seq}"),
            _ => return Err(RpcError::InvalidRequest("no active prompt".to_string())),
        };

        // Feed raw romaji keystroke stream through the real `kg_input::InputEngine`.
        let ks = feed_keystroke_stream(input_romaji);
        self.metrics.romaji_keystrokes += ks.romaji_keystrokes;
        self.metrics.direct_non_ascii_chars += ks.direct_non_ascii_chars;
        self.metrics.input_submissions += 1;

        let clock = self.clock();
        let outcome = self
            .engine
            .submit_committed(&clock, derive_uuid(req_id, 1), &ks.committed)
            .map_err(|e| RpcError::InvalidRequest(e.to_string()))?;

        let (
            feedback_code,
            accepted_this_turn,
            duplicate_noop,
            lone_fragment_rejected,
            register_mismatch,
            required_register,
        ) = match &outcome {
            TurnOutcome::Filled {
                completed_sentence, ..
            } => (
                if *completed_sentence {
                    "sentence_completed"
                } else {
                    "slot_filled"
                },
                true,
                false,
                false,
                false,
                None,
            ),
            TurnOutcome::AlreadyFilledNoOp { .. } => {
                self.stages.duplicate_slot_noops += 1;
                ("already_filled_noop", false, true, false, false, None)
            }
            TurnOutcome::EmptyInputNoOp => ("empty_input_noop", false, false, false, false, None),
            TurnOutcome::SessionAlreadyFinalized { .. } => (
                "session_already_finalized",
                false,
                false,
                false,
                false,
                None,
            ),
            TurnOutcome::RejectedRegisterMismatch { required, .. } => {
                self.stages.register_mismatches += 1;
                (
                    "register_mismatch",
                    false,
                    false,
                    false,
                    true,
                    Some(required.as_branch_value().to_string()),
                )
            }
            TurnOutcome::RejectedBranchConflict { .. } => {
                self.metrics.branch_conflicts += 1;
                ("branch_conflict", false, false, false, false, None)
            }
            TurnOutcome::RejectedContrastNearMiss { .. } => {
                self.metrics.contrast_near_misses += 1;
                ("contrast_near_miss", false, false, false, false, None)
            }
            TurnOutcome::RejectedOrderingViolation { .. } => {
                self.metrics.ordering_violations += 1;
                ("ordering_violation", false, false, false, false, None)
            }
            TurnOutcome::RejectedLoneFragment { .. } => {
                self.stages.lone_fragment_rejects += 1;
                ("lone_fragment_rejected", false, false, true, false, None)
            }
            TurnOutcome::Unrecognized { .. } => {
                self.metrics.unrecognized_inputs += 1;
                ("unrecognized", false, false, false, false, None)
            }
        };

        let (completed, status, placed_fragments, more_needed, completed_sentence) =
            match self.engine.stage_snapshot() {
                PreviewStageSnapshot::Practice { view, .. } => (
                    false,
                    view.status,
                    view.placed_fragments,
                    view.more_needed,
                    None,
                ),
                PreviewStageSnapshot::Resolved {
                    item_idx,
                    status,
                    completed_sentence,
                    ..
                } => {
                    self.record_finalized_telemetry(status, item_idx);
                    (
                        status != SessionStatus::InProgress,
                        status,
                        Vec::new(),
                        false,
                        completed_sentence,
                    )
                }
                _ => (false, SessionStatus::InProgress, Vec::new(), true, None),
            };

        let fb = BlindFeedbackView {
            prompt_id,
            filled_slots: Vec::new(),
            completed,
            accepted_this_turn,
            duplicate_noop,
            lone_fragment_rejected,
            register_mismatch,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: self.active_is_optional,
            good_stopping_point: completed
                && (self.active_is_optional || !self.engine.has_due_review(clock.now_ms())),
            surface: Some(PreviewFeedbackSurface {
                feedback_code: feedback_code.to_string(),
                status: status_str(status).to_string(),
                placed_fragments,
                more_needed,
                required_register,
                hint_text: None,
                revealed_answer: None,
                completed_sentence,
            }),
        };
        Ok(self.cache_fb(req_id, fp, fb))
    }

    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = "session.hint".to_string();
        if let Some(cached) = self.check_idempotency_fb(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let (prompt_id, item_idx) = match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Practice {
                attempt_seq,
                item_idx,
                ..
            } => (format!("attempt-{attempt_seq}"), item_idx),
            _ => return Err(RpcError::InvalidRequest("no active prompt".to_string())),
        };
        let clock = self.clock();
        self.engine
            .request_hint(&clock, derive_uuid(req_id, 1))
            .map_err(|e| RpcError::InvalidRequest(e.to_string()))?;
        let hint_text = self.engine.loaded().pack.items[item_idx].hint.clone();
        let (placed_fragments, more_needed, status) = match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Practice { view, .. } => {
                (view.placed_fragments, view.more_needed, view.status)
            }
            _ => (Vec::new(), true, SessionStatus::InProgress),
        };
        let fb = BlindFeedbackView {
            prompt_id,
            filled_slots: Vec::new(),
            completed: false,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: self.active_is_optional,
            good_stopping_point: false,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: "hint_shown".to_string(),
                status: status_str(status).to_string(),
                placed_fragments,
                more_needed,
                required_register: None,
                hint_text: Some(hint_text),
                revealed_answer: None,
                completed_sentence: None,
            }),
        };
        Ok(self.cache_fb(req_id, fp, fb))
    }

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = "session.give_up".to_string();
        if let Some(cached) = self.check_idempotency_fb(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let (prompt_id, item_idx) = match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Practice {
                attempt_seq,
                item_idx,
                ..
            } => (format!("attempt-{attempt_seq}"), item_idx),
            _ => return Err(RpcError::InvalidRequest("no active prompt".to_string())),
        };
        let clock = self.clock();
        self.engine
            .give_up(&clock, derive_uuid(req_id, 1))
            .map_err(|e| RpcError::InvalidRequest(e.to_string()))?;
        self.record_finalized_telemetry(SessionStatus::GivenUp, item_idx);
        let revealed_answer = self.engine.loaded().pack.items[item_idx].answer.clone();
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
            corpus_fallback_active: self.active_is_optional,
            good_stopping_point: self.active_is_optional,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: "given_up".to_string(),
                status: status_str(SessionStatus::GivenUp).to_string(),
                placed_fragments: Vec::new(),
                more_needed: false,
                required_register: None,
                hint_text: None,
                revealed_answer: Some(revealed_answer),
                completed_sentence: None,
            }),
        };
        Ok(self.cache_fb(req_id, fp, fb))
    }

    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = format!("feedback.submit:{kind:?}");
        if let Some(cached) = self.check_idempotency_fb(req_id, &fp)? {
            return Ok(cached);
        }
        self.check_rev(expected_rev)?;
        let (prompt_id, active_item_idx) = match self.engine.stage_snapshot() {
            PreviewStageSnapshot::Practice {
                attempt_seq,
                item_idx,
                ..
            } => (format!("attempt-{attempt_seq}"), Some(item_idx)),
            _ => (
                self.active_attempt_id
                    .clone()
                    .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?,
                None,
            ),
        };
        let completed = match kind {
            FeedbackKind::ChallengeUnseenAlt => {
                let clock = self.clock();
                self.engine
                    .challenge(&clock, derive_uuid(req_id, 1), None)
                    .map_err(|e| RpcError::InvalidRequest(e.to_string()))?;
                if let Some(idx) = active_item_idx {
                    self.record_finalized_telemetry(SessionStatus::Abstained, idx);
                }
                true
            }
            FeedbackKind::ReportUnclearPrompt => false,
        };
        let status = if completed {
            SessionStatus::Abstained
        } else {
            SessionStatus::InProgress
        };
        let fb = BlindFeedbackView {
            prompt_id,
            filled_slots: Vec::new(),
            completed,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: Vec::new(),
            evidence_recorded: Vec::new(),
            corpus_fallback_active: self.active_is_optional,
            good_stopping_point: false,
            surface: Some(PreviewFeedbackSurface {
                feedback_code: if completed {
                    "abstained_unseen_alt"
                } else {
                    "feedback_recorded"
                }
                .to_string(),
                status: status_str(status).to_string(),
                placed_fragments: Vec::new(),
                more_needed: !completed,
                required_register: None,
                hint_text: None,
                revealed_answer: None,
                completed_sentence: None,
            }),
        };
        Ok(self.cache_fb(req_id, fp, fb))
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        let now_ms = self.clock().now_ms();
        Ok(ProfileSummaryView {
            completed_durable_count: self.durable_lps().len(),
            introduced_count: self.introduced_lps().len(),
            pending_reviews: usize::from(self.engine.has_due_review(now_ms)),
            projected_debt_minutes: 0.0,
            active_seconds_total: self.now_secs,
            new_intros_paused_for_debt: false,
            level_display: 1,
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
        Ok(())
    }
}

impl PrivilegedOracle for RealPreviewBackend {
    fn oracle_snapshot(&self) -> OracleSnapshot {
        let active_optimal_inputs = self
            .engine
            .active_practice_oracle()
            .and_then(|oracle| {
                let item = &self.engine.loaded().pack.items[oracle.item_idx];
                solve_optimal_inputs(
                    item,
                    &oracle,
                    self.config.seed,
                    self.config.vary_slot_order_by_seed,
                )
            })
            .unwrap_or_default();

        let next_ready_secs = self
            .engine
            .earliest_next_due_tick()
            .and_then(|t| u64::try_from(t.as_secs()).ok());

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
            introduced_lps: self.introduced_lps(),
            durable_lps: self.durable_lps(),
            prereq_bundles: Vec::new(),
            active_optimal_inputs,
            pending_ticket_count: 0,
            next_ready_secs,
            stage_snapshot: self.stages.clone(),
        }
    }

    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis> {
        let durable: BTreeSet<LpId> = self.durable_lps().into_iter().collect();
        let mut out = Vec::new();
        for (idx, item) in self.engine.loaded().pack.items.iter().enumerate() {
            let lp = LpId(item.target_lp.clone());
            if durable.contains(&lp) {
                continue;
            }
            if let Some(diag) = self.active_item_structural_blocker(idx) {
                out.push(diag);
            } else {
                out.push(BlockerDiagnosis {
                    lp_id: lp,
                    reason: "target_lp_not_yet_durable".to_string(),
                    related_lps: Vec::new(),
                });
            }
        }
        out
    }

    fn bounded_review_progress(&self) -> usize {
        RealPreviewBackend::bounded_review_progress(self)
    }
}

fn item_can_credit_lp(item: &PreviewItem, target_lp: &str) -> bool {
    let in_probed = item.lattice.slots.iter().any(|slot| {
        slot.realizations.iter().any(|r| {
            !r.is_contrast_near_miss && r.probed_lps.iter().any(|lp| lp.as_str() == target_lp)
        })
    });
    let in_bindings = item
        .lattice
        .lp_bindings
        .iter()
        .any(|b| b.lp_id.as_str() == target_lp);
    in_probed || in_bindings
}

/// Solves a valid sequence of single-slot romaji inputs for the active preview item,
/// respecting `register_policy`, `lp_bindings` matching `item.target_lp`, `probed_lps`,
/// cross-slot `branch_constraints`, and already-filled slots.
fn solve_optimal_inputs(
    item: &PreviewItem,
    oracle: &PreviewAttemptOracle,
    seed: u64,
    vary_order: bool,
) -> Option<Vec<String>> {
    let lattice = &item.lattice;

    let mut required_branch = oracle.locked_branches.clone();
    let mut binding_slots: BTreeSet<SlotId> = BTreeSet::new();
    for binding in &lattice.lp_bindings {
        if binding.lp_id.as_str() == item.target_lp {
            for sid in &binding.required_slots {
                binding_slots.insert(sid.clone());
            }
            for (k, v) in &binding.required_branch {
                if let Some(existing) = required_branch.get(k) {
                    if existing != v {
                        return None;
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
                    return None;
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
        .filter(|s| !oracle.filled_slots.contains(&s.id))
        .filter(|s| !s.optional || binding_slots.contains(&s.id))
        .collect();
    open_slots.sort_by(|a, b| {
        a.display_order
            .cmp(&b.display_order)
            .then_with(|| a.id.as_str().cmp(b.id.as_str()))
    });

    let mut chosen: Vec<&Realization> = Vec::with_capacity(open_slots.len());
    if !backtrack_slots(
        &open_slots,
        0,
        &item.target_lp,
        preferred_register,
        &lattice.register_policy,
        &mut required_branch,
        &mut chosen,
    ) {
        return None;
    }

    let mut entries: Vec<(bool, String)> = open_slots
        .iter()
        .zip(chosen)
        .filter_map(|(slot, real)| {
            pick_best_surface(real).map(|surf| (slot.optional, kana_to_romaji(surf)))
        })
        .collect();
    if vary_order && seed % 2 == 1 && entries.len() > 1 {
        let mut rng = DetRng::derive(seed, oracle.item_idx as u64, "privileged_slot_order");
        rng.shuffle(&mut entries);
    }
    // Defense-in-depth: never leave an optional slot after the final required slot,
    // because filling the last non-optional slot immediately completes the session.
    if let (Some((true, _)), Some(last_required)) = (
        entries.last(),
        entries.iter().rposition(|(optional, _)| !*optional),
    ) {
        let last_idx = entries.len() - 1;
        entries.swap(last_required, last_idx);
    }
    Some(entries.into_iter().map(|(_, input)| input).collect())
}

#[allow(clippy::too_many_arguments)]
fn backtrack_slots<'a>(
    slots: &[&'a kg_grade::SlotSpec],
    idx: usize,
    target_lp: &str,
    preferred_register: Option<kg_grade::Register>,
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
        if backtrack_slots(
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

fn map_deal_mode(mode: DealMode) -> PreviewDealMode {
    match mode {
        DealMode::Teach => PreviewDealMode::Teach,
        DealMode::Review => PreviewDealMode::Review,
        DealMode::Optional => PreviewDealMode::Optional,
    }
}

fn status_str(status: SessionStatus) -> &'static str {
    match status {
        SessionStatus::InProgress => "in_progress",
        SessionStatus::Completed => "completed",
        SessionStatus::Abstained => "abstained",
        SessionStatus::GivenUp => "given_up",
    }
}

fn classify_lp_kind(lp: &str) -> LpKind {
    if lp.starts_with("lp:lex.") {
        LpKind::Vocab
    } else if lp.starts_with("lp:disc.") {
        LpKind::Tail
    } else {
        LpKind::Grammar
    }
}

fn stage_mut(stages: &mut OracleStageSnapshot, kind: LpKind) -> &mut StageCounts {
    match kind {
        LpKind::Grammar => &mut stages.grammar,
        LpKind::Vocab => &mut stages.vocab,
        LpKind::Tail => &mut stages.tail,
    }
}

fn derive_uuid(req_id: &RequestId, sub: u64) -> Uuid {
    let mut a = 0x9E37_79B9_7F4A_7C15u64 ^ sub.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut b = 0x94D0_49BB_1331_11EBu64 ^ sub.rotate_left(19);
    for &byte in req_id.0.as_bytes() {
        a = mix64(a.wrapping_add(u64::from(byte)));
        b = mix64(b ^ u64::from(byte).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    }
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&a.to_be_bytes());
    bytes[8..].copy_from_slice(&b.to_be_bytes());
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Uuid::from_bytes(bytes)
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

// ---------------------------------------------------------------------------
// Deterministic seeded JSON report for real preview packs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct FsrsRecordSummary {
    pub review_count: u64,
    pub unaided_correct_count: u64,
    pub unaided_error_count: u64,
    pub last_interval_days: f32,
    pub last_s90_days: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlindBehaviorReport {
    pub sessions_completed: u64,
    pub total_turns: u64,
    pub active_seconds: u64,
    pub typos_injected: u64,
    pub confusable_swaps_injected: u64,
    pub forgetting_lapses: u64,
    pub context_penalties_triggered: u64,
    pub hints_requested: u64,
    pub give_ups: u64,
    pub challenge_unseen_alt_sent: u64,
    pub weekend_sessions: u64,
    pub cram_sessions: u64,
    pub dropout_returns: u64,
}

impl From<BlindBehaviorCounters> for BlindBehaviorReport {
    fn from(b: BlindBehaviorCounters) -> Self {
        Self {
            sessions_completed: b.sessions_completed,
            total_turns: b.total_turns,
            active_seconds: b.active_seconds,
            typos_injected: b.typos_injected,
            confusable_swaps_injected: b.confusable_swaps_injected,
            forgetting_lapses: b.forgetting_lapses,
            context_penalties_triggered: b.context_penalties_triggered,
            hints_requested: b.hints_requested,
            give_ups: b.give_ups,
            challenge_unseen_alt_sent: b.challenge_unseen_alt_sent,
            weekend_sessions: b.weekend_sessions,
            cram_sessions: b.cram_sessions,
            dropout_returns: b.dropout_returns,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DeadlockCommandReport {
    pub step: usize,
    pub now_secs: u64,
    pub method: String,
    pub req_id: String,
    pub expected_rev: u64,
    pub arg: Option<String>,
    pub outcome: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockerDiagnosisReport {
    pub lp_id: String,
    pub reason: String,
    pub related_lps: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeadlockReproducerReport {
    pub schema: &'static str,
    pub rubric_points: u64,
    pub seed: u64,
    pub failed_at_secs: u64,
    pub reason: String,
    pub reachable_lps: Vec<String>,
    pub blocked_lps: Vec<String>,
    pub diagnoses: Vec<BlockerDiagnosisReport>,
    pub minimal_commands: Vec<DeadlockCommandReport>,
}

impl From<crate::telemetry::DeadlockReproducer> for DeadlockReproducerReport {
    fn from(d: crate::telemetry::DeadlockReproducer) -> Self {
        Self {
            schema: "kg-sim-deadlock-repro/v1",
            rubric_points: 0,
            seed: d.seed,
            failed_at_secs: d.failed_at_secs,
            reason: d.reason,
            reachable_lps: d.reachable_lps.into_iter().map(|id| id.0).collect(),
            blocked_lps: d.blocked_lps.into_iter().map(|id| id.0).collect(),
            diagnoses: d
                .diagnoses
                .into_iter()
                .map(|diag| BlockerDiagnosisReport {
                    lp_id: diag.lp_id.0,
                    reason: diag.reason,
                    related_lps: diag.related_lps.into_iter().map(|id| id.0).collect(),
                })
                .collect(),
            minimal_commands: d
                .minimal_commands
                .into_iter()
                .map(|c| DeadlockCommandReport {
                    step: c.step,
                    now_secs: c.now_secs,
                    method: c.method,
                    req_id: c.req_id,
                    expected_rev: c.expected_rev,
                    arg: c.arg,
                    outcome: c.outcome,
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PreviewRunReport {
    pub harness: &'static str,
    pub seed: u64,
    pub regime: Option<String>,
    pub completed: bool,
    pub final_clock_secs: u64,
    pub final_clock_days: f64,
    pub steps_executed: u64,
    pub reached_lps: usize,
    pub durable_lps: usize,
    pub total_lps: usize,
    pub first_attempt_ok: u64,
    pub first_attempt_err: u64,
    pub assisted: u64,
    pub delayed_recall_ok: u64,
    pub delayed_recall_err: u64,
    pub delayed_recall_rate: Option<f64>,
    pub abstain_unseen_alt: u64,
    pub idle_cues: u64,
    pub good_stopping_cues: u64,
    pub register_mismatches: u64,
    pub lone_fragment_rejects: u64,
    pub duplicate_slot_noops: u64,
    pub no_idle_ok: bool,
    pub input_metrics: RealPreviewMetrics,
    pub fsrs_records: BTreeMap<String, FsrsRecordSummary>,
    pub blind_behavior: Option<BlindBehaviorReport>,
    pub deadlock: Option<DeadlockReproducerReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreviewSuiteSummary {
    pub privileged_runs: usize,
    pub privileged_all_completed: bool,
    pub blind_runs: usize,
    pub blind_all_completed: bool,
    pub blind_all_no_idle: bool,
    pub deadlock_count: usize,
    pub total_typos: u64,
    pub total_confusable_swaps: u64,
    pub total_forgetting_lapses: u64,
    pub total_hints: u64,
    pub total_give_ups: u64,
    pub total_challenges: u64,
    pub total_delayed_recall_ok: u64,
    pub total_delayed_recall_err: u64,
    pub total_romaji_keystrokes: u64,
    pub total_direct_non_ascii_chars: u64,
    pub total_persisted_events: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreviewSuiteReport {
    pub schema: &'static str,
    pub pack_schema: String,
    pub pack_author: String,
    pub pack_sha256: String,
    pub pack_item_count: usize,
    pub rubric_points: u64,
    pub epistemic_disclaimer: &'static str,
    pub seeds: Vec<u64>,
    pub blind_total_days: u64,
    pub summary: PreviewSuiteSummary,
    pub privileged_runs: Vec<PreviewRunReport>,
    pub blind_runs: Vec<PreviewRunReport>,
}

/// Runs both Privileged Coverage and Blind Imperfect Learner suites across `seeds`
/// against a real `kotogram-dev-preview/v1` pack.
pub fn run_real_preview_suite(
    pack_path: &Path,
    seeds: &[u64],
    blind_total_days: u64,
    state_db_dir: Option<&Path>,
) -> Result<PreviewSuiteReport> {
    let loaded = load_and_validate_pack(pack_path)?;
    run_real_preview_suite_loaded(&loaded, seeds, blind_total_days, state_db_dir)
}

/// Runs the real preview suite on an already-validated [`LoadedPack`].
pub fn run_real_preview_suite_loaded(
    loaded: &LoadedPack,
    seeds: &[u64],
    blind_total_days: u64,
    state_db_dir: Option<&Path>,
) -> Result<PreviewSuiteReport> {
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

    let total_lps: usize = loaded
        .pack
        .items
        .iter()
        .map(|item| item.target_lp.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    let total_pack_slots: usize = loaded
        .pack
        .items
        .iter()
        .map(|item| item.lattice.slots.len())
        .sum();

    let mut privileged_runs = Vec::with_capacity(seeds.len());
    let mut blind_runs = Vec::with_capacity(seeds.len());

    for (idx, &seed) in seeds.iter().enumerate() {
        // 1. Privileged Coverage Harness.
        let priv_store = open_run_store(state_db_dir, &format!("privileged-seed-{seed}.redb"))?;
        let mut priv_backend = RealPreviewBackend::from_loaded_pack(
            loaded.clone(),
            priv_store,
            RealPreviewConfig::privileged(seed),
        )?;
        let priv_cfg = PrivilegedConfig::for_pack(
            format!("preview:{}", &loaded.sha256[..12]),
            SimMode::FrozenOffline,
            seed,
            total_lps,
            total_pack_slots,
        );
        let tel = run_privileged_coverage(&mut priv_backend, &priv_cfg);
        let priv_metrics = priv_backend.real_metrics()?;
        let priv_fsrs = priv_backend.fsrs_summaries();
        let priv_oracle = priv_backend.oracle_snapshot();
        privileged_runs.push(build_run_report(
            "privileged_coverage",
            seed,
            None,
            tel.completed,
            tel.final_clock_secs,
            tel.steps_executed,
            &priv_oracle.stage_snapshot,
            priv_metrics,
            priv_fsrs,
            None,
            tel.deadlock.map(Into::into),
        ));

        // 2. Blind Imperfect Learner (strictly NO PrivilegedOracle access inside learner).
        let regime = regimes[idx % regimes.len()];
        let blind_store = open_run_store(state_db_dir, &format!("blind-seed-{seed}.redb"))?;
        let mut blind_backend = RealPreviewBackend::from_loaded_pack(
            loaded.clone(),
            blind_store,
            RealPreviewConfig::blind(seed),
        )?;
        let params = BlindLearnerParams {
            regime,
            total_days: blind_total_days,
            ..BlindLearnerParams::default()
        };
        let outcome = run_blind_preview_learner(&mut blind_backend, seed, &params);
        let blind_metrics = blind_backend.real_metrics()?;
        let blind_fsrs = blind_backend.fsrs_summaries();
        let blind_oracle = blind_backend.oracle_snapshot();
        let deadlock = outcome.error_or_deadlock.map(|reason| {
            let blocked: Vec<String> = blind_oracle
                .all_lp_ids
                .iter()
                .filter(|id| !blind_oracle.introduced_lps.contains(id))
                .map(|id| id.0.clone())
                .collect();
            DeadlockReproducerReport {
                schema: "kg-sim-deadlock-repro/v1",
                rubric_points: 0,
                seed,
                failed_at_secs: outcome.final_clock_secs,
                reason,
                reachable_lps: blind_oracle
                    .introduced_lps
                    .iter()
                    .map(|id| id.0.clone())
                    .collect(),
                blocked_lps: blocked,
                diagnoses: blind_backend
                    .diagnose_blockers()
                    .into_iter()
                    .map(|d| BlockerDiagnosisReport {
                        lp_id: d.lp_id.0,
                        reason: d.reason,
                        related_lps: d.related_lps.into_iter().map(|id| id.0).collect(),
                    })
                    .collect(),
                minimal_commands: Vec::new(),
            }
        });
        blind_runs.push(build_run_report(
            "blind_imperfect_learner",
            seed,
            Some(regime.as_str().to_string()),
            outcome.completed && deadlock.is_none(),
            outcome.final_clock_secs,
            outcome.behavior.total_turns,
            &blind_oracle.stage_snapshot,
            blind_metrics,
            blind_fsrs,
            Some(outcome.behavior.into()),
            deadlock,
        ));
    }

    let summary = PreviewSuiteSummary {
        privileged_runs: privileged_runs.len(),
        privileged_all_completed: privileged_runs.iter().all(|r| r.completed),
        blind_runs: blind_runs.len(),
        blind_all_completed: blind_runs.iter().all(|r| r.completed),
        blind_all_no_idle: blind_runs.iter().all(|r| r.no_idle_ok),
        deadlock_count: privileged_runs
            .iter()
            .chain(blind_runs.iter())
            .filter(|r| r.deadlock.is_some())
            .count(),
        total_typos: blind_runs
            .iter()
            .filter_map(|r| r.blind_behavior.as_ref())
            .map(|b| b.typos_injected)
            .sum(),
        total_confusable_swaps: blind_runs
            .iter()
            .filter_map(|r| r.blind_behavior.as_ref())
            .map(|b| b.confusable_swaps_injected)
            .sum(),
        total_forgetting_lapses: blind_runs
            .iter()
            .filter_map(|r| r.blind_behavior.as_ref())
            .map(|b| b.forgetting_lapses)
            .sum(),
        total_hints: blind_runs
            .iter()
            .filter_map(|r| r.blind_behavior.as_ref())
            .map(|b| b.hints_requested)
            .sum(),
        total_give_ups: blind_runs
            .iter()
            .filter_map(|r| r.blind_behavior.as_ref())
            .map(|b| b.give_ups)
            .sum(),
        total_challenges: blind_runs
            .iter()
            .filter_map(|r| r.blind_behavior.as_ref())
            .map(|b| b.challenge_unseen_alt_sent)
            .sum(),
        total_delayed_recall_ok: blind_runs.iter().map(|r| r.delayed_recall_ok).sum(),
        total_delayed_recall_err: blind_runs.iter().map(|r| r.delayed_recall_err).sum(),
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

    Ok(PreviewSuiteReport {
        schema: "kg-sim-preview-report/v1",
        pack_schema: loaded.pack.schema.clone(),
        pack_author: loaded.pack.author.clone(),
        pack_sha256: loaded.sha256.clone(),
        pack_item_count: loaded.pack.items.len(),
        rubric_points: loaded.pack.rubric_points,
        epistemic_disclaimer: PREVIEW_EPISTEMIC_DISCLAIMER,
        seeds: seeds.to_vec(),
        blind_total_days,
        summary,
        privileged_runs,
        blind_runs,
    })
}

fn open_run_store(dir: Option<&Path>, filename: &str) -> Result<Box<dyn EventStore>> {
    match dir {
        Some(base) => {
            std::fs::create_dir_all(base)
                .with_context(|| format!("failed to create state db dir {}", base.display()))?;
            let path = base.join(filename);
            if path.exists() {
                std::fs::remove_file(&path).with_context(|| {
                    format!("failed to clear prior state db at {}", path.display())
                })?;
            }
            let store = RedbEventStore::open(&path)
                .with_context(|| format!("failed to open state db at {}", path.display()))?;
            Ok(Box::new(store))
        }
        None => Ok(Box::new(
            RedbEventStore::in_memory().context("failed to create in-memory redb store")?,
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_run_report(
    harness: &'static str,
    seed: u64,
    regime: Option<String>,
    completed: bool,
    final_clock_secs: u64,
    steps_executed: u64,
    stages: &OracleStageSnapshot,
    input_metrics: RealPreviewMetrics,
    fsrs_records: BTreeMap<String, FsrsRecordSummary>,
    blind_behavior: Option<BlindBehaviorReport>,
    deadlock: Option<DeadlockReproducerReport>,
) -> PreviewRunReport {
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
    let no_idle_ok = if harness == "blind_imperfect_learner" {
        stages.idle_cues == 0 && deadlock.is_none()
    } else {
        deadlock.is_none()
    };

    PreviewRunReport {
        harness,
        seed,
        regime,
        completed,
        final_clock_secs,
        final_clock_days: (final_clock_secs as f64) / (SECONDS_PER_DAY as f64),
        steps_executed,
        reached_lps,
        durable_lps,
        total_lps,
        first_attempt_ok: sum(|s| s.first_attempt_ok),
        first_attempt_err: sum(|s| s.first_attempt_err),
        assisted: sum(|s| s.assisted),
        delayed_recall_ok: delayed_ok,
        delayed_recall_err: delayed_err,
        delayed_recall_rate,
        abstain_unseen_alt: sum(|s| s.abstain_unseen_alt),
        idle_cues: stages.idle_cues,
        good_stopping_cues: stages.good_stopping_cues,
        register_mismatches: stages.register_mismatches,
        lone_fragment_rejects: stages.lone_fragment_rejects,
        duplicate_slot_noops: stages.duplicate_slot_noops,
        no_idle_ok,
        input_metrics,
        fsrs_records,
        blind_behavior,
        deadlock,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kg_grade::{LpSpanBinding, RealizationId, RealizationLattice, SlotSpec};

    fn kana_slot(id: &str, display_order: usize, optional: bool, kana: &str) -> SlotSpec {
        SlotSpec {
            id: SlotId::new(id),
            display_order,
            optional,
            placeholder: String::new(),
            requires_bound_host: true,
            realizations: vec![Realization {
                id: RealizationId::new(format!("r_{id}")),
                accepted_surfaces: vec![kana.to_string()],
                canonical_display: kana.to_string(),
                register: None,
                branch_constraints: BTreeMap::new(),
                is_alternate_only: false,
                probed_lps: Vec::new(),
                exposed_lps: Vec::new(),
                is_contrast_near_miss: false,
                contrast_failed_lps: Vec::new(),
                contrast_code: None,
            }],
        }
    }

    fn preview_item_with_slots(slots: Vec<SlotSpec>, bound_slots: &[&str]) -> PreviewItem {
        PreviewItem {
            id: "SYM_ITEM_OPT_ORDER".to_string(),
            target_lp: "lp:gram.sym_opt_order".to_string(),
            explanation: "SYM_EXP".to_string(),
            example: "SYM_EX".to_string(),
            prompt: "SYM_PROMPT".to_string(),
            support: Vec::new(),
            hint: "SYM_HINT".to_string(),
            answer: String::new(),
            slot_host_partials: Vec::new(),
            sentence_alternatives: Vec::new(),
            lattice: RealizationLattice {
                lattice_id: "sym:lat_opt_order".to_string(),
                is_symbolic_fixture: true,
                register_policy: RegisterPolicy::Any,
                terminal_punctuation: String::new(),
                slots,
                ordering: Vec::new(),
                lp_bindings: vec![LpSpanBinding {
                    lp_id: kg_grade::LpId::new("lp:gram.sym_opt_order"),
                    required_slots: bound_slots.iter().map(|s| SlotId::new(*s)).collect(),
                    required_branch: BTreeMap::new(),
                }],
            },
        }
    }

    fn fresh_oracle(item_idx: usize) -> PreviewAttemptOracle {
        PreviewAttemptOracle {
            item_idx,
            mode: DealMode::Review,
            filled_slots: BTreeSet::new(),
            locked_branches: BTreeMap::new(),
        }
    }

    #[test]
    fn solve_optimal_inputs_never_places_optional_slot_after_final_required_under_odd_shuffle() {
        let item = preview_item_with_slots(
            vec![
                kana_slot("s0", 0, false, "\u{3071}\u{3074}"), // papi
                kana_slot("s1", 1, false, "\u{3077}\u{307A}"), // pupe
                kana_slot("s2_opt", 2, true, "\u{307D}\u{3071}"), // popa
                kana_slot("s3", 3, false, "\u{306C}\u{306D}"), // nune
            ],
            &["s0", "s2_opt"],
        );
        let opt_input = kana_to_romaji("\u{307D}\u{3071}");
        let oracle = fresh_oracle(0);

        let mut raw_shuffle_would_end_with_opt = 0usize;
        for seed in 1u64..=200 {
            let inputs = solve_optimal_inputs(&item, &oracle, seed, true)
                .expect("unvalidated defense-in-depth fixture should solve");
            assert_eq!(inputs.len(), 4);
            assert!(inputs.contains(&opt_input));
            assert_ne!(
                inputs.last().map(String::as_str),
                Some(opt_input.as_str()),
                "seed {seed} placed optional slot last: {inputs:?}"
            );

            if seed % 2 == 1 {
                let mut raw = vec![
                    kana_to_romaji("\u{3071}\u{3074}"),
                    kana_to_romaji("\u{3077}\u{307A}"),
                    opt_input.clone(),
                    kana_to_romaji("\u{306C}\u{306D}"),
                ];
                let mut rng = DetRng::derive(seed, oracle.item_idx as u64, "privileged_slot_order");
                rng.shuffle(&mut raw);
                if raw.last().map(String::as_str) == Some(opt_input.as_str()) {
                    raw_shuffle_would_end_with_opt += 1;
                }
            }
        }
        assert!(
            raw_shuffle_would_end_with_opt > 0,
            "expected raw odd-seed shuffles to place optional slot last at least once"
        );
    }

    #[test]
    fn solve_optimal_inputs_reorders_trailing_optional_slot_without_shuffle() {
        let item = preview_item_with_slots(
            vec![
                kana_slot("s0", 0, false, "\u{3071}\u{3074}"),
                kana_slot("s1", 1, false, "\u{3077}\u{307A}"),
                kana_slot("s2_opt", 2, true, "\u{307D}\u{3071}"),
            ],
            &["s0", "s2_opt"],
        );
        let opt_input = kana_to_romaji("\u{307D}\u{3071}");
        let oracle = fresh_oracle(0);

        for (seed, vary_order) in [(2u64, true), (1u64, false), (2u64, false)] {
            let inputs =
                solve_optimal_inputs(&item, &oracle, seed, vary_order).expect("should solve");
            assert_eq!(inputs.len(), 3);
            assert!(inputs.contains(&opt_input));
            assert_ne!(
                inputs.last().map(String::as_str),
                Some(opt_input.as_str()),
                "seed={seed} vary_order={vary_order} left trailing optional slot last: {inputs:?}"
            );
        }
    }

    #[test]
    fn solve_optimal_inputs_keeps_multiple_optional_slots_before_final_required() {
        let item = preview_item_with_slots(
            vec![
                kana_slot("s0", 0, false, "\u{3071}\u{3074}"),
                kana_slot("s1_opt", 1, true, "\u{3077}\u{307A}"),
                kana_slot("s2", 2, false, "\u{307D}\u{3071}"),
                kana_slot("s3_opt", 3, true, "\u{306C}\u{306D}"),
            ],
            &["s0", "s1_opt", "s3_opt"],
        );
        let required_inputs: BTreeSet<String> = [
            kana_to_romaji("\u{3071}\u{3074}"),
            kana_to_romaji("\u{307D}\u{3071}"),
        ]
        .into_iter()
        .collect();
        let optional_inputs: BTreeSet<String> = [
            kana_to_romaji("\u{3077}\u{307A}"),
            kana_to_romaji("\u{306C}\u{306D}"),
        ]
        .into_iter()
        .collect();
        let oracle = fresh_oracle(7);

        for seed in 1u64..=100 {
            let inputs = solve_optimal_inputs(&item, &oracle, seed, true).expect("should solve");
            assert_eq!(inputs.len(), 4);
            let last_req = inputs
                .iter()
                .rposition(|inp| required_inputs.contains(inp))
                .expect("must contain required inputs");
            for (idx, inp) in inputs.iter().enumerate() {
                if optional_inputs.contains(inp) {
                    assert!(
                        idx < last_req,
                        "seed {seed}: optional input {inp} at {idx} appeared after final required at {last_req}: {inputs:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn solve_optimal_inputs_preserves_exact_shuffle_for_all_required_slots() {
        let item = preview_item_with_slots(
            vec![
                kana_slot("s0", 0, false, "\u{3071}\u{3074}"),
                kana_slot("s1", 1, false, "\u{3077}\u{307A}"),
                kana_slot("s2", 2, false, "\u{307D}\u{3071}"),
                kana_slot("s3", 3, false, "\u{306C}\u{306D}"),
            ],
            &["s0", "s2"],
        );
        let oracle = fresh_oracle(3);
        for seed in [1u64, 3, 5, 9] {
            let mut expected = vec![
                kana_to_romaji("\u{3071}\u{3074}"),
                kana_to_romaji("\u{3077}\u{307A}"),
                kana_to_romaji("\u{307D}\u{3071}"),
                kana_to_romaji("\u{306C}\u{306D}"),
            ];
            let mut rng = DetRng::derive(seed, oracle.item_idx as u64, "privileged_slot_order");
            rng.shuffle(&mut expected);
            let actual = solve_optimal_inputs(&item, &oracle, seed, true).expect("should solve");
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn solve_optimal_inputs_handles_only_optional_open_slots_without_panic() {
        let item = preview_item_with_slots(
            vec![
                kana_slot("s0", 0, false, "\u{3071}\u{3074}"),
                kana_slot("s1_opt", 1, true, "\u{3077}\u{307A}"),
            ],
            &["s0", "s1_opt"],
        );
        let mut oracle = fresh_oracle(0);
        oracle.filled_slots.insert(SlotId::new("s0"));

        let inputs = solve_optimal_inputs(&item, &oracle, 3, true).expect("should solve");
        assert_eq!(inputs, vec![kana_to_romaji("\u{3077}\u{307A}")]);
    }
}
