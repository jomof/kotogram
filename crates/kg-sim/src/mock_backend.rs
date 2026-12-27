//! Deterministic virtual-clock mock backend implementing `SimBackend` + `PrivilegedOracle`.
//!
//! Ready to swap behind the `SimBackend` trait for a real `kg-rpc` client/harness
//! adapter once `crates/kg-rpc` merges. Zero wall-clock reads.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use crate::clock::SECONDS_PER_DAY;
use crate::fixtures::{SymbolFixture, SymbolLp, SymbolSentence};
use crate::protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, EvidenceKind, FeedbackKind, LpId, LpKind,
    OracleSnapshot, OracleStageSnapshot, PrivilegedOracle, ProfileSummaryView, RequestId, RpcError,
    SessionNextResult, SessionRev, SimBackend, SimMode, SlotCue, StageCounts,
};

const DEFAULT_TICKET_LATENCY_SECS: u64 = 2 * 3_600;
const DEFAULT_TRANSFER_DELAY_SECS: u64 = SECONDS_PER_DAY;
const DEBT_PAUSE_THRESHOLD_MIN: f64 = 15.0;
const LAPSE_PAUSE_THRESHOLD: f64 = 0.45;
const REVIEW_MINUTES_PER_ITEM: f64 = 0.40;
const MAX_PROMPT_RETRIES_BEFORE_REPAIR: u8 = 3;

#[derive(Debug, Clone)]
struct LpState {
    introduced: bool,
    introduced_at_secs: u64,
    last_practiced_secs: u64,
    due_at_secs: u64,
    interval_secs: u64,
    durable: bool,
    holdout_served: bool,
    review_count: u64,
    error_count: u64,
}

impl Default for LpState {
    fn default() -> Self {
        Self {
            introduced: false,
            introduced_at_secs: 0,
            last_practiced_secs: 0,
            due_at_secs: 0,
            interval_secs: 6 * 3_600,
            durable: false,
            holdout_served: false,
            review_count: 0,
            error_count: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct SlotRuntime {
    lp_id: LpId,
    filled_text: Option<String>,
    first_attempt_recorded: bool,
    had_unaided_error: bool,
    hint_used: bool,
    retries: u8,
}

#[derive(Debug, Clone)]
struct ActivePrompt {
    sentence_id: String,
    context_signature: String,
    is_intro: bool,
    is_holdout_transfer: bool,
    required_register: Option<String>,
    corpus_fallback_active: bool,
    good_stopping_point: bool,
    slots: Vec<SlotRuntime>,
}

#[derive(Debug, Clone)]
struct PendingTicket {
    anchor_lp: LpId,
    ready_at_secs: u64,
    sentence_indices: Vec<usize>,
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

/// Deterministic mock backend supporting `FrozenOffline` and `CorpusGrowth` modes.
pub struct MockBackend {
    fixture: SymbolFixture,
    mode: SimMode,
    now_secs: u64,
    rev: SessionRev,
    lp_map: BTreeMap<LpId, SymbolLp>,
    lp_states: BTreeMap<LpId, LpState>,
    approved_flags: Vec<bool>,
    pending_tickets: Vec<PendingTicket>,
    active: Option<ActivePrompt>,
    active_seconds_total: u64,
    recent_outcomes: VecDeque<bool>,
    intro_counter: u64,
    last_served_sentence: Option<String>,
    ticket_latency_secs: u64,
    transfer_delay_secs: u64,
    stages: OracleStageSnapshot,
    idempotency_cache: HashMap<String, CacheEntry>,
}

impl MockBackend {
    pub fn new(fixture: SymbolFixture, mode: SimMode) -> Self {
        let mut lp_map = BTreeMap::new();
        let mut lp_states = BTreeMap::new();
        let mut stages = OracleStageSnapshot::default();

        for item in &fixture.lps {
            match item.kind {
                LpKind::Grammar => stages.grammar.total_lps += 1,
                LpKind::Vocab => stages.vocab.total_lps += 1,
                LpKind::Tail => stages.tail.total_lps += 1,
            }
            lp_map.insert(item.id.clone(), item.clone());
            lp_states.insert(item.id.clone(), LpState::default());
        }

        let approved_flags: Vec<bool> = fixture
            .sentences
            .iter()
            .map(|s| s.initially_approved)
            .collect();

        Self {
            fixture,
            mode,
            now_secs: 0,
            rev: SessionRev(0),
            lp_map,
            lp_states,
            approved_flags,
            pending_tickets: Vec::new(),
            active: None,
            active_seconds_total: 0,
            recent_outcomes: VecDeque::with_capacity(12),
            intro_counter: 0,
            last_served_sentence: None,
            ticket_latency_secs: DEFAULT_TICKET_LATENCY_SECS,
            transfer_delay_secs: DEFAULT_TRANSFER_DELAY_SECS,
            stages,
            idempotency_cache: HashMap::new(),
        }
    }

    pub fn with_ticket_latency_secs(mut self, secs: u64) -> Self {
        self.ticket_latency_secs = secs;
        self
    }

    pub fn with_transfer_delay_secs(mut self, secs: u64) -> Self {
        self.transfer_delay_secs = secs;
        self
    }

    pub fn now_secs(&self) -> u64 {
        self.now_secs
    }

    pub fn fixture_name(&self) -> &str {
        &self.fixture.name
    }

    fn stage_mut(&mut self, kind: LpKind) -> &mut StageCounts {
        match kind {
            LpKind::Grammar => &mut self.stages.grammar,
            LpKind::Vocab => &mut self.stages.vocab,
            LpKind::Tail => &mut self.stages.tail,
        }
    }

    fn check_rev(&self, expected: SessionRev) -> Result<(), RpcError> {
        if expected != self.rev {
            Err(RpcError::StaleSessionRev {
                expected,
                actual: self.rev,
            })
        } else {
            Ok(())
        }
    }

    fn lookup_cache_next(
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
            if let CachedReply::Next(rev, ref res) = entry.reply {
                self.stages.duplicate_req_replays += 1;
                return Ok(Some((rev, res.clone())));
            }
            return Err(RpcError::IdempotencyConflict {
                request_id: req_id.0.clone(),
            });
        }
        Ok(None)
    }

    fn lookup_cache_feedback(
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
            if let CachedReply::Feedback(rev, ref fb) = entry.reply {
                self.stages.duplicate_req_replays += 1;
                return Ok(Some((rev, fb.clone())));
            }
            return Err(RpcError::IdempotencyConflict {
                request_id: req_id.0.clone(),
            });
        }
        Ok(None)
    }

    fn prereqs_satisfied(&self, lp: &SymbolLp, admitted: &BTreeSet<LpId>) -> bool {
        if lp.prereqs.is_empty() {
            return true;
        }
        lp.prereqs
            .iter()
            .any(|bundle| bundle.iter().all(|req| admitted.contains(req)))
    }

    fn introduced_set(&self) -> BTreeSet<LpId> {
        self.lp_states
            .iter()
            .filter(|(_, st)| st.introduced)
            .map(|(id, _)| id.clone())
            .collect()
    }

    fn projected_debt_minutes(&self) -> f64 {
        let horizon = self.now_secs.saturating_add(7 * SECONDS_PER_DAY);
        let due_count = self
            .lp_states
            .values()
            .filter(|st| st.introduced && !st.durable && st.due_at_secs <= horizon)
            .count();
        (due_count as f64) * REVIEW_MINUTES_PER_ITEM
    }

    fn recent_lapse_rate(&self) -> f64 {
        if self.recent_outcomes.len() < 5 {
            return 0.0;
        }
        let errs = self.recent_outcomes.iter().filter(|ok| !**ok).count();
        (errs as f64) / (self.recent_outcomes.len() as f64)
    }

    fn record_recent(&mut self, ok: bool) {
        if self.recent_outcomes.len() >= 10 {
            self.recent_outcomes.pop_front();
        }
        self.recent_outcomes.push_back(ok);
    }

    fn promote_due_tickets(&mut self) {
        let now = self.now_secs;
        let mut remaining = Vec::new();
        for ticket in self.pending_tickets.drain(..) {
            if now >= ticket.ready_at_secs {
                let mut promoted_any = false;
                for idx in ticket.sentence_indices {
                    if idx < self.approved_flags.len() && !self.approved_flags[idx] {
                        self.approved_flags[idx] = true;
                        promoted_any = true;
                    }
                }
                if promoted_any {
                    self.stages.corpus_tickets_promoted += 1;
                }
            } else {
                remaining.push(ticket);
            }
        }
        self.pending_tickets = remaining;
    }

    fn has_approved_intro(&self, lp_id: &LpId) -> bool {
        self.fixture.sentences.iter().enumerate().any(|(idx, s)| {
            self.approved_flags[idx]
                && s.is_intro
                && !s.is_holdout_transfer
                && s.anchor_lp == *lp_id
        })
    }

    fn has_pending_ticket(&self, lp_id: &LpId) -> bool {
        self.pending_tickets.iter().any(|t| t.anchor_lp == *lp_id)
    }

    fn enqueue_ticket_for_lp(&mut self, lp_id: &LpId) -> bool {
        if self.has_pending_ticket(lp_id) {
            return false;
        }
        let indices: Vec<usize> = self
            .fixture
            .sentences
            .iter()
            .enumerate()
            .filter(|(idx, s)| {
                !self.approved_flags[*idx] && s.anchor_lp == *lp_id && !s.is_holdout_transfer
            })
            .map(|(idx, _)| idx)
            .collect();
        if indices.is_empty() {
            return false;
        }
        self.pending_tickets.push(PendingTicket {
            anchor_lp: lp_id.clone(),
            ready_at_secs: self.now_secs.saturating_add(self.ticket_latency_secs),
            sentence_indices: indices,
        });
        self.stages.corpus_tickets_enqueued += 1;
        true
    }

    fn all_durable(&self) -> bool {
        !self.lp_states.is_empty() && self.lp_states.values().all(|st| st.durable)
    }

    fn build_prompt_view(&self, active: &ActivePrompt) -> BlindPromptView {
        let mut intro_examples = Vec::new();
        if active.is_intro {
            for slot in &active.slots {
                if let Some(lp) = self.lp_map.get(&slot.lp_id) {
                    intro_examples.push((lp.cue_symbol.clone(), lp.canonical_input.clone()));
                }
            }
        }
        let slots = active
            .slots
            .iter()
            .enumerate()
            .map(|(idx, sr)| {
                let lp = &self.lp_map[&sr.lp_id];
                SlotCue {
                    slot_index: idx,
                    cue_symbol: lp.cue_symbol.clone(),
                    filled_text: sr.filled_text.clone(),
                    required_register: lp.register_required.clone(),
                }
            })
            .collect();

        BlindPromptView {
            prompt_id: active.sentence_id.clone(),
            context_signature: active.context_signature.clone(),
            is_intro: active.is_intro,
            intro_examples,
            slots,
            required_register: active.required_register.clone(),
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        }
    }

    fn activate_sentence(
        &mut self,
        s: SymbolSentence,
        corpus_fallback_active: bool,
        good_stopping_point: bool,
    ) -> BlindPromptView {
        if s.is_intro {
            if let Some(lp) = self.lp_map.get(&s.anchor_lp) {
                let kind = lp.kind;
                let st = self.lp_states.entry(s.anchor_lp.clone()).or_default();
                if !st.introduced {
                    st.introduced = true;
                    st.introduced_at_secs = self.now_secs;
                    st.last_practiced_secs = self.now_secs;
                    st.due_at_secs = self.now_secs.saturating_add(6 * 3_600);
                    let sc = self.stage_mut(kind);
                    sc.reached_lps += 1;
                }
                self.stage_mut(kind).intro += 1;
                self.intro_counter += 1;
            }
        }
        if corpus_fallback_active {
            self.stages.corpus_fallback_serves += 1;
        }
        if good_stopping_point {
            self.stages.good_stopping_cues += 1;
        }

        let slots = s
            .slot_lps
            .iter()
            .map(|id| SlotRuntime {
                lp_id: id.clone(),
                filled_text: None,
                first_attempt_recorded: false,
                had_unaided_error: false,
                hint_used: false,
                retries: 0,
            })
            .collect();

        self.last_served_sentence = Some(s.id.clone());
        let active = ActivePrompt {
            sentence_id: s.id,
            context_signature: s.context_signature,
            is_intro: s.is_intro,
            is_holdout_transfer: s.is_holdout_transfer,
            required_register: s.required_register,
            corpus_fallback_active,
            good_stopping_point,
            slots,
        };
        let view = self.build_prompt_view(&active);
        self.active = Some(active);
        view
    }

    fn pick_next_prompt(&mut self) -> Result<SessionNextResult, RpcError> {
        if self.fixture.sentences.is_empty() {
            return Err(RpcError::MisconfiguredEmptyCorpus(format!(
                "fixture '{}' has zero approved sentences and no generator",
                self.fixture.name
            )));
        }

        if let Some(ref active) = self.active {
            return Ok(SessionNextResult::Prompt(self.build_prompt_view(active)));
        }

        if self.all_durable() {
            return Ok(SessionNextResult::SessionComplete {
                reason: "all_edition_obligations_durable".to_string(),
            });
        }

        let debt_min = self.projected_debt_minutes();
        let lapse_rate = self.recent_lapse_rate();
        let pause_intros =
            debt_min > DEBT_PAUSE_THRESHOLD_MIN || lapse_rate >= LAPSE_PAUSE_THRESHOLD;
        if pause_intros {
            self.stages.debt_damping_pauses += 1;
        }

        // 1. Check delayed holdout transfer probes (strictly after delay window!).
        let transfer_delay = self.transfer_delay_secs;
        let now = self.now_secs;
        let ready_holdout = self
            .fixture
            .sentences
            .iter()
            .enumerate()
            .find(|(idx, s)| {
                if !self.approved_flags[*idx] || !s.is_holdout_transfer {
                    return false;
                }
                if let Some(st) = self.lp_states.get(&s.anchor_lp) {
                    st.introduced
                        && !st.durable
                        && now >= st.last_practiced_secs.saturating_add(transfer_delay)
                } else {
                    false
                }
            })
            .map(|(_, s)| s.clone());

        if let Some(holdout) = ready_holdout {
            if let Some(st) = self.lp_states.get_mut(&holdout.anchor_lp) {
                st.holdout_served = true;
            }
            return Ok(SessionNextResult::Prompt(self.activate_sentence(
                holdout,
                false,
                pause_intros,
            )));
        }

        // 2. Gather unlocked unintroduced LPs.
        let admitted = self.introduced_set();
        let mut unlocked_new: Vec<SymbolLp> = self
            .lp_map
            .values()
            .filter(|lp| {
                !self.lp_states[&lp.id].introduced && self.prereqs_satisfied(lp, &admitted)
            })
            .cloned()
            .collect();

        // Sort by tail fairness (every 3rd intro prioritizes Tail), then utility desc, then ID.
        let prefer_tail = self.intro_counter > 0 && self.intro_counter % 3 == 2;
        unlocked_new.sort_by(|a, b| {
            let a_tail = a.kind == LpKind::Tail;
            let b_tail = b.kind == LpKind::Tail;
            if prefer_tail && a_tail != b_tail {
                return b_tail.cmp(&a_tail);
            }
            b.utility
                .partial_cmp(&a.utility)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut enqueued_waiting = false;
        if !pause_intros {
            for candidate in &unlocked_new {
                if self.has_approved_intro(&candidate.id) {
                    if let Some(intro) = self
                        .fixture
                        .sentences
                        .iter()
                        .enumerate()
                        .find(|(idx, s)| {
                            self.approved_flags[*idx]
                                && s.is_intro
                                && !s.is_holdout_transfer
                                && s.anchor_lp == candidate.id
                        })
                        .map(|(_, s)| s.clone())
                    {
                        return Ok(SessionNextResult::Prompt(
                            self.activate_sentence(intro, false, false),
                        ));
                    }
                } else if self.mode == SimMode::CorpusGrowth {
                    let _ = self.enqueue_ticket_for_lp(&candidate.id);
                    enqueued_waiting = true;
                }
            }
        }

        // 3. Due review for an already-introduced non-durable LP.
        let mut due_lps: Vec<LpId> = self
            .lp_states
            .iter()
            .filter(|(_, st)| st.introduced && !st.durable && st.due_at_secs <= now)
            .map(|(id, _)| id.clone())
            .collect();
        due_lps.sort_by_key(|id| self.lp_states[id].due_at_secs);

        for lp_id in due_lps {
            if let Some(rev_s) = self.find_approved_review(&lp_id) {
                return Ok(SessionNextResult::Prompt(self.activate_sentence(
                    rev_s,
                    enqueued_waiting,
                    pause_intros,
                )));
            }
        }

        // 4. Fail fast on true structural deadlocks (unsatisfiable AND/OR cycle or missing prereq)
        //    so forced-deadlock fixtures emit a minimal reproducer instead of spinning forever on
        //    consolidation of an already-introduced root LP.
        if unlocked_new.is_empty() && self.pending_tickets.is_empty() && !self.all_durable() {
            let blockers = self.diagnose_blockers();
            if !blockers.is_empty() {
                let blocker_lps: Vec<LpId> = blockers.iter().map(|b| b.lp_id.clone()).collect();
                let first = &blockers[0];
                return Ok(SessionNextResult::Deadlock {
                    reason: format!("deadlock: {} ({})", first.reason, first.lp_id),
                    blocker_lps,
                });
            }
        }

        // 5. Non-blocking fallback consolidation (either waiting on async corpus ticket,
        //    debt-paused, or consolidating until delayed transfer window opens).
        let mut consol_lps: Vec<LpId> = self
            .lp_states
            .iter()
            .filter(|(_, st)| st.introduced)
            .map(|(id, _)| id.clone())
            .collect();
        consol_lps.sort_by_key(|id| {
            let st = &self.lp_states[id];
            (st.durable, st.last_practiced_secs)
        });
        for lp_id in consol_lps {
            if let Some(s) = self.find_approved_review(&lp_id) {
                let good_stop = !enqueued_waiting && pause_intros;
                return Ok(SessionNextResult::Prompt(self.activate_sentence(
                    s,
                    enqueued_waiting,
                    good_stop,
                )));
            }
        }

        // 5. If nothing is introduced yet and we have no approved intro:
        if enqueued_waiting {
            self.stages.idle_cues += 1;
            return Ok(SessionNextResult::IdleNoContent {
                reason: "waiting_on_async_corpus_ticket".to_string(),
                suggested_fallback: "consolidation_paused_until_ticket_ready".to_string(),
            });
        }

        // 6. Real deadlock (e.g., unsatisfiable AND/OR cycle, missing prereq, or offline supply gap).
        let blockers = self.diagnose_blockers();
        let blocker_lps: Vec<LpId> = blockers.iter().map(|b| b.lp_id.clone()).collect();
        let reason = if let Some(first) = blockers.first() {
            format!("deadlock: {} ({})", first.reason, first.lp_id)
        } else {
            "deadlock: no_progress_possible".to_string()
        };
        Ok(SessionNextResult::Deadlock {
            reason,
            blocker_lps,
        })
    }

    fn find_approved_review(&self, lp_id: &LpId) -> Option<SymbolSentence> {
        let mut candidates: Vec<&SymbolSentence> = self
            .fixture
            .sentences
            .iter()
            .enumerate()
            .filter(|(idx, s)| {
                self.approved_flags[*idx]
                    && !s.is_holdout_transfer
                    && !s.is_intro
                    && s.anchor_lp == *lp_id
            })
            .map(|(_, s)| s)
            .collect();
        if candidates.is_empty() {
            candidates = self
                .fixture
                .sentences
                .iter()
                .enumerate()
                .filter(|(idx, s)| {
                    self.approved_flags[*idx] && !s.is_holdout_transfer && s.anchor_lp == *lp_id
                })
                .map(|(_, s)| s)
                .collect();
        }
        if candidates.is_empty() {
            return None;
        }
        candidates
            .iter()
            .find(|s| self.last_served_sentence.as_deref() != Some(s.id.as_str()))
            .copied()
            .or_else(|| candidates.first().copied())
            .cloned()
    }

    fn apply_outcome_to_lp(
        &mut self,
        lp_id: &LpId,
        is_holdout: bool,
        ev: EvidenceKind,
        first_attempt: bool,
    ) {
        let kind = match self.lp_map.get(lp_id) {
            Some(lp) => lp.kind,
            None => return,
        };
        let now = self.now_secs;

        match ev {
            EvidenceKind::UnaidedCorrect => {
                if first_attempt {
                    if is_holdout {
                        self.stage_mut(kind).unaided_delayed_transfer_ok += 1;
                    } else {
                        self.stage_mut(kind).first_attempt_ok += 1;
                    }
                }
                let st = self.lp_states.entry(lp_id.clone()).or_default();
                let was_durable = st.durable;
                st.last_practiced_secs = now;
                st.review_count += 1;
                st.interval_secs = (st.interval_secs.saturating_mul(2)).min(14 * SECONDS_PER_DAY);
                st.due_at_secs = now.saturating_add(st.interval_secs);
                if is_holdout && first_attempt {
                    st.durable = true;
                }
                let became_durable = !was_durable && st.durable;
                if became_durable {
                    self.stage_mut(kind).durable_lps += 1;
                }
                self.record_recent(true);
            }
            EvidenceKind::UnaidedError => {
                if first_attempt {
                    if is_holdout {
                        self.stage_mut(kind).unaided_delayed_transfer_err += 1;
                    } else {
                        self.stage_mut(kind).first_attempt_err += 1;
                    }
                }
                let st = self.lp_states.entry(lp_id.clone()).or_default();
                st.last_practiced_secs = now;
                st.review_count += 1;
                st.error_count += 1;
                st.interval_secs = 2 * 3_600;
                st.due_at_secs = now.saturating_add(st.interval_secs);
                self.record_recent(false);
            }
            EvidenceKind::AssistedOrHint => {
                self.stage_mut(kind).assisted += 1;
                let st = self.lp_states.entry(lp_id.clone()).or_default();
                st.last_practiced_secs = now;
                st.review_count += 1;
                st.interval_secs = 4 * 3_600;
                st.due_at_secs = now.saturating_add(st.interval_secs);
                self.record_recent(false);
            }
            EvidenceKind::AbstainUnseenAlt => {
                self.stage_mut(kind).abstain_unseen_alt += 1;
                // Neutral: no penalty and no SRS interval change.
            }
            EvidenceKind::ExposedOnly | EvidenceKind::Unobserved => {}
        }
    }

    fn is_lone_fragment(raw: &str) -> bool {
        let trimmed = raw.trim();
        matches!(
            trimmed,
            "wo" | "wa" | "ga" | "ni" | "de" | "o" | "no" | "to"
        )
    }

    fn current_filled_snapshot(active: &ActivePrompt) -> Vec<(usize, String)> {
        active
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.filled_text.clone().map(|t| (i, t)))
            .collect()
    }
}

impl SimBackend for MockBackend {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let fp = "session.next".to_string();
        if let Some(hit) = self.lookup_cache_next(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;
        self.promote_due_tickets();
        let res = self.pick_next_prompt()?;
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Next(self.rev, res.clone()),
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
        let fp = format!("attempt.apply:{input_romaji}");
        if let Some(hit) = self.lookup_cache_feedback(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;
        let fb = BlindFeedbackView {
            prompt_id: active.sentence_id.clone(),
            filled_slots: Self::current_filled_snapshot(active),
            completed: false,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: vec![],
            evidence_recorded: vec![],
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        };
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Feedback(self.rev, fb.clone()),
            },
        );
        Ok((self.rev, fb))
    }

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let cleaned = input_romaji.trim().to_ascii_lowercase();
        let fp = format!("attempt.submit:{cleaned}");
        if let Some(hit) = self.lookup_cache_feedback(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;
        self.active_seconds_total = self.active_seconds_total.saturating_add(12);

        let mut active = self
            .active
            .take()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;

        let mut evidence_recorded = Vec::new();
        let mut accepted_this_turn = false;
        let mut duplicate_noop = false;
        let mut lone_fragment_rejected = false;
        let mut register_mismatch = false;
        let mut repair_reveal = Vec::new();

        // Check duplicate fill of an already-filled slot (no-op, zero double credit).
        let already_filled_match = active
            .slots
            .iter()
            .any(|sr| sr.filled_text.as_deref() == Some(cleaned.as_str()));

        if already_filled_match {
            duplicate_noop = true;
            self.stages.duplicate_slot_noops += 1;
        } else if Self::is_lone_fragment(&cleaned) {
            lone_fragment_rejected = true;
            self.stages.lone_fragment_rejects += 1;
            if let Some(sr) = active.slots.iter_mut().find(|s| s.filled_text.is_none()) {
                let first = !sr.first_attempt_recorded;
                sr.first_attempt_recorded = true;
                sr.had_unaided_error = true;
                sr.retries += 1;
                let lp_id = sr.lp_id.clone();
                evidence_recorded.push(EvidenceKind::UnaidedError);
                self.apply_outcome_to_lp(
                    &lp_id,
                    active.is_holdout_transfer,
                    EvidenceKind::UnaidedError,
                    first,
                );
            }
        } else {
            // Try out-of-order match against ANY unfilled slot.
            let mut matched_idx = None;
            let mut reg_mismatch_idx = None;
            for (idx, sr) in active.slots.iter().enumerate() {
                if sr.filled_text.is_some() {
                    continue;
                }
                let lp = &self.lp_map[&sr.lp_id];
                if lp.canonical_input == cleaned {
                    matched_idx = Some(idx);
                    break;
                }
                if lp.alternate_input.as_deref() == Some(cleaned.as_str()) {
                    let strict_reg = active
                        .required_register
                        .as_deref()
                        .or(lp.register_required.as_deref())
                        .is_some();
                    if strict_reg {
                        reg_mismatch_idx = Some(idx);
                    } else {
                        matched_idx = Some(idx);
                        break;
                    }
                }
            }

            if let Some(idx) = matched_idx {
                let sr = &mut active.slots[idx];
                let lp_id = sr.lp_id.clone();
                let first = !sr.first_attempt_recorded;
                sr.filled_text = Some(cleaned.clone());
                accepted_this_turn = true;
                let ev = if sr.hint_used {
                    EvidenceKind::AssistedOrHint
                } else {
                    EvidenceKind::UnaidedCorrect
                };
                // Retry-laundering guard: if this slot previously recorded UnaidedError,
                // keep `first_attempt_recorded = true` and do NOT credit first_attempt_ok!
                let credit_first = first && !sr.had_unaided_error;
                sr.first_attempt_recorded = true;
                evidence_recorded.push(ev);
                if credit_first || (ev == EvidenceKind::UnaidedCorrect && !sr.had_unaided_error) {
                    self.apply_outcome_to_lp(&lp_id, active.is_holdout_transfer, ev, credit_first);
                }
            } else if let Some(idx) = reg_mismatch_idx {
                register_mismatch = true;
                self.stages.register_mismatches += 1;
                let sr = &mut active.slots[idx];
                let first = !sr.first_attempt_recorded;
                sr.first_attempt_recorded = true;
                sr.had_unaided_error = true;
                sr.retries += 1;
                let lp_id = sr.lp_id.clone();
                evidence_recorded.push(EvidenceKind::UnaidedError);
                self.apply_outcome_to_lp(
                    &lp_id,
                    active.is_holdout_transfer,
                    EvidenceKind::UnaidedError,
                    first,
                );
            } else if let Some(sr) = active.slots.iter_mut().find(|s| s.filled_text.is_none()) {
                let first = !sr.first_attempt_recorded;
                sr.first_attempt_recorded = true;
                sr.had_unaided_error = true;
                sr.retries += 1;
                let lp_id = sr.lp_id.clone();
                let exhausted = sr.retries >= MAX_PROMPT_RETRIES_BEFORE_REPAIR;
                evidence_recorded.push(EvidenceKind::UnaidedError);
                self.apply_outcome_to_lp(
                    &lp_id,
                    active.is_holdout_transfer,
                    EvidenceKind::UnaidedError,
                    first,
                );
                if exhausted {
                    let lp = &self.lp_map[&lp_id];
                    repair_reveal.push((lp.cue_symbol.clone(), lp.canonical_input.clone()));
                    sr.filled_text = Some(lp.canonical_input.clone());
                }
            }
        }

        let completed = active.slots.iter().all(|s| s.filled_text.is_some());
        let fb = BlindFeedbackView {
            prompt_id: active.sentence_id.clone(),
            filled_slots: Self::current_filled_snapshot(&active),
            completed,
            accepted_this_turn,
            duplicate_noop,
            lone_fragment_rejected,
            register_mismatch,
            hint_reveal: None,
            repair_reveal,
            evidence_recorded,
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        };

        if !completed {
            self.active = Some(active);
        }

        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Feedback(self.rev, fb.clone()),
            },
        );
        Ok((self.rev, fb))
    }

    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = "session.hint".to_string();
        if let Some(hit) = self.lookup_cache_feedback(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;
        self.active_seconds_total = self.active_seconds_total.saturating_add(5);

        let mut active = self
            .active
            .take()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;

        let mut hint_reveal = None;
        let mut evidence_recorded = Vec::new();
        if let Some(sr) = active.slots.iter_mut().find(|s| s.filled_text.is_none()) {
            sr.hint_used = true;
            let first = !sr.first_attempt_recorded;
            sr.first_attempt_recorded = true;
            let lp_id = sr.lp_id.clone();
            let lp = &self.lp_map[&lp_id];
            hint_reveal = Some((lp.cue_symbol.clone(), lp.canonical_input.clone()));
            evidence_recorded.push(EvidenceKind::AssistedOrHint);
            self.apply_outcome_to_lp(
                &lp_id,
                active.is_holdout_transfer,
                EvidenceKind::AssistedOrHint,
                first,
            );
        }

        let fb = BlindFeedbackView {
            prompt_id: active.sentence_id.clone(),
            filled_slots: Self::current_filled_snapshot(&active),
            completed: false,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal,
            repair_reveal: vec![],
            evidence_recorded,
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        };
        self.active = Some(active);
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Feedback(self.rev, fb.clone()),
            },
        );
        Ok((self.rev, fb))
    }

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = "session.give_up".to_string();
        if let Some(hit) = self.lookup_cache_feedback(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;
        self.active_seconds_total = self.active_seconds_total.saturating_add(5);

        let mut active = self
            .active
            .take()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;

        let mut repair_reveal = Vec::new();
        let mut evidence_recorded = Vec::new();
        let mut unfilled_updates = Vec::new();

        for sr in &mut active.slots {
            if sr.filled_text.is_none() {
                let first = !sr.first_attempt_recorded;
                sr.first_attempt_recorded = true;
                sr.had_unaided_error = true;
                let lp = &self.lp_map[&sr.lp_id];
                repair_reveal.push((lp.cue_symbol.clone(), lp.canonical_input.clone()));
                sr.filled_text = Some(lp.canonical_input.clone());
                unfilled_updates.push((sr.lp_id.clone(), first));
                evidence_recorded.push(EvidenceKind::UnaidedError);
            }
        }
        for (lp_id, first) in unfilled_updates {
            self.apply_outcome_to_lp(
                &lp_id,
                active.is_holdout_transfer,
                EvidenceKind::UnaidedError,
                first,
            );
        }

        let fb = BlindFeedbackView {
            prompt_id: active.sentence_id,
            filled_slots: active
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.filled_text.clone().map(|t| (i, t)))
                .collect(),
            completed: true,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal,
            evidence_recorded,
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        };
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Feedback(self.rev, fb.clone()),
            },
        );
        Ok((self.rev, fb))
    }

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let fp = "session.resume".to_string();
        if let Some(hit) = self.lookup_cache_next(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;
        self.promote_due_tickets();
        let res = if let Some(ref active) = self.active {
            SessionNextResult::Prompt(self.build_prompt_view(active))
        } else {
            self.pick_next_prompt()?
        };
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Next(self.rev, res.clone()),
            },
        );
        Ok((self.rev, res))
    }

    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let fp = format!("feedback.submit:{kind:?}");
        if let Some(hit) = self.lookup_cache_feedback(req_id, &fp)? {
            return Ok(hit);
        }
        self.check_rev(expected_rev)?;

        let active = self
            .active
            .take()
            .ok_or_else(|| RpcError::InvalidRequest("no active prompt".to_string()))?;

        let mut evidence_recorded = Vec::new();
        let completed = matches!(kind, FeedbackKind::ChallengeUnseenAlt);
        if completed {
            for sr in &active.slots {
                if sr.filled_text.is_none() {
                    evidence_recorded.push(EvidenceKind::AbstainUnseenAlt);
                    self.apply_outcome_to_lp(
                        &sr.lp_id,
                        active.is_holdout_transfer,
                        EvidenceKind::AbstainUnseenAlt,
                        false,
                    );
                }
            }
        } else {
            self.active = Some(active.clone());
        }

        let filled_slots = Self::current_filled_snapshot(&active);
        let fb = BlindFeedbackView {
            prompt_id: active.sentence_id,
            filled_slots,
            completed,
            accepted_this_turn: false,
            duplicate_noop: false,
            lone_fragment_rejected: false,
            register_mismatch: false,
            hint_reveal: None,
            repair_reveal: vec![],
            evidence_recorded,
            corpus_fallback_active: active.corpus_fallback_active,
            good_stopping_point: active.good_stopping_point,
            surface: None,
        };
        self.rev = SessionRev(self.rev.0 + 1);
        self.idempotency_cache.insert(
            req_id.0.clone(),
            CacheEntry {
                fingerprint: fp,
                reply: CachedReply::Feedback(self.rev, fb.clone()),
            },
        );
        Ok((self.rev, fb))
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        let total = self.lp_states.len().max(1);
        let durable = self.lp_states.values().filter(|s| s.durable).count();
        let introduced = self.lp_states.values().filter(|s| s.introduced).count();
        let pending_reviews = self
            .lp_states
            .values()
            .filter(|s| s.introduced && !s.durable && s.due_at_secs <= self.now_secs)
            .count();
        let debt = self.projected_debt_minutes();
        let paused =
            debt > DEBT_PAUSE_THRESHOLD_MIN || self.recent_lapse_rate() >= LAPSE_PAUSE_THRESHOLD;
        let level_display = (((durable as f64) / (total as f64)) * 100.0).floor() as u32;

        Ok(ProfileSummaryView {
            completed_durable_count: durable,
            introduced_count: introduced,
            pending_reviews,
            projected_debt_minutes: debt,
            active_seconds_total: self.active_seconds_total,
            new_intros_paused_for_debt: paused,
            level_display,
        })
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        if new_now_secs > self.now_secs {
            self.now_secs = new_now_secs;
            self.promote_due_tickets();
        }
        Ok(())
    }
}

impl PrivilegedOracle for MockBackend {
    fn oracle_snapshot(&self) -> OracleSnapshot {
        let all_lp_ids: Vec<LpId> = self.lp_map.keys().cloned().collect();
        let lp_kinds: Vec<(LpId, LpKind)> = self
            .lp_map
            .values()
            .map(|lp| (lp.id.clone(), lp.kind))
            .collect();
        let introduced_lps: Vec<LpId> = self
            .lp_states
            .iter()
            .filter(|(_, s)| s.introduced)
            .map(|(id, _)| id.clone())
            .collect();
        let durable_lps: Vec<LpId> = self
            .lp_states
            .iter()
            .filter(|(_, s)| s.durable)
            .map(|(id, _)| id.clone())
            .collect();
        let prereq_bundles: Vec<(LpId, Vec<Vec<LpId>>)> = self
            .lp_map
            .values()
            .map(|lp| (lp.id.clone(), lp.prereqs.clone()))
            .collect();
        let active_optimal_inputs = self
            .active
            .as_ref()
            .map(|a| {
                a.slots
                    .iter()
                    .filter(|s| s.filled_text.is_none())
                    .map(|s| self.lp_map[&s.lp_id].canonical_input.clone())
                    .collect()
            })
            .unwrap_or_default();

        let next_ticket = self.pending_tickets.iter().map(|t| t.ready_at_secs).min();
        let next_holdout = self
            .lp_states
            .values()
            .filter(|s| s.introduced && !s.durable)
            .map(|s| {
                s.last_practiced_secs
                    .saturating_add(self.transfer_delay_secs)
            })
            .min();
        let next_ready_secs = match (next_ticket, next_holdout) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        OracleSnapshot {
            total_lps: self.lp_map.len(),
            all_lp_ids,
            lp_kinds,
            introduced_lps,
            durable_lps,
            prereq_bundles,
            active_optimal_inputs,
            pending_ticket_count: self.pending_tickets.len(),
            next_ready_secs,
            stage_snapshot: self.stages.clone(),
        }
    }

    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis> {
        if self.fixture.sentences.is_empty() {
            return self
                .lp_map
                .keys()
                .map(|id| BlockerDiagnosis {
                    lp_id: id.clone(),
                    reason: "empty_corpus_misconfig".to_string(),
                    related_lps: vec![],
                })
                .collect();
        }

        // Monotone fixed point over AND/OR prerequisite bundles starting from introduced LPs.
        let mut admitted = self.introduced_set();
        loop {
            let mut added = false;
            for lp in self.lp_map.values() {
                if admitted.contains(&lp.id) {
                    continue;
                }
                if self.prereqs_satisfied(lp, &admitted)
                    && (self.has_approved_intro(&lp.id) || self.mode == SimMode::CorpusGrowth)
                {
                    admitted.insert(lp.id.clone());
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let blocked: BTreeSet<LpId> = self
            .lp_map
            .keys()
            .filter(|id| !admitted.contains(*id))
            .cloned()
            .collect();

        let mut diagnoses = Vec::new();
        for lp_id in &blocked {
            let lp = &self.lp_map[lp_id];
            let missing_refs: Vec<LpId> = lp
                .prereqs
                .iter()
                .flat_map(|b| b.iter())
                .filter(|r| !self.lp_map.contains_key(*r))
                .cloned()
                .collect();

            if !missing_refs.is_empty() {
                diagnoses.push(BlockerDiagnosis {
                    lp_id: lp_id.clone(),
                    reason: "missing_prereq".to_string(),
                    related_lps: missing_refs,
                });
                continue;
            }

            if self.prereqs_satisfied(lp, &admitted) && !self.has_approved_intro(lp_id) {
                diagnoses.push(BlockerDiagnosis {
                    lp_id: lp_id.clone(),
                    reason: "missing_approved_sentence".to_string(),
                    related_lps: vec![],
                });
                continue;
            }

            let cyclic_deps: Vec<LpId> = lp
                .prereqs
                .iter()
                .flat_map(|b| b.iter())
                .filter(|r| blocked.contains(*r))
                .cloned()
                .collect();
            diagnoses.push(BlockerDiagnosis {
                lp_id: lp_id.clone(),
                reason: "unsatisfiable_and_or_cycle".to_string(),
                related_lps: cyclic_deps,
            });
        }

        diagnoses
    }
}
