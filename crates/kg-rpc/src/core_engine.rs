use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use kg_contracts::{
    build_legacy_crosswalk_aliases, ClockTick as ContractClockTick, Command, CommandEnvelope,
    EditionId, EditionRef, Event, EvidenceChannel, FixtureKind, JlptBand, LpId, PromptId, Reducer,
    RegisterFormality, RequestId, Seed, SessionRev, StudyActivityMode, VocabEvidenceKind,
    VocabItemId, VocabQuizKind, LEGACY_ID_CROSSWALK_ALIASES,
};
use kg_core::{
    CoreEngine, PromptCatalog, PromptSpec, SessionState, VocabCatalog, VocabGradeOutcome,
    VocabItemSpec, grade_vocab_input, symbolic_smoke_catalog, symbolic_vocab_catalog,
};
use kg_grade::{
    ASSISTED_PARTIAL_CREDIT_BPS, AttemptDiff, CreditTier, EvidenceKind as GradeEvidenceKind,
    FULL_ONE_SHOT_CREDIT_BPS, GradeSession, HostStemPartial, ITERATIVE_PARTIAL_CREDIT_BPS,
    LpId as GradeLpId, LpSpanBinding, Realization, RealizationId, RealizationLattice, Register,
    RegisterPolicy, SentenceAlternative, SessionStatus, SlotId, SlotSpec, TurnOutcome,
    collect_accepted_hiragana_slot_paths_with_alts, diff_attempt_against_slot_paths,
    normalize_attempt_with_lattice_and_alts, to_hiragana,
};
use kg_schedule::{
    ActiveLp, CandidateNewLp, ClockTick as ScheduleClockTick, ConfusableSiblingState,
    ConfusableStatus, ConsolidationReason, DEFAULT_CONTEXTUAL_EXPECTED_ACTIVE_SECS,
    DEFAULT_DESIRED_RETENTION, DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD, DEFAULT_T_MIN_SAME_DAY_SECS,
    DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS, DebtBudget, DualTrackIngestor, DueDebtItem, EvidenceEvent,
    EvidenceKind as ScheduleEvidenceKind, Fsrs7, IngestionOutcome,
    InterleaveConfig, InterleaveVocabInput, LevelBreakdown, LevelLpInput, LevelProgress,
    LpMacroKind, LpRecord, MasteryConfig, MasteryObservation, MasteryState, MasteryStatus,
    NeighborRecheckCandidate, PLACEMENT_INCIDENTAL_VERIFY_MIN_AGE_SECS, PlacementEvidenceKind,
    Rating, ScheduledAction, Scheduler, SelectorConfig, StabilitySnapshot, TailFairnessCursor,
    VocabCadenceMeta, VocabConfusableGuard, VocabSelectionInput, build_placed_lp_record,
    compute_level_breakdown, confusable_spacing_until, is_blocked_by_confusable_spacing,
    project_7d_debt_minutes_iter, select_action_with_tie_ranks, select_interleaved_vocab_action_with_tail_cursor_and_tie_ranks,
    select_neighbor_rechecks, select_vocab_action_with_tail_cursor_and_tie_ranks,
};
use kg_store::{
    EvidenceKind as StoreEvidenceKind, LearnerEventPayload, LpEvidenceRecord, LpEvidenceSummary,
    ProfileProjection, StoredEvent,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::engine::{
    CORE_BOOST_DAILY_NEW_ACTION, EngineCommand, EngineError, EngineOutput, SessionEngine,
    decode_boost_daily_new_arg_with_floor, encode_boost_daily_new_arg_with_floor,
    events_since_last_reset, format_turn_id, ticket_matches_turn,
};
use crate::guidance::{
    CueKind, Guidance, GuidanceView, WalkCue, WalkCueKind, build_guidance,
    is_last_open_target_slot, walk_guidance,
};
use crate::turn_reward::{TurnRewardLpInput, project_turn_reward_inner, truncate_chars};
use crate::pack::{
    AnswerGlossPart, LoadedPreviewPack, PackLoadError, PreviewPackLabels, RubySegment,
    SelfTeachExample, TeachExampleParts, load_preview_pack, parse_preview_pack_bytes,
    validate_vocab_items,
};
use crate::placement::{
    ActivePlacementDeal, PLACEMENT_ACTION_COMPLETED, PLACEMENT_ACTION_DEAL,
    PLACEMENT_ACTION_EXITED, PLACEMENT_ACTION_INPUT, PLACEMENT_ACTION_OFFER_DISMISSED,
    PLACEMENT_ACTION_STARTED, PLACEMENT_ACTION_TURN_RECORDED, PLACEMENT_DISMISS_COOLDOWN_SECS,
    PLACEMENT_RERUN_CONFIRM_THRESHOLD, PlacedItemMeta, PlacementCompletedPayload,
    PlacementCurriculum, PlacementDealPayload, PlacementDomain, PlacementExitedPayload,
    PlacementInputPayload, PlacementOfferDismissedPayload, PlacementProfileState,
    PlacementPromptInput, PlacementRunState, PlacementStartedPayload, PlacementTurnRecordedPayload,
};
use crate::protocol::{
    ClientCapabilities, ClientGradingMode, FeedbackKind, FlushActionKind, FlushBatchAction,
    SessionMode,
};
use crate::vocab_rpc::{
    ACTION_VOCAB_DEAL, ACTION_VOCAB_GRADED, VOCAB_ASSISTED_SCORE_DELTA, VocabReplayAccumulator,
    VocabSessionState, build_pre_close_vocab_prompt_json, canonical_vocab_reading,
    current_vocab_credit_bps, decode_vocab_deal, decode_vocab_graded, handle_set_activity_mode,
    handle_vocab_feedback, handle_vocab_give_up, handle_vocab_hint, handle_vocab_input,
    handle_vocab_next_empty, handle_vocab_next_spec_for_served_count,
    replay_vocab_into_dual_ingestor_with_meta_and_aliases, vocab_answer_glosses, vocab_answer_ruby,
    vocab_cues,
};

const CORE_JOURNAL_PREFIX: &str = "\x1ekg_core_v1:";
const CORE_DEAL_ACTION: &str = "core_deal";
const CORE_SELECTION_META_ACTION: &str = "core:selection_meta";
pub(crate) const CORE_PREFETCH_BATCH_ACTION: &str = "core:prefetch_batch";
pub(crate) const CORE_FLUSH_ACTION_ACK: &str = "core:flush_action_ack";
const CORE_CORPUS_WAIT_ACTION: &str = "corpus_wait";
const CORE_CORPUS_MISCONFIG_ACTION: &str = "corpus_misconfigured";
const MAX_RECENT_DEALS_HISTORY: usize = 32;
const MAX_ISSUED_BATCHES_PER_SESSION: usize = 16;
const MAX_COMMITTED_ACTION_IDS_PER_SESSION: usize = 512;
const MAX_PREFETCH_BATCH_JSON_BYTES: usize = 512 * 1024;
const MAX_FLUSH_ACTIONS_PER_CALL: usize = 64;
const ADMIN_RECENT_DEALS_LIMIT: usize = 10;
const MAX_TRIED_ATTEMPTS: usize = 5;
const MAX_LIVE_CORPUS_CO_TARGETS: usize = 2;
const LEECH_RETEACH_THRESHOLD: u32 = 2;
const MAX_OFF_TARGET_CUE_STEP: u8 = 3;
const MAX_LEECH_BACKOFF_SECS: i64 = 86_400;
const DEFAULT_DAILY_BUDGET_MIN: f64 = 15.0;
const DEFAULT_LAPSE_COST_MULTIPLIER: f64 = 1.0;
const DEFAULT_EXPECTED_ACTIVE_SECS: f64 = DEFAULT_CONTEXTUAL_EXPECTED_ACTIVE_SECS;
const LAPSE_PRIOR_RATE: f64 = 0.10;
const LAPSE_PRIOR_PSEUDOCOUNT: f64 = 10.0;
const LAPSE_EWMA_ALPHA: f64 = 0.08;
const PRODUCTION_COLD_START_DESIRED_RETENTION: f32 = 0.92;
const COLD_START_INTERDAY_PROBE_THRESHOLD: u64 = 64;
const STRUGGLE_VISIBILITY_WINDOW_SECS: i64 = 86_400;
const MS_PER_DAY: i64 = 86_400_000;

// Canonical `LEGACY_ID_CROSSWALK_ALIASES` and `build_legacy_crosswalk_aliases`
// are re-exported from `kg_contracts` so `kg-rpc` and `kg-cli` never drift.
const _: &[(&str, &str)] = LEGACY_ID_CROSSWALK_ALIASES;

fn normalize_lp_vec(lps: &mut Vec<String>, aliases: &BTreeMap<String, String>) {
    if aliases.is_empty() {
        return;
    }
    let mut seen = BTreeSet::new();
    let orig = std::mem::take(lps);
    for lp in orig {
        let mapped = aliases.get(&lp).cloned().unwrap_or(lp);
        if seen.insert(mapped.clone()) {
            lps.push(mapped);
        }
    }
}

fn normalize_grade_lp_vec(lps: &mut Vec<GradeLpId>, aliases: &BTreeMap<String, String>) {
    if aliases.is_empty() {
        return;
    }
    let mut seen = BTreeSet::new();
    let orig = std::mem::take(lps);
    for lp in orig {
        let mapped = aliases.get(&lp.0).cloned().unwrap_or(lp.0);
        if seen.insert(mapped.clone()) {
            lps.push(GradeLpId(mapped));
        }
    }
}

/// Privacy-safe selection request passed from [`CoreSessionEngine`] into an opt-in
/// [`LiveCorpusSelector`] (such as a `kg-corpus::CorpusService` adapter).
///
/// Contains zero learner identity (`profile_id`, `user_id`, or `session_id`).
/// `novelty_exposures` and `optional_weighted_due` are strictly learner-local ranking
/// inputs and MUST NOT be exported into emitted generation tickets.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveCorpusRequest {
    pub anchor_lp: String,
    pub co_target_lps: BTreeSet<String>,
    pub optional_weighted_due: Vec<(String, f64)>,
    pub allowed_support: BTreeSet<String>,
    pub forbidden_untaught: BTreeSet<String>,
    pub required_formality: Option<RegisterFormality>,
    /// Learner-local exposure summary: `sentence_id -> (exposure_count, last_seen_turn)`.
    pub novelty_exposures: BTreeMap<String, (u32, u64)>,
}

/// Outcome returned by an opt-in [`LiveCorpusSelector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveCorpusOutcome {
    Hit {
        sentence_id: String,
    },
    Miss {
        ticket_id: String,
        ticket_created: bool,
        demand_count: u64,
        fallback_sentence_id: Option<String>,
    },
    MisconfiguredZeroContent,
}

/// Opt-in dependency-inversion seam connecting [`CoreSessionEngine`] to a live
/// `CorpusService::select_or_request` backend without adding a direct `kg-corpus`
/// crate dependency to `kg-rpc`.
pub trait LiveCorpusSelector: Send + Sync + fmt::Debug {
    fn select_or_request(&self, req: &LiveCorpusRequest) -> Result<LiveCorpusOutcome, String>;

    /// Optional per-anchor approved candidate count from the live snapshot so callers
    /// can avoid re-issuing identical misses with enlarged `allowed_support` before any
    /// new candidate for `anchor_lp` has been promoted.
    fn anchor_candidate_count(&self, _anchor_lp: &str) -> Option<usize> {
        None
    }
}

#[derive(Debug, Clone)]
struct CachedLiveMiss {
    cooldown_until_ms: i64,
    anchor_cand_count: Option<usize>,
    ticket_id: String,
    demand_count: u64,
    fallback_sentence_id: Option<String>,
}

type LiveMissKey = (String, String, Option<RegisterFormality>);
type LiveMissCooldownMap = Arc<Mutex<BTreeMap<LiveMissKey, CachedLiveMiss>>>;

#[derive(Debug, Clone)]
struct LiveCorpusMeta {
    fallback_active: bool,
    ticket_id: Option<String>,
    ticket_created: bool,
    ticket_demand: u64,
    created_ticket_ids: Vec<String>,
}

/// Pedagogical presentation mode for a pack-backed turn in [`CoreSessionEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DealMode {
    /// From-zero introduction (or leech re-teach after consecutive lapses) showing the
    /// pack's authored explanation, example, and support scaffold before grading.
    Teach,
    /// Guided or same-session practice turn with the teaching card hidden.
    Practice,
    /// Delayed retrieval review turn with teaching card and scaffold omitted.
    Review,
    /// Blind adaptive placement turn with zero teaching, scaffold, or hint leakage.
    Placement,
}

impl DealMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Teach => "teach",
            Self::Practice => "practice",
            Self::Review => "review",
            Self::Placement => "placement",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "teach" => Some(Self::Teach),
            "practice" => Some(Self::Practice),
            "review" => Some(Self::Review),
            "placement" => Some(Self::Placement),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum CoreJournalEntry {
    Input {
        input: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_input: Option<String>,
    },
    TriedOnly {
        input: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_input: Option<String>,
    },
    LoneFragment {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_input: Option<String>,
    },
    NoOp,
    BeginPractice,
    UnfinishedInput {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_input: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        converted: Option<String>,
    },
    OffTarget {
        input: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_input: Option<String>,
        #[serde(default)]
        key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display: Option<String>,
    },
    MovedOn,
    Nudge {
        slot_id: String,
        kind: CueKind,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TriedAttemptRecord {
    raw_input: String,
    normalized_input: String,
    dedup_key: String,
}

impl CoreJournalEntry {
    fn encode(&self) -> String {
        let body = serde_json::to_string(self).unwrap_or_else(|_| r#"{"op":"no_op"}"#.to_owned());
        format!("{CORE_JOURNAL_PREFIX}{body}")
    }

    fn decode(raw: &str) -> Option<Self> {
        raw.strip_prefix(CORE_JOURNAL_PREFIX)
            .and_then(|body| serde_json::from_str(body).ok())
    }
}

#[derive(Debug, Clone)]
struct PackItemMeta {
    target_lp: String,
    is_intro: bool,
    explanation: String,
    explanation_ruby: Option<Vec<RubySegment>>,
    example: String,
    example_parts: TeachExampleParts,
    self_teach_example: Option<SelfTeachExample>,
    prompt: String,
    support: Vec<String>,
    support_lps: Vec<String>,
    prereq_lps: Vec<String>,
    prereq_any_of: Vec<Vec<String>>,
    hint: String,
    hint_ruby: Option<Vec<RubySegment>>,
    answer: String,
    answer_ruby: Vec<RubySegment>,
    answer_glosses: Vec<AnswerGlossPart>,
    slot_ruby: BTreeMap<String, Vec<RubySegment>>,
    near_miss_hints: BTreeMap<String, BTreeMap<String, String>>,
    near_miss_hints_ruby: BTreeMap<String, BTreeMap<String, Vec<RubySegment>>>,
    off_target_notes: BTreeMap<String, String>,
    off_target_notes_ruby: BTreeMap<String, Vec<RubySegment>>,
    guidance: Option<Guidance>,
}

#[derive(Debug, Clone, Copy, Default)]
struct LpLapseState {
    consecutive_failures: u32,
    consecutive_move_ons: u32,
    pending_reteach: bool,
    backoff_active: bool,
    wait_until_served_seq: u64,
}

#[derive(Default, Clone)]
struct ProfilePedagogy {
    introduced_lps: BTreeSet<String>,
    first_introduced_ms_by_lp: BTreeMap<String, i64>,
    last_graded_tick_by_lp: BTreeMap<String, ScheduleClockTick>,
    lapse_state: BTreeMap<String, LpLapseState>,
    last_served_seq_by_lp: BTreeMap<String, u64>,
    last_served_seq_by_prompt: BTreeMap<String, u64>,
}

impl ProfilePedagogy {
    fn cooldown_secs(&self, lp_id: &str) -> i64 {
        let Some(state) = self.lapse_state.get(lp_id) else {
            return DEFAULT_T_MIN_SAME_DAY_SECS;
        };
        if !state.backoff_active || state.consecutive_failures < LEECH_RETEACH_THRESHOLD {
            return DEFAULT_T_MIN_SAME_DAY_SECS;
        }
        let shift = (state.consecutive_failures - 1).min(20);
        DEFAULT_T_MIN_SAME_DAY_SECS
            .saturating_mul(1_i64 << shift)
            .min(MAX_LEECH_BACKOFF_SECS)
    }

    fn cooldown_ready_tick(&self, lp_id: &str) -> Option<ScheduleClockTick> {
        let prev = self.last_graded_tick_by_lp.get(lp_id)?;
        Some(prev.add_secs(self.cooldown_secs(lp_id)))
    }

    fn is_pending_reteach(&self, lp_id: &str) -> bool {
        self.lapse_state
            .get(lp_id)
            .is_some_and(|state| state.pending_reteach)
    }

    fn is_question_waiting(&self, lp_id: &str, served_seq: u64) -> bool {
        self.lapse_state
            .get(lp_id)
            .is_some_and(|state| state.wait_until_served_seq > served_seq)
    }

    fn last_served_lp(&self, lp_id: &str) -> u64 {
        self.last_served_seq_by_lp.get(lp_id).copied().unwrap_or(0)
    }

    fn last_served_prompt(&self, prompt_id: &str) -> u64 {
        self.last_served_seq_by_prompt
            .get(prompt_id)
            .copied()
            .unwrap_or(0)
    }

    fn record_failure(&mut self, lp_id: &str) {
        let state = self.lapse_state.entry(lp_id.to_owned()).or_default();
        state.consecutive_failures = state.consecutive_failures.saturating_add(1);
        if state.consecutive_failures >= LEECH_RETEACH_THRESHOLD {
            state.pending_reteach = true;
        }
        state.backoff_active = true;
    }

    fn record_completed(
        &mut self,
        turn: &ActivePedagogyTurn,
        tick: ScheduleClockTick,
        server_timestamp_ms: i64,
        served_seq: u64,
        helped_retry: bool,
        record_intro_ts: bool,
    ) {
        self.introduced_lps.insert(turn.target_lp.clone());
        if record_intro_ts {
            self.first_introduced_ms_by_lp
                .entry(turn.target_lp.clone())
                .or_insert(server_timestamp_ms);
        }
        self.last_graded_tick_by_lp
            .insert(turn.target_lp.clone(), tick);
        if turn.error_lps.contains(&turn.target_lp) {
            self.record_failure(&turn.target_lp);
            if let Some(state) = self.lapse_state.get_mut(&turn.target_lp) {
                state.consecutive_move_ons = 0;
                if turn.origin_mode == DealMode::Teach {
                    state.pending_reteach = false;
                }
            }
        } else if turn.unaided_correct_lps.contains(&turn.target_lp) {
            let state = self.lapse_state.entry(turn.target_lp.clone()).or_default();
            state.consecutive_failures = 0;
            state.consecutive_move_ons = 0;
            state.pending_reteach = false;
            state.backoff_active = false;
            state.wait_until_served_seq = 0;
        } else {
            // A completed scaffolded Teach returns the next due turn to Review after the
            // standard cooldown; only UnaidedCorrect clears the consecutive-failure streak.
            let state = self.lapse_state.entry(turn.target_lp.clone()).or_default();
            state.consecutive_move_ons = 0;
            if turn.origin_mode == DealMode::Teach {
                state.pending_reteach = false;
            }
            state.backoff_active = false;
            if helped_retry {
                state.wait_until_served_seq = state
                    .wait_until_served_seq
                    .max(served_seq.saturating_add(2));
            }
        }
    }

    fn record_given_up(
        &mut self,
        turn: &ActivePedagogyTurn,
        tick: ScheduleClockTick,
        server_timestamp_ms: i64,
        record_intro_ts: bool,
    ) {
        if turn.in_teach_card {
            // Learner abandoned before entering practice; keep LP eligible for full Teach.
            return;
        }
        self.introduced_lps.insert(turn.target_lp.clone());
        if record_intro_ts {
            self.first_introduced_ms_by_lp
                .entry(turn.target_lp.clone())
                .or_insert(server_timestamp_ms);
        }
        self.last_graded_tick_by_lp
            .insert(turn.target_lp.clone(), tick);
        self.record_failure(&turn.target_lp);
        if let Some(state) = self.lapse_state.get_mut(&turn.target_lp) {
            state.consecutive_move_ons = 0;
        }
    }

    fn record_moved_on(
        &mut self,
        turn: &ActivePedagogyTurn,
        tick: ScheduleClockTick,
        server_timestamp_ms: i64,
        served_seq: u64,
        record_intro_ts: bool,
    ) {
        if turn.in_teach_card {
            return;
        }
        self.introduced_lps.insert(turn.target_lp.clone());
        if record_intro_ts {
            self.first_introduced_ms_by_lp
                .entry(turn.target_lp.clone())
                .or_insert(server_timestamp_ms);
        }
        self.last_graded_tick_by_lp
            .insert(turn.target_lp.clone(), tick);
        let state = self.lapse_state.entry(turn.target_lp.clone()).or_default();
        state.consecutive_move_ons = state.consecutive_move_ons.saturating_add(1);
        if state.consecutive_move_ons >= LEECH_RETEACH_THRESHOLD {
            state.pending_reteach = true;
        }
        state.wait_until_served_seq = state
            .wait_until_served_seq
            .max(served_seq.saturating_add(2));
    }

    fn record_abstained(&mut self, turn: &ActivePedagogyTurn) {
        if let Some(state) = self.lapse_state.get_mut(&turn.target_lp) {
            state.backoff_active = false;
        }
    }
}

#[derive(Clone)]
struct ActivePedagogyTurn {
    turn_id: String,
    target_lp: String,
    origin_mode: DealMode,
    in_teach_card: bool,
    reteach: bool,
    srs_update_eligible: bool,
    moved_on: bool,
    abstained: bool,
    error_lps: BTreeSet<String>,
    unaided_correct_lps: BTreeSet<String>,
}

enum ConvertedInput {
    Ready {
        text: String,
        converted_from_romaji: bool,
    },
    Unfinished {
        text: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum SelectionReason {
    DueReview,
    IntroduceNew,
    EarlyConsolidation,
    Fallback,
    None,
}

impl SelectionReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::DueReview => "DueReview",
            Self::IntroduceNew => "IntroduceNew",
            Self::EarlyConsolidation => "EarlyConsolidation",
            Self::Fallback => "Fallback",
            Self::None => "None",
        }
    }

    fn parse(raw: &str) -> Self {
        match raw {
            "DueReview" => Self::DueReview,
            "IntroduceNew" => Self::IntroduceNew,
            "EarlyConsolidation" => Self::EarlyConsolidation,
            "Fallback" => Self::Fallback,
            _ => Self::None,
        }
    }
}

fn default_true() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SelectionMetaRecord {
    reason: SelectionReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    early_consolidation_reason: Option<ConsolidationReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    deal_mode: Option<DealMode>,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    srs_update_eligible: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stop_cue: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    reteach: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    next_tail_cursor: Option<TailFairnessCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teach_example_id: Option<String>,
}

impl SelectionMetaRecord {
    fn encode(&self) -> Option<String> {
        serde_json::to_string(self).ok()
    }

    fn decode(raw: &str) -> Option<Self> {
        serde_json::from_str(raw).ok()
    }
}

fn parse_consolidation_reason(raw: &str) -> Option<ConsolidationReason> {
    match raw {
        "low_retrievability" => Some(ConsolidationReason::LowRetrievability),
        "voluntary_refresh" => Some(ConsolidationReason::VoluntaryRefresh),
        "cooldown_refresh" => Some(ConsolidationReason::CooldownRefresh),
        "exposure_only_while_paused" => Some(ConsolidationReason::ExposureOnlyWhilePaused),
        _ => None,
    }
}

fn consolidation_reason_str(reason: ConsolidationReason) -> &'static str {
    match reason {
        ConsolidationReason::LowRetrievability => "low_retrievability",
        ConsolidationReason::VoluntaryRefresh => "voluntary_refresh",
        ConsolidationReason::CooldownRefresh => "cooldown_refresh",
        ConsolidationReason::ExposureOnlyWhilePaused => "exposure_only_while_paused",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OffTargetRecord {
    text: String,
    key: String,
}

#[derive(Clone)]
struct ActiveTurn {
    turn_id: String,
    prompt_id: String,
    session: GradeSession,
    clean_session: GradeSession,
    ordered_slots: Vec<SlotId>,
    hinted_slots: BTreeSet<SlotId>,
    hints_used: u32,
    lesson_shown: bool,
    shown_cues: BTreeSet<(SlotId, CueKind)>,
    origin_mode: DealMode,
    in_teach_card: bool,
    reteach: bool,
    srs_update_eligible: bool,
    teach_example_id: Option<String>,
    tried_attempts: Vec<TriedAttemptRecord>,
    off_target: Vec<OffTargetRecord>,
    cue_step: u8,
    moved_on: bool,
    emitted_mid_turn_evidence: BTreeMap<String, StoreEvidenceKind>,
}

impl ActiveTurn {
    fn next_unhinted_open_slot(&self) -> Option<SlotId> {
        self.ordered_slots
            .iter()
            .find(|sid| {
                !self.session.filled_slots().contains_key(*sid) && !self.hinted_slots.contains(*sid)
            })
            .cloned()
    }

    fn apply_next_hint(&mut self) -> bool {
        let Some(slot_id) = self.next_unhinted_open_slot() else {
            return false;
        };
        if self.session.apply_hint(&slot_id).is_some() {
            self.hinted_slots.insert(slot_id);
            self.hints_used += 1;
            true
        } else {
            false
        }
    }

    fn apply_pack_hint(&mut self) -> bool {
        if self.hints_used > 0 {
            return false;
        }
        let mut any = false;
        for slot_id in &self.ordered_slots {
            if !self.session.filled_slots().contains_key(slot_id)
                && self.session.apply_hint(slot_id).is_some()
            {
                self.hinted_slots.insert(slot_id.clone());
                any = true;
            }
        }
        if any {
            self.hints_used = 1;
            self.lesson_shown = true;
        }
        any
    }

    fn open_required_slots(&self) -> BTreeSet<String> {
        let filled = self.session.filled_slots();
        self.session
            .lattice()
            .slots
            .iter()
            .filter(|s| !s.optional && !filled.contains_key(&s.id))
            .map(|s| s.id.0.clone())
            .collect()
    }

    fn effective_deal_mode(&self) -> DealMode {
        if self.in_teach_card {
            DealMode::Teach
        } else if self.origin_mode == DealMode::Teach {
            DealMode::Practice
        } else {
            self.origin_mode
        }
    }

    fn is_scaffolded(&self) -> bool {
        self.origin_mode == DealMode::Teach
    }

    fn stage_str(&self) -> &'static str {
        if self.in_teach_card {
            "teaching"
        } else if self.origin_mode == DealMode::Placement {
            "placement"
        } else {
            "practice"
        }
    }

    fn kind_str(&self) -> &'static str {
        match self.effective_deal_mode() {
            DealMode::Teach => "new",
            DealMode::Review => "review",
            DealMode::Practice => "practice",
            DealMode::Placement => "placement",
        }
    }

    fn locked_register(&self) -> Option<&str> {
        self.session
            .locked_branches()
            .get("register")
            .map(String::as_str)
    }

    fn ready_to_submit(&self) -> bool {
        self.session.status() == SessionStatus::Completed
    }
}

#[derive(Clone, Default)]
struct ReplayedSession {
    turn_count: u64,
    turns: BTreeMap<String, (String, bool)>,
    prompts_served_in_session: u64,
    last_served_turn_by_prompt: BTreeMap<String, u64>,
    active: Option<ActiveTurn>,
}

impl ReplayedSession {
    fn has_closed_prompt(&self, prompt_id: &str) -> bool {
        self.turns
            .values()
            .any(|(pid, closed)| *closed && pid == prompt_id)
    }
}

/// Real [`SessionEngine`] adapter wiring `kg-core`, `kg-grade`, and `kg-schedule`.
///
/// Reconstructs per-attempt grading state and FSRS-7 scheduling state purely from the
/// append-only `kg-store` event log so crash/restart replay is deterministic with zero
/// client trust and zero pre-close answer-structure leaks.
#[derive(Clone)]
struct ReplayedDualState {
    dual: DualTrackIngestor,
    prod_first_seen_ms: BTreeMap<String, i64>,
    vocab_first_seen_ms: BTreeMap<String, i64>,
    delayed_recalls_by_lp: BTreeMap<String, u32>,
    last_prod_tick_by_lp: BTreeMap<String, ScheduleClockTick>,
    last_non_teach_struggle_tick_by_lp: BTreeMap<String, ScheduleClockTick>,
    last_unaided_correct_tick_by_lp: BTreeMap<String, ScheduleClockTick>,
    prod_interday_probe_count: u64,
    prod_review_count: u64,
    prod_lapse_ewma: f64,
}

impl Default for ReplayedDualState {
    fn default() -> Self {
        Self {
            dual: DualTrackIngestor::default(),
            prod_first_seen_ms: BTreeMap::new(),
            vocab_first_seen_ms: BTreeMap::new(),
            delayed_recalls_by_lp: BTreeMap::new(),
            last_prod_tick_by_lp: BTreeMap::new(),
            last_non_teach_struggle_tick_by_lp: BTreeMap::new(),
            last_unaided_correct_tick_by_lp: BTreeMap::new(),
            prod_interday_probe_count: 0,
            prod_review_count: 0,
            prod_lapse_ewma: LAPSE_PRIOR_RATE,
        }
    }
}

#[derive(Clone)]
struct ActiveDealMeta {
    prompt_id: String,
    lp_id: String,
    deal_mode: Option<String>,
    reteach: bool,
    action: SelectionReason,
    early_consolidation_reason: Option<ConsolidationReason>,
    srs_update_eligible: bool,
    stop_cue: bool,
    activity_channel: EvidenceChannel,
    deal_seq: u64,
    teach_example_id: Option<String>,
}

#[derive(Clone)]
struct RecentDealEntry {
    deal_seq: u64,
    prompt_id: String,
    lp_id: String,
    deal_mode: Option<String>,
    action: SelectionReason,
    srs_update_eligible: bool,
    stop_cue: bool,
    timestamp_ms: i64,
    outcome: &'static str,
    score_delta: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct IssuedPrefetchCard {
    card_idx: usize,
    prompt_id: String,
    is_vocab: bool,
    deal_mode: Option<String>,
    srs_update_eligible: bool,
    reteach: bool,
    scaffolded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    selection_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    consolidation_reason: Option<String>,
    #[serde(default)]
    optional_practice: bool,
    #[serde(default)]
    stop_cue: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    next_tail_cursor: Option<TailFairnessCursor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teach_example_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct IssuedPrefetchBatch {
    batch_id: String,
    base_session_rev: u64,
    cards: Vec<IssuedPrefetchCard>,
    #[serde(skip)]
    closed_card_indices: BTreeSet<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ClosedBatchCardCoord {
    batch_id: String,
    card_idx: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FlushActionAckRecord {
    action_request_ids: Vec<Uuid>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    closed_cards: Vec<ClosedBatchCardCoord>,
}

#[derive(Clone)]
struct CachedReplaySnapshot {
    profile_id: String,
    prefix_len: usize,
    first_seq: u64,
    first_request_id: Uuid,
    last_seq: u64,
    last_request_id: Uuid,
    replayed_dual: ReplayedDualState,
    mastery_by_lp: BTreeMap<String, MasteryState>,
    high_water_level: u32,
    turn_start_level_by_session: BTreeMap<String, u32>,
    dual_session_turn_counts: BTreeMap<String, u64>,
    dual_session_opportunity: BTreeMap<String, String>,
    pedagogy: ProfilePedagogy,
    pedagogy_served_seq: u64,
    pedagogy_session_turn_counts: BTreeMap<String, u64>,
    pedagogy_active_by_session: BTreeMap<String, ActivePedagogyTurn>,
    total_score: u64,
    score_turns_by_session: BTreeMap<String, ActiveTurn>,
    daily_new_boosts_by_day: BTreeMap<i64, u32>,
    daily_new_boost_floors_by_day: BTreeMap<i64, u32>,
    active_deal_by_session: BTreeMap<String, ActiveDealMeta>,
    recent_deals: VecDeque<RecentDealEntry>,
    next_deal_seq: u64,
    next_batch_seq: u64,
    issued_batches_by_session: BTreeMap<String, VecDeque<IssuedPrefetchBatch>>,
    committed_action_ids_by_session: BTreeMap<String, VecDeque<Uuid>>,
    placement: PlacementProfileState,
    placement_sentence_turns_by_session: BTreeMap<String, ActiveTurn>,
    tail_cursor: TailFairnessCursor,
    vocab_tail_cursor: TailFairnessCursor,
    vocab_replay: VocabReplayAccumulator,
    replayed_sessions: BTreeMap<String, ReplayedSession>,
    novelty_exposures: BTreeMap<String, (u32, u64)>,
    novelty_turn_seq: u64,
    level_inputs: Vec<LevelLpInput>,
    known_mask: Vec<bool>,
    pack_eligibility_stale: bool,
    eligible_pack_prompt_count: usize,
    eligible_pack_by_anchor_no_prereq: Vec<bool>,
    eligible_pack_by_anchor_with_prereq: Vec<bool>,
    cached_level: Option<LevelBreakdown>,
    cached_level_stale: bool,
    first_intro_ms_by_edition_lp: Vec<i64>,
    new_introduced_by_day: BTreeMap<i64, u32>,
    vocab_introduced_lps: BTreeSet<String>,
    active_question_baseline_by_session: BTreeMap<String, ActiveQuestionBaseline>,
    last_question_by_session: BTreeMap<String, LastQuestionRecord>,
    first_event_tick: Option<ScheduleClockTick>,
    unlocked_at_ms_by_known_lp: Vec<i64>,
    prompt_no_prereq_ok: Vec<bool>,
    prompt_with_prereq_ok: Vec<bool>,
    prompt_counted: Vec<bool>,
}

impl Default for CachedReplaySnapshot {
    fn default() -> Self {
        Self {
            profile_id: String::new(),
            prefix_len: 0,
            first_seq: 0,
            first_request_id: Uuid::nil(),
            last_seq: 0,
            last_request_id: Uuid::nil(),
            replayed_dual: ReplayedDualState::default(),
            mastery_by_lp: BTreeMap::new(),
            high_water_level: 1,
            turn_start_level_by_session: BTreeMap::new(),
            dual_session_turn_counts: BTreeMap::new(),
            dual_session_opportunity: BTreeMap::new(),
            pedagogy: ProfilePedagogy::default(),
            pedagogy_served_seq: 0,
            pedagogy_session_turn_counts: BTreeMap::new(),
            pedagogy_active_by_session: BTreeMap::new(),
            total_score: 0,
            score_turns_by_session: BTreeMap::new(),
            daily_new_boosts_by_day: BTreeMap::new(),
            daily_new_boost_floors_by_day: BTreeMap::new(),
            active_deal_by_session: BTreeMap::new(),
            recent_deals: VecDeque::new(),
            next_deal_seq: 0,
            next_batch_seq: 0,
            issued_batches_by_session: BTreeMap::new(),
            committed_action_ids_by_session: BTreeMap::new(),
            placement: PlacementProfileState::default(),
            placement_sentence_turns_by_session: BTreeMap::new(),
            tail_cursor: TailFairnessCursor::new(),
            vocab_tail_cursor: TailFairnessCursor::new(),
            vocab_replay: VocabReplayAccumulator::default(),
            replayed_sessions: BTreeMap::new(),
            novelty_exposures: BTreeMap::new(),
            novelty_turn_seq: 0,
            level_inputs: Vec::new(),
            known_mask: Vec::new(),
            pack_eligibility_stale: false,
            eligible_pack_prompt_count: 0,
            eligible_pack_by_anchor_no_prereq: Vec::new(),
            eligible_pack_by_anchor_with_prereq: Vec::new(),
            cached_level: None,
            cached_level_stale: true,
            first_intro_ms_by_edition_lp: Vec::new(),
            new_introduced_by_day: BTreeMap::new(),
            vocab_introduced_lps: BTreeSet::new(),
            active_question_baseline_by_session: BTreeMap::new(),
            last_question_by_session: BTreeMap::new(),
            first_event_tick: None,
            unlocked_at_ms_by_known_lp: Vec::new(),
            prompt_no_prereq_ok: Vec::new(),
            prompt_with_prereq_ok: Vec::new(),
            prompt_counted: Vec::new(),
        }
    }
}

#[derive(Clone)]
struct LpBaselineSnapshot {
    record: Option<LpRecord>,
    mastery_status: MasteryStatus,
    introduced: bool,
    pending_reteach: bool,
    placement_demoted: bool,
    suppressed_vocab: bool,
    consecutive_vocab_lapses: u32,
}

#[derive(Clone)]
struct ActiveQuestionBaseline {
    prompt_id: String,
    srs_update_eligible: bool,
    level_before: LevelProgress,
    new_introduced_today_before: u32,
    rechecked_neighbors_before: u64,
    had_input: bool,
    lp_befores: BTreeMap<(String, u8), LpBaselineSnapshot>,
    implicit_credits: BTreeMap<String, Rating>,
    applied_ratings: BTreeMap<(String, u8), Rating>,
    try_lapsed_lps: BTreeSet<(String, u8)>,
    reveal_lapsed_lps: BTreeSet<(String, u8)>,
}

#[derive(Clone)]
struct AffectedLpDiff {
    lp_id: String,
    label: String,
    role: &'static str,
    track: &'static str,
    evidence: Value,
    srs_rating: Option<&'static str>,
    lapse_source: Option<&'static str>,
    mastery_before: &'static str,
    mastery_after: &'static str,
    stability_days_before: Option<f64>,
    stability_days_after: Option<f64>,
    stability_delta_days: Option<f64>,
    difficulty_before: Option<f64>,
    difficulty_after: Option<f64>,
    due_at_ms_before: Option<i64>,
    due_at_ms_after: Option<i64>,
    direction: &'static str,
}

impl AffectedLpDiff {
    fn to_json(&self) -> Value {
        json!({
            "lp_id": self.lp_id,
            "label": self.label,
            "role": self.role,
            "track": self.track,
            "evidence": self.evidence,
            "srs_rating": self.srs_rating,
            "lapse_source": self.lapse_source,
            "mastery_before": self.mastery_before,
            "mastery_after": self.mastery_after,
            "stability_days_before": self.stability_days_before,
            "stability_days_after": self.stability_days_after,
            "stability_delta_days": self.stability_delta_days,
            "difficulty_before": self.difficulty_before,
            "difficulty_after": self.difficulty_after,
            "due_at_ms_before": self.due_at_ms_before,
            "due_at_ms_after": self.due_at_ms_after,
            "direction": self.direction,
        })
    }
}

#[derive(Clone)]
struct LastQuestionRecord {
    prompt_id: String,
    prompt_en: String,
    activity_channel: EvidenceChannel,
    outcome: &'static str,
    score_delta: u32,
    credit_bps: u16,
    srs_update_eligible: bool,
    settled_at_ms: i64,
    level_before: LevelProgress,
    level_after: LevelProgress,
    affected_lps: Vec<AffectedLpDiff>,
    side_effects: Vec<String>,
}

impl LastQuestionRecord {
    fn to_json(&self) -> Value {
        json!({
            "prompt_id": self.prompt_id,
            "prompt_en": self.prompt_en,
            "activity_channel": self.activity_channel,
            "outcome": self.outcome,
            "score_delta": self.score_delta,
            "credit_bps": self.credit_bps,
            "srs_update_eligible": self.srs_update_eligible,
            "settled_at_ms": self.settled_at_ms,
            "level_before": {
                "level": self.level_before.level,
                "level_progress_bps": self.level_before.level_progress_bps,
                "xp": self.level_before.xp,
                "xp_to_next_level": self.level_before.xp_to_next_level,
            },
            "level_after": {
                "level": self.level_after.level,
                "level_progress_bps": self.level_after.level_progress_bps,
                "xp": self.level_after.xp,
                "xp_to_next_level": self.level_after.xp_to_next_level,
            },
            "affected_lps": self.affected_lps.iter().map(AffectedLpDiff::to_json).collect::<Vec<_>>(),
            "side_effects": self.side_effects,
        })
    }
}

impl CachedReplaySnapshot {
    fn daily_new_boost_for_day(&self, day_bucket: i64) -> u32 {
        self.daily_new_boosts_by_day
            .get(&day_bucket)
            .copied()
            .unwrap_or(0)
    }

    fn daily_new_boost_floor_for_day(&self, day_bucket: i64) -> Option<u32> {
        self.daily_new_boost_floors_by_day.get(&day_bucket).copied()
    }

    fn push_recent_deal(&mut self, entry: RecentDealEntry) {
        if self.recent_deals.len() >= MAX_RECENT_DEALS_HISTORY {
            self.recent_deals.pop_front();
        }
        self.recent_deals.push_back(entry);
    }

    fn update_recent_deal(&mut self, deal_seq: u64, f: impl FnOnce(&mut RecentDealEntry)) {
        if let Some(entry) = self
            .recent_deals
            .iter_mut()
            .rev()
            .find(|e| e.deal_seq == deal_seq)
        {
            f(entry);
        }
    }
}

#[derive(Default)]
struct ReplayPrefixCache(Mutex<Option<Arc<CachedReplaySnapshot>>>);

impl fmt::Debug for ReplayPrefixCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplayPrefixCache").finish()
    }
}

impl Clone for ReplayPrefixCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

struct CatalogIndices {
    prompts_by_anchor_lp: BTreeMap<String, Vec<usize>>,
    catalog_anchors: BTreeSet<String>,
    anchor_order: Vec<(String, usize)>,
    anchor_order_ranks: BTreeMap<String, usize>,
}

fn build_catalog_indices(catalog: &PromptCatalog, seed: Seed) -> CatalogIndices {
    let len = catalog.len();
    let shift = if len == 0 {
        0
    } else {
        (seed.value() % (len as u64)) as usize
    };
    let mut prompts_by_anchor_lp: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut catalog_anchors = BTreeSet::new();
    let mut anchor_order = Vec::new();
    let mut anchor_order_ranks = BTreeMap::new();
    for (idx, spec) in catalog.prompts.iter().enumerate() {
        let lp_id = spec.anchor_lp.as_str();
        prompts_by_anchor_lp
            .entry(lp_id.to_owned())
            .or_default()
            .push(idx);
        if catalog_anchors.insert(lp_id.to_owned()) {
            let rot_idx = (idx + len - shift) % len;
            anchor_order.push((lp_id.to_owned(), rot_idx));
            anchor_order_ranks.insert(lp_id.to_owned(), rot_idx);
        }
    }
    CatalogIndices {
        prompts_by_anchor_lp,
        catalog_anchors,
        anchor_order,
        anchor_order_ranks,
    }
}

struct PackPromptSelection {
    idx: usize,
    deal_mode: DealMode,
    reason: SelectionReason,
    consolidation_reason: Option<ConsolidationReason>,
    srs_update_eligible: bool,
    stop_cue: bool,
    next_tail_cursor: Option<TailFairnessCursor>,
}

struct PromptIndexSelection {
    idx: usize,
    reason: SelectionReason,
    consolidation_reason: Option<ConsolidationReason>,
    srs_update_eligible: bool,
    stop_cue: bool,
    next_tail_cursor: Option<TailFairnessCursor>,
}

enum VocabDealChoice<'a> {
    Sentence(Option<PackPromptSelection>),
    Vocab {
        spec: &'a VocabItemSpec,
        deal_mode: Option<&'static str>,
        optional_practice: bool,
        srs_update_eligible: bool,
        selection_reason: SelectionReason,
        consolidation_reason: Option<ConsolidationReason>,
        next_vocab_tail_cursor: Option<TailFairnessCursor>,
    },
    NoApprovedVocab,
}

#[derive(Debug, Clone)]
struct PackPromptIndexMeta {
    anchor_lp_idx: usize,
    support_lp_idxs: Vec<usize>,
    prereq_lp_idxs: Vec<usize>,
    prereq_any_of_idxs: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct DerivedEngineIndices {
    edition_lp_ids_vec: Vec<String>,
    edition_lp_index: HashMap<String, usize>,
    known_lp_index: HashMap<String, usize>,
    known_lp_count: usize,
    prompt_idx_by_id: HashMap<String, usize>,
    pack_prompts_by_idx: Vec<Option<PackPromptIndexMeta>>,
    vocab_symmetric_confusables: BTreeMap<String, BTreeSet<String>>,
    vocab_contrast_disambiguation_lps: HashSet<String>,
    in_scope_lps: HashSet<String>,
    initial_eligible_pack_prompt_count: usize,
    initial_eligible_by_anchor_no_prereq: Vec<bool>,
    initial_eligible_by_anchor_with_prereq: Vec<bool>,
    initial_prompt_no_prereq_ok: Vec<bool>,
    initial_prompt_with_prereq_ok: Vec<bool>,
    initial_unlocked_at_ms_by_known_lp: Vec<i64>,
    prompts_depending_on_lp: Vec<Vec<usize>>,
    prompts_anchored_by_known_lp: Vec<Vec<usize>>,
}

fn is_pack_prompt_meta_eligible(
    meta: &PackPromptIndexMeta,
    known_mask: &[bool],
    check_prereqs: bool,
) -> bool {
    if !meta.support_lp_idxs.iter().all(|&i| known_mask[i]) {
        return false;
    }
    if check_prereqs {
        if !meta.prereq_lp_idxs.iter().all(|&i| known_mask[i]) {
            return false;
        }
        if !meta.prereq_any_of_idxs.is_empty()
            && !meta
                .prereq_any_of_idxs
                .iter()
                .any(|branch| branch.iter().all(|&i| known_mask[i]))
        {
            return false;
        }
    }
    true
}

fn recompute_pack_eligibility_into(
    pack_prompts_by_idx: &[Option<PackPromptIndexMeta>],
    known_mask: &[bool],
    no_prereq: &mut [bool],
    with_prereq: &mut [bool],
) -> usize {
    no_prereq.fill(false);
    with_prereq.fill(false);
    let mut eligible_count = 0usize;
    for meta in pack_prompts_by_idx.iter().flatten() {
        let base_ok = is_pack_prompt_meta_eligible(meta, known_mask, false);
        if !base_ok {
            continue;
        }
        let anchor_idx = meta.anchor_lp_idx;
        no_prereq[anchor_idx] = true;
        let prereq_ok = is_pack_prompt_meta_eligible(meta, known_mask, true);
        if prereq_ok {
            with_prereq[anchor_idx] = true;
        }
        let anchor_known = known_mask[anchor_idx];
        if anchor_known || prereq_ok {
            eligible_count += 1;
        }
    }
    eligible_count
}

fn build_derived_engine_indices(
    catalog: &PromptCatalog,
    vocab_catalog: &VocabCatalog,
    catalog_anchors: &BTreeSet<String>,
    pack_meta: &BTreeMap<String, PackItemMeta>,
    edition_lp_ids: &BTreeSet<String>,
) -> DerivedEngineIndices {
    let edition_lp_ids_vec: Vec<String> = edition_lp_ids.iter().cloned().collect();
    let mut edition_lp_index = HashMap::with_capacity(edition_lp_ids_vec.len());
    for (idx, lp) in edition_lp_ids_vec.iter().enumerate() {
        edition_lp_index.insert(lp.clone(), idx);
    }

    let mut known_lp_index = edition_lp_index.clone();
    let mut intern_lp = |lp: &str| -> usize {
        if let Some(&idx) = known_lp_index.get(lp) {
            idx
        } else {
            let idx = known_lp_index.len();
            known_lp_index.insert(lp.to_owned(), idx);
            idx
        }
    };

    let mut prompt_idx_by_id = HashMap::with_capacity(catalog.prompts.len());
    let mut pack_prompts_by_idx = Vec::with_capacity(catalog.prompts.len());
    for (idx, spec) in catalog.prompts.iter().enumerate() {
        prompt_idx_by_id.insert(spec.prompt_id.as_str().to_owned(), idx);
        if let Some(meta) = pack_meta.get(spec.prompt_id.as_str()) {
            let anchor_lp_idx = intern_lp(&meta.target_lp);
            let support_lp_idxs = meta.support_lps.iter().map(|lp| intern_lp(lp)).collect();
            let prereq_lp_idxs = meta.prereq_lps.iter().map(|lp| intern_lp(lp)).collect();
            let prereq_any_of_idxs = meta
                .prereq_any_of
                .iter()
                .map(|branch| branch.iter().map(|lp| intern_lp(lp)).collect())
                .collect();
            pack_prompts_by_idx.push(Some(PackPromptIndexMeta {
                anchor_lp_idx,
                support_lp_idxs,
                prereq_lp_idxs,
                prereq_any_of_idxs,
            }));
        } else {
            pack_prompts_by_idx.push(None);
        }
    }
    let known_lp_count = known_lp_index.len();

    let eligible_vocab = vocab_catalog.eligible_items();
    let mut vocab_symmetric_confusables: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut vocab_contrast_disambiguation_lps: HashSet<String> = HashSet::new();
    let mut in_scope_lps: HashSet<String> =
        HashSet::with_capacity(catalog_anchors.len() + eligible_vocab.len());
    for anchor in catalog_anchors {
        in_scope_lps.insert(anchor.clone());
    }
    for spec in &eligible_vocab {
        let a = spec.lp_id.as_str();
        in_scope_lps.insert(a.to_owned());
        if spec.quiz_kind == VocabQuizKind::ConfusableDisambiguation {
            vocab_contrast_disambiguation_lps.insert(a.to_owned());
        }
        for conf in &spec.confusables {
            let b = conf.sibling_lp_id.as_str();
            if a == b {
                continue;
            }
            vocab_symmetric_confusables
                .entry(a.to_owned())
                .or_default()
                .insert(b.to_owned());
            vocab_symmetric_confusables
                .entry(b.to_owned())
                .or_default()
                .insert(a.to_owned());
        }
    }

    let empty_known = vec![false; known_lp_count];
    let mut initial_eligible_by_anchor_no_prereq = vec![false; known_lp_count];
    let mut initial_eligible_by_anchor_with_prereq = vec![false; known_lp_count];
    let initial_eligible_pack_prompt_count = recompute_pack_eligibility_into(
        &pack_prompts_by_idx,
        &empty_known,
        &mut initial_eligible_by_anchor_no_prereq,
        &mut initial_eligible_by_anchor_with_prereq,
    );

    let mut initial_prompt_no_prereq_ok = vec![false; pack_prompts_by_idx.len()];
    let mut initial_prompt_with_prereq_ok = vec![false; pack_prompts_by_idx.len()];
    let mut prompts_depending_on_lp = vec![Vec::new(); known_lp_count];
    let mut prompts_anchored_by_known_lp = vec![Vec::new(); known_lp_count];
    for (p_idx, meta_opt) in pack_prompts_by_idx.iter().enumerate() {
        let Some(meta) = meta_opt else {
            continue;
        };
        let no_prereq = is_pack_prompt_meta_eligible(meta, &empty_known, false);
        initial_prompt_no_prereq_ok[p_idx] = no_prereq;
        initial_prompt_with_prereq_ok[p_idx] =
            no_prereq && is_pack_prompt_meta_eligible(meta, &empty_known, true);
        prompts_anchored_by_known_lp[meta.anchor_lp_idx].push(p_idx);
        let mut dep_idxs = BTreeSet::new();
        dep_idxs.extend(meta.support_lp_idxs.iter().copied());
        dep_idxs.extend(meta.prereq_lp_idxs.iter().copied());
        for branch in &meta.prereq_any_of_idxs {
            dep_idxs.extend(branch.iter().copied());
        }
        for dep_idx in dep_idxs {
            prompts_depending_on_lp[dep_idx].push(p_idx);
        }
    }
    let initial_unlocked_at_ms_by_known_lp = initial_eligible_by_anchor_with_prereq
        .iter()
        .map(|&eligible| if eligible { i64::MIN } else { i64::MAX })
        .collect();

    DerivedEngineIndices {
        edition_lp_ids_vec,
        edition_lp_index,
        known_lp_index,
        known_lp_count,
        prompt_idx_by_id,
        pack_prompts_by_idx,
        vocab_symmetric_confusables,
        vocab_contrast_disambiguation_lps,
        in_scope_lps,
        initial_eligible_pack_prompt_count,
        initial_eligible_by_anchor_no_prereq,
        initial_eligible_by_anchor_with_prereq,
        initial_prompt_no_prereq_ok,
        initial_prompt_with_prereq_ok,
        initial_unlocked_at_ms_by_known_lp,
        prompts_depending_on_lp,
        prompts_anchored_by_known_lp,
    }
}

fn build_edition_lp_ids(catalog: &PromptCatalog, vocab_catalog: &VocabCatalog) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for spec in &catalog.prompts {
        ids.insert(spec.anchor_lp.as_str().to_owned());
    }
    for v in vocab_catalog.eligible_items() {
        ids.insert(v.lp_id.as_str().to_owned());
    }
    ids
}

#[derive(Debug, Clone)]
pub struct CoreSessionEngine {
    core: CoreEngine,
    vocab_catalog: VocabCatalog,
    edition: EditionRef,
    seed: Seed,
    scheduler: Fsrs7,
    prod_cold_start_scheduler: Fsrs7,
    selector_config: SelectorConfig,
    interleave_config: InterleaveConfig,
    lattices: BTreeMap<String, (RealizationLattice, Vec<SlotId>)>,
    host_partials: BTreeMap<String, Vec<HostStemPartial>>,
    sentence_alternatives: BTreeMap<String, Vec<SentenceAlternative>>,
    prompts_by_anchor_lp: BTreeMap<String, Vec<usize>>,
    catalog_anchors: BTreeSet<String>,
    anchor_order: Vec<(String, usize)>,
    anchor_order_ranks: BTreeMap<String, usize>,
    edition_lp_ids: BTreeSet<String>,
    derived_indices: DerivedEngineIndices,
    pack_meta: BTreeMap<String, PackItemMeta>,
    tail_lps: BTreeSet<String>,
    lp_utilities: BTreeMap<String, f64>,
    lp_labels: BTreeMap<String, String>,
    slot_fallback_labels: BTreeMap<String, String>,
    lp_aliases: BTreeMap<String, String>,
    lp_gloss_map: BTreeMap<String, String>,
    surface_gloss_map: BTreeMap<String, AnswerGlossPart>,
    inflected_surface_gloss_map: BTreeMap<String, AnswerGlossPart>,
    lp_surfaces: BTreeMap<String, BTreeSet<String>>,
    known_nonparticle_surfaces: BTreeSet<String>,
    pack_labels: Option<PreviewPackLabels>,
    pack_sha256: Option<String>,
    input_converter: Option<fn(&str) -> String>,
    live_corpus: Option<Arc<dyn LiveCorpusSelector>>,
    live_corpus_extra_lps: BTreeSet<String>,
    live_corpus_forbidden_lps: BTreeSet<String>,
    live_corpus_co_targets: bool,
    live_corpus_miss_cooldowns: LiveMissCooldownMap,
    placement_curriculum: PlacementCurriculum,
    replay_cache: ReplayPrefixCache,
}

impl Default for CoreSessionEngine {
    fn default() -> Self {
        Self::symbolic_smoke()
    }
}

impl CoreSessionEngine {
    /// Construct an engine backed by `kg-core`'s built-in symbolic smoke catalog
    /// (`FixtureKind::SymbolicFixture`, `rubric_points = 0`).
    pub fn symbolic_smoke() -> Self {
        Self::with_seed(0)
    }

    /// Construct an engine backed by `kg-core`'s symbolic smoke catalog and an explicit seed.
    pub fn with_seed(seed: u64) -> Self {
        Self::new(
            symbolic_smoke_catalog(),
            EditionRef::unratified(),
            Seed(seed),
        )
        .expect("built-in symbolic smoke catalog must produce valid lattices")
        .with_vocab_catalog(symbolic_vocab_catalog())
    }

    /// Construct an engine from a caller-provided `kg-core` catalog, edition, and seed,
    /// validating every derived `kg-grade::RealizationLattice` upfront.
    pub fn new(
        catalog: PromptCatalog,
        edition: EditionRef,
        seed: Seed,
    ) -> Result<Self, EngineError> {
        let mut lattices = BTreeMap::new();
        for spec in &catalog.prompts {
            let lattice = prompt_spec_to_lattice(spec);
            lattice.validate().map_err(|_| {
                EngineError::InvalidInput("invalid prompt lattice in catalog".to_owned())
            })?;
            let mut ordered: Vec<&SlotSpec> = lattice.slots.iter().collect();
            ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
            let ordered_ids = ordered.into_iter().map(|s| s.id.clone()).collect();
            lattices.insert(spec.prompt_id.as_str().to_owned(), (lattice, ordered_ids));
        }

        let scheduler = Fsrs7::new(DEFAULT_DESIRED_RETENTION).map_err(|_| {
            EngineError::InvalidInput("failed to initialize FSRS-7 scheduler".to_owned())
        })?;
        let prod_cold_start_scheduler = Fsrs7::new(PRODUCTION_COLD_START_DESIRED_RETENTION)
            .map_err(|_| {
                EngineError::InvalidInput(
                    "failed to initialize cold-start FSRS-7 scheduler".to_owned(),
                )
            })?;
        let indices = build_catalog_indices(&catalog, seed);
        let vocab_catalog = VocabCatalog::empty();
        let edition_lp_ids = build_edition_lp_ids(&catalog, &vocab_catalog);
        let pack_meta = BTreeMap::new();
        let derived_indices = build_derived_engine_indices(
            &catalog,
            &vocab_catalog,
            &indices.catalog_anchors,
            &pack_meta,
            &edition_lp_ids,
        );
        let placement_curriculum = PlacementCurriculum::build(&catalog, &vocab_catalog, &[]);

        Ok(Self {
            core: CoreEngine::new(catalog),
            vocab_catalog,
            edition,
            seed,
            scheduler,
            prod_cold_start_scheduler,
            selector_config: SelectorConfig::default(),
            interleave_config: InterleaveConfig::default(),
            lattices,
            host_partials: BTreeMap::new(),
            sentence_alternatives: BTreeMap::new(),
            prompts_by_anchor_lp: indices.prompts_by_anchor_lp,
            catalog_anchors: indices.catalog_anchors,
            anchor_order: indices.anchor_order,
            anchor_order_ranks: indices.anchor_order_ranks,
            edition_lp_ids,
            derived_indices,
            pack_meta,
            tail_lps: BTreeSet::new(),
            lp_utilities: BTreeMap::new(),
            lp_labels: BTreeMap::new(),
            slot_fallback_labels: BTreeMap::new(),
            lp_aliases: BTreeMap::new(),
            lp_gloss_map: BTreeMap::new(),
            surface_gloss_map: BTreeMap::new(),
            inflected_surface_gloss_map: BTreeMap::new(),
            lp_surfaces: BTreeMap::new(),
            known_nonparticle_surfaces: BTreeSet::new(),
            pack_labels: None,
            pack_sha256: None,
            input_converter: None,
            live_corpus: None,
            live_corpus_extra_lps: BTreeSet::new(),
            live_corpus_forbidden_lps: BTreeSet::new(),
            live_corpus_co_targets: false,
            live_corpus_miss_cooldowns: Arc::new(Mutex::new(BTreeMap::new())),
            placement_curriculum,
            replay_cache: ReplayPrefixCache::default(),
        })
    }

    /// Construct an engine backed by a validated `kotogram-dev-preview/v1` pack (`rubric_points = 0`),
    /// preserving each item's full [`RealizationLattice`] and enabling `Teach -> Practice -> Review`.
    pub fn from_preview_pack(loaded: LoadedPreviewPack) -> Result<Self, PackLoadError> {
        Self::from_preview_pack_with_seed(loaded, 0)
    }

    /// Construct an engine backed by a validated `kotogram-dev-preview/v1` pack and explicit seed.
    pub fn from_preview_pack_with_seed(
        loaded: LoadedPreviewPack,
        seed: u64,
    ) -> Result<Self, PackLoadError> {
        let LoadedPreviewPack { pack, sha256 } = loaded;
        let edition_id = EditionId::new(format!("dev-preview:{sha256}"))
            .map_err(|_| PackLoadError::InvalidField)?;
        let edition = EditionRef {
            edition: edition_id,
            digest: None,
        };

        let mut defined_lps = BTreeSet::new();
        for item in &pack.items {
            defined_lps.insert(item.target_lp.clone());
        }
        for vspec in &pack.vocab_items {
            defined_lps.insert(vspec.lp_id.as_str().to_owned());
        }
        let lp_aliases = build_legacy_crosswalk_aliases(&defined_lps);

        let mut prompts = Vec::with_capacity(pack.items.len());
        let mut core_lattices = BTreeMap::new();
        let mut lattices = BTreeMap::new();
        let mut host_partials = BTreeMap::new();
        let mut sentence_alternatives = BTreeMap::new();
        let mut pack_meta = BTreeMap::new();
        let mut tail_lps = BTreeSet::new();
        let mut lp_labels = BTreeMap::new();
        let mut lp_gloss_map = BTreeMap::new();
        let mut surface_gloss_map = BTreeMap::new();
        let mut inflected_surface_gloss_map = BTreeMap::new();
        let mut ambiguous_surfaces: BTreeSet<String> = MULTI_SENSE_PARTICLES
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let mut ambiguous_inflected_surfaces: BTreeSet<String> = MULTI_SENSE_PARTICLES
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let mut lp_surfaces: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut known_nonparticle_surfaces = BTreeSet::new();
        let mut placement_inputs = Vec::with_capacity(pack.items.len());

        for (pack_order_idx, mut item) in pack.items.into_iter().enumerate() {
            if item.is_holdout == Some(true)
                || item
                    .role
                    .as_deref()
                    .is_some_and(|r| r.trim().eq_ignore_ascii_case("holdout"))
            {
                return Err(PackLoadError::InvalidField);
            }
            if !lp_aliases.is_empty() {
                normalize_lp_vec(&mut item.support_lps, &lp_aliases);
                normalize_lp_vec(&mut item.prereq_lps, &lp_aliases);
                for branch in &mut item.prereq_any_of {
                    normalize_lp_vec(branch, &lp_aliases);
                }
                for slot in &mut item.lattice.slots {
                    for real in &mut slot.realizations {
                        normalize_grade_lp_vec(&mut real.probed_lps, &lp_aliases);
                        normalize_grade_lp_vec(&mut real.exposed_lps, &lp_aliases);
                        normalize_grade_lp_vec(&mut real.contrast_failed_lps, &lp_aliases);
                    }
                }
                for binding in &mut item.lattice.lp_bindings {
                    if let Some(mapped) = lp_aliases.get(&binding.lp_id.0) {
                        binding.lp_id = GradeLpId(mapped.clone());
                    }
                }
                for alt in &mut item.sentence_alternatives {
                    normalize_grade_lp_vec(&mut alt.probed_lps, &lp_aliases);
                    normalize_grade_lp_vec(&mut alt.exposed_lps, &lp_aliases);
                }
            }
            item.lattice
                .validate()
                .map_err(|_| PackLoadError::InvalidLattice)?;
            let prompt_id = PromptId::new(&item.id).map_err(|_| PackLoadError::InvalidField)?;
            let anchor_lp = LpId::new(&item.target_lp).map_err(|_| PackLoadError::InvalidField)?;
            let mut spec = PromptSpec::from_lattice(
                prompt_id.clone(),
                item.band.unwrap_or(JlptBand::Unbanded),
                anchor_lp,
                item.prompt.clone(),
                &item.lattice,
            )
            .map_err(|_| PackLoadError::InvalidLattice)?;
            // `kotogram-dev-preview/v1` packs are non-scoring (`rubric_points = 0`).
            spec.rubric_points_eligible = false;

            let mut ordered: Vec<&SlotSpec> = item.lattice.slots.iter().collect();
            ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
            let ordered_ids = ordered.into_iter().map(|s| s.id.clone()).collect();

            if let Some(surface) = item
                .example_parts
                .target_surface
                .as_ref()
                .filter(|s| !s.trim().is_empty())
            {
                lp_labels
                    .entry(item.target_lp.clone())
                    .or_insert_with(|| surface.clone());
            }

            let is_intro = item
                .role
                .as_deref()
                .map(|r| r == "intro")
                .unwrap_or_else(|| item.id.ends_with("/intro"));
            placement_inputs.push(PlacementPromptInput {
                prompt_id: item.id.clone(),
                target_lp: item.target_lp.clone(),
                pack_order_idx,
                domain: item.domain,
                band: item.band,
                role: item.role,
                is_holdout: item.is_holdout.unwrap_or(false),
                support_lps: item.support_lps.clone(),
                prereq_lps: item.prereq_lps.clone(),
                prereq_any_of: item.prereq_any_of.clone(),
            });

            core_lattices.insert(prompt_id, item.lattice.clone());
            let guidance = build_guidance(
                &item.target_lp,
                &item.hint,
                &item.answer_glosses,
                &item.slot_ruby,
                &item.lattice,
                &item.slot_host_partials,
            );
            if !item.slot_host_partials.is_empty() {
                host_partials.insert(item.id.clone(), item.slot_host_partials);
            }
            if !item.sentence_alternatives.is_empty() {
                sentence_alternatives.insert(item.id.clone(), item.sentence_alternatives);
            }
            record_pack_gloss_indices(
                &mut lp_gloss_map,
                &mut surface_gloss_map,
                &mut inflected_surface_gloss_map,
                &mut ambiguous_surfaces,
                &mut ambiguous_inflected_surfaces,
                &mut lp_surfaces,
                &mut known_nonparticle_surfaces,
                &item.lattice,
                &item.answer_glosses,
            );
            let is_tail = item.is_tail.unwrap_or(item.band == Some(JlptBand::N1));
            if is_tail {
                tail_lps.insert(item.target_lp.clone());
            }
            lattices.insert(item.id.clone(), (item.lattice, ordered_ids));
            pack_meta.insert(
                item.id,
                PackItemMeta {
                    target_lp: item.target_lp,
                    is_intro,
                    explanation: item.explanation,
                    explanation_ruby: item.explanation_ruby,
                    example: item.example,
                    example_parts: item.example_parts,
                    self_teach_example: item.self_teach_example,
                    prompt: item.prompt,
                    support: item.support,
                    support_lps: item.support_lps,
                    prereq_lps: item.prereq_lps,
                    prereq_any_of: item.prereq_any_of,
                    hint: item.hint,
                    hint_ruby: item.hint_ruby,
                    answer: item.answer,
                    answer_ruby: item.answer_ruby,
                    answer_glosses: item.answer_glosses,
                    slot_ruby: item.slot_ruby,
                    near_miss_hints: item.near_miss_hints,
                    near_miss_hints_ruby: item.near_miss_hints_ruby,
                    off_target_notes: item.off_target_notes,
                    off_target_notes_ruby: item.off_target_notes_ruby,
                    guidance,
                },
            );
            prompts.push(spec);
        }

        validate_vocab_items(&pack.vocab_items)?;
        for vspec in &pack.vocab_items {
            if !vspec.canonical_display.trim().is_empty() {
                lp_labels
                    .entry(vspec.lp_id.as_str().to_owned())
                    .or_insert_with(|| vspec.canonical_display.clone());
                let lp_surf_set = lp_surfaces
                    .entry(vspec.lp_id.as_str().to_owned())
                    .or_default();
                lp_surf_set.insert(vspec.canonical_display.clone());
                for s in &vspec.accepted_surfaces {
                    lp_surf_set.insert(s.clone());
                }
                if let Some(ref cr) = vspec.canonical_reading {
                    lp_surf_set.insert(cr.clone());
                }
                if !is_multi_sense_particle(&vspec.canonical_display)
                    && !is_jp_punct_only(&vspec.canonical_display)
                {
                    known_nonparticle_surfaces.insert(vspec.canonical_display.clone());
                }
            }
            let cue = vspec.prompt_token.trim();
            if !cue.is_empty() && !cue.contains("lp:") {
                lp_gloss_map
                    .entry(vspec.lp_id.as_str().to_owned())
                    .or_insert_with(|| cue.to_owned());
                if !vspec.canonical_display.trim().is_empty()
                    && !ambiguous_surfaces.contains(&vspec.canonical_display)
                {
                    let reading = canonical_vocab_reading(vspec)
                        .filter(|r| *r != vspec.canonical_display)
                        .map(ToOwned::to_owned);
                    if let Some(existing) = surface_gloss_map.get(&vspec.canonical_display) {
                        if existing.gloss.as_deref() != Some(cue) {
                            ambiguous_surfaces.insert(vspec.canonical_display.clone());
                        }
                    } else {
                        surface_gloss_map.insert(
                            vspec.canonical_display.clone(),
                            AnswerGlossPart {
                                surface: vspec.canonical_display.clone(),
                                reading,
                                gloss: Some(cue.to_owned()),
                                form_glosses: Vec::new(),
                            },
                        );
                    }
                }
            }
        }
        for amb in &ambiguous_surfaces {
            surface_gloss_map.remove(amb);
        }
        for amb in &ambiguous_inflected_surfaces {
            inflected_surface_gloss_map.remove(amb);
        }

        // Fallback labels from canonical slot surfaces (then alternate/single-slot alternatives)
        // for `lp_human_label` when an LP is missing from `lp_labels` and `sentence_matched_lp_label`
        // returns `None`, without altering `build_closure_evidence` (`lp_labels`).
        let mut slot_fallback_labels = BTreeMap::new();
        for (prompt_id, (lattice, _)) in &lattices {
            let meta = pack_meta.get(prompt_id);
            let mut ordered: Vec<&SlotSpec> = lattice.slots.iter().collect();
            ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
            let slot_idx_by_id: BTreeMap<&str, usize> = ordered
                .iter()
                .enumerate()
                .map(|(idx, s)| (s.id.as_str(), idx))
                .collect();

            for binding in &lattice.lp_bindings {
                let lp_id = binding.lp_id.0.as_str();
                if lp_labels.contains_key(lp_id)
                    || slot_fallback_labels.contains_key(lp_id)
                    || binding.required_slots.is_empty()
                {
                    continue;
                }
                let mut matched: Vec<(usize, String)> = binding
                    .required_slots
                    .iter()
                    .filter_map(|sid| {
                        let idx = slot_idx_by_id.get(sid.as_str()).copied()?;
                        let slot = ordered.get(idx)?;
                        let canon = slot
                            .realizations
                            .iter()
                            .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)?;
                        Some((
                            idx,
                            Self::slot_display_surface(&canon.canonical_display, meta),
                        ))
                    })
                    .collect();
                if let Some(lbl) = Self::join_slot_surfaces(&mut matched)
                    && !lbl.contains("lp:")
                {
                    slot_fallback_labels.insert(lp_id.to_owned(), lbl);
                }
            }

            let mut per_lp: BTreeMap<&str, Vec<(usize, String)>> = BTreeMap::new();
            for (idx, slot) in ordered.iter().enumerate() {
                let Some(canon) = slot
                    .realizations
                    .iter()
                    .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)
                else {
                    continue;
                };
                let surf = Self::slot_display_surface(&canon.canonical_display, meta);
                if surf.trim().is_empty() || surf.contains("lp:") {
                    continue;
                }
                for lp in canon.probed_lps.iter().chain(canon.exposed_lps.iter()) {
                    if !lp_labels.contains_key(lp.0.as_str())
                        && !slot_fallback_labels.contains_key(lp.0.as_str())
                    {
                        per_lp
                            .entry(lp.0.as_str())
                            .or_default()
                            .push((idx, surf.clone()));
                    }
                }
            }
            for (lp_id, mut matched) in per_lp {
                if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                    slot_fallback_labels.entry(lp_id.to_owned()).or_insert(lbl);
                }
            }
        }
        for (prompt_id, (lattice, _)) in &lattices {
            let meta = pack_meta.get(prompt_id);
            for slot in &lattice.slots {
                for real in &slot.realizations {
                    if real.is_contrast_near_miss {
                        continue;
                    }
                    let surf = Self::slot_display_surface(&real.canonical_display, meta);
                    if surf.trim().is_empty() || surf.contains("lp:") {
                        continue;
                    }
                    for lp in real.probed_lps.iter().chain(real.exposed_lps.iter()) {
                        if !lp_labels.contains_key(lp.0.as_str()) {
                            slot_fallback_labels
                                .entry(lp.0.clone())
                                .or_insert_with(|| truncate_chars(&surf, 24));
                        }
                    }
                }
            }
            if lattice.slots.len() == 1
                && let Some(alts) = sentence_alternatives.get(prompt_id)
            {
                for alt in alts {
                    let disp = Self::slot_display_surface(&alt.canonical_display, meta);
                    let trimmed = disp
                        .trim_end_matches(lattice.terminal_punctuation.as_str())
                        .trim();
                    if trimmed.is_empty() || trimmed.contains("lp:") {
                        continue;
                    }
                    for lp in alt.probed_lps.iter().chain(alt.exposed_lps.iter()) {
                        if !lp_labels.contains_key(lp.0.as_str()) {
                            slot_fallback_labels
                                .entry(lp.0.clone())
                                .or_insert_with(|| truncate_chars(trimmed, 24));
                        }
                    }
                }
            }
        }

        let catalog = PromptCatalog { prompts };
        let seed_val = Seed(seed);
        let indices = build_catalog_indices(&catalog, seed_val);
        let vocab_catalog = VocabCatalog {
            items: pack.vocab_items,
        };
        let edition_lp_ids = build_edition_lp_ids(&catalog, &vocab_catalog);
        let derived_indices = build_derived_engine_indices(
            &catalog,
            &vocab_catalog,
            &indices.catalog_anchors,
            &pack_meta,
            &edition_lp_ids,
        );
        let placement_curriculum =
            PlacementCurriculum::build(&catalog, &vocab_catalog, &placement_inputs);
        let core = CoreEngine::with_lattices(catalog, core_lattices)
            .map_err(|_| PackLoadError::InvalidLattice)?;
        let scheduler = Fsrs7::new(DEFAULT_DESIRED_RETENTION)
            .map_err(|_| PackLoadError::SchedulerInitFailed)?;
        let prod_cold_start_scheduler = Fsrs7::new(PRODUCTION_COLD_START_DESIRED_RETENTION)
            .map_err(|_| PackLoadError::SchedulerInitFailed)?;

        let lp_utilities = pack
            .lp_utilities
            .into_iter()
            .filter(|(_, u)| u.is_finite() && *u > 0.0)
            .collect();

        Ok(Self {
            core,
            vocab_catalog,
            edition,
            seed: seed_val,
            scheduler,
            prod_cold_start_scheduler,
            selector_config: SelectorConfig::default(),
            interleave_config: InterleaveConfig::default(),
            lattices,
            host_partials,
            sentence_alternatives,
            prompts_by_anchor_lp: indices.prompts_by_anchor_lp,
            catalog_anchors: indices.catalog_anchors,
            anchor_order: indices.anchor_order,
            anchor_order_ranks: indices.anchor_order_ranks,
            edition_lp_ids,
            derived_indices,
            pack_meta,
            tail_lps,
            lp_utilities,
            lp_labels,
            slot_fallback_labels,
            lp_aliases,
            lp_gloss_map,
            surface_gloss_map,
            inflected_surface_gloss_map,
            lp_surfaces,
            known_nonparticle_surfaces,
            pack_labels: Some(pack.labels),
            pack_sha256: Some(sha256),
            input_converter: None,
            live_corpus: None,
            live_corpus_extra_lps: BTreeSet::new(),
            live_corpus_forbidden_lps: BTreeSet::new(),
            live_corpus_co_targets: false,
            live_corpus_miss_cooldowns: Arc::new(Mutex::new(BTreeMap::new())),
            placement_curriculum,
            replay_cache: ReplayPrefixCache::default(),
        })
    }

    /// Parse and validate raw UTF-8 `kotogram-dev-preview/v1` JSON bytes into a `CoreSessionEngine`.
    pub fn from_preview_pack_bytes(raw_bytes: &[u8]) -> Result<Self, PackLoadError> {
        let loaded = parse_preview_pack_bytes(raw_bytes)?;
        Self::from_preview_pack(loaded)
    }

    /// Read and validate a `kotogram-dev-preview/v1` JSON pack from disk with sanitized errors.
    pub fn from_preview_pack_path(path: &Path) -> Result<Self, PackLoadError> {
        let loaded = load_preview_pack(path)?;
        Self::from_preview_pack(loaded)
    }

    /// Attach a deterministic pure romaji-to-kana converter applied to pack-backed inputs before
    /// grading (converted kana is stored in the journal so replay stays converter-independent).
    pub fn with_input_converter(mut self, converter: fn(&str) -> String) -> Self {
        self.input_converter = Some(converter);
        self
    }

    /// Attach a standalone vocabulary catalog (`VocabStandalone` / `MixedInterleaved`).
    pub fn with_vocab_catalog(mut self, vocab_catalog: VocabCatalog) -> Self {
        self.vocab_catalog = vocab_catalog;
        if self.pack_meta.is_empty() {
            self.placement_curriculum =
                PlacementCurriculum::build(self.core.catalog(), &self.vocab_catalog, &[]);
        }
        self.edition_lp_ids = build_edition_lp_ids(self.core.catalog(), &self.vocab_catalog);
        self.derived_indices = build_derived_engine_indices(
            self.core.catalog(),
            &self.vocab_catalog,
            &self.catalog_anchors,
            &self.pack_meta,
            &self.edition_lp_ids,
        );
        self.replay_cache = ReplayPrefixCache::default();
        self
    }

    /// Override the scheduling [`SelectorConfig`] (e.g. for strict vs Option C tests).
    pub fn with_selector_config(mut self, selector_config: SelectorConfig) -> Self {
        self.selector_config = selector_config;
        self
    }

    /// Attach or override per-LP base utilities (non-finite or non-positive values are ignored
    /// so runtime falls back cleanly to `1.0`).
    pub fn with_lp_utilities(mut self, lp_utilities: BTreeMap<String, f64>) -> Self {
        self.lp_utilities = lp_utilities
            .into_iter()
            .filter(|(_, u)| u.is_finite() && *u > 0.0)
            .collect();
        self
    }

    fn lp_base_utility(&self, lp_id: &str) -> f64 {
        self.lp_utilities
            .get(lp_id)
            .copied()
            .filter(|u| u.is_finite() && *u > 0.0)
            .unwrap_or(1.0)
    }

    fn lp_unlocked_at(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
        now: ScheduleClockTick,
    ) -> ScheduleClockTick {
        let start_tick = snap.first_event_tick.unwrap_or(now);
        if let Some(&idx) = self.derived_indices.known_lp_index.get(lp_id)
            && idx < snap.unlocked_at_ms_by_known_lp.len()
        {
            let raw_ms = snap.unlocked_at_ms_by_known_lp[idx];
            if raw_ms == i64::MIN {
                return start_tick;
            }
            if raw_ms != i64::MAX {
                return ScheduleClockTick::from_millis_floor(raw_ms);
            }
        }
        start_tick
    }

    pub fn vocab_catalog(&self) -> &VocabCatalog {
        &self.vocab_catalog
    }

    fn auto_interleave_enabled(&self) -> bool {
        self.is_pack_backed() && !self.vocab_catalog.eligible_items().is_empty()
    }

    fn effective_activity_mode_for_session(&self, sess: &VocabSessionState) -> StudyActivityMode {
        if !sess.activity_mode_explicit && self.auto_interleave_enabled() {
            StudyActivityMode::MixedInterleaved
        } else {
            sess.activity_mode
        }
    }

    /// Attach an opt-in live [`LiveCorpusSelector`] (e.g. backed by `CorpusService::select_or_request`).
    ///
    /// When omitted (the default), static catalog and preview-pack behavior is unchanged.
    pub fn with_live_corpus(mut self, selector: Arc<dyn LiveCorpusSelector>) -> Self {
        self.live_corpus = Some(selector);
        self
    }

    /// Register extra target LP IDs that may not yet have a prompt in the static catalog,
    /// so opt-in live corpus selection can emit deduplicated generation tickets for them
    /// while serving non-blocking fallbacks from existing approved items.
    pub fn with_live_corpus_extra_lps(mut self, extra_lps: BTreeSet<String>) -> Self {
        self.live_corpus_extra_lps = extra_lps;
        self
    }

    /// Configure forbidden untaught LP IDs forwarded to the opt-in live corpus selector.
    pub fn with_live_corpus_forbidden_lps(mut self, forbidden_lps: BTreeSet<String>) -> Self {
        self.live_corpus_forbidden_lps = forbidden_lps;
        self
    }

    /// Enable forwarding up to 2 currently due LP IDs as bounded `co_target_lps` when
    /// querying the opt-in live corpus selector (defaults to `false`).
    pub fn with_live_corpus_co_targets(mut self, enabled: bool) -> Self {
        self.live_corpus_co_targets = enabled;
        self
    }

    /// Returns `true` when an opt-in live corpus selector is attached.
    pub fn has_live_corpus(&self) -> bool {
        self.live_corpus.is_some()
    }

    /// Returns `true` when this engine was constructed from a preview pack.
    pub fn is_pack_backed(&self) -> bool {
        !self.pack_meta.is_empty()
    }

    /// Returns the raw-byte SHA-256 hex digest of the loaded preview pack, if any.
    pub fn pack_sha256(&self) -> Option<&str> {
        self.pack_sha256.as_deref()
    }

    fn required_register_str(&self, prompt_id: &str) -> Option<&'static str> {
        let (lattice, _) = self.lattices.get(prompt_id)?;
        match &lattice.register_policy {
            RegisterPolicy::Required { required, .. } => Some(required.as_branch_value()),
            RegisterPolicy::Any | RegisterPolicy::PreferredAllowAlternate { .. } => None,
        }
    }

    fn teach_heading(&self) -> &str {
        self.pack_labels
            .as_ref()
            .map(|labels| labels.teach.as_str())
            .unwrap_or("New")
    }

    fn convert_pack_input(&self, is_pack: bool, raw: &str) -> ConvertedInput {
        if is_pack && let Some(converter) = self.input_converter {
            let converted = converter(raw);
            if converted.chars().any(|c| c.is_ascii_alphabetic()) {
                return ConvertedInput::Unfinished { text: converted };
            }
            return ConvertedInput::Ready {
                converted_from_romaji: converted != raw,
                text: converted,
            };
        }
        ConvertedInput::Ready {
            text: raw.to_owned(),
            converted_from_romaji: false,
        }
    }

    pub fn catalog(&self) -> &PromptCatalog {
        self.core.catalog()
    }

    fn production_scheduler(&self, interday_probe_count: u64) -> &Fsrs7 {
        if interday_probe_count < COLD_START_INTERDAY_PROBE_THRESHOLD {
            &self.prod_cold_start_scheduler
        } else {
            &self.scheduler
        }
    }

    fn project_pack_give_up_evidence<'a>(
        &self,
        prompt_id: &str,
        turn: Option<&ActivePedagogyTurn>,
        evidence: &'a [LpEvidenceRecord],
    ) -> (Cow<'a, [LpEvidenceRecord]>, bool) {
        if !self.pack_meta.contains_key(prompt_id) {
            return (Cow::Borrowed(evidence), false);
        }
        let Some(turn) = turn else {
            return (Cow::Borrowed(evidence), false);
        };
        let eligible = is_non_teach_pack_turn(turn.origin_mode, turn.in_teach_card, turn.reteach)
            && !turn.moved_on
            && !turn.abstained
            && turn.srs_update_eligible
            && !turn.unaided_correct_lps.contains(&turn.target_lp)
            && !turn.error_lps.contains(&turn.target_lp);
        if !eligible {
            return (Cow::Borrowed(evidence), false);
        }
        if evidence
            .iter()
            .any(|r| r.lp_id == turn.target_lp && r.kind == StoreEvidenceKind::UnaidedError)
        {
            return (Cow::Borrowed(evidence), true);
        }
        let mut projected = evidence.to_vec();
        upsert_lp_evidence(
            &mut projected,
            &turn.target_lp,
            StoreEvidenceKind::UnaidedError,
        );
        (Cow::Owned(projected), true)
    }

    fn is_all_symbolic(&self) -> bool {
        self.catalog()
            .prompts
            .iter()
            .all(|p| p.fixture_kind == FixtureKind::SymbolicFixture)
    }

    fn new_active_turn(&self, turn_id: String, prompt_id: &str) -> Option<ActiveTurn> {
        self.new_active_turn_inner(turn_id, prompt_id, true)
    }

    fn new_active_turn_inner(
        &self,
        turn_id: String,
        prompt_id: &str,
        allow_host_partials: bool,
    ) -> Option<ActiveTurn> {
        let (lattice, ordered_slots) = self.lattices.get(prompt_id)?;
        let partials = if allow_host_partials {
            self.host_partials
                .get(prompt_id)
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let alts = self
            .sentence_alternatives
            .get(prompt_id)
            .cloned()
            .unwrap_or_default();
        let session = GradeSession::with_side_tables(lattice.clone(), partials, alts).ok()?;
        let clean_session = session.clone();
        Some(ActiveTurn {
            turn_id,
            prompt_id: prompt_id.to_owned(),
            session,
            clean_session,
            ordered_slots: ordered_slots.clone(),
            hinted_slots: BTreeSet::new(),
            hints_used: 0,
            lesson_shown: false,
            shown_cues: BTreeSet::new(),
            origin_mode: DealMode::Practice,
            in_teach_card: false,
            reteach: false,
            srs_update_eligible: true,
            teach_example_id: None,
            tried_attempts: Vec::new(),
            off_target: Vec::new(),
            cue_step: 0,
            moved_on: false,
            emitted_mid_turn_evidence: BTreeMap::new(),
        })
    }

    fn prompt_spec(&self, prompt_id: &str) -> Option<&PromptSpec> {
        self.derived_indices
            .prompt_idx_by_id
            .get(prompt_id)
            .map(|&idx| &self.catalog().prompts[idx])
    }

    fn apply_event_to_replayed_session(&self, state: &mut ReplayedSession, ev: &StoredEvent) {
        match &ev.payload {
            LearnerEventPayload::PromptAssigned { prompt_id, .. } => {
                state.turn_count += 1;
                state.prompts_served_in_session += 1;
                let turn_id = format_turn_id(state.turn_count);
                state
                    .turns
                    .insert(turn_id.clone(), (prompt_id.clone(), false));
                state
                    .last_served_turn_by_prompt
                    .insert(prompt_id.clone(), state.turn_count);
                state.active = self.new_active_turn(turn_id, prompt_id);
            }
            LearnerEventPayload::AttemptApplied {
                display_mask,
                evidence,
                ..
            } => {
                if let Some(ref mut turn) = state.active {
                    if let Some(entry) = CoreJournalEntry::decode(display_mask) {
                        apply_journal_entry(turn, &entry);
                    }
                    for rec in evidence {
                        turn.emitted_mid_turn_evidence
                            .insert(rec.lp_id.clone(), rec.kind);
                    }
                }
            }
            LearnerEventPayload::AttemptSubmitted {
                completed,
                display_mask,
                evidence,
                ..
            } => {
                if let Some(ref mut turn) = state.active {
                    if let Some(entry) = CoreJournalEntry::decode(display_mask) {
                        if !*completed {
                            record_journal_tried_attempt(turn, &entry);
                        }
                        apply_journal_entry(turn, &entry);
                    }
                    if !*completed {
                        for rec in evidence {
                            turn.emitted_mid_turn_evidence
                                .insert(rec.lp_id.clone(), rec.kind);
                        }
                    }
                }
                if *completed
                    && let Some(turn) = state.active.take()
                    && let Some(entry) = state.turns.get_mut(&turn.turn_id)
                {
                    entry.1 = true;
                }
            }
            LearnerEventPayload::HintIssued { hint_level, .. } => {
                if let Some(ref mut turn) = state.active {
                    if self.pack_meta.contains_key(&turn.prompt_id) {
                        if *hint_level > 0 {
                            let _ = turn.apply_pack_hint();
                        }
                    } else {
                        while turn.hints_used < *hint_level {
                            if !turn.apply_next_hint() {
                                turn.hints_used = *hint_level;
                                break;
                            }
                        }
                    }
                }
            }
            LearnerEventPayload::PromptGivenUp { .. } => {
                if let Some(turn) = state.active.take()
                    && let Some(entry) = state.turns.get_mut(&turn.turn_id)
                {
                    entry.1 = true;
                }
            }
            LearnerEventPayload::FeedbackSubmitted {
                kind, ticket_id, ..
            } => {
                if kind == FeedbackKind::UnseenAltChallenge.as_str()
                    && let Some(ref turn) = state.active
                    && ticket_matches_turn(ticket_id, &turn.turn_id)
                {
                    let turn = state.active.take().expect("checked Some above");
                    if let Some(entry) = state.turns.get_mut(&turn.turn_id) {
                        entry.1 = true;
                    }
                }
            }
            LearnerEventPayload::PreviewCommand {
                action, argument, ..
            } => match action.as_str() {
                ACTION_VOCAB_DEAL | PLACEMENT_ACTION_STARTED => {
                    if let Some(turn) = state.active.take()
                        && let Some(entry) = state.turns.get_mut(&turn.turn_id)
                    {
                        entry.1 = true;
                    }
                }
                CORE_DEAL_ACTION => {
                    if let Some(ref mut turn) = state.active
                        && let Some(mode) = argument.as_deref().and_then(DealMode::parse)
                    {
                        turn.origin_mode = mode;
                        turn.in_teach_card = mode == DealMode::Teach;
                    }
                }
                CORE_SELECTION_META_ACTION => {
                    if let Some(ref mut turn) = state.active
                        && let Some(meta) =
                            argument.as_deref().and_then(SelectionMetaRecord::decode)
                    {
                        turn.srs_update_eligible = meta.srs_update_eligible;
                        turn.reteach = meta.reteach && turn.origin_mode == DealMode::Teach;
                        turn.teach_example_id = meta.teach_example_id;
                    }
                }
                _ => {}
            },
            LearnerEventPayload::SessionStarted { .. }
            | LearnerEventPayload::ProfileReset { .. } => {}
        }
    }

    fn new_empty_snapshot(&self) -> CachedReplaySnapshot {
        let level_inputs =
            vec![LevelLpInput::default(); self.derived_indices.edition_lp_ids_vec.len()];
        let cached_level = compute_level_breakdown(
            level_inputs.iter(),
            self.derived_indices.edition_lp_ids_vec.len() as u32,
            self.edition.is_ratified(),
            1,
        );
        let first_intro_ms_by_edition_lp =
            vec![i64::MAX; self.derived_indices.edition_lp_ids_vec.len()];
        let prompt_no_prereq_ok = self.derived_indices.initial_prompt_no_prereq_ok.clone();
        let prompt_with_prereq_ok = self.derived_indices.initial_prompt_with_prereq_ok.clone();
        let prompt_counted = prompt_with_prereq_ok.clone();
        CachedReplaySnapshot {
            level_inputs,
            known_mask: vec![false; self.derived_indices.known_lp_count],
            pack_eligibility_stale: false,
            eligible_pack_prompt_count: self.derived_indices.initial_eligible_pack_prompt_count,
            eligible_pack_by_anchor_no_prereq: self
                .derived_indices
                .initial_eligible_by_anchor_no_prereq
                .clone(),
            eligible_pack_by_anchor_with_prereq: self
                .derived_indices
                .initial_eligible_by_anchor_with_prereq
                .clone(),
            cached_level: Some(cached_level),
            cached_level_stale: false,
            first_intro_ms_by_edition_lp,
            new_introduced_by_day: BTreeMap::new(),
            first_event_tick: None,
            unlocked_at_ms_by_known_lp: self
                .derived_indices
                .initial_unlocked_at_ms_by_known_lp
                .clone(),
            prompt_no_prereq_ok,
            prompt_with_prereq_ok,
            prompt_counted,
            ..CachedReplaySnapshot::default()
        }
    }

    fn is_placement_seeded_on_production(snap: &CachedReplaySnapshot, lp_id: &str) -> bool {
        snap.placement
            .placed_items
            .get(lp_id)
            .is_some_and(|p| p.track_p_seeded)
    }

    fn canonical_lp_id<'a>(&'a self, lp_id: &'a str) -> &'a str {
        self.lp_aliases.get(lp_id).map_or(lp_id, String::as_str)
    }

    fn canonicalize_evidence<'a>(
        &self,
        evidence: &'a [LpEvidenceRecord],
    ) -> Cow<'a, [LpEvidenceRecord]> {
        if self.lp_aliases.is_empty()
            || !evidence
                .iter()
                .any(|r| self.lp_aliases.contains_key(&r.lp_id))
        {
            return Cow::Borrowed(evidence);
        }
        let mapped = evidence
            .iter()
            .map(|r| LpEvidenceRecord {
                lp_id: self.canonical_lp_id(&r.lp_id).to_owned(),
                kind: r.kind,
            })
            .collect();
        Cow::Owned(mapped)
    }

    fn has_edition_promptable_sentence(&self, lp_id: &str) -> bool {
        let Some(indices) = self.prompts_by_anchor_lp.get(lp_id) else {
            return false;
        };
        indices.iter().any(|&idx| {
            self.derived_indices
                .pack_prompts_by_idx
                .get(idx)
                .and_then(|m| m.as_ref())
                .is_some_and(|meta| {
                    meta.support_lp_idxs
                        .iter()
                        .all(|&sup_idx| sup_idx < self.derived_indices.edition_lp_ids_vec.len())
                })
        })
    }

    fn record_in_scope_intro_ts(&self, snap: &mut CachedReplaySnapshot, lp_id: &str, ts_ms: i64) {
        let Some(&idx) = self.derived_indices.edition_lp_index.get(lp_id) else {
            return;
        };
        if idx >= snap.first_intro_ms_by_edition_lp.len() {
            return;
        }
        let prev = snap.first_intro_ms_by_edition_lp[idx];
        if ts_ms >= prev {
            return;
        }
        if prev != i64::MAX {
            let old_day = prev.div_euclid(MS_PER_DAY);
            if let Some(count) = snap.new_introduced_by_day.get_mut(&old_day) {
                *count = count.saturating_sub(1);
            }
        }
        snap.first_intro_ms_by_edition_lp[idx] = ts_ms;
        let new_day = ts_ms.div_euclid(MS_PER_DAY);
        *snap.new_introduced_by_day.entry(new_day).or_insert(0) += 1;
    }

    fn mark_known_lp(&self, snap: &mut CachedReplaySnapshot, lp_id: &str, ts_ms: i64) {
        let Some(&idx) = self.derived_indices.known_lp_index.get(lp_id) else {
            return;
        };
        if idx >= snap.known_mask.len() || snap.known_mask[idx] {
            return;
        }
        snap.known_mask[idx] = true;

        let prompt_count = self.derived_indices.pack_prompts_by_idx.len();
        if snap.prompt_no_prereq_ok.len() != prompt_count
            || snap.prompt_with_prereq_ok.len() != prompt_count
            || snap.prompt_counted.len() != prompt_count
            || snap.eligible_pack_by_anchor_no_prereq.len() != self.derived_indices.known_lp_count
            || snap.eligible_pack_by_anchor_with_prereq.len() != self.derived_indices.known_lp_count
            || snap.unlocked_at_ms_by_known_lp.len() != self.derived_indices.known_lp_count
        {
            snap.pack_eligibility_stale = true;
            return;
        }

        // Becoming known lets prompts anchored at `lp_id` count without prereq checks.
        for &p_idx in &self.derived_indices.prompts_anchored_by_known_lp[idx] {
            if snap.prompt_no_prereq_ok[p_idx] && !snap.prompt_counted[p_idx] {
                snap.prompt_counted[p_idx] = true;
                snap.eligible_pack_prompt_count = snap.eligible_pack_prompt_count.saturating_add(1);
            }
        }

        for &p_idx in &self.derived_indices.prompts_depending_on_lp[idx] {
            let Some(meta) = self.derived_indices.pack_prompts_by_idx[p_idx].as_ref() else {
                continue;
            };
            if !snap.prompt_no_prereq_ok[p_idx]
                && is_pack_prompt_meta_eligible(meta, &snap.known_mask, false)
            {
                snap.prompt_no_prereq_ok[p_idx] = true;
                snap.eligible_pack_by_anchor_no_prereq[meta.anchor_lp_idx] = true;
            }
            if snap.prompt_no_prereq_ok[p_idx]
                && !snap.prompt_with_prereq_ok[p_idx]
                && is_pack_prompt_meta_eligible(meta, &snap.known_mask, true)
            {
                snap.prompt_with_prereq_ok[p_idx] = true;
                snap.eligible_pack_by_anchor_with_prereq[meta.anchor_lp_idx] = true;
                if snap.unlocked_at_ms_by_known_lp[meta.anchor_lp_idx] == i64::MAX {
                    snap.unlocked_at_ms_by_known_lp[meta.anchor_lp_idx] = ts_ms;
                }
            }
            let now_counted = snap.prompt_no_prereq_ok[p_idx]
                && (snap.known_mask[meta.anchor_lp_idx] || snap.prompt_with_prereq_ok[p_idx]);
            if now_counted && !snap.prompt_counted[p_idx] {
                snap.prompt_counted[p_idx] = true;
                snap.eligible_pack_prompt_count = snap.eligible_pack_prompt_count.saturating_add(1);
            }
        }
    }

    fn recompute_pack_eligibility(&self, snap: &mut CachedReplaySnapshot) {
        let count = self.derived_indices.known_lp_count;
        if snap.known_mask.len() != count {
            snap.pack_eligibility_stale = false;
            return;
        }
        if snap.eligible_pack_by_anchor_no_prereq.len() != count {
            snap.eligible_pack_by_anchor_no_prereq.resize(count, false);
        }
        if snap.eligible_pack_by_anchor_with_prereq.len() != count {
            snap.eligible_pack_by_anchor_with_prereq
                .resize(count, false);
        }
        let prompt_count = self.derived_indices.pack_prompts_by_idx.len();
        snap.prompt_no_prereq_ok.resize(prompt_count, false);
        snap.prompt_with_prereq_ok.resize(prompt_count, false);
        snap.prompt_counted.resize(prompt_count, false);
        snap.eligible_pack_by_anchor_no_prereq.fill(false);
        snap.eligible_pack_by_anchor_with_prereq.fill(false);
        let mut eligible_count = 0usize;
        for (p_idx, meta_opt) in self.derived_indices.pack_prompts_by_idx.iter().enumerate() {
            let Some(meta) = meta_opt else {
                snap.prompt_no_prereq_ok[p_idx] = false;
                snap.prompt_with_prereq_ok[p_idx] = false;
                snap.prompt_counted[p_idx] = false;
                continue;
            };
            let base_ok = is_pack_prompt_meta_eligible(meta, &snap.known_mask, false);
            snap.prompt_no_prereq_ok[p_idx] = base_ok;
            if !base_ok {
                snap.prompt_with_prereq_ok[p_idx] = false;
                snap.prompt_counted[p_idx] = false;
                continue;
            }
            let anchor_idx = meta.anchor_lp_idx;
            snap.eligible_pack_by_anchor_no_prereq[anchor_idx] = true;
            let prereq_ok = is_pack_prompt_meta_eligible(meta, &snap.known_mask, true);
            snap.prompt_with_prereq_ok[p_idx] = prereq_ok;
            if prereq_ok {
                snap.eligible_pack_by_anchor_with_prereq[anchor_idx] = true;
            }
            let counted = snap.known_mask[anchor_idx] || prereq_ok;
            snap.prompt_counted[p_idx] = counted;
            if counted {
                eligible_count += 1;
            }
        }
        snap.eligible_pack_prompt_count = eligible_count;
        snap.pack_eligibility_stale = false;
    }

    fn sync_level_input_for_lp(&self, snap: &mut CachedReplaySnapshot, lp_id: &str) {
        let Some(&idx) = self.derived_indices.edition_lp_index.get(lp_id) else {
            return;
        };
        if idx >= snap.level_inputs.len() {
            return;
        }
        let mastery = snap.mastery_by_lp.get(lp_id);
        let record = snap.replayed_dual.dual.production_record(lp_id);
        let introduced = snap.pedagogy.introduced_lps.contains(lp_id);
        let placed_active = snap
            .placement
            .placed_items
            .get(lp_id)
            .is_some_and(|p| !p.demoted);
        snap.level_inputs[idx] =
            LevelLpInput::from_states(mastery, record, introduced, placed_active);
        snap.cached_level_stale = true;
    }

    fn apply_events_to_snapshot(&self, snap: &mut CachedReplaySnapshot, events: &[StoredEvent]) {
        for ev in events {
            let tick = ScheduleClockTick::from_millis_floor(ev.server_timestamp_ms);
            if snap.first_event_tick.is_none() {
                snap.first_event_tick = Some(tick);
            }
            snap.vocab_replay.apply_event_with_aliases(
                ev,
                Some(&self.vocab_catalog),
                &self.lp_aliases,
            );
            {
                let sess = snap
                    .replayed_sessions
                    .entry(ev.session_id.clone())
                    .or_default();
                self.apply_event_to_replayed_session(sess, ev);
            }
            let sid = ev.session_id.as_str();
            match &ev.payload {
                LearnerEventPayload::PromptAssigned {
                    prompt_id,
                    target_lp_ids,
                    ..
                } => {
                    snap.novelty_turn_seq = snap.novelty_turn_seq.saturating_add(1);
                    let turn_seq = snap.novelty_turn_seq;
                    snap.novelty_exposures
                        .entry(prompt_id.clone())
                        .and_modify(|(count, last)| {
                            *count = count.saturating_add(1);
                            *last = turn_seq;
                        })
                        .or_insert((1, turn_seq));
                    let turn_start_level = self
                        .compute_level_breakdown_for_snapshot(snap)
                        .progress
                        .level;
                    snap.turn_start_level_by_session
                        .insert(ev.session_id.clone(), turn_start_level);
                    let mut baseline_lps: Vec<String> = target_lp_ids
                        .iter()
                        .map(|lp| self.canonical_lp_id(lp).to_owned())
                        .collect();
                    if let Some(meta) = self.pack_meta.get(prompt_id) {
                        baseline_lps.push(meta.target_lp.clone());
                        baseline_lps.extend(meta.support_lps.iter().cloned());
                    }
                    if let Some((lat, _)) = self.lattices.get(prompt_id) {
                        baseline_lps.extend(lat.all_target_lps().into_iter().map(|lp| lp.0));
                    }
                    self.begin_question_baseline(
                        snap,
                        sid,
                        prompt_id,
                        false,
                        true,
                        baseline_lps,
                        tick,
                        ev.server_timestamp_ms,
                    );
                    snap.placement
                        .last_organic_turn_start_ms_by_session
                        .insert(ev.session_id.clone(), ev.server_timestamp_ms);
                    snap.placement.organic_turn_had_error_by_session.remove(sid);
                    snap.placement.organic_turn_hints_by_session.remove(sid);
                    if let Some(prev_deal) = snap.active_deal_by_session.remove(sid) {
                        snap.update_recent_deal(prev_deal.deal_seq, |entry| {
                            if entry.outcome == "in_progress" {
                                entry.outcome = "superseded";
                            }
                        });
                    }

                    let count = snap
                        .dual_session_turn_counts
                        .entry(ev.session_id.clone())
                        .or_insert(0);
                    *count += 1;
                    snap.dual_session_opportunity.insert(
                        ev.session_id.clone(),
                        format!("{sid}:{}", format_turn_id(*count)),
                    );

                    snap.pedagogy_served_seq = snap.pedagogy_served_seq.saturating_add(1);
                    let ped_count = snap
                        .pedagogy_session_turn_counts
                        .entry(ev.session_id.clone())
                        .or_insert(0);
                    *ped_count = ped_count.saturating_add(1);
                    let turn_id = format_turn_id(*ped_count);
                    snap.pedagogy
                        .last_served_seq_by_prompt
                        .insert(prompt_id.clone(), snap.pedagogy_served_seq);
                    if let Some(meta) = self.pack_meta.get(prompt_id) {
                        snap.pedagogy
                            .last_served_seq_by_lp
                            .insert(meta.target_lp.clone(), snap.pedagogy_served_seq);
                        snap.pedagogy_active_by_session.insert(
                            ev.session_id.clone(),
                            ActivePedagogyTurn {
                                turn_id: turn_id.clone(),
                                target_lp: meta.target_lp.clone(),
                                origin_mode: DealMode::Practice,
                                in_teach_card: false,
                                reteach: false,
                                srs_update_eligible: true,
                                moved_on: false,
                                abstained: false,
                                error_lps: BTreeSet::new(),
                                unaided_correct_lps: BTreeSet::new(),
                            },
                        );
                    } else {
                        snap.pedagogy_active_by_session.remove(sid);
                    }

                    if let Some(active_turn) = self.new_active_turn(turn_id.clone(), prompt_id) {
                        snap.score_turns_by_session
                            .insert(ev.session_id.clone(), active_turn);
                    } else {
                        snap.score_turns_by_session.remove(sid);
                    }

                    let lp_id = self
                        .pack_meta
                        .get(prompt_id)
                        .map(|m| m.target_lp.clone())
                        .or_else(|| {
                            self.prompt_spec(prompt_id)
                                .map(|s| s.anchor_lp.as_str().to_owned())
                        })
                        .unwrap_or_default();
                    let deal_seq = snap.next_deal_seq;
                    snap.next_deal_seq = snap.next_deal_seq.saturating_add(1);
                    let default_deal_mode = self
                        .pack_meta
                        .contains_key(prompt_id)
                        .then(|| "practice".to_owned());
                    snap.active_deal_by_session.insert(
                        ev.session_id.clone(),
                        ActiveDealMeta {
                            prompt_id: prompt_id.clone(),
                            lp_id: lp_id.clone(),
                            deal_mode: default_deal_mode.clone(),
                            reteach: false,
                            action: SelectionReason::None,
                            early_consolidation_reason: None,
                            srs_update_eligible: true,
                            stop_cue: false,
                            activity_channel: EvidenceChannel::SentenceProduction,
                            deal_seq,
                            teach_example_id: None,
                        },
                    );
                    snap.push_recent_deal(RecentDealEntry {
                        deal_seq,
                        prompt_id: prompt_id.clone(),
                        lp_id,
                        deal_mode: default_deal_mode,
                        action: SelectionReason::None,
                        srs_update_eligible: true,
                        stop_cue: false,
                        timestamp_ms: ev.server_timestamp_ms,
                        outcome: "in_progress",
                        score_delta: 0,
                    });
                }
                LearnerEventPayload::PreviewCommand {
                    action, argument, ..
                } => match action.as_str() {
                    CORE_DEAL_ACTION => {
                        if let Some(mode) = argument.as_deref().and_then(DealMode::parse) {
                            if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid) {
                                turn.origin_mode = mode;
                                turn.in_teach_card = mode == DealMode::Teach;
                            }
                            if let Some(turn) = snap.score_turns_by_session.get_mut(sid) {
                                turn.origin_mode = mode;
                                turn.in_teach_card = mode == DealMode::Teach;
                            }
                            if let Some(deal) = snap.active_deal_by_session.get_mut(sid) {
                                let dm = Some(mode.as_str().to_owned());
                                deal.deal_mode = dm.clone();
                                let seq = deal.deal_seq;
                                snap.update_recent_deal(seq, |entry| {
                                    entry.deal_mode = dm;
                                });
                            }
                        }
                    }
                    CORE_SELECTION_META_ACTION => {
                        if let Some(meta) =
                            argument.as_deref().and_then(SelectionMetaRecord::decode)
                        {
                            let stop_cue =
                                meta.stop_cue || meta.reason == SelectionReason::EarlyConsolidation;
                            if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid) {
                                turn.srs_update_eligible = meta.srs_update_eligible;
                                turn.reteach = meta.reteach && turn.origin_mode == DealMode::Teach;
                            }
                            if let Some(baseline) =
                                snap.active_question_baseline_by_session.get_mut(sid)
                            {
                                baseline.srs_update_eligible = meta.srs_update_eligible;
                            }
                            if let Some(turn) = snap.score_turns_by_session.get_mut(sid) {
                                turn.srs_update_eligible = meta.srs_update_eligible;
                                turn.reteach = meta.reteach && turn.origin_mode == DealMode::Teach;
                                turn.teach_example_id = meta.teach_example_id.clone();
                            }
                            if let Some(deal) = snap.active_deal_by_session.get_mut(sid) {
                                deal.action = meta.reason;
                                deal.early_consolidation_reason = meta.early_consolidation_reason;
                                deal.srs_update_eligible = meta.srs_update_eligible;
                                deal.stop_cue = stop_cue;
                                deal.reteach = meta.reteach;
                                deal.teach_example_id = meta.teach_example_id;
                                if let Some(dm) = meta.deal_mode {
                                    deal.deal_mode = Some(dm.as_str().to_owned());
                                }
                                let seq = deal.deal_seq;
                                let dm_clone = deal.deal_mode.clone();
                                snap.update_recent_deal(seq, |entry| {
                                    entry.action = meta.reason;
                                    entry.srs_update_eligible = meta.srs_update_eligible;
                                    entry.stop_cue = stop_cue;
                                    if dm_clone.is_some() {
                                        entry.deal_mode = dm_clone;
                                    }
                                });
                            }
                            if let Some(cursor) = meta.next_tail_cursor {
                                snap.tail_cursor = cursor;
                            }
                        }
                    }
                    CORE_BOOST_DAILY_NEW_ACTION => {
                        if let Some((day, delta, floor)) = argument
                            .as_deref()
                            .and_then(decode_boost_daily_new_arg_with_floor)
                        {
                            let entry = snap.daily_new_boosts_by_day.entry(day).or_insert(0);
                            *entry = entry.saturating_add(delta);
                            if let Some(floor_cap) = floor {
                                snap.daily_new_boost_floors_by_day
                                    .entry(day)
                                    .and_modify(|prev| *prev = (*prev).max(floor_cap))
                                    .or_insert(floor_cap);
                            }
                        }
                    }
                    ACTION_VOCAB_DEAL => {
                        snap.pedagogy_served_seq = snap.pedagogy_served_seq.saturating_add(1);
                        snap.pedagogy_active_by_session.remove(sid);
                        snap.score_turns_by_session.remove(sid);
                        if let Some(prev_deal) = snap.active_deal_by_session.remove(sid) {
                            snap.update_recent_deal(prev_deal.deal_seq, |entry| {
                                if entry.outcome == "in_progress" {
                                    entry.outcome = "superseded";
                                }
                            });
                        }
                        if let Some(mut rec) = argument.as_deref().and_then(decode_vocab_deal) {
                            if let Some(ref mut lp) = rec.lp_id {
                                *lp = self.canonical_lp_id(lp).to_owned();
                            }
                            if let Some(cursor) = rec.next_vocab_tail_cursor {
                                snap.vocab_tail_cursor = cursor;
                            }
                            let resolved_lp = rec
                                .lp_id
                                .or_else(|| {
                                    VocabItemId::new(&rec.vocab_item_id)
                                        .ok()
                                        .and_then(|id| self.vocab_catalog.find(&id))
                                        .map(|spec| spec.lp_id.as_str().to_owned())
                                })
                                .unwrap_or_default();
                            let reason = rec
                                .selection_reason
                                .as_deref()
                                .map(SelectionReason::parse)
                                .unwrap_or(if rec.optional_practice {
                                    SelectionReason::EarlyConsolidation
                                } else {
                                    SelectionReason::None
                                });
                            let consolidation_reason = rec
                                .consolidation_reason
                                .as_deref()
                                .and_then(parse_consolidation_reason);
                            let vocab_srs_eligible = argument
                                .as_deref()
                                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                                .and_then(|v| v.get("srs_update_eligible").and_then(Value::as_bool))
                                .unwrap_or(true);
                            let vocab_stop_cue = reason == SelectionReason::EarlyConsolidation
                                || rec.optional_practice;
                            self.begin_question_baseline(
                                snap,
                                sid,
                                &rec.vocab_item_id,
                                true,
                                vocab_srs_eligible,
                                if resolved_lp.is_empty() {
                                    Vec::new()
                                } else {
                                    vec![resolved_lp.clone()]
                                },
                                tick,
                                ev.server_timestamp_ms,
                            );
                            let deal_seq = snap.next_deal_seq;
                            snap.next_deal_seq = snap.next_deal_seq.saturating_add(1);
                            snap.active_deal_by_session.insert(
                                ev.session_id.clone(),
                                ActiveDealMeta {
                                    prompt_id: rec.vocab_item_id.clone(),
                                    lp_id: resolved_lp.clone(),
                                    deal_mode: rec.deal_mode.clone(),
                                    reteach: false,
                                    action: reason,
                                    early_consolidation_reason: consolidation_reason,
                                    srs_update_eligible: vocab_srs_eligible,
                                    stop_cue: vocab_stop_cue,
                                    activity_channel: EvidenceChannel::VocabStandalone,
                                    deal_seq,
                                    teach_example_id: None,
                                },
                            );
                            snap.push_recent_deal(RecentDealEntry {
                                deal_seq,
                                prompt_id: rec.vocab_item_id,
                                lp_id: resolved_lp,
                                deal_mode: rec.deal_mode,
                                action: reason,
                                srs_update_eligible: vocab_srs_eligible,
                                stop_cue: vocab_stop_cue,
                                timestamp_ms: ev.server_timestamp_ms,
                                outcome: "in_progress",
                                score_delta: 0,
                            });
                        }
                    }
                    ACTION_VOCAB_GRADED => {
                        let decoded_graded =
                            argument.as_deref().and_then(decode_vocab_graded).map(|mut rec| {
                                rec.lp_id = self.canonical_lp_id(&rec.lp_id).to_owned();
                                rec
                            });
                        if let Some(ref rec) = decoded_graded {
                            self.ensure_question_lp_baselines(
                                snap,
                                sid,
                                EvidenceChannel::VocabStandalone,
                                std::iter::once(rec.lp_id.as_str()),
                                tick,
                            );
                            snap.total_score =
                                snap.total_score.saturating_add(u64::from(rec.score_delta));
                            if rec.completed {
                                if snap.placement.dismiss_count > 0 {
                                    snap.placement.turns_since_dismiss =
                                        snap.placement.turns_since_dismiss.saturating_add(1);
                                }
                                if let Some(deal) = snap.active_deal_by_session.remove(sid) {
                                    let outcome = if rec.abstained {
                                        "abstained"
                                    } else if rec.given_up {
                                        "given_up"
                                    } else {
                                        "completed"
                                    };
                                    snap.update_recent_deal(deal.deal_seq, |entry| {
                                        entry.outcome = outcome;
                                        entry.score_delta = rec.score_delta;
                                    });
                                }
                            }
                        }
                        let had_vocab_first_seen = decoded_graded.as_ref().is_some_and(|rec| {
                            snap.replayed_dual.vocab_first_seen_ms.contains_key(&rec.lp_id)
                        });
                        let vocab_rating = replay_vocab_into_dual_ingestor_with_meta_and_aliases(
                            std::slice::from_ref(ev),
                            &self.scheduler,
                            &mut snap.replayed_dual.dual,
                            &mut snap.replayed_dual.vocab_first_seen_ms,
                            &mut snap.replayed_dual.delayed_recalls_by_lp,
                            &self.lp_aliases,
                        );
                        if let Some(ref rec) = decoded_graded {
                            if let Some(rating) = vocab_rating
                                && let Some(baseline) =
                                    snap.active_question_baseline_by_session.get_mut(sid)
                            {
                                let key = (rec.lp_id.clone(), 1);
                                baseline.applied_ratings.insert(key.clone(), rating);
                                if rating == Rating::Again {
                                    if rec.given_up {
                                        baseline.reveal_lapsed_lps.insert(key);
                                    } else {
                                        baseline.try_lapsed_lps.insert(key);
                                    }
                                }
                            }
                            if snap.placement.placed_items.contains_key(&rec.lp_id) {
                                if !had_vocab_first_seen {
                                    snap.replayed_dual.vocab_first_seen_ms.remove(&rec.lp_id);
                                }
                            } else if let Some(&ts) =
                                snap.replayed_dual.vocab_first_seen_ms.get(&rec.lp_id)
                            {
                                self.record_in_scope_intro_ts(snap, &rec.lp_id, ts);
                            }
                            if rec.completed {
                                if !rec.abstained {
                                    snap.vocab_introduced_lps.insert(rec.lp_id.clone());
                                    self.mark_known_lp(snap, &rec.lp_id, ev.server_timestamp_ms);
                                }
                                self.finalize_vocab_question_diff(
                                    snap,
                                    sid,
                                    rec,
                                    ev.server_timestamp_ms,
                                    tick,
                                );
                            }
                        }
                    }
                    PLACEMENT_ACTION_STARTED => {
                        if let Some(started) = argument
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<PlacementStartedPayload>(s).ok())
                        {
                            snap.pedagogy_active_by_session.remove(sid);
                            snap.score_turns_by_session.remove(sid);
                            snap.placement_sentence_turns_by_session.remove(sid);
                            snap.issued_batches_by_session.remove(sid);
                            snap.active_question_baseline_by_session.remove(sid);
                            if let Some(prev_deal) = snap.active_deal_by_session.remove(sid) {
                                snap.update_recent_deal(prev_deal.deal_seq, |entry| {
                                    if entry.outcome == "in_progress" {
                                        entry.outcome = "superseded";
                                    }
                                });
                            }
                            let mut run = PlacementRunState::new(
                                started.placement_id,
                                started.seed_salt,
                                self.placement_curriculum.grammar_order.len(),
                                self.placement_curriculum.vocab_order.len(),
                            );
                            run.max_turns = started.max_turns;
                            snap.placement
                                .active_run_by_session
                                .insert(ev.session_id.clone(), run);
                        }
                    }
                    PLACEMENT_ACTION_DEAL => {
                        if let Some(mut deal) = argument
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<PlacementDealPayload>(s).ok())
                        {
                            deal.lp_id = self.canonical_lp_id(&deal.lp_id).to_owned();
                            self.begin_question_baseline(
                                snap,
                                sid,
                                &deal.prompt_or_vocab_id,
                                deal.is_vocab_standalone,
                                false,
                                vec![deal.lp_id.clone()],
                                tick,
                                ev.server_timestamp_ms,
                            );
                            if let Some(run) = snap.placement.active_run_by_session.get_mut(sid) {
                                run.apply_deal(&deal, ev.server_timestamp_ms);
                            }
                            if !deal.is_vocab_standalone
                                && let Some(mut turn) = self.new_active_turn_inner(
                                    deal.turn_id.clone(),
                                    &deal.prompt_or_vocab_id,
                                    false,
                                )
                            {
                                turn.origin_mode = DealMode::Placement;
                                turn.in_teach_card = false;
                                turn.srs_update_eligible = false;
                                snap.placement_sentence_turns_by_session
                                    .insert(ev.session_id.clone(), turn);
                            } else {
                                snap.placement_sentence_turns_by_session.remove(sid);
                            }
                        }
                    }
                    PLACEMENT_ACTION_INPUT => {
                        if let Some(inp) = argument
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<PlacementInputPayload>(s).ok())
                        {
                            if let Some(baseline) =
                                snap.active_question_baseline_by_session.get_mut(sid)
                            {
                                baseline.had_input = true;
                            }
                            if let Some(run) = snap.placement.active_run_by_session.get_mut(sid)
                                && let Some(ref mut deal) = run.active_deal
                                && deal.turn_id == inp.turn_id
                            {
                                deal.had_error |= inp.had_error;
                            }
                            if let Some(ref text) = inp.input
                                && let Some(turn) =
                                    snap.placement_sentence_turns_by_session.get_mut(sid)
                                && turn.turn_id == inp.turn_id
                            {
                                let _ = turn.session.submit(text);
                            }
                        }
                    }
                    PLACEMENT_ACTION_TURN_RECORDED => {
                        if let Some(mut rec) = argument.as_deref().and_then(|s| {
                            serde_json::from_str::<PlacementTurnRecordedPayload>(s).ok()
                        }) {
                            rec.lp_id = self.canonical_lp_id(&rec.lp_id).to_owned();
                            snap.placement_sentence_turns_by_session.remove(sid);
                            if let Some(run) = snap.placement.active_run_by_session.get_mut(sid) {
                                run.apply_turn_outcome(&self.placement_curriculum, &rec);
                            }
                            self.finalize_placement_question_diff(
                                snap,
                                sid,
                                &rec,
                                ev.server_timestamp_ms,
                                tick,
                            );
                        }
                    }
                    PLACEMENT_ACTION_COMPLETED => {
                        if let Some(comp) = argument
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<PlacementCompletedPayload>(s).ok())
                        {
                            snap.placement.active_run_by_session.remove(sid);
                            snap.placement_sentence_turns_by_session.remove(sid);
                            snap.placement.placement_completed = true;
                            snap.placement.completed_runs =
                                snap.placement.completed_runs.saturating_add(1);
                            snap.placement.last_turns_spent = comp.turns_spent;
                            snap.placement.last_grammar_lo = comp.grammar_lo;
                            snap.placement.last_vocab_lo = comp.vocab_lo;
                            snap.placement.prs_streak = 0;
                            for mut entry in comp.items {
                                if !entry.tier.grants_memory() {
                                    continue;
                                }
                                entry.lp_id = self.canonical_lp_id(&entry.lp_id).to_owned();
                                if let Ok(lp_rec) = build_placed_lp_record(
                                    &self.scheduler,
                                    entry.tier,
                                    entry.target_s90_days,
                                    tick,
                                ) {
                                    let track_p_eligible = entry.track_p_eligible
                                        && (!self.is_pack_backed()
                                            || self.has_edition_promptable_sentence(&entry.lp_id));
                                    let vocab_eligible = !track_p_eligible
                                        && self.has_vocab_item_for_lp(&entry.lp_id);
                                    let seeded = if track_p_eligible {
                                        let ok = snap
                                            .replayed_dual
                                            .dual
                                            .seed_placement_production(&entry.lp_id, lp_rec);
                                        if ok {
                                            snap.pedagogy
                                                .introduced_lps
                                                .insert(entry.lp_id.clone());
                                            self.mark_known_lp(
                                                snap,
                                                &entry.lp_id,
                                                ev.server_timestamp_ms,
                                            );
                                        }
                                        ok
                                    } else if vocab_eligible {
                                        snap.replayed_dual
                                            .dual
                                            .seed_placement_vocab(&entry.lp_id, lp_rec)
                                    } else {
                                        false
                                    };
                                    let record_placed = seeded
                                        || (!track_p_eligible
                                            && !vocab_eligible
                                            && !snap.placement.placed_items.contains_key(&entry.lp_id));
                                    if record_placed {
                                        let lp_id_ref = entry.lp_id.clone();
                                        snap.placement.placed_items.insert(
                                            entry.lp_id,
                                            PlacedItemMeta {
                                                tier: entry.tier,
                                                domain: entry.domain,
                                                band_rank: entry.band_rank,
                                                track_p_seeded: track_p_eligible,
                                                verified: entry.tier
                                                    == PlacementEvidenceKind::PlacementDirectPass
                                                    || entry.tier
                                                        == PlacementEvidenceKind::PlacementVocabPass,
                                                demoted: false,
                                            },
                                        );
                                        self.sync_level_input_for_lp(snap, &lp_id_ref);
                                    }
                                }
                            }
                            self.refresh_high_water_level(snap);
                        }
                    }
                    PLACEMENT_ACTION_OFFER_DISMISSED => {
                        let dismissed_at_secs = argument
                            .as_deref()
                            .and_then(|s| {
                                serde_json::from_str::<PlacementOfferDismissedPayload>(s).ok()
                            })
                            .map(|p| {
                                ScheduleClockTick::from_millis_floor(p.dismissed_at_ms).as_secs()
                            })
                            .unwrap_or_else(|| tick.as_secs());
                        snap.placement.prs_streak = 0;
                        snap.placement.dismiss_count =
                            snap.placement.dismiss_count.saturating_add(1);
                        snap.placement.turns_since_dismiss = 0;
                        snap.placement.cooldown_until_sec =
                            dismissed_at_secs.saturating_add(PLACEMENT_DISMISS_COOLDOWN_SECS);
                    }
                    PLACEMENT_ACTION_EXITED => {}
                    CORE_PREFETCH_BATCH_ACTION => {
                        if let Some(batch) = argument
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<IssuedPrefetchBatch>(s).ok())
                        {
                            snap.next_batch_seq = snap.next_batch_seq.saturating_add(1);
                            let queue = snap
                                .issued_batches_by_session
                                .entry(ev.session_id.clone())
                                .or_default();
                            if let Some(existing) =
                                queue.iter_mut().find(|b| b.batch_id == batch.batch_id)
                            {
                                let prev_closed = std::mem::take(&mut existing.closed_card_indices);
                                *existing = batch;
                                existing.closed_card_indices = prev_closed;
                            } else {
                                if queue.len() >= MAX_ISSUED_BATCHES_PER_SESSION {
                                    queue.pop_front();
                                }
                                queue.push_back(batch);
                            }
                        }
                    }
                    CORE_FLUSH_ACTION_ACK => {
                        if let Some(ack) = argument
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<FlushActionAckRecord>(s).ok())
                        {
                            let queue = snap
                                .committed_action_ids_by_session
                                .entry(ev.session_id.clone())
                                .or_default();
                            for aid in ack.action_request_ids {
                                if !queue.contains(&aid) {
                                    if queue.len() >= MAX_COMMITTED_ACTION_IDS_PER_SESSION {
                                        queue.pop_front();
                                    }
                                    queue.push_back(aid);
                                }
                            }
                            if !ack.closed_cards.is_empty()
                                && let Some(batches) =
                                    snap.issued_batches_by_session.get_mut(&ev.session_id)
                            {
                                for coord in ack.closed_cards {
                                    if let Some(batch) =
                                        batches.iter_mut().find(|b| b.batch_id == coord.batch_id)
                                    {
                                        batch.closed_card_indices.insert(coord.card_idx);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                },
                LearnerEventPayload::AttemptApplied {
                    prompt_id,
                    accepted,
                    display_mask,
                    evidence,
                    ..
                } => {
                    let evidence = self.canonicalize_evidence(evidence);
                    let evidence = evidence.as_ref();
                    let srs_eligible = snap
                        .active_deal_by_session
                        .get(sid)
                        .is_none_or(|d| d.srs_update_eligible);
                    let decoded = CoreJournalEntry::decode(display_mask);
                    if matches!(
                        decoded,
                        Some(
                            CoreJournalEntry::Input { .. }
                                | CoreJournalEntry::OffTarget { .. }
                                | CoreJournalEntry::TriedOnly { .. }
                        )
                    ) && let Some(baseline) =
                        snap.active_question_baseline_by_session.get_mut(sid)
                    {
                        baseline.had_input = true;
                    }
                    if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid)
                        && matches!(
                            decoded,
                            Some(
                                CoreJournalEntry::Input { .. } | CoreJournalEntry::OffTarget { .. }
                            )
                        )
                    {
                        turn.in_teach_card = false;
                    }
                    let non_teach_target_lp = self.pack_meta.get(prompt_id).and_then(|meta| {
                        let turn = snap.pedagogy_active_by_session.get(sid)?;
                        is_non_teach_pack_turn(turn.origin_mode, turn.in_teach_card, turn.reteach)
                            .then_some(meta.target_lp.as_str())
                    });
                    let allow_assisted_to_error = matches!(
                        decoded,
                        Some(CoreJournalEntry::Nudge {
                            kind: CueKind::Part,
                            ..
                        })
                    );
                    self.ensure_question_lp_baselines(
                        snap,
                        sid,
                        EvidenceChannel::SentenceProduction,
                        evidence.iter().map(|r| r.lp_id.as_str()),
                        tick,
                    );
                    if let Some(turn) = snap.score_turns_by_session.get_mut(sid)
                        && let Some(ref entry) = decoded
                    {
                        apply_journal_entry(turn, entry);
                        if !turn.in_teach_card
                            && let Some(deal) = snap.active_deal_by_session.get_mut(sid)
                        {
                            deal.deal_mode = Some(turn.effective_deal_mode().as_str().to_owned());
                        }
                    }
                    let lapse_is_reveal = matches!(
                        decoded,
                        Some(CoreJournalEntry::Nudge {
                            kind: CueKind::Part,
                            ..
                        })
                    );
                    self.ingest_production_evidence(
                        snap,
                        ev,
                        prompt_id,
                        evidence,
                        tick,
                        srs_eligible,
                        allow_assisted_to_error,
                        true,
                        non_teach_target_lp,
                        None,
                        lapse_is_reveal,
                    );
                    if !*accepted
                        && !matches!(
                            decoded,
                            Some(
                                CoreJournalEntry::NoOp
                                    | CoreJournalEntry::UnfinishedInput { .. }
                                    | CoreJournalEntry::Nudge { .. }
                            )
                        )
                    {
                        snap.placement
                            .organic_turn_had_error_by_session
                            .insert(ev.session_id.clone(), true);
                        snap.placement.prs_streak = 0;
                    }
                    if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid) {
                        record_turn_evidence(turn, evidence);
                    }
                    if !evidence.is_empty() {
                        self.refresh_high_water_level(snap);
                    }
                }
                LearnerEventPayload::AttemptSubmitted {
                    prompt_id,
                    completed,
                    display_mask,
                    evidence,
                    ..
                } => {
                    let evidence = self.canonicalize_evidence(evidence);
                    let evidence = evidence.as_ref();
                    let srs_eligible = snap
                        .active_deal_by_session
                        .get(sid)
                        .is_none_or(|d| d.srs_update_eligible);
                    let decoded = CoreJournalEntry::decode(display_mask);
                    if matches!(
                        decoded,
                        Some(
                            CoreJournalEntry::Input { .. }
                                | CoreJournalEntry::OffTarget { .. }
                                | CoreJournalEntry::TriedOnly { .. }
                        )
                    ) && let Some(baseline) =
                        snap.active_question_baseline_by_session.get_mut(sid)
                    {
                        baseline.had_input = true;
                    }
                    if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid) {
                        if matches!(
                            decoded,
                            Some(
                                CoreJournalEntry::BeginPractice
                                    | CoreJournalEntry::Input { .. }
                                    | CoreJournalEntry::OffTarget { .. }
                            )
                        ) {
                            turn.in_teach_card = false;
                        }
                        if matches!(decoded, Some(CoreJournalEntry::MovedOn)) {
                            turn.moved_on = true;
                        }
                    }
                    let non_teach_target_lp = self.pack_meta.get(prompt_id).and_then(|meta| {
                        let turn = snap.pedagogy_active_by_session.get(sid)?;
                        is_non_teach_pack_turn(turn.origin_mode, turn.in_teach_card, turn.reteach)
                            .then_some(meta.target_lp.as_str())
                    });
                    self.ensure_question_lp_baselines(
                        snap,
                        sid,
                        EvidenceChannel::SentenceProduction,
                        evidence.iter().map(|r| r.lp_id.as_str()),
                        tick,
                    );
                    if let Some(turn) = snap.score_turns_by_session.get_mut(sid)
                        && let Some(ref entry) = decoded
                    {
                        if !*completed {
                            record_journal_tried_attempt(turn, entry);
                        }
                        apply_journal_entry(turn, entry);
                        if !turn.in_teach_card
                            && let Some(deal) = snap.active_deal_by_session.get_mut(sid)
                        {
                            deal.deal_mode = Some(turn.effective_deal_mode().as_str().to_owned());
                        }
                    }
                    let card_credit_tier = if *completed {
                        snap.score_turns_by_session.get(sid).and_then(|turn| {
                            (turn.session.status() == SessionStatus::Completed)
                                .then(|| turn.session.metrics().credit_tier)
                        })
                    } else {
                        None
                    };
                    self.ingest_production_evidence(
                        snap,
                        ev,
                        prompt_id,
                        evidence,
                        tick,
                        srs_eligible,
                        false,
                        true,
                        non_teach_target_lp,
                        card_credit_tier,
                        false,
                    );
                    if matches!(decoded, Some(CoreJournalEntry::BeginPractice)) {
                        snap.placement
                            .last_organic_turn_start_ms_by_session
                            .insert(ev.session_id.clone(), ev.server_timestamp_ms);
                    } else if !*completed
                        && !matches!(
                            decoded,
                            Some(CoreJournalEntry::NoOp | CoreJournalEntry::UnfinishedInput { .. })
                        )
                        && evidence
                            .iter()
                            .any(|e| e.kind == StoreEvidenceKind::UnaidedError)
                    {
                        snap.placement
                            .organic_turn_had_error_by_session
                            .insert(ev.session_id.clone(), true);
                        snap.placement.prs_streak = 0;
                    }
                    if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid) {
                        record_turn_evidence(turn, evidence);
                    }
                    let mut ped_introduced_changed = false;
                    if *completed {
                        snap.turn_start_level_by_session.remove(sid);
                        let ped_turn = snap.pedagogy_active_by_session.remove(sid);
                        let completed_turn = snap.score_turns_by_session.remove(sid);
                        let sentence_session = completed_turn.as_ref().map(|t| t.session.clone());
                        let helped_retry = completed_turn
                            .as_ref()
                            .is_some_and(|t| t.hints_used > 0 || t.cue_step >= 2);
                        if let Some(ref turn) = ped_turn
                            && turn.srs_update_eligible
                        {
                            let record_intro =
                                !Self::is_placement_seeded_on_production(snap, &turn.target_lp);
                            snap.pedagogy.record_completed(
                                turn,
                                tick,
                                ev.server_timestamp_ms,
                                snap.pedagogy_served_seq,
                                helped_retry,
                                record_intro,
                            );
                            self.mark_known_lp(snap, &turn.target_lp, ev.server_timestamp_ms);
                            self.sync_level_input_for_lp(snap, &turn.target_lp);
                            if record_intro {
                                self.record_in_scope_intro_ts(
                                    snap,
                                    &turn.target_lp,
                                    ev.server_timestamp_ms,
                                );
                            }
                            ped_introduced_changed = true;
                        }
                        let (
                            score_delta,
                            credit_bps,
                            outcome,
                            one_shot_complete,
                            hints_used,
                            origin_mode,
                            turn_err,
                            closure_records,
                        ) = match completed_turn {
                            Some(turn) => {
                                let metrics = turn.session.metrics();
                                let had_err =
                                    ped_turn.as_ref().is_some_and(|pt| !pt.error_lps.is_empty())
                                        || evidence
                                            .iter()
                                            .any(|e| e.kind == StoreEvidenceKind::UnaidedError);
                                let completed_in_session =
                                    turn.session.status() == SessionStatus::Completed;
                                let outcome = if completed_in_session {
                                    match metrics.credit_tier {
                                        CreditTier::FullOneShot => "clean_one_shot",
                                        CreditTier::IterativePartial => "partial",
                                        CreditTier::AssistedPartial | CreditTier::None => {
                                            "assisted"
                                        }
                                    }
                                } else if had_err
                                    || evidence
                                        .iter()
                                        .any(|e| e.kind == StoreEvidenceKind::AssistedOrHint)
                                {
                                    "assisted"
                                } else {
                                    "clean_one_shot"
                                };
                                let mut closure = if completed_in_session {
                                    map_evidence_for_turn(
                                        turn.origin_mode,
                                        srs_eligible,
                                        self.pack_meta.get(prompt_id).map(|m| m.target_lp.as_str()),
                                        turn.cue_step,
                                        evidence_map_to_records(turn.session.evidence()),
                                    )
                                } else {
                                    evidence.to_vec()
                                };
                                if closure.is_empty() && !evidence.is_empty() {
                                    closure = evidence.to_vec();
                                }
                                if srs_eligible && let Some(ref pt) = ped_turn {
                                    for err_lp in &pt.error_lps {
                                        upsert_lp_evidence(
                                            &mut closure,
                                            err_lp,
                                            StoreEvidenceKind::UnaidedError,
                                        );
                                    }
                                }
                                (
                                    metrics.effective_score,
                                    metrics.credit_bps,
                                    outcome,
                                    metrics.one_shot_complete,
                                    turn.hints_used,
                                    turn.origin_mode,
                                    had_err,
                                    closure,
                                )
                            }
                            None => {
                                let had_err = evidence
                                    .iter()
                                    .any(|e| e.kind == StoreEvidenceKind::UnaidedError);
                                let outcome = if had_err
                                    || evidence
                                        .iter()
                                        .any(|e| e.kind == StoreEvidenceKind::AssistedOrHint)
                                {
                                    "assisted"
                                } else {
                                    "clean_one_shot"
                                };
                                (
                                    0,
                                    0,
                                    outcome,
                                    false,
                                    0,
                                    DealMode::Practice,
                                    had_err,
                                    evidence.to_vec(),
                                )
                            }
                        };
                        if matches!(origin_mode, DealMode::Teach | DealMode::Practice) {
                            snap.placement.note_organic_turn_completed(
                                sid,
                                one_shot_complete,
                                hints_used,
                                turn_err,
                                ev.server_timestamp_ms,
                            );
                        } else if snap.placement.dismiss_count > 0 {
                            snap.placement.turns_since_dismiss =
                                snap.placement.turns_since_dismiss.saturating_add(1);
                        }
                        if one_shot_complete
                            && hints_used == 0
                            && !turn_err
                            && srs_eligible
                            && origin_mode != DealMode::Teach
                            && origin_mode != DealMode::Placement
                            && let Some(meta) = self.pack_meta.get(prompt_id)
                        {
                            for sup_lp in &meta.support_lps {
                                if let Some(pmeta) = snap.placement.placed_items.get_mut(sup_lp)
                                    && pmeta.tier.is_implicit_credit()
                                    && !pmeta.verified
                                    && let Some(rec) = snap
                                        .active_question_baseline_by_session
                                        .get(sid)
                                        .and_then(|b| b.lp_befores.get(&(sup_lp.clone(), 0)))
                                        .and_then(|s| s.record.as_ref())
                                        .or_else(|| {
                                            snap.replayed_dual.dual.production().record(sup_lp)
                                        })
                                    && tick.elapsed_secs_since(rec.last_review_at)
                                        >= PLACEMENT_INCIDENTAL_VERIFY_MIN_AGE_SECS
                                {
                                    pmeta.verified = true;
                                }
                            }
                        }
                        snap.total_score = snap.total_score.saturating_add(u64::from(score_delta));
                        if let Some(deal) = snap.active_deal_by_session.remove(sid) {
                            snap.update_recent_deal(deal.deal_seq, |entry| {
                                entry.outcome = "completed";
                                entry.score_delta = score_delta;
                            });
                        }
                        if !evidence.is_empty() || ped_introduced_changed || snap.cached_level_stale
                        {
                            self.refresh_high_water_level(snap);
                        }
                        self.finalize_sentence_question_diff(
                            snap,
                            sid,
                            prompt_id,
                            outcome,
                            score_delta,
                            credit_bps,
                            srs_eligible,
                            ev.server_timestamp_ms,
                            tick,
                            &closure_records,
                            sentence_session.as_ref(),
                            false,
                        );
                    } else {
                        if !evidence.is_empty() || ped_introduced_changed {
                            self.refresh_high_water_level(snap);
                        }
                    }
                }
                LearnerEventPayload::HintIssued { hint_level, .. } => {
                    let h = snap
                        .placement
                        .organic_turn_hints_by_session
                        .entry(ev.session_id.clone())
                        .or_insert(0);
                    *h = (*h).max(*hint_level).max(1);
                    snap.placement.prs_streak = 0;
                    if let Some(turn) = snap.score_turns_by_session.get_mut(sid) {
                        if self.pack_meta.contains_key(&turn.prompt_id) {
                            if *hint_level > 0 {
                                let _ = turn.apply_pack_hint();
                            }
                        } else {
                            while turn.hints_used < *hint_level {
                                if !turn.apply_next_hint() {
                                    turn.hints_used = *hint_level;
                                    break;
                                }
                            }
                        }
                    }
                }
                LearnerEventPayload::PromptGivenUp {
                    prompt_id,
                    evidence,
                    ..
                } => {
                    let evidence = self.canonicalize_evidence(evidence);
                    let evidence = evidence.as_ref();
                    let srs_eligible = snap
                        .active_deal_by_session
                        .get(sid)
                        .is_none_or(|d| d.srs_update_eligible);
                    let (effective_evidence, allow_assisted_to_error) = self
                        .project_pack_give_up_evidence(
                            prompt_id,
                            snap.pedagogy_active_by_session.get(sid),
                            evidence,
                        );
                    let non_teach_target_lp = self.pack_meta.get(prompt_id).and_then(|meta| {
                        let turn = snap.pedagogy_active_by_session.get(sid)?;
                        is_non_teach_pack_turn(turn.origin_mode, turn.in_teach_card, turn.reteach)
                            .then_some(meta.target_lp.as_str())
                    });
                    self.ensure_question_lp_baselines(
                        snap,
                        sid,
                        EvidenceChannel::SentenceProduction,
                        effective_evidence.iter().map(|r| r.lp_id.as_str()),
                        tick,
                    );
                    self.ingest_production_evidence(
                        snap,
                        ev,
                        prompt_id,
                        &effective_evidence,
                        tick,
                        srs_eligible,
                        allow_assisted_to_error,
                        false,
                        non_teach_target_lp,
                        Some(CreditTier::AssistedPartial),
                        true,
                    );
                    snap.turn_start_level_by_session.remove(sid);
                    snap.placement.note_organic_turn_interrupted(sid, true);
                    let mut was_moved_on = false;
                    let mut ped_introduced_changed = false;
                    let mut ped_error_lps: Vec<String> = Vec::new();
                    if let Some(turn) = snap.pedagogy_active_by_session.remove(sid) {
                        was_moved_on = turn.moved_on;
                        if srs_eligible {
                            ped_error_lps.extend(turn.error_lps.iter().cloned());
                        }
                        if turn.srs_update_eligible && !turn.in_teach_card {
                            let record_intro =
                                !Self::is_placement_seeded_on_production(snap, &turn.target_lp);
                            if turn.moved_on {
                                snap.pedagogy.record_moved_on(
                                    &turn,
                                    tick,
                                    ev.server_timestamp_ms,
                                    snap.pedagogy_served_seq,
                                    record_intro,
                                );
                            } else {
                                snap.pedagogy.record_given_up(
                                    &turn,
                                    tick,
                                    ev.server_timestamp_ms,
                                    record_intro,
                                );
                            }
                            self.mark_known_lp(snap, &turn.target_lp, ev.server_timestamp_ms);
                            self.sync_level_input_for_lp(snap, &turn.target_lp);
                            if record_intro {
                                self.record_in_scope_intro_ts(
                                    snap,
                                    &turn.target_lp,
                                    ev.server_timestamp_ms,
                                );
                            }
                            ped_introduced_changed = true;
                        }
                    }
                    let mut closure_records = effective_evidence.to_vec();
                    let mut give_up_session: Option<GradeSession> = None;
                    if let Some(mut turn) = snap.score_turns_by_session.remove(sid) {
                        was_moved_on |= turn.moved_on;
                        let target_lp = self.pack_meta.get(prompt_id).map(|m| m.target_lp.as_str());
                        let _ = turn.session.give_up();
                        closure_records = map_evidence_for_turn(
                            turn.origin_mode,
                            srs_eligible,
                            target_lp,
                            turn.cue_step,
                            evidence_map_to_records(turn.session.evidence()),
                        );
                        if allow_assisted_to_error && let Some(tp) = target_lp {
                            upsert_lp_evidence(
                                &mut closure_records,
                                tp,
                                StoreEvidenceKind::UnaidedError,
                            );
                        }
                        give_up_session = Some(turn.session);
                    }
                    if srs_eligible {
                        for err_lp in &ped_error_lps {
                            upsert_lp_evidence(
                                &mut closure_records,
                                err_lp,
                                StoreEvidenceKind::UnaidedError,
                            );
                        }
                    }
                    if !was_moved_on && srs_eligible {
                        let deferred_clean: Vec<LpEvidenceRecord> = closure_records
                            .iter()
                            .filter(|r| r.kind == StoreEvidenceKind::UnaidedCorrect)
                            .cloned()
                            .collect();
                        if !deferred_clean.is_empty() {
                            self.ensure_question_lp_baselines(
                                snap,
                                sid,
                                EvidenceChannel::SentenceProduction,
                                deferred_clean.iter().map(|r| r.lp_id.as_str()),
                                tick,
                            );
                            self.ingest_production_evidence(
                                snap,
                                ev,
                                prompt_id,
                                &deferred_clean,
                                tick,
                                srs_eligible,
                                false,
                                false,
                                non_teach_target_lp,
                                Some(CreditTier::AssistedPartial),
                                false,
                            );
                        }
                    }
                    if let Some(deal) = snap.active_deal_by_session.remove(sid) {
                        snap.update_recent_deal(deal.deal_seq, |entry| {
                            entry.outcome = if was_moved_on { "moved_on" } else { "given_up" };
                            entry.score_delta = 0;
                        });
                    }
                    if !effective_evidence.is_empty()
                        || ped_introduced_changed
                        || snap.cached_level_stale
                    {
                        self.refresh_high_water_level(snap);
                    }
                    let outcome = if was_moved_on { "moved_on" } else { "given_up" };
                    self.finalize_sentence_question_diff(
                        snap,
                        sid,
                        prompt_id,
                        outcome,
                        0,
                        0,
                        srs_eligible,
                        ev.server_timestamp_ms,
                        tick,
                        &closure_records,
                        give_up_session.as_ref(),
                        !was_moved_on,
                    );
                }
                LearnerEventPayload::FeedbackSubmitted {
                    prompt_id,
                    kind,
                    ticket_id,
                    evidence,
                    ..
                } => {
                    let evidence = self.canonicalize_evidence(evidence);
                    let evidence = evidence.as_ref();
                    let srs_eligible = snap
                        .active_deal_by_session
                        .get(sid)
                        .is_none_or(|d| d.srs_update_eligible);
                    self.ensure_question_lp_baselines(
                        snap,
                        sid,
                        EvidenceChannel::SentenceProduction,
                        evidence.iter().map(|r| r.lp_id.as_str()),
                        tick,
                    );
                    self.ingest_production_evidence(
                        snap,
                        ev,
                        prompt_id,
                        evidence,
                        tick,
                        srs_eligible,
                        false,
                        false,
                        None,
                        None,
                        false,
                    );
                    let mut closed_abstain: Option<(Vec<LpEvidenceRecord>, GradeSession)> = None;
                    if kind == FeedbackKind::UnseenAltChallenge.as_str() {
                        snap.turn_start_level_by_session.remove(sid);
                        if let Some(turn) = snap.pedagogy_active_by_session.get_mut(sid) {
                            turn.abstained = true;
                        }
                        if snap
                            .pedagogy_active_by_session
                            .get(sid)
                            .is_some_and(|turn| ticket_matches_turn(ticket_id, &turn.turn_id))
                            && let Some(turn) = snap.pedagogy_active_by_session.remove(sid)
                        {
                            snap.pedagogy.record_abstained(&turn);
                        }
                        if snap
                            .score_turns_by_session
                            .get(sid)
                            .is_some_and(|turn| ticket_matches_turn(ticket_id, &turn.turn_id))
                        {
                            if let Some(mut turn) = snap.score_turns_by_session.remove(sid) {
                                let _ = turn.session.challenge_unseen_alt(None);
                                closed_abstain = Some((
                                    evidence_map_to_records(turn.session.evidence()),
                                    turn.session,
                                ));
                            }
                            if let Some(deal) = snap.active_deal_by_session.remove(sid) {
                                snap.update_recent_deal(deal.deal_seq, |entry| {
                                    entry.outcome = "abstained";
                                    entry.score_delta = 0;
                                });
                            }
                        }
                    }
                    if !evidence.is_empty() || snap.cached_level_stale {
                        self.refresh_high_water_level(snap);
                    }
                    if let Some((closure_records, abstain_session)) = closed_abstain {
                        self.finalize_sentence_question_diff(
                            snap,
                            sid,
                            prompt_id,
                            "abstained",
                            0,
                            0,
                            srs_eligible,
                            ev.server_timestamp_ms,
                            tick,
                            &closure_records,
                            Some(&abstain_session),
                            false,
                        );
                    }
                }
                LearnerEventPayload::SessionStarted { .. }
                | LearnerEventPayload::ProfileReset { .. } => {}
            }
        }
        if snap.pack_eligibility_stale {
            self.recompute_pack_eligibility(snap);
        }
        if snap.cached_level_stale {
            self.refresh_high_water_level(snap);
        }
    }

    fn is_intro_prompt(&self, prompt_id: &str) -> bool {
        self.pack_meta
            .get(prompt_id)
            .map(|m| m.is_intro)
            .unwrap_or_else(|| prompt_id.ends_with("/intro"))
    }

    fn compute_level_breakdown_for_snapshot(&self, snap: &CachedReplaySnapshot) -> LevelBreakdown {
        if !snap.cached_level_stale
            && let Some(ref cached) = snap.cached_level
            && snap.level_inputs.len() == self.derived_indices.edition_lp_ids_vec.len()
            && cached.progress.high_water_level == snap.high_water_level
        {
            return *cached;
        }
        self.compute_level_breakdown_uncached(snap)
    }

    fn compute_level_breakdown_uncached(&self, snap: &CachedReplaySnapshot) -> LevelBreakdown {
        if snap.level_inputs.len() == self.derived_indices.edition_lp_ids_vec.len() {
            return compute_level_breakdown(
                snap.level_inputs.iter(),
                self.derived_indices.edition_lp_ids_vec.len() as u32,
                self.edition.is_ratified(),
                snap.high_water_level,
            );
        }
        let dual = &snap.replayed_dual.dual;
        let inputs: Vec<LevelLpInput> = self
            .derived_indices
            .edition_lp_ids_vec
            .iter()
            .map(|lp_id| {
                let mastery = snap.mastery_by_lp.get(lp_id);
                let record = dual.production_record(lp_id);
                let introduced = snap.pedagogy.introduced_lps.contains(lp_id);
                let placed_active = snap
                    .placement
                    .placed_items
                    .get(lp_id)
                    .is_some_and(|p| !p.demoted);
                LevelLpInput::from_states(mastery, record, introduced, placed_active)
            })
            .collect();
        compute_level_breakdown(
            &inputs,
            self.derived_indices.edition_lp_ids_vec.len() as u32,
            self.edition.is_ratified(),
            snap.high_water_level,
        )
    }

    fn refresh_high_water_level(&self, snap: &mut CachedReplaySnapshot) {
        let mut breakdown = self.compute_level_breakdown_uncached(snap);
        snap.high_water_level = snap
            .high_water_level
            .max(breakdown.progress.high_water_level)
            .clamp(1, 100);
        breakdown.progress.high_water_level = snap.high_water_level;
        snap.cached_level = Some(breakdown);
        snap.cached_level_stale = false;
    }

    fn level_after_events(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        out_events: &[LearnerEventPayload],
        server_timestamp_ms: i64,
    ) -> LevelProgress {
        if out_events.is_empty() {
            return self.compute_level_breakdown_for_snapshot(snap).progress;
        }
        let needs_full_fallback = out_events.iter().any(|p| {
            matches!(p, LearnerEventPayload::PromptAssigned { .. })
                || matches!(
                    p,
                    LearnerEventPayload::PreviewCommand { action, .. }
                        if action == PLACEMENT_ACTION_COMPLETED
                )
        });
        if needs_full_fallback {
            let mut next = snap.clone();
            let synthetic: Vec<StoredEvent> = out_events
                .iter()
                .enumerate()
                .map(|(idx, payload)| StoredEvent {
                    seq: snap.last_seq.saturating_add((idx as u64) + 1),
                    profile_id: snap.profile_id.clone(),
                    session_id: session_id.to_owned(),
                    session_rev: 0,
                    request_id: Uuid::nil(),
                    server_timestamp_ms,
                    content_edition: self.content_edition().to_owned(),
                    payload: payload.clone(),
                })
                .collect();
            self.apply_events_to_snapshot(&mut next, &synthetic);
            return self.compute_level_breakdown_for_snapshot(&next).progress;
        }

        let affects_level = out_events.iter().any(|p| match p {
            LearnerEventPayload::AttemptApplied { evidence, .. }
            | LearnerEventPayload::FeedbackSubmitted { evidence, .. } => !evidence.is_empty(),
            LearnerEventPayload::AttemptSubmitted {
                completed,
                evidence,
                ..
            } => *completed || !evidence.is_empty(),
            LearnerEventPayload::PromptGivenUp { .. } => true,
            _ => false,
        });
        if !affects_level {
            return self.compute_level_breakdown_for_snapshot(snap).progress;
        }

        struct LocalLpOverlay {
            mastery: Option<MasteryState>,
            record: Option<kg_schedule::LpRecord>,
            last_prod_tick: Option<ScheduleClockTick>,
            last_non_teach_struggle_tick: Option<ScheduleClockTick>,
            last_unaided_correct_tick: Option<ScheduleClockTick>,
            introduced: bool,
            placed_demoted: bool,
        }

        let mut overlay: BTreeMap<&str, LocalLpOverlay> = BTreeMap::new();
        let mut local_seen: BTreeMap<(String, String), ScheduleEvidenceKind> = BTreeMap::new();
        let mut local_interday_probe_count = snap.replayed_dual.prod_interday_probe_count;
        let mut ped_turn = snap.pedagogy_active_by_session.get(session_id).cloned();
        let mut active_turn = snap.score_turns_by_session.get(session_id).cloned();
        let srs_eligible = snap
            .active_deal_by_session
            .get(session_id)
            .is_none_or(|d| d.srs_update_eligible);
        let tick = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let mastery_cfg = MasteryConfig::default();

        fn ensure_overlay<'m, 's>(
            overlay: &'m mut BTreeMap<&'s str, LocalLpOverlay>,
            snap: &CachedReplaySnapshot,
            lp_id: &'s str,
        ) -> &'m mut LocalLpOverlay {
            overlay.entry(lp_id).or_insert_with(|| LocalLpOverlay {
                mastery: snap.mastery_by_lp.get(lp_id).cloned(),
                record: snap.replayed_dual.dual.production_record(lp_id).cloned(),
                last_prod_tick: snap.replayed_dual.last_prod_tick_by_lp.get(lp_id).copied(),
                last_non_teach_struggle_tick: snap
                    .replayed_dual
                    .last_non_teach_struggle_tick_by_lp
                    .get(lp_id)
                    .copied(),
                last_unaided_correct_tick: snap
                    .replayed_dual
                    .last_unaided_correct_tick_by_lp
                    .get(lp_id)
                    .copied(),
                introduced: snap.pedagogy.introduced_lps.contains(lp_id),
                placed_demoted: snap
                    .placement
                    .placed_items
                    .get(lp_id)
                    .is_some_and(|p| p.demoted),
            })
        }

        for (idx, payload) in out_events.iter().enumerate() {
            let synth_seq = snap.last_seq.saturating_add((idx as u64) + 1);
            match payload {
                LearnerEventPayload::AttemptApplied { display_mask, .. } => {
                    let decoded = CoreJournalEntry::decode(display_mask);
                    if let Some(turn) = ped_turn.as_mut()
                        && matches!(
                            decoded,
                            Some(
                                CoreJournalEntry::Input { .. } | CoreJournalEntry::OffTarget { .. }
                            )
                        )
                    {
                        turn.in_teach_card = false;
                    }
                    if let Some(turn) = active_turn.as_mut()
                        && let Some(ref entry) = decoded
                    {
                        apply_journal_entry(turn, entry);
                    }
                }
                LearnerEventPayload::AttemptSubmitted { display_mask, .. } => {
                    let decoded = CoreJournalEntry::decode(display_mask);
                    if let Some(turn) = ped_turn.as_mut() {
                        if matches!(
                            decoded,
                            Some(
                                CoreJournalEntry::BeginPractice
                                    | CoreJournalEntry::Input { .. }
                                    | CoreJournalEntry::OffTarget { .. }
                            )
                        ) {
                            turn.in_teach_card = false;
                        }
                        if matches!(decoded, Some(CoreJournalEntry::MovedOn)) {
                            turn.moved_on = true;
                        }
                    }
                    if let Some(turn) = active_turn.as_mut()
                        && let Some(ref entry) = decoded
                    {
                        apply_journal_entry(turn, entry);
                    }
                }
                LearnerEventPayload::HintIssued { hint_level, .. } => {
                    if let Some(turn) = active_turn.as_mut() {
                        if self.pack_meta.contains_key(&turn.prompt_id) {
                            if *hint_level > 0 {
                                let _ = turn.apply_pack_hint();
                            }
                        } else {
                            while turn.hints_used < *hint_level {
                                if !turn.apply_next_hint() {
                                    turn.hints_used = *hint_level;
                                    break;
                                }
                            }
                        }
                    }
                }
                LearnerEventPayload::FeedbackSubmitted { kind, .. }
                    if kind == FeedbackKind::UnseenAltChallenge.as_str() =>
                {
                    if let Some(turn) = ped_turn.as_mut() {
                        turn.abstained = true;
                    }
                }
                _ => {}
            }

            let (prompt_id, raw_evidence, is_give_up, allow_implicit_credit): (
                &str,
                &[LpEvidenceRecord],
                bool,
                bool,
            ) = match payload {
                LearnerEventPayload::AttemptApplied {
                    prompt_id,
                    evidence,
                    ..
                }
                | LearnerEventPayload::AttemptSubmitted {
                    prompt_id,
                    evidence,
                    ..
                } => (prompt_id.as_str(), evidence.as_slice(), false, true),
                LearnerEventPayload::FeedbackSubmitted {
                    prompt_id,
                    evidence,
                    ..
                } => (prompt_id.as_str(), evidence.as_slice(), false, false),
                LearnerEventPayload::PromptGivenUp {
                    prompt_id,
                    evidence,
                    ..
                } => (prompt_id.as_str(), evidence.as_slice(), true, false),
                _ => continue,
            };

            let (mut evidence, allow_assisted_to_error) = if is_give_up {
                self.project_pack_give_up_evidence(prompt_id, ped_turn.as_ref(), raw_evidence)
            } else if let LearnerEventPayload::AttemptApplied { display_mask, .. } = payload {
                let allow = matches!(
                    CoreJournalEntry::decode(display_mask),
                    Some(CoreJournalEntry::Nudge {
                        kind: CueKind::Part,
                        ..
                    })
                );
                (Cow::Borrowed(raw_evidence), allow)
            } else {
                (Cow::Borrowed(raw_evidence), false)
            };

            let card_credit_tier = if is_give_up {
                let was_moved_on = ped_turn.as_ref().is_some_and(|t| t.moved_on)
                    || active_turn.as_ref().is_some_and(|t| t.moved_on);
                if !was_moved_on
                    && srs_eligible
                    && let Some(ref mut turn) = active_turn
                {
                    let target_lp = self.pack_meta.get(prompt_id).map(|m| m.target_lp.as_str());
                    let _ = turn.session.give_up();
                    let full_closure = map_evidence_for_turn(
                        turn.origin_mode,
                        srs_eligible,
                        target_lp,
                        turn.cue_step,
                        evidence_map_to_records(turn.session.evidence()),
                    );
                    let mut combined = evidence.into_owned();
                    for rec in full_closure {
                        if rec.kind == StoreEvidenceKind::UnaidedCorrect
                            && !combined.iter().any(|existing| existing.lp_id == rec.lp_id)
                        {
                            combined.push(rec);
                        }
                    }
                    evidence = Cow::Owned(combined);
                }
                Some(CreditTier::AssistedPartial)
            } else if matches!(
                payload,
                LearnerEventPayload::AttemptSubmitted {
                    completed: true,
                    ..
                }
            ) {
                active_turn.as_ref().and_then(|turn| {
                    (turn.session.status() == SessionStatus::Completed)
                        .then(|| turn.session.metrics().credit_tier)
                })
            } else {
                None
            };

            let non_teach_target_lp = self.pack_meta.get(prompt_id).and_then(|meta| {
                let turn = ped_turn.as_ref()?;
                is_non_teach_pack_turn(turn.origin_mode, turn.in_teach_card, turn.reteach)
                    .then_some(meta.target_lp.as_str())
            });

            if !evidence.is_empty() {
                let opp = snap
                    .dual_session_opportunity
                    .get(session_id)
                    .cloned()
                    .unwrap_or_else(|| format!("{session_id}:seq_{synth_seq}"));
                let is_intro_context = self.is_intro_prompt(prompt_id);
                for rec in evidence.iter() {
                    let Some(lp_id) = self
                        .derived_indices
                        .edition_lp_index
                        .get_key_value(&rec.lp_id)
                        .map(|(k, _)| k.as_str())
                    else {
                        continue;
                    };
                    let prev_seen = local_seen
                        .get(&(opp.clone(), lp_id.to_owned()))
                        .copied()
                        .or_else(|| snap.replayed_dual.dual.production().seen_kind(&opp, lp_id));
                    let incoming_kind = store_to_schedule_evidence(rec.kind);
                    if let Some(first_kind) = prev_seen {
                        let allow_upgrade = allow_assisted_to_error
                            && first_kind == ScheduleEvidenceKind::AssistedOrHint
                            && incoming_kind == ScheduleEvidenceKind::UnaidedError;
                        if !allow_upgrade {
                            continue;
                        }
                    }
                    local_seen.insert((opp.clone(), lp_id.to_owned()), incoming_kind);

                    let existing_overlay = overlay.get(lp_id);
                    let prev_record = existing_overlay.map_or_else(
                        || snap.replayed_dual.dual.production_record(lp_id),
                        |s| s.record.as_ref(),
                    );
                    let last_struggle = existing_overlay.map_or_else(
                        || {
                            snap.replayed_dual
                                .last_non_teach_struggle_tick_by_lp
                                .get(lp_id)
                                .copied()
                        },
                        |s| s.last_non_teach_struggle_tick,
                    );
                    let last_uc = existing_overlay.map_or_else(
                        || {
                            snap.replayed_dual
                                .last_unaided_correct_tick_by_lp
                                .get(lp_id)
                                .copied()
                        },
                        |s| s.last_unaided_correct_tick,
                    );
                    let step_kind = self.classify_production_step(
                        prompt_id,
                        rec,
                        tick,
                        srs_eligible,
                        allow_implicit_credit,
                        active_turn.as_ref(),
                        ped_turn.as_ref(),
                        non_teach_target_lp,
                        prev_record,
                        last_struggle,
                        last_uc,
                        card_credit_tier,
                    );

                    let is_target_non_teach =
                        srs_eligible && non_teach_target_lp.is_some_and(|t| t == lp_id);

                    let (rating, is_implicit, is_one_shot, mastery_kind) = match step_kind {
                        ProductionStepKind::Dedicated {
                            sched_kind,
                            rating_override,
                            is_one_shot,
                        } => {
                            let base_rating = sched_kind
                                .to_rating()
                                .expect("Dedicated step always has a rating");
                            (
                                rating_override.unwrap_or(base_rating),
                                false,
                                is_one_shot,
                                sched_kind,
                            )
                        }
                        ProductionStepKind::ImplicitSupporting { rating } => {
                            (rating, true, false, ScheduleEvidenceKind::UnaidedCorrect)
                        }
                        ProductionStepKind::NonEvidence { sched_kind } => {
                            if is_target_non_teach
                                && sched_kind == ScheduleEvidenceKind::AssistedOrHint
                                && !ped_turn
                                    .as_ref()
                                    .is_some_and(|t| t.error_lps.contains(lp_id))
                            {
                                ensure_overlay(&mut overlay, snap, lp_id)
                                    .last_non_teach_struggle_tick = Some(tick);
                            }
                            continue;
                        }
                    };

                    let st = ensure_overlay(&mut overlay, snap, lp_id);
                    let (previous_state, elapsed_days) = match st.record.as_ref() {
                        Some(r) => (Some(&r.state), tick.elapsed_days_since(r.last_review_at)),
                        None => (None, 0.0),
                    };
                    let next_interday = if is_implicit {
                        local_interday_probe_count
                    } else {
                        local_interday_probe_count.saturating_add(u64::from(elapsed_days >= 1.0))
                    };
                    let prod_scheduler = self.production_scheduler(next_interday);
                    if let Ok(outcome) =
                        prod_scheduler.schedule(previous_state, rating, elapsed_days, tick)
                    {
                        if !is_implicit && elapsed_days >= 1.0 {
                            local_interday_probe_count =
                                local_interday_probe_count.saturating_add(1);
                        }
                        let prev_organic_tick = st.last_prod_tick;
                        let is_pass = rating != Rating::Again;
                        let is_error = rating == Rating::Again;
                        let (rc, uc, ec) = match st.record.as_ref() {
                            Some(prev) => (
                                prev.review_count + 1,
                                prev.unaided_correct_count + u64::from(is_pass),
                                prev.unaided_error_count + u64::from(is_error),
                            ),
                            None => (1, u64::from(is_pass), u64::from(is_error)),
                        };
                        st.record = Some(kg_schedule::LpRecord {
                            state: outcome.state,
                            last_review_at: tick,
                            raw_due_at: outcome.raw_due_at,
                            next_eligible_at: outcome.next_eligible_at,
                            last_interval_days: outcome.interval_days,
                            last_s90_days: outcome.s90_days,
                            review_count: rc,
                            unaided_correct_count: uc,
                            unaided_error_count: ec,
                        });
                        if prev_organic_tick.is_none_or(|prev| tick > prev) {
                            st.last_prod_tick = Some(tick);
                        }
                        if !is_implicit {
                            if is_error {
                                st.last_non_teach_struggle_tick = None;
                            } else if rec.kind == StoreEvidenceKind::UnaidedCorrect {
                                st.last_unaided_correct_tick = Some(tick);
                            }
                        }
                        let delta_t_secs =
                            prev_organic_tick.map_or(0, |prev| tick.elapsed_secs_since(prev));
                        let instantaneous_r = prod_scheduler
                            .current_retrievability(&outcome.state, 0.0)
                            .unwrap_or(1.0);
                        let obs = MasteryObservation {
                            opportunity_id: opp.clone(),
                            context_id: prompt_id.to_owned(),
                            is_intro_context,
                            kind: mastery_kind,
                            tick,
                            delta_t_secs,
                        };
                        let snapshot = StabilitySnapshot::Fsrs {
                            s90_days: outcome.s90_days,
                            instantaneous_r,
                        };
                        let _ = st
                            .mastery
                            .get_or_insert_with(MasteryState::default)
                            .record_with_policy_flags(
                                &mastery_cfg,
                                &obs,
                                snapshot,
                                is_implicit,
                                is_one_shot,
                            );
                        if srs_eligible
                            && rating == Rating::Again
                            && let Some(pmeta) = snap.placement.placed_items.get(lp_id)
                            && pmeta.tier.is_implicit_credit()
                            && !pmeta.verified
                            && !st.placed_demoted
                        {
                            st.placed_demoted = true;
                        }
                    }
                }
            }

            match payload {
                LearnerEventPayload::AttemptApplied { .. } => {
                    if let Some(turn) = ped_turn.as_mut() {
                        record_turn_evidence(turn, &evidence);
                    }
                }
                LearnerEventPayload::AttemptSubmitted { completed, .. } => {
                    if let Some(turn) = ped_turn.as_mut() {
                        record_turn_evidence(turn, &evidence);
                    }
                    if *completed
                        && let Some(turn) = ped_turn.take()
                        && turn.srs_update_eligible
                    {
                        let lp = self
                            .derived_indices
                            .edition_lp_index
                            .get_key_value(&turn.target_lp)
                            .map(|(k, _)| k.as_str());
                        if let Some(lp_str) = lp {
                            ensure_overlay(&mut overlay, snap, lp_str).introduced = true;
                        }
                    }
                }
                LearnerEventPayload::PromptGivenUp { .. } => {
                    if let Some(turn) = ped_turn.take()
                        && turn.srs_update_eligible
                        && !turn.in_teach_card
                    {
                        let lp = self
                            .derived_indices
                            .edition_lp_index
                            .get_key_value(&turn.target_lp)
                            .map(|(k, _)| k.as_str());
                        if let Some(lp_str) = lp {
                            ensure_overlay(&mut overlay, snap, lp_str).introduced = true;
                        }
                    }
                }
                _ => {}
            }
        }

        if overlay.is_empty() {
            return self.compute_level_breakdown_for_snapshot(snap).progress;
        }

        let mut inputs = if snap.level_inputs.len() == self.derived_indices.edition_lp_ids_vec.len()
        {
            snap.level_inputs.clone()
        } else {
            let dual = &snap.replayed_dual.dual;
            self.derived_indices
                .edition_lp_ids_vec
                .iter()
                .map(|lp_id| {
                    let mastery = snap.mastery_by_lp.get(lp_id);
                    let record = dual.production_record(lp_id);
                    let introduced = snap.pedagogy.introduced_lps.contains(lp_id);
                    let placed_active = snap
                        .placement
                        .placed_items
                        .get(lp_id)
                        .is_some_and(|p| !p.demoted);
                    LevelLpInput::from_states(mastery, record, introduced, placed_active)
                })
                .collect()
        };

        for (lp_id, st) in overlay {
            if let Some(&idx) = self.derived_indices.edition_lp_index.get(lp_id) {
                let placed_active =
                    snap.placement.placed_items.contains_key(lp_id) && !st.placed_demoted;
                inputs[idx] = LevelLpInput::from_states(
                    st.mastery.as_ref(),
                    st.record.as_ref(),
                    st.introduced,
                    placed_active,
                );
            }
        }

        compute_level_breakdown(
            inputs.iter(),
            self.derived_indices.edition_lp_ids_vec.len() as u32,
            self.edition.is_ratified(),
            snap.high_water_level,
        )
        .progress
    }

    fn attach_level_fields(view: &mut Value, progress: &LevelProgress) {
        if let Some(map) = view.as_object_mut() {
            map.insert("level".to_owned(), json!(progress.level));
            map.insert(
                "level_progress_bps".to_owned(),
                json!(progress.level_progress_bps),
            );
            map.insert("xp".to_owned(), json!(progress.xp));
            map.insert(
                "xp_to_next_level".to_owned(),
                json!(progress.xp_to_next_level),
            );
            map.insert("durable_count".to_owned(), json!(progress.durable_count));
            map.insert(
                "total_edition_lps".to_owned(),
                json!(progress.total_edition_lps),
            );
            map.insert(
                "edition_ratified".to_owned(),
                json!(progress.edition_ratified),
            );
        }
    }

    fn attach_level_transition_fields(
        view: &mut Value,
        before: &LevelProgress,
        after: &LevelProgress,
        transitioned: bool,
    ) {
        Self::attach_level_fields(view, after);
        if let Some(map) = view.as_object_mut() {
            let leveled_up = transitioned && after.level > before.level;
            let previous_level = if transitioned {
                before.level
            } else {
                after.level
            };
            map.insert("leveled_up".to_owned(), json!(leveled_up));
            map.insert("previous_level".to_owned(), json!(previous_level));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_production_step(
        &self,
        prompt_id: &str,
        rec: &LpEvidenceRecord,
        tick: ScheduleClockTick,
        srs_eligible: bool,
        allow_implicit_credit: bool,
        active_turn: Option<&ActiveTurn>,
        ped_turn: Option<&ActivePedagogyTurn>,
        non_teach_target_lp: Option<&str>,
        prev_record: Option<&LpRecord>,
        last_non_teach_struggle_tick: Option<ScheduleClockTick>,
        last_unaided_correct_tick: Option<ScheduleClockTick>,
        card_credit_tier: Option<CreditTier>,
    ) -> ProductionStepKind {
        let sched_kind = store_to_schedule_evidence(rec.kind);
        if sched_kind.to_rating().is_some() {
            let is_target_non_teach =
                srs_eligible && non_teach_target_lp.is_some_and(|t| t == rec.lp_id);
            let struggle_hard = is_target_non_teach
                && rec.kind == StoreEvidenceKind::UnaidedCorrect
                && last_non_teach_struggle_tick.is_some_and(|struggle| {
                    last_unaided_correct_tick.is_none_or(|uc| struggle > uc)
                        && tick >= struggle
                        && tick.elapsed_secs_since(struggle) <= STRUGGLE_VISIBILITY_WINDOW_SECS
                });
            let non_one_shot_tier = matches!(
                card_credit_tier,
                Some(CreditTier::IterativePartial | CreditTier::AssistedPartial)
            );
            let rating_override = if rec.kind == StoreEvidenceKind::UnaidedCorrect
                && (struggle_hard || non_one_shot_tier)
            {
                Some(Rating::Hard)
            } else {
                None
            };
            let is_one_shot = rec.kind == StoreEvidenceKind::UnaidedCorrect
                && !struggle_hard
                && !non_one_shot_tier;
            return ProductionStepKind::Dedicated {
                sched_kind,
                rating_override,
                is_one_shot,
            };
        }

        if rec.kind == StoreEvidenceKind::ExposedOnly
            && allow_implicit_credit
            && srs_eligible
            && let Some(turn) = active_turn
            && matches!(turn.origin_mode, DealMode::Practice | DealMode::Review)
            && !turn.in_teach_card
            && !turn.is_scaffolded()
            && !turn.lesson_shown
            && !turn.moved_on
            && !ped_turn.is_some_and(|pt| {
                pt.moved_on
                    || pt.abstained
                    || pt.in_teach_card
                    || !matches!(pt.origin_mode, DealMode::Practice | DealMode::Review)
                    || pt.error_lps.contains(&rec.lp_id)
                    || pt.unaided_correct_lps.contains(&rec.lp_id)
            })
        {
            let primary_target = self
                .pack_meta
                .get(prompt_id)
                .map(|m| m.target_lp.as_str())
                .or_else(|| self.prompt_spec(prompt_id).map(|s| s.anchor_lp.as_str()));
            let is_target_on_turn = primary_target == Some(rec.lp_id.as_str())
                || turn
                    .session
                    .lattice()
                    .all_target_lps()
                    .iter()
                    .any(|lp| lp.0 == rec.lp_id);
            if !is_target_on_turn
                && is_supporting_lp_clean_in_turn(turn, &rec.lp_id)
                && let Some(prev) = prev_record
                && tick.elapsed_secs_since(prev.last_review_at) >= DEFAULT_T_MIN_SAME_DAY_SECS
                && tick >= prev.raw_due_at
            {
                return ProductionStepKind::ImplicitSupporting {
                    rating: implicit_supporting_rating(&rec.lp_id),
                };
            }
        }

        ProductionStepKind::NonEvidence { sched_kind }
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_production_evidence(
        &self,
        snap: &mut CachedReplaySnapshot,
        ev: &StoredEvent,
        prompt_id: &str,
        evidence: &[LpEvidenceRecord],
        tick: ScheduleClockTick,
        srs_eligible: bool,
        allow_assisted_to_error: bool,
        allow_implicit_credit: bool,
        non_teach_target_lp: Option<&str>,
        card_credit_tier: Option<CreditTier>,
        lapse_is_reveal: bool,
    ) {
        if evidence.is_empty() {
            return;
        }
        let sid = ev.session_id.as_str();
        let turn_had_error_on_target = non_teach_target_lp.is_some_and(|t| {
            snap.pedagogy_active_by_session
                .get(sid)
                .is_some_and(|turn| turn.error_lps.contains(t))
        });
        let opp = snap
            .dual_session_opportunity
            .get(sid)
            .cloned()
            .unwrap_or_else(|| format!("{sid}:seq_{}", ev.seq));
        let is_intro_context = self.is_intro_prompt(prompt_id);
        let mastery_cfg = MasteryConfig::default();
        let mut trigger_rechecks: Vec<(PlacementDomain, u8)> = Vec::new();
        let mut updated_lps: Vec<&str> = Vec::new();
        let mut implicit_updated: Vec<(String, Rating)> = Vec::new();
        let mut applied_ratings_out: Vec<(String, Rating)> = Vec::new();
        {
            let active_turn = snap.score_turns_by_session.get(sid);
            let ped_turn = snap.pedagogy_active_by_session.get(sid);
            let out = &mut snap.replayed_dual;
            for rec in evidence {
                let prev_organic_tick = out.last_prod_tick_by_lp.get(&rec.lp_id).copied();
                let step_kind = self.classify_production_step(
                    prompt_id,
                    rec,
                    tick,
                    srs_eligible,
                    allow_implicit_credit,
                    active_turn,
                    ped_turn,
                    non_teach_target_lp,
                    out.dual.production_record(&rec.lp_id),
                    out.last_non_teach_struggle_tick_by_lp
                        .get(&rec.lp_id)
                        .copied(),
                    out.last_unaided_correct_tick_by_lp.get(&rec.lp_id).copied(),
                    card_credit_tier,
                );
                let is_target_non_teach =
                    srs_eligible && non_teach_target_lp.is_some_and(|t| t == rec.lp_id);

                match step_kind {
                    ProductionStepKind::ImplicitSupporting { rating } => {
                        let sched_ev = EvidenceEvent {
                            opportunity_id: opp.clone(),
                            lp_id: rec.lp_id.clone(),
                            kind: ScheduleEvidenceKind::ExposedOnly,
                            tick,
                        };
                        let prod_scheduler =
                            self.production_scheduler(out.prod_interday_probe_count);
                        if let Ok(IngestionOutcome::Updated {
                            rating,
                            elapsed_days,
                            outcome,
                        }) = out.dual.ingest_production_implicit_credit(
                            prod_scheduler,
                            &sched_ev,
                            rating,
                        ) {
                            // Safety guard #2 (`Policy D-guarded`): shield `prod_lapse_ewma`,
                            // `prod_review_count`, and `prod_interday_probe_count` from implicit passes.
                            if !snap
                                .placement
                                .placed_items
                                .get(&rec.lp_id)
                                .is_some_and(|p| p.track_p_seeded)
                            {
                                out.prod_first_seen_ms
                                    .entry(rec.lp_id.clone())
                                    .or_insert(ev.server_timestamp_ms);
                            }
                            out.last_prod_tick_by_lp
                                .entry(rec.lp_id.clone())
                                .and_modify(|prev| {
                                    if tick > *prev {
                                        *prev = tick;
                                    }
                                })
                                .or_insert(tick);
                            let delta_t_secs =
                                prev_organic_tick.map_or(0, |prev| tick.elapsed_secs_since(prev));
                            let instantaneous_r = prod_scheduler
                                .current_retrievability(&outcome.state, 0.0)
                                .unwrap_or(1.0);
                            let obs = MasteryObservation {
                                opportunity_id: opp.clone(),
                                context_id: prompt_id.to_owned(),
                                is_intro_context,
                                kind: ScheduleEvidenceKind::UnaidedCorrect,
                                tick,
                                delta_t_secs,
                            };
                            let snapshot = StabilitySnapshot::Fsrs {
                                s90_days: outcome.s90_days,
                                instantaneous_r,
                            };
                            // Safety guard #1 (`Policy D-guarded`): solo-promotion lock.
                            let _ = snap
                                .mastery_by_lp
                                .entry(rec.lp_id.clone())
                                .or_default()
                                .record_with_implicit_flag(&mastery_cfg, &obs, snapshot, true);
                            if elapsed_days >= 1.0 {
                                let count = out
                                    .delayed_recalls_by_lp
                                    .entry(rec.lp_id.clone())
                                    .or_insert(0);
                                *count = count.saturating_add(1);
                            }
                            implicit_updated.push((rec.lp_id.clone(), rating));
                            applied_ratings_out.push((rec.lp_id.clone(), rating));
                            updated_lps.push(rec.lp_id.as_str());
                        }
                    }
                    ProductionStepKind::Dedicated {
                        sched_kind,
                        rating_override,
                        is_one_shot,
                    } => {
                        let sched_ev = EvidenceEvent {
                            opportunity_id: opp.clone(),
                            lp_id: rec.lp_id.clone(),
                            kind: sched_kind,
                            tick,
                        };
                        let is_interday = out
                            .dual
                            .production_record(&rec.lp_id)
                            .is_some_and(|r| tick.elapsed_days_since(r.last_review_at) >= 1.0);
                        let next_interday = out
                            .prod_interday_probe_count
                            .saturating_add(u64::from(is_interday));
                        let prod_scheduler = self.production_scheduler(next_interday);

                        if let Ok(IngestionOutcome::Updated {
                            rating,
                            elapsed_days,
                            outcome,
                        }) = out.dual.ingest_production_with_policy(
                            prod_scheduler,
                            &sched_ev,
                            rating_override,
                            allow_assisted_to_error,
                        ) {
                            if elapsed_days >= 1.0 {
                                out.prod_interday_probe_count =
                                    out.prod_interday_probe_count.saturating_add(1);
                            }
                            let y = if rating == Rating::Again { 1.0 } else { 0.0 };
                            out.prod_lapse_ewma = LAPSE_EWMA_ALPHA * y
                                + (1.0 - LAPSE_EWMA_ALPHA) * out.prod_lapse_ewma;
                            out.prod_review_count = out.prod_review_count.saturating_add(1);
                            if rating == Rating::Again {
                                out.last_non_teach_struggle_tick_by_lp.remove(&rec.lp_id);
                            } else if rec.kind == StoreEvidenceKind::UnaidedCorrect {
                                out.last_unaided_correct_tick_by_lp
                                    .insert(rec.lp_id.clone(), tick);
                            }
                            if !snap
                                .placement
                                .placed_items
                                .get(&rec.lp_id)
                                .is_some_and(|p| p.track_p_seeded)
                            {
                                out.prod_first_seen_ms
                                    .entry(rec.lp_id.clone())
                                    .or_insert(ev.server_timestamp_ms);
                            }
                            out.last_prod_tick_by_lp
                                .entry(rec.lp_id.clone())
                                .and_modify(|prev| {
                                    if tick > *prev {
                                        *prev = tick;
                                    }
                                })
                                .or_insert(tick);
                            let delta_t_secs =
                                prev_organic_tick.map_or(0, |prev| tick.elapsed_secs_since(prev));
                            let instantaneous_r = prod_scheduler
                                .current_retrievability(&outcome.state, 0.0)
                                .unwrap_or(1.0);
                            let obs = MasteryObservation {
                                opportunity_id: opp.clone(),
                                context_id: prompt_id.to_owned(),
                                is_intro_context,
                                kind: sched_ev.kind,
                                tick,
                                delta_t_secs,
                            };
                            let snapshot = StabilitySnapshot::Fsrs {
                                s90_days: outcome.s90_days,
                                instantaneous_r,
                            };
                            let _ = snap
                                .mastery_by_lp
                                .entry(rec.lp_id.clone())
                                .or_default()
                                .record_with_policy_flags(
                                    &mastery_cfg,
                                    &obs,
                                    snapshot,
                                    false,
                                    is_one_shot,
                                );
                            if rating != Rating::Again && elapsed_days >= 1.0 {
                                let count = out
                                    .delayed_recalls_by_lp
                                    .entry(rec.lp_id.clone())
                                    .or_insert(0);
                                *count = count.saturating_add(1);
                            }
                            if srs_eligible
                                && rating == Rating::Again
                                && let Some(pmeta) = snap.placement.placed_items.get_mut(&rec.lp_id)
                                && pmeta.tier.is_implicit_credit()
                                && !pmeta.verified
                                && !pmeta.demoted
                            {
                                pmeta.demoted = true;
                                pmeta.verified = true;
                                trigger_rechecks.push((pmeta.domain, pmeta.band_rank));
                            }
                            applied_ratings_out.push((rec.lp_id.clone(), rating));
                            updated_lps.push(rec.lp_id.as_str());
                        }
                    }
                    ProductionStepKind::NonEvidence { sched_kind } => {
                        let sched_ev = EvidenceEvent {
                            opportunity_id: opp.clone(),
                            lp_id: rec.lp_id.clone(),
                            kind: sched_kind,
                            tick,
                        };
                        let prod_scheduler =
                            self.production_scheduler(out.prod_interday_probe_count);
                        if let Ok(IngestionOutcome::IgnoredNonEvidence {
                            kind: ScheduleEvidenceKind::AssistedOrHint,
                        }) = out.dual.ingest_production_with_policy(
                            prod_scheduler,
                            &sched_ev,
                            None,
                            allow_assisted_to_error,
                        ) && is_target_non_teach
                            && !turn_had_error_on_target
                        {
                            out.last_non_teach_struggle_tick_by_lp
                                .insert(rec.lp_id.clone(), tick);
                        }
                    }
                }
            }
        }
        if (!implicit_updated.is_empty() || !applied_ratings_out.is_empty())
            && let Some(baseline) = snap.active_question_baseline_by_session.get_mut(sid)
        {
            for (lp_id, rating) in implicit_updated {
                baseline.implicit_credits.insert(lp_id, rating);
            }
            for (lp_id, rating) in applied_ratings_out {
                let key = (lp_id, 0);
                baseline.applied_ratings.insert(key.clone(), rating);
                if rating == Rating::Again {
                    if lapse_is_reveal {
                        baseline.reveal_lapsed_lps.insert(key);
                    } else {
                        baseline.try_lapsed_lps.insert(key);
                    }
                }
            }
        }
        for lp_id in updated_lps {
            self.mark_known_lp(snap, lp_id, ev.server_timestamp_ms);
            self.sync_level_input_for_lp(snap, lp_id);
            if !Self::is_placement_seeded_on_production(snap, lp_id) {
                self.record_in_scope_intro_ts(snap, lp_id, ev.server_timestamp_ms);
            }
        }
        for (domain, band_rank) in trigger_rechecks {
            let candidates: Vec<NeighborRecheckCandidate> = snap
                .placement
                .placed_items
                .iter()
                .filter_map(|(lp_id, pmeta)| {
                    let rec = snap.replayed_dual.dual.production().record(lp_id)?;
                    Some(NeighborRecheckCandidate {
                        lp_id: lp_id.clone(),
                        domain_key: pmeta.domain.key(),
                        band_rank: pmeta.band_rank,
                        tier: pmeta.tier,
                        verified: pmeta.verified,
                        raw_due_at: rec.raw_due_at,
                    })
                })
                .collect();
            for pull in select_neighbor_rechecks(tick, domain.key(), band_rank, &candidates) {
                if snap
                    .replayed_dual
                    .dual
                    .pull_production_due_forward(&pull.lp_id, pull.new_raw_due_at)
                {
                    snap.placement.rechecked_neighbors_count =
                        snap.placement.rechecked_neighbors_count.saturating_add(1);
                }
            }
        }
    }

    fn replay_snapshot(&self, events: &[StoredEvent]) -> Arc<CachedReplaySnapshot> {
        self.replay_snapshot_with_cache(events, true)
    }

    fn replay_snapshot_with_cache(
        &self,
        events: &[StoredEvent],
        update_cache: bool,
    ) -> Arc<CachedReplaySnapshot> {
        let Some(first) = events.first() else {
            return Arc::new(self.new_empty_snapshot());
        };
        let Some(last) = events.last() else {
            return Arc::new(self.new_empty_snapshot());
        };

        let mut guard = self
            .replay_cache
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        if let Some(snap_arc) = guard.as_mut() {
            let n = snap_arc.prefix_len;
            let prefix_matches = n > 0
                && events.len() >= n
                && first.profile_id == snap_arc.profile_id
                && first.seq == snap_arc.first_seq
                && first.request_id == snap_arc.first_request_id
                && events[n - 1].seq == snap_arc.last_seq
                && events[n - 1].request_id == snap_arc.last_request_id
                && snap_arc.level_inputs.len() == self.derived_indices.edition_lp_ids_vec.len()
                && snap_arc.known_mask.len() == self.derived_indices.known_lp_count
                && snap_arc.eligible_pack_by_anchor_no_prereq.len()
                    == self.derived_indices.known_lp_count
                && snap_arc.unlocked_at_ms_by_known_lp.len() == self.derived_indices.known_lp_count
                && snap_arc.prompt_no_prereq_ok.len()
                    == self.derived_indices.pack_prompts_by_idx.len()
                && snap_arc.prompt_with_prereq_ok.len()
                    == self.derived_indices.pack_prompts_by_idx.len()
                && snap_arc.prompt_counted.len() == self.derived_indices.pack_prompts_by_idx.len()
                && snap_arc.first_intro_ms_by_edition_lp.len()
                    == self.derived_indices.edition_lp_ids_vec.len()
                && !events[n..]
                    .iter()
                    .any(|ev| matches!(ev.payload, LearnerEventPayload::ProfileReset { .. }));
            if prefix_matches {
                if events.len() == n {
                    return Arc::clone(snap_arc);
                }
                if update_cache {
                    let next_snap = Arc::make_mut(snap_arc);
                    self.apply_events_to_snapshot(next_snap, &events[n..]);
                    next_snap.prefix_len = events.len();
                    next_snap.last_seq = last.seq;
                    next_snap.last_request_id = last.request_id;
                    return Arc::clone(snap_arc);
                }
                let mut next_snap = (**snap_arc).clone();
                drop(guard);
                self.apply_events_to_snapshot(&mut next_snap, &events[n..]);
                next_snap.prefix_len = events.len();
                next_snap.last_seq = last.seq;
                next_snap.last_request_id = last.request_id;
                return Arc::new(next_snap);
            }
        }

        let mut fresh = self.new_empty_snapshot();
        fresh.profile_id = first.profile_id.clone();
        fresh.prefix_len = events.len();
        fresh.first_seq = first.seq;
        fresh.first_request_id = first.request_id;
        fresh.last_seq = last.seq;
        fresh.last_request_id = last.request_id;
        let recent = events_since_last_reset(events);
        self.apply_events_to_snapshot(&mut fresh, recent);
        let arc = Arc::new(fresh);
        if update_cache {
            *guard = Some(Arc::clone(&arc));
        }
        arc
    }

    fn default_daily_new_base(&self) -> u32 {
        self.selector_config
            .debt
            .evaluate(&DebtBudget {
                projected_7d_debt_min: 0.0,
                daily_budget_min: DEFAULT_DAILY_BUDGET_MIN,
                recent_lapse_rate: 0.0,
                new_base_override: None,
            })
            .new_base
    }

    fn is_track_p_record_promptable(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
        known_mask: &[bool],
    ) -> bool {
        self.catalog_anchors.contains(lp_id)
            && (!self.is_pack_backed()
                || self.has_eligible_pack_sentence_for_lp(snap, lp_id, known_mask, false))
    }

    fn vocab_last_touched_tick(
        &self,
        snap: &CachedReplaySnapshot,
        last_vocab_dealt_ms_by_lp: &BTreeMap<String, i64>,
        lp_id: &str,
    ) -> Option<ScheduleClockTick> {
        let last_dealt_tick = last_vocab_dealt_ms_by_lp
            .get(lp_id)
            .map(|ms| ScheduleClockTick::from_millis_floor(*ms));
        let last_ctx_tick = self
            .is_pack_backed()
            .then(|| snap.pedagogy.last_graded_tick_by_lp.get(lp_id).copied())
            .flatten();
        let last_prod_tick = snap.replayed_dual.last_prod_tick_by_lp.get(lp_id).copied();
        [last_dealt_tick, last_ctx_tick, last_prod_tick]
            .into_iter()
            .flatten()
            .max()
    }

    fn vocab_sibling_state(
        &self,
        snap: &CachedReplaySnapshot,
        last_vocab_dealt_ms_by_lp: &BTreeMap<String, i64>,
        sib: &str,
    ) -> ConfusableSiblingState {
        let dual = &snap.replayed_dual.dual;
        let pedagogy = self.is_pack_backed().then_some(&snap.pedagogy);
        let last_seen_at = [
            last_vocab_dealt_ms_by_lp
                .get(sib)
                .map(|ms| ScheduleClockTick::from_millis_floor(*ms)),
            dual.standalone_record(sib).map(|r| r.last_review_at),
            dual.production_record(sib).map(|r| r.last_review_at),
            pedagogy.and_then(|p| p.last_graded_tick_by_lp.get(sib).copied()),
        ]
        .into_iter()
        .flatten()
        .max();
        let delayed = snap
            .replayed_dual
            .delayed_recalls_by_lp
            .get(sib)
            .copied()
            .unwrap_or(0);
        let is_lapsed = dual.dual_state(sib).consecutive_vocab_lapses > 0
            || pedagogy
                .and_then(|p| p.lapse_state.get(sib))
                .is_some_and(|s| s.consecutive_failures > 0)
            || dual
                .standalone_record(sib)
                .is_some_and(|r| r.unaided_error_count > 0 && r.last_interval_days < 1.0);
        let status = if is_lapsed {
            ConfusableStatus::Lapsed
        } else if delayed >= self.interleave_config.min_contrast_delayed_recalls {
            ConfusableStatus::Stable
        } else {
            ConfusableStatus::New
        };
        ConfusableSiblingState {
            status,
            last_seen_at,
            delayed_unaided_correct: delayed,
        }
    }

    fn vocab_confusable_guard(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
    ) -> VocabConfusableGuard {
        let sibling_lp_ids = self
            .derived_indices
            .vocab_symmetric_confusables
            .get(lp_id)
            .cloned()
            .unwrap_or_default();
        let is_contrast_disambiguation = self
            .derived_indices
            .vocab_contrast_disambiguation_lps
            .contains(lp_id);
        let self_delayed_recalls = snap
            .replayed_dual
            .delayed_recalls_by_lp
            .get(lp_id)
            .copied()
            .unwrap_or(0);
        VocabConfusableGuard {
            sibling_lp_ids,
            is_contrast_disambiguation,
            self_delayed_recalls,
        }
    }

    fn vocab_confusable_blocked_until(
        &self,
        snap: &CachedReplaySnapshot,
        last_vocab_dealt_ms_by_lp: &BTreeMap<String, i64>,
        lp_id: &str,
    ) -> Option<ScheduleClockTick> {
        let guard = self.vocab_confusable_guard(snap, lp_id);
        if self.interleave_config.confusable_spacing_secs <= 0 || guard.sibling_lp_ids.is_empty() {
            return None;
        }
        let mut sibling_states = BTreeMap::new();
        for sib in &guard.sibling_lp_ids {
            sibling_states.insert(
                sib.clone(),
                self.vocab_sibling_state(snap, last_vocab_dealt_ms_by_lp, sib),
            );
        }
        confusable_spacing_until(&self.interleave_config, &guard, &sibling_states)
    }

    fn vocab_standalone_has_unblocked_candidate(
        &self,
        snap: &CachedReplaySnapshot,
        now: ScheduleClockTick,
    ) -> bool {
        let dual = &snap.replayed_dual.dual;
        let pedagogy = self.is_pack_backed().then_some(&snap.pedagogy);
        let today = now.as_secs().div_euclid(MS_PER_DAY / 1_000);
        let budget = self.combined_debt_budget(
            snap,
            now,
            SessionMode::Practice,
            snap.daily_new_boost_for_day(today),
            snap.daily_new_boost_floor_for_day(today),
        );
        let damping = self.selector_config.debt.evaluate(&budget);
        let intake_paused = damping.new_cap == 0 || damping.backlog_recovery;
        let mut seen_lps = BTreeSet::new();
        for spec in self.vocab_catalog.eligible_items() {
            let lp_id = spec.lp_id.as_str();
            if !seen_lps.insert(lp_id) {
                continue;
            }
            let has_standalone = dual.standalone_record(lp_id).is_some();
            if !has_standalone {
                let is_introduced = dual.production_record(lp_id).is_some()
                    || pedagogy.is_some_and(|p| p.introduced_lps.contains(lp_id));
                if intake_paused && !is_introduced {
                    continue;
                }
                if snap
                    .placement
                    .placed_items
                    .get(lp_id)
                    .is_some_and(|pmeta| !pmeta.demoted)
                {
                    continue;
                }
            }
            let blocked = self
                .vocab_confusable_blocked_until(snap, &snap.vocab_replay.last_vocab_dealt_ms_by_lp, lp_id)
                .is_some_and(|until| now < until);
            if !blocked {
                return true;
            }
        }
        false
    }

    fn is_track_l_record_dealable(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
        now: ScheduleClockTick,
        suppress_recent_production: bool,
        respect_confusable_spacing: bool,
    ) -> bool {
        let dual = &snap.replayed_dual.dual;
        let Some(rec) = dual.standalone_record(lp_id) else {
            return false;
        };
        if !self.has_vocab_item_for_lp(lp_id) {
            return false;
        }
        if now < rec.raw_due_at
            || now < rec.next_eligible_at
            || now.elapsed_secs_since(rec.last_review_at) < self.selector_config.t_min_same_day_secs
        {
            return false;
        }
        if let Some(touched) =
            self.vocab_last_touched_tick(snap, &snap.vocab_replay.last_vocab_dealt_ms_by_lp, lp_id)
            && now.elapsed_secs_since(touched) < self.selector_config.t_min_same_day_secs
        {
            return false;
        }
        if suppress_recent_production && dual.is_suppressed_by_recent_production(lp_id, now) {
            return false;
        }
        if respect_confusable_spacing
            && self
                .vocab_confusable_blocked_until(
                    snap,
                    &snap.vocab_replay.last_vocab_dealt_ms_by_lp,
                    lp_id,
                )
                .is_some_and(|until| now < until)
        {
            return false;
        }
        true
    }

    fn dealable_due_production_count(
        &self,
        snap: &CachedReplaySnapshot,
        now: ScheduleClockTick,
    ) -> usize {
        let ingestor = snap.replayed_dual.dual.production();
        let is_pack = self.is_pack_backed();
        self.with_known_mask(snap, |known_mask| {
            let active_due = ingestor
                .records()
                .iter()
                .filter(|(lp_id, rec)| {
                    if !self.is_track_p_record_promptable(snap, lp_id, known_mask) {
                        return false;
                    }
                    if is_pack
                        && snap
                            .pedagogy
                            .is_question_waiting(lp_id, snap.pedagogy_served_seq)
                    {
                        return false;
                    }
                    let eligible = snap
                        .pedagogy
                        .cooldown_ready_tick(lp_id)
                        .map_or(rec.next_eligible_at, |cd| rec.next_eligible_at.max(cd));
                    now >= rec.raw_due_at
                        && now >= eligible
                        && now.elapsed_secs_since(rec.last_review_at)
                            >= self.selector_config.t_min_same_day_secs
                })
                .count();
            let teach_only_due = if is_pack {
                snap.pedagogy
                    .introduced_lps
                    .iter()
                    .filter(|lp_id| {
                        ingestor.record(lp_id.as_str()).is_none()
                            && !snap
                                .pedagogy
                                .is_question_waiting(lp_id, snap.pedagogy_served_seq)
                            && self.is_track_p_record_promptable(snap, lp_id, known_mask)
                            && snap
                                .pedagogy
                                .cooldown_ready_tick(lp_id)
                                .is_some_and(|ready| now >= ready)
                    })
                    .count()
            } else {
                0
            };
            active_due + teach_only_due
        })
    }

    fn is_introduced_new_vocab_dealable(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
        now: ScheduleClockTick,
        suppress_recent_production: bool,
        respect_confusable_spacing: bool,
    ) -> bool {
        let dual = &snap.replayed_dual.dual;
        if dual.standalone_record(lp_id).is_some() {
            return false;
        }
        let is_introduced = dual.production_record(lp_id).is_some()
            || (self.is_pack_backed() && snap.pedagogy.introduced_lps.contains(lp_id));
        if !is_introduced {
            return false;
        }
        if snap
            .placement
            .placed_items
            .get(lp_id)
            .is_some_and(|pmeta| !pmeta.demoted)
        {
            return false;
        }
        if let Some(touched) =
            self.vocab_last_touched_tick(snap, &snap.vocab_replay.last_vocab_dealt_ms_by_lp, lp_id)
            && now.elapsed_secs_since(touched) < self.selector_config.t_min_same_day_secs
        {
            return false;
        }
        if suppress_recent_production && dual.is_suppressed_by_recent_production(lp_id, now) {
            return false;
        }
        if respect_confusable_spacing
            && self
                .vocab_confusable_blocked_until(
                    snap,
                    &snap.vocab_replay.last_vocab_dealt_ms_by_lp,
                    lp_id,
                )
                .is_some_and(|until| now < until)
        {
            return false;
        }
        true
    }

    fn dealable_due_vocab_count(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: Option<&str>,
        now: ScheduleClockTick,
    ) -> usize {
        let effective_mode = session_id
            .and_then(|sid| snap.vocab_replay.sessions.get(sid))
            .map(|sess| self.effective_activity_mode_for_session(sess))
            .unwrap_or_else(|| {
                if self.auto_interleave_enabled() {
                    StudyActivityMode::MixedInterleaved
                } else {
                    StudyActivityMode::SentenceProduction
                }
            });
        if effective_mode == StudyActivityMode::SentenceProduction {
            return 0;
        }
        let suppress_recent_production = effective_mode == StudyActivityMode::MixedInterleaved;
        let respect_confusable_spacing = if effective_mode == StudyActivityMode::MixedInterleaved {
            true
        } else {
            self.vocab_standalone_has_unblocked_candidate(snap, now)
        };
        let dual = &snap.replayed_dual.dual;
        let due_reviews = dual
            .standalone_records()
            .keys()
            .filter(|lp_id| {
                self.is_track_l_record_dealable(
                    snap,
                    lp_id,
                    now,
                    suppress_recent_production,
                    respect_confusable_spacing,
                )
            })
            .count();

        let today = now.as_secs().div_euclid(MS_PER_DAY / 1_000);
        let budget = self.combined_debt_budget(
            snap,
            now,
            SessionMode::Practice,
            snap.daily_new_boost_for_day(today),
            snap.daily_new_boost_floor_for_day(today),
        );
        let damping = self.selector_config.debt.evaluate(&budget);
        let new_today = self.combined_new_introduced_today(snap, today);
        let effective_new_cap = self
            .selector_config
            .effective_daily_new_cap(&damping, new_today);
        if damping.new_cap == 0 || damping.backlog_recovery || new_today >= effective_new_cap {
            return due_reviews;
        }

        let mut seen_lps = BTreeSet::new();
        let dealable_new = self
            .vocab_catalog
            .eligible_items()
            .iter()
            .filter(|spec| {
                let lp_id = spec.lp_id.as_str();
                seen_lps.insert(lp_id)
                    && self.is_introduced_new_vocab_dealable(
                        snap,
                        lp_id,
                        now,
                        suppress_recent_production,
                        respect_confusable_spacing,
                    )
            })
            .count();
        due_reviews + dealable_new
    }

    fn combined_debt_budget(
        &self,
        snap: &CachedReplaySnapshot,
        now: ScheduleClockTick,
        mode: SessionMode,
        daily_new_boost_today: u32,
        daily_new_boost_floor_today: Option<u32>,
    ) -> DebtBudget {
        let replayed_dual = &snap.replayed_dual;
        let dual = &replayed_dual.dual;
        let prod_scheduler = self.production_scheduler(replayed_dual.prod_interday_probe_count);
        let sentence_minutes = self.with_known_mask(snap, |known_mask| {
            project_7d_debt_minutes_iter(
                prod_scheduler,
                dual.production()
                    .records()
                    .iter()
                    .filter(|(lp_id, _)| self.is_track_p_record_promptable(snap, lp_id, known_mask))
                    .map(|(_, rec)| DueDebtItem {
                        state: &rec.state,
                        last_review_at: rec.last_review_at,
                        due_at: rec.raw_due_at,
                        expected_active_secs: DEFAULT_EXPECTED_ACTIVE_SECS,
                    }),
                now,
                DEFAULT_LAPSE_COST_MULTIPLIER,
            )
            .unwrap_or(0.0)
        });
        let has_vocab_catalog = !self.vocab_catalog.eligible_items().is_empty();
        let vocab_minutes = project_7d_debt_minutes_iter(
            &self.scheduler,
            dual.standalone_records()
                .iter()
                .filter(|(lp_id, _)| !has_vocab_catalog || self.has_vocab_item_for_lp(lp_id))
                .map(|(_, rec)| DueDebtItem {
                    state: &rec.state,
                    last_review_at: rec.last_review_at,
                    due_at: rec.raw_due_at,
                    expected_active_secs: DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS,
                }),
            now,
            DEFAULT_LAPSE_COST_MULTIPLIER,
        )
        .unwrap_or(0.0);
        let projected_7d_debt_min = sentence_minutes + vocab_minutes;
        let smoothed_lapse_rate = |records: &BTreeMap<String, kg_schedule::LpRecord>| -> f64 {
            let (reviews, errors) = records.values().fold((0u64, 0u64), |(r, e), rec| {
                (
                    r.saturating_add(rec.review_count),
                    e.saturating_add(rec.unaided_error_count),
                )
            });
            (LAPSE_PRIOR_RATE * LAPSE_PRIOR_PSEUDOCOUNT + (errors as f64))
                / (LAPSE_PRIOR_PSEUDOCOUNT + (reviews as f64))
        };
        // `srs-scheduler.md` §4.1: Track P uses chronological EWMA (alpha = 0.08, lambda_0 = 0.10)
        // so Day-1 give-ups pause new intros during struggle bursts without permanent lockout;
        // take `max(lambda_P, lambda_L)` so easy Track L drills cannot dilute Track P lapses.
        let prod_lapse_rate = if replayed_dual.prod_review_count > 0 {
            replayed_dual.prod_lapse_ewma
        } else {
            LAPSE_PRIOR_RATE
        };
        let recent_lapse_rate = prod_lapse_rate.max(smoothed_lapse_rate(dual.standalone_records()));
        let new_base_override = match mode {
            SessionMode::Practice => (daily_new_boost_today > 0).then(|| {
                let added = self
                    .default_daily_new_base()
                    .saturating_add(daily_new_boost_today);
                daily_new_boost_floor_today.map_or(added, |floor| added.max(floor))
            }),
            SessionMode::Review | SessionMode::Consolidation => Some(0),
        };
        DebtBudget {
            projected_7d_debt_min,
            daily_budget_min: DEFAULT_DAILY_BUDGET_MIN,
            recent_lapse_rate,
            new_base_override,
        }
    }

    fn compute_next_due(
        &self,
        snap: &CachedReplaySnapshot,
        server_timestamp_ms: i64,
    ) -> (Option<i64>, Option<i64>) {
        let dual = &snap.replayed_dual.dual;
        let prod = dual.production().records();
        let vocab = dual.standalone_records();
        if prod.is_empty() && vocab.is_empty() && snap.pedagogy.introduced_lps.is_empty() {
            return (None, None);
        }

        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let suppress_recent_production = self.auto_interleave_enabled();
        let mut earliest_ms: Option<i64> = None;

        let due_now = self.with_known_mask(snap, |known_mask| {
            for (lp_id, rec) in prod {
                if !self.is_track_p_record_promptable(snap, lp_id, known_mask) {
                    continue;
                }
                let mut eligible = rec
                    .raw_due_at
                    .max(rec.next_eligible_at)
                    .max(rec.last_review_at.add_secs(self.selector_config.t_min_same_day_secs));
                if let Some(cd) = snap.pedagogy.cooldown_ready_tick(lp_id) {
                    eligible = eligible.max(cd);
                }
                if now >= eligible {
                    return true;
                }
                let ms = eligible.as_millis_saturating();
                earliest_ms = Some(earliest_ms.map_or(ms, |cur| cur.min(ms)));
            }

            for lp_id in &snap.pedagogy.introduced_lps {
                if prod.contains_key(lp_id.as_str())
                    || !self.is_track_p_record_promptable(snap, lp_id, known_mask)
                {
                    continue;
                }
                if let Some(cd) = snap.pedagogy.cooldown_ready_tick(lp_id) {
                    if now >= cd {
                        return true;
                    }
                    let ms = cd.as_millis_saturating();
                    earliest_ms = Some(earliest_ms.map_or(ms, |cur| cur.min(ms)));
                }
            }
            false
        });
        if due_now {
            return (None, None);
        }

        for (lp_id, rec) in vocab {
            if !self.has_vocab_item_for_lp(lp_id) {
                continue;
            }
            let mut eligible = rec
                .raw_due_at
                .max(rec.next_eligible_at)
                .max(rec.last_review_at.add_secs(self.selector_config.t_min_same_day_secs));
            if let Some(touched) =
                self.vocab_last_touched_tick(snap, &snap.vocab_replay.last_vocab_dealt_ms_by_lp, lp_id)
            {
                eligible = eligible.max(touched.add_secs(self.selector_config.t_min_same_day_secs));
            }
            if suppress_recent_production {
                if let Some(until) = dual.recent_production_suppression_until(lp_id) {
                    eligible = eligible.max(until);
                }
                if let Some(until) = self.vocab_confusable_blocked_until(
                    snap,
                    &snap.vocab_replay.last_vocab_dealt_ms_by_lp,
                    lp_id,
                ) {
                    eligible = eligible.max(until);
                }
            }
            if now >= eligible {
                return (None, None);
            }
            let ms = eligible.as_millis_saturating();
            earliest_ms = Some(earliest_ms.map_or(ms, |cur| cur.min(ms)));
        }

        match earliest_ms {
            Some(ms) if ms > server_timestamp_ms => {
                (Some(ms), Some(ms.saturating_sub(server_timestamp_ms)))
            }
            _ => (None, None),
        }
    }

    fn compute_pacing_state(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        early_consolidation: bool,
        boost_override: Option<(u32, Option<u32>)>,
        server_timestamp_ms: i64,
    ) -> (u32, kg_schedule::DebtDamping, u32) {
        self.compute_pacing_state_with_budget(
            snap,
            mode,
            early_consolidation,
            boost_override,
            server_timestamp_ms,
            None,
        )
    }

    fn compute_pacing_state_with_budget(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        early_consolidation: bool,
        boost_override: Option<(u32, Option<u32>)>,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
    ) -> (u32, kg_schedule::DebtDamping, u32) {
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
        let (debt_budget, new_introduced_today) = match precomputed_budget {
            Some((b, n)) if boost_override.is_none() => (*b, *n),
            _ => {
                let (daily_new_boost_today, daily_new_boost_floor_today) = match boost_override {
                    Some((b, f)) => (b, f),
                    None => (
                        snap.daily_new_boost_for_day(today),
                        snap.daily_new_boost_floor_for_day(today),
                    ),
                };
                let b = self.combined_debt_budget(
                    snap,
                    now,
                    mode,
                    daily_new_boost_today,
                    daily_new_boost_floor_today,
                );
                let n = self.combined_new_introduced_today(snap, today);
                (b, n)
            }
        };
        let damping = self.selector_config.debt.evaluate(&debt_budget);
        let daily_new_cap = if early_consolidation {
            self.selector_config
                .effective_daily_new_cap_at_consolidation(&damping, new_introduced_today)
        } else {
            self.selector_config
                .effective_daily_new_cap(&damping, new_introduced_today)
        };
        (new_introduced_today, damping, daily_new_cap)
    }

    fn organic_active_lps_count(&self, snap: &CachedReplaySnapshot) -> usize {
        let dual = &snap.replayed_dual.dual;
        let mut active: BTreeSet<&str> = BTreeSet::new();
        for (lp, rec) in dual.production().records() {
            if rec.review_count > 0 || !snap.placement.placed_items.contains_key(lp) {
                active.insert(lp.as_str());
            }
        }
        for (lp, rec) in dual.standalone_records() {
            if rec.review_count > 0 || !snap.placement.placed_items.contains_key(lp) {
                active.insert(lp.as_str());
            }
        }
        for lp in &snap.pedagogy.introduced_lps {
            if !snap.placement.placed_items.contains_key(lp) {
                active.insert(lp.as_str());
            }
        }
        active.len()
    }

    fn build_pacing_json(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        early_consolidation: bool,
        boost_override: Option<(u32, Option<u32>)>,
        server_timestamp_ms: i64,
    ) -> Value {
        self.build_pacing_json_with_budget(
            snap,
            mode,
            early_consolidation,
            boost_override,
            server_timestamp_ms,
            None,
        )
    }

    fn build_pacing_json_with_budget(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        early_consolidation: bool,
        boost_override: Option<(u32, Option<u32>)>,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
    ) -> Value {
        self.build_pacing_json_for_session_with_budget(
            snap,
            None,
            mode,
            early_consolidation,
            boost_override,
            server_timestamp_ms,
            precomputed_budget,
        )
    }

    fn build_pacing_json_for_session(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: Option<&str>,
        mode: SessionMode,
        early_consolidation: bool,
        boost_override: Option<(u32, Option<u32>)>,
        server_timestamp_ms: i64,
    ) -> Value {
        self.build_pacing_json_for_session_with_budget(
            snap,
            session_id,
            mode,
            early_consolidation,
            boost_override,
            server_timestamp_ms,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_pacing_json_for_session_with_budget(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: Option<&str>,
        mode: SessionMode,
        early_consolidation: bool,
        boost_override: Option<(u32, Option<u32>)>,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
    ) -> Value {
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
        let daily_new_boost_today = boost_override
            .map(|(b, _)| b)
            .unwrap_or_else(|| snap.daily_new_boost_for_day(today));
        let (new_introduced_today, _, daily_new_cap) = self.compute_pacing_state_with_budget(
            snap,
            mode,
            early_consolidation,
            boost_override,
            server_timestamp_ms,
            precomputed_budget,
        );
        let daily_new_cap_reached = new_introduced_today >= daily_new_cap;
        let (next_due_at_ms, next_due_in_ms) = self.compute_next_due(snap, server_timestamp_ms);
        let now_sec = ScheduleClockTick::from_millis_floor(server_timestamp_ms).as_secs();
        let organic_active = self.organic_active_lps_count(snap);
        let placement_active =
            session_id.is_some_and(|sid| snap.placement.active_run_by_session.contains_key(sid));
        let placement_offer = session_id
            .map(|sid| {
                snap.placement
                    .is_offer_eligible(sid, organic_active, now_sec)
            })
            .unwrap_or_else(|| {
                snap.placement.active_run_by_session.is_empty()
                    && snap
                        .placement
                        .is_offer_eligible("", organic_active, now_sec)
            });

        json!({
            "early_consolidation": early_consolidation,
            "daily_new_cap_reached": daily_new_cap_reached,
            "new_introduced_today": new_introduced_today,
            "daily_new_cap": daily_new_cap,
            "daily_new_boost_today": daily_new_boost_today,
            "next_due_at_ms": next_due_at_ms,
            "next_due_in_ms": next_due_in_ms,
            "placement_offer": placement_offer,
            "placement_active": placement_active,
        })
    }

    fn combined_new_introduced_today(&self, snap: &CachedReplaySnapshot, today: i64) -> u32 {
        if snap.first_intro_ms_by_edition_lp.len() == self.derived_indices.edition_lp_ids_vec.len()
        {
            return snap.new_introduced_by_day.get(&today).copied().unwrap_or(0);
        }
        let replayed = &snap.replayed_dual;
        let pedagogy = &snap.pedagogy;
        let in_scope = &self.derived_indices.in_scope_lps;
        let mut earliest_ms: HashMap<&str, i64> = HashMap::new();
        for (lp_id, &ts) in replayed
            .prod_first_seen_ms
            .iter()
            .chain(replayed.vocab_first_seen_ms.iter())
            .chain(pedagogy.first_introduced_ms_by_lp.iter())
        {
            let key = lp_id.as_str();
            if in_scope.contains(key) {
                earliest_ms
                    .entry(key)
                    .and_modify(|prev| *prev = (*prev).min(ts))
                    .or_insert(ts);
            }
        }
        earliest_ms
            .values()
            .filter(|&&ts| ts.div_euclid(MS_PER_DAY) == today)
            .count() as u32
    }

    fn compute_known_lps(snap: &CachedReplaySnapshot) -> BTreeSet<String> {
        let mut known = snap.pedagogy.introduced_lps.clone();
        known.extend(snap.replayed_dual.dual.production().records().keys().cloned());
        known.extend(snap.vocab_introduced_lps.iter().cloned());
        known
    }

    fn select_runtime_teach_example_id(
        &self,
        quizzed_prompt_id: &str,
        known_lps: &BTreeSet<String>,
    ) -> Option<String> {
        let quizzed_meta = self.pack_meta.get(quizzed_prompt_id)?;
        let indices = self.prompts_by_anchor_lp.get(&quizzed_meta.target_lp)?;
        let prompts = &self.catalog().prompts;
        let quizzed_reg = self.required_register_str(quizzed_prompt_id);
        let is_lex = quizzed_meta.target_lp.starts_with("lp:lex.");
        let quizzed_ste_surface = quizzed_meta
            .self_teach_example
            .as_ref()
            .and_then(|s| s.target_surface.as_deref());
        let base_surface = is_lex
            .then(|| {
                self.vocab_catalog
                    .items
                    .iter()
                    .find(|v| v.lp_id.as_str() == quizzed_meta.target_lp)
                    .map(|v| v.canonical_display.as_str())
            })
            .flatten();
        let q_neg = is_lex && lex_is_negative(quizzed_ste_surface, &quizzed_meta.answer);
        let q_past = is_lex && lex_is_past(quizzed_ste_surface);
        let q_te = is_lex && lex_is_te(quizzed_ste_surface);

        indices
            .iter()
            .filter_map(|&idx| {
                let cand_id = prompts[idx].prompt_id.as_str();
                if cand_id == quizzed_prompt_id {
                    return None;
                }
                let cand_meta = self.pack_meta.get(cand_id)?;
                let cand_ste = cand_meta.self_teach_example.as_ref()?;
                if cand_meta.answer == quizzed_meta.answer {
                    return None;
                }
                let reg_rank =
                    register_match_rank(quizzed_reg, self.required_register_str(cand_id));
                let lex_rank = if is_lex {
                    let cand_surf = cand_ste.target_surface.as_deref();
                    let exact_surface =
                        quizzed_ste_surface.is_some_and(|q| cand_surf == Some(q));
                    let same_polarity =
                        lex_is_negative(cand_surf, &cand_meta.answer) == q_neg;
                    let same_tense_aspect = lex_is_past(cand_surf) == q_past
                        && lex_is_te(cand_surf) == q_te;
                    let is_base_form =
                        base_surface.is_some_and(|b| cand_surf == Some(b));
                    (
                        exact_surface,
                        same_polarity && same_tense_aspect,
                        same_polarity,
                        is_base_form,
                    )
                } else {
                    (false, false, false, false)
                };
                let known_support = cand_meta
                    .support_lps
                    .iter()
                    .filter(|lp| known_lps.contains(lp.as_str()))
                    .count();
                let unknown_support = cand_meta.support_lps.len() - known_support;
                Some((
                    idx,
                    cand_id,
                    reg_rank,
                    lex_rank,
                    cand_meta.is_intro,
                    known_support,
                    unknown_support,
                ))
            })
            .max_by_key(
                |(idx, _, reg_rank, lex_rank, is_intro, known_support, unknown_support)| {
                    (
                        *reg_rank,
                        *lex_rank,
                        *known_support,
                        Reverse(*unknown_support),
                        *is_intro,
                        Reverse(*idx),
                    )
                },
            )
            .map(|(_, cand_id, _, _, _, _, _)| cand_id.to_owned())
    }

    fn with_known_mask<R>(&self, snap: &CachedReplaySnapshot, f: impl FnOnce(&[bool]) -> R) -> R {
        if snap.known_mask.len() == self.derived_indices.known_lp_count {
            f(&snap.known_mask)
        } else {
            let mut mask = vec![false; self.derived_indices.known_lp_count];
            for lp in &snap.pedagogy.introduced_lps {
                if let Some(&idx) = self.derived_indices.known_lp_index.get(lp.as_str()) {
                    mask[idx] = true;
                }
            }
            for lp in snap.replayed_dual.dual.production().records().keys() {
                if let Some(&idx) = self.derived_indices.known_lp_index.get(lp.as_str()) {
                    mask[idx] = true;
                }
            }
            for lp in &snap.vocab_introduced_lps {
                if let Some(&idx) = self.derived_indices.known_lp_index.get(lp.as_str()) {
                    mask[idx] = true;
                }
            }
            f(&mask)
        }
    }

    fn is_known_lp_in_mask(&self, lp_id: &str, known_mask: &[bool]) -> bool {
        self.derived_indices
            .known_lp_index
            .get(lp_id)
            .is_some_and(|&idx| known_mask[idx])
    }

    fn is_pack_prompt_idx_eligible(
        &self,
        idx: usize,
        known_mask: &[bool],
        check_prereqs: bool,
    ) -> bool {
        let Some(Some(meta)) = self.derived_indices.pack_prompts_by_idx.get(idx) else {
            return false;
        };
        is_pack_prompt_meta_eligible(meta, known_mask, check_prereqs)
    }

    fn has_eligible_pack_sentence_for_lp(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
        known_mask: &[bool],
        check_prereqs: bool,
    ) -> bool {
        if !snap.pack_eligibility_stale
            && snap.eligible_pack_by_anchor_no_prereq.len() == self.derived_indices.known_lp_count
        {
            let Some(&idx) = self.derived_indices.known_lp_index.get(lp_id) else {
                return false;
            };
            return if check_prereqs {
                snap.eligible_pack_by_anchor_with_prereq[idx]
            } else {
                snap.eligible_pack_by_anchor_no_prereq[idx]
            };
        }
        let Some(indices) = self.prompts_by_anchor_lp.get(lp_id) else {
            return false;
        };
        indices
            .iter()
            .any(|&idx| self.is_pack_prompt_idx_eligible(idx, known_mask, check_prereqs))
    }

    fn is_pack_prompt_eligible(
        &self,
        prompt_id: &str,
        known_lps: &BTreeSet<String>,
        check_prereqs: bool,
    ) -> bool {
        let Some(meta) = self.pack_meta.get(prompt_id) else {
            return false;
        };
        if !meta
            .support_lps
            .iter()
            .all(|lp| known_lps.contains(lp.as_str()))
        {
            return false;
        }
        if check_prereqs {
            if !meta
                .prereq_lps
                .iter()
                .all(|lp| known_lps.contains(lp.as_str()))
            {
                return false;
            }
            if !meta.prereq_any_of.is_empty()
                && !meta
                    .prereq_any_of
                    .iter()
                    .any(|branch| branch.iter().all(|lp| known_lps.contains(lp.as_str())))
            {
                return false;
            }
        }
        true
    }

    fn has_any_eligible_pack_sentence(&self, snap: &CachedReplaySnapshot) -> bool {
        if !snap.pack_eligibility_stale
            && snap.known_mask.len() == self.derived_indices.known_lp_count
        {
            return snap.eligible_pack_prompt_count > 0;
        }
        self.with_known_mask(snap, |known_mask| {
            self.derived_indices
                .pack_prompts_by_idx
                .iter()
                .enumerate()
                .any(|(idx, meta_opt)| {
                    let Some(meta) = meta_opt else {
                        return false;
                    };
                    let check_prereqs = !known_mask[meta.anchor_lp_idx];
                    self.is_pack_prompt_idx_eligible(idx, known_mask, check_prereqs)
                })
        })
    }

    fn select_next_pack_prompt(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        server_timestamp_ms: i64,
    ) -> Result<Option<PackPromptSelection>, EngineError> {
        self.select_next_pack_prompt_with_budget(snap, mode, server_timestamp_ms, None)
    }

    fn select_next_pack_prompt_with_budget(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
    ) -> Result<Option<PackPromptSelection>, EngineError> {
        let no_excluded = BTreeSet::new();
        self.select_next_pack_prompt_with_options(
            snap,
            mode,
            server_timestamp_ms,
            precomputed_budget,
            &no_excluded,
            true,
        )
    }

    fn select_next_pack_prompt_with_options(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
        excluded_lps: &BTreeSet<String>,
        allow_introduce_new: bool,
    ) -> Result<Option<PackPromptSelection>, EngineError> {
        if let Some(choice) = self.select_next_pack_prompt_inner(
            snap,
            mode,
            server_timestamp_ms,
            true,
            precomputed_budget,
            excluded_lps,
            allow_introduce_new,
        )? {
            return Ok(Some(choice));
        }
        self.select_next_pack_prompt_inner(
            snap,
            mode,
            server_timestamp_ms,
            false,
            precomputed_budget,
            excluded_lps,
            allow_introduce_new,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_next_pack_prompt_inner(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        server_timestamp_ms: i64,
        respect_question_wait: bool,
        precomputed_budget: Option<&(DebtBudget, u32)>,
        excluded_lps: &BTreeSet<String>,
        allow_introduce_new: bool,
    ) -> Result<Option<PackPromptSelection>, EngineError> {
        let catalog = self.catalog();
        let len = catalog.len();
        let replayed_dual = &snap.replayed_dual;
        let dual = &replayed_dual.dual;
        let pedagogy = &snap.pedagogy;
        let is_waiting = |lp_id: &str| -> bool {
            respect_question_wait && pedagogy.is_question_waiting(lp_id, snap.pedagogy_served_seq)
        };
        let ingestor = dual.production();
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
        let shift = (self.seed.value() % (len as u64)) as usize;

        self.with_known_mask(snap, |known_mask| {
            let eligible_prompt_count = if !snap.pack_eligibility_stale
                && snap.known_mask.len() == self.derived_indices.known_lp_count
            {
                snap.eligible_pack_prompt_count
            } else {
                self.derived_indices
                    .pack_prompts_by_idx
                    .iter()
                    .enumerate()
                    .filter(|(idx, meta_opt)| {
                        let Some(meta) = meta_opt else {
                            return false;
                        };
                        let check_prereqs = !known_mask[meta.anchor_lp_idx];
                        self.is_pack_prompt_idx_eligible(*idx, known_mask, check_prereqs)
                    })
                    .count()
            };

            let mut active_lps = Vec::new();
            for (lp_id, rec) in ingestor.records() {
                if excluded_lps.contains(lp_id.as_str())
                    || is_waiting(lp_id)
                    || !self.catalog_anchors.contains(lp_id.as_str())
                    || !self.has_eligible_pack_sentence_for_lp(snap, lp_id, known_mask, false)
                {
                    continue;
                }
                let next_eligible_at = pedagogy
                    .cooldown_ready_tick(lp_id)
                    .map_or(rec.next_eligible_at, |cd| rec.next_eligible_at.max(cd));
                let base_utility = self.lp_base_utility(lp_id);
                let utility =
                    base_utility + dual.contextual_reinforcement_bonus(lp_id, base_utility);
                active_lps.push(ActiveLp {
                    lp_id: lp_id.clone(),
                    state: rec.state,
                    last_review_at: rec.last_review_at,
                    raw_due_at: rec.raw_due_at,
                    next_eligible_at,
                    utility,
                });
            }

            let mut eligible_new_lps = Vec::new();
            let mut earliest_teach_only_due: Option<(ScheduleClockTick, u64, usize, String)> = None;
            for (lp_id, rot_idx) in &self.anchor_order {
                let lp_id = lp_id.as_str();
                let rot_idx = *rot_idx;
                if excluded_lps.contains(lp_id)
                    || ingestor.record(lp_id).is_some()
                    || is_waiting(lp_id)
                {
                    continue;
                }
                let is_introduced = pedagogy.introduced_lps.contains(lp_id);
                let check_prereqs = !self.is_known_lp_in_mask(lp_id, known_mask);
                if !self.has_eligible_pack_sentence_for_lp(snap, lp_id, known_mask, check_prereqs) {
                    continue;
                }
                if is_introduced
                    && let Some(ready_at) = pedagogy.cooldown_ready_tick(lp_id)
                    && now >= ready_at
                {
                    let key = (ready_at, pedagogy.last_served_lp(lp_id), rot_idx);
                    if earliest_teach_only_due
                        .as_ref()
                        .is_none_or(|cur| key < (cur.0, cur.1, cur.2))
                    {
                        earliest_teach_only_due = Some((
                            ready_at,
                            pedagogy.last_served_lp(lp_id),
                            rot_idx,
                            lp_id.to_owned(),
                        ));
                    }
                }
                let last_served = pedagogy.last_served_lp(lp_id);
                let compiled_utility = self.lp_base_utility(lp_id);
                let intro_damping = if is_introduced { 0.25 } else { 1.0 };
                let raw_utility = (compiled_utility * intro_damping) / (1.0 + (last_served as f64));
                let utility = if is_introduced {
                    raw_utility + dual.contextual_reinforcement_bonus(lp_id, raw_utility)
                } else {
                    raw_utility
                };
                let macro_kind = if lp_id.starts_with("lp:lex.") {
                    LpMacroKind::Vocabulary
                } else {
                    LpMacroKind::Grammar
                };
                eligible_new_lps.push(CandidateNewLp {
                    lp_id: lp_id.to_owned(),
                    macro_kind,
                    utility,
                    is_tail: self.tail_lps.contains(lp_id),
                    unlocked_at: self.lp_unlocked_at(snap, lp_id, now),
                });
            }

            let (debt_budget, new_introduced_today) = match precomputed_budget {
                Some((b, n)) => (*b, *n),
                None => (
                    self.combined_debt_budget(
                        snap,
                        now,
                        mode,
                        snap.daily_new_boost_for_day(today),
                        snap.daily_new_boost_floor_for_day(today),
                    ),
                    self.combined_new_introduced_today(snap, today),
                ),
            };

            let effective_eligible_new_lps: &[CandidateNewLp] =
                if !allow_introduce_new && !active_lps.is_empty() {
                    &[]
                } else {
                    &eligible_new_lps
                };
            let prod_scheduler =
                self.production_scheduler(snap.replayed_dual.prod_interday_probe_count);
            let selection = select_action_with_tie_ranks(
                prod_scheduler,
                &self.selector_config,
                &kg_schedule::SelectionInput {
                    now,
                    approved_content_count: eligible_prompt_count,
                    active_lps: &active_lps,
                    eligible_new_lps: effective_eligible_new_lps,
                    debt_budget,
                    new_introduced_today,
                    tail_cursor: snap.tail_cursor,
                },
                &self.anchor_order_ranks,
            )
            .map_err(|_| EngineError::InvalidInput("scheduler selection failed".to_owned()))?;
            let next_cursor = selection.next_cursor;

            let (
                chosen_lp,
                is_due,
                selection_reason,
                consolidation_reason,
                srs_update_eligible,
                stop_cue,
            ) = match selection.action {
                ScheduledAction::DueReview {
                    lp_id, stop_cue, ..
                } => (
                    Some(lp_id),
                    true,
                    SelectionReason::DueReview,
                    None,
                    true,
                    stop_cue,
                ),
                ScheduledAction::IntroduceNew {
                    lp_id, stop_cue, ..
                } => {
                    if let Some((_, _, _, due_lp)) = earliest_teach_only_due {
                        (
                            Some(due_lp),
                            true,
                            SelectionReason::DueReview,
                            None,
                            true,
                            false,
                        )
                    } else if !allow_introduce_new {
                        (
                            Some(lp_id),
                            false,
                            SelectionReason::EarlyConsolidation,
                            Some(ConsolidationReason::ExposureOnlyWhilePaused),
                            false,
                            true,
                        )
                    } else {
                        (
                            Some(lp_id),
                            false,
                            SelectionReason::IntroduceNew,
                            None,
                            true,
                            stop_cue,
                        )
                    }
                }
                ScheduledAction::EarlyConsolidation {
                    lp_id,
                    reason,
                    srs_update_eligible,
                    stop_cue,
                    ..
                } => {
                    if let Some((_, _, _, due_lp)) = earliest_teach_only_due {
                        (
                            Some(due_lp),
                            true,
                            SelectionReason::DueReview,
                            None,
                            true,
                            false,
                        )
                    } else if reason == ConsolidationReason::ExposureOnlyWhilePaused
                        && !pedagogy.introduced_lps.is_empty()
                    {
                        let taught_candidate = self
                            .anchor_order
                            .iter()
                            .filter(|(cand_lp, _)| {
                                !excluded_lps.contains(cand_lp.as_str())
                                    && !is_waiting(cand_lp.as_str())
                                    && pedagogy.introduced_lps.contains(cand_lp.as_str())
                                    && ingestor.record(cand_lp.as_str()).is_none()
                                    && self.has_eligible_pack_sentence_for_lp(
                                        snap,
                                        cand_lp.as_str(),
                                        known_mask,
                                        false,
                                    )
                            })
                            .min_by_key(|(cand_lp, rot_idx)| {
                                (pedagogy.last_served_lp(cand_lp.as_str()), *rot_idx)
                            })
                            .map(|(cand_lp, _)| cand_lp.clone());
                        if let Some(taught_lp) = taught_candidate {
                            (
                                Some(taught_lp),
                                false,
                                SelectionReason::EarlyConsolidation,
                                Some(ConsolidationReason::CooldownRefresh),
                                false,
                                true,
                            )
                        } else {
                            (
                                Some(lp_id),
                                false,
                                SelectionReason::EarlyConsolidation,
                                Some(reason),
                                srs_update_eligible,
                                stop_cue,
                            )
                        }
                    } else if reason == ConsolidationReason::CooldownRefresh {
                        let rotated_lp = active_lps
                            .iter()
                            .filter(|lp| {
                                now.elapsed_secs_since(lp.last_review_at)
                                    < self.selector_config.t_min_same_day_secs
                            })
                            .min_by(|a, b| {
                                pedagogy
                                    .last_served_lp(&a.lp_id)
                                    .cmp(&pedagogy.last_served_lp(&b.lp_id))
                                    .then_with(|| a.last_review_at.cmp(&b.last_review_at))
                                    .then_with(|| a.lp_id.cmp(&b.lp_id))
                            })
                            .map(|lp| lp.lp_id.clone())
                            .unwrap_or(lp_id);
                        (
                            Some(rotated_lp),
                            false,
                            SelectionReason::EarlyConsolidation,
                            Some(reason),
                            srs_update_eligible,
                            stop_cue,
                        )
                    } else {
                        (
                            Some(lp_id),
                            false,
                            SelectionReason::EarlyConsolidation,
                            Some(reason),
                            srs_update_eligible,
                            stop_cue,
                        )
                    }
                }
                ScheduledAction::DeploymentMisconfigured { .. } => {
                    if let Some((_, _, _, due_lp)) = earliest_teach_only_due {
                        (
                            Some(due_lp),
                            true,
                            SelectionReason::DueReview,
                            None,
                            true,
                            false,
                        )
                    } else {
                        let fallback = self
                            .anchor_order
                            .iter()
                            .filter(|(lp_id, _)| {
                                !excluded_lps.contains(lp_id.as_str())
                                    && !is_waiting(lp_id.as_str())
                                    && {
                                        let check_prereqs =
                                            !self.is_known_lp_in_mask(lp_id, known_mask);
                                        self.has_eligible_pack_sentence_for_lp(
                                            snap,
                                            lp_id,
                                            known_mask,
                                            check_prereqs,
                                        )
                                    }
                            })
                            .min_by_key(|(lp_id, rot_idx)| {
                                let unseen_rank =
                                    u8::from(!pedagogy.introduced_lps.contains(lp_id));
                                (unseen_rank, pedagogy.last_served_lp(lp_id), *rot_idx)
                            })
                            .map(|(lp_id, _)| lp_id.clone());
                        let reason = if fallback.is_some() {
                            SelectionReason::Fallback
                        } else {
                            SelectionReason::None
                        };
                        (fallback, false, reason, None, true, false)
                    }
                }
            };

            let Some(ref lp_id) = chosen_lp else {
                return Ok(None);
            };

            let check_prereqs = !self.is_known_lp_in_mask(lp_id, known_mask);
            let deal_mode = if !pedagogy.introduced_lps.contains(lp_id.as_str())
                || pedagogy.is_pending_reteach(lp_id.as_str())
            {
                DealMode::Teach
            } else if is_due || mode == SessionMode::Review {
                DealMode::Review
            } else {
                DealMode::Practice
            };

            let Some(indices) = self.prompts_by_anchor_lp.get(lp_id.as_str()) else {
                return Ok(None);
            };
            let Some(&idx) = indices
                .iter()
                .filter(|&&i| self.is_pack_prompt_idx_eligible(i, known_mask, check_prereqs))
                .min_by_key(|&&i| {
                    let pid = catalog.prompts[i].prompt_id.as_str();
                    let is_intro = pid.ends_with("/intro");
                    let role_rank = if deal_mode == DealMode::Teach {
                        u8::from(!is_intro)
                    } else {
                        u8::from(is_intro)
                    };
                    (
                        role_rank,
                        pedagogy.last_served_prompt(pid),
                        (i + len - shift) % len,
                    )
                })
            else {
                return Ok(None);
            };

            Ok(Some(PackPromptSelection {
                idx,
                deal_mode,
                reason: selection_reason,
                consolidation_reason,
                srs_update_eligible,
                stop_cue,
                next_tail_cursor: (selection_reason == SelectionReason::IntroduceNew)
                    .then_some(next_cursor),
            }))
        })
    }

    fn select_next_prompt_index(
        &self,
        snap: &CachedReplaySnapshot,
        session: &ReplayedSession,
        mode: SessionMode,
        server_timestamp_ms: i64,
    ) -> Result<PromptIndexSelection, EngineError> {
        let no_excluded = BTreeSet::new();
        self.select_next_prompt_index_excluding(
            snap,
            session,
            mode,
            server_timestamp_ms,
            &no_excluded,
        )
    }

    fn select_next_prompt_index_excluding(
        &self,
        snap: &CachedReplaySnapshot,
        session: &ReplayedSession,
        mode: SessionMode,
        server_timestamp_ms: i64,
        excluded_lps: &BTreeSet<String>,
    ) -> Result<PromptIndexSelection, EngineError> {
        let catalog = self.catalog();
        let len = catalog.len();
        let replayed_dual = &snap.replayed_dual;
        let dual = &replayed_dual.dual;
        let ingestor = dual.production();
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);

        let mut active_lps = Vec::new();
        for (lp_id, rec) in ingestor.records() {
            if excluded_lps.contains(lp_id.as_str())
                || !self.catalog_anchors.contains(lp_id.as_str())
            {
                continue;
            }
            let base_utility = self.lp_base_utility(lp_id);
            let utility = base_utility + dual.contextual_reinforcement_bonus(lp_id, base_utility);
            active_lps.push(ActiveLp {
                lp_id: lp_id.clone(),
                state: rec.state,
                last_review_at: rec.last_review_at,
                raw_due_at: rec.raw_due_at,
                next_eligible_at: rec.next_eligible_at,
                utility,
            });
        }

        let shift = (self.seed.value() % (len as u64)) as usize;
        let mut seen_new_lps = BTreeSet::new();
        let mut eligible_new_lps = Vec::new();
        let start_tick = snap.first_event_tick.unwrap_or(now);
        for spec in &catalog.prompts {
            let lp_id = spec.anchor_lp.as_str();
            if excluded_lps.contains(lp_id)
                || ingestor.record(lp_id).is_some()
                || !seen_new_lps.insert(lp_id)
            {
                continue;
            }
            let last_served = session
                .last_served_turn_by_prompt
                .get(spec.prompt_id.as_str())
                .copied()
                .unwrap_or(0);
            // Recently given-up unrecorded prompts sort behind never-served prompts without
            // removing them from eligibility.
            let utility = self.lp_base_utility(lp_id) / (1.0 + (last_served as f64));
            let macro_kind = if lp_id.starts_with("lp:lex.") || lp_id.starts_with("sym.lp.v.") {
                LpMacroKind::Vocabulary
            } else {
                LpMacroKind::Grammar
            };
            eligible_new_lps.push(CandidateNewLp {
                lp_id: lp_id.to_owned(),
                macro_kind,
                utility,
                is_tail: self.tail_lps.contains(lp_id) || spec.band == JlptBand::N1,
                unlocked_at: start_tick,
            });
        }

        let debt_budget = self.combined_debt_budget(
            snap,
            now,
            mode,
            snap.daily_new_boost_for_day(today),
            snap.daily_new_boost_floor_for_day(today),
        );
        let new_introduced_today = self.combined_new_introduced_today(snap, today);

        let prod_scheduler =
            self.production_scheduler(snap.replayed_dual.prod_interday_probe_count);
        let selection = select_action_with_tie_ranks(
            prod_scheduler,
            &self.selector_config,
            &kg_schedule::SelectionInput {
                now,
                approved_content_count: len,
                active_lps: &active_lps,
                eligible_new_lps: &eligible_new_lps,
                debt_budget,
                new_introduced_today,
                tail_cursor: snap.tail_cursor,
            },
            &self.anchor_order_ranks,
        )
        .map_err(|_| EngineError::InvalidInput("scheduler selection failed".to_owned()))?;
        let next_cursor = selection.next_cursor;

        let (target_lp, selection_reason, consolidation_reason, srs_update_eligible, stop_cue) =
            match selection.action {
                ScheduledAction::DueReview {
                    lp_id, stop_cue, ..
                } => (
                    Some(lp_id),
                    SelectionReason::DueReview,
                    None,
                    true,
                    stop_cue,
                ),
                ScheduledAction::IntroduceNew {
                    lp_id, stop_cue, ..
                } => (
                    Some(lp_id),
                    SelectionReason::IntroduceNew,
                    None,
                    true,
                    stop_cue,
                ),
                ScheduledAction::EarlyConsolidation {
                    lp_id,
                    reason,
                    srs_update_eligible,
                    stop_cue,
                    ..
                } => (
                    Some(lp_id),
                    SelectionReason::EarlyConsolidation,
                    Some(reason),
                    srs_update_eligible,
                    stop_cue,
                ),
                ScheduledAction::DeploymentMisconfigured { .. } => {
                    (None, SelectionReason::Fallback, None, true, false)
                }
            };

        if let Some(lp_id) = target_lp
            && let Some(indices) = self.prompts_by_anchor_lp.get(lp_id.as_str())
        {
            let matching_anchor = indices.iter().copied().min_by_key(|&idx| {
                let p = &catalog.prompts[idx];
                (
                    session
                        .last_served_turn_by_prompt
                        .get(p.prompt_id.as_str())
                        .copied()
                        .unwrap_or(0),
                    (idx + len - shift) % len,
                )
            });
            if let Some(idx) = matching_anchor {
                return Ok(PromptIndexSelection {
                    idx,
                    reason: selection_reason,
                    consolidation_reason,
                    srs_update_eligible,
                    stop_cue,
                    next_tail_cursor: (selection_reason == SelectionReason::IntroduceNew)
                        .then_some(next_cursor),
                });
            }
        }

        let base_fallback_idx = (self
            .seed
            .value()
            .wrapping_add(session.prompts_served_in_session)
            % (len as u64)) as usize;
        let fallback_idx = (0..len)
            .map(|offset| (base_fallback_idx + offset) % len)
            .find(|&idx| !excluded_lps.contains(catalog.prompts[idx].anchor_lp.as_str()))
            .unwrap_or(base_fallback_idx);
        Ok(PromptIndexSelection {
            idx: fallback_idx,
            reason: SelectionReason::Fallback,
            consolidation_reason: None,
            srs_update_eligible: true,
            stop_cue: false,
            next_tail_cursor: None,
        })
    }

    fn build_live_corpus_request(
        &self,
        snap: &CachedReplaySnapshot,
        anchor_lp: &str,
        required_formality: Option<RegisterFormality>,
        server_timestamp_ms: i64,
    ) -> LiveCorpusRequest {
        let known_lps = if self.is_pack_backed() {
            Self::compute_known_lps(snap)
        } else {
            BTreeSet::new()
        };
        self.build_live_corpus_request_with_known(
            snap,
            &known_lps,
            anchor_lp,
            required_formality,
            server_timestamp_ms,
        )
    }

    fn build_live_corpus_request_with_known(
        &self,
        snap: &CachedReplaySnapshot,
        committed_known_lps: &BTreeSet<String>,
        anchor_lp: &str,
        required_formality: Option<RegisterFormality>,
        server_timestamp_ms: i64,
    ) -> LiveCorpusRequest {
        let ingestor = snap.replayed_dual.dual.production();
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);

        let mut allowed_support = if self.is_pack_backed() {
            committed_known_lps.clone()
        } else {
            let mut allowed = self.catalog_anchors.clone();
            for lp_id in ingestor.records().keys() {
                allowed.insert(lp_id.clone());
            }
            allowed
        };
        for lp_id in &self.live_corpus_forbidden_lps {
            allowed_support.remove(lp_id);
        }
        allowed_support.remove(anchor_lp);

        let mut forbidden_untaught = self.live_corpus_forbidden_lps.clone();
        if self.is_pack_backed() {
            for anchor in &self.catalog_anchors {
                if anchor != anchor_lp && !allowed_support.contains(anchor) {
                    forbidden_untaught.insert(anchor.clone());
                }
            }
        }

        let mut optional_weighted_due = Vec::new();
        for (lp_id, rec) in ingestor.records() {
            if lp_id == anchor_lp || !allowed_support.contains(lp_id) {
                continue;
            }
            if now >= rec.raw_due_at && now >= rec.next_eligible_at {
                optional_weighted_due.push((lp_id.clone(), self.lp_base_utility(lp_id)));
            }
        }

        let co_target_lps = if self.live_corpus_co_targets {
            optional_weighted_due
                .iter()
                .take(MAX_LIVE_CORPUS_CO_TARGETS)
                .map(|(lp_id, _)| lp_id.clone())
                .collect()
        } else {
            BTreeSet::new()
        };

        LiveCorpusRequest {
            anchor_lp: anchor_lp.to_owned(),
            co_target_lps,
            optional_weighted_due,
            allowed_support,
            forbidden_untaught,
            required_formality,
            novelty_exposures: snap.novelty_exposures.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_corpus_wait_output(
        &self,
        session_id: &str,
        mode: SessionMode,
        edition_str: String,
        next_session_rev: u64,
        has_existing_session: bool,
        status: &'static str,
        action: &'static str,
        ticket_id: Option<String>,
        ticket_created: Option<bool>,
        ticket_demand: Option<u64>,
    ) -> EngineOutput {
        let out_events = if has_existing_session {
            vec![LearnerEventPayload::PreviewCommand {
                session_id: session_id.to_owned(),
                pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                action: action.to_owned(),
                argument: ticket_id.clone(),
            }]
        } else {
            vec![LearnerEventPayload::SessionStarted {
                session_id: session_id.to_owned(),
                content_edition: edition_str.clone(),
            }]
        };
        let pending_tickets = usize::from(ticket_id.is_some());
        let mut view = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "mode": mode,
            "content_edition": edition_str,
            "symbolic_fixture": self.is_all_symbolic(),
            "rubric_points": 0,
            "status": status,
            "pending_tickets": pending_tickets,
            "corpus_fallback_active": false,
            "corpus_ticket_id": ticket_id,
            "prompt": null,
        });
        if let Some(map) = view.as_object_mut() {
            if let Some(created) = ticket_created {
                map.insert("corpus_ticket_created".to_owned(), json!(created));
            }
            if let Some(demand) = ticket_demand {
                map.insert("corpus_ticket_demand".to_owned(), json!(demand));
            }
        }
        EngineOutput {
            content_edition: edition_str,
            events: out_events,
            view,
        }
    }

    fn next_pending_extra_lp(
        &self,
        snap: &CachedReplaySnapshot,
        current_anchor: &str,
    ) -> Option<String> {
        if self.live_corpus_extra_lps.is_empty() {
            return None;
        }
        let ingestor = snap.replayed_dual.dual.production();
        if !ingestor.records().contains_key(current_anchor) {
            return None;
        }
        self.live_corpus_extra_lps
            .iter()
            .find(|lp| {
                !self.live_corpus_forbidden_lps.contains(lp.as_str())
                    && !ingestor.records().contains_key(lp.as_str())
            })
            .cloned()
    }

    fn recompute_pack_deal_mode(
        &self,
        snap: &CachedReplaySnapshot,
        idx: usize,
        mode: SessionMode,
        server_timestamp_ms: i64,
    ) -> DealMode {
        let pedagogy = &snap.pedagogy;
        let target_lp = self.catalog().prompts[idx].anchor_lp.as_str();
        if !pedagogy.introduced_lps.contains(target_lp) || pedagogy.is_pending_reteach(target_lp) {
            return DealMode::Teach;
        }
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let ingestor = snap.replayed_dual.dual.production();
        let is_due = ingestor.record(target_lp).is_some_and(|rec| {
            let next_eligible = pedagogy
                .cooldown_ready_tick(target_lp)
                .map_or(rec.next_eligible_at, |cd| rec.next_eligible_at.max(cd));
            now >= rec.raw_due_at && now >= next_eligible
        }) || pedagogy
            .cooldown_ready_tick(target_lp)
            .is_some_and(|ready| ingestor.record(target_lp).is_none() && now >= ready);
        if is_due || mode == SessionMode::Review {
            DealMode::Review
        } else {
            DealMode::Practice
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_vocab_for_session_next(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        effective_mode: StudyActivityMode,
        vocab_sess: &VocabSessionState,
        last_vocab_dealt_ms_by_lp: &BTreeMap<String, i64>,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
    ) -> Result<VocabDealChoice<'_>, EngineError> {
        let no_excluded = BTreeSet::new();
        self.select_vocab_for_session_next_excluding(
            snap,
            mode,
            effective_mode,
            vocab_sess,
            last_vocab_dealt_ms_by_lp,
            server_timestamp_ms,
            precomputed_budget,
            &no_excluded,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_vocab_for_session_next_excluding(
        &self,
        snap: &CachedReplaySnapshot,
        mode: SessionMode,
        effective_mode: StudyActivityMode,
        vocab_sess: &VocabSessionState,
        last_vocab_dealt_ms_by_lp: &BTreeMap<String, i64>,
        server_timestamp_ms: i64,
        precomputed_budget: Option<&(DebtBudget, u32)>,
        excluded_lps: &BTreeSet<String>,
    ) -> Result<VocabDealChoice<'_>, EngineError> {
        if effective_mode == StudyActivityMode::SentenceProduction {
            return Ok(VocabDealChoice::Sentence(None));
        }

        let eligible = self.vocab_catalog.eligible_items();
        let raw_sentence_available = if self.is_pack_backed() {
            self.has_any_eligible_pack_sentence(snap)
        } else {
            !self.catalog().is_empty()
        };
        let mut computed_budget: Option<(DebtBudget, u32)> = precomputed_budget.copied();
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
        let replayed_dual = &snap.replayed_dual;
        let dual = &replayed_dual.dual;

        let mut ensure_budget = || -> (DebtBudget, u32) {
            if let Some(b) = computed_budget {
                return b;
            }
            let b = self.combined_debt_budget(
                snap,
                now,
                mode,
                snap.daily_new_boost_for_day(today),
                snap.daily_new_boost_floor_for_day(today),
            );
            let n = self.combined_new_introduced_today(snap, today);
            computed_budget = Some((b, n));
            (b, n)
        };

        let cached_pack_selection = if effective_mode == StudyActivityMode::MixedInterleaved
            && self.is_pack_backed()
            && raw_sentence_available
        {
            let budget = ensure_budget();
            self.select_next_pack_prompt_with_options(
                snap,
                mode,
                server_timestamp_ms,
                Some(&budget),
                excluded_lps,
                true,
            )?
        } else {
            None
        };
        let sentence_available =
            if effective_mode == StudyActivityMode::MixedInterleaved && self.is_pack_backed() {
                cached_pack_selection.is_some()
            } else {
                raw_sentence_available
            };
        let sentence_has_active_work = if effective_mode == StudyActivityMode::MixedInterleaved
            && self.is_pack_backed()
            && sentence_available
        {
            !matches!(
                cached_pack_selection,
                Some(ref sel) if sel.reason == SelectionReason::EarlyConsolidation
            )
        } else {
            sentence_available
        };
        if eligible.is_empty() {
            return Ok(
                if effective_mode == StudyActivityMode::VocabStandalone || !sentence_available {
                    VocabDealChoice::NoApprovedVocab
                } else {
                    VocabDealChoice::Sentence(cached_pack_selection)
                },
            );
        }

        if effective_mode == StudyActivityMode::MixedInterleaved
            && sentence_has_active_work
            && (vocab_sess.last_deal_was_vocab
                || vocab_sess.sentences_since_last_vocab
                    < self.interleave_config.min_sentences_between_vocab)
        {
            return Ok(VocabDealChoice::Sentence(cached_pack_selection));
        }

        let pedagogy = self.is_pack_backed().then_some(&snap.pedagogy);
        let len = eligible.len();
        let shift = (self.seed.value() % (len as u64)) as usize;

        let (combined_debt_budget, combined_new_introduced_today) = ensure_budget();
        let damping = self.selector_config.debt.evaluate(&combined_debt_budget);
        let intake_paused = damping.new_cap == 0 || damping.backlog_recovery;

        let is_introduced = |lp_id: &str| -> bool {
            dual.standalone_record(lp_id).is_some()
                || dual.production_record(lp_id).is_some()
                || pedagogy
                    .as_ref()
                    .is_some_and(|p| p.introduced_lps.contains(lp_id))
        };

        let require_introduced = intake_paused
            || (effective_mode == StudyActivityMode::MixedInterleaved && sentence_has_active_work);

        let mut specs_by_lp: BTreeMap<&str, Vec<(usize, &VocabItemSpec)>> = BTreeMap::new();
        for (idx, spec) in eligible.iter().copied().enumerate() {
            let lp_id = spec.lp_id.as_str();
            if excluded_lps.contains(lp_id) || (require_introduced && !is_introduced(lp_id)) {
                continue;
            }
            let rot_idx = (idx + len - shift) % len;
            specs_by_lp.entry(lp_id).or_default().push((rot_idx, spec));
        }

        if specs_by_lp.is_empty() {
            return Ok(
                if effective_mode == StudyActivityMode::VocabStandalone || !sentence_available {
                    VocabDealChoice::NoApprovedVocab
                } else {
                    VocabDealChoice::Sentence(cached_pack_selection)
                },
            );
        }

        let mut active_vocab_lps = Vec::new();
        let mut eligible_new_vocab_lps = Vec::new();
        let mut vocab_tie_ranks: BTreeMap<String, usize> = BTreeMap::new();
        let mut cadence_by_lp: BTreeMap<String, VocabCadenceMeta> = BTreeMap::new();
        let mut referenced_siblings: BTreeSet<String> = BTreeSet::new();
        let start_tick = snap.first_event_tick.unwrap_or(now);

        for (lp_id, group) in &specs_by_lp {
            let min_rot = group.iter().map(|(r, _)| *r).min().unwrap_or(0);
            vocab_tie_ranks.insert((*lp_id).to_owned(), min_rot);
            let last_turn = vocab_sess.last_vocab_turn_by_lp.get(*lp_id).copied();
            let last_touched_at = self.vocab_last_touched_tick(snap, last_vocab_dealt_ms_by_lp, lp_id);
            let confusable = self.vocab_confusable_guard(snap, lp_id);
            for sib in &confusable.sibling_lp_ids {
                referenced_siblings.insert(sib.clone());
            }
            cadence_by_lp.insert(
                (*lp_id).to_owned(),
                VocabCadenceMeta {
                    last_standalone_turn: last_turn,
                    last_touched_at,
                    confusable,
                },
            );

            if let Some(rec) = dual.standalone_record(lp_id) {
                let mut next_eligible_at = rec.next_eligible_at;
                if let Some(touched) = last_touched_at {
                    next_eligible_at = next_eligible_at
                        .max(touched.add_secs(self.selector_config.t_min_same_day_secs));
                }
                active_vocab_lps.push(ActiveLp {
                    lp_id: (*lp_id).to_owned(),
                    state: rec.state,
                    last_review_at: rec.last_review_at,
                    raw_due_at: rec.raw_due_at,
                    next_eligible_at,
                    utility: self.lp_base_utility(lp_id),
                });
            } else if !snap
                .placement
                .placed_items
                .get(*lp_id)
                .is_some_and(|pmeta| !pmeta.demoted)
            {
                let last_served = last_turn.unwrap_or(0);
                let utility = self.lp_base_utility(lp_id) / (1.0 + (last_served as f64));
                let is_tail = group
                    .iter()
                    .any(|(_, s)| s.is_tail || s.band == JlptBand::N1);
                let unlocked_at = if require_introduced {
                    pedagogy
                        .and_then(|p| p.first_introduced_ms_by_lp.get(*lp_id).copied())
                        .or_else(|| replayed_dual.prod_first_seen_ms.get(*lp_id).copied())
                        .map(ScheduleClockTick::from_millis_floor)
                        .unwrap_or(start_tick)
                } else {
                    start_tick
                };
                eligible_new_vocab_lps.push(CandidateNewLp {
                    lp_id: (*lp_id).to_owned(),
                    macro_kind: LpMacroKind::Vocabulary,
                    utility,
                    is_tail,
                    unlocked_at,
                });
            }
        }

        let mut sibling_states: BTreeMap<String, ConfusableSiblingState> = BTreeMap::new();
        for sib in &referenced_siblings {
            sibling_states.insert(
                sib.clone(),
                self.vocab_sibling_state(snap, last_vocab_dealt_ms_by_lp, sib),
            );
        }

        let pick_spec = |lp_id: &str| -> Option<&VocabItemSpec> {
            specs_by_lp.get(lp_id).and_then(|group| {
                group
                    .iter()
                    .min_by_key(|(rot_idx, spec)| {
                        (
                            vocab_sess
                                .last_vocab_turn_by_item
                                .get(spec.vocab_item_id.as_str())
                                .copied()
                                .unwrap_or(0),
                            *rot_idx,
                        )
                    })
                    .map(|(_, spec)| *spec)
            })
        };

        let is_pack = self.is_pack_backed();
        let not_confusable_blocked = |lp_id: &str| -> bool {
            cadence_by_lp.get(lp_id).is_none_or(|meta| {
                !is_blocked_by_confusable_spacing(
                    &self.interleave_config,
                    &meta.confusable,
                    &sibling_states,
                    now,
                )
            })
        };
        match effective_mode {
            StudyActivityMode::VocabStandalone => {
                let mut filtered_active: Vec<ActiveLp> = active_vocab_lps
                    .iter()
                    .filter(|lp| not_confusable_blocked(&lp.lp_id))
                    .cloned()
                    .collect();
                let mut filtered_new: Vec<CandidateNewLp> = eligible_new_vocab_lps
                    .iter()
                    .filter(|c| not_confusable_blocked(&c.lp_id))
                    .cloned()
                    .collect();
                if filtered_active.is_empty() && filtered_new.is_empty() {
                    filtered_active = active_vocab_lps;
                    filtered_new = eligible_new_vocab_lps;
                }
                if filtered_active.is_empty() && filtered_new.is_empty() {
                    let fallback_lp = specs_by_lp
                        .iter()
                        .filter(|(lp_id, _)| {
                            snap.placement
                                .placed_items
                                .get(**lp_id)
                                .is_some_and(|pmeta| !pmeta.demoted)
                        })
                        .min_by(|(lp_a, grp_a), (lp_b, grp_b)| {
                            let rot_a = grp_a.iter().map(|(r, _)| *r).min().unwrap_or(0);
                            let rot_b = grp_b.iter().map(|(r, _)| *r).min().unwrap_or(0);
                            vocab_sess
                                .last_vocab_turn_by_lp
                                .get(**lp_a)
                                .copied()
                                .unwrap_or(0)
                                .cmp(
                                    &vocab_sess
                                        .last_vocab_turn_by_lp
                                        .get(**lp_b)
                                        .copied()
                                        .unwrap_or(0),
                                )
                                .then_with(|| rot_a.cmp(&rot_b))
                                .then_with(|| lp_a.cmp(lp_b))
                        })
                        .map(|(lp_id, _)| *lp_id);
                    return Ok(fallback_lp.and_then(pick_spec).map_or(
                        VocabDealChoice::NoApprovedVocab,
                        |spec| VocabDealChoice::Vocab {
                            spec,
                            deal_mode: None,
                            optional_practice: true,
                            srs_update_eligible: false,
                            selection_reason: SelectionReason::EarlyConsolidation,
                            consolidation_reason: Some(ConsolidationReason::CooldownRefresh),
                            next_vocab_tail_cursor: None,
                        },
                    ));
                }
                let (result, next_vocab_cursor) =
                    select_vocab_action_with_tail_cursor_and_tie_ranks(
                        &self.scheduler,
                        &self.selector_config,
                        dual,
                        &VocabSelectionInput {
                            now,
                            approved_vocab_count: len,
                            active_vocab_lps: &filtered_active,
                            eligible_new_vocab_lps: &filtered_new,
                            combined_debt_budget,
                            combined_new_introduced_today,
                            suppress_recent_production: false,
                            contextual_tail_cursor: snap.tail_cursor,
                        },
                        snap.vocab_tail_cursor,
                        &vocab_tie_ranks,
                    )
                    .map_err(|_| {
                        EngineError::InvalidInput("vocab scheduler selection failed".to_owned())
                    })?;
                match result.action {
                    ScheduledAction::DueReview { lp_id, .. } => Ok(pick_spec(&lp_id).map_or(
                        VocabDealChoice::NoApprovedVocab,
                        |spec| VocabDealChoice::Vocab {
                            spec,
                            deal_mode: is_pack.then_some("review"),
                            optional_practice: false,
                            srs_update_eligible: true,
                            selection_reason: SelectionReason::DueReview,
                            consolidation_reason: None,
                            next_vocab_tail_cursor: None,
                        },
                    )),
                    ScheduledAction::IntroduceNew { lp_id, .. } => Ok(pick_spec(&lp_id).map_or(
                        VocabDealChoice::NoApprovedVocab,
                        |spec| VocabDealChoice::Vocab {
                            spec,
                            deal_mode: None,
                            optional_practice: false,
                            srs_update_eligible: true,
                            selection_reason: SelectionReason::IntroduceNew,
                            consolidation_reason: None,
                            next_vocab_tail_cursor: Some(next_vocab_cursor),
                        },
                    )),
                    ScheduledAction::EarlyConsolidation {
                        lp_id,
                        reason,
                        srs_update_eligible,
                        ..
                    } => {
                        let chosen_lp = if reason == ConsolidationReason::CooldownRefresh {
                            self.rotate_vocab_cooldown_refresh_lp(
                                &filtered_active,
                                vocab_sess,
                                now,
                                lp_id,
                            )
                        } else {
                            lp_id
                        };
                        Ok(
                            pick_spec(&chosen_lp).map_or(
                                VocabDealChoice::NoApprovedVocab,
                                |spec| VocabDealChoice::Vocab {
                                    spec,
                                    deal_mode: None,
                                    optional_practice: result.optional_practice,
                                    srs_update_eligible,
                                    selection_reason: SelectionReason::EarlyConsolidation,
                                    consolidation_reason: Some(reason),
                                    next_vocab_tail_cursor: None,
                                },
                            ),
                        )
                    }
                    ScheduledAction::DeploymentMisconfigured { .. } => {
                        Ok(VocabDealChoice::NoApprovedVocab)
                    }
                }
            }
            StudyActivityMode::MixedInterleaved => {
                let (decision, next_vocab_cursor) =
                    select_interleaved_vocab_action_with_tail_cursor_and_tie_ranks(
                        &self.scheduler,
                        &self.selector_config,
                        &self.interleave_config,
                        dual,
                        &InterleaveVocabInput {
                            selection: VocabSelectionInput {
                                now,
                                approved_vocab_count: len,
                                active_vocab_lps: &active_vocab_lps,
                                eligible_new_vocab_lps: &eligible_new_vocab_lps,
                                combined_debt_budget,
                                combined_new_introduced_today,
                                suppress_recent_production: true,
                                contextual_tail_cursor: snap.tail_cursor,
                            },
                            sentences_since_last_vocab: vocab_sess.sentences_since_last_vocab,
                            total_turns_in_session: vocab_sess.total_deals_in_session,
                            last_deal_was_vocab: vocab_sess.last_deal_was_vocab,
                            sentence_content_available: sentence_available,
                            sentence_has_active_work,
                            defer_early_consolidation_to_sentences: true,
                            cadence_by_lp: &cadence_by_lp,
                            sibling_states: &sibling_states,
                        },
                        snap.vocab_tail_cursor,
                        &vocab_tie_ranks,
                    )
                    .map_err(|_| {
                        EngineError::InvalidInput("vocab interleave selection failed".to_owned())
                    })?;
                if !decision.deal_vocab {
                    return Ok(if sentence_available {
                        VocabDealChoice::Sentence(cached_pack_selection)
                    } else {
                        VocabDealChoice::NoApprovedVocab
                    });
                }
                let fallback_choice = if sentence_available {
                    VocabDealChoice::Sentence(cached_pack_selection)
                } else {
                    VocabDealChoice::NoApprovedVocab
                };
                let Some(sel) = decision.selection else {
                    return Ok(fallback_choice);
                };
                if matches!(sel.action, ScheduledAction::EarlyConsolidation { .. })
                    && sentence_available
                {
                    return Ok(fallback_choice);
                }
                match sel.action {
                    ScheduledAction::DueReview { lp_id, .. } => {
                        Ok(pick_spec(&lp_id).map_or(fallback_choice, |spec| {
                            VocabDealChoice::Vocab {
                                spec,
                                deal_mode: is_pack.then_some("review"),
                                optional_practice: false,
                                srs_update_eligible: true,
                                selection_reason: SelectionReason::DueReview,
                                consolidation_reason: None,
                                next_vocab_tail_cursor: None,
                            }
                        }))
                    }
                    ScheduledAction::IntroduceNew { lp_id, .. } => {
                        Ok(pick_spec(&lp_id).map_or(fallback_choice, |spec| {
                            VocabDealChoice::Vocab {
                                spec,
                                deal_mode: None,
                                optional_practice: false,
                                srs_update_eligible: true,
                                selection_reason: SelectionReason::IntroduceNew,
                                consolidation_reason: None,
                                next_vocab_tail_cursor: Some(next_vocab_cursor),
                            }
                        }))
                    }
                    ScheduledAction::EarlyConsolidation {
                        lp_id,
                        reason,
                        srs_update_eligible,
                        ..
                    } => {
                        let chosen_lp = if reason == ConsolidationReason::CooldownRefresh {
                            let filtered: Vec<ActiveLp> = active_vocab_lps
                                .iter()
                                .filter(|lp| not_confusable_blocked(&lp.lp_id))
                                .cloned()
                                .collect();
                            let pool = if filtered.is_empty() {
                                &active_vocab_lps
                            } else {
                                &filtered
                            };
                            self.rotate_vocab_cooldown_refresh_lp(pool, vocab_sess, now, lp_id)
                        } else {
                            lp_id
                        };
                        Ok(pick_spec(&chosen_lp).map_or(fallback_choice, |spec| {
                            VocabDealChoice::Vocab {
                                spec,
                                deal_mode: None,
                                optional_practice: sel.optional_practice,
                                srs_update_eligible,
                                selection_reason: SelectionReason::EarlyConsolidation,
                                consolidation_reason: Some(reason),
                                next_vocab_tail_cursor: None,
                            }
                        }))
                    }
                    ScheduledAction::DeploymentMisconfigured { .. } => Ok(fallback_choice),
                }
            }
            StudyActivityMode::SentenceProduction => Ok(VocabDealChoice::Sentence(None)),
        }
    }

    fn rotate_vocab_cooldown_refresh_lp(
        &self,
        active_lps: &[ActiveLp],
        vocab_sess: &VocabSessionState,
        now: ScheduleClockTick,
        fallback_lp: String,
    ) -> String {
        active_lps
            .iter()
            .filter(|lp| {
                now.elapsed_secs_since(lp.last_review_at) < self.selector_config.t_min_same_day_secs
            })
            .min_by(|a, b| {
                vocab_sess
                    .last_vocab_turn_by_lp
                    .get(&a.lp_id)
                    .copied()
                    .unwrap_or(0)
                    .cmp(
                        &vocab_sess
                            .last_vocab_turn_by_lp
                            .get(&b.lp_id)
                            .copied()
                            .unwrap_or(0),
                    )
                    .then_with(|| a.last_review_at.cmp(&b.last_review_at))
                    .then_with(|| a.lp_id.cmp(&b.lp_id))
            })
            .map_or(fallback_lp, |lp| lp.lp_id.clone())
    }

    fn require_event_history(
        projection: &ProfileProjection,
        events: &[StoredEvent],
    ) -> Result<(), EngineError> {
        if projection.last_event_seq > 0 && events.is_empty() {
            return Err(EngineError::InvalidInput(
                "CoreSessionEngine requires event history; dispatch via RpcDispatcher".to_owned(),
            ));
        }
        Ok(())
    }

    fn placement_preview_event(
        &self,
        session_id: &str,
        action: &str,
        payload: &impl Serialize,
    ) -> LearnerEventPayload {
        LearnerEventPayload::PreviewCommand {
            session_id: session_id.to_owned(),
            pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
            action: action.to_owned(),
            argument: serde_json::to_string(payload).ok(),
        }
    }

    fn placement_seed_salt(&self, session_id: &str, completed_runs: u32) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ self.seed.value();
        for b in session_id.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^ (u64::from(completed_runs).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    fn build_placement_prompt_json(
        &self,
        turn_id: &str,
        prompt_or_vocab_id: &str,
        is_vocab_standalone: bool,
        active_turn: Option<&ActiveTurn>,
    ) -> Result<Value, EngineError> {
        if is_vocab_standalone {
            let vid = VocabItemId::new(prompt_or_vocab_id).map_err(|_| {
                EngineError::InvalidInput("invalid placement vocab_item_id".to_owned())
            })?;
            let spec = self.vocab_catalog.find(&vid).ok_or_else(|| {
                EngineError::InvalidInput("placement vocab item unavailable".to_owned())
            })?;
            let mut obj = build_pre_close_vocab_prompt_json(turn_id, spec, 0, &[]);
            if let Some(map) = obj.as_object_mut() {
                map.insert("deal_mode".to_owned(), json!(DealMode::Placement));
                map.insert("reteach".to_owned(), json!(false));
                map.insert("stage".to_owned(), json!("placement"));
                map.insert("scaffolded".to_owned(), json!(false));
            }
            return Ok(obj);
        }

        let spec = self.prompt_spec(prompt_or_vocab_id).ok_or_else(|| {
            EngineError::InvalidInput("placement prompt unavailable in catalog".to_owned())
        })?;
        let required_register = self.required_register_str(prompt_or_vocab_id);
        let (placed_fragments, more_needed, collapsed_partial, locked_register) =
            if let Some(turn) = active_turn {
                let lv = turn.session.learner_view();
                let ready = turn.ready_to_submit();
                (
                    lv.placed_fragments,
                    !ready,
                    lv.collapsed_partial,
                    turn.locked_register().map(ToOwned::to_owned),
                )
            } else {
                let more = !spec.slots.is_empty();
                let partial = if more { "___" } else { "" };
                (Vec::new(), more, partial.to_owned(), None)
            };

        let mut obj = if let Some(meta) = self.pack_meta.get(prompt_or_vocab_id) {
            let mut o = json!({
                "turn_id": turn_id,
                "cue_code": meta.prompt,
                "prompt": meta.prompt,
                "activity_channel": EvidenceChannel::SentenceProduction,
                "status": if more_needed { "in_progress" } else { "ready_to_submit" },
                "deal_mode": DealMode::Placement,
                "reteach": false,
                "stage": "placement",
                "scaffolded": false,
                "placed_fragments": placed_fragments,
                "collapsed_partial": collapsed_partial,
                "more_needed": more_needed,
                "ready_to_submit": !more_needed,
                "hints_used": 0,
                "band": spec.band,
                "fixture_kind": spec.fixture_kind,
                "rubric_points_eligible": false,
            });
            if !meta.slot_ruby.is_empty()
                && let Some(map) = o.as_object_mut()
            {
                map.insert(
                    "placed_fragments_ruby".to_owned(),
                    json!(build_placed_fragments_ruby(
                        &meta.slot_ruby,
                        &placed_fragments
                    )),
                );
            }
            attach_register_fields(&mut o, required_register, locked_register.as_deref());
            o
        } else {
            let mut o = build_pre_close_prompt_json(
                turn_id,
                spec,
                &placed_fragments,
                more_needed,
                &collapsed_partial,
                0,
                required_register,
                locked_register.as_deref(),
                None,
            );
            if let Some(map) = o.as_object_mut() {
                map.insert("deal_mode".to_owned(), json!(DealMode::Placement));
                map.insert("reteach".to_owned(), json!(false));
                map.insert("stage".to_owned(), json!("placement"));
                map.insert("scaffolded".to_owned(), json!(false));
            }
            o
        };
        if let Some(map) = obj.as_object_mut() {
            map.remove("support");
            map.remove("teaching");
            map.remove("hint_cues");
            map.remove("hint_cues_ruby");
        }
        Ok(obj)
    }

    fn build_placement_status_json(
        run: Option<&PlacementRunState>,
        completed: Option<&PlacementCompletedPayload>,
    ) -> Value {
        if let Some(comp) = completed {
            return json!({
                "active": false,
                "completed": true,
                "reason": comp.reason,
                "turns_spent": comp.turns_spent,
                "grammar_lo": comp.grammar_lo,
                "vocab_lo": comp.vocab_lo,
                "placed_count": comp.items.len(),
            });
        }
        if let Some(r) = run {
            return json!({
                "active": true,
                "completed": false,
                "track": r.track.as_str(),
                "turns_spent": r.turns_spent,
                "max_turns": r.max_turns,
            });
        }
        json!({
            "active": false,
            "completed": false,
        })
    }

    fn finalize_placement_turn(
        &self,
        run: &mut PlacementRunState,
        deal: &ActivePlacementDeal,
        outcome: PlacementEvidenceKind,
        session_id: &str,
        out_events: &mut Vec<LearnerEventPayload>,
    ) -> Option<PlacementCompletedPayload> {
        let rec_payload = PlacementTurnRecordedPayload {
            turn_id: deal.turn_id.clone(),
            track: deal.track,
            pos: deal.pos,
            lp_id: deal.lp_id.clone(),
            prompt_or_vocab_id: deal.prompt_or_vocab_id.clone(),
            is_vocab_standalone: deal.is_vocab_standalone,
            is_spot_check: deal.is_spot_check,
            outcome,
        };
        out_events.push(self.placement_preview_event(
            session_id,
            PLACEMENT_ACTION_TURN_RECORDED,
            &rec_payload,
        ));
        run.apply_turn_outcome(&self.placement_curriculum, &rec_payload);
        if run.is_finished() {
            let reason = run.completion_reason();
            let comp = run.build_completed_payload(&self.placement_curriculum, reason);
            out_events.push(self.placement_preview_event(
                session_id,
                PLACEMENT_ACTION_COMPLETED,
                &comp,
            ));
            Some(comp)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_placement_next(
        &self,
        projection: &ProfileProjection,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        let edition_str = self.content_edition().to_owned();
        let mut run = snap
            .placement
            .active_run_by_session
            .get(session_id)
            .cloned()
            .ok_or_else(|| EngineError::InvalidInput("no active placement session".to_owned()))?;
        if run.active_deal.is_some() {
            return Err(EngineError::InvalidInput(
                "complete or give up the active placement prompt first".to_owned(),
            ));
        }
        let mut out_events = Vec::new();
        if !projection.sessions.contains_key(session_id) {
            out_events.push(LearnerEventPayload::SessionStarted {
                session_id: session_id.to_owned(),
                content_edition: edition_str.clone(),
            });
        }
        if let Some(deal) = run.next_probe_spec(&self.placement_curriculum, &self.vocab_catalog) {
            out_events.push(self.placement_preview_event(session_id, PLACEMENT_ACTION_DEAL, &deal));
            run.apply_deal(&deal, server_timestamp_ms);
            let prompt_obj = self.build_placement_prompt_json(
                &deal.turn_id,
                &deal.prompt_or_vocab_id,
                deal.is_vocab_standalone,
                None,
            )?;
            let mut pacing = self.build_pacing_json_for_session(
                snap,
                Some(session_id),
                SessionMode::Practice,
                false,
                None,
                server_timestamp_ms,
            );
            if let Some(map) = pacing.as_object_mut() {
                map.insert("placement_active".to_owned(), json!(true));
                map.insert("placement_offer".to_owned(), json!(false));
            }
            let mut view = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "mode": SessionMode::Practice,
                "deal_mode": DealMode::Placement,
                "reteach": false,
                "stage": "placement",
                "activity_channel": if deal.is_vocab_standalone {
                    EvidenceChannel::VocabStandalone
                } else {
                    EvidenceChannel::SentenceProduction
                },
                "content_edition": edition_str,
                "score": snap.total_score,
                "pacing": pacing,
                "placement": Self::build_placement_status_json(Some(&run), None),
                "symbolic_fixture": self.is_all_symbolic(),
                "rubric_points": 0,
                "prompt": prompt_obj,
            });
            Self::attach_level_fields(
                &mut view,
                &self.compute_level_breakdown_for_snapshot(snap).progress,
            );
            Ok(EngineOutput {
                content_edition: edition_str,
                events: out_events,
                view,
            })
        } else {
            let reason = run.completion_reason();
            let comp = run.build_completed_payload(&self.placement_curriculum, reason);
            out_events.push(self.placement_preview_event(
                session_id,
                PLACEMENT_ACTION_COMPLETED,
                &comp,
            ));
            let mut pacing = self.build_pacing_json_for_session(
                snap,
                Some(session_id),
                SessionMode::Practice,
                false,
                None,
                server_timestamp_ms,
            );
            if let Some(map) = pacing.as_object_mut() {
                map.insert("placement_active".to_owned(), json!(false));
                map.insert("placement_offer".to_owned(), json!(false));
            }
            let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
            let after_level =
                self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
            let mut view = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "mode": SessionMode::Practice,
                "deal_mode": DealMode::Placement,
                "stage": "placement",
                "status": "placement_completed",
                "content_edition": edition_str,
                "score": snap.total_score,
                "pacing": pacing,
                "placement": Self::build_placement_status_json(None, Some(&comp)),
                "symbolic_fixture": self.is_all_symbolic(),
                "rubric_points": 0,
                "prompt": null,
            });
            Self::attach_level_transition_fields(&mut view, &before_level, &after_level, true);
            Ok(EngineOutput {
                content_edition: edition_str,
                events: out_events,
                view,
            })
        }
    }

    fn handle_placement_attempt_input(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        raw_input: &str,
        submit_mode: bool,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        let edition_str = self.content_edition().to_owned();
        let mut run = snap
            .placement
            .active_run_by_session
            .get(session_id)
            .cloned()
            .ok_or_else(|| EngineError::NoActivePrompt {
                session_id: session_id.to_owned(),
            })?;
        let deal = run
            .active_deal
            .clone()
            .ok_or_else(|| EngineError::NoActivePrompt {
                session_id: session_id.to_owned(),
            })?;

        if deal.is_vocab_standalone {
            let vid = VocabItemId::new(&deal.prompt_or_vocab_id).map_err(|_| {
                EngineError::InvalidInput("invalid placement vocab_item_id".to_owned())
            })?;
            let spec = self.vocab_catalog.find(&vid).ok_or_else(|| {
                EngineError::InvalidInput("placement vocab item unavailable".to_owned())
            })?;
            let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
            let trimmed = raw_input.trim();
            let candidate = if !is_symbolic && let Some(conv) = self.input_converter {
                conv(trimmed)
            } else {
                trimmed.to_owned()
            };
            if candidate.is_empty() {
                let ev = self.placement_preview_event(
                    session_id,
                    PLACEMENT_ACTION_INPUT,
                    &PlacementInputPayload {
                        turn_id: deal.turn_id.clone(),
                        had_error: false,
                        input: None,
                    },
                );
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": deal.turn_id,
                    "deal_mode": DealMode::Placement,
                    "activity_channel": EvidenceChannel::VocabStandalone,
                    "accepted": false,
                    "completed": false,
                    "status": "in_progress",
                    "feedback_code": "NOOP_EMPTY_INPUT",
                    "placed_fragments": [],
                    "collapsed_partial": "___",
                    "more_needed": true,
                    "ready_to_submit": false,
                    "score_delta": 0,
                    "score": snap.total_score,
                    "reteach": false,
                    "placement": Self::build_placement_status_json(Some(&run), None),
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                if submit_mode {
                    let cur = self.compute_level_breakdown_for_snapshot(snap).progress;
                    Self::attach_level_transition_fields(&mut view, &cur, &cur, false);
                }
                return Ok(EngineOutput {
                    content_edition: edition_str,
                    events: vec![ev],
                    view,
                });
            }
            if !is_symbolic
                && self.input_converter.is_some()
                && candidate.chars().any(|c| c.is_ascii_alphabetic())
            {
                let ev = self.placement_preview_event(
                    session_id,
                    PLACEMENT_ACTION_INPUT,
                    &PlacementInputPayload {
                        turn_id: deal.turn_id.clone(),
                        had_error: false,
                        input: None,
                    },
                );
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": deal.turn_id,
                    "deal_mode": DealMode::Placement,
                    "reteach": false,
                    "activity_channel": EvidenceChannel::VocabStandalone,
                    "accepted": false,
                    "completed": false,
                    "status": "in_progress",
                    "feedback_code": "unfinished",
                    "typed": candidate,
                    "placed_fragments": [],
                    "collapsed_partial": "___",
                    "more_needed": true,
                    "ready_to_submit": false,
                    "score_delta": 0,
                    "score": snap.total_score,
                    "placement": Self::build_placement_status_json(Some(&run), None),
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                if submit_mode {
                    let cur = self.compute_level_breakdown_for_snapshot(snap).progress;
                    Self::attach_level_transition_fields(&mut view, &cur, &cur, false);
                }
                return Ok(EngineOutput {
                    content_edition: edition_str,
                    events: vec![ev],
                    view,
                });
            }
            let outcome_kind = match grade_vocab_input(spec, &candidate) {
                VocabGradeOutcome::Matched => {
                    if deal.had_error {
                        PlacementEvidenceKind::PlacementDirectMiss
                    } else {
                        PlacementEvidenceKind::PlacementVocabPass
                    }
                }
                _ => PlacementEvidenceKind::PlacementDirectMiss,
            };
            let clean_pass = outcome_kind == PlacementEvidenceKind::PlacementVocabPass;
            let mut out_events = Vec::new();
            let comp = self.finalize_placement_turn(
                &mut run,
                &deal,
                outcome_kind,
                session_id,
                &mut out_events,
            );
            let mut pacing = self.build_pacing_json_for_session(
                snap,
                Some(session_id),
                SessionMode::Practice,
                false,
                None,
                server_timestamp_ms,
            );
            if let Some(map) = pacing.as_object_mut() {
                map.insert("placement_active".to_owned(), json!(comp.is_none()));
                map.insert("placement_offer".to_owned(), json!(false));
            }
            let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
            let after_level =
                self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
            let mut view = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "turn_id": deal.turn_id,
                "deal_mode": DealMode::Placement,
                "reteach": false,
                "activity_channel": EvidenceChannel::VocabStandalone,
                "accepted": clean_pass,
                "completed": true,
                "status": "completed",
                "feedback_code": if clean_pass { "VOCAB_RECALL_CORRECT" } else { "VOCAB_RECALL_ERROR" },
                "canonical_display": spec.canonical_display,
                "placed_fragments": if clean_pass { vec![spec.canonical_display.clone()] } else { Vec::new() },
                "collapsed_partial": if clean_pass { spec.canonical_display.clone() } else { String::new() },
                "more_needed": false,
                "one_shot_complete": clean_pass,
                "score_delta": 0,
                "score": snap.total_score,
                "pacing": pacing,
                "placement": Self::build_placement_status_json(
                    comp.is_none().then_some(&run),
                    comp.as_ref(),
                ),
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            Self::attach_level_transition_fields(
                &mut view,
                &before_level,
                &after_level,
                comp.is_some(),
            );
            if let Some(map) = view.as_object_mut() {
                map.insert("turn_reward".to_owned(), Value::Null);
            }
            return Ok(EngineOutput {
                content_edition: edition_str,
                events: out_events,
                view,
            });
        }

        let mut active = snap
            .placement_sentence_turns_by_session
            .get(session_id)
            .cloned()
            .ok_or_else(|| EngineError::NoActivePrompt {
                session_id: session_id.to_owned(),
            })?;
        let spec = self.prompt_spec(&active.prompt_id).ok_or_else(|| {
            EngineError::InvalidInput("placement prompt unavailable in catalog".to_owned())
        })?;
        let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
        let is_pack = self.pack_meta.contains_key(&active.prompt_id);
        let required_register = self.required_register_str(&active.prompt_id);

        let mut out_events = Vec::new();
        let mut had_error = deal.had_error;
        let mut typed_echo = None;
        let mut reg_mismatch = None;
        let (accepted, duplicate_noop, feedback_code) = if active.ready_to_submit() {
            (true, false, "ATTEMPT_COMPLETED")
        } else if raw_input.trim().is_empty() {
            out_events.push(self.placement_preview_event(
                session_id,
                PLACEMENT_ACTION_INPUT,
                &PlacementInputPayload {
                    turn_id: deal.turn_id.clone(),
                    had_error: false,
                    input: None,
                },
            ));
            (false, false, "INCOMPLETE_ATTEMPT")
        } else if !is_pack && is_symbolic_lone_fragment(raw_input) {
            had_error = true;
            out_events.push(self.placement_preview_event(
                session_id,
                PLACEMENT_ACTION_INPUT,
                &PlacementInputPayload {
                    turn_id: deal.turn_id.clone(),
                    had_error: true,
                    input: None,
                },
            ));
            (false, false, "REJECT_LONE_FRAGMENT")
        } else {
            match self.convert_pack_input(is_pack, raw_input) {
                ConvertedInput::Unfinished { text } => {
                    typed_echo = Some(text);
                    out_events.push(self.placement_preview_event(
                        session_id,
                        PLACEMENT_ACTION_INPUT,
                        &PlacementInputPayload {
                            turn_id: deal.turn_id.clone(),
                            had_error: false,
                            input: None,
                        },
                    ));
                    (false, false, "unfinished")
                }
                ConvertedInput::Ready {
                    text: normalized_input,
                    converted_from_romaji,
                } => {
                    let before = active.session.damped_srs_evidence();
                    let turn = active.session.submit(&normalized_input);
                    let after = active.session.damped_srs_evidence();
                    let delta = evidence_delta(&before, &after);
                    let (acc, dup) = match &turn.outcome {
                        TurnOutcome::Filled { .. } => (true, false),
                        TurnOutcome::AlreadyFilledNoOp { .. }
                        | TurnOutcome::SessionAlreadyFinalized { .. } => (false, true),
                        _ => (false, false),
                    };
                    let step_err = (!acc && !dup)
                        || delta
                            .iter()
                            .any(|e| e.kind == StoreEvidenceKind::UnaidedError);
                    had_error |= step_err;
                    if !acc {
                        reg_mismatch = outcome_register_mismatch(&turn.outcome);
                        if converted_from_romaji {
                            typed_echo = Some(normalized_input.clone());
                        }
                    }
                    out_events.push(self.placement_preview_event(
                        session_id,
                        PLACEMENT_ACTION_INPUT,
                        &PlacementInputPayload {
                            turn_id: deal.turn_id.clone(),
                            had_error: step_err,
                            input: Some(normalized_input),
                        },
                    ));
                    let code = if active.ready_to_submit() {
                        "ATTEMPT_COMPLETED"
                    } else {
                        outcome_feedback_code(&turn.outcome)
                    };
                    (acc, dup, code)
                }
            }
        };

        let ready = active.ready_to_submit();
        let completed = submit_mode && (ready || (had_error && !raw_input.trim().is_empty()));
        let lv = active.session.learner_view();
        if completed {
            let metrics = active.session.metrics();
            let evidence = active.session.damped_srs_evidence();
            let has_err_ev = evidence
                .values()
                .any(|k| *k == GradeEvidenceKind::UnaidedError);
            let target_lp = GradeLpId::new(deal.lp_id.clone());
            let target_probed = active
                .session
                .lattice()
                .all_target_lps()
                .contains(&target_lp);
            let target_credited = !target_probed
                || evidence.get(&target_lp) == Some(&GradeEvidenceKind::UnaidedCorrect);
            let clean_pass = ready
                && !had_error
                && !has_err_ev
                && metrics.one_shot_complete
                && active.hints_used == 0
                && target_credited;
            let off_target_inconclusive = ready
                && !had_error
                && !has_err_ev
                && metrics.one_shot_complete
                && active.hints_used == 0
                && !target_credited;
            let outcome_kind = if clean_pass {
                PlacementEvidenceKind::PlacementDirectPass
            } else if off_target_inconclusive {
                PlacementEvidenceKind::PlacementAbstain
            } else {
                PlacementEvidenceKind::PlacementDirectMiss
            };
            let comp = self.finalize_placement_turn(
                &mut run,
                &deal,
                outcome_kind,
                session_id,
                &mut out_events,
            );
            let mut pacing = self.build_pacing_json_for_session(
                snap,
                Some(session_id),
                SessionMode::Practice,
                false,
                None,
                server_timestamp_ms,
            );
            if let Some(map) = pacing.as_object_mut() {
                map.insert("placement_active".to_owned(), json!(comp.is_none()));
                map.insert("placement_offer".to_owned(), json!(false));
            }
            let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
            let after_level =
                self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
            let pack_meta = self.pack_meta.get(&active.prompt_id);
            let accepted_done = clean_pass || off_target_inconclusive;
            let final_feedback_code = if accepted_done {
                "ATTEMPT_COMPLETED"
            } else if feedback_code == "ATTEMPT_COMPLETED" {
                if had_error || has_err_ev {
                    "ATTEMPT_FAILED"
                } else {
                    "ATTEMPT_NOT_ONE_SHOT"
                }
            } else {
                feedback_code
            };
            let mut v = json!({
                "session_id": session_id,
                "session_rev": next_session_rev,
                "turn_id": active.turn_id,
                "prompt_id": active.prompt_id,
                "deal_mode": DealMode::Placement,
                "reteach": false,
                "accepted": accepted_done,
                "completed": true,
                "status": "completed",
                "feedback_code": final_feedback_code,
                "placed_fragments": lv.placed_fragments,
                "collapsed_partial": lv.collapsed_partial,
                "more_needed": false,
                "one_shot_complete": clean_pass,
                "score_delta": 0,
                "score": snap.total_score,
                "pacing": pacing,
                "placement": Self::build_placement_status_json(
                    comp.is_none().then_some(&run),
                    comp.as_ref(),
                ),
                "symbolic_fixture": is_symbolic,
                "rubric_points": 0,
            });
            let completion_display = if accepted_done
                && !is_symbolic
                && let Some(meta) = pack_meta
            {
                let (ans_ruby, ans_glosses) = self.build_completion_answer_ruby_and_glosses(
                    meta,
                    &active.session,
                    &lv.placed_fragments,
                );
                let completed_text = (!ans_ruby.is_empty()).then(|| {
                    Self::render_completed_sentence_from_ruby(
                        meta,
                        &active.session,
                        &lv.placed_fragments,
                        &ans_ruby,
                    )
                });
                Some((completed_text, ans_ruby, ans_glosses))
            } else {
                None
            };
            if accepted_done
                && let Some(completed_sentence) = completion_display
                    .as_ref()
                    .and_then(|(text, _, _)| text.clone())
                    .or_else(|| {
                        lv.completed_sentence.or_else(|| {
                            let partial = active.session.render_partial_display();
                            (!partial.trim().is_empty()).then_some(partial)
                        })
                    })
                    .filter(|s| !s.trim().is_empty())
                && let Some(map) = v.as_object_mut()
            {
                map.insert("completed_sentence".to_owned(), json!(completed_sentence));
            }
            Self::attach_level_transition_fields(
                &mut v,
                &before_level,
                &after_level,
                comp.is_some(),
            );
            if let Some(map) = v.as_object_mut() {
                map.insert("turn_reward".to_owned(), Value::Null);
            }
            if let Some(meta) = pack_meta
                && let Some(map) = v.as_object_mut()
            {
                if !accepted_done {
                    map.insert("accepted_answer".to_owned(), json!(meta.answer));
                }
                if !meta.slot_ruby.is_empty() {
                    map.insert(
                        "placed_fragments_ruby".to_owned(),
                        json!(build_placed_fragments_ruby(
                            &meta.slot_ruby,
                            &lv.placed_fragments
                        )),
                    );
                }
                if let Some((_, ans_ruby, ans_glosses)) = completion_display {
                    if !ans_ruby.is_empty() {
                        map.insert("answer_ruby".to_owned(), json!(ans_ruby));
                    }
                    if !ans_glosses.is_empty() {
                        map.insert("answer_glosses".to_owned(), json!(ans_glosses));
                    }
                } else if accepted_done {
                    let (ans_ruby, ans_glosses) = self.build_completion_answer_ruby_and_glosses(
                        meta,
                        &active.session,
                        &lv.placed_fragments,
                    );
                    if !ans_ruby.is_empty() {
                        map.insert("answer_ruby".to_owned(), json!(ans_ruby));
                    }
                    if !ans_glosses.is_empty() {
                        map.insert("answer_glosses".to_owned(), json!(ans_glosses));
                    }
                } else {
                    if !meta.answer_ruby.is_empty() {
                        map.insert("answer_ruby".to_owned(), json!(meta.answer_ruby));
                    }
                    if !meta.answer_glosses.is_empty() {
                        map.insert("answer_glosses".to_owned(), json!(meta.answer_glosses));
                    }
                }
            }
            return Ok(EngineOutput {
                content_edition: edition_str,
                events: out_events,
                view: v,
            });
        }

        let mut v = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "turn_id": active.turn_id,
            "deal_mode": DealMode::Placement,
            "reteach": false,
            "stage": "placement",
            "scaffolded": false,
            "accepted": accepted,
            "duplicate_noop": duplicate_noop,
            "completed": false,
            "status": if ready { "ready_to_submit" } else { "in_progress" },
            "feedback_code": feedback_code,
            "placed_fragments": lv.placed_fragments,
            "collapsed_partial": lv.collapsed_partial,
            "more_needed": !ready,
            "ready_to_submit": ready,
            "score_delta": 0,
            "score": snap.total_score,
            "placement": Self::build_placement_status_json(Some(&run), None),
            "symbolic_fixture": is_symbolic,
            "rubric_points": 0,
        });
        if submit_mode {
            let cur = self.compute_level_breakdown_for_snapshot(snap).progress;
            Self::attach_level_transition_fields(&mut v, &cur, &cur, false);
        }
        attach_register_fields(&mut v, required_register, active.locked_register());
        attach_register_mismatch(&mut v, reg_mismatch.as_ref());
        if let Some(meta) = self.pack_meta.get(&active.prompt_id)
            && !meta.slot_ruby.is_empty()
            && let Some(map) = v.as_object_mut()
        {
            map.insert(
                "placed_fragments_ruby".to_owned(),
                json!(build_placed_fragments_ruby(
                    &meta.slot_ruby,
                    &lv.placed_fragments
                )),
            );
        }
        if let Some(typed) = typed_echo
            && let Some(map) = v.as_object_mut()
        {
            map.insert("typed".to_owned(), json!(typed));
        }
        Ok(EngineOutput {
            content_edition: edition_str,
            events: out_events,
            view: v,
        })
    }

    fn handle_placement_give_up(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        let edition_str = self.content_edition().to_owned();
        let mut run = snap
            .placement
            .active_run_by_session
            .get(session_id)
            .cloned()
            .ok_or_else(|| EngineError::NoActivePrompt {
                session_id: session_id.to_owned(),
            })?;
        let deal = run
            .active_deal
            .clone()
            .ok_or_else(|| EngineError::NoActivePrompt {
                session_id: session_id.to_owned(),
            })?;

        let mut out_events = Vec::new();
        let comp = self.finalize_placement_turn(
            &mut run,
            &deal,
            PlacementEvidenceKind::PlacementDirectMiss,
            session_id,
            &mut out_events,
        );
        let mut pacing = self.build_pacing_json_for_session(
            snap,
            Some(session_id),
            SessionMode::Practice,
            false,
            None,
            server_timestamp_ms,
        );
        if let Some(map) = pacing.as_object_mut() {
            map.insert("placement_active".to_owned(), json!(comp.is_none()));
            map.insert("placement_offer".to_owned(), json!(false));
        }

        let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
        let after_level =
            self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);

        let mut view = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "turn_id": deal.turn_id,
            "prompt_id": deal.prompt_or_vocab_id,
            "deal_mode": DealMode::Placement,
            "reteach": false,
            "given_up": true,
            "status": "given_up",
            "feedback_code": "ATTEMPT_GIVEN_UP",
            "score_delta": 0,
            "score": snap.total_score,
            "pacing": pacing,
            "placement": Self::build_placement_status_json(
                comp.is_none().then_some(&run),
                comp.as_ref(),
            ),
            "symbolic_fixture": self.is_all_symbolic(),
            "rubric_points": 0,
        });
        if comp.is_some() {
            Self::attach_level_transition_fields(&mut view, &before_level, &after_level, true);
        } else {
            Self::attach_level_fields(&mut view, &after_level);
        }
        if let Some(map) = view.as_object_mut() {
            map.insert("turn_reward".to_owned(), Value::Null);
        }
        if deal.is_vocab_standalone {
            if let Ok(vid) = VocabItemId::new(&deal.prompt_or_vocab_id)
                && let Some(spec) = self.vocab_catalog.find(&vid)
                && let Some(map) = view.as_object_mut()
            {
                map.insert("accepted_answer".to_owned(), json!(spec.canonical_display));
            }
        } else if let Some(meta) = self.pack_meta.get(&deal.prompt_or_vocab_id)
            && let Some(map) = view.as_object_mut()
        {
            map.insert("accepted_answer".to_owned(), json!(meta.answer));
            if !meta.answer_ruby.is_empty() {
                map.insert("answer_ruby".to_owned(), json!(meta.answer_ruby));
            }
            if !meta.answer_glosses.is_empty() {
                map.insert("answer_glosses".to_owned(), json!(meta.answer_glosses));
            }
        }
        Ok(EngineOutput {
            content_edition: edition_str,
            events: out_events,
            view,
        })
    }

    fn evaluate_inner(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        Self::require_event_history(projection, events)?;
        let snap = self.replay_snapshot(events);
        self.evaluate_inner_with_snapshot(
            projection,
            &snap,
            request_id,
            cmd,
            next_session_rev,
            server_timestamp_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_inner_with_snapshot(
        &self,
        projection: &ProfileProjection,
        snap: &CachedReplaySnapshot,
        request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        let edition_str = self.content_edition().to_owned();
        let default_vocab_sess = VocabSessionState::default();

        match cmd {
            EngineCommand::ProfileBoostDailyNew { session_id, delta } => {
                let clamped = (*delta).clamp(1, 20);
                let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
                let early_consolidation = snap
                    .active_deal_by_session
                    .get(session_id.as_str())
                    .is_some_and(|d| d.stop_cue || d.action == SelectionReason::EarlyConsolidation);
                let (pre_introduced, _, pre_cap) = self.compute_pacing_state(
                    snap,
                    SessionMode::Practice,
                    early_consolidation,
                    None,
                    server_timestamp_ms,
                );
                let target_floor = pre_cap.max(pre_introduced).saturating_add(clamped);
                let new_floor_today = snap
                    .daily_new_boost_floor_for_day(today)
                    .map_or(target_floor, |prev| prev.max(target_floor));
                let mut out_events = Vec::new();
                if !projection.sessions.contains_key(session_id) {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    });
                }
                out_events.push(LearnerEventPayload::PreviewCommand {
                    session_id: session_id.clone(),
                    pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                    action: CORE_BOOST_DAILY_NEW_ACTION.to_owned(),
                    argument: Some(encode_boost_daily_new_arg_with_floor(
                        today,
                        clamped,
                        new_floor_today,
                    )),
                });
                let new_boost_today = snap.daily_new_boost_for_day(today).saturating_add(clamped);
                let pacing = self.build_pacing_json(
                    snap,
                    SessionMode::Practice,
                    early_consolidation,
                    Some((new_boost_today, Some(new_floor_today))),
                    server_timestamp_ms,
                );
                let daily_new_cap = pacing["daily_new_cap"].as_u64().unwrap_or(0);
                let new_introduced_today = pacing["new_introduced_today"].as_u64().unwrap_or(0);
                let view = json!({
                    "ok": true,
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "delta": clamped,
                    "daily_new_boost_today": new_boost_today,
                    "daily_new_cap": daily_new_cap,
                    "new_introduced_today": new_introduced_today,
                    "pacing": pacing,
                    "score": snap.total_score,
                    "symbolic_fixture": self.is_all_symbolic(),
                    "rubric_points": 0,
                });
                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::PlacementStart {
                session_id,
                confirm_rerun,
            } => {
                if snap
                    .placement
                    .active_run_by_session
                    .contains_key(session_id)
                {
                    return Err(EngineError::InvalidInput(
                        "placement is already active in this session".to_owned(),
                    ));
                }
                let organic_active = self.organic_active_lps_count(snap);
                let has_prior_placement =
                    snap.placement.placement_completed || !snap.placement.placed_items.is_empty();
                if has_prior_placement
                    && organic_active > PLACEMENT_RERUN_CONFIRM_THRESHOLD
                    && !*confirm_rerun
                {
                    return Err(EngineError::InvalidInput(
                        "placement rerun requires confirm_rerun when active_lps_count > 50"
                            .to_owned(),
                    ));
                }

                let seed_salt = self.placement_seed_salt(session_id, snap.placement.completed_runs);
                let placement_id =
                    format!("plc_{}_{}", snap.placement.completed_runs + 1, request_id);
                let mut run = PlacementRunState::new(
                    placement_id.clone(),
                    seed_salt,
                    self.placement_curriculum.grammar_order.len(),
                    self.placement_curriculum.vocab_order.len(),
                );
                let mut out_events = Vec::new();
                if !projection.sessions.contains_key(session_id) {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    });
                }
                out_events.push(self.placement_preview_event(
                    session_id,
                    PLACEMENT_ACTION_STARTED,
                    &PlacementStartedPayload {
                        placement_id,
                        seed_salt,
                        max_turns: run.max_turns,
                        grammar_len: self.placement_curriculum.grammar_order.len(),
                        vocab_len: self.placement_curriculum.vocab_order.len(),
                    },
                ));

                if let Some(deal) =
                    run.next_probe_spec(&self.placement_curriculum, &self.vocab_catalog)
                {
                    out_events.push(self.placement_preview_event(
                        session_id,
                        PLACEMENT_ACTION_DEAL,
                        &deal,
                    ));
                    run.apply_deal(&deal, server_timestamp_ms);
                    let prompt_obj = self.build_placement_prompt_json(
                        &deal.turn_id,
                        &deal.prompt_or_vocab_id,
                        deal.is_vocab_standalone,
                        None,
                    )?;
                    let mut pacing = self.build_pacing_json_for_session(
                        snap,
                        Some(session_id),
                        SessionMode::Practice,
                        false,
                        None,
                        server_timestamp_ms,
                    );
                    if let Some(map) = pacing.as_object_mut() {
                        map.insert("placement_active".to_owned(), json!(true));
                        map.insert("placement_offer".to_owned(), json!(false));
                    }
                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "mode": SessionMode::Practice,
                        "deal_mode": DealMode::Placement,
                        "reteach": false,
                        "stage": "placement",
                        "activity_channel": if deal.is_vocab_standalone {
                            EvidenceChannel::VocabStandalone
                        } else {
                            EvidenceChannel::SentenceProduction
                        },
                        "content_edition": edition_str,
                        "score": snap.total_score,
                        "pacing": pacing,
                        "placement": Self::build_placement_status_json(Some(&run), None),
                        "symbolic_fixture": self.is_all_symbolic(),
                        "rubric_points": 0,
                        "prompt": prompt_obj,
                    });
                    Self::attach_level_fields(
                        &mut view,
                        &self.compute_level_breakdown_for_snapshot(snap).progress,
                    );
                    Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    })
                } else {
                    let comp =
                        run.build_completed_payload(&self.placement_curriculum, "empty_curriculum");
                    out_events.push(self.placement_preview_event(
                        session_id,
                        PLACEMENT_ACTION_COMPLETED,
                        &comp,
                    ));
                    let mut pacing = self.build_pacing_json_for_session(
                        snap,
                        Some(session_id),
                        SessionMode::Practice,
                        false,
                        None,
                        server_timestamp_ms,
                    );
                    if let Some(map) = pacing.as_object_mut() {
                        map.insert("placement_active".to_owned(), json!(false));
                        map.insert("placement_offer".to_owned(), json!(false));
                    }
                    let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
                    let after_level =
                        self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "mode": SessionMode::Practice,
                        "deal_mode": DealMode::Placement,
                        "stage": "placement",
                        "status": "placement_completed",
                        "content_edition": edition_str,
                        "score": snap.total_score,
                        "pacing": pacing,
                        "placement": Self::build_placement_status_json(None, Some(&comp)),
                        "symbolic_fixture": self.is_all_symbolic(),
                        "rubric_points": 0,
                        "prompt": null,
                    });
                    Self::attach_level_transition_fields(
                        &mut view,
                        &before_level,
                        &after_level,
                        true,
                    );
                    Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    })
                }
            }

            EngineCommand::PlacementDismissOffer { session_id } => {
                let mut out_events = Vec::new();
                if !projection.sessions.contains_key(session_id) {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    });
                }
                out_events.push(self.placement_preview_event(
                    session_id,
                    PLACEMENT_ACTION_OFFER_DISMISSED,
                    &PlacementOfferDismissedPayload {
                        dismissed_at_ms: server_timestamp_ms,
                    },
                ));
                let now_sec = ScheduleClockTick::from_millis_floor(server_timestamp_ms).as_secs();
                let new_dismiss_count = snap.placement.dismiss_count.saturating_add(1);
                let cooldown_until_ms = ScheduleClockTick::from_secs(
                    now_sec.saturating_add(PLACEMENT_DISMISS_COOLDOWN_SECS),
                )
                .as_millis_saturating();
                let early_consolidation = !snap
                    .placement
                    .active_run_by_session
                    .contains_key(session_id.as_str())
                    && snap
                        .active_deal_by_session
                        .get(session_id.as_str())
                        .is_some_and(|d| {
                            d.stop_cue || d.action == SelectionReason::EarlyConsolidation
                        });
                let mut pacing = self.build_pacing_json_for_session(
                    snap,
                    Some(session_id),
                    SessionMode::Practice,
                    early_consolidation,
                    None,
                    server_timestamp_ms,
                );
                if let Some(map) = pacing.as_object_mut() {
                    map.insert("placement_offer".to_owned(), json!(false));
                }
                let view = json!({
                    "ok": true,
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "pacing": pacing,
                    "placement": {
                        "dismissed": true,
                        "dismiss_count": new_dismiss_count,
                        "cooldown_until_ms": cooldown_until_ms,
                    },
                    "score": snap.total_score,
                    "symbolic_fixture": self.is_all_symbolic(),
                    "rubric_points": 0,
                });
                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::PlacementExit { session_id } => {
                let mut run = snap
                    .placement
                    .active_run_by_session
                    .get(session_id)
                    .cloned()
                    .ok_or_else(|| {
                        EngineError::InvalidInput("no active placement session".to_owned())
                    })?;
                let comp = run.build_completed_payload(&self.placement_curriculum, "user_exit");
                let out_events = vec![
                    self.placement_preview_event(
                        session_id,
                        PLACEMENT_ACTION_EXITED,
                        &PlacementExitedPayload {
                            placement_id: run.placement_id.clone(),
                            reason: "user_exit".to_owned(),
                        },
                    ),
                    self.placement_preview_event(session_id, PLACEMENT_ACTION_COMPLETED, &comp),
                ];
                let mut pacing = self.build_pacing_json_for_session(
                    snap,
                    Some(session_id),
                    SessionMode::Practice,
                    false,
                    None,
                    server_timestamp_ms,
                );
                if let Some(map) = pacing.as_object_mut() {
                    map.insert("placement_active".to_owned(), json!(false));
                    map.insert("placement_offer".to_owned(), json!(false));
                }
                let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
                let after_level =
                    self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
                let mut view = json!({
                    "ok": true,
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "status": "placement_exited",
                    "pacing": pacing,
                    "placement": Self::build_placement_status_json(None, Some(&comp)),
                    "score": snap.total_score,
                    "symbolic_fixture": self.is_all_symbolic(),
                    "rubric_points": 0,
                    "prompt": null,
                });
                Self::attach_level_transition_fields(&mut view, &before_level, &after_level, true);
                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionSetActivityMode {
                session_id,
                activity_mode,
            } => {
                let exists = projection.sessions.contains_key(session_id);
                Ok(handle_set_activity_mode(
                    &edition_str,
                    session_id,
                    exists,
                    *activity_mode,
                    next_session_rev,
                    self.is_all_symbolic(),
                ))
            }

            EngineCommand::SessionNext {
                session_id,
                mode,
                activity_override,
            } => {
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                let effective_mode = activity_override
                    .unwrap_or_else(|| self.effective_activity_mode_for_session(vocab_sess));
                if snap
                    .placement
                    .active_run_by_session
                    .contains_key(session_id)
                {
                    return self.handle_placement_next(
                        projection,
                        snap,
                        session_id,
                        next_session_rev,
                        server_timestamp_ms,
                    );
                }
                let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
                let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
                let shared_budget = (
                    self.combined_debt_budget(
                        snap,
                        now,
                        *mode,
                        snap.daily_new_boost_for_day(today),
                        snap.daily_new_boost_floor_for_day(today),
                    ),
                    self.combined_new_introduced_today(snap, today),
                );
                let cached_pack_selection = match self.select_vocab_for_session_next(
                    snap,
                    *mode,
                    effective_mode,
                    vocab_sess,
                    &snap.vocab_replay.last_vocab_dealt_ms_by_lp,
                    server_timestamp_ms,
                    Some(&shared_budget),
                )? {
                    VocabDealChoice::Vocab {
                        spec,
                        deal_mode,
                        optional_practice,
                        srs_update_eligible,
                        selection_reason,
                        consolidation_reason,
                        next_vocab_tail_cursor,
                    } => {
                        let mut out = handle_vocab_next_spec_for_served_count(
                            spec,
                            &edition_str,
                            session_id,
                            projection.sessions.contains_key(session_id),
                            *mode,
                            effective_mode,
                            vocab_sess.vocab_served_in_session,
                            next_session_rev,
                            deal_mode,
                            optional_practice,
                            srs_update_eligible,
                            Some(selection_reason.as_str()),
                            consolidation_reason.map(consolidation_reason_str),
                            next_vocab_tail_cursor,
                        );
                        let early_consolidation =
                            selection_reason == SelectionReason::EarlyConsolidation;
                        let pacing = self.build_pacing_json_with_budget(
                            snap,
                            *mode,
                            early_consolidation,
                            None,
                            server_timestamp_ms,
                            Some(&shared_budget),
                        );
                        let level_progress =
                            self.compute_level_breakdown_for_snapshot(snap).progress;
                        if let Some(map) = out.view.as_object_mut() {
                            map.insert("score".to_owned(), json!(snap.total_score));
                            map.insert("pacing".to_owned(), pacing);
                            map.insert("reteach".to_owned(), json!(false));
                        }
                        Self::attach_level_fields(&mut out.view, &level_progress);
                        return Ok(out);
                    }
                    VocabDealChoice::NoApprovedVocab => {
                        let mut out = handle_vocab_next_empty(
                            &edition_str,
                            session_id,
                            projection.sessions.contains_key(session_id),
                            *mode,
                            effective_mode,
                            next_session_rev,
                            self.is_all_symbolic(),
                        );
                        let pacing = self.build_pacing_json_with_budget(
                            snap,
                            *mode,
                            false,
                            None,
                            server_timestamp_ms,
                            Some(&shared_budget),
                        );
                        let level_progress =
                            self.compute_level_breakdown_for_snapshot(snap).progress;
                        if let Some(map) = out.view.as_object_mut() {
                            map.insert("score".to_owned(), json!(snap.total_score));
                            map.insert("pacing".to_owned(), pacing);
                            map.insert("reteach".to_owned(), json!(false));
                        }
                        Self::attach_level_fields(&mut out.view, &level_progress);
                        return Ok(out);
                    }
                    VocabDealChoice::Sentence(cached_sel) => cached_sel,
                };
                let replayed_opt = snap.replayed_sessions.get(session_id);
                let existing = projection.sessions.get(session_id);

                if self.catalog().is_empty() {
                    if let Some(ref selector) = self.live_corpus {
                        let anchor = self
                            .live_corpus_extra_lps
                            .iter()
                            .find(|lp| !self.live_corpus_forbidden_lps.contains(lp.as_str()))
                            .cloned()
                            .unwrap_or_else(|| "sym.lp.bootstrap".to_owned());
                        let req = self.build_live_corpus_request(
                            snap,
                            &anchor,
                            None,
                            server_timestamp_ms,
                        );
                        let outcome = selector
                            .select_or_request(&req)
                            .map_err(EngineError::InvalidInput)?;
                        let mut out = match outcome {
                            LiveCorpusOutcome::Miss {
                                ticket_id,
                                ticket_created,
                                demand_count,
                                ..
                            } => self.build_corpus_wait_output(
                                session_id,
                                *mode,
                                edition_str,
                                next_session_rev,
                                existing.is_some(),
                                "no_approved_content",
                                CORE_CORPUS_WAIT_ACTION,
                                Some(ticket_id),
                                Some(ticket_created),
                                Some(demand_count),
                            ),
                            LiveCorpusOutcome::MisconfiguredZeroContent => self
                                .build_corpus_wait_output(
                                    session_id,
                                    *mode,
                                    edition_str,
                                    next_session_rev,
                                    existing.is_some(),
                                    "misconfigured_zero_content",
                                    CORE_CORPUS_MISCONFIG_ACTION,
                                    None,
                                    None,
                                    None,
                                ),
                            LiveCorpusOutcome::Hit { .. } => {
                                return Err(EngineError::InvalidInput(
                                    "live corpus returned hit with empty prompt catalog".to_owned(),
                                ));
                            }
                        };
                        let pacing = self.build_pacing_json_with_budget(
                            snap,
                            *mode,
                            false,
                            None,
                            server_timestamp_ms,
                            Some(&shared_budget),
                        );
                        let level_progress =
                            self.compute_level_breakdown_for_snapshot(snap).progress;
                        if let Some(map) = out.view.as_object_mut() {
                            map.insert("score".to_owned(), json!(snap.total_score));
                            map.insert("pacing".to_owned(), pacing);
                            map.insert("reteach".to_owned(), json!(false));
                        }
                        Self::attach_level_fields(&mut out.view, &level_progress);
                        return Ok(out);
                    }
                    let core_state = SessionState::new(self.edition.clone());
                    let req = RequestId::new(request_id.to_string()).map_err(|_| {
                        EngineError::InvalidInput("invalid request_id UUID".to_owned())
                    })?;
                    let env = CommandEnvelope {
                        request_id: req,
                        session_rev: SessionRev(0),
                        command: Command::SessionNext,
                    };
                    let (core_events, core_view) = self
                        .core
                        .reduce(
                            &core_state,
                            &env,
                            ContractClockTick(server_timestamp_ms),
                            self.seed,
                            &self.edition,
                        )
                        .map_err(|_| {
                            EngineError::InvalidInput(
                                "core reducer failed on empty catalog".to_owned(),
                            )
                        })?;
                    let ticket_id = core_events.iter().find_map(|ev| match ev {
                        Event::CorpusTicketRequested { ticket, .. } => {
                            Some(ticket.ticket_id.as_str().to_owned())
                        }
                        _ => None,
                    });
                    let out_events = vec![LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    }];
                    let pacing = self.build_pacing_json_with_budget(
                        snap,
                        *mode,
                        false,
                        None,
                        server_timestamp_ms,
                        Some(&shared_budget),
                    );
                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "mode": mode,
                        "content_edition": edition_str,
                        "score": snap.total_score,
                        "pacing": pacing,
                        "symbolic_fixture": true,
                        "rubric_points": 0,
                        "status": "no_approved_content",
                        "pending_tickets": core_view.pending_tickets,
                        "corpus_ticket_id": ticket_id,
                        "prompt": null,
                    });
                    Self::attach_level_fields(
                        &mut view,
                        &self.compute_level_breakdown_for_snapshot(snap).progress,
                    );
                    return Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    });
                }

                let (
                    mut chosen_idx,
                    mut deal_mode,
                    mut selection_reason,
                    mut consolidation_reason,
                    mut srs_update_eligible,
                    mut stop_cue,
                    mut next_tail_cursor,
                ) = if self.is_pack_backed() {
                    let pack_sel = match cached_pack_selection {
                        Some(sel) => Some(sel),
                        None => self.select_next_pack_prompt_with_budget(
                            snap,
                            *mode,
                            server_timestamp_ms,
                            Some(&shared_budget),
                        )?,
                    };
                    match pack_sel {
                        Some(choice) => (
                            choice.idx,
                            choice.deal_mode,
                            choice.reason,
                            choice.consolidation_reason,
                            choice.srs_update_eligible,
                            choice.stop_cue,
                            choice.next_tail_cursor,
                        ),
                        None => {
                            let out_events = if existing.is_some() {
                                vec![LearnerEventPayload::PreviewCommand {
                                    session_id: session_id.clone(),
                                    pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                                    action: CORE_CORPUS_MISCONFIG_ACTION.to_owned(),
                                    argument: None,
                                }]
                            } else {
                                vec![LearnerEventPayload::SessionStarted {
                                    session_id: session_id.clone(),
                                    content_edition: edition_str.clone(),
                                }]
                            };
                            let pacing = self.build_pacing_json_with_budget(
                                snap,
                                *mode,
                                false,
                                None,
                                server_timestamp_ms,
                                Some(&shared_budget),
                            );
                            let mut view = json!({
                                "session_id": session_id,
                                "session_rev": next_session_rev,
                                "mode": mode,
                                "activity_mode": effective_mode,
                                "activity_channel": EvidenceChannel::SentenceProduction,
                                "content_edition": edition_str,
                                "score": snap.total_score,
                                "pacing": pacing,
                                "symbolic_fixture": self.is_all_symbolic(),
                                "rubric_points": 0,
                                "status": "no_approved_content",
                                "prompt": null,
                            });
                            Self::attach_level_fields(
                                &mut view,
                                &self.compute_level_breakdown_for_snapshot(snap).progress,
                            );
                            return Ok(EngineOutput {
                                content_edition: edition_str,
                                events: out_events,
                                view,
                            });
                        }
                    }
                } else {
                    let default_replayed = ReplayedSession::default();
                    let choice = self.select_next_prompt_index(
                        snap,
                        replayed_opt.unwrap_or(&default_replayed),
                        *mode,
                        server_timestamp_ms,
                    )?;
                    (
                        choice.idx,
                        DealMode::Practice,
                        choice.reason,
                        choice.consolidation_reason,
                        choice.srs_update_eligible,
                        choice.stop_cue,
                        choice.next_tail_cursor,
                    )
                };

                let mut live_corpus_meta: Option<LiveCorpusMeta> = None;
                if let Some(ref selector) = self.live_corpus {
                    const LIVE_CORPUS_MISS_COOLDOWN_MS: i64 = 300_000;
                    let mut turn_excluded_lps: BTreeSet<String> = BTreeSet::new();
                    let cooldown_excluded_lps: BTreeSet<String> = if self.is_pack_backed() {
                        let guard = self
                            .live_corpus_miss_cooldowns
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let mut set = BTreeSet::new();
                        for ((sid, lp, _), cached) in guard.iter() {
                            if sid != session_id {
                                continue;
                            }
                            let still_pending = match cached.anchor_cand_count {
                                Some(prev_count) => {
                                    selector.anchor_candidate_count(lp) == Some(prev_count)
                                }
                                None => cached.cooldown_until_ms > server_timestamp_ms,
                            };
                            if still_pending {
                                set.insert(lp.clone());
                            }
                        }
                        set
                    } else {
                        BTreeSet::new()
                    };
                    let mut use_cooldown =
                        self.is_pack_backed() && !cooldown_excluded_lps.is_empty();
                    if use_cooldown
                        && cooldown_excluded_lps
                            .contains(self.catalog().prompts[chosen_idx].anchor_lp.as_str())
                        && let Some(alt) = self.select_next_pack_prompt_with_options(
                            snap,
                            *mode,
                            server_timestamp_ms,
                            Some(&shared_budget),
                            &cooldown_excluded_lps,
                            true,
                        )?
                        && alt.reason != SelectionReason::EarlyConsolidation
                    {
                        chosen_idx = alt.idx;
                        deal_mode = alt.deal_mode;
                        selection_reason = alt.reason;
                        consolidation_reason = alt.consolidation_reason;
                        srs_update_eligible = alt.srs_update_eligible;
                        stop_cue = alt.stop_cue;
                        next_tail_cursor = alt.next_tail_cursor;
                    }

                    let mut created_tickets: Vec<(String, u64)> = Vec::new();
                    let mut first_miss: Option<(String, bool, u64, Option<String>)> = None;
                    loop {
                        let chosen_spec = &self.catalog().prompts[chosen_idx];
                        let extra_anchor =
                            self.next_pending_extra_lp(snap, chosen_spec.anchor_lp.as_str());
                        let (req_anchor, req_formality) = match extra_anchor {
                            Some(ref extra) => (extra.as_str(), None),
                            None => (
                                chosen_spec.anchor_lp.as_str(),
                                chosen_spec.required_register,
                            ),
                        };
                        let cached_pending_miss = if self.is_pack_backed() && extra_anchor.is_none()
                        {
                            let guard = self
                                .live_corpus_miss_cooldowns
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            guard
                                .get(&(
                                    session_id.to_owned(),
                                    req_anchor.to_owned(),
                                    req_formality,
                                ))
                                .and_then(|cached| {
                                    let prev_count = cached.anchor_cand_count?;
                                    (selector.anchor_candidate_count(req_anchor)
                                        == Some(prev_count))
                                    .then(|| LiveCorpusOutcome::Miss {
                                        ticket_id: cached.ticket_id.clone(),
                                        ticket_created: false,
                                        demand_count: cached.demand_count,
                                        fallback_sentence_id: cached.fallback_sentence_id.clone(),
                                    })
                                })
                        } else {
                            None
                        };
                        let outcome = match cached_pending_miss {
                            Some(cached_outcome) => cached_outcome,
                            None => {
                                let req = self.build_live_corpus_request(
                                    snap,
                                    req_anchor,
                                    req_formality,
                                    server_timestamp_ms,
                                );
                                selector
                                    .select_or_request(&req)
                                    .map_err(EngineError::InvalidInput)?
                            }
                        };
                        match outcome {
                            LiveCorpusOutcome::Hit { sentence_id } => {
                                let Some(idx) = self
                                    .catalog()
                                    .prompts
                                    .iter()
                                    .position(|p| p.prompt_id.as_str() == sentence_id)
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "live corpus returned hit sentence absent from prompt catalog"
                                            .to_owned(),
                                    ));
                                };
                                let cand_spec = &self.catalog().prompts[idx];
                                if self.is_pack_backed() {
                                    let known_lps = Self::compute_known_lps(snap);
                                    let check_prereqs =
                                        !known_lps.contains(cand_spec.anchor_lp.as_str());
                                    if !self.is_pack_prompt_eligible(
                                        cand_spec.prompt_id.as_str(),
                                        &known_lps,
                                        check_prereqs,
                                    ) {
                                        return Err(EngineError::InvalidInput(
                                            "live corpus returned ineligible pack prompt"
                                                .to_owned(),
                                        ));
                                    }
                                    let mut guard = self
                                        .live_corpus_miss_cooldowns
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    guard.retain(|(sid, lp, _), _| {
                                        !(sid == session_id && lp == cand_spec.anchor_lp.as_str())
                                    });
                                }
                                if idx != chosen_idx {
                                    chosen_idx = idx;
                                    if self.is_pack_backed() {
                                        deal_mode = self.recompute_pack_deal_mode(
                                            snap,
                                            idx,
                                            *mode,
                                            server_timestamp_ms,
                                        );
                                    }
                                }
                                let created_ids: Vec<String> =
                                    created_tickets.iter().map(|(id, _)| id.clone()).collect();
                                live_corpus_meta = Some(LiveCorpusMeta {
                                    fallback_active: false,
                                    ticket_id: created_tickets.first().map(|(id, _)| id.clone()),
                                    ticket_created: !created_tickets.is_empty(),
                                    ticket_demand: created_tickets.first().map_or(0, |(_, d)| *d),
                                    created_ticket_ids: created_ids,
                                });
                                break;
                            }
                            LiveCorpusOutcome::Miss {
                                ticket_id,
                                ticket_created,
                                demand_count,
                                fallback_sentence_id,
                            } => {
                                if ticket_created {
                                    created_tickets.push((ticket_id.clone(), demand_count));
                                }
                                if first_miss.is_none() {
                                    first_miss = Some((
                                        ticket_id.clone(),
                                        ticket_created,
                                        demand_count,
                                        fallback_sentence_id.clone(),
                                    ));
                                }
                                if self.is_pack_backed() && extra_anchor.is_none() {
                                    let missed_lp =
                                        self.catalog().prompts[chosen_idx].anchor_lp.as_str().to_owned();
                                    let anchor_cand_count =
                                        selector.anchor_candidate_count(&missed_lp);
                                    {
                                        let mut guard = self
                                            .live_corpus_miss_cooldowns
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard.insert(
                                            (
                                                session_id.to_owned(),
                                                missed_lp.clone(),
                                                req_formality,
                                            ),
                                            CachedLiveMiss {
                                                cooldown_until_ms: server_timestamp_ms
                                                    .saturating_add(LIVE_CORPUS_MISS_COOLDOWN_MS),
                                                anchor_cand_count,
                                                ticket_id,
                                                demand_count,
                                                fallback_sentence_id,
                                            },
                                        );
                                    }
                                    turn_excluded_lps.insert(missed_lp);
                                    let mut next_choice = if use_cooldown {
                                        let mut attempt_excluded = turn_excluded_lps.clone();
                                        attempt_excluded.extend(cooldown_excluded_lps.iter().cloned());
                                        self.select_next_pack_prompt_with_options(
                                            snap,
                                            *mode,
                                            server_timestamp_ms,
                                            Some(&shared_budget),
                                            &attempt_excluded,
                                            true,
                                        )?
                                        .filter(|c| c.reason != SelectionReason::EarlyConsolidation)
                                    } else {
                                        None
                                    };
                                    if next_choice.is_none() {
                                        use_cooldown = false;
                                        next_choice = self
                                            .select_next_pack_prompt_with_options(
                                                snap,
                                                *mode,
                                                server_timestamp_ms,
                                                Some(&shared_budget),
                                                &turn_excluded_lps,
                                                true,
                                            )?
                                            .filter(|c| {
                                                c.reason != SelectionReason::EarlyConsolidation
                                            });
                                    }
                                    if let Some(choice) = next_choice {
                                        chosen_idx = choice.idx;
                                        deal_mode = choice.deal_mode;
                                        selection_reason = choice.reason;
                                        consolidation_reason = choice.consolidation_reason;
                                        srs_update_eligible = choice.srs_update_eligible;
                                        stop_cue = choice.stop_cue;
                                        next_tail_cursor = choice.next_tail_cursor;
                                        continue;
                                    }
                                }

                                let (
                                    miss_ticket_id,
                                    miss_ticket_created,
                                    miss_demand_count,
                                    miss_fallback_sid,
                                ) = first_miss.expect("first_miss populated on Miss");
                                let fallback_idx = miss_fallback_sid
                                    .as_deref()
                                    .and_then(|sid| {
                                        self.catalog()
                                            .prompts
                                            .iter()
                                            .position(|p| p.prompt_id.as_str() == sid)
                                    })
                                    .filter(|&fb_idx| {
                                        if !self.is_pack_backed() {
                                            return true;
                                        }
                                        let known_lps = Self::compute_known_lps(snap);
                                        let fb_spec = &self.catalog().prompts[fb_idx];
                                        let check_prereqs =
                                            !known_lps.contains(fb_spec.anchor_lp.as_str());
                                        self.is_pack_prompt_eligible(
                                            fb_spec.prompt_id.as_str(),
                                            &known_lps,
                                            check_prereqs,
                                        )
                                    });
                                let Some(fb_idx) = fallback_idx else {
                                    let mut out = self.build_corpus_wait_output(
                                        session_id,
                                        *mode,
                                        edition_str,
                                        next_session_rev,
                                        existing.is_some(),
                                        "no_approved_content",
                                        CORE_CORPUS_WAIT_ACTION,
                                        Some(miss_ticket_id),
                                        Some(miss_ticket_created),
                                        Some(miss_demand_count),
                                    );
                                    let pacing = self.build_pacing_json_with_budget(
                                        snap,
                                        *mode,
                                        false,
                                        None,
                                        server_timestamp_ms,
                                        Some(&shared_budget),
                                    );
                                    let level_progress =
                                        self.compute_level_breakdown_for_snapshot(snap).progress;
                                    if let Some(map) = out.view.as_object_mut() {
                                        map.insert("score".to_owned(), json!(snap.total_score));
                                        map.insert("pacing".to_owned(), pacing);
                                        if !created_tickets.is_empty() {
                                            let created_ids: Vec<String> = created_tickets
                                                .iter()
                                                .map(|(id, _)| id.clone())
                                                .collect();
                                            map.insert(
                                                "corpus_created_ticket_ids".to_owned(),
                                                json!(created_ids),
                                            );
                                        }
                                    }
                                    Self::attach_level_fields(&mut out.view, &level_progress);
                                    return Ok(out);
                                };
                                chosen_idx = fb_idx;
                                selection_reason = SelectionReason::Fallback;
                                consolidation_reason = None;
                                srs_update_eligible = true;
                                stop_cue = false;
                                if self.is_pack_backed() {
                                    let pedagogy = &snap.pedagogy;
                                    let fb_lp = self.catalog().prompts[fb_idx].anchor_lp.as_str();
                                    deal_mode = if !pedagogy.introduced_lps.contains(fb_lp)
                                        || pedagogy.is_pending_reteach(fb_lp)
                                    {
                                        DealMode::Teach
                                    } else {
                                        DealMode::Review
                                    };
                                }
                                let created_ids: Vec<String> =
                                    created_tickets.iter().map(|(id, _)| id.clone()).collect();
                                live_corpus_meta = Some(LiveCorpusMeta {
                                    fallback_active: true,
                                    ticket_id: created_tickets
                                        .first()
                                        .map(|(id, _)| id.clone())
                                        .or(Some(miss_ticket_id)),
                                    ticket_created: !created_tickets.is_empty()
                                        || miss_ticket_created,
                                    ticket_demand: created_tickets
                                        .first()
                                        .map_or(miss_demand_count, |(_, d)| *d),
                                    created_ticket_ids: created_ids,
                                });
                                break;
                            }
                            LiveCorpusOutcome::MisconfiguredZeroContent => {
                                let mut out = self.build_corpus_wait_output(
                                    session_id,
                                    *mode,
                                    edition_str,
                                    next_session_rev,
                                    existing.is_some(),
                                    "misconfigured_zero_content",
                                    CORE_CORPUS_MISCONFIG_ACTION,
                                    None,
                                    None,
                                    None,
                                );
                                let pacing = self.build_pacing_json_with_budget(
                                    snap,
                                    *mode,
                                    false,
                                    None,
                                    server_timestamp_ms,
                                    Some(&shared_budget),
                                );
                                let level_progress =
                                    self.compute_level_breakdown_for_snapshot(snap).progress;
                                if let Some(map) = out.view.as_object_mut() {
                                    map.insert("score".to_owned(), json!(snap.total_score));
                                    map.insert("pacing".to_owned(), pacing);
                                }
                                Self::attach_level_fields(&mut out.view, &level_progress);
                                return Ok(out);
                            }
                        }
                    }
                }
                // Drive `kg-core::CoreEngine` to emit the canonical `SessionAdvanced` event
                // and initial `PromptView` contract for the scheduled prompt index.
                let core_state = SessionState::new(self.edition.clone());
                let req = RequestId::new(request_id.to_string())
                    .map_err(|_| EngineError::InvalidInput("invalid request_id UUID".to_owned()))?;
                let env = CommandEnvelope {
                    request_id: req,
                    session_rev: SessionRev(0),
                    command: Command::SessionNext,
                };
                let (core_events, core_view) = self
                    .core
                    .reduce(
                        &core_state,
                        &env,
                        ContractClockTick(server_timestamp_ms),
                        Seed(chosen_idx as u64),
                        &self.edition,
                    )
                    .map_err(|_| {
                        EngineError::InvalidInput("core reducer failed on session.next".to_owned())
                    })?;
                let prompt_id = core_events
                    .iter()
                    .find_map(|ev| match ev {
                        Event::SessionAdvanced { prompt_id, .. } => {
                            Some(prompt_id.as_str().to_owned())
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        EngineError::InvalidInput("core reducer did not assign a prompt".to_owned())
                    })?;
                let spec = self.prompt_spec(&prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(
                        "active prompt unavailable in current catalog".to_owned(),
                    )
                })?;

                let next_turn_count = replayed_opt.map_or(0, |r| r.turn_count) + 1;
                let turn_id = format_turn_id(next_turn_count);
                let target_lp_ids = self
                    .lattices
                    .get(&prompt_id)
                    .map(|(lat, _)| {
                        lat.all_target_lps()
                            .into_iter()
                            .map(|lp| lp.0)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;

                let mut out_events = Vec::new();
                if existing.is_none() {
                    out_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: edition_str.clone(),
                    });
                }
                out_events.push(LearnerEventPayload::PromptAssigned {
                    session_id: session_id.clone(),
                    prompt_id: prompt_id.clone(),
                    target_lp_ids,
                    is_symbolic_fixture: is_symbolic,
                });
                let pack_meta = self.pack_meta.get(&prompt_id);
                let reteach = pack_meta.is_some_and(|meta| {
                    deal_mode == DealMode::Teach
                        && snap
                            .pedagogy
                            .introduced_lps
                            .contains(meta.target_lp.as_str())
                });
                if pack_meta.is_some()
                    && let Some(ref sha256) = self.pack_sha256
                {
                    out_events.push(LearnerEventPayload::PreviewCommand {
                        session_id: session_id.clone(),
                        pack_sha256: sha256.clone(),
                        action: CORE_DEAL_ACTION.to_owned(),
                        argument: Some(deal_mode.as_str().to_owned()),
                    });
                }
                let teach_example_id = if pack_meta.is_some() && deal_mode == DealMode::Teach {
                    let known_lps = Self::compute_known_lps(snap);
                    self.select_runtime_teach_example_id(&prompt_id, &known_lps)
                } else {
                    None
                };
                let selection_meta = SelectionMetaRecord {
                    reason: selection_reason,
                    early_consolidation_reason: consolidation_reason,
                    deal_mode: pack_meta.map(|_| deal_mode),
                    srs_update_eligible,
                    stop_cue,
                    reteach,
                    next_tail_cursor,
                    teach_example_id: teach_example_id.clone(),
                };
                if let Some(encoded_meta) = selection_meta.encode() {
                    out_events.push(LearnerEventPayload::PreviewCommand {
                        session_id: session_id.clone(),
                        pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                        action: CORE_SELECTION_META_ACTION.to_owned(),
                        argument: Some(encoded_meta),
                    });
                }

                let more_needed = core_view
                    .active_prompt
                    .as_ref()
                    .map(|p| p.more_needed)
                    .unwrap_or(!spec.slots.is_empty());
                let initial_collapsed_partial = if more_needed { "___" } else { "" };
                let in_teach_card = pack_meta.is_some() && deal_mode == DealMode::Teach;
                let required_register = self.required_register_str(&prompt_id);
                let example_meta = teach_example_id
                    .as_deref()
                    .and_then(|id| self.pack_meta.get(id));
                let pack_ctx = pack_meta.map(|meta| {
                    let guidance_view =
                        (!in_teach_card && deal_mode != DealMode::Placement).then(|| {
                            meta.guidance.as_ref().map(|g| {
                                let open_slots: BTreeSet<String> = self
                                    .lattices
                                    .get(&prompt_id)
                                    .map(|(lat, _)| {
                                        lat.slots
                                            .iter()
                                            .filter(|s| !s.optional)
                                            .map(|s| s.id.0.clone())
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                walk_guidance(
                                    g,
                                    &meta.hint,
                                    meta.hint_ruby.as_ref(),
                                    &open_slots,
                                    &[],
                                    false,
                                    &BTreeSet::new(),
                                )
                            })
                        });
                    PackPromptContext {
                        meta,
                        example_meta,
                        teach_heading: self.teach_heading(),
                        effective_deal_mode: deal_mode,
                        in_teach_card,
                        reteach,
                        scaffolded: deal_mode == DealMode::Teach,
                        include_teaching: in_teach_card,
                        guidance_view: guidance_view.flatten(),
                    }
                });
                let prompt_obj = build_pre_close_prompt_json(
                    &turn_id,
                    spec,
                    &[],
                    more_needed,
                    initial_collapsed_partial,
                    0,
                    required_register,
                    None,
                    pack_ctx,
                );
                let early_consolidation =
                    stop_cue || selection_reason == SelectionReason::EarlyConsolidation;
                let pacing = self.build_pacing_json_with_budget(
                    snap,
                    *mode,
                    early_consolidation,
                    None,
                    server_timestamp_ms,
                    Some(&shared_budget),
                );
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "mode": mode,
                    "activity_mode": effective_mode,
                    "activity_channel": EvidenceChannel::SentenceProduction,
                    "content_edition": edition_str,
                    "score": snap.total_score,
                    "pacing": pacing,
                    "reteach": reteach,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                    "prompt": prompt_obj,
                });
                if pack_meta.is_some() {
                    let kind = match deal_mode {
                        DealMode::Teach => "new",
                        DealMode::Review => "review",
                        DealMode::Practice => "practice",
                        DealMode::Placement => "placement",
                    };
                    let stage = if in_teach_card {
                        "teaching"
                    } else {
                        "practice"
                    };
                    if let Some(map) = view.as_object_mut() {
                        map.insert("deal_mode".to_owned(), json!(deal_mode));
                        map.insert("reteach".to_owned(), json!(reteach));
                        map.insert("stage".to_owned(), json!(stage));
                        map.insert("kind".to_owned(), json!(kind));
                    }
                }
                if let Some(meta) = live_corpus_meta
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert(
                        "corpus_fallback_active".to_owned(),
                        json!(meta.fallback_active),
                    );
                    if let Some(tid) = meta.ticket_id {
                        map.insert("corpus_ticket_id".to_owned(), json!(tid));
                        map.insert(
                            "corpus_ticket_created".to_owned(),
                            json!(meta.ticket_created),
                        );
                        map.insert("corpus_ticket_demand".to_owned(), json!(meta.ticket_demand));
                    }
                    if !meta.created_ticket_ids.is_empty() {
                        map.insert(
                            "corpus_created_ticket_ids".to_owned(),
                            json!(meta.created_ticket_ids),
                        );
                    }
                }
                Self::attach_level_fields(
                    &mut view,
                    &self.compute_level_breakdown_for_snapshot(snap).progress,
                );

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::AttemptApply { session_id, input } => {
                if snap
                    .placement
                    .active_run_by_session
                    .get(session_id)
                    .is_some_and(|r| r.active_deal.is_some())
                {
                    return self.handle_placement_attempt_input(
                        snap,
                        session_id,
                        input,
                        false,
                        next_session_rev,
                        server_timestamp_ms,
                    );
                }
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                if let Some(ref active_vocab) = vocab_sess.active {
                    let mut out = handle_vocab_input(
                        &self.vocab_catalog,
                        &edition_str,
                        session_id,
                        self.effective_activity_mode_for_session(vocab_sess),
                        active_vocab,
                        input,
                        next_session_rev,
                        self.input_converter,
                        false,
                    )?;
                    if let Some(map) = out.view.as_object_mut() {
                        map.insert("reteach".to_owned(), json!(false));
                    }
                    return Ok(out);
                }
                if vocab_sess.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let mut active = snap
                    .replayed_sessions
                    .get(session_id)
                    .and_then(|s| s.active.as_ref())
                    .cloned()
                    .ok_or_else(|| EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    })?;
                let active = &mut active;
                let spec = self.prompt_spec(&active.prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(
                        "active prompt unavailable in current catalog".to_owned(),
                    )
                })?;
                let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
                let pack_meta = self.pack_meta.get(&active.prompt_id);
                let is_pack = pack_meta.is_some();
                let required_register = self.required_register_str(&active.prompt_id);

                let (
                    accepted,
                    duplicate_noop,
                    feedback_code,
                    filled_slot_ids,
                    delta,
                    journal,
                    typed_echo,
                    reg_mismatch,
                    near_miss_hint,
                    near_miss_hint_ruby,
                ) = if !is_pack && is_symbolic_lone_fragment(input) {
                    (
                        false,
                        false,
                        "REJECT_LONE_FRAGMENT",
                        Vec::new(),
                        Vec::new(),
                        CoreJournalEntry::LoneFragment { raw_input: None },
                        None,
                        None,
                        None,
                        None,
                    )
                } else if active.ready_to_submit() {
                    (
                        false,
                        true,
                        "NOOP_ALREADY_COMPLETED",
                        Vec::new(),
                        Vec::new(),
                        CoreJournalEntry::NoOp,
                        None,
                        None,
                        None,
                        None,
                    )
                } else {
                    match self.convert_pack_input(is_pack, input) {
                        ConvertedInput::Unfinished { text } => (
                            false,
                            false,
                            "unfinished",
                            Vec::new(),
                            Vec::new(),
                            CoreJournalEntry::UnfinishedInput {
                                raw_input: None,
                                converted: None,
                            },
                            Some(text),
                            None,
                            None,
                            None,
                        ),
                        ConvertedInput::Ready {
                            text: normalized_input,
                            converted_from_romaji,
                        } => {
                            active.in_teach_card = false;
                            let target_lp = pack_meta.map(|m| m.target_lp.as_str());
                            if let Some(detected) =
                                detect_off_target(active, pack_meta, &normalized_input)
                            {
                                let (repeat, journal_entry) = record_off_target_step(
                                    active,
                                    &normalized_input,
                                    None,
                                    detected,
                                );
                                (
                                    !repeat,
                                    repeat,
                                    if repeat {
                                        "NOOP_OFF_TARGET_REPEAT"
                                    } else {
                                        "ACCEPTED_OFF_TARGET"
                                    },
                                    Vec::new(),
                                    Vec::new(),
                                    journal_entry,
                                    None,
                                    None,
                                    None,
                                    None,
                                )
                            } else {
                                let before = active.session.evidence().clone();
                                let turn = active.session.submit(&normalized_input);
                                let after = active.session.evidence();
                                let raw_delta = map_evidence_for_turn(
                                    active.origin_mode,
                                    active.srs_update_eligible,
                                    target_lp,
                                    active.cue_step,
                                    evidence_delta(&before, after),
                                );
                                let delta: Vec<LpEvidenceRecord> = raw_delta
                                    .into_iter()
                                    .filter(|rec| {
                                        !matches!(
                                            rec.kind,
                                            StoreEvidenceKind::UnaidedCorrect
                                                | StoreEvidenceKind::ExposedOnly
                                        ) && active.emitted_mid_turn_evidence.get(&rec.lp_id)
                                            != Some(&rec.kind)
                                    })
                                    .collect();
                                let (acc, dup, slots) = match &turn.outcome {
                                    TurnOutcome::Filled { filled_slots, .. } => {
                                        let _ = active.clean_session.submit(&normalized_input);
                                        (
                                            true,
                                            false,
                                            filled_slots.iter().map(|s| s.0.clone()).collect(),
                                        )
                                    }
                                    TurnOutcome::AlreadyFilledNoOp { .. }
                                    | TurnOutcome::SessionAlreadyFinalized { .. } => {
                                        (false, true, Vec::new())
                                    }
                                    TurnOutcome::EmptyInputNoOp => (false, false, Vec::new()),
                                    _ => {
                                        if !active.off_target.is_empty() {
                                            active.cue_step = active
                                                .cue_step
                                                .saturating_add(1)
                                                .min(MAX_OFF_TARGET_CUE_STEP);
                                        }
                                        (false, false, Vec::new())
                                    }
                                };
                                let code = outcome_feedback_code(&turn.outcome);
                                let echo = if converted_from_romaji && !acc {
                                    Some(normalized_input.clone())
                                } else {
                                    None
                                };
                                let mismatch = outcome_register_mismatch(&turn.outcome);
                                let (nm_hint, nm_ruby) = if matches!(
                                    turn.outcome,
                                    TurnOutcome::RejectedContrastNearMiss { .. }
                                ) {
                                    extract_near_miss_hint_with_ruby(
                                        pack_meta,
                                        &active.session,
                                        active.origin_mode,
                                    )
                                } else {
                                    (None, None)
                                };
                                (
                                    acc,
                                    dup,
                                    code,
                                    slots,
                                    delta,
                                    CoreJournalEntry::Input {
                                        input: normalized_input,
                                        raw_input: None,
                                    },
                                    echo,
                                    mismatch,
                                    nm_hint,
                                    nm_ruby,
                                )
                            }
                        }
                    }
                };

                let mut out_events = Vec::new();
                if filled_slot_ids.is_empty() {
                    out_events.push(LearnerEventPayload::AttemptApplied {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        slot_id: None,
                        accepted,
                        display_mask: journal.encode(),
                        evidence: delta,
                    });
                } else {
                    let mut remaining_delta = Some(delta);
                    for (idx, sid) in filled_slot_ids.into_iter().enumerate() {
                        out_events.push(LearnerEventPayload::AttemptApplied {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            slot_id: Some(sid),
                            accepted: true,
                            display_mask: if idx == 0 {
                                journal.encode()
                            } else {
                                String::new()
                            },
                            evidence: remaining_delta.take().unwrap_or_default(),
                        });
                    }
                }

                let lv = active.session.learner_view();
                let ready = active.ready_to_submit();
                let status = if active.in_teach_card {
                    "teaching"
                } else if ready {
                    "ready_to_submit"
                } else {
                    "in_progress"
                };
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": active.turn_id,
                    "accepted": accepted,
                    "duplicate_noop": duplicate_noop,
                    "status": status,
                    "feedback_code": feedback_code,
                    "placed_fragments": lv.placed_fragments,
                    "collapsed_partial": lv.collapsed_partial,
                    "more_needed": !ready,
                    "ready_to_submit": ready,
                    "reteach": active.reteach,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                attach_register_fields(&mut view, required_register, active.locked_register());
                attach_register_mismatch(&mut view, reg_mismatch.as_ref());
                if let Some(meta) = pack_meta
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert("deal_mode".to_owned(), json!(active.effective_deal_mode()));
                    map.insert("stage".to_owned(), json!(active.stage_str()));
                    map.insert("scaffolded".to_owned(), json!(active.is_scaffolded()));
                    if !meta.slot_ruby.is_empty() {
                        map.insert(
                            "placed_fragments_ruby".to_owned(),
                            json!(build_placed_fragments_ruby(
                                &meta.slot_ruby,
                                &lv.placed_fragments
                            )),
                        );
                    }
                    if let Some(typed) = typed_echo {
                        map.insert("typed".to_owned(), json!(typed));
                    }
                    if !active.off_target.is_empty() {
                        map.insert(
                            "off_target".to_owned(),
                            build_off_target_json(active, &meta.target_lp),
                        );
                    }
                    if let Some(hint) = near_miss_hint {
                        map.insert("near_miss_hint".to_owned(), json!(hint));
                        if let Some(ruby) = near_miss_hint_ruby {
                            map.insert("near_miss_hint_ruby".to_owned(), json!(ruby));
                        }
                    }
                    if active.origin_mode != DealMode::Placement
                        && !active.in_teach_card
                        && let Some(guidance) = meta.guidance.as_ref()
                    {
                        let gv = walk_guidance_for_active(active, meta, guidance);
                        attach_guidance_fields(map, &gv, None);
                    }
                }

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::AttemptSubmit { session_id, input } => {
                if snap
                    .placement
                    .active_run_by_session
                    .get(session_id)
                    .is_some_and(|r| r.active_deal.is_some())
                {
                    return self.handle_placement_attempt_input(
                        snap,
                        session_id,
                        input.as_deref().unwrap_or(""),
                        true,
                        next_session_rev,
                        server_timestamp_ms,
                    );
                }
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                if let Some(ref active_vocab) = vocab_sess.active {
                    let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
                    let mut out = handle_vocab_input(
                        &self.vocab_catalog,
                        &edition_str,
                        session_id,
                        self.effective_activity_mode_for_session(vocab_sess),
                        active_vocab,
                        input.as_deref().unwrap_or(""),
                        next_session_rev,
                        self.input_converter,
                        true,
                    )?;
                    let delta = out
                        .view
                        .get("score_delta")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if let Some(map) = out.view.as_object_mut() {
                        map.insert(
                            "score".to_owned(),
                            json!(snap.total_score.saturating_add(delta)),
                        );
                        map.insert("reteach".to_owned(), json!(false));
                    }
                    let after_level =
                        self.level_after_events(snap, session_id, &out.events, server_timestamp_ms);
                    let completed = out
                        .view
                        .get("completed")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    Self::attach_level_transition_fields(
                        &mut out.view,
                        &before_level,
                        &after_level,
                        completed,
                    );
                    if completed {
                        self.attach_turn_reward_for_closed_card(
                            snap,
                            session_id,
                            &out.events,
                            &active_vocab.vocab_item_id,
                            server_timestamp_ms,
                            &mut out.view,
                        );
                    }
                    return Ok(out);
                }
                if vocab_sess.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let mut active = snap
                    .replayed_sessions
                    .get(session_id)
                    .and_then(|s| s.active.as_ref())
                    .cloned()
                    .ok_or_else(|| EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    })?;
                let active = &mut active;
                let spec = self.prompt_spec(&active.prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(
                        "active prompt unavailable in current catalog".to_owned(),
                    )
                })?;
                let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
                let pack_meta = self.pack_meta.get(&active.prompt_id);
                let is_pack = pack_meta.is_some();
                let required_register = self.required_register_str(&active.prompt_id);
                let is_empty_input = input.as_deref().is_none_or(|raw| raw.trim().is_empty());

                if is_pack && active.in_teach_card && is_empty_input {
                    active.in_teach_card = false;
                    let out_events = vec![LearnerEventPayload::AttemptSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        completed: false,
                        display_mask: CoreJournalEntry::BeginPractice.encode(),
                        evidence: Vec::new(),
                    }];
                    let lv = active.session.learner_view();
                    let ready = active.ready_to_submit();
                    let pack_ctx = pack_meta.map(|meta| {
                        let guidance_view = (active.origin_mode != DealMode::Placement)
                            .then(|| {
                                meta.guidance
                                    .as_ref()
                                    .map(|g| walk_guidance_for_active(active, meta, g))
                            })
                            .flatten();
                        PackPromptContext {
                            meta,
                            example_meta: None,
                            teach_heading: self.teach_heading(),
                            effective_deal_mode: active.effective_deal_mode(),
                            in_teach_card: false,
                            reteach: active.reteach,
                            scaffolded: active.is_scaffolded(),
                            include_teaching: false,
                            guidance_view,
                        }
                    });
                    let mut prompt_obj = build_pre_close_prompt_json(
                        &active.turn_id,
                        spec,
                        &lv.placed_fragments,
                        !ready,
                        &lv.collapsed_partial,
                        active.hints_used,
                        required_register,
                        active.locked_register(),
                        pack_ctx,
                    );
                    if let Some(meta) = pack_meta
                        && !active.off_target.is_empty()
                        && let Some(map) = prompt_obj.as_object_mut()
                    {
                        map.insert(
                            "off_target".to_owned(),
                            build_off_target_json(active, &meta.target_lp),
                        );
                    }
                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": active.turn_id,
                        "deal_mode": active.effective_deal_mode(),
                        "reteach": active.reteach,
                        "stage": active.stage_str(),
                        "scaffolded": active.is_scaffolded(),
                        "completed": false,
                        "status": if ready { "ready_to_submit" } else { "in_progress" },
                        "feedback_code": "BEGIN_PRACTICE",
                        "placed_fragments": lv.placed_fragments,
                        "collapsed_partial": lv.collapsed_partial,
                        "more_needed": !ready,
                        "ready_to_submit": ready,
                        "score_delta": 0,
                        "score": snap.total_score,
                        "prompt": prompt_obj,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });
                    attach_register_fields(&mut view, required_register, active.locked_register());
                    if let Some(meta) = pack_meta
                        && !meta.slot_ruby.is_empty()
                        && let Some(map) = view.as_object_mut()
                    {
                        map.insert(
                            "placed_fragments_ruby".to_owned(),
                            json!(build_placed_fragments_ruby(
                                &meta.slot_ruby,
                                &lv.placed_fragments
                            )),
                        );
                    }
                    let cur_level = self.compute_level_breakdown_for_snapshot(snap).progress;
                    Self::attach_level_transition_fields(&mut view, &cur_level, &cur_level, false);
                    return Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    });
                }

                let mut out_events = Vec::new();
                let mut typed_echo: Option<String> = None;
                let (
                    accepted,
                    duplicate_noop,
                    feedback_code,
                    delta,
                    reg_mismatch,
                    near_miss_hint,
                    near_miss_hint_ruby,
                ) = if active.ready_to_submit() {
                    let mut emit_closure = map_evidence_for_turn(
                        active.origin_mode,
                        active.srs_update_eligible,
                        pack_meta.map(|m| m.target_lp.as_str()),
                        active.cue_step,
                        evidence_map_to_records(active.session.evidence()),
                    );
                    if let Some(meta) = pack_meta
                        && snap
                            .pedagogy_active_by_session
                            .get(session_id)
                            .is_some_and(|t| t.error_lps.contains(&meta.target_lp))
                    {
                        upsert_lp_evidence(
                            &mut emit_closure,
                            &meta.target_lp,
                            StoreEvidenceKind::UnaidedError,
                        );
                    }
                    let delta: Vec<LpEvidenceRecord> = emit_closure
                        .into_iter()
                        .filter(|rec| {
                            active.emitted_mid_turn_evidence.get(&rec.lp_id) != Some(&rec.kind)
                        })
                        .collect();
                    out_events.push(LearnerEventPayload::AttemptSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        completed: true,
                        display_mask: String::new(),
                        evidence: delta.clone(),
                    });
                    (
                        true,
                        false,
                        "ATTEMPT_COMPLETED",
                        delta,
                        None,
                        None,
                        None,
                    )
                } else if let Some(raw) = input
                    && !raw.trim().is_empty()
                {
                    let raw_trimmed = raw.trim().to_owned();
                    if !is_pack && is_symbolic_lone_fragment(raw) {
                        let entry = CoreJournalEntry::LoneFragment {
                            raw_input: Some(raw_trimmed),
                        };
                        record_journal_tried_attempt(active, &entry);
                        out_events.push(LearnerEventPayload::AttemptSubmitted {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            completed: false,
                            display_mask: entry.encode(),
                            evidence: Vec::new(),
                        });
                        (
                            false,
                            false,
                            "REJECT_LONE_FRAGMENT",
                            Vec::new(),
                            None,
                            None,
                            None,
                        )
                    } else {
                        match self.convert_pack_input(is_pack, raw) {
                            ConvertedInput::Unfinished { text } => {
                                typed_echo = Some(text.clone());
                                let entry = CoreJournalEntry::UnfinishedInput {
                                    raw_input: Some(raw_trimmed),
                                    converted: Some(text),
                                };
                                record_journal_tried_attempt(active, &entry);
                                out_events.push(LearnerEventPayload::AttemptSubmitted {
                                    session_id: session_id.clone(),
                                    prompt_id: active.prompt_id.clone(),
                                    completed: false,
                                    display_mask: entry.encode(),
                                    evidence: Vec::new(),
                                });
                                (false, false, "unfinished", Vec::new(), None, None, None)
                            }
                            ConvertedInput::Ready {
                                text: normalized_input,
                                converted_from_romaji,
                            } => {
                                active.in_teach_card = false;
                                let target_lp = pack_meta.map(|m| m.target_lp.as_str());
                                if let Some(detected) =
                                    detect_off_target(active, pack_meta, &normalized_input)
                                {
                                    let (repeat, journal_entry) = record_off_target_step(
                                        active,
                                        &normalized_input,
                                        Some(raw_trimmed),
                                        detected,
                                    );
                                    out_events.push(LearnerEventPayload::AttemptSubmitted {
                                        session_id: session_id.clone(),
                                        prompt_id: active.prompt_id.clone(),
                                        completed: false,
                                        display_mask: journal_entry.encode(),
                                        evidence: Vec::new(),
                                    });
                                    let code = if repeat {
                                        "NOOP_OFF_TARGET_REPEAT"
                                    } else {
                                        "ACCEPTED_OFF_TARGET"
                                    };
                                    (!repeat, repeat, code, Vec::new(), None, None, None)
                                } else {
                                    let before = active.session.evidence().clone();
                                    let turn = active.session.submit(&normalized_input);
                                    let after = active.session.evidence();
                                    let completed = active.ready_to_submit();
                                    let delta: Vec<LpEvidenceRecord> = if completed {
                                        let mut emit_closure = map_evidence_for_turn(
                                            active.origin_mode,
                                            active.srs_update_eligible,
                                            target_lp,
                                            active.cue_step,
                                            evidence_map_to_records(after),
                                        );
                                        if let Some(meta) = pack_meta
                                            && snap
                                                .pedagogy_active_by_session
                                                .get(session_id)
                                                .is_some_and(|t| {
                                                    t.error_lps.contains(&meta.target_lp)
                                                })
                                        {
                                            upsert_lp_evidence(
                                                &mut emit_closure,
                                                &meta.target_lp,
                                                StoreEvidenceKind::UnaidedError,
                                            );
                                        }
                                        emit_closure
                                            .into_iter()
                                            .filter(|rec| {
                                                active.emitted_mid_turn_evidence.get(&rec.lp_id)
                                                    != Some(&rec.kind)
                                            })
                                            .collect()
                                    } else {
                                        map_evidence_for_turn(
                                            active.origin_mode,
                                            active.srs_update_eligible,
                                            target_lp,
                                            active.cue_step,
                                            evidence_delta(&before, after),
                                        )
                                        .into_iter()
                                        .filter(|rec| {
                                            !matches!(
                                                rec.kind,
                                                StoreEvidenceKind::UnaidedCorrect
                                                    | StoreEvidenceKind::ExposedOnly
                                            ) && active
                                                .emitted_mid_turn_evidence
                                                .get(&rec.lp_id)
                                                != Some(&rec.kind)
                                        })
                                        .collect()
                                    };
                                    let entry = CoreJournalEntry::Input {
                                        input: normalized_input.clone(),
                                        raw_input: Some(raw_trimmed.clone()),
                                    };
                                    if !completed {
                                        record_journal_tried_attempt(active, &entry);
                                    }

                                    let (acc, dup, mismatch) = match &turn.outcome {
                                        TurnOutcome::Filled { .. } => {
                                            let _ = active.clean_session.submit(&normalized_input);
                                            (true, false, None)
                                        }
                                        TurnOutcome::AlreadyFilledNoOp { .. }
                                        | TurnOutcome::SessionAlreadyFinalized { .. } => {
                                            (false, true, None)
                                        }
                                        TurnOutcome::EmptyInputNoOp => (false, false, None),
                                        _ => {
                                            if !active.off_target.is_empty() {
                                                active.cue_step = active
                                                    .cue_step
                                                    .saturating_add(1)
                                                    .min(MAX_OFF_TARGET_CUE_STEP);
                                            }
                                            (false, false, outcome_register_mismatch(&turn.outcome))
                                        }
                                    };
                                    let (nm_hint, nm_ruby) = if matches!(
                                        turn.outcome,
                                        TurnOutcome::RejectedContrastNearMiss { .. }
                                    ) {
                                        extract_near_miss_hint_with_ruby(
                                            pack_meta,
                                            &active.session,
                                            active.origin_mode,
                                        )
                                    } else {
                                        (None, None)
                                    };

                                    if let TurnOutcome::Filled { filled_slots, .. } = &turn.outcome
                                    {
                                        let apply_journal = CoreJournalEntry::Input {
                                            input: normalized_input.clone(),
                                            raw_input: None,
                                        }
                                        .encode();
                                        for (idx, sid) in filled_slots.iter().enumerate() {
                                            out_events.push(LearnerEventPayload::AttemptApplied {
                                                session_id: session_id.clone(),
                                                prompt_id: active.prompt_id.clone(),
                                                slot_id: Some(sid.0.clone()),
                                                accepted: true,
                                                display_mask: if idx == 0 {
                                                    apply_journal.clone()
                                                } else {
                                                    String::new()
                                                },
                                                evidence: Vec::new(),
                                            });
                                        }
                                        let submit_mask = if completed {
                                            String::new()
                                        } else {
                                            CoreJournalEntry::TriedOnly {
                                                input: normalized_input,
                                                raw_input: Some(raw_trimmed),
                                            }
                                            .encode()
                                        };
                                        out_events.push(LearnerEventPayload::AttemptSubmitted {
                                            session_id: session_id.clone(),
                                            prompt_id: active.prompt_id.clone(),
                                            completed,
                                            display_mask: submit_mask,
                                            evidence: delta.clone(),
                                        });
                                    } else {
                                        if converted_from_romaji {
                                            typed_echo = Some(normalized_input);
                                        }
                                        out_events.push(LearnerEventPayload::AttemptSubmitted {
                                            session_id: session_id.clone(),
                                            prompt_id: active.prompt_id.clone(),
                                            completed,
                                            display_mask: entry.encode(),
                                            evidence: delta.clone(),
                                        });
                                    }

                                    let code = if completed {
                                        "ATTEMPT_COMPLETED"
                                    } else {
                                        outcome_feedback_code(&turn.outcome)
                                    };
                                    (acc, dup, code, delta, mismatch, nm_hint, nm_ruby)
                                }
                            }
                        }
                    }
                } else {
                    out_events.push(LearnerEventPayload::AttemptSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        completed: false,
                        display_mask: CoreJournalEntry::NoOp.encode(),
                        evidence: Vec::new(),
                    });
                    (
                        false,
                        false,
                        "INCOMPLETE_ATTEMPT",
                        Vec::new(),
                        None,
                        None,
                        None,
                    )
                };

                let completed = active.ready_to_submit();
                let lv = active.session.learner_view();
                let metrics = active.session.metrics();
                let mut before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
                if completed
                    && let Some(&turn_start) = snap.turn_start_level_by_session.get(session_id)
                {
                    before_level.level = before_level.level.min(turn_start);
                }
                let after_level =
                    self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
                let mut view = if completed {
                    let mut raw_closure = map_evidence_for_turn(
                        active.origin_mode,
                        active.srs_update_eligible,
                        pack_meta.map(|m| m.target_lp.as_str()),
                        active.cue_step,
                        evidence_map_to_records(active.session.evidence()),
                    );
                    if let Some(meta) = pack_meta
                        && snap
                            .pedagogy_active_by_session
                            .get(session_id)
                            .is_some_and(|t| t.error_lps.contains(&meta.target_lp))
                    {
                        upsert_lp_evidence(
                            &mut raw_closure,
                            &meta.target_lp,
                            StoreEvidenceKind::UnaidedError,
                        );
                    }
                    let closure_evidence = self.build_closure_evidence(raw_closure);
                    let new_score = snap
                        .total_score
                        .saturating_add(u64::from(metrics.effective_score));
                    let completion_display = if !is_symbolic
                        && let Some(meta) = pack_meta
                    {
                        let (ans_ruby, ans_glosses) = self
                            .build_completion_answer_ruby_and_glosses(
                                meta,
                                &active.session,
                                &lv.placed_fragments,
                            );
                        let completed_text = (!ans_ruby.is_empty()).then(|| {
                            Self::render_completed_sentence_from_ruby(
                                meta,
                                &active.session,
                                &lv.placed_fragments,
                                &ans_ruby,
                            )
                        });
                        Some((completed_text, ans_ruby, ans_glosses))
                    } else {
                        None
                    };
                    let completed_sentence = completion_display
                        .as_ref()
                        .and_then(|(text, _, _)| text.clone())
                        .unwrap_or_else(|| {
                            lv.completed_sentence
                                .unwrap_or_else(|| active.session.render_partial_display())
                        });
                    let mut v = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": active.turn_id,
                        "prompt_id": active.prompt_id,
                        "accepted": true,
                        "completed": true,
                        "status": "completed",
                        "feedback_code": feedback_code,
                        "placed_fragments": lv.placed_fragments,
                        "collapsed_partial": lv.collapsed_partial,
                        "completed_sentence": completed_sentence,
                        "more_needed": false,
                        "one_shot_complete": metrics.one_shot_complete,
                        "iterative_partial_credit": metrics.iterative_partial_credit,
                        "credit_tier": metrics.credit_tier,
                        "credit_bps": metrics.credit_bps,
                        "score_delta": metrics.effective_score,
                        "effective_score": metrics.effective_score,
                        "score": new_score,
                        "recorded_evidence": delta,
                        "closure_evidence": closure_evidence,
                        "reteach": active.reteach,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });
                    if let Some(meta) = pack_meta
                        && let Some(map) = v.as_object_mut()
                    {
                        map.insert("deal_mode".to_owned(), json!(active.effective_deal_mode()));
                        map.insert("scaffolded".to_owned(), json!(active.is_scaffolded()));
                        if !meta.slot_ruby.is_empty() {
                            map.insert(
                                "placed_fragments_ruby".to_owned(),
                                json!(build_placed_fragments_ruby(
                                    &meta.slot_ruby,
                                    &lv.placed_fragments
                                )),
                            );
                        }
                        let (ans_ruby, ans_glosses) = if let Some((_, r, g)) = completion_display {
                            (r, g)
                        } else {
                            self.build_completion_answer_ruby_and_glosses(
                                meta,
                                &active.session,
                                &lv.placed_fragments,
                            )
                        };
                        if !ans_ruby.is_empty() {
                            map.insert("answer_ruby".to_owned(), json!(ans_ruby));
                        }
                        if !ans_glosses.is_empty() {
                            map.insert("answer_glosses".to_owned(), json!(ans_glosses));
                        }
                        if !active.off_target.is_empty() && active.origin_mode != DealMode::Placement
                        {
                            let notes = build_off_target_notes_json(active, meta);
                            if !notes.is_empty() {
                                map.insert("off_target_notes".to_owned(), json!(notes));
                            }
                        }
                    }
                    v
                } else {
                    let mut v = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": active.turn_id,
                        "accepted": accepted,
                        "duplicate_noop": duplicate_noop,
                        "completed": false,
                        "status": if active.in_teach_card { "teaching" } else { "in_progress" },
                        "feedback_code": feedback_code,
                        "placed_fragments": lv.placed_fragments,
                        "collapsed_partial": lv.collapsed_partial,
                        "more_needed": true,
                        "ready_to_submit": false,
                        "score_delta": 0,
                        "score": snap.total_score,
                        "reteach": active.reteach,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });
                    attach_register_fields(&mut v, required_register, active.locked_register());
                    attach_register_mismatch(&mut v, reg_mismatch.as_ref());
                    if let Some(meta) = pack_meta
                        && let Some(map) = v.as_object_mut()
                    {
                        map.insert("deal_mode".to_owned(), json!(active.effective_deal_mode()));
                        map.insert("stage".to_owned(), json!(active.stage_str()));
                        map.insert("scaffolded".to_owned(), json!(active.is_scaffolded()));
                        if active.origin_mode == DealMode::Teach {
                            let example_meta = active
                                .teach_example_id
                                .as_deref()
                                .and_then(|id| self.pack_meta.get(id));
                            map.insert(
                                "teaching".to_owned(),
                                build_teaching_card_json(meta, example_meta),
                            );
                        }
                        if !meta.slot_ruby.is_empty() {
                            map.insert(
                                "placed_fragments_ruby".to_owned(),
                                json!(build_placed_fragments_ruby(
                                    &meta.slot_ruby,
                                    &lv.placed_fragments
                                )),
                            );
                        }
                        if let Some(typed) = typed_echo {
                            map.insert("typed".to_owned(), json!(typed));
                        }
                        if let Some(hint) = near_miss_hint {
                            map.insert("near_miss_hint".to_owned(), json!(hint));
                            if let Some(ruby) = near_miss_hint_ruby {
                                map.insert("near_miss_hint_ruby".to_owned(), json!(ruby));
                            }
                        }
                        if !active.off_target.is_empty() {
                            map.insert(
                                "off_target".to_owned(),
                                build_off_target_json(active, &meta.target_lp),
                            );
                        }
                        if active.origin_mode != DealMode::Placement
                            && !active.in_teach_card
                            && let Some(guidance) = meta.guidance.as_ref()
                        {
                            let gv = walk_guidance_for_active(active, meta, guidance);
                            attach_guidance_fields(map, &gv, None);
                        }
                    }
                    v
                };
                Self::attach_level_transition_fields(
                    &mut view,
                    &before_level,
                    &after_level,
                    completed,
                );
                if completed {
                    self.attach_turn_reward_for_closed_card(
                        snap,
                        session_id,
                        &out_events,
                        &active.prompt_id,
                        server_timestamp_ms,
                        &mut view,
                    );
                }

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionHint { session_id } => {
                if snap
                    .placement
                    .active_run_by_session
                    .get(session_id)
                    .is_some_and(|r| r.active_deal.is_some())
                {
                    return Err(EngineError::InvalidInput(
                        "hints are disabled during placement".to_owned(),
                    ));
                }
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                if let Some(ref active_vocab) = vocab_sess.active {
                    return handle_vocab_hint(
                        &self.vocab_catalog,
                        &edition_str,
                        session_id,
                        self.effective_activity_mode_for_session(vocab_sess),
                        active_vocab,
                        next_session_rev,
                    );
                }
                if vocab_sess.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let mut active = snap
                    .replayed_sessions
                    .get(session_id)
                    .and_then(|s| s.active.as_ref())
                    .cloned()
                    .ok_or_else(|| EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    })?;
                let active = &mut active;
                let pack_meta = self.pack_meta.get(&active.prompt_id);
                if active.in_teach_card {
                    return Err(EngineError::InvalidInput(
                        "begin practice before requesting a hint".to_owned(),
                    ));
                }
                let is_symbolic = self
                    .prompt_spec(&active.prompt_id)
                    .is_some_and(|s| s.fixture_kind == FixtureKind::SymbolicFixture);

                if let Some(meta) = pack_meta
                    && let Some(guidance) = meta.guidance.as_ref()
                {
                    let before = walk_guidance_for_active(active, meta, guidance);
                    let mut out_events = Vec::new();
                    let mut applied = false;
                    let mut applied_cue: Option<WalkCue> = None;

                    if let Some(next_cue) = before.next {
                        match next_cue.kind {
                            WalkCueKind::Lesson => {
                                applied = active.apply_pack_hint();
                                if applied {
                                    out_events.push(LearnerEventPayload::HintIssued {
                                        session_id: session_id.clone(),
                                        prompt_id: active.prompt_id.clone(),
                                        hint_level: active.hints_used,
                                    });
                                    applied_cue = Some(next_cue);
                                }
                            }
                            WalkCueKind::Slot(slot_kind) => {
                                let slot_id = next_cue
                                    .slot_id
                                    .clone()
                                    .expect("slot cue must carry slot_id");
                                let open_slots = active.open_required_slots();
                                let is_last_target = slot_kind == CueKind::Part
                                    && is_last_open_target_slot(guidance, &open_slots, &slot_id);
                                let target_after = active
                                    .session
                                    .evidence()
                                    .get(&GradeLpId::new(meta.target_lp.clone()))
                                    .copied();
                                let already_error_in_turn = snap
                                    .pedagogy_active_by_session
                                    .get(session_id)
                                    .is_some_and(|t| t.error_lps.contains(&meta.target_lp));
                                let reveal_is_miss = is_last_target
                                    && is_non_teach_pack_turn(
                                        active.origin_mode,
                                        active.in_teach_card,
                                        active.reteach,
                                    )
                                    && active.session.status() != SessionStatus::Abstained
                                    && active.srs_update_eligible
                                    && !already_error_in_turn
                                    && !matches!(
                                        target_after,
                                        Some(
                                            GradeEvidenceKind::UnaidedCorrect
                                                | GradeEvidenceKind::UnaidedError
                                        )
                                    );
                                let sid = SlotId(slot_id.clone());
                                let _ = active.session.apply_hint(&sid);
                                active.hinted_slots.insert(sid.clone());
                                active.shown_cues.insert((sid, slot_kind));
                                active.hints_used += 1;
                                applied = true;

                                let evidence = if reveal_is_miss {
                                    vec![LpEvidenceRecord {
                                        lp_id: meta.target_lp.clone(),
                                        kind: StoreEvidenceKind::UnaidedError,
                                    }]
                                } else {
                                    Vec::new()
                                };
                                out_events.push(LearnerEventPayload::AttemptApplied {
                                    session_id: session_id.clone(),
                                    prompt_id: active.prompt_id.clone(),
                                    slot_id: None,
                                    accepted: false,
                                    display_mask: CoreJournalEntry::Nudge {
                                        slot_id,
                                        kind: slot_kind,
                                    }
                                    .encode(),
                                    evidence,
                                });
                                out_events.push(LearnerEventPayload::HintIssued {
                                    session_id: session_id.clone(),
                                    prompt_id: active.prompt_id.clone(),
                                    hint_level: active.hints_used,
                                });
                                applied_cue = Some(next_cue);
                            }
                        }
                    }

                    if !applied {
                        out_events.push(LearnerEventPayload::AttemptApplied {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            slot_id: None,
                            accepted: false,
                            display_mask: CoreJournalEntry::NoOp.encode(),
                            evidence: Vec::new(),
                        });
                    }

                    let hint_level = active.hints_used;
                    let cue_code = if applied {
                        format!("HINT_LEVEL_{hint_level}")
                    } else {
                        "NO_MORE_HINTS".to_owned()
                    };
                    let ready = active.ready_to_submit();
                    let after = walk_guidance_for_active(active, meta, guidance);
                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": active.turn_id,
                        "hint_level": hint_level,
                        "hint_applied": applied,
                        "cue_code": cue_code,
                        "status": if ready { "ready_to_submit" } else { "in_progress" },
                        "collapsed_partial": active.session.render_collapsed_partial(),
                        "more_needed": !ready,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });
                    if let Some(map) = view.as_object_mut() {
                        attach_guidance_fields(map, &after, applied_cue.as_ref());
                        if !ready && !active.off_target.is_empty() {
                            map.insert(
                                "off_target".to_owned(),
                                build_off_target_json(active, &meta.target_lp),
                            );
                        }
                    }

                    return Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    });
                }

                let applied = if pack_meta.is_some() {
                    active.apply_pack_hint()
                } else {
                    active.apply_next_hint()
                };
                let hint_level = active.hints_used;
                let cue_code = if applied {
                    format!("HINT_LEVEL_{hint_level}")
                } else {
                    "NO_MORE_HINTS".to_owned()
                };
                let ready = active.ready_to_submit();

                let out_events = if applied {
                    vec![LearnerEventPayload::HintIssued {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        hint_level,
                    }]
                } else {
                    // `kg-store::commit_command` requires at least one domain event.
                    vec![LearnerEventPayload::AttemptApplied {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        slot_id: None,
                        accepted: false,
                        display_mask: CoreJournalEntry::NoOp.encode(),
                        evidence: Vec::new(),
                    }]
                };

                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": active.turn_id,
                    "hint_level": hint_level,
                    "hint_applied": applied,
                    "cue_code": cue_code,
                    "status": if ready { "ready_to_submit" } else { "in_progress" },
                    "collapsed_partial": active.session.render_collapsed_partial(),
                    "more_needed": !ready,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                if let Some(meta) = pack_meta
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert(
                        "hints_exhausted".to_owned(),
                        json!(active.hints_used > 0 || !applied),
                    );
                    if active.hints_used > 0 {
                        map.insert("hint_cues".to_owned(), json!([meta.hint]));
                        if let Some(ruby) = &meta.hint_ruby
                            && !ruby.is_empty()
                        {
                            map.insert("hint_cues_ruby".to_owned(), json!([ruby]));
                        }
                    }
                    if applied {
                        map.insert("hint_text".to_owned(), json!(meta.hint));
                        if let Some(ruby) = &meta.hint_ruby
                            && !ruby.is_empty()
                        {
                            map.insert("hint_ruby".to_owned(), json!(ruby));
                        }
                    }
                    if !ready && !active.off_target.is_empty() {
                        map.insert(
                            "off_target".to_owned(),
                            build_off_target_json(active, &meta.target_lp),
                        );
                    }
                }

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::SessionGiveUp {
                session_id,
                move_on,
            } => {
                if snap
                    .placement
                    .active_run_by_session
                    .get(session_id)
                    .is_some_and(|r| r.active_deal.is_some())
                {
                    return self.handle_placement_give_up(
                        snap,
                        session_id,
                        next_session_rev,
                        server_timestamp_ms,
                    );
                }
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                if let Some(ref active_vocab) = vocab_sess.active {
                    let mut out = handle_vocab_give_up(
                        &self.vocab_catalog,
                        &edition_str,
                        session_id,
                        self.effective_activity_mode_for_session(vocab_sess),
                        active_vocab,
                        next_session_rev,
                    )?;
                    let after_level =
                        self.level_after_events(snap, session_id, &out.events, server_timestamp_ms);
                    if let Some(map) = out.view.as_object_mut() {
                        map.insert("score".to_owned(), json!(snap.total_score));
                        map.insert("reteach".to_owned(), json!(false));
                    }
                    Self::attach_level_fields(&mut out.view, &after_level);
                    self.attach_turn_reward_for_closed_card(
                        snap,
                        session_id,
                        &out.events,
                        &active_vocab.vocab_item_id,
                        server_timestamp_ms,
                        &mut out.view,
                    );
                    return Ok(out);
                }
                if vocab_sess.last_deal_was_vocab {
                    return Err(EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    });
                }
                let mut active = snap
                    .replayed_sessions
                    .get(session_id)
                    .and_then(|s| s.active.as_ref())
                    .cloned()
                    .ok_or_else(|| EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    })?;
                let active = &mut active;
                let pack_meta = self.pack_meta.get(&active.prompt_id);
                let is_symbolic = self
                    .prompt_spec(&active.prompt_id)
                    .is_some_and(|s| s.fixture_kind == FixtureKind::SymbolicFixture);

                let is_move_on = *move_on
                    && !active.off_target.is_empty()
                    && active.origin_mode != DealMode::Placement;

                let before = active.session.evidence().clone();
                let _ = active.session.give_up();
                let after = active.session.evidence();
                let target_lp = pack_meta.map(|m| m.target_lp.as_str());
                let mut delta = map_evidence_for_turn(
                    active.origin_mode,
                    active.srs_update_eligible,
                    target_lp,
                    active.cue_step,
                    evidence_delta(&before, after),
                );
                let mut raw_closure = map_evidence_for_turn(
                    active.origin_mode,
                    active.srs_update_eligible,
                    target_lp,
                    active.cue_step,
                    evidence_map_to_records(after),
                );
                if let Some(meta) = pack_meta {
                    let target_grade_lp = GradeLpId::new(meta.target_lp.clone());
                    let target_after = after.get(&target_grade_lp).copied();
                    let already_error_in_turn = snap
                        .pedagogy_active_by_session
                        .get(session_id)
                        .is_some_and(|t| t.error_lps.contains(&meta.target_lp));
                    let lever1_applies = is_non_teach_pack_turn(
                        active.origin_mode,
                        active.in_teach_card,
                        active.reteach,
                    ) && !is_move_on
                        && active.session.status() != SessionStatus::Abstained
                        && active.srs_update_eligible
                        && !already_error_in_turn
                        && !matches!(
                            target_after,
                            Some(
                                GradeEvidenceKind::UnaidedCorrect | GradeEvidenceKind::UnaidedError
                            )
                        );
                    if lever1_applies {
                        upsert_lp_evidence(
                            &mut delta,
                            &meta.target_lp,
                            StoreEvidenceKind::UnaidedError,
                        );
                        upsert_lp_evidence(
                            &mut raw_closure,
                            &meta.target_lp,
                            StoreEvidenceKind::UnaidedError,
                        );
                    }
                }
                let closure_evidence = self.build_closure_evidence(raw_closure);

                let out_events = if is_move_on {
                    vec![
                        LearnerEventPayload::AttemptSubmitted {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            completed: false,
                            display_mask: CoreJournalEntry::MovedOn.encode(),
                            evidence: Vec::new(),
                        },
                        LearnerEventPayload::PromptGivenUp {
                            session_id: session_id.clone(),
                            prompt_id: active.prompt_id.clone(),
                            evidence: delta.clone(),
                        },
                    ]
                } else {
                    vec![LearnerEventPayload::PromptGivenUp {
                        session_id: session_id.clone(),
                        prompt_id: active.prompt_id.clone(),
                        evidence: delta.clone(),
                    }]
                };

                let tried_attempts_raw: Vec<String> = active
                    .tried_attempts
                    .iter()
                    .map(|rec| rec.raw_input.clone())
                    .collect();
                let attempt_diffs =
                    self.build_attempt_diffs_for_turn(&active.prompt_id, &active.tried_attempts);

                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": active.turn_id,
                    "prompt_id": active.prompt_id,
                    "given_up": true,
                    "status": if is_move_on { "moved_on" } else { "given_up" },
                    "feedback_code": if is_move_on { "ATTEMPT_MOVED_ON" } else { "ATTEMPT_GIVEN_UP" },
                    "score_delta": 0,
                    "score": snap.total_score,
                    "recorded_evidence": delta,
                    "closure_evidence": closure_evidence,
                    "tried_attempts": tried_attempts_raw,
                    "attempt_diffs": attempt_diffs,
                    "reteach": active.reteach,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                if let Some(meta) = pack_meta
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert("deal_mode".to_owned(), json!(active.effective_deal_mode()));
                    if !is_move_on {
                        map.insert("accepted_answer".to_owned(), json!(meta.answer));
                        if !meta.answer_ruby.is_empty() {
                            map.insert("answer_ruby".to_owned(), json!(meta.answer_ruby));
                        }
                        if !meta.answer_glosses.is_empty() {
                            map.insert("answer_glosses".to_owned(), json!(meta.answer_glosses));
                        }
                        if active.origin_mode == DealMode::Teach {
                            let example_meta = active
                                .teach_example_id
                                .as_deref()
                                .and_then(|id| self.pack_meta.get(id));
                            map.insert(
                                "teaching".to_owned(),
                                build_teaching_card_json(meta, example_meta),
                            );
                        }
                        if !active.off_target.is_empty() && active.origin_mode != DealMode::Placement
                        {
                            let notes = build_off_target_notes_json(active, meta);
                            if !notes.is_empty() {
                                map.insert("off_target_notes".to_owned(), json!(notes));
                            }
                        }
                    }
                }
                let after_level =
                    self.level_after_events(snap, session_id, &out_events, server_timestamp_ms);
                Self::attach_level_fields(&mut view, &after_level);
                self.attach_turn_reward_for_closed_card(
                    snap,
                    session_id,
                    &out_events,
                    &active.prompt_id,
                    server_timestamp_ms,
                    &mut view,
                );

                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::FeedbackSubmit {
                session_id,
                turn_id,
                prompt_id: _,
                kind,
                note: _,
            } if turn_id.as_deref().is_some_and(|tid| {
                snap.placement
                    .active_run_by_session
                    .get(session_id)
                    .is_some_and(|r| {
                        r.active_deal.as_ref().is_some_and(|d| d.turn_id == tid)
                            || r.closed_turns.contains_key(tid)
                    })
            }) =>
            {
                let mut run = snap
                    .placement
                    .active_run_by_session
                    .get(session_id)
                    .cloned()
                    .ok_or_else(|| EngineError::InvalidInput("unknown turn_id".to_owned()))?;
                let tid = turn_id.as_deref().unwrap_or("");
                let ticket_id = format!("tkt_{tid}_{server_timestamp_ms}");
                if let Some(deal) = run.active_deal.clone()
                    && deal.turn_id == tid
                {
                    let mut out_events = Vec::new();
                    let abstained = *kind == FeedbackKind::UnseenAltChallenge;
                    let comp = if abstained {
                        self.finalize_placement_turn(
                            &mut run,
                            &deal,
                            PlacementEvidenceKind::PlacementAbstain,
                            session_id,
                            &mut out_events,
                        )
                    } else {
                        None
                    };
                    out_events.push(LearnerEventPayload::FeedbackSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: deal.prompt_or_vocab_id,
                        kind: kind.as_str().to_owned(),
                        ticket_id: ticket_id.clone(),
                        evidence: Vec::new(),
                    });
                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": tid,
                        "deal_mode": DealMode::Placement,
                        "kind": kind,
                        "ticket_id": ticket_id,
                        "neutral_abstain_recorded": abstained,
                        "abstained": abstained,
                        "placement": Self::build_placement_status_json(
                            comp.is_none().then_some(&run),
                            comp.as_ref(),
                        ),
                        "symbolic_fixture": self.is_all_symbolic(),
                        "rubric_points": 0,
                    });
                    if comp.is_some() {
                        let before_level = self.compute_level_breakdown_for_snapshot(snap).progress;
                        let after_level = self.level_after_events(
                            snap,
                            session_id,
                            &out_events,
                            server_timestamp_ms,
                        );
                        Self::attach_level_transition_fields(
                            &mut view,
                            &before_level,
                            &after_level,
                            true,
                        );
                    }
                    if abstained && let Some(map) = view.as_object_mut() {
                        map.insert("turn_reward".to_owned(), Value::Null);
                    }
                    return Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    });
                }
                let pid = run
                    .closed_turns
                    .get(tid)
                    .cloned()
                    .ok_or_else(|| EngineError::InvalidInput("unknown turn_id".to_owned()))?;
                let out_events = vec![LearnerEventPayload::FeedbackSubmitted {
                    session_id: session_id.clone(),
                    prompt_id: pid,
                    kind: kind.as_str().to_owned(),
                    ticket_id: ticket_id.clone(),
                    evidence: Vec::new(),
                }];
                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "turn_id": tid,
                    "deal_mode": DealMode::Placement,
                    "kind": kind,
                    "ticket_id": ticket_id,
                    "neutral_abstain_recorded": *kind == FeedbackKind::UnseenAltChallenge,
                    "abstained": false,
                    "symbolic_fixture": self.is_all_symbolic(),
                    "rubric_points": 0,
                });
                Ok(EngineOutput {
                    content_edition: edition_str,
                    events: out_events,
                    view,
                })
            }

            EngineCommand::FeedbackSubmit {
                session_id,
                turn_id,
                prompt_id,
                kind,
                note,
            } => {
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                if let Some(tid) = turn_id
                    && let Some(ref active_vocab) = vocab_sess.active
                    && active_vocab.turn_id == *tid
                {
                    let mut out = handle_vocab_feedback(
                        &self.vocab_catalog,
                        &edition_str,
                        session_id,
                        self.effective_activity_mode_for_session(vocab_sess),
                        active_vocab,
                        tid,
                        *kind,
                        next_session_rev,
                        server_timestamp_ms,
                    )?;
                    if out.view.get("abstained").and_then(Value::as_bool) == Some(true) {
                        self.attach_turn_reward_for_closed_card(
                            snap,
                            session_id,
                            &out.events,
                            &active_vocab.vocab_item_id,
                            server_timestamp_ms,
                            &mut out.view,
                        );
                    }
                    return Ok(out);
                }
                let is_symbolic = self.is_all_symbolic();
                let replayed = snap.replayed_sessions.get(session_id);

                if let Some(tid) = turn_id {
                    let (resolved_prompt_id, is_closed) = replayed
                        .and_then(|r| r.turns.get(tid.as_str()))
                        .cloned()
                        .ok_or_else(|| EngineError::InvalidInput("unknown turn_id".to_owned()))?;
                    let ticket_id = format!("tkt_{tid}_{server_timestamp_ms}");

                    let (evidence, abstained) = if *kind == FeedbackKind::UnseenAltChallenge {
                        if !is_closed
                            && let Some(active) = replayed.and_then(|r| r.active.as_ref())
                            && active.turn_id == *tid
                        {
                            let mut active = active.clone();
                            let before = active.session.evidence().clone();
                            let _ = active.session.challenge_unseen_alt(note.as_deref());
                            let after = active.session.evidence();
                            let delta = evidence_delta(&before, after);
                            (delta, true)
                        } else if let Some((lat, _)) = self.lattices.get(&resolved_prompt_id) {
                            let ev = lat
                                .all_target_lps()
                                .into_iter()
                                .map(|lp| LpEvidenceRecord {
                                    lp_id: lp.0,
                                    kind: StoreEvidenceKind::AbstainUnseenAlt,
                                })
                                .collect();
                            (ev, false)
                        } else {
                            (Vec::new(), false)
                        }
                    } else {
                        (Vec::new(), false)
                    };

                    let reward_prompt_id = resolved_prompt_id.clone();
                    let out_events = vec![LearnerEventPayload::FeedbackSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: resolved_prompt_id,
                        kind: kind.as_str().to_owned(),
                        ticket_id: ticket_id.clone(),
                        evidence,
                    }];

                    let mut view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "turn_id": tid,
                        "kind": kind,
                        "ticket_id": ticket_id,
                        "neutral_abstain_recorded": *kind == FeedbackKind::UnseenAltChallenge,
                        "abstained": abstained,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });
                    if abstained {
                        self.attach_turn_reward_for_closed_card(
                            snap,
                            session_id,
                            &out_events,
                            &reward_prompt_id,
                            server_timestamp_ms,
                            &mut view,
                        );
                    }

                    Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    })
                } else {
                    let pid = prompt_id.as_deref().ok_or_else(|| {
                        EngineError::InvalidInput("turn_id or prompt_id is required".to_owned())
                    })?;
                    let is_currently_active = replayed
                        .and_then(|r| r.active.as_ref())
                        .is_some_and(|a| a.prompt_id == pid);
                    // Never resolve an active prompt by caller-supplied `prompt_id` (no oracle).
                    let evidence = if *kind == FeedbackKind::UnseenAltChallenge
                        && !is_currently_active
                        && replayed.is_some_and(|r| r.has_closed_prompt(pid))
                        && let Some((lat, _)) = self.lattices.get(pid)
                    {
                        lat.all_target_lps()
                            .into_iter()
                            .map(|lp| LpEvidenceRecord {
                                lp_id: lp.0,
                                kind: StoreEvidenceKind::AbstainUnseenAlt,
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };

                    let ticket_id = format!("tkt_{pid}_{server_timestamp_ms}");
                    let out_events = vec![LearnerEventPayload::FeedbackSubmitted {
                        session_id: session_id.clone(),
                        prompt_id: pid.to_owned(),
                        kind: kind.as_str().to_owned(),
                        ticket_id: ticket_id.clone(),
                        evidence,
                    }];

                    let view = json!({
                        "session_id": session_id,
                        "session_rev": next_session_rev,
                        "kind": kind,
                        "ticket_id": ticket_id,
                        "neutral_abstain_recorded": *kind == FeedbackKind::UnseenAltChallenge,
                        "abstained": false,
                        "symbolic_fixture": is_symbolic,
                        "rubric_points": 0,
                    });

                    Ok(EngineOutput {
                        content_edition: edition_str,
                        events: out_events,
                        view,
                    })
                }
            }

            EngineCommand::SessionPrefetchBatch {
                session_id,
                count,
                after_batch_id,
            } => self.handle_prefetch_batch(
                projection,
                snap,
                session_id,
                *count,
                after_batch_id.as_deref(),
                next_session_rev,
                server_timestamp_ms,
            ),

            EngineCommand::SessionFlushBatch {
                session_id,
                actions,
            } => self.handle_flush_batch(
                projection,
                snap,
                session_id,
                actions,
                next_session_rev,
                server_timestamp_ms,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefetch_vocab_card_json(
        &self,
        card_idx: usize,
        spec: &VocabItemSpec,
        deal_mode: Option<&str>,
        srs_update_eligible: bool,
        stop_cue: bool,
    ) -> Value {
        let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
        let confusables: Vec<Value> = spec
            .confusables
            .iter()
            .map(|c| {
                json!({
                    "sibling_lp_id": c.sibling_lp_id,
                    "accepted_surfaces": c.accepted_surfaces,
                })
            })
            .collect();
        let vocab_spec = json!({
            "quiz_kind": spec.quiz_kind,
            "accepted_surfaces": spec.accepted_surfaces,
            "accepted_readings": spec.accepted_readings,
            "confusables": confusables,
        });
        let answer_glosses = (!is_symbolic).then(|| vocab_answer_glosses(spec));
        json!({
            "card_idx": card_idx,
            "prompt_id": spec.vocab_item_id.as_str(),
            "activity_channel": EvidenceChannel::VocabStandalone,
            "deal_mode": deal_mode.unwrap_or("review"),
            "reteach": false,
            "scaffolded": false,
            "srs_update_eligible": srs_update_eligible,
            "stop_cue": stop_cue,
            "band": spec.band,
            "fixture_kind": spec.fixture_kind,
            "prompt_token": spec.prompt_token,
            "vocab_quiz_kind": spec.quiz_kind,
            "hints": vocab_cues(spec),
            "vocab_spec": vocab_spec,
            "accepted_answer": spec.canonical_display,
            "canonical_reading": canonical_vocab_reading(spec),
            "answer_ruby": vocab_answer_ruby(spec, is_symbolic),
            "answer_glosses": answer_glosses,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefetch_sentence_card_json(
        &self,
        card_idx: usize,
        prompt_id: &str,
        spec: &PromptSpec,
        deal_mode: DealMode,
        reteach: bool,
        srs_update_eligible: bool,
        stop_cue: bool,
        teach_example_id: Option<&str>,
    ) -> Value {
        let pack_meta = self.pack_meta.get(prompt_id);
        let prompt = pack_meta
            .map(|m| m.prompt.as_str())
            .unwrap_or(spec.prompt_token.as_str());
        let required_register = self.required_register_str(prompt_id);
        let example_meta = teach_example_id.and_then(|id| self.pack_meta.get(id));
        let teaching = if deal_mode == DealMode::Teach {
            pack_meta.map(|m| build_teaching_card_json(m, example_meta))
        } else {
            None
        };
        let support = if deal_mode == DealMode::Teach {
            pack_meta.map(|m| m.support.clone()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let hints: Vec<Value> = pack_meta
            .filter(|m| !m.hint.is_empty())
            .map(|m| {
                vec![json!({
                    "text": m.hint,
                    "ruby": m.hint_ruby,
                })]
            })
            .unwrap_or_default();
        let lattice = self.lattices.get(prompt_id).map(|(lat, _)| lat);
        let slot_host_partials = self
            .host_partials
            .get(prompt_id)
            .cloned()
            .unwrap_or_default();
        let sentence_alternatives = self
            .sentence_alternatives
            .get(prompt_id)
            .cloned()
            .unwrap_or_default();
        let slot_ruby = pack_meta.map(|m| &m.slot_ruby);
        let near_miss_hints = pack_meta.map(|m| &m.near_miss_hints);
        let near_miss_hints_ruby = pack_meta.map(|m| &m.near_miss_hints_ruby);
        let off_target_notes = (deal_mode != DealMode::Placement)
            .then(|| pack_meta.map(|m| &m.off_target_notes))
            .flatten();
        let off_target_notes_ruby = (deal_mode != DealMode::Placement)
            .then(|| pack_meta.map(|m| &m.off_target_notes_ruby))
            .flatten();
        let accepted_answer = pack_meta.map(|m| m.answer.as_str());
        let answer_ruby = pack_meta.map(|m| &m.answer_ruby);
        let answer_glosses = pack_meta.map(|m| &m.answer_glosses);
        let guidance = (deal_mode != DealMode::Placement)
            .then(|| pack_meta.and_then(|m| m.guidance.as_ref()))
            .flatten();

        json!({
            "card_idx": card_idx,
            "prompt_id": prompt_id,
            "activity_channel": EvidenceChannel::SentenceProduction,
            "deal_mode": deal_mode,
            "reteach": reteach,
            "scaffolded": deal_mode == DealMode::Teach,
            "srs_update_eligible": srs_update_eligible,
            "stop_cue": stop_cue,
            "band": spec.band,
            "fixture_kind": spec.fixture_kind,
            "prompt": prompt,
            "required_register": required_register,
            "teaching": teaching,
            "support": support,
            "hints": hints,
            "guidance": guidance,
            "lattice": lattice,
            "target_lp": pack_meta.map(|m| m.target_lp.as_str()),
            "slot_host_partials": slot_host_partials,
            "sentence_alternatives": sentence_alternatives,
            "slot_ruby": slot_ruby,
            "near_miss_hints": near_miss_hints,
            "near_miss_hints_ruby": near_miss_hints_ruby,
            "off_target_notes": off_target_notes,
            "off_target_notes_ruby": off_target_notes_ruby,
            "accepted_answer": accepted_answer,
            "answer_ruby": answer_ruby,
            "answer_glosses": answer_glosses,
            "vocab_spec": Value::Null,
        })
    }

    fn apply_synthetic_provisional_events(
        &self,
        prov_snap: &mut CachedReplaySnapshot,
        session_id: &str,
        out_events: &[LearnerEventPayload],
        synth_ts: i64,
    ) {
        let base_seq = prov_snap.last_seq.saturating_add(1);
        let synthetic: Vec<StoredEvent> = out_events
            .iter()
            .enumerate()
            .map(|(idx, payload)| StoredEvent {
                seq: base_seq.saturating_add(idx as u64),
                profile_id: prov_snap.profile_id.clone(),
                session_id: session_id.to_owned(),
                session_rev: 0,
                request_id: Uuid::nil(),
                server_timestamp_ms: synth_ts,
                content_edition: self.content_edition().to_owned(),
                payload: payload.clone(),
            })
            .collect();
        self.apply_events_to_snapshot(prov_snap, &synthetic);
        if let Some(last) = synthetic.last() {
            prov_snap.last_seq = last.seq;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn provisionally_complete_vocab_card(
        &self,
        prov_snap: &mut CachedReplaySnapshot,
        session_id: &str,
        edition_str: &str,
        session_exists_prov: &mut bool,
        effective_mode: StudyActivityMode,
        next_session_rev: u64,
        spec: &VocabItemSpec,
        deal_mode: Option<&str>,
        optional_practice: bool,
        srs_update_eligible: bool,
        selection_reason: Option<&str>,
        consolidation_reason: Option<&str>,
        next_vocab_tail_cursor: Option<TailFairnessCursor>,
        synth_ts: i64,
    ) -> Result<(), EngineError> {
        let vocab_served_in_session = prov_snap
            .vocab_replay
            .sessions
            .get(session_id)
            .map_or(0, |s| s.vocab_served_in_session);
        let deal_out = handle_vocab_next_spec_for_served_count(
            spec,
            edition_str,
            session_id,
            *session_exists_prov,
            SessionMode::Practice,
            effective_mode,
            vocab_served_in_session,
            next_session_rev,
            deal_mode,
            optional_practice,
            srs_update_eligible,
            selection_reason,
            consolidation_reason,
            next_vocab_tail_cursor,
        );
        *session_exists_prov = true;
        let turn_id = format!("vturn_{}", vocab_served_in_session + 1);
        let grade_out = handle_vocab_input(
            &self.vocab_catalog,
            edition_str,
            session_id,
            effective_mode,
            &crate::vocab_rpc::ActiveRpcVocabTurn {
                turn_id,
                vocab_item_id: spec.vocab_item_id.as_str().to_owned(),
                quiz_kind: spec.quiz_kind,
                deal_mode: deal_mode.map(ToOwned::to_owned),
                optional_practice,
                srs_update_eligible,
                hints_used: 0,
                hint_cues: Vec::new(),
                had_error: false,
                primary_recorded: false,
                tried_attempts: Vec::new(),
            },
            spec.accepted_readings
                .first()
                .or_else(|| spec.accepted_surfaces.first())
                .map(String::as_str)
                .unwrap_or(""),
            next_session_rev,
            None,
            false,
        )?;
        let mut step_events = deal_out.events;
        step_events.extend(grade_out.events);
        self.apply_synthetic_provisional_events(prov_snap, session_id, &step_events, synth_ts);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn provisionally_complete_sentence_card(
        &self,
        prov_snap: &mut CachedReplaySnapshot,
        session_id: &str,
        edition_str: &str,
        session_exists_prov: &mut bool,
        prompt_id: &str,
        chosen_spec: &PromptSpec,
        deal_mode: DealMode,
        selection_reason: SelectionReason,
        consolidation_reason: Option<ConsolidationReason>,
        srs_update_eligible: bool,
        stop_cue: bool,
        reteach: bool,
        next_tail_cursor: Option<TailFairnessCursor>,
        teach_example_id: Option<&str>,
        synth_ts: i64,
    ) {
        let target_lp_ids = self
            .lattices
            .get(prompt_id)
            .map(|(lat, _)| {
                lat.all_target_lps()
                    .into_iter()
                    .map(|lp| lp.0)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let is_symbolic = chosen_spec.fixture_kind == FixtureKind::SymbolicFixture;
        let evidence_kind = if !srs_update_eligible {
            StoreEvidenceKind::ExposedOnly
        } else if deal_mode == DealMode::Teach {
            StoreEvidenceKind::AssistedOrHint
        } else {
            StoreEvidenceKind::UnaidedCorrect
        };
        let completion_evidence: Vec<LpEvidenceRecord> = target_lp_ids
            .iter()
            .map(|lp| LpEvidenceRecord {
                lp_id: lp.clone(),
                kind: evidence_kind,
            })
            .collect();

        let mut step_events = Vec::new();
        if !*session_exists_prov {
            step_events.push(LearnerEventPayload::SessionStarted {
                session_id: session_id.to_owned(),
                content_edition: edition_str.to_owned(),
            });
            *session_exists_prov = true;
        }
        step_events.push(LearnerEventPayload::PromptAssigned {
            session_id: session_id.to_owned(),
            prompt_id: prompt_id.to_owned(),
            target_lp_ids,
            is_symbolic_fixture: is_symbolic,
        });
        if self.pack_meta.contains_key(prompt_id)
            && let Some(ref sha256) = self.pack_sha256
        {
            step_events.push(LearnerEventPayload::PreviewCommand {
                session_id: session_id.to_owned(),
                pack_sha256: sha256.clone(),
                action: CORE_DEAL_ACTION.to_owned(),
                argument: Some(deal_mode.as_str().to_owned()),
            });
        }
        let selection_meta = SelectionMetaRecord {
            reason: selection_reason,
            early_consolidation_reason: consolidation_reason,
            deal_mode: self.pack_meta.contains_key(prompt_id).then_some(deal_mode),
            srs_update_eligible,
            stop_cue,
            reteach,
            next_tail_cursor,
            teach_example_id: teach_example_id.map(ToOwned::to_owned),
        };
        if let Some(encoded_meta) = selection_meta.encode() {
            step_events.push(LearnerEventPayload::PreviewCommand {
                session_id: session_id.to_owned(),
                pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                action: CORE_SELECTION_META_ACTION.to_owned(),
                argument: Some(encoded_meta),
            });
        }
        step_events.push(LearnerEventPayload::AttemptSubmitted {
            session_id: session_id.to_owned(),
            prompt_id: prompt_id.to_owned(),
            completed: true,
            display_mask: String::new(),
            evidence: completion_evidence,
        });

        self.apply_synthetic_provisional_events(prov_snap, session_id, &step_events, synth_ts);
    }

    fn restore_committed_pack_eligibility(
        &self,
        prov_snap: &mut CachedReplaySnapshot,
        committed_snap: &CachedReplaySnapshot,
    ) {
        prov_snap.known_mask = committed_snap.known_mask.clone();
        prov_snap.pack_eligibility_stale = committed_snap.pack_eligibility_stale;
        prov_snap.eligible_pack_prompt_count = committed_snap.eligible_pack_prompt_count;
        prov_snap.eligible_pack_by_anchor_no_prereq =
            committed_snap.eligible_pack_by_anchor_no_prereq.clone();
        prov_snap.eligible_pack_by_anchor_with_prereq =
            committed_snap.eligible_pack_by_anchor_with_prereq.clone();
    }

    fn select_vocab_early_consolidation(
        &self,
        snap: &CachedReplaySnapshot,
        vocab_sess: &VocabSessionState,
        server_timestamp_ms: i64,
        excluded_lps: &BTreeSet<String>,
    ) -> Option<(&VocabItemSpec, ConsolidationReason)> {
        let eligible = self.vocab_catalog.eligible_items();
        let dual = &snap.replayed_dual.dual;
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let len = eligible.len();
        if len == 0 {
            return None;
        }
        let shift = (self.seed.value() % (len as u64)) as usize;

        let mut active_specs: Vec<(u64, ScheduleClockTick, usize, &VocabItemSpec)> = Vec::new();
        let mut fallback_spec: Option<(usize, &VocabItemSpec)> = None;
        for (idx, spec) in eligible.iter().copied().enumerate() {
            let lp_id = spec.lp_id.as_str();
            if excluded_lps.contains(lp_id) {
                continue;
            }
            let rot_idx = (idx + len - shift) % len;
            if let Some(rec) = dual.standalone_record(lp_id) {
                let last_turn = vocab_sess
                    .last_vocab_turn_by_lp
                    .get(lp_id)
                    .copied()
                    .unwrap_or(0);
                active_specs.push((last_turn, rec.last_review_at, rot_idx, spec));
            } else if fallback_spec
                .as_ref()
                .is_none_or(|(best_rot, _)| rot_idx < *best_rot)
            {
                fallback_spec = Some((rot_idx, spec));
            }
        }
        if let Some((_, last_rev, _, spec)) = active_specs.into_iter().min_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        }) {
            let elapsed = now.elapsed_secs_since(last_rev);
            let reason = if elapsed < self.selector_config.t_min_same_day_secs {
                ConsolidationReason::CooldownRefresh
            } else {
                ConsolidationReason::VoluntaryRefresh
            };
            return Some((spec, reason));
        }
        fallback_spec.map(|(_, spec)| (spec, ConsolidationReason::ExposureOnlyWhilePaused))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefetch_batch_pass(
        &self,
        projection: &ProfileProjection,
        snap: &CachedReplaySnapshot,
        committed_known_lps: &BTreeSet<String>,
        session_id: &str,
        edition_str: &str,
        target_count: usize,
        after_batch_id: Option<&str>,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<PrefetchBatchDraft, EngineError> {
        let mut prov_snap = snap.clone();
        let default_vocab_sess = VocabSessionState::default();
        let effective_mode = self.effective_activity_mode_for_session(
            prov_snap
                .vocab_replay
                .sessions
                .get(session_id)
                .unwrap_or(&default_vocab_sess),
        );
        let mut session_exists_prov = projection.sessions.contains_key(session_id);

        let mut cards: Vec<Value> = Vec::with_capacity(target_count);
        let mut issued_cards: Vec<IssuedPrefetchCard> = Vec::with_capacity(target_count);
        let mut batch_seen_lps: BTreeSet<String> = BTreeSet::new();
        let mut last_lp_id: Option<String> = None;
        let mut serialized_bytes: usize = 1024;
        let mut prev_stop_cue = false;
        let mut had_unclosed_prev = false;
        let mut zero_content_status: Option<&'static str> = None;

        if let Some(prev_id) = after_batch_id
            && let Some(prev_batch) = snap
                .issued_batches_by_session
                .get(session_id)
                .and_then(|queue| queue.iter().find(|b| b.batch_id == prev_id))
        {
            for prev_card in prev_batch
                .cards
                .iter()
                .filter(|c| !prev_batch.closed_card_indices.contains(&c.card_idx))
            {
                if prev_card.is_vocab {
                    if let Ok(vid) = VocabItemId::new(&prev_card.prompt_id)
                        && let Some(spec) = self.vocab_catalog.find(&vid)
                    {
                        let lp_id = spec.lp_id.as_str().to_owned();
                        self.provisionally_complete_vocab_card(
                            &mut prov_snap,
                            session_id,
                            edition_str,
                            &mut session_exists_prov,
                            effective_mode,
                            next_session_rev,
                            spec,
                            prev_card.deal_mode.as_deref(),
                            prev_card.optional_practice,
                            prev_card.srs_update_eligible,
                            prev_card.selection_reason.as_deref(),
                            prev_card.consolidation_reason.as_deref(),
                            prev_card.next_tail_cursor,
                            server_timestamp_ms,
                        )?;
                        // Never expand known_lps from provisional/unclosed prefetch cards (#1619).
                        self.restore_committed_pack_eligibility(&mut prov_snap, snap);
                        batch_seen_lps.insert(lp_id.clone());
                        last_lp_id = Some(lp_id);
                        had_unclosed_prev = true;
                    }
                } else if let Some(chosen_spec) = self.prompt_spec(&prev_card.prompt_id) {
                    let target_lp = chosen_spec.anchor_lp.as_str().to_owned();
                    let deal_mode = prev_card
                        .deal_mode
                        .as_deref()
                        .and_then(DealMode::parse)
                        .unwrap_or(DealMode::Practice);
                    let selection_reason = prev_card
                        .selection_reason
                        .as_deref()
                        .map(SelectionReason::parse)
                        .unwrap_or(SelectionReason::None);
                    let consolidation_reason = prev_card
                        .consolidation_reason
                        .as_deref()
                        .and_then(parse_consolidation_reason);
                    self.provisionally_complete_sentence_card(
                        &mut prov_snap,
                        session_id,
                        edition_str,
                        &mut session_exists_prov,
                        &prev_card.prompt_id,
                        chosen_spec,
                        deal_mode,
                        selection_reason,
                        consolidation_reason,
                        prev_card.srs_update_eligible,
                        prev_card.stop_cue,
                        prev_card.reteach,
                        prev_card.next_tail_cursor,
                        prev_card.teach_example_id.as_deref(),
                        server_timestamp_ms,
                    );
                    // Never expand known_lps from provisional/unclosed prefetch cards (#1619).
                    self.restore_committed_pack_eligibility(&mut prov_snap, snap);
                    batch_seen_lps.insert(target_lp.clone());
                    last_lp_id = Some(target_lp);
                    had_unclosed_prev = true;
                }
            }
        }

        for card_idx in 0..target_count {
            if prev_stop_cue {
                break;
            }
            let synth_offset = if had_unclosed_prev {
                card_idx + 1
            } else {
                card_idx
            };
            let synth_ts = server_timestamp_ms.saturating_add((synth_offset as i64) * 30_000);
            let prov_vocab_sess = prov_snap
                .vocab_replay
                .sessions
                .get(session_id)
                .unwrap_or(&default_vocab_sess);
            let vocab_choice = self.select_vocab_for_session_next_excluding(
                &prov_snap,
                SessionMode::Practice,
                effective_mode,
                prov_vocab_sess,
                &prov_snap.vocab_replay.last_vocab_dealt_ms_by_lp,
                synth_ts,
                None,
                &batch_seen_lps,
            )?;

            let cached_pack_choice = match vocab_choice {
                VocabDealChoice::NoApprovedVocab => break,
                VocabDealChoice::Vocab {
                    mut spec,
                    mut deal_mode,
                    mut optional_practice,
                    mut srs_update_eligible,
                    mut selection_reason,
                    mut consolidation_reason,
                    mut next_vocab_tail_cursor,
                } => {
                    let mut fell_through_to_sentence = None;
                    let mut stop_cue = optional_practice
                        || selection_reason == SelectionReason::EarlyConsolidation;
                    if (card_idx > 0 || had_unclosed_prev)
                        && selection_reason == SelectionReason::IntroduceNew
                    {
                        let (new_today, _, daily_new_cap) = self.compute_pacing_state(
                            &prov_snap,
                            SessionMode::Practice,
                            stop_cue,
                            None,
                            synth_ts,
                        );
                        if new_today >= daily_new_cap {
                            if !cards.is_empty() {
                                break;
                            }
                            if effective_mode == StudyActivityMode::MixedInterleaved
                                && self.is_pack_backed()
                                && self.has_any_eligible_pack_sentence(snap)
                                && let Some(sel) = self.select_next_pack_prompt_with_options(
                                    &prov_snap,
                                    SessionMode::Practice,
                                    synth_ts,
                                    None,
                                    &batch_seen_lps,
                                    false,
                                )?
                            {
                                fell_through_to_sentence = Some(sel);
                            } else if let Some((ec_spec, ec_reason)) = self
                                .select_vocab_early_consolidation(
                                    &prov_snap,
                                    prov_vocab_sess,
                                    synth_ts,
                                    &batch_seen_lps,
                                )
                            {
                                spec = ec_spec;
                                deal_mode = None;
                                optional_practice = true;
                                srs_update_eligible = false;
                                selection_reason = SelectionReason::EarlyConsolidation;
                                consolidation_reason = Some(ec_reason);
                                next_vocab_tail_cursor = None;
                                stop_cue = true;
                            } else {
                                break;
                            }
                        }
                    }

                    if let Some(sel) = fell_through_to_sentence {
                        Some(sel)
                    } else {
                        let lp_id = spec.lp_id.as_str().to_owned();
                        if last_lp_id.as_deref() == Some(lp_id.as_str())
                            || batch_seen_lps.contains(&lp_id)
                        {
                            break;
                        }
                        if card_idx > 0 && stop_cue {
                            break;
                        }

                        let card_json = self.build_prefetch_vocab_card_json(
                            card_idx,
                            spec,
                            deal_mode,
                            srs_update_eligible,
                            stop_cue,
                        );
                        let card_bytes =
                            serde_json::to_vec(&card_json).map(|v| v.len()).unwrap_or(0);
                        if !cards.is_empty()
                            && serialized_bytes + card_bytes > MAX_PREFETCH_BATCH_JSON_BYTES
                        {
                            break;
                        }
                        serialized_bytes += card_bytes;

                        // Advance provisional lookahead state with optimistic clean completion.
                        self.provisionally_complete_vocab_card(
                            &mut prov_snap,
                            session_id,
                            edition_str,
                            &mut session_exists_prov,
                            effective_mode,
                            next_session_rev,
                            spec,
                            deal_mode,
                            optional_practice,
                            srs_update_eligible,
                            Some(selection_reason.as_str()),
                            consolidation_reason.map(consolidation_reason_str),
                            next_vocab_tail_cursor,
                            synth_ts,
                        )?;
                        // Never expand known_lps from provisional prefetch cards (#1619).
                        self.restore_committed_pack_eligibility(&mut prov_snap, snap);

                        issued_cards.push(IssuedPrefetchCard {
                            card_idx,
                            prompt_id: spec.vocab_item_id.as_str().to_owned(),
                            is_vocab: true,
                            deal_mode: deal_mode.map(ToOwned::to_owned),
                            srs_update_eligible,
                            reteach: false,
                            scaffolded: false,
                            selection_reason: Some(selection_reason.as_str().to_owned()),
                            consolidation_reason: consolidation_reason
                                .map(|r| consolidation_reason_str(r).to_owned()),
                            optional_practice,
                            stop_cue,
                            next_tail_cursor: next_vocab_tail_cursor,
                            teach_example_id: None,
                        });
                        cards.push(card_json);
                        batch_seen_lps.insert(lp_id.clone());
                        last_lp_id = Some(lp_id);
                        prev_stop_cue = stop_cue;
                        continue;
                    }
                }
                VocabDealChoice::Sentence(cached_pack_choice) => cached_pack_choice,
            };

            if self.catalog().is_empty() {
                break;
            }

            let (
                mut chosen_idx,
                mut deal_mode,
                mut selection_reason,
                mut consolidation_reason,
                mut srs_update_eligible,
                mut stop_cue,
                mut next_tail_cursor,
            ) = if self.is_pack_backed() {
                let Some(choice) = (match cached_pack_choice {
                    Some(choice) => Some(choice),
                    None => self.select_next_pack_prompt_with_options(
                        &prov_snap,
                        SessionMode::Practice,
                        synth_ts,
                        None,
                        &batch_seen_lps,
                        true,
                    )?,
                }) else {
                    break;
                };
                (
                    choice.idx,
                    choice.deal_mode,
                    choice.reason,
                    choice.consolidation_reason,
                    choice.srs_update_eligible,
                    choice.stop_cue,
                    choice.next_tail_cursor,
                )
            } else {
                let default_replayed = ReplayedSession::default();
                let prov_replayed = prov_snap
                    .replayed_sessions
                    .get(session_id)
                    .unwrap_or(&default_replayed);
                let choice = self.select_next_prompt_index_excluding(
                    &prov_snap,
                    prov_replayed,
                    SessionMode::Practice,
                    synth_ts,
                    &batch_seen_lps,
                )?;
                (
                    choice.idx,
                    DealMode::Practice,
                    choice.reason,
                    choice.consolidation_reason,
                    choice.srs_update_eligible,
                    choice.stop_cue,
                    choice.next_tail_cursor,
                )
            };

            if let Some(ref selector) = self.live_corpus {
                let chosen_spec = &self.catalog().prompts[chosen_idx];
                let extra_anchor =
                    self.next_pending_extra_lp(&prov_snap, chosen_spec.anchor_lp.as_str());
                let (req_anchor, req_formality) = match extra_anchor {
                    Some(ref extra) => (extra.as_str(), None),
                    None => (
                        chosen_spec.anchor_lp.as_str(),
                        chosen_spec.required_register,
                    ),
                };
                let req = self.build_live_corpus_request_with_known(
                    &prov_snap,
                    committed_known_lps,
                    req_anchor,
                    req_formality,
                    synth_ts,
                );
                let outcome = selector
                    .select_or_request(&req)
                    .map_err(EngineError::InvalidInput)?;
                match outcome {
                    LiveCorpusOutcome::Hit { sentence_id } => {
                        let Some(idx) = self
                            .catalog()
                            .prompts
                            .iter()
                            .position(|p| p.prompt_id.as_str() == sentence_id)
                        else {
                            return Err(EngineError::InvalidInput(
                                "live corpus returned hit sentence absent from prompt catalog"
                                    .to_owned(),
                            ));
                        };
                        let cand_spec = &self.catalog().prompts[idx];
                        if self.is_pack_backed() {
                            let check_prereqs =
                                !committed_known_lps.contains(cand_spec.anchor_lp.as_str());
                            if !self.is_pack_prompt_eligible(
                                cand_spec.prompt_id.as_str(),
                                committed_known_lps,
                                check_prereqs,
                            ) {
                                return Err(EngineError::InvalidInput(
                                    "live corpus returned ineligible pack prompt".to_owned(),
                                ));
                            }
                        }
                        if idx != chosen_idx {
                            chosen_idx = idx;
                            if self.is_pack_backed() {
                                deal_mode = self.recompute_pack_deal_mode(
                                    &prov_snap,
                                    idx,
                                    SessionMode::Practice,
                                    synth_ts,
                                );
                            }
                        }
                    }
                    LiveCorpusOutcome::Miss {
                        fallback_sentence_id: Some(sid),
                        ..
                    } => {
                        let Some(fb_idx) = self
                            .catalog()
                            .prompts
                            .iter()
                            .position(|p| p.prompt_id.as_str() == sid)
                            .filter(|&fb_idx| {
                                if !self.is_pack_backed() {
                                    return true;
                                }
                                let fb_spec = &self.catalog().prompts[fb_idx];
                                let check_prereqs =
                                    !committed_known_lps.contains(fb_spec.anchor_lp.as_str());
                                self.is_pack_prompt_eligible(
                                    fb_spec.prompt_id.as_str(),
                                    committed_known_lps,
                                    check_prereqs,
                                )
                            })
                        else {
                            break;
                        };
                        chosen_idx = fb_idx;
                        selection_reason = SelectionReason::Fallback;
                        consolidation_reason = None;
                        srs_update_eligible = true;
                        stop_cue = false;
                        if self.is_pack_backed() {
                            let fb_lp = self.catalog().prompts[fb_idx].anchor_lp.as_str();
                            deal_mode = if !prov_snap.pedagogy.introduced_lps.contains(fb_lp)
                                || prov_snap.pedagogy.is_pending_reteach(fb_lp)
                            {
                                DealMode::Teach
                            } else {
                                DealMode::Review
                            };
                        }
                    }
                    LiveCorpusOutcome::Miss {
                        fallback_sentence_id: None,
                        ..
                    } => {
                        break;
                    }
                    LiveCorpusOutcome::MisconfiguredZeroContent => {
                        zero_content_status = Some("misconfigured_zero_content");
                        break;
                    }
                }
            }

            let mut chosen_spec = &self.catalog().prompts[chosen_idx];
            let mut prompt_id = chosen_spec.prompt_id.as_str().to_owned();
            let mut target_lp = chosen_spec.anchor_lp.as_str().to_owned();
            let mut reteach = self.pack_meta.contains_key(&prompt_id)
                && deal_mode == DealMode::Teach
                && prov_snap
                    .pedagogy
                    .introduced_lps
                    .contains(target_lp.as_str());

            if (card_idx > 0 || had_unclosed_prev) && deal_mode == DealMode::Teach && !reteach {
                let (new_today, _, daily_new_cap) = self.compute_pacing_state(
                    &prov_snap,
                    SessionMode::Practice,
                    stop_cue,
                    None,
                    synth_ts,
                );
                if new_today >= daily_new_cap {
                    if selection_reason == SelectionReason::EarlyConsolidation && cards.is_empty() {
                        // Already in EarlyConsolidation (ExposureOnlyWhilePaused, no SRS credit).
                    } else if !cards.is_empty() {
                        break;
                    } else if self.is_pack_backed() {
                        let Some(ec_choice) = self.select_next_pack_prompt_with_options(
                            &prov_snap,
                            SessionMode::Practice,
                            synth_ts,
                            None,
                            &batch_seen_lps,
                            false,
                        )?
                        else {
                            break;
                        };
                        chosen_idx = ec_choice.idx;
                        deal_mode = ec_choice.deal_mode;
                        selection_reason = ec_choice.reason;
                        consolidation_reason = ec_choice.consolidation_reason;
                        srs_update_eligible = ec_choice.srs_update_eligible;
                        stop_cue = ec_choice.stop_cue;
                        next_tail_cursor = ec_choice.next_tail_cursor;
                        chosen_spec = &self.catalog().prompts[chosen_idx];
                        prompt_id = chosen_spec.prompt_id.as_str().to_owned();
                        target_lp = chosen_spec.anchor_lp.as_str().to_owned();
                        reteach = self.pack_meta.contains_key(&prompt_id)
                            && deal_mode == DealMode::Teach
                            && prov_snap
                                .pedagogy
                                .introduced_lps
                                .contains(target_lp.as_str());
                    } else {
                        selection_reason = SelectionReason::EarlyConsolidation;
                        consolidation_reason = Some(ConsolidationReason::ExposureOnlyWhilePaused);
                        srs_update_eligible = false;
                        stop_cue = true;
                        next_tail_cursor = None;
                    }
                }
            }

            if last_lp_id.as_deref() == Some(target_lp.as_str())
                || batch_seen_lps.contains(&target_lp)
            {
                break;
            }
            if card_idx > 0 && stop_cue {
                break;
            }

            let teach_example_id =
                if self.pack_meta.contains_key(&prompt_id) && deal_mode == DealMode::Teach {
                    let teach_known_lps = Self::compute_known_lps(&prov_snap);
                    self.select_runtime_teach_example_id(&prompt_id, &teach_known_lps)
                } else {
                    None
                };

            let card_json = self.build_prefetch_sentence_card_json(
                card_idx,
                &prompt_id,
                chosen_spec,
                deal_mode,
                reteach,
                srs_update_eligible,
                stop_cue,
                teach_example_id.as_deref(),
            );
            let card_bytes = serde_json::to_vec(&card_json).map(|v| v.len()).unwrap_or(0);
            if !cards.is_empty() && serialized_bytes + card_bytes > MAX_PREFETCH_BATCH_JSON_BYTES {
                break;
            }
            serialized_bytes += card_bytes;

            self.provisionally_complete_sentence_card(
                &mut prov_snap,
                session_id,
                edition_str,
                &mut session_exists_prov,
                &prompt_id,
                chosen_spec,
                deal_mode,
                selection_reason,
                consolidation_reason,
                srs_update_eligible,
                stop_cue,
                reteach,
                next_tail_cursor,
                teach_example_id.as_deref(),
                synth_ts,
            );
            // Never expand known_lps from provisional prefetch cards (#1619).
            self.restore_committed_pack_eligibility(&mut prov_snap, snap);

            let deal_mode_str = self
                .pack_meta
                .contains_key(&prompt_id)
                .then(|| deal_mode.as_str().to_owned());
            issued_cards.push(IssuedPrefetchCard {
                card_idx,
                prompt_id,
                is_vocab: false,
                deal_mode: deal_mode_str,
                srs_update_eligible,
                reteach,
                scaffolded: deal_mode == DealMode::Teach,
                selection_reason: Some(selection_reason.as_str().to_owned()),
                consolidation_reason: consolidation_reason
                    .map(|r| consolidation_reason_str(r).to_owned()),
                optional_practice: false,
                stop_cue,
                next_tail_cursor,
                teach_example_id,
            });
            cards.push(card_json);
            batch_seen_lps.insert(target_lp.clone());
            last_lp_id = Some(target_lp);
            prev_stop_cue = stop_cue;
        }

        Ok(PrefetchBatchDraft {
            cards,
            issued_cards,
            had_unclosed_prev,
            zero_content_status,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_prefetch_batch(
        &self,
        projection: &ProfileProjection,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        count: u32,
        after_batch_id: Option<&str>,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        if snap
            .placement
            .active_run_by_session
            .contains_key(session_id)
        {
            return Err(EngineError::InvalidInput(
                "wasm_batch prefetch is disabled while placement is active".to_owned(),
            ));
        }
        if after_batch_id.is_some_and(|b| b.trim().is_empty()) {
            return Err(EngineError::InvalidInput(
                "after_batch_id must not be empty".to_owned(),
            ));
        }

        let edition_str = self.content_edition().to_owned();
        let target_count = count.clamp(1, 5) as usize;
        let batch_seq = snap.next_batch_seq.saturating_add(1);
        let batch_id = format!("batch_{batch_seq:04}");
        let committed_known_lps = Self::compute_known_lps(snap);

        let mut draft = self.run_prefetch_batch_pass(
            projection,
            snap,
            &committed_known_lps,
            session_id,
            &edition_str,
            target_count,
            after_batch_id,
            next_session_rev,
            server_timestamp_ms,
        )?;

        if draft.cards.is_empty() && draft.had_unclosed_prev {
            // Never return cards: [] while eligible content exists; retry without had_unclosed_prev (#1610).
            draft = self.run_prefetch_batch_pass(
                projection,
                snap,
                &committed_known_lps,
                session_id,
                &edition_str,
                target_count,
                None,
                next_session_rev,
                server_timestamp_ms,
            )?;
        }

        let PrefetchBatchDraft {
            cards,
            issued_cards,
            zero_content_status,
            ..
        } = draft;

        let early_consolidation = issued_cards.first().is_some_and(|card| {
            card.stop_cue
                || card.selection_reason.as_deref()
                    == Some(SelectionReason::EarlyConsolidation.as_str())
        });
        let mut out_events = Vec::new();
        if !projection.sessions.contains_key(session_id) {
            out_events.push(LearnerEventPayload::SessionStarted {
                session_id: session_id.to_owned(),
                content_edition: edition_str.clone(),
            });
        }
        if !issued_cards.is_empty() {
            let issued_batch = IssuedPrefetchBatch {
                batch_id: batch_id.clone(),
                base_session_rev: next_session_rev,
                cards: issued_cards,
                closed_card_indices: BTreeSet::new(),
            };
            out_events.push(LearnerEventPayload::PreviewCommand {
                session_id: session_id.to_owned(),
                pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                action: CORE_PREFETCH_BATCH_ACTION.to_owned(),
                argument: serde_json::to_string(&issued_batch).ok(),
            });
        }

        let pacing = self.build_pacing_json_for_session(
            snap,
            Some(session_id),
            SessionMode::Practice,
            early_consolidation,
            None,
            server_timestamp_ms,
        );
        let level_progress = self.compute_level_breakdown_for_snapshot(snap).progress;
        let mut view = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "batch_id": batch_id,
            "base_session_rev": next_session_rev,
            "cards": cards,
            "pacing": pacing,
            "high_water_level": level_progress.high_water_level,
            "score": snap.total_score,
        });
        if cards.is_empty()
            && let Some(map) = view.as_object_mut()
        {
            map.insert(
                "status".to_owned(),
                json!(zero_content_status.unwrap_or("no_approved_content")),
            );
        }
        Self::attach_level_fields(&mut view, &level_progress);

        Ok(EngineOutput {
            content_edition: edition_str,
            events: out_events,
            view,
        })
    }

    fn is_session_in_early_consolidation(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        server_timestamp_ms: i64,
    ) -> bool {
        if snap
            .placement
            .active_run_by_session
            .contains_key(session_id)
        {
            return false;
        }
        if let Some(deal) = snap.active_deal_by_session.get(session_id) {
            return deal.stop_cue || deal.action == SelectionReason::EarlyConsolidation;
        }
        let default_vocab_sess = VocabSessionState::default();
        let vocab_sess = snap
            .vocab_replay
            .sessions
            .get(session_id)
            .unwrap_or(&default_vocab_sess);
        let effective_mode = self.effective_activity_mode_for_session(vocab_sess);
        match self.select_vocab_for_session_next(
            snap,
            SessionMode::Practice,
            effective_mode,
            vocab_sess,
            &snap.vocab_replay.last_vocab_dealt_ms_by_lp,
            server_timestamp_ms,
            None,
        ) {
            Ok(VocabDealChoice::Vocab {
                selection_reason,
                optional_practice,
                ..
            }) => optional_practice || selection_reason == SelectionReason::EarlyConsolidation,
            Ok(VocabDealChoice::NoApprovedVocab) | Err(_) => false,
            Ok(VocabDealChoice::Sentence(cached_pack_choice)) => {
                if self.catalog().is_empty() {
                    return false;
                }
                if self.is_pack_backed() {
                    let choice = match cached_pack_choice {
                        Some(c) => Some(c),
                        None => self
                            .select_next_pack_prompt(
                                snap,
                                SessionMode::Practice,
                                server_timestamp_ms,
                            )
                            .ok()
                            .flatten(),
                    };
                    matches!(
                        choice,
                        Some(choice)
                            if choice.stop_cue
                                || choice.reason == SelectionReason::EarlyConsolidation
                    )
                } else {
                    let default_replayed = ReplayedSession::default();
                    let replayed = snap
                        .replayed_sessions
                        .get(session_id)
                        .unwrap_or(&default_replayed);
                    matches!(
                        self.select_next_prompt_index(
                            snap,
                            replayed,
                            SessionMode::Practice,
                            server_timestamp_ms
                        ),
                        Ok(choice)
                            if choice.stop_cue
                                || choice.reason == SelectionReason::EarlyConsolidation
                    )
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_flush_batch(
        &self,
        projection: &ProfileProjection,
        initial_snap: &CachedReplaySnapshot,
        session_id: &str,
        actions: &[FlushBatchAction],
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        if actions.is_empty() || actions.len() > MAX_FLUSH_ACTIONS_PER_CALL {
            return Err(EngineError::InvalidInput(format!(
                "actions must contain between 1 and {MAX_FLUSH_ACTIONS_PER_CALL} entries"
            )));
        }

        if initial_snap
            .placement
            .active_run_by_session
            .contains_key(session_id)
        {
            return Err(EngineError::InvalidInput(
                "wasm_batch flush is disabled while placement is active".to_owned(),
            ));
        }

        let edition_str = self.content_edition().to_owned();
        let before_level = self
            .compute_level_breakdown_for_snapshot(initial_snap)
            .progress;

        let mut working_snap: CachedReplaySnapshot = initial_snap.clone();
        let mut working_projection: ProfileProjection = projection.clone();
        let mut session_exists = working_projection.sessions.contains_key(session_id);
        let mut synthetic_seq: u64 = initial_snap.last_seq.saturating_add(1);

        let mut all_out_events: Vec<LearnerEventPayload> = Vec::new();
        let mut newly_committed_ids: Vec<Uuid> = Vec::new();
        let mut newly_closed_cards: Vec<ClosedBatchCardCoord> = Vec::new();
        let mut action_results: Vec<Value> = Vec::with_capacity(actions.len());
        let mut any_completed = false;

        let append_step_events = |step_events: Vec<LearnerEventPayload>,
                                  req_id: Uuid,
                                  working_snap: &mut CachedReplaySnapshot,
                                  working_projection: &mut ProfileProjection,
                                  all_out_events: &mut Vec<LearnerEventPayload>,
                                  synthetic_seq: &mut u64| {
            for payload in step_events {
                let stored = StoredEvent {
                    seq: *synthetic_seq,
                    profile_id: working_projection.profile_id.clone(),
                    session_id: session_id.to_owned(),
                    session_rev: next_session_rev,
                    request_id: req_id,
                    server_timestamp_ms,
                    content_edition: edition_str.clone(),
                    payload: payload.clone(),
                };
                *synthetic_seq = synthetic_seq.saturating_add(1);
                working_projection.apply_event(&stored);
                self.apply_events_to_snapshot(working_snap, std::slice::from_ref(&stored));
                working_snap.last_seq = stored.seq;
                working_snap.last_request_id = stored.request_id;
                all_out_events.push(payload);
            }
        };

        for action in actions {
            let kind = FlushActionKind::parse(&action.method).ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "unsupported flush action method '{}'",
                    action.method
                ))
            })?;

            let already_committed = working_snap
                .committed_action_ids_by_session
                .get(session_id)
                .is_some_and(|q| q.contains(&action.action_request_id))
                || newly_committed_ids.contains(&action.action_request_id);
            if already_committed {
                action_results.push(json!({
                    "action_request_id": action.action_request_id,
                    "batch_id": action.batch_id,
                    "card_idx": action.card_idx,
                    "prompt_id": action.prompt_id,
                    "method": action.method,
                    "skipped_duplicate": true,
                    "status": "already_committed",
                    "accepted": false,
                    "completed": false,
                }));
                continue;
            }

            let batch = working_snap
                .issued_batches_by_session
                .get(session_id)
                .and_then(|queue| queue.iter().find(|b| b.batch_id == action.batch_id))
                .ok_or_else(|| {
                    EngineError::InvalidInput(format!(
                        "stale or mismatched batch coordinate ({}, {}, {})",
                        action.batch_id, action.card_idx, action.prompt_id
                    ))
                })?;
            let bound_card = batch
                .cards
                .iter()
                .find(|c| c.card_idx == action.card_idx)
                .filter(|card| card.prompt_id == action.prompt_id)
                .cloned()
                .ok_or_else(|| {
                    EngineError::InvalidInput(format!(
                        "stale or mismatched batch coordinate ({}, {}, {})",
                        action.batch_id, action.card_idx, action.prompt_id
                    ))
                })?;
            if batch.closed_card_indices.contains(&action.card_idx) {
                return Err(EngineError::InvalidInput(format!(
                    "batch card ({}, {}) is already closed",
                    action.batch_id, action.card_idx
                )));
            }

            let deal_bound_card = |working_snap: &mut CachedReplaySnapshot,
                                   working_projection: &mut ProfileProjection,
                                   all_out_events: &mut Vec<LearnerEventPayload>,
                                   session_exists: &mut bool,
                                   synthetic_seq: &mut u64|
             -> Result<(), EngineError> {
                let mut deal_events = Vec::new();
                if !*session_exists {
                    deal_events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.to_owned(),
                        content_edition: edition_str.clone(),
                    });
                    *session_exists = true;
                }
                if bound_card.is_vocab {
                    let vid = VocabItemId::new(&bound_card.prompt_id).map_err(|_| {
                        EngineError::InvalidInput("invalid bound vocab_item_id".to_owned())
                    })?;
                    let spec = self.vocab_catalog.find(&vid).ok_or_else(|| {
                        EngineError::InvalidInput("bound vocab item unavailable".to_owned())
                    })?;
                    let default_vocab_sess = VocabSessionState::default();
                    let vocab_sess = working_snap
                        .vocab_replay
                        .sessions
                        .get(session_id)
                        .unwrap_or(&default_vocab_sess);
                    let effective_mode = self.effective_activity_mode_for_session(vocab_sess);
                    let out = handle_vocab_next_spec_for_served_count(
                        spec,
                        &edition_str,
                        session_id,
                        true,
                        SessionMode::Practice,
                        effective_mode,
                        vocab_sess.vocab_served_in_session,
                        next_session_rev,
                        bound_card.deal_mode.as_deref(),
                        bound_card.optional_practice,
                        bound_card.srs_update_eligible,
                        bound_card.selection_reason.as_deref(),
                        bound_card.consolidation_reason.as_deref(),
                        bound_card.next_tail_cursor,
                    );
                    deal_events.extend(out.events);
                } else {
                    let prompt_id = &bound_card.prompt_id;
                    let spec = self.prompt_spec(prompt_id).ok_or_else(|| {
                        EngineError::InvalidInput("bound prompt unavailable".to_owned())
                    })?;
                    let target_lp_ids = self
                        .lattices
                        .get(prompt_id)
                        .map(|(lat, _)| {
                            lat.all_target_lps()
                                .into_iter()
                                .map(|lp| lp.0)
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    let is_symbolic = spec.fixture_kind == FixtureKind::SymbolicFixture;
                    deal_events.push(LearnerEventPayload::PromptAssigned {
                        session_id: session_id.to_owned(),
                        prompt_id: prompt_id.clone(),
                        target_lp_ids,
                        is_symbolic_fixture: is_symbolic,
                    });
                    let parsed_deal_mode =
                        bound_card.deal_mode.as_deref().and_then(DealMode::parse);
                    if self.pack_meta.contains_key(prompt_id)
                        && let Some(ref sha256) = self.pack_sha256
                        && let Some(dm) = parsed_deal_mode
                    {
                        deal_events.push(LearnerEventPayload::PreviewCommand {
                            session_id: session_id.to_owned(),
                            pack_sha256: sha256.clone(),
                            action: CORE_DEAL_ACTION.to_owned(),
                            argument: Some(dm.as_str().to_owned()),
                        });
                    }
                    let sel_meta = SelectionMetaRecord {
                        reason: bound_card
                            .selection_reason
                            .as_deref()
                            .map(SelectionReason::parse)
                            .unwrap_or(SelectionReason::None),
                        early_consolidation_reason: bound_card
                            .consolidation_reason
                            .as_deref()
                            .and_then(parse_consolidation_reason),
                        deal_mode: self
                            .pack_meta
                            .contains_key(prompt_id)
                            .then_some(parsed_deal_mode)
                            .flatten(),
                        srs_update_eligible: bound_card.srs_update_eligible,
                        stop_cue: bound_card.stop_cue,
                        reteach: bound_card.reteach,
                        next_tail_cursor: bound_card.next_tail_cursor,
                        teach_example_id: bound_card.teach_example_id.clone(),
                    };
                    if let Some(encoded_meta) = sel_meta.encode() {
                        deal_events.push(LearnerEventPayload::PreviewCommand {
                            session_id: session_id.to_owned(),
                            pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
                            action: CORE_SELECTION_META_ACTION.to_owned(),
                            argument: Some(encoded_meta),
                        });
                    }
                }
                append_step_events(
                    deal_events,
                    action.action_request_id,
                    working_snap,
                    working_projection,
                    all_out_events,
                    synthetic_seq,
                );
                Ok(())
            };

            let sub_cmd = match kind {
                FlushActionKind::AttemptSubmit
                | FlushActionKind::SessionHint
                | FlushActionKind::SessionGiveUp => {
                    let is_active_bound = if bound_card.is_vocab {
                        working_snap
                            .vocab_replay
                            .sessions
                            .get(session_id)
                            .and_then(|s| s.active.as_ref())
                            .is_some_and(|av| av.vocab_item_id == bound_card.prompt_id)
                    } else {
                        let last_deal_was_vocab = working_snap
                            .vocab_replay
                            .sessions
                            .get(session_id)
                            .is_some_and(|s| s.last_deal_was_vocab);
                        !last_deal_was_vocab
                            && working_snap
                                .replayed_sessions
                                .get(session_id)
                                .and_then(|r| r.active.as_ref())
                                .is_some_and(|a| a.prompt_id == bound_card.prompt_id)
                    };
                    if !is_active_bound {
                        deal_bound_card(
                            &mut working_snap,
                            &mut working_projection,
                            &mut all_out_events,
                            &mut session_exists,
                            &mut synthetic_seq,
                        )?;
                    }
                    match kind {
                        FlushActionKind::AttemptSubmit => EngineCommand::AttemptSubmit {
                            session_id: session_id.to_owned(),
                            input: action.input.clone(),
                        },
                        FlushActionKind::SessionHint => EngineCommand::SessionHint {
                            session_id: session_id.to_owned(),
                        },
                        FlushActionKind::SessionGiveUp => EngineCommand::SessionGiveUp {
                            session_id: session_id.to_owned(),
                            move_on: action.move_on.unwrap_or(false),
                        },
                        FlushActionKind::FeedbackSubmit => unreachable!(),
                    }
                }
                FlushActionKind::FeedbackSubmit => {
                    let fb_kind = action.kind.ok_or_else(|| {
                        EngineError::InvalidInput("feedback.submit action requires kind".to_owned())
                    })?;
                    let (turn_id, prompt_id) = if bound_card.is_vocab {
                        let vocab_sess = working_snap.vocab_replay.sessions.get(session_id);
                        if let Some(av) = vocab_sess
                            .and_then(|s| s.active.as_ref())
                            .filter(|av| av.vocab_item_id == bound_card.prompt_id)
                        {
                            (Some(av.turn_id.clone()), None)
                        } else if vocab_sess.is_some_and(|s| {
                            s.turns
                                .values()
                                .any(|(vid, closed)| *closed && vid == &bound_card.prompt_id)
                        }) {
                            (None, Some(bound_card.prompt_id.clone()))
                        } else {
                            deal_bound_card(
                                &mut working_snap,
                                &mut working_projection,
                                &mut all_out_events,
                                &mut session_exists,
                                &mut synthetic_seq,
                            )?;
                            let tid = working_snap
                                .vocab_replay
                                .sessions
                                .get(session_id)
                                .and_then(|s| s.active.as_ref())
                                .map(|av| av.turn_id.clone())
                                .ok_or_else(|| {
                                    EngineError::InvalidInput(
                                        "failed to activate bound vocab card".to_owned(),
                                    )
                                })?;
                            (Some(tid), None)
                        }
                    } else {
                        let replayed = working_snap.replayed_sessions.get(session_id);
                        if let Some(active) = replayed
                            .and_then(|r| r.active.as_ref())
                            .filter(|a| a.prompt_id == bound_card.prompt_id)
                        {
                            (Some(active.turn_id.clone()), None)
                        } else if let Some(closed_tid) = replayed.and_then(|r| {
                            r.turns
                                .iter()
                                .rev()
                                .find(|(_, (pid, closed))| *closed && pid == &bound_card.prompt_id)
                                .map(|(tid, _)| tid.clone())
                        }) {
                            (Some(closed_tid), None)
                        } else {
                            deal_bound_card(
                                &mut working_snap,
                                &mut working_projection,
                                &mut all_out_events,
                                &mut session_exists,
                                &mut synthetic_seq,
                            )?;
                            let tid = working_snap
                                .replayed_sessions
                                .get(session_id)
                                .and_then(|r| r.active.as_ref())
                                .map(|a| a.turn_id.clone())
                                .ok_or_else(|| {
                                    EngineError::InvalidInput(
                                        "failed to activate bound sentence card".to_owned(),
                                    )
                                })?;
                            (Some(tid), None)
                        }
                    };
                    EngineCommand::FeedbackSubmit {
                        session_id: session_id.to_owned(),
                        turn_id,
                        prompt_id,
                        kind: fb_kind,
                        note: action.note.clone(),
                    }
                }
            };

            let step_out = self.evaluate_inner_with_snapshot(
                &working_projection,
                &working_snap,
                action.action_request_id,
                &sub_cmd,
                next_session_rev,
                server_timestamp_ms,
            )?;
            let step_completed = step_out
                .view
                .get("completed")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let step_accepted = step_out
                .view
                .get("accepted")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let step_given_up = step_out
                .view
                .get("given_up")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let step_abstained = step_out
                .view
                .get("abstained")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let step_status = step_out.view.get("status").cloned().unwrap_or(Value::Null);
            let step_feedback_code = step_out
                .view
                .get("feedback_code")
                .cloned()
                .unwrap_or(Value::Null);
            let step_score_delta = step_out
                .view
                .get("score_delta")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if step_completed {
                any_completed = true;
            }
            if step_completed || step_given_up || step_abstained {
                if let Some(batch) = working_snap
                    .issued_batches_by_session
                    .get_mut(session_id)
                    .and_then(|queue| queue.iter_mut().find(|b| b.batch_id == action.batch_id))
                {
                    batch.closed_card_indices.insert(action.card_idx);
                }
                let coord = ClosedBatchCardCoord {
                    batch_id: action.batch_id.clone(),
                    card_idx: action.card_idx,
                };
                if !newly_closed_cards.contains(&coord) {
                    newly_closed_cards.push(coord);
                }
            }

            append_step_events(
                step_out.events,
                action.action_request_id,
                &mut working_snap,
                &mut working_projection,
                &mut all_out_events,
                &mut synthetic_seq,
            );
            newly_committed_ids.push(action.action_request_id);

            action_results.push(json!({
                "action_request_id": action.action_request_id,
                "batch_id": action.batch_id,
                "card_idx": action.card_idx,
                "prompt_id": action.prompt_id,
                "method": action.method,
                "skipped_duplicate": false,
                "accepted": step_accepted,
                "completed": step_completed,
                "given_up": step_given_up,
                "abstained": step_abstained,
                "status": step_status,
                "feedback_code": step_feedback_code,
                "score_delta": step_score_delta,
                "view": step_out.view,
            }));
        }

        // Record committed action_request_ids (or an empty ack if every action was already committed)
        // so `kg-store::commit_command` always receives >= 1 domain event and crash-recovery
        // replays deduplicate cleanly.
        let ack_payload = FlushActionAckRecord {
            action_request_ids: newly_committed_ids,
            closed_cards: newly_closed_cards,
        };
        all_out_events.push(LearnerEventPayload::PreviewCommand {
            session_id: session_id.to_owned(),
            pack_sha256: self.pack_sha256.clone().unwrap_or_default(),
            action: CORE_FLUSH_ACTION_ACK.to_owned(),
            argument: serde_json::to_string(&ack_payload).ok(),
        });

        let after_level = self
            .compute_level_breakdown_for_snapshot(&working_snap)
            .progress;
        let early_consolidation =
            self.is_session_in_early_consolidation(&working_snap, session_id, server_timestamp_ms);
        let pacing = self.build_pacing_json_for_session(
            &working_snap,
            Some(session_id),
            SessionMode::Practice,
            early_consolidation,
            None,
            server_timestamp_ms,
        );
        let mut view = json!({
            "session_id": session_id,
            "session_rev": next_session_rev,
            "score": working_snap.total_score,
            "high_water_level": after_level.high_water_level,
            "pacing": pacing,
            "action_results": action_results,
        });
        Self::attach_level_transition_fields(&mut view, &before_level, &after_level, any_completed);

        Ok(EngineOutput {
            content_edition: edition_str,
            events: all_out_events,
            view,
        })
    }

    fn resume_inner(
        &self,
        projection: &ProfileProjection,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        current_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Value {
        let is_symbolic = self.is_all_symbolic();
        let default_replayed = ReplayedSession::default();
        let default_vocab_sess = VocabSessionState::default();
        match projection.sessions.get(session_id) {
            Some(sess) => {
                let replayed = snap
                    .replayed_sessions
                    .get(session_id)
                    .unwrap_or(&default_replayed);
                let vocab_sess = snap
                    .vocab_replay
                    .sessions
                    .get(session_id)
                    .unwrap_or(&default_vocab_sess);
                let mut active_pack_meta: Option<(DealMode, &'static str, &'static str, bool)> =
                    None;
                let active_vocab_deal_mode = vocab_sess
                    .active
                    .as_ref()
                    .and_then(|av| av.deal_mode.clone());
                let active_placement_run = snap.placement.active_run_by_session.get(session_id);
                let active_prompt = if let Some(run) = active_placement_run {
                    run.active_deal.as_ref().and_then(|deal| {
                        let sturn = snap.placement_sentence_turns_by_session.get(session_id);
                        self.build_placement_prompt_json(
                            &deal.turn_id,
                            &deal.prompt_or_vocab_id,
                            deal.is_vocab_standalone,
                            sturn,
                        )
                        .ok()
                    })
                } else if let Some(ref av) = vocab_sess.active {
                    VocabItemId::new(&av.vocab_item_id)
                        .ok()
                        .and_then(|id| self.vocab_catalog.find(&id))
                        .map(|spec| {
                            let mut obj = build_pre_close_vocab_prompt_json(
                                &av.turn_id,
                                spec,
                                av.hints_used,
                                &av.hint_cues,
                            );
                            if let Some(map) = obj.as_object_mut() {
                                map.insert(
                                    "current_credit_bps".to_owned(),
                                    json!(current_vocab_credit_bps(av)),
                                );
                            }
                            obj
                        })
                } else if vocab_sess.last_deal_was_vocab {
                    None
                } else {
                    replayed.active.as_ref().and_then(|active| {
                        let spec = self.prompt_spec(&active.prompt_id)?;
                        let lv = active.session.learner_view();
                        let ready = active.ready_to_submit();
                        let required_register = self.required_register_str(&active.prompt_id);
                        let pack_ctx = self.pack_meta.get(&active.prompt_id).map(|meta| {
                            active_pack_meta = Some((
                                active.effective_deal_mode(),
                                active.stage_str(),
                                active.kind_str(),
                                active.reteach,
                            ));
                            let guidance_view = (active.origin_mode != DealMode::Placement
                                && !active.in_teach_card)
                                .then(|| {
                                    meta.guidance
                                        .as_ref()
                                        .map(|g| walk_guidance_for_active(active, meta, g))
                                })
                                .flatten();
                            PackPromptContext {
                                meta,
                                example_meta: active
                                    .teach_example_id
                                    .as_deref()
                                    .and_then(|id| self.pack_meta.get(id)),
                                teach_heading: self.teach_heading(),
                                effective_deal_mode: active.effective_deal_mode(),
                                in_teach_card: active.in_teach_card,
                                reteach: active.reteach,
                                scaffolded: active.is_scaffolded(),
                                include_teaching: active.origin_mode == DealMode::Teach,
                                guidance_view,
                            }
                        });
                        let mut obj = build_pre_close_prompt_json(
                            &active.turn_id,
                            spec,
                            &lv.placed_fragments,
                            !ready,
                            &lv.collapsed_partial,
                            active.hints_used,
                            required_register,
                            active.locked_register(),
                            pack_ctx,
                        );
                        if active.origin_mode != DealMode::Placement
                            && let Some(map) = obj.as_object_mut()
                        {
                            map.insert(
                                "current_credit_bps".to_owned(),
                                json!(current_sentence_credit_bps(active)),
                            );
                            if !active.off_target.is_empty()
                                && let Some(meta) = self.pack_meta.get(&active.prompt_id)
                            {
                                map.insert(
                                    "off_target".to_owned(),
                                    build_off_target_json(active, &meta.target_lp),
                                );
                            }
                        }
                        Some(obj)
                    })
                };
                let early_consolidation = active_placement_run.is_none()
                    && active_prompt.is_some()
                    && snap
                        .active_deal_by_session
                        .get(session_id)
                        .is_some_and(|d| {
                            d.stop_cue || d.action == SelectionReason::EarlyConsolidation
                        });
                let pacing = self.build_pacing_json_for_session(
                    snap,
                    Some(session_id),
                    SessionMode::Practice,
                    early_consolidation,
                    None,
                    server_timestamp_ms,
                );
                let recent_action_request_ids: Vec<Uuid> = snap
                    .committed_action_ids_by_session
                    .get(session_id)
                    .map(|q| q.iter().copied().collect())
                    .unwrap_or_default();
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": current_session_rev,
                    "exists": true,
                    "activity_mode": self.effective_activity_mode_for_session(vocab_sess),
                    "content_edition": sess.content_edition,
                    "active_prompt": active_prompt,
                    "prompts_completed": sess.prompts_completed,
                    "given_up_count": sess.given_up_count,
                    "score": snap.total_score,
                    "pacing": pacing,
                    "recent_action_request_ids": recent_action_request_ids,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                if let Some(run) = active_placement_run
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert("deal_mode".to_owned(), json!(DealMode::Placement));
                    map.insert("reteach".to_owned(), json!(false));
                    map.insert("stage".to_owned(), json!("placement"));
                    map.insert(
                        "placement".to_owned(),
                        Self::build_placement_status_json(Some(run), None),
                    );
                } else if let Some((deal_mode, stage, kind, reteach)) = active_pack_meta
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert("deal_mode".to_owned(), json!(deal_mode));
                    map.insert("reteach".to_owned(), json!(reteach));
                    map.insert("stage".to_owned(), json!(stage));
                    map.insert("kind".to_owned(), json!(kind));
                } else if let Some(ref av) = vocab_sess.active
                    && let Some(map) = view.as_object_mut()
                {
                    if let Some(deal_mode) = active_vocab_deal_mode {
                        map.insert("deal_mode".to_owned(), json!(deal_mode));
                    }
                    map.insert("reteach".to_owned(), json!(false));
                    if av.optional_practice {
                        map.insert("optional_practice".to_owned(), json!(true));
                    }
                    if av.optional_practice || !av.srs_update_eligible {
                        map.insert(
                            "srs_update_eligible".to_owned(),
                            json!(av.srs_update_eligible),
                        );
                    }
                } else if active_prompt.is_some()
                    && let Some(map) = view.as_object_mut()
                {
                    map.insert("reteach".to_owned(), json!(false));
                }
                Self::attach_level_fields(
                    &mut view,
                    &self.compute_level_breakdown_for_snapshot(snap).progress,
                );
                view
            }
            None => {
                let pacing = self.build_pacing_json_for_session(
                    snap,
                    Some(session_id),
                    SessionMode::Practice,
                    false,
                    None,
                    server_timestamp_ms,
                );
                let recent_action_request_ids: Vec<Uuid> = snap
                    .committed_action_ids_by_session
                    .get(session_id)
                    .map(|q| q.iter().copied().collect())
                    .unwrap_or_default();
                let mut view = json!({
                    "session_id": session_id,
                    "session_rev": current_session_rev,
                    "exists": false,
                    "activity_mode": if self.auto_interleave_enabled() {
                        StudyActivityMode::MixedInterleaved
                    } else {
                        StudyActivityMode::SentenceProduction
                    },
                    "content_edition": self.content_edition(),
                    "active_prompt": null,
                    "prompts_completed": 0,
                    "given_up_count": 0,
                    "score": snap.total_score,
                    "pacing": pacing,
                    "recent_action_request_ids": recent_action_request_ids,
                    "symbolic_fixture": is_symbolic,
                    "rubric_points": 0,
                });
                Self::attach_level_fields(
                    &mut view,
                    &self.compute_level_breakdown_for_snapshot(snap).progress,
                );
                view
            }
        }
    }

    fn summary_inner(
        &self,
        projection: &ProfileProjection,
        snap: &CachedReplaySnapshot,
        server_timestamp_ms: i64,
    ) -> Value {
        let total_prompts_completed: u64 = projection
            .sessions
            .values()
            .map(|s| s.prompts_completed)
            .sum();
        let dual = &snap.replayed_dual.dual;
        let ingestor = dual.production();
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let vocab_due_count = self.dealable_due_vocab_count(snap, None, now);
        let due_lp_count = self.dealable_due_production_count(snap, now);
        let next_due_at_ms = self.with_known_mask(snap, |known_mask| {
            let active_min = ingestor
                .records()
                .iter()
                .filter(|(lp_id, _)| self.is_track_p_record_promptable(snap, lp_id, known_mask))
                .map(|(lp_id, rec)| {
                    let mut eligible = rec
                        .raw_due_at
                        .max(rec.next_eligible_at)
                        .max(rec.last_review_at.add_secs(self.selector_config.t_min_same_day_secs));
                    if let Some(cd) = snap.pedagogy.cooldown_ready_tick(lp_id) {
                        eligible = eligible.max(cd);
                    }
                    eligible.as_millis_saturating()
                })
                .min();
            let teach_only_min = if self.is_pack_backed() {
                snap.pedagogy
                    .introduced_lps
                    .iter()
                    .filter(|lp_id| {
                        ingestor.record(lp_id.as_str()).is_none()
                            && self.is_track_p_record_promptable(snap, lp_id, known_mask)
                    })
                    .filter_map(|lp_id| {
                        snap.pedagogy
                            .cooldown_ready_tick(lp_id)
                            .map(ScheduleClockTick::as_millis_saturating)
                    })
                    .min()
            } else {
                None
            };
            [active_min, teach_only_min].into_iter().flatten().min()
        });

        let pacing = self.build_pacing_json(
            snap,
            SessionMode::Practice,
            false,
            None,
            server_timestamp_ms,
        );
        let level_progress = self.compute_level_breakdown_for_snapshot(snap).progress;

        let lp_evidence: Cow<'_, BTreeMap<String, LpEvidenceSummary>> = if !self.lp_aliases.is_empty()
            && projection
                .lp_evidence
                .keys()
                .any(|k| self.lp_aliases.contains_key(k))
        {
            let mut merged: BTreeMap<String, LpEvidenceSummary> = BTreeMap::new();
            for (lp_id, item) in &projection.lp_evidence {
                let canon = self.canonical_lp_id(lp_id).to_owned();
                let dst = merged.entry(canon).or_default();
                dst.unaided_correct = dst.unaided_correct.saturating_add(item.unaided_correct);
                dst.unaided_error = dst.unaided_error.saturating_add(item.unaided_error);
                dst.assisted_or_hint = dst.assisted_or_hint.saturating_add(item.assisted_or_hint);
                dst.exposed_only = dst.exposed_only.saturating_add(item.exposed_only);
                dst.unobserved = dst.unobserved.saturating_add(item.unobserved);
                dst.abstain_unseen_alt = dst
                    .abstain_unseen_alt
                    .saturating_add(item.abstain_unseen_alt);
                dst.last_seen_ms = dst.last_seen_ms.max(item.last_seen_ms);
            }
            Cow::Owned(merged)
        } else {
            Cow::Borrowed(&projection.lp_evidence)
        };

        let mut view = json!({
            "profile_id": projection.profile_id,
            "content_edition": self.content_edition(),
            "symbolic_fixture": self.is_all_symbolic(),
            "rubric_points": 0,
            "score": snap.total_score,
            "pacing": pacing,
            "last_event_seq": projection.last_event_seq,
            "total_events": projection.total_events,
            "session_count": projection.sessions.len(),
            "total_prompts_completed": total_prompts_completed,
            "vocab_standalone_completed_count": snap.vocab_replay.profile_completed_count,
            "vocab_standalone_unaided_count": snap.vocab_replay.profile_unaided_count,
            "vocab_due_count": vocab_due_count,
            "feedback_submitted": projection.feedback_submitted,
            "lp_evidence": lp_evidence,
            "scheduler": {
                "arm": self.scheduler.arm_id(),
                "tracked_lp_count": ingestor.records().len(),
                "due_lp_count": due_lp_count,
                "next_due_at_ms": next_due_at_ms,
                "vocab_tracked_lp_count": dual.standalone_records().len(),
                "vocab_due_lp_count": vocab_due_count,
            },
        });
        Self::attach_level_fields(&mut view, &level_progress);
        view
    }

    fn track_channel_key(track: EvidenceChannel) -> u8 {
        match track {
            EvidenceChannel::SentenceProduction => 0,
            EvidenceChannel::VocabStandalone => 1,
        }
    }

    fn mastery_stage_str(
        mastery_status: MasteryStatus,
        record: Option<&LpRecord>,
        introduced: bool,
        track: EvidenceChannel,
    ) -> &'static str {
        if track == EvidenceChannel::VocabStandalone {
            return if record.is_some() {
                "learning"
            } else if introduced {
                "introduced"
            } else {
                "unseen"
            };
        }
        match mastery_status {
            MasteryStatus::Durable => "durable",
            MasteryStatus::Rusty => "rusty",
            MasteryStatus::Learning => {
                if record.is_some() {
                    "learning"
                } else if introduced {
                    "introduced"
                } else {
                    "unseen"
                }
            }
        }
    }

    fn slot_display_surface(
        canonical_display: &str,
        prompt_meta: Option<&PackItemMeta>,
    ) -> String {
        if let Some(meta) = prompt_meta
            && let Some(segs) = meta.slot_ruby.get(canonical_display)
            && !segs.is_empty()
        {
            let text: String = segs.iter().map(|s| s.text.as_str()).collect();
            if !text.trim().is_empty() {
                return text;
            }
        }
        canonical_display.to_owned()
    }

    fn join_slot_surfaces(matched: &mut [(usize, String)]) -> Option<String> {
        if matched.is_empty() {
            return None;
        }
        matched.sort_by_key(|(idx, _)| *idx);
        let mut out = String::new();
        let mut prev_idx: Option<usize> = None;
        for (idx, surf) in matched.iter() {
            if surf.trim().is_empty() {
                continue;
            }
            if let Some(prev) = prev_idx
                && *idx > prev + 1
            {
                out.push('〜');
            }
            out.push_str(surf);
            prev_idx = Some(*idx);
        }
        let trimmed = out.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(truncate_chars(trimmed, 24))
    }

    fn sentence_matched_lp_label(
        &self,
        lp_id: &str,
        prompt_id: &str,
        prompt_meta: Option<&PackItemMeta>,
        session: Option<&GradeSession>,
        include_unfilled_canonical: bool,
    ) -> Option<String> {
        let lp_id = self.canonical_lp_id(lp_id);
        let lattice = session
            .map(GradeSession::lattice)
            .or_else(|| self.lattices.get(prompt_id).map(|(l, _)| l))?;
        let mut ordered_slots: Vec<&SlotSpec> = lattice.slots.iter().collect();
        ordered_slots.sort_by_key(|s| (s.display_order, s.id.as_str()));
        let slot_idx_by_id: BTreeMap<&str, usize> = ordered_slots
            .iter()
            .enumerate()
            .map(|(idx, s)| (s.id.as_str(), idx))
            .collect();

        fn slot_canon_real<'a>(slot: &'a SlotSpec, lp_id: &str) -> Option<&'a Realization> {
            slot.realizations.iter().find(|r| {
                !r.is_alternate_only
                    && !r.is_contrast_near_miss
                    && (r.probed_lps.iter().any(|l| l.0 == lp_id)
                        || r.exposed_lps.iter().any(|l| l.0 == lp_id))
            })
        }

        if let Some(sess) = session {
            if let Some(alt) = sess.completed_alt() {
                let alt_covers_lp = alt.probed_lps.iter().any(|l| l.0 == lp_id)
                    || alt.exposed_lps.iter().any(|l| l.0 == lp_id);
                if !alt_covers_lp {
                    return None;
                }
                if alt.slot_readings.len() == ordered_slots.len() {
                    let mut matched = Vec::new();
                    for (idx, slot) in ordered_slots.iter().enumerate() {
                        let bound = lattice.lp_bindings.iter().any(|b| {
                            b.lp_id.0 == lp_id && b.required_slots.iter().any(|rs| rs == &slot.id)
                        }) || slot_canon_real(slot, lp_id).is_some();
                        if bound && !alt.slot_readings[idx].trim().is_empty() {
                            matched.push((
                                idx,
                                Self::slot_display_surface(&alt.slot_readings[idx], prompt_meta),
                            ));
                        }
                    }
                    if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                        return Some(lbl);
                    }
                } else if ordered_slots.len() == 1 {
                    let disp = Self::slot_display_surface(&alt.canonical_display, prompt_meta);
                    let trimmed = disp
                        .trim_end_matches(lattice.terminal_punctuation.as_str())
                        .trim();
                    if !trimmed.is_empty() {
                        return Some(truncate_chars(trimmed, 24));
                    }
                } else {
                    let mut matched = Vec::new();
                    for (idx, slot) in ordered_slots.iter().enumerate() {
                        let bound = lattice.lp_bindings.iter().any(|b| {
                            b.lp_id.0 == lp_id && b.required_slots.iter().any(|rs| rs == &slot.id)
                        }) || slot_canon_real(slot, lp_id).is_some();
                        if !bound {
                            continue;
                        }
                        if let Some(canon) = slot
                            .realizations
                            .iter()
                            .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)
                        {
                            let surf =
                                Self::slot_display_surface(&canon.canonical_display, prompt_meta);
                            if alt.slot_readings.iter().any(|sr| sr == &canon.canonical_display)
                                || alt.canonical_display.contains(surf.as_str())
                                || alt.canonical_display.contains(canon.canonical_display.as_str())
                            {
                                matched.push((idx, surf));
                            }
                        }
                    }
                    if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                        return Some(lbl);
                    }
                    if alt.slot_readings.len() == 1 && !alt.slot_readings[0].trim().is_empty() {
                        return Some(truncate_chars(
                            &Self::slot_display_surface(&alt.slot_readings[0], prompt_meta),
                            24,
                        ));
                    }
                }
                return None;
            }

            let filled = sess.filled_slots();
            for binding in &lattice.lp_bindings {
                if binding.lp_id.0 == lp_id
                    && !binding.required_slots.is_empty()
                    && binding
                        .required_slots
                        .iter()
                        .all(|sid| filled.contains_key(sid))
                {
                    let mut matched: Vec<(usize, String)> = binding
                        .required_slots
                        .iter()
                        .filter_map(|sid| {
                            let idx = slot_idx_by_id.get(sid.as_str()).copied()?;
                            let fs = filled.get(sid)?;
                            Some((
                                idx,
                                Self::slot_display_surface(&fs.canonical_display, prompt_meta),
                            ))
                        })
                        .collect();
                    if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                        return Some(lbl);
                    }
                }
            }

            let mut matched = Vec::new();
            for (idx, slot) in ordered_slots.iter().enumerate() {
                let Some(fs) = filled.get(&slot.id) else {
                    continue;
                };
                let matches_real = slot
                    .realizations
                    .iter()
                    .find(|r| r.id == fs.realization_id)
                    .is_some_and(|r| {
                        r.probed_lps.iter().any(|l| l.0 == lp_id)
                            || r.exposed_lps.iter().any(|l| l.0 == lp_id)
                    });
                if matches_real {
                    matched.push((
                        idx,
                        Self::slot_display_surface(&fs.canonical_display, prompt_meta),
                    ));
                }
            }
            if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                return Some(lbl);
            }
        }

        if include_unfilled_canonical {
            for binding in &lattice.lp_bindings {
                if binding.lp_id.0 == lp_id && !binding.required_slots.is_empty() {
                    let mut matched: Vec<(usize, String)> = binding
                        .required_slots
                        .iter()
                        .filter_map(|sid| {
                            let idx = slot_idx_by_id.get(sid.as_str()).copied()?;
                            let slot = ordered_slots.get(idx)?;
                            let canon = slot
                                .realizations
                                .iter()
                                .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)?;
                            Some((
                                idx,
                                Self::slot_display_surface(&canon.canonical_display, prompt_meta),
                            ))
                        })
                        .collect();
                    if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                        return Some(lbl);
                    }
                }
            }

            let mut matched = Vec::new();
            for (idx, slot) in ordered_slots.iter().enumerate() {
                if let Some(canon) = slot_canon_real(slot, lp_id) {
                    matched.push((
                        idx,
                        Self::slot_display_surface(&canon.canonical_display, prompt_meta),
                    ));
                }
            }
            if let Some(lbl) = Self::join_slot_surfaces(&mut matched) {
                return Some(lbl);
            }
        }

        None
    }

    fn vocab_human_label(&self, prompt_id: &str, canonical_lp_id: &str) -> Option<String> {
        let matching_display = |spec: &VocabItemSpec| -> Option<String> {
            (self.canonical_lp_id(spec.lp_id.as_str()) == canonical_lp_id
                && !spec.canonical_display.trim().is_empty())
            .then(|| spec.canonical_display.clone())
        };
        if let Ok(id) = VocabItemId::new(prompt_id)
            && let Some(spec) = self.vocab_catalog.find(&id)
            && let Some(disp) = matching_display(spec)
        {
            return Some(disp);
        }
        self.vocab_catalog
            .items
            .iter()
            .filter(|spec| spec.is_eligible())
            .find_map(matching_display)
            .or_else(|| self.vocab_catalog.items.iter().find_map(matching_display))
    }

    fn lp_human_label(&self, lp_id: &str, prompt_meta: Option<&PackItemMeta>) -> String {
        let lp_id = self.canonical_lp_id(lp_id);
        self.lp_labels
            .get(lp_id)
            .cloned()
            .or_else(|| {
                prompt_meta
                    .filter(|meta| meta.target_lp == lp_id)
                    .and_then(|meta| meta.example_parts.target_surface.clone())
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| self.slot_fallback_labels.get(lp_id).cloned())
            .unwrap_or_else(|| lp_id.to_owned())
    }

    fn project_turn_reward_from_lq(lq: Option<&LastQuestionRecord>, closed_prompt_id: &str) -> Option<crate::turn_reward::TurnReward> {
        let lq = lq?;
        let mut owned_ev: Vec<String> = Vec::with_capacity(lq.affected_lps.len());
        for lp in &lq.affected_lps {
            owned_ev.push(match &lp.evidence {
                Value::String(s) => s.clone(),
                _ => String::new(),
            });
        }
        let affected_lps = lq
            .affected_lps
            .iter()
            .zip(owned_ev.iter())
            .map(|(lp, ev_str)| TurnRewardLpInput {
                label: &lp.label,
                role: lp.role,
                track: lp.track,
                evidence: ev_str,
                srs_rating: lp.srs_rating,
                lapse_source: lp.lapse_source,
                mastery_before: lp.mastery_before,
                mastery_after: lp.mastery_after,
                stability_days_before: lp.stability_days_before,
                stability_days_after: lp.stability_days_after,
                direction: lp.direction,
            })
            .collect();
        let input = crate::turn_reward::TurnRewardInput {
            prompt_id: &lq.prompt_id,
            activity_channel: lq.activity_channel,
            outcome: lq.outcome,
            side_effects: &lq.side_effects,
            affected_lps,
        };
        project_turn_reward_inner(Some(&input), Some(closed_prompt_id))
    }

    fn attach_turn_reward_for_closed_card(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        out_events: &[LearnerEventPayload],
        closed_prompt_id: &str,
        server_timestamp_ms: i64,
        view: &mut Value,
    ) {
        let mut next = snap.clone();
        let synthetic: Vec<StoredEvent> = out_events
            .iter()
            .enumerate()
            .map(|(idx, payload)| StoredEvent {
                seq: snap.last_seq.saturating_add((idx as u64) + 1),
                profile_id: snap.profile_id.clone(),
                session_id: session_id.to_owned(),
                session_rev: 0,
                request_id: Uuid::nil(),
                server_timestamp_ms,
                content_edition: self.content_edition().to_owned(),
                payload: payload.clone(),
            })
            .collect();
        self.apply_events_to_snapshot(&mut next, &synthetic);
        let lq = next.last_question_by_session.get(session_id);
        let reward = Self::project_turn_reward_from_lq(lq, closed_prompt_id);
        if let Some(map) = view.as_object_mut() {
            map.insert(
                "turn_reward".to_owned(),
                reward
                    .and_then(|r| serde_json::to_value(r).ok())
                    .unwrap_or(Value::Null),
            );
        }
    }

    fn prompt_en_label(&self, prompt_id: &str, is_vocab: bool) -> String {
        if is_vocab {
            return VocabItemId::new(prompt_id)
                .ok()
                .and_then(|id| self.vocab_catalog.find(&id))
                .and_then(|spec| {
                    if !spec.prompt_token.trim().is_empty() {
                        Some(spec.prompt_token.clone())
                    } else if !spec.canonical_display.trim().is_empty() {
                        Some(spec.canonical_display.clone())
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| prompt_id.to_owned());
        }
        self.pack_meta
            .get(prompt_id)
            .map(|m| m.prompt.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                self.prompt_spec(prompt_id)
                    .map(|s| s.prompt_token.as_str())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or(prompt_id)
            .to_owned()
    }

    fn has_vocab_item_for_lp(&self, lp_id: &str) -> bool {
        self.vocab_catalog
            .eligible_items()
            .into_iter()
            .any(|v| v.lp_id.as_str() == lp_id)
    }

    fn capture_lp_baseline(
        &self,
        snap: &CachedReplaySnapshot,
        lp_id: &str,
        track: EvidenceChannel,
        tick: ScheduleClockTick,
    ) -> LpBaselineSnapshot {
        let lp_id = self.canonical_lp_id(lp_id);
        let dual = &snap.replayed_dual.dual;
        let record = if track == EvidenceChannel::VocabStandalone {
            dual.standalone_record(lp_id).cloned()
        } else {
            dual.production_record(lp_id).cloned()
        };
        let mastery_status = snap
            .mastery_by_lp
            .get(lp_id)
            .map_or(MasteryStatus::Learning, |m| m.status);
        let introduced = if track == EvidenceChannel::VocabStandalone {
            snap.vocab_introduced_lps.contains(lp_id)
        } else {
            snap.pedagogy.introduced_lps.contains(lp_id)
        };
        LpBaselineSnapshot {
            record,
            mastery_status,
            introduced,
            pending_reteach: snap.pedagogy.is_pending_reteach(lp_id),
            placement_demoted: snap
                .placement
                .placed_items
                .get(lp_id)
                .is_some_and(|p| p.demoted),
            suppressed_vocab: dual.is_suppressed_by_recent_production(lp_id, tick),
            consecutive_vocab_lapses: dual.dual_state(lp_id).consecutive_vocab_lapses,
        }
    }

    fn ensure_question_lp_baselines<'a>(
        &self,
        snap: &mut CachedReplaySnapshot,
        sid: &str,
        track: EvidenceChannel,
        lp_ids: impl IntoIterator<Item = &'a str>,
        tick: ScheduleClockTick,
    ) {
        if !snap.active_question_baseline_by_session.contains_key(sid) {
            return;
        }
        let tkey = Self::track_channel_key(track);
        let missing: Vec<String> = {
            let baseline = &snap.active_question_baseline_by_session[sid];
            lp_ids
                .into_iter()
                .filter(|lp| {
                    !lp.is_empty() && !baseline.lp_befores.contains_key(&((*lp).to_owned(), tkey))
                })
                .map(ToOwned::to_owned)
                .collect()
        };
        for lp_id in missing {
            let captured = self.capture_lp_baseline(snap, &lp_id, track, tick);
            if let Some(baseline) = snap.active_question_baseline_by_session.get_mut(sid) {
                baseline.lp_befores.insert((lp_id, tkey), captured);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_question_baseline(
        &self,
        snap: &mut CachedReplaySnapshot,
        sid: &str,
        prompt_id: &str,
        is_vocab: bool,
        srs_update_eligible: bool,
        initial_lps: Vec<String>,
        tick: ScheduleClockTick,
        ts_ms: i64,
    ) {
        let track = if is_vocab {
            EvidenceChannel::VocabStandalone
        } else {
            EvidenceChannel::SentenceProduction
        };
        let tkey = Self::track_channel_key(track);
        let level_before = self.compute_level_breakdown_for_snapshot(snap).progress;
        let today = ts_ms.div_euclid(MS_PER_DAY);
        let new_introduced_today_before = self.combined_new_introduced_today(snap, today);
        let rechecked_neighbors_before = snap.placement.rechecked_neighbors_count;
        let mut lp_befores = BTreeMap::new();
        for lp_id in initial_lps {
            let lp_id = self.canonical_lp_id(&lp_id).to_owned();
            if lp_id.is_empty() || lp_befores.contains_key(&(lp_id.clone(), tkey)) {
                continue;
            }
            let captured = self.capture_lp_baseline(snap, &lp_id, track, tick);
            lp_befores.insert((lp_id, tkey), captured);
        }
        snap.active_question_baseline_by_session.insert(
            sid.to_owned(),
            ActiveQuestionBaseline {
                prompt_id: prompt_id.to_owned(),
                srs_update_eligible,
                level_before,
                new_introduced_today_before,
                rechecked_neighbors_before,
                had_input: false,
                lp_befores,
                implicit_credits: BTreeMap::new(),
                applied_ratings: BTreeMap::new(),
                try_lapsed_lps: BTreeSet::new(),
                reveal_lapsed_lps: BTreeSet::new(),
            },
        );
    }

    fn compute_lp_direction(
        before: Option<&LpRecord>,
        after: Option<&LpRecord>,
        evidence_updates_srs: bool,
        is_error_evidence: bool,
        srs_update_eligible: bool,
    ) -> &'static str {
        if !srs_update_eligible || !evidence_updates_srs {
            return "flat";
        }
        match (before, after) {
            (None, Some(_)) => {
                if is_error_evidence {
                    "down"
                } else {
                    "up"
                }
            }
            (Some(b), Some(a)) => {
                if a.review_count == b.review_count && a.raw_due_at == b.raw_due_at {
                    return "flat";
                }
                let sb = b.state.as_fsrs().ok().map(|d| f64::from(d.raw_stability()));
                let sa = a.state.as_fsrs().ok().map(|d| f64::from(d.raw_stability()));
                match (sb, sa) {
                    (Some(s_before), Some(s_after)) => {
                        if s_after > s_before + 1e-6 {
                            "up"
                        } else if s_after + 1e-6 < s_before
                            || a.unaided_error_count > b.unaided_error_count
                            || a.raw_due_at < b.raw_due_at
                        {
                            "down"
                        } else if a.raw_due_at > b.raw_due_at {
                            "up"
                        } else {
                            "flat"
                        }
                    }
                    _ => "flat",
                }
            }
            _ => "flat",
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_and_store_last_question(
        &self,
        snap: &mut CachedReplaySnapshot,
        sid: &str,
        prompt_id: &str,
        is_vocab: bool,
        is_placement: bool,
        primary_target_lp: Option<&str>,
        outcome: &'static str,
        score_delta: u32,
        credit_bps: u16,
        srs_update_eligible: bool,
        settled_at_ms: i64,
        tick: ScheduleClockTick,
        entries: Vec<(String, &'static str, EvidenceChannel, Value, bool, bool)>,
        sentence_session: Option<&GradeSession>,
        include_unfilled_canonical: bool,
    ) {
        if snap.cached_level_stale {
            self.refresh_high_water_level(snap);
        }
        let level_after = self.compute_level_breakdown_for_snapshot(snap).progress;
        let baseline = snap.active_question_baseline_by_session.remove(sid);
        let level_before = baseline.as_ref().map_or(level_after, |b| b.level_before);
        let today = settled_at_ms.div_euclid(MS_PER_DAY);
        let new_after = self.combined_new_introduced_today(snap, today);
        let new_before = baseline
            .as_ref()
            .map_or(new_after, |b| b.new_introduced_today_before);
        let rechecks_before = baseline
            .as_ref()
            .map_or(snap.placement.rechecked_neighbors_count, |b| {
                b.rechecked_neighbors_before
            });
        let prompt_meta = (!is_vocab).then(|| self.pack_meta.get(prompt_id)).flatten();

        let mut side_effects = Vec::new();
        if is_placement {
            side_effects.push("Placement turn".to_owned());
        }
        if new_after > new_before {
            let boost = snap.daily_new_boost_for_day(today);
            let floor = snap.daily_new_boost_floor_for_day(today);
            let budget = self.combined_debt_budget(
                snap,
                tick,
                SessionMode::Practice,
                boost,
                floor,
            );
            let damping = self.selector_config.debt.evaluate(&budget);
            let cap_before = self
                .selector_config
                .effective_daily_new_cap(&damping, new_before);
            let cap_after = self
                .selector_config
                .effective_daily_new_cap(&damping, new_after);
            side_effects.push(format!(
                "Daily new goal {new_before}/{cap_before} -> {new_after}/{cap_after}"
            ));
        }
        if !is_placement
            && !srs_update_eligible
            && !matches!(outcome, "given_up" | "moved_on" | "abstained")
        {
            side_effects.push("Exposure only (schedule unchanged)".to_owned());
        }

        let mut affected_lps = Vec::with_capacity(entries.len());
        let mut reteach_triggered = false;

        for (lp_id, role, track, evidence_val, updates_srs, is_error) in entries {
            let lp_id = self.canonical_lp_id(&lp_id).to_owned();
            let tkey = Self::track_channel_key(track);
            let after_snap = self.capture_lp_baseline(snap, &lp_id, track, tick);
            let before_snap = baseline
                .as_ref()
                .and_then(|b| b.lp_befores.get(&(lp_id.clone(), tkey)))
                .unwrap_or(&after_snap);

            let label = if !is_vocab {
                self.sentence_matched_lp_label(
                    &lp_id,
                    prompt_id,
                    prompt_meta,
                    sentence_session,
                    include_unfilled_canonical,
                )
                .unwrap_or_else(|| self.lp_human_label(&lp_id, prompt_meta))
            } else {
                self.vocab_human_label(prompt_id, &lp_id)
                    .unwrap_or_else(|| self.lp_human_label(&lp_id, prompt_meta))
            };
            let mastery_before = Self::mastery_stage_str(
                before_snap.mastery_status,
                before_snap.record.as_ref(),
                before_snap.introduced,
                track,
            );
            let mastery_after = Self::mastery_stage_str(
                after_snap.mastery_status,
                after_snap.record.as_ref(),
                after_snap.introduced,
                track,
            );

            let extract_fsrs = |rec: Option<&LpRecord>| -> (Option<f64>, Option<f64>, Option<i64>) {
                match rec {
                    Some(r) => {
                        let dto = r.state.as_fsrs().ok();
                        (
                            dto.as_ref().map(|d| f64::from(d.raw_stability())),
                            dto.as_ref().map(|d| f64::from(d.difficulty())),
                            Some(r.raw_due_at.as_millis_saturating()),
                        )
                    }
                    None => (None, None, None),
                }
            };
            let (stability_days_before, difficulty_before, due_at_ms_before) =
                extract_fsrs(before_snap.record.as_ref());
            let (stability_days_after, difficulty_after, due_at_ms_after) =
                extract_fsrs(after_snap.record.as_ref());
            let stability_delta_days = match (stability_days_before, stability_days_after) {
                (Some(b), Some(a)) => Some(a - b),
                _ => None,
            };
            let direction = Self::compute_lp_direction(
                before_snap.record.as_ref(),
                after_snap.record.as_ref(),
                updates_srs,
                is_error,
                srs_update_eligible,
            );

            if track == EvidenceChannel::SentenceProduction {
                if !before_snap.suppressed_vocab
                    && after_snap.suppressed_vocab
                    && self.has_vocab_item_for_lp(&lp_id)
                {
                    side_effects.push(format!("24h standalone drill suppressed for {label}"));
                }
                if !before_snap.placement_demoted && after_snap.placement_demoted {
                    side_effects.push(format!("Placement credit demoted for {label}"));
                }
                if !before_snap.pending_reteach
                    && after_snap.pending_reteach
                    && primary_target_lp.is_none_or(|tp| tp == lp_id)
                {
                    reteach_triggered = true;
                }
            } else if before_snap.consecutive_vocab_lapses < DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD
                && after_snap.consecutive_vocab_lapses >= DEFAULT_REINFORCEMENT_LAPSE_THRESHOLD
            {
                side_effects.push("Contextual reinforcement bonus active".to_owned());
            }

            let track_str = if track == EvidenceChannel::VocabStandalone {
                "standalone_vocab"
            } else {
                "production"
            };
            let applied_rating = if srs_update_eligible && !is_placement {
                baseline
                    .as_ref()
                    .and_then(|b| b.applied_ratings.get(&(lp_id.clone(), tkey)).copied())
            } else {
                None
            };
            let srs_rating = applied_rating.map(|r| match r {
                Rating::Again => "again",
                Rating::Hard => "hard",
                Rating::Good | Rating::Easy => "good",
            });
            let lapse_source = if applied_rating == Some(Rating::Again) {
                let has_try = baseline
                    .as_ref()
                    .is_some_and(|b| b.try_lapsed_lps.contains(&(lp_id.clone(), tkey)));
                let has_reveal = baseline
                    .as_ref()
                    .is_some_and(|b| b.reveal_lapsed_lps.contains(&(lp_id.clone(), tkey)));
                if has_try {
                    Some("try")
                } else if has_reveal {
                    Some("reveal")
                } else {
                    None
                }
            } else {
                None
            };
            affected_lps.push(AffectedLpDiff {
                lp_id,
                label,
                role,
                track: track_str,
                evidence: evidence_val,
                srs_rating,
                lapse_source,
                mastery_before,
                mastery_after,
                stability_days_before,
                stability_days_after,
                stability_delta_days,
                difficulty_before,
                difficulty_after,
                due_at_ms_before,
                due_at_ms_after,
                direction,
            });
        }

        if outcome == "partial"
            && srs_update_eligible
            && !is_placement
            && affected_lps.iter().any(|lp| lp.srs_rating == Some("hard"))
        {
            side_effects.push(
                "Partial — lighter review boost; one-shot needed for mastery".to_owned(),
            );
        }

        if outcome == "moved_on"
            && let Some(tp) = primary_target_lp
            && let Some(st) = snap.pedagogy.lapse_state.get(tp)
            && st.consecutive_move_ons > 0
        {
            side_effects.push(format!(
                "Move on streak {}/{}",
                st.consecutive_move_ons, LEECH_RETEACH_THRESHOLD
            ));
        }
        if reteach_triggered {
            side_effects.push("Pending reteach triggered".to_owned());
        }
        let delta_rechecks = snap
            .placement
            .rechecked_neighbors_count
            .saturating_sub(rechecks_before);
        if delta_rechecks > 0 {
            side_effects.push(format!(
                "{delta_rechecks} placement neighbor(s) pulled due for recheck"
            ));
        }

        let record = LastQuestionRecord {
            prompt_id: prompt_id.to_owned(),
            prompt_en: self.prompt_en_label(prompt_id, is_vocab),
            activity_channel: if is_vocab {
                EvidenceChannel::VocabStandalone
            } else {
                EvidenceChannel::SentenceProduction
            },
            outcome,
            score_delta,
            credit_bps,
            srs_update_eligible,
            settled_at_ms,
            level_before,
            level_after,
            affected_lps,
            side_effects,
        };
        snap.last_question_by_session.insert(sid.to_owned(), record);
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_sentence_question_diff(
        &self,
        snap: &mut CachedReplaySnapshot,
        sid: &str,
        prompt_id: &str,
        outcome: &'static str,
        score_delta: u32,
        credit_bps: u16,
        srs_update_eligible: bool,
        settled_at_ms: i64,
        tick: ScheduleClockTick,
        closure_records: &[LpEvidenceRecord],
        sentence_session: Option<&GradeSession>,
        include_unfilled_canonical: bool,
    ) {
        let primary_target = self
            .pack_meta
            .get(prompt_id)
            .map(|m| m.target_lp.as_str())
            .or_else(|| self.prompt_spec(prompt_id).map(|s| s.anchor_lp.as_str()));

        let mut by_lp: BTreeMap<String, StoreEvidenceKind> = BTreeMap::new();
        for rec in closure_records {
            by_lp.insert(rec.lp_id.clone(), rec.kind);
        }
        let implicit_credits = snap
            .active_question_baseline_by_session
            .get(sid)
            .map(|b| b.implicit_credits.clone())
            .unwrap_or_default();
        let format_entry = |lp_id: String, role: &'static str, kind: StoreEvidenceKind| {
            let implicit_rating = (kind == StoreEvidenceKind::ExposedOnly)
                .then(|| implicit_credits.get(&lp_id).copied())
                .flatten();
            let (evidence_val, updates_srs, is_error) = match implicit_rating {
                Some(Rating::Hard) => (json!("implicit_hard"), true, false),
                Some(Rating::Good) => (json!("implicit_good"), true, false),
                _ => {
                    let sched_kind = store_to_schedule_evidence(kind);
                    (
                        json!(kind),
                        sched_kind.updates_srs(),
                        kind == StoreEvidenceKind::UnaidedError,
                    )
                }
            };
            (
                lp_id,
                role,
                EvidenceChannel::SentenceProduction,
                evidence_val,
                updates_srs,
                is_error,
            )
        };

        let mut ordered: Vec<(String, &'static str, EvidenceChannel, Value, bool, bool)> =
            Vec::with_capacity(by_lp.len());
        if let Some(target_lp) = primary_target
            && let Some(kind) = by_lp.remove(target_lp)
        {
            ordered.push(format_entry(target_lp.to_owned(), "target", kind));
        }
        for (lp_id, kind) in by_lp {
            let role = if primary_target.is_none_or(|tp| tp == lp_id) {
                "target"
            } else {
                "support"
            };
            ordered.push(format_entry(lp_id, role, kind));
        }

        self.build_and_store_last_question(
            snap,
            sid,
            prompt_id,
            false,
            false,
            primary_target,
            outcome,
            score_delta,
            credit_bps,
            srs_update_eligible,
            settled_at_ms,
            tick,
            ordered,
            sentence_session,
            include_unfilled_canonical,
        );
    }

    fn finalize_vocab_question_diff(
        &self,
        snap: &mut CachedReplaySnapshot,
        sid: &str,
        rec: &crate::vocab_rpc::DecodedVocabGraded,
        settled_at_ms: i64,
        tick: ScheduleClockTick,
    ) {
        let (prompt_id, srs_update_eligible) = snap
            .active_question_baseline_by_session
            .get(sid)
            .map(|b| (b.prompt_id.clone(), b.srs_update_eligible))
            .unwrap_or_else(|| (rec.lp_id.clone(), true));
        let opp_id = format!("{sid}:{}", rec.turn_id);
        let effective_evidence = snap
            .replayed_dual
            .dual
            .seen_vocab_kind(&opp_id, &rec.lp_id)
            .unwrap_or(rec.evidence);
        let credit_bps = if rec.abstained || rec.given_up {
            0
        } else if rec.score_delta == VOCAB_ASSISTED_SCORE_DELTA
            || rec.evidence == VocabEvidenceKind::VocabStandaloneAssisted
            || effective_evidence == VocabEvidenceKind::VocabStandaloneError
        {
            ASSISTED_PARTIAL_CREDIT_BPS
        } else {
            FULL_ONE_SHOT_CREDIT_BPS
        };
        let outcome = if rec.abstained {
            "abstained"
        } else if rec.given_up {
            "given_up"
        } else if credit_bps == ASSISTED_PARTIAL_CREDIT_BPS {
            "assisted"
        } else {
            "clean_one_shot"
        };
        let entries = vec![(
            rec.lp_id.clone(),
            "target",
            EvidenceChannel::VocabStandalone,
            json!(effective_evidence),
            effective_evidence.updates_srs(),
            effective_evidence == VocabEvidenceKind::VocabStandaloneError,
        )];
        self.build_and_store_last_question(
            snap,
            sid,
            &prompt_id,
            true,
            false,
            Some(rec.lp_id.as_str()),
            outcome,
            rec.score_delta,
            credit_bps,
            srs_update_eligible,
            settled_at_ms,
            tick,
            entries,
            None,
            false,
        );
    }

    fn finalize_placement_question_diff(
        &self,
        snap: &mut CachedReplaySnapshot,
        sid: &str,
        rec: &PlacementTurnRecordedPayload,
        settled_at_ms: i64,
        tick: ScheduleClockTick,
    ) {
        let had_input = snap
            .active_question_baseline_by_session
            .get(sid)
            .is_some_and(|b| b.had_input);
        let outcome = match rec.outcome {
            PlacementEvidenceKind::PlacementDirectPass
            | PlacementEvidenceKind::PlacementVocabPass => "clean_one_shot",
            PlacementEvidenceKind::PlacementAbstain => {
                if had_input {
                    "off_target"
                } else {
                    "abstained"
                }
            }
            PlacementEvidenceKind::PlacementDirectMiss => "given_up",
            _ => "assisted",
        };
        let (track, evidence_val) = if rec.is_vocab_standalone {
            let ev = match rec.outcome {
                PlacementEvidenceKind::PlacementVocabPass => {
                    VocabEvidenceKind::VocabStandaloneRecall
                }
                PlacementEvidenceKind::PlacementAbstain => {
                    VocabEvidenceKind::VocabStandaloneAbstain
                }
                PlacementEvidenceKind::PlacementDirectMiss => {
                    VocabEvidenceKind::VocabStandaloneError
                }
                _ => VocabEvidenceKind::VocabStandaloneExposed,
            };
            (EvidenceChannel::VocabStandalone, json!(ev))
        } else {
            let ev = match rec.outcome {
                PlacementEvidenceKind::PlacementDirectPass => StoreEvidenceKind::UnaidedCorrect,
                PlacementEvidenceKind::PlacementAbstain => StoreEvidenceKind::AbstainUnseenAlt,
                PlacementEvidenceKind::PlacementDirectMiss => StoreEvidenceKind::UnaidedError,
                _ => StoreEvidenceKind::Unobserved,
            };
            (EvidenceChannel::SentenceProduction, json!(ev))
        };
        let entries = vec![(
            rec.lp_id.clone(),
            "target",
            track,
            evidence_val,
            false,
            false,
        )];
        self.build_and_store_last_question(
            snap,
            sid,
            &rec.prompt_or_vocab_id,
            rec.is_vocab_standalone,
            true,
            Some(rec.lp_id.as_str()),
            outcome,
            0,
            0,
            false,
            settled_at_ms,
            tick,
            entries,
            None,
            false,
        );
    }

    fn build_admin_srs_inspector_inner(
        &self,
        snap: &CachedReplaySnapshot,
        session_id: &str,
        server_timestamp_ms: i64,
    ) -> Value {
        let dual = &snap.replayed_dual.dual;
        let ingestor = dual.production();
        let now = ScheduleClockTick::from_millis_floor(server_timestamp_ms);
        let today = server_timestamp_ms.div_euclid(MS_PER_DAY);
        let daily_new_boost_today = snap.daily_new_boost_for_day(today);
        let debt_budget = self.combined_debt_budget(
            snap,
            now,
            SessionMode::Practice,
            daily_new_boost_today,
            snap.daily_new_boost_floor_for_day(today),
        );
        let damping = self.selector_config.debt.evaluate(&debt_budget);
        let new_introduced_today = self.combined_new_introduced_today(snap, today);

        let due_production = self.dealable_due_production_count(snap, now);
        let due_vocab = self.dealable_due_vocab_count(snap, Some(session_id), now);
        let (next_due_at_ms, next_due_in_ms) = self.compute_next_due(snap, server_timestamp_ms);

        let total_prompts = self.catalog().len();
        let eligible_prompts = if self.is_pack_backed() {
            if !snap.pack_eligibility_stale
                && snap.known_mask.len() == self.derived_indices.known_lp_count
            {
                snap.eligible_pack_prompt_count
            } else {
                self.with_known_mask(snap, |known_mask| {
                    self.derived_indices
                        .pack_prompts_by_idx
                        .iter()
                        .enumerate()
                        .filter(|(idx, meta_opt)| {
                            let Some(meta) = meta_opt else {
                                return false;
                            };
                            let check_prereqs = !known_mask[meta.anchor_lp_idx];
                            self.is_pack_prompt_idx_eligible(*idx, known_mask, check_prereqs)
                        })
                        .count()
                })
            }
        } else {
            total_prompts
        };
        let gated_prompts = total_prompts.saturating_sub(eligible_prompts);

        let active_deal = snap.active_deal_by_session.get(session_id);
        let selection = match active_deal {
            Some(deal) => json!({
                "reason": deal.action.as_str(),
                "early_consolidation_reason": deal.early_consolidation_reason.map(consolidation_reason_str),
                "srs_update_eligible": deal.srs_update_eligible,
                "stop_cue": deal.stop_cue,
                "deal_mode": deal.deal_mode,
                "reteach": deal.reteach,
                "activity_channel": deal.activity_channel,
                "active_prompt_id": deal.prompt_id,
                "active_lp_id": deal.lp_id,
            }),
            None => json!({
                "reason": SelectionReason::None.as_str(),
                "early_consolidation_reason": null,
                "srs_update_eligible": null,
                "stop_cue": null,
                "deal_mode": null,
                "reteach": null,
                "activity_channel": null,
                "active_prompt_id": null,
                "active_lp_id": null,
            }),
        };

        let active_lp_fsrs = active_deal.and_then(|deal| {
            let (track, rec, sched) = if deal.activity_channel == EvidenceChannel::VocabStandalone {
                (
                    "vocab",
                    dual.standalone_record(&deal.lp_id)?,
                    &self.scheduler,
                )
            } else {
                (
                    "production",
                    ingestor.record(&deal.lp_id)?,
                    self.production_scheduler(snap.replayed_dual.prod_interday_probe_count),
                )
            };
            let dto = rec.state.as_fsrs().ok()?;
            let dt_days =
                (now.as_secs().saturating_sub(rec.last_review_at.as_secs()) as f32) / 86_400.0;
            let retrievability = sched
                .current_retrievability(&rec.state, dt_days)
                .ok()
                .map(f64::from);
            let is_lapsing = (track == "production"
                && snap
                    .pedagogy
                    .lapse_state
                    .get(&deal.lp_id)
                    .is_some_and(|s| s.consecutive_failures > 0))
                || (track == "vocab" && dual.dual_state(&deal.lp_id).consecutive_vocab_lapses > 0)
                || (rec.unaided_error_count > 0 && rec.last_interval_days < 1.0);
            let state_label = if is_lapsing {
                "relearning"
            } else if rec.review_count <= 1 && rec.last_interval_days < 1.0 {
                "learning"
            } else {
                "review"
            };
            let cooldown_until_ms = if track == "production" {
                snap.pedagogy
                    .cooldown_ready_tick(&deal.lp_id)
                    .map_or(rec.next_eligible_at, |cd| rec.next_eligible_at.max(cd))
                    .as_millis_saturating()
            } else {
                rec.next_eligible_at.as_millis_saturating()
            };
            Some(json!({
                "lp_id": deal.lp_id,
                "track": track,
                "state": state_label,
                "stability": f64::from(dto.raw_stability()),
                "difficulty": f64::from(dto.difficulty()),
                "retrievability": retrievability,
                "reviews": rec.review_count,
                "lapses": rec.unaided_error_count,
                "last_review_at_ms": rec.last_review_at.as_millis_saturating(),
                "next_due_at_ms": rec.raw_due_at.as_millis_saturating(),
                "cooldown_until_ms": cooldown_until_ms,
            }))
        });

        let recent_deals: Vec<Value> = snap
            .recent_deals
            .iter()
            .rev()
            .take(ADMIN_RECENT_DEALS_LIMIT)
            .map(|deal| {
                json!({
                    "prompt_id": deal.prompt_id,
                    "lp_id": deal.lp_id,
                    "deal_mode": deal.deal_mode,
                    "action": deal.action.as_str(),
                    "srs_update_eligible": deal.srs_update_eligible,
                    "stop_cue": deal.stop_cue,
                    "timestamp_ms": deal.timestamp_ms,
                    "outcome": deal.outcome,
                    "score_delta": deal.score_delta,
                })
            })
            .collect();

        let early_consolidation = active_deal
            .is_some_and(|d| d.stop_cue || d.action == SelectionReason::EarlyConsolidation);
        let effective_new_cap = if early_consolidation {
            self.selector_config
                .effective_daily_new_cap_at_consolidation(&damping, new_introduced_today)
        } else {
            self.selector_config
                .effective_daily_new_cap(&damping, new_introduced_today)
        };

        let placement_active_run = snap.placement.active_run_by_session.get(session_id);
        let mut direct_pass_count = 0usize;
        let mut dag_credit_count = 0usize;
        let mut stratum_credit_count = 0usize;
        let mut vocab_standalone_count = 0usize;
        let mut verified_count = 0usize;
        let mut demoted_count = 0usize;
        for pmeta in snap.placement.placed_items.values() {
            match pmeta.tier {
                PlacementEvidenceKind::PlacementDirectPass => direct_pass_count += 1,
                PlacementEvidenceKind::PlacementDagCredit => dag_credit_count += 1,
                PlacementEvidenceKind::PlacementStratumCredit => stratum_credit_count += 1,
                PlacementEvidenceKind::PlacementVocabPass => vocab_standalone_count += 1,
                _ => {}
            }
            if pmeta.verified {
                verified_count += 1;
            }
            if pmeta.demoted {
                demoted_count += 1;
            }
        }
        let now_sec = now.as_secs();
        let organic_active_lps = self.organic_active_lps_count(snap);
        let level_info = self.compute_level_breakdown_for_snapshot(snap);
        let last_question = snap
            .last_question_by_session
            .get(session_id)
            .map(LastQuestionRecord::to_json);

        json!({
            "selection": selection,
            "last_question": last_question,
            "daily_budget": {
                "new_introduced_today": new_introduced_today,
                "new_cap": effective_new_cap,
                "base_new_cap": damping.new_cap,
                "new_base": damping.new_base,
                "daily_new_boost_today": daily_new_boost_today,
                "daily_budget_min": debt_budget.daily_budget_min,
                "recent_lapse_rate": debt_budget.recent_lapse_rate,
                "projected_7d_debt_min": debt_budget.projected_7d_debt_min,
                "projected_7d_debt_rho": damping.rho,
                "damping_multiplier": damping.damping_multiplier,
                "backlog_recovery": damping.backlog_recovery,
                "auto_overflow_enabled": self.selector_config.hybrid_overflow.enabled,
                "auto_overflow_eligible": self.selector_config.can_auto_overflow(&damping, new_introduced_today),
                "auto_overflow_active": effective_new_cap > damping.new_cap && !early_consolidation,
                "auto_overflow_used": effective_new_cap.saturating_sub(damping.new_cap),
                "auto_overflow_soft_rho": self.selector_config.hybrid_overflow.soft_rho_limit,
                "auto_overflow_hard_cap": self.selector_config.hybrid_overflow.hard_daily_cap,
                "auto_overflow_batch_size": self.selector_config.hybrid_overflow.batch_size,
            },
            "counts": {
                "tracked_production": ingestor.records().len(),
                "due_production": due_production,
                "tracked_vocab": dual.standalone_records().len(),
                "due_vocab": due_vocab,
                "next_due_at_ms": next_due_at_ms,
                "next_due_in_ms": next_due_in_ms,
                "eligible_prompts": eligible_prompts,
                "gated_prompts": gated_prompts,
                "total_prompts": total_prompts,
            },
            "active_lp_fsrs": active_lp_fsrs,
            "recent_deals": recent_deals,
            "placement": {
                "active": placement_active_run.is_some(),
                "active_track": placement_active_run.map(|r| r.track.as_str()),
                "active_turns_spent": placement_active_run.map(|r| r.turns_spent),
                "completed": snap.placement.placement_completed,
                "completed_runs": snap.placement.completed_runs,
                "last_turns_spent": snap.placement.last_turns_spent,
                "last_grammar_lo": snap.placement.last_grammar_lo,
                "last_vocab_lo": snap.placement.last_vocab_lo,
                "prs_streak": snap.placement.prs_streak,
                "offer_eligible": snap.placement.is_offer_eligible(session_id, organic_active_lps, now_sec),
                "dismiss_count": snap.placement.dismiss_count,
                "turns_since_dismiss": snap.placement.turns_since_dismiss,
                "cooldown_until_ms": ScheduleClockTick::from_secs(snap.placement.cooldown_until_sec).as_millis_saturating(),
                "placed_count": snap.placement.placed_items.len(),
                "direct_pass_count": direct_pass_count,
                "dag_credit_count": dag_credit_count,
                "stratum_credit_count": stratum_credit_count,
                "vocab_standalone_count": vocab_standalone_count,
                "verified_count": verified_count,
                "demoted_count": demoted_count,
                "rechecked_neighbors_count": snap.placement.rechecked_neighbors_count,
            },
            "level": {
                "level": level_info.progress.level,
                "high_water_level": level_info.progress.high_water_level,
                "level_progress_bps": level_info.progress.level_progress_bps,
                "xp": level_info.progress.xp,
                "xp_to_next_level": level_info.progress.xp_to_next_level,
                "durable_count": level_info.progress.durable_count,
                "ever_durable_count": level_info.ever_durable_count,
                "total_edition_lps": level_info.progress.total_edition_lps,
                "edition_ratified": level_info.progress.edition_ratified,
                "weighted_progress_sum": level_info.weighted_progress_sum,
            },
        })
    }
}

impl SessionEngine for CoreSessionEngine {
    fn content_edition(&self) -> &str {
        self.edition.edition.as_str()
    }

    fn evaluate(
        &self,
        projection: &ProfileProjection,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate_inner(
            projection,
            &[],
            Uuid::nil(),
            cmd,
            next_session_rev,
            server_timestamp_ms,
        )
    }

    fn evaluate_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        request_id: Uuid,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        self.evaluate_inner(
            projection,
            events,
            request_id,
            cmd,
            next_session_rev,
            server_timestamp_ms,
        )
    }

    fn build_resume_view(
        &self,
        projection: &ProfileProjection,
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        let snap = self.replay_snapshot(&[]);
        self.resume_inner(projection, &snap, session_id, current_session_rev, 0)
    }

    fn build_resume_view_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        let snap = self.replay_snapshot(events);
        self.resume_inner(projection, &snap, session_id, current_session_rev, 0)
    }

    fn build_resume_view_with_events_at(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Value {
        let snap = self.replay_snapshot(events);
        self.resume_inner(
            projection,
            &snap,
            session_id,
            current_session_rev,
            server_timestamp_ms,
        )
    }

    fn build_resume_view_with_capabilities(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        current_session_rev: u64,
        server_timestamp_ms: i64,
        client_capabilities: Option<&ClientCapabilities>,
        strict_server: bool,
    ) -> Value {
        let snap = self.replay_snapshot(events);
        let mut view = self.resume_inner(
            projection,
            &snap,
            session_id,
            current_session_rev,
            server_timestamp_ms,
        );
        let placement_active = snap
            .placement
            .active_run_by_session
            .contains_key(session_id);
        let batch_capable = !strict_server && !placement_active;
        let effective_mode = match client_capabilities {
            Some(caps)
                if batch_capable
                    && caps.client_grading == Some(ClientGradingMode::WasmBatch)
                    && caps.wasm_abi.as_deref() == Some("v1") =>
            {
                ClientGradingMode::WasmBatch
            }
            _ => ClientGradingMode::StrictServer,
        };
        if let Some(map) = view.as_object_mut() {
            map.insert("client_grading".to_owned(), json!(effective_mode));
            map.insert("batch_capable".to_owned(), json!(batch_capable));
            if effective_mode == ClientGradingMode::WasmBatch {
                map.insert("wasm_abi".to_owned(), json!("v1"));
            }
        }
        view
    }

    fn build_profile_summary(&self, projection: &ProfileProjection) -> Value {
        let snap = self.replay_snapshot(&[]);
        self.summary_inner(projection, &snap, 0)
    }

    fn build_profile_summary_with_events(
        &self,
        projection: &ProfileProjection,
        events: &[StoredEvent],
        server_timestamp_ms: i64,
    ) -> Value {
        let snap = self.replay_snapshot(events);
        self.summary_inner(projection, &snap, server_timestamp_ms)
    }

    fn build_admin_srs_inspector(
        &self,
        _projection: &ProfileProjection,
        events: &[StoredEvent],
        session_id: &str,
        server_timestamp_ms: i64,
    ) -> Option<Value> {
        let snap = self.replay_snapshot(events);
        Some(self.build_admin_srs_inspector_inner(&snap, session_id, server_timestamp_ms))
    }
}

struct PackPromptContext<'a> {
    meta: &'a PackItemMeta,
    example_meta: Option<&'a PackItemMeta>,
    teach_heading: &'a str,
    effective_deal_mode: DealMode,
    in_teach_card: bool,
    reteach: bool,
    scaffolded: bool,
    include_teaching: bool,
    guidance_view: Option<GuidanceView>,
}

fn walk_guidance_for_active(
    active: &ActiveTurn,
    meta: &PackItemMeta,
    guidance: &Guidance,
) -> GuidanceView {
    let open_slots = active.open_required_slots();
    let placed = active.session.learner_view().placed_fragments;
    walk_guidance(
        guidance,
        &meta.hint,
        meta.hint_ruby.as_ref(),
        &open_slots,
        &placed,
        active.lesson_shown,
        &active.shown_cues,
    )
}

fn attach_guidance_fields(
    map: &mut serde_json::Map<String, Value>,
    gv: &GuidanceView,
    new_cue: Option<&WalkCue>,
) {
    let cues: Vec<&str> = gv.live.iter().map(|c| c.text.as_str()).collect();
    map.insert("hint_cues".to_owned(), json!(cues));
    if gv.live.iter().any(|c| c.ruby.is_some()) {
        let rubies: Vec<Value> = gv
            .live
            .iter()
            .map(|c| match &c.ruby {
                Some(segs) => json!(segs),
                None => Value::Null,
            })
            .collect();
        map.insert("hint_cues_ruby".to_owned(), Value::Array(rubies));
    }
    map.insert("hints_exhausted".to_owned(), json!(gv.next.is_none()));
    if gv
        .next
        .as_ref()
        .is_some_and(|n| n.kind == WalkCueKind::Slot(CueKind::Part))
    {
        map.insert("hint_next".to_owned(), json!("part"));
    }
    if let Some(cue) = new_cue {
        map.insert("hint_text".to_owned(), json!(cue.text));
        if let Some(ruby) = &cue.ruby
            && !ruby.is_empty()
        {
            map.insert("hint_ruby".to_owned(), json!(ruby));
        }
    }
}

fn build_teaching_card_json(meta: &PackItemMeta, example_meta: Option<&PackItemMeta>) -> Value {
    let mut example_target_surface: Option<String> = None;
    let dynamic_parts = example_meta.and_then(|ex_meta| {
        let ste = ex_meta.self_teach_example.as_ref()?;
        example_target_surface = ste.target_surface.clone();
        let (headline_surface, headline_reading, headline_ruby) =
            if let Some(q_ste) = meta.self_teach_example.as_ref()
                && q_ste.target_surface.is_some()
            {
                (
                    q_ste.target_surface.clone(),
                    q_ste.target_reading.clone(),
                    q_ste.target_ruby.clone(),
                )
            } else if meta.target_lp.starts_with("lp:morph.")
                && meta.example_parts.target_surface.is_some()
            {
                (
                    meta.example_parts.target_surface.clone(),
                    meta.example_parts.target_reading.clone(),
                    meta.example_parts.target_ruby.clone(),
                )
            } else {
                (
                    ste.target_surface.clone(),
                    ste.target_reading.clone(),
                    ste.target_ruby.clone(),
                )
            };
        let parts = TeachExampleParts {
            target_surface: headline_surface,
            target_reading: headline_reading,
            target_ruby: headline_ruby,
            example_ja: (!ex_meta.answer.trim().is_empty()).then(|| ex_meta.answer.clone()),
            example_reading: ste.example_reading.clone(),
            example_ruby: ex_meta.answer_ruby.clone(),
            example_en: ste.example_en.clone(),
        };
        Some((ste.example.as_str(), parts))
    });
    let mut fallback_parts_owned: Option<TeachExampleParts> = None;
    if dynamic_parts.is_none()
        && meta.target_lp.starts_with("lp:morph.")
        && let Some(q_ste) = meta.self_teach_example.as_ref()
        && q_ste.target_surface.is_some()
        && q_ste.target_surface != meta.example_parts.target_surface
    {
        example_target_surface = meta.example_parts.target_surface.clone();
        let mut parts = meta.example_parts.clone();
        parts.target_surface = q_ste.target_surface.clone();
        parts.target_reading = q_ste.target_reading.clone();
        parts.target_ruby = q_ste.target_ruby.clone();
        fallback_parts_owned = Some(parts);
    }
    let (example_str, example_parts) = match (&dynamic_parts, &fallback_parts_owned) {
        (Some((ex, parts)), _) => (*ex, parts),
        (None, Some(parts)) => (meta.example.as_str(), parts),
        (None, None) => (meta.example.as_str(), &meta.example_parts),
    };
    let mut teaching = json!({
        "explanation": meta.explanation,
        "example": example_str,
        "support": meta.support,
    });
    if let Some(card) = teaching.as_object_mut() {
        if let Ok(Value::Object(parts)) = serde_json::to_value(example_parts) {
            card.extend(parts);
        }
        if let Some(ex_ts) = example_target_surface.filter(|s| !s.trim().is_empty()) {
            card.insert("example_target_surface".to_owned(), json!(ex_ts));
        }
        if let Some(ruby) = &meta.explanation_ruby
            && !ruby.is_empty()
        {
            card.insert("explanation_ruby".to_owned(), json!(ruby));
        }
    }
    teaching
}

/// Credit an open sentence can still earn, from the same session that sets the closing credit.
fn current_sentence_credit_bps(active: &ActiveTurn) -> u16 {
    if active.ready_to_submit() {
        return active.session.metrics().credit_bps;
    }
    let mut credit = FULL_ONE_SHOT_CREDIT_BPS;
    if active.hints_used > 0 {
        return ASSISTED_PARTIAL_CREDIT_BPS;
    }
    for entry in active.session.audit_log() {
        match entry.outcome {
            TurnOutcome::RejectedRegisterMismatch { .. }
            | TurnOutcome::RejectedBranchConflict { .. }
            | TurnOutcome::RejectedContrastNearMiss { .. }
            | TurnOutcome::RejectedOrderingViolation { .. }
            | TurnOutcome::Unrecognized { .. } => return ASSISTED_PARTIAL_CREDIT_BPS,
            TurnOutcome::Filled { .. }
            | TurnOutcome::AlreadyFilledNoOp { .. }
            | TurnOutcome::RejectedLoneFragment { .. } => credit = ITERATIVE_PARTIAL_CREDIT_BPS,
            TurnOutcome::EmptyInputNoOp | TurnOutcome::SessionAlreadyFinalized { .. } => {}
        }
    }
    credit
}

#[allow(clippy::too_many_arguments)]
fn build_pre_close_prompt_json(
    turn_id: &str,
    spec: &PromptSpec,
    placed_fragments: &[String],
    more_needed: bool,
    collapsed_partial: &str,
    hints_used: u32,
    required_register: Option<&str>,
    locked_register: Option<&str>,
    pack_ctx: Option<PackPromptContext<'_>>,
) -> Value {
    if let Some(ctx) = pack_ctx {
        if ctx.in_teach_card {
            let teaching = build_teaching_card_json(ctx.meta, ctx.example_meta);
            let mut obj = json!({
                "turn_id": turn_id,
                "cue_code": ctx.teach_heading,
                "prompt": ctx.meta.prompt,
                "activity_channel": EvidenceChannel::SentenceProduction,
                "status": "teaching",
                "deal_mode": DealMode::Teach,
                "reteach": ctx.reteach,
                "stage": "teaching",
                "scaffolded": true,
                "teaching": teaching,
                "placed_fragments": [],
                "collapsed_partial": collapsed_partial,
                "more_needed": true,
                "ready_to_submit": false,
                "hints_used": 0,
                "band": spec.band,
                "fixture_kind": spec.fixture_kind,
                "rubric_points_eligible": false,
            });
            attach_register_fields(&mut obj, required_register, locked_register);
            return obj;
        }
        let mut obj = json!({
            "turn_id": turn_id,
            "cue_code": ctx.meta.prompt,
            "prompt": ctx.meta.prompt,
            "activity_channel": EvidenceChannel::SentenceProduction,
            "status": if more_needed { "in_progress" } else { "ready_to_submit" },
            "deal_mode": ctx.effective_deal_mode,
            "reteach": ctx.reteach,
            "stage": "practice",
            "scaffolded": ctx.scaffolded,
            "placed_fragments": placed_fragments,
            "collapsed_partial": collapsed_partial,
            "more_needed": more_needed,
            "ready_to_submit": !more_needed,
            "hints_used": hints_used,
            "band": spec.band,
            "fixture_kind": spec.fixture_kind,
            "rubric_points_eligible": false,
        });
        if let Some(map) = obj.as_object_mut() {
            if ctx.include_teaching {
                map.insert(
                    "teaching".to_owned(),
                    build_teaching_card_json(ctx.meta, ctx.example_meta),
                );
            }
            if !ctx.meta.slot_ruby.is_empty() {
                map.insert(
                    "placed_fragments_ruby".to_owned(),
                    json!(build_placed_fragments_ruby(
                        &ctx.meta.slot_ruby,
                        placed_fragments
                    )),
                );
            }
            if ctx.scaffolded && !ctx.meta.support.is_empty() {
                map.insert("support".to_owned(), json!(ctx.meta.support));
            }
            if let Some(ref gv) = ctx.guidance_view {
                attach_guidance_fields(map, gv, None);
            } else if hints_used > 0 {
                map.insert("hint_cues".to_owned(), json!([ctx.meta.hint]));
                if let Some(ruby) = &ctx.meta.hint_ruby
                    && !ruby.is_empty()
                {
                    map.insert("hint_cues_ruby".to_owned(), json!([ruby]));
                }
                map.insert("hints_exhausted".to_owned(), json!(true));
            }
        }
        attach_register_fields(&mut obj, required_register, locked_register);
        return obj;
    }

    let mut obj = json!({
        "turn_id": turn_id,
        "cue_code": spec.prompt_token,
        "activity_channel": EvidenceChannel::SentenceProduction,
        "status": if more_needed { "in_progress" } else { "ready_to_submit" },
        "placed_fragments": placed_fragments,
        "collapsed_partial": collapsed_partial,
        "more_needed": more_needed,
        "ready_to_submit": !more_needed,
        "hints_used": hints_used,
        "band": spec.band,
        "fixture_kind": spec.fixture_kind,
        "rubric_points_eligible": spec.rubric_points_eligible,
    });
    attach_register_fields(&mut obj, required_register, locked_register);
    obj
}

fn attach_register_fields(obj: &mut Value, required: Option<&str>, locked: Option<&str>) {
    let Some(map) = obj.as_object_mut() else {
        return;
    };
    if let Some(req) = required {
        map.insert("required_register".to_owned(), json!(req));
    }
    if let Some(reg) = locked {
        map.insert("locked_register".to_owned(), json!(reg));
    }
}

fn outcome_register_mismatch(outcome: &TurnOutcome) -> Option<(String, String)> {
    match outcome {
        TurnOutcome::RejectedRegisterMismatch {
            required, actual, ..
        } => Some((
            required.as_branch_value().to_owned(),
            actual.as_branch_value().to_owned(),
        )),
        TurnOutcome::RejectedBranchConflict {
            branch_key,
            locked_value,
            attempted_value,
            ..
        } if branch_key == "register" => Some((locked_value.clone(), attempted_value.clone())),
        _ => None,
    }
}

fn attach_register_mismatch(obj: &mut Value, mismatch: Option<&(String, String)>) {
    if let Some((expected, detected)) = mismatch
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("expected_register".to_owned(), json!(expected));
        map.insert("detected_register".to_owned(), json!(detected));
    }
}

fn extract_near_miss_hint_with_ruby(
    meta: Option<&PackItemMeta>,
    session: &GradeSession,
    origin_mode: DealMode,
) -> (Option<String>, Option<Vec<RubySegment>>) {
    if origin_mode == DealMode::Placement {
        return (None, None);
    }
    let Some(meta) = meta else {
        return (None, None);
    };
    for (slot_id, real) in session.last_contrast_near_misses() {
        if let Some(hint) = meta
            .near_miss_hints
            .get(slot_id.as_str())
            .and_then(|by_surf| by_surf.get(&real.canonical_display))
        {
            let ruby = meta
                .near_miss_hints_ruby
                .get(slot_id.as_str())
                .and_then(|by_surf| by_surf.get(&real.canonical_display))
                .filter(|segs| !segs.is_empty())
                .cloned();
            return (Some(hint.clone()), ruby);
        }
    }
    (None, None)
}

fn push_tried_attempt_dedup(
    list: &mut Vec<TriedAttemptRecord>,
    raw_input: String,
    normalized_input: String,
) {
    let raw_trimmed = raw_input.trim().to_owned();
    if raw_trimmed.is_empty() {
        return;
    }
    let norm_trimmed = normalized_input.trim().to_owned();
    let basis = if norm_trimmed.is_empty() {
        &raw_trimmed
    } else {
        &norm_trimmed
    };
    let hira = to_hiragana(basis);
    let dedup_key = if hira.is_empty() {
        basis.to_owned()
    } else {
        hira
    };
    if list.iter().any(|existing| existing.dedup_key == dedup_key) {
        return;
    }
    list.push(TriedAttemptRecord {
        raw_input: raw_trimmed,
        normalized_input: norm_trimmed,
        dedup_key,
    });
    if list.len() > MAX_TRIED_ATTEMPTS {
        let excess = list.len() - MAX_TRIED_ATTEMPTS;
        list.drain(..excess);
    }
}

fn record_journal_tried_attempt(active: &mut ActiveTurn, entry: &CoreJournalEntry) {
    match entry {
        CoreJournalEntry::Input { input, raw_input }
        | CoreJournalEntry::TriedOnly { input, raw_input } => {
            let raw = raw_input.as_deref().unwrap_or(input.as_str()).to_owned();
            push_tried_attempt_dedup(&mut active.tried_attempts, raw, input.clone());
        }
        CoreJournalEntry::LoneFragment {
            raw_input: Some(raw),
        } => {
            push_tried_attempt_dedup(&mut active.tried_attempts, raw.clone(), raw.clone());
        }
        CoreJournalEntry::UnfinishedInput {
            raw_input: Some(raw),
            converted,
        } => {
            let norm = converted.as_deref().unwrap_or(raw.as_str()).to_owned();
            push_tried_attempt_dedup(&mut active.tried_attempts, raw.clone(), norm);
        }
        CoreJournalEntry::LoneFragment { raw_input: None }
        | CoreJournalEntry::UnfinishedInput {
            raw_input: None, ..
        }
        | CoreJournalEntry::NoOp
        | CoreJournalEntry::BeginPractice
        | CoreJournalEntry::OffTarget { .. }
        | CoreJournalEntry::MovedOn
        | CoreJournalEntry::Nudge { .. } => {}
    }
}

fn strip_jp_punctuation(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '、' | '。' | '！' | '？' | '!' | '?'))
        .collect()
}

fn off_target_focus(target_lp: &str) -> &'static str {
    let kind = target_lp
        .strip_prefix("lp:")
        .and_then(|rest| rest.split('.').next())
        .unwrap_or("");
    match kind {
        "gram" | "disc" | "exc" => "grammar",
        "lex" => "word",
        "colloc" => "phrase",
        "morph" => "form",
        "reg" => "tone",
        _ => "",
    }
}

fn build_off_target_json(active: &ActiveTurn, target_lp: &str) -> Value {
    let answers: Vec<&str> = active.off_target.iter().map(|o| o.text.as_str()).collect();
    json!({
        "answers": answers,
        "cue_step": active.cue_step,
        "focus": off_target_focus(target_lp),
    })
}

fn resolve_off_target_note<'a>(
    meta: &'a PackItemMeta,
    lattice: &RealizationLattice,
    key: &str,
) -> Option<(&'a str, Option<&'a [RubySegment]>)> {
    if let Some(note) = meta.off_target_notes.get(key) {
        let ruby = meta
            .off_target_notes_ruby
            .get(key)
            .filter(|segs| !segs.is_empty())
            .map(Vec::as_slice);
        return Some((note.as_str(), ruby));
    }
    if key.starts_with("part:") || meta.off_target_notes.is_empty() {
        return None;
    }
    let mut best: Option<(usize, &str, Option<&[RubySegment]>)> = None;
    for slot in &lattice.slots {
        for real in &slot.realizations {
            if !real.is_alternate_only
                || real
                    .probed_lps
                    .iter()
                    .any(|lp| lp.as_str() == meta.target_lp)
            {
                continue;
            }
            let frag = strip_jp_punctuation(&real.canonical_display);
            if frag.is_empty() || !key.contains(&frag) {
                continue;
            }
            let part_key = format!("part:{frag}");
            if let Some(note) = meta.off_target_notes.get(&part_key) {
                let ruby = meta
                    .off_target_notes_ruby
                    .get(&part_key)
                    .filter(|segs| !segs.is_empty())
                    .map(Vec::as_slice);
                if best.is_none_or(|(prev_len, _, _)| frag.len() > prev_len) {
                    best = Some((frag.len(), note.as_str(), ruby));
                }
            }
        }
    }
    best.map(|(_, note, ruby)| (note, ruby))
}

fn build_off_target_notes_json(active: &ActiveTurn, meta: &PackItemMeta) -> Vec<Value> {
    let lattice = active.session.lattice();
    let entries: Vec<Value> = active
        .off_target
        .iter()
        .map(|rec| {
            let mut obj = serde_json::Map::new();
            obj.insert("text".to_owned(), json!(rec.text));
            if let Some((note, ruby)) = resolve_off_target_note(meta, lattice, &rec.key) {
                obj.insert("note".to_owned(), json!(note));
                if let Some(segs) = ruby {
                    obj.insert("note_ruby".to_owned(), json!(segs));
                }
            }
            Value::Object(obj)
        })
        .collect();
    if entries.iter().any(|v| v.get("note").is_some()) {
        entries
    } else {
        Vec::new()
    }
}

struct PrefetchBatchDraft {
    cards: Vec<Value>,
    issued_cards: Vec<IssuedPrefetchCard>,
    had_unclosed_prev: bool,
    zero_content_status: Option<&'static str>,
}

struct DetectedOffTarget {
    key: String,
    display: String,
}

fn combined_off_target_display(
    lv: &kg_grade::LearnerView,
    pack_meta: Option<&PackItemMeta>,
    fallback: &str,
) -> String {
    if !lv.placed_fragments.is_empty() {
        let combined: String = if let Some(meta) = pack_meta
            && !meta.slot_ruby.is_empty()
        {
            lv.placed_fragments
                .iter()
                .map(|frag| {
                    meta.slot_ruby.get(frag).map_or_else(
                        || frag.clone(),
                        |segs| segs.iter().map(|s| s.text.as_str()).collect::<String>(),
                    )
                })
                .collect()
        } else {
            lv.placed_fragments.concat()
        };
        if !combined.trim().is_empty() {
            return combined;
        }
    }
    if !lv.collapsed_partial.trim().is_empty() && !lv.collapsed_partial.contains("___") {
        return lv.collapsed_partial.trim().to_owned();
    }
    fallback.to_owned()
}

fn detect_off_target(
    active: &ActiveTurn,
    pack_meta: Option<&PackItemMeta>,
    normalized_input: &str,
) -> Option<DetectedOffTarget> {
    let target = pack_meta
        .map(|m| m.target_lp.as_str())
        .filter(|s| !s.is_empty())?;
    if active.origin_mode == DealMode::Placement {
        return None;
    }
    let had_prior_placed = !active.session.learner_view().placed_fragments.is_empty();
    let mut probe = active.session.clone();
    let probe_turn = probe.submit(normalized_input);
    if !matches!(probe_turn.outcome, TurnOutcome::Filled { .. }) {
        return None;
    }
    let mut clean = active.clean_session.clone();
    let clean_turn = clean.submit(normalized_input);
    let target_id = GradeLpId::new(target.to_owned());
    if clean.status() == SessionStatus::Completed {
        let kind = clean.evidence().get(&target_id).copied();
        if matches!(
            kind,
            Some(GradeEvidenceKind::UnaidedCorrect | GradeEvidenceKind::AssistedOrHint)
        ) {
            return None;
        }
        let trimmed = normalized_input.trim();
        let display = if had_prior_placed {
            combined_off_target_display(&clean_turn.learner_view, pack_meta, trimmed)
        } else {
            trimmed.to_owned()
        };
        return Some(DetectedOffTarget {
            key: strip_jp_punctuation(&clean_turn.learner_view.collapsed_partial),
            display,
        });
    }
    let takes_target_place = clean_turn.feedback.iter().any(|fb| {
        matches!(
            fb,
            kg_grade::FeedbackCode::AcceptedAlternateMeaning {
                uncredited_target_lps,
                ..
            } if uncredited_target_lps.contains(&target_id)
        )
    });
    if !takes_target_place {
        return None;
    }
    let mut before = active.session.learner_view().placed_fragments;
    let mut added = Vec::new();
    for frag in probe_turn.learner_view.placed_fragments {
        if let Some(idx) = before.iter().position(|prev| prev == &frag) {
            before.remove(idx);
        } else {
            added.push(frag);
        }
    }
    Some(DetectedOffTarget {
        key: format!("part:{}", strip_jp_punctuation(&added.join(""))),
        display: format!("{}…", normalized_input.trim()),
    })
}

fn record_off_target_step(
    active: &mut ActiveTurn,
    normalized_input: &str,
    raw_input: Option<String>,
    detected: DetectedOffTarget,
) -> (bool, CoreJournalEntry) {
    let repeat = active.off_target.iter().any(|o| o.key == detected.key);
    if repeat {
        return (true, CoreJournalEntry::NoOp);
    }
    let trimmed = normalized_input.trim();
    let stored_display = (!detected.key.starts_with("part:") && detected.display != trimmed)
        .then(|| detected.display.clone());
    active.off_target.push(OffTargetRecord {
        text: detected.display,
        key: detected.key.clone(),
    });
    active.cue_step = active
        .cue_step
        .saturating_add(1)
        .min(MAX_OFF_TARGET_CUE_STEP);
    (
        false,
        CoreJournalEntry::OffTarget {
            input: normalized_input.to_owned(),
            raw_input,
            key: detected.key,
            display: stored_display,
        },
    )
}

fn apply_journal_entry(active: &mut ActiveTurn, entry: &CoreJournalEntry) {
    match entry {
        CoreJournalEntry::Input { input, .. } => {
            active.in_teach_card = false;
            let turn = active.session.submit(input);
            if matches!(turn.outcome, TurnOutcome::Filled { .. }) {
                let _ = active.clean_session.submit(input);
            } else if !active.off_target.is_empty()
                && !matches!(
                    turn.outcome,
                    TurnOutcome::AlreadyFilledNoOp { .. }
                        | TurnOutcome::EmptyInputNoOp
                        | TurnOutcome::SessionAlreadyFinalized { .. }
                )
            {
                active.cue_step = active
                    .cue_step
                    .saturating_add(1)
                    .min(MAX_OFF_TARGET_CUE_STEP);
            }
        }
        CoreJournalEntry::LoneFragment { .. } => {
            if !active.off_target.is_empty() {
                active.cue_step = active
                    .cue_step
                    .saturating_add(1)
                    .min(MAX_OFF_TARGET_CUE_STEP);
            }
        }
        CoreJournalEntry::BeginPractice => {
            active.in_teach_card = false;
        }
        CoreJournalEntry::OffTarget {
            input,
            key,
            display,
            ..
        } => {
            active.in_teach_card = false;
            if !active.off_target.iter().any(|o| o.key == *key) {
                let trimmed = input.trim();
                let text = match display.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(disp) => disp.to_owned(),
                    None if key.starts_with("part:") && !trimmed.ends_with('…') => {
                        format!("{trimmed}…")
                    }
                    None => trimmed.to_owned(),
                };
                active.off_target.push(OffTargetRecord {
                    text,
                    key: key.clone(),
                });
                active.cue_step = active
                    .cue_step
                    .saturating_add(1)
                    .min(MAX_OFF_TARGET_CUE_STEP);
            }
        }
        CoreJournalEntry::MovedOn => {
            active.moved_on = true;
        }
        CoreJournalEntry::Nudge { slot_id, kind } => {
            let sid = SlotId(slot_id.clone());
            let _ = active.session.apply_hint(&sid);
            active.hinted_slots.insert(sid.clone());
            active.shown_cues.insert((sid, *kind));
            active.hints_used += 1;
        }
        CoreJournalEntry::TriedOnly { .. }
        | CoreJournalEntry::NoOp
        | CoreJournalEntry::UnfinishedInput { .. } => {}
    }
}

enum ProductionStepKind {
    Dedicated {
        sched_kind: ScheduleEvidenceKind,
        rating_override: Option<Rating>,
        is_one_shot: bool,
    },
    ImplicitSupporting {
        rating: Rating,
    },
    NonEvidence {
        sched_kind: ScheduleEvidenceKind,
    },
}

fn implicit_supporting_rating(lp_id: &str) -> Rating {
    if lp_id.starts_with("lp:lex.") {
        Rating::Good
    } else {
        Rating::Hard
    }
}

fn is_supporting_lp_clean_in_turn(turn: &ActiveTurn, lp_id: &str) -> bool {
    let lattice = turn.session.lattice();
    let mut matched_any = false;
    for (slot_id, filled) in turn.session.filled_slots() {
        let exposes_lp = lattice
            .slots
            .iter()
            .find(|s| &s.id == slot_id)
            .and_then(|s| {
                s.realizations
                    .iter()
                    .find(|r| r.id == filled.realization_id)
            })
            .is_some_and(|r| r.exposed_lps.iter().any(|lp| lp.0 == lp_id));
        if exposes_lp {
            matched_any = true;
            let slot_clean = !filled.had_hint
                && !filled.had_prior_error
                && !turn.session.hinted_slots().contains(slot_id)
                && !turn.session.errored_slots().contains(slot_id)
                && !turn.session.feedback_tainted_slots().contains(slot_id)
                && !turn.hinted_slots.contains(slot_id)
                && !turn.shown_cues.iter().any(|(sid, _)| sid == slot_id);
            if !slot_clean {
                return false;
            }
        }
    }
    if let Some(alt) = turn.session.completed_alt()
        && alt.exposed_lps.iter().any(|lp| lp.0 == lp_id)
    {
        matched_any = true;
        let alt_clean = !turn.session.had_any_hint()
            && !turn.session.had_any_error()
            && turn.session.hinted_slots().is_empty()
            && turn.session.errored_slots().is_empty()
            && turn.session.feedback_tainted_slots().is_empty()
            && turn.hinted_slots.is_empty()
            && turn.shown_cues.is_empty();
        if !alt_clean {
            return false;
        }
    }
    matched_any
}

fn map_evidence_for_turn(
    origin_mode: DealMode,
    srs_update_eligible: bool,
    target_lp: Option<&str>,
    cue_step: u8,
    records: Vec<LpEvidenceRecord>,
) -> Vec<LpEvidenceRecord> {
    if !srs_update_eligible {
        // Non-SRS-eligible turns (CooldownRefresh, VoluntaryRefresh < 6h,
        // ExposureOnlyWhilePaused) record ExposedOnly for passes and errors alike
        // so FSRS-7 memory state is never mutated (`srs-scheduler.md` §1.4 #6, §7.1 Tier 6).
        return records
            .into_iter()
            .map(|mut rec| {
                if matches!(
                    rec.kind,
                    StoreEvidenceKind::UnaidedCorrect
                        | StoreEvidenceKind::UnaidedError
                        | StoreEvidenceKind::AssistedOrHint
                ) {
                    rec.kind = StoreEvidenceKind::ExposedOnly;
                }
                rec
            })
            .collect();
    }
    if origin_mode == DealMode::Teach {
        // Keep teaching-on-screen first tries from entering SRS as unaided recall;
        // a later unscaffolded Practice or Review earns UnaidedCorrect.
        return records
            .into_iter()
            .map(|mut rec| {
                if rec.kind == StoreEvidenceKind::UnaidedCorrect {
                    rec.kind = StoreEvidenceKind::AssistedOrHint;
                }
                rec
            })
            .collect();
    }
    if cue_step >= 2
        && let Some(target) = target_lp
    {
        return records
            .into_iter()
            .map(|mut rec| {
                if rec.lp_id == target && rec.kind == StoreEvidenceKind::UnaidedCorrect {
                    rec.kind = StoreEvidenceKind::AssistedOrHint;
                }
                rec
            })
            .collect();
    }
    records
}

fn is_non_teach_pack_turn(origin_mode: DealMode, in_teach_card: bool, reteach: bool) -> bool {
    !in_teach_card && (origin_mode != DealMode::Teach || reteach)
}

fn upsert_lp_evidence(records: &mut Vec<LpEvidenceRecord>, lp_id: &str, kind: StoreEvidenceKind) {
    if let Some(existing) = records.iter_mut().find(|r| r.lp_id == lp_id) {
        existing.kind = kind;
    } else {
        records.push(LpEvidenceRecord {
            lp_id: lp_id.to_owned(),
            kind,
        });
    }
}

fn record_turn_evidence(turn: &mut ActivePedagogyTurn, evidence: &[LpEvidenceRecord]) {
    for rec in evidence {
        match rec.kind {
            StoreEvidenceKind::UnaidedError => {
                turn.error_lps.insert(rec.lp_id.clone());
            }
            StoreEvidenceKind::UnaidedCorrect => {
                turn.unaided_correct_lps.insert(rec.lp_id.clone());
            }
            _ => {}
        }
    }
}

fn is_symbolic_lone_fragment(raw_input: &str) -> bool {
    raw_input.trim().starts_with("sym_frag_")
}

fn outcome_feedback_code(outcome: &TurnOutcome) -> &'static str {
    match outcome {
        TurnOutcome::Filled { .. } => "SLOT_FILLED",
        TurnOutcome::AlreadyFilledNoOp { .. } => "NOOP_ALREADY_FILLED",
        TurnOutcome::EmptyInputNoOp => "NOOP_EMPTY_INPUT",
        TurnOutcome::SessionAlreadyFinalized { .. } => "NOOP_ALREADY_COMPLETED",
        TurnOutcome::RejectedRegisterMismatch { .. } => "REJECT_REGISTER_MISMATCH",
        TurnOutcome::RejectedBranchConflict { .. } => "REJECT_BRANCH_CONFLICT",
        TurnOutcome::RejectedContrastNearMiss { .. } => "REJECT_CONTRAST_NEAR_MISS",
        TurnOutcome::RejectedOrderingViolation { .. } => "REJECT_ORDERING_VIOLATION",
        TurnOutcome::RejectedLoneFragment { .. } => "REJECT_LONE_FRAGMENT",
        TurnOutcome::Unrecognized { .. } => "REJECT_UNMATCHED_TOKEN",
    }
}

fn map_register(reg: RegisterFormality) -> Register {
    match reg {
        RegisterFormality::Casual => Register::Casual,
        RegisterFormality::Polite => Register::Polite,
        RegisterFormality::Formal => Register::Formal,
        RegisterFormality::Written => Register::Written,
        RegisterFormality::Kenjougo => Register::Kenjougo,
        RegisterFormality::Sonkeigo => Register::Sonkeigo,
    }
}

fn grade_to_store_evidence(kind: GradeEvidenceKind) -> StoreEvidenceKind {
    match kind {
        GradeEvidenceKind::UnaidedCorrect => StoreEvidenceKind::UnaidedCorrect,
        GradeEvidenceKind::UnaidedError => StoreEvidenceKind::UnaidedError,
        GradeEvidenceKind::AssistedOrHint => StoreEvidenceKind::AssistedOrHint,
        GradeEvidenceKind::ExposedOnly => StoreEvidenceKind::ExposedOnly,
        GradeEvidenceKind::Unobserved => StoreEvidenceKind::Unobserved,
        GradeEvidenceKind::AbstainUnseenAlt => StoreEvidenceKind::AbstainUnseenAlt,
    }
}

fn store_to_schedule_evidence(kind: StoreEvidenceKind) -> ScheduleEvidenceKind {
    match kind {
        StoreEvidenceKind::UnaidedCorrect => ScheduleEvidenceKind::UnaidedCorrect,
        StoreEvidenceKind::UnaidedError => ScheduleEvidenceKind::UnaidedError,
        StoreEvidenceKind::AssistedOrHint => ScheduleEvidenceKind::AssistedOrHint,
        StoreEvidenceKind::ExposedOnly => ScheduleEvidenceKind::ExposedOnly,
        StoreEvidenceKind::Unobserved => ScheduleEvidenceKind::Unobserved,
        StoreEvidenceKind::AbstainUnseenAlt => ScheduleEvidenceKind::AbstainUnseenAlt,
    }
}

fn evidence_delta(
    before: &BTreeMap<GradeLpId, GradeEvidenceKind>,
    after: &BTreeMap<GradeLpId, GradeEvidenceKind>,
) -> Vec<LpEvidenceRecord> {
    after
        .iter()
        .filter(|(lp, kind)| before.get(*lp) != Some(*kind))
        .map(|(lp, kind)| LpEvidenceRecord {
            lp_id: lp.0.clone(),
            kind: grade_to_store_evidence(*kind),
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
struct ClosureEvidenceView {
    lp_id: String,
    kind: StoreEvidenceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<String>,
}

impl CoreSessionEngine {
    fn build_attempt_diffs_for_turn(
        &self,
        prompt_id: &str,
        tried_attempts: &[TriedAttemptRecord],
    ) -> Vec<AttemptDiff> {
        if tried_attempts.is_empty() {
            return Vec::new();
        }
        let Some((lattice, _)) = self.lattices.get(prompt_id) else {
            return Vec::new();
        };
        let partials = self
            .host_partials
            .get(prompt_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let alts = self
            .sentence_alternatives
            .get(prompt_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let extra_readings: Vec<(String, String)> = self
            .pack_meta
            .get(prompt_id)
            .map(|meta| {
                meta.slot_ruby
                    .iter()
                    .map(|(surf, segs)| {
                        let text: String = segs.iter().map(|seg| seg.text.as_str()).collect();
                        let read: String = segs
                            .iter()
                            .map(|seg| seg.reading.as_deref().unwrap_or(&seg.text))
                            .collect();
                        if text != *surf {
                            (text, read)
                        } else {
                            (surf.clone(), read)
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let accepted_slot_paths = collect_accepted_hiragana_slot_paths_with_alts(lattice, alts);
        tried_attempts
            .iter()
            .map(|rec| {
                let norm_hira = normalize_attempt_with_lattice_and_alts(
                    &rec.normalized_input,
                    lattice,
                    partials,
                    alts,
                    &extra_readings,
                );
                diff_attempt_against_slot_paths(&rec.raw_input, &norm_hira, &accepted_slot_paths)
            })
            .collect()
    }

    fn build_closure_evidence(&self, records: Vec<LpEvidenceRecord>) -> Vec<ClosureEvidenceView> {
        records
            .into_iter()
            .map(|rec| {
                let canonical = self.canonical_lp_id(&rec.lp_id).to_owned();
                ClosureEvidenceView {
                    label: self.lp_labels.get(&canonical).cloned(),
                    lp_id: canonical,
                    kind: rec.kind,
                }
            })
            .collect()
    }

    fn canonical_inter_slot_gaps(
        meta: &PackItemMeta,
        session: &GradeSession,
        placed_fragments: &[String],
    ) -> Option<(Vec<String>, Vec<String>)> {
        let lattice = session.lattice();
        let mut ordered: Vec<&SlotSpec> = lattice.slots.iter().collect();
        ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
        if placed_fragments.len() != ordered.len() || ordered.is_empty() {
            return None;
        }
        let canon_displays: Vec<String> = ordered
            .iter()
            .filter_map(|slot| {
                slot.realizations
                    .iter()
                    .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)
                    .map(|r| r.canonical_display.clone())
            })
            .collect();
        if canon_displays.len() != ordered.len() {
            return None;
        }
        let canon_surfs: Vec<String> = canon_displays
            .iter()
            .map(|cd| Self::slot_display_surface(cd, Some(meta)))
            .collect();
        let gaps = extract_canonical_answer_gaps(&meta.answer, &canon_surfs)?;
        Some((canon_displays, gaps))
    }

    fn build_completion_answer_ruby_and_glosses(
        &self,
        meta: &PackItemMeta,
        session: &GradeSession,
        placed_fragments: &[String],
    ) -> (Vec<RubySegment>, Vec<AnswerGlossPart>) {
        if meta.answer_ruby.is_empty() {
            return (Vec::new(), meta.answer_glosses.clone());
        }
        let lattice = session.lattice();
        let fragment_segs: Vec<(String, Vec<RubySegment>)> =
            if let Some(alt) = session.completed_alt()
                && let Some(whole_segs) = meta.slot_ruby.get(&alt.canonical_display)
                && placed_fragments
                    .iter()
                    .any(|f| !meta.slot_ruby.contains_key(f))
            {
                vec![(alt.canonical_display.clone(), whole_segs.clone())]
            } else {
                placed_fragments
                    .iter()
                    .map(|frag| {
                        let segs = meta.slot_ruby.get(frag).cloned().unwrap_or_else(|| {
                            vec![RubySegment {
                                text: frag.clone(),
                                reading: None,
                            }]
                        });
                        (frag.clone(), segs)
                    })
                    .collect()
            };

        let is_alt = session.completed_alt().is_some();
        let gaps_info = Self::canonical_inter_slot_gaps(meta, session, placed_fragments)
            .filter(|(_, gaps)| gaps.len() == fragment_segs.len() + 1);
        let kept_inter_gaps: Vec<Option<String>> = (0..fragment_segs.len())
            .map(|idx| {
                let (canon_displays, gaps) = gaps_info.as_ref()?;
                let gap = &gaps[idx + 1];
                if gap.is_empty() {
                    return None;
                }
                let keep_gap = if !is_alt {
                    true
                } else if idx + 1 == fragment_segs.len() {
                    !gap.is_empty()
                } else {
                    is_sentence_boundary_punct(gap)
                        && slot_shares_stem(&placed_fragments[idx], &canon_displays[idx])
                        && slot_shares_stem(&placed_fragments[idx + 1], &canon_displays[idx + 1])
                };
                keep_gap.then(|| gap.clone())
            })
            .collect();

        let mut raw_ruby: Vec<RubySegment> = Vec::new();
        if let Some((_, gaps)) = &gaps_info
            && !gaps[0].is_empty()
        {
            raw_ruby.push(RubySegment {
                text: gaps[0].clone(),
                reading: None,
            });
        }
        for (idx, (_, segs)) in fragment_segs.iter().enumerate() {
            raw_ruby.extend(segs.iter().cloned());
            if let Some(gap) = &kept_inter_gaps[idx] {
                raw_ruby.push(RubySegment {
                    text: gap.clone(),
                    reading: None,
                });
            }
        }
        let punct = lattice.terminal_punctuation.as_str();
        if !punct.is_empty() && !ruby_segments_text(&raw_ruby).ends_with(punct) {
            raw_ruby.push(RubySegment {
                text: punct.to_owned(),
                reading: None,
            });
        }
        let alt_ruby = merge_ruby_segments_local(raw_ruby);
        let alt_text = ruby_segments_text(&alt_ruby);
        let meta_text = ruby_segments_text(&meta.answer_ruby);
        if (!is_alt && strip_jp_punctuation(&alt_text) == strip_jp_punctuation(&meta_text))
            || (meta.slot_ruby.is_empty() && is_canonical_slot_completion(lattice, session))
        {
            return (meta.answer_ruby.clone(), meta.answer_glosses.clone());
        }

        let frag_surfs: Vec<String> = fragment_segs
            .iter()
            .map(|(_, segs)| ruby_segments_text(segs))
            .collect();
        let slot_lps_list = collect_completion_slot_lps(lattice, session, fragment_segs.len());
        let mut alt_glosses = Vec::new();
        if let Some((_, gaps)) = &gaps_info
            && !gaps[0].is_empty()
        {
            alt_glosses.push(AnswerGlossPart {
                surface: gaps[0].clone(),
                reading: None,
                gloss: None,
                form_glosses: Vec::new(),
            });
        }
        for (idx, (frag, segs)) in fragment_segs.iter().enumerate() {
            let slot_lps = slot_lps_list.get(idx).map(Vec::as_slice).unwrap_or(&[]);
            let next_gap = kept_inter_gaps[idx].as_deref();
            let is_clause_end = idx + 1 == fragment_segs.len()
                || next_gap.is_some_and(is_sentence_boundary_punct);
            let ends_with_question = punct == "？"
                || punct == "?"
                || meta.answer.trim_end().ends_with(['？', '?'])
                || next_gap.is_some_and(|g| g.contains('？') || g.contains('?'));
            let ctx = FragGlossContext {
                prev_surf: idx.checked_sub(1).map(|i| frag_surfs[i].as_str()),
                next_surf: (idx + 1 < frag_surfs.len() && !is_clause_end)
                    .then(|| frag_surfs[idx + 1].as_str()),
                is_clause_end,
                ends_with_question,
                is_sentence_alt: is_alt,
            };
            alt_glosses.extend(self.gloss_parts_for_fragment(meta, frag, segs, slot_lps, &ctx));
            if let Some(gap) = next_gap {
                alt_glosses.push(AnswerGlossPart {
                    surface: gap.to_owned(),
                    reading: None,
                    gloss: None,
                    form_glosses: Vec::new(),
                });
            }
        }
        if !punct.is_empty() {
            let joined: String = alt_glosses.iter().map(|g| g.surface.as_str()).collect();
            if !joined.ends_with(punct) {
                alt_glosses.push(AnswerGlossPart {
                    surface: punct.to_owned(),
                    reading: None,
                    gloss: None,
                    form_glosses: Vec::new(),
                });
            }
        }
        let gloss_surface: String = alt_glosses.iter().map(|g| g.surface.as_str()).collect();
        if gloss_surface != alt_text {
            alt_glosses = Vec::new();
            if let Some((_, gaps)) = &gaps_info
                && !gaps[0].is_empty()
            {
                alt_glosses.push(AnswerGlossPart {
                    surface: gaps[0].clone(),
                    reading: None,
                    gloss: None,
                    form_glosses: Vec::new(),
                });
            }
            for (idx, (_, segs)) in fragment_segs.iter().enumerate() {
                let surf = ruby_segments_text(segs);
                let read = ruby_segments_reading(segs);
                alt_glosses.push(AnswerGlossPart {
                    reading: (read != surf).then_some(read),
                    surface: surf,
                    gloss: None,
                    form_glosses: Vec::new(),
                });
                if let Some(gap) = &kept_inter_gaps[idx] {
                    alt_glosses.push(AnswerGlossPart {
                        surface: gap.clone(),
                        reading: None,
                        gloss: None,
                        form_glosses: Vec::new(),
                    });
                }
            }
            if !punct.is_empty() {
                let joined: String = alt_glosses.iter().map(|g| g.surface.as_str()).collect();
                if !joined.ends_with(punct) {
                    alt_glosses.push(AnswerGlossPart {
                        surface: punct.to_owned(),
                        reading: None,
                        gloss: None,
                        form_glosses: Vec::new(),
                    });
                }
            }
        }
        (alt_ruby, alt_glosses)
    }

    fn render_completed_sentence_from_ruby(
        meta: &PackItemMeta,
        session: &GradeSession,
        placed_fragments: &[String],
        ans_ruby: &[RubySegment],
    ) -> String {
        let fallback = ruby_segments_text(ans_ruby);
        if session.completed_alt().is_none()
            && strip_jp_punctuation(&fallback)
                == strip_jp_punctuation(&ruby_segments_text(&meta.answer_ruby))
        {
            return fallback;
        }
        let Some((canon_displays, gaps)) =
            Self::canonical_inter_slot_gaps(meta, session, placed_fragments)
        else {
            return fallback;
        };
        let is_alt = session.completed_alt().is_some();
        let mut out = String::new();
        out.push_str(&gaps[0]);
        for (idx, frag) in placed_fragments.iter().enumerate() {
            let surf = Self::slot_display_surface(frag, Some(meta));
            out.push_str(&surf);
            let gap = &gaps[idx + 1];
            let keep_gap = if !is_alt {
                true
            } else if idx + 1 == placed_fragments.len() {
                !gap.is_empty()
            } else {
                is_sentence_boundary_punct(gap)
                    && slot_shares_stem(frag, &canon_displays[idx])
                    && slot_shares_stem(&placed_fragments[idx + 1], &canon_displays[idx + 1])
            };
            if keep_gap {
                out.push_str(gap);
            }
        }
        let punct = session.lattice().terminal_punctuation.as_str();
        if !punct.is_empty() && !out.ends_with(punct) {
            out.push_str(punct);
        }
        out
    }

    fn gloss_parts_for_fragment(
        &self,
        meta: &PackItemMeta,
        frag: &str,
        segs: &[RubySegment],
        slot_lps: &[String],
        ctx: &FragGlossContext<'_>,
    ) -> Vec<AnswerGlossPart> {
        let frag_surf = ruby_segments_text(segs);
        let frag_read = ruby_segments_reading(segs);
        let opt_read = (frag_read != frag_surf).then(|| frag_read.clone());

        if let Some(exact) = meta
            .answer_glosses
            .iter()
            .find(|p| p.surface == frag_surf)
        {
            return vec![exact.clone()];
        }

        if let Some(canon_part) = meta
            .answer_glosses
            .iter()
            .filter(|p| {
                !p.surface.is_empty()
                    && p.surface.len() < frag_surf.len()
                    && frag_surf.starts_with(&p.surface)
                    && !is_jp_punct_only(&p.surface)
                    && {
                        let tail = &frag_surf[p.surface.len()..];
                        is_known_particle(tail)
                            || meta.answer_glosses.iter().any(|q| q.surface == tail)
                            || (!self.surface_gloss_map.contains_key(&frag_surf)
                                && !self.inflected_surface_gloss_map.contains_key(&frag_surf))
                    }
            })
            .max_by_key(|p| p.surface.len())
        {
            let tail = &frag_surf[canon_part.surface.len()..];
            let canon_read = canon_part
                .reading
                .as_deref()
                .unwrap_or(canon_part.surface.as_str());
            let tail_reading = frag_read
                .strip_prefix(canon_read)
                .filter(|r| !r.is_empty())
                .map(ToOwned::to_owned)
                .or_else(|| slice_ruby_suffix(segs, tail.len()));
            let tail_part = self.lookup_tail_gloss_part(
                meta,
                tail,
                slot_lps,
                Some(canon_part.surface.as_str()),
                tail_reading.as_deref(),
                ctx,
            );
            return vec![canon_part.clone(), tail_part];
        }

        if let Some(canon_part) = meta.answer_glosses.iter().find(|p| {
            ["よ", "ね", "か", "な"]
                .iter()
                .any(|sfp| p.surface.strip_suffix(sfp) == Some(frag_surf.as_str()))
        }) {
            return vec![AnswerGlossPart {
                surface: frag_surf,
                reading: opt_read,
                gloss: canon_part.gloss.clone(),
                form_glosses: canon_part.form_glosses.clone(),
            }];
        }

        if is_known_particle(&frag_surf) {
            return vec![self.lookup_tail_gloss_part(
                meta,
                &frag_surf,
                slot_lps,
                ctx.prev_surf,
                opt_read.as_deref(),
                ctx,
            )];
        }

        if let Some(known) = self
            .surface_gloss_map
            .get(&frag_surf)
            .or_else(|| self.inflected_surface_gloss_map.get(&frag_surf))
        {
            return vec![known.clone()];
        }

        let form_glosses =
            self.fallback_form_glosses(&frag_surf, &frag_read, slot_lps, ctx.is_sentence_alt);

        if let Some(whole_gloss) = self.lookup_whole_word_lp_gloss(&frag_surf, &frag_read, slot_lps)
        {
            return vec![AnswerGlossPart {
                surface: frag_surf,
                reading: opt_read,
                gloss: Some(whole_gloss),
                form_glosses,
            }];
        }

        if let Some(parts) =
            self.split_trailing_particle_parts(meta, &frag_surf, segs, slot_lps, ctx)
        {
            return parts;
        }

        let mut non_morph = slot_lps
            .iter()
            .filter(|lp| !lp.starts_with("lp:morph."));
        let single_gloss = non_morph
            .next()
            .filter(|_| non_morph.next().is_none())
            .filter(|lp| !ctx.is_sentence_alt || self.lp_matches_surface(lp, &frag_surf, &frag_read))
            .and_then(|lp| self.lp_gloss_map.get(lp))
            .cloned()
            .or_else(|| {
                if frag == frag_surf {
                    None
                } else {
                    self.surface_gloss_map
                        .get(frag)
                        .or_else(|| self.inflected_surface_gloss_map.get(frag))
                        .and_then(|p| p.gloss.clone())
                }
            })
            .or_else(|| {
                (frag_surf == "いる"
                    && ctx
                        .prev_surf
                        .is_some_and(|p| p.ends_with('に') || p.ends_with('が') || p.ends_with('は') || p.ends_with('も')))
                .then(|| self.lp_gloss_map.get("lp:lex.iru.exist-animate").cloned())
                .flatten()
            });

        vec![AnswerGlossPart {
            surface: frag_surf,
            reading: opt_read,
            gloss: single_gloss,
            form_glosses,
        }]
    }

    fn lp_matches_surface(&self, lp: &str, surf: &str, read: &str) -> bool {
        self.lp_surfaces.get(lp).is_some_and(|surfs| {
            surfs.contains(surf) || (!read.is_empty() && surfs.contains(read))
        })
    }

    fn fallback_form_glosses(
        &self,
        surf: &str,
        read: &str,
        slot_lps: &[String],
        is_sentence_alt: bool,
    ) -> Vec<String> {
        if is_known_particle(surf) || is_jp_punct_only(surf) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for lp in slot_lps {
            if !lp.starts_with("lp:morph.") || is_suppressed_dict_morph_lp(lp) {
                continue;
            }
            if is_sentence_alt
                && !self.lp_matches_surface(lp, surf, read)
                && !morph_lp_matches_surface(lp, surf, read)
            {
                continue;
            }
            if let Some(g) = self.lp_gloss_map.get(lp)
                && !out.contains(g)
            {
                out.push(g.clone());
            }
        }
        out
    }

    fn lookup_whole_word_lp_gloss(
        &self,
        surf: &str,
        read: &str,
        slot_lps: &[String],
    ) -> Option<String> {
        let mut matched = slot_lps.iter().filter(|lp| {
            !lp.starts_with("lp:morph.") && self.lp_matches_surface(lp, surf, read)
        });
        let first = matched.next()?;
        if matched.next().is_some() {
            return None;
        }
        self.lp_gloss_map.get(first).cloned()
    }

    fn split_trailing_particle_parts(
        &self,
        meta: &PackItemMeta,
        frag_surf: &str,
        segs: &[RubySegment],
        slot_lps: &[String],
        ctx: &FragGlossContext<'_>,
    ) -> Option<Vec<AnswerGlossPart>> {
        for &(tail, _) in PARTICLE_LP_PREFIXES {
            if frag_surf.len() <= tail.len() || !frag_surf.ends_with(tail) {
                continue;
            }
            let stem_bytes = frag_surf.len() - tail.len();
            let stem = &frag_surf[..stem_bytes];
            if is_jp_punct_only(stem) {
                continue;
            }
            let (stem_segs, stem_opt_read) = slice_ruby_prefix(segs, stem_bytes);
            let stem_read = ruby_segments_reading(&stem_segs);
            let (stem_gloss, stem_forms) =
                self.resolve_stem_gloss(meta, stem, &stem_read, slot_lps);
            let tail_reading = slice_ruby_suffix(segs, tail.len());
            let tail_part = self.lookup_tail_gloss_part(
                meta,
                tail,
                slot_lps,
                Some(stem),
                tail_reading.as_deref(),
                ctx,
            );
            let tail_matched_lp = slot_lps.iter().any(|lp| lp_matches_particle(lp, tail));
            let is_known_case_split = is_case_particle(tail)
                && (tail_matched_lp || self.known_nonparticle_surfaces.contains(stem));
            if stem_gloss.is_some() || tail_part.gloss.is_some() || is_known_case_split {
                return Some(vec![
                    AnswerGlossPart {
                        surface: stem.to_owned(),
                        reading: stem_opt_read,
                        gloss: stem_gloss,
                        form_glosses: stem_forms,
                    },
                    tail_part,
                ]);
            }
        }
        None
    }

    fn resolve_stem_gloss(
        &self,
        meta: &PackItemMeta,
        stem: &str,
        stem_read: &str,
        slot_lps: &[String],
    ) -> (Option<String>, Vec<String>) {
        if let Some(exact) = meta
            .answer_glosses
            .iter()
            .find(|p| p.surface == stem && p.gloss.as_deref().is_some_and(|g| !g.trim().is_empty()))
        {
            return (exact.gloss.clone(), exact.form_glosses.clone());
        }
        if let Some(known) = self
            .surface_gloss_map
            .get(stem)
            .or_else(|| self.inflected_surface_gloss_map.get(stem))
        {
            return (known.gloss.clone(), known.form_glosses.clone());
        }
        if let Some(stripped) = stem.strip_prefix('お').filter(|s| !s.is_empty()) {
            if let Some(exact) = meta.answer_glosses.iter().find(|p| {
                p.surface == stripped && p.gloss.as_deref().is_some_and(|g| !g.trim().is_empty())
            }) {
                return (exact.gloss.clone(), exact.form_glosses.clone());
            }
            if let Some(known) = self
                .surface_gloss_map
                .get(stripped)
                .or_else(|| self.inflected_surface_gloss_map.get(stripped))
            {
                return (known.gloss.clone(), known.form_glosses.clone());
            }
        }
        let mut cands = vec![stem.to_owned()];
        if !stem_read.is_empty() && stem_read != stem {
            cands.push(stem_read.to_owned());
        }
        if let Some(stripped) = stem.strip_prefix('お').filter(|s| !s.is_empty()) {
            cands.push(stripped.to_owned());
            if let Some(sr) = stem_read.strip_prefix('お').filter(|s| !s.is_empty()) {
                cands.push(sr.to_owned());
            }
        }
        let mut lp_matches = slot_lps.iter().filter(|lp| {
            !lp.starts_with("lp:morph.")
                && self.lp_gloss_map.contains_key(*lp)
                && self
                    .lp_surfaces
                    .get(*lp)
                    .is_some_and(|surfs| cands.iter().any(|c| surfs.contains(c)))
        });
        if let Some(lp) = lp_matches.next()
            && let Some(g) = self.lp_gloss_map.get(lp)
        {
            return (Some(g.clone()), Vec::new());
        }
        let mut non_particle_lps = slot_lps.iter().filter(|lp| {
            !lp.starts_with("lp:morph.")
                && !lp_is_known_particle(lp)
                && self.lp_gloss_map.contains_key(*lp)
        });
        if let Some(first) = non_particle_lps.next()
            && non_particle_lps.next().is_none()
            && let Some(g) = self.lp_gloss_map.get(first)
        {
            return (Some(g.clone()), Vec::new());
        }
        (None, Vec::new())
    }

    fn lookup_tail_gloss_part(
        &self,
        meta: &PackItemMeta,
        tail: &str,
        slot_lps: &[String],
        prev_stem: Option<&str>,
        tail_reading: Option<&str>,
        ctx: &FragGlossContext<'_>,
    ) -> AnswerGlossPart {
        let opt_read = tail_reading
            .filter(|r| !r.is_empty() && *r != tail)
            .map(ToOwned::to_owned);
        if is_known_particle(tail) {
            let mut matching_lps: Vec<&str> = Vec::new();
            let mut matching_glosses: Vec<&str> = Vec::new();
            for lp in slot_lps {
                if lp_matches_particle(lp, tail)
                    && let Some(g) = self.lp_gloss_map.get(lp)
                {
                    matching_lps.push(lp.as_str());
                    if !matching_glosses.contains(&g.as_str()) {
                        matching_glosses.push(g.as_str());
                    }
                }
            }
            if matching_glosses.len() == 1 {
                if tail == "が"
                    && prev_stem.is_some_and(stem_precedes_conjunction_ga)
                    && matching_lps == ["lp:gram.ga.subject"]
                    && let Some(g) = self.lp_gloss_map.get("lp:gram.ga.but")
                {
                    return AnswerGlossPart {
                        surface: tail.to_owned(),
                        reading: opt_read,
                        gloss: Some(g.clone()),
                        form_glosses: Vec::new(),
                    };
                }
                return AnswerGlossPart {
                    surface: tail.to_owned(),
                    reading: opt_read,
                    gloss: Some(matching_glosses[0].to_owned()),
                    form_glosses: Vec::new(),
                };
            }
            if matching_glosses.len() > 1
                && let Some(exact) = meta
                    .answer_glosses
                    .iter()
                    .find(|p| p.surface == tail && p.gloss.is_some())
            {
                return exact.clone();
            }
            if let Some(lp) = contextual_particle_lp_fallback(tail, prev_stem, ctx)
                && let Some(g) = self.lp_gloss_map.get(lp)
            {
                return AnswerGlossPart {
                    surface: tail.to_owned(),
                    reading: opt_read,
                    gloss: Some(g.clone()),
                    form_glosses: Vec::new(),
                };
            }
            if matching_glosses.len() > 1 {
                return AnswerGlossPart {
                    surface: tail.to_owned(),
                    reading: opt_read,
                    gloss: None,
                    form_glosses: Vec::new(),
                };
            }
        } else {
            if tail == "中"
                && tail_reading == Some("ちゅう")
                && let Some(g) = self.lp_gloss_map.get("lp:gram.chuu.in-progress")
            {
                return AnswerGlossPart {
                    surface: tail.to_owned(),
                    reading: opt_read,
                    gloss: Some(g.clone()),
                    form_glosses: Vec::new(),
                };
            }
            let mut matching = slot_lps.iter().filter(|lp| {
                !lp.starts_with("lp:morph.")
                    && !lp.starts_with("lp:lex.")
                    && self.lp_gloss_map.contains_key(*lp)
                    && self
                        .lp_surfaces
                        .get(*lp)
                        .is_some_and(|surfs| surfs.contains(tail) || tail_reading.is_some_and(|r| surfs.contains(r)))
            });
            if let Some(lp) = matching.next()
                && matching.next().is_none()
                && let Some(g) = self.lp_gloss_map.get(lp)
            {
                return AnswerGlossPart {
                    surface: tail.to_owned(),
                    reading: opt_read,
                    gloss: Some(g.clone()),
                    form_glosses: Vec::new(),
                };
            }
        }
        if let Some(exact) = meta.answer_glosses.iter().find(|p| p.surface == tail) {
            return exact.clone();
        }
        let surf_gloss = self
            .surface_gloss_map
            .get(tail)
            .or_else(|| self.inflected_surface_gloss_map.get(tail))
            .and_then(|p| p.gloss.clone());
        AnswerGlossPart {
            surface: tail.to_owned(),
            reading: opt_read,
            gloss: surf_gloss,
            form_glosses: Vec::new(),
        }
    }
}

struct FragGlossContext<'a> {
    prev_surf: Option<&'a str>,
    next_surf: Option<&'a str>,
    is_clause_end: bool,
    ends_with_question: bool,
    is_sentence_alt: bool,
}

fn is_suppressed_dict_morph_lp(lp: &str) -> bool {
    lp.starts_with("lp:morph.dict.")
        || lp == "lp:morph.irreg-kuru.core"
        || lp == "lp:morph.irreg-suru.core"
}

fn morph_lp_matches_surface(lp: &str, surf: &str, read: &str) -> bool {
    let target = if read.is_empty() { surf } else { read };
    if lp.starts_with("lp:morph.plain-past.") || lp.starts_with("lp:morph.irreg-kuru.plain-past") || lp.starts_with("lp:morph.irreg-suru.plain-past") {
        target.ends_with('た') || target.ends_with('だ')
    } else if lp.starts_with("lp:morph.te-form.") || lp.starts_with("lp:morph.irreg-kuru.te-form") || lp.starts_with("lp:morph.irreg-suru.te-form") {
        target.ends_with('て') || target.ends_with('で')
    } else if lp.starts_with("lp:morph.polite-neg-past.") {
        target.ends_with("ませんでした")
    } else if lp.starts_with("lp:morph.polite-past.") {
        target.ends_with("ました")
    } else if lp.starts_with("lp:morph.polite-neg.") {
        target.ends_with("ません")
    } else if lp.starts_with("lp:morph.polite-vol.") {
        target.ends_with("ましょう")
    } else if lp.starts_with("lp:morph.polite-nonpast.") {
        target.ends_with("ます")
    } else if lp.starts_with("lp:morph.plain-neg-past.") || lp == "lp:morph.i-adj.past-negative" {
        target.ends_with("なかった")
    } else if lp.starts_with("lp:morph.plain-neg.") || lp.ends_with(".plain-neg") || lp == "lp:morph.i-adj.kunai-negative" {
        target.ends_with("ない")
    } else if lp == "lp:morph.i-adj.past" {
        target.ends_with("かった")
    } else if lp.starts_with("lp:morph.conditional-tara.") || lp == "lp:morph.i-adj.conditional-tara" {
        target.ends_with("たら") || target.ends_with("だら")
    } else if lp.starts_with("lp:morph.conditional-ba.") || lp.ends_with(".conditional-ba") {
        target.ends_with('ば')
    } else if lp.starts_with("lp:morph.potential.") || lp.starts_with("lp:morph.passive.") || lp.ends_with(".potential") || lp.ends_with(".potential-dekiru") {
        target.ends_with('る')
    } else if lp.starts_with("lp:morph.causative.") || lp.starts_with("lp:morph.causative-passive.") || lp.ends_with(".causative") {
        target.ends_with("せる") || target.ends_with("れる")
    } else if lp.starts_with("lp:morph.volitional.") || lp.ends_with(".volitional") {
        target.ends_with("よう") || target.ends_with('う')
    } else if lp.starts_with("lp:morph.tari.") {
        target.ends_with("たり") || target.ends_with("だり")
    } else {
        false
    }
}

fn stem_precedes_conjunction_ga(stem: &str) -> bool {
    stem == "だ"
        || [
            "です",
            "でした",
            "ます",
            "ました",
            "ません",
            "ませんでした",
            "でしょう",
            "だった",
            "じゃない",
            "ではない",
        ]
        .iter()
        .any(|suf| stem.ends_with(suf))
}

fn contextual_particle_lp_fallback(
    tail: &str,
    prev_stem: Option<&str>,
    ctx: &FragGlossContext<'_>,
) -> Option<&'static str> {
    match tail {
        "を" => Some("lp:gram.wo.direct-object"),
        "よ" => Some("lp:disc.yo.informing"),
        "は" if prev_stem.is_some_and(|s| !s.is_empty()) => Some("lp:gram.wa.topic"),
        "が" => {
            if prev_stem.is_some_and(stem_precedes_conjunction_ga) {
                Some("lp:gram.ga.but")
            } else {
                Some("lp:gram.ga.subject")
            }
        }
        "に" if ctx.next_surf.is_some_and(|n| {
            matches!(
                n,
                "いる" | "います" | "いた" | "いました" | "ある" | "あります" | "あった" | "ありました"
            )
        }) =>
        {
            Some("lp:gram.ni.static-existence")
        }
        "の" if ctx.is_clause_end => {
            if ctx.ends_with_question {
                Some("lp:gram.no.question")
            } else {
                Some("lp:gram.no-da.explanatory")
            }
        }
        "か" if ctx.is_clause_end || prev_stem.is_some_and(stem_precedes_conjunction_ga) => {
            Some("lp:gram.ka.question")
        }
        _ => None,
    }
}

/// Ordered longest-first so compound particles (e.g. `には`, `よね`, `から`) match before
/// single-character particles.
const PARTICLE_LP_PREFIXES: &[(&str, &[&str])] = &[
    ("ばかり", &["gram.bakari"]),
    ("くらい", &["gram.kurai"]),
    ("ぐらい", &["gram.gurai"]),
    ("から", &["gram.kara"]),
    ("まで", &["gram.made"]),
    ("より", &["gram.yori"]),
    ("だけ", &["gram.dake"]),
    ("しか", &["gram.shika"]),
    ("よね", &["disc.yone"]),
    ("かな", &["disc.kana"]),
    ("のか", &["gram.no-ka"]),
    ("って", &["gram.tte", "disc.tte"]),
    ("など", &["gram.nado"]),
    ("ほど", &["gram.hodo"]),
    ("こそ", &["gram.koso"]),
    ("さえ", &["gram.sae"]),
    ("には", &["gram.ni-wa"]),
    ("では", &["gram.de-wa"]),
    ("とは", &["gram.to-wa"]),
    ("にも", &["gram.ni-mo"]),
    ("への", &["gram.e-no"]),
    ("での", &["gram.de-no"]),
    ("との", &["gram.to-no"]),
    ("のに", &["gram.noni", "gram.no-ni"]),
    ("ので", &["gram.node", "gram.no-de"]),
    ("けど", &["gram.kedo"]),
    ("ても", &["gram.temo"]),
    ("でも", &["gram.demo"]),
    ("は", &["gram.wa", "disc.wa"]),
    ("が", &["gram.ga", "disc.ga"]),
    ("を", &["gram.wo"]),
    ("に", &["gram.ni"]),
    ("で", &["gram.de"]),
    ("と", &["gram.to"]),
    ("の", &["gram.no", "disc.no"]),
    ("も", &["gram.mo"]),
    ("へ", &["gram.e"]),
    ("か", &["gram.ka", "disc.ka"]),
    ("よ", &["disc.yo"]),
    ("ね", &["disc.ne"]),
    ("な", &["disc.na", "gram.na"]),
    ("わ", &["disc.wa"]),
    ("さ", &["disc.sa"]),
    ("ぞ", &["disc.zo"]),
    ("ぜ", &["disc.ze"]),
];

const MULTI_SENSE_PARTICLES: &[&str] = &[
    "は", "が", "を", "に", "で", "と", "の", "も", "へ", "か", "よ", "ね", "な", "わ", "さ",
    "ぞ", "ぜ", "から", "まで", "より", "だけ", "しか", "よね", "かな", "のか", "って", "など",
    "ほど", "ばかり", "くらい", "ぐらい", "こそ", "さえ", "には", "では", "とは", "にも",
    "への", "での", "との", "のに", "ので", "けど", "ても", "でも", "て", "だ", "です", "ます",
    "た", "ない", "いる", "ある", "する", "中",
];

fn is_multi_sense_particle(s: &str) -> bool {
    MULTI_SENSE_PARTICLES.contains(&s)
}

fn is_known_particle(s: &str) -> bool {
    PARTICLE_LP_PREFIXES.iter().any(|(p, _)| *p == s)
}

fn is_case_particle(s: &str) -> bool {
    matches!(
        s,
        "は" | "が" | "を" | "に" | "で" | "と" | "の" | "も" | "へ"
    )
}

fn lp_matches_particle(lp: &str, particle: &str) -> bool {
    let Some((_, prefixes)) = PARTICLE_LP_PREFIXES.iter().find(|(p, _)| *p == particle) else {
        return false;
    };
    let rest = lp.strip_prefix("lp:").unwrap_or(lp);
    prefixes
        .iter()
        .any(|p| rest == *p || rest.starts_with(&format!("{p}.")))
}

fn lp_is_known_particle(lp: &str) -> bool {
    let rest = lp.strip_prefix("lp:").unwrap_or(lp);
    PARTICLE_LP_PREFIXES.iter().any(|(_, prefixes)| {
        prefixes
            .iter()
            .any(|p| rest == *p || rest.starts_with(&format!("{p}.")))
    })
}

fn slice_ruby_prefix(segs: &[RubySegment], stem_bytes: usize) -> (Vec<RubySegment>, Option<String>) {
    let mut out = Vec::new();
    let mut pos = 0usize;
    for seg in segs {
        if pos >= stem_bytes {
            break;
        }
        let end = pos + seg.text.len();
        if end <= stem_bytes {
            out.push(seg.clone());
            pos = end;
        } else {
            let keep = stem_bytes - pos;
            let kept_text = &seg.text[..keep];
            let dropped = &seg.text[keep..];
            let kept_reading = seg
                .reading
                .as_deref()
                .and_then(|r| r.strip_suffix(dropped))
                .filter(|r| !r.is_empty())
                .map(ToOwned::to_owned);
            out.push(RubySegment {
                text: kept_text.to_owned(),
                reading: kept_reading,
            });
            break;
        }
    }
    let text = ruby_segments_text(&out);
    let read = ruby_segments_reading(&out);
    let opt_read = (read != text).then_some(read);
    (out, opt_read)
}

fn slice_ruby_suffix(segs: &[RubySegment], tail_bytes: usize) -> Option<String> {
    let total_bytes: usize = segs.iter().map(|s| s.text.len()).sum();
    if tail_bytes == 0 || tail_bytes > total_bytes {
        return None;
    }
    let start_byte = total_bytes - tail_bytes;
    let mut pos = 0usize;
    let mut read_out = String::new();
    for seg in segs {
        let end = pos + seg.text.len();
        if end > start_byte {
            if pos >= start_byte {
                read_out.push_str(seg.reading.as_deref().unwrap_or(seg.text.as_str()));
            } else {
                let drop = start_byte - pos;
                let kept_text = &seg.text[drop..];
                let dropped_prefix = &seg.text[..drop];
                let kept_read = seg
                    .reading
                    .as_deref()
                    .and_then(|r| r.strip_prefix(dropped_prefix))
                    .filter(|r| !r.is_empty())
                    .unwrap_or(kept_text);
                read_out.push_str(kept_read);
            }
        }
        pos = end;
    }
    (!read_out.is_empty()).then_some(read_out)
}

fn is_sentence_boundary_punct(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(|c| matches!(c, '。' | '？' | '！' | '?' | '!'))
}

fn slot_shares_stem(placed: &str, canon: &str) -> bool {
    if placed == canon {
        return true;
    }
    placed.starts_with(canon) || canon.starts_with(placed)
}

fn extract_canonical_answer_gaps(answer: &str, canon_surfs: &[String]) -> Option<Vec<String>> {
    let mut gaps = Vec::with_capacity(canon_surfs.len() + 1);
    let mut cursor = 0usize;
    for surf in canon_surfs {
        if surf.is_empty() {
            return None;
        }
        let rel = answer[cursor..].find(surf.as_str())?;
        let gap = &answer[cursor..cursor + rel];
        if !gap.is_empty() && !is_jp_punct_only(gap) {
            return None;
        }
        gaps.push(gap.to_owned());
        cursor += rel + surf.len();
    }
    let tail = &answer[cursor..];
    if !tail.is_empty() && !is_jp_punct_only(tail) {
        return None;
    }
    gaps.push(tail.to_owned());
    Some(gaps)
}

fn register_match_rank(quizzed_reg: Option<&str>, cand_reg: Option<&str>) -> u8 {
    match (quizzed_reg, cand_reg) {
        (Some(q), Some(c)) if q == c => 2,
        (Some(_), None) => 1,
        (Some(_), Some(_)) => 0,
        (None, None) => 1,
        (None, Some(_)) => 0,
    }
}

fn lex_is_te(target_surface: Option<&str>) -> bool {
    target_surface.is_some_and(|s| s.ends_with('て') || s.ends_with('で'))
}

fn lex_is_negative(target_surface: Option<&str>, answer: &str) -> bool {
    let surf_neg = target_surface.is_some_and(|s| {
        [
            "ない",
            "なかった",
            "なくて",
            "ないで",
            "ません",
            "ませんでした",
            "じゃない",
            "ではない",
            "ずに",
        ]
        .iter()
        .any(|suf| s.ends_with(suf))
    });
    if surf_neg {
        return true;
    }
    let ans_bare = answer.trim_end_matches(['。', '？', '！', '?', '!', 'よ', 'ね', 'か', 'の']);
    ["ない", "なかった", "ません", "ませんでした", "じゃない", "ではない"]
        .iter()
        .any(|suf| ans_bare.ends_with(suf))
}

fn lex_is_past(target_surface: Option<&str>) -> bool {
    target_surface.is_some_and(|s| {
        [
            "った",
            "いた",
            "いだ",
            "した",
            "んだ",
            "ました",
            "かった",
            "だった",
            "てた",
            "でた",
            "なかった",
            "ませんでした",
        ]
        .iter()
        .any(|suf| s.ends_with(suf))
    })
}

fn align_glosses_for_index<'a>(
    answer_glosses: &'a [AnswerGlossPart],
    slots: &[&SlotSpec],
) -> Option<BTreeMap<String, Vec<&'a AnswerGlossPart>>> {
    let mut out = BTreeMap::new();
    let mut i = 0usize;
    for slot in slots {
        let real = slot
            .realizations
            .iter()
            .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)?;
        let mut spellings: BTreeSet<String> = real
            .accepted_surfaces
            .iter()
            .map(|s| strip_jp_punctuation(s))
            .collect();
        spellings.insert(strip_jp_punctuation(&real.canonical_display));

        while i < answer_glosses.len() && strip_jp_punctuation(&answer_glosses[i].surface).is_empty()
        {
            i += 1;
        }

        let mut texts = BTreeSet::new();
        texts.insert(String::new());
        let mut taken = Vec::new();
        let mut j = i;
        let mut hit = false;
        while j < answer_glosses.len() && j < i + 8 && !hit {
            let part = &answer_glosses[j];
            j += 1;
            let surf_bare = strip_jp_punctuation(&part.surface);
            if surf_bare.is_empty() {
                continue;
            }
            let read_bare = part
                .reading
                .as_deref()
                .map(strip_jp_punctuation)
                .filter(|r| !r.is_empty());
            let mut next_texts = BTreeSet::new();
            for prefix in &texts {
                next_texts.insert(format!("{prefix}{surf_bare}"));
                if let Some(ref rb) = read_bare {
                    next_texts.insert(format!("{prefix}{rb}"));
                }
            }
            texts = next_texts;
            taken.push(part);
            hit = texts.iter().any(|t| spellings.contains(t));
        }
        if !hit {
            return None;
        }
        out.insert(slot.id.0.clone(), taken);
        i = j;
    }
    Some(out)
}

fn record_lp_gloss_and_surfaces(
    lp_gloss_map: &mut BTreeMap<String, String>,
    lp_surfaces: &mut BTreeMap<String, BTreeSet<String>>,
    lp: &str,
    part: &AnswerGlossPart,
) {
    if let Some(gloss) = part.gloss.as_ref().filter(|g| !g.trim().is_empty()) {
        lp_gloss_map
            .entry(lp.to_owned())
            .or_insert_with(|| gloss.clone());
    }
    let surfs = lp_surfaces.entry(lp.to_owned()).or_default();
    if !part.surface.trim().is_empty() {
        surfs.insert(part.surface.clone());
    }
    if let Some(ref read) = part.reading
        && !read.trim().is_empty()
    {
        surfs.insert(read.clone());
    }
}

#[allow(clippy::too_many_arguments)]
fn record_pack_gloss_indices(
    lp_gloss_map: &mut BTreeMap<String, String>,
    surface_gloss_map: &mut BTreeMap<String, AnswerGlossPart>,
    inflected_surface_gloss_map: &mut BTreeMap<String, AnswerGlossPart>,
    ambiguous_surfaces: &mut BTreeSet<String>,
    ambiguous_inflected_surfaces: &mut BTreeSet<String>,
    lp_surfaces: &mut BTreeMap<String, BTreeSet<String>>,
    known_nonparticle_surfaces: &mut BTreeSet<String>,
    lattice: &RealizationLattice,
    answer_glosses: &[AnswerGlossPart],
) {
    for part in answer_glosses {
        if !part.surface.trim().is_empty()
            && !is_jp_punct_only(&part.surface)
            && !is_multi_sense_particle(&part.surface)
        {
            known_nonparticle_surfaces.insert(part.surface.clone());
        }
        let Some(gloss) = part.gloss.as_ref().filter(|g| !g.trim().is_empty()) else {
            continue;
        };
        if !part.surface.trim().is_empty() {
            if part.form_glosses.is_empty() {
                if !ambiguous_surfaces.contains(&part.surface) {
                    if let Some(existing) = surface_gloss_map.get(&part.surface) {
                        if existing.gloss.as_deref() != Some(gloss.as_str()) {
                            ambiguous_surfaces.insert(part.surface.clone());
                        }
                    } else {
                        surface_gloss_map.insert(part.surface.clone(), part.clone());
                    }
                }
            } else if !ambiguous_inflected_surfaces.contains(&part.surface) {
                if let Some(existing) = inflected_surface_gloss_map.get(&part.surface) {
                    if existing.gloss.as_deref() != Some(gloss.as_str())
                        || existing.form_glosses != part.form_glosses
                    {
                        ambiguous_inflected_surfaces.insert(part.surface.clone());
                    }
                } else {
                    inflected_surface_gloss_map.insert(part.surface.clone(), part.clone());
                }
            }
        }
        for slot in &lattice.slots {
            for real in &slot.realizations {
                if real.is_alternate_only || real.is_contrast_near_miss {
                    continue;
                }
                let matches = real.canonical_display == part.surface
                    || part.reading.as_deref() == Some(real.canonical_display.as_str());
                if !matches {
                    continue;
                }
                let mut non_morph = real
                    .probed_lps
                    .iter()
                    .chain(real.exposed_lps.iter())
                    .filter(|lp| !lp.0.starts_with("lp:morph."));
                if let Some(lp) = non_morph.next()
                    && non_morph.next().is_none()
                {
                    record_lp_gloss_and_surfaces(lp_gloss_map, lp_surfaces, &lp.0, part);
                }
            }
        }
    }

    let mut ordered: Vec<&SlotSpec> = lattice.slots.iter().collect();
    ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
    if let Some(aligned) = align_glosses_for_index(answer_glosses, &ordered) {
        for slot in ordered {
            let Some(parts) = aligned.get(&slot.id.0) else {
                continue;
            };
            let Some(canon) = slot
                .realizations
                .iter()
                .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss)
            else {
                continue;
            };
            let all_lps: Vec<&str> = canon
                .probed_lps
                .iter()
                .chain(canon.exposed_lps.iter())
                .map(|lp| lp.0.as_str())
                .collect();
            let non_morph: Vec<&str> = all_lps
                .iter()
                .copied()
                .filter(|lp| !lp.starts_with("lp:morph."))
                .collect();
            if parts.len() == 1 && non_morph.len() == 1 {
                record_lp_gloss_and_surfaces(lp_gloss_map, lp_surfaces, non_morph[0], parts[0]);
            }
            if parts.len() == 1 && parts[0].form_glosses.len() == 1 {
                let morph_lps: Vec<&str> = all_lps
                    .iter()
                    .copied()
                    .filter(|lp| lp.starts_with("lp:morph.") && !is_suppressed_dict_morph_lp(lp))
                    .collect();
                if morph_lps.len() == 1 {
                    let fg = &parts[0].form_glosses[0];
                    if !fg.trim().is_empty() {
                        lp_gloss_map
                            .entry(morph_lps[0].to_owned())
                            .or_insert_with(|| fg.clone());
                    }
                    let surfs = lp_surfaces.entry(morph_lps[0].to_owned()).or_default();
                    if !parts[0].surface.trim().is_empty() {
                        surfs.insert(parts[0].surface.clone());
                    }
                    if let Some(ref read) = parts[0].reading
                        && !read.trim().is_empty()
                    {
                        surfs.insert(read.clone());
                    }
                }
            } else if parts.len() >= 2 {
                for &lp in &non_morph {
                    if !lp_is_known_particle(lp) {
                        continue;
                    }
                    let matching_parts: Vec<&AnswerGlossPart> = parts
                        .iter()
                        .copied()
                        .filter(|p| is_known_particle(&p.surface) && lp_matches_particle(lp, &p.surface))
                        .collect();
                    if matching_parts.len() == 1 {
                        let same_particle_lps = non_morph
                            .iter()
                            .filter(|other| lp_matches_particle(other, &matching_parts[0].surface))
                            .count();
                        if same_particle_lps == 1 {
                            record_lp_gloss_and_surfaces(
                                lp_gloss_map,
                                lp_surfaces,
                                lp,
                                matching_parts[0],
                            );
                        }
                    }
                }
                let last_part = parts[parts.len() - 1];
                if parts.len() == 2 && is_known_particle(&last_part.surface) {
                    let part_lps: Vec<&str> = non_morph
                        .iter()
                        .copied()
                        .filter(|lp| lp_matches_particle(lp, &last_part.surface))
                        .collect();
                    let other_lps: Vec<&str> = non_morph
                        .iter()
                        .copied()
                        .filter(|lp| !lp_matches_particle(lp, &last_part.surface))
                        .collect();
                    if part_lps.len() == 1 && other_lps.len() == 1 {
                        record_lp_gloss_and_surfaces(
                            lp_gloss_map,
                            lp_surfaces,
                            other_lps[0],
                            parts[0],
                        );
                    }
                }
            }
        }
    }
}

fn is_canonical_slot_completion(lattice: &RealizationLattice, session: &GradeSession) -> bool {
    if session.completed_alt().is_some() {
        return false;
    }
    let filled = session.filled_slots();
    for slot in &lattice.slots {
        let canon = slot
            .realizations
            .iter()
            .find(|r| !r.is_alternate_only && !r.is_contrast_near_miss);
        match (filled.get(&slot.id), canon) {
            (Some(fs), Some(c)) if fs.realization_id == c.id => {}
            (None, None) => {}
            (None, _) if slot.optional => {}
            _ => return false,
        }
    }
    true
}

fn is_jp_punct_only(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|ch| matches!(ch, '、' | '。' | '！' | '？' | '!' | '?') || ch.is_whitespace())
}

fn ruby_segments_text(segs: &[RubySegment]) -> String {
    segs.iter().map(|s| s.text.as_str()).collect()
}

fn ruby_segments_reading(segs: &[RubySegment]) -> String {
    segs.iter()
        .map(|s| s.reading.as_deref().unwrap_or(s.text.as_str()))
        .collect()
}

fn merge_ruby_segments_local(segs: Vec<RubySegment>) -> Vec<RubySegment> {
    let mut out: Vec<RubySegment> = Vec::new();
    for seg in segs {
        if seg.text.is_empty() {
            continue;
        }
        if let Some(prev) = out.last_mut()
            && prev.reading.is_none()
            && seg.reading.is_none()
        {
            prev.text.push_str(&seg.text);
        } else {
            out.push(seg);
        }
    }
    out
}

fn collect_completion_slot_lps(
    lattice: &RealizationLattice,
    session: &GradeSession,
    fragment_count: usize,
) -> Vec<Vec<String>> {
    if let Some(alt) = session.completed_alt() {
        let mut combined: Vec<String> = alt
            .probed_lps
            .iter()
            .chain(alt.exposed_lps.iter())
            .map(|lp| lp.0.clone())
            .collect();
        combined.dedup();
        return vec![combined; fragment_count];
    }
    let mut ordered: Vec<&SlotSpec> = lattice.slots.iter().collect();
    ordered.sort_by_key(|s| (s.display_order, s.id.as_str()));
    let filled = session.filled_slots();
    ordered
        .into_iter()
        .filter_map(|slot| {
            let fs = filled.get(&slot.id)?;
            let lps = slot
                .realizations
                .iter()
                .find(|r| r.id == fs.realization_id)
                .map(|r| {
                    r.probed_lps
                        .iter()
                        .chain(r.exposed_lps.iter())
                        .map(|lp| lp.0.clone())
                        .collect()
                })
                .unwrap_or_default();
            Some(lps)
        })
        .collect()
}

fn build_placed_fragments_ruby(
    slot_ruby: &BTreeMap<String, Vec<RubySegment>>,
    placed_fragments: &[String],
) -> Vec<Vec<RubySegment>> {
    placed_fragments
        .iter()
        .map(|frag| {
            slot_ruby.get(frag).cloned().unwrap_or_else(|| {
                vec![RubySegment {
                    text: frag.clone(),
                    reading: None,
                }]
            })
        })
        .collect()
}

fn evidence_map_to_records(map: &BTreeMap<GradeLpId, GradeEvidenceKind>) -> Vec<LpEvidenceRecord> {
    map.iter()
        .map(|(lp, kind)| LpEvidenceRecord {
            lp_id: lp.0.clone(),
            kind: grade_to_store_evidence(*kind),
        })
        .collect()
}

fn prompt_spec_to_lattice(spec: &PromptSpec) -> RealizationLattice {
    let required_reg = spec.required_register;

    // Identify discontinuous LPs spanning 2+ slots (in the matching register when required).
    let mut lp_slots: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut lp_all_required_reg: BTreeMap<String, bool> = BTreeMap::new();
    for slot in &spec.slots {
        for variant in &slot.variants {
            let matches_req = required_reg.is_none()
                || variant.register.is_none()
                || variant.register == required_reg;
            if !matches_req {
                continue;
            }
            for lp in &variant.probed_lps {
                lp_slots
                    .entry(lp.as_str().to_owned())
                    .or_default()
                    .insert(slot.slot_id.clone());
                let tagged_req = required_reg.is_some() && variant.register == required_reg;
                let entry = lp_all_required_reg
                    .entry(lp.as_str().to_owned())
                    .or_insert(true);
                if !tagged_req {
                    *entry = false;
                }
            }
        }
    }

    let mut bound_lps = BTreeSet::new();
    let mut lp_bindings = Vec::new();
    for (lp_id, slots) in &lp_slots {
        if slots.len() >= 2 {
            bound_lps.insert(lp_id.clone());
            let mut required_branch = BTreeMap::new();
            if let Some(req) = required_reg
                && lp_all_required_reg.get(lp_id).copied().unwrap_or(false)
            {
                required_branch.insert(
                    "register".to_owned(),
                    map_register(req).as_branch_value().to_owned(),
                );
            }
            lp_bindings.push(LpSpanBinding {
                lp_id: GradeLpId::new(lp_id.clone()),
                required_slots: slots.iter().cloned().map(SlotId::new).collect(),
                required_branch,
            });
        }
    }

    let register_policy = match required_reg {
        None => RegisterPolicy::Any,
        Some(req) => {
            let mut contrast_lps = BTreeSet::new();
            let mut fallback_lps = BTreeSet::new();
            for slot in &spec.slots {
                let mut target = BTreeSet::new();
                let mut other = BTreeSet::new();
                for variant in &slot.variants {
                    if variant.register == Some(req) {
                        for lp in &variant.probed_lps {
                            target.insert(lp.as_str().to_owned());
                        }
                    } else {
                        for lp in &variant.probed_lps {
                            other.insert(lp.as_str().to_owned());
                        }
                    }
                }
                for lp in target.difference(&other) {
                    contrast_lps.insert(lp.clone());
                }
                fallback_lps.extend(target);
            }
            let blamed = if contrast_lps.is_empty() {
                fallback_lps
            } else {
                contrast_lps
            };
            RegisterPolicy::Required {
                required: map_register(req),
                required_target_lps: blamed.into_iter().map(GradeLpId::new).collect(),
            }
        }
    };

    let slots = spec
        .slots
        .iter()
        .enumerate()
        .map(|(idx, slot)| {
            let realizations = slot
                .variants
                .iter()
                .enumerate()
                .map(|(v_idx, variant)| Realization {
                    id: RealizationId::new(format!("{}_{v_idx}", slot.slot_id)),
                    accepted_surfaces: vec![variant.accepted_token.clone()],
                    canonical_display: variant.display_token.clone(),
                    register: variant.register.map(map_register),
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: variant
                        .probed_lps
                        .iter()
                        .filter(|lp| !bound_lps.contains(lp.as_str()))
                        .map(|lp| GradeLpId::new(lp.as_str().to_owned()))
                        .collect(),
                    exposed_lps: Vec::new(),
                    is_contrast_near_miss: false,
                    contrast_failed_lps: Vec::new(),
                    contrast_code: None,
                })
                .collect();

            SlotSpec {
                id: SlotId::new(slot.slot_id.clone()),
                display_order: idx,
                optional: false,
                placeholder: "[___]".to_owned(),
                requires_bound_host: true,
                realizations,
            }
        })
        .collect();

    RealizationLattice {
        lattice_id: spec.prompt_id.as_str().to_owned(),
        is_symbolic_fixture: spec.fixture_kind == FixtureKind::SymbolicFixture,
        register_policy,
        terminal_punctuation: String::new(),
        slots,
        ordering: Vec::new(),
        lp_bindings,
    }
}

/// Read-only per-LP lapse summary extracted from `CoreSessionEngine` replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LpLapseSummary {
    pub consecutive_failures: u32,
    pub consecutive_move_ons: u32,
    pub pending_reteach: bool,
}

/// Read-only offline replay snapshot exposed for `kg corpus mine-play`.
#[derive(Debug, Clone)]
pub struct ProfileReplayInspection {
    pub dual: DualTrackIngestor,
    pub introduced_lps: BTreeSet<String>,
    pub cooldown_ready_ms_by_lp: BTreeMap<String, i64>,
    pub lapse_by_lp: BTreeMap<String, LpLapseSummary>,
    pub novelty_exposures: BTreeMap<String, (u32, u64)>,
    pub novelty_turn_seq: u64,
}

impl CoreSessionEngine {
    /// Replays `events` into a read-only snapshot without mutating `self.replay_cache`.
    pub fn inspect_profile_replay(&self, events: &[StoredEvent]) -> ProfileReplayInspection {
        let snap = self.replay_snapshot_with_cache(events, false);
        let mut cooldown_ready_ms_by_lp = BTreeMap::new();
        for lp_id in snap
            .pedagogy
            .introduced_lps
            .iter()
            .chain(snap.replayed_dual.dual.production().records().keys())
        {
            if let Some(tick) = snap.pedagogy.cooldown_ready_tick(lp_id) {
                cooldown_ready_ms_by_lp.insert(lp_id.clone(), tick.as_millis_saturating());
            }
        }
        let lapse_by_lp = snap
            .pedagogy
            .lapse_state
            .iter()
            .map(|(lp_id, st)| {
                (
                    lp_id.clone(),
                    LpLapseSummary {
                        consecutive_failures: st.consecutive_failures,
                        consecutive_move_ons: st.consecutive_move_ons,
                        pending_reteach: st.pending_reteach,
                    },
                )
            })
            .collect();
        ProfileReplayInspection {
            dual: snap.replayed_dual.dual.clone(),
            introduced_lps: snap.pedagogy.introduced_lps.clone(),
            cooldown_ready_ms_by_lp,
            lapse_by_lp,
            novelty_exposures: snap.novelty_exposures.clone(),
            novelty_turn_seq: snap.novelty_turn_seq,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_vocab_deal_clears_pedagogy_active_across_incremental_and_full_replay() {
        let pack_bytes = serde_json::to_vec(&json!({
            "schema": "kotogram-dev-preview/v1",
            "edition_id": "unratified",
            "rubric_eligible": false,
            "author": "test",
            "rubric_points": 0,
            "labels": {
                "preview": "p", "teach": "t", "example": "e", "practice": "pr",
                "so_far": "s", "more_needed": "m", "placed": "pl", "not_placed": "np",
                "duplicate": "d", "bind": "b", "register_mismatch": "rm", "order": "o",
                "complete": "c", "hint": "h", "answer": "a", "challenge": "ch",
                "actions": "ac", "continue": "co", "stop": "st", "again": "ag",
                "saved": "sv", "review": "rv"
            },
            "items": [{
                "id": "st:nb4/intro",
                "target_lp": "lp:lex.a.one",
                "explanation": "EXP_A",
                "example": "あ (あ) \"A\"",
                "prompt": "Say A",
                "support": [],
                "hint": "HINT_A",
                "answer": "あ",
                "lattice": {
                    "lattice_id": "preview:st:nb4/intro",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "",
                    "slots": [{
                        "id": "SLOT_A",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "R_A",
                            "accepted_surfaces": ["あ"],
                            "canonical_display": "あ",
                            "probed_lps": ["lp:lex.a.one"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }],
            "vocab_items": [{
                "vocab_item_id": "vocab:lex.a.one",
                "lp_id": "lp:lex.a.one",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "One",
                "accepted_surfaces": ["あ"],
                "canonical_display": "あ",
                "accepted_readings": ["あ"],
                "hint_cues": [],
                "confusables": [],
                "is_holdout": false,
                "is_root": true
            }]
        }))
        .unwrap();

        let events = vec![
            StoredEvent {
                seq: 1,
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                session_rev: 1,
                request_id: Uuid::from_u128(1),
                server_timestamp_ms: 1_000,
                content_edition: "unratified".to_owned(),
                payload: LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "unratified".to_owned(),
                },
            },
            StoredEvent {
                seq: 2,
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                session_rev: 2,
                request_id: Uuid::from_u128(2),
                server_timestamp_ms: 2_000,
                content_edition: "unratified".to_owned(),
                payload: LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "st:nb4/intro".to_owned(),
                    target_lp_ids: vec!["lp:lex.a.one".to_owned()],
                    is_symbolic_fixture: false,
                },
            },
            StoredEvent {
                seq: 3,
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                session_rev: 3,
                request_id: Uuid::from_u128(3),
                server_timestamp_ms: 3_000,
                content_edition: "unratified".to_owned(),
                payload: LearnerEventPayload::PreviewCommand {
                    session_id: "s1".to_owned(),
                    pack_sha256: "test_sha".to_owned(),
                    action: ACTION_VOCAB_DEAL.to_owned(),
                    argument: Some(
                        json!({
                            "turn_id": "vturn_1",
                            "vocab_item_id": "vocab:lex.a.one",
                            "lp_id": "lp:lex.a.one",
                            "deal_mode": "review"
                        })
                        .to_string(),
                    ),
                },
            },
        ];

        // Incremental ReplayPrefixCache: prime on prefix [0..2], then extend with ACTION_VOCAB_DEAL.
        let incremental_engine = CoreSessionEngine::from_preview_pack_bytes(&pack_bytes).unwrap();
        let prefix_snap = incremental_engine.replay_snapshot(&events[..2]);
        assert!(prefix_snap.pedagogy_active_by_session.contains_key("s1"));
        let inc_snap = incremental_engine.replay_snapshot(&events);
        assert!(
            !inc_snap.pedagogy_active_by_session.contains_key("s1"),
            "incremental replay must clear pedagogy_active_by_session on ACTION_VOCAB_DEAL"
        );
        assert!(!inc_snap.score_turns_by_session.contains_key("s1"));

        // Full rebuild on fresh engine must match incremental snapshot identically.
        let fresh_engine = CoreSessionEngine::from_preview_pack_bytes(&pack_bytes).unwrap();
        let full_snap = fresh_engine.replay_snapshot(&events);
        assert!(!full_snap.pedagogy_active_by_session.contains_key("s1"));
        assert!(!full_snap.score_turns_by_session.contains_key("s1"));
        assert_eq!(
            inc_snap.pedagogy_active_by_session.len(),
            full_snap.pedagogy_active_by_session.len()
        );
    }

    #[test]
    fn core_engine_crosswalk_aliases_match_canonical_table_and_normalize_cat_a() {
        assert!(std::ptr::eq(
            LEGACY_ID_CROSSWALK_ALIASES,
            kg_contracts::LEGACY_ID_CROSSWALK_ALIASES
        ));
        let defined: BTreeSet<String> = [
            "lp:lex.michi.way",
            "lp:lex.keisan.calculation",
            "lp:lex.shinpai.worried",
            "lp:lex.kata.person-polite",
            "lp:disc.arigatou-gozaimashita.thank-you-past",
            "lp:morph.irreg-suru.plain-neg",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let aliases = build_legacy_crosswalk_aliases(&defined);
        assert_eq!(aliases.len(), 6);

        let mut vec_lps = vec![
            "lp:lex.michi.road".to_owned(),
            "lp:lex.michi.way".to_owned(),
            "lp:disc.arigatou-gozaimashita".to_owned(),
        ];
        normalize_lp_vec(&mut vec_lps, &aliases);
        assert_eq!(
            vec_lps,
            vec![
                "lp:lex.michi.way".to_owned(),
                "lp:disc.arigatou-gozaimashita.thank-you-past".to_owned(),
            ]
        );

        let mut grade_lps = vec![
            GradeLpId::from("lp:morph.plain-neg.irreg-suru"),
            GradeLpId::from("lp:lex.kata.person-respectful"),
        ];
        normalize_grade_lp_vec(&mut grade_lps, &aliases);
        assert_eq!(
            grade_lps,
            vec![
                GradeLpId::from("lp:morph.irreg-suru.plain-neg"),
                GradeLpId::from("lp:lex.kata.person-polite"),
            ]
        );
    }
}
