//! Clean backend trait and RPC-aligned protocol types mirroring `kg-rpc`.
//!
//! Zero-client-trust design:
//! - Clients NEVER pass grades, timestamps, or answer keys in RPC commands.
//! - Mutating calls carry deterministic `RequestId` (UUIDv4-formatted) and `SessionRev`.
//! - `advance_clock` is a **server-side** virtual-clock hook for simulation/test mode ONLY;
//!   it must NOT be exposed as a client-supplied parameter on production `kg-rpc`.
//! - Type-enforced information barrier:
//!   - `BlindLearner` depends ONLY on `SimBackend`.
//!   - `PrivilegedHarness` depends on `SimBackend + PrivilegedOracle`.

use std::fmt;

/// Immutable Learning Point identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LpId(pub String);

impl fmt::Display for LpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Stratification bucket for telemetry reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LpKind {
    Grammar,
    Vocab,
    /// Low-frequency / rare tail obligation (tracked separately so it cannot starve).
    Tail,
}

impl LpKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            LpKind::Grammar => "grammar",
            LpKind::Vocab => "vocab",
            LpKind::Tail => "tail",
        }
    }
}

/// Proficiency band (symbolic stratification; real curation still pending).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Band {
    N5,
    N4,
    N3,
    N2,
    N1,
    Cross,
}

impl Band {
    pub fn as_str(&self) -> &'static str {
        match self {
            Band::N5 => "N5",
            Band::N4 => "N4",
            Band::N3 => "N3",
            Band::N2 => "N2",
            Band::N1 => "N1",
            Band::Cross => "cross",
        }
    }
}

/// Per-LP evidence classification matching Kotogram-plan §6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvidenceKind {
    UnaidedCorrect,
    /// Genuine failed recall — NEVER erased by a subsequent retry on the same prompt.
    UnaidedError,
    AssistedOrHint,
    ExposedOnly,
    Unobserved,
    /// Neutral abstain for flagged valid unseen alternative (zero penalty).
    AbstainUnseenAlt,
}

impl EvidenceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            EvidenceKind::UnaidedCorrect => "unaided_correct",
            EvidenceKind::UnaidedError => "unaided_error",
            EvidenceKind::AssistedOrHint => "assisted_or_hint",
            EvidenceKind::ExposedOnly => "exposed_only",
            EvidenceKind::Unobserved => "unobserved",
            EvidenceKind::AbstainUnseenAlt => "abstain_unseen_alt",
        }
    }
}

/// Monotonic session revision for optimistic concurrency checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionRev(pub u64);

/// Deterministic request ID string (UUIDv4 layout) for idempotency checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RequestId(pub String);

/// Deterministic request-ID generator (no OS entropy).
#[derive(Debug, Clone)]
pub struct RequestIdGen {
    seed: u64,
    counter: u64,
}

impl RequestIdGen {
    pub fn new(seed: u64) -> Self {
        Self { seed, counter: 0 }
    }

    pub fn next_id(&mut self) -> RequestId {
        self.counter += 1;
        let hi = self.seed ^ self.counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let lo = self.counter.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (self.seed.rotate_left(17));
        RequestId(format!(
            "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
            (hi >> 32) as u32,
            ((hi >> 16) & 0xffff) as u16,
            (hi & 0x0fff) as u16,
            ((lo >> 48) & 0x0fff) as u16,
            lo & 0xffff_ffff_ffff
        ))
    }
}

/// Corpus operating mode for simulation runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimMode {
    /// No runtime ticket promotion; tests static starter/offline supply.
    FrozenOffline,
    /// Missing sentences enqueue async privacy-safe tickets promoted after simulated latency.
    CorpusGrowth,
}

impl SimMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SimMode::FrozenOffline => "frozen_offline",
            SimMode::CorpusGrowth => "corpus_growth",
        }
    }
}

/// Feedback submission kinds accepted by `feedback.submit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedbackKind {
    ChallengeUnseenAlt,
    ReportUnclearPrompt,
}

/// Public cue surface for a single slot delivered to the learner (NO answer key).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotCue {
    pub slot_index: usize,
    /// Symbolic prompt cue token shown to the learner (e.g. `cue:sym_a`).
    pub cue_symbol: String,
    /// Already-filled surface text if completed earlier in this prompt.
    pub filled_text: Option<String>,
    /// Optional register requirement shown explicitly (e.g. `"polite"` or `"plain"`).
    pub required_register: Option<String>,
}

/// Mode of a rendered real-preview prompt (no internal lattice or LP identifiers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewDealMode {
    Teach,
    Review,
    Optional,
}

/// Leak-free learner-facing prompt surface produced by the real preview engine.
///
/// Mirrors `kg_cli::preview` rendering: `explanation` and `example` are present ONLY
/// when entering Teach mode; `support` is present ONLY outside Review mode;
/// `placed_fragments` and `more_needed` come strictly from `kg_grade::LearnerView`
/// (never unfilled slot counts, `slot_id`s, `lattice_id`, `target_lp`, or `answer`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewPromptSurface {
    pub mode: PreviewDealMode,
    pub prompt: String,
    pub explanation: Option<String>,
    pub example: Option<String>,
    pub support: Vec<String>,
    pub placed_fragments: Vec<String>,
    pub more_needed: bool,
    pub hint_shown: bool,
    pub hint_text: Option<String>,
}

/// Leak-free learner-facing feedback surface produced by the real preview engine.
///
/// `hint_text` is populated ONLY in response to `session_hint`.
/// `revealed_answer` is populated ONLY in response to `session_give_up`.
/// `completed_sentence` is populated ONLY when the session reaches `Completed`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewFeedbackSurface {
    pub feedback_code: String,
    pub status: String,
    pub placed_fragments: Vec<String>,
    pub more_needed: bool,
    pub required_register: Option<String>,
    pub hint_text: Option<String>,
    pub revealed_answer: Option<String>,
    pub completed_sentence: Option<String>,
}

/// Delivered prompt view visible to a blind learner.
///
/// Deliberately omits: answer keys, prereq graph, LP confusable lists,
/// internal SRS stability, and whether this prompt is a holdout test item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlindPromptView {
    pub prompt_id: String,
    /// Opaque context tag representing sentence framing (not an internal LP graph ID).
    pub context_signature: String,
    pub is_intro: bool,
    /// Optional teaching/intro surface delivered ONLY on intro turns.
    /// In symbolic fixtures this provides the symbol-to-token pairing a human would read.
    pub intro_examples: Vec<(String, String)>,
    pub slots: Vec<SlotCue>,
    pub required_register: Option<String>,
    /// True when the backend served a fallback consolidation prompt while async generation runs.
    pub corpus_fallback_active: bool,
    pub good_stopping_point: bool,
    /// Populated by `RealPreviewBackend` with strictly leak-free rendered preview text & `LearnerView`.
    pub surface: Option<PreviewPromptSurface>,
}

/// Delivered feedback view returned after `attempt.apply`, `attempt.submit`,
/// `session.hint`, `session.give_up`, or `feedback.submit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlindFeedbackView {
    pub prompt_id: String,
    pub filled_slots: Vec<(usize, String)>,
    pub completed: bool,
    pub accepted_this_turn: bool,
    pub duplicate_noop: bool,
    pub lone_fragment_rejected: bool,
    pub register_mismatch: bool,
    /// Reveal delivered legitimately after `session.hint` (`(cue_symbol, revealed_token)`).
    pub hint_reveal: Option<(String, String)>,
    /// Full repair reveal delivered legitimately after `session.give_up` or exhausted retries.
    pub repair_reveal: Vec<(String, String)>,
    pub evidence_recorded: Vec<EvidenceKind>,
    pub corpus_fallback_active: bool,
    pub good_stopping_point: bool,
    /// Populated by `RealPreviewBackend` with strictly leak-free feedback & `LearnerView`.
    pub surface: Option<PreviewFeedbackSurface>,
}

/// Result of `session.next` / `session.resume`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionNextResult {
    Prompt(BlindPromptView),
    /// Non-deadlock idle cue when nothing is due / waiting on async corpus ticket.
    IdleNoContent {
        reason: String,
        suggested_fallback: String,
    },
    /// All edition obligations durably completed.
    SessionComplete {
        reason: String,
    },
    /// Explicit deadlock detected by the backend (never masked as idle).
    Deadlock {
        reason: String,
        blocker_lps: Vec<LpId>,
    },
}

/// Aggregate learner profile summary (zero graph/answer leakage).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileSummaryView {
    pub completed_durable_count: usize,
    pub introduced_count: usize,
    pub pending_reviews: usize,
    pub projected_debt_minutes: f64,
    pub active_seconds_total: u64,
    pub new_intros_paused_for_debt: bool,
    pub level_display: u32,
}

/// RPC-level errors mirroring `kg-rpc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcError {
    StaleSessionRev {
        expected: SessionRev,
        actual: SessionRev,
    },
    IdempotencyConflict {
        request_id: String,
    },
    InvalidRequest(String),
    /// Distinct from no-idle invariant: deployment has zero approved content and no generator.
    MisconfiguredEmptyCorpus(String),
    BackendDeadlock(String),
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RpcError::StaleSessionRev { expected, actual } => {
                write!(
                    f,
                    "stale session_rev: expected {}, actual {}",
                    expected.0, actual.0
                )
            }
            RpcError::IdempotencyConflict { request_id } => {
                write!(f, "idempotency conflict for request_id {request_id}")
            }
            RpcError::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
            RpcError::MisconfiguredEmptyCorpus(msg) => {
                write!(f, "misconfigured empty corpus: {msg}")
            }
            RpcError::BackendDeadlock(msg) => write!(f, "backend deadlock: {msg}"),
        }
    }
}

/// Clean backend trait matching `kg-rpc` JSON-RPC 2.0 surface.
///
/// The Blind Imperfect Learner ONLY receives `&mut B` where `B: SimBackend`.
pub trait SimBackend {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError>;

    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError>;

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError>;

    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError>;

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError>;

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError>;

    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError>;

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError>;

    /// **Simulation/test-mode server-side clock injection hook ONLY.**
    /// Production `kg-rpc` MUST own its clock and never accept timestamps from clients.
    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError>;
}

/// Privileged oracle view used ONLY by the Privileged Coverage Harness and telemetry collector.
/// NEVER passed to the Blind Imperfect Learner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleSnapshot {
    pub total_lps: usize,
    pub all_lp_ids: Vec<LpId>,
    pub lp_kinds: Vec<(LpId, LpKind)>,
    pub introduced_lps: Vec<LpId>,
    pub durable_lps: Vec<LpId>,
    pub prereq_bundles: Vec<(LpId, Vec<Vec<LpId>>)>,
    /// Canonical optimal romaji inputs for the currently active prompt (empty if none).
    pub active_optimal_inputs: Vec<String>,
    /// Pending async corpus generation tickets awaiting simulated promotion.
    pub pending_ticket_count: usize,
    /// Earliest timestamp when a pending ticket or scheduled review becomes ready.
    pub next_ready_secs: Option<u64>,
    /// Stratified counters read by the driver AFTER a run finishes.
    pub stage_snapshot: OracleStageSnapshot,
}

/// Raw stratified stage counters recorded internally by the backend/oracle.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageCounts {
    pub intro: u64,
    pub first_attempt_ok: u64,
    pub first_attempt_err: u64,
    pub assisted: u64,
    pub unaided_delayed_transfer_ok: u64,
    pub unaided_delayed_transfer_err: u64,
    pub abstain_unseen_alt: u64,
    pub reached_lps: usize,
    pub total_lps: usize,
    pub durable_lps: usize,
}

/// Snapshot stratified across `grammar`, `vocab`, and `tail`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OracleStageSnapshot {
    pub grammar: StageCounts,
    pub vocab: StageCounts,
    pub tail: StageCounts,
    pub corpus_tickets_enqueued: u64,
    pub corpus_tickets_promoted: u64,
    pub corpus_fallback_serves: u64,
    pub duplicate_req_replays: u64,
    pub duplicate_slot_noops: u64,
    pub register_mismatches: u64,
    pub lone_fragment_rejects: u64,
    pub debt_damping_pauses: u64,
    pub idle_cues: u64,
    pub good_stopping_cues: u64,
}

/// Separate privileged trait — NEVER implemented on the blind learner's trait bound.
pub trait PrivilegedOracle {
    fn oracle_snapshot(&self) -> OracleSnapshot;
    /// Optional minimal reproducer helper: returns a reduced fixture description for deadlocks.
    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis>;
    /// Strictly bounded review-progress counter (bounded above by `total_lps * required_durable`).
    fn bounded_review_progress(&self) -> usize {
        0
    }
    /// Lightweight active-prompt optimal inputs without cloning full LP vectors.
    fn oracle_active_optimal_inputs(&self) -> Vec<String> {
        self.oracle_snapshot().active_optimal_inputs
    }
    /// Lightweight `(introduced_count, durable_count)` progress counts without cloning LP vectors.
    fn oracle_progress_counts(&self) -> (usize, usize) {
        let snap = self.oracle_snapshot();
        (snap.introduced_lps.len(), snap.durable_lps.len())
    }
    /// Lightweight `next_ready_secs` query without cloning full LP vectors.
    fn oracle_next_ready_secs(&self) -> Option<u64> {
        self.oracle_snapshot().next_ready_secs
    }
}

/// Exact structural diagnosis emitted on a forced deadlock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockerDiagnosis {
    pub lp_id: LpId,
    pub reason: String,
    pub related_lps: Vec<LpId>,
}

/// Single recorded RPC command for deterministic traces & minimal deadlock reproducers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandRecord {
    pub step: usize,
    pub now_secs: u64,
    pub method: String,
    pub req_id: String,
    pub expected_rev: u64,
    pub arg: Option<String>,
    pub outcome: String,
}
