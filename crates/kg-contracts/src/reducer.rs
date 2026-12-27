use serde::{Deserialize, Serialize};

use crate::{
    AttemptId, ClockTick, CorpusTicket, EditionRef, EvidenceRecord, FixtureKind, JlptBand,
    PromptId, RegisterFormality, RequestId, Seed, SessionRev,
};

/// Category for learner feedback submitted on an attempt or session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackCategory {
    /// Learner believes an unaccepted alternative should be considered valid.
    /// Yields neutral `abstain_unseen_alt` evidence and safe skip (no penalty).
    UnseenValidAlt,
    AmbiguousPrompt,
    BugReport,
}

/// Client-supplied mutating command.
///
/// **Zero client trust:** No variant carries grades, wall-clock timestamps,
/// answer keys, or profile/auth identities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Command {
    SessionNext,
    SessionResume,
    AttemptApply {
        input: String,
    },
    AttemptSubmit {
        input: String,
    },
    SessionHint,
    SessionGiveUp,
    FeedbackSubmit {
        category: FeedbackCategory,
        #[serde(skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
}

/// Mutating command wrapped with idempotency `request_id` and expected `session_rev`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandEnvelope {
    pub request_id: RequestId,
    pub session_rev: SessionRev,
    pub command: Command,
}

/// Reason a command produced no scoring/slot transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoOpReason {
    DuplicateRequestId,
    AlreadyFilled,
    NoActiveAttempt,
    EmptyInput,
    AlreadyCompleted,
    NoMoreHints,
}

/// Reason a submitted token was rejected by the grader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    RegisterMismatch,
    LoneFragment,
    UnmatchedToken,
}

/// Append-only domain event emitted by the pure reducer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    SessionAdvanced {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        edition: EditionRef,
        attempt_id: AttemptId,
        prompt_id: PromptId,
        fixture_kind: FixtureKind,
        seed: Seed,
    },
    SessionResumed {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        active_attempt_id: Option<AttemptId>,
    },
    SlotFilled {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        attempt_id: AttemptId,
        slot_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        branch_locked: Option<RegisterFormality>,
        evidence: Vec<EvidenceRecord>,
    },
    AttemptRejected {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        attempt_id: AttemptId,
        /// Private per-learner submitted input retained solely for replay and
        /// curator adjudication (never copied into `CorpusTicket` or Git/LFS).
        submitted_input: String,
        reason: RejectReason,
        evidence: Vec<EvidenceRecord>,
    },
    AttemptNoOp {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        #[serde(skip_serializing_if = "Option::is_none")]
        attempt_id: Option<AttemptId>,
        reason: NoOpReason,
    },
    AttemptCompleted {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        attempt_id: AttemptId,
        prompt_id: PromptId,
        score_delta: u32,
        assisted: bool,
        first_attempt_clean: bool,
        /// D9 full-credit flag: `true` only on a clean single-turn completion.
        #[serde(default)]
        one_shot_complete: bool,
        /// D9 completion credit ratio in basis points (`10_000` full one-shot,
        /// `7_000` clean iterative partial, `5_000` assisted/post-error partial).
        #[serde(default)]
        credit_bps: u16,
    },
    HintIssued {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        attempt_id: AttemptId,
        hint_level: u8,
        cue_code: String,
        evidence: Vec<EvidenceRecord>,
    },
    AttemptGivenUp {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        attempt_id: AttemptId,
        evidence: Vec<EvidenceRecord>,
    },
    FeedbackRecorded {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        #[serde(skip_serializing_if = "Option::is_none")]
        attempt_id: Option<AttemptId>,
        category: FeedbackCategory,
        /// Optional private learner feedback note retained for adjudication/replay
        /// (must be scrubbed of PII before leaving the private profile log).
        #[serde(skip_serializing_if = "Option::is_none")]
        note: Option<String>,
        abstained_evidence: Vec<EvidenceRecord>,
    },
    CorpusTicketRequested {
        session_rev: SessionRev,
        request_id: RequestId,
        tick_ms: i64,
        ticket: CorpusTicket,
    },
}

/// High-level mode of the projected learner view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    Idle,
    ActiveAttempt,
    CompletedAttempt,
    /// Deployment/catalog has zero approved prompts (distinct from the no-idle invariant).
    NoApprovedContent,
}

/// Semantic tone for learner-safe status/feedback codes (color-independent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackTone {
    Info,
    Success,
    Warning,
    NeutralAbstain,
}

/// Structured feedback returned inside `View`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewFeedback {
    pub tone: FeedbackTone,
    pub code: String,
}

/// Already-placed fragment shown inside `PromptView`.
/// Unfilled slots (their labels, IDs, and total count) are intentionally omitted
/// so clients and blind self-play agents cannot infer target constructions or structure
/// before requesting a hint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacedFragment {
    pub slot_id: String,
    pub display: String,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Learner-safe projection of the active (or just-completed) prompt.
///
/// Uses an opaque `attempt_id` only (omits `prompt_id`, which may name the target
/// construction) and sends only already-placed fragments plus `more_needed: bool`
/// and `collapsed_partial` (D9 unspaced `___` gap collapse, zero slot-count leak).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptView {
    pub attempt_id: AttemptId,
    pub fixture_kind: FixtureKind,
    pub rubric_points_eligible: bool,
    pub band: JlptBand,
    pub prompt_token: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_register: Option<RegisterFormality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locked_register: Option<RegisterFormality>,
    pub placed_fragments: Vec<PlacedFragment>,
    pub more_needed: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub collapsed_partial: String,
    pub hints_used: u8,
    pub hint_cues: Vec<String>,
    pub had_error: bool,
    pub abstained: bool,
    pub given_up: bool,
}

/// Learner-safe view returned by the reducer.
///
/// Must never contain hidden answer keys, holdout prompts, or internal LP graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct View {
    pub session_rev: SessionRev,
    pub edition: EditionRef,
    pub mode: SessionMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_prompt: Option<PromptView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_feedback: Option<ViewFeedback>,
    pub score: u32,
    pub completed_attempts: u64,
    pub first_attempt_clean_count: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub one_shot_complete_count: u64,
    pub assisted_completion_count: u64,
    pub pending_tickets: usize,
}

/// Read-only `profile.summary` response projection (Plan §8).
/// Strictly decoupled from the developer rubric grade.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub session_rev: SessionRev,
    pub edition: EditionRef,
    pub score: u32,
    pub completed_attempts: u64,
    pub first_attempt_clean_count: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub one_shot_complete_count: u64,
    pub assisted_completion_count: u64,
    pub unaided_error_count: u64,
    pub abstain_count: u64,
    pub pending_tickets: usize,
}

/// Pure deterministic reducer contract (Plan §8):
/// `(state, cmd, clock, seed, edition) -> (events, view)`.
///
/// Implementations must not read wall-clock time, OS entropy, or global mutable state.
pub trait Reducer {
    type State;
    type Error;

    fn reduce(
        &self,
        state: &Self::State,
        cmd: &CommandEnvelope,
        clock: ClockTick,
        seed: Seed,
        edition: &EditionRef,
    ) -> Result<(Vec<Event>, View), Self::Error>;
}
