#![forbid(unsafe_code)]

//! Thin shared contracts for Kotogram (`kg`).
//!
//! All types in this crate are pure data/traits with zero wall-clock reads,
//! zero I/O, and deterministic ordering (`BTreeMap`/`BTreeSet`) so they can
//! be shared identically across native CLI/server builds and WASM targets.

pub mod audit_evidence;
pub mod corpus;
pub mod evidence;
pub mod id;
pub mod reducer;
pub mod rpc;
pub mod scorecard;

pub use audit_evidence::{
    evaluate_evidence_bundles, hex_lower, normalize_sha256, sha256_hex, AuditTarget,
    EvidenceBundle, ExclusionApproval, ExclusionKind, HardCapKind, HardCapSignal, LoadedBundle,
    Row1DispositionEvidence, SubgateEvidence, SubgateId, SubgateScore, SubgateScoring, SubgateSpec,
    ALL_SUBGATE_SPECS, EVIDENCE_BUNDLE_SCHEMA,
};
pub use corpus::{
    CorpusNeed, CorpusTicket, CorpusTicketStatus, RelaxationLevel, WeightedLp, CORPUS_TICKET_SCHEMA,
};
pub use evidence::{
    EvidenceChannel, EvidenceKind, EvidenceRecord, VocabEvidenceKind, VocabEvidenceRecord,
};
pub use id::{
    build_legacy_crosswalk_aliases, AttemptId, ClockTick, ContentDigest, EditionId, EditionRef,
    FixtureKind, JlptBand, LpId, LpKind, LpRef, PromptId, RegisterFormality, RequestId, Seed,
    SessionId, SessionRev, TicketId, VocabItemId, LEGACY_ID_CROSSWALK_ALIASES,
};
pub use reducer::{
    Command, CommandEnvelope, Event, FeedbackCategory, FeedbackTone, NoOpReason, PlacedFragment,
    ProfileSummary, PromptView, Reducer, RejectReason, SessionMode, StudyActivityMode, View,
    ViewFeedback, VocabQuizKind, FEEDBACK_VOCAB_ABSTAIN_CHALLENGED,
    FEEDBACK_VOCAB_ASSISTED_COMPLETE, FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS,
    FEEDBACK_VOCAB_MODE_ACTIVE, FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS, FEEDBACK_VOCAB_RECALL_CORRECT,
    FEEDBACK_VOCAB_RECALL_ERROR,
};
pub use rpc::{
    JsonRpcError, JsonRpcId, JsonRpcOutcome, JsonRpcRequest, JsonRpcResponse, MutationParams,
    RpcErrorCode, RpcMethod, RpcResult, JSONRPC_VERSION,
};
pub use scorecard::{
    baseline_snapshot, legacy_dispositions_points, trunc_2dp, ActiveCap, LetterGrade, RowSpec,
    RowStatus, ScorecardRow, ScorecardSnapshot, ALL_ROW_SPECS, LEGACY_YAML_DENOMINATOR,
    SCORECARD_SCHEMA,
};

/// Contract validation error shared across `kg-contracts` constructors and validators.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ContractError {
    #[error("{field} must not be empty")]
    EmptyField { field: &'static str },

    #[error("invalid {field}: {reason}")]
    InvalidFormat { field: &'static str, reason: String },

    #[error("invalid jsonrpc version: expected {expected:?}, got {actual:?}")]
    InvalidJsonRpcVersion {
        expected: &'static str,
        actual: String,
    },

    #[error("invalid schema: expected {expected:?}, got {actual:?}")]
    InvalidSchema {
        expected: &'static str,
        actual: String,
    },

    #[error("invalid scorecard: {reason}")]
    InvalidScorecard { reason: String },
}
