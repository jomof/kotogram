use crate::staging::RejectionReason;
use crate::types::{DraftId, LpId, SentenceId};
use thiserror::Error;

/// Errors returned by corpus selection, staging, and snapshot verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CorpusError {
    #[error("anchor LP `{anchor_lp}` cannot also appear in forbidden_untaught")]
    AnchorInForbiddenSet { anchor_lp: LpId },

    #[error("invalid span proof for sentence `{sentence_id}`: {detail}")]
    InvalidSpanProof {
        sentence_id: SentenceId,
        detail: String,
    },

    #[error("holdout wall violation for sentence `{sentence_id}`: {reason}")]
    HoldoutWallViolation {
        sentence_id: SentenceId,
        reason: String,
    },

    #[error("snapshot integrity failure: {detail}")]
    SnapshotIntegrityFailed { detail: String },

    #[error("duplicate draft id `{draft_id}`")]
    DuplicateDraftId { draft_id: DraftId },

    #[error("draft `{draft_id}` not found")]
    DraftNotFound { draft_id: DraftId },

    #[error("invalid draft transition for `{draft_id}` from {current} to {attempted}")]
    InvalidDraftTransition {
        draft_id: DraftId,
        current: String,
        attempted: String,
    },

    #[error("promotion blocked for draft `{draft_id}`: {reasons:?}")]
    PromotionBlocked {
        draft_id: DraftId,
        reasons: Vec<RejectionReason>,
    },

    #[error("invalid reviewer id: reviewer id must be non-empty")]
    EmptyReviewerId,

    #[error("invalid deployment mode: expected {expected}, actual {actual}")]
    InvalidDeploymentMode {
        expected: &'static str,
        actual: &'static str,
    },

    #[error("cannot transition to production_serve while corpus snapshot is empty")]
    CannotServeEmptyCorpus,

    #[error("persistence I/O error at `{path}`: {detail}")]
    PersistenceIo { path: String, detail: String },

    #[error("persistence integrity failure for {artifact}: {detail}")]
    PersistenceIntegrityFailed {
        artifact: &'static str,
        detail: String,
    },

    #[error("kg-contracts mapping failure for `{field}`: {detail}")]
    ContractMappingFailed { field: &'static str, detail: String },

    #[error("vocab obligations validation failed ({count} violation(s)): {summary}")]
    VocabObligationsInvalid { count: usize, summary: String },

    #[error("grammar obligations validation failed ({count} violation(s)): {summary}")]
    GrammarObligationsInvalid { count: usize, summary: String },
}
