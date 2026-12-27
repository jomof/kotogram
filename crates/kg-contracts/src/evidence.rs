use serde::{Deserialize, Serialize};

use crate::LpId;

/// Typed grading observation per actually probed Learning Point (Plan §6).
///
/// Never apply a blanket pass/fail across every tag on a sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    /// First-attempt independent production in a valid target span.
    UnaidedCorrect,
    /// Genuine failed recall — must never be erased by a later retry in the same prompt.
    UnaidedError,
    /// Completed only after a hint, partial reveal, or temporary scaffold.
    AssistedOrHint,
    /// Seen in an intro or alternate accepted path, not required by the prompt.
    ExposedOnly,
    /// Omitted or not tested — no SRS update.
    Unobserved,
    /// Flagged plausible alternative pending curator review — neutral, no penalty.
    AbstainUnseenAlt,
}

impl EvidenceKind {
    /// All six canonical variants in specification order.
    pub const ALL: [EvidenceKind; 6] = [
        EvidenceKind::UnaidedCorrect,
        EvidenceKind::UnaidedError,
        EvidenceKind::AssistedOrHint,
        EvidenceKind::ExposedOnly,
        EvidenceKind::Unobserved,
        EvidenceKind::AbstainUnseenAlt,
    ];

    /// Whether this observation should trigger an SRS state update.
    /// Per `docs/spec/srs-scheduler.md`, only unaided recall (`UnaidedCorrect`,
    /// `UnaidedError`) updates memory state; `AssistedOrHint` never does.
    pub fn updates_srs(self) -> bool {
        matches!(self, Self::UnaidedCorrect | Self::UnaidedError)
    }

    /// Whether this observation counts as unaided recall (correct or error).
    pub fn is_unaided(self) -> bool {
        matches!(self, Self::UnaidedCorrect | Self::UnaidedError)
    }

    /// Whether a subsequent retry in the same attempt is permitted to overwrite this evidence.
    /// `UnaidedError` is strictly immutable within an attempt to prevent retry laundering.
    pub fn can_be_erased_by_retry(self) -> bool {
        false
    }
}

/// Append-only evidence observation emitted for one LP during an attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRecord {
    pub lp_id: LpId,
    pub kind: EvidenceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slot_id: Option<String>,
    pub tick_ms: i64,
}
