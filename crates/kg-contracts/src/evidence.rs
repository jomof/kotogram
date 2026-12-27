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

/// Evidence channel separating contextual sentence production (Track P) from
/// standalone vocabulary recall (Track L) without mutating `EvidenceKind::ALL`.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceChannel {
    /// Primary contextual sentence-production channel (updates Track P & durable mastery).
    #[default]
    SentenceProduction,
    /// Isolated standalone vocabulary quiz channel (updates Track L only; never durable mastery).
    VocabStandalone,
}

impl EvidenceChannel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SentenceProduction => "sentence_production",
            Self::VocabStandalone => "vocab_standalone",
        }
    }

    pub fn is_sentence_production(&self) -> bool {
        matches!(self, Self::SentenceProduction)
    }
}

/// Typed evidence classification strictly for `EvidenceChannel::VocabStandalone` (Track L).
///
/// Standalone recall never updates contextual Track P FSRS-7 memory or `MasteryStatus::Durable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocabEvidenceKind {
    /// Clean, unaided, first-attempt full match on a standalone vocabulary item (Track L Good).
    VocabStandaloneRecall,
    /// Failed recall or confusable near-miss on a standalone vocabulary item (Track L Again).
    VocabStandaloneError,
    /// Completed after a hint, reveal, or prior error (telemetry only; no Track L FSRS update).
    VocabStandaloneAssisted,
    /// Revealed via give-up without unaided recall (telemetry only; no Track L FSRS update).
    VocabStandaloneExposed,
    /// Challenged via `UnseenValidAlt` pending adjudication (neutral; no penalty).
    VocabStandaloneAbstain,
}

impl VocabEvidenceKind {
    /// All five canonical standalone vocabulary evidence variants.
    pub const ALL: [Self; 5] = [
        Self::VocabStandaloneRecall,
        Self::VocabStandaloneError,
        Self::VocabStandaloneAssisted,
        Self::VocabStandaloneExposed,
        Self::VocabStandaloneAbstain,
    ];

    /// Whether this observation triggers a Track L (standalone vocab) FSRS update.
    pub const fn updates_srs(self) -> bool {
        matches!(
            self,
            Self::VocabStandaloneRecall | Self::VocabStandaloneError
        )
    }

    /// Whether this observation represents unaided standalone recall or error.
    pub const fn is_unaided(self) -> bool {
        self.updates_srs()
    }

    /// Standalone errors are immutable within an attempt (no retry laundering).
    pub const fn can_be_erased_by_retry(self) -> bool {
        false
    }
}

/// Append-only standalone vocabulary evidence observation for one `V` LP (Track L).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabEvidenceRecord {
    pub lp_id: LpId,
    pub kind: VocabEvidenceKind,
    pub tick_ms: i64,
}
