//! Strict, versioned audit evidence bundle contracts and pure evaluation logic
//! for `kg audit --evidence`.
//!
//! All evaluation here is deterministic (`BTreeMap`/`BTreeSet`), performs zero
//! I/O and zero wall-clock reads, and uses exact integer centipoint arithmetic
//! (`1 pt = 100 cp`) so scores never round up and never drift on IEEE 754 edges.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    baseline_snapshot, ActiveCap, ContentDigest, ContractError, EditionId, RowStatus,
    ScorecardSnapshot, LEGACY_YAML_DENOMINATOR,
};

/// Required schema identifier for `kg audit --evidence` bundles.
pub const EVIDENCE_BUNDLE_SCHEMA: &str = "kotogram-evidence-bundle/v1";

/// Row 1 disposition term weight in centipoints (`3.50 pts`).
const ROW1_DISPOSITION_WEIGHT_CP: u128 = 350;

/// Row 1 strict-import term weight in centipoints (`1.50 pts`).
const ROW1_IMPORT_WEIGHT_CP: u128 = 150;

/// Subgate scoring rule matching `Kotogram-scorecard.md` and
/// `kotogram-frozen-subgates/v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubgateScoring {
    /// `floor(max_points_cp * passed / denominator)`.
    Proportional,
    /// Full `max_points_cp` iff `passed == denominator && failed_case_ids.is_empty()`, else `0`.
    AllOrNothing,
}

/// Canonical subgate identifiers across rubric Rows 2–10.
///
/// IDs use canonical `snake_case` matching `Kotogram-scorecard.md` and
/// `kotogram-frozen-subgates/v1` (e.g. `row4_lifecycle`, `row5_witness_audit`).
/// Weights and scoring rules are pinned centrally in [`ALL_SUBGATE_SPECS`] so
/// evidence bundles cannot inflate or invent subgate points. Macro `50% G : 50% V`
/// terms in Rows 4, 5, and 7 are represented as equal-weight `_grammar` and
/// `_vocab` subgates so vocabulary volume cannot swamp grammar obligations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubgateId {
    // Row 2: Approved Grammar Obligations (12 pts = 6 * 2.0)
    Row2GrammarN5,
    Row2GrammarN4,
    Row2GrammarN3,
    Row2GrammarN2,
    Row2GrammarN1,
    Row2GrammarCrossExtra,

    // Row 3: Approved Vocabulary Obligations (12 pts = 4 * 2.0 + 4.0)
    Row3VocabTierCore,
    Row3VocabTierMid,
    Row3VocabTierLow,
    Row3VocabTierIdiom,
    Row3VocabUnweightedTail,

    // Row 4: Sentence Supply & Growth Loop (10 pts = 2.0 + 2.0 + 3.0 + 3.0)
    Row4SentenceSupplyGrammar,
    Row4SentenceSupplyVocab,
    Row4HoldoutTransfer,
    Row4Lifecycle,

    // Row 5: Witnessed Teachability (8 pts = 2.5 + 2.5 + 3.0)
    Row5ReachabilityGrammar,
    Row5ReachabilityVocab,
    Row5WitnessAudit,

    // Row 6: Answer, Partial-Credit & IME Correctness (12 pts = 4.0 + 5.0 + 3.0)
    Row6ImeGolden,
    Row6LatticeSuite,
    Row6BlindJpAudit,

    // Row 7: End-to-End Play Coverage & Fairness (12 pts = 2.5 + 2.5 + 4.0 + 3.0)
    Row7PrivilegedPlayGrammar,
    Row7PrivilegedPlayVocab,
    Row7BlindImperfect,
    Row7NoIdleStarvation,

    // Row 8: Learning Efficiency & Efficacy (15 pts = 4.0 + 3.0 + 8.0)
    Row8SrsReplayCalibration,
    Row8DebtDampingAblation,
    Row8HumanEfficacy,

    // Row 9: UX, Fun, Embed & Sidecar Flows (8 pts = 4 * 2.0)
    Row9CliA11y,
    Row9WebEmbed,
    Row9SidecarRoundtrip,
    Row9HumanPlaytestUx,

    // Row 10: Pure-Rust Reliability, Storage, Load & LFS (6 pts = 4 * 1.5)
    Row10BuildPureRust,
    Row10StorageIdempotency,
    Row10LoadP95,
    Row10LfsCleanClone,
}

/// Static specification of one rubric subgate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgateSpec {
    pub id: SubgateId,
    pub key: &'static str,
    pub row_id: u8,
    /// Exact subgate weight in centipoints (`1.50 pts = 150`).
    pub max_points_cp: u64,
    /// Whether this subgate may earn points while `content_edition == "unratified"`.
    pub allowed_when_unratified: bool,
    /// Proportional (`passed / N`) vs. binary `all_or_nothing` (`passed == N`).
    pub scoring: SubgateScoring,
}

impl SubgateSpec {
    pub fn max_points(self) -> f64 {
        cp_to_f64(self.max_points_cp)
    }
}

/// Complete registry of canonical subgates across Rows 2–10 (sum = `95.00 pts`).
pub const ALL_SUBGATE_SPECS: [SubgateSpec; 36] = [
    SubgateSpec {
        id: SubgateId::Row2GrammarN5,
        key: "row2_grammar_n5",
        row_id: 2,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row2GrammarN4,
        key: "row2_grammar_n4",
        row_id: 2,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row2GrammarN3,
        key: "row2_grammar_n3",
        row_id: 2,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row2GrammarN2,
        key: "row2_grammar_n2",
        row_id: 2,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row2GrammarN1,
        key: "row2_grammar_n1",
        row_id: 2,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row2GrammarCrossExtra,
        key: "row2_grammar_cross_extra",
        row_id: 2,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row3VocabTierCore,
        key: "row3_vocab_tier_core",
        row_id: 3,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row3VocabTierMid,
        key: "row3_vocab_tier_mid",
        row_id: 3,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row3VocabTierLow,
        key: "row3_vocab_tier_low",
        row_id: 3,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row3VocabTierIdiom,
        key: "row3_vocab_tier_idiom",
        row_id: 3,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row3VocabUnweightedTail,
        key: "row3_vocab_unweighted_tail",
        row_id: 3,
        max_points_cp: 400,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row4SentenceSupplyGrammar,
        key: "row4_sentence_supply_grammar",
        row_id: 4,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row4SentenceSupplyVocab,
        key: "row4_sentence_supply_vocab",
        row_id: 4,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row4HoldoutTransfer,
        key: "row4_holdout_transfer",
        row_id: 4,
        max_points_cp: 300,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row4Lifecycle,
        key: "row4_lifecycle",
        row_id: 4,
        max_points_cp: 300,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row5ReachabilityGrammar,
        key: "row5_reachability_grammar",
        row_id: 5,
        max_points_cp: 250,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row5ReachabilityVocab,
        key: "row5_reachability_vocab",
        row_id: 5,
        max_points_cp: 250,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row5WitnessAudit,
        key: "row5_witness_audit",
        row_id: 5,
        max_points_cp: 300,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row6ImeGolden,
        key: "row6_ime_golden",
        row_id: 6,
        max_points_cp: 400,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row6LatticeSuite,
        key: "row6_lattice_suite",
        row_id: 6,
        max_points_cp: 500,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row6BlindJpAudit,
        key: "row6_blind_jp_audit",
        row_id: 6,
        max_points_cp: 300,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row7PrivilegedPlayGrammar,
        key: "row7_privileged_play_grammar",
        row_id: 7,
        max_points_cp: 250,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row7PrivilegedPlayVocab,
        key: "row7_privileged_play_vocab",
        row_id: 7,
        max_points_cp: 250,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row7BlindImperfect,
        key: "row7_blind_imperfect",
        row_id: 7,
        max_points_cp: 400,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row7NoIdleStarvation,
        key: "row7_no_idle_starvation",
        row_id: 7,
        max_points_cp: 300,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row8SrsReplayCalibration,
        key: "row8_srs_replay_calibration",
        row_id: 8,
        max_points_cp: 400,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row8DebtDampingAblation,
        key: "row8_debt_damping_ablation",
        row_id: 8,
        max_points_cp: 300,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row8HumanEfficacy,
        key: "row8_human_efficacy",
        row_id: 8,
        max_points_cp: 800,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row9CliA11y,
        key: "row9_cli_a11y",
        row_id: 9,
        max_points_cp: 200,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row9WebEmbed,
        key: "row9_web_embed",
        row_id: 9,
        max_points_cp: 200,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row9SidecarRoundtrip,
        key: "row9_sidecar_roundtrip",
        row_id: 9,
        max_points_cp: 200,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row9HumanPlaytestUx,
        key: "row9_human_playtest_ux",
        row_id: 9,
        max_points_cp: 200,
        allowed_when_unratified: false,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row10BuildPureRust,
        key: "row10_build_pure_rust",
        row_id: 10,
        max_points_cp: 150,
        allowed_when_unratified: true,
        scoring: SubgateScoring::AllOrNothing,
    },
    SubgateSpec {
        id: SubgateId::Row10StorageIdempotency,
        key: "row10_storage_idempotency",
        row_id: 10,
        max_points_cp: 150,
        allowed_when_unratified: true,
        scoring: SubgateScoring::Proportional,
    },
    SubgateSpec {
        id: SubgateId::Row10LoadP95,
        key: "row10_load_p95",
        row_id: 10,
        max_points_cp: 150,
        allowed_when_unratified: true,
        scoring: SubgateScoring::AllOrNothing,
    },
    SubgateSpec {
        id: SubgateId::Row10LfsCleanClone,
        key: "row10_lfs_clean_clone",
        row_id: 10,
        max_points_cp: 150,
        allowed_when_unratified: true,
        scoring: SubgateScoring::AllOrNothing,
    },
];

impl SubgateId {
    pub fn spec(self) -> &'static SubgateSpec {
        ALL_SUBGATE_SPECS
            .iter()
            .find(|s| s.id == self)
            .expect("every SubgateId variant must exist in ALL_SUBGATE_SPECS")
    }

    pub fn as_str(self) -> &'static str {
        self.spec().key
    }
}

impl fmt::Display for SubgateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hard-cap trigger kinds defined in `Kotogram-scorecard.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardCapKind {
    // Critical defects -> cap 59 (F)
    AnswerOrHoldoutLeak,
    PrivateLearnerStateInGit,
    SilentDataLossOrCorruption,
    NonIdempotentDoubleGrading,
    UnlicensedContentInRepo,

    // Scope / efficacy blockers -> cap 89 (B)
    ContentEditionUnratified,
    UnresolvedReachabilityBlocker,
    UnfinishedFullManifestPrivilegedSelfPlay,
    AbsentRealHumanEfficacyEvidence,

    // Remaining mandatory gates -> cap 99 (A)
    UnweightedRareTailIncomplete,
    LfsCleanCloneUnverified,
    SidecarRoundtripUnverified,
    LoadTargetMissed,
    PendingBlindSampleAudit,
    OtherMandatoryGateOpen,
}

impl HardCapKind {
    pub fn cap(self) -> u8 {
        match self {
            Self::AnswerOrHoldoutLeak
            | Self::PrivateLearnerStateInGit
            | Self::SilentDataLossOrCorruption
            | Self::NonIdempotentDoubleGrading
            | Self::UnlicensedContentInRepo => 59,
            Self::ContentEditionUnratified
            | Self::UnresolvedReachabilityBlocker
            | Self::UnfinishedFullManifestPrivilegedSelfPlay
            | Self::AbsentRealHumanEfficacyEvidence => 89,
            Self::UnweightedRareTailIncomplete
            | Self::LfsCleanCloneUnverified
            | Self::SidecarRoundtripUnverified
            | Self::LoadTargetMissed
            | Self::PendingBlindSampleAudit
            | Self::OtherMandatoryGateOpen => 99,
        }
    }

    pub fn reason(self) -> &'static str {
        match self {
            Self::AnswerOrHoldoutLeak => "answer_or_holdout_leak",
            Self::PrivateLearnerStateInGit => "private_learner_state_in_git",
            Self::SilentDataLossOrCorruption => "silent_data_loss_or_corruption",
            Self::NonIdempotentDoubleGrading => "non_idempotent_double_grading",
            Self::UnlicensedContentInRepo => "unlicensed_content_in_repo",
            Self::ContentEditionUnratified => "content_edition_unratified",
            Self::UnresolvedReachabilityBlocker => "unresolved_reachability_blocker",
            Self::UnfinishedFullManifestPrivilegedSelfPlay => {
                "unfinished_full_manifest_privileged_self_play"
            }
            Self::AbsentRealHumanEfficacyEvidence => "absent_real_human_efficacy_evidence",
            Self::UnweightedRareTailIncomplete => "unweighted_rare_tail_incomplete",
            Self::LfsCleanCloneUnverified => "lfs_clean_clone_unverified",
            Self::SidecarRoundtripUnverified => "sidecar_roundtrip_unverified",
            Self::LoadTargetMissed => "load_target_missed",
            Self::PendingBlindSampleAudit => "pending_blind_sample_audit",
            Self::OtherMandatoryGateOpen => "other_mandatory_gate_open",
        }
    }

    pub fn to_active_cap(self) -> ActiveCap {
        ActiveCap {
            cap: self.cap(),
            reason: self.reason().to_string(),
        }
    }
}

/// Explicit hard-cap signal attached to an evidence bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardCapSignal {
    pub kind: HardCapKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_uri: Option<String>,
}

/// Classification for an approved Row 1 exclusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionKind {
    Invalid,
    Redundant,
}

/// Independently approved exclusion entry for Row 1 legacy files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExclusionApproval {
    pub file: String,
    pub classification: ExclusionKind,
    pub reason: String,
    pub approved_by: String,
}

/// Row 1 incremental disposition evidence (fixed denominator `1,374`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row1DispositionEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denominator: Option<u64>,
    pub audited_dispositions: u64,
    pub strict_imported_complete: u64,
    pub required_import_total: u64,
    pub quarantined: u64,
    pub excluded_approved: u64,
    pub split_sources_complete: u64,
    pub split_sources_total: u64,
    pub manifest_ref: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusions: Vec<ExclusionApproval>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub author_ids: Vec<String>,
}

/// Per-subgate frozen-denominator evidence record for Rows 2–10.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubgateEvidence {
    pub subgate_id: SubgateId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_id: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subgate_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denominator: Option<u64>,
    pub case_ids: Vec<String>,
    pub passed_case_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_case_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
    pub command_or_harness: String,
    pub evidence_uri: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub author_ids: Vec<String>,
}

/// Strict, versioned evidence bundle consumed by `kg audit --evidence`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceBundle {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    pub git_commit: String,
    pub content_edition: EditionId,
    pub edition_digest: Option<ContentDigest>,
    pub corpus_snapshot_digest: Option<ContentDigest>,
    pub captured_at: String,
    pub verifier_id: String,
    pub verifier_model: String,
    #[serde(default)]
    pub author_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row1: Option<Row1DispositionEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subgates: Vec<SubgateEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hard_caps: Vec<HardCapSignal>,
}

/// Per-subgate scoring summary emitted inside `ScorecardRow::subgates` when
/// evidence bundles are ingested (omitted in baseline snapshots when empty).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubgateScore {
    pub subgate_id: SubgateId,
    pub passed: u64,
    pub denominator: u64,
    pub earned_points: f64,
    pub max_points: f64,
    pub accepted: bool,
    pub stale: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_checks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_uri: Option<String>,
}

/// Target commit and edition pin against which evidence bundles are evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditTarget {
    pub captured_at: String,
    pub git_commit: String,
    pub content_edition: EditionId,
    pub edition_digest: Option<ContentDigest>,
    pub corpus_snapshot_digest: Option<ContentDigest>,
}

/// One parsed evidence bundle plus its source label and raw-byte SHA-256 digest.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedBundle {
    pub source: String,
    pub raw_sha256: String,
    pub bundle: EvidenceBundle,
}

/// Format bytes as lowercase ASCII hex.
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute lowercase SHA-256 hex digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_lower(&hasher.finalize())
}

/// Normalize a SHA-256 string (`"sha256:<64 hex>"` or `"<64 hex>"`) to lowercase
/// 64-character hex.
pub fn normalize_sha256(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let hex_part = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid sha256 digest {:?}: expected 64 hex chars (optional sha256: prefix)",
            raw
        ));
    }
    Ok(hex_part.to_ascii_lowercase())
}

fn cp_to_f64(cp: u64) -> f64 {
    (cp as f64) / 100.0
}

fn floor_ratio_cp(weight_cp: u64, passed: u64, total: u64) -> u64 {
    if total == 0 {
        return 0;
    }
    let clamped = passed.min(total) as u128;
    ((weight_cp as u128 * clamped) / (total as u128)) as u64
}

fn normalize_principal(id: &str) -> String {
    id.trim().to_ascii_lowercase()
}

fn is_non_empty_trimmed(s: &str) -> bool {
    !s.is_empty() && s.trim() == s
}

fn validate_metadata_and_sod(
    bundle: &EvidenceBundle,
    extra_authors: &[String],
    errors: &mut Vec<String>,
) {
    if !is_non_empty_trimmed(&bundle.captured_at) {
        errors.push("empty_or_untrimmed_captured_at".to_string());
    }
    if !is_non_empty_trimmed(&bundle.verifier_id) {
        errors.push("empty_or_untrimmed_verifier_id".to_string());
    }
    if !is_non_empty_trimmed(&bundle.verifier_model) {
        errors.push("empty_or_untrimmed_verifier_model".to_string());
    }

    let verifier_norm = normalize_principal(&bundle.verifier_id);
    let mut author_norms = BTreeSet::new();
    let mut saw_invalid_author = false;
    for author in bundle.author_ids.iter().chain(extra_authors.iter()) {
        if !is_non_empty_trimmed(author) {
            saw_invalid_author = true;
            continue;
        }
        author_norms.insert(normalize_principal(author));
    }
    if saw_invalid_author {
        errors.push("empty_or_untrimmed_author_id".to_string());
    }
    if author_norms.is_empty() {
        errors.push("missing_author_ids".to_string());
    } else if !verifier_norm.is_empty() && author_norms.contains(&verifier_norm) {
        errors.push(format!(
            "segregation_of_duties_violation:verifier_matches_author({})",
            bundle.verifier_id.trim()
        ));
    }
}

fn staleness_reasons(target: &AuditTarget, bundle: &EvidenceBundle) -> Vec<String> {
    let mut reasons = Vec::new();
    if bundle.git_commit.trim().is_empty() || bundle.git_commit != target.git_commit {
        reasons.push(format!(
            "stale_git_commit:expected={},got={}",
            target.git_commit, bundle.git_commit
        ));
    }
    if bundle.content_edition != target.content_edition {
        reasons.push(format!(
            "stale_content_edition:expected={},got={}",
            target.content_edition, bundle.content_edition
        ));
    }
    if bundle.edition_digest != target.edition_digest {
        reasons.push(format!(
            "stale_edition_digest:expected={},got={}",
            fmt_opt_digest(&target.edition_digest),
            fmt_opt_digest(&bundle.edition_digest)
        ));
    }
    if bundle.corpus_snapshot_digest != target.corpus_snapshot_digest {
        reasons.push(format!(
            "stale_corpus_snapshot_digest:expected={},got={}",
            fmt_opt_digest(&target.corpus_snapshot_digest),
            fmt_opt_digest(&bundle.corpus_snapshot_digest)
        ));
    }
    reasons
}

fn fmt_opt_digest(d: &Option<ContentDigest>) -> &str {
    d.as_ref().map_or("none", ContentDigest::as_str)
}

fn verify_artifact_digest<F>(
    source: &str,
    uri: &str,
    expected_raw: &str,
    label: &str,
    read_artifact_sha256: &F,
    errors: &mut Vec<String>,
) where
    F: Fn(&str, &str) -> Result<String, String>,
{
    let expected = match normalize_sha256(expected_raw) {
        Ok(h) => h,
        Err(reason) => {
            errors.push(format!("{label}_invalid_sha256:{reason}"));
            return;
        }
    };
    if uri.trim().is_empty() {
        errors.push(format!("{label}_missing_uri_for_sha256"));
        return;
    }
    match read_artifact_sha256(source, uri) {
        Ok(actual_raw) => match normalize_sha256(&actual_raw) {
            Ok(actual) if actual == expected => {}
            Ok(actual) => {
                errors.push(format!(
                    "{label}_sha256_mismatch:expected={expected},got={actual}"
                ));
            }
            Err(reason) => {
                errors.push(format!("{label}_computed_invalid_sha256:{reason}"));
            }
        },
        Err(reason) => {
            errors.push(format!("{label}_unreadable:{reason}"));
        }
    }
}

fn validate_row1<F>(
    source: &str,
    bundle: &EvidenceBundle,
    r1: &Row1DispositionEvidence,
    read_artifact_sha256: &F,
) -> Result<u64, Vec<String>>
where
    F: Fn(&str, &str) -> Result<String, String>,
{
    let mut errors = Vec::new();
    validate_metadata_and_sod(bundle, &r1.author_ids, &mut errors);

    if let Some(d) = r1.denominator {
        if d != LEGACY_YAML_DENOMINATOR {
            errors.push(format!(
                "row1_denominator_mismatch:expected={LEGACY_YAML_DENOMINATOR},got={d}"
            ));
        }
    }
    if r1.audited_dispositions > LEGACY_YAML_DENOMINATOR {
        errors.push(format!(
            "row1_audited_exceeds_denominator:{}>{LEGACY_YAML_DENOMINATOR}",
            r1.audited_dispositions
        ));
    }
    match r1.audited_dispositions.checked_add(r1.quarantined) {
        Some(total) if total <= LEGACY_YAML_DENOMINATOR => {}
        _ => errors.push(format!(
            "row1_audited_plus_quarantined_exceeds_denominator:{}+{}>{LEGACY_YAML_DENOMINATOR}",
            r1.audited_dispositions, r1.quarantined
        )),
    }
    if r1.excluded_approved > r1.audited_dispositions {
        errors.push(format!(
            "row1_excluded_exceeds_audited:{}>{}",
            r1.excluded_approved, r1.audited_dispositions
        ));
    }
    match r1.required_import_total.checked_add(r1.excluded_approved) {
        Some(accounted) => {
            if accounted < r1.audited_dispositions {
                errors.push(format!(
                    "row1_unaccounted_audited_files:required({})+excluded({})<audited({})",
                    r1.required_import_total, r1.excluded_approved, r1.audited_dispositions
                ));
            }
            if accounted > LEGACY_YAML_DENOMINATOR {
                errors.push(format!(
                    "row1_required_plus_excluded_exceeds_denominator:{}+{}>{LEGACY_YAML_DENOMINATOR}",
                    r1.required_import_total, r1.excluded_approved
                ));
            }
        }
        None => errors.push("row1_required_plus_excluded_overflow".to_string()),
    }
    if r1.strict_imported_complete > r1.required_import_total {
        errors.push(format!(
            "row1_strict_imported_exceeds_required:{}>{}",
            r1.strict_imported_complete, r1.required_import_total
        ));
    }
    let audited_non_excluded = r1.audited_dispositions.saturating_sub(r1.excluded_approved);
    if r1.strict_imported_complete > audited_non_excluded {
        errors.push(format!(
            "row1_strict_imported_exceeds_audited_non_excluded:{}>{audited_non_excluded}",
            r1.strict_imported_complete
        ));
    }
    if r1.split_sources_total > r1.required_import_total {
        errors.push(format!(
            "row1_split_total_exceeds_required:{}>{}",
            r1.split_sources_total, r1.required_import_total
        ));
    }
    if r1.split_sources_complete > r1.split_sources_total {
        errors.push(format!(
            "row1_split_complete_exceeds_split_total:{}>{}",
            r1.split_sources_complete, r1.split_sources_total
        ));
    }
    if r1.strict_imported_complete < r1.split_sources_complete {
        errors.push(format!(
            "row1_strict_imported_below_split_complete:{}<{}",
            r1.strict_imported_complete, r1.split_sources_complete
        ));
    }
    let incomplete_splits = r1
        .split_sources_total
        .saturating_sub(r1.split_sources_complete);
    let max_completable = r1.required_import_total.saturating_sub(incomplete_splits);
    if r1.strict_imported_complete > max_completable {
        errors.push(format!(
            "row1_strict_imported_counts_incomplete_splits:{}>{max_completable}",
            r1.strict_imported_complete
        ));
    }

    let has_any_activity =
        r1.audited_dispositions > 0 || r1.quarantined > 0 || r1.excluded_approved > 0;
    if has_any_activity && !is_non_empty_trimmed(&r1.manifest_ref) {
        errors.push("row1_missing_manifest_ref".to_string());
    }
    if let Some(ref digest) = r1.manifest_sha256 {
        verify_artifact_digest(
            source,
            &r1.manifest_ref,
            digest,
            "row1_manifest",
            read_artifact_sha256,
            &mut errors,
        );
    }
    if let Some(ref digest) = r1.artifact_sha256 {
        let uri = r1.evidence_uri.as_deref().unwrap_or("");
        verify_artifact_digest(
            source,
            uri,
            digest,
            "row1_artifact",
            read_artifact_sha256,
            &mut errors,
        );
    }

    if !r1.exclusions.is_empty() {
        if r1.exclusions.len() as u64 != r1.excluded_approved {
            errors.push(format!(
                "row1_exclusions_count_mismatch:entries={},excluded_approved={}",
                r1.exclusions.len(),
                r1.excluded_approved
            ));
        }
        let author_norms: BTreeSet<String> = bundle
            .author_ids
            .iter()
            .chain(r1.author_ids.iter())
            .filter(|a| is_non_empty_trimmed(a))
            .map(|a| normalize_principal(a))
            .collect();
        let mut seen_files = BTreeSet::new();
        for ex in &r1.exclusions {
            if !is_non_empty_trimmed(&ex.file) {
                errors.push("row1_exclusion_empty_file".to_string());
            } else if !seen_files.insert(ex.file.as_str()) {
                errors.push(format!("row1_exclusion_duplicate_file:{}", ex.file));
            }
            if !is_non_empty_trimmed(&ex.reason) {
                errors.push(format!("row1_exclusion_empty_reason:{}", ex.file));
            }
            if !is_non_empty_trimmed(&ex.approved_by) {
                errors.push(format!("row1_exclusion_empty_approver:{}", ex.file));
            } else if author_norms.contains(&normalize_principal(&ex.approved_by)) {
                errors.push(format!(
                    "row1_exclusion_self_approved:{}:{}",
                    ex.file, ex.approved_by
                ));
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let term1_cp = (ROW1_DISPOSITION_WEIGHT_CP * r1.audited_dispositions as u128)
        / LEGACY_YAML_DENOMINATOR as u128;
    let term2_cp = if r1.required_import_total == 0 {
        0
    } else {
        (ROW1_IMPORT_WEIGHT_CP * r1.strict_imported_complete as u128)
            / r1.required_import_total as u128
    };
    Ok((term1_cp + term2_cp).min(500) as u64)
}

fn validate_subgate<F>(
    source: &str,
    bundle: &EvidenceBundle,
    sg: &SubgateEvidence,
    read_artifact_sha256: &F,
) -> (u64, u64, u64, Vec<String>)
where
    F: Fn(&str, &str) -> Result<String, String>,
{
    let spec = sg.subgate_id.spec();
    let mut errors = Vec::new();
    validate_metadata_and_sod(bundle, &sg.author_ids, &mut errors);

    if let Some(rid) = sg.row_id {
        if rid != spec.row_id {
            errors.push(format!(
                "subgate_row_mismatch:expected={},got={rid}",
                spec.row_id
            ));
        }
    }
    if let Some(weight) = sg.subgate_weight {
        if !weight.is_finite() || (weight - spec.max_points()).abs() > 1e-9 {
            errors.push(format!(
                "subgate_weight_mismatch:expected={},got={weight}",
                spec.max_points()
            ));
        }
    }
    if !is_non_empty_trimmed(&sg.command_or_harness) {
        errors.push("empty_or_untrimmed_command_or_harness".to_string());
    }
    if !is_non_empty_trimmed(&sg.evidence_uri) {
        errors.push("empty_or_untrimmed_evidence_uri".to_string());
    }

    let mut frozen = BTreeSet::new();
    for id in &sg.case_ids {
        if !is_non_empty_trimmed(id) {
            errors.push("empty_or_untrimmed_case_id".to_string());
        } else if !frozen.insert(id.as_str()) {
            errors.push(format!("duplicate_frozen_case_id:{id}"));
        }
    }
    if sg.case_ids.is_empty() || frozen.is_empty() {
        errors.push("zero_denominator".to_string());
    }
    if let Some(denom) = sg.denominator {
        if denom == 0 {
            errors.push("declared_denominator_zero".to_string());
        } else if denom != sg.case_ids.len() as u64 {
            errors.push(format!(
                "denominator_mismatch:declared={denom},case_ids={}",
                sg.case_ids.len()
            ));
        }
    }

    let mut passed = BTreeSet::new();
    for id in &sg.passed_case_ids {
        if !is_non_empty_trimmed(id) {
            errors.push("empty_or_untrimmed_passed_case_id".to_string());
            continue;
        }
        if !passed.insert(id.as_str()) {
            errors.push(format!("duplicate_passed_case_id:{id}"));
        }
        if !frozen.contains(id.as_str()) {
            errors.push(format!("fabricated_passed_case_id:{id}"));
        }
    }
    if sg.passed_case_ids.len() > sg.case_ids.len() {
        errors.push(format!(
            "passed_exceeds_denominator:{}>{}",
            sg.passed_case_ids.len(),
            sg.case_ids.len()
        ));
    }

    let mut failed = BTreeSet::new();
    for id in &sg.failed_case_ids {
        if !is_non_empty_trimmed(id) {
            errors.push("empty_or_untrimmed_failed_case_id".to_string());
            continue;
        }
        if !failed.insert(id.as_str()) {
            errors.push(format!("duplicate_failed_case_id:{id}"));
        }
        if !frozen.contains(id.as_str()) {
            errors.push(format!("fabricated_failed_case_id:{id}"));
        }
        if passed.contains(id.as_str()) {
            errors.push(format!("case_in_both_passed_and_failed:{id}"));
        }
    }

    if let Some(ref digest) = sg.artifact_sha256 {
        verify_artifact_digest(
            source,
            &sg.evidence_uri,
            digest,
            "artifact",
            read_artifact_sha256,
            &mut errors,
        );
    }

    let denom_u64 = sg.case_ids.len() as u64;
    if errors.is_empty() {
        let passed_u64 = passed.len() as u64;
        let cp = match spec.scoring {
            SubgateScoring::Proportional => {
                floor_ratio_cp(spec.max_points_cp, passed_u64, denom_u64)
            }
            SubgateScoring::AllOrNothing => {
                if denom_u64 > 0 && passed_u64 == denom_u64 && failed.is_empty() {
                    spec.max_points_cp
                } else {
                    0
                }
            }
        };
        (passed_u64, denom_u64, cp, errors)
    } else {
        (0, denom_u64, 0, errors)
    }
}

fn subgate_is_full_pass(scores: &BTreeMap<SubgateId, SubgateScore>, id: SubgateId) -> bool {
    scores
        .get(&id)
        .is_some_and(|s| s.accepted && !s.stale && s.denominator > 0 && s.passed == s.denominator)
}

/// Deterministically merge, verify, and score zero or more evidence bundles
/// into a validated `kotogram-scorecard/v1` snapshot.
///
/// Structural errors (wrong schema, ratified target missing `edition_digest`)
/// return `Err`. Semantic audit rejections (stale commit/digest, segregation of
/// duties violation, fabricated/duplicate case IDs, SHA-256 mismatch, duplicate
/// or replayed evidence, or edition-gated subgates submitted while unratified)
/// succeed with `0.0` credit and explicit `failed_checks` (plus `stale: true`
/// when stale) so callers can publish the honest failure state.
pub fn evaluate_evidence_bundles<F>(
    target: &AuditTarget,
    bundles: &[LoadedBundle],
    extra_caps: &[ActiveCap],
    read_artifact_sha256: F,
) -> Result<ScorecardSnapshot, ContractError>
where
    F: Fn(&str, &str) -> Result<String, String>,
{
    if target.content_edition.is_ratified() && target.edition_digest.is_none() {
        return Err(ContractError::InvalidScorecard {
            reason: format!(
                "ratified content_edition {:?} requires an edition_digest",
                target.content_edition
            ),
        });
    }
    for loaded in bundles {
        if loaded.bundle.schema != EVIDENCE_BUNDLE_SCHEMA {
            return Err(ContractError::InvalidSchema {
                expected: EVIDENCE_BUNDLE_SCHEMA,
                actual: loaded.bundle.schema.clone(),
            });
        }
    }

    // Sort indices deterministically so merge order never depends on CLI order.
    let mut order: Vec<usize> = (0..bundles.len()).collect();
    order.sort_by(|&a, &b| {
        bundles[a]
            .raw_sha256
            .cmp(&bundles[b].raw_sha256)
            .then_with(|| bundles[a].source.cmp(&bundles[b].source))
    });

    // Detect replayed raw payloads and duplicate/conflicting `bundle_id`s.
    let mut raw_sha_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut bundle_id_shas: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    let mut bundle_id_counts: BTreeMap<String, usize> = BTreeMap::new();
    for &idx in &order {
        let loaded = &bundles[idx];
        *raw_sha_counts
            .entry(loaded.raw_sha256.as_str())
            .or_insert(0) += 1;
        if let Some(ref bid) = loaded.bundle.bundle_id {
            if is_non_empty_trimmed(bid) {
                *bundle_id_counts.entry(bid.clone()).or_insert(0) += 1;
                bundle_id_shas
                    .entry(bid.clone())
                    .or_default()
                    .insert(loaded.raw_sha256.as_str());
            }
        }
    }

    let mut bundle_replay_reasons: Vec<Vec<String>> = vec![Vec::new(); bundles.len()];
    for &idx in &order {
        let loaded = &bundles[idx];
        if raw_sha_counts
            .get(loaded.raw_sha256.as_str())
            .copied()
            .unwrap_or(0)
            > 1
        {
            bundle_replay_reasons[idx].push(format!("replayed_bundle_payload:{}", loaded.source));
        }
        if let Some(ref bid) = loaded.bundle.bundle_id {
            if !is_non_empty_trimmed(bid) {
                bundle_replay_reasons[idx].push("empty_or_untrimmed_bundle_id".to_string());
            } else if bundle_id_counts.get(bid).copied().unwrap_or(0) > 1 {
                let unique_shas = bundle_id_shas.get(bid).map_or(0, BTreeSet::len);
                if unique_shas > 1 {
                    bundle_replay_reasons[idx].push(format!("conflicting_bundle_id:{bid}"));
                } else {
                    bundle_replay_reasons[idx].push(format!("replayed_bundle_id:{bid}"));
                }
            }
        }
    }

    let mut snapshot = baseline_snapshot(target.captured_at.clone(), target.git_commit.clone());
    snapshot.content_edition = target.content_edition.clone();
    snapshot.edition_digest = target.edition_digest.clone();
    snapshot.corpus_snapshot_digest = target.corpus_snapshot_digest.clone();
    snapshot.active_caps.clear();
    if target.content_edition.is_ratified() {
        snapshot
            .principal_decisions_open
            .retain(|d| d != "ratify_all_level_edition_boundary");
    }

    // Collect Row 1 candidates, subgate candidates, seeds, and hard caps.
    let mut row1_entries: Vec<usize> = Vec::new();
    let mut subgate_entries: BTreeMap<SubgateId, Vec<(usize, usize)>> = BTreeMap::new();
    let mut seeds: BTreeSet<u64> = BTreeSet::new();
    let mut caps: BTreeSet<ActiveCap> = extra_caps.iter().cloned().collect();

    for &idx in &order {
        let bundle = &bundles[idx].bundle;
        let stale = !staleness_reasons(target, bundle).is_empty();
        if !stale && bundle_replay_reasons[idx].is_empty() {
            seeds.extend(bundle.seeds.iter().copied());
        }
        for sig in &bundle.hard_caps {
            caps.insert(sig.kind.to_active_cap());
        }
        if bundle.row1.is_some() {
            row1_entries.push(idx);
        }
        for (sg_idx, sg) in bundle.subgates.iter().enumerate() {
            subgate_entries
                .entry(sg.subgate_id)
                .or_default()
                .push((idx, sg_idx));
        }
    }
    snapshot.seeds = seeds.into_iter().collect();

    let mut row_cp = [0_u64; 10];
    let mut row_stale = [false; 10];

    // Evaluate Row 1.
    if !row1_entries.is_empty() {
        let mut reasons: BTreeSet<String> = BTreeSet::new();
        let mut uris: BTreeSet<String> = BTreeSet::new();
        for &idx in &row1_entries {
            let loaded = &bundles[idx];
            let r1 = loaded.bundle.row1.as_ref().expect("row1 present");
            if let Some(ref u) = r1.evidence_uri {
                if !u.trim().is_empty() {
                    uris.insert(u.clone());
                }
            } else if !r1.manifest_ref.trim().is_empty() {
                uris.insert(r1.manifest_ref.clone());
            }
            let sr = staleness_reasons(target, &loaded.bundle);
            if !sr.is_empty() {
                row_stale[0] = true;
                reasons.extend(sr);
            }
            reasons.extend(bundle_replay_reasons[idx].iter().cloned());
        }
        if row1_entries.len() > 1 {
            let first = bundles[row1_entries[0]].bundle.row1.as_ref().expect("row1");
            let all_equal = row1_entries[1..]
                .iter()
                .all(|&i| bundles[i].bundle.row1.as_ref() == Some(first));
            if all_equal {
                reasons.insert("replayed_row1_evidence".to_string());
            } else {
                reasons.insert("conflicting_row1_evidence".to_string());
            }
        } else {
            let idx = row1_entries[0];
            let loaded = &bundles[idx];
            let r1 = loaded.bundle.row1.as_ref().expect("row1");
            match validate_row1(&loaded.source, &loaded.bundle, r1, &read_artifact_sha256) {
                Ok(cp) if reasons.is_empty() => {
                    row_cp[0] = cp;
                    let row1 = &mut snapshot.rows[0];
                    row1.numerator = Some(r1.audited_dispositions);
                    row1.denominator = Some(LEGACY_YAML_DENOMINATOR);
                    row1.strict_imported = Some(r1.strict_imported_complete);
                    row1.quarantined = Some(r1.quarantined);
                    row1.excluded_approved = Some(r1.excluded_approved);
                    row1.earned_points = cp_to_f64(cp);
                }
                Ok(_) => {}
                Err(errs) => reasons.extend(errs),
            }
        }
        let row1 = &mut snapshot.rows[0];
        row1.stale = row_stale[0];
        if !reasons.is_empty() {
            row_cp[0] = 0;
            row1.numerator = Some(0);
            row1.denominator = Some(LEGACY_YAML_DENOMINATOR);
            row1.strict_imported = Some(0);
            row1.quarantined = Some(0);
            row1.excluded_approved = Some(0);
            row1.earned_points = 0.0;
            row1.failed_checks.extend(reasons);
        }
        if !uris.is_empty() {
            row1.evidence_uri = Some(uris.into_iter().collect::<Vec<_>>().join(", "));
        }
    }

    // Evaluate Rows 2–10 subgates.
    let mut subgate_scores: BTreeMap<SubgateId, SubgateScore> = BTreeMap::new();
    let mut subgate_cp_map: BTreeMap<SubgateId, u64> = BTreeMap::new();
    let mut row_failed_checks: [BTreeSet<String>; 10] = std::array::from_fn(|_| BTreeSet::new());
    let mut row_uris: [BTreeSet<String>; 10] = std::array::from_fn(|_| BTreeSet::new());
    let mut row_eligible_measured = [false; 10];
    let mut row_num_sum = [0_u64; 10];
    let mut row_den_sum = [0_u64; 10];

    for (subgate_id, entries) in subgate_entries {
        let spec = subgate_id.spec();
        let r_idx = (spec.row_id - 1) as usize;
        let mut reasons: BTreeSet<String> = BTreeSet::new();
        let mut sg_stale = false;
        let mut uris: BTreeSet<String> = BTreeSet::new();

        for &(b_idx, sg_idx) in &entries {
            let loaded = &bundles[b_idx];
            let sg = &loaded.bundle.subgates[sg_idx];
            if !sg.evidence_uri.trim().is_empty() {
                uris.insert(sg.evidence_uri.clone());
                row_uris[r_idx].insert(sg.evidence_uri.clone());
            }
            let sr = staleness_reasons(target, &loaded.bundle);
            if !sr.is_empty() {
                sg_stale = true;
                reasons.extend(sr);
            }
            reasons.extend(bundle_replay_reasons[b_idx].iter().cloned());
        }

        if !target.content_edition.is_ratified() && !spec.allowed_when_unratified {
            reasons.insert("edition_unratified:subgate_requires_ratified_edition".to_string());
        }

        let mut passed_out = 0_u64;
        let mut denom_out = 0_u64;
        let mut cp_out = 0_u64;

        if entries.len() > 1 {
            let same_bundle = entries.iter().all(|&(b, _)| b == entries[0].0);
            if same_bundle {
                reasons.insert(format!("duplicate_subgate_in_bundle:{}", spec.key));
            } else {
                let (b0, s0) = entries[0];
                let first = &bundles[b0].bundle.subgates[s0];
                let all_equal = entries[1..]
                    .iter()
                    .all(|&(b, s)| &bundles[b].bundle.subgates[s] == first);
                if all_equal {
                    reasons.insert(format!("replayed_subgate_evidence:{}", spec.key));
                } else {
                    reasons.insert(format!("conflicting_subgate_evidence:{}", spec.key));
                }
            }
        } else {
            let (b_idx, sg_idx) = entries[0];
            let loaded = &bundles[b_idx];
            let sg = &loaded.bundle.subgates[sg_idx];
            let (p, d, cp, errs) =
                validate_subgate(&loaded.source, &loaded.bundle, sg, &read_artifact_sha256);
            denom_out = d;
            if errs.is_empty() {
                passed_out = p;
                cp_out = cp;
            } else {
                reasons.extend(errs);
            }
        }

        // Only eligible (or ratified) subgates can taint row_stale with staleness;
        // rows 2, 3, and 7 remain unmeasured (0.0) while content_edition is unratified.
        let edition_allowed = target.content_edition.is_ratified() || spec.allowed_when_unratified;
        if sg_stale && edition_allowed {
            row_stale[r_idx] = true;
        }

        let accepted = reasons.is_empty() && !sg_stale && edition_allowed;
        if !accepted {
            passed_out = 0;
            cp_out = 0;
            for r in &reasons {
                row_failed_checks[r_idx].insert(format!("{}:{r}", spec.key));
            }
        } else {
            row_eligible_measured[r_idx] = true;
            row_num_sum[r_idx] = row_num_sum[r_idx].saturating_add(passed_out);
            row_den_sum[r_idx] = row_den_sum[r_idx].saturating_add(denom_out);
            subgate_cp_map.insert(subgate_id, cp_out);
        }

        let score = SubgateScore {
            subgate_id,
            passed: passed_out,
            denominator: denom_out,
            earned_points: cp_to_f64(cp_out),
            max_points: spec.max_points(),
            accepted,
            stale: sg_stale,
            failed_checks: reasons.into_iter().collect(),
            evidence_uri: if uris.is_empty() {
                None
            } else {
                Some(uris.into_iter().collect::<Vec<_>>().join(", "))
            },
        };
        subgate_scores.insert(subgate_id, score);
    }

    // Finalize Rows 2–10.
    for r_idx in 1..10 {
        let row_id = (r_idx + 1) as u8;
        let row = &mut snapshot.rows[r_idx];
        let mut earned_cp = 0_u64;
        for (sg_id, score) in &subgate_scores {
            if sg_id.spec().row_id == row_id {
                row.subgates.push(score.clone());
                if score.accepted {
                    earned_cp = earned_cp.saturating_add(subgate_cp_map[sg_id]);
                }
            }
        }
        row.failed_checks
            .extend(row_failed_checks[r_idx].iter().cloned());
        if !row_uris[r_idx].is_empty() {
            row.evidence_uri = Some(
                row_uris[r_idx]
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
        if row_stale[r_idx] {
            row.stale = true;
            row.status = RowStatus::Unmeasured;
            row.numerator = None;
            row.denominator = None;
            row.earned_points = 0.0;
            row_cp[r_idx] = 0;
        } else if row_eligible_measured[r_idx] && row_den_sum[r_idx] > 0 {
            let max_cp = (row.max_points * 100.0).round() as u64;
            let clamped_cp = earned_cp.min(max_cp);
            row.status = RowStatus::Measured;
            row.numerator = Some(row_num_sum[r_idx]);
            row.denominator = Some(row_den_sum[r_idx]);
            row.earned_points = cp_to_f64(clamped_cp);
            row_cp[r_idx] = clamped_cp;
        } else {
            row.status = RowStatus::Unmeasured;
            row.numerator = None;
            row.denominator = None;
            row.earned_points = 0.0;
            row_cp[r_idx] = 0;
        }
    }

    // Automatically enforce mandatory rubric hard caps (cannot be bypassed by omitting them).
    if !target.content_edition.is_ratified() {
        caps.insert(HardCapKind::ContentEditionUnratified.to_active_cap());
    }
    let reachability_ok = !row_stale[4]
        && subgate_is_full_pass(&subgate_scores, SubgateId::Row5ReachabilityGrammar)
        && subgate_is_full_pass(&subgate_scores, SubgateId::Row5ReachabilityVocab);
    if !reachability_ok {
        caps.insert(HardCapKind::UnresolvedReachabilityBlocker.to_active_cap());
    }
    let privileged_play_ok = !row_stale[6]
        && subgate_is_full_pass(&subgate_scores, SubgateId::Row7PrivilegedPlayGrammar)
        && subgate_is_full_pass(&subgate_scores, SubgateId::Row7PrivilegedPlayVocab);
    if !privileged_play_ok {
        caps.insert(HardCapKind::UnfinishedFullManifestPrivilegedSelfPlay.to_active_cap());
    }
    let human_efficacy_ok =
        !row_stale[7] && subgate_is_full_pass(&subgate_scores, SubgateId::Row8HumanEfficacy);
    if !human_efficacy_ok {
        caps.insert(HardCapKind::AbsentRealHumanEfficacyEvidence.to_active_cap());
    }
    let rare_tail_ok =
        !row_stale[2] && subgate_is_full_pass(&subgate_scores, SubgateId::Row3VocabUnweightedTail);
    if !rare_tail_ok {
        caps.insert(HardCapKind::UnweightedRareTailIncomplete.to_active_cap());
    }
    let lfs_ok =
        !row_stale[9] && subgate_is_full_pass(&subgate_scores, SubgateId::Row10LfsCleanClone);
    if !lfs_ok {
        caps.insert(HardCapKind::LfsCleanCloneUnverified.to_active_cap());
    }
    let sidecar_ok =
        !row_stale[8] && subgate_is_full_pass(&subgate_scores, SubgateId::Row9SidecarRoundtrip);
    if !sidecar_ok {
        caps.insert(HardCapKind::SidecarRoundtripUnverified.to_active_cap());
    }
    let load_ok = !row_stale[9] && subgate_is_full_pass(&subgate_scores, SubgateId::Row10LoadP95);
    if !load_ok {
        caps.insert(HardCapKind::LoadTargetMissed.to_active_cap());
    }
    let blind_audit_ok =
        !row_stale[5] && subgate_is_full_pass(&subgate_scores, SubgateId::Row6BlindJpAudit);
    if !blind_audit_ok {
        caps.insert(HardCapKind::PendingBlindSampleAudit.to_active_cap());
    }

    snapshot.active_caps = caps.into_iter().collect();

    // Compute exact centipoint totals so IEEE 754 drift (e.g. 0.1 + 0.2) never appears.
    snapshot.recompute();
    let raw_cp: u64 = row_cp.iter().copied().sum::<u64>().min(10_000);
    let lowest_cap_cp: u64 = snapshot
        .lowest_active_cap()
        .map_or(10_000, |c| u64::from(c.cap) * 100);
    let eff_cp = raw_cp.min(lowest_cap_cp);
    snapshot.raw_total = cp_to_f64(raw_cp);
    snapshot.effective_total = cp_to_f64(eff_cp);

    snapshot.validate()?;
    Ok(snapshot)
}

/// Canonical repo-relative path to Kotogram's D12 licensing catalog.
pub const LICENSING_CATALOG_REF: &str = "LICENSING_CONSIDERATIONS.md";

/// Canonical `(card_id, data_card_ref)` third-party resources permitted under
/// [`DataRightsMode::PersonalUseCataloged`] (Principal Ruling D12).
pub const PERSONAL_USE_CATALOGED_SOURCES: &[(&str, &str)] = &[
    ("aozora-bunko", "docs/data-cards/aozora-bunko.md"),
    ("edrdg-jmdict", "docs/data-cards/jmdict-edrdg.md"),
    ("jawiki-ja", "docs/data-cards/jawiki-ja.md"),
    (
        "jpf-jf-standard-irodori",
        "docs/data-cards/jf-standard-irodori.md",
    ),
    ("ninjal-bccwj", "docs/data-cards/bccwj.md"),
    ("ninjal-cejc", "docs/data-cards/cejc.md"),
    ("ninjal-unidic", "docs/data-cards/unidic.md"),
    ("worksapp-sudachidict", "docs/data-cards/sudachidict.md"),
];

/// Permanently rejected third-party sources that always fire
/// [`HardCapKind::UnlicensedContentInRepo`] (`cap <= 59`), even under D12 Personal-Use Only.
pub const REJECTED_THIRD_PARTY_SOURCES: &[&str] = &["tatoeba-tanaka", "tatoeba-tanaka-rejected"];

/// Restricted (non-MIT / ShareAlike) card IDs that must never be declared
/// [`DataRightsMode::MitDistributable`].
const RESTRICTED_MIT_SOURCE_IDS: &[&str] = &[
    "edrdg-jmdict",
    "jawiki-ja",
    "jpf-jf-standard-irodori",
    "ninjal-bccwj",
    "ninjal-cejc",
    "tatoeba-tanaka",
    "tatoeba-tanaka-rejected",
];

/// Strict allowlist of MIT-compatible permissive SPDX identifiers for
/// [`DataRightsMode::MitDistributable`].
const MIT_PERMISSIVE_LICENSES: &[&str] = &[
    "0BSD",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "ISC",
    "MIT",
    "MIT-0",
    "Unlicense",
    "Zlib",
];

/// Data-rights posture for a third-party dictionary, frequency table, or corpus
/// referenced during an audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataRightsMode {
    /// Externally fetched offline reference; not bundled into the repository.
    OfflineReferenceOnly,
    /// Permissively licensed source cleared for MIT-compatible distribution.
    MitDistributable,
    /// Cataloged for personal-use local ingestion (Principal Ruling D12), backed
    /// by `LICENSING_CONSIDERATIONS.md`, a canonical `docs/data-cards/<name>.md`
    /// card, and pinned SHA-256 verification; never MIT-redistributable.
    PersonalUseCataloged,
}

/// Clearance state for an attested third-party data source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataClearanceStatus {
    Cleared,
    PendingPrincipalSignOff,
    Prohibited,
}

/// Auditable third-party source provenance claim evaluated against D12
/// `PersonalUseCataloged` and `cap <= 59` fail-closed rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataSourceAuditClaim {
    pub card_id: String,
    pub data_card_ref: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_card_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_card_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_sha256: Option<String>,
    pub license: String,
    pub distribution_mode: DataRightsMode,
    pub mit_repo_redistributable: bool,
    pub clearance_status: DataClearanceStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
}

/// Deterministic outcome of [`evaluate_data_source_claims`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataRightsAuditResult {
    pub compliant: bool,
    pub personal_use_cataloged_count: usize,
    pub active_caps: Vec<HardCapSignal>,
    pub failed_checks: Vec<String>,
}

/// Returns `true` if `card_id` is permanently rejected (e.g., Tatoeba/Tanaka).
pub fn is_rejected_third_party_source(card_id: &str) -> bool {
    REJECTED_THIRD_PARTY_SOURCES.contains(&card_id)
}

/// Returns the canonical `docs/data-cards/<name>.md` path for a cataloged
/// personal-use dataset, or `None` if uncataloged.
pub fn personal_use_cataloged_card_ref(card_id: &str) -> Option<&'static str> {
    PERSONAL_USE_CATALOGED_SOURCES
        .iter()
        .find(|(id, _)| *id == card_id)
        .map(|(_, path)| *path)
}

/// Returns `true` iff `(card_id, data_card_ref)` is cataloged under D12
/// `PersonalUseCataloged`.
pub fn is_personal_use_cataloged_source(card_id: &str, data_card_ref: &str) -> bool {
    personal_use_cataloged_card_ref(card_id) == Some(data_card_ref)
}

fn is_valid_repo_data_card_ref(raw: &str) -> bool {
    if raw.is_empty()
        || raw.contains('\\')
        || raw.contains("..")
        || !raw.starts_with("docs/data-cards/")
        || !raw.ends_with(".md")
        || raw == "docs/data-cards/.md"
    {
        return false;
    }
    let tail = &raw["docs/data-cards/".len()..];
    !tail.contains('/')
}

fn is_mit_permissive_license(license: &str) -> bool {
    MIT_PERMISSIVE_LICENSES
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(license.trim()))
}

/// Evaluates third-party source provenance claims under Principal Ruling D12.
///
/// Permits cataloged [`DataRightsMode::PersonalUseCataloged`] dictionaries and
/// frequency tables backed by `LICENSING_CONSIDERATIONS.md`, a canonical
/// `docs/data-cards/<name>.md` card, and valid SHA-256 verification (with ZERO
/// `UnlicensedContentInRepo` cap), while firing
/// [`HardCapKind::UnlicensedContentInRepo`] (`cap <= 59`) fail-closed for any
/// uncataloged source, rejected source, missing catalog/data-card entry,
/// SHA-256 mismatch, or MIT-redistribution flag breach.
pub fn evaluate_data_source_claims<F>(
    claims: &[DataSourceAuditClaim],
    read_artifact_sha256: F,
) -> DataRightsAuditResult
where
    F: Fn(&str, &str) -> Result<String, String>,
{
    let mut failed_checks = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let mut personal_use_cataloged_count = 0usize;

    for claim in claims {
        let id = claim.card_id.as_str();
        if !is_non_empty_trimmed(id) {
            failed_checks.push("empty_or_untrimmed_card_id".to_string());
            continue;
        }
        if !seen_ids.insert(id) {
            failed_checks.push(format!("duplicate_data_source_card_id:{id}"));
        }
        if !is_non_empty_trimmed(&claim.license)
            || claim
                .license
                .chars()
                .any(|c| c.is_control() || matches!(c, '\n' | '\r' | '\t'))
        {
            failed_checks.push(format!("{id}:invalid_license_string"));
        }
        if !is_valid_repo_data_card_ref(&claim.data_card_ref) {
            failed_checks.push(format!(
                "{id}:invalid_data_card_ref:{}",
                claim.data_card_ref
            ));
        }

        let expected_redist = claim.distribution_mode == DataRightsMode::MitDistributable;
        if claim.mit_repo_redistributable != expected_redist {
            failed_checks.push(format!(
                "{id}:mit_repo_redistributable_mismatch:expected={expected_redist},got={}",
                claim.mit_repo_redistributable
            ));
        }

        if let Some(raw_sha) = claim.data_card_sha256.as_deref() {
            if let Some(uri) = claim.data_card_uri.as_deref() {
                verify_artifact_digest(
                    id,
                    uri,
                    raw_sha,
                    &format!("{id}_data_card"),
                    &read_artifact_sha256,
                    &mut failed_checks,
                );
            } else if let Err(err) = normalize_sha256(raw_sha) {
                failed_checks.push(format!("{id}:invalid_data_card_sha256:{err}"));
            }
        }
        if let Some(raw_sha) = claim.source_sha256.as_deref() {
            if let Err(err) = normalize_sha256(raw_sha) {
                failed_checks.push(format!("{id}:invalid_source_sha256:{err}"));
            }
        }
        if let Some(raw_sha) = claim.catalog_sha256.as_deref() {
            let uri = claim
                .catalog_uri
                .as_deref()
                .or(claim.catalog_ref.as_deref())
                .unwrap_or("");
            verify_artifact_digest(
                id,
                uri,
                raw_sha,
                &format!("{id}_catalog"),
                &read_artifact_sha256,
                &mut failed_checks,
            );
        }

        match claim.distribution_mode {
            DataRightsMode::PersonalUseCataloged => {
                let before_len = failed_checks.len();
                if is_rejected_third_party_source(id) {
                    failed_checks.push(format!("{id}:rejected_third_party_source_prohibited"));
                } else {
                    match personal_use_cataloged_card_ref(id) {
                        None => {
                            failed_checks.push(format!("{id}:uncataloged_personal_use_source"));
                        }
                        Some(expected_ref) if claim.data_card_ref != expected_ref => {
                            failed_checks.push(format!(
                                "{id}:data_card_ref_mismatch:expected={expected_ref},got={}",
                                claim.data_card_ref
                            ));
                        }
                        Some(_) => {}
                    }
                }
                if claim.catalog_ref.as_deref() != Some(LICENSING_CATALOG_REF) {
                    failed_checks.push(format!(
                        "{id}:missing_or_invalid_catalog_ref:expected={LICENSING_CATALOG_REF}"
                    ));
                }
                if claim.clearance_status == DataClearanceStatus::Prohibited {
                    failed_checks.push(format!("{id}:prohibited_source_in_personal_use_cataloged"));
                }
                if claim.data_card_sha256.is_none() {
                    failed_checks.push(format!("{id}:missing_data_card_sha256"));
                }
                if claim.source_sha256.is_none() {
                    failed_checks.push(format!("{id}:missing_source_sha256"));
                }
                if failed_checks.len() == before_len {
                    personal_use_cataloged_count += 1;
                }
            }
            DataRightsMode::MitDistributable => {
                if RESTRICTED_MIT_SOURCE_IDS.contains(&id) {
                    failed_checks.push(format!("{id}:restricted_source_marked_mit_distributable"));
                }
                if is_rejected_third_party_source(id) {
                    failed_checks.push(format!("{id}:rejected_third_party_source_prohibited"));
                }
                if !is_mit_permissive_license(&claim.license) {
                    failed_checks.push(format!(
                        "{id}:non_mit_license_in_mit_distributable:{}",
                        claim.license
                    ));
                }
                if claim.clearance_status == DataClearanceStatus::Prohibited {
                    failed_checks.push(format!("{id}:prohibited_source_in_mit_distributable"));
                }
            }
            DataRightsMode::OfflineReferenceOnly => {
                if is_rejected_third_party_source(id)
                    && claim.clearance_status != DataClearanceStatus::Prohibited
                {
                    failed_checks.push(format!("{id}:rejected_third_party_source_prohibited"));
                }
            }
        }
    }

    failed_checks.sort();
    failed_checks.dedup();

    let mut active_caps = Vec::new();
    if !failed_checks.is_empty() {
        active_caps.push(HardCapSignal {
            kind: HardCapKind::UnlicensedContentInRepo,
            detail: Some(format!(
                "data-rights audit failed ({} check(s)): {}",
                failed_checks.len(),
                failed_checks
                    .iter()
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; ")
            )),
            evidence_uri: None,
        });
    }

    DataRightsAuditResult {
        compliant: failed_checks.is_empty(),
        personal_use_cataloged_count,
        active_caps,
        failed_checks,
    }
}

/// Evaluates third-party data-rights claims together with evidence bundles.
///
/// Valid [`DataRightsMode::PersonalUseCataloged`] sources add zero `cap <= 59`
/// penalties; any uncataloged, rejected, or SHA-256-mismatched source
/// automatically fires [`HardCapKind::UnlicensedContentInRepo`] (`cap <= 59`)
/// alongside any existing [`HardCapKind::PrivateLearnerStateInGit`] or bundle
/// caps.
pub fn evaluate_evidence_bundles_with_data_rights<F>(
    target: &AuditTarget,
    bundles: &[LoadedBundle],
    data_sources: &[DataSourceAuditClaim],
    extra_caps: &[ActiveCap],
    read_artifact_sha256: F,
) -> Result<(ScorecardSnapshot, DataRightsAuditResult), ContractError>
where
    F: Fn(&str, &str) -> Result<String, String>,
{
    let rights = evaluate_data_source_claims(data_sources, &read_artifact_sha256);
    let mut merged_caps = extra_caps.to_vec();
    for sig in &rights.active_caps {
        merged_caps.push(sig.kind.to_active_cap());
    }
    let snapshot = evaluate_evidence_bundles(target, bundles, &merged_caps, &read_artifact_sha256)?;
    Ok((snapshot, rights))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LetterGrade, ALL_ROW_SPECS};

    fn no_artifacts(_source: &str, uri: &str) -> Result<String, String> {
        Err(format!("artifact not provided in unit test: {uri}"))
    }

    fn base_target() -> AuditTarget {
        AuditTarget {
            captured_at: "2026-12-27T06:00:00Z".to_string(),
            git_commit: "e419d77".to_string(),
            content_edition: EditionId::unratified(),
            edition_digest: None,
            corpus_snapshot_digest: None,
        }
    }

    fn wrap_bundle(source: &str, bundle: EvidenceBundle) -> LoadedBundle {
        let bytes = serde_json::to_vec(&bundle).unwrap();
        LoadedBundle {
            source: source.to_string(),
            raw_sha256: sha256_hex(&bytes),
            bundle,
        }
    }

    fn empty_bundle(target: &AuditTarget) -> EvidenceBundle {
        EvidenceBundle {
            schema: EVIDENCE_BUNDLE_SCHEMA.to_string(),
            bundle_id: None,
            git_commit: target.git_commit.clone(),
            content_edition: target.content_edition.clone(),
            edition_digest: target.edition_digest.clone(),
            corpus_snapshot_digest: target.corpus_snapshot_digest.clone(),
            captured_at: target.captured_at.clone(),
            verifier_id: "gate-verify".to_string(),
            verifier_model: "hydrogen-l-tf-high".to_string(),
            author_ids: vec!["audit-ingest".to_string()],
            seeds: Vec::new(),
            row1: None,
            subgates: Vec::new(),
            hard_caps: Vec::new(),
        }
    }

    fn make_subgate(id: SubgateId, n: usize, passed: usize) -> SubgateEvidence {
        let case_ids: Vec<String> = (0..n).map(|i| format!("{id}.c{i}")).collect();
        let passed_case_ids = case_ids[..passed].to_vec();
        let failed_case_ids = case_ids[passed..].to_vec();
        SubgateEvidence {
            subgate_id: id,
            row_id: Some(id.spec().row_id),
            subgate_weight: Some(id.spec().max_points()),
            denominator: Some(n as u64),
            case_ids,
            passed_case_ids,
            failed_case_ids,
            artifact_sha256: None,
            command_or_harness: "cargo test --offline".to_string(),
            evidence_uri: format!("evidence/{id}.log"),
            author_ids: Vec::new(),
        }
    }

    #[test]
    fn subgate_registry_weights_sum_to_row_max_points() {
        let mut by_row: BTreeMap<u8, u64> = BTreeMap::new();
        let mut seen_ids = BTreeSet::new();
        for spec in ALL_SUBGATE_SPECS {
            assert!(seen_ids.insert(spec.id), "duplicate spec {}", spec.key);
            let serialized = serde_json::to_string(&spec.id).unwrap();
            assert_eq!(
                serialized,
                format!("\"{}\"", spec.key),
                "serde key mismatch for {}",
                spec.key
            );
            *by_row.entry(spec.row_id).or_insert(0) += spec.max_points_cp;
        }
        assert!(!by_row.contains_key(&1));
        for row_spec in ALL_ROW_SPECS.iter().skip(1) {
            let expected_cp = (row_spec.max_points * 100.0).round() as u64;
            assert_eq!(
                by_row.get(&row_spec.id).copied().unwrap_or(0),
                expected_cp,
                "row {} subgate sum mismatch",
                row_spec.id
            );
        }
    }

    #[test]
    fn unratified_blocks_edition_gated_rows_and_scores_eligible_subgates() {
        let target = base_target();
        let mut b = empty_bundle(&target);
        b.row1 = Some(Row1DispositionEvidence {
            denominator: Some(1374),
            audited_dispositions: 1300,
            strict_imported_complete: 1050,
            required_import_total: 1200,
            quarantined: 40,
            excluded_approved: 100,
            split_sources_complete: 7,
            split_sources_total: 10,
            manifest_ref: "manifests/row1.json".to_string(),
            manifest_sha256: None,
            evidence_uri: None,
            artifact_sha256: None,
            exclusions: Vec::new(),
            author_ids: Vec::new(),
        });
        b.subgates
            .push(make_subgate(SubgateId::Row2GrammarN5, 10, 10));
        b.subgates
            .push(make_subgate(SubgateId::Row4Lifecycle, 5, 5));
        // 4.0 * 23 / 80 = 1.15 exact (catches IEEE 754 `1.15 * 100.0 = 114.99999999999999`).
        b.subgates
            .push(make_subgate(SubgateId::Row6ImeGolden, 80, 23));
        b.subgates
            .push(make_subgate(SubgateId::Row7PrivilegedPlayGrammar, 4, 4));
        // `row10_build_pure_rust` is all-or-nothing -> 1/2 earns 0.00.
        b.subgates
            .push(make_subgate(SubgateId::Row10BuildPureRust, 2, 1));
        // `row10_storage_idempotency` is proportional -> 1/2 earns 0.75.
        b.subgates
            .push(make_subgate(SubgateId::Row10StorageIdempotency, 2, 1));

        let snap =
            evaluate_evidence_bundles(&target, &[wrap_bundle("b.json", b)], &[], no_artifacts)
                .unwrap();
        assert_eq!(snap.rows[0].earned_points, 4.62);
        assert_eq!(snap.rows[1].status, RowStatus::Unmeasured);
        assert_eq!(snap.rows[1].earned_points, 0.0);
        assert_eq!(snap.rows[3].status, RowStatus::Measured);
        assert_eq!(snap.rows[3].earned_points, 3.0);
        assert_eq!(snap.rows[5].earned_points, 1.15);
        assert_eq!(snap.rows[6].status, RowStatus::Unmeasured);
        assert_eq!(snap.rows[6].earned_points, 0.0);
        assert_eq!(snap.rows[9].earned_points, 0.75);
        // 4.62 + 3.00 + 1.15 + 0.75 = 9.52
        assert_eq!(snap.raw_total, 9.52);
        assert_eq!(snap.effective_total, 9.52);
        assert_eq!(snap.letter_grade, LetterGrade::F);
    }

    #[test]
    fn ratified_exact_100_reaches_a_plus_and_missing_human_study_caps_at_89() {
        let target = AuditTarget {
            captured_at: "2026-12-27T06:00:00Z".to_string(),
            git_commit: "e419d77".to_string(),
            content_edition: EditionId::new("v1.0.0").unwrap(),
            edition_digest: Some(ContentDigest::new("sha256:abc").unwrap()),
            corpus_snapshot_digest: Some(ContentDigest::new("sha256:def").unwrap()),
        };
        let mut b = empty_bundle(&target);
        b.row1 = Some(Row1DispositionEvidence {
            denominator: Some(1374),
            audited_dispositions: 1374,
            strict_imported_complete: 1300,
            required_import_total: 1300,
            quarantined: 0,
            excluded_approved: 74,
            split_sources_complete: 5,
            split_sources_total: 5,
            manifest_ref: "manifests/row1.json".to_string(),
            manifest_sha256: None,
            evidence_uri: None,
            artifact_sha256: None,
            exclusions: Vec::new(),
            author_ids: Vec::new(),
        });
        for spec in ALL_SUBGATE_SPECS {
            b.subgates.push(make_subgate(spec.id, 1, 1));
        }

        let full = evaluate_evidence_bundles(
            &target,
            &[wrap_bundle("full.json", b.clone())],
            &[],
            no_artifacts,
        )
        .unwrap();
        assert_eq!(full.raw_total, 100.0);
        assert_eq!(full.effective_total, 100.0);
        assert!(full.active_caps.is_empty());
        assert_eq!(full.letter_grade, LetterGrade::APlus);
        assert!(!full
            .principal_decisions_open
            .iter()
            .any(|d| d == "ratify_all_level_edition_boundary"));

        // Drop human efficacy subgate -> raw 92.00, auto-capped at 89.00 (B).
        b.subgates
            .retain(|s| s.subgate_id != SubgateId::Row8HumanEfficacy);
        let capped = evaluate_evidence_bundles(
            &target,
            &[wrap_bundle("no-human.json", b.clone())],
            &[],
            no_artifacts,
        )
        .unwrap();
        assert_eq!(capped.raw_total, 92.0);
        assert_eq!(capped.effective_total, 89.0);
        assert_eq!(capped.letter_grade, LetterGrade::B);
        assert_eq!(
            capped.lowest_active_cap().unwrap().reason,
            "absent_real_human_efficacy_evidence"
        );

        // Add critical hard cap -> effective 59.00 (F).
        b.hard_caps.push(HardCapSignal {
            kind: HardCapKind::AnswerOrHoldoutLeak,
            detail: Some("prompt leaked".to_string()),
            evidence_uri: None,
        });
        let crit =
            evaluate_evidence_bundles(&target, &[wrap_bundle("crit.json", b)], &[], no_artifacts)
                .unwrap();
        assert_eq!(crit.raw_total, 92.0);
        assert_eq!(crit.effective_total, 59.0);
        assert_eq!(crit.letter_grade, LetterGrade::F);
    }

    #[test]
    fn row1_rejects_incomplete_splits_and_shrunk_required_denominator() {
        let target = base_target();
        let mut b = empty_bundle(&target);
        // 10 required, 3 splits, only 1 split complete -> max 8 completable; 9 must fail.
        b.row1 = Some(Row1DispositionEvidence {
            denominator: Some(1374),
            audited_dispositions: 10,
            strict_imported_complete: 9,
            required_import_total: 10,
            quarantined: 0,
            excluded_approved: 0,
            split_sources_complete: 1,
            split_sources_total: 3,
            manifest_ref: "m.json".to_string(),
            manifest_sha256: None,
            evidence_uri: None,
            artifact_sha256: None,
            exclusions: Vec::new(),
            author_ids: Vec::new(),
        });
        let snap =
            evaluate_evidence_bundles(&target, &[wrap_bundle("b.json", b)], &[], no_artifacts)
                .unwrap();
        assert_eq!(snap.rows[0].earned_points, 0.0);
        assert!(snap.rows[0]
            .failed_checks
            .iter()
            .any(|c| c.contains("row1_strict_imported_counts_incomplete_splits")));
    }

    #[test]
    fn subgate_weight_tampering_is_rejected() {
        let target = base_target();
        let mut b = empty_bundle(&target);
        let mut sg = make_subgate(SubgateId::Row4Lifecycle, 2, 2);
        sg.subgate_weight = Some(10.0);
        b.subgates.push(sg);
        let snap =
            evaluate_evidence_bundles(&target, &[wrap_bundle("b.json", b)], &[], no_artifacts)
                .unwrap();
        assert_eq!(snap.rows[3].earned_points, 0.0);
        assert!(snap.rows[3]
            .failed_checks
            .iter()
            .any(|c| c.contains("subgate_weight_mismatch")));
    }

    fn valid_personal_use_claim(card_id: &str, card_ref: &str) -> DataSourceAuditClaim {
        DataSourceAuditClaim {
            card_id: card_id.to_string(),
            data_card_ref: card_ref.to_string(),
            data_card_uri: Some(card_ref.to_string()),
            data_card_sha256: Some("a".repeat(64)),
            catalog_ref: Some(LICENSING_CATALOG_REF.to_string()),
            catalog_uri: Some(LICENSING_CATALOG_REF.to_string()),
            catalog_sha256: Some("b".repeat(64)),
            license: "Proprietary-NINJAL-Research-Education".to_string(),
            distribution_mode: DataRightsMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: DataClearanceStatus::Cleared,
            source_sha256: Some("c".repeat(64)),
        }
    }

    #[test]
    fn personal_use_cataloged_sources_pass_without_cap_59_when_catalog_and_hashes_verify() {
        let target = AuditTarget {
            captured_at: "2026-12-27T20:30:00Z".to_string(),
            git_commit: "e2a98f8".to_string(),
            content_edition: EditionId::new("v1.0.0").unwrap(),
            edition_digest: Some(ContentDigest::new("sha256:ed1").unwrap()),
            corpus_snapshot_digest: Some(ContentDigest::new("sha256:corp1").unwrap()),
        };
        let mut b = empty_bundle(&target);
        b.row1 = Some(Row1DispositionEvidence {
            denominator: Some(1374),
            audited_dispositions: 1374,
            strict_imported_complete: 1374,
            required_import_total: 1374,
            quarantined: 0,
            excluded_approved: 0,
            split_sources_complete: 0,
            split_sources_total: 0,
            manifest_ref: "row1.json".to_string(),
            manifest_sha256: None,
            evidence_uri: None,
            artifact_sha256: None,
            exclusions: Vec::new(),
            author_ids: Vec::new(),
        });
        for spec in ALL_SUBGATE_SPECS {
            b.subgates.push(make_subgate(spec.id, 1, 1));
        }

        let claims = vec![
            valid_personal_use_claim("edrdg-jmdict", "docs/data-cards/jmdict-edrdg.md"),
            valid_personal_use_claim("ninjal-cejc", "docs/data-cards/cejc.md"),
            valid_personal_use_claim("ninjal-bccwj", "docs/data-cards/bccwj.md"),
            valid_personal_use_claim("ninjal-unidic", "docs/data-cards/unidic.md"),
            valid_personal_use_claim("worksapp-sudachidict", "docs/data-cards/sudachidict.md"),
        ];

        let (snap, rights) = evaluate_evidence_bundles_with_data_rights(
            &target,
            &[wrap_bundle("full.json", b)],
            &claims,
            &[],
            |_src, uri| {
                if uri == LICENSING_CATALOG_REF {
                    Ok("b".repeat(64))
                } else {
                    Ok("a".repeat(64))
                }
            },
        )
        .unwrap();

        assert!(
            rights.compliant,
            "failed_checks: {:?}",
            rights.failed_checks
        );
        assert_eq!(rights.personal_use_cataloged_count, 5);
        assert!(rights.active_caps.is_empty());
        assert_eq!(snap.effective_total, 100.0);
        assert_eq!(snap.letter_grade, LetterGrade::APlus);
    }

    #[test]
    fn uncataloged_rejected_or_tampered_sources_and_private_redb_fire_cap_59() {
        let target = AuditTarget {
            captured_at: "2026-12-27T20:30:00Z".to_string(),
            git_commit: "e2a98f8".to_string(),
            content_edition: EditionId::new("v1.0.0").unwrap(),
            edition_digest: Some(ContentDigest::new("sha256:ed1").unwrap()),
            corpus_snapshot_digest: Some(ContentDigest::new("sha256:corp1").unwrap()),
        };
        let mut b = empty_bundle(&target);
        b.row1 = Some(Row1DispositionEvidence {
            denominator: Some(1374),
            audited_dispositions: 1374,
            strict_imported_complete: 1374,
            required_import_total: 1374,
            quarantined: 0,
            excluded_approved: 0,
            split_sources_complete: 0,
            split_sources_total: 0,
            manifest_ref: "row1.json".to_string(),
            manifest_sha256: None,
            evidence_uri: None,
            artifact_sha256: None,
            exclusions: Vec::new(),
            author_ids: Vec::new(),
        });
        for spec in ALL_SUBGATE_SPECS {
            b.subgates.push(make_subgate(spec.id, 1, 1));
        }

        // 1. Uncataloged third-party dictionary fires cap 59.
        let uncataloged = valid_personal_use_claim("scraped-blog-dict", "docs/data-cards/blog.md");
        let (snap_uncat, rights_uncat) = evaluate_evidence_bundles_with_data_rights(
            &target,
            &[wrap_bundle("full.json", b.clone())],
            &[uncataloged],
            &[],
            |_src, uri| {
                if uri == LICENSING_CATALOG_REF {
                    Ok("b".repeat(64))
                } else {
                    Ok("a".repeat(64))
                }
            },
        )
        .unwrap();
        assert!(!rights_uncat.compliant);
        assert!(rights_uncat
            .failed_checks
            .iter()
            .any(|c| c.contains("uncataloged_personal_use_source")));
        assert_eq!(snap_uncat.effective_total, 59.0);
        assert_eq!(snap_uncat.letter_grade, LetterGrade::F);
        assert!(snap_uncat
            .active_caps
            .iter()
            .any(|c| c.cap == 59 && c.reason == "unlicensed_content_in_repo"));

        // 2. Rejected Tatoeba/Tanaka source fires cap 59 even under PersonalUseCataloged.
        let tatoeba = valid_personal_use_claim(
            "tatoeba-tanaka-rejected",
            "docs/data-cards/tatoeba-tanaka-rejected.md",
        );
        let rights_tat = evaluate_data_source_claims(&[tatoeba], |_src, uri| {
            if uri == LICENSING_CATALOG_REF {
                Ok("b".repeat(64))
            } else {
                Ok("a".repeat(64))
            }
        });
        assert!(!rights_tat.compliant);
        assert!(rights_tat
            .failed_checks
            .iter()
            .any(|c| c.contains("rejected_third_party_source_prohibited")));
        assert!(rights_tat
            .active_caps
            .iter()
            .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

        // 3. Tampered data-card SHA-256 on a cataloged source fires cap 59.
        let cejc = valid_personal_use_claim("ninjal-cejc", "docs/data-cards/cejc.md");
        let rights_tampered =
            evaluate_data_source_claims(std::slice::from_ref(&cejc), |_src, uri| {
                if uri == LICENSING_CATALOG_REF {
                    Ok("b".repeat(64))
                } else {
                    Ok("f".repeat(64))
                }
            });
        assert!(!rights_tampered.compliant);
        assert!(rights_tampered
            .failed_checks
            .iter()
            .any(|c| c.contains("sha256_mismatch")));
        assert!(rights_tampered
            .active_caps
            .iter()
            .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

        // 4. Missing catalog_ref or missing source_sha256 fires cap 59.
        let mut missing_meta = cejc.clone();
        missing_meta.catalog_ref = None;
        missing_meta.catalog_sha256 = None;
        missing_meta.source_sha256 = None;
        let rights_missing =
            evaluate_data_source_claims(&[missing_meta], |_src, _| Ok("a".repeat(64)));
        assert!(!rights_missing.compliant);
        assert!(rights_missing
            .failed_checks
            .iter()
            .any(|c| c.contains("missing_or_invalid_catalog_ref")));
        assert!(rights_missing
            .failed_checks
            .iter()
            .any(|c| c.contains("missing_source_sha256")));
        assert!(rights_missing
            .active_caps
            .iter()
            .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

        // 5. PrivateLearnerStateInGit stays strictly cap 59 even when data sources are compliant.
        let mut b_redb = b;
        b_redb.hard_caps.push(HardCapSignal {
            kind: HardCapKind::PrivateLearnerStateInGit,
            detail: Some("tracked learner.redb".to_string()),
            evidence_uri: None,
        });
        let (snap_redb, rights_ok) = evaluate_evidence_bundles_with_data_rights(
            &target,
            &[wrap_bundle("redb.json", b_redb)],
            &[cejc],
            &[],
            |_src, uri| {
                if uri == LICENSING_CATALOG_REF {
                    Ok("b".repeat(64))
                } else {
                    Ok("a".repeat(64))
                }
            },
        )
        .unwrap();
        assert!(rights_ok.compliant);
        assert_eq!(snap_redb.effective_total, 59.0);
        assert_eq!(snap_redb.letter_grade, LetterGrade::F);
        assert!(snap_redb
            .active_caps
            .iter()
            .any(|c| c.cap == 59 && c.reason == "private_learner_state_in_git"));
    }
}
