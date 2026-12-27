use fsrs::{MemoryState, ModelVersion};
use serde::{Deserialize, Serialize};

use crate::ScheduleError;

/// Number of seconds in a canonical 24-hour scheduling day.
pub const SECONDS_PER_DAY: f64 = 86_400.0;

/// Minimum same-day cooldown before re-probing the same LP (`120 s [prov]`).
///
/// Applied at the scheduling layer so exact sub-day FSRS intervals (such as
/// FSRS-7's `3.31 s` initial `Again`) remain intact for replay without causing
/// back-to-back cram loops.
pub const DEFAULT_T_MIN_SAME_DAY_SECS: i64 = 120;

/// Injected logical UTC clock timestamp in whole **seconds** since the Unix epoch.
///
/// Matches `docs/spec/srs-scheduler.md` §1.4. Note that `kg-contracts::ClockTick`
/// currently stores milliseconds (`i64`); callers bridging from `kg-contracts`
/// must convert explicitly (for example via [`ClockTick::from_millis_floor`]).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ClockTick(i64);

impl ClockTick {
    /// Construct a clock tick from UTC epoch seconds.
    pub const fn from_secs(secs: i64) -> Self {
        Self(secs)
    }

    /// Convert a UTC epoch millisecond timestamp by flooring toward negative infinity.
    pub const fn from_millis_floor(millis: i64) -> Self {
        Self(millis.div_euclid(1_000))
    }

    /// Return the UTC epoch timestamp in whole seconds.
    pub const fn as_secs(self) -> i64 {
        self.0
    }

    /// Convert to UTC epoch milliseconds using saturating arithmetic.
    pub const fn as_millis_saturating(self) -> i64 {
        self.0.saturating_mul(1_000)
    }

    /// Convert explicitly from a millisecond-resolution [`kg_contracts::ClockTick`]
    /// by flooring toward negative infinity.
    pub const fn from_contract(tick: kg_contracts::ClockTick) -> Self {
        Self::from_millis_floor(tick.0)
    }

    /// Convert to a millisecond-resolution [`kg_contracts::ClockTick`] with
    /// saturating arithmetic.
    pub const fn to_contract(self) -> kg_contracts::ClockTick {
        kg_contracts::ClockTick(self.as_millis_saturating())
    }

    /// Add `delta_secs` seconds with saturating arithmetic.
    pub const fn add_secs(self, delta_secs: i64) -> Self {
        Self(self.0.saturating_add(delta_secs))
    }

    /// Non-negative elapsed seconds since `earlier` (`0` if `self <= earlier`).
    pub fn elapsed_secs_since(self, earlier: Self) -> i64 {
        self.0.saturating_sub(earlier.0).max(0)
    }

    /// Non-negative fractional elapsed days since `earlier`.
    ///
    /// Uses `f64` division before narrowing to `f32` per `srs-scheduler.md` §1.4:
    /// `((now_sec - last_review_sec).max(0) as f64 / 86_400.0) as f32`.
    pub fn elapsed_days_since(self, earlier: Self) -> f32 {
        (self.elapsed_secs_since(earlier) as f64 / SECONDS_PER_DAY) as f32
    }
}

impl From<kg_contracts::ClockTick> for ClockTick {
    fn from(tick: kg_contracts::ClockTick) -> Self {
        Self::from_contract(tick)
    }
}

impl From<ClockTick> for kg_contracts::ClockTick {
    fn from(tick: ClockTick) -> Self {
        tick.to_contract()
    }
}

/// Identifies one of the three benchmark scheduler arms (`srs-scheduler.md` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmId {
    ControlExpanding,
    Fsrs6,
    Fsrs7,
}

/// FSRS 4-point review rating.
///
/// Evidence ingestion maps only [`Rating::Good`] (`3`) and [`Rating::Again`] (`1`);
/// `Hard` and `Easy` are retained for direct FSRS reference-vector parity and
/// future gated offline ablations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rating {
    Again = 1,
    Hard = 2,
    Good = 3,
    Easy = 4,
}

impl Rating {
    /// Numeric FSRS rating (`1..=4`).
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Canonical 6-kind per-LP evidence classification (`srs-scheduler.md` §3.1).
///
/// Losslessly bijective and wire-compatible (`snake_case`) with
/// [`kg_contracts::EvidenceKind`]. Both enforce `srs-scheduler.md` §3.1 where
/// only `UnaidedCorrect` and `UnaidedError` mutate SRS memory state.
///
/// Retained as a distinct local type rather than a bare `pub use` solely to
/// preserve inherent `to_rating`/`updates_memory` compatibility for existing
/// callers without altering `kg-contracts` or the frozen `acceptance.rs` suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    UnaidedCorrect,
    UnaidedError,
    AssistedOrHint,
    ExposedOnly,
    Unobserved,
    AbstainUnseenAlt,
}

impl EvidenceKind {
    /// All six canonical variants in specification order.
    pub const ALL: [Self; 6] = [
        Self::UnaidedCorrect,
        Self::UnaidedError,
        Self::AssistedOrHint,
        Self::ExposedOnly,
        Self::Unobserved,
        Self::AbstainUnseenAlt,
    ];

    /// Strict rating mapping: only `UnaidedCorrect` and `UnaidedError` update memory.
    pub const fn to_rating(self) -> Option<Rating> {
        match self {
            Self::UnaidedCorrect => Some(Rating::Good),
            Self::UnaidedError => Some(Rating::Again),
            Self::AssistedOrHint
            | Self::ExposedOnly
            | Self::Unobserved
            | Self::AbstainUnseenAlt => None,
        }
    }

    /// Whether this observation updates SRS memory state.
    pub const fn updates_memory(self) -> bool {
        self.to_rating().is_some()
    }

    /// Alias matching [`kg_contracts::EvidenceKind::updates_srs`].
    pub const fn updates_srs(self) -> bool {
        self.updates_memory()
    }

    /// Convert to the canonical shared [`kg_contracts::EvidenceKind`].
    pub const fn to_contract(self) -> kg_contracts::EvidenceKind {
        match self {
            Self::UnaidedCorrect => kg_contracts::EvidenceKind::UnaidedCorrect,
            Self::UnaidedError => kg_contracts::EvidenceKind::UnaidedError,
            Self::AssistedOrHint => kg_contracts::EvidenceKind::AssistedOrHint,
            Self::ExposedOnly => kg_contracts::EvidenceKind::ExposedOnly,
            Self::Unobserved => kg_contracts::EvidenceKind::Unobserved,
            Self::AbstainUnseenAlt => kg_contracts::EvidenceKind::AbstainUnseenAlt,
        }
    }

    /// Convert from the canonical shared [`kg_contracts::EvidenceKind`].
    pub const fn from_contract(kind: kg_contracts::EvidenceKind) -> Self {
        match kind {
            kg_contracts::EvidenceKind::UnaidedCorrect => Self::UnaidedCorrect,
            kg_contracts::EvidenceKind::UnaidedError => Self::UnaidedError,
            kg_contracts::EvidenceKind::AssistedOrHint => Self::AssistedOrHint,
            kg_contracts::EvidenceKind::ExposedOnly => Self::ExposedOnly,
            kg_contracts::EvidenceKind::Unobserved => Self::Unobserved,
            kg_contracts::EvidenceKind::AbstainUnseenAlt => Self::AbstainUnseenAlt,
        }
    }
}

impl From<kg_contracts::EvidenceKind> for EvidenceKind {
    fn from(kind: kg_contracts::EvidenceKind) -> Self {
        Self::from_contract(kind)
    }
}

impl From<EvidenceKind> for kg_contracts::EvidenceKind {
    fn from(kind: EvidenceKind) -> Self {
        kind.to_contract()
    }
}

impl PartialEq<kg_contracts::EvidenceKind> for EvidenceKind {
    fn eq(&self, other: &kg_contracts::EvidenceKind) -> bool {
        self.to_contract() == *other
    }
}

impl PartialEq<EvidenceKind> for kg_contracts::EvidenceKind {
    fn eq(&self, other: &EvidenceKind) -> bool {
        *self == other.to_contract()
    }
}

/// Single evidence observation keyed for deduplication by `(opportunity_id, lp_id)`.
///
/// `opportunity_id` corresponds to `prompt_instance_id` in `srs-scheduler.md` §3.1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceEvent {
    pub opportunity_id: String,
    pub lp_id: String,
    pub kind: EvidenceKind,
    pub tick: ClockTick,
}

impl EvidenceEvent {
    /// Construct from a shared [`kg_contracts::EvidenceRecord`] and `opportunity_id`.
    ///
    /// Floors `record.tick_ms` toward negative infinity to match second-resolution
    /// scheduling timestamps (`srs-scheduler.md` §1.4).
    pub fn from_contract_record(
        opportunity_id: impl Into<String>,
        record: &kg_contracts::EvidenceRecord,
    ) -> Self {
        Self {
            opportunity_id: opportunity_id.into(),
            lp_id: record.lp_id.as_str().to_owned(),
            kind: record.kind.into(),
            tick: ClockTick::from_millis_floor(record.tick_ms),
        }
    }

    /// Convert into a validated shared [`kg_contracts::EvidenceRecord`] without a slot ID.
    pub fn to_contract_record(
        &self,
    ) -> Result<kg_contracts::EvidenceRecord, kg_contracts::ContractError> {
        self.to_contract_record_with_slot(None)
    }

    /// Convert into a validated shared [`kg_contracts::EvidenceRecord`] with an optional slot ID.
    pub fn to_contract_record_with_slot(
        &self,
        slot_id: Option<String>,
    ) -> Result<kg_contracts::EvidenceRecord, kg_contracts::ContractError> {
        Ok(kg_contracts::EvidenceRecord {
            lp_id: kg_contracts::LpId::new(self.lp_id.clone())?,
            kind: self.kind.into(),
            slot_id,
            tick_ms: self.tick.as_millis_saturating(),
        })
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct RawMemoryStateDto {
    version: u8,
    stability: f32,
    difficulty: f32,
    stability_fast: f32,
}

/// Owned, validated, `Serialize + Deserialize` DTO wrapping `fsrs::MemoryState`.
///
/// `fsrs::MemoryState` in `fsrs 7.0.0` derives `Serialize` only, and upstream
/// `validate_state` only checks `stability_fast.is_finite()` for FSRS-7. This DTO
/// rejects non-finite or non-positive stability fields for both v6 and v7,
/// including JSON numbers like `1e40` that overflow `f32` to infinity on decode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawMemoryStateDto")]
pub struct MemoryStateDto {
    version: u8,
    stability: f32,
    difficulty: f32,
    stability_fast: f32,
}

impl TryFrom<RawMemoryStateDto> for MemoryStateDto {
    type Error = ScheduleError;

    fn try_from(raw: RawMemoryStateDto) -> Result<Self, Self::Error> {
        Self::new(
            raw.version,
            raw.stability,
            raw.difficulty,
            raw.stability_fast,
        )
    }
}

impl MemoryStateDto {
    /// Construct and validate a persisted FSRS memory state DTO.
    pub fn new(
        version: u8,
        stability: f32,
        difficulty: f32,
        stability_fast: f32,
    ) -> Result<Self, ScheduleError> {
        let dto = Self {
            version,
            stability,
            difficulty,
            stability_fast,
        };
        dto.validate()?;
        Ok(dto)
    }

    /// Wrap an upstream `fsrs::MemoryState` tagged with its model version.
    pub fn from_memory_state(
        version: ModelVersion,
        state: MemoryState,
    ) -> Result<Self, ScheduleError> {
        Self::new(
            version_to_u8(version),
            state.stability,
            state.difficulty,
            state.stability_fast,
        )
    }

    /// Validate version tag, finiteness, positivity, and FSRS difficulty bounds.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        if !matches!(self.version, 6 | 7) {
            return Err(ScheduleError::InvalidMemoryState {
                reason: format!("unsupported FSRS version {}, expected 6 or 7", self.version),
            });
        }
        if !self.stability.is_finite() || self.stability <= 0.0 {
            return Err(ScheduleError::InvalidMemoryState {
                reason: format!("stability must be finite and > 0, got {}", self.stability),
            });
        }
        if !self.difficulty.is_finite() || !(1.0..=10.0).contains(&self.difficulty) {
            return Err(ScheduleError::InvalidMemoryState {
                reason: format!(
                    "difficulty must be finite and in [1, 10], got {}",
                    self.difficulty
                ),
            });
        }
        if !self.stability_fast.is_finite() || self.stability_fast <= 0.0 {
            return Err(ScheduleError::InvalidMemoryState {
                reason: format!(
                    "stability_fast must be finite and > 0, got {}",
                    self.stability_fast
                ),
            });
        }
        Ok(())
    }

    /// Convert back to `fsrs::MemoryState`, enforcing `expected_version`.
    pub fn to_memory_state(
        &self,
        expected_version: ModelVersion,
    ) -> Result<MemoryState, ScheduleError> {
        let expected = version_to_u8(expected_version);
        if self.version != expected {
            return Err(ScheduleError::VersionMismatch {
                expected,
                actual: self.version,
            });
        }
        self.validate()?;
        Ok(MemoryState {
            stability: self.stability,
            difficulty: self.difficulty,
            stability_fast: self.stability_fast,
        })
    }

    pub const fn version(&self) -> u8 {
        self.version
    }

    /// Raw model slow stability (`S`). In FSRS-7 this is **not** equal to `s90`.
    pub const fn raw_stability(&self) -> f32 {
        self.stability
    }

    pub const fn difficulty(&self) -> f32 {
        self.difficulty
    }

    /// Fast stability trace (`Sf`). Equals `raw_stability()` in FSRS-6.
    pub const fn stability_fast(&self) -> f32 {
        self.stability_fast
    }
}

pub(crate) const fn version_to_u8(version: ModelVersion) -> u8 {
    match version {
        ModelVersion::Fsrs6 => 6,
        ModelVersion::Fsrs7 => 7,
    }
}

/// Persisted state for [`crate::ControlExpanding`] (Leitner-style box index `0..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpandingState {
    pub box_index: u8,
    pub last_was_lapse: bool,
}

/// Tagged persisted memory state across all scheduler arms.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SchedulerState {
    ControlExpanding(ExpandingState),
    Fsrs(MemoryStateDto),
}

impl SchedulerState {
    pub fn as_fsrs(&self) -> Result<&MemoryStateDto, ScheduleError> {
        match self {
            Self::Fsrs(dto) => Ok(dto),
            Self::ControlExpanding(_) => Err(ScheduleError::StateKindMismatch {
                expected: "fsrs",
                actual: "control_expanding",
            }),
        }
    }

    pub fn as_expanding(&self) -> Result<ExpandingState, ScheduleError> {
        match self {
            Self::ControlExpanding(state) => Ok(*state),
            Self::Fsrs(_) => Err(ScheduleError::StateKindMismatch {
                expected: "control_expanding",
                actual: "fsrs",
            }),
        }
    }
}

/// Result of advancing a scheduler state on one observation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScheduleOutcome {
    pub arm: ArmId,
    pub state: SchedulerState,
    /// Exact unrounded model interval in fractional days.
    pub interval_days: f32,
    /// Interval in days until retrievability hits `0.90` (`s90`), computed via
    /// `FSRS::s90` for FSRS arms (never read from raw `state.stability`).
    pub s90_days: f32,
    /// Exact due timestamp `now + round(interval_days * 86_400)`.
    pub raw_due_at: ClockTick,
    /// Earliest timestamp the LP may be re-probed after enforcing `t_min_same_day`.
    pub next_eligible_at: ClockTick,
    /// Whether `t_min_same_day` (or the control lapse floor) delayed `raw_due_at`.
    pub cooldown_applied: bool,
}

/// Macro-kind partition for tail fairness (`srs-scheduler.md` §6.1).
///
/// `Grammar` covers `grammar | morphology_rule | lexical_exception | register_choice | discourse`.
/// `Vocabulary` covers `lexeme_sense | collocation | orthography`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpMacroKind {
    Grammar,
    Vocabulary,
}

impl LpMacroKind {
    pub const fn opposite(self) -> Self {
        match self {
            Self::Grammar => Self::Vocabulary,
            Self::Vocabulary => Self::Grammar,
        }
    }

    /// Map a fine-grained [`kg_contracts::LpKind`] to its fairness macro-kind
    /// partition (`srs-scheduler.md` §6.1).
    pub const fn from_lp_kind(kind: kg_contracts::LpKind) -> Self {
        match kind {
            kg_contracts::LpKind::Grammar
            | kg_contracts::LpKind::MorphologyRule
            | kg_contracts::LpKind::LexicalException
            | kg_contracts::LpKind::RegisterChoice
            | kg_contracts::LpKind::Discourse => Self::Grammar,
            kg_contracts::LpKind::LexemeSense
            | kg_contracts::LpKind::Collocation
            | kg_contracts::LpKind::Orthography => Self::Vocabulary,
        }
    }
}

impl From<kg_contracts::LpKind> for LpMacroKind {
    fn from(kind: kg_contracts::LpKind) -> Self {
        Self::from_lp_kind(kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_tick_conversions_and_non_negative_elapsed() {
        assert_eq!(ClockTick::from_millis_floor(1_999).as_secs(), 1);
        assert_eq!(ClockTick::from_millis_floor(-1).as_secs(), -1);
        assert_eq!(ClockTick::from_millis_floor(-1_000).as_secs(), -1);

        let t0 = ClockTick::from_secs(10_000);
        let earlier = ClockTick::from_secs(9_000);
        assert_eq!(earlier.elapsed_secs_since(t0), 0);
        assert_eq!(earlier.elapsed_days_since(t0), 0.0);

        let half_day = t0.add_secs(43_200);
        assert_eq!(half_day.elapsed_secs_since(t0), 43_200);
        assert!((half_day.elapsed_days_since(t0) - 0.5).abs() < 1e-7);
    }

    #[test]
    fn evidence_kind_rating_mapping_is_strictly_unaided() {
        let mut updating = Vec::new();
        for kind in EvidenceKind::ALL {
            if kind.updates_memory() {
                updating.push(kind);
            }
        }
        assert_eq!(
            updating,
            vec![EvidenceKind::UnaidedCorrect, EvidenceKind::UnaidedError]
        );
        assert_eq!(EvidenceKind::UnaidedCorrect.to_rating(), Some(Rating::Good));
        assert_eq!(EvidenceKind::UnaidedError.to_rating(), Some(Rating::Again));
        assert_eq!(Rating::Again.as_u32(), 1);
        assert_eq!(Rating::Hard.as_u32(), 2);
        assert_eq!(Rating::Good.as_u32(), 3);
        assert_eq!(Rating::Easy.as_u32(), 4);
    }
}
