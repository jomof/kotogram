use thiserror::Error;

/// Errors returned by `kg-schedule` constructors, validation, and scheduling calls.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ScheduleError {
    #[error("desired retention must be finite and in (0, 1), got {value}")]
    InvalidDesiredRetention { value: f32 },

    #[error("invalid FSRS parameters (len={len}): {reason}")]
    InvalidParameters { len: usize, reason: String },

    #[error("FSRS version mismatch: expected v{expected}, got v{actual}")]
    VersionMismatch { expected: u8, actual: u8 },

    #[error("invalid memory state: {reason}")]
    InvalidMemoryState { reason: String },

    #[error("scheduler state kind mismatch: expected {expected}, got {actual}")]
    StateKindMismatch {
        expected: &'static str,
        actual: &'static str,
    },

    #[error("invalid cooldown seconds: expected >= 0, got {seconds}")]
    InvalidCooldown { seconds: i64 },

    #[error("invalid scheduler configuration: {reason}")]
    InvalidConfig { reason: String },

    #[error("insufficient data: {reason}")]
    InsufficientData { reason: String },

    #[error("challenge reclassification rejected: {reason}")]
    InvalidReclassification { reason: String },

    #[error("contract validation error: {0}")]
    Contract(#[from] kg_contracts::ContractError),

    #[error("underlying fsrs engine error: {detail}")]
    FsrsEngine { detail: String },
}
