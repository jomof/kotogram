#![forbid(unsafe_code)]

//! Pure-Rust constrained realization lattice partial-credit grader.
//!
//! Shared between CLI and WebAssembly (WASM) environments with zero JavaScript,
//! filesystem, network, or wall-clock dependencies. All feedback is returned as
//! structured machine-readable codes (never authored learner-facing prose).

pub mod grader;
pub mod types;

#[cfg(any(feature = "wasm", target_arch = "wasm32"))]
pub mod wasm;

pub use grader::{
    normalize_surface, AdjudicationTicket, AuditEntry, FeedbackCode, FilledSlot, FluencyMetrics,
    GradeSession, LearnerView, SessionStatus, TurnOutcome, TurnResult,
};
pub use types::{
    is_bare_particle, EvidenceKind, LatticeValidationError, LpId, LpSpanBinding,
    OrderingConstraint, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SlotId, SlotSpec, BARE_PARTICLES,
};
