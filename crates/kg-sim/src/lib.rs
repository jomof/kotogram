//! `kg-sim`: Virtual-clock self-play harness for Kotogram.
//!
//! Governance & epistemic notice:
//! - Standalone pure-Rust crate with zero external dependencies.
//! - Uses `symbolic_fixture` fixtures ONLY (`rubric_points = 0`; zero learner-facing prose).
//! - **Privileged Coverage Harness** proves reachability / no-deadlock from zero, NOT human learning.
//! - **Blind Imperfect Learner** sees ONLY delivered prompt/feedback through `SimBackend`
//!   (compile-time enforced barrier: no `PrivilegedOracle` bound).
//! - `SimBackend::advance_clock` is a server-side test/sim-mode hook only; production `kg-rpc`
//!   MUST own its clock and never accept client timestamps.

pub mod blind_learner;
pub mod clock;
pub mod driver;
pub mod fixtures;
pub mod json;
pub mod mock_backend;
pub mod privileged;
pub mod protocol;
pub mod rng;
pub mod telemetry;

pub use blind_learner::{run_blind_learner, BlindLearnerParams, BlindRunOutcome};
pub use clock::{plan_sessions, AttendanceRegime, StudySessionPlan, VirtualClock};
pub use driver::{run_forced_deadlock_repro, run_multi_seed_suite, DEFAULT_SEEDS};
pub use fixtures::SymbolFixture;
pub use json::JsonValue;
pub use mock_backend::MockBackend;
pub use privileged::{run_privileged_coverage, PrivilegedConfig};
pub use protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, CommandRecord, EvidenceKind,
    FeedbackKind, LpId, LpKind, OracleSnapshot, OracleStageSnapshot, PrivilegedOracle,
    ProfileSummaryView, RequestId, RequestIdGen, RpcError, SessionNextResult, SessionRev,
    SimBackend, SimMode, SlotCue, StageCounts,
};
pub use rng::DetRng;
pub use telemetry::{
    BlindBehaviorCounters, DeadlockReproducer, MultiRunReport, RunTelemetry, EPISTEMIC_DISCLAIMER,
};
