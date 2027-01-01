#![forbid(unsafe_code)]

//! `kg-sim`: Virtual-clock self-play harness for Kotogram.
//!
//! Governance & epistemic notice:
//! - Supports both `MockBackend` (`symbolic_fixture`, `rubric_points = 0`) and
//!   `RealPreviewBackend` (`kotogram-dev-preview/v1`, `rubric_points = 0`) driven
//!   through the real `kg-input` -> `kg-grade` -> `kg-schedule` -> `kg-store` stack.
//! - **Privileged Coverage Harness** proves reachability / no-deadlock from zero, NOT human learning.
//! - **Blind Imperfect Learner** sees ONLY delivered prompt/feedback through `SimBackend`
//!   (compile-time enforced barrier: no `PrivilegedOracle` bound).
//! - `SimBackend::advance_clock` is a server-side test/sim-mode hook only; production `kg-rpc`
//!   MUST own its clock and never accept client timestamps.

pub mod blind_learner;
pub mod blind_preview;
pub mod clock;
pub mod core_rpc_backend;
pub mod corpus_backend;
pub mod driver;
pub mod fixtures;
pub mod json;
pub mod mock_backend;
pub mod privileged;
pub mod protocol;
pub mod real_preview;
pub mod rng;
pub mod romaji;
pub mod telemetry;

pub use blind_learner::{run_blind_learner, BlindLearnerParams, BlindRunOutcome};
pub use blind_preview::run_blind_preview_learner;
pub use clock::{plan_sessions, AttendanceRegime, StudySessionPlan, VirtualClock};
pub use core_rpc_backend::{
    default_core_rpc_jobs, run_core_rpc_suite, run_core_rpc_suite_loaded,
    run_core_rpc_suite_loaded_with_jobs, run_core_rpc_suite_with_jobs, run_stdio_roundtrip_check,
    CoreRpcRunReport, CoreRpcSimBackend, CoreRpcSimConfig, CoreRpcStdioReport, CoreRpcSuiteReport,
    CoreRpcSuiteSummary, TailStarvationMetrics, CORE_RPC_EPISTEMIC_DISCLAIMER,
};
pub use corpus_backend::{CorpusSimBackend, CorpusSimConfig};
pub use driver::{run_forced_deadlock_repro, run_multi_seed_suite, DEFAULT_SEEDS};
pub use fixtures::SymbolFixture;
pub use json::JsonValue;
pub use mock_backend::MockBackend;
pub use privileged::{run_privileged_coverage, PrivilegedConfig};
pub use protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, CommandRecord, EvidenceKind,
    FeedbackKind, LpId, LpKind, OracleSnapshot, OracleStageSnapshot, PreviewDealMode,
    PreviewFeedbackSurface, PreviewPromptSurface, PrivilegedOracle, ProfileSummaryView, RequestId,
    RequestIdGen, RpcError, SessionNextResult, SessionRev, SimBackend, SimMode, SlotCue,
    StageCounts,
};
pub use real_preview::{
    run_real_preview_suite, run_real_preview_suite_loaded, PreviewRunReport, PreviewSuiteReport,
    PreviewSuiteSummary, RealPreviewBackend, RealPreviewConfig, RealPreviewMetrics,
    PREVIEW_EPISTEMIC_DISCLAIMER,
};
pub use rng::DetRng;
pub use romaji::{feed_keystroke_stream, kana_to_romaji, KeystrokeResult};
pub use telemetry::{
    BlindBehaviorCounters, DeadlockReproducer, MultiRunReport, RunTelemetry, EPISTEMIC_DISCLAIMER,
};
