//! Pure deterministic core reducer for Kotogram (`kg`).
//!
//! Invariants:
//! - Zero wall-clock reads (all timestamps arrive via `ClockTick`).
//! - Zero OS entropy (all choices derive deterministically from `Seed` and state).
//! - Zero `HashMap`/`HashSet` iteration nondeterminism (`BTreeMap`/`BTreeSet` only).
//! - Zero hidden answer tokens leaked into `View` before slot completion.
//! - Built-in smoke fixtures are strictly `FixtureKind::SymbolicFixture` (0 rubric points)
//!   and contain zero learner-facing Japanese prose.

#![forbid(unsafe_code)]

pub mod catalog;
pub mod engine;
pub mod state;
pub mod vocab;

pub use catalog::{symbolic_smoke_catalog, PromptCatalog, PromptSpec, SlotSpec, SlotVariant};
pub use engine::{
    active_grade_session, project_view_with_catalogs, project_view_with_lattices, reduce,
    reduce_with_catalogs, reduce_with_lattices, CoreEngine, ReduceError,
};
pub use state::{
    apply_event, apply_events, profile_summary, project_view, project_view_with_vocab,
    ActiveAttemptState, ActiveVocabAttemptState, SessionState,
};
pub use vocab::{
    grade_vocab_input, normalize_vocab_surface, symbolic_vocab_catalog, VocabCatalog,
    VocabConfusable, VocabGradeOutcome, VocabItemSpec,
};
