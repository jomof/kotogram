#![forbid(unsafe_code)]

//! Pure-Rust constrained realization lattice partial-credit grader.
//!
//! Shared between CLI and WebAssembly (WASM) environments with zero JavaScript,
//! filesystem, network, or wall-clock dependencies. All feedback is returned as
//! structured machine-readable codes (never authored learner-facing prose).

pub mod diff;
pub mod grader;
pub mod orthography;
pub mod types;
pub mod vocab;

#[cfg(any(feature = "wasm", target_arch = "wasm32"))]
pub mod wasm;

pub use diff::{
    collect_accepted_hiragana_paths, collect_accepted_hiragana_slot_paths,
    collect_accepted_hiragana_slot_paths_with_alts, diff_attempt_against_lattice,
    diff_attempt_against_lattice_with_alts, diff_attempt_against_paths,
    diff_attempt_against_slot_paths, normalize_attempt_with_lattice,
    normalize_attempt_with_lattice_and_alts, normalize_text_with_orthography_readings,
    to_hiragana, AttemptDiff, DiffOp,
};
pub use orthography::{canonicalize_orthography_chars, matches_vocab_surfaces};

pub use grader::{
    normalize_surface, AdjudicationTicket, AuditEntry, CreditTier, FeedbackCode, FilledSlot,
    FluencyMetrics, GradeSession, LearnerView, SessionStatus, TurnOutcome, TurnResult,
    ASSISTED_PARTIAL_CREDIT_BPS, FULL_ONE_SHOT_CREDIT_BPS, ITERATIVE_PARTIAL_CREDIT_BPS,
};
pub use types::{
    evidence_map_to_contract_records, is_bare_particle, ContractError, EvidenceKind,
    EvidenceRecord, FixtureKind, HostStemPartial, LatticeValidationError, LpId, LpSpanBinding,
    OrderingConstraint, Realization, RealizationId, RealizationLattice, Register,
    RegisterFormality, RegisterPolicy, SentenceAlternative, SlotId, SlotSpec, BARE_PARTICLES,
};
pub use vocab::{
    grade_vocab_input, normalize_vocab_surface, VocabConfusableRef, VocabGradeOutcome,
    VocabMatchSpec,
};
