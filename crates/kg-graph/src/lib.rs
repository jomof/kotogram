//! Typed Learning Point (LP) graph schema, two-phase AND/OR monotone fixed-point
//! teachability solver, witness verifier, and static bounded-frontier starvation
//! analyzer for Kotogram.
//!
//! See `docs/spec/lp-schema.md` for the full schema contract and mathematical
//! definitions, and `docs/spec/morphology-grid.md` for canonical morphology cell IDs.

#![forbid(unsafe_code)]

pub mod schema;
pub mod solver;
pub mod starvation;

pub use schema::{
    AddresseePoliteness, ApprovalStatus, AuthorModelFamily, Band, CoPracticeLink, CoPracticeMode,
    ConfusableDirection, ConfusableLink, ConfusableRelation, ContrastAxis, DiscontinuousGroup,
    DomainSetting, EditionId, EvidenceKind, EvidenceRules, FixtureOrigin, FormalityMedium,
    IntroSpec, IntroStatus, Lineage, LineageOrigin, LineageStatus, LpDomain, LpGraph, LpId, LpKind,
    LpNode, MorphCellId, PrereqBundle, ProductionContrast, PromptId, PromptRecord, PromptRole,
    ReferentHonorification, Region, RegisterGating, RegisterProfile, RootKind, SCHEMA_VERSION,
    ScaffoldId, SoftSequenceHint, SourceProvenance, SpanKind, SpanRequirement, SpeakerStance,
    UtilityEstimate, UtilitySourceWeight,
};
pub use solver::{
    BandReachability, Blocker, CycleKind, GraduationMode, IntroBlockerReason, MissingRootReason,
    PromptBlockerReason, ReachabilitySummary, ScaffoldTrapReason, SolveConfig, SolveReport,
    TEACHABILITY_SCHEMA_VERSION, WitnessOrder, WitnessStep, solve_teachability, verify_witness,
};
pub use starvation::{
    StarvationConfig, StarvationReport, TailLagRecord, UtilityKey, simulate_frontier_starvation,
};
