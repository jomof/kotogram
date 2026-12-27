//! Typed Learning Point (LP) graph schema, two-phase AND/OR monotone fixed-point
//! teachability solver, witness verifier, and static bounded-frontier starvation
//! analyzer for Kotogram.
//!
//! See `docs/spec/lp-schema.md` for the full schema contract and mathematical
//! definitions, and `docs/spec/morphology-grid.md` for canonical morphology cell IDs.

#![forbid(unsafe_code)]

pub mod audit;
pub mod draft_cycles;
pub mod schema;
pub mod solver;
pub mod starvation;

pub use audit::{
    AuditConfig, GRAPH_AUDIT_SCHEMA_VERSION, GraphAuditError, GraphAuditReport,
    WitnessVerificationStatus, audit_graph, audit_graph_file, audit_graph_json_str,
    emit_audit_report_json, emit_audit_report_json_from_file,
};
pub use draft_cycles::{DraftStructuralCycle, detect_draft_cycles};
pub use schema::{
    AddresseePoliteness, ApprovalStatus, AuthorModelFamily, Band, CONTRACT_SYMBOLIC_ID_PREFIX,
    CoPracticeLink, CoPracticeMode, ConfusableDirection, ConfusableLink, ConfusableRelation,
    ContrastAxis, DiscontinuousGroup, DomainSetting, EditionId, EvidenceKind, EvidenceRules,
    FixtureOrigin, FormalityMedium, IntroSpec, IntroStatus, JlptBand, Lineage, LineageOrigin,
    LineageStatus, LpDomain, LpGraph, LpId, LpKind, LpNode, MorphCellId, PrereqBundle,
    ProductionContrast, PromptId, PromptRecord, PromptRole, ReferentHonorification, Region,
    RegisterGating, RegisterProfile, RootKind, SCHEMA_VERSION, SYMBOLIC_ID_PREFIX, ScaffoldId,
    SoftSequenceHint, SourceProvenance, SpanKind, SpanRequirement, SpeakerStance, UtilityEstimate,
    UtilitySourceWeight,
};
pub use solver::{
    BandReachability, Blocker, CycleKind, GraduationMode, IntroBlockerReason, LineageBlockerReason,
    MissingRootReason, PromptBlockerReason, ReachabilitySummary, ScaffoldTrapReason, SolveConfig,
    SolveReport, TEACHABILITY_SCHEMA_VERSION, WitnessOrder, WitnessStep, solve_teachability,
    verify_witness,
};
pub use starvation::{
    StarvationConfig, StarvationReport, TailLagRecord, UtilityKey, simulate_frontier_starvation,
};
