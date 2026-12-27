#![forbid(unsafe_code)]

//! Kotogram sentence selection, strict relaxation, privacy-safe generation tickets,
//! immutable versioned corpus snapshots, mutable staging/promotion queue, and holdout wall.

pub mod bootstrap;
pub mod contracts;
pub mod error;
pub mod grammar_obligations;
pub mod obligations;
pub mod persistence;
pub mod selector;
pub mod snapshot;
pub mod staging;
pub mod ticket;
pub mod types;

pub use bootstrap::{
    BootstrapIngestReport, BootstrapTicketBatch, StarterPackReview, StarterPackTarget,
};
pub use error::CorpusError;
pub use grammar_obligations::{
    audit_morphology_skeleton_coverage, expected_grammar_prefix, is_grammar_kind,
    is_valid_morph_cell_id, load_grammar_obligations_file,
    parse_and_validate_grammar_obligations_json, row2_total_weight_cp,
    scan_grammar_json_for_embedded_payloads, verify_disjoint_strata,
    verify_grammar_repo_refs_on_disk, verify_grammar_source_data_cards_on_disk,
    GrammarCanonicalUnit, GrammarKindCounts, GrammarObligationEntry, GrammarObligationViolation,
    GrammarObligationsManifest, GrammarStagingInventorySnapshot, GrammarStratum,
    GrammarStratumCounts, GrammarValidationReport, JlptFiveBandCounts,
    LegacyCrosswalkAccountability, MorphCoverageAudit, MorphologySkeletonCoverage, StagedPackRef,
    StratificationRule, GRAMMAR_OBLIGATIONS_SCHEMA, GRAMMAR_STRATIFICATION_RULE_VERSION,
};
pub use obligations::{
    load_vocab_obligations_file, parse_and_validate_vocab_obligations_json, partition_vocab,
    partition_vocab_with_rule, verify_disjoint_buckets, verify_source_data_cards_on_disk,
    ClearanceStatus, DistributionMode, EditionStatus, FrequencyPipelineMode, FrequencyProvenance,
    ObligationViolation, PartitionAssignment, PartitionInput, PartitionResult, SourceRightsRef,
    TierPartitionRule, VocabObligationEntry, VocabObligationsManifest, VocabTier, VocabTierCounts,
    VocabValidationReport, TIER_PARTITION_RULE_VERSION, VOCAB_OBLIGATIONS_SCHEMA,
};
pub use selector::{
    ApprovedMatch, CorpusHealth, CorpusService, DeploymentMode, FallbackMatch, FallbackReason,
    RelaxationApplied, SelectionOutcome,
};
pub use snapshot::{ApprovedSentence, CorpusSnapshot, HoldoutEntry, HoldoutWall, SnapshotPolicy};
pub use staging::{
    DraftCandidate, DraftState, PromotionReport, RejectionReason, StagedRecord, StagingQueue,
};
pub use ticket::{CanonicalNeed, GenerationTicket, TicketQueue, TicketReason, TicketStatus};
pub use types::{
    canonical_content_hash, validate_span_bindings, AuthorModelClass, ContentHash, ContentOrigin,
    DataRightsTag, DraftId, EditionId, Formality, LinguisticValidity, LpId, LpSpanBinding,
    NoveltyHistory, NoveltyRecord, PoolKind, Provenance, ReviewChecklist, SentenceConstraints,
    SentenceId, SnapshotDigest, SpanProof, SpanRole, TextSpan, TicketId, WeightedDueLp,
};
