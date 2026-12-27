#![forbid(unsafe_code)]

//! Kotogram sentence selection, strict relaxation, privacy-safe generation tickets,
//! immutable versioned corpus snapshots, mutable staging/promotion queue, and holdout wall.

pub mod bootstrap;
pub mod contracts;
pub mod error;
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
