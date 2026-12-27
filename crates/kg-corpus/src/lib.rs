#![forbid(unsafe_code)]

//! Kotogram sentence selection, strict relaxation, privacy-safe generation tickets,
//! immutable versioned corpus snapshots, mutable staging/promotion queue, and holdout wall.

pub mod bootstrap;
pub mod contracts;
pub mod error;
pub mod freq;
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
pub use freq::{
    audit_frequency_provenance, audit_utility_artifacts_provenance, blend_label,
    combine_evenness_geometric, compute_dispersion, dispersion_adjusted_score,
    empirical_cdf_quantiles, estimate_sense_rate_mc, evaluate_grammar_opportunity,
    gamma_poisson_delta_zipf_ci, gamma_poisson_posterior, gamma_quantile,
    is_written_only_register_profile, kendall_tau_b, ln_gamma, normalize_zipf,
    partition_scored_vocab, partition_scored_vocab_with_rule, rank_and_partition_vocab,
    rank_and_partition_vocab_with_provenance, rank_and_partition_vocab_with_provenance_and_rule,
    rank_and_partition_vocab_with_rule, rate_ppm_to_zipf, regularized_gamma_p, regularized_gamma_q,
    run_sensitivity_grid, score_lp, spearman_rho, top_k_jaccard,
    validate_utility_artifact_no_raw_text, wilson_score_interval, AuditTier, BlendStatus, DetPrng,
    DetectorAudit, DispersionAxis, DispersionConfig, DispersionEstimate, FreqEngineConfig,
    FreqError, FrequencyRightsAuditReport, FrequencySourceProvenance, GammaPoissonEstimate,
    GammaPoissonPrior, GrammarOpportunityInput, GrammarOpportunityMetrics, GridPointResult,
    LpFrequencyInput, LpUtilityArtifact, PairwiseRankCorrelation, RankedVocabEdition, ScoredLp,
    SenseModel, SensePriorKind, SenseRateMcEstimate, SenseShareSummary, SensitivityGridReport,
    SourceDispersion, SourceObservation, SourceScoreDetail, TopKJaccard, UtilityArtifactSource,
    UtilityArtifactSources, ZipfScaleBounds, CANONICAL_SENSITIVITY_WEIGHTS, DEFAULT_CI_ALPHA,
    DEFAULT_DISPERSION_SHRINKAGE_M, DEFAULT_DISPERSION_WEIGHT, DEFAULT_EVENNESS_PRIOR,
    DEFAULT_FREQ_SEED, DEFAULT_GRAMMAR_MIN_PRECISION, DEFAULT_GRAMMAR_MIN_RECALL, DEFAULT_MC_DRAWS,
    DEFAULT_PRIOR_A0, DEFAULT_PRIOR_B0, DEFAULT_SENSE_ALPHA, DEFAULT_SENSE_AUDIT_MIN_K,
    DEFAULT_SENSE_AUDIT_ZIPF_THRESHOLD, DEFAULT_SPOKEN_WEIGHT, DEFAULT_TOP_K_CUTOFFS,
    DEFAULT_WILSON_Z, DEFAULT_ZIPF_MAX, DEFAULT_ZIPF_MIN, INTERIOR_SENSITIVITY_WEIGHTS,
    LP_UTILITY_SCHEMA, WRITTEN_ONLY_REGISTER_TAGS,
};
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
    load_vocab_obligations_file, parse_and_validate_vocab_obligations_json,
    parse_and_validate_vocab_obligations_json_with_repo_root, partition_vocab,
    partition_vocab_with_rule, verify_disjoint_buckets, verify_source_cards_on_disk,
    verify_source_data_cards_on_disk, ClearanceStatus, DistributionMode, EditionStatus,
    FrequencyPipelineMode, FrequencyProvenance, ObligationViolation, PartitionAssignment,
    PartitionInput, PartitionResult, SourceRightsRef, TierPartitionRule, VocabObligationEntry,
    VocabObligationsManifest, VocabTier, VocabTierCounts, VocabValidationReport,
    TIER_PARTITION_RULE_VERSION, VOCAB_OBLIGATIONS_SCHEMA,
};
pub use selector::{
    pick_bounded_co_targets, ApprovedMatch, CorpusHealth, CorpusService, DeploymentMode,
    FallbackMatch, FallbackReason, RelaxationApplied, SelectionOutcome,
};
pub use snapshot::{ApprovedSentence, CorpusSnapshot, HoldoutEntry, HoldoutWall, SnapshotPolicy};
pub use staging::{
    DraftCandidate, DraftState, PromotionReport, RejectionReason, StagedRecord, StagingQueue,
};
pub use ticket::{
    sanitize_co_target_lps, CanonicalNeed, GenerationTicket, TicketQueue, TicketReason,
    TicketStatus, MAX_CO_TARGET_LPS,
};
pub use types::{
    canonical_content_hash, validate_span_bindings, AuthorModelClass, ContentHash, ContentOrigin,
    DataRightsTag, DraftId, EditionId, Formality, LinguisticValidity, LpId, LpSpanBinding,
    NoveltyHistory, NoveltyRecord, PoolKind, Provenance, ReviewChecklist, SentenceConstraints,
    SentenceId, SnapshotDigest, SpanProof, SpanRole, TextSpan, TicketId, WeightedDueLp,
};
