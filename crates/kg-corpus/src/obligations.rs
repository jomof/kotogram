//! Row 3 (`V`, 12.00 pts) vocabulary and collocation obligation schema,
//! strict disjoint 5-subgate precedence partition, Row 2/Row 3 boundary guard,
//! and MIT rights-provenance validator (`kotogram-vocab-obligations/v1`).
//!
//! All types and validators in this module are pure-Rust, deterministic
//! (`BTreeMap`/`BTreeSet`), and free of hidden wall-clock reads or network I/O.
//! Filesystem loading is limited to explicit boundary helpers
//! (`load_vocab_obligations_file` and `verify_source_data_cards_on_disk`).
//!
//! Zero third-party corpus payloads, sentence text, or dictionary glosses belong
//! in this schema: every struct uses `#[serde(deny_unknown_fields)]`, raw JSON
//! is pre-scanned for forbidden payload keys and dump markers, and external
//! lexical/frequency sources must declare a license and [`DistributionMode`]
//! referencing `docs/data-cards/<name>.md`.

use crate::error::CorpusError;
use kg_contracts::{normalize_sha256, FixtureKind, HardCapKind, HardCapSignal, LpKind, SubgateId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path};

/// Canonical schema identifier for Row 3 vocabulary obligation manifests.
pub const VOCAB_OBLIGATIONS_SCHEMA: &str = "kotogram-vocab-obligations/v1";

/// Canonical version identifier for the disjoint 5-subgate partition contract.
pub const TIER_PARTITION_RULE_VERSION: &str = "disjoint-v1";

/// Canonical minimum frequency utility floor (`u_min = 0.01`; no silent cutoff).
pub const DEFAULT_U_MIN: f64 = 0.01;

/// Canonical rare-tail reserve in basis points (`2000` = `20.00%`).
pub const DEFAULT_TAIL_BPS: u16 = 2_000;

/// Basis-point denominator (`100.00%`).
const BPS_DENOMINATOR: u128 = 10_000;

/// Canonical Step-3 non-tail, non-idiom relative weights (`15 : 40 : 25`, sum `80`).
///
/// Matches `docs/spec/frequency-ranking.md` §6.3 `[0, 15)`, `[15, 55)`, `[55, 80)`
/// proportions over the `80%` non-tail pool without dropping `20%` of the
/// remainder or overflowing when `idiom` entries are present.
pub const DEFAULT_CORE_WEIGHT: u16 = 15;
pub const DEFAULT_MID_WEIGHT: u16 = 40;
pub const DEFAULT_LOW_WEIGHT: u16 = 25;

/// Canonical Row 3 rare-tail hard cap (`<= 99`, `unweighted_rare_tail_incomplete`).
pub const RARE_TAIL_CAP_SCORE: u8 = 99;
pub const RARE_TAIL_CAP_REASON: &str = "unweighted_rare_tail_incomplete";

const MAX_LP_ID_LEN: usize = 128;
const MAX_SLUG_LEN: usize = 128;
const MAX_POS_LEN: usize = 64;
const MAX_TAG_LEN: usize = 64;
const MAX_LICENSE_LEN: usize = 128;
const MAX_SNAPSHOT_VERSION_LEN: usize = 128;
const MAX_REASON_LEN: usize = 256;
const MAX_MORPH_TOKEN_CHARS: usize = 32;

/// Strict allowlist of MIT-compatible permissive SPDX identifiers permitted
/// under [`DistributionMode::MitDistributable`].
const MIT_COMPATIBLE_LICENSES: &[&str] = &[
    "0BSD",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "ISC",
    "MIT",
    "MIT-0",
    "Unlicense",
    "Zlib",
];

/// Canonical repo-relative path to Kotogram's third-party licensing catalog (Principal Ruling D12).
pub const LICENSING_CATALOG_REF: &str = crate::types::PERSONAL_USE_CATALOG_REF;

/// Canonical `(card_id, data_card_ref)` entries permitted under
/// [`DistributionMode::PersonalUseCataloged`].
pub const PERSONAL_USE_CATALOGED_CARDS: &[(&str, &str)] =
    crate::types::PERSONAL_USE_CATALOGED_DATASETS;

/// Permanently rejected third-party datasets that fail closed with `cap <= 59`
/// even under Personal-Use Only (Principal Ruling D12).
pub const REJECTED_SOURCE_CARD_IDS: &[&str] = crate::types::REJECTED_DATASETS;

/// Data-card IDs known to be prohibited or restricted (non-MIT / ShareAlike)
/// in `docs/data-cards/` and the Row 3 blueprint.
const RESTRICTED_SOURCE_CARD_IDS: &[&str] = &[
    "edrdg-jmdict",
    "jawiki-ja",
    "jpf-jf-standard-irodori",
    "ninjal-bccwj",
    "ninjal-cejc",
    "tatoeba-tanaka",
    "tatoeba-tanaka-rejected",
];

/// Object keys rejected during raw-JSON scanning to catch embedded licensed
/// corpus payloads, dictionary glosses, or learner prose before deserialization.
const FORBIDDEN_PAYLOAD_KEYS: &[&str] = &[
    "backtranslation",
    "bccwj_rows",
    "bccwj_text",
    "cejc_rows",
    "cejc_text",
    "corpus_text",
    "definition",
    "definitions",
    "example",
    "example_sentence",
    "example_sentences",
    "examples",
    "explanation",
    "explanations",
    "gloss",
    "glosses",
    "glosses_observed",
    "html",
    "irodori_text",
    "jmdict_entries",
    "jmdict_entry",
    "jmdict_gloss",
    "jmdict_xml",
    "legacy_examples",
    "legacy_yaml",
    "matcher",
    "payload",
    "raw_corpus",
    "raw_payload",
    "raw_text",
    "raw_xml",
    "sentence",
    "sentences",
    "surface",
    "surfaces",
    "surfaces_observed",
    "translation",
    "translations",
    "wikitext",
    "xml",
];

/// Substring markers (matched ASCII case-insensitively) indicative of raw
/// JMdict, Wikipedia, or legacy YAML dump payloads embedded in scalar strings.
const FORBIDDEN_PAYLOAD_MARKERS: &[&str] = &[
    "<!doctype jmdict",
    "</entry>",
    "</gloss>",
    "<ent_seq>",
    "<entry ",
    "<entry>",
    "<gloss ",
    "<gloss>",
    "<k_ele>",
    "<mediawiki",
    "<r_ele>",
    "<sense>",
    "```yaml",
];

/// Sentence-level punctuation disallowed in compact morphological key tokens.
const SENTENCE_PUNCTUATION: &[char] = &['。', '！', '？', '「', '」', '『', '』', '!', '?'];

/// Explicit ratification state for a Row 3 obligation manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditionStatus {
    /// Draft or staging manifest; MUST NEVER claim `rubric_eligible == true`.
    Unratified,
    /// Principal-ratified edition pinned to a non-null `edition_digest`.
    Ratified,
}

/// Canonical Row 3 vocabulary unit (Plan §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalUnit {
    LexemeSenseReadingUse,
}

/// High-level domain matching `docs/spec/lp-schema.md` §3.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpDomain {
    Grammar,
    Vocab,
}

/// The five pairwise-disjoint Row 3 (`V`) subgate tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocabTier {
    Core,
    Mid,
    Low,
    Idiom,
    UnweightedTail,
}

impl VocabTier {
    /// All five tiers in canonical scorecard order.
    pub const ALL: [Self; 5] = [
        Self::Core,
        Self::Mid,
        Self::Low,
        Self::Idiom,
        Self::UnweightedTail,
    ];

    /// Maps this tier to its canonical `kg-contracts` Row 3 [`SubgateId`].
    pub const fn subgate_id(self) -> SubgateId {
        match self {
            Self::Core => SubgateId::Row3VocabTierCore,
            Self::Mid => SubgateId::Row3VocabTierMid,
            Self::Low => SubgateId::Row3VocabTierLow,
            Self::Idiom => SubgateId::Row3VocabTierIdiom,
            Self::UnweightedTail => SubgateId::Row3VocabUnweightedTail,
        }
    }

    /// Canonical snake_case wire label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Mid => "mid",
            Self::Low => "low",
            Self::Idiom => "idiom",
            Self::UnweightedTail => "unweighted_tail",
        }
    }
}

impl fmt::Display for VocabTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Repository and local-ingest distribution classification for an external
/// lexical or frequency source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributionMode {
    /// User-fetched locally outside Git; never bundled into the repository.
    OfflineReferenceOnly,
    /// Permissively licensed source cleared for MIT-compatible distribution.
    MitDistributable,
    /// Cataloged for personal-use local ingestion (Principal Ruling D12), backed
    /// by `LICENSING_CONSIDERATIONS.md`, a canonical `docs/data-cards/<name>.md`
    /// card, and pinned SHA-256 verification; never MIT-redistributable.
    PersonalUseCataloged,
}

/// Principal / rights clearance state for an external source data card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceStatus {
    Cleared,
    PendingPrincipalSignOff,
    Prohibited,
}

/// Pipeline mode used to compute frequency utility scores (`u_freq`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrequencyPipelineMode {
    /// Frequency pipeline has not yet been executed for this manifest.
    Uncomputed,
    /// Open-license written-only fallback (`jawiki` + `Aozora` + `SudachiDict`/`UniDic`).
    OpenWrittenFallbackProvisional,
    /// Spoken/written balanced blend using locally fetched NINJAL `cejc-wc` + `BCCWJ`.
    Ninjal7030,
}

/// JLPT / cross-level band label (extending `kg_contracts::JlptBand` with `unestimated`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ObligationBand {
    N5,
    N4,
    N3,
    N2,
    N1,
    #[serde(rename = "cross")]
    Cross,
    #[serde(rename = "unbanded")]
    Unbanded,
    #[serde(rename = "unestimated")]
    Unestimated,
}

/// Verification status of `estimated_jlpt_band`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandStatus {
    UnverifiedEstimate,
    Verified,
    Unestimated,
}

/// Lineage origin matching `docs/spec/lp-schema.md` §2.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageOrigin {
    Created,
    SplitFrom,
    MergedFrom,
    DerivedLegacy,
}

/// Lineage lifecycle status matching `docs/spec/lp-schema.md` §2.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageStatus {
    Active,
    MergedInto,
    Retired,
}

/// Out-of-scope categories logged visibly in the Expansion Register (Plan §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpansionExclusionCategory {
    ProperNames,
    ArchaicHistorical,
    UltraSpecializedJargon,
    RegionalDialects,
    TransientNeologisms,
}

/// Rare-tail hard-cap specification embedded in [`TierPartitionRule`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RareTailCapSpec {
    pub cap: u8,
    pub reason: String,
}

impl Default for RareTailCapSpec {
    fn default() -> Self {
        Self {
            cap: RARE_TAIL_CAP_SCORE,
            reason: RARE_TAIL_CAP_REASON.to_string(),
        }
    }
}

/// Parameters governing the strict 3-step disjoint precedence partition.
///
/// 1. `unweighted_tail`: bottom `tail_bps / 10_000` (ceiling, deterministic tie-break
///    `(u_freq asc, lp_id asc)`) plus every entry with `u_freq == u_min`.
/// 2. `idiom`: every remaining (`!is_tail`) entry with `kind == LpKind::Collocation`.
/// 3. `core` / `mid` / `low`: remaining (`!is_tail && kind != Collocation`) entries
///    sorted by `(u_freq desc, lp_id asc)` and split by exact floored integer
///    ratios of `core_weight : mid_weight : low_weight`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierPartitionRule {
    pub version: String,
    pub u_min: f64,
    pub tail_bps: u16,
    pub core_weight: u16,
    pub mid_weight: u16,
    pub low_weight: u16,
    pub rare_tail_cap: RareTailCapSpec,
}

impl Default for TierPartitionRule {
    fn default() -> Self {
        Self {
            version: TIER_PARTITION_RULE_VERSION.to_string(),
            u_min: DEFAULT_U_MIN,
            tail_bps: DEFAULT_TAIL_BPS,
            core_weight: DEFAULT_CORE_WEIGHT,
            mid_weight: DEFAULT_MID_WEIGHT,
            low_weight: DEFAULT_LOW_WEIGHT,
            rare_tail_cap: RareTailCapSpec::default(),
        }
    }
}

impl TierPartitionRule {
    /// Returns the canonical `disjoint-v1` partition rule.
    pub fn canonical() -> Self {
        Self::default()
    }

    /// Computes the minimum `unweighted_tail` count (`ceil(n * tail_bps / 10_000)`).
    pub fn tail_quota(&self, total_n: usize) -> usize {
        if total_n == 0 || self.tail_bps == 0 {
            return 0;
        }
        ((total_n as u128) * (self.tail_bps as u128)).div_ceil(BPS_DENOMINATOR) as usize
    }

    /// Computes exact `(core, mid, low)` bucket sizes for `remainder` non-tail,
    /// non-idiom entries using floored cumulative ratios (`core + mid + low == remainder`).
    pub fn lexical_bucket_sizes(&self, remainder: usize) -> (usize, usize, usize) {
        let total_w =
            (self.core_weight as u128) + (self.mid_weight as u128) + (self.low_weight as u128);
        if total_w == 0 || remainder == 0 {
            return (0, 0, remainder);
        }
        let r = remainder as u128;
        let core_end = (r * (self.core_weight as u128) / total_w) as usize;
        let mid_end =
            (r * ((self.core_weight as u128) + (self.mid_weight as u128)) / total_w) as usize;
        (core_end, mid_end - core_end, remainder - mid_end)
    }

    /// Validates that weights and `u_min` are mathematically well-formed.
    pub fn validate_math(&self) -> Result<(), String> {
        if !self.u_min.is_finite() || self.u_min <= 0.0 {
            return Err(format!(
                "u_min must be finite and > 0.0, got {}",
                self.u_min
            ));
        }
        if self.tail_bps == 0 || self.tail_bps >= 10_000 {
            return Err(format!(
                "tail_bps must be in 1..=9999, got {}",
                self.tail_bps
            ));
        }
        if self.core_weight == 0 || self.mid_weight == 0 || self.low_weight == 0 {
            return Err(format!(
                "core/mid/low weights must each be > 0, got ({}, {}, {})",
                self.core_weight, self.mid_weight, self.low_weight
            ));
        }
        Ok(())
    }
}

/// Spoken/written frequency blend weights (must sum to `1.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlendWeights {
    pub spoken: f64,
    pub written: f64,
}

/// Provenance and MIT rights declaration for one external lexical or frequency source.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRightsRef {
    pub card_id: String,
    pub data_card_ref: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_card_sha256: Option<String>,
    pub license: String,
    pub distribution_mode: DistributionMode,
    pub mit_repo_redistributable: bool,
    pub clearance_status: ClearanceStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rights_notes: Option<String>,
}

/// Frequency pipeline metadata and external source-rights declarations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrequencyProvenance {
    pub pipeline_mode: FrequencyPipelineMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_weights: Option<BlendWeights>,
    pub sensitivity_grid_complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utility_artifact_sha256: Option<String>,
    pub source_data_cards: Vec<SourceRightsRef>,
}

/// Exact counts across the five disjoint Row 3 subgates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VocabTierCounts {
    pub core: u64,
    pub mid: u64,
    pub low: u64,
    pub idiom: u64,
    pub unweighted_tail: u64,
    pub total_v: u64,
}

impl VocabTierCounts {
    /// Returns the checked sum of the five tier counts.
    pub fn tier_sum(&self) -> Option<u64> {
        self.core
            .checked_add(self.mid)?
            .checked_add(self.low)?
            .checked_add(self.idiom)?
            .checked_add(self.unweighted_tail)
    }

    /// Returns the count for a specific [`VocabTier`].
    pub const fn get(&self, tier: VocabTier) -> u64 {
        match tier {
            VocabTier::Core => self.core,
            VocabTier::Mid => self.mid,
            VocabTier::Low => self.low,
            VocabTier::Idiom => self.idiom,
            VocabTier::UnweightedTail => self.unweighted_tail,
        }
    }

    fn increment(&mut self, tier: VocabTier) {
        match tier {
            VocabTier::Core => self.core += 1,
            VocabTier::Mid => self.mid += 1,
            VocabTier::Low => self.low += 1,
            VocabTier::Idiom => self.idiom += 1,
            VocabTier::UnweightedTail => self.unweighted_tail += 1,
        }
        self.total_v += 1;
    }
}

/// Bare morphological dictionary key (no glosses, definitions, or example text).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphKeyRef {
    pub lemma: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l_form: Option<String>,
    pub pos1: String,
}

/// Bare external lexicon pointers (zero dictionary glosses or XML).
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalLexiconRefs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jmdict_ent_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jmdict_sense_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sudachi_key: Option<MorphKeyRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unidic_key: Option<MorphKeyRef>,
}

/// Lineage provenance for a single vocabulary obligation entry.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObligationLineage {
    pub origin: LineageOrigin,
    pub status: LineageStatus,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub parents: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub superseded_by: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retired_reason: Option<String>,
}

impl Default for ObligationLineage {
    fn default() -> Self {
        Self {
            origin: LineageOrigin::Created,
            status: LineageStatus::Active,
            parents: BTreeSet::new(),
            superseded_by: BTreeSet::new(),
            retired_reason: None,
        }
    }
}

fn default_fixture_kind() -> FixtureKind {
    FixtureKind::Production
}

/// One Row 3 (`V`) vocabulary, collocation, or orthography obligation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VocabObligationEntry {
    pub lp_id: String,
    pub slug: String,
    pub domain: LpDomain,
    pub kind: LpKind,
    #[serde(default = "default_fixture_kind")]
    pub fixture_kind: FixtureKind,
    pub pos: String,
    pub estimated_jlpt_band: ObligationBand,
    pub band_status: BandStatus,
    pub tier: VocabTier,
    pub is_tail: bool,
    pub u_freq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u_freq_ci: Option<[f64; 2]>,
    pub sense_ambiguity_k: u32,
    #[serde(default)]
    pub external_refs: ExternalLexiconRefs,
    #[serde(default)]
    pub register_tags: BTreeSet<String>,
    #[serde(default)]
    pub lineage: ObligationLineage,
}

/// Out-of-scope candidate logged in the Expansion Register instead of silently dropped.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpansionRegisterItem {
    pub lp_id: String,
    pub category: ExpansionExclusionCategory,
    pub reason_tag: String,
}

/// Explicit register of out-of-scope candidates deferred from edition `V`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpansionRegister {
    pub excluded_categories: BTreeSet<ExpansionExclusionCategory>,
    pub items: Vec<ExpansionRegisterItem>,
}

impl Default for ExpansionRegister {
    fn default() -> Self {
        Self {
            excluded_categories: [
                ExpansionExclusionCategory::ProperNames,
                ExpansionExclusionCategory::ArchaicHistorical,
                ExpansionExclusionCategory::UltraSpecializedJargon,
                ExpansionExclusionCategory::RegionalDialects,
                ExpansionExclusionCategory::TransientNeologisms,
            ]
            .into_iter()
            .collect(),
            items: Vec::new(),
        }
    }
}

/// Non-scoring informational snapshot referencing the Row 3 staged inventory
/// report while `obligations` remains empty and unratified.
///
/// Counts here are never counted as ratified `V` denominators or rubric credit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagingInventorySnapshot {
    pub source_schema: String,
    pub source_inventory_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blueprint_sha256: Option<String>,
    pub rubric_points: u64,
    pub vocab_domain_total: u64,
    pub vocab_authored: u64,
    pub vocab_owed_canonical: u64,
    pub vocab_owed_alt_confusable_only: u64,
    pub vocab_owed_retired_crosswalk_only: u64,
    pub vocab_lex_count: u64,
    pub vocab_colloc_count: u64,
    pub vocab_orth_count: u64,
    pub excluded_discourse_row2_total: u64,
    pub excluded_discourse_authored: u64,
    pub excluded_discourse_owed: u64,
    pub repo_staged_vocab_count: u64,
    pub repo_staged_discourse_count: u64,
    pub note: String,
}

/// Top-level `kotogram-vocab-obligations/v1` manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VocabObligationsManifest {
    pub schema: String,
    pub edition_status: EditionStatus,
    pub edition_id: String,
    pub edition_digest: Option<String>,
    pub rubric_eligible: bool,
    pub canonical_unit: CanonicalUnit,
    pub tier_partition_rule: TierPartitionRule,
    pub frequency_provenance: FrequencyProvenance,
    pub tier_counts: VocabTierCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staging_inventory_snapshot: Option<StagingInventorySnapshot>,
    pub obligations: Vec<VocabObligationEntry>,
    pub expansion_register: ExpansionRegister,
}

/// Input record for [`partition_vocab`] and [`partition_vocab_with_rule`].
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionInput {
    pub lp_id: String,
    pub kind: LpKind,
    pub u_freq: f64,
}

/// Deterministic output assignment for one LP from [`partition_vocab`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PartitionAssignment {
    pub lp_id: String,
    pub tier: VocabTier,
    pub is_tail: bool,
}

/// Complete deterministic output of the 3-step disjoint 5-subgate partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionResult {
    /// Assignments indexed by `lp_id` (sorted deterministically).
    pub assignments: BTreeMap<String, PartitionAssignment>,
    /// Disjoint LP ID sets per [`VocabTier`].
    pub buckets: BTreeMap<VocabTier, BTreeSet<String>>,
    /// Exact counts across the five tiers (`tier_sum == total_v`).
    pub counts: VocabTierCounts,
}

/// Structured validation failure reported by [`VocabObligationsManifest::validate`]
/// or [`parse_and_validate_vocab_obligations_json`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum ObligationViolation {
    InvalidSchema {
        expected: String,
        actual: String,
    },
    UnratifiedClaimsRubricEligibility,
    EditionStatusIdMismatch {
        status: EditionStatus,
        edition_id: String,
    },
    UnratifiedHasEditionDigest,
    MissingEditionDigestForRatified,
    EmptyObligationsForRatified,
    InvalidSha256 {
        field: String,
        detail: String,
    },
    InvalidPartitionRule {
        detail: String,
    },
    InvalidBlendWeights {
        detail: String,
    },
    UncomputedClaimsSensitivityComplete,
    MissingFrequencyEvidenceForRatified {
        detail: String,
    },
    DuplicateSourceCardId {
        card_id: String,
    },
    InvalidSourceCardRef {
        card_id: String,
        detail: String,
    },
    InvalidLicenseForDistributionMode {
        card_id: String,
        license: String,
        distribution_mode: DistributionMode,
        detail: String,
    },
    RedistributableFlagMismatch {
        card_id: String,
        distribution_mode: DistributionMode,
        mit_repo_redistributable: bool,
    },
    RestrictedSourceMarkedMitDistributable {
        card_id: String,
    },
    RejectedSourceCardProhibited {
        card_id: String,
    },
    UncatalogedPersonalUseSource {
        card_id: String,
        detail: String,
    },
    MissingLicensingCatalogEntry {
        card_id: String,
        detail: String,
    },
    SourceClearanceBlockedForRatified {
        card_id: String,
        clearance_status: ClearanceStatus,
    },
    MissingSourceSha256ForRatified {
        card_id: String,
    },
    MissingSourceDataCardsForRatified,
    EmbeddedRawPayloadField {
        path: String,
        key: String,
    },
    EmbeddedRawPayloadContent {
        path: String,
        marker: String,
    },
    InvalidScalarField {
        field: String,
        detail: String,
    },
    Row2BoundaryViolation {
        lp_id: String,
        detail: String,
    },
    InvalidLpId {
        lp_id: String,
        detail: String,
    },
    LpPrefixKindMismatch {
        lp_id: String,
        kind: String,
        expected_prefix: String,
    },
    SymbolicFixtureInRatifiedEdition {
        lp_id: String,
    },
    SymbolicPrefixFixtureKindMismatch {
        lp_id: String,
        fixture_kind: FixtureKind,
    },
    DuplicateLpId {
        lp_id: String,
    },
    DuplicateSlug {
        slug: String,
    },
    InvalidFrequencyScore {
        lp_id: String,
        detail: String,
    },
    PartialFrequencyScores {
        scored: usize,
        unscored: usize,
    },
    InvalidSenseAmbiguity {
        lp_id: String,
    },
    InvalidExternalRef {
        lp_id: String,
        detail: String,
    },
    InvalidLineage {
        lp_id: String,
        detail: String,
    },
    InactiveObligationInDenominator {
        lp_id: String,
        status: LineageStatus,
    },
    TailFlagMismatch {
        lp_id: String,
        tier: VocabTier,
        is_tail: bool,
    },
    NonCollocationInIdiomTier {
        lp_id: String,
        kind: String,
    },
    PartitionPrecedenceViolation {
        lp_id: String,
        expected: VocabTier,
        actual: VocabTier,
        detail: String,
    },
    PartitionAssignmentMismatch {
        lp_id: String,
        expected: VocabTier,
        actual: VocabTier,
    },
    TierCountMismatch {
        tier: VocabTier,
        declared: u64,
        actual: u64,
    },
    TierTotalMismatch {
        declared_total: u64,
        declared_sum: u64,
        actual_entries: u64,
    },
    QuantileInvariantViolation {
        detail: String,
    },
    DuplicateExpansionRegisterId {
        lp_id: String,
    },
    ObligationInExpansionRegister {
        lp_id: String,
    },
    DoubleCountedLpId {
        lp_id: String,
        tiers: Vec<VocabTier>,
    },
    MissingLpIdFromPartition {
        lp_id: String,
    },
    UnknownLpIdInPartition {
        lp_id: String,
        tier: VocabTier,
    },
    InvalidStagingInventorySnapshot {
        detail: String,
    },
}

impl ObligationViolation {
    /// Returns `true` if this violation represents a third-party rights,
    /// licensing, or embedded raw-payload breach triggering `cap 59` (F).
    pub const fn is_rights_or_payload_violation(&self) -> bool {
        matches!(
            self,
            Self::InvalidLicenseForDistributionMode { .. }
                | Self::RedistributableFlagMismatch { .. }
                | Self::RestrictedSourceMarkedMitDistributable { .. }
                | Self::RejectedSourceCardProhibited { .. }
                | Self::UncatalogedPersonalUseSource { .. }
                | Self::MissingLicensingCatalogEntry { .. }
                | Self::EmbeddedRawPayloadField { .. }
                | Self::EmbeddedRawPayloadContent { .. }
        )
    }
}

/// Deterministic summary produced by validating a [`VocabObligationsManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabValidationReport {
    pub valid: bool,
    pub edition_status: EditionStatus,
    pub rubric_eligible: bool,
    pub manifest_digest: String,
    pub tier_counts: VocabTierCounts,
    pub active_caps: Vec<HardCapSignal>,
    pub violations: Vec<ObligationViolation>,
}

/// Returns `true` if `license` is in the strict MIT-compatible allowlist.
pub fn is_mit_compatible_license(license: &str) -> bool {
    MIT_COMPATIBLE_LICENSES
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(license.trim()))
}

/// Returns `true` if `card_id` is permanently rejected (e.g. Tatoeba / Tanaka).
pub fn is_rejected_source_card_id(card_id: &str) -> bool {
    REJECTED_SOURCE_CARD_IDS.contains(&card_id)
}

/// Returns the canonical `docs/data-cards/<name>.md` path for a `PersonalUseCataloged`
/// source card ID, or `None` if uncataloged.
pub fn expected_personal_use_data_card_ref(card_id: &str) -> Option<&'static str> {
    PERSONAL_USE_CATALOGED_CARDS
        .iter()
        .find(|(id, _)| *id == card_id)
        .map(|(_, path)| *path)
}

/// Returns `true` iff `(card_id, data_card_ref)` matches an entry in
/// [`PERSONAL_USE_CATALOGED_CARDS`].
pub fn is_personal_use_cataloged_card(card_id: &str, data_card_ref: &str) -> bool {
    expected_personal_use_data_card_ref(card_id) == Some(data_card_ref)
}

/// Returns `true` if `kind` belongs to Row 3 (`domain: "vocab"`).
pub const fn is_vocab_kind(kind: LpKind) -> bool {
    matches!(
        kind,
        LpKind::LexemeSense | LpKind::Collocation | LpKind::Orthography
    )
}

/// Returns `true` if `edition_id` is marked unratified (`"unratified"` or `"unratified-*"`).
pub fn is_unratified_edition_id(edition_id: &str) -> bool {
    let trimmed = edition_id.trim();
    trimmed == kg_contracts::EditionId::UNRATIFIED || trimmed.starts_with("unratified-")
}

/// Runs the canonical `disjoint-v1` 3-step precedence partition over `items`.
pub fn partition_vocab(items: &[PartitionInput]) -> Result<PartitionResult, CorpusError> {
    partition_vocab_with_rule(items, &TierPartitionRule::canonical())
}

/// Runs the 3-step disjoint precedence partition using a custom `rule`.
///
/// Rejects invalid rules, duplicate `lp_id`s, non-vocab `LpKind`s (including
/// `LpKind::Discourse`), and `u_freq` values that are non-finite or `< rule.u_min`.
pub fn partition_vocab_with_rule(
    items: &[PartitionInput],
    rule: &TierPartitionRule,
) -> Result<PartitionResult, CorpusError> {
    let mut violations = Vec::new();
    if let Err(detail) = rule.validate_math() {
        violations.push(ObligationViolation::InvalidPartitionRule { detail });
    }

    let mut seen = BTreeSet::new();
    for item in items {
        if item.lp_id.is_empty() || item.lp_id.trim() != item.lp_id {
            violations.push(ObligationViolation::InvalidLpId {
                lp_id: item.lp_id.clone(),
                detail: "lp_id must be non-empty without leading/trailing whitespace".to_string(),
            });
        }
        if !seen.insert(item.lp_id.as_str()) {
            violations.push(ObligationViolation::DuplicateLpId {
                lp_id: item.lp_id.clone(),
            });
        }
        if let Some(detail) = check_row3_prefix_boundary(&item.lp_id) {
            violations.push(ObligationViolation::Row2BoundaryViolation {
                lp_id: item.lp_id.clone(),
                detail,
            });
        }
        if !is_vocab_kind(item.kind) {
            violations.push(ObligationViolation::Row2BoundaryViolation {
                lp_id: item.lp_id.clone(),
                detail: format!(
                    "kind `{}` belongs to Row 2 (grammar), not Row 3 (vocab)",
                    lp_kind_label(item.kind)
                ),
            });
        }
        if !item.u_freq.is_finite() || (rule.u_min.is_finite() && item.u_freq < rule.u_min) {
            violations.push(ObligationViolation::InvalidFrequencyScore {
                lp_id: item.lp_id.clone(),
                detail: format!(
                    "u_freq must be finite and >= u_min ({}), got {}",
                    rule.u_min, item.u_freq
                ),
            });
        }
    }

    if !violations.is_empty() {
        violations.sort();
        violations.dedup();
        return Err(CorpusError::VocabObligationsInvalid {
            count: violations.len(),
            summary: format_violations_summary(&violations),
        });
    }

    let mut buckets: BTreeMap<VocabTier, BTreeSet<String>> = VocabTier::ALL
        .into_iter()
        .map(|tier| (tier, BTreeSet::new()))
        .collect();
    let mut assignments = BTreeMap::new();
    let mut counts = VocabTierCounts::default();

    let mut asc: Vec<&PartitionInput> = items.iter().collect();
    asc.sort_by(|a, b| cmp_f64_total(a.u_freq, b.u_freq).then_with(|| a.lp_id.cmp(&b.lp_id)));

    let tail_quota = rule.tail_quota(asc.len());
    let mut non_tail: Vec<&PartitionInput> =
        Vec::with_capacity(asc.len().saturating_sub(tail_quota));

    // Assign bottom `tail_bps` plus every `u_freq == u_min` entry to `unweighted_tail`.
    for (idx, item) in asc.into_iter().enumerate() {
        if idx < tail_quota || item.u_freq == rule.u_min {
            record_assignment(
                &mut assignments,
                &mut buckets,
                &mut counts,
                item.lp_id.clone(),
                VocabTier::UnweightedTail,
            );
        } else {
            non_tail.push(item);
        }
    }

    // Assign all remaining collocations / idioms to `idiom`.
    let mut lexical: Vec<&PartitionInput> = Vec::with_capacity(non_tail.len());
    for item in non_tail {
        if item.kind == LpKind::Collocation {
            record_assignment(
                &mut assignments,
                &mut buckets,
                &mut counts,
                item.lp_id.clone(),
                VocabTier::Idiom,
            );
        } else {
            lexical.push(item);
        }
    }

    // Split remaining lexical entries by exact floored `(core, mid, low)` ratios.
    lexical.sort_by(|a, b| cmp_f64_total(b.u_freq, a.u_freq).then_with(|| a.lp_id.cmp(&b.lp_id)));
    let (core_n, mid_n, _low_n) = rule.lexical_bucket_sizes(lexical.len());
    let mid_end = core_n + mid_n;

    for (idx, item) in lexical.into_iter().enumerate() {
        let tier = if idx < core_n {
            VocabTier::Core
        } else if idx < mid_end {
            VocabTier::Mid
        } else {
            VocabTier::Low
        };
        record_assignment(
            &mut assignments,
            &mut buckets,
            &mut counts,
            item.lp_id.clone(),
            tier,
        );
    }

    Ok(PartitionResult {
        assignments,
        buckets,
        counts,
    })
}

/// Verifies that `buckets` form a strict pairwise-disjoint exact cover of `universe`
/// (zero duplicates within a tier, zero overlaps across tiers, zero missing or extra IDs).
pub fn verify_disjoint_buckets(
    universe: &BTreeSet<String>,
    buckets: &BTreeMap<VocabTier, Vec<String>>,
) -> Vec<ObligationViolation> {
    let mut occurrences: BTreeMap<&str, Vec<VocabTier>> = BTreeMap::new();
    for (&tier, ids) in buckets {
        for id in ids {
            occurrences.entry(id.as_str()).or_default().push(tier);
        }
    }

    let mut violations = Vec::new();
    for (id, mut tiers) in occurrences {
        if tiers.len() > 1 {
            tiers.sort();
            violations.push(ObligationViolation::DoubleCountedLpId {
                lp_id: id.to_string(),
                tiers: tiers.clone(),
            });
        }
        if !universe.contains(id) {
            for tier in tiers {
                violations.push(ObligationViolation::UnknownLpIdInPartition {
                    lp_id: id.to_string(),
                    tier,
                });
            }
        }
    }

    for id in universe {
        let present = buckets
            .values()
            .any(|ids| ids.iter().any(|candidate| candidate == id));
        if !present {
            violations.push(ObligationViolation::MissingLpIdFromPartition { lp_id: id.clone() });
        }
    }

    violations.sort();
    violations.dedup();
    violations
}

/// Pre-scans a raw `serde_json::Value` for forbidden licensed-payload keys and
/// dump markers (`<entry>`, `<gloss>`, `<!doctype jmdict`, `<mediawiki`, etc.).
pub fn scan_json_for_embedded_payloads(value: &serde_json::Value) -> Vec<ObligationViolation> {
    let mut violations = Vec::new();
    scan_value_recursive(value, "$", &mut violations);
    violations.sort();
    violations.dedup();
    violations
}

/// Parses a `kotogram-vocab-obligations/v1` JSON document, checking for embedded
/// licensed payload keys/markers before strict typed deserialization and validation.
pub fn parse_and_validate_vocab_obligations_json(
    raw: &str,
) -> Result<(VocabObligationsManifest, VocabValidationReport), CorpusError> {
    parse_and_validate_vocab_obligations_json_with_repo_root(raw, None)
}

/// Parses a `kotogram-vocab-obligations/v1` JSON document and validates it
/// against schema, boundary, partition, rights-provenance, and (when `repo_root`
/// is `Some`) on-disk `docs/data-cards/` + `LICENSING_CONSIDERATIONS.md` parity.
pub fn parse_and_validate_vocab_obligations_json_with_repo_root(
    raw: &str,
    repo_root: Option<&Path>,
) -> Result<(VocabObligationsManifest, VocabValidationReport), CorpusError> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| CorpusError::PersistenceIntegrityFailed {
            artifact: "vocab_obligations",
            detail: format!("invalid JSON: {e}"),
        })?;
    let payload_violations = scan_json_for_embedded_payloads(&value);
    if !payload_violations.is_empty() {
        return Err(CorpusError::VocabObligationsInvalid {
            count: payload_violations.len(),
            summary: format_violations_summary(&payload_violations),
        });
    }

    // Deserialize directly from `raw` so serde rejects duplicate object keys in structs.
    let manifest: VocabObligationsManifest =
        serde_json::from_str(raw).map_err(|e| CorpusError::PersistenceIntegrityFailed {
            artifact: "vocab_obligations",
            detail: format!("schema deserialization failed: {e}"),
        })?;
    let report = match repo_root {
        Some(root) => manifest.validate_with_repo_root_or_err(root)?,
        None => manifest.validate_or_err()?,
    };
    Ok((manifest, report))
}

/// Loads, parses, and validates a `kotogram-vocab-obligations/v1` JSON file from disk.
pub fn load_vocab_obligations_file(
    path: &Path,
) -> Result<(VocabObligationsManifest, VocabValidationReport), CorpusError> {
    let raw = fs::read_to_string(path).map_err(|e| CorpusError::PersistenceIo {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    parse_and_validate_vocab_obligations_json(&raw)
}

/// Verifies that every `source_data_cards` entry's `data_card_ref` exists under
/// `repo_root` and, when `data_card_sha256` is pinned, matches the file's SHA-256.
///
/// For [`DistributionMode::PersonalUseCataloged`] cards, also verifies that
/// `LICENSING_CONSIDERATIONS.md` exists at `repo_root` and catalogs both
/// `card_id` and `data_card_ref`, failing closed with
/// [`ObligationViolation::MissingLicensingCatalogEntry`] (`cap <= 59`) if any
/// catalog or data-card check fails.
pub fn verify_source_data_cards_on_disk(
    manifest: &VocabObligationsManifest,
    repo_root: &Path,
) -> Vec<ObligationViolation> {
    verify_source_cards_on_disk(&manifest.frequency_provenance.source_data_cards, repo_root)
}

/// Verifies a slice of [`SourceRightsRef`] entries against `repo_root` on disk,
/// enforcing `docs/data-cards/<name>.md` presence, `data_card_sha256` parity,
/// and `LICENSING_CONSIDERATIONS.md` cataloging for [`DistributionMode::PersonalUseCataloged`].
pub fn verify_source_cards_on_disk(
    cards: &[SourceRightsRef],
    repo_root: &Path,
) -> Vec<ObligationViolation> {
    let mut violations = Vec::new();
    let needs_catalog = cards
        .iter()
        .any(|c| c.distribution_mode == DistributionMode::PersonalUseCataloged);
    let catalog_text: Result<String, String> = if needs_catalog {
        let catalog_path = repo_root.join(LICENSING_CATALOG_REF);
        fs::read_to_string(&catalog_path)
            .map_err(|err| format!("failed to read {LICENSING_CATALOG_REF}: {err}"))
    } else {
        Ok(String::new())
    };

    for card in cards {
        let is_personal_cataloged =
            card.distribution_mode == DistributionMode::PersonalUseCataloged;
        if is_personal_cataloged {
            match &catalog_text {
                Ok(text) => {
                    if !text.contains(&card.card_id) || !text.contains(&card.data_card_ref) {
                        violations.push(ObligationViolation::MissingLicensingCatalogEntry {
                            card_id: card.card_id.clone(),
                            detail: format!(
                                "{LICENSING_CATALOG_REF} does not catalog `{}` with `{}`",
                                card.card_id, card.data_card_ref
                            ),
                        });
                    }
                }
                Err(detail) => {
                    violations.push(ObligationViolation::MissingLicensingCatalogEntry {
                        card_id: card.card_id.clone(),
                        detail: detail.clone(),
                    });
                }
            }
        }

        if !is_valid_data_card_ref(&card.data_card_ref) {
            let detail = format!(
                "data_card_ref {:?} must be a repo-relative `docs/data-cards/<name>.md` path",
                card.data_card_ref
            );
            violations.push(ObligationViolation::InvalidSourceCardRef {
                card_id: card.card_id.clone(),
                detail: detail.clone(),
            });
            if is_personal_cataloged {
                violations.push(ObligationViolation::MissingLicensingCatalogEntry {
                    card_id: card.card_id.clone(),
                    detail,
                });
            }
            continue;
        }
        let full_path = repo_root.join(&card.data_card_ref);
        match fs::read(&full_path) {
            Ok(bytes) => {
                if let Some(expected_raw) = card.data_card_sha256.as_deref() {
                    match normalize_sha256(expected_raw) {
                        Ok(expected) => {
                            let actual = kg_contracts::sha256_hex(&bytes);
                            if actual != expected {
                                let detail = format!(
                                    "on-disk digest mismatch for {}: expected {expected}, got {actual}",
                                    card.data_card_ref
                                );
                                violations.push(ObligationViolation::InvalidSha256 {
                                    field: format!(
                                        "source_data_cards[{}].data_card_sha256",
                                        card.card_id
                                    ),
                                    detail: detail.clone(),
                                });
                                if is_personal_cataloged {
                                    violations.push(
                                        ObligationViolation::MissingLicensingCatalogEntry {
                                            card_id: card.card_id.clone(),
                                            detail,
                                        },
                                    );
                                }
                            }
                        }
                        Err(detail) => {
                            violations.push(ObligationViolation::InvalidSha256 {
                                field: format!(
                                    "source_data_cards[{}].data_card_sha256",
                                    card.card_id
                                ),
                                detail: detail.clone(),
                            });
                            if is_personal_cataloged {
                                violations.push(
                                    ObligationViolation::MissingLicensingCatalogEntry {
                                        card_id: card.card_id.clone(),
                                        detail,
                                    },
                                );
                            }
                        }
                    }
                } else if is_personal_cataloged {
                    violations.push(ObligationViolation::MissingLicensingCatalogEntry {
                        card_id: card.card_id.clone(),
                        detail: "personal_use_cataloged requires pinned data_card_sha256"
                            .to_string(),
                    });
                }
            }
            Err(err) => {
                let detail = format!("failed to read {}: {err}", card.data_card_ref);
                violations.push(ObligationViolation::InvalidSourceCardRef {
                    card_id: card.card_id.clone(),
                    detail: detail.clone(),
                });
                if is_personal_cataloged {
                    violations.push(ObligationViolation::MissingLicensingCatalogEntry {
                        card_id: card.card_id.clone(),
                        detail,
                    });
                }
            }
        }
    }
    violations.sort();
    violations.dedup();
    violations
}

impl VocabObligationsManifest {
    /// Returns `true` when this manifest is explicitly marked [`EditionStatus::Ratified`].
    pub const fn is_ratified(&self) -> bool {
        matches!(self.edition_status, EditionStatus::Ratified)
    }

    /// Returns a cloned manifest sorted into canonical deterministic order
    /// (`obligations` by `lp_id`, `source_data_cards` by `card_id`,
    /// `expansion_register.items` by `lp_id`, `-0.0` normalized to `0.0`).
    pub fn canonicalized(&self) -> Self {
        let mut out = self.clone();
        out.tier_partition_rule.u_min = normalize_zero(out.tier_partition_rule.u_min);
        if let Some(weights) = &mut out.frequency_provenance.blend_weights {
            weights.spoken = normalize_zero(weights.spoken);
            weights.written = normalize_zero(weights.written);
        }
        out.frequency_provenance
            .source_data_cards
            .sort_by(|a, b| a.card_id.cmp(&b.card_id).then_with(|| a.cmp(b)));
        for entry in &mut out.obligations {
            if let Some(u) = &mut entry.u_freq {
                *u = normalize_zero(*u);
            }
            if let Some(ci) = &mut entry.u_freq_ci {
                ci[0] = normalize_zero(ci[0]);
                ci[1] = normalize_zero(ci[1]);
            }
        }
        out.obligations
            .sort_by(|a, b| a.lp_id.cmp(&b.lp_id).then_with(|| a.slug.cmp(&b.slug)));
        out.expansion_register
            .items
            .sort_by(|a, b| a.lp_id.cmp(&b.lp_id).then_with(|| a.cmp(b)));
        out
    }

    /// Serializes the canonicalized manifest as pretty-printed JSON with a trailing newline.
    pub fn to_canonical_json_pretty(&self) -> Result<String, CorpusError> {
        let canonical = self.canonicalized();
        let mut json = serde_json::to_string_pretty(&canonical).map_err(|e| {
            CorpusError::PersistenceIntegrityFailed {
                artifact: "vocab_obligations",
                detail: format!("failed to serialize canonical manifest: {e}"),
            }
        })?;
        json.push('\n');
        Ok(json)
    }

    /// Computes a deterministic SHA-256 hex digest over the canonicalized compact JSON.
    pub fn canonical_digest(&self) -> Result<String, CorpusError> {
        let canonical = self.canonicalized();
        let compact = serde_json::to_vec(&canonical).map_err(|e| {
            CorpusError::PersistenceIntegrityFailed {
                artifact: "vocab_obligations",
                detail: format!("failed to serialize manifest for digest: {e}"),
            }
        })?;
        let mut hasher = Sha256::new();
        hasher.update(VOCAB_OBLIGATIONS_SCHEMA.as_bytes());
        hasher.update(b"\0");
        hasher.update((compact.len() as u64).to_be_bytes());
        hasher.update(&compact);
        Ok(hex::encode(hasher.finalize()))
    }

    /// Groups declared obligation `lp_id`s into their declared [`VocabTier`] buckets.
    pub fn partition_buckets(&self) -> BTreeMap<VocabTier, Vec<String>> {
        let mut buckets: BTreeMap<VocabTier, Vec<String>> = VocabTier::ALL
            .into_iter()
            .map(|tier| (tier, Vec::new()))
            .collect();
        for entry in &self.obligations {
            buckets
                .entry(entry.tier)
                .or_default()
                .push(entry.lp_id.clone());
        }
        for ids in buckets.values_mut() {
            ids.sort();
        }
        buckets
    }

    /// Validates every schema, boundary, partition, and MIT rights-provenance invariant.
    pub fn validate(&self) -> VocabValidationReport {
        let mut violations = Vec::new();

        self.validate_envelope(&mut violations);
        self.validate_partition_rule(&mut violations);
        self.validate_frequency_provenance(&mut violations);
        if let Some(snapshot) = &self.staging_inventory_snapshot {
            validate_staging_inventory_snapshot(snapshot, &mut violations);
        }

        let (actual_counts, seen_lp_ids, can_check_partition) =
            self.validate_obligations(&mut violations);
        self.validate_tier_counts(&actual_counts, can_check_partition, &mut violations);
        self.validate_expansion_register(&seen_lp_ids, &mut violations);

        violations.sort();
        violations.dedup();

        let active_caps = self.derive_active_caps(&violations, None);
        let manifest_digest = self
            .canonical_digest()
            .unwrap_or_else(|_| "unhashable".to_string());

        VocabValidationReport {
            valid: violations.is_empty(),
            edition_status: self.edition_status,
            rubric_eligible: self.is_ratified() && self.rubric_eligible && violations.is_empty(),
            manifest_digest,
            tier_counts: actual_counts,
            active_caps,
            violations,
        }
    }

    /// Validates this manifest including on-disk `docs/data-cards/` and
    /// `LICENSING_CONSIDERATIONS.md` verification under `repo_root`.
    pub fn validate_with_repo_root(&self, repo_root: &Path) -> VocabValidationReport {
        let mut report = self.validate();
        let disk_violations = verify_source_data_cards_on_disk(self, repo_root);
        if !disk_violations.is_empty() {
            report.violations.extend(disk_violations);
            report.violations.sort();
            report.violations.dedup();
            report.valid = false;
            report.rubric_eligible = false;
            report.active_caps = self.derive_active_caps(&report.violations, None);
        }
        report
    }

    /// Validates this manifest (including on-disk `docs/data-cards/` and
    /// `LICENSING_CONSIDERATIONS.md` verification under `repo_root`) and
    /// returns `Err(CorpusError::VocabObligationsInvalid)` on failure.
    pub fn validate_with_repo_root_or_err(
        &self,
        repo_root: &Path,
    ) -> Result<VocabValidationReport, CorpusError> {
        let report = self.validate_with_repo_root(repo_root);
        if report.valid {
            Ok(report)
        } else {
            Err(CorpusError::VocabObligationsInvalid {
                count: report.violations.len(),
                summary: format_violations_summary(&report.violations),
            })
        }
    }

    /// Validates this manifest and returns `Err(CorpusError::VocabObligationsInvalid)` on failure.
    pub fn validate_or_err(&self) -> Result<VocabValidationReport, CorpusError> {
        let report = self.validate();
        if report.valid {
            Ok(report)
        } else {
            Err(CorpusError::VocabObligationsInvalid {
                count: report.violations.len(),
                summary: format_violations_summary(&report.violations),
            })
        }
    }

    /// Computes active scorecard hard-cap signals, optionally checking whether
    /// every `unweighted_tail` obligation is present in `approved_lps`.
    pub fn active_caps(&self, approved_lps: Option<&BTreeSet<String>>) -> Vec<HardCapSignal> {
        let report = self.validate();
        self.derive_active_caps(&report.violations, approved_lps)
    }

    fn derive_active_caps(
        &self,
        violations: &[ObligationViolation],
        approved_lps: Option<&BTreeSet<String>>,
    ) -> Vec<HardCapSignal> {
        let mut caps = Vec::new();
        if violations
            .iter()
            .any(ObligationViolation::is_rights_or_payload_violation)
        {
            caps.push(HardCapSignal {
                kind: HardCapKind::UnlicensedContentInRepo,
                detail: Some(
                    "Row 3 vocab obligations manifest failed licensing/data-rights or raw-payload guard"
                        .to_string(),
                ),
                evidence_uri: None,
            });
        }
        if !self.is_ratified() {
            caps.push(HardCapSignal {
                kind: HardCapKind::ContentEditionUnratified,
                detail: Some(format!("edition_id={}", self.edition_id)),
                evidence_uri: None,
            });
        }
        if let Some(approved) = approved_lps {
            let tail_total = self
                .obligations
                .iter()
                .filter(|e| e.tier == VocabTier::UnweightedTail)
                .count();
            let tail_approved = self
                .obligations
                .iter()
                .filter(|e| e.tier == VocabTier::UnweightedTail && approved.contains(&e.lp_id))
                .count();
            if tail_total > 0 && tail_approved < tail_total {
                caps.push(HardCapSignal {
                    kind: HardCapKind::UnweightedRareTailIncomplete,
                    detail: Some(format!("approved {tail_approved}/{tail_total} tail LPs")),
                    evidence_uri: None,
                });
            }
        }
        caps.sort_by_key(|c| (c.kind.cap(), c.kind));
        caps
    }

    fn validate_envelope(&self, violations: &mut Vec<ObligationViolation>) {
        if self.schema != VOCAB_OBLIGATIONS_SCHEMA {
            violations.push(ObligationViolation::InvalidSchema {
                expected: VOCAB_OBLIGATIONS_SCHEMA.to_string(),
                actual: self.schema.clone(),
            });
        }

        if self.edition_id.is_empty() || self.edition_id.trim() != self.edition_id {
            violations.push(ObligationViolation::InvalidScalarField {
                field: "edition_id".to_string(),
                detail: "must be non-empty without leading/trailing whitespace".to_string(),
            });
        } else {
            check_scalar_payload_markers("edition_id", &self.edition_id, violations);
        }

        let id_unratified = is_unratified_edition_id(&self.edition_id);
        match self.edition_status {
            EditionStatus::Unratified => {
                if !id_unratified {
                    violations.push(ObligationViolation::EditionStatusIdMismatch {
                        status: self.edition_status,
                        edition_id: self.edition_id.clone(),
                    });
                }
                if self.rubric_eligible {
                    violations.push(ObligationViolation::UnratifiedClaimsRubricEligibility);
                }
                if self.edition_digest.is_some() {
                    violations.push(ObligationViolation::UnratifiedHasEditionDigest);
                }
            }
            EditionStatus::Ratified => {
                if id_unratified {
                    violations.push(ObligationViolation::EditionStatusIdMismatch {
                        status: self.edition_status,
                        edition_id: self.edition_id.clone(),
                    });
                }
                match self.edition_digest.as_deref() {
                    None => violations.push(ObligationViolation::MissingEditionDigestForRatified),
                    Some(raw) => {
                        if let Err(detail) = normalize_sha256(raw) {
                            violations.push(ObligationViolation::InvalidSha256 {
                                field: "edition_digest".to_string(),
                                detail,
                            });
                        }
                    }
                }
                if self.obligations.is_empty() {
                    violations.push(ObligationViolation::EmptyObligationsForRatified);
                }
            }
        }
    }

    fn validate_partition_rule(&self, violations: &mut Vec<ObligationViolation>) {
        let rule = &self.tier_partition_rule;
        if rule.version != TIER_PARTITION_RULE_VERSION {
            violations.push(ObligationViolation::InvalidPartitionRule {
                detail: format!(
                    "expected version `{TIER_PARTITION_RULE_VERSION}`, got `{}`",
                    rule.version
                ),
            });
        }
        if let Err(detail) = rule.validate_math() {
            violations.push(ObligationViolation::InvalidPartitionRule { detail });
        }
        if rule.version == TIER_PARTITION_RULE_VERSION {
            if (rule.u_min - DEFAULT_U_MIN).abs() > 1e-12 {
                violations.push(ObligationViolation::InvalidPartitionRule {
                    detail: format!(
                        "`{TIER_PARTITION_RULE_VERSION}` fixes u_min = {DEFAULT_U_MIN}, got {}",
                        rule.u_min
                    ),
                });
            }
            if rule.tail_bps != DEFAULT_TAIL_BPS {
                violations.push(ObligationViolation::InvalidPartitionRule {
                    detail: format!(
                        "`{TIER_PARTITION_RULE_VERSION}` fixes tail_bps = {DEFAULT_TAIL_BPS}, got {}",
                        rule.tail_bps
                    ),
                });
            }
            if (rule.core_weight, rule.mid_weight, rule.low_weight)
                != (DEFAULT_CORE_WEIGHT, DEFAULT_MID_WEIGHT, DEFAULT_LOW_WEIGHT)
            {
                violations.push(ObligationViolation::InvalidPartitionRule {
                    detail: format!(
                        "`{TIER_PARTITION_RULE_VERSION}` fixes weights ({DEFAULT_CORE_WEIGHT}, {DEFAULT_MID_WEIGHT}, {DEFAULT_LOW_WEIGHT}), got ({}, {}, {})",
                        rule.core_weight, rule.mid_weight, rule.low_weight
                    ),
                });
            }
        }
        if rule.rare_tail_cap.cap != RARE_TAIL_CAP_SCORE
            || rule.rare_tail_cap.reason != RARE_TAIL_CAP_REASON
        {
            violations.push(ObligationViolation::InvalidPartitionRule {
                detail: format!(
                    "rare_tail_cap must be cap={RARE_TAIL_CAP_SCORE}, reason=`{RARE_TAIL_CAP_REASON}`, got cap={}, reason=`{}`",
                    rule.rare_tail_cap.cap, rule.rare_tail_cap.reason
                ),
            });
        }
    }

    fn validate_frequency_provenance(&self, violations: &mut Vec<ObligationViolation>) {
        let prov = &self.frequency_provenance;
        if let Some(weights) = &prov.blend_weights {
            let ok_bounds = weights.spoken.is_finite()
                && weights.written.is_finite()
                && (0.0..=1.0).contains(&weights.spoken)
                && (0.0..=1.0).contains(&weights.written);
            if !ok_bounds || (weights.spoken + weights.written - 1.0).abs() > 1e-9 {
                violations.push(ObligationViolation::InvalidBlendWeights {
                    detail: format!(
                        "spoken ({}) and written ({}) must be finite in [0.0, 1.0] and sum to 1.0",
                        weights.spoken, weights.written
                    ),
                });
            }
        }

        if prov.pipeline_mode == FrequencyPipelineMode::Uncomputed && prov.sensitivity_grid_complete
        {
            violations.push(ObligationViolation::UncomputedClaimsSensitivityComplete);
        }

        if let Some(raw) = prov.utility_artifact_sha256.as_deref() {
            if let Err(detail) = normalize_sha256(raw) {
                violations.push(ObligationViolation::InvalidSha256 {
                    field: "frequency_provenance.utility_artifact_sha256".to_string(),
                    detail,
                });
            }
        }

        if self.is_ratified() {
            if prov.pipeline_mode == FrequencyPipelineMode::Uncomputed {
                violations.push(ObligationViolation::MissingFrequencyEvidenceForRatified {
                    detail: "ratified edition cannot use pipeline_mode `uncomputed`".to_string(),
                });
            }
            if !prov.sensitivity_grid_complete {
                violations.push(ObligationViolation::MissingFrequencyEvidenceForRatified {
                    detail: "ratified edition requires sensitivity_grid_complete = true"
                        .to_string(),
                });
            }
            if prov.source_data_cards.is_empty() {
                violations.push(ObligationViolation::MissingSourceDataCardsForRatified);
            }
        }

        let mut seen_cards = BTreeSet::new();
        for card in &prov.source_data_cards {
            if !seen_cards.insert(card.card_id.as_str()) {
                violations.push(ObligationViolation::DuplicateSourceCardId {
                    card_id: card.card_id.clone(),
                });
            }
            validate_source_rights_card(card, self.is_ratified(), violations);
        }
    }

    fn validate_obligations(
        &self,
        violations: &mut Vec<ObligationViolation>,
    ) -> (VocabTierCounts, BTreeSet<String>, bool) {
        let mut actual_counts = VocabTierCounts::default();
        let mut seen_lp_ids = BTreeSet::new();
        let mut seen_slugs = BTreeSet::new();
        let mut scored = 0usize;
        let mut unscored = 0usize;
        let mut partition_inputs_ok = self.tier_partition_rule.validate_math().is_ok();
        let u_min = self.tier_partition_rule.u_min;

        for entry in &self.obligations {
            actual_counts.increment(entry.tier);

            if !seen_lp_ids.insert(entry.lp_id.clone()) {
                violations.push(ObligationViolation::DuplicateLpId {
                    lp_id: entry.lp_id.clone(),
                });
                partition_inputs_ok = false;
            }
            if !seen_slugs.insert(entry.slug.as_str()) {
                violations.push(ObligationViolation::DuplicateSlug {
                    slug: entry.slug.clone(),
                });
            }

            validate_obligation_id_and_boundary(entry, self.is_ratified(), violations);
            if !is_vocab_kind(entry.kind) || check_row3_prefix_boundary(&entry.lp_id).is_some() {
                partition_inputs_ok = false;
            }

            if entry.slug.is_empty()
                || entry.slug.len() > MAX_SLUG_LEN
                || !is_ascii_kebab(&entry.slug)
            {
                violations.push(ObligationViolation::InvalidScalarField {
                    field: format!("obligations[{}].slug", entry.lp_id),
                    detail: "must be non-empty lowercase ASCII kebab-case".to_string(),
                });
                check_scalar_payload_markers(
                    &format!("obligations[{}].slug", entry.lp_id),
                    &entry.slug,
                    violations,
                );
            }

            if entry.pos.is_empty() || entry.pos.len() > MAX_POS_LEN || !is_ascii_snake(&entry.pos)
            {
                violations.push(ObligationViolation::InvalidScalarField {
                    field: format!("obligations[{}].pos", entry.lp_id),
                    detail: "must be non-empty lowercase ASCII snake_case".to_string(),
                });
                check_scalar_payload_markers(
                    &format!("obligations[{}].pos", entry.lp_id),
                    &entry.pos,
                    violations,
                );
            }

            let expected_tail = entry.tier == VocabTier::UnweightedTail;
            if entry.is_tail != expected_tail {
                violations.push(ObligationViolation::TailFlagMismatch {
                    lp_id: entry.lp_id.clone(),
                    tier: entry.tier,
                    is_tail: entry.is_tail,
                });
            }

            if entry.tier == VocabTier::Idiom && entry.kind != LpKind::Collocation {
                violations.push(ObligationViolation::NonCollocationInIdiomTier {
                    lp_id: entry.lp_id.clone(),
                    kind: lp_kind_label(entry.kind).to_string(),
                });
            }
            if entry.u_freq.is_none()
                && entry.kind == LpKind::Collocation
                && !matches!(entry.tier, VocabTier::UnweightedTail | VocabTier::Idiom)
            {
                violations.push(ObligationViolation::PartitionPrecedenceViolation {
                    lp_id: entry.lp_id.clone(),
                    expected: VocabTier::Idiom,
                    actual: entry.tier,
                    detail: "non-tail collocation must be assigned to idiom, not core/mid/low"
                        .to_string(),
                });
            }

            match entry.u_freq {
                Some(u) => {
                    scored += 1;
                    if !u.is_finite() || (u_min.is_finite() && u < u_min) {
                        violations.push(ObligationViolation::InvalidFrequencyScore {
                            lp_id: entry.lp_id.clone(),
                            detail: format!(
                                "u_freq must be finite and >= u_min ({u_min}), got {u}"
                            ),
                        });
                        partition_inputs_ok = false;
                    } else if let Some([lo, hi]) = entry.u_freq_ci {
                        if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || lo > u || u > hi {
                            violations.push(ObligationViolation::InvalidFrequencyScore {
                                lp_id: entry.lp_id.clone(),
                                detail: format!(
                                    "u_freq_ci [{lo}, {hi}] must be finite with 0.0 <= lo <= u_freq ({u}) <= hi"
                                ),
                            });
                        }
                    }
                }
                None => {
                    unscored += 1;
                    if entry.u_freq_ci.is_some() {
                        violations.push(ObligationViolation::InvalidFrequencyScore {
                            lp_id: entry.lp_id.clone(),
                            detail: "u_freq_ci cannot be set when u_freq is null".to_string(),
                        });
                    }
                }
            }

            if entry.sense_ambiguity_k == 0 {
                violations.push(ObligationViolation::InvalidSenseAmbiguity {
                    lp_id: entry.lp_id.clone(),
                });
            }

            validate_external_refs(&entry.lp_id, &entry.external_refs, violations);

            for tag in &entry.register_tags {
                if tag.is_empty() || tag.len() > MAX_TAG_LEN || !is_ascii_tag(tag) {
                    violations.push(ObligationViolation::InvalidScalarField {
                        field: format!("obligations[{}].register_tags", entry.lp_id),
                        detail: format!("invalid register tag `{tag}`"),
                    });
                    check_scalar_payload_markers(
                        &format!("obligations[{}].register_tags", entry.lp_id),
                        tag,
                        violations,
                    );
                }
            }

            validate_lineage(&entry.lp_id, &entry.lineage, violations);
        }

        if scored > 0 && unscored > 0 {
            violations.push(ObligationViolation::PartialFrequencyScores { scored, unscored });
            partition_inputs_ok = false;
        }

        if self.is_ratified()
            && !self.obligations.is_empty()
            && scored == 0
            && self.frequency_provenance.utility_artifact_sha256.is_none()
        {
            violations.push(ObligationViolation::MissingFrequencyEvidenceForRatified {
                detail: "ratified edition with null inline u_freq must pin frequency_provenance.utility_artifact_sha256".to_string(),
            });
        }

        // If every obligation carries a valid `u_freq`, verify the exact canonical partition.
        if !self.obligations.is_empty() && unscored == 0 && partition_inputs_ok {
            let inputs: Vec<PartitionInput> = self
                .obligations
                .iter()
                .map(|e| PartitionInput {
                    lp_id: e.lp_id.clone(),
                    kind: e.kind,
                    u_freq: e.u_freq.expect("unscored == 0 guarantees Some(u_freq)"),
                })
                .collect();
            if let Ok(expected) = partition_vocab_with_rule(&inputs, &self.tier_partition_rule) {
                for entry in &self.obligations {
                    if let Some(assign) = expected.assignments.get(&entry.lp_id) {
                        if assign.tier != entry.tier {
                            if entry.kind == LpKind::Collocation
                                && assign.tier == VocabTier::UnweightedTail
                                && entry.tier == VocabTier::Idiom
                            {
                                violations.push(ObligationViolation::PartitionPrecedenceViolation {
                                    lp_id: entry.lp_id.clone(),
                                    expected: assign.tier,
                                    actual: entry.tier,
                                    detail: "rare collocation must be assigned to unweighted_tail before idiom".to_string(),
                                });
                            } else {
                                violations.push(ObligationViolation::PartitionAssignmentMismatch {
                                    lp_id: entry.lp_id.clone(),
                                    expected: assign.tier,
                                    actual: entry.tier,
                                });
                            }
                        }
                    }
                }
            }
        }

        (
            actual_counts,
            seen_lp_ids,
            partition_inputs_ok && scored == 0,
        )
    }

    fn validate_tier_counts(
        &self,
        actual: &VocabTierCounts,
        check_unscored_quantiles: bool,
        violations: &mut Vec<ObligationViolation>,
    ) {
        let declared = &self.tier_counts;
        for tier in VocabTier::ALL {
            let d = declared.get(tier);
            let a = actual.get(tier);
            if d != a {
                violations.push(ObligationViolation::TierCountMismatch {
                    tier,
                    declared: d,
                    actual: a,
                });
            }
        }
        let declared_sum = declared.tier_sum().unwrap_or(u64::MAX);
        if declared.total_v != declared_sum || declared.total_v != actual.total_v {
            violations.push(ObligationViolation::TierTotalMismatch {
                declared_total: declared.total_v,
                declared_sum,
                actual_entries: actual.total_v,
            });
        }

        // Even when inline `u_freq` floats are omitted (e.g., pinned externally),
        // enforce the structural disjoint quantile invariants on the tier counts.
        if check_unscored_quantiles && actual.total_v > 0 {
            let rule = &self.tier_partition_rule;
            let n = actual.total_v as usize;
            let min_tail = rule.tail_quota(n) as u64;
            if actual.unweighted_tail < min_tail {
                violations.push(ObligationViolation::QuantileInvariantViolation {
                    detail: format!(
                        "unweighted_tail ({}) is below minimum tail quota ({min_tail}) for total_v={n}",
                        actual.unweighted_tail
                    ),
                });
            }
            let non_tail_colloc = self
                .obligations
                .iter()
                .filter(|e| e.tier != VocabTier::UnweightedTail && e.kind == LpKind::Collocation)
                .count() as u64;
            if actual.idiom != non_tail_colloc {
                violations.push(ObligationViolation::QuantileInvariantViolation {
                    detail: format!(
                        "idiom count ({}) must equal non-tail collocation count ({non_tail_colloc})",
                        actual.idiom
                    ),
                });
            }
            let remainder = (actual.core + actual.mid + actual.low) as usize;
            let (exp_core, exp_mid, exp_low) = rule.lexical_bucket_sizes(remainder);
            if (actual.core, actual.mid, actual.low)
                != (exp_core as u64, exp_mid as u64, exp_low as u64)
            {
                violations.push(ObligationViolation::QuantileInvariantViolation {
                    detail: format!(
                        "non-tail lexical counts (core={}, mid={}, low={}) do not match canonical split ({exp_core}, {exp_mid}, {exp_low}) for remainder={remainder}",
                        actual.core, actual.mid, actual.low
                    ),
                });
            }
        }
    }

    fn validate_expansion_register(
        &self,
        obligation_ids: &BTreeSet<String>,
        violations: &mut Vec<ObligationViolation>,
    ) {
        let mut seen = BTreeSet::new();
        for item in &self.expansion_register.items {
            if item.lp_id.is_empty()
                || item.lp_id.len() > MAX_LP_ID_LEN
                || item.lp_id.trim() != item.lp_id
                || !item.lp_id.is_ascii()
            {
                violations.push(ObligationViolation::InvalidLpId {
                    lp_id: item.lp_id.clone(),
                    detail: "expansion register lp_id must be compact non-empty ASCII".to_string(),
                });
            }
            if !seen.insert(item.lp_id.as_str()) {
                violations.push(ObligationViolation::DuplicateExpansionRegisterId {
                    lp_id: item.lp_id.clone(),
                });
            }
            if obligation_ids.contains(&item.lp_id) {
                violations.push(ObligationViolation::ObligationInExpansionRegister {
                    lp_id: item.lp_id.clone(),
                });
            }
            validate_compact_single_line(
                &format!("expansion_register[{}].reason_tag", item.lp_id),
                &item.reason_tag,
                MAX_REASON_LEN,
                violations,
            );
        }
    }
}

/// Validates a single [`SourceRightsRef`] against D12 personal-use-cataloged,
/// MIT-distributable, offline-reference, and rejected-source rules.
pub fn validate_source_rights_card(
    card: &SourceRightsRef,
    require_ratified_clearance: bool,
    violations: &mut Vec<ObligationViolation>,
) {
    if card.card_id.is_empty()
        || card.card_id.len() > MAX_SLUG_LEN
        || !is_ascii_kebab(&card.card_id)
    {
        violations.push(ObligationViolation::InvalidScalarField {
            field: format!("source_data_cards[{}].card_id", card.card_id),
            detail: "must be non-empty lowercase ASCII kebab-case".to_string(),
        });
    }
    if !is_valid_data_card_ref(&card.data_card_ref) {
        violations.push(ObligationViolation::InvalidSourceCardRef {
            card_id: card.card_id.clone(),
            detail: format!(
                "expected repo-relative `docs/data-cards/<name>.md`, got `{}`",
                card.data_card_ref
            ),
        });
    }
    if let Some(raw) = card.data_card_sha256.as_deref() {
        if let Err(detail) = normalize_sha256(raw) {
            violations.push(ObligationViolation::InvalidSha256 {
                field: format!("source_data_cards[{}].data_card_sha256", card.card_id),
                detail,
            });
        }
    }
    if let Some(raw) = card.source_sha256.as_deref() {
        if let Err(detail) = normalize_sha256(raw) {
            violations.push(ObligationViolation::InvalidSha256 {
                field: format!("source_data_cards[{}].source_sha256", card.card_id),
                detail,
            });
        }
    }

    let license_field = format!("source_data_cards[{}].license", card.card_id);
    validate_compact_single_line(&license_field, &card.license, MAX_LICENSE_LEN, violations);

    let expected_redist = card.distribution_mode == DistributionMode::MitDistributable;
    if card.mit_repo_redistributable != expected_redist {
        violations.push(ObligationViolation::RedistributableFlagMismatch {
            card_id: card.card_id.clone(),
            distribution_mode: card.distribution_mode,
            mit_repo_redistributable: card.mit_repo_redistributable,
        });
    }

    match card.distribution_mode {
        DistributionMode::MitDistributable => {
            if RESTRICTED_SOURCE_CARD_IDS.contains(&card.card_id.as_str()) {
                violations.push(
                    ObligationViolation::RestrictedSourceMarkedMitDistributable {
                        card_id: card.card_id.clone(),
                    },
                );
            }
            if is_rejected_source_card_id(&card.card_id) {
                violations.push(ObligationViolation::RejectedSourceCardProhibited {
                    card_id: card.card_id.clone(),
                });
            }
            if !card.license.trim().is_empty() && !is_mit_compatible_license(&card.license) {
                violations.push(ObligationViolation::InvalidLicenseForDistributionMode {
                    card_id: card.card_id.clone(),
                    license: card.license.clone(),
                    distribution_mode: card.distribution_mode,
                    detail: "license is not in the MIT-compatible permissive allowlist; declare `offline_reference_only`, `personal_use_cataloged`, or elect an MIT-compatible branch".to_string(),
                });
            }
        }
        DistributionMode::PersonalUseCataloged => {
            if is_rejected_source_card_id(&card.card_id) {
                violations.push(ObligationViolation::RejectedSourceCardProhibited {
                    card_id: card.card_id.clone(),
                });
            } else {
                match expected_personal_use_data_card_ref(&card.card_id) {
                    None => violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                        card_id: card.card_id.clone(),
                        detail: format!(
                            "source `{}` is not cataloged in `{LICENSING_CATALOG_REF}` for personal_use_cataloged ingestion",
                            card.card_id
                        ),
                    }),
                    Some(expected_ref) if card.data_card_ref != expected_ref => {
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: card.card_id.clone(),
                            detail: format!(
                                "data_card_ref `{}` does not match canonical `{expected_ref}` for `{}`",
                                card.data_card_ref, card.card_id
                            ),
                        });
                    }
                    Some(_) => {}
                }
            }
            if card.clearance_status == ClearanceStatus::Prohibited {
                violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                    card_id: card.card_id.clone(),
                    detail: "prohibited source cannot be ingested under personal_use_cataloged"
                        .to_string(),
                });
            }
            if card.data_card_sha256.is_none() {
                violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                    card_id: card.card_id.clone(),
                    detail: "personal_use_cataloged requires pinned data_card_sha256".to_string(),
                });
            }
            if card.source_sha256.is_none() {
                violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                    card_id: card.card_id.clone(),
                    detail: "personal_use_cataloged requires pinned source_sha256".to_string(),
                });
            }
        }
        DistributionMode::OfflineReferenceOnly => {
            if is_rejected_source_card_id(&card.card_id)
                && card.clearance_status != ClearanceStatus::Prohibited
            {
                violations.push(ObligationViolation::RejectedSourceCardProhibited {
                    card_id: card.card_id.clone(),
                });
            }
        }
    }

    if let Some(ver) = card.snapshot_version.as_deref() {
        validate_compact_single_line(
            &format!("source_data_cards[{}].snapshot_version", card.card_id),
            ver,
            MAX_SNAPSHOT_VERSION_LEN,
            violations,
        );
    }
    if let Some(notes) = card.rights_notes.as_deref() {
        validate_compact_single_line(
            &format!("source_data_cards[{}].rights_notes", card.card_id),
            notes,
            MAX_REASON_LEN,
            violations,
        );
    }

    if require_ratified_clearance {
        if card.clearance_status != ClearanceStatus::Cleared {
            violations.push(ObligationViolation::SourceClearanceBlockedForRatified {
                card_id: card.card_id.clone(),
                clearance_status: card.clearance_status,
            });
        }
        if card.source_sha256.is_none() {
            violations.push(ObligationViolation::MissingSourceSha256ForRatified {
                card_id: card.card_id.clone(),
            });
        }
    }
}

fn validate_obligation_id_and_boundary(
    entry: &VocabObligationEntry,
    ratified: bool,
    violations: &mut Vec<ObligationViolation>,
) {
    let id = entry.lp_id.as_str();
    let has_sym_prefix = id.starts_with("lp:sym:") || id.starts_with("sym.");

    if ratified && (entry.fixture_kind == FixtureKind::SymbolicFixture || has_sym_prefix) {
        violations.push(ObligationViolation::SymbolicFixtureInRatifiedEdition {
            lp_id: entry.lp_id.clone(),
        });
    }

    if (entry.fixture_kind == FixtureKind::SymbolicFixture) != has_sym_prefix {
        violations.push(ObligationViolation::SymbolicPrefixFixtureKindMismatch {
            lp_id: entry.lp_id.clone(),
            fixture_kind: entry.fixture_kind,
        });
    }

    if entry.domain != LpDomain::Vocab {
        violations.push(ObligationViolation::Row2BoundaryViolation {
            lp_id: entry.lp_id.clone(),
            detail: "domain must be `vocab` in Row 3 obligations (not `grammar`)".to_string(),
        });
    }

    if !is_vocab_kind(entry.kind) {
        violations.push(ObligationViolation::Row2BoundaryViolation {
            lp_id: entry.lp_id.clone(),
            detail: format!(
                "kind `{}` belongs to Row 2 (grammar), not Row 3 (vocab)",
                lp_kind_label(entry.kind)
            ),
        });
    }

    if id.starts_with("ext:") {
        violations.push(ObligationViolation::InvalidLpId {
            lp_id: entry.lp_id.clone(),
            detail: "unnormalized external scaffold prefix `ext:` is forbidden".to_string(),
        });
        return;
    }

    if let Some(detail) = check_row3_prefix_boundary(id) {
        violations.push(ObligationViolation::Row2BoundaryViolation {
            lp_id: entry.lp_id.clone(),
            detail,
        });
        return;
    }

    if has_sym_prefix {
        let rest = id
            .strip_prefix("lp:sym:")
            .or_else(|| id.strip_prefix("sym."))
            .unwrap_or("");
        if rest.is_empty()
            || id.len() > MAX_LP_ID_LEN
            || !rest.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
            })
        {
            violations.push(ObligationViolation::InvalidLpId {
                lp_id: entry.lp_id.clone(),
                detail: "symbolic lp_id suffix must be non-empty lowercase ASCII [a-z0-9._-]"
                    .to_string(),
            });
        }
        return;
    }

    if !is_valid_vocab_lp_id(id) {
        violations.push(ObligationViolation::InvalidLpId {
            lp_id: entry.lp_id.clone(),
            detail: "expected `lp:<lex|colloc|orth>.<stem>.<sense>` with non-empty lowercase ASCII kebab-case segments".to_string(),
        });
        check_scalar_payload_markers(&format!("obligations[{id}].lp_id"), id, violations);
        return;
    }

    let expected_prefix = match entry.kind {
        LpKind::LexemeSense => Some("lp:lex."),
        LpKind::Collocation => Some("lp:colloc."),
        LpKind::Orthography => Some("lp:orth."),
        _ => None,
    };
    if let Some(prefix) = expected_prefix {
        if !id.starts_with(prefix) {
            violations.push(ObligationViolation::LpPrefixKindMismatch {
                lp_id: entry.lp_id.clone(),
                kind: lp_kind_label(entry.kind).to_string(),
                expected_prefix: prefix.to_string(),
            });
        }
    }
}

fn check_row3_prefix_boundary(lp_id: &str) -> Option<String> {
    if lp_id.starts_with("lp:disc.") {
        return Some(
            "`lp:disc.*` (discourse) belongs to Row 2 (G / grammar), not Row 3 (V / vocab)"
                .to_string(),
        );
    }
    for prefix in ["lp:gram.", "lp:morph.", "lp:exc.", "lp:reg."] {
        if lp_id.starts_with(prefix) {
            return Some(format!(
                "`{prefix}*` belongs to Row 2 (G / grammar), not Row 3 (V / vocab)"
            ));
        }
    }
    None
}

fn is_valid_vocab_lp_id(lp_id: &str) -> bool {
    if lp_id.len() > MAX_LP_ID_LEN {
        return false;
    }
    let Some(rest) = lp_id
        .strip_prefix("lp:lex.")
        .or_else(|| lp_id.strip_prefix("lp:colloc."))
        .or_else(|| lp_id.strip_prefix("lp:orth."))
    else {
        return false;
    };
    let mut parts = rest.split('.');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(stem), Some(sense), None) => is_ascii_kebab(stem) && is_ascii_kebab(sense),
        _ => false,
    }
}

fn validate_external_refs(
    lp_id: &str,
    refs: &ExternalLexiconRefs,
    violations: &mut Vec<ObligationViolation>,
) {
    if let Some(seq) = refs.jmdict_ent_seq {
        if seq == 0 {
            violations.push(ObligationViolation::InvalidExternalRef {
                lp_id: lp_id.to_string(),
                detail: "jmdict_ent_seq must be >= 1".to_string(),
            });
        }
    }
    if refs.jmdict_sense_index.is_some() && refs.jmdict_ent_seq.is_none() {
        violations.push(ObligationViolation::InvalidExternalRef {
            lp_id: lp_id.to_string(),
            detail: "jmdict_sense_index requires jmdict_ent_seq".to_string(),
        });
    }
    if let Some(key) = &refs.sudachi_key {
        validate_morph_key(lp_id, "sudachi_key", key, violations);
    }
    if let Some(key) = &refs.unidic_key {
        validate_morph_key(lp_id, "unidic_key", key, violations);
    }
}

fn validate_morph_key(
    lp_id: &str,
    label: &str,
    key: &MorphKeyRef,
    violations: &mut Vec<ObligationViolation>,
) {
    validate_morph_token(
        &format!("obligations[{lp_id}].external_refs.{label}.lemma"),
        &key.lemma,
        violations,
    );
    if let Some(l_form) = key.l_form.as_deref() {
        validate_morph_token(
            &format!("obligations[{lp_id}].external_refs.{label}.l_form"),
            l_form,
            violations,
        );
    }
    validate_morph_token(
        &format!("obligations[{lp_id}].external_refs.{label}.pos1"),
        &key.pos1,
        violations,
    );
}

fn validate_morph_token(field: &str, value: &str, violations: &mut Vec<ObligationViolation>) {
    check_scalar_payload_markers(field, value, violations);
    let char_count = value.chars().count();
    if char_count == 0 || char_count > MAX_MORPH_TOKEN_CHARS {
        violations.push(ObligationViolation::InvalidScalarField {
            field: field.to_string(),
            detail: format!("must be 1..={MAX_MORPH_TOKEN_CHARS} Unicode scalars"),
        });
        return;
    }
    if value.chars().any(|c| c.is_control() || c.is_whitespace()) {
        violations.push(ObligationViolation::InvalidScalarField {
            field: field.to_string(),
            detail: "must not contain whitespace or control characters".to_string(),
        });
    }
    if value.chars().any(|c| SENTENCE_PUNCTUATION.contains(&c)) {
        violations.push(ObligationViolation::EmbeddedRawPayloadContent {
            path: field.to_string(),
            marker: "sentence_punctuation_in_morph_key".to_string(),
        });
    }
}

fn validate_lineage(
    lp_id: &str,
    lineage: &ObligationLineage,
    violations: &mut Vec<ObligationViolation>,
) {
    if lineage.status != LineageStatus::Active {
        violations.push(ObligationViolation::InactiveObligationInDenominator {
            lp_id: lp_id.to_string(),
            status: lineage.status,
        });
    }
    match lineage.origin {
        LineageOrigin::Created | LineageOrigin::DerivedLegacy => {
            if !lineage.parents.is_empty() {
                violations.push(ObligationViolation::InvalidLineage {
                    lp_id: lp_id.to_string(),
                    detail: "parents must be empty for `created` / `derived_legacy`".to_string(),
                });
            }
        }
        LineageOrigin::SplitFrom | LineageOrigin::MergedFrom => {
            if lineage.parents.is_empty() {
                violations.push(ObligationViolation::InvalidLineage {
                    lp_id: lp_id.to_string(),
                    detail: "parents must be non-empty for `split_from` / `merged_from`"
                        .to_string(),
                });
            }
        }
    }
    if lineage.status == LineageStatus::Active && !lineage.superseded_by.is_empty() {
        violations.push(ObligationViolation::InvalidLineage {
            lp_id: lp_id.to_string(),
            detail: "active obligation cannot declare superseded_by".to_string(),
        });
    }
    if lineage.status == LineageStatus::MergedInto && lineage.superseded_by.is_empty() {
        violations.push(ObligationViolation::InvalidLineage {
            lp_id: lp_id.to_string(),
            detail: "merged_into obligation must declare superseded_by".to_string(),
        });
    }
    if lineage.status != LineageStatus::Active
        && lineage
            .retired_reason
            .as_deref()
            .is_none_or(|r| r.trim().is_empty())
    {
        violations.push(ObligationViolation::InvalidLineage {
            lp_id: lp_id.to_string(),
            detail: "non-active obligation requires retired_reason".to_string(),
        });
    }
    if let Some(reason) = lineage.retired_reason.as_deref() {
        validate_compact_single_line(
            &format!("obligations[{lp_id}].lineage.retired_reason"),
            reason,
            MAX_REASON_LEN,
            violations,
        );
    }
}

fn validate_staging_inventory_snapshot(
    snap: &StagingInventorySnapshot,
    violations: &mut Vec<ObligationViolation>,
) {
    if snap.rubric_points != 0 {
        violations.push(ObligationViolation::InvalidStagingInventorySnapshot {
            detail: format!(
                "staging_inventory_snapshot.rubric_points must be 0, got {}",
                snap.rubric_points
            ),
        });
    }
    validate_compact_single_line(
        "staging_inventory_snapshot.source_schema",
        &snap.source_schema,
        MAX_SLUG_LEN,
        violations,
    );
    if let Err(detail) = normalize_sha256(&snap.source_inventory_sha256) {
        violations.push(ObligationViolation::InvalidSha256 {
            field: "staging_inventory_snapshot.source_inventory_sha256".to_string(),
            detail,
        });
    }
    if let Some(raw) = snap.blueprint_sha256.as_deref() {
        if let Err(detail) = normalize_sha256(raw) {
            violations.push(ObligationViolation::InvalidSha256 {
                field: "staging_inventory_snapshot.blueprint_sha256".to_string(),
                detail,
            });
        }
    }
    validate_compact_single_line(
        "staging_inventory_snapshot.note",
        &snap.note,
        MAX_REASON_LEN,
        violations,
    );

    let status_sum = snap
        .vocab_authored
        .saturating_add(snap.vocab_owed_canonical)
        .saturating_add(snap.vocab_owed_alt_confusable_only)
        .saturating_add(snap.vocab_owed_retired_crosswalk_only);
    if status_sum != snap.vocab_domain_total {
        violations.push(ObligationViolation::InvalidStagingInventorySnapshot {
            detail: format!(
                "vocab status counts sum ({status_sum}) != vocab_domain_total ({})",
                snap.vocab_domain_total
            ),
        });
    }
    let kind_sum = snap
        .vocab_lex_count
        .saturating_add(snap.vocab_colloc_count)
        .saturating_add(snap.vocab_orth_count);
    if kind_sum != snap.vocab_domain_total {
        violations.push(ObligationViolation::InvalidStagingInventorySnapshot {
            detail: format!(
                "vocab prefix counts sum ({kind_sum}) != vocab_domain_total ({})",
                snap.vocab_domain_total
            ),
        });
    }
    let disc_sum = snap
        .excluded_discourse_authored
        .saturating_add(snap.excluded_discourse_owed);
    if disc_sum != snap.excluded_discourse_row2_total {
        violations.push(ObligationViolation::InvalidStagingInventorySnapshot {
            detail: format!(
                "excluded discourse counts sum ({disc_sum}) != excluded_discourse_row2_total ({})",
                snap.excluded_discourse_row2_total
            ),
        });
    }
}

fn validate_compact_single_line(
    field: &str,
    value: &str,
    max_len: usize,
    violations: &mut Vec<ObligationViolation>,
) {
    check_scalar_payload_markers(field, value, violations);
    if value.is_empty() || value.trim() != value || value.len() > max_len {
        violations.push(ObligationViolation::InvalidScalarField {
            field: field.to_string(),
            detail: format!(
                "must be trimmed, non-empty, and <= {max_len} bytes (got {} bytes)",
                value.len()
            ),
        });
    }
    if value
        .chars()
        .any(|c| c.is_control() || matches!(c, '\n' | '\r' | '\t'))
    {
        violations.push(ObligationViolation::InvalidScalarField {
            field: field.to_string(),
            detail: "must be single-line without control characters or tabs".to_string(),
        });
    }
}

fn scan_value_recursive(
    value: &serde_json::Value,
    path: &str,
    violations: &mut Vec<ObligationViolation>,
) {
    match value {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let child_path = format!("{path}.{k}");
                let lower = k.to_ascii_lowercase();
                if FORBIDDEN_PAYLOAD_KEYS.contains(&lower.as_str()) {
                    violations.push(ObligationViolation::EmbeddedRawPayloadField {
                        path: child_path,
                        key: k.clone(),
                    });
                    continue;
                }
                scan_value_recursive(v, &child_path, violations);
            }
        }
        serde_json::Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                scan_value_recursive(item, &format!("{path}[{idx}]"), violations);
            }
        }
        serde_json::Value::String(s) => {
            check_scalar_payload_markers(path, s, violations);
        }
        _ => {}
    }
}

fn check_scalar_payload_markers(
    path: &str,
    value: &str,
    violations: &mut Vec<ObligationViolation>,
) {
    let lower = value.to_ascii_lowercase();
    for marker in FORBIDDEN_PAYLOAD_MARKERS {
        if lower.contains(marker) {
            violations.push(ObligationViolation::EmbeddedRawPayloadContent {
                path: path.to_string(),
                marker: (*marker).to_string(),
            });
        }
    }
}

fn is_valid_data_card_ref(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\\') || !raw.starts_with("docs/data-cards/") {
        return false;
    }
    if !raw.ends_with(".md") || raw == "docs/data-cards/.md" {
        return false;
    }
    let path = Path::new(raw);
    let mut normal_count = 0usize;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => normal_count += 1,
            _ => return false,
        }
    }
    normal_count == 3
}

fn is_ascii_kebab(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && !s.ends_with('-')
        && !s.contains("--")
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn is_ascii_snake(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('_')
        && !s.ends_with('_')
        && !s.contains("__")
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn is_ascii_tag(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
}

fn lp_kind_label(kind: LpKind) -> &'static str {
    match kind {
        LpKind::Grammar => "grammar",
        LpKind::LexemeSense => "lexeme_sense",
        LpKind::MorphologyRule => "morphology_rule",
        LpKind::LexicalException => "lexical_exception",
        LpKind::RegisterChoice => "register_choice",
        LpKind::Discourse => "discourse",
        LpKind::Collocation => "collocation",
        LpKind::Orthography => "orthography",
    }
}

fn cmp_f64_total(a: f64, b: f64) -> Ordering {
    normalize_zero(a).total_cmp(&normalize_zero(b))
}

fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

fn record_assignment(
    assignments: &mut BTreeMap<String, PartitionAssignment>,
    buckets: &mut BTreeMap<VocabTier, BTreeSet<String>>,
    counts: &mut VocabTierCounts,
    lp_id: String,
    tier: VocabTier,
) {
    let is_tail = tier == VocabTier::UnweightedTail;
    buckets.entry(tier).or_default().insert(lp_id.clone());
    counts.increment(tier);
    assignments.insert(
        lp_id.clone(),
        PartitionAssignment {
            lp_id,
            tier,
            is_tail,
        },
    );
}

fn format_violations_summary(violations: &[ObligationViolation]) -> String {
    const MAX_SHOWN: usize = 5;
    let shown: Vec<String> = violations
        .iter()
        .take(MAX_SHOWN)
        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| format!("{v:?}")))
        .collect();
    if violations.len() > MAX_SHOWN {
        format!(
            "{} (+{} more)",
            shown.join("; "),
            violations.len() - MAX_SHOWN
        )
    } else {
        shown.join("; ")
    }
}
