//! Row 2 (`G`, 12.00 pts) grammar, morphology, lexical-exception, register, and
//! discourse obligation schema, equal-band 6-subgate stratification contract,
//! Row 2/Row 3 domain boundary guard, morphology-skeleton & legacy-crosswalk
//! accountability, and MIT rights-provenance validator
//! (`kotogram-grammar-obligations/v1`).
//!
//! All types and validators in this module are pure-Rust, deterministic
//! (`BTreeMap`/`BTreeSet`, integer arithmetic only — no floats), and free of
//! hidden wall-clock reads or network I/O. Filesystem loading is limited to
//! explicit boundary helpers (`load_grammar_obligations_file`,
//! `verify_grammar_source_data_cards_on_disk`, and
//! `verify_grammar_repo_refs_on_disk`).
//!
//! Zero third-party corpus payloads, legacy YAML examples/writeups/matchers, or
//! learner-facing Japanese prose belong in this schema: every struct uses
//! `#[serde(deny_unknown_fields)]`, raw JSON is pre-scanned for forbidden
//! payload keys (including gender-stereotype fields) and dump markers before
//! strict deserialization, and external sources must declare a license and
//! [`DistributionMode`] referencing `docs/data-cards/<name>.md`.

use crate::error::CorpusError;
use crate::obligations::{
    is_mit_compatible_license, is_unratified_edition_id, is_vocab_kind,
    scan_json_for_embedded_payloads, BandStatus, ClearanceStatus, DistributionMode, EditionStatus,
    ExpansionRegister, LineageOrigin, LineageStatus, LpDomain, ObligationBand, ObligationLineage,
    ObligationViolation, SourceRightsRef,
};
use kg_contracts::{
    normalize_sha256, FixtureKind, HardCapKind, HardCapSignal, LpKind, SubgateId,
    LEGACY_YAML_DENOMINATOR,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path};

/// Canonical schema identifier for Row 2 grammar obligation manifests.
pub const GRAMMAR_OBLIGATIONS_SCHEMA: &str = "kotogram-grammar-obligations/v1";

/// Canonical version identifier for the Row 2 equal-band 6-subgate contract.
pub const GRAMMAR_STRATIFICATION_RULE_VERSION: &str = "equal-band-macro-v1";

/// Canonical schema identifier for `morphology-lp-skeleton.json`.
pub const MORPH_SKELETON_SCHEMA: &str = "kotogram-morph-lp-skeleton/v1";

/// Canonical schema identifier for `g-crosswalk.json`.
pub const LEGACY_CROSSWALK_G_SCHEMA: &str = "kotogram-edition-crosswalk-g/v1";

/// Canonical schema identifier for the non-scoring Row 2 staged snapshot block.
pub const STAGED_GRAMMAR_INVENTORY_SCHEMA: &str = "kotogram-row2-staged-grammar-inventory/v1";

/// Number of equal-weight Row 2 subgates (`N5, N4, N3, N2, N1, cross_extra`).
pub const GRAMMAR_SUBGATE_COUNT: u8 = 6;

/// Exact centipoint weight per Row 2 subgate (`2.00 pts = 200 cp`).
pub const GRAMMAR_STRATUM_WEIGHT_CP: u64 = 200;

/// Exact total centipoint weight for Row 2 (`12.00 pts = 1200 cp`).
pub const GRAMMAR_ROW_TOTAL_CP: u64 = 1_200;

/// Provisional blind-audit defect ceiling in basis points (`100` = `1.00%`).
pub const BLIND_AUDIT_DEFECT_CAP_BPS: u16 = 100;

/// Hard-cap score applied when a mandatory blind-sample audit is pending.
pub const PENDING_BLIND_AUDIT_CAP_SCORE: u8 = 99;

/// Fixed legacy grammar YAML denominator (`1,374`, matching `kg-contracts`).
pub const LEGACY_GRAMMAR_DENOMINATOR: u64 = LEGACY_YAML_DENOMINATOR;
pub const LEGACY_JLPT_N5: u64 = 217;
pub const LEGACY_JLPT_N4: u64 = 238;
pub const LEGACY_JLPT_N3: u64 = 393;
pub const LEGACY_JLPT_N2: u64 = 305;
pub const LEGACY_JLPT_N1: u64 = 221;

/// Canonical morphology-grid skeleton counts (`morphology-lp-skeleton.json`).
///
/// The `262` skeleton IDs split into `256` Row 2 (`domain: grammar`) IDs and
/// `6` Row 3 (`domain: vocab`, `lp:orth.*`) IDs across `38` families and `12`
/// audited sections of `docs/spec/morphology-grid.md`. The `352` unique
/// `morph:*` cell IDs split into `346` grammar-domain cells and `6`
/// orthography-domain cells.
pub const MORPH_SKELETON_TOTAL_LPS: u64 = 262;
pub const MORPH_SKELETON_ROW2_GRAMMAR_LPS: u64 = 256;
pub const MORPH_SKELETON_ROW3_ORTHOGRAPHY_LPS: u64 = 6;
pub const MORPH_SKELETON_TOTAL_CELLS: u64 = 352;
pub const MORPH_SKELETON_ROW2_GRAMMAR_CELLS: u64 = 346;
pub const MORPH_SKELETON_ROW3_ORTHOGRAPHY_CELLS: u64 = 6;
pub const MORPH_SKELETON_FAMILY_COUNT: u64 = 38;
pub const MORPH_GRID_SECTIONS_COUNT: u64 = 12;

/// Canonical repo-relative path to the morphology-grid specification.
pub const MORPH_GRID_SPEC_REF: &str = "docs/spec/morphology-grid.md";

const MAX_LP_ID_LEN: usize = 128;
const MAX_SLUG_LEN: usize = 128;
const MAX_MORPH_CELL_LEN: usize = 128;
const MAX_FAMILY_LEN: usize = 64;
const MAX_TAG_LEN: usize = 64;
const MAX_LICENSE_LEN: usize = 128;
const MAX_SNAPSHOT_VERSION_LEN: usize = 128;
const MAX_REASON_LEN: usize = 256;

/// Data-card IDs known to be prohibited or restricted (non-MIT / ShareAlike /
/// non-commercial / legacy source) that MUST NEVER use `mit_distributable`.
const RESTRICTED_SOURCE_CARD_IDS: &[&str] = &[
    "bunpro-jp",
    "dojg",
    "edrdg-jmdict",
    "jawiki-ja",
    "jpf-jf-standard-irodori",
    "legacy-prior-grammar-yaml",
    "ninjal-bccwj",
    "ninjal-cejc",
    "tatoeba-tanaka",
    "tatoeba-tanaka-rejected",
];

/// Additional Row 2 object keys rejected on top of `obligations`'s raw-JSON
/// payload scanner (legacy grammar fields, Irodori dumps, and forbidden binary
/// gender-stereotype fields per `docs/spec/lp-schema.md` §3.7).
const EXTRA_FORBIDDEN_PAYLOAD_KEYS: &[&str] = &[
    "bunpro_text",
    "bunpro_url",
    "competing_grammar",
    "dojg_text",
    "female_only",
    "irodori_dialogue",
    "irodori_pdf",
    "learn_before",
    "male_only",
    "matcher_enforce_examples",
    "men_only",
    "speaker_gender",
    "women_only",
    "writeup",
    "writeups",
];

/// Register tags prohibited by `docs/spec/lp-schema.md` §3.7.
const FORBIDDEN_REGISTER_TAGS: &[&str] = &[
    "female_only",
    "male_only",
    "men_only",
    "speaker_gender",
    "women_only",
];

/// Substring markers (ASCII case-insensitive) indicating embedded raw dump
/// payloads in scalar strings.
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

/// Canonical Row 2 grammar obligation unit (`docs/spec/lp-schema.md` §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarCanonicalUnit {
    /// Independent productive choice with distinct error-transfer / cue conditions.
    ProductiveChoiceContrast,
}

/// The six equal-weight Row 2 (`G`) subgate strata (`6 * 200 cp = 1200 cp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarStratum {
    N5,
    N4,
    N3,
    N2,
    N1,
    CrossExtra,
}

impl GrammarStratum {
    /// All six Row 2 strata in canonical scorecard order.
    pub const ALL: [Self; 6] = [
        Self::N5,
        Self::N4,
        Self::N3,
        Self::N2,
        Self::N1,
        Self::CrossExtra,
    ];

    /// Maps this stratum to its canonical `kg-contracts` Row 2 [`SubgateId`].
    pub const fn subgate_id(self) -> SubgateId {
        match self {
            Self::N5 => SubgateId::Row2GrammarN5,
            Self::N4 => SubgateId::Row2GrammarN4,
            Self::N3 => SubgateId::Row2GrammarN3,
            Self::N2 => SubgateId::Row2GrammarN2,
            Self::N1 => SubgateId::Row2GrammarN1,
            Self::CrossExtra => SubgateId::Row2GrammarCrossExtra,
        }
    }

    /// Returns this stratum's exact centipoint weight from `kg-contracts`.
    pub fn weight_cp(self) -> u64 {
        self.subgate_id().spec().max_points_cp
    }

    /// Maps an [`ObligationBand`] to its canonical Row 2 [`GrammarStratum`].
    pub const fn from_band(band: ObligationBand) -> Self {
        match band {
            ObligationBand::N5 => Self::N5,
            ObligationBand::N4 => Self::N4,
            ObligationBand::N3 => Self::N3,
            ObligationBand::N2 => Self::N2,
            ObligationBand::N1 => Self::N1,
            ObligationBand::Cross | ObligationBand::Unbanded | ObligationBand::Unestimated => {
                Self::CrossExtra
            }
        }
    }

    /// Canonical snake_case wire label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::N5 => "n5",
            Self::N4 => "n4",
            Self::N3 => "n3",
            Self::N2 => "n2",
            Self::N1 => "n1",
            Self::CrossExtra => "cross_extra",
        }
    }
}

impl fmt::Display for GrammarStratum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Returns the total Row 2 subgate weight in centipoints straight from `kg-contracts`.
pub fn row2_total_weight_cp() -> u64 {
    GrammarStratum::ALL
        .into_iter()
        .map(GrammarStratum::weight_cp)
        .sum()
}

/// Parameters pinning the Row 2 equal-band 6-subgate macro-average rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratificationRule {
    pub version: String,
    pub stratum_count: u8,
    pub points_per_stratum_cp: u64,
    pub total_points_cp: u64,
    pub blind_audit_defect_cap_bps: u16,
    pub pending_blind_audit_cap: u8,
}

impl Default for StratificationRule {
    fn default() -> Self {
        Self {
            version: GRAMMAR_STRATIFICATION_RULE_VERSION.to_string(),
            stratum_count: GRAMMAR_SUBGATE_COUNT,
            points_per_stratum_cp: GRAMMAR_STRATUM_WEIGHT_CP,
            total_points_cp: GRAMMAR_ROW_TOTAL_CP,
            blind_audit_defect_cap_bps: BLIND_AUDIT_DEFECT_CAP_BPS,
            pending_blind_audit_cap: PENDING_BLIND_AUDIT_CAP_SCORE,
        }
    }
}

impl StratificationRule {
    /// Returns the canonical `equal-band-macro-v1` stratification rule.
    pub fn canonical() -> Self {
        Self::default()
    }
}

/// Exact counts across the six pairwise-disjoint Row 2 subgate strata.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarStratumCounts {
    pub n5: u64,
    pub n4: u64,
    pub n3: u64,
    pub n2: u64,
    pub n1: u64,
    pub cross_extra: u64,
    pub total_g: u64,
}

impl GrammarStratumCounts {
    /// Returns the checked sum of the six stratum counts.
    pub fn stratum_sum(&self) -> Option<u64> {
        self.n5
            .checked_add(self.n4)?
            .checked_add(self.n3)?
            .checked_add(self.n2)?
            .checked_add(self.n1)?
            .checked_add(self.cross_extra)
    }

    /// Returns the count for a specific [`GrammarStratum`].
    pub const fn get(&self, stratum: GrammarStratum) -> u64 {
        match stratum {
            GrammarStratum::N5 => self.n5,
            GrammarStratum::N4 => self.n4,
            GrammarStratum::N3 => self.n3,
            GrammarStratum::N2 => self.n2,
            GrammarStratum::N1 => self.n1,
            GrammarStratum::CrossExtra => self.cross_extra,
        }
    }

    fn increment(&mut self, stratum: GrammarStratum) {
        match stratum {
            GrammarStratum::N5 => self.n5 += 1,
            GrammarStratum::N4 => self.n4 += 1,
            GrammarStratum::N3 => self.n3 += 1,
            GrammarStratum::N2 => self.n2 += 1,
            GrammarStratum::N1 => self.n1 += 1,
            GrammarStratum::CrossExtra => self.cross_extra += 1,
        }
        self.total_g += 1;
    }
}

/// Exact counts across the five Row 2 (`domain: grammar`) [`LpKind`] variants.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarKindCounts {
    pub grammar: u64,
    pub morphology_rule: u64,
    pub lexical_exception: u64,
    pub register_choice: u64,
    pub discourse: u64,
}

impl GrammarKindCounts {
    /// Returns the checked sum across all five Row 2 kinds.
    pub fn sum(&self) -> Option<u64> {
        self.grammar
            .checked_add(self.morphology_rule)?
            .checked_add(self.lexical_exception)?
            .checked_add(self.register_choice)?
            .checked_add(self.discourse)
    }

    /// Returns the count for a Row 2 [`LpKind`], or `None` for Row 3 kinds.
    pub const fn get(&self, kind: LpKind) -> Option<u64> {
        match kind {
            LpKind::Grammar => Some(self.grammar),
            LpKind::MorphologyRule => Some(self.morphology_rule),
            LpKind::LexicalException => Some(self.lexical_exception),
            LpKind::RegisterChoice => Some(self.register_choice),
            LpKind::Discourse => Some(self.discourse),
            LpKind::LexemeSense | LpKind::Collocation | LpKind::Orthography => None,
        }
    }

    fn increment(&mut self, kind: LpKind) {
        match kind {
            LpKind::Grammar => self.grammar += 1,
            LpKind::MorphologyRule => self.morphology_rule += 1,
            LpKind::LexicalException => self.lexical_exception += 1,
            LpKind::RegisterChoice => self.register_choice += 1,
            LpKind::Discourse => self.discourse += 1,
            LpKind::LexemeSense | LpKind::Collocation | LpKind::Orthography => {}
        }
    }
}

/// Five-band JLPT breakdown matching the fixed `1,374` legacy YAML denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JlptFiveBandCounts {
    pub n5: u64,
    pub n4: u64,
    pub n3: u64,
    pub n2: u64,
    pub n1: u64,
}

impl JlptFiveBandCounts {
    /// Canonical legacy YAML five-band counts (`217+238+393+305+221 = 1374`).
    pub const fn legacy_canonical() -> Self {
        Self {
            n5: LEGACY_JLPT_N5,
            n4: LEGACY_JLPT_N4,
            n3: LEGACY_JLPT_N3,
            n2: LEGACY_JLPT_N2,
            n1: LEGACY_JLPT_N1,
        }
    }

    /// Returns the checked sum across `N5..N1`.
    pub fn sum(&self) -> Option<u64> {
        self.n5
            .checked_add(self.n4)?
            .checked_add(self.n3)?
            .checked_add(self.n2)?
            .checked_add(self.n1)
    }
}

/// Accountability summary against `morphology-lp-skeleton.json` (`262` total
/// canonical IDs = `256` Row 2 grammar + `6` Row 3 `lp:orth.*` vocab).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphologySkeletonCoverage {
    pub source_schema: String,
    pub source_skeleton_sha256: String,
    pub morph_grid_spec_ref: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morph_grid_spec_sha256: Option<String>,
    pub family_count: u64,
    pub grid_sections_audited: u64,
    pub skeleton_total_lps: u64,
    pub row2_grammar_lps: u64,
    pub excluded_row3_orthography_lps: u64,
    pub skeleton_total_cells: u64,
    pub row2_grammar_cells: u64,
    pub excluded_row3_orthography_cells: u64,
    pub covered_row2_lps: u64,
    pub deferred_row2_lps: u64,
    pub covered_row2_cells: u64,
    pub reconciliation_pending_grammar_lps: u64,
}

/// Accountability summary against `g-crosswalk.json` (`1,374` legacy YAML files)
/// and committed `data/dispositions/<batch>.json` manifests.
///
/// Legacy disposition credit is scored solely under Row 1 (not Row 2); this
/// block prevents silent drops when building Row 2 (`G`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyCrosswalkAccountability {
    pub source_schema: String,
    pub source_crosswalk_sha256: String,
    pub total_legacy_yaml_files: u64,
    pub legacy_by_jlpt: JlptFiveBandCounts,
    pub refined_grammar_files: u64,
    pub refined_hybrid_g_and_v_files: u64,
    pub refined_vocab_files: u64,
    pub candidate_g_family_count: u64,
    pub v_crosslink_seed_count: u64,
    pub near_duplicate_headword_groups: u64,
    pub near_duplicate_headword_files: u64,
    pub extra_morphological_overlap_groups: u64,
    pub planned_splits_genuine: u64,
    pub planned_splits_register_only: u64,
    pub planned_md_leads: u64,
    pub sources_bunpro_jp_url: u64,
    pub sources_local_dojg_path: u64,
    pub sources_unsourced: u64,
    pub speaker_gender_stereotype_files: u64,
    pub linked_legacy_files_in_manifest: u64,
    pub committed_disposition_batches: Vec<String>,
    pub dispositioned_files_accepted: u64,
    pub dispositioned_files_quarantined: u64,
    pub dispositioned_files_excluded_approved: u64,
    pub required_import_total: u64,
    pub strict_imported_complete: u64,
}

/// SHA-256-pinned summary of one committed `data/staged/<pack>/lp-graph.json`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedPackRef {
    pub pack_id: String,
    pub lp_graph_ref: String,
    pub lp_graph_sha256: String,
    pub total_nodes: u64,
    pub grammar_domain_nodes: u64,
    pub vocab_domain_nodes: u64,
}

/// Non-scoring informational snapshot of committed `data/staged/*/lp-graph.json`
/// while `obligations` stays empty and unratified.
///
/// Counts here are never treated as ratified `G` denominators or rubric credit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarStagingInventorySnapshot {
    pub source_schema: String,
    pub rubric_points: u64,
    pub packs: Vec<StagedPackRef>,
    pub unique_total_nodes: u64,
    pub cross_pack_overlap_nodes: u64,
    pub grammar_domain_total: u64,
    pub grammar_by_kind: GrammarKindCounts,
    pub grammar_by_stratum: GrammarStratumCounts,
    pub excluded_vocab_row3_total: u64,
    pub overlap_with_morph_skeleton_lps: u64,
    pub staged_nodes_with_morph_refs: u64,
    pub staged_unique_morph_cells: u64,
    pub staged_unique_legacy_sha256s: u64,
    pub id_reconciliation_pending_count: u64,
    pub note: String,
}

fn default_fixture_kind() -> FixtureKind {
    FixtureKind::Production
}

/// One Row 2 (`G`) grammar, morphology, exception, register, or discourse obligation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarObligationEntry {
    pub lp_id: String,
    pub slug: String,
    pub domain: LpDomain,
    pub kind: LpKind,
    #[serde(default = "default_fixture_kind")]
    pub fixture_kind: FixtureKind,
    pub estimated_jlpt_band: ObligationBand,
    pub band_status: BandStatus,
    pub stratum: GrammarStratum,
    #[serde(default)]
    pub morphology_refs: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morph_skeleton_lp_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morph_family: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub legacy_source_sha256s: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_g_family_id: Option<String>,
    #[serde(default)]
    pub is_tail: bool,
    #[serde(default)]
    pub register_tags: BTreeSet<String>,
    #[serde(default)]
    pub lineage: ObligationLineage,
}

/// Top-level `kotogram-grammar-obligations/v1` manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarObligationsManifest {
    pub schema: String,
    pub edition_status: EditionStatus,
    pub edition_id: String,
    pub edition_digest: Option<String>,
    pub rubric_eligible: bool,
    pub canonical_unit: GrammarCanonicalUnit,
    pub stratification_rule: StratificationRule,
    pub source_data_cards: Vec<SourceRightsRef>,
    pub stratum_counts: GrammarStratumCounts,
    pub kind_counts: GrammarKindCounts,
    pub morphology_skeleton: MorphologySkeletonCoverage,
    pub legacy_crosswalk: LegacyCrosswalkAccountability,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staging_inventory_snapshot: Option<GrammarStagingInventorySnapshot>,
    pub obligations: Vec<GrammarObligationEntry>,
    pub expansion_register: ExpansionRegister,
}

/// Result of auditing a manifest against explicit sets of required Row 2
/// morphology-skeleton LP IDs and `morph:*` cell IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MorphCoverageAudit {
    pub required_lp_count: usize,
    pub covered_lp_ids: BTreeSet<String>,
    pub missing_lp_ids: BTreeSet<String>,
    pub unknown_lp_ids: BTreeSet<String>,
    pub required_cell_count: usize,
    pub covered_cells: BTreeSet<String>,
    pub missing_cells: BTreeSet<String>,
    pub unknown_cells: BTreeSet<String>,
}

/// Structured validation failure reported by [`GrammarObligationsManifest::validate`]
/// or [`parse_and_validate_grammar_obligations_json`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum GrammarObligationViolation {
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
    InvalidStratificationRule {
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
    Row3BoundaryViolation {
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
    StratumBandMismatch {
        lp_id: String,
        band: ObligationBand,
        expected: GrammarStratum,
        actual: GrammarStratum,
    },
    UnestimatedBandInRatifiedEdition {
        lp_id: String,
    },
    InvalidMorphCellRef {
        lp_id: String,
        cell_id: String,
    },
    InvalidMorphSkeletonRef {
        lp_id: String,
        detail: String,
    },
    DuplicateMorphSkeletonLpClaim {
        skeleton_lp_id: String,
        lp_ids: Vec<String>,
    },
    ForbiddenRegisterTag {
        lp_id: String,
        tag: String,
    },
    InvalidLineage {
        lp_id: String,
        detail: String,
    },
    InactiveObligationInDenominator {
        lp_id: String,
        status: LineageStatus,
    },
    StratumCountMismatch {
        stratum: GrammarStratum,
        declared: u64,
        actual: u64,
    },
    StratumTotalMismatch {
        declared_total: u64,
        declared_sum: u64,
        actual_entries: u64,
    },
    KindCountMismatch {
        kind: String,
        declared: u64,
        actual: u64,
    },
    MorphSkeletonCoverageMismatch {
        detail: String,
    },
    LegacyCrosswalkMismatch {
        detail: String,
    },
    InvalidRepoRef {
        field: String,
        detail: String,
    },
    InvalidStagingInventorySnapshot {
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
        strata: Vec<GrammarStratum>,
    },
    MissingLpIdFromPartition {
        lp_id: String,
    },
    UnknownLpIdInPartition {
        lp_id: String,
        stratum: GrammarStratum,
    },
}

impl GrammarObligationViolation {
    /// Returns `true` if this violation represents a third-party rights,
    /// licensing, or embedded raw-payload breach triggering `cap 59` (F).
    pub const fn is_rights_or_payload_violation(&self) -> bool {
        matches!(
            self,
            Self::InvalidLicenseForDistributionMode { .. }
                | Self::RedistributableFlagMismatch { .. }
                | Self::RestrictedSourceMarkedMitDistributable { .. }
                | Self::EmbeddedRawPayloadField { .. }
                | Self::EmbeddedRawPayloadContent { .. }
        )
    }
}

/// Deterministic summary produced by validating a [`GrammarObligationsManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarValidationReport {
    pub valid: bool,
    pub edition_status: EditionStatus,
    pub rubric_eligible: bool,
    pub manifest_digest: String,
    pub stratum_counts: GrammarStratumCounts,
    pub kind_counts: GrammarKindCounts,
    pub covered_skeleton_lps: u64,
    pub covered_morph_cells: u64,
    pub linked_legacy_files: u64,
    pub active_caps: Vec<HardCapSignal>,
    pub violations: Vec<GrammarObligationViolation>,
}

/// Returns `true` if `kind` belongs to Row 2 (`domain: "grammar"`).
pub const fn is_grammar_kind(kind: LpKind) -> bool {
    matches!(
        kind,
        LpKind::Grammar
            | LpKind::MorphologyRule
            | LpKind::LexicalException
            | LpKind::RegisterChoice
            | LpKind::Discourse
    )
}

/// Returns the canonical `lp:<prefix>.` required for a Row 2 [`LpKind`].
pub const fn expected_grammar_prefix(kind: LpKind) -> Option<&'static str> {
    match kind {
        LpKind::Grammar => Some("lp:gram."),
        LpKind::MorphologyRule => Some("lp:morph."),
        LpKind::LexicalException => Some("lp:exc."),
        LpKind::RegisterChoice => Some("lp:reg."),
        LpKind::Discourse => Some("lp:disc."),
        LpKind::LexemeSense | LpKind::Collocation | LpKind::Orthography => None,
    }
}

/// Returns `true` if `cell_id` matches `morph:<class>:<slot>` (2+ lowercase
/// ASCII `[a-z0-9_-]+` segments after `morph:`).
pub fn is_valid_morph_cell_id(cell_id: &str) -> bool {
    if cell_id.len() > MAX_MORPH_CELL_LEN {
        return false;
    }
    let Some(rest) = cell_id.strip_prefix("morph:") else {
        return false;
    };
    let mut count = 0usize;
    for seg in rest.split(':') {
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
        {
            return false;
        }
        count += 1;
    }
    count >= 2
}

/// Verifies that `buckets` form a strict pairwise-disjoint exact cover of `universe`
/// across the six Row 2 strata.
pub fn verify_disjoint_strata(
    universe: &BTreeSet<String>,
    buckets: &BTreeMap<GrammarStratum, Vec<String>>,
) -> Vec<GrammarObligationViolation> {
    let mut occurrences: BTreeMap<&str, Vec<GrammarStratum>> = BTreeMap::new();
    for (&stratum, ids) in buckets {
        for id in ids {
            occurrences.entry(id.as_str()).or_default().push(stratum);
        }
    }

    let mut violations = Vec::new();
    for (id, mut strata) in occurrences {
        if strata.len() > 1 {
            strata.sort();
            violations.push(GrammarObligationViolation::DoubleCountedLpId {
                lp_id: id.to_string(),
                strata: strata.clone(),
            });
        }
        if !universe.contains(id) {
            for stratum in strata {
                violations.push(GrammarObligationViolation::UnknownLpIdInPartition {
                    lp_id: id.to_string(),
                    stratum,
                });
            }
        }
    }

    for id in universe {
        let present = buckets
            .values()
            .any(|ids| ids.iter().any(|candidate| candidate == id));
        if !present {
            violations
                .push(GrammarObligationViolation::MissingLpIdFromPartition { lp_id: id.clone() });
        }
    }

    violations.sort();
    violations.dedup();
    violations
}

/// Audits `manifest`'s declared `morph_skeleton_lp_id` and `morphology_refs`
/// coverage against explicit required Row 2 skeleton ID and `morph:*` cell sets.
pub fn audit_morphology_skeleton_coverage(
    manifest: &GrammarObligationsManifest,
    required_skeleton_ids: &BTreeSet<String>,
    required_cells: &BTreeSet<String>,
) -> MorphCoverageAudit {
    let declared_lps: BTreeSet<String> = manifest
        .obligations
        .iter()
        .filter_map(|e| e.morph_skeleton_lp_id.clone())
        .collect();
    let declared_cells: BTreeSet<String> = manifest
        .obligations
        .iter()
        .flat_map(|e| e.morphology_refs.iter().cloned())
        .collect();

    MorphCoverageAudit {
        required_lp_count: required_skeleton_ids.len(),
        covered_lp_ids: declared_lps
            .intersection(required_skeleton_ids)
            .cloned()
            .collect(),
        missing_lp_ids: required_skeleton_ids
            .difference(&declared_lps)
            .cloned()
            .collect(),
        unknown_lp_ids: declared_lps
            .difference(required_skeleton_ids)
            .cloned()
            .collect(),
        required_cell_count: required_cells.len(),
        covered_cells: declared_cells
            .intersection(required_cells)
            .cloned()
            .collect(),
        missing_cells: required_cells
            .difference(&declared_cells)
            .cloned()
            .collect(),
        unknown_cells: declared_cells.difference(required_cells).cloned().collect(),
    }
}

/// Pre-scans a raw `serde_json::Value` for forbidden licensed-payload keys,
/// gender-stereotype fields, and dump markers, reusing the Row 3 payload
/// scanner in `crate::obligations`.
pub fn scan_grammar_json_for_embedded_payloads(
    value: &serde_json::Value,
) -> Vec<GrammarObligationViolation> {
    let mut violations: Vec<GrammarObligationViolation> = scan_json_for_embedded_payloads(value)
        .into_iter()
        .filter_map(|v| match v {
            ObligationViolation::EmbeddedRawPayloadField { path, key } => {
                Some(GrammarObligationViolation::EmbeddedRawPayloadField { path, key })
            }
            ObligationViolation::EmbeddedRawPayloadContent { path, marker } => {
                Some(GrammarObligationViolation::EmbeddedRawPayloadContent { path, marker })
            }
            _ => None,
        })
        .collect();
    scan_extra_keys_recursive(value, "$", &mut violations);
    violations.sort();
    violations.dedup();
    violations
}

/// Parses a `kotogram-grammar-obligations/v1` JSON document, checking for
/// embedded payload keys/markers before strict typed deserialization and validation.
pub fn parse_and_validate_grammar_obligations_json(
    raw: &str,
) -> Result<(GrammarObligationsManifest, GrammarValidationReport), CorpusError> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| CorpusError::PersistenceIntegrityFailed {
            artifact: "grammar_obligations",
            detail: format!("invalid JSON: {e}"),
        })?;
    let payload_violations = scan_grammar_json_for_embedded_payloads(&value);
    if !payload_violations.is_empty() {
        return Err(CorpusError::GrammarObligationsInvalid {
            count: payload_violations.len(),
            summary: format_violations_summary(&payload_violations),
        });
    }

    // Deserialize directly from `raw` so serde rejects duplicate object keys in structs.
    let manifest: GrammarObligationsManifest =
        serde_json::from_str(raw).map_err(|e| CorpusError::PersistenceIntegrityFailed {
            artifact: "grammar_obligations",
            detail: format!("schema deserialization failed: {e}"),
        })?;
    let report = manifest.validate_or_err()?;
    Ok((manifest, report))
}

/// Loads, parses, and validates a `kotogram-grammar-obligations/v1` JSON file from disk.
pub fn load_grammar_obligations_file(
    path: &Path,
) -> Result<(GrammarObligationsManifest, GrammarValidationReport), CorpusError> {
    let raw = fs::read_to_string(path).map_err(|e| CorpusError::PersistenceIo {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    parse_and_validate_grammar_obligations_json(&raw)
}

/// Verifies that every `source_data_cards` entry's `data_card_ref` exists under
/// `repo_root` and, when `data_card_sha256` is pinned, matches the file's SHA-256.
pub fn verify_grammar_source_data_cards_on_disk(
    manifest: &GrammarObligationsManifest,
    repo_root: &Path,
) -> Vec<GrammarObligationViolation> {
    let mut violations = Vec::new();
    for card in &manifest.source_data_cards {
        if !is_valid_data_card_ref(&card.data_card_ref) {
            violations.push(GrammarObligationViolation::InvalidSourceCardRef {
                card_id: card.card_id.clone(),
                detail: format!(
                    "data_card_ref {:?} must be a repo-relative `docs/data-cards/<name>.md` path",
                    card.data_card_ref
                ),
            });
            continue;
        }
        verify_file_digest_opt(
            repo_root,
            &card.data_card_ref,
            card.data_card_sha256.as_deref(),
            &format!("source_data_cards[{}].data_card_sha256", card.card_id),
            |detail| GrammarObligationViolation::InvalidSourceCardRef {
                card_id: card.card_id.clone(),
                detail,
            },
            &mut violations,
        );
    }
    violations.sort();
    violations.dedup();
    violations
}

/// Verifies all repository-relative files referenced by `manifest` under `repo_root`:
/// `source_data_cards`, `morphology_skeleton.morph_grid_spec_ref`,
/// `legacy_crosswalk.committed_disposition_batches`, and
/// `staging_inventory_snapshot.packs[*].lp_graph_ref` (plus all pinned SHA-256s).
pub fn verify_grammar_repo_refs_on_disk(
    manifest: &GrammarObligationsManifest,
    repo_root: &Path,
) -> Vec<GrammarObligationViolation> {
    let mut violations = verify_grammar_source_data_cards_on_disk(manifest, repo_root);

    if manifest.morphology_skeleton.morph_grid_spec_ref == MORPH_GRID_SPEC_REF {
        verify_file_digest_opt(
            repo_root,
            &manifest.morphology_skeleton.morph_grid_spec_ref,
            manifest
                .morphology_skeleton
                .morph_grid_spec_sha256
                .as_deref(),
            "morphology_skeleton.morph_grid_spec_sha256",
            |detail| GrammarObligationViolation::InvalidRepoRef {
                field: "morphology_skeleton.morph_grid_spec_ref".to_string(),
                detail,
            },
            &mut violations,
        );
    }

    for batch_ref in &manifest.legacy_crosswalk.committed_disposition_batches {
        if is_valid_disposition_ref(batch_ref) {
            verify_file_digest_opt(
                repo_root,
                batch_ref,
                None,
                &format!("legacy_crosswalk.committed_disposition_batches[{batch_ref}]"),
                |detail| GrammarObligationViolation::InvalidRepoRef {
                    field: "legacy_crosswalk.committed_disposition_batches".to_string(),
                    detail,
                },
                &mut violations,
            );
        }
    }

    if let Some(snap) = &manifest.staging_inventory_snapshot {
        for pack in &snap.packs {
            if is_valid_staged_lp_graph_ref(&pack.pack_id, &pack.lp_graph_ref) {
                verify_file_digest_opt(
                    repo_root,
                    &pack.lp_graph_ref,
                    Some(&pack.lp_graph_sha256),
                    &format!(
                        "staging_inventory_snapshot.packs[{}].lp_graph_sha256",
                        pack.pack_id
                    ),
                    |detail| GrammarObligationViolation::InvalidRepoRef {
                        field: format!(
                            "staging_inventory_snapshot.packs[{}].lp_graph_ref",
                            pack.pack_id
                        ),
                        detail,
                    },
                    &mut violations,
                );
            }
        }
    }

    violations.sort();
    violations.dedup();
    violations
}

impl GrammarObligationsManifest {
    /// Returns `true` when this manifest is explicitly marked [`EditionStatus::Ratified`].
    pub const fn is_ratified(&self) -> bool {
        matches!(self.edition_status, EditionStatus::Ratified)
    }

    /// Returns a cloned manifest sorted into canonical deterministic order.
    pub fn canonicalized(&self) -> Self {
        let mut out = self.clone();
        out.source_data_cards
            .sort_by(|a, b| a.card_id.cmp(&b.card_id).then_with(|| a.cmp(b)));
        out.legacy_crosswalk.committed_disposition_batches.sort();
        if let Some(snap) = &mut out.staging_inventory_snapshot {
            snap.packs
                .sort_by(|a, b| a.pack_id.cmp(&b.pack_id).then_with(|| a.cmp(b)));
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
                artifact: "grammar_obligations",
                detail: format!("failed to serialize canonical manifest: {e}"),
            }
        })?;
        json.push('\n');
        Ok(json)
    }

    /// Computes a deterministic domain-separated SHA-256 hex digest over the
    /// canonicalized compact JSON.
    pub fn canonical_digest(&self) -> Result<String, CorpusError> {
        let canonical = self.canonicalized();
        let compact = serde_json::to_vec(&canonical).map_err(|e| {
            CorpusError::PersistenceIntegrityFailed {
                artifact: "grammar_obligations",
                detail: format!("failed to serialize manifest for digest: {e}"),
            }
        })?;
        let mut hasher = Sha256::new();
        hasher.update(GRAMMAR_OBLIGATIONS_SCHEMA.as_bytes());
        hasher.update(b"\0");
        hasher.update((compact.len() as u64).to_be_bytes());
        hasher.update(&compact);
        Ok(hex::encode(hasher.finalize()))
    }

    /// Groups declared obligation `lp_id`s into their declared [`GrammarStratum`] buckets.
    pub fn stratum_buckets(&self) -> BTreeMap<GrammarStratum, Vec<String>> {
        let mut buckets: BTreeMap<GrammarStratum, Vec<String>> = GrammarStratum::ALL
            .into_iter()
            .map(|stratum| (stratum, Vec::new()))
            .collect();
        for entry in &self.obligations {
            buckets
                .entry(entry.stratum)
                .or_default()
                .push(entry.lp_id.clone());
        }
        for ids in buckets.values_mut() {
            ids.sort();
        }
        buckets
    }

    /// Maps each Row 2 [`SubgateId`] to the declared obligation count in that stratum.
    pub fn subgate_denominators(&self) -> BTreeMap<SubgateId, u64> {
        GrammarStratum::ALL
            .into_iter()
            .map(|s| (s.subgate_id(), self.stratum_counts.get(s)))
            .collect()
    }

    /// Validates every schema, boundary, stratification, morphology-skeleton,
    /// legacy-crosswalk, and MIT rights-provenance invariant.
    pub fn validate(&self) -> GrammarValidationReport {
        let mut violations = Vec::new();

        self.validate_envelope(&mut violations);
        self.validate_stratification_rule(&mut violations);
        self.validate_source_data_cards(&mut violations);
        if let Some(snapshot) = &self.staging_inventory_snapshot {
            validate_staging_inventory_snapshot(snapshot, &mut violations);
        }

        let obs = self.validate_obligations(&mut violations);
        self.validate_counts(&obs.stratum_counts, &obs.kind_counts, &mut violations);
        self.validate_morphology_skeleton(
            obs.covered_skeleton_lps,
            obs.covered_morph_cells,
            &mut violations,
        );
        self.validate_legacy_crosswalk(obs.linked_legacy_files, &mut violations);
        self.validate_expansion_register(&obs.seen_lp_ids, &mut violations);

        violations.sort();
        violations.dedup();

        let active_caps = self.derive_active_caps(&violations, None);
        let manifest_digest = self
            .canonical_digest()
            .unwrap_or_else(|_| "unhashable".to_string());

        GrammarValidationReport {
            valid: violations.is_empty(),
            edition_status: self.edition_status,
            rubric_eligible: self.is_ratified() && self.rubric_eligible && violations.is_empty(),
            manifest_digest,
            stratum_counts: obs.stratum_counts,
            kind_counts: obs.kind_counts,
            covered_skeleton_lps: obs.covered_skeleton_lps,
            covered_morph_cells: obs.covered_morph_cells,
            linked_legacy_files: obs.linked_legacy_files,
            active_caps,
            violations,
        }
    }

    /// Validates this manifest and returns `Err(CorpusError::GrammarObligationsInvalid)` on failure.
    pub fn validate_or_err(&self) -> Result<GrammarValidationReport, CorpusError> {
        let report = self.validate();
        if report.valid {
            Ok(report)
        } else {
            Err(CorpusError::GrammarObligationsInvalid {
                count: report.violations.len(),
                summary: format_violations_summary(&report.violations),
            })
        }
    }

    /// Computes active scorecard hard-cap signals, optionally recording whether
    /// the mandatory Row 2 blind-sample audit (`<= 1%` defect rate) is complete.
    pub fn active_caps(&self, blind_audit_complete: Option<bool>) -> Vec<HardCapSignal> {
        let report = self.validate();
        self.derive_active_caps(&report.violations, blind_audit_complete)
    }

    fn derive_active_caps(
        &self,
        violations: &[GrammarObligationViolation],
        blind_audit_complete: Option<bool>,
    ) -> Vec<HardCapSignal> {
        let mut caps = Vec::new();
        if violations
            .iter()
            .any(GrammarObligationViolation::is_rights_or_payload_violation)
        {
            caps.push(HardCapSignal {
                kind: HardCapKind::UnlicensedContentInRepo,
                detail: Some(
                    "Row 2 grammar obligations manifest failed MIT rights or raw-payload guard"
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
        if blind_audit_complete == Some(false) {
            caps.push(HardCapSignal {
                kind: HardCapKind::PendingBlindSampleAudit,
                detail: Some(format!(
                    "Row 2 blind-sample audit incomplete (defect cap <= {} bps)",
                    self.stratification_rule.blind_audit_defect_cap_bps
                )),
                evidence_uri: None,
            });
        }
        caps.sort_by_key(|c| (c.kind.cap(), c.kind));
        caps
    }

    fn validate_envelope(&self, violations: &mut Vec<GrammarObligationViolation>) {
        if self.schema != GRAMMAR_OBLIGATIONS_SCHEMA {
            violations.push(GrammarObligationViolation::InvalidSchema {
                expected: GRAMMAR_OBLIGATIONS_SCHEMA.to_string(),
                actual: self.schema.clone(),
            });
        }

        if self.edition_id.is_empty()
            || self.edition_id.trim() != self.edition_id
            || self.edition_id.len() > MAX_SLUG_LEN
        {
            violations.push(GrammarObligationViolation::InvalidScalarField {
                field: "edition_id".to_string(),
                detail: "must be non-empty, trimmed, and <= 128 bytes".to_string(),
            });
        } else {
            check_scalar_payload_markers("edition_id", &self.edition_id, violations);
        }

        let id_unratified = is_unratified_edition_id(&self.edition_id);
        match self.edition_status {
            EditionStatus::Unratified => {
                if !id_unratified {
                    violations.push(GrammarObligationViolation::EditionStatusIdMismatch {
                        status: self.edition_status,
                        edition_id: self.edition_id.clone(),
                    });
                }
                if self.rubric_eligible {
                    violations.push(GrammarObligationViolation::UnratifiedClaimsRubricEligibility);
                }
                if self.edition_digest.is_some() {
                    violations.push(GrammarObligationViolation::UnratifiedHasEditionDigest);
                }
            }
            EditionStatus::Ratified => {
                if id_unratified {
                    violations.push(GrammarObligationViolation::EditionStatusIdMismatch {
                        status: self.edition_status,
                        edition_id: self.edition_id.clone(),
                    });
                }
                match self.edition_digest.as_deref() {
                    None => {
                        violations.push(GrammarObligationViolation::MissingEditionDigestForRatified)
                    }
                    Some(raw) => {
                        if let Err(detail) = normalize_sha256(raw) {
                            violations.push(GrammarObligationViolation::InvalidSha256 {
                                field: "edition_digest".to_string(),
                                detail,
                            });
                        }
                    }
                }
                if self.obligations.is_empty() {
                    violations.push(GrammarObligationViolation::EmptyObligationsForRatified);
                }
            }
        }
    }

    fn validate_stratification_rule(&self, violations: &mut Vec<GrammarObligationViolation>) {
        let rule = &self.stratification_rule;
        let expected_count = GrammarStratum::ALL.len() as u8;
        let expected_total_cp = row2_total_weight_cp();

        if rule.version != GRAMMAR_STRATIFICATION_RULE_VERSION {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "expected version `{GRAMMAR_STRATIFICATION_RULE_VERSION}`, got `{}`",
                    rule.version
                ),
            });
            check_scalar_payload_markers("stratification_rule.version", &rule.version, violations);
        }
        if rule.stratum_count != expected_count {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "expected stratum_count = {expected_count}, got {}",
                    rule.stratum_count
                ),
            });
        }
        if rule.points_per_stratum_cp != GRAMMAR_STRATUM_WEIGHT_CP {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "expected points_per_stratum_cp = {GRAMMAR_STRATUM_WEIGHT_CP}, got {}",
                    rule.points_per_stratum_cp
                ),
            });
        }
        if rule.total_points_cp != expected_total_cp || rule.total_points_cp != GRAMMAR_ROW_TOTAL_CP
        {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "expected total_points_cp = {expected_total_cp}, got {}",
                    rule.total_points_cp
                ),
            });
        }
        if u64::from(rule.stratum_count).saturating_mul(rule.points_per_stratum_cp)
            != rule.total_points_cp
        {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "stratum_count ({}) * points_per_stratum_cp ({}) != total_points_cp ({})",
                    rule.stratum_count, rule.points_per_stratum_cp, rule.total_points_cp
                ),
            });
        }
        if rule.blind_audit_defect_cap_bps == 0
            || rule.blind_audit_defect_cap_bps > BLIND_AUDIT_DEFECT_CAP_BPS
        {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "blind_audit_defect_cap_bps must be in 1..={BLIND_AUDIT_DEFECT_CAP_BPS}, got {}",
                    rule.blind_audit_defect_cap_bps
                ),
            });
        }
        if rule.pending_blind_audit_cap != PENDING_BLIND_AUDIT_CAP_SCORE {
            violations.push(GrammarObligationViolation::InvalidStratificationRule {
                detail: format!(
                    "pending_blind_audit_cap must be {PENDING_BLIND_AUDIT_CAP_SCORE}, got {}",
                    rule.pending_blind_audit_cap
                ),
            });
        }
    }

    fn validate_source_data_cards(&self, violations: &mut Vec<GrammarObligationViolation>) {
        if self.is_ratified() && self.source_data_cards.is_empty() {
            violations.push(GrammarObligationViolation::MissingSourceDataCardsForRatified);
        }

        let mut seen_cards = BTreeSet::new();
        for card in &self.source_data_cards {
            if card.card_id.is_empty()
                || card.card_id.len() > MAX_SLUG_LEN
                || !is_ascii_kebab(&card.card_id)
            {
                violations.push(GrammarObligationViolation::InvalidScalarField {
                    field: format!("source_data_cards[{}].card_id", card.card_id),
                    detail: "must be non-empty lowercase ASCII kebab-case".to_string(),
                });
            }
            if !seen_cards.insert(card.card_id.as_str()) {
                violations.push(GrammarObligationViolation::DuplicateSourceCardId {
                    card_id: card.card_id.clone(),
                });
            }
            if !is_valid_data_card_ref(&card.data_card_ref) {
                violations.push(GrammarObligationViolation::InvalidSourceCardRef {
                    card_id: card.card_id.clone(),
                    detail: format!(
                        "expected repo-relative `docs/data-cards/<name>.md`, got `{}`",
                        card.data_card_ref
                    ),
                });
            }
            if let Some(raw) = card.data_card_sha256.as_deref() {
                if let Err(detail) = normalize_sha256(raw) {
                    violations.push(GrammarObligationViolation::InvalidSha256 {
                        field: format!("source_data_cards[{}].data_card_sha256", card.card_id),
                        detail,
                    });
                }
            }
            if let Some(raw) = card.source_sha256.as_deref() {
                if let Err(detail) = normalize_sha256(raw) {
                    violations.push(GrammarObligationViolation::InvalidSha256 {
                        field: format!("source_data_cards[{}].source_sha256", card.card_id),
                        detail,
                    });
                }
            }

            validate_compact_single_line(
                &format!("source_data_cards[{}].license", card.card_id),
                &card.license,
                MAX_LICENSE_LEN,
                violations,
            );

            let expected_redist = card.distribution_mode == DistributionMode::MitDistributable;
            if card.mit_repo_redistributable != expected_redist {
                violations.push(GrammarObligationViolation::RedistributableFlagMismatch {
                    card_id: card.card_id.clone(),
                    distribution_mode: card.distribution_mode,
                    mit_repo_redistributable: card.mit_repo_redistributable,
                });
            }

            if card.distribution_mode == DistributionMode::MitDistributable {
                if RESTRICTED_SOURCE_CARD_IDS.contains(&card.card_id.as_str()) {
                    violations.push(
                        GrammarObligationViolation::RestrictedSourceMarkedMitDistributable {
                            card_id: card.card_id.clone(),
                        },
                    );
                }
                if !card.license.trim().is_empty() && !is_mit_compatible_license(&card.license) {
                    violations.push(GrammarObligationViolation::InvalidLicenseForDistributionMode {
                        card_id: card.card_id.clone(),
                        license: card.license.clone(),
                        distribution_mode: card.distribution_mode,
                        detail: "license is not in the MIT-compatible permissive allowlist; declare `offline_reference_only`".to_string(),
                    });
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

            if self.is_ratified() {
                if card.clearance_status != ClearanceStatus::Cleared {
                    violations.push(
                        GrammarObligationViolation::SourceClearanceBlockedForRatified {
                            card_id: card.card_id.clone(),
                            clearance_status: card.clearance_status,
                        },
                    );
                }
                if card.source_sha256.is_none() {
                    violations.push(GrammarObligationViolation::MissingSourceSha256ForRatified {
                        card_id: card.card_id.clone(),
                    });
                }
            }
        }
    }

    fn validate_obligations(
        &self,
        violations: &mut Vec<GrammarObligationViolation>,
    ) -> ObservedObligations {
        let mut stratum_counts = GrammarStratumCounts::default();
        let mut kind_counts = GrammarKindCounts::default();
        let mut seen_lp_ids = BTreeSet::new();
        let mut seen_slugs = BTreeSet::new();
        let mut skeleton_claims: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut covered_cells = BTreeSet::new();
        let mut linked_legacy = BTreeSet::new();

        for entry in &self.obligations {
            stratum_counts.increment(entry.stratum);
            kind_counts.increment(entry.kind);

            if !seen_lp_ids.insert(entry.lp_id.clone()) {
                violations.push(GrammarObligationViolation::DuplicateLpId {
                    lp_id: entry.lp_id.clone(),
                });
            }
            if !seen_slugs.insert(entry.slug.as_str()) {
                violations.push(GrammarObligationViolation::DuplicateSlug {
                    slug: entry.slug.clone(),
                });
            }

            validate_obligation_id_and_boundary(entry, self.is_ratified(), violations);

            if entry.slug.is_empty()
                || entry.slug.len() > MAX_SLUG_LEN
                || !is_ascii_kebab(&entry.slug)
            {
                violations.push(GrammarObligationViolation::InvalidScalarField {
                    field: format!("obligations[{}].slug", entry.lp_id),
                    detail: "must be non-empty lowercase ASCII kebab-case".to_string(),
                });
                check_scalar_payload_markers(
                    &format!("obligations[{}].slug", entry.lp_id),
                    &entry.slug,
                    violations,
                );
            }

            let expected_stratum = GrammarStratum::from_band(entry.estimated_jlpt_band);
            if entry.stratum != expected_stratum {
                violations.push(GrammarObligationViolation::StratumBandMismatch {
                    lp_id: entry.lp_id.clone(),
                    band: entry.estimated_jlpt_band,
                    expected: expected_stratum,
                    actual: entry.stratum,
                });
            }
            if self.is_ratified() && entry.estimated_jlpt_band == ObligationBand::Unestimated {
                violations.push(
                    GrammarObligationViolation::UnestimatedBandInRatifiedEdition {
                        lp_id: entry.lp_id.clone(),
                    },
                );
            }

            for cell in &entry.morphology_refs {
                if !is_valid_morph_cell_id(cell) {
                    violations.push(GrammarObligationViolation::InvalidMorphCellRef {
                        lp_id: entry.lp_id.clone(),
                        cell_id: cell.clone(),
                    });
                    check_scalar_payload_markers(
                        &format!("obligations[{}].morphology_refs", entry.lp_id),
                        cell,
                        violations,
                    );
                } else {
                    covered_cells.insert(cell.clone());
                }
            }

            if let Some(sk_id) = entry.morph_skeleton_lp_id.as_deref() {
                if let Some(detail) = check_row2_prefix_boundary(sk_id) {
                    violations.push(GrammarObligationViolation::Row3BoundaryViolation {
                        lp_id: entry.lp_id.clone(),
                        detail: format!("morph_skeleton_lp_id `{sk_id}`: {detail}"),
                    });
                } else if !is_valid_skeleton_source_lp_id(sk_id) {
                    violations.push(GrammarObligationViolation::InvalidMorphSkeletonRef {
                        lp_id: entry.lp_id.clone(),
                        detail: format!(
                            "morph_skeleton_lp_id `{sk_id}` must be `lp:<gram|morph|exc|reg|disc>.<kebab>[.<kebab>...]`"
                        ),
                    });
                    check_scalar_payload_markers(
                        &format!("obligations[{}].morph_skeleton_lp_id", entry.lp_id),
                        sk_id,
                        violations,
                    );
                } else {
                    skeleton_claims
                        .entry(sk_id.to_string())
                        .or_default()
                        .push(entry.lp_id.clone());
                }
            }

            if let Some(family) = entry.morph_family.as_deref() {
                if family.is_empty() || family.len() > MAX_FAMILY_LEN || !is_ascii_snake(family) {
                    violations.push(GrammarObligationViolation::InvalidScalarField {
                        field: format!("obligations[{}].morph_family", entry.lp_id),
                        detail: "must be non-empty lowercase ASCII snake_case".to_string(),
                    });
                    check_scalar_payload_markers(
                        &format!("obligations[{}].morph_family", entry.lp_id),
                        family,
                        violations,
                    );
                }
            }

            for raw_sha in &entry.legacy_source_sha256s {
                match normalize_sha256(raw_sha) {
                    Ok(norm) => {
                        linked_legacy.insert(norm);
                    }
                    Err(detail) => {
                        violations.push(GrammarObligationViolation::InvalidSha256 {
                            field: format!("obligations[{}].legacy_source_sha256s", entry.lp_id),
                            detail,
                        });
                    }
                }
            }

            if let Some(gfam) = entry.candidate_g_family_id.as_deref() {
                if !is_valid_candidate_g_family_id(gfam) {
                    violations.push(GrammarObligationViolation::InvalidScalarField {
                        field: format!("obligations[{}].candidate_g_family_id", entry.lp_id),
                        detail: "expected `gfam:<8..=64 lowercase hex chars>`".to_string(),
                    });
                }
            }

            for tag in &entry.register_tags {
                if tag.is_empty() || tag.len() > MAX_TAG_LEN || !is_ascii_tag(tag) {
                    violations.push(GrammarObligationViolation::InvalidScalarField {
                        field: format!("obligations[{}].register_tags", entry.lp_id),
                        detail: format!("invalid register tag `{tag}`"),
                    });
                    check_scalar_payload_markers(
                        &format!("obligations[{}].register_tags", entry.lp_id),
                        tag,
                        violations,
                    );
                } else if FORBIDDEN_REGISTER_TAGS.contains(&tag.as_str()) {
                    violations.push(GrammarObligationViolation::ForbiddenRegisterTag {
                        lp_id: entry.lp_id.clone(),
                        tag: tag.clone(),
                    });
                }
            }

            validate_lineage(&entry.lp_id, &entry.lineage, violations);
        }

        for (skeleton_lp_id, mut lp_ids) in
            skeleton_claims.iter().map(|(k, v)| (k.clone(), v.clone()))
        {
            if lp_ids.len() > 1 {
                lp_ids.sort();
                violations.push(GrammarObligationViolation::DuplicateMorphSkeletonLpClaim {
                    skeleton_lp_id,
                    lp_ids,
                });
            }
        }

        ObservedObligations {
            stratum_counts,
            kind_counts,
            seen_lp_ids,
            covered_skeleton_lps: skeleton_claims.len() as u64,
            covered_morph_cells: covered_cells.len() as u64,
            linked_legacy_files: linked_legacy.len() as u64,
        }
    }

    fn validate_counts(
        &self,
        actual_strata: &GrammarStratumCounts,
        actual_kinds: &GrammarKindCounts,
        violations: &mut Vec<GrammarObligationViolation>,
    ) {
        let declared = &self.stratum_counts;
        for stratum in GrammarStratum::ALL {
            let d = declared.get(stratum);
            let a = actual_strata.get(stratum);
            if d != a {
                violations.push(GrammarObligationViolation::StratumCountMismatch {
                    stratum,
                    declared: d,
                    actual: a,
                });
            }
        }
        let declared_sum = declared.stratum_sum().unwrap_or(u64::MAX);
        if declared.total_g != declared_sum || declared.total_g != actual_strata.total_g {
            violations.push(GrammarObligationViolation::StratumTotalMismatch {
                declared_total: declared.total_g,
                declared_sum,
                actual_entries: actual_strata.total_g,
            });
        }

        for kind in [
            LpKind::Grammar,
            LpKind::MorphologyRule,
            LpKind::LexicalException,
            LpKind::RegisterChoice,
            LpKind::Discourse,
        ] {
            let d = self.kind_counts.get(kind).unwrap_or(0);
            let a = actual_kinds.get(kind).unwrap_or(0);
            if d != a {
                violations.push(GrammarObligationViolation::KindCountMismatch {
                    kind: lp_kind_label(kind).to_string(),
                    declared: d,
                    actual: a,
                });
            }
        }
    }

    fn validate_morphology_skeleton(
        &self,
        actual_covered_lps: u64,
        actual_covered_cells: u64,
        violations: &mut Vec<GrammarObligationViolation>,
    ) {
        let sk = &self.morphology_skeleton;
        if sk.source_schema != MORPH_SKELETON_SCHEMA {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "expected source_schema `{MORPH_SKELETON_SCHEMA}`, got `{}`",
                    sk.source_schema
                ),
            });
            check_scalar_payload_markers(
                "morphology_skeleton.source_schema",
                &sk.source_schema,
                violations,
            );
        }
        if let Err(detail) = normalize_sha256(&sk.source_skeleton_sha256) {
            violations.push(GrammarObligationViolation::InvalidSha256 {
                field: "morphology_skeleton.source_skeleton_sha256".to_string(),
                detail,
            });
        }
        if sk.morph_grid_spec_ref != MORPH_GRID_SPEC_REF {
            violations.push(GrammarObligationViolation::InvalidRepoRef {
                field: "morphology_skeleton.morph_grid_spec_ref".to_string(),
                detail: format!(
                    "expected `{MORPH_GRID_SPEC_REF}`, got `{}`",
                    sk.morph_grid_spec_ref
                ),
            });
        }
        if let Some(raw) = sk.morph_grid_spec_sha256.as_deref() {
            if let Err(detail) = normalize_sha256(raw) {
                violations.push(GrammarObligationViolation::InvalidSha256 {
                    field: "morphology_skeleton.morph_grid_spec_sha256".to_string(),
                    detail,
                });
            }
        }
        if sk.family_count != MORPH_SKELETON_FAMILY_COUNT {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "expected family_count = {MORPH_SKELETON_FAMILY_COUNT}, got {}",
                    sk.family_count
                ),
            });
        }
        if sk.grid_sections_audited != MORPH_GRID_SECTIONS_COUNT {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "expected grid_sections_audited = {MORPH_GRID_SECTIONS_COUNT}, got {}",
                    sk.grid_sections_audited
                ),
            });
        }
        if sk.skeleton_total_lps != MORPH_SKELETON_TOTAL_LPS
            || sk.row2_grammar_lps != MORPH_SKELETON_ROW2_GRAMMAR_LPS
            || sk.excluded_row3_orthography_lps != MORPH_SKELETON_ROW3_ORTHOGRAPHY_LPS
            || sk
                .row2_grammar_lps
                .saturating_add(sk.excluded_row3_orthography_lps)
                != sk.skeleton_total_lps
        {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "skeleton LP split must be {MORPH_SKELETON_ROW2_GRAMMAR_LPS} grammar + {MORPH_SKELETON_ROW3_ORTHOGRAPHY_LPS} excluded Row 3 orthography = {MORPH_SKELETON_TOTAL_LPS}, got {} + {} vs {}",
                    sk.row2_grammar_lps, sk.excluded_row3_orthography_lps, sk.skeleton_total_lps
                ),
            });
        }
        if sk.skeleton_total_cells != MORPH_SKELETON_TOTAL_CELLS
            || sk.row2_grammar_cells != MORPH_SKELETON_ROW2_GRAMMAR_CELLS
            || sk.excluded_row3_orthography_cells != MORPH_SKELETON_ROW3_ORTHOGRAPHY_CELLS
            || sk
                .row2_grammar_cells
                .saturating_add(sk.excluded_row3_orthography_cells)
                != sk.skeleton_total_cells
        {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "skeleton cell split must be {MORPH_SKELETON_ROW2_GRAMMAR_CELLS} grammar + {MORPH_SKELETON_ROW3_ORTHOGRAPHY_CELLS} excluded Row 3 orthography = {MORPH_SKELETON_TOTAL_CELLS}, got {} + {} vs {}",
                    sk.row2_grammar_cells,
                    sk.excluded_row3_orthography_cells,
                    sk.skeleton_total_cells
                ),
            });
        }
        if sk.covered_row2_lps != actual_covered_lps {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "declared covered_row2_lps ({}) != distinct morph_skeleton_lp_id refs in obligations ({actual_covered_lps})",
                    sk.covered_row2_lps
                ),
            });
        }
        if sk.covered_row2_cells != actual_covered_cells {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "declared covered_row2_cells ({}) != distinct morphology_refs in obligations ({actual_covered_cells})",
                    sk.covered_row2_cells
                ),
            });
        }
        if sk.covered_row2_cells > sk.row2_grammar_cells {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "covered_row2_cells ({}) exceeds row2_grammar_cells ({})",
                    sk.covered_row2_cells, sk.row2_grammar_cells
                ),
            });
        }
        let accounted_lps = sk.covered_row2_lps.saturating_add(sk.deferred_row2_lps);
        if accounted_lps > sk.row2_grammar_lps {
            violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                detail: format!(
                    "covered_row2_lps ({}) + deferred_row2_lps ({}) exceeds row2_grammar_lps ({})",
                    sk.covered_row2_lps, sk.deferred_row2_lps, sk.row2_grammar_lps
                ),
            });
        }
        if self.is_ratified() {
            if accounted_lps != sk.row2_grammar_lps {
                violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                    detail: format!(
                        "ratified edition must account for all {} Row 2 skeleton LPs (covered {} + deferred {} = {accounted_lps})",
                        sk.row2_grammar_lps, sk.covered_row2_lps, sk.deferred_row2_lps
                    ),
                });
            }
            if sk.reconciliation_pending_grammar_lps != 0 {
                violations.push(GrammarObligationViolation::MorphSkeletonCoverageMismatch {
                    detail: format!(
                        "ratified edition requires reconciliation_pending_grammar_lps = 0, got {}",
                        sk.reconciliation_pending_grammar_lps
                    ),
                });
            }
        }
    }

    fn validate_legacy_crosswalk(
        &self,
        actual_linked_legacy: u64,
        violations: &mut Vec<GrammarObligationViolation>,
    ) {
        let cw = &self.legacy_crosswalk;
        if cw.source_schema != LEGACY_CROSSWALK_G_SCHEMA {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "expected source_schema `{LEGACY_CROSSWALK_G_SCHEMA}`, got `{}`",
                    cw.source_schema
                ),
            });
            check_scalar_payload_markers(
                "legacy_crosswalk.source_schema",
                &cw.source_schema,
                violations,
            );
        }
        if let Err(detail) = normalize_sha256(&cw.source_crosswalk_sha256) {
            violations.push(GrammarObligationViolation::InvalidSha256 {
                field: "legacy_crosswalk.source_crosswalk_sha256".to_string(),
                detail,
            });
        }
        if cw.total_legacy_yaml_files != LEGACY_GRAMMAR_DENOMINATOR {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "total_legacy_yaml_files must equal fixed denominator {LEGACY_GRAMMAR_DENOMINATOR}, got {}",
                    cw.total_legacy_yaml_files
                ),
            });
        }
        if cw.legacy_by_jlpt != JlptFiveBandCounts::legacy_canonical()
            || cw.legacy_by_jlpt.sum() != Some(LEGACY_GRAMMAR_DENOMINATOR)
        {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "legacy_by_jlpt must equal fixed counts (N5={LEGACY_JLPT_N5}, N4={LEGACY_JLPT_N4}, N3={LEGACY_JLPT_N3}, N2={LEGACY_JLPT_N2}, N1={LEGACY_JLPT_N1})"
                ),
            });
        }
        let refined_sum = cw
            .refined_grammar_files
            .saturating_add(cw.refined_hybrid_g_and_v_files)
            .saturating_add(cw.refined_vocab_files);
        if refined_sum != cw.total_legacy_yaml_files {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "refined domain counts sum ({refined_sum}) != total_legacy_yaml_files ({})",
                    cw.total_legacy_yaml_files
                ),
            });
        }
        let source_sum = cw
            .sources_bunpro_jp_url
            .saturating_add(cw.sources_local_dojg_path)
            .saturating_add(cw.sources_unsourced);
        if source_sum != cw.total_legacy_yaml_files {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "source breakdown sum ({source_sum}) != total_legacy_yaml_files ({})",
                    cw.total_legacy_yaml_files
                ),
            });
        }
        if cw.linked_legacy_files_in_manifest != actual_linked_legacy {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "declared linked_legacy_files_in_manifest ({}) != unique legacy_source_sha256s in obligations ({actual_linked_legacy})",
                    cw.linked_legacy_files_in_manifest
                ),
            });
        }
        let disp_total = cw
            .dispositioned_files_accepted
            .saturating_add(cw.dispositioned_files_quarantined);
        if disp_total > cw.total_legacy_yaml_files {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "accepted ({}) + quarantined ({}) exceeds total_legacy_yaml_files ({})",
                    cw.dispositioned_files_accepted,
                    cw.dispositioned_files_quarantined,
                    cw.total_legacy_yaml_files
                ),
            });
        }
        if cw.dispositioned_files_excluded_approved > cw.dispositioned_files_accepted {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "dispositioned_files_excluded_approved ({}) exceeds accepted ({})",
                    cw.dispositioned_files_excluded_approved, cw.dispositioned_files_accepted
                ),
            });
        }
        if cw
            .required_import_total
            .saturating_add(cw.dispositioned_files_excluded_approved)
            > cw.total_legacy_yaml_files
        {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "required_import_total ({}) + excluded_approved ({}) exceeds total_legacy_yaml_files ({})",
                    cw.required_import_total,
                    cw.dispositioned_files_excluded_approved,
                    cw.total_legacy_yaml_files
                ),
            });
        }
        if cw.strict_imported_complete > cw.required_import_total {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "strict_imported_complete ({}) exceeds required_import_total ({})",
                    cw.strict_imported_complete, cw.required_import_total
                ),
            });
        }
        if !self.is_ratified() && cw.strict_imported_complete != 0 {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "unratified manifest must keep strict_imported_complete = 0, got {}",
                    cw.strict_imported_complete
                ),
            });
        }
        if self.is_ratified() && cw.dispositioned_files_quarantined != 0 {
            violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                detail: format!(
                    "ratified manifest requires dispositioned_files_quarantined = 0, got {}",
                    cw.dispositioned_files_quarantined
                ),
            });
        }

        let mut seen_batches = BTreeSet::new();
        for batch_ref in &cw.committed_disposition_batches {
            if !is_valid_disposition_ref(batch_ref) {
                violations.push(GrammarObligationViolation::InvalidRepoRef {
                    field: "legacy_crosswalk.committed_disposition_batches".to_string(),
                    detail: format!(
                        "expected repo-relative `data/dispositions/<name>.json`, got `{batch_ref}`"
                    ),
                });
            }
            if !seen_batches.insert(batch_ref.as_str()) {
                violations.push(GrammarObligationViolation::LegacyCrosswalkMismatch {
                    detail: format!("duplicate disposition batch reference `{batch_ref}`"),
                });
            }
        }
    }

    fn validate_expansion_register(
        &self,
        obligation_ids: &BTreeSet<String>,
        violations: &mut Vec<GrammarObligationViolation>,
    ) {
        let mut seen = BTreeSet::new();
        for item in &self.expansion_register.items {
            if item.lp_id.is_empty()
                || item.lp_id.len() > MAX_LP_ID_LEN
                || item.lp_id.trim() != item.lp_id
                || !item.lp_id.is_ascii()
            {
                violations.push(GrammarObligationViolation::InvalidLpId {
                    lp_id: item.lp_id.clone(),
                    detail: "expansion register lp_id must be compact non-empty ASCII".to_string(),
                });
            }
            if !seen.insert(item.lp_id.as_str()) {
                violations.push(GrammarObligationViolation::DuplicateExpansionRegisterId {
                    lp_id: item.lp_id.clone(),
                });
            }
            if obligation_ids.contains(&item.lp_id) {
                violations.push(GrammarObligationViolation::ObligationInExpansionRegister {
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

struct ObservedObligations {
    stratum_counts: GrammarStratumCounts,
    kind_counts: GrammarKindCounts,
    seen_lp_ids: BTreeSet<String>,
    covered_skeleton_lps: u64,
    covered_morph_cells: u64,
    linked_legacy_files: u64,
}

fn validate_obligation_id_and_boundary(
    entry: &GrammarObligationEntry,
    ratified: bool,
    violations: &mut Vec<GrammarObligationViolation>,
) {
    let id = entry.lp_id.as_str();
    let has_sym_prefix = id.starts_with("lp:sym:") || id.starts_with("sym.");

    if ratified && (entry.fixture_kind == FixtureKind::SymbolicFixture || has_sym_prefix) {
        violations.push(
            GrammarObligationViolation::SymbolicFixtureInRatifiedEdition {
                lp_id: entry.lp_id.clone(),
            },
        );
    }

    if (entry.fixture_kind == FixtureKind::SymbolicFixture) != has_sym_prefix {
        violations.push(
            GrammarObligationViolation::SymbolicPrefixFixtureKindMismatch {
                lp_id: entry.lp_id.clone(),
                fixture_kind: entry.fixture_kind,
            },
        );
    }

    if entry.domain != LpDomain::Grammar {
        violations.push(GrammarObligationViolation::Row3BoundaryViolation {
            lp_id: entry.lp_id.clone(),
            detail: "domain must be `grammar` in Row 2 obligations (not `vocab`)".to_string(),
        });
    }

    if is_vocab_kind(entry.kind) || !is_grammar_kind(entry.kind) {
        violations.push(GrammarObligationViolation::Row3BoundaryViolation {
            lp_id: entry.lp_id.clone(),
            detail: format!(
                "kind `{}` belongs to Row 3 (vocab), not Row 2 (grammar)",
                lp_kind_label(entry.kind)
            ),
        });
    }

    if id.starts_with("ext:") {
        violations.push(GrammarObligationViolation::InvalidLpId {
            lp_id: entry.lp_id.clone(),
            detail: "unnormalized external scaffold prefix `ext:` is forbidden".to_string(),
        });
        return;
    }

    if let Some(detail) = check_row2_prefix_boundary(id) {
        violations.push(GrammarObligationViolation::Row3BoundaryViolation {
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
            violations.push(GrammarObligationViolation::InvalidLpId {
                lp_id: entry.lp_id.clone(),
                detail: "symbolic lp_id suffix must be non-empty lowercase ASCII [a-z0-9._-]"
                    .to_string(),
            });
        }
        return;
    }

    if !is_valid_grammar_lp_id(id) {
        violations.push(GrammarObligationViolation::InvalidLpId {
            lp_id: entry.lp_id.clone(),
            detail: "expected `lp:<gram|morph|exc|reg|disc>.<stem>.<sense>` with 3 segments and non-empty lowercase ASCII kebab-case".to_string(),
        });
        check_scalar_payload_markers(&format!("obligations[{id}].lp_id"), id, violations);
        return;
    }

    if let Some(prefix) = expected_grammar_prefix(entry.kind) {
        if !id.starts_with(prefix) {
            violations.push(GrammarObligationViolation::LpPrefixKindMismatch {
                lp_id: entry.lp_id.clone(),
                kind: lp_kind_label(entry.kind).to_string(),
                expected_prefix: prefix.to_string(),
            });
        }
    }
}

fn check_row2_prefix_boundary(lp_id: &str) -> Option<String> {
    for prefix in ["lp:lex.", "lp:colloc.", "lp:orth."] {
        if lp_id.starts_with(prefix) {
            return Some(format!(
                "`{prefix}*` belongs to Row 3 (V / vocab), not Row 2 (G / grammar)"
            ));
        }
    }
    None
}

fn strip_grammar_lp_prefix(lp_id: &str) -> Option<&str> {
    lp_id
        .strip_prefix("lp:gram.")
        .or_else(|| lp_id.strip_prefix("lp:morph."))
        .or_else(|| lp_id.strip_prefix("lp:exc."))
        .or_else(|| lp_id.strip_prefix("lp:reg."))
        .or_else(|| lp_id.strip_prefix("lp:disc."))
}

fn is_valid_grammar_lp_id(lp_id: &str) -> bool {
    if lp_id.len() > MAX_LP_ID_LEN {
        return false;
    }
    let Some(rest) = strip_grammar_lp_prefix(lp_id) else {
        return false;
    };
    let mut parts = rest.split('.');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(stem), Some(sense), None) => is_ascii_kebab(stem) && is_ascii_kebab(sense),
        _ => false,
    }
}

/// Validates a provenance pointer back to `morphology-lp-skeleton.json`, which
/// contains 2-segment and 4-segment source IDs awaiting reconciliation into the
/// canonical 3-segment `lp:<cat>.<stem>.<sense>` form.
fn is_valid_skeleton_source_lp_id(lp_id: &str) -> bool {
    if lp_id.len() > MAX_LP_ID_LEN {
        return false;
    }
    let Some(rest) = strip_grammar_lp_prefix(lp_id) else {
        return false;
    };
    let mut count = 0usize;
    for seg in rest.split('.') {
        if !is_ascii_kebab(seg) {
            return false;
        }
        count += 1;
    }
    count >= 1
}

fn is_valid_candidate_g_family_id(id: &str) -> bool {
    let Some(hex_part) = id.strip_prefix("gfam:") else {
        return false;
    };
    (8..=64).contains(&hex_part.len())
        && hex_part
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_lineage(
    lp_id: &str,
    lineage: &ObligationLineage,
    violations: &mut Vec<GrammarObligationViolation>,
) {
    if lineage.status != LineageStatus::Active {
        violations.push(
            GrammarObligationViolation::InactiveObligationInDenominator {
                lp_id: lp_id.to_string(),
                status: lineage.status,
            },
        );
    }
    match lineage.origin {
        LineageOrigin::Created | LineageOrigin::DerivedLegacy => {
            if !lineage.parents.is_empty() {
                violations.push(GrammarObligationViolation::InvalidLineage {
                    lp_id: lp_id.to_string(),
                    detail: "parents must be empty for `created` / `derived_legacy`".to_string(),
                });
            }
        }
        LineageOrigin::SplitFrom | LineageOrigin::MergedFrom => {
            if lineage.parents.is_empty() {
                violations.push(GrammarObligationViolation::InvalidLineage {
                    lp_id: lp_id.to_string(),
                    detail: "parents must be non-empty for `split_from` / `merged_from`"
                        .to_string(),
                });
            }
        }
    }
    if lineage.status == LineageStatus::Active && !lineage.superseded_by.is_empty() {
        violations.push(GrammarObligationViolation::InvalidLineage {
            lp_id: lp_id.to_string(),
            detail: "active obligation cannot declare superseded_by".to_string(),
        });
    }
    if lineage.status == LineageStatus::MergedInto && lineage.superseded_by.is_empty() {
        violations.push(GrammarObligationViolation::InvalidLineage {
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
        violations.push(GrammarObligationViolation::InvalidLineage {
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
    snap: &GrammarStagingInventorySnapshot,
    violations: &mut Vec<GrammarObligationViolation>,
) {
    if snap.rubric_points != 0 {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "staging_inventory_snapshot.rubric_points must be 0, got {}",
                    snap.rubric_points
                ),
            },
        );
    }
    if snap.source_schema != STAGED_GRAMMAR_INVENTORY_SCHEMA {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "expected source_schema `{STAGED_GRAMMAR_INVENTORY_SCHEMA}`, got `{}`",
                    snap.source_schema
                ),
            },
        );
        check_scalar_payload_markers(
            "staging_inventory_snapshot.source_schema",
            &snap.source_schema,
            violations,
        );
    }
    validate_compact_single_line(
        "staging_inventory_snapshot.note",
        &snap.note,
        MAX_REASON_LEN,
        violations,
    );

    let mut seen_packs = BTreeSet::new();
    let mut raw_total = 0u64;
    for pack in &snap.packs {
        if pack.pack_id.is_empty()
            || pack.pack_id.len() > MAX_SLUG_LEN
            || !is_ascii_kebab(&pack.pack_id)
        {
            violations.push(GrammarObligationViolation::InvalidScalarField {
                field: format!("staging_inventory_snapshot.packs[{}].pack_id", pack.pack_id),
                detail: "must be non-empty lowercase ASCII kebab-case".to_string(),
            });
        }
        if !seen_packs.insert(pack.pack_id.as_str()) {
            violations.push(
                GrammarObligationViolation::InvalidStagingInventorySnapshot {
                    detail: format!("duplicate staged pack_id `{}`", pack.pack_id),
                },
            );
        }
        if !is_valid_staged_lp_graph_ref(&pack.pack_id, &pack.lp_graph_ref) {
            violations.push(GrammarObligationViolation::InvalidRepoRef {
                field: format!(
                    "staging_inventory_snapshot.packs[{}].lp_graph_ref",
                    pack.pack_id
                ),
                detail: format!(
                    "expected `data/staged/{}/lp-graph.json`, got `{}`",
                    pack.pack_id, pack.lp_graph_ref
                ),
            });
        }
        if let Err(detail) = normalize_sha256(&pack.lp_graph_sha256) {
            violations.push(GrammarObligationViolation::InvalidSha256 {
                field: format!(
                    "staging_inventory_snapshot.packs[{}].lp_graph_sha256",
                    pack.pack_id
                ),
                detail,
            });
        }
        if pack
            .grammar_domain_nodes
            .saturating_add(pack.vocab_domain_nodes)
            != pack.total_nodes
        {
            violations.push(
                GrammarObligationViolation::InvalidStagingInventorySnapshot {
                    detail: format!(
                        "pack `{}` grammar ({}) + vocab ({}) != total_nodes ({})",
                        pack.pack_id,
                        pack.grammar_domain_nodes,
                        pack.vocab_domain_nodes,
                        pack.total_nodes
                    ),
                },
            );
        }
        raw_total = raw_total.saturating_add(pack.total_nodes);
    }

    if raw_total
        != snap
            .unique_total_nodes
            .saturating_add(snap.cross_pack_overlap_nodes)
    {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "sum of pack totals ({raw_total}) != unique_total_nodes ({}) + cross_pack_overlap_nodes ({})",
                    snap.unique_total_nodes, snap.cross_pack_overlap_nodes
                ),
            },
        );
    }
    if snap
        .grammar_domain_total
        .saturating_add(snap.excluded_vocab_row3_total)
        != snap.unique_total_nodes
    {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "grammar_domain_total ({}) + excluded_vocab_row3_total ({}) != unique_total_nodes ({})",
                    snap.grammar_domain_total, snap.excluded_vocab_row3_total, snap.unique_total_nodes
                ),
            },
        );
    }
    if snap.grammar_by_kind.sum() != Some(snap.grammar_domain_total) {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "grammar_by_kind sum ({:?}) != grammar_domain_total ({})",
                    snap.grammar_by_kind.sum(),
                    snap.grammar_domain_total
                ),
            },
        );
    }
    if snap.grammar_by_stratum.stratum_sum() != Some(snap.grammar_domain_total)
        || snap.grammar_by_stratum.total_g != snap.grammar_domain_total
    {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "grammar_by_stratum mismatch against grammar_domain_total ({})",
                    snap.grammar_domain_total
                ),
            },
        );
    }
    if snap.overlap_with_morph_skeleton_lps > snap.grammar_domain_total {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "overlap_with_morph_skeleton_lps ({}) exceeds grammar_domain_total ({})",
                    snap.overlap_with_morph_skeleton_lps, snap.grammar_domain_total
                ),
            },
        );
    }
    if snap.staged_nodes_with_morph_refs > snap.grammar_domain_total {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "staged_nodes_with_morph_refs ({}) exceeds grammar_domain_total ({})",
                    snap.staged_nodes_with_morph_refs, snap.grammar_domain_total
                ),
            },
        );
    }
    if snap.id_reconciliation_pending_count > snap.grammar_domain_total {
        violations.push(
            GrammarObligationViolation::InvalidStagingInventorySnapshot {
                detail: format!(
                    "id_reconciliation_pending_count ({}) exceeds grammar_domain_total ({})",
                    snap.id_reconciliation_pending_count, snap.grammar_domain_total
                ),
            },
        );
    }
}

fn verify_file_digest_opt<F>(
    repo_root: &Path,
    rel_ref: &str,
    expected_sha: Option<&str>,
    sha_field: &str,
    make_ref_err: F,
    violations: &mut Vec<GrammarObligationViolation>,
) where
    F: FnOnce(String) -> GrammarObligationViolation,
{
    let full_path = repo_root.join(rel_ref);
    match fs::read(&full_path) {
        Ok(bytes) => {
            if let Some(expected_raw) = expected_sha {
                match normalize_sha256(expected_raw) {
                    Ok(expected) => {
                        let actual = kg_contracts::sha256_hex(&bytes);
                        if actual != expected {
                            violations.push(GrammarObligationViolation::InvalidSha256 {
                                field: sha_field.to_string(),
                                detail: format!(
                                    "on-disk digest mismatch for {rel_ref}: expected {expected}, got {actual}"
                                ),
                            });
                        }
                    }
                    Err(detail) => violations.push(GrammarObligationViolation::InvalidSha256 {
                        field: sha_field.to_string(),
                        detail,
                    }),
                }
            }
        }
        Err(err) => violations.push(make_ref_err(format!("failed to read {rel_ref}: {err}"))),
    }
}

fn validate_compact_single_line(
    field: &str,
    value: &str,
    max_len: usize,
    violations: &mut Vec<GrammarObligationViolation>,
) {
    check_scalar_payload_markers(field, value, violations);
    if value.is_empty() || value.trim() != value || value.len() > max_len {
        violations.push(GrammarObligationViolation::InvalidScalarField {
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
        violations.push(GrammarObligationViolation::InvalidScalarField {
            field: field.to_string(),
            detail: "must be single-line without control characters or tabs".to_string(),
        });
    }
}

fn scan_extra_keys_recursive(
    value: &serde_json::Value,
    path: &str,
    violations: &mut Vec<GrammarObligationViolation>,
) {
    match value {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let child_path = format!("{path}.{k}");
                let lower = k.to_ascii_lowercase();
                if EXTRA_FORBIDDEN_PAYLOAD_KEYS.contains(&lower.as_str()) {
                    violations.push(GrammarObligationViolation::EmbeddedRawPayloadField {
                        path: child_path,
                        key: k.clone(),
                    });
                    continue;
                }
                scan_extra_keys_recursive(v, &child_path, violations);
            }
        }
        serde_json::Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                scan_extra_keys_recursive(item, &format!("{path}[{idx}]"), violations);
            }
        }
        _ => {}
    }
}

fn check_scalar_payload_markers(
    path: &str,
    value: &str,
    violations: &mut Vec<GrammarObligationViolation>,
) {
    let lower = value.to_ascii_lowercase();
    for marker in FORBIDDEN_PAYLOAD_MARKERS {
        if lower.contains(marker) {
            violations.push(GrammarObligationViolation::EmbeddedRawPayloadContent {
                path: path.to_string(),
                marker: (*marker).to_string(),
            });
        }
    }
}

fn has_exact_normal_components(raw: &str, expected: usize) -> bool {
    if raw.is_empty() || raw.contains('\\') {
        return false;
    }
    let mut count = 0usize;
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(_) => count += 1,
            _ => return false,
        }
    }
    count == expected
}

fn is_valid_data_card_ref(raw: &str) -> bool {
    raw.starts_with("docs/data-cards/")
        && raw.ends_with(".md")
        && raw != "docs/data-cards/.md"
        && has_exact_normal_components(raw, 3)
}

fn is_valid_disposition_ref(raw: &str) -> bool {
    raw.starts_with("data/dispositions/")
        && raw.ends_with(".json")
        && raw != "data/dispositions/.json"
        && has_exact_normal_components(raw, 3)
}

fn is_valid_staged_lp_graph_ref(pack_id: &str, raw: &str) -> bool {
    is_ascii_kebab(pack_id)
        && raw == format!("data/staged/{pack_id}/lp-graph.json")
        && has_exact_normal_components(raw, 4)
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

fn format_violations_summary(violations: &[GrammarObligationViolation]) -> String {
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
