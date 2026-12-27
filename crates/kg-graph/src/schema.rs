//! Strongly-typed LP graph schema mirroring `docs/spec/lp-schema.md` (`kotogram-lp/v1`).
//!
//! Shared `LpKind` and `EvidenceKind` enums are re-exported directly from `kg-contracts`.
//! Wrapper identifiers (`LpId`, `EditionId`, `PromptId`), `Band`, and `FixtureOrigin`
//! preserve the `kotogram-lp/v1` wire format while providing lossless/validated
//! conversions to and from `kg-contracts` types.

pub use kg_contracts::{EvidenceKind, JlptBand, LpKind};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Canonical LP graph schema identifier.
pub const SCHEMA_VERSION: &str = "kotogram-lp/v1";

/// Prefix reserved for non-rubric symbolic test fixture LP IDs in `kotogram-lp/v1`.
pub const SYMBOLIC_ID_PREFIX: &str = "lp:sym:";

/// Prefix reserved for non-rubric symbolic test fixture LP IDs in `kg-contracts`.
pub const CONTRACT_SYMBOLIC_ID_PREFIX: &str = "sym.";

macro_rules! string_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub String);

        impl $name {
            /// Returns the underlying string slice.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

string_id!(LpId, "Immutable globally unique Learning Point identifier.");
string_id!(
    EditionId,
    "Immutable content edition identifier (e.g. `v1.0.0`)."
);
string_id!(PromptId, "Immutable prompt record identifier.");
string_id!(
    ScaffoldId,
    "Registered external non-scored scaffold identifier."
);
string_id!(
    MorphCellId,
    "Canonical morphology grid audit cell ID (`morph:<class>:<slot>`)."
);

impl LpId {
    /// Returns `true` when this ID uses either the `kotogram-lp/v1` (`lp:sym:`) or
    /// `kg-contracts` (`sym.`) reserved symbolic fixture prefix.
    pub fn is_symbolic(&self) -> bool {
        self.0.starts_with(SYMBOLIC_ID_PREFIX) || self.0.starts_with(CONTRACT_SYMBOLIC_ID_PREFIX)
    }
}

impl EditionId {
    /// Returns `true` for the `"unratified"` or `"unratified-<tag>"` edition markers.
    pub fn is_unratified(&self) -> bool {
        let trimmed = self.0.trim();
        trimmed == kg_contracts::EditionId::UNRATIFIED || trimmed.starts_with("unratified-")
    }

    /// Returns `true` when the edition identifier is non-empty and not marked unratified.
    pub fn is_ratified(&self) -> bool {
        !self.0.trim().is_empty() && !self.is_unratified()
    }
}

macro_rules! contract_id_bridge {
    ($local:ident, $contract:path) => {
        impl TryFrom<&$local> for $contract {
            type Error = kg_contracts::ContractError;

            fn try_from(value: &$local) -> Result<Self, Self::Error> {
                Self::new(value.0.as_str())
            }
        }

        impl TryFrom<$local> for $contract {
            type Error = kg_contracts::ContractError;

            fn try_from(value: $local) -> Result<Self, Self::Error> {
                Self::new(value.0)
            }
        }

        impl From<$contract> for $local {
            fn from(value: $contract) -> Self {
                Self(value.as_str().to_owned())
            }
        }

        impl From<&$contract> for $local {
            fn from(value: &$contract) -> Self {
                Self(value.as_str().to_owned())
            }
        }
    };
}

contract_id_bridge!(LpId, kg_contracts::LpId);
contract_id_bridge!(EditionId, kg_contracts::EditionId);
contract_id_bridge!(PromptId, kg_contracts::PromptId);

/// Distinguishes ratified edition content from zero-rubric symbolic test fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixtureOrigin {
    /// Real curated edition content (subject to independent review and ratification).
    EditionContent,
    /// Technical/symbolic test fixture; strictly earns 0 rubric points.
    SymbolicFixture,
}

impl From<FixtureOrigin> for kg_contracts::FixtureKind {
    fn from(value: FixtureOrigin) -> Self {
        match value {
            FixtureOrigin::EditionContent => Self::Production,
            FixtureOrigin::SymbolicFixture => Self::SymbolicFixture,
        }
    }
}

impl From<kg_contracts::FixtureKind> for FixtureOrigin {
    fn from(value: kg_contracts::FixtureKind) -> Self {
        match value {
            kg_contracts::FixtureKind::Production => Self::EditionContent,
            kg_contracts::FixtureKind::SymbolicFixture => Self::SymbolicFixture,
        }
    }
}

/// High-level domain partition for Scorecard Row 5 macro `50% G : 50% V` reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpDomain {
    Grammar,
    Vocab,
}

/// Difficulty / inventory stratum (`kotogram-lp/v1` lowercase wire format).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    N5,
    N4,
    N3,
    N2,
    N1,
    Cross,
    Unbanded,
}

impl From<Band> for JlptBand {
    fn from(value: Band) -> Self {
        match value {
            Band::N5 => Self::N5,
            Band::N4 => Self::N4,
            Band::N3 => Self::N3,
            Band::N2 => Self::N2,
            Band::N1 => Self::N1,
            Band::Cross => Self::Cross,
            Band::Unbanded => Self::Unbanded,
        }
    }
}

impl From<JlptBand> for Band {
    fn from(value: JlptBand) -> Self {
        match value {
            JlptBand::N5 => Self::N5,
            JlptBand::N4 => Self::N4,
            JlptBand::N3 => Self::N3,
            JlptBand::N2 => Self::N2,
            JlptBand::N1 => Self::N1,
            JlptBand::Cross => Self::Cross,
            JlptBand::Unbanded => Self::Unbanded,
        }
    }
}

/// Explicit graph root classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootKind {
    /// Atomic starter utterance producible with zero prerequisites and zero support.
    AtomicUtterance,
    /// Non-scored starter scaffold usable temporarily in other LPs' prompts before
    /// being introduced itself; must still acquire an unscaffolded graduation route.
    ProvidedScaffold,
}

/// Axis along which a productive hypothesis contrasts target vs. distractors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContrastAxis {
    Semantic,
    Syntactic,
    Morphological,
    Pragmatic,
    Register,
    LexicalSense,
    Orthographic,
    Discourse,
}

/// Falsifiable productive hypothesis for an LP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductionContrast {
    pub contrast_axis: ContrastAxis,
    pub target_choice_tag: String,
    pub default_or_distractor_tags: Vec<String>,
    pub falsifiable_criterion: String,
}

/// A single AND-conjunction inside an LP's disjunctive (DNF) `prereqs` list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrereqBundle {
    pub bundle_id: String,
    pub required: BTreeSet<LpId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale_tag: Option<String>,
}

/// Advisory ordering hint (never blocks static teachability or grading).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftSequenceHint {
    pub target: LpId,
    pub weight: f64,
    pub reason_tag: String,
}

/// Mode for interleaved co-practice scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoPracticeMode {
    InterleaveContrast,
    PairedDrill,
    CompositionalChain,
}

/// Advisory co-practice pair link.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoPracticeLink {
    pub partner: LpId,
    pub mode: CoPracticeMode,
    pub weight: f64,
}

/// Typed interference relation between two confusable LPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfusableRelation {
    NearSynonym,
    FalseFriend,
    Homophone,
    MorphologicalSyncretism,
    ParticleRoleOverlap,
    RegisterMismatch,
    TransitivityPair,
    L1Transfer,
}

/// Directionality of transfer interference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfusableDirection {
    Symmetric,
    Unidirectional,
}

/// Interference edge linking an LP to a sibling confusable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfusableLink {
    pub target: LpId,
    pub relation: ConfusableRelation,
    pub direction: ConfusableDirection,
    pub interference_weight: f64,
    pub disambiguation_axis: String,
}

/// Addressee-oriented politeness (orthogonal to referent honorification & formality).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AddresseePoliteness {
    #[default]
    Unmarked,
    Plain,
    PoliteDesuMasu,
    HyperpoliteGozaimasu,
}

/// Formality and spoken/written medium axis.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FormalityMedium {
    #[default]
    Unmarked,
    Intimate,
    Casual,
    Neutral,
    Formal,
    LiteraryWritten,
}

/// Referent-oriented honorification axis (orthogonal to addressee politeness).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ReferentHonorification {
    #[default]
    Unmarked,
    None,
    Sonkeigo,
    KenjougoI,
    KenjougoIi,
    Bikago,
}

/// Pragmatic speaker stance for sociolinguistic register and gender-indexed speech modeling (D11).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerStance {
    #[default]
    Unmarked,
    Neutral,
    SoftEmpathic,
    BriskCasual,
    AssertiveBlunt,
    Deferential,
    Authoritative,
    Playful,
}

/// Social setting / discourse domain.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DomainSetting {
    #[default]
    Unmarked,
    Everyday,
    Workplace,
    Academic,
    Service,
    Broadcast,
    LegalOfficial,
    Fiction,
}

/// Regional variety marker.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Region {
    #[default]
    Unmarked,
    Standard,
    Kansai,
    Other(String),
}

/// How the lattice grader handles register alternation on this LP.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RegisterGating {
    #[default]
    FlexibleAlternateMeaning,
    RequiredMinPoliteness,
    RequiredExact,
}

/// Orthogonal sociolinguistic register and speaker-stance profile (D11; graded neutrally unless prompted).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RegisterProfile {
    pub addressee_politeness: AddresseePoliteness,
    pub formality_medium: FormalityMedium,
    pub referent_honorification: ReferentHonorification,
    pub speaker_stance: SpeakerStance,
    pub domain_setting: DomainSetting,
    pub region: Region,
    pub register_gating: RegisterGating,
    pub nonstandard_colloquial: bool,
    #[serde(default)]
    pub sociolinguistic_tags: BTreeSet<String>,
}

/// Provenance entry for one frequency/utility source contributing to `UtilityEstimate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UtilitySourceWeight {
    pub source_id: String,
    pub data_card_ref: String,
    pub weight: f64,
    pub normalized_value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<f64>,
}

/// Uncertainty-aware utility estimate (never a naked point estimate).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UtilityEstimate {
    pub point: f64,
    pub lower: f64,
    pub upper: f64,
    pub confidence: f64,
    pub blend_tag: String,
    #[serde(default)]
    pub provenance: Vec<UtilitySourceWeight>,
}

impl UtilityEstimate {
    /// Checks finiteness, interval ordering (`lower <= point <= upper`), and `confidence in (0, 1]`.
    pub fn is_valid(&self) -> bool {
        let core_ok = self.point.is_finite()
            && self.lower.is_finite()
            && self.upper.is_finite()
            && self.confidence.is_finite()
            && self.lower <= self.point
            && self.point <= self.upper
            && self.confidence > 0.0
            && self.confidence <= 1.0;

        core_ok
            && self.provenance.iter().all(|p| {
                p.weight.is_finite()
                    && p.weight >= 0.0
                    && p.normalized_value.is_finite()
                    && p.dispersion
                        .is_none_or(|d| d.is_finite() && (0.0..=1.0).contains(&d))
            })
    }
}

/// Structural shape of a required realization span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanKind {
    Continuous,
    WrapperClause,
    BoundMorpheme,
}

/// Declarative span requirement replacing legacy executable matcher expressions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanRequirement {
    pub role: String,
    pub span_kind: SpanKind,
    pub host_required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachment_constraint: Option<String>,
}

/// Links two or more separated spans forming a discontinuous construction (e.g. `X...Y`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscontinuousGroup {
    pub group_id: String,
    pub member_roles: Vec<String>,
    pub ordered: bool,
}

/// Declarative lattice/span evidence rules for an LP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRules {
    pub required_spans: Vec<SpanRequirement>,
    #[serde(default)]
    pub discontinuous_groups: Vec<DiscontinuousGroup>,
    pub lone_fragment_guard: bool,
    pub register_branch_lock: bool,
    pub accepts_unseen_alt_abstain: bool,
    #[serde(default)]
    pub allowed_evidence_outcomes: BTreeSet<EvidenceKind>,
}

/// Review status for an LP's introduction artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntroStatus {
    Missing,
    Draft,
    Approved,
    Quarantined,
}

/// Model family that authored the human-facing introduction artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorModelFamily {
    ClaudeOpus,
    ClaudeFable,
    OtherUnapproved,
}

impl AuthorModelFamily {
    /// Returns `true` iff authorized to author learner-facing Japanese prose.
    pub fn is_authorized_for_learner_prose(self) -> bool {
        matches!(self, Self::ClaudeOpus | Self::ClaudeFable)
    }
}

/// Metadata linking an LP to its externally stored, independently reviewed introduction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntroSpec {
    pub status: IntroStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intro_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author_model_family: Option<AuthorModelFamily>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviewer_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distinct_intro_prompt_id: Option<PromptId>,
}

impl IntroSpec {
    /// Returns a placeholder `Missing` introduction spec.
    pub fn missing() -> Self {
        Self {
            status: IntroStatus::Missing,
            intro_id: None,
            content_ref: None,
            author_model_family: None,
            author_id: None,
            reviewer_id: None,
            distinct_intro_prompt_id: None,
        }
    }
}

/// Origin event of an LP's lineage record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageOrigin {
    Created,
    SplitFrom,
    MergedFrom,
    DerivedLegacy,
}

/// Lifecycle state of an LP across editions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageStatus {
    Active,
    MergedInto,
    Retired,
}

/// Immutable cross-edition lineage record for conservative evidence migration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lineage {
    pub origin: LineageOrigin,
    #[serde(default)]
    pub parents: Vec<LpId>,
    pub status: LineageStatus,
    #[serde(default)]
    pub superseded_by: Vec<LpId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retired_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_ticket: Option<String>,
}

impl Lineage {
    /// Creates a minimal active `Created` lineage record.
    pub fn created() -> Self {
        Self {
            origin: LineageOrigin::Created,
            parents: Vec::new(),
            status: LineageStatus::Active,
            superseded_by: Vec::new(),
            retired_reason: None,
            review_ticket: None,
        }
    }
}

/// Optional provenance metadata for legacy-derived LPs (never embeds raw legacy text).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceProvenance {
    pub legacy_sha256: String,
    pub disposition: String,
    pub data_card_ref: String,
    pub license_tag: String,
}

/// Complete typed Learning Point record (`kotogram-lp/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LpNode {
    pub id: LpId,
    pub slug: String,
    pub edition: EditionId,
    pub domain: LpDomain,
    pub kind: LpKind,
    pub band: Band,
    pub is_tail: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<RootKind>,
    pub allow_as_temp_scaffold: bool,
    pub fixture_origin: FixtureOrigin,
    #[serde(default)]
    pub morphology_refs: Vec<MorphCellId>,
    pub production_contrast: ProductionContrast,
    #[serde(default)]
    pub prereqs: Vec<PrereqBundle>,
    #[serde(default)]
    pub soft_sequence: Vec<SoftSequenceHint>,
    #[serde(default)]
    pub co_practice: Vec<CoPracticeLink>,
    #[serde(default)]
    pub confusables: Vec<ConfusableLink>,
    pub register_profile: RegisterProfile,
    pub utility: UtilityEstimate,
    pub evidence_rules: EvidenceRules,
    pub intro_spec: IntroSpec,
    pub lineage: Lineage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_provenance: Option<SourceProvenance>,
}

impl LpNode {
    /// Returns `true` if other LPs' prompts may temporarily scaffold this LP during Phase 1.
    pub fn is_in_scaffold_pool(&self) -> bool {
        self.allow_as_temp_scaffold || self.root == Some(RootKind::ProvidedScaffold)
    }

    /// Projects this node to a validated `kg_contracts::LpRef` given the enclosing graph's
    /// fixture origin and optional edition digest.
    pub fn to_contract_ref(
        &self,
        graph_origin: FixtureOrigin,
        edition_digest: Option<&str>,
    ) -> Result<kg_contracts::LpRef, kg_contracts::ContractError> {
        let id = kg_contracts::LpId::try_from(&self.id)?;
        let edition = kg_contracts::EditionId::try_from(&self.edition)?;
        let digest = edition_digest
            .map(kg_contracts::ContentDigest::new)
            .transpose()?;
        let is_symbolic = graph_origin == FixtureOrigin::SymbolicFixture
            || self.fixture_origin == FixtureOrigin::SymbolicFixture
            || self.id.is_symbolic();
        let fixture_kind = if is_symbolic {
            kg_contracts::FixtureKind::SymbolicFixture
        } else {
            kg_contracts::FixtureKind::Production
        };
        let rubric_points_eligible =
            fixture_kind.rubric_points_eligible() && self.edition.is_ratified() && digest.is_some();
        let lp_ref = kg_contracts::LpRef {
            id,
            edition: kg_contracts::EditionRef { edition, digest },
            kind: self.kind,
            band: self.band.into(),
            fixture_kind,
            rubric_points_eligible,
        };
        lp_ref.validate()?;
        Ok(lp_ref)
    }
}

/// Role of a prompt record in `kotogram-prompt/v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptRole {
    IntroOnly,
    ImmediateProbe,
    DelayedReview,
    Holdout,
    AlternateValid,
    ContrastNearMiss,
    NegativeInvalid,
}

/// Approval state of a prompt record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalStatus {
    Draft,
    Approved,
    Quarantined,
    Rejected,
}

/// Structural metadata for a prompt consumed by `kg-graph` (contains no learner prose).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptRecord {
    pub id: PromptId,
    pub target_lp: LpId,
    pub role: PromptRole,
    pub status: ApprovalStatus,
    pub is_holdout: bool,
    #[serde(default)]
    pub required_support: BTreeSet<LpId>,
    #[serde(default)]
    pub scaffolded_support: BTreeSet<LpId>,
    #[serde(default)]
    pub external_scaffolds: BTreeSet<ScaffoldId>,
    pub scaffolds_target: bool,
}

impl PromptRecord {
    /// Returns `true` iff this prompt uses zero scaffolding on target or support.
    pub fn is_unscaffolded(&self) -> bool {
        !self.scaffolds_target
            && self.scaffolded_support.is_empty()
            && self.external_scaffolds.is_empty()
    }

    /// Returns `true` iff this prompt is approved, non-holdout, and an independent production role.
    pub fn is_production_eligible(&self) -> bool {
        self.status == ApprovalStatus::Approved
            && !self.is_holdout
            && matches!(
                self.role,
                PromptRole::ImmediateProbe | PromptRole::DelayedReview
            )
    }
}

/// Complete edition envelope over `G ∪ V` and structural prompt stubs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LpGraph {
    pub schema_version: String,
    pub edition_id: EditionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edition_digest: Option<String>,
    pub fixture_origin: FixtureOrigin,
    #[serde(default)]
    pub external_scaffolds: BTreeSet<ScaffoldId>,
    pub nodes: BTreeMap<LpId, LpNode>,
    #[serde(default)]
    pub prompts: BTreeMap<PromptId, PromptRecord>,
}

impl LpGraph {
    /// Creates an empty graph for the given edition and origin.
    pub fn new(edition_id: impl Into<EditionId>, fixture_origin: FixtureOrigin) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.to_owned(),
            edition_id: edition_id.into(),
            edition_digest: None,
            fixture_origin,
            external_scaffolds: BTreeSet::new(),
            nodes: BTreeMap::new(),
            prompts: BTreeMap::new(),
        }
    }

    /// Projects the graph's edition metadata to a validated `kg_contracts::EditionRef`.
    pub fn to_edition_ref(&self) -> Result<kg_contracts::EditionRef, kg_contracts::ContractError> {
        let edition = kg_contracts::EditionId::try_from(&self.edition_id)?;
        let digest = self
            .edition_digest
            .as_deref()
            .map(kg_contracts::ContentDigest::new)
            .transpose()?;
        Ok(kg_contracts::EditionRef { edition, digest })
    }
}
