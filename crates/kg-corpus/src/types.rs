use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Immutable identifier for a Learning Point (LP).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LpId(pub String);

impl LpId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for LpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Immutable identifier for an approved or staged sentence.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SentenceId(pub String);

impl SentenceId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SentenceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Versioned completeness edition identifier (e.g., `"v1.0.0"` or `"unratified-smoke"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EditionId(pub String);

impl EditionId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EditionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Deterministic SHA-256 hex digest of an immutable corpus snapshot.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SnapshotDigest(pub String);

impl SnapshotDigest {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SnapshotDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Normalized SHA-256 hex hash of sentence surface text used for semantic/exact
/// deduplication and holdout-wall collision prevention.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ContentHash(pub String);

impl ContentHash {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Deterministic privacy-safe identifier for a deduplicated generation ticket.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TicketId(pub String);

impl TicketId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TicketId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for a candidate draft in the mutable staging queue.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DraftId(pub String);

impl DraftId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for DraftId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Computes a deterministic SHA-256 content hash over whitespace-normalized text.
///
/// Trims outer whitespace and collapses internal Unicode whitespace runs to a single
/// ASCII space so superficial whitespace edits cannot bypass holdout-wall or duplicate checks.
pub fn canonical_content_hash(surface: &str) -> ContentHash {
    let normalized = surface.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut hasher = Sha256::new();
    hasher.update(b"kotogram-content/v1\0");
    hasher.update(normalized.as_bytes());
    ContentHash(hex::encode(hasher.finalize()))
}

/// Register / formality axis (hard linguistic constraint; never silently relaxed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Formality {
    Casual,
    Polite,
    Formal,
    Written,
    Kenjougo,
    Sonkeigo,
}

/// Linguistic validity status of a sentence.
///
/// Only `VerifiedValid` candidates may ever be promoted or served.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinguisticValidity {
    VerifiedValid,
    Unverified,
    Invalid,
}

/// Segregation pool enforcing the holdout wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    LiveTraining,
    HoldoutEvaluation,
}

/// Authorized model classes permitted to author human-facing production content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorModelClass {
    ClaudeOpus,
    ClaudeFable,
}

/// Authorship origin tag separating production content from symbolic test fixtures.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContentOrigin {
    AuthoredProduction {
        author_id: String,
        model_class: AuthorModelClass,
    },
    /// Technical test fixture — explicitly earns 0 rubric coverage points and is
    /// blocked from entering `ProductionOnly` snapshots.
    SymbolicFixture { author_id: String },
}

impl ContentOrigin {
    pub fn author_id(&self) -> &str {
        match self {
            Self::AuthoredProduction { author_id, .. } => author_id,
            Self::SymbolicFixture { author_id } => author_id,
        }
    }

    pub fn is_symbolic_fixture(&self) -> bool {
        matches!(self, Self::SymbolicFixture { .. })
    }
}

/// Canonical repo-relative path to Kotogram's licensing catalog (Principal Ruling D12).
pub const PERSONAL_USE_CATALOG_REF: &str = "LICENSING_CONSIDERATIONS.md";

/// Canonical `(card_id, data_card_ref)` entries permitted under
/// [`DataRightsTag::PersonalUseCataloged`] and
/// [`crate::obligations::DistributionMode::PersonalUseCataloged`].
pub const PERSONAL_USE_CATALOGED_DATASETS: &[(&str, &str)] = &[
    ("aozora-bunko", "docs/data-cards/aozora-bunko.md"),
    ("edrdg-jmdict", "docs/data-cards/jmdict-edrdg.md"),
    ("jawiki-ja", "docs/data-cards/jawiki-ja.md"),
    (
        "jpf-jf-standard-irodori",
        "docs/data-cards/jf-standard-irodori.md",
    ),
    ("ninjal-bccwj", "docs/data-cards/bccwj.md"),
    ("ninjal-cejc", "docs/data-cards/cejc.md"),
    ("ninjal-unidic", "docs/data-cards/unidic.md"),
    ("worksapp-sudachidict", "docs/data-cards/sudachidict.md"),
];

/// Permanently rejected third-party datasets that MUST fail closed even under
/// Personal-Use Only (Principal Ruling D12).
pub const REJECTED_DATASETS: &[&str] = &["tatoeba-tanaka", "tatoeba-tanaka-rejected"];

/// Validates that a `PersonalUseCataloged` provenance record references a
/// cataloged (non-rejected) third-party dataset, `LICENSING_CONSIDERATIONS.md`,
/// its canonical `docs/data-cards/<name>.md` card, and a valid 64-hex SHA-256 digest.
pub fn validate_personal_use_catalog_entry(
    source_dataset: &str,
    catalog_ref: &str,
    data_card_ref: &str,
    source_sha256: &str,
) -> Result<(), String> {
    if source_dataset.is_empty() || source_dataset.trim() != source_dataset {
        return Err("source_dataset must be non-empty without outer whitespace".to_string());
    }
    if REJECTED_DATASETS.contains(&source_dataset) {
        return Err(format!(
            "source `{source_dataset}` is permanently rejected and prohibited even under PersonalUseCataloged"
        ));
    }
    let Some((_, expected_card_ref)) = PERSONAL_USE_CATALOGED_DATASETS
        .iter()
        .find(|(id, _)| *id == source_dataset)
    else {
        return Err(format!(
            "uncataloged third-party source `{source_dataset}` is not cataloged in `{PERSONAL_USE_CATALOG_REF}`"
        ));
    };
    if catalog_ref != PERSONAL_USE_CATALOG_REF {
        return Err(format!(
            "catalog_ref `{catalog_ref}` must equal `{PERSONAL_USE_CATALOG_REF}`"
        ));
    }
    if data_card_ref != *expected_card_ref {
        return Err(format!(
            "data_card_ref `{data_card_ref}` does not match canonical data card `{expected_card_ref}` for `{source_dataset}`"
        ));
    }
    kg_contracts::normalize_sha256(source_sha256)
        .map(|_| ())
        .map_err(|detail| format!("invalid source_sha256 for `{source_dataset}`: {detail}"))
}

/// Data rights classification preventing uncataloged or restricted third-party
/// corpus text from leaking into Kotogram snapshots.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DataRightsTag {
    /// 100% original Kotogram-authored content cleared for permissive/MIT distribution.
    OriginalKotogramMit,
    /// Personal-use cataloged provenance (Principal Ruling D12) backed by
    /// `LICENSING_CONSIDERATIONS.md`, a canonical `docs/data-cards/<name>.md`
    /// card, and a pinned SHA-256 digest. Rejected sources (`tatoeba-tanaka*`)
    /// and uncataloged third-party datasets fail closed.
    PersonalUseCataloged {
        source_dataset: String,
        catalog_ref: String,
        data_card_ref: String,
        source_sha256: String,
    },
    /// Non-prose symbolic placeholder strictly for automated tests.
    SymbolicFixtureOnly,
    /// Quarantined / restricted third-party source (e.g., raw CEJC/BCCWJ/Irodori
    /// extracts, Tatoeba/Tanaka, or uncataloged dumps) — NEVER promotable.
    RestrictedQuarantine {
        source_dataset: String,
        reason: String,
    },
}

impl DataRightsTag {
    pub fn is_promotable(&self, allow_symbolic_fixtures: bool) -> bool {
        match self {
            Self::OriginalKotogramMit => true,
            Self::PersonalUseCataloged {
                source_dataset,
                catalog_ref,
                data_card_ref,
                source_sha256,
            } => validate_personal_use_catalog_entry(
                source_dataset,
                catalog_ref,
                data_card_ref,
                source_sha256,
            )
            .is_ok(),
            Self::SymbolicFixtureOnly => allow_symbolic_fixtures,
            Self::RestrictedQuarantine { .. } => false,
        }
    }
}

/// Structured independent-review verification checklist required prior to promotion.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ReviewChecklist {
    pub naturalness_ok: bool,
    pub backtranslation_ok: bool,
    pub spans_verified: bool,
    pub dedup_checked: bool,
    pub rights_cleared: bool,
}

impl ReviewChecklist {
    pub fn all_passed() -> Self {
        Self {
            naturalness_ok: true,
            backtranslation_ok: true,
            spans_verified: true,
            dedup_checked: true,
            rights_cleared: true,
        }
    }

    pub fn missing_checks(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if !self.naturalness_ok {
            missing.push("naturalness_ok");
        }
        if !self.backtranslation_ok {
            missing.push("backtranslation_ok");
        }
        if !self.spans_verified {
            missing.push("spans_verified");
        }
        if !self.dedup_checked {
            missing.push("dedup_checked");
        }
        if !self.rights_cleared {
            missing.push("rights_cleared");
        }
        missing
    }
}

/// Provenance audit record attached to every approved sentence.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Provenance {
    pub origin: ContentOrigin,
    pub rights: DataRightsTag,
    pub source_ticket_id: Option<TicketId>,
    pub reviewer_id: String,
    pub review_checks: ReviewChecklist,
}

impl Provenance {
    /// Deterministic digest of provenance metadata for inclusion in `SpanProof` and snapshot digests.
    pub fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"kotogram-provenance/v1\0");
        // Stable canonical serialization via serde_json on deterministic struct fields.
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        hasher.update(&bytes);
        hex::encode(hasher.finalize())
    }
}

/// Semantic role of a validated UTF-8 byte span inside a sentence surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanRole {
    AnchorPrimary,
    AnchorDiscontinuousPart,
    RequiredSupport,
    OptionalSupport,
    RegisterMarker,
}

/// A validated half-open UTF-8 byte span `[start_byte, end_byte)` within a sentence surface.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TextSpan {
    pub start_byte: usize,
    pub end_byte: usize,
    pub role: SpanRole,
}

impl TextSpan {
    pub fn new(start_byte: usize, end_byte: usize, role: SpanRole) -> Self {
        Self {
            start_byte,
            end_byte,
            role,
        }
    }

    pub fn validate_against(&self, surface: &str) -> Result<(), String> {
        if self.start_byte >= self.end_byte {
            return Err(format!(
                "span [{}, {}) must have start_byte < end_byte",
                self.start_byte, self.end_byte
            ));
        }
        if self.end_byte > surface.len() {
            return Err(format!(
                "span [{}, {}) exceeds surface byte length {}",
                self.start_byte,
                self.end_byte,
                surface.len()
            ));
        }
        if !surface.is_char_boundary(self.start_byte) || !surface.is_char_boundary(self.end_byte) {
            return Err(format!(
                "span [{}, {}) does not align to UTF-8 char boundaries",
                self.start_byte, self.end_byte
            ));
        }
        let slice = &surface[self.start_byte..self.end_byte];
        if slice.trim().is_empty() {
            return Err(format!(
                "span [{}, {}) points to empty/whitespace-only text",
                self.start_byte, self.end_byte
            ));
        }
        Ok(())
    }
}

/// Binds one LP to one or more concrete UTF-8 byte spans (supporting discontinuous constructions).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LpSpanBinding {
    pub lp_id: LpId,
    pub spans: Vec<TextSpan>,
    pub required: bool,
}

/// Validates that a sentence's LP span bindings are structurally sound and cover all anchor LPs.
pub fn validate_span_bindings(
    surface: &str,
    anchor_lps: &BTreeSet<LpId>,
    bindings: &[LpSpanBinding],
) -> Result<(), String> {
    if surface.trim().is_empty() {
        return Err("sentence surface must not be empty or whitespace-only".to_string());
    }
    if anchor_lps.is_empty() {
        return Err("sentence must declare at least one anchor LP".to_string());
    }
    if bindings.is_empty() {
        return Err("sentence must provide at least one LP span binding".to_string());
    }

    let mut seen_lps = BTreeSet::new();
    let mut anchored_with_valid_role = BTreeSet::new();

    for binding in bindings {
        if !seen_lps.insert(&binding.lp_id) {
            return Err(format!(
                "duplicate LP span binding for `{}`; combine discontinuous spans into one binding",
                binding.lp_id
            ));
        }
        if binding.spans.is_empty() {
            return Err(format!(
                "LP `{}` has empty span list; lone/unanchored tags are forbidden",
                binding.lp_id
            ));
        }
        let mut has_anchor_role = false;
        for span in &binding.spans {
            span.validate_against(surface)?;
            if matches!(
                span.role,
                SpanRole::AnchorPrimary | SpanRole::AnchorDiscontinuousPart
            ) {
                has_anchor_role = true;
            }
        }
        if has_anchor_role {
            anchored_with_valid_role.insert(&binding.lp_id);
        }
    }

    for anchor in anchor_lps {
        if !anchored_with_valid_role.contains(anchor) {
            return Err(format!(
                "anchor LP `{anchor}` lacks a validated AnchorPrimary/AnchorDiscontinuousPart span"
            ));
        }
    }

    Ok(())
}

/// Auditable proof returned with every approved sentence match.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanProof {
    pub sentence_id: SentenceId,
    pub snapshot_digest: SnapshotDigest,
    pub anchor_lp: LpId,
    pub anchor_spans: Vec<TextSpan>,
    pub support_bindings: Vec<LpSpanBinding>,
    pub matched_optional_due: Vec<LpId>,
    pub provenance_digest: String,
}

/// Hard register and structural constraints on candidate selection.
///
/// None of these fields may ever be relaxed during `select_or_request`.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SentenceConstraints {
    /// If set, the candidate must exactly match this formality.
    pub required_formality: Option<Formality>,
    /// If non-empty, the candidate's formality must belong to this set.
    pub allowed_formalities: BTreeSet<Formality>,
    /// Speaker/context stance tags that must all be present (never gender stereotypes).
    pub required_stance_tags: BTreeSet<String>,
    /// Speaker/context stance tags that must not be present.
    pub forbidden_stance_tags: BTreeSet<String>,
    /// Optional inclusive minimum Unicode scalar (`char`) count.
    pub min_char_len: Option<usize>,
    /// Optional inclusive maximum Unicode scalar (`char`) count.
    pub max_char_len: Option<usize>,
    /// If true, the anchor LP binding must span >= 2 discontinuous segments.
    pub require_discontinuous_anchor: bool,
}

impl SentenceConstraints {
    pub fn with_formality(formality: Formality) -> Self {
        Self {
            required_formality: Some(formality),
            ..Self::default()
        }
    }

    pub fn matches_attributes(
        &self,
        surface: &str,
        formality: Formality,
        stance_tags: &BTreeSet<String>,
        anchor_span_count: usize,
    ) -> bool {
        if let Some(req) = self.required_formality {
            if formality != req {
                return false;
            }
        }
        if !self.allowed_formalities.is_empty() && !self.allowed_formalities.contains(&formality) {
            return false;
        }
        if !self.required_stance_tags.is_subset(stance_tags) {
            return false;
        }
        if !self.forbidden_stance_tags.is_disjoint(stance_tags) {
            return false;
        }
        let char_len = surface.chars().count();
        if let Some(min_len) = self.min_char_len {
            if char_len < min_len {
                return false;
            }
        }
        if let Some(max_len) = self.max_char_len {
            if char_len > max_len {
                return false;
            }
        }
        if self.require_discontinuous_anchor && anchor_span_count < 2 {
            return false;
        }
        true
    }
}

/// Optional due LP that a sentence may beneficially piggyback (relaxable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedDueLp {
    pub lp_id: LpId,
    pub weight: f64,
}

impl WeightedDueLp {
    pub fn new(lp_id: LpId, weight: f64) -> Self {
        Self { lp_id, weight }
    }
}

/// Learner-local exposure record for one sentence (never exported to generation tickets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoveltyRecord {
    pub exposure_count: u32,
    /// Monotonic logical turn index when last seen (zero wall-clock dependency).
    pub last_seen_turn: u64,
}

/// Learner-local sentence novelty history (relaxable; strictly excluded from ticket dedup keys).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoveltyHistory {
    pub seen: BTreeMap<SentenceId, NoveltyRecord>,
}

impl NoveltyHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_seen(&mut self, sentence_id: SentenceId, turn: u64) {
        self.seen
            .entry(sentence_id)
            .and_modify(|rec| {
                rec.exposure_count = rec.exposure_count.saturating_add(1);
                if turn > rec.last_seen_turn {
                    rec.last_seen_turn = turn;
                }
            })
            .or_insert(NoveltyRecord {
                exposure_count: 1,
                last_seen_turn: turn,
            });
    }

    pub fn is_novel(&self, sentence_id: &SentenceId) -> bool {
        self.seen
            .get(sentence_id)
            .map(|rec| rec.exposure_count == 0)
            .unwrap_or(true)
    }

    pub fn exposure(&self, sentence_id: &SentenceId) -> NoveltyRecord {
        self.seen
            .get(sentence_id)
            .copied()
            .unwrap_or(NoveltyRecord {
                exposure_count: 0,
                last_seen_turn: 0,
            })
    }
}
