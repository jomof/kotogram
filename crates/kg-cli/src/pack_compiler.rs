//! Native pure-Rust staged content pack compiler (`kg corpus build-pack`).
//!
//! Compiles `data/staged/*/content.json` (`kotogram-staged-content/v1`) packs into a
//! deterministic, validated `kotogram-dev-preview/v1` runtime pack JSON with zero prose
//! mutations, zero punctuation/quote surface hacks (relying on `kg-grade`'s
//! `compact_for_match`), zero optional slots in `lp_bindings[*].required_slots`, and
//! full real `kg_grade::GradeSession::submit` verification of every canonical `answer`,
//! canonical `reading`, and contrast near-miss before writing `--out`.

#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use kg_contracts::{
    build_legacy_crosswalk_aliases, sha256_hex, EditionId, FixtureKind, JlptBand,
    LpId as ContractLpId, LpKind, VocabItemId, VocabQuizKind, LEGACY_ID_CROSSWALK_ALIASES,
};
use kg_core::{
    grade_vocab_input, normalize_vocab_surface, VocabConfusable, VocabGradeOutcome, VocabItemSpec,
};
use kg_corpus::obligations::{is_unratified_edition_id, load_vocab_obligations_file, VocabTier};
use kg_grade::{
    is_bare_particle, EvidenceKind, GradeSession, HostStemPartial, LpId, LpSpanBinding,
    OrderingConstraint, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SentenceAlternative, SessionStatus, SlotId, SlotSpec, TurnOutcome,
};
use kg_rpc::{
    contains_raw_lp_id, is_kana_for_ruby_reading, is_kanji_for_ruby, merge_ruby_segments,
    near_miss_hint_leaks_answer, split_ruby_segments, AnswerGlossPart, RubySegment,
    SelfTeachExample, TeachExampleParts,
};
use kg_schedule::{compute_unlock_bonus, DependentBundle, ProbedLpInput, RankingConfig};
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

/// Canonical schema identifier emitted for compiled runtime/preview packs.
pub const COMPILED_PACK_SCHEMA: &str = "kotogram-dev-preview/v1";

/// Expected input schema identifier for staged content files.
pub const STAGED_CONTENT_SCHEMA: &str = "kotogram-staged-content/v1";

/// Canonical pack author marker reused verbatim from `build_preview_v6.py`.
const PACK_AUTHOR: &str = "opus-5.6-high";

/// Canonical foundational pack discovery order matching `build_preview_v6.py`.
const CANONICAL_FOUNDATIONAL_PACKS: &[&str] = &[
    "starter",
    "p1",
    "p2a",
    "p2b",
    "p3",
    "bridge-b",
    "morph-bridge",
];

const BOUND_SUFFIX_ROLES: &[&str] = &[
    "PRED.POL",
    "PRED.PASS",
    "PRED.IRU",
    "PRED.PAST",
    "PRED.GIVE",
    "COND.MO",
    "COND.COP",
    "COND.IRU",
    "QUOTE.P",
    "QUOTE.COP",
    "QUOTE.TO",
    "SCENE.WO",
    "WO",
    "ASK.Q",
    "Q",
    "SFP",
];

const REGISTER_ROLES: &[&str] = &[
    "PRED",
    "PRED.STEM",
    "PRED.POL",
    "PRED.PASS",
    "PRED.IRU",
    "PRED.PAST",
    "PRED.TE",
    "PRED.GIVE",
    "ASK.PRED",
    "COP",
    "NEG.COP",
    "DENY",
    "CLOSE",
];

const NOMINAL_PARTICLES: &[&str] = &[
    "を", "が", "は", "に", "で", "へ", "と", "も", "の", "から", "まで", "より",
];

const NON_NOUN_SUFFIX_ROLES: &[&str] = &[
    "QUOTE.P", "QUOTE.TO", "COND.MO", "Q", "ASK.Q", "SFP", "COP", "NEG.COP",
];

const NON_NOUN_HOST_ROLES: &[&str] = &[
    "PRED",
    "PRED.STEM",
    "PRED.TE",
    "PRED.POL",
    "PRED.PAST",
    "PRED.IRU",
    "PRED.PASS",
    "PRED.GIVE",
    "IMP",
    "V",
    "VERB",
    "ASK",
    "ASK.PRED",
    "QUOTE",
    "QUOTE.PRED",
    "QUOTE.COP",
    "COND.TE",
    "COND.COP",
    "COND.IRU",
    "NEG",
    "COP",
    "NEG.COP",
    "DENY",
    "CLOSE",
];

/// Configuration options for [`compile_staged_dir`] and [`build_pack_to_file`].
#[derive(Debug, Clone, Default)]
pub struct BuildPackOptions {
    pub allow_unratified: bool,
    pub edition_id: Option<String>,
    pub prose_ruby_path: Option<PathBuf>,
}

/// Authored `kotogram-dev-preview/v1` UI chrome labels reused verbatim from
/// `build_preview_v6.py` / `curator-preview/pack.json` (zero new prose).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledPackLabels {
    pub preview: String,
    pub teach: String,
    pub example: String,
    pub practice: String,
    pub so_far: String,
    pub more_needed: String,
    pub placed: String,
    pub not_placed: String,
    pub duplicate: String,
    pub bind: String,
    pub register_mismatch: String,
    pub order: String,
    pub complete: String,
    pub hint: String,
    pub answer: String,
    pub challenge: String,
    pub actions: String,
    #[serde(rename = "continue")]
    pub continue_label: String,
    pub stop: String,
    pub again: String,
    pub saved: String,
    pub review: String,
}

impl CompiledPackLabels {
    fn existing_preview_labels() -> Self {
        Self {
            preview: "Development preview. These lessons are still being checked, and there is no score.".to_owned(),
            teach: "New".to_owned(),
            example: "Example".to_owned(),
            practice: "Your turn".to_owned(),
            so_far: "So far".to_owned(),
            more_needed: "[more needed]".to_owned(),
            placed: "Placed.".to_owned(),
            not_placed: "Not placed. Try again, or use :challenge if you think it's valid.".to_owned(),
            duplicate: "That part is already in your sentence.".to_owned(),
            bind: "Type this together with the word it attaches to.".to_owned(),
            register_mismatch: "The meaning fits, but the prompt asks for a different level of politeness.".to_owned(),
            order: "Not placed. Those parts need a different order.".to_owned(),
            complete: "Complete.".to_owned(),
            hint: "Hint (the rest of this item counts as done with help)".to_owned(),
            answer: "One accepted answer".to_owned(),
            challenge: "Set aside. That answer doesn't count for or against you.".to_owned(),
            actions: "Type all or part of the sentence, then press Enter. Commands: :hint :giveup :challenge :next :quit".to_owned(),
            continue_label: "Press Enter to continue.".to_owned(),
            stop: "This is a good place to stop. Type :quit to leave.".to_owned(),
            again: "Optional practice. It doesn't change your reviews.".to_owned(),
            saved: "Saved.".to_owned(),
            review: "Review".to_owned(),
        }
    }
}

/// Single compiled item matching `kotogram-dev-preview/v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledPackItem {
    pub id: String,
    pub target_lp: String,
    pub explanation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation_ruby: Option<Vec<RubySegment>>,
    pub example: String,
    #[serde(flatten)]
    pub example_parts: TeachExampleParts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_teach_example: Option<SelfTeachExample>,
    pub prompt: String,
    pub support: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub support_lps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prereq_lps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prereq_any_of: Vec<Vec<String>>,
    pub hint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint_ruby: Option<Vec<RubySegment>>,
    pub answer: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answer_ruby: Vec<RubySegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answer_glosses: Vec<AnswerGlossPart>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slot_ruby: BTreeMap<String, Vec<RubySegment>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_host_partials: Vec<HostStemPartial>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sentence_alternatives: Vec<SentenceAlternative>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub near_miss_hints: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub near_miss_hints_ruby: BTreeMap<String, BTreeMap<String, Vec<RubySegment>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub off_target_notes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub off_target_notes_ruby: BTreeMap<String, Vec<RubySegment>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<JlptBand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_tail: Option<bool>,
    pub lattice: RealizationLattice,
}

/// Compiled `kotogram-dev-preview/v1` runtime/preview pack document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledPack {
    pub schema: String,
    pub edition_id: String,
    pub rubric_eligible: bool,
    pub author: String,
    pub rubric_points: u64,
    pub labels: CompiledPackLabels,
    pub items: Vec<CompiledPackItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_items: Vec<VocabItemSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lp_utilities: BTreeMap<String, f64>,
}

/// Deterministic JSON summary emitted to stdout by `kg corpus build-pack`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildPackSummary {
    pub schema: String,
    pub edition_id: String,
    pub pack_sha256: String,
    pub pack_count: usize,
    pub unique_lp_count: usize,
    pub item_count: usize,
    pub vocab_item_count: usize,
    pub slot_count: usize,
    pub verified_canonical_count: usize,
    pub false_nm_completions: usize,
    pub near_miss_hints_clean: usize,
    pub near_miss_hints_skipped: usize,
    pub alt_compiled_count: usize,
    pub alt_dropped_count: usize,
    pub rubric_eligible: bool,
}

/// In-memory output of [`compile_staged_dir`].
#[allow(dead_code)] // `pack` and `encoded_json` are inspected by library callers/tests.
#[derive(Debug, Clone)]
pub struct CompiledPackArtifact {
    pub pack: CompiledPack,
    pub encoded_json: String,
    pub summary: BuildPackSummary,
}

#[derive(Debug, Deserialize)]
struct StagedContentFile {
    schema: String,
    #[serde(default)]
    edition: Option<String>,
    #[serde(default)]
    rubric_eligible: bool,
    #[serde(default)]
    staging_status: Option<String>,
    #[serde(default)]
    excluded_held_lp_ids: Vec<String>,
    #[serde(default)]
    quarantined_lps: Vec<QuarantinedLpEntry>,
    #[serde(default)]
    excluded_quarantined_file_lp_ids: Vec<String>,
    #[serde(default)]
    quarantined_file_lps: Vec<QuarantinedFileLpEntry>,
    #[serde(default)]
    excluded_defect_lp_ids: Vec<String>,
    #[serde(default)]
    overlaps: Vec<OverlapDecl>,
    learning_points: Vec<StagedLp>,
}

#[derive(Debug, Deserialize)]
struct QuarantinedLpEntry {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    held_sentence_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct QuarantinedFileLpEntry {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    lp_id: Option<String>,
    #[serde(default)]
    held_sentence_ids: Vec<String>,
    #[serde(default)]
    sentences: Vec<MinimalSentenceRef>,
}

#[derive(Debug, Deserialize)]
struct MinimalSentenceRef {
    #[serde(default)]
    id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OverlapDecl {
    lp: String,
    #[serde(default)]
    sentences_here: Vec<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct StagedVocabSpec {
    canonical_lemma: String,
    canonical_reading: String,
    pos: String,
    #[serde(default)]
    jmdict_ent_seq: Option<u64>,
    #[serde(default)]
    jmdict_sense_index: Option<u32>,
    #[serde(default = "default_true")]
    standalone_eligible: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedLp {
    id: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    band: Option<String>,
    #[serde(default)]
    root: Option<bool>,
    #[serde(default)]
    is_tail: Option<bool>,
    #[serde(default)]
    is_holdout: Option<bool>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    explanation: Option<String>,
    #[serde(default)]
    intro_spec: Option<StagedIntroSpec>,
    #[serde(default)]
    production_contrast: Option<StagedProductionContrast>,
    #[serde(default)]
    vocab_spec: Option<StagedVocabSpec>,
    #[serde(default)]
    vocab_cue: Option<String>,
    #[serde(default)]
    confusables: Vec<StagedConfusable>,
    #[serde(default)]
    prereqs: Option<StagedPrereqs>,
    #[serde(default)]
    evidence_rules: Option<StagedEvidenceRules>,
    #[serde(default)]
    contrast_near_misses: Vec<StagedNearMiss>,
    sentences: Vec<StagedSentence>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StagedConfusable {
    Id(String),
    Detailed {
        #[serde(default)]
        lp: Option<String>,
        #[serde(default)]
        lp_id: Option<String>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        relation: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct StagedIntroSpec {
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StagedProductionContrast {
    Text(String),
    Object {
        #[serde(default)]
        summary: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct StagedPrereqs {
    #[serde(default)]
    any_of: Vec<StagedPrereqEntry>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StagedPrereqEntry {
    Bundle { all_of: Vec<String> },
    Single(String),
}

#[derive(Debug, Clone, Deserialize)]
struct StagedEvidenceRules {
    #[serde(default)]
    optional_roles: Vec<String>,
    #[serde(default)]
    required_spans: Vec<StagedRequiredSpan>,
    #[serde(default)]
    discontinuous_groups: Vec<StagedDiscontinuousGroup>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedRequiredSpan {
    #[serde(default)]
    role: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedDiscontinuousGroup {
    #[serde(default)]
    member_roles: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Deserialize)]
struct StagedNearMiss {
    japanese: String,
    reading: String,
    #[serde(default)]
    against: Option<String>,
    #[serde(default)]
    applies_to: Option<StringOrVec>,
    #[serde(default)]
    grading: Option<String>,
    #[serde(default)]
    expected_target_evidence: Option<String>,
    #[serde(default)]
    expected_blamed_evidence: Option<String>,
    #[serde(default)]
    blame_lp_id: Option<String>,
    #[serde(default)]
    fails_lps: Vec<String>,
    #[serde(default)]
    error_class: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    why: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StagedSupportLp {
    Id(String),
    Obj { lp: String },
}

#[derive(Debug, Clone, Deserialize)]
struct StagedSentence {
    id: String,
    role: String,
    #[serde(default)]
    is_holdout: Option<bool>,
    japanese: String,
    reading: String,
    prompt_en: String,
    #[serde(default)]
    idiomatic: Option<String>,
    #[serde(default)]
    idiomatic_en: Option<String>,
    #[serde(default)]
    literal: Option<String>,
    #[serde(default)]
    literal_en: Option<String>,
    register: StagedRegister,
    #[serde(default)]
    register_gating: Option<String>,
    #[serde(default)]
    evidence: Option<StagedSentenceEvidence>,
    #[serde(default)]
    target_spans: Vec<StagedTargetSpan>,
    #[serde(default)]
    support_lps: Vec<StagedSupportLp>,
    slots: Vec<StagedSlot>,
    #[serde(default)]
    valid_alternatives: Vec<StagedAlternative>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedRegister {
    #[serde(default)]
    honorific: Option<String>,
    #[serde(default)]
    channel: Option<String>,
    #[serde(default)]
    formality: Option<String>,
    #[serde(default)]
    politeness: Option<String>,
    #[serde(default)]
    policy: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedSentenceEvidence {
    #[serde(default)]
    optional_slots: Vec<String>,
    #[serde(default)]
    target_slots: Vec<String>,
    #[serde(default)]
    host_slots: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedTargetSpan {
    #[serde(default)]
    slots: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedSlotPart {
    text: String,
    reading: String,
    #[serde(default)]
    lps: Vec<String>,
    #[serde(default)]
    form_lps: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedSlot {
    slot: String,
    text: String,
    reading: String,
    #[serde(default)]
    span: Option<[usize; 2]>,
    #[serde(default)]
    group: Option<String>,
    #[serde(default)]
    lps: Vec<String>,
    #[serde(default)]
    form_lps: Vec<String>,
    #[serde(default)]
    parts: Vec<StagedSlotPart>,
}

#[derive(Debug, Clone, Deserialize)]
struct StagedAlternative {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    japanese: String,
    #[serde(default)]
    reading: String,
    register: StagedRegister,
    verdict: String,
    #[serde(default)]
    note: Option<String>,
    slots: Vec<StagedSlot>,
}

#[derive(Debug, Clone)]
struct NormalizedNearMiss {
    japanese: String,
    reading: String,
    fails_lps: Vec<String>,
    role: Option<String>,
    raw_role: Option<String>,
    error_class: Option<String>,
    why: Option<String>,
}

#[derive(Debug, Clone)]
struct SentenceEntry {
    source_lp: StagedLp,
    sentence: StagedSentence,
}

#[derive(Debug, Clone)]
struct MergedLpRecord {
    id: String,
    batches: Vec<String>,
    b_idx: usize,
    o_idx: usize,
    vocab_kind: Option<LpKind>,
    domain: Option<String>,
    band: String,
    root: bool,
    is_tail: bool,
    is_holdout: bool,
    explanation: String,
    production_contrast_summary: String,
    vocab_spec: Option<StagedVocabSpec>,
    vocab_cue: Option<String>,
    confusables: Vec<(String, String)>,
    prereqs_list: Vec<StagedPrereqs>,
    sent_entries: Vec<SentenceEntry>,
    nms_by_sid: BTreeMap<String, Vec<NormalizedNearMiss>>,
}

struct DiscoveredContentPack {
    name: String,
    content_path: PathBuf,
}

struct ProseHashes {
    target_lp: String,
    explanation: String,
    prompt: String,
    answer: String,
}

struct CompiledItemCheckInput {
    reading: String,
    raw_near_misses: Vec<NormalizedNearMiss>,
    full_credit_alts: Vec<(String, String)>,
}

/// Compile all `<staged_dir>/*/content.json` packs into a validated runtime/preview
/// pack JSON and write it to `out_path`, returning the deterministic summary.
pub fn build_pack_to_file(
    staged_dir: &Path,
    out_path: &Path,
    options: &BuildPackOptions,
) -> Result<BuildPackSummary> {
    ensure_safe_pack_output_path(out_path)?;
    let artifact = compile_staged_dir(staged_dir, options)?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }
    }
    fs::write(out_path, artifact.encoded_json.as_bytes())
        .with_context(|| format!("failed to write compiled pack {}", out_path.display()))?;

    Ok(artifact.summary)
}

/// Compile, lattice-validate, and `kg-grade`-verify all `<staged_dir>/*/content.json`
/// packs in memory without touching `--out`.
pub fn compile_staged_dir(
    staged_dir: &Path,
    options: &BuildPackOptions,
) -> Result<CompiledPackArtifact> {
    let mut prose_ruby_table =
        load_optional_prose_ruby_table(staged_dir, options.prose_ruby_path.as_deref())?;

    let discovered = discover_staged_content_packs(staged_dir)?;
    let pack_count = discovered.len();

    let mut merged_by_id: BTreeMap<String, MergedLpRecord> = BTreeMap::new();
    let mut all_held_lp_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_held_sentence_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_quarantined_file_lp_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_quarantined_file_sentence_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_defect_lp_ids: BTreeSet<String> = BTreeSet::new();
    let mut declared_overlaps_by_batch: BTreeMap<String, BTreeMap<String, BTreeSet<String>>> =
        BTreeMap::new();

    let mut any_unratified = false;
    let mut observed_editions: BTreeSet<String> = BTreeSet::new();

    for (b_idx, pack) in discovered.iter().enumerate() {
        let raw_bytes = fs::read(&pack.content_path).with_context(|| {
            format!(
                "failed to read staged content pack {}",
                pack.content_path.display()
            )
        })?;
        let raw = std::str::from_utf8(&raw_bytes).map_err(|e| {
            anyhow!(
                "staged pack {:?} content.json is not valid UTF-8: {}",
                pack.name,
                sanitize_single_line(&e.to_string())
            )
        })?;
        reject_duplicate_json_keys(raw, &format!("staged pack {:?} content.json", pack.name))?;
        let doc: StagedContentFile = serde_json::from_str(raw).map_err(|e| {
            anyhow!(
                "failed to parse staged pack {:?} content.json: {}",
                pack.name,
                sanitize_single_line(&e.to_string())
            )
        })?;

        if doc.schema != STAGED_CONTENT_SCHEMA {
            bail!(
                "staged pack {:?} has unsupported schema {:?}, expected {:?}",
                pack.name,
                doc.schema,
                STAGED_CONTENT_SCHEMA
            );
        }

        let pack_edition = doc
            .edition
            .as_deref()
            .unwrap_or(EditionId::UNRATIFIED)
            .trim();
        let validated_edition = EditionId::new(pack_edition).map_err(|e| {
            anyhow!(
                "staged pack {:?} has invalid edition {:?}: {}",
                pack.name,
                pack_edition,
                sanitize_single_line(&e.to_string())
            )
        })?;
        observed_editions.insert(validated_edition.as_str().to_owned());

        let pack_is_unratified = !validated_edition.is_ratified()
            || is_unratified_edition_id(validated_edition.as_str())
            || !doc.rubric_eligible
            || doc
                .staging_status
                .as_deref()
                .is_some_and(|st| st != "ratified")
            || doc
                .learning_points
                .iter()
                .any(|lp| lp.status.as_deref() != Some("approved"));
        if pack_is_unratified {
            any_unratified = true;
        }

        let mut batch_held: BTreeSet<String> = doc.excluded_held_lp_ids.iter().cloned().collect();
        all_held_lp_ids.extend(batch_held.iter().cloned());

        for q in &doc.quarantined_lps {
            all_held_sentence_ids.extend(q.held_sentence_ids.iter().cloned());
            if let Some(qid) = q.id.as_deref().filter(|s| !s.is_empty()) {
                batch_held.insert(qid.to_owned());
                all_held_lp_ids.insert(qid.to_owned());
            }
        }

        let mut batch_qfile: BTreeSet<String> = doc
            .excluded_quarantined_file_lp_ids
            .iter()
            .cloned()
            .collect();
        for q in &doc.quarantined_file_lps {
            if let Some(qid) =
                q.id.as_deref()
                    .or(q.lp_id.as_deref())
                    .filter(|s| !s.is_empty())
            {
                batch_qfile.insert(qid.to_owned());
            }
            for s in &q.sentences {
                if let Some(sid) = s.id.as_deref().filter(|s| !s.is_empty()) {
                    all_quarantined_file_sentence_ids.insert(sid.to_owned());
                }
            }
            all_quarantined_file_sentence_ids.extend(q.held_sentence_ids.iter().cloned());
        }
        all_quarantined_file_lp_ids.extend(batch_qfile.iter().cloned());

        let batch_defect: BTreeSet<String> = doc.excluded_defect_lp_ids.iter().cloned().collect();
        all_defect_lp_ids.extend(batch_defect.iter().cloned());

        let batch_overlaps = declared_overlaps_by_batch
            .entry(pack.name.clone())
            .or_default();
        for ov in &doc.overlaps {
            let entry = batch_overlaps.entry(ov.lp.clone()).or_default();
            entry.extend(ov.sentences_here.iter().cloned());
        }

        for (o_idx, lp) in doc.learning_points.into_iter().enumerate() {
            let lid = lp.id.clone();
            if batch_held.contains(&lid) {
                bail!("staged pack {:?} leaked its own held LP {lid}", pack.name);
            }
            if batch_qfile.contains(&lid) {
                bail!(
                    "staged pack {:?} leaked its own quarantined-file LP {lid}",
                    pack.name
                );
            }
            if batch_defect.contains(&lid) {
                bail!("staged pack {:?} leaked its own defect LP {lid}", pack.name);
            }
            if lp.sentences.is_empty() {
                bail!(
                    "staged pack {:?} LP {lid} contains zero sentences",
                    pack.name
                );
            }

            let explanation = get_explanation(&lp)?;
            let vocab_kind = lp.kind.as_deref().and_then(parse_vocab_lp_kind);
            let domain = lp.domain.clone();
            let is_holdout = lp.is_holdout == Some(true);
            let is_tail = lp
                .is_tail
                .unwrap_or_else(|| lp.band.as_deref() == Some("N1"));
            let pc_summary = get_pc_summary_raw(&lp).to_owned();
            if let Some(ref vs) = lp.vocab_spec {
                if vs.canonical_lemma.trim().is_empty()
                    || vs.canonical_reading.trim().is_empty()
                    || vs.pos.trim().is_empty()
                    || vs.jmdict_ent_seq == Some(0)
                {
                    bail!(
                        "staged pack {:?} LP {lid} has invalid vocab_spec metadata",
                        pack.name
                    );
                }
                let _ = vs.jmdict_sense_index;
            }
            if let Some(ref cue) = lp.vocab_cue {
                if cue.is_empty() || cue != cue.trim() {
                    bail!(
                        "staged pack {:?} LP {lid} has empty or untrimmed vocab_cue",
                        pack.name
                    );
                }
            }
            let vocab_spec = lp.vocab_spec.clone();
            let vocab_cue = lp.vocab_cue.clone();
            let confusables = extract_staged_confusables(&lp.confusables);
            let nms_map = extract_near_misses_for_lp(&lp);
            let sent_entries: Vec<SentenceEntry> = lp
                .sentences
                .iter()
                .cloned()
                .map(|sentence| SentenceEntry {
                    source_lp: lp.clone(),
                    sentence,
                })
                .collect();
            let prereqs = lp
                .prereqs
                .clone()
                .unwrap_or(StagedPrereqs { any_of: Vec::new() });

            if let Some(rec) = merged_by_id.get_mut(&lid) {
                rec.batches.push(pack.name.clone());
                if rec.vocab_kind.is_none() {
                    rec.vocab_kind = vocab_kind;
                }
                if rec.domain.is_none() {
                    rec.domain = domain;
                }
                rec.root |= lp.root == Some(true);
                rec.is_tail |= is_tail;
                rec.is_holdout |= is_holdout;
                if rec.production_contrast_summary.trim().is_empty()
                    && !pc_summary.trim().is_empty()
                {
                    rec.production_contrast_summary = pc_summary;
                }
                if rec.vocab_spec.is_none() {
                    rec.vocab_spec = vocab_spec;
                }
                if rec.vocab_cue.is_none() {
                    rec.vocab_cue = vocab_cue;
                }
                for conf in confusables {
                    if !rec.confusables.iter().any(|(sid, _)| sid == &conf.0) {
                        rec.confusables.push(conf);
                    }
                }
                rec.prereqs_list.push(prereqs);
                rec.sent_entries.extend(sent_entries);
                for (sid, nms) in nms_map {
                    rec.nms_by_sid.entry(sid).or_default().extend(nms);
                }
            } else {
                merged_by_id.insert(
                    lid.clone(),
                    MergedLpRecord {
                        id: lid,
                        batches: vec![pack.name.clone()],
                        b_idx,
                        o_idx,
                        vocab_kind,
                        domain,
                        band: lp.band.unwrap_or_else(|| "N5".to_owned()),
                        root: lp.root == Some(true),
                        is_tail,
                        is_holdout,
                        explanation,
                        production_contrast_summary: pc_summary,
                        vocab_spec,
                        vocab_cue,
                        confusables,
                        prereqs_list: vec![prereqs],
                        sent_entries,
                        nms_by_sid: nms_map,
                    },
                );
            }
        }
    }

    let resolved_edition_id = resolve_edition_posture(EditionPostureInput {
        any_unratified,
        observed_editions: &observed_editions,
        allow_unratified: options.allow_unratified,
        requested_edition_id: options.edition_id.as_deref(),
    })?;
    let compiled_is_ratified = !any_unratified
        && resolved_edition_id != EditionId::UNRATIFIED
        && !is_unratified_edition_id(&resolved_edition_id);

    if merged_by_id.is_empty() {
        bail!(
            "staged directory {} yielded zero learning points",
            staged_dir.display()
        );
    }

    verify_exclusion_integrity(
        &merged_by_id,
        &all_held_lp_ids,
        &all_held_sentence_ids,
        &all_quarantined_file_lp_ids,
        &all_quarantined_file_sentence_ids,
        &all_defect_lp_ids,
        &declared_overlaps_by_batch,
    )?;

    let ordered = topological_band_order(&merged_by_id)?;
    let unique_lp_count = ordered.len();

    let vocab_items = compile_vocab_items(&ordered)?;
    let lp_gloss_map = build_lp_gloss_map(&ordered, &vocab_items);

    let mut items = Vec::new();
    let mut check_inputs = Vec::new();
    let mut source_prose_hashes: BTreeMap<String, ProseHashes> = BTreeMap::new();
    let mut vocab_prose_hashes: BTreeMap<String, VocabProseSources> = BTreeMap::new();
    let mut seen_item_ids: BTreeSet<String> = BTreeSet::new();
    let mut near_miss_hints_clean = 0usize;
    let mut near_miss_hints_skipped = 0usize;
    let mut alt_compiled_count = 0usize;
    let mut alt_dropped_count = 0usize;

    for rec in &ordered {
        let lid = &rec.id;
        if rec.vocab_kind.is_some()
            && (!rec.production_contrast_summary.trim().is_empty() || rec.vocab_cue.is_some())
        {
            vocab_prose_hashes.insert(lid.clone(), VocabProseSources::from_record(rec));
        }
        let primary_explanation = &rec.explanation;
        let explanation_ruby = prose_ruby_table
            .as_mut()
            .map(|table| table.resolve(lid, None, "explanation", primary_explanation))
            .transpose()?
            .flatten();
        let prereq_any_of = extract_prereq_any_of(&rec.prereqs_list, lid)?;
        let accepted_sents: Vec<&StagedSentence> = rec
            .sent_entries
            .iter()
            .map(|e| &e.sentence)
            .filter(|s| !is_holdout_sentence(s))
            .collect();

        if rec.is_holdout || accepted_sents.is_empty() {
            continue;
        }

        for entry in &rec.sent_entries {
            let sent = &entry.sentence;
            if is_holdout_sentence(sent) {
                continue;
            }
            let sid = &sent.id;
            if !seen_item_ids.insert(sid.clone()) {
                bail!("duplicate compiled item id {sid:?}");
            }

            source_prose_hashes.insert(
                sid.clone(),
                ProseHashes {
                    target_lp: sha256_hex(lid.as_bytes()),
                    explanation: sha256_hex(primary_explanation.as_bytes()),
                    prompt: sha256_hex(sent.prompt_en.as_bytes()),
                    answer: sha256_hex(sent.japanese.as_bytes()),
                },
            );

            let nms_for_sent = rec.nms_by_sid.get(sid).map(Vec::as_slice).unwrap_or(&[]);
            let built = build_lattice(lid, &entry.source_lp, sent, nms_for_sent)?;
            near_miss_hints_clean += built.near_miss_hints_clean;
            near_miss_hints_skipped += built.near_miss_hints_skipped;
            alt_compiled_count += built.alt_compiled_count;
            alt_dropped_count += built.alt_dropped_count;
            let support_lps = extract_sentence_support_lps(sent, lid)?;
            let hint = make_hint(&entry.source_lp, sent)?;
            let hint_ruby = prose_ruby_table
                .as_mut()
                .map(|table| table.resolve(lid, Some(sid), "hint", &hint))
                .transpose()?
                .flatten();
            let near_miss_hints_ruby = if let Some(table) = prose_ruby_table.as_ref() {
                let mut out: BTreeMap<String, BTreeMap<String, Vec<RubySegment>>> = BTreeMap::new();
                for (slot_id, by_surface) in &built.near_miss_hints {
                    for (canon_display, hint_text) in by_surface {
                        let label = format!("{lid}:{sid}:near_miss_hint:{slot_id}");
                        if let Some(segs) =
                            table.resolve_optional_entries_only(&label, hint_text)?
                        {
                            out.entry(slot_id.clone())
                                .or_default()
                                .insert(canon_display.clone(), segs);
                        }
                    }
                }
                out
            } else {
                BTreeMap::new()
            };

            let mut resolved_alt_notes: BTreeMap<usize, (String, Option<Vec<RubySegment>>)> =
                BTreeMap::new();
            for (orig_idx, alt) in sent.valid_alternatives.iter().enumerate() {
                if alt.verdict != "meaning_ok_no_target_credit" {
                    continue;
                }
                let Some(raw_note) = alt.note.as_deref() else {
                    continue;
                };
                if raw_note.trim().is_empty() {
                    continue;
                }
                let alt_item_id = alt
                    .id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("{sid}#alt{}", orig_idx + 1));
                let note_ruby = prose_ruby_table
                    .as_mut()
                    .map(|table| table.resolve(lid, Some(&alt_item_id), "alt_note", raw_note))
                    .transpose()?
                    .flatten();
                resolved_alt_notes.insert(orig_idx, (raw_note.to_owned(), note_ruby));
            }
            let mut off_target_notes: BTreeMap<String, String> = BTreeMap::new();
            let mut off_target_notes_ruby: BTreeMap<String, Vec<RubySegment>> = BTreeMap::new();
            for (orig_idx, keys) in built.alt_note_keys {
                let Some((note_text, note_ruby)) = resolved_alt_notes.get(&orig_idx) else {
                    continue;
                };
                for key in keys {
                    if !key.is_empty() && !off_target_notes.contains_key(&key) {
                        off_target_notes.insert(key.clone(), note_text.clone());
                        if let Some(segs) = note_ruby {
                            off_target_notes_ruby.insert(key, segs.clone());
                        }
                    }
                }
            }

            let example_sent = select_example(sent, &accepted_sents);
            let item = CompiledPackItem {
                id: sid.clone(),
                target_lp: lid.clone(),
                explanation: primary_explanation.clone(),
                explanation_ruby: explanation_ruby.clone(),
                example: make_example(example_sent)?,
                example_parts: make_example_parts(lid, sent, example_sent)?,
                self_teach_example: Some(make_self_teach_example(lid, sent)?),
                prompt: sent.prompt_en.clone(),
                support: extract_support_glosses(sent, lid),
                support_lps,
                prereq_lps: Vec::new(),
                prereq_any_of: prereq_any_of.clone(),
                hint,
                hint_ruby,
                answer: sent.japanese.clone(),
                answer_ruby: sentence_ruby_segments(sent),
                answer_glosses: build_answer_glosses(sent, &lp_gloss_map),
                slot_ruby: built.slot_ruby,
                slot_host_partials: built.slot_host_partials,
                sentence_alternatives: built.sentence_alternatives,
                near_miss_hints: built.near_miss_hints,
                near_miss_hints_ruby,
                off_target_notes,
                off_target_notes_ruby,
                band: Some(parse_jlpt_band(&rec.band)),
                is_tail: Some(rec.is_tail),
                lattice: built.lattice,
            };
            items.push(item);
            check_inputs.push(CompiledItemCheckInput {
                reading: sent.reading.clone(),
                raw_near_misses: nms_for_sent.to_vec(),
                full_credit_alts: built.verified_full_credit_alts,
            });
        }
    }

    fill_unambiguous_blank_answer_glosses(&mut items);

    let mut defined_lps: BTreeSet<String> = items.iter().map(|it| it.target_lp.clone()).collect();
    for spec in &vocab_items {
        defined_lps.insert(spec.lp_id.as_str().to_owned());
    }
    let crosswalk_aliases = build_legacy_crosswalk_aliases(&defined_lps);
    if !crosswalk_aliases.is_empty() {
        normalize_compiled_items_crosswalk(&mut items, &crosswalk_aliases);
    }

    if let Some(table) = &prose_ruby_table {
        table.verify_all_contextual_consumed()?;
    }

    let mut slot_count = 0usize;
    let mut verified_canonical_count = 0usize;
    let mut false_nm_completions = 0usize;

    for (item, check) in items.iter().zip(check_inputs.iter()) {
        let expected = source_prose_hashes
            .get(&item.id)
            .ok_or_else(|| anyhow!("missing prose hash record for {}", item.id))?;
        if sha256_hex(item.target_lp.as_bytes()) != expected.target_lp
            || sha256_hex(item.explanation.as_bytes()) != expected.explanation
            || sha256_hex(item.prompt.as_bytes()) != expected.prompt
            || sha256_hex(item.answer.as_bytes()) != expected.answer
        {
            bail!("prose mutation detected on item {}", item.id);
        }

        item.lattice
            .validate()
            .map_err(|err| anyhow!("compiled lattice invalid for {}: {err:?}", item.id))?;
        item.lattice
            .validate_sentence_alternatives(&item.sentence_alternatives)
            .map_err(|err| {
                anyhow!(
                    "compiled sentence_alternatives invalid for {}: {err:?}",
                    item.id
                )
            })?;
        item.lattice
            .validate_host_partials(&item.slot_host_partials)
            .map_err(|err| {
                anyhow!(
                    "compiled slot_host_partials invalid for {}: {err:?}",
                    item.id
                )
            })?;

        let opt_ids: BTreeSet<&SlotId> = item
            .lattice
            .slots
            .iter()
            .filter(|s| s.optional)
            .map(|s| &s.id)
            .collect();
        for binding in &item.lattice.lp_bindings {
            for sid in &binding.required_slots {
                if opt_ids.contains(sid) {
                    bail!(
                        "optional slot {} appeared in lp_bindings.required_slots for {}",
                        sid,
                        item.id
                    );
                }
            }
        }

        slot_count += item.lattice.slots.len();
        verify_item_ruby_invariants(item)?;

        verify_canonical_submission(item, &item.answer, "answer")?;
        verify_canonical_submission(item, &check.reading, "reading")?;
        verified_canonical_count += 1;

        for (alt_jp, alt_rd) in &check.full_credit_alts {
            verify_full_credit_alt_submission(item, alt_jp, "alt_japanese")?;
            if !alt_rd.is_empty() && alt_rd != alt_jp {
                verify_full_credit_alt_submission(item, alt_rd, "alt_reading")?;
            }
        }

        false_nm_completions += count_false_near_miss_completions(item, &check.raw_near_misses)?;
    }

    if false_nm_completions > 0 {
        bail!(
            "compiled pack failed near-miss safety gate: {false_nm_completions} false near-miss completion(s)"
        );
    }

    for spec in &vocab_items {
        let expected = vocab_prose_hashes
            .get(spec.lp_id.as_str())
            .ok_or_else(|| anyhow!("missing vocab prose hash for {}", spec.vocab_item_id))?;
        if !expected.matches_prompt_and_hints(&spec.prompt_token, &spec.hint_cues) {
            bail!(
                "prose mutation detected on vocab item {}",
                spec.vocab_item_id
            );
        }
    }

    let vocab_item_count = vocab_items.len();
    let lp_utilities = compute_compiled_lp_utilities(staged_dir, &ordered, &items, &vocab_items)?;
    let pack = CompiledPack {
        schema: COMPILED_PACK_SCHEMA.to_owned(),
        edition_id: resolved_edition_id.clone(),
        rubric_eligible: compiled_is_ratified,
        author: PACK_AUTHOR.to_owned(),
        rubric_points: 0,
        labels: CompiledPackLabels::existing_preview_labels(),
        items,
        vocab_items,
        lp_utilities,
    };

    let mut encoded_json = serde_json::to_string(&pack).map_err(|e| {
        anyhow!(
            "failed to serialize compiled pack JSON: {}",
            sanitize_single_line(&e.to_string())
        )
    })?;
    encoded_json.push('\n');

    crate::preview::parse_and_validate_pack_bytes(encoded_json.as_bytes())
        .context("compiled pack failed preview validator")?;
    kg_rpc::parse_preview_pack_bytes(encoded_json.as_bytes()).map_err(|err| {
        anyhow!(
            "compiled pack failed kg-rpc pack loader: {}",
            err.static_message()
        )
    })?;

    let pack_sha256 = sha256_hex(encoded_json.as_bytes());
    let summary = BuildPackSummary {
        schema: COMPILED_PACK_SCHEMA.to_owned(),
        edition_id: resolved_edition_id,
        pack_sha256,
        pack_count,
        unique_lp_count,
        item_count: pack.items.len(),
        vocab_item_count,
        slot_count,
        verified_canonical_count,
        false_nm_completions,
        near_miss_hints_clean,
        near_miss_hints_skipped,
        alt_compiled_count,
        alt_dropped_count,
        rubric_eligible: compiled_is_ratified,
    };

    Ok(CompiledPackArtifact {
        pack,
        encoded_json,
        summary,
    })
}

struct EditionPostureInput<'a> {
    any_unratified: bool,
    observed_editions: &'a BTreeSet<String>,
    allow_unratified: bool,
    requested_edition_id: Option<&'a str>,
}

fn resolve_edition_posture(input: EditionPostureInput<'_>) -> Result<String> {
    if let Some(requested) = input.requested_edition_id {
        EditionId::new(requested).map_err(|e| {
            anyhow!(
                "invalid --edition-id: {}",
                sanitize_single_line(&e.to_string())
            )
        })?;
    }

    let requested_is_unratified = input
        .requested_edition_id
        .is_some_and(|ed| ed == EditionId::UNRATIFIED || is_unratified_edition_id(ed));

    if input.any_unratified || requested_is_unratified {
        if !input.allow_unratified {
            bail!("refusing to compile unratified staged drafts without --allow-unratified");
        }
        if let Some(requested) = input.requested_edition_id {
            if requested != EditionId::UNRATIFIED {
                bail!(
                    "unratified staged drafts must carry edition_id {:?}; refusing --edition-id {:?}",
                    EditionId::UNRATIFIED,
                    sanitize_single_line(requested)
                );
            }
        }
        return Ok(EditionId::UNRATIFIED.to_owned());
    }

    if input.observed_editions.len() != 1 {
        bail!(
            "ratified staged packs disagree on edition identifier: editions {:?} cannot be mixed",
            input.observed_editions
        );
    }

    let only = input
        .observed_editions
        .iter()
        .next()
        .ok_or_else(|| anyhow!("no staged packs discovered"))?;
    if let Some(requested) = input.requested_edition_id {
        if requested != only {
            bail!(
                "staged packs carry edition {:?}; refusing mismatched --edition-id {:?}",
                only,
                sanitize_single_line(requested)
            );
        }
        return Ok(requested.to_owned());
    }
    Ok(only.clone())
}

fn verify_exclusion_integrity(
    merged_by_id: &BTreeMap<String, MergedLpRecord>,
    all_held_lp_ids: &BTreeSet<String>,
    all_held_sentence_ids: &BTreeSet<String>,
    all_quarantined_file_lp_ids: &BTreeSet<String>,
    all_quarantined_file_sentence_ids: &BTreeSet<String>,
    all_defect_lp_ids: &BTreeSet<String>,
    declared_overlaps_by_batch: &BTreeMap<String, BTreeMap<String, BTreeSet<String>>>,
) -> Result<()> {
    let included_lps: BTreeSet<&str> = merged_by_id.keys().map(String::as_str).collect();
    let included_sents: BTreeSet<&str> = merged_by_id
        .values()
        .flat_map(|rec| rec.sent_entries.iter().map(|e| e.sentence.id.as_str()))
        .collect();

    if let Some(leaked) = all_quarantined_file_lp_ids
        .iter()
        .find(|lid| included_lps.contains(lid.as_str()))
    {
        bail!("quarantined-file LP leaked into compiled pack: {leaked}");
    }
    if let Some(leaked) = all_quarantined_file_sentence_ids
        .iter()
        .find(|sid| included_sents.contains(sid.as_str()))
    {
        bail!("quarantined-file sentence leaked into compiled pack: {leaked}");
    }
    if let Some(leaked) = all_defect_lp_ids
        .iter()
        .find(|lid| included_lps.contains(lid.as_str()))
    {
        bail!("defect-excluded LP leaked into compiled pack: {leaked}");
    }
    if let Some(leaked) = all_held_sentence_ids
        .iter()
        .find(|sid| included_sents.contains(sid.as_str()))
    {
        bail!("held sentence leaked into compiled pack: {leaked}");
    }

    for lid in all_held_lp_ids {
        let Some(rec) = merged_by_id.get(lid) else {
            continue;
        };
        for batch in &rec.batches {
            let declared_for_lp = declared_overlaps_by_batch
                .get(batch)
                .and_then(|map| map.get(lid));
            let Some(declared_sids) = declared_for_lp else {
                bail!(
                    "held LP {lid} appeared in batch {batch:?} without an explicit overlap declaration"
                );
            };
            if !declared_sids.is_empty() {
                for entry in &rec.sent_entries {
                    if !declared_sids.contains(&entry.sentence.id) {
                        bail!(
                            "re-authored held LP {lid} sentence {} is not listed in {batch:?} overlaps",
                            entry.sentence.id
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

fn verify_submission_outcome(item: &CompiledPackItem, input: &str, label: &str) -> Result<()> {
    let mut session = GradeSession::with_side_tables(
        item.lattice.clone(),
        item.slot_host_partials.clone(),
        item.sentence_alternatives.clone(),
    )
    .map_err(|err| anyhow!("failed to initialize GradeSession for {}: {err:?}", item.id))?;
    let turn = session.submit(input);
    if turn.status != SessionStatus::Completed {
        bail!(
            "{label} failed to complete for {}: status={:?} outcome={:?}",
            item.id,
            turn.status,
            turn.outcome
        );
    }
    match &turn.outcome {
        TurnOutcome::Filled {
            completed_sentence: true,
            is_alternate_meaning: false,
            ..
        } => {}
        other => {
            bail!(
                "{label} produced non-canonical outcome for {}: {other:?}",
                item.id
            );
        }
    }
    if !turn.metrics.independent_first_attempt || !turn.metrics.one_shot_sentence_fluency {
        bail!(
            "{label} did not achieve one-shot independent fluency for {}",
            item.id
        );
    }
    let target_lp = LpId::from(item.target_lp.as_str());
    if turn.cumulative_evidence.get(&target_lp) != Some(&EvidenceKind::UnaidedCorrect) {
        bail!(
            "{label} did not record UnaidedCorrect on target LP {} for {}: got {:?}",
            item.target_lp,
            item.id,
            turn.cumulative_evidence.get(&target_lp)
        );
    }
    Ok(())
}

fn verify_canonical_submission(item: &CompiledPackItem, input: &str, label: &str) -> Result<()> {
    verify_submission_outcome(item, input, &format!("canonical {label}"))
}

fn verify_full_credit_alt_submission(
    item: &CompiledPackItem,
    input: &str,
    label: &str,
) -> Result<()> {
    verify_submission_outcome(item, input, &format!("full_credit {label}"))
}

fn count_false_near_miss_completions(
    item: &CompiledPackItem,
    raw_near_misses: &[NormalizedNearMiss],
) -> Result<usize> {
    let mut false_completions = 0usize;

    let mut ordered_slots: Vec<&SlotSpec> = item.lattice.slots.iter().collect();
    ordered_slots.sort_by_key(|s| s.display_order);

    let canon_displays: Vec<&str> = ordered_slots
        .iter()
        .map(|slot| {
            slot.realizations
                .iter()
                .find(|r| !r.is_contrast_near_miss)
                .map(|r| r.canonical_display.as_str())
                .unwrap_or("")
        })
        .collect();

    for (slot_pos, slot) in ordered_slots.iter().enumerate() {
        for real in &slot.realizations {
            if !real.is_contrast_near_miss {
                continue;
            }
            for surf in &real.accepted_surfaces {
                let mut single_session = GradeSession::with_side_tables(
                    item.lattice.clone(),
                    item.slot_host_partials.clone(),
                    item.sentence_alternatives.clone(),
                )
                .map_err(|err| {
                    anyhow!("GradeSession init failed for {} NM check: {err:?}", item.id)
                })?;
                let single_turn = single_session.submit(surf);
                if single_turn.status == SessionStatus::Completed
                    || matches!(single_turn.outcome, TurnOutcome::Filled { .. })
                {
                    false_completions += 1;
                }

                let mut full_nm = String::new();
                for (i, disp) in canon_displays.iter().enumerate() {
                    if i == slot_pos {
                        full_nm.push_str(surf);
                    } else {
                        full_nm.push_str(disp);
                    }
                }
                full_nm.push_str(&item.lattice.terminal_punctuation);
                let mut full_session = GradeSession::with_side_tables(
                    item.lattice.clone(),
                    item.slot_host_partials.clone(),
                    item.sentence_alternatives.clone(),
                )
                .map_err(|err| {
                    anyhow!(
                        "GradeSession init failed for {} full-NM check: {err:?}",
                        item.id
                    )
                })?;
                let full_turn = full_session.submit(&full_nm);
                if full_turn.status == SessionStatus::Completed {
                    false_completions += 1;
                }
            }
        }
    }

    for nm in raw_near_misses {
        for candidate in [&nm.japanese, &nm.reading] {
            let mut session = GradeSession::with_side_tables(
                item.lattice.clone(),
                item.slot_host_partials.clone(),
                item.sentence_alternatives.clone(),
            )
            .map_err(|err| {
                anyhow!(
                    "GradeSession init failed for {} raw-NM check: {err:?}",
                    item.id
                )
            })?;
            let turn = session.submit(candidate);
            if turn.status == SessionStatus::Completed {
                false_completions += 1;
            }
        }
    }

    Ok(false_completions)
}

fn discover_staged_content_packs(dir: &Path) -> Result<Vec<DiscoveredContentPack>> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("failed to read staged directory {}", dir.display()))?;
    let mut packs = Vec::new();

    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to inspect entry in staged directory {}",
                dir.display()
            )
        })?;
        let path = entry.path();
        let meta = fs::metadata(&path)
            .with_context(|| format!("failed to stat staged entry {}", path.display()))?;
        if !meta.is_dir() {
            continue;
        }
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            bail!(
                "staged pack directory name {:?} in {} is not valid UTF-8",
                os_name,
                dir.display()
            );
        };
        let content_path = path.join("content.json");
        match fs::metadata(&content_path) {
            Ok(content_meta) => {
                if !content_meta.is_file() {
                    bail!(
                        "staged pack {:?} has content.json that is not a regular file",
                        name
                    );
                }
                packs.push(DiscoveredContentPack {
                    name: name.to_owned(),
                    content_path,
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to stat staged content file {}",
                        content_path.display()
                    )
                });
            }
        }
    }

    if packs.is_empty() {
        bail!(
            "no staged packs containing content.json found in {}",
            dir.display()
        );
    }

    packs.sort_by(|a, b| pack_sort_key(&a.name).cmp(&pack_sort_key(&b.name)));
    Ok(packs)
}

fn pack_sort_key(name: &str) -> (u8, u64, &str) {
    if let Some(pos) = CANONICAL_FOUNDATIONAL_PACKS
        .iter()
        .position(|&known| known == name)
    {
        return (0, pos as u64, name);
    }
    if let Some(rest) = name.strip_prefix("batch") {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(num) = rest.parse::<u64>() {
                return (1, num, name);
            }
        }
    }
    (2, 0, name)
}

fn is_cjk(ch: char) -> bool {
    ('\u{3400}'..='\u{4DBF}').contains(&ch) || ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ch == '々'
}

fn is_predicate_host_slot(sl: &StagedSlot) -> bool {
    sl.slot.starts_with("PRED")
        || matches!(
            sl.slot.as_str(),
            "BEN" | "DIR" | "TRY" | "ASP" | "V" | "VERB" | "AUX"
        )
}

fn slot_has_lex_lp(sl: &StagedSlot) -> bool {
    sl.lps.iter().any(|lp| lp.starts_with("lp:lex."))
        || sl
            .parts
            .iter()
            .any(|p| p.lps.iter().any(|lp| lp.starts_with("lp:lex.")))
}

fn is_bound_suffix(prev: Option<&StagedSlot>, sl: &StagedSlot) -> bool {
    if is_bare_particle(&sl.text) {
        return true;
    }
    if sl.slot.ends_with(".P") {
        return true;
    }
    if !BOUND_SUFFIX_ROLES.contains(&sl.slot.as_str()) {
        return false;
    }
    // Verb-phrase `PRED.*` continuations only attach to a preceding predicate/auxiliary
    // host and never when the slot introduces a new `lp:lex.*` content verb.
    if sl.slot.starts_with("PRED.") {
        return prev.is_some_and(is_predicate_host_slot) && !slot_has_lex_lp(sl);
    }
    true
}

fn merge_slots<'a>(slots: &'a [StagedSlot], sent_jp: &str) -> Vec<Vec<&'a StagedSlot>> {
    let jp_chars: Vec<char> = sent_jp.chars().collect();
    let mut groups: Vec<Vec<&'a StagedSlot>> = Vec::new();

    for sl in slots {
        let mut crosses_clause_punct = false;
        let prev_slot = groups
            .last()
            .and_then(|last_group| last_group.last().copied());
        if let Some(prev) = prev_slot {
            if let (Some(prev_span), Some(cur_span)) = (prev.span, sl.span) {
                let end = prev_span[1];
                let start = cur_span[0];
                if end <= start && start <= jp_chars.len() {
                    crosses_clause_punct = jp_chars[end..start]
                        .iter()
                        .any(|&ch| matches!(ch, '、' | '。' | '？' | '！'));
                }
            }
        }
        if !groups.is_empty() && !crosses_clause_punct && is_bound_suffix(prev_slot, sl) {
            if let Some(last) = groups.last_mut() {
                last.push(sl);
            }
        } else {
            groups.push(vec![sl]);
        }
    }

    let mut merged: Vec<Vec<&'a StagedSlot>> = Vec::new();
    let mut i = 0usize;
    while i < groups.len() {
        let mut g = groups[i].clone();
        while (is_bare_particle(&concat_readings(&g)) || is_bare_particle(&concat_texts(&g)))
            && i + 1 < groups.len()
        {
            i += 1;
            g.extend(groups[i].iter().copied());
        }
        merged.push(g);
        i += 1;
    }
    merged
}

fn concat_readings(group: &[&StagedSlot]) -> String {
    let mut out = String::new();
    for sl in group {
        out.push_str(&sl.reading);
    }
    out
}

fn concat_texts(group: &[&StagedSlot]) -> String {
    let mut out = String::new();
    for sl in group {
        out.push_str(&sl.text);
    }
    out
}

fn map_register(reg: &StagedRegister) -> Register {
    match reg.honorific.as_deref().unwrap_or("none") {
        "sonkeigo" => return Register::Sonkeigo,
        "kenjougo" | "kenjougo_i" | "kenjougo_ii" => return Register::Kenjougo,
        _ => {}
    }
    if reg.channel.as_deref() == Some("written") {
        return Register::Written;
    }
    if reg.formality.as_deref() == Some("formal") {
        return Register::Formal;
    }
    if matches!(
        reg.politeness.as_deref(),
        Some("polite_desu_masu" | "polite")
    ) {
        return Register::Polite;
    }
    if reg.formality.as_deref() == Some("casual") {
        return Register::Casual;
    }
    Register::Plain
}

fn norm_no_punct(s: &str) -> String {
    s.trim_end_matches(['。', '？', '！', '?', '!', '.'])
        .chars()
        .filter(|&c| !matches!(c, '、' | '。' | '？' | '！'))
        .collect()
}

fn get_explanation(lp: &StagedLp) -> Result<String> {
    if let Some(expl) = lp.explanation.as_deref().filter(|s| !s.is_empty()) {
        return Ok(expl.to_owned());
    }
    if let Some(text) = lp
        .intro_spec
        .as_ref()
        .and_then(|i| i.text.as_deref())
        .filter(|s| !s.is_empty())
    {
        return Ok(text.to_owned());
    }
    bail!("LP {} has neither explanation nor intro_spec.text", lp.id)
}

fn get_idiomatic(sent: &StagedSentence) -> Result<&str> {
    if let Some(s) = sent.idiomatic.as_deref().filter(|s| !s.is_empty()) {
        return Ok(s);
    }
    if let Some(s) = sent.idiomatic_en.as_deref().filter(|s| !s.is_empty()) {
        return Ok(s);
    }
    bail!(
        "sentence {} has neither idiomatic nor idiomatic_en",
        sent.id
    )
}

fn get_literal_or_idiomatic(sent: &StagedSentence) -> Result<&str> {
    if let Some(s) = sent.literal.as_deref().filter(|s| !s.is_empty()) {
        return Ok(s);
    }
    if let Some(s) = sent.literal_en.as_deref().filter(|s| !s.is_empty()) {
        return Ok(s);
    }
    get_idiomatic(sent)
}

fn get_pc_summary_raw(lp: &StagedLp) -> &str {
    match lp.production_contrast.as_ref() {
        Some(StagedProductionContrast::Text(s)) => s.as_str(),
        Some(StagedProductionContrast::Object { summary }) => summary.as_deref().unwrap_or(""),
        None => "",
    }
}

fn get_pc_summary(lp: &StagedLp) -> &str {
    get_pc_summary_raw(lp).trim()
}

fn format_cjk_gloss(text: &str, reading: &str) -> Option<String> {
    (text.chars().any(is_cjk) && text != reading).then(|| format!("{text} ({reading})"))
}

fn contains_lp(lps: &[String], target_lp: &str) -> bool {
    lps.iter().any(|lp| lp == target_lp)
}

fn insert_validated_non_target_lp(
    out: &mut BTreeSet<String>,
    raw_lp: &str,
    target_lp: &str,
    context: &str,
) -> Result<()> {
    let trimmed = raw_lp.trim();
    if trimmed.is_empty() || trimmed == target_lp {
        return Ok(());
    }
    ContractLpId::new(trimmed)
        .map_err(|err| anyhow!("invalid {context} LP ID {trimmed:?} for {target_lp}: {err}"))?;
    out.insert(trimmed.to_owned());
    Ok(())
}

/// Collect sorted, deduplicated non-target LP IDs required by a canonical sentence.
fn extract_sentence_support_lps(sent: &StagedSentence, target_lp: &str) -> Result<Vec<String>> {
    let mut out = BTreeSet::new();
    for entry in &sent.support_lps {
        let lp = match entry {
            StagedSupportLp::Id(id) => id.as_str(),
            StagedSupportLp::Obj { lp } => lp.as_str(),
        };
        insert_validated_non_target_lp(&mut out, lp, target_lp, "support_lps")?;
    }
    for sl in &sent.slots {
        for lp in sl.lps.iter().chain(sl.form_lps.iter()) {
            insert_validated_non_target_lp(&mut out, lp, target_lp, "slot")?;
        }
        for pt in &sl.parts {
            for lp in pt.lps.iter().chain(pt.form_lps.iter()) {
                insert_validated_non_target_lp(&mut out, lp, target_lp, "slot_part")?;
            }
        }
    }
    Ok(out.into_iter().collect())
}

/// Collect sorted, deduplicated DNF (`any_of` of `all_of`) non-target LP prerequisite branches.
fn extract_prereq_any_of(
    prereqs_list: &[StagedPrereqs],
    target_lp: &str,
) -> Result<Vec<Vec<String>>> {
    let mut branches: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut any_raw = false;
    for prereqs in prereqs_list {
        for entry in &prereqs.any_of {
            any_raw = true;
            let deps: Vec<&str> = match entry {
                StagedPrereqEntry::Bundle { all_of } => all_of.iter().map(String::as_str).collect(),
                StagedPrereqEntry::Single(s) => vec![s.as_str()],
            };
            let mut branch = BTreeSet::new();
            for dep in deps {
                insert_validated_non_target_lp(&mut branch, dep, target_lp, "prereq")?;
            }
            if branch.is_empty() {
                // An empty disjunctive branch is already satisfied with zero prerequisites.
                return Ok(Vec::new());
            }
            branches.insert(branch.into_iter().collect());
        }
    }
    if !any_raw {
        return Ok(Vec::new());
    }
    Ok(branches.into_iter().collect())
}

// Canonical `LEGACY_ID_CROSSWALK_ALIASES` and `build_legacy_crosswalk_aliases`
// are imported from `kg_contracts` so `kg-cli` and `kg-rpc` share one source of truth.
const _: &[(&str, &str)] = LEGACY_ID_CROSSWALK_ALIASES;

fn normalize_sorted_string_vec(
    lps: &mut Vec<String>,
    exclude_lp: Option<&str>,
    aliases: &BTreeMap<String, String>,
) {
    let mut unique = BTreeSet::new();
    for lp in std::mem::take(lps) {
        let mapped = aliases.get(&lp).cloned().unwrap_or(lp);
        if exclude_lp != Some(mapped.as_str()) {
            unique.insert(mapped);
        }
    }
    *lps = unique.into_iter().collect();
}

fn normalize_prereq_any_of(
    branches: &mut Vec<Vec<String>>,
    target_lp: &str,
    aliases: &BTreeMap<String, String>,
) {
    if branches.is_empty() {
        return;
    }
    let mut unique_branches = BTreeSet::new();
    for mut branch in std::mem::take(branches) {
        normalize_sorted_string_vec(&mut branch, Some(target_lp), aliases);
        if branch.is_empty() {
            // An empty disjunctive branch is already satisfied with zero prerequisites.
            return;
        }
        unique_branches.insert(branch);
    }
    *branches = unique_branches.into_iter().collect();
}

fn normalize_sorted_grade_lps(
    lps: &mut Vec<LpId>,
    exclude_lp: Option<&str>,
    aliases: &BTreeMap<String, String>,
) {
    let mut unique = BTreeSet::new();
    for lp in std::mem::take(lps) {
        let mapped = aliases.get(&lp.0).cloned().unwrap_or(lp.0);
        if exclude_lp != Some(mapped.as_str()) {
            unique.insert(mapped);
        }
    }
    *lps = unique.into_iter().map(LpId).collect();
}

fn normalize_ordered_grade_lps(lps: &mut Vec<LpId>, aliases: &BTreeMap<String, String>) {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(lps.len());
    for lp in std::mem::take(lps) {
        let mapped = aliases.get(&lp.0).cloned().unwrap_or(lp.0);
        if seen.insert(mapped.clone()) {
            out.push(LpId(mapped));
        }
    }
    *lps = out;
}

fn normalize_compiled_items_crosswalk(
    items: &mut [CompiledPackItem],
    aliases: &BTreeMap<String, String>,
) {
    if aliases.is_empty() {
        return;
    }
    for item in items {
        normalize_sorted_string_vec(&mut item.support_lps, Some(&item.target_lp), aliases);
        normalize_sorted_string_vec(&mut item.prereq_lps, Some(&item.target_lp), aliases);
        normalize_prereq_any_of(&mut item.prereq_any_of, &item.target_lp, aliases);
        for slot in &mut item.lattice.slots {
            for real in &mut slot.realizations {
                normalize_ordered_grade_lps(&mut real.probed_lps, aliases);
                normalize_sorted_grade_lps(&mut real.exposed_lps, Some(&item.target_lp), aliases);
                normalize_ordered_grade_lps(&mut real.contrast_failed_lps, aliases);
            }
        }
        for binding in &mut item.lattice.lp_bindings {
            if let Some(canonical) = aliases.get(&binding.lp_id.0) {
                binding.lp_id = LpId::from(canonical.as_str());
            }
        }
        for alt in &mut item.sentence_alternatives {
            normalize_ordered_grade_lps(&mut alt.probed_lps, aliases);
            normalize_sorted_grade_lps(&mut alt.exposed_lps, Some(&item.target_lp), aliases);
        }
    }
}

/// Collect `text (reading)` glosses for non-target CJK slots and subparts.
///
/// Target slots (listed in `evidence.target_slots` or carrying `target_lp` in `lps`/`form_lps`)
/// and subparts carrying `target_lp` are excluded—along with any matching gloss repeated on
/// another slot—so the Practice reading scaffold never reveals the quizzed answer.
fn extract_support_glosses(sent: &StagedSentence, target_lp: &str) -> Vec<String> {
    let target_slots: BTreeSet<&str> = sent
        .evidence
        .as_ref()
        .map(|ev| ev.target_slots.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let mut blocked: BTreeSet<String> = BTreeSet::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for sl in &sent.slots {
        let is_target_slot = target_slots.contains(sl.slot.as_str())
            || sl
                .group
                .as_deref()
                .filter(|grp| !grp.is_empty())
                .is_some_and(|grp| target_slots.contains(grp))
            || contains_lp(&sl.lps, target_lp)
            || contains_lp(&sl.form_lps, target_lp);
        if sl.parts.is_empty() {
            if let Some(entry) = format_cjk_gloss(&sl.text, &sl.reading) {
                if is_target_slot {
                    blocked.insert(entry);
                } else if seen.insert(entry.clone()) {
                    out.push(entry);
                }
            }
            continue;
        }
        if is_target_slot {
            if let Some(entry) = format_cjk_gloss(&sl.text, &sl.reading) {
                blocked.insert(entry);
            }
        }
        for pt in &sl.parts {
            let is_target_part = is_target_slot
                || contains_lp(&pt.lps, target_lp)
                || contains_lp(&pt.form_lps, target_lp);
            if let Some(entry) = format_cjk_gloss(&pt.text, &pt.reading) {
                if is_target_part {
                    blocked.insert(entry);
                } else if seen.insert(entry.clone()) {
                    out.push(entry);
                }
            }
        }
    }
    if !blocked.is_empty() {
        out.retain(|entry| !blocked.contains(entry));
    }
    out
}

fn build_lp_gloss_map(
    ordered: &[MergedLpRecord],
    vocab_items: &[VocabItemSpec],
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for spec in vocab_items {
        let token = sanitize_single_line(&spec.prompt_token);
        if !token.is_empty() && !contains_raw_lp_id(&token) {
            map.entry(spec.lp_id.as_str().to_owned()).or_insert(token);
        }
    }
    for rec in ordered {
        if rec.is_holdout || map.contains_key(&rec.id) {
            continue;
        }
        let candidate = if rec.vocab_kind.is_some() || rec.id.starts_with("lp:lex.") {
            single_slot_intro_gloss(rec)
                .or_else(|| extract_contrast_head_raw(&rec.production_contrast_summary))
        } else {
            extract_contrast_head_raw(&rec.production_contrast_summary)
        }
        .or_else(|| {
            let trimmed = rec.production_contrast_summary.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
        if let Some(raw) = candidate {
            let clean = sanitize_single_line(&raw);
            if !clean.is_empty() && !contains_raw_lp_id(&clean) {
                map.insert(rec.id.clone(), clean);
            }
        }
    }
    map
}

fn is_numbered_subslot(slot: &str, prefix: &str) -> bool {
    slot.strip_prefix(prefix)
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn is_verbal_inflection_suffix(prev: &StagedSlot, sl: &StagedSlot) -> bool {
    // A full verb/lexeme slot (e.g. `PRED.TE` carrying `lp:lex.*`) is its own word
    // and must never merge as an inflectional suffix onto a preceding particle or noun.
    if slot_has_lex_lp(sl) {
        return false;
    }
    if sl.slot.starts_with("PRED.") {
        let is_pred_suffix = matches!(
            sl.slot.as_str(),
            "PRED.POL" | "PRED.PASS" | "PRED.IRU" | "PRED.PAST" | "PRED.TE" | "PRED.GIVE"
        ) || (sl.slot != "PRED.STEM"
            && !sl.slot.ends_with(".P")
            && !sl.lps.is_empty()
            && sl.lps.iter().all(|lp| lp.starts_with("lp:morph.")));
        if is_pred_suffix
            && is_predicate_host_slot(prev)
            && !prev.slot.ends_with(".P")
            && !is_numbered_subslot(&prev.slot, "PRED.")
        {
            return true;
        }
    }
    if matches!(sl.slot.as_str(), "COND.MO" | "COND.COP" | "COND.IRU") {
        return prev.slot.starts_with("COND.")
            && !prev.slot.ends_with(".P")
            && !is_numbered_subslot(&prev.slot, "COND.");
    }
    if matches!(
        sl.text.as_str(),
        "ます" | "ました" | "ません" | "ませんでした" | "ましょう"
    ) && !prev.slot.ends_with(".P")
        && !is_bare_particle(&prev.text)
    {
        return is_predicate_host_slot(prev)
            || prev.lps.iter().chain(prev.form_lps.iter()).any(|lp| {
                lp.starts_with("lp:lex.")
                    || lp.starts_with("lp:morph.")
                    || lp.starts_with("lp:gram.te-")
            });
    }
    false
}

fn is_suppressed_dict_morph_lp(lp: &str) -> bool {
    lp.starts_with("lp:morph.dict.")
        || matches!(lp, "lp:morph.irreg-kuru.core" | "lp:morph.irreg-suru.core")
}

fn is_conjunction_ga_context(slot_text: &str, prev_slot: Option<&StagedSlot>) -> bool {
    slot_text == "が"
        && prev_slot.is_some_and(|prev| {
            matches!(prev.slot.as_str(), "COP" | "PRED" | "PRED.POL" | "PRED.PAST")
                || prev.text.ends_with("です")
                || prev.text.ends_with("ます")
                || prev.text.ends_with("ました")
                || prev.text.ends_with("ません")
                || prev.text.ends_with("ませんでした")
                || prev.text.ends_with("だった")
                || prev.text.ends_with("なかった")
        })
}

fn is_te_form_slot_text(text: &str) -> bool {
    text.ends_with('て') || text.ends_with('で')
}

fn normalize_slot_lp_for_gloss<'a>(
    lp: &'a str,
    slot_text: &str,
    prev_slot: Option<&StagedSlot>,
) -> std::borrow::Cow<'a, str> {
    if lp == "lp:gram.ga.subject" && is_conjunction_ga_context(slot_text, prev_slot) {
        return std::borrow::Cow::Borrowed("lp:gram.ga.but");
    }
    if is_te_form_slot_text(slot_text) {
        if let Some(suffix) = lp.strip_prefix("lp:morph.plain-past.") {
            return std::borrow::Cow::Owned(format!("lp:morph.te-form.{suffix}"));
        }
    }
    std::borrow::Cow::Borrowed(lp)
}

fn merged_slots_gloss_and_forms(
    slots: &[&StagedSlot],
    prev_before_group: Option<&StagedSlot>,
    lp_gloss_map: &BTreeMap<String, String>,
) -> (Option<String>, Vec<String>) {
    let mut base_lps: Vec<String> = Vec::new();
    let mut form_lps: Vec<String> = Vec::new();
    let mut raw_lps: Vec<&str> = Vec::new();

    for (idx, sl) in slots.iter().enumerate() {
        let prev_sl = if idx == 0 {
            prev_before_group
        } else {
            Some(slots[idx - 1])
        };
        for lp in &sl.lps {
            raw_lps.push(lp.as_str());
            base_lps.push(normalize_slot_lp_for_gloss(lp, &sl.text, prev_sl).into_owned());
        }
        for lp in &sl.form_lps {
            raw_lps.push(lp.as_str());
            form_lps.push(normalize_slot_lp_for_gloss(lp, &sl.text, prev_sl).into_owned());
        }
        for pt in &sl.parts {
            for lp in &pt.lps {
                raw_lps.push(lp.as_str());
                base_lps.push(normalize_slot_lp_for_gloss(lp, &pt.text, prev_sl).into_owned());
            }
            for lp in &pt.form_lps {
                raw_lps.push(lp.as_str());
                form_lps.push(normalize_slot_lp_for_gloss(lp, &pt.text, prev_sl).into_owned());
            }
        }
    }

    let has_irreg_suru_or_kuru = raw_lps.iter().any(|lp| {
        lp.starts_with("lp:morph.irreg-suru.") || lp.starts_with("lp:morph.irreg-kuru.")
    });
    let has_ichidan_stem = raw_lps.iter().any(|lp| {
        lp == &"lp:morph.renyou-stem.ichidan"
            || lp.starts_with("lp:gram.te-iru.")
            || lp.starts_with("lp:morph.potential.")
            || lp.starts_with("lp:morph.passive.")
            || lp.starts_with("lp:morph.causative.")
    });
    let has_godan_stem = raw_lps
        .iter()
        .any(|lp| lp == &"lp:morph.renyou-stem.godan");

    let normalize_lp = |lp: &str| -> Option<String> {
        if is_suppressed_dict_morph_lp(lp) {
            return None;
        }
        if matches!(
            lp,
            "lp:morph.polite-nonpast.godan" | "lp:morph.polite-nonpast.ichidan"
        ) && has_irreg_suru_or_kuru
        {
            return None;
        }
        if lp == "lp:morph.polite-nonpast.godan" && has_ichidan_stem && !has_godan_stem {
            return Some("lp:morph.polite-nonpast.ichidan".to_owned());
        }
        if lp == "lp:morph.polite-nonpast.ichidan" && has_godan_stem && !has_ichidan_stem {
            return Some("lp:morph.polite-nonpast.godan".to_owned());
        }
        Some(lp.to_owned())
    };

    let norm_base: Vec<String> = base_lps.iter().filter_map(|lp| normalize_lp(lp)).collect();
    let norm_form: Vec<String> = form_lps.iter().filter_map(|lp| normalize_lp(lp)).collect();

    let has_polite_godan = norm_base
        .iter()
        .chain(norm_form.iter())
        .any(|lp| lp == "lp:morph.polite-nonpast.godan");
    let has_polite_ichidan = norm_base
        .iter()
        .chain(norm_form.iter())
        .any(|lp| lp == "lp:morph.polite-nonpast.ichidan");

    let primary_lp = norm_base
        .iter()
        .find(|lp| !lp.starts_with("lp:morph.") && lp_gloss_map.contains_key(lp.as_str()))
        .or_else(|| {
            norm_form
                .iter()
                .find(|lp| !lp.starts_with("lp:morph.") && lp_gloss_map.contains_key(lp.as_str()))
        })
        .cloned();

    let merged_surface: String = slots.iter().map(|s| s.text.as_str()).collect();
    let gloss = primary_lp
        .as_deref()
        .and_then(|lp| lp_gloss_map.get(lp).cloned())
        .or_else(|| {
            if raw_lps.contains(&"lp:morph.irreg-kuru.core")
                && matches!(merged_surface.as_str(), "来る" | "くる")
            {
                lp_gloss_map.get("lp:lex.kuru.come").cloned()
            } else if raw_lps.contains(&"lp:morph.irreg-suru.core") && merged_surface == "する" {
                lp_gloss_map.get("lp:lex.suru.do").cloned()
            } else {
                None
            }
        });

    let mut forms = Vec::new();
    let mut push_form = |lp: &str| {
        if primary_lp.as_deref() == Some(lp) || is_suppressed_dict_morph_lp(lp) {
            return;
        }
        if (lp == "lp:morph.renyou-stem.godan" && has_polite_godan)
            || (lp == "lp:morph.renyou-stem.ichidan" && has_polite_ichidan)
        {
            return;
        }
        if let Some(fg) = lp_gloss_map.get(lp) {
            if gloss.as_deref() != Some(fg.as_str()) && !forms.iter().any(|existing| existing == fg)
            {
                forms.push(fg.clone());
            }
        }
    };

    for lp in &norm_form {
        push_form(lp);
    }
    for lp in &norm_base {
        push_form(lp);
    }

    (gloss, forms)
}

fn fill_unambiguous_blank_answer_glosses(items: &mut [CompiledPackItem]) {
    let mut surface_map: BTreeMap<String, Option<String>> = BTreeMap::new();
    for item in items.iter() {
        for part in &item.answer_glosses {
            let surf = part.surface.as_str();
            if surf.is_empty()
                || is_bare_particle(surf)
                || surf
                    .chars()
                    .all(|ch| matches!(ch, '。' | '、' | '？' | '！' | '?' | '!'))
                || !part.form_glosses.is_empty()
            {
                continue;
            }
            let Some(gloss) = part.gloss.as_deref().filter(|g| !g.trim().is_empty()) else {
                continue;
            };
            match surface_map.get_mut(surf) {
                Some(Some(existing)) if existing != gloss => {
                    surface_map.insert(surf.to_owned(), None);
                }
                Some(_) => {}
                None => {
                    surface_map.insert(surf.to_owned(), Some(gloss.to_owned()));
                }
            }
        }
    }
    let unambig: BTreeMap<String, String> = surface_map
        .into_iter()
        .filter_map(|(k, v)| v.map(|g| (k, g)))
        .collect();
    for item in items.iter_mut() {
        for part in &mut item.answer_glosses {
            if part.gloss.is_none()
                && part.form_glosses.is_empty()
                && !is_bare_particle(&part.surface)
            {
                if let Some(gloss) = unambig.get(&part.surface) {
                    part.gloss = Some(gloss.clone());
                }
            }
        }
    }
}

fn build_answer_glosses(
    sent: &StagedSentence,
    lp_gloss_map: &BTreeMap<String, String>,
) -> Vec<AnswerGlossPart> {
    if sent.slots.is_empty() {
        return Vec::new();
    }

    struct DraftPart<'a> {
        surface: String,
        reading: String,
        slots: Vec<&'a StagedSlot>,
        prev_before_group: Option<&'a StagedSlot>,
    }

    fn push_or_merge_slot<'a>(
        drafts: &mut Vec<DraftPart<'a>>,
        sl: &'a StagedSlot,
        adjacent: bool,
        prev_slot_in_sent: Option<&'a StagedSlot>,
    ) {
        let can_merge = adjacent
            && drafts
                .last()
                .and_then(|p| p.slots.last().copied())
                .is_some_and(|prev| is_verbal_inflection_suffix(prev, sl));
        if can_merge {
            let prev = drafts.last_mut().expect("checked above");
            prev.surface.push_str(&sl.text);
            prev.reading.push_str(&sl.reading);
            prev.slots.push(sl);
        } else {
            drafts.push(DraftPart {
                surface: sl.text.clone(),
                reading: sl.reading.clone(),
                slots: vec![sl],
                prev_before_group: prev_slot_in_sent,
            });
        }
    }

    let jp_chars: Vec<char> = sent.japanese.chars().collect();
    let valid_spans = sent.slots.iter().all(|sl| sl.span.is_some()) && {
        let mut cursor = 0usize;
        let mut ok = true;
        for sl in &sent.slots {
            let Some([s0, s1]) = sl.span else {
                ok = false;
                break;
            };
            if s0 < cursor || s1 > jp_chars.len() || s0 > s1 {
                ok = false;
                break;
            }
            let covered: String = jp_chars[s0..s1].iter().collect();
            if covered != sl.text {
                ok = false;
                break;
            }
            cursor = s1;
        }
        ok
    };

    let mut drafts: Vec<DraftPart<'_>> = Vec::new();
    let mut prev_slot_in_sent: Option<&StagedSlot> = None;
    if valid_spans {
        let mut cursor = 0usize;
        for sl in &sent.slots {
            let [s0, s1] = sl.span.expect("checked valid_spans");
            if s0 > cursor {
                let gap: String = jp_chars[cursor..s0].iter().collect();
                drafts.push(DraftPart {
                    surface: gap,
                    reading: String::new(),
                    slots: Vec::new(),
                    prev_before_group: None,
                });
            }
            push_or_merge_slot(&mut drafts, sl, s0 == cursor, prev_slot_in_sent);
            prev_slot_in_sent = Some(sl);
            cursor = s1;
        }
        if cursor < jp_chars.len() {
            let tail: String = jp_chars[cursor..].iter().collect();
            drafts.push(DraftPart {
                surface: tail,
                reading: String::new(),
                slots: Vec::new(),
                prev_before_group: None,
            });
        }
    } else {
        let mut rest_idx = 0usize;
        for sl in &sent.slots {
            let touched;
            if let Some(pos) = sent.japanese[rest_idx..].find(&sl.text) {
                touched = pos == 0;
                if pos > 0 {
                    let gap = sent.japanese[rest_idx..rest_idx + pos].to_owned();
                    drafts.push(DraftPart {
                        surface: gap,
                        reading: String::new(),
                        slots: Vec::new(),
                        prev_before_group: None,
                    });
                }
                rest_idx += pos + sl.text.len();
            } else {
                touched = false;
            }
            push_or_merge_slot(&mut drafts, sl, touched, prev_slot_in_sent);
            prev_slot_in_sent = Some(sl);
        }
        if rest_idx < sent.japanese.len() {
            drafts.push(DraftPart {
                surface: sent.japanese[rest_idx..].to_owned(),
                reading: String::new(),
                slots: Vec::new(),
                prev_before_group: None,
            });
        }
    }

    drafts
        .into_iter()
        .filter(|d| !d.surface.is_empty())
        .map(|d| {
            let (gloss, form_glosses) = if d.slots.is_empty() {
                (None, Vec::new())
            } else {
                merged_slots_gloss_and_forms(&d.slots, d.prev_before_group, lp_gloss_map)
            };
            let reading =
                (!d.reading.trim().is_empty() && d.reading != d.surface).then_some(d.reading);
            AnswerGlossPart {
                surface: d.surface,
                reading,
                gloss,
                form_glosses,
            }
        })
        .collect()
}

/// Prefer another sentence of the same LP. Sentences are compared by text as well as ID, because an
/// atomic probe can repeat the intro sentence word for word and would show its own answer.
fn select_example<'a>(
    sent: &'a StagedSentence,
    accepted_sents: &[&'a StagedSentence],
) -> &'a StagedSentence {
    let others: Vec<&StagedSentence> = accepted_sents
        .iter()
        .copied()
        .filter(|s| s.id != sent.id && s.japanese != sent.japanese)
        .collect();
    others
        .iter()
        .copied()
        .find(|s| s.role == "intro")
        .or_else(|| others.first().copied())
        .unwrap_or(sent)
}

fn make_example(ex: &StagedSentence) -> Result<String> {
    Ok(format!(
        "{} ({}) \"{}\"",
        ex.japanese,
        ex.reading,
        get_idiomatic(ex)?
    ))
}

fn build_teach_example_parts_for_sentence(
    lp_id: &str,
    ex: &StagedSentence,
) -> Result<TeachExampleParts> {
    let non_empty = |s: &str| (!s.trim().is_empty()).then(|| s.to_owned());
    let (surface, reading, target_ruby) = teach_target_parts(lp_id, ex);
    Ok(TeachExampleParts {
        target_reading: non_empty(&reading).filter(|r| *r != surface),
        target_surface: non_empty(&surface),
        target_ruby,
        example_ja: non_empty(&ex.japanese),
        example_reading: non_empty(&ex.reading),
        example_ruby: sentence_ruby_segments(ex),
        example_en: non_empty(get_idiomatic(ex)?),
    })
}

/// Split the example into Teach-card fields. An LP whose only sentence is the quizzed one has no
/// separate example, so its fields stay empty rather than restating the answer.
fn make_example_parts(
    lp_id: &str,
    sent: &StagedSentence,
    ex: &StagedSentence,
) -> Result<TeachExampleParts> {
    if ex.japanese == sent.japanese {
        return Ok(TeachExampleParts::default());
    }
    build_teach_example_parts_for_sentence(lp_id, ex)
}

fn make_self_teach_example(lp_id: &str, sent: &StagedSentence) -> Result<SelfTeachExample> {
    let parts = build_teach_example_parts_for_sentence(lp_id, sent)?;
    Ok(SelfTeachExample {
        example: make_example(sent)?,
        target_surface: parts.target_surface,
        target_reading: parts.target_reading,
        target_ruby: parts.target_ruby,
        example_reading: parts.example_reading,
        example_en: parts.example_en,
    })
}

fn push_slot_ruby(out: &mut Vec<RubySegment>, sl: &StagedSlot) {
    if !sl.parts.is_empty() {
        let parts_text: String = sl.parts.iter().map(|p| p.text.as_str()).collect();
        if parts_text == sl.text {
            for pt in &sl.parts {
                out.extend(split_ruby_segments(&pt.text, &pt.reading));
            }
            return;
        }
    }
    out.extend(split_ruby_segments(&sl.text, &sl.reading));
}

fn group_ruby_segments(group: &[&StagedSlot]) -> Vec<RubySegment> {
    let mut out = Vec::new();
    for sl in group {
        push_slot_ruby(&mut out, sl);
    }
    merge_ruby_segments(out)
}

fn sentence_ruby_segments(sent: &StagedSentence) -> Vec<RubySegment> {
    if !sent.slots.is_empty() && sent.slots.iter().all(|sl| sl.span.is_some()) {
        let jp_chars: Vec<char> = sent.japanese.chars().collect();
        let mut cursor = 0usize;
        let mut out = Vec::new();
        let mut valid_spans = true;
        for sl in &sent.slots {
            let Some([s0, s1]) = sl.span else {
                valid_spans = false;
                break;
            };
            if s0 < cursor || s1 > jp_chars.len() || s0 > s1 {
                valid_spans = false;
                break;
            }
            let covered: String = jp_chars[s0..s1].iter().collect();
            if covered != sl.text {
                valid_spans = false;
                break;
            }
            if s0 > cursor {
                out.push(RubySegment {
                    text: jp_chars[cursor..s0].iter().collect(),
                    reading: None,
                });
            }
            push_slot_ruby(&mut out, sl);
            cursor = s1;
        }
        if valid_spans {
            if cursor < jp_chars.len() {
                out.push(RubySegment {
                    text: jp_chars[cursor..].iter().collect(),
                    reading: None,
                });
            }
            return merge_ruby_segments(out);
        }
    }

    if !sent.slots.is_empty() {
        let mut out = Vec::new();
        let mut slots_text = String::new();
        for sl in &sent.slots {
            slots_text.push_str(&sl.text);
            push_slot_ruby(&mut out, sl);
        }
        if let Some(tail) = sent.japanese.strip_prefix(&slots_text) {
            if !tail.is_empty() {
                out.push(RubySegment {
                    text: tail.to_owned(),
                    reading: None,
                });
            }
            return merge_ruby_segments(out);
        }
    }

    split_ruby_segments(&sent.japanese, &sent.reading)
}

fn slots_touch(slots: &[StagedSlot], idx_a: usize, idx_b: usize) -> bool {
    match (slots[idx_a].span, slots[idx_b].span) {
        (Some(before), Some(after)) => before[1] == after[0],
        _ => idx_a + 1 == idx_b,
    }
}

fn is_te_aux_lp(lp_id: &str) -> bool {
    lp_id.starts_with("lp:gram.te-")
        || lp_id.starts_with("lp:gram.juju.te-")
        || lp_id == "lp:morph.contraction.i-nuki-teru"
}

fn leading_te_char_from_prev(
    lp_id: &str,
    slots: &[StagedSlot],
    idx: usize,
) -> Option<&'static str> {
    if !is_te_aux_lp(lp_id) || idx == 0 {
        return None;
    }
    let cur = &slots[idx];
    if cur.text.starts_with('て') || cur.text.starts_with('で') {
        return None;
    }
    let prev = &slots[idx - 1];
    if !slots_touch(slots, idx - 1, idx) {
        return None;
    }
    let te_ch = match prev.text.chars().last()? {
        'て' => "て",
        'で' => "で",
        _ => return None,
    };
    let prev_lps = group_lps(&[prev]);
    if prev_lps.iter().any(|lp| {
        lp.starts_with("lp:gram.de.")
            || lp.starts_with("lp:gram.made.")
            || lp.starts_with("lp:gram.ni-yotte.")
            || lp.starts_with("lp:gram.ni-sotte.")
    }) {
        return None;
    }
    if prev.text.chars().count() == 1 && !matches!(prev.slot.as_str(), "TE" | "PRED.TE") {
        return None;
    }
    Some(te_ch)
}

fn should_append_bound_inflection(lp_id: &str, slots: &[StagedSlot], idx: usize) -> bool {
    if lp_id.starts_with("lp:morph.renyou.stem.") || idx + 1 >= slots.len() {
        return false;
    }
    if !slots_touch(slots, idx, idx + 1) {
        return false;
    }
    let cur = &slots[idx];
    let nxt = &slots[idx + 1];
    if group_lps(&[nxt]).contains(lp_id) {
        return false;
    }
    let cur_lps = group_lps(&[cur]);
    let nxt_lps = group_lps(&[nxt]);
    match nxt.text.as_str() {
        "ます" | "ました" | "ません" | "ませんでした" | "ましょう" => {
            let is_particle_slot = cur_lps.iter().any(|lp| {
                lp.starts_with("lp:gram.wa.")
                    || lp.starts_with("lp:gram.ga.")
                    || lp.starts_with("lp:gram.wo.")
                    || lp.starts_with("lp:gram.ni.")
                    || lp.starts_with("lp:gram.de.")
                    || lp.starts_with("lp:gram.e.")
                    || lp.starts_with("lp:gram.to.")
                    || lp.starts_with("lp:gram.mo.")
                    || lp.starts_with("lp:gram.no.")
                    || lp.starts_with("lp:gram.kara.")
                    || lp.starts_with("lp:gram.made.")
                    || lp.starts_with("lp:gram.yori.")
                    || lp.starts_with("lp:gram.ka.")
            });
            !is_particle_slot || (cur.text == "あり" && cur_lps.contains("lp:lex.aru.exist"))
        }
        "てる" | "てた" | "てます" => cur.text.ends_with('っ'),
        "た" => {
            nxt_lps
                .iter()
                .any(|lp| lp.starts_with("lp:morph.plain-past."))
                && (cur.text.ends_with('っ')
                    || matches!(cur.slot.as_str(), "PASS" | "PRED.PASS")
                    || cur_lps.iter().any(|lp| lp.starts_with("lp:morph.passive.")))
        }
        "て" => cur.text.ends_with('し') && lp_id.starts_with("lp:lex."),
        _ => false,
    }
}

/// Extract Teach-card `target_surface`, `target_reading`, and `target_ruby` for `lp_id` from `sent`.
/// Expands bare-stem auxiliary slots across adjacent bound `て/で` prefixes and verb inflection
/// endings (e.g. `い` -> `でいます` in `友達が呼んでいます。`) while keeping `target_ruby` exact.
fn teach_target_parts(lp_id: &str, sent: &StagedSentence) -> (String, String, Vec<RubySegment>) {
    let slots = &sent.slots;
    let matched: Vec<bool> = slots
        .iter()
        .map(|sl| group_lps(&[sl]).contains(lp_id))
        .collect();
    let mut surface = String::new();
    let mut reading = String::new();
    let mut ruby = Vec::new();
    let mut last_idx: Option<usize> = None;

    for (idx, sl) in slots.iter().enumerate() {
        if !matched[idx] {
            continue;
        }
        let prefix_te = (idx > 0 && !matched[idx - 1])
            .then(|| leading_te_char_from_prev(lp_id, slots, idx))
            .flatten();
        if let Some(prev_idx) = last_idx {
            if prefix_te.is_some() || !slots_touch(slots, prev_idx, idx) {
                surface.push('〜');
                reading.push('〜');
                ruby.push(RubySegment {
                    text: "〜".to_owned(),
                    reading: None,
                });
            }
        }
        if let Some(te_ch) = prefix_te {
            surface.push_str(te_ch);
            reading.push_str(te_ch);
            ruby.push(RubySegment {
                text: te_ch.to_owned(),
                reading: None,
            });
        }
        surface.push_str(&sl.text);
        reading.push_str(&sl.reading);
        push_slot_ruby(&mut ruby, sl);
        last_idx = Some(idx);

        if (idx + 1 == slots.len() || !matched[idx + 1])
            && should_append_bound_inflection(lp_id, slots, idx)
        {
            let nxt = &slots[idx + 1];
            surface.push_str(&nxt.text);
            reading.push_str(&nxt.reading);
            push_slot_ruby(&mut ruby, nxt);
            last_idx = Some(idx + 1);
        }
    }

    (surface, reading, merge_ruby_segments(ruby))
}

fn concat_ruby_text(segments: &[RubySegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        out.push_str(&seg.text);
    }
    out
}

fn verify_ruby_slice(segments: &[RubySegment], expected: &str, label: &str) -> Result<()> {
    if concat_ruby_text(segments) != expected {
        bail!("{label} ruby concatenation mismatch against {expected:?}");
    }
    for seg in segments {
        if seg.text.is_empty() {
            bail!("{label} emitted empty ruby segment text");
        }
        if seg.reading.is_none() && seg.text.chars().any(is_kanji_for_ruby) {
            bail!("{label} emitted kanji without reading in {:?}", seg.text);
        }
        if let Some(r) = &seg.reading {
            if r.trim().is_empty() {
                bail!("{label} emitted empty reading on {:?}", seg.text);
            }
        }
    }
    Ok(())
}

fn verify_item_ruby_invariants(item: &CompiledPackItem) -> Result<()> {
    verify_ruby_slice(
        &item.answer_ruby,
        &item.answer,
        &format!("{}:answer", item.id),
    )?;
    if let Some(segs) = &item.explanation_ruby {
        verify_ruby_slice(segs, &item.explanation, &format!("{}:explanation", item.id))?;
        verify_kana_readings(segs, &format!("{}:explanation", item.id))?;
    }
    if let Some(segs) = &item.hint_ruby {
        verify_ruby_slice(segs, &item.hint, &format!("{}:hint", item.id))?;
        verify_kana_readings(segs, &format!("{}:hint", item.id))?;
    }
    if let Some(ts) = item.example_parts.target_surface.as_deref() {
        verify_ruby_slice(
            &item.example_parts.target_ruby,
            ts,
            &format!("{}:target", item.id),
        )?;
    }
    if let Some(ej) = item.example_parts.example_ja.as_deref() {
        verify_ruby_slice(
            &item.example_parts.example_ruby,
            ej,
            &format!("{}:example", item.id),
        )?;
    }
    if let Some(ste) = &item.self_teach_example {
        if let Some(ts) = ste.target_surface.as_deref() {
            verify_ruby_slice(
                &ste.target_ruby,
                ts,
                &format!("{}:self_teach_target", item.id),
            )?;
        }
    }
    for (slot_id, by_surface) in &item.near_miss_hints_ruby {
        let Some(hint_by_surface) = item.near_miss_hints.get(slot_id) else {
            bail!(
                "{}: near_miss_hints_ruby references unknown slot {:?}",
                item.id,
                slot_id
            );
        };
        for (canon_display, segs) in by_surface {
            let Some(hint) = hint_by_surface.get(canon_display) else {
                bail!(
                    "{}: near_miss_hints_ruby references unknown surface {:?} in slot {:?}",
                    item.id,
                    canon_display,
                    slot_id
                );
            };
            let label = format!("{}:near_miss_hint:{slot_id}:{canon_display}", item.id);
            verify_ruby_slice(segs, hint, &label)?;
            verify_kana_readings(segs, &label)?;
        }
    }
    for (key, segs) in &item.off_target_notes_ruby {
        let Some(note) = item.off_target_notes.get(key) else {
            bail!(
                "{}: off_target_notes_ruby references unknown key {:?}",
                item.id,
                key
            );
        };
        let label = format!("{}:off_target_note:{key}", item.id);
        verify_ruby_slice(segs, note, &label)?;
        verify_kana_readings(segs, &label)?;
    }
    for slot in &item.lattice.slots {
        for real in &slot.realizations {
            if real.is_contrast_near_miss {
                continue;
            }
            let Some(segs) = item.slot_ruby.get(&real.canonical_display) else {
                bail!(
                    "{}: missing slot_ruby entry for canonical_display {:?}",
                    item.id,
                    real.canonical_display
                );
            };
            if segs.is_empty() {
                bail!(
                    "{}: empty slot_ruby entry for {:?}",
                    item.id,
                    real.canonical_display
                );
            }
            for seg in segs {
                if seg.reading.is_none() && seg.text.chars().any(is_kanji_for_ruby) {
                    bail!(
                        "{}: slot_ruby {:?} emitted kanji without reading in {:?}",
                        item.id,
                        real.canonical_display,
                        seg.text
                    );
                }
            }
        }
    }
    for partial in &item.slot_host_partials {
        let Some(segs) = item.slot_ruby.get(&partial.host_display) else {
            bail!(
                "{}: missing slot_ruby entry for host_display {:?}",
                item.id,
                partial.host_display
            );
        };
        if segs.is_empty() {
            bail!(
                "{}: empty slot_ruby entry for host_display {:?}",
                item.id,
                partial.host_display
            );
        }
        for seg in segs {
            if seg.reading.is_none() && seg.text.chars().any(is_kanji_for_ruby) {
                bail!(
                    "{}: slot_ruby {:?} emitted kanji without reading in {:?}",
                    item.id,
                    partial.host_display,
                    seg.text
                );
            }
        }
    }
    for alt in &item.sentence_alternatives {
        let keys = std::iter::once(alt.canonical_display.as_str())
            .chain(alt.slot_readings.iter().map(String::as_str));
        for key in keys {
            let Some(segs) = item.slot_ruby.get(key) else {
                bail!(
                    "{}: missing slot_ruby entry for sentence alternative {:?}",
                    item.id,
                    key
                );
            };
            if segs.is_empty() {
                bail!(
                    "{}: empty slot_ruby entry for sentence alternative {:?}",
                    item.id,
                    key
                );
            }
            for seg in segs {
                if seg.reading.is_none() && seg.text.chars().any(is_kanji_for_ruby) {
                    bail!(
                        "{}: slot_ruby {:?} emitted kanji without reading in {:?}",
                        item.id,
                        key,
                        seg.text
                    );
                }
            }
        }
    }
    Ok(())
}

/// Raw text and reading of the slots carrying `lp_id`, used by standalone vocab extraction.
/// Adjacent slots run together; slots separated by other words or punctuation are joined with `〜`,
/// as in `お〜ください`.
fn target_surface_and_reading(lp_id: &str, sent: &StagedSentence) -> (String, String) {
    let mut surface = String::new();
    let mut reading = String::new();
    let mut prev_idx: Option<usize> = None;
    for (idx, sl) in sent.slots.iter().enumerate() {
        if !group_lps(&[sl]).contains(lp_id) {
            continue;
        }
        if let Some(p_idx) = prev_idx {
            if !slots_touch(&sent.slots, p_idx, idx) {
                surface.push('〜');
                reading.push('〜');
            }
        }
        surface.push_str(&sl.text);
        reading.push_str(&sl.reading);
        prev_idx = Some(idx);
    }
    (surface, reading)
}

fn make_hint(source_lp: &StagedLp, sent: &StagedSentence) -> Result<String> {
    let summary = get_pc_summary(source_lp);
    let lit = get_literal_or_idiomatic(sent)?.trim();
    if !summary.is_empty() {
        Ok(format!("{lit} — {summary}"))
    } else {
        Ok(lit.to_owned())
    }
}

fn group_lps(group: &[&StagedSlot]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for sl in group {
        for lp in &sl.lps {
            out.insert(lp.clone());
        }
        for lp in &sl.form_lps {
            out.insert(lp.clone());
        }
        for pt in &sl.parts {
            for lp in &pt.lps {
                out.insert(lp.clone());
            }
        }
    }
    out
}

fn extract_near_misses_for_lp(lp: &StagedLp) -> BTreeMap<String, Vec<NormalizedNearMiss>> {
    let lp_id = &lp.id;
    let mut nms_by_sid: BTreeMap<String, Vec<NormalizedNearMiss>> = BTreeMap::new();

    for nm in &lp.contrast_near_misses {
        if let Some(sid) = nm.against.as_deref() {
            let target_ev = nm.expected_target_evidence.as_deref();
            let blamed_ev = nm.expected_blamed_evidence.as_deref();
            if target_ev != Some("unaided_error") && blamed_ev != Some("unaided_error") {
                continue;
            }
            let mut failed = Vec::new();
            if !nm.fails_lps.is_empty() {
                for lid in &nm.fails_lps {
                    if !lid.trim().is_empty() && !failed.contains(lid) {
                        failed.push(lid.clone());
                    }
                }
            } else {
                if target_ev == Some("unaided_error") {
                    failed.push(lp_id.clone());
                }
                if blamed_ev == Some("unaided_error") {
                    if let Some(blame_lp) = nm.blame_lp_id.as_deref() {
                        if !blame_lp.trim().is_empty() && !failed.iter().any(|x| x == blame_lp) {
                            failed.push(blame_lp.to_owned());
                        }
                    }
                }
            }
            let role = nm
                .error_class
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| nm.role.as_deref().filter(|s| !s.is_empty()))
                .map(ToOwned::to_owned);
            if !sid.is_empty() {
                nms_by_sid
                    .entry(sid.to_owned())
                    .or_default()
                    .push(NormalizedNearMiss {
                        japanese: nm.japanese.clone(),
                        reading: nm.reading.clone(),
                        fails_lps: failed,
                        role,
                        raw_role: nm.role.clone(),
                        error_class: nm.error_class.clone(),
                        why: nm.why.clone(),
                    });
            }
        } else {
            if nm.grading.as_deref().unwrap_or("target_error") != "target_error" {
                continue;
            }
            let applies: Vec<&str> = match nm.applies_to.as_ref() {
                Some(StringOrVec::One(s)) => vec![s.as_str()],
                Some(StringOrVec::Many(list)) => list.iter().map(String::as_str).collect(),
                None => Vec::new(),
            };
            let failed: Vec<String> = nm
                .fails_lps
                .iter()
                .filter(|x| !x.trim().is_empty())
                .cloned()
                .collect();
            let norm_nm = NormalizedNearMiss {
                japanese: nm.japanese.clone(),
                reading: nm.reading.clone(),
                fails_lps: failed,
                role: nm.role.clone(),
                raw_role: nm.role.clone(),
                error_class: nm.error_class.clone(),
                why: nm.why.clone(),
            };
            for sid in applies {
                nms_by_sid
                    .entry(sid.to_owned())
                    .or_default()
                    .push(norm_nm.clone());
            }
        }
    }

    nms_by_sid
}

fn slugify_roles(roles: &[&str]) -> String {
    let joined = roles.join("_").to_ascii_lowercase();
    let mut out = String::with_capacity(joined.len());
    let mut in_invalid_run = false;
    for ch in joined.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' {
            if in_invalid_run {
                out.push('_');
                in_invalid_run = false;
            }
            out.push(ch);
        } else {
            in_invalid_run = true;
        }
    }
    if in_invalid_run {
        out.push('_');
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "slot".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn insert_slot_ruby(
    slot_ruby: &mut BTreeMap<String, Vec<RubySegment>>,
    key: &str,
    segs: Vec<RubySegment>,
    item_id: &str,
    is_alt: bool,
) -> Result<()> {
    if let Some(existing) = slot_ruby.get(key) {
        if existing != &segs && !is_alt {
            bail!(
                "slot_ruby collision on canonical_display {key:?} in {item_id}: {existing:?} vs {segs:?}"
            );
        }
        return Ok(());
    }
    slot_ruby.insert(key.to_owned(), segs);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OppositeRegisterDirection {
    PoliteExpected,
    CasualExactExpected,
}

fn opposite_register_direction(
    sent: &StagedSentence,
    policy_kind: &str,
    is_min_politeness: bool,
    canon_reg: Register,
) -> Option<OppositeRegisterDirection> {
    if policy_kind != "required" {
        return None;
    }
    if matches!(
        sent.register.politeness.as_deref(),
        Some("polite_desu_masu" | "polite")
    ) || matches!(
        canon_reg,
        Register::Polite | Register::Formal | Register::Kenjougo | Register::Sonkeigo
    ) {
        return Some(OppositeRegisterDirection::PoliteExpected);
    }
    if !is_min_politeness && matches!(canon_reg, Register::Casual | Register::Plain) {
        return Some(OppositeRegisterDirection::CasualExactExpected);
    }
    None
}

fn is_register_mismatch_nm(nm: &NormalizedNearMiss) -> bool {
    if nm.raw_role.as_deref() == Some("negative_invalid") {
        return false;
    }
    if nm.error_class.as_deref() == Some("register") {
        return true;
    }
    if nm.error_class.is_none() && nm.raw_role.as_deref() == Some("contrast_near_miss") {
        if let Some(why) = nm.why.as_deref() {
            let lower = why.to_ascii_lowercase();
            return lower.contains("casual")
                || lower.contains("politeness")
                || lower.contains("wrong tone")
                || lower.contains("too familiar")
                || lower.contains("but polite");
        }
    }
    false
}

fn has_soft_punct(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '。' | '！' | '？' | '.' | '!' | '?' | '、' | ',' | '「' | '」' | '『' | '』'
        )
    })
}

fn safe_slot_ruby(text: &str, reading: &str) -> Vec<RubySegment> {
    let segs = split_ruby_segments(text, reading);
    let invalid = segs.is_empty()
        || segs
            .iter()
            .any(|seg| seg.reading.is_none() && seg.text.chars().any(is_kanji_for_ruby));
    if invalid {
        split_ruby_segments(reading, reading)
    } else {
        segs
    }
}

fn slot_has_lp(sl: &StagedSlot, substr: &str) -> bool {
    sl.lps
        .iter()
        .chain(sl.form_lps.iter())
        .any(|lp| lp.contains(substr))
}

fn slot_exact_lp(sl: &StagedSlot, exact: &str) -> bool {
    sl.lps
        .iter()
        .chain(sl.form_lps.iter())
        .any(|lp| lp == exact)
}

fn slot_lex_slug(sl: &StagedSlot) -> Option<&str> {
    sl.lps.iter().chain(sl.form_lps.iter()).find_map(|lp| {
        lp.strip_prefix("lp:lex.")
            .and_then(|rest| rest.split('.').next())
    })
}

const NON_I_ADJ_HIRAGANA_I: &[&str] = &[
    "いっぱい",
    "きれい",
    "きらい",
    "さいわい",
    "せんせい",
    "よてい",
    "ぶたい",
    "ていねい",
    "しつれい",
    "おねがい",
    "まちがい",
    "やさい",
    "とけい",
    "ゆうめい",
    "がくせい",
    "もんだい",
    "けいたい",
    "かんけい",
    "せつめい",
    "ふめい",
    "しだい",
    "みたい",
    "ちがい",
    "ばあい",
    "ぐあい",
    "てつだい",
    "しりあい",
    "つきあい",
    "ぜったい",
    "たいがい",
];

fn is_non_i_adj_hiragana_i(prev: &StagedSlot) -> bool {
    // Disambiguate `くらい` (grammatical extent particle/noun) from `暗い` (i-adj "dark"),
    // which shares the reading `くらい`.
    if prev.text == "くらい" {
        return true;
    }
    NON_I_ADJ_HIRAGANA_I.contains(&prev.reading.as_str())
}

fn is_i_adj_before_desu(core: &[&StagedSlot], idx: usize) -> bool {
    let prev = core[idx];
    if slot_has_lp(prev, "i-adj")
        || slot_has_lp(prev, "desiderative-tai")
        || slot_has_lp(prev, "nikui")
        || slot_has_lp(prev, "yasui")
        || slot_has_lp(prev, "kiwamarinai")
    {
        return true;
    }
    if prev.text.ends_with("くない")
        || prev.text.ends_with("くなかった")
        || prev.text.ends_with("かった")
        || prev.text.ends_with("にくい")
        || prev.text.ends_with("やすい")
        || prev.text.ends_with("極まりない")
    {
        return true;
    }
    prev.text.ends_with('い') && !is_non_i_adj_hiragana_i(prev)
}

fn godan_i_to_plain(ch: char, kind: &str) -> Option<&'static str> {
    let (nonpast, past, neg, negpast) = match ch {
        'い' => ("う", "った", "わない", "わなかった"),
        'き' => ("く", "いた", "かない", "かなかった"),
        'ぎ' => ("ぐ", "いだ", "がない", "がなかった"),
        'し' => ("す", "した", "さない", "さなかった"),
        'ち' => ("つ", "った", "たない", "たなかった"),
        'に' => ("ぬ", "んだ", "なない", "ななかった"),
        'び' => ("ぶ", "んだ", "ばない", "ばなかった"),
        'み' => ("む", "んだ", "まない", "まなかった"),
        'り' => ("る", "った", "らない", "らなかった"),
        _ => return None,
    };
    Some(match kind {
        "nonpast" => nonpast,
        "past" => past,
        "neg" => neg,
        "negpast" => negpast,
        _ => return None,
    })
}

fn polite_slot_to_casual(
    group: &[&StagedSlot],
    prev_group: Option<&[&StagedSlot]>,
) -> Vec<(String, String)> {
    let full_t = concat_texts(group);
    let full_r = concat_readings(group);
    let fixed = match full_t.as_str() {
        "ありがとうございます" | "ありがとうございました" => {
            Some(("ありがとう", "ありがとう"))
        }
        "おはようございます" => Some(("おはよう", "おはよう")),
        "おやすみなさい" => Some(("おやすみ", "おやすみ")),
        "ごめんなさい" => Some(("ごめん", "ごめん")),
        "お願いします" => Some(("お願い", "おねがい")),
        "すみません" | "すいません"
            if group.last().is_some_and(|sl| {
                matches!(sl.slot.as_str(), "APOL" | "CLOSE")
                    || slot_exact_lp(sl, "lp:disc.sumimasen")
            }) =>
        {
            Some(("ごめん", "ごめん"))
        }
        _ => None,
    };
    if let Some((t, r)) = fixed {
        return vec![(t.to_owned(), r.to_owned())];
    }

    let mut core = group;
    let mut trail = "";
    if core.len() >= 2 && matches!(core[core.len() - 1].text.as_str(), "よ" | "ね") {
        trail = core[core.len() - 1].text.as_str();
        core = &core[..core.len() - 1];
    } else if core.len() >= 2 && core[core.len() - 1].text == "か" {
        let prev = core[core.len() - 2];
        let verb_q = matches!(
            prev.text.as_str(),
            "ます" | "ました" | "ません" | "ませんでした"
        ) || prev.text.ends_with("ます")
            || prev.text.ends_with("ました")
            || prev.text.ends_with("ません");
        let iadj_q =
            core.len() >= 3 && prev.text == "です" && is_i_adj_before_desu(core, core.len() - 3);
        if verb_q || iadj_q {
            core = &core[..core.len() - 1];
        } else {
            return Vec::new();
        }
    }

    let ct = concat_texts(core);
    let cr = concat_readings(core);

    for (suf, rep) in [
        ("ございます", "ある"),
        ("ございました", "あった"),
        ("いらっしゃいます", "いる"),
        ("いらっしゃいました", "いた"),
        ("おっしゃいます", "おっしゃる"),
        ("おっしゃいました", "おっしゃった"),
        ("くださいます", "くださる"),
        ("くださいました", "くださった"),
        ("なさいます", "なさる"),
        ("なさいました", "なさった"),
    ] {
        if let (Some(pt), Some(pr)) = (ct.strip_suffix(suf), cr.strip_suffix(suf)) {
            return vec![(format!("{pt}{rep}{trail}"), format!("{pr}{rep}{trail}"))];
        }
    }

    for (suf, rep) in [("ありませんでした", "なかった"), ("ありません", "ない")]
    {
        if let (Some(pt), Some(pr)) = (ct.strip_suffix(suf), cr.strip_suffix(suf)) {
            let is_aru_neg = pt.ends_with("では")
                || pt.ends_with("じゃ")
                || core
                    .last()
                    .is_some_and(|sl| slot_exact_lp(sl, "lp:exc.aru.negative"))
                || core.iter().any(|sl| slot_has_lp(sl, "lp:lex.aru."))
                || ct == suf;
            if is_aru_neg {
                return vec![(format!("{pt}{rep}{trail}"), format!("{pr}{rep}{trail}"))];
            }
        }
    }

    if core.len() >= 2 && core[core.len() - 1].text == "です" {
        if let (Some(pt), Some(pr)) = (ct.strip_suffix("です"), cr.strip_suffix("です")) {
            let cop = if is_i_adj_before_desu(core, core.len() - 2) {
                ""
            } else {
                "だ"
            };
            return vec![(format!("{pt}{cop}{trail}"), format!("{pr}{cop}{trail}"))];
        }
    }
    if core.len() == 1 && core[0].slot == "COP" && core[0].text == "です" {
        let prev_is_i_adj = prev_group
            .and_then(|pg| pg.last().copied())
            .is_some_and(|prev| is_i_adj_before_desu(&[prev], 0));
        if !prev_is_i_adj {
            return vec![(format!("だ{trail}"), format!("だ{trail}"))];
        }
    }
    if core.len() >= 2
        && core[core.len() - 1].text == "でした"
        && !core[core.len() - 2].text.ends_with("ません")
    {
        if let (Some(pt), Some(pr)) = (ct.strip_suffix("でした"), cr.strip_suffix("でした")) {
            if !is_i_adj_before_desu(core, core.len() - 2) {
                return vec![(format!("{pt}だった{trail}"), format!("{pr}だった{trail}"))];
            }
        }
    }
    if core.len() == 1 && core[0].slot == "COP" && core[0].text == "でした" {
        let prev_blocks = prev_group
            .and_then(|pg| pg.last().copied())
            .is_some_and(|prev| prev.text.ends_with("ません") || is_i_adj_before_desu(&[prev], 0));
        if !prev_blocks {
            return vec![(format!("だった{trail}"), format!("だった{trail}"))];
        }
    }

    for (pol_suf, kind) in [
        ("ませんでした", "negpast"),
        ("ません", "neg"),
        ("ました", "past"),
        ("ます", "nonpast"),
    ] {
        if core.len() >= 2 && core[core.len() - 1].text == pol_suf {
            let stem_sl = core[core.len() - 2];
            let pol_sl = core[core.len() - 1];
            let Some(stem_t) = ct.strip_suffix(pol_suf) else {
                continue;
            };
            let Some(stem_r) = cr.strip_suffix(pol_suf) else {
                continue;
            };
            if stem_t.is_empty() || stem_r.is_empty() {
                continue;
            }
            if slot_exact_lp(stem_sl, "lp:lex.iku.go") {
                if let (Some(bt), Some(br)) = (stem_t.strip_suffix('き'), stem_r.strip_suffix('き'))
                {
                    let rep = match kind {
                        "nonpast" => "く",
                        "past" => "った",
                        "neg" => "かない",
                        _ => "かなかった",
                    };
                    return vec![(format!("{bt}{rep}{trail}"), format!("{br}{rep}{trail}"))];
                }
            }
            if slot_exact_lp(stem_sl, "lp:lex.itasu.do-humble") {
                if let (Some(bt), Some(br)) =
                    (stem_t.strip_suffix("いたし"), stem_r.strip_suffix("いたし"))
                {
                    let rep = match kind {
                        "nonpast" => "する",
                        "past" => "した",
                        "neg" => "しない",
                        _ => "しなかった",
                    };
                    return vec![(format!("{bt}{rep}{trail}"), format!("{br}{rep}{trail}"))];
                }
            }
            let is_kuru_stem = (stem_sl.text == "来" && stem_sl.reading == "き")
                || (stem_sl.text == "き"
                    && (slot_has_lp(stem_sl, "irreg-kuru") || slot_has_lp(pol_sl, "irreg-kuru")));
            if is_kuru_stem {
                if let (Some(bt), Some(br)) = (
                    stem_t.strip_suffix(stem_sl.text.as_str()),
                    stem_r.strip_suffix(stem_sl.reading.as_str()),
                ) {
                    let (rep_t, rep_r) = match kind {
                        "nonpast" => ("来る", "くる"),
                        "past" => ("来た", "きた"),
                        "neg" => ("来ない", "こない"),
                        _ => ("来なかった", "こなかった"),
                    };
                    return vec![(format!("{bt}{rep_t}{trail}"), format!("{br}{rep_r}{trail}"))];
                }
            }
            if stem_sl.text.ends_with('し')
                && stem_sl.reading.ends_with('し')
                && (slot_has_lp(stem_sl, "irreg-suru") || slot_has_lp(pol_sl, "irreg-suru"))
            {
                if let (Some(bt), Some(br)) = (stem_t.strip_suffix('し'), stem_r.strip_suffix('し'))
                {
                    let rep = match kind {
                        "nonpast" => "する",
                        "past" => "した",
                        "neg" => "しない",
                        _ => "しなかった",
                    };
                    return vec![(format!("{bt}{rep}{trail}"), format!("{br}{rep}{trail}"))];
                }
            }

            let is_ichi = [stem_sl, pol_sl].iter().any(|sl| {
                slot_has_lp(sl, "ichidan")
                    || slot_has_lp(sl, "te-iru")
                    || slot_has_lp(sl, "passive")
                    || slot_has_lp(sl, "causative")
                    || slot_has_lp(sl, "potential")
                    || slot_has_lp(sl, "te-miru")
                    || slot_has_lp(sl, "te-ageru")
                    || slot_has_lp(sl, "te-kureru")
            });
            if is_ichi {
                let rep = match kind {
                    "nonpast" => "る",
                    "past" => "た",
                    "neg" => "ない",
                    _ => "なかった",
                };
                let mut out = vec![(
                    format!("{stem_t}{rep}{trail}"),
                    format!("{stem_r}{rep}{trail}"),
                )];
                if core.len() >= 3
                    && stem_sl.text == "い"
                    && stem_sl.reading == "い"
                    && (core[core.len() - 3].text.ends_with('て')
                        || core[core.len() - 3].text.ends_with('で'))
                {
                    if let (Some(ct_te), Some(cr_te)) =
                        (stem_t.strip_suffix('い'), stem_r.strip_suffix('い'))
                    {
                        out.push((
                            format!("{ct_te}{rep}{trail}"),
                            format!("{cr_te}{rep}{trail}"),
                        ));
                    }
                }
                return out;
            }
            let is_godan = slot_has_lp(stem_sl, "godan") || slot_has_lp(pol_sl, "godan");
            if is_godan {
                if let (Some(lc_t), Some(lc_r)) = (stem_t.chars().last(), stem_r.chars().last()) {
                    if lc_t == lc_r {
                        if let Some(rep) = godan_i_to_plain(lc_r, kind) {
                            if let (Some(bt), Some(br)) =
                                (stem_t.strip_suffix(lc_t), stem_r.strip_suffix(lc_r))
                            {
                                return vec![(
                                    format!("{bt}{rep}{trail}"),
                                    format!("{br}{rep}{trail}"),
                                )];
                            }
                        }
                    }
                }
            }
        }
    }

    let _ = full_r;
    Vec::new()
}

const GODAN_ERU_IRU_SLUGS: &[&str] = &[
    "kaeru", "hairu", "hashiru", "shiru", "kiru", "shaberu", "heru", "suberu", "keru", "kagiru",
    "nigiru", "mairu",
];

fn casual_slot_to_polite(group: &[&StagedSlot]) -> Vec<(String, String)> {
    let mut core = group;
    let mut trail = "";
    if core.len() >= 2 && matches!(core[core.len() - 1].text.as_str(), "よ" | "ね") {
        trail = core[core.len() - 1].text.as_str();
        core = &core[..core.len() - 1];
    }
    let ct = concat_texts(core);
    let cr = concat_readings(core);

    if ct == "てくれ" && cr == "てくれ" {
        return vec![(format!("てください{trail}"), format!("てください{trail}"))];
    }

    if core.len() >= 2
        || core
            .last()
            .is_some_and(|sl| matches!(sl.slot.as_str(), "COP" | "NEG.COP"))
    {
        let last_sl = core[core.len() - 1];
        if last_sl.text == "だ" {
            if let (Some(bt), Some(br)) = (ct.strip_suffix('だ'), cr.strip_suffix('だ')) {
                return vec![(format!("{bt}です{trail}"), format!("{br}です{trail}"))];
            }
        }
        if last_sl.text == "だった" {
            if let (Some(bt), Some(br)) = (ct.strip_suffix("だった"), cr.strip_suffix("だった"))
            {
                return vec![(format!("{bt}でした{trail}"), format!("{br}でした{trail}"))];
            }
        }
        if matches!(last_sl.text.as_str(), "じゃない" | "ではない") {
            let pol = if last_sl.text == "じゃない" {
                "じゃありません"
            } else {
                "ではありません"
            };
            if let (Some(bt), Some(br)) = (
                ct.strip_suffix(last_sl.text.as_str()),
                cr.strip_suffix(last_sl.reading.as_str()),
            ) {
                return vec![
                    (format!("{bt}{pol}{trail}"), format!("{br}{pol}{trail}")),
                    (format!("{ct}です{trail}"), format!("{cr}です{trail}")),
                ];
            }
        }
        if last_sl.slot == "PRED.IRU" {
            for (suf, rep) in [
                ("ている", "ています"),
                ("でいる", "でいます"),
                ("てる", "ています"),
                ("でる", "でいます"),
                ("ていた", "ていました"),
                ("でいた", "でいました"),
                ("てた", "ていました"),
                ("でた", "でいました"),
            ] {
                if let (Some(bt), Some(br)) = (ct.strip_suffix(suf), cr.strip_suffix(suf)) {
                    return vec![(format!("{bt}{rep}{trail}"), format!("{br}{rep}{trail}"))];
                }
            }
        }
    }

    if let (Some(bt), Some(br)) = (ct.strip_suffix("できてる"), cr.strip_suffix("できてる"))
    {
        return vec![(
            format!("{bt}できています{trail}"),
            format!("{br}できています{trail}"),
        )];
    }

    let last_sl = core[core.len() - 1];
    let slug = slot_lex_slug(last_sl).unwrap_or("");

    if slot_exact_lp(last_sl, "lp:exc.aru.negative") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("ない"), cr.strip_suffix("ない")) {
            return vec![(
                format!("{bt}ありません{trail}"),
                format!("{br}ありません{trail}"),
            )];
        }
    }
    if slot_exact_lp(last_sl, "lp:exc.iku.plain-past") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("った"), cr.strip_suffix("った")) {
            return vec![(
                format!("{bt}きました{trail}"),
                format!("{br}きました{trail}"),
            )];
        }
    }
    if slot_has_lp(last_sl, "irreg-suru") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("する"), cr.strip_suffix("する")) {
            return vec![(format!("{bt}します{trail}"), format!("{br}します{trail}"))];
        }
    }
    if slot_has_lp(last_sl, "irreg-kuru") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("来る"), cr.strip_suffix("くる")) {
            return vec![(format!("{bt}来ます{trail}"), format!("{br}きます{trail}"))];
        }
        if let (Some(bt), Some(br)) = (ct.strip_suffix("くる"), cr.strip_suffix("くる")) {
            return vec![(format!("{bt}きます{trail}"), format!("{br}きます{trail}"))];
        }
        if let (Some(bt), Some(br)) = (ct.strip_suffix("来ない"), cr.strip_suffix("こない")) {
            return vec![(
                format!("{bt}来ません{trail}"),
                format!("{br}きません{trail}"),
            )];
        }
        if let (Some(bt), Some(br)) = (ct.strip_suffix("こない"), cr.strip_suffix("こない")) {
            return vec![(
                format!("{bt}きません{trail}"),
                format!("{br}きません{trail}"),
            )];
        }
    }

    if slot_has_lp(last_sl, "plain-past.ichidan") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix('た'), cr.strip_suffix('た')) {
            return vec![(format!("{bt}ました{trail}"), format!("{br}ました{trail}"))];
        }
    }
    if slot_has_lp(last_sl, "plain-past.godan-ku") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("いた"), cr.strip_suffix("いた")) {
            return vec![(
                format!("{bt}きました{trail}"),
                format!("{br}きました{trail}"),
            )];
        }
    }
    if slot_has_lp(last_sl, "plain-past.godan-gu") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("いだ"), cr.strip_suffix("いだ")) {
            return vec![(
                format!("{bt}ぎました{trail}"),
                format!("{br}ぎました{trail}"),
            )];
        }
    }
    if slot_has_lp(last_sl, "plain-past.godan-su") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("した"), cr.strip_suffix("した")) {
            return vec![(
                format!("{bt}しました{trail}"),
                format!("{br}しました{trail}"),
            )];
        }
    }
    if slot_has_lp(last_sl, "plain-past.godan-u-tsu-ru") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("った"), cr.strip_suffix("った")) {
            let mid = if slug.ends_with("tsu") {
                Some("ち")
            } else if slug.ends_with("ru") {
                Some("り")
            } else if ["au", "iu", "uu", "ou"].iter().any(|s| slug.ends_with(s)) {
                Some("い")
            } else {
                None
            };
            if let Some(m) = mid {
                return vec![(
                    format!("{bt}{m}ました{trail}"),
                    format!("{br}{m}ました{trail}"),
                )];
            }
        }
    }
    if slot_has_lp(last_sl, "plain-past.godan-nu-bu-mu") {
        if let (Some(bt), Some(br)) = (ct.strip_suffix("んだ"), cr.strip_suffix("んだ")) {
            let mid = if slug.ends_with("mu") {
                Some("み")
            } else if slug.ends_with("bu") {
                Some("び")
            } else if slug.ends_with("nu") {
                Some("に")
            } else {
                None
            };
            if let Some(m) = mid {
                return vec![(
                    format!("{bt}{m}ました{trail}"),
                    format!("{br}{m}ました{trail}"),
                )];
            }
        }
    }

    if matches!(last_sl.slot.as_str(), "PRED" | "SECOND.PRED") {
        if (slug == "ii" && ct == "いい") || (slug.ends_with("ii") && ct.ends_with('い')) {
            return vec![(format!("{ct}です{trail}"), format!("{cr}です{trail}"))];
        }
        if let (Some(bt), Some(br)) = (ct.strip_suffix('る'), cr.strip_suffix('る')) {
            if GODAN_ERU_IRU_SLUGS.contains(&slug)
                || ["aru", "uru", "oru"].iter().any(|s| slug.ends_with(s))
            {
                return vec![(format!("{bt}ります{trail}"), format!("{br}ります{trail}"))];
            }
            if slug.ends_with("eru") || slug.ends_with("iru") {
                return vec![(format!("{bt}ます{trail}"), format!("{br}ます{trail}"))];
            }
        }
        if let (Some(lc_t), Some(lc_r)) = (ct.chars().last(), cr.chars().last()) {
            if lc_t == lc_r {
                let mid = match lc_t {
                    'う' if ["au", "iu", "uu", "ou"].iter().any(|s| slug.ends_with(s)) => {
                        Some("い")
                    }
                    'く' if slug.ends_with("ku") => Some("き"),
                    'ぐ' if slug.ends_with("gu") => Some("ぎ"),
                    'す' if slug.ends_with("su") => Some("し"),
                    'つ' if slug.ends_with("tsu") => Some("ち"),
                    'ぬ' if slug.ends_with("nu") => Some("に"),
                    'ぶ' if slug.ends_with("bu") => Some("び"),
                    'む' if slug.ends_with("mu") => Some("み"),
                    _ => None,
                };
                if let (Some(m), Some(bt), Some(br)) =
                    (mid, ct.strip_suffix(lc_t), cr.strip_suffix(lc_r))
                {
                    return vec![(format!("{bt}{m}ます{trail}"), format!("{br}{m}ます{trail}"))];
                }
            }
        }
    }

    Vec::new()
}

#[allow(clippy::too_many_arguments)]
fn push_opposite_register_realization(
    slot: &mut SlotSpec,
    real_id: String,
    candidates: &[(String, String)],
    opp_reg: Register,
    item_id: &str,
    all_valid_surfaces: &BTreeSet<String>,
    seen_nm_surfaces: &BTreeSet<String>,
    seen_opp_surfaces: &mut BTreeSet<String>,
    seen_slot_surfaces: &[BTreeSet<String>],
    slot_ruby: &mut BTreeMap<String, Vec<RubySegment>>,
) -> Result<bool> {
    let Some((first_text, first_read)) = candidates.first() else {
        return Ok(false);
    };
    let mut surfs = Vec::new();
    for (text, read) in candidates {
        for s in [read, text] {
            let trimmed = s.trim();
            if !trimmed.is_empty()
                && !has_soft_punct(trimmed)
                && !is_bare_particle(trimmed)
                && !all_valid_surfaces.contains(trimmed)
                && !seen_nm_surfaces.contains(trimmed)
                && !seen_opp_surfaces.contains(trimmed)
                && !seen_slot_surfaces.iter().any(|set| set.contains(trimmed))
                && !surfs.iter().any(|existing| existing == trimmed)
            {
                surfs.push(trimmed.to_owned());
            }
        }
    }
    if surfs.is_empty() {
        return Ok(false);
    }
    let ruby = safe_slot_ruby(first_text, first_read);
    insert_slot_ruby(slot_ruby, first_read, ruby, item_id, true)?;
    seen_opp_surfaces.extend(surfs.iter().cloned());
    slot.realizations.push(Realization {
        id: RealizationId::new(real_id),
        accepted_surfaces: surfs,
        canonical_display: first_read.clone(),
        register: Some(opp_reg),
        branch_constraints: BTreeMap::new(),
        is_alternate_only: true,
        probed_lps: Vec::new(),
        exposed_lps: Vec::new(),
        is_contrast_near_miss: false,
        contrast_failed_lps: Vec::new(),
        contrast_code: None,
    });
    Ok(true)
}

fn is_noun_particle_host_group(group: &[&StagedSlot]) -> bool {
    if group.len() < 2 {
        return false;
    }
    let host = group[0];
    if NON_NOUN_HOST_ROLES.contains(&host.slot.as_str())
        || host.slot.starts_with("PRED")
        || host.slot.starts_with("QUOTE")
        || host.slot.starts_with("COND")
        || host.slot.ends_with(".TE")
        || host.slot.ends_with(".STEM")
        || host.slot.ends_with(".PRED")
        || host.slot.ends_with(".COP")
        || is_bare_particle(&host.text)
        || is_bare_particle(&host.reading)
        || host
            .lps
            .iter()
            .chain(host.form_lps.iter())
            .any(|lp| lp.starts_with("lp:morph.") || lp == "lp:gram.ni-saishite.on-occasion")
    {
        return false;
    }
    group[1..].iter().all(|sl| {
        NOMINAL_PARTICLES.contains(&sl.text.as_str())
            && !NON_NOUN_SUFFIX_ROLES.contains(&sl.slot.as_str())
    })
}

const SFP_SLOT_TEXTS: &[&str] = &[
    "よ",
    "ね",
    "か",
    "の",
    "な",
    "なあ",
    "さ",
    "ぞ",
    "ぜ",
    "わ",
    "よね",
    "かな",
    "かね",
    "っけ",
    "かしら",
];

const SFP_LP_PREFIXES: &[&str] = &[
    "lp:disc.yo",
    "lp:disc.ne",
    "lp:disc.na",
    "lp:disc.sa",
    "lp:disc.zo",
    "lp:disc.ze",
    "lp:disc.wa",
    "lp:disc.kana",
    "lp:disc.kane",
    "lp:disc.yone",
    "lp:disc.no-kai",
    "lp:disc.kke",
    "lp:disc.kashira",
    "lp:disc.mon",
    "lp:gram.ka.question",
    "lp:gram.ka.embedded-question",
    "lp:gram.ka.embedded-after-noun-adj",
    "lp:gram.ka.rhetorical",
    "lp:gram.masen-ka.",
    "lp:gram.volitional-ka.",
    "lp:gram.no.question",
    "lp:gram.no-ka.",
    "lp:gram.no-darou.",
    "lp:gram.no-de-wa-nai-darou-ka.",
    "lp:gram.mono-darou-ka.",
    "lp:gram.te-itadakemasen-ka.",
    "lp:gram.te-ne.",
    "lp:gram.te-yo.",
];

const CLIPPED_HOST_TEXTS: &[&str] = &[
    "る",
    "てる",
    "てた",
    "でる",
    "でた",
    "な",
    "ろ",
    "くなかった",
    "くない",
    "ましょう",
    "たい",
    "たくない",
    "ちゃう",
    "ちゃった",
    "っこない",
    "ったらない",
    "かねない",
    "やすい",
    "にくい",
    "っぽい",
    "えない",
    "まくった",
    "させた",
    "させられた",
    "すぎる",
    "すぎないで",
    "とく",
    "といた",
    "どいた",
    "ませんでした",
];

const CLIPPED_STEM_SUFFIX_LP_PREFIXES: &[&str] = &[
    "lp:morph.contraction.i-nuki-teru",
    "lp:morph.contraction.teku-toku",
    "lp:morph.na-adj.attributive",
    "lp:gram.na.prohibition",
    "lp:morph.chain.",
    "lp:morph.polite-vol.mashou",
    "lp:morph.te-shimau.chau-jau",
    "lp:morph.imperative.",
    "lp:morph.polite-neg-past.masendeshita",
    "lp:gram.kkonai.",
    "lp:gram.to-ittara-nai.",
    "lp:gram.kanenai.",
    "lp:gram.yasui.",
    "lp:gram.nikui.",
    "lp:gram.ppoi.",
    "lp:gram.makuru.",
];

const STANDALONE_MORPH_PRED_OR_COPULAS: &[&str] = &[
    "だ",
    "です",
    "だった",
    "でした",
    "だろう",
    "でしょう",
    "じゃない",
    "じゃなかった",
    "来る",
    "くる",
    "来ない",
    "こない",
    "する",
    "します",
    "しよう",
    "できない",
];

fn is_sfp_suffix_slot(sl: &StagedSlot) -> bool {
    let mut all_lps = sl.lps.iter().chain(sl.form_lps.iter()).chain(
        sl.parts
            .iter()
            .flat_map(|p| p.lps.iter().chain(p.form_lps.iter())),
    );
    if matches!(sl.slot.as_str(), "SFP" | "Q" | "ASK.Q") {
        return !all_lps.any(|lp| {
            lp == "lp:gram.ka.or"
                || lp == "lp:gram.no.noun-link"
                || lp.starts_with("lp:gram.ka.or.")
                || lp.starts_with("lp:gram.no.noun-link.")
        });
    }
    SFP_SLOT_TEXTS.contains(&sl.text.as_str())
        && all_lps.any(|lp| SFP_LP_PREFIXES.iter().any(|pref| lp.starts_with(pref)))
}

fn predicate_sfp_host_prefix<'a>(
    group: &[&'a StagedSlot],
    opt_raw_roles: &BTreeSet<String>,
) -> Option<Vec<&'a StagedSlot>> {
    if group.len() < 2 || is_noun_particle_host_group(group) {
        return None;
    }
    let mut split = group.len();
    while split > 0 && is_sfp_suffix_slot(group[split - 1]) {
        split -= 1;
    }
    if split == 0 || split == group.len() {
        return None;
    }
    let host_slots: Vec<&'a StagedSlot> = group[..split]
        .iter()
        .copied()
        .filter(|sl| !opt_raw_roles.contains(&sl.slot))
        .collect();
    if host_slots.is_empty() {
        return None;
    }
    let host_read_owned = concat_readings(&host_slots);
    let host_read = host_read_owned.trim();
    let host_text_owned = concat_texts(&host_slots);
    let host_text = host_text_owned.trim();
    if host_read.is_empty()
        || host_text.is_empty()
        || is_bare_particle(host_read)
        || is_bare_particle(host_text)
    {
        return None;
    }
    if CLIPPED_HOST_TEXTS.contains(&host_text) || CLIPPED_HOST_TEXTS.contains(&host_read) {
        return None;
    }
    let host_lps = group_lps(&host_slots);
    if host_slots.len() == 1
        && host_lps.iter().any(|lp| lp.contains("renyou-stem"))
        && !host_lps.iter().any(|lp| lp.contains("polite"))
    {
        return None;
    }
    let host_has_lex = host_slots.iter().copied().any(slot_has_lex_lp);
    if !host_has_lex {
        if host_lps.iter().any(|lp| {
            CLIPPED_STEM_SUFFIX_LP_PREFIXES
                .iter()
                .any(|pref| lp.starts_with(pref))
        }) {
            return None;
        }
        if !host_lps.is_empty()
            && host_lps.iter().all(|lp| lp.starts_with("lp:morph."))
            && !STANDALONE_MORPH_PRED_OR_COPULAS.contains(&host_text)
            && !STANDALONE_MORPH_PRED_OR_COPULAS.contains(&host_read)
        {
            return None;
        }
    }
    Some(host_slots)
}

fn realization_allowed_by_policy(real: &Realization, policy: &RegisterPolicy) -> bool {
    let Some(actual) = real.register else {
        return true;
    };
    match policy {
        RegisterPolicy::Any => true,
        RegisterPolicy::PreferredAllowAlternate {
            preferred,
            allowed_alternates,
            ..
        } => actual == *preferred || allowed_alternates.contains(&actual),
        RegisterPolicy::Required { required, .. } => actual == *required,
    }
}

const TARGET_LP_I_NUKI_TERU: &str = "lp:morph.contraction.i-nuki-teru";

const CONTRACTED_TE_IRU_PAIRS: &[(&str, &str)] = &[
    ("てませんでした", "ていませんでした"),
    ("でませんでした", "でいませんでした"),
    ("てなかった", "ていなかった"),
    ("でなかった", "でいなかった"),
    ("てました", "ていました"),
    ("でました", "でいました"),
    ("てません", "ていません"),
    ("でません", "でいません"),
    ("てないで", "ていないで"),
    ("でないで", "でいないで"),
    ("てなくて", "ていなくて"),
    ("でなくて", "でいなくて"),
    ("てたら", "ていたら"),
    ("でたら", "でいたら"),
    ("てたり", "ていたり"),
    ("でたり", "でいたり"),
    ("てます", "ています"),
    ("でます", "でいます"),
    ("てない", "ていない"),
    ("でない", "でいない"),
    ("てた", "ていた"),
    ("でた", "でいた"),
    ("てる", "ている"),
    ("でる", "でいる"),
];

const TE_IRU_TRAILING_SUFFIXES: &[&str] = &[
    "",
    "のさ",
    "のよ",
    "んだ",
    "のだ",
    "よね",
    "かな",
    "けど",
    "けれど",
    "けれども",
    "から",
    "のに",
    "ので",
    "だけ",
    "って",
    "よ",
    "ね",
    "の",
    "わ",
    "さ",
    "ぞ",
    "ぜ",
    "か",
    "と",
    "も",
    "し",
];

fn is_te_iru_slot_group(g: &[&StagedSlot]) -> bool {
    let glps = group_lps(g);
    glps.iter().any(|lp| {
        lp.starts_with("lp:gram.te-iru.")
            || lp.starts_with("lp:gram.te-ita.")
            || lp.starts_with("lp:morph.contraction.i-nuki")
            || matches!(
                lp.as_str(),
                "lp:lex.dekite-iru.be-made-of"
                    | "lp:lex.motte-iru.own"
                    | "lp:gram.koto-ni-natte-iru.supposed-to"
                    | "lp:gram.ni-kakatte-iru.hinge-on"
            )
    }) || g
        .iter()
        .any(|sl| matches!(sl.slot.as_str(), "PRED.IRU" | "COND.IRU"))
}

fn is_standalone_inuki_slot_group(g: &[&StagedSlot], prev_g: Option<&[&StagedSlot]>) -> bool {
    group_lps(g).contains(TARGET_LP_I_NUKI_TERU)
        && prev_g.is_some_and(|pg| {
            concat_texts(pg).ends_with(['て', 'で']) || concat_readings(pg).ends_with(['て', 'で'])
        })
}

fn uncontracted_te_iru_counterpart(surface: &str, is_standalone_inuki: bool) -> Option<String> {
    for &trail in TE_IRU_TRAILING_SUFFIXES {
        let Some(core) = surface.strip_suffix(trail) else {
            continue;
        };
        for &(contracted, uncontracted) in CONTRACTED_TE_IRU_PAIRS {
            if let Some(prefix) = core.strip_suffix(contracted) {
                return Some(format!("{prefix}{uncontracted}{trail}"));
            }
        }
    }
    if is_standalone_inuki {
        for &trail in TE_IRU_TRAILING_SUFFIXES {
            let Some(core) = surface.strip_suffix(trail) else {
                continue;
            };
            if core == "る" {
                return Some(format!("いる{trail}"));
            }
            if core == "た" {
                return Some(format!("いた{trail}"));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn expand_te_iru_uncontracted_surfaces(
    surfaces: &mut Vec<String>,
    slot_idx: usize,
    canon_reads: &[String],
    canon_texts: &[String],
    is_te_iru: bool,
    is_standalone_inuki: bool,
    nm_slot_blocked: &[BTreeSet<String>],
    nm_full_blocked: &BTreeSet<String>,
    all_valid_surfaces: &BTreeSet<String>,
    seen_slot_surfaces: &[BTreeSet<String>],
) {
    if !is_te_iru {
        return;
    }
    let pre_r: String = canon_reads[..slot_idx].concat();
    let suf_r: String = canon_reads[slot_idx + 1..].concat();
    let pre_t: String = canon_texts[..slot_idx].concat();
    let suf_t: String = canon_texts[slot_idx + 1..].concat();
    let mut additions = Vec::new();
    for s in surfaces.iter() {
        let Some(cand) = uncontracted_te_iru_counterpart(s, is_standalone_inuki) else {
            continue;
        };
        if cand.is_empty()
            || surfaces.contains(&cand)
            || additions.contains(&cand)
            || all_valid_surfaces.contains(&cand)
            || seen_slot_surfaces.iter().any(|set| set.contains(&cand))
            || nm_slot_blocked
                .get(slot_idx)
                .is_some_and(|set| set.contains(&cand))
        {
            continue;
        }
        let full_r = format!("{pre_r}{cand}{suf_r}");
        let full_t = format!("{pre_t}{cand}{suf_t}");
        if nm_full_blocked.contains(&full_r) || nm_full_blocked.contains(&full_t) {
            continue;
        }
        additions.push(cand);
    }
    surfaces.extend(additions);
}

struct BuiltLattice {
    lattice: RealizationLattice,
    slot_ruby: BTreeMap<String, Vec<RubySegment>>,
    slot_host_partials: Vec<HostStemPartial>,
    sentence_alternatives: Vec<SentenceAlternative>,
    near_miss_hints: BTreeMap<String, BTreeMap<String, String>>,
    near_miss_hints_clean: usize,
    near_miss_hints_skipped: usize,
    alt_compiled_count: usize,
    alt_dropped_count: usize,
    verified_full_credit_alts: Vec<(String, String)>,
    alt_note_keys: Vec<(usize, Vec<String>)>,
}

fn strip_jp_punctuation_key(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '、' | '。' | '！' | '？' | '!' | '?'))
        .collect()
}

fn compact_surface_key(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            !c.is_whitespace()
                && c != '\u{3000}'
                && !matches!(
                    c,
                    '。' | '！' | '？' | '.' | '!' | '?' | '、' | ',' | '「' | '」' | '『' | '』'
                )
        })
        .collect()
}

fn build_lattice(
    lp_id: &str,
    source_lp: &StagedLp,
    sent: &StagedSentence,
    nms_for_sent: &[NormalizedNearMiss],
) -> Result<BuiltLattice> {
    let jp = &sent.japanese;
    let term_punct = match jp.chars().last() {
        Some(ch @ ('。' | '？' | '！')) => ch.to_string(),
        _ => "。".to_owned(),
    };
    let groups = merge_slots(&sent.slots, jp);
    if groups.is_empty() {
        bail!("sentence {} produced zero slot groups", sent.id);
    }

    let canon_reg = map_register(&sent.register);
    let (policy_kind, is_min_politeness) = if let Some(reg_gating) = sent.register_gating.as_deref()
    {
        let kind = if matches!(reg_gating, "required_min_politeness" | "required_exact") {
            "required"
        } else {
            "open"
        };
        (kind, reg_gating == "required_min_politeness")
    } else {
        (sent.register.policy.as_deref().unwrap_or("open"), false)
    };

    let register_policy = if policy_kind == "required" {
        RegisterPolicy::Required {
            required: canon_reg,
            required_target_lps: vec![LpId::from(lp_id)],
        }
    } else {
        RegisterPolicy::Any
    };

    let mut opt_raw_roles: BTreeSet<String> = BTreeSet::new();
    let mut target_or_host_roles: BTreeSet<String> = BTreeSet::new();

    if let Some(ev) = &sent.evidence {
        opt_raw_roles.extend(ev.optional_slots.iter().cloned());
        target_or_host_roles.extend(ev.target_slots.iter().cloned());
        target_or_host_roles.extend(ev.host_slots.iter().cloned());
    } else {
        if let Some(er) = &source_lp.evidence_rules {
            opt_raw_roles.extend(er.optional_roles.iter().cloned());
            for rs in &er.required_spans {
                if let Some(role) = &rs.role {
                    target_or_host_roles.insert(role.clone());
                }
            }
            for dg in &er.discontinuous_groups {
                target_or_host_roles.extend(dg.member_roles.iter().cloned());
            }
        }
        for ts in &sent.target_spans {
            target_or_host_roles.extend(ts.slots.iter().cloned());
        }
    }

    let mut group_ids: Vec<String> = Vec::with_capacity(groups.len());
    let mut group_is_req_for_target: Vec<bool> = Vec::with_capacity(groups.len());
    let mut group_is_optional: Vec<bool> = Vec::with_capacity(groups.len());
    let mut group_has_register: Vec<bool> = Vec::with_capacity(groups.len());

    for (idx, g) in groups.iter().enumerate() {
        let roles: Vec<&str> = g.iter().map(|sl| sl.slot.as_str()).collect();
        let mut role_tags: BTreeSet<&str> = roles.iter().copied().collect();
        for sl in g {
            if let Some(grp) = sl.group.as_deref().filter(|s| !s.is_empty()) {
                role_tags.insert(grp);
            }
        }
        let slug = slugify_roles(&roles);
        group_ids.push(format!("s{idx}_{slug}"));

        let glps = group_lps(g);
        let is_target_or_host = glps.contains(lp_id)
            || role_tags
                .iter()
                .any(|tag| target_or_host_roles.contains(*tag));
        let is_opt = roles.iter().all(|r| opt_raw_roles.contains(*r)) && !is_target_or_host;
        group_is_optional.push(is_opt);
        group_is_req_for_target.push(is_target_or_host);
        group_has_register.push(roles.iter().any(|r| REGISTER_ROLES.contains(r)));
    }

    if !group_has_register.iter().any(|&flag| flag) {
        if let Some(last) = group_has_register.last_mut() {
            *last = true;
        }
    }

    let binding_indices: Vec<usize> = group_is_req_for_target
        .iter()
        .enumerate()
        .filter_map(|(i, &flag)| flag.then_some(i))
        .collect();
    if binding_indices.is_empty() {
        bail!("no slot bound for target LP {lp_id} on {}", sent.id);
    }
    if binding_indices.iter().any(|&i| group_is_optional[i]) {
        bail!(
            "optional slot in binding_indices for {lp_id} on {}",
            sent.id
        );
    }
    let use_binding = binding_indices.len() > 1;

    let mut slots_out: Vec<SlotSpec> = Vec::with_capacity(groups.len());
    let mut slot_ruby: BTreeMap<String, Vec<RubySegment>> = BTreeMap::new();
    let mut all_valid_surfaces: BTreeSet<String> = BTreeSet::new();
    let canon_reads: Vec<String> = groups.iter().map(|g| concat_readings(g)).collect();
    let canon_texts: Vec<String> = groups.iter().map(|g| concat_texts(g)).collect();
    let opp_dir = opposite_register_direction(sent, policy_kind, is_min_politeness, canon_reg);
    let allow_te_iru_expansion = lp_id != TARGET_LP_I_NUKI_TERU;

    let mut nm_slot_blocked: Vec<BTreeSet<String>> = vec![BTreeSet::new(); groups.len()];
    let mut nm_full_blocked: BTreeSet<String> = BTreeSet::new();
    for nm in nms_for_sent {
        if opp_dir.is_some() && is_register_mismatch_nm(nm) {
            continue;
        }
        let nm_jp = norm_no_punct(&nm.japanese);
        let nm_rd = norm_no_punct(&nm.reading);
        nm_full_blocked.insert(nm_jp.clone());
        nm_full_blocked.insert(nm_rd.clone());
        nm_full_blocked.insert(compact_surface_key(&nm.japanese));
        nm_full_blocked.insert(compact_surface_key(&nm.reading));
        for i in 0..groups.len() {
            let pre_t: String = canon_texts[..i].concat();
            let suf_t: String = canon_texts[i + 1..].concat();
            let pre_r: String = canon_reads[..i].concat();
            let suf_r: String = canon_reads[i + 1..].concat();
            if let (Some(mt), Some(mr)) = (
                nm_jp
                    .strip_prefix(pre_t.as_str())
                    .and_then(|rest| rest.strip_suffix(suf_t.as_str())),
                nm_rd
                    .strip_prefix(pre_r.as_str())
                    .and_then(|rest| rest.strip_suffix(suf_r.as_str())),
            ) {
                if !mt.is_empty() && !mr.is_empty() {
                    nm_slot_blocked[i].insert(mt.to_owned());
                    nm_slot_blocked[i].insert(mr.to_owned());
                    break;
                }
            }
        }
    }

    for (idx, g) in groups.iter().enumerate() {
        let gid = &group_ids[idx];
        let raw_read = &canon_reads[idx];
        let raw_text = &canon_texts[idx];

        let mut surfaces = Vec::new();
        for s in [raw_read, raw_text] {
            if !surfaces.iter().any(|existing| existing == s) {
                surfaces.push(s.clone());
            }
        }

        if g.len() > 1 && g.iter().any(|sl| opt_raw_roles.contains(&sl.slot)) {
            let trimmed_r: String = g
                .iter()
                .filter(|sl| !opt_raw_roles.contains(&sl.slot))
                .map(|sl| sl.reading.as_str())
                .collect();
            let trimmed_t: String = g
                .iter()
                .filter(|sl| !opt_raw_roles.contains(&sl.slot))
                .map(|sl| sl.text.as_str())
                .collect();
            for s in [trimmed_r, trimmed_t] {
                if !s.is_empty() && !is_bare_particle(&s) && !surfaces.contains(&s) {
                    surfaces.push(s);
                }
            }
        }

        if allow_te_iru_expansion {
            let prev_g = idx.checked_sub(1).map(|p| groups[p].as_slice());
            expand_te_iru_uncontracted_surfaces(
                &mut surfaces,
                idx,
                &canon_reads,
                &canon_texts,
                is_te_iru_slot_group(g),
                is_standalone_inuki_slot_group(g, prev_g),
                &nm_slot_blocked,
                &nm_full_blocked,
                &all_valid_surfaces,
                &[],
            );
        }

        let glps = group_lps(g);
        let exposed: Vec<LpId> = glps
            .iter()
            .filter(|id| id.as_str() != lp_id)
            .map(|id| LpId::from(id.as_str()))
            .collect();
        let probed: Vec<LpId> = if use_binding {
            Vec::new()
        } else if glps.contains(lp_id) {
            vec![LpId::from(lp_id)]
        } else {
            Vec::new()
        };
        let mut branch = BTreeMap::new();
        if use_binding && binding_indices.contains(&idx) {
            branch.insert("target_credit".to_owned(), "yes".to_owned());
        }

        let canon_real = Realization {
            id: RealizationId::new(format!("{gid}_canon")),
            accepted_surfaces: surfaces.clone(),
            canonical_display: raw_read.clone(),
            register: group_has_register[idx].then_some(canon_reg),
            branch_constraints: branch,
            is_alternate_only: false,
            probed_lps: probed,
            exposed_lps: exposed,
            is_contrast_near_miss: false,
            contrast_failed_lps: Vec::new(),
            contrast_code: None,
        };
        insert_slot_ruby(
            &mut slot_ruby,
            raw_read,
            group_ruby_segments(g),
            &sent.id,
            false,
        )?;

        all_valid_surfaces.extend(surfaces);
        slots_out.push(SlotSpec {
            id: SlotId::new(gid.clone()),
            display_order: idx,
            optional: group_is_optional[idx],
            placeholder: String::new(),
            requires_bound_host: true,
            realizations: vec![canon_real],
        });
    }

    let mut seen_slot_surfaces: Vec<BTreeSet<String>> = slots_out
        .iter()
        .map(|s| {
            s.realizations[0]
                .accepted_surfaces
                .iter()
                .cloned()
                .collect()
        })
        .collect();

    let mut host_partial_candidates: Vec<(usize, Vec<&StagedSlot>)> = Vec::new();
    for (idx, g) in groups.iter().enumerate() {
        if group_is_optional[idx] {
            continue;
        }
        if is_noun_particle_host_group(g) {
            host_partial_candidates.push((idx, vec![g[0]]));
        } else if let Some(host_slots) = predicate_sfp_host_prefix(g, &opt_raw_roles) {
            host_partial_candidates.push((idx, host_slots));
        }
    }

    let mut sentence_alternatives: Vec<SentenceAlternative> = Vec::new();
    let mut seen_alt_surfaces: BTreeSet<String> = BTreeSet::new();
    let mut alt_compiled_count = 0usize;
    let mut alt_dropped_count = 0usize;
    let mut verified_full_credit_alts: Vec<(String, String)> = Vec::new();
    let mut alt_note_keys: Vec<(usize, Vec<String>)> = Vec::new();

    // Process `full_credit` alternatives before reduced-credit alternates so a
    // lower-credit entry sharing the same surface key can never shadow `full_credit`.
    let mut ordered_alts: Vec<(usize, &StagedAlternative)> =
        sent.valid_alternatives.iter().enumerate().collect();
    ordered_alts.sort_by_key(|(idx, alt)| {
        let tier = match alt.verdict.as_str() {
            "full_credit" => 0u8,
            "target_credit_only" | "target_credit_register_missed" => 1,
            _ => 2,
        };
        (tier, *idx)
    });

    for (alt_idx, alt) in ordered_alts {
        let alt_reg = map_register(&alt.register);
        let verdict = alt.verdict.as_str();
        if verdict == "meaning_ok_no_target_credit"
            && policy_kind == "required"
            && alt_reg != canon_reg
        {
            alt_dropped_count += 1;
            continue;
        }

        let agroups = merge_slots(&alt.slots, &alt.japanese);
        if agroups.is_empty() {
            alt_dropped_count += 1;
            continue;
        }
        let atext: Vec<String> = agroups.iter().map(|g| concat_texts(g)).collect();
        let aread: Vec<String> = agroups.iter().map(|g| concat_readings(g)).collect();
        let is_alt_only = verdict != "full_credit";
        let grants_target_credit = matches!(
            verdict,
            "full_credit" | "target_credit_only" | "target_credit_register_missed"
        );

        let mut handled_single_slot = false;
        let mut already_accepted_by_slot = false;
        let mut single_slot_canon: Option<String> = None;
        if agroups.len() == groups.len() {
            let diffs: Vec<usize> = (0..groups.len())
                .filter(|&i| atext[i] != canon_texts[i] || aread[i] != canon_reads[i])
                .collect();
            // A non-credit alt (`meaning_ok_no_target_credit`) can only live on a single
            // slot if that slot is the sole credit-bearing slot; otherwise remaining
            // credit-bearing slots would either cause `REJECT_BRANCH_CONFLICT` (under
            // `use_binding`) or wrongly award target credit.
            if diffs.len() == 1
                && (grants_target_credit || (!use_binding && binding_indices.contains(&diffs[0])))
            {
                let k = diffs[0];
                let ar = &aread[k];
                let at = &atext[k];
                if !ar.is_empty()
                    && !at.is_empty()
                    && !is_bare_particle(ar)
                    && !is_bare_particle(at)
                {
                    let mut cand_surfs = Vec::new();
                    for s in [ar, at] {
                        if !cand_surfs.iter().any(|existing| existing == s)
                            && !all_valid_surfaces.contains(s)
                        {
                            cand_surfs.push(s.clone());
                        }
                    }
                    let slot_accepts_both = if !is_alt_only {
                        slots_out[k].realizations.iter().any(|r| {
                            !r.is_contrast_near_miss
                                && !r.is_alternate_only
                                && r.accepted_surfaces.iter().any(|s| s == ar)
                        }) && slots_out[k].realizations.iter().any(|r| {
                            !r.is_contrast_near_miss
                                && !r.is_alternate_only
                                && r.accepted_surfaces.iter().any(|s| s == at)
                        })
                    } else {
                        seen_slot_surfaces[k].contains(ar) && seen_slot_surfaces[k].contains(at)
                    };
                    if cand_surfs.is_empty() && slot_accepts_both {
                        already_accepted_by_slot = true;
                    } else if !cand_surfs.is_empty()
                        && !seen_slot_surfaces
                            .iter()
                            .any(|slot_set| cand_surfs.iter().any(|s| slot_set.contains(s)))
                    {
                        if allow_te_iru_expansion {
                            let prev_ag = k.checked_sub(1).map(|p| agroups[p].as_slice());
                            expand_te_iru_uncontracted_surfaces(
                                &mut cand_surfs,
                                k,
                                &canon_reads,
                                &canon_texts,
                                is_te_iru_slot_group(&agroups[k]),
                                is_standalone_inuki_slot_group(&agroups[k], prev_ag),
                                &nm_slot_blocked,
                                &nm_full_blocked,
                                &all_valid_surfaces,
                                &seen_slot_surfaces,
                            );
                        }

                        let mut alt_probed = Vec::new();
                        let mut alt_branch = BTreeMap::new();
                        if grants_target_credit {
                            if use_binding && binding_indices.contains(&k) {
                                alt_branch.insert("target_credit".to_owned(), "yes".to_owned());
                            } else if !use_binding && group_lps(&groups[k]).contains(lp_id) {
                                alt_probed.push(LpId::from(lp_id));
                            }
                        }

                        let register = if is_min_politeness
                            && verdict == "full_credit"
                            && alt_reg != canon_reg
                        {
                            group_has_register[k].then_some(canon_reg)
                        } else if group_has_register[k]
                            || (policy_kind == "required" && alt_reg != canon_reg)
                        {
                            Some(alt_reg)
                        } else {
                            None
                        };

                        let alt_exposed: Vec<LpId> = group_lps(&agroups[k])
                            .into_iter()
                            .filter(|id| id.as_str() != lp_id)
                            .map(|id| LpId::from(id.as_str()))
                            .collect();
                        let alt_real = Realization {
                            id: RealizationId::new(format!("{}_alt_{alt_idx}", group_ids[k])),
                            accepted_surfaces: cand_surfs.clone(),
                            canonical_display: ar.clone(),
                            register,
                            branch_constraints: alt_branch,
                            is_alternate_only: is_alt_only,
                            probed_lps: alt_probed,
                            exposed_lps: alt_exposed,
                            is_contrast_near_miss: false,
                            contrast_failed_lps: Vec::new(),
                            contrast_code: None,
                        };
                        insert_slot_ruby(
                            &mut slot_ruby,
                            ar,
                            group_ruby_segments(&agroups[k]),
                            &sent.id,
                            true,
                        )?;
                        slots_out[k].realizations.push(alt_real);
                        seen_slot_surfaces[k].extend(cand_surfs.iter().cloned());
                        all_valid_surfaces.extend(cand_surfs);
                        let alt_reg_allowed = verdict != "target_credit_register_missed"
                            && !(policy_kind == "required"
                                && alt_reg != canon_reg
                                && !(is_min_politeness && verdict == "full_credit"));
                        if !group_is_optional[k] && alt_reg_allowed {
                            if is_noun_particle_host_group(&agroups[k]) {
                                host_partial_candidates.push((k, vec![agroups[k][0]]));
                            } else if let Some(host_slots) =
                                predicate_sfp_host_prefix(&agroups[k], &opt_raw_roles)
                            {
                                host_partial_candidates.push((k, host_slots));
                            }
                        }
                        handled_single_slot = true;
                        single_slot_canon = Some(ar.clone());
                    }
                }
            }
        }

        if handled_single_slot || already_accepted_by_slot {
            if handled_single_slot && verdict == "meaning_ok_no_target_credit" {
                let full_read_key = strip_jp_punctuation_key(&aread.concat());
                let mut keys = Vec::new();
                if !full_read_key.is_empty() {
                    keys.push(full_read_key);
                }
                if let Some(ar) = single_slot_canon {
                    let part_key = format!("part:{}", strip_jp_punctuation_key(&ar));
                    if part_key != "part:" {
                        keys.push(part_key);
                    }
                }
                if !keys.is_empty() {
                    alt_note_keys.push((alt_idx, keys));
                }
            }
            alt_compiled_count += 1;
            if verdict == "full_credit" {
                verified_full_credit_alts.push((alt.japanese.clone(), alt.reading.clone()));
            }
            continue;
        }

        let mut slot_readings = Vec::with_capacity(agroups.len());
        let mut full_ruby = Vec::new();
        for (ag_idx, ag) in agroups.iter().enumerate() {
            let r = &aread[ag_idx];
            if !r.is_empty() {
                slot_readings.push(r.clone());
                let segs = group_ruby_segments(ag);
                insert_slot_ruby(&mut slot_ruby, r, segs.clone(), &sent.id, true)?;
                full_ruby.extend(segs);
            }
        }
        let full_read: String = slot_readings.concat();
        let full_text: String = atext.concat();
        if full_read.is_empty() || full_text.is_empty() {
            alt_dropped_count += 1;
            continue;
        }
        let merged_full_ruby = merge_ruby_segments(full_ruby);
        insert_slot_ruby(&mut slot_ruby, &full_read, merged_full_ruby, &sent.id, true)?;

        let mut raw_surfs = Vec::new();
        for candidate in [
            full_read.as_str(),
            full_text.as_str(),
            alt.reading.as_str(),
            alt.japanese.as_str(),
        ] {
            let cleaned = norm_no_punct(candidate);
            if !cleaned.is_empty()
                && !is_bare_particle(cleaned.trim())
                && !raw_surfs.iter().any(|existing| existing == &cleaned)
            {
                raw_surfs.push(cleaned);
            }
        }
        if allow_te_iru_expansion {
            for (ag_idx, ag) in agroups.iter().enumerate() {
                let prev_ag = ag_idx.checked_sub(1).map(|p| agroups[p].as_slice());
                let is_te_iru = is_te_iru_slot_group(ag);
                if !is_te_iru {
                    continue;
                }
                let is_inuki = is_standalone_inuki_slot_group(ag, prev_ag);
                if let Some(u_r) = uncontracted_te_iru_counterpart(&aread[ag_idx], is_inuki) {
                    let expanded = format!(
                        "{}{u_r}{}",
                        aread[..ag_idx].concat(),
                        aread[ag_idx + 1..].concat()
                    );
                    if !raw_surfs.contains(&expanded) {
                        raw_surfs.push(expanded);
                    }
                }
                if let Some(u_t) = uncontracted_te_iru_counterpart(&atext[ag_idx], is_inuki) {
                    let expanded = format!(
                        "{}{u_t}{}",
                        atext[..ag_idx].concat(),
                        atext[ag_idx + 1..].concat()
                    );
                    if !raw_surfs.contains(&expanded) {
                        raw_surfs.push(expanded);
                    }
                }
            }
        }

        let mut alt_surfs = Vec::new();
        for surf in raw_surfs {
            let key = compact_surface_key(&surf);
            if key.is_empty() || is_bare_particle(&key) || nm_full_blocked.contains(&key) {
                continue;
            }
            if seen_alt_surfaces.insert(key) {
                alt_surfs.push(surf);
            }
        }
        if alt_surfs.is_empty() {
            alt_dropped_count += 1;
            continue;
        }

        let mut alt_lps = BTreeSet::new();
        for ag in &agroups {
            alt_lps.extend(group_lps(ag));
        }
        let exposed_lps: Vec<LpId> = alt_lps
            .iter()
            .filter(|id| id.as_str() != lp_id)
            .map(|id| LpId::from(id.as_str()))
            .collect();
        let probed_lps: Vec<LpId> = if matches!(
            verdict,
            "full_credit" | "target_credit_only" | "target_credit_register_missed"
        ) {
            vec![LpId::from(lp_id)]
        } else {
            Vec::new()
        };
        let register = if is_min_politeness && verdict == "full_credit" && alt_reg != canon_reg {
            Some(canon_reg)
        } else if policy_kind == "required" {
            Some(alt_reg)
        } else {
            None
        };

        let full_read_key = strip_jp_punctuation_key(&full_read);
        sentence_alternatives.push(SentenceAlternative {
            id: RealizationId::new(format!("{}_salt_{alt_idx}", sent.id)),
            accepted_surfaces: alt_surfs,
            slot_readings,
            canonical_display: full_read,
            register,
            is_alternate_only: is_alt_only,
            probed_lps,
            exposed_lps,
        });
        if verdict == "meaning_ok_no_target_credit" && !full_read_key.is_empty() {
            alt_note_keys.push((alt_idx, vec![full_read_key]));
        }
        alt_compiled_count += 1;
        if verdict == "full_credit" {
            verified_full_credit_alts.push((alt.japanese.clone(), alt.reading.clone()));
        }
    }

    let mut seen_nm_surfaces: BTreeSet<String> = BTreeSet::new();
    let mut seen_opp_surfaces: BTreeSet<String> = BTreeSet::new();
    let mut near_miss_hints: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut near_miss_hints_clean = 0usize;
    let mut near_miss_hints_skipped = 0usize;
    for (nm_idx, nm) in nms_for_sent.iter().enumerate() {
        let nm_jp = norm_no_punct(&nm.japanese);
        let nm_rd = norm_no_punct(&nm.reading);
        let mut matched_slot: Option<(usize, String, String)> = None;
        for i in 0..groups.len() {
            let pre_t: String = canon_texts[..i].concat();
            let suf_t: String = canon_texts[i + 1..].concat();
            let pre_r: String = canon_reads[..i].concat();
            let suf_r: String = canon_reads[i + 1..].concat();
            let mid_t = nm_jp
                .strip_prefix(pre_t.as_str())
                .and_then(|rest| rest.strip_suffix(suf_t.as_str()));
            let mid_r = nm_rd
                .strip_prefix(pre_r.as_str())
                .and_then(|rest| rest.strip_suffix(suf_r.as_str()));
            if let (Some(mt), Some(mr)) = (mid_t, mid_r) {
                if !mt.is_empty() && !mr.is_empty() {
                    matched_slot = Some((i, mr.to_owned(), mt.to_owned()));
                    break;
                }
            }
        }
        let Some((k, mr, mt)) = matched_slot else {
            continue;
        };

        if let Some(dir) = opp_dir.filter(|_| is_register_mismatch_nm(nm)) {
            let opp_reg = match dir {
                OppositeRegisterDirection::PoliteExpected => {
                    if nm.error_class.as_deref() == Some("register")
                        && canon_reg == Register::Kenjougo
                        && (mt.ends_with("ました") || mt.ends_with("ます") || mt.ends_with("です"))
                    {
                        Register::Polite
                    } else {
                        Register::Casual
                    }
                }
                OppositeRegisterDirection::CasualExactExpected => Register::Polite,
            };
            let _ = push_opposite_register_realization(
                &mut slots_out[k],
                format!("{}_reg_nm_{nm_idx}", group_ids[k]),
                &[(mt, mr)],
                opp_reg,
                &sent.id,
                &all_valid_surfaces,
                &seen_nm_surfaces,
                &mut seen_opp_surfaces,
                &seen_slot_surfaces,
                &mut slot_ruby,
            )?;
            continue;
        }

        let mut nm_surfs = Vec::new();
        for s in [&mr, &mt] {
            if !s.is_empty()
                && !all_valid_surfaces.contains(s)
                && !seen_nm_surfaces.contains(s)
                && !seen_opp_surfaces.contains(s)
                && !nm_surfs.iter().any(|existing| existing == s)
            {
                nm_surfs.push(s.clone());
            }
        }
        if nm_surfs.is_empty() {
            continue;
        }
        seen_nm_surfaces.extend(nm_surfs.iter().cloned());
        if let Some(raw_why) = nm.why.as_deref() {
            let clean_why = sanitize_single_line(raw_why);
            if !clean_why.trim().is_empty() {
                if near_miss_hint_leaks_answer(&clean_why, &sent.japanese, Some(&sent.reading)) {
                    near_miss_hints_skipped += 1;
                } else {
                    near_miss_hints
                        .entry(group_ids[k].clone())
                        .or_default()
                        .entry(mr.clone())
                        .or_insert(clean_why);
                    near_miss_hints_clean += 1;
                }
            }
        }
        slots_out[k].realizations.push(Realization {
            id: RealizationId::new(format!("{}_nm_{nm_idx}", group_ids[k])),
            accepted_surfaces: nm_surfs,
            canonical_display: mr,
            register: None,
            branch_constraints: BTreeMap::new(),
            is_alternate_only: false,
            probed_lps: Vec::new(),
            exposed_lps: Vec::new(),
            is_contrast_near_miss: true,
            contrast_failed_lps: nm
                .fails_lps
                .iter()
                .map(|s| LpId::from(s.as_str()))
                .collect(),
            contrast_code: nm.role.clone(),
        });
    }

    if let Some(dir) = opp_dir {
        let opp_reg = match dir {
            OppositeRegisterDirection::PoliteExpected => Register::Casual,
            OppositeRegisterDirection::CasualExactExpected => Register::Polite,
        };
        for (k, g) in groups.iter().enumerate() {
            if !group_has_register[k] {
                continue;
            }
            let prev_g = k.checked_sub(1).map(|p| groups[p].as_slice());
            let candidates = match dir {
                OppositeRegisterDirection::PoliteExpected => polite_slot_to_casual(g, prev_g),
                OppositeRegisterDirection::CasualExactExpected => casual_slot_to_polite(g),
            };
            if candidates.is_empty() {
                continue;
            }
            let _ = push_opposite_register_realization(
                &mut slots_out[k],
                format!("{}_reg_morph", group_ids[k]),
                &candidates,
                opp_reg,
                &sent.id,
                &all_valid_surfaces,
                &seen_nm_surfaces,
                &mut seen_opp_surfaces,
                &seen_slot_surfaces,
                &mut slot_ruby,
            )?;
        }
    }

    let ordering: Vec<OrderingConstraint> = (0..group_ids.len().saturating_sub(1))
        .map(|i| OrderingConstraint {
            before: SlotId::new(group_ids[i].clone()),
            after: SlotId::new(group_ids[i + 1].clone()),
        })
        .collect();

    let mut lp_bindings = Vec::new();
    if use_binding {
        let mut required_branch = BTreeMap::new();
        required_branch.insert("target_credit".to_owned(), "yes".to_owned());
        lp_bindings.push(LpSpanBinding {
            lp_id: LpId::from(lp_id),
            required_slots: binding_indices
                .iter()
                .map(|&i| SlotId::new(group_ids[i].clone()))
                .collect(),
            required_branch,
        });
    }

    let mut slot_host_partials: Vec<HostStemPartial> = Vec::new();
    let mut seen_host_keys: BTreeSet<(usize, String)> = BTreeSet::new();
    let mut seen_host_surfaces: BTreeSet<String> = BTreeSet::new();
    for (slot_idx, host_slots) in host_partial_candidates {
        let host_read_owned = concat_readings(&host_slots);
        let host_read = host_read_owned.trim();
        let host_text_owned = concat_texts(&host_slots);
        let host_text = host_text_owned.trim();
        if host_read.is_empty()
            || host_text.is_empty()
            || is_bare_particle(host_read)
            || is_bare_particle(host_text)
        {
            continue;
        }
        let pre_r: String = canon_reads[..slot_idx].concat();
        let suf_r: String = canon_reads[slot_idx + 1..].concat();
        let pre_t: String = canon_texts[..slot_idx].concat();
        let suf_t: String = canon_texts[slot_idx + 1..].concat();
        let is_nm_blocked = |s: &str| -> bool {
            let full_r = format!("{pre_r}{s}{suf_r}");
            let full_t = format!("{pre_t}{s}{suf_t}");
            nm_slot_blocked
                .get(slot_idx)
                .is_some_and(|set| set.contains(s))
                || nm_full_blocked.contains(&full_r)
                || nm_full_blocked.contains(&full_t)
                || nm_full_blocked.contains(&compact_surface_key(&full_r))
                || nm_full_blocked.contains(&compact_surface_key(&full_t))
        };

        let mut host_surfaces = Vec::new();
        for s in [host_read, host_text] {
            if !host_surfaces.iter().any(|existing| existing == s) {
                host_surfaces.push(s.to_owned());
            }
        }
        if host_surfaces.iter().any(|s| {
            all_valid_surfaces.contains(s)
                || seen_nm_surfaces.contains(s)
                || seen_opp_surfaces.contains(s)
                || seen_host_surfaces.contains(s)
                || is_nm_blocked(s)
        }) {
            continue;
        }

        let has_compatible_prefix = |candidate: &str| -> bool {
            slots_out[slot_idx].realizations.iter().any(|real| {
                !real.is_contrast_near_miss
                    && realization_allowed_by_policy(real, &register_policy)
                    && real
                        .accepted_surfaces
                        .iter()
                        .any(|rs| rs.len() > candidate.len() && rs.starts_with(candidate))
            })
        };

        if allow_te_iru_expansion && is_te_iru_slot_group(&host_slots) {
            let base_len = host_surfaces.len();
            for i in 0..base_len {
                if let Some(cand) = uncontracted_te_iru_counterpart(&host_surfaces[i], false) {
                    if !cand.is_empty()
                        && !host_surfaces.contains(&cand)
                        && !all_valid_surfaces.contains(&cand)
                        && !seen_nm_surfaces.contains(&cand)
                        && !seen_opp_surfaces.contains(&cand)
                        && !seen_host_surfaces.contains(&cand)
                        && !is_nm_blocked(&cand)
                        && has_compatible_prefix(&cand)
                    {
                        host_surfaces.push(cand);
                    }
                }
            }
        }

        let has_compatible_real = slots_out[slot_idx].realizations.iter().any(|real| {
            !real.is_contrast_near_miss
                && realization_allowed_by_policy(real, &register_policy)
                && real.accepted_surfaces.iter().any(|rs| {
                    host_surfaces
                        .iter()
                        .any(|hs| rs.len() > hs.len() && rs.starts_with(hs.as_str()))
                })
        });
        if !has_compatible_real {
            continue;
        }
        if !seen_host_keys.insert((slot_idx, host_read.to_owned())) {
            continue;
        }
        insert_slot_ruby(
            &mut slot_ruby,
            host_read,
            group_ruby_segments(&host_slots),
            &sent.id,
            true,
        )?;
        seen_host_surfaces.extend(host_surfaces.iter().cloned());
        slot_host_partials.push(HostStemPartial {
            slot_id: slots_out[slot_idx].id.clone(),
            host_surfaces,
            host_display: host_read.to_owned(),
        });
    }

    Ok(BuiltLattice {
        lattice: RealizationLattice {
            lattice_id: format!("preview:{}", sent.id),
            is_symbolic_fixture: false,
            register_policy,
            terminal_punctuation: term_punct,
            slots: slots_out,
            ordering,
            lp_bindings,
        },
        slot_ruby,
        slot_host_partials,
        sentence_alternatives,
        near_miss_hints,
        near_miss_hints_clean,
        near_miss_hints_skipped,
        alt_compiled_count,
        alt_dropped_count,
        verified_full_credit_alts,
        alt_note_keys,
    })
}

fn extract_inpack_dnf_bundles(
    prereqs_list: &[StagedPrereqs],
    in_pack_ids: &BTreeSet<&str>,
) -> Vec<Vec<String>> {
    let mut bundles: Vec<Vec<String>> = Vec::new();
    let mut seen: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut any_raw = false;
    let mut has_purely_external_branch = false;

    for prereqs in prereqs_list {
        if prereqs.any_of.is_empty() {
            continue;
        }
        any_raw = true;
        for entry in &prereqs.any_of {
            let raw_deps: Vec<&str> = match entry {
                StagedPrereqEntry::Bundle { all_of } => all_of.iter().map(String::as_str).collect(),
                StagedPrereqEntry::Single(s) => vec![s.as_str()],
            };
            let deps: Vec<String> = raw_deps
                .into_iter()
                .filter(|d| in_pack_ids.contains(d))
                .map(ToOwned::to_owned)
                .collect();
            if deps.is_empty() {
                has_purely_external_branch = true;
                continue;
            }
            let key: Vec<String> = deps
                .iter()
                .cloned()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if seen.insert(key) {
                bundles.push(deps);
            }
        }
    }

    if !any_raw || has_purely_external_branch {
        return Vec::new();
    }
    bundles
}

fn band_rank(band: &str) -> u8 {
    match band {
        "N5" => 0,
        "N4" => 1,
        "N3" => 2,
        "N2" => 3,
        "N1" => 4,
        _ => 99,
    }
}

type TopoSortKey = (u8, u8, usize, usize, String);

fn topological_band_order(by_id: &BTreeMap<String, MergedLpRecord>) -> Result<Vec<MergedLpRecord>> {
    let in_pack_ids: BTreeSet<&str> = by_id.keys().map(String::as_str).collect();
    let mut bundles_by_lp: BTreeMap<&str, Vec<Vec<String>>> = BTreeMap::new();
    let mut dependents: BTreeMap<&str, Vec<&str>> =
        by_id.keys().map(|lid| (lid.as_str(), Vec::new())).collect();

    for (lid, rec) in by_id {
        let bundles = extract_inpack_dnf_bundles(&rec.prereqs_list, &in_pack_ids);
        for b in &bundles {
            for dep in b {
                if let Some(list) = dependents.get_mut(dep.as_str()) {
                    list.push(lid.as_str());
                }
            }
        }
        bundles_by_lp.insert(lid.as_str(), bundles);
    }

    let sort_key = |lid: &str| -> TopoSortKey {
        let rec = &by_id[lid];
        let is_non_root = u8::from(!rec.root);
        (
            is_non_root,
            band_rank(&rec.band),
            rec.b_idx,
            rec.o_idx,
            lid.to_owned(),
        )
    };

    let is_ready = |lid: &str, emitted: &BTreeSet<String>| -> bool {
        let bundles = &bundles_by_lp[lid];
        if bundles.is_empty() {
            return true;
        }
        bundles
            .iter()
            .any(|b| b.iter().all(|dep| emitted.contains(dep)))
    };

    let mut heap: BinaryHeap<Reverse<TopoSortKey>> = BinaryHeap::new();
    let mut queued: BTreeSet<String> = BTreeSet::new();
    let mut emitted: BTreeSet<String> = BTreeSet::new();
    let mut ordered_ids: Vec<String> = Vec::with_capacity(by_id.len());

    for lid in by_id.keys() {
        if is_ready(lid.as_str(), &emitted) {
            heap.push(Reverse(sort_key(lid.as_str())));
            queued.insert(lid.clone());
        }
    }

    while let Some(Reverse((_, _, _, _, lid))) = heap.pop() {
        if emitted.contains(&lid) {
            continue;
        }
        emitted.insert(lid.clone());
        ordered_ids.push(lid.clone());
        if let Some(deps_of) = dependents.get(lid.as_str()) {
            for &dep_lid in deps_of {
                if !emitted.contains(dep_lid)
                    && !queued.contains(dep_lid)
                    && is_ready(dep_lid, &emitted)
                {
                    heap.push(Reverse(sort_key(dep_lid)));
                    queued.insert(dep_lid.to_owned());
                }
            }
        }
    }

    if ordered_ids.len() != by_id.len() {
        let remaining: Vec<&str> = by_id
            .keys()
            .filter(|lid| !emitted.contains(*lid))
            .map(String::as_str)
            .collect();
        bail!(
            "topological prerequisite cycle detected: emitted {}/{}; stuck={}",
            ordered_ids.len(),
            by_id.len(),
            remaining.join(", ")
        );
    }

    let pos: BTreeMap<&str, usize> = ordered_ids
        .iter()
        .enumerate()
        .map(|(idx, lid)| (lid.as_str(), idx))
        .collect();
    for lid in &ordered_ids {
        let bundles = &bundles_by_lp[lid.as_str()];
        if !bundles.is_empty()
            && !bundles
                .iter()
                .any(|b| b.iter().all(|d| pos[d.as_str()] < pos[lid.as_str()]))
        {
            bail!("DNF prerequisite order violated for {lid}");
        }
    }

    Ok(ordered_ids
        .into_iter()
        .map(|lid| by_id[&lid].clone())
        .collect())
}

fn parse_vocab_lp_kind(raw: &str) -> Option<LpKind> {
    match raw.trim() {
        "lexeme_sense" => Some(LpKind::LexemeSense),
        "collocation" => Some(LpKind::Collocation),
        "orthography" => Some(LpKind::Orthography),
        _ => None,
    }
}

fn parse_jlpt_band(raw: &str) -> JlptBand {
    match raw.trim() {
        "N5" => JlptBand::N5,
        "N4" => JlptBand::N4,
        "N3" => JlptBand::N3,
        "N2" => JlptBand::N2,
        "N1" => JlptBand::N1,
        "cross" => JlptBand::Cross,
        _ => JlptBand::Unbanded,
    }
}

fn extract_staged_confusables(raw: &[StagedConfusable]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for entry in raw {
        let (sib, rel) = match entry {
            StagedConfusable::Id(id) => (id.trim(), "confusable"),
            StagedConfusable::Detailed {
                lp,
                lp_id,
                id,
                relation,
            } => {
                let target = lp
                    .as_deref()
                    .or(lp_id.as_deref())
                    .or(id.as_deref())
                    .unwrap_or("")
                    .trim();
                let rel_str = relation
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
                    .unwrap_or("confusable");
                (target, rel_str)
            }
        };
        if !sib.is_empty() && !sib.chars().any(char::is_control) && seen.insert(sib.to_owned()) {
            out.push((sib.to_owned(), rel.to_owned()));
        }
    }
    out
}

fn is_japanese_script_char(ch: char) -> bool {
    is_cjk(ch)
        || ('\u{3006}'..='\u{3007}').contains(&ch)
        || ('\u{3040}'..='\u{309F}').contains(&ch)
        || ('\u{30A0}'..='\u{30FF}').contains(&ch)
        || ('\u{31F0}'..='\u{31FF}').contains(&ch)
        || ('\u{F900}'..='\u{FAFF}').contains(&ch)
        || ('\u{FF01}'..='\u{FF5E}').contains(&ch)
        || ('\u{FF66}'..='\u{FF9F}').contains(&ch)
        || ('\u{20000}'..='\u{2FA1F}').contains(&ch)
}

fn lp_romaji_slug(lp_id: &str) -> Option<&str> {
    lp_id.split('.').nth(1).filter(|slug| !slug.is_empty())
}

fn normalize_kana_for_slug_match(raw: &str) -> String {
    normalize_vocab_surface(raw)
        .chars()
        .map(|ch| {
            let hira = if ('\u{30A1}'..='\u{30F6}').contains(&ch) {
                char::from_u32(ch as u32 - 0x60).unwrap_or(ch)
            } else {
                ch
            };
            // Hepburn romaji collapses yotsugana (`ji` -> じ/ぢ, `zu` -> ず/づ).
            match hira {
                'ぢ' => 'じ',
                'づ' => 'ず',
                _ => hira,
            }
        })
        .collect()
}

fn romaji_slug_to_hiragana(slug: &str) -> Option<String> {
    if slug.is_empty() || !slug.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-') {
        return None;
    }
    let mut out = String::new();
    for seg in slug.split('-') {
        if seg.is_empty() {
            continue;
        }
        let lower = seg.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let mut ime = String::with_capacity(bytes.len() + 2);
        for (i, &b) in bytes.iter().enumerate() {
            ime.push(b as char);
            // In Hepburn slugs (`anna`, `konna`, `minna`), `nn` before a vowel or `y` denotes
            // `ん` + `n-row` rather than IME's `ん` + bare vowel/y.
            if b == b'n'
                && i > 0
                && bytes[i - 1] == b'n'
                && (i < 2 || bytes[i - 2] != b'n')
                && bytes
                    .get(i + 1)
                    .is_some_and(|next| matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y'))
            {
                ime.push('n');
            }
        }
        let converted = kg_input::to_kana(&ime, kg_input::ScriptMode::Hiragana);
        if converted.chars().any(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        out.push_str(&converted);
    }
    (!out.is_empty()).then(|| normalize_kana_for_slug_match(&out))
}

fn contains_japanese_script(text: &str) -> bool {
    text.chars().any(is_japanese_script_char)
}

fn contains_ascii_word_ci(haystack: &str, needle: &str) -> bool {
    if needle.len() < 2 {
        return false;
    }
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let bytes = h.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0usize;
    while let Some(rel) = h[start..].find(&n) {
        let pos = start + rel;
        let end = pos + n.len();
        let left_ok = pos == 0 || !is_word(bytes[pos - 1]);
        let right_ok = end == bytes.len() || !is_word(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn sentence_role_rank(role: &str) -> u8 {
    match role {
        "intro" => 0,
        "probe" => 1,
        "delayed_1" => 2,
        "delayed_2" => 3,
        _ => 4,
    }
}

struct VocabDraft {
    lp_kind: LpKind,
    canonical_display: String,
    canonical_reading: Option<String>,
    accepted_surfaces: Vec<String>,
    accepted_readings: Vec<String>,
    normalized_surfaces: BTreeSet<String>,
    has_slug_reading: bool,
}

struct VocabProseSources {
    raw_pc_sha256: String,
    concise_pc_sha256: Option<String>,
    intro_lit_sha256: Option<String>,
    vocab_cue_sha256: Option<String>,
}

impl VocabProseSources {
    fn from_record(rec: &MergedLpRecord) -> Self {
        Self {
            raw_pc_sha256: sha256_hex(rec.production_contrast_summary.as_bytes()),
            concise_pc_sha256: extract_contrast_head_raw(&rec.production_contrast_summary)
                .map(|s| sha256_hex(s.as_bytes())),
            intro_lit_sha256: single_slot_intro_gloss(rec).map(|s| sha256_hex(s.as_bytes())),
            vocab_cue_sha256: rec.vocab_cue.as_deref().map(|s| sha256_hex(s.as_bytes())),
        }
    }

    fn matches_prompt_and_hints(&self, prompt_token: &str, hint_cues: &[String]) -> bool {
        let prompt_hash = sha256_hex(prompt_token.as_bytes());
        let prompt_ok = prompt_hash == self.raw_pc_sha256
            || self.concise_pc_sha256.as_deref() == Some(prompt_hash.as_str())
            || self.intro_lit_sha256.as_deref() == Some(prompt_hash.as_str())
            || self.vocab_cue_sha256.as_deref() == Some(prompt_hash.as_str());
        let hints_ok = hint_cues
            .iter()
            .all(|cue| sha256_hex(cue.as_bytes()) == self.raw_pc_sha256);
        prompt_ok && hints_ok
    }
}

fn is_holdout_sentence(sent: &StagedSentence) -> bool {
    sent.is_holdout == Some(true) || sent.role.trim().eq_ignore_ascii_case("holdout")
}

fn single_slot_intro_gloss(rec: &MergedLpRecord) -> Option<String> {
    let intro = rec
        .sent_entries
        .iter()
        .map(|e| &e.sentence)
        .find(|s| s.role == "intro" && !is_holdout_sentence(s))?;
    if intro.slots.len() != 1 || !group_lps(&[&intro.slots[0]]).contains(&rec.id) {
        return None;
    }
    let raw_lit = intro
        .literal
        .as_deref()
        .or(intro.literal_en.as_deref())
        .filter(|s| !s.is_empty() && *s == s.trim())?;
    let cleaned = raw_lit.trim_end_matches(['.', '?']).trim_end();
    if cleaned.is_empty()
        || cleaned.contains(',')
        || cleaned.split_whitespace().count() > 4
        || cleaned.chars().any(char::is_control)
    {
        return None;
    }
    Some(cleaned.to_owned())
}

fn split_first_sentence_boundary(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        // Ellipses ("..." followed by space) are not sentence terminators.
        if bytes[i] == b'.' && bytes[i + 1] == b' ' && (i == 0 || bytes[i - 1] != b'.') {
            return Some((&text[..i], &text[i + 2..]));
        }
    }
    None
}

fn strip_trailing_sentence_period(text: &str) -> &str {
    if text.ends_with('.') && !text.ends_with("..") {
        &text[..text.len() - 1]
    } else {
        text
    }
}

fn extract_contrast_head_raw(raw_pc: &str) -> Option<String> {
    if raw_pc.is_empty() || raw_pc != raw_pc.trim() {
        return None;
    }
    let mut head = split_first_sentence_boundary(raw_pc)
        .map_or(raw_pc, |(first, _)| first)
        .trim_end();
    for sep in [
        ": ",
        ", as opposed to ",
        " as opposed to ",
        ", with no particle needed",
    ] {
        if let Some((prefix, _)) = head.split_once(sep) {
            head = prefix.trim_end();
        }
    }
    let head = strip_trailing_sentence_period(head).trim_end();
    (!head.is_empty()).then(|| head.to_owned())
}

fn is_explanatory_contrast_summary(pc: &str) -> bool {
    split_first_sentence_boundary(pc).is_some()
        || pc.contains(": ")
        || pc.contains(", as opposed to ")
        || pc.contains(" as opposed to ")
        || pc.contains(", even when ")
        || pc.contains(", with no particle needed")
}

fn passes_vocab_text_guards(text: &str, rec_slug: Option<&str>, rec: &MergedLpRecord) -> bool {
    if text.is_empty() || text.chars().any(char::is_control) || contains_japanese_script(text) {
        return false;
    }
    if let Some(romaji_slug) = rec_slug {
        if romaji_slug
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'-')
            && contains_ascii_word_ci(text, romaji_slug)
        {
            return false;
        }
    }
    let lower = text.to_ascii_lowercase();
    let leaks_nm = rec.nms_by_sid.values().flatten().any(|nm| {
        [norm_no_punct(&nm.japanese), norm_no_punct(&nm.reading)]
            .into_iter()
            .filter(|t| !t.is_empty())
            .any(|t| lower.contains(&t.to_ascii_lowercase()))
    });
    !leaks_nm
}

fn select_vocab_prompt_and_hints(
    rec: &MergedLpRecord,
    rec_slug: Option<&str>,
) -> Option<(String, Vec<String>)> {
    let raw_pc = rec.production_contrast_summary.trim();
    if let Some(cue) = rec.vocab_cue.as_deref() {
        if !passes_vocab_text_guards(cue, rec_slug, rec) {
            return None;
        }
        let hint_cues = if !raw_pc.is_empty()
            && passes_vocab_text_guards(raw_pc, rec_slug, rec)
            && cue != strip_trailing_sentence_period(raw_pc)
        {
            vec![raw_pc.to_owned()]
        } else {
            Vec::new()
        };
        return Some((cue.to_owned(), hint_cues));
    }

    let sense_slug = rec.id.split('.').nth(2).unwrap_or("");
    let preserves_qualifier = !sense_slug.ends_with("-touch") && !sense_slug.ends_with("-weather");

    let concise_gloss = if is_explanatory_contrast_summary(raw_pc) {
        single_slot_intro_gloss(rec)
            .filter(|g| preserves_qualifier && passes_vocab_text_guards(g, rec_slug, rec))
            .or_else(|| {
                extract_contrast_head_raw(rec.production_contrast_summary.as_str())
                    .filter(|g| passes_vocab_text_guards(g, rec_slug, rec))
            })
            .unwrap_or_else(|| raw_pc.to_owned())
    } else {
        raw_pc.to_owned()
    };

    if !passes_vocab_text_guards(&concise_gloss, rec_slug, rec) {
        return None;
    }

    let hint_cues = if concise_gloss != strip_trailing_sentence_period(raw_pc)
        && passes_vocab_text_guards(raw_pc, rec_slug, rec)
    {
        vec![raw_pc.to_owned()]
    } else {
        Vec::new()
    };
    Some((concise_gloss, hint_cues))
}

/// Deterministically compile standalone vocabulary items for eligible staged `V` LPs
/// (`lexeme_sense`, `collocation`, `orthography`; non-holdout, non-quarantined) using strictly
/// existing staged LP metadata with zero invented learner prose and zero pre-close leakage.
fn compile_vocab_items(ordered: &[MergedLpRecord]) -> Result<Vec<VocabItemSpec>> {
    let mut drafts: BTreeMap<&str, VocabDraft> = BTreeMap::new();

    for rec in ordered {
        let Some(lp_kind) = rec.vocab_kind else {
            continue;
        };
        if rec.is_holdout
            || rec
                .domain
                .as_deref()
                .is_some_and(|dom| dom.trim() != "vocab")
            || rec
                .vocab_spec
                .as_ref()
                .is_some_and(|vs| !vs.standalone_eligible)
        {
            continue;
        }
        let slug_kana = lp_romaji_slug(&rec.id).and_then(romaji_slug_to_hiragana);
        let mut has_slug_reading = false;
        let mut surfaces = BTreeSet::new();
        let mut readings = BTreeSet::new();
        let mut observed_target_surfaces: Vec<String> = Vec::new();
        let mut best_canonical: Option<(u8, u8, usize, String, Option<String>)> = None;

        for (idx, entry) in rec.sent_entries.iter().enumerate() {
            let sent = &entry.sentence;
            if is_holdout_sentence(sent) {
                continue;
            }
            let (surf, read) = target_surface_and_reading(&rec.id, sent);
            let surf = surf.trim();
            let read = read.trim();
            if surf.is_empty()
                || surf.contains('〜')
                || surf.chars().any(char::is_control)
                || read.chars().any(char::is_control)
            {
                continue;
            }
            surfaces.insert(surf.to_owned());
            observed_target_surfaces.push(surf.to_owned());
            let mut matches_slug = false;
            let clean_read = (!read.is_empty() && !read.contains('〜')).then(|| read.to_owned());
            if let Some(ref r) = clean_read {
                surfaces.insert(r.clone());
                readings.insert(r.clone());
                if slug_kana.as_deref() == Some(normalize_kana_for_slug_match(r).as_str()) {
                    matches_slug = true;
                    has_slug_reading = true;
                }
            }
            let dict_miss = u8::from(!matches_slug);
            let rank = sentence_role_rank(&sent.role);
            if best_canonical
                .as_ref()
                .is_none_or(|(best_d, best_r, best_i, _, _)| {
                    (dict_miss, rank, idx) < (*best_d, *best_r, *best_i)
                })
            {
                best_canonical = Some((dict_miss, rank, idx, surf.to_owned(), clean_read));
            }
        }

        let (canonical_display, canonical_reading) = if let Some(vs) = rec.vocab_spec.as_ref() {
            let lemma = vs.canonical_lemma.trim();
            let reading = vs.canonical_reading.trim();
            if lemma.is_empty() || reading.is_empty() {
                continue;
            }
            surfaces.insert(lemma.to_owned());
            surfaces.insert(reading.to_owned());
            readings.insert(reading.to_owned());
            has_slug_reading = true;
            // When none of the LP's non-holdout staged sentences use the kanji form in
            // `canonical_lemma`, display the kana reading while still accepting the kanji.
            let lemma_kanji: Vec<char> = lemma
                .chars()
                .filter(|&ch| is_kanji_for_ruby(ch))
                .collect();
            let display = if !lemma_kanji.is_empty()
                && !observed_target_surfaces.is_empty()
                && !observed_target_surfaces
                    .iter()
                    .any(|s| lemma_kanji.iter().any(|k| s.contains(*k)))
            {
                reading.to_owned()
            } else {
                lemma.to_owned()
            };
            (display, Some(reading.to_owned()))
        } else {
            let Some((_, _, _, disp, read)) = best_canonical else {
                continue;
            };
            (disp, read)
        };
        let accepted_surfaces: Vec<String> = surfaces.into_iter().collect();
        let accepted_readings: Vec<String> = readings.into_iter().collect();
        let normalized_surfaces: BTreeSet<String> = accepted_surfaces
            .iter()
            .map(|s| normalize_vocab_surface(s))
            .collect();
        drafts.insert(
            rec.id.as_str(),
            VocabDraft {
                lp_kind,
                canonical_display,
                canonical_reading,
                accepted_surfaces,
                accepted_readings,
                normalized_surfaces,
                has_slug_reading,
            },
        );
    }

    let mut compiled = Vec::new();

    for rec in ordered {
        let Some(draft) = drafts.get(rec.id.as_str()) else {
            continue;
        };
        // Until staged LPs carry an explicit canonical lemma / vocab_spec, skip MeaningToSurface
        // items whose extracted readings omit the dictionary-form reading matching the LP slug.
        if !draft.has_slug_reading {
            continue;
        }
        let rec_slug = lp_romaji_slug(&rec.id);
        let Some((prompt_token, hint_cues)) = select_vocab_prompt_and_hints(rec, rec_slug) else {
            continue;
        };

        let mut confusables = Vec::new();
        for (sib_id, rel) in &rec.confusables {
            let same_slug = matches!(
                (rec_slug, lp_romaji_slug(sib_id)),
                (Some(a), Some(b)) if a.eq_ignore_ascii_case(b)
            );
            if sib_id == &rec.id || rel.eq_ignore_ascii_case("homophone") || same_slug {
                continue;
            }
            let Some(sib_draft) = drafts.get(sib_id.as_str()) else {
                continue;
            };
            let sib_surfaces: Vec<String> = sib_draft
                .accepted_surfaces
                .iter()
                .filter(|s| {
                    !draft
                        .normalized_surfaces
                        .contains(&normalize_vocab_surface(s))
                })
                .cloned()
                .collect();
            if sib_surfaces.is_empty() {
                continue;
            }
            if let Ok(sibling_lp_id) = ContractLpId::new(sib_id) {
                confusables.push(VocabConfusable {
                    sibling_lp_id,
                    relation: rel.clone(),
                    accepted_surfaces: sib_surfaces,
                });
            }
        }

        let raw_vid = format!("vocab:{}", rec.id.strip_prefix("lp:").unwrap_or(&rec.id));
        let vocab_item_id = VocabItemId::new(raw_vid)
            .map_err(|err| anyhow!("invalid compiled vocab_item_id for {}: {err}", rec.id))?;
        let lp_id = ContractLpId::new(&rec.id)
            .map_err(|err| anyhow!("invalid compiled vocab lp_id {}: {err}", rec.id))?;

        let spec = VocabItemSpec {
            vocab_item_id,
            lp_id,
            lp_kind: draft.lp_kind,
            fixture_kind: FixtureKind::Production,
            rubric_points_eligible: false,
            band: parse_jlpt_band(&rec.band),
            quiz_kind: VocabQuizKind::MeaningToSurface,
            prompt_token,
            required_register: None,
            accepted_surfaces: draft.accepted_surfaces.clone(),
            canonical_display: draft.canonical_display.clone(),
            canonical_reading: draft.canonical_reading.clone(),
            accepted_readings: draft.accepted_readings.clone(),
            hint_cues,
            confusables,
            is_holdout: false,
            is_root: rec.root,
            is_tail: rec.is_tail,
        };

        if !spec.is_eligible() || spec.has_pre_close_leak() {
            continue;
        }
        if grade_vocab_input(&spec, &spec.canonical_display) != VocabGradeOutcome::Matched {
            bail!(
                "compiled vocab item {} failed canonical surface grade check",
                spec.vocab_item_id
            );
        }
        for reading in &spec.accepted_readings {
            if grade_vocab_input(&spec, reading) != VocabGradeOutcome::Matched {
                bail!(
                    "compiled vocab item {} failed canonical reading grade check",
                    spec.vocab_item_id
                );
            }
        }
        if let Some(ref canonical_reading) = spec.canonical_reading {
            if canonical_reading.trim().is_empty()
                || canonical_reading != canonical_reading.trim()
                || canonical_reading.chars().any(char::is_control)
            {
                bail!(
                    "compiled vocab item {} has invalid canonical_reading {:?}",
                    spec.vocab_item_id,
                    canonical_reading
                );
            }
            if grade_vocab_input(&spec, canonical_reading) != VocabGradeOutcome::Matched {
                bail!(
                    "compiled vocab item {} failed canonical_reading grade check",
                    spec.vocab_item_id
                );
            }
        }
        for conf in &spec.confusables {
            for surf in &conf.accepted_surfaces {
                if !matches!(
                    grade_vocab_input(&spec, surf),
                    VocabGradeOutcome::ConfusableNearMiss { .. }
                ) {
                    bail!(
                        "compiled vocab item {} confusable surface did not classify as near-miss",
                        spec.vocab_item_id
                    );
                }
            }
        }

        compiled.push(spec);
    }

    Ok(compiled)
}

fn load_optional_vocab_u_freq_map(staged_dir: &Path) -> Result<BTreeMap<String, f64>> {
    let Some(vocab_path) = staged_dir
        .parent()
        .map(|parent| parent.join("obligations").join("vocab-v1.json"))
    else {
        return Ok(BTreeMap::new());
    };
    if !vocab_path.is_file() {
        return Ok(BTreeMap::new());
    }
    let (manifest, _) = load_vocab_obligations_file(&vocab_path)
        .with_context(|| format!("failed to load vocab obligations {}", vocab_path.display()))?;
    let mut map = BTreeMap::new();
    for entry in manifest.obligations {
        let val = match entry.u_freq {
            Some(u) if u.is_finite() && u > 0.0 => u.max(0.01),
            _ => match entry.tier {
                VocabTier::Core => 0.57,
                VocabTier::Mid => 0.43,
                VocabTier::Low | VocabTier::Idiom => 0.32,
                VocabTier::UnweightedTail => 0.16,
            },
        };
        map.insert(entry.lp_id, val);
    }
    Ok(map)
}

fn offline_band_tier_u_freq_prior(band: &str, is_tail: bool) -> f64 {
    let base: f64 = match band.trim() {
        "N5" => 0.55,
        "N4" => 0.45,
        "N3" => 0.38,
        "N2" => 0.32,
        "N1" => 0.22,
        _ => 0.35,
    };
    if is_tail {
        base.min(0.22)
    } else {
        base
    }
}

fn record_req_edges<'a>(
    edges: &mut BTreeMap<(&'a str, &'a str), usize>,
    req: BTreeSet<&'a str>,
    dependent_lp: &'a str,
) {
    let k = req.len();
    if k > 0 {
        for prereq_lp in req {
            edges
                .entry((prereq_lp, dependent_lp))
                .and_modify(|prev| *prev = (*prev).min(k))
                .or_insert(k);
        }
    }
}

fn compute_compiled_lp_utilities(
    staged_dir: &Path,
    ordered: &[MergedLpRecord],
    items: &[CompiledPackItem],
    vocab_items: &[VocabItemSpec],
) -> Result<BTreeMap<String, f64>> {
    let vocab_u_freq = load_optional_vocab_u_freq_map(staged_dir)?;

    let mut active_lps: BTreeSet<&str> = BTreeSet::new();
    for item in items {
        active_lps.insert(item.target_lp.as_str());
    }
    for spec in vocab_items {
        active_lps.insert(spec.lp_id.as_str());
    }

    let mut u_freq_by_lp: BTreeMap<&str, f64> = BTreeMap::new();
    for rec in ordered {
        let lid = rec.id.as_str();
        if !active_lps.contains(lid) {
            continue;
        }
        let u = vocab_u_freq
            .get(lid)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| offline_band_tier_u_freq_prior(&rec.band, rec.is_tail));
        u_freq_by_lp.insert(lid, u.max(0.01));
    }

    // Track minimum dependency bundle size `k >= 1` from each prereq/support LP `i`
    // to each dependent LP `j` across all compiled items and DNF branches.
    let mut min_bundle_by_edge: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for item in items {
        let j = item.target_lp.as_str();
        let sup: BTreeSet<&str> = item
            .support_lps
            .iter()
            .map(String::as_str)
            .filter(|&lp| lp != j && active_lps.contains(lp))
            .collect();

        if item.prereq_any_of.is_empty() && item.prereq_lps.is_empty() {
            record_req_edges(&mut min_bundle_by_edge, sup, j);
        } else if item.prereq_any_of.is_empty() {
            let mut req = sup;
            for dep in &item.prereq_lps {
                let dep_str = dep.as_str();
                if dep_str != j && active_lps.contains(dep_str) {
                    req.insert(dep_str);
                }
            }
            record_req_edges(&mut min_bundle_by_edge, req, j);
        } else {
            for branch in &item.prereq_any_of {
                let mut req = sup.clone();
                for dep in branch {
                    let dep_str = dep.as_str();
                    if dep_str != j && active_lps.contains(dep_str) {
                        req.insert(dep_str);
                    }
                }
                record_req_edges(&mut min_bundle_by_edge, req, j);
            }
        }
    }

    let mut dependents_by_lp: BTreeMap<&str, Vec<DependentBundle>> = BTreeMap::new();
    for ((i, j), remaining_in_bundle) in min_bundle_by_edge {
        let dependent_utility = u_freq_by_lp.get(j).copied().unwrap_or(0.35);
        dependents_by_lp
            .entry(i)
            .or_default()
            .push(DependentBundle {
                dependent_lp_id: j.to_owned(),
                dependent_utility,
                remaining_in_bundle,
            });
    }

    let ranking_cfg = RankingConfig::default();
    let mut lp_utilities = BTreeMap::new();
    for (lp_id, u_freq_i) in u_freq_by_lp {
        let dependents = dependents_by_lp.remove(lp_id).unwrap_or_default();
        let unlock = compute_unlock_bonus(
            &ranking_cfg,
            &[ProbedLpInput {
                lp_id: lp_id.to_owned(),
                u_freq: u_freq_i,
                state: None,
                last_review_at: None,
                is_missing_or_rusty_prereq: true,
                dependents,
                wait_age_secs: 0,
                delayed_unaided_correct: 0,
            }],
        );
        let base_utility = (u_freq_i + ranking_cfg.gamma_unlock * unlock).max(0.01);
        if !base_utility.is_finite() || base_utility <= 0.0 {
            bail!("computed non-finite or non-positive base_utility for {lp_id}");
        }
        lp_utilities.insert(lp_id.to_owned(), base_utility);
    }

    Ok(lp_utilities)
}

fn is_redb_path(path: &Path) -> bool {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("redb"))
    {
        return true;
    }
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.to_ascii_lowercase().ends_with(".redb"))
}

fn ensure_safe_pack_output_path(out_path: &Path) -> Result<()> {
    if is_redb_path(out_path) {
        bail!("refusing to create or overwrite .redb path");
    }
    if let Ok(target) = fs::read_link(out_path) {
        if is_redb_path(&target) {
            bail!("refusing to write through symlink targeting .redb path");
        }
    }
    if let Ok(canon) = fs::canonicalize(out_path) {
        if is_redb_path(&canon) {
            bail!("refusing to overwrite canonical .redb target");
        }
    }
    if out_path.is_dir() {
        bail!("--out path must be a file, not a directory");
    }
    Ok(())
}

fn sanitize_single_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch.is_control() || ch == '\n' || ch == '\r' || ch == '\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_owned()
}

struct DuplicateKeyGuard;

impl<'de> DeserializeSeed<'de> for DuplicateKeyGuard {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(DuplicateKeyVisitor)
    }
}

struct DuplicateKeyVisitor;

impl<'de> Visitor<'de> for DuplicateKeyVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_string<E>(self, _: String) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> std::result::Result<(), D::Error>
    where
        D: Deserializer<'de>,
    {
        DuplicateKeyGuard.deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element_seed(DuplicateKeyGuard)?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<(), A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key `{key}`"
                )));
            }
            map.next_value_seed(DuplicateKeyGuard)?;
        }
        Ok(())
    }
}

pub(crate) fn reject_duplicate_json_keys(raw: &str, label: &str) -> Result<()> {
    let mut de = serde_json::Deserializer::from_str(raw);
    DuplicateKeyGuard
        .deserialize(&mut de)
        .map_err(|e| anyhow!("invalid {label}: {}", sanitize_single_line(&e.to_string())))?;
    de.end()
        .map_err(|e| anyhow!("invalid {label}: {}", sanitize_single_line(&e.to_string())))?;
    Ok(())
}

const PROSE_RUBY_SCHEMA: &str = "kotogram-prose-ruby/v1";

#[derive(Debug, Clone, Deserialize)]
struct ProseRubyFile {
    schema: String,
    entries: BTreeMap<String, Vec<RubySegment>>,
    #[serde(default)]
    contextual: BTreeMap<String, ContextualBucket>,
    #[serde(default)]
    provenance: Option<ProseRubyProvenance>,
}

#[derive(Debug, Clone, Deserialize)]
struct ProseRubyProvenance {
    #[serde(default)]
    entry_sources: BTreeMap<String, ProseRubyEntrySource>,
}

#[derive(Debug, Clone, Deserialize)]
struct ProseRubyEntrySource {
    source: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum ContextualBucket {
    List(Vec<ContextualOverrideRaw>),
    Single(ContextualOverrideRaw),
    Group {
        #[serde(default)]
        explanation_sha256: Option<String>,
        #[serde(default)]
        sha256: Option<String>,
        #[serde(default)]
        overrides: Vec<ContextualOverrideRaw>,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct ContextualOverrideRaw {
    #[serde(default)]
    lp_id: Option<String>,
    #[serde(default)]
    field: Option<String>,
    #[serde(default)]
    item_id: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    run_occurrence_idx: Option<usize>,
    #[serde(default)]
    surface_occurrence_idx: Option<usize>,
    #[serde(default)]
    occurrence: Option<usize>,
    #[serde(default)]
    char_span: Option<[usize; 2]>,
    surface: String,
    segments: Vec<RubySegment>,
}

#[derive(Debug, Clone)]
struct ContextualOverride {
    id: usize,
    lp_id: String,
    field: String,
    item_id: Option<String>,
    sha256: String,
    run_occurrence_idx: Option<usize>,
    surface_occurrence_idx: Option<usize>,
    occurrence: Option<usize>,
    char_span: Option<[usize; 2]>,
    surface: String,
    segments: Vec<RubySegment>,
}

#[derive(Debug, Clone)]
struct ProseRubyTable {
    entries: BTreeMap<String, Vec<RubySegment>>,
    contextual: BTreeMap<String, Vec<ContextualOverride>>,
    consumed_contextual: Vec<bool>,
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn verify_kana_readings(segments: &[RubySegment], label: &str) -> Result<()> {
    for seg in segments {
        if let Some(reading) = &seg.reading {
            if reading.is_empty() || !reading.chars().all(is_kana_for_ruby_reading) {
                bail!(
                    "{label}: invalid non-kana ruby reading {:?} on {:?}",
                    reading,
                    seg.text
                );
            }
        }
    }
    Ok(())
}

fn validate_prose_ruby_entry(surface: &str, segments: &[RubySegment], label: &str) -> Result<()> {
    if surface.is_empty() {
        bail!("{label}: empty surface key");
    }
    if segments.is_empty() {
        bail!("{label}: empty segment array for {surface:?}");
    }
    verify_ruby_slice(segments, surface, label)?;
    verify_kana_readings(segments, label)?;
    for seg in segments {
        if seg.reading.is_some() && !seg.text.chars().any(is_kanji_for_ruby) {
            bail!(
                "{label}: non-kanji segment {:?} must omit reading",
                seg.text
            );
        }
    }
    Ok(())
}

fn normalize_contextual_override(
    id: usize,
    bucket_key: &str,
    raw: ContextualOverrideRaw,
    default_field: Option<&str>,
    default_sha256: Option<&str>,
) -> Result<ContextualOverride> {
    let lp_id = raw
        .lp_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(bucket_key)
        .to_owned();
    let field = raw
        .field
        .as_deref()
        .or(default_field)
        .map(str::trim)
        .ok_or_else(|| anyhow!("prose-ruby contextual entry for {lp_id:?} missing `field`"))?;
    if !matches!(field, "explanation" | "hint" | "alt_note") {
        bail!("prose-ruby contextual entry for {lp_id:?} has unsupported field {field:?}");
    }
    let item_id = raw.item_id.filter(|s| !s.trim().is_empty());
    if field == "explanation" && item_id.is_some() {
        bail!(
            "prose-ruby contextual entry for {lp_id:?} (explanation) must not specify item_id ({:?})",
            item_id.as_deref().unwrap_or("")
        );
    }
    let sha256 = raw
        .sha256
        .as_deref()
        .or(default_sha256)
        .map(str::trim)
        .ok_or_else(|| {
            anyhow!("prose-ruby contextual entry for {lp_id:?} ({field}) missing `sha256`")
        })?;
    if !is_valid_sha256_hex(sha256) {
        bail!("prose-ruby contextual entry for {lp_id:?} ({field}) has invalid sha256 {sha256:?}");
    }
    let label = format!("prose-ruby:contextual:{lp_id}:{field}:{}", raw.surface);
    validate_prose_ruby_entry(&raw.surface, &raw.segments, &label)?;
    Ok(ContextualOverride {
        id,
        lp_id,
        field: field.to_owned(),
        item_id,
        sha256: sha256.to_owned(),
        run_occurrence_idx: raw.run_occurrence_idx,
        surface_occurrence_idx: raw.surface_occurrence_idx,
        occurrence: raw.occurrence,
        char_span: raw.char_span,
        surface: raw.surface,
        segments: raw.segments,
    })
}

fn load_optional_prose_ruby_table(
    staged_dir: &Path,
    explicit_path: Option<&Path>,
) -> Result<Option<ProseRubyTable>> {
    let target_path = match explicit_path {
        Some(path) => path.to_path_buf(),
        None => {
            let default_path = staged_dir.join("prose-ruby.json");
            if !default_path.exists() {
                return Ok(None);
            }
            default_path
        }
    };

    let raw_bytes = fs::read(&target_path)
        .with_context(|| format!("failed to read prose-ruby table {}", target_path.display()))?;
    let raw = std::str::from_utf8(&raw_bytes).map_err(|e| {
        anyhow!(
            "prose-ruby table {} is not valid UTF-8: {}",
            target_path.display(),
            sanitize_single_line(&e.to_string())
        )
    })?;
    reject_duplicate_json_keys(raw, "prose-ruby table")?;
    let doc: ProseRubyFile = serde_json::from_str(raw).map_err(|e| {
        anyhow!(
            "failed to parse prose-ruby table {}: {}",
            target_path.display(),
            sanitize_single_line(&e.to_string())
        )
    })?;

    if doc.schema != PROSE_RUBY_SCHEMA {
        bail!(
            "prose-ruby table {} has unsupported schema {:?}, expected {:?}",
            target_path.display(),
            doc.schema,
            PROSE_RUBY_SCHEMA
        );
    }

    for (surface, segs) in &doc.entries {
        validate_prose_ruby_entry(surface, segs, &format!("prose-ruby:entries:{surface}"))?;
    }

    if let Some(prov) = &doc.provenance {
        for (surface, meta) in &prov.entry_sources {
            if meta.source.trim().is_empty() {
                bail!("prose-ruby provenance.entry_sources[{surface:?}] has empty source");
            }
        }
    }

    let mut contextual: BTreeMap<String, Vec<ContextualOverride>> = BTreeMap::new();
    let mut next_override_id = 0usize;
    for (bucket_key, bucket) in doc.contextual {
        match bucket {
            ContextualBucket::List(list) => {
                for item in list {
                    let norm = normalize_contextual_override(
                        next_override_id,
                        &bucket_key,
                        item,
                        None,
                        None,
                    )?;
                    next_override_id += 1;
                    contextual.entry(norm.lp_id.clone()).or_default().push(norm);
                }
            }
            ContextualBucket::Single(item) => {
                let norm =
                    normalize_contextual_override(next_override_id, &bucket_key, item, None, None)?;
                next_override_id += 1;
                contextual.entry(norm.lp_id.clone()).or_default().push(norm);
            }
            ContextualBucket::Group {
                explanation_sha256,
                sha256,
                overrides,
            } => {
                let default_field = if explanation_sha256.is_some() {
                    Some("explanation")
                } else {
                    None
                };
                let default_sha = explanation_sha256.as_deref().or(sha256.as_deref());
                for item in overrides {
                    let norm = normalize_contextual_override(
                        next_override_id,
                        &bucket_key,
                        item,
                        default_field,
                        default_sha,
                    )?;
                    next_override_id += 1;
                    contextual.entry(norm.lp_id.clone()).or_default().push(norm);
                }
            }
        }
    }

    Ok(Some(ProseRubyTable {
        entries: doc.entries,
        contextual,
        consumed_contextual: vec![false; next_override_id],
    }))
}

fn is_jp_prose_char(ch: char) -> bool {
    is_kanji_for_ruby(ch) || is_kana_for_ruby_reading(ch) || matches!(ch, 'ー' | '〜' | '・')
}

fn is_stripped_run_boundary(ch: char) -> bool {
    matches!(ch, '〜' | '・')
}

struct KanjiRunSpan<'a> {
    char_start: usize,
    char_end: usize,
    text: &'a str,
}

impl ProseRubyTable {
    fn verify_all_contextual_consumed(&self) -> Result<()> {
        let mut unconsumed: Vec<&ContextualOverride> = self
            .contextual
            .values()
            .flatten()
            .filter(|ov| !self.consumed_contextual[ov.id])
            .collect();
        if unconsumed.is_empty() {
            return Ok(());
        }
        unconsumed.sort_by(|a, b| {
            (&a.lp_id, &a.field, &a.item_id, &a.surface, a.id)
                .cmp(&(&b.lp_id, &b.field, &b.item_id, &b.surface, b.id))
        });
        let summary: Vec<String> = unconsumed
            .iter()
            .map(|ov| {
                format!(
                    "(lp_id={:?}, field={:?}, item_id={:?}, surface={:?})",
                    ov.lp_id, ov.field, ov.item_id, ov.surface
                )
            })
            .collect();
        bail!(
            "prose-ruby table has {} unconsumed contextual override(s): {}",
            unconsumed.len(),
            summary.join(", ")
        );
    }

    fn resolve(
        &mut self,
        lp_id: &str,
        item_id: Option<&str>,
        field: &str,
        prose: &str,
    ) -> Result<Option<Vec<RubySegment>>> {
        let active_overrides: Vec<&ContextualOverride> = self
            .contextual
            .get(lp_id)
            .map(|list| {
                list.iter()
                    .filter(|ov| {
                        ov.field == field
                            && (ov.item_id.is_none() || ov.item_id.as_deref() == item_id)
                    })
                    .collect()
            })
            .unwrap_or_default();

        let prose_sha = if !active_overrides.is_empty() {
            Some(sha256_hex(prose.as_bytes()))
        } else {
            None
        };
        if let Some(ref actual_sha) = prose_sha {
            for ov in &active_overrides {
                if &ov.sha256 != actual_sha {
                    bail!(
                        "prose-ruby contextual sha256 mismatch for lp_id={lp_id:?} item_id={item_id:?} field={field:?} surface={:?}: expected {:?}, got {:?}",
                        ov.surface,
                        ov.sha256,
                        actual_sha
                    );
                }
            }
        }

        if !prose.chars().any(is_kanji_for_ruby) {
            if let Some(ov) = active_overrides.first() {
                bail!(
                    "prose-ruby contextual override targets non-kanji prose for lp_id={lp_id:?} item_id={item_id:?} field={field:?} surface={:?}",
                    ov.surface
                );
            }
            return Ok(None);
        }

        let label = format!("{lp_id}:{}:{field}", item_id.unwrap_or("-"));
        let (merged, used_overrides) = self.resolve_prose_runs(
            &label,
            lp_id,
            item_id,
            field,
            prose,
            &active_overrides,
            false,
        )?;

        let mut consumed_ids = Vec::with_capacity(active_overrides.len());
        for (idx, used) in used_overrides.iter().enumerate() {
            let ov = active_overrides[idx];
            if !used {
                bail!(
                    "prose-ruby contextual override did not match any span for lp_id={lp_id:?} item_id={item_id:?} field={field:?} surface={:?}",
                    ov.surface
                );
            }
            consumed_ids.push(ov.id);
        }
        for id in consumed_ids {
            self.consumed_contextual[id] = true;
        }

        Ok(merged)
    }

    fn resolve_optional_entries_only(
        &self,
        label: &str,
        prose: &str,
    ) -> Result<Option<Vec<RubySegment>>> {
        if !prose.chars().any(is_kanji_for_ruby) {
            return Ok(None);
        }
        let (merged, _) =
            self.resolve_prose_runs(label, "", None, "near_miss_hint", prose, &[], true)?;
        Ok(merged)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_prose_runs(
        &self,
        label: &str,
        lp_id: &str,
        item_id: Option<&str>,
        field: &str,
        prose: &str,
        active_overrides: &[&ContextualOverride],
        allow_missing_entry: bool,
    ) -> Result<(Option<Vec<RubySegment>>, Vec<bool>)> {
        let mut used_overrides = vec![false; active_overrides.len()];
        let mut out_segments: Vec<RubySegment> = Vec::new();
        let mut run_idx = 0usize;
        let mut run_occ_seen: BTreeMap<&str, usize> = BTreeMap::new();
        let mut sub_occ_seen: BTreeMap<&str, usize> = BTreeMap::new();

        let chars: Vec<(usize, char)> = prose.char_indices().collect();
        let total_chars = chars.len();
        let byte_at = |ci: usize| -> usize {
            if ci < total_chars {
                chars[ci].0
            } else {
                prose.len()
            }
        };

        let mut ci = 0usize;
        let mut plain_start_byte = 0usize;

        while ci < total_chars {
            if !is_jp_prose_char(chars[ci].1) {
                ci += 1;
                continue;
            }
            let run_raw_start = ci;
            while ci < total_chars && is_jp_prose_char(chars[ci].1) {
                ci += 1;
            }
            let mut s0 = run_raw_start;
            while s0 < ci && is_stripped_run_boundary(chars[s0].1) {
                s0 += 1;
            }
            let mut s1 = ci;
            while s1 > s0 && is_stripped_run_boundary(chars[s1 - 1].1) {
                s1 -= 1;
            }
            let core = &prose[byte_at(s0)..byte_at(s1)];
            if core.is_empty() || !core.chars().any(is_kanji_for_ruby) {
                continue;
            }

            let core_start_byte = byte_at(s0);
            if core_start_byte > plain_start_byte {
                out_segments.push(RubySegment {
                    text: prose[plain_start_byte..core_start_byte].to_owned(),
                    reading: None,
                });
            }

            let surf_occ_idx = *run_occ_seen.get(core).unwrap_or(&0);
            run_occ_seen.insert(core, surf_occ_idx + 1);

            let span = KanjiRunSpan {
                char_start: s0,
                char_end: s1,
                text: core,
            };
            let resolved = self.resolve_kanji_run(
                lp_id,
                item_id,
                field,
                &span,
                run_idx,
                surf_occ_idx,
                active_overrides,
                &mut used_overrides,
                &mut sub_occ_seen,
                &mut out_segments,
                allow_missing_entry,
            )?;
            if !resolved {
                return Ok((None, used_overrides));
            }

            run_idx += 1;
            plain_start_byte = byte_at(s1);
        }

        if plain_start_byte < prose.len() {
            out_segments.push(RubySegment {
                text: prose[plain_start_byte..].to_owned(),
                reading: None,
            });
        }

        let merged = merge_ruby_segments(out_segments);
        verify_ruby_slice(&merged, prose, label)?;
        verify_kana_readings(&merged, label)?;
        if !merged.iter().any(|s| s.reading.is_some()) {
            return Ok((None, used_overrides));
        }
        Ok((Some(merged), used_overrides))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_kanji_run<'a>(
        &self,
        lp_id: &str,
        item_id: Option<&str>,
        field: &str,
        span: &KanjiRunSpan<'a>,
        run_idx: usize,
        surf_occ_idx: usize,
        active_overrides: &[&ContextualOverride],
        used_overrides: &mut [bool],
        sub_occ_seen: &mut BTreeMap<&'a str, usize>,
        out: &mut Vec<RubySegment>,
        allow_missing_entry: bool,
    ) -> Result<bool> {
        let whole_matches: Vec<usize> = active_overrides
            .iter()
            .enumerate()
            .filter_map(|(idx, ov)| {
                if used_overrides[idx] || ov.surface != span.text {
                    return None;
                }
                let run_ok = ov.run_occurrence_idx.is_none_or(|r| r == run_idx);
                let surf_ok = ov.surface_occurrence_idx.is_none_or(|s| s == surf_occ_idx);
                let occ_ok = ov.occurrence.is_none_or(|o| o == surf_occ_idx);
                let span_ok = ov
                    .char_span
                    .is_none_or(|[c0, c1]| c0 == span.char_start && c1 == span.char_end);
                if run_ok && surf_ok && occ_ok && span_ok {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        if whole_matches.len() > 1 {
            bail!(
                "ambiguous prose-ruby contextual overrides for lp_id={lp_id:?} item_id={item_id:?} field={field:?} run={:?}",
                span.text
            );
        }
        if let Some(&ov_idx) = whole_matches.first() {
            used_overrides[ov_idx] = true;
            out.extend(active_overrides[ov_idx].segments.iter().cloned());
            return Ok(true);
        }

        let r_chars: Vec<(usize, char)> = span.text.char_indices().collect();
        let n = r_chars.len();
        let byte_at = |ci: usize| -> usize {
            if ci < n {
                r_chars[ci].0
            } else {
                span.text.len()
            }
        };

        let mut cursor = 0usize;
        let mut p = 0usize;
        while p < n {
            if !is_kanji_for_ruby(r_chars[p].1) {
                p += 1;
                continue;
            }
            let mut k_end = p;
            while k_end < n && is_kanji_for_ruby(r_chars[k_end].1) {
                k_end += 1;
            }

            let mut starts = vec![p];
            if p > cursor && matches!(r_chars[p - 1].1, 'お' | 'ご') {
                starts.push(p - 1);
            }

            let mut matched_override: Option<(usize, usize, usize)> = None;
            for &st in &starts {
                for q in (k_end..=n).rev() {
                    let sub = &span.text[byte_at(st)..byte_at(q)];
                    let sub_occ = *sub_occ_seen.get(sub).unwrap_or(&0);
                    for (idx, ov) in active_overrides.iter().enumerate() {
                        if used_overrides[idx] || ov.surface != sub {
                            continue;
                        }
                        if !ov.run_occurrence_idx.is_none_or(|r| r == run_idx) {
                            continue;
                        }
                        let surf_ok = if ov.run_occurrence_idx.is_some() {
                            ov.surface_occurrence_idx.is_none_or(|s| s == surf_occ_idx)
                        } else {
                            ov.surface_occurrence_idx.is_none_or(|s| s == sub_occ)
                        };
                        let occ_ok = ov.occurrence.is_none_or(|o| o == sub_occ);
                        let abs_st = span.char_start + st;
                        let abs_q = span.char_start + q;
                        let span_ok = ov.char_span.is_none_or(|[c0, c1]| {
                            (c0 == abs_st && c1 == abs_q)
                                || (c0 == span.char_start && c1 == span.char_end)
                        });
                        if surf_ok && occ_ok && span_ok {
                            let cand_len = q - st;
                            let take = matched_override
                                .is_none_or(|(_, prev_st, prev_q)| cand_len > prev_q - prev_st);
                            if take {
                                matched_override = Some((idx, st, q));
                            }
                        }
                    }
                    if matched_override.is_some() {
                        break;
                    }
                }
            }

            if let Some((ov_idx, st, q)) = matched_override {
                if st > cursor {
                    out.push(RubySegment {
                        text: span.text[byte_at(cursor)..byte_at(st)].to_owned(),
                        reading: None,
                    });
                }
                let sub = &span.text[byte_at(st)..byte_at(q)];
                *sub_occ_seen.entry(sub).or_insert(0) += 1;
                used_overrides[ov_idx] = true;
                out.extend(active_overrides[ov_idx].segments.iter().cloned());
                cursor = q;
                p = q;
                continue;
            }

            let mut matched_entry: Option<(usize, usize, &Vec<RubySegment>)> = None;
            for &st in &starts {
                for q in (k_end..=n).rev() {
                    let sub = &span.text[byte_at(st)..byte_at(q)];
                    let blocks_unused_override =
                        active_overrides.iter().enumerate().any(|(idx, ov)| {
                            if used_overrides[idx]
                                || !ov.run_occurrence_idx.is_none_or(|r| r == run_idx)
                            {
                                return false;
                            }
                            if let Some([c0, c1]) = ov.char_span {
                                let abs_st = span.char_start + st;
                                let abs_q = span.char_start + q;
                                return c0 >= abs_st
                                    && c1 <= abs_q
                                    && !(c0 == abs_st && c1 == abs_q);
                            }
                            if !(sub.contains(&ov.surface) && ov.surface.chars().count() < q - st) {
                                return false;
                            }
                            let ov_sub_occ = *sub_occ_seen.get(ov.surface.as_str()).unwrap_or(&0);
                            let hits = sub.matches(&ov.surface).count();
                            let surf_ok = if ov.run_occurrence_idx.is_some() {
                                ov.surface_occurrence_idx.is_none_or(|s| s == surf_occ_idx)
                            } else {
                                ov.surface_occurrence_idx
                                    .is_none_or(|s| (ov_sub_occ..ov_sub_occ + hits).contains(&s))
                            };
                            let occ_ok = ov
                                .occurrence
                                .is_none_or(|o| (ov_sub_occ..ov_sub_occ + hits).contains(&o));
                            surf_ok && occ_ok
                        });
                    if blocks_unused_override {
                        continue;
                    }
                    if let Some(segs) = self.entries.get(sub) {
                        let cand_len = q - st;
                        if matched_entry
                            .is_none_or(|(prev_st, prev_q, _)| cand_len > prev_q - prev_st)
                        {
                            matched_entry = Some((st, q, segs));
                        }
                        break;
                    }
                }
            }

            if let Some((st, q, segs)) = matched_entry {
                if st > cursor {
                    out.push(RubySegment {
                        text: span.text[byte_at(cursor)..byte_at(st)].to_owned(),
                        reading: None,
                    });
                }
                let sub = &span.text[byte_at(st)..byte_at(q)];
                *sub_occ_seen.entry(sub).or_insert(0) += 1;
                out.extend(segs.iter().cloned());
                cursor = q;
                p = q;
            } else if allow_missing_entry {
                return Ok(false);
            } else {
                let missing = &span.text[byte_at(p)..byte_at(k_end)];
                bail!(
                    "prose-ruby missing entry for lp_id={lp_id:?} item_id={item_id:?} field={field:?} surface={missing:?} (run={:?})",
                    span.text
                );
            }
        }

        if cursor < n {
            out.push(RubySegment {
                text: span.text[byte_at(cursor)..].to_owned(),
                reading: None,
            });
        }
        Ok(true)
    }
}

#[cfg(test)]
mod pred_boundary_tests {
    use super::*;

    fn slot(
        slot_role: &str,
        text: &str,
        reading: &str,
        span: [usize; 2],
        lps: &[&str],
    ) -> StagedSlot {
        StagedSlot {
            slot: slot_role.to_owned(),
            text: text.to_owned(),
            reading: reading.to_owned(),
            span: Some(span),
            group: None,
            lps: lps.iter().map(|s| (*s).to_owned()).collect(),
            form_lps: Vec::new(),
            parts: Vec::new(),
        }
    }

    #[test]
    fn merge_slots_separates_pred_verb_phrases_and_preserves_bound_suffixes() {
        let slots = vec![
            slot("OBJ.N", "本", "ほん", [0, 1], &["lp:lex.hon.book"]),
            slot("OBJ.P", "を", "を", [1, 2], &["lp:gram.wo.direct-object"]),
            slot("PRED.TE", "読んで", "よんで", [2, 5], &["lp:lex.yomu.read"]),
            slot(
                "PRED.IRU",
                "る",
                "る",
                [5, 6],
                &["lp:gram.te-iru.progressive"],
            ),
        ];
        let merged: Vec<String> = merge_slots(&slots, "本を読んでる。")
            .iter()
            .map(|g| concat_texts(g))
            .collect();
        assert_eq!(merged, vec!["本を", "読んでる"]);

        // Stem + bound verbal suffixes still glue cleanly.
        let stem_te = vec![
            slot("PRED.STEM", "食べ", "たべ", [0, 2], &["lp:lex.taberu.eat"]),
            slot("PRED.TE", "て", "て", [2, 3], &["lp:morph.te-form.ichidan"]),
        ];
        let merged_te: Vec<String> = merge_slots(&stem_te, "食べて。")
            .iter()
            .map(|g| concat_texts(g))
            .collect();
        assert_eq!(merged_te, vec!["食べて"]);

        let aux_pol = vec![
            slot("PRED.TE", "行って", "いって", [0, 3], &["lp:lex.iku.go"]),
            slot("BEN", "くれ", "くれ", [3, 5], &["lp:gram.te-kureru.favour"]),
            slot(
                "PRED.POL",
                "ました",
                "ました",
                [5, 8],
                &["lp:morph.polite-past.mashita"],
            ),
        ];
        let merged_aux: Vec<String> = merge_slots(&aux_pol, "行ってくれました。")
            .iter()
            .map(|g| concat_texts(g))
            .collect();
        assert_eq!(merged_aux, vec!["行って", "くれました"]);

        // A content PRED.* slot never glues onto a preceding particle even if role is PRED.POL.
        let pred_after_particle = vec![
            slot("OBJ.N", "本", "ほん", [0, 1], &["lp:lex.hon.book"]),
            slot("OBJ.P", "を", "を", [1, 2], &["lp:gram.wo.direct-object"]),
            slot(
                "PRED.POL",
                "読みます",
                "よみます",
                [2, 6],
                &["lp:lex.yomu.read"],
            ),
        ];
        let merged_part: Vec<String> = merge_slots(&pred_after_particle, "本を読みます。")
            .iter()
            .map(|g| concat_texts(g))
            .collect();
        assert_eq!(merged_part, vec!["本を", "読みます"]);
    }

    #[test]
    fn answer_glosses_keeps_particle_and_noun_separate_from_pred_te_verb() {
        let mut lp_gloss_map = BTreeMap::new();
        lp_gloss_map.insert("lp:lex.hon.book".to_owned(), "Book".to_owned());
        lp_gloss_map.insert(
            "lp:gram.wo.direct-object".to_owned(),
            "Marking the thing acted on".to_owned(),
        );
        lp_gloss_map.insert("lp:lex.yomu.read".to_owned(), "Read".to_owned());
        lp_gloss_map.insert(
            "lp:morph.te-form.godan-nu-bu-mu".to_owned(),
            "The んだ sound change".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:gram.te-iru.progressive".to_owned(),
            "In the middle of doing something".to_owned(),
        );
        lp_gloss_map.insert("lp:lex.nani.what".to_owned(), "What".to_owned());
        lp_gloss_map.insert("lp:lex.suru.do".to_owned(), "Do".to_owned());

        let sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/particle-pred-te",
            "role": "probe",
            "japanese": "本を読んでいます。",
            "reading": "ほんをよんでいます。",
            "prompt_en": "I am reading a book.",
            "register": { "politeness": "polite", "policy": "open" },
            "slots": [
                { "slot": "OBJ.N", "text": "本", "reading": "ほん", "span": [0, 1], "lps": ["lp:lex.hon.book"] },
                { "slot": "OBJ.P", "text": "を", "reading": "を", "span": [1, 2], "lps": ["lp:gram.wo.direct-object"] },
                { "slot": "PRED.TE", "text": "読んで", "reading": "よんで", "span": [2, 5], "lps": ["lp:lex.yomu.read", "lp:morph.te-form.godan-nu-bu-mu"] },
                { "slot": "PRED.IRU", "text": "います", "reading": "います", "span": [5, 8], "lps": ["lp:gram.te-iru.progressive"] }
            ]
        }))
        .expect("staged sentence");

        let glosses = build_answer_glosses(&sent, &lp_gloss_map);
        let surfaces: Vec<&str> = glosses.iter().map(|g| g.surface.as_str()).collect();
        assert_eq!(surfaces, vec!["本", "を", "読んでいます", "。"]);
        assert_eq!(glosses[1].gloss.as_deref(), Some("Marking the thing acted on"));
        assert!(glosses[1].form_glosses.is_empty());
        assert_eq!(glosses[2].gloss.as_deref(), Some("Read"));
        assert_eq!(
            glosses[2].reading.as_deref(),
            Some("よんでいます")
        );
        assert_eq!(
            glosses[2].form_glosses,
            vec![
                "The んだ sound change".to_owned(),
                "In the middle of doing something".to_owned()
            ]
        );

        // Noun slot (`何`) before `PRED.TE` (`して`) + `PRED.IRU` (`る`) must also stay separate.
        let nani_sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/noun-pred-te",
            "role": "probe",
            "japanese": "何してる？",
            "reading": "なにしてる？",
            "prompt_en": "What are you doing?",
            "register": { "politeness": "plain", "policy": "open" },
            "slots": [
                { "slot": "OBJ", "text": "何", "reading": "なに", "span": [0, 1], "lps": ["lp:lex.nani.what"] },
                { "slot": "PRED.TE", "text": "して", "reading": "して", "span": [1, 3], "lps": ["lp:lex.suru.do"] },
                { "slot": "PRED.IRU", "text": "る", "reading": "る", "span": [3, 4], "lps": ["lp:gram.te-iru.progressive"] }
            ]
        }))
        .expect("staged sentence");
        let nani_glosses = build_answer_glosses(&nani_sent, &lp_gloss_map);
        let nani_surfaces: Vec<&str> = nani_glosses.iter().map(|g| g.surface.as_str()).collect();
        assert_eq!(nani_surfaces, vec!["何", "してる", "？"]);
        assert_eq!(nani_glosses[0].gloss.as_deref(), Some("What"));
        assert_eq!(nani_glosses[1].gloss.as_deref(), Some("Do"));
    }

    #[test]
    fn answer_glosses_preserves_stem_and_conditional_suffix_merges() {
        let mut lp_gloss_map = BTreeMap::new();
        lp_gloss_map.insert("lp:lex.nomu.drink".to_owned(), "Drink".to_owned());
        lp_gloss_map.insert("lp:morph.polite-nonpast.godan".to_owned(), "Polite non-past".to_owned());
        lp_gloss_map.insert("lp:lex.taberu.eat".to_owned(), "Eat".to_owned());
        lp_gloss_map.insert("lp:morph.plain-past.ichidan".to_owned(), "Plain past".to_owned());
        lp_gloss_map.insert("lp:morph.te-form.ichidan".to_owned(), "Te-form".to_owned());
        lp_gloss_map.insert("lp:lex.miru.watch".to_owned(), "Watch".to_owned());
        lp_gloss_map.insert("lp:gram.te-iru.progressive".to_owned(), "Progressive".to_owned());
        lp_gloss_map.insert("lp:gram.te-mo.even-if".to_owned(), "Even if".to_owned());
        lp_gloss_map.insert("lp:lex.ame.rain".to_owned(), "Rain".to_owned());
        lp_gloss_map.insert("lp:gram.de-wa-nai.copula-negative".to_owned(), "Negative copula".to_owned());

        let stem_pol: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/stem-pol",
            "role": "probe",
            "japanese": "飲みます。",
            "reading": "のみます。",
            "prompt_en": "Drink.",
            "register": { "politeness": "polite", "policy": "open" },
            "slots": [
                { "slot": "PRED.STEM", "text": "飲み", "reading": "のみ", "span": [0, 2], "lps": ["lp:lex.nomu.drink"] },
                { "slot": "PRED.POL", "text": "ます", "reading": "ます", "span": [2, 4], "lps": ["lp:morph.polite-nonpast.godan"] }
            ]
        }))
        .expect("stem_pol");
        let pol_glosses = build_answer_glosses(&stem_pol, &lp_gloss_map);
        assert_eq!(
            pol_glosses.iter().map(|g| g.surface.as_str()).collect::<Vec<_>>(),
            vec!["飲みます", "。"]
        );
        assert_eq!(pol_glosses[0].gloss.as_deref(), Some("Drink"));
        assert_eq!(pol_glosses[0].form_glosses, vec!["Polite non-past".to_owned()]);

        let stem_past: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/stem-past",
            "role": "probe",
            "japanese": "食べた。",
            "reading": "たべた。",
            "prompt_en": "Ate.",
            "register": { "politeness": "plain", "policy": "open" },
            "slots": [
                { "slot": "PRED.STEM", "text": "食べ", "reading": "たべ", "span": [0, 2], "lps": ["lp:lex.taberu.eat"] },
                { "slot": "PRED.PAST", "text": "た", "reading": "た", "span": [2, 3], "lps": ["lp:morph.plain-past.ichidan"] }
            ]
        }))
        .expect("stem_past");
        let past_glosses = build_answer_glosses(&stem_past, &lp_gloss_map);
        assert_eq!(
            past_glosses.iter().map(|g| g.surface.as_str()).collect::<Vec<_>>(),
            vec!["食べた", "。"]
        );

        let stem_te: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/stem-te",
            "role": "probe",
            "japanese": "食べて。",
            "reading": "たべて。",
            "prompt_en": "Eat.",
            "register": { "politeness": "plain", "policy": "open" },
            "slots": [
                { "slot": "PRED.STEM", "text": "食べ", "reading": "たべ", "span": [0, 2], "lps": ["lp:lex.taberu.eat"] },
                { "slot": "PRED.TE", "text": "て", "reading": "て", "span": [2, 3], "lps": ["lp:morph.te-form.ichidan"] }
            ]
        }))
        .expect("stem_te");
        let te_glosses = build_answer_glosses(&stem_te, &lp_gloss_map);
        assert_eq!(
            te_glosses.iter().map(|g| g.surface.as_str()).collect::<Vec<_>>(),
            vec!["食べて", "。"]
        );

        let cond_chain: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/cond-chain",
            "role": "probe",
            "japanese": "見ていても",
            "reading": "みていても",
            "prompt_en": "Even if watching",
            "register": { "politeness": "plain", "policy": "open" },
            "slots": [
                { "slot": "COND.STEM", "text": "見て", "reading": "みて", "span": [0, 2], "lps": ["lp:lex.miru.watch", "lp:morph.te-form.ichidan"] },
                { "slot": "COND.IRU", "text": "いて", "reading": "いて", "span": [2, 4], "lps": ["lp:gram.te-iru.progressive"] },
                { "slot": "COND.MO", "text": "も", "reading": "も", "span": [4, 5], "lps": ["lp:gram.te-mo.even-if"] }
            ]
        }))
        .expect("cond_chain");
        let cond_glosses = build_answer_glosses(&cond_chain, &lp_gloss_map);
        assert_eq!(
            cond_glosses.iter().map(|g| g.surface.as_str()).collect::<Vec<_>>(),
            vec!["見ていても"]
        );
        assert_eq!(cond_glosses[0].gloss.as_deref(), Some("Watch"));
        assert_eq!(
            cond_glosses[0].form_glosses,
            vec!["Te-form".to_owned(), "Progressive".to_owned(), "Even if".to_owned()]
        );

        let cond_cop: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/cond-cop",
            "role": "probe",
            "japanese": "雨じゃ",
            "reading": "あめじゃ",
            "prompt_en": "If not rain",
            "register": { "politeness": "plain", "policy": "open" },
            "slots": [
                { "slot": "COND.STEM", "text": "雨", "reading": "あめ", "span": [0, 1], "lps": ["lp:lex.ame.rain"] },
                { "slot": "COND.COP", "text": "じゃ", "reading": "じゃ", "span": [1, 3], "lps": ["lp:gram.de-wa-nai.copula-negative"] }
            ]
        }))
        .expect("cond_cop");
        let cop_glosses = build_answer_glosses(&cond_cop, &lp_gloss_map);
        assert_eq!(
            cop_glosses.iter().map(|g| g.surface.as_str()).collect::<Vec<_>>(),
            vec!["雨じゃ"]
        );
    }

    #[test]
    fn b9_form_glosses_normalization_and_unambig_backfill() {
        let mut lp_gloss_map = BTreeMap::new();
        lp_gloss_map.insert("lp:lex.asobu.play".to_owned(), "Play".to_owned());
        lp_gloss_map.insert(
            "lp:lex.denwa-suru.phone-someone".to_owned(),
            "To call someone".to_owned(),
        );
        lp_gloss_map.insert("lp:lex.kuru.come".to_owned(), "Come".to_owned());
        lp_gloss_map.insert("lp:lex.suru.do".to_owned(), "Do".to_owned());
        lp_gloss_map.insert("lp:lex.futari.two-people".to_owned(), "Two people".to_owned());
        lp_gloss_map.insert(
            "lp:gram.desu.polite-copula".to_owned(),
            "Polite copula".to_owned(),
        );
        lp_gloss_map.insert("lp:gram.ga.subject".to_owned(), "Subject marker".to_owned());
        lp_gloss_map.insert("lp:gram.ga.but".to_owned(), "But, and yet".to_owned());
        lp_gloss_map.insert(
            "lp:morph.plain-past.godan-nu-bu-mu".to_owned(),
            "The んだ sound change".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:morph.te-form.godan-nu-bu-mu".to_owned(),
            "Verbs where て turns into で".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:morph.irreg-suru.renyou".to_owned(),
            "し, the form of する that goes before ます".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:morph.irreg-kuru.core".to_owned(),
            "\"Come\" in its plain form, 来る, is also used...".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:morph.irreg-suru.core".to_owned(),
            "\"Do\" in its plain form, する, is also used...".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:morph.polite-nonpast.godan".to_owned(),
            "Changing u to i before ます".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:morph.polite-nonpast.ichidan".to_owned(),
            "Dropping る before ます".to_owned(),
        );
        lp_gloss_map.insert(
            "lp:gram.te-iru.progressive".to_owned(),
            "Ongoing".to_owned(),
        );

        let te_sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/b9-te",
            "role": "probe",
            "japanese": "遊んでいます。",
            "reading": "あそんでいます。",
            "prompt_en": "Playing.",
            "register": { "politeness": "polite", "policy": "open" },
            "slots": [
                {
                    "slot": "PRED.TE",
                    "text": "遊んで",
                    "reading": "あそんで",
                    "span": [0, 3],
                    "lps": ["lp:lex.asobu.play"],
                    "form_lps": ["lp:morph.plain-past.godan-nu-bu-mu"]
                },
                {
                    "slot": "PRED.IRU",
                    "text": "います",
                    "reading": "います",
                    "span": [3, 6],
                    "lps": ["lp:gram.te-iru.progressive"],
                    "form_lps": ["lp:morph.polite-nonpast.ichidan"]
                }
            ]
        }))
        .unwrap();
        let te_glosses = build_answer_glosses(&te_sent, &lp_gloss_map);
        assert_eq!(te_glosses[0].surface, "遊んでいます");
        assert!(!te_glosses[0]
            .form_glosses
            .iter()
            .any(|g| g.contains("んだ sound change")));
        assert!(te_glosses[0]
            .form_glosses
            .contains(&"Verbs where て turns into で".to_owned()));

        let suru_sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/b9-suru-masu",
            "role": "probe",
            "japanese": "電話します。",
            "reading": "でんわします。",
            "prompt_en": "I will call.",
            "register": { "politeness": "polite", "policy": "open" },
            "slots": [
                {
                    "slot": "PRED.STEM",
                    "text": "電話し",
                    "reading": "でんわし",
                    "span": [0, 3],
                    "lps": ["lp:lex.denwa-suru.phone-someone"],
                    "form_lps": ["lp:morph.irreg-suru.renyou"]
                },
                {
                    "slot": "PRED.MASU",
                    "text": "ます",
                    "reading": "ます",
                    "span": [3, 5],
                    "lps": [],
                    "form_lps": ["lp:morph.polite-nonpast.godan"]
                }
            ]
        }))
        .unwrap();
        let suru_glosses = build_answer_glosses(&suru_sent, &lp_gloss_map);
        assert_eq!(suru_glosses[0].surface, "電話します");
        assert_eq!(suru_glosses[0].gloss.as_deref(), Some("To call someone"));
        assert_eq!(
            suru_glosses[0].form_glosses,
            vec!["し, the form of する that goes before ます".to_owned()]
        );

        let kuru_core: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/b9-kuru-core",
            "role": "probe",
            "japanese": "来る。",
            "reading": "くる。",
            "prompt_en": "Come.",
            "register": { "politeness": "plain", "policy": "open" },
            "slots": [
                {
                    "slot": "PRED",
                    "text": "来る",
                    "reading": "くる",
                    "span": [0, 2],
                    "lps": ["lp:morph.irreg-kuru.core"]
                }
            ]
        }))
        .unwrap();
        let kuru_glosses = build_answer_glosses(&kuru_core, &lp_gloss_map);
        assert_eq!(kuru_glosses[0].gloss.as_deref(), Some("Come"));
        assert!(kuru_glosses[0].form_glosses.is_empty());

        let ga_sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:test/b9-ga-but",
            "role": "probe",
            "japanese": "二人ですが、",
            "reading": "ふたりですが、",
            "prompt_en": "There are two of us, but...",
            "register": { "politeness": "polite", "policy": "open" },
            "slots": [
                { "slot": "N", "text": "二人", "reading": "ふたり", "span": [0, 2], "lps": ["lp:lex.futari.two-people"] },
                { "slot": "COP", "text": "です", "reading": "です", "span": [2, 4], "lps": ["lp:gram.desu.polite-copula"] },
                { "slot": "P", "text": "が", "reading": "が", "span": [4, 5], "lps": ["lp:gram.ga.subject"] }
            ]
        }))
        .unwrap();
        let ga_glosses = build_answer_glosses(&ga_sent, &lp_gloss_map);
        assert_eq!(ga_glosses[2].surface, "が");
        assert_eq!(ga_glosses[2].gloss.as_deref(), Some("But, and yet"));

        let mut items: Vec<CompiledPackItem> = serde_json::from_value(serde_json::json!([
            {
                "id": "st:test/src",
                "target_lp": "lp:lex.sensei.teacher",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Teacher.",
                "support": [],
                "hint": "h",
                "answer": "先生。",
                "answer_glosses": [{ "surface": "先生", "reading": "せんせい", "gloss": "Teacher" }, { "surface": "。" }],
                "lattice": { "lattice_id": "l1", "is_symbolic_fixture": false, "register_policy": { "kind": "any" }, "terminal_punctuation": "。", "slots": [], "ordering": [], "lp_bindings": [] }
            },
            {
                "id": "st:test/dst",
                "target_lp": "lp:gram.wa.topic",
                "role": "probe",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Teacher.",
                "support": [],
                "hint": "h",
                "answer": "先生は。",
                "answer_glosses": [{ "surface": "先生", "reading": "せんせい" }, { "surface": "は" }, { "surface": "。" }],
                "lattice": { "lattice_id": "l2", "is_symbolic_fixture": false, "register_policy": { "kind": "any" }, "terminal_punctuation": "。", "slots": [], "ordering": [], "lp_bindings": [] }
            }
        ]))
        .unwrap();
        fill_unambiguous_blank_answer_glosses(&mut items);
        assert_eq!(items[1].answer_glosses[0].gloss.as_deref(), Some("Teacher"));
        assert_eq!(items[1].answer_glosses[1].gloss, None);
    }

    #[test]
    fn full_credit_alt_wins_over_preceding_meaning_only_alt() {
        let lp: StagedLp = serde_json::from_value(serde_json::json!({
            "id": "lp:gram.wa.topic",
            "sentences": []
        }))
        .expect("staged lp");
        let sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:nb1.priority/intro",
            "role": "intro",
            "japanese": "水は冷たいです。",
            "reading": "みずはつめたいです。",
            "prompt_en": "Water is cold.",
            "register": { "politeness": "polite", "policy": "preferred_allow_alternate" },
            "slots": [
                { "slot": "SUBJ.N", "text": "水", "reading": "みず", "lps": ["lp:lex.mizu.water"] },
                { "slot": "SUBJ.P", "text": "は", "reading": "は", "lps": ["lp:gram.wa.topic"] },
                { "slot": "PRED", "text": "冷たいです", "reading": "つめたいです", "lps": ["lp:lex.tsumetai.cold"] }
            ],
            "valid_alternatives": [
                {
                    "japanese": "冷たいです。",
                    "reading": "つめたいです。",
                    "register": { "politeness": "polite" },
                    "verdict": "meaning_ok_no_target_credit",
                    "slots": [
                        { "slot": "PRED", "text": "冷たいです", "reading": "つめたいです", "lps": ["lp:lex.tsumetai.cold"] }
                    ]
                },
                {
                    "japanese": "冷たいです。",
                    "reading": "つめたいです。",
                    "register": { "politeness": "polite" },
                    "verdict": "full_credit",
                    "slots": [
                        { "slot": "PRED", "text": "冷たいです", "reading": "つめたいです", "lps": ["lp:lex.tsumetai.cold"] }
                    ]
                }
            ]
        }))
        .expect("staged sentence");

        let built = build_lattice("lp:gram.wa.topic", &lp, &sent, &[]).expect("build_lattice");
        assert_eq!(built.sentence_alternatives.len(), 1);
        assert!(
            !built.sentence_alternatives[0].is_alternate_only,
            "full_credit must win over preceding meaning_ok_no_target_credit on shared surface"
        );
        assert_eq!(
            built.verified_full_credit_alts,
            vec![("冷たいです。".to_owned(), "つめたいです。".to_owned())]
        );
    }

    #[test]
    fn multi_slot_credit_meaning_only_alt_avoids_branch_conflict_and_target_credit() {
        let lp: StagedLp = serde_json::from_value(serde_json::json!({
            "id": "lp:gram.datta.plain-copula-past",
            "sentences": []
        }))
        .expect("staged lp");
        let sent: StagedSentence = serde_json::from_value(serde_json::json!({
            "id": "st:gram.datta.plain-copula-past/delayed_1",
            "role": "delayed_1",
            "japanese": "弟の本だった。",
            "reading": "おとうとのほんだった",
            "prompt_en": "It was my little brother's book.",
            "register": {
                "politeness": "plain",
                "formality": "casual",
                "channel": "spoken",
                "honorific": "none",
                "policy": "required"
            },
            "evidence": {
                "target_slots": ["COP"],
                "host_slots": ["N"]
            },
            "slots": [
                { "slot": "OWNER.N", "text": "弟", "reading": "おとうと", "span": [0, 1], "lps": ["lp:lex.otouto.my-little-brother"] },
                { "slot": "OWNER.P", "text": "の", "reading": "の", "span": [1, 2], "lps": ["lp:gram.no.noun-link"] },
                { "slot": "N", "text": "本", "reading": "ほん", "span": [2, 3], "lps": ["lp:lex.hon.book"] },
                { "slot": "COP", "text": "だった", "reading": "だった", "span": [3, 6], "lps": ["lp:gram.datta.plain-copula-past"] }
            ],
            "valid_alternatives": [
                {
                    "japanese": "弟の本だったよ。",
                    "reading": "おとうとのほんだったよ",
                    "register": { "politeness": "plain", "formality": "casual", "channel": "spoken", "honorific": "none" },
                    "verdict": "full_credit",
                    "slots": [
                        { "slot": "OWNER.N", "text": "弟", "reading": "おとうと", "span": [0, 1], "lps": ["lp:lex.otouto.my-little-brother"] },
                        { "slot": "OWNER.P", "text": "の", "reading": "の", "span": [1, 2], "lps": ["lp:gram.no.noun-link"] },
                        { "slot": "N", "text": "本", "reading": "ほん", "span": [2, 3], "lps": ["lp:lex.hon.book"] },
                        { "slot": "COP", "text": "だった", "reading": "だった", "span": [3, 6], "lps": ["lp:gram.datta.plain-copula-past"] },
                        { "slot": "SFP", "text": "よ", "reading": "よ", "span": [6, 7], "lps": [] }
                    ]
                },
                {
                    "japanese": "弟の本だよ。",
                    "reading": "おとうとのほんだよ",
                    "register": { "politeness": "plain", "formality": "casual", "channel": "spoken", "honorific": "none" },
                    "verdict": "meaning_ok_no_target_credit",
                    "slots": [
                        { "slot": "OWNER.N", "text": "弟", "reading": "おとうと", "span": [0, 1], "lps": ["lp:lex.otouto.my-little-brother"] },
                        { "slot": "OWNER.P", "text": "の", "reading": "の", "span": [1, 2], "lps": ["lp:gram.no.noun-link"] },
                        { "slot": "N", "text": "本", "reading": "ほん", "span": [2, 3], "lps": ["lp:lex.hon.book"] },
                        { "slot": "COP", "text": "だ", "reading": "だ", "span": [3, 4], "lps": ["lp:gram.da.plain-copula"] },
                        { "slot": "SFP", "text": "よ", "reading": "よ", "span": [4, 5], "lps": [] }
                    ]
                },
                {
                    "japanese": "兄の本だった。",
                    "reading": "あにのほんだった",
                    "register": { "politeness": "plain", "formality": "casual", "channel": "spoken", "honorific": "none" },
                    "verdict": "meaning_ok_no_target_credit",
                    "slots": [
                        { "slot": "OWNER.N", "text": "兄", "reading": "あに", "span": [0, 1], "lps": ["lp:lex.ani.my-older-brother"] },
                        { "slot": "OWNER.P", "text": "の", "reading": "の", "span": [1, 2], "lps": ["lp:gram.no.noun-link"] },
                        { "slot": "N", "text": "本", "reading": "ほん", "span": [2, 3], "lps": ["lp:lex.hon.book"] },
                        { "slot": "COP", "text": "だった", "reading": "だった", "span": [3, 6], "lps": ["lp:gram.datta.plain-copula-past"] }
                    ]
                }
            ]
        }))
        .expect("staged sentence");

        let built =
            build_lattice("lp:gram.datta.plain-copula-past", &lp, &sent, &[]).expect("build");
        assert!(
            built.lattice.slots.iter().all(|slot| slot
                .realizations
                .iter()
                .all(|real| real.branch_constraints.get("target_credit").map(String::as_str) != Some("no"))),
            "slot realizations must never emit target_credit=no"
        );
        assert_eq!(built.sentence_alternatives.len(), 2);
        assert!(built
            .sentence_alternatives
            .iter()
            .all(|alt| alt.is_alternate_only && alt.probed_lps.is_empty()));

        let target = LpId::from("lp:gram.datta.plain-copula-past");
        for input in ["弟の本だよ。", "おとうとのほんだよ", "兄の本だった。", "あにのほんだった"] {
            let mut session = GradeSession::with_side_tables(
                built.lattice.clone(),
                built.slot_host_partials.clone(),
                built.sentence_alternatives.clone(),
            )
            .expect("session");
            let turn = session.submit(input);
            assert!(
                !matches!(turn.outcome, kg_grade::TurnOutcome::RejectedBranchConflict { .. }),
                "{input} hit REJECT_BRANCH_CONFLICT: {:?}",
                turn.outcome
            );
            assert_eq!(turn.status, kg_grade::SessionStatus::Completed, "{input}");
            assert!(
                matches!(
                    turn.outcome,
                    kg_grade::TurnOutcome::Filled {
                        completed_sentence: true,
                        is_alternate_meaning: true,
                        ..
                    }
                ),
                "{input}: {:?}",
                turn.outcome
            );
            assert_ne!(
                turn.cumulative_evidence.get(&target),
                Some(&kg_grade::EvidenceKind::UnaidedCorrect),
                "{input} must not grant target credit"
            );
        }

        for canon in ["弟の本だった。", "おとうとのほんだった", "弟の本だったよ。"] {
            let mut session = GradeSession::with_side_tables(
                built.lattice.clone(),
                built.slot_host_partials.clone(),
                built.sentence_alternatives.clone(),
            )
            .expect("session");
            let turn = session.submit(canon);
            assert_eq!(turn.status, kg_grade::SessionStatus::Completed, "{canon}");
            assert_eq!(
                turn.cumulative_evidence.get(&target),
                Some(&kg_grade::EvidenceKind::UnaidedCorrect),
                "{canon} must earn target credit"
            );
        }
    }
}

#[cfg(test)]
mod uniform_edition_tests {
    use super::*;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("resolve workspace root")
    }

    struct SyntheticPackSpec<'a> {
        pack_name: &'a str,
        edition: &'a str,
        rubric_eligible: bool,
        staging_status: &'a str,
        lp_status: &'a str,
        lp_id: &'a str,
        sent_id: &'a str,
    }

    fn write_synthetic_pack(staged_dir: &Path, spec: SyntheticPackSpec<'_>) {
        let dir = staged_dir.join(spec.pack_name);
        fs::create_dir_all(&dir).expect("create synthetic pack dir");
        let doc = serde_json::json!({
            "schema": "kotogram-staged-content/v1",
            "batch": spec.pack_name,
            "edition": spec.edition,
            "rubric_eligible": spec.rubric_eligible,
            "staging_status": spec.staging_status,
            "learning_points": [{
                "id": spec.lp_id,
                "band": "N5",
                "root": true,
                "status": spec.lp_status,
                "explanation": "SYNTH_EXPLANATION",
                "production_contrast": "SYNTH_CONTRAST",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": format!("{}/intro", spec.sent_id),
                        "role": "intro",
                        "japanese": "ぱぴぽ。",
                        "reading": "ぱぴぽ。",
                        "prompt_en": "SYNTH_PROMPT_INTRO",
                        "idiomatic": "SYNTH_IDIOM_INTRO",
                        "literal": "SYNTH_LIT_INTRO",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "plain",
                            "policy": "open"
                        },
                        "evidence": {
                            "optional_slots": [],
                            "target_slots": ["SUBJ"],
                            "host_slots": []
                        },
                        "slots": [
                            {
                                "slot": "SUBJ",
                                "text": "ぱぴぽ",
                                "reading": "ぱぴぽ",
                                "span": [0, 3],
                                "lps": [spec.lp_id],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    },
                    {
                        "id": format!("{}/probe", spec.sent_id),
                        "role": "probe",
                        "japanese": "まみむ。",
                        "reading": "まみむ。",
                        "prompt_en": "SYNTH_PROMPT_PROBE",
                        "idiomatic": "SYNTH_IDIOM_PROBE",
                        "literal": "SYNTH_LIT_PROBE",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "plain",
                            "policy": "open"
                        },
                        "evidence": {
                            "optional_slots": [],
                            "target_slots": ["SUBJ"],
                            "host_slots": []
                        },
                        "slots": [
                            {
                                "slot": "SUBJ",
                                "text": "まみむ",
                                "reading": "まみむ",
                                "span": [0, 3],
                                "lps": [spec.lp_id],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            }]
        });
        fs::write(
            dir.join("content.json"),
            serde_json::to_vec_pretty(&doc).expect("serialize synthetic pack"),
        )
        .expect("write synthetic content.json");
    }

    #[test]
    fn uniform_edition_rejects_mixed_v1_0_0_and_unratified_packs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_pack(
            tmp.path(),
            SyntheticPackSpec {
                pack_name: "bridge-b",
                edition: "v1.0.0",
                rubric_eligible: true,
                staging_status: "ratified",
                lp_status: "approved",
                lp_id: "lp:gram.synth.v100_bridge",
                sent_id: "st:synth.v100_bridge",
            },
        );
        write_synthetic_pack(
            tmp.path(),
            SyntheticPackSpec {
                pack_name: "batch-v110",
                edition: "v1.1.0",
                rubric_eligible: true,
                staging_status: "ratified",
                lp_status: "approved",
                lp_id: "lp:gram.synth.v110",
                sent_id: "st:synth.v110",
            },
        );

        for edition_opt in [None, Some("v1.1.0".to_owned())] {
            let err = compile_staged_dir(
                tmp.path(),
                &BuildPackOptions {
                    allow_unratified: false,
                    edition_id: edition_opt,
                    prose_ruby_path: None,
                },
            )
            .expect_err("after D39 retirement, mixing v1.0.0 bridge-b with v1.1.0 must fail closed");
            assert!(
                err.to_string().contains("disagree on edition identifier"),
                "{err:#}"
            );
        }

        let tmp_unrat = tempfile::tempdir().expect("tempdir");
        write_synthetic_pack(
            tmp_unrat.path(),
            SyntheticPackSpec {
                pack_name: "batch-v110",
                edition: "v1.1.0",
                rubric_eligible: true,
                staging_status: "ratified",
                lp_status: "approved",
                lp_id: "lp:gram.synth.v110",
                sent_id: "st:synth.v110",
            },
        );
        write_synthetic_pack(
            tmp_unrat.path(),
            SyntheticPackSpec {
                pack_name: "draft-pack",
                edition: "unratified",
                rubric_eligible: false,
                staging_status: "draft",
                lp_status: "draft",
                lp_id: "lp:gram.synth.draft",
                sent_id: "st:synth.draft",
            },
        );
        let err_unrat = compile_staged_dir(tmp_unrat.path(), &BuildPackOptions::default())
            .expect_err("unratified mixing without --allow-unratified must fail closed");
        assert!(err_unrat.to_string().contains("--allow-unratified"), "{err_unrat:#}");
    }

    #[test]
    fn live_data_staged_compiles_uniform_v1_1_0_across_86_packs() {
        let root = repo_root();
        assert_eq!(
            sha256_hex(&fs::read(root.join("data/staged/bridge-b/content.json")).unwrap()),
            "bcfb46394304a45c93186657449bd8e970d1db85a968df6862497b25f72fab37"
        );
        assert_eq!(
            sha256_hex(&fs::read(root.join("data/staged/bridge-b/lp-graph.json")).unwrap()),
            "8cbd8ac7f232231cd32077e9676f86769efaf254e5d0cdfd8b0dc2ba901e8ad9"
        );
        let artifact = compile_staged_dir(
            &root.join("data/staged"),
            &BuildPackOptions {
                allow_unratified: false,
                edition_id: Some("v1.1.0".to_owned()),
                prose_ruby_path: None,
            },
        )
        .expect("compile live uniform v1.1.0 93-pack data/staged");
        assert_eq!(artifact.summary.edition_id, "v1.1.0");
        assert!(artifact.summary.rubric_eligible);
        assert_eq!(artifact.summary.pack_count, 93);
        assert_eq!(artifact.summary.unique_lp_count, 2876);
        assert_eq!(artifact.summary.item_count, 11573);
        assert_eq!(
            artifact.summary.pack_sha256,
            "9ad12ba9a2f2781edfd062c1b7af5445f46b24457a37d949f300073c74778aef"
        );

        let items = &artifact.pack.items;
        assert_eq!(
            items
                .iter()
                .flat_map(|it| it.answer_glosses.iter())
                .filter(|p| {
                    p.form_glosses.iter().any(|g| g.contains("んだ sound change"))
                        && (p.surface.contains("んで")
                            || p.surface.ends_with('て')
                            || p.surface.ends_with('で'))
                })
                .count(),
            0,
            "B9: no て/で-form should emit んだ sound change"
        );
        assert_eq!(
            items
                .iter()
                .flat_map(|it| it.answer_glosses.iter())
                .filter(|p| {
                    p.form_glosses
                        .iter()
                        .any(|g| g.contains("in its plain form"))
                })
                .count(),
            0,
            "B9: no 来る/する dict filler notes may survive in answer_glosses"
        );
        for item in items {
            for idx in 1..item.answer_glosses.len() {
                let prev = &item.answer_glosses[idx - 1];
                let cur = &item.answer_glosses[idx];
                if cur.surface == "が" && cur.gloss.as_deref() == Some("Picking out who or what")
                {
                    assert!(
                        !["です", "ます", "ました", "ません", "ませんでした"]
                            .iter()
                            .any(|suf| prev.surface.ends_with(suf)),
                        "B9: conjunction が after {} mis-glossed in {}",
                        prev.surface,
                        item.id
                    );
                }
            }
        }
        let o_prefix = items
            .iter()
            .find(|it| it.id == "st:lex.o-prefix.polite/delayed_1")
            .unwrap();
        let asonde = o_prefix
            .answer_glosses
            .iter()
            .find(|p| p.surface == "遊んでいます")
            .unwrap();
        assert!(asonde
            .form_glosses
            .iter()
            .any(|g| g == "Verbs where て turns into で"));

        let nochihodo = items
            .iter()
            .find(|it| it.id == "st:vw20.lex.nochihodo.later-formal/intro")
            .unwrap();
        let denwa = nochihodo
            .answer_glosses
            .iter()
            .find(|p| p.surface == "電話します")
            .unwrap();
        assert!(!denwa
            .form_glosses
            .iter()
            .any(|g| g == "Changing u to i before ます"));

        let futari = items
            .iter()
            .find(|it| it.id == "st:vw3.lex.futari.two-people/delayed_1")
            .unwrap();
        let ga_part = futari
            .answer_glosses
            .iter()
            .find(|p| p.surface == "が")
            .unwrap();
        assert_eq!(
            ga_part.gloss.as_deref(),
            Some("Joining two halves of one sentence with \"but\", or leading in gently")
        );

        let no_q = items
            .iter()
            .find(|it| it.id == "st:gram.no.question/delayed_1")
            .unwrap();
        let sensei_part = no_q
            .answer_glosses
            .iter()
            .find(|p| p.surface == "先生")
            .unwrap();
        assert_eq!(sensei_part.gloss.as_deref(), Some("Teacher"));

        let nige = items
            .iter()
            .find(|it| it.id == "st:vw14.lex.pa.in-a-flash/intro")
            .unwrap();
        assert!(
            nige.lattice
                .slots
                .iter()
                .flat_map(|s| s.realizations.iter())
                .any(|r| {
                    r.canonical_display == "にげた"
                        && r.exposed_lps
                            .iter()
                            .any(|lp| lp.0 == "lp:morph.plain-past.ichidan")
                })
        );
    }
}

#[cfg(test)]
mod ellipsis_and_crosswalk_tests {
    use super::*;

    #[test]
    fn extract_contrast_head_raw_preserves_mid_and_trailing_ellipses() {
        assert_eq!(
            extract_contrast_head_raw(r#""A ... like that", before a noun: あんな人になりたい."#),
            Some(r#""A ... like that", before a noun"#.to_owned())
        );
        assert_eq!(
            extract_contrast_head_raw(r#""On the level of" or "as ... as usual": 真夏並みの暑さ."#),
            Some(r#""On the level of" or "as ... as usual""#.to_owned())
        );
        assert_eq!(
            extract_contrast_head_raw(r#""There's something... about it": 心に響くものがある."#),
            Some(r#""There's something... about it""#.to_owned())
        );
        assert_eq!(
            extract_contrast_head_raw("It's not as if..., so...: 王様じゃあるまいし."),
            Some("It's not as if..., so...".to_owned())
        );
        assert_eq!(
            extract_contrast_head_raw(r#""A ... like that" before a noun. Second sentence."#),
            Some(r#""A ... like that" before a noun"#.to_owned())
        );
        assert_eq!(
            extract_contrast_head_raw("Plain gloss."),
            Some("Plain gloss".to_owned())
        );
        assert!(!is_explanatory_contrast_summary(r#""A ... like that""#));
        assert!(is_explanatory_contrast_summary(
            r#""A ... like that". Second sentence."#
        ));
        assert!(is_explanatory_contrast_summary(
            r#""A ... like that", before a noun: あんな人になりたい."#
        ));
    }

    #[test]
    fn legacy_crosswalk_normalizes_and_deduplicates_deterministically() {
        let defined: BTreeSet<String> = [
            "lp:lex.sensei.teacher",
            "lp:lex.hoka-ni.besides",
            "lp:gram.de-wa-nai.copula-negative",
            "lp:gram.mo.also",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let aliases = build_legacy_crosswalk_aliases(&defined);
        assert_eq!(
            aliases.get("lp:lex.sensei").map(String::as_str),
            Some("lp:lex.sensei.teacher")
        );
        assert_eq!(
            aliases.get("lp:lex.hoka.other").map(String::as_str),
            Some("lp:lex.hoka-ni.besides")
        );
        assert_eq!(
            aliases.get("lp:lex.hoka.others").map(String::as_str),
            Some("lp:lex.hoka-ni.besides")
        );
        // Canonical target not in `defined` stays unmapped.
        assert!(!aliases.contains_key("lp:lex.renraku.message"));

        // If the old ID itself is defined, it must NOT be aliased.
        let mut with_old_defined = defined.clone();
        with_old_defined.insert("lp:lex.sensei".to_owned());
        let aliases_with_old = build_legacy_crosswalk_aliases(&with_old_defined);
        assert!(!aliases_with_old.contains_key("lp:lex.sensei"));

        let mut item = CompiledPackItem {
            id: "st:test/probe".to_owned(),
            target_lp: "lp:gram.mo.also".to_owned(),
            explanation: "exp".to_owned(),
            explanation_ruby: None,
            example: "ex".to_owned(),
            example_parts: TeachExampleParts::default(),
            self_teach_example: None,
            prompt: "prompt".to_owned(),
            support: vec![],
            support_lps: vec![
                "lp:lex.sensei".to_owned(),
                "lp:lex.sensei.teacher".to_owned(),
                "lp:lex.hoka.other".to_owned(),
                "lp:lex.hoka.others".to_owned(),
            ],
            prereq_lps: vec![
                "lp:gram.ja-nai.copula-negative".to_owned(),
                "lp:gram.de-wa-nai.copula-negative".to_owned(),
            ],
            prereq_any_of: vec![
                vec![
                    "lp:lex.sensei".to_owned(),
                    "lp:lex.hoka.other".to_owned(),
                ],
                vec![
                    "lp:lex.sensei.teacher".to_owned(),
                    "lp:lex.hoka.others".to_owned(),
                ],
            ],
            hint: String::new(),
            hint_ruby: None,
            answer: "先生も".to_owned(),
            answer_ruby: vec![],
            answer_glosses: vec![],
            slot_ruby: BTreeMap::new(),
            slot_host_partials: vec![],
            sentence_alternatives: vec![SentenceAlternative {
                id: RealizationId::new("st:test/probe_salt_0"),
                accepted_surfaces: vec!["先生も".to_owned()],
                slot_readings: vec!["せんせいも".to_owned()],
                canonical_display: "せんせいも".to_owned(),
                register: None,
                is_alternate_only: false,
                probed_lps: vec![LpId::from("lp:lex.sensei"), LpId::from("lp:lex.sensei.teacher")],
                exposed_lps: vec![
                    LpId::from("lp:lex.hoka.other"),
                    LpId::from("lp:lex.hoka.others"),
                    LpId::from("lp:lex.hoka-ni.besides"),
                ],
            }],
            near_miss_hints: BTreeMap::new(),
            near_miss_hints_ruby: BTreeMap::new(),
            off_target_notes: BTreeMap::new(),
            off_target_notes_ruby: BTreeMap::new(),
            band: Some(JlptBand::N5),
            is_tail: Some(false),
            lattice: RealizationLattice {
                lattice_id: "lat:test".to_owned(),
                is_symbolic_fixture: true,
                register_policy: RegisterPolicy::Any,
                terminal_punctuation: "。".to_owned(),
                slots: vec![SlotSpec {
                    id: SlotId::new("s0"),
                    display_order: 0,
                    optional: false,
                    placeholder: "＿".to_owned(),
                    requires_bound_host: false,
                    realizations: vec![Realization {
                        id: RealizationId::new("s0_canon"),
                        accepted_surfaces: vec!["先生".to_owned()],
                        canonical_display: "せんせい".to_owned(),
                        register: None,
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::from("lp:lex.sensei")],
                        exposed_lps: vec![
                            LpId::from("lp:lex.hoka.other"),
                            LpId::from("lp:lex.hoka-ni.besides"),
                        ],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![
                            LpId::from("lp:gram.ja-nai.copula-negative"),
                            LpId::from("lp:gram.de-wa-nai.copula-negative"),
                        ],
                        contrast_code: None,
                    }],
                }],
                ordering: vec![],
                lp_bindings: vec![LpSpanBinding {
                    lp_id: LpId::from("lp:lex.sensei"),
                    required_slots: vec![SlotId::new("s0")],
                    required_branch: BTreeMap::new(),
                }],
            },
        };

        normalize_compiled_items_crosswalk(std::slice::from_mut(&mut item), &aliases);

        assert_eq!(
            item.support_lps,
            vec!["lp:lex.hoka-ni.besides", "lp:lex.sensei.teacher"]
        );
        assert_eq!(
            item.prereq_lps,
            vec!["lp:gram.de-wa-nai.copula-negative"]
        );
        assert_eq!(
            item.prereq_any_of,
            vec![vec![
                "lp:lex.hoka-ni.besides".to_owned(),
                "lp:lex.sensei.teacher".to_owned()
            ]]
        );
        let real = &item.lattice.slots[0].realizations[0];
        assert_eq!(real.probed_lps, vec![LpId::from("lp:lex.sensei.teacher")]);
        assert_eq!(real.exposed_lps, vec![LpId::from("lp:lex.hoka-ni.besides")]);
        assert_eq!(
            real.contrast_failed_lps,
            vec![LpId::from("lp:gram.de-wa-nai.copula-negative")]
        );
        assert_eq!(
            item.lattice.lp_bindings[0].lp_id,
            LpId::from("lp:lex.sensei.teacher")
        );
        let alt = &item.sentence_alternatives[0];
        assert_eq!(alt.probed_lps, vec![LpId::from("lp:lex.sensei.teacher")]);
        assert_eq!(alt.exposed_lps, vec![LpId::from("lp:lex.hoka-ni.besides")]);
    }

    #[test]
    fn legacy_crosswalk_table_hygiene_and_live_staged_invariants() {
        assert_eq!(LEGACY_ID_CROSSWALK_ALIASES.len(), 66);

        let mut legacy_keys = BTreeSet::new();
        let mut canonical_targets = BTreeSet::new();
        for &(legacy, canonical) in LEGACY_ID_CROSSWALK_ALIASES {
            assert_ne!(legacy, canonical, "self-mapping alias: {legacy}");
            assert!(
                legacy_keys.insert(legacy),
                "duplicate legacy key in LEGACY_ID_CROSSWALK_ALIASES: {legacy}"
            );
            canonical_targets.insert(canonical);
        }
        for canonical in &canonical_targets {
            assert!(
                !legacy_keys.contains(canonical),
                "chain/cycle detected: canonical target {canonical} also appears as a legacy key"
            );
        }

        // Verify live `data/staged` invariants: every canonical target exists in `data/staged/`,
        // and pre-existing `lp:lex.ageru.give` (later authored live) is never shadowed.
        let staged_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/staged")
            .canonicalize()
            .expect("resolve data/staged");
        let mut defined_lps = BTreeSet::new();
        for entry in fs::read_dir(&staged_dir).expect("read data/staged") {
            let entry = entry.expect("dir entry");
            let content_path = entry.path().join("content.json");
            if !content_path.is_file() {
                continue;
            }
            let doc: serde_json::Value =
                serde_json::from_slice(&fs::read(&content_path).expect("read content.json"))
                    .expect("parse content.json");
            for lp in doc["learning_points"].as_array().expect("learning_points") {
                defined_lps.insert(lp["id"].as_str().expect("lp id").to_owned());
            }
        }
        assert_eq!(defined_lps.len(), 2876);

        for &(legacy, canonical) in LEGACY_ID_CROSSWALK_ALIASES {
            assert!(
                defined_lps.contains(canonical),
                "canonical target {canonical} missing from data/staged/"
            );
            if legacy != "lp:lex.ageru.give" {
                assert!(
                    !defined_lps.contains(legacy),
                    "legacy alias {legacy} shadows a live LP in data/staged/"
                );
            }
        }

        let active = build_legacy_crosswalk_aliases(&defined_lps);
        assert!(
            !active.contains_key("lp:lex.ageru.give"),
            "live defined LP must never be shadowed by build_legacy_crosswalk_aliases"
        );
        assert_eq!(active.len(), 65);
        for (legacy, canonical) in &[
            ("lp:lex.michi.road", "lp:lex.michi.way"),
            ("lp:lex.keisan-suru.calculate", "lp:lex.keisan.calculation"),
            ("lp:lex.shinpai.worry-noun", "lp:lex.shinpai.worried"),
            ("lp:lex.kata.person-respectful", "lp:lex.kata.person-polite"),
            (
                "lp:disc.arigatou-gozaimashita",
                "lp:disc.arigatou-gozaimashita.thank-you-past",
            ),
            (
                "lp:morph.plain-neg.irreg-suru",
                "lp:morph.irreg-suru.plain-neg",
            ),
        ] {
            assert_eq!(
                active.get(*legacy).map(String::as_str),
                Some(*canonical),
                "expected active Cat-A alias {legacy} -> {canonical}"
            );
        }
    }
}
