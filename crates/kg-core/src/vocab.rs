use kg_contracts::{
    FixtureKind, JlptBand, LpId, LpKind, RegisterFormality, VocabItemId, VocabQuizKind,
};
use serde::{Deserialize, Serialize};

/// Linked confusable sibling entry for structured contrast near-miss rejection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabConfusable {
    pub sibling_lp_id: LpId,
    pub relation: String,
    pub accepted_surfaces: Vec<String>,
}

/// Read-only specification for a standalone vocabulary quiz item (`V` domain only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabItemSpec {
    pub vocab_item_id: VocabItemId,
    pub lp_id: LpId,
    pub lp_kind: LpKind,
    pub fixture_kind: FixtureKind,
    pub rubric_points_eligible: bool,
    pub band: JlptBand,
    pub quiz_kind: VocabQuizKind,
    /// Learner-safe cue token (must never disclose target surfaces, readings, or LP IDs).
    pub prompt_token: String,
    pub required_register: Option<RegisterFormality>,
    pub accepted_surfaces: Vec<String>,
    pub canonical_display: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_reading: Option<String>,
    #[serde(default)]
    pub accepted_readings: Vec<String>,
    /// Progressive hint cues (must never disclose answer tokens directly).
    #[serde(default)]
    pub hint_cues: Vec<String>,
    #[serde(default)]
    pub confusables: Vec<VocabConfusable>,
    #[serde(default)]
    pub is_holdout: bool,
    #[serde(default)]
    pub is_root: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_tail: bool,
}

impl VocabItemSpec {
    /// Enforce domain filter (`V` only), holdout wall, and non-empty answer table.
    pub fn is_eligible(&self) -> bool {
        if !self.lp_kind.is_vocab() || self.is_holdout || self.accepted_surfaces.is_empty() {
            return false;
        }
        if self.quiz_kind == VocabQuizKind::SurfaceToReading && self.accepted_readings.is_empty() {
            return false;
        }
        true
    }

    /// Collect all hidden answer/reading/confusable tokens (for tests/audits only).
    pub fn all_secret_tokens(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        out.extend(self.accepted_surfaces.iter().map(String::as_str));
        out.extend(self.accepted_readings.iter().map(String::as_str));
        out.push(self.canonical_display.as_str());
        if let Some(canonical_reading) = self.canonical_reading.as_deref() {
            out.push(canonical_reading);
        }
        for conf in &self.confusables {
            out.extend(conf.accepted_surfaces.iter().map(String::as_str));
        }
        out
    }

    /// Returns `true` if `prompt_token` or any pre-close `hint_cues` entry discloses a
    /// hidden answer surface, reading, canonical display, confusable surface or `sibling_lp_id`,
    /// `lp_id`, or `vocab_item_id` (case-insensitive and surface-normalized).
    pub fn has_pre_close_leak(&self) -> bool {
        let secrets: Vec<(String, String)> = self
            .all_secret_tokens()
            .into_iter()
            .chain([self.lp_id.as_str(), self.vocab_item_id.as_str()])
            .chain(self.confusables.iter().map(|c| c.sibling_lp_id.as_str()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| (s.to_ascii_lowercase(), normalize_vocab_surface(s)))
            .collect();

        for exposed in std::iter::once(self.prompt_token.as_str())
            .chain(self.hint_cues.iter().map(String::as_str))
        {
            let exposed_lower = exposed.to_ascii_lowercase();
            let exposed_norm = normalize_vocab_surface(exposed);
            for (sec_lower, sec_norm) in &secrets {
                if (!sec_lower.is_empty() && exposed_lower.contains(sec_lower))
                    || (!sec_norm.is_empty() && exposed_norm.contains(sec_norm))
                {
                    return true;
                }
            }
        }
        false
    }
}

/// Read-only catalog of standalone vocabulary items consumed by `CoreEngine`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabCatalog {
    pub items: Vec<VocabItemSpec>,
}

impl VocabCatalog {
    pub fn empty() -> Self {
        Self { items: Vec::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn eligible_items(&self) -> Vec<&VocabItemSpec> {
        self.items
            .iter()
            .filter(|item| item.is_eligible())
            .collect()
    }

    pub fn find(&self, id: &VocabItemId) -> Option<&VocabItemSpec> {
        self.items.iter().find(|item| &item.vocab_item_id == id)
    }
}

/// Outcome of grading one standalone vocabulary submission against `VocabItemSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VocabGradeOutcome {
    Matched,
    ConfusableNearMiss { sibling_lp_id: LpId },
    LoneFragment,
    Unmatched,
}

/// Normalize a standalone vocabulary input using `kg-grade` NFC/whitespace/punctuation rules
/// plus ASCII lowercasing for symbolic technical tokens (Japanese text is preserved verbatim).
pub fn normalize_vocab_surface(raw: &str) -> String {
    kg_grade::normalize_surface(raw).to_ascii_lowercase()
}

/// Grade a trimmed standalone vocabulary input using strict whole-word matching.
///
/// Keeps the prompt-independent `sym_frag_` guard first, checks exact normalized
/// acceptance tables (`accepted_readings` for `SurfaceToReading`, `accepted_surfaces`
/// otherwise) and linked `VocabConfusable` siblings before flagging unrelated bare
/// particles as `LoneFragment` (so valid 1-mora/homophone vocabulary items are accepted).
pub fn grade_vocab_input(spec: &VocabItemSpec, raw_input: &str) -> VocabGradeOutcome {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        return VocabGradeOutcome::Unmatched;
    }
    if trimmed.starts_with("sym_frag_") {
        return VocabGradeOutcome::LoneFragment;
    }
    let normalized_case = kg_grade::normalize_surface(trimmed);
    let allow_ortho = spec.quiz_kind != VocabQuizKind::SurfaceToReading;
    let targets = match spec.quiz_kind {
        VocabQuizKind::SurfaceToReading => &spec.accepted_readings,
        VocabQuizKind::MeaningToSurface | VocabQuizKind::ConfusableDisambiguation => {
            &spec.accepted_surfaces
        }
    };
    if kg_grade::matches_vocab_surfaces(
        targets,
        &spec.accepted_readings,
        allow_ortho,
        &normalized_case,
    ) {
        return VocabGradeOutcome::Matched;
    }
    for conf in &spec.confusables {
        if kg_grade::matches_vocab_surfaces(
            &conf.accepted_surfaces,
            &[],
            allow_ortho,
            &normalized_case,
        ) {
            return VocabGradeOutcome::ConfusableNearMiss {
                sibling_lp_id: conf.sibling_lp_id.clone(),
            };
        }
    }
    if kg_grade::is_bare_particle(&normalized_case) {
        return VocabGradeOutcome::LoneFragment;
    }
    VocabGradeOutcome::Unmatched
}

fn lp(s: &str) -> LpId {
    LpId::new(s).expect("static symbolic LP ID must be valid")
}

fn vid(s: &str) -> VocabItemId {
    VocabItemId::new(s).expect("static symbolic vocab item ID must be valid")
}

/// Technical symbolic standalone vocabulary catalog (`rubric_points_eligible = false`,
/// zero learner-facing Japanese or English prose).
///
/// Covers all three `VocabQuizKind` variants (`MeaningToSurface`, `SurfaceToReading`,
/// `ConfusableDisambiguation`).
pub fn symbolic_vocab_catalog() -> VocabCatalog {
    VocabCatalog {
        items: vec![
            VocabItemSpec {
                vocab_item_id: vid("sym.vocab.n5.lex_01"),
                lp_id: lp("sym.lp.v.n5.lex_01"),
                lp_kind: LpKind::LexemeSense,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                quiz_kind: VocabQuizKind::MeaningToSurface,
                prompt_token: "[SYM:VOCAB:N5:001]".to_string(),
                required_register: None,
                accepted_surfaces: vec!["sym_word_a".to_string(), "sym_word_a_alt".to_string()],
                canonical_display: "SYM_WORD_A".to_string(),
                canonical_reading: None,
                accepted_readings: vec!["sym_reading_a".to_string()],
                hint_cues: vec!["HINT:VOCAB:CAT=LEXEME_SENSE".to_string()],
                confusables: vec![VocabConfusable {
                    sibling_lp_id: lp("sym.lp.v.n5.lex_02"),
                    relation: "near_synonym".to_string(),
                    accepted_surfaces: vec!["sym_word_a_conf".to_string()],
                }],
                is_holdout: false,
                is_root: true,
                is_tail: false,
            },
            VocabItemSpec {
                vocab_item_id: vid("sym.vocab.n5.ortho_01"),
                lp_id: lp("sym.lp.v.n5.ortho_01"),
                lp_kind: LpKind::Orthography,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N5,
                quiz_kind: VocabQuizKind::SurfaceToReading,
                prompt_token: "[SYM:VOCAB:N5:002]".to_string(),
                required_register: None,
                accepted_surfaces: vec!["sym_ortho_b".to_string()],
                canonical_display: "SYM_READING_B".to_string(),
                canonical_reading: None,
                accepted_readings: vec!["sym_reading_b".to_string()],
                hint_cues: vec!["HINT:VOCAB:CAT=ORTHOGRAPHY".to_string()],
                confusables: Vec::new(),
                is_holdout: false,
                is_root: true,
                is_tail: false,
            },
            VocabItemSpec {
                vocab_item_id: vid("sym.vocab.n4.conf_01"),
                lp_id: lp("sym.lp.v.n4.conf_01"),
                lp_kind: LpKind::Collocation,
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                band: JlptBand::N4,
                quiz_kind: VocabQuizKind::ConfusableDisambiguation,
                prompt_token: "[SYM:VOCAB:N4:003]".to_string(),
                required_register: Some(RegisterFormality::Polite),
                accepted_surfaces: vec!["sym_word_c".to_string()],
                canonical_display: "SYM_WORD_C".to_string(),
                canonical_reading: None,
                accepted_readings: vec!["sym_reading_c".to_string()],
                hint_cues: vec!["HINT:VOCAB:CAT=COLLOCATION".to_string()],
                confusables: vec![VocabConfusable {
                    sibling_lp_id: lp("sym.lp.v.n4.conf_sib"),
                    relation: "transitivity_pair".to_string(),
                    accepted_surfaces: vec!["sym_word_c_sib".to_string()],
                }],
                is_holdout: false,
                is_root: false,
                is_tail: false,
            },
        ],
    }
}
