//! Standalone vocabulary surface normalization and strict whole-word matching.
//!
//! Pure-Rust and `--no-default-features` clean (`0` `kg-core` dependency) so
//! `kg-grade` and `kg-wasm-bridge.wasm` can grade standalone vocabulary items
//! with exact parity against `kg-core::vocab`.

use kg_contracts::{LpId, VocabQuizKind};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{is_bare_particle, matches_vocab_surfaces, normalize_surface};

/// Linked confusable sibling reference for standalone vocabulary contrast checks.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VocabConfusableRef {
    pub sibling_lp_id: LpId,
    #[cfg_attr(feature = "serde", serde(default))]
    pub accepted_surfaces: Vec<String>,
}

/// Minimal standalone vocabulary grading specification for pure-Rust/WASM grading.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VocabMatchSpec {
    #[cfg_attr(feature = "serde", serde(default))]
    pub quiz_kind: VocabQuizKind,
    #[cfg_attr(feature = "serde", serde(default))]
    pub accepted_surfaces: Vec<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub accepted_readings: Vec<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub confusables: Vec<VocabConfusableRef>,
}

/// Outcome of grading one standalone vocabulary submission against [`VocabMatchSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
pub enum VocabGradeOutcome {
    Matched,
    ConfusableNearMiss { sibling_lp_id: LpId },
    LoneFragment,
    Unmatched,
}

/// Normalize a standalone vocabulary input using `kg-grade` NFC/whitespace/punctuation
/// rules plus ASCII lowercasing for symbolic technical tokens (Japanese text is preserved).
pub fn normalize_vocab_surface(raw: &str) -> String {
    normalize_surface(raw).to_ascii_lowercase()
}

/// Grade a trimmed standalone vocabulary input using strict whole-word matching.
///
/// Keeps the prompt-independent `sym_frag_` guard first, checks exact normalized
/// acceptance tables (`accepted_readings` for `SurfaceToReading`, `accepted_surfaces`
/// otherwise) and linked [`VocabConfusableRef`] siblings before flagging unrelated
/// bare particles as [`VocabGradeOutcome::LoneFragment`].
pub fn grade_vocab_input(spec: &VocabMatchSpec, raw_input: &str) -> VocabGradeOutcome {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        return VocabGradeOutcome::Unmatched;
    }
    if trimmed.starts_with("sym_frag_") {
        return VocabGradeOutcome::LoneFragment;
    }
    let normalized_case = normalize_surface(trimmed);
    let allow_ortho = spec.quiz_kind != VocabQuizKind::SurfaceToReading;
    let targets = match spec.quiz_kind {
        VocabQuizKind::SurfaceToReading => &spec.accepted_readings,
        VocabQuizKind::MeaningToSurface | VocabQuizKind::ConfusableDisambiguation => {
            &spec.accepted_surfaces
        }
    };
    if matches_vocab_surfaces(
        targets,
        &spec.accepted_readings,
        allow_ortho,
        &normalized_case,
    ) {
        return VocabGradeOutcome::Matched;
    }
    for conf in &spec.confusables {
        if matches_vocab_surfaces(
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
    if is_bare_particle(&normalized_case) {
        return VocabGradeOutcome::LoneFragment;
    }
    VocabGradeOutcome::Unmatched
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lp(s: &str) -> LpId {
        LpId::new(s).expect("valid symbolic lp id")
    }

    #[test]
    fn grades_meaning_to_surface_and_confusable_and_lone_fragment() {
        let spec = VocabMatchSpec {
            quiz_kind: VocabQuizKind::MeaningToSurface,
            accepted_surfaces: vec!["水".to_string(), "みず".to_string()],
            accepted_readings: vec!["みず".to_string()],
            confusables: vec![VocabConfusableRef {
                sibling_lp_id: lp("lp:lex.ocha"),
                accepted_surfaces: vec!["お茶".to_string(), "おちゃ".to_string()],
            }],
        };

        assert_eq!(grade_vocab_input(&spec, "みず"), VocabGradeOutcome::Matched);
        assert_eq!(
            grade_vocab_input(&spec, "  水。 "),
            VocabGradeOutcome::Matched
        );
        assert_eq!(
            grade_vocab_input(&spec, "おちゃ"),
            VocabGradeOutcome::ConfusableNearMiss {
                sibling_lp_id: lp("lp:lex.ocha"),
            }
        );
        assert_eq!(
            grade_vocab_input(&spec, "を"),
            VocabGradeOutcome::LoneFragment
        );
        assert_eq!(
            grade_vocab_input(&spec, "sym_frag_x"),
            VocabGradeOutcome::LoneFragment
        );
        assert_eq!(
            grade_vocab_input(&spec, "やま"),
            VocabGradeOutcome::Unmatched
        );
        assert_eq!(
            grade_vocab_input(&spec, "   "),
            VocabGradeOutcome::Unmatched
        );
    }

    #[test]
    fn grades_surface_to_reading_and_allows_single_mora_target() {
        let spec = VocabMatchSpec {
            quiz_kind: VocabQuizKind::SurfaceToReading,
            accepted_surfaces: vec!["歯".to_string()],
            accepted_readings: vec!["は".to_string()],
            confusables: Vec::new(),
        };

        // Valid 1-mora vocab target is accepted before bare-particle guard runs.
        assert_eq!(grade_vocab_input(&spec, "は"), VocabGradeOutcome::Matched);
        // Surface kanji is not in accepted_readings for SurfaceToReading.
        assert_eq!(grade_vocab_input(&spec, "歯"), VocabGradeOutcome::Unmatched);
        assert_eq!(
            grade_vocab_input(&spec, "を"),
            VocabGradeOutcome::LoneFragment
        );
    }
}
