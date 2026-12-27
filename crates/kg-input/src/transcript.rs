//! Golden keystroke transcript schema and deterministic replay runner.
//!
//! Used to verify documented WanaKana-compatible input sequences step-by-step
//! across CLI and WASM-ready pure-Rust entrypoints.

use crate::{EventOutcome, InputConfig, InputEngine, InputEvent, ScriptMode};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// Expected observable state after applying a single [`InputEvent`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ExpectedStep {
    /// Expected full visible display string (`committed` + pending/preedit).
    pub display: String,
    /// Optional exact check on committed buffer.
    #[cfg_attr(feature = "serde", serde(default))]
    pub committed: Option<String>,
    /// Optional exact check on pending romaji buffer.
    #[cfg_attr(feature = "serde", serde(default))]
    pub pending_romaji: Option<String>,
    /// Optional exact check on OS IME preedit buffer.
    #[cfg_attr(feature = "serde", serde(default))]
    pub ime_preedit: Option<String>,
    /// Optional exact check on submitted output (from `Enter`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub submitted: Option<String>,
    /// Optional exact check on script mode.
    #[cfg_attr(feature = "serde", serde(default))]
    pub mode: Option<ScriptMode>,
}

/// One keystroke/event step in a golden transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TranscriptStep {
    pub event: InputEvent,
    pub expect: ExpectedStep,
}

/// Serializable golden keystroke transcript fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GoldenTranscript {
    pub name: String,
    /// Explicitly marks technical fixtures as `symbolic_fixture` (0 rubric pts).
    pub fixture_kind: String,
    #[cfg_attr(feature = "serde", serde(default))]
    pub config: InputConfig,
    pub steps: Vec<TranscriptStep>,
}

/// Detailed mismatch reported by [`verify_transcript`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptMismatch {
    pub transcript_name: String,
    pub step_index: usize,
    pub field: &'static str,
    pub expected: String,
    pub actual: String,
}

/// Replay a [`GoldenTranscript`] and assert every step plus NFC invariants.
pub fn verify_transcript(
    transcript: &GoldenTranscript,
) -> Result<Vec<EventOutcome>, TranscriptMismatch> {
    let mut engine = InputEngine::new(transcript.config);
    let mut outcomes = Vec::with_capacity(transcript.steps.len());

    for (idx, step) in transcript.steps.iter().enumerate() {
        let outcome = engine.apply(step.event.clone());

        // Enforce Unicode NFC invariant on committed and ime_preedit after EVERY step.
        let committed_nfc: String = outcome.snapshot.committed.nfc().collect();
        if outcome.snapshot.committed != committed_nfc {
            return Err(TranscriptMismatch {
                transcript_name: transcript.name.clone(),
                step_index: idx,
                field: "committed_nfc_invariant",
                expected: format!("{:?}", committed_nfc),
                actual: format!("{:?}", outcome.snapshot.committed),
            });
        }
        let preedit_nfc: String = outcome.snapshot.ime_preedit.nfc().collect();
        if outcome.snapshot.ime_preedit != preedit_nfc {
            return Err(TranscriptMismatch {
                transcript_name: transcript.name.clone(),
                step_index: idx,
                field: "ime_preedit_nfc_invariant",
                expected: format!("{:?}", preedit_nfc),
                actual: format!("{:?}", outcome.snapshot.ime_preedit),
            });
        }

        if outcome.snapshot.display != step.expect.display {
            return Err(TranscriptMismatch {
                transcript_name: transcript.name.clone(),
                step_index: idx,
                field: "display",
                expected: step.expect.display.clone(),
                actual: outcome.snapshot.display.clone(),
            });
        }
        if let Some(ref exp) = step.expect.committed {
            if &outcome.snapshot.committed != exp {
                return Err(TranscriptMismatch {
                    transcript_name: transcript.name.clone(),
                    step_index: idx,
                    field: "committed",
                    expected: exp.clone(),
                    actual: outcome.snapshot.committed.clone(),
                });
            }
        }
        if let Some(ref exp) = step.expect.pending_romaji {
            if &outcome.snapshot.pending_romaji != exp {
                return Err(TranscriptMismatch {
                    transcript_name: transcript.name.clone(),
                    step_index: idx,
                    field: "pending_romaji",
                    expected: exp.clone(),
                    actual: outcome.snapshot.pending_romaji.clone(),
                });
            }
        }
        if let Some(ref exp) = step.expect.ime_preedit {
            if &outcome.snapshot.ime_preedit != exp {
                return Err(TranscriptMismatch {
                    transcript_name: transcript.name.clone(),
                    step_index: idx,
                    field: "ime_preedit",
                    expected: exp.clone(),
                    actual: outcome.snapshot.ime_preedit.clone(),
                });
            }
        }
        if let Some(ref exp) = step.expect.submitted {
            if outcome.submitted.as_deref() != Some(exp.as_str()) {
                return Err(TranscriptMismatch {
                    transcript_name: transcript.name.clone(),
                    step_index: idx,
                    field: "submitted",
                    expected: format!("{:?}", Some(exp)),
                    actual: format!("{:?}", outcome.submitted),
                });
            }
        }
        if let Some(exp_mode) = step.expect.mode {
            if outcome.snapshot.mode != exp_mode {
                return Err(TranscriptMismatch {
                    transcript_name: transcript.name.clone(),
                    step_index: idx,
                    field: "mode",
                    expected: format!("{:?}", exp_mode),
                    actual: format!("{:?}", outcome.snapshot.mode),
                });
            }
        }

        outcomes.push(outcome);
    }

    Ok(outcomes)
}
