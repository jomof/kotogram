use kg_store::{EvidenceKind, LearnerEventPayload, LpEvidenceRecord, ProfileProjection};
use serde_json::{Value, json};
use thiserror::Error;

use crate::protocol::{FeedbackKind, SessionMode};

/// Errors produced by a [`SessionEngine`] during pure state evaluation.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no active prompt in session '{session_id}'; call session.next first")]
    NoActivePrompt { session_id: String },

    #[error("invalid engine input: {0}")]
    InvalidInput(String),
}

/// Pure reducer command dispatched by `kg-rpc` into a [`SessionEngine`].
#[derive(Debug, Clone)]
pub enum EngineCommand {
    SessionNext {
        session_id: String,
        mode: SessionMode,
    },
    AttemptApply {
        session_id: String,
        input: String,
    },
    AttemptSubmit {
        session_id: String,
        input: Option<String>,
    },
    SessionHint {
        session_id: String,
    },
    SessionGiveUp {
        session_id: String,
    },
    FeedbackSubmit {
        session_id: String,
        prompt_id: String,
        kind: FeedbackKind,
        note: Option<String>,
    },
}

/// Deterministic reducer output: events to commit + client-safe view payload.
#[derive(Debug, Clone)]
pub struct EngineOutput {
    pub content_edition: String,
    pub events: Vec<LearnerEventPayload>,
    /// Client-facing view JSON (MUST NEVER include answer keys or holdouts).
    pub view: Value,
}

/// Abstraction over `kg-core`'s deterministic reducer so `kg-rpc` stays decoupled from
/// curriculum/grading internals while enforcing storage and protocol invariants.
pub trait SessionEngine: Send + Sync {
    fn content_edition(&self) -> &str;

    fn evaluate(
        &self,
        projection: &ProfileProjection,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError>;

    fn build_resume_view(
        &self,
        projection: &ProfileProjection,
        session_id: &str,
        current_session_rev: u64,
    ) -> Value;

    fn build_profile_summary(&self, projection: &ProfileProjection) -> Value;
}

/// Technical symbolic fixture prompt (ZERO Japanese prose, `rubric_points = 0`).
struct SymbolicPrompt {
    prompt_id: &'static str,
    cue_code: &'static str,
    slots: &'static [(&'static str, &'static str, &'static str)], // (slot_id, lp_id, expected_token)
}

const SYMBOLIC_PROMPTS: &[SymbolicPrompt] = &[
    SymbolicPrompt {
        prompt_id: "sym_prompt_001",
        cue_code: "SYMBOLIC_FIXTURE_PAIR_AB",
        slots: &[
            ("slot_a", "lp:sym_a", "tok_a"),
            ("slot_b", "lp:sym_b", "tok_b"),
        ],
    },
    SymbolicPrompt {
        prompt_id: "sym_prompt_002",
        cue_code: "SYMBOLIC_FIXTURE_PAIR_CD",
        slots: &[
            ("slot_c", "lp:sym_c", "tok_c"),
            ("slot_d", "lp:sym_d", "tok_d"),
        ],
    },
];

/// Deterministic technical fixture engine (`symbolic_fixture = true`, `rubric_points = 0`).
///
/// Contains ZERO learner-facing Japanese prose; exists strictly to exercise RPC transport,
/// zero-client-trust validation, partial-fill slot locking, non-erased `unaided_error`,
/// neutral `abstain_unseen_alt`, and `redb` event-log replay until `kg-core` is wired in.
#[derive(Debug, Default)]
pub struct SymbolicFixtureEngine;

impl SymbolicFixtureEngine {
    pub const EDITION: &'static str = "symbolic_fixture-v0";

    fn prompt_by_id(prompt_id: &str) -> Option<&'static SymbolicPrompt> {
        SYMBOLIC_PROMPTS.iter().find(|p| p.prompt_id == prompt_id)
    }

    fn format_mask(prompt: &SymbolicPrompt, filled_slots: &[String]) -> String {
        prompt
            .slots
            .iter()
            .map(|(slot_id, _, _)| {
                if filled_slots.iter().any(|s| s == slot_id) {
                    format!("[{slot_id}:FILLED]")
                } else {
                    "[___]".to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl SessionEngine for SymbolicFixtureEngine {
    fn content_edition(&self) -> &str {
        Self::EDITION
    }

    fn evaluate(
        &self,
        projection: &ProfileProjection,
        cmd: &EngineCommand,
        next_session_rev: u64,
        server_timestamp_ms: i64,
    ) -> Result<EngineOutput, EngineError> {
        match cmd {
            EngineCommand::SessionNext { session_id, mode } => {
                let existing = projection.sessions.get(session_id);
                let completed_count = existing
                    .map(|s| s.prompts_completed + s.given_up_count)
                    .unwrap_or(0);
                let prompt = &SYMBOLIC_PROMPTS[(completed_count as usize) % SYMBOLIC_PROMPTS.len()];
                let target_lp_ids: Vec<String> = prompt
                    .slots
                    .iter()
                    .map(|(_, lp, _)| (*lp).to_owned())
                    .collect();

                let mut events = Vec::new();
                if existing.is_none() {
                    events.push(LearnerEventPayload::SessionStarted {
                        session_id: session_id.clone(),
                        content_edition: Self::EDITION.to_owned(),
                    });
                }
                events.push(LearnerEventPayload::PromptAssigned {
                    session_id: session_id.clone(),
                    prompt_id: prompt.prompt_id.to_owned(),
                    target_lp_ids: target_lp_ids.clone(),
                    is_symbolic_fixture: true,
                });

                let display_mask = Self::format_mask(prompt, &[]);
                // Notice: expected tokens are NEVER placed in the client view!
                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "mode": mode,
                    "content_edition": Self::EDITION,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                    "prompt": {
                        "prompt_id": prompt.prompt_id,
                        "cue_code": prompt.cue_code,
                        "slot_count": prompt.slots.len(),
                        "display_mask": display_mask,
                        "target_lp_ids": target_lp_ids,
                    }
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events,
                    view,
                })
            }

            EngineCommand::AttemptApply { session_id, input } => {
                let sess = projection.sessions.get(session_id).ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt_id = sess.active_prompt_id.as_deref().ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt = Self::prompt_by_id(prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(format!("unknown prompt_id '{prompt_id}'"))
                })?;

                let normalized = input.trim().to_ascii_lowercase();
                let mut filled = sess.applied_slots.clone();
                let mut matched_slot: Option<(&str, &str)> = None;
                let mut already_filled = false;

                for (slot_id, lp_id, expected_tok) in prompt.slots {
                    if normalized == *expected_tok {
                        if filled.iter().any(|s| s == slot_id) {
                            already_filled = true;
                        } else {
                            matched_slot = Some((slot_id, lp_id));
                        }
                        break;
                    }
                }

                let (slot_id, accepted, evidence) = if let Some((slot, lp)) = matched_slot {
                    filled.push(slot.to_owned());
                    let kind = if sess.hints_used_on_active > 0 {
                        EvidenceKind::AssistedOrHint
                    } else {
                        EvidenceKind::UnaidedCorrect
                    };
                    (
                        Some(slot.to_owned()),
                        true,
                        vec![LpEvidenceRecord {
                            lp_id: lp.to_owned(),
                            kind,
                        }],
                    )
                } else if already_filled {
                    // Repeat entry of already-filled slot is a no-op: zero duplicate SRS credit.
                    (None, false, Vec::new())
                } else {
                    // Wrong input records unaided_error on first remaining unfilled LP.
                    let first_unfilled_lp = prompt
                        .slots
                        .iter()
                        .find(|(slot_id, _, _)| !filled.iter().any(|s| s == slot_id))
                        .map(|(_, lp, _)| (*lp).to_owned());
                    let ev = first_unfilled_lp
                        .into_iter()
                        .map(|lp_id| LpEvidenceRecord {
                            lp_id,
                            kind: EvidenceKind::UnaidedError,
                        })
                        .collect();
                    (None, false, ev)
                };

                let display_mask = Self::format_mask(prompt, &filled);
                let all_slots_filled = filled.len() == prompt.slots.len();

                let events = vec![LearnerEventPayload::AttemptApplied {
                    session_id: session_id.clone(),
                    prompt_id: prompt_id.to_owned(),
                    slot_id: slot_id.clone(),
                    accepted,
                    display_mask: display_mask.clone(),
                    evidence: evidence.clone(),
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "prompt_id": prompt_id,
                    "accepted": accepted,
                    "duplicate_noop": already_filled,
                    "matched_slot": slot_id,
                    "display_mask": display_mask,
                    "ready_to_submit": all_slots_filled,
                    "recorded_evidence_count": evidence.len(),
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events,
                    view,
                })
            }

            EngineCommand::AttemptSubmit { session_id, input } => {
                let sess = projection.sessions.get(session_id).ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt_id = sess.active_prompt_id.as_deref().ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt = Self::prompt_by_id(prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(format!("unknown prompt_id '{prompt_id}'"))
                })?;

                let mut filled = sess.applied_slots.clone();
                let mut evidence = Vec::new();
                let credit_kind = if sess.hints_used_on_active > 0 {
                    EvidenceKind::AssistedOrHint
                } else {
                    EvidenceKind::UnaidedCorrect
                };

                if let Some(raw) = input {
                    let tokens: Vec<String> = raw
                        .split_whitespace()
                        .map(|t| t.to_ascii_lowercase())
                        .collect();
                    for tok in tokens {
                        for (slot_id, lp_id, expected_tok) in prompt.slots {
                            if tok == *expected_tok && !filled.iter().any(|s| s == slot_id) {
                                filled.push((*slot_id).to_owned());
                                evidence.push(LpEvidenceRecord {
                                    lp_id: (*lp_id).to_owned(),
                                    kind: credit_kind,
                                });
                            }
                        }
                    }
                }

                let completed = filled.len() == prompt.slots.len();
                if !completed {
                    for (slot_id, lp_id, _) in prompt.slots {
                        if !filled.iter().any(|s| s == slot_id) {
                            evidence.push(LpEvidenceRecord {
                                lp_id: (*lp_id).to_owned(),
                                kind: EvidenceKind::UnaidedError,
                            });
                        }
                    }
                }

                let display_mask = Self::format_mask(prompt, &filled);
                let events = vec![LearnerEventPayload::AttemptSubmitted {
                    session_id: session_id.clone(),
                    prompt_id: prompt_id.to_owned(),
                    completed,
                    display_mask: display_mask.clone(),
                    evidence: evidence.clone(),
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "prompt_id": prompt_id,
                    "completed": completed,
                    "display_mask": display_mask,
                    "recorded_evidence": evidence,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events,
                    view,
                })
            }

            EngineCommand::SessionHint { session_id } => {
                let sess = projection.sessions.get(session_id).ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt_id = sess.active_prompt_id.as_deref().ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt = Self::prompt_by_id(prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(format!("unknown prompt_id '{prompt_id}'"))
                })?;

                let hint_level = sess.hints_used_on_active + 1;
                let next_unfilled_slot = prompt
                    .slots
                    .iter()
                    .find(|(slot_id, _, _)| !sess.applied_slots.iter().any(|s| s == slot_id))
                    .map(|(slot_id, lp_id, _)| (*slot_id, *lp_id));

                let events = vec![LearnerEventPayload::HintIssued {
                    session_id: session_id.clone(),
                    prompt_id: prompt_id.to_owned(),
                    hint_level,
                }];

                // Structural hint only (slot/LP reference, never leaking full answer key).
                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "prompt_id": prompt_id,
                    "hint_level": hint_level,
                    "hint_target_slot": next_unfilled_slot.map(|(s, _)| s),
                    "hint_target_lp": next_unfilled_slot.map(|(_, lp)| lp),
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events,
                    view,
                })
            }

            EngineCommand::SessionGiveUp { session_id } => {
                let sess = projection.sessions.get(session_id).ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt_id = sess.active_prompt_id.as_deref().ok_or_else(|| {
                    EngineError::NoActivePrompt {
                        session_id: session_id.clone(),
                    }
                })?;
                let prompt = Self::prompt_by_id(prompt_id).ok_or_else(|| {
                    EngineError::InvalidInput(format!("unknown prompt_id '{prompt_id}'"))
                })?;

                let evidence: Vec<LpEvidenceRecord> = prompt
                    .slots
                    .iter()
                    .filter(|(slot_id, _, _)| !sess.applied_slots.iter().any(|s| s == slot_id))
                    .map(|(_, lp_id, _)| LpEvidenceRecord {
                        lp_id: (*lp_id).to_owned(),
                        kind: EvidenceKind::UnaidedError,
                    })
                    .collect();

                let events = vec![LearnerEventPayload::PromptGivenUp {
                    session_id: session_id.clone(),
                    prompt_id: prompt_id.to_owned(),
                    evidence: evidence.clone(),
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "prompt_id": prompt_id,
                    "given_up": true,
                    "recorded_evidence": evidence,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events,
                    view,
                })
            }

            EngineCommand::FeedbackSubmit {
                session_id,
                prompt_id,
                kind,
                note: _,
            } => {
                let ticket_id = format!("tkt_{}_{}", prompt_id, server_timestamp_ms);
                let evidence = if *kind == FeedbackKind::UnseenAltChallenge {
                    Self::prompt_by_id(prompt_id)
                        .map(|p| {
                            p.slots
                                .iter()
                                .map(|(_, lp_id, _)| LpEvidenceRecord {
                                    lp_id: (*lp_id).to_owned(),
                                    kind: EvidenceKind::AbstainUnseenAlt,
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };

                let events = vec![LearnerEventPayload::FeedbackSubmitted {
                    session_id: session_id.clone(),
                    prompt_id: prompt_id.clone(),
                    kind: kind.as_str().to_owned(),
                    ticket_id: ticket_id.clone(),
                    evidence: evidence.clone(),
                }];

                let view = json!({
                    "session_id": session_id,
                    "session_rev": next_session_rev,
                    "prompt_id": prompt_id,
                    "kind": kind,
                    "ticket_id": ticket_id,
                    "neutral_abstain_recorded": *kind == FeedbackKind::UnseenAltChallenge,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                });

                Ok(EngineOutput {
                    content_edition: Self::EDITION.to_owned(),
                    events,
                    view,
                })
            }
        }
    }

    fn build_resume_view(
        &self,
        projection: &ProfileProjection,
        session_id: &str,
        current_session_rev: u64,
    ) -> Value {
        match projection.sessions.get(session_id) {
            Some(sess) => {
                let active_prompt = sess.active_prompt_id.as_deref().and_then(|pid| {
                    Self::prompt_by_id(pid).map(|prompt| {
                        json!({
                            "prompt_id": prompt.prompt_id,
                            "cue_code": prompt.cue_code,
                            "slot_count": prompt.slots.len(),
                            "display_mask": sess
                                .active_display_mask
                                .clone()
                                .unwrap_or_else(|| Self::format_mask(prompt, &sess.applied_slots)),
                            "target_lp_ids": sess.active_target_lps,
                            "hints_used": sess.hints_used_on_active,
                        })
                    })
                });
                json!({
                    "session_id": session_id,
                    "session_rev": current_session_rev,
                    "exists": true,
                    "content_edition": sess.content_edition,
                    "active_prompt": active_prompt,
                    "prompts_completed": sess.prompts_completed,
                    "given_up_count": sess.given_up_count,
                    "symbolic_fixture": true,
                    "rubric_points": 0,
                })
            }
            None => json!({
                "session_id": session_id,
                "session_rev": current_session_rev,
                "exists": false,
                "content_edition": Self::EDITION,
                "active_prompt": null,
                "prompts_completed": 0,
                "given_up_count": 0,
                "symbolic_fixture": true,
                "rubric_points": 0,
            }),
        }
    }

    fn build_profile_summary(&self, projection: &ProfileProjection) -> Value {
        let total_prompts_completed: u64 = projection
            .sessions
            .values()
            .map(|s| s.prompts_completed)
            .sum();
        json!({
            "profile_id": projection.profile_id,
            "content_edition": Self::EDITION,
            "symbolic_fixture": true,
            "rubric_points": 0,
            "last_event_seq": projection.last_event_seq,
            "total_events": projection.total_events,
            "session_count": projection.sessions.len(),
            "total_prompts_completed": total_prompts_completed,
            "feedback_submitted": projection.feedback_submitted,
            "lp_evidence": projection.lp_evidence,
        })
    }
}
