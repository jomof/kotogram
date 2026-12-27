use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Current checkpoint serialization schema version.
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Per-LP evidence classification matching Kotogram's non-blanket grading contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    UnaidedCorrect,
    UnaidedError,
    AssistedOrHint,
    ExposedOnly,
    Unobserved,
    AbstainUnseenAlt,
}

/// Single LP evidence observation recorded by the server grader.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LpEvidenceRecord {
    pub lp_id: String,
    pub kind: EvidenceKind,
}

/// Typed append-only learner domain events persisted in the event log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LearnerEventPayload {
    SessionStarted {
        session_id: String,
        content_edition: String,
    },
    PromptAssigned {
        session_id: String,
        prompt_id: String,
        target_lp_ids: Vec<String>,
        is_symbolic_fixture: bool,
    },
    AttemptApplied {
        session_id: String,
        prompt_id: String,
        slot_id: Option<String>,
        accepted: bool,
        display_mask: String,
        evidence: Vec<LpEvidenceRecord>,
    },
    AttemptSubmitted {
        session_id: String,
        prompt_id: String,
        completed: bool,
        display_mask: String,
        evidence: Vec<LpEvidenceRecord>,
    },
    HintIssued {
        session_id: String,
        prompt_id: String,
        hint_level: u32,
    },
    PromptGivenUp {
        session_id: String,
        prompt_id: String,
        evidence: Vec<LpEvidenceRecord>,
    },
    FeedbackSubmitted {
        session_id: String,
        prompt_id: String,
        kind: String,
        ticket_id: String,
        evidence: Vec<LpEvidenceRecord>,
    },
    ProfileReset {
        reason: String,
    },
    /// Typed private command for deterministic replay of opt-in `kg play --preview`
    /// sessions. Stores committed commands only (never raw keystrokes or rubric points).
    PreviewCommand {
        session_id: String,
        pack_sha256: String,
        action: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        argument: Option<String>,
    },
}

/// Immutable envelope persisted in the append-only event log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredEvent {
    pub seq: u64,
    pub profile_id: String,
    pub session_id: String,
    pub session_rev: u64,
    pub request_id: Uuid,
    pub server_timestamp_ms: i64,
    pub content_edition: String,
    pub payload: LearnerEventPayload,
}

/// Append-only command receipt persisted alongside events so idempotency and session
/// revisions can be deterministically reconstructed on full log replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandCommitRecord {
    pub commit_seq: u64,
    pub profile_id: String,
    pub session_id: String,
    pub request_id: Uuid,
    pub method: String,
    pub request_hash: String,
    pub prev_session_rev: u64,
    pub new_session_rev: u64,
    pub event_seqs: Vec<u64>,
    pub server_timestamp_ms: i64,
    pub response_json: serde_json::Value,
}

/// Input to an atomic command commit.
#[derive(Debug, Clone)]
pub struct CommitInput {
    pub profile_id: String,
    pub session_id: String,
    pub request_id: Uuid,
    pub method: String,
    pub request_hash: String,
    pub expected_session_rev: u64,
    pub server_timestamp_ms: i64,
    pub content_edition: String,
    pub events: Vec<LearnerEventPayload>,
    pub response_json: serde_json::Value,
}

/// Whether a commit wrote new events or replayed a cached idempotent result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitStatus {
    Committed,
    IdempotentReplay,
}

/// Outcome returned from [`crate::EventStore::commit_command`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitOutcome {
    pub status: CommitStatus,
    pub session_rev: u64,
    pub event_seqs: Vec<u64>,
    pub response_json: serde_json::Value,
}

/// Materialized projection of a single learner session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionProjection {
    pub session_id: String,
    pub session_rev: u64,
    pub content_edition: String,
    pub active_prompt_id: Option<String>,
    pub active_prompt_is_symbolic: bool,
    pub active_target_lps: Vec<String>,
    pub active_display_mask: Option<String>,
    pub applied_slots: Vec<String>,
    pub hints_used_on_active: u32,
    pub prompts_completed: u64,
    pub given_up_count: u64,
    pub feedback_count: u64,
    pub last_event_seq: u64,
    pub last_updated_ms: i64,
}

/// Cumulative per-LP evidence summary. `unaided_error` is monotonic and never erased by retries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LpEvidenceSummary {
    pub unaided_correct: u64,
    pub unaided_error: u64,
    pub assisted_or_hint: u64,
    pub exposed_only: u64,
    pub unobserved: u64,
    pub abstain_unseen_alt: u64,
    pub last_seen_ms: i64,
}

impl LpEvidenceSummary {
    pub fn record(&mut self, kind: EvidenceKind, timestamp_ms: i64) {
        match kind {
            EvidenceKind::UnaidedCorrect => self.unaided_correct += 1,
            EvidenceKind::UnaidedError => self.unaided_error += 1,
            EvidenceKind::AssistedOrHint => self.assisted_or_hint += 1,
            EvidenceKind::ExposedOnly => self.exposed_only += 1,
            EvidenceKind::Unobserved => self.unobserved += 1,
            EvidenceKind::AbstainUnseenAlt => self.abstain_unseen_alt += 1,
        }
        if timestamp_ms > self.last_seen_ms {
            self.last_seen_ms = timestamp_ms;
        }
    }
}

/// Materialized projection of a learner profile reconstructed strictly from events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileProjection {
    pub profile_id: String,
    pub last_event_seq: u64,
    pub total_events: u64,
    pub sessions: BTreeMap<String, SessionProjection>,
    pub lp_evidence: BTreeMap<String, LpEvidenceSummary>,
    pub feedback_submitted: u64,
    pub reset_count: u64,
}

impl ProfileProjection {
    pub fn empty(profile_id: impl Into<String>) -> Self {
        Self {
            profile_id: profile_id.into(),
            last_event_seq: 0,
            total_events: 0,
            sessions: BTreeMap::new(),
            lp_evidence: BTreeMap::new(),
            feedback_submitted: 0,
            reset_count: 0,
        }
    }

    /// Deterministically fold one stored event into the projection.
    pub fn apply_event(&mut self, event: &StoredEvent) {
        self.last_event_seq = event.seq;
        self.total_events += 1;

        match &event.payload {
            LearnerEventPayload::SessionStarted {
                session_id,
                content_edition,
            } => {
                let sess = self.session_entry(session_id, event);
                sess.content_edition = content_edition.clone();
            }
            LearnerEventPayload::PromptAssigned {
                session_id,
                prompt_id,
                target_lp_ids,
                is_symbolic_fixture,
            } => {
                let sess = self.session_entry(session_id, event);
                sess.active_prompt_id = Some(prompt_id.clone());
                sess.active_prompt_is_symbolic = *is_symbolic_fixture;
                sess.active_target_lps = target_lp_ids.clone();
                sess.active_display_mask = None;
                sess.applied_slots.clear();
                sess.hints_used_on_active = 0;
            }
            LearnerEventPayload::AttemptApplied {
                session_id,
                prompt_id: _,
                slot_id,
                accepted,
                display_mask,
                evidence,
            } => {
                {
                    let sess = self.session_entry(session_id, event);
                    sess.active_display_mask = Some(display_mask.clone());
                    if *accepted
                        && let Some(slot) = slot_id
                        && !sess.applied_slots.contains(slot)
                    {
                        sess.applied_slots.push(slot.clone());
                    }
                }
                self.record_evidence(evidence, event.server_timestamp_ms);
            }
            LearnerEventPayload::AttemptSubmitted {
                session_id,
                prompt_id: _,
                completed,
                display_mask,
                evidence,
            } => {
                {
                    let sess = self.session_entry(session_id, event);
                    sess.active_display_mask = Some(display_mask.clone());
                    if *completed {
                        sess.prompts_completed += 1;
                        sess.active_prompt_id = None;
                        sess.active_target_lps.clear();
                        sess.applied_slots.clear();
                        sess.hints_used_on_active = 0;
                    }
                }
                self.record_evidence(evidence, event.server_timestamp_ms);
            }
            LearnerEventPayload::HintIssued {
                session_id,
                prompt_id: _,
                hint_level,
            } => {
                let sess = self.session_entry(session_id, event);
                sess.hints_used_on_active = (*hint_level).max(sess.hints_used_on_active + 1);
            }
            LearnerEventPayload::PromptGivenUp {
                session_id,
                prompt_id: _,
                evidence,
            } => {
                {
                    let sess = self.session_entry(session_id, event);
                    sess.given_up_count += 1;
                    sess.active_prompt_id = None;
                    sess.active_target_lps.clear();
                    sess.active_display_mask = None;
                    sess.applied_slots.clear();
                    sess.hints_used_on_active = 0;
                }
                self.record_evidence(evidence, event.server_timestamp_ms);
            }
            LearnerEventPayload::FeedbackSubmitted {
                session_id,
                prompt_id: _,
                kind: _,
                ticket_id: _,
                evidence,
            } => {
                {
                    let sess = self.session_entry(session_id, event);
                    sess.feedback_count += 1;
                }
                self.feedback_submitted += 1;
                self.record_evidence(evidence, event.server_timestamp_ms);
            }
            LearnerEventPayload::ProfileReset { reason: _ } => {
                self.sessions.clear();
                self.lp_evidence.clear();
                self.feedback_submitted = 0;
                self.reset_count += 1;
            }
            LearnerEventPayload::PreviewCommand {
                session_id,
                pack_sha256: _,
                action: _,
                argument: _,
            } => {
                let _ = self.session_entry(session_id, event);
            }
        }
    }

    fn session_entry(&mut self, session_id: &str, event: &StoredEvent) -> &mut SessionProjection {
        let entry = self
            .sessions
            .entry(session_id.to_owned())
            .or_insert_with(|| SessionProjection {
                session_id: session_id.to_owned(),
                content_edition: event.content_edition.clone(),
                ..Default::default()
            });
        entry.session_rev = event.session_rev;
        entry.last_event_seq = event.seq;
        entry.last_updated_ms = event.server_timestamp_ms;
        entry
    }

    fn record_evidence(&mut self, records: &[LpEvidenceRecord], timestamp_ms: i64) {
        for rec in records {
            self.lp_evidence
                .entry(rec.lp_id.clone())
                .or_default()
                .record(rec.kind, timestamp_ms);
        }
    }
}

/// Persisted snapshot of [`ProfileProjection`] at a specific `checkpoint_event_seq`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub schema_version: u32,
    pub profile_id: String,
    pub checkpoint_event_seq: u64,
    pub projection: ProfileProjection,
}

/// Complete privacy export bundle for a single learner profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileExport {
    pub schema: String,
    pub profile_id: String,
    pub projection: ProfileProjection,
    pub events: Vec<StoredEvent>,
    pub command_commits: Vec<CommandCommitRecord>,
}

/// Compute a canonical, key-order-independent SHA-256 fingerprint for an RPC method + params.
pub fn request_fingerprint(method: &str, params: &serde_json::Value) -> String {
    let canonical = canonicalize_json(params);
    let encoded = serde_json::to_vec(&canonical).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(method.as_bytes());
    hasher.update(b"\0");
    hasher.update(&encoded);
    hex::encode(hasher.finalize())
}

fn canonicalize_json(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonicalize_json).collect())
        }
        other => other.clone(),
    }
}
