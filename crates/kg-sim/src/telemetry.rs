//! JSON telemetry and minimal deadlock reproducer types.

use crate::json::JsonValue;
use crate::protocol::{BlockerDiagnosis, CommandRecord, LpId, OracleStageSnapshot, StageCounts};

/// Explicit epistemic disclaimer attached to every emitted JSON report.
pub const EPISTEMIC_DISCLAIMER: &str =
    "symbolic_fixture simulation ONLY (0 rubric points): stress-tests invariants, \
     reachability, failure modes, and telemetry; NOT empirical evidence of human learning \
     or scheduler efficacy.";

/// Exact minimal deadlock reproducer artifact suitable for CI regression tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeadlockReproducer {
    pub fixture_name: String,
    pub mode: String,
    pub seed: u64,
    pub failed_at_secs: u64,
    pub reason: String,
    pub reachable_lps: Vec<LpId>,
    pub blocked_lps: Vec<LpId>,
    pub diagnoses: Vec<BlockerDiagnosis>,
    /// Minimal suffix/prefix of RPC commands sufficient to reproduce the blocker.
    pub minimal_commands: Vec<CommandRecord>,
}

impl DeadlockReproducer {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("schema", JsonValue::s("kg-sim-deadlock-repro/v1")),
            ("fixture_marker", JsonValue::s("symbolic_fixture")),
            ("rubric_points", JsonValue::Uint(0)),
            ("fixture_name", JsonValue::s(&self.fixture_name)),
            ("mode", JsonValue::s(&self.mode)),
            ("seed", JsonValue::Uint(self.seed)),
            ("failed_at_secs", JsonValue::Uint(self.failed_at_secs)),
            ("reason", JsonValue::s(&self.reason)),
            (
                "reachable_lps",
                JsonValue::Array(
                    self.reachable_lps
                        .iter()
                        .map(|id| JsonValue::s(&id.0))
                        .collect(),
                ),
            ),
            (
                "blocked_lps",
                JsonValue::Array(
                    self.blocked_lps
                        .iter()
                        .map(|id| JsonValue::s(&id.0))
                        .collect(),
                ),
            ),
            (
                "diagnoses",
                JsonValue::Array(
                    self.diagnoses
                        .iter()
                        .map(|d| {
                            JsonValue::obj(vec![
                                ("lp_id", JsonValue::s(&d.lp_id.0)),
                                ("reason", JsonValue::s(&d.reason)),
                                (
                                    "related_lps",
                                    JsonValue::Array(
                                        d.related_lps.iter().map(|r| JsonValue::s(&r.0)).collect(),
                                    ),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "minimal_commands",
                JsonValue::Array(
                    self.minimal_commands
                        .iter()
                        .map(|c| {
                            JsonValue::obj(vec![
                                ("step", JsonValue::Uint(c.step as u64)),
                                ("now_secs", JsonValue::Uint(c.now_secs)),
                                ("method", JsonValue::s(&c.method)),
                                ("req_id", JsonValue::s(&c.req_id)),
                                ("expected_rev", JsonValue::Uint(c.expected_rev)),
                                (
                                    "arg",
                                    match &c.arg {
                                        Some(a) => JsonValue::s(a),
                                        None => JsonValue::Null,
                                    },
                                ),
                                ("outcome", JsonValue::s(&c.outcome)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

/// Blind-side behavioral counters (no oracle data mixed in).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlindBehaviorCounters {
    pub sessions_completed: u64,
    pub total_turns: u64,
    pub active_seconds: u64,
    pub typos_injected: u64,
    pub confusable_swaps_injected: u64,
    pub forgetting_lapses: u64,
    pub context_penalties_triggered: u64,
    pub hints_requested: u64,
    pub give_ups: u64,
    pub challenge_unseen_alt_sent: u64,
    pub weekend_sessions: u64,
    pub cram_sessions: u64,
    pub dropout_returns: u64,
}

/// Telemetry for one simulation run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunTelemetry {
    pub harness: String,
    pub fixture_name: String,
    pub mode: String,
    pub regime: Option<String>,
    pub seed: u64,
    pub completed: bool,
    pub final_clock_secs: u64,
    pub steps_executed: u64,
    pub stages: OracleStageSnapshot,
    pub blind_behavior: Option<BlindBehaviorCounters>,
    pub deadlock: Option<DeadlockReproducer>,
}

impl RunTelemetry {
    pub fn to_json(&self) -> JsonValue {
        let mut fields = vec![
            ("harness", JsonValue::s(&self.harness)),
            ("fixture_name", JsonValue::s(&self.fixture_name)),
            ("mode", JsonValue::s(&self.mode)),
            (
                "regime",
                match &self.regime {
                    Some(r) => JsonValue::s(r),
                    None => JsonValue::Null,
                },
            ),
            ("seed", JsonValue::Uint(self.seed)),
            ("completed", JsonValue::Bool(self.completed)),
            ("final_clock_secs", JsonValue::Uint(self.final_clock_secs)),
            ("steps_executed", JsonValue::Uint(self.steps_executed)),
            ("stratified", stage_snapshot_to_json(&self.stages)),
            (
                "counters",
                JsonValue::obj(vec![
                    (
                        "corpus_tickets_enqueued",
                        JsonValue::Uint(self.stages.corpus_tickets_enqueued),
                    ),
                    (
                        "corpus_tickets_promoted",
                        JsonValue::Uint(self.stages.corpus_tickets_promoted),
                    ),
                    (
                        "corpus_fallback_serves",
                        JsonValue::Uint(self.stages.corpus_fallback_serves),
                    ),
                    (
                        "duplicate_req_replays",
                        JsonValue::Uint(self.stages.duplicate_req_replays),
                    ),
                    (
                        "duplicate_slot_noops",
                        JsonValue::Uint(self.stages.duplicate_slot_noops),
                    ),
                    (
                        "register_mismatches",
                        JsonValue::Uint(self.stages.register_mismatches),
                    ),
                    (
                        "lone_fragment_rejects",
                        JsonValue::Uint(self.stages.lone_fragment_rejects),
                    ),
                    (
                        "debt_damping_pauses",
                        JsonValue::Uint(self.stages.debt_damping_pauses),
                    ),
                    ("idle_cues", JsonValue::Uint(self.stages.idle_cues)),
                    (
                        "good_stopping_cues",
                        JsonValue::Uint(self.stages.good_stopping_cues),
                    ),
                ]),
            ),
        ];

        if let Some(ref bb) = self.blind_behavior {
            fields.push((
                "blind_behavior",
                JsonValue::obj(vec![
                    ("sessions_completed", JsonValue::Uint(bb.sessions_completed)),
                    ("total_turns", JsonValue::Uint(bb.total_turns)),
                    ("active_seconds", JsonValue::Uint(bb.active_seconds)),
                    ("typos_injected", JsonValue::Uint(bb.typos_injected)),
                    (
                        "confusable_swaps_injected",
                        JsonValue::Uint(bb.confusable_swaps_injected),
                    ),
                    ("forgetting_lapses", JsonValue::Uint(bb.forgetting_lapses)),
                    (
                        "context_penalties_triggered",
                        JsonValue::Uint(bb.context_penalties_triggered),
                    ),
                    ("hints_requested", JsonValue::Uint(bb.hints_requested)),
                    ("give_ups", JsonValue::Uint(bb.give_ups)),
                    (
                        "challenge_unseen_alt_sent",
                        JsonValue::Uint(bb.challenge_unseen_alt_sent),
                    ),
                    ("weekend_sessions", JsonValue::Uint(bb.weekend_sessions)),
                    ("cram_sessions", JsonValue::Uint(bb.cram_sessions)),
                    ("dropout_returns", JsonValue::Uint(bb.dropout_returns)),
                ]),
            ));
        } else {
            fields.push(("blind_behavior", JsonValue::Null));
        }

        fields.push((
            "deadlock",
            match &self.deadlock {
                Some(d) => d.to_json(),
                None => JsonValue::Null,
            },
        ));

        JsonValue::obj(fields)
    }
}

fn stage_counts_to_json(c: &StageCounts) -> JsonValue {
    JsonValue::obj(vec![
        ("intro", JsonValue::Uint(c.intro)),
        ("first_attempt_ok", JsonValue::Uint(c.first_attempt_ok)),
        ("first_attempt_err", JsonValue::Uint(c.first_attempt_err)),
        ("assisted", JsonValue::Uint(c.assisted)),
        (
            "unaided_delayed_transfer_ok",
            JsonValue::Uint(c.unaided_delayed_transfer_ok),
        ),
        (
            "unaided_delayed_transfer_err",
            JsonValue::Uint(c.unaided_delayed_transfer_err),
        ),
        ("abstain_unseen_alt", JsonValue::Uint(c.abstain_unseen_alt)),
        ("reached_lps", JsonValue::Uint(c.reached_lps as u64)),
        ("durable_lps", JsonValue::Uint(c.durable_lps as u64)),
        ("total_lps", JsonValue::Uint(c.total_lps as u64)),
    ])
}

fn stage_snapshot_to_json(s: &OracleStageSnapshot) -> JsonValue {
    JsonValue::obj(vec![
        ("grammar", stage_counts_to_json(&s.grammar)),
        ("vocab", stage_counts_to_json(&s.vocab)),
        ("tail", stage_counts_to_json(&s.tail)),
    ])
}

/// Aggregated multi-seed report emitted by the deterministic driver.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiRunReport {
    pub seeds: Vec<u64>,
    pub runs: Vec<RunTelemetry>,
}

impl MultiRunReport {
    pub fn to_json(&self) -> JsonValue {
        let deadlocks = self.runs.iter().filter(|r| r.deadlock.is_some()).count() as u64;
        JsonValue::obj(vec![
            ("schema", JsonValue::s("kg-sim-report/v1")),
            ("fixture_marker", JsonValue::s("symbolic_fixture")),
            ("rubric_points", JsonValue::Uint(0)),
            ("epistemic_disclaimer", JsonValue::s(EPISTEMIC_DISCLAIMER)),
            (
                "seeds",
                JsonValue::Array(self.seeds.iter().map(|s| JsonValue::Uint(*s)).collect()),
            ),
            ("run_count", JsonValue::Uint(self.runs.len() as u64)),
            ("deadlock_count", JsonValue::Uint(deadlocks)),
            (
                "runs",
                JsonValue::Array(self.runs.iter().map(RunTelemetry::to_json).collect()),
            ),
        ])
    }
}
