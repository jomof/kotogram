//! Privileged Coverage Harness (proves reachability / no-deadlock from zero).
//!
//! Governance notice:
//! - Uses `PrivilegedOracle` to supply optimal answers ONLY to verify graph, corpus,
//!   and scheduler reachability from zero without deadlocks.
//! - **Does NOT prove human learning or scheduler efficacy.**

use crate::clock::{VirtualClock, SECONDS_PER_DAY};
use crate::protocol::{
    CommandRecord, PreviewDealMode, PrivilegedOracle, RequestIdGen, RpcError, SessionNextResult,
    SessionRev, SimBackend, SimMode,
};
use crate::telemetry::{DeadlockReproducer, RunTelemetry};

/// Configuration for a privileged coverage run.
#[derive(Debug, Clone)]
pub struct PrivilegedConfig {
    pub seed: u64,
    pub mode: SimMode,
    pub fixture_name: String,
    pub max_steps: usize,
    pub max_stalled_cycles: usize,
}

impl PrivilegedConfig {
    pub fn new(fixture_name: impl Into<String>, mode: SimMode, seed: u64) -> Self {
        Self {
            seed,
            mode,
            fixture_name: fixture_name.into(),
            max_steps: 2_000,
            max_stalled_cycles: 24,
        }
    }
}

/// Runs the Privileged Coverage Harness against any `SimBackend + PrivilegedOracle`.
pub fn run_privileged_coverage<B: SimBackend + PrivilegedOracle>(
    backend: &mut B,
    cfg: &PrivilegedConfig,
) -> RunTelemetry {
    let mut clock = VirtualClock::new(0);
    let mut ids = RequestIdGen::new(cfg.seed ^ 0xA5A5_5A5A);
    let mut rev = SessionRev(0);
    let mut trace: Vec<CommandRecord> = Vec::new();
    let mut step = 0usize;
    let mut stalled_cycles = 0usize;
    let mut prev_progress = (0usize, 0usize);

    while step < cfg.max_steps {
        step += 1;
        let req = ids.next_id();
        let next_res = backend.session_next(&req, rev);
        match next_res {
            Err(RpcError::MisconfiguredEmptyCorpus(msg)) => {
                trace.push(CommandRecord {
                    step,
                    now_secs: clock.now_secs(),
                    method: "session.next".to_string(),
                    req_id: req.0,
                    expected_rev: rev.0,
                    arg: None,
                    outcome: format!("error:misconfigured_empty_corpus:{msg}"),
                });
                let oracle = backend.oracle_snapshot();
                let diagnoses = backend.diagnose_blockers();
                let repro = build_minimal_repro(
                    cfg,
                    clock.now_secs(),
                    format!("misconfigured_empty_corpus: {msg}"),
                    &oracle.introduced_lps,
                    &oracle
                        .all_lp_ids
                        .iter()
                        .filter(|id| !oracle.introduced_lps.contains(id))
                        .cloned()
                        .collect::<Vec<_>>(),
                    diagnoses,
                    &trace,
                );
                return RunTelemetry {
                    harness: "privileged_coverage".to_string(),
                    fixture_name: cfg.fixture_name.clone(),
                    mode: cfg.mode.as_str().to_string(),
                    regime: None,
                    seed: cfg.seed,
                    completed: false,
                    final_clock_secs: clock.now_secs(),
                    steps_executed: step as u64,
                    stages: oracle.stage_snapshot,
                    blind_behavior: None,
                    deadlock: Some(repro),
                };
            }
            Err(err) => {
                trace.push(CommandRecord {
                    step,
                    now_secs: clock.now_secs(),
                    method: "session.next".to_string(),
                    req_id: req.0,
                    expected_rev: rev.0,
                    arg: None,
                    outcome: format!("error:{err}"),
                });
                let oracle = backend.oracle_snapshot();
                let diagnoses = backend.diagnose_blockers();
                let blocked = oracle
                    .all_lp_ids
                    .iter()
                    .filter(|id| !oracle.introduced_lps.contains(id))
                    .cloned()
                    .collect::<Vec<_>>();
                let repro = build_minimal_repro(
                    cfg,
                    clock.now_secs(),
                    format!("rpc_error: {err}"),
                    &oracle.introduced_lps,
                    &blocked,
                    diagnoses,
                    &trace,
                );
                return RunTelemetry {
                    harness: "privileged_coverage".to_string(),
                    fixture_name: cfg.fixture_name.clone(),
                    mode: cfg.mode.as_str().to_string(),
                    regime: None,
                    seed: cfg.seed,
                    completed: false,
                    final_clock_secs: clock.now_secs(),
                    steps_executed: step as u64,
                    stages: oracle.stage_snapshot,
                    blind_behavior: None,
                    deadlock: Some(repro),
                };
            }
            Ok((_, SessionNextResult::SessionComplete { .. })) => {
                let oracle = backend.oracle_snapshot();
                return RunTelemetry {
                    harness: "privileged_coverage".to_string(),
                    fixture_name: cfg.fixture_name.clone(),
                    mode: cfg.mode.as_str().to_string(),
                    regime: None,
                    seed: cfg.seed,
                    completed: true,
                    final_clock_secs: clock.now_secs(),
                    steps_executed: step as u64,
                    stages: oracle.stage_snapshot,
                    blind_behavior: None,
                    deadlock: None,
                };
            }
            Ok((
                new_rev,
                SessionNextResult::Deadlock {
                    reason,
                    blocker_lps,
                },
            )) => {
                rev = new_rev;
                trace.push(CommandRecord {
                    step,
                    now_secs: clock.now_secs(),
                    method: "session.next".to_string(),
                    req_id: req.0,
                    expected_rev: rev.0.saturating_sub(1),
                    arg: None,
                    outcome: format!("deadlock:{reason}"),
                });
                let oracle = backend.oracle_snapshot();
                let diagnoses = backend.diagnose_blockers();
                let repro = build_minimal_repro(
                    cfg,
                    clock.now_secs(),
                    reason,
                    &oracle.introduced_lps,
                    &blocker_lps,
                    diagnoses,
                    &trace,
                );
                return RunTelemetry {
                    harness: "privileged_coverage".to_string(),
                    fixture_name: cfg.fixture_name.clone(),
                    mode: cfg.mode.as_str().to_string(),
                    regime: None,
                    seed: cfg.seed,
                    completed: false,
                    final_clock_secs: clock.now_secs(),
                    steps_executed: step as u64,
                    stages: oracle.stage_snapshot,
                    blind_behavior: None,
                    deadlock: Some(repro),
                };
            }
            Ok((new_rev, SessionNextResult::IdleNoContent { reason, .. })) => {
                rev = new_rev;
                trace.push(CommandRecord {
                    step,
                    now_secs: clock.now_secs(),
                    method: "session.next".to_string(),
                    req_id: req.0,
                    expected_rev: rev.0.saturating_sub(1),
                    arg: None,
                    outcome: format!("idle:{reason}"),
                });
                let oracle = backend.oracle_snapshot();
                let target = oracle
                    .next_ready_secs
                    .unwrap_or_else(|| clock.now_secs() + SECONDS_PER_DAY);
                let next_secs = target.max(clock.now_secs() + 60);
                clock.advance_to(next_secs);
                let _ = backend.advance_clock(clock.now_secs());
                stalled_cycles += 1;
            }
            Ok((new_rev, SessionNextResult::Prompt(view))) => {
                rev = new_rev;
                trace.push(CommandRecord {
                    step,
                    now_secs: clock.now_secs(),
                    method: "session.next".to_string(),
                    req_id: req.0,
                    expected_rev: rev.0.saturating_sub(1),
                    arg: None,
                    outcome: format!("prompt:{}", view.prompt_id),
                });

                // Submit optimal answers supplied strictly by the PrivilegedOracle.
                let answers = backend.oracle_snapshot().active_optimal_inputs;
                for ans in answers {
                    step += 1;
                    let sub_req = ids.next_id();
                    match backend.attempt_submit(&sub_req, rev, &ans) {
                        Ok((nr, fb)) => {
                            trace.push(CommandRecord {
                                step,
                                now_secs: clock.now_secs(),
                                method: "attempt.submit".to_string(),
                                req_id: sub_req.0,
                                expected_rev: rev.0,
                                arg: Some(ans),
                                outcome: if fb.completed {
                                    "completed".to_string()
                                } else {
                                    "accepted".to_string()
                                },
                            });
                            rev = nr;
                            if fb.completed {
                                break;
                            }
                        }
                        Err(err) => {
                            trace.push(CommandRecord {
                                step,
                                now_secs: clock.now_secs(),
                                method: "attempt.submit".to_string(),
                                req_id: sub_req.0,
                                expected_rev: rev.0,
                                arg: Some(ans),
                                outcome: format!("error:{err}"),
                            });
                            break;
                        }
                    }
                }

                // Advance virtual clock realistically to the next pending ticket or review window
                // (never force-skipping into invalid future states).
                let oracle = backend.oracle_snapshot();
                let cur_progress = (oracle.introduced_lps.len(), oracle.durable_lps.len());
                if cur_progress > prev_progress {
                    prev_progress = cur_progress;
                    stalled_cycles = 0;
                    // Small realistic pause between items.
                    clock.advance(60);
                } else {
                    stalled_cycles += 1;
                    let is_scheduled_preview = view
                        .surface
                        .as_ref()
                        .is_some_and(|s| s.mode != PreviewDealMode::Optional);
                    if is_scheduled_preview {
                        // A non-optional preview prompt indicates active scheduled work (with
                        // unseen LPs potentially waiting behind a due review). Advance by a
                        // short pause and let `IdleNoContent` trigger jumps to `next_ready_secs`
                        // so unseen LPs are never starved across review windows.
                        clock.advance(60);
                    } else if let Some(next_ready) = oracle.next_ready_secs {
                        if next_ready > clock.now_secs() {
                            clock.advance_to(next_ready);
                        } else {
                            clock.advance(SECONDS_PER_DAY / 4);
                        }
                    } else {
                        clock.advance(SECONDS_PER_DAY / 4);
                    }
                }
                let _ = backend.advance_clock(clock.now_secs());
            }
        }

        if stalled_cycles >= cfg.max_stalled_cycles {
            let oracle = backend.oracle_snapshot();
            let diagnoses = backend.diagnose_blockers();
            let blocked: Vec<_> = oracle
                .all_lp_ids
                .iter()
                .filter(|id| !oracle.durable_lps.contains(id))
                .cloned()
                .collect();
            let repro = build_minimal_repro(
                cfg,
                clock.now_secs(),
                format!("stalled_no_progress_after_{stalled_cycles}_cycles"),
                &oracle.introduced_lps,
                &blocked,
                diagnoses,
                &trace,
            );
            return RunTelemetry {
                harness: "privileged_coverage".to_string(),
                fixture_name: cfg.fixture_name.clone(),
                mode: cfg.mode.as_str().to_string(),
                regime: None,
                seed: cfg.seed,
                completed: false,
                final_clock_secs: clock.now_secs(),
                steps_executed: step as u64,
                stages: oracle.stage_snapshot,
                blind_behavior: None,
                deadlock: Some(repro),
            };
        }
    }

    let oracle = backend.oracle_snapshot();
    let diagnoses = backend.diagnose_blockers();
    let blocked: Vec<_> = oracle
        .all_lp_ids
        .iter()
        .filter(|id| !oracle.durable_lps.contains(id))
        .cloned()
        .collect();
    RunTelemetry {
        harness: "privileged_coverage".to_string(),
        fixture_name: cfg.fixture_name.clone(),
        mode: cfg.mode.as_str().to_string(),
        regime: None,
        seed: cfg.seed,
        completed: false,
        final_clock_secs: clock.now_secs(),
        steps_executed: step as u64,
        stages: oracle.stage_snapshot,
        blind_behavior: None,
        deadlock: Some(build_minimal_repro(
            cfg,
            clock.now_secs(),
            format!("max_steps_exceeded_{}", cfg.max_steps),
            &oracle.introduced_lps,
            &blocked,
            diagnoses,
            &trace,
        )),
    }
}

/// Keeps the minimal reproducing command window (all unique state transitions leading to failure,
/// trimmed of repetitive idle polling loops).
fn build_minimal_repro(
    cfg: &PrivilegedConfig,
    failed_at_secs: u64,
    reason: String,
    reachable_lps: &[crate::protocol::LpId],
    blocked_lps: &[crate::protocol::LpId],
    diagnoses: Vec<crate::protocol::BlockerDiagnosis>,
    trace: &[CommandRecord],
) -> DeadlockReproducer {
    let mut minimal = Vec::new();
    let mut last_outcome = String::new();
    for rec in trace {
        let is_repeat_idle = rec.outcome.starts_with("idle:") && rec.outcome == last_outcome;
        if !is_repeat_idle {
            minimal.push(rec.clone());
            last_outcome = rec.outcome.clone();
        }
    }
    if minimal.len() > 24 {
        let keep = minimal.len() - 24;
        minimal = minimal.into_iter().skip(keep).collect();
    }
    DeadlockReproducer {
        fixture_name: cfg.fixture_name.clone(),
        mode: cfg.mode.as_str().to_string(),
        seed: cfg.seed,
        failed_at_secs,
        reason,
        reachable_lps: reachable_lps.to_vec(),
        blocked_lps: blocked_lps.to_vec(),
        diagnoses,
        minimal_commands: minimal,
    }
}
