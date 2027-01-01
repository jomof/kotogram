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

/// Baseline minimum step ceiling for small fixtures and unit tests.
pub const DEFAULT_MIN_MAX_STEPS: usize = 2_000;
/// Default consecutive zero-progress cycles before declaring a stall deadlock.
pub const DEFAULT_MAX_STALLED_CYCLES: usize = 24;

/// Computes a dynamic `max_steps` ceiling scaled to pack LP and slot complexity,
/// keeping the `2_000` floor for small fixtures while giving comfortable headroom
/// from `242`-LP preview packs through `1,500+`-LP full editions.
pub fn scaled_max_steps(total_lps: usize, total_pack_slots: usize) -> usize {
    DEFAULT_MIN_MAX_STEPS.max(
        total_lps
            .saturating_mul(24)
            .saturating_add(total_pack_slots.saturating_mul(4)),
    )
}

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
            max_steps: DEFAULT_MIN_MAX_STEPS,
            max_stalled_cycles: DEFAULT_MAX_STALLED_CYCLES,
        }
    }

    /// Creates a configuration whose `max_steps` ceiling scales dynamically with pack LP and slot counts.
    pub fn for_pack(
        fixture_name: impl Into<String>,
        mode: SimMode,
        seed: u64,
        total_lps: usize,
        total_pack_slots: usize,
    ) -> Self {
        Self {
            max_steps: scaled_max_steps(total_lps, total_pack_slots),
            ..Self::new(fixture_name, mode, seed)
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
    let mut consolidation_day: Option<u64> = None;
    let mut last_stalled_day: Option<u64> = None;
    let mut same_day_consolidation_steps = 0usize;
    let max_same_day_consolidation_steps = cfg.max_stalled_cycles.saturating_mul(16).max(512);

    let initial_oracle = backend.oracle_snapshot();
    let effective_max_steps = if cfg.max_steps == DEFAULT_MIN_MAX_STEPS {
        // Scale unmodified `PrivilegedConfig::new` defaults with LP count while honoring
        // explicit caller overrides (both smaller timeout ceilings and `for_pack` budgets).
        DEFAULT_MIN_MAX_STEPS.max(initial_oracle.total_lps.saturating_mul(64))
    } else {
        cfg.max_steps
    };
    let mut prev_progress = (
        initial_oracle.introduced_lps.len(),
        backend.bounded_review_progress(),
        initial_oracle.durable_lps.len(),
    );

    while step < effective_max_steps {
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
                let target = backend
                    .oracle_next_ready_secs()
                    .unwrap_or_else(|| clock.now_secs() + SECONDS_PER_DAY);
                let day_before = clock.now_secs() / SECONDS_PER_DAY;
                let next_secs = target.max(clock.now_secs() + 60);
                clock.advance_to(next_secs);
                let _ = backend.advance_clock(clock.now_secs());
                let day_after = clock.now_secs() / SECONDS_PER_DAY;
                if reason == "early_consolidation_caught_up" {
                    if consolidation_day == Some(day_before) {
                        same_day_consolidation_steps += 1;
                    } else {
                        consolidation_day = Some(day_before);
                        same_day_consolidation_steps = 1;
                        if last_stalled_day != Some(day_before) {
                            stalled_cycles += 1;
                            last_stalled_day = Some(day_before);
                        }
                    }
                    if day_after > day_before {
                        consolidation_day = None;
                        same_day_consolidation_steps = 0;
                    }
                } else {
                    consolidation_day = None;
                    same_day_consolidation_steps = 0;
                    stalled_cycles += 1;
                    last_stalled_day = Some(day_before);
                }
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
                let answers = backend.oracle_active_optimal_inputs();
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
                let (introduced_count, durable_count) = backend.oracle_progress_counts();
                let cur_progress = (
                    introduced_count,
                    backend.bounded_review_progress(),
                    durable_count,
                );
                let made_progress = cur_progress.0 > prev_progress.0
                    || cur_progress.1 > prev_progress.1
                    || cur_progress.2 > prev_progress.2;
                if made_progress {
                    prev_progress = (
                        prev_progress.0.max(cur_progress.0),
                        prev_progress.1.max(cur_progress.1),
                        prev_progress.2.max(cur_progress.2),
                    );
                    stalled_cycles = 0;
                    consolidation_day = None;
                    last_stalled_day = None;
                    same_day_consolidation_steps = 0;
                    // Small realistic pause between items.
                    clock.advance(60);
                } else {
                    let cur_day = clock.now_secs() / SECONDS_PER_DAY;
                    if consolidation_day == Some(cur_day)
                        && view
                            .surface
                            .as_ref()
                            .is_some_and(|s| s.mode == PreviewDealMode::Review)
                    {
                        same_day_consolidation_steps += 1;
                    } else {
                        consolidation_day = None;
                        same_day_consolidation_steps = 0;
                        stalled_cycles += 1;
                        last_stalled_day = Some(cur_day);
                    }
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
                    } else if let Some(next_ready) = backend.oracle_next_ready_secs() {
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

        if stalled_cycles >= cfg.max_stalled_cycles
            || same_day_consolidation_steps >= max_same_day_consolidation_steps
        {
            let oracle = backend.oracle_snapshot();
            let diagnoses = backend.diagnose_blockers();
            let blocked: Vec<_> = oracle
                .all_lp_ids
                .iter()
                .filter(|id| !oracle.durable_lps.contains(id))
                .cloned()
                .collect();
            let stall_reason = if stalled_cycles >= cfg.max_stalled_cycles {
                format!("stalled_no_progress_after_{stalled_cycles}_cycles")
            } else {
                format!(
                    "stalled_no_progress_after_{same_day_consolidation_steps}_same_day_consolidation_cycles"
                )
            };
            let repro = build_minimal_repro(
                cfg,
                clock.now_secs(),
                stall_reason,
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
            format!("max_steps_exceeded_{effective_max_steps}"),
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
