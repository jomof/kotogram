//! Deterministic fixed-seed multi-run simulation driver.

use crate::blind_learner::{run_blind_learner, BlindLearnerParams};
use crate::clock::AttendanceRegime;
use crate::fixtures::{
    chain_and_tail_fixture, cross_level_smoke_fixture, forced_cycle_deadlock_fixture,
};
use crate::mock_backend::MockBackend;
use crate::privileged::{run_privileged_coverage, PrivilegedConfig};
use crate::protocol::{PrivilegedOracle, SimMode};
use crate::telemetry::{DeadlockReproducer, MultiRunReport, RunTelemetry};

/// Default fixed seeds (`>= 5` per scorecard Row 7 provisional bar).
pub const DEFAULT_SEEDS: &[u64] = &[101, 202, 303, 404, 505];

/// Runs the standard symbolic benchmark suite across multiple fixed seeds and modes:
/// - Privileged Coverage Harness on `cross_level_smoke` and `chain_and_tail` (`FrozenOffline` & `CorpusGrowth`)
/// - Blind Imperfect Learner across all provided `seeds` and diverse attendance regimes.
pub fn run_multi_seed_suite(seeds: &[u64], modes: &[SimMode]) -> MultiRunReport {
    let mut runs = Vec::new();
    let regimes = [
        AttendanceRegime::Regular5m,
        AttendanceRegime::WeekendHeavy,
        AttendanceRegime::MarathonCram,
        AttendanceRegime::Dropout {
            gap_start_day: 7,
            gap_days: 7,
        },
        AttendanceRegime::MixedRealistic,
    ];

    for &mode in modes {
        // 1. Privileged coverage checks (seed 0 baseline per mode).
        let smoke_fixture = cross_level_smoke_fixture();
        let mut smoke_backend = MockBackend::new(smoke_fixture.clone(), mode);
        let smoke_cfg = PrivilegedConfig::new(
            smoke_fixture.name,
            mode,
            seeds.first().copied().unwrap_or(101),
        );
        runs.push(run_privileged_coverage(&mut smoke_backend, &smoke_cfg));

        let staged = mode == SimMode::CorpusGrowth;
        let chain_fixture = chain_and_tail_fixture(staged);
        let mut chain_backend = MockBackend::new(chain_fixture.clone(), mode);
        let chain_cfg = PrivilegedConfig::new(
            chain_fixture.name,
            mode,
            seeds.first().copied().unwrap_or(101),
        );
        runs.push(run_privileged_coverage(&mut chain_backend, &chain_cfg));

        // 2. Blind imperfect learner runs across all fixed seeds.
        for (idx, &seed) in seeds.iter().enumerate() {
            let regime = regimes[idx % regimes.len()];
            let fx = chain_and_tail_fixture(staged);
            let mut backend = MockBackend::new(fx.clone(), mode);
            let params = BlindLearnerParams {
                regime,
                total_days: 35,
                ..BlindLearnerParams::default()
            };
            let outcome = run_blind_learner(&mut backend, seed, &params);
            let oracle = backend.oracle_snapshot();
            let deadlock = outcome.error_or_deadlock.map(|reason| DeadlockReproducer {
                fixture_name: fx.name.clone(),
                mode: mode.as_str().to_string(),
                seed,
                failed_at_secs: outcome.final_clock_secs,
                reason,
                reachable_lps: oracle.introduced_lps.clone(),
                blocked_lps: oracle
                    .all_lp_ids
                    .iter()
                    .filter(|id| !oracle.introduced_lps.contains(id))
                    .cloned()
                    .collect(),
                diagnoses: backend.diagnose_blockers(),
                minimal_commands: vec![],
            });
            runs.push(RunTelemetry {
                harness: "blind_imperfect_learner".to_string(),
                fixture_name: fx.name,
                mode: mode.as_str().to_string(),
                regime: Some(regime.as_str().to_string()),
                seed,
                completed: outcome.completed && deadlock.is_none(),
                final_clock_secs: outcome.final_clock_secs,
                steps_executed: outcome.behavior.total_turns,
                stages: oracle.stage_snapshot,
                blind_behavior: Some(outcome.behavior),
                deadlock,
            });
        }
    }

    MultiRunReport {
        seeds: seeds.to_vec(),
        runs,
    }
}

/// Runs the canonical forced-cycle deadlock fixture and returns its telemetry + minimal reproducer.
pub fn run_forced_deadlock_repro(seed: u64) -> RunTelemetry {
    let fx = forced_cycle_deadlock_fixture();
    let mut backend = MockBackend::new(fx.clone(), SimMode::FrozenOffline);
    let cfg = PrivilegedConfig::new(fx.name, SimMode::FrozenOffline, seed);
    run_privileged_coverage(&mut backend, &cfg)
}
