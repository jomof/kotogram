#![forbid(unsafe_code)]

//! Fast regression integration tests exercising the exact `R10-LOAD-01..03`
//! PostgreSQL 19.0 + PgBouncer 1.26.1 load harness (`examples/pg_load_harness.rs`)
//! at smoke scale (`500` profiles / `32` concurrent clients / retry storms /
//! concurrent RLS probes) plus negative tests confirming broken SLOs and
//! violated invariants fail closed.

use std::process::ExitCode;

#[path = "../examples/pg_load_harness.rs"]
mod pg_load_harness;

use pg_load_harness::{
    LoadConfig, LoadIsolationMetrics, LoadReport, LoadSeedMetrics, LoadThroughputMetrics,
    REPORT_SCHEMA, evaluate_slo, parse_args, run_cli, run_load_benchmark,
};

#[test]
fn r10_load_smoke_500_profiles_32_clients_through_pgbouncer() {
    let mut cfg = LoadConfig::for_scale(500, 32, 4);
    cfg.json_output = true;

    let report = run_load_benchmark(&cfg)
        .expect("500-profile / 32-client PG19 + PgBouncer smoke run must complete cleanly");

    assert_eq!(report.schema, REPORT_SCHEMA);
    assert!(
        report.passed,
        "smoke load run failed SLO/invariants: {:?}",
        report.failures
    );
    assert!(report.failures.is_empty());

    // Environment & NOBYPASSRLS enforcement checks.
    assert!(!report.environment.app_rolsuper);
    assert!(!report.environment.app_rolbypassrls);
    assert_eq!(report.environment.rls_tables_forced, 5);
    assert_eq!(report.environment.hash_partitions_rls_forced, 128);

    // R10-LOAD-01: 500 seeded profiles across all 64 hash partitions + ANALYZE.
    assert_eq!(report.r10_load_01.seeded_profiles, 500);
    assert_eq!(report.r10_load_01.seeded_events, 500);
    assert_eq!(report.r10_load_01.seeded_session_heads, 500);
    assert_eq!(report.r10_load_01.seeded_command_commits, 500);
    assert_eq!(report.r10_load_01.partitions_total, 64);
    assert_eq!(report.r10_load_01.partitions_populated, 64);
    assert_eq!(report.r10_load_01.command_commits_partitions_populated, 64);
    assert!(report.r10_load_01.partition_min_rows >= 1);
    assert!(report.r10_load_01.partition_max_rows >= report.r10_load_01.partition_min_rows);
    assert!(report.r10_load_01.analyze_completed);

    // R10-LOAD-02: 32 concurrent mixed read/commit clients within p95 < 150ms SLO.
    assert_eq!(report.r10_load_02.clients, 32);
    assert!(report.r10_load_02.count >= 120);
    assert!(report.r10_load_02.read_count > 0);
    assert!(report.r10_load_02.commit_count > 0);
    assert!(report.r10_load_02.overall_p95_ms < 150.0);
    assert!(report.r10_load_02.overall_p99_ms < 400.0);
    assert!(report.r10_load_02.achieved_ops_per_sec > 0.0);
    assert_eq!(report.r10_load_02.deadlock_errors, 0);
    assert_eq!(report.r10_load_02.pg_stat_deadlocks_delta, 0);
    assert_eq!(report.r10_load_02.lock_timeout_errors, 0);
    assert_eq!(report.r10_load_02.unexpected_errors, 0);
    assert!(report.r10_load_02.expected_session_rev_conflicts > 0);

    // R10-LOAD-03: retry storms + concurrent RLS probes + direct PG19 audit.
    assert!(report.r10_load_03.retry_storm_committed > 0);
    assert!(report.r10_load_03.retry_storm_replays > 0);
    assert_eq!(
        report.r10_load_03.retry_storm_payload_mismatch_verified,
        report.r10_load_03.retry_storm_groups as u64
    );
    assert!(report.r10_load_03.rls_probes_executed > 0);
    assert!(report.r10_load_03.rls_forged_inserts_rejected > 0);
    assert_eq!(report.r10_load_03.rls_leaks, 0);
    assert_eq!(report.r10_load_03.double_credits, 0);
    assert_eq!(report.r10_load_03.audit_event_seq_gaps, 0);
    assert!(report.r10_load_03.audit_profiles_verified >= 24);

    // Verify JSON round-trip stability of the report contract.
    let encoded = serde_json::to_string(&report).expect("serialize LoadReport");
    let decoded: LoadReport = serde_json::from_str(&encoded).expect("deserialize LoadReport");
    assert_eq!(decoded.schema, REPORT_SCHEMA);
    assert!(decoded.passed);
}

#[test]
fn r10_load_broken_slo_and_invariants_fail_closed() {
    let cfg = LoadConfig::for_scale(50_000, 500, 10);
    let good_seed = LoadSeedMetrics {
        target_profiles: 50_000,
        seeded_profiles: 50_000,
        seeded_events: 50_000,
        seeded_session_heads: 50_000,
        seeded_command_commits: 50_000,
        partitions_total: 64,
        partitions_populated: 64,
        command_commits_partitions_populated: 64,
        partition_min_rows: 700,
        partition_max_rows: 860,
        partition_balance_ratio: 1.229,
        analyze_completed: true,
        seed_duration_ms: 450.0,
    };
    let good_tp = LoadThroughputMetrics {
        clients: 500,
        count: 5_000,
        read_count: 2_500,
        load_projection_count: 1_500,
        session_rev_count: 1_000,
        commit_count: 2_500,
        committed_new_count: 2_100,
        idempotent_replay_count: 400,
        read_p50_ms: 12.0,
        read_p95_ms: 35.0,
        read_p99_ms: 60.0,
        commit_p50_ms: 25.0,
        commit_p95_ms: 75.0,
        commit_p99_ms: 120.0,
        overall_p50_ms: 18.0,
        overall_p95_ms: 68.0,
        overall_p99_ms: 115.0,
        overall_max_ms: 180.0,
        load_duration_ms: 2_500.0,
        achieved_ops_per_sec: 2_000.0,
        deadlock_errors: 0,
        pg_stat_deadlocks_delta: 0,
        lock_timeout_errors: 0,
        unexpected_errors: 0,
        expected_session_rev_conflicts: 20,
        peak_pg_app_backends: 64,
        sample_unexpected_errors: Vec::new(),
    };
    let good_iso = LoadIsolationMetrics {
        retry_storm_groups: 20,
        retry_storm_threads_per_group: 5,
        retry_storm_waves: 5,
        retry_storm_committed: 100,
        retry_storm_replays: 400,
        retry_storm_payload_mismatch_verified: 20,
        rls_probe_threads: 4,
        rls_probes_executed: 500,
        rls_forged_inserts_rejected: 40,
        rls_leaks: 0,
        double_credits: 0,
        audit_profiles_verified: 420,
        audit_event_seq_gaps: 0,
        audit_duration_ms: 50.0,
    };

    assert!(
        evaluate_slo(&cfg, &good_seed, &good_tp, &good_iso).is_empty(),
        "clean metrics must pass evaluate_slo"
    );

    // Breaching p95 == 150.0 (strict < 150.0) and p95 > 150.0 must fail closed.
    let mut bad_p95 = good_tp.clone();
    bad_p95.overall_p95_ms = 150.0;
    let errs = evaluate_slo(&cfg, &good_seed, &bad_p95, &good_iso);
    assert!(
        errs.iter().any(|e| e.contains("overall_p95_ms")),
        "p95 == 150.0 must fail closed, got: {errs:?}"
    );

    let mut bad_p99 = good_tp.clone();
    bad_p99.overall_p99_ms = 401.2;
    assert!(
        evaluate_slo(&cfg, &good_seed, &bad_p99, &good_iso)
            .iter()
            .any(|e| e.contains("overall_p99_ms"))
    );

    // Deadlocks, PG deadlocks, lock timeouts, and unexpected errors fail closed.
    let mut bad_dl = good_tp.clone();
    bad_dl.deadlock_errors = 1;
    assert!(
        evaluate_slo(&cfg, &good_seed, &bad_dl, &good_iso)
            .iter()
            .any(|e| e.contains("deadlock_errors"))
    );

    let mut bad_pg_dl = good_tp.clone();
    bad_pg_dl.pg_stat_deadlocks_delta = 1;
    assert!(
        evaluate_slo(&cfg, &good_seed, &bad_pg_dl, &good_iso)
            .iter()
            .any(|e| e.contains("pg_stat_database.deadlocks"))
    );

    let mut bad_lt = good_tp.clone();
    bad_lt.lock_timeout_errors = 1;
    assert!(
        evaluate_slo(&cfg, &good_seed, &bad_lt, &good_iso)
            .iter()
            .any(|e| e.contains("lock_timeout_errors"))
    );

    let mut bad_unexp = good_tp.clone();
    bad_unexp.unexpected_errors = 1;
    assert!(
        evaluate_slo(&cfg, &good_seed, &bad_unexp, &good_iso)
            .iter()
            .any(|e| e.contains("unexpected_errors"))
    );

    let mut bad_backends = good_tp.clone();
    bad_backends.peak_pg_app_backends = 200;
    assert!(
        evaluate_slo(&cfg, &good_seed, &bad_backends, &good_iso)
            .iter()
            .any(|e| e.contains("peak_pg_app_backends"))
    );

    // RLS leak, double credit, and partition under-population fail closed.
    let mut bad_rls = good_iso.clone();
    bad_rls.rls_leaks = 1;
    assert!(
        evaluate_slo(&cfg, &good_seed, &good_tp, &bad_rls)
            .iter()
            .any(|e| e.contains("rls_leaks"))
    );

    let mut bad_dc = good_iso.clone();
    bad_dc.double_credits = 1;
    assert!(
        evaluate_slo(&cfg, &good_seed, &good_tp, &bad_dc)
            .iter()
            .any(|e| e.contains("double_credits"))
    );

    let mut bad_parts = good_seed.clone();
    bad_parts.partitions_populated = 63;
    assert!(
        evaluate_slo(&cfg, &bad_parts, &good_tp, &good_iso)
            .iter()
            .any(|e| e.contains("partitions_populated"))
    );

    let mut bad_analyze = good_seed.clone();
    bad_analyze.analyze_completed = false;
    assert!(
        evaluate_slo(&cfg, &bad_analyze, &good_tp, &good_iso)
            .iter()
            .any(|e| e.contains("ANALYZE"))
    );

    // CLI argument validation fails closed on invalid inputs.
    assert!(parse_args(["--unknown-flag".to_owned()]).is_err());
    assert!(parse_args(["--profiles".to_owned(), "2".to_owned()]).is_err());
    assert!(parse_args(["--slo-p95-ms".to_owned(), "0".to_owned()]).is_err());

    // Live end-to-end negative SLO run through real PG19 + PgBouncer must return non-zero ExitCode.
    let exit_code = run_cli(
        [
            "--profiles",
            "64",
            "--clients",
            "4",
            "--ops-per-client",
            "2",
            "--slo-p95-ms",
            "0.0001",
            "--json",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    assert_eq!(
        exit_code,
        ExitCode::FAILURE,
        "live harness run breaching impossible 0.0001ms p95 SLO must exit non-zero"
    );
}
