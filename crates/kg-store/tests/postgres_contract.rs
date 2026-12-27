#![forbid(unsafe_code)]

//! Integration tests verifying the PostgreSQL 16+ scale-adapter DDL contract,
//! PgBouncer transaction-pooling configuration guardrails, safe tenant-scope
//! SQL builders, and backend-agnostic `EventStore` conformance parity against
//! both in-memory and `/tmp`-backed `RedbEventStore`.

use kg_store::{
    DEFAULT_CHECKPOINT_CADENCE, HASH_PARTITIONED_TABLES, LEARNER_RLS_TABLES,
    POSTGRES_HASH_PARTITIONS, POSTGRES_INIT_SQL, PgBouncerPoolMode, PostgresAdapterConfig,
    PostgresTlsMode, RedbEventStore, StoreConfig, StoreError, TENANT_SCOPE_SET_CONFIG_SQL,
    TENANT_SETTING_NAME, build_set_local_profile_sql, build_tenant_scope_binding,
    ensure_outside_git_repo, is_loopback_host, run_event_store_conformance_suite,
    run_event_store_semantic_conformance_suite, validate_profile_id_for_sql,
    verify_postgres_init_sql,
};
use tempfile::TempDir;

fn outside_tempdir() -> TempDir {
    let tmp = TempDir::new().expect("create kg_tempdir under temp_dir");
    assert!(
        tmp.path().starts_with(std::env::temp_dir()),
        "tempdir {} must reside under temp_dir {}",
        tmp.path().display(),
        std::env::temp_dir().display()
    );
    assert!(
        ensure_outside_git_repo(tmp.path()).is_ok(),
        "tempdir {} must lie outside any git repository",
        tmp.path().display()
    );
    tmp
}

#[test]
fn embedded_postgres_init_sql_passes_static_contract_verifier() {
    assert_eq!(POSTGRES_HASH_PARTITIONS, 64);
    assert_eq!(DEFAULT_CHECKPOINT_CADENCE, 64);
    assert_eq!(TENANT_SETTING_NAME, "app.current_profile_id");

    let report = verify_postgres_init_sql(POSTGRES_INIT_SQL)
        .expect("embedded 0001_kotogram_postgres_init.sql must satisfy all contract invariants");

    assert_eq!(
        report.tables_verified,
        vec![
            "command_commits",
            "corpus_generation_outbox",
            "learner_events",
            "profile_checkpoints",
            "profiles",
            "session_heads",
        ]
    );
    assert_eq!(
        report.rls_tables_verified,
        LEARNER_RLS_TABLES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        report.hash_partitioned_tables,
        HASH_PARTITIONED_TABLES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>()
    );
    assert!(!report.outbox_columns.iter().any(|c| c == "profile_id"));
    assert!(report.outbox_columns.iter().any(|c| c == "need_hash"));
}

#[test]
fn ddl_verifier_catches_missing_or_commented_rls_and_policy_weakening() {
    // Missing FORCE ROW LEVEL SECURITY on learner_events.
    let no_force = POSTGRES_INIT_SQL.replace(
        "ALTER TABLE learner_events      FORCE ROW LEVEL SECURITY;",
        "",
    );
    let err = verify_postgres_init_sql(&no_force).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("learner_events") && v.contains("FORCE ROW LEVEL SECURITY")),
        "expected FORCE RLS violation, got: {:?}",
        err.violations
    );

    // Commented-out ENABLE ROW LEVEL SECURITY on session_heads must NOT fool the verifier.
    let commented_enable = POSTGRES_INIT_SQL.replace(
        "ALTER TABLE session_heads       ENABLE ROW LEVEL SECURITY;",
        "-- ALTER TABLE session_heads       ENABLE ROW LEVEL SECURITY;",
    );
    let err = verify_postgres_init_sql(&commented_enable).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("session_heads") && v.contains("ENABLE ROW LEVEL SECURITY")),
        "commented-out ENABLE RLS must fail verification, got: {:?}",
        err.violations
    );

    // Block-commented FORCE RLS on profiles must also fail verification.
    let block_commented = POSTGRES_INIT_SQL.replace(
        "ALTER TABLE profiles            FORCE ROW LEVEL SECURITY;",
        "/* ALTER TABLE profiles FORCE ROW LEVEL SECURITY; */",
    );
    let err = verify_postgres_init_sql(&block_commented).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("profiles") && v.contains("FORCE ROW LEVEL SECURITY")),
        "block-commented FORCE RLS must fail verification, got: {:?}",
        err.violations
    );

    // Weakening current_setting(..., true) to false (throws instead of failing closed) or wrong GUC name.
    let wrong_guc = POSTGRES_INIT_SQL.replace("app.current_profile_id", "app.profile_id");
    let err = verify_postgres_init_sql(&wrong_guc).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("tenant-isolation policy")),
        "mismatched GUC name must fail policy verification, got: {:?}",
        err.violations
    );

    // Dropping WITH CHECK from a policy must fail verification.
    let missing_with_check = POSTGRES_INIT_SQL.replace(
        "WITH CHECK (profile_id = current_setting('app.current_profile_id', true));",
        ";",
    );
    let err = verify_postgres_init_sql(&missing_with_check).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("tenant-isolation policy") && v.contains("WITH CHECK")),
        "policy without WITH CHECK must fail verification, got: {:?}",
        err.violations
    );

    // BYPASSRLS and DISABLE ROW LEVEL SECURITY must be rejected unconditionally.
    let with_bypass = format!("{POSTGRES_INIT_SQL}\nALTER ROLE kg_app_rw BYPASSRLS;\n");
    assert!(
        verify_postgres_init_sql(&with_bypass)
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("BYPASSRLS"))
    );
}

#[test]
fn ddl_verifier_catches_pii_columns_or_learner_fk_in_corpus_outbox() {
    // Injecting profile_id into corpus_generation_outbox must fail.
    let with_profile_id = POSTGRES_INIT_SQL.replace(
        "need_hash          TEXT        PRIMARY KEY,",
        "need_hash          TEXT        PRIMARY KEY,\n    profile_id         TEXT,",
    );
    let err = verify_postgres_init_sql(&with_profile_id).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("corpus_generation_outbox") && v.contains("profile_id")),
        "expected outbox profile_id violation, got: {:?}",
        err.violations
    );

    // Injecting email column into corpus_generation_outbox must fail.
    let with_email = POSTGRES_INIT_SQL.replace(
        "lease_expires_at   TIMESTAMPTZ,",
        "lease_expires_at   TIMESTAMPTZ,\n    learner_email      TEXT,",
    );
    let err = verify_postgres_init_sql(&with_email).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("corpus_generation_outbox") && v.contains("learner_email")),
        "expected outbox PII violation, got: {:?}",
        err.violations
    );

    // Adding profile_id later via ALTER TABLE must also fail.
    let with_alter = format!(
        "{POSTGRES_INIT_SQL}\nALTER TABLE corpus_generation_outbox ADD COLUMN profile_id TEXT;\n"
    );
    let err = verify_postgres_init_sql(&with_alter).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("corpus_generation_outbox")),
        "ALTER TABLE adding PII column to outbox must fail, got: {:?}",
        err.violations
    );

    // Adding a foreign key from corpus_generation_outbox to profiles must fail.
    let with_fk = POSTGRES_INIT_SQL.replace(
        "lease_expires_at   TIMESTAMPTZ,",
        "lease_expires_at   TIMESTAMPTZ,\n    owner_ref          TEXT REFERENCES profiles(profile_id),",
    );
    let err = verify_postgres_init_sql(&with_fk).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("must not reference learner table 'profiles'")),
        "FK from outbox to profiles must fail, got: {:?}",
        err.violations
    );
}

#[test]
fn ddl_verifier_catches_session_set_bad_partitions_and_missing_checks() {
    // Top-level session SET and DO-block session SET are forbidden under PgBouncer transaction pooling.
    let with_session_set = format!("SET app.current_profile_id = 'alice';\n{POSTGRES_INIT_SQL}");
    assert!(
        verify_postgres_init_sql(&with_session_set)
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("session-level SET"))
    );

    let with_do_session_set =
        format!("{POSTGRES_INIT_SQL}\nDO $$ BEGIN SET work_mem = '64MB'; END $$;\n");
    assert!(
        verify_postgres_init_sql(&with_do_session_set)
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("session-level SET inside DO $$"))
    );

    // Non-idempotent CREATE TABLE without IF NOT EXISTS fails verification.
    let non_idempotent = POSTGRES_INIT_SQL.replace(
        "CREATE TABLE IF NOT EXISTS profiles (",
        "CREATE TABLE profiles (",
    );
    assert!(
        verify_postgres_init_sql(&non_idempotent)
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("CREATE TABLE IF NOT EXISTS"))
    );

    // Non-local set_config(..., false) is forbidden.
    let with_session_set_config = format!(
        "{POSTGRES_INIT_SQL}\nSELECT set_config('app.current_profile_id', 'alice', false);\n"
    );
    assert!(
        verify_postgres_init_sql(&with_session_set_config)
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("set_config(..., false)"))
    );

    // Wrong partition count (32 instead of 64) fails verification.
    let wrong_modulus = POSTGRES_INIT_SQL.replace("MODULUS 64", "MODULUS 32");
    let err = verify_postgres_init_sql(&wrong_modulus).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("64-way DO $$ partition loop")),
        "expected 64-partition loop violation, got: {:?}",
        err.violations
    );

    // Invalid PostgreSQL format() specifier %02s fails verification.
    let bad_format = POSTGRES_INIT_SQL.replace(
        "'learner_events_p' || lpad(part_idx::text, 2, '0')",
        "format('learner_events_p%02s', part_idx)",
    );
    let err = verify_postgres_init_sql(&bad_format).unwrap_err();
    assert!(
        err.violations.iter().any(|v| v.contains("%02s")),
        "expected invalid %02s specifier violation, got: {:?}",
        err.violations
    );

    // Missing XOR payload CHECK on learner_events fails verification.
    let no_xor_check = POSTGRES_INIT_SQL.replace(
        "CHECK ((payload_enc IS NOT NULL) <> (payload_json IS NOT NULL))",
        "",
    );
    let err = verify_postgres_init_sql(&no_xor_check).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("learner_events") && v.contains("payload_enc")),
        "missing payload XOR CHECK must fail verification, got: {:?}",
        err.violations
    );

    // Missing partial index on corpus_generation_outbox fails verification.
    let no_partial_idx = POSTGRES_INIT_SQL.replace("WHERE status IN ('queued', 'in_progress')", "");
    let err = verify_postgres_init_sql(&no_partial_idx).unwrap_err();
    assert!(
        err.violations
            .iter()
            .any(|v| v.contains("idx_corpus_outbox_poll")),
        "missing partial index predicate must fail verification, got: {:?}",
        err.violations
    );
}

#[test]
fn postgres_adapter_config_validation_positive_and_negative_cases() {
    // Default local dev and production configs pass validation.
    assert!(PostgresAdapterConfig::default().validate().is_ok());
    assert!(
        PostgresAdapterConfig::for_production("pgbouncer.kotogram.internal", "kotogram_prod")
            .validate()
            .is_ok()
    );

    // Loopback hosts allow Disable TLS; non-loopback hosts must reject Disable and Prefer.
    for loopback in [
        "localhost",
        "LOCALHOST",
        "127.0.0.1",
        "127.0.1.1",
        "::1",
        "[::1]",
    ] {
        assert!(is_loopback_host(loopback), "{loopback} must be loopback");
        let mut cfg = PostgresAdapterConfig::for_local_dev("kotogram");
        cfg.host = loopback.to_owned();
        cfg.tls_mode = PostgresTlsMode::Disable;
        assert!(
            cfg.validate().is_ok(),
            "loopback {loopback} should allow Disable TLS"
        );
    }

    for remote in [
        "pg.kotogram.internal",
        "10.0.0.5",
        "127.0.0.1.evil.example",
        "localhost.evil.example",
        "2001:db8::1",
    ] {
        assert!(!is_loopback_host(remote), "{remote} must NOT be loopback");
        for weak_tls in [PostgresTlsMode::Disable, PostgresTlsMode::Prefer] {
            let mut cfg = PostgresAdapterConfig::for_production(remote, "kotogram");
            cfg.tls_mode = weak_tls;
            let err = cfg.validate().unwrap_err();
            assert!(
                err.violations.iter().any(|v| v.contains("requires TLS")),
                "remote {remote} with {weak_tls:?} must be rejected: {:?}",
                err.violations
            );
        }
    }

    // PgBouncer session/statement pooling, session-level SET, and prepared-statement cache rejected.
    for bad_mode in [PgBouncerPoolMode::Session, PgBouncerPoolMode::Statement] {
        let cfg = PostgresAdapterConfig {
            pooling_mode: bad_mode,
            ..PostgresAdapterConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    let cfg_set = PostgresAdapterConfig {
        allow_session_level_set: true,
        ..PostgresAdapterConfig::default()
    };
    assert!(
        cfg_set
            .validate()
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("allow_session_level_set"))
    );

    let cfg_prep = PostgresAdapterConfig {
        enable_prepared_statement_cache: true,
        ..PostgresAdapterConfig::default()
    };
    assert!(
        cfg_prep
            .validate()
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("enable_prepared_statement_cache"))
    );

    // Invalid endpoint identifiers and port=0 are rejected.
    assert!(
        PostgresAdapterConfig {
            host: String::new(),
            ..PostgresAdapterConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        PostgresAdapterConfig {
            port: 0,
            ..PostgresAdapterConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        PostgresAdapterConfig {
            database: "bad db".to_owned(),
            ..PostgresAdapterConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        PostgresAdapterConfig {
            application_name: "app;drop".to_owned(),
            ..PostgresAdapterConfig::default()
        }
        .validate()
        .is_err()
    );

    // Pool bounds enforced: min >= 1, max >= min, max <= 128.
    let cfg_zero_min = PostgresAdapterConfig {
        min_pool_connections: 0,
        ..PostgresAdapterConfig::default()
    };
    assert!(cfg_zero_min.validate().is_err());

    let cfg_inverted = PostgresAdapterConfig {
        min_pool_connections: 32,
        max_pool_connections: 16,
        ..PostgresAdapterConfig::default()
    };
    assert!(cfg_inverted.validate().is_err());

    let cfg_huge_pool = PostgresAdapterConfig {
        max_pool_connections: 500,
        ..PostgresAdapterConfig::default()
    };
    assert!(
        cfg_huge_pool
            .validate()
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("exceeds PgBouncer server pool cap"))
    );

    // Timeouts must be strictly positive and bounded; lock_timeout <= statement_timeout.
    let cfg_zero_connect = PostgresAdapterConfig {
        connect_timeout_ms: 0,
        ..PostgresAdapterConfig::default()
    };
    assert!(cfg_zero_connect.validate().is_err());

    let cfg_zero_stmt = PostgresAdapterConfig {
        statement_timeout_ms: 0,
        ..PostgresAdapterConfig::default()
    };
    assert!(cfg_zero_stmt.validate().is_err());

    let cfg_zero_lock = PostgresAdapterConfig {
        lock_timeout_ms: 0,
        ..PostgresAdapterConfig::default()
    };
    assert!(cfg_zero_lock.validate().is_err());

    let base_cfg = PostgresAdapterConfig::default();
    let cfg_bad_lock = PostgresAdapterConfig {
        lock_timeout_ms: base_cfg.statement_timeout_ms + 1,
        ..base_cfg
    };
    assert!(cfg_bad_lock.validate().is_err());

    // Checkpoint cadence must equal K = 64.
    for bad_k in [0, 1, 32, 63, 65, 128] {
        let cfg = PostgresAdapterConfig {
            checkpoint_cadence: bad_k,
            ..PostgresAdapterConfig::default()
        };
        assert!(
            cfg.validate()
                .unwrap_err()
                .violations
                .iter()
                .any(|v| v.contains("checkpoint_cadence"))
        );
    }

    // Tenant setting name must match canonical spec GUC.
    let cfg_bad_guc = PostgresAdapterConfig {
        tenant_setting_name: "app.profile_id".to_owned(),
        ..PostgresAdapterConfig::default()
    };
    assert!(
        cfg_bad_guc
            .validate()
            .unwrap_err()
            .violations
            .iter()
            .any(|v| v.contains("tenant_setting_name"))
    );
}

#[test]
fn tenant_scope_sql_builders_accept_safe_ids_and_reject_injection_attempts() {
    for valid_id in [
        "learner-1",
        "550e8400-e29b-41d4-a716-446655440000",
        "google-oauth2:1234567890",
        "auth0|usr_01.prod+v2",
    ] {
        assert_eq!(validate_profile_id_for_sql(valid_id).unwrap(), valid_id);

        let binding = build_tenant_scope_binding(valid_id).unwrap();
        assert_eq!(binding.sql, TENANT_SCOPE_SET_CONFIG_SQL);
        assert_eq!(binding.setting_name, TENANT_SETTING_NAME);
        assert_eq!(binding.profile_id_param, valid_id);

        let literal_sql = build_set_local_profile_sql(valid_id).unwrap();
        assert_eq!(
            literal_sql,
            format!("SET LOCAL app.current_profile_id = '{valid_id}';")
        );
    }

    let long_id = "a".repeat(129);
    let unsafe_inputs = [
        "",
        "   ",
        " leading",
        "trailing ",
        "has space",
        "alice' OR '1'='1",
        "alice\"; DROP TABLE profiles;--",
        "alice; RESET ALL",
        "alice\\'",
        "alice$$tag$$",
        "alice--comment",
        "alice/*comment*/",
        "alice\nbob",
        "alice\rbob",
        "alice\tbob",
        "alice\0bob",
        "alice\x1bbob",
        "learner-日本語",
        long_id.as_str(),
    ];
    for bad in unsafe_inputs {
        assert!(
            build_tenant_scope_binding(bad).is_err(),
            "build_tenant_scope_binding must reject unsafe profile_id: {bad:?}"
        );
        assert!(
            build_set_local_profile_sql(bad).is_err(),
            "build_set_local_profile_sql must reject unsafe profile_id: {bad:?}"
        );
    }
}

#[test]
fn event_store_conformance_suite_passes_against_in_memory_redb() {
    let store = RedbEventStore::in_memory_with_config(StoreConfig {
        auto_checkpoint_every: DEFAULT_CHECKPOINT_CADENCE,
        ..StoreConfig::default()
    })
    .expect("create in-memory RedbEventStore");

    let report = run_event_store_semantic_conformance_suite(&store)
        .expect("in-memory RedbEventStore must pass all semantic EventStore invariants");
    assert_eq!(report.scenarios_passed, 7);
    assert!(!report.reopen_durability_verified);

    // Ephemeral in-memory factories destroy backing state on drop and MUST be
    // caught by the full reopen-durability conformance suite.
    let err = run_event_store_conformance_suite(RedbEventStore::in_memory).unwrap_err();
    assert!(
        matches!(err, StoreError::CorruptLog(ref msg) if msg.contains("reopen_durability")),
        "ephemeral in-memory store must fail reopen_durability check, got: {err:?}"
    );
}

#[test]
fn event_store_conformance_suite_passes_end_to_end_against_tmp_backed_redb() {
    let tmp = outside_tempdir();
    let db_path = tmp.path().join("pg-contract-conformance/learner.redb");

    let report = run_event_store_conformance_suite(|| {
        RedbEventStore::open_with_config(
            &db_path,
            StoreConfig {
                auto_checkpoint_every: DEFAULT_CHECKPOINT_CADENCE,
                ..StoreConfig::default()
            },
        )
    })
    .expect("/tmp-backed RedbEventStore must pass full EventStore conformance + reopen durability");

    assert_eq!(report.scenarios_passed, 8);
    assert!(report.reopen_durability_verified);
    assert!(report.scenario_names.contains(&"reopen_durability"));
    assert!(db_path.exists());
}
