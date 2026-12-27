#![forbid(unsafe_code)]

//! Live ephemeral PostgreSQL 19.0 + PgBouncer 1.26.1 integration tests
//! verifying `R10-STR-17` (full `EventStore` conformance + `NOBYPASSRLS`
//! Row-Level Security enforcement through PgBouncer `pool_mode = transaction`)
//! and `R10-STR-18` (`K = 64` checkpoint bounded delta replay + per-profile
//! DEK crypto-shredding).
//!
//! Every test spins up its own isolated `/tmp/` PostgreSQL 19.0 + PgBouncer
//! instance on dynamically allocated loopback ports with a bulletproof RAII
//! `Drop` guard that always stops PgBouncer and PostgreSQL (`pg_ctl -m fast`)
//! and removes the temporary directory on success or panic.

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use kg_store::{
    CommitInput, CommitStatus, DEFAULT_CHECKPOINT_CADENCE, EventStore, EvidenceKind,
    InMemoryKeyStore, KeyStore, LEARNER_RLS_TABLES, LearnerEventPayload, LpEvidenceRecord,
    POSTGRES_HASH_PARTITIONS, POSTGRES_INIT_SQL, PgConn, PgConnectOptions, PgEndpoint, PgParam,
    PgWireError, PostgresAdapterConfig, PostgresCredentials, PostgresEventStore, PostgresTlsMode,
    StoreError, checkpoint_envelope_aad, ensure_outside_git_repo, envelope_decrypt,
    event_envelope_aad, request_fingerprint, run_event_store_conformance_suite,
};
use serde_json::json;
use tempfile::TempDir;
use uuid::Uuid;

const INITDB_BIN: &str = "/usr/lib/postgresql/19/bin/initdb";
const PG_CTL_BIN: &str = "/usr/lib/postgresql/19/bin/pg_ctl";
const PGBOUNCER_BIN: &str = "/usr/sbin/pgbouncer";

const PG_ADMIN_USER: &str = "postgres";
const PG_ADMIN_PASS: &str = "kg_admin_ephemeral_pw";
const PG_APP_USER: &str = "kg_app";
const PG_APP_PASS: &str = "kg_app_ephemeral_pw";
const PG_DB_NAME: &str = "kotogram";

/// RAII harness managing an unprivileged ephemeral PostgreSQL 19.0 cluster
/// and PgBouncer 1.26.1 transaction pooler strictly inside `/tmp/`.
struct EphemeralPgStack {
    pg_port: u16,
    pgb_port: u16,
    pgdata: PathBuf,
    pg_started: bool,
    pgbouncer: Option<Child>,
    // Declared last so it drops AFTER `Drop::drop` stops PgBouncer & Postgres.
    tempdir: TempDir,
}

impl EphemeralPgStack {
    fn start() -> Self {
        Self::start_with_pool_size(20)
    }

    fn start_with_pool_size(pgb_default_pool_size: u32) -> Self {
        let mut last_err = String::new();
        for _ in 0..3 {
            match Self::try_start(pgb_default_pool_size) {
                Ok(stack) => return stack,
                Err(err) => last_err = err,
            }
        }
        panic!("failed to start ephemeral PostgreSQL 19.0 + PgBouncer stack: {last_err}");
    }

    fn try_start(pgb_default_pool_size: u32) -> Result<Self, String> {
        let tempdir = TempDir::new().map_err(|e| format!("create TempDir: {e}"))?;
        assert!(
            tempdir.path().starts_with(std::env::temp_dir()),
            "tempdir must reside under OS temp_dir"
        );
        ensure_outside_git_repo(tempdir.path())
            .map_err(|e| format!("tempdir inside git repo: {e}"))?;

        let pg_port = allocate_loopback_port()?;
        let pgb_port = allocate_loopback_port()?;
        let pgdata = tempdir.path().join("pgdata");

        let mut stack = Self {
            pg_port,
            pgb_port,
            pgdata: pgdata.clone(),
            pg_started: false,
            pgbouncer: None,
            tempdir,
        };

        let root = stack.tempdir.path().to_path_buf();
        let pwfile = root.join("admin.pw");
        fs::write(&pwfile, format!("{PG_ADMIN_PASS}\n"))
            .map_err(|e| format!("write pwfile: {e}"))?;

        let init_out = Command::new(INITDB_BIN)
            .args([
                "-D",
                &pgdata.to_string_lossy(),
                "-U",
                PG_ADMIN_USER,
                "--auth=scram-sha-256",
                &format!("--pwfile={}", pwfile.display()),
                "--encoding=UTF8",
                "--locale=C",
            ])
            .output()
            .map_err(|e| format!("spawn initdb: {e}"))?;
        if !init_out.status.success() {
            return Err(format!(
                "initdb failed: {}",
                String::from_utf8_lossy(&init_out.stderr)
            ));
        }

        let conf_path = pgdata.join("postgresql.conf");
        let extra_conf = format!(
            "\nlisten_addresses = '127.0.0.1'\n\
             port = {pg_port}\n\
             unix_socket_directories = '{}'\n\
             max_connections = 100\n\
             fsync = off\n\
             synchronous_commit = off\n\
             logging_collector = off\n",
            root.display()
        );
        let mut conf_bytes = fs::read(&conf_path).map_err(|e| format!("read pg conf: {e}"))?;
        conf_bytes.extend_from_slice(extra_conf.as_bytes());
        fs::write(&conf_path, conf_bytes).map_err(|e| format!("write pg conf: {e}"))?;

        // Append dedicated test auth rules for md5 and trust verification roles
        // while keeping default scram-sha-256 for postgres and kg_app.
        let hba_path = pgdata.join("pg_hba.conf");
        let existing_hba = fs::read_to_string(&hba_path).map_err(|e| format!("read hba: {e}"))?;
        let custom_hba = format!(
            "host {PG_DB_NAME} kg_trust 127.0.0.1/32 trust\n\
             host {PG_DB_NAME} kg_md5 127.0.0.1/32 md5\n\
             {existing_hba}"
        );
        fs::write(&hba_path, custom_hba).map_err(|e| format!("write hba: {e}"))?;

        let pg_log = root.join("postgres.log");
        let start_out = Command::new(PG_CTL_BIN)
            .args([
                "-D",
                &pgdata.to_string_lossy(),
                "-l",
                &pg_log.to_string_lossy(),
                "-w",
                "start",
            ])
            .output()
            .map_err(|e| format!("spawn pg_ctl start: {e}"))?;
        if !start_out.status.success() {
            let log_txt = fs::read_to_string(&pg_log).unwrap_or_default();
            return Err(format!(
                "pg_ctl start failed: {} | log: {log_txt}",
                String::from_utf8_lossy(&start_out.stderr)
            ));
        }
        stack.pg_started = true;

        // Bootstrap database, apply POSTGRES_INIT_SQL twice (idempotency check),
        // and create NOBYPASSRLS non-superuser app role.
        let mut admin_bootstrap = stack
            .connect_direct(PG_ADMIN_USER, Some(PG_ADMIN_PASS), "postgres")
            .map_err(|e| format!("admin connect postgres db: {e}"))?;
        admin_bootstrap
            .simple_query(&format!("CREATE DATABASE {PG_DB_NAME}"))
            .map_err(|e| format!("CREATE DATABASE failed: {e}"))?;
        admin_bootstrap.terminate();

        let mut admin = stack
            .connect_direct(PG_ADMIN_USER, Some(PG_ADMIN_PASS), PG_DB_NAME)
            .map_err(|e| format!("admin connect kotogram db: {e}"))?;
        admin
            .simple_query(POSTGRES_INIT_SQL)
            .map_err(|e| format!("initial POSTGRES_INIT_SQL apply failed: {e}"))?;
        admin
            .simple_query(POSTGRES_INIT_SQL)
            .map_err(|e| format!("idempotent second POSTGRES_INIT_SQL apply failed: {e}"))?;

        admin
            .simple_query(&format!(
                "CREATE ROLE {PG_APP_USER} LOGIN NOBYPASSRLS NOSUPERUSER NOCREATEDB NOCREATEROLE \
                 PASSWORD '{PG_APP_PASS}'; \
                 GRANT SELECT, INSERT, UPDATE, DELETE ON \
                   profiles, learner_events, session_heads, command_commits, profile_checkpoints \
                 TO {PG_APP_USER};"
            ))
            .map_err(|e| format!("create/grant kg_app role failed: {e}"))?;

        let scram_hash_res = admin
            .query_params(
                "SELECT rolpassword FROM pg_authid WHERE rolname = $1",
                &[PgParam::Text(PG_APP_USER.to_owned())],
            )
            .map_err(|e| format!("query kg_app rolpassword failed: {e}"))?;
        let scram_hash = scram_hash_res.rows[0]
            .text(0)
            .map_err(|e| format!("read rolpassword: {e}"))?
            .to_owned();
        admin.terminate();

        // Configure and start PgBouncer 1.26.1 in strict transaction pooling mode.
        let userlist_path = root.join("userlist.txt");
        fs::write(
            &userlist_path,
            format!("\"{PG_APP_USER}\" \"{scram_hash}\"\n"),
        )
        .map_err(|e| format!("write userlist.txt: {e}"))?;

        let pgb_ini = root.join("pgbouncer.ini");
        let pgb_log = root.join("pgbouncer.log");
        let pgb_pid = root.join("pgbouncer.pid");
        let ini_body = format!(
            "[databases]\n\
             {PG_DB_NAME} = host=127.0.0.1 port={pg_port} dbname={PG_DB_NAME}\n\n\
             [pgbouncer]\n\
             listen_addr = 127.0.0.1\n\
             listen_port = {pgb_port}\n\
             unix_socket_dir =\n\
             auth_type = scram-sha-256\n\
             auth_file = {}\n\
             pool_mode = transaction\n\
             default_pool_size = {pgb_default_pool_size}\n\
             max_client_conn = 512\n\
             logfile = {}\n\
             pidfile = {}\n",
            userlist_path.display(),
            pgb_log.display(),
            pgb_pid.display(),
        );
        fs::write(&pgb_ini, ini_body).map_err(|e| format!("write pgbouncer.ini: {e}"))?;

        let child = Command::new(PGBOUNCER_BIN)
            .arg(&pgb_ini)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn pgbouncer: {e}"))?;
        stack.pgbouncer = Some(child);

        // Wait until PgBouncer accepts SCRAM-SHA-256 connections for kg_app.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match stack.connect_pgbouncer(PG_APP_USER, Some(PG_APP_PASS)) {
                Ok(mut conn) => {
                    let ping = conn
                        .simple_query("SELECT 1")
                        .map_err(|e| format!("pgbouncer readiness query failed: {e}"))?;
                    assert_eq!(ping.rows.len(), 1);
                    conn.terminate();
                    break;
                }
                Err(err) => {
                    if Instant::now() >= deadline {
                        let log_txt = fs::read_to_string(&pgb_log).unwrap_or_default();
                        return Err(format!(
                            "timed out waiting for pgbouncer on 127.0.0.1:{pgb_port}: {err} | log: {log_txt}"
                        ));
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }

        Ok(stack)
    }

    fn root(&self) -> &Path {
        self.tempdir.path()
    }

    fn pgbouncer_adapter_config(&self, max_pool: u32) -> PostgresAdapterConfig {
        PostgresAdapterConfig {
            host: "127.0.0.1".to_owned(),
            port: self.pgb_port,
            database: PG_DB_NAME.to_owned(),
            application_name: "kg-store-live-test".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            min_pool_connections: 2.min(max_pool),
            max_pool_connections: max_pool,
            ..PostgresAdapterConfig::for_local_dev(PG_DB_NAME)
        }
    }

    fn app_credentials() -> PostgresCredentials {
        PostgresCredentials::new(PG_APP_USER, Some(PG_APP_PASS.to_owned()))
    }

    fn connect_direct(
        &self,
        user: &str,
        password: Option<&str>,
        database: &str,
    ) -> Result<PgConn, PgWireError> {
        PgConn::connect(&PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: "127.0.0.1".to_owned(),
                port: self.pg_port,
            },
            user: user.to_owned(),
            password: password.map(str::to_owned),
            database: database.to_owned(),
            application_name: "kg-live-admin".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(10),
        })
    }

    fn connect_pgbouncer(&self, user: &str, password: Option<&str>) -> Result<PgConn, PgWireError> {
        PgConn::connect(&PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: "127.0.0.1".to_owned(),
                port: self.pgb_port,
            },
            user: user.to_owned(),
            password: password.map(str::to_owned),
            database: PG_DB_NAME.to_owned(),
            application_name: "kg-live-pgb".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(10),
        })
    }
}

impl Drop for EphemeralPgStack {
    fn drop(&mut self) {
        if let Some(mut child) = self.pgbouncer.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if self.pg_started {
            let _ = Command::new(PG_CTL_BIN)
                .args(["-D", &self.pgdata.to_string_lossy(), "-m", "fast", "stop"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            self.pg_started = false;
        }
    }
}

fn allocate_loopback_port() -> Result<u16, String> {
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind ephemeral port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("read ephemeral port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

#[allow(clippy::too_many_arguments)]
fn make_commit(
    profile_id: &str,
    session_id: &str,
    request_id: Uuid,
    expected_session_rev: u64,
    method: &str,
    params: serde_json::Value,
    events: Vec<LearnerEventPayload>,
    response_json: serde_json::Value,
) -> CommitInput {
    CommitInput {
        profile_id: profile_id.to_owned(),
        session_id: session_id.to_owned(),
        request_id,
        method: method.to_owned(),
        request_hash: request_fingerprint(method, &params),
        expected_session_rev,
        server_timestamp_ms: 1_700_000_000_000 + (expected_session_rev as i64) * 1_000,
        content_edition: "live-pg-v1".to_owned(),
        events,
        response_json,
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn r10_str_17_event_store_conformance_via_pgbouncer_as_nobypassrls_role() {
    let stack = EphemeralPgStack::start();

    // Confirm catalog-level RLS, FORCE RLS, 64+64 hash partitions, and NOBYPASSRLS role.
    let mut admin = stack
        .connect_direct(PG_ADMIN_USER, Some(PG_ADMIN_PASS), PG_DB_NAME)
        .expect("admin connect");
    let role_res = admin
        .query_params(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = $1",
            &[PgParam::Text(PG_APP_USER.to_owned())],
        )
        .expect("query kg_app role attributes");
    assert_eq!(
        role_res.rows[0].text(0).unwrap(),
        "f",
        "kg_app must not be superuser"
    );
    assert_eq!(
        role_res.rows[0].text(1).unwrap(),
        "f",
        "kg_app must be NOBYPASSRLS"
    );

    for table in LEARNER_RLS_TABLES {
        let rls_res = admin
            .query_params(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = $1",
                &[PgParam::Text(table.to_owned())],
            )
            .expect("query table RLS flags");
        assert_eq!(
            rls_res.rows[0].text(0).unwrap(),
            "t",
            "{table} must enable RLS"
        );
        assert_eq!(
            rls_res.rows[0].text(1).unwrap(),
            "t",
            "{table} must force RLS"
        );
    }

    for parent in ["learner_events", "command_commits"] {
        let part_count = admin
            .query_params(
                "SELECT count(*) FROM pg_inherits i \
                 JOIN pg_class c ON c.oid = i.inhrelid \
                 JOIN pg_class p ON p.oid = i.inhparent \
                 WHERE p.relname = $1 AND c.relrowsecurity AND c.relforcerowsecurity",
                &[PgParam::Text(parent.to_owned())],
            )
            .expect("count RLS-forced hash partitions")
            .rows[0]
            .u64(0)
            .unwrap();
        assert_eq!(
            part_count,
            u64::from(POSTGRES_HASH_PARTITIONS),
            "{parent} must have 64 hash partitions with ENABLE+FORCE RLS"
        );
    }
    admin.terminate();

    // Run full 8-scenario EventStore conformance suite (including reopen durability)
    // through PgBouncer as kg_app with per-profile DEK encryption enabled.
    let shared_kms = Arc::new(InMemoryKeyStore::new());
    let cfg = stack.pgbouncer_adapter_config(16);
    let report = run_event_store_conformance_suite(|| {
        PostgresEventStore::connect(
            cfg.clone(),
            EphemeralPgStack::app_credentials(),
            Arc::clone(&shared_kms) as Arc<dyn KeyStore>,
        )
    })
    .expect("PostgresEventStore (encrypted via PgBouncer as kg_app) must pass full conformance");

    assert_eq!(report.scenarios_passed, 8);
    assert!(report.reopen_durability_verified);
    assert!(report.scenario_names.contains(&"reopen_durability"));

    // Also verify plaintext JSONB mode passes full 8-scenario conformance.
    let plain_report = run_event_store_conformance_suite(|| {
        PostgresEventStore::connect_plaintext(cfg.clone(), EphemeralPgStack::app_credentials())
    })
    .expect("PostgresEventStore (plaintext via PgBouncer as kg_app) must pass full conformance");
    assert_eq!(plain_report.scenarios_passed, 8);
    assert!(plain_report.reopen_durability_verified);
}

#[test]
fn r10_str_17_rls_negative_cross_tenant_and_unset_guc_isolation() {
    let stack = EphemeralPgStack::start();
    let kms = Arc::new(InMemoryKeyStore::new());
    let store = PostgresEventStore::connect(
        stack.pgbouncer_adapter_config(8),
        EphemeralPgStack::app_credentials(),
        Arc::clone(&kms) as Arc<dyn KeyStore>,
    )
    .expect("connect PostgresEventStore");

    for (profile, prompt_id) in [
        ("victim", "victim_secret_prompt"),
        ("attacker", "attacker_prompt"),
    ] {
        store
            .commit_command(make_commit(
                profile,
                "s1",
                Uuid::new_v4(),
                0,
                "attempt.apply",
                json!({"owner": profile}),
                vec![LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: prompt_id.to_owned(),
                    target_lp_ids: vec![format!("lp:{profile}")],
                    is_symbolic_fixture: true,
                }],
                json!({"owner": profile, "session_rev": 1}),
            ))
            .expect("seed tenant commit");
        store
            .save_checkpoint(profile)
            .expect("seed tenant checkpoint");
    }

    // Probe directly through PgBouncer as NOBYPASSRLS role kg_app.
    let mut app_conn = stack
        .connect_pgbouncer(PG_APP_USER, Some(PG_APP_PASS))
        .expect("connect kg_app via PgBouncer");

    // Victim scope sees exactly 1 row per table and zero attacker rows.
    app_conn.simple_query("BEGIN").unwrap();
    app_conn
        .query_params(
            "SELECT set_config('app.current_profile_id', $1, true)",
            &[PgParam::Text("victim".to_owned())],
        )
        .unwrap();
    for table in LEARNER_RLS_TABLES {
        let total = app_conn
            .simple_query(&format!("SELECT count(*) FROM {table}"))
            .unwrap()
            .rows[0]
            .u64(0)
            .unwrap();
        let leaked = app_conn
            .simple_query(&format!(
                "SELECT count(*) FROM {table} WHERE profile_id = 'attacker'"
            ))
            .unwrap()
            .rows[0]
            .u64(0)
            .unwrap();
        assert_eq!(total, 1, "victim must see 1 own row in {table}");
        assert_eq!(leaked, 0, "victim must see 0 attacker rows in {table}");
    }
    app_conn.simple_query("COMMIT").unwrap();

    // Immediately after COMMIT on the SAME pooled connection with NO set_config,
    // unset GUC must fail closed (0 rows across all 5 tables; zero PgBouncer leak).
    app_conn.simple_query("BEGIN").unwrap();
    for table in LEARNER_RLS_TABLES {
        let visible = app_conn
            .simple_query(&format!("SELECT count(*) FROM {table}"))
            .unwrap()
            .rows[0]
            .u64(0)
            .unwrap();
        assert_eq!(visible, 0, "unset GUC must see 0 rows in {table}");
    }
    app_conn.simple_query("COMMIT").unwrap();

    // Empty GUC '' must also fail closed (0 rows).
    app_conn.simple_query("BEGIN").unwrap();
    app_conn
        .query_params(
            "SELECT set_config('app.current_profile_id', $1, true)",
            &[PgParam::Text(String::new())],
        )
        .unwrap();
    for table in LEARNER_RLS_TABLES {
        let visible = app_conn
            .simple_query(&format!("SELECT count(*) FROM {table}"))
            .unwrap()
            .rows[0]
            .u64(0)
            .unwrap();
        assert_eq!(visible, 0, "empty GUC must see 0 rows in {table}");
    }
    app_conn.simple_query("COMMIT").unwrap();

    // Attacker scope sees 0 victim rows, cannot UPDATE/DELETE victim rows,
    // and receives SQLSTATE 42501 on every cross-tenant INSERT forgery attempt.
    app_conn.simple_query("BEGIN").unwrap();
    app_conn
        .query_params(
            "SELECT set_config('app.current_profile_id', $1, true)",
            &[PgParam::Text("attacker".to_owned())],
        )
        .unwrap();
    for table in LEARNER_RLS_TABLES {
        let victim_visible = app_conn
            .simple_query(&format!(
                "SELECT count(*) FROM {table} WHERE profile_id = 'victim'"
            ))
            .unwrap()
            .rows[0]
            .u64(0)
            .unwrap();
        assert_eq!(
            victim_visible, 0,
            "attacker must see 0 victim rows in {table}"
        );

        let del = app_conn
            .simple_query(&format!("DELETE FROM {table} WHERE profile_id = 'victim'"))
            .unwrap();
        assert_eq!(
            del.rows_affected, 0,
            "attacker DELETE on victim in {table} must affect 0 rows"
        );
    }
    let upd = app_conn
        .simple_query("UPDATE profiles SET status = 'deleted' WHERE profile_id = 'victim'")
        .unwrap();
    assert_eq!(
        upd.rows_affected, 0,
        "attacker UPDATE on victim profile must affect 0 rows"
    );
    app_conn.simple_query("COMMIT").unwrap();

    let forged_inserts = [
        (
            "profiles",
            "INSERT INTO profiles (profile_id, status, kms_key_ref) VALUES ('victim', 'active', 'forged')",
        ),
        (
            "learner_events",
            "INSERT INTO learner_events (profile_id, event_seq, session_id, session_rev, request_id, server_timestamp_ms, content_edition, payload_json) \
             VALUES ('victim', 999, 's1', 99, '00000000-0000-4000-8000-000000000099'::uuid, 1700000000000, 'ed', '{}'::jsonb)",
        ),
        (
            "session_heads",
            "INSERT INTO session_heads (profile_id, session_id, session_rev, last_event_seq, content_edition) \
             VALUES ('victim', 'forged_s', 1, 1, 'ed')",
        ),
        (
            "command_commits",
            "INSERT INTO command_commits (profile_id, request_id, session_id, method, request_hash, prev_session_rev, new_session_rev, event_seqs, server_timestamp_ms, response_json) \
             VALUES ('victim', '00000000-0000-4000-8000-000000000099'::uuid, 's1', 'm', 'h', 0, 1, '{999}'::bigint[], 1700000000000, '{}'::jsonb)",
        ),
        (
            "profile_checkpoints",
            "INSERT INTO profile_checkpoints (profile_id, schema_version, checkpoint_event_seq, projection_json) \
             VALUES ('victim', 1, 999, '{}'::jsonb)",
        ),
    ];

    for (table, forged_sql) in forged_inserts {
        app_conn.simple_query("BEGIN").unwrap();
        app_conn
            .query_params(
                "SELECT set_config('app.current_profile_id', $1, true)",
                &[PgParam::Text("attacker".to_owned())],
            )
            .unwrap();
        let err = app_conn
            .simple_query(forged_sql)
            .expect_err("cross-tenant INSERT forgery must be rejected by FORCE RLS");
        assert!(
            matches!(err, PgWireError::Server(ref srv) if srv.is_insufficient_privilege()),
            "expected SQLSTATE 42501 on forged INSERT into {table}, got: {err:?}"
        );
        app_conn.simple_query("ROLLBACK").unwrap();
    }

    // Direct queries against child hash partitions as kg_app must also fail closed
    // (denied with SQLSTATE 42501; child partitions also enforce FORCE RLS).
    app_conn.simple_query("BEGIN").unwrap();
    app_conn
        .query_params(
            "SELECT set_config('app.current_profile_id', $1, true)",
            &[PgParam::Text("victim".to_owned())],
        )
        .unwrap();
    let part_err = app_conn
        .simple_query("SELECT count(*) FROM learner_events_p00")
        .expect_err("direct child partition access by kg_app must be denied");
    assert!(
        matches!(part_err, PgWireError::Server(ref srv) if srv.is_insufficient_privilege()),
        "expected SQLSTATE 42501 on direct child partition probe, got: {part_err:?}"
    );
    app_conn.simple_query("ROLLBACK").unwrap();

    // Confirm victim's events and checkpoint remain completely intact.
    let victim_events = store.read_events("victim", 0).unwrap();
    assert_eq!(victim_events.len(), 1);
    assert!(store.load_checkpoint("victim").unwrap().is_some());
    app_conn.terminate();

    // Verify Drop removes the ephemeral /tmp cluster directory cleanly.
    let stack_root = stack.root().to_path_buf();
    drop(store);
    drop(stack);
    assert!(
        !stack_root.exists(),
        "RAII Drop guard must remove ephemeral /tmp directory {}",
        stack_root.display()
    );
}

#[test]
fn r10_str_18_checkpoint_k64_delta_replay_and_dek_crypto_shredding() {
    let stack = EphemeralPgStack::start();
    let kms = Arc::new(InMemoryKeyStore::new());
    let store = PostgresEventStore::connect(
        stack.pgbouncer_adapter_config(8),
        EphemeralPgStack::app_credentials(),
        Arc::clone(&kms) as Arc<dyn KeyStore>,
    )
    .expect("connect encrypted PostgresEventStore");

    // Commit 70 events with zero manual save_checkpoint calls to verify automatic
    // K = 64 checkpoint creation and bounded delta replay parity.
    let k64_profile = "r10-k64-learner";
    for rev in 0..70u64 {
        let payload = if rev == 0 {
            LearnerEventPayload::SessionStarted {
                session_id: "s1".to_owned(),
                content_edition: "live-pg-v1".to_owned(),
            }
        } else {
            LearnerEventPayload::AttemptApplied {
                session_id: "s1".to_owned(),
                prompt_id: format!("prompt_{rev}"),
                slot_id: Some("slot_a".to_owned()),
                accepted: true,
                display_mask: "[slot_a]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:k64_target".to_owned(),
                    kind: EvidenceKind::UnaidedCorrect,
                }],
            }
        };
        let out = store
            .commit_command(make_commit(
                k64_profile,
                "s1",
                Uuid::new_v4(),
                rev,
                "attempt.apply",
                json!({"rev": rev}),
                vec![payload],
                json!({"session_rev": rev + 1}),
            ))
            .expect("commit event in K=64 sequence");
        assert_eq!(out.status, CommitStatus::Committed);
    }

    // Inspect raw profile_checkpoints row directly in PostgreSQL as superuser.
    let mut admin = stack
        .connect_direct(PG_ADMIN_USER, Some(PG_ADMIN_PASS), PG_DB_NAME)
        .expect("admin connect");
    let cp_raw = admin
        .query_params(
            "SELECT checkpoint_event_seq, projection_enc IS NOT NULL, projection_json IS NULL \
             FROM profile_checkpoints WHERE profile_id = $1",
            &[PgParam::Text(k64_profile.to_owned())],
        )
        .expect("query raw profile_checkpoints");
    assert_eq!(cp_raw.rows.len(), 1);
    assert_eq!(
        cp_raw.rows[0].u64(0).unwrap(),
        DEFAULT_CHECKPOINT_CADENCE,
        "auto-checkpoint must be persisted exactly at seq=64"
    );
    assert_eq!(
        cp_raw.rows[0].text(1).unwrap(),
        "t",
        "projection_enc must be populated"
    );
    assert_eq!(
        cp_raw.rows[0].text(2).unwrap(),
        "t",
        "projection_json must be NULL"
    );

    let cp = store
        .load_checkpoint(k64_profile)
        .expect("load_checkpoint")
        .expect("checkpoint at seq 64 must exist");
    assert_eq!(cp.checkpoint_event_seq, DEFAULT_CHECKPOINT_CADENCE);

    let delta = store
        .read_events(k64_profile, cp.checkpoint_event_seq)
        .unwrap();
    assert_eq!(
        delta.len(),
        6,
        "bounded delta after seq=64 must contain exactly 6 events"
    );
    assert_eq!(
        store.load_projection(k64_profile).unwrap(),
        store.rebuild_projection_from_scratch(k64_profile).unwrap(),
        "checkpoint + bounded delta replay must match full scratch replay"
    );

    // Exercise per-profile DEK envelope encryption and crypto-shredding.
    let victim = "r10-shred-victim";
    let bystander = "r10-shred-bystander";
    let sentinels = [
        "SECRET_PROMPT_KANJI_98765",
        "lp:secret_grammar_777",
        "SECRET_MASK_ALPHA_42",
        "SECRET_TICKET_XYZ_99",
    ];

    store
        .commit_command(make_commit(
            victim,
            "s1",
            Uuid::new_v4(),
            0,
            "attempt.apply",
            json!({"step": 1}),
            vec![
                LearnerEventPayload::AttemptApplied {
                    session_id: "s1".to_owned(),
                    prompt_id: sentinels[0].to_owned(),
                    slot_id: Some("slot_secret".to_owned()),
                    accepted: true,
                    display_mask: sentinels[2].to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: sentinels[1].to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                },
                LearnerEventPayload::FeedbackSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: sentinels[0].to_owned(),
                    kind: "unseen_alt_challenge".to_owned(),
                    ticket_id: sentinels[3].to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: sentinels[1].to_owned(),
                        kind: EvidenceKind::AbstainUnseenAlt,
                    }],
                },
            ],
            json!({"session_rev": 1}),
        ))
        .expect("commit victim events");
    store
        .save_checkpoint(victim)
        .expect("save victim checkpoint");

    store
        .commit_command(make_commit(
            bystander,
            "s1",
            Uuid::new_v4(),
            0,
            "attempt.apply",
            json!({"step": 1}),
            vec![LearnerEventPayload::AttemptApplied {
                session_id: "s1".to_owned(),
                prompt_id: "bystander_prompt_ok".to_owned(),
                slot_id: Some("slot_b".to_owned()),
                accepted: true,
                display_mask: "[slot_b]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:bystander_ok".to_owned(),
                    kind: EvidenceKind::UnaidedCorrect,
                }],
            }],
            json!({"session_rev": 1}),
        ))
        .expect("commit bystander event");
    store
        .save_checkpoint(bystander)
        .expect("save bystander checkpoint");

    // Inspect raw ciphertext stored in PG19 BEFORE deletion and snapshot it as a
    // simulated immutable PITR WAL backup.
    let victim_key_ref = admin
        .query_params(
            "SELECT kms_key_ref FROM profiles WHERE profile_id = $1",
            &[PgParam::Text(victim.to_owned())],
        )
        .unwrap()
        .rows[0]
        .text(0)
        .unwrap()
        .to_owned();

    let raw_events = admin
        .query_params(
            "SELECT event_seq, session_id, session_rev, request_id, server_timestamp_ms, \
             content_edition, payload_enc, payload_json \
             FROM learner_events WHERE profile_id = $1 ORDER BY event_seq ASC",
            &[PgParam::Text(victim.to_owned())],
        )
        .unwrap();
    assert_eq!(raw_events.rows.len(), 2);

    let mut backup_events = Vec::new();
    let active_dek = kms
        .get_dek(&victim_key_ref)
        .unwrap()
        .expect("active DEK must exist before deletion");

    for row in &raw_events.rows {
        let seq = row.u64(0).unwrap();
        assert!(
            row.opt_text(7).unwrap().is_none(),
            "payload_json must be NULL"
        );
        let enc = row
            .opt_bytea(6)
            .unwrap()
            .expect("payload_enc must be non-NULL");
        for sentinel in sentinels {
            assert!(
                !contains_subslice(&enc, sentinel.as_bytes()),
                "raw payload_enc on disk must never contain plaintext sentinel '{sentinel}'"
            );
        }
        // Verify active DEK decrypts the snapshot cleanly before shredding.
        let pt = envelope_decrypt(&active_dek, &event_envelope_aad(victim, seq), &enc)
            .expect("captured event ciphertext must decrypt before shredding");
        assert!(
            contains_subslice(&pt, sentinels[0].as_bytes()),
            "decrypted plaintext must recover original sentinel"
        );
        backup_events.push((
            seq,
            row.text(1).unwrap().to_owned(),
            row.u64(2).unwrap(),
            row.text(3).unwrap().to_owned(),
            row.i64(4).unwrap(),
            row.text(5).unwrap().to_owned(),
            enc,
        ));
    }

    let raw_cp = admin
        .query_params(
            "SELECT schema_version, checkpoint_event_seq, projection_enc, projection_json \
             FROM profile_checkpoints WHERE profile_id = $1",
            &[PgParam::Text(victim.to_owned())],
        )
        .unwrap();
    assert_eq!(raw_cp.rows.len(), 1);
    assert!(
        raw_cp.rows[0].opt_text(3).unwrap().is_none(),
        "projection_json must be NULL"
    );
    let backup_cp_schema = raw_cp.rows[0].i64(0).unwrap();
    let backup_cp_seq = raw_cp.rows[0].u64(1).unwrap();
    let backup_cp_enc = raw_cp.rows[0]
        .opt_bytea(2)
        .unwrap()
        .expect("projection_enc must be non-NULL");
    for sentinel in sentinels {
        assert!(
            !contains_subslice(&backup_cp_enc, sentinel.as_bytes()),
            "raw projection_enc on disk must never contain plaintext sentinel '{sentinel}'"
        );
    }
    let cp_pt = envelope_decrypt(
        &active_dek,
        &checkpoint_envelope_aad(victim, backup_cp_seq),
        &backup_cp_enc,
    )
    .expect("captured checkpoint ciphertext must decrypt before shredding");
    assert!(contains_subslice(&cp_pt, sentinels[1].as_bytes()));
    drop(active_dek);

    // Delete / crypto-shred victim profile.
    let deleted_count = store
        .delete_profile(victim)
        .expect("delete_profile must succeed");
    assert!(deleted_count >= 5);
    assert_eq!(
        store.delete_profile(victim).unwrap(),
        0,
        "second delete_profile must be idempotent and return 0"
    );

    // Verify profiles.status = 'deleted', deleted_at IS NOT NULL, and DEK is gone.
    let status_row = admin
        .query_params(
            "SELECT status, deleted_at IS NOT NULL FROM profiles WHERE profile_id = $1",
            &[PgParam::Text(victim.to_owned())],
        )
        .unwrap();
    assert_eq!(status_row.rows[0].text(0).unwrap(), "deleted");
    assert_eq!(status_row.rows[0].text(1).unwrap(), "t");
    assert!(
        kms.get_dek(&victim_key_ref).unwrap().is_none(),
        "DEK for deleted profile must be permanently removed from KeyStore"
    );

    // Simulate immutable PITR backup restoration of historical ciphertexts into PG19:
    // without the shredded DEK, reading events or checkpoints must fail cleanly.
    for (seq, session_id, session_rev, req_id, ts, edition, enc) in &backup_events {
        admin
            .query_params(
                "INSERT INTO learner_events ( \
                    profile_id, event_seq, session_id, session_rev, request_id, \
                    server_timestamp_ms, content_edition, payload_enc, payload_json \
                 ) VALUES ($1, $2, $3, $4, $5::uuid, $6, $7, $8, NULL)",
                &[
                    PgParam::Text(victim.to_owned()),
                    PgParam::Int8(*seq as i64),
                    PgParam::Text(session_id.clone()),
                    PgParam::Int8(*session_rev as i64),
                    PgParam::Text(req_id.clone()),
                    PgParam::Int8(*ts),
                    PgParam::Text(edition.clone()),
                    PgParam::Bytea(enc.clone()),
                ],
            )
            .expect("restore simulated PITR backup event row");
    }
    admin
        .query_params(
            "INSERT INTO profile_checkpoints ( \
                profile_id, schema_version, checkpoint_event_seq, projection_enc, projection_json \
             ) VALUES ($1, $2, $3, $4, NULL)",
            &[
                PgParam::Text(victim.to_owned()),
                PgParam::Int8(backup_cp_schema),
                PgParam::Int8(backup_cp_seq as i64),
                PgParam::Bytea(backup_cp_enc),
            ],
        )
        .expect("restore simulated PITR backup checkpoint row");

    let read_err = store
        .read_events(victim, 0)
        .expect_err("restored backup events must be permanently undecryptable after DEK shred");
    assert!(
        matches!(read_err, StoreError::CorruptLog(ref msg) if msg.contains("shredded")),
        "expected shredded DEK error on read_events, got: {read_err:?}"
    );

    let cp_err = store
        .load_checkpoint(victim)
        .expect_err("restored backup checkpoint must be permanently undecryptable after DEK shred");
    assert!(
        matches!(cp_err, StoreError::CorruptLog(ref msg) if msg.contains("shredded")),
        "expected shredded DEK error on load_checkpoint, got: {cp_err:?}"
    );

    // New writes to a deleted profile are rejected fail-closed.
    let write_deleted = store.commit_command(make_commit(
        victim,
        "s2",
        Uuid::new_v4(),
        0,
        "session.next",
        json!({"session_id": "s2"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s2".to_owned(),
            content_edition: "live-pg-v1".to_owned(),
        }],
        json!({}),
    ));
    assert!(
        matches!(write_deleted, Err(StoreError::InvalidArgument(_))),
        "writes to deleted profile must fail closed, got: {write_deleted:?}"
    );

    // Bystander profile remains 100% untouched, readable, and writable.
    let bystander_proj = store.load_projection(bystander).unwrap();
    assert_eq!(
        bystander_proj.lp_evidence["lp:bystander_ok"].unaided_correct,
        1
    );
    assert!(store.load_checkpoint(bystander).unwrap().is_some());
    let next_bystander = store
        .commit_command(make_commit(
            bystander,
            "s1",
            Uuid::new_v4(),
            1,
            "session.hint",
            json!({"step": 2}),
            vec![LearnerEventPayload::HintIssued {
                session_id: "s1".to_owned(),
                prompt_id: "bystander_prompt_ok".to_owned(),
                hint_level: 1,
            }],
            json!({"session_rev": 2}),
        ))
        .expect("bystander must continue committing normally");
    assert_eq!(next_bystander.session_rev, 2);
    admin.terminate();
}

#[test]
fn wire_auth_modes_tls_fail_closed_and_bounded_pool_multiplexing() {
    let stack = EphemeralPgStack::start_with_pool_size(8);

    // Create dedicated trust and md5 roles on PG19 to verify all three auth paths
    // plus Unix domain socket transport and invalid-password rejection.
    let mut admin = stack
        .connect_direct(PG_ADMIN_USER, Some(PG_ADMIN_PASS), PG_DB_NAME)
        .expect("admin connect");
    admin
        .simple_query(
            "BEGIN; \
             CREATE ROLE kg_trust LOGIN NOBYPASSRLS NOSUPERUSER; \
             SET LOCAL password_encryption = 'md5'; \
             CREATE ROLE kg_md5 LOGIN NOBYPASSRLS NOSUPERUSER PASSWORD 'md5_test_password'; \
             COMMIT;",
        )
        .expect("create trust and md5 auth test roles");
    admin.terminate();

    // Verify trust authentication over TCP.
    let mut trust_conn = stack
        .connect_direct("kg_trust", None, PG_DB_NAME)
        .expect("trust auth must succeed");
    assert_eq!(
        trust_conn.simple_query("SELECT current_user").unwrap().rows[0]
            .text(0)
            .unwrap(),
        "kg_trust"
    );
    trust_conn.terminate();

    // Verify MD5 challenge-response authentication over TCP.
    let mut md5_conn = stack
        .connect_direct("kg_md5", Some("md5_test_password"), PG_DB_NAME)
        .expect("md5 auth must succeed");
    assert_eq!(
        md5_conn.simple_query("SELECT current_user").unwrap().rows[0]
            .text(0)
            .unwrap(),
        "kg_md5"
    );
    md5_conn.terminate();

    // Verify Unix domain socket transport works with SCRAM-SHA-256.
    #[cfg(unix)]
    {
        let sock_path = stack.root().join(format!(".s.PGSQL.{}", stack.pg_port));
        let mut unix_conn = PgConn::connect(&PgConnectOptions {
            endpoint: PgEndpoint::UnixSocket(sock_path),
            user: PG_APP_USER.to_owned(),
            password: Some(PG_APP_PASS.to_owned()),
            database: PG_DB_NAME.to_owned(),
            application_name: "kg-unix-test".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(5),
        })
        .expect("Unix socket SCRAM-SHA-256 connect must succeed");
        assert_eq!(
            unix_conn.simple_query("SELECT 42").unwrap().rows[0]
                .i64(0)
                .unwrap(),
            42
        );
        unix_conn.terminate();
    }

    // Verify bad password fails cleanly through PgBouncer.
    let bad_pw = stack.connect_pgbouncer(PG_APP_USER, Some("wrong_password"));
    assert!(bad_pw.is_err(), "wrong password must be rejected");

    // Verify SQLSTATE 23505 (unique_violation) is accurately parsed from live PG19.
    let mut dup_conn = stack
        .connect_pgbouncer(PG_APP_USER, Some(PG_APP_PASS))
        .expect("connect kg_app for 23505 check");
    dup_conn.simple_query("BEGIN").unwrap();
    dup_conn
        .query_params(
            "SELECT set_config('app.current_profile_id', $1, true)",
            &[PgParam::Text("dup-check".to_owned())],
        )
        .unwrap();
    dup_conn
        .simple_query(
            "INSERT INTO profiles (profile_id, status, kms_key_ref) VALUES ('dup-check', 'active', 'k1')",
        )
        .unwrap();
    let dup_err = dup_conn
        .simple_query(
            "INSERT INTO profiles (profile_id, status, kms_key_ref) VALUES ('dup-check', 'active', 'k2')",
        )
        .expect_err("duplicate PK must raise 23505");
    assert!(
        matches!(dup_err, PgWireError::Server(ref srv) if srv.is_unique_violation()),
        "expected SQLSTATE 23505 unique_violation, got: {dup_err:?}"
    );
    dup_conn.simple_query("ROLLBACK").unwrap();
    dup_conn.terminate();

    // Verify PostgresTlsMode::Require / VerifyCa / VerifyFull fail closed on connect.
    let kms = Arc::new(InMemoryKeyStore::new());
    for mode in [
        PostgresTlsMode::Require,
        PostgresTlsMode::VerifyCa,
        PostgresTlsMode::VerifyFull,
    ] {
        let mut cfg = stack.pgbouncer_adapter_config(4);
        cfg.tls_mode = mode;
        let err = PostgresEventStore::connect(
            cfg,
            EphemeralPgStack::app_credentials(),
            Arc::clone(&kms) as Arc<dyn KeyStore>,
        )
        .err()
        .expect("TLS-enforcing mode must fail closed on cleartext loopback client");
        assert!(
            matches!(err, StoreError::InvalidArgument(_)),
            "expected InvalidArgument fail-closed TLS error, got: {err:?}"
        );
    }

    // Stress bounded pool (max_pool_connections = 8) across 64 concurrent threads
    // targeting 32 distinct profiles through PgBouncer (default_pool_size = 8).
    let store = Arc::new(
        PostgresEventStore::connect(
            stack.pgbouncer_adapter_config(8),
            EphemeralPgStack::app_credentials(),
            Arc::clone(&kms) as Arc<dyn KeyStore>,
        )
        .expect("connect pooled PostgresEventStore"),
    );

    const THREADS: usize = 64;
    const COMMITS_PER_THREAD: u64 = 4;
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let s = Arc::clone(&store);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let profile = format!("pool-profile-{:02}", tid % 32);
            let session = format!("sess-{tid}");
            b.wait();
            for rev in 0..COMMITS_PER_THREAD {
                let out = s
                    .commit_command(make_commit(
                        &profile,
                        &session,
                        Uuid::new_v4(),
                        rev,
                        "attempt.apply",
                        json!({"tid": tid, "rev": rev}),
                        vec![LearnerEventPayload::AttemptApplied {
                            session_id: session.clone(),
                            prompt_id: format!("p_{tid}_{rev}"),
                            slot_id: Some("slot_a".to_owned()),
                            accepted: true,
                            display_mask: "[slot_a]".to_owned(),
                            evidence: vec![LpEvidenceRecord {
                                lp_id: format!("lp:{profile}"),
                                kind: EvidenceKind::UnaidedCorrect,
                            }],
                        }],
                        json!({"tid": tid, "session_rev": rev + 1}),
                    ))
                    .expect("pooled concurrent commit must succeed");
                assert_eq!(out.status, CommitStatus::Committed);
                assert_eq!(out.session_rev, rev + 1);
            }
            let proj = s
                .load_projection(&profile)
                .expect("pooled read must succeed");
            assert_eq!(proj.profile_id, profile);
        }));
    }

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }

    // Verify every one of the 32 profiles has exactly 8 contiguous events (2 threads x 4 commits)
    // and zero cross-tenant LP contamination.
    for pid in 0..32 {
        let profile = format!("pool-profile-{pid:02}");
        let events = store.read_events(&profile, 0).unwrap();
        assert_eq!(events.len(), 8);
        assert_eq!(
            events.iter().map(|e| e.seq).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
        let proj = store.load_projection(&profile).unwrap();
        assert_eq!(proj.lp_evidence.len(), 1);
        assert_eq!(
            proj.lp_evidence[&format!("lp:{profile}")].unaided_correct,
            8
        );
    }
}
