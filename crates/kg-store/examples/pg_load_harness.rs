#![forbid(unsafe_code)]

//! Standalone PostgreSQL 19.0 + PgBouncer 1.26.1 load & isolation harness
//! implementing `R10-LOAD-01..03` (`docs/spec/postgres-scale-adapter.md` §1 & §7).
//!
//! Spins up an unprivileged ephemeral `/tmp/` PostgreSQL 19.0 instance
//! (`synchronous_commit = on`, `fsync = on`) fronted by PgBouncer 1.26.1
//! (`pool_mode = transaction`) with a `NOBYPASSRLS` `kg_app` role, runs:
//! - `R10-LOAD-01`: Bulk-seeding `N` profiles across all 64 hash partitions + `ANALYZE`.
//! - `R10-LOAD-02`: `C` concurrent client threads executing mixed reads
//!   (`load_projection` / `session_rev`) and mutating submits (`commit_command`)
//!   through `PostgresEventStore` + PgBouncer transaction pooling.
//! - `R10-LOAD-03`: Concurrent duplicate `request_id` retry storms + concurrent
//!   cross-tenant RLS probes under `NOBYPASSRLS` `kg_app` + direct PG19 audit
//!   for zero double-credits and zero RLS leaks.
//!
//! Zero external crates beyond existing `kg-store` dependencies; bulletproof
//! RAII `Drop` teardown removes all ephemeral processes and `/tmp/` state.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use kg_store::{
    CommitInput, CommitStatus, EventStore, EvidenceKind, KeyStore, LEARNER_RLS_TABLES,
    LearnerEventPayload, LpEvidenceRecord, POSTGRES_HASH_PARTITIONS, POSTGRES_INIT_SQL, PgConn,
    PgConnectOptions, PgEndpoint, PgParam, PgWireError, PostgresAdapterConfig, PostgresCredentials,
    PostgresEventStore, PostgresTlsMode, ProfileDek, StoreError, ensure_outside_git_repo,
    request_fingerprint,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use uuid::Uuid;

pub const REPORT_SCHEMA: &str = "kotogram-pg-load-report/v1";

const INITDB_BIN: &str = "/usr/lib/postgresql/19/bin/initdb";
const PG_CTL_BIN: &str = "/usr/lib/postgresql/19/bin/pg_ctl";
const PGBOUNCER_BIN: &str = "/usr/sbin/pgbouncer";

const PG_ADMIN_USER: &str = "postgres";
const PG_ADMIN_PASS: &str = "kg_load_admin_ephemeral_pw";
const PG_APP_USER: &str = "kg_app";
const PG_APP_PASS: &str = "kg_load_app_ephemeral_pw";
const PG_DB_NAME: &str = "kotogram";
const LOAD_KEY_PREFIX: &str = "load-kms:v1:";
const CONTENT_EDITION: &str = "load-pg-v1";
const SEED_TIMESTAMP_MS: i64 = 1_700_000_000_000;

/// Runtime configuration for the PostgreSQL load harness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadConfig {
    pub profiles: u64,
    pub clients: usize,
    pub ops_per_client: usize,
    pub replicas: usize,
    pub replica_max_pool: u32,
    pub pgb_default_pool_size: u32,
    pub pgb_reserve_pool_size: u32,
    pub pgb_max_client_conn: u32,
    pub pg_max_connections: u32,
    pub pg_shared_buffers: String,
    pub pg_synchronous_commit: bool,
    pub pg_fsync: bool,
    pub encryption_mode: String,
    pub slo_p95_ms: f64,
    pub slo_p99_ms: f64,
    pub require_all_partitions: bool,
    pub json_output: bool,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self::for_scale(50_000, 500, 10)
    }
}

impl LoadConfig {
    /// Build a sensibly tuned configuration for the requested `(profiles, clients, ops_per_client)`.
    #[must_use]
    pub fn for_scale(profiles: u64, clients: usize, ops_per_client: usize) -> Self {
        let replicas = if clients >= 200 {
            5
        } else if clients >= 32 {
            2
        } else {
            1
        };
        let per_replica_needed = clients.div_ceil(replicas).clamp(4, 100) as u32;
        let pgb_default_pool_size = if clients >= 200 {
            64
        } else if clients >= 32 {
            12
        } else {
            4
        };
        let pgb_reserve_pool_size = if clients >= 200 { 16 } else { 4 };
        let pgb_max_client_conn = (clients as u32).saturating_mul(2).max(1000);
        let pg_max_connections = (pgb_default_pool_size + pgb_reserve_pool_size + 40).max(200);
        let pg_shared_buffers = if profiles >= 10_000 {
            "256MB".to_owned()
        } else {
            "64MB".to_owned()
        };

        Self {
            profiles,
            clients,
            ops_per_client,
            replicas,
            replica_max_pool: per_replica_needed,
            pgb_default_pool_size,
            pgb_reserve_pool_size,
            pgb_max_client_conn,
            pg_max_connections,
            pg_shared_buffers,
            pg_synchronous_commit: true,
            pg_fsync: true,
            encryption_mode: "envelope".to_owned(),
            slo_p95_ms: 150.0,
            slo_p99_ms: 400.0,
            require_all_partitions: profiles >= 500,
            json_output: false,
        }
    }

    /// Validate configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), String> {
        if self.profiles < 4 {
            return Err(format!("--profiles must be >= 4, got {}", self.profiles));
        }
        if self.clients < 2 {
            return Err(format!("--clients must be >= 2, got {}", self.clients));
        }
        if self.ops_per_client < 2 {
            return Err(format!(
                "--ops-per-client must be >= 2, got {}",
                self.ops_per_client
            ));
        }
        if self.profiles < (self.clients as u64 + 4) {
            return Err(format!(
                "--profiles ({}) must be >= --clients + 4 ({})",
                self.profiles,
                self.clients + 4
            ));
        }
        if self.replicas == 0 {
            return Err("--replicas must be >= 1".to_owned());
        }
        if self.replica_max_pool == 0 || self.replica_max_pool > 128 {
            return Err(format!(
                "--replica-max-pool must be in 1..=128, got {}",
                self.replica_max_pool
            ));
        }
        if self.pgb_default_pool_size == 0 {
            return Err("--pgb-pool-size must be >= 1".to_owned());
        }
        if !self.slo_p95_ms.is_finite() || self.slo_p95_ms <= 0.0 {
            return Err(format!("--slo-p95-ms must be > 0, got {}", self.slo_p95_ms));
        }
        if !self.slo_p99_ms.is_finite() || self.slo_p99_ms <= 0.0 {
            return Err(format!("--slo-p99-ms must be > 0, got {}", self.slo_p99_ms));
        }
        if self.encryption_mode != "envelope" && self.encryption_mode != "plaintext" {
            return Err(format!(
                "unsupported encryption_mode '{}', expected 'envelope' or 'plaintext'",
                self.encryption_mode
            ));
        }
        Ok(())
    }
}

/// Verified runtime environment metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentInfo {
    pub postgres_version: String,
    pub pgbouncer_version: String,
    pub app_role: String,
    pub app_rolsuper: bool,
    pub app_rolbypassrls: bool,
    pub rls_tables_forced: usize,
    pub hash_partitions_rls_forced: u64,
    pub stack_boot_ms: f64,
    pub pool_warmup_ms: f64,
}

/// `R10-LOAD-01` bulk-seed & 64-partition verification metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadSeedMetrics {
    pub target_profiles: u64,
    pub seeded_profiles: u64,
    pub seeded_events: u64,
    pub seeded_session_heads: u64,
    pub seeded_command_commits: u64,
    pub partitions_total: u32,
    pub partitions_populated: u32,
    pub command_commits_partitions_populated: u32,
    pub partition_min_rows: u64,
    pub partition_max_rows: u64,
    pub partition_balance_ratio: f64,
    pub analyze_completed: bool,
    pub seed_duration_ms: f64,
}

/// `R10-LOAD-02` concurrent mixed read/commit latency and throughput metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadThroughputMetrics {
    pub clients: usize,
    pub count: usize,
    pub read_count: usize,
    pub load_projection_count: usize,
    pub session_rev_count: usize,
    pub commit_count: usize,
    pub committed_new_count: usize,
    pub idempotent_replay_count: usize,
    pub read_p50_ms: f64,
    pub read_p95_ms: f64,
    pub read_p99_ms: f64,
    pub commit_p50_ms: f64,
    pub commit_p95_ms: f64,
    pub commit_p99_ms: f64,
    pub overall_p50_ms: f64,
    pub overall_p95_ms: f64,
    pub overall_p99_ms: f64,
    pub overall_max_ms: f64,
    pub load_duration_ms: f64,
    pub achieved_ops_per_sec: f64,
    pub deadlock_errors: u64,
    pub pg_stat_deadlocks_delta: u64,
    pub lock_timeout_errors: u64,
    pub unexpected_errors: u64,
    pub expected_session_rev_conflicts: u64,
    pub peak_pg_app_backends: u64,
    pub sample_unexpected_errors: Vec<String>,
}

/// `R10-LOAD-03` retry-storm idempotency & cross-tenant RLS isolation metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadIsolationMetrics {
    pub retry_storm_groups: usize,
    pub retry_storm_threads_per_group: usize,
    pub retry_storm_waves: usize,
    pub retry_storm_committed: u64,
    pub retry_storm_replays: u64,
    pub retry_storm_payload_mismatch_verified: u64,
    pub rls_probe_threads: usize,
    pub rls_probes_executed: u64,
    pub rls_forged_inserts_rejected: u64,
    pub rls_leaks: u64,
    pub double_credits: u64,
    pub audit_profiles_verified: u64,
    pub audit_event_seq_gaps: u64,
    pub audit_duration_ms: f64,
}

/// Top-level machine-readable load verification report (`kotogram-pg-load-report/v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadReport {
    pub schema: String,
    pub passed: bool,
    pub failures: Vec<String>,
    pub config: LoadConfig,
    pub environment: EnvironmentInfo,
    pub r10_load_01: LoadSeedMetrics,
    pub r10_load_02: LoadThroughputMetrics,
    pub r10_load_03: LoadIsolationMetrics,
}

/// Evaluate every `R10-LOAD-01..03` SLO and correctness invariant fail-closed.
#[must_use]
pub fn evaluate_slo(
    cfg: &LoadConfig,
    seed: &LoadSeedMetrics,
    throughput: &LoadThroughputMetrics,
    isolation: &LoadIsolationMetrics,
) -> Vec<String> {
    let mut failures = Vec::new();

    // R10-LOAD-01 assertions
    if seed.seeded_profiles != seed.target_profiles {
        failures.push(format!(
            "R10-LOAD-01: seeded_profiles ({}) != target_profiles ({})",
            seed.seeded_profiles, seed.target_profiles
        ));
    }
    if seed.seeded_events != seed.target_profiles {
        failures.push(format!(
            "R10-LOAD-01: seeded_events ({}) != target_profiles ({})",
            seed.seeded_events, seed.target_profiles
        ));
    }
    if seed.seeded_session_heads != seed.target_profiles {
        failures.push(format!(
            "R10-LOAD-01: seeded_session_heads ({}) != target_profiles ({})",
            seed.seeded_session_heads, seed.target_profiles
        ));
    }
    if seed.seeded_command_commits != seed.target_profiles {
        failures.push(format!(
            "R10-LOAD-01: seeded_command_commits ({}) != target_profiles ({})",
            seed.seeded_command_commits, seed.target_profiles
        ));
    }
    if cfg.require_all_partitions && seed.partitions_populated != POSTGRES_HASH_PARTITIONS {
        failures.push(format!(
            "R10-LOAD-01: learner_events partitions_populated ({}) != {POSTGRES_HASH_PARTITIONS}",
            seed.partitions_populated
        ));
    }
    if cfg.require_all_partitions
        && seed.command_commits_partitions_populated != POSTGRES_HASH_PARTITIONS
    {
        failures.push(format!(
            "R10-LOAD-01: command_commits partitions_populated ({}) != {POSTGRES_HASH_PARTITIONS}",
            seed.command_commits_partitions_populated
        ));
    }
    if !seed.analyze_completed {
        failures.push("R10-LOAD-01: ANALYZE did not complete".to_owned());
    }

    // R10-LOAD-02 SLO & error assertions
    if throughput.count == 0 {
        failures.push("R10-LOAD-02: zero operations recorded".to_owned());
    }
    if throughput.read_count == 0 || throughput.commit_count == 0 {
        failures.push(format!(
            "R10-LOAD-02: mixed workload requires both reads ({}) and commits ({})",
            throughput.read_count, throughput.commit_count
        ));
    }
    if !throughput.overall_p95_ms.is_finite() || throughput.overall_p95_ms >= cfg.slo_p95_ms {
        failures.push(format!(
            "R10-LOAD-02: overall_p95_ms ({:.2}ms) breached SLO (< {:.2}ms)",
            throughput.overall_p95_ms, cfg.slo_p95_ms
        ));
    }
    if !throughput.overall_p99_ms.is_finite() || throughput.overall_p99_ms >= cfg.slo_p99_ms {
        failures.push(format!(
            "R10-LOAD-02: overall_p99_ms ({:.2}ms) breached SLO (< {:.2}ms)",
            throughput.overall_p99_ms, cfg.slo_p99_ms
        ));
    }
    if throughput.deadlock_errors != 0 {
        failures.push(format!(
            "R10-LOAD-02: deadlock_errors ({}) != 0",
            throughput.deadlock_errors
        ));
    }
    if throughput.pg_stat_deadlocks_delta != 0 {
        failures.push(format!(
            "R10-LOAD-02: pg_stat_database.deadlocks delta ({}) != 0",
            throughput.pg_stat_deadlocks_delta
        ));
    }
    if throughput.lock_timeout_errors != 0 {
        failures.push(format!(
            "R10-LOAD-02: lock_timeout_errors ({}) != 0",
            throughput.lock_timeout_errors
        ));
    }
    if throughput.unexpected_errors != 0 {
        failures.push(format!(
            "R10-LOAD-02: unexpected_errors ({}) != 0",
            throughput.unexpected_errors
        ));
    }
    let backend_budget = u64::from(cfg.pgb_default_pool_size + cfg.pgb_reserve_pool_size);
    if throughput.peak_pg_app_backends > backend_budget {
        failures.push(format!(
            "R10-LOAD-02: peak_pg_app_backends ({}) exceeded PgBouncer pool budget ({backend_budget})",
            throughput.peak_pg_app_backends
        ));
    }

    // R10-LOAD-03 isolation & idempotency assertions
    let expected_storm_commits =
        (isolation.retry_storm_groups * isolation.retry_storm_waves) as u64;
    let expected_storm_replays = (isolation.retry_storm_groups
        * isolation.retry_storm_waves
        * isolation.retry_storm_threads_per_group.saturating_sub(1))
        as u64;
    if expected_storm_commits == 0 {
        failures.push("R10-LOAD-03: retry storm did not run".to_owned());
    }
    if isolation.retry_storm_committed != expected_storm_commits {
        failures.push(format!(
            "R10-LOAD-03: retry_storm_committed ({}) != expected ({expected_storm_commits})",
            isolation.retry_storm_committed
        ));
    }
    if isolation.retry_storm_replays != expected_storm_replays {
        failures.push(format!(
            "R10-LOAD-03: retry_storm_replays ({}) != expected ({expected_storm_replays})",
            isolation.retry_storm_replays
        ));
    }
    if isolation.retry_storm_payload_mismatch_verified != isolation.retry_storm_groups as u64 {
        failures.push(format!(
            "R10-LOAD-03: retry_storm_payload_mismatch_verified ({}) != expected ({})",
            isolation.retry_storm_payload_mismatch_verified, isolation.retry_storm_groups
        ));
    }
    if isolation.rls_probes_executed == 0 {
        failures.push("R10-LOAD-03: zero RLS probes executed".to_owned());
    }
    if isolation.rls_forged_inserts_rejected == 0 {
        failures.push("R10-LOAD-03: zero forged cross-tenant inserts tested".to_owned());
    }
    if isolation.rls_leaks != 0 {
        failures.push(format!(
            "R10-LOAD-03: rls_leaks ({}) != 0",
            isolation.rls_leaks
        ));
    }
    if isolation.double_credits != 0 {
        failures.push(format!(
            "R10-LOAD-03: double_credits ({}) != 0",
            isolation.double_credits
        ));
    }
    if isolation.audit_event_seq_gaps != 0 {
        failures.push(format!(
            "R10-LOAD-03: audit_event_seq_gaps ({}) != 0",
            isolation.audit_event_seq_gaps
        ));
    }

    failures
}

/// Lock-free deterministic per-profile KMS backing 50,000+ bulk-seeded profiles
/// with full `R10-STR-18` per-profile 256-bit DEK envelope encryption.
struct LoadKeyStore {
    master_secret: [u8; 32],
    has_overrides: AtomicBool,
    overrides: Mutex<HashMap<String, Option<ProfileDek>>>,
}

impl LoadKeyStore {
    fn new() -> Self {
        let master = ProfileDek::generate();
        let bytes = *master.as_bytes();
        Self {
            master_secret: bytes,
            has_overrides: AtomicBool::new(false),
            overrides: Mutex::new(HashMap::new()),
        }
    }

    fn derive_dek(&self, kms_key_ref: &str) -> ProfileDek {
        let mut hasher = Sha256::new();
        hasher.update(b"kotogram-load-dek-v1\0");
        hasher.update(self.master_secret);
        hasher.update(b"\0");
        hasher.update(kms_key_ref.as_bytes());
        let bytes: [u8; 32] = hasher.finalize().into();
        ProfileDek::from_bytes(bytes)
    }
}

impl Drop for LoadKeyStore {
    fn drop(&mut self) {
        self.master_secret.fill(0);
        std::hint::black_box(&self.master_secret);
    }
}

impl KeyStore for LoadKeyStore {
    fn get_dek(&self, kms_key_ref: &str) -> Result<Option<ProfileDek>, StoreError> {
        if self.has_overrides.load(Ordering::Acquire) {
            let guard = self
                .overrides
                .lock()
                .map_err(|_| StoreError::Database("load key store mutex poisoned".to_owned()))?;
            if let Some(entry) = guard.get(kms_key_ref) {
                return Ok(entry.clone());
            }
        }
        if kms_key_ref.starts_with(LOAD_KEY_PREFIX) {
            return Ok(Some(self.derive_dek(kms_key_ref)));
        }
        Ok(None)
    }

    fn create_dek(&self, profile_id: &str) -> Result<(String, ProfileDek), StoreError> {
        let key_ref = format!("{LOAD_KEY_PREFIX}{profile_id}:{}", Uuid::new_v4());
        let dek = ProfileDek::generate();
        let mut guard = self
            .overrides
            .lock()
            .map_err(|_| StoreError::Database("load key store mutex poisoned".to_owned()))?;
        guard.insert(key_ref.clone(), Some(dek.clone()));
        self.has_overrides.store(true, Ordering::Release);
        Ok((key_ref, dek))
    }

    fn shred_dek(&self, kms_key_ref: &str) -> Result<bool, StoreError> {
        let mut guard = self
            .overrides
            .lock()
            .map_err(|_| StoreError::Database("load key store mutex poisoned".to_owned()))?;
        let existed = guard
            .get(kms_key_ref)
            .map(Option::is_some)
            .unwrap_or_else(|| kms_key_ref.starts_with(LOAD_KEY_PREFIX));
        guard.insert(kms_key_ref.to_owned(), None);
        self.has_overrides.store(true, Ordering::Release);
        Ok(existed)
    }
}

/// RAII harness owning an ephemeral `/tmp/` PostgreSQL 19.0 cluster and
/// PgBouncer 1.26.1 transaction pooler.
struct EphemeralLoadStack {
    pg_port: u16,
    pgb_port: u16,
    pgdata: PathBuf,
    pg_started: bool,
    pgbouncer: Option<Child>,
    // Declared last so it drops AFTER `Drop::drop` stops PgBouncer & PostgreSQL.
    tempdir: TempDir,
}

impl EphemeralLoadStack {
    fn start(cfg: &LoadConfig) -> Result<Self, String> {
        let mut last_err = String::new();
        for _ in 0..3 {
            match Self::try_start(cfg) {
                Ok(stack) => return Ok(stack),
                Err(err) => last_err = err,
            }
        }
        Err(format!(
            "failed to boot ephemeral PostgreSQL 19.0 + PgBouncer stack: {last_err}"
        ))
    }

    fn try_start(cfg: &LoadConfig) -> Result<Self, String> {
        let tempdir = TempDir::new().map_err(|e| format!("create TempDir: {e}"))?;
        if !tempdir.path().starts_with(std::env::temp_dir()) {
            return Err(format!(
                "ephemeral tempdir {} is outside OS temp_dir",
                tempdir.path().display()
            ));
        }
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
            .map_err(|e| format!("write admin pwfile: {e}"))?;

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

        let sync_commit_str = if cfg.pg_synchronous_commit {
            "on"
        } else {
            "off"
        };
        let fsync_str = if cfg.pg_fsync { "on" } else { "off" };
        let conf_path = pgdata.join("postgresql.conf");
        let extra_conf = format!(
            "\nlisten_addresses = '127.0.0.1'\n\
             port = {pg_port}\n\
             unix_socket_directories = '{}'\n\
             max_connections = {}\n\
             shared_buffers = '{}'\n\
             work_mem = '16MB'\n\
             effective_cache_size = '1GB'\n\
             wal_buffers = '16MB'\n\
             max_wal_size = '2GB'\n\
             min_wal_size = '256MB'\n\
             checkpoint_completion_target = 0.9\n\
             synchronous_commit = {sync_commit_str}\n\
             fsync = {fsync_str}\n\
             logging_collector = off\n",
            root.display(),
            cfg.pg_max_connections,
            cfg.pg_shared_buffers,
        );
        let mut conf_bytes = fs::read(&conf_path).map_err(|e| format!("read pg conf: {e}"))?;
        conf_bytes.extend_from_slice(extra_conf.as_bytes());
        fs::write(&conf_path, conf_bytes).map_err(|e| format!("write pg conf: {e}"))?;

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

        let mut bootstrap = stack
            .connect_admin("postgres", Duration::from_secs(30))
            .map_err(|e| format!("admin connect postgres: {e}"))?;
        bootstrap
            .simple_query(&format!("CREATE DATABASE {PG_DB_NAME}"))
            .map_err(|e| format!("CREATE DATABASE failed: {e}"))?;
        bootstrap.terminate();

        let mut admin = stack
            .connect_admin(PG_DB_NAME, Duration::from_secs(60))
            .map_err(|e| format!("admin connect kotogram: {e}"))?;
        admin
            .simple_query(POSTGRES_INIT_SQL)
            .map_err(|e| format!("POSTGRES_INIT_SQL apply failed: {e}"))?;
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
             default_pool_size = {}\n\
             reserve_pool_size = {}\n\
             reserve_pool_timeout = 1\n\
             max_client_conn = {}\n\
             logfile = {}\n\
             pidfile = {}\n",
            userlist_path.display(),
            cfg.pgb_default_pool_size,
            cfg.pgb_reserve_pool_size,
            cfg.pgb_max_client_conn,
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

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match stack.connect_pgbouncer_app(Duration::from_secs(5)) {
                Ok(mut conn) => {
                    conn.simple_query("SELECT 1")
                        .map_err(|e| format!("pgbouncer readiness query failed: {e}"))?;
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
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }

        Ok(stack)
    }

    fn root(&self) -> &Path {
        self.tempdir.path()
    }

    fn pgbouncer_adapter_config(
        &self,
        min_pool: u32,
        max_pool: u32,
        replica_idx: usize,
    ) -> PostgresAdapterConfig {
        PostgresAdapterConfig {
            host: "127.0.0.1".to_owned(),
            port: self.pgb_port,
            database: PG_DB_NAME.to_owned(),
            application_name: format!("kg-load-r{replica_idx}"),
            tls_mode: PostgresTlsMode::Disable,
            min_pool_connections: min_pool.max(1).min(max_pool),
            max_pool_connections: max_pool,
            connect_timeout_ms: 10_000,
            statement_timeout_ms: 15_000,
            lock_timeout_ms: 5_000,
            ..PostgresAdapterConfig::for_local_dev(PG_DB_NAME)
        }
    }

    fn app_credentials() -> PostgresCredentials {
        PostgresCredentials::new(PG_APP_USER, Some(PG_APP_PASS.to_owned()))
    }

    fn connect_admin(&self, database: &str, io_timeout: Duration) -> Result<PgConn, PgWireError> {
        PgConn::connect(&PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: "127.0.0.1".to_owned(),
                port: self.pg_port,
            },
            user: PG_ADMIN_USER.to_owned(),
            password: Some(PG_ADMIN_PASS.to_owned()),
            database: database.to_owned(),
            application_name: "kg-load-admin".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(10),
            io_timeout,
        })
    }

    fn connect_pgbouncer_app(&self, io_timeout: Duration) -> Result<PgConn, PgWireError> {
        PgConn::connect(&PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: "127.0.0.1".to_owned(),
                port: self.pgb_port,
            },
            user: PG_APP_USER.to_owned(),
            password: Some(PG_APP_PASS.to_owned()),
            database: PG_DB_NAME.to_owned(),
            application_name: "kg-load-rls-probe".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(10),
            io_timeout,
        })
    }
}

impl Drop for EphemeralLoadStack {
    fn drop(&mut self) {
        if let Some(mut child) = self.pgbouncer.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if self.pg_started {
            let fast = Command::new(PG_CTL_BIN)
                .args(["-D", &self.pgdata.to_string_lossy(), "-m", "fast", "stop"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let stopped = fast.is_ok_and(|s| s.success());
            if !stopped {
                let _ = Command::new(PG_CTL_BIN)
                    .args([
                        "-D",
                        &self.pgdata.to_string_lossy(),
                        "-m",
                        "immediate",
                        "stop",
                    ])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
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

fn detect_pgbouncer_version() -> String {
    Command::new(PGBOUNCER_BIN)
        .arg("--version")
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|s| s.lines().next().map(str::to_owned))
        .unwrap_or_else(|| "PgBouncer unknown".to_owned())
}

fn profile_name(idx_1based: u64) -> String {
    format!("learner-{idx_1based:06}")
}

fn verify_catalog_and_env(
    admin: &mut PgConn,
    stack_boot_ms: f64,
    pool_warmup_ms: f64,
) -> Result<EnvironmentInfo, String> {
    let pg_ver = admin
        .simple_query("SELECT version()")
        .map_err(|e| format!("query postgres version: {e}"))?
        .rows[0]
        .text(0)
        .map_err(|e| format!("read postgres version: {e}"))?
        .to_owned();

    let role_res = admin
        .query_params(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = $1",
            &[PgParam::Text(PG_APP_USER.to_owned())],
        )
        .map_err(|e| format!("query app role attributes: {e}"))?;
    let app_rolsuper = role_res.rows[0]
        .text(0)
        .map_err(|e| format!("read rolsuper: {e}"))?
        == "t";
    let app_rolbypassrls = role_res.rows[0]
        .text(1)
        .map_err(|e| format!("read rolbypassrls: {e}"))?
        == "t";
    if app_rolsuper || app_rolbypassrls {
        return Err(format!(
            "role '{PG_APP_USER}' must be NOSUPERUSER NOBYPASSRLS (got super={app_rolsuper}, bypassrls={app_rolbypassrls})"
        ));
    }

    let mut rls_tables_forced = 0usize;
    for table in LEARNER_RLS_TABLES {
        let rls_res = admin
            .query_params(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = $1",
                &[PgParam::Text(table.to_owned())],
            )
            .map_err(|e| format!("query RLS flags on {table}: {e}"))?;
        let enabled = rls_res.rows[0].text(0).unwrap_or("f") == "t";
        let forced = rls_res.rows[0].text(1).unwrap_or("f") == "t";
        if enabled && forced {
            rls_tables_forced += 1;
        }
    }
    if rls_tables_forced != LEARNER_RLS_TABLES.len() {
        return Err(format!(
            "only {rls_tables_forced}/{} learner tables enforce ENABLE+FORCE RLS",
            LEARNER_RLS_TABLES.len()
        ));
    }

    let part_rls = admin
        .simple_query(
            "SELECT count(*) FROM pg_inherits i \
             JOIN pg_class c ON c.oid = i.inhrelid \
             JOIN pg_class p ON p.oid = i.inhparent \
             WHERE p.relname IN ('learner_events', 'command_commits') \
               AND c.relrowsecurity AND c.relforcerowsecurity",
        )
        .map_err(|e| format!("count RLS-forced hash partitions: {e}"))?
        .rows[0]
        .u64(0)
        .map_err(|e| format!("decode partition count: {e}"))?;
    let expected_parts = u64::from(POSTGRES_HASH_PARTITIONS) * 2;
    if part_rls != expected_parts {
        return Err(format!(
            "expected {expected_parts} RLS-forced hash partitions, found {part_rls}"
        ));
    }

    Ok(EnvironmentInfo {
        postgres_version: pg_ver,
        pgbouncer_version: detect_pgbouncer_version(),
        app_role: PG_APP_USER.to_owned(),
        app_rolsuper,
        app_rolbypassrls,
        rls_tables_forced,
        hash_partitions_rls_forced: part_rls,
        stack_boot_ms: round2(stack_boot_ms),
        pool_warmup_ms: round2(pool_warmup_ms),
    })
}

fn seed_profiles_r10_load_01(
    admin: &mut PgConn,
    cfg: &LoadConfig,
) -> Result<LoadSeedMetrics, String> {
    let start = Instant::now();
    let n_i64 = i64::try_from(cfg.profiles).map_err(|_| "profiles exceeds i64".to_owned())?;
    let key_expr = if cfg.encryption_mode == "envelope" {
        format!("'{LOAD_KEY_PREFIX}learner-' || lpad(g::text, 6, '0')")
    } else {
        "'plaintext:none'".to_owned()
    };

    admin
        .simple_query("BEGIN")
        .map_err(|e| format!("seed BEGIN failed: {e}"))?;

    let insert_profiles_sql = format!(
        "INSERT INTO profiles (profile_id, status, kms_key_ref) \
         SELECT 'learner-' || lpad(g::text, 6, '0'), 'active', {key_expr} \
         FROM generate_series(1, $1::bigint) AS g"
    );
    admin
        .query_params(&insert_profiles_sql, &[PgParam::Int8(n_i64)])
        .map_err(|e| format!("bulk-seed profiles failed: {e}"))?;

    let initial_payload = json!({
        "type": "session_started",
        "session_id": "s0",
        "content_edition": CONTENT_EDITION,
    })
    .to_string();
    let insert_events_sql = format!(
        "INSERT INTO learner_events ( \
            profile_id, event_seq, session_id, session_rev, request_id, \
            server_timestamp_ms, content_edition, payload_enc, payload_json \
         ) \
         SELECT \
            'learner-' || lpad(g::text, 6, '0'), \
            1, \
            's0', \
            1, \
            ('00000000-0000-4000-8000-' || lpad(to_hex(g), 12, '0'))::uuid, \
            {SEED_TIMESTAMP_MS}, \
            '{CONTENT_EDITION}', \
            NULL, \
            $2::jsonb \
         FROM generate_series(1, $1::bigint) AS g"
    );
    admin
        .query_params(
            &insert_events_sql,
            &[PgParam::Int8(n_i64), PgParam::Text(initial_payload)],
        )
        .map_err(|e| format!("bulk-seed learner_events failed: {e}"))?;

    let insert_heads_sql = format!(
        "INSERT INTO session_heads ( \
            profile_id, session_id, session_rev, last_event_seq, content_edition \
         ) \
         SELECT 'learner-' || lpad(g::text, 6, '0'), 's0', 1, 1, '{CONTENT_EDITION}' \
         FROM generate_series(1, $1::bigint) AS g"
    );
    admin
        .query_params(&insert_heads_sql, &[PgParam::Int8(n_i64)])
        .map_err(|e| format!("bulk-seed session_heads failed: {e}"))?;

    let insert_commits_sql = format!(
        "INSERT INTO command_commits ( \
            profile_id, request_id, session_id, method, request_hash, \
            prev_session_rev, new_session_rev, event_seqs, \
            server_timestamp_ms, response_json \
         ) \
         SELECT \
            'learner-' || lpad(g::text, 6, '0'), \
            ('00000000-0000-4000-8000-' || lpad(to_hex(g), 12, '0'))::uuid, \
            's0', \
            'session.start', \
            'seed-session-start', \
            0, \
            1, \
            ARRAY[1]::bigint[], \
            {SEED_TIMESTAMP_MS}, \
            '{{\"seeded\":true,\"session_rev\":1}}'::jsonb \
         FROM generate_series(1, $1::bigint) AS g"
    );
    admin
        .query_params(&insert_commits_sql, &[PgParam::Int8(n_i64)])
        .map_err(|e| format!("bulk-seed command_commits failed: {e}"))?;

    admin
        .simple_query("COMMIT")
        .map_err(|e| format!("seed COMMIT failed: {e}"))?;

    admin
        .simple_query(
            "ANALYZE profiles, learner_events, session_heads, command_commits, profile_checkpoints",
        )
        .map_err(|e| format!("ANALYZE failed: {e}"))?;

    let seeded_profiles = query_single_u64(admin, "SELECT count(*) FROM profiles")?;
    let seeded_events = query_single_u64(admin, "SELECT count(*) FROM learner_events")?;
    let seeded_session_heads = query_single_u64(admin, "SELECT count(*) FROM session_heads")?;
    let seeded_command_commits = query_single_u64(admin, "SELECT count(*) FROM command_commits")?;

    let part_res = admin
        .simple_query(
            "SELECT tableoid::regclass::text AS part_name, count(*) AS cnt \
             FROM learner_events \
             GROUP BY tableoid \
             ORDER BY part_name",
        )
        .map_err(|e| format!("query learner_events partition distribution: {e}"))?;
    let partitions_populated = part_res.rows.len() as u32;
    let mut min_rows = u64::MAX;
    let mut max_rows = 0u64;
    for row in &part_res.rows {
        let cnt = row
            .u64(1)
            .map_err(|e| format!("decode partition row count: {e}"))?;
        min_rows = min_rows.min(cnt);
        max_rows = max_rows.max(cnt);
    }
    if partitions_populated < POSTGRES_HASH_PARTITIONS || min_rows == u64::MAX {
        min_rows = 0;
    }
    let partition_balance_ratio = if min_rows > 0 {
        round3(max_rows as f64 / min_rows as f64)
    } else {
        0.0
    };

    let cc_part_count = admin
        .simple_query(
            "SELECT count(*) FROM (SELECT tableoid FROM command_commits GROUP BY tableoid) t",
        )
        .map_err(|e| format!("query command_commits partitions: {e}"))?
        .rows[0]
        .u32(0)
        .map_err(|e| format!("decode command_commits partition count: {e}"))?;

    Ok(LoadSeedMetrics {
        target_profiles: cfg.profiles,
        seeded_profiles,
        seeded_events,
        seeded_session_heads,
        seeded_command_commits,
        partitions_total: POSTGRES_HASH_PARTITIONS,
        partitions_populated,
        command_commits_partitions_populated: cc_part_count,
        partition_min_rows: min_rows,
        partition_max_rows: max_rows,
        partition_balance_ratio,
        analyze_completed: true,
        seed_duration_ms: round2(start.elapsed().as_secs_f64() * 1_000.0),
    })
}

fn query_single_u64(conn: &mut PgConn, sql: &str) -> Result<u64, String> {
    conn.simple_query(sql)
        .map_err(|e| format!("query '{sql}' failed: {e}"))?
        .rows
        .first()
        .ok_or_else(|| format!("query '{sql}' returned no rows"))?
        .u64(0)
        .map_err(|e| format!("decode u64 from '{sql}': {e}"))
}

fn query_pg_deadlocks(conn: &mut PgConn) -> Result<u64, String> {
    let res = conn
        .query_params(
            "SELECT COALESCE(deadlocks, 0) FROM pg_stat_database WHERE datname = $1",
            &[PgParam::Text(PG_DB_NAME.to_owned())],
        )
        .map_err(|e| format!("query pg_stat_database.deadlocks: {e}"))?;
    res.rows
        .first()
        .ok_or_else(|| "pg_stat_database returned no row for kotogram".to_owned())?
        .u64(0)
        .map_err(|e| format!("decode deadlocks: {e}"))
}

#[derive(Default)]
struct WorkerStats {
    read_latencies_ms: Vec<f64>,
    commit_latencies_ms: Vec<f64>,
    load_projection_count: usize,
    session_rev_count: usize,
    committed_new_count: usize,
    idempotent_replay_count: usize,
    storm_committed: u64,
    storm_replays: u64,
    storm_payload_mismatch_verified: u64,
    deadlock_errors: u64,
    lock_timeout_errors: u64,
    unexpected_errors: u64,
    expected_session_rev_conflicts: u64,
    sample_errors: Vec<String>,
}

impl WorkerStats {
    fn record_error(&mut self, context: &str, err: &StoreError) {
        let msg = err.to_string();
        if msg.contains("[40P01]") {
            self.deadlock_errors += 1;
        } else if msg.contains("[55P03]") {
            self.lock_timeout_errors += 1;
        } else {
            self.unexpected_errors += 1;
            if self.sample_errors.len() < 4 {
                self.sample_errors.push(format!("{context}: {msg}"));
            }
        }
    }
}

struct ExpectedProfileState {
    profile_id: String,
    expected_events: u64,
    expected_commits: u64,
    expected_session_rev: u64,
    lp_id: String,
    expected_lp_unaided_correct: u64,
}

#[derive(Default)]
struct RlsProbeStats {
    probes_executed: u64,
    forged_inserts_rejected: u64,
    rls_leaks: u64,
    unexpected_errors: u64,
    sample_errors: Vec<String>,
}

fn build_replicas(
    stack: &EphemeralLoadStack,
    cfg: &LoadConfig,
    kms: &Arc<LoadKeyStore>,
) -> Result<(Vec<Arc<PostgresEventStore>>, f64), String> {
    let warm_start = Instant::now();
    let per_replica_clients = cfg.clients.div_ceil(cfg.replicas);
    let min_pool = (per_replica_clients as u32).min(cfg.replica_max_pool);

    let mut join_handles = Vec::with_capacity(cfg.replicas);
    for r in 0..cfg.replicas {
        let adapter_cfg = stack.pgbouncer_adapter_config(min_pool, cfg.replica_max_pool, r);
        let creds = EphemeralLoadStack::app_credentials();
        let mode = cfg.encryption_mode.clone();
        let ks = Arc::clone(kms);
        join_handles.push(thread::spawn(move || {
            let store = if mode == "envelope" {
                PostgresEventStore::connect(adapter_cfg, creds, ks as Arc<dyn KeyStore>)
            } else {
                PostgresEventStore::connect_plaintext(adapter_cfg, creds)
            }
            .map_err(|e| format!("connect replica {r}: {e}"))?;
            Ok::<Arc<PostgresEventStore>, String>(Arc::new(store))
        }));
    }

    let mut replicas = Vec::with_capacity(cfg.replicas);
    for h in join_handles {
        let store = h
            .join()
            .map_err(|_| "replica init thread panicked".to_owned())??;
        replicas.push(store);
    }

    let warmup_ms = warm_start.elapsed().as_secs_f64() * 1_000.0;
    Ok((replicas, warmup_ms))
}

fn compute_storm_layout(clients: usize) -> (usize, usize) {
    if clients < 4 {
        return (1, clients.min(2));
    }
    let threads_per_group = if clients >= 100 { 5 } else { 4 };
    let target_storm_threads = (clients / 5).max(threads_per_group);
    let groups = (target_storm_threads / threads_per_group).clamp(1, 20);
    (groups, threads_per_group)
}

fn make_load_commit(
    profile_id: &str,
    request_id: Uuid,
    expected_session_rev: u64,
    method: &str,
    step_tag: &str,
    lp_id: &str,
) -> CommitInput {
    let params = json!({
        "session_id": "s0",
        "step_tag": step_tag,
        "expected_rev": expected_session_rev,
    });
    let payload = if method == "attempt.submit" {
        LearnerEventPayload::AttemptSubmitted {
            session_id: "s0".to_owned(),
            prompt_id: format!("prompt_{step_tag}"),
            completed: true,
            display_mask: "[slot_a] [slot_b]".to_owned(),
            evidence: vec![LpEvidenceRecord {
                lp_id: lp_id.to_owned(),
                kind: EvidenceKind::UnaidedCorrect,
            }],
        }
    } else {
        LearnerEventPayload::AttemptApplied {
            session_id: "s0".to_owned(),
            prompt_id: format!("prompt_{step_tag}"),
            slot_id: Some("slot_a".to_owned()),
            accepted: true,
            display_mask: "[slot_a] [___]".to_owned(),
            evidence: vec![LpEvidenceRecord {
                lp_id: lp_id.to_owned(),
                kind: EvidenceKind::UnaidedCorrect,
            }],
        }
    };

    CommitInput {
        profile_id: profile_id.to_owned(),
        session_id: "s0".to_owned(),
        request_id,
        method: method.to_owned(),
        request_hash: request_fingerprint(method, &params),
        expected_session_rev,
        server_timestamp_ms: SEED_TIMESTAMP_MS + (expected_session_rev as i64) * 1_000,
        content_edition: CONTENT_EDITION.to_owned(),
        events: vec![payload],
        response_json: json!({
            "accepted": true,
            "step_tag": step_tag,
            "session_rev": expected_session_rev + 1,
        }),
    }
}

fn run_rls_probe_worker(
    pgb_port: u16,
    own_profile: String,
    victim_profile: String,
    start_barrier: Arc<Barrier>,
    load_done: Arc<AtomicBool>,
) -> RlsProbeStats {
    let mut stats = RlsProbeStats::default();
    let conn_res = PgConn::connect(&PgConnectOptions {
        endpoint: PgEndpoint::Tcp {
            host: "127.0.0.1".to_owned(),
            port: pgb_port,
        },
        user: PG_APP_USER.to_owned(),
        password: Some(PG_APP_PASS.to_owned()),
        database: PG_DB_NAME.to_owned(),
        application_name: "kg-load-rls-probe".to_owned(),
        tls_mode: PostgresTlsMode::Disable,
        connect_timeout: Duration::from_secs(10),
        io_timeout: Duration::from_secs(10),
    });

    start_barrier.wait();

    let mut conn = match conn_res {
        Ok(c) => c,
        Err(err) => {
            stats.unexpected_errors += 1;
            stats
                .sample_errors
                .push(format!("rls probe connect: {err}"));
            return stats;
        }
    };

    let min_rounds = 4u64;
    let max_rounds = 80u64;
    let mut round = 0u64;

    while round < min_rounds || (!load_done.load(Ordering::Acquire) && round < max_rounds) {
        round += 1;

        // Scoped cross-tenant read probe across all five learner tables.
        if let Err(err) = probe_scoped_reads(&mut conn, &own_profile, &victim_profile, &mut stats) {
            let _ = conn.simple_query("ROLLBACK");
            stats.unexpected_errors += 1;
            if stats.sample_errors.len() < 4 {
                stats.sample_errors.push(err);
            }
            break;
        }

        // Immediately reuse the same PgBouncer connection with NO set_config
        // to prove unset GUC fails closed with zero pooled-session leakage.
        if let Err(err) = probe_unset_guc(&mut conn, &mut stats) {
            let _ = conn.simple_query("ROLLBACK");
            stats.unexpected_errors += 1;
            if stats.sample_errors.len() < 4 {
                stats.sample_errors.push(err);
            }
            break;
        }

        // Cross-tenant INSERT forgery must fail with SQLSTATE 42501.
        if let Err(err) = probe_forged_insert(&mut conn, &own_profile, &victim_profile, &mut stats)
        {
            let _ = conn.simple_query("ROLLBACK");
            stats.unexpected_errors += 1;
            if stats.sample_errors.len() < 4 {
                stats.sample_errors.push(err);
            }
            break;
        }

        if round >= min_rounds && !load_done.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(5));
        }
    }

    conn.terminate();
    stats
}

fn probe_scoped_reads(
    conn: &mut PgConn,
    own_profile: &str,
    victim_profile: &str,
    stats: &mut RlsProbeStats,
) -> Result<(), String> {
    conn.simple_query("BEGIN")
        .map_err(|e| format!("rls scoped BEGIN: {e}"))?;
    conn.query_params(
        "SELECT set_config('app.current_profile_id', $1, true)",
        &[PgParam::Text(own_profile.to_owned())],
    )
    .map_err(|e| format!("rls scoped set_config: {e}"))?;

    for table in LEARNER_RLS_TABLES {
        let other_cnt = conn
            .query_params(
                &format!("SELECT count(*) FROM {table} WHERE profile_id <> $1"),
                &[PgParam::Text(own_profile.to_owned())],
            )
            .map_err(|e| format!("rls scoped query on {table}: {e}"))?
            .rows[0]
            .u64(0)
            .map_err(|e| format!("decode rls count on {table}: {e}"))?;
        stats.probes_executed += 1;
        if other_cnt != 0 {
            stats.rls_leaks += other_cnt;
        }

        let victim_cnt = conn
            .query_params(
                &format!("SELECT count(*) FROM {table} WHERE profile_id = $1"),
                &[PgParam::Text(victim_profile.to_owned())],
            )
            .map_err(|e| format!("rls victim query on {table}: {e}"))?
            .rows[0]
            .u64(0)
            .map_err(|e| format!("decode victim count on {table}: {e}"))?;
        stats.probes_executed += 1;
        if victim_cnt != 0 {
            stats.rls_leaks += victim_cnt;
        }
    }

    let upd = conn
        .query_params(
            "UPDATE profiles SET status = 'deleted' WHERE profile_id = $1",
            &[PgParam::Text(victim_profile.to_owned())],
        )
        .map_err(|e| format!("rls cross-tenant UPDATE probe: {e}"))?;
    stats.probes_executed += 1;
    if upd.rows_affected != 0 {
        stats.rls_leaks += upd.rows_affected;
    }

    conn.simple_query("COMMIT")
        .map_err(|e| format!("rls scoped COMMIT: {e}"))?;
    Ok(())
}

fn probe_unset_guc(conn: &mut PgConn, stats: &mut RlsProbeStats) -> Result<(), String> {
    conn.simple_query("BEGIN")
        .map_err(|e| format!("rls unset BEGIN: {e}"))?;
    for table in LEARNER_RLS_TABLES {
        let visible = conn
            .simple_query(&format!("SELECT count(*) FROM {table}"))
            .map_err(|e| format!("rls unset query on {table}: {e}"))?
            .rows[0]
            .u64(0)
            .map_err(|e| format!("decode unset count on {table}: {e}"))?;
        stats.probes_executed += 1;
        if visible != 0 {
            stats.rls_leaks += visible;
        }
    }
    conn.simple_query("COMMIT")
        .map_err(|e| format!("rls unset COMMIT: {e}"))?;
    Ok(())
}

fn probe_forged_insert(
    conn: &mut PgConn,
    own_profile: &str,
    victim_profile: &str,
    stats: &mut RlsProbeStats,
) -> Result<(), String> {
    conn.simple_query("BEGIN")
        .map_err(|e| format!("rls forgery BEGIN: {e}"))?;
    conn.query_params(
        "SELECT set_config('app.current_profile_id', $1, true)",
        &[PgParam::Text(own_profile.to_owned())],
    )
    .map_err(|e| format!("rls forgery set_config: {e}"))?;

    let forged_req = Uuid::new_v4().to_string();
    let res = conn.query_params(
        "INSERT INTO learner_events ( \
            profile_id, event_seq, session_id, session_rev, request_id, \
            server_timestamp_ms, content_edition, payload_json \
         ) VALUES ($1, 999999, 'forged', 99, $2::uuid, 1700000000000, 'forged', '{}'::jsonb)",
        &[
            PgParam::Text(victim_profile.to_owned()),
            PgParam::Text(forged_req),
        ],
    );
    stats.probes_executed += 1;
    match res {
        Err(PgWireError::Server(ref srv)) if srv.is_insufficient_privilege() => {
            stats.forged_inserts_rejected += 1;
        }
        Ok(_) => {
            stats.rls_leaks += 1;
        }
        Err(other) => {
            stats.rls_leaks += 1;
            let _ = conn.simple_query("ROLLBACK");
            return Err(format!(
                "expected SQLSTATE 42501 on forged insert, got {other}"
            ));
        }
    }

    conn.simple_query("ROLLBACK")
        .map_err(|e| format!("rls forgery ROLLBACK: {e}"))?;
    Ok(())
}

fn audit_ground_truth_in_pg(
    admin: &mut PgConn,
    store: &PostgresEventStore,
    expected_profiles: &[ExpectedProfileState],
    storm_profile_count: usize,
) -> Result<(u64, u64, u64), String> {
    // Verify no duplicate (profile_id, request_id) exists in learner_events
    // (every command in the harness emits exactly one event).
    let dup_req_rows = query_single_u64(
        admin,
        "SELECT count(*) FROM ( \
            SELECT profile_id, request_id \
            FROM learner_events \
            GROUP BY profile_id, request_id \
            HAVING count(*) > 1 \
         ) dup",
    )?;

    // Fetch per-profile event aggregates across all mutated profiles in one scan.
    let ev_res = admin
        .simple_query(
            "SELECT profile_id, count(*), min(event_seq), max(event_seq), count(DISTINCT request_id) \
             FROM learner_events \
             GROUP BY profile_id \
             HAVING count(*) > 1",
        )
        .map_err(|e| format!("audit learner_events aggregate: {e}"))?;
    let mut ev_map: HashMap<String, (u64, u64, u64, u64)> =
        HashMap::with_capacity(ev_res.rows.len());
    for row in &ev_res.rows {
        let pid = row
            .text(0)
            .map_err(|e| format!("decode pid: {e}"))?
            .to_owned();
        let cnt = row.u64(1).map_err(|e| format!("decode cnt: {e}"))?;
        let min_seq = row.u64(2).map_err(|e| format!("decode min_seq: {e}"))?;
        let max_seq = row.u64(3).map_err(|e| format!("decode max_seq: {e}"))?;
        let distinct_req = row
            .u64(4)
            .map_err(|e| format!("decode distinct_req: {e}"))?;
        ev_map.insert(pid, (cnt, min_seq, max_seq, distinct_req));
    }

    let cc_res = admin
        .simple_query(
            "SELECT profile_id, count(*) \
             FROM command_commits \
             GROUP BY profile_id \
             HAVING count(*) > 1",
        )
        .map_err(|e| format!("audit command_commits aggregate: {e}"))?;
    let mut cc_map: HashMap<String, u64> = HashMap::with_capacity(cc_res.rows.len());
    for row in &cc_res.rows {
        let pid = row
            .text(0)
            .map_err(|e| format!("decode cc pid: {e}"))?
            .to_owned();
        let cnt = row.u64(1).map_err(|e| format!("decode cc cnt: {e}"))?;
        cc_map.insert(pid, cnt);
    }

    let head_res = admin
        .simple_query(
            "SELECT profile_id, session_rev, last_event_seq \
             FROM session_heads \
             WHERE session_id = 's0' AND session_rev > 1",
        )
        .map_err(|e| format!("audit session_heads aggregate: {e}"))?;
    let mut head_map: HashMap<String, (u64, u64)> = HashMap::with_capacity(head_res.rows.len());
    for row in &head_res.rows {
        let pid = row
            .text(0)
            .map_err(|e| format!("decode head pid: {e}"))?
            .to_owned();
        let srev = row.u64(1).map_err(|e| format!("decode srev: {e}"))?;
        let last_seq = row.u64(2).map_err(|e| format!("decode last_seq: {e}"))?;
        head_map.insert(pid, (srev, last_seq));
    }

    let mut double_credits = dup_req_rows;
    let mut seq_gaps = 0u64;
    let mut verified = 0u64;

    for (idx, exp) in expected_profiles.iter().enumerate() {
        verified += 1;
        let (ev_cnt, min_seq, max_seq, distinct_req) =
            ev_map.get(&exp.profile_id).copied().unwrap_or((1, 1, 1, 1));
        if ev_cnt != exp.expected_events || distinct_req != exp.expected_events {
            double_credits += ev_cnt.abs_diff(exp.expected_events).max(1);
        }
        if min_seq != 1 || max_seq != exp.expected_events {
            seq_gaps += 1;
        }

        let cc_cnt = cc_map.get(&exp.profile_id).copied().unwrap_or(1);
        if cc_cnt != exp.expected_commits {
            double_credits += cc_cnt.abs_diff(exp.expected_commits).max(1);
        }

        let (srev, last_seq) = head_map.get(&exp.profile_id).copied().unwrap_or((1, 1));
        if srev != exp.expected_session_rev || last_seq != exp.expected_events {
            double_credits += 1;
        }

        // Verify materialized LP evidence projection directly on every retry-storm
        // profile to prove zero double-graded evidence records.
        if idx < storm_profile_count {
            let proj = store
                .load_projection(&exp.profile_id)
                .map_err(|e| format!("audit load_projection({}): {e}", exp.profile_id))?;
            let got = proj
                .lp_evidence
                .get(&exp.lp_id)
                .map_or(0, |s| s.unaided_correct);
            if got != exp.expected_lp_unaided_correct {
                double_credits += got.abs_diff(exp.expected_lp_unaided_correct).max(1);
            }
        }
    }

    Ok((double_credits, seq_gaps, verified))
}

fn percentile_ms(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((pct / 100.0) * (sorted.len() as f64)).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    round3(sorted[idx])
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

/// Execute the complete `R10-LOAD-01..03` benchmark against a fresh ephemeral
/// `/tmp/` PostgreSQL 19.0 + PgBouncer 1.26.1 stack and return the structured report.
pub fn run_load_benchmark(cfg: &LoadConfig) -> Result<LoadReport, String> {
    cfg.validate()?;

    let boot_start = Instant::now();
    let stack = EphemeralLoadStack::start(cfg)?;
    let stack_boot_ms = boot_start.elapsed().as_secs_f64() * 1_000.0;

    let mut admin = stack
        .connect_admin(PG_DB_NAME, Duration::from_secs(120))
        .map_err(|e| format!("connect admin: {e}"))?;

    // R10-LOAD-01: bulk seed and verify 64-partition balance + ANALYZE.
    let seed_metrics = seed_profiles_r10_load_01(&mut admin, cfg)?;

    // Build stateless PostgresEventStore replicas through PgBouncer as kg_app.
    let kms = Arc::new(LoadKeyStore::new());
    let (replicas, pool_warmup_ms) = build_replicas(&stack, cfg, &kms)?;

    let env_info = verify_catalog_and_env(&mut admin, stack_boot_ms, pool_warmup_ms)?;

    // Persist real checkpoints on canary probe profiles so profile_checkpoints
    // contains live rows for both probe and victim tenants during RLS probes.
    let probe_own_profile = profile_name(1);
    let probe_victim_profile = profile_name(2);
    replicas[0]
        .save_checkpoint(&probe_own_profile)
        .map_err(|e| format!("save canary checkpoint 1: {e}"))?;
    replicas[0]
        .save_checkpoint(&probe_victim_profile)
        .map_err(|e| format!("save canary checkpoint 2: {e}"))?;

    let deadlocks_before = query_pg_deadlocks(&mut admin)?;

    // Partition active client cohort into retry-storm groups and mixed workers.
    let (storm_groups, storm_threads_per_group) = compute_storm_layout(cfg.clients);
    let total_storm_threads = storm_groups * storm_threads_per_group;
    let standard_clients = cfg.clients.saturating_sub(total_storm_threads);
    let storm_waves = (cfg.ops_per_client / 2).max(1);
    let rls_probe_threads = if cfg.clients >= 100 { 4 } else { 2 };

    // Spread active profiles across the entire seeded profile range (leaving
    // profiles 1 and 2 reserved for RLS probe canary checkpoints).
    let usable_profiles = cfg.profiles - 2;
    let total_active_profiles = storm_groups + standard_clients;
    let stride = (usable_profiles / (total_active_profiles as u64).max(1)).max(1);

    let mut storm_profiles = Vec::with_capacity(storm_groups);
    let mut storm_barriers = Vec::with_capacity(storm_groups);
    let mut storm_req_ids = Vec::with_capacity(storm_groups);
    let mut expected_states = Vec::with_capacity(total_active_profiles);

    for g in 0..storm_groups {
        let pid_num = 3 + (g as u64) * stride;
        let pid = profile_name(pid_num);
        let lp_id = format!("lp:storm_{g:03}");
        let reqs: Vec<Uuid> = (0..storm_waves).map(|_| Uuid::new_v4()).collect();
        storm_profiles.push(pid.clone());
        storm_barriers.push(Arc::new(Barrier::new(storm_threads_per_group)));
        storm_req_ids.push(Arc::new(reqs));
        expected_states.push(ExpectedProfileState {
            profile_id: pid,
            expected_events: 1 + storm_waves as u64,
            expected_commits: 1 + storm_waves as u64,
            expected_session_rev: 1 + storm_waves as u64,
            lp_id,
            expected_lp_unaided_correct: storm_waves as u64,
        });
    }

    let std_commits_per_client = cfg.ops_per_client.div_ceil(2) as u64;
    let mut standard_profiles = Vec::with_capacity(standard_clients);
    for c in 0..standard_clients {
        let pid_num = 3 + ((storm_groups + c) as u64) * stride;
        let pid = profile_name(pid_num);
        let lp_id = format!("lp:client_{c:04}");
        standard_profiles.push(pid.clone());
        expected_states.push(ExpectedProfileState {
            profile_id: pid,
            expected_events: 1 + std_commits_per_client,
            expected_commits: 1 + std_commits_per_client,
            expected_session_rev: 1 + std_commits_per_client,
            lp_id,
            expected_lp_unaided_correct: std_commits_per_client,
        });
    }

    let global_start = Arc::new(Barrier::new(cfg.clients + rls_probe_threads + 1));
    let load_done = Arc::new(AtomicBool::new(false));
    let peak_backends = Arc::new(AtomicU64::new(0));

    // Spawn concurrent backend-count sampler on direct PG19 admin connection.
    let sampler_pg_port = stack.pg_port;
    let sampler_done = Arc::clone(&load_done);
    let sampler_peak = Arc::clone(&peak_backends);
    let sampler_handle = thread::spawn(move || {
        if let Ok(mut mon) = PgConn::connect(&PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: "127.0.0.1".to_owned(),
                port: sampler_pg_port,
            },
            user: PG_ADMIN_USER.to_owned(),
            password: Some(PG_ADMIN_PASS.to_owned()),
            database: PG_DB_NAME.to_owned(),
            application_name: "kg-load-monitor".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(5),
        }) {
            while !sampler_done.load(Ordering::Acquire) {
                if let Ok(res) = mon
                    .simple_query("SELECT count(*) FROM pg_stat_activity WHERE usename = 'kg_app'")
                    && let Some(row) = res.rows.first()
                    && let Ok(cnt) = row.u64(0)
                {
                    sampler_peak.fetch_max(cnt, Ordering::AcqRel);
                }
                thread::sleep(Duration::from_millis(15));
            }
            mon.terminate();
        }
    });

    // Spawn concurrent RLS probe threads targeting live active profiles and canary checkpoints.
    let mut rls_handles = Vec::with_capacity(rls_probe_threads);
    for p in 0..rls_probe_threads {
        let pgb_port = stack.pgb_port;
        let own = probe_own_profile.clone();
        let victim = if p % 2 == 0 {
            probe_victim_profile.clone()
        } else {
            storm_profiles[p % storm_groups].clone()
        };
        let barrier = Arc::clone(&global_start);
        let done = Arc::clone(&load_done);
        rls_handles.push(thread::spawn(move || {
            run_rls_probe_worker(pgb_port, own, victim, barrier, done)
        }));
    }

    // Spawn concurrent retry-storm client threads.
    let mut worker_handles = Vec::with_capacity(cfg.clients);
    let mut thread_ordinal = 0usize;
    for g in 0..storm_groups {
        for member in 0..storm_threads_per_group {
            let store = Arc::clone(&replicas[thread_ordinal % replicas.len()]);
            thread_ordinal += 1;
            let pid = storm_profiles[g].clone();
            let lp_id = format!("lp:storm_{g:03}");
            let g_barrier = Arc::clone(&storm_barriers[g]);
            let req_ids = Arc::clone(&storm_req_ids[g]);
            let start_b = Arc::clone(&global_start);

            worker_handles.push(thread::spawn(move || {
                let mut stats = WorkerStats::default();
                start_b.wait();

                for (w, &req_id) in req_ids.iter().enumerate() {
                    let expected_rev = 1 + w as u64;
                    let step_tag = format!("storm_{g:03}_w{w:03}");
                    let input = make_load_commit(
                        &pid,
                        req_id,
                        expected_rev,
                        "attempt.submit",
                        &step_tag,
                        &lp_id,
                    );

                    // Synchronize the storm group so every member races the exact same request_id.
                    g_barrier.wait();
                    let t0 = Instant::now();
                    let res = store.commit_command(input);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                    stats.commit_latencies_ms.push(elapsed_ms);

                    match res {
                        Ok(out) => match out.status {
                            CommitStatus::Committed => {
                                stats.committed_new_count += 1;
                                stats.storm_committed += 1;
                            }
                            CommitStatus::IdempotentReplay => {
                                stats.idempotent_replay_count += 1;
                                stats.storm_replays += 1;
                            }
                        },
                        Err(err) => {
                            stats.record_error(&format!("storm g={g} w={w}"), &err);
                        }
                    }

                    // Wait for all racers in this wave before reading projection and starting next wave.
                    g_barrier.wait();

                    let tr = Instant::now();
                    match store.load_projection(&pid) {
                        Ok(proj) => {
                            stats
                                .read_latencies_ms
                                .push(tr.elapsed().as_secs_f64() * 1_000.0);
                            stats.load_projection_count += 1;
                            if proj.profile_id != pid {
                                stats.unexpected_errors += 1;
                            }
                        }
                        Err(err) => {
                            stats.record_error(&format!("storm read g={g} w={w}"), &err);
                        }
                    }
                }

                // Verify reusing a committed request_id with a mismatched payload fails closed.
                if member == 0 {
                    let mismatch_input = make_load_commit(
                        &pid,
                        req_ids[0],
                        1,
                        "attempt.submit",
                        "MISMATCHED_PAYLOAD",
                        &lp_id,
                    );
                    match store.commit_command(mismatch_input) {
                        Err(StoreError::IdempotencyPayloadMismatch { request_id })
                            if request_id == req_ids[0] =>
                        {
                            stats.storm_payload_mismatch_verified += 1;
                        }
                        other => {
                            stats.unexpected_errors += 1;
                            if stats.sample_errors.len() < 4 {
                                stats.sample_errors.push(format!(
                                    "expected IdempotencyPayloadMismatch on storm g={g}, got {other:?}"
                                ));
                            }
                        }
                    }
                }

                stats
            }));
        }
    }

    // Spawn standard mixed read/write client threads across remaining active profiles.
    let total_profiles_u64 = cfg.profiles;
    let ops_per_client = cfg.ops_per_client;
    for (c, pid) in standard_profiles.iter().enumerate() {
        let store = Arc::clone(&replicas[thread_ordinal % replicas.len()]);
        thread_ordinal += 1;
        let pid = pid.clone();
        let lp_id = format!("lp:client_{c:04}");
        let start_b = Arc::clone(&global_start);
        let check_stale_rev = c < 20;

        worker_handles.push(thread::spawn(move || {
            let mut stats = WorkerStats::default();
            let mut current_rev = 1u64;
            let mut expected_seq = 1u64;
            start_b.wait();

            for step in 0..ops_per_client {
                if step % 2 == 0 {
                    let method = if (step / 2) % 2 == 0 {
                        "attempt.apply"
                    } else {
                        "attempt.submit"
                    };
                    let step_tag = format!("c{c:04}_s{step:03}");
                    let input = make_load_commit(
                        &pid,
                        Uuid::new_v4(),
                        current_rev,
                        method,
                        &step_tag,
                        &lp_id,
                    );
                    let t0 = Instant::now();
                    let res = store.commit_command(input);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                    stats.commit_latencies_ms.push(elapsed_ms);

                    match res {
                        Ok(out) => {
                            if out.status == CommitStatus::Committed
                                && out.session_rev == current_rev + 1
                            {
                                stats.committed_new_count += 1;
                                current_rev = out.session_rev;
                                expected_seq += 1;
                            } else {
                                stats.unexpected_errors += 1;
                                if stats.sample_errors.len() < 4 {
                                    stats.sample_errors.push(format!(
                                        "unexpected commit outcome for {pid}: {out:?}"
                                    ));
                                }
                            }
                        }
                        Err(err) => {
                            stats.record_error(&format!("commit {pid} step={step}"), &err);
                        }
                    }
                } else if step % 4 == 1 {
                    let t0 = Instant::now();
                    let res = store.load_projection(&pid);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                    stats.read_latencies_ms.push(elapsed_ms);
                    stats.load_projection_count += 1;
                    match res {
                        Ok(proj) => {
                            if proj.profile_id != pid || proj.last_event_seq != expected_seq {
                                stats.unexpected_errors += 1;
                                if stats.sample_errors.len() < 4 {
                                    stats.sample_errors.push(format!(
                                        "projection mismatch for {pid}: got seq {}, expected {expected_seq}",
                                        proj.last_event_seq
                                    ));
                                }
                            }
                        }
                        Err(err) => {
                            stats.record_error(&format!("load_projection {pid}"), &err);
                        }
                    }
                } else {
                    // Alternate own session_rev lookup and background 50k-corpus projection read.
                    if (c + step) % 2 == 0 {
                        let t0 = Instant::now();
                        let res = store.session_rev(&pid, "s0");
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                        stats.read_latencies_ms.push(elapsed_ms);
                        stats.session_rev_count += 1;
                        match res {
                            Ok(rev) if rev == current_rev => {}
                            Ok(rev) => {
                                stats.unexpected_errors += 1;
                                if stats.sample_errors.len() < 4 {
                                    stats.sample_errors.push(format!(
                                        "session_rev mismatch for {pid}: got {rev}, expected {current_rev}"
                                    ));
                                }
                            }
                            Err(err) => {
                                stats.record_error(&format!("session_rev {pid}"), &err);
                            }
                        }
                    } else {
                        let bg_idx = 1 + (((c as u64) * 97 + (step as u64) * 31) % total_profiles_u64);
                        let bg_pid = profile_name(bg_idx);
                        let t0 = Instant::now();
                        let res = store.load_projection(&bg_pid);
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                        stats.read_latencies_ms.push(elapsed_ms);
                        stats.load_projection_count += 1;
                        match res {
                            Ok(proj) => {
                                if proj.profile_id != bg_pid || proj.last_event_seq < 1 {
                                    stats.unexpected_errors += 1;
                                }
                            }
                            Err(err) => {
                                stats.record_error(&format!("bg load_projection {bg_pid}"), &err);
                            }
                        }
                    }
                }
            }

            // Exercise clean optimistic-concurrency rejection (stale session_rev=0 with fresh UUID).
            if check_stale_rev {
                let stale_input = make_load_commit(
                    &pid,
                    Uuid::new_v4(),
                    0,
                    "attempt.apply",
                    "stale_rev_probe",
                    &lp_id,
                );
                match store.commit_command(stale_input) {
                    Err(StoreError::SessionRevConflict { expected: 0, actual })
                        if actual == current_rev =>
                    {
                        stats.expected_session_rev_conflicts += 1;
                    }
                    other => {
                        stats.unexpected_errors += 1;
                        if stats.sample_errors.len() < 4 {
                            stats.sample_errors.push(format!(
                                "expected SessionRevConflict on {pid}, got {other:?}"
                            ));
                        }
                    }
                }
            }

            stats
        }));
    }

    // Release all client threads and RLS probes simultaneously.
    let load_start = Instant::now();
    global_start.wait();

    let mut read_latencies = Vec::with_capacity(cfg.clients * cfg.ops_per_client);
    let mut commit_latencies = Vec::with_capacity(cfg.clients * cfg.ops_per_client);
    let mut load_projection_count = 0usize;
    let mut session_rev_count = 0usize;
    let mut committed_new_count = 0usize;
    let mut idempotent_replay_count = 0usize;
    let mut storm_committed = 0u64;
    let mut storm_replays = 0u64;
    let mut storm_payload_mismatch_verified = 0u64;
    let mut deadlock_errors = 0u64;
    let mut lock_timeout_errors = 0u64;
    let mut unexpected_errors = 0u64;
    let mut expected_session_rev_conflicts = 0u64;
    let mut sample_unexpected_errors = Vec::new();

    for h in worker_handles {
        let ws = h.join().map_err(|_| "client worker panicked".to_owned())?;
        read_latencies.extend(ws.read_latencies_ms);
        commit_latencies.extend(ws.commit_latencies_ms);
        load_projection_count += ws.load_projection_count;
        session_rev_count += ws.session_rev_count;
        committed_new_count += ws.committed_new_count;
        idempotent_replay_count += ws.idempotent_replay_count;
        storm_committed += ws.storm_committed;
        storm_replays += ws.storm_replays;
        storm_payload_mismatch_verified += ws.storm_payload_mismatch_verified;
        deadlock_errors += ws.deadlock_errors;
        lock_timeout_errors += ws.lock_timeout_errors;
        unexpected_errors += ws.unexpected_errors;
        expected_session_rev_conflicts += ws.expected_session_rev_conflicts;
        for sample in ws.sample_errors {
            if sample_unexpected_errors.len() < 10 {
                sample_unexpected_errors.push(sample);
            }
        }
    }

    let load_elapsed_secs = load_start.elapsed().as_secs_f64();
    load_done.store(true, Ordering::Release);

    let mut rls_probes_executed = 0u64;
    let mut rls_forged_inserts_rejected = 0u64;
    let mut rls_leaks = 0u64;
    for h in rls_handles {
        let rs = h
            .join()
            .map_err(|_| "RLS probe worker panicked".to_owned())?;
        rls_probes_executed += rs.probes_executed;
        rls_forged_inserts_rejected += rs.forged_inserts_rejected;
        rls_leaks += rs.rls_leaks;
        unexpected_errors += rs.unexpected_errors;
        for sample in rs.sample_errors {
            if sample_unexpected_errors.len() < 10 {
                sample_unexpected_errors.push(sample);
            }
        }
    }
    let _ = sampler_handle.join();

    // Direct PostgreSQL 19 ground-truth verification of event/commit counts and deadlocks.
    let audit_start = Instant::now();
    let deadlocks_after = query_pg_deadlocks(&mut admin)?;
    let pg_stat_deadlocks_delta = deadlocks_after.saturating_sub(deadlocks_before);
    let (double_credits, audit_event_seq_gaps, audit_profiles_verified) =
        audit_ground_truth_in_pg(&mut admin, &replicas[0], &expected_states, storm_groups)?;
    let audit_duration_ms = round2(audit_start.elapsed().as_secs_f64() * 1_000.0);

    // Explicitly close client pools and admin connection before stack teardown.
    admin.terminate();
    drop(replicas);
    let stack_root = stack.root().to_path_buf();
    drop(stack);
    if stack_root.exists() {
        return Err(format!(
            "ephemeral stack directory still exists after RAII Drop: {}",
            stack_root.display()
        ));
    }

    let mut overall_latencies = Vec::with_capacity(read_latencies.len() + commit_latencies.len());
    overall_latencies.extend_from_slice(&read_latencies);
    overall_latencies.extend_from_slice(&commit_latencies);

    read_latencies.sort_by(f64::total_cmp);
    commit_latencies.sort_by(f64::total_cmp);
    overall_latencies.sort_by(f64::total_cmp);

    let total_count = overall_latencies.len();
    let achieved_ops_per_sec = if load_elapsed_secs > 0.0 {
        round2(total_count as f64 / load_elapsed_secs)
    } else {
        0.0
    };

    let throughput = LoadThroughputMetrics {
        clients: cfg.clients,
        count: total_count,
        read_count: read_latencies.len(),
        load_projection_count,
        session_rev_count,
        commit_count: commit_latencies.len(),
        committed_new_count,
        idempotent_replay_count,
        read_p50_ms: percentile_ms(&read_latencies, 50.0),
        read_p95_ms: percentile_ms(&read_latencies, 95.0),
        read_p99_ms: percentile_ms(&read_latencies, 99.0),
        commit_p50_ms: percentile_ms(&commit_latencies, 50.0),
        commit_p95_ms: percentile_ms(&commit_latencies, 95.0),
        commit_p99_ms: percentile_ms(&commit_latencies, 99.0),
        overall_p50_ms: percentile_ms(&overall_latencies, 50.0),
        overall_p95_ms: percentile_ms(&overall_latencies, 95.0),
        overall_p99_ms: percentile_ms(&overall_latencies, 99.0),
        overall_max_ms: overall_latencies.last().copied().map_or(0.0, round3),
        load_duration_ms: round2(load_elapsed_secs * 1_000.0),
        achieved_ops_per_sec,
        deadlock_errors,
        pg_stat_deadlocks_delta,
        lock_timeout_errors,
        unexpected_errors,
        expected_session_rev_conflicts,
        peak_pg_app_backends: peak_backends.load(Ordering::Acquire),
        sample_unexpected_errors,
    };

    let isolation = LoadIsolationMetrics {
        retry_storm_groups: storm_groups,
        retry_storm_threads_per_group: storm_threads_per_group,
        retry_storm_waves: storm_waves,
        retry_storm_committed: storm_committed,
        retry_storm_replays: storm_replays,
        retry_storm_payload_mismatch_verified: storm_payload_mismatch_verified,
        rls_probe_threads,
        rls_probes_executed,
        rls_forged_inserts_rejected,
        rls_leaks,
        double_credits,
        audit_profiles_verified,
        audit_event_seq_gaps,
        audit_duration_ms,
    };

    let failures = evaluate_slo(cfg, &seed_metrics, &throughput, &isolation);
    let passed = failures.is_empty();

    Ok(LoadReport {
        schema: REPORT_SCHEMA.to_owned(),
        passed,
        failures,
        config: cfg.clone(),
        environment: env_info,
        r10_load_01: seed_metrics,
        r10_load_02: throughput,
        r10_load_03: isolation,
    })
}

/// Parse CLI flags for the standalone load harness.
pub fn parse_args<I>(args: I) -> Result<Option<LoadConfig>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut profiles: Option<u64> = None;
    let mut clients: Option<usize> = None;
    let mut ops_per_client: Option<usize> = None;
    let mut pgb_pool_size: Option<u32> = None;
    let mut replicas: Option<usize> = None;
    let mut replica_max_pool: Option<u32> = None;
    let mut slo_p95_ms: Option<f64> = None;
    let mut slo_p99_ms: Option<f64> = None;
    let mut plaintext = false;
    let mut json_output = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--json" => json_output = true,
            "--plaintext" => plaintext = true,
            "--profiles" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--profiles requires a value".to_owned())?;
                profiles = Some(
                    val.parse::<u64>()
                        .map_err(|_| format!("invalid --profiles value '{val}'"))?,
                );
            }
            "--clients" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--clients requires a value".to_owned())?;
                clients = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --clients value '{val}'"))?,
                );
            }
            "--ops-per-client" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--ops-per-client requires a value".to_owned())?;
                ops_per_client = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --ops-per-client value '{val}'"))?,
                );
            }
            "--pgb-pool-size" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--pgb-pool-size requires a value".to_owned())?;
                pgb_pool_size = Some(
                    val.parse::<u32>()
                        .map_err(|_| format!("invalid --pgb-pool-size value '{val}'"))?,
                );
            }
            "--replicas" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--replicas requires a value".to_owned())?;
                replicas = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --replicas value '{val}'"))?,
                );
            }
            "--replica-max-pool" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--replica-max-pool requires a value".to_owned())?;
                replica_max_pool = Some(
                    val.parse::<u32>()
                        .map_err(|_| format!("invalid --replica-max-pool value '{val}'"))?,
                );
            }
            "--slo-p95-ms" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--slo-p95-ms requires a value".to_owned())?;
                slo_p95_ms = Some(
                    val.parse::<f64>()
                        .map_err(|_| format!("invalid --slo-p95-ms value '{val}'"))?,
                );
            }
            "--slo-p99-ms" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--slo-p99-ms requires a value".to_owned())?;
                slo_p99_ms = Some(
                    val.parse::<f64>()
                        .map_err(|_| format!("invalid --slo-p99-ms value '{val}'"))?,
                );
            }
            unknown => {
                return Err(format!("unknown argument '{unknown}' (try --help)"));
            }
        }
    }

    let mut cfg = LoadConfig::for_scale(
        profiles.unwrap_or(50_000),
        clients.unwrap_or(500),
        ops_per_client.unwrap_or(10),
    );
    if let Some(pool) = pgb_pool_size {
        cfg.pgb_default_pool_size = pool;
        cfg.pg_max_connections = (pool + cfg.pgb_reserve_pool_size + 40).max(200);
    }
    if let Some(r) = replicas {
        cfg.replicas = r;
    }
    if let Some(mp) = replica_max_pool {
        cfg.replica_max_pool = mp;
    }
    if let Some(p95) = slo_p95_ms {
        cfg.slo_p95_ms = p95;
    }
    if let Some(p99) = slo_p99_ms {
        cfg.slo_p99_ms = p99;
    }
    if plaintext {
        cfg.encryption_mode = "plaintext".to_owned();
    }
    cfg.json_output = json_output;
    cfg.validate()?;
    Ok(Some(cfg))
}

/// Entrypoint callable from both the example binary and integration tests.
pub fn run_cli<I>(args: I) -> ExitCode
where
    I: IntoIterator<Item = String>,
{
    let cfg = match parse_args(args) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            println!(
                "Usage: pg_load_harness [--profiles N] [--clients N] [--ops-per-client N] \
                 [--pgb-pool-size N] [--replicas N] [--replica-max-pool N] \
                 [--slo-p95-ms F] [--slo-p99-ms F] [--plaintext] [--json]"
            );
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    match run_load_benchmark(&cfg) {
        Ok(report) => {
            if cfg.json_output {
                match serde_json::to_string_pretty(&report) {
                    Ok(json_str) => println!("{json_str}"),
                    Err(err) => {
                        eprintln!("error: serialize report: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!(
                    "kotogram-pg-load-report/v1 | passed={} | profiles={}/{} ({}/64 parts, min={}, max={}) | \
                     clients={} ops={} tps={:.1} | read p50/p95/p99={:.2}/{:.2}/{:.2}ms | \
                     commit p50/p95/p99={:.2}/{:.2}/{:.2}ms | overall p95={:.2}ms p99={:.2}ms | \
                     deadlocks={}/pg:{} lock_timeouts={} unexpected={} | \
                     storm_committed={} storm_replays={} rls_probes={} rls_leaks={} double_credits={}",
                    report.passed,
                    report.r10_load_01.seeded_profiles,
                    report.r10_load_01.target_profiles,
                    report.r10_load_01.partitions_populated,
                    report.r10_load_01.partition_min_rows,
                    report.r10_load_01.partition_max_rows,
                    report.r10_load_02.clients,
                    report.r10_load_02.count,
                    report.r10_load_02.achieved_ops_per_sec,
                    report.r10_load_02.read_p50_ms,
                    report.r10_load_02.read_p95_ms,
                    report.r10_load_02.read_p99_ms,
                    report.r10_load_02.commit_p50_ms,
                    report.r10_load_02.commit_p95_ms,
                    report.r10_load_02.commit_p99_ms,
                    report.r10_load_02.overall_p95_ms,
                    report.r10_load_02.overall_p99_ms,
                    report.r10_load_02.deadlock_errors,
                    report.r10_load_02.pg_stat_deadlocks_delta,
                    report.r10_load_02.lock_timeout_errors,
                    report.r10_load_02.unexpected_errors,
                    report.r10_load_03.retry_storm_committed,
                    report.r10_load_03.retry_storm_replays,
                    report.r10_load_03.rls_probes_executed,
                    report.r10_load_03.rls_leaks,
                    report.r10_load_03.double_credits,
                );
                for f in &report.failures {
                    eprintln!("FAILURE: {f}");
                }
            }

            if report.passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[allow(dead_code)]
fn main() -> ExitCode {
    run_cli(env::args().skip(1))
}
