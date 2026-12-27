//! Pure-Rust PostgreSQL 16+ scale-adapter schema, configuration contract,
//! static DDL verifier, and backend-agnostic [`EventStore`] conformance suite.
//!
//! Canonical specification: `docs/spec/postgres-scale-adapter.md`.
//!
//! This module contains zero external database driver dependencies so the
//! schema contract, PgBouncer transaction-pooling guardrails, tenant-scope
//! binding builders, and `RedbEventStore` <-> `PostgresEventStore` parity
//! conformance suite can be verified hermetically offline.

use std::collections::BTreeMap;
use std::fmt;
use std::net::IpAddr;
use std::sync::Barrier;
use std::thread;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::error::StoreError;
use crate::model::{
    CHECKPOINT_SCHEMA_VERSION, CommitInput, CommitStatus, EvidenceKind, LearnerEventPayload,
    LpEvidenceRecord, request_fingerprint,
};
use crate::trait_api::EventStore;

/// Embedded idempotent PostgreSQL 16+ initialization DDL implementing
/// `docs/spec/postgres-scale-adapter.md` §3–§5.
pub const POSTGRES_INIT_SQL: &str = include_str!("../migrations/0001_kotogram_postgres_init.sql");

/// Canonical PostgreSQL GUC setting name used by RLS policies and transaction
/// tenant-scope binding (`docs/spec/postgres-scale-adapter.md` §4 and §5).
pub const TENANT_SETTING_NAME: &str = "app.current_profile_id";

/// Parameterized transaction-local SQL statement that binds the tenant scope
/// safely under PgBouncer transaction pooling (`is_local = true`).
///
/// PostgreSQL utility statements (`SET LOCAL ...`) do not accept query bind
/// parameters (`$1`); `set_config(..., $1, true)` provides identical
/// transaction-local semantics with genuine bind-parameter isolation.
pub const TENANT_SCOPE_SET_CONFIG_SQL: &str =
    "SELECT set_config('app.current_profile_id', $1, true)";

/// Hash partition count for `learner_events` and `command_commits`.
pub const POSTGRES_HASH_PARTITIONS: u32 = 64;

/// Required profile checkpoint cadence (`K = 64` events, bounding cold delta
/// replay to at most 63 rows per `docs/spec/postgres-scale-adapter.md` §3.5).
pub const DEFAULT_CHECKPOINT_CADENCE: u64 = 64;

/// Minimum allowed server pool size.
pub const MIN_POOL_CONNECTIONS: u32 = 1;

/// Maximum allowed server pool size per PgBouncer pooling budget (`~64-128`,
/// `docs/spec/postgres-scale-adapter.md` §2).
pub const MAX_POOL_CONNECTIONS: u32 = 128;

/// Upper bound on TCP/TLS connection timeout (30s).
pub const MAX_CONNECT_TIMEOUT_MS: u64 = 30_000;

/// Upper bound on per-statement timeout (30s).
pub const MAX_STATEMENT_TIMEOUT_MS: u64 = 30_000;

/// Maximum permitted byte length for a `profile_id` bound into tenant scope.
pub const MAX_PROFILE_ID_LEN: usize = 128;

/// All learner tables that must enforce `ENABLE` + `FORCE` Row-Level Security
/// with a tenant-isolation policy keyed to [`TENANT_SETTING_NAME`].
pub const LEARNER_RLS_TABLES: [&str; 5] = [
    "profiles",
    "learner_events",
    "session_heads",
    "command_commits",
    "profile_checkpoints",
];

/// All tables partitioned by `HASH (profile_id)` into 64 partitions (`p00..p63`).
pub const HASH_PARTITIONED_TABLES: [&str; 2] = ["learner_events", "command_commits"];

/// Forbidden PII / tenant identifier columns on `corpus_generation_outbox`.
const FORBIDDEN_OUTBOX_COLUMNS: [&str; 16] = [
    "profile_id",
    "learner_id",
    "user_id",
    "account_id",
    "session_id",
    "email",
    "phone",
    "ip_address",
    "kms_key_ref",
    "payload_enc",
    "projection_enc",
    "jwt",
    "auth_token",
    "display_name",
    "learner_name",
    "pii",
];

/// Structured error collecting one or more PostgreSQL contract violations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostgresContractError {
    pub violations: Vec<String>,
}

impl PostgresContractError {
    fn single(message: impl Into<String>) -> Self {
        Self {
            violations: vec![message.into()],
        }
    }
}

impl fmt::Display for PostgresContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "postgres contract validation failed ({} violation(s)): {}",
            self.violations.len(),
            self.violations.join("; ")
        )
    }
}

impl std::error::Error for PostgresContractError {}

impl From<PostgresContractError> for StoreError {
    fn from(err: PostgresContractError) -> Self {
        Self::InvalidArgument(err.to_string())
    }
}

/// PgBouncer pooling mode (`docs/spec/postgres-scale-adapter.md` §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PgBouncerPoolMode {
    Transaction,
    Session,
    Statement,
}

/// PostgreSQL client TLS enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostgresTlsMode {
    Disable,
    Prefer,
    Require,
    VerifyCa,
    VerifyFull,
}

impl PostgresTlsMode {
    /// Returns `true` for modes that refuse unencrypted downgrade on the wire.
    #[must_use]
    pub const fn enforces_tls(self) -> bool {
        matches!(self, Self::Require | Self::VerifyCa | Self::VerifyFull)
    }
}

/// Fail-closed runtime configuration contract for `PostgresEventStore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostgresAdapterConfig {
    pub host: String,
    pub port: u16,
    pub database: String,
    pub application_name: String,
    pub pooling_mode: PgBouncerPoolMode,
    /// Must remain `false`: session-level `SET` leaks across pooled clients.
    pub allow_session_level_set: bool,
    /// Must remain `false`: server-side prepared statements leak across
    /// PgBouncer transaction-pooled backends.
    pub enable_prepared_statement_cache: bool,
    pub tls_mode: PostgresTlsMode,
    pub min_pool_connections: u32,
    pub max_pool_connections: u32,
    pub connect_timeout_ms: u64,
    pub statement_timeout_ms: u64,
    pub lock_timeout_ms: u64,
    pub checkpoint_cadence: u64,
    pub tenant_setting_name: String,
}

impl Default for PostgresAdapterConfig {
    fn default() -> Self {
        Self::for_local_dev("kotogram")
    }
}

impl PostgresAdapterConfig {
    /// Build a production-safe default configuration enforcing `VerifyFull`
    /// TLS, PgBouncer transaction pooling, bounded pool size, and `K = 64`
    /// checkpoint cadence.
    #[must_use]
    pub fn for_production(host: impl Into<String>, database: impl Into<String>) -> Self {
        Self {
            host: host.into(),
            port: 6432,
            database: database.into(),
            application_name: "kotogram-serve".to_owned(),
            pooling_mode: PgBouncerPoolMode::Transaction,
            allow_session_level_set: false,
            enable_prepared_statement_cache: false,
            tls_mode: PostgresTlsMode::VerifyFull,
            min_pool_connections: 4,
            max_pool_connections: 64,
            connect_timeout_ms: 5_000,
            statement_timeout_ms: 10_000,
            lock_timeout_ms: 2_000,
            checkpoint_cadence: DEFAULT_CHECKPOINT_CADENCE,
            tenant_setting_name: TENANT_SETTING_NAME.to_owned(),
        }
    }

    /// Build a loopback development configuration targeting local PgBouncer.
    #[must_use]
    pub fn for_local_dev(database: impl Into<String>) -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 6432,
            database: database.into(),
            application_name: "kotogram-serve".to_owned(),
            pooling_mode: PgBouncerPoolMode::Transaction,
            allow_session_level_set: false,
            enable_prepared_statement_cache: false,
            tls_mode: PostgresTlsMode::Require,
            min_pool_connections: 2,
            max_pool_connections: 32,
            connect_timeout_ms: 5_000,
            statement_timeout_ms: 10_000,
            lock_timeout_ms: 2_000,
            checkpoint_cadence: DEFAULT_CHECKPOINT_CADENCE,
            tenant_setting_name: TENANT_SETTING_NAME.to_owned(),
        }
    }

    /// Fail-closed validation enforcing PgBouncer transaction-pooling rules,
    /// non-loopback TLS, bounded pool limits, positive bounded timeouts,
    /// `K = 64` checkpoint cadence, and canonical RLS GUC naming.
    pub fn validate(&self) -> Result<(), PostgresContractError> {
        let mut violations = Vec::new();

        if self.host.is_empty()
            || self.host.trim() != self.host
            || self
                .host
                .chars()
                .any(|c| c.is_whitespace() || c.is_control())
        {
            violations
                .push("host must be non-empty without whitespace or control chars".to_owned());
        }

        if self.port == 0 {
            violations.push("port must be greater than 0".to_owned());
        }

        if self.database.is_empty()
            || self.database.trim() != self.database
            || self
                .database
                .chars()
                .any(|c| c.is_whitespace() || c.is_control())
        {
            violations
                .push("database must be non-empty without whitespace or control chars".to_owned());
        }

        if validate_safe_ascii_token(&self.application_name).is_err() {
            violations.push(
                "application_name must be non-empty safe printable ASCII without quotes or semicolons"
                    .to_owned(),
            );
        }

        if self.pooling_mode != PgBouncerPoolMode::Transaction {
            violations.push(format!(
                "pooling_mode must be transaction for PgBouncer compatibility, got {:?}",
                self.pooling_mode
            ));
        }

        if self.allow_session_level_set {
            violations.push(
                "allow_session_level_set must be false under PgBouncer transaction pooling"
                    .to_owned(),
            );
        }

        if self.enable_prepared_statement_cache {
            violations.push(
                "enable_prepared_statement_cache must be false under PgBouncer transaction pooling"
                    .to_owned(),
            );
        }

        if !self.host.is_empty() && !is_loopback_host(&self.host) && !self.tls_mode.enforces_tls() {
            violations.push(format!(
                "non-loopback host '{}' requires TLS mode require/verify_ca/verify_full, got {:?}",
                self.host, self.tls_mode
            ));
        }

        if self.min_pool_connections < MIN_POOL_CONNECTIONS {
            violations.push(format!(
                "min_pool_connections must be >= {MIN_POOL_CONNECTIONS}, got {}",
                self.min_pool_connections
            ));
        }

        if self.max_pool_connections < self.min_pool_connections {
            violations.push(format!(
                "max_pool_connections ({}) must be >= min_pool_connections ({})",
                self.max_pool_connections, self.min_pool_connections
            ));
        }

        if self.max_pool_connections > MAX_POOL_CONNECTIONS {
            violations.push(format!(
                "max_pool_connections ({}) exceeds PgBouncer server pool cap ({MAX_POOL_CONNECTIONS})",
                self.max_pool_connections
            ));
        }

        if self.connect_timeout_ms == 0 || self.connect_timeout_ms > MAX_CONNECT_TIMEOUT_MS {
            violations.push(format!(
                "connect_timeout_ms must be in 1..={MAX_CONNECT_TIMEOUT_MS}, got {}",
                self.connect_timeout_ms
            ));
        }

        if self.statement_timeout_ms == 0 || self.statement_timeout_ms > MAX_STATEMENT_TIMEOUT_MS {
            violations.push(format!(
                "statement_timeout_ms must be in 1..={MAX_STATEMENT_TIMEOUT_MS}, got {}",
                self.statement_timeout_ms
            ));
        }

        if self.lock_timeout_ms == 0 || self.lock_timeout_ms > self.statement_timeout_ms {
            violations.push(format!(
                "lock_timeout_ms must be in 1..=statement_timeout_ms ({}), got {}",
                self.statement_timeout_ms, self.lock_timeout_ms
            ));
        }

        if self.checkpoint_cadence != DEFAULT_CHECKPOINT_CADENCE {
            violations.push(format!(
                "checkpoint_cadence must equal K={DEFAULT_CHECKPOINT_CADENCE}, got {}",
                self.checkpoint_cadence
            ));
        }

        if self.tenant_setting_name != TENANT_SETTING_NAME {
            violations.push(format!(
                "tenant_setting_name must equal '{TENANT_SETTING_NAME}', got '{}'",
                self.tenant_setting_name
            ));
        }

        if violations.is_empty() {
            Ok(())
        } else {
            Err(PostgresContractError { violations })
        }
    }
}

/// Returns `true` strictly for `localhost` or a valid IPv4/IPv6 loopback address.
#[must_use]
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Parameterized transaction-local tenant scope binding for PostgreSQL drivers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantScopeBinding {
    /// Static parameterized SQL (`SELECT set_config('app.current_profile_id', $1, true)`).
    pub sql: &'static str,
    /// Canonical GUC name (`app.current_profile_id`).
    pub setting_name: &'static str,
    /// Validated `profile_id` value to pass as bind parameter `$1`.
    pub profile_id_param: String,
}

/// Validate a `profile_id` before binding it into PostgreSQL tenant scope.
///
/// Rejects empty/whitespace strings, control characters, quotes, semicolons,
/// backslashes, dollar-quoting delimiters, SQL comment tokens, non-ASCII
/// characters, and identifiers exceeding [`MAX_PROFILE_ID_LEN`] bytes.
pub fn validate_profile_id_for_sql(profile_id: &str) -> Result<&str, PostgresContractError> {
    if profile_id.is_empty() {
        return Err(PostgresContractError::single(
            "profile_id must not be empty",
        ));
    }
    if profile_id.len() > MAX_PROFILE_ID_LEN {
        return Err(PostgresContractError::single(format!(
            "profile_id length {} exceeds maximum {MAX_PROFILE_ID_LEN}",
            profile_id.len()
        )));
    }
    validate_safe_ascii_token(profile_id).map_err(|reason| {
        PostgresContractError::single(format!("invalid profile_id for tenant scope: {reason}"))
    })?;
    Ok(profile_id)
}

fn validate_safe_ascii_token(value: &str) -> Result<(), &'static str> {
    if value.is_empty() {
        return Err("value must not be empty");
    }
    if value.contains("--") || value.contains("/*") || value.contains("*/") {
        return Err("must not contain SQL comment markers");
    }
    for ch in value.chars() {
        if ch.is_control() {
            return Err("must not contain control characters");
        }
        if ch.is_whitespace() {
            return Err("must not contain whitespace");
        }
        if !ch.is_ascii_graphic() {
            return Err("must contain only printable ASCII characters");
        }
        if matches!(ch, '\'' | '"' | ';' | '\\' | '$' | '`') {
            return Err("must not contain SQL quote, semicolon, escape, or dollar delimiters");
        }
    }
    Ok(())
}

/// Build the canonical parameterized transaction-local tenant scope query
/// (`SELECT set_config('app.current_profile_id', $1, true)`) with a strictly
/// validated `profile_id` bind parameter.
pub fn build_tenant_scope_binding(
    profile_id: &str,
) -> Result<TenantScopeBinding, PostgresContractError> {
    let validated = validate_profile_id_for_sql(profile_id)?;
    Ok(TenantScopeBinding {
        sql: TENANT_SCOPE_SET_CONFIG_SQL,
        setting_name: TENANT_SETTING_NAME,
        profile_id_param: validated.to_owned(),
    })
}

/// Build a strictly validated literal `SET LOCAL` statement for simple-protocol
/// scripts where bind parameters are unavailable.
///
/// Prefer [`build_tenant_scope_binding`] (`SELECT set_config(..., $1, true)`)
/// for parameterized client drivers because PostgreSQL does not allow `$1`
/// parameters inside `SET LOCAL`.
pub fn build_set_local_profile_sql(profile_id: &str) -> Result<String, PostgresContractError> {
    let validated = validate_profile_id_for_sql(profile_id)?;
    Ok(format!("SET LOCAL {TENANT_SETTING_NAME} = '{validated}';"))
}

/// Summary report returned by [`verify_postgres_init_sql`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostgresDdlReport {
    pub tables_verified: Vec<String>,
    pub rls_tables_verified: Vec<String>,
    pub hash_partitioned_tables: Vec<String>,
    pub outbox_columns: Vec<String>,
}

/// Static contract verifier for the PostgreSQL 16+ initialization DDL.
///
/// Strips SQL comments before parsing so commented-out directives cannot pass
/// verification, and checks:
/// - Zero session-level `SET`, `set_config(..., false)`, `BYPASSRLS`, or
///   `DISABLE ROW LEVEL SECURITY` directives.
/// - Idempotent `CREATE TABLE IF NOT EXISTS` for all 6 spec tables with exact
///   primary keys, required columns, and `CHECK` constraints.
/// - 64-way `HASH (profile_id)` partitioning (`p00..p63` via `DO $$` loops,
///   `MODULUS 64`, `lpad(..., 2, '0')`, never invalid `%02s`) on
///   `learner_events` and `command_commits`.
/// - Partial polling index `idx_corpus_outbox_poll` on `corpus_generation_outbox`.
/// - `ENABLE ROW LEVEL SECURITY`, `FORCE ROW LEVEL SECURITY`, and fail-closed
///   `USING`/`WITH CHECK` tenant-isolation policies keyed to
///   `current_setting('app.current_profile_id', true)` on all 5 learner tables.
/// - Zero learner identifiers or PII columns and zero FK references to learner
///   tables on `corpus_generation_outbox`.
pub fn verify_postgres_init_sql(sql: &str) -> Result<PostgresDdlReport, PostgresContractError> {
    let stripped = strip_sql_comments(sql);
    let statements = split_top_level_statements(&stripped);
    let mut violations = Vec::new();

    if statements.is_empty() {
        return Err(PostgresContractError::single(
            "SQL input is empty after stripping comments",
        ));
    }

    let normalized_all = normalize_ws(&stripped).to_ascii_lowercase();
    if normalized_all.contains("bypassrls") {
        violations.push("DDL must not grant or reference BYPASSRLS".to_owned());
    }
    if normalized_all.contains("disable row level security") {
        violations.push("DDL must not contain DISABLE ROW LEVEL SECURITY".to_owned());
    }
    if normalized_all.contains("%02s") {
        violations.push(
            "DDL contains invalid PostgreSQL format() specifier '%02s'; use lpad(..., 2, '0')"
                .to_owned(),
        );
    }

    for stmt in &statements {
        let norm = normalize_ws(stmt);
        let lower = norm.to_ascii_lowercase();
        if lower.starts_with("set ") && !lower.starts_with("set local ") {
            violations.push(format!(
                "session-level SET is forbidden under PgBouncer transaction pooling: '{norm}'"
            ));
        }
        if lower.starts_with("set session ") {
            violations.push(format!(
                "SET SESSION is forbidden under PgBouncer transaction pooling: '{norm}'"
            ));
        }
        if has_non_local_set_config(&lower) {
            violations.push(
                "set_config(..., false) is session-scoped and forbidden under PgBouncer transaction pooling"
                    .to_owned(),
            );
        }
        if lower.starts_with("do $$") {
            check_do_block_for_session_set(&lower, &mut violations);
        }
        if lower.starts_with("alter table corpus_generation_outbox ")
            && FORBIDDEN_OUTBOX_COLUMNS
                .iter()
                .any(|bad| lower.contains(bad))
        {
            violations.push(format!(
                "ALTER TABLE corpus_generation_outbox must not introduce learner/PII columns: '{norm}'"
            ));
        }
    }

    let tables = extract_create_tables(&statements, &mut violations);

    verify_table_contract(
        &tables,
        "profiles",
        &[
            "profile_id",
            "status",
            "kms_key_ref",
            "created_at",
            "deleted_at",
        ],
        &["primary key", "status in ('active', 'deleting', 'deleted')"],
        None,
        &mut violations,
    );
    verify_table_contract(
        &tables,
        "learner_events",
        &[
            "profile_id",
            "event_seq",
            "session_id",
            "session_rev",
            "request_id",
            "server_timestamp_ms",
            "content_edition",
            "payload_enc",
            "payload_json",
            "created_at",
        ],
        &[
            "primary key (profile_id, event_seq)",
            "check ((payload_enc is not null) <> (payload_json is not null))",
        ],
        Some("partition by hash (profile_id)"),
        &mut violations,
    );
    verify_table_contract(
        &tables,
        "session_heads",
        &[
            "profile_id",
            "session_id",
            "session_rev",
            "last_event_seq",
            "content_edition",
            "updated_at",
        ],
        &["primary key (profile_id, session_id)"],
        None,
        &mut violations,
    );
    verify_table_contract(
        &tables,
        "command_commits",
        &[
            "profile_id",
            "request_id",
            "session_id",
            "method",
            "request_hash",
            "prev_session_rev",
            "new_session_rev",
            "event_seqs",
            "server_timestamp_ms",
            "response_json",
            "created_at",
        ],
        &["primary key (profile_id, request_id)"],
        Some("partition by hash (profile_id)"),
        &mut violations,
    );
    verify_table_contract(
        &tables,
        "profile_checkpoints",
        &[
            "profile_id",
            "schema_version",
            "checkpoint_event_seq",
            "projection_enc",
            "projection_json",
            "updated_at",
        ],
        &[
            "primary key",
            "check ((projection_enc is not null) <> (projection_json is not null))",
        ],
        None,
        &mut violations,
    );
    verify_table_contract(
        &tables,
        "corpus_generation_outbox",
        &[
            "need_hash",
            "content_edition",
            "need_spec_json",
            "request_count",
            "status",
            "lease_expires_at",
            "created_at",
            "updated_at",
        ],
        &[
            "primary key",
            "status in ('queued', 'in_progress', 'approved', 'rejected')",
        ],
        None,
        &mut violations,
    );

    // Verify 64-way partition creation DO blocks for both partitioned tables.
    for part_table in HASH_PARTITIONED_TABLES {
        if !has_64_partition_do_block(&statements, part_table) {
            violations.push(format!(
                "missing 64-way DO $$ partition loop (0..63, MODULUS 64, lpad p00..p63) for '{part_table}'"
            ));
        }
    }

    // Verify partial index on corpus_generation_outbox.
    let has_outbox_index = statements.iter().any(|stmt| {
        let lower = normalize_ws(stmt).to_ascii_lowercase();
        lower.starts_with(
            "create index if not exists idx_corpus_outbox_poll on corpus_generation_outbox",
        ) && lower.contains("(status, lease_expires_at, request_count desc)")
            && lower.contains("where status in ('queued', 'in_progress')")
    });
    if !has_outbox_index {
        violations.push(
            "missing idempotent partial index idx_corpus_outbox_poll on corpus_generation_outbox"
                .to_owned(),
        );
    }

    // Verify ENABLE + FORCE RLS and fail-closed tenant-isolation policies on all learner tables.
    for table in LEARNER_RLS_TABLES {
        let enable_pat = format!("alter table {table} enable row level security");
        let force_pat = format!("alter table {table} force row level security");

        let has_enable = statements
            .iter()
            .any(|s| normalize_ws(s).to_ascii_lowercase() == enable_pat);
        let has_force = statements
            .iter()
            .any(|s| normalize_ws(s).to_ascii_lowercase() == force_pat);

        if !has_enable {
            violations.push(format!(
                "missing 'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY'"
            ));
        }
        if !has_force {
            violations.push(format!(
                "missing 'ALTER TABLE {table} FORCE ROW LEVEL SECURITY'"
            ));
        }
        if !has_tenant_isolation_policy(&statements, table) {
            violations.push(format!(
                "missing fail-closed tenant-isolation policy on '{table}' checking current_setting('{TENANT_SETTING_NAME}', true) in both USING and WITH CHECK"
            ));
        }
    }

    // Verify zero-PII and zero-learner-reference invariants on corpus_generation_outbox.
    let mut outbox_columns = Vec::new();
    if let Some(outbox) = tables.get("corpus_generation_outbox") {
        let body_lower = normalize_ws(&outbox.body).to_ascii_lowercase();
        for learner_table in LEARNER_RLS_TABLES {
            let fk_pat = format!("references {learner_table}");
            if body_lower.contains(&fk_pat) {
                violations.push(format!(
                    "corpus_generation_outbox must not reference learner table '{learner_table}'"
                ));
            }
        }
        for col in &outbox.columns {
            outbox_columns.push(col.clone());
            if FORBIDDEN_OUTBOX_COLUMNS
                .iter()
                .any(|bad| col == bad || col.contains(bad))
            {
                violations.push(format!(
                    "corpus_generation_outbox contains forbidden learner/PII column '{col}'"
                ));
            }
        }
    }

    if !violations.is_empty() {
        return Err(PostgresContractError { violations });
    }

    Ok(PostgresDdlReport {
        tables_verified: tables.keys().cloned().collect(),
        rls_tables_verified: LEARNER_RLS_TABLES.iter().map(|s| (*s).to_owned()).collect(),
        hash_partitioned_tables: HASH_PARTITIONED_TABLES
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        outbox_columns,
    })
}

struct ParsedTable {
    idempotent: bool,
    body: String,
    trailer: String,
    columns: Vec<String>,
}

fn verify_table_contract(
    tables: &BTreeMap<String, ParsedTable>,
    name: &str,
    required_columns: &[&str],
    required_clauses: &[&str],
    required_trailer: Option<&str>,
    violations: &mut Vec<String>,
) {
    let Some(table) = tables.get(name) else {
        violations.push(format!("missing required table '{name}'"));
        return;
    };
    if !table.idempotent {
        violations.push(format!(
            "table '{name}' must be created with CREATE TABLE IF NOT EXISTS"
        ));
    }
    for col in required_columns {
        if !table.columns.iter().any(|c| c == col) {
            violations.push(format!("table '{name}' is missing required column '{col}'"));
        }
    }
    let body_lower = normalize_ws(&table.body).to_ascii_lowercase();
    for clause in required_clauses {
        if !body_lower.contains(clause) {
            violations.push(format!(
                "table '{name}' is missing required constraint/clause '{clause}'"
            ));
        }
    }
    if let Some(trailer) = required_trailer {
        let trailer_lower = normalize_ws(&table.trailer).to_ascii_lowercase();
        if !trailer_lower.contains(trailer) {
            violations.push(format!(
                "table '{name}' is missing required partitioning clause '{trailer}'"
            ));
        }
    }
}

fn has_64_partition_do_block(statements: &[String], table_name: &str) -> bool {
    let prefix_literal = format!("'{table_name}_p'");
    let part_of = format!("partition of {table_name}");
    statements.iter().any(|stmt| {
        let lower = normalize_ws(stmt).to_ascii_lowercase();
        lower.starts_with("do $$")
            && lower.contains("in 0..63 loop")
            && lower.contains("create table if not exists")
            && lower.contains(&part_of)
            && lower.contains("modulus 64")
            && lower.contains("remainder")
            && lower.contains(&prefix_literal)
            && lower.contains("lpad(")
            && lower.contains(", 2, '0')")
    })
}

fn has_tenant_isolation_policy(statements: &[String], table_name: &str) -> bool {
    let target_clause = format!(" on {table_name} ");
    let using_clause =
        format!("using (profile_id = current_setting('{TENANT_SETTING_NAME}', true))");
    let check_clause =
        format!("with check (profile_id = current_setting('{TENANT_SETTING_NAME}', true))");
    let drop_target = format!(" on {table_name}");
    let has_drop_guard = statements.iter().any(|stmt| {
        let lower = normalize_ws(stmt).to_ascii_lowercase();
        lower.starts_with("drop policy if exists ") && lower.ends_with(&drop_target)
    });

    statements.iter().any(|stmt| {
        let lower = normalize_ws(stmt).to_ascii_lowercase();
        let idempotent_policy =
            (lower.starts_with("do $$") && lower.contains("if not exists")) || has_drop_guard;
        if !idempotent_policy {
            return false;
        }
        let mut search_from = 0usize;
        while let Some(offset) = lower[search_from..].find("create policy ") {
            let start = search_from + offset;
            let rest = &lower[start..];
            let end = rest.find(';').unwrap_or(rest.len());
            let policy_stmt = &rest[..end];
            if policy_stmt.contains(&target_clause)
                && policy_stmt.contains(&using_clause)
                && policy_stmt.contains(&check_clause)
            {
                return true;
            }
            search_from = start + "create policy ".len();
        }
        false
    })
}

fn has_non_local_set_config(lower_stmt: &str) -> bool {
    let mut offset = 0usize;
    while let Some(idx) = lower_stmt[offset..].find("set_config(") {
        let start = offset + idx + "set_config(".len();
        if let Some(close) = lower_stmt[start..].find(')') {
            let args = &lower_stmt[start..start + close];
            let parts: Vec<&str> = args.split(',').map(str::trim).collect();
            if parts.len() == 3 && parts[2] != "true" {
                return true;
            }
        }
        offset = start;
    }
    false
}

fn check_do_block_for_session_set(lower_do_stmt: &str, violations: &mut Vec<String>) {
    let Some(first) = lower_do_stmt.find("$$") else {
        return;
    };
    let body_start = first + 2;
    let Some(end_rel) = lower_do_stmt[body_start..].rfind("$$") else {
        return;
    };
    let body = &lower_do_stmt[body_start..body_start + end_rel];
    for sub in body.split(';') {
        let trimmed = sub.trim();
        let candidate = trimmed
            .strip_prefix("begin ")
            .or_else(|| trimmed.strip_prefix("then "))
            .or_else(|| trimmed.strip_prefix("loop "))
            .unwrap_or(trimmed)
            .trim();
        if (candidate.starts_with("set ") && !candidate.starts_with("set local "))
            || candidate.starts_with("set session ")
        {
            violations.push(format!(
                "session-level SET inside DO $$ block is forbidden under PgBouncer transaction pooling: '{candidate}'"
            ));
        }
    }
}

fn extract_create_tables(
    statements: &[String],
    violations: &mut Vec<String>,
) -> BTreeMap<String, ParsedTable> {
    let mut tables = BTreeMap::new();
    for stmt in statements {
        let norm = normalize_ws(stmt);
        let lower = norm.to_ascii_lowercase();
        let (idempotent, after_kw) =
            if let Some(rest) = lower.strip_prefix("create table if not exists ") {
                (true, &norm[norm.len() - rest.len()..])
            } else if let Some(rest) = lower.strip_prefix("create table ") {
                (false, &norm[norm.len() - rest.len()..])
            } else {
                continue;
            };

        let Some(open_paren) = after_kw.find('(') else {
            continue;
        };
        let raw_name = after_kw[..open_paren].trim();
        let table_name = raw_name
            .rsplit('.')
            .next()
            .unwrap_or(raw_name)
            .trim_matches('"')
            .to_ascii_lowercase();

        let Some(close_paren) = find_matching_paren(after_kw, open_paren) else {
            violations.push(format!(
                "unbalanced parentheses in CREATE TABLE '{table_name}'"
            ));
            continue;
        };

        let body = after_kw[open_paren + 1..close_paren].trim().to_owned();
        let trailer = after_kw[close_paren + 1..].trim().to_owned();
        let columns = extract_column_names(&body);

        tables.insert(
            table_name,
            ParsedTable {
                idempotent,
                body,
                trailer,
                columns,
            },
        );
    }
    tables
}

fn find_matching_paren(input: &str, open_idx: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let mut depth = 0usize;
    let mut in_single = false;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => in_single = true,
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_column_names(table_body: &str) -> Vec<String> {
    let mut cols = Vec::new();
    for item in split_top_level_commas(table_body) {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(first_token) = trimmed.split_whitespace().next() else {
            continue;
        };
        let lower_token = first_token.trim_matches('"').to_ascii_lowercase();
        if matches!(
            lower_token.as_str(),
            "primary" | "check" | "constraint" | "unique" | "foreign" | "exclude"
        ) {
            continue;
        }
        cols.push(lower_token);
    }
    cols
}

fn split_top_level_commas(input: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let bytes = input.as_bytes();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_single = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => in_single = true,
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                items.push(&input[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < input.len() {
        items.push(&input[start..]);
    }
    items
}

fn strip_sql_comments(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut i = 0usize;
    let mut in_single = false;

    while i < bytes.len() {
        if in_single {
            let ch = sql[i..].chars().next().unwrap();
            out.push(ch);
            if ch == '\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    out.push('\'');
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += ch.len_utf8();
            continue;
        }

        if bytes[i] == b'\'' {
            in_single = true;
            out.push('\'');
            i += 1;
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                i = bytes.len();
            }
            out.push(' ');
            continue;
        }

        let ch = sql[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn split_top_level_statements(sql: &str) -> Vec<String> {
    let bytes = sql.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_dollar = false;

    while i < bytes.len() {
        if in_single {
            if bytes[i] == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'\'' {
            in_single = true;
            i += 1;
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'$' {
            in_dollar = !in_dollar;
            i += 2;
            continue;
        }

        if bytes[i] == b';' && !in_dollar {
            let stmt = sql[start..i].trim();
            if !stmt.is_empty() {
                out.push(stmt.to_owned());
            }
            start = i + 1;
        }
        i += 1;
    }

    let trailing = sql[start..].trim();
    if !trailing.is_empty() {
        out.push(trailing.to_owned());
    }
    out
}

fn normalize_ws(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Result summary returned by the backend-agnostic [`EventStore`] conformance suites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConformanceReport {
    pub scenarios_passed: usize,
    pub reopen_durability_verified: bool,
    pub scenario_names: Vec<&'static str>,
}

/// Run the full backend-agnostic [`EventStore`] parity conformance suite against
/// any persistent store factory (`RedbEventStore` on disk or future `PostgresEventStore`).
///
/// Exercises EVERY semantic invariant required for `RedbEventStore` <-> `PostgresEventStore`
/// parity, including true `drop` + reopen durability by invoking `open_store()` again after
/// dropping the first handle:
/// 1. `request_id` idempotency checked before `session_rev` conflict.
/// 2. `IDEMPOTENCY_PAYLOAD_MISMATCH` on payload hash or RPC method reuse.
/// 3. `SESSION_REV_CONFLICT` on stale/future revisions + input validation.
/// 4. Strict cross-tenant isolation across distinct & prefix-similar `profile_id`s.
/// 5. Checkpoint write/load, bounded delta replay across `K = 64` boundary, and soft reset.
/// 6. Contiguous append ordering, `after_seq` pagination, and privacy export parity.
/// 7. Multi-threaded same-`request_id` and same-`session_rev` contention.
/// 8. Crash/restart reopen durability (events, checkpoints, projections, idempotency,
///    payload mismatch, `session_rev`, post-reopen append, and delete durability).
///
/// Note: Ephemeral in-memory stores whose backing storage is destroyed on `drop`
/// cannot pass the reopen durability scenario; use
/// [`run_event_store_semantic_conformance_suite`] to verify all non-reopen invariants
/// against an in-memory store without faking persistence.
pub fn run_event_store_conformance_suite<F, S>(
    mut open_store: F,
) -> Result<ConformanceReport, StoreError>
where
    F: FnMut() -> Result<S, StoreError>,
    S: EventStore,
{
    let store = open_store()?;
    let mut report = run_event_store_semantic_conformance_suite(&store)?;

    let run_id = Uuid::new_v4();
    let durable_profile = format!("conform-{run_id}-durable");
    let deleted_profile = format!("conform-{run_id}-deleted");
    let req_first = Uuid::new_v4();
    let req_second = Uuid::new_v4();
    let req_deleted = Uuid::new_v4();

    let params_first = json!({"session_id": "s1", "slot": "a"});
    let resp_first = json!({"session_rev": 1, "accepted": true});

    let c1 = store.commit_command(make_commit(
        &durable_profile,
        "s1",
        req_first,
        0,
        "attempt.apply",
        params_first.clone(),
        vec![
            LearnerEventPayload::SessionStarted {
                session_id: "s1".to_owned(),
                content_edition: "conformance-v1".to_owned(),
            },
            LearnerEventPayload::AttemptApplied {
                session_id: "s1".to_owned(),
                prompt_id: "p_dur_1".to_owned(),
                slot_id: Some("slot_a".to_owned()),
                accepted: true,
                display_mask: "[slot_a]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:dur_1".to_owned(),
                    kind: EvidenceKind::UnaidedCorrect,
                }],
            },
        ],
        resp_first.clone(),
    ))?;
    require(
        "reopen_durability",
        c1.status == CommitStatus::Committed && c1.event_seqs == vec![1, 2],
        "initial durable commit must assign event_seqs [1, 2]",
    )?;

    let cp_before = store.save_checkpoint(&durable_profile)?;
    require(
        "reopen_durability",
        cp_before.checkpoint_event_seq == 2,
        "saved checkpoint must sit at event_seq 2",
    )?;

    let c2 = store.commit_command(make_commit(
        &durable_profile,
        "s1",
        req_second,
        1,
        "attempt.submit",
        json!({"session_id": "s1", "done": true}),
        vec![LearnerEventPayload::AttemptSubmitted {
            session_id: "s1".to_owned(),
            prompt_id: "p_dur_1".to_owned(),
            completed: true,
            display_mask: "[slot_a]".to_owned(),
            evidence: vec![LpEvidenceRecord {
                lp_id: "lp:dur_2".to_owned(),
                kind: EvidenceKind::AssistedOrHint,
            }],
        }],
        json!({"session_rev": 2, "completed": true}),
    ))?;
    require(
        "reopen_durability",
        c2.event_seqs == vec![3] && c2.session_rev == 2,
        "second durable commit must advance to event_seq 3, session_rev 2",
    )?;

    // Also commit and delete a separate profile before reopen to verify zero ghost replay.
    store.commit_command(make_commit(
        &deleted_profile,
        "s1",
        req_deleted,
        0,
        "session.next",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({"deleted": true}),
    ))?;
    let removed = store.delete_profile(&deleted_profile)?;
    require(
        "reopen_durability",
        removed > 0,
        "delete_profile must remove rows for deleted_profile",
    )?;

    let events_before = store.read_events(&durable_profile, 0)?;
    let proj_before = store.load_projection(&durable_profile)?;
    let export_before = store.export_profile(&durable_profile)?;
    let rev_before = store.session_rev(&durable_profile, "s1")?;

    drop(store);

    let reopened = open_store()?;
    let events_after = reopened.read_events(&durable_profile, 0)?;
    require(
        "reopen_durability",
        events_after == events_before && events_after.len() == 3,
        "persisted events must survive drop + reopen identically",
    )?;

    let proj_after = reopened.load_projection(&durable_profile)?;
    require(
        "reopen_durability",
        proj_after == proj_before,
        "loaded projection must survive reopen identically",
    )?;
    require(
        "reopen_durability",
        reopened.rebuild_projection_from_scratch(&durable_profile)? == proj_before,
        "scratch replay after reopen must match pre-reopen projection",
    )?;
    require(
        "reopen_durability",
        reopened.load_checkpoint(&durable_profile)? == Some(cp_before),
        "persisted checkpoint must survive reopen identically",
    )?;
    require(
        "reopen_durability",
        reopened.export_profile(&durable_profile)? == export_before,
        "profile export must survive reopen identically",
    )?;
    require(
        "reopen_durability",
        reopened.session_rev(&durable_profile, "s1")? == rev_before,
        "session_rev must survive reopen identically",
    )?;

    // Idempotent replay, payload mismatch, and session_rev conflict must survive reopen.
    let replayed = reopened.commit_command(make_commit(
        &durable_profile,
        "s1",
        req_first,
        0,
        "attempt.apply",
        json!({"slot": "a", "session_id": "s1"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({"ignored_on_replay": true}),
    ))?;
    require(
        "reopen_durability",
        replayed.status == CommitStatus::IdempotentReplay
            && replayed.session_rev == 1
            && replayed.event_seqs == vec![1, 2]
            && replayed.response_json == resp_first,
        "idempotent replay must survive reopen with original outcome",
    )?;

    let mismatch = reopened.commit_command(make_commit(
        &durable_profile,
        "s1",
        req_first,
        0,
        "attempt.apply",
        json!({"session_id": "s1", "slot": "TAMPERED"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({}),
    ));
    require(
        "reopen_durability",
        matches!(
            mismatch,
            Err(StoreError::IdempotencyPayloadMismatch { request_id }) if request_id == req_first
        ),
        "payload mismatch rejection must survive reopen",
    )?;

    let conflict = reopened.commit_command(make_commit(
        &durable_profile,
        "s1",
        Uuid::new_v4(),
        1,
        "session.next",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({}),
    ));
    require(
        "reopen_durability",
        matches!(
            conflict,
            Err(StoreError::SessionRevConflict {
                expected: 1,
                actual: 2
            })
        ),
        "session_rev conflict check must survive reopen",
    )?;

    // Appending after reopen must continue contiguously at seq=4, rev=3.
    let c3 = reopened.commit_command(make_commit(
        &durable_profile,
        "s1",
        Uuid::new_v4(),
        2,
        "session.hint",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::HintIssued {
            session_id: "s1".to_owned(),
            prompt_id: "p_dur_2".to_owned(),
            hint_level: 1,
        }],
        json!({"session_rev": 3}),
    ))?;
    require(
        "reopen_durability",
        c3.status == CommitStatus::Committed && c3.event_seqs == vec![4] && c3.session_rev == 3,
        "post-reopen commit must continue contiguously at event_seq 4 and session_rev 3",
    )?;

    // Deleted profile must stay absent after reopen with zero ghost idempotency replay.
    require(
        "reopen_durability",
        reopened.read_events(&deleted_profile, 0)?.is_empty()
            && reopened.session_rev(&deleted_profile, "s1")? == 0
            && reopened
                .lookup_idempotency(
                    &deleted_profile,
                    req_deleted,
                    "session.next",
                    &request_fingerprint("session.next", &json!({"session_id": "s1"})),
                )?
                .is_none(),
        "deleted profile must remain completely absent after reopen",
    )?;

    report.scenarios_passed += 1;
    report.reopen_durability_verified = true;
    report.scenario_names.push("reopen_durability");
    Ok(report)
}

/// Run all single-handle semantic [`EventStore`] conformance invariants (every
/// parity check except cross-process/file reopen durability).
///
/// Use this directly on ephemeral in-memory stores such as
/// [`crate::RedbEventStore::in_memory`] where dropping the handle destroys storage.
pub fn run_event_store_semantic_conformance_suite<S: EventStore>(
    store: &S,
) -> Result<ConformanceReport, StoreError> {
    let run_id = Uuid::new_v4();
    let mut passed = Vec::new();

    check_idempotency_before_session_rev(store, run_id)?;
    passed.push("request_id_idempotency_before_session_rev");

    check_idempotency_payload_mismatch(store, run_id)?;
    passed.push("idempotency_payload_mismatch");

    check_session_rev_conflict_and_validation(store, run_id)?;
    passed.push("session_rev_conflict");

    check_cross_tenant_isolation(store, run_id)?;
    passed.push("cross_tenant_isolation");

    check_checkpoint_and_bounded_delta_replay(store, run_id)?;
    passed.push("checkpoint_write_load_and_bounded_delta_replay");

    check_append_ordering_and_export(store, run_id)?;
    passed.push("append_ordering_and_export");

    check_concurrent_commit_races(store, run_id)?;
    passed.push("concurrent_commit_races");

    Ok(ConformanceReport {
        scenarios_passed: passed.len(),
        reopen_durability_verified: false,
        scenario_names: passed,
    })
}

fn check_idempotency_before_session_rev<S: EventStore>(
    store: &S,
    run_id: Uuid,
) -> Result<(), StoreError> {
    let scenario = "request_id_idempotency_before_session_rev";
    let profile = format!("conform-{run_id}-idem");
    let req1 = Uuid::new_v4();
    let req2 = Uuid::new_v4();

    let p1 = json!({"session_id": "s1", "token": "a"});
    let hash1 = request_fingerprint("attempt.apply", &p1);
    require(
        scenario,
        store
            .lookup_idempotency(&profile, req1, "attempt.apply", &hash1)?
            .is_none(),
        "unseen request_id must return None from lookup_idempotency",
    )?;

    let resp1 = json!({"accepted": true, "session_rev": 1});
    let out1 = store.commit_command(make_commit(
        &profile,
        "s1",
        req1,
        0,
        "attempt.apply",
        p1,
        vec![LearnerEventPayload::AttemptApplied {
            session_id: "s1".to_owned(),
            prompt_id: "p1".to_owned(),
            slot_id: Some("slot_1".to_owned()),
            accepted: true,
            display_mask: "[slot_1]".to_owned(),
            evidence: vec![LpEvidenceRecord {
                lp_id: "lp:idem_1".to_owned(),
                kind: EvidenceKind::UnaidedCorrect,
            }],
        }],
        resp1.clone(),
    ))?;
    require(
        scenario,
        out1.status == CommitStatus::Committed
            && out1.session_rev == 1
            && out1.event_seqs == vec![1],
        "first commit must succeed at rev 1, seq [1]",
    )?;

    // Advance session_rev to 2 so req1's expected_session_rev=0 is now stale.
    let out2 = store.commit_command(make_commit(
        &profile,
        "s1",
        req2,
        1,
        "session.hint",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::HintIssued {
            session_id: "s1".to_owned(),
            prompt_id: "p1".to_owned(),
            hint_level: 1,
        }],
        json!({"hint_level": 1, "session_rev": 2}),
    ))?;
    require(
        scenario,
        out2.session_rev == 2 && out2.event_seqs == vec![2],
        "second commit must advance session_rev to 2",
    )?;

    // Retry req1 with stale expected_session_rev=0 and reordered JSON keys.
    let retry = store.commit_command(make_commit(
        &profile,
        "s1",
        req1,
        0,
        "attempt.apply",
        json!({"token": "a", "session_id": "s1"}),
        vec![LearnerEventPayload::AttemptApplied {
            session_id: "s1".to_owned(),
            prompt_id: "p1".to_owned(),
            slot_id: Some("slot_1".to_owned()),
            accepted: true,
            display_mask: "[slot_1]".to_owned(),
            evidence: vec![LpEvidenceRecord {
                lp_id: "lp:idem_1".to_owned(),
                kind: EvidenceKind::UnaidedCorrect,
            }],
        }],
        json!({"must_not_replace_original": true}),
    ))?;
    require(
        scenario,
        retry.status == CommitStatus::IdempotentReplay
            && retry.session_rev == 1
            && retry.event_seqs == vec![1]
            && retry.response_json == resp1,
        "retrying req1 after session_rev moved must return IdempotentReplay with original outcome",
    )?;

    let looked_up = store.lookup_idempotency(&profile, req1, "attempt.apply", &hash1)?;
    require(
        scenario,
        looked_up == Some(retry),
        "lookup_idempotency must return the identical IdempotentReplay outcome",
    )?;

    // Must not double-append or double-credit LP evidence.
    let events = store.read_events(&profile, 0)?;
    let proj = store.load_projection(&profile)?;
    require(
        scenario,
        events.len() == 2 && proj.lp_evidence["lp:idem_1"].unaided_correct == 1,
        "idempotent retry must never double-append events or double-credit evidence",
    )?;

    Ok(())
}

fn check_idempotency_payload_mismatch<S: EventStore>(
    store: &S,
    run_id: Uuid,
) -> Result<(), StoreError> {
    let scenario = "idempotency_payload_mismatch";
    let profile = format!("conform-{run_id}-mismatch");
    let req_id = Uuid::new_v4();
    let orig_params = json!({"session_id": "s1", "choice": "orig"});
    let orig_hash = request_fingerprint("attempt.apply", &orig_params);

    store.commit_command(make_commit(
        &profile,
        "s1",
        req_id,
        0,
        "attempt.apply",
        orig_params.clone(),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({"ok": true}),
    ))?;

    // Different payload hash with stale rev must still fail with IdempotencyPayloadMismatch.
    let payload_err = store.commit_command(make_commit(
        &profile,
        "s1",
        req_id,
        99,
        "attempt.apply",
        json!({"session_id": "s1", "choice": "mutated"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({}),
    ));
    require(
        scenario,
        matches!(
            payload_err,
            Err(StoreError::IdempotencyPayloadMismatch { request_id }) if request_id == req_id
        ),
        "mutated payload on reused request_id must fail with IdempotencyPayloadMismatch even when rev is stale",
    )?;

    // Different RPC method with identical hash must fail in both lookup and commit.
    let lookup_err = store.lookup_idempotency(&profile, req_id, "attempt.submit", &orig_hash);
    require(
        scenario,
        matches!(
            lookup_err,
            Err(StoreError::IdempotencyPayloadMismatch { request_id }) if request_id == req_id
        ),
        "lookup_idempotency must reject reused request_id with different method",
    )?;

    let mut wrong_method_commit = make_commit(
        &profile,
        "s1",
        req_id,
        0,
        "attempt.submit",
        orig_params,
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({}),
    );
    wrong_method_commit.request_hash = orig_hash;
    let commit_method_err = store.commit_command(wrong_method_commit);
    require(
        scenario,
        matches!(
            commit_method_err,
            Err(StoreError::IdempotencyPayloadMismatch { request_id }) if request_id == req_id
        ),
        "commit_command must reject reused request_id with different method",
    )?;

    require(
        scenario,
        store.read_events(&profile, 0)?.len() == 1 && store.session_rev(&profile, "s1")? == 1,
        "rejected payload mismatches must not mutate events or session_rev",
    )?;

    Ok(())
}

fn check_session_rev_conflict_and_validation<S: EventStore>(
    store: &S,
    run_id: Uuid,
) -> Result<(), StoreError> {
    let scenario = "session_rev_conflict";
    let profile = format!("conform-{run_id}-rev");

    require(
        scenario,
        store.session_rev(&profile, "s1")? == 0,
        "unseen session must report session_rev == 0",
    )?;

    store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        0,
        "session.next",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s1".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({"session_rev": 1}),
    ))?;

    // Stale expected_session_rev with fresh request_id conflicts.
    let stale = store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        0,
        "session.hint",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::HintIssued {
            session_id: "s1".to_owned(),
            prompt_id: "p1".to_owned(),
            hint_level: 1,
        }],
        json!({}),
    ));
    require(
        scenario,
        matches!(
            stale,
            Err(StoreError::SessionRevConflict {
                expected: 0,
                actual: 1
            })
        ),
        "stale expected_session_rev must return SessionRevConflict { expected: 0, actual: 1 }",
    )?;

    // Future expected_session_rev with fresh request_id conflicts.
    let future = store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        5,
        "session.hint",
        json!({"session_id": "s1"}),
        vec![LearnerEventPayload::HintIssued {
            session_id: "s1".to_owned(),
            prompt_id: "p1".to_owned(),
            hint_level: 1,
        }],
        json!({}),
    ));
    require(
        scenario,
        matches!(
            future,
            Err(StoreError::SessionRevConflict {
                expected: 5,
                actual: 1
            })
        ),
        "future expected_session_rev must return SessionRevConflict { expected: 5, actual: 1 }",
    )?;

    // Independent session under the same profile maintains its own session_rev.
    let s2_out = store.commit_command(make_commit(
        &profile,
        "s2",
        Uuid::new_v4(),
        0,
        "session.next",
        json!({"session_id": "s2"}),
        vec![LearnerEventPayload::SessionStarted {
            session_id: "s2".to_owned(),
            content_edition: "conformance-v1".to_owned(),
        }],
        json!({"session_rev": 1}),
    ))?;
    require(
        scenario,
        s2_out.session_rev == 1
            && store.session_rev(&profile, "s1")? == 1
            && store.session_rev(&profile, "s2")? == 1,
        "distinct session_ids under one profile must track independent session_rev counters",
    )?;

    // Empty events and blank identifiers must fail with InvalidArgument without mutation.
    let empty_ev = store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        1,
        "session.next",
        json!({}),
        vec![],
        json!({}),
    ));
    require(
        scenario,
        matches!(empty_ev, Err(StoreError::InvalidArgument(_))),
        "commit_command with empty events must return InvalidArgument",
    )?;

    for (p, s, m) in [
        (" ", "s1", "session.next"),
        (profile.as_str(), "", "session.next"),
        (profile.as_str(), "s1", "\t"),
    ] {
        let res = store.commit_command(make_commit(
            p,
            s,
            Uuid::new_v4(),
            1,
            m,
            json!({}),
            vec![LearnerEventPayload::SessionStarted {
                session_id: "s1".to_owned(),
                content_edition: "conformance-v1".to_owned(),
            }],
            json!({}),
        ));
        require(
            scenario,
            matches!(res, Err(StoreError::InvalidArgument(_))),
            "blank profile_id, session_id, or method must return InvalidArgument",
        )?;
    }

    require(
        scenario,
        store.read_events(&profile, 0)?.len() == 2,
        "conflicts and invalid arguments must leave event log unchanged",
    )?;

    Ok(())
}

fn check_cross_tenant_isolation<S: EventStore>(store: &S, run_id: Uuid) -> Result<(), StoreError> {
    let scenario = "cross_tenant_isolation";
    let p_short = format!("conform-{run_id}-t");
    let p_prefix = format!("conform-{run_id}-t2");
    let p_other = format!("conform-{run_id}-u");
    let shared_req = Uuid::new_v4();

    let tenants = [
        (&p_short, "session.next", "lp:t_short"),
        (&p_prefix, "attempt.apply", "lp:t_prefix"),
        (&p_other, "session.hint", "lp:t_other"),
    ];

    for (profile, method, lp_id) in tenants {
        let out = store.commit_command(make_commit(
            profile,
            "s1",
            shared_req,
            0,
            method,
            json!({"owner": profile}),
            vec![LearnerEventPayload::AttemptApplied {
                session_id: "s1".to_owned(),
                prompt_id: format!("prompt_{profile}"),
                slot_id: Some("slot_a".to_owned()),
                accepted: true,
                display_mask: "[slot_a]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: lp_id.to_owned(),
                    kind: EvidenceKind::UnaidedCorrect,
                }],
            }],
            json!({"owner": profile, "method": method}),
        ))?;
        require(
            scenario,
            out.status == CommitStatus::Committed && out.event_seqs == vec![1],
            "same request_id across distinct profiles must not collide",
        )?;
        store.save_checkpoint(profile)?;
    }

    for (profile, method, lp_id) in tenants {
        let hash = request_fingerprint(method, &json!({"owner": profile}));
        let idemp = store
            .lookup_idempotency(profile, shared_req, method, &hash)?
            .ok_or_else(|| {
                StoreError::CorruptLog(format!(
                    "conformance failure [{scenario}]: missing tenant idempotency receipt"
                ))
            })?;
        require(
            scenario,
            idemp.response_json["owner"] == profile.as_str(),
            "tenant idempotency lookup must return only that tenant's response",
        )?;

        let export = store.export_profile(profile)?;
        require(
            scenario,
            export.events.len() == 1
                && export.events[0].profile_id == *profile
                && export.projection.lp_evidence.len() == 1
                && export.projection.lp_evidence.contains_key(lp_id),
            "tenant export and projection must contain zero cross-tenant records",
        )?;
    }

    // Deleting p_short must not affect prefix-similar p_prefix or p_other.
    let deleted_count = store.delete_profile(&p_short)?;
    require(
        scenario,
        deleted_count > 0
            && store.delete_profile(&p_short)? == 0
            && store.read_events(&p_short, 0)?.is_empty()
            && store.session_rev(&p_short, "s1")? == 0
            && store.load_checkpoint(&p_short)?.is_none(),
        "delete_profile must completely erase target tenant state",
    )?;

    for (survivor, _, lp_id) in [&tenants[1], &tenants[2]] {
        let events = store.read_events(survivor, 0)?;
        let proj = store.load_projection(survivor)?;
        require(
            scenario,
            events.len() == 1
                && store.session_rev(survivor, "s1")? == 1
                && store.load_checkpoint(survivor)?.is_some()
                && proj.lp_evidence.contains_key(*lp_id),
            "deleting one tenant must leave prefix-similar and other tenants untouched",
        )?;
    }

    Ok(())
}

fn check_checkpoint_and_bounded_delta_replay<S: EventStore>(
    store: &S,
    run_id: Uuid,
) -> Result<(), StoreError> {
    let scenario = "checkpoint_write_load_and_bounded_delta_replay";
    let profile = format!("conform-{run_id}-checkpoint");

    require(
        scenario,
        store.load_checkpoint(&profile)?.is_none(),
        "new profile must start with no checkpoint",
    )?;

    // Commit 70 events across the K = 64 checkpoint boundary, saving an explicit
    // mid-stream checkpoint after 5 events and verifying bounded delta replay.
    for rev in 0..70u64 {
        let payload = match rev {
            0 => LearnerEventPayload::SessionStarted {
                session_id: "s1".to_owned(),
                content_edition: "conformance-v1".to_owned(),
            },
            1 => LearnerEventPayload::PromptAssigned {
                session_id: "s1".to_owned(),
                prompt_id: "p_cp_1".to_owned(),
                target_lp_ids: vec!["lp:cp_a".to_owned(), "lp:cp_b".to_owned()],
                is_symbolic_fixture: true,
            },
            2 => LearnerEventPayload::AttemptApplied {
                session_id: "s1".to_owned(),
                prompt_id: "p_cp_1".to_owned(),
                slot_id: None,
                accepted: false,
                display_mask: "[___]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:cp_a".to_owned(),
                    kind: EvidenceKind::UnaidedError,
                }],
            },
            3 => LearnerEventPayload::HintIssued {
                session_id: "s1".to_owned(),
                prompt_id: "p_cp_1".to_owned(),
                hint_level: 1,
            },
            4 => LearnerEventPayload::FeedbackSubmitted {
                session_id: "s1".to_owned(),
                prompt_id: "p_cp_1".to_owned(),
                kind: "unseen_alt_challenge".to_owned(),
                ticket_id: "tkt-cp".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:cp_b".to_owned(),
                    kind: EvidenceKind::AbstainUnseenAlt,
                }],
            },
            69 => LearnerEventPayload::AttemptSubmitted {
                session_id: "s1".to_owned(),
                prompt_id: "p_cp_1".to_owned(),
                completed: true,
                display_mask: "[slot_a]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:cp_b".to_owned(),
                    kind: EvidenceKind::AssistedOrHint,
                }],
            },
            _ => LearnerEventPayload::AttemptApplied {
                session_id: "s1".to_owned(),
                prompt_id: "p_cp_1".to_owned(),
                slot_id: Some("slot_a".to_owned()),
                accepted: true,
                display_mask: "[slot_a]".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:cp_a".to_owned(),
                    kind: EvidenceKind::UnaidedCorrect,
                }],
            },
        };

        store.commit_command(make_commit(
            &profile,
            "s1",
            Uuid::new_v4(),
            rev,
            "attempt.apply",
            json!({"rev": rev}),
            vec![payload],
            json!({"session_rev": rev + 1}),
        ))?;

        if rev == 4 {
            let cp = store.save_checkpoint(&profile)?;
            require(
                scenario,
                cp.schema_version == CHECKPOINT_SCHEMA_VERSION
                    && cp.profile_id == profile
                    && cp.checkpoint_event_seq == 5
                    && cp.projection.total_events == 5,
                "explicit save_checkpoint at seq 5 must record exact schema_version and projection",
            )?;
            require(
                scenario,
                store.load_checkpoint(&profile)? == Some(cp),
                "load_checkpoint must round-trip the saved checkpoint",
            )?;
        }
    }

    let cp = store.load_checkpoint(&profile)?.ok_or_else(|| {
        StoreError::CorruptLog(format!(
            "conformance failure [{scenario}]: expected persisted checkpoint"
        ))
    })?;
    let delta_events = store.read_events(&profile, cp.checkpoint_event_seq)?;
    require(
        scenario,
        delta_events.len() < DEFAULT_CHECKPOINT_CADENCE as usize,
        "bounded delta replay after K=64 checkpoint must read fewer than 64 trailing events",
    )?;

    let mut manual_fold = cp.projection.clone();
    for ev in &delta_events {
        manual_fold.apply_event(ev);
    }

    let via_checkpoint = store.load_projection(&profile)?;
    let from_scratch = store.rebuild_projection_from_scratch(&profile)?;
    require(
        scenario,
        via_checkpoint == from_scratch
            && via_checkpoint == manual_fold
            && via_checkpoint.total_events == 70
            && via_checkpoint.lp_evidence["lp:cp_a"].unaided_error == 1
            && via_checkpoint.lp_evidence["lp:cp_a"].unaided_correct == 64
            && via_checkpoint.lp_evidence["lp:cp_b"].abstain_unseen_alt == 1
            && via_checkpoint.lp_evidence["lp:cp_b"].assisted_or_hint == 1
            && via_checkpoint.sessions["s1"].prompts_completed == 1,
        "checkpoint + bounded delta replay must exactly equal full scratch replay",
    )?;

    // Soft reset must clear active sessions and LP evidence while matching scratch replay.
    store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        70,
        "profile.reset",
        json!({"reason": "conformance_reset"}),
        vec![LearnerEventPayload::ProfileReset {
            reason: "conformance_reset".to_owned(),
        }],
        json!({"reset": true}),
    ))?;
    let reset_proj = store.load_projection(&profile)?;
    let reset_scratch = store.rebuild_projection_from_scratch(&profile)?;
    require(
        scenario,
        reset_proj == reset_scratch
            && reset_proj.reset_count == 1
            && reset_proj.sessions.is_empty()
            && reset_proj.lp_evidence.is_empty()
            && reset_proj.last_event_seq == 71,
        "soft reset projection must clear sessions/evidence and match full scratch replay",
    )?;

    Ok(())
}

fn check_append_ordering_and_export<S: EventStore>(
    store: &S,
    run_id: Uuid,
) -> Result<(), StoreError> {
    let scenario = "append_ordering_and_export";
    let profile = format!("conform-{run_id}-order");

    let r1 = store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        0,
        "session.next",
        json!({"batch": 1}),
        vec![
            LearnerEventPayload::SessionStarted {
                session_id: "s1".to_owned(),
                content_edition: "conformance-v1".to_owned(),
            },
            LearnerEventPayload::PromptAssigned {
                session_id: "s1".to_owned(),
                prompt_id: "p_ord_1".to_owned(),
                target_lp_ids: vec!["lp:ord_1".to_owned()],
                is_symbolic_fixture: true,
            },
            LearnerEventPayload::HintIssued {
                session_id: "s1".to_owned(),
                prompt_id: "p_ord_1".to_owned(),
                hint_level: 1,
            },
        ],
        json!({"batch": 1}),
    ))?;
    let r2 = store.commit_command(make_commit(
        &profile,
        "s2",
        Uuid::new_v4(),
        0,
        "session.next",
        json!({"batch": 2}),
        vec![
            LearnerEventPayload::SessionStarted {
                session_id: "s2".to_owned(),
                content_edition: "conformance-v1".to_owned(),
            },
            LearnerEventPayload::PromptGivenUp {
                session_id: "s2".to_owned(),
                prompt_id: "p_ord_2".to_owned(),
                evidence: vec![LpEvidenceRecord {
                    lp_id: "lp:ord_2".to_owned(),
                    kind: EvidenceKind::Unobserved,
                }],
            },
        ],
        json!({"batch": 2}),
    ))?;
    let r3 = store.commit_command(make_commit(
        &profile,
        "s1",
        Uuid::new_v4(),
        1,
        "attempt.submit",
        json!({"batch": 3}),
        vec![LearnerEventPayload::AttemptSubmitted {
            session_id: "s1".to_owned(),
            prompt_id: "p_ord_1".to_owned(),
            completed: true,
            display_mask: "[done]".to_owned(),
            evidence: vec![LpEvidenceRecord {
                lp_id: "lp:ord_1".to_owned(),
                kind: EvidenceKind::AssistedOrHint,
            }],
        }],
        json!({"batch": 3}),
    ))?;

    require(
        scenario,
        r1.event_seqs == vec![1, 2, 3] && r2.event_seqs == vec![4, 5] && r3.event_seqs == vec![6],
        "multi-event commits across sessions must assign strictly contiguous profile event_seqs",
    )?;

    let all = store.read_events(&profile, 0)?;
    let seqs: Vec<u64> = all.iter().map(|e| e.seq).collect();
    require(
        scenario,
        seqs == vec![1, 2, 3, 4, 5, 6],
        "read_events(after_seq=0) must return strictly ascending contiguous event_seqs",
    )?;

    let tail = store.read_events(&profile, 3)?;
    require(
        scenario,
        tail.iter().map(|e| e.seq).collect::<Vec<_>>() == vec![4, 5, 6],
        "read_events(after_seq=3) must return strictly seqs > 3",
    )?;
    require(
        scenario,
        store.read_events(&profile, 6)?.is_empty() && store.read_events(&profile, 999)?.is_empty(),
        "read_events at or past head must return empty vec",
    )?;

    let export = store.export_profile(&profile)?;
    require(
        scenario,
        export.schema == "kotogram-profile-export/v1"
            && export.profile_id == profile
            && export.events == all
            && export.command_commits.len() == 3
            && export.projection == store.rebuild_projection_from_scratch(&profile)?,
        "export_profile must emit v1 schema with chronological events, commits, and matching projection",
    )?;

    Ok(())
}

fn check_concurrent_commit_races<S: EventStore>(store: &S, run_id: Uuid) -> Result<(), StoreError> {
    let scenario = "concurrent_commit_races";
    let profile = format!("conform-{run_id}-race");
    const WORKERS: usize = 4;

    // Concurrent retry race on the same request_id: exactly 1 Committed + (N-1) IdempotentReplay.
    let shared_req = Uuid::new_v4();
    let barrier1 = Barrier::new(WORKERS);
    let results1: Vec<Result<CommitStatus, StoreError>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..WORKERS)
            .map(|_| {
                let p = profile.as_str();
                let b = &barrier1;
                scope.spawn(move || {
                    b.wait();
                    store
                        .commit_command(make_commit(
                            p,
                            "s1",
                            shared_req,
                            0,
                            "session.next",
                            json!({"session_id": "s1"}),
                            vec![LearnerEventPayload::SessionStarted {
                                session_id: "s1".to_owned(),
                                content_edition: "conformance-v1".to_owned(),
                            }],
                            json!({"session_rev": 1}),
                        ))
                        .map(|o| o.status)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut committed = 0usize;
    let mut replayed = 0usize;
    for res in results1 {
        match res? {
            CommitStatus::Committed => committed += 1,
            CommitStatus::IdempotentReplay => replayed += 1,
        }
    }
    require(
        scenario,
        committed == 1 && replayed == WORKERS - 1,
        "concurrent same-request_id race must commit exactly once and replay all peers",
    )?;

    // Concurrent distinct request_ids at expected_session_rev=1: 1 Committed + (N-1) SessionRevConflict.
    let barrier2 = Barrier::new(WORKERS);
    let results2: Vec<Result<CommitStatus, StoreError>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..WORKERS)
            .map(|idx| {
                let p = profile.as_str();
                let b = &barrier2;
                scope.spawn(move || {
                    b.wait();
                    store
                        .commit_command(make_commit(
                            p,
                            "s1",
                            Uuid::new_v4(),
                            1,
                            "session.hint",
                            json!({"session_id": "s1", "worker": idx}),
                            vec![LearnerEventPayload::HintIssued {
                                session_id: "s1".to_owned(),
                                prompt_id: "p_race".to_owned(),
                                hint_level: 1,
                            }],
                            json!({"session_rev": 2}),
                        ))
                        .map(|o| o.status)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut wins = 0usize;
    let mut conflicts = 0usize;
    for res in results2 {
        match res {
            Ok(CommitStatus::Committed) => wins += 1,
            Err(StoreError::SessionRevConflict {
                expected: 1,
                actual: 2,
            }) => conflicts += 1,
            other => {
                return Err(StoreError::CorruptLog(format!(
                    "conformance failure [{scenario}]: unexpected session_rev race result: {other:?}"
                )));
            }
        }
    }
    require(
        scenario,
        wins == 1
            && conflicts == WORKERS - 1
            && store.read_events(&profile, 0)?.len() == 2
            && store.session_rev(&profile, "s1")? == 2,
        "concurrent session_rev race must allow exactly one winner and reject all peers with SessionRevConflict",
    )?;

    Ok(())
}

fn require(scenario: &str, condition: bool, message: &str) -> Result<(), StoreError> {
    if condition {
        Ok(())
    } else {
        Err(StoreError::CorruptLog(format!(
            "conformance failure [{scenario}]: {message}"
        )))
    }
}

#[allow(clippy::too_many_arguments)]
fn make_commit(
    profile_id: &str,
    session_id: &str,
    request_id: Uuid,
    expected_session_rev: u64,
    method: &str,
    params: Value,
    events: Vec<LearnerEventPayload>,
    response_json: Value,
) -> CommitInput {
    CommitInput {
        profile_id: profile_id.to_owned(),
        session_id: session_id.to_owned(),
        request_id,
        method: method.to_owned(),
        request_hash: request_fingerprint(method, &params),
        expected_session_rev,
        server_timestamp_ms: 1_700_000_000_000 + (expected_session_rev as i64) * 1_000,
        content_edition: "conformance-v1".to_owned(),
        events,
        response_json,
    }
}
