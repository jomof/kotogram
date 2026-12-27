//! Pure-Rust PostgreSQL 16+ [`EventStore`] implementation (`#![forbid(unsafe_code)]`)
//! with PgBouncer transaction-pooling discipline, per-transaction `FORCE ROW LEVEL
//! SECURITY` tenant scoping, bounded connection pooling, `K = 64` checkpointing,
//! and `R10-STR-18` per-profile DEK envelope encryption / crypto-shredding.
//!
//! Canonical specification: `docs/spec/postgres-scale-adapter.md`.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use uuid::Uuid;

use crate::error::StoreError;
use crate::model::{
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CommandCommitRecord, CommitInput, CommitOutcome,
    CommitStatus, LearnerEventPayload, ProfileExport, ProfileProjection, StoredEvent,
};
use crate::pg_wire::{
    PgConn, PgConnectOptions, PgEndpoint, PgParam, PgRow, PgTxStatus, PgWireError,
    constant_time_eq, csprng_bytes_16, csprng_bytes_32, format_pg_bigint_array, hmac_sha256,
    parse_pg_bigint_array,
};
use crate::postgres_contract::{
    PostgresAdapterConfig, TENANT_SETTING_NAME, validate_profile_id_for_sql,
};
use crate::trait_api::EventStore;

/// Magic header and format version for per-profile encrypted envelopes.
const ENVELOPE_MAGIC: &[u8; 4] = b"KGE1";

/// Envelope nonce length in bytes (128-bit unique CSPRNG nonce per record).
const ENVELOPE_NONCE_LEN: usize = 16;

/// Envelope authentication tag length in bytes (HMAC-SHA256).
const ENVELOPE_TAG_LEN: usize = 32;

/// Minimum valid envelope ciphertext length (header + nonce + MAC tag).
const ENVELOPE_OVERHEAD: usize = ENVELOPE_MAGIC.len() + ENVELOPE_NONCE_LEN + ENVELOPE_TAG_LEN;

/// Maximum automatic retries for transient PostgreSQL serialization (`40001`)
/// and deadlock (`40P01`) errors.
const MAX_TX_RETRIES: u32 = 6;

/// Credentials used to authenticate [`PostgresEventStore`] against PostgreSQL
/// or PgBouncer. Password values are always redacted in [`fmt::Debug`].
#[derive(Clone)]
pub struct PostgresCredentials {
    pub user: String,
    pub password: Option<String>,
}

impl PostgresCredentials {
    /// Construct credentials with username and optional password.
    #[must_use]
    pub fn new(user: impl Into<String>, password: Option<String>) -> Self {
        Self {
            user: user.into(),
            password,
        }
    }
}

impl fmt::Debug for PostgresCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostgresCredentials")
            .field("user", &self.user)
            .field("password", &self.password.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Per-profile 256-bit Data Encryption Key (DEK) for `R10-STR-18` crypto-shredding.
///
/// Key bytes are explicitly cleared on `Drop` and redacted in [`fmt::Debug`].
#[derive(Clone)]
pub struct ProfileDek([u8; 32]);

impl ProfileDek {
    /// Wrap a 256-bit key slice.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Generate a fresh random 256-bit DEK from OS CSPRNG entropy.
    #[must_use]
    pub fn generate() -> Self {
        Self(csprng_bytes_32(b"kg-profile-dek-v1"))
    }

    /// Borrow the raw 256-bit key material.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for ProfileDek {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ProfileDek(<redacted>)")
    }
}

impl Drop for ProfileDek {
    fn drop(&mut self) {
        self.0.fill(0);
        std::hint::black_box(&self.0);
    }
}

/// Server-side per-profile key management interface backing `profiles.kms_key_ref`
/// for `R10-STR-18` crypto-shredding.
pub trait KeyStore: Send + Sync {
    /// Look up the active DEK for `kms_key_ref`, returning `Ok(None)` when
    /// unknown or permanently shredded.
    fn get_dek(&self, kms_key_ref: &str) -> Result<Option<ProfileDek>, StoreError>;

    /// Provision and persist a fresh random 256-bit DEK for `profile_id`,
    /// returning `(kms_key_ref, dek)`.
    fn create_dek(&self, profile_id: &str) -> Result<(String, ProfileDek), StoreError>;

    /// Permanently destroy (zeroize and delete) the DEK for `kms_key_ref`.
    /// Returns `true` if a key existed and was destroyed.
    fn shred_dek(&self, kms_key_ref: &str) -> Result<bool, StoreError>;
}

/// Thread-safe in-memory [`KeyStore`] implementation suitable for local services
/// and integration tests (share an `Arc<InMemoryKeyStore>` across store reopens
/// to simulate an external KMS service surviving replica restarts).
#[derive(Default)]
pub struct InMemoryKeyStore {
    keys: Mutex<HashMap<String, ProfileDek>>,
}

impl InMemoryKeyStore {
    /// Create an empty key store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            keys: Mutex::new(HashMap::new()),
        }
    }

    /// Number of active unshredded DEKs currently stored.
    #[must_use]
    pub fn active_key_count(&self) -> usize {
        self.keys.lock().map(|m| m.len()).unwrap_or(0)
    }
}

impl KeyStore for InMemoryKeyStore {
    fn get_dek(&self, kms_key_ref: &str) -> Result<Option<ProfileDek>, StoreError> {
        let guard = self
            .keys
            .lock()
            .map_err(|_| StoreError::Database("key store mutex poisoned".to_owned()))?;
        Ok(guard.get(kms_key_ref).cloned())
    }

    fn create_dek(&self, profile_id: &str) -> Result<(String, ProfileDek), StoreError> {
        let dek = ProfileDek::generate();
        let key_ref = format!("local-kms:v1:{profile_id}:{}", Uuid::new_v4());
        let mut guard = self
            .keys
            .lock()
            .map_err(|_| StoreError::Database("key store mutex poisoned".to_owned()))?;
        guard.insert(key_ref.clone(), dek.clone());
        Ok((key_ref, dek))
    }

    fn shred_dek(&self, kms_key_ref: &str) -> Result<bool, StoreError> {
        let mut guard = self
            .keys
            .lock()
            .map_err(|_| StoreError::Database("key store mutex poisoned".to_owned()))?;
        // Removing drops ProfileDek immediately, zeroizing key bytes in memory.
        Ok(guard.remove(kms_key_ref).is_some())
    }
}

/// Build canonical AAD binding an encrypted event payload to `(profile_id, event_seq)`.
#[must_use]
pub fn event_envelope_aad(profile_id: &str, event_seq: u64) -> Vec<u8> {
    format!("event\0{profile_id}\0{event_seq}").into_bytes()
}

/// Build canonical AAD binding an encrypted checkpoint projection to
/// `(profile_id, checkpoint_event_seq)`.
#[must_use]
pub fn checkpoint_envelope_aad(profile_id: &str, checkpoint_event_seq: u64) -> Vec<u8> {
    format!("checkpoint\0{profile_id}\0{checkpoint_event_seq}").into_bytes()
}

/// Encrypt `plaintext` with a per-profile 256-bit DEK using pure-Rust
/// Encrypt-then-MAC (HMAC-SHA256-CTR stream cipher + HMAC-SHA256 authentication
/// tag with length-prefixed AAD and unique 128-bit CSPRNG nonce).
#[must_use]
pub fn envelope_encrypt(dek: &ProfileDek, aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    let nonce = csprng_bytes_16(b"kg-envelope-nonce-v1");
    let (k_enc, k_mac) = derive_envelope_subkeys(dek, &nonce);

    let mut ciphertext = plaintext.to_vec();
    apply_hmac_ctr_keystream(&k_enc, &mut ciphertext);
    let tag = compute_envelope_tag(&k_mac, &nonce, aad, &ciphertext);

    let mut out = Vec::with_capacity(ENVELOPE_OVERHEAD + ciphertext.len());
    out.extend_from_slice(ENVELOPE_MAGIC);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ciphertext);
    out.extend_from_slice(&tag);
    clear_bytes(&mut [k_enc, k_mac]);
    out
}

/// Authenticate and decrypt an envelope produced by [`envelope_encrypt`].
///
/// Fails closed if the magic header is unrecognized, the ciphertext is
/// truncated, the AAD does not match, or the constant-time HMAC-SHA256 tag
/// check fails.
pub fn envelope_decrypt(
    dek: &ProfileDek,
    aad: &[u8],
    envelope: &[u8],
) -> Result<Vec<u8>, StoreError> {
    if envelope.len() < ENVELOPE_OVERHEAD {
        return Err(StoreError::CorruptLog(
            "encrypted envelope is shorter than minimum header + tag size".to_owned(),
        ));
    }
    if &envelope[..ENVELOPE_MAGIC.len()] != ENVELOPE_MAGIC {
        return Err(StoreError::CorruptLog(
            "encrypted envelope has unrecognized format magic".to_owned(),
        ));
    }
    let nonce_start = ENVELOPE_MAGIC.len();
    let ct_start = nonce_start + ENVELOPE_NONCE_LEN;
    let tag_start = envelope.len() - ENVELOPE_TAG_LEN;

    let mut nonce = [0u8; ENVELOPE_NONCE_LEN];
    nonce.copy_from_slice(&envelope[nonce_start..ct_start]);
    let ciphertext = &envelope[ct_start..tag_start];
    let tag = &envelope[tag_start..];

    let (k_enc, k_mac) = derive_envelope_subkeys(dek, &nonce);
    let expected_tag = compute_envelope_tag(&k_mac, &nonce, aad, ciphertext);
    if !constant_time_eq(tag, &expected_tag) {
        clear_bytes(&mut [k_enc, k_mac]);
        return Err(StoreError::CorruptLog(
            "encrypted envelope authentication tag verification failed".to_owned(),
        ));
    }

    let mut plaintext = ciphertext.to_vec();
    apply_hmac_ctr_keystream(&k_enc, &mut plaintext);
    clear_bytes(&mut [k_enc, k_mac]);
    Ok(plaintext)
}

fn derive_envelope_subkeys(
    dek: &ProfileDek,
    nonce: &[u8; ENVELOPE_NONCE_LEN],
) -> ([u8; 32], [u8; 32]) {
    let mut enc_info = Vec::with_capacity(14 + ENVELOPE_NONCE_LEN);
    enc_info.extend_from_slice(b"kg-env-v1-enc\0");
    enc_info.extend_from_slice(nonce);

    let mut mac_info = Vec::with_capacity(14 + ENVELOPE_NONCE_LEN);
    mac_info.extend_from_slice(b"kg-env-v1-mac\0");
    mac_info.extend_from_slice(nonce);

    (
        hmac_sha256(dek.as_bytes(), &enc_info),
        hmac_sha256(dek.as_bytes(), &mac_info),
    )
}

fn apply_hmac_ctr_keystream(k_enc: &[u8; 32], data: &mut [u8]) {
    for (block_idx, chunk) in data.chunks_mut(32).enumerate() {
        let counter = (block_idx as u64).to_be_bytes();
        let keystream = hmac_sha256(k_enc, &counter);
        for (byte, mask) in chunk.iter_mut().zip(keystream.iter()) {
            *byte ^= *mask;
        }
    }
}

fn compute_envelope_tag(
    k_mac: &[u8; 32],
    nonce: &[u8; ENVELOPE_NONCE_LEN],
    aad: &[u8],
    ciphertext: &[u8],
) -> [u8; 32] {
    let mut mac_input = Vec::with_capacity(
        ENVELOPE_MAGIC.len() + ENVELOPE_NONCE_LEN + 8 + aad.len() + 8 + ciphertext.len(),
    );
    mac_input.extend_from_slice(ENVELOPE_MAGIC);
    mac_input.extend_from_slice(nonce);
    mac_input.extend_from_slice(&(aad.len() as u64).to_be_bytes());
    mac_input.extend_from_slice(aad);
    mac_input.extend_from_slice(&(ciphertext.len() as u64).to_be_bytes());
    mac_input.extend_from_slice(ciphertext);
    hmac_sha256(k_mac, &mac_input)
}

fn clear_bytes(blocks: &mut [[u8; 32]]) {
    for block in blocks.iter_mut() {
        block.fill(0);
    }
    std::hint::black_box(blocks);
}

enum EncryptionMode {
    Envelope(Arc<dyn KeyStore>),
    Plaintext,
}

// ============================================================================
// Bounded Thread-Safe Connection Pool
// ============================================================================

struct PoolState {
    idle: Vec<PgConn>,
    checked_out: usize,
}

struct PgPool {
    connect_opts: PgConnectOptions,
    max_connections: usize,
    wait_timeout: Duration,
    state: Mutex<PoolState>,
    available: Condvar,
}

struct PooledConn {
    pool: Arc<PgPool>,
    conn: Option<PgConn>,
    from_idle: bool,
}

impl PooledConn {
    fn conn_mut(&mut self) -> &mut PgConn {
        self.conn.as_mut().expect("pooled connection present")
    }

    fn replace_with_fresh(&mut self) -> Result<(), StoreError> {
        if let Some(mut old) = self.conn.take() {
            old.terminate();
        }
        let fresh = PgConn::connect(&self.pool.connect_opts)?;
        self.conn = Some(fresh);
        self.from_idle = false;
        Ok(())
    }
}

impl Drop for PooledConn {
    fn drop(&mut self) {
        let mut conn = self.conn.take();
        if let Some(ref mut c) = conn
            && !c.is_broken()
            && c.tx_status() != PgTxStatus::Idle
        {
            let _ = c.simple_query("ROLLBACK");
        }

        if let Ok(mut guard) = self.pool.state.lock() {
            guard.checked_out = guard.checked_out.saturating_sub(1);
            if let Some(c) = conn
                && c.is_idle_and_healthy()
                && guard.idle.len() < self.pool.max_connections
            {
                guard.idle.push(c);
            }
            self.pool.available.notify_one();
        }
    }
}

impl PgPool {
    fn new(
        connect_opts: PgConnectOptions,
        min_connections: usize,
        max_connections: usize,
        wait_timeout: Duration,
    ) -> Result<Arc<Self>, StoreError> {
        let mut initial = Vec::with_capacity(min_connections);
        for _ in 0..min_connections {
            initial.push(PgConn::connect(&connect_opts)?);
        }
        Ok(Arc::new(Self {
            connect_opts,
            max_connections,
            wait_timeout,
            state: Mutex::new(PoolState {
                idle: initial,
                checked_out: 0,
            }),
            available: Condvar::new(),
        }))
    }

    fn checkout(self: &Arc<Self>) -> Result<PooledConn, StoreError> {
        let deadline = Instant::now() + self.wait_timeout;
        let maybe_conn = self.acquire_slot(deadline)?;

        match maybe_conn {
            Some(conn) => Ok(PooledConn {
                pool: Arc::clone(self),
                conn: Some(conn),
                from_idle: true,
            }),
            None => match PgConn::connect(&self.connect_opts) {
                Ok(conn) => Ok(PooledConn {
                    pool: Arc::clone(self),
                    conn: Some(conn),
                    from_idle: false,
                }),
                Err(err) => {
                    if let Ok(mut guard) = self.state.lock() {
                        guard.checked_out = guard.checked_out.saturating_sub(1);
                        self.available.notify_one();
                    }
                    Err(err.into())
                }
            },
        }
    }

    fn acquire_slot(&self, deadline: Instant) -> Result<Option<PgConn>, StoreError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StoreError::Database("postgres pool mutex poisoned".to_owned()))?;
        loop {
            while let Some(conn) = guard.idle.pop() {
                if conn.is_idle_and_healthy() {
                    guard.checked_out += 1;
                    return Ok(Some(conn));
                }
            }
            if guard.checked_out < self.max_connections {
                guard.checked_out += 1;
                return Ok(None);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(StoreError::Database(format!(
                    "timed out waiting for postgres pool slot (max_connections={})",
                    self.max_connections
                )));
            }
            let (next_guard, wait_res) = self
                .available
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .map_err(|_| StoreError::Database("postgres pool condvar poisoned".to_owned()))?;
            guard = next_guard;
            if wait_res.timed_out()
                && guard.idle.is_empty()
                && guard.checked_out >= self.max_connections
            {
                return Err(StoreError::Database(format!(
                    "timed out waiting for postgres pool slot (max_connections={})",
                    self.max_connections
                )));
            }
        }
    }
}

// ============================================================================
// PostgresEventStore
// ============================================================================

#[derive(Clone, Copy)]
enum TxIsolation {
    ReadCommitted,
    RepeatableReadReadOnly,
}

enum TxFailure {
    Retryable(PgWireError),
    Fatal(StoreError),
}

impl From<StoreError> for TxFailure {
    fn from(err: StoreError) -> Self {
        Self::Fatal(err)
    }
}

impl From<PgWireError> for TxFailure {
    fn from(err: PgWireError) -> Self {
        match &err {
            PgWireError::Server(srv) if srv.is_retryable_tx_error() => Self::Retryable(err),
            _ => Self::Fatal(err.into()),
        }
    }
}

/// Production pure-Rust PostgreSQL 16+ implementation of [`EventStore`].
pub struct PostgresEventStore {
    config: PostgresAdapterConfig,
    pool: Arc<PgPool>,
    encryption: EncryptionMode,
}

impl PostgresEventStore {
    /// Connect to PostgreSQL / PgBouncer with per-profile DEK envelope
    /// encryption (`R10-STR-18`) enabled.
    ///
    /// Fails closed if [`PostgresAdapterConfig::validate`] fails or if `tls_mode`
    /// requires TLS transport not provided by the loopback wire client.
    pub fn connect(
        config: PostgresAdapterConfig,
        credentials: PostgresCredentials,
        key_store: Arc<dyn KeyStore>,
    ) -> Result<Self, StoreError> {
        Self::connect_with_mode(config, credentials, EncryptionMode::Envelope(key_store))
    }

    /// Connect to PostgreSQL / PgBouncer in JSONB plaintext mode (storing
    /// `payload_json` / `projection_json` without per-profile envelope encryption).
    pub fn connect_plaintext(
        config: PostgresAdapterConfig,
        credentials: PostgresCredentials,
    ) -> Result<Self, StoreError> {
        Self::connect_with_mode(config, credentials, EncryptionMode::Plaintext)
    }

    fn connect_with_mode(
        config: PostgresAdapterConfig,
        credentials: PostgresCredentials,
        encryption: EncryptionMode,
    ) -> Result<Self, StoreError> {
        config.validate()?;
        if credentials.user.trim().is_empty() {
            return Err(StoreError::InvalidArgument(
                "postgres user must not be empty".to_owned(),
            ));
        }

        let connect_timeout = Duration::from_millis(config.connect_timeout_ms);
        let io_timeout = Duration::from_millis(config.statement_timeout_ms.saturating_add(5_000));
        let connect_opts = PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: config.host.clone(),
                port: config.port,
            },
            user: credentials.user,
            password: credentials.password,
            database: config.database.clone(),
            application_name: config.application_name.clone(),
            tls_mode: config.tls_mode,
            connect_timeout,
            io_timeout,
        };

        let pool = PgPool::new(
            connect_opts,
            config.min_pool_connections as usize,
            config.max_pool_connections as usize,
            connect_timeout,
        )?;

        Ok(Self {
            config,
            pool,
            encryption,
        })
    }

    /// Inspect the validated runtime configuration bound to this store.
    #[must_use]
    pub const fn config(&self) -> &PostgresAdapterConfig {
        &self.config
    }

    /// Execute `f` inside a PostgreSQL transaction bound to `profile_id` via
    /// transaction-local `set_config('app.current_profile_id', $1, true)`
    /// (PgBouncer transaction-pooling safe).
    fn with_tenant_tx<T, F>(
        &self,
        profile_id: &str,
        isolation: TxIsolation,
        mut f: F,
    ) -> Result<T, StoreError>
    where
        F: FnMut(&mut PgConn) -> Result<T, TxFailure>,
    {
        validate_profile_id_for_sql(profile_id)?;
        let mut guard = self.pool.checkout()?;
        let begin_sql = match isolation {
            TxIsolation::ReadCommitted => "BEGIN",
            TxIsolation::RepeatableReadReadOnly => {
                "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY"
            }
        };
        let scope_sql = format!(
            "SELECT set_config('{TENANT_SETTING_NAME}', $1, true), \
             set_config('statement_timeout', $2, true), \
             set_config('lock_timeout', $3, true)"
        );
        let stmt_timeout_arg = format!("{}ms", self.config.statement_timeout_ms);
        let lock_timeout_arg = format!("{}ms", self.config.lock_timeout_ms);

        for attempt in 0..=MAX_TX_RETRIES {
            if let Err(err) = guard.conn_mut().simple_query(begin_sql) {
                if guard.from_idle && matches!(err, PgWireError::Io(_)) {
                    guard.replace_with_fresh()?;
                    guard.conn_mut().simple_query(begin_sql)?;
                } else {
                    return Err(err.into());
                }
            }
            guard.from_idle = false;

            if let Err(err) = guard.conn_mut().query_params(
                &scope_sql,
                &[
                    PgParam::Text(profile_id.to_owned()),
                    PgParam::Text(stmt_timeout_arg.clone()),
                    PgParam::Text(lock_timeout_arg.clone()),
                ],
            ) {
                rollback_best_effort(guard.conn_mut());
                return Err(err.into());
            }

            match f(guard.conn_mut()) {
                Ok(value) => match guard.conn_mut().simple_query("COMMIT") {
                    Ok(_) => return Ok(value),
                    Err(PgWireError::Server(srv))
                        if srv.is_retryable_tx_error() && attempt < MAX_TX_RETRIES =>
                    {
                        rollback_best_effort(guard.conn_mut());
                        backoff_retry(attempt);
                    }
                    Err(err) => {
                        rollback_best_effort(guard.conn_mut());
                        return Err(err.into());
                    }
                },
                Err(TxFailure::Retryable(err)) => {
                    rollback_best_effort(guard.conn_mut());
                    if attempt < MAX_TX_RETRIES {
                        backoff_retry(attempt);
                        continue;
                    }
                    return Err(err.into());
                }
                Err(TxFailure::Fatal(err)) => {
                    rollback_best_effort(guard.conn_mut());
                    return Err(err);
                }
            }
        }

        Err(StoreError::Transaction(
            "exhausted postgres transaction retry budget".to_owned(),
        ))
    }

    fn resolve_active_dek(&self, kms_key_ref: &str) -> Result<ProfileDek, StoreError> {
        match &self.encryption {
            EncryptionMode::Envelope(ks) => ks.get_dek(kms_key_ref)?.ok_or_else(|| {
                StoreError::CorruptLog(format!(
                    "DEK for kms_key_ref '{kms_key_ref}' is missing or crypto-shredded"
                ))
            }),
            EncryptionMode::Plaintext => Err(StoreError::CorruptLog(format!(
                "encountered encrypted payload (kms_key_ref='{kms_key_ref}') on plaintext store without KeyStore"
            ))),
        }
    }

    fn fetch_profile_row(
        conn: &mut PgConn,
        profile_id: &str,
        for_update: bool,
    ) -> Result<Option<(String, String)>, TxFailure> {
        let sql = if for_update {
            "SELECT status, kms_key_ref FROM profiles WHERE profile_id = $1 FOR UPDATE"
        } else {
            "SELECT status, kms_key_ref FROM profiles WHERE profile_id = $1"
        };
        let res = conn.query_params(sql, &[PgParam::Text(profile_id.to_owned())])?;
        if let Some(row) = res.rows.first() {
            let status = row.text(0)?.to_owned();
            let key_ref = row.text(1)?.to_owned();
            Ok(Some((status, key_ref)))
        } else {
            Ok(None)
        }
    }

    fn decode_event_row(
        &self,
        profile_id: &str,
        row: &PgRow,
        kms_key_ref: Option<&str>,
        cached_dek: &mut Option<ProfileDek>,
    ) -> Result<StoredEvent, StoreError> {
        let seq = row.u64(0)?;
        let session_id = row.text(1)?.to_owned();
        let session_rev = row.u64(2)?;
        let req_str = row.text(3)?;
        let request_id = Uuid::parse_str(req_str).map_err(|e| {
            StoreError::CorruptLog(format!("invalid request_id UUID '{req_str}': {e}"))
        })?;
        let server_timestamp_ms = row.i64(4)?;
        let content_edition = row.text(5)?.to_owned();

        let payload_enc = row.opt_bytea(6)?;
        let payload_json = row.opt_text(7)?;

        let payload: LearnerEventPayload = match (payload_enc, payload_json) {
            (Some(enc_bytes), None) => {
                if cached_dek.is_none() {
                    let key_ref = kms_key_ref.ok_or_else(|| {
                        StoreError::CorruptLog(format!(
                            "encrypted event {seq} for profile '{profile_id}' has no profile kms_key_ref"
                        ))
                    })?;
                    *cached_dek = Some(self.resolve_active_dek(key_ref)?);
                }
                let dek = cached_dek.as_ref().expect("DEK populated");
                let aad = event_envelope_aad(profile_id, seq);
                let plaintext = envelope_decrypt(dek, &aad, &enc_bytes)?;
                serde_json::from_slice(&plaintext)?
            }
            (None, Some(json_str)) => serde_json::from_str(json_str)?,
            _ => {
                return Err(StoreError::CorruptLog(format!(
                    "event {seq} for profile '{profile_id}' violated payload_enc XOR payload_json invariant"
                )));
            }
        };

        Ok(StoredEvent {
            seq,
            profile_id: profile_id.to_owned(),
            session_id,
            session_rev,
            request_id,
            server_timestamp_ms,
            content_edition,
            payload,
        })
    }

    fn decode_checkpoint_row(
        &self,
        profile_id: &str,
        row: &PgRow,
        kms_key_ref: Option<&str>,
        cached_dek: &mut Option<ProfileDek>,
    ) -> Result<Checkpoint, StoreError> {
        let schema_version = row.u32(0)?;
        let checkpoint_event_seq = row.u64(1)?;
        let projection_enc = row.opt_bytea(2)?;
        let projection_json = row.opt_text(3)?;

        let projection: ProfileProjection = match (projection_enc, projection_json) {
            (Some(enc_bytes), None) => {
                if cached_dek.is_none() {
                    let key_ref = kms_key_ref.ok_or_else(|| {
                        StoreError::CorruptLog(format!(
                            "encrypted checkpoint for profile '{profile_id}' has no profile kms_key_ref"
                        ))
                    })?;
                    *cached_dek = Some(self.resolve_active_dek(key_ref)?);
                }
                let dek = cached_dek.as_ref().expect("DEK populated");
                let aad = checkpoint_envelope_aad(profile_id, checkpoint_event_seq);
                let plaintext = envelope_decrypt(dek, &aad, &enc_bytes)?;
                serde_json::from_slice(&plaintext)?
            }
            (None, Some(json_str)) => serde_json::from_str(json_str)?,
            _ => {
                return Err(StoreError::CorruptLog(format!(
                    "checkpoint for profile '{profile_id}' violated projection_enc XOR projection_json invariant"
                )));
            }
        };

        Ok(Checkpoint {
            schema_version,
            profile_id: profile_id.to_owned(),
            checkpoint_event_seq,
            projection,
        })
    }

    fn load_checkpoint_in_tx(
        &self,
        conn: &mut PgConn,
        profile_id: &str,
        kms_key_ref: Option<&str>,
        cached_dek: &mut Option<ProfileDek>,
    ) -> Result<Option<Checkpoint>, TxFailure> {
        let res = conn.query_params(
            "SELECT schema_version, checkpoint_event_seq, projection_enc, projection_json \
             FROM profile_checkpoints WHERE profile_id = $1",
            &[PgParam::Text(profile_id.to_owned())],
        )?;
        match res.rows.first() {
            Some(row) => Ok(Some(self.decode_checkpoint_row(
                profile_id,
                row,
                kms_key_ref,
                cached_dek,
            )?)),
            None => Ok(None),
        }
    }

    fn read_events_range_in_tx(
        &self,
        conn: &mut PgConn,
        profile_id: &str,
        after_seq: u64,
        max_seq: Option<u64>,
        kms_key_ref: Option<&str>,
        cached_dek: &mut Option<ProfileDek>,
    ) -> Result<Vec<StoredEvent>, TxFailure> {
        let Ok(after_i64) = i64::try_from(after_seq) else {
            return Ok(Vec::new());
        };
        let res = match max_seq {
            Some(upper) => {
                let upper_i64 = i64::try_from(upper).map_err(|_| {
                    StoreError::InvalidArgument(format!(
                        "max_seq {upper} exceeds PostgreSQL BIGINT"
                    ))
                })?;
                conn.query_params(
                    "SELECT event_seq, session_id, session_rev, request_id, \
                     server_timestamp_ms, content_edition, payload_enc, payload_json \
                     FROM learner_events \
                     WHERE profile_id = $1 AND event_seq > $2 AND event_seq <= $3 \
                     ORDER BY event_seq ASC",
                    &[
                        PgParam::Text(profile_id.to_owned()),
                        PgParam::Int8(after_i64),
                        PgParam::Int8(upper_i64),
                    ],
                )?
            }
            None => conn.query_params(
                "SELECT event_seq, session_id, session_rev, request_id, \
                 server_timestamp_ms, content_edition, payload_enc, payload_json \
                 FROM learner_events \
                 WHERE profile_id = $1 AND event_seq > $2 \
                 ORDER BY event_seq ASC",
                &[
                    PgParam::Text(profile_id.to_owned()),
                    PgParam::Int8(after_i64),
                ],
            )?,
        };

        let mut events = Vec::with_capacity(res.rows.len());
        for row in &res.rows {
            events.push(self.decode_event_row(profile_id, row, kms_key_ref, cached_dek)?);
        }
        Ok(events)
    }

    fn upsert_checkpoint_in_tx(
        &self,
        conn: &mut PgConn,
        checkpoint: &Checkpoint,
        dek: Option<&ProfileDek>,
    ) -> Result<(), TxFailure> {
        let schema_ver = i64::from(checkpoint.schema_version);
        let cp_seq = i64::try_from(checkpoint.checkpoint_event_seq).map_err(|_| {
            StoreError::InvalidArgument("checkpoint_event_seq exceeds PostgreSQL BIGINT".to_owned())
        })?;
        let proj_bytes = serde_json::to_vec(&checkpoint.projection).map_err(StoreError::from)?;

        match (&self.encryption, dek) {
            (EncryptionMode::Envelope(_), Some(active_dek)) => {
                let aad = checkpoint_envelope_aad(
                    &checkpoint.profile_id,
                    checkpoint.checkpoint_event_seq,
                );
                let enc = envelope_encrypt(active_dek, &aad, &proj_bytes);
                conn.query_params(
                    "INSERT INTO profile_checkpoints ( \
                        profile_id, schema_version, checkpoint_event_seq, \
                        projection_enc, projection_json, updated_at \
                     ) VALUES ($1, $2, $3, $4, NULL, now()) \
                     ON CONFLICT (profile_id) DO UPDATE SET \
                        schema_version = EXCLUDED.schema_version, \
                        checkpoint_event_seq = EXCLUDED.checkpoint_event_seq, \
                        projection_enc = EXCLUDED.projection_enc, \
                        projection_json = NULL, \
                        updated_at = now()",
                    &[
                        PgParam::Text(checkpoint.profile_id.clone()),
                        PgParam::Int8(schema_ver),
                        PgParam::Int8(cp_seq),
                        PgParam::Bytea(enc),
                    ],
                )?;
            }
            (EncryptionMode::Envelope(_), None) => {
                return Err(TxFailure::Fatal(StoreError::CorruptLog(format!(
                    "missing active DEK when persisting encrypted checkpoint for '{}'",
                    checkpoint.profile_id
                ))));
            }
            (EncryptionMode::Plaintext, _) => {
                let json_str = String::from_utf8(proj_bytes).map_err(|e| {
                    StoreError::CorruptLog(format!("non-UTF8 serialized projection: {e}"))
                })?;
                conn.query_params(
                    "INSERT INTO profile_checkpoints ( \
                        profile_id, schema_version, checkpoint_event_seq, \
                        projection_enc, projection_json, updated_at \
                     ) VALUES ($1, $2, $3, NULL, $4::jsonb, now()) \
                     ON CONFLICT (profile_id) DO UPDATE SET \
                        schema_version = EXCLUDED.schema_version, \
                        checkpoint_event_seq = EXCLUDED.checkpoint_event_seq, \
                        projection_enc = NULL, \
                        projection_json = EXCLUDED.projection_json, \
                        updated_at = now()",
                    &[
                        PgParam::Text(checkpoint.profile_id.clone()),
                        PgParam::Int8(schema_ver),
                        PgParam::Int8(cp_seq),
                        PgParam::Text(json_str),
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn ensure_profile_and_dek_in_tx(
        &self,
        conn: &mut PgConn,
        profile_id: &str,
        existing_profile: Option<(String, String)>,
        orphan_key_ref: &mut Option<String>,
    ) -> Result<(String, Option<ProfileDek>), TxFailure> {
        if let Some((status, kms_key_ref)) = existing_profile {
            if status != "active" {
                return Err(TxFailure::Fatal(StoreError::InvalidArgument(format!(
                    "profile '{profile_id}' is not active (status='{status}')"
                ))));
            }
            let dek = match &self.encryption {
                EncryptionMode::Envelope(_) => Some(self.resolve_active_dek(&kms_key_ref)?),
                EncryptionMode::Plaintext => None,
            };
            return Ok((kms_key_ref, dek));
        }

        let (kms_key_ref, dek) = match &self.encryption {
            EncryptionMode::Envelope(ks) => {
                let (kref, dek) = ks.create_dek(profile_id)?;
                *orphan_key_ref = Some(kref.clone());
                (kref, Some(dek))
            }
            EncryptionMode::Plaintext => ("plaintext:none".to_owned(), None),
        };

        conn.query_params(
            "INSERT INTO profiles (profile_id, status, kms_key_ref) VALUES ($1, 'active', $2)",
            &[
                PgParam::Text(profile_id.to_owned()),
                PgParam::Text(kms_key_ref.clone()),
            ],
        )?;
        Ok((kms_key_ref, dek))
    }
}

impl EventStore for PostgresEventStore {
    fn lookup_idempotency(
        &self,
        profile_id: &str,
        request_id: Uuid,
        method: &str,
        request_hash: &str,
    ) -> Result<Option<CommitOutcome>, StoreError> {
        self.with_tenant_tx(profile_id, TxIsolation::ReadCommitted, |conn| {
            let res = conn.query_params(
                "SELECT method, request_hash, new_session_rev, event_seqs, response_json \
                 FROM command_commits \
                 WHERE profile_id = $1 AND request_id = $2::uuid",
                &[
                    PgParam::Text(profile_id.to_owned()),
                    PgParam::Text(request_id.to_string()),
                ],
            )?;
            let Some(row) = res.rows.first() else {
                return Ok(None);
            };
            let existing_method = row.text(0)?;
            let existing_hash = row.text(1)?;
            if existing_method != method || existing_hash != request_hash {
                return Err(TxFailure::Fatal(StoreError::IdempotencyPayloadMismatch {
                    request_id,
                }));
            }
            let session_rev = row.u64(2)?;
            let event_seqs = parse_pg_bigint_array(row.text(3)?)?;
            let response_json: serde_json::Value =
                serde_json::from_str(row.text(4)?).map_err(StoreError::from)?;
            Ok(Some(CommitOutcome {
                status: CommitStatus::IdempotentReplay,
                session_rev,
                event_seqs,
                response_json,
            }))
        })
    }

    fn commit_command(&self, input: CommitInput) -> Result<CommitOutcome, StoreError> {
        validate_profile_id_for_sql(&input.profile_id)?;
        validate_non_blank("session_id", &input.session_id)?;
        validate_non_blank("method", &input.method)?;
        if input.events.is_empty() {
            return Err(StoreError::InvalidArgument(
                "commit_command requires at least one domain event".to_owned(),
            ));
        }

        let mut orphan_key_ref: Option<String> = None;
        let result = self.with_tenant_tx(&input.profile_id, TxIsolation::ReadCommitted, |conn| {
            // Discard any orphan DEK created by a previous retried attempt.
            if let Some(prev_orphan) = orphan_key_ref.take()
                && let EncryptionMode::Envelope(ks) = &self.encryption
            {
                let _ = ks.shred_dek(&prev_orphan);
            }

            // Serialize same-profile sequence allocation and contention cleanly via
            // transaction-scoped advisory lock (PgBouncer transaction-mode safe).
            conn.query_params(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                &[PgParam::Text(input.profile_id.clone())],
            )?;

            // Fetch profile state, idempotency receipt, session head, and current
            // max event_seq in a single round trip while holding the per-profile
            // advisory lock. Each predicate binds `profile_id = $1` directly so
            // PostgreSQL prunes hash-partitioned tables to a single partition.
            let req_id_str = input.request_id.to_string();
            let pre_res = conn.query_params(
                "SELECT \
                    p.status, \
                    p.kms_key_ref, \
                    cc.method, \
                    cc.request_hash, \
                    cc.new_session_rev, \
                    cc.event_seqs, \
                    cc.response_json, \
                    sh.session_rev, \
                    (SELECT COALESCE(MAX(le.event_seq), 0) \
                     FROM learner_events le \
                     WHERE le.profile_id = $1) \
                 FROM (SELECT 1) AS _one \
                 LEFT JOIN profiles p ON p.profile_id = $1 \
                 LEFT JOIN command_commits cc \
                   ON cc.profile_id = $1 AND cc.request_id = $2::uuid \
                 LEFT JOIN session_heads sh \
                   ON sh.profile_id = $1 AND sh.session_id = $3",
                &[
                    PgParam::Text(input.profile_id.clone()),
                    PgParam::Text(req_id_str.clone()),
                    PgParam::Text(input.session_id.clone()),
                ],
            )?;
            let pre_row = pre_res.rows.first().ok_or_else(|| {
                StoreError::CorruptLog("pre-commit metadata query returned no row".to_owned())
            })?;

            let existing_profile = match (pre_row.opt_text(0)?, pre_row.opt_text(1)?) {
                (Some(status), Some(key_ref)) => Some((status.to_owned(), key_ref.to_owned())),
                (None, None) => None,
                _ => {
                    return Err(TxFailure::Fatal(StoreError::CorruptLog(format!(
                        "profile '{}' has incomplete status/kms_key_ref columns",
                        input.profile_id
                    ))));
                }
            };
            if let Some((ref status, _)) = existing_profile
                && status != "active"
            {
                return Err(TxFailure::Fatal(StoreError::InvalidArgument(format!(
                    "profile '{}' is not active (status='{status}')",
                    input.profile_id
                ))));
            }

            // Check request_id idempotency strictly BEFORE session_rev conflict.
            if let Some(existing_method) = pre_row.opt_text(2)? {
                let existing_hash = pre_row.text(3)?;
                if existing_method != input.method || existing_hash != input.request_hash {
                    return Err(TxFailure::Fatal(StoreError::IdempotencyPayloadMismatch {
                        request_id: input.request_id,
                    }));
                }
                let session_rev = pre_row.u64(4)?;
                let event_seqs = parse_pg_bigint_array(pre_row.text(5)?)?;
                let response_json: serde_json::Value =
                    serde_json::from_str(pre_row.text(6)?).map_err(StoreError::from)?;
                return Ok(CommitOutcome {
                    status: CommitStatus::IdempotentReplay,
                    session_rev,
                    event_seqs,
                    response_json,
                });
            }

            // Validate session_heads optimistic concurrency precondition.
            let current_rev = match pre_row.opt_text(7)? {
                Some(_) => pre_row.u64(7)?,
                None => 0,
            };
            if current_rev != input.expected_session_rev {
                return Err(TxFailure::Fatal(StoreError::SessionRevConflict {
                    expected: input.expected_session_rev,
                    actual: current_rev,
                }));
            }

            let last_event_seq = pre_row.u64(8)?;

            // Provision or fetch profile row and active DEK.
            let (kms_key_ref, active_dek) = self.ensure_profile_and_dek_in_tx(
                conn,
                &input.profile_id,
                existing_profile,
                &mut orphan_key_ref,
            )?;

            let new_session_rev = current_rev + 1;
            let new_rev_i64 = i64::try_from(new_session_rev).map_err(|_| {
                StoreError::InvalidArgument("session_rev exceeds PostgreSQL BIGINT".to_owned())
            })?;
            let prev_rev_i64 = i64::try_from(current_rev).map_err(|_| {
                StoreError::InvalidArgument("prev_session_rev exceeds PostgreSQL BIGINT".to_owned())
            })?;

            let response_json_str =
                serde_json::to_string(&input.response_json).map_err(StoreError::from)?;

            let mut assigned_seqs = Vec::with_capacity(input.events.len());
            let mut stored_batch = Vec::with_capacity(input.events.len());
            let mut next_seq = last_event_seq;

            if input.events.len() == 1 {
                // Single-event fast path: execute learner_events, session_heads,
                // and command_commits writes atomically in one writable CTE round trip.
                next_seq += 1;
                let seq_i64 = i64::try_from(next_seq).map_err(|_| {
                    StoreError::InvalidArgument("event_seq exceeds PostgreSQL BIGINT".to_owned())
                })?;
                let payload = &input.events[0];
                let payload_bytes = serde_json::to_vec(payload).map_err(StoreError::from)?;

                match (&self.encryption, &active_dek) {
                    (EncryptionMode::Envelope(_), Some(dek)) => {
                        let aad = event_envelope_aad(&input.profile_id, next_seq);
                        let enc = envelope_encrypt(dek, &aad, &payload_bytes);
                        conn.query_params(
                            "WITH ins_ev AS ( \
                                INSERT INTO learner_events ( \
                                    profile_id, event_seq, session_id, session_rev, \
                                    request_id, server_timestamp_ms, content_edition, \
                                    payload_enc, payload_json \
                                ) VALUES ($1, $2, $3, $4, $5::uuid, $6, $7, $8, NULL) \
                             ), ins_head AS ( \
                                INSERT INTO session_heads ( \
                                    profile_id, session_id, session_rev, last_event_seq, \
                                    content_edition, updated_at \
                                ) VALUES ($1, $3, $4, $2, $7, now()) \
                                ON CONFLICT (profile_id, session_id) DO UPDATE SET \
                                    session_rev = EXCLUDED.session_rev, \
                                    last_event_seq = EXCLUDED.last_event_seq, \
                                    content_edition = EXCLUDED.content_edition, \
                                    updated_at = now() \
                             ) \
                             INSERT INTO command_commits ( \
                                profile_id, request_id, session_id, method, request_hash, \
                                prev_session_rev, new_session_rev, event_seqs, \
                                server_timestamp_ms, response_json \
                             ) VALUES ($1, $5::uuid, $3, $9, $10, $11, $4, ARRAY[$2::bigint], $6, $12::jsonb)",
                            &[
                                PgParam::Text(input.profile_id.clone()),
                                PgParam::Int8(seq_i64),
                                PgParam::Text(input.session_id.clone()),
                                PgParam::Int8(new_rev_i64),
                                PgParam::Text(req_id_str),
                                PgParam::Int8(input.server_timestamp_ms),
                                PgParam::Text(input.content_edition.clone()),
                                PgParam::Bytea(enc),
                                PgParam::Text(input.method.clone()),
                                PgParam::Text(input.request_hash.clone()),
                                PgParam::Int8(prev_rev_i64),
                                PgParam::Text(response_json_str),
                            ],
                        )?;
                    }
                    (EncryptionMode::Envelope(_), None) => {
                        return Err(TxFailure::Fatal(StoreError::CorruptLog(format!(
                            "missing active DEK when appending event for '{}'",
                            input.profile_id
                        ))));
                    }
                    (EncryptionMode::Plaintext, _) => {
                        let payload_json = String::from_utf8(payload_bytes).map_err(|e| {
                            StoreError::CorruptLog(format!("non-UTF8 serialized payload: {e}"))
                        })?;
                        conn.query_params(
                            "WITH ins_ev AS ( \
                                INSERT INTO learner_events ( \
                                    profile_id, event_seq, session_id, session_rev, \
                                    request_id, server_timestamp_ms, content_edition, \
                                    payload_enc, payload_json \
                                ) VALUES ($1, $2, $3, $4, $5::uuid, $6, $7, NULL, $8::jsonb) \
                             ), ins_head AS ( \
                                INSERT INTO session_heads ( \
                                    profile_id, session_id, session_rev, last_event_seq, \
                                    content_edition, updated_at \
                                ) VALUES ($1, $3, $4, $2, $7, now()) \
                                ON CONFLICT (profile_id, session_id) DO UPDATE SET \
                                    session_rev = EXCLUDED.session_rev, \
                                    last_event_seq = EXCLUDED.last_event_seq, \
                                    content_edition = EXCLUDED.content_edition, \
                                    updated_at = now() \
                             ) \
                             INSERT INTO command_commits ( \
                                profile_id, request_id, session_id, method, request_hash, \
                                prev_session_rev, new_session_rev, event_seqs, \
                                server_timestamp_ms, response_json \
                             ) VALUES ($1, $5::uuid, $3, $9, $10, $11, $4, ARRAY[$2::bigint], $6, $12::jsonb)",
                            &[
                                PgParam::Text(input.profile_id.clone()),
                                PgParam::Int8(seq_i64),
                                PgParam::Text(input.session_id.clone()),
                                PgParam::Int8(new_rev_i64),
                                PgParam::Text(req_id_str),
                                PgParam::Int8(input.server_timestamp_ms),
                                PgParam::Text(input.content_edition.clone()),
                                PgParam::Text(payload_json),
                                PgParam::Text(input.method.clone()),
                                PgParam::Text(input.request_hash.clone()),
                                PgParam::Int8(prev_rev_i64),
                                PgParam::Text(response_json_str),
                            ],
                        )?;
                    }
                }

                assigned_seqs.push(next_seq);
                stored_batch.push(StoredEvent {
                    seq: next_seq,
                    profile_id: input.profile_id.clone(),
                    session_id: input.session_id.clone(),
                    session_rev: new_session_rev,
                    request_id: input.request_id,
                    server_timestamp_ms: input.server_timestamp_ms,
                    content_edition: input.content_edition.clone(),
                    payload: payload.clone(),
                });
            } else {
                for payload in &input.events {
                    next_seq += 1;
                    let seq_i64 = i64::try_from(next_seq).map_err(|_| {
                        StoreError::InvalidArgument(
                            "event_seq exceeds PostgreSQL BIGINT".to_owned(),
                        )
                    })?;
                    let payload_bytes = serde_json::to_vec(payload).map_err(StoreError::from)?;

                    match (&self.encryption, &active_dek) {
                        (EncryptionMode::Envelope(_), Some(dek)) => {
                            let aad = event_envelope_aad(&input.profile_id, next_seq);
                            let enc = envelope_encrypt(dek, &aad, &payload_bytes);
                            conn.query_params(
                                "INSERT INTO learner_events ( \
                                    profile_id, event_seq, session_id, session_rev, \
                                    request_id, server_timestamp_ms, content_edition, \
                                    payload_enc, payload_json \
                                 ) VALUES ($1, $2, $3, $4, $5::uuid, $6, $7, $8, NULL)",
                                &[
                                    PgParam::Text(input.profile_id.clone()),
                                    PgParam::Int8(seq_i64),
                                    PgParam::Text(input.session_id.clone()),
                                    PgParam::Int8(new_rev_i64),
                                    PgParam::Text(req_id_str.clone()),
                                    PgParam::Int8(input.server_timestamp_ms),
                                    PgParam::Text(input.content_edition.clone()),
                                    PgParam::Bytea(enc),
                                ],
                            )?;
                        }
                        (EncryptionMode::Envelope(_), None) => {
                            return Err(TxFailure::Fatal(StoreError::CorruptLog(format!(
                                "missing active DEK when appending event for '{}'",
                                input.profile_id
                            ))));
                        }
                        (EncryptionMode::Plaintext, _) => {
                            let payload_json = String::from_utf8(payload_bytes).map_err(|e| {
                                StoreError::CorruptLog(format!("non-UTF8 serialized payload: {e}"))
                            })?;
                            conn.query_params(
                                "INSERT INTO learner_events ( \
                                    profile_id, event_seq, session_id, session_rev, \
                                    request_id, server_timestamp_ms, content_edition, \
                                    payload_enc, payload_json \
                                 ) VALUES ($1, $2, $3, $4, $5::uuid, $6, $7, NULL, $8::jsonb)",
                                &[
                                    PgParam::Text(input.profile_id.clone()),
                                    PgParam::Int8(seq_i64),
                                    PgParam::Text(input.session_id.clone()),
                                    PgParam::Int8(new_rev_i64),
                                    PgParam::Text(req_id_str.clone()),
                                    PgParam::Int8(input.server_timestamp_ms),
                                    PgParam::Text(input.content_edition.clone()),
                                    PgParam::Text(payload_json),
                                ],
                            )?;
                        }
                    }

                    assigned_seqs.push(next_seq);
                    stored_batch.push(StoredEvent {
                        seq: next_seq,
                        profile_id: input.profile_id.clone(),
                        session_id: input.session_id.clone(),
                        session_rev: new_session_rev,
                        request_id: input.request_id,
                        server_timestamp_ms: input.server_timestamp_ms,
                        content_edition: input.content_edition.clone(),
                        payload: payload.clone(),
                    });
                }

                let next_seq_i64 = i64::try_from(next_seq).map_err(|_| {
                    StoreError::InvalidArgument(
                        "last_event_seq exceeds PostgreSQL BIGINT".to_owned(),
                    )
                })?;

                conn.query_params(
                    "INSERT INTO session_heads ( \
                        profile_id, session_id, session_rev, last_event_seq, \
                        content_edition, updated_at \
                     ) VALUES ($1, $2, $3, $4, $5, now()) \
                     ON CONFLICT (profile_id, session_id) DO UPDATE SET \
                        session_rev = EXCLUDED.session_rev, \
                        last_event_seq = EXCLUDED.last_event_seq, \
                        content_edition = EXCLUDED.content_edition, \
                        updated_at = now()",
                    &[
                        PgParam::Text(input.profile_id.clone()),
                        PgParam::Text(input.session_id.clone()),
                        PgParam::Int8(new_rev_i64),
                        PgParam::Int8(next_seq_i64),
                        PgParam::Text(input.content_edition.clone()),
                    ],
                )?;

                conn.query_params(
                    "INSERT INTO command_commits ( \
                        profile_id, request_id, session_id, method, request_hash, \
                        prev_session_rev, new_session_rev, event_seqs, \
                        server_timestamp_ms, response_json \
                     ) VALUES ($1, $2::uuid, $3, $4, $5, $6, $7, $8::bigint[], $9, $10::jsonb)",
                    &[
                        PgParam::Text(input.profile_id.clone()),
                        PgParam::Text(req_id_str),
                        PgParam::Text(input.session_id.clone()),
                        PgParam::Text(input.method.clone()),
                        PgParam::Text(input.request_hash.clone()),
                        PgParam::Int8(prev_rev_i64),
                        PgParam::Int8(new_rev_i64),
                        PgParam::Text(format_pg_bigint_array(&assigned_seqs)),
                        PgParam::Int8(input.server_timestamp_ms),
                        PgParam::Text(response_json_str),
                    ],
                )?;
            }

            // Maintain periodic K = 64 checkpoints to keep delta replay bounded.
            // Check lightweight checkpoint metadata first so commits between
            // checkpoint boundaries avoid transferring, decrypting, and parsing
            // the full ProfileProjection payload on 63 out of 64 writes.
            if self.config.checkpoint_cadence > 0 && next_seq >= self.config.checkpoint_cadence {
                let meta_res = conn.query_params(
                    "SELECT schema_version, checkpoint_event_seq \
                     FROM profile_checkpoints WHERE profile_id = $1",
                    &[PgParam::Text(input.profile_id.clone())],
                )?;
                let meta_base_seq = match meta_res.rows.first() {
                    Some(row) if row.u32(0)? == CHECKPOINT_SCHEMA_VERSION => row.u64(1)?,
                    _ => 0,
                };
                if next_seq.saturating_sub(meta_base_seq) >= self.config.checkpoint_cadence {
                    let mut cached_dek = active_dek.clone();
                    let (mut projection, base_seq) = if meta_base_seq > 0 {
                        match self.load_checkpoint_in_tx(
                            conn,
                            &input.profile_id,
                            Some(&kms_key_ref),
                            &mut cached_dek,
                        )? {
                            Some(cp) if cp.schema_version == CHECKPOINT_SCHEMA_VERSION => {
                                (cp.projection, cp.checkpoint_event_seq)
                            }
                            _ => (ProfileProjection::empty(input.profile_id.clone()), 0),
                        }
                    } else {
                        (ProfileProjection::empty(input.profile_id.clone()), 0)
                    };
                    if last_event_seq > base_seq {
                        let prior_delta = self.read_events_range_in_tx(
                            conn,
                            &input.profile_id,
                            base_seq,
                            Some(last_event_seq),
                            Some(&kms_key_ref),
                            &mut cached_dek,
                        )?;
                        for ev in &prior_delta {
                            apply_monotonic_event(&mut projection, ev)?;
                        }
                    }
                    for ev in &stored_batch {
                        apply_monotonic_event(&mut projection, ev)?;
                    }
                    let cp = Checkpoint {
                        schema_version: CHECKPOINT_SCHEMA_VERSION,
                        profile_id: input.profile_id.clone(),
                        checkpoint_event_seq: projection.last_event_seq,
                        projection,
                    };
                    self.upsert_checkpoint_in_tx(conn, &cp, active_dek.as_ref())?;
                }
            }

            Ok(CommitOutcome {
                status: CommitStatus::Committed,
                session_rev: new_session_rev,
                event_seqs: assigned_seqs,
                response_json: input.response_json.clone(),
            })
        });

        if result.is_err()
            && let Some(orphan) = orphan_key_ref
            && let EncryptionMode::Envelope(ks) = &self.encryption
        {
            let _ = ks.shred_dek(&orphan);
        }

        result
    }

    fn session_rev(&self, profile_id: &str, session_id: &str) -> Result<u64, StoreError> {
        self.with_tenant_tx(profile_id, TxIsolation::ReadCommitted, |conn| {
            let res = conn.query_params(
                "SELECT session_rev FROM session_heads WHERE profile_id = $1 AND session_id = $2",
                &[
                    PgParam::Text(profile_id.to_owned()),
                    PgParam::Text(session_id.to_owned()),
                ],
            )?;
            match res.rows.first() {
                Some(row) => Ok(row.u64(0)?),
                None => Ok(0),
            }
        })
    }

    fn read_events(
        &self,
        profile_id: &str,
        after_seq: u64,
    ) -> Result<Vec<StoredEvent>, StoreError> {
        self.with_tenant_tx(profile_id, TxIsolation::ReadCommitted, |conn| {
            let profile_row = Self::fetch_profile_row(conn, profile_id, false)?;
            let kms_key_ref = profile_row.as_ref().map(|(_, k)| k.as_str());
            let mut cached_dek = None;
            self.read_events_range_in_tx(
                conn,
                profile_id,
                after_seq,
                None,
                kms_key_ref,
                &mut cached_dek,
            )
        })
    }

    fn load_projection(&self, profile_id: &str) -> Result<ProfileProjection, StoreError> {
        self.with_tenant_tx(profile_id, TxIsolation::RepeatableReadReadOnly, |conn| {
            let meta_res = conn.query_params(
                "SELECT \
                    c.schema_version, \
                    c.checkpoint_event_seq, \
                    c.projection_enc, \
                    c.projection_json, \
                    p.kms_key_ref \
                 FROM (SELECT 1) AS _one \
                 LEFT JOIN profiles p ON p.profile_id = $1 \
                 LEFT JOIN profile_checkpoints c ON c.profile_id = $1",
                &[PgParam::Text(profile_id.to_owned())],
            )?;
            let meta_row = meta_res.rows.first().ok_or_else(|| {
                StoreError::CorruptLog("projection metadata query returned no row".to_owned())
            })?;
            let kms_key_ref = meta_row.opt_text(4)?;
            let mut cached_dek = None;

            let (mut projection, after_seq) = if meta_row.opt_text(0)?.is_some() {
                let cp =
                    self.decode_checkpoint_row(profile_id, meta_row, kms_key_ref, &mut cached_dek)?;
                if cp.schema_version == CHECKPOINT_SCHEMA_VERSION {
                    (cp.projection, cp.checkpoint_event_seq)
                } else {
                    (ProfileProjection::empty(profile_id), 0)
                }
            } else {
                (ProfileProjection::empty(profile_id), 0)
            };

            let delta = self.read_events_range_in_tx(
                conn,
                profile_id,
                after_seq,
                None,
                kms_key_ref,
                &mut cached_dek,
            )?;
            for ev in &delta {
                apply_monotonic_event(&mut projection, ev)?;
            }
            Ok(projection)
        })
    }

    fn rebuild_projection_from_scratch(
        &self,
        profile_id: &str,
    ) -> Result<ProfileProjection, StoreError> {
        let events = self.read_events(profile_id, 0)?;
        let mut projection = ProfileProjection::empty(profile_id);
        for ev in &events {
            apply_monotonic_event(&mut projection, ev)?;
        }
        Ok(projection)
    }

    fn save_checkpoint(&self, profile_id: &str) -> Result<Checkpoint, StoreError> {
        validate_profile_id_for_sql(profile_id)?;
        let mut orphan_key_ref: Option<String> = None;

        let result = self.with_tenant_tx(profile_id, TxIsolation::ReadCommitted, |conn| {
            if let Some(prev_orphan) = orphan_key_ref.take()
                && let EncryptionMode::Envelope(ks) = &self.encryption
            {
                let _ = ks.shred_dek(&prev_orphan);
            }

            conn.query_params(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                &[PgParam::Text(profile_id.to_owned())],
            )?;

            let existing_profile = Self::fetch_profile_row(conn, profile_id, false)?;
            let (kms_key_ref, active_dek) = self.ensure_profile_and_dek_in_tx(
                conn,
                profile_id,
                existing_profile,
                &mut orphan_key_ref,
            )?;
            let mut cached_dek = active_dek.clone();

            let (mut projection, after_seq) = match self.load_checkpoint_in_tx(
                conn,
                profile_id,
                Some(&kms_key_ref),
                &mut cached_dek,
            )? {
                Some(cp) if cp.schema_version == CHECKPOINT_SCHEMA_VERSION => {
                    (cp.projection, cp.checkpoint_event_seq)
                }
                _ => (ProfileProjection::empty(profile_id), 0),
            };

            let delta = self.read_events_range_in_tx(
                conn,
                profile_id,
                after_seq,
                None,
                Some(&kms_key_ref),
                &mut cached_dek,
            )?;
            for ev in &delta {
                apply_monotonic_event(&mut projection, ev)?;
            }

            let checkpoint = Checkpoint {
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                profile_id: profile_id.to_owned(),
                checkpoint_event_seq: projection.last_event_seq,
                projection,
            };
            self.upsert_checkpoint_in_tx(conn, &checkpoint, active_dek.as_ref())?;
            Ok(checkpoint)
        });

        if result.is_err()
            && let Some(orphan) = orphan_key_ref
            && let EncryptionMode::Envelope(ks) = &self.encryption
        {
            let _ = ks.shred_dek(&orphan);
        }

        result
    }

    fn load_checkpoint(&self, profile_id: &str) -> Result<Option<Checkpoint>, StoreError> {
        self.with_tenant_tx(profile_id, TxIsolation::ReadCommitted, |conn| {
            let profile_row = Self::fetch_profile_row(conn, profile_id, false)?;
            let kms_key_ref = profile_row.as_ref().map(|(_, k)| k.as_str());
            let mut cached_dek = None;
            self.load_checkpoint_in_tx(conn, profile_id, kms_key_ref, &mut cached_dek)
        })
    }

    fn export_profile(&self, profile_id: &str) -> Result<ProfileExport, StoreError> {
        self.with_tenant_tx(profile_id, TxIsolation::RepeatableReadReadOnly, |conn| {
            let profile_row = Self::fetch_profile_row(conn, profile_id, false)?;
            let kms_key_ref = profile_row.as_ref().map(|(_, k)| k.as_str());
            let mut cached_dek = None;

            let events = self.read_events_range_in_tx(
                conn,
                profile_id,
                0,
                None,
                kms_key_ref,
                &mut cached_dek,
            )?;
            let mut projection = ProfileProjection::empty(profile_id);
            for ev in &events {
                apply_monotonic_event(&mut projection, ev)?;
            }

            let cmd_res = conn.query_params(
                "SELECT request_id, session_id, method, request_hash, \
                 prev_session_rev, new_session_rev, event_seqs, \
                 server_timestamp_ms, response_json \
                 FROM command_commits \
                 WHERE profile_id = $1 \
                 ORDER BY event_seqs[1] ASC",
                &[PgParam::Text(profile_id.to_owned())],
            )?;

            let mut command_commits = Vec::with_capacity(cmd_res.rows.len());
            for (idx, row) in cmd_res.rows.iter().enumerate() {
                let req_str = row.text(0)?;
                let request_id = Uuid::parse_str(req_str).map_err(|e| {
                    StoreError::CorruptLog(format!("invalid command request_id '{req_str}': {e}"))
                })?;
                let session_id = row.text(1)?.to_owned();
                let method = row.text(2)?.to_owned();
                let request_hash = row.text(3)?.to_owned();
                let prev_session_rev = row.u64(4)?;
                let new_session_rev = row.u64(5)?;
                let event_seqs = parse_pg_bigint_array(row.text(6)?)?;
                let server_timestamp_ms = row.i64(7)?;
                let response_json: serde_json::Value =
                    serde_json::from_str(row.text(8)?).map_err(StoreError::from)?;
                command_commits.push(CommandCommitRecord {
                    commit_seq: (idx as u64) + 1,
                    profile_id: profile_id.to_owned(),
                    session_id,
                    request_id,
                    method,
                    request_hash,
                    prev_session_rev,
                    new_session_rev,
                    event_seqs,
                    server_timestamp_ms,
                    response_json,
                });
            }

            Ok(ProfileExport {
                schema: "kotogram-profile-export/v1".to_owned(),
                profile_id: profile_id.to_owned(),
                projection,
                events,
                command_commits,
            })
        })
    }

    fn delete_profile(&self, profile_id: &str) -> Result<u64, StoreError> {
        validate_profile_id_for_sql(profile_id)?;
        let (deleted_rows, key_to_shred) =
            self.with_tenant_tx(profile_id, TxIsolation::ReadCommitted, |conn| {
                conn.query_params(
                    "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                    &[PgParam::Text(profile_id.to_owned())],
                )?;

                let existing_profile = Self::fetch_profile_row(conn, profile_id, true)?;
                let mut key_ref: Option<String> = None;
                if let Some((ref status, ref kref)) = existing_profile {
                    key_ref = Some(kref.clone());
                    if status != "deleted" {
                        conn.query_params(
                            "UPDATE profiles SET status = 'deleting' WHERE profile_id = $1",
                            &[PgParam::Text(profile_id.to_owned())],
                        )?;
                    }
                }

                let mut total_deleted = 0u64;
                for stmt in [
                    "DELETE FROM learner_events WHERE profile_id = $1",
                    "DELETE FROM command_commits WHERE profile_id = $1",
                    "DELETE FROM session_heads WHERE profile_id = $1",
                    "DELETE FROM profile_checkpoints WHERE profile_id = $1",
                ] {
                    let res = conn.query_params(stmt, &[PgParam::Text(profile_id.to_owned())])?;
                    total_deleted += res.rows_affected;
                }

                let mark_deleted = conn.query_params(
                    "UPDATE profiles \
                     SET status = 'deleted', deleted_at = now() \
                     WHERE profile_id = $1 AND status <> 'deleted'",
                    &[PgParam::Text(profile_id.to_owned())],
                )?;
                total_deleted += mark_deleted.rows_affected;

                Ok((total_deleted, key_ref))
            })?;

        // Permanently destroy the per-profile DEK after the relational purge
        // and status='deleted' transition have durably committed.
        if let Some(kref) = key_to_shred
            && let EncryptionMode::Envelope(ks) = &self.encryption
        {
            let _ = ks.shred_dek(&kref)?;
        }

        Ok(deleted_rows)
    }
}

fn validate_non_blank(field: &str, value: &str) -> Result<(), StoreError> {
    if value.trim().is_empty() {
        return Err(StoreError::InvalidArgument(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

fn apply_monotonic_event(
    projection: &mut ProfileProjection,
    ev: &StoredEvent,
) -> Result<(), StoreError> {
    if ev.seq != projection.last_event_seq + 1 {
        return Err(StoreError::CorruptLog(format!(
            "expected event seq {}, found {}",
            projection.last_event_seq + 1,
            ev.seq
        )));
    }
    projection.apply_event(ev);
    Ok(())
}

fn rollback_best_effort(conn: &mut PgConn) {
    if !conn.is_broken() && conn.tx_status() != PgTxStatus::Idle {
        let _ = conn.simple_query("ROLLBACK");
    }
}

fn backoff_retry(attempt: u32) {
    let millis = 5u64.saturating_mul(1u64 << attempt.min(5));
    thread::sleep(Duration::from_millis(millis));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_encryption_round_trip_and_tamper_aad_and_wrong_key_failures() {
        let ks = InMemoryKeyStore::new();
        let (kref_a, dek_a) = ks.create_dek("alice").unwrap();
        let (_kref_b, dek_b) = ks.create_dek("bob").unwrap();

        let aad = event_envelope_aad("alice", 42);
        let secret = br#"{"type":"attempt_applied","prompt_id":"SECRET_PROMPT_12345"}"#;

        for payload in [
            b"".as_slice(),
            b"x",
            &[0x42u8; 31],
            &[0x42u8; 32],
            &[0x42u8; 33],
            secret.as_slice(),
            &[0xABu8; 1024],
        ] {
            let ct1 = envelope_encrypt(&dek_a, &aad, payload);
            let ct2 = envelope_encrypt(&dek_a, &aad, payload);
            assert_ne!(ct1, ct2, "fresh CSPRNG nonces must randomize ciphertexts");
            assert_eq!(envelope_decrypt(&dek_a, &aad, &ct1).unwrap(), payload);
            assert_eq!(envelope_decrypt(&dek_a, &aad, &ct2).unwrap(), payload);
        }

        let ct = envelope_encrypt(&dek_a, &aad, secret);
        assert!(
            !ct.windows(b"SECRET_PROMPT_12345".len())
                .any(|w| w == b"SECRET_PROMPT_12345"),
            "ciphertext must never contain plaintext substrings"
        );

        // Wrong key fails closed.
        assert!(envelope_decrypt(&dek_b, &aad, &ct).is_err());

        // Swapped profile or sequence AAD fails closed.
        assert!(envelope_decrypt(&dek_a, &event_envelope_aad("bob", 42), &ct).is_err());
        assert!(envelope_decrypt(&dek_a, &event_envelope_aad("alice", 43), &ct).is_err());
        assert!(envelope_decrypt(&dek_a, &checkpoint_envelope_aad("alice", 42), &ct).is_err());

        // Flipping any byte in header, nonce, ciphertext, or tag fails closed.
        for idx in [
            0,
            4,
            ENVELOPE_MAGIC.len() + ENVELOPE_NONCE_LEN,
            ct.len() - 1,
        ] {
            let mut tampered = ct.clone();
            tampered[idx] ^= 0x01;
            assert!(
                envelope_decrypt(&dek_a, &aad, &tampered).is_err(),
                "flipping byte {idx} must fail MAC verification"
            );
        }

        // Shredding removes DEK cleanly while leaving other profiles untouched.
        assert!(ks.get_dek(&kref_a).unwrap().is_some());
        assert!(ks.shred_dek(&kref_a).unwrap());
        assert!(!ks.shred_dek(&kref_a).unwrap());
        assert!(ks.get_dek(&kref_a).unwrap().is_none());
        assert_eq!(ks.active_key_count(), 1);
    }

    #[test]
    fn postgres_credentials_and_dek_redact_secrets_in_debug() {
        let creds = PostgresCredentials::new("kg_app", Some("super_secret_pw".to_owned()));
        let creds_dbg = format!("{creds:?}");
        assert!(!creds_dbg.contains("super_secret_pw"));
        assert!(creds_dbg.contains("<redacted>"));

        let dek = ProfileDek::from_bytes([0xAB; 32]);
        let dek_dbg = format!("{dek:?}");
        assert!(!dek_dbg.contains("171"));
        assert!(dek_dbg.contains("<redacted>"));
    }
}
