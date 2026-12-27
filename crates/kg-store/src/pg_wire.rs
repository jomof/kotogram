//! Minimal, fail-closed, pure-Rust PostgreSQL v3.0 frontend/backend wire
//! protocol client (`#![forbid(unsafe_code)]`, zero extra crate dependencies).
//!
//! Designed for PgBouncer `pool_mode = transaction` compatibility:
//! - Never uses named prepared statements (all extended queries use the
//!   unnamed statement `""` and unnamed portal `""`).
//! - Never emits session-level `SET` statements.
//! - Refuses silent TLS downgrade (`Require`/`VerifyCa`/`VerifyFull` fail
//!   closed when TLS transport is unavailable; cleartext `Disable` is allowed
//!   strictly on loopback TCP or Unix domain sockets).
//! - Always drains backend messages through `ReadyForQuery` (`'Z'`) after any
//!   `ErrorResponse` so connections never desynchronize, and marks broken
//!   sockets so callers discard them cleanly.

use std::fmt;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::path::PathBuf;
use std::time::Duration;

use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::StoreError;
use crate::postgres_contract::{PostgresTlsMode, is_loopback_host};

/// PostgreSQL protocol version 3.0 (`(3 << 16) | 0`).
const PG_PROTOCOL_V3: i32 = 196_608;

/// PostgreSQL SSLRequest magic code (`(1234 << 16) | 5679`).
const PG_SSL_REQUEST_CODE: i32 = 80_877_103;

/// PostgreSQL built-in OID for `BYTEA`.
const PG_OID_BYTEA: u32 = 17;

/// Upper bound on any single backend message payload (64 MiB).
const MAX_BACKEND_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Upper bound on SCRAM-SHA-256 PBKDF2 iteration count to guard against DoS.
const MAX_SCRAM_ITERATIONS: u32 = 1_000_000;

/// Structured PostgreSQL `ErrorResponse` fields parsed from wire `'E'` frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgServerError {
    pub severity: String,
    pub sqlstate: String,
    pub message: String,
    pub detail: Option<String>,
    pub hint: Option<String>,
    pub table: Option<String>,
    pub constraint: Option<String>,
}

impl PgServerError {
    /// Returns `true` for SQLSTATE `23505` (`unique_violation`).
    #[must_use]
    pub fn is_unique_violation(&self) -> bool {
        self.sqlstate == "23505"
    }

    /// Returns `true` for SQLSTATE `40001` (`serialization_failure`).
    #[must_use]
    pub fn is_serialization_failure(&self) -> bool {
        self.sqlstate == "40001"
    }

    /// Returns `true` for SQLSTATE `40P01` (`deadlock_detected`).
    #[must_use]
    pub fn is_deadlock_detected(&self) -> bool {
        self.sqlstate == "40P01"
    }

    /// Returns `true` for SQLSTATE `42501` (`insufficient_privilege`, including
    /// PostgreSQL Row-Level Security `WITH CHECK` policy violations).
    #[must_use]
    pub fn is_insufficient_privilege(&self) -> bool {
        self.sqlstate == "42501"
    }

    /// Returns `true` when the server aborted the transaction due to a
    /// transient serialization or deadlock conflict that can be safely retried.
    #[must_use]
    pub fn is_retryable_tx_error(&self) -> bool {
        self.is_serialization_failure() || self.is_deadlock_detected()
    }
}

impl fmt::Display for PgServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}: {}", self.sqlstate, self.severity, self.message)?;
        if let Some(detail) = &self.detail {
            write!(f, " ({detail})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PgServerError {}

/// Errors produced by the pure-Rust PostgreSQL wire client.
#[derive(Debug)]
pub enum PgWireError {
    Io(io::Error),
    Server(Box<PgServerError>),
    Protocol(String),
    Auth(String),
    TlsUnsupported(PostgresTlsMode),
}

impl fmt::Display for PgWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "postgres io error: {err}"),
            Self::Server(err) => write!(f, "postgres server error: {err}"),
            Self::Protocol(msg) => write!(f, "postgres protocol error: {msg}"),
            Self::Auth(msg) => write!(f, "postgres authentication error: {msg}"),
            Self::TlsUnsupported(mode) => write!(
                f,
                "postgres TLS mode {mode:?} requires a TLS transport layer (refusing silent cleartext downgrade)"
            ),
        }
    }
}

impl std::error::Error for PgWireError {}

impl From<io::Error> for PgWireError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PgWireError> for StoreError {
    fn from(err: PgWireError) -> Self {
        match err {
            PgWireError::Io(io_err) => Self::Io(io_err),
            PgWireError::TlsUnsupported(mode) => Self::InvalidArgument(format!(
                "postgres TLS mode {mode:?} is not supported by the loopback cleartext wire client (refusing silent downgrade)"
            )),
            PgWireError::Server(srv) => Self::Transaction(srv.to_string()),
            PgWireError::Protocol(msg) | PgWireError::Auth(msg) => Self::Database(msg),
        }
    }
}

/// Network endpoint for [`PgConn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PgEndpoint {
    Tcp {
        host: String,
        port: u16,
    },
    #[cfg(unix)]
    UnixSocket(PathBuf),
}

/// Connection parameters for opening a [`PgConn`].
#[derive(Clone)]
pub struct PgConnectOptions {
    pub endpoint: PgEndpoint,
    pub user: String,
    pub password: Option<String>,
    pub database: String,
    pub application_name: String,
    pub tls_mode: PostgresTlsMode,
    pub connect_timeout: Duration,
    pub io_timeout: Duration,
}

impl fmt::Debug for PgConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PgConnectOptions")
            .field("endpoint", &self.endpoint)
            .field("user", &self.user)
            .field("password", &self.password.as_ref().map(|_| "<redacted>"))
            .field("database", &self.database)
            .field("application_name", &self.application_name)
            .field("tls_mode", &self.tls_mode)
            .field("connect_timeout", &self.connect_timeout)
            .field("io_timeout", &self.io_timeout)
            .finish()
    }
}

/// Typed bind parameter for Extended Query (`Parse`/`Bind`/`Execute`/`Sync`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PgParam {
    Null,
    Text(String),
    Int8(i64),
    Bytea(Vec<u8>),
}

impl PgParam {
    const fn oid(&self) -> u32 {
        match self {
            Self::Bytea(_) => PG_OID_BYTEA,
            Self::Null | Self::Text(_) | Self::Int8(_) => 0,
        }
    }

    const fn format_code(&self) -> i16 {
        match self {
            Self::Bytea(_) => 1,
            Self::Null | Self::Text(_) | Self::Int8(_) => 0,
        }
    }
}

/// Column metadata returned in a `RowDescription` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgColumn {
    pub name: String,
    pub type_oid: u32,
}

/// Single result row returned in text column format (`None` represents SQL `NULL`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgRow {
    values: Vec<Option<Vec<u8>>>,
}

impl PgRow {
    /// Number of columns in the row.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when the row has zero columns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Borrow raw column bytes (`None` if SQL `NULL`).
    pub fn raw(&self, idx: usize) -> Result<Option<&[u8]>, PgWireError> {
        self.values
            .get(idx)
            .map(Option::as_deref)
            .ok_or_else(|| PgWireError::Protocol(format!("column index {idx} out of bounds")))
    }

    /// Decode an optional UTF-8 text column.
    pub fn opt_text(&self, idx: usize) -> Result<Option<&str>, PgWireError> {
        match self.raw(idx)? {
            Some(bytes) => std::str::from_utf8(bytes)
                .map(Some)
                .map_err(|e| PgWireError::Protocol(format!("column {idx} invalid UTF-8: {e}"))),
            None => Ok(None),
        }
    }

    /// Decode a non-null UTF-8 text column.
    pub fn text(&self, idx: usize) -> Result<&str, PgWireError> {
        self.opt_text(idx)?
            .ok_or_else(|| PgWireError::Protocol(format!("column {idx} unexpectedly NULL")))
    }

    /// Decode a non-null `BIGINT`/`INTEGER` text column as `i64`.
    pub fn i64(&self, idx: usize) -> Result<i64, PgWireError> {
        let s = self.text(idx)?;
        s.parse::<i64>()
            .map_err(|e| PgWireError::Protocol(format!("column {idx} invalid i64 '{s}': {e}")))
    }

    /// Decode a non-null `BIGINT` text column as non-negative `u64`.
    pub fn u64(&self, idx: usize) -> Result<u64, PgWireError> {
        let val = self.i64(idx)?;
        u64::try_from(val)
            .map_err(|_| PgWireError::Protocol(format!("column {idx} negative u64 value {val}")))
    }

    /// Decode a non-null `INTEGER` text column as non-negative `u32`.
    pub fn u32(&self, idx: usize) -> Result<u32, PgWireError> {
        let val = self.i64(idx)?;
        u32::try_from(val).map_err(|_| {
            PgWireError::Protocol(format!("column {idx} out-of-range u32 value {val}"))
        })
    }

    /// Decode an optional `BYTEA` column returned in PostgreSQL text format (`\x...`).
    pub fn opt_bytea(&self, idx: usize) -> Result<Option<Vec<u8>>, PgWireError> {
        match self.raw(idx)? {
            Some(bytes) => decode_pg_bytea(bytes).map(Some),
            None => Ok(None),
        }
    }
}

/// Complete result of a Simple or Extended Query cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgQueryResult {
    pub columns: Vec<PgColumn>,
    pub rows: Vec<PgRow>,
    pub rows_affected: u64,
    pub command_tag: String,
}

/// Transaction state reported by PostgreSQL `ReadyForQuery` (`'Z'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PgTxStatus {
    Idle,
    InTransaction,
    FailedTransaction,
}

impl PgTxStatus {
    fn from_wire(byte: u8) -> Result<Self, PgWireError> {
        match byte {
            b'I' => Ok(Self::Idle),
            b'T' => Ok(Self::InTransaction),
            b'E' => Ok(Self::FailedTransaction),
            other => Err(PgWireError::Protocol(format!(
                "invalid ReadyForQuery transaction status byte: 0x{other:02x}"
            ))),
        }
    }
}

enum PgTransport {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl PgTransport {
    fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::Tcp(stream) => stream.try_clone().map(Self::Tcp),
            #[cfg(unix)]
            Self::Unix(stream) => stream.try_clone().map(Self::Unix),
        }
    }
}

impl Read for PgTransport {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(stream) => stream.read(buf),
            #[cfg(unix)]
            Self::Unix(stream) => stream.read(buf),
        }
    }
}

impl Write for PgTransport {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(stream) => stream.write(buf),
            #[cfg(unix)]
            Self::Unix(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(stream) => stream.flush(),
            #[cfg(unix)]
            Self::Unix(stream) => stream.flush(),
        }
    }
}

/// Pure-Rust PostgreSQL v3.0 wire protocol connection.
pub struct PgConn {
    reader: BufReader<PgTransport>,
    writer: BufWriter<PgTransport>,
    tx_status: PgTxStatus,
    broken: bool,
    terminated: bool,
    backend_pid: i32,
    backend_secret: i32,
}

impl PgConn {
    /// Open a PostgreSQL v3.0 connection and complete authentication.
    ///
    /// Fails closed whenever `tls_mode` requires TLS (never silently downgrades
    /// to cleartext) or whenever a cleartext mode targets a non-loopback TCP
    /// host.
    pub fn connect(opts: &PgConnectOptions) -> Result<Self, PgWireError> {
        if opts.tls_mode.enforces_tls() {
            return Err(PgWireError::TlsUnsupported(opts.tls_mode));
        }
        if let PgEndpoint::Tcp { host, .. } = &opts.endpoint
            && !is_loopback_host(host)
        {
            return Err(PgWireError::TlsUnsupported(opts.tls_mode));
        }

        let transport = open_transport(&opts.endpoint, opts.connect_timeout, opts.io_timeout)?;
        let reader_transport = transport.try_clone()?;
        let mut conn = Self {
            reader: BufReader::new(reader_transport),
            writer: BufWriter::new(transport),
            tx_status: PgTxStatus::Idle,
            broken: false,
            terminated: false,
            backend_pid: 0,
            backend_secret: 0,
        };

        if opts.tls_mode == PostgresTlsMode::Prefer {
            conn.negotiate_prefer_no_tls()?;
        }

        conn.startup_and_authenticate(opts)?;
        Ok(conn)
    }

    /// Current transaction state reported by the most recent `ReadyForQuery`.
    #[must_use]
    pub const fn tx_status(&self) -> PgTxStatus {
        self.tx_status
    }

    /// Returns `true` if a framing or I/O failure invalidated the wire stream.
    #[must_use]
    pub const fn is_broken(&self) -> bool {
        self.broken
    }

    /// Returns `true` when the connection is healthy and idle outside a transaction.
    #[must_use]
    pub const fn is_idle_and_healthy(&self) -> bool {
        !self.broken && !self.terminated && matches!(self.tx_status, PgTxStatus::Idle)
    }

    /// Backend process ID reported by `BackendKeyData` during startup.
    #[must_use]
    pub const fn backend_pid(&self) -> i32 {
        self.backend_pid
    }

    /// Backend cancellation secret reported by `BackendKeyData` during startup.
    #[must_use]
    pub const fn backend_secret(&self) -> i32 {
        self.backend_secret
    }

    /// Execute a Simple Query (`'Q'`) message (suitable for multi-statement DDL
    /// scripts or parameterless transaction control statements).
    pub fn simple_query(&mut self, sql: &str) -> Result<PgQueryResult, PgWireError> {
        if self.broken {
            return Err(PgWireError::Protocol(
                "attempted query on broken connection".to_owned(),
            ));
        }
        if sql.contains('\0') {
            return Err(PgWireError::Protocol(
                "SQL string contains interior NUL byte".to_owned(),
            ));
        }

        let mut payload = Vec::with_capacity(sql.len() + 1);
        payload.extend_from_slice(sql.as_bytes());
        payload.push(0);
        if let Err(err) = self.write_message(b'Q', &payload) {
            self.broken = true;
            return Err(err);
        }
        if let Err(err) = self.writer.flush() {
            self.broken = true;
            return Err(err.into());
        }

        self.collect_query_result()
    }

    /// Execute a parameterized Extended Query (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`)
    /// strictly using the unnamed statement `""` and unnamed portal `""` so
    /// PgBouncer `pool_mode = transaction` never leaks prepared state across
    /// transactions.
    pub fn query_params(
        &mut self,
        sql: &str,
        params: &[PgParam],
    ) -> Result<PgQueryResult, PgWireError> {
        if self.broken {
            return Err(PgWireError::Protocol(
                "attempted query on broken connection".to_owned(),
            ));
        }
        if sql.contains('\0') {
            return Err(PgWireError::Protocol(
                "SQL string contains interior NUL byte".to_owned(),
            ));
        }
        let param_count = i16::try_from(params.len()).map_err(|_| {
            PgWireError::Protocol(format!("too many bind parameters: {}", params.len()))
        })?;

        let write_result = (|| -> Result<(), PgWireError> {
            // Parse unnamed statement ""
            let mut parse_body = Vec::with_capacity(sql.len() + 4 + params.len() * 4);
            parse_body.push(0); // unnamed statement
            parse_body.extend_from_slice(sql.as_bytes());
            parse_body.push(0);
            parse_body.extend_from_slice(&param_count.to_be_bytes());
            for param in params {
                parse_body.extend_from_slice(&param.oid().to_be_bytes());
            }
            self.write_message(b'P', &parse_body)?;

            // Bind unnamed portal "" to unnamed statement ""
            let mut bind_body = Vec::with_capacity(16 + params.len() * 16);
            bind_body.push(0); // unnamed portal
            bind_body.push(0); // unnamed statement
            bind_body.extend_from_slice(&param_count.to_be_bytes());
            for param in params {
                bind_body.extend_from_slice(&param.format_code().to_be_bytes());
            }
            bind_body.extend_from_slice(&param_count.to_be_bytes());
            for param in params {
                match param {
                    PgParam::Null => {
                        bind_body.extend_from_slice(&(-1i32).to_be_bytes());
                    }
                    PgParam::Text(s) => {
                        let len = i32::try_from(s.len()).map_err(|_| {
                            PgWireError::Protocol("text parameter exceeds i32 length".to_owned())
                        })?;
                        bind_body.extend_from_slice(&len.to_be_bytes());
                        bind_body.extend_from_slice(s.as_bytes());
                    }
                    PgParam::Int8(n) => {
                        let s = n.to_string();
                        let len = i32::try_from(s.len()).map_err(|_| {
                            PgWireError::Protocol("int8 parameter exceeds i32 length".to_owned())
                        })?;
                        bind_body.extend_from_slice(&len.to_be_bytes());
                        bind_body.extend_from_slice(s.as_bytes());
                    }
                    PgParam::Bytea(bytes) => {
                        let len = i32::try_from(bytes.len()).map_err(|_| {
                            PgWireError::Protocol("bytea parameter exceeds i32 length".to_owned())
                        })?;
                        bind_body.extend_from_slice(&len.to_be_bytes());
                        bind_body.extend_from_slice(bytes);
                    }
                }
            }
            // Request all result columns in text format.
            bind_body.extend_from_slice(&1i16.to_be_bytes());
            bind_body.extend_from_slice(&0i16.to_be_bytes());
            self.write_message(b'B', &bind_body)?;

            // Describe unnamed portal ""
            self.write_message(b'D', &[b'P', 0])?;

            // Execute unnamed portal "" with unlimited row count (0)
            let mut exec_body = Vec::with_capacity(5);
            exec_body.push(0);
            exec_body.extend_from_slice(&0i32.to_be_bytes());
            self.write_message(b'E', &exec_body)?;

            // Sync completes the extended query cycle and elicits ReadyForQuery
            self.write_message(b'S', &[])?;
            self.writer.flush()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            self.broken = true;
            return Err(err);
        }

        self.collect_query_result()
    }

    /// Gracefully send PostgreSQL `Terminate` (`'X'`) and close the connection.
    pub fn terminate(&mut self) {
        if self.terminated || self.broken {
            self.terminated = true;
            return;
        }
        self.terminated = true;
        let _ = self.write_message(b'X', &[]);
        let _ = self.writer.flush();
    }

    fn negotiate_prefer_no_tls(&mut self) -> Result<(), PgWireError> {
        let mut req = [0u8; 8];
        req[0..4].copy_from_slice(&8i32.to_be_bytes());
        req[4..8].copy_from_slice(&PG_SSL_REQUEST_CODE.to_be_bytes());
        self.writer.write_all(&req)?;
        self.writer.flush()?;

        let mut resp = [0u8; 1];
        self.reader.read_exact(&mut resp)?;
        match resp[0] {
            b'N' => Ok(()),
            b'S' => {
                self.broken = true;
                Err(PgWireError::TlsUnsupported(PostgresTlsMode::Prefer))
            }
            other => {
                self.broken = true;
                Err(PgWireError::Protocol(format!(
                    "unexpected SSLRequest response byte: 0x{other:02x}"
                )))
            }
        }
    }

    fn startup_and_authenticate(&mut self, opts: &PgConnectOptions) -> Result<(), PgWireError> {
        let mut body = Vec::with_capacity(128);
        body.extend_from_slice(&PG_PROTOCOL_V3.to_be_bytes());
        write_cstr_pair(&mut body, "user", &opts.user)?;
        write_cstr_pair(&mut body, "database", &opts.database)?;
        if !opts.application_name.is_empty() {
            write_cstr_pair(&mut body, "application_name", &opts.application_name)?;
        }
        write_cstr_pair(&mut body, "client_encoding", "UTF8")?;
        body.push(0);

        let total_len = i32::try_from(body.len() + 4)
            .map_err(|_| PgWireError::Protocol("startup message too large".to_owned()))?;
        self.writer.write_all(&total_len.to_be_bytes())?;
        self.writer.write_all(&body)?;
        self.writer.flush()?;

        let mut scram_state: Option<ScramClientState> = None;

        loop {
            let (tag, payload) = self.read_message()?;
            match tag {
                b'R' => {
                    if payload.len() < 4 {
                        self.broken = true;
                        return Err(PgWireError::Protocol(
                            "truncated Authentication message".to_owned(),
                        ));
                    }
                    let auth_type = read_i32(&payload[0..4]);
                    match auth_type {
                        0 => {
                            // AuthenticationOk
                        }
                        3 => {
                            let password = opts.password.as_deref().ok_or_else(|| {
                                PgWireError::Auth(
                                    "server requested cleartext password but none was provided"
                                        .to_owned(),
                                )
                            })?;
                            if password.contains('\0') {
                                return Err(PgWireError::Auth(
                                    "password must not contain NUL bytes".to_owned(),
                                ));
                            }
                            let mut pw = Vec::with_capacity(password.len() + 1);
                            pw.extend_from_slice(password.as_bytes());
                            pw.push(0);
                            self.write_message(b'p', &pw)?;
                            self.writer.flush()?;
                        }
                        5 => {
                            if payload.len() < 8 {
                                self.broken = true;
                                return Err(PgWireError::Protocol(
                                    "truncated MD5 salt in Authentication message".to_owned(),
                                ));
                            }
                            let password = opts.password.as_deref().ok_or_else(|| {
                                PgWireError::Auth(
                                    "server requested md5 password but none was provided"
                                        .to_owned(),
                                )
                            })?;
                            let salt: [u8; 4] = payload[4..8].try_into().unwrap();
                            let hashed = pg_md5_password(&opts.user, password, salt);
                            let mut pw = Vec::with_capacity(hashed.len() + 1);
                            pw.extend_from_slice(hashed.as_bytes());
                            pw.push(0);
                            self.write_message(b'p', &pw)?;
                            self.writer.flush()?;
                        }
                        10 => {
                            let password = opts.password.as_deref().ok_or_else(|| {
                                PgWireError::Auth(
                                    "server requested SCRAM-SHA-256 but no password was provided"
                                        .to_owned(),
                                )
                            })?;
                            let mechanisms = parse_cstr_list(&payload[4..])?;
                            if !mechanisms.iter().any(|m| m == "SCRAM-SHA-256") {
                                self.broken = true;
                                return Err(PgWireError::Auth(format!(
                                    "server offered no supported SASL mechanism: {mechanisms:?}"
                                )));
                            }
                            let (state, client_first) = ScramClientState::start(password);
                            let mut sasl_init = Vec::with_capacity(32 + client_first.len());
                            sasl_init.extend_from_slice(b"SCRAM-SHA-256\0");
                            let init_len = i32::try_from(client_first.len()).map_err(|_| {
                                PgWireError::Protocol("SCRAM client-first too large".to_owned())
                            })?;
                            sasl_init.extend_from_slice(&init_len.to_be_bytes());
                            sasl_init.extend_from_slice(client_first.as_bytes());
                            self.write_message(b'p', &sasl_init)?;
                            self.writer.flush()?;
                            scram_state = Some(state);
                        }
                        11 => {
                            let state = scram_state.as_mut().ok_or_else(|| {
                                PgWireError::Protocol(
                                    "received AuthenticationSASLContinue without SCRAM init"
                                        .to_owned(),
                                )
                            })?;
                            let server_first = std::str::from_utf8(&payload[4..]).map_err(|e| {
                                PgWireError::Protocol(format!(
                                    "invalid UTF-8 in SCRAM server-first: {e}"
                                ))
                            })?;
                            let client_final = state.handle_server_first(server_first)?;
                            self.write_message(b'p', client_final.as_bytes())?;
                            self.writer.flush()?;
                        }
                        12 => {
                            let state = scram_state.take().ok_or_else(|| {
                                PgWireError::Protocol(
                                    "received AuthenticationSASLFinal without active SCRAM state"
                                        .to_owned(),
                                )
                            })?;
                            let server_final = std::str::from_utf8(&payload[4..]).map_err(|e| {
                                PgWireError::Protocol(format!(
                                    "invalid UTF-8 in SCRAM server-final: {e}"
                                ))
                            })?;
                            state.verify_server_final(server_final)?;
                        }
                        other => {
                            self.broken = true;
                            return Err(PgWireError::Auth(format!(
                                "unsupported PostgreSQL authentication type: {other}"
                            )));
                        }
                    }
                }
                b'K' => {
                    if payload.len() >= 8 {
                        self.backend_pid = read_i32(&payload[0..4]);
                        self.backend_secret = read_i32(&payload[4..8]);
                    }
                }
                b'S' | b'N' | b'A' => {
                    // ParameterStatus, NoticeResponse, NotificationResponse
                }
                b'E' => {
                    self.broken = true;
                    return Err(PgWireError::Server(Box::new(parse_error_response(
                        &payload,
                    ))));
                }
                b'Z' => {
                    if payload.len() != 1 {
                        self.broken = true;
                        return Err(PgWireError::Protocol(
                            "malformed ReadyForQuery payload".to_owned(),
                        ));
                    }
                    self.tx_status = PgTxStatus::from_wire(payload[0])?;
                    return Ok(());
                }
                other => {
                    self.broken = true;
                    return Err(PgWireError::Protocol(format!(
                        "unexpected backend message tag during startup: 0x{other:02x}"
                    )));
                }
            }
        }
    }

    fn collect_query_result(&mut self) -> Result<PgQueryResult, PgWireError> {
        let mut columns = Vec::new();
        let mut rows = Vec::new();
        let mut rows_affected = 0u64;
        let mut command_tag = String::new();
        let mut server_error: Option<PgServerError> = None;

        loop {
            let (tag, payload) = match self.read_message() {
                Ok(msg) => msg,
                Err(err) => {
                    self.broken = true;
                    return Err(err);
                }
            };
            match tag {
                b'1' | b'2' | b'3' | b'n' | b'I' | b'N' | b'S' | b'A' => {
                    // ParseComplete, BindComplete, CloseComplete, NoData,
                    // EmptyQueryResponse, NoticeResponse, ParameterStatus, Notification
                }
                b'T' => {
                    columns = parse_row_description(&payload)?;
                }
                b'D' => {
                    rows.push(parse_data_row(&payload)?);
                }
                b'C' => {
                    let tag_str = parse_cstr_whole(&payload)?;
                    rows_affected = parse_command_tag_rows(&tag_str);
                    command_tag = tag_str;
                }
                b'E' => {
                    let err = parse_error_response(&payload);
                    if server_error.is_none() {
                        server_error = Some(err);
                    }
                    // Continue draining until ReadyForQuery ('Z') to preserve wire sync.
                }
                b'Z' => {
                    if payload.len() != 1 {
                        self.broken = true;
                        return Err(PgWireError::Protocol(
                            "malformed ReadyForQuery payload".to_owned(),
                        ));
                    }
                    self.tx_status = PgTxStatus::from_wire(payload[0])?;
                    if let Some(err) = server_error {
                        return Err(PgWireError::Server(Box::new(err)));
                    }
                    return Ok(PgQueryResult {
                        columns,
                        rows,
                        rows_affected,
                        command_tag,
                    });
                }
                other => {
                    self.broken = true;
                    return Err(PgWireError::Protocol(format!(
                        "unexpected backend message tag during query: 0x{other:02x}"
                    )));
                }
            }
        }
    }

    fn write_message(&mut self, tag: u8, body: &[u8]) -> Result<(), PgWireError> {
        let len = i32::try_from(body.len() + 4)
            .map_err(|_| PgWireError::Protocol("frontend message exceeds i32 length".to_owned()))?;
        self.writer.write_all(&[tag])?;
        self.writer.write_all(&len.to_be_bytes())?;
        self.writer.write_all(body)?;
        Ok(())
    }

    fn read_message(&mut self) -> Result<(u8, Vec<u8>), PgWireError> {
        let mut header = [0u8; 5];
        self.reader.read_exact(&mut header)?;
        let tag = header[0];
        let total_len = read_i32(&header[1..5]);
        if total_len < 4 {
            return Err(PgWireError::Protocol(format!(
                "invalid backend message length {total_len}"
            )));
        }
        let body_len = (total_len - 4) as usize;
        if body_len > MAX_BACKEND_MESSAGE_BYTES {
            return Err(PgWireError::Protocol(format!(
                "backend message length {body_len} exceeds safety limit {MAX_BACKEND_MESSAGE_BYTES}"
            )));
        }
        let mut body = vec![0u8; body_len];
        self.reader.read_exact(&mut body)?;
        Ok((tag, body))
    }
}

impl Drop for PgConn {
    fn drop(&mut self) {
        self.terminate();
    }
}

fn open_transport(
    endpoint: &PgEndpoint,
    connect_timeout: Duration,
    io_timeout: Duration,
) -> Result<PgTransport, PgWireError> {
    match endpoint {
        PgEndpoint::Tcp { host, port } => {
            let addrs: Vec<SocketAddr> = (host.as_str(), *port).to_socket_addrs()?.collect();
            if addrs.is_empty() {
                return Err(PgWireError::Io(io::Error::new(
                    io::ErrorKind::AddrNotAvailable,
                    format!("could not resolve postgres endpoint {host}:{port}"),
                )));
            }
            let mut last_err = None;
            for addr in addrs {
                match TcpStream::connect_timeout(&addr, connect_timeout) {
                    Ok(stream) => {
                        stream.set_nodelay(true)?;
                        stream.set_read_timeout(Some(io_timeout))?;
                        stream.set_write_timeout(Some(io_timeout))?;
                        return Ok(PgTransport::Tcp(stream));
                    }
                    Err(err) => last_err = Some(err),
                }
            }
            Err(PgWireError::Io(last_err.unwrap_or_else(|| {
                io::Error::new(io::ErrorKind::NotConnected, "TCP connection failed")
            })))
        }
        #[cfg(unix)]
        PgEndpoint::UnixSocket(path) => {
            let stream = UnixStream::connect(path)?;
            stream.set_read_timeout(Some(io_timeout))?;
            stream.set_write_timeout(Some(io_timeout))?;
            Ok(PgTransport::Unix(stream))
        }
    }
}

fn write_cstr_pair(buf: &mut Vec<u8>, key: &str, value: &str) -> Result<(), PgWireError> {
    if key.contains('\0') || value.contains('\0') {
        return Err(PgWireError::Protocol(format!(
            "startup parameter '{key}' contains interior NUL byte"
        )));
    }
    buf.extend_from_slice(key.as_bytes());
    buf.push(0);
    buf.extend_from_slice(value.as_bytes());
    buf.push(0);
    Ok(())
}

fn read_i16(bytes: &[u8]) -> i16 {
    i16::from_be_bytes([bytes[0], bytes[1]])
}

fn read_i32(bytes: &[u8]) -> i32 {
    i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn parse_cstr_whole(bytes: &[u8]) -> Result<String, PgWireError> {
    let trimmed = bytes.strip_suffix(&[0]).unwrap_or(bytes);
    std::str::from_utf8(trimmed)
        .map(str::to_owned)
        .map_err(|e| PgWireError::Protocol(format!("invalid UTF-8 string from server: {e}")))
}

fn parse_cstr_list(bytes: &[u8]) -> Result<Vec<String>, PgWireError> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < bytes.len() {
        let Some(nul_rel) = bytes[start..].iter().position(|&b| b == 0) else {
            break;
        };
        if nul_rel == 0 {
            break;
        }
        let s = std::str::from_utf8(&bytes[start..start + nul_rel])
            .map_err(|e| PgWireError::Protocol(format!("invalid UTF-8 in SASL list: {e}")))?;
        out.push(s.to_owned());
        start += nul_rel + 1;
    }
    Ok(out)
}

fn parse_error_response(payload: &[u8]) -> PgServerError {
    let mut severity = String::new();
    let mut non_local_severity = String::new();
    let mut sqlstate = String::new();
    let mut message = String::new();
    let mut detail = None;
    let mut hint = None;
    let mut table = None;
    let mut constraint = None;

    let mut idx = 0usize;
    while idx < payload.len() {
        let code = payload[idx];
        idx += 1;
        if code == 0 {
            break;
        }
        let end = payload[idx..]
            .iter()
            .position(|&b| b == 0)
            .map_or(payload.len(), |rel| idx + rel);
        let value = String::from_utf8_lossy(&payload[idx..end]).into_owned();
        idx = (end + 1).min(payload.len());

        match code {
            b'S' => severity = value,
            b'V' => non_local_severity = value,
            b'C' => sqlstate = value,
            b'M' => message = value,
            b'D' => detail = Some(value),
            b'H' => hint = Some(value),
            b't' => table = Some(value),
            b'n' => constraint = Some(value),
            _ => {}
        }
    }

    PgServerError {
        severity: if non_local_severity.is_empty() {
            severity
        } else {
            non_local_severity
        },
        sqlstate,
        message,
        detail,
        hint,
        table,
        constraint,
    }
}

fn parse_row_description(payload: &[u8]) -> Result<Vec<PgColumn>, PgWireError> {
    if payload.len() < 2 {
        return Err(PgWireError::Protocol(
            "truncated RowDescription header".to_owned(),
        ));
    }
    let count = read_i16(&payload[0..2]);
    if count < 0 {
        return Err(PgWireError::Protocol(format!(
            "negative RowDescription column count: {count}"
        )));
    }
    let mut cols = Vec::with_capacity(count as usize);
    let mut idx = 2usize;
    for _ in 0..count {
        let Some(nul_rel) = payload[idx..].iter().position(|&b| b == 0) else {
            return Err(PgWireError::Protocol(
                "unterminated column name in RowDescription".to_owned(),
            ));
        };
        let name = std::str::from_utf8(&payload[idx..idx + nul_rel])
            .map_err(|e| PgWireError::Protocol(format!("invalid column name UTF-8: {e}")))?
            .to_owned();
        idx += nul_rel + 1;
        if idx + 18 > payload.len() {
            return Err(PgWireError::Protocol(
                "truncated column metadata in RowDescription".to_owned(),
            ));
        }
        // Layout: table_oid(4), attr_num(2), type_oid(4), type_size(2), type_mod(4), format(2)
        let type_oid = read_u32(&payload[idx + 6..idx + 10]);
        idx += 18;
        cols.push(PgColumn { name, type_oid });
    }
    Ok(cols)
}

fn parse_data_row(payload: &[u8]) -> Result<PgRow, PgWireError> {
    if payload.len() < 2 {
        return Err(PgWireError::Protocol("truncated DataRow header".to_owned()));
    }
    let count = read_i16(&payload[0..2]);
    if count < 0 {
        return Err(PgWireError::Protocol(format!(
            "negative DataRow column count: {count}"
        )));
    }
    let mut values = Vec::with_capacity(count as usize);
    let mut idx = 2usize;
    for _ in 0..count {
        if idx + 4 > payload.len() {
            return Err(PgWireError::Protocol(
                "truncated DataRow column length".to_owned(),
            ));
        }
        let len = read_i32(&payload[idx..idx + 4]);
        idx += 4;
        if len == -1 {
            values.push(None);
        } else if len < -1 {
            return Err(PgWireError::Protocol(format!(
                "invalid DataRow column length: {len}"
            )));
        } else {
            let ulen = len as usize;
            if idx + ulen > payload.len() {
                return Err(PgWireError::Protocol(
                    "truncated DataRow column payload".to_owned(),
                ));
            }
            values.push(Some(payload[idx..idx + ulen].to_vec()));
            idx += ulen;
        }
    }
    Ok(PgRow { values })
}

fn parse_command_tag_rows(tag: &str) -> u64 {
    tag.split_whitespace()
        .next_back()
        .and_then(|tok| tok.parse::<u64>().ok())
        .unwrap_or(0)
}

/// Decode a PostgreSQL text-format `BYTEA` field (PostgreSQL 9.0+ `\x<hex>`
/// format, with fallback support for legacy octal escape encoding).
pub fn decode_pg_bytea(raw: &[u8]) -> Result<Vec<u8>, PgWireError> {
    if let Some(hex_bytes) = raw.strip_prefix(b"\\x") {
        return hex::decode(hex_bytes)
            .map_err(|e| PgWireError::Protocol(format!("invalid hex BYTEA payload: {e}")));
    }
    // Legacy PostgreSQL escape format fallback.
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == b'\\' {
            if i + 1 < raw.len() && raw[i + 1] == b'\\' {
                out.push(b'\\');
                i += 2;
            } else if i + 3 < raw.len()
                && raw[i + 1..i + 4]
                    .iter()
                    .all(|&b| (b'0'..=b'7').contains(&b))
            {
                let val =
                    ((raw[i + 1] - b'0') << 6) | ((raw[i + 2] - b'0') << 3) | (raw[i + 3] - b'0');
                out.push(val);
                i += 4;
            } else {
                return Err(PgWireError::Protocol(
                    "malformed escaped BYTEA payload".to_owned(),
                ));
            }
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    Ok(out)
}

/// Format a slice of `u64` event sequences into PostgreSQL `BIGINT[]` array text literal.
#[must_use]
pub fn format_pg_bigint_array(values: &[u64]) -> String {
    let mut out = String::with_capacity(2 + values.len() * 6);
    out.push('{');
    for (idx, v) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push('}');
    out
}

/// Parse a PostgreSQL `BIGINT[]` text array (`{1,2,3}`) into `Vec<u64>`.
pub fn parse_pg_bigint_array(text: &str) -> Result<Vec<u64>, PgWireError> {
    let inner = text
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            PgWireError::Protocol(format!("malformed PostgreSQL BIGINT[] literal: '{text}'"))
        })?;
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in inner.split(',') {
        let trimmed = part.trim();
        let val = trimmed.parse::<i64>().map_err(|e| {
            PgWireError::Protocol(format!("invalid BIGINT[] element '{trimmed}': {e}"))
        })?;
        let uval = u64::try_from(val).map_err(|_| {
            PgWireError::Protocol(format!("negative BIGINT[] element {val} in '{text}'"))
        })?;
        out.push(uval);
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust Cryptographic Helpers (HMAC-SHA256, PBKDF2, SCRAM-SHA-256, MD5)
// ============================================================================

/// Compute RFC 2104 HMAC-SHA256 using `sha2::Sha256`.
#[must_use]
pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let digest = Sha256::digest(key);
        key_block[..32].copy_from_slice(&digest);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let out: [u8; 32] = outer.finalize().into();

    // Clear stack key copies.
    key_block.fill(0);
    ipad.fill(0);
    opad.fill(0);
    std::hint::black_box((&key_block, &ipad, &opad));
    out
}

/// Compute 32-byte RFC 2898 PBKDF2-HMAC-SHA256 (`Hi(password, salt, iterations)`).
#[must_use]
pub(crate) fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1u32.to_be_bytes());

    let mut u = hmac_sha256(password, &salt_block);
    let mut result = u;
    for _ in 1..iterations {
        u = hmac_sha256(password, &u);
        for (dst, src) in result.iter_mut().zip(u.iter()) {
            *dst ^= *src;
        }
    }
    result
}

/// Constant-time byte slice equality check.
#[must_use]
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Derive 32 uniform CSPRNG bytes from OS randomness via `Uuid::new_v4()` + SHA-256.
#[must_use]
pub(crate) fn csprng_bytes_32(domain: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(b"\0");
    for _ in 0..3 {
        hasher.update(Uuid::new_v4().as_bytes());
    }
    hasher.finalize().into()
}

/// Derive 16 uniform CSPRNG bytes from OS randomness via `Uuid::new_v4()` + SHA-256.
#[must_use]
pub(crate) fn csprng_bytes_16(domain: &[u8]) -> [u8; 16] {
    let full = csprng_bytes_32(domain);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

struct ScramClientState {
    password: String,
    client_nonce: String,
    client_first_bare: String,
    expected_server_signature: Option<[u8; 32]>,
}

impl ScramClientState {
    fn start(password: &str) -> (Self, String) {
        let nonce_bytes = csprng_bytes_32(b"kg-pg-scram-nonce");
        let client_nonce = base64_encode(&nonce_bytes[..24]);
        let client_first_bare = format!("n=,r={client_nonce}");
        let client_first = format!("n,,{client_first_bare}");
        (
            Self {
                password: password.to_owned(),
                client_nonce,
                client_first_bare,
                expected_server_signature: None,
            },
            client_first,
        )
    }

    fn handle_server_first(&mut self, server_first: &str) -> Result<String, PgWireError> {
        let mut full_nonce: Option<&str> = None;
        let mut salt_b64: Option<&str> = None;
        let mut iterations: Option<u32> = None;

        for attr in server_first.split(',') {
            let Some((key, val)) = attr.split_once('=') else {
                return Err(PgWireError::Auth(format!(
                    "malformed SCRAM server-first attribute: '{attr}'"
                )));
            };
            match key {
                "r" => full_nonce = Some(val),
                "s" => salt_b64 = Some(val),
                "i" => {
                    let iters = val.parse::<u32>().map_err(|_| {
                        PgWireError::Auth(format!("invalid SCRAM iteration count: '{val}'"))
                    })?;
                    iterations = Some(iters);
                }
                "m" => {
                    return Err(PgWireError::Auth(
                        "unsupported mandatory SCRAM extension in server-first".to_owned(),
                    ));
                }
                _ => {}
            }
        }

        let full_nonce = full_nonce
            .ok_or_else(|| PgWireError::Auth("SCRAM server-first missing nonce (r=)".to_owned()))?;
        if !full_nonce.starts_with(&self.client_nonce)
            || full_nonce.len() <= self.client_nonce.len()
        {
            return Err(PgWireError::Auth(
                "SCRAM server-first nonce failed client-prefix verification".to_owned(),
            ));
        }

        let salt_b64 = salt_b64
            .ok_or_else(|| PgWireError::Auth("SCRAM server-first missing salt (s=)".to_owned()))?;
        let salt = base64_decode(salt_b64)
            .map_err(|e| PgWireError::Auth(format!("invalid SCRAM base64 salt: {e}")))?;

        let iterations = iterations.ok_or_else(|| {
            PgWireError::Auth("SCRAM server-first missing iteration count (i=)".to_owned())
        })?;
        if iterations == 0 || iterations > MAX_SCRAM_ITERATIONS {
            return Err(PgWireError::Auth(format!(
                "SCRAM iteration count {iterations} outside safe range 1..={MAX_SCRAM_ITERATIONS}"
            )));
        }

        let salted_password = pbkdf2_hmac_sha256(self.password.as_bytes(), &salt, iterations);
        let client_key = hmac_sha256(&salted_password, b"Client Key");
        let stored_key: [u8; 32] = Sha256::digest(client_key).into();

        // GS2 header "n,," base64-encodes to "biws".
        let client_final_without_proof = format!("c=biws,r={full_nonce}");
        let auth_message = format!(
            "{},{},{}",
            self.client_first_bare, server_first, client_final_without_proof
        );

        let client_signature = hmac_sha256(&stored_key, auth_message.as_bytes());
        let mut client_proof = [0u8; 32];
        for i in 0..32 {
            client_proof[i] = client_key[i] ^ client_signature[i];
        }

        let server_key = hmac_sha256(&salted_password, b"Server Key");
        let server_signature = hmac_sha256(&server_key, auth_message.as_bytes());
        self.expected_server_signature = Some(server_signature);

        Ok(format!(
            "{client_final_without_proof},p={}",
            base64_encode(&client_proof)
        ))
    }

    fn verify_server_final(self, server_final: &str) -> Result<(), PgWireError> {
        let expected = self.expected_server_signature.ok_or_else(|| {
            PgWireError::Auth("SCRAM server-final arrived before server-first".to_owned())
        })?;
        let mut server_sig_b64: Option<&str> = None;
        for attr in server_final.split(',') {
            let Some((key, val)) = attr.split_once('=') else {
                return Err(PgWireError::Auth(format!(
                    "malformed SCRAM server-final attribute: '{attr}'"
                )));
            };
            match key {
                "v" => server_sig_b64 = Some(val),
                "e" => {
                    return Err(PgWireError::Auth(format!(
                        "SCRAM server rejected authentication: {val}"
                    )));
                }
                _ => {}
            }
        }
        let sig_b64 = server_sig_b64.ok_or_else(|| {
            PgWireError::Auth("SCRAM server-final missing verifier (v=)".to_owned())
        })?;
        let sig = base64_decode(sig_b64)
            .map_err(|e| PgWireError::Auth(format!("invalid SCRAM server verifier base64: {e}")))?;
        if !constant_time_eq(&sig, &expected) {
            return Err(PgWireError::Auth(
                "SCRAM server signature verification failed".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Compute PostgreSQL `md5` authentication response string (`"md5<hex>"`).
#[must_use]
fn pg_md5_password(user: &str, password: &str, salt: [u8; 4]) -> String {
    let mut inner_input = Vec::with_capacity(password.len() + user.len());
    inner_input.extend_from_slice(password.as_bytes());
    inner_input.extend_from_slice(user.as_bytes());
    let inner_hex = hex::encode(md5_digest(&inner_input));

    let mut outer_input = Vec::with_capacity(inner_hex.len() + 4);
    outer_input.extend_from_slice(inner_hex.as_bytes());
    outer_input.extend_from_slice(&salt);
    format!("md5{}", hex::encode(md5_digest(&outer_input)))
}

/// Pure-Rust RFC 1321 MD5 digest (used solely for PostgreSQL wire `md5` auth).
#[must_use]
fn md5_digest(input: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(input.len() + 72);
    padded.extend_from_slice(input);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0: u32 = 0x6745_2301;
    let mut b0: u32 = 0xefcd_ab89;
    let mut c0: u32 = 0x98ba_dcfe;
    let mut d0: u32 = 0x1032_5476;

    for chunk in padded.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }

        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

/// RFC 4648 standard Base64 encoder.
#[must_use]
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Strict RFC 4648 standard Base64 decoder.
fn base64_decode(input: &str) -> Result<Vec<u8>, &'static str> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("base64 length must be a multiple of 4");
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (chunk_idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !is_last) {
            return Err("invalid base64 padding");
        }
        let v0 = decode_b64_char(chunk[0])?;
        let v1 = decode_b64_char(chunk[1])?;
        let v2 = if pad >= 2 {
            0
        } else {
            decode_b64_char(chunk[2])?
        };
        let v3 = if pad >= 1 {
            0
        } else {
            decode_b64_char(chunk[3])?
        };
        let triple =
            (u32::from(v0) << 18) | (u32::from(v1) << 12) | (u32::from(v2) << 6) | u32::from(v3);
        out.push(((triple >> 16) & 0xff) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if pad == 0 {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

fn decode_b64_char(b: u8) -> Result<u8, &'static str> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err("invalid base64 character"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc1321_md5_and_pg_md5_vectors_match() {
        assert_eq!(
            hex::encode(md5_digest(b"")),
            "d41d8cd98f00b204e9800998ecf8427e"
        );
        assert_eq!(
            hex::encode(md5_digest(b"abc")),
            "900150983cd24fb0d6963f7d28e17f72"
        );
        assert_eq!(
            hex::encode(md5_digest(b"message digest")),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        // Verify deterministic PostgreSQL md5 password formatting.
        let pg_pw = pg_md5_password("kg_app", "secret", [0x11, 0x22, 0x33, 0x44]);
        assert!(pg_pw.starts_with("md5"));
        assert_eq!(pg_pw.len(), 35);
    }

    #[test]
    fn rfc4231_hmac_sha256_and_rfc7677_scram_vectors_match() {
        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex::encode(mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 7677 Section 3 SCRAM-SHA-256 test vector
        let salt = base64_decode("W22ZaJ0SNY7soEsUEjb6gQ==").unwrap();
        let salted = pbkdf2_hmac_sha256(b"pencil", &salt, 4096);
        let client_key = hmac_sha256(&salted, b"Client Key");
        let stored_key: [u8; 32] = Sha256::digest(client_key).into();
        let auth_msg = concat!(
            "n=user,r=rOprNGfwEbeRWgbNEkqO,",
            "r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0,",
            "s=W22ZaJ0SNY7soEsUEjb6gQ==,i=4096,",
            "c=biws,r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0"
        );
        let client_sig = hmac_sha256(&stored_key, auth_msg.as_bytes());
        let mut proof = [0u8; 32];
        for i in 0..32 {
            proof[i] = client_key[i] ^ client_sig[i];
        }
        assert_eq!(
            base64_encode(&proof),
            "dHzbZapWIk4jUhN+Ute9ytag9zjfMHgsqmmiz7AndVQ="
        );

        let server_key = hmac_sha256(&salted, b"Server Key");
        let server_sig = hmac_sha256(&server_key, auth_msg.as_bytes());
        assert_eq!(
            base64_encode(&server_sig),
            "6rriTRBi23WpRR/wtup+mMhUZUn/dB5nLTJRsjl95G4="
        );
    }

    #[test]
    fn base64_bytea_bigint_array_and_sqlstate_helpers_round_trip() {
        for raw in [b"".as_slice(), b"f", b"fo", b"foo", b"n,,", b"\x00\xff\x7f"] {
            let enc = base64_encode(raw);
            assert_eq!(base64_decode(&enc).unwrap(), raw);
        }
        assert_eq!(base64_encode(b"n,,"), "biws");
        assert!(base64_decode("abc").is_err());

        assert_eq!(
            decode_pg_bytea(b"\\xdeadbeef").unwrap(),
            vec![0xde, 0xad, 0xbe, 0xef]
        );
        assert_eq!(decode_pg_bytea(b"\\x").unwrap(), Vec::<u8>::new());
        assert_eq!(decode_pg_bytea(b"a\\\\\\000b").unwrap(), b"a\\\x00b");

        assert_eq!(format_pg_bigint_array(&[]), "{}");
        assert_eq!(format_pg_bigint_array(&[1, 2, 64]), "{1,2,64}");
        assert_eq!(parse_pg_bigint_array("{}").unwrap(), Vec::<u64>::new());
        assert_eq!(parse_pg_bigint_array("{1,2,64}").unwrap(), vec![1, 2, 64]);
        assert!(parse_pg_bigint_array("{-1}").is_err());

        let rls_err = PgServerError {
            severity: "ERROR".to_owned(),
            sqlstate: "42501".to_owned(),
            message: "new row violates row-level security policy".to_owned(),
            detail: None,
            hint: None,
            table: None,
            constraint: None,
        };
        assert!(rls_err.is_insufficient_privilege());
        assert!(!rls_err.is_unique_violation());
        assert!(!rls_err.is_retryable_tx_error());

        for (code, is_unique, is_serial, is_deadlock, is_retryable) in [
            ("23505", true, false, false, false),
            ("40001", false, true, false, true),
            ("40P01", false, false, true, true),
        ] {
            let err = PgServerError {
                severity: "ERROR".to_owned(),
                sqlstate: code.to_owned(),
                message: "test".to_owned(),
                detail: None,
                hint: None,
                table: None,
                constraint: None,
            };
            assert_eq!(err.is_unique_violation(), is_unique);
            assert_eq!(err.is_serialization_failure(), is_serial);
            assert_eq!(err.is_deadlock_detected(), is_deadlock);
            assert_eq!(err.is_retryable_tx_error(), is_retryable);
        }
    }

    #[test]
    fn tls_required_or_non_loopback_cleartext_fails_closed() {
        for mode in [
            PostgresTlsMode::Require,
            PostgresTlsMode::VerifyCa,
            PostgresTlsMode::VerifyFull,
        ] {
            let opts = PgConnectOptions {
                endpoint: PgEndpoint::Tcp {
                    host: "127.0.0.1".to_owned(),
                    port: 5432,
                },
                user: "kg_app".to_owned(),
                password: Some("secret".to_owned()),
                database: "kotogram".to_owned(),
                application_name: "test".to_owned(),
                tls_mode: mode,
                connect_timeout: Duration::from_secs(1),
                io_timeout: Duration::from_secs(1),
            };
            assert!(matches!(
                PgConn::connect(&opts),
                Err(PgWireError::TlsUnsupported(m)) if m == mode
            ));
        }

        let remote_disable = PgConnectOptions {
            endpoint: PgEndpoint::Tcp {
                host: "pg.kotogram.internal".to_owned(),
                port: 6432,
            },
            user: "kg_app".to_owned(),
            password: None,
            database: "kotogram".to_owned(),
            application_name: "test".to_owned(),
            tls_mode: PostgresTlsMode::Disable,
            connect_timeout: Duration::from_secs(1),
            io_timeout: Duration::from_secs(1),
        };
        assert!(matches!(
            PgConn::connect(&remote_disable),
            Err(PgWireError::TlsUnsupported(PostgresTlsMode::Disable))
        ));
    }
}
