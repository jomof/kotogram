use std::io::{self, Cursor, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, ValueEnum};
use kg_input::InputEngine;
use kg_rpc::http::MAX_HTTP_BODY_BYTES;
use kg_rpc::trust::constant_time_eq;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JsonRpcResponse, PackLoadError, RpcDispatcher,
    SessionEngine, SymbolicFixtureEngine, SystemClock, ERR_UNAUTHORIZED,
};
use kg_store::{EventStore, RedbEventStore};
use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

/// Exact byte-identical standalone `<kg-play>` ES module embedded at compile time.
pub const KG_PLAY_JS: &str = include_str!("../../../web/kg-play.js");

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8080;

const CSP_INDEX: &str = "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none';";

/// Standalone HTML shell served on `GET /`.
///
/// The server never echoes the configured auth token into unauthenticated HTML responses.
/// Callers supply the token either via `#token=...` (handled on initial load and `hashchange`,
/// scrubbed immediately from the URL via `history.replaceState`, and never sent to the server
/// in an HTTP request line) or via the inline token input; the shell stores it only in closure
/// memory and forwards it in the `X-Sidecar-Token` header on `POST /rpc`.
pub const STANDALONE_INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kotogram</title>
  <style>
    :root {
      color-scheme: light dark;
      --kg-bg: light-dark(#ffffff, #16181c);
      --kg-fg: light-dark(#1b1f24, #e9ebef);
      --kg-action: light-dark(#1a5fd0, #7db0ff);
      --kg-action-fg: light-dark(#ffffff, #0b1018);
      --kg-edge: color-mix(in oklab, var(--kg-fg) 62%, var(--kg-bg));
      --kg-hairline: color-mix(in oklab, var(--kg-fg) 20%, var(--kg-bg));
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      min-height: 100%;
      background: var(--kg-bg);
      color: var(--kg-fg);
      font: 400 1rem/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    .connect {
      max-width: 44rem;
      margin-inline: auto;
      padding: 1rem;
      border-bottom: 1px solid var(--kg-hairline);
      display: grid;
      grid-template-columns: 1fr auto;
      gap: .5rem;
      align-items: end;
    }
    .connect label { grid-column: 1 / -1; }
    .connect input {
      width: 100%;
      min-width: 0;
      min-height: max(44px, 2.75rem);
      padding: .25rem .625rem;
      color: var(--kg-fg);
      background: var(--kg-bg);
      border: 1px solid var(--kg-edge);
      border-radius: 4px;
      font: inherit;
    }
    .connect button {
      min-height: max(44px, 2.75rem);
      min-width: max(44px, 2.75rem);
      padding: .25rem .875rem;
      color: var(--kg-action-fg);
      background: var(--kg-action);
      border: 1px solid var(--kg-action);
      border-radius: 4px;
      font: inherit;
      cursor: pointer;
    }
    .connect :focus-visible { outline: 3px solid var(--kg-fg); outline-offset: 2px; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <form id="auth-form" class="connect">
    <label for="token-input">Token</label>
    <input id="token-input" type="password" autocomplete="off" spellcheck="false">
    <button id="connect-btn" type="submit">Connect</button>
  </form>
  <kg-play id="kotogram-play"></kg-play>
  <script type="module" src="/kg-play.js"></script>
  <script type="module">
    await customElements.whenDefined('kg-play');
    const kg = document.getElementById('kotogram-play');
    const form = document.getElementById('auth-form');
    const tokenInput = document.getElementById('token-input');

    function connect(rawToken) {
      const token = (rawToken || '').trim();
      if (!token) {
        kg.transport = null;
        form.hidden = false;
        return;
      }
      form.hidden = true;
      kg.transport = async (request) => {
        const res = await fetch('/rpc', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Sidecar-Token': token,
          },
          body: JSON.stringify(request),
        });
        if (res.status === 401) {
          kg.transport = null;
          form.hidden = false;
          throw new Error('Unauthorized');
        }
        const text = await res.text();
        if (!text) return null;
        return JSON.parse(text);
      };
    }

    function consumeTokenFromHash() {
      const hash = window.location.hash;
      if (!hash || hash === '#') return;
      const hashParams = new URLSearchParams(hash.startsWith('#') ? hash.slice(1) : hash);
      if (!hashParams.has('token')) return;
      const hashToken = (hashParams.get('token') || '').trim();
      hashParams.delete('token');
      const remaining = hashParams.toString();
      const cleanUrl =
        window.location.pathname +
        window.location.search +
        (remaining ? `#${remaining}` : '');
      history.replaceState(null, '', cleanUrl);
      if (hashToken) {
        connect(hashToken);
      }
    }

    consumeTokenFromHash();
    window.addEventListener('hashchange', consumeTokenFromHash);

    form.addEventListener('submit', (event) => {
      event.preventDefault();
      const value = tokenInput.value;
      tokenInput.value = '';
      connect(value);
    });
  </script>
</body>
</html>
"#;

/// Session engine backend for `kg rpc` and `kg serve`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum EngineKind {
    /// Real `CoreSessionEngine` wired to `kg-core`, `kg-grade`, and `kg-schedule`.
    #[default]
    Core,
    /// Legacy `SymbolicFixtureEngine` for backwards-compatible symbolic smoke tests.
    Symbolic,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Loopback IP address to bind (defaults to `127.0.0.1`; non-loopback is refused).
    #[arg(long, value_name = "IP", conflicts_with = "bind")]
    pub host: Option<String>,

    /// TCP port to bind on the loopback interface (defaults to `8080`; `0` picks an ephemeral port).
    #[arg(long, value_name = "PORT", conflicts_with = "bind")]
    pub port: Option<u16>,

    /// Explicit loopback `IP:PORT` socket address (conflicts with `--host` and `--port`).
    #[arg(long, value_name = "ADDR")]
    pub bind: Option<String>,

    /// Shared secret required on `POST /rpc` (falls back to `KG_SERVE_TOKEN`).
    #[arg(long, value_name = "TOKEN")]
    pub token: Option<String>,

    /// Path to the private `redb` learner state database (must be outside any Git repository).
    #[arg(
        long = "state-db",
        alias = "db",
        value_name = "PATH",
        conflicts_with = "in_memory",
        required_unless_present = "in_memory"
    )]
    pub state_db: Option<PathBuf>,

    /// Run against an ephemeral in-memory `redb` store (state is discarded on exit).
    #[arg(
        long,
        conflicts_with = "state_db",
        required_unless_present = "state_db"
    )]
    pub in_memory: bool,

    /// Local learner profile ID (defaults to `KOTOGRAM_PROFILE_ID` or `"local"`).
    #[arg(long, value_name = "ID")]
    pub profile: Option<String>,

    /// Session engine backend (`core` or `symbolic`).
    #[arg(long, value_enum, value_name = "ENGINE", default_value_t = EngineKind::Core)]
    pub engine: EngineKind,

    /// Path to a `kotogram-dev-preview/v1` JSON pack (requires `--engine core`).
    #[arg(long, value_name = "PATH")]
    pub pack: Option<PathBuf>,
}

/// Validated configuration for the standalone `kg serve` loopback HTTP server.
#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub bind_addr: SocketAddr,
    pub auth_token: String,
    pub profile_id: String,
}

impl ServeConfig {
    pub fn loopback(
        port: u16,
        auth_token: impl Into<String>,
        profile_id: impl Into<String>,
    ) -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            auth_token: auth_token.into(),
            profile_id: profile_id.into(),
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.bind_addr.ip().is_loopback() {
            bail!(
                "refusing non-loopback bind address {}; kg serve binds loopback only",
                self.bind_addr
            );
        }
        if self.auth_token.trim().is_empty() {
            bail!("refusing to start without a non-empty --token or KG_SERVE_TOKEN");
        }
        if self.profile_id.trim().is_empty() {
            bail!("--profile (or KOTOGRAM_PROFILE_ID) must not be empty");
        }
        Ok(())
    }
}

/// Running loopback HTTP server handle for `kg serve` (used by tests and callers).
pub struct ServeServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ServeServer {
    pub fn start<S, E, C>(
        config: ServeConfig,
        dispatcher: Arc<RpcDispatcher<S, E, C>>,
    ) -> Result<Self>
    where
        S: EventStore + 'static,
        E: SessionEngine + 'static,
        C: Clock + 'static,
    {
        let (server, addr, expected_token, auth) = bind_server(config)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::SeqCst) {
                match server.recv_timeout(Duration::from_millis(50)) {
                    Ok(Some(req)) => {
                        handle_http_request(req, &dispatcher, &auth, &expected_token);
                    }
                    Ok(None) => continue,
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            stop,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ServeServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn resolve_bind_addr(args: &ServeArgs) -> Result<SocketAddr> {
    let addr = if let Some(ref raw) = args.bind {
        raw.parse::<SocketAddr>().with_context(|| {
            format!("invalid --bind socket address '{raw}'; expected loopback IP:PORT")
        })?
    } else {
        let host = args.host.as_deref().unwrap_or(DEFAULT_HOST);
        let ip = host.parse::<IpAddr>().with_context(|| {
            format!("invalid --host IP address '{host}'; expected a loopback IP (127.0.0.1 or ::1)")
        })?;
        SocketAddr::new(ip, args.port.unwrap_or(DEFAULT_PORT))
    };
    if !addr.ip().is_loopback() {
        bail!("refusing non-loopback bind address {addr}; kg serve binds loopback only");
    }
    Ok(addr)
}

fn bind_server(config: ServeConfig) -> Result<(Server, SocketAddr, String, AuthContext)> {
    config.validate()?;
    let server = Server::http(config.bind_addr)
        .map_err(|err| anyhow::anyhow!("failed to bind {}: {err}", config.bind_addr))?;
    let addr = server
        .server_addr()
        .to_ip()
        .ok_or_else(|| anyhow::anyhow!("HTTP server did not report an IP socket address"))?;
    let expected_token = config.auth_token.trim().to_owned();
    let auth = AuthContext::new(config.profile_id.trim().to_owned());
    Ok((server, addr, expected_token, auth))
}

fn convert_line_with_input_engine(line: &str) -> String {
    let mut engine = InputEngine::default();
    for ch in line.chars() {
        engine.push_key(ch);
    }
    engine.enter().unwrap_or_default()
}

/// Loads a `kotogram-dev-preview/v1` pack into a [`CoreSessionEngine`] wired to `kg-input`.
pub fn load_pack_engine(pack_path: &Path) -> std::result::Result<CoreSessionEngine, PackLoadError> {
    CoreSessionEngine::from_preview_pack_path(pack_path)
        .map(|engine| engine.with_input_converter(convert_line_with_input_engine))
}

pub fn run(args: ServeArgs) -> Result<()> {
    let bind_addr = resolve_bind_addr(&args)?;
    let auth_token = match args.token {
        Some(token) => token,
        None => std::env::var("KG_SERVE_TOKEN").unwrap_or_default(),
    };
    let profile_id = match args.profile {
        Some(profile) => profile,
        None => std::env::var("KOTOGRAM_PROFILE_ID").unwrap_or_else(|_| "local".to_owned()),
    };

    let config = ServeConfig {
        bind_addr,
        auth_token,
        profile_id,
    };
    // Validate address, token, profile, and optional pack before touching disk for the learner DB.
    config.validate()?;
    let core_engine = match (args.engine, args.pack.as_deref()) {
        (EngineKind::Core, Some(pack_path)) => {
            Some(load_pack_engine(pack_path).map_err(|err| anyhow!("{}", err.static_message()))?)
        }
        (EngineKind::Core, None) => Some(CoreSessionEngine::default()),
        (EngineKind::Symbolic, Some(_)) => bail!("--pack requires --engine core"),
        (EngineKind::Symbolic, None) => None,
    };

    let store = if args.in_memory {
        RedbEventStore::in_memory()
            .map_err(|_| anyhow!("failed to initialize in-memory learner store"))?
    } else {
        let path = args
            .state_db
            .as_ref()
            .ok_or_else(|| anyhow!("must pass --state-db <PATH> or --in-memory"))?;
        RedbEventStore::open(path).map_err(|_| anyhow!("failed to open learner state database"))?
    };

    let (server, addr, expected_token, auth) = bind_server(config)?;
    match core_engine {
        Some(engine) => run_with_engine(&server, addr, store, engine, &auth, &expected_token),
        None => run_with_engine(
            &server,
            addr,
            store,
            SymbolicFixtureEngine,
            &auth,
            &expected_token,
        ),
    }
}

fn run_with_engine<E: SessionEngine>(
    server: &Server,
    addr: SocketAddr,
    store: RedbEventStore,
    engine: E,
    auth: &AuthContext,
    expected_token: &str,
) -> Result<()> {
    let dispatcher = RpcDispatcher::new(store, engine, SystemClock);

    // Emit only the bound URL; never print the auth token, DB path, or learner state.
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "http://{addr}").context("failed to write listening address")?;
    stdout.flush().context("failed to flush stdout")?;
    drop(stdout);

    while let Ok(req) = server.recv() {
        handle_http_request(req, &dispatcher, auth, expected_token);
    }
    Ok(())
}

fn handle_http_request<S, E, C>(
    req: Request,
    dispatcher: &RpcDispatcher<S, E, C>,
    auth: &AuthContext,
    expected_token: &str,
) where
    S: EventStore,
    E: SessionEngine,
    C: Clock,
{
    let path = req.url().split('?').next().unwrap_or("/");
    match (req.method(), path) {
        (&Method::Get, "/") => {
            let mut resp = text_response(
                200,
                "text/html; charset=utf-8",
                STANDALONE_INDEX_HTML.as_bytes().to_vec(),
            );
            add_header(&mut resp, "Content-Security-Policy", CSP_INDEX);
            let _ = req.respond(resp);
        }
        (&Method::Get, "/kg-play.js") => {
            let resp = text_response(
                200,
                "application/javascript; charset=utf-8",
                KG_PLAY_JS.as_bytes().to_vec(),
            );
            let _ = req.respond(resp);
        }
        (&Method::Get, "/health") => {
            let _ = req.respond(json_response(200, json!({ "ok": true }).to_string()));
        }
        (&Method::Post, "/rpc") => {
            handle_rpc_post(req, dispatcher, auth, expected_token);
        }
        (_, "/") | (_, "/kg-play.js") | (_, "/health") => {
            let _ = req.respond(json_response(
                405,
                json!({ "error": "Method Not Allowed" }).to_string(),
            ));
        }
        (_, "/rpc") => {
            let _ = req.respond(json_response(
                405,
                json!({ "error": "Method Not Allowed: /rpc requires POST" }).to_string(),
            ));
        }
        _ => {
            let _ = req.respond(json_response(
                404,
                json!({ "error": "Not Found" }).to_string(),
            ));
        }
    }
}

fn handle_rpc_post<S, E, C>(
    mut req: Request,
    dispatcher: &RpcDispatcher<S, E, C>,
    auth: &AuthContext,
    expected_token: &str,
) where
    S: EventStore,
    E: SessionEngine,
    C: Clock,
{
    if !validate_request_token(&req, expected_token) {
        let err = JsonRpcResponse::err(
            serde_json::Value::Null,
            ERR_UNAUTHORIZED,
            "Unauthorized: missing or invalid sidecar/bearer token",
            None,
        );
        let _ = req.respond(json_response(
            401,
            serde_json::to_string(&err).unwrap_or_default(),
        ));
        return;
    }

    if !is_valid_json_content_type(&req) {
        let _ = req.respond(json_response(
            415,
            json!({ "error": "Content-Type must be application/json" }).to_string(),
        ));
        return;
    }

    if let Some(len) = req.body_length() {
        if len > MAX_HTTP_BODY_BYTES {
            let _ = req.respond(json_response(
                413,
                json!({ "error": "request body exceeds maximum allowed size" }).to_string(),
            ));
            return;
        }
    }

    let mut limited = req.as_reader().take((MAX_HTTP_BODY_BYTES + 1) as u64);
    let mut body_bytes = Vec::new();
    if limited.read_to_end(&mut body_bytes).is_err() {
        let _ = req.respond(json_response(
            400,
            json!({ "error": "failed to read request body" }).to_string(),
        ));
        return;
    }
    if body_bytes.len() > MAX_HTTP_BODY_BYTES {
        let _ = req.respond(json_response(
            413,
            json!({ "error": "request body exceeds maximum allowed size" }).to_string(),
        ));
        return;
    }

    let raw = match String::from_utf8(body_bytes) {
        Ok(text) => text,
        Err(_) => {
            let _ = req.respond(json_response(
                400,
                json!({ "error": "request body must be valid UTF-8" }).to_string(),
            ));
            return;
        }
    };

    match dispatcher.handle_raw(auth, &raw) {
        Some(resp) => {
            let encoded = serde_json::to_string(&resp).unwrap_or_default();
            let _ = req.respond(json_response(200, encoded));
        }
        None => {
            let mut resp = Response::empty(StatusCode(204));
            add_security_headers(&mut resp);
            let _ = req.respond(resp);
        }
    }
}

fn validate_request_token(req: &Request, expected_token: &str) -> bool {
    let expected = expected_token.as_bytes();
    let sidecar_hdr = single_header_value(req, "x-sidecar-token");
    let auth_hdr = single_header_value(req, "authorization");

    if header_values(req, "x-sidecar-token").count() > 1
        || header_values(req, "authorization").count() > 1
    {
        return false;
    }

    let mut matched = false;
    if let Some(tok) = sidecar_hdr {
        if !constant_time_eq(tok.trim().as_bytes(), expected) {
            return false;
        }
        matched = true;
    }
    if let Some(raw_auth) = auth_hdr {
        let bearer = raw_auth
            .strip_prefix("Bearer ")
            .or_else(|| raw_auth.strip_prefix("bearer "));
        if let Some(tok) = bearer {
            if !constant_time_eq(tok.trim().as_bytes(), expected) {
                return false;
            }
            matched = true;
        } else {
            return false;
        }
    }
    matched
}

fn is_valid_json_content_type(req: &Request) -> bool {
    let mut values = header_values(req, "content-type");
    let ct = match values.next() {
        Some(value) => value,
        None => return false,
    };
    if values.next().is_some() {
        return false;
    }
    let mut parts = ct.split(';');
    let media_type = parts.next().unwrap_or("").trim();
    if !media_type.eq_ignore_ascii_case("application/json") {
        return false;
    }
    for param in parts {
        let trimmed = param.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (name, val) = match trimmed.split_once('=') {
            Some(pair) => pair,
            None => return false,
        };
        if !name.trim().eq_ignore_ascii_case("charset") {
            return false;
        }
        let unquoted = val.trim().trim_matches('"');
        if !unquoted.eq_ignore_ascii_case("utf-8") {
            return false;
        }
    }
    true
}

fn header_values<'a>(req: &'a Request, name: &'a str) -> impl Iterator<Item = &'a str> {
    req.headers()
        .iter()
        .filter(move |h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
        .map(|h| h.value.as_str())
}

fn single_header_value<'a>(req: &'a Request, name: &'a str) -> Option<&'a str> {
    let mut iter = header_values(req, name);
    let first = iter.next()?;
    if iter.next().is_some() {
        return None;
    }
    Some(first)
}

fn json_response(status: u16, body: String) -> Response<Cursor<Vec<u8>>> {
    text_response(status, "application/json; charset=utf-8", body.into_bytes())
}

fn text_response(status: u16, content_type: &str, body: Vec<u8>) -> Response<Cursor<Vec<u8>>> {
    let mut resp = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_chunked_threshold(usize::MAX);
    add_header(&mut resp, "Content-Type", content_type);
    add_security_headers(&mut resp);
    resp
}

fn add_security_headers<R: Read>(resp: &mut Response<R>) {
    add_header(resp, "X-Content-Type-Options", "nosniff");
    add_header(resp, "Cache-Control", "no-store");
    add_header(resp, "Referrer-Policy", "no-referrer");
    add_header(resp, "X-Frame-Options", "SAMEORIGIN");
}

fn add_header<R: Read>(resp: &mut Response<R>, name: &str, value: &str) {
    if let Ok(hdr) = Header::from_bytes(name.as_bytes(), value.as_bytes()) {
        resp.add_header(hdr);
    }
}
