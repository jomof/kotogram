use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use kg_store::EventStore;
use serde_json::json;
use thiserror::Error;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::dispatcher::RpcDispatcher;
use crate::engine::SessionEngine;
use crate::protocol::{ERR_UNAUTHORIZED, JsonRpcResponse};
use crate::trust::{AuthContext, Clock, constant_time_eq};

/// Maximum HTTP POST body accepted on `/rpc` (1 MiB).
pub const MAX_HTTP_BODY_BYTES: usize = 1024 * 1024;

#[derive(Debug, Error)]
pub enum HttpServerError {
    #[error("HTTP server refuses to start with an empty auth_token (fail-closed policy)")]
    EmptyAuthToken,

    #[error("HTTP server refuses non-loopback bind address {0} in local sketch mode")]
    NonLoopbackBind(SocketAddr),

    #[error("failed to bind HTTP server: {0}")]
    Bind(String),
}

/// Configuration for the loopback HTTP JSON-RPC 2.0 transport sketch (`kg serve`).
#[derive(Debug, Clone)]
pub struct HttpRpcConfig {
    /// Loopback bind address (use port `0` for ephemeral test binding).
    pub bind_addr: SocketAddr,
    /// Shared secret validated in constant time via `X-Sidecar-Token` or `Authorization: Bearer`.
    /// Must be non-empty (fail-closed).
    pub auth_token: String,
    /// Server-owned learner profile bound to this local HTTP instance.
    pub profile_id: String,
}

impl HttpRpcConfig {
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
}

/// Running loopback HTTP JSON-RPC 2.0 server handle with graceful shutdown.
pub struct HttpRpcServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl HttpRpcServer {
    /// Spawn the HTTP JSON-RPC 2.0 server on a background thread.
    pub fn start<S, E, C>(
        config: HttpRpcConfig,
        dispatcher: Arc<RpcDispatcher<S, E, C>>,
    ) -> Result<Self, HttpServerError>
    where
        S: EventStore + 'static,
        E: SessionEngine + 'static,
        C: Clock + 'static,
    {
        if config.auth_token.trim().is_empty() {
            return Err(HttpServerError::EmptyAuthToken);
        }
        if !config.bind_addr.ip().is_loopback() {
            return Err(HttpServerError::NonLoopbackBind(config.bind_addr));
        }

        let server =
            Server::http(config.bind_addr).map_err(|e| HttpServerError::Bind(e.to_string()))?;
        let addr = server.server_addr().to_ip().ok_or_else(|| {
            HttpServerError::Bind("server did not report an IP socket".to_owned())
        })?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let expected_token = config.auth_token;
        let auth = AuthContext::new(config.profile_id);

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
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HttpRpcServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_http_request<S, E, C>(
    mut req: Request,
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
        (&Method::Get, "/health") => {
            // Strictly non-sensitive health payload (zero private learner state).
            let body = json!({
                "status": "ok",
                "transport": "http-jsonrpc-2.0",
                "content_edition": dispatcher.engine().content_edition(),
            })
            .to_string();
            let _ = req.respond(json_response(200, body));
        }

        (&Method::Post, "/rpc") => {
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

            if let Some(ct) = header_value(&req, "content-type") {
                let media_type = ct.split(';').next().unwrap_or("").trim();
                if !media_type.eq_ignore_ascii_case("application/json") {
                    let _ = req.respond(json_response(
                        415,
                        json!({"error": "Content-Type must be application/json"}).to_string(),
                    ));
                    return;
                }
            }

            let mut limited = req.as_reader().take((MAX_HTTP_BODY_BYTES + 1) as u64);
            let mut body_bytes = Vec::new();
            if limited.read_to_end(&mut body_bytes).is_err() {
                let _ = req.respond(json_response(
                    400,
                    json!({"error": "failed to read request body"}).to_string(),
                ));
                return;
            }
            if body_bytes.len() > MAX_HTTP_BODY_BYTES {
                let _ = req.respond(json_response(
                    413,
                    json!({"error": "request body exceeds maximum allowed size"}).to_string(),
                ));
                return;
            }

            let raw = match String::from_utf8(body_bytes) {
                Ok(s) => s,
                Err(_) => {
                    let _ = req.respond(json_response(
                        400,
                        json!({"error": "request body must be valid UTF-8"}).to_string(),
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
                    let _ = req.respond(Response::empty(StatusCode(204)));
                }
            }
        }

        (_, "/rpc") => {
            // Never allow GET (or other methods) on /rpc so private learner reads always
            // traverse POST token auth.
            let _ = req.respond(json_response(
                405,
                json!({"error": "Method Not Allowed: /rpc requires POST"}).to_string(),
            ));
        }

        _ => {
            let _ = req.respond(json_response(
                404,
                json!({"error": "Not Found"}).to_string(),
            ));
        }
    }
}

fn validate_request_token(req: &Request, expected_token: &str) -> bool {
    if let Some(tok) = header_value(req, "x-sidecar-token")
        && constant_time_eq(tok.trim().as_bytes(), expected_token.as_bytes())
    {
        return true;
    }
    if let Some(auth_hdr) = header_value(req, "authorization")
        && let Some(bearer) = auth_hdr
            .strip_prefix("Bearer ")
            .or_else(|| auth_hdr.strip_prefix("bearer "))
        && constant_time_eq(bearer.trim().as_bytes(), expected_token.as_bytes())
    {
        return true;
    }
    false
}

fn header_value<'a>(req: &'a Request, name: &str) -> Option<&'a str> {
    req.headers()
        .iter()
        .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
        .map(|h| h.value.as_str())
}

fn json_response(status: u16, body: String) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut resp = Response::from_string(body).with_status_code(StatusCode(status));
    if let Ok(hdr) = Header::from_bytes("Content-Type", "application/json; charset=utf-8") {
        resp.add_header(hdr);
    }
    resp
}
