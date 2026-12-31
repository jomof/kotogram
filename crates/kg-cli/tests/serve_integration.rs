#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use kg_cli::serve::{ServeConfig, ServeServer, KG_PLAY_JS, STANDALONE_INDEX_HTML};
use kg_rpc::http::MAX_HTTP_BODY_BYTES;
use kg_rpc::{
    FixedClock, RpcDispatcher, SymbolicFixtureEngine, ERR_IDEMPOTENCY_PAYLOAD_MISMATCH,
    ERR_SESSION_REV_CONFLICT, ERR_UNAUTHORIZED,
};
use kg_store::RedbEventStore;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

struct ChildGuard(Child);

impl ChildGuard {
    fn stop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }

    fn stop_and_read_stderr(mut self) -> String {
        let stderr = self.0.stderr.take();
        self.stop();
        let mut buf = String::new();
        if let Some(mut pipe) = stderr {
            let _ = pipe.read_to_string(&mut buf);
        }
        buf
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

struct RawHttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl RawHttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn body_str(&self) -> &str {
        std::str::from_utf8(&self.body).expect("response body must be UTF-8")
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("response body must be valid JSON")
    }
}

fn send_raw_http(addr: SocketAddr, bytes: &[u8]) -> RawHttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect to loopback server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("set write timeout");
    stream.write_all(bytes).expect("write HTTP request");
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf);

    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing CRLFCRLF separator");
    let head = std::str::from_utf8(&buf[..split]).expect("HTTP headers must be ASCII/UTF-8");
    let raw_body = &buf[split + 4..];

    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("HTTP status line");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse::<u16>()
        .expect("numeric HTTP status code");

    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect();

    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let body = if is_chunked {
        decode_chunked(raw_body)
    } else {
        raw_body.to_vec()
    };

    RawHttpResponse {
        status,
        headers,
        body,
    }
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let Some(pos) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&data[..pos])
            .expect("chunk size ASCII")
            .split(';')
            .next()
            .unwrap()
            .trim();
        let size = usize::from_str_radix(size_str, 16).expect("hex chunk size");
        data = &data[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    out
}

fn http_get(addr: SocketAddr, path: &str) -> RawHttpResponse {
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    send_raw_http(addr, req.as_bytes())
}

fn http_post_json(
    addr: SocketAddr,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> RawHttpResponse {
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("Connection: close\r\n\r\n");
    let mut bytes = req.into_bytes();
    bytes.extend_from_slice(body);
    send_raw_http(addr, &bytes)
}

fn rpc_call(addr: SocketAddr, token: &str, id: u64, method: &str, params: Value) -> Value {
    let payload = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    })
    .to_string();
    let resp = http_post_json(
        addr,
        "/rpc",
        &[
            ("Content-Type", "application/json"),
            ("X-Sidecar-Token", token),
        ],
        payload.as_bytes(),
    );
    assert_eq!(
        resp.status,
        200,
        "unexpected status for {method}: {}",
        resp.body_str()
    );
    resp.json()
}

fn test_server(token: &str, profile: &str) -> ServeServer {
    let store = RedbEventStore::in_memory().expect("in-memory redb");
    let dispatcher = Arc::new(RpcDispatcher::new(
        store,
        SymbolicFixtureEngine,
        FixedClock::new(1_700_000_000_000),
    ));
    ServeServer::start(ServeConfig::loopback(0, token, profile), dispatcher)
        .expect("start ServeServer")
}

fn spawn_kg_serve(args: &[&str], env_vars: &[(&str, &str)]) -> (ChildGuard, SocketAddr, String) {
    let mut cmd = Command::new(kg_bin());
    cmd.arg("serve")
        .args(args)
        .env_remove("KG_SERVE_TOKEN")
        .env_remove("KOTOGRAM_PROFILE_ID")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn kg serve");
    let stdout = child.stdout.take().expect("stdout pipe");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let read_bytes = reader.read_line(&mut line).expect("read readiness URL");
    assert!(read_bytes > 0, "kg serve exited without printing a URL");
    let url = line.trim().to_owned();
    let host_port = url
        .strip_prefix("http://")
        .unwrap_or_else(|| panic!("expected http:// URL, got '{url}'"));
    let addr = host_port
        .parse::<SocketAddr>()
        .unwrap_or_else(|e| panic!("invalid SocketAddr '{host_port}': {e}"));
    (ChildGuard(child), addr, url)
}

#[test]
fn kg_play_js_is_byte_identical_across_web_sidecar_and_embedded_serve_asset() {
    let root = repo_root();
    let web_bytes = fs::read(root.join("web/kg-play.js")).expect("read web/kg-play.js");
    let sidecar_bytes = fs::read(root.join("sidecar/sidecars/kotogram/kg-play.js"))
        .expect("read sidecar/sidecars/kotogram/kg-play.js");

    assert!(!web_bytes.is_empty());
    assert_eq!(
        web_bytes, sidecar_bytes,
        "SC-05: sidecar kg-play.js must be byte-identical to web/kg-play.js"
    );
    assert_eq!(
        web_bytes,
        KG_PLAY_JS.as_bytes(),
        "SC-05: embedded kg serve asset must match web/kg-play.js"
    );

    let source = std::str::from_utf8(&web_bytes).expect("kg-play.js must be valid UTF-8");
    for forbidden in [
        "window.sidecar",
        "preload.js",
        "sidecar_sdk",
        "--muted-foreground",
        "--border",
        "--placeholder",
        "--vscode-",
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "\nimport ",
    ] {
        assert!(
            !source.contains(forbidden),
            "web/kg-play.js must not contain forbidden token '{forbidden}'"
        );
    }

    assert!(STANDALONE_INDEX_HTML.contains("<title>Kotogram</title>"));
    assert!(STANDALONE_INDEX_HTML
        .contains("window.addEventListener('hashchange', consumeTokenFromHash);"));
    assert!(STANDALONE_INDEX_HTML.contains("history.replaceState("));
    assert!(STANDALONE_INDEX_HTML.contains("hashParams.delete('token');"));
    for forbidden in [
        "window.sidecar",
        "preload.js",
        "--muted-foreground",
        "--border",
        "console.",
    ] {
        assert!(
            !STANDALONE_INDEX_HTML.contains(forbidden),
            "standalone GET / shell must not contain '{forbidden}'"
        );
    }
}

#[test]
fn serve_config_and_cli_fail_closed_on_non_loopback_empty_token_and_git_repo_db() {
    let store = RedbEventStore::in_memory().unwrap();
    let dispatcher = Arc::new(RpcDispatcher::new(
        store,
        SymbolicFixtureEngine,
        FixedClock::new(1_700_000_000_000),
    ));

    for bad_token in ["", "   ", "\t\n"] {
        let err = ServeServer::start(
            ServeConfig::loopback(0, bad_token, "local"),
            Arc::clone(&dispatcher),
        )
        .err()
        .expect("empty token must be rejected");
        assert!(err.to_string().contains("token"));
    }

    for bad_ip in [
        IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)),
        IpAddr::V6(Ipv6Addr::UNSPECIFIED),
    ] {
        let cfg = ServeConfig {
            bind_addr: SocketAddr::new(bad_ip, 0),
            auth_token: "valid-token".to_owned(),
            profile_id: "local".to_owned(),
        };
        let err = ServeServer::start(cfg, Arc::clone(&dispatcher))
            .err()
            .expect("non-loopback address must be rejected");
        assert!(err.to_string().contains("loopback"));
    }

    let tmp = TempDir::new().unwrap();
    let untouched_db = tmp.path().join("must-not-be-created.redb");

    // Missing token and blank env token must fail closed without creating the DB file.
    for env_tok in [None, Some("   ")] {
        let mut cmd = Command::new(kg_bin());
        cmd.args([
            "serve",
            "--state-db",
            untouched_db.to_str().unwrap(),
            "--port",
            "0",
        ])
        .env_remove("KG_SERVE_TOKEN")
        .stdin(Stdio::null());
        if let Some(tok) = env_tok {
            cmd.env("KG_SERVE_TOKEN", tok);
        }
        let out = cmd.output().expect("run kg serve without token");
        assert!(!out.status.success());
        assert!(!untouched_db.exists());
    }

    // Non-loopback host/bind and invalid hostname must fail closed without creating the DB file.
    for args in [
        vec![
            "serve",
            "--in-memory",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
            "--token",
            "tok",
        ],
        vec![
            "serve",
            "--in-memory",
            "--bind",
            "0.0.0.0:0",
            "--token",
            "tok",
        ],
        vec![
            "serve",
            "--in-memory",
            "--host",
            "192.0.2.5",
            "--port",
            "0",
            "--token",
            "tok",
        ],
        vec![
            "serve",
            "--in-memory",
            "--host",
            "::",
            "--port",
            "0",
            "--token",
            "tok",
        ],
        vec![
            "serve",
            "--in-memory",
            "--host",
            "example.com",
            "--port",
            "0",
            "--token",
            "tok",
        ],
        vec![
            "serve",
            "--in-memory",
            "--profile",
            "   ",
            "--port",
            "0",
            "--token",
            "tok",
        ],
        vec!["serve", "--port", "0", "--token", "tok"],
        vec![
            "serve",
            "--in-memory",
            "--engine",
            "bogus",
            "--port",
            "0",
            "--token",
            "tok",
        ],
    ] {
        let out = Command::new(kg_bin())
            .args(&args)
            .stdin(Stdio::null())
            .output()
            .expect("run kg serve with invalid args");
        assert!(!out.status.success(), "expected failure for args {args:?}");
    }

    // `--state-db` inside a Git repository must be refused without creating the file or leaking paths.
    let repo_root = TempDir::new().unwrap();
    let repo_dir = repo_root.path().join("secret-serve-git-repo");
    fs::create_dir_all(&repo_dir).unwrap();
    let init = Command::new("git")
        .args(["-C", repo_dir.to_str().unwrap(), "init", "-q"])
        .output()
        .expect("git init");
    assert!(init.status.success());
    let inside_db = repo_dir.join("private-secret.redb");
    let out_git = Command::new(kg_bin())
        .args([
            "serve",
            "--state-db",
            inside_db.to_str().unwrap(),
            "--port",
            "0",
            "--token",
            "valid-tok",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run kg serve inside git");
    assert!(!out_git.status.success());
    assert!(!inside_db.exists());
    let git_stderr = String::from_utf8_lossy(&out_git.stderr);
    assert!(!git_stderr.contains("secret-serve-git-repo"));
    assert!(!git_stderr.contains("valid-tok"));

    // Corrupt `--state-db` must also fail without leaking the path or auth token.
    let corrupt_db = tmp.path().join("secret-serve-corrupt.redb");
    fs::write(&corrupt_db, b"not a valid redb file").unwrap();
    let out_corrupt = Command::new(kg_bin())
        .args([
            "serve",
            "--state-db",
            corrupt_db.to_str().unwrap(),
            "--port",
            "0",
            "--token",
            "corrupt-tok",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run kg serve on corrupt redb");
    assert!(!out_corrupt.status.success());
    let corrupt_stderr = String::from_utf8_lossy(&out_corrupt.stderr);
    assert!(!corrupt_stderr.contains("secret-serve-corrupt"));
    assert!(!corrupt_stderr.contains("corrupt-tok"));
}

#[test]
fn serve_routes_auth_content_type_body_cap_and_no_sidecar_refs() {
    let token = "secret-serve-token-9f8e";
    let server = test_server(token, "learner-http");
    let addr = server.addr();

    let health = http_get(addr, "/health");
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({ "ok": true }));
    assert!(!health.body_str().contains("learner-http"));
    assert!(!health.body_str().contains(token));

    let index = http_get(addr, "/");
    assert_eq!(index.status, 200);
    assert_eq!(
        index.header("content-type"),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(index.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(index.header("cache-control"), Some("no-store"));
    assert_eq!(index.header("x-frame-options"), Some("SAMEORIGIN"));
    assert!(index.header("access-control-allow-origin").is_none());
    let html = index.body_str();
    assert!(html.contains("<title>Kotogram</title>"));
    assert!(html.contains("<kg-play"));
    assert!(html.contains("/kg-play.js"));
    assert!(html.contains("X-Sidecar-Token"));
    assert!(!html.contains("window.sidecar"));
    assert!(!html.contains("preload.js"));
    assert!(
        !html.contains(token),
        "unauthenticated GET / must never echo the configured auth token"
    );

    let js = http_get(addr, "/kg-play.js");
    assert_eq!(js.status, 200);
    assert_eq!(
        js.header("content-type"),
        Some("application/javascript; charset=utf-8")
    );
    let root = repo_root();
    let web_bytes = fs::read(root.join("web/kg-play.js")).unwrap();
    let sidecar_bytes = fs::read(root.join("sidecar/sidecars/kotogram/kg-play.js")).unwrap();
    assert!(
        js.body == web_bytes,
        "GET /kg-play.js length {} != web/kg-play.js length {}",
        js.body.len(),
        web_bytes.len()
    );
    assert!(
        js.body == sidecar_bytes,
        "GET /kg-play.js length {} != sidecar kg-play.js length {}",
        js.body.len(),
        sidecar_bytes.len()
    );

    assert_eq!(http_get(addr, "/rpc").status, 405);
    assert_eq!(http_get(addr, "/missing").status, 404);
    assert_eq!(http_post_json(addr, "/health", &[], b"{}").status, 405);

    let summary_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "profile.summary",
        "params": {}
    })
    .to_string();

    // Missing, wrong, duplicate, or conflicting tokens must fail with 401.
    for hdrs in [
        vec![("Content-Type", "application/json")],
        vec![
            ("Content-Type", "application/json"),
            ("X-Sidecar-Token", "wrong"),
        ],
        vec![
            ("Content-Type", "application/json"),
            ("Authorization", "Basic abc"),
        ],
        vec![
            ("Content-Type", "application/json"),
            ("X-Sidecar-Token", token),
            ("X-Sidecar-Token", "wrong"),
        ],
        vec![
            ("Content-Type", "application/json"),
            ("X-Sidecar-Token", token),
            ("Authorization", "Bearer wrong"),
        ],
    ] {
        let resp = http_post_json(addr, "/rpc", &hdrs, summary_body.as_bytes());
        assert_eq!(resp.status, 401, "expected 401 for headers {hdrs:?}");
        assert_eq!(resp.json()["error"]["code"], ERR_UNAUTHORIZED);
    }

    // Both X-Sidecar-Token and Authorization: Bearer are accepted.
    let bearer = http_post_json(
        addr,
        "/rpc",
        &[
            ("Content-Type", "application/json; charset=utf-8"),
            ("Authorization", &format!("Bearer {token}")),
        ],
        summary_body.as_bytes(),
    );
    assert_eq!(bearer.status, 200);
    assert_eq!(bearer.json()["result"]["profile_id"], "learner-http");

    // Content-Type must be exact application/json (with optional charset=utf-8).
    for hdrs in [
        vec![("X-Sidecar-Token", token)],
        vec![("X-Sidecar-Token", token), ("Content-Type", "text/plain")],
        vec![
            ("X-Sidecar-Token", token),
            ("Content-Type", "application/problem+json"),
        ],
        vec![
            ("X-Sidecar-Token", token),
            ("Content-Type", "application/json; charset=utf-16"),
        ],
        vec![
            ("X-Sidecar-Token", token),
            ("Content-Type", "application/json"),
            ("Content-Type", "text/plain"),
        ],
    ] {
        let resp = http_post_json(addr, "/rpc", &hdrs, summary_body.as_bytes());
        assert_eq!(resp.status, 415, "expected 415 for headers {hdrs:?}");
    }

    // Invalid UTF-8 returns 400.
    let bad_utf8 = http_post_json(
        addr,
        "/rpc",
        &[
            ("Content-Type", "application/json"),
            ("X-Sidecar-Token", token),
        ],
        &[0xff, 0xfe, 0xfd],
    );
    assert_eq!(bad_utf8.status, 400);

    // Oversized Content-Length (> 1 MiB) returns 413 without buffering the full body.
    let oversized_len = MAX_HTTP_BODY_BYTES + 1;
    let oversized_hdr = format!(
        "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Sidecar-Token: {token}\r\nContent-Length: {oversized_len}\r\nConnection: close\r\n\r\n"
    );
    let oversized = send_raw_http(addr, oversized_hdr.as_bytes());
    assert_eq!(oversized.status, 413);

    // Oversized chunked body (> 1 MiB) also returns 413.
    let chunk_payload = vec![b' '; MAX_HTTP_BODY_BYTES + 16];
    let mut chunked_req = format!(
        "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Sidecar-Token: {token}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
        chunk_payload.len()
    )
    .into_bytes();
    chunked_req.extend_from_slice(&chunk_payload);
    chunked_req.extend_from_slice(b"\r\n0\r\n\r\n");
    let chunked_resp = send_raw_http(addr, &chunked_req);
    assert_eq!(chunked_resp.status, 413);

    server.shutdown();
}

#[test]
fn serve_rpc_roundtrip_idempotency_and_stale_rev_conflict() {
    let token = "roundtrip-tok";
    let server = test_server(token, "learner-rt");
    let addr = server.addr();

    let resume0 = rpc_call(
        addr,
        token,
        1,
        "session.resume",
        json!({ "session_id": "s1" }),
    );
    assert_eq!(resume0["result"]["session_rev"], 0);
    assert!(resume0["result"]["active_prompt"].is_null());

    let next = rpc_call(
        addr,
        token,
        2,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    );
    assert_eq!(next["result"]["session_rev"], 1);

    let apply_req_id = Uuid::new_v4();
    let apply1 = rpc_call(
        addr,
        token,
        3,
        "attempt.apply",
        json!({
            "request_id": apply_req_id,
            "session_rev": 1,
            "session_id": "s1",
            "input": "tok_a"
        }),
    );
    assert_eq!(apply1["result"]["accepted"], true);
    assert_eq!(apply1["result"]["session_rev"], 2);
    assert_eq!(apply1["result"]["idempotent_replay"], false);

    // Replaying exact request_id returns cached response without advancing session_rev.
    let replay = rpc_call(
        addr,
        token,
        4,
        "attempt.apply",
        json!({
            "request_id": apply_req_id,
            "session_rev": 1,
            "session_id": "s1",
            "input": "tok_a"
        }),
    );
    assert_eq!(replay["result"]["idempotent_replay"], true);
    assert_eq!(replay["result"]["session_rev"], 2);

    // Reusing request_id with mutated payload fails with -32002.
    let mismatch = rpc_call(
        addr,
        token,
        5,
        "attempt.apply",
        json!({
            "request_id": apply_req_id,
            "session_rev": 1,
            "session_id": "s1",
            "input": "tok_tamper"
        }),
    );
    assert_eq!(mismatch["error"]["code"], ERR_IDEMPOTENCY_PAYLOAD_MISMATCH);

    // Fresh request_id with stale session_rev fails with -32001.
    let stale = rpc_call(
        addr,
        token,
        6,
        "attempt.apply",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "tok_b"
        }),
    );
    assert_eq!(stale["error"]["code"], ERR_SESSION_REV_CONFLICT);

    let apply2 = rpc_call(
        addr,
        token,
        7,
        "attempt.apply",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "input": "tok_b"
        }),
    );
    assert_eq!(apply2["result"]["ready_to_submit"], true);
    assert_eq!(apply2["result"]["session_rev"], 3);

    let submit = rpc_call(
        addr,
        token,
        8,
        "attempt.submit",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1"
        }),
    );
    assert_eq!(submit["result"]["completed"], true);
    assert_eq!(submit["result"]["session_rev"], 4);

    let summary = rpc_call(addr, token, 9, "profile.summary", json!({}));
    assert_eq!(summary["result"]["total_prompts_completed"], 1);

    server.shutdown();
}

#[test]
fn kg_serve_cli_in_memory_and_state_db_restart_persistence() {
    let env_tok = "env-secret-tok-123";
    let (mut child, addr, url) = spawn_kg_serve(
        &["--in-memory", "--port", "0", "--profile", "cli-serve-user"],
        &[("KG_SERVE_TOKEN", env_tok)],
    );
    assert!(addr.ip().is_loopback());
    assert!(
        !url.contains(env_tok),
        "stdout URL must never contain token"
    );
    assert_eq!(http_get(addr, "/health").json(), json!({ "ok": true }));
    let served_js = http_get(addr, "/kg-play.js");
    assert!(
        served_js.body == KG_PLAY_JS.as_bytes(),
        "CLI GET /kg-play.js length {} != embedded length {}",
        served_js.body.len(),
        KG_PLAY_JS.len()
    );
    let summary = rpc_call(addr, env_tok, 1, "profile.summary", json!({}));
    assert_eq!(summary["result"]["profile_id"], "cli-serve-user");
    child.stop();

    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("learner.redb");
    let db_arg = db_path.to_str().unwrap();

    let (mut first, addr1, _) = spawn_kg_serve(
        &[
            "--db",
            db_arg,
            "--port",
            "0",
            "--token",
            "persist-tok",
            "--profile",
            "p-user",
        ],
        &[],
    );
    let next = rpc_call(
        addr1,
        "persist-tok",
        1,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s-persist" }),
    );
    assert_eq!(next["result"]["session_rev"], 1);
    first.stop();

    let (second, addr2, _) = spawn_kg_serve(
        &[
            "--state-db",
            db_arg,
            "--port",
            "0",
            "--token",
            "persist-tok",
            "--profile",
            "p-user",
        ],
        &[],
    );
    let resume = rpc_call(
        addr2,
        "persist-tok",
        2,
        "session.resume",
        json!({ "session_id": "s-persist" }),
    );
    assert_eq!(resume["result"]["session_rev"], 1);
    assert!(!resume["result"]["active_prompt"].is_null());
    assert!(second.stop_and_read_stderr().is_empty());
}

const FORBIDDEN_PRE_CLOSE_KEYS: &[&str] = &[
    "prompt_id",
    "slot_count",
    "display_mask",
    "target_lp_ids",
    "lp_id",
    "lp_ids",
    "matched_slot",
    "slot_id",
    "slot_ids",
    "hint_target_slot",
    "hint_target_lp",
    "recorded_evidence",
    "recorded_evidence_count",
    "closure_evidence",
    "answer_key",
    "expected_token",
    "expected_tokens",
    "lattice_id",
    "answer_glosses",
    "tried_attempts",
    "attempt_diffs",
];

const CORE_PRE_CLOSE_SECRETS: &[&str] = &[
    "sym.prompt.n5.copula_01",
    "sym.prompt.n5.conj_pair_01",
    "sym.lp.n5.copula_01",
    "sym.lp.n5.topic_01",
    "sym.lp.n5.time_01",
    "sym.lp.n5.polite_past_01",
    "sym.lp.n5.plain_past_01",
    "sym.lp.n5.godan_mu_01",
    "sym.lp.n5.noun_01",
    "sym.lp.n5.obj_marker_01",
    "HINT:SLOT=",
    "kg_core_v1",
    "[___]",
];

fn assert_no_forbidden_keys(value: &Value, label: &str) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                    "forbidden pre-close key '{k}' in {label}: {value}"
                );
                assert_no_forbidden_keys(v, label);
            }
        }
        Value::Array(items) => {
            for item in items {
                assert_no_forbidden_keys(item, label);
            }
        }
        _ => {}
    }
}

fn assert_pre_close_clean(result: &Value, extra_secrets: &[&str], label: &str) {
    assert_no_forbidden_keys(result, label);
    let raw = serde_json::to_string(result).unwrap();
    for needle in CORE_PRE_CLOSE_SECRETS.iter().chain(extra_secrets.iter()) {
        assert!(
            !raw.contains(needle),
            "forbidden pre-close substring '{needle}' leaked in {label}: {raw}"
        );
    }
}

#[test]
fn kg_serve_defaults_to_core_engine_with_restart_and_zero_leaks() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("serve_core.redb");
    let db_arg = db_path.to_str().unwrap();
    let tok = "serve-core-tok";

    // Process 1 (default engine, no `--engine` flag): session.next -> attempt.apply.
    let (p1, addr1, _) = spawn_kg_serve(
        &[
            "--db",
            db_arg,
            "--port",
            "0",
            "--token",
            tok,
            "--profile",
            "serve-core-user",
        ],
        &[],
    );
    let next1 = rpc_call(
        addr1,
        tok,
        1,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s-http-1" }),
    );
    assert_eq!(next1["result"]["prompt"]["cue_code"], "[SYM:N5:001]");
    assert_eq!(next1["result"]["symbolic_fixture"], true);
    assert_eq!(next1["result"]["rubric_points"], 0);
    assert_pre_close_clean(
        &next1["result"],
        &[
            "sym_topic_a",
            "SYM_TOPIC_A",
            "sym_copula_polite",
            "SYM_COPULA_POLITE",
        ],
        "serve core next1",
    );

    let apply1 = rpc_call(
        addr1,
        tok,
        2,
        "attempt.apply",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s-http-1",
            "input": "sym_copula_polite"
        }),
    );
    assert_eq!(apply1["result"]["accepted"], true);
    assert_eq!(
        apply1["result"]["placed_fragments"],
        json!(["SYM_COPULA_POLITE"])
    );
    assert_eq!(
        apply1["result"]["collapsed_partial"],
        "___SYM_COPULA_POLITE"
    );
    assert_pre_close_clean(
        &apply1["result"],
        &["sym_topic_a", "SYM_TOPIC_A"],
        "serve core apply1",
    );
    assert!(p1.stop_and_read_stderr().is_empty());

    // Process 2 (restart, no `--engine` flag): resume -> submit -> next -> register mismatch -> give_up.
    let (p2, addr2, _) = spawn_kg_serve(
        &[
            "--state-db",
            db_arg,
            "--port",
            "0",
            "--token",
            tok,
            "--profile",
            "serve-core-user",
        ],
        &[],
    );
    let resume1 = rpc_call(
        addr2,
        tok,
        3,
        "session.resume",
        json!({ "session_id": "s-http-1" }),
    );
    assert_eq!(resume1["result"]["session_rev"], 2);
    assert_eq!(
        resume1["result"]["active_prompt"]["placed_fragments"],
        json!(["SYM_COPULA_POLITE"])
    );
    assert_eq!(
        resume1["result"]["active_prompt"]["collapsed_partial"],
        "___SYM_COPULA_POLITE"
    );
    assert_eq!(
        resume1["result"]["active_prompt"]["locked_register"],
        "polite"
    );
    assert_pre_close_clean(
        &resume1["result"],
        &["sym_topic_a", "SYM_TOPIC_A"],
        "serve core resume1",
    );

    let submit = rpc_call(
        addr2,
        tok,
        4,
        "attempt.submit",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s-http-1",
            "input": "sym_topic_a"
        }),
    );
    assert_eq!(submit["result"]["completed"], true);
    assert_eq!(submit["result"]["prompt_id"], "sym.prompt.n5.copula_01");
    assert_eq!(submit["result"]["one_shot_complete"], false);
    assert_eq!(submit["result"]["iterative_partial_credit"], true);
    assert_eq!(submit["result"]["credit_bps"], 7_000);
    assert_eq!(
        submit["result"]["completed_sentence"],
        "SYM_TOPIC_A SYM_COPULA_POLITE"
    );

    let next2 = rpc_call(
        addr2,
        tok,
        5,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s-http-1" }),
    );
    assert_eq!(next2["result"]["prompt"]["cue_code"], "[SYM:N5:002]");
    assert_eq!(next2["result"]["prompt"]["required_register"], "polite");
    assert_pre_close_clean(
        &next2["result"],
        &["sym_time_past", "sym_obj_bound", "sym_pred_polite_past"],
        "serve core next2",
    );

    let mismatch = rpc_call(
        addr2,
        tok,
        6,
        "attempt.apply",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s-http-1",
            "input": "sym_pred_plain_past"
        }),
    );
    assert_eq!(mismatch["result"]["accepted"], false);
    assert_eq!(
        mismatch["result"]["feedback_code"],
        "REJECT_REGISTER_MISMATCH"
    );
    assert_pre_close_clean(
        &mismatch["result"],
        &["sym_time_past", "sym_obj_bound", "sym_pred_polite_past"],
        "serve core mismatch",
    );

    let give_up = rpc_call(
        addr2,
        tok,
        7,
        "session.give_up",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s-http-1" }),
    );
    assert_eq!(give_up["result"]["given_up"], true);
    assert_eq!(give_up["result"]["prompt_id"], "sym.prompt.n5.conj_pair_01");
    assert!(p2.stop_and_read_stderr().is_empty());

    // Process 3 (restart, no `--engine` flag): session.resume + FSRS-7 scheduler summary.
    let (p3, addr3, _) = spawn_kg_serve(
        &[
            "--state-db",
            db_arg,
            "--port",
            "0",
            "--token",
            tok,
            "--profile",
            "serve-core-user",
        ],
        &[],
    );
    let resume2 = rpc_call(
        addr3,
        tok,
        8,
        "session.resume",
        json!({ "session_id": "s-http-1" }),
    );
    assert!(resume2["result"]["active_prompt"].is_null());
    assert_eq!(resume2["result"]["prompts_completed"], 1);
    assert_eq!(resume2["result"]["given_up_count"], 1);

    let summary = rpc_call(addr3, tok, 9, "profile.summary", json!({}));
    assert_eq!(summary["result"]["scheduler"]["arm"], "fsrs7");
    // D44: clean iterative partial enters both `copula_01` and `topic_01` into FSRS-7 (`Hard(2)`)
    // alongside `polite_past_01` (`unaided_error` -> `Again(1)`), yielding 3 tracked LPs.
    assert_eq!(summary["result"]["scheduler"]["tracked_lp_count"], 3);
    assert_eq!(
        summary["result"]["lp_evidence"]["sym.lp.n5.topic_01"]["unaided_correct"],
        1
    );
    assert_eq!(summary["result"]["total_prompts_completed"], 1);
    assert!(p3.stop_and_read_stderr().is_empty());

    // Explicit `--engine symbolic` keeps legacy symbolic fixture engine accessible.
    let (sym_srv, sym_addr, _) = spawn_kg_serve(
        &[
            "--in-memory",
            "--engine",
            "symbolic",
            "--port",
            "0",
            "--token",
            tok,
        ],
        &[],
    );
    let sym_next = rpc_call(
        sym_addr,
        tok,
        1,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s-sym" }),
    );
    assert_eq!(sym_next["result"]["prompt"]["cue_code"], "SYMBOLIC_CUE_001");
    let sym_done = rpc_call(
        sym_addr,
        tok,
        2,
        "attempt.submit",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s-sym",
            "input": "tok_a tok_b"
        }),
    );
    assert_eq!(sym_done["result"]["completed"], true);
    let sym_summary = rpc_call(sym_addr, tok, 3, "profile.summary", json!({}));
    assert!(sym_summary["result"].get("scheduler").is_none());
    assert!(sym_srv.stop_and_read_stderr().is_empty());

    // Explicit `--engine core` matches default behavior.
    let (core_srv, core_addr, _) = spawn_kg_serve(
        &[
            "--in-memory",
            "--engine",
            "core",
            "--port",
            "0",
            "--token",
            tok,
        ],
        &[],
    );
    let core_next = rpc_call(
        core_addr,
        tok,
        1,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s-core-exp" }),
    );
    assert_eq!(core_next["result"]["prompt"]["cue_code"], "[SYM:N5:001]");
    assert!(core_srv.stop_and_read_stderr().is_empty());
}
