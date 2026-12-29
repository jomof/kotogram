#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use kg_cli::serve::{KG_PLAY_JS, KG_WASM_BYTES, STANDALONE_INDEX_HTML};
use kg_rpc::{
    ERR_INVALID_PARAMS, METHOD_SESSION_FLUSH_BATCH, METHOD_SESSION_PREFETCH_BATCH,
    METHOD_SESSION_RESUME,
};
use serde_json::{json, Value};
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
    let head = std::str::from_utf8(&buf[..split]).expect("HTTP headers must be UTF-8");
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

    RawHttpResponse {
        status,
        headers,
        body: raw_body.to_vec(),
    }
}

fn http_request(addr: SocketAddr, method: &str, path: &str) -> RawHttpResponse {
    let req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    send_raw_http(addr, req.as_bytes())
}

fn rpc_post(addr: SocketAddr, token: &str, id: u64, method: &str, params: Value) -> Value {
    let body = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    })
    .to_string();
    let req = format!(
        "POST /rpc HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nX-Sidecar-Token: {token}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let resp = send_raw_http(addr, req.as_bytes());
    assert_eq!(
        resp.status,
        200,
        "unexpected HTTP status: {}",
        resp.body_str()
    );
    resp.json()
}

fn spawn_kg_serve(args: &[&str]) -> (ChildGuard, SocketAddr) {
    let mut cmd = Command::new(kg_bin());
    cmd.arg("serve")
        .args(args)
        .env_remove("KG_SERVE_TOKEN")
        .env_remove("KOTOGRAM_PROFILE_ID")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn kg serve");
    let stdout = child.stdout.take().expect("stdout pipe");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let read_bytes = reader.read_line(&mut line).expect("read readiness URL");
    assert!(read_bytes > 0, "kg serve exited without printing a URL");
    let addr = line
        .trim()
        .strip_prefix("http://")
        .expect("http:// readiness URL")
        .parse::<SocketAddr>()
        .expect("valid SocketAddr");
    (ChildGuard(child), addr)
}

#[test]
fn sc05_byte_identity_and_sidecar_packaging_for_js_and_wasm() {
    let root = repo_root();
    let web_js = fs::read(root.join("web/kg-play.js")).expect("read web/kg-play.js");
    let sidecar_js = fs::read(root.join("sidecar/sidecars/kotogram/kg-play.js"))
        .expect("read sidecar kg-play.js");
    assert_eq!(
        web_js, sidecar_js,
        "SC-05: kg-play.js must be byte-identical"
    );
    assert_eq!(
        web_js,
        KG_PLAY_JS.as_bytes(),
        "SC-05: serve.rs KG_PLAY_JS must be byte-identical"
    );

    let web_wasm = fs::read(root.join("web/kg-wasm-bridge.wasm")).expect("read web wasm");
    let sidecar_wasm = fs::read(root.join("sidecar/sidecars/kotogram/kg-wasm-bridge.wasm"))
        .expect("read sidecar wasm");
    assert!(
        web_wasm.starts_with(b"\0asm\x01\0\0\0"),
        "invalid WASM header"
    );
    assert_eq!(
        web_wasm, sidecar_wasm,
        "SC-05: sidecar kg-wasm-bridge.wasm must be byte-identical to web/kg-wasm-bridge.wasm"
    );
    assert_eq!(
        web_wasm, KG_WASM_BYTES,
        "SC-05: serve.rs KG_WASM_BYTES must be byte-identical to web/kg-wasm-bridge.wasm"
    );

    let install_sh = fs::read_to_string(root.join("sidecar/install.sh")).expect("read install.sh");
    let wasm_pos = install_sh
        .find("kg-wasm-bridge.wasm")
        .expect("install.sh must copy kg-wasm-bridge.wasm");
    let stamp_pos = install_sh
        .find(".sidecar.json.tmp")
        .expect("install.sh must stamp sidecar.json last");
    assert!(
        wasm_pos < stamp_pos,
        "install.sh must copy kg-wasm-bridge.wasm before stamping sidecar.json"
    );

    let main_mjs =
        fs::read_to_string(root.join("sidecar/sidecars/kotogram/main.mjs")).expect("read main.mjs");
    assert!(main_mjs.contains("readFileSync(join(__dirname, 'kg-wasm-bridge.wasm'))"));
    assert!(main_mjs.contains("'/kg-wasm-bridge.wasm'"));
    assert!(main_mjs.contains("application/wasm"));

    let sidecar_json: Value = serde_json::from_str(
        &fs::read_to_string(root.join("sidecar/sidecars/kotogram/sidecar.json"))
            .expect("read sidecar.json"),
    )
    .expect("valid sidecar.json");
    let sandbox = sidecar_json["sandbox"].as_object().expect("sandbox object");
    let keys: BTreeSet<&str> = sandbox.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        BTreeSet::from([
            "allowed_http_hosts",
            "allowed_rpcs",
            "read_only_paths",
            "read_write_paths",
        ])
    );
    for key in keys {
        assert!(sandbox[key].as_array().unwrap().is_empty());
    }
}

#[test]
fn gap09_purity_and_opus_sync_status_copy_contracts() {
    let root = repo_root();
    let raw_js = fs::read_to_string(root.join("web/kg-play.js")).expect("read web/kg-play.js");

    // GAP-09: forbidden tokens must NOT appear anywhere in web/kg-play.js (not even in comments).
    for forbidden in [
        "window.sidecar",
        "preload.js",
        "sidecar_sdk",
        "ANTIGRAVITY_",
        "agentapi",
        "--muted-foreground",
        "--border",
        "--placeholder",
        "--vscode-",
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "setHTMLUnsafe",
        "dangerouslySetInnerHTML",
        "eval(",
        "new Function",
        ".style.",
        "Math.random",
        "import ",
        "import{",
        "import(",
        "import.meta",
        " from '",
        " from \"",
        "fetch(",
        "XMLHttpRequest",
        "new WebSocket",
        "new EventSource",
        "new Worker",
        "new SharedWorker",
        "new URL(",
        "window.location",
        "document.location",
        "location.href",
        "location.origin",
        "@import",
        "url(",
        "<link",
        "<script",
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "document.cookie",
        "caches.",
        "sentence_production:",
        "mixed_interleaved",
        "session.set_mode",
        "radiogroup",
        "Stop here",
    ] {
        assert!(
            !raw_js.contains(forbidden),
            "GAP-09 raw source ban violated for '{forbidden}' in web/kg-play.js"
        );
    }

    // No Braille spinner U+2800..U+28FF or control characters (\r, ESC).
    assert!(
        !raw_js
            .chars()
            .any(|c| ('\u{2800}'..='\u{28FF}').contains(&c)),
        "web/kg-play.js must not contain Braille spinner characters"
    );
    assert!(!raw_js.contains('\r') && !raw_js.contains('\x1b'));

    // Exact opus-5.6-medium sync status copy + uxdesign-d19-sync live region findings.
    for required_copy in [
        "text: 'Saved'",
        "accessibleText: 'Your answers are saved.'",
        "text: 'Saving'",
        "accessibleText: 'Saving your answers.'",
        "text: 'Kept until reconnected'",
        "accessibleText: 'Your answers are kept here and will be saved when the connection returns.'",
        "accessibleTextMemoryOnly:\n      'Your answers are kept here while this page stays open. They will be saved when the connection returns.'",
        "SAVING_LABEL_DELAY_MS = 1000",
        "part: 'sync'",
        "'aria-live': 'polite'",
        "className: 'sr'",
    ] {
        assert!(
            raw_js.contains(required_copy),
            "web/kg-play.js missing required sync status contract '{required_copy}'"
        );
    }

    // STANDALONE_INDEX_HTML and sidecar/index.html must contain zero `console.` and wire wasmBridge + outboxStore.
    let sidecar_html = fs::read_to_string(root.join("sidecar/sidecars/kotogram/index.html"))
        .expect("read sidecar index.html");
    for (label, html) in [
        ("STANDALONE_INDEX_HTML", STANDALONE_INDEX_HTML),
        ("sidecar/index.html", sidecar_html.as_str()),
    ] {
        assert!(
            !html.contains("console."),
            "{label} must contain ZERO console.* calls"
        );
        assert!(
            html.contains("kg.wasmBridge"),
            "{label} must attach kg.wasmBridge"
        );
        assert!(
            html.contains("kg.outboxStore"),
            "{label} must attach kg.outboxStore"
        );
        assert!(
            html.contains("globalThis.origin === 'null'"),
            "{label} must guard opaque blob: origin === 'null'"
        );
    }
}

#[test]
fn serve_wasm_endpoint_csp_and_strict_server_lockout() {
    // 1. Default kg serve exposes /kg-wasm-bridge.wasm, CSP with 'wasm-unsafe-eval', and negotiates wasm_batch.
    let tok = "d19-serve-tok-01";
    let (guard, addr) = spawn_kg_serve(&["--in-memory", "--port", "0", "--token", tok]);

    let index = http_request(addr, "GET", "/");
    assert_eq!(index.status, 200);
    let csp = index
        .header("content-security-policy")
        .expect("CSP header on GET /");
    assert!(csp.contains("script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'"));
    assert!(!csp.contains("'unsafe-eval'"));

    let wasm = http_request(addr, "GET", "/kg-wasm-bridge.wasm");
    assert_eq!(wasm.status, 200);
    assert_eq!(wasm.header("content-type"), Some("application/wasm"));
    assert_eq!(wasm.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(wasm.header("cache-control"), Some("no-store"));
    assert_eq!(wasm.body.as_slice(), KG_WASM_BYTES);

    let post_wasm = http_request(addr, "POST", "/kg-wasm-bridge.wasm");
    assert_eq!(post_wasm.status, 405);

    let resume_wasm = rpc_post(
        addr,
        tok,
        1,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s-wasm",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1",
                "max_batch_size": 5
            }
        }),
    );
    assert_eq!(resume_wasm["result"]["client_grading"], "wasm_batch");
    assert_eq!(resume_wasm["result"]["batch_capable"], true);
    assert_eq!(resume_wasm["result"]["wasm_abi"], "v1");

    let prefetch = rpc_post(
        addr,
        tok,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s-wasm",
            "count": 2
        }),
    );
    assert!(prefetch["error"].is_null(), "prefetch failed: {prefetch}");
    let batch_id = prefetch["result"]["batch_id"].as_str().unwrap().to_owned();
    let cards = prefetch["result"]["cards"].as_array().unwrap();
    assert!(!cards.is_empty());

    let flush = rpc_post(
        addr,
        tok,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s-wasm",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": batch_id,
                "card_idx": 0,
                "prompt_id": cards[0]["prompt_id"],
                "method": "attempt.submit",
                "input": "sym_copula_polite"
            }]
        }),
    );
    assert!(flush["error"].is_null(), "flush failed: {flush}");
    assert_eq!(flush["result"]["session_rev"], 2);
    assert!(guard.stop_and_read_stderr().is_empty());

    // 2. `kg serve --strict-server` forces strict_server and rejects batch RPCs with ERR_INVALID_PARAMS.
    let strict_tok = "d19-strict-tok-02";
    let (strict_guard, strict_addr) = spawn_kg_serve(&[
        "--in-memory",
        "--port",
        "0",
        "--token",
        strict_tok,
        "--strict-server",
    ]);

    let resume_strict = rpc_post(
        strict_addr,
        strict_tok,
        1,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s-strict",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1",
                "max_batch_size": 5
            }
        }),
    );
    assert_eq!(resume_strict["result"]["client_grading"], "strict_server");
    assert_eq!(resume_strict["result"]["batch_capable"], false);

    let err_prefetch = rpc_post(
        strict_addr,
        strict_tok,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s-strict",
            "count": 4
        }),
    );
    assert_eq!(err_prefetch["error"]["code"], ERR_INVALID_PARAMS);

    let err_flush = rpc_post(
        strict_addr,
        strict_tok,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s-strict",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": "batch_0001",
                "card_idx": 0,
                "prompt_id": "sym_p1",
                "method": "attempt.submit",
                "input": "sym_copula_polite"
            }]
        }),
    );
    assert_eq!(err_flush["error"]["code"], ERR_INVALID_PARAMS);
    assert!(strict_guard.stop_and_read_stderr().is_empty());
}

#[test]
fn bug1_bug2_bug3_client_and_standalone_shell_contracts() {
    let root = repo_root();
    let raw_js = fs::read_to_string(root.join("web/kg-play.js")).expect("read web/kg-play.js");

    // Bug #1: #prefetchPromise replaces #prefetchInFlight, awaited in #handleNext, and all
    // session.resume calls use #resumeParams() preserving client_capabilities on conflict recovery.
    assert!(
        !raw_js.contains("#prefetchInFlight"),
        "web/kg-play.js must use #prefetchPromise rather than #prefetchInFlight"
    );
    assert!(
        raw_js.contains("await this.#prefetchPromise;"),
        "web/kg-play.js #handleNext must await in-flight #prefetchPromise"
    );
    assert_eq!(
        raw_js
            .matches("#rpc('session.resume', this.#resumeParams()")
            .count(),
        3,
        "all recovery/bootstrap session.resume calls in #rpc must use #resumeParams()"
    );
    assert!(
        raw_js.contains("this.#rpc('session.resume', resumeParams, gen)"),
        "#bootstrap must call session.resume with #resumeParams()"
    );
    assert!(
        !raw_js.contains("#rpc('session.resume', { session_id: this.#sessionId }"),
        "no session.resume call may drop client_capabilities on conflict/timeout recovery"
    );

    // Bug #2: #runFlushLoop must clear #activeFlushPromise in finally before calling #scheduleFlush.
    let run_flush_start = raw_js
        .find("async #runFlushLoop(gen)")
        .expect("#runFlushLoop present");
    let resync_start = raw_js[run_flush_start..]
        .find("async #resyncForFlush(gen)")
        .expect("#resyncForFlush after #runFlushLoop");
    let run_flush_body = &raw_js[run_flush_start..run_flush_start + resync_start];
    let finally_pos = run_flush_body
        .find("} finally {")
        .expect("#runFlushLoop has finally");
    let clear_pos = run_flush_body[finally_pos..]
        .find("this.#activeFlushPromise = null;")
        .expect("finally clears #activeFlushPromise");
    let sched_pos = run_flush_body[finally_pos..]
        .find("this.#scheduleFlush(retryDelayMs);")
        .expect("finally calls #scheduleFlush(retryDelayMs)");
    assert!(
        clear_pos < sched_pos,
        "#activeFlushPromise must be cleared before #scheduleFlush(retryDelayMs)"
    );
    assert!(
        !run_flush_body[..finally_pos].contains("this.#scheduleFlush("),
        "#runFlushLoop try/task body must not call #scheduleFlush before finally clears #activeFlushPromise"
    );

    // Bug #3: STANDALONE_INDEX_HTML connect() must not hide #auth-form before await wasmReady.
    let connect_pos = STANDALONE_INDEX_HTML
        .find("async function connect(rawToken)")
        .expect("connect() in STANDALONE_INDEX_HTML");
    let wasm_wait_pos = STANDALONE_INDEX_HTML[connect_pos..]
        .find("await wasmReady;")
        .expect("await wasmReady in connect()");
    let early_slice = &STANDALONE_INDEX_HTML[connect_pos..connect_pos + wasm_wait_pos];
    assert!(
        !early_slice.contains("form.hidden = true"),
        "STANDALONE_INDEX_HTML connect() must not hide #auth-form before await wasmReady"
    );
    assert!(
        STANDALONE_INDEX_HTML.contains("connectGen"),
        "STANDALONE_INDEX_HTML connect() must guard stale async calls with connectGen"
    );
}
