#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

use kg_rpc::http::MAX_HTTP_BODY_BYTES;
use kg_rpc::{
    AuthContext, ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_INTERNAL, ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_NO_ACTIVE_PROMPT, ERR_PARSE,
    ERR_SESSION_REV_CONFLICT, ERR_UNAUTHORIZED, FixedClock, HttpRpcConfig, HttpRpcServer,
    HttpServerError, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, MAX_STDIO_LINE_BYTES,
    METHOD_ADMIN_CLOCK_ADVANCE, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY,
    METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT, METHOD_PLACEMENT_DISMISS_OFFER,
    METHOD_PLACEMENT_EXIT, METHOD_PLACEMENT_START, METHOD_PROFILE_BOOST_DAILY_NEW,
    METHOD_PROFILE_SUMMARY, METHOD_SESSION_FLUSH_BATCH, METHOD_SESSION_GIVE_UP,
    METHOD_SESSION_HINT, METHOD_SESSION_NEXT, METHOD_SESSION_PREFETCH_BATCH,
    METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE, RpcDispatcher, SUPPORTED_METHODS,
    SymbolicFixtureEngine, SystemClock, serve_stdio,
};
use kg_store::{
    Checkpoint, CommitInput, CommitOutcome, EventStore, ProfileExport, ProfileProjection,
    RedbEventStore, StoreError, StoredEvent,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

type MemDispatcher = RpcDispatcher<RedbEventStore, SymbolicFixtureEngine, FixedClock>;

const ANSWER_TOKENS: &[&str] = &["tok_a", "tok_b", "tok_c", "tok_d"];

fn new_mem_dispatcher(initial_ms: i64) -> MemDispatcher {
    RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        SymbolicFixtureEngine,
        FixedClock::new(initial_ms),
    )
}

fn call_mem(
    d: &MemDispatcher,
    auth: &AuthContext,
    id: impl Into<Value>,
    method: &str,
    params: Value,
) -> JsonRpcResponse {
    d.handle_request(
        auth,
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(id.into()),
            method: method.to_owned(),
            params: Some(params),
        },
    )
}

const FORBIDDEN_PRE_CLOSE_KEYS: &[&str] = &[
    "prompt_id",
    "slot_count",
    "display_mask",
    "target_lp_ids",
    "lp_id",
    "matched_slot",
    "slot_id",
    "hint_target_slot",
    "hint_target_lp",
    "recorded_evidence",
    "recorded_evidence_count",
    "answer_glosses",
    "tried_attempts",
    "attempt_diffs",
];

fn assert_no_forbidden_keys(value: &Value, label: &str) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                    "forbidden pre-close key '{k}' leaked in {label}: {value}"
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

fn assert_no_answer_leak(value: &impl serde::Serialize, placed: &[&str], label: &str) {
    let json_val = serde_json::to_value(value).unwrap();
    if let Some(result) = json_val.get("result") {
        let is_closed = result.get("completed") == Some(&json!(true))
            || result.get("given_up") == Some(&json!(true))
            || result.get("lp_evidence").is_some();
        if !is_closed {
            assert_no_forbidden_keys(result, label);
        }
    }
    let text = serde_json::to_string(value).unwrap().to_ascii_lowercase();
    for tok in ANSWER_TOKENS {
        if placed.contains(tok) {
            continue;
        }
        assert!(
            !text.contains(tok),
            "answer token '{tok}' leaked in {label}: {text}"
        );
    }
}

fn valid_params_for(method: &str, request_id: Uuid, session_rev: u64, session_id: &str) -> Value {
    match method {
        METHOD_SESSION_NEXT => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "mode": "practice"
        }),
        METHOD_ATTEMPT_APPLY => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "input": "tok_a"
        }),
        METHOD_ATTEMPT_SUBMIT => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "input": "tok_a"
        }),
        METHOD_SESSION_HINT
        | METHOD_SESSION_GIVE_UP
        | METHOD_PLACEMENT_START
        | METHOD_PLACEMENT_DISMISS_OFFER
        | METHOD_PLACEMENT_EXIT => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id
        }),
        METHOD_SESSION_RESUME => json!({
            "session_id": session_id
        }),
        METHOD_SESSION_SET_MODE => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "activity_mode": "vocab_standalone"
        }),
        METHOD_FEEDBACK_SUBMIT => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "prompt_id": "sym_prompt_001",
            "kind": "bug_report",
            "note": "symbolic"
        }),
        METHOD_PROFILE_SUMMARY => json!({}),
        METHOD_PROFILE_BOOST_DAILY_NEW => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "delta": 5
        }),
        METHOD_SESSION_PREFETCH_BATCH => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "count": 4
        }),
        METHOD_SESSION_FLUSH_BATCH => json!({
            "request_id": request_id,
            "session_rev": session_rev,
            "session_id": session_id,
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": "batch_0001",
                "card_idx": 0,
                "prompt_id": "sym_prompt_001",
                "method": "attempt.submit",
                "input": "tok_a"
            }]
        }),
        other => panic!("unexpected method {other}"),
    }
}

#[derive(Clone, Copy)]
enum HookPoint {
    BeforeSessionRev,
    BeforeLoadProjection,
}

type HookFn = Box<dyn Fn(&RedbEventStore) + Send + Sync>;

struct InterceptingStore {
    inner: Arc<RedbEventStore>,
    point: HookPoint,
    fired: AtomicBool,
    hook: HookFn,
}

impl InterceptingStore {
    fn new(inner: Arc<RedbEventStore>, point: HookPoint, hook: HookFn) -> Self {
        Self {
            inner,
            point,
            fired: AtomicBool::new(false),
            hook,
        }
    }

    fn maybe_fire(&self, current: HookPoint) {
        let matches = matches!(
            (self.point, current),
            (HookPoint::BeforeSessionRev, HookPoint::BeforeSessionRev)
                | (
                    HookPoint::BeforeLoadProjection,
                    HookPoint::BeforeLoadProjection
                )
        );
        if matches && !self.fired.swap(true, Ordering::SeqCst) {
            (self.hook)(&self.inner);
        }
    }
}

impl EventStore for InterceptingStore {
    fn lookup_idempotency(
        &self,
        profile_id: &str,
        request_id: Uuid,
        method: &str,
        request_hash: &str,
    ) -> Result<Option<CommitOutcome>, StoreError> {
        self.inner
            .lookup_idempotency(profile_id, request_id, method, request_hash)
    }

    fn commit_command(&self, input: CommitInput) -> Result<CommitOutcome, StoreError> {
        self.inner.commit_command(input)
    }

    fn session_rev(&self, profile_id: &str, session_id: &str) -> Result<u64, StoreError> {
        self.maybe_fire(HookPoint::BeforeSessionRev);
        self.inner.session_rev(profile_id, session_id)
    }

    fn read_events(
        &self,
        profile_id: &str,
        after_seq: u64,
    ) -> Result<Vec<StoredEvent>, StoreError> {
        self.inner.read_events(profile_id, after_seq)
    }

    fn load_projection(&self, profile_id: &str) -> Result<ProfileProjection, StoreError> {
        self.maybe_fire(HookPoint::BeforeLoadProjection);
        self.inner.load_projection(profile_id)
    }

    fn rebuild_projection_from_scratch(
        &self,
        profile_id: &str,
    ) -> Result<ProfileProjection, StoreError> {
        self.inner.rebuild_projection_from_scratch(profile_id)
    }

    fn save_checkpoint(&self, profile_id: &str) -> Result<Checkpoint, StoreError> {
        self.inner.save_checkpoint(profile_id)
    }

    fn load_checkpoint(&self, profile_id: &str) -> Result<Option<Checkpoint>, StoreError> {
        self.inner.load_checkpoint(profile_id)
    }

    fn export_profile(&self, profile_id: &str) -> Result<ProfileExport, StoreError> {
        self.inner.export_profile(profile_id)
    }

    fn delete_profile(&self, profile_id: &str) -> Result<u64, StoreError> {
        self.inner.delete_profile(profile_id)
    }
}

struct InterruptingReader {
    data: Vec<u8>,
    pos: usize,
    chunk_size: usize,
    interrupt_next: bool,
}

impl InterruptingReader {
    fn new(data: Vec<u8>, chunk_size: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_size,
            interrupt_next: true,
        }
    }
}

impl Read for InterruptingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let slice = self.fill_buf()?;
        let n = slice.len().min(buf.len());
        buf[..n].copy_from_slice(&slice[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for InterruptingReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.interrupt_next {
            self.interrupt_next = false;
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "simulated EINTR",
            ));
        }
        self.interrupt_next = true;
        let end = (self.pos + self.chunk_size).min(self.data.len());
        Ok(&self.data[self.pos..end])
    }

    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.data.len());
    }
}

fn raw_http_bytes(addr: SocketAddr, request: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(request).unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).unwrap();
    buf
}

#[test]
fn idempotency_replay_reordered_keys_terminal_give_up_and_disk_rebuild() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("rpc_replay.redb");
    let auth = AuthContext::new("replay-learner");
    let req_next = Uuid::new_v4();
    let req_give_up = Uuid::new_v4();

    let orig_next_result: Value;
    let orig_give_up_result: Value;
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let d = RpcDispatcher::new(store, SymbolicFixtureEngine, FixedClock::new(1_000_000));

        let raw_next = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"session.next","params":{{"request_id":"{req_next}","session_rev":0,"session_id":"s1","mode":"practice"}}}}"#
        );
        let r_next = d.handle_raw(&auth, &raw_next).unwrap();
        assert!(r_next.error.is_none());
        orig_next_result = r_next.result.unwrap();
        assert_eq!(orig_next_result["idempotent_replay"], false);

        // Retry with reordered param keys and a new string transport id.
        let raw_next_reordered = format!(
            r#"{{"params":{{"mode":"practice","session_id":"s1","session_rev":0,"request_id":"{req_next}"}},"method":"session.next","id":"retry-next","jsonrpc":"2.0"}}"#
        );
        let r_next_retry = d.handle_raw(&auth, &raw_next_reordered).unwrap();
        assert_eq!(r_next_retry.id, json!("retry-next"));
        let mut expected_replay = orig_next_result.clone();
        expected_replay["idempotent_replay"] = json!(true);
        assert_eq!(r_next_retry.result.unwrap(), expected_replay);
        assert_eq!(d.store().read_events(&auth.profile_id, 0).unwrap().len(), 2);

        // Execute terminal session.give_up and verify immediate replay after prompt clears.
        let r_give = d
            .handle_raw(
                &auth,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": METHOD_SESSION_GIVE_UP,
                    "params": {
                        "request_id": req_give_up,
                        "session_rev": 1,
                        "session_id": "s1"
                    }
                })
                .to_string(),
            )
            .unwrap();
        orig_give_up_result = r_give.result.unwrap();
        assert_eq!(orig_give_up_result["given_up"], true);
        assert_eq!(orig_give_up_result["idempotent_replay"], false);

        let r_give_retry = d
            .handle_raw(
                &auth,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": METHOD_SESSION_GIVE_UP,
                    "params": {
                        "session_id": "s1",
                        "request_id": req_give_up,
                        "session_rev": 1
                    }
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(r_give_retry.id, json!(20));
        let mut expected_give_replay = orig_give_up_result.clone();
        expected_give_replay["idempotent_replay"] = json!(true);
        assert_eq!(r_give_retry.result.unwrap(), expected_give_replay);
    }

    // Reopen from disk and rebuild all derived tables; both replays must still work.
    let store = RedbEventStore::open(&db_path).unwrap();
    store.rebuild_derived_tables_from_logs().unwrap();
    let d = RpcDispatcher::new(store, SymbolicFixtureEngine, FixedClock::new(9_999_999));

    let events_before = d.store().read_events(&auth.profile_id, 0).unwrap().len();
    let replay_after_rebuild = d
        .handle_raw(
            &auth,
            &json!({
                "jsonrpc": "2.0",
                "id": 99,
                "method": METHOD_SESSION_NEXT,
                "params": {
                    "mode": "practice",
                    "request_id": req_next,
                    "session_id": "s1",
                    "session_rev": 0
                }
            })
            .to_string(),
        )
        .unwrap();
    let mut expected_next = orig_next_result;
    expected_next["idempotent_replay"] = json!(true);
    assert_eq!(replay_after_rebuild.result.unwrap(), expected_next);

    let replay_give_after_rebuild = d
        .handle_raw(
            &auth,
            &json!({
                "jsonrpc": "2.0",
                "id": 100,
                "method": METHOD_SESSION_GIVE_UP,
                "params": {
                    "request_id": req_give_up,
                    "session_rev": 1,
                    "session_id": "s1"
                }
            })
            .to_string(),
        )
        .unwrap();
    let mut expected_give = orig_give_up_result;
    expected_give["idempotent_replay"] = json!(true);
    assert_eq!(replay_give_after_rebuild.result.unwrap(), expected_give);
    assert_eq!(
        d.store().read_events(&auth.profile_id, 0).unwrap().len(),
        events_before
    );

    // Serializing a notification omits `id`; explicit null id stays `Some(Value::Null)`.
    let notif = JsonRpcRequest {
        jsonrpc: JSONRPC_VERSION.to_owned(),
        id: None,
        method: METHOD_PROFILE_SUMMARY.to_owned(),
        params: None,
    };
    let notif_json = serde_json::to_string(&notif).unwrap();
    assert!(!notif_json.contains("\"id\""));
    assert_eq!(
        serde_json::from_str::<JsonRpcRequest>(&notif_json)
            .unwrap()
            .id,
        None
    );

    let null_id_req = JsonRpcRequest {
        jsonrpc: JSONRPC_VERSION.to_owned(),
        id: Some(Value::Null),
        method: METHOD_PROFILE_SUMMARY.to_owned(),
        params: None,
    };
    let null_id_json = serde_json::to_string(&null_id_req).unwrap();
    assert!(null_id_json.contains("\"id\":null"));
    assert_eq!(
        serde_json::from_str::<JsonRpcRequest>(&null_id_json)
            .unwrap()
            .id,
        Some(Value::Null)
    );
}

#[test]
fn idempotency_mismatch_and_session_rev_conflict_semantics() {
    let d = new_mem_dispatcher(1_700_000_000_000);
    let auth = AuthContext::new("conflict-learner");

    // Failed command before session.next does not consume its request_id.
    let reusable_req = Uuid::new_v4();
    let no_prompt = call_mem(
        &d,
        &auth,
        1,
        METHOD_ATTEMPT_APPLY,
        valid_params_for(METHOD_ATTEMPT_APPLY, reusable_req, 0, "s1"),
    );
    assert_eq!(no_prompt.error.unwrap().code, ERR_NO_ACTIVE_PROMPT);

    let req_next = Uuid::new_v4();
    let ok_next = call_mem(
        &d,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        valid_params_for(METHOD_SESSION_NEXT, req_next, 0, "s1"),
    );
    assert!(ok_next.error.is_none());

    // Advance session_rev to 2 using the previously failed request_id.
    let ok_apply = call_mem(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_APPLY,
        valid_params_for(METHOD_ATTEMPT_APPLY, reusable_req, 1, "s1"),
    );
    let apply_res = ok_apply.result.unwrap();
    assert_eq!(apply_res["accepted"], true);
    assert_eq!(apply_res["placed_fragments"], json!(["tok_a"]));
    assert!(apply_res.get("matched_slot").is_none());

    // Reusing req_next with mutated payload, different method, different session, or changed
    // session_rev must return -32002 (never masked by -32001 even though rev is now 2).
    let mismatch_cases = [
        (
            "mutated mode",
            METHOD_SESSION_NEXT,
            json!({
                "request_id": req_next,
                "session_rev": 0,
                "session_id": "s1",
                "mode": "review"
            }),
        ),
        (
            "different method",
            METHOD_SESSION_HINT,
            json!({
                "request_id": req_next,
                "session_rev": 2,
                "session_id": "s1"
            }),
        ),
        (
            "different session_id",
            METHOD_SESSION_NEXT,
            json!({
                "request_id": req_next,
                "session_rev": 0,
                "session_id": "s2",
                "mode": "practice"
            }),
        ),
        (
            "different session_rev",
            METHOD_SESSION_NEXT,
            json!({
                "request_id": req_next,
                "session_rev": 2,
                "session_id": "s1",
                "mode": "practice"
            }),
        ),
    ];
    for (label, method, params) in mismatch_cases {
        let resp = call_mem(&d, &auth, label, method, params);
        let err = resp.error.unwrap_or_else(|| panic!("{label} must fail"));
        assert_eq!(err.code, ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, "{label}");
        let data = err.data.unwrap();
        assert_eq!(data["code"], "IDEMPOTENCY_PAYLOAD_MISMATCH", "{label}");
        assert_eq!(data["request_id"], json!(req_next), "{label}");
    }

    let events_after_mismatch = d.store().read_events(&auth.profile_id, 0).unwrap().len();

    // Stale and future session_rev with a fresh request_id yield -32001 and do not burn it.
    let retryable_req = Uuid::new_v4();
    for bad_rev in [0u64, 1, 9] {
        let resp = call_mem(
            &d,
            &auth,
            bad_rev,
            METHOD_SESSION_HINT,
            valid_params_for(METHOD_SESSION_HINT, retryable_req, bad_rev, "s1"),
        );
        let err = resp.error.unwrap();
        assert_eq!(err.code, ERR_SESSION_REV_CONFLICT);
        let data = err.data.unwrap();
        assert_eq!(data["code"], "SESSION_REV_CONFLICT");
        assert_eq!(data["expected_session_rev"], bad_rev);
        assert_eq!(data["actual_session_rev"], 2);
    }
    assert_eq!(
        d.store().read_events(&auth.profile_id, 0).unwrap().len(),
        events_after_mismatch
    );

    // Invalid params also do not burn retryable_req.
    let bad_params = call_mem(
        &d,
        &auth,
        50,
        METHOD_SESSION_HINT,
        json!({
            "request_id": retryable_req,
            "session_rev": 2,
            "session_id": "   "
        }),
    );
    assert_eq!(bad_params.error.unwrap().code, ERR_INVALID_PARAMS);

    // Retrying with the exact same request_id at current rev 2 succeeds.
    let ok_hint = call_mem(
        &d,
        &auth,
        51,
        METHOD_SESSION_HINT,
        valid_params_for(METHOD_SESSION_HINT, retryable_req, 2, "s1"),
    );
    assert_eq!(ok_hint.result.unwrap()["session_rev"], 3);

    // A second session under the same profile starts independently at session_rev 0.
    let ok_s2 = call_mem(
        &d,
        &auth,
        52,
        METHOD_SESSION_NEXT,
        valid_params_for(METHOD_SESSION_NEXT, Uuid::new_v4(), 0, "s2"),
    );
    assert_eq!(ok_s2.result.unwrap()["session_rev"], 1);
}

#[test]
fn concurrent_dispatcher_races_preserve_single_commit_and_replay() {
    let d = Arc::new(new_mem_dispatcher(1_700_000_000_000));
    let auth = Arc::new(AuthContext::new("race-user"));

    // Identical request_id and payload: exactly 1 original commit and 7 replays.
    let shared_req = Uuid::new_v4();
    let barrier = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let d = Arc::clone(&d);
            let auth = Arc::clone(&auth);
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                call_mem(
                    &d,
                    &auth,
                    i as u64,
                    METHOD_SESSION_NEXT,
                    valid_params_for(METHOD_SESSION_NEXT, shared_req, 0, "s1"),
                )
            })
        })
        .collect();
    let mut fresh = 0usize;
    let mut replayed = 0usize;
    for h in handles {
        let res = h.join().unwrap().result.unwrap();
        assert_eq!(res["session_rev"], 1);
        if res["idempotent_replay"] == json!(true) {
            replayed += 1;
        } else {
            fresh += 1;
        }
    }
    assert_eq!(fresh, 1);
    assert_eq!(replayed, 7);

    // Same request_id with distinct payloads: exactly 1 Ok and 7 mismatch errors.
    let clash_req = Uuid::new_v4();
    let barrier = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let d = Arc::clone(&d);
            let auth = Arc::clone(&auth);
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                call_mem(
                    &d,
                    &auth,
                    i as u64,
                    METHOD_ATTEMPT_APPLY,
                    json!({
                        "request_id": clash_req,
                        "session_rev": 1,
                        "session_id": "s1",
                        "input": format!("wrong_{i}")
                    }),
                )
            })
        })
        .collect();
    let mut ok_count = 0usize;
    let mut mismatch_count = 0usize;
    for h in handles {
        let resp = h.join().unwrap();
        if resp.result.is_some() {
            ok_count += 1;
        } else {
            assert_eq!(resp.error.unwrap().code, ERR_IDEMPOTENCY_PAYLOAD_MISMATCH);
            mismatch_count += 1;
        }
    }
    assert_eq!(ok_count, 1);
    assert_eq!(mismatch_count, 7);

    // Distinct request_ids racing at session_rev 2: exactly 1 Ok and 7 rev conflicts.
    let barrier = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let d = Arc::clone(&d);
            let auth = Arc::clone(&auth);
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                call_mem(
                    &d,
                    &auth,
                    i as u64,
                    METHOD_SESSION_HINT,
                    valid_params_for(METHOD_SESSION_HINT, Uuid::new_v4(), 2, "s1"),
                )
            })
        })
        .collect();
    let mut ok_count = 0usize;
    let mut rev_conflict_count = 0usize;
    for h in handles {
        let resp = h.join().unwrap();
        if resp.result.is_some() {
            ok_count += 1;
        } else {
            assert_eq!(resp.error.unwrap().code, ERR_SESSION_REV_CONFLICT);
            rev_conflict_count += 1;
        }
    }
    assert_eq!(ok_count, 1);
    assert_eq!(rev_conflict_count, 7);
}

#[test]
fn toctou_race_between_idempotency_rev_and_projection_reads() {
    let auth = AuthContext::new("toctou-user");

    // Duplicate identical request commits between lookup_idempotency and session_rev.
    {
        let inner = Arc::new(RedbEventStore::in_memory().unwrap());
        let req_id = Uuid::new_v4();
        let params = valid_params_for(METHOD_SESSION_NEXT, req_id, 0, "s1");
        let seed_params = params.clone();
        let auth_clone = auth.clone();
        let wrapped = InterceptingStore::new(
            Arc::clone(&inner),
            HookPoint::BeforeSessionRev,
            Box::new(move |s| {
                let commit_dispatcher =
                    RpcDispatcher::new(RefStore(s), SymbolicFixtureEngine, FixedClock::new(100));
                let r = commit_dispatcher.handle_request(
                    &auth_clone,
                    JsonRpcRequest {
                        jsonrpc: JSONRPC_VERSION.to_owned(),
                        id: Some(json!("winner")),
                        method: METHOD_SESSION_NEXT.to_owned(),
                        params: Some(seed_params.clone()),
                    },
                );
                assert!(r.error.is_none());
            }),
        );
        let d = RpcDispatcher::new(wrapped, SymbolicFixtureEngine, FixedClock::new(100));
        let resp = d.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!("loser")),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(params),
            },
        );
        let res = resp
            .result
            .expect("must replay instead of SESSION_REV_CONFLICT");
        assert_eq!(res["idempotent_replay"], true);
        assert_eq!(res["session_rev"], 1);
    }

    // Same request_id with different payload commits between lookup_idempotency and session_rev.
    {
        let inner = Arc::new(RedbEventStore::in_memory().unwrap());
        let req_id = Uuid::new_v4();
        let auth_clone = auth.clone();
        let wrapped = InterceptingStore::new(
            Arc::clone(&inner),
            HookPoint::BeforeSessionRev,
            Box::new(move |s| {
                let commit_dispatcher =
                    RpcDispatcher::new(RefStore(s), SymbolicFixtureEngine, FixedClock::new(100));
                let r = commit_dispatcher.handle_request(
                    &auth_clone,
                    JsonRpcRequest {
                        jsonrpc: JSONRPC_VERSION.to_owned(),
                        id: Some(json!("winner")),
                        method: METHOD_SESSION_NEXT.to_owned(),
                        params: Some(json!({
                            "request_id": req_id,
                            "session_rev": 0,
                            "session_id": "s1",
                            "mode": "review"
                        })),
                    },
                );
                assert!(r.error.is_none());
            }),
        );
        let d = RpcDispatcher::new(wrapped, SymbolicFixtureEngine, FixedClock::new(100));
        let resp = d.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!("loser")),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(valid_params_for(METHOD_SESSION_NEXT, req_id, 0, "s1")),
            },
        );
        assert_eq!(resp.error.unwrap().code, ERR_IDEMPOTENCY_PAYLOAD_MISMATCH);
    }

    // Duplicate terminal attempt.submit commits between session_rev and load_projection.
    {
        let inner = Arc::new(RedbEventStore::in_memory().unwrap());
        let setup = RpcDispatcher::new(
            RefStore(&inner),
            SymbolicFixtureEngine,
            FixedClock::new(100),
        );
        assert!(
            setup
                .handle_request(
                    &auth,
                    JsonRpcRequest {
                        jsonrpc: JSONRPC_VERSION.to_owned(),
                        id: Some(json!(1)),
                        method: METHOD_SESSION_NEXT.to_owned(),
                        params: Some(valid_params_for(
                            METHOD_SESSION_NEXT,
                            Uuid::new_v4(),
                            0,
                            "s1"
                        )),
                    },
                )
                .error
                .is_none()
        );
        let submit_req = Uuid::new_v4();
        let submit_params = json!({
            "request_id": submit_req,
            "session_rev": 1,
            "session_id": "s1",
            "input": "tok_a tok_b"
        });
        let race_params = submit_params.clone();
        let auth_clone = auth.clone();
        let wrapped = InterceptingStore::new(
            Arc::clone(&inner),
            HookPoint::BeforeLoadProjection,
            Box::new(move |s| {
                let commit_dispatcher =
                    RpcDispatcher::new(RefStore(s), SymbolicFixtureEngine, FixedClock::new(100));
                let r = commit_dispatcher.handle_request(
                    &auth_clone,
                    JsonRpcRequest {
                        jsonrpc: JSONRPC_VERSION.to_owned(),
                        id: Some(json!("winner")),
                        method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                        params: Some(race_params.clone()),
                    },
                );
                assert_eq!(r.result.unwrap()["completed"], true);
            }),
        );
        let d = RpcDispatcher::new(wrapped, SymbolicFixtureEngine, FixedClock::new(100));
        let resp = d.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!("loser")),
                method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                params: Some(submit_params),
            },
        );
        let res = resp
            .result
            .expect("must replay instead of NO_ACTIVE_PROMPT");
        assert_eq!(res["idempotent_replay"], true);
        assert_eq!(res["completed"], true);
    }

    // Distinct request clears active prompt between session_rev and load_projection -> -32001.
    {
        let inner = Arc::new(RedbEventStore::in_memory().unwrap());
        let setup = RpcDispatcher::new(
            RefStore(&inner),
            SymbolicFixtureEngine,
            FixedClock::new(100),
        );
        assert!(
            setup
                .handle_request(
                    &auth,
                    JsonRpcRequest {
                        jsonrpc: JSONRPC_VERSION.to_owned(),
                        id: Some(json!(1)),
                        method: METHOD_SESSION_NEXT.to_owned(),
                        params: Some(valid_params_for(
                            METHOD_SESSION_NEXT,
                            Uuid::new_v4(),
                            0,
                            "s1"
                        )),
                    },
                )
                .error
                .is_none()
        );
        let auth_clone = auth.clone();
        let wrapped = InterceptingStore::new(
            Arc::clone(&inner),
            HookPoint::BeforeLoadProjection,
            Box::new(move |s| {
                let commit_dispatcher =
                    RpcDispatcher::new(RefStore(s), SymbolicFixtureEngine, FixedClock::new(100));
                let r = commit_dispatcher.handle_request(
                    &auth_clone,
                    JsonRpcRequest {
                        jsonrpc: JSONRPC_VERSION.to_owned(),
                        id: Some(json!("winner")),
                        method: METHOD_SESSION_GIVE_UP.to_owned(),
                        params: Some(valid_params_for(
                            METHOD_SESSION_GIVE_UP,
                            Uuid::new_v4(),
                            1,
                            "s1",
                        )),
                    },
                );
                assert!(r.error.is_none());
            }),
        );
        let d = RpcDispatcher::new(wrapped, SymbolicFixtureEngine, FixedClock::new(100));
        let resp = d.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!("stale-tab")),
                method: METHOD_SESSION_HINT.to_owned(),
                params: Some(valid_params_for(
                    METHOD_SESSION_HINT,
                    Uuid::new_v4(),
                    1,
                    "s1",
                )),
            },
        );
        assert_eq!(resp.error.unwrap().code, ERR_SESSION_REV_CONFLICT);
    }
}

struct RefStore<'a>(&'a RedbEventStore);

impl EventStore for RefStore<'_> {
    fn lookup_idempotency(
        &self,
        profile_id: &str,
        request_id: Uuid,
        method: &str,
        request_hash: &str,
    ) -> Result<Option<CommitOutcome>, StoreError> {
        self.0
            .lookup_idempotency(profile_id, request_id, method, request_hash)
    }

    fn commit_command(&self, input: CommitInput) -> Result<CommitOutcome, StoreError> {
        self.0.commit_command(input)
    }

    fn session_rev(&self, profile_id: &str, session_id: &str) -> Result<u64, StoreError> {
        self.0.session_rev(profile_id, session_id)
    }

    fn read_events(
        &self,
        profile_id: &str,
        after_seq: u64,
    ) -> Result<Vec<StoredEvent>, StoreError> {
        self.0.read_events(profile_id, after_seq)
    }

    fn load_projection(&self, profile_id: &str) -> Result<ProfileProjection, StoreError> {
        self.0.load_projection(profile_id)
    }

    fn rebuild_projection_from_scratch(
        &self,
        profile_id: &str,
    ) -> Result<ProfileProjection, StoreError> {
        self.0.rebuild_projection_from_scratch(profile_id)
    }

    fn save_checkpoint(&self, profile_id: &str) -> Result<Checkpoint, StoreError> {
        self.0.save_checkpoint(profile_id)
    }

    fn load_checkpoint(&self, profile_id: &str) -> Result<Option<Checkpoint>, StoreError> {
        self.0.load_checkpoint(profile_id)
    }

    fn export_profile(&self, profile_id: &str) -> Result<ProfileExport, StoreError> {
        self.0.export_profile(profile_id)
    }

    fn delete_profile(&self, profile_id: &str) -> Result<u64, StoreError> {
        self.0.delete_profile(profile_id)
    }
}

#[test]
fn zero_client_trust_and_deny_unknown_fields_across_all_methods() {
    let d = new_mem_dispatcher(1_712_345_678_900);
    let auth = AuthContext::new("trust-learner");

    let forbidden_injections: &[(&str, Value)] = &[
        ("grade", json!("unaided_correct")),
        ("GRADE", json!("unaided_correct")),
        ("timestamp_ms", json!(42)),
        ("server_timestamp_ms", json!(42)),
        ("answer_key", json!("tok_a")),
        ("expected_tokens", json!(["tok_a"])),
        ("profile_id", json!("victim")),
        ("tenant_id", json!("victim")),
        ("auth_token", json!("stolen")),
        ("evidence", json!([])),
        ("score", json!(999)),
        ("clock", json!(0)),
    ];

    let unknown_fields = [
        "bonus_points",
        "rating",
        "completed",
        "rubric_points",
        "idempotent_replay",
    ];

    for &method in SUPPORTED_METHODS {
        for (field, val) in forbidden_injections {
            let mut params = valid_params_for(method, Uuid::new_v4(), 0, "s1");
            params
                .as_object_mut()
                .unwrap()
                .insert((*field).to_owned(), val.clone());
            let resp = call_mem(&d, &auth, format!("{method}:{field}"), method, params);
            let err = resp
                .error
                .unwrap_or_else(|| panic!("{method} accepted forbidden field {field}"));
            assert_eq!(err.code, ERR_INVALID_PARAMS, "{method}:{field}");
            assert_eq!(
                err.data.unwrap()["code"],
                "UNTRUSTED_CLIENT_FIELD",
                "{method}:{field}"
            );
        }

        // Nested forbidden field inside array/object is also caught recursively.
        let mut nested = valid_params_for(method, Uuid::new_v4(), 0, "s1");
        nested
            .as_object_mut()
            .unwrap()
            .insert("meta".to_owned(), json!([{ "Answer_Key": "tok_a" }]));
        let err = call_mem(&d, &auth, format!("{method}:nested"), method, nested)
            .error
            .unwrap();
        assert_eq!(err.code, ERR_INVALID_PARAMS);
        assert_eq!(err.data.unwrap()["code"], "UNTRUSTED_CLIENT_FIELD");

        // Non-forbidden unknown fields are rejected by deny_unknown_fields.
        for field in unknown_fields {
            let mut params = valid_params_for(method, Uuid::new_v4(), 0, "s1");
            params
                .as_object_mut()
                .unwrap()
                .insert(field.to_owned(), json!(1));
            let err = call_mem(&d, &auth, format!("{method}:{field}"), method, params)
                .error
                .unwrap_or_else(|| panic!("{method} accepted unknown field {field}"));
            assert_eq!(err.code, ERR_INVALID_PARAMS, "{method}:{field}");
        }
    }

    // Unknown top-level JSON-RPC envelope fields are rejected by deny_unknown_fields.
    for extra in ["grade", "profile_id", "extra_top"] {
        let raw = json!({
            "jsonrpc": "2.0",
            "id": 77,
            "method": METHOD_PROFILE_SUMMARY,
            "params": {},
            extra: "spoofed"
        })
        .to_string();
        let resp = d.handle_raw(&auth, &raw).unwrap();
        assert_eq!(resp.id, json!(77));
        assert_eq!(resp.error.unwrap().code, ERR_INVALID_REQUEST);
    }

    // Empty/whitespace AuthContext.profile_id, session_id, and prompt_id are rejected.
    let bad_auth = AuthContext::new("   ");
    let err = call_mem(&d, &bad_auth, 1, METHOD_PROFILE_SUMMARY, json!({}))
        .error
        .unwrap();
    assert_eq!(err.code, ERR_INTERNAL);

    let err = call_mem(
        &d,
        &auth,
        2,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "  " }),
    )
    .error
    .unwrap();
    assert_eq!(err.code, ERR_INVALID_PARAMS);

    let err = call_mem(
        &d,
        &auth,
        3,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "prompt_id": "   ",
            "kind": "ux_note"
        }),
    )
    .error
    .unwrap();
    assert_eq!(err.code, ERR_INVALID_PARAMS);

    // Zero events persisted across every rejected request.
    assert!(
        d.store()
            .read_events(&auth.profile_id, 0)
            .unwrap()
            .is_empty()
    );

    // Walk all 8 methods and assert server clock authority, duplicate-slot noop, and no leaks.
    let r_next = call_mem(
        &d,
        &auth,
        10,
        METHOD_SESSION_NEXT,
        valid_params_for(METHOD_SESSION_NEXT, Uuid::new_v4(), 0, "s1"),
    );
    assert_no_answer_leak(&r_next, &[], "session.next");

    let r_wrong = call_mem(
        &d,
        &auth,
        11,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "nope"
        }),
    );
    assert_no_answer_leak(&r_wrong, &[], "attempt.apply wrong");

    let r_fill = call_mem(
        &d,
        &auth,
        12,
        METHOD_ATTEMPT_APPLY,
        valid_params_for(METHOD_ATTEMPT_APPLY, Uuid::new_v4(), 2, "s1"),
    );
    assert_no_answer_leak(&r_fill, &["tok_a"], "attempt.apply fill");

    let r_dup = call_mem(
        &d,
        &auth,
        13,
        METHOD_ATTEMPT_APPLY,
        valid_params_for(METHOD_ATTEMPT_APPLY, Uuid::new_v4(), 3, "s1"),
    );
    let dup_res = r_dup.result.as_ref().unwrap();
    assert_eq!(dup_res["duplicate_noop"], true);
    assert_eq!(dup_res["accepted"], false);
    assert!(dup_res.get("recorded_evidence_count").is_none());
    assert_no_answer_leak(&r_dup, &["tok_a"], "attempt.apply duplicate");

    let r_hint = call_mem(
        &d,
        &auth,
        14,
        METHOD_SESSION_HINT,
        valid_params_for(METHOD_SESSION_HINT, Uuid::new_v4(), 4, "s1"),
    );
    assert_no_answer_leak(&r_hint, &["tok_a"], "session.hint");

    let r_resume = call_mem(
        &d,
        &auth,
        15,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    );
    assert_no_answer_leak(&r_resume, &["tok_a"], "session.resume");

    let r_submit_partial = call_mem(
        &d,
        &auth,
        16,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 5,
            "session_id": "s1",
            "input": ""
        }),
    );
    assert_eq!(
        r_submit_partial.result.as_ref().unwrap()["completed"],
        false
    );
    assert_no_answer_leak(&r_submit_partial, &["tok_a"], "attempt.submit partial");

    let r_submit_done = call_mem(
        &d,
        &auth,
        17,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 6,
            "session_id": "s1",
            "input": "tok_b"
        }),
    );
    assert_eq!(r_submit_done.result.as_ref().unwrap()["completed"], true);
    assert_no_answer_leak(&r_submit_done, &["tok_a", "tok_b"], "attempt.submit done");

    let r_next2 = call_mem(
        &d,
        &auth,
        18,
        METHOD_SESSION_NEXT,
        valid_params_for(METHOD_SESSION_NEXT, Uuid::new_v4(), 7, "s1"),
    );
    assert_no_answer_leak(&r_next2, &[], "session.next 2");

    let r_give_up = call_mem(
        &d,
        &auth,
        19,
        METHOD_SESSION_GIVE_UP,
        valid_params_for(METHOD_SESSION_GIVE_UP, Uuid::new_v4(), 8, "s1"),
    );
    assert_no_answer_leak(&r_give_up, &[], "session.give_up");

    let r_fb = call_mem(
        &d,
        &auth,
        20,
        METHOD_FEEDBACK_SUBMIT,
        valid_params_for(METHOD_FEEDBACK_SUBMIT, Uuid::new_v4(), 9, "s1"),
    );
    assert_eq!(
        r_fb.result.as_ref().unwrap()["ticket_id"],
        "tkt_sym_prompt_001_1712345678900"
    );
    assert_no_answer_leak(&r_fb, &[], "feedback.submit");

    let r_summary = call_mem(&d, &auth, 21, METHOD_PROFILE_SUMMARY, json!({}));
    assert_eq!(
        r_summary.result.as_ref().unwrap()["lp_evidence"]["lp:sym_a"]["unaided_correct"],
        1
    );
    assert_no_answer_leak(&r_summary, &[], "profile.summary");

    let stored = d.store().read_events(&auth.profile_id, 0).unwrap();
    assert!(!stored.is_empty());
    assert!(
        stored
            .iter()
            .all(|ev| ev.server_timestamp_ms == 1_712_345_678_900)
    );
}

#[test]
fn stdio_framing_notifications_ids_and_eintr_edge_cases() {
    let d = new_mem_dispatcher(1_700_000_000_000);
    let auth = AuthContext::new("stdio-edge");

    // Exact MAX_STDIO_LINE_BYTES (including trailing '\n') succeeds; +1 byte fails.
    let prefix = r#"{"jsonrpc":"2.0","id":77,"method":"profile.summary""#;
    let pad_len = MAX_STDIO_LINE_BYTES - prefix.len() - 2; // '}' and '\n'
    let exact_line = format!("{prefix}{}}}\n", " ".repeat(pad_len));
    assert_eq!(exact_line.len(), MAX_STDIO_LINE_BYTES);
    let over_by_one = format!("{prefix}{}}}\n", " ".repeat(pad_len + 1));
    assert_eq!(over_by_one.len(), MAX_STDIO_LINE_BYTES + 1);

    let mut raw_stream = Vec::new();
    raw_stream.extend_from_slice(exact_line.as_bytes());
    raw_stream.extend_from_slice(over_by_one.as_bytes());
    // Oversized line that is also invalid UTF-8.
    raw_stream.extend(std::iter::repeat_n(0xFFu8, MAX_STDIO_LINE_BYTES + 5));
    raw_stream.push(b'\n');
    // Short invalid UTF-8 line.
    raw_stream.extend_from_slice(&[0xFF, 0xFE, b'\n']);
    // Truncated JSON and trailing garbage.
    raw_stream.extend_from_slice(b"{\"jsonrpc\":\"2.0\"\n");
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"profile.summary\"} trailing\n",
    );
    // CRLF, whitespace-only, and padded valid line with omitted params and string id.
    raw_stream.extend_from_slice(b"   \t\r\n");
    raw_stream.extend_from_slice(
        b"  {\"jsonrpc\":\"2.0\",\"id\":\"str-1\",\"method\":\"profile.summary\"}\r\n",
    );
    // Explicit id: null is NOT a notification and must return a response with id: null.
    raw_stream
        .extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"profile.summary\"}\n");
    // Integer ids 0 and -1.
    raw_stream
        .extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"profile.summary\"}\n");
    raw_stream
        .extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":-1,\"method\":\"profile.summary\"}\n");
    // Invalid id types must return -32600 with id: null.
    raw_stream
        .extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":true,\"method\":\"profile.summary\"}\n");
    raw_stream
        .extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":[1],\"method\":\"profile.summary\"}\n");
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":{\"a\":1},\"method\":\"profile.summary\"}\n",
    );
    // Unknown method.
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"nope.method\",\"params\":{}}\n",
    );
    // Wrong jsonrpc version with and without id.
    raw_stream
        .extend_from_slice(b"{\"jsonrpc\":\"1.0\",\"id\":11,\"method\":\"profile.summary\"}\n");
    raw_stream.extend_from_slice(b"{\"jsonrpc\":\"1.0\",\"method\":\"profile.summary\"}\n");
    // Batch arrays and scalar root.
    raw_stream.extend_from_slice(b"[]\n");
    raw_stream
        .extend_from_slice(b"[{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"profile.summary\"}]\n");
    raw_stream.extend_from_slice(b"42\n");
    // Wrong params types.
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"profile.summary\",\"params\":[1]}\n",
    );
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"profile.summary\",\"params\":\"x\"}\n",
    );
    // Valid mutating notification (no output, commits state) + failing notifications (no output).
    let notif_req = Uuid::new_v4();
    raw_stream.extend_from_slice(
        format!(
            "{}\n",
            json!({
                "jsonrpc": "2.0",
                "method": METHOD_SESSION_NEXT,
                "params": valid_params_for(METHOD_SESSION_NEXT, notif_req, 0, "notif-s")
            })
        )
        .as_bytes(),
    );
    raw_stream.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"method\":\"unknown.notif\"}\n");
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"method\":\"profile.summary\",\"params\":{\"grade\":\"x\"}}\n",
    );
    raw_stream.extend_from_slice(
        format!(
            "{}\n",
            json!({
                "jsonrpc": "2.0",
                "method": METHOD_SESSION_HINT,
                "params": valid_params_for(METHOD_SESSION_HINT, Uuid::new_v4(), 99, "notif-s")
            })
        )
        .as_bytes(),
    );
    // Final valid frame without trailing newline verifies recovery and notification persistence.
    raw_stream.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"session.resume\",\"params\":{\"session_id\":\"notif-s\"}}",
    );

    let mut output = Vec::new();
    let reader = BufReader::with_capacity(64, Cursor::new(raw_stream));
    serve_stdio(&d, &auth, reader, &mut output).unwrap();
    let lines: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert_eq!(lines.len(), 22);
    assert_eq!(lines[0]["id"], 77);
    assert!(lines[0]["result"].is_object());
    assert_eq!(lines[1]["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(lines[1]["id"], Value::Null);
    assert_eq!(lines[2]["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(lines[3]["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(lines[4]["error"]["code"], ERR_PARSE);
    assert_eq!(lines[5]["error"]["code"], ERR_PARSE);
    assert_eq!(lines[6]["id"], "str-1");
    assert_eq!(lines[6]["result"]["profile_id"], "stdio-edge");
    assert_eq!(lines[7]["id"], Value::Null);
    assert_eq!(lines[7]["result"]["profile_id"], "stdio-edge");
    assert_eq!(lines[8]["id"], 0);
    assert_eq!(lines[9]["id"], -1);
    for line in &lines[10..=12] {
        assert_eq!(line["id"], Value::Null);
        assert_eq!(line["error"]["code"], ERR_INVALID_REQUEST);
    }
    assert_eq!(lines[13]["id"], 10);
    assert_eq!(lines[13]["error"]["code"], ERR_METHOD_NOT_FOUND);
    assert_eq!(lines[14]["id"], 11);
    assert_eq!(lines[14]["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(lines[15]["id"], Value::Null);
    assert_eq!(lines[15]["error"]["code"], ERR_INVALID_REQUEST);
    for line in &lines[16..=18] {
        assert_eq!(line["id"], Value::Null);
        assert_eq!(line["error"]["code"], ERR_INVALID_REQUEST);
    }
    assert_eq!(lines[19]["id"], 13);
    assert_eq!(lines[19]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[20]["id"], 14);
    assert_eq!(lines[20]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[21]["id"], 99);
    assert_eq!(lines[21]["result"]["session_rev"], 1);
    assert_eq!(d.store().read_events(&auth.profile_id, 0).unwrap().len(), 2);

    // Oversized frame at EOF without a trailing newline still returns -32600 cleanly.
    let eof_oversized = vec![b'x'; MAX_STDIO_LINE_BYTES + 10];
    let mut eof_out = Vec::new();
    serve_stdio(
        &d,
        &auth,
        BufReader::with_capacity(64, Cursor::new(eof_oversized)),
        &mut eof_out,
    )
    .unwrap();
    let eof_resp: Value = serde_json::from_str(String::from_utf8(eof_out).unwrap().trim()).unwrap();
    assert_eq!(eof_resp["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(eof_resp["id"], Value::Null);

    // EINTR during BufRead::fill_buf is retried without dropping or corrupting the request.
    let eintr_reader = InterruptingReader::new(
        b"{\"jsonrpc\":\"2.0\",\"id\":\"eintr-ok\",\"method\":\"profile.summary\"}\n".to_vec(),
        7,
    );
    let mut eintr_out = Vec::new();
    serve_stdio(&d, &auth, eintr_reader, &mut eintr_out).unwrap();
    let eintr_resp: Value =
        serde_json::from_str(String::from_utf8(eintr_out).unwrap().trim()).unwrap();
    assert_eq!(eintr_resp["id"], "eintr-ok");
    assert_eq!(eintr_resp["result"]["profile_id"], "stdio-edge");

    // Direct handle_request also rejects invalid id variants with id: null and -32600.
    for bad_id in [json!(true), json!([1]), json!({"k": "v"})] {
        let resp = call_mem(&d, &auth, bad_id, METHOD_PROFILE_SUMMARY, json!({}));
        assert_eq!(resp.id, Value::Null);
        assert_eq!(resp.error.unwrap().code, ERR_INVALID_REQUEST);
    }

    // Scalar numeric and boolean params are rejected with -32602.
    for bad_params in [json!(123), json!(false)] {
        let resp = call_mem(&d, &auth, 55, METHOD_PROFILE_SUMMARY, bad_params);
        assert_eq!(resp.error.unwrap().code, ERR_INVALID_PARAMS);
    }
}

#[test]
fn multi_tenant_profile_isolation_dispatcher_stdio_and_binary() {
    let d = new_mem_dispatcher(1_700_000_000_000);
    let profiles = ["alice", "alice-2", "alice_2"];
    let shared_req = Uuid::new_v4();

    // All prefix-similar profiles reuse the exact same request_id and session_id with
    // distinct payloads and never collide or leak state.
    let mut modes = BTreeMap::new();
    modes.insert("alice", "practice");
    modes.insert("alice-2", "review");
    modes.insert("alice_2", "consolidation");

    for profile in profiles {
        let auth = AuthContext::new(profile);
        let resp = call_mem(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": shared_req,
                "session_rev": 0,
                "session_id": "shared-session",
                "mode": modes[profile]
            }),
        );
        let res = resp.result.unwrap();
        assert_eq!(res["idempotent_replay"], false);
        assert_eq!(res["mode"], modes[profile]);
        assert_eq!(res["session_rev"], 1);
    }

    // Advance only "alice" across consecutive serve_stdio calls with alternating AuthContexts.
    let alice = AuthContext::new("alice");
    let alice_dash = AuthContext::new("alice-2");
    let mut out = Vec::new();
    let alice_input = format!(
        "{}\n{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": METHOD_ATTEMPT_SUBMIT,
            "params": {
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "shared-session",
                "input": "tok_a tok_b"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": METHOD_PROFILE_SUMMARY,
            "params": { "profile_id": "alice-2" }
        })
    );
    serve_stdio(
        &d,
        &alice,
        BufReader::new(Cursor::new(alice_input)),
        &mut out,
    )
    .unwrap();
    let alice_lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(alice_lines[0]["result"]["completed"], true);
    assert_eq!(alice_lines[1]["error"]["code"], ERR_INVALID_PARAMS);

    let mut out2 = Vec::new();
    let dash_input = format!(
        "{}\n{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": METHOD_PROFILE_SUMMARY,
            "params": {}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": METHOD_SESSION_RESUME,
            "params": { "session_id": "shared-session" }
        })
    );
    serve_stdio(
        &d,
        &alice_dash,
        BufReader::new(Cursor::new(dash_input)),
        &mut out2,
    )
    .unwrap();
    let dash_lines: Vec<Value> = String::from_utf8(out2)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(dash_lines[0]["result"]["profile_id"], "alice-2");
    assert_eq!(dash_lines[0]["result"]["total_prompts_completed"], 0);
    assert_eq!(dash_lines[1]["result"]["session_rev"], 1);
    assert_eq!(
        dash_lines[1]["result"]["active_prompt"]["turn_id"],
        "turn_1"
    );
    assert!(
        dash_lines[1]["result"]["active_prompt"]
            .get("prompt_id")
            .is_none()
    );

    // Consecutive kg-rpc-stdio child processes sharing one on-disk .redb stay isolated.
    let bin = env!("CARGO_BIN_EXE_kg-rpc-stdio");
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("shared_tenants.redb");

    let run_bin = |args: &[&str], stdin_data: &str| {
        let mut child = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(stdin_data.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };

    let out_a = run_bin(
        &["--db", db_path.to_str().unwrap(), "--profile", "tenant-a"],
        &format!(
            "{}\n{}\n",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": METHOD_SESSION_NEXT,
                "params": valid_params_for(METHOD_SESSION_NEXT, Uuid::new_v4(), 0, "s1")
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": METHOD_ATTEMPT_SUBMIT,
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 1,
                    "session_id": "s1",
                    "input": "tok_a tok_b"
                }
            })
        ),
    );
    assert!(out_a.status.success());

    let out_b = run_bin(
        &["--db", db_path.to_str().unwrap(), "--profile", "tenant-b"],
        &format!(
            "{}\n",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": METHOD_PROFILE_SUMMARY,
                "params": {}
            })
        ),
    );
    assert!(out_b.status.success());
    let summary_b: Value =
        serde_json::from_str(String::from_utf8(out_b.stdout).unwrap().trim()).unwrap();
    assert_eq!(summary_b["result"]["profile_id"], "tenant-b");
    assert_eq!(summary_b["result"]["total_prompts_completed"], 0);
    assert_eq!(summary_b["result"]["session_count"], 0);

    // Binary rejects missing flags, unknown flags, and a DB inside a Git repository.
    assert!(!run_bin(&[], "").status.success());
    assert!(!run_bin(&["--bogus"], "").status.success());
    let fake_repo = tmp.path().join("fake-repo");
    std::fs::create_dir_all(fake_repo.join(".git")).unwrap();
    let bad_db = fake_repo.join("learner.redb");
    assert!(
        !run_bin(&["--db", bad_db.to_str().unwrap()], "")
            .status
            .success()
    );

    // --in-memory mode runs cleanly.
    let out_mem = run_bin(
        &["--in-memory", "--profile", "ephemeral"],
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"profile.summary\"}\n",
    );
    assert!(out_mem.status.success());
    let mem_resp: Value =
        serde_json::from_str(String::from_utf8(out_mem.stdout).unwrap().trim()).unwrap();
    assert_eq!(mem_resp["result"]["profile_id"], "ephemeral");
}

#[test]
fn http_transport_hardening_edge_cases() {
    let d = Arc::new(new_mem_dispatcher(1_700_000_000_000));

    let non_loopback = HttpRpcConfig {
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        auth_token: "tok".to_owned(),
        profile_id: "u".to_owned(),
    };
    assert!(matches!(
        HttpRpcServer::start(non_loopback, Arc::clone(&d)),
        Err(HttpServerError::NonLoopbackBind(_))
    ));

    let server = HttpRpcServer::start(HttpRpcConfig::loopback(0, "tok-123", "http-u"), d).unwrap();
    let addr = server.addr();

    let not_found = raw_http_bytes(
        addr,
        b"GET /nope HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(not_found.starts_with("HTTP/1.1 404"));

    let put_rpc = raw_http_bytes(
        addr,
        b"PUT /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: tok-123\r\nConnection: close\r\n\r\n",
    );
    assert!(put_rpc.starts_with("HTTP/1.1 405"));

    let body = r#"{"jsonrpc":"2.0","id":null,"method":"profile.summary"}"#;
    for bad_ct in ["text/plain", "application/json-evil"] {
        let req = format!(
            "POST /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: tok-123\r\nContent-Type: {bad_ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = raw_http_bytes(addr, req.as_bytes());
        assert!(resp.starts_with("HTTP/1.1 415"), "{bad_ct}: {resp}");
    }

    // application/json with charset parameter and explicit id: null returns 200.
    let ok_req = format!(
        "POST /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: tok-123\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let ok_resp = raw_http_bytes(addr, ok_req.as_bytes());
    assert!(ok_resp.starts_with("HTTP/1.1 200"));
    let parsed: Value = serde_json::from_str(ok_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(parsed["id"], Value::Null);
    assert_eq!(parsed["result"]["profile_id"], "http-u");

    // Notification returns 204 No Content.
    let notif = r#"{"jsonrpc":"2.0","method":"profile.summary"}"#;
    let notif_req = format!(
        "POST /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: tok-123\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{notif}",
        notif.len()
    );
    let notif_resp = raw_http_bytes(addr, notif_req.as_bytes());
    assert!(notif_resp.starts_with("HTTP/1.1 204"));

    // Invalid UTF-8 body returns 400.
    let mut bad_utf8 = b"POST /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: tok-123\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n".to_vec();
    bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
    let bad_utf8_resp = raw_http_bytes(addr, &bad_utf8);
    assert!(bad_utf8_resp.starts_with("HTTP/1.1 400"));

    // Body exceeding MAX_HTTP_BODY_BYTES returns 413.
    let too_big = vec![b' '; MAX_HTTP_BODY_BYTES + 1];
    let mut big_req = b"POST /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: tok-123\r\nContent-Type: application/json\r\nContent-Length: ".to_vec();
    big_req.extend_from_slice(too_big.len().to_string().as_bytes());
    big_req.extend_from_slice(b"\r\nConnection: close\r\n\r\n");
    big_req.extend_from_slice(&too_big);
    let big_resp = raw_http_bytes(addr, &big_req);
    assert!(big_resp.starts_with("HTTP/1.1 413"));

    server.shutdown();
}

#[test]
fn admin_srs_inspector_is_fail_closed_and_excluded_from_supported_methods() {
    assert!(!SUPPORTED_METHODS.contains(&METHOD_ADMIN_SRS_INSPECTOR));

    let d_disabled = new_mem_dispatcher(1_700_000_000_000);
    assert!(!d_disabled.admin_inspector_enabled());
    let auth = AuthContext::new("adm-disabled");
    let err = call_mem(&d_disabled, &auth, 1, METHOD_ADMIN_SRS_INSPECTOR, json!({}))
        .error
        .expect("admin.srs_inspector must fail when disabled");
    assert_eq!(err.code, ERR_UNAUTHORIZED);
}

#[test]
fn admin_clock_advance_is_fail_closed_monotonic_and_excluded_from_supported_methods() {
    assert!(!SUPPORTED_METHODS.contains(&METHOD_ADMIN_CLOCK_ADVANCE));

    let auth = AuthContext::new("clock-test");

    // Disabled by default even on FixedClock.
    let d_default = new_mem_dispatcher(1_700_000_000_000);
    assert!(!d_default.virtual_clock_enabled());
    let err_default = call_mem(
        &d_default,
        &auth,
        1,
        METHOD_ADMIN_CLOCK_ADVANCE,
        json!({ "target_unix_ms": 1_700_000_001_000_i64 }),
    )
    .error
    .expect("admin.clock_advance must fail closed by default");
    assert_eq!(err_default.code, ERR_UNAUTHORIZED);

    // SystemClock fails closed even if virtual_clock_enabled were toggled.
    let d_sys = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        SymbolicFixtureEngine,
        SystemClock,
    )
    .with_virtual_clock(true);
    let err_sys = d_sys
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(2)),
                method: METHOD_ADMIN_CLOCK_ADVANCE.to_owned(),
                params: Some(json!({ "target_unix_ms": 1_800_000_000_000_i64 })),
            },
        )
        .error
        .expect("SystemClock must reject virtual clock advance");
    assert_eq!(err_sys.code, ERR_INVALID_PARAMS);

    // Enabled FixedClock advances monotonically and rejects backwards/negative jumps.
    let d_virtual = new_mem_dispatcher(1_700_000_000_000).with_virtual_clock(true);
    assert!(d_virtual.virtual_clock_enabled());
    let ok = call_mem(
        &d_virtual,
        &auth,
        3,
        METHOD_ADMIN_CLOCK_ADVANCE,
        json!({ "target_unix_ms": 1_700_086_400_000_i64 }),
    );
    assert_eq!(ok.result.unwrap()["now_ms"], 1_700_086_400_000_i64);

    let err_back = call_mem(
        &d_virtual,
        &auth,
        4,
        METHOD_ADMIN_CLOCK_ADVANCE,
        json!({ "target_unix_ms": 1_700_000_000_000_i64 }),
    )
    .error
    .expect("backwards clock jump must fail");
    assert_eq!(err_back.code, ERR_INVALID_PARAMS);

    let err_neg = call_mem(
        &d_virtual,
        &auth,
        5,
        METHOD_ADMIN_CLOCK_ADVANCE,
        json!({ "target_unix_ms": -1 }),
    )
    .error
    .expect("negative timestamp must fail");
    assert_eq!(err_neg.code, ERR_INVALID_PARAMS);
}
