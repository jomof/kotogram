#![forbid(unsafe_code)]

pub mod core_engine;
pub mod dispatcher;
pub mod engine;
pub(crate) mod guidance;
pub mod http;
pub mod pack;
pub mod placement;
pub mod protocol;
pub mod stdio;
pub mod trust;
pub mod turn_reward;
pub(crate) mod vocab_rpc;

pub use core_engine::{
    CoreSessionEngine, DealMode, LiveCorpusOutcome, LiveCorpusRequest, LiveCorpusSelector,
    LpLapseSummary, ProfileReplayInspection,
};
pub use dispatcher::RpcDispatcher;
pub use engine::{EngineCommand, EngineError, EngineOutput, SessionEngine, SymbolicFixtureEngine};
pub use http::{HttpRpcConfig, HttpRpcServer, HttpServerError};
pub use pack::{
    AnswerGlossPart, LoadedPreviewPack, MAX_PACK_BYTES, PREVIEW_PACK_SCHEMA, PackLoadError,
    PreviewPack, PreviewPackItem, PreviewPackLabels, RubySegment, SelfTeachExample,
    TeachExampleParts, contains_raw_lp_id, is_kana_for_ruby_reading, is_kanji_for_ruby,
    load_preview_pack, merge_ruby_segments, near_miss_hint_leaks_answer, parse_preview_pack_bytes,
    sha256_hex, split_ruby_segments,
};
pub use turn_reward::{TurnReward, TurnRewardChange, project_turn_reward_from_last_question_json};
pub use protocol::{
    AdminClockAdvanceParams, AdminSrsInspectorParams, ClientCapabilities, ClientGradingMode,
    ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_NO_ACTIVE_PROMPT, ERR_PARSE, ERR_SESSION_REV_CONFLICT, ERR_STORE,
    ERR_UNAUTHORIZED, FeedbackKind, FlushActionKind, FlushBatchAction, JSONRPC_VERSION,
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, METHOD_ADMIN_CLOCK_ADVANCE,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT,
    METHOD_PLACEMENT_DISMISS_OFFER, METHOD_PLACEMENT_EXIT, METHOD_PLACEMENT_START,
    METHOD_PROFILE_BOOST_DAILY_NEW, METHOD_PROFILE_SUMMARY, METHOD_SESSION_FLUSH_BATCH,
    METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PLACEMENT_METHODS, PlacementDismissOfferParams, PlacementExitParams, PlacementStartParams,
    ProfileBoostDailyNewParams, SUPPORTED_METHODS, SessionFlushBatchParams, SessionMode,
    SessionPrefetchBatchParams, SessionResumeParams,
};
pub use stdio::{MAX_STDIO_LINE_BYTES, serve_stdio};
pub use trust::{AuthContext, Clock, FORBIDDEN_CLIENT_FIELDS, FixedClock, SystemClock};

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor, Read, Write};
    use std::net::TcpStream;
    use std::sync::Arc;

    use kg_store::{EventStore, RedbEventStore};
    use serde_json::{Value, json};
    use uuid::Uuid;

    use super::*;

    fn test_dispatcher() -> RpcDispatcher<RedbEventStore, SymbolicFixtureEngine, FixedClock> {
        let store = RedbEventStore::in_memory().unwrap();
        RpcDispatcher::new(
            store,
            SymbolicFixtureEngine,
            FixedClock::new(1_700_000_000_000),
        )
    }

    fn call(
        d: &RpcDispatcher<RedbEventStore, SymbolicFixtureEngine, FixedClock>,
        auth: &AuthContext,
        id: u64,
        method: &str,
        params: Value,
    ) -> JsonRpcResponse {
        let req = JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(id)),
            method: method.to_owned(),
            params: Some(params),
        };
        d.handle_request(auth, req)
    }

    #[test]
    fn covers_all_eight_methods_idempotency_conflict_and_no_answer_leak() {
        let d = test_dispatcher();
        let auth = AuthContext::new("learner-rpc");

        // 1. session.next
        let r1 = call(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "mode": "practice"
            }),
        );
        assert!(r1.error.is_none(), "unexpected error: {:?}", r1.error);
        let next_res = r1.result.unwrap();
        assert_eq!(next_res["session_rev"], 1);
        assert_eq!(next_res["symbolic_fixture"], true);
        assert_eq!(next_res["rubric_points"], 0);
        assert_eq!(next_res["prompt"]["turn_id"], "turn_1");
        assert_eq!(next_res["prompt"]["more_needed"], true);
        assert!(next_res["prompt"].get("prompt_id").is_none());
        assert!(next_res["prompt"].get("slot_count").is_none());
        assert!(next_res["prompt"].get("display_mask").is_none());
        assert!(next_res["prompt"].get("target_lp_ids").is_none());
        // Verify ZERO answer-key or answer-structure leakage in serialized prompt view.
        let serialized_next = serde_json::to_string(&next_res).unwrap();
        for forbidden in [
            "tok_a",
            "tok_b",
            "sym_prompt_001",
            "slot_a",
            "slot_b",
            "lp:sym",
        ] {
            assert!(
                !serialized_next.contains(forbidden),
                "leaked {forbidden} in {serialized_next}"
            );
        }

        // 2. attempt.apply (wrong input records unaided_error)
        let r2 = call(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "input": "wrong_tok"
            }),
        );
        assert_eq!(r2.result.unwrap()["accepted"], false);

        // 3. session.hint (increments hint level, never leaks tok_a/tok_b)
        let r3 = call(
            &d,
            &auth,
            3,
            METHOD_SESSION_HINT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 2,
                "session_id": "s1"
            }),
        );
        let hint_res = r3.result.unwrap();
        assert_eq!(hint_res["hint_level"], 1);
        assert_eq!(hint_res["hint_applied"], true);
        assert!(hint_res.get("hint_target_slot").is_none());
        assert!(hint_res.get("hint_target_lp").is_none());
        assert!(hint_res.get("prompt_id").is_none());
        let hint_json = serde_json::to_string(&hint_res).unwrap();
        assert!(!hint_json.contains("tok_a"));
        assert!(!hint_json.contains("slot_a"));
        assert!(!hint_json.contains("lp:sym_a"));

        // 4. attempt.apply out-of-order fill (slot_b before slot_a)
        let r4 = call(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "input": "tok_b"
            }),
        );
        let apply_res = r4.result.unwrap();
        assert_eq!(apply_res["accepted"], true);
        assert_eq!(apply_res["more_needed"], true);
        assert_eq!(apply_res["placed_fragments"], json!(["tok_b"]));
        assert!(apply_res.get("matched_slot").is_none());
        assert!(apply_res.get("display_mask").is_none());
        assert!(apply_res.get("prompt_id").is_none());
        assert!(apply_res.get("recorded_evidence").is_none());

        // 5. session.resume (read-only, returns leak-free placed fragments & current rev=4)
        let r5 = call(
            &d,
            &auth,
            5,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        );
        let resume_res = r5.result.unwrap();
        assert_eq!(resume_res["session_rev"], 4);
        assert_eq!(resume_res["active_prompt"]["turn_id"], "turn_1");
        assert_eq!(
            resume_res["active_prompt"]["placed_fragments"],
            json!(["tok_b"])
        );
        assert_eq!(resume_res["active_prompt"]["more_needed"], true);
        assert!(resume_res["active_prompt"].get("display_mask").is_none());
        assert!(resume_res["active_prompt"].get("prompt_id").is_none());
        assert!(resume_res["active_prompt"].get("slot_count").is_none());
        assert!(resume_res["active_prompt"].get("target_lp_ids").is_none());

        // 6. attempt.submit finishes remaining slot_a AND tests post-completion idempotent retry!
        let submit_req_id = Uuid::new_v4();
        let submit_params = json!({
            "request_id": submit_req_id,
            "session_rev": 4,
            "session_id": "s1",
            "input": "tok_a"
        });
        let r6 = call(&d, &auth, 6, METHOD_ATTEMPT_SUBMIT, submit_params.clone());
        let submit_res = r6.result.unwrap();
        assert_eq!(submit_res["completed"], true);
        assert_eq!(submit_res["session_rev"], 5);
        assert_eq!(submit_res["idempotent_replay"], false);

        // Retry exact same attempt.submit AFTER prompt was already cleared and rev moved to 5!
        let r6_retry = call(&d, &auth, 60, METHOD_ATTEMPT_SUBMIT, submit_params);
        assert!(
            r6_retry.error.is_none(),
            "retry failed: {:?}",
            r6_retry.error
        );
        let retry_res = r6_retry.result.unwrap();
        assert_eq!(retry_res["completed"], true);
        assert_eq!(retry_res["session_rev"], 5);
        assert_eq!(retry_res["idempotent_replay"], true);

        // Reusing submit_req_id with mutated payload fails with ERR_IDEMPOTENCY_PAYLOAD_MISMATCH.
        let r6_tamper = call(
            &d,
            &auth,
            61,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": submit_req_id,
                "session_rev": 4,
                "session_id": "s1",
                "input": "tok_TAMPER"
            }),
        );
        assert_eq!(
            r6_tamper.error.unwrap().code,
            ERR_IDEMPOTENCY_PAYLOAD_MISMATCH
        );

        // 7. Start next prompt and call session.give_up (also testing stale session_rev conflict).
        let stale = call(
            &d,
            &auth,
            70,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 4, // stale! current is 5
                "session_id": "s1"
            }),
        );
        assert_eq!(stale.error.unwrap().code, ERR_SESSION_REV_CONFLICT);

        let r7 = call(
            &d,
            &auth,
            7,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 5,
                "session_id": "s1"
            }),
        );
        let r7_res = r7.result.unwrap();
        assert_eq!(r7_res["prompt"]["turn_id"], "turn_2");
        assert!(r7_res["prompt"].get("prompt_id").is_none());

        let r8 = call(
            &d,
            &auth,
            8,
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 6,
                "session_id": "s1"
            }),
        );
        let give_up_res = r8.result.unwrap();
        assert_eq!(give_up_res["given_up"], true);
        assert_eq!(give_up_res["prompt_id"], "sym_prompt_002");
        // Untouched unfilled slots settle as `unobserved` (never false `unaided_error`).
        let give_up_ev = give_up_res["recorded_evidence"].as_array().unwrap();
        assert_eq!(give_up_ev.len(), 2);
        assert!(give_up_ev.iter().all(|e| e["kind"] == "unobserved"));

        // 8. feedback.submit via opaque turn_id (unseen_alt_challenge -> neutral abstain_unseen_alt)
        let r9 = call(
            &d,
            &auth,
            9,
            METHOD_FEEDBACK_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 7,
                "session_id": "s1",
                "turn_id": "turn_2",
                "kind": "unseen_alt_challenge",
                "note": "symbolic alt note"
            }),
        );
        let fb_res = r9.result.unwrap();
        assert_eq!(fb_res["neutral_abstain_recorded"], true);
        assert_eq!(fb_res["turn_id"], "turn_2");
        assert!(fb_res.get("prompt_id").is_none());
        assert!(
            fb_res["ticket_id"]
                .as_str()
                .unwrap()
                .starts_with("tkt_turn_2_")
        );

        // 9. profile.summary (read-only; verify unaided_error was never erased by later retry
        //    and untouched give-up recorded unobserved rather than unaided_error!)
        let r10 = call(&d, &auth, 10, METHOD_PROFILE_SUMMARY, json!({}));
        let summary = r10.result.unwrap();
        assert_eq!(summary["profile_id"], "learner-rpc");
        assert_eq!(summary["total_prompts_completed"], 1);
        assert_eq!(summary["feedback_submitted"], 1);
        assert_eq!(summary["lp_evidence"]["lp:sym_a"]["unaided_error"], 1);
        assert_eq!(summary["lp_evidence"]["lp:sym_a"]["assisted_or_hint"], 1);
        assert_eq!(summary["lp_evidence"]["lp:sym_c"]["unobserved"], 1);
        assert_eq!(summary["lp_evidence"]["lp:sym_c"]["unaided_error"], 0);
        assert_eq!(summary["lp_evidence"]["lp:sym_c"]["abstain_unseen_alt"], 1);
    }

    #[test]
    fn rejects_all_untrusted_client_fields_across_methods() {
        let d = test_dispatcher();
        let auth = AuthContext::new("learner-trust");

        let hostile_payloads = [
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "grade": "unaided_correct"
            }),
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "clock": 999999999999i64
            }),
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "timestamp": "2026-01-01T00:00:00Z"
            }),
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "answer_key": "tok_a"
            }),
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "profile_id": "victim-tenant"
            }),
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "score": 10000
            }),
        ];

        for (idx, payload) in hostile_payloads.into_iter().enumerate() {
            let resp = call(&d, &auth, idx as u64, METHOD_SESSION_NEXT, payload);
            let err = resp.error.expect("hostile client payload must be rejected");
            assert_eq!(err.code, ERR_INVALID_PARAMS);
            assert_eq!(err.data.as_ref().unwrap()["code"], "UNTRUSTED_CLIENT_FIELD");
        }

        // Zero events committed after rejected calls.
        assert!(
            d.store()
                .read_events("learner-trust", 0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn stdio_transport_handles_ndjson_roundtrip_and_parse_errors() {
        let d = test_dispatcher();
        let auth = AuthContext::new("stdio-learner");

        let req_id = Uuid::new_v4();
        let input = format!(
            "{}\n{}\n{}\n\n{}\n",
            "not valid json",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": {
                    "request_id": req_id,
                    "session_rev": 0,
                    "session_id": "stdio-s1"
                }
            }),
            // Notification (no id) -> produces no output line.
            json!({
                "jsonrpc": "2.0",
                "method": "profile.summary",
                "params": {}
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "profile.summary",
                "params": {}
            })
        );

        let mut output = Vec::new();
        serve_stdio(&d, &auth, BufReader::new(Cursor::new(input)), &mut output).unwrap();
        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        assert_eq!(lines.len(), 3); // parse error + id:1 + id:2 (notification suppressed)
        assert_eq!(lines[0]["error"]["code"], ERR_PARSE);
        assert_eq!(lines[1]["id"], 1);
        assert_eq!(lines[1]["result"]["session_rev"], 1);
        assert_eq!(lines[2]["id"], 2);
        assert_eq!(lines[2]["result"]["profile_id"], "stdio-learner");
    }

    fn raw_http_request(addr: std::net::SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut buf = String::new();
        stream.read_to_string(&mut buf).unwrap();
        buf
    }

    #[test]
    fn http_transport_enforces_fail_closed_token_auth_and_post_only_rpc() {
        let d = Arc::new(test_dispatcher());

        // Fail-closed: empty token must refuse to bind.
        let empty_err = HttpRpcServer::start(
            HttpRpcConfig::loopback(0, "   ", "http-learner"),
            Arc::clone(&d),
        )
        .err()
        .unwrap();
        assert!(matches!(empty_err, HttpServerError::EmptyAuthToken));

        let server = HttpRpcServer::start(
            HttpRpcConfig::loopback(0, "secret-token-xyz", "http-learner"),
            Arc::clone(&d),
        )
        .unwrap();
        let addr = server.addr();

        // 1. GET /health succeeds without leaking private learner state.
        let health = raw_http_request(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200"));
        assert!(health.contains("http-jsonrpc-2.0"));
        assert!(!health.contains("http-learner"));

        // 2. GET /rpc is rejected with 405 (private reads must use POST).
        let get_rpc = raw_http_request(
            addr,
            "GET /rpc HTTP/1.1\r\nHost: localhost\r\nX-Sidecar-Token: secret-token-xyz\r\nConnection: close\r\n\r\n",
        );
        assert!(get_rpc.starts_with("HTTP/1.1 405"));

        // 3. POST /rpc without token -> 401.
        let rpc_body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "profile.summary",
            "params": {}
        })
        .to_string();
        let unauth = raw_http_request(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                rpc_body.len(),
                rpc_body
            ),
        );
        assert!(unauth.starts_with("HTTP/1.1 401"));

        // 4. POST /rpc with valid X-Sidecar-Token -> 200 + profile.summary.
        let authed = raw_http_request(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Sidecar-Token: secret-token-xyz\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                rpc_body.len(),
                rpc_body
            ),
        );
        assert!(authed.starts_with("HTTP/1.1 200"));
        let body_part = authed.split("\r\n\r\n").nth(1).unwrap();
        let parsed: Value = serde_json::from_str(body_part).unwrap();
        assert_eq!(parsed["result"]["profile_id"], "http-learner");

        // 5. POST /rpc with Authorization: Bearer <token> also succeeds; wrong token -> 401.
        let bearer_ok = raw_http_request(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAuthorization: Bearer secret-token-xyz\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                rpc_body.len(),
                rpc_body
            ),
        );
        assert!(bearer_ok.starts_with("HTTP/1.1 200"));

        let wrong_tok = raw_http_request(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Sidecar-Token: wrong-token\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                rpc_body.len(),
                rpc_body
            ),
        );
        assert!(wrong_tok.starts_with("HTTP/1.1 401"));

        server.shutdown();
    }

    #[test]
    fn stdio_rejects_oversized_frame_and_continues_cleanly() {
        let d = test_dispatcher();
        let auth = AuthContext::new("frame-learner");
        let giant = format!(
            "{}\n{}\n",
            "x".repeat(MAX_STDIO_LINE_BYTES + 16),
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "profile.summary",
                "params": {}
            })
        );
        let mut output = Vec::new();
        serve_stdio(&d, &auth, BufReader::new(Cursor::new(giant)), &mut output).unwrap();
        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(lines[1]["id"], 9);
        assert_eq!(lines[1]["result"]["profile_id"], "frame-learner");
    }
}
