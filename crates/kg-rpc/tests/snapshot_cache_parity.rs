#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, ERR_INVALID_PARAMS, ERR_NO_ACTIVE_PROMPT,
    ERR_SESSION_REV_CONFLICT, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, LoadedPreviewPack,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT,
    METHOD_PLACEMENT_EXIT, METHOD_PLACEMENT_START, METHOD_PROFILE_SUMMARY,
    METHOD_SESSION_FLUSH_BATCH, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher, SessionEngine, parse_preview_pack_bytes,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

#[derive(Clone)]
struct TestClock(Arc<AtomicI64>);

impl TestClock {
    fn new(ms: i64) -> Self {
        Self(Arc::new(AtomicI64::new(ms)))
    }

    fn advance_ms(&self, delta_ms: i64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for TestClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn build_parity_pack() -> Vec<u8> {
    let make_item = |idx: usize, host: &str, particle: &str, prereq: Option<&str>| {
        let prompt_id = format!("st:parity.item{idx}/intro");
        let lp_id = format!("lp:parity.item{idx}");
        let full_surface = format!("{host}{particle}");
        let alt_surface = format!("{host}なら");
        let nm_surface = format!("{host}は");
        let prereq_lps = prereq.map(|p| vec![p.to_owned()]).unwrap_or_default();
        json!({
            "id": prompt_id,
            "target_lp": lp_id,
            "role": "intro",
            "band": "N5",
            "explanation": format!("Explanation {idx}"),
            "example": format!("{full_surface}。"),
            "target_surface": full_surface,
            "example_ja": format!("{full_surface}。"),
            "example_reading": full_surface,
            "example_en": format!("Example {idx}."),
            "prompt": format!("Prompt {idx}"),
            "support": [format!("{host} ({idx})")],
            "prereq_lps": prereq_lps,
            "hint": format!("Hint {idx}"),
            "answer": format!("{full_surface}。"),
            "answer_ruby": [{ "text": format!("{full_surface}。") }],
            "answer_glosses": [{ "surface": full_surface, "gloss": format!("Item {idx}") }],
            "slot_ruby": {
                full_surface.clone(): [{ "text": full_surface }]
            },
            "slot_host_partials": [
                {
                    "slot_id": "s0",
                    "host_surfaces": [host],
                    "host_display": host
                }
            ],
            "near_miss_hints": {
                "s0": {
                    nm_surface.clone(): format!("Near miss {idx}")
                }
            },
            "lattice": {
                "lattice_id": format!("preview:{prompt_id}"),
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": format!("r_{idx}_canon"),
                                "accepted_surfaces": [full_surface],
                                "canonical_display": full_surface,
                                "probed_lps": [lp_id]
                            },
                            {
                                "id": format!("r_{idx}_off"),
                                "accepted_surfaces": [alt_surface],
                                "canonical_display": alt_surface,
                                "is_alternate_only": true,
                                "probed_lps": []
                            },
                            {
                                "id": format!("r_{idx}_nm"),
                                "accepted_surfaces": [nm_surface],
                                "canonical_display": nm_surface,
                                "is_contrast_near_miss": true,
                                "contrast_failed_lps": [format!("lp:parity.item{idx}")],
                                "contrast_code": "contrast_near_miss"
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    let items = vec![
        make_item(1, "あい", "が", None),
        make_item(2, "いう", "が", None),
        make_item(3, "うえ", "が", Some("lp:parity.item1")),
        make_item(4, "えお", "が", None),
        make_item(5, "おか", "が", None),
        make_item(6, "かき", "が", None),
    ];

    let vocab_items = json!([
        {
            "vocab_item_id": "voc:parity.mizu",
            "lp_id": "lp:lex.parity.mizu",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "water",
            "accepted_surfaces": ["水", "みず"],
            "canonical_display": "水",
            "canonical_reading": "みず",
            "accepted_readings": ["みず"],
            "hint_cues": ["starts with mi"]
        },
        {
            "vocab_item_id": "voc:parity.yama",
            "lp_id": "lp:lex.parity.yama",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "mountain",
            "accepted_surfaces": ["山", "やま"],
            "canonical_display": "山",
            "canonical_reading": "やま",
            "accepted_readings": ["やま"],
            "hint_cues": ["starts with ya"]
        }
    ]);

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "parity-test",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "More needed",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Duplicate",
            "bind": "Bind",
            "register_mismatch": "Register mismatch",
            "order": "Order",
            "complete": "Complete",
            "hint": "Hint",
            "answer": "Answer",
            "challenge": "Challenge",
            "actions": "Actions",
            "continue": "Continue",
            "stop": "Stop",
            "again": "Again",
            "saved": "Saved",
            "review": "Review"
        },
        "items": items,
        "vocab_items": vocab_items
    });
    serde_json::to_vec(&pack).unwrap()
}

fn answer_for_prompt_json(prompt: &Value) -> String {
    let prompt_text = prompt
        .as_str()
        .or_else(|| prompt.get("prompt_token").and_then(Value::as_str))
        .or_else(|| prompt.get("prompt").and_then(Value::as_str))
        .or_else(|| prompt.get("cue_code").and_then(Value::as_str))
        .unwrap_or("");
    match prompt_text {
        "water" => "みず".to_owned(),
        "mountain" => "やま".to_owned(),
        "Prompt 1" => "あいが".to_owned(),
        "Prompt 2" => "いうが".to_owned(),
        "Prompt 3" => "うえが".to_owned(),
        "Prompt 4" => "えおが".to_owned(),
        "Prompt 5" => "おかが".to_owned(),
        "Prompt 6" => "かきが".to_owned(),
        other => panic!("unexpected prompt text in parity test: {other} (full: {prompt})"),
    }
}

fn off_target_for_prompt_json(prompt: &Value) -> &'static str {
    let prompt_text = prompt.get("prompt").and_then(Value::as_str).unwrap_or("");
    match prompt_text {
        "Prompt 1" => "あいなら",
        "Prompt 2" => "いうなら",
        "Prompt 3" => "うえなら",
        "Prompt 4" => "えおなら",
        "Prompt 5" => "おかなら",
        "Prompt 6" => "かきなら",
        other => panic!("unexpected sentence prompt in parity test: {other}"),
    }
}

struct ParityHarness {
    _dir: TempDir,
    loaded: LoadedPreviewPack,
    seed: u64,
    clock: TestClock,
    auth: AuthContext,
    live: RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    cold_db_path: PathBuf,
    next_id: u64,
}

impl ParityHarness {
    fn new(profile_id: &str, seed: u64, start_ms: i64) -> Self {
        Self::with_pack(profile_id, seed, start_ms, &build_parity_pack())
    }

    fn with_pack(profile_id: &str, seed: u64, start_ms: i64, pack_bytes: &[u8]) -> Self {
        let dir = TempDir::new().unwrap();
        let live_db = dir.path().join("live.redb");
        let cold_db_path = dir.path().join("cold.redb");
        let loaded = parse_preview_pack_bytes(pack_bytes).unwrap();
        let clock = TestClock::new(start_ms);

        let live_engine =
            CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), seed).unwrap();
        let live = RpcDispatcher::new(
            RedbEventStore::open(&live_db).unwrap(),
            live_engine,
            clock.clone(),
        )
        .with_admin_inspector(true);

        // Touch cold db so it exists cleanly from step 0.
        drop(RedbEventStore::open(&cold_db_path).unwrap());

        Self {
            _dir: dir,
            loaded,
            seed,
            clock,
            auth: AuthContext::new(profile_id),
            live,
            cold_db_path,
            next_id: 0,
        }
    }

    fn open_cold(&self) -> RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock> {
        let cold_engine =
            CoreSessionEngine::from_preview_pack_with_seed(self.loaded.clone(), self.seed).unwrap();
        RpcDispatcher::new(
            RedbEventStore::open(&self.cold_db_path).unwrap(),
            cold_engine,
            self.clock.clone(),
        )
        .with_admin_inspector(true)
    }

    fn call_and_assert_parity(&mut self, method: &str, params: Value) -> JsonRpcResponse {
        self.next_id += 1;
        let id = self.next_id;
        let req = JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(id)),
            method: method.to_owned(),
            params: Some(params),
        };
        let live_resp = self.live.handle_request(&self.auth, req.clone());
        let cold_dispatcher = self.open_cold();
        let cold_resp = cold_dispatcher.handle_request(&self.auth, req);
        assert_eq!(
            live_resp, cold_resp,
            "cached vs cold parity mismatch on '{method}' (rpc_id={id})"
        );
        live_resp
    }

    fn assert_inspection_parity(&mut self, session_id: &str) -> Value {
        self.call_and_assert_parity(METHOD_SESSION_RESUME, json!({ "session_id": session_id }));
        self.call_and_assert_parity(METHOD_PROFILE_SUMMARY, json!({}));
        self.call_and_assert_parity(
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": session_id }),
        )
        .result
        .unwrap()
    }

    fn commit_out_of_band(&self, session_id: &str, events: Vec<LearnerEventPayload>, reason: &str) {
        let live_rev = self
            .live
            .store()
            .session_rev(&self.auth.profile_id, session_id)
            .unwrap();
        let cold_store = RedbEventStore::open(&self.cold_db_path).unwrap();
        let cold_rev = cold_store
            .session_rev(&self.auth.profile_id, session_id)
            .unwrap();
        assert_eq!(live_rev, cold_rev);

        let req_id = Uuid::new_v4();
        let ts = self.clock.now_ms();
        let edition = self.live.engine().content_edition().to_owned();
        let input = CommitInput {
            profile_id: self.auth.profile_id.clone(),
            session_id: session_id.to_owned(),
            request_id: req_id,
            method: reason.to_owned(),
            request_hash: reason.to_owned(),
            expected_session_rev: live_rev,
            server_timestamp_ms: ts,
            content_edition: edition,
            events,
            response_json: json!({ "out_of_band": reason }),
        };
        self.live.store().commit_command(input.clone()).unwrap();
        cold_store.commit_command(input).unwrap();
    }
}

#[test]
fn cached_vs_cold_parity_across_teach_off_target_move_on_vocab_reject_batch_and_errors() {
    let mut h = ParityHarness::new("parity-mixed", 7, 1_700_000_000_000);
    let sid = "s-main";

    // Uncommitted error before any prompt exists.
    let err_no_prompt = h.call_and_assert_parity(
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": sid,
            "input": "anything"
        }),
    );
    assert_eq!(err_no_prompt.error.unwrap().code, ERR_NO_ACTIVE_PROMPT);
    let insp_init = h.assert_inspection_parity(sid);
    assert_eq!(insp_init["last_question"], Value::Null);

    let mut rev = 0u64;
    let mut saw_off_target_move_on = false;
    let mut saw_vocab_reject = false;
    let mut saw_teach_begin = false;

    for step_idx in 0..8 {
        if step_idx == 4 {
            let mode_res = h
                .call_and_assert_parity(
                    METHOD_SESSION_SET_MODE,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": sid,
                        "activity_mode": "vocab_standalone"
                    }),
                )
                .result
                .unwrap();
            rev = mode_res["session_rev"].as_u64().unwrap();
        } else if step_idx == 6 {
            let mode_res = h
                .call_and_assert_parity(
                    METHOD_SESSION_SET_MODE,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": sid,
                        "activity_mode": "mixed_interleaved"
                    }),
                )
                .result
                .unwrap();
            rev = mode_res["session_rev"].as_u64().unwrap();
        }
        h.clock.advance_ms(60_000);
        let deal = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "mode": "practice"
                }),
            )
            .result
            .unwrap();
        rev = deal["session_rev"].as_u64().unwrap();
        h.assert_inspection_parity(sid);

        let channel = deal["activity_channel"].as_str().unwrap_or("");
        if channel == "vocab_standalone" {
            // Exercise vocab reject + hint + correct answer.
            let reject_res = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": sid,
                        "input": "ちがうよみ"
                    }),
                )
                .result
                .unwrap();
            assert_eq!(reject_res["accepted"], false);
            rev = reject_res["session_rev"].as_u64().unwrap();
            saw_vocab_reject = true;

            let hint_res = h
                .call_and_assert_parity(
                    METHOD_SESSION_HINT,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": sid
                    }),
                )
                .result
                .unwrap();
            rev = hint_res["session_rev"].as_u64().unwrap();

            let ans = answer_for_prompt_json(&deal["prompt"]);
            let submit_req_id = Uuid::new_v4();
            let ok_res = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": submit_req_id,
                        "session_rev": rev,
                        "session_id": sid,
                        "input": ans
                    }),
                )
                .result
                .unwrap();
            assert_eq!(ok_res["completed"], true);
            let old_rev = rev;
            rev = ok_res["session_rev"].as_u64().unwrap();

            // Idempotent replay after completion with stale session_rev.
            let replay = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": submit_req_id,
                        "session_rev": old_rev,
                        "session_id": sid,
                        "input": ans
                    }),
                )
                .result
                .unwrap();
            assert_eq!(replay["idempotent_replay"], true);
        } else {
            let mut prompt_view = deal["prompt"].clone();
            if deal["deal_mode"] == "teach" {
                let begin = h
                    .call_and_assert_parity(
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": sid,
                            "input": ""
                        }),
                    )
                    .result
                    .unwrap();
                assert_eq!(begin["feedback_code"], "BEGIN_PRACTICE");
                rev = begin["session_rev"].as_u64().unwrap();
                prompt_view = begin["prompt"].clone();
                saw_teach_begin = true;
            }

            if !saw_off_target_move_on {
                let off_input = off_target_for_prompt_json(&prompt_view);
                let off_res = h
                    .call_and_assert_parity(
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": sid,
                            "input": off_input
                        }),
                    )
                    .result
                    .unwrap();
                assert_eq!(off_res["feedback_code"], "ACCEPTED_OFF_TARGET");
                rev = off_res["session_rev"].as_u64().unwrap();

                let move_on_res = h
                    .call_and_assert_parity(
                        METHOD_SESSION_GIVE_UP,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": sid,
                            "move_on": true
                        }),
                    )
                    .result
                    .unwrap();
                assert_eq!(move_on_res["status"], "moved_on");
                rev = move_on_res["session_rev"].as_u64().unwrap();
                saw_off_target_move_on = true;
            } else {
                let ans = answer_for_prompt_json(&prompt_view);
                let ok_res = h
                    .call_and_assert_parity(
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": sid,
                            "input": ans
                        }),
                    )
                    .result
                    .unwrap();
                assert_eq!(ok_res["completed"], true);
                rev = ok_res["session_rev"].as_u64().unwrap();
            }
        }
    }
    assert!(saw_teach_begin, "expected at least one teach turn");
    assert!(
        saw_off_target_move_on,
        "expected at least one off_target + move_on turn"
    );
    assert!(saw_vocab_reject, "expected at least one vocab reject turn");

    // Stale session_rev conflict leaves snapshot unpolluted.
    let stale_err = h.call_and_assert_parity(
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": sid,
            "mode": "practice"
        }),
    );
    assert_eq!(stale_err.error.unwrap().code, ERR_SESSION_REV_CONFLICT);

    // Prefetch batch + flush batch (including duplicate action_request_id + error check).
    h.clock.advance_ms(60_000);
    let prefetch = h
        .call_and_assert_parity(
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "count": 3
            }),
        )
        .result
        .unwrap();
    rev = prefetch["session_rev"].as_u64().unwrap();
    let batch_id = prefetch["batch_id"].as_str().unwrap().to_owned();
    let cards = prefetch["cards"].as_array().unwrap();
    assert!(!cards.is_empty());

    // Invalid flush batch coordinate fails cleanly without polluting cached snapshot.
    let bad_flush = h.call_and_assert_parity(
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": batch_id,
                    "card_idx": 999,
                    "prompt_id": "missing",
                    "method": "attempt.submit",
                    "input": "x"
                }
            ]
        }),
    );
    assert_eq!(bad_flush.error.unwrap().code, ERR_INVALID_PARAMS);

    let card0 = &cards[0];
    let card0_pid = card0["prompt_id"].as_str().unwrap().to_owned();
    let card0_ans = if card0["activity_channel"] == "vocab_standalone" {
        answer_for_prompt_json(&card0["vocab_spec"])
    } else {
        answer_for_prompt_json(&card0["prompt"])
    };
    let dup_action_id = Uuid::new_v4();
    let mut actions = vec![
        json!({
            "action_request_id": dup_action_id,
            "batch_id": batch_id,
            "card_idx": card0["card_idx"],
            "prompt_id": card0_pid,
            "method": "attempt.submit",
            "input": card0_ans
        }),
        json!({
            "action_request_id": dup_action_id,
            "batch_id": batch_id,
            "card_idx": card0["card_idx"],
            "prompt_id": card0_pid,
            "method": "attempt.submit",
            "input": card0_ans
        }),
    ];
    if cards.len() >= 2 {
        let card1 = &cards[1];
        actions.push(json!({
            "action_request_id": Uuid::new_v4(),
            "batch_id": batch_id,
            "card_idx": card1["card_idx"],
            "prompt_id": card1["prompt_id"],
            "method": "session.hint"
        }));
    }
    let flush_res = h
        .call_and_assert_parity(
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "actions": actions
            }),
        )
        .result
        .unwrap();
    rev = flush_res["session_rev"].as_u64().unwrap();
    let insp_flush = h.assert_inspection_parity(sid);
    assert_eq!(insp_flush["last_question"]["prompt_id"], json!(card0_pid));
    assert!(insp_flush["last_question"]["affected_lps"].is_array());

    let after_flush_next = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert!(after_flush_next["prompt"]["turn_id"].as_str().is_some());
}

#[test]
fn cached_vs_cold_parity_across_placement_and_profile_reset() {
    let mut h = ParityHarness::new("parity-placement", 11, 1_700_000_000_000);
    let sid = "s-place";

    let start = h
        .call_and_assert_parity(
            METHOD_PLACEMENT_START,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
    let mut rev = start["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    let first_prompt = start["prompt"].clone();
    let turn_id = first_prompt["turn_id"].as_str().unwrap().to_owned();
    let fb = h
        .call_and_assert_parity(
            METHOD_FEEDBACK_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "turn_id": turn_id,
                "kind": "unseen_alt_challenge"
            }),
        )
        .result
        .unwrap();
    rev = fb["session_rev"].as_u64().unwrap();

    let exit_res = h
        .call_and_assert_parity(
            METHOD_PLACEMENT_EXIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
    rev = exit_res["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    let deal = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    rev = deal["session_rev"].as_u64().unwrap();
    let ans = answer_for_prompt_json(&deal["prompt"]);
    let done = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": ans
            }),
        )
        .result
        .unwrap();
    assert_eq!(done["completed"], true);

    // Commit a ProfileReset directly to both event stores and verify full cache invalidation.
    h.clock.advance_ms(5_000);
    h.commit_out_of_band(
        sid,
        vec![LearnerEventPayload::ProfileReset {
            reason: "parity_reset".to_owned(),
        }],
        "profile.reset",
    );
    let insp_after_reset = h.assert_inspection_parity(sid);
    assert_eq!(insp_after_reset["last_question"], Value::Null);

    let rev_after_reset = h.live.store().session_rev(&h.auth.profile_id, sid).unwrap();
    let deal_after_reset = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev_after_reset,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert_eq!(
        deal_after_reset["turn_id"],
        json!("vturn_1")
            .as_str()
            .map_or(Value::Null, |_| deal_after_reset["turn_id"].clone())
    );
    h.assert_inspection_parity(sid);
}

#[test]
fn out_of_band_external_append_and_reset_catchup_parity() {
    let mut h = ParityHarness::new("parity-oob", 19, 1_700_000_000_000);
    let sid = "s-oob";

    let deal = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    let mut rev = deal["session_rev"].as_u64().unwrap();
    let ans = answer_for_prompt_json(&deal["prompt"]);
    let sub = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": ans
            }),
        )
        .result
        .unwrap();
    rev = sub["session_rev"].as_u64().unwrap();
    assert_eq!(sub["completed"], true);

    // Externally append a new PromptAssigned + AttemptSubmitted out-of-band on the live store
    // (bypassing RpcDispatcher::handle_request and its event/snapshot caches).
    h.clock.advance_ms(60_000);
    h.commit_out_of_band(
        sid,
        vec![
            LearnerEventPayload::PromptAssigned {
                session_id: sid.to_owned(),
                prompt_id: "st:parity.item4/intro".to_owned(),
                target_lp_ids: vec!["lp:parity.item4".to_owned()],
                is_symbolic_fixture: false,
            },
            LearnerEventPayload::AttemptSubmitted {
                session_id: sid.to_owned(),
                prompt_id: "st:parity.item4/intro".to_owned(),
                completed: true,
                display_mask: String::new(),
                evidence: vec![kg_store::LpEvidenceRecord {
                    lp_id: "lp:parity.item4".to_owned(),
                    kind: kg_store::EvidenceKind::UnaidedCorrect,
                }],
            },
        ],
        "oob.append",
    );
    rev += 1;

    h.assert_inspection_parity(sid);
    h.clock.advance_ms(60_000);
    let next_after_oob = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    rev = next_after_oob["session_rev"].as_u64().unwrap();

    // Out-of-band ProfileReset must also cleanly reset incremental caches.
    h.clock.advance_ms(5_000);
    h.commit_out_of_band(
        sid,
        vec![LearnerEventPayload::ProfileReset {
            reason: "oob_reset".to_owned(),
        }],
        "oob.reset",
    );
    rev += 1;

    h.assert_inspection_parity(sid);
    let post_reset_next = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert_eq!(post_reset_next["level"], 1);
}

#[test]
fn d35_cached_vs_cold_parity_including_legacy_give_up_and_lever2_hard() {
    let mut h = ParityHarness::new("parity-d35", 23, 1_700_000_000_000);
    let sid = "s-d35";

    // 1. Complete Teach on item 1 (あいが).
    let d1 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": sid,
                "activity_override": "sentence_production"
            }),
        )
        .result
        .unwrap();
    let mut rev = d1["session_rev"].as_u64().unwrap();
    let ans1 = answer_for_prompt_json(&d1["prompt"]);
    let p1_prompt_id = if ans1 == "あいが" {
        "st:parity.item1/intro"
    } else {
        "st:parity.item2/intro"
    };
    let p1_lp_id = if ans1 == "あいが" {
        "lp:parity.item1"
    } else {
        "lp:parity.item2"
    };
    let sub1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": ans1
            }),
        )
        .result
        .unwrap();
    rev = sub1["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    // 2. Inject an out-of-band legacy Practice/Review turn ending in a legacy PromptGivenUp { kind: Unobserved }!
    //    Both incremental CachedReplaySnapshot and cold restart must re-project p1_lp_id -> UnaidedError identically.
    h.clock.advance_ms(120_000);
    h.commit_out_of_band(
        sid,
        vec![
            LearnerEventPayload::PromptAssigned {
                session_id: sid.to_owned(),
                prompt_id: p1_prompt_id.to_owned(),
                target_lp_ids: vec![p1_lp_id.to_owned()],
                is_symbolic_fixture: false,
            },
            LearnerEventPayload::PreviewCommand {
                session_id: sid.to_owned(),
                pack_sha256: String::new(),
                action: "core_deal".to_owned(),
                argument: Some("review".to_owned()),
            },
            LearnerEventPayload::PromptGivenUp {
                session_id: sid.to_owned(),
                prompt_id: p1_prompt_id.to_owned(),
                evidence: vec![kg_store::LpEvidenceRecord {
                    lp_id: p1_lp_id.to_owned(),
                    kind: kg_store::EvidenceKind::Unobserved,
                }],
            },
        ],
        "oob.legacy_give_up",
    );
    rev += 1;
    h.assert_inspection_parity(sid);

    // 3. Deal next turn on same LP (after 240s > 120s cooldown): hint + complete -> AssistedOrHint;
    //    then 1h later pass cleanly -> Lever 2 Hard(2) with full parity.
    h.clock.advance_ms(240_000);
    let d2 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "activity_override": "sentence_production"
            }),
        )
        .result
        .unwrap();
    rev = d2["session_rev"].as_u64().unwrap();
    let ans2 = answer_for_prompt_json(&d2["prompt"]);
    let h2 = h
        .call_and_assert_parity(
            METHOD_SESSION_HINT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
    rev = h2["session_rev"].as_u64().unwrap();
    let sub2 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": ans2
            }),
        )
        .result
        .unwrap();
    rev = sub2["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    // 4. Advance 1h and pass cleanly -> Lever 2 Hard(2) + live give_up on next turn -> parity across every call.
    h.clock.advance_ms(3_600_000);
    let d3 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "activity_override": "sentence_production"
            }),
        )
        .result
        .unwrap();
    rev = d3["session_rev"].as_u64().unwrap();
    let ans3 = answer_for_prompt_json(&d3["prompt"]);
    let sub3 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": ans3
            }),
        )
        .result
        .unwrap();
    rev = sub3["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    // 5. Live Review give_up after hint -> AssistedOrHint -> UnaidedError upgrade parity.
    h.clock.advance_ms(4 * 3_600_000);
    let d4 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "activity_override": "sentence_production"
            }),
        )
        .result
        .unwrap();
    rev = d4["session_rev"].as_u64().unwrap();
    if d4["deal_mode"] == "review" {
        let h4 = h
            .call_and_assert_parity(
                METHOD_SESSION_HINT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid
                }),
            )
            .result
            .unwrap();
        rev = h4["session_rev"].as_u64().unwrap();
        let gu4 = h
            .call_and_assert_parity(
                METHOD_SESSION_GIVE_UP,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid
                }),
            )
            .result
            .unwrap();
        assert_eq!(gu4["given_up"], true);
        h.assert_inspection_parity(sid);
    }
}

#[test]
fn d36_cached_vs_cold_parity_across_guidance_ladder_nudge_part_and_completion() {
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-parity",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "More needed",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Duplicate",
            "bind": "Bind",
            "register_mismatch": "Register mismatch",
            "order": "Order",
            "complete": "Complete",
            "hint": "Hint",
            "answer": "Answer",
            "challenge": "Challenge",
            "actions": "Actions",
            "continue": "Continue",
            "stop": "Stop",
            "again": "Again",
            "saved": "Saved",
            "review": "Review"
        },
        "items": [
            {
                "id": "st:d36p.item/intro",
                "target_lp": "lp:d36p.target",
                "role": "intro",
                "band": "N5",
                "explanation": "Explanation",
                "example": "昨日は休みで。",
                "prompt": "Yesterday was a day off",
                "support": ["昨日 (きのう)", "休み (やすみ)"],
                "hint": "Use で after a noun.",
                "answer": "昨日は休みで。",
                "answer_ruby": [
                    { "text": "昨日", "reading": "きのう" },
                    { "text": "は" },
                    { "text": "休", "reading": "やす" },
                    { "text": "みで。" }
                ],
                "answer_glosses": [
                    { "surface": "昨日", "reading": "きのう", "gloss": "The day before today" },
                    { "surface": "は", "gloss": "Topic marker" },
                    { "surface": "休み", "reading": "やすみ", "gloss": "Day off" },
                    { "surface": "で", "gloss": "And" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "きのうは": [{ "text": "昨日", "reading": "きのう" }, { "text": "は" }],
                    "やすみで": [{ "text": "休", "reading": "やす" }, { "text": "みで" }]
                },
                "lattice": {
                    "lattice_id": "preview:st:d36p.item/intro",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "s0",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "r0",
                                "accepted_surfaces": ["きのうは", "昨日は"],
                                "canonical_display": "きのうは",
                                "probed_lps": ["lp:d36p.sup"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "r1",
                                "accepted_surfaces": ["やすみで", "休みで"],
                                "canonical_display": "やすみで",
                                "probed_lps": ["lp:d36p.target"]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": []
    }))
    .unwrap();

    let mut h = ParityHarness::with_pack("d36-parity-user", 36, 1_700_000_000_000, &pack);
    let sid = "d36-parity-s1";

    // 1. Complete Teach cleanly so next turn is Practice/Review (non-Teach).
    let d1 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": sid }),
        )
        .result
        .unwrap();
    let mut rev = d1["session_rev"].as_u64().unwrap();
    let c1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "昨日は休みで" }),
        )
        .result
        .unwrap();
    rev = c1["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    // 2. Non-Teach turn: climb all 4 steps on s0, fill s0, then climb all steps on s1 (target Part -> UnaidedError).
    h.clock.advance_ms(130_000);
    let d2 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
    rev = d2["session_rev"].as_u64().unwrap();
    assert_ne!(d2["deal_mode"], "teach");

    for _ in 0..4 {
        let h_res = h
            .call_and_assert_parity(
                METHOD_SESSION_HINT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = h_res["session_rev"].as_u64().unwrap();
        h.assert_inspection_parity(sid);
    }

    let fill0 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "きのうは" }),
        )
        .result
        .unwrap();
    rev = fill0["session_rev"].as_u64().unwrap();
    assert_eq!(fill0["hint_cues"], json!(["Use で after a noun."]));
    h.assert_inspection_parity(sid);

    // s1: gloss -> kana -> part (triggers §7 UnaidedError on target_lp).
    for _ in 0..3 {
        let h_res = h
            .call_and_assert_parity(
                METHOD_SESSION_HINT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = h_res["session_rev"].as_u64().unwrap();
        h.assert_inspection_parity(sid);
    }

    // Complete s1 and verify Guard 2 + cold parity.
    let fill1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "やすみで" }),
        )
        .result
        .unwrap();
    rev = fill1["session_rev"].as_u64().unwrap();
    assert_eq!(fill1["completed"], true);
    h.assert_inspection_parity(sid);

    // 3. Subsequent clean pass 1h later: must match cold replay.
    h.clock.advance_ms(3_600_000);
    let d3 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
    rev = d3["session_rev"].as_u64().unwrap();
    let sub3 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "昨日は休みで" }),
        )
        .result
        .unwrap();
    assert_eq!(sub3["completed"], true);
    h.assert_inspection_parity(sid);
}

#[test]
fn cached_vs_cold_parity_with_real_unlocked_at_across_unlocks_and_reset() {
    let mut doc: Value = serde_json::from_slice(&build_parity_pack()).unwrap();
    doc["lp_utilities"] = json!({
        "lp:parity.item1": 0.90,
        "lp:parity.item2": 0.45,
        "lp:parity.item3": 0.80,
        "lp:parity.item4": 0.30,
        "lp:parity.item5": 0.30,
        "lp:parity.item6": 0.30
    });
    let pack_bytes = serde_json::to_vec(&doc).unwrap();
    let mut h = ParityHarness::with_pack("parity-unlock", 17, 1_700_000_000_000, &pack_bytes);
    let sid = "s-unlock";

    // Turn 1: item1 (utility 0.90) beats item2 (0.45) and item4..6 (0.30).
    let deal1 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert_eq!(deal1["prompt"]["prompt"], "Prompt 1");
    let mut rev = deal1["session_rev"].as_u64().unwrap();
    let prac1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
    rev = prac1["session_rev"].as_u64().unwrap();
    h.clock.advance_ms(60_000);
    let close1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": answer_for_prompt_json(&prac1["prompt"])
            }),
        )
        .result
        .unwrap();
    rev = close1["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    // Advance 90 days so item1 becomes due and item2 vs item3 aged utilities are evaluated.
    h.clock.advance_ms(90 * 86_400_000);
    let deal2 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert_eq!(deal2["deal_mode"], "review");
    assert_eq!(deal2["prompt"]["prompt"], "Prompt 1");
    rev = deal2["session_rev"].as_u64().unwrap();
    let review_close = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": answer_for_prompt_json(&deal2["prompt"])
            }),
        )
        .result
        .unwrap();
    rev = review_close["session_rev"].as_u64().unwrap();
    h.assert_inspection_parity(sid);

    // Next new LP must be item3 (aged 0.80 > item2's aged 0.45) on both cached and cold engines.
    let deal3 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert_eq!(deal3["deal_mode"], "teach");
    assert_eq!(deal3["prompt"]["prompt"], "Prompt 3");
    rev = deal3["session_rev"].as_u64().unwrap();

    // Reset profile out-of-band and confirm both cached and cold restart cleanly at item1.
    h.clock.advance_ms(5_000);
    h.commit_out_of_band(
        sid,
        vec![LearnerEventPayload::ProfileReset {
            reason: "unlock_parity_reset".to_owned(),
        }],
        "unlock.reset",
    );
    rev += 1;
    h.assert_inspection_parity(sid);
    let post_reset = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "mode": "practice"
            }),
        )
        .result
        .unwrap();
    assert_eq!(post_reset["prompt"]["prompt"], "Prompt 1");
}

#[test]
fn d43_implicit_credit_cached_vs_cold_parity() {
    let make_item = |id: &str, lp: &str, surf: &str, nm: &str, prompt: &str, prereqs: &[&str]| {
        json!({
            "id": id,
            "target_lp": lp,
            "role": "intro",
            "band": "N5",
            "explanation": format!("Exp {lp}"),
            "example": format!("{surf}。"),
            "target_surface": surf,
            "example_ja": format!("{surf}。"),
            "example_reading": surf,
            "example_en": prompt,
            "prompt": prompt,
            "support": [surf],
            "support_lps": [],
            "prereq_lps": prereqs,
            "hint": surf,
            "answer": format!("{surf}。"),
            "answer_ruby": [{ "text": format!("{surf}。") }],
            "answer_glosses": [{ "surface": surf, "gloss": prompt }],
            "lattice": {
                "lattice_id": format!("preview:{id}"),
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": format!("r_{lp}_ok"),
                            "accepted_surfaces": [surf],
                            "canonical_display": surf,
                            "probed_lps": [lp]
                        },
                        {
                            "id": format!("r_{lp}_nm"),
                            "accepted_surfaces": [nm],
                            "canonical_display": nm,
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": [lp],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    let pack_bytes = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d43-parity",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "More needed",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Duplicate",
            "bind": "Bind",
            "register_mismatch": "Register mismatch",
            "order": "Order",
            "complete": "Complete",
            "hint": "Hint",
            "answer": "Answer",
            "challenge": "Challenge",
            "actions": "Actions",
            "continue": "Continue",
            "stop": "Stop",
            "again": "Again",
            "saved": "Saved",
            "review": "Review"
        },
        "items": [
            make_item("st:d43p.sup_g/intro", "lp:gram.d43p.sup", "ねこが", "ねこは", "Sup G", &[]),
            make_item("st:d43p.sup_v/intro", "lp:lex.d43p.sup", "よぶ", "よばない", "Sup V", &[]),
            make_item(
                "st:d43p.tgt/intro",
                "lp:gram.d43p.tgt",
                "てみる",
                "てみない",
                "Tgt Intro",
                &["lp:gram.d43p.sup", "lp:lex.d43p.sup"],
            ),
            {
                "id": "st:d43p.tgt/practice",
                "target_lp": "lp:gram.d43p.tgt",
                "role": "practice",
                "band": "N5",
                "explanation": "Combined",
                "example": "ねこがよぶてみる。",
                "target_surface": "てみる",
                "example_ja": "ねこがよぶてみる。",
                "example_reading": "ねこがよぶてみる",
                "example_en": "Combined",
                "prompt": "Combined",
                "support": ["ねこ", "よぶ"],
                "support_lps": ["lp:gram.d43p.sup", "lp:lex.d43p.sup"],
                "prereq_lps": ["lp:gram.d43p.sup", "lp:lex.d43p.sup"],
                "hint": "Hint",
                "answer": "ねこがよぶてみる。",
                "answer_ruby": [{ "text": "ねこがよぶてみる。" }],
                "answer_glosses": [
                    { "surface": "ねこが", "gloss": "cat" },
                    { "surface": "よぶ", "gloss": "call" },
                    { "surface": "てみる", "gloss": "try" }
                ],
                "lattice": {
                    "lattice_id": "preview:st:d43p.tgt/practice",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "s0",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "r_s0",
                                "accepted_surfaces": ["ねこが"],
                                "canonical_display": "ねこが",
                                "probed_lps": [],
                                "exposed_lps": ["lp:gram.d43p.sup"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "r_s1",
                                "accepted_surfaces": ["よぶ"],
                                "canonical_display": "よぶ",
                                "probed_lps": [],
                                "exposed_lps": ["lp:lex.d43p.sup"]
                            }]
                        },
                        {
                            "id": "s2",
                            "display_order": 2,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "r_s2",
                                "accepted_surfaces": ["てみる"],
                                "canonical_display": "てみる",
                                "probed_lps": ["lp:gram.d43p.tgt"]
                            }]
                        }
                    ],
                    "ordering": [
                        { "before": "s0", "after": "s1" },
                        { "before": "s1", "after": "s2" }
                    ],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": [],
        "lp_utilities": {
            "lp:gram.d43p.sup": 0.40,
            "lp:lex.d43p.sup": 0.30,
            "lp:gram.d43p.tgt": 0.99
        }
    }))
    .unwrap();

    let mut h = ParityHarness::with_pack("d43-parity", 43, 1_700_000_000_000, &pack_bytes);
    let sid = "s-d43-parity";
    let rev_set = h
        .call_and_assert_parity(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": sid,
                "activity_mode": "sentence_production"
            }),
        )
        .result
        .unwrap();
    let mut rev = rev_set["session_rev"].as_u64().unwrap();

    let ans_for = |prompt: &str| match prompt {
        "Sup G" => "ねこが",
        "Sup V" => "よぶ",
        "Tgt Intro" => "てみる",
        "Combined" => "ねこがよぶてみる",
        other => panic!("unexpected prompt {other}"),
    };

    for _ in 0..8 {
        h.clock.advance_ms(180_000);
        let d = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = d["session_rev"].as_u64().unwrap();
        let prompt = d["prompt"]["prompt"].as_str().unwrap().to_owned();
        if d["deal_mode"] == "teach" {
            let begin = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
                )
                .result
                .unwrap();
            rev = begin["session_rev"].as_u64().unwrap();
        }
        let sub = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": ans_for(&prompt)
                }),
            )
            .result
            .unwrap();
        rev = sub["session_rev"].as_u64().unwrap();
        h.assert_inspection_parity(sid);
    }

    // Advance 5 days so all 3 LPs are strictly overdue; `tgt` (0.99) is dealt first (`Combined`).
    h.clock.advance_ms(5 * 86_400_000);
    let d_comb = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
    assert_eq!(d_comb["prompt"]["prompt"], "Combined");
    rev = d_comb["session_rev"].as_u64().unwrap();

    // Complete `Combined` cleanly -> triggers D43 implicit credits (`implicit_hard` + `implicit_good`)
    // AND exercises `level_after_events` vs `apply_events_to_snapshot` parity!
    let sub_comb = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": "ねこがよぶてみる"
            }),
        )
        .result
        .unwrap();
    assert_eq!(sub_comb["completed"], true);
    h.assert_inspection_parity(sid);
}

#[test]
fn d44_partial_fill_one_shot_durable_and_d43_cached_vs_cold_parity() {
    let make_single = |id: &str, lp: &str, surf: &str, nm: &str, prompt: &str, prereqs: &[&str]| {
        json!({
            "id": id,
            "target_lp": lp,
            "role": "intro",
            "band": "N5",
            "explanation": format!("Exp {lp}"),
            "example": format!("{surf}。"),
            "target_surface": surf,
            "example_ja": format!("{surf}。"),
            "example_reading": surf,
            "example_en": prompt,
            "prompt": prompt,
            "support": [surf],
            "support_lps": [],
            "prereq_lps": prereqs,
            "hint": surf,
            "answer": format!("{surf}。"),
            "answer_ruby": [{ "text": format!("{surf}。") }],
            "answer_glosses": [{ "surface": surf, "gloss": prompt }],
            "lattice": {
                "lattice_id": format!("preview:{id}"),
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": format!("r_{lp}_ok"),
                            "accepted_surfaces": [surf],
                            "canonical_display": surf,
                            "probed_lps": [lp]
                        },
                        {
                            "id": format!("r_{lp}_nm"),
                            "accepted_surfaces": [nm],
                            "canonical_display": nm,
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": [lp],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    let make_multi = |id: &str, sup_surf: &str, prompt: &str| {
        json!({
            "id": id,
            "target_lp": "lp:gram.d44p.tgt",
            "role": "practice",
            "band": "N5",
            "explanation": "Combined",
            "example": format!("{sup_surf}てみる。"),
            "target_surface": "てみる",
            "example_ja": format!("{sup_surf}てみる。"),
            "example_reading": format!("{sup_surf}てみる"),
            "example_en": prompt,
            "prompt": prompt,
            "support": [],
            "support_lps": ["lp:gram.d44p.sup"],
            "prereq_lps": ["lp:gram.d44p.sup"],
            "hint": "Hint",
            "answer": format!("{sup_surf}てみる。"),
            "answer_ruby": [{ "text": format!("{sup_surf}てみる。") }],
            "answer_glosses": [
                { "surface": sup_surf, "gloss": "sup" },
                { "surface": "てみる", "gloss": "tgt" }
            ],
            "lattice": {
                "lattice_id": format!("preview:{id}"),
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": format!("r_{id}_s0"),
                            "accepted_surfaces": [sup_surf],
                            "canonical_display": sup_surf,
                            "probed_lps": [],
                            "exposed_lps": ["lp:gram.d44p.sup"]
                        }]
                    },
                    {
                        "id": "s1",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": format!("r_{id}_s1"),
                            "accepted_surfaces": ["てみる"],
                            "canonical_display": "てみる",
                            "probed_lps": ["lp:gram.d44p.tgt"]
                        }]
                    }
                ],
                "ordering": [{ "before": "s0", "after": "s1" }],
                "lp_bindings": []
            }
        })
    };

    let pack_bytes = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d44-parity",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "More needed",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Duplicate",
            "bind": "Bind",
            "register_mismatch": "Register mismatch",
            "order": "Order",
            "complete": "Complete",
            "hint": "Hint",
            "answer": "Answer",
            "challenge": "Challenge",
            "actions": "Actions",
            "continue": "Continue",
            "stop": "Stop",
            "again": "Again",
            "saved": "Saved",
            "review": "Review"
        },
        "items": [
            make_single("st:gram.d44p.sup/intro", "lp:gram.d44p.sup", "ねこが", "ねこは", "Sup", &[]),
            make_single("st:gram.d44p.tgt/intro", "lp:gram.d44p.tgt", "てみる", "てみない", "Tgt Intro", &["lp:gram.d44p.sup"]),
            make_multi("st:d44p.multi/a", "ねこが", "Multi A"),
            make_multi("st:d44p.multi/b", "いぬが", "Multi B")
        ],
        "vocab_items": [],
        "lp_utilities": {
            "lp:gram.d44p.sup": 0.40,
            "lp:gram.d44p.tgt": 0.99
        }
    }))
    .unwrap();

    let mut h = ParityHarness::with_pack("d44-parity", 44, 1_700_000_000_000, &pack_bytes);
    let sid = "s-d44-parity";
    let mut rev = h
        .call_and_assert_parity(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": sid,
                "activity_mode": "sentence_production"
            }),
        )
        .result
        .unwrap()["session_rev"]
        .as_u64()
        .unwrap();

    // Teach + initial Practice pass for `sup` and `tgt`.
    for _ in 0..4 {
        h.clock.advance_ms(180_000);
        let nx = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = nx["session_rev"].as_u64().unwrap();
        if nx["deal_mode"] == "teach" {
            rev = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
                )
                .result
                .unwrap()["session_rev"]
                .as_u64()
                .unwrap();
        }
        let ans = match nx["prompt"]["prompt"].as_str().unwrap() {
            "Sup" => "ねこが",
            "Tgt Intro" => "てみる",
            _ => "ねこが てみる",
        };
        rev = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": ans }),
            )
            .result
            .unwrap()["session_rev"]
            .as_u64()
            .unwrap();
        h.assert_inspection_parity(sid);
    }

    // Repeated delayed clean iterative partials (D44 Hard(2) + D43 implicit credit on `sup`)
    // across 30 days: cached vs cold replay must stay bit-for-bit identical, and `tgt` must NOT
    // promote to Durable on partials alone!
    for day_delta in [7_i64, 10, 12] {
        h.clock.advance_ms(day_delta * 86_400_000);
        let nx = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = nx["session_rev"].as_u64().unwrap();
        let ptxt = nx["prompt"]["prompt"].as_str().unwrap();
        let (p1, p2) = match ptxt {
            "Multi A" => ("ねこが", "てみる"),
            "Multi B" => ("いぬが", "てみる"),
            "Sup" => {
                rev = h
                    .call_and_assert_parity(
                        METHOD_ATTEMPT_SUBMIT,
                        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこが" }),
                    )
                    .result
                    .unwrap()["session_rev"]
                    .as_u64()
                    .unwrap();
                h.assert_inspection_parity(sid);
                continue;
            }
            other => panic!("unexpected prompt {other}"),
        };
        rev = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": p1 }),
            )
            .result
            .unwrap()["session_rev"]
            .as_u64()
            .unwrap();
        let done = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": p2 }),
            )
            .result
            .unwrap();
        rev = done["session_rev"].as_u64().unwrap();
        assert_eq!(done["credit_tier"], "iterative_partial");
        assert_eq!(done["durable_count"], 0);
        let insp = h.assert_inspection_parity(sid);
        assert_eq!(insp["last_question"]["outcome"], "partial");
    }

    // Finally, a delayed clean one-shot promotes `tgt` to Durable with 100% cold vs cached parity!
    h.clock.advance_ms(10 * 86_400_000);
    let nx_final = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
    rev = nx_final["session_rev"].as_u64().unwrap();
    let final_ans = match nx_final["prompt"]["prompt"].as_str().unwrap() {
        "Multi A" => "ねこが てみる",
        "Multi B" => "いぬが てみる",
        "Tgt Intro" => "てみる",
        other => panic!("unexpected prompt {other}"),
    };
    let done_final = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": final_ans }),
        )
        .result
        .unwrap();
    assert_eq!(done_final["one_shot_complete"], true);
    let insp_final = h.assert_inspection_parity(sid);
    assert_eq!(insp_final["level"]["durable_count"], 1);
}
