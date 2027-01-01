#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    LoadedPreviewPack, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT, METHOD_PLACEMENT_START,
    METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_NEXT,
    METHOD_SESSION_SET_MODE, PREVIEW_PACK_SCHEMA, RpcDispatcher, parse_preview_pack_bytes,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;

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
        let live_res = self.live.handle_request(&self.auth, req.clone());
        let cold_res = self.open_cold().handle_request(&self.auth, req);
        assert_eq!(
            live_res.error, cold_res.error,
            "error mismatch on {method} (id={id})"
        );
        assert_eq!(
            live_res.result, cold_res.result,
            "result mismatch on {method} (id={id})"
        );
        live_res
    }

    fn assert_inspection_parity(&mut self, session_id: &str) -> Value {
        let insp = self
            .call_and_assert_parity(
                METHOD_ADMIN_SRS_INSPECTOR,
                json!({ "session_id": session_id }),
            )
            .result
            .unwrap();
        let _ = self
            .call_and_assert_parity(METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        insp
    }
}

fn labels_json() -> Value {
    json!({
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
    })
}

fn build_pl2_pl3_pack() -> Vec<u8> {
    // 10 items ensure placement starts at `delta = 8` (`(10/28).max(8) == 8`),
    // dealing `st:pl.g_08/probe` (2-slot multi-step alt like pl_2) and then
    // `st:pl.g_04/probe` (4 empty-placeholder slots like pl_3) or vice versa.
    let mut items = Vec::new();
    for i in 0..10 {
        let lp_id = format!("lp:gram.pl_{i:02}");
        let pid = format!("st:pl.g_{i:02}/probe");
        let item = if i == 8 {
            // Mirrors `pl_2`: canonical `"水も飲めないんだ。"`, plus an `is_alternate_only: false`
            // two-step sentence alternative `"水も飲めないよ"`.
            json!({
                "id": pid,
                "target_lp": lp_id,
                "domain": "grammar",
                "band": "N5",
                "role": "probe",
                "explanation": "Exp pl_2",
                "example": "水も飲めないんだ。",
                "prompt": "PROMPT_PL2",
                "support": [],
                "support_lps": [],
                "prereq_lps": [],
                "hint": "Hint",
                "answer": "水も飲めないんだ。",
                "answer_ruby": [{ "text": "水も飲めないんだ。" }],
                "answer_glosses": [{ "surface": "水も飲めないんだ", "gloss": "can't even drink water" }],
                "lattice": {
                    "lattice_id": "lat:pl2",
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
                                "accepted_surfaces": ["水も飲めない", "みずものめない"],
                                "canonical_display": "みずものめない",
                                "probed_lps": []
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": false,
                            "realizations": [{
                                "id": "r1",
                                "accepted_surfaces": ["んだ"],
                                "canonical_display": "んだ",
                                "probed_lps": [lp_id]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                },
                "sentence_alternatives": [{
                    "id": "salt_pl2",
                    "accepted_surfaces": ["水も飲めないよ", "みずものめないよ"],
                    "slot_readings": [],
                    "canonical_display": "みずも のめないよ",
                    "is_alternate_only": false,
                    "probed_lps": [lp_id],
                    "exposed_lps": []
                }]
            })
        } else {
            // Mirrors `pl_3`: 4 required slots with empty `placeholder: ""` where 0 filled slots
            // previously caused `render_partial_display()` to emit `"   "` (3 spaces).
            json!({
                "id": pid,
                "target_lp": lp_id,
                "domain": "grammar",
                "band": "N5",
                "role": "probe",
                "explanation": format!("Exp {i}"),
                "example": "あの店は椅子が硬いよ。",
                "prompt": format!("PROMPT_PL3_{i:02}"),
                "support": [],
                "support_lps": [],
                "prereq_lps": [],
                "hint": "Hint",
                "answer": "あの店は椅子が硬いよ。",
                "answer_ruby": [{ "text": "あの店は椅子が硬いよ。" }],
                "answer_glosses": [{ "surface": "あの店は椅子が硬いよ", "gloss": "hard chairs" }],
                "lattice": {
                    "lattice_id": format!("lat:pl3_{i:02}"),
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "s0", "display_order": 0, "optional": false, "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{ "id": "r0", "accepted_surfaces": ["あの店は"], "canonical_display": "あの店は", "probed_lps": [] }]
                        },
                        {
                            "id": "s1", "display_order": 1, "optional": false, "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{ "id": "r1", "accepted_surfaces": ["椅子が"], "canonical_display": "椅子が", "probed_lps": [] }]
                        },
                        {
                            "id": "s2", "display_order": 2, "optional": false, "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{ "id": "r2", "accepted_surfaces": ["硬い"], "canonical_display": "硬い", "probed_lps": [] }]
                        },
                        {
                            "id": "s3", "display_order": 3, "optional": false, "placeholder": "",
                            "requires_bound_host": false,
                            "realizations": [{ "id": "r3", "accepted_surfaces": ["よ"], "canonical_display": "よ", "probed_lps": [lp_id] }]
                        }
                    ],
                    "ordering": [
                        { "before": "s0", "after": "s1" },
                        { "before": "s1", "after": "s2" },
                        { "before": "s2", "after": "s3" }
                    ],
                    "lp_bindings": []
                }
            })
        };
        items.push(item);
    }

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d41-pl2-pl3",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": []
    }))
    .unwrap()
}

#[test]
fn placement_pl2_partial_alt_and_pl3_miss_do_not_echo_wrong_or_blank_answers() {
    let bytes = build_pl2_pl3_pack();
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("pl23.redb");
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        TestClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("pl23-user");
    let mut rev = 0u64;

    let start = d
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(1)),
                method: METHOD_PLACEMENT_START.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                })),
            },
        )
        .result
        .unwrap();
    rev += 1;
    assert_eq!(start["prompt"]["prompt"], "PROMPT_PL2");

    // Step 1 on pl_2: partial fill `水も飲めない` -> SLOT_FILLED (`completed: false`).
    let step1 = d
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(2)),
                method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": "水も飲めない",
                })),
            },
        )
        .result
        .unwrap();
    rev += 1;
    assert_eq!(step1["accepted"], true);
    assert_eq!(step1["completed"], false);
    assert_eq!(step1["feedback_code"], "SLOT_FILLED");

    // Step 2 on pl_2: complete alt `水も飲めないよ` (non-one-shot).
    let step2 = d
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(3)),
                method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": "水も飲めないよ",
                })),
            },
        )
        .result
        .unwrap();
    rev += 1;
    assert_eq!(step2["accepted"], false);
    assert_eq!(step2["completed"], true);
    assert_eq!(step2["one_shot_complete"], false);
    assert_eq!(step2["feedback_code"], "ATTEMPT_NOT_ONE_SHOT");
    assert!(
        step2.get("completed_sentence").is_none(),
        "non-accepted pl_2 close must not echo wrong/alt completed_sentence: {step2}"
    );
    assert_eq!(step2["accepted_answer"], "水も飲めないんだ。");

    // Advance to pl_3-like 4-slot prompt (turn1 slip recovery probes root pos=2).
    let next_pl3 = d
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(4)),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                })),
            },
        )
        .result
        .unwrap();
    rev += 1;
    assert!(
        next_pl3["prompt"]["prompt"]
            .as_str()
            .unwrap()
            .starts_with("PROMPT_PL3_")
    );

    // Submit unmatched token with 0 slots filled on 4 empty-placeholder slots.
    let pl3_miss = d
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(5)),
                method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": "あそこは椅子が硬い",
                })),
            },
        )
        .result
        .unwrap();
    assert_eq!(pl3_miss["accepted"], false);
    assert_eq!(pl3_miss["completed"], true);
    assert_eq!(pl3_miss["feedback_code"], "REJECT_UNMATCHED_TOKEN");
    assert!(
        pl3_miss.get("completed_sentence").is_none(),
        "0-slot failed placement must never emit whitespace-only completed_sentence: {pl3_miss}"
    );
    assert_eq!(pl3_miss["accepted_answer"], "あの店は椅子が硬いよ。");
}

fn build_placement_and_review_parity_pack(g_count: usize, v_count: usize) -> Vec<u8> {
    let bands = [
        JlptBand::N5,
        JlptBand::N4,
        JlptBand::N3,
        JlptBand::N2,
        JlptBand::N1,
    ];
    let mut items = Vec::new();
    let mut vocab_items = Vec::new();

    for i in 0..g_count {
        let band = bands[(i * bands.len()) / g_count.max(1)];
        let lp_id = format!("lp:gram.pr_{i:03}");
        let ans = format!("あ_{i}");
        let nm = format!("え_{i}");
        let prereq_lps = if i >= 4 {
            vec![format!("lp:gram.pr_{:03}", i - 3)]
        } else {
            Vec::new()
        };
        let support_lps = if i >= 1 {
            vec![format!("lp:gram.pr_{:03}", i - 1)]
        } else {
            Vec::new()
        };

        for role in ["intro", "probe"] {
            let pid = format!("st:pr_{i:03}/{role}");
            items.push(json!({
                "id": pid,
                "target_lp": lp_id,
                "domain": "grammar",
                "band": band,
                "role": role,
                "explanation": format!("Exp {i}"),
                "example": format!("{ans}。"),
                "target_surface": ans,
                "prompt": format!("PROMPT_PR_G_{i:03}"),
                "support": [],
                "support_lps": support_lps,
                "prereq_lps": prereq_lps,
                "hint": "Hint",
                "answer": format!("{ans}。"),
                "answer_ruby": [{ "text": format!("{ans}。") }],
                "answer_glosses": [{ "surface": ans, "gloss": format!("G {i}") }],
                "lattice": {
                    "lattice_id": format!("lat:pr_g_{i:03}_{role}"),
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_ok",
                                "accepted_surfaces": [ans],
                                "canonical_display": ans,
                                "probed_lps": [lp_id]
                            },
                            {
                                "id": "r_nm",
                                "accepted_surfaces": [nm],
                                "canonical_display": nm,
                                "is_contrast_near_miss": true,
                                "contrast_failed_lps": [lp_id],
                                "contrast_code": "CONTRAST_NM"
                            }
                        ]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }));
        }
    }

    for j in 0..v_count {
        let band = bands[(j * bands.len()) / v_count.max(1)];
        let lp_id = format!("lp:lex.pr_{j:03}");
        let ans = format!("か_{j}");
        // Require a high-band grammar prereq so Track-L placement seeds `track_p_eligible = false`,
        // allowing `vocab_standalone` review cards to surface directly when due.
        let prereq_lps = vec![format!("lp:gram.pr_{:03}", g_count - 1)];
        vocab_items.push(json!({
            "vocab_item_id": format!("vocab:pr_{j:03}"),
            "lp_id": lp_id,
            "lp_kind": "lexeme_sense",
            "fixture_kind": "symbolic_fixture",
            "rubric_points_eligible": false,
            "band": band,
            "quiz_kind": "meaning_to_surface",
            "prompt_token": format!("PROMPT_PR_V_{j:03}"),
            "accepted_surfaces": [ans],
            "canonical_display": ans,
            "canonical_reading": ans,
            "accepted_readings": [ans],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": j == 0
        }));
        items.push(json!({
            "id": format!("st:pr_v_{j:03}/probe"),
            "target_lp": lp_id,
            "domain": "vocab",
            "band": band,
            "role": "probe",
            "explanation": format!("Exp V {j}"),
            "example": format!("{ans}。"),
            "target_surface": ans,
            "prompt": format!("PROMPT_PR_V_{j:03}"),
            "support": [],
            "support_lps": prereq_lps,
            "prereq_lps": prereq_lps,
            "hint": "Hint",
            "answer": format!("{ans}。"),
            "answer_ruby": [{ "text": format!("{ans}。") }],
            "answer_glosses": [{ "surface": ans, "gloss": format!("V {j}") }],
            "lattice": {
                "lattice_id": format!("lat:pr_v_{j:03}"),
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_ok",
                        "accepted_surfaces": [ans],
                        "canonical_display": ans,
                        "probed_lps": [lp_id]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }));
    }

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d41-parity",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": vocab_items
    }))
    .unwrap()
}

fn answer_for_placed_prompt(prompt: &Value) -> String {
    let key = prompt["prompt"]
        .as_str()
        .or_else(|| prompt["cue_code"].as_str())
        .unwrap();
    if let Some(num) = key.strip_prefix("PROMPT_PR_G_") {
        format!("あ_{}", num.parse::<usize>().unwrap())
    } else if let Some(num) = key.strip_prefix("PROMPT_PR_V_") {
        format!("か_{}", num.parse::<usize>().unwrap())
    } else {
        panic!("unexpected prompt key: {key}");
    }
}

#[test]
fn review_cards_when_daily_new_cap_is_zero_never_increment_new_introduced_today_with_cache_parity()
{
    let bytes = build_placement_and_review_parity_pack(400, 160);
    let mut h = ParityHarness::with_pack("d41-new-cap-parity", 41, 1_700_000_000_000, &bytes);
    let sid = "s-d41";

    // Run placement knowing G[0..350] and V[0..140] so both Track-P grammar and Track-L vocab
    // place enough items (`>= 300`) that Day +43 review debt drives `daily_new_cap == 0`.
    let mut cur = h
        .call_and_assert_parity(
            METHOD_PLACEMENT_START,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": sid }),
        )
        .result
        .unwrap();
    let mut rev = cur["session_rev"].as_u64().unwrap();
    while cur["placement"]["active"] == true {
        let key = cur["prompt"]["prompt"]
            .as_str()
            .or_else(|| cur["prompt"]["cue_code"].as_str())
            .unwrap();
        let pass = if let Some(num) = key.strip_prefix("PROMPT_PR_G_") {
            num.parse::<usize>().unwrap() < 350
        } else {
            key.strip_prefix("PROMPT_PR_V_")
                .unwrap()
                .parse::<usize>()
                .unwrap()
                < 140
        };
        let res = if pass {
            let ans = answer_for_placed_prompt(&cur["prompt"]);
            h.call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": ans,
                }),
            )
            .result
            .unwrap()
        } else {
            h.call_and_assert_parity(
                METHOD_SESSION_GIVE_UP,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                }),
            )
            .result
            .unwrap()
        };
        rev = res["session_rev"].as_u64().unwrap();
        if res["placement"]["completed"] == true {
            break;
        }
        cur = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = cur["session_rev"].as_u64().unwrap();
    }
    let insp_after_place = h.assert_inspection_parity(sid);
    assert!(
        insp_after_place["placement"]["placed_count"]
            .as_u64()
            .unwrap()
            >= 300
    );

    // Jump +43 days so placed Track-P and Track-L items are all due (`daily_new_cap == 0`).
    h.clock.advance_ms(43 * DAY_MS);

    let mut reviewed_track_p = 0usize;
    let mut reviewed_track_p_give_up = 0usize;
    for step in 0..8 {
        let nx = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = nx["session_rev"].as_u64().unwrap();
        assert_eq!(nx["pacing"]["daily_new_cap"], 0);
        assert_eq!(nx["pacing"]["new_introduced_today"], 0);
        assert_eq!(nx["deal_mode"], "review");

        let done = if step == 7 {
            reviewed_track_p_give_up += 1;
            h.call_and_assert_parity(
                METHOD_SESSION_GIVE_UP,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                }),
            )
            .result
            .unwrap()
        } else {
            reviewed_track_p += 1;
            let ans = answer_for_placed_prompt(&nx["prompt"]);
            h.call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": ans,
                }),
            )
            .result
            .unwrap()
        };
        rev = done["session_rev"].as_u64().unwrap();
        let insp = h.assert_inspection_parity(sid);
        assert_eq!(
            insp["daily_budget"]["new_introduced_today"], 0,
            "Track-P review step {step} must never increment new_introduced_today: {insp}"
        );
        let side_effects = insp["last_question"]["side_effects"].as_array().unwrap();
        assert!(
            !side_effects
                .iter()
                .any(|s| s.as_str().unwrap_or("").starts_with("Daily new goal")),
            "Track-P review must not emit Daily new goal side effect: {side_effects:?}"
        );
    }
    assert_eq!(reviewed_track_p, 7);
    assert_eq!(reviewed_track_p_give_up, 1);

    // Also switch to `vocab_standalone` while `daily_new_cap == 0` so placed Track-L vocab
    // reviews surface directly, and verify `new_introduced_today` stays 0 with parity.
    let mode_res = h
        .call_and_assert_parity(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "activity_mode": "vocab_standalone",
            }),
        )
        .result
        .unwrap();
    rev = mode_res["session_rev"].as_u64().unwrap();

    for step in 0..4 {
        let nx = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = nx["session_rev"].as_u64().unwrap();
        assert_eq!(nx["activity_channel"], "vocab_standalone");
        assert_eq!(nx["pacing"]["daily_new_cap"], 0);
        assert_eq!(nx["pacing"]["new_introduced_today"], 0);

        let ans = answer_for_placed_prompt(&nx["prompt"]);
        let done = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": ans,
                }),
            )
            .result
            .unwrap();
        rev = done["session_rev"].as_u64().unwrap();
        let insp = h.assert_inspection_parity(sid);
        assert_eq!(
            insp["daily_budget"]["new_introduced_today"], 0,
            "Track-L vocab review step {step} must never increment new_introduced_today: {insp}"
        );
    }
}

#[test]
fn rpc_grammar_stratum_zero_bounds_vocab_stratum_and_runs_spot_check_with_parity() {
    let bytes = build_placement_and_review_parity_pack(60, 60);
    let mut h = ParityHarness::with_pack("d41-g-stratum-zero", 42, 1_700_000_000_000, &bytes);
    let sid = "s-g0";

    // Mirror Rail 2: pass 1st grammar probe (`pos=8`), miss next 2 (`passes=1 < 2`),
    // while knowing V[0..45]. Vocab must still run probes (not starved) and SpotCheck must run,
    // without inflating `placed_count` via bulk `PlacementStratumCredit`.
    let mut cur = h
        .call_and_assert_parity(
            METHOD_PLACEMENT_START,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": sid }),
        )
        .result
        .unwrap();
    let mut rev = cur["session_rev"].as_u64().unwrap();
    let mut vocab_turns = 0usize;
    while cur["placement"]["active"] == true {
        if cur["prompt"]["cue_code"].is_string() {
            vocab_turns += 1;
        }
        let key = cur["prompt"]["prompt"]
            .as_str()
            .or_else(|| cur["prompt"]["cue_code"].as_str())
            .unwrap();
        let pass = if let Some(num) = key.strip_prefix("PROMPT_PR_G_") {
            num.parse::<usize>().unwrap() <= 8
        } else {
            key.strip_prefix("PROMPT_PR_V_")
                .unwrap()
                .parse::<usize>()
                .unwrap()
                < 45
        };
        let res = if pass {
            let ans = answer_for_placed_prompt(&cur["prompt"]);
            h.call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": ans,
                }),
            )
            .result
            .unwrap()
        } else {
            h.call_and_assert_parity(
                METHOD_SESSION_GIVE_UP,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                }),
            )
            .result
            .unwrap()
        };
        rev = res["session_rev"].as_u64().unwrap();
        if res["placement"]["completed"] == true {
            break;
        }
        cur = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
        rev = cur["session_rev"].as_u64().unwrap();
    }

    assert!(
        vocab_turns >= 4,
        "vocab probes must not be starved when grammar.passes == 1, saw {vocab_turns}"
    );
    let insp = h.assert_inspection_parity(sid);
    assert_eq!(insp["placement"]["stratum_credit_count"], 0);
    assert!(
        insp["placement"]["placed_count"].as_u64().unwrap() < 12,
        "grammar_stratum == 0 must not dump bulk vocab stratum credits: {insp}"
    );
}

