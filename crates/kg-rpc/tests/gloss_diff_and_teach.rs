#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, FixedClock, JSONRPC_VERSION, JsonRpcRequest,
    JsonRpcResponse, METHOD_ATTEMPT_SUBMIT, METHOD_PLACEMENT_START, METHOD_SESSION_GIVE_UP,
    METHOD_SESSION_HINT, METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, PREVIEW_PACK_SCHEMA,
    PackLoadError, RpcDispatcher, SessionEngine, parse_preview_pack_bytes,
};
use kg_store::{EventStore, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

struct SharedClock(Arc<AtomicI64>);

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn rpc<E: SessionEngine, C: Clock>(
    d: &RpcDispatcher<RedbEventStore, E, C>,
    auth: &AuthContext,
    id: u64,
    method: &str,
    params: Value,
) -> JsonRpcResponse {
    d.handle_request(
        auth,
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(id)),
            method: method.to_owned(),
            params: Some(params),
        },
    )
}

fn test_romaji_converter(raw: &str) -> String {
    match raw.trim() {
        "tomodachinomimashita" => "ともだちのみました".to_owned(),
        "tomodachiwonomimashita" => "ともだちをのみました".to_owned(),
        "tomodachiganomimashita" => "ともだちがのみました".to_owned(),
        "tomodachi" => "ともだち".to_owned(),
        other => other.to_owned(),
    }
}

fn intro_item_json() -> Value {
    json!({
        "id": "st:gram.ga.subject/intro",
        "target_lp": "lp:gram.ga.subject",
        "explanation": "が marks the subject.",
        "explanation_ruby": [
            { "text": "が marks the subject." }
        ],
        "example": "友達が行きました。",
        "target_surface": "が",
        "target_ruby": [{ "text": "が" }],
        "example_ja": "友達が行きました。",
        "example_reading": "ともだちがいきました",
        "example_ruby": [
            { "text": "友達", "reading": "ともだち" },
            { "text": "が" },
            { "text": "行", "reading": "い" },
            { "text": "きました。" }
        ],
        "example_en": "My friend went.",
        "prompt": "My friend drank.",
        "support": ["友達 (ともだち)", "飲み (のみ)"],
        "hint": "Use が after 友達.",
        "answer": "友達が飲みました。",
        "answer_ruby": [
            { "text": "友達", "reading": "ともだち" },
            { "text": "が" },
            { "text": "飲", "reading": "の" },
            { "text": "みました。" }
        ],
        "answer_glosses": [
            { "surface": "友達", "reading": "ともだち", "gloss": "Friend" },
            { "surface": "が", "gloss": "Subject marker" },
            { "surface": "飲みました", "reading": "のみました", "gloss": "Drink", "form_glosses": ["Finished and polite"] },
            { "surface": "。" }
        ],
        "slot_ruby": {
            "ともだちが": [
                { "text": "友達", "reading": "ともだち" },
                { "text": "が" }
            ],
            "のみました": [
                { "text": "飲", "reading": "の" },
                { "text": "みました" }
            ],
            "ともだち": [
                { "text": "友達", "reading": "ともだち" }
            ]
        },
        "slot_host_partials": [
            {
                "slot_id": "s0_subj",
                "host_surfaces": ["ともだち", "友達"],
                "host_display": "ともだち"
            }
        ],
        "near_miss_hints": {
            "s0_subj": {
                "ともだちは": "は contrasts or frames a known topic; が introduces who drank."
            }
        },
        "lattice": {
            "lattice_id": "preview:st:gram.ga.subject/intro",
            "is_symbolic_fixture": false,
            "register_policy": {
                "kind": "required",
                "required": "polite",
                "required_target_lps": ["lp:gram.ga.subject"]
            },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0_subj",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "s0_subj_canon",
                            "accepted_surfaces": ["ともだちが", "友達が"],
                            "canonical_display": "ともだちが",
                            "probed_lps": ["lp:gram.ga.subject"]
                        },
                        {
                            "id": "s0_subj_nm",
                            "accepted_surfaces": ["ともだちは", "友達は"],
                            "canonical_display": "ともだちは",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:gram.ga.subject"],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                },
                {
                    "id": "s1_pred",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "s1_pred_canon",
                            "accepted_surfaces": ["のみました", "飲みました"],
                            "canonical_display": "のみました",
                            "register": "polite",
                            "probed_lps": []
                        }
                    ]
                }
            ],
            "ordering": [{ "before": "s0_subj", "after": "s1_pred" }],
            "lp_bindings": []
        }
    })
}

fn probe_item_json() -> Value {
    json!({
        "id": "st:gram.ga.subject/probe",
        "target_lp": "lp:gram.ga.subject",
        "explanation": "が marks the subject.",
        "example": "友達が行きました。",
        "prompt": "My friend drank (probe).",
        "support": [],
        "hint": "Use が.",
        "answer": "友達が飲みました。",
        "answer_glosses": [
            { "surface": "友達", "reading": "ともだち", "gloss": "Friend" },
            { "surface": "が", "gloss": "Subject marker" },
            { "surface": "飲みました", "reading": "のみました", "gloss": "Drink", "form_glosses": ["Finished and polite"] },
            { "surface": "。" }
        ],
        "near_miss_hints": {
            "s0_subj": {
                "ともだちは": "は contrasts or frames a known topic; が introduces who drank."
            }
        },
        "lattice": {
            "lattice_id": "preview:st:gram.ga.subject/probe",
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0_subj",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "p_s0_canon",
                            "accepted_surfaces": ["ともだちが", "友達が"],
                            "canonical_display": "ともだちが",
                            "probed_lps": ["lp:gram.ga.subject"]
                        },
                        {
                            "id": "p_s0_nm",
                            "accepted_surfaces": ["ともだちは", "友達は"],
                            "canonical_display": "ともだちは",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:gram.ga.subject"],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                },
                {
                    "id": "s1_pred",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "p_s1_canon",
                            "accepted_surfaces": ["のみました", "飲みました"],
                            "canonical_display": "のみました",
                            "probed_lps": []
                        }
                    ]
                }
            ],
            "ordering": [{ "before": "s0_subj", "after": "s1_pred" }],
            "lp_bindings": []
        }
    })
}

fn vocab_item_json() -> Value {
    json!({
        "vocab_item_id": "vocab:lex.mizu.water",
        "lp_id": "lp:lex.mizu.water",
        "lp_kind": "lexeme_sense",
        "fixture_kind": "production",
        "rubric_points_eligible": false,
        "band": "N5",
        "quiz_kind": "meaning_to_surface",
        "prompt_token": "Water",
        "accepted_surfaces": ["みず", "水"],
        "canonical_display": "水",
        "accepted_readings": ["みず"],
        "hint_cues": ["Cold drinking water"],
        "confusables": [],
        "is_holdout": false,
        "is_root": true
    })
}

fn gloss_diff_pack_json() -> Value {
    json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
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
        "items": [intro_item_json(), probe_item_json()],
        "vocab_items": [vocab_item_json()]
    })
}

fn assert_no_pre_close_post_close_fields(val: &Value, ctx: &str) {
    let raw = serde_json::to_string(val).unwrap();
    for key in ["answer_glosses", "tried_attempts", "attempt_diffs"] {
        assert!(
            !raw.contains(key),
            "{ctx}: pre-close response leaked '{key}': {raw}"
        );
    }
}

#[test]
fn pack_validation_rejects_raw_lp_ids_in_answer_glosses_and_leaky_near_miss_hints() {
    let mut bad_gloss = gloss_diff_pack_json();
    bad_gloss["items"][0]["answer_glosses"][0]["gloss"] = json!("lp:lex.tomodachi.friend");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_gloss).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_form_gloss = gloss_diff_pack_json();
    bad_form_gloss["items"][0]["answer_glosses"][2]["form_glosses"] =
        json!(["lp:morph.polite-past.mashita"]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_form_gloss).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_nm_answer = gloss_diff_pack_json();
    bad_nm_answer["items"][0]["near_miss_hints"]["s0_subj"]["ともだちは"] =
        json!("Say 友達が飲みました instead.");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_nm_answer).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_nm_reading = gloss_diff_pack_json();
    bad_nm_reading["items"][0]["near_miss_hints"]["s0_subj"]["ともだちは"] =
        json!("Expected ともだちがのみました.");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_nm_reading).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
}

#[test]
fn teach_persistence_near_miss_hint_tried_diffs_and_replay_parity() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("gloss_diff.redb");
    let bytes = serde_json::to_vec(&gloss_diff_pack_json()).unwrap();
    let clock = Arc::new(AtomicI64::new(1_700_000_000_000));
    let auth = AuthContext::new("learner-gd");

    let expected_diffs_after_give_up: Value;
    let expected_tried_after_give_up: Value;

    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(test_romaji_converter);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            SharedClock(clock.clone()),
        );

        // 1. Deal Teach turn.
        let next = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(next["deal_mode"], "teach");
        assert_no_pre_close_post_close_fields(&next, "session.next teach");
        let teaching = next["prompt"]["teaching"].clone();
        assert_eq!(teaching["target_surface"], "が");

        // 2. Rejected near-miss attempt from Teach preserves `teaching` AND surfaces `near_miss_hint`,
        //    while leaving `answer_glosses`/`tried_attempts`/`attempt_diffs` strictly absent.
        let nm = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "input": "ともだちは"
            }),
        )
        .result
        .unwrap();
        assert_eq!(nm["accepted"], false);
        assert_eq!(nm["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
        assert_eq!(
            nm["near_miss_hint"],
            "は contrasts or frames a known topic; が introduces who drank."
        );
        assert_eq!(nm["stage"], "practice");
        assert_eq!(nm["teaching"], teaching);
        assert_no_pre_close_post_close_fields(&nm, "near_miss pre-close");

        // 3. `session.hint` never re-emits `teaching`.
        let hint = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert!(hint.get("teaching").is_none());
        assert_no_pre_close_post_close_fields(&hint, "session.hint");

        // 4. Submit 6 more attempts (with a duplicate normalized kana input) to test max-5 cap,
        //    dedup, romaji conversion, partial fill, and noise gate.
        let inputs = [
            "あいうえおか",           // gibberish -> suppressed by noise gate
            "tomodachinomimashita",   // partial fill (`ともだち`, `のみました`), deduped with next!
            "ともだちのみました",     // duplicate normalized input -> must NOT duplicate
            "tomodachiwonomimashita", // wrong particle -> Replace { tried: "を", expected: "が" }
            "ともだち",               // short partial -> semi-global Equal("ともだち")
            "zzz",                    // short gibberish -> suppressed by noise gate
            "なにぬねの",             // pushes out `"ともだちは"` (keeps last 5 distinct!)
        ];
        let mut rev = 3u64;
        for (idx, inp) in inputs.iter().enumerate() {
            let res = rpc(
                &d,
                &auth,
                10 + idx as u64,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": inp
                }),
            )
            .result
            .unwrap();
            rev = res["session_rev"].as_u64().unwrap();
            assert_eq!(res["completed"], false);
            assert_eq!(res["teaching"], teaching);
            assert!(res.get("near_miss_hint").is_none());
            assert_no_pre_close_post_close_fields(&res, inp);
        }

        // 5. `session.resume` restores `teaching` (without bouncing to `stage: "teaching"`),
        //    and omits post-close fields.
        let resumed = rpc(
            &d,
            &auth,
            30,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resumed["stage"], "practice");
        assert_eq!(resumed["active_prompt"]["teaching"], teaching);
        assert_no_pre_close_post_close_fields(&resumed, "session.resume");

        // 6. Fresh engine vs incremental ReplayPrefixCache parity on `session.give_up`.
        let store_fresh = RedbEventStore::open(&db_path).unwrap();
        let events = store_fresh.read_events("learner-gd", 0).unwrap();
        let proj = store_fresh.load_projection("learner-gd").unwrap();
        let fresh_engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(test_romaji_converter);
        let fresh_give_up = fresh_engine
            .evaluate_with_events(
                &proj,
                &events,
                Uuid::new_v4(),
                &kg_rpc::EngineCommand::SessionGiveUp {
                    session_id: "s1".to_owned(),
                    move_on: false,
                },
                rev + 1,
                clock.load(Ordering::SeqCst),
            )
            .unwrap();

        let give_up = rpc(
            &d,
            &auth,
            31,
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1"
            }),
        )
        .result
        .unwrap();

        assert_eq!(
            give_up["tried_attempts"],
            fresh_give_up.view["tried_attempts"]
        );
        assert_eq!(
            give_up["attempt_diffs"],
            fresh_give_up.view["attempt_diffs"]
        );
        assert_eq!(give_up["teaching"], teaching);
        assert_eq!(
            give_up["answer_glosses"],
            gloss_diff_pack_json()["items"][0]["answer_glosses"]
        );

        expected_tried_after_give_up = give_up["tried_attempts"].clone();
        expected_diffs_after_give_up = give_up["attempt_diffs"].clone();

        // Last 5 distinct: "ともだちは" and "あいうえおか" were pushed out?
        // Distinct sequence: ["ともだちは", "あいうえおか", "tomodachinomimashita", "tomodachiwonomimashita", "ともだち", "zzz", "なにぬねの"]
        // Wait: "tomodachinomimashita" actually completed or partially filled `s0_subj` host & `s1_pred`!
        // Last 5 distinct: ["tomodachinomimashita", "tomodachiwonomimashita", "ともだち", "zzz", "なにぬねの"]
        assert_eq!(
            expected_tried_after_give_up,
            json!([
                "tomodachinomimashita",
                "tomodachiwonomimashita",
                "ともだち",
                "zzz",
                "なにぬねの"
            ])
        );
        let diffs = expected_diffs_after_give_up.as_array().unwrap();
        assert_eq!(diffs.len(), 5);
        // 0: tomodachinomimashita -> Equal("ともだち"), Insert("が"), Equal("のみました")
        assert_eq!(diffs[0]["show_diff"], true);
        assert_eq!(diffs[0]["edit_distance"], 1);
        assert_eq!(
            diffs[0]["diff_ops"],
            json!([
                { "op": "equal", "text": "ともだち" },
                { "op": "insert", "text": "が" },
                { "op": "equal", "text": "のみました" }
            ])
        );
        // 1: tomodachiwonomimashita -> Equal("ともだち"), Replace("を" -> "が"), Equal("のみました")
        assert_eq!(diffs[1]["show_diff"], true);
        assert_eq!(diffs[1]["edit_distance"], 1);
        assert_eq!(
            diffs[1]["diff_ops"],
            json!([
                { "op": "equal", "text": "ともだち" },
                { "op": "replace", "tried": "を", "expected": "が" },
                { "op": "equal", "text": "のみました" }
            ])
        );
        // 2: ともだち -> partial semi-global Equal("ともだち")
        assert_eq!(diffs[2]["is_partial"], true);
        assert_eq!(diffs[2]["show_diff"], true);
        assert_eq!(diffs[2]["edit_distance"], 0);
        // 3 & 4: zzz and なにぬねの -> suppressed by noise gate
        assert_eq!(diffs[3]["show_diff"], false);
        assert!(diffs[3]["diff_ops"].is_null());
        assert_eq!(diffs[4]["show_diff"], false);
        assert!(diffs[4]["diff_ops"].is_null());
    }

    // 7. Practice turn (non-Teach) must NEVER emit `teaching`, and Placement must NEVER emit `near_miss_hint`.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(test_romaji_converter);
        let d = RpcDispatcher::new(store, engine, SharedClock(clock.clone()));

        // Next turn after give_up on Teach turn -> Practice/Review or probe; also test completed `answer_glosses`.
        clock.fetch_add(86_400_000, Ordering::SeqCst);
        let next2 = rpc(
            &d,
            &auth,
            40,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 11,
                "session_id": "s1",
                "activity_override": "sentence_production"
            }),
        )
        .result
        .unwrap();
        assert_ne!(next2["deal_mode"], "teach");
        assert!(next2["prompt"].get("teaching").is_none());

        let done2 = rpc(
            &d,
            &auth,
            41,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 12,
                "session_id": "s1",
                "input": "tomodachiganomimashita"
            }),
        )
        .result
        .unwrap();
        assert_eq!(done2["completed"], true);
        assert!(done2.get("teaching").is_none());
        assert_eq!(
            done2["answer_glosses"],
            gloss_diff_pack_json()["items"][0]["answer_glosses"]
        );

        // Placement near-miss must NEVER surface `near_miss_hint`.
        let p_start = rpc(
            &d,
            &auth,
            50,
            METHOD_PLACEMENT_START,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 13, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let p_rev = p_start["session_rev"].as_u64().unwrap();
        let p_nm = rpc(
            &d,
            &auth,
            51,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": p_rev,
                "session_id": "s1",
                "input": "ともだちは"
            }),
        )
        .result
        .unwrap();
        assert_eq!(p_nm["deal_mode"], "placement");
        assert!(p_nm.get("near_miss_hint").is_none());
        assert!(p_nm.get("teaching").is_none());
    }
}

#[test]
fn standalone_vocab_give_up_emits_tried_diffs_and_answer_glosses() {
    let bytes = serde_json::to_vec(&gloss_diff_pack_json()).unwrap();
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("vocab-gd");

    let n = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "sv",
            "activity_override": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    assert_no_pre_close_post_close_fields(&n, "vocab next");

    let r1 = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "sv",
            "input": "みす"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r1["accepted"], false);
    assert_no_pre_close_post_close_fields(&r1, "vocab reject");

    let gu = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "sv"
        }),
    )
    .result
    .unwrap();
    assert_eq!(gu["tried_attempts"], json!(["みす"]));
    assert_eq!(gu["attempt_diffs"][0]["show_diff"], true);
    assert_eq!(gu["attempt_diffs"][0]["edit_distance"], 1);
    assert_eq!(
        gu["answer_glosses"],
        json!([{
            "surface": "水",
            "reading": "みず",
            "gloss": "Water"
        }])
    );
}

#[test]
fn reteach_flag_lifecycle_first_teach_vs_post_miss_reteach_and_non_teach_deals() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("reteach.redb");
    let bytes = serde_json::to_vec(&gloss_diff_pack_json()).unwrap();
    let clock = Arc::new(AtomicI64::new(1_700_000_000_000));
    let auth = AuthContext::new("learner-reteach");

    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        engine,
        SharedClock(clock.clone()),
    );

    // 1. First-ever Teach deal -> `deal_mode: "teach"`, `reteach: false`.
    let t1_next = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(t1_next["deal_mode"], "teach");
    assert_eq!(t1_next["reteach"], false);
    assert_eq!(t1_next["prompt"]["deal_mode"], "teach");
    assert_eq!(t1_next["prompt"]["reteach"], false);

    // Abandon while on teaching card keeps LP unintroduced -> next deal is still `reteach: false`.
    let t1_gu_card = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(t1_gu_card["deal_mode"], "teach");
    assert_eq!(t1_gu_card["reteach"], false);

    let t2_next = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(t2_next["deal_mode"], "teach");
    assert_eq!(t2_next["reteach"], false);
    assert_eq!(t2_next["prompt"]["reteach"], false);

    // Resume on teaching card -> `reteach: false`.
    let t2_res_card = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(t2_res_card["deal_mode"], "teach");
    assert_eq!(t2_res_card["reteach"], false);
    assert_eq!(t2_res_card["active_prompt"]["reteach"], false);

    // Rejected attempt from first-ever Teach -> `reteach: false`.
    let t2_rej = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "input": "ともだちは"
        }),
    )
    .result
    .unwrap();
    assert_eq!(t2_rej["accepted"], false);
    assert_eq!(t2_rej["reteach"], false);

    // Resume mid-practice -> `reteach: false`.
    let t2_res_prac = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(t2_res_prac["reteach"], false);
    assert_eq!(t2_res_prac["active_prompt"]["reteach"], false);

    // Give up on first-ever Teach (adds LP to `introduced_lps` + failure #1) MUST NOT flip `reteach` mid-turn!
    let t2_gu = rpc(
        &d,
        &auth,
        7,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(t2_gu["given_up"], true);
    assert_eq!(t2_gu["reteach"], false);

    // 2. Non-teach `practice` (same-day cooldown) and clean `review` (after cooldown clears failure #1) -> `reteach: false`.
    let prac_next = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 5,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(prac_next["deal_mode"], "practice");
    assert_eq!(prac_next["reteach"], false);
    assert_eq!(prac_next["prompt"]["reteach"], false);
    let prac_done = rpc(
        &d,
        &auth,
        9,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 6,
            "session_id": "s1",
            "input": "ともだちがのみました"
        }),
    )
    .result
    .unwrap();
    assert_eq!(prac_done["completed"], true);
    assert_eq!(prac_done["reteach"], false);

    // 3. Advance 30 days past FSRS interval, then trigger failure #2 in Review
    //    (prac_next was non-SRS CooldownRefresh, so t2_gu's failure #1 persisted) to enter pending_reteach.
    clock.fetch_add(30 * 86_400_000, Ordering::SeqCst);
    let r1 = rpc(
        &d,
        &auth,
        10,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 7,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r1["deal_mode"], "review");
    assert_eq!(r1["reteach"], false);
    let _ = rpc(
        &d,
        &auth,
        11,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 8, "session_id": "s1" }),
    )
    .result
    .unwrap();

    // 4. Advance past leech backoff (300s > 240s) -> Re-Teach deal (`deal_mode: "teach"`, `reteach: true`)!
    clock.fetch_add(300_000, Ordering::SeqCst);
    let rt_next = rpc(
        &d,
        &auth,
        14,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 9,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(rt_next["deal_mode"], "teach");
    assert_eq!(rt_next["reteach"], true);
    assert_eq!(rt_next["prompt"]["deal_mode"], "teach");
    assert_eq!(rt_next["prompt"]["reteach"], true);

    // Resume (incremental ReplayPrefixCache AND fresh reopen) preserves `reteach: true`.
    let rt_res_inc = rpc(
        &d,
        &auth,
        15,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(rt_res_inc["deal_mode"], "teach");
    assert_eq!(rt_res_inc["reteach"], true);
    assert_eq!(rt_res_inc["active_prompt"]["reteach"], true);

    let store_fresh1 = RedbEventStore::open(&db_path).unwrap();
    let d_fresh1 = RpcDispatcher::new(
        store_fresh1,
        CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(test_romaji_converter),
        SharedClock(clock.clone()),
    );
    let rt_res_fresh1 = rpc(
        &d_fresh1,
        &auth,
        16,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(rt_res_fresh1["reteach"], true);
    assert_eq!(rt_res_fresh1["active_prompt"]["reteach"], true);

    // Rejected `attempt.submit` on re-teach keeps `reteach: true`.
    let rt_rej = rpc(
        &d,
        &auth,
        17,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 10,
            "session_id": "s1",
            "input": "ともだちは"
        }),
    )
    .result
    .unwrap();
    assert_eq!(rt_rej["accepted"], false);
    assert_eq!(rt_rej["reteach"], true);

    // Fresh reopen `session.resume` + `session.give_up` parity with incremental `ReplayPrefixCache`.
    let store_fresh2 = RedbEventStore::open(&db_path).unwrap();
    let events_before_gu = store_fresh2.read_events("learner-reteach", 0).unwrap();
    let proj_before_gu = store_fresh2.load_projection("learner-reteach").unwrap();
    let fresh_engine2 = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let fresh_gu = fresh_engine2
        .evaluate_with_events(
            &proj_before_gu,
            &events_before_gu,
            Uuid::new_v4(),
            &kg_rpc::EngineCommand::SessionGiveUp {
                session_id: "s1".to_owned(),
                move_on: false,
            },
            12,
            clock.load(Ordering::SeqCst),
        )
        .unwrap();

    let d_fresh2 = RpcDispatcher::new(
        store_fresh2,
        CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(test_romaji_converter),
        SharedClock(clock.clone()),
    );
    let rt_res_mid = rpc(
        &d_fresh2,
        &auth,
        18,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(rt_res_mid["reteach"], true);
    assert_eq!(rt_res_mid["active_prompt"]["reteach"], true);

    let rt_gu = rpc(
        &d,
        &auth,
        19,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 11, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(rt_gu["given_up"], true);
    assert_eq!(rt_gu["reteach"], true);
    assert_eq!(fresh_gu.view["reteach"], true);

    // Complete a subsequent re-teach turn -> closing view still has `reteach: true`,
    // and the next due turn returns to `deal_mode: "review"`, `reteach: false`.
    clock.fetch_add(1_000_000, Ordering::SeqCst);
    let rt2_next = rpc(
        &d,
        &auth,
        190,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 12,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(rt2_next["deal_mode"], "teach");
    assert_eq!(rt2_next["reteach"], true);
    let rt2_done = rpc(
        &d,
        &auth,
        191,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 13,
            "session_id": "s1",
            "input": "ともだちがのみました"
        }),
    )
    .result
    .unwrap();
    assert_eq!(rt2_done["completed"], true);
    assert_eq!(rt2_done["reteach"], true);

    clock.fetch_add(130_000, Ordering::SeqCst);
    let post_rt_rev = rpc(
        &d,
        &auth,
        192,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 14,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(post_rt_rev["deal_mode"], "review");
    assert_eq!(post_rt_rev["reteach"], false);
    assert_eq!(post_rt_rev["prompt"]["reteach"], false);

    // 5. Non-teach deals (`vocab_standalone` & `placement`) always report `reteach: false`.
    let auth_non_teach = AuthContext::new("learner-reteach-non-teach");
    let v_next = rpc(
        &d,
        &auth_non_teach,
        20,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "sv_rt",
            "activity_override": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    assert_eq!(v_next["reteach"], false);
    let v_res = rpc(
        &d,
        &auth_non_teach,
        21,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "sv_rt" }),
    )
    .result
    .unwrap();
    assert_eq!(v_res["reteach"], false);
    let v_rej = rpc(
        &d,
        &auth_non_teach,
        22,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "sv_rt",
            "input": "みす"
        }),
    )
    .result
    .unwrap();
    assert_eq!(v_rej["reteach"], false);
    let v_gu = rpc(
        &d,
        &auth_non_teach,
        23,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "sv_rt" }),
    )
    .result
    .unwrap();
    assert_eq!(v_gu["reteach"], false);

    let p_start = rpc(
        &d,
        &auth_non_teach,
        24,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sp_rt" }),
    )
    .result
    .unwrap();
    assert_eq!(p_start["deal_mode"], "placement");
    assert_eq!(p_start["reteach"], false);
    assert_eq!(p_start["prompt"]["reteach"], false);
    let p_res = rpc(
        &d,
        &auth_non_teach,
        25,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "sp_rt" }),
    )
    .result
    .unwrap();
    assert_eq!(p_res["reteach"], false);
    assert_eq!(p_res["active_prompt"]["reteach"], false);
    let p_sub = rpc(
        &d,
        &auth_non_teach,
        26,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "sp_rt",
            "input": "ともだちは"
        }),
    )
    .result
    .unwrap();
    assert_eq!(p_sub["reteach"], false);
}

#[test]
fn core_engine_partial_try_diff_respects_slot_boundaries() {
    let mut pack = gloss_diff_pack_json();
    pack["items"] = json!([{
        "id": "st:lex.kinou.yesterday/test",
        "target_lp": "lp:lex.kinou.yesterday",
        "explanation": "きのう means yesterday.",
        "example": "昨日飲みました。",
        "prompt": "Yesterday I drank.",
        "support": ["昨日 (きのう)", "飲み (のみ)"],
        "hint": "Start with きのう.",
        "answer": "昨日飲みました。",
        "answer_ruby": [
            { "text": "昨日", "reading": "きのう" },
            { "text": "飲", "reading": "の" },
            { "text": "みました。" }
        ],
        "answer_glosses": [
            { "surface": "昨日", "reading": "きのう", "gloss": "Yesterday" },
            { "surface": "飲みました", "reading": "のみました", "gloss": "Drink" },
            { "surface": "。" }
        ],
        "slot_ruby": {
            "きのう": [{ "text": "昨日", "reading": "きのう" }],
            "のみました": [{ "text": "飲", "reading": "の" }, { "text": "みました" }]
        },
        "lattice": {
            "lattice_id": "preview:st:lex.kinou.yesterday/test",
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0_time",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_kinou",
                        "accepted_surfaces": ["きのう", "昨日"],
                        "canonical_display": "きのう",
                        "probed_lps": ["lp:lex.kinou.yesterday"]
                    }]
                },
                {
                    "id": "s1_pred",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_nomu",
                        "accepted_surfaces": ["のみました", "飲みました"],
                        "canonical_display": "のみました",
                        "register": "polite",
                        "probed_lps": []
                    }]
                }
            ],
            "ordering": [{ "before": "s0_time", "after": "s1_pred" }],
            "lp_bindings": []
        }
    }]);

    let bytes = serde_json::to_vec(&pack).unwrap();
    let dir = TempDir::new().unwrap();
    let store = RedbEventStore::open(dir.path().join("state.redb")).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
    let d = RpcDispatcher::new(store, engine, FixedClock::new(1_700_000_000_000));
    let auth = AuthContext::new("u1");

    let _next = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let _try_bad = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "きのうに"
        }),
    )
    .result
    .unwrap();
    let gu = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();

    let diffs = gu["attempt_diffs"].as_array().unwrap();
    assert_eq!(diffs.len(), 1);
    assert_eq!(diffs[0]["is_partial"], true);
    assert_eq!(diffs[0]["aligned_target"], "きのう");
    assert_eq!(diffs[0]["edit_distance"], 1);
    assert_eq!(diffs[0]["show_diff"], true);
    assert_eq!(
        diffs[0]["diff_ops"],
        json!([
            { "op": "equal", "text": "きのう" },
            { "op": "delete", "text": "に" }
        ])
    );
}

#[test]
fn runtime_teach_example_selection_maximizes_known_support_lps_and_replays_identically() {
    let make_item = |id: &str,
                     target_lp: &str,
                     role: &str,
                     support_lps: Vec<&str>,
                     answer: &str,
                     surface: &str,
                     example_en: &str| {
        json!({
            "id": id,
            "target_lp": target_lp,
            "role": role,
            "explanation": format!("Explanation for {target_lp}"),
            "example": format!("{answer} ({surface}) \"{example_en}\""),
            "self_teach_example": {
                "example": format!("{answer} ({surface}) \"{example_en}\""),
                "target_surface": surface,
                "target_ruby": [{ "text": surface }],
                "example_reading": surface,
                "example_en": example_en
            },
            "prompt": format!("Prompt {id}"),
            "support": [],
            "support_lps": support_lps,
            "hint": "Hint",
            "answer": answer,
            "answer_ruby": [{ "text": answer }],
            "lattice": {
                "lattice_id": format!("preview:{id}"),
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r0",
                        "accepted_surfaces": [surface],
                        "canonical_display": surface,
                        "probed_lps": [target_lp]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    // Pack order:
    // 0: lp:sup.known (root, so dealt and learned first!)
    // 1: lp:sup.unknown (never learned -> remains unknown)
    // 2: lp:gram.target/quizzed (0 support_lps -> eligible when dealt!)
    // 3: lp:gram.target/intro (requires lp:sup.unknown -> 0 known support)
    // 4: lp:gram.target/sib_known (requires lp:sup.known -> 1 known support!)
    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": gloss_diff_pack_json()["labels"],
        "items": [
            make_item(
                "st:sup.known/intro",
                "lp:sup.known",
                "intro",
                vec![],
                "ぱぴ。",
                "ぱぴ",
                "Known support"
            ),
            make_item(
                "st:gram.target/quizzed",
                "lp:gram.target",
                "probe",
                vec![],
                "ぷぺ。",
                "ぷぺ",
                "Quizzed answer must never appear"
            ),
            make_item(
                "st:gram.target/intro",
                "lp:gram.target",
                "intro",
                vec!["lp:sup.unknown"],
                "ぽぱ。",
                "ぽぱ",
                "Intro with unknown support"
            ),
            make_item(
                "st:gram.target/sib_known",
                "lp:gram.target",
                "delayed_1",
                vec!["lp:sup.known"],
                "まみ。",
                "まみ",
                "Sibling with known support"
            ),
            make_item(
                "st:sup.unknown/intro",
                "lp:sup.unknown",
                "intro",
                vec![],
                "むめ。",
                "むめ",
                "Unknown support"
            )
        ]
    });

    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("teach_sel.redb");
    let bytes = serde_json::to_vec(&pack).unwrap();
    let auth = AuthContext::new("teach-sel");

    let expected_teaching: Value;
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(1_700_000_000_000),
        );
        // Complete lp:sup.known so it enters known_lps.
        let n1 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n1["prompt"]["prompt"], "Prompt st:sup.known/intro");
        rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "input": "ぱぴ"
            }),
        )
        .result
        .unwrap();

        // Next item is st:gram.target/quizzed in Teach mode.
        // Runtime selector must pick `sib_known` ("まみ。") rather than `intro` ("ぽぱ。") or quizzed ("ぷぺ。").
        let n2 = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n2["deal_mode"], "teach");
        assert_eq!(n2["prompt"]["prompt"], "Prompt st:gram.target/quizzed");
        let teaching = n2["prompt"]["teaching"].clone();
        assert_eq!(teaching["example_ja"], "まみ。");
        assert_eq!(teaching["example_en"], "Sibling with known support");
        assert_ne!(teaching["example_ja"], "ぷぺ。");
        expected_teaching = teaching;

        // Miss via attempt.submit keeps identical teaching card.
        let miss = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "input": "ざじ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(miss["teaching"], expected_teaching);
    }

    // Cold reopen: session.resume and session.give_up preserve exact same teaching card.
    let d2 = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_700_000_001_000),
    );
    let resumed = rpc(
        &d2,
        &auth,
        5,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resumed["active_prompt"]["teaching"], expected_teaching);

    let gu = rpc(
        &d2,
        &auth,
        6,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(gu["teaching"], expected_teaching);
}

#[test]
fn near_miss_hint_ruby_emitted_when_resolved_and_suppressed_in_placement() {
    let mut pack = gloss_diff_pack_json();
    pack["items"][0]["near_miss_hints_ruby"] = json!({
        "s0_subj": {
            "ともだちは": [
                { "text": "は contrasts or frames a known " },
                { "text": "話題", "reading": "わだい" },
                { "text": "; が introduces who drank." }
            ]
        }
    });
    pack["items"][0]["near_miss_hints"]["s0_subj"]["ともだちは"] =
        json!("は contrasts or frames a known 話題; が introduces who drank.");
    let bytes = serde_json::to_vec(&pack).unwrap();

    // 1. Teach/Practice emits near_miss_hint_ruby when present.
    let tmp1 = TempDir::new().unwrap();
    let d1 = RpcDispatcher::new(
        RedbEventStore::open(tmp1.path().join("nm_ruby.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("nm-ruby-user");
    rpc(
        &d1,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let nm = rpc(
        &d1,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "ともだちは"
        }),
    )
    .result
    .unwrap();
    assert_eq!(nm["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    assert_eq!(
        nm["near_miss_hint"],
        "は contrasts or frames a known 話題; が introduces who drank."
    );
    assert_eq!(
        nm["near_miss_hint_ruby"],
        pack["items"][0]["near_miss_hints_ruby"]["s0_subj"]["ともだちは"]
    );

    // 2. Placement mode NEVER emits near_miss_hint or near_miss_hint_ruby.
    let tmp2 = TempDir::new().unwrap();
    let d2 = RpcDispatcher::new(
        RedbEventStore::open(tmp2.path().join("nm_place.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let p_start = rpc(
        &d2,
        &auth,
        1,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s_pl" }),
    )
    .result
    .unwrap();
    assert_eq!(p_start["deal_mode"], "placement");
    let p_nm = rpc(
        &d2,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s_pl",
            "input": "ともだちは"
        }),
    )
    .result
    .unwrap();
    assert!(p_nm.get("near_miss_hint").is_none());
    assert!(p_nm.get("near_miss_hint_ruby").is_none());
}

#[test]
fn standalone_vocab_reject_persists_typed_input_and_roundtrips_across_restart() {
    use kg_rpc::METHOD_ATTEMPT_APPLY;
    use kg_store::LearnerEventPayload;

    let mut pack = gloss_diff_pack_json();
    pack["vocab_items"][0]["accepted_readings"] = json!(["みず"]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("vocab_reject_typed.redb");
    let auth = AuthContext::new("vocab-reject-user");
    let t0 = 1_700_000_000_000i64;

    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(|raw| match raw.trim() {
                "misu" => "みす".to_owned(),
                "mimu" => "みむ".to_owned(),
                "mimo" => "みも".to_owned(),
                other => other.to_owned(),
            });
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(t0),
        );

        let n = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "sv",
                "activity_override": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
        assert_eq!(n["activity_channel"], "vocab_standalone");

        // 1st wrong submission emits `vocab:graded`; 2nd emits `vocab:reject` (`attempt.submit`);
        // 3rd via `attempt.apply` also emits `vocab:reject` with `typed_input`.
        let r1 = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "sv",
                "input": "misu"
            }),
        )
        .result
        .unwrap();
        assert_eq!(r1["accepted"], false);

        let r2 = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 2,
                "session_id": "sv",
                "input": "mimu"
            }),
        )
        .result
        .unwrap();
        assert_eq!(r2["accepted"], false);

        let r3 = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "sv",
                "input": "mimo"
            }),
        )
        .result
        .unwrap();
        assert_eq!(r3["accepted"], false);
    }

    // Verify stored `vocab:reject` events persist `typed_input` directly on disk.
    let store = RedbEventStore::open(&db_path).unwrap();
    let events = store.read_events("vocab-reject-user", 0).unwrap();
    let reject_records: Vec<Value> = events
        .iter()
        .filter_map(|ev| match &ev.payload {
            LearnerEventPayload::PreviewCommand {
                action, argument, ..
            } if action == "vocab:reject" => argument
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok()),
            _ => None,
        })
        .collect();
    assert_eq!(reject_records.len(), 2);
    assert_eq!(reject_records[0]["typed_input"], "mimu");
    assert_eq!(reject_records[0]["raw_input"], "mimu");
    assert_eq!(reject_records[0]["normalized_input"], "みむ");
    assert_eq!(reject_records[1]["typed_input"], "mimo");
    assert!(reject_records[1].get("raw_input").is_none());

    // Cold restart round-trips tried_attempts cleanly into give_up.
    let d2 = RpcDispatcher::new(
        store,
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 1_000),
    );
    let gu = rpc(
        &d2,
        &auth,
        5,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "sv"
        }),
    )
    .result
    .unwrap();
    assert_eq!(gu["tried_attempts"], json!(["misu", "mimu"]));
}
