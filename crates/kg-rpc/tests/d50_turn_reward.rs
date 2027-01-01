#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
    METHOD_FEEDBACK_SUBMIT, METHOD_PLACEMENT_START, METHOD_SESSION_FLUSH_BATCH,
    METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher,
    parse_preview_pack_bytes, project_turn_reward_from_last_question_json,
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

    fn now(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

impl Clock for TestClock {
    fn now_ms(&self) -> i64 {
        self.now()
    }
}

fn rpc(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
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

fn inspect(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    auth: &AuthContext,
    id: u64,
    sid: &str,
) -> Value {
    rpc(
        d,
        auth,
        id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": sid }),
    )
    .result
    .expect("admin.srs_inspector result")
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

fn assert_turn_reward_zero_leaks(tr: &Value) {
    let serialized = serde_json::to_string(tr).expect("serialize turn_reward");
    assert!(!serialized.contains("lp:"), "leaked lp: in {serialized}");
    assert!(!serialized.contains("st:"), "leaked st: in {serialized}");
    let forbidden_keys: BTreeSet<&str> = [
        "stability",
        "stability_days_before",
        "stability_days_after",
        "difficulty",
        "difficulty_before",
        "difficulty_after",
        "retrievability",
        "due_at_ms_before",
        "due_at_ms_after",
        "lp_id",
        "prompt_id",
        "evidence",
        "mastery_before",
        "mastery_after",
        "side_effects",
        "affected_lps",
        "exposed_only",
    ]
    .into_iter()
    .collect();

    fn walk(v: &Value, forbidden: &BTreeSet<&str>) {
        match v {
            Value::Object(map) => {
                for (k, child) in map {
                    assert!(
                        !forbidden.contains(k.as_str()),
                        "forbidden key {k} inside turn_reward"
                    );
                    walk(child, forbidden);
                }
            }
            Value::Array(arr) => {
                for child in arr {
                    walk(child, forbidden);
                }
            }
            _ => {}
        }
    }
    walk(tr, &forbidden_keys);

    if let Some(obj) = tr.as_object() {
        let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        let expected: BTreeSet<&str> =
            ["v", "card", "summary", "detail", "changes", "more_supporting"]
                .into_iter()
                .collect();
        assert_eq!(keys, expected, "exact schema keys required: {tr}");
        assert_eq!(obj["v"], 1);
        let summary = obj["summary"].as_str().expect("summary str");
        assert!(!summary.is_empty() && summary.chars().count() <= 120);
        if !obj["detail"].is_null() {
            let detail = obj["detail"].as_str().expect("detail str");
            assert!(detail.chars().count() <= 120);
        }
        let changes = obj["changes"].as_array().expect("changes array");
        assert!(changes.len() <= 3);
        for ch in changes {
            let cobj = ch.as_object().expect("change obj");
            let ckeys: BTreeSet<&str> = cobj.keys().map(String::as_str).collect();
            let cexpected: BTreeSet<&str> = [
                "role",
                "label",
                "tier",
                "text",
                "reason",
                "durable_promoted",
            ]
            .into_iter()
            .collect();
            assert_eq!(ckeys, cexpected, "exact change keys required: {ch}");
            let label = cobj["label"].as_str().expect("label str");
            assert!(!label.is_empty() && label.chars().count() <= 24);
        }
    }
}

/// Pack specifically exercising D48 §9 Q2 sentence-matched chip labels, off-target move_on,
/// multi-slot partial fill, earlier-try lapse with omitted topic `は`, and vocab settle.
fn build_d50_pack() -> Vec<u8> {
    let items = vec![
        // Intro 1: teaches `lp:gram.wa` with exemplar `"は"`
        json!({
            "id": "st:gram.wa/intro",
            "target_lp": "lp:gram.wa",
            "role": "intro",
            "band": JlptBand::N5,
            "explanation": "Topic marker は",
            "example": "わたしは学生です。",
            "target_surface": "は",
            "example_ja": "わたしは学生です。",
            "example_reading": "わたしはがくせいです",
            "example_en": "I am a student.",
            "prompt": "Say I am a student.",
            "support": [],
            "support_lps": [],
            "prereq_lps": [],
            "hint": "Use わたしは",
            "answer": "わたしは学生です。",
            "answer_ruby": [{ "text": "わたしは学生です。" }],
            "answer_glosses": [{ "surface": "わたしは学生です", "gloss": "I am a student" }],
            "slot_ruby": { "わたしは": [{ "text": "わたしは" }], "がくせいです": [{ "text": "学生です" }] },
            "lattice": {
                "lattice_id": "preview:st:gram.wa/intro",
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
                            "id": "r_wa_s0",
                            "accepted_surfaces": ["わたしは"],
                            "canonical_display": "わたしは",
                            "probed_lps": ["lp:gram.wa"]
                        }]
                    },
                    {
                        "id": "s1",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_wa_s1",
                            "accepted_surfaces": ["がくせいです", "学生です"],
                            "canonical_display": "がくせいです",
                            "probed_lps": []
                        }]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        }),
        // Intro 2: teaches `lp:lex.yomu` with exemplar `"飲んだ"` (deliberately mismatched
        // exemplar to verify sentence-matched override `"読んだ"` on later card!)
        json!({
            "id": "st:lex.yomu/intro",
            "target_lp": "lp:lex.yomu",
            "role": "intro",
            "band": JlptBand::N5,
            "explanation": "Verb read/drink exemplar",
            "example": "水を飲んだ。",
            "target_surface": "飲んだ",
            "example_ja": "水を飲んだ。",
            "example_reading": "みずをのんだ",
            "example_en": "Drank water.",
            "prompt": "Say drank water.",
            "support": [],
            "support_lps": [],
            "prereq_lps": [],
            "hint": "Use のんだ",
            "answer": "水を飲んだ。",
            "answer_ruby": [{ "text": "水を飲んだ。" }],
            "answer_glosses": [{ "surface": "みずをのんだ", "gloss": "drank" }],
            "slot_ruby": { "みずをのんだ": [{ "text": "水を飲んだ" }] },
            "lattice": {
                "lattice_id": "preview:st:lex.yomu/intro",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_yomu_intro",
                        "accepted_surfaces": ["みずをのんだ", "水を飲んだ"],
                        "canonical_display": "みずをのんだ",
                        "probed_lps": ["lp:lex.yomu"]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }),
        // Intro 3: teaches `lp:gram.mashita` with exemplar `"食べます"` (different from `"見ました"`!)
        json!({
            "id": "st:gram.mashita/intro",
            "target_lp": "lp:gram.mashita",
            "role": "intro",
            "band": JlptBand::N5,
            "explanation": "Polite past ending",
            "example": "毎日食べます。",
            "target_surface": "食べます",
            "example_ja": "毎日食べます。",
            "example_reading": "まいにちたべます",
            "example_en": "Eat every day.",
            "prompt": "Say eat every day.",
            "support": [],
            "support_lps": [],
            "prereq_lps": ["lp:gram.wa", "lp:lex.yomu"],
            "hint": "Use たべます",
            "answer": "毎日食べます。",
            "answer_ruby": [{ "text": "毎日食べます。" }],
            "answer_glosses": [{ "surface": "まいにちたべます", "gloss": "eat" }],
            "slot_ruby": { "まいにちたべます": [{ "text": "毎日食べます" }] },
            "lattice": {
                "lattice_id": "preview:st:gram.mashita/intro",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_mashita_intro",
                        "accepted_surfaces": ["まいにちたべます", "毎日食べます"],
                        "canonical_display": "まいにちたべます",
                        "probed_lps": ["lp:gram.mashita"]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }),
        // Practice card: `友達は読んだ見ました。` (probes `lp:gram.wa`, supporting `lp:lex.yomu` as
        // `"読んだ"`, target `lp:gram.mashita` as `"見ました"` — even though item `example_parts.target_surface`
        // is `"食べます"`!). Also supports an alternate `"ほんをみました"` that omits `"友達は"`, and
        // near-miss `"ともだちが"` failing `lp:gram.wa`!
        json!({
            "id": "st:gram.mashita/practice_seen",
            "target_lp": "lp:gram.mashita",
            "role": "practice",
            "band": JlptBand::N5,
            "explanation": "Polite past ending",
            "example": "毎日食べます。",
            "target_surface": "食べます",
            "example_ja": "毎日食べます。",
            "example_reading": "まいにちたべます",
            "example_en": "Eat every day.",
            "prompt": "Say politely that your friend read and saw it.",
            "support": [],
            "support_lps": ["lp:gram.wa", "lp:lex.yomu"],
            "prereq_lps": ["lp:gram.wa", "lp:lex.yomu"],
            "hint": "Use 見ました",
            "answer": "友達は読んだ見ました。",
            "answer_ruby": [{ "text": "友達は読んだ見ました。" }],
            "answer_glosses": [
                { "surface": "友達は", "gloss": "friend" },
                { "surface": "読んだ", "gloss": "read" },
                { "surface": "見ました", "gloss": "saw" }
            ],
            "slot_ruby": {
                "ともだちは": [{ "text": "友達", "reading": "ともだち" }, { "text": "は" }],
                "よんだ": [{ "text": "読", "reading": "よ" }, { "text": "んだ" }],
                "みました": [{ "text": "見", "reading": "み" }, { "text": "ました" }]
            },
            "lattice": {
                "lattice_id": "preview:st:gram.mashita/practice_seen",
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
                                "id": "r_ps_s0_ok",
                                "accepted_surfaces": ["ともだちは", "友達は"],
                                "canonical_display": "ともだちは",
                                "probed_lps": ["lp:gram.wa"]
                            },
                            {
                                "id": "r_ps_s0_alt",
                                "accepted_surfaces": ["ほんを", "本を"],
                                "canonical_display": "ほんを",
                                "is_alternate_only": true,
                                "probed_lps": []
                            },
                            {
                                "id": "r_ps_s0_nm",
                                "accepted_surfaces": ["ともだちが", "友達が"],
                                "canonical_display": "ともだちが",
                                "is_contrast_near_miss": true,
                                "contrast_failed_lps": ["lp:gram.wa"],
                                "contrast_code": "contrast_near_miss"
                            }
                        ]
                    },
                    {
                        "id": "s1",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_ps_s1_ok",
                            "accepted_surfaces": ["よんだ", "読んだ"],
                            "canonical_display": "よんだ",
                            "probed_lps": ["lp:lex.yomu"]
                        }]
                    },
                    {
                        "id": "s2",
                        "display_order": 2,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_ps_s2_ok",
                                "accepted_surfaces": ["みました", "見ました"],
                                "canonical_display": "みました",
                                "probed_lps": ["lp:gram.mashita"]
                            },
                            {
                                "id": "r_ps_s2_off",
                                "accepted_surfaces": ["みた", "見た"],
                                "canonical_display": "みた",
                                "is_alternate_only": true,
                                "probed_lps": []
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        }),
    ];
    let vocab_items = json!([
        {
            "vocab_item_id": "voc:d50.atatakai",
            "lp_id": "lp:lex.d50.atatakai",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "warm",
            "accepted_surfaces": ["暖かい", "あたたかい"],
            "canonical_display": "暖かい",
            "canonical_reading": "あたたかい",
            "accepted_readings": ["あたたかい"],
            "hint_cues": ["starts with a"]
        }
    ]);
    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d50-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": vocab_items,
        "lp_utilities": {
            "lp:gram.wa": 0.90,
            "lp:lex.yomu": 0.80,
            "lp:gram.mashita": 0.95
        }
    }))
    .unwrap()
}

fn setup_dispatcher(pack_bytes: &[u8]) -> (TempDir, RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>, TestClock, AuthContext) {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("learner.redb");
    let store = RedbEventStore::open(&db_path).unwrap();
    let loaded = parse_preview_pack_bytes(pack_bytes).unwrap();
    let engine = CoreSessionEngine::from_preview_pack(loaded).unwrap();
    let clock = TestClock::new(1_700_000_000_000);
    let dispatcher = RpcDispatcher::new(store, engine, clock.clone()).with_admin_inspector(true);
    let auth = AuthContext::new("d50-learner");
    (dir, dispatcher, clock, auth)
}

#[test]
fn section_7_and_8_turn_reward_projection_contract_parity() {
    // §7.1: One go, with supporting credit
    let lq_7_1 = json!({
        "prompt_id": "st:lex.kinou.yesterday/intro",
        "activity_channel": "sentence_production",
        "outcome": "clean_one_shot",
        "side_effects": [],
        "affected_lps": [
            {
                "lp_id": "lp:lex.kinou.yesterday",
                "label": "昨日",
                "role": "target",
                "track": "production",
                "evidence": "unaided_correct",
                "srs_rating": "good",
                "mastery_before": "learning",
                "mastery_after": "learning",
                "stability_days_before": 2.4,
                "stability_days_after": 5.1,
                "direction": "up"
            },
            {
                "lp_id": "lp:gram.ga.subject",
                "label": "が",
                "role": "support",
                "track": "production",
                "evidence": "implicit_hard",
                "srs_rating": "hard",
                "mastery_before": "learning",
                "mastery_after": "learning",
                "stability_days_before": 0.4530,
                "stability_days_after": 0.5532,
                "direction": "up"
            },
            {
                "lp_id": "lp:lex.yobu.call",
                "label": "呼びました",
                "role": "support",
                "track": "production",
                "evidence": "implicit_good",
                "srs_rating": "good",
                "mastery_before": "learning",
                "mastery_after": "learning",
                "stability_days_before": 1.2661,
                "stability_days_after": 2.3323,
                "direction": "up"
            }
        ]
    });
    let r_7_1 = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&lq_7_1), Some("st:lex.kinou.yesterday/intro"))
            .unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_7_1);
    assert_eq!(r_7_1["card"], "one_shot");
    assert_eq!(r_7_1["summary"], "Complete. 昨日 is stronger.");
    assert_eq!(r_7_1["detail"], Value::Null);
    assert_eq!(r_7_1["changes"][0]["label"], "昨日");
    assert_eq!(r_7_1["changes"][1]["label"], "呼びました");
    assert_eq!(r_7_1["changes"][2]["label"], "が");
    assert_eq!(r_7_1["changes"][2]["tier"], "nudged");

    // §7.2: Clean, in parts
    let lq_7_2 = json!({
        "prompt_id": "st:lex.kinou.yesterday/delayed_1",
        "activity_channel": "sentence_production",
        "outcome": "partial",
        "side_effects": [],
        "affected_lps": [{
            "lp_id": "lp:lex.kinou.yesterday",
            "label": "昨日",
            "role": "target",
            "track": "production",
            "evidence": "unaided_correct",
            "srs_rating": "hard",
            "mastery_before": "learning",
            "mastery_after": "learning",
            "stability_days_before": 2.4,
            "stability_days_after": 3.1,
            "direction": "up"
        }]
    });
    let r_7_2 = serde_json::to_value(
        project_turn_reward_from_last_question_json(
            Some(&lq_7_2),
            Some("st:lex.kinou.yesterday/delayed_1"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_7_2);
    assert_eq!(r_7_2["card"], "clean_partial");
    assert_eq!(r_7_2["summary"], "Complete in parts. Lighter boost for 昨日.");
    assert_eq!(r_7_2["detail"], "Long term needs the whole answer in one go.");
    assert_eq!(r_7_2["changes"][0]["tier"], "nudged");
    assert_eq!(r_7_2["changes"][0]["text"], "昨日 · a little stronger");

    // §7.3: Long-term milestone
    let lq_7_3 = json!({
        "prompt_id": "st:gram.ni.time/delayed_2",
        "activity_channel": "sentence_production",
        "outcome": "clean_one_shot",
        "side_effects": [],
        "affected_lps": [{
            "lp_id": "lp:gram.ni.time",
            "label": "に",
            "role": "target",
            "track": "production",
            "evidence": "unaided_correct",
            "srs_rating": "good",
            "mastery_before": "learning",
            "mastery_after": "durable",
            "stability_days_before": 12.0,
            "stability_days_after": 27.0,
            "direction": "up"
        }]
    });
    let r_7_3 = serde_json::to_value(
        project_turn_reward_from_last_question_json(
            Some(&lq_7_3),
            Some("st:gram.ni.time/delayed_2"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_7_3);
    assert_eq!(r_7_3["summary"], "Complete. に is now remembered long term.");
    assert_eq!(r_7_3["changes"][0]["tier"], "durable_mastery");
    assert_eq!(r_7_3["changes"][0]["durable_promoted"], true);

    // §7.4: Miss, then Show answer (vocab)
    let lq_7_4 = json!({
        "prompt_id": "vocab:lex.atatakai.warm",
        "activity_channel": "vocab_standalone",
        "outcome": "given_up",
        "side_effects": [],
        "affected_lps": [{
            "lp_id": "lp:lex.atatakai.warm",
            "label": "暖かい",
            "role": "target",
            "track": "standalone_vocab",
            "evidence": "vocab_standalone_error",
            "srs_rating": "again",
            "lapse_source": "try",
            "mastery_before": "learning",
            "mastery_after": "learning",
            "stability_days_before": 3.0,
            "stability_days_after": 0.4,
            "direction": "down"
        }]
    });
    let r_7_4 = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&lq_7_4), Some("vocab:lex.atatakai.warm"))
            .unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_7_4);
    assert_eq!(r_7_4["card"], "shown");
    assert_eq!(r_7_4["summary"], "Shown. 暖かい comes back soon.");
    assert_eq!(r_7_4["changes"][0]["reason"], "lapse_this_turn");

    // §7.5: Earlier miss, then right answer
    let lq_7_5 = json!({
        "prompt_id": "st:lex.miru.watch/delayed_1",
        "activity_channel": "sentence_production",
        "outcome": "assisted",
        "side_effects": [],
        "affected_lps": [{
            "lp_id": "lp:gram.wa.topic",
            "label": "は",
            "role": "support",
            "track": "production",
            "evidence": "unaided_error",
            "srs_rating": "again",
            "lapse_source": "try",
            "mastery_before": "learning",
            "mastery_after": "learning",
            "stability_days_before": 6.0,
            "stability_days_after": 0.7,
            "direction": "down"
        }]
    });
    let r_7_5 = serde_json::to_value(
        project_turn_reward_from_last_question_json(
            Some(&lq_7_5),
            Some("st:lex.miru.watch/delayed_1"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_7_5);
    assert_eq!(r_7_5["card"], "assisted");
    assert_eq!(
        r_7_5["summary"],
        "Complete. は comes back soon: an earlier try missed it."
    );
    assert_eq!(
        r_7_5["detail"],
        "Your finished answer was right. The schedule keeps the earlier miss."
    );
    assert_eq!(r_7_5["changes"][0]["reason"], "lapse_prior_try");

    // §8.3: prompt_id mismatch -> None
    assert!(
        project_turn_reward_from_last_question_json(Some(&lq_7_1), Some("st:other/card")).is_none()
    );

    // §8.4: placement -> None, moved_on -> empty changes
    let mut placement_q = lq_7_1.clone();
    placement_q["side_effects"] = json!(["Placement turn"]);
    assert!(
        project_turn_reward_from_last_question_json(
            Some(&placement_q),
            Some("st:lex.kinou.yesterday/intro")
        )
        .is_none()
    );

    let moved_on_q = json!({
        "prompt_id": "st:x/1",
        "activity_channel": "sentence_production",
        "outcome": "moved_on",
        "side_effects": [],
        "affected_lps": [{
            "lp_id": "lp:x",
            "label": "水",
            "role": "target",
            "track": "production",
            "evidence": "exposed_only",
            "direction": "flat"
        }]
    });
    let r_mo = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&moved_on_q), Some("st:x/1")).unwrap(),
    )
    .unwrap();
    assert_eq!(r_mo["card"], "moved_on");
    assert_eq!(r_mo["summary"], "Moved on.");
    assert_eq!(r_mo["changes"], json!([]));

    // §8.5: exposed_only -> No review change.
    let exp_q = json!({
        "prompt_id": "st:x/1",
        "activity_channel": "sentence_production",
        "outcome": "clean_one_shot",
        "side_effects": ["Exposure only (schedule unchanged)"],
        "affected_lps": [{
            "lp_id": "lp:x",
            "label": "水",
            "role": "target",
            "track": "production",
            "evidence": "exposed_only",
            "direction": "flat"
        }]
    });
    let r_exp = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&exp_q), Some("st:x/1")).unwrap(),
    )
    .unwrap();
    assert_eq!(r_exp["summary"], "Complete. No review change.");
    assert_eq!(r_exp["changes"], json!([]));

    // §8.6: direction mismatch withheld -> Complete.
    let dir_q = json!({
        "prompt_id": "st:x/1",
        "activity_channel": "sentence_production",
        "outcome": "clean_one_shot",
        "side_effects": [],
        "affected_lps": [{
            "lp_id": "lp:x",
            "label": "水",
            "role": "target",
            "track": "production",
            "evidence": "unaided_correct",
            "srs_rating": "good",
            "stability_days_before": 5.0,
            "stability_days_after": 2.0,
            "direction": "down"
        }]
    });
    let r_dir = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&dir_q), Some("st:x/1")).unwrap(),
    )
    .unwrap();
    assert_eq!(r_dir["summary"], "Complete.");
    assert_eq!(r_dir["changes"], json!([]));

    // §8.7: 4 supporting gains -> 2 + more_supporting: 2; supporting lapse never trimmed
    let four_sup_q = json!({
        "prompt_id": "st:x/4sup",
        "activity_channel": "sentence_production",
        "outcome": "clean_one_shot",
        "side_effects": [],
        "affected_lps": [
            { "lp_id": "lp:s1", "label": "私", "role": "support", "track": "production", "evidence": "implicit_good", "stability_days_before": 2.0, "stability_days_after": 9.0, "direction": "up" },
            { "lp_id": "lp:s2", "label": "は", "role": "support", "track": "production", "evidence": "implicit_hard", "stability_days_before": 1.0, "stability_days_after": 1.2, "direction": "up" },
            { "lp_id": "lp:s3", "label": "毎日", "role": "support", "track": "production", "evidence": "implicit_good", "stability_days_before": 1.5, "stability_days_after": 3.0, "direction": "up" },
            { "lp_id": "lp:s4", "label": "飲む", "role": "support", "track": "production", "evidence": "implicit_good", "stability_days_before": 1.0, "stability_days_after": 2.5, "direction": "up" },
            { "lp_id": "lp:s5", "label": "に", "role": "support", "track": "production", "evidence": "unaided_error", "srs_rating": "again", "lapse_source": "try", "stability_days_before": 4.0, "stability_days_after": 0.5, "direction": "down" }
        ]
    });
    let r_sup = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&four_sup_q), Some("st:x/4sup")).unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_sup);
    assert_eq!(r_sup["changes"].as_array().unwrap().len(), 2);
    assert_eq!(r_sup["changes"][0]["label"], "に");
    assert_eq!(r_sup["changes"][0]["tier"], "back_soon");
    assert_eq!(r_sup["more_supporting"], 3);

    // §8.8: internal `lp:` / `st:` label withheld
    let leak_q = json!({
        "prompt_id": "st:x/leak",
        "activity_channel": "sentence_production",
        "outcome": "clean_one_shot",
        "side_effects": [],
        "affected_lps": [
            { "lp_id": "lp:lex.bad", "label": "lp:lex.bad", "role": "target", "track": "production", "evidence": "unaided_correct", "direction": "up" },
            { "lp_id": "lp:gram.good", "label": "を", "role": "support", "track": "production", "evidence": "implicit_good", "stability_days_before": 1.0, "stability_days_after": 2.0, "direction": "up" }
        ]
    });
    let r_leak = serde_json::to_value(
        project_turn_reward_from_last_question_json(Some(&leak_q), Some("st:x/leak")).unwrap(),
    )
    .unwrap();
    assert_turn_reward_zero_leaks(&r_leak);
    assert_eq!(r_leak["changes"].as_array().unwrap().len(), 1);
    assert_eq!(r_leak["changes"][0]["label"], "を");
}

#[test]
fn d48_sentence_matched_chip_labels_and_open_card_omission() {
    let (_dir, d, clock, auth) = setup_dispatcher(&build_d50_pack());
    let sid = "s-d50-labels";
    let mut rev = 0u64;

    // Complete all 3 intros first (teach cards omit turn_reward while open, and emit
    // "Complete. No review change." when closed because Teach is exposure_only).
    for ans in ["わたしはがくせいです", "みずをのんだ", "まいにちたべます"] {
        let nxt = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "mode": "practice" }),
        )
        .result
        .unwrap();
        rev = nxt["session_rev"].as_u64().unwrap();
        assert!(nxt.get("turn_reward").is_none(), "session.next must omit turn_reward");

        // Teach-begin omits turn_reward
        let begin = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        rev = begin["session_rev"].as_u64().unwrap();
        assert!(begin.get("turn_reward").is_none(), "teach begin must omit turn_reward");

        let done = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": ans }),
        )
        .result
        .unwrap();
        rev = done["session_rev"].as_u64().unwrap();
        assert_eq!(done["completed"], true);
        let tr = &done["turn_reward"];
        assert_turn_reward_zero_leaks(tr);
        assert_eq!(tr["summary"], "Complete. No review change.");
    }

    // Advance clock 2 days so practice card updates FSRS cleanly.
    clock.advance_ms(2 * DAY_MS);

    let mut p_card = Value::Null;
    for _ in 0..8 {
        let nxt = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "mode": "practice" }),
        )
        .result
        .unwrap();
        rev = nxt["session_rev"].as_u64().unwrap();
        assert!(nxt.get("turn_reward").is_none());
        if nxt["prompt"]["prompt"] == "Say politely that your friend read and saw it." {
            p_card = nxt;
            break;
        }
        let gu = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        rev = gu["session_rev"].as_u64().unwrap();
    }
    assert!(
        p_card.is_object(),
        "expected practice_seen card to be dealt after intros"
    );

    // Open-card reject, partial fill, hint, attempt.apply must all OMIT turn_reward
    let rej = rpc(
        &d,
        &auth,
        11,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ちがう" }),
    )
    .result
    .unwrap();
    rev = rej["session_rev"].as_u64().unwrap();
    assert_eq!(rej["completed"], false);
    assert!(rej.get("turn_reward").is_none(), "reject must omit turn_reward");

    let hint = rpc(
        &d,
        &auth,
        12,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = hint["session_rev"].as_u64().unwrap();
    assert!(hint.get("turn_reward").is_none(), "hint must omit turn_reward");

    let partial = rpc(
        &d,
        &auth,
        13,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ともだちは" }),
    )
    .result
    .unwrap();
    rev = partial["session_rev"].as_u64().unwrap();
    assert!(partial.get("turn_reward").is_none(), "attempt.apply must omit turn_reward");

    // Complete remaining two slots in one go: must label `lp:gram.mashita` as `見ました`
    // (NOT `食べます`) and `lp:lex.yomu` as `読んだ` (NOT `飲んだ`)!
    let done = rpc(
        &d,
        &auth,
        14,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "よんだ みました" }),
    )
    .result
    .unwrap();
    rev = done["session_rev"].as_u64().unwrap();
    assert_eq!(done["completed"], true);
    let tr = &done["turn_reward"];
    assert_turn_reward_zero_leaks(tr);

    let insp = inspect(&d, &auth, 15, sid);
    let affected = insp["last_question"]["affected_lps"].as_array().unwrap();
    let mashita = affected.iter().find(|x| x["lp_id"] == "lp:gram.mashita").unwrap();
    let yomu = affected.iter().find(|x| x["lp_id"] == "lp:lex.yomu").unwrap();
    assert_eq!(mashita["label"], "見ました", "must match sentence surface, never exemplar 食べます");
    assert_eq!(yomu["label"], "読んだ", "must match sentence surface, never exemplar 飲んだ");

    assert_eq!(tr["card"], "assisted");

    // Next deal: clean unhinted one-shot completion on `practice_seen` so `turn_reward.changes[]`
    // emits sentence-matched `"見ました"` (never exemplar `"食べます"` or `"飲んだ"`).
    clock.advance_ms(2 * DAY_MS);
    let mut found_clean = false;
    for _ in 0..8 {
        let nxt = rpc(
            &d,
            &auth,
            16,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "mode": "practice" }),
        )
        .result
        .unwrap();
        rev = nxt["session_rev"].as_u64().unwrap();
        if nxt["prompt"]["prompt"] == "Say politely that your friend read and saw it." {
            found_clean = true;
            let clean_done = rpc(
                &d,
                &auth,
                17,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ともだちは よんだ みました" }),
            )
            .result
            .unwrap();
            let _ = clean_done["session_rev"].as_u64().unwrap();
            let tr_clean = &clean_done["turn_reward"];
            assert_turn_reward_zero_leaks(tr_clean);
            let changes = tr_clean["changes"].as_array().unwrap();
            assert!(
                changes.iter().any(|c| c["label"] == "見ました"),
                "expected 見ました in clean tr={tr_clean}"
            );
            assert!(!changes.iter().any(|c| c["label"] == "食べます"));
            assert!(!changes.iter().any(|c| c["label"] == "飲んだ"));
            break;
        }
        let gu = rpc(
            &d,
            &auth,
            18,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        rev = gu["session_rev"].as_u64().unwrap();
    }
    assert!(found_clean, "clean practice_seen card should be dealt");

    // Fresh session deal: test earlier near-miss on `は` (`ともだちが`) followed by alternate `ほんを`
    // omitting `友達は` -> `lp:gram.wa` has NO realized surface in finished sentence,
    // so it must fall back cleanly to pack LP label `"は"`!
    let (_dir2, d2, clock2, auth2) = setup_dispatcher(&build_d50_pack());
    let sid2 = "s-d50-omitted-wa";
    let mut rev2 = 0u64;
    for ans in ["わたしはがくせいです", "みずをのんだ", "まいにちたべます"] {
        let nxt = rpc(
            &d2,
            &auth2,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2, "mode": "practice" }),
        )
        .result
        .unwrap();
        rev2 = nxt["session_rev"].as_u64().unwrap();
        let b = rpc(
            &d2,
            &auth2,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2 }),
        )
        .result
        .unwrap();
        rev2 = b["session_rev"].as_u64().unwrap();
        let dn = rpc(
            &d2,
            &auth2,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2, "input": ans }),
        )
        .result
        .unwrap();
        rev2 = dn["session_rev"].as_u64().unwrap();
    }
    clock2.advance_ms(2 * DAY_MS);
    let mut found_practice = false;
    for _ in 0..8 {
        let nxt = rpc(
            &d2,
            &auth2,
            20,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2, "mode": "practice" }),
        )
        .result
        .unwrap();
        rev2 = nxt["session_rev"].as_u64().unwrap();
        let is_practice_seen =
            nxt["prompt"]["prompt"] == "Say politely that your friend read and saw it.";
        if is_practice_seen {
            found_practice = true;
            // Near miss `ともだちが` -> lapses `lp:gram.wa`
            let nm = rpc(
                &d2,
                &auth2,
                21,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2, "input": "ともだちが" }),
            )
            .result
            .unwrap();
            rev2 = nm["session_rev"].as_u64().unwrap();
            assert!(nm.get("turn_reward").is_none());

            // Complete using alternate `ほんを` (omits `友達は`), plus `よんだ`, `みました`
            let fin = rpc(
                &d2,
                &auth2,
                22,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2, "input": "ほんを よんだ みました" }),
            )
            .result
            .unwrap();
            let _ = fin["session_rev"].as_u64().unwrap();
            assert_eq!(fin["completed"], true);
            let tr2 = &fin["turn_reward"];
            assert_turn_reward_zero_leaks(tr2);
            let insp2 = inspect(&d2, &auth2, 23, sid2);
            let wa = insp2["last_question"]["affected_lps"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["lp_id"] == "lp:gram.wa")
                .unwrap();
            assert_eq!(wa["label"], "は", "omitted subject LP must fall back cleanly to は");
            assert!(
                tr2["changes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c["label"] == "は" && c["tier"] == "back_soon" && c["reason"] == "lapse_prior_try"),
                "expected は back_soon lapse_prior_try in {tr2}"
            );
            break;
        }
        let gu = rpc(
            &d2,
            &auth2,
            29,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": sid2 }),
        )
        .result
        .unwrap();
        rev2 = gu["session_rev"].as_u64().unwrap();
        let _ = gu["turn_reward"].clone();
    }
    assert!(found_practice, "practice_seen card should be dealt");
}

#[test]
fn flush_batch_and_placement_and_moved_on_and_abstain_emit_exact_turn_reward() {
    let (_dir, d, _clock, auth) = setup_dispatcher(&build_d50_pack());
    let sid = "s-d50-batch";

    // 1. wasm_batch session.resume + session.prefetch_batch
    let res = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": sid,
            "client_capabilities": { "client_grading": "wasm_batch", "wasm_abi": "v1", "max_batch_size": 5 }
        }),
    )
    .result
    .unwrap();
    assert!(res.get("turn_reward").is_none());
    let rev = res["session_rev"].as_u64().unwrap();

    let pre = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "count": 2 }),
    )
    .result
    .unwrap();
    let rev = pre["session_rev"].as_u64().unwrap();
    let batch_id = pre["batch_id"].as_str().unwrap().to_owned();
    let cards = pre["cards"].as_array().unwrap();
    let c0 = &cards[0];
    let c1 = &cards[1];
    let c0_pid = c0["prompt_id"].as_str().unwrap().to_owned();
    let c1_pid = c1["prompt_id"].as_str().unwrap().to_owned();
    let c0_ans = c0["accepted_answer"].as_str().unwrap().to_owned();

    // Flush batch with: open teach-begin, close card 0, give_up card 1
    let flush = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": batch_id,
                    "card_idx": 0,
                    "prompt_id": c0_pid,
                    "method": "attempt.submit"
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": batch_id,
                    "card_idx": 0,
                    "prompt_id": c0_pid,
                    "method": "attempt.submit",
                    "input": c0_ans
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": batch_id,
                    "card_idx": 1,
                    "prompt_id": c1_pid,
                    "method": "session.give_up"
                }
            ]
        }),
    )
    .result
    .unwrap();

    let action_results = flush["action_results"].as_array().unwrap();
    assert_eq!(action_results.len(), 3);
    assert!(
        action_results[0]["view"].get("turn_reward").is_none(),
        "open action inside flush_batch must omit turn_reward"
    );
    let tr_c0 = &action_results[1]["view"]["turn_reward"];
    assert_turn_reward_zero_leaks(tr_c0);
    assert_eq!(tr_c0["card"], "one_shot", "unexpected flush: {flush}");
    let tr_c1 = &action_results[2]["view"]["turn_reward"];
    assert_turn_reward_zero_leaks(tr_c1);
    assert_eq!(tr_c1["card"], "shown");

    // 2. Placement turn emits `"turn_reward": null` on close and omits on open
    let (_pdir, pd, _pclock, pauth) = setup_dispatcher(&build_d50_pack());
    let psid = "s-d50-placement";
    let pstart = rpc(
        &pd,
        &pauth,
        10,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": psid }),
    )
    .result
    .unwrap();
    assert!(pstart.get("turn_reward").is_none());
    let prev = pstart["session_rev"].as_u64().unwrap();

    let pclose = rpc(
        &pd,
        &pauth,
        11,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": prev, "session_id": psid }),
    )
    .result
    .unwrap();
    assert_eq!(pclose["given_up"], true);
    assert_eq!(
        pclose.get("turn_reward"),
        Some(&Value::Null),
        "closed placement turn must emit explicit null turn_reward"
    );

    // 3. FeedbackSubmit unseen_alt_challenge on active turn closes as `set_aside`; ux_note omits
    let (_fdir, fd, _fclock, fauth) = setup_dispatcher(&build_d50_pack());
    let fsid = "s-d50-abstain";
    let fnxt = rpc(
        &fd,
        &fauth,
        20,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": fsid, "mode": "practice" }),
    )
    .result
    .unwrap();
    let frev = fnxt["session_rev"].as_u64().unwrap();
    let tid = fnxt["prompt"]["turn_id"].as_str().unwrap().to_owned();

    let fnote = rpc(
        &fd,
        &fauth,
        21,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": frev,
            "session_id": fsid,
            "turn_id": tid,
            "kind": "ux_note",
            "note": "test"
        }),
    )
    .result
    .unwrap();
    let frev = fnote["session_rev"].as_u64().unwrap();
    assert!(fnote.get("turn_reward").is_none(), "non-abstain feedback must omit turn_reward");

    let fabstain = rpc(
        &fd,
        &fauth,
        22,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": frev,
            "session_id": fsid,
            "turn_id": tid,
            "kind": "unseen_alt_challenge"
        }),
    )
    .result
    .unwrap();
    assert_eq!(fabstain["abstained"], true);
    let tr_abs = &fabstain["turn_reward"];
    assert_turn_reward_zero_leaks(tr_abs);
    assert_eq!(tr_abs["card"], "set_aside");
    assert_eq!(tr_abs["summary"], "Set aside for review.");
    assert_eq!(tr_abs["changes"], json!([]));
}

#[test]
fn standalone_vocab_turn_reward_uses_canonical_display_never_conjugated_sentence_surface() {
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d51-vocab-label-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [{
            "id": "st:lex.mieru.visible/intro",
            "target_lp": "lp:lex.mieru.visible",
            "domain": "vocab",
            "role": "intro",
            "band": JlptBand::N4,
            "explanation": "Be visible.",
            "example": "ここから見えない。 (ここからみえない。) \"Can't see from here.\"",
            "example_parts": { "target_surface": "見えない" },
            "prompt": "Say it isn't visible from here.",
            "support": [],
            "support_lps": [],
            "prereq_lps": [],
            "hint": "Use 見えない",
            "answer": "ここから見えない。",
            "answer_ruby": [{ "text": "ここから見えない。" }],
            "answer_glosses": [{ "surface": "ここから見えない", "gloss": "can't see from here" }],
            "lattice": {
                "lattice_id": "preview:st:lex.mieru.visible/intro",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_mieru",
                        "accepted_surfaces": ["ここからみえない", "ここから見えない"],
                        "canonical_display": "ここから見えない",
                        "probed_lps": ["lp:lex.mieru.visible"]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }],
        "vocab_items": [{
            "vocab_item_id": "vocab:lex.mieru.visible",
            "lp_id": "lp:lex.mieru.visible",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N4",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "Be visible",
            "accepted_surfaces": ["見える", "みえる"],
            "canonical_display": "見える",
            "canonical_reading": "みえる",
            "accepted_readings": ["みえる"],
            "hint_cues": ["starts with み"]
        }],
        "lp_utilities": {
            "lp:lex.mieru.visible": 0.90
        }
    }))
    .unwrap();

    let (_dir, d, clock, auth) = setup_dispatcher(&pack);
    let sid = "s-vocab-canon";
    let mode_res = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": sid,
            "activity_mode": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    let mut rev = mode_res["session_rev"].as_u64().unwrap();

    // 1. Clean one-shot standalone vocab recall must emit "見える", NEVER sentence "見えない".
    let nxt = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = nxt["session_rev"].as_u64().unwrap();
    assert_eq!(nxt["activity_channel"], "vocab_standalone");

    let done = rpc(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": "見える"
        }),
    )
    .result
    .unwrap();
    rev = done["session_rev"].as_u64().unwrap();
    assert_eq!(done["completed"], true);

    let tr = &done["turn_reward"];
    assert_turn_reward_zero_leaks(tr);
    assert_eq!(tr["card"], "one_shot");
    assert_eq!(tr["summary"], "Complete. 見える is stronger.");
    assert_eq!(tr["changes"][0]["label"], "見える");
    assert_eq!(tr["changes"][0]["text"], "見える · stronger");

    let insp = inspect(&d, &auth, 4, sid);
    assert_eq!(
        insp["last_question"]["affected_lps"][0]["label"], "見える",
        "last_question.affected_lps[].label must use vocab canonical_display, not sentence 見えない"
    );

    // 2. Advance clock past due interval, then miss and give_up -> must also emit "見える", never "見えない".
    clock.advance_ms(5 * DAY_MS);
    let nxt2 = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = nxt2["session_rev"].as_u64().unwrap();
    assert_ne!(nxt2.get("srs_update_eligible"), Some(&json!(false)));

    let wrong = rpc(
        &d,
        &auth,
        6,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": "きこえる"
        }),
    )
    .result
    .unwrap();
    rev = wrong["session_rev"].as_u64().unwrap();
    assert_eq!(wrong["accepted"], false);

    let gu = rpc(
        &d,
        &auth,
        7,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(gu["given_up"], true);

    let tr_gu = &gu["turn_reward"];
    assert_turn_reward_zero_leaks(tr_gu);
    assert_eq!(tr_gu["card"], "shown");
    assert_eq!(tr_gu["summary"], "Shown. 見える comes back soon.");
    assert_eq!(tr_gu["changes"][0]["label"], "見える");

    let insp2 = inspect(&d, &auth, 8, sid);
    assert_eq!(insp2["last_question"]["affected_lps"][0]["label"], "見える");
}
