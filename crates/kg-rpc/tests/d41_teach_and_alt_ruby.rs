#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    LoadedPreviewPack, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT, METHOD_PLACEMENT_START,
    METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher, parse_preview_pack_bytes,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

#[derive(Clone)]
struct TestClock(Arc<AtomicI64>);

impl TestClock {
    fn new(ms: i64) -> Self {
        Self(Arc::new(AtomicI64::new(ms)))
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

fn ruby_text(segs: &Value) -> String {
    segs.as_array()
        .unwrap()
        .iter()
        .map(|s| s["text"].as_str().unwrap())
        .collect()
}

fn gloss_text(parts: &Value) -> String {
    parts
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["surface"].as_str().unwrap())
        .collect()
}

#[test]
fn teach_example_prefers_matching_register_and_lexeme_form_with_parity() {
    let make_simple = |id: &str,
                       lp: &str,
                       role: &str,
                       register: &str,
                       support_lps: Vec<&str>,
                       answer: &str,
                       surface: &str,
                       example_en: &str| {
        json!({
            "id": id,
            "target_lp": lp,
            "role": role,
            "explanation": format!("Explanation for {lp}"),
            "example": format!("{answer} ({answer}) \"{example_en}\""),
            "self_teach_example": {
                "example": format!("{answer} ({answer}) \"{example_en}\""),
                "target_surface": surface,
                "target_ruby": [{ "text": surface }],
                "example_reading": answer,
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
                "register_policy": {
                    "kind": "required",
                    "required": register,
                    "required_target_lps": [lp]
                },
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
                        "register": register,
                        "probed_lps": [lp]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    // 1. Written register prompt (`st:gram.de-wa-nai/intro`) must NEVER choose casual sibling
    //    even though the casual sibling has 1 known support LP and the written sibling has 0.
    // 2. Lexeme LP (`lp:lex.kau.buy`) plain non-past (`買う`) must prefer matching casual base form
    //    (`買う`) over casual past (`買った`) or polite te-form (`買って`), even when `買った` has more
    //    known support.
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            make_simple(
                "st:sup.known/intro",
                "lp:sup.known",
                "intro",
                "casual",
                vec![],
                "ぱぴ。",
                "ぱぴ",
                "Known support"
            ),
            make_simple(
                "st:gram.de-wa-nai/intro",
                "lp:gram.de-wa-nai.copula-negative",
                "intro",
                "written",
                vec![],
                "みずではない。",
                "ではない",
                "Not water (written)"
            ),
            make_simple(
                "st:gram.de-wa-nai/probe",
                "lp:gram.de-wa-nai.copula-negative",
                "probe",
                "casual",
                vec!["lp:sup.known"],
                "ともだちじゃない。",
                "じゃない",
                "Casual friend (must not be chosen for written)"
            ),
            make_simple(
                "st:gram.de-wa-nai/delayed_1",
                "lp:gram.de-wa-nai.copula-negative",
                "delayed_1",
                "written",
                vec![],
                "せんせいではない。",
                "ではない",
                "Written teacher (must win)"
            ),
            make_simple(
                "st:lex.kau.buy/intro",
                "lp:lex.kau.buy",
                "intro",
                "casual",
                vec![],
                "かう。",
                "買う",
                "Buying (quizzed)"
            ),
            make_simple(
                "st:lex.kau.buy/probe_polite_te",
                "lp:lex.kau.buy",
                "probe",
                "polite",
                vec!["lp:sup.known"],
                "おちゃをかっています。",
                "買って",
                "Polite te-form (must lose on register and form)"
            ),
            make_simple(
                "st:lex.kau.buy/delayed_1_casual_past",
                "lp:lex.kau.buy",
                "delayed_1",
                "casual",
                vec!["lp:sup.known"],
                "しんぶんかった。",
                "買った",
                "Casual past (must lose to matching base form)"
            ),
            make_simple(
                "st:lex.kau.buy/delayed_2_casual_base",
                "lp:lex.kau.buy",
                "delayed_2",
                "casual",
                vec![],
                "いつもかう。",
                "買う",
                "Casual base form (must win)"
            )
        ],
        "vocab_items": [
            {
                "vocab_item_id": "vocab:lex.kau.buy",
                "lp_id": "lp:lex.kau.buy",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "symbolic_fixture",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "buy",
                "accepted_surfaces": ["買う", "かう"],
                "canonical_display": "買う",
                "canonical_reading": "かう",
                "accepted_readings": ["かう"],
                "hint_cues": []
            }
        ]
    }))
    .unwrap();

    let mut h = ParityHarness::with_pack("teach-reg-lex", 0, 1_700_000_000_000, &pack);
    let mode = h
        .call_and_assert_parity(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "activity_mode": "sentence_production"
            }),
        )
        .result
        .unwrap();
    let mut rev = mode["session_rev"].as_u64().unwrap();

    // Learn lp:sup.known first so it enters known_lps.
    let n1 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
    rev = n1["session_rev"].as_u64().unwrap();
    assert_eq!(n1["prompt"]["prompt"], "Prompt st:sup.known/intro");
    let a1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "ぱぴ"
            }),
        )
        .result
        .unwrap();
    rev = a1["session_rev"].as_u64().unwrap();

    // Deal written `de-wa-nai`: must select `delayed_1` (written), never `probe` (casual).
    let n2 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
    rev = n2["session_rev"].as_u64().unwrap();
    assert_eq!(n2["prompt"]["prompt"], "Prompt st:gram.de-wa-nai/intro");
    assert_eq!(n2["prompt"]["teaching"]["example_ja"], "せんせいではない。");
    assert_eq!(
        n2["prompt"]["teaching"]["example_target_surface"],
        "ではない"
    );
    assert_eq!(n2["prompt"]["teaching"]["target_surface"], "ではない");

    let gu2 = h
        .call_and_assert_parity(
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
    rev = gu2["session_rev"].as_u64().unwrap();

    // Deal lex `かう`: must select `delayed_2_casual_base` ("いつもかう。") over past/te-form.
    let n3 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
    assert_eq!(n3["prompt"]["prompt"], "Prompt st:lex.kau.buy/intro");
    assert_eq!(n3["prompt"]["teaching"]["example_ja"], "いつもかう。");
    assert_eq!(n3["prompt"]["teaching"]["target_surface"], "買う");
    assert_eq!(n3["prompt"]["teaching"]["example_target_surface"], "買う");
    h.assert_inspection_parity("s1");
}

#[test]
fn morph_teach_decouples_headline_from_example_target_surface_with_parity() {
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "morph-decouple",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            {
                "id": "st:morph.polite-nonpast.godan/intro",
                "target_lp": "lp:morph.polite-nonpast.godan",
                "role": "intro",
                "explanation": "Shift u to i and add ます.",
                "example": "明日行きます。 (あしたいきます) \"I'll go tomorrow.\"",
                "target_surface": "行きます",
                "target_reading": "いきます",
                "target_ruby": [{ "text": "行", "reading": "い" }, { "text": "きます" }],
                "example_ja": "明日行きます。",
                "example_reading": "あしたいきます",
                "example_ruby": [{ "text": "明日", "reading": "あした" }, { "text": "行", "reading": "い" }, { "text": "きます。" }],
                "example_en": "I'll go tomorrow.",
                "self_teach_example": {
                    "example": "飲みます。 (のみます) \"I'll drink it.\"",
                    "target_surface": "飲みます",
                    "target_reading": "のみます",
                    "target_ruby": [{ "text": "飲", "reading": "の" }, { "text": "みます" }],
                    "example_reading": "のみます",
                    "example_en": "I'll drink it."
                },
                "prompt": "Tell a waiter you'll drink water.",
                "support": [],
                "hint": "Will drink.",
                "answer": "飲みます。",
                "answer_ruby": [{ "text": "飲", "reading": "の" }, { "text": "みます。" }],
                "lattice": {
                    "lattice_id": "preview:st:morph.polite-nonpast.godan/intro",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "required", "required": "polite", "required_target_lps": ["lp:morph.polite-nonpast.godan"] },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r0",
                            "accepted_surfaces": ["のみます", "飲みます"],
                            "canonical_display": "のみます",
                            "register": "polite",
                            "probed_lps": ["lp:morph.polite-nonpast.godan"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:morph.polite-nonpast.godan/delayed_1",
                "target_lp": "lp:morph.polite-nonpast.godan",
                "role": "delayed_1",
                "explanation": "Shift u to i and add ます.",
                "example": "飲みます。 (のみます) \"I'll drink it.\"",
                "target_surface": "飲みます",
                "target_reading": "のみます",
                "target_ruby": [{ "text": "飲", "reading": "の" }, { "text": "みます" }],
                "example_ja": "飲みます。",
                "example_reading": "のみます",
                "example_ruby": [{ "text": "飲", "reading": "の" }, { "text": "みます。" }],
                "example_en": "I'll drink it.",
                "self_teach_example": {
                    "example": "明日行きます。 (あしたいきます) \"I'll go tomorrow.\"",
                    "target_surface": "行きます",
                    "target_reading": "いきます",
                    "target_ruby": [{ "text": "行", "reading": "い" }, { "text": "きます" }],
                    "example_reading": "あしたいきます",
                    "example_en": "I'll go tomorrow."
                },
                "prompt": "Say you'll go tomorrow.",
                "support": [],
                "hint": "Will go.",
                "answer": "明日行きます。",
                "answer_ruby": [{ "text": "明日", "reading": "あした" }, { "text": "行", "reading": "い" }, { "text": "きます。" }],
                "lattice": {
                    "lattice_id": "preview:st:morph.polite-nonpast.godan/delayed_1",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "required", "required": "polite", "required_target_lps": ["lp:morph.polite-nonpast.godan"] },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r0",
                            "accepted_surfaces": ["あしたいきます", "明日行きます"],
                            "canonical_display": "あしたいきます",
                            "register": "polite",
                            "probed_lps": ["lp:morph.polite-nonpast.godan"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": []
    }))
    .unwrap();

    let mut h = ParityHarness::with_pack("morph-decouple", 0, 1_700_000_000_000, &pack);
    let n1 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
    let teaching = &n1["prompt"]["teaching"];
    // Headline stays anchored to the quizzed target (`飲みます`), NOT sibling `行きます`!
    assert_eq!(teaching["target_surface"], "飲みます");
    assert_eq!(teaching["target_reading"], "のみます");
    assert_eq!(
        teaching["target_ruby"],
        json!([{ "text": "飲", "reading": "の" }, { "text": "みます" }])
    );
    // Example highlight surface is decoupled to `example_target_surface` (`行きます`) for `#renderExample`.
    assert_eq!(teaching["example_ja"], "明日行きます。");
    assert_eq!(teaching["example_target_surface"], "行きます");

    // Cold resume preserves the exact same decoupled teaching card.
    let res = h
        .call_and_assert_parity(METHOD_SESSION_RESUME, json!({ "session_id": "s1" }))
        .result
        .unwrap();
    assert_eq!(res["active_prompt"]["teaching"], *teaching);
}

fn alt_ruby_pack_bytes() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "alt-ruby-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            {
                "id": "st:lex.mizu.water/delayed_1",
                "target_lp": "lp:lex.mizu.water",
                "role": "intro",
                "explanation": "水 means water.",
                "example": "水を飲む。 (みずをのむ) \"I drink water.\"",
                "target_surface": "水",
                "target_reading": "みず",
                "target_ruby": [{ "text": "水", "reading": "みず" }],
                "prompt": "Casually say you'll drink water.",
                "support": ["飲む (のむ)"],
                "hint": "Use 水.",
                "answer": "水、飲む。",
                "answer_ruby": [
                    { "text": "水", "reading": "みず" },
                    { "text": "、" },
                    { "text": "飲", "reading": "の" },
                    { "text": "む。" }
                ],
                "answer_glosses": [
                    { "surface": "水", "reading": "みず", "gloss": "Water" },
                    { "surface": "、" },
                    { "surface": "飲む", "reading": "のむ", "gloss": "Drink" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "みず": [{ "text": "水", "reading": "みず" }],
                    "みずを": [{ "text": "水", "reading": "みず" }, { "text": "を" }],
                    "のむ": [{ "text": "飲", "reading": "の" }, { "text": "む" }]
                },
                "lattice": {
                    "lattice_id": "preview:st:lex.mizu.water/delayed_1",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "s0_n",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "s0_n_canon",
                                    "accepted_surfaces": ["みず", "水"],
                                    "canonical_display": "みず",
                                    "probed_lps": ["lp:lex.mizu.water"]
                                },
                                {
                                    "id": "s0_n_alt_0",
                                    "accepted_surfaces": ["みずを", "水を"],
                                    "canonical_display": "みずを",
                                    "probed_lps": ["lp:lex.mizu.water"],
                                    "exposed_lps": ["lp:gram.wo.direct-object"]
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
                                    "accepted_surfaces": ["のむ", "飲む"],
                                    "canonical_display": "のむ",
                                    "probed_lps": []
                                }
                            ]
                        }
                    ],
                    "ordering": [{ "before": "s0_n", "after": "s1_pred" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:b39.gram.mo.not-even/delayed_1",
                "target_lp": "lp:gram.mo.not-even",
                "role": "probe",
                "explanation": "も means not even.",
                "example": "水も飲めないんだ。 (みずものめないんだ) \"I can't even drink water.\"",
                "target_surface": "も",
                "prompt": "Say you can't even drink water.",
                "support": [],
                "hint": "Use も.",
                "answer": "水も飲めないんだ。",
                "answer_ruby": [
                    { "text": "水", "reading": "みず" },
                    { "text": "も" },
                    { "text": "飲", "reading": "の" },
                    { "text": "めないんだ。" }
                ],
                "answer_glosses": [
                    { "surface": "水", "reading": "みず", "gloss": "Water" },
                    { "surface": "も", "gloss": "Not even" },
                    { "surface": "飲めない", "reading": "のめない", "gloss": "Can't drink" },
                    { "surface": "んだ", "gloss": "Background explanation" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "みずも": [{ "text": "水", "reading": "みず" }, { "text": "も" }],
                    "のめない": [{ "text": "飲", "reading": "の" }, { "text": "めない" }],
                    "のめないよ": [{ "text": "飲", "reading": "の" }, { "text": "めないよ" }],
                    "んだ": [{ "text": "んだ" }]
                },
                "sentence_alternatives": [
                    {
                        "id": "st:b39.gram.mo.not-even/delayed_1_salt_0",
                        "accepted_surfaces": ["みずものめないよ", "水も飲めないよ"],
                        "slot_readings": ["みずも", "のめないよ"],
                        "canonical_display": "みずものめないよ",
                        "register": "casual",
                        "is_alternate_only": false,
                        "probed_lps": ["lp:gram.mo.not-even"],
                        "exposed_lps": ["lp:disc.yo.informing"]
                    }
                ],
                "lattice": {
                    "lattice_id": "preview:st:b39.gram.mo.not-even/delayed_1",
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
                                "id": "s0_canon",
                                "accepted_surfaces": ["みずも", "水も"],
                                "canonical_display": "みずも",
                                "probed_lps": ["lp:gram.mo.not-even"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_canon",
                                "accepted_surfaces": ["のめない", "飲めない"],
                                "canonical_display": "のめない",
                                "probed_lps": []
                            }]
                        },
                        {
                            "id": "s2",
                            "display_order": 2,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s2_canon",
                                "accepted_surfaces": ["んだ"],
                                "canonical_display": "んだ",
                                "probed_lps": []
                            }]
                        }
                    ],
                    "ordering": [
                        { "before": "s0", "after": "s1" },
                        { "before": "s1", "after": "s2" }
                    ],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:helper.wo.seed/intro",
                "target_lp": "lp:gram.wo.direct-object",
                "role": "intro",
                "explanation": "を marks the direct object.",
                "example": "お茶を飲む。 (おちゃをのむ) \"Drink tea.\"",
                "prompt": "Helper seed.",
                "support": [],
                "hint": "Use を.",
                "answer": "お茶を飲む。",
                "answer_ruby": [
                    { "text": "お茶", "reading": "おちゃ" },
                    { "text": "を" },
                    { "text": "飲", "reading": "の" },
                    { "text": "む。" }
                ],
                "answer_glosses": [
                    { "surface": "お茶", "reading": "おちゃ", "gloss": "Tea" },
                    { "surface": "を", "gloss": "Marking the thing acted on" },
                    { "surface": "飲む", "reading": "のむ", "gloss": "Drink" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "preview:st:helper.wo.seed/intro",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["おちゃをのむ", "お茶を飲む"],
                            "canonical_display": "おちゃをのむ",
                            "probed_lps": ["lp:gram.wo.direct-object"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:helper.yo.seed/intro",
                "target_lp": "lp:disc.yo.informing",
                "role": "intro",
                "explanation": "よ informs the listener.",
                "example": "水だよ。 (みずだよ) \"It's water.\"",
                "prompt": "Helper yo.",
                "support": [],
                "hint": "Use よ.",
                "answer": "水だよ。",
                "answer_ruby": [
                    { "text": "水", "reading": "みず" },
                    { "text": "だよ。" }
                ],
                "answer_glosses": [
                    { "surface": "水", "reading": "みず", "gloss": "Water" },
                    { "surface": "だよ", "gloss": "Copula with よ" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "preview:st:helper.yo.seed/intro",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["みずだよ", "水だよ"],
                            "canonical_display": "みずだよ",
                            "probed_lps": ["lp:disc.yo.informing"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": []
    }))
    .unwrap()
}

#[test]
fn non_canonical_completions_emit_alt_aware_answer_ruby_and_glosses_while_give_up_preserves_canonical() {
    let pack = alt_ruby_pack_bytes();
    let mut h = ParityHarness::with_pack("alt-ruby", 0, 1_700_000_000_000, &pack);

    // 1. Complete `st:lex.mizu.water/delayed_1` with accepted slot variant `水を飲む` (canonical is `水、飲む。`).
    let n1 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
    assert_eq!(n1["prompt"]["prompt"], "Casually say you'll drink water.");
    let mut rev = n1["session_rev"].as_u64().unwrap();

    let a1 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "水を飲む"
            }),
        )
        .result
        .unwrap();
    rev = a1["session_rev"].as_u64().unwrap();
    assert_eq!(a1["completed"], true);
    assert_eq!(a1["completed_sentence"], "水を、飲む。");
    assert_eq!(ruby_text(&a1["answer_ruby"]), "水を、飲む。");
    assert_eq!(gloss_text(&a1["answer_glosses"]), "水を、飲む。");
    assert_eq!(a1["answer_glosses"][0]["gloss"], "Water");
    assert_eq!(a1["answer_glosses"][1]["surface"], "を");
    assert_eq!(a1["answer_glosses"][1]["gloss"], "Marking the thing acted on");
    assert_eq!(a1["answer_glosses"][2]["surface"], "、");
    assert_eq!(a1["answer_glosses"][3]["surface"], "飲む");
    assert_eq!(a1["answer_glosses"][3]["gloss"], "Drink");

    // 2. Next item `st:b39.gram.mo.not-even/delayed_1`: complete via `sentence_alternative` `水も飲めないよ`.
    let n2 = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
    rev = n2["session_rev"].as_u64().unwrap();
    assert_eq!(n2["prompt"]["prompt"], "Say you can't even drink water.");

    let a2 = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "水も飲めないよ"
            }),
        )
        .result
        .unwrap();
    assert_eq!(a2["completed"], true);
    assert_eq!(ruby_text(&a2["answer_ruby"]), "水も飲めないよ。");
    assert_eq!(gloss_text(&a2["answer_glosses"]), "水も飲めないよ。");
    assert_eq!(a2["answer_glosses"][0]["gloss"], "Water");
    assert_eq!(a2["answer_glosses"][1]["gloss"], "Not even");
    assert_eq!(a2["answer_glosses"][2]["gloss"], "Can't drink");
    assert_eq!(a2["answer_glosses"][3]["surface"], "よ");
    // Exact gloss may come from `surface_gloss_map` or `lp_gloss_map`; if present it must be non-empty.
    if let Some(g) = a2["answer_glosses"][3]["gloss"].as_str() {
        assert!(!g.is_empty());
    }

    // 3. Give-up on a fresh profile preserves canonical `answer_ruby` ("水、飲む。") verbatim!
    let mut h_gu = ParityHarness::with_pack("alt-ruby-gu", 0, 1_700_000_000_000, &pack);
    let ng = h_gu
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sg" }),
        )
        .result
        .unwrap();
    let grev = ng["session_rev"].as_u64().unwrap();
    let gu = h_gu
        .call_and_assert_parity(
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": grev, "session_id": "sg" }),
        )
        .result
        .unwrap();
    assert_eq!(ruby_text(&gu["answer_ruby"]), "水、飲む。");
    assert_eq!(gloss_text(&gu["answer_glosses"]), "水、飲む。");

    // 4. Placement: failed multi-step alt (`!accepted_done`) preserves canonical `answer_ruby` (`水も飲めないんだ。`).
    let mut h_pl = ParityHarness::with_pack("alt-ruby-pl", 0, 1_700_000_000_000, &pack);
    let ps = h_pl
        .call_and_assert_parity(
            METHOD_PLACEMENT_START,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sp" }),
        )
        .result
        .unwrap();
    let mut prev = ps["session_rev"].as_u64().unwrap();
    if ps["prompt"]["prompt"] == "Casually say you'll drink water." {
        // Two-step non-one-shot fill on placement -> `!accepted_done` -> preserves canonical ruby!
        let p1 = h_pl
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": prev, "session_id": "sp", "input": "水を" }),
            )
            .result
            .unwrap();
        prev = p1["session_rev"].as_u64().unwrap();
        let p2 = h_pl
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": prev, "session_id": "sp", "input": "飲む" }),
            )
            .result
            .unwrap();
        assert_eq!(p2["accepted"], false);
        assert_eq!(p2["feedback_code"], "ATTEMPT_NOT_ONE_SHOT");
        assert_eq!(ruby_text(&p2["answer_ruby"]), "水、飲む。");
    } else if ps["prompt"]["prompt"] == "Say you can't even drink water." {
        let p1 = h_pl
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": prev, "session_id": "sp", "input": "水も飲めない" }),
            )
            .result
            .unwrap();
        prev = p1["session_rev"].as_u64().unwrap();
        let p2 = h_pl
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": prev, "session_id": "sp", "input": "水も飲めないよ" }),
            )
            .result
            .unwrap();
        assert_eq!(p2["accepted"], false);
        assert_eq!(p2["feedback_code"], "ATTEMPT_NOT_ONE_SHOT");
        assert_eq!(ruby_text(&p2["answer_ruby"]), "水も飲めないんだ。");
    }
    h.assert_inspection_parity("s1");
}

#[test]
fn vocab_and_gloss_cues_with_ellipses_and_2kana_hints_and_hints_available_parity() {
    // Verifies runtime preservation of complete ellipsis/period cues (`あんな`, `並み`),
    // progressive hints for 2-kana differing-length words (`きく`), and explicit `hints_available: 0`
    // when a 1-kana differing-length word (`や` / `やさん`) intentionally has 0 cues.
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "vocab-cues-d41",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            {
                "id": "st:b26.gram.nami.on-the-level/intro",
                "target_lp": "lp:gram.nami.on-the-level",
                "role": "intro",
                "explanation": "並み means on the level of.",
                "example": "真夏並みの暑さだ。 (まなつなみのあつさだ) \"It's as hot as midsummer.\"",
                "target_surface": "並み",
                "prompt": "Say it's as hot as midsummer.",
                "support": [],
                "hint": "Use 並み.",
                "answer": "真夏並みだ。",
                "answer_ruby": [
                    { "text": "真夏", "reading": "まなつ" },
                    { "text": "並", "reading": "な" },
                    { "text": "みだ。" }
                ],
                "answer_glosses": [
                    { "surface": "真夏", "reading": "まなつ", "gloss": "Midsummer" },
                    { "surface": "並み", "reading": "なみ", "gloss": "\"On the level of\" or \"as ... as usual\"" },
                    { "surface": "だ", "gloss": "Plain copula" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "preview:st:b26.gram.nami.on-the-level/intro",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["まなつなみだ", "真夏並みだ"],
                            "canonical_display": "まなつなみだ",
                            "probed_lps": ["lp:gram.nami.on-the-level"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": [
            {
                "vocab_item_id": "vocab:lex.anna.that-kind-of",
                "lp_id": "lp:lex.anna.that-kind-of",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "\"A ... like that\", before a noun",
                "accepted_surfaces": ["あんな"],
                "canonical_display": "あんな",
                "canonical_reading": "あんな",
                "accepted_readings": ["あんな"],
                "hint_cues": []
            },
            {
                "vocab_item_id": "vocab:lex.kiku.listen",
                "lp_id": "lp:lex.kiku.listen",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "To give your attention to a sound or a voice",
                "accepted_surfaces": ["聞く", "きく", "きき", "きいて"],
                "canonical_display": "聞く",
                "canonical_reading": "きく",
                "accepted_readings": ["きいて", "きき", "きく"],
                "hint_cues": []
            },
            {
                "vocab_item_id": "vocab:lex.ya.shop-suffix",
                "lp_id": "lp:lex.ya.shop-suffix",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "A shop, or the person who runs it",
                "accepted_surfaces": ["屋", "や", "やさん"],
                "canonical_display": "屋",
                "canonical_reading": "や",
                "accepted_readings": ["や", "やさん"],
                "hint_cues": []
            }
        ]
    }))
    .unwrap();

    let mut h = ParityHarness::with_pack("vocab-cues", 0, 1_700_000_000_000, &pack);

    // Confirm `並み` sentence preserves untruncated `"\"On the level of\" or \"as ... as usual\""` gloss.
    let s_next = h
        .call_and_assert_parity(
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "ss" }),
        )
        .result
        .unwrap();
    let s_rev = s_next["session_rev"].as_u64().unwrap();
    let s_done = h
        .call_and_assert_parity(
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": s_rev,
                "session_id": "ss",
                "input": "真夏並みだ"
            }),
        )
        .result
        .unwrap();
    assert_eq!(
        s_done["answer_glosses"][1]["gloss"],
        "\"On the level of\" or \"as ... as usual\""
    );

    // Standalone vocab session: check `あんな` prompt, `きく` 2-kana hint progression, and `や` `hints_available: 0`.
    let mode = h
        .call_and_assert_parity(
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "sv",
                "activity_mode": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
    let mut vrev = mode["session_rev"].as_u64().unwrap();
    let pre = h
        .call_and_assert_parity(
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vrev,
                "session_id": "sv",
                "count": 3
            }),
        )
        .result
        .unwrap();
    vrev = pre["session_rev"].as_u64().unwrap();
    let cards = pre["cards"].as_array().unwrap();
    let kiku_card = cards
        .iter()
        .find(|c| c["prompt_id"] == "vocab:lex.kiku.listen")
        .unwrap();
    assert_eq!(kiku_card["hints"], json!(["Starts with き___."]));
    let ya_card = cards
        .iter()
        .find(|c| c["prompt_id"] == "vocab:lex.ya.shop-suffix")
        .unwrap();
    assert_eq!(ya_card["hints"], json!([]));

    let mut seen_anna = false;
    let mut seen_kiku = false;
    let mut seen_ya = false;

    for _ in 0..3 {
        let vn = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": vrev, "session_id": "sv" }),
            )
            .result
            .unwrap();
        vrev = vn["session_rev"].as_u64().unwrap();
        let cue = vn["prompt"]["cue_code"].as_str().unwrap().to_owned();
        if cue == "\"A ... like that\", before a noun" {
            seen_anna = true;
            assert_eq!(vn["prompt"]["hints_available"], 1);
            assert_eq!(vn["prompt"]["hints_exhausted"], false);
            let done = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": vrev, "session_id": "sv", "input": "あんな" }),
                )
                .result
                .unwrap();
            vrev = done["session_rev"].as_u64().unwrap();
        } else if cue == "To give your attention to a sound or a voice" {
            seen_kiku = true;
            assert_eq!(vn["prompt"]["hints_used"], 0);
            assert_eq!(vn["prompt"]["hints_available"], 1);
            assert_eq!(vn["prompt"]["hints_exhausted"], false);
            let vh = h
                .call_and_assert_parity(
                    METHOD_SESSION_HINT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": vrev, "session_id": "sv" }),
                )
                .result
                .unwrap();
            vrev = vh["session_rev"].as_u64().unwrap();
            assert_eq!(vh["hint_applied"], true);
            assert_eq!(vh["cue_code"], "Starts with き___.");
            assert_eq!(vh["hints_available"], 1);
            assert_eq!(vh["hints_exhausted"], true);
            let done = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": vrev, "session_id": "sv", "input": "きく" }),
                )
                .result
                .unwrap();
            vrev = done["session_rev"].as_u64().unwrap();
        } else if cue == "A shop, or the person who runs it" {
            seen_ya = true;
            assert_eq!(vn["prompt"]["hints_used"], 0);
            assert_eq!(vn["prompt"]["hints_available"], 0);
            assert_eq!(vn["prompt"]["hints_exhausted"], true);
            let done = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": vrev, "session_id": "sv", "input": "や" }),
                )
                .result
                .unwrap();
            vrev = done["session_rev"].as_u64().unwrap();
        }
    }
    assert!(seen_anna && seen_kiku && seen_ya);
    h.assert_inspection_parity("sv");
}

#[test]
fn b1_b2_b3_b4_b6_particle_gloss_disambiguation_splitting_and_completed_sentence() {
    let pack_doc = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "test-b1-b6",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "Teach",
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
            // Seed destination に and noun-link の FIRST so ambiguous-surface fallback would be wrong!
            {
                "id": "st:gram.ni.destination/intro",
                "target_lp": "lp:gram.ni.destination",
                "role": "intro",
                "explanation": "に marks destination.",
                "example": "駅に行く。 (えきにいく) \"Go to the station.\"",
                "prompt": "Go to the station.",
                "support": [],
                "hint": "駅に行く",
                "answer": "駅に行く。",
                "answer_ruby": [
                    { "text": "駅", "reading": "えき" },
                    { "text": "に" },
                    { "text": "行", "reading": "い" },
                    { "text": "く。" }
                ],
                "answer_glosses": [
                    { "surface": "駅", "reading": "えき", "gloss": "Where trains stop" },
                    { "surface": "に", "gloss": "Where you end up" },
                    { "surface": "行く", "reading": "いく", "gloss": "Go" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "えきに": [{ "text": "駅", "reading": "えき" }, { "text": "に" }],
                    "いく": [{ "text": "行", "reading": "い" }, { "text": "く" }]
                },
                "lattice": {
                    "lattice_id": "lat:dest",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["えきに", "駅に"],
                                "canonical_display": "えきに",
                                "probed_lps": ["lp:gram.ni.destination"],
                                "exposed_lps": ["lp:lex.eki.station"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_c",
                                "accepted_surfaces": ["いく", "行く"],
                                "canonical_display": "いく",
                                "probed_lps": ["lp:lex.iku.go"]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            // Seed noun-link の, subject が, time に, question の, water を, person 人
            {
                "id": "st:seed.lps/intro",
                "target_lp": "lp:gram.no.noun-link",
                "role": "intro",
                "explanation": "Noun link.",
                "example": "駅のそば。 (えきのそば) \"Near the station.\"",
                "prompt": "Near the station.",
                "support": [],
                "hint": "駅のそば",
                "answer": "駅のそば。",
                "answer_ruby": [
                    { "text": "駅", "reading": "えき" },
                    { "text": "のそば。" }
                ],
                "answer_glosses": [
                    { "surface": "駅", "reading": "えき", "gloss": "Where trains stop" },
                    { "surface": "の", "gloss": "Tying two nouns so the first narrows down the second" },
                    { "surface": "そば", "gloss": "Beside, or close by" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "lat:seed_no",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["えきの", "駅の"],
                                "canonical_display": "えきの",
                                "probed_lps": ["lp:gram.no.noun-link"],
                                "exposed_lps": ["lp:lex.eki.station"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_c",
                                "accepted_surfaces": ["そば"],
                                "canonical_display": "そば",
                                "probed_lps": ["lp:lex.soba.nearby"]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.ni_time/intro",
                "target_lp": "lp:gram.ni.time",
                "role": "intro",
                "explanation": "Time に.",
                "example": "日曜日に来る。 (にちようびにくる) \"Come on Sunday.\"",
                "prompt": "Come on Sunday.",
                "support": [],
                "hint": "日曜日に来る",
                "answer": "日曜日に来る。",
                "answer_ruby": [
                    { "text": "日曜日", "reading": "にちようび" },
                    { "text": "に" },
                    { "text": "来", "reading": "く" },
                    { "text": "る。" }
                ],
                "answer_glosses": [
                    { "surface": "日曜日", "reading": "にちようび", "gloss": "Sunday" },
                    { "surface": "に", "gloss": "The point in time when something happens" },
                    { "surface": "来る", "reading": "くる", "gloss": "Come" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "lat:ni_time",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["にちようびに", "日曜日に"],
                                "canonical_display": "にちようびに",
                                "probed_lps": ["lp:gram.ni.time"],
                                "exposed_lps": ["lp:lex.nichiyoubi.sunday"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_c",
                                "accepted_surfaces": ["くる", "来る"],
                                "canonical_display": "くる",
                                "probed_lps": ["lp:lex.kuru.come"]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.ga_wo_noq/intro",
                "target_lp": "lp:gram.no.question",
                "role": "intro",
                "explanation": "Question の.",
                "example": "行くの？ (いくの) \"Are you going?\"",
                "prompt": "Are you going?",
                "support": [],
                "hint": "行くの",
                "answer": "行くの？",
                "answer_ruby": [
                    { "text": "行", "reading": "い" },
                    { "text": "くの？" }
                ],
                "answer_glosses": [
                    { "surface": "行く", "reading": "いく", "gloss": "Go" },
                    { "surface": "の", "gloss": "Asking or explaining in casual speech" },
                    { "surface": "？" }
                ],
                "lattice": {
                    "lattice_id": "lat:no_q",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "？",
                    "slots": [
                        {
                            "id": "s0",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s0_c",
                                "accepted_surfaces": ["いくの", "行くの"],
                                "canonical_display": "いくの",
                                "probed_lps": ["lp:gram.no.question"],
                                "exposed_lps": ["lp:lex.iku.go"]
                            }]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            // B1: `行ったよ` -> `よ` must NOT get `lp:exc.iku.plain-past`'s gloss "Go"!
            {
                "id": "st:exc.iku.plain-past/intro",
                "target_lp": "lp:exc.iku.plain-past",
                "role": "probe",
                "explanation": "行った is past of 行く.",
                "example": "行った。 (いった) \"Went.\"",
                "prompt": "Say you went.",
                "support": [],
                "hint": "行った",
                "answer": "行った。",
                "answer_ruby": [
                    { "text": "行", "reading": "い" },
                    { "text": "った。" }
                ],
                "answer_glosses": [
                    { "surface": "行った", "reading": "いった", "gloss": "Go" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "いった": [{ "text": "行", "reading": "い" }, { "text": "った" }],
                    "いったよ": [{ "text": "行", "reading": "い" }, { "text": "ったよ" }]
                },
                "lattice": {
                    "lattice_id": "lat:ittayo",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["いった", "行った"],
                                "canonical_display": "いった",
                                "probed_lps": ["lp:exc.iku.plain-past"]
                            },
                            {
                                "id": "s0_yo",
                                "accepted_surfaces": ["いったよ", "行ったよ"],
                                "canonical_display": "いったよ",
                                "probed_lps": ["lp:exc.iku.plain-past"]
                            }
                        ]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            // B1 + B2: `男の人が駅で歌っている。` -> `の` must NOT get `lp:gram.te-iru.progressive`; `人が` splits!
            {
                "id": "st:vw4.lex.otoko.man/intro",
                "target_lp": "lp:lex.otoko.man",
                "role": "probe",
                "explanation": "男 means man.",
                "example": "男が駅で歌っている。 (おとこがえきでうたっている) \"A man is singing at the station.\"",
                "prompt": "A man is singing at the station.",
                "support": [],
                "hint": "男が",
                "answer": "男が駅で歌っている。",
                "answer_ruby": [
                    { "text": "男", "reading": "おとこ" },
                    { "text": "が" },
                    { "text": "駅", "reading": "えき" },
                    { "text": "で" },
                    { "text": "歌", "reading": "うた" },
                    { "text": "っている。" }
                ],
                "answer_glosses": [
                    { "surface": "男", "reading": "おとこ", "gloss": "A male person" },
                    { "surface": "が", "gloss": "Picking out who or what" },
                    { "surface": "駅", "reading": "えき", "gloss": "Where trains stop" },
                    { "surface": "で", "gloss": "Where something happens" },
                    { "surface": "歌って", "reading": "うたって", "gloss": "Sing" },
                    { "surface": "いる", "gloss": "In the middle of doing something" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "おとこが": [{ "text": "男", "reading": "おとこ" }, { "text": "が" }],
                    "おとこの": [{ "text": "男", "reading": "おとこ" }, { "text": "の" }],
                    "ひとが": [{ "text": "人", "reading": "ひと" }, { "text": "が" }],
                    "えきで": [{ "text": "駅", "reading": "えき" }, { "text": "で" }],
                    "うたって": [{ "text": "歌", "reading": "うた" }, { "text": "って" }],
                    "いる": [{ "text": "いる" }]
                },
                "sentence_alternatives": [{
                    "id": "alt_otoko_no_hito",
                    "accepted_surfaces": ["おとこのひとがえきでうたっている", "男の人が駅で歌っている"],
                    "slot_readings": ["おとこの", "ひとが", "えきで", "うたって", "いる"],
                    "canonical_display": "おとこのひとがえきでうたっている",
                    "is_alternate_only": false,
                    "probed_lps": ["lp:lex.otoko.man"],
                    "exposed_lps": [
                        "lp:gram.no.noun-link",
                        "lp:lex.hito.person",
                        "lp:gram.ga.subject",
                        "lp:lex.eki.station",
                        "lp:gram.de.action-place",
                        "lp:lex.utau.sing",
                        "lp:gram.te-iru.progressive"
                    ]
                }],
                "lattice": {
                    "lattice_id": "lat:otoko",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["おとこが", "男が"],
                                "canonical_display": "おとこが",
                                "probed_lps": ["lp:lex.otoko.man"],
                                "exposed_lps": ["lp:gram.ga.subject"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_c",
                                "accepted_surfaces": ["えきで", "駅で"],
                                "canonical_display": "えきで",
                                "probed_lps": [],
                                "exposed_lps": ["lp:lex.eki.station", "lp:gram.de.action-place"]
                            }]
                        },
                        {
                            "id": "s2",
                            "display_order": 2,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s2_c",
                                "accepted_surfaces": ["うたって", "歌って"],
                                "canonical_display": "うたって",
                                "probed_lps": [],
                                "exposed_lps": ["lp:lex.utau.sing"]
                            }]
                        },
                        {
                            "id": "s3",
                            "display_order": 3,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s3_c",
                                "accepted_surfaces": ["いる"],
                                "canonical_display": "いる",
                                "probed_lps": [],
                                "exposed_lps": ["lp:gram.te-iru.progressive"]
                            }]
                        }
                    ],
                    "ordering": [
                        { "before": "s0", "after": "s1" },
                        { "before": "s1", "after": "s2" },
                        { "before": "s2", "after": "s3" }
                    ],
                    "lp_bindings": []
                }
            },
            // B3: `お水を` in `st:lex.mizu.water/probe` splits into `お水` + `を` instead of merged `お水を` = "Water"!
            {
                "id": "st:lex.mizu.water/probe",
                "target_lp": "lp:lex.mizu.water",
                "role": "probe",
                "explanation": "水 means water.",
                "example": "水、ください。 (みず、ください) \"Water, please.\"",
                "prompt": "Water, please.",
                "support": [],
                "hint": "水",
                "answer": "水、ください。",
                "answer_ruby": [
                    { "text": "水", "reading": "みず" },
                    { "text": "、ください。" }
                ],
                "answer_glosses": [
                    { "surface": "水", "reading": "みず", "gloss": "Water" },
                    { "surface": "、" },
                    { "surface": "ください", "gloss": "Asking for a thing" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "みず": [{ "text": "水", "reading": "みず" }],
                    "おみずを": [{ "text": "お" }, { "text": "水", "reading": "みず" }, { "text": "を" }],
                    "ください": [{ "text": "ください" }]
                },
                "lattice": {
                    "lattice_id": "lat:mizu",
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
                                    "id": "s0_c",
                                    "accepted_surfaces": ["みず", "水"],
                                    "canonical_display": "みず",
                                    "probed_lps": ["lp:lex.mizu.water"]
                                },
                                {
                                    "id": "s0_omizuwo",
                                    "accepted_surfaces": ["おみずを", "お水を"],
                                    "canonical_display": "おみずを",
                                    "probed_lps": ["lp:lex.mizu.water"]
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
                                "id": "s1_c",
                                "accepted_surfaces": ["ください"],
                                "canonical_display": "ください",
                                "probed_lps": []
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            // B4: `日曜日に` in a variant uses `lp:gram.ni.time`, NOT `surface_gloss_map["に"]` ("Where you end up")!
            {
                "id": "st:b4.test/probe",
                "target_lp": "lp:gram.ni.time",
                "role": "probe",
                "explanation": "Time marker.",
                "example": "今日は休みです。 (きょうはやすみです) \"Today is off.\"",
                "prompt": "Say you work on Sunday (or today).",
                "support": [],
                "hint": "今日",
                "answer": "今日は仕事。",
                "answer_ruby": [
                    { "text": "今日", "reading": "きょう" },
                    { "text": "は" },
                    { "text": "仕事", "reading": "しごと" },
                    { "text": "。" }
                ],
                "answer_glosses": [
                    { "surface": "今日", "reading": "きょう", "gloss": "Today" },
                    { "surface": "は", "gloss": "Topic" },
                    { "surface": "仕事", "reading": "しごと", "gloss": "Work" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "きょうは": [{ "text": "今日", "reading": "きょう" }, { "text": "は" }],
                    "にちようびに": [{ "text": "日曜日", "reading": "にちようび" }, { "text": "に" }],
                    "しごと": [{ "text": "仕事", "reading": "しごと" }]
                },
                "lattice": {
                    "lattice_id": "lat:b4_time",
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
                                    "id": "s0_c",
                                    "accepted_surfaces": ["きょうは", "今日は"],
                                    "canonical_display": "きょうは",
                                    "probed_lps": []
                                },
                                {
                                    "id": "s0_sun",
                                    "accepted_surfaces": ["にちようびに", "日曜日に"],
                                    "canonical_display": "にちようびに",
                                    "probed_lps": ["lp:gram.ni.time"],
                                    "exposed_lps": ["lp:lex.nichiyoubi.sunday"]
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
                                "id": "s1_c",
                                "accepted_surfaces": ["しごと", "仕事"],
                                "canonical_display": "しごと",
                                "probed_lps": []
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            // B6: `ながくなかった。` + `いくの？かえるの？` (no stray space, preserves middle `？`)
            {
                "id": "st:b1.morph.i-adj.past-negative/delayed_1",
                "target_lp": "lp:morph.i-adj.past-negative",
                "role": "probe",
                "explanation": "Past negative.",
                "example": "長くなかった。 (ながくなかった) \"Was not long.\"",
                "prompt": "Say it was not long.",
                "support": [],
                "hint": "長くなかった",
                "answer": "長くなかった。",
                "answer_ruby": [
                    { "text": "長", "reading": "なが" },
                    { "text": "くなかった。" }
                ],
                "answer_glosses": [
                    { "surface": "長", "reading": "なが", "gloss": "Long" },
                    { "surface": "くなかった", "gloss": "Past negative" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "なが": [{ "text": "長", "reading": "なが" }],
                    "くなかった": [{ "text": "くなかった" }]
                },
                "lattice": {
                    "lattice_id": "lat:nagaku",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["なが", "長"],
                                "canonical_display": "なが",
                                "probed_lps": []
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_c",
                                "accepted_surfaces": ["くなかった"],
                                "canonical_display": "くなかった",
                                "probed_lps": ["lp:morph.i-adj.past-negative"]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:lex.kaeru.go-home/probe",
                "target_lp": "lp:lex.kaeru.go-home",
                "role": "probe",
                "explanation": "Go or go home.",
                "example": "行く？帰る？ (いくかえる) \"Going? Going home?\"",
                "prompt": "Going or going home?",
                "support": [],
                "hint": "行く？帰る？",
                "answer": "行く？帰る？",
                "answer_ruby": [
                    { "text": "行", "reading": "い" },
                    { "text": "く？" },
                    { "text": "帰", "reading": "かえ" },
                    { "text": "る？" }
                ],
                "answer_glosses": [
                    { "surface": "行く", "reading": "いく", "gloss": "Go" },
                    { "surface": "？" },
                    { "surface": "帰る", "reading": "かえる", "gloss": "Go home" },
                    { "surface": "？" }
                ],
                "slot_ruby": {
                    "いく": [{ "text": "行", "reading": "い" }, { "text": "く" }],
                    "かえる": [{ "text": "帰", "reading": "かえ" }, { "text": "る" }],
                    "いくの": [{ "text": "行", "reading": "い" }, { "text": "くの" }],
                    "かえるの": [{ "text": "帰", "reading": "かえ" }, { "text": "るの" }],
                    "いくのかえるの": [
                        { "text": "行", "reading": "い" },
                        { "text": "くの" },
                        { "text": "帰", "reading": "かえ" },
                        { "text": "るの" }
                    ]
                },
                "sentence_alternatives": [{
                    "id": "alt_ikunokaeruno",
                    "accepted_surfaces": ["いくのかえるの", "行くの帰るの"],
                    "slot_readings": ["いくの", "かえるの"],
                    "canonical_display": "いくのかえるの",
                    "is_alternate_only": false,
                    "probed_lps": ["lp:lex.kaeru.go-home"],
                    "exposed_lps": ["lp:lex.iku.go", "lp:gram.no.question"]
                }],
                "lattice": {
                    "lattice_id": "lat:kaeru",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "？",
                    "slots": [
                        {
                            "id": "s0",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s0_c",
                                "accepted_surfaces": ["いく", "行く"],
                                "canonical_display": "いく",
                                "probed_lps": []
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [{
                                "id": "s1_c",
                                "accepted_surfaces": ["かえる", "帰る"],
                                "canonical_display": "かえる",
                                "probed_lps": ["lp:lex.kaeru.go-home"]
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": [
            {
                "vocab_item_id": "vocab:lex.hito.person",
                "lp_id": "lp:lex.hito.person",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "A human being, or somebody",
                "accepted_surfaces": ["ひと", "人"],
                "canonical_display": "人",
                "canonical_reading": "ひと",
                "accepted_readings": ["ひと"],
                "hint_cues": [],
                "confusables": [],
                "is_holdout": false,
                "is_root": false
            }
        ]
    });

    let submit = |target_id: &str, input: &str| -> Value {
        let mut doc = pack_doc.clone();
        let items_arr = doc["items"].as_array_mut().unwrap();
        let target_lp = items_arr
            .iter()
            .find(|it| it["id"] == target_id)
            .unwrap()["target_lp"]
            .as_str()
            .unwrap()
            .to_owned();
        for it in items_arr.iter_mut() {
            if it["id"] != target_id {
                it.as_object_mut()
                    .unwrap()
                    .insert("prereq_lps".to_owned(), json!([target_lp]));
            }
        }
        let pack = serde_json::to_vec(&doc).unwrap();
        let mut h = ParityHarness::with_pack("b1b6", 0, 1_700_000_000_000, &pack);
        let n = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
            )
            .result
            .unwrap();
        let rev = n["session_rev"].as_u64().unwrap();
        let res = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": input
                }),
            )
            .result
            .unwrap();
        assert_eq!(res["completed"], true, "{target_id} with {input}: {res:?}");
        res
    };

    // B1: `行ったよ` -> `よ` must have null gloss (never "Go").
    let res_ittayo = submit("st:exc.iku.plain-past/intro", "行ったよ");
    assert_eq!(res_ittayo["completed_sentence"], "行ったよ。");
    let gloss_ittayo = res_ittayo["answer_glosses"].as_array().unwrap();
    assert_eq!(gloss_ittayo[0]["surface"], "行った");
    assert_eq!(gloss_ittayo[0]["gloss"], "Go");
    assert_eq!(gloss_ittayo[1]["surface"], "よ");
    assert!(gloss_ittayo[1].get("gloss").is_none(), "よ must not borrow Go gloss: {gloss_ittayo:?}");

    // B1 + B2: `男の人が駅で歌っている。` -> `の` is noun-linking, `人が` splits into `人` + `が`.
    let res_otoko = submit("st:vw4.lex.otoko.man/intro", "男の人が駅で歌っている");
    assert_eq!(res_otoko["completed_sentence"], "男の人が駅で歌っている。");
    let gloss_otoko = res_otoko["answer_glosses"].as_array().unwrap();
    assert_eq!(gloss_otoko[0]["surface"], "男");
    assert_eq!(gloss_otoko[1]["surface"], "の");
    assert_eq!(
        gloss_otoko[1]["gloss"],
        "Tying two nouns so the first narrows down the second"
    );
    assert_eq!(gloss_otoko[2]["surface"], "人");
    assert_eq!(gloss_otoko[2]["gloss"], "A human being, or somebody");
    assert_eq!(gloss_otoko[3]["surface"], "が");
    assert_eq!(gloss_otoko[3]["gloss"], "Picking out who or what");

    // B3: `お水を` splits into `お水` ("Water") + `を` (not merged `お水を` = "Water"),
    // and retains canonical inter-slot punctuation `、` in `answer_glosses`.
    let res_mizu = submit("st:lex.mizu.water/probe", "お水をください");
    assert_eq!(res_mizu["completed_sentence"], "お水を、ください。");
    let gloss_mizu = res_mizu["answer_glosses"].as_array().unwrap();
    assert_eq!(gloss_mizu[0]["surface"], "お水");
    assert_eq!(gloss_mizu[0]["gloss"], "Water");
    assert_eq!(gloss_mizu[1]["surface"], "を");
    assert_eq!(gloss_mizu[2]["surface"], "、");
    assert_eq!(gloss_mizu[3]["surface"], "ください");
    assert_eq!(gloss_mizu[4]["surface"], "。");

    // B4: `日曜日に` uses time gloss from `lp:gram.ni.time`, NOT "Where you end up".
    let res_nichiyoubi = submit("st:b4.test/probe", "日曜日に仕事");
    let gloss_nichiyoubi = res_nichiyoubi["answer_glosses"].as_array().unwrap();
    assert_eq!(gloss_nichiyoubi[0]["surface"], "日曜日");
    assert_eq!(gloss_nichiyoubi[1]["surface"], "に");
    assert_eq!(
        gloss_nichiyoubi[1]["gloss"],
        "The point in time when something happens"
    );

    // B6: `ながくなかった。` has no stray space; `いくの？かえるの？` keeps middle `？` and uses question `の`.
    let res_nagaku = submit("st:b1.morph.i-adj.past-negative/delayed_1", "長くなかった");
    assert_eq!(res_nagaku["completed_sentence"], "長くなかった。");

    let res_kaeru = submit("st:lex.kaeru.go-home/probe", "行くの帰るの");
    assert_eq!(res_kaeru["completed_sentence"], "行くの？帰るの？");
    let gloss_kaeru = res_kaeru["answer_glosses"].as_array().unwrap();
    assert_eq!(gloss_kaeru[0]["surface"], "行く");
    assert_eq!(gloss_kaeru[1]["surface"], "の");
    assert_eq!(
        gloss_kaeru[1]["gloss"],
        "Asking or explaining in casual speech"
    );
    assert_eq!(gloss_kaeru[2]["surface"], "？");
    assert_eq!(gloss_kaeru[3]["surface"], "帰る");
    assert_eq!(gloss_kaeru[4]["surface"], "の");
    assert_eq!(
        gloss_kaeru[4]["gloss"],
        "Asking or explaining in casual speech"
    );
    assert_eq!(gloss_kaeru[5]["surface"], "？");
}

#[test]
fn b9_alt_gloss_alignment_suffix_reading_existence_and_morph_fallback() {
    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "edition_id": "v1.1.0",
        "rubric_eligible": true,
        "author": "test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            {
                "id": "st:seed.glosses/intro",
                "target_lp": "lp:lex.iru.exist-animate",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Seed.",
                "support": [],
                "hint": "h",
                "answer": "猫がいます。仕事中だ。書いた。",
                "answer_ruby": [
                    { "text": "猫", "reading": "ねこ" },
                    { "text": "がいます。" },
                    { "text": "仕事中", "reading": "しごとちゅう" },
                    { "text": "だ。" },
                    { "text": "書", "reading": "か" },
                    { "text": "いた。" }
                ],
                "answer_glosses": [
                    { "surface": "猫", "reading": "ねこ", "gloss": "Cat" },
                    { "surface": "が", "gloss": "Subject" },
                    { "surface": "います", "gloss": "Existence (animate)" },
                    { "surface": "。" },
                    { "surface": "仕事", "reading": "しごと", "gloss": "Work" },
                    { "surface": "中", "reading": "ちゅう", "gloss": "An activity going on right now" },
                    { "surface": "だ", "gloss": "Plain copula" },
                    { "surface": "。" },
                    { "surface": "書いた", "reading": "かいた", "gloss": "Write", "form_glosses": ["る simply comes off"] },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "l_seed",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["ねこがいますしごとちゅうだかいた", "猫がいます仕事中だ書いた"],
                                "canonical_display": "ねこがいますしごとちゅうだかいた",
                                "probed_lps": ["lp:lex.iru.exist-animate"]
                            }]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.ni.static/intro",
                "target_lp": "lp:gram.ni.static-existence",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Seed ni.",
                "support": [],
                "hint": "h",
                "answer": "猫にいる。",
                "answer_ruby": [
                    { "text": "猫", "reading": "ねこ" },
                    { "text": "にいる。" }
                ],
                "answer_glosses": [
                    { "surface": "猫", "reading": "ねこ", "gloss": "Cat" },
                    { "surface": "に", "gloss": "Where something is" },
                    { "surface": "いる", "gloss": "Being somewhere (animate)" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "l_ni",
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
                                    "id": "s0_c",
                                    "accepted_surfaces": ["ねこ", "猫"],
                                    "canonical_display": "ねこ",
                                    "probed_lps": []
                                }
                            ]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "s1_c",
                                    "accepted_surfaces": ["にいる"],
                                    "canonical_display": "にいる",
                                    "probed_lps": ["lp:gram.ni.static-existence", "lp:lex.iru.exist-animate"]
                                }
                            ]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:lex.daidokoro.kitchen/intro",
                "target_lp": "lp:lex.daidokoro.kitchen",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Kitchen.",
                "support": [],
                "hint": "h",
                "answer": "台所。",
                "answer_ruby": [
                    { "text": "台所", "reading": "だいどころ" },
                    { "text": "。" }
                ],
                "answer_glosses": [
                    { "surface": "台所", "reading": "だいどころ", "gloss": "Kitchen" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "だいどころ": [{ "text": "台所", "reading": "だいどころ" }],
                    "だいどころに": [
                        { "text": "台所", "reading": "だいどころ" },
                        { "text": "に" }
                    ],
                    "いる": [{ "text": "いる" }]
                },
                "sentence_alternatives": [
                    {
                        "id": "alt_kitchen_iru",
                        "accepted_surfaces": ["だいどころにいる", "台所にいる"],
                        "slot_readings": ["だいどころに", "いる"],
                        "canonical_display": "だいどころにいる",
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.daidokoro.kitchen"],
                        "exposed_lps": []
                    }
                ],
                "lattice": {
                    "lattice_id": "l_kitchen",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["だいどころ", "台所"],
                                "canonical_display": "だいどころ",
                                "probed_lps": ["lp:lex.daidokoro.kitchen"]
                            }]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:vw15.lex.tachi/delayed_2",
                "target_lp": "lp:lex.tachi.plural-suffix",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Meeting.",
                "support": [],
                "hint": "h",
                "answer": "会議だ。",
                "answer_ruby": [
                    { "text": "会議", "reading": "かいぎ" },
                    { "text": "だ。" }
                ],
                "answer_glosses": [
                    { "surface": "会議", "reading": "かいぎ", "gloss": "A planned discussion" },
                    { "surface": "だ", "gloss": "Plain copula" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "かいぎ": [{ "text": "会議", "reading": "かいぎ" }],
                    "かいぎちゅう": [{ "text": "会議中", "reading": "かいぎちゅう" }],
                    "だ": [{ "text": "だ" }]
                },
                "lattice": {
                    "lattice_id": "l_kaigi",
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
                                    "id": "s0_c",
                                    "accepted_surfaces": ["かいぎ", "会議"],
                                    "canonical_display": "かいぎ",
                                    "probed_lps": ["lp:lex.tachi.plural-suffix"]
                                },
                                {
                                    "id": "s0_alt",
                                    "accepted_surfaces": ["かいぎちゅう", "会議中"],
                                    "canonical_display": "かいぎちゅう",
                                    "probed_lps": ["lp:lex.tachi.plural-suffix"]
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
                                "id": "s1_c",
                                "accepted_surfaces": ["だ"],
                                "canonical_display": "だ",
                                "probed_lps": []
                            }]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:vw14.lex.pa.in-a-flash/intro",
                "target_lp": "lp:lex.pa.in-a-flash",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Cat fled in a flash.",
                "support": [],
                "hint": "h",
                "answer": "ぱっと。",
                "answer_ruby": [{ "text": "ぱっと。" }],
                "answer_glosses": [
                    { "surface": "ぱっと", "gloss": "In a flash" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "ぱっと": [{ "text": "ぱっと" }]
                },
                "sentence_alternatives": [
                    {
                        "id": "alt_nigeta",
                        "accepted_surfaces": ["ねこがぱっとにげた", "猫がぱっと逃げた"],
                        "slot_readings": ["ねこが", "ぱっと", "にげた"],
                        "canonical_display": "ねこがぱっとにげた",
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.pa.in-a-flash"],
                        "exposed_lps": ["lp:morph.plain-past.ichidan"]
                    }
                ],
                "lattice": {
                    "lattice_id": "l_pa",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["ぱっと"],
                                "canonical_display": "ぱっと",
                                "probed_lps": ["lp:lex.pa.in-a-flash"]
                            }]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:vw2.lex.saigo/probe",
                "target_lp": "lp:lex.saigo.end",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Sang a song.",
                "support": [],
                "hint": "h",
                "answer": "歌を歌います。",
                "answer_ruby": [
                    { "text": "歌", "reading": "うた" },
                    { "text": "を" },
                    { "text": "歌", "reading": "うた" },
                    { "text": "います。" }
                ],
                "answer_glosses": [
                    { "surface": "歌", "reading": "うた", "gloss": "Song" },
                    { "surface": "を", "gloss": "Object" },
                    { "surface": "歌い", "reading": "うたい", "gloss": "Sing" },
                    { "surface": "ます", "gloss": "Polite" },
                    { "surface": "。" }
                ],
                "slot_ruby": {
                    "うたを": [{ "text": "歌", "reading": "うた" }, { "text": "を" }],
                    "うたいます": [{ "text": "歌", "reading": "うた" }, { "text": "います" }],
                    "うたいました": [{ "text": "歌", "reading": "うた" }, { "text": "いました" }]
                },
                "lattice": {
                    "lattice_id": "l_uta",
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
                                "id": "s0_c",
                                "accepted_surfaces": ["うたを", "歌を"],
                                "canonical_display": "うたを",
                                "probed_lps": ["lp:lex.saigo.end"]
                            }]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "s1_c",
                                    "accepted_surfaces": ["うたいます", "歌います"],
                                    "canonical_display": "うたいます",
                                    "probed_lps": []
                                },
                                {
                                    "id": "s1_alt",
                                    "accepted_surfaces": ["うたいました", "歌いました"],
                                    "canonical_display": "うたいました",
                                    "probed_lps": []
                                }
                            ]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.ichidan/intro",
                "target_lp": "lp:morph.plain-past.ichidan",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Seed ichidan.",
                "support": [],
                "hint": "h",
                "answer": "寝た。",
                "answer_ruby": [{ "text": "寝", "reading": "ね" }, { "text": "た。" }],
                "answer_glosses": [
                    { "surface": "寝た", "reading": "ねた", "gloss": "Sleep", "form_glosses": ["る simply comes off"] },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "l_ichidan",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["ねた", "寝た"],
                            "canonical_display": "ねた",
                            "probed_lps": ["lp:lex.neru.sleep", "lp:morph.plain-past.ichidan"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.mashita/intro",
                "target_lp": "lp:lex.neru.sleep",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Seed mashita.",
                "support": [],
                "hint": "h",
                "answer": "寝ました。",
                "answer_ruby": [{ "text": "寝", "reading": "ね" }, { "text": "ました。" }],
                "answer_glosses": [
                    { "surface": "寝", "reading": "ね", "gloss": "Sleep" },
                    { "surface": "ました", "gloss": "Polite past" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "l_mashita",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["ねました", "寝ました"],
                            "canonical_display": "ねました",
                            "probed_lps": ["lp:lex.neru.sleep"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.chuu/intro",
                "target_lp": "lp:gram.chuu.in-progress",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Seed chuu.",
                "support": [],
                "hint": "h",
                "answer": "中。",
                "answer_ruby": [{ "text": "中", "reading": "ちゅう" }, { "text": "。" }],
                "answer_glosses": [
                    { "surface": "中", "reading": "ちゅう", "gloss": "An activity going on right now" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "l_chuu",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["ちゅう", "中"],
                            "canonical_display": "ちゅう",
                            "probed_lps": ["lp:gram.chuu.in-progress"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:seed.iru/intro",
                "target_lp": "lp:lex.iru.exist-animate",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Seed iru.",
                "support": [],
                "hint": "h",
                "answer": "いる。",
                "answer_ruby": [{ "text": "いる。" }],
                "answer_glosses": [
                    { "surface": "いる", "gloss": "Being somewhere (animate)" },
                    { "surface": "。" }
                ],
                "lattice": {
                    "lattice_id": "l_iru",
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
                            "id": "s0_c",
                            "accepted_surfaces": ["いる"],
                            "canonical_display": "いる",
                            "probed_lps": ["lp:lex.iru.exist-animate"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": []
    });

    let bytes = serde_json::to_vec(&pack).unwrap();
    let mut h = ParityHarness::with_pack("b9_gloss_p", 77, 1_700_000_000_000, &bytes);
    let mut rev = 0u64;
    let mut checked = std::collections::BTreeSet::new();

    for _ in 0..24 {
        let next = h
            .call_and_assert_parity(
                METHOD_SESSION_NEXT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1"
                }),
            )
            .result
            .unwrap();
        rev = next["session_rev"].as_u64().unwrap();
        assert!(next["prompt"].is_object(), "unexpected session.next: {next}");
        let prompt_txt = next["prompt"]["prompt"].as_str().unwrap().to_owned();
        if next["deal_mode"] == "teach" {
            let cont = h
                .call_and_assert_parity(
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": "s1"
                    }),
                )
                .result
                .unwrap();
            rev = cont["session_rev"].as_u64().unwrap();
        }
        let ans = match prompt_txt.as_str() {
            "Kitchen." => "台所にいる",
            "Meeting." => "会議中だ",
            "Cat fled in a flash." => "猫がぱっと逃げた",
            "Sang a song." => "歌を歌いました",
            "Seed." => "猫がいます仕事中だ書いた",
            "Seed ni." => "猫にいる",
            "Seed iru." => "いる",
            "Seed chuu." => "ちゅう",
            "Seed ichidan." => "ねた",
            "Seed mashita." => "寝ました",
            other => panic!("unexpected prompt {other}"),
        };
        let sub = h
            .call_and_assert_parity(
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": ans
                }),
            )
            .result
            .unwrap();
        rev = sub["session_rev"].as_u64().unwrap();
        assert_eq!(sub["completed"], true, "prompt={prompt_txt}: {sub}");

        let glosses = sub["answer_glosses"].as_array().unwrap();
        match prompt_txt.as_str() {
            "Kitchen." => {
                assert_eq!(glosses[0]["surface"], "台所");
                assert_eq!(glosses[0]["gloss"], "Kitchen");
                assert_eq!(glosses[1]["surface"], "に");
                assert_eq!(glosses[1]["gloss"], "Where something is");
                assert_eq!(glosses[2]["surface"], "いる");
                assert_eq!(glosses[2]["gloss"], "Being somewhere (animate)");
                checked.insert(prompt_txt);
            }
            "Meeting." => {
                assert_eq!(glosses[0]["surface"], "会議");
                assert_eq!(glosses[0]["gloss"], "A planned discussion");
                assert_eq!(glosses[1]["surface"], "中");
                assert_eq!(glosses[1]["reading"], "ちゅう");
                assert_eq!(glosses[1]["gloss"], "An activity going on right now");
                checked.insert(prompt_txt);
            }
            "Cat fled in a flash." => {
                let nigeta = glosses.iter().find(|g| g["surface"] == "にげた").unwrap();
                assert_eq!(nigeta["form_glosses"], json!(["る simply comes off"]));
                for g in glosses.iter().filter(|g| g["surface"] != "にげた") {
                    assert!(
                        g.get("form_glosses")
                            .and_then(Value::as_array)
                            .is_none_or(Vec::is_empty),
                        "unexpected form_glosses bleed on {g}"
                    );
                }
                checked.insert(prompt_txt);
            }
            "Sang a song." => {
                assert_eq!(glosses[2]["surface"], "歌い");
                assert_eq!(glosses[2]["gloss"], "Sing");
                assert_eq!(glosses[3]["surface"], "ました");
                assert_eq!(glosses[3]["gloss"], "Polite past");
                checked.insert(prompt_txt);
            }
            _ => {}
        }
        if checked.len() == 4 {
            break;
        }
    }
    assert_eq!(checked.len(), 4, "checked={checked:?}");
}
