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
    assert_eq!(ruby_text(&a1["answer_ruby"]), "水を飲む。");
    assert_eq!(gloss_text(&a1["answer_glosses"]), "水を飲む。");
    assert_eq!(a1["answer_glosses"][0]["gloss"], "Water");
    assert_eq!(a1["answer_glosses"][1]["surface"], "を");
    assert_eq!(a1["answer_glosses"][1]["gloss"], "Marking the thing acted on");
    assert_eq!(a1["answer_glosses"][2]["surface"], "飲む");
    assert_eq!(a1["answer_glosses"][2]["gloss"], "Drink");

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
