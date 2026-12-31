#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
    METHOD_PLACEMENT_START, METHOD_PROFILE_SUMMARY, METHOD_SESSION_FLUSH_BATCH,
    METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher,
};
use kg_schedule::{
    ClockTick, DEFAULT_DESIRED_RETENTION, EvidenceEvent, EvidenceIngestor, EvidenceKind, Fsrs7,
    IngestionOutcome, Rating,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

#[derive(Clone)]
struct SharedClock(Arc<AtomicI64>);

impl SharedClock {
    fn new(ms: i64) -> Self {
        Self(Arc::new(AtomicI64::new(ms)))
    }

    fn advance_ms(&self, delta_ms: i64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn rpc(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, SharedClock>,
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

fn assert_no_pre_close_leaks(val: &Value, ctx: &str) {
    fn walk(v: &Value, ctx: &str) {
        match v {
            Value::Object(map) => {
                for (k, child) in map {
                    assert!(
                        !matches!(
                            k.as_str(),
                            "slot_id"
                                | "slot_ids"
                                | "hint_target_slot"
                                | "hint_target_lp"
                                | "lp_id"
                                | "lp_ids"
                                | "target_lp_ids"
                                | "answer_key"
                                | "answer_glosses"
                                | "lattice_id"
                                | "prompt_id"
                        ),
                        "{ctx}: pre-close response leaked forbidden key '{k}' in {v}"
                    );
                    walk(child, ctx);
                }
            }
            Value::Array(arr) => {
                for child in arr {
                    walk(child, ctx);
                }
            }
            _ => {}
        }
    }
    walk(val, ctx);
}

fn closure_kind<'a>(res: &'a Value, lp_id: &str) -> &'a str {
    res["closure_evidence"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|r| r["lp_id"] == lp_id)
                .and_then(|r| r["kind"].as_str())
        })
        .unwrap_or("<missing>")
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

fn build_d36_sentence_pack(include_extra: bool) -> Vec<u8> {
    let main_item = json!({
        "id": "st:d36.te-cond/intro",
        "target_lp": "lp:d36.target",
        "role": "intro",
        "band": "N5",
        "explanation": "Use で after a noun to link clauses.",
        "example": "昨日は休みで。",
        "prompt": "Yesterday was a day off.",
        "support": ["昨日 (きのう)", "休み (やすみ)"],
        "hint": "Link nouns with で.",
        "hint_ruby": [{ "text": "Link nouns with で." }],
        "answer": "昨日は休みで。",
        "answer_ruby": [
            { "text": "昨日", "reading": "きのう" },
            { "text": "は" },
            { "text": "休", "reading": "やす" },
            { "text": "みで。" }
        ],
        "answer_glosses": [
            { "surface": "昨日", "reading": "きのう", "gloss": "The day before today" },
            { "surface": "は", "gloss": "Setting up what you're talking about." },
            { "surface": "休み", "reading": "やすみ", "gloss": "Day off" },
            { "surface": "で", "gloss": "Link nouns with で" },
            { "surface": "。" }
        ],
        "slot_ruby": {
            "きのうは": [{ "text": "昨日", "reading": "きのう" }, { "text": "は" }],
            "やすみで": [{ "text": "休", "reading": "やす" }, { "text": "みで" }]
        },
        "lattice": {
            "lattice_id": "preview:st:d36.te-cond/intro",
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
                        "probed_lps": ["lp:d36.sup"]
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
                        "probed_lps": ["lp:d36.target"]
                    }]
                }
            ],
            "ordering": [{ "before": "s0", "after": "s1" }],
            "lp_bindings": []
        }
    });

    let mut items = vec![main_item];
    if include_extra {
        items.push(json!({
            "id": "st:d36.host/intro",
            "target_lp": "lp:d36.host",
            "role": "intro",
            "band": "N5",
            "explanation": "Use を for direct object.",
            "example": "水を飲みます。",
            "prompt": "Drink water.",
            "support": ["水 (みず)", "飲みます (のみます)"],
            "hint": "Water (みず) — Use を.",
            "answer": "水を飲みます。",
            "answer_ruby": [
                { "text": "水", "reading": "みず" },
                { "text": "を" },
                { "text": "飲", "reading": "の" },
                { "text": "みます。" }
            ],
            "answer_glosses": [
                { "surface": "水", "reading": "みず", "gloss": "Water" },
                { "surface": "を", "gloss": "Marking the thing acted on." },
                { "surface": "飲みます", "reading": "のみます", "gloss": "Drink" },
                { "surface": "。" }
            ],
            "slot_ruby": {
                "みずを": [{ "text": "水", "reading": "みず" }, { "text": "を" }],
                "おみずを": [{ "text": "お" }, { "text": "水", "reading": "みず" }, { "text": "を" }],
                "のみます": [{ "text": "飲", "reading": "の" }, { "text": "みます" }]
            },
            "slot_host_partials": [
                {
                    "slot_id": "s0",
                    "host_surfaces": ["みず", "水"],
                    "host_display": "みず"
                },
                {
                    "slot_id": "s0",
                    "host_surfaces": ["おみず", "お水"],
                    "host_display": "おみず"
                }
            ],
            "lattice": {
                "lattice_id": "preview:st:d36.host/intro",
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
                                "id": "r_mizu",
                                "accepted_surfaces": ["みずを", "水を"],
                                "canonical_display": "みずを",
                                "probed_lps": ["lp:d36.host"]
                            },
                            {
                                "id": "r_omizu",
                                "accepted_surfaces": ["おみずを", "お水を"],
                                "canonical_display": "おみずを",
                                "probed_lps": ["lp:d36.host"]
                            },
                            {
                                "id": "r_ocha_alt",
                                "accepted_surfaces": ["おちゃを"],
                                "canonical_display": "おちゃを",
                                "is_alternate_only": true,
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
                        "realizations": [{
                            "id": "r_nomu",
                            "accepted_surfaces": ["のみます", "飲みます"],
                            "canonical_display": "のみます",
                            "probed_lps": []
                        }]
                    }
                ],
                "ordering": [{ "before": "s0", "after": "s1" }],
                "lp_bindings": []
            }
        }));
    }

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": []
    }))
    .unwrap()
}

fn introduce_first_item_and_advance_to_review(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, SharedClock>,
    auth: &AuthContext,
    clock: &SharedClock,
    rpc_id: &mut u64,
    sid: &str,
) -> u64 {
    *rpc_id += 1;
    let n1 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(n1["deal_mode"], "teach");
    let mut rev = n1["session_rev"].as_u64().unwrap();

    *rpc_id += 1;
    let c1 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": "昨日は休みで"
        }),
    )
    .result
    .unwrap();
    assert_eq!(c1["completed"], true);
    rev = c1["session_rev"].as_u64().unwrap();

    clock.advance_ms(130_000);
    *rpc_id += 1;
    let n2 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_ne!(n2["deal_mode"], "teach");
    n2["session_rev"].as_u64().unwrap()
}

#[test]
fn target_filled_first_skips_lesson_and_focuses_first_open_slot() {
    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("t1.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&build_d36_sentence_pack(false)).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("u1");
    let mut id = 0;
    let mut rev = introduce_first_item_and_advance_to_review(&d, &auth, &clock, &mut id, "s1");

    // Fill s1 (the target slot) first!
    id += 1;
    let fill1 = rpc(
        &d,
        &auth,
        id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "やすみで" }),
    )
    .result
    .unwrap();
    assert_no_pre_close_leaks(&fill1, "fill1");
    rev = fill1["session_rev"].as_u64().unwrap();
    assert_eq!(fill1["hint_cues"], json!([]));
    assert_eq!(fill1["hints_exhausted"], false);
    assert!(fill1.get("hint_next").is_none());

    // Hint must skip lesson (meta.hint) and go straight to s0 meaning -> kana -> part!
    id += 1;
    let h1 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_no_pre_close_leaks(&h1, "h1");
    rev = h1["session_rev"].as_u64().unwrap();
    assert_eq!(
        h1["hint_text"],
        "Next part: The day before today + Setting up what you're talking about."
    );
    assert_eq!(h1["hint_cues"], json!([h1["hint_text"]]));
    assert_eq!(h1["hints_exhausted"], false);
    assert!(h1.get("hint_next").is_none());

    id += 1;
    let h2 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_no_pre_close_leaks(&h2, "h2");
    rev = h2["session_rev"].as_u64().unwrap();
    assert_eq!(h2["hint_text"], "Next part starts with き___.");
    assert_eq!(h2["hint_next"], "part");
    assert_eq!(h2["hints_exhausted"], false);

    id += 1;
    let h3 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_no_pre_close_leaks(&h3, "h3");
    assert_eq!(h3["hint_text"], "Type this next: 昨日は");
    assert_eq!(
        h3["hint_ruby"],
        json!([
            { "text": "Type this next: " },
            { "text": "昨日", "reading": "きのう" },
            { "text": "は" }
        ])
    );
    assert_eq!(h3["hint_cues"], json!(["Type this next: 昨日は"]));
    assert_eq!(h3["hints_exhausted"], true);
    assert!(h3.get("hint_next").is_none());

    // Completing s0 after hinting s0 keeps target (s1) as `unaided_correct`, marks s0 `assisted_or_hint`, at 50% credit!
    id += 1;
    let done = rpc(
        &d,
        &auth,
        id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": h3["session_rev"], "session_id": "s1", "input": "きのうは" }),
    )
    .result
    .unwrap();
    assert_eq!(done["completed"], true);
    assert_eq!(done["credit_bps"], 5000);
    assert_eq!(closure_kind(&done, "lp:d36.sup"), "assisted_or_hint");
    assert_eq!(closure_kind(&done, "lp:d36.target"), "unaided_correct");
}

#[test]
fn climb_all_steps_and_clear_cues_when_filled() {
    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("t2.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&build_d36_sentence_pack(false)).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("u2");
    let mut id = 0;
    let mut rev = introduce_first_item_and_advance_to_review(&d, &auth, &clock, &mut id, "s1");

    // Step 1: Lesson (meta.hint)
    id += 1;
    let h1 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h1["session_rev"].as_u64().unwrap();
    assert_eq!(h1["hint_text"], "Link nouns with で.");
    assert_eq!(
        h1["hint_cues_ruby"],
        json!([[{ "text": "Link nouns with で." }]])
    );

    // Step 2: Meaning for s0 -> hint_cues_ruby has [lesson_ruby, null]
    id += 1;
    let h2 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h2["session_rev"].as_u64().unwrap();
    assert_eq!(h2["hint_cues"].as_array().unwrap().len(), 2);
    assert_eq!(h2["hint_cues_ruby"][1], Value::Null);

    // Step 3: Kana for s0 -> hint_next == "part"
    id += 1;
    let h3 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h3["session_rev"].as_u64().unwrap();
    assert_eq!(h3["hint_next"], "part");
    assert_eq!(h3["hint_cues"].as_array().unwrap().len(), 3);

    // Step 4: Part for s0 -> replaces s0 meaning & kana, keeps lesson!
    id += 1;
    let h4 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h4["session_rev"].as_u64().unwrap();
    assert_eq!(
        h4["hint_cues"],
        json!(["Link nouns with で.", "Type this next: 昨日は"])
    );
    assert_eq!(h4["hints_exhausted"], true);

    // Refused hint returns NO_MORE_HINTS.
    id += 1;
    let h5 = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h5["session_rev"].as_u64().unwrap();
    assert_eq!(h5["hint_applied"], false);
    assert_eq!(h5["cue_code"], "NO_MORE_HINTS");

    // Fill s0 -> s0's part cue disappears from attempt view; lesson stays (target s1 still open).
    id += 1;
    let fill0 = rpc(
        &d,
        &auth,
        id,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "きのうは" }),
    )
    .result
    .unwrap();
    assert_no_pre_close_leaks(&fill0, "fill0");
    assert_eq!(fill0["hint_cues"], json!(["Link nouns with で."]));
    assert_eq!(fill0["hints_exhausted"], false);
    rev = fill0["session_rev"].as_u64().unwrap();

    // Lesson was shown (step 1), which marks all open slots; credit is 50%.
    id += 1;
    let done = rpc(
        &d,
        &auth,
        id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "やすみで" }),
    )
    .result
    .unwrap();
    assert_eq!(done["completed"], true);
    assert_eq!(done["credit_bps"], 5000);
    assert_eq!(closure_kind(&done, "lp:d36.sup"), "assisted_or_hint");
    assert_eq!(closure_kind(&done, "lp:d36.target"), "assisted_or_hint");
}

#[test]
fn host_placed_drops_host_gloss_skips_kana_and_picks_compatible_part() {
    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-host",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [serde_json::from_slice::<Value>(&build_d36_sentence_pack(true)).unwrap()["items"][1]],
        "vocab_items": []
    }))
    .unwrap();
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("t3.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("u3");

    // Complete Teach card first.
    let n1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let mut rev = n1["session_rev"].as_u64().unwrap();
    let c1 = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "水を飲みます" }),
    )
    .result
    .unwrap();
    rev = c1["session_rev"].as_u64().unwrap();

    // Case A: Canonical host `みず` placed -> lesson skipped (unless_placed), meaning is only the particle, kana skipped, part is `水を`!
    clock.advance_ms(130_000);
    let n2 = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = n2["session_rev"].as_u64().unwrap();

    let p_mizu = rpc(
        &d,
        &auth,
        4,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "みず" }),
    )
    .result
    .unwrap();
    rev = p_mizu["session_rev"].as_u64().unwrap();

    let h_a1 = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h_a1["session_rev"].as_u64().unwrap();
    assert_eq!(h_a1["hint_text"], "Next part: Marking the thing acted on.");
    assert_eq!(h_a1["hint_next"], "part");

    let h_a2 = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h_a2["session_rev"].as_u64().unwrap();
    assert_eq!(h_a2["hint_text"], "Type this next: 水を");

    let finish_a = rpc(
        &d,
        &auth,
        7,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "水を飲みます" }),
    )
    .result
    .unwrap();
    rev = finish_a["session_rev"].as_u64().unwrap();

    // Case B: Alternate host `おみず` placed -> skips lesson, skips meaning & kana, shows `Type this next: おみずを`!
    clock.advance_ms(130_000);
    let n3 = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = n3["session_rev"].as_u64().unwrap();

    let p_omizu = rpc(
        &d,
        &auth,
        9,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "おみず" }),
    )
    .result
    .unwrap();
    rev = p_omizu["session_rev"].as_u64().unwrap();
    assert_eq!(p_omizu["hint_next"], "part");

    let h_b1 = rpc(
        &d,
        &auth,
        10,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(h_b1["hint_text"], "Type this next: おみずを");
    assert!(h_b1.get("hint_ruby").is_none());
}

#[test]
fn ruling_1618_target_part_reveal_counts_as_unaided_error_with_guards_and_flush_batch_parity() {
    let pack = build_d36_sentence_pack(false);
    let t0 = 1_700_000_000_000i64;

    // 1. Run via strict_server and via session.flush_batch (`wasm_batch` server side) -> identical events & state!
    let run_trajectory = |use_flush_batch: bool, give_up_after_part: bool| {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("ruling.redb");
        let clock = SharedClock::new(t0);
        let store = RedbEventStore::open(&db).unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
            clock.clone(),
        )
        .with_admin_inspector(true);
        let auth = AuthContext::new("ruling-user");
        let mut id = 0u64;
        let mut rev = introduce_first_item_and_advance_to_review(&d, &auth, &clock, &mut id, "s1");

        // Advance past review deal? Actually we're on a non-Teach Practice/Review turn for s0+s1.
        // Fill supporting slot s0 first so s1 is focus, OR climb all steps across s0 -> s1.
        // Here climb s0: lesson -> gloss -> kana -> part -> fill s0 -> s1 gloss -> s1 kana -> s1 part!
        if use_flush_batch {
            // Re-deal via prefetch_batch? Note s1 was dealt on session.next above; to test flush_batch
            // on a fresh non-teach turn, complete s0+s1 cleanly first, then advance and prefetch!
            id += 1;
            let done_pre = rpc(
                &d,
                &auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "昨日は休みで" }),
            )
            .result
            .unwrap();
            rev = done_pre["session_rev"].as_u64().unwrap();
            clock.advance_ms(3 * 86_400_000);
            id += 1;
            let pre = rpc(
                &d,
                &auth,
                id,
                METHOD_SESSION_PREFETCH_BATCH,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "count": 1 }),
            )
            .result
            .unwrap();
            rev = pre["session_rev"].as_u64().unwrap();
            let card = &pre["cards"][0];
            assert!(card["guidance"].is_object());
            let bid = pre["batch_id"].as_str().unwrap();
            let pid = card["prompt_id"].as_str().unwrap();
            let mut actions = vec![
                // Fill s0 unaided
                json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "attempt.submit", "input": "きのうは" }),
                // Lesson, s1 gloss, s1 kana, s1 part (4 hints)
                json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "session.hint" }),
                json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "session.hint" }),
                json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "session.hint" }),
                json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "session.hint" }),
            ];
            if give_up_after_part {
                actions.push(json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "session.give_up" }));
            } else {
                actions.push(json!({ "action_request_id": Uuid::new_v4(), "batch_id": bid, "card_idx": 0, "prompt_id": pid, "method": "attempt.submit", "input": "やすみで" }));
            }
            id += 1;
            let flushed = rpc(
                &d,
                &auth,
                id,
                METHOD_SESSION_FLUSH_BATCH,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "actions": actions }),
            )
            .result
            .unwrap();
            rev = flushed["session_rev"].as_u64().unwrap();
        } else {
            // Do one clean pass first so both runs have exact same FSRS history before the Nudge(Part) turn!
            id += 1;
            let done_pre = rpc(
                &d,
                &auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "昨日は休みで" }),
            )
            .result
            .unwrap();
            rev = done_pre["session_rev"].as_u64().unwrap();
            clock.advance_ms(3 * 86_400_000);
            id += 1;
            let nx = rpc(
                &d,
                &auth,
                id,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            )
            .result
            .unwrap();
            rev = nx["session_rev"].as_u64().unwrap();

            id += 1;
            let f0 = rpc(
                &d,
                &auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "きのうは" }),
            )
            .result
            .unwrap();
            rev = f0["session_rev"].as_u64().unwrap();

            for _ in 0..4 {
                id += 1;
                let hr = rpc(
                    &d,
                    &auth,
                    id,
                    METHOD_SESSION_HINT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
                )
                .result
                .unwrap();
                rev = hr["session_rev"].as_u64().unwrap();
            }

            id += 1;
            let fin = if give_up_after_part {
                rpc(
                    &d,
                    &auth,
                    id,
                    METHOD_SESSION_GIVE_UP,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
                )
            } else {
                rpc(
                    &d,
                    &auth,
                    id,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "やすみで" }),
                )
            }
            .result
            .unwrap();
            rev = fin["session_rev"].as_u64().unwrap();
        }

        // Now advance 1h (within 24h) and complete cleanly -> Guard 2 must prevent Hard(2)!
        // Instead FSRS grades Good(3) on top of the post-lapse state!
        clock.advance_ms(3_600_000);
        id += 1;
        let nx2 = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = nx2["session_rev"].as_u64().unwrap();
        id += 1;
        let clean2 = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "昨日は休みで" }),
        )
        .result
        .unwrap();
        assert_eq!(clean2["completed"], true);
        let rev_after_clean2 = clean2["session_rev"].as_u64().unwrap();
        clock.advance_ms(120_000);
        id += 1;
        let _nx3 = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev_after_clean2, "session_id": "s1" }),
        )
        .result
        .unwrap();

        id += 1;
        let sum = rpc(&d, &auth, id, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        id += 1;
        let insp = rpc(
            &d,
            &auth,
            id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        (sum, insp)
    };

    let (sum_strict, insp_strict) = run_trajectory(false, false);
    let (sum_batch, insp_batch) = run_trajectory(true, false);
    assert_eq!(sum_strict["score"], sum_batch["score"]);
    assert_eq!(sum_strict["lp_evidence"], sum_batch["lp_evidence"]);
    assert_eq!(
        insp_strict["active_lp_fsrs"]["stability"],
        insp_batch["active_lp_fsrs"]["stability"]
    );

    // Guard 1: SessionGiveUp after target Part reveal must NOT emit a second UnaidedError!
    let (sum_giveup, _) = run_trajectory(false, true);
    assert_eq!(
        sum_strict["lp_evidence"]["lp:d36.target"]["unaided_error"],
        1
    );
    assert_eq!(
        sum_giveup["lp_evidence"]["lp:d36.target"]["unaided_error"],
        1
    );
    assert_eq!(
        sum_strict["lp_evidence"]["lp:d36.target"]["unaided_correct"],
        2
    );

    // Guard 2 check against standalone FSRS-7: target stability matches [Good@t0, Again@t0+130s, Good@t0+130s+1h]!
    let mut ing = EvidenceIngestor::new();
    let sched = Fsrs7::new(0.92).unwrap();
    let t_p1 = ClockTick::from_millis_floor(t0 + 130_000);
    let t_err = ClockTick::from_millis_floor(t0 + 130_000 + 3 * 86_400_000);
    let t_p2 = ClockTick::from_millis_floor(t0 + 130_000 + 3 * 86_400_000 + 3_600_000);
    assert!(matches!(
        ing.ingest(
            &sched,
            &EvidenceEvent {
                opportunity_id: "o1".into(),
                lp_id: "lp:d36.target".into(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t_p1
            }
        )
        .unwrap(),
        IngestionOutcome::Updated {
            rating: Rating::Good,
            ..
        }
    ));
    assert!(matches!(
        ing.ingest(
            &sched,
            &EvidenceEvent {
                opportunity_id: "o2".into(),
                lp_id: "lp:d36.target".into(),
                kind: EvidenceKind::UnaidedError,
                tick: t_err
            }
        )
        .unwrap(),
        IngestionOutcome::Updated {
            rating: Rating::Again,
            ..
        }
    ));
    assert!(matches!(
        ing.ingest(
            &sched,
            &EvidenceEvent {
                opportunity_id: "o3".into(),
                lp_id: "lp:d36.target".into(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t_p2
            }
        )
        .unwrap(),
        IngestionOutcome::Updated {
            rating: Rating::Good,
            ..
        }
    ));
    let expected_s = ing
        .record("lp:d36.target")
        .unwrap()
        .state
        .as_fsrs()
        .unwrap()
        .raw_stability();
    let actual_s = insp_strict["active_lp_fsrs"]["stability"].as_f64().unwrap() as f32;
    assert!(
        (actual_s - expected_s).abs() < 1e-4,
        "expected Good(3) post-lapse recovery stability {expected_s}, got {actual_s} (Guard 2 failed)"
    );
    let _ = DEFAULT_DESIRED_RETENTION;
}

#[test]
fn multi_target_slot_part_reveal_only_errs_on_last_open_target_and_legacy_hint_replays() {
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-multi-target",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [{
            "id": "st:d36.multi/intro",
            "target_lp": "lp:d36.multi",
            "role": "intro",
            "band": "N5",
            "explanation": "Multi slot target.",
            "example": "あいう かきく。",
            "prompt": "Multi target",
            "support": [],
            "hint": "Target rule.",
            "answer": "あいう かきく。",
            "answer_glosses": [
                { "surface": "あいう", "gloss": "Part one" },
                { "surface": "かきく", "gloss": "Part two" },
                { "surface": "。" }
            ],
            "lattice": {
                "lattice_id": "preview:st:d36.multi/intro",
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
                        "realizations": [{ "id": "r0", "accepted_surfaces": ["あいう"], "canonical_display": "あいう", "probed_lps": [] }]
                    },
                    {
                        "id": "s1",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{ "id": "r1", "accepted_surfaces": ["かきく"], "canonical_display": "かきく", "probed_lps": [] }]
                    }
                ],
                "ordering": [],
                "lp_bindings": [{
                    "lp_id": "lp:d36.multi",
                    "required_slots": ["s0", "s1"]
                }]
            }
        }],
        "vocab_items": []
    }))
    .unwrap();

    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let store = RedbEventStore::open(tmp.path().join("multi.redb")).unwrap();
    let d = RpcDispatcher::new(
        store,
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("multi-user");

    let n1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let mut rev = n1["session_rev"].as_u64().unwrap();
    let c1 = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "あいう かきく" }),
    )
    .result
    .unwrap();
    rev = c1["session_rev"].as_u64().unwrap();

    clock.advance_ms(130_000);
    let n2 = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = n2["session_rev"].as_u64().unwrap();

    // Climb all 4 steps on s0 (lesson, gloss, kana, part) -> s1 is still open, so NO UnaidedError yet!
    for i in 0..4 {
        let hr = rpc(
            &d,
            &auth,
            10 + i,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = hr["session_rev"].as_u64().unwrap();
    }
    let sum_mid = rpc(&d, &auth, 20, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum_mid["lp_evidence"]["lp:d36.multi"]["unaided_error"], 0);

    // Fill s0, then climb s1 (gloss, kana, part) -> s1 is the LAST open target slot -> UnaidedError!
    let f0 = rpc(
        &d,
        &auth,
        21,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "あいう" }),
    )
    .result
    .unwrap();
    rev = f0["session_rev"].as_u64().unwrap();

    for i in 0..3 {
        let hr = rpc(
            &d,
            &auth,
            30 + i,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = hr["session_rev"].as_u64().unwrap();
    }
    let sum_after = rpc(&d, &auth, 40, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum_after["lp_evidence"]["lp:d36.multi"]["unaided_error"], 1);

    // Legacy HintIssued stored before D36 replays cleanly without Nudge.
    let tmp_leg = TempDir::new().unwrap();
    let leg_store = RedbEventStore::open(tmp_leg.path().join("legacy.redb")).unwrap();
    leg_store
        .commit_command(CommitInput {
            profile_id: "leg".to_owned(),
            session_id: "s_leg".to_owned(),
            request_id: Uuid::new_v4(),
            method: "legacy.seed".to_owned(),
            request_hash: "legacy.seed".to_owned(),
            expected_session_rev: 0,
            server_timestamp_ms: 1_700_000_000_000,
            content_edition: "kotogram-dev-preview/v1:test".to_owned(),
            events: vec![
                LearnerEventPayload::SessionStarted {
                    session_id: "s_leg".to_owned(),
                    content_edition: "kotogram-dev-preview/v1:test".to_owned(),
                },
                LearnerEventPayload::PromptAssigned {
                    session_id: "s_leg".to_owned(),
                    prompt_id: "st:d36.multi/intro".to_owned(),
                    target_lp_ids: vec!["lp:d36.multi".to_owned()],
                    is_symbolic_fixture: false,
                },
                LearnerEventPayload::HintIssued {
                    session_id: "s_leg".to_owned(),
                    prompt_id: "st:d36.multi/intro".to_owned(),
                    hint_level: 1,
                },
            ],
            response_json: json!({ "legacy": true }),
        })
        .unwrap();
    let d_leg = RpcDispatcher::new(
        leg_store,
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        SharedClock::new(1_700_000_000_000),
    );
    let res_leg = rpc(
        &d_leg,
        &AuthContext::new("leg"),
        1,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s_leg" }),
    )
    .result
    .unwrap();
    assert_eq!(
        res_leg["active_prompt"]["hint_cues"],
        json!(["Target rule."])
    );
    assert_eq!(res_leg["active_prompt"]["hints_exhausted"], false);
}

#[test]
fn vocab_generated_cues_cover_all_rows_and_placement_still_refuses_hints() {
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-vocab",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [serde_json::from_slice::<Value>(&build_d36_sentence_pack(false)).unwrap()["items"][0]],
        "vocab_items": [
            {
                "vocab_item_id": "voc:d36.densha",
                "lp_id": "lp:lex.d36.densha",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "train",
                "accepted_surfaces": ["電車", "でんしゃ"],
                "canonical_display": "電車",
                "canonical_reading": "でんしゃ",
                "accepted_readings": ["でんしゃ"],
                "hint_cues": ["Authored cue."]
            },
            {
                "vocab_item_id": "voc:d36.diff",
                "lp_id": "lp:lex.d36.diff",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "differing lengths",
                "accepted_surfaces": ["あいう", "あいうえ"],
                "canonical_display": "あいう",
                "canonical_reading": "あいう",
                "accepted_readings": ["あいう", "あいうえ"],
                "hint_cues": []
            },
            {
                "vocab_item_id": "voc:d36.two",
                "lp_id": "lp:lex.d36.two",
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
                "hint_cues": []
            },
            {
                "vocab_item_id": "voc:d36.one",
                "lp_id": "lp:lex.d36.one",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "tree",
                "accepted_surfaces": ["木", "き"],
                "canonical_display": "木",
                "canonical_reading": "き",
                "accepted_readings": ["き"],
                "hint_cues": []
            },
            {
                "vocab_item_id": "voc:d36.short_diff",
                "lp_id": "lp:lex.d36.short_diff",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "short diff",
                "accepted_surfaces": ["て", "てえ"],
                "canonical_display": "て",
                "canonical_reading": "て",
                "accepted_readings": ["て", "てえ"],
                "hint_cues": []
            },
            {
                "vocab_item_id": "voc:d36.sym",
                "lp_id": "lp:lex.d36.sym",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "symbolic_fixture",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "SYM_CUE",
                "accepted_surfaces": ["sym_a"],
                "canonical_display": "sym_a",
                "canonical_reading": "sym_a",
                "accepted_readings": ["sym_a"],
                "hint_cues": []
            }
        ]
    }))
    .unwrap();

    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("vocab.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("vocab-user");

    let mode = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sv", "activity_mode": "vocab_standalone" }),
    )
    .result
    .unwrap();
    let mut rev = mode["session_rev"].as_u64().unwrap();

    let pre = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "sv", "count": 6 }),
    )
    .result
    .unwrap();
    rev = pre["session_rev"].as_u64().unwrap();
    let by_id = |vid: &str| -> Value {
        pre["cards"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["prompt_id"] == vid)
            .cloned()
            .unwrap()
    };
    assert_eq!(
        by_id("voc:d36.densha")["hints"],
        json!(["Authored cue.", "Starts with で___, 4 kana in all."])
    );
    assert_eq!(
        by_id("voc:d36.diff")["hints"],
        json!(["Starts with あ___."])
    );
    assert_eq!(by_id("voc:d36.two")["hints"], json!(["It's 2 kana long."]));
    assert_eq!(by_id("voc:d36.one")["hints"], json!(["It's 1 kana long."]));
    assert_eq!(by_id("voc:d36.short_diff")["hints"], json!([]));

    // Check symbolic vocab item in its own pack (daily new cap is 5).
    let sym_vocab_pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-vocab-sym",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [serde_json::from_slice::<Value>(&build_d36_sentence_pack(false)).unwrap()["items"][0]],
        "vocab_items": [{
            "vocab_item_id": "voc:d36.sym",
            "lp_id": "lp:lex.d36.sym",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "symbolic_fixture",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "SYM_CUE",
            "accepted_surfaces": ["sym_a"],
            "canonical_display": "sym_a",
            "canonical_reading": "sym_a",
            "accepted_readings": ["sym_a"],
            "hint_cues": []
        }]
    }))
    .unwrap();
    let d_sym = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("vocab_sym.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&sym_vocab_pack).unwrap(),
        clock.clone(),
    );
    let ms = rpc(
        &d_sym,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sv_sym", "activity_mode": "vocab_standalone" }),
    )
    .result
    .unwrap();
    let psym = rpc(
        &d_sym,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({ "request_id": Uuid::new_v4(), "session_rev": ms["session_rev"], "session_id": "sv_sym", "count": 1 }),
    )
    .result
    .unwrap();
    assert_eq!(psym["cards"][0]["hints"], json!([]));

    // Deterministic 1-item pack check for voc:d36.densha: authored -> generated -> NO_MORE_HINTS.
    let single_vocab_pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d36-vocab-single",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [serde_json::from_slice::<Value>(&build_d36_sentence_pack(false)).unwrap()["items"][0]],
        "vocab_items": [{
            "vocab_item_id": "voc:d36.densha",
            "lp_id": "lp:lex.d36.densha",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "train",
            "accepted_surfaces": ["電車", "でんしゃ"],
            "canonical_display": "電車",
            "canonical_reading": "でんしゃ",
            "accepted_readings": ["でんしゃ"],
            "hint_cues": ["Authored cue."]
        }]
    }))
    .unwrap();
    let d_single = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("vocab_single.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&single_vocab_pack).unwrap(),
        clock.clone(),
    );
    let m1 = rpc(
        &d_single,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sv1", "activity_mode": "vocab_standalone" }),
    )
    .result
    .unwrap();
    let mut srev = m1["session_rev"].as_u64().unwrap();
    let nx = rpc(
        &d_single,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "sv1" }),
    )
    .result
    .unwrap();
    srev = nx["session_rev"].as_u64().unwrap();
    assert_eq!(nx["prompt"]["cue_code"], "train");
    assert_eq!(nx["prompt"]["hints_exhausted"], false);
    let vh1 = rpc(
        &d_single,
        &auth,
        3,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "sv1" }),
    )
    .result
    .unwrap();
    srev = vh1["session_rev"].as_u64().unwrap();
    assert_eq!(vh1["cue_code"], "Authored cue.");
    assert_eq!(vh1["hints_exhausted"], false);

    let vh2 = rpc(
        &d_single,
        &auth,
        4,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "sv1" }),
    )
    .result
    .unwrap();
    srev = vh2["session_rev"].as_u64().unwrap();
    assert_eq!(vh2["cue_code"], "Starts with で___, 4 kana in all.");
    assert_eq!(vh2["hints_exhausted"], true);

    let vh3 = rpc(
        &d_single,
        &auth,
        5,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "sv1" }),
    )
    .result
    .unwrap();
    assert_eq!(vh3["hint_applied"], false);
    assert_eq!(vh3["cue_code"], "NO_MORE_HINTS");

    // Placement still refuses session.hint!
    let pl = rpc(
        &d,
        &auth,
        6,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "sv" }),
    )
    .result
    .unwrap();
    let pl_rev = pl["session_rev"].as_u64().unwrap();
    let pl_hint = rpc(
        &d,
        &auth,
        7,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": pl_rev, "session_id": "sv" }),
    );
    assert!(pl_hint.error.is_some());
    let _ = (JlptBand::N5, BTreeSet::<String>::new());
}

#[test]
fn fresh_teach_part_reveal_and_meaning_kana_only_stay_assisted() {
    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let pack = build_d36_sentence_pack(false);
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("teach_assist.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("teach-assist-user");

    // 1. Fresh Teach: begin practice, fill s0, climb to Part on s1 -> NO UnaidedError emitted!
    let n1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(n1["deal_mode"], "teach");
    let mut rev = n1["session_rev"].as_u64().unwrap();
    let f0 = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "きのうは" }),
    )
    .result
    .unwrap();
    rev = f0["session_rev"].as_u64().unwrap();
    for i in 0..4 {
        let hr = rpc(
            &d,
            &auth,
            10 + i,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = hr["session_rev"].as_u64().unwrap();
    }
    let f1 = rpc(
        &d,
        &auth,
        20,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "やすみで" }),
    )
    .result
    .unwrap();
    rev = f1["session_rev"].as_u64().unwrap();
    assert_eq!(closure_kind(&f1, "lp:d36.target"), "assisted_or_hint");

    // 2. Non-Teach turn: Meaning + Kana on target s1 (without Part) -> AssistedOrHint, zero UnaidedError!
    clock.advance_ms(130_000);
    let n2 = rpc(
        &d,
        &auth,
        21,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_ne!(n2["deal_mode"], "teach");
    rev = n2["session_rev"].as_u64().unwrap();
    let f0b = rpc(
        &d,
        &auth,
        22,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "きのうは" }),
    )
    .result
    .unwrap();
    rev = f0b["session_rev"].as_u64().unwrap();
    // Lesson, Meaning, Kana (3 presses — stop before Part!).
    for i in 0..3 {
        let hr = rpc(
            &d,
            &auth,
            30 + i,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = hr["session_rev"].as_u64().unwrap();
        assert_eq!(hr["hints_exhausted"], false);
    }
    let f1b = rpc(
        &d,
        &auth,
        40,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "やすみで" }),
    )
    .result
    .unwrap();
    assert_eq!(closure_kind(&f1b, "lp:d36.target"), "assisted_or_hint");

    let sum = rpc(&d, &auth, 41, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum["lp_evidence"]["lp:d36.target"]["unaided_error"], 0);
    assert_eq!(sum["lp_evidence"]["lp:d36.target"]["assisted_or_hint"], 2);
}

#[test]
fn d38_multipart_batch_host_strips_full_prefix_from_only_if_placed_gloss() {
    let pack = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d38-guidance-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [{
            "id": "st:d38.multipart.host/probe",
            "target_lp": "lp:d38.target",
            "explanation": "Close politely with yo.",
            "example": "窓を閉めますよ。",
            "prompt": "Tell them you'll close the window.",
            "support": [],
            "hint": "Use よ to tell someone something.",
            "answer": "窓を閉めますよ。",
            "answer_glosses": [
                { "surface": "窓", "reading": "まど", "gloss": "window" },
                { "surface": "を", "gloss": "object" },
                { "surface": "閉め", "reading": "しめ", "gloss": "close" },
                { "surface": "ます", "gloss": "polite" },
                { "surface": "よ", "gloss": "telling" }
            ],
            "slot_host_partials": [{
                "slot_id": "s1",
                "host_surfaces": ["しめます", "閉めます"],
                "host_display": "しめます"
            }],
            "lattice": {
                "lattice_id": "lat:d38_multipart_guidance",
                "is_symbolic_fixture": false,
                "register_policy": {
                    "kind": "required",
                    "required": "polite",
                    "required_target_lps": ["lp:d38.target"]
                },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_mado",
                            "accepted_surfaces": ["まどを", "窓を"],
                            "canonical_display": "まどを",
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
                            "id": "r_shime",
                            "accepted_surfaces": ["しめますよ", "閉めますよ"],
                            "canonical_display": "しめますよ",
                            "register": "polite",
                            "probed_lps": ["lp:d38.target"]
                        }]
                    }
                ],
                "ordering": [{ "before": "s0", "after": "s1" }],
                "lp_bindings": []
            }
        }],
        "vocab_items": []
    }))
    .unwrap();

    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("d38_g.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock.clone(),
    );
    let auth = AuthContext::new("d38-g-user");

    let n1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let mut rev = n1["session_rev"].as_u64().unwrap();

    // Fill s0 first so guidance focuses on s1 (`閉めますよ`), then place multi-part host `閉めます`.
    let f0 = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "窓を" }),
    )
    .result
    .unwrap();
    rev = f0["session_rev"].as_u64().unwrap();

    let h_before = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h_before["session_rev"].as_u64().unwrap();
    assert_eq!(h_before["hint_text"], "Use よ to tell someone something.");

    let h_gloss_before = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = h_gloss_before["session_rev"].as_u64().unwrap();
    assert_eq!(
        h_gloss_before["hint_text"],
        "Next part: close + polite + telling."
    );

    let f_host = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "閉めます" }),
    )
    .result
    .unwrap();
    assert_eq!(f_host["collapsed_partial"], "まどをしめます___");
    // Live Gloss cue refreshes in place to strip multi-part host (`閉め` + `ます`), leaving ONLY `telling`!
    assert_eq!(
        f_host["hint_cues"],
        json!(["Use よ to tell someone something.", "Next part: telling."])
    );

    // Also verify fresh session where host `閉めます` is placed BEFORE requesting Gloss hint.
    let tmp2 = TempDir::new().unwrap();
    let d2 = RpcDispatcher::new(
        RedbEventStore::open(tmp2.path().join("d38_g2.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock,
    );
    let n2 = rpc(
        &d2,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s2" }),
    )
    .result
    .unwrap();
    let mut rev2 = n2["session_rev"].as_u64().unwrap();
    let f2 = rpc(
        &d2,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": "s2", "input": "窓を閉めます" }),
    )
    .result
    .unwrap();
    rev2 = f2["session_rev"].as_u64().unwrap();
    let h_lesson = rpc(
        &d2,
        &auth,
        3,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": "s2" }),
    )
    .result
    .unwrap();
    rev2 = h_lesson["session_rev"].as_u64().unwrap();
    let h_gloss_after = rpc(
        &d2,
        &auth,
        4,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": "s2" }),
    )
    .result
    .unwrap();
    assert_eq!(h_gloss_after["hint_text"], "Next part: telling.");
}
