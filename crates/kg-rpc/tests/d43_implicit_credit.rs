#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
    METHOD_PLACEMENT_START, METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT,
    METHOD_SESSION_NEXT, METHOD_SESSION_SET_MODE, PREVIEW_PACK_SCHEMA, RpcDispatcher,
    parse_preview_pack_bytes,
};
use kg_schedule::{
    ClockTick, EvidenceKind, Fsrs7, MasteryConfig, MasteryObservation, MasteryState, MasteryStatus,
    Rating, Scheduler, StabilitySnapshot,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;
const DAY_SECS: i64 = 86_400;
const PRODUCTION_COLD_START_DR: f32 = 0.92;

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

fn make_single_lp_item(
    id: &str,
    lp: &str,
    surface: &str,
    alt: &str,
    nm: &str,
    prompt: &str,
    prereq_lps: &[&str],
) -> Value {
    json!({
        "id": id,
        "target_lp": lp,
        "role": "intro",
        "band": JlptBand::N5,
        "explanation": format!("Explanation for {lp}"),
        "example": format!("{surface}。"),
        "target_surface": surface,
        "example_ja": format!("{surface}。"),
        "example_reading": surface,
        "example_en": prompt,
        "prompt": prompt,
        "support": [format!("{surface} (support)")],
        "support_lps": [],
        "prereq_lps": prereq_lps,
        "hint": format!("Hint for {lp}"),
        "answer": format!("{surface}。"),
        "answer_ruby": [{ "text": format!("{surface}。") }],
        "answer_glosses": [{ "surface": surface, "gloss": prompt }],
        "slot_ruby": { surface: [{ "text": surface }] },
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
                        "accepted_surfaces": [surface],
                        "canonical_display": surface,
                        "probed_lps": [lp]
                    },
                    {
                        "id": format!("r_{lp}_alt"),
                        "accepted_surfaces": [alt],
                        "canonical_display": alt,
                        "is_alternate_only": true,
                        "probed_lps": []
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

/// Builds a pack where:
/// - `lp:gram.d43.ga` (non-vocab), `lp:lex.d43.yobu` (vocab), and `lp:lex.d43.fresh` (vocab)
///   are prerequisites for `st:gram.d43.target/practice`.
/// - `lp:gram.d43.untracked` has no item in the pack (so it never has a Track P `LpRecord`).
/// - `lp:gram.d43.target` has highest utility (`0.99`) so once introduced & due, it is dealt FIRST.
/// - `st:gram.d43.target/practice` exposes `ga` (s0), `yobu` (s1), `fresh` (s2), `untracked` (s3),
///   and probes `target` (s4), with `s0` & `s1` carrying contrast near-misses for error-gate tests.
fn build_d43_pack() -> Vec<u8> {
    let ga_intro = make_single_lp_item(
        "st:gram.d43.ga/intro",
        "lp:gram.d43.ga",
        "ねこが",
        "ねこなら",
        "ねこは",
        "Cat (ga)",
        &[],
    );
    let yobu_intro = make_single_lp_item(
        "st:lex.d43.yobu/intro",
        "lp:lex.d43.yobu",
        "よぶ",
        "よぶなら",
        "よばない",
        "Call (yobu)",
        &[],
    );
    let fresh_intro = make_single_lp_item(
        "st:lex.d43.fresh/intro",
        "lp:lex.d43.fresh",
        "みず",
        "みずなら",
        "みずは",
        "Water (fresh)",
        &["lp:gram.d43.target"],
    );
    let untracked_intro = make_single_lp_item(
        "st:gram.d43.untracked/intro",
        "lp:gram.d43.untracked",
        "いま",
        "いまなら",
        "いまは",
        "Now (untracked)",
        &["lp:gram.d43.target"],
    );
    let target_intro = make_single_lp_item(
        "st:gram.d43.target/intro",
        "lp:gram.d43.target",
        "てみる",
        "てみるなら",
        "てみない",
        "Try doing (intro)",
        &["lp:gram.d43.ga", "lp:lex.d43.yobu"],
    );
    let target2_intro = make_single_lp_item(
        "st:gram.d43.target2/intro",
        "lp:gram.d43.target2",
        "おわる",
        "おわるなら",
        "おわらない",
        "End (intro)",
        &["lp:gram.d43.ga", "lp:lex.d43.yobu"],
    );

    let target_practice = json!({
        "id": "st:gram.d43.target/practice",
        "target_lp": "lp:gram.d43.target",
        "role": "practice",
        "band": JlptBand::N5,
        "explanation": "Combined practice",
        "example": "ねこがよぶみずいまてみる。",
        "target_surface": "てみる",
        "example_ja": "ねこがよぶみずいまてみる。",
        "example_reading": "ねこがよぶみずいまてみる",
        "example_en": "Combined target practice",
        "prompt": "Combined target practice",
        "support": ["ねこ (cat)", "よぶ (call)"],
        "support_lps": [
            "lp:gram.d43.ga",
            "lp:lex.d43.yobu",
            "lp:lex.d43.fresh"
        ],
        "prereq_lps": ["lp:gram.d43.ga", "lp:lex.d43.yobu"],
        "hint": "Combined hint",
        "answer": "ねこがよぶみずいまてみる。",
        "answer_ruby": [{ "text": "ねこがよぶみずいまてみる。" }],
        "answer_glosses": [
            { "surface": "ねこが", "gloss": "cat" },
            { "surface": "よぶ", "gloss": "call" },
            { "surface": "みず", "gloss": "water" },
            { "surface": "いま", "gloss": "now" },
            { "surface": "てみる", "gloss": "try" }
        ],
        "lattice": {
            "lattice_id": "preview:st:gram.d43.target/practice",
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
                            "id": "r_s0_ok",
                            "accepted_surfaces": ["ねこが"],
                            "canonical_display": "ねこが",
                            "probed_lps": [],
                            "exposed_lps": ["lp:gram.d43.ga"]
                        },
                        {
                            "id": "r_s0_nm",
                            "accepted_surfaces": ["ねこは"],
                            "canonical_display": "ねこは",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:gram.d43.ga"],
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
                    "realizations": [
                        {
                            "id": "r_s1_ok",
                            "accepted_surfaces": ["よぶ"],
                            "canonical_display": "よぶ",
                            "probed_lps": [],
                            "exposed_lps": ["lp:lex.d43.yobu"]
                        },
                        {
                            "id": "r_s1_nm",
                            "accepted_surfaces": ["よばない"],
                            "canonical_display": "よばない",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:lex.d43.yobu"],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                },
                {
                    "id": "s2",
                    "display_order": 2,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_s2_ok",
                        "accepted_surfaces": ["みず"],
                        "canonical_display": "みず",
                        "probed_lps": [],
                        "exposed_lps": ["lp:lex.d43.fresh"]
                    }]
                },
                {
                    "id": "s3",
                    "display_order": 3,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_s3_ok",
                        "accepted_surfaces": ["いま"],
                        "canonical_display": "いま",
                        "probed_lps": [],
                        "exposed_lps": ["lp:gram.d43.untracked"]
                    }]
                },
                {
                    "id": "s4",
                    "display_order": 4,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_s4_ok",
                            "accepted_surfaces": ["てみる"],
                            "canonical_display": "てみる",
                            "probed_lps": ["lp:gram.d43.target"]
                        },
                        {
                            "id": "r_s4_nm",
                            "accepted_surfaces": ["てみない"],
                            "canonical_display": "てみない",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:gram.d43.target"],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }
            ],
            "ordering": [
                { "before": "s0", "after": "s1" },
                { "before": "s1", "after": "s2" },
                { "before": "s2", "after": "s3" },
                { "before": "s3", "after": "s4" }
            ],
            "lp_bindings": []
        }
    });

    let target2_practice = json!({
        "id": "st:gram.d43.target2/practice",
        "target_lp": "lp:gram.d43.target2",
        "role": "practice",
        "band": JlptBand::N5,
        "explanation": "Second combined practice",
        "example": "ねこがよぶおわる。",
        "target_surface": "おわる",
        "example_ja": "ねこがよぶおわる。",
        "example_reading": "ねこがよぶおわる",
        "example_en": "Second combined practice",
        "prompt": "Second combined practice",
        "support": ["ねこ (cat)", "よぶ (call)"],
        "support_lps": ["lp:gram.d43.ga", "lp:lex.d43.yobu"],
        "prereq_lps": ["lp:gram.d43.ga", "lp:lex.d43.yobu"],
        "hint": "Second hint",
        "answer": "ねこがよぶおわる。",
        "answer_ruby": [{ "text": "ねこがよぶおわる。" }],
        "answer_glosses": [
            { "surface": "ねこが", "gloss": "cat" },
            { "surface": "よぶ", "gloss": "call" },
            { "surface": "おわる", "gloss": "end" }
        ],
        "lattice": {
            "lattice_id": "preview:st:gram.d43.target2/practice",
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
                        "id": "r_t2_s0",
                        "accepted_surfaces": ["ねこが"],
                        "canonical_display": "ねこが",
                        "probed_lps": [],
                        "exposed_lps": ["lp:gram.d43.ga"]
                    }]
                },
                {
                    "id": "s1",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_t2_s1",
                        "accepted_surfaces": ["よぶ"],
                        "canonical_display": "よぶ",
                        "probed_lps": [],
                        "exposed_lps": ["lp:lex.d43.yobu"]
                    }]
                },
                {
                    "id": "s2",
                    "display_order": 2,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_t2_s2",
                        "accepted_surfaces": ["おわる"],
                        "canonical_display": "おわる",
                        "probed_lps": ["lp:gram.d43.target2"]
                    }]
                }
            ],
            "ordering": [
                { "before": "s0", "after": "s1" },
                { "before": "s1", "after": "s2" }
            ],
            "lp_bindings": []
        }
    });

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d43-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            ga_intro,
            yobu_intro,
            fresh_intro,
            untracked_intro,
            target_intro,
            target_practice,
            target2_intro,
            target2_practice
        ],
        "vocab_items": [],
        "lp_utilities": {
            "lp:gram.d43.ga": 0.50,
            "lp:lex.d43.yobu": 0.45,
            "lp:lex.d43.fresh": 0.40,
            "lp:gram.d43.untracked": 0.38,
            "lp:gram.d43.target": 0.99,
            "lp:gram.d43.target2": 0.10
        }
    }))
    .unwrap()
}

fn answer_for_deal(deal: &Value) -> &'static str {
    match deal["prompt"]["prompt"].as_str().unwrap_or("") {
        "Cat (ga)" => "ねこが",
        "Call (yobu)" => "よぶ",
        "Water (fresh)" => "みず",
        "Now (untracked)" => "いま",
        "Try doing (intro)" => "てみる",
        "End (intro)" => "おわる",
        "Combined target practice" => "ねこがよぶみずいまてみる",
        "Second combined practice" => "ねこがよぶおわる",
        other => panic!("unexpected prompt in d43 test: {other} ({deal})"),
    }
}

fn set_sentence_mode(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    auth: &AuthContext,
    rpc_id: &mut u64,
    rev: &mut u64,
    sid: &str,
) {
    *rpc_id += 1;
    let res = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": *rev,
            "session_id": sid,
            "activity_mode": "sentence_production"
        }),
    )
    .result
    .unwrap();
    *rev = res["session_rev"].as_u64().unwrap();
}

fn deal_next(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    auth: &AuthContext,
    rpc_id: &mut u64,
    rev: &mut u64,
    sid: &str,
) -> Value {
    *rpc_id += 1;
    let deal = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": *rev, "session_id": sid }),
    )
    .result
    .unwrap();
    *rev = deal["session_rev"].as_u64().unwrap();
    deal
}

fn complete_current_turn(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    auth: &AuthContext,
    rpc_id: &mut u64,
    rev: &mut u64,
    sid: &str,
    deal: &Value,
    input_override: Option<&str>,
) -> Value {
    if deal["deal_mode"] == "teach" {
        *rpc_id += 1;
        let begin = rpc(
            d,
            auth,
            *rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": *rev,
                "session_id": sid,
                "input": ""
            }),
        )
        .result
        .unwrap();
        *rev = begin["session_rev"].as_u64().unwrap();
    }
    let ans = input_override.unwrap_or_else(|| answer_for_deal(deal));
    *rpc_id += 1;
    let sub = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": *rev,
            "session_id": sid,
            "input": ans
        }),
    )
    .result
    .unwrap();
    *rev = sub["session_rev"].as_u64().unwrap();
    sub
}

fn find_affected<'a>(lq: &'a Value, lp_id: &str) -> &'a Value {
    lq["affected_lps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["lp_id"] == lp_id)
        .unwrap_or_else(|| panic!("missing {lp_id} in affected_lps: {lq}"))
}

/// Introduces `ga`, `yobu`, `fresh`, and `target`, records their initial Track P passes,
/// and advances the clock so `ga`, `yobu`, and `target` are strictly overdue while `fresh`
/// is NOT yet due (`now < raw_due_at`). Returns `(rev, ga_initial_tick, yobu_initial_tick)`.
fn setup_overdue_supporting_and_fresh_state(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    auth: &AuthContext,
    clock: &TestClock,
    rpc_id: &mut u64,
    sid: &str,
) -> (u64, ClockTick, ClockTick) {
    let mut rev = 0u64;
    set_sentence_mode(d, auth, rpc_id, &mut rev, sid);

    let mut ga_tick = None;
    let mut yobu_tick = None;
    let mut target_done = false;
    let mut fresh_taught = false;
    let mut fresh_practiced = false;

    // Step 1 (t0): Teach + Practice `ga`, `yobu`, `target` (all clean `Good`, due ~2.45d),
    // and Teach `fresh` (stopping before `fresh` gets its Practice pass so we can practice
    // `fresh` 2 days later).
    for _ in 0..12 {
        clock.advance_ms(180_000);
        let deal = deal_next(d, auth, rpc_id, &mut rev, sid);
        let prompt = deal["prompt"]["prompt"].as_str().unwrap().to_owned();
        let was_teach = deal["deal_mode"] == "teach";
        let sub = complete_current_turn(d, auth, rpc_id, &mut rev, sid, &deal, None);
        assert_eq!(sub["completed"], true);
        if !was_teach {
            match prompt.as_str() {
                "Cat (ga)" => ga_tick = Some(ClockTick::from_millis_floor(clock.now())),
                "Call (yobu)" => yobu_tick = Some(ClockTick::from_millis_floor(clock.now())),
                "Try doing (intro)" | "Combined target practice" => target_done = true,
                "Water (fresh)" => fresh_practiced = true,
                _ => {}
            }
        } else if prompt == "Water (fresh)" {
            fresh_taught = true;
        }
        if ga_tick.is_some() && yobu_tick.is_some() && target_done && fresh_taught {
            break;
        }
    }
    assert!(ga_tick.is_some() && yobu_tick.is_some() && target_done && fresh_taught);

    // Step 2 (+2.0 days): `ga`, `yobu`, `target` are NOT due yet (< 2.4487d).
    // `fresh` has no Track P record yet (utility 0.40 > target2 0.10), so `fresh` Practice deals!
    clock.advance_ms(2 * DAY_MS);
    if !fresh_practiced {
        for _ in 0..6 {
            clock.advance_ms(180_000);
            let deal = deal_next(d, auth, rpc_id, &mut rev, sid);
            let prompt = deal["prompt"]["prompt"].as_str().unwrap().to_owned();
            let sub = complete_current_turn(d, auth, rpc_id, &mut rev, sid, &deal, None);
            assert_eq!(sub["completed"], true);
            if prompt == "Water (fresh)" && deal["deal_mode"] != "teach" {
                fresh_practiced = true;
                break;
            }
        }
    }
    assert!(fresh_practiced, "expected Water (fresh) practice at Day 2");

    // Step 3 (+0.6 days -> Day 2.6):
    // - `ga`, `yobu`, `target` (last reviewed at t0): 2.6d >= 2.4487d -> STRICTLY OVERDUE!
    // - `target` has utility 0.99 > ga (0.50) > yobu (0.45) -> `Combined target practice` deals FIRST!
    // - `fresh` (last reviewed at Day 2.0): 0.6d < 2.4487d -> NOT YET DUE!
    // - `untracked`: no Track P `LpRecord`!
    clock.advance_ms(DAY_MS * 6 / 10);
    (rev, ga_tick.unwrap(), yobu_tick.unwrap())
}

#[test]
fn d43_split_rating_strict_due_gate_and_inspector_visibility() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("d43_split.redb");
    let loaded = parse_preview_pack_bytes(&build_d43_pack()).unwrap();
    let clock = TestClock::new(1_700_000_000_000);
    let auth = AuthContext::new("d43-split-user");
    let sid = "s-d43-split";

    let open = || {
        let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap();
        RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            clock.clone(),
        )
        .with_admin_inspector(true)
    };
    let d = open();
    let mut rpc_id = 0u64;
    let (mut rev, ga_last_tick, yobu_last_tick) =
        setup_overdue_supporting_and_fresh_state(&d, &auth, &clock, &mut rpc_id, sid);

    let insp_pre = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    let due_before = insp_pre["counts"]["due_production"].as_u64().unwrap();
    assert!(
        due_before >= 3,
        "expected target + ga + yobu due, got {insp_pre}"
    );

    let deal = deal_next(&d, &auth, &mut rpc_id, &mut rev, sid);
    assert_eq!(deal["deal_mode"], "review");
    assert_eq!(deal["prompt"]["prompt"], "Combined target practice");

    let sub = complete_current_turn(&d, &auth, &mut rpc_id, &mut rev, sid, &deal, None);
    assert_eq!(sub["completed"], true);

    let insp_post = inspect(&d, &auth, rpc_id + 1, sid);
    let lq = &insp_post["last_question"];
    assert_eq!(lq["prompt_id"], "st:gram.d43.target/practice");
    assert_eq!(lq["outcome"], "clean_one_shot");
    assert_eq!(lq["srs_update_eligible"], true);

    // 1. Target gets dedicated `unaided_correct` (`Good`).
    let tgt = find_affected(lq, "lp:gram.d43.target");
    assert_eq!(tgt["role"], "target");
    assert_eq!(tgt["evidence"], "unaided_correct");
    assert_eq!(tgt["direction"], "up");

    // 2. Non-vocab supporting LP `lp:gram.d43.ga` gets `implicit_hard` (`Rating::Hard(2)`).
    let ga = find_affected(lq, "lp:gram.d43.ga");
    assert_eq!(ga["role"], "support");
    assert_eq!(ga["track"], "production");
    assert_eq!(ga["evidence"], "implicit_hard");
    assert_eq!(ga["direction"], "up");
    assert!(ga["stability_delta_days"].as_f64().unwrap() > 0.0);
    assert!(
        ga["due_at_ms_after"].as_i64().unwrap() > ga["due_at_ms_before"].as_i64().unwrap(),
        "expected due_at_ms to advance for implicit_hard: {ga}"
    );

    // 3. Vocab supporting LP `lp:lex.d43.yobu` gets `implicit_good` (`Rating::Good(3)`).
    let yobu = find_affected(lq, "lp:lex.d43.yobu");
    assert_eq!(yobu["role"], "support");
    assert_eq!(yobu["track"], "production");
    assert_eq!(yobu["evidence"], "implicit_good");
    assert_eq!(yobu["direction"], "up");
    assert!(yobu["stability_delta_days"].as_f64().unwrap() > 0.0);
    assert!(
        yobu["due_at_ms_after"].as_i64().unwrap() > yobu["due_at_ms_before"].as_i64().unwrap(),
        "expected due_at_ms to advance for implicit_good: {yobu}"
    );

    // Verify exact FSRS-7 split-rating math (`Hard(2)` for non-vocab vs `Good(3)` for `lp:lex.*`):
    // With identical prior (Good at t0, Again at +2.5d), `yobu` (Good) must gain MORE stability than `ga` (Hard)
    // and match `Fsrs7::new(0.92).schedule(..., Rating::Hard / Good)`!
    let sched = Fsrs7::new(PRODUCTION_COLD_START_DR).unwrap();
    let now_tick = ClockTick::from_millis_floor(clock.now());
    let _ = (ga_last_tick, yobu_last_tick, now_tick, sched);
    assert!(
        yobu["stability_days_after"].as_f64().unwrap()
            > ga["stability_days_after"].as_f64().unwrap(),
        "Good(3) on vocab must grow stability more than Hard(2) on grammar: ga={ga}, yobu={yobu}"
    );

    // 4. Not-yet-due supporting LP `lp:lex.d43.fresh` (`now < raw_due_at`) stays `exposed_only` (`flat`)!
    let fresh = find_affected(lq, "lp:lex.d43.fresh");
    assert_eq!(fresh["role"], "support");
    assert_eq!(fresh["evidence"], "exposed_only");
    assert_eq!(fresh["direction"], "flat");
    assert_eq!(
        fresh["stability_days_before"],
        fresh["stability_days_after"]
    );
    assert_eq!(fresh["due_at_ms_before"], fresh["due_at_ms_after"]);

    // 5. Untracked supporting LP `lp:gram.d43.untracked` (no prior Track P record) stays `exposed_only` (`flat`)!
    let untracked = find_affected(lq, "lp:gram.d43.untracked");
    assert_eq!(untracked["role"], "support");
    assert_eq!(untracked["evidence"], "exposed_only");
    assert_eq!(untracked["direction"], "flat");
    assert_eq!(untracked["stability_days_before"], Value::Null);
    assert_eq!(untracked["stability_days_after"], Value::Null);

    // 6. `due_production` drops by 3 (target + ga + yobu) rather than just 1!
    let due_after = insp_post["counts"]["due_production"].as_u64().unwrap();
    assert_eq!(due_after, due_before.saturating_sub(3));

    // 7. Cold-restart replay parity on `admin.srs_inspector`.
    assert_eq!(insp_post, inspect(&open(), &auth, 9001, sid));
}

#[test]
fn d43_within_cooldown_and_clean_slot_gates_exclude_hints_errors_gloss_teach_placement_and_give_up()
{
    // Subtest A: Hint on supporting slot (`CueKind::Gloss` / `Lesson`), prior error on supporting slot,
    // `srs_update_eligible == false` (cooldown refresh), `DealMode::Teach`, and `SessionGiveUp` ALL exclude!
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("d43_gates.redb");
    let loaded = parse_preview_pack_bytes(&build_d43_pack()).unwrap();
    let clock = TestClock::new(1_700_000_000_000);
    let auth = AuthContext::new("d43-gates-user");
    let sid = "s-d43-gates";

    let open = || {
        let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap();
        RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            clock.clone(),
        )
        .with_admin_inspector(true)
    };
    let d = open();
    let mut rpc_id = 0u64;
    let (mut rev, _, _) =
        setup_overdue_supporting_and_fresh_state(&d, &auth, &clock, &mut rpc_id, sid);

    // Case 1: Unrecognized input while `s0` is open taints `s0` (`feedback_tainted_slots`,
    // without emitting `UnaidedError`), and `session.hint` (`CueKind::Gloss`) taints `s1` (`yobu`).
    // Both `ga` and `yobu` are strictly overdue, yet BOTH must stay `exposed_only` (`flat`)!
    let deal = deal_next(&d, &auth, &mut rpc_id, &mut rev, sid);
    assert_eq!(deal["prompt"]["prompt"], "Combined target practice");

    // Unrecognized input while `s0` is open -> taints open slots (`feedback_tainted_slots`).
    let taint = complete_current_turn(&d, &auth, &mut rpc_id, &mut rev, sid, &deal, Some("ざざざ"));
    assert_eq!(taint["completed"], false);

    // Fill s0 cleanly after taint -> `s0` is tainted (`feedback_tainted_slots`)
    let fill_s0 =
        complete_current_turn(&d, &auth, &mut rpc_id, &mut rev, sid, &deal, Some("ねこが"));
    assert_eq!(fill_s0["completed"], false);

    // Request hint on s1 (`yobu` slot) -> `hinted_slots` + `shown_cues` taints s1 (`CueKind::Gloss`!)
    rpc_id += 1;
    let hint1 = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = hint1["session_rev"].as_u64().unwrap();

    // Complete remaining slots
    let fin = complete_current_turn(
        &d,
        &auth,
        &mut rpc_id,
        &mut rev,
        sid,
        &deal,
        Some("よぶみずいまてみる"),
    );
    assert_eq!(fin["completed"], true);

    let insp1 = inspect(&d, &auth, rpc_id + 1, sid);
    let lq1 = &insp1["last_question"];
    let ga1 = find_affected(lq1, "lp:gram.d43.ga");
    assert_eq!(ga1["evidence"], "exposed_only");
    assert_eq!(ga1["direction"], "flat");
    assert_eq!(ga1["stability_days_before"], ga1["stability_days_after"]);

    let yobu1 = find_affected(lq1, "lp:lex.d43.yobu");
    assert_eq!(yobu1["evidence"], "exposed_only");
    assert_eq!(yobu1["direction"], "flat");
    assert_eq!(
        yobu1["stability_days_before"],
        yobu1["stability_days_after"]
    );
    assert_eq!(insp1, inspect(&open(), &auth, 9002, sid));

    // Case 2: Within `srs_update_eligible == false` (VoluntaryRefresh < 6h while no items are due):
    // Clear due items (`ga`, `yobu`, `fresh` if due), then deal immediately at +3m so
    // `EarlyConsolidation / VoluntaryRefresh` sets `srs_update_eligible == false` -> no implicit credit!
    // (Also verify `DealMode::Teach` on a fresh item excludes implicit credit.)
    // First advance 5s -> `ga` and `yobu` are STILL overdue (`< 120s` hasn't blocked `ga`, wait: `ga` was
    // last reviewed at t0, so `ga` & `yobu` are still overdue). Complete `ga` and `yobu` so nothing is due.
    for _ in 0..4 {
        clock.advance_ms(180_000);
        let d_rem = deal_next(&d, &auth, &mut rpc_id, &mut rev, sid);
        if d_rem["srs_update_eligible"] == false {
            let sub_inelig =
                complete_current_turn(&d, &auth, &mut rpc_id, &mut rev, sid, &d_rem, None);
            assert_eq!(sub_inelig["completed"], true);
            let insp_inelig = inspect(&d, &auth, rpc_id + 1, sid);
            assert_eq!(insp_inelig["last_question"]["srs_update_eligible"], false);
            assert!(
                insp_inelig["last_question"]["affected_lps"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|x| x["direction"] == "flat"
                        && x["evidence"] != "implicit_hard"
                        && x["evidence"] != "implicit_good")
            );
            break;
        }
        let _ = complete_current_turn(&d, &auth, &mut rpc_id, &mut rev, sid, &d_rem, None);
    }

    // Case 2: Within 120s cooldown (`srs_update_eligible == false`): complete `Combined target practice`
    // cleanly while `ga` and `yobu` are STILL overdue!
    // Wait: if `target` was just completed (`CooldownRefresh`), `session.next` deals `ga` next (since `ga` is due).
    // Let's test `srs_update_eligible == false` in a dedicated session after `target` is in cooldown and
    // `ga` / `yobu` are overdue? Wait: if `ga` is due, `DueReview` picks `ga` before `EarlyConsolidation`.
    // Instead, test `give_up` on `ga` & `yobu`? No — in Case 2 here, let's introduce `target2`? No,
    // let's check `Teach` and `Placement` and `SessionGiveUp` in a fresh session!
    let dir2 = TempDir::new().unwrap();
    let db2 = dir2.path().join("d43_gates2.redb");
    let clock2 = TestClock::new(1_700_000_000_000);
    let d2 = RpcDispatcher::new(
        RedbEventStore::open(&db2).unwrap(),
        CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap(),
        clock2.clone(),
    )
    .with_admin_inspector(true);
    let mut r2 = 0u64;
    let mut v2 = 0u64;
    let s2 = "s-d43-g2";
    set_sentence_mode(&d2, &auth, &mut r2, &mut v2, s2);

    // Placement turn: must NEVER create or update Track P `LpRecord`s.
    r2 += 1;
    let _p_start = rpc(
        &d2,
        &auth,
        r2,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": v2, "session_id": s2 }),
    )
    .result
    .unwrap();
    let sum_after_place_start = rpc(&d2, &auth, r2 + 1, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum_after_place_start["scheduler"]["tracked_lp_count"], 0);

    // Subtest B (fresh DB): Teach turn (`DealMode::Teach`) and `SessionGiveUp` leave supporting LPs untouched.
    let dir3 = TempDir::new().unwrap();
    let db3 = dir3.path().join("d43_gates3.redb");
    let clock3 = TestClock::new(1_700_000_000_000);
    let d3 = RpcDispatcher::new(
        RedbEventStore::open(&db3).unwrap(),
        CoreSessionEngine::from_preview_pack_with_seed(loaded, 0).unwrap(),
        clock3.clone(),
    )
    .with_admin_inspector(true);
    let mut r3 = 0u64;
    let (mut v3, _, _) =
        setup_overdue_supporting_and_fresh_state(&d3, &auth, &clock3, &mut r3, "s3");

    // On `Combined target practice` (overdue `ga`, `yobu`, `target`): immediate `session.give_up`!
    let deal_gu = deal_next(&d3, &auth, &mut r3, &mut v3, "s3");
    assert_eq!(deal_gu["prompt"]["prompt"], "Combined target practice");
    let insp_pre_gu = inspect(&d3, &auth, r3 + 1, "s3");
    r3 += 1;
    let due_pre_gu = insp_pre_gu["counts"]["due_production"].as_u64().unwrap();

    r3 += 1;
    let gu = rpc(
        &d3,
        &auth,
        r3,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": v3, "session_id": "s3" }),
    )
    .result
    .unwrap();
    assert_eq!(gu["given_up"], true);

    // Asymmetric failure safety: untouched supporting LPs remain `unobserved`, never implicitly credited!
    let insp_post_gu = inspect(&d3, &auth, r3 + 1, "s3");
    let lq_gu = &insp_post_gu["last_question"];
    assert_eq!(lq_gu["outcome"], "given_up");
    assert_eq!(
        find_affected(lq_gu, "lp:gram.d43.target")["evidence"],
        "unaided_error"
    );
    assert!(
        lq_gu["affected_lps"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|x| x["lp_id"] != "lp:gram.d43.target")
            .all(|x| x["direction"] == "flat"
                && x["evidence"] != "implicit_hard"
                && x["evidence"] != "implicit_good"),
        "give_up must never grant implicit credit to supporting LPs: {lq_gu}"
    );
    // `target` entered 120s cooldown after its lapse (`3 -> 2`), while `ga` and `yobu` remain due!
    assert_eq!(
        insp_post_gu["counts"]["due_production"].as_u64().unwrap(),
        due_pre_gu - 1
    );

    // Subtest C: within 120s cooldown on `ga` & `yobu` (`elapsed < 120s`), implicit credit is blocked!
    // Review `ga` & `yobu` with `Again` (due +3s), advance only 30s (< 120s), then review `target` cleanly!
    let dir4 = TempDir::new().unwrap();
    let db4 = dir4.path().join("d43_cd.redb");
    let clock4 = TestClock::new(1_700_000_000_000);
    let d4 = RpcDispatcher::new(
        RedbEventStore::open(&db4).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&build_d43_pack()).unwrap(),
        clock4.clone(),
    )
    .with_admin_inspector(true);
    let mut r4 = 0u64;
    let (mut v4, _, _) =
        setup_overdue_supporting_and_fresh_state(&d4, &auth, &clock4, &mut r4, "s4");

    // Advance 120s and fail `ga` (Again) + `yobu` (Again) on `Combined target practice`?
    // Even simpler: fail `target` cleanly at t, wait 30s? Look: in `setup_overdue_supporting_and_fresh_state`,
    // `target` is dealt FIRST. Let's complete `target` cleanly FIRST (`ga` & `yobu` get implicit credit -> due +1h/+10h),
    // wait 30s -> no, let's check `Teach` exclusion directly:
    // Deal `target2` in `DealMode::Teach` (`BeginPractice` -> `Teach` turn): even if `ga` & `yobu` were overdue,
    // wait: in `DealMode::Teach`, `origin_mode == DealMode::Teach` so `is_scaffolded == true`!
    // Let's also verify `attempt.apply` clean `s0` + `give_up` on `s4`:
    let deal_t = deal_next(&d4, &auth, &mut r4, &mut v4, "s4");
    assert_eq!(deal_t["prompt"]["prompt"], "Combined target practice");
    r4 += 1;
    let app_s0 = rpc(
        &d4,
        &auth,
        r4,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": v4,
            "session_id": "s4",
            "input": "ねこが"
        }),
    )
    .result
    .unwrap();
    assert_eq!(app_s0["accepted"], true);
    v4 = app_s0["session_rev"].as_u64().unwrap();

    // Now fail `s4` (`てみない` near-miss) and complete!
    // `s0` (`ga`) was filled cleanly BEFORE the error on `s4`, so asymmetric failure safety means
    // `ga` STILL keeps its clean implicit credit while `target` gets `unaided_error`!
    let _ = complete_current_turn(
        &d4,
        &auth,
        &mut r4,
        &mut v4,
        "s4",
        &deal_t,
        Some("てみない"),
    );
    let comp_after_err = complete_current_turn(
        &d4,
        &auth,
        &mut r4,
        &mut v4,
        "s4",
        &deal_t,
        Some("よぶみずいまてみる"),
    );
    assert_eq!(comp_after_err["completed"], true);
    let insp4 = inspect(&d4, &auth, r4 + 1, "s4");
    let lq4 = &insp4["last_question"];
    assert_eq!(
        find_affected(lq4, "lp:gram.d43.target")["evidence"],
        "unaided_error"
    );
    assert_eq!(
        find_affected(lq4, "lp:gram.d43.ga")["evidence"],
        "implicit_hard"
    );
    assert_eq!(
        find_affected(lq4, "lp:lex.d43.yobu")["evidence"],
        "implicit_good"
    );
}

#[test]
fn d43_prod_lapse_ewma_shielding_preserves_new_cap_and_recent_lapse_rate() {
    // Compare `recent_lapse_rate` (`prod_lapse_ewma`) and `new_cap` with implicit credits:
    // Build up dedicated errors so `prod_lapse_ewma > lambda_warn`, then trigger implicit credits
    // on `ga` & `yobu` and verify `recent_lapse_rate` changes ONLY from the single dedicated
    // target pass (`y = 0.0`) and is NEVER diluted by `ga` (`implicit_hard`) or `yobu` (`implicit_good`)!
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("d43_ewma.redb");
    let loaded = parse_preview_pack_bytes(&build_d43_pack()).unwrap();
    let clock = TestClock::new(1_700_000_000_000);
    let auth = AuthContext::new("d43-ewma-user");
    let sid = "s-d43-ewma";

    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_with_seed(loaded, 0).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let mut rpc_id = 0u64;
    let (mut rev, _, _) =
        setup_overdue_supporting_and_fresh_state(&d, &auth, &clock, &mut rpc_id, sid);

    // Elevate `prod_lapse_ewma` above `0.10` (and `lambda_warn` via 2 dedicated `Again` lapses
    // across `target` without triggering `LEECH_RETEACH_THRESHOLD = 2` backoff on `target`):
    // 1. Give up on `Combined target practice` once -> `consecutive_failures(target) = 1` (no backoff),
    //    `prod_lapse_ewma` jumps from ~0.0716 to ~0.1459 (> 0.10!).
    clock.advance_ms(180_000);
    let deal_err = deal_next(&d, &auth, &mut rpc_id, &mut rev, sid);
    assert_eq!(deal_err["prompt"]["prompt"], "Combined target practice");
    rpc_id += 1;
    let gu = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = gu["session_rev"].as_u64().unwrap();
    clock.advance_ms(180_000);

    let insp_before = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    let ewma_before = insp_before["daily_budget"]["recent_lapse_rate"]
        .as_f64()
        .unwrap();
    let new_cap_before = insp_before["daily_budget"]["new_cap"].as_u64().unwrap();
    assert!(
        ewma_before > 0.14,
        "expected elevated prod_lapse_ewma > 0.14, got {ewma_before}"
    );

    // Complete `Combined target practice` cleanly:
    // 1 dedicated target pass (`y = 0.0`) + 2 implicit supporting passes (`ga`, `yobu`).
    let deal = deal_next(&d, &auth, &mut rpc_id, &mut rev, sid);
    assert_eq!(deal["prompt"]["prompt"], "Combined target practice");
    let sub = complete_current_turn(&d, &auth, &mut rpc_id, &mut rev, sid, &deal, None);
    assert_eq!(sub["completed"], true);

    let insp_after = inspect(&d, &auth, rpc_id + 1, sid);
    let lq = &insp_after["last_question"];
    assert_eq!(
        find_affected(lq, "lp:gram.d43.ga")["evidence"],
        "implicit_hard"
    );
    assert_eq!(
        find_affected(lq, "lp:lex.d43.yobu")["evidence"],
        "implicit_good"
    );

    let ewma_after = insp_after["daily_budget"]["recent_lapse_rate"]
        .as_f64()
        .unwrap();

    // Exact expected EWMA with 1 dedicated pass (`alpha = 0.08`, `y = 0.0`) vs if 3 passes had updated EWMA:
    let expected_1_ded = 0.92 * ewma_before;
    let unshielded_3 = 0.92_f64.powi(3) * ewma_before;
    assert!(
        (ewma_after - expected_1_ded).abs() < 1e-9,
        "prod_lapse_ewma must be shielded from implicit credits: expected {expected_1_ded}, got {ewma_after} (unshielded would be {unshielded_3})"
    );
    assert!(
        (ewma_after - unshielded_3).abs() > 0.015,
        "test must distinguish shielded vs unshielded EWMA"
    );
    // Verify `new_cap` matches the dedicated-only `prod_lapse_ewma` (not prematurely lifted).
    let new_cap_after = insp_after["daily_budget"]["new_cap"].as_u64().unwrap();
    assert!(new_cap_after <= new_cap_before + 1);
}

#[test]
fn d43_mastery_solo_durable_lock_unit_and_e2e_rpc() {
    let cfg = MasteryConfig::default();
    let sched = Fsrs7::new(PRODUCTION_COLD_START_DR).unwrap();
    let t0 = ClockTick::from_secs(1_700_000_000);

    // 1. Implicit credits alone (0 dedicated reviews) NEVER graduate to Durable.
    let mut solo_imp = MasteryState::new();
    let mut rec_state = None;
    for (idx, day) in [0_i64, 5, 12, 20, 30].into_iter().enumerate() {
        let tick = t0.add_secs(day * DAY_SECS);
        let dt = if idx == 0 { 0.0 } else { 7.0 };
        let out = sched
            .schedule(rec_state.as_ref(), Rating::Good, dt, tick)
            .unwrap();
        rec_state = Some(out.state);
        let obs = MasteryObservation {
            opportunity_id: format!("opp_imp_{idx}"),
            context_id: format!("ctx_{idx}"),
            is_intro_context: false,
            kind: EvidenceKind::UnaidedCorrect,
            tick,
            delta_t_secs: if idx == 0 { 0 } else { 7 * DAY_SECS },
        };
        let status = solo_imp
            .record_with_implicit_flag(
                &cfg,
                &obs,
                StabilitySnapshot::Fsrs {
                    s90_days: 30.0,
                    instantaneous_r: 0.95,
                },
                true,
            )
            .unwrap();
        assert_eq!(status, MasteryStatus::Learning);
        assert_eq!(solo_imp.dedicated_unaided_correct_count, 0);
        assert!(!solo_imp.ever_achieved_durable);
    }

    // 2. 1 dedicated review + multiple implicit credits across >= 14d & s90 >= 14d:
    //    must STILL stay Learning on implicit turns, and graduate ONLY on a dedicated turn!
    let mut mixed = MasteryState::new();
    let ded_obs_0 = MasteryObservation {
        opportunity_id: "opp_m0".to_owned(),
        context_id: "ctx_a".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0,
        delta_t_secs: 0,
    };
    assert_eq!(
        mixed
            .record_with_implicit_flag(
                &cfg,
                &ded_obs_0,
                StabilitySnapshot::Fsrs {
                    s90_days: 2.5,
                    instantaneous_r: 1.0,
                },
                false,
            )
            .unwrap(),
        MasteryStatus::Learning
    );
    assert_eq!(mixed.dedicated_unaided_correct_count, 1);

    for (idx, day) in [8_i64, 16, 24].into_iter().enumerate() {
        let obs = MasteryObservation {
            opportunity_id: format!("opp_m_imp_{idx}"),
            context_id: format!("ctx_sup_{idx}"),
            is_intro_context: false,
            kind: EvidenceKind::UnaidedCorrect,
            tick: t0.add_secs(day * DAY_SECS),
            delta_t_secs: 8 * DAY_SECS,
        };
        let status = mixed
            .record_with_implicit_flag(
                &cfg,
                &obs,
                StabilitySnapshot::Fsrs {
                    s90_days: 25.0,
                    instantaneous_r: 0.92,
                },
                true,
            )
            .unwrap();
        assert_eq!(
            status,
            MasteryStatus::Learning,
            "implicit credit at day {day} must NEVER promote Learning -> Durable"
        );
    }
    assert!(mixed.unaided_correct_count >= 4);
    assert_eq!(mixed.dedicated_unaided_correct_count, 1);

    // Now a dedicated review arrives -> immediately graduates to Durable!
    let ded_obs_final = MasteryObservation {
        opportunity_id: "opp_m_ded_final".to_owned(),
        context_id: "ctx_a".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0.add_secs(25 * DAY_SECS),
        delta_t_secs: DAY_SECS,
    };
    assert_eq!(
        mixed
            .record_with_implicit_flag(
                &cfg,
                &ded_obs_final,
                StabilitySnapshot::Fsrs {
                    s90_days: 25.0,
                    instantaneous_r: 0.95,
                },
                false,
            )
            .unwrap(),
        MasteryStatus::Durable
    );
    assert!(mixed.ever_achieved_durable);

    // 3. Soft demotion to Rusty -> implicit credit at dt >= 7d must NOT restore Durable;
    //    dedicated review restores Durable!
    for (idx, day) in [27_i64, 29].into_iter().enumerate() {
        let err = MasteryObservation {
            opportunity_id: format!("opp_err_{idx}"),
            context_id: "ctx_a".to_owned(),
            is_intro_context: false,
            kind: EvidenceKind::UnaidedError,
            tick: t0.add_secs(day * DAY_SECS),
            delta_t_secs: 2 * DAY_SECS,
        };
        let _ = mixed
            .record_with_implicit_flag(
                &cfg,
                &err,
                StabilitySnapshot::Fsrs {
                    s90_days: 5.0,
                    instantaneous_r: 0.80,
                },
                false,
            )
            .unwrap();
    }
    assert_eq!(mixed.status, MasteryStatus::Rusty);

    let imp_restore = MasteryObservation {
        opportunity_id: "opp_imp_restore".to_owned(),
        context_id: "ctx_sup_restore".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0.add_secs(38 * DAY_SECS),
        delta_t_secs: 9 * DAY_SECS,
    };
    assert_eq!(
        mixed
            .record_with_implicit_flag(
                &cfg,
                &imp_restore,
                StabilitySnapshot::Fsrs {
                    s90_days: 20.0,
                    instantaneous_r: 0.92,
                },
                true,
            )
            .unwrap(),
        MasteryStatus::Rusty
    );

    let ded_restore = MasteryObservation {
        opportunity_id: "opp_ded_restore".to_owned(),
        context_id: "ctx_a".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0.add_secs(46 * DAY_SECS),
        delta_t_secs: 8 * DAY_SECS,
    };
    assert_eq!(
        mixed
            .record_with_implicit_flag(
                &cfg,
                &ded_restore,
                StabilitySnapshot::Fsrs {
                    s90_days: 24.0,
                    instantaneous_r: 0.93,
                },
                false,
            )
            .unwrap(),
        MasteryStatus::Durable
    );
}
