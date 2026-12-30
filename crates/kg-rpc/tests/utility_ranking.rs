#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::{
    EditionRef, FixtureKind, JlptBand, LpId, LpKind, PromptId, Seed, VocabItemId, VocabQuizKind,
};
use kg_core::{PromptCatalog, PromptSpec, SlotSpec, SlotVariant, VocabCatalog, VocabItemSpec};
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, FixedClock, JSONRPC_VERSION, JsonRpcRequest,
    METHOD_ATTEMPT_SUBMIT, METHOD_SESSION_NEXT, METHOD_SESSION_SET_MODE, RpcDispatcher,
    SessionEngine, parse_preview_pack_bytes,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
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

fn build_pack_with_utilities(
    reverse_catalog: bool,
    lp_utilities: Option<Value>,
    prereq_for_item3: Option<&str>,
) -> Vec<u8> {
    let make_item = |idx: usize, host: &str, prereq: Option<&str>| {
        let prompt_id = format!("st:util.item{idx}/intro");
        let lp_id = format!("lp:util.item{idx}");
        let full_surface = format!("{host}が");
        let prereq_any_of: Vec<Vec<String>> =
            prereq.map(|p| vec![vec![p.to_owned()]]).unwrap_or_default();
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
            "prereq_any_of": prereq_any_of,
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
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    let mut items = vec![
        make_item(1, "あいう", None),
        make_item(2, "かきく", None),
        make_item(3, "さしす", prereq_for_item3),
    ];
    if reverse_catalog {
        items.reverse();
    }

    let mut doc = json!({
        "schema": "kotogram-dev-preview/v1",
        "edition_id": "unratified",
        "rubric_eligible": false,
        "author": "test-author",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Your turn",
            "so_far": "So far",
            "more_needed": "[more]",
            "placed": "Placed.",
            "not_placed": "Not placed.",
            "duplicate": "Dup.",
            "bind": "Bind.",
            "register_mismatch": "Reg.",
            "order": "Order.",
            "complete": "Complete.",
            "hint": "Hint",
            "answer": "Answer",
            "challenge": "Challenge",
            "actions": "Actions",
            "continue": "Continue",
            "stop": "Stop",
            "again": "Again",
            "saved": "Saved.",
            "review": "Review"
        },
        "items": items
    });
    if let Some(utils) = lp_utilities {
        doc["lp_utilities"] = utils;
    }
    serde_json::to_vec(&doc).unwrap()
}

fn call<E: SessionEngine, C: Clock>(
    dispatcher: &RpcDispatcher<RedbEventStore, E, C>,
    auth: &AuthContext,
    id: u64,
    method: &str,
    params: Value,
) -> Value {
    dispatcher
        .handle_request(
            auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(id)),
                method: method.to_owned(),
                params: Some(params),
            },
        )
        .result
        .expect("RPC result")
}

#[test]
fn higher_utility_eligible_lp_wins_regardless_of_catalog_order_and_seed() {
    let utils = json!({
        "lp:util.item1": 0.25,
        "lp:util.item2": 0.95,
        "lp:util.item3": 0.45
    });

    for reverse in [false, true] {
        for seed in [0_u64, 1, 2, 7] {
            let bytes = build_pack_with_utilities(reverse, Some(utils.clone()), None);
            let loaded = parse_preview_pack_bytes(&bytes).unwrap();
            let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded, seed).unwrap();
            let d = RpcDispatcher::new(
                RedbEventStore::in_memory().unwrap(),
                engine,
                FixedClock::new(1_700_000_000_000),
            );
            let auth = AuthContext::new("util-order");

            let next = call(
                &d,
                &auth,
                1,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
            );
            let prac = call(
                &d,
                &auth,
                2,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": next["session_rev"],
                    "session_id": "s1"
                }),
            );
            assert_eq!(
                prac["prompt"]["prompt"], "Prompt 2",
                "reverse={reverse}, seed={seed}: highest-utility LP must be chosen first"
            );
        }
    }
}

#[test]
fn aged_new_utility_uses_real_unlocked_at_across_virtual_time() {
    // At t0:
    // - item1 (utility 0.65) and item2 (utility 0.45) are eligible.
    // - item3 (utility 0.80) has prereq item1, so it is LOCKED at t0.
    // Turn 1 picks item1 (0.65 > 0.45).
    // If item1 completes at t0 + 115 days, item3 unlocks at t0 + 115 days!
    // At t0 + 116 days:
    // - item2 has been waiting since t0 (wait_days = 116 -> multiplier = 1 + 0.5*(116/30) = 2.933),
    //   so aged utility(item2) = 0.45 * 2.933 = 1.320!
    // - item3 has been waiting 1 day (multiplier = 1.0167),
    //   so aged utility(item3) = 0.80 * 1.0167 = 0.813!
    // Therefore real `unlocked_at` makes long-waiting item2 beat newly-unlocked item3!
    // Contrast: if item1 completes at t0 + 1 min (so both item2 & item3 waited ~116 days),
    // then aged utility(item3) = 0.80 * 2.933 = 2.347 > 1.320, so item3 beats item2!
    let utils = json!({
        "lp:util.item1": 0.65,
        "lp:util.item2": 0.45,
        "lp:util.item3": 0.80
    });
    let bytes = build_pack_with_utilities(false, Some(utils), Some("lp:util.item1"));
    let loaded = parse_preview_pack_bytes(&bytes).unwrap();

    let next_new_prompt = |d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
                           auth: &AuthContext,
                           rev: &mut u64,
                           id_seq: &mut u64|
     -> String {
        for _ in 0..8 {
            let nxt = call(
                d,
                auth,
                *id_seq,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": *rev, "session_id": "s1" }),
            );
            *id_seq += 1;
            *rev = nxt["session_rev"].as_u64().unwrap();
            if nxt["deal_mode"] == "teach" {
                let prac = call(
                    d,
                    auth,
                    *id_seq,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": *rev, "session_id": "s1" }),
                );
                *id_seq += 1;
                *rev = prac["session_rev"].as_u64().unwrap();
                return prac["prompt"]["prompt"].as_str().unwrap().to_owned();
            }
            let prompt_str = nxt["prompt"]["prompt"].as_str().unwrap();
            let ans = match prompt_str {
                "Prompt 1" => "あいうが。",
                "Prompt 2" => "かきくが。",
                "Prompt 3" => "さしすが。",
                other => panic!("unexpected prompt {other}"),
            };
            let close = call(
                d,
                auth,
                *id_seq,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": *rev,
                    "session_id": "s1",
                    "input": ans
                }),
            );
            *id_seq += 1;
            *rev = close["session_rev"].as_u64().unwrap();
        }
        panic!("did not reach IntroduceNew teach card within 8 turns");
    };

    // Case A: item1 completes late (t0 + 115 days) -> item2 beats newly unlocked item3 at t0 + 116 days.
    {
        let clock = TestClock::new(1_700_000_000_000);
        let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap();
        let d = RpcDispatcher::new(RedbEventStore::in_memory().unwrap(), engine, clock.clone());
        let auth = AuthContext::new("age-late");
        let mut rev = 0_u64;
        let mut id_seq = 1_u64;

        let p1 = next_new_prompt(&d, &auth, &mut rev, &mut id_seq);
        assert_eq!(p1, "Prompt 1");

        clock.advance_ms(115 * 86_400_000);
        let c1 = call(
            &d,
            &auth,
            id_seq,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "あいうが。"
            }),
        );
        id_seq += 1;
        rev = c1["session_rev"].as_u64().unwrap();
        assert_eq!(c1["completed"], true);

        clock.advance_ms(86_400_000);
        let p2 = next_new_prompt(&d, &auth, &mut rev, &mut id_seq);
        assert_eq!(
            p2, "Prompt 2",
            "long-waiting item2 (116d) must beat newly-unlocked item3 (1d)"
        );
    }

    // Case B: item1 completes early (t0 + 1 min) -> at t0 + 116 days both waited ~116d, so item3 (0.80) beats item2 (0.45).
    {
        let clock = TestClock::new(1_700_000_000_000);
        let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded, 0).unwrap();
        let d = RpcDispatcher::new(RedbEventStore::in_memory().unwrap(), engine, clock.clone());
        let auth = AuthContext::new("age-early");
        let mut rev = 0_u64;
        let mut id_seq = 1_u64;

        let p1 = next_new_prompt(&d, &auth, &mut rev, &mut id_seq);
        assert_eq!(p1, "Prompt 1");
        clock.advance_ms(60_000);
        let c1 = call(
            &d,
            &auth,
            id_seq,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "あいうが。"
            }),
        );
        id_seq += 1;
        rev = c1["session_rev"].as_u64().unwrap();
        assert_eq!(c1["completed"], true);

        clock.advance_ms(116 * 86_400_000);
        let p2 = next_new_prompt(&d, &auth, &mut rev, &mut id_seq);
        assert_eq!(
            p2, "Prompt 3",
            "when both item2 and item3 waited ~116d, higher-utility item3 must beat item2"
        );
    }
}

#[test]
fn legacy_pack_without_lp_utilities_and_standalone_vocab_utility_work_cleanly() {
    // 1. Legacy pack omitting `lp_utilities` falls back cleanly to 1.0 + anchor_order tie-breaker.
    let legacy_bytes = build_pack_with_utilities(false, None, None);
    let legacy_loaded = parse_preview_pack_bytes(&legacy_bytes).unwrap();
    let legacy_engine = CoreSessionEngine::from_preview_pack_with_seed(legacy_loaded, 1).unwrap();
    let d_legacy = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        legacy_engine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("legacy-fallback");
    let n1 = call(
        &d_legacy,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    );
    let p1 = call(
        &d_legacy,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": n1["session_rev"],
            "session_id": "s1"
        }),
    );
    // With len=3 and seed=1 -> shift=1 -> rot_idx(item1)=2, rot_idx(item2)=0, rot_idx(item3)=1 -> item2 wins tie.
    assert_eq!(p1["prompt"]["prompt"], "Prompt 2");

    // 2. Non-pack catalog + standalone vocab with explicit `with_lp_utilities` picks higher-utility vocab item.
    let make_prompt = |pid: &str, lp: &str, tok: &str| PromptSpec {
        prompt_id: PromptId::new(pid).unwrap(),
        fixture_kind: FixtureKind::SymbolicFixture,
        rubric_points_eligible: false,
        band: JlptBand::N5,
        anchor_lp: LpId::new(lp).unwrap(),
        prompt_token: pid.to_owned(),
        required_register: None,
        slots: vec![SlotSpec {
            slot_id: "s0".to_owned(),
            label: "s0".to_owned(),
            hint_cues: Vec::new(),
            variants: vec![SlotVariant {
                accepted_token: tok.to_owned(),
                display_token: tok.to_owned(),
                register: None,
                probed_lps: vec![LpId::new(lp).unwrap()],
            }],
        }],
    };
    let make_vocab = |vid: &str, lp: &str, cue: &str, ans: &str| VocabItemSpec {
        vocab_item_id: VocabItemId::new(vid).unwrap(),
        lp_id: LpId::new(lp).unwrap(),
        lp_kind: LpKind::LexemeSense,
        fixture_kind: FixtureKind::SymbolicFixture,
        rubric_points_eligible: false,
        band: JlptBand::N5,
        quiz_kind: VocabQuizKind::MeaningToSurface,
        prompt_token: cue.to_owned(),
        required_register: None,
        accepted_surfaces: vec![ans.to_owned()],
        canonical_display: ans.to_owned(),
        canonical_reading: None,
        accepted_readings: vec![ans.to_owned()],
        hint_cues: vec!["HINT".to_owned()],
        confusables: Vec::new(),
        is_holdout: false,
        is_root: true,
        is_tail: false,
    };
    let catalog = PromptCatalog {
        prompts: vec![
            make_prompt("p1", "sym.lp.g.1", "tok1"),
            make_prompt("p2", "sym.lp.g.2", "tok2"),
        ],
    };
    let vocab_catalog = VocabCatalog {
        items: vec![
            make_vocab("sym.v.low", "sym.lp.v.low", "CUE_LOW", "ans_low"),
            make_vocab("sym.v.high", "sym.lp.v.high", "CUE_HIGH", "ans_high"),
        ],
    };
    let utilities = BTreeMap::from([
        ("sym.lp.v.low".to_owned(), 0.20),
        ("sym.lp.v.high".to_owned(), 0.90),
    ]);
    let engine = CoreSessionEngine::new(catalog, EditionRef::unratified(), Seed(0))
        .unwrap()
        .with_vocab_catalog(vocab_catalog)
        .with_lp_utilities(utilities);
    let d_vocab = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );
    let set_mode = call(
        &d_vocab,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "sv",
            "activity_mode": "vocab_standalone"
        }),
    );
    let next_v = call(
        &d_vocab,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": set_mode["session_rev"],
            "session_id": "sv"
        }),
    );
    assert_eq!(next_v["prompt"]["cue_code"], "CUE_HIGH");
}
