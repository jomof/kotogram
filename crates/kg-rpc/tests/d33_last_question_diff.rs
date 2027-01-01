#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT,
    METHOD_SESSION_NEXT, METHOD_SESSION_SET_MODE, RpcDispatcher, SessionEngine,
    parse_preview_pack_bytes,
};
use kg_store::{EventStore, LearnerEventPayload, RedbEventStore};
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

fn build_d33_pack() -> Vec<u8> {
    let make_single_item = |id: &str, lp: &str, host: &str, particle: &str, prompt_en: &str| {
        let full = format!("{host}{particle}");
        let alt = format!("{host}なら");
        let nm = format!("{host}は");
        json!({
            "id": id,
            "target_lp": lp,
            "role": "intro",
            "band": "N5",
            "explanation": format!("Explanation for {lp}"),
            "example": format!("{full}。"),
            "target_surface": full,
            "example_ja": format!("{full}。"),
            "example_reading": full,
            "example_en": prompt_en,
            "prompt": prompt_en,
            "support": [format!("{host} (support)")],
            "support_lps": [],
            "prereq_lps": [],
            "hint": "Use the particle",
            "answer": format!("{full}。"),
            "answer_ruby": [{ "text": format!("{full}。") }],
            "answer_glosses": [{ "surface": full, "gloss": prompt_en }],
            "slot_ruby": { full.clone(): [{ "text": full }] },
            "slot_host_partials": [
                { "slot_id": "s0", "host_surfaces": [host], "host_display": host }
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
                        "realizations": [
                            {
                                "id": format!("r_{lp}_ok"),
                                "accepted_surfaces": [full],
                                "canonical_display": full,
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
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    // Multi-LP item: probes both support LP `lp:d33.sup` (slot 0) and target LP `lp:d33.tgt` (slot 1).
    let multi_item = json!({
        "id": "st:d33.multi/practice",
        "target_lp": "lp:d33.tgt",
        "role": "practice",
        "band": "N5",
        "explanation": "Combine support and target",
        "example": "あいがうを。",
        "target_surface": "うを",
        "example_ja": "あいがうを。",
        "example_reading": "あいがうを",
        "example_en": "Combine A and B.",
        "prompt": "Translate multi-LP sentence",
        "support": ["あい"],
        "support_lps": ["lp:d33.sup"],
        "prereq_lps": ["lp:d33.sup", "lp:d33.tgt"],
        "hint": "Use が then を",
        "answer": "あいがうを。",
        "answer_ruby": [{ "text": "あいがうを。" }],
        "answer_glosses": [
            { "surface": "あいが", "gloss": "sup" },
            { "surface": "うを", "gloss": "tgt" }
        ],
        "slot_ruby": {
            "あいが": [{ "text": "あいが" }],
            "うを": [{ "text": "うを" }]
        },
        "slot_host_partials": [
            { "slot_id": "s0", "host_surfaces": ["あい"], "host_display": "あい" },
            { "slot_id": "s1", "host_surfaces": ["う"], "host_display": "う" }
        ],
        "lattice": {
            "lattice_id": "preview:st:d33.multi/practice",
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
                            "id": "r_sup_ok",
                            "accepted_surfaces": ["あいが"],
                            "canonical_display": "あいが",
                            "probed_lps": ["lp:d33.sup"]
                        },
                        {
                            "id": "r_sup_nm",
                            "accepted_surfaces": ["あいは"],
                            "canonical_display": "あいは",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:d33.sup"],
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
                            "id": "r_tgt_ok",
                            "accepted_surfaces": ["うを"],
                            "canonical_display": "うを",
                            "probed_lps": ["lp:d33.tgt"]
                        },
                        {
                            "id": "r_tgt_nm",
                            "accepted_surfaces": ["うは"],
                            "canonical_display": "うは",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:d33.tgt"],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }
            ],
            "ordering": [],
            "lp_bindings": []
        }
    });

    let items = vec![
        make_single_item(
            "st:d33.sup/intro",
            "lp:d33.sup",
            "あい",
            "が",
            "Prompt support",
        ),
        make_single_item(
            "st:d33.tgt/intro",
            "lp:d33.tgt",
            "う",
            "を",
            "Prompt target",
        ),
        multi_item,
    ];

    let vocab_items = json!([
        {
            "vocab_item_id": "voc:d33.mizu",
            "lp_id": "lp:lex.d33.mizu",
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
            "vocab_item_id": "voc:d33.sup",
            "lp_id": "lp:d33.sup",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "love",
            "accepted_surfaces": ["愛", "あい"],
            "canonical_display": "愛",
            "canonical_reading": "あい",
            "accepted_readings": ["あい"],
            "hint_cues": ["starts with a"]
        }
    ]);

    let pack = json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "d33-test",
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

fn answer_for_deal(deal: &Value) -> &'static str {
    let prompt = deal["prompt"]["prompt"]
        .as_str()
        .or_else(|| deal["prompt"]["cue_code"].as_str())
        .unwrap_or("");
    match prompt {
        "Prompt support" => "あいが",
        "Prompt target" => "うを",
        "Translate multi-LP sentence" => "あいがうを",
        "water" => "みず",
        "love" => "あい",
        other => panic!("unexpected prompt in d33 test: {other} ({deal})"),
    }
}

#[test]
fn d33_last_question_diff_covers_multi_lp_lapse_vocab_exposure_only_and_reset() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("d33.redb");
    let loaded = parse_preview_pack_bytes(&build_d33_pack()).unwrap();
    let clock = TestClock::new(1_700_000_000_000);
    let auth = AuthContext::new("d33-user");
    let sid = "s-d33";

    let open_dispatcher = || {
        let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap();
        RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            clock.clone(),
        )
        .with_admin_inspector(true)
    };
    let d = open_dispatcher();

    // (e) Before first settled turn: last_question must be null.
    let insp0 = inspect(&d, &auth, 1, sid);
    assert_eq!(insp0["last_question"], Value::Null);

    let mut rev = 0u64;
    let mut rpc_id = 2u64;

    // Force sentence production mode so we test multi-LP sentence turns deterministically first.
    let set_sent = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "activity_mode": "sentence_production"
        }),
    )
    .result
    .unwrap();
    rev = set_sent["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    // Complete the first Teach turn and verify `introduced` + `assisted_or_hint` + `flat`.
    clock.advance_ms(180_000);
    let teach_deal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(teach_deal["deal_mode"], "teach");
    rev = teach_deal["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let begin = rpc(
        &d,
        &auth,
        rpc_id,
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
    rev = begin["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let teach_sub = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": answer_for_deal(&teach_deal)
        }),
    )
    .result
    .unwrap();
    assert_eq!(teach_sub["completed"], true);
    rev = teach_sub["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    // After Teach completion, the LP is "introduced" (not yet FSRS-tracked).
    let insp_after_teach = inspect(&d, &auth, rpc_id, sid);
    rpc_id += 1;
    let lq_teach = &insp_after_teach["last_question"];
    assert_eq!(lq_teach["srs_update_eligible"], true);
    assert_eq!(lq_teach["affected_lps"][0]["evidence"], "assisted_or_hint");
    assert_eq!(lq_teach["affected_lps"][0]["mastery_before"], "unseen");
    assert_eq!(lq_teach["affected_lps"][0]["mastery_after"], "introduced");
    assert_eq!(lq_teach["affected_lps"][0]["direction"], "flat");
    assert_eq!(
        lq_teach["affected_lps"][0]["stability_days_before"],
        Value::Null
    );
    assert_eq!(
        lq_teach["affected_lps"][0]["stability_days_after"],
        Value::Null
    );

    // Advance and complete intro/practice turns until both support and target LPs enter FSRS-7
    // and we hit the multi-LP item (`st:d33.multi/practice`).
    let mut saw_multi = false;
    for _ in 0..8 {
        clock.advance_ms(3 * DAY_MS);
        let deal = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        rev = deal["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        if deal["deal_mode"] == "teach" {
            let begin_step = rpc(
                &d,
                &auth,
                rpc_id,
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
            rev = begin_step["session_rev"].as_u64().unwrap();
            rpc_id += 1;
        }
        let prompt_txt = deal["prompt"]["prompt"].as_str().unwrap_or("");
        let ans = answer_for_deal(&deal);
        let sub = rpc(
            &d,
            &auth,
            rpc_id,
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
        assert_eq!(sub["completed"], true);
        rev = sub["session_rev"].as_u64().unwrap();
        rpc_id += 1;

        if prompt_txt == "Translate multi-LP sentence" {
            // (a) Clean one-shot multi-LP (`target` + `support`, `direction == "up"`).
            let insp_multi = inspect(&d, &auth, rpc_id, sid);
            rpc_id += 1;
            let lq = &insp_multi["last_question"];
            assert_eq!(lq["prompt_id"], "st:d33.multi/practice");
            assert_eq!(lq["prompt_en"], "Translate multi-LP sentence");
            assert_eq!(lq["activity_channel"], "sentence_production");
            assert_eq!(lq["outcome"], "clean_one_shot");
            assert_eq!(lq["credit_bps"], 10_000);
            assert!(lq["score_delta"].as_u64().unwrap() > 0);
            assert_eq!(lq["srs_update_eligible"], true);
            assert_eq!(lq["settled_at_ms"], clock.now());
            assert!(lq["level_before"]["level"].is_u64());
            assert!(lq["level_before"]["xp"].is_u64());
            assert!(lq["level_before"]["xp_to_next_level"].is_u64());
            assert!(lq["level_after"]["level"].is_u64());
            assert!(lq["level_after"]["xp"].is_u64());
            assert!(lq["level_after"]["xp_to_next_level"].is_u64());

            let lps = lq["affected_lps"].as_array().unwrap();
            assert_eq!(lps.len(), 2, "expected target + support LPs, got {lps:?}");
            assert_eq!(lps[0]["lp_id"], "lp:d33.tgt");
            assert_eq!(lps[0]["role"], "target");
            assert_eq!(lps[0]["track"], "production");
            assert_eq!(lps[0]["evidence"], "unaided_correct");
            assert_eq!(lps[0]["direction"], "up");
            assert_eq!(lps[0]["mastery_after"], "learning");
            assert!(lps[0]["stability_days_after"].as_f64().unwrap() > 0.0);
            if lps[0]["stability_days_before"].is_null() {
                assert_eq!(lps[0]["mastery_before"], "introduced");
                assert_eq!(lps[0]["stability_delta_days"], Value::Null);
            } else {
                assert!(lps[0]["stability_delta_days"].as_f64().unwrap() > 0.0);
            }

            assert_eq!(lps[1]["lp_id"], "lp:d33.sup");
            assert_eq!(lps[1]["role"], "support");
            assert_eq!(lps[1]["track"], "production");
            assert_eq!(lps[1]["evidence"], "unaided_correct");
            assert_eq!(lps[1]["direction"], "up");
            assert!(lps[1]["stability_days_after"].as_f64().unwrap() > 0.0);

            let effects = lq["side_effects"].as_array().unwrap();
            assert!(
                effects.iter().any(|s| {
                    s.as_str()
                        .is_some_and(|txt| txt.contains("24h standalone drill suppressed"))
                }),
                "expected 24h suppression side effect for vocab-backed support LP, got {effects:?}"
            );
            saw_multi = true;
            break;
        }
    }
    assert!(
        saw_multi,
        "expected multi-LP sentence to be dealt and completed"
    );

    // (d) Exposure-only (`srs_update_eligible == false`, `direction == "flat"`):
    // Deal immediately within 120s cooldown while no items are due -> EarlyConsolidation /
    // cooldown_refresh -> exposure-only!
    clock.advance_ms(5_000);
    let exp_deal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = exp_deal["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let exp_ans = answer_for_deal(&exp_deal);
    let exp_sub = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": exp_ans
        }),
    )
    .result
    .unwrap();
    assert_eq!(exp_sub["completed"], true);
    rev = exp_sub["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    let insp_exp = inspect(&d, &auth, rpc_id, sid);
    rpc_id += 1;
    let lq_exp = &insp_exp["last_question"];
    assert_eq!(lq_exp["srs_update_eligible"], false);
    for lp in lq_exp["affected_lps"].as_array().unwrap() {
        assert_eq!(lp["direction"], "flat");
        assert_eq!(lp["evidence"], "exposed_only");
        assert_eq!(lp["stability_days_before"], lp["stability_days_after"]);
        assert_eq!(lp["due_at_ms_before"], lp["due_at_ms_after"]);
    }
    assert!(
        lq_exp["side_effects"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.contains("Exposure only"))),
        "expected Exposure only side effect: {:?}",
        lq_exp["side_effects"]
    );

    // (b) Lapse (`direction == "down"`): advance 10 days so stability is high and items are due,
    // submit a wrong token first (UnaidedError), then complete with the right answer.
    clock.advance_ms(10 * DAY_MS);
    let lapse_deal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = lapse_deal["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let lapse_nm = match lapse_deal["prompt"]["prompt"].as_str().unwrap_or("") {
        "Prompt support" => "あいは",
        "Prompt target" | "Translate multi-LP sentence" => "うは",
        other => panic!("unexpected lapse prompt: {other}"),
    };
    let lapse_wrong = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": lapse_nm
        }),
    )
    .result
    .unwrap();
    assert_eq!(lapse_wrong["accepted"], false);
    assert_eq!(lapse_wrong["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    rev = lapse_wrong["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    let lapse_ans = answer_for_deal(&lapse_deal);
    let lapse_done = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": lapse_ans
        }),
    )
    .result
    .unwrap();
    assert_eq!(lapse_done["completed"], true);
    rev = lapse_done["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    let insp_lapse = inspect(&d, &auth, rpc_id, sid);
    rpc_id += 1;
    let lq_lapse = &insp_lapse["last_question"];
    assert_eq!(lq_lapse["outcome"], "assisted");
    assert_eq!(lq_lapse["credit_bps"], 5_000);
    let lapse_lps = lq_lapse["affected_lps"].as_array().unwrap();
    assert!(
        lapse_lps
            .iter()
            .any(|lp| lp["direction"] == "down" && lp["evidence"] == "unaided_error"),
        "expected at least one lapsed LP with direction=down, got {lapse_lps:?}"
    );
    for lp in lapse_lps.iter().filter(|lp| lp["direction"] == "down") {
        assert!(
            lp["stability_delta_days"].as_f64().unwrap() < 0.0,
            "expected negative stability delta on lapse: {lp}"
        );
    }

    // (c) Standalone vocab drill (`activity_channel == "vocab_standalone"`).
    let set_vocab = rpc(
        &d,
        &auth,
        rpc_id,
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
    rev = set_vocab["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    clock.advance_ms(2 * DAY_MS);
    let v_deal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(v_deal["activity_channel"], "vocab_standalone");
    rev = v_deal["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let v_ans = answer_for_deal(&v_deal);
    let v_sub = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": v_ans
        }),
    )
    .result
    .unwrap();
    assert_eq!(v_sub["completed"], true);
    rev = v_sub["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    let insp_vocab = inspect(&d, &auth, rpc_id, sid);
    rpc_id += 1;
    let lq_vocab = &insp_vocab["last_question"];
    assert_eq!(lq_vocab["activity_channel"], "vocab_standalone");
    assert_eq!(lq_vocab["outcome"], "clean_one_shot");
    assert_eq!(lq_vocab["score_delta"], 10);
    assert_eq!(lq_vocab["credit_bps"], 10_000);
    assert_eq!(lq_vocab["srs_update_eligible"], true);
    let v_lps = lq_vocab["affected_lps"].as_array().unwrap();
    assert_eq!(v_lps.len(), 1);
    assert_eq!(v_lps[0]["role"], "target");
    assert_eq!(v_lps[0]["track"], "standalone_vocab");
    assert_eq!(v_lps[0]["evidence"], "vocab_standalone_recall");
    assert_eq!(v_lps[0]["mastery_before"], "unseen");
    assert_eq!(v_lps[0]["mastery_after"], "learning");
    assert_eq!(v_lps[0]["direction"], "up");
    assert!(
        lq_vocab["side_effects"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.starts_with("Daily new goal "))),
        "expected Daily new goal side effect: {:?}",
        lq_vocab["side_effects"]
    );

    // Cold replay parity on a fresh dispatcher must match the live cached inspector bit-for-bit.
    let cold_d = open_dispatcher();
    let cold_insp = inspect(&cold_d, &auth, 900, sid);
    assert_eq!(insp_vocab, cold_insp);

    // Check move_on side effect ("Move on streak 1/2") on a sentence turn.
    let set_sent2 = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "activity_mode": "sentence_production"
        }),
    )
    .result
    .unwrap();
    rev = set_sent2["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    clock.advance_ms(DAY_MS);
    let mo_deal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = mo_deal["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let mo_prompt = mo_deal["prompt"]["prompt"].as_str().unwrap_or("");
    let off_input = match mo_prompt {
        "Prompt support" => "あいなら",
        "Prompt target" => "うなら",
        _ => "あいなら",
    };
    let off_sub = rpc(
        &d,
        &auth,
        rpc_id,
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
    rev = off_sub["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    if off_sub["feedback_code"] == "ACCEPTED_OFF_TARGET" {
        let mo_res = rpc(
            &d,
            &auth,
            rpc_id,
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
        assert_eq!(mo_res["status"], "moved_on");
        rev = mo_res["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        let insp_mo = inspect(&d, &auth, rpc_id, sid);
        rpc_id += 1;
        assert_eq!(insp_mo["last_question"]["outcome"], "moved_on");
        assert!(
            insp_mo["last_question"]["side_effects"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_str() == Some("Move on streak 1/2")),
            "expected Move on streak 1/2, got {:?}",
            insp_mo["last_question"]["side_effects"]
        );
    } else if off_sub["completed"] != true {
        let close_res = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
        rev = close_res["session_rev"].as_u64().unwrap();
        rpc_id += 1;
    }

    // D35 Lever 1 alignment: non-Teach pack give_up projects target LP to unaided_error (direction == "down")
    // while keeping untouched support LPs unobserved (direction == "flat").
    clock.advance_ms(3 * DAY_MS);
    let gu_deal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = gu_deal["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let gu_is_non_teach_or_reteach = gu_deal["deal_mode"] != "teach" || gu_deal["reteach"] == true;
    if gu_deal["deal_mode"] == "teach" {
        let begin_gu = rpc(
            &d,
            &auth,
            rpc_id,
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
        rev = begin_gu["session_rev"].as_u64().unwrap();
        rpc_id += 1;
    }
    let gu_res = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid
        }),
    )
    .result
    .unwrap();
    assert_eq!(gu_res["status"], "given_up");
    rpc_id += 1;
    let insp_gu = inspect(&d, &auth, rpc_id, sid);
    rpc_id += 1;
    let lq_gu = &insp_gu["last_question"];
    assert_eq!(lq_gu["outcome"], "given_up");
    let gu_lps = lq_gu["affected_lps"].as_array().unwrap();
    assert_eq!(gu_lps[0]["role"], "target");
    if lq_gu["srs_update_eligible"] == true && gu_is_non_teach_or_reteach {
        assert_eq!(gu_lps[0]["evidence"], "unaided_error");
        assert_eq!(gu_lps[0]["direction"], "down");
    } else {
        assert_eq!(gu_lps[0]["evidence"], "unobserved");
        assert_eq!(gu_lps[0]["direction"], "flat");
    }
    for sup in gu_lps.iter().filter(|lp| lp["role"] == "support") {
        assert_eq!(sup["evidence"], "unobserved");
        assert_eq!(sup["direction"], "flat");
    }
    let cold_gu = inspect(&open_dispatcher(), &auth, 901, sid);
    assert_eq!(insp_gu, cold_gu);

    // (e) After ProfileReset: last_question must return null cleanly.
    let current_rev = d.store().session_rev(&auth.profile_id, sid).unwrap();
    d.store()
        .commit_command(kg_store::CommitInput {
            profile_id: auth.profile_id.clone(),
            session_id: sid.to_owned(),
            request_id: Uuid::new_v4(),
            method: "profile.reset".to_owned(),
            request_hash: "reset".to_owned(),
            expected_session_rev: current_rev,
            server_timestamp_ms: clock.now(),
            content_edition: d.engine().content_edition().to_owned(),
            events: vec![LearnerEventPayload::ProfileReset {
                reason: "d33_reset".to_owned(),
            }],
            response_json: json!({ "reset": true }),
        })
        .unwrap();
    let insp_reset = inspect(&d, &auth, rpc_id, sid);
    assert_eq!(insp_reset["last_question"], Value::Null);
}

#[test]
fn d33_d36_target_part_reveal_tracks_unaided_error_diff() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("d33_d36.redb");
    let loaded = parse_preview_pack_bytes(&build_d33_pack()).unwrap();
    let clock = TestClock::new(1_700_000_000_000);
    let auth = AuthContext::new("d33-d36-user");
    let sid = "s-d33-d36";

    let open_dispatcher = || {
        let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap();
        RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            clock.clone(),
        )
        .with_admin_inspector(true)
    };
    let d = open_dispatcher();
    let mut rev = 0u64;
    let mut rpc_id = 1u64;

    let set_sent = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "activity_mode": "sentence_production"
        }),
    )
    .result
    .unwrap();
    rev = set_sent["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    // Teach + first clean Practice pass for both sentence LPs so each has positive FSRS stability.
    let mut reviewed_lps = std::collections::BTreeSet::new();
    for step in 0..8 {
        clock.advance_ms(if step < 2 { 180_000 } else { 2 * DAY_MS });
        let deal = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        rev = deal["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        if deal["deal_mode"] == "teach" {
            let begin = rpc(
                &d,
                &auth,
                rpc_id,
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
            rev = begin["session_rev"].as_u64().unwrap();
            rpc_id += 1;
        }
        let ans = answer_for_deal(&deal);
        let sub = rpc(
            &d,
            &auth,
            rpc_id,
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
        assert_eq!(sub["completed"], true);
        rev = sub["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        let insp = inspect(&d, &auth, rpc_id, sid);
        rpc_id += 1;
        if let Some(arr) = insp["last_question"]["affected_lps"].as_array() {
            for lp in arr {
                if lp["stability_days_after"].as_f64().is_some_and(|s| s > 0.0)
                    && let Some(id) = lp["lp_id"].as_str()
                {
                    reviewed_lps.insert(id.to_owned());
                }
            }
        }
        if reviewed_lps.contains("lp:d33.sup") && reviewed_lps.contains("lp:d33.tgt") {
            break;
        }
    }
    assert!(
        reviewed_lps.contains("lp:d33.sup") && reviewed_lps.contains("lp:d33.tgt"),
        "expected both sentence LPs to reach positive stability: {reviewed_lps:?}"
    );

    // 1. Climb all cues to reveal the target slot's Part on a due non-Teach turn, then complete.
    clock.advance_ms(3 * DAY_MS);
    let deal_comp = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = deal_comp["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    assert_ne!(deal_comp["deal_mode"], "teach");
    if deal_comp["prompt"]["prompt"] == "Translate multi-LP sentence" {
        let fill_sup = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": "あいが"
            }),
        )
        .result
        .unwrap();
        rev = fill_sup["session_rev"].as_u64().unwrap();
        rpc_id += 1;
    }

    let mut exhausted = false;
    for _ in 0..10 {
        let hint = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_HINT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
        rev = hint["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        if hint["hints_exhausted"] == true {
            exhausted = true;
            break;
        }
    }
    assert!(exhausted, "expected guidance cues to reach part reveal");

    let comp_input = if deal_comp["prompt"]["prompt"] == "Translate multi-LP sentence" {
        "うを"
    } else {
        answer_for_deal(&deal_comp)
    };
    let comp_sub = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid,
            "input": comp_input
        }),
    )
    .result
    .unwrap();
    assert_eq!(comp_sub["completed"], true);
    rev = comp_sub["session_rev"].as_u64().unwrap();
    rpc_id += 1;

    let insp_part_complete = inspect(&d, &auth, rpc_id, sid);
    rpc_id += 1;
    let lq_pc = &insp_part_complete["last_question"];
    let tgt_pc = &lq_pc["affected_lps"][0];
    assert_eq!(tgt_pc["role"], "target");
    assert_eq!(tgt_pc["evidence"], "unaided_error");
    assert_eq!(tgt_pc["direction"], "down");
    assert!(
        tgt_pc["stability_delta_days"].as_f64().unwrap() < 0.0,
        "expected negative stability delta on D36 part reveal completion, got {tgt_pc:?}"
    );
    assert_eq!(
        insp_part_complete,
        inspect(&open_dispatcher(), &auth, 950, sid)
    );

    // 2. Reveal target Part via D36 Nudge and then give up (Guard 1): last_question still shows
    // `unaided_error` + `down` with accurate pre-turn baseline vs post-lapse state.
    clock.advance_ms(3 * DAY_MS);
    let deal_gu = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = deal_gu["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    assert_ne!(deal_gu["deal_mode"], "teach");
    if deal_gu["prompt"]["prompt"] == "Translate multi-LP sentence" {
        let fill_sup = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": "あいが"
            }),
        )
        .result
        .unwrap();
        rev = fill_sup["session_rev"].as_u64().unwrap();
        rpc_id += 1;
    }

    for _ in 0..10 {
        let hint = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_HINT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid
            }),
        )
        .result
        .unwrap();
        rev = hint["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        if hint["hints_exhausted"] == true {
            break;
        }
    }

    let gu_res = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": sid
        }),
    )
    .result
    .unwrap();
    assert_eq!(gu_res["status"], "given_up");
    rpc_id += 1;

    let insp_part_gu = inspect(&d, &auth, rpc_id, sid);
    let lq_pg = &insp_part_gu["last_question"];
    assert_eq!(lq_pg["outcome"], "given_up");
    let tgt_pg = &lq_pg["affected_lps"][0];
    assert_eq!(tgt_pg["role"], "target");
    assert_eq!(tgt_pg["evidence"], "unaided_error");
    assert_eq!(tgt_pg["direction"], "down");
    assert!(
        tgt_pg["stability_delta_days"].as_f64().unwrap() < 0.0,
        "expected negative stability delta on D36 part reveal give_up, got {tgt_pg:?}"
    );
    assert_eq!(insp_part_gu, inspect(&open_dispatcher(), &auth, 951, sid));
}
