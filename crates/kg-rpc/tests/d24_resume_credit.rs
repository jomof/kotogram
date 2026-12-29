#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::path::Path;

use kg_contracts::{EditionRef, Seed, StudyActivityMode};
use kg_core::{PromptCatalog, symbolic_smoke_catalog};
use kg_grade::{
    ASSISTED_PARTIAL_CREDIT_BPS, FULL_ONE_SHOT_CREDIT_BPS, ITERATIVE_PARTIAL_CREDIT_BPS,
};
use kg_rpc::{
    AuthContext, CoreSessionEngine, FixedClock, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT, METHOD_PLACEMENT_START, METHOD_SESSION_HINT,
    METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE, PREVIEW_PACK_SCHEMA,
    RpcDispatcher, SessionEngine, SymbolicFixtureEngine,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

fn rpc<E: SessionEngine>(
    d: &RpcDispatcher<RedbEventStore, E, FixedClock>,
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

fn romaji_converter(raw: &str) -> String {
    match raw.trim() {
        "mizuk" => "みずk".to_owned(),
        other => other.to_owned(),
    }
}

fn build_d24_test_pack() -> Vec<u8> {
    let items: Vec<Value> = (1..=4)
        .map(|idx| {
            let prompt_id = format!("st:d24.item{idx}/intro");
            let lp_id = format!("lp:d24.item{idx}");
            json!({
                "id": prompt_id,
                "target_lp": lp_id,
                "role": "intro",
                "band": "N5",
                "explanation": format!("Explanation {idx}."),
                "example": "水を飲みました。",
                "target_surface": "水を",
                "example_ja": "水を飲みました。",
                "example_reading": "みずをのみました。",
                "example_en": "I drank water.",
                "prompt": format!("Prompt {idx}"),
                "support": ["みず (water)"],
                "hint": "drink: nomu",
                "answer": "水を飲みました。",
                "answer_ruby": [{ "text": "水を飲みました。" }],
                "answer_glosses": [{ "surface": "水を飲みました", "gloss": "drank water" }],
                "slot_ruby": {
                    "水を": [{ "text": "水", "reading": "みず" }, { "text": "を" }],
                    "飲みました": [{ "text": "飲", "reading": "の" }, { "text": "みました" }]
                },
                "slot_host_partials": [],
                "sentence_alternatives": [],
                "near_miss_hints": {
                    "s0": { "水は": "Use を for the direct object." }
                },
                "lattice": {
                    "lattice_id": format!("preview:{prompt_id}"),
                    "is_symbolic_fixture": false,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": [lp_id]
                    },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "s0",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "＿＿",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": format!("r_{idx}_0"),
                                    "accepted_surfaces": ["みずを", "水を"],
                                    "canonical_display": "水を",
                                    "probed_lps": []
                                },
                                {
                                    "id": format!("r_{idx}_0_nm"),
                                    "accepted_surfaces": ["みずは", "水は"],
                                    "canonical_display": "水は",
                                    "is_contrast_near_miss": true,
                                    "contrast_failed_lps": [lp_id],
                                    "contrast_code": "wa_vs_wo"
                                }
                            ]
                        },
                        {
                            "id": "s1",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "＿＿",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": format!("r_{idx}_1"),
                                    "accepted_surfaces": ["のみました", "飲みました"],
                                    "canonical_display": "飲みました",
                                    "register": "polite",
                                    "probed_lps": [lp_id]
                                },
                                {
                                    "id": format!("r_{idx}_1_cas"),
                                    "accepted_surfaces": ["のんだ", "飲んだ"],
                                    "canonical_display": "飲んだ",
                                    "register": "casual",
                                    "probed_lps": []
                                }
                            ]
                        }
                    ],
                    "ordering": [{ "before": "s0", "after": "s1" }],
                    "lp_bindings": []
                }
            })
        })
        .collect();

    let vocab_items = json!([
        {
            "vocab_item_id": "voc:d24.water",
            "lp_id": "lp:d24.v_water",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "water",
            "canonical_display": "水",
            "canonical_reading": "みず",
            "accepted_surfaces": ["水", "みず"],
            "accepted_readings": ["みず"],
            "hint_cues": ["mi..."],
            "confusables": [
                {
                    "sibling_lp_id": "lp:d24.v_hot_water",
                    "relation": "semantic_contrast",
                    "accepted_surfaces": ["おゆ"]
                }
            ]
        },
        {
            "vocab_item_id": "voc:d24.tea",
            "lp_id": "lp:d24.v_tea",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "tea",
            "canonical_display": "茶",
            "canonical_reading": "ちゃ",
            "accepted_surfaces": ["茶", "ちゃ"],
            "accepted_readings": ["ちゃ"],
            "hint_cues": ["cha..."],
            "confusables": []
        }
    ]);

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d24-test",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "...",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Already placed",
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
    }))
    .unwrap()
}

fn open_pack_dispatcher(
    db_path: &Path,
    pack_bytes: &[u8],
) -> RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock> {
    let store = RedbEventStore::open(db_path).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(pack_bytes)
        .unwrap()
        .with_input_converter(romaji_converter);
    RpcDispatcher::new(store, engine, FixedClock::new(1_700_000_000_000))
}

fn resume_credit_bps(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    auth: &AuthContext,
    id: u64,
    session_id: &str,
) -> Option<u64> {
    let res = rpc(
        d,
        auth,
        id,
        METHOD_SESSION_RESUME,
        json!({ "session_id": session_id }),
    )
    .result
    .unwrap();
    res["active_prompt"]["current_credit_bps"].as_u64()
}

#[test]
fn sentence_resume_current_credit_bps_matches_closing_credit_across_all_paths() {
    let tmp = TempDir::new().unwrap();
    let pack = build_d24_test_pack();
    let auth = AuthContext::new("d24-sentence");

    enum Step<'a> {
        BeginPractice,
        Submit(&'a str, u64),
        Apply(&'a str, u64),
        Hint(u64),
    }

    let scenarios: Vec<(&str, Vec<Step<'_>>, &str, u64)> = vec![
        (
            "one_shot",
            vec![],
            "みずをのみました",
            u64::from(FULL_ONE_SHOT_CREDIT_BPS),
        ),
        (
            "unfinished_then_one_shot",
            vec![Step::Submit("mizuk", FULL_ONE_SHOT_CREDIT_BPS as u64)],
            "みずをのみました",
            u64::from(FULL_ONE_SHOT_CREDIT_BPS),
        ),
        (
            "empty_then_one_shot",
            vec![Step::Submit("   ", FULL_ONE_SHOT_CREDIT_BPS as u64)],
            "みずをのみました",
            u64::from(FULL_ONE_SHOT_CREDIT_BPS),
        ),
        (
            "partial_then_rest",
            vec![Step::Submit("みずを", ITERATIVE_PARTIAL_CREDIT_BPS as u64)],
            "のみました",
            u64::from(ITERATIVE_PARTIAL_CREDIT_BPS),
        ),
        (
            "partial_repeat_then_rest",
            vec![
                Step::Submit("みずを", ITERATIVE_PARTIAL_CREDIT_BPS as u64),
                Step::Submit("みずを", ITERATIVE_PARTIAL_CREDIT_BPS as u64),
            ],
            "のみました",
            u64::from(ITERATIVE_PARTIAL_CREDIT_BPS),
        ),
        (
            "lone_particle_then_rest",
            vec![Step::Submit("を", ITERATIVE_PARTIAL_CREDIT_BPS as u64)],
            "みずをのみました",
            u64::from(ITERATIVE_PARTIAL_CREDIT_BPS),
        ),
        (
            "unmatched_miss_then_rest",
            vec![Step::Submit("ねこ", ASSISTED_PARTIAL_CREDIT_BPS as u64)],
            "みずをのみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "near_miss_then_rest",
            vec![Step::Submit("みずは", ASSISTED_PARTIAL_CREDIT_BPS as u64)],
            "みずをのみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "register_mismatch_then_rest",
            vec![Step::Submit("のんだ", ASSISTED_PARTIAL_CREDIT_BPS as u64)],
            "みずをのみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "ordering_violation_then_rest",
            vec![Step::Submit(
                "のみましたみずを",
                ASSISTED_PARTIAL_CREDIT_BPS as u64,
            )],
            "みずをのみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "part_then_miss_then_rest",
            vec![
                Step::Submit("みずを", ITERATIVE_PARTIAL_CREDIT_BPS as u64),
                Step::Submit("ねこ", ASSISTED_PARTIAL_CREDIT_BPS as u64),
            ],
            "のみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "miss_then_part_then_rest",
            vec![
                Step::Submit("ねこ", ASSISTED_PARTIAL_CREDIT_BPS as u64),
                Step::Submit("みずを", ASSISTED_PARTIAL_CREDIT_BPS as u64),
            ],
            "のみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "hint_then_rest",
            vec![
                Step::BeginPractice,
                Step::Hint(ASSISTED_PARTIAL_CREDIT_BPS as u64),
            ],
            "みずをのみました",
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "one_shot_via_attempt_apply_before_submit",
            vec![Step::Apply(
                "みずをのみました",
                FULL_ONE_SHOT_CREDIT_BPS as u64,
            )],
            "みずをのみました",
            u64::from(FULL_ONE_SHOT_CREDIT_BPS),
        ),
    ];

    for (idx, (name, steps, final_input, expected_close_bps)) in scenarios.into_iter().enumerate() {
        let db_path = tmp.path().join(format!("sent_{idx}.redb"));
        let d = open_pack_dispatcher(&db_path, &pack);
        let mut rev = 0u64;
        let mut id = 1u64;

        let mode = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "activity_mode": StudyActivityMode::SentenceProduction,
            }),
        )
        .result
        .unwrap();
        rev = mode["session_rev"].as_u64().unwrap();
        id += 1;

        let next = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "mode": "practice",
            }),
        )
        .result
        .unwrap();
        rev = next["session_rev"].as_u64().unwrap();
        id += 1;

        // Fresh prompt (Teach or Practice) starts at 10000 on resume.
        assert_eq!(
            resume_credit_bps(&d, &auth, id, "s1"),
            Some(u64::from(FULL_ONE_SHOT_CREDIT_BPS)),
            "{name}: fresh resume credit"
        );
        id += 1;

        let mut last_bps;
        for step in steps {
            match step {
                Step::BeginPractice => {
                    let out = rpc(
                        &d,
                        &auth,
                        id,
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s1",
                        }),
                    )
                    .result
                    .unwrap();
                    rev = out["session_rev"].as_u64().unwrap();
                    id += 1;
                    last_bps = u64::from(FULL_ONE_SHOT_CREDIT_BPS);
                }
                Step::Submit(inp, want_bps) => {
                    let out = rpc(
                        &d,
                        &auth,
                        id,
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s1",
                            "input": inp,
                        }),
                    )
                    .result
                    .unwrap();
                    rev = out["session_rev"].as_u64().unwrap();
                    id += 1;
                    last_bps = want_bps;
                }
                Step::Apply(inp, want_bps) => {
                    let out = rpc(
                        &d,
                        &auth,
                        id,
                        METHOD_ATTEMPT_APPLY,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s1",
                            "input": inp,
                        }),
                    )
                    .result
                    .unwrap();
                    rev = out["session_rev"].as_u64().unwrap();
                    id += 1;
                    last_bps = want_bps;
                }
                Step::Hint(want_bps) => {
                    let out = rpc(
                        &d,
                        &auth,
                        id,
                        METHOD_SESSION_HINT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s1",
                        }),
                    )
                    .result
                    .unwrap();
                    rev = out["session_rev"].as_u64().unwrap();
                    id += 1;
                    last_bps = want_bps;
                }
            }
            assert_eq!(
                resume_credit_bps(&d, &auth, id, "s1"),
                Some(last_bps),
                "{name}: in-memory resume credit"
            );
            id += 1;
        }

        // Cold reopen from disk must preserve exact current_credit_bps.
        drop(d);
        let d_reopened = open_pack_dispatcher(&db_path, &pack);
        assert_eq!(
            resume_credit_bps(&d_reopened, &auth, id, "s1"),
            Some(expected_close_bps),
            "{name}: cold reopen resume credit must match closing credit"
        );
        id += 1;

        let closed = rpc(
            &d_reopened,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": final_input,
            }),
        )
        .result
        .unwrap();
        assert_eq!(closed["completed"], true, "{name}: must complete");
        assert_eq!(
            closed["credit_bps"].as_u64(),
            Some(expected_close_bps),
            "{name}: closing credit_bps"
        );
    }
}

#[test]
fn vocab_resume_current_credit_bps_matches_closing_score_across_all_paths() {
    let tmp = TempDir::new().unwrap();
    let pack = build_d24_test_pack();
    let auth = AuthContext::new("d24-vocab");

    enum VocabStep<'a> {
        Submit(&'a str, u64),
        Hint(u64),
    }

    let scenarios: Vec<(&str, Vec<VocabStep<'_>>, u64)> = vec![
        ("one_shot", vec![], u64::from(FULL_ONE_SHOT_CREDIT_BPS)),
        (
            "lone_particle_no_penalty",
            vec![VocabStep::Submit("を", FULL_ONE_SHOT_CREDIT_BPS as u64)],
            u64::from(FULL_ONE_SHOT_CREDIT_BPS),
        ),
        (
            "unfinished_no_penalty",
            vec![VocabStep::Submit("mizuk", FULL_ONE_SHOT_CREDIT_BPS as u64)],
            u64::from(FULL_ONE_SHOT_CREDIT_BPS),
        ),
        (
            "recall_error",
            vec![VocabStep::Submit(
                "ねこ",
                ASSISTED_PARTIAL_CREDIT_BPS as u64,
            )],
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "confusable_near_miss",
            vec![VocabStep::Submit(
                "おゆ",
                ASSISTED_PARTIAL_CREDIT_BPS as u64,
            )],
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
        (
            "hint",
            vec![VocabStep::Hint(ASSISTED_PARTIAL_CREDIT_BPS as u64)],
            u64::from(ASSISTED_PARTIAL_CREDIT_BPS),
        ),
    ];

    for (idx, (name, steps, expected_close_bps)) in scenarios.into_iter().enumerate() {
        let db_path = tmp.path().join(format!("vocab_{idx}.redb"));
        let d = open_pack_dispatcher(&db_path, &pack);
        let mut rev = 0u64;
        let mut id = 1u64;

        let mode = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "activity_mode": StudyActivityMode::VocabStandalone,
            }),
        )
        .result
        .unwrap();
        rev = mode["session_rev"].as_u64().unwrap();
        id += 1;

        let next = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "mode": "practice",
            }),
        )
        .result
        .unwrap();
        rev = next["session_rev"].as_u64().unwrap();
        id += 1;

        let answer = match next["prompt"]["cue_code"].as_str().unwrap() {
            "water" => "みず",
            "tea" => "ちゃ",
            other => panic!("unexpected vocab cue {other}"),
        };

        assert_eq!(
            resume_credit_bps(&d, &auth, id, "s1"),
            Some(u64::from(FULL_ONE_SHOT_CREDIT_BPS)),
            "{name}: fresh vocab resume credit"
        );
        id += 1;

        for step in steps {
            let want_bps = match step {
                VocabStep::Submit(inp, bps) => {
                    let out = rpc(
                        &d,
                        &auth,
                        id,
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s1",
                            "input": inp,
                        }),
                    )
                    .result
                    .unwrap();
                    rev = out["session_rev"].as_u64().unwrap();
                    id += 1;
                    bps
                }
                VocabStep::Hint(bps) => {
                    let out = rpc(
                        &d,
                        &auth,
                        id,
                        METHOD_SESSION_HINT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s1",
                        }),
                    )
                    .result
                    .unwrap();
                    rev = out["session_rev"].as_u64().unwrap();
                    id += 1;
                    bps
                }
            };
            assert_eq!(
                resume_credit_bps(&d, &auth, id, "s1"),
                Some(want_bps),
                "{name}: vocab resume credit after step"
            );
            id += 1;
        }

        drop(d);
        let d_reopened = open_pack_dispatcher(&db_path, &pack);
        assert_eq!(
            resume_credit_bps(&d_reopened, &auth, id, "s1"),
            Some(expected_close_bps),
            "{name}: cold reopen vocab credit"
        );
        id += 1;

        let closed = rpc(
            &d_reopened,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": answer,
            }),
        )
        .result
        .unwrap();
        assert_eq!(closed["completed"], true, "{name}: vocab must complete");
        assert_eq!(
            closed["score_delta"].as_u64().unwrap() * 1000,
            expected_close_bps,
            "{name}: vocab closing score_delta * 1000 must equal current_credit_bps"
        );
    }
}

#[test]
fn placement_omits_current_credit_bps_even_after_partial_or_miss() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("placement.redb");
    let d = open_pack_dispatcher(&db_path, &build_d24_test_pack());
    let auth = AuthContext::new("d24-placement");

    let started = rpc(
        &d,
        &auth,
        1,
        METHOD_PLACEMENT_START,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
        }),
    )
    .result
    .unwrap();
    let mut rev = started["session_rev"].as_u64().unwrap();

    let res1 = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert!(res1["active_prompt"].is_object());
    assert!(
        res1["active_prompt"].get("current_credit_bps").is_none(),
        "placement active_prompt must omit current_credit_bps: {res1}"
    );

    // If placement dealt a sentence item, partial fill keeps it open and still omits current_credit_bps.
    if res1["active_prompt"]["activity_channel"] == "sentence_production" {
        let part = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "みずを",
            }),
        )
        .result
        .unwrap();
        rev = part["session_rev"].as_u64().unwrap();
        let res_part = rpc(
            &d,
            &auth,
            4,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert!(
            res_part["active_prompt"]
                .get("current_credit_bps")
                .is_none(),
            "placement active_prompt must omit current_credit_bps after partial: {res_part}"
        );
    }

    let _miss = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": "ねこ",
        }),
    )
    .result
    .unwrap();

    let res2 = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    if res2["active_prompt"].is_object() {
        assert!(
            res2["active_prompt"].get("current_credit_bps").is_none(),
            "placement active_prompt must omit current_credit_bps after miss: {res2}"
        );
    }
}

#[test]
fn symbolic_engine_vocab_resume_exposes_current_credit_bps_and_symbolic_lone_fragment_stays_10000()
{
    // 1. SymbolicFixtureEngine vocab resume reports 10000 -> 5000 on error.
    let d_sym = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        SymbolicFixtureEngine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("sym-d24");
    let m = rpc(
        &d_sym,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::VocabStandalone,
        }),
    )
    .result
    .unwrap();
    let rev = m["session_rev"].as_u64().unwrap();
    let n = rpc(
        &d_sym,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "mode": "practice",
        }),
    )
    .result
    .unwrap();
    let rev = n["session_rev"].as_u64().unwrap();
    let r1 = rpc(
        &d_sym,
        &auth,
        3,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        r1["active_prompt"]["current_credit_bps"].as_u64(),
        Some(u64::from(FULL_ONE_SHOT_CREDIT_BPS))
    );
    let err = rpc(
        &d_sym,
        &auth,
        4,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": "wrong_vocab",
        }),
    )
    .result
    .unwrap();
    assert_eq!(err["completed"], false);
    let r2 = rpc(
        &d_sym,
        &auth,
        5,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        r2["active_prompt"]["current_credit_bps"].as_u64(),
        Some(u64::from(ASSISTED_PARTIAL_CREDIT_BPS))
    );

    // 2. Non-pack symbolic fixture sentence with sym_frag_ lone fragment keeps 10000 credit.
    let catalog: PromptCatalog = symbolic_smoke_catalog();
    let d_core = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::new(catalog, EditionRef::unratified(), Seed(42)).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let n2 = rpc(
        &d_core,
        &auth,
        10,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "mode": "practice",
        }),
    )
    .result
    .unwrap();
    let rev2 = n2["session_rev"].as_u64().unwrap();
    let frag = rpc(
        &d_core,
        &auth,
        11,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev2,
            "session_id": "s1",
            "input": "sym_frag_wa",
        }),
    )
    .result
    .unwrap();
    assert_eq!(frag["feedback_code"], "REJECT_LONE_FRAGMENT");
    let r_sym = rpc(
        &d_core,
        &auth,
        12,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        r_sym["active_prompt"]["current_credit_bps"].as_u64(),
        Some(u64::from(FULL_ONE_SHOT_CREDIT_BPS))
    );
}
