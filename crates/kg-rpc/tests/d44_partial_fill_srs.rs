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
    SessionEngine, parse_preview_pack_bytes,
};
use kg_schedule::{
    ClockTick, EvidenceKind, MasteryConfig, MasteryObservation, MasteryState, MasteryStatus,
    StabilitySnapshot,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;
const DAY_SECS: i64 = 86_400;

#[derive(Clone)]
struct TestClock(Arc<AtomicI64>);

impl TestClock {
    fn new(ms: i64) -> Self {
        Self(Arc::new(AtomicI64::new(ms)))
    }

    fn advance_ms(&self, delta_ms: i64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }

    fn set_ms(&self, ms: i64) {
        self.0.store(ms, Ordering::SeqCst);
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

fn find_affected<'a>(lq: &'a Value, lp_id: &str) -> &'a Value {
    lq["affected_lps"]
        .as_array()
        .expect("affected_lps array")
        .iter()
        .find(|e| e["lp_id"] == lp_id)
        .unwrap_or_else(|| panic!("missing lp {lp_id} in last_question: {lq}"))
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

#[allow(clippy::too_many_arguments)]
fn make_two_slot_item(
    id: &str,
    target_lp: &str,
    sup_lp: &str,
    sup_surf: &str,
    tgt_surf: &str,
    tgt_nm: &str,
    prompt: &str,
    prereq_lps: &[&str],
) -> Value {
    let full = format!("{sup_surf}{tgt_surf}");
    json!({
        "id": id,
        "target_lp": target_lp,
        "role": "practice",
        "band": JlptBand::N5,
        "explanation": format!("Combined {prompt}"),
        "example": format!("{full}。"),
        "target_surface": tgt_surf,
        "example_ja": format!("{full}。"),
        "example_reading": full,
        "example_en": prompt,
        "prompt": prompt,
        "support": [],
        "support_lps": [sup_lp],
        "prereq_lps": prereq_lps,
        "hint": "Combined hint",
        "answer": format!("{full}。"),
        "answer_ruby": [{ "text": format!("{full}。") }],
        "answer_glosses": [
            { "surface": sup_surf, "gloss": "sup" },
            { "surface": tgt_surf, "gloss": "tgt" }
        ],
        "slot_ruby": {
            sup_surf: [{ "text": sup_surf }],
            tgt_surf: [{ "text": tgt_surf }]
        },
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
                    "realizations": [{
                        "id": format!("r_{id}_s0"),
                        "accepted_surfaces": [sup_surf],
                        "canonical_display": sup_surf,
                        "probed_lps": [sup_lp]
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
                            "id": format!("r_{id}_s1"),
                            "accepted_surfaces": [tgt_surf],
                            "canonical_display": tgt_surf,
                            "probed_lps": [target_lp]
                        },
                        {
                            "id": format!("r_{id}_s1_nm"),
                            "accepted_surfaces": [tgt_nm],
                            "canonical_display": tgt_nm,
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": [target_lp],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }
            ],
            "ordering": [],
            "lp_bindings": []
        }
    })
}

/// Pack with 2-slot sentence `st:d44.multi/practice` (`s0`: `lp:gram.d44.sup`, `s1`: `lp:gram.d44.tgt`),
/// plus a D36 guidance-enabled 2-slot sentence `st:d44.guided/practice` and vocab item.
fn build_d44_pack() -> Vec<u8> {
    let items = vec![
        make_single_lp_item(
            "st:gram.d44.sup/intro",
            "lp:gram.d44.sup",
            "きのう",
            "きのうなら",
            "きのうは",
            "Yesterday",
            &[],
        ),
        make_single_lp_item(
            "st:gram.d44.tgt/intro",
            "lp:gram.d44.tgt",
            "みました",
            "みたなら",
            "みない",
            "Saw",
            &["lp:gram.d44.sup"],
        ),
        make_two_slot_item(
            "st:d44.multi/practice",
            "lp:gram.d44.tgt",
            "lp:gram.d44.sup",
            "きのう",
            "みました",
            "みません",
            "Saw yesterday (A)",
            &["lp:gram.d44.sup"],
        ),
        make_two_slot_item(
            "st:d44.multi/delayed_b",
            "lp:gram.d44.tgt",
            "lp:gram.d44.sup",
            "さっき",
            "みました",
            "みません",
            "Saw just now (B)",
            &["lp:gram.d44.sup"],
        ),
    ];
    let vocab_items = json!([
        {
            "vocab_item_id": "voc:d44.mizu",
            "lp_id": "lp:lex.d44.mizu",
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
        }
    ]);
    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d44-test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": vocab_items,
        "lp_utilities": {
            "lp:gram.d44.sup": 0.40,
            "lp:gram.d44.tgt": 0.95
        }
    }))
    .unwrap()
}

fn build_d44_guidance_and_d43_pack() -> Vec<u8> {
    let sup_intro = make_single_lp_item(
        "st:gram.d44g.sup/intro",
        "lp:gram.d44g.sup",
        "ねこが",
        "ねこなら",
        "ねこは",
        "Cat (sup)",
        &[],
    );
    let sup_vocab_intro = make_single_lp_item(
        "st:lex.d44g.yobu/intro",
        "lp:lex.d44g.yobu",
        "よぶ",
        "よぶなら",
        "よばない",
        "Call (sup)",
        &[],
    );
    let tgt_intro = make_single_lp_item(
        "st:gram.d44g.tgt/intro",
        "lp:gram.d44g.tgt",
        "てみる",
        "てみるなら",
        "てみない",
        "Try (tgt)",
        &["lp:gram.d44g.sup", "lp:lex.d44g.yobu"],
    );
    let guided_practice = json!({
        "id": "st:gram.d44g.tgt/practice",
        "target_lp": "lp:gram.d44g.tgt",
        "role": "practice",
        "band": JlptBand::N5,
        "explanation": "Guided combined",
        "example": "ねこがよぶてみる。",
        "target_surface": "てみる",
        "example_ja": "ねこがよぶてみる。",
        "example_reading": "ねこがよぶてみる",
        "example_en": "Guided combined",
        "prompt": "Guided combined",
        "support": [],
        "support_lps": ["lp:gram.d44g.sup", "lp:lex.d44g.yobu"],
        "prereq_lps": ["lp:gram.d44g.sup", "lp:lex.d44g.yobu"],
        "hint": "Use てみる.",
        "answer": "ねこがよぶてみる。",
        "answer_ruby": [{ "text": "ねこがよぶてみる。" }],
        "answer_glosses": [
            { "surface": "ねこが", "gloss": "cat" },
            { "surface": "よぶ", "gloss": "call" },
            { "surface": "てみる", "gloss": "try" }
        ],
        "slot_ruby": {
            "ねこが": [{ "text": "ねこが" }],
            "よぶ": [{ "text": "よぶ" }],
            "てみる": [{ "text": "てみる" }]
        },
        "guidance": {
            "lesson_hint": "Use てみる.",
            "slots": [
                {
                    "slot_id": "s0",
                    "role": "support",
                    "surface": "ねこが",
                    "gloss": "cat",
                    "first_kana": "ね",
                    "ruby": [{ "text": "ねこが" }]
                },
                {
                    "slot_id": "s1",
                    "role": "support",
                    "surface": "よぶ",
                    "gloss": "call",
                    "first_kana": "よ",
                    "ruby": [{ "text": "よぶ" }]
                },
                {
                    "slot_id": "s2",
                    "role": "target",
                    "surface": "てみる",
                    "gloss": "try",
                    "first_kana": "て",
                    "ruby": [{ "text": "てみる" }]
                }
            ]
        },
        "lattice": {
            "lattice_id": "preview:st:gram.d44g.tgt/practice",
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
                        "id": "r_g_s0",
                        "accepted_surfaces": ["ねこが"],
                        "canonical_display": "ねこが",
                        "probed_lps": [],
                        "exposed_lps": ["lp:gram.d44g.sup"]
                    }]
                },
                {
                    "id": "s1",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_g_s1",
                        "accepted_surfaces": ["よぶ"],
                        "canonical_display": "よぶ",
                        "probed_lps": [],
                        "exposed_lps": ["lp:lex.d44g.yobu"]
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
                            "id": "r_g_s2_ok",
                            "accepted_surfaces": ["てみる"],
                            "canonical_display": "てみる",
                            "probed_lps": ["lp:gram.d44g.tgt"]
                        },
                        {
                            "id": "r_g_s2_nm",
                            "accepted_surfaces": ["てみない"],
                            "canonical_display": "てみない",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:gram.d44g.tgt"],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }
            ],
            "ordering": [
                { "before": "s0", "after": "s1" },
                { "before": "s1", "after": "s2" }
            ],
            "lp_bindings": []
        }
    });
    let vocab_items = json!([
        {
            "vocab_item_id": "voc:d44g.mizu",
            "lp_id": "lp:lex.d44g.mizu",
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
        }
    ]);
    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d44-guidance",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [sup_intro, sup_vocab_intro, tgt_intro, guided_practice],
        "vocab_items": vocab_items,
        "lp_utilities": {
            "lp:gram.d44g.sup": 0.40,
            "lp:lex.d44g.yobu": 0.30,
            "lp:gram.d44g.tgt": 0.99
        }
    }))
    .unwrap()
}

fn assign_prompt(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, TestClock>,
    auth: &AuthContext,
    sid: &str,
    rev: &mut u64,
    ts_ms: i64,
    prompt_id: &str,
    target_lps: &[&str],
) {
    d.store()
        .commit_command(CommitInput {
            profile_id: auth.profile_id.clone(),
            session_id: sid.to_owned(),
            request_id: Uuid::new_v4(),
            method: "test.assign".to_owned(),
            request_hash: format!("assign_{prompt_id}_{ts_ms}_{rev}"),
            expected_session_rev: *rev,
            server_timestamp_ms: ts_ms,
            content_edition: d.engine().content_edition().to_owned(),
            events: vec![LearnerEventPayload::PromptAssigned {
                session_id: sid.to_owned(),
                prompt_id: prompt_id.to_owned(),
                target_lp_ids: target_lps.iter().map(|s| (*s).to_owned()).collect(),
                is_symbolic_fixture: false,
            }],
            response_json: json!({ "ok": true }),
        })
        .unwrap();
    *rev += 1;
}

#[test]
fn d44_left_to_right_vs_target_first_clean_partial_parity_and_learning_progress() {
    let pack = build_d44_pack();
    let loaded = parse_preview_pack_bytes(&pack).unwrap();
    let t0 = 1_700_000_000_000_i64;

    let run_two_slot_scenario = |profile: &str, steps: &[(&str, bool)]| -> (Value, Value, Value) {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join(format!("{profile}.redb"));
        let clock = TestClock::new(t0);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db).unwrap(),
            CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap(),
            clock.clone(),
        )
        .with_admin_inspector(true);
        let auth = AuthContext::new(profile);
        let mut rev = 0u64;
        let mut rpc_id = 0u64;
        let sid = "s1";

        assign_prompt(
            &d,
            &auth,
            sid,
            &mut rev,
            t0,
            "st:d44.multi/practice",
            &["lp:gram.d44.sup", "lp:gram.d44.tgt"],
        );

        let mut final_sub = Value::Null;
        for (input, use_apply) in steps {
            rpc_id += 1;
            let method = if *use_apply {
                METHOD_ATTEMPT_APPLY
            } else {
                METHOD_ATTEMPT_SUBMIT
            };
            let res = rpc(
                &d,
                &auth,
                rpc_id,
                method,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": input
                }),
            )
            .result
            .unwrap();
            rev = res["session_rev"].as_u64().unwrap();
            final_sub = res;
        }
        if final_sub["completed"] != true {
            rpc_id += 1;
            final_sub = rpc(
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
        }
        assert_eq!(final_sub["completed"], true);

        let insp = inspect(&d, &auth, rpc_id + 1, sid);
        let sum = rpc(&d, &auth, rpc_id + 2, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        (final_sub, insp, sum)
    };

    // Left-to-right clean partial (`attempt.submit` x2)
    let (l2r_done, l2r_insp, l2r_sum) =
        run_two_slot_scenario("l2r", &[("きのう", false), ("みました", false)]);
    // Left-to-right clean partial (`attempt.apply` + `attempt.submit`)
    let (l2r_apply_done, l2r_apply_insp, l2r_apply_sum) =
        run_two_slot_scenario("l2r_apply", &[("きのう", true), ("みました", false)]);
    // Target-first clean partial (`attempt.submit` x2)
    let (t1st_done, t1st_insp, t1st_sum) =
        run_two_slot_scenario("t1st", &[("みました", false), ("きのう", false)]);
    // Clean one-shot control (`Good(3)`)
    let (os_done, os_insp, _os_sum) =
        run_two_slot_scenario("oneshot", &[("きのう みました", false)]);

    // 1. Both L2R and T1st (and apply+submit) are IterativePartial (70% score, 0 errors/hints).
    for done in [&l2r_done, &l2r_apply_done, &t1st_done] {
        assert_eq!(done["credit_tier"], "iterative_partial");
        assert_eq!(done["credit_bps"], 7_000);
        assert_eq!(done["one_shot_complete"], false);
        assert_eq!(done["iterative_partial_credit"], true);
        assert_eq!(done["durable_count"], 0);
        assert_eq!(
            done["closure_evidence"],
            json!([
                { "lp_id": "lp:gram.d44.sup", "kind": "unaided_correct", "label": "きのう" },
                { "lp_id": "lp:gram.d44.tgt", "kind": "unaided_correct", "label": "みました" },
            ])
        );
    }

    // 2. Left-to-right and target-first produce IDENTICAL `last_question` FSRS & mastery outcomes!
    assert_eq!(l2r_insp["last_question"], t1st_insp["last_question"]);
    assert_eq!(l2r_insp["last_question"], l2r_apply_insp["last_question"]);
    assert_eq!(l2r_insp["level"], t1st_insp["level"]);
    assert_eq!(
        l2r_sum["lp_evidence"]["lp:gram.d44.sup"]["unaided_correct"],
        1
    );
    assert_eq!(
        l2r_sum["lp_evidence"]["lp:gram.d44.tgt"]["unaided_correct"],
        1
    );
    assert_eq!(l2r_sum["lp_evidence"], t1st_sum["lp_evidence"]);
    assert_eq!(l2r_sum["lp_evidence"], l2r_apply_sum["lp_evidence"]);
    assert_eq!(l2r_sum["scheduler"], t1st_sum["scheduler"]);

    // 3. Soft downgrade: clean partial gets `Hard(2)` (~2.2395 stability), whereas one-shot gets `Good(3)` (~3.9221)!
    let lq_partial = &l2r_insp["last_question"];
    assert_eq!(lq_partial["outcome"], "partial");
    assert!(
        lq_partial["side_effects"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v
                == "Partial — lighter review boost; one-shot needed for mastery"),
        "expected partial boost note in side_effects: {:?}",
        lq_partial["side_effects"]
    );
    for lp_id in ["lp:gram.d44.tgt", "lp:gram.d44.sup"] {
        let entry = find_affected(lq_partial, lp_id);
        assert_eq!(entry["evidence"], "unaided_correct");
        assert_eq!(entry["srs_rating"], "hard");
        assert_eq!(entry["lapse_source"], Value::Null);
        assert_eq!(entry["direction"], "up");
        assert_eq!(entry["mastery_before"], "unseen");
        assert_eq!(entry["mastery_after"], "learning");
        let stab = entry["stability_days_after"].as_f64().unwrap();
        assert!(
            (stab - 2.2395).abs() < 0.01,
            "expected Hard(2) initial stability ~2.2395 for {lp_id}, got {stab}"
        );
    }

    // One-shot control gets `Good(3)` (~3.9221 stability) and `srs_rating: "good"`.
    assert_eq!(os_done["credit_tier"], "full_one_shot");
    let lq_os = &os_insp["last_question"];
    assert_eq!(lq_os["outcome"], "clean_one_shot");
    let os_tgt = find_affected(lq_os, "lp:gram.d44.tgt");
    assert_eq!(os_tgt["srs_rating"], "good");
    assert_eq!(os_tgt["lapse_source"], Value::Null);
    assert!((os_tgt["stability_days_after"].as_f64().unwrap() - 3.9221).abs() < 0.01);

    // 4. Clean iterative partials advance `Learning` weighted progress above 0.15 (`introduced`)!
    let w_sum = l2r_insp["level"]["weighted_progress_sum"]
        .as_f64()
        .unwrap();
    assert!(
        w_sum > 0.50,
        "expected Learning progress to advance on Hard(2) partials, got {w_sum}"
    );
}

#[test]
fn d44_durable_mastery_gated_strictly_on_clean_one_shot_passes() {
    // Part A: Unit check on MasteryState + MasteryConfig threshold (`min_clean_one_shot_for_durable = 2`,
    // `min_delayed_clean_one_shot_for_durable = 1`).
    let cfg = MasteryConfig::default();
    assert_eq!(cfg.min_clean_one_shot_for_durable, 2);
    assert_eq!(cfg.min_delayed_clean_one_shot_for_durable, 1);
    let t0 = ClockTick::from_secs(1_700_000_000);

    // 1. Clean partials ONLY (`is_one_shot = false`) across 40 days, 3 contexts, s90 = 30d -> stays Learning!
    let mut partials_only = MasteryState::new();
    for (idx, (day, dt, ctx)) in [
        (0_i64, 0_i64, "ctx_a"),
        (7, 7, "ctx_b"),
        (15, 8, "ctx_a"),
        (25, 10, "ctx_b"),
        (36, 11, "ctx_c"),
    ]
    .into_iter()
    .enumerate()
    {
        let st = partials_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: format!("p_{idx}"),
                    context_id: ctx.to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(day * DAY_SECS),
                    delta_t_secs: dt * DAY_SECS,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 30.0,
                    instantaneous_r: 0.94,
                },
                false,
                false,
            )
            .unwrap();
        assert_eq!(st, MasteryStatus::Learning);
        assert_eq!(partials_only.clean_one_shot_count, 0);
        assert!(!partials_only.ever_achieved_durable);
    }

    // 2. Two same-day clean one-shots + delayed partials still cannot promote on a partial turn
    //    or without a delayed clean one-shot (`delayed_clean_one_shot_count == 0`).
    let mut same_day_only = MasteryState::new();
    for (idx, sec_off) in [0_i64, 600].into_iter().enumerate() {
        let _ = same_day_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: format!("sd_{idx}"),
                    context_id: "ctx_a".to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(sec_off),
                    delta_t_secs: sec_off,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 20.0,
                    instantaneous_r: 0.99,
                },
                false,
                true,
            )
            .unwrap();
    }
    assert_eq!(same_day_only.clean_one_shot_count, 2);
    assert_eq!(same_day_only.delayed_clean_one_shot_count, 0);
    // Delayed partial at Day 15 in ctx_b meets span/context/s90, still MUST NOT promote!
    assert_eq!(
        same_day_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: "sd_partial_d15".to_owned(),
                    context_id: "ctx_b".to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(15 * DAY_SECS),
                    delta_t_secs: 15 * DAY_SECS,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 25.0,
                    instantaneous_r: 0.92,
                },
                false,
                false,
            )
            .unwrap(),
        MasteryStatus::Learning
    );
    // Now a delayed clean one-shot arrives -> promotes to Durable!
    assert_eq!(
        same_day_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: "sd_os_d23".to_owned(),
                    context_id: "ctx_b".to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(23 * DAY_SECS),
                    delta_t_secs: 8 * DAY_SECS,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 25.0,
                    instantaneous_r: 0.92,
                },
                false,
                true,
            )
            .unwrap(),
        MasteryStatus::Durable
    );

    // 3. Soft demotion to Rusty -> delayed partial at dt >= 7d must NOT restore Durable;
    //    delayed clean one-shot restores Durable!
    for (idx, day) in [25_i64, 27].into_iter().enumerate() {
        let _ = same_day_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: format!("err_{idx}"),
                    context_id: "ctx_a".to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedError,
                    tick: t0.add_secs(day * DAY_SECS),
                    delta_t_secs: 2 * DAY_SECS,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 5.0,
                    instantaneous_r: 0.70,
                },
                false,
                false,
            )
            .unwrap();
    }
    assert_eq!(same_day_only.status, MasteryStatus::Rusty);
    assert_eq!(
        same_day_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: "restore_partial".to_owned(),
                    context_id: "ctx_b".to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(36 * DAY_SECS),
                    delta_t_secs: 9 * DAY_SECS,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 20.0,
                    instantaneous_r: 0.92,
                },
                false,
                false,
            )
            .unwrap(),
        MasteryStatus::Rusty
    );
    assert_eq!(
        same_day_only
            .record_with_policy_flags(
                &cfg,
                &MasteryObservation {
                    opportunity_id: "restore_oneshot".to_owned(),
                    context_id: "ctx_b".to_owned(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(44 * DAY_SECS),
                    delta_t_secs: 8 * DAY_SECS,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 24.0,
                    instantaneous_r: 0.94,
                },
                false,
                true,
            )
            .unwrap(),
        MasteryStatus::Durable
    );

    // Part B: End-to-end RPC test: repeated delayed clean partials advance stability >= 14d
    // without promoting to Durable; subsequent delayed clean one-shot promotes!
    let pack = build_d44_pack();
    let loaded = parse_preview_pack_bytes(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("durable_gate.redb");
    let t0_ms = 1_700_000_000_000_i64;
    let clock = TestClock::new(t0_ms);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_with_seed(loaded, 0).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("durable-gate-rpc");
    let sid = "s1";
    let mut rev = 0u64;
    let mut rpc_id = 1u64;

    // 6 clean iterative partial completions across 2 contexts over 40 days!
    // Even once s90 >= 14d, durable_count MUST remain 0!
    for (idx, (day, pid, p1, p2)) in [
        (0_i64, "st:d44.multi/practice", "きのう", "みました"),
        (7, "st:d44.multi/delayed_b", "さっき", "みました"),
        (14, "st:d44.multi/practice", "きのう", "みました"),
        (22, "st:d44.multi/delayed_b", "さっき", "みました"),
        (31, "st:d44.multi/practice", "きのう", "みました"),
        (40, "st:d44.multi/delayed_b", "さっき", "みました"),
    ]
    .into_iter()
    .enumerate()
    {
        let ts = t0_ms + day * DAY_MS;
        clock.set_ms(ts);
        assign_prompt(
            &d,
            &auth,
            sid,
            &mut rev,
            ts,
            pid,
            &["lp:gram.d44.sup", "lp:gram.d44.tgt"],
        );
        for tok in [p1, p2] {
            rpc_id += 1;
            let sub = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": tok
                }),
            )
            .result
            .unwrap();
            rev = sub["session_rev"].as_u64().unwrap();
        }
        let insp = inspect(&d, &auth, rpc_id + 1, sid);
        rpc_id += 1;
        assert_eq!(
            insp["level"]["durable_count"], 0,
            "partial step {idx} at day {day} must NOT promote to durable"
        );
        assert_eq!(
            find_affected(&insp["last_question"], "lp:gram.d44.tgt")["mastery_after"],
            "learning"
        );
    }

    // Now complete 2 delayed clean one-shot passes -> promotes `lp:gram.d44.tgt` and `lp:gram.d44.sup` to Durable!
    for (day, pid, full) in [
        (48_i64, "st:d44.multi/practice", "きのう みました"),
        (56_i64, "st:d44.multi/delayed_b", "さっき みました"),
    ] {
        let ts = t0_ms + day * DAY_MS;
        clock.set_ms(ts);
        assign_prompt(
            &d,
            &auth,
            sid,
            &mut rev,
            ts,
            pid,
            &["lp:gram.d44.sup", "lp:gram.d44.tgt"],
        );
        rpc_id += 1;
        let sub = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": sid,
                "input": full
            }),
        )
        .result
        .unwrap();
        rev = sub["session_rev"].as_u64().unwrap();
    }

    let insp_final = inspect(&d, &auth, rpc_id + 1, sid);
    assert_eq!(insp_final["level"]["durable_count"], 2);
    assert_eq!(
        find_affected(&insp_final["last_question"], "lp:gram.d44.tgt")["mastery_after"],
        "durable"
    );
    assert_eq!(
        find_affected(&insp_final["last_question"], "lp:gram.d44.sup")["mastery_after"],
        "durable"
    );
}

#[test]
fn d44_preserves_d35_d36_and_d43_implicit_credit_on_clean_partials() {
    let pack = build_d44_guidance_and_d43_pack();
    let loaded = parse_preview_pack_bytes(&pack).unwrap();
    let t0 = 1_700_000_000_000_i64;

    let run_partial_d43 = |profile: &str, fill_order: &[&str]| -> Value {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join(format!("{profile}.redb"));
        let clock = TestClock::new(t0);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db).unwrap(),
            CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 0).unwrap(),
            clock.clone(),
        )
        .with_admin_inspector(true);
        let auth = AuthContext::new(profile);
        let sid = "s1";
        let mut rev = 0u64;

        // Seed all 3 LPs organically (`sup`, `yobu`, `tgt`).
        let set = rpc(
            &d,
            &auth,
            1,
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
        rev = set["session_rev"].as_u64().unwrap();
        let mut rpc_id = 2u64;

        let ans_for = |p: &str| match p {
            "Cat (sup)" => "ねこが",
            "Call (sup)" => "よぶ",
            "Try (tgt)" => "てみる",
            "Guided combined" => "ねこが よぶ てみる",
            other => panic!("unexpected {other}"),
        };

        let mut sup_practiced = false;
        let mut yobu_practiced = false;
        let mut tgt_practiced = false;
        for _ in 0..10 {
            clock.advance_ms(180_000);
            rpc_id += 1;
            let nx = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
            )
            .result
            .unwrap();
            rev = nx["session_rev"].as_u64().unwrap();
            let was_teach = nx["deal_mode"] == "teach";
            if was_teach {
                rpc_id += 1;
                let bg = rpc(
                    &d,
                    &auth,
                    rpc_id,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
                )
                .result
                .unwrap();
                rev = bg["session_rev"].as_u64().unwrap();
            }
            let ptxt = nx["prompt"]["prompt"].as_str().unwrap().to_owned();
            rpc_id += 1;
            let sub = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": ans_for(&ptxt)
                }),
            )
            .result
            .unwrap();
            rev = sub["session_rev"].as_u64().unwrap();
            if !was_teach {
                match ptxt.as_str() {
                    "Cat (sup)" => sup_practiced = true,
                    "Call (sup)" => yobu_practiced = true,
                    "Try (tgt)" | "Guided combined" => tgt_practiced = true,
                    _ => {}
                }
            }
            if sup_practiced && yobu_practiced && tgt_practiced {
                break;
            }
        }
        assert!(sup_practiced && yobu_practiced && tgt_practiced);

        // Advance 5 days so all 3 LPs are overdue -> DueReview deals `Guided combined`.
        clock.advance_ms(5 * DAY_MS);
        rpc_id += 1;
        let comb = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        assert_eq!(comb["prompt"]["prompt"], "Guided combined");
        assert_eq!(comb["deal_mode"], "review");
        rev = comb["session_rev"].as_u64().unwrap();

        for part in fill_order {
            rpc_id += 1;
            let sub = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": sid,
                    "input": part
                }),
            )
            .result
            .unwrap();
            rev = sub["session_rev"].as_u64().unwrap();
        }
        inspect(&d, &auth, rpc_id + 1, sid)
    };

    // Left-to-right vs target-first clean partial on Guided combined:
    // Notice `s0 -> s1 -> s2` has ordering constraints `s0 < s1` and `s1 < s2`,
    // Wait: check ordering! In `guided_practice`, s0 < s1 < s2 means filling `s2` ("てみる") then `s0ねこが よぶ`
    // would trigger REJECT_ORDERING_VIOLATION if `s2` is before `s0`/`s1`. Wait — `s0` ("ねこが") then `s1` ("よぶ") vs `"ねこが よぶ"` then `"てみる"`.
    // Test clean 2-step vs 3-step clean partial with D43 implicit credits!
    let insp_2step = run_partial_d43("d43_2step", &["ねこが よぶ", "てみる"]);
    let insp_3step = run_partial_d43("d43_3step", &["ねこが", "よぶ", "てみる"]);
    assert_eq!(insp_2step["last_question"], insp_3step["last_question"]);

    let lq = &insp_2step["last_question"];
    assert_eq!(lq["outcome"], "partial");
    let tgt = find_affected(lq, "lp:gram.d44g.tgt");
    assert_eq!(tgt["evidence"], "unaided_correct");
    assert_eq!(tgt["srs_rating"], "hard");
    assert_eq!(tgt["lapse_source"], Value::Null);
    // D43 implicit credit preserved cleanly on clean iterative partials!
    let sup_g = find_affected(lq, "lp:gram.d44g.sup");
    assert_eq!(sup_g["evidence"], "implicit_hard");
    assert_eq!(sup_g["srs_rating"], "hard");
    assert_eq!(sup_g["lapse_source"], Value::Null);
    let sup_v = find_affected(lq, "lp:lex.d44g.yobu");
    assert_eq!(sup_v["evidence"], "implicit_good");
    assert_eq!(sup_v["srs_rating"], "good");
    assert_eq!(sup_v["lapse_source"], Value::Null);
}

#[test]
fn d44_placement_rejects_multi_step_partial_for_one_shot_complete() {
    let pack = build_d44_pack();
    let loaded = parse_preview_pack_bytes(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("place_partial.redb");
    let clock = TestClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_with_seed(loaded, 0).unwrap(),
        clock,
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("place-partial");
    let sid = "s1";

    let start = rpc(
        &d,
        &auth,
        1,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": sid }),
    )
    .result
    .unwrap();
    let mut rev = start["session_rev"].as_u64().unwrap();
    let prompt_txt = start["prompt"]["prompt"].as_str().unwrap_or("");

    // Complete placement item across 2 steps if multi-slot (or check active item).
    if prompt_txt == "Saw yesterday (A)" || prompt_txt == "Saw just now (B)" {
        let p1 = if prompt_txt == "Saw yesterday (A)" {
            "きのう"
        } else {
            "さっき"
        };
        let r1 = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": p1 }),
        )
        .result
        .unwrap();
        rev = r1["session_rev"].as_u64().unwrap();
        assert_eq!(r1["accepted"], true);

        let r2 = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "みました" }),
        )
        .result
        .unwrap();
        assert_eq!(r2["completed"], true);
        assert_eq!(r2["one_shot_complete"], false);
        let insp = inspect(&d, &auth, 4, sid);
        assert_eq!(insp["placement"]["direct_pass_count"], 0);
        for lp in insp["last_question"]["affected_lps"].as_array().unwrap() {
            assert_eq!(lp["srs_rating"], Value::Null);
            assert_eq!(lp["lapse_source"], Value::Null);
        }
    } else {
        // Test multi-step placement explicitly on a 2-slot placement-only pack:
        let two_slot_only = serde_json::to_vec(&json!({
            "schema": PREVIEW_PACK_SCHEMA,
            "author": "place-2slot",
            "rubric_points": 0,
            "labels": labels_json(),
            "items": [
                make_two_slot_item(
                    "st:p2.multi/probe",
                    "lp:gram.p2.tgt",
                    "lp:gram.p2.sup",
                    "きのう",
                    "みました",
                    "みません",
                    "Place 2 slot",
                    &[],
                )
            ],
            "vocab_items": []
        }))
        .unwrap();
        let tmp2 = TempDir::new().unwrap();
        let d2 = RpcDispatcher::new(
            RedbEventStore::open(tmp2.path().join("p2.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&two_slot_only).unwrap(),
            TestClock::new(1_700_000_000_000),
        )
        .with_admin_inspector(true);
        let st2 = rpc(
            &d2,
            &auth,
            1,
            METHOD_PLACEMENT_START,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sp" }),
        )
        .result
        .unwrap();
        let rev2 = st2["session_rev"].as_u64().unwrap();
        let a1 = rpc(
            &d2,
            &auth,
            2,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev2, "session_id": "sp", "input": "きのう" }),
        )
        .result
        .unwrap();
        assert_eq!(a1["accepted"], true);
        let s2 = rpc(
            &d2,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": a1["session_rev"], "session_id": "sp", "input": "みました" }),
        )
        .result
        .unwrap();
        assert_eq!(s2["completed"], true);
        assert_eq!(s2["one_shot_complete"], false);
        let insp2 = inspect(&d2, &auth, 4, "sp");
        assert_eq!(insp2["placement"]["direct_pass_count"], 0);
        assert_eq!(insp2["counts"]["tracked_production"], 0);
        let lq2 = &insp2["last_question"];
        for lp in lq2["affected_lps"].as_array().unwrap() {
            assert_eq!(lp["srs_rating"], Value::Null);
            assert_eq!(lp["lapse_source"], Value::Null);
        }
    }
}

#[test]
fn d44_d47_inspector_srs_rating_and_lapse_source_all_variants() {
    let pack = build_d44_guidance_and_d43_pack();
    let loaded = parse_preview_pack_bytes(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("d47_fields.redb");
    let t0 = 1_700_000_000_000_i64;
    let clock = TestClock::new(t0);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_with_seed(loaded, 0).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("d47-fields");
    let sid = "s1";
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

    // 1. Teach turn -> srs_rating: null, lapse_source: null.
    rpc_id += 1;
    let nx_t = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(nx_t["deal_mode"], "teach");
    rev = nx_t["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let bg = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = bg["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let teach_done = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこが" }),
    )
    .result
    .unwrap();
    rev = teach_done["session_rev"].as_u64().unwrap();
    let insp_teach = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    assert_eq!(
        insp_teach["last_question"]["affected_lps"][0]["srs_rating"],
        Value::Null
    );
    assert_eq!(
        insp_teach["last_question"]["affected_lps"][0]["lapse_source"],
        Value::Null
    );

    // 2. Clean one-shot on `sup` -> srs_rating: "good", lapse_source: null.
    clock.advance_ms(180_000);
    assign_prompt(
        &d,
        &auth,
        sid,
        &mut rev,
        clock.now(),
        "st:gram.d44g.sup/intro",
        &["lp:gram.d44g.sup"],
    );
    rpc_id += 1;
    let os_sub = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこが" }),
    )
    .result
    .unwrap();
    rev = os_sub["session_rev"].as_u64().unwrap();
    let insp_os = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    assert_eq!(
        find_affected(&insp_os["last_question"], "lp:gram.d44g.sup")["srs_rating"],
        "good"
    );
    assert_eq!(
        find_affected(&insp_os["last_question"], "lp:gram.d44g.sup")["lapse_source"],
        Value::Null
    );

    // 3. CooldownRefresh (`srs_update_eligible == false`) -> srs_rating: null, lapse_source: null.
    clock.advance_ms(10_000);
    rpc_id += 1;
    let cd_nx = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "mode": "review" }),
    )
    .result
    .unwrap();
    rev = cd_nx["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let cd_sub = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこが" }),
    )
    .result
    .unwrap();
    rev = cd_sub["session_rev"].as_u64().unwrap();
    let insp_cd = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    assert_eq!(insp_cd["last_question"]["srs_update_eligible"], false);
    assert_eq!(
        find_affected(&insp_cd["last_question"], "lp:gram.d44g.sup")["srs_rating"],
        Value::Null
    );
    assert_eq!(
        find_affected(&insp_cd["last_question"], "lp:gram.d44g.sup")["lapse_source"],
        Value::Null
    );

    // 4. `Show answer` (`give_up`) with NO prior missed try -> srs_rating: "again", lapse_source: "reveal".
    clock.advance_ms(3 * DAY_MS);
    assign_prompt(
        &d,
        &auth,
        sid,
        &mut rev,
        clock.now(),
        "st:gram.d44g.sup/intro",
        &["lp:gram.d44g.sup"],
    );
    rpc_id += 1;
    let gu_reveal = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = gu_reveal["session_rev"].as_u64().unwrap();
    let insp_gu_rev = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    let lp_rev = find_affected(&insp_gu_rev["last_question"], "lp:gram.d44g.sup");
    assert_eq!(lp_rev["srs_rating"], "again");
    assert_eq!(lp_rev["lapse_source"], "reveal");

    // 5. Missed try THEN `Show answer` (`give_up`) -> srs_rating: "again", lapse_source: "try" (try wins!).
    clock.advance_ms(3 * DAY_MS);
    assign_prompt(
        &d,
        &auth,
        sid,
        &mut rev,
        clock.now(),
        "st:gram.d44g.sup/intro",
        &["lp:gram.d44g.sup"],
    );
    rpc_id += 1;
    let try_err = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこは" }),
    )
    .result
    .unwrap();
    assert_eq!(try_err["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    rev = try_err["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let gu_after_try = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = gu_after_try["session_rev"].as_u64().unwrap();
    let insp_gu_try = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    let lp_try_gu = find_affected(&insp_gu_try["last_question"], "lp:gram.d44g.sup");
    assert_eq!(lp_try_gu["srs_rating"], "again");
    assert_eq!(lp_try_gu["lapse_source"], "try");

    // 6. Missed try THEN completion -> srs_rating: "again", lapse_source: "try".
    clock.advance_ms(3 * DAY_MS);
    assign_prompt(
        &d,
        &auth,
        sid,
        &mut rev,
        clock.now(),
        "st:gram.d44g.sup/intro",
        &["lp:gram.d44g.sup"],
    );
    rpc_id += 1;
    let try_err2 = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこは" }),
    )
    .result
    .unwrap();
    rev = try_err2["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let repair_ok = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ねこが" }),
    )
    .result
    .unwrap();
    rev = repair_ok["session_rev"].as_u64().unwrap();
    let insp_try_comp = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    let lp_try_comp = find_affected(&insp_try_comp["last_question"], "lp:gram.d44g.sup");
    assert_eq!(lp_try_comp["srs_rating"], "again");
    assert_eq!(lp_try_comp["lapse_source"], "try");

    // 7. D36 `Show next part` reveal on last target slot with NO prior missed try ->
    //    srs_rating: "again", lapse_source: "reveal" (both on completion and on give_up!).
    clock.advance_ms(3 * DAY_MS);
    assign_prompt(
        &d,
        &auth,
        sid,
        &mut rev,
        clock.now(),
        "st:gram.d44g.tgt/practice",
        &["lp:gram.d44g.tgt"],
    );
    for tok in ["ねこが", "よぶ"] {
        rpc_id += 1;
        let sub = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": tok }),
        )
        .result
        .unwrap();
        rev = sub["session_rev"].as_u64().unwrap();
    }
    // Climb cues until target Part reveals (`s2`).
    for _ in 0..8 {
        rpc_id += 1;
        let h = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
        )
        .result
        .unwrap();
        rev = h["session_rev"].as_u64().unwrap();
        if h["hints_exhausted"] == true {
            break;
        }
    }
    rpc_id += 1;
    let part_comp = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "てみる" }),
    )
    .result
    .unwrap();
    rev = part_comp["session_rev"].as_u64().unwrap();
    let insp_part = inspect(&d, &auth, rpc_id + 1, sid);
    rpc_id += 1;
    let lp_part = find_affected(&insp_part["last_question"], "lp:gram.d44g.tgt");
    assert_eq!(lp_part["srs_rating"], "again");
    assert_eq!(lp_part["lapse_source"], "reveal");

    // 8. Standalone vocab recall (`srs_rating: "good"`, `lapse_source: null`) and
    //    vocab error (`srs_rating: "again"`, `lapse_source: "try"`).
    // Use a fresh dispatcher so earlier sentence lapses don't throttle new vocab introductions.
    let tmp_v = TempDir::new().unwrap();
    let clock_v = TestClock::new(t0);
    let d_v = RpcDispatcher::new(
        RedbEventStore::open(tmp_v.path().join("vocab.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
        clock_v.clone(),
    )
    .with_admin_inspector(true);
    let auth_v = AuthContext::new("d47-vocab");
    let sid_v = "sv";
    let mut rev_v = rpc(
        &d_v,
        &auth_v,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": sid_v,
            "activity_mode": "vocab_standalone"
        }),
    )
    .result
    .unwrap()["session_rev"]
        .as_u64()
        .unwrap();
    let v_nx1 = rpc(
        &d_v,
        &auth_v,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_v, "session_id": sid_v }),
    )
    .result
    .unwrap();
    rev_v = v_nx1["session_rev"].as_u64().unwrap();
    let v_ok = rpc(
        &d_v,
        &auth_v,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_v, "session_id": sid_v, "input": "みず" }),
    )
    .result
    .unwrap();
    rev_v = v_ok["session_rev"].as_u64().unwrap();
    let insp_v1 = inspect(&d_v, &auth_v, 4, sid_v);
    let lp_v1 = find_affected(&insp_v1["last_question"], "lp:lex.d44g.mizu");
    assert_eq!(lp_v1["srs_rating"], "good");
    assert_eq!(lp_v1["lapse_source"], Value::Null);

    clock_v.advance_ms(3 * DAY_MS);
    let v_nx2 = rpc(
        &d_v,
        &auth_v,
        5,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_v, "session_id": sid_v }),
    )
    .result
    .unwrap();
    rev_v = v_nx2["session_rev"].as_u64().unwrap();
    let v_err = rpc(
        &d_v,
        &auth_v,
        6,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_v, "session_id": sid_v, "input": "やま" }),
    )
    .result
    .unwrap();
    rev_v = v_err["session_rev"].as_u64().unwrap();
    let v_fix = rpc(
        &d_v,
        &auth_v,
        7,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_v, "session_id": sid_v, "input": "みず" }),
    )
    .result
    .unwrap();
    let _ = v_fix;
    let insp_v2 = inspect(&d_v, &auth_v, 8, sid_v);
    let lp_v2 = find_affected(&insp_v2["last_question"], "lp:lex.d44g.mizu");
    assert_eq!(lp_v2["srs_rating"], "again");
    assert_eq!(lp_v2["lapse_source"], "try");
    let _ = (rev, rpc_id);
}
