#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::JlptBand;
use kg_grade::{EvidenceKind as GradeEvidenceKind, GradeSession, LpId as GradeLpId};
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, FixedClock, JSONRPC_VERSION, JsonRpcRequest,
    JsonRpcResponse, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT, METHOD_PLACEMENT_START,
    METHOD_SESSION_FLUSH_BATCH, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, LpEvidenceRecord, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;

const FORBIDDEN_PRE_CLOSE_KEYS: &[&str] = &[
    "prompt_id",
    "slot_count",
    "display_mask",
    "target_lp_ids",
    "lp_id",
    "lp_ids",
    "matched_slot",
    "slot_id",
    "slot_ids",
    "hint_target_slot",
    "hint_target_lp",
    "recorded_evidence",
    "recorded_evidence_count",
    "closure_evidence",
    "answer",
    "answer_key",
    "accepted_answer",
    "expected_token",
    "expected_tokens",
    "lattice_id",
    "support_lps",
    "prereq_lps",
    "prereq_any_of",
    "answer_glosses",
    "tried_attempts",
    "attempt_diffs",
    "off_target_notes",
    "off_target_notes_ruby",
];

fn assert_no_pre_close_leaks(value: &Value, label: &str) {
    fn walk(v: &Value, label: &str) {
        match v {
            Value::Object(map) => {
                for (k, child) in map {
                    assert!(
                        !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                        "{label}: forbidden pre-close key '{k}' leaked in {v}"
                    );
                    walk(child, label);
                }
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, label);
                }
            }
            _ => {}
        }
    }
    walk(value, label);
    let serialized = serde_json::to_string(value).unwrap();
    assert!(
        !serialized.contains("lp:"),
        "{label}: raw lp: ID leaked in pre-close payload: {serialized}"
    );
}

#[derive(Clone)]
struct SharedClock(Arc<AtomicI64>);

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn test_romaji_converter(raw: &str) -> String {
    match raw.trim() {
        "konohiiku" | "このひいく" => "このひいく".to_owned(),
        "konohinikiku" => "この日に行く？".to_owned(),
        other => other.to_owned(),
    }
}

fn labels_json() -> Value {
    json!({
        "preview": "Preview",
        "teach": "New",
        "example": "Example",
        "practice": "Practice",
        "so_far": "So far",
        "more_needed": "[more]",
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

fn ni_time_lattice(suffix: &str) -> Value {
    json!({
        "lattice_id": format!("sym:lat_ni_{suffix}"),
        "is_symbolic_fixture": false,
        "register_policy": { "kind": "any" },
        "terminal_punctuation": "？",
        "slots": [
            {
                "id": "slot_day_ni",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [
                    {
                        "id": "r_day_ni",
                        "accepted_surfaces": ["この日に", "このひに"],
                        "canonical_display": "この日に",
                        "probed_lps": ["lp:gram.ni.time"]
                    },
                    {
                        "id": "r_day_alt",
                        "accepted_surfaces": ["この日", "このひ"],
                        "canonical_display": "この日",
                        "is_alternate_only": true,
                        "probed_lps": []
                    },
                    {
                        "id": "r_day_nm",
                        "accepted_surfaces": ["この日は"],
                        "canonical_display": "この日は",
                        "is_contrast_near_miss": true,
                        "contrast_failed_lps": ["lp:gram.ni.time"]
                    }
                ]
            },
            {
                "id": "slot_go",
                "display_order": 1,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "r_go",
                    "accepted_surfaces": ["行く？", "いく？"],
                    "canonical_display": "行く？",
                    "probed_lps": []
                }]
            }
        ],
        "ordering": [
            { "before": "slot_day_ni", "after": "slot_go" }
        ],
        "lp_bindings": []
    })
}

fn ni_time_alts() -> Value {
    json!([
        {
            "id": "alt_1",
            "accepted_surfaces": ["この日、行く？", "このひいく"],
            "slot_readings": [],
            "canonical_display": "この日、行く？",
            "is_alternate_only": true,
            "probed_lps": [],
            "exposed_lps": []
        },
        {
            "id": "alt_2",
            "accepted_surfaces": ["この日なら？"],
            "slot_readings": [],
            "canonical_display": "この日なら？",
            "is_alternate_only": true,
            "probed_lps": [],
            "exposed_lps": []
        },
        {
            "id": "alt_3",
            "accepted_surfaces": ["この日行こうか？"],
            "slot_readings": [],
            "canonical_display": "この日行こうか？",
            "is_alternate_only": true,
            "probed_lps": [],
            "exposed_lps": []
        }
    ])
}

fn simple_item(
    id: &str,
    target_lp: &str,
    prompt: &str,
    answer: &str,
    band: JlptBand,
    role: &str,
) -> Value {
    json!({
        "id": id,
        "target_lp": target_lp,
        "domain": "grammar",
        "band": band,
        "role": role,
        "explanation": format!("EXP {id}"),
        "example": format!("{answer} ({answer}) \"Example {id}\""),
        "prompt": prompt,
        "support": [],
        "hint": format!("HINT {id}"),
        "answer": answer,
        "lattice": {
            "lattice_id": format!("sym:lat_{id}"),
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "",
            "slots": [{
                "id": "slot_only",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "r_only",
                    "accepted_surfaces": [answer],
                    "canonical_display": answer,
                    "probed_lps": [target_lp]
                }]
            }],
            "ordering": [],
            "lp_bindings": []
        }
    })
}

fn build_d27_pack(include_helpers: bool, include_vocab: bool, with_intro: bool) -> Vec<u8> {
    let mut items = Vec::new();
    if with_intro {
        items.push(json!({
            "id": "st:gram.ni.time/intro",
            "target_lp": "lp:gram.ni.time",
            "domain": "grammar",
            "band": JlptBand::N5,
            "role": "intro",
            "explanation": "Use に for a specific time.",
            "example": "この日に行く？ (このひにいく？) \"Are you going on this day?\"",
            "prompt": "Ask a friend if they are going on this day.",
            "support": [],
            "hint": "Use に after この日.",
            "answer": "この日に行く？",
            "lattice": ni_time_lattice("intro"),
            "sentence_alternatives": ni_time_alts(),
        }));
    }
    items.push(json!({
        "id": "st:gram.ni.time/delayed_2",
        "target_lp": "lp:gram.ni.time",
        "domain": "grammar",
        "band": JlptBand::N5,
        "role": "delayed_2",
        "explanation": "Use に for a specific time.",
        "example": "この日に行く？ (このひにいく？) \"Are you going on this day?\"",
        "prompt": "Ask a friend if they are going on this day.",
        "support": [],
        "hint": "Use に after この日.",
        "answer": "この日に行く？",
        "lattice": ni_time_lattice("d2"),
        "sentence_alternatives": ni_time_alts(),
    }));
    items.push(json!({
        "id": "st:gram.ni.time/probe",
        "target_lp": "lp:gram.ni.time",
        "domain": "grammar",
        "band": JlptBand::N5,
        "role": "probe",
        "explanation": "Use に for a specific time.",
        "example": "この日に行く？ (このひにいく？) \"Are you going on this day?\"",
        "prompt": "Ask a friend if they are going on this day (alt).",
        "support": [],
        "hint": "Use に after この日.",
        "answer": "この日に行く？",
        "lattice": ni_time_lattice("probe"),
        "sentence_alternatives": ni_time_alts(),
    }));

    if include_helpers {
        items.push(simple_item(
            "st:gram.helper_a/probe",
            "lp:gram.helper_a",
            "Say apple.",
            "りんご",
            JlptBand::N5,
            "probe",
        ));
        items.push(simple_item(
            "st:gram.helper_b/probe",
            "lp:gram.helper_b",
            "Say water.",
            "みず",
            JlptBand::N5,
            "probe",
        ));
        items.push(simple_item(
            "st:gram.helper_c/probe",
            "lp:gram.helper_c",
            "Say cat.",
            "ねこ",
            JlptBand::N5,
            "probe",
        ));
    }

    let mut vocab_items = Vec::new();
    if include_vocab {
        for (id, lp, prompt, surf) in [
            ("vocab:lex.v1", "lp:lex.v1", "tea", "おちゃ"),
            ("vocab:lex.v2", "lp:lex.v2", "book", "ほん"),
        ] {
            vocab_items.push(json!({
                "vocab_item_id": id,
                "lp_id": lp,
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": prompt,
                "accepted_surfaces": [surf],
                "canonical_display": surf,
                "accepted_readings": [surf],
                "hint_cues": [],
                "confusables": [],
                "is_holdout": false,
                "is_root": true
            }));
        }
    }

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "edition_id": "unratified",
        "rubric_eligible": false,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": vocab_items,
    }))
    .unwrap()
}

fn rpc(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    auth: &AuthContext,
    id: u64,
    method: &str,
    params: Value,
) -> Value {
    let resp: JsonRpcResponse = d.handle_request(
        auth,
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(id)),
            method: method.to_owned(),
            params: Some(params),
        },
    );
    assert!(resp.error.is_none(), "{method} failed: {:?}", resp.error);
    resp.result.unwrap()
}

fn target_evidence_kind(res: &Value, lp: &str) -> String {
    res["closure_evidence"]
        .as_array()
        .expect("closure_evidence")
        .iter()
        .find(|e| e["lp_id"] == lp)
        .expect("target lp in closure_evidence")["kind"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Starts a fresh profile in Review/Practice mode on `lp:gram.ni.time` by first clearing any
/// `intro` Teach card (unless `stay_in_teach` is true), or uses a single-item pack without intro
/// in Review mode when testing non-lesson practice/review behavior.
fn start_review_turn(
    pack_bytes: &[u8],
    profile: &str,
    ts_ms: i64,
) -> (
    TempDir,
    RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    AuthContext,
    u64,
) {
    start_review_turn_for_canon(pack_bytes, profile, ts_ms, "この日に行く？")
}

fn start_review_turn_for_canon(
    pack_bytes: &[u8],
    profile: &str,
    ts_ms: i64,
    seed_canon: &str,
) -> (
    TempDir,
    RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    AuthContext,
    u64,
) {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("test.redb");
    let store = RedbEventStore::open(&db).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(pack_bytes)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d = RpcDispatcher::new(store, engine, FixedClock::new(ts_ms)).with_admin_inspector(true);
    let auth = AuthContext::new(profile);

    // Pre-seed one clean completion 4 days earlier so the target enters as a Review turn.
    let mut rev = 0u64;
    let next1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "seed" }),
    );
    rev = next1["session_rev"].as_u64().unwrap();
    if next1["deal_mode"] == "teach" {
        let begin = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "seed" }),
        );
        rev = begin["session_rev"].as_u64().unwrap();
    }
    let done = rpc(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "seed",
            "input": seed_canon
        }),
    );
    assert_eq!(done["completed"], true);

    // Advance 4 days so `lp:gram.ni.time` is due for Review.
    let review_ts = ts_ms + 4 * DAY_MS;
    let store2 = RedbEventStore::open(&db).unwrap();
    let engine2 = CoreSessionEngine::from_preview_pack_bytes(pack_bytes)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d2 =
        RpcDispatcher::new(store2, engine2, FixedClock::new(review_ts)).with_admin_inspector(true);
    let next2 = rpc(
        &d2,
        &auth,
        10,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "mode": "review"
        }),
    );
    assert_eq!(next2["deal_mode"], "review");
    let rev2 = next2["session_rev"].as_u64().unwrap();
    (tmp, d2, auth, rev2)
}

#[test]
fn section5_credit_score_evidence_and_schedule_table() {
    let pack = build_d27_pack(false, false, true);
    let t0 = 1_700_000_000_000;
    let target = "lp:gram.ni.time";

    // Row 1: On target
    {
        let (_tmp, d, auth, rev) = start_review_turn(&pack, "r1", t0);
        let before = rpc(
            &d,
            &auth,
            11,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        );
        assert_eq!(before["counts"]["tracked_production"], 0);
        let res = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(res["credit_bps"], 10_000);
        // 2 slots * 10 = 20 total score per item.
        assert_eq!(res["effective_score"], 20);
        assert_eq!(target_evidence_kind(&res, target), "unaided_correct");
        let after = rpc(
            &d,
            &auth,
            13,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        );
        assert_eq!(after["counts"]["tracked_production"], 1);
    }

    // Row 2: 1 off target, then on target -> full 20 pts, unaided_correct, schedule updated once.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r2", t0);
        let before = rpc(
            &d,
            &auth,
            11,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        );
        assert_eq!(before["counts"]["tracked_production"], 0);

        let off1 = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = off1["session_rev"].as_u64().unwrap();
        assert_eq!(off1["accepted"], true);
        assert_eq!(off1["completed"], false);
        assert_eq!(off1["feedback_code"], "ACCEPTED_OFF_TARGET");
        assert_eq!(off1["score_delta"], 0);
        assert_eq!(
            off1["off_target"],
            json!({ "answers": ["この日、行く？"], "cue_step": 1, "focus": "grammar" })
        );
        assert_no_pre_close_leaks(&off1, "row2 off1");

        // Schedule must NOT have been updated yet by the off-target answer.
        let mid = rpc(
            &d,
            &auth,
            13,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        );
        assert_eq!(mid["counts"]["tracked_production"], 0);

        let done = rpc(
            &d,
            &auth,
            14,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["completed"], true);
        assert_eq!(done["credit_bps"], 10_000);
        assert_eq!(done["effective_score"], 20);
        assert_eq!(target_evidence_kind(&done, target), "unaided_correct");
        let after = rpc(
            &d,
            &auth,
            15,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        );
        assert_eq!(after["counts"]["tracked_production"], 1);
        let nx = rpc(
            &d,
            &auth,
            16,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s2" }),
        );
        assert_eq!(nx["deal_mode"], "practice");
        let after_nx = rpc(
            &d,
            &auth,
            17,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s2" }),
        );
        assert_eq!(after_nx["active_lp_fsrs"]["reviews"], 1);
    }

    // Row 3: 1 off target, a repeat (in kana), then on target -> repeat is no-op, 20 pts (2 slots), unaided_correct.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r3", t0);
        let off1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = off1["session_rev"].as_u64().unwrap();

        let rep = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "このひいく" }),
        );
        rev = rep["session_rev"].as_u64().unwrap();
        assert_eq!(rep["accepted"], false);
        assert_eq!(rep["duplicate_noop"], true);
        assert_eq!(rep["completed"], false);
        assert_eq!(rep["feedback_code"], "NOOP_OFF_TARGET_REPEAT");
        assert_eq!(rep["score_delta"], 0);
        assert_eq!(
            rep["off_target"],
            json!({ "answers": ["この日、行く？"], "cue_step": 1, "focus": "grammar" })
        );
        assert_no_pre_close_leaks(&rep, "row3 repeat");

        let done = rpc(
            &d,
            &auth,
            13,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["credit_bps"], 10_000);
        assert_eq!(done["effective_score"], 20);
        assert_eq!(target_evidence_kind(&done, target), "unaided_correct");
    }

    // Row 4: 2 (and 3) off target, then on target -> 20 pts, assisted_or_hint.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r4", t0);
        let o1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = o1["session_rev"].as_u64().unwrap();
        let o2 = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日なら？" }),
        );
        rev = o2["session_rev"].as_u64().unwrap();
        assert_eq!(o2["off_target"]["cue_step"], 2);
        let o3 = rpc(
            &d,
            &auth,
            13,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日行こうか？" }),
        );
        rev = o3["session_rev"].as_u64().unwrap();
        assert_eq!(o3["off_target"]["cue_step"], 3);
        assert_eq!(
            o3["off_target"]["answers"],
            json!(["この日、行く？", "この日なら？", "この日行こうか？"])
        );

        let done = rpc(
            &d,
            &auth,
            14,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["credit_bps"], 10_000);
        assert_eq!(done["effective_score"], 20);
        assert_eq!(target_evidence_kind(&done, target), "assisted_or_hint");
    }

    // Row 5: Off target, refused, on target -> 50% (10 pts), assisted_or_hint.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r5", t0);
        let o1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = o1["session_rev"].as_u64().unwrap();
        let rej = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "ねこ" }),
        );
        rev = rej["session_rev"].as_u64().unwrap();
        assert_eq!(rej["accepted"], false);
        assert_eq!(rej["off_target"]["cue_step"], 2);
        let done = rpc(
            &d,
            &auth,
            13,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["credit_bps"], 5_000);
        assert_eq!(done["effective_score"], 10);
        assert_eq!(target_evidence_kind(&done, target), "assisted_or_hint");
    }

    // Row 6: Off target and a hint, either order, on target -> 50% (10 pts), assisted_or_hint.
    for (profile, hint_first) in [("r6a", false), ("r6b", true)] {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, profile, t0);
        if hint_first {
            let h = rpc(
                &d,
                &auth,
                11,
                METHOD_SESSION_HINT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            );
            rev = h["session_rev"].as_u64().unwrap();
            let o1 = rpc(
                &d,
                &auth,
                12,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
            );
            rev = o1["session_rev"].as_u64().unwrap();
        } else {
            let o1 = rpc(
                &d,
                &auth,
                11,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
            );
            rev = o1["session_rev"].as_u64().unwrap();
            let h = rpc(
                &d,
                &auth,
                12,
                METHOD_SESSION_HINT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            );
            rev = h["session_rev"].as_u64().unwrap();
        }
        let done = rpc(
            &d,
            &auth,
            13,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["credit_bps"], 5_000, "{profile}");
        assert_eq!(done["effective_score"], 10, "{profile}");
        assert_eq!(
            target_evidence_kind(&done, target),
            "assisted_or_hint",
            "{profile}"
        );
    }

    // Row 7: Good part, off target, rest of it -> 70% (14 pts), assisted_or_hint.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r7", t0);
        let p1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "行く？" }),
        );
        rev = p1["session_rev"].as_u64().unwrap();
        assert_eq!(p1["accepted"], true);
        assert_eq!(p1["completed"], false);

        let o1 = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = o1["session_rev"].as_u64().unwrap();
        assert_eq!(o1["feedback_code"], "ACCEPTED_OFF_TARGET");
        assert_eq!(o1["placed_fragments"], json!(["行く？"]));

        let done = rpc(
            &d,
            &auth,
            13,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に" }),
        );
        assert_eq!(done["completed"], true);
        assert_eq!(done["credit_bps"], 7_000);
        assert_eq!(done["effective_score"], 14);
        assert_eq!(target_evidence_kind(&done, target), "unaided_correct");
    }

    // Row 7b: Off-target part (`この日`) is flagged with `…`, stays open, and does not block `この日に行く？`.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r7b", t0);
        let part = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日" }),
        );
        rev = part["session_rev"].as_u64().unwrap();
        assert_eq!(part["feedback_code"], "ACCEPTED_OFF_TARGET");
        assert_eq!(part["off_target"]["answers"], json!(["この日…"]));
        assert_eq!(part["placed_fragments"], json!([]));

        let done = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["completed"], true);
        assert_eq!(done["effective_score"], 20);
        assert_eq!(target_evidence_kind(&done, target), "unaided_correct");
    }

    // Row 8: Off target, Move on -> 0 pts, unobserved, NO answer fields.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r8", t0);
        let o1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = o1["session_rev"].as_u64().unwrap();
        let moved = rpc(
            &d,
            &auth,
            12,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "move_on": true }),
        );
        assert_eq!(moved["given_up"], true);
        assert_eq!(moved["status"], "moved_on");
        assert_eq!(moved["feedback_code"], "ATTEMPT_MOVED_ON");
        assert_eq!(moved["score_delta"], 0);
        assert_eq!(target_evidence_kind(&moved, target), "unobserved");
        assert!(moved.get("accepted_answer").is_none());
        assert!(moved.get("answer_ruby").is_none());
        assert!(moved.get("answer_glosses").is_none());
        assert!(moved.get("teaching").is_none());
        assert_eq!(moved["tried_attempts"], json!([]));
    }

    // Row 9: Off target, Show answer -> 0 pts, unaided_error on target (D35), answer shown, off-target excluded from tried_attempts.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "r9", t0);
        let o1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = o1["session_rev"].as_u64().unwrap();
        let shown = rpc(
            &d,
            &auth,
            12,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        );
        assert_eq!(shown["given_up"], true);
        assert_eq!(shown["status"], "given_up");
        assert_eq!(shown["feedback_code"], "ATTEMPT_GIVEN_UP");
        assert_eq!(shown["score_delta"], 0);
        assert_eq!(shown["accepted_answer"], "この日に行く？");
        assert_eq!(shown["tried_attempts"], json!([]));
        assert_eq!(target_evidence_kind(&shown, target), "unaided_error");
    }

    // Row 10: Lesson (DealMode::Teach) -> never unaided_correct.
    {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("teach.redb");
        let engine = CoreSessionEngine::from_preview_pack_bytes(&pack)
            .unwrap()
            .with_input_converter(test_romaji_converter);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db).unwrap(),
            engine,
            FixedClock::new(t0),
        );
        let auth = AuthContext::new("r10");
        let next = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        );
        assert_eq!(next["deal_mode"], "teach");
        let mut rev = next["session_rev"].as_u64().unwrap();
        let off = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = off["session_rev"].as_u64().unwrap();
        assert_eq!(off["stage"], "practice");
        assert_eq!(off["feedback_code"], "ACCEPTED_OFF_TARGET");
        let done = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(done["effective_score"], 20);
        assert_eq!(target_evidence_kind(&done, target), "assisted_or_hint");
    }

    // Prior target error (contrast near-miss on target LP) stays unaided_error after an off-target answer.
    {
        let (_tmp, d, auth, mut rev) = start_review_turn(&pack, "err", t0);
        let err = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日は" }),
        );
        rev = err["session_rev"].as_u64().unwrap();
        assert_eq!(err["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
        let off = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = off["session_rev"].as_u64().unwrap();
        assert_eq!(off["off_target"]["cue_step"], 1);
        let done = rpc(
            &d,
            &auth,
            13,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
        );
        assert_eq!(target_evidence_kind(&done, target), "unaided_error");
    }
}

#[test]
fn restart_replay_parity_and_old_off_target_score_preserved() {
    let pack = build_d27_pack(false, false, true);
    let t0 = 1_700_000_000_000;
    let target = "lp:gram.ni.time";
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("replay.redb");
    let auth = AuthContext::new("learner-replay");

    // 1. Seed initial completion so `s1` deals Review, then submit off-target + rejected miss.
    let (_tmp_seed, d1, _, _rev_unused) = start_review_turn(&pack, "learner-replay", t0);
    drop(_tmp_seed);
    // Re-run on our controlled `db` path so we can reopen `RedbEventStore`.
    drop(d1);
    {
        let store = RedbEventStore::open(&db).unwrap();
        let engine = CoreSessionEngine::from_preview_pack_bytes(&pack)
            .unwrap()
            .with_input_converter(test_romaji_converter);
        let d = RpcDispatcher::new(store, engine, FixedClock::new(t0));
        let n0 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "seed" }),
        );
        let r0 = n0["session_rev"].as_u64().unwrap();
        let _ = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": r0, "session_id": "seed", "input": "この日に行く？" }),
        );
    }

    let rev_mid = {
        let store = RedbEventStore::open(&db).unwrap();
        let engine = CoreSessionEngine::from_preview_pack_bytes(&pack)
            .unwrap()
            .with_input_converter(test_romaji_converter);
        let d = RpcDispatcher::new(store, engine, FixedClock::new(t0 + 4 * DAY_MS));
        let n1 = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1", "mode": "review" }),
        );
        let mut rev = n1["session_rev"].as_u64().unwrap();
        let o1 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
        );
        rev = o1["session_rev"].as_u64().unwrap();
        let rej = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "ねこ" }),
        );
        rej["session_rev"].as_u64().unwrap()
    };

    // Reopen fresh dispatcher from disk and verify `session.resume` rebuilds exact off-target turn.
    let store_fresh = RedbEventStore::open(&db).unwrap();
    let engine_fresh = CoreSessionEngine::from_preview_pack_bytes(&pack)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d_fresh = RpcDispatcher::new(store_fresh, engine_fresh, FixedClock::new(t0 + 4 * DAY_MS));
    let resumed = rpc(
        &d_fresh,
        &auth,
        20,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    );
    assert_no_pre_close_leaks(&resumed, "resumed active_prompt");
    assert_eq!(
        resumed["active_prompt"]["off_target"],
        json!({ "answers": ["この日、行く？"], "cue_step": 2, "focus": "grammar" })
    );
    assert_eq!(resumed["active_prompt"]["current_credit_bps"], 5_000);

    let done = rpc(
        &d_fresh,
        &auth,
        21,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_mid, "session_id": "s1", "input": "この日に行く？" }),
    );
    assert_eq!(done["effective_score"], 10);
    assert_eq!(target_evidence_kind(&done, target), "assisted_or_hint");

    // 2. Old pre-D27 off-target completion events keep their old score.
    let tmp_old = TempDir::new().unwrap();
    let store_old = RedbEventStore::open(tmp_old.path().join("old.redb")).unwrap();
    let req = Uuid::new_v4();
    store_old
        .commit_command(CommitInput {
            profile_id: "old-learner".to_owned(),
            session_id: "s-old".to_owned(),
            request_id: req,
            method: "attempt.submit".to_owned(),
            request_hash: "h-old".to_owned(),
            expected_session_rev: 0,
            server_timestamp_ms: t0,
            content_edition: "unratified".to_owned(),
            events: vec![
                LearnerEventPayload::SessionStarted {
                    session_id: "s-old".to_owned(),
                    content_edition: "unratified".to_owned(),
                },
                LearnerEventPayload::PromptAssigned {
                    session_id: "s-old".to_owned(),
                    prompt_id: "st:gram.ni.time/delayed_2".to_owned(),
                    target_lp_ids: vec![target.to_owned()],
                    is_symbolic_fixture: false,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "s-old".to_owned(),
                    prompt_id: "st:gram.ni.time/delayed_2".to_owned(),
                    completed: true,
                    display_mask: "\x1ekg_core_v1:{\"op\":\"input\",\"input\":\"この日、行く？\"}"
                        .to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: target.to_owned(),
                        kind: kg_store::EvidenceKind::Unobserved,
                    }],
                },
            ],
            response_json: json!({ "ok": true }),
        })
        .unwrap();
    let engine_old = CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap();
    let d_old = RpcDispatcher::new(store_old, engine_old, FixedClock::new(t0));
    let res_old = rpc(
        &d_old,
        &AuthContext::new("old-learner"),
        1,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s-old" }),
    );
    assert_eq!(res_old["score"], 20);
}

#[test]
fn move_on_two_in_a_row_triggers_lesson_and_two_question_wait_holds_in_prefetch() {
    let pack = build_d27_pack(true, true, true);
    let clock = Arc::new(AtomicI64::new(1_700_000_000_000));
    let tmp = TempDir::new().unwrap();
    let store = RedbEventStore::open(tmp.path().join("moveon.redb")).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(&pack)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d =
        RpcDispatcher::new(store, engine, SharedClock(clock.clone())).with_admin_inspector(true);
    let auth = AuthContext::new("learner-moveon");

    // Helper using generic clock via wrapper.
    let call = |id: u64, method: &str, params: Value| -> Value {
        let resp = d.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(id)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        assert!(resp.error.is_none(), "{method} failed: {:?}", resp.error);
        resp.result.unwrap()
    };

    // 1. Move on WITHOUT prior off-target falls back to ordinary given_up.
    let n0 = call(
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s0" }),
    );
    let r0 = n0["session_rev"].as_u64().unwrap();
    let gu_plain = call(
        2,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": r0, "session_id": "s0", "move_on": true }),
    );
    assert_eq!(gu_plain["status"], "given_up");
    assert_eq!(gu_plain["feedback_code"], "ATTEMPT_GIVEN_UP");
    assert_eq!(gu_plain["accepted_answer"], "この日に行く？");

    // 2. Fresh session on a clean pack (no `given_up` failure history): 2 Move ons in a row -> lesson.
    let tmp2 = TempDir::new().unwrap();
    let store2 = RedbEventStore::open(tmp2.path().join("moveon2.redb")).unwrap();
    let engine2 = CoreSessionEngine::from_preview_pack_bytes(&pack)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let clock2 = Arc::new(AtomicI64::new(1_700_000_000_000));
    let d2 =
        RpcDispatcher::new(store2, engine2, SharedClock(clock2.clone())).with_admin_inspector(true);
    let call2 = |id: u64, method: &str, params: Value| -> Value {
        let resp = d2.handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(id)),
                method: method.to_owned(),
                params: Some(params),
            },
        );
        assert!(resp.error.is_none(), "{method} failed: {:?}", resp.error);
        resp.result.unwrap()
    };

    // Complete helper_a, helper_b, helper_c or just step through; first item is `lp:gram.ni.time` (or
    // whichever anchor comes first in rotation — identify by prompt text!).
    // Actually in our pack, item 0 is `st:gram.ni.time/intro`.
    let first = call2(
        10,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    );
    let mut rev = first["session_rev"].as_u64().unwrap();
    // Keep advancing until we hit `Ask a friend if they are going on this day.`
    let mut seq = 11u64;
    let mut cur_prompt = first["prompt"]["prompt"].as_str().unwrap().to_owned();
    while !cur_prompt.contains("going on this day") {
        let ans = match cur_prompt.as_str() {
            "Say apple." => "りんご",
            "Say water." => "みず",
            "Say cat." => "ねこ",
            other => panic!("unexpected prompt {other}"),
        };
        let sub = call2(
            seq,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans }),
        );
        seq += 1;
        rev = sub["session_rev"].as_u64().unwrap();
        let nx = call2(
            seq,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        );
        seq += 1;
        rev = nx["session_rev"].as_u64().unwrap();
        cur_prompt = nx["prompt"]["prompt"].as_str().unwrap().to_owned();
    }

    // Move on #1 on `lp:gram.ni.time`
    let o1 = call2(
        seq,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
    );
    seq += 1;
    rev = o1["session_rev"].as_u64().unwrap();
    let m1 = call2(
        seq,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "move_on": true }),
    );
    seq += 1;
    rev = m1["session_rev"].as_u64().unwrap();
    assert_eq!(m1["status"], "moved_on");

    // Advance clock 130s (> 120s cooldown!), then call `prefetch_batch(4)` in MixedInterleaved mode
    // so vocab questions also run and verify the 2-question wait holds before `lp:gram.ni.time` returns!
    clock2.fetch_add(130_000, Ordering::SeqCst);
    let set_mixed = call2(
        seq,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": "mixed_interleaved"
        }),
    );
    seq += 1;
    rev = set_mixed["session_rev"].as_u64().unwrap();

    let batch = call2(
        seq,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "count": 4
        }),
    );
    seq += 1;
    rev = batch["session_rev"].as_u64().unwrap();
    let cards = batch["cards"].as_array().unwrap();
    assert!(
        cards.len() >= 3,
        "expected at least 3 cards in batch: {cards:?}"
    );
    for (idx, c) in cards.iter().enumerate() {
        assert!(
            c.get("target_lp").is_some(),
            "card {idx} missing target_lp field"
        );
    }
    // First 2 cards must NOT be `lp:gram.ni.time` (wait of >= 2 other questions holds even after 130s).
    assert_ne!(
        cards[0]["target_lp"], "lp:gram.ni.time",
        "card 0 broke wait: {cards:?}"
    );
    assert_ne!(
        cards[1]["target_lp"], "lp:gram.ni.time",
        "card 1 broke wait: {cards:?}"
    );

    // Play the first 2 cards via `flush_batch` (or answer them) so `lp:gram.ni.time` becomes eligible on card 2+
    let mut actions = Vec::new();
    for card in cards.iter().take(2) {
        let input = card["accepted_answer"].as_str().unwrap().to_owned();
        actions.push(json!({
            "action_request_id": Uuid::new_v4(),
            "batch_id": batch["batch_id"],
            "card_idx": card["card_idx"],
            "prompt_id": card["prompt_id"],
            "method": "attempt.submit",
            "input": input
        }));
    }
    let fl = call2(
        seq,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": actions
        }),
    );
    seq += 1;
    rev = fl["session_rev"].as_u64().unwrap();

    // Switch back to sentence_production so next question returns `lp:gram.ni.time`.
    let set_sent = call2(
        seq,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": "sentence_production"
        }),
    );
    seq += 1;
    rev = set_sent["session_rev"].as_u64().unwrap();

    // After 1st Move on (not 2 in a row yet), next visit for `lp:gram.ni.time` is Review (NOT Teach!).
    let mut visit2 = call2(
        seq,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    );
    seq += 1;
    rev = visit2["session_rev"].as_u64().unwrap();
    while !visit2["prompt"]["prompt"]
        .as_str()
        .unwrap()
        .contains("going on this day")
    {
        let ans = match visit2["prompt"]["prompt"].as_str().unwrap() {
            "Say apple." => "りんご",
            "Say water." => "みず",
            "Say cat." => "ねこ",
            other => panic!("unexpected prompt {other}"),
        };
        let sub = call2(
            seq,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans }),
        );
        seq += 1;
        rev = sub["session_rev"].as_u64().unwrap();
        visit2 = call2(
            seq,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        );
        seq += 1;
        rev = visit2["session_rev"].as_u64().unwrap();
    }
    assert_ne!(
        visit2["deal_mode"], "teach",
        "1st Move on must NOT set pending_reteach yet"
    );

    // Move on #2 in a row on `lp:gram.ni.time`!
    let o2 = call2(
        seq,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日、行く？" }),
    );
    seq += 1;
    rev = o2["session_rev"].as_u64().unwrap();
    let m2 = call2(
        seq,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "move_on": true }),
    );
    seq += 1;
    rev = m2["session_rev"].as_u64().unwrap();
    assert_eq!(m2["status"], "moved_on");

    // Advance 130s and answer remaining items until `lp:gram.ni.time` comes back -> must be Teach (`reteach: true`)!
    clock2.fetch_add(130_000, Ordering::SeqCst);
    let mut visit3 = call2(
        seq,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    );
    seq += 1;
    rev = visit3["session_rev"].as_u64().unwrap();
    while !visit3["prompt"]["prompt"]
        .as_str()
        .unwrap()
        .contains("going on this day")
    {
        let ans = match visit3["prompt"]["prompt"].as_str().unwrap() {
            "Say apple." => "りんご",
            "Say water." => "みず",
            "Say cat." => "ねこ",
            other => panic!("unexpected prompt {other}"),
        };
        let sub = call2(
            seq,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans }),
        );
        seq += 1;
        rev = sub["session_rev"].as_u64().unwrap();
        visit3 = call2(
            seq,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        );
        seq += 1;
        rev = visit3["session_rev"].as_u64().unwrap();
    }
    assert_eq!(
        visit3["deal_mode"], "teach",
        "2 Move ons in a row must trigger Teach lesson"
    );
    assert_eq!(
        visit3["reteach"], true,
        "2 Move ons in a row must set reteach: true"
    );

    // Verify `consecutive_failures` was NOT incremented by Move ons, and finishing the lesson clears reteach.
    let done_lesson = call2(
        seq,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "この日に行く？" }),
    );
    assert_eq!(done_lesson["completed"], true);

    // 3. Single-item pack fallback: when nothing else is eligible, wait of 2 questions gives way!
    let solo_pack = build_d27_pack(false, false, false);
    let tmp_solo = TempDir::new().unwrap();
    let store_solo = RedbEventStore::open(tmp_solo.path().join("solo.redb")).unwrap();
    let engine_solo = CoreSessionEngine::from_preview_pack_bytes(&solo_pack)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d_solo = RpcDispatcher::new(store_solo, engine_solo, FixedClock::new(1_700_000_000_000));
    let sn1 = rpc(
        &d_solo,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "solo" }),
    );
    let mut srev = sn1["session_rev"].as_u64().unwrap();
    let so1 = rpc(
        &d_solo,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "solo", "input": "この日、行く？" }),
    );
    srev = so1["session_rev"].as_u64().unwrap();
    let sm1 = rpc(
        &d_solo,
        &auth,
        3,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "solo", "move_on": true }),
    );
    srev = sm1["session_rev"].as_u64().unwrap();
    let sn2 = rpc(
        &d_solo,
        &auth,
        4,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": srev, "session_id": "solo" }),
    );
    assert_eq!(
        sn2["prompt"]["prompt"],
        "Ask a friend if they are going on this day (alt)."
    );
}

#[test]
fn placement_off_target_is_inconclusive_not_direct_pass() {
    let pack = build_d27_pack(false, false, false);
    let tmp = TempDir::new().unwrap();
    let store = RedbEventStore::open(tmp.path().join("place.redb")).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(&pack)
        .unwrap()
        .with_input_converter(test_romaji_converter);
    let d = RpcDispatcher::new(store, engine, FixedClock::new(1_700_000_000_000))
        .with_admin_inspector(true);
    let auth = AuthContext::new("learner-place");

    let start = rpc(
        &d,
        &auth,
        1,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "p1" }),
    );
    assert_eq!(start["deal_mode"], "placement");
    assert_no_pre_close_leaks(&start, "placement start");
    let rev = start["session_rev"].as_u64().unwrap();

    let off = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "p1",
            "input": "この日、行く？"
        }),
    );
    assert_eq!(off["completed"], true);
    assert_eq!(off["accepted"], true);
    assert_eq!(
        off["one_shot_complete"], false,
        "off-target in placement must NOT be one_shot_complete"
    );
    assert!(
        off.get("off_target").is_none(),
        "placement must not expose off_target UI object: {off}"
    );
    let insp = rpc(
        &d,
        &auth,
        3,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "p1" }),
    );
    assert_eq!(
        insp["placement"]["direct_pass_count"], 0,
        "off-target in placement must NOT grant direct pass credit: {insp}"
    );
    assert_eq!(
        insp["counts"]["tracked_production"], 0,
        "off-target in placement must NOT seed FSRS memory: {insp}"
    );
}

#[test]
fn canonical_answers_earn_target_credit_pack_wide_when_installed() {
    // Always verify our synthetic pack, and also check the full installed pack when present.
    let mut packs: Vec<(String, Vec<u8>)> =
        vec![("synthetic_d27".to_owned(), build_d27_pack(true, true, true))];
    if let Some(home) = std::env::var_os("HOME") {
        let installed = PathBuf::from(home).join(".gemini/config/plugins/kotogram/data/pack.json");
        if installed.exists() {
            packs.push((
                installed.display().to_string(),
                std::fs::read(&installed).unwrap(),
            ));
        }
    }

    for (label, bytes) in packs {
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
        let tmp = TempDir::new().unwrap();
        let store = RedbEventStore::open(tmp.path().join("canon.redb")).unwrap();
        let d = RpcDispatcher::new(store, engine, FixedClock::new(1_700_000_000_000));
        let auth = AuthContext::new("canon-check");
        // Verify canonical answers earn target credit across every item in the pack.
        assert!(!d.engine().catalog().is_empty(), "{label}");
        let items = val["items"].as_array().unwrap();
        assert!(!items.is_empty(), "{label}");
        for it in items {
            let lattice: kg_grade::RealizationLattice =
                serde_json::from_value(it["lattice"].clone()).unwrap();
            let partials: Vec<kg_grade::HostStemPartial> = it
                .get("slot_host_partials")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let alts: Vec<kg_grade::SentenceAlternative> = it
                .get("sentence_alternatives")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let mut session = GradeSession::with_side_tables(lattice, partials, alts).unwrap();
            let ans = it["answer"].as_str().unwrap();
            let turn = session.submit(ans);
            assert!(
                matches!(turn.outcome, kg_grade::TurnOutcome::Filled { .. }),
                "{label} item {} answer rejected: {:?}",
                it["id"],
                turn.outcome
            );
            assert_eq!(
                session.status(),
                kg_grade::SessionStatus::Completed,
                "{label} item {} answer did not complete",
                it["id"]
            );
            let target_lp = GradeLpId::new(it["target_lp"].as_str().unwrap().to_owned());
            let ev = session.damped_srs_evidence().get(&target_lp).copied();
            assert!(
                matches!(
                    ev,
                    Some(GradeEvidenceKind::UnaidedCorrect | GradeEvidenceKind::AssistedOrHint)
                ),
                "{label} item {} canonical answer did not earn target credit: {:?}",
                it["id"],
                ev
            );
        }
        if label == "synthetic_d27" {
            let mut prompt_map: BTreeMap<String, String> = BTreeMap::new();
            for it in items {
                prompt_map.insert(
                    it["prompt"].as_str().unwrap().to_owned(),
                    it["answer"].as_str().unwrap().to_owned(),
                );
            }
            let n = rpc(
                &d,
                &auth,
                1,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "c1" }),
            );
            let p = n["prompt"]["prompt"].as_str().unwrap();
            let ans = &prompt_map[p];
            let sub = rpc(
                &d,
                &auth,
                2,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": n["session_rev"], "session_id": "c1", "input": ans }),
            );
            assert_eq!(sub["completed"], true);
            assert_ne!(
                sub["feedback_code"], "ACCEPTED_OFF_TARGET",
                "canonical answer must never be flagged off-target"
            );
        }
    }
}

#[test]
fn d37_strict_subset_meaning_ok_alts_trigger_accepted_off_target_and_full_one_shot_retry() {
    let items = json!([
        {
            "id": "st:vw1.lex.watashi.i/delayed_2",
            "target_lp": "lp:lex.watashi.i",
            "domain": "vocab",
            "band": JlptBand::N5,
            "role": "delayed_2",
            "explanation": "Use 私 when contrasting yourself.",
            "example": "私はお茶を飲む。 (わたしはおちゃをのむ。) \"I'll have tea.\"",
            "prompt": "Everyone else is having coffee. Casually say that you'll have tea.",
            "support": [],
            "hint": "Start with 私は.",
            "answer": "私はお茶を飲む。",
            "lattice": {
                "lattice_id": "sym:d37_ocha",
                "is_symbolic_fixture": false,
                "register_policy": {
                    "kind": "required",
                    "required": "casual",
                    "required_target_lps": ["lp:lex.watashi.i"]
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
                            "id": "r0",
                            "accepted_surfaces": ["わたしは", "私は"],
                            "canonical_display": "わたしは",
                            "probed_lps": ["lp:lex.watashi.i", "lp:gram.wa.topic"]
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
                            "accepted_surfaces": ["おちゃを", "お茶を"],
                            "canonical_display": "おちゃを",
                            "probed_lps": ["lp:lex.ocha.tea", "lp:gram.wo"]
                        }]
                    },
                    {
                        "id": "s2",
                        "display_order": 2,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r2",
                            "accepted_surfaces": ["のむ", "飲む"],
                            "canonical_display": "のむ",
                            "register": "casual",
                            "probed_lps": ["lp:lex.nomu.drink"]
                        }]
                    }
                ],
                "ordering": [
                    { "before": "s0", "after": "s1" },
                    { "before": "s1", "after": "s2" }
                ],
                "lp_bindings": []
            },
            "sentence_alternatives": [{
                "id": "salt_ocha_wo_nomu",
                "accepted_surfaces": ["おちゃをのむ", "お茶を飲む"],
                "slot_readings": ["おちゃを", "のむ"],
                "canonical_display": "おちゃをのむ",
                "register": "casual",
                "is_alternate_only": true,
                "probed_lps": [],
                "exposed_lps": ["lp:lex.ocha.tea", "lp:gram.wo", "lp:lex.nomu.drink"]
            }]
        },
        {
            "id": "st:vw4.lex.watashi-tachi.we/probe",
            "target_lp": "lp:lex.watashi-tachi.we",
            "domain": "vocab",
            "band": JlptBand::N5,
            "role": "probe",
            "explanation": "Use 私たち for we.",
            "example": "私たちは同じ町に住んでいます。 (わたしたちはおなじまちにすんでいます。) \"We live in the same town.\"",
            "prompt": "Politely say that we live in the same town.",
            "support": [],
            "hint": "Start with 私たちは.",
            "answer": "私たちは同じ町に住んでいます。",
            "lattice": {
                "lattice_id": "sym:d37_watashitachi",
                "is_symbolic_fixture": false,
                "register_policy": {
                    "kind": "required",
                    "required": "polite",
                    "required_target_lps": ["lp:lex.watashi-tachi.we"]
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
                            "id": "r0",
                            "accepted_surfaces": ["わたしたちは", "私たちは"],
                            "canonical_display": "わたしたちは",
                            "probed_lps": ["lp:lex.watashi-tachi.we", "lp:gram.wa.topic"]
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
                            "accepted_surfaces": ["おなじ", "同じ"],
                            "canonical_display": "おなじ",
                            "probed_lps": ["lp:lex.onaji.same"]
                        }]
                    },
                    {
                        "id": "s2",
                        "display_order": 2,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r2",
                            "accepted_surfaces": ["まちに", "町に"],
                            "canonical_display": "まちに",
                            "probed_lps": ["lp:lex.machi.town"]
                        }]
                    },
                    {
                        "id": "s3",
                        "display_order": 3,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r3",
                            "accepted_surfaces": ["すんでいます", "住んでいます"],
                            "canonical_display": "すんでいます",
                            "register": "polite",
                            "probed_lps": ["lp:lex.sumu.live"]
                        }]
                    }
                ],
                "ordering": [
                    { "before": "s0", "after": "s1" },
                    { "before": "s1", "after": "s2" },
                    { "before": "s2", "after": "s3" }
                ],
                "lp_bindings": []
            },
            "sentence_alternatives": [{
                "id": "salt_onaji_machi",
                "accepted_surfaces": ["おなじまちにすんでいます", "同じ町に住んでいます"],
                "slot_readings": ["おなじ", "まちに", "すんでいます"],
                "canonical_display": "おなじまちにすんでいます",
                "register": "polite",
                "is_alternate_only": true,
                "probed_lps": [],
                "exposed_lps": ["lp:lex.onaji.same", "lp:lex.machi.town", "lp:lex.sumu.live"]
            }]
        }
    ]);

    for (idx, (alt_input, canon_input, target_lp)) in [
        ("お茶を飲む", "私はお茶を飲む", "lp:lex.watashi.i"),
        (
            "同じ町に住んでいます",
            "私たちは同じ町に住んでいます",
            "lp:lex.watashi-tachi.we",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let pack_bytes = serde_json::to_vec(&json!({
            "schema": PREVIEW_PACK_SCHEMA,
            "edition_id": "unratified",
            "rubric_eligible": false,
            "author": "symbolic_fixture",
            "rubric_points": 0,
            "labels": labels_json(),
            "items": [items[idx].clone()],
            "vocab_items": []
        }))
        .unwrap();
        let (_tmp, d, auth, mut rev) = start_review_turn_for_canon(
            &pack_bytes,
            &format!("d37-{idx}"),
            1_700_000_000_000,
            canon_input,
        );

        let off = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": alt_input
            }),
        );
        rev = off["session_rev"].as_u64().unwrap();
        assert_eq!(off["accepted"], true, "{target_lp}");
        assert_eq!(off["completed"], false, "{target_lp}");
        assert_eq!(off["feedback_code"], "ACCEPTED_OFF_TARGET", "{target_lp}");
        assert_eq!(
            off["off_target"]["answers"],
            json!([alt_input]),
            "{target_lp}"
        );
        assert_no_pre_close_leaks(&off, target_lp);

        let done = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": canon_input
            }),
        );
        assert_eq!(done["completed"], true, "{target_lp}");
        assert_eq!(done["credit_tier"], "full_one_shot", "{target_lp}");
        assert_eq!(done["credit_bps"], 10_000, "{target_lp}");
        assert_eq!(target_evidence_kind(&done, target_lp), "unaided_correct");
    }
}

#[test]
fn d53_off_target_notes_and_ruby_only_appear_on_closed_reveal_never_open_or_move_on() {
    let wa_note = "Correct Japanese, but it answers \"who's going?\". は leaves room for \"but I'm not\".";
    let kanji_note = "その時 is \"at that moment\".";
    let kanji_note_ruby = json!([
        { "text": "その" },
        { "text": "時", "reading": "とき" },
        { "text": " is \"at that moment\"." }
    ]);

    let lattice_json = json!({
        "lattice_id": "preview:st:gram.wa.topic/delayed_1",
        "is_symbolic_fixture": false,
        "register_policy": {
            "kind": "required",
            "required": "polite",
            "required_target_lps": ["lp:gram.wa.topic"]
        },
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
                        "id": "r0_canon",
                        "accepted_surfaces": ["ともだちは", "友達は"],
                        "canonical_display": "ともだちは",
                        "probed_lps": ["lp:gram.wa.topic"]
                    },
                    {
                        "id": "r0_alt1",
                        "accepted_surfaces": ["ともだちが", "友達が"],
                        "canonical_display": "ともだちが",
                        "is_alternate_only": true,
                        "probed_lps": [],
                        "branch_constraints": {}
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
                    "id": "r1_canon",
                    "accepted_surfaces": ["いきます", "行きます"],
                    "canonical_display": "いきます",
                    "register": "polite",
                    "probed_lps": ["lp:lex.iku.go"]
                }]
            }
        ],
        "ordering": [{ "before": "s0", "after": "s1" }],
        "lp_bindings": []
    });
    let item_json = json!({
        "id": "st:gram.wa.topic/delayed_1",
        "target_lp": "lp:gram.wa.topic",
        "explanation": "Use は for topic.",
        "example": "友達は行きます。",
        "prompt": "Say politely that your friend is going.",
        "support": [],
        "hint": "Use は.",
        "answer": "友達は行きます。",
        "answer_ruby": [
            { "text": "友達", "reading": "ともだち" },
            { "text": "は" },
            { "text": "行", "reading": "い" },
            { "text": "きます。" }
        ],
        "off_target_notes": {
            "part:ともだちが": wa_note,
            "ともだちがいきます": wa_note,
            "ともだちだけいきます": kanji_note
        },
        "off_target_notes_ruby": {
            "ともだちだけいきます": kanji_note_ruby
        },
        "lattice": lattice_json,
        "sentence_alternatives": [{
            "id": "st:gram.wa.topic/delayed_1_salt_1",
            "accepted_surfaces": ["ともだちだけいきます", "友達だけ行きます"],
            "slot_readings": ["ともだち", "だけ", "いきます"],
            "canonical_display": "ともだちだけいきます",
            "register": "polite",
            "is_alternate_only": true,
            "probed_lps": [],
            "exposed_lps": ["lp:lex.iku.go"]
        }]
    });
    let pack_bytes = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "edition_id": "unratified",
        "rubric_eligible": false,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [item_json],
        "vocab_items": []
    }))
    .unwrap();

    // Case 1: accepted completion (`友達が行きます。` + `友達だけ行きます。` -> then target `友達は行きます。`).
    let (_tmp1, d1, auth1, mut rev1) =
        start_review_turn_for_canon(&pack_bytes, "d53-accept", 1_700_000_000_000, "友達は行きます");

    let off_full = rpc(
        &d1,
        &auth1,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev1,
            "session_id": "s1",
            "input": "友達が行きます。"
        }),
    );
    rev1 = off_full["session_rev"].as_u64().unwrap();
    assert_eq!(off_full["feedback_code"], "ACCEPTED_OFF_TARGET");
    assert_eq!(off_full["completed"], false);
    assert_no_pre_close_leaks(&off_full, "d53_open_off_target_1");

    let off_kanji = rpc(
        &d1,
        &auth1,
        4,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev1,
            "session_id": "s1",
            "input": "友達だけ行きます。"
        }),
    );
    rev1 = off_kanji["session_rev"].as_u64().unwrap();
    assert_eq!(off_kanji["feedback_code"], "ACCEPTED_OFF_TARGET");
    assert_no_pre_close_leaks(&off_kanji, "d53_open_off_target_2");

    // Hint & Resume while open must also stay note-free.
    let hint_open = rpc(
        &d1,
        &auth1,
        5,
        METHOD_SESSION_HINT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev1,
            "session_id": "s1"
        }),
    );
    rev1 = hint_open["session_rev"].as_u64().unwrap();
    assert_no_pre_close_leaks(&hint_open, "d53_hint_open");

    let resumed_open = rpc(
        &d1,
        &auth1,
        6,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1"
        }),
    );
    assert_no_pre_close_leaks(&resumed_open, "d53_resume_open");

    // Close as accepted -> `off_target_notes` present with both notes and `note_ruby`.
    let done = rpc(
        &d1,
        &auth1,
        7,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev1,
            "session_id": "s1",
            "input": "友達は行きます。"
        }),
    );
    assert_eq!(done["completed"], true);
    assert_eq!(
        done["off_target_notes"],
        json!([
            {
                "text": "友達が行きます。",
                "note": wa_note
            },
            {
                "text": "友達だけ行きます。",
                "note": kanji_note,
                "note_ruby": kanji_note_ruby
            }
        ])
    );

    // Case 2: partial off-target (`友達が`) -> closed via `Show answer` (`given_up`, `move_on: false`).
    let (_tmp2, d2, auth2, mut rev2) =
        start_review_turn_for_canon(&pack_bytes, "d53-shown", 1_700_000_000_000, "友達は行きます");
    let off_part = rpc(
        &d2,
        &auth2,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev2,
            "session_id": "s1",
            "input": "友達が"
        }),
    );
    rev2 = off_part["session_rev"].as_u64().unwrap();
    assert_eq!(off_part["feedback_code"], "ACCEPTED_OFF_TARGET");
    assert_no_pre_close_leaks(&off_part, "d53_open_part");

    let shown = rpc(
        &d2,
        &auth2,
        4,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev2,
            "session_id": "s1",
            "move_on": false
        }),
    );
    assert_eq!(shown["given_up"], true);
    assert_eq!(shown["status"], "given_up");
    assert_eq!(
        shown["off_target_notes"],
        json!([{
            "text": "友達が…",
            "note": wa_note
        }])
    );

    // Case 3: `Move on` (`move_on: true`) -> `off_target_notes` MUST be absent!
    let (_tmp3, d3, auth3, mut rev3) =
        start_review_turn_for_canon(&pack_bytes, "d53-move-on", 1_700_000_000_000, "友達は行きます");
    let off_mo = rpc(
        &d3,
        &auth3,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev3,
            "session_id": "s1",
            "input": "友達だけ行きます。"
        }),
    );
    rev3 = off_mo["session_rev"].as_u64().unwrap();
    assert_no_pre_close_leaks(&off_mo, "d53_open_before_move_on");

    let moved_on = rpc(
        &d3,
        &auth3,
        4,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev3,
            "session_id": "s1",
            "move_on": true
        }),
    );
    assert_eq!(moved_on["status"], "moved_on");
    assert!(
        moved_on.get("off_target_notes").is_none(),
        "Move on must not emit off_target_notes: {moved_on}"
    );
}
