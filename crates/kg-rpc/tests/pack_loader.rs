#![forbid(unsafe_code)]

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, DealMode, ERR_INVALID_PARAMS, FixedClock,
    JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, METHOD_ADMIN_SRS_INSPECTOR,
    METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT, METHOD_PROFILE_BOOST_DAILY_NEW,
    METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT,
    METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE, PREVIEW_PACK_SCHEMA, PackLoadError,
    RpcDispatcher, SessionEngine, parse_preview_pack_bytes,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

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
];

fn assert_no_forbidden_keys(value: &Value, label: &str) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                    "forbidden pre-close key '{k}' in {label}: {value}"
                );
                assert_no_forbidden_keys(v, label);
            }
        }
        Value::Array(items) => {
            for item in items {
                assert_no_forbidden_keys(item, label);
            }
        }
        _ => {}
    }
}

fn assert_pre_close_clean(result: &Value, extra_secrets: &[&str], label: &str) {
    assert_no_forbidden_keys(result, label);
    let raw = serde_json::to_string(result).unwrap();
    for needle in extra_secrets {
        assert!(
            !raw.contains(needle),
            "forbidden pre-close substring '{needle}' leaked in {label}: {raw}"
        );
    }
    for marker in ["[___]", ":FILLED", "＿＿", "kg_core_v1", "core_deal"] {
        assert!(
            !raw.contains(marker),
            "forbidden internal marker '{marker}' leaked in {label}: {raw}"
        );
    }
}

struct SharedClock(Arc<AtomicI64>);

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn rpc<E: SessionEngine, C: Clock>(
    d: &RpcDispatcher<RedbEventStore, E, C>,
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

/// Synthetic 2-LP, 3-item `kotogram-dev-preview/v1` fixture using non-lexical kana syllables.
fn synthetic_pack_json() -> Value {
    json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "LBL_PREVIEW",
            "teach": "LBL_TEACH",
            "example": "LBL_EXAMPLE",
            "practice": "LBL_PRACTICE",
            "so_far": "LBL_SO_FAR",
            "more_needed": "[LBL_MORE]",
            "placed": "LBL_PLACED",
            "not_placed": "LBL_NOT_PLACED",
            "duplicate": "LBL_DUPLICATE",
            "bind": "LBL_BIND",
            "register_mismatch": "LBL_REG_MISMATCH",
            "order": "LBL_ORDER",
            "complete": "LBL_COMPLETE",
            "hint": "LBL_HINT",
            "answer": "LBL_ANSWER",
            "challenge": "LBL_CHALLENGE",
            "actions": "LBL_ACTIONS",
            "continue": "LBL_CONTINUE",
            "stop": "LBL_STOP",
            "again": "LBL_AGAIN",
            "saved": "LBL_SAVED",
            "review": "LBL_REVIEW"
        },
        "items": [
            {
                "id": "st:sym.a/intro",
                "target_lp": "lp:sym.a",
                "explanation": "EXP_A_SECRET",
                "example": "EX_A_SECRET",
                "prompt": "PROMPT_A1",
                "support": ["SUP_A1"],
                "hint": "HINT_A1_SECRET",
                "answer": "ANS_A1_SECRET",
                "lattice": {
                    "lattice_id": "lat:a1",
                    "is_symbolic_fixture": false,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:sym.a"]
                    },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "slot_a_first",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_a1_1",
                                    "accepted_surfaces": ["ぱぴ", "ぱぴー"],
                                    "canonical_display": "ぱぴ",
                                    "probed_lps": ["lp:sym.a_lead"]
                                },
                                {
                                    "id": "r_a1_nm",
                                    "accepted_surfaces": ["ぬぽ"],
                                    "canonical_display": "ぬぽ",
                                    "is_contrast_near_miss": true,
                                    "contrast_failed_lps": ["lp:sym.a"],
                                    "contrast_code": "nm_code"
                                }
                            ]
                        },
                        {
                            "id": "slot_a_second",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_a1_2_plain",
                                    "accepted_surfaces": ["ぷぺ"],
                                    "canonical_display": "ぷぺ",
                                    "register": "plain",
                                    "probed_lps": ["lp:sym.a_plain"]
                                },
                                {
                                    "id": "r_a1_2_polite",
                                    "accepted_surfaces": ["ぽぱ"],
                                    "canonical_display": "ぽぱ",
                                    "register": "polite",
                                    "probed_lps": ["lp:sym.a"]
                                }
                            ]
                        }
                    ],
                    "ordering": [
                        { "before": "slot_a_first", "after": "slot_a_second" }
                    ],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:sym.a/probe",
                "target_lp": "lp:sym.a",
                "explanation": "EXP_A_SECRET",
                "example": "EX_A2_SECRET",
                "prompt": "PROMPT_A2",
                "support": ["SUP_A2"],
                "hint": "HINT_A2_SECRET",
                "answer": "ANS_A2_SECRET",
                "lattice": {
                    "lattice_id": "lat:a2",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "slot_a2",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_a2",
                                    "accepted_surfaces": ["まみ"],
                                    "canonical_display": "まみ",
                                    "probed_lps": ["lp:sym.a"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:sym.b/intro",
                "target_lp": "lp:sym.b",
                "explanation": "EXP_B_SECRET",
                "example": "EX_B_SECRET",
                "prompt": "PROMPT_B1",
                "support": ["SUP_B1"],
                "hint": "HINT_B1_SECRET",
                "answer": "ANS_B1_SECRET",
                "lattice": {
                    "lattice_id": "lat:b1",
                    "is_symbolic_fixture": false,
                    "register_policy": {
                        "kind": "required",
                        "required": "plain",
                        "required_target_lps": ["lp:sym.b"]
                    },
                    "terminal_punctuation": "",
                    "slots": [
                        {
                            "id": "slot_b1",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_b1_plain",
                                    "accepted_surfaces": ["ぬね"],
                                    "canonical_display": "ぬね",
                                    "register": "plain",
                                    "probed_lps": ["lp:sym.b"]
                                }
                            ]
                        },
                        {
                            "id": "slot_b2",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_b2",
                                    "accepted_surfaces": ["ぴぽ"],
                                    "canonical_display": "ぴぽ",
                                    "probed_lps": ["lp:sym.b_aux"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ]
    })
}

fn synthetic_pack_bytes() -> Vec<u8> {
    serde_json::to_vec(&synthetic_pack_json()).unwrap()
}

const ALL_INTERNAL_SECRETS: &[&str] = &[
    "st:sym.a/intro",
    "st:sym.a/probe",
    "st:sym.b/intro",
    "lp:sym.a",
    "lp:sym.a_lead",
    "lp:sym.a_plain",
    "lp:sym.b",
    "lp:sym.b_aux",
    "slot_a_first",
    "slot_a_second",
    "slot_a2",
    "slot_b1",
    "slot_b2",
    "lat:a1",
    "lat:a2",
    "lat:b1",
    "ANS_A1_SECRET",
    "ANS_A2_SECRET",
    "ANS_B1_SECRET",
];

#[test]
fn pack_loader_rejects_invalid_packs_with_sanitized_static_errors() {
    let base = synthetic_pack_json();

    let mut bad_schema = base.clone();
    bad_schema["schema"] = json!("kotogram-preview/v999");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_schema).unwrap()).unwrap_err(),
        PackLoadError::UnsupportedSchema
    );

    let mut nonzero_pts = base.clone();
    nonzero_pts["rubric_points"] = json!(5);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&nonzero_pts).unwrap()).unwrap_err(),
        PackLoadError::NonZeroRubricPoints
    );

    let mut empty_items = base.clone();
    empty_items["items"] = json!([]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&empty_items).unwrap()).unwrap_err(),
        PackLoadError::EmptyItems
    );

    let mut dup_id = base.clone();
    dup_id["items"][1]["id"] = json!("st:sym.a/intro");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&dup_id).unwrap()).unwrap_err(),
        PackLoadError::DuplicateItemId
    );

    let mut ctrl_char = base.clone();
    ctrl_char["items"][0]["prompt"] = json!("bad\x00prompt");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&ctrl_char).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut blank_label = base.clone();
    blank_label["labels"]["teach"] = json!("   ");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&blank_label).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_lattice = base.clone();
    bad_lattice["items"][0]["lattice"]["slots"] = json!([]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_lattice).unwrap()).unwrap_err(),
        PackLoadError::InvalidLattice
    );

    let tmp = TempDir::new().unwrap();
    let secret_path = tmp.path().join("secret-folder-42/missing.json");
    let err = CoreSessionEngine::from_preview_pack_path(&secret_path).unwrap_err();
    assert_eq!(err, PackLoadError::ReadFailed);
    assert!(!err.static_message().contains("secret-folder-42"));
    assert!(!err.to_string().contains("secret-folder-42"));
}

#[test]
fn pack_teach_card_forwards_optional_example_parts_only_when_present() {
    let auth = AuthContext::new("pack-learner");
    let teach_card = |pack: &Value| {
        let tmp = TempDir::new().unwrap();
        let bytes = serde_json::to_vec(pack).unwrap();
        let d = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("teach_parts.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(1_700_000_000_000),
        );
        let next = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_pre_close_clean(&next, ALL_INTERNAL_SECRETS, "teach parts");
        let begin = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_pre_close_clean(&begin, &["TGT_", "EX_PART_"], "practice after teach parts");
        next["prompt"]["teaching"].clone()
    };

    let mut pack = synthetic_pack_json();
    assert_eq!(
        teach_card(&pack),
        json!({
            "explanation": "EXP_A_SECRET",
            "example": "EX_A_SECRET",
            "support": ["SUP_A1"],
        })
    );

    pack["items"][0]["target_surface"] = json!("TGT_SURFACE");
    pack["items"][0]["example_ja"] = json!("EX_PART_JA");
    pack["items"][0]["example_en"] = json!("EX_PART_EN");
    assert_eq!(
        teach_card(&pack),
        json!({
            "explanation": "EXP_A_SECRET",
            "example": "EX_A_SECRET",
            "support": ["SUP_A1"],
            "target_surface": "TGT_SURFACE",
            "example_ja": "EX_PART_JA",
            "example_en": "EX_PART_EN",
        })
    );

    pack["items"][0]["target_reading"] = json!("  ");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&pack).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
}

#[test]
fn pack_teach_practice_review_lifecycle_restart_hints_give_up_and_zero_leaks() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("pack_lifecycle.redb");
    let auth = AuthContext::new("pack-learner");
    let bytes = synthetic_pack_bytes();
    let t0 = 1_700_000_000_000i64;

    // Request an initial Teach card for unseen lp:sym.a.
    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
        assert!(engine.is_pack_backed());
        assert_eq!(engine.pack_sha256().unwrap().len(), 64);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(t0),
        );

        let next1 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(next1["deal_mode"], "teach");
        assert_eq!(next1["stage"], "teaching");
        assert_eq!(next1["kind"], "new");
        assert_eq!(next1["rubric_points"], 0);
        assert_eq!(next1["prompt"]["status"], "teaching");
        assert_eq!(next1["prompt"]["rubric_points_eligible"], false);
        assert_eq!(next1["prompt"]["teaching"]["explanation"], "EXP_A_SECRET");
        assert_eq!(next1["prompt"]["teaching"]["example"], "EX_A_SECRET");
        assert_eq!(next1["prompt"]["teaching"]["support"], json!(["SUP_A1"]));
        assert_pre_close_clean(&next1, ALL_INTERNAL_SECRETS, "teach1 internal secrets");
        assert_pre_close_clean(&next1, &["HINT_A1_SECRET"], "teach1 hint");

        // Hint cannot be requested while still on the teaching card.
        let early_hint = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        );
        assert_eq!(early_hint.error.unwrap().code, ERR_INVALID_PARAMS);
    }

    // Restart and rebuild derived tables mid-Teach, verify resume restores Teach,
    // and confirm empty attempt.submit transitions to scaffolded Practice (hiding explanation/example).
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 1_000),
        );

        let resume_teach = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resume_teach["deal_mode"], "teach");
        assert_eq!(resume_teach["stage"], "teaching");
        assert_eq!(resume_teach["active_prompt"]["status"], "teaching");
        assert_eq!(
            resume_teach["active_prompt"]["teaching"]["explanation"],
            "EXP_A_SECRET"
        );
        assert_pre_close_clean(&resume_teach, ALL_INTERNAL_SECRETS, "resume teach");

        let begin = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(begin["completed"], false);
        assert_eq!(begin["feedback_code"], "BEGIN_PRACTICE");
        assert_eq!(begin["deal_mode"], "practice");
        assert_eq!(begin["stage"], "practice");
        assert_eq!(begin["scaffolded"], true);
        assert_eq!(begin["prompt"]["prompt"], "PROMPT_A1");
        assert_eq!(begin["prompt"]["support"], json!(["SUP_A1"]));
        assert_eq!(begin["prompt"]["required_register"], "polite");
        assert!(begin["prompt"].get("teaching").is_none());
        assert_pre_close_clean(
            &begin,
            &[
                "EXP_A_SECRET",
                "EX_A_SECRET",
                "HINT_A1_SECRET",
                "ぱぴ",
                "ぽぱ",
            ],
            "begin practice",
        );

        // Alternate surface `ぱぴー` is preserved from full lattice!
        let fill1 = rpc(
            &d,
            &auth,
            5,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 2,
                "session_id": "s1",
                "input": "ぱぴー"
            }),
        )
        .result
        .unwrap();
        assert_eq!(fill1["accepted"], true);
        assert_eq!(fill1["placed_fragments"], json!(["ぱぴ"]));
        assert_eq!(fill1["collapsed_partial"], "ぱぴ___");
        assert_pre_close_clean(
            &fill1,
            &["EXP_A_SECRET", "EX_A_SECRET", "HINT_A1_SECRET", "ぽぱ"],
            "apply1 practice",
        );
    }

    // Restart mid-Practice, complete the scaffolded turn, verify evidence is capped to
    // assisted_or_hint (NOT unaided_correct!), and confirm the next turn teaches unseen lp:sym.b.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 2_000),
        );

        let resume_prac = rpc(
            &d,
            &auth,
            7,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resume_prac["deal_mode"], "practice");
        assert_eq!(resume_prac["active_prompt"]["scaffolded"], true);
        assert_eq!(
            resume_prac["active_prompt"]["teaching"]["explanation"],
            "EXP_A_SECRET"
        );
        assert_eq!(
            resume_prac["active_prompt"]["placed_fragments"],
            json!(["ぱぴ"])
        );
        assert_eq!(resume_prac["active_prompt"]["collapsed_partial"], "ぱぴ___");
        assert_pre_close_clean(&resume_prac, &["HINT_A1_SECRET", "ぽぱ"], "resume practice");

        let done1 = rpc(
            &d,
            &auth,
            8,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "input": "ぽぱ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(done1["completed"], true);
        assert_eq!(done1["prompt_id"], "st:sym.a/intro");
        assert_eq!(done1["scaffolded"], true);
        assert_eq!(done1["completed_sentence"], "ぱぴ ぽぱ。");
        assert_eq!(done1["collapsed_partial"], "ぱぴぽぱ。");
        assert_eq!(done1["one_shot_complete"], false);
        assert_eq!(done1["iterative_partial_credit"], true);
        assert_eq!(done1["credit_bps"], 7_000);
        assert_eq!(
            done1["closure_evidence"],
            json!([
                { "lp_id": "lp:sym.a", "kind": "assisted_or_hint" },
                { "lp_id": "lp:sym.a_lead", "kind": "assisted_or_hint" },
            ])
        );

        // Teaching-on-screen first try must NOT enter FSRS-7 as unaided recall.
        let sum1 = rpc(&d, &auth, 9, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum1["scheduler"]["tracked_lp_count"], 0);

        // Next turn (within 120s cooldown) teaches unseen lp:sym.b.
        let next2 = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(next2["deal_mode"], "teach");
        assert_eq!(next2["prompt"]["teaching"]["explanation"], "EXP_B_SECRET");

        // Advance to practice; verify `Register::Plain` required policy renders `"plain"`.
        let begin2 = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(begin2["prompt"]["required_register"], "plain");

        // Single item-level hint reveals HINT_B1_SECRET; second hint returns NO_MORE_HINTS.
        let hint1 = rpc(
            &d,
            &auth,
            12,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(hint1["hint_applied"], true);
        assert_eq!(hint1["hint_text"], "HINT_B1_SECRET");
        assert_eq!(hint1["hints_exhausted"], true);

        let hint2 = rpc(
            &d,
            &auth,
            13,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 7, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(hint2["hint_applied"], false);
        assert_eq!(hint2["cue_code"], "NO_MORE_HINTS");

        // Resume shows preserved hint cue and exhaustion flag.
        let resume_hint = rpc(
            &d,
            &auth,
            14,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(
            resume_hint["active_prompt"]["hint_cues"],
            json!(["HINT_B1_SECRET"])
        );
        assert_eq!(resume_hint["active_prompt"]["hints_exhausted"], true);

        // Give up on lp:sym.b: untouched slots emit Unobserved; post-close reveals accepted_answer.
        let give_up = rpc(
            &d,
            &auth,
            15,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 8, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(give_up["given_up"], true);
        assert_eq!(give_up["accepted_answer"], "ANS_B1_SECRET");
        assert_eq!(
            give_up["recorded_evidence"],
            json!([
                { "lp_id": "lp:sym.b", "kind": "unobserved" },
                { "lp_id": "lp:sym.b_aux", "kind": "unobserved" },
            ])
        );

        // Turn 3 (still within 120s cooldown): both LPs introduced, revisits lp:sym.a using
        // least-recently-served `st:sym.a/probe` as unscaffolded `practice` (NO teaching, NO support).
        let next3 = rpc(
            &d,
            &auth,
            16,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 9, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(next3["deal_mode"], "practice");
        assert_eq!(next3["stage"], "practice");
        assert_eq!(next3["prompt"]["scaffolded"], false);
        assert_eq!(next3["prompt"]["prompt"], "PROMPT_A2");
        assert!(next3["prompt"].get("teaching").is_none());
        assert!(next3["prompt"].get("support").is_none());
        assert_pre_close_clean(
            &next3,
            &[
                "EXP_A_SECRET",
                "EX_A2_SECRET",
                "SUP_A2",
                "HINT_A2_SECRET",
                "ANS_A2_SECRET",
                "まみ",
            ],
            "unscaffolded practice next3",
        );

        let done3 = rpc(
            &d,
            &auth,
            17,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 10,
                "session_id": "s1",
                "input": "まみ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(done3["completed"], true);
        assert_eq!(done3["prompt_id"], "st:sym.a/probe");
        assert_eq!(done3["one_shot_complete"], true);
        assert_eq!(done3["iterative_partial_credit"], false);
        assert_eq!(done3["credit_bps"], 10_000);
        assert_eq!(
            done3["closure_evidence"],
            json!([{ "lp_id": "lp:sym.a", "kind": "unaided_correct" }])
        );

        let sum3 = rpc(&d, &auth, 18, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum3["scheduler"]["tracked_lp_count"], 1);
    }

    // Advance the clock by 30 days and verify FSRS-7 DueReview returns `deal_mode: "review"` with
    // zero teaching/support/answer leaks.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 30 * 86_400_000),
        );
        let rev_next = rpc(
            &d,
            &auth,
            19,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 11, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(rev_next["deal_mode"], DealMode::Review.as_str());
        assert_eq!(rev_next["kind"], "review");
        assert_eq!(rev_next["prompt"]["scaffolded"], false);
        assert!(rev_next["prompt"].get("teaching").is_none());
        assert!(rev_next["prompt"].get("support").is_none());
        assert_pre_close_clean(
            &rev_next,
            &[
                "EXP_A_SECRET",
                "EX_A_SECRET",
                "SUP_A1",
                "HINT_A1_SECRET",
                "ぱぴ",
                "ぽぱ",
            ],
            "review turn",
        );
    }
}

#[test]
fn pack_teach_only_cooldown_review_and_leech_reteach_after_consecutive_lapses() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("leech.redb");
    let auth = AuthContext::new("leech-learner");
    let bytes = synthetic_pack_bytes();
    let t0 = 1_700_000_000_000i64;

    // 1. Teach lp:sym.a and complete cleanly (AssistedOrHint only).
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0),
        );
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
        // Abandoning while still on teaching card keeps lp:sym.a eligible for Teach.
        let gu0 = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(gu0["given_up"], true);

        let n1b = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n1b["deal_mode"], "teach");
        assert_eq!(n1b["prompt"]["teaching"]["explanation"], "EXP_B_SECRET");
        let _ = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let _ = rpc(
            &d,
            &auth,
            5,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 4,
                "session_id": "s1",
                "input": "ぬね ぴぽ"
            }),
        )
        .result
        .unwrap();
    }

    // 2. Advance 130s (> 120s cooldown): Teach-only lp:sym.b is prioritized as Review before lp:sym.a!
    // Trigger failure #1 via give_up.
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 130_000),
        );
        let n2 = rpc(
            &d,
            &auth,
            6,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n2["deal_mode"], "review");
        assert_eq!(n2["prompt"]["prompt"], "PROMPT_B1");
        let _ = rpc(
            &d,
            &auth,
            7,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1" }),
        )
        .result
        .unwrap();
    }

    // 3. Advance another 130s: still Review (only 1 failure < threshold 2). Trigger failure #2.
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 260_000),
        );
        let n3 = rpc(
            &d,
            &auth,
            8,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 7, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n3["deal_mode"], "review");
        assert_eq!(n3["prompt"]["prompt"], "PROMPT_B1");
        let _ = rpc(
            &d,
            &auth,
            9,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 8, "session_id": "s1" }),
        )
        .result
        .unwrap();
    }

    // 4. Advance 300s (> 240s exponential leech backoff): lp:sym.b re-enters `deal_mode: "teach"`!
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 560_000),
        );
        let n4 = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 9, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n4["deal_mode"], "teach");
        assert_eq!(n4["prompt"]["teaching"]["explanation"], "EXP_B_SECRET");
        // Complete the re-teach turn.
        let _ = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 10,
                "session_id": "s1",
                "input": "ぬね ぴぽ"
            }),
        )
        .result
        .unwrap();
    }

    // 5. Advance 130s: back to Review after completing the re-teach!
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 690_000),
        );
        let n5 = rpc(
            &d,
            &auth,
            12,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 11, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n5["deal_mode"], "review");
        assert_eq!(n5["prompt"]["prompt"], "PROMPT_B1");
    }
}

fn mock_romaji_converter(raw: &str) -> String {
    match raw.trim() {
        "papi" => "ぱぴ".to_owned(),
        "popa" => "ぽぱ".to_owned(),
        other => other.to_owned(),
    }
}

#[test]
fn pack_input_converter_handles_unfinished_ascii_and_replays_without_converter() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("conv.redb");
    let auth = AuthContext::new("conv-learner");
    let bytes = synthetic_pack_bytes();

    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(mock_romaji_converter);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(1_000),
        );
        let _ = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let _ = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        )
        .result
        .unwrap();

        // Unfinished ASCII is rejected without grading or recording unaided_error.
        let unf = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 2,
                "session_id": "s1",
                "input": "k"
            }),
        )
        .result
        .unwrap();
        assert_eq!(unf["accepted"], false);
        assert_eq!(unf["feedback_code"], "unfinished");
        assert_eq!(unf["typed"], "k");

        let ok = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "input": "papi"
            }),
        )
        .result
        .unwrap();
        assert_eq!(ok["accepted"], true);
        assert_eq!(ok["placed_fragments"], json!(["ぱぴ"]));
    }

    // Reopen WITHOUT input converter attached: converted kana stored in journal replays cleanly.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(2_000),
        );
        let resume = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resume["active_prompt"]["placed_fragments"], json!(["ぱぴ"]));

        let sum = rpc(&d, &auth, 6, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum["lp_evidence"]["lp:sym.a_lead"]["assisted_or_hint"], 1);
        assert_eq!(sum["lp_evidence"]["lp:sym.a_lead"]["unaided_error"], 0);
    }
}

#[test]
fn pack_from_path_loads_file_and_sets_dev_preview_edition() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, synthetic_pack_bytes()).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_path(&pack_path).unwrap();
    let sha = engine.pack_sha256().unwrap().to_owned();
    assert_eq!(engine.content_edition(), format!("dev-preview:{sha}"));
}

#[test]
fn pack_preserves_full_lattice_ordering_near_miss_and_register_mismatch() {
    let bytes = synthetic_pack_bytes();
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_000),
    );
    let auth = AuthContext::new("lattice-learner");

    let _ = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let _ = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();

    let order_bad = rpc(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "input": "ぽぱ ぱぴ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(order_bad["accepted"], false);
    assert_eq!(order_bad["feedback_code"], "REJECT_ORDERING_VIOLATION");

    let near_miss = rpc(
        &d,
        &auth,
        4,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "input": "ぬぽ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(near_miss["accepted"], false);
    assert_eq!(near_miss["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");

    let reg_bad = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1",
            "input": "ぷぺ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(reg_bad["accepted"], false);
    assert_eq!(reg_bad["feedback_code"], "REJECT_REGISTER_MISMATCH");

    // Prior contrast near-miss / register mismatch on lp:sym.a stays unaided_error (not masked by Teach).
    let done = rpc(
        &d,
        &auth,
        6,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 5,
            "session_id": "s1",
            "input": "ぱぴー ぽぱ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(done["completed"], true);
    assert_eq!(
        done["closure_evidence"],
        json!([
            { "lp_id": "lp:sym.a", "kind": "unaided_error" },
            { "lp_id": "lp:sym.a_lead", "kind": "assisted_or_hint" },
        ])
    );
}

fn synthetic_vocab_pack_json() -> Value {
    let mut pack = synthetic_pack_json();
    pack["vocab_items"] = json!([
        {
            "vocab_item_id": "vocab:sym.a",
            "lp_id": "lp:sym.a",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "SYNTH_VOCAB_CUE_ALPHA",
            "required_register": null,
            "accepted_surfaces": ["ぱぴ", "まみ"],
            "canonical_display": "ぱぴ",
            "accepted_readings": ["ぱぴ"],
            "hint_cues": ["SYNTH_VOCAB_HINT_ALPHA"],
            "confusables": [
                {
                    "sibling_lp_id": "lp:sym.b",
                    "relation": "near_synonym",
                    "accepted_surfaces": ["ぬね"]
                }
            ],
            "is_holdout": false,
            "is_root": true
        }
    ]);
    pack
}

#[test]
fn pack_vocab_items_validation_rejects_ineligible_scoring_duplicate_and_leaks() {
    // Legacy pack without `vocab_items` stays valid with an empty VocabCatalog.
    let legacy = CoreSessionEngine::from_preview_pack_bytes(&synthetic_pack_bytes()).unwrap();
    assert!(legacy.vocab_catalog().is_empty());

    let base = synthetic_vocab_pack_json();
    let loaded =
        CoreSessionEngine::from_preview_pack_bytes(&serde_json::to_vec(&base).unwrap()).unwrap();
    assert_eq!(loaded.vocab_catalog().len(), 1);

    let mut grammar = base.clone();
    grammar["vocab_items"][0]["lp_kind"] = json!("grammar");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&grammar).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut holdout = base.clone();
    holdout["vocab_items"][0]["is_holdout"] = json!(true);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&holdout).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut scoring = base.clone();
    scoring["vocab_items"][0]["rubric_points_eligible"] = json!(true);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&scoring).unwrap()).unwrap_err(),
        PackLoadError::NonZeroRubricPoints
    );

    let mut leak_prompt = base.clone();
    leak_prompt["vocab_items"][0]["prompt_token"] = json!("Cue leaking ぱぴ here");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&leak_prompt).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut leak_hint = base.clone();
    leak_hint["vocab_items"][0]["hint_cues"] = json!(["Hint leaking lp:sym.a"]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&leak_hint).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut leak_confusable = base.clone();
    leak_confusable["vocab_items"][0]["prompt_token"] = json!("Do not type ぬね");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&leak_confusable).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut dup = base.clone();
    let second = dup["vocab_items"][0].clone();
    dup["vocab_items"].as_array_mut().unwrap().push(second);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&dup).unwrap()).unwrap_err(),
        PackLoadError::DuplicateItemId
    );

    // MF-3: leading/trailing whitespace on vocab_item_id must fail closed at pack load.
    for padded in [
        " vocab:sym.a ",
        " vocab:sym.a",
        "vocab:sym.a ",
        "\tvocab:sym.a",
    ] {
        let mut bad_vid = base.clone();
        bad_vid["vocab_items"][0]["vocab_item_id"] = json!(padded);
        assert_eq!(
            parse_preview_pack_bytes(&serde_json::to_vec(&bad_vid).unwrap()).unwrap_err(),
            PackLoadError::InvalidField,
            "expected InvalidField for vocab_item_id={padded:?}"
        );
    }

    // NB-2: leaking confusable sibling_lp_id must fail closed at pack load.
    let mut leak_sib_id = base.clone();
    leak_sib_id["vocab_items"][0]["prompt_token"] = json!("Do not confuse with lp:sym.b");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&leak_sib_id).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
}

#[test]
fn pack_auto_interleave_respects_no_untaught_surprise_overrides_suppression_and_isolation() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("auto_interleave.redb");
    let auth = AuthContext::new("auto-learner");
    let bytes = serde_json::to_vec(&synthetic_vocab_pack_json()).unwrap();
    let t0 = 1_700_000_000_000i64;
    let day = 86_400_000i64;

    // 1. Fresh pack-backed session reports mixed_interleaved, NEVER deals untaught vocab on Turn 1,
    //    and introduces lp:sym.a via Teach (scaffolded -> AssistedOrHint only).
    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(mock_romaji_converter);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(t0),
        );
        let res0 = rpc(
            &d,
            &auth,
            0,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(res0["activity_mode"], "mixed_interleaved");

        let n1 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n1["activity_channel"], "sentence_production");
        assert_eq!(n1["deal_mode"], "teach");

        let _ = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let _ = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 2,
                "session_id": "s1",
                "input": "ぱぴ ぽぱ"
            }),
        )
        .result
        .unwrap();
    }

    // 2. Advance 130s (> 120s cooldown): lp:sym.a is introduced (no UnaidedCorrect yet), so
    //    Turn 2 auto-interleaves the standalone vocab drill for lp:sym.a with zero pre-close leaks!
    //    Unfinished romaji is non-punitive; clean recall updates Track L ONLY (Track P stays 0!).
    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(mock_romaji_converter);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(t0 + 130_000),
        );
        // 1-turn sentence_production override suppresses vocab without changing persisted mode.
        let n_ovr = rpc(
            &d,
            &auth,
            4,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "activity_override": "sentence_production"
            }),
        )
        .result
        .unwrap();
        assert_eq!(n_ovr["activity_channel"], "sentence_production");

        let n_v = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n_v["activity_mode"], "mixed_interleaved");
        assert_eq!(n_v["activity_channel"], "vocab_standalone");
        assert_eq!(n_v["prompt"]["cue_code"], "SYNTH_VOCAB_CUE_ALPHA");
        assert_eq!(n_v["prompt"]["collapsed_partial"], "___");
        assert_pre_close_clean(
            &n_v,
            &[
                "ぱぴ",
                "まみ",
                "ぬね",
                "vocab:sym.a",
                "lp:sym.a",
                "SYNTH_VOCAB_HINT_ALPHA",
            ],
            "auto-interleaved vocab pre-close",
        );

        // Unfinished ASCII does not penalize Track L.
        let unf = rpc(
            &d,
            &auth,
            6,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 5,
                "session_id": "s1",
                "input": "p"
            }),
        )
        .result
        .unwrap();
        assert_eq!(unf["accepted"], false);
        assert_eq!(unf["feedback_code"], "unfinished");
        assert_eq!(unf["typed"], "p");
    }

    // 3. Restart mid-vocab-turn, rebuild derived tables, resume, and complete via romaji `papi`.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(mock_romaji_converter);
        let d = RpcDispatcher::new(store, engine, FixedClock::new(t0 + 135_000));

        let resumed = rpc(
            &d,
            &auth,
            7,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(
            resumed["active_prompt"]["activity_channel"],
            "vocab_standalone"
        );
        assert_eq!(resumed["activity_mode"], "mixed_interleaved");

        let ok = rpc(
            &d,
            &auth,
            8,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 6,
                "session_id": "s1",
                "input": "papi"
            }),
        )
        .result
        .unwrap();
        assert_eq!(ok["completed"], true);
        assert_eq!(ok["first_attempt_clean"], true);
        assert_eq!(ok["feedback_code"], "VOCAB_RECALL_CORRECT");

        // Track L updated; Track P remains strictly untouched (0 tracked, 1 contextual completed).
        let sum = rpc(&d, &auth, 9, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum["total_prompts_completed"], 1);
        assert_eq!(sum["vocab_standalone_completed_count"], 1);
        assert_eq!(sum["vocab_standalone_unaided_count"], 1);
        assert_eq!(sum["scheduler"]["tracked_lp_count"], 0);
        assert_eq!(sum["scheduler"]["vocab_tracked_lp_count"], 1);

        // Immediately after a vocab turn, next deal MUST be a contextual sentence (no back-to-back storm).
        let after_v = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 7, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(after_v["activity_channel"], "sentence_production");
    }

    // 4. Advance 30 days: lp:sym.a is due on Track L. Explicitly setting `sentence_production`
    //    suppresses auto-interleaving; switching back to `mixed_interleaved` deals the due review.
    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(t0 + 30 * day),
        );
        let _ = rpc(
            &d,
            &auth,
            11,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 8,
                "session_id": "s1",
                "activity_mode": "sentence_production"
            }),
        )
        .result
        .unwrap();

        for i in 0..3u64 {
            let r = rpc(
                &d,
                &auth,
                12 + i,
                METHOD_SESSION_NEXT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": 9 + i,
                    "session_id": "s1"
                }),
            )
            .result
            .unwrap();
            assert_eq!(r["activity_channel"], "sentence_production");
        }

        // Complete the contextual sentence (`st:sym.a/probe`) cleanly with UnaidedCorrect so
        // contextual-to-standalone suppression kicks in for 24h!
        let _ = rpc(
            &d,
            &auth,
            15,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 12,
                "session_id": "s1",
                "activity_mode": "mixed_interleaved"
            }),
        )
        .result
        .unwrap();
        let done_ctx = rpc(
            &d,
            &auth,
            16,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 13,
                "session_id": "s1",
                "input": "まみ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(done_ctx["completed"], true);

        // Next turn right after contextual UnaidedCorrect: lp:sym.a vocab is suppressed!
        let suppressed = rpc(
            &d,
            &auth,
            17,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 14, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(suppressed["activity_channel"], "sentence_production");
    }

    // 5. Advance another 10 days (past max(24h, 0.5 * interval)): lp:sym.a vocab DueReview fires!
    {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            FixedClock::new(t0 + 40 * day),
        );
        let due_v = rpc(
            &d,
            &auth,
            18,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 15, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(due_v["activity_channel"], "vocab_standalone");
        assert_eq!(due_v["deal_mode"], "review");
        assert_eq!(due_v["prompt"]["cue_code"], "SYNTH_VOCAB_CUE_ALPHA");
    }
}

#[test]
fn pack_track_l_consecutive_lapses_boost_contextual_priority_without_mutating_track_p() {
    let mut pack = synthetic_pack_json();
    pack["vocab_items"] = json!([
        {
            "vocab_item_id": "vocab:sym.b",
            "lp_id": "lp:sym.b",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "SYNTH_VOCAB_CUE_BETA",
            "required_register": null,
            "accepted_surfaces": ["ぬね"],
            "canonical_display": "ぬね",
            "accepted_readings": ["ぬね"],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": true
        }
    ]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("boost.redb");
    let auth = AuthContext::new("boost-learner");
    let t0 = 1_700_000_000_000i64;
    let day = 86_400_000i64;

    // Seed identical Track P states for lp:sym.a (first in catalog) and lp:sym.b at t0 via
    // Teach -> Practice -> UnaidedCorrect, using explicit sentence_production mode.
    let mut rev = 0u64;
    let mut id = 1u64;
    let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        if method != METHOD_PROFILE_SUMMARY {
            params["request_id"] = json!(Uuid::new_v4());
            params["session_rev"] = json!(rev);
            params["session_id"] = json!("s1");
        }
        let res = rpc(&d, &auth, id, method, params).result.unwrap();
        id += 1;
        if method != METHOD_PROFILE_SUMMARY {
            rev += 1;
        }
        res
    };

    call_at(
        t0,
        METHOD_SESSION_SET_MODE,
        json!({ "activity_mode": "sentence_production" }),
    );
    // Teach & complete lp:sym.a
    call_at(t0, METHOD_SESSION_NEXT, json!({}));
    call_at(t0, METHOD_ATTEMPT_SUBMIT, json!({}));
    call_at(t0, METHOD_ATTEMPT_SUBMIT, json!({ "input": "ぱぴ ぽぱ" }));
    // Teach & complete lp:sym.b
    call_at(t0, METHOD_SESSION_NEXT, json!({}));
    call_at(t0, METHOD_ATTEMPT_SUBMIT, json!({}));
    call_at(t0, METHOD_ATTEMPT_SUBMIT, json!({ "input": "ぬね ぴぽ" }));
    // Unscaffolded UnaidedCorrect on lp:sym.a at t0 + 200s, then lp:sym.b at t0 + 200s.
    call_at(t0 + 200_000, METHOD_SESSION_NEXT, json!({}));
    call_at(
        t0 + 200_000,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "input": "まみ" }),
    );
    call_at(t0 + 200_000, METHOD_SESSION_NEXT, json!({}));
    call_at(
        t0 + 200_000,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "input": "ぬね ぴぽ" }),
    );

    let sum_before = call_at(t0 + 200_000, METHOD_PROFILE_SUMMARY, json!({}));
    let tracked_before = sum_before["scheduler"]["tracked_lp_count"]
        .as_u64()
        .unwrap();
    assert!(tracked_before >= 2);
    let lp_ev_before = sum_before["lp_evidence"].clone();

    // Trigger 2 consecutive Track L lapses on lp:sym.b in standalone vocab mode.
    for i in 0..2i64 {
        let ts = t0 + 500_000 + i * 200_000;
        let v = call_at(
            ts,
            METHOD_SESSION_NEXT,
            json!({ "activity_override": "vocab_standalone" }),
        );
        assert_eq!(v["activity_channel"], "vocab_standalone");
        let err = call_at(
            ts + 1_000,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "input": "ばびぶ" }),
        );
        assert_eq!(err["feedback_code"], "VOCAB_RECALL_ERROR");
        call_at(ts + 2_000, METHOD_SESSION_GIVE_UP, json!({}));
    }

    let sum_after = call_at(t0 + 900_000, METHOD_PROFILE_SUMMARY, json!({}));
    assert_eq!(sum_after["lp_evidence"], lp_ev_before);
    assert_eq!(sum_after["scheduler"]["tracked_lp_count"], tracked_before);
    assert_eq!(sum_after["scheduler"]["vocab_tracked_lp_count"], 1);

    // Advance 30 days: both lp:sym.a and lp:sym.b are equally overdue on Track P, yet lp:sym.b
    // wins contextual sentence selection thanks to its +0.15 Track L lapse reinforcement bonus!
    let next = call_at(t0 + 30 * day, METHOD_SESSION_NEXT, json!({}));
    assert_eq!(next["activity_channel"], "sentence_production");
    assert_eq!(next["deal_mode"], "review");
    assert_eq!(next["prompt"]["prompt"], "PROMPT_B1");
}

fn synthetic_multi_lp_pack_json(
    sentence_count: usize,
    vocab_count: usize,
    confusables: &[(usize, usize)],
) -> Value {
    let syllables = [
        "ぱ", "ぴ", "ぷ", "ぺ", "ぽ", "ば", "び", "ぶ", "べ", "ぼ", "ま", "み", "む", "め", "も",
        "な", "に", "ぬ", "ね", "の",
    ];
    let token_for =
        |i: usize| -> String { format!("{}{}", syllables[i % 20], syllables[(i * 7 + 3) % 20]) };
    let nm_for = |i: usize| -> String { format!("ら{}", token_for(i)) };

    let mut pack = synthetic_pack_json();
    let mut items = Vec::new();
    for i in 0..sentence_count {
        let tok = token_for(i);
        let nm = nm_for(i);
        items.push(json!({
            "id": format!("st:sym.m{i}/intro"),
            "target_lp": format!("lp:sym.m{i}"),
            "explanation": format!("EXP_M{i}"),
            "example": format!("EX_M{i}"),
            "prompt": format!("PROMPT_M{i}"),
            "support": [format!("SUP_M{i}")],
            "hint": format!("HINT_M{i}"),
            "answer": format!("ANS_M{i}"),
            "lattice": {
                "lattice_id": format!("lat:m{i}"),
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": format!("slot_m{i}"),
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": format!("r_m{i}"),
                            "accepted_surfaces": [tok],
                            "canonical_display": tok,
                            "probed_lps": [format!("lp:sym.m{i}")]
                        },
                        {
                            "id": format!("r_m{i}_nm"),
                            "accepted_surfaces": [nm],
                            "canonical_display": nm,
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": [format!("lp:sym.m{i}")],
                            "contrast_code": "nm_code"
                        }
                    ]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }));
    }
    let mut vocab_items = Vec::new();
    for i in 0..vocab_count {
        let tok = token_for(i);
        let conf_list: Vec<Value> = confusables
            .iter()
            .filter(|&&(src, _)| src == i)
            .map(|&(_, dst)| {
                json!({
                    "sibling_lp_id": format!("lp:sym.m{dst}"),
                    "relation": "near_synonym",
                    "accepted_surfaces": [token_for(dst)]
                })
            })
            .collect();
        vocab_items.push(json!({
            "vocab_item_id": format!("vocab:sym.m{i}"),
            "lp_id": format!("lp:sym.m{i}"),
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": format!("SYNTH_CUE_M{i:02}"),
            "required_register": null,
            "accepted_surfaces": [tok],
            "canonical_display": tok,
            "accepted_readings": [tok],
            "hint_cues": [],
            "confusables": conf_list,
            "is_holdout": false,
            "is_root": true
        }));
    }
    pack["items"] = Value::Array(items);
    pack["vocab_items"] = Value::Array(vocab_items);
    pack
}

fn synthetic_multi_token(i: usize) -> String {
    let syllables = [
        "ぱ", "ぴ", "ぷ", "ぺ", "ぽ", "ば", "び", "ぶ", "べ", "ぼ", "ま", "み", "む", "め", "も",
        "な", "に", "ぬ", "ね", "の",
    ];
    format!("{}{}", syllables[i % 20], syllables[(i * 7 + 3) % 20])
}

#[test]
fn mf1_cross_day_first_vocab_drill_does_not_double_count_daily_new_cap() {
    // 16 LPs; default daily_budget_min = 15.0 => default_new_base = 5 with Option C auto-cap = 15.
    let bytes = serde_json::to_vec(&synthetic_multi_lp_pack_json(16, 16, &[])).unwrap();
    let day = 86_400_000i64;
    let t_day1 = 19_600 * day + 3_600_000;
    let t_day2 = t_day1 + day;

    // Direction A: Track P on Day 1 (UnaidedCorrect for 15 LPs), first Track L on Day 2.
    {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("mf1_p_then_l.redb");
        let auth = AuthContext::new("mf1-a");
        let mut rev = 0u64;
        let mut id = 1u64;
        let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
            let d = RpcDispatcher::new(
                RedbEventStore::open(&db_path).unwrap(),
                CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
                FixedClock::new(ts),
            );
            params["request_id"] = json!(Uuid::new_v4());
            params["session_rev"] = json!(rev);
            params["session_id"] = json!("s1");
            let res = rpc(&d, &auth, id, method, params).result.unwrap();
            id += 1;
            rev += 1;
            res
        };
        call_at(
            t_day1,
            METHOD_SESSION_SET_MODE,
            json!({ "activity_mode": "sentence_production" }),
        );
        // Introduce lp:sym.m0..m14 via Teach -> scaffolded Practice, then unscaffolded UnaidedCorrect.
        let mut order = Vec::new();
        for _ in 0..15 {
            let n = call_at(t_day1, METHOD_SESSION_NEXT, json!({}));
            assert_eq!(n["deal_mode"], "teach");
            let exp = n["prompt"]["teaching"]["explanation"].as_str().unwrap();
            let idx: usize = exp.strip_prefix("EXP_M").unwrap().parse().unwrap();
            order.push(idx);
            call_at(t_day1, METHOD_ATTEMPT_SUBMIT, json!({}));
            call_at(
                t_day1,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
        }
        // Unscaffolded UnaidedCorrect on each of the 15 LPs past 120s cooldown.
        for &idx in &order {
            let n = call_at(t_day1 + 200_000, METHOD_SESSION_NEXT, json!({}));
            let prompt = n["prompt"]["prompt"].as_str().unwrap();
            assert_eq!(prompt, format!("PROMPT_M{idx}"));
            let done = call_at(
                t_day1 + 200_000,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
            assert_eq!(done["closure_evidence"][0]["kind"], "unaided_correct");
        }
        // Sanity check: on Day 1 itself, Option C hard cap (15) is exhausted so m15 is NOT introduced.
        let capped = call_at(t_day1 + 210_000, METHOD_SESSION_NEXT, json!({}));
        assert_ne!(capped["deal_mode"], "teach");

        // Day 2: complete first-time standalone vocab drill for all 15 Day-1 LPs.
        for k in 0..15i64 {
            let ts = t_day2 + k * 10_000;
            let v = call_at(
                ts,
                METHOD_SESSION_NEXT,
                json!({ "activity_override": "vocab_standalone" }),
            );
            assert_eq!(v["activity_channel"], "vocab_standalone");
            let cue = v["prompt"]["cue_code"].as_str().unwrap();
            let idx: usize = cue.strip_prefix("SYNTH_CUE_M").unwrap().parse().unwrap();
            let ok = call_at(
                ts + 1_000,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
            assert_eq!(ok["feedback_code"], "VOCAB_RECALL_CORRECT");
        }

        // Day 2 contextual intake MUST NOT be starved: m15 (the 16th LP) is dealt as `teach`.
        let day2_ctx = call_at(t_day2 + 200_000, METHOD_SESSION_NEXT, json!({}));
        assert_eq!(day2_ctx["activity_channel"], "sentence_production");
        assert_eq!(day2_ctx["deal_mode"], "teach");
        assert_eq!(day2_ctx["prompt"]["teaching"]["explanation"], "EXP_M15");
    }

    // Direction B: Track L on Day 1 (15 LPs), first Track P on Day 2 -> m15 still eligible on Day 2.
    {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("mf1_l_then_p.redb");
        let auth = AuthContext::new("mf1-b");
        let mut rev = 0u64;
        let mut id = 1u64;
        let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
            let d = RpcDispatcher::new(
                RedbEventStore::open(&db_path).unwrap(),
                CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
                FixedClock::new(ts),
            );
            params["request_id"] = json!(Uuid::new_v4());
            params["session_rev"] = json!(rev);
            params["session_id"] = json!("s1");
            let res = rpc(&d, &auth, id, method, params).result.unwrap();
            id += 1;
            rev += 1;
            res
        };
        call_at(
            t_day1,
            METHOD_SESSION_SET_MODE,
            json!({ "activity_mode": "sentence_production" }),
        );
        for k in 0..15i64 {
            let ts = t_day1 + k * 10_000;
            let v = call_at(
                ts,
                METHOD_SESSION_NEXT,
                json!({ "activity_override": "vocab_standalone" }),
            );
            let cue = v["prompt"]["cue_code"].as_str().unwrap();
            let idx: usize = cue.strip_prefix("SYNTH_CUE_M").unwrap().parse().unwrap();
            call_at(
                ts + 1_000,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
        }
        let mut order = Vec::new();
        for _ in 0..15 {
            let n = call_at(t_day2, METHOD_SESSION_NEXT, json!({}));
            assert_eq!(n["deal_mode"], "teach");
            let exp = n["prompt"]["teaching"]["explanation"].as_str().unwrap();
            let idx: usize = exp.strip_prefix("EXP_M").unwrap().parse().unwrap();
            order.push(idx);
            call_at(t_day2, METHOD_ATTEMPT_SUBMIT, json!({}));
            call_at(
                t_day2,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
        }
        for &idx in &order {
            let _ = call_at(t_day2 + 200_000, METHOD_SESSION_NEXT, json!({}));
            let done = call_at(
                t_day2 + 200_000,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
            assert_eq!(done["closure_evidence"][0]["kind"], "unaided_correct");
        }
        let day2_sixteenth = call_at(t_day2 + 210_000, METHOD_SESSION_NEXT, json!({}));
        assert_eq!(day2_sixteenth["deal_mode"], "teach");
        assert_eq!(
            day2_sixteenth["prompt"]["teaching"]["explanation"],
            "EXP_M15"
        );
    }
}

#[test]
fn mf2_review_mode_blocks_unintroduced_vocab_and_marks_ineligible_drills_exposed_only() {
    use kg_contracts::{EditionRef, Seed};
    use kg_core::{PromptCatalog, symbolic_vocab_catalog};

    let bytes = serde_json::to_vec(&synthetic_vocab_pack_json()).unwrap();
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("mf2-learner");

    // 1. Fresh profile, VocabStandalone in mode=review (n_new_cap == 0) -> NoApprovedVocab.
    {
        let d = RpcDispatcher::new(
            RedbEventStore::in_memory().unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0),
        );
        let n = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "mode": "review",
                "activity_override": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
        assert_eq!(n["status"], "no_approved_content");
        assert_eq!(n["feedback_code"], "VOCAB_NO_ELIGIBLE_ITEMS");
        assert!(n["prompt"].is_null());
    }

    // 2. Fresh profile, sentence-empty MixedInterleaved in mode=review -> NoApprovedVocab.
    {
        let engine = CoreSessionEngine::new(
            PromptCatalog {
                prompts: Vec::new(),
            },
            EditionRef::unratified(),
            Seed(0),
        )
        .unwrap()
        .with_vocab_catalog(symbolic_vocab_catalog());
        let d = RpcDispatcher::new(
            RedbEventStore::in_memory().unwrap(),
            engine,
            FixedClock::new(t0),
        );
        let _ = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "activity_mode": "mixed_interleaved"
            }),
        )
        .result
        .unwrap();
        let n = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "mode": "review"
            }),
        )
        .result
        .unwrap();
        assert_eq!(n["status"], "no_approved_content");
        assert_eq!(n["feedback_code"], "VOCAB_NO_ELIGIBLE_ITEMS");
        assert!(n["prompt"].is_null());
    }

    // 3. LP introduced on Track P only (no Track L record yet), mode=review VocabStandalone:
    //    dealt as optional_practice=true, srs_update_eligible=false; wrong+right emit
    //    VocabStandaloneExposed only and leave Track L vocab_tracked_lp_count == 0.
    {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("mf2_optional.redb");
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0),
        );
        let _ = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let _ = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let _ = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 2,
                "session_id": "s1",
                "input": "ぱぴ ぽぱ"
            }),
        )
        .result
        .unwrap();

        let v = rpc(
            &d,
            &auth,
            4,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "mode": "review",
                "activity_override": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
        assert_eq!(v["activity_channel"], "vocab_standalone");
        assert_eq!(v["optional_practice"], true);
        assert_eq!(v["srs_update_eligible"], false);

        let resumed = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resumed["optional_practice"], true);
        assert_eq!(resumed["srs_update_eligible"], false);

        let bad = rpc(
            &d,
            &auth,
            6,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 4,
                "session_id": "s1",
                "input": "ばびぶ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(bad["accepted"], false);
        assert_eq!(bad["optional_practice"], true);
        assert_eq!(bad["srs_update_eligible"], false);

        let ok = rpc(
            &d,
            &auth,
            7,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 5,
                "session_id": "s1",
                "input": "ぱぴ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(ok["completed"], true);
        assert_eq!(ok["assisted"], true);
        assert_eq!(
            ok["closure_evidence"][0]["kind"],
            "vocab_standalone_exposed"
        );
        assert_eq!(ok["optional_practice"], true);
        assert_eq!(ok["srs_update_eligible"], false);

        let sum = rpc(&d, &auth, 8, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum["scheduler"]["vocab_tracked_lp_count"], 0);
        assert_eq!(sum["vocab_standalone_completed_count"], 0);
    }
}

#[test]
fn mf5_confusable_spacing_is_symmetric_for_asymmetric_edges() {
    // Only 0 -> 1 is declared (asymmetric); 2 is an unlinked sentence/vocab distractor.
    let bytes = serde_json::to_vec(&synthetic_multi_lp_pack_json(3, 2, &[(0, 1)])).unwrap();
    let t0 = 1_700_000_000_000i64;
    let hour = 3_600_000i64;

    for (first_idx, second_idx) in [(0usize, 1usize), (1usize, 0usize)] {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp
            .path()
            .join(format!("mf5_{first_idx}_{second_idx}.redb"));
        let auth = AuthContext::new("mf5-learner");
        let mut rev = 0u64;
        let mut id = 1u64;
        let mut call_with =
            |pack_bytes: &[u8], ts: i64, method: &str, mut params: Value| -> Value {
                let d = RpcDispatcher::new(
                    RedbEventStore::open(&db_path).unwrap(),
                    CoreSessionEngine::from_preview_pack_bytes(pack_bytes).unwrap(),
                    FixedClock::new(ts),
                );
                params["request_id"] = json!(Uuid::new_v4());
                params["session_rev"] = json!(rev);
                params["session_id"] = json!("s1");
                let res = rpc(&d, &auth, id, method, params).result.unwrap();
                id += 1;
                rev += 1;
                res
            };
        // Introduce all 3 sentence LPs via scaffolded Teach -> Practice (no UnaidedCorrect,
        // so contextual suppression is inactive and only 48h confusable spacing governs).
        call_with(
            &bytes,
            t0,
            METHOD_SESSION_SET_MODE,
            json!({ "activity_mode": "sentence_production" }),
        );
        for _ in 0..3 {
            let n = call_with(&bytes, t0, METHOD_SESSION_NEXT, json!({}));
            let exp = n["prompt"]["teaching"]["explanation"].as_str().unwrap();
            let idx: usize = exp.strip_prefix("EXP_M").unwrap().parse().unwrap();
            call_with(&bytes, t0, METHOD_ATTEMPT_SUBMIT, json!({}));
            call_with(
                &bytes,
                t0,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
        }
        // Drill `first_idx` once on Track L at t0 + 10s via a single-vocab engine on the same DB.
        let mut single = synthetic_multi_lp_pack_json(3, 2, &[(0, 1)]);
        single["vocab_items"] = json!([single["vocab_items"][first_idx].clone()]);
        let single_bytes = serde_json::to_vec(&single).unwrap();
        let v = call_with(
            &single_bytes,
            t0 + 10_000,
            METHOD_SESSION_NEXT,
            json!({ "activity_override": "vocab_standalone" }),
        );
        assert_eq!(
            v["prompt"]["cue_code"],
            format!("SYNTH_CUE_M{first_idx:02}")
        );
        let ok = call_with(
            &single_bytes,
            t0 + 10_000,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "input": synthetic_multi_token(first_idx) }),
        );
        assert_eq!(ok["feedback_code"], "VOCAB_RECALL_CORRECT");

        // Switch back to mixed_interleaved, advance past 120s cooldown but stay within 48h.
        // Serve one sentence turn so cadence ratio is satisfied (sentences_since_last_vocab >= 1).
        call_with(
            &bytes,
            t0 + hour,
            METHOD_SESSION_SET_MODE,
            json!({ "activity_mode": "mixed_interleaved" }),
        );
        let s_turn = call_with(&bytes, t0 + hour, METHOD_SESSION_NEXT, json!({}));
        assert_eq!(s_turn["activity_channel"], "sentence_production");

        // Now ask for next turn within 48h: `second_idx` must be blocked symmetrically -> sentence!
        let blocked = call_with(&bytes, t0 + 2 * hour, METHOD_SESSION_NEXT, json!({}));
        assert_eq!(
            blocked["activity_channel"], "sentence_production",
            "expected m{second_idx} blocked within 48h after m{first_idx}"
        );

        // Advance past 48h (49h): `second_idx` is now eligible and dealt!
        let allowed = call_with(&bytes, t0 + 49 * hour, METHOD_SESSION_NEXT, json!({}));
        assert_eq!(
            allowed["activity_channel"], "vocab_standalone",
            "expected m{second_idx} allowed after 49h following m{first_idx}"
        );
        assert_eq!(
            allowed["prompt"]["cue_code"],
            format!("SYNTH_CUE_M{second_idx:02}")
        );
    }
}

#[test]
fn nb1_easy_vocab_farming_cannot_dilute_track_p_lapse_spike() {
    // 5 sentence LPs (m0..m4) + 15 vocab LPs (m0..m14).
    let bytes = serde_json::to_vec(&synthetic_multi_lp_pack_json(5, 15, &[])).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("nb1.redb");
    let auth = AuthContext::new("nb1-learner");
    let day = 86_400_000i64;
    let t0 = 19_600 * day + 3_600_000;
    let mut rev = 0u64;
    let mut id = 1u64;
    let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        params["request_id"] = json!(Uuid::new_v4());
        params["session_rev"] = json!(rev);
        params["session_id"] = json!("s1");
        let res = rpc(&d, &auth, id, method, params).result.unwrap();
        id += 1;
        rev += 1;
        res
    };

    call_at(
        t0,
        METHOD_SESSION_SET_MODE,
        json!({ "activity_mode": "sentence_production" }),
    );
    // Farm 15 clean Track L recalls across Days 0, 1, 2 (5/day).
    for d_idx in 0..3i64 {
        for k in 0..5i64 {
            let ts = t0 + d_idx * day + k * 10_000;
            let v = call_at(
                ts,
                METHOD_SESSION_NEXT,
                json!({ "activity_override": "vocab_standalone" }),
            );
            let cue = v["prompt"]["cue_code"].as_str().unwrap();
            let idx: usize = cue.strip_prefix("SYNTH_CUE_M").unwrap().parse().unwrap();
            let ok = call_at(
                ts + 1_000,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "input": synthetic_multi_token(idx) }),
            );
            assert_eq!(ok["feedback_code"], "VOCAB_RECALL_CORRECT");
        }
    }

    // Day 3: fail 3 Track P sentences with contrast near-miss -> 3 reviews, 3 errors on Track P.
    // lambda_P = (1 + 3) / (10 + 3) = 0.3077 >= 0.30 (lambda_stop, new_cap = 0), whereas pooled
    // would be (1 + 3) / (10 + 15 + 3) = 0.1429 < 0.18 (f_lapse = 1.0, new_cap = 5).
    let t_day3 = t0 + 3 * day;
    for k in 0..3usize {
        let ts = t_day3 + (k as i64) * 5_000;
        let n = call_at(ts, METHOD_SESSION_NEXT, json!({}));
        let exp = n["prompt"]["teaching"]["explanation"].as_str().unwrap();
        let idx: usize = exp.strip_prefix("EXP_M").unwrap().parse().unwrap();
        call_at(ts + 100, METHOD_ATTEMPT_SUBMIT, json!({}));
        let nm = format!("ら{}", synthetic_multi_token(idx));
        let err = call_at(ts + 200, METHOD_ATTEMPT_APPLY, json!({ "input": nm }));
        assert_eq!(err["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
        let done = call_at(
            ts + 300,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "input": synthetic_multi_token(idx) }),
        );
        assert_eq!(done["closure_evidence"][0]["kind"], "unaided_error");
    }

    // With max(lambda_P, lambda_L), n_new_cap == 0 so m3/m4 MUST NOT be introduced on Day 3.
    let next = call_at(t_day3 + 30_000, METHOD_SESSION_NEXT, json!({}));
    assert_ne!(
        next["deal_mode"], "teach",
        "Track L farming diluted Track P lapse spike and introduced a new LP: {next}"
    );
    assert!(
        !matches!(
            next["prompt"]["prompt"].as_str(),
            Some("PROMPT_M3" | "PROMPT_M4")
        ),
        "expected already-introduced LP, got {next}"
    );
}

fn make_gated_item(
    id: &str,
    target_lp: &str,
    prompt: &str,
    token: &str,
    support_lps: &[&str],
    prereq_lps: &[&str],
) -> Value {
    json!({
        "id": id,
        "target_lp": target_lp,
        "explanation": format!("EXP_{id}"),
        "example": format!("EX_{id}"),
        "prompt": prompt,
        "support": [],
        "support_lps": support_lps,
        "prereq_lps": prereq_lps,
        "hint": format!("HINT_{id}"),
        "answer": format!("{token}。"),
        "lattice": {
            "lattice_id": format!("lat:{id}"),
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [{
                "id": format!("slot:{id}"),
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": format!("r:{id}"),
                    "accepted_surfaces": [token],
                    "canonical_display": token,
                    "probed_lps": [target_lp]
                }]
            }],
            "ordering": [],
            "lp_bindings": []
        }
    })
}

#[test]
fn pack_gating_blocks_untaught_support_and_prereqs_without_leaks() {
    // Backwards compatibility: packs omitting support_lps/prereq_lps still load and serve cleanly.
    let compat_engine =
        CoreSessionEngine::from_preview_pack_bytes(&synthetic_pack_bytes()).unwrap();
    assert!(compat_engine.is_pack_backed());

    // Empty or whitespace-padded LpId in support_lps or prereq_lps must fail with InvalidField.
    let mut bad_sup = synthetic_pack_json();
    bad_sup["items"][0]["support_lps"] = json!([" lp:sym.bad "]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_sup).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
    let mut bad_pre = synthetic_pack_json();
    bad_pre["items"][0]["prereq_lps"] = json!([""]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_pre).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Build pack reproducing playtest items 5, 7, 9:
    // - lp:disc.konnichiwa/intro (0 support) + /probe (requires lp:lex.sensei)
    // - lp:disc.arigatou-gozaimasu/intro (0 support) + /delayed_2 (requires lp:lex.itsumo.always, gated by unstaged dep)
    // - lp:lex.itsumo.always/intro (requires lp:sym.unstaged -> permanently gated)
    // - lp:lex.kaeru.go-home/intro (0 support)
    // - lp:morph.polite-past.mashita/intro (0 support)
    // - lp:gram.wa.topic/intro (0 support)
    // - lp:lex.sensei/intro (0 support) + /probe (requires kaeru + mashita + wa.topic)
    let mut pack = synthetic_pack_json();
    pack["items"] = json!([
        make_gated_item(
            "st:disc.konnichiwa/intro",
            "lp:disc.konnichiwa",
            "PROMPT_KONNICHIWA_INTRO",
            "ぱぴ",
            &[],
            &[]
        ),
        make_gated_item(
            "st:disc.konnichiwa/probe",
            "lp:disc.konnichiwa",
            "PROMPT_KONNICHIWA_PROBE_SENSEI",
            "ぴぷ",
            &["lp:lex.sensei"],
            &[]
        ),
        make_gated_item(
            "st:disc.arigatou-gozaimasu/intro",
            "lp:disc.arigatou-gozaimasu",
            "PROMPT_ARIGATOU_INTRO",
            "ぷぺ",
            &[],
            &[]
        ),
        make_gated_item(
            "st:disc.arigatou-gozaimasu/delayed_2",
            "lp:disc.arigatou-gozaimasu",
            "PROMPT_ARIGATOU_DELAYED2_ITSUMO",
            "ぺぽ",
            &["lp:lex.itsumo.always"],
            &[]
        ),
        make_gated_item(
            "st:lex.itsumo.always/intro",
            "lp:lex.itsumo.always",
            "PROMPT_ITSUMO_INTRO",
            "まみ",
            &["lp:sym.unstaged"],
            &[]
        ),
        make_gated_item(
            "st:lex.kaeru.go-home/intro",
            "lp:lex.kaeru.go-home",
            "PROMPT_KAERU_INTRO",
            "みむ",
            &[],
            &[]
        ),
        make_gated_item(
            "st:morph.polite-past.mashita/intro",
            "lp:morph.polite-past.mashita",
            "PROMPT_MASHITA_INTRO",
            "むめ",
            &[],
            &[]
        ),
        make_gated_item(
            "st:gram.wa.topic/intro",
            "lp:gram.wa.topic",
            "PROMPT_WA_INTRO",
            "めも",
            &[],
            &[]
        ),
        make_gated_item(
            "st:lex.sensei/intro",
            "lp:lex.sensei",
            "PROMPT_SENSEI_INTRO",
            "ばび",
            &[],
            &[]
        ),
        make_gated_item(
            "st:lex.sensei/probe",
            "lp:lex.sensei",
            "PROMPT_SENSEI_PROBE",
            "びぶ",
            &[
                "lp:gram.wa.topic",
                "lp:lex.kaeru.go-home",
                "lp:morph.polite-past.mashita"
            ],
            &[]
        ),
        make_gated_item(
            "st:gram.prereq_only/intro",
            "lp:gram.prereq_only",
            "PROMPT_PREREQ_ONLY_INTRO",
            "ぶべ",
            &[],
            &["lp:lex.sensei", "lp:gram.wa.topic"]
        )
    ]);

    let token_for_prompt: std::collections::BTreeMap<&str, &str> = [
        ("PROMPT_KONNICHIWA_INTRO", "ぱぴ"),
        ("PROMPT_KONNICHIWA_PROBE_SENSEI", "ぴぷ"),
        ("PROMPT_ARIGATOU_INTRO", "ぷぺ"),
        ("PROMPT_ARIGATOU_DELAYED2_ITSUMO", "ぺぽ"),
        ("PROMPT_ITSUMO_INTRO", "まみ"),
        ("PROMPT_KAERU_INTRO", "みむ"),
        ("PROMPT_MASHITA_INTRO", "むめ"),
        ("PROMPT_WA_INTRO", "めも"),
        ("PROMPT_SENSEI_INTRO", "ばび"),
        ("PROMPT_SENSEI_PROBE", "びぶ"),
        ("PROMPT_PREREQ_ONLY_INTRO", "ぶべ"),
    ]
    .into_iter()
    .collect();

    let reqs_for_prompt: std::collections::BTreeMap<&str, (&str, Vec<&str>, Vec<&str>)> = [
        (
            "PROMPT_KONNICHIWA_INTRO",
            ("lp:disc.konnichiwa", vec![], vec![]),
        ),
        (
            "PROMPT_KONNICHIWA_PROBE_SENSEI",
            ("lp:disc.konnichiwa", vec!["lp:lex.sensei"], vec![]),
        ),
        (
            "PROMPT_ARIGATOU_INTRO",
            ("lp:disc.arigatou-gozaimasu", vec![], vec![]),
        ),
        (
            "PROMPT_ARIGATOU_DELAYED2_ITSUMO",
            (
                "lp:disc.arigatou-gozaimasu",
                vec!["lp:lex.itsumo.always"],
                vec![],
            ),
        ),
        (
            "PROMPT_ITSUMO_INTRO",
            ("lp:lex.itsumo.always", vec!["lp:sym.unstaged"], vec![]),
        ),
        (
            "PROMPT_KAERU_INTRO",
            ("lp:lex.kaeru.go-home", vec![], vec![]),
        ),
        (
            "PROMPT_MASHITA_INTRO",
            ("lp:morph.polite-past.mashita", vec![], vec![]),
        ),
        ("PROMPT_WA_INTRO", ("lp:gram.wa.topic", vec![], vec![])),
        ("PROMPT_SENSEI_INTRO", ("lp:lex.sensei", vec![], vec![])),
        (
            "PROMPT_SENSEI_PROBE",
            (
                "lp:lex.sensei",
                vec![
                    "lp:gram.wa.topic",
                    "lp:lex.kaeru.go-home",
                    "lp:morph.polite-past.mashita",
                ],
                vec![],
            ),
        ),
        (
            "PROMPT_PREREQ_ONLY_INTRO",
            (
                "lp:gram.prereq_only",
                vec![],
                vec!["lp:lex.sensei", "lp:gram.wa.topic"],
            ),
        ),
    ]
    .into_iter()
    .collect();

    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("gated.redb");
    let auth = AuthContext::new("gated-learner");
    let t0 = 1_700_000_000_000i64;
    let mut rev = 0u64;
    let mut id = 1u64;

    let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        params["request_id"] = json!(Uuid::new_v4());
        params["session_rev"] = json!(rev);
        params["session_id"] = json!("s1");
        let res = rpc(&d, &auth, id, method, params).result.unwrap();
        id += 1;
        rev += 1;
        res
    };

    let mut known_lps = std::collections::BTreeSet::<String>::new();
    let mut dealt_prompts = Vec::new();
    let mut saw_konnichiwa_probe_after_sensei = false;
    let mut saw_sensei_probe_after_deps = false;
    let mut saw_prereq_only_after_deps = false;

    for turn in 0..30 {
        let ts = t0 + (turn as i64) * 300_000;
        let next = call_at(ts, METHOD_SESSION_NEXT, json!({}));
        assert_pre_close_clean(&next, &["lp:sym.unstaged", "lp:lex.itsumo.always"], "next");
        let deal_mode = next["deal_mode"].as_str().unwrap().to_owned();

        let prompt_name = if deal_mode == "teach" {
            let begin = call_at(ts + 100, METHOD_ATTEMPT_SUBMIT, json!({}));
            assert_pre_close_clean(&begin, &["lp:sym.unstaged"], "begin_practice");
            begin["prompt"]["prompt"].as_str().unwrap().to_owned()
        } else {
            next["prompt"]["prompt"].as_str().unwrap().to_owned()
        };

        let (target_lp, sup, pre) = &reqs_for_prompt[prompt_name.as_str()];
        for dep in sup {
            assert!(
                known_lps.contains(*dep),
                "turn {turn} dealt {prompt_name} before support_lp {dep} was known (known={known_lps:?})"
            );
        }
        if deal_mode == "teach" {
            for dep in pre {
                assert!(
                    known_lps.contains(*dep),
                    "turn {turn} introduced {prompt_name} before prereq_lp {dep} was known"
                );
            }
        }
        assert_ne!(
            prompt_name, "PROMPT_ARIGATOU_DELAYED2_ITSUMO",
            "arigatou/delayed_2 must never be dealt while itsumo is gated"
        );
        assert_ne!(
            prompt_name, "PROMPT_ITSUMO_INTRO",
            "itsumo must remain gated while lp:sym.unstaged is unknown"
        );
        if prompt_name == "PROMPT_KONNICHIWA_PROBE_SENSEI" {
            assert!(known_lps.contains("lp:lex.sensei"));
            saw_konnichiwa_probe_after_sensei = true;
        }
        if prompt_name == "PROMPT_SENSEI_PROBE" {
            assert!(known_lps.contains("lp:gram.wa.topic"));
            assert!(known_lps.contains("lp:lex.kaeru.go-home"));
            assert!(known_lps.contains("lp:morph.polite-past.mashita"));
            saw_sensei_probe_after_deps = true;
        }
        if prompt_name == "PROMPT_PREREQ_ONLY_INTRO" {
            assert!(known_lps.contains("lp:lex.sensei"));
            assert!(known_lps.contains("lp:gram.wa.topic"));
            saw_prereq_only_after_deps = true;
        }

        // Check hint & resume remain leak-free before completion.
        if turn == 0 {
            let hint_res = call_at(ts + 150, METHOD_SESSION_HINT, json!({}));
            assert_pre_close_clean(&hint_res, &["lp:sym.unstaged"], "hint");
            let d = RpcDispatcher::new(
                RedbEventStore::open(&db_path).unwrap(),
                CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
                FixedClock::new(ts + 160),
            );
            let resume_res = rpc(
                &d,
                &auth,
                9_999,
                METHOD_SESSION_RESUME,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            assert_pre_close_clean(&resume_res, &["lp:sym.unstaged"], "resume");
        }

        let tok = token_for_prompt[prompt_name.as_str()];
        let close = call_at(ts + 200, METHOD_ATTEMPT_SUBMIT, json!({ "input": tok }));
        assert_eq!(close["completed"], true);
        known_lps.insert((*target_lp).to_owned());
        dealt_prompts.push(prompt_name);
    }

    assert!(
        saw_prereq_only_after_deps,
        "prereq_only should unlock once sensei+wa are known: {dealt_prompts:?}"
    );
    assert!(
        saw_konnichiwa_probe_after_sensei || saw_sensei_probe_after_deps,
        "at least one gated probe should unlock after its dependencies in 30 turns: {dealt_prompts:?}"
    );

    // Zero eligible sentences anywhere in a pack must surface status="no_approved_content".
    let mut blocked_pack = synthetic_pack_json();
    blocked_pack["items"] = json!([make_gated_item(
        "st:sym.blocked/intro",
        "lp:sym.blocked",
        "PROMPT_BLOCKED",
        "ぱぴ",
        &["lp:sym.missing"],
        &[]
    )]);
    let blocked_bytes = serde_json::to_vec(&blocked_pack).unwrap();
    let d_blocked = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&blocked_bytes).unwrap(),
        FixedClock::new(t0),
    );
    let empty_res = rpc(
        &d_blocked,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(empty_res["status"], "no_approved_content");
    assert_eq!(empty_res["prompt"], Value::Null);
    assert_pre_close_clean(&empty_res, &["PROMPT_BLOCKED", "lp:sym.missing"], "blocked");
}

#[test]
fn pack_gating_honors_dnf_prereq_any_of_without_deadlocking_split_branches() {
    // Reject empty inner branch or whitespace-padded LpId inside prereq_any_of.
    let mut bad_empty = synthetic_pack_json();
    bad_empty["items"][0]["prereq_any_of"] = json!([[]]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_empty).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
    let mut bad_ws = synthetic_pack_json();
    bad_ws["items"][0]["prereq_any_of"] = json!([[" lp:sym.bad "]]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_ws).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Build pack with:
    // - lp:sym.root_a (0 prereqs)
    // - lp:sym.root_b (0 prereqs)
    // - lp:sym.split_or: prereq_any_of = [["lp:sym.root_a"], ["lp:sym.unstaged"]] -> unlocks on root_a alone
    // - lp:sym.conj_or: prereq_any_of = [["lp:sym.root_a", "lp:sym.unstaged"], ["lp:sym.root_b"]] -> locked on root_a alone, unlocks on root_b
    let mut split_item = make_gated_item(
        "st:sym.split_or/intro",
        "lp:sym.split_or",
        "PROMPT_SPLIT_OR",
        "ぷぺ",
        &[],
        &[],
    );
    split_item["prereq_any_of"] = json!([["lp:sym.root_a"], ["lp:sym.unstaged"]]);

    let mut conj_item = make_gated_item(
        "st:sym.conj_or/intro",
        "lp:sym.conj_or",
        "PROMPT_CONJ_OR",
        "ぺぽ",
        &[],
        &[],
    );
    conj_item["prereq_any_of"] = json!([["lp:sym.root_a", "lp:sym.unstaged"], ["lp:sym.root_b"]]);

    let mut pack = synthetic_pack_json();
    pack["items"] = json!([
        split_item,
        conj_item,
        make_gated_item(
            "st:sym.root_a/intro",
            "lp:sym.root_a",
            "PROMPT_ROOT_A",
            "ぱぴ",
            &[],
            &[]
        ),
        make_gated_item(
            "st:sym.root_b/intro",
            "lp:sym.root_b",
            "PROMPT_ROOT_B",
            "ぴぷ",
            &[],
            &[]
        ),
    ]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("dnf.redb");
    let auth = AuthContext::new("dnf-learner");
    let t0 = 1_700_000_000_000i64;
    let mut rev = 0u64;
    let mut id = 1u64;
    let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        params["request_id"] = json!(Uuid::new_v4());
        params["session_rev"] = json!(rev);
        params["session_id"] = json!("s1");
        let res = rpc(&d, &auth, id, method, params).result.unwrap();
        id += 1;
        rev += 1;
        res
    };

    let tokens: std::collections::BTreeMap<&str, (&str, &str)> = [
        ("PROMPT_ROOT_A", ("lp:sym.root_a", "ぱぴ")),
        ("PROMPT_ROOT_B", ("lp:sym.root_b", "ぴぷ")),
        ("PROMPT_SPLIT_OR", ("lp:sym.split_or", "ぷぺ")),
        ("PROMPT_CONJ_OR", ("lp:sym.conj_or", "ぺぽ")),
    ]
    .into_iter()
    .collect();

    let mut known = std::collections::BTreeSet::<String>::new();
    let mut saw_split = false;
    let mut saw_conj = false;
    for turn in 0..8 {
        let ts = t0 + (turn as i64) * 300_000;
        let next = call_at(ts, METHOD_SESSION_NEXT, json!({}));
        assert_pre_close_clean(&next, &["lp:sym.unstaged"], "dnf_next");
        let prompt = next["prompt"]["prompt"].as_str().unwrap().to_owned();
        if prompt == "PROMPT_SPLIT_OR" {
            assert!(
                known.contains("lp:sym.root_a"),
                "split_or dealt before root_a"
            );
            saw_split = true;
        }
        if prompt == "PROMPT_CONJ_OR" {
            assert!(
                known.contains("lp:sym.root_b"),
                "conj_or dealt before root_b"
            );
            saw_conj = true;
        }
        let (lp, tok) = tokens[prompt.as_str()];
        let close = call_at(ts + 100, METHOD_ATTEMPT_SUBMIT, json!({ "input": tok }));
        assert_eq!(close["completed"], true);
        known.insert(lp.to_owned());
    }
    assert!(
        saw_split,
        "split-branch DNF LP should unlock once in-pack branch is known"
    );
    assert!(
        saw_conj,
        "multi-branch DNF LP should unlock once second branch is known"
    );
}

#[test]
fn pack_ruby_segments_and_closure_evidence_labels_on_sentence_and_vocab_turns() {
    let mut pack = synthetic_pack_json();
    pack["items"] = json!([
        {
            "id": "st:jp.eat/intro",
            "target_lp": "lp:jp.eat",
            "explanation": "EXP_EAT",
            "example": "先生は食べます。",
            "target_surface": "食べます",
            "target_reading": "たべます",
            "target_ruby": [
                { "text": "食", "reading": "た" },
                { "text": "べます" }
            ],
            "example_ja": "先生は食べます。",
            "example_reading": "せんせいはたべます",
            "example_ruby": [
                { "text": "先生", "reading": "せんせい" },
                { "text": "は" },
                { "text": "食", "reading": "た" },
                { "text": "べます。" }
            ],
            "example_en": "Sensei eats.",
            "prompt": "Say: Sensei drinks.",
            "support": ["先生 (せんせい)"],
            "hint": "HINT_DRINK",
            "answer": "先生は飲みます。",
            "answer_ruby": [
                { "text": "先生", "reading": "せんせい" },
                { "text": "は" },
                { "text": "飲", "reading": "の" },
                { "text": "みます。" }
            ],
            "slot_ruby": {
                "せんせいは": [
                    { "text": "先生", "reading": "せんせい" },
                    { "text": "は" }
                ],
                "のみます": [
                    { "text": "飲", "reading": "の" },
                    { "text": "みます" }
                ]
            },
            "lattice": {
                "lattice_id": "lat:jp_drink",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s_subj",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_subj",
                            "accepted_surfaces": ["せんせいは", "先生は"],
                            "canonical_display": "せんせいは",
                            "probed_lps": []
                        }]
                    },
                    {
                        "id": "s_pred",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_pred",
                            "accepted_surfaces": ["のみます", "飲みます"],
                            "canonical_display": "のみます",
                            "probed_lps": ["lp:jp.eat"]
                        }]
                    }
                ],
                "ordering": [{ "before": "s_subj", "after": "s_pred" }],
                "lp_bindings": []
            }
        }
    ]);
    pack["vocab_items"] = json!([
        {
            "vocab_item_id": "vocab:jp.mizu",
            "lp_id": "lp:lex.mizu.water",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "water",
            "accepted_surfaces": ["水", "みず"],
            "canonical_display": "水",
            "accepted_readings": ["みず"],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": true
        }
    ]);

    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("ruby.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("ruby-learner");

    // 1. Teach card emits target_ruby & example_ruby, never answer_ruby/slot_ruby/unfilled slot ruby.
    let teach = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        teach["prompt"]["teaching"]["target_ruby"],
        json!([{ "text": "食", "reading": "た" }, { "text": "べます" }])
    );
    assert_eq!(
        teach["prompt"]["teaching"]["example_ruby"],
        json!([
            { "text": "先生", "reading": "せんせい" },
            { "text": "は" },
            { "text": "食", "reading": "た" },
            { "text": "べます。" }
        ])
    );
    let teach_raw = serde_json::to_string(&teach).unwrap();
    assert!(!teach_raw.contains("answer_ruby"));
    assert!(!teach_raw.contains("slot_ruby"));
    assert!(!teach_raw.contains("飲みます"));

    // 2. Begin practice -> empty placed_fragments_ruby, zero answer_ruby or unfilled target ruby.
    let begin = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(begin["placed_fragments_ruby"], json!([]));
    assert_eq!(begin["prompt"]["placed_fragments_ruby"], json!([]));
    let begin_raw = serde_json::to_string(&begin).unwrap();
    assert!(!begin_raw.contains("answer_ruby"));
    assert!(!begin_raw.contains("のみます"));
    assert!(!begin_raw.contains("飲みます"));

    // 3. Place first fragment -> placed_fragments_ruby emits ONLY the placed fragment; unfilled target stays hidden.
    let partial = rpc(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "input": "先生は"
        }),
    )
    .result
    .unwrap();
    assert_eq!(
        partial["placed_fragments_ruby"],
        json!([[{ "text": "先生", "reading": "せんせい" }, { "text": "は" }]])
    );
    let partial_raw = serde_json::to_string(&partial).unwrap();
    assert!(!partial_raw.contains("answer_ruby"));
    assert!(!partial_raw.contains("のみます"));
    assert!(!partial_raw.contains("飲みます"));

    // Resume mid-practice preserves placed_fragments_ruby without leaking unfilled target slot.
    let resume = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        resume["active_prompt"]["placed_fragments_ruby"],
        json!([[{ "text": "先生", "reading": "せんせい" }, { "text": "は" }]])
    );
    assert!(!serde_json::to_string(&resume).unwrap().contains("飲みます"));

    // 4. Complete sentence -> exposes answer_ruby, placed_fragments_ruby, and learner-safe label (not lp:...).
    let done = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "input": "飲みます"
        }),
    )
    .result
    .unwrap();
    assert_eq!(done["completed"], true);
    assert_eq!(
        done["answer_ruby"],
        json!([
            { "text": "先生", "reading": "せんせい" },
            { "text": "は" },
            { "text": "飲", "reading": "の" },
            { "text": "みます。" }
        ])
    );
    assert_eq!(
        done["placed_fragments_ruby"],
        json!([
            [{ "text": "先生", "reading": "せんせい" }, { "text": "は" }],
            [{ "text": "飲", "reading": "の" }, { "text": "みます" }]
        ])
    );
    assert_eq!(
        done["closure_evidence"],
        json!([{
            "lp_id": "lp:jp.eat",
            "kind": "assisted_or_hint",
            "label": "食べます"
        }])
    );

    // 5. Give up on sentence -> exposes answer_ruby + learner-safe label.
    rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s2" }),
    )
    .result
    .unwrap();
    let give_up = rpc(
        &d,
        &auth,
        7,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s2" }),
    )
    .result
    .unwrap();
    assert_eq!(give_up["accepted_answer"], "先生は飲みます。");
    assert_eq!(
        give_up["answer_ruby"],
        json!([
            { "text": "先生", "reading": "せんせい" },
            { "text": "は" },
            { "text": "飲", "reading": "の" },
            { "text": "みます。" }
        ])
    );
    assert_eq!(
        give_up["closure_evidence"],
        json!([{
            "lp_id": "lp:jp.eat",
            "kind": "unaided_error",
            "label": "食べます"
        }])
    );

    // 6. Standalone vocab completion + give_up emit learner-safe label ("水", never "lp:...") and answer_ruby.
    let v_next = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "sv1",
            "activity_override": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    assert!(
        !serde_json::to_string(&v_next)
            .unwrap()
            .contains("answer_ruby")
    );
    let v_done = rpc(
        &d,
        &auth,
        9,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "sv1",
            "input": "みず"
        }),
    )
    .result
    .unwrap();
    assert_eq!(v_done["closure_evidence"][0]["label"], "水");
    assert_eq!(
        v_done["answer_ruby"],
        json!([{ "text": "水", "reading": "みず" }])
    );
    assert_eq!(
        v_done["placed_fragments_ruby"],
        json!([[{ "text": "水", "reading": "みず" }]])
    );

    rpc(
        &d,
        &auth,
        10,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "sv2",
            "activity_override": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    let v_gu = rpc(
        &d,
        &auth,
        11,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "sv2"
        }),
    )
    .result
    .unwrap();
    assert_eq!(v_gu["closure_evidence"][0]["label"], "水");
    assert_eq!(
        v_gu["answer_ruby"],
        json!([{ "text": "水", "reading": "みず" }])
    );
}

#[test]
fn pack_teach_card_inline_prompt_register_and_direct_submit_replay() {
    let bytes = synthetic_pack_bytes();
    let auth = AuthContext::new("teach-inline-learner");
    let t0 = 1_700_000_000_000i64;

    // 1. Teach card exposes inline `prompt` and `required_register` without leaking answers,
    // while `session.hint` remains rejected until practice begins.
    let tmp_rej = TempDir::new().unwrap();
    let db_rej = tmp_rej.path().join("teach_rej.redb");
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_rej).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0),
        );
        let next = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(next["deal_mode"], "teach");
        assert_eq!(next["stage"], "teaching");
        assert_eq!(next["prompt"]["status"], "teaching");
        assert_eq!(next["prompt"]["stage"], "teaching");
        assert_eq!(next["prompt"]["prompt"], "PROMPT_A1");
        assert_eq!(next["prompt"]["required_register"], "polite");
        assert_pre_close_clean(&next, ALL_INTERNAL_SECRETS, "teach inline prompt");

        let early_hint = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
        );
        assert_eq!(early_hint.error.unwrap().code, ERR_INVALID_PARAMS);

        // Direct rejected input from Teach transitions out of `teaching`.
        let rej = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "input": "unknown_tok"
            }),
        )
        .result
        .unwrap();
        assert_eq!(rej["completed"], false);
        assert_eq!(rej["accepted"], false);
        assert_eq!(rej["duplicate_noop"], false);
        assert_eq!(rej["status"], "in_progress");
        assert_eq!(rej["stage"], "practice");
        assert_eq!(rej["deal_mode"], "practice");
        assert_eq!(rej["scaffolded"], true);
        assert_eq!(rej["feedback_code"], "REJECT_UNMATCHED_TOKEN");
        assert_eq!(rej["teaching"]["explanation"], "EXP_A_SECRET");
    }
    // Restart + rebuild derived tables must NOT bounce back into `teaching` stage,
    // while keeping the Teach card's `teaching` explanation/example accessible.
    {
        let store = RedbEventStore::open(&db_rej).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 1_000),
        );
        let resumed = rpc(
            &d,
            &auth,
            4,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resumed["deal_mode"], "practice");
        assert_eq!(resumed["stage"], "practice");
        assert_eq!(resumed["active_prompt"]["status"], "in_progress");
        assert_eq!(
            resumed["active_prompt"]["teaching"]["explanation"],
            "EXP_A_SECRET"
        );
    }

    // 2. Direct partial placement from Teach transitions to practice and persists on resume.
    let tmp_part = TempDir::new().unwrap();
    let db_part = tmp_part.path().join("teach_part.redb");
    {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_part).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0),
        );
        let _ = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let part = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "input": "ぱぴ"
            }),
        )
        .result
        .unwrap();
        assert_eq!(part["completed"], false);
        assert_eq!(part["accepted"], true);
        assert_eq!(part["duplicate_noop"], false);
        assert_eq!(part["status"], "in_progress");
        assert_eq!(part["stage"], "practice");
        assert_eq!(part["deal_mode"], "practice");
        assert_eq!(part["scaffolded"], true);
        assert_eq!(part["feedback_code"], "SLOT_FILLED");
        assert_eq!(part["placed_fragments"], json!(["ぱぴ"]));
        assert_eq!(part["more_needed"], true);
        assert_eq!(part["ready_to_submit"], false);
        assert_eq!(part["required_register"], "polite");
    }
    {
        let store = RedbEventStore::open(&db_part).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + 1_000),
        );
        let resumed = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resumed["deal_mode"], "practice");
        assert_eq!(resumed["stage"], "practice");
        assert_eq!(
            resumed["active_prompt"]["placed_fragments"],
            json!(["ぱぴ"])
        );
        assert_eq!(
            resumed["active_prompt"]["teaching"]["explanation"],
            "EXP_A_SECRET"
        );
    }

    // 3. Direct single-shot completion from Teach closes the turn cleanly.
    let d_shot = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    );
    let _ = rpc(
        &d_shot,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let done = rpc(
        &d_shot,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "ぱぴ ぽぱ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(done["completed"], true);
    assert_eq!(done["accepted"], true);
    assert_eq!(done["feedback_code"], "ATTEMPT_COMPLETED");
    assert_eq!(done["completed_sentence"], "ぱぴ ぽぱ。");
    assert_eq!(done["deal_mode"], "practice");
    assert_eq!(done["scaffolded"], true);
}

#[test]
fn pack_single_shot_submit_superset_partial_duplicate_and_register_mismatch_fields() {
    let bytes = synthetic_pack_bytes();
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_000),
    );
    let auth = AuthContext::new("submit-superset-learner");

    let _ = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();

    // Register mismatch on `attempt.apply` emits expected_register & detected_register.
    let apply_reg = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "ぷぺ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(apply_reg["accepted"], false);
    assert_eq!(apply_reg["duplicate_noop"], false);
    assert_eq!(apply_reg["feedback_code"], "REJECT_REGISTER_MISMATCH");
    assert_eq!(apply_reg["expected_register"], "polite");
    assert_eq!(apply_reg["detected_register"], "plain");

    // Register mismatch on `attempt.submit({ input })` also emits expected_register & detected_register.
    let submit_reg = rpc(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "input": "ぷぺ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(submit_reg["completed"], false);
    assert_eq!(submit_reg["accepted"], false);
    assert_eq!(submit_reg["duplicate_noop"], false);
    assert_eq!(submit_reg["feedback_code"], "REJECT_REGISTER_MISMATCH");
    assert_eq!(submit_reg["expected_register"], "polite");
    assert_eq!(submit_reg["detected_register"], "plain");
    assert_eq!(submit_reg["required_register"], "polite");

    // Partial placement via `attempt.submit({ input })`.
    let partial = rpc(
        &d,
        &auth,
        4,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "input": "ぱぴ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(partial["completed"], false);
    assert_eq!(partial["accepted"], true);
    assert_eq!(partial["duplicate_noop"], false);
    assert_eq!(partial["feedback_code"], "SLOT_FILLED");
    assert_eq!(partial["placed_fragments"], json!(["ぱぴ"]));
    assert_eq!(partial["more_needed"], true);
    assert_eq!(partial["ready_to_submit"], false);

    // Duplicate already-filled slot via `attempt.submit({ input })`.
    let dup = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1",
            "input": "ぱぴ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(dup["completed"], false);
    assert_eq!(dup["accepted"], false);
    assert_eq!(dup["duplicate_noop"], true);
    assert_eq!(dup["feedback_code"], "NOOP_ALREADY_FILLED");

    // Final completion via `attempt.submit({ input })`.
    let done = rpc(
        &d,
        &auth,
        6,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 5,
            "session_id": "s1",
            "input": "ぽぱ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(done["completed"], true);
    assert_eq!(done["accepted"], true);
    assert_eq!(done["feedback_code"], "ATTEMPT_COMPLETED");
    assert_eq!(done["completed_sentence"], "ぱぴ ぽぱ。");
    assert_eq!(done["deal_mode"], "practice");
    assert_eq!(done["scaffolded"], true);
}

#[test]
fn pack_cached_replay_matches_fresh_engine_and_disk_rebuild() {
    let bytes = serde_json::to_vec(&synthetic_vocab_pack_json()).unwrap();
    let auth = AuthContext::new("cache-equiv-learner");
    let t0 = 1_700_000_000_000i64;

    let tmp_cached = TempDir::new().unwrap();
    let db_cached = tmp_cached.path().join("cached.redb");
    let d_cached = RpcDispatcher::new(
        RedbEventStore::open(&db_cached).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    );

    let tmp_fresh = TempDir::new().unwrap();
    let db_fresh = tmp_fresh.path().join("fresh.redb");
    let _ = RedbEventStore::open(&db_fresh).unwrap();

    let mut rev = 0u64;
    let steps: Vec<(&str, Value)> = vec![
        (METHOD_SESSION_NEXT, json!({ "session_id": "s1" })),
        (
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": "ぱぴ ぽぱ" }),
        ),
        (METHOD_SESSION_NEXT, json!({ "session_id": "s1" })),
        (
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": "ぬね ぴぽ" }),
        ),
        (METHOD_SESSION_NEXT, json!({ "session_id": "s1" })),
        (
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": "ぱぴ" }),
        ),
        (METHOD_SESSION_HINT, json!({ "session_id": "s1" })),
        (METHOD_SESSION_GIVE_UP, json!({ "session_id": "s1" })),
        (
            METHOD_SESSION_NEXT,
            json!({ "session_id": "s1", "activity_override": "vocab_standalone" }),
        ),
        (
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": "sym_a" }),
        ),
        (METHOD_SESSION_NEXT, json!({ "session_id": "s1" })),
    ];

    for (idx, (method, mut base_params)) in steps.into_iter().enumerate() {
        let seq_id = (idx as u64) + 1;
        let req_id = Uuid::from_u128(seq_id as u128);
        base_params["request_id"] = json!(req_id);
        base_params["session_rev"] = json!(rev);

        let res_cached = rpc(&d_cached, &auth, seq_id, method, base_params.clone())
            .result
            .unwrap();

        let store_fresh = RedbEventStore::open(&db_fresh).unwrap();
        store_fresh.rebuild_derived_tables_from_logs().unwrap();
        let d_fresh = RpcDispatcher::new(
            store_fresh,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0),
        );
        let res_fresh = rpc(&d_fresh, &auth, seq_id, method, base_params)
            .result
            .unwrap();

        assert_eq!(
            res_cached, res_fresh,
            "cached replay diverged from fresh rebuild on step {seq_id} ({method})"
        );
        rev = res_cached["session_rev"].as_u64().unwrap();
    }

    let sum_cached = rpc(&d_cached, &auth, 100, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    let store_fresh = RedbEventStore::open(&db_fresh).unwrap();
    let d_fresh = RpcDispatcher::new(
        store_fresh,
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    );
    let sum_fresh = rpc(&d_fresh, &auth, 100, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum_cached, sum_fresh);

    let res_resume_cached = rpc(
        &d_cached,
        &auth,
        101,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let res_resume_fresh = rpc(
        &d_fresh,
        &auth,
        101,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(res_resume_cached, res_resume_fresh);
}

#[test]
fn pack_daily_new_cap_pacing_boost_and_admin_inspector_end_to_end() {
    let pack = synthetic_multi_lp_pack_json(18, 0, &[]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("pace.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("pace-user");

    let syllables = [
        "ぱ", "ぴ", "ぷ", "ぺ", "ぽ", "ば", "び", "ぶ", "べ", "ぼ", "ま", "み", "む", "め", "も",
        "な", "に", "ぬ", "ね", "の",
    ];
    let token_for =
        |i: usize| -> String { format!("{}{}", syllables[i % 20], syllables[(i * 7 + 3) % 20]) };

    let mut rev = 0u64;
    let mut rpc_id = 1u64;
    // Teach and review first 5 LPs (cap = 5), then observe Option C auto-overflow
    // advancing daily_new_cap in batches of 3 (5 -> 8 -> 11 -> 14 -> 15) while rho < 0.70.
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);

    let expected_cap_at = |step: usize| -> u32 {
        match step {
            0..=4 => 5,
            5..=7 => 8,
            8..=10 => 11,
            11..=13 => 14,
            _ => 15,
        }
    };

    for step in 0..15 {
        let next = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1"
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_pre_close_clean(&next, &["lp:sym.m", "st:sym.m"], "teach next");
        assert_eq!(next["deal_mode"], "teach");
        assert_eq!(next["pacing"]["early_consolidation"], false);
        assert_eq!(next["pacing"]["daily_new_cap"], expected_cap_at(step));
        assert_eq!(next["pacing"]["daily_new_cap_reached"], false);
        rev = next["session_rev"].as_u64().unwrap();

        if step == 5 {
            let insp_ovf = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_ADMIN_SRS_INSPECTOR,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            rpc_id += 1;
            assert_eq!(insp_ovf["selection"]["reason"], "IntroduceNew");
            assert_eq!(insp_ovf["daily_budget"]["new_cap"], 8);
            assert_eq!(insp_ovf["daily_budget"]["base_new_cap"], 5);
            assert_eq!(insp_ovf["daily_budget"]["auto_overflow_enabled"], true);
            assert_eq!(insp_ovf["daily_budget"]["auto_overflow_active"], true);
        }

        let prompt_str = next["prompt"]["prompt"].as_str().unwrap();
        let idx: usize = prompt_str
            .strip_prefix("PROMPT_M")
            .unwrap()
            .parse()
            .unwrap();

        let done = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": token_for(idx)
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(done["completed"], true);
        assert!(done["score_delta"].as_u64().unwrap() > 0);
        rev = done["session_rev"].as_u64().unwrap();
    }

    // Advance past 120s cooldown so all 15 taught LPs enter FSRS via unscaffolded Review.
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 130_000),
    )
    .with_admin_inspector(true);

    for _ in 0..15 {
        let rnext = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1"
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(rnext["deal_mode"], "review");
        assert_eq!(rnext["pacing"]["early_consolidation"], false);
        rev = rnext["session_rev"].as_u64().unwrap();

        let prompt_str = rnext["prompt"]["prompt"].as_str().unwrap();
        let idx: usize = prompt_str
            .strip_prefix("PROMPT_M")
            .unwrap()
            .parse()
            .unwrap();
        let rdone = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": token_for(idx)
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(rdone["completed"], true);
        assert_eq!(rdone["score_delta"], 10);
        rev = rdone["session_rev"].as_u64().unwrap();
    }

    // Now 15 new LPs are introduced today -> hard daily auto-cap reached!
    // Next deal must come from EarlyConsolidation with non-leaky pacing cues.
    let ec_next = rpc(
        &d,
        &auth,
        500,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&ec_next, &["lp:sym.m", "st:sym.m"], "ec next");
    assert_eq!(ec_next["pacing"]["early_consolidation"], true);
    assert_eq!(ec_next["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(ec_next["pacing"]["new_introduced_today"], 15);
    assert_eq!(ec_next["pacing"]["daily_new_cap"], 15);
    assert_eq!(ec_next["pacing"]["daily_new_boost_today"], 0);
    assert!(ec_next["pacing"]["next_due_at_ms"].is_i64());
    assert!(ec_next["pacing"]["next_due_in_ms"].as_i64().unwrap() > 0);
    rev = ec_next["session_rev"].as_u64().unwrap();

    // session.resume reflects early_consolidation: true for the active deal.
    let resumed_ec = rpc(
        &d,
        &auth,
        501,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&resumed_ec, &["lp:sym.m", "st:sym.m"], "ec resume");
    assert_eq!(resumed_ec["pacing"]["early_consolidation"], true);
    assert_eq!(resumed_ec["pacing"]["daily_new_cap_reached"], true);

    // Admin inspector sees all 5 sections accurately!
    let insp = rpc(
        &d,
        &auth,
        502,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["selection"]["reason"], "EarlyConsolidation");
    assert!(insp["selection"]["early_consolidation_reason"].is_string());
    assert_eq!(insp["selection"]["activity_channel"], "sentence_production");
    assert_eq!(insp["daily_budget"]["new_introduced_today"], 15);
    assert_eq!(insp["daily_budget"]["new_cap"], 15);
    assert_eq!(insp["daily_budget"]["base_new_cap"], 5);
    assert_eq!(insp["daily_budget"]["new_base"], 5);
    assert_eq!(insp["daily_budget"]["daily_new_boost_today"], 0);
    assert_eq!(insp["daily_budget"]["auto_overflow_active"], false);
    assert_eq!(insp["counts"]["tracked_production"], 15);
    assert_eq!(insp["counts"]["due_production"], 0);
    assert_eq!(insp["counts"]["total_prompts"], 18);
    assert_eq!(insp["counts"]["eligible_prompts"], 18);
    assert_eq!(insp["counts"]["gated_prompts"], 0);
    assert!(insp["active_lp_fsrs"]["stability"].as_f64().unwrap() > 0.0);
    assert!(insp["active_lp_fsrs"]["difficulty"].as_f64().unwrap() > 0.0);
    assert!(insp["active_lp_fsrs"]["retrievability"].as_f64().unwrap() > 0.0);
    assert_eq!(insp["recent_deals"].as_array().unwrap().len(), 10);

    // Give up on the early consolidation turn, then boost daily new cap (+3 -> 18).
    let ec_gu = rpc(
        &d,
        &auth,
        503,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    rev = ec_gu["session_rev"].as_u64().unwrap();

    let boost_req = Uuid::new_v4();
    let boost_params = json!({
        "request_id": boost_req,
        "session_rev": rev,
        "session_id": "s1",
        "delta": 3
    });
    let boosted = rpc(
        &d,
        &auth,
        504,
        METHOD_PROFILE_BOOST_DAILY_NEW,
        boost_params.clone(),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&boosted, &["lp:sym.m", "st:sym.m"], "boosted");
    assert_eq!(boosted["ok"], true);
    assert_eq!(boosted["daily_new_boost_today"], 3);
    assert_eq!(boosted["daily_new_cap"], 18);
    assert_eq!(boosted["new_introduced_today"], 15);
    assert_eq!(boosted["pacing"]["early_consolidation"], false);
    assert_eq!(boosted["pacing"]["daily_new_cap_reached"], false);
    rev = boosted["session_rev"].as_u64().unwrap();

    // Idempotent retry must not double-boost.
    let boosted_retry = rpc(&d, &auth, 505, METHOD_PROFILE_BOOST_DAILY_NEW, boost_params)
        .result
        .unwrap();
    assert_eq!(boosted_retry["idempotent_replay"], true);
    assert_eq!(boosted_retry["daily_new_boost_today"], 3);

    // Next deal unlocks IntroduceNew / Teach immediately!
    let unlocked = rpc(
        &d,
        &auth,
        506,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&unlocked, &["lp:sym.m", "st:sym.m"], "unlocked");
    assert_eq!(unlocked["deal_mode"], "teach");
    assert_eq!(unlocked["pacing"]["early_consolidation"], false);
    assert_eq!(unlocked["pacing"]["daily_new_cap"], 18);
    assert_eq!(unlocked["pacing"]["daily_new_boost_today"], 3);
    assert_eq!(unlocked["pacing"]["daily_new_cap_reached"], false);
}

#[test]
fn pack_strict_daily_new_cap_when_hybrid_overflow_disabled() {
    use kg_schedule::{HybridOverflowConfig, SelectorConfig};

    let pack = synthetic_multi_lp_pack_json(8, 0, &[]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_selector_config(SelectorConfig {
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        });
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("strict-user");
    let mut rev = 0u64;
    let mut rpc_id = 1u64;

    for _ in 0..5 {
        let next = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(next["deal_mode"], "teach");
        assert_eq!(next["pacing"]["daily_new_cap"], 5);
        rev = next["session_rev"].as_u64().unwrap();
        let idx: usize = next["prompt"]["prompt"]
            .as_str()
            .unwrap()
            .strip_prefix("PROMPT_M")
            .unwrap()
            .parse()
            .unwrap();
        let done = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": synthetic_multi_token(idx)
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        rev = done["session_rev"].as_u64().unwrap();
    }

    let ec_next = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(ec_next["pacing"]["early_consolidation"], true);
    assert_eq!(ec_next["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(ec_next["pacing"]["daily_new_cap"], 5);

    let insp = rpc(
        &d,
        &auth,
        rpc_id + 1,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["daily_budget"]["auto_overflow_enabled"], false);
    assert_eq!(insp["daily_budget"]["auto_overflow_eligible"], false);
    assert_eq!(insp["daily_budget"]["auto_overflow_active"], false);
    assert_eq!(insp["daily_budget"]["new_cap"], 5);
}

#[test]
fn pack_admin_inspector_auto_overflow_active_vs_eligible() {
    let pack = synthetic_multi_lp_pack_json(6, 0, &[]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("ovf_inspector.redb");
    let t0 = 1_700_000_000_000i64;
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("ovf-inspector-user");
    let mut rev = 0u64;
    let mut rpc_id = 1u64;

    // Before overflow is used (0/5): eligible = true, active = false.
    let insp_0 = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(insp_0["daily_budget"]["new_introduced_today"], 0);
    assert_eq!(insp_0["daily_budget"]["new_cap"], 5);
    assert_eq!(insp_0["daily_budget"]["auto_overflow_eligible"], true);
    assert_eq!(insp_0["daily_budget"]["auto_overflow_active"], false);

    // Introduce 6 new LPs (5 within base cap + 1 into the 5->8 overflow batch).
    for step in 0..6 {
        let next = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(next["deal_mode"], "teach");
        rev = next["session_rev"].as_u64().unwrap();

        if step == 5 {
            let insp_ovf = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_ADMIN_SRS_INSPECTOR,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            rpc_id += 1;
            assert_eq!(insp_ovf["daily_budget"]["new_introduced_today"], 5);
            assert_eq!(insp_ovf["daily_budget"]["new_cap"], 8);
            assert_eq!(insp_ovf["daily_budget"]["auto_overflow_eligible"], true);
            assert_eq!(insp_ovf["daily_budget"]["auto_overflow_active"], true);
        }

        let idx: usize = next["prompt"]["prompt"]
            .as_str()
            .unwrap()
            .strip_prefix("PROMPT_M")
            .unwrap()
            .parse()
            .unwrap();
        let done = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": synthetic_multi_token(idx)
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        rev = done["session_rev"].as_u64().unwrap();
    }

    // Advance past 120s cooldown so all 6 taught LPs enter FSRS active_lps via Review.
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 130_000),
    )
    .with_admin_inspector(true);

    for _ in 0..6 {
        let rnext = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(rnext["deal_mode"], "review");
        rev = rnext["session_rev"].as_u64().unwrap();

        let idx: usize = rnext["prompt"]["prompt"]
            .as_str()
            .unwrap()
            .strip_prefix("PROMPT_M")
            .unwrap()
            .parse()
            .unwrap();
        let rdone = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": synthetic_multi_token(idx)
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        rev = rdone["session_rev"].as_u64().unwrap();
    }

    // With 0 remaining new LPs, next deal enters EarlyConsolidation even though 6 < 15 & rho < 0.70.
    let ec_next = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(ec_next["pacing"]["early_consolidation"], true);
    assert_eq!(ec_next["pacing"]["daily_new_cap"], 6);

    let insp_ec = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_ec["selection"]["reason"], "EarlyConsolidation");
    assert_eq!(insp_ec["daily_budget"]["new_introduced_today"], 6);
    assert_eq!(insp_ec["daily_budget"]["new_cap"], 6);
    assert_eq!(insp_ec["daily_budget"]["auto_overflow_eligible"], true);
    assert_eq!(insp_ec["daily_budget"]["auto_overflow_active"], false);
}

#[test]
fn pack_sentence_srs_update_eligible_gate_prevents_cram_drift_and_persists_across_rebuild() {
    let pack = synthetic_multi_lp_pack_json(1, 0, &[]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("cram_zero_drift.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("cram-learner");
    let tok = synthetic_multi_token(0);
    let near_miss = format!("ら{tok}");

    let mut rev = 0u64;
    let mut rpc_id = 1u64;
    let mut step_ts = t0;

    let open_dispatcher = |ts: i64| {
        RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        )
        .with_admin_inspector(true)
    };

    // Teach lp:sym.m0 at t0 (scaffolded Teach emits AssistedOrHint, not yet in FSRS-7).
    let d_cached = open_dispatcher(step_ts);
    let teach_next = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_pre_close_clean(&teach_next, &["lp:sym.m0", "st:sym.m0"], "teach next");
    assert_eq!(teach_next["deal_mode"], "teach");
    rev = teach_next["session_rev"].as_u64().unwrap();

    let teach_insp = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(teach_insp["selection"]["reason"], "IntroduceNew");
    assert_eq!(teach_insp["selection"]["srs_update_eligible"], true);
    assert_eq!(teach_insp["selection"]["stop_cue"], false);

    let begin = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    rev = begin["session_rev"].as_u64().unwrap();

    let teach_done = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(teach_done["completed"], true);
    assert_eq!(
        teach_done["closure_evidence"][0]["kind"],
        "assisted_or_hint"
    );
    rev = teach_done["session_rev"].as_u64().unwrap();

    // Advance past 120s cooldown -> DueReview (srs_update_eligible = true, stop_cue = false) enters FSRS-7.
    step_ts = t0 + 130_000;
    let d_cached = open_dispatcher(step_ts);
    let rev_next = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_pre_close_clean(&rev_next, &["lp:sym.m0", "st:sym.m0"], "due review next");
    assert_eq!(rev_next["deal_mode"], "review");
    assert_eq!(rev_next["pacing"]["early_consolidation"], false);
    rev = rev_next["session_rev"].as_u64().unwrap();

    let due_insp = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(due_insp["selection"]["reason"], "DueReview");
    assert_eq!(due_insp["selection"]["srs_update_eligible"], true);
    assert_eq!(due_insp["selection"]["stop_cue"], false);

    let rev_done = rpc(
        &d_cached,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(rev_done["completed"], true);
    assert_eq!(rev_done["closure_evidence"][0]["kind"], "unaided_correct");
    rev = rev_done["session_rev"].as_u64().unwrap();

    // 10x CooldownRefresh cramming at 30s+ spacing (all inside 120s cooldown): srs_update_eligible == false -> 0 drift!
    let mut baseline_fsrs: Option<Value> = None;
    for k in 0..10 {
        let cram_ts = step_ts + 30_000 + (k as i64) * 5_000;
        let d_cram = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(cram_ts),
        )
        .with_admin_inspector(true);

        let next = rpc(
            &d_cram,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_pre_close_clean(&next, &["lp:sym.m0", "st:sym.m0"], "cooldown next");
        assert_eq!(next["pacing"]["early_consolidation"], true);
        rev = next["session_rev"].as_u64().unwrap();

        let insp = rpc(
            &d_cram,
            &auth,
            rpc_id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(insp["selection"]["reason"], "EarlyConsolidation");
        assert_eq!(
            insp["selection"]["early_consolidation_reason"],
            "cooldown_refresh"
        );
        assert_eq!(insp["selection"]["srs_update_eligible"], false);
        assert_eq!(insp["selection"]["stop_cue"], true);
        assert_eq!(insp["active_lp_fsrs"]["reviews"], 1);

        if let Some(ref base) = baseline_fsrs {
            assert_eq!(insp["active_lp_fsrs"]["stability"], base["stability"]);
            assert_eq!(insp["active_lp_fsrs"]["difficulty"], base["difficulty"]);
            assert_eq!(insp["active_lp_fsrs"]["reviews"], base["reviews"]);
            assert_eq!(insp["active_lp_fsrs"]["lapses"], base["lapses"]);
            assert_eq!(
                insp["active_lp_fsrs"]["next_due_at_ms"],
                base["next_due_at_ms"]
            );
            assert_eq!(
                insp["active_lp_fsrs"]["cooldown_until_ms"],
                base["cooldown_until_ms"]
            );
        } else {
            baseline_fsrs = Some(insp["active_lp_fsrs"].clone());
        }

        // On the first ineligible turn, verify persistence across session.resume, fresh engine, and disk rebuild.
        if k == 0 {
            let resumed = rpc(
                &d_cram,
                &auth,
                rpc_id,
                METHOD_SESSION_RESUME,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            rpc_id += 1;
            assert_pre_close_clean(&resumed, &["lp:sym.m0", "st:sym.m0"], "cooldown resume");
            assert_eq!(resumed["pacing"]["early_consolidation"], true);

            let rebuilt_store = RedbEventStore::open(&db_path).unwrap();
            rebuilt_store.rebuild_derived_tables_from_logs().unwrap();
            let d_rebuilt = RpcDispatcher::new(
                rebuilt_store,
                CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
                FixedClock::new(cram_ts),
            )
            .with_admin_inspector(true);
            let rebuilt_insp = rpc(
                &d_rebuilt,
                &auth,
                rpc_id,
                METHOD_ADMIN_SRS_INSPECTOR,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            rpc_id += 1;
            assert_eq!(insp, rebuilt_insp);
            let rebuilt_resume = rpc(
                &d_rebuilt,
                &auth,
                rpc_id,
                METHOD_SESSION_RESUME,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            rpc_id += 1;
            assert_eq!(resumed, rebuilt_resume);
        }

        let done = rpc(
            &d_cram,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(done["completed"], true);
        assert_eq!(done["closure_evidence"][0]["kind"], "exposed_only");
        rev = done["session_rev"].as_u64().unwrap();
    }

    // Eligible LowRetrievability turn at +10 min (R < 0.98, past 120s cooldown) MUST update FSRS-7!
    let low_r_ts = step_ts + 600_000;
    let d_low_r = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(low_r_ts),
    )
    .with_admin_inspector(true);
    let low_r_next = rpc(
        &d_low_r,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(low_r_next["pacing"]["early_consolidation"], true);
    rev = low_r_next["session_rev"].as_u64().unwrap();

    let low_r_insp = rpc(
        &d_low_r,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(low_r_insp["selection"]["reason"], "EarlyConsolidation");
    assert_eq!(
        low_r_insp["selection"]["early_consolidation_reason"],
        "low_retrievability"
    );
    assert_eq!(low_r_insp["selection"]["srs_update_eligible"], true);
    assert_eq!(low_r_insp["selection"]["stop_cue"], true);
    let base = baseline_fsrs.unwrap();
    // Still 0 drift from the 10 CooldownRefresh passes before LowRetrievability completes!
    assert_eq!(low_r_insp["active_lp_fsrs"]["stability"], base["stability"]);
    assert_eq!(low_r_insp["active_lp_fsrs"]["reviews"], 1);
    assert_eq!(
        low_r_insp["active_lp_fsrs"]["next_due_at_ms"],
        base["next_due_at_ms"]
    );

    let low_r_done = rpc(
        &d_low_r,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(low_r_done["completed"], true);
    assert_eq!(low_r_done["closure_evidence"][0]["kind"], "unaided_correct");
    rev = low_r_done["session_rev"].as_u64().unwrap();

    // Now at 3m spacing (180s >= 120s cooldown, R >= 0.98, dt < 6h): VoluntaryRefresh (srs_update_eligible == false).
    // Run 10x consecutive Good passes -> 0 FSRS-7 drift!
    let mut vr_baseline: Option<Value> = None;
    for k in 1..=10 {
        let vr_ts = low_r_ts + (k as i64) * 180_000;
        let d_vr = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(vr_ts),
        )
        .with_admin_inspector(true);

        let next = rpc(
            &d_vr,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_pre_close_clean(&next, &["lp:sym.m0", "st:sym.m0"], "voluntary next");
        assert_eq!(next["pacing"]["early_consolidation"], true);
        rev = next["session_rev"].as_u64().unwrap();

        let insp = rpc(
            &d_vr,
            &auth,
            rpc_id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(insp["selection"]["reason"], "EarlyConsolidation");
        assert_eq!(
            insp["selection"]["early_consolidation_reason"],
            "voluntary_refresh"
        );
        assert_eq!(insp["selection"]["srs_update_eligible"], false);
        assert_eq!(insp["selection"]["stop_cue"], true);
        assert_eq!(insp["active_lp_fsrs"]["reviews"], 2);
        assert!(
            insp["active_lp_fsrs"]["stability"].as_f64().unwrap()
                > base["stability"].as_f64().unwrap()
        );
        assert!(
            insp["active_lp_fsrs"]["next_due_at_ms"].as_i64().unwrap()
                > base["next_due_at_ms"].as_i64().unwrap()
        );

        if let Some(ref vr_base) = vr_baseline {
            assert_eq!(insp["active_lp_fsrs"]["stability"], vr_base["stability"]);
            assert_eq!(insp["active_lp_fsrs"]["difficulty"], vr_base["difficulty"]);
            assert_eq!(insp["active_lp_fsrs"]["reviews"], vr_base["reviews"]);
            assert_eq!(insp["active_lp_fsrs"]["lapses"], vr_base["lapses"]);
            assert_eq!(
                insp["active_lp_fsrs"]["next_due_at_ms"],
                vr_base["next_due_at_ms"]
            );
            assert_eq!(
                insp["active_lp_fsrs"]["cooldown_until_ms"],
                vr_base["cooldown_until_ms"]
            );
        } else {
            vr_baseline = Some(insp["active_lp_fsrs"].clone());
        }

        let done = rpc(
            &d_vr,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(done["completed"], true);
        assert_eq!(done["closure_evidence"][0]["kind"], "exposed_only");
        rev = done["session_rev"].as_u64().unwrap();
    }

    // Spec-mandated error & give-up behavior on an srs_update_eligible == false turn:
    // Contrast near-miss error and give-up both map to ExposedOnly/Unobserved with 0 FSRS-7 drift (`srs-scheduler.md` §1.4 #6, §7.1 Tier 6).
    let err_ts = low_r_ts + 11 * 180_000;
    let d_err = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(err_ts),
    )
    .with_admin_inspector(true);
    let err_next = rpc(
        &d_err,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    rev = err_next["session_rev"].as_u64().unwrap();

    // Restart engine before submitting near-miss error to verify replay_session restores srs_update_eligible == false!
    let d_err_restarted = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(err_ts),
    )
    .with_admin_inspector(true);
    let bad_submit = rpc(
        &d_err_restarted,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": near_miss }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_pre_close_clean(&bad_submit, &["lp:sym.m0", "st:sym.m0"], "ineligible error");
    assert_eq!(bad_submit["accepted"], false);
    assert_eq!(bad_submit["completed"], false);
    assert_eq!(bad_submit["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    rev = bad_submit["session_rev"].as_u64().unwrap();

    let err_complete = rpc(
        &d_err_restarted,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(err_complete["completed"], true);
    assert_eq!(err_complete["closure_evidence"][0]["kind"], "exposed_only");
    rev = err_complete["session_rev"].as_u64().unwrap();

    // Next turn: give up while srs_update_eligible == false -> no lapse recorded, 0 drift.
    let gu_ts = low_r_ts + 12 * 180_000;
    let d_gu = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(gu_ts),
    )
    .with_admin_inspector(true);
    let gu_next = rpc(
        &d_gu,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    rev = gu_next["session_rev"].as_u64().unwrap();

    let gu_res = rpc(
        &d_gu,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(gu_res["given_up"], true);
    assert_eq!(gu_res["closure_evidence"][0]["kind"], "unobserved");
    rev = gu_res["session_rev"].as_u64().unwrap();

    let sum_after_vr = rpc(&d_gu, &auth, rpc_id, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    rpc_id += 1;
    assert_eq!(sum_after_vr["lp_evidence"]["lp:sym.m0"]["unaided_error"], 0);
    assert_eq!(
        sum_after_vr["lp_evidence"]["lp:sym.m0"]["unaided_correct"],
        2
    );
    assert!(
        sum_after_vr["lp_evidence"]["lp:sym.m0"]["exposed_only"]
            .as_u64()
            .unwrap()
            >= 21
    );

    // Finally advance past next_due_at_ms (+11 days): DueReview MUST be eligible and update FSRS-7!
    let vr_base = vr_baseline.unwrap();
    let due_ts = vr_base["next_due_at_ms"].as_i64().unwrap() + 60_000;
    let d_due = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(due_ts),
    )
    .with_admin_inspector(true);
    let final_due_next = rpc(
        &d_due,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(final_due_next["deal_mode"], "review");
    assert_eq!(final_due_next["pacing"]["early_consolidation"], false);
    rev = final_due_next["session_rev"].as_u64().unwrap();

    let final_due_insp = rpc(
        &d_due,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(final_due_insp["selection"]["reason"], "DueReview");
    assert_eq!(final_due_insp["selection"]["srs_update_eligible"], true);
    assert_eq!(final_due_insp["selection"]["stop_cue"], false);
    // Still exact zero drift from all 20 ineligible passes + 1 error + 1 give-up!
    assert_eq!(
        final_due_insp["active_lp_fsrs"]["stability"],
        vr_base["stability"]
    );
    assert_eq!(
        final_due_insp["active_lp_fsrs"]["difficulty"],
        vr_base["difficulty"]
    );
    assert_eq!(final_due_insp["active_lp_fsrs"]["reviews"], 2);
    assert_eq!(final_due_insp["active_lp_fsrs"]["lapses"], 0);
    assert_eq!(
        final_due_insp["active_lp_fsrs"]["next_due_at_ms"],
        vr_base["next_due_at_ms"]
    );

    let final_done = rpc(
        &d_due,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": tok }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(final_done["completed"], true);
    assert_eq!(final_done["closure_evidence"][0]["kind"], "unaided_correct");
    rev = final_done["session_rev"].as_u64().unwrap();

    // Verify FSRS-7 updated after the DueReview!
    let post_due_next = rpc(
        &d_due,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    let _ = post_due_next;
    let post_due_insp = rpc(
        &d_due,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(post_due_insp["active_lp_fsrs"]["reviews"], 3);
    assert!(
        post_due_insp["active_lp_fsrs"]["stability"]
            .as_f64()
            .unwrap()
            > vr_base["stability"].as_f64().unwrap()
    );
}

#[test]
fn pack_replay_prefix_cache_matches_fresh_rebuild_across_ineligible_early_consolidation() {
    let pack = synthetic_multi_lp_pack_json(1, 0, &[]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_cached = tmp.path().join("ec_cached.redb");
    let db_fresh = tmp.path().join("ec_fresh.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("ec-parity-user");
    let tok = synthetic_multi_token(0);
    let near_miss = format!("ら{tok}");

    let clock_ms = Arc::new(AtomicI64::new(t0));
    let d_cached = RpcDispatcher::new(
        RedbEventStore::open(&db_cached).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        SharedClock(Arc::clone(&clock_ms)),
    )
    .with_admin_inspector(true);

    // Step-by-step parity across ExposureOnlyWhilePaused -> Teach -> Review -> CooldownRefresh (pass + error) -> LowRetrievability -> VoluntaryRefresh.
    let script: Vec<(i64, &str, Value)> = vec![
        // mode="review" before any LP is introduced -> ExposureOnlyWhilePaused (srs_update_eligible == false)
        (
            t0,
            METHOD_SESSION_NEXT,
            json!({ "session_id": "s1", "mode": "review" }),
        ),
        (t0, METHOD_ATTEMPT_SUBMIT, json!({ "session_id": "s1" })),
        (
            t0,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": tok }),
        ),
        // mode="practice" still deals Teach because ExposureOnlyWhilePaused did not mark LP introduced.
        (t0, METHOD_SESSION_NEXT, json!({ "session_id": "s1" })),
        (t0, METHOD_ATTEMPT_SUBMIT, json!({ "session_id": "s1" })),
        (
            t0,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": tok }),
        ),
        (
            t0 + 130_000,
            METHOD_SESSION_NEXT,
            json!({ "session_id": "s1" }),
        ),
        (
            t0 + 130_000,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": tok }),
        ),
        // Inside 120s cooldown -> CooldownRefresh (srs_update_eligible == false)
        (
            t0 + 160_000,
            METHOD_SESSION_NEXT,
            json!({ "session_id": "s1" }),
        ),
        (
            t0 + 160_000,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": near_miss }),
        ),
        (
            t0 + 160_000,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": tok }),
        ),
        // Past 120s cooldown, R < 0.98 at +10 min -> LowRetrievability (srs_update_eligible == true)
        (
            t0 + 730_000,
            METHOD_SESSION_NEXT,
            json!({ "session_id": "s1" }),
        ),
        (
            t0 + 730_000,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "session_id": "s1", "input": tok }),
        ),
        // +3 min -> VoluntaryRefresh (srs_update_eligible == false)
        (
            t0 + 910_000,
            METHOD_SESSION_NEXT,
            json!({ "session_id": "s1" }),
        ),
    ];

    let mut rev = 0u64;
    for (idx, (ts, method, mut base_params)) in script.into_iter().enumerate() {
        let seq_id = (idx as u64) + 1;
        base_params["request_id"] = json!(Uuid::from_u128(seq_id as u128));
        base_params["session_rev"] = json!(rev);

        clock_ms.store(ts, Ordering::SeqCst);
        let res_cached = rpc(&d_cached, &auth, seq_id, method, base_params.clone())
            .result
            .unwrap();
        let store_fresh = RedbEventStore::open(&db_fresh).unwrap();
        store_fresh.rebuild_derived_tables_from_logs().unwrap();
        let d_fresh = RpcDispatcher::new(
            store_fresh,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        )
        .with_admin_inspector(true);
        let res_fresh = rpc(&d_fresh, &auth, seq_id, method, base_params)
            .result
            .unwrap();
        assert_eq!(res_cached, res_fresh, "step {seq_id} diverged");
        rev = res_cached["session_rev"].as_u64().unwrap();

        let insp_cached = rpc(
            &d_cached,
            &auth,
            1000 + seq_id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        let insp_fresh = rpc(
            &d_fresh,
            &auth,
            1000 + seq_id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(insp_cached, insp_fresh, "inspector step {seq_id} diverged");

        if seq_id == 1 {
            assert_eq!(insp_cached["selection"]["reason"], "EarlyConsolidation");
            assert_eq!(
                insp_cached["selection"]["early_consolidation_reason"],
                "exposure_only_while_paused"
            );
            assert_eq!(insp_cached["selection"]["srs_update_eligible"], false);
            assert_eq!(insp_cached["selection"]["stop_cue"], true);
        } else if seq_id == 4 {
            assert_eq!(res_cached["deal_mode"], "teach");
            assert_eq!(insp_cached["selection"]["reason"], "IntroduceNew");
            assert_eq!(insp_cached["selection"]["srs_update_eligible"], true);
            assert_eq!(insp_cached["selection"]["stop_cue"], false);
            assert_eq!(insp_cached["counts"]["tracked_production"], 0);
        } else if seq_id == 9 {
            assert_eq!(insp_cached["selection"]["reason"], "EarlyConsolidation");
            assert_eq!(
                insp_cached["selection"]["early_consolidation_reason"],
                "cooldown_refresh"
            );
            assert_eq!(insp_cached["selection"]["srs_update_eligible"], false);
            assert_eq!(insp_cached["selection"]["stop_cue"], true);
        } else if seq_id == 12 {
            assert_eq!(insp_cached["selection"]["reason"], "EarlyConsolidation");
            assert_eq!(
                insp_cached["selection"]["early_consolidation_reason"],
                "low_retrievability"
            );
            assert_eq!(insp_cached["selection"]["srs_update_eligible"], true);
            assert_eq!(insp_cached["selection"]["stop_cue"], true);
        } else if seq_id == 14 {
            assert_eq!(insp_cached["selection"]["reason"], "EarlyConsolidation");
            assert_eq!(
                insp_cached["selection"]["early_consolidation_reason"],
                "voluntary_refresh"
            );
            assert_eq!(insp_cached["selection"]["srs_update_eligible"], false);
            assert_eq!(insp_cached["selection"]["stop_cue"], true);
            assert_eq!(insp_cached["active_lp_fsrs"]["lapses"], 0);
            assert_eq!(insp_cached["active_lp_fsrs"]["reviews"], 2);
        }

        let res_resume_cached = rpc(
            &d_cached,
            &auth,
            2000 + seq_id,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        let res_resume_fresh = rpc(
            &d_fresh,
            &auth,
            2000 + seq_id,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(
            res_resume_cached, res_resume_fresh,
            "resume step {seq_id} diverged"
        );
    }
}

#[test]
fn pack_inline_teach_completions_count_toward_daily_new_cap_and_consolidate_without_double_count() {
    let pack = synthetic_multi_lp_pack_json(18, 0, &[]);
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("teach_cap.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("teach-cap-user");

    let syllables = [
        "ぱ", "ぴ", "ぷ", "ぺ", "ぽ", "ば", "び", "ぶ", "べ", "ぼ", "ま", "み", "む", "め", "も",
        "な", "に", "ぬ", "ね", "の",
    ];
    let token_for =
        |i: usize| -> String { format!("{}{}", syllables[i % 20], syllables[(i * 7 + 3) % 20]) };

    let mut rev = 0u64;
    let mut rpc_id = 1u64;
    let mut taught_indices = Vec::new();

    // Complete 15 brand-new sentence Teach cards inline (straight from the Teach card,
    // without waiting 120s for unscaffolded Review). Each completion must increment
    // `new_introduced_today` while Option C advances daily_new_cap 5 -> 8 -> 11 -> 14 -> 15.
    for step in 0..15 {
        let expected_cap = match step {
            0..=4 => 5,
            5..=7 => 8,
            8..=10 => 11,
            11..=13 => 14,
            _ => 15,
        };
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(t0 + (step as i64) * 5_000),
        );
        let next = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1"
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(next["deal_mode"], "teach");
        assert_eq!(next["pacing"]["new_introduced_today"], step);
        assert_eq!(next["pacing"]["daily_new_cap"], expected_cap);
        assert_eq!(next["pacing"]["daily_new_cap_reached"], false);
        assert_eq!(next["pacing"]["early_consolidation"], false);
        rev = next["session_rev"].as_u64().unwrap();

        let idx: usize = next["prompt"]["prompt"]
            .as_str()
            .unwrap()
            .strip_prefix("PROMPT_M")
            .unwrap()
            .parse()
            .unwrap();
        taught_indices.push(idx);

        // Single-shot inline Teach submission (matches web/kg-play.js).
        let done = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": token_for(idx)
            }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(done["completed"], true);
        rev = done["session_rev"].as_u64().unwrap();
    }

    // Turn 16 at t0 + 75s (inside the 120s Teach cooldown): hard daily auto-cap 15/15 must
    // fire EarlyConsolidation on one of the 15 already-taught LPs in Practice mode rather than
    // dealing a 16th Teach card, and report next_due_in_ms for the upcoming cooldown review.
    let d_cap = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 75_000),
    )
    .with_admin_inspector(true);
    let ec_next = rpc(
        &d_cap,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(ec_next["deal_mode"], "practice");
    assert_eq!(ec_next["pacing"]["early_consolidation"], true);
    assert_eq!(ec_next["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(ec_next["pacing"]["new_introduced_today"], 15);
    assert_eq!(ec_next["pacing"]["daily_new_cap"], 15);
    let next_due_in_ms = ec_next["pacing"]["next_due_in_ms"].as_i64().unwrap();
    assert!(
        next_due_in_ms > 0 && next_due_in_ms <= 120_000,
        "expected next_due_in_ms in (0, 120_000], got {next_due_in_ms}"
    );
    let ec_idx: usize = ec_next["prompt"]["prompt"]
        .as_str()
        .unwrap()
        .strip_prefix("PROMPT_M")
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        taught_indices.contains(&ec_idx),
        "consolidation turn must revisit an already-taught LP, got PROMPT_M{ec_idx}"
    );
    rev = ec_next["session_rev"].as_u64().unwrap();

    let insp = rpc(
        &d_cap,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(insp["selection"]["reason"], "EarlyConsolidation");
    assert_eq!(
        insp["selection"]["early_consolidation_reason"],
        "cooldown_refresh"
    );
    assert_eq!(insp["selection"]["srs_update_eligible"], false);
    assert_eq!(insp["selection"]["stop_cue"], true);
    assert_eq!(insp["daily_budget"]["new_introduced_today"], 15);

    // Completing the cooldown consolidation turn must not create an FSRS record or alter cap.
    let ec_done = rpc(
        &d_cap,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": token_for(ec_idx)
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(ec_done["completed"], true);
    rev = ec_done["session_rev"].as_u64().unwrap();

    // Boosting the daily limit by +5 from 15/15 immediately unlocks Teach #16 (cap 20).
    let boost = rpc(
        &d_cap,
        &auth,
        rpc_id,
        METHOD_PROFILE_BOOST_DAILY_NEW,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "delta": 5
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(boost["daily_new_cap"], 20);
    assert_eq!(boost["new_introduced_today"], 15);
    assert_eq!(boost["pacing"]["daily_new_cap_reached"], false);
    rev = boost["session_rev"].as_u64().unwrap();

    let sixteenth = rpc(
        &d_cap,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(sixteenth["deal_mode"], "teach");
    assert_eq!(sixteenth["pacing"]["early_consolidation"], false);
    let sixteenth_idx: usize = sixteenth["prompt"]["prompt"]
        .as_str()
        .unwrap()
        .strip_prefix("PROMPT_M")
        .unwrap()
        .parse()
        .unwrap();
    assert!(!taught_indices.contains(&sixteenth_idx));
    rev = sixteenth["session_rev"].as_u64().unwrap();

    let sixteenth_done = rpc(
        &d_cap,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": token_for(sixteenth_idx)
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(sixteenth_done["completed"], true);
    rev = sixteenth_done["session_rev"].as_u64().unwrap();

    // Next day (t0 + 24h): the 16 taught LPs take their first unscaffolded Review and enter FSRS,
    // but must NOT double-count against day 1's `new_introduced_today` (stays 0 on day 1).
    let d_next_day = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 86_400_000),
    )
    .with_admin_inspector(true);
    let rev_next = rpc(
        &d_next_day,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(rev_next["deal_mode"], "review");
    let rev_idx: usize = rev_next["prompt"]["prompt"]
        .as_str()
        .unwrap()
        .strip_prefix("PROMPT_M")
        .unwrap()
        .parse()
        .unwrap();
    rev = rev_next["session_rev"].as_u64().unwrap();
    let rev_done = rpc(
        &d_next_day,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": token_for(rev_idx)
        }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(rev_done["completed"], true);

    let insp_day1 = rpc(
        &d_next_day,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_day1["counts"]["tracked_production"], 1);
    assert_eq!(
        insp_day1["daily_budget"]["new_introduced_today"], 0,
        "first unscaffolded Review on day 1 must not double-count LP introduced on day 0"
    );
}

#[test]
fn nb4_vocab_deal_interrupting_unclosed_sentence_turn_matches_incremental_and_full_replay() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("events.redb");
    let bytes = serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "edition_id": "unratified",
        "rubric_eligible": false,
        "author": "test",
        "rubric_points": 0,
        "labels": {
            "preview": "p", "teach": "t", "example": "e", "practice": "pr",
            "so_far": "s", "more_needed": "m", "placed": "pl", "not_placed": "np",
            "duplicate": "d", "bind": "b", "register_mismatch": "rm", "order": "o",
            "complete": "c", "hint": "h", "answer": "a", "challenge": "ch",
            "actions": "ac", "continue": "co", "stop": "st", "again": "ag",
            "saved": "sv", "review": "rv"
        },
        "items": [{
            "id": "st:nb4/intro",
            "target_lp": "lp:lex.a.one",
            "explanation": "EXP_A",
            "example": "あ (あ) \"A\"",
            "prompt": "Say A",
            "support": [],
            "hint": "HINT_A",
            "answer": "あ",
            "lattice": {
                "lattice_id": "preview:st:nb4/intro",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "",
                "slots": [{
                    "id": "SLOT_A",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "R_A",
                        "accepted_surfaces": ["あ"],
                        "canonical_display": "あ",
                        "probed_lps": ["lp:lex.a.one"]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }],
        "vocab_items": [{
            "vocab_item_id": "vocab:lex.a.one",
            "lp_id": "lp:lex.a.one",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "One",
            "accepted_surfaces": ["あ"],
            "canonical_display": "あ",
            "accepted_readings": ["あ"],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": true
        }]
    }))
    .unwrap();

    let t0 = 1_750_000_000_000i64;
    let d_inc = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("nb4_test");

    // Start an unclosed sentence turn on s1 (`lp:lex.a.one`).
    let first = rpc(
        &d_inc,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(first["deal_mode"], "teach");
    let mut rev = first["session_rev"].as_u64().unwrap();

    // Interrupt the unclosed sentence turn with vocab_standalone + session.next (ACTION_VOCAB_DEAL).
    let mode_res = rpc(
        &d_inc,
        &auth,
        2,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    rev = mode_res["session_rev"].as_u64().unwrap();

    let vocab_deal = rpc(
        &d_inc,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(vocab_deal["activity_channel"], "vocab_standalone");
    rev = vocab_deal["session_rev"].as_u64().unwrap();

    let vocab_done = rpc(
        &d_inc,
        &auth,
        4,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "input": "あ"
        }),
    )
    .result
    .unwrap();
    assert_eq!(vocab_done["completed"], true);

    let insp_inc = rpc(
        &d_inc,
        &auth,
        5,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();

    // Full rebuild on a fresh engine must produce the exact same inspector & resume state.
    let d_full = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);
    let insp_full = rpc(
        &d_full,
        &auth,
        6,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();

    assert_eq!(insp_inc, insp_full);
    assert_eq!(insp_inc["counts"]["tracked_production"], 0);
    assert_eq!(insp_inc["counts"]["tracked_vocab"], 1);
}

#[test]
fn pack_prose_ruby_pre_close_leak_safety_and_validation() {
    let mut pack = synthetic_pack_json();
    pack["items"] = json!([
        {
            "id": "st:pr.a/intro",
            "target_lp": "lp:pr.a",
            "explanation": "Use 食べる cleanly.",
            "explanation_ruby": [
                { "text": "Use " },
                { "text": "食", "reading": "た" },
                { "text": "べる cleanly." }
            ],
            "example": "食べます。",
            "prompt": "Say: eat.",
            "support": ["食べる (たべる)"],
            "hint": "Look at 行った.",
            "hint_ruby": [
                { "text": "Look at " },
                { "text": "行", "reading": "い" },
                { "text": "った." }
            ],
            "answer": "食べます。",
            "lattice": {
                "lattice_id": "lat:pr_a",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s_pred",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_pred",
                            "accepted_surfaces": ["たべます", "食べます"],
                            "canonical_display": "たべます",
                            "probed_lps": ["lp:pr.a"]
                        }]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        }
    ]);

    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(AtomicI64::new(1_700_000_000_000));
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("prose_ruby_leaks.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        SharedClock(clock.clone()),
    );
    let auth = AuthContext::new("prose-ruby-learner");

    // 1. Teach card: `explanation_ruby` is PRESENT inside `teaching`; `hint_ruby` / `hint_cues_ruby` are ABSENT.
    let teach = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(teach["deal_mode"], "teach");
    assert_eq!(
        teach["prompt"]["teaching"]["explanation_ruby"],
        json!([
            { "text": "Use " },
            { "text": "食", "reading": "た" },
            { "text": "べる cleanly." }
        ])
    );
    let teach_raw = serde_json::to_string(&teach).unwrap();
    assert!(!teach_raw.contains("hint_ruby"));
    assert!(!teach_raw.contains("hint_cues_ruby"));
    assert!(!teach_raw.contains("行った"));

    // Resume during Teach keeps `explanation_ruby` and leaks zero hint ruby.
    let resume_teach = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        resume_teach["active_prompt"]["teaching"]["explanation_ruby"],
        teach["prompt"]["teaching"]["explanation_ruby"]
    );
    assert!(
        !serde_json::to_string(&resume_teach)
            .unwrap()
            .contains("hint_ruby")
    );

    // 2. Begin practice: `explanation_ruby`, `hint_ruby`, and `hint_cues_ruby` are ALL ABSENT on BEGIN_PRACTICE.
    let begin = rpc(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let begin_raw = serde_json::to_string(&begin).unwrap();
    assert!(!begin_raw.contains("explanation_ruby"));
    assert!(!begin_raw.contains("hint_ruby"));
    assert!(!begin_raw.contains("hint_cues_ruby"));
    assert!(!begin_raw.contains("行った"));

    // Resume before Hint (`hints_used == 0`): `teaching.explanation_ruby` persists; hint-ruby keys remain ABSENT.
    let resume_pre_hint = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let resume_pre_raw = serde_json::to_string(&resume_pre_hint).unwrap();
    assert_eq!(
        resume_pre_hint["active_prompt"]["teaching"]["explanation_ruby"],
        teach["prompt"]["teaching"]["explanation_ruby"]
    );
    assert!(!resume_pre_raw.contains("hint_ruby"));
    assert!(!resume_pre_raw.contains("hint_cues_ruby"));

    // 3. Request Hint: `hint_ruby` and `hint_cues_ruby` are PRESENT; `explanation_ruby` stays ABSENT on `session.hint`.
    let hint = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let expected_hint_ruby = json!([
        { "text": "Look at " },
        { "text": "行", "reading": "い" },
        { "text": "った." }
    ]);
    assert_eq!(hint["hint_ruby"], expected_hint_ruby);
    assert_eq!(hint["hint_cues_ruby"], json!([expected_hint_ruby]));
    assert!(
        !serde_json::to_string(&hint)
            .unwrap()
            .contains("explanation_ruby")
    );

    // Resume after Hint (`hints_used > 0`): `hint_cues_ruby` and Teach `explanation_ruby` are preserved.
    let resume_post_hint = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        resume_post_hint["active_prompt"]["hint_cues_ruby"],
        json!([expected_hint_ruby])
    );
    assert_eq!(
        resume_post_hint["active_prompt"]["teaching"]["explanation_ruby"],
        teach["prompt"]["teaching"]["explanation_ruby"]
    );

    // Complete item and advance clock past cooldown -> Review prompt has ZERO `explanation_ruby` / `hint_ruby`.
    rpc(
        &d,
        &auth,
        7,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "input": "食べます"
        }),
    )
    .result
    .unwrap();
    clock.fetch_add(130_000, Ordering::SeqCst);
    let review = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(review["deal_mode"], "review");
    let review_raw = serde_json::to_string(&review).unwrap();
    assert!(!review_raw.contains("explanation_ruby"));
    assert!(!review_raw.contains("hint_ruby"));
    assert!(!review_raw.contains("hint_cues_ruby"));

    // 4. Pack validation rejects mismatched concat, missing kanji reading, and non-kana reading.
    let mut bad_concat = pack.clone();
    bad_concat["items"][0]["explanation_ruby"] = json!([{ "text": "Wrong" }]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_concat).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut missing_kanji_reading = pack.clone();
    missing_kanji_reading["items"][0]["hint_ruby"] = json!([{ "text": "Look at 行った." }]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&missing_kanji_reading).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_kana = pack.clone();
    bad_kana["items"][0]["explanation_ruby"] = json!([
        { "text": "Use " },
        { "text": "食", "reading": "ta" },
        { "text": "べる cleanly." }
    ]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_kana).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut non_kanji_expl_reading = pack.clone();
    non_kanji_expl_reading["items"][0]["explanation_ruby"] = json!([
        { "text": "Use ", "reading": "ゆーず" },
        { "text": "食", "reading": "た" },
        { "text": "べる cleanly." }
    ]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&non_kanji_expl_reading).unwrap())
            .unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut non_kanji_hint_reading = pack;
    non_kanji_hint_reading["items"][0]["hint_ruby"] = json!([
        { "text": "Look at " },
        { "text": "行", "reading": "い" },
        { "text": "った.", "reading": "った" }
    ]);
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&non_kanji_hint_reading).unwrap())
            .unwrap_err(),
        PackLoadError::InvalidField
    );
}

#[test]
fn pack_vocab_multi_reading_kanji_emits_canonical_ruby_without_pre_close_leak() {
    let base_pack = synthetic_vocab_pack_json();
    let multi_cases = [
        (
            "vocab:lex.tatsu.stand",
            "lp:lex.tatsu.stand",
            "stand up",
            "立つ",
            "たつ",
            json!(["たち", "たった", "たつ"]),
            json!([{ "text": "立", "reading": "た" }, { "text": "つ" }]),
        ),
        (
            "vocab:lex.taberu.eat",
            "lp:lex.taberu.eat",
            "eat",
            "食べる",
            "たべる",
            json!(["たべ", "たべた", "たべる"]),
            json!([{ "text": "食", "reading": "た" }, { "text": "べる" }]),
        ),
        (
            "vocab:lex.nani.what",
            "lp:lex.nani.what",
            "what",
            "何",
            "なに",
            json!(["なに", "なん"]),
            json!([{ "text": "何", "reading": "なに" }]),
        ),
        (
            "vocab:lex.kuru.come",
            "lp:lex.kuru.come",
            "come",
            "来る",
            "くる",
            json!(["き", "きた", "くる"]),
            json!([{ "text": "来", "reading": "く" }, { "text": "る" }]),
        ),
    ];

    for (vid, lid, cue, display, canon_read, readings, expected_ruby) in multi_cases {
        let mut pack = base_pack.clone();
        pack["vocab_items"] = json!([{
            "vocab_item_id": vid,
            "lp_id": lid,
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": "N5",
            "quiz_kind": "meaning_to_surface",
            "prompt_token": cue,
            "required_register": null,
            "accepted_surfaces": [display, canon_read],
            "canonical_display": display,
            "canonical_reading": canon_read,
            "accepted_readings": readings,
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": true
        }]);

        let bytes = serde_json::to_vec(&pack).unwrap();
        let tmp = TempDir::new().unwrap();
        let d = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("vocab_ruby.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(1_700_000_000_000),
        );
        let auth = AuthContext::new("multi-reading-learner");

        let deal = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_gu",
                "activity_override": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
        let deal_wire = serde_json::to_string(&deal).unwrap();
        assert!(
            !deal_wire.contains("answer_ruby")
                && !deal_wire.contains("placed_fragments_ruby")
                && !deal_wire.contains("answer_glosses")
                && !deal_wire.contains(canon_read),
            "pre-close leak for {vid}: {deal_wire}"
        );

        let gu = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s_gu"
            }),
        )
        .result
        .unwrap();
        assert_eq!(gu["accepted_answer"], display);
        assert_eq!(gu["answer_ruby"], expected_ruby);
        assert_eq!(gu["answer_glosses"][0]["surface"], display);
        assert_eq!(gu["answer_glosses"][0]["reading"], canon_read);

        rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_ok",
                "activity_override": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
        let done = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s_ok",
                "input": canon_read
            }),
        )
        .result
        .unwrap();
        assert_eq!(done["completed"], true);
        assert_eq!(done["accepted_answer"], display);
        assert_eq!(done["answer_ruby"], expected_ruby);
        assert_eq!(done["placed_fragments_ruby"], json!([expected_ruby]));
        assert_eq!(done["answer_glosses"][0]["surface"], display);
        assert_eq!(done["answer_glosses"][0]["reading"], canon_read);
    }

    // Legacy fallback: omitting `canonical_reading` with a single reading still emits ruby.
    let mut legacy_pack = base_pack.clone();
    legacy_pack["vocab_items"][0]["accepted_surfaces"] = json!(["水", "みず"]);
    legacy_pack["vocab_items"][0]["canonical_display"] = json!("水");
    legacy_pack["vocab_items"][0]["accepted_readings"] = json!(["みず"]);
    let bytes_legacy = serde_json::to_vec(&legacy_pack).unwrap();
    let tmp_legacy = TempDir::new().unwrap();
    let d_legacy = RpcDispatcher::new(
        RedbEventStore::open(tmp_legacy.path().join("legacy.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes_legacy).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let auth_legacy = AuthContext::new("legacy-learner");
    rpc(
        &d_legacy,
        &auth_legacy,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s_legacy",
            "activity_override": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    let gu_legacy = rpc(
        &d_legacy,
        &auth_legacy,
        2,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s_legacy"
        }),
    )
    .result
    .unwrap();
    assert_eq!(
        gu_legacy["answer_ruby"],
        json!([{ "text": "水", "reading": "みず" }])
    );

    // Pack validation rejects invalid, non-kana, unaccepted, or leaked `canonical_reading`.
    let mut bad_space = base_pack.clone();
    bad_space["vocab_items"][0]["canonical_reading"] = json!(" ぱぴ");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_space).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_non_kana = base_pack.clone();
    bad_non_kana["vocab_items"][0]["canonical_reading"] = json!("papi");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_non_kana).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_unmatched = base_pack.clone();
    bad_unmatched["vocab_items"][0]["canonical_reading"] = json!("かきく");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_unmatched).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    let mut bad_leak = base_pack;
    bad_leak["vocab_items"][0]["accepted_surfaces"] = json!(["立つ", "たつ"]);
    bad_leak["vocab_items"][0]["canonical_display"] = json!("立つ");
    bad_leak["vocab_items"][0]["canonical_reading"] = json!("たつ");
    bad_leak["vocab_items"][0]["accepted_readings"] = json!(["たち", "たつ"]);
    bad_leak["vocab_items"][0]["prompt_token"] = json!("Do not reveal たつ");
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_leak).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
}

#[test]
fn pack_loader_validates_self_teach_example_and_near_miss_hints_ruby() {
    let mut base = synthetic_pack_json();
    base["items"][0]["self_teach_example"] = json!({
        "example": "EX_SELF_TEACH",
        "target_surface": "た",
        "target_ruby": [{ "text": "た" }],
        "example_reading": "ex_self_reading",
        "example_en": "Example English"
    });
    base["items"][0]["lattice"]["slots"][0]["realizations"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "r_nm_ruby",
            "accepted_surfaces": ["ぱぴ"],
            "canonical_display": "ぱぴ",
            "is_contrast_near_miss": true,
            "contrast_failed_lps": ["lp:sym.a"],
            "contrast_code": "contrast_near_miss"
        }));
    base["items"][0]["near_miss_hints"] = json!({
        "slot_a_first": {
            "ぱぴ": "Use 食べる here."
        }
    });
    base["items"][0]["near_miss_hints_ruby"] = json!({
        "slot_a_first": {
            "ぱぴ": [
                { "text": "Use " },
                { "text": "食", "reading": "た" },
                { "text": "べる here." }
            ]
        }
    });
    assert!(parse_preview_pack_bytes(&serde_json::to_vec(&base).unwrap()).is_ok());

    // Orphan slot key.
    let mut bad_slot = base.clone();
    bad_slot["items"][0]["near_miss_hints_ruby"] = json!({
        "missing_slot": {
            "ぱぴ": [{ "text": "Use 食べる here." }]
        }
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_slot).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Orphan surface key.
    let mut bad_surf = base.clone();
    bad_surf["items"][0]["near_miss_hints_ruby"] = json!({
        "slot_a_first": {
            "missing_surf": [{ "text": "Use 食べる here." }]
        }
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_surf).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Mismatched concatenation vs near_miss_hints.
    let mut bad_concat = base.clone();
    bad_concat["items"][0]["near_miss_hints_ruby"] = json!({
        "slot_a_first": {
            "ぱぴ": [{ "text": "Different text." }]
        }
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_concat).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Kanji segment missing reading.
    let mut bad_kanji = base;
    bad_kanji["items"][0]["near_miss_hints_ruby"] = json!({
        "slot_a_first": {
            "ぱぴ": [{ "text": "Use 食べる here." }]
        }
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_kanji).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
}

#[test]
fn pack_loader_validates_off_target_notes_and_ruby() {
    let mut base = synthetic_pack_json();
    base["items"][0]["off_target_notes"] = json!({
        "part:ともだちが": "その時は違います。"
    });
    base["items"][0]["off_target_notes_ruby"] = json!({
        "part:ともだちが": [
            { "text": "その" },
            { "text": "時", "reading": "とき" },
            { "text": "は" },
            { "text": "違", "reading": "ちが" },
            { "text": "います。" }
        ]
    });
    assert!(parse_preview_pack_bytes(&serde_json::to_vec(&base).unwrap()).is_ok());

    // Orphan ruby key without matching note.
    let mut orphan_ruby = base.clone();
    orphan_ruby["items"][0]["off_target_notes_ruby"] = json!({
        "missing_key": [{ "text": "plain" }]
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&orphan_ruby).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Mismatched concatenation vs off_target_notes.
    let mut bad_concat = base.clone();
    bad_concat["items"][0]["off_target_notes_ruby"] = json!({
        "part:ともだちが": [{ "text": "Different text." }]
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_concat).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Kanji segment missing reading.
    let mut bad_kanji = base;
    bad_kanji["items"][0]["off_target_notes_ruby"] = json!({
        "part:ともだちが": [{ "text": "その時は違います。" }]
    });
    assert_eq!(
        parse_preview_pack_bytes(&serde_json::to_vec(&bad_kanji).unwrap()).unwrap_err(),
        PackLoadError::InvalidField
    );
}
