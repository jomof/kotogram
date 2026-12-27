#![forbid(unsafe_code)]

use std::fs;

use kg_rpc::{
    AuthContext, CoreSessionEngine, DealMode, ERR_INVALID_PARAMS, FixedClock, JSONRPC_VERSION,
    JsonRpcRequest, JsonRpcResponse, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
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
        assert!(resume_prac["active_prompt"].get("teaching").is_none());
        assert_eq!(
            resume_prac["active_prompt"]["placed_fragments"],
            json!(["ぱぴ"])
        );
        assert_eq!(resume_prac["active_prompt"]["collapsed_partial"], "ぱぴ___");
        assert_pre_close_clean(
            &resume_prac,
            &["EXP_A_SECRET", "EX_A_SECRET", "HINT_A1_SECRET", "ぽぱ"],
            "resume practice",
        );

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
