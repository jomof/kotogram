#![forbid(unsafe_code)]

use std::io::Write;
use std::process::{Command, Stdio};

use kg_contracts::{EditionRef, Seed};
use kg_core::{PromptCatalog, symbolic_smoke_catalog};
use kg_rpc::{
    AuthContext, CoreSessionEngine, ERR_INVALID_PARAMS, ERR_NO_ACTIVE_PROMPT, ERR_UNAUTHORIZED,
    FixedClock, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, METHOD_ADMIN_SRS_INSPECTOR,
    METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT, METHOD_PROFILE_SUMMARY,
    METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT, METHOD_SESSION_NEXT, METHOD_SESSION_RESUME,
    METHOD_SESSION_SET_MODE, RpcDispatcher, SessionEngine, SymbolicFixtureEngine,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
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
    "answer_key",
    "expected_token",
    "expected_tokens",
    "lattice_id",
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

fn assert_pre_close_clean(result: &Value, forbidden_substrings: &[&str], label: &str) {
    assert_no_forbidden_keys(result, label);
    let raw = serde_json::to_string(result).unwrap();
    for needle in forbidden_substrings {
        assert!(
            !raw.contains(needle),
            "forbidden pre-close substring '{needle}' leaked in {label}: {raw}"
        );
    }
    for marker in ["[___]", ":FILLED", "＿＿", "SLOTS=", "SLOT=", "kg_core_v1"] {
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

#[test]
fn symbolic_engine_zero_pre_close_leaks_and_give_up_unobserved_parity() {
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        SymbolicFixtureEngine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("sym-parity");

    let base_secrets = [
        "sym_prompt_001",
        "sym_prompt_002",
        "slot_a",
        "slot_b",
        "slot_c",
        "slot_d",
        "lp:sym_a",
        "lp:sym_b",
        "lp:sym_c",
        "lp:sym_d",
        "PAIR_AB",
        "PAIR_CD",
        "tok_c",
        "tok_d",
    ];

    // Turn 1: wrong input on slot_a (unaided_error), then give_up -> preserves unaided_error
    // on lp:sym_a and emits strictly unobserved on untouched lp:sym_b.
    let next1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&next1, &base_secrets, "sym next1");
    assert_pre_close_clean(&next1, &["tok_a", "tok_b"], "sym next1 tokens");
    assert_eq!(next1["prompt"]["turn_id"], "turn_1");
    assert_eq!(next1["prompt"]["cue_code"], "SYMBOLIC_CUE_001");

    let wrong = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "bad" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&wrong, &base_secrets, "sym wrong");
    assert_pre_close_clean(&wrong, &["tok_a", "tok_b"], "sym wrong tokens");

    let hint = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&hint, &base_secrets, "sym hint");
    assert_pre_close_clean(&hint, &["tok_a", "tok_b"], "sym hint tokens");

    let resume = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&resume, &base_secrets, "sym resume");
    assert_pre_close_clean(&resume, &["tok_a", "tok_b"], "sym resume tokens");

    let give1 = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(give1["given_up"], true);
    assert_eq!(give1["prompt_id"], "sym_prompt_001");
    assert_eq!(
        give1["recorded_evidence"],
        json!([{ "lp_id": "lp:sym_b", "kind": "unobserved" }])
    );

    // Turn 2: fill slot_d, then give_up -> preserves unaided_correct on lp:sym_d and emits
    // strictly unobserved on unfilled lp:sym_c.
    let next2 = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(&next2, &base_secrets, "sym next2");
    assert_eq!(next2["prompt"]["turn_id"], "turn_2");

    let fill_d = rpc(
        &d,
        &auth,
        7,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1", "input": "tok_d" }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(
        &fill_d,
        &[
            "sym_prompt_002",
            "slot_c",
            "slot_d",
            "lp:sym_c",
            "lp:sym_d",
            "tok_c",
        ],
        "sym fill_d",
    );
    assert_eq!(fill_d["placed_fragments"], json!(["tok_d"]));

    let give2 = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        give2["recorded_evidence"],
        json!([{ "lp_id": "lp:sym_c", "kind": "unobserved" }])
    );

    // Turn 3 wraps back to sym_prompt_001; immediate give_up untouched MUST record unobserved
    // for BOTH lp:sym_a and lp:sym_b (prior attempt 1's error must not suppress attempt 3's).
    let _next3 = rpc(
        &d,
        &auth,
        9,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 7, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let give3 = rpc(
        &d,
        &auth,
        10,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 8, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        give3["recorded_evidence"],
        json!([
            { "lp_id": "lp:sym_a", "kind": "unobserved" },
            { "lp_id": "lp:sym_b", "kind": "unobserved" },
        ])
    );

    let summary = rpc(&d, &auth, 11, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary["lp_evidence"]["lp:sym_a"]["unaided_error"], 1);
    assert_eq!(summary["lp_evidence"]["lp:sym_a"]["unobserved"], 1);
    assert_eq!(summary["lp_evidence"]["lp:sym_b"]["unaided_error"], 0);
    assert_eq!(summary["lp_evidence"]["lp:sym_b"]["unobserved"], 2);
    assert_eq!(summary["lp_evidence"]["lp:sym_c"]["unaided_error"], 0);
    assert_eq!(summary["lp_evidence"]["lp:sym_c"]["unobserved"], 1);
    assert_eq!(summary["lp_evidence"]["lp:sym_d"]["unaided_correct"], 1);
    assert_eq!(summary["lp_evidence"]["lp:sym_d"]["unobserved"], 0);
}

#[test]
fn feedback_submit_rejects_ambiguous_or_missing_reference_and_blocks_active_prompt_oracle() {
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        SymbolicFixtureEngine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("fb-oracle");

    let _ = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();

    // Missing both, specifying both, blank turn_id, and unknown turn_id all fail with -32602.
    for (idx, bad) in [
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "kind": "ux_note" }),
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "turn_id": "turn_1", "prompt_id": "sym_prompt_001", "kind": "ux_note" }),
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "turn_id": "   ", "kind": "ux_note" }),
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "turn_id": "turn_999", "kind": "ux_note" }),
    ]
    .into_iter()
    .enumerate()
    {
        let err = rpc(&d, &auth, 10 + idx as u64, METHOD_FEEDBACK_SUBMIT, bad)
            .error
            .unwrap();
        assert_eq!(err.code, ERR_INVALID_PARAMS);
    }

    // Probing the active prompt_id vs a bogus prompt_id produces zero differential evidence.
    let probe_real = rpc(
        &d,
        &auth,
        20,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "prompt_id": "sym_prompt_001",
            "kind": "unseen_alt_challenge"
        }),
    )
    .result
    .unwrap();
    assert!(probe_real.get("prompt_id").is_none());
    let summary_after_probe = rpc(&d, &auth, 21, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert!(
        summary_after_probe["lp_evidence"]
            .as_object()
            .unwrap()
            .is_empty()
    );

    // Legitimate feedback via opaque turn_id works without leaking prompt_id.
    let via_turn = rpc(
        &d,
        &auth,
        22,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "turn_id": "turn_1",
            "kind": "unseen_alt_challenge"
        }),
    )
    .result
    .unwrap();
    assert_pre_close_clean(
        &via_turn,
        &["sym_prompt_001", "lp:sym_a", "slot_a"],
        "sym fb turn",
    );
    assert_eq!(via_turn["turn_id"], "turn_1");
    let summary_after_turn = rpc(&d, &auth, 23, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(
        summary_after_turn["lp_evidence"]["lp:sym_a"]["abstain_unseen_alt"],
        1
    );
}

#[test]
fn core_engine_full_redb_cycle_with_restart_zero_leaks_and_give_up_parity() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("core_session.redb");
    let auth = AuthContext::new("core-learner");
    let t0 = 1_700_000_000_000i64;

    let core_secrets_all = [
        "sym.prompt.n5.copula_01",
        "sym.prompt.n5.conj_pair_01",
        "sym.prompt.n4.role_contrast_01",
        "sym.prompt.n1.discont_clause_01",
        "sym.lp.n5.copula_01",
        "sym.lp.n5.topic_01",
        "sym.lp.n5.time_01",
        "sym.lp.n5.polite_past_01",
        "sym.lp.n5.plain_past_01",
        "sym.lp.n5.godan_mu_01",
        "sym.lp.n5.noun_01",
        "sym.lp.n5.obj_marker_01",
        "HINT:SLOT=",
        "HINT:STRUCTURE:",
    ];

    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::symbolic_smoke(),
            FixedClock::new(t0),
        );

        // Turn 1 (seed=0 -> sym.prompt.n5.copula_01): next -> lone fragment -> out-of-order fill.
        let next1 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_pre_close_clean(&next1, &core_secrets_all, "core next1");
        assert_pre_close_clean(
            &next1,
            &[
                "sym_topic_a",
                "SYM_TOPIC_A",
                "sym_copula_polite",
                "SYM_COPULA_POLITE",
            ],
            "core next1 tokens",
        );
        assert_eq!(next1["prompt"]["turn_id"], "turn_1");
        assert_eq!(next1["prompt"]["cue_code"], "[SYM:N5:001]");
        assert_eq!(next1["prompt"]["more_needed"], true);
        assert_eq!(next1["prompt"]["collapsed_partial"], "___");
        assert_eq!(next1["prompt"]["placed_fragments"], json!([]));

        // Lone fragment is rejected without tainting open slots.
        let frag = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "sym_frag_bare" }),
        )
        .result
        .unwrap();
        assert_eq!(frag["accepted"], false);
        assert_eq!(frag["feedback_code"], "REJECT_LONE_FRAGMENT");
        assert_pre_close_clean(&frag, &core_secrets_all, "core frag");

        // Apply second slot out-of-order (`sym_copula_polite`).
        let apply1 = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "sym_copula_polite" }),
        )
        .result
        .unwrap();
        assert_eq!(apply1["accepted"], true);
        assert_eq!(apply1["more_needed"], true);
        assert_eq!(apply1["placed_fragments"], json!(["SYM_COPULA_POLITE"]));
        assert_eq!(apply1["collapsed_partial"], "___SYM_COPULA_POLITE");
        assert_pre_close_clean(&apply1, &core_secrets_all, "core apply1");
        assert_pre_close_clean(
            &apply1,
            &["sym_topic_a", "SYM_TOPIC_A"],
            "core apply1 unfilled",
        );

        // Duplicate entry of already-filled slot is a no-op with zero extra evidence.
        let dup = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1", "input": "sym_copula_polite" }),
        )
        .result
        .unwrap();
        assert_eq!(dup["accepted"], false);
        assert_eq!(dup["duplicate_noop"], true);
        assert_eq!(dup["feedback_code"], "NOOP_ALREADY_FILLED");
        assert_pre_close_clean(&dup, &core_secrets_all, "core dup");

        // Request hint (marks remaining open `topic` slot assisted, reveals zero slot/LP info).
        let hint1 = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(hint1["hint_level"], 1);
        assert_eq!(hint1["hint_applied"], true);
        assert_eq!(hint1["cue_code"], "HINT_LEVEL_1");
        assert_pre_close_clean(&hint1, &core_secrets_all, "core hint1");
        assert_pre_close_clean(
            &hint1,
            &["topic", "copula", "sym_topic_a", "SYM_TOPIC_A"],
            "core hint1 slot",
        );
    }

    // Reopen from disk AND wipe derived tables to prove pure log-replay survival!
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        store.rebuild_derived_tables_from_logs().unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::symbolic_smoke(),
            FixedClock::new(t0 + 5_000),
        );

        let resume = rpc(
            &d,
            &auth,
            6,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resume["session_rev"], 5);
        assert_eq!(resume["active_prompt"]["turn_id"], "turn_1");
        assert_eq!(
            resume["active_prompt"]["placed_fragments"],
            json!(["SYM_COPULA_POLITE"])
        );
        assert_eq!(
            resume["active_prompt"]["collapsed_partial"],
            "___SYM_COPULA_POLITE"
        );
        assert_eq!(resume["active_prompt"]["hints_used"], 1);
        assert_eq!(resume["active_prompt"]["locked_register"], "polite");
        assert_pre_close_clean(&resume, &core_secrets_all, "core resume");
        assert_pre_close_clean(
            &resume,
            &["sym_topic_a", "SYM_TOPIC_A"],
            "core resume unfilled",
        );

        // Incomplete submit (empty input) stays pre-close with zero leak.
        let inc = rpc(
            &d,
            &auth,
            7,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1", "input": "" }),
        )
        .result
        .unwrap();
        assert_eq!(inc["completed"], false);
        assert_eq!(inc["more_needed"], true);
        assert_pre_close_clean(&inc, &core_secrets_all, "core incomplete submit");

        // Exhaust hints: second hint on the 1 remaining (already hinted) slot returns NO_MORE_HINTS.
        let hint2 = rpc(
            &d,
            &auth,
            8,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(hint2["hint_applied"], false);
        assert_eq!(hint2["cue_code"], "NO_MORE_HINTS");
        assert_pre_close_clean(&hint2, &core_secrets_all, "core hint2");

        // Complete Turn 1 via attempt.submit with remaining token `sym_topic_a`.
        // Because hint1 marked `topic` hinted BEFORE restart, `topic_01` MUST be `assisted_or_hint`
        // while `copula_01` (filled before hint, after lone fragment) stays `unaided_correct`!
        let done = rpc(
            &d,
            &auth,
            9,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 7, "session_id": "s1", "input": "sym_topic_a" }),
        )
        .result
        .unwrap();
        assert_eq!(done["completed"], true);
        assert_eq!(done["prompt_id"], "sym.prompt.n5.copula_01");
        assert_eq!(done["completed_sentence"], "SYM_TOPIC_A SYM_COPULA_POLITE");
        assert_eq!(
            done["closure_evidence"],
            json!([
                { "lp_id": "sym.lp.n5.copula_01", "kind": "unaided_correct" },
                { "lp_id": "sym.lp.n5.topic_01", "kind": "assisted_or_hint" },
            ])
        );

        // Turn 2 (sym.prompt.n5.conj_pair_01): fill time, trigger register mismatch (plain_past),
        // then give_up -> preserves unaided_correct on time_01 and unaided_error on polite_past_01,
        // emits unobserved for untouched godan_mu_01, noun_01, obj_marker_01!
        let next2 = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 8, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(next2["prompt"]["turn_id"], "turn_2");
        assert_eq!(next2["prompt"]["cue_code"], "[SYM:N5:002]");
        assert_eq!(next2["prompt"]["required_register"], "polite");
        assert_pre_close_clean(&next2, &core_secrets_all, "core next2");

        let fill_time = rpc(
            &d,
            &auth,
            11,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 9, "session_id": "s1", "input": "sym_time_past" }),
        )
        .result
        .unwrap();
        assert_eq!(fill_time["accepted"], true);
        assert_pre_close_clean(&fill_time, &core_secrets_all, "core fill_time");

        let mismatch = rpc(
            &d,
            &auth,
            12,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 10, "session_id": "s1", "input": "sym_pred_plain_past" }),
        )
        .result
        .unwrap();
        assert_eq!(mismatch["accepted"], false);
        assert_eq!(mismatch["feedback_code"], "REJECT_REGISTER_MISMATCH");
        assert_pre_close_clean(&mismatch, &core_secrets_all, "core mismatch");

        let give2 = rpc(
            &d,
            &auth,
            13,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 11, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(give2["given_up"], true);
        assert_eq!(give2["prompt_id"], "sym.prompt.n5.conj_pair_01");
        assert_eq!(
            give2["recorded_evidence"],
            json!([
                { "lp_id": "sym.lp.n5.godan_mu_01", "kind": "unobserved" },
                { "lp_id": "sym.lp.n5.noun_01", "kind": "unobserved" },
                { "lp_id": "sym.lp.n5.obj_marker_01", "kind": "unobserved" },
            ])
        );

        let resume_after = rpc(
            &d,
            &auth,
            14,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(resume_after["active_prompt"], Value::Null);
        assert_eq!(resume_after["prompts_completed"], 1);
        assert_eq!(resume_after["given_up_count"], 1);

        // Verify FSRS-7 scheduler only tracks the 3 unaided LPs (copula_01, time_01, polite_past_01),
        // NOT `assisted_or_hint` (topic_01) or `unobserved` (godan_mu_01, noun_01, obj_marker_01)!
        let summary = rpc(&d, &auth, 15, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(summary["scheduler"]["arm"], "fsrs7");
        assert_eq!(summary["scheduler"]["tracked_lp_count"], 3);
        assert_eq!(
            summary["lp_evidence"]["sym.lp.n5.polite_past_01"]["unaided_error"],
            1
        );
        assert_eq!(
            summary["lp_evidence"]["sym.lp.n5.godan_mu_01"]["unobserved"],
            1
        );
        assert_eq!(
            summary["lp_evidence"]["sym.lp.n5.godan_mu_01"]["unaided_error"],
            0
        );
    }
}

#[test]
fn core_engine_scheduler_reschedules_lapsed_lp_and_handles_multi_slot_and_abstain() {
    let clock = FixedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::with_seed(1), // starts on sym.prompt.n5.conj_pair_01
        clock,
    );
    let auth = AuthContext::new("sched-learner");

    // Turn 1: trigger UnaidedError on sym.lp.n5.polite_past_01, then give up.
    let next1 = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(next1["prompt"]["cue_code"], "[SYM:N5:002]");

    let _ = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "sym_pred_plain_past" }),
    )
    .result
    .unwrap();
    let _ = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();

    // Immediately (0s elapsed, inside 120s cooldown): scheduler introduces a NEW prompt instead.
    let next2 = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(next2["prompt"]["cue_code"], "[SYM:N4:003]");

    // Challenge Turn 2 via opaque turn_id -> closes active turn with AbstainUnseenAlt.
    let fb = rpc(
        &d,
        &auth,
        5,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1",
            "turn_id": "turn_2",
            "kind": "unseen_alt_challenge",
            "note": "alt"
        }),
    )
    .result
    .unwrap();
    assert_eq!(fb["abstained"], true);
    assert_eq!(fb["neutral_abstain_recorded"], true);

    let after_abstain = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(after_abstain["active_prompt"], Value::Null);
    let apply_closed = rpc(
        &d,
        &auth,
        7,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1", "input": "x" }),
    );
    assert_eq!(apply_closed.error.unwrap().code, ERR_NO_ACTIVE_PROMPT);

    // Advance virtual clock by 1 day using a new dispatcher on the same store to trigger DueReview.
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("due.redb");
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let d1 = RpcDispatcher::new(
            store,
            CoreSessionEngine::with_seed(1),
            FixedClock::new(10_000),
        );
        let _ = rpc(
            &d1,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let _ = rpc(&d1, &auth, 2, METHOD_ATTEMPT_APPLY, json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "sym_pred_plain_past" })).result.unwrap();
        let _ = rpc(
            &d1,
            &auth,
            3,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
        )
        .result
        .unwrap();
    }
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        // +1 day >> 120s cooldown and initial FSRS-7 `Again` interval.
        let d2 = RpcDispatcher::new(
            store,
            CoreSessionEngine::with_seed(1),
            FixedClock::new(10_000 + 86_400_000),
        );
        let summary = rpc(&d2, &auth, 4, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(summary["scheduler"]["due_lp_count"], 1);
        let due_next = rpc(
            &d2,
            &auth,
            5,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(due_next["prompt"]["cue_code"], "[SYM:N5:002]");

        // Complete all 3 slots in a single multi-slot attempt.submit!
        let done = rpc(
            &d2,
            &auth,
            6,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 4,
                "session_id": "s1",
                "input": "sym_time_past sym_obj_bound sym_pred_polite_past"
            }),
        )
        .result
        .unwrap();
        assert_eq!(done["completed"], true);
        assert_eq!(done["prompt_id"], "sym.prompt.n5.conj_pair_01");
    }
}

#[test]
fn core_engine_branch_lock_across_restart_discontinuous_lp_and_empty_catalog() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("branch.redb");
    let auth = AuthContext::new("branch-learner");

    // Seed 2 -> sym.prompt.n4.role_contrast_01 (unconstrained register locks on first fill).
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::with_seed(2),
            FixedClock::new(1_000),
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
        assert_eq!(next["prompt"]["cue_code"], "[SYM:N4:003]");
        let lock = rpc(&d, &auth, 2, METHOD_ATTEMPT_APPLY, json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "sym_passive_plain" })).result.unwrap();
        assert_eq!(lock["accepted"], true);
        assert_eq!(lock["locked_register"], "casual");
    }
    // Reopen: polite ender must be rejected as REJECT_BRANCH_CONFLICT, plain ender accepted.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::with_seed(2),
            FixedClock::new(2_000),
        );
        let conflict = rpc(&d, &auth, 3, METHOD_ATTEMPT_APPLY, json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "sym_end_polite" })).result.unwrap();
        assert_eq!(conflict["accepted"], false);
        assert_eq!(conflict["feedback_code"], "REJECT_BRANCH_CONFLICT");
        assert_pre_close_clean(
            &conflict,
            &[
                "ender",
                "pred",
                "sym.prompt.n4.role_contrast_01",
                "sym.lp.n4",
            ],
            "branch conflict",
        );

        let ok = rpc(&d, &auth, 4, METHOD_ATTEMPT_SUBMIT, json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1", "input": "sym_agent_phrase sym_end_plain" })).result.unwrap();
        assert_eq!(ok["completed"], true);

        // Next prompt is sym.prompt.n1.discont_clause_01 (mid + tail share discontinuous LP).
        let n1 = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n1["prompt"]["cue_code"], "[SYM:N1:004]");
        let mid_apply = rpc(&d, &auth, 6, METHOD_ATTEMPT_APPLY, json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1", "input": "sym_span_mid" })).result.unwrap();
        assert_eq!(mid_apply["collapsed_partial"], "___SYM_SPAN_MID___");
        // Only half of the discontinuous span filled -> LP must NOT yet be credited!
        let mid_summary = rpc(&d, &auth, 7, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert!(
            mid_summary["lp_evidence"]
                .get("sym.lp.n1.discont_clause_01")
                .is_none()
        );

        let n1_done = rpc(&d, &auth, 8, METHOD_ATTEMPT_SUBMIT, json!({ "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1", "input": "sym_clause_head sym_span_tail" })).result.unwrap();
        assert_eq!(n1_done["completed"], true);
        // D9: split multi-turn completion after seeing `___SYM_SPAN_MID___` gets iterative partial credit!
        assert_eq!(n1_done["one_shot_complete"], false);
        assert_eq!(n1_done["iterative_partial_credit"], true);
        assert_eq!(n1_done["credit_tier"], "iterative_partial");
        assert_eq!(n1_done["credit_bps"], 7_000);
        assert_eq!(n1_done["score_delta"], 21);
        let done_summary = rpc(&d, &auth, 9, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        // D44: clean iterative partial emits `unaided_correct` (graded as Hard(2) in FSRS,
        // without one-shot Durable credit) rather than Turn-2+ `assisted_or_hint` damping.
        assert_eq!(
            done_summary["lp_evidence"]["sym.lp.n1.discont_clause_01"]["unaided_correct"],
            1
        );
        assert_eq!(
            done_summary["lp_evidence"]["sym.lp.n1.discont_clause_01"]
                .get("assisted_or_hint")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            0
        );

        // One-shot full sentence on a fresh N1 session earns full credit (10_000 bps + unaided_correct)!
        let d_oneshot = RpcDispatcher::new(
            RedbEventStore::in_memory().unwrap(),
            CoreSessionEngine::with_seed(3), // starts directly on sym.prompt.n1.discont_clause_01
            FixedClock::new(3_000),
        );
        let n1_os = rpc(
            &d_oneshot,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "os1" }),
        )
        .result
        .unwrap();
        assert_eq!(n1_os["prompt"]["collapsed_partial"], "___");
        let os_done = rpc(
            &d_oneshot,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "os1", "input": "sym_clause_head sym_span_mid sym_span_tail" }),
        )
        .result
        .unwrap();
        assert_eq!(os_done["completed"], true);
        assert_eq!(os_done["one_shot_complete"], true);
        assert_eq!(os_done["iterative_partial_credit"], false);
        assert_eq!(os_done["credit_tier"], "full_one_shot");
        assert_eq!(os_done["credit_bps"], 10_000);
        assert_eq!(os_done["score_delta"], 30);
        let os_summary = rpc(&d_oneshot, &auth, 3, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(
            os_summary["lp_evidence"]["sym.lp.n1.discont_clause_01"]["unaided_correct"],
            1
        );
    }

    // Verify attempt.apply filling the final slot stays strictly pre-close until attempt.submit,
    // and caller-supplied prompt_id cannot probe or close an active CoreSessionEngine turn.
    let d_final = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::symbolic_smoke(),
        FixedClock::new(5_000),
    );
    let _ = rpc(
        &d_final,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let _ = rpc(
        &d_final,
        &auth,
        2,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "sym_topic_a" }),
    )
    .result
    .unwrap();
    let probe = rpc(
        &d_final,
        &auth,
        3,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "prompt_id": "sym.prompt.n5.copula_01",
            "kind": "unseen_alt_challenge"
        }),
    )
    .result
    .unwrap();
    assert_eq!(probe["abstained"], false);
    assert!(probe.get("prompt_id").is_none());

    let last_apply = rpc(
        &d_final,
        &auth,
        4,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1", "input": "sym_copula_polite" }),
    )
    .result
    .unwrap();
    assert_eq!(last_apply["accepted"], true);
    assert_eq!(last_apply["ready_to_submit"], true);
    assert_eq!(last_apply["more_needed"], false);
    assert_eq!(last_apply["status"], "ready_to_submit");
    assert_pre_close_clean(
        &last_apply,
        &[
            "sym.prompt.n5.copula_01",
            "sym.lp.n5.copula_01",
            "sym.lp.n5.topic_01",
        ],
        "core last apply pre-close",
    );

    let close_empty = rpc(
        &d_final,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(close_empty["completed"], true);
    assert_eq!(close_empty["prompt_id"], "sym.prompt.n5.copula_01");
    assert_eq!(close_empty["closure_evidence"].as_array().unwrap().len(), 2);

    // Empty catalog emits no_approved_content with a corpus ticket via kg-core::CoreEngine.
    let empty_engine =
        CoreSessionEngine::new(PromptCatalog::empty(), EditionRef::unratified(), Seed(0)).unwrap();
    let d_empty = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        empty_engine,
        FixedClock::new(1_000),
    );
    let empty_res = rpc(
        &d_empty,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(empty_res["status"], "no_approved_content");
    assert_eq!(empty_res["prompt"], Value::Null);
    assert_eq!(empty_res["pending_tickets"], 1);
    assert!(
        empty_res["corpus_ticket_id"]
            .as_str()
            .unwrap()
            .starts_with("tkt_")
    );
}

#[test]
fn stdio_binary_core_engine_persists_with_zero_stderr_and_zero_pre_close_leaks() {
    let bin = env!("CARGO_BIN_EXE_kg-rpc-stdio");
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("core_stdio.redb");

    let mut child = Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "--profile",
            "core-bin",
            "--engine",
            "core",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for req in [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.apply",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1", "input": "sym_topic_a" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "sym_copula_polite" }
            }),
        ] {
            writeln!(stdin, "{req}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_pre_close_clean(
        &lines[0]["result"],
        &[
            "sym.prompt.n5.copula_01",
            "sym.lp.n5.copula_01",
            "sym_topic_a",
            "sym_copula_polite",
        ],
        "bin next",
    );
    assert_pre_close_clean(
        &lines[1]["result"],
        &[
            "sym.prompt.n5.copula_01",
            "sym.lp.n5.copula_01",
            "sym_copula_polite",
        ],
        "bin apply",
    );
    assert_eq!(lines[2]["result"]["completed"], true);

    // GAP-08: invalid --db inside a git repo must not leak filesystem path on stderr.
    let fake_repo = tmp.path().join("secret-repo-name");
    std::fs::create_dir_all(fake_repo.join(".git")).unwrap();
    let bad_out = Command::new(bin)
        .args(["--db", fake_repo.join("learner.redb").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    let stderr_str = String::from_utf8_lossy(&bad_out.stderr);
    assert!(!stderr_str.contains("secret-repo-name"));
}

#[test]
fn running_score_accumulates_sentence_and_vocab_idempotently_and_resets_cleanly() {
    let store = RedbEventStore::in_memory().unwrap();
    let d = RpcDispatcher::new(
        store,
        CoreSessionEngine::with_seed(3), // starts on sym.prompt.n1.discont_clause_01 (30 pts one-shot)
        FixedClock::new(1_700_000_000_000),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("score-user");

    let s0 = rpc(&d, &auth, 1, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(s0["score"], 0);
    assert_eq!(s0["pacing"]["next_due_at_ms"], Value::Null);
    assert_eq!(s0["pacing"]["next_due_in_ms"], Value::Null);

    // Sentence one-shot completion -> +30 score.
    let n1 = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(n1["score"], 0);

    let sub_req = Uuid::new_v4();
    let sub_params = json!({
        "request_id": sub_req,
        "session_rev": 1,
        "session_id": "s1",
        "input": "sym_clause_head sym_span_mid sym_span_tail"
    });
    let sub1 = rpc(&d, &auth, 3, METHOD_ATTEMPT_SUBMIT, sub_params.clone())
        .result
        .unwrap();
    assert_eq!(sub1["completed"], true);
    assert_eq!(sub1["score_delta"], 30);
    assert_eq!(sub1["score"], 30);

    // Idempotent retry must NOT double-add score.
    let sub1_retry = rpc(&d, &auth, 4, METHOD_ATTEMPT_SUBMIT, sub_params)
        .result
        .unwrap();
    assert_eq!(sub1_retry["idempotent_replay"], true);
    assert_eq!(sub1_retry["score"], 30);

    // Switch to vocab_standalone -> unaided vocab (+10), assisted vocab (+5), give_up (+0).
    let mode_res = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "activity_mode": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    assert_eq!(mode_res["session_rev"], 3);

    let vn1 = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(vn1["score"], 30);
    let vocab_ans1 = match vn1["prompt"]["cue_code"].as_str().unwrap() {
        "[SYM:VOCAB:N5:001]" => "sym_word_a",
        "[SYM:VOCAB:N5:002]" => "sym_reading_b",
        "[SYM:VOCAB:N4:003]" => "sym_word_c",
        other => panic!("unexpected vocab cue {other}"),
    };
    let vsub1 = rpc(
        &d,
        &auth,
        7,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1",
            "input": vocab_ans1
        }),
    )
    .result
    .unwrap();
    assert_eq!(vsub1["completed"], true);
    assert_eq!(vsub1["score_delta"], 10);
    assert_eq!(vsub1["score"], 40);

    // Second vocab turn with hint -> assisted (+5).
    let vn2 = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let vocab_ans2 = match vn2["prompt"]["cue_code"].as_str().unwrap() {
        "[SYM:VOCAB:N5:001]" => "sym_word_a",
        "[SYM:VOCAB:N5:002]" => "sym_reading_b",
        "[SYM:VOCAB:N4:003]" => "sym_word_c",
        other => panic!("unexpected vocab cue {other}"),
    };
    let _ = rpc(
        &d,
        &auth,
        9,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let vsub2 = rpc(
        &d,
        &auth,
        10,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 7,
            "session_id": "s1",
            "input": vocab_ans2
        }),
    )
    .result
    .unwrap();
    assert_eq!(vsub2["completed"], true);
    assert_eq!(vsub2["score_delta"], 5);
    assert_eq!(vsub2["score"], 45);

    // Give up on a third vocab turn -> score_delta 0, running score remains 45.
    let vn3 = rpc(
        &d,
        &auth,
        11,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 8, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(vn3["score"], 45);

    // Inspect admin.srs_inspector while active!
    let insp = rpc(
        &d,
        &auth,
        12,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["selection"]["activity_channel"], "vocab_standalone");
    assert!(insp["selection"]["active_prompt_id"].is_string());
    assert!(insp["selection"]["active_lp_id"].is_string());
    assert!(insp["daily_budget"]["new_cap"].as_u64().unwrap() >= 5);
    assert_eq!(insp["counts"]["tracked_production"], 2);
    assert_eq!(insp["counts"]["tracked_vocab"], 1);
    let recent = insp["recent_deals"].as_array().unwrap();
    assert_eq!(recent.len(), 4);
    assert_eq!(recent[0]["outcome"], "in_progress");
    assert_eq!(recent[1]["outcome"], "completed");
    assert_eq!(recent[1]["score_delta"], 5);
    assert_eq!(recent[2]["score_delta"], 10);
    assert_eq!(recent[3]["score_delta"], 30);

    let gu = rpc(
        &d,
        &auth,
        13,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 9, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(gu["score_delta"], 0);
    assert_eq!(gu["score"], 45);

    let resumed = rpc(
        &d,
        &auth,
        14,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resumed["score"], 45);

    let sum = rpc(&d, &auth, 15, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum["score"], 45);

    // ProfileReset clears running score back to 0.
    let reset_rev = d.store().session_rev(&auth.profile_id, "s1").unwrap();
    d.store()
        .commit_command(CommitInput {
            profile_id: auth.profile_id.clone(),
            session_id: "s1".to_owned(),
            request_id: Uuid::new_v4(),
            method: "profile.reset".to_owned(),
            request_hash: "test_reset".to_owned(),
            expected_session_rev: reset_rev,
            server_timestamp_ms: 1_700_000_001_000,
            content_edition: "unratified".to_owned(),
            events: vec![LearnerEventPayload::ProfileReset {
                reason: "test_reset".to_owned(),
            }],
            response_json: json!({ "reset": true }),
        })
        .unwrap();
    let sum_after_reset = rpc(&d, &auth, 16, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum_after_reset["score"], 0);
}

#[test]
fn core_engine_admin_inspector_rejects_when_disabled() {
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::symbolic_smoke(),
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("no-admin");
    let err = rpc(&d, &auth, 1, METHOD_ADMIN_SRS_INSPECTOR, json!({}))
        .error
        .expect("admin.srs_inspector must be rejected when disabled");
    assert_eq!(err.code, ERR_UNAUTHORIZED);
}

#[test]
fn core_engine_non_pack_cooldown_refresh_honors_srs_update_eligible_and_attempt_apply() {
    let single_catalog = PromptCatalog {
        prompts: vec![symbolic_smoke_catalog().prompts[0].clone()],
    };
    let make_engine = || {
        CoreSessionEngine::new(single_catalog.clone(), EditionRef::unratified(), Seed(0)).unwrap()
    };
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("non_pack_cooldown.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("non-pack-user");

    let mut rev = 0u64;
    let mut rpc_id = 1u64;

    // Initial IntroduceNew turn: fill via AttemptApply + AttemptSubmit -> enters FSRS-7 with reviews = 1.
    let baseline_fsrs = {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            make_engine(),
            FixedClock::new(t0),
        )
        .with_admin_inspector(true);

        let n1 = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        rev = n1["session_rev"].as_u64().unwrap();

        let insp1 = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(insp1["selection"]["reason"], "IntroduceNew");
        assert_eq!(insp1["selection"]["srs_update_eligible"], true);
        assert_eq!(insp1["selection"]["stop_cue"], false);

        let s1 = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "sym_topic_a sym_copula_polite" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(s1["completed"], true);
        assert_eq!(
            s1["closure_evidence"],
            json!([
                { "lp_id": "sym.lp.n5.copula_01", "kind": "unaided_correct" },
                { "lp_id": "sym.lp.n5.topic_01", "kind": "unaided_correct" },
            ])
        );
        rev = s1["session_rev"].as_u64().unwrap();

        // Deal CooldownRefresh at +30s -> inspect baseline FSRS-7 before closing.
        let d_cd = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            make_engine(),
            FixedClock::new(t0 + 30_000),
        )
        .with_admin_inspector(true);
        let n2 = rpc(
            &d_cd,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(n2["pacing"]["early_consolidation"], true);
        rev = n2["session_rev"].as_u64().unwrap();

        let insp2 = rpc(
            &d_cd,
            &auth,
            rpc_id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        rpc_id += 1;
        assert_eq!(insp2["selection"]["reason"], "EarlyConsolidation");
        assert_eq!(
            insp2["selection"]["early_consolidation_reason"],
            "cooldown_refresh"
        );
        assert_eq!(insp2["selection"]["srs_update_eligible"], false);
        assert_eq!(insp2["selection"]["stop_cue"], true);
        let base = insp2["active_lp_fsrs"].clone();

        // Apply first slot via AttemptApply, restart engine, then finish via AttemptSubmit.
        let cd_apply = rpc(
            &d_cd,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_APPLY,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "sym_topic_a" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        rev = cd_apply["session_rev"].as_u64().unwrap();

        let d_cd_restarted = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            make_engine(),
            FixedClock::new(t0 + 30_000),
        )
        .with_admin_inspector(true);
        let cd_submit = rpc(
            &d_cd_restarted,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "sym_copula_polite" }),
        )
        .result
        .unwrap();
        rpc_id += 1;
        assert_eq!(cd_submit["completed"], true);
        assert_eq!(
            cd_submit["closure_evidence"],
            json!([
                { "lp_id": "sym.lp.n5.copula_01", "kind": "exposed_only" },
                { "lp_id": "sym.lp.n5.topic_01", "kind": "exposed_only" },
            ])
        );
        rev = cd_submit["session_rev"].as_u64().unwrap();
        base
    };

    // Deal one more turn at +45s and verify zero FSRS-7 drift!
    let d_check = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        make_engine(),
        FixedClock::new(t0 + 45_000),
    )
    .with_admin_inspector(true);
    let n3 = rpc(
        &d_check,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rpc_id += 1;
    assert_eq!(n3["pacing"]["early_consolidation"], true);

    let insp3 = rpc(
        &d_check,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        insp3["active_lp_fsrs"]["stability"],
        baseline_fsrs["stability"]
    );
    assert_eq!(
        insp3["active_lp_fsrs"]["difficulty"],
        baseline_fsrs["difficulty"]
    );
    assert_eq!(insp3["active_lp_fsrs"]["reviews"], 1);
    assert_eq!(
        insp3["active_lp_fsrs"]["next_due_at_ms"],
        baseline_fsrs["next_due_at_ms"]
    );
}
