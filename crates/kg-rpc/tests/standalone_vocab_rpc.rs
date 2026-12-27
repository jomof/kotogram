use kg_contracts::{
    EditionRef, FEEDBACK_VOCAB_ASSISTED_COMPLETE, FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS,
    FEEDBACK_VOCAB_MODE_ACTIVE, FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS, FEEDBACK_VOCAB_RECALL_CORRECT,
    Seed,
};
use kg_core::{PromptCatalog, symbolic_smoke_catalog, symbolic_vocab_catalog};
use kg_rpc::{
    AuthContext, CoreSessionEngine, ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_SESSION_REV_CONFLICT,
    FixedClock, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, METHOD_ATTEMPT_APPLY,
    METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT, METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP,
    METHOD_SESSION_HINT, METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    RpcDispatcher, SessionEngine, SymbolicFixtureEngine,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use uuid::Uuid;

fn call<E: SessionEngine>(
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

fn assert_no_secrets(val: &Value) {
    let raw = serde_json::to_string(val).unwrap();
    for secret in [
        "sym_word_a",
        "sym_word_a_alt",
        "sym_word_a_conf",
        "SYM_WORD_A",
        "sym_reading_a",
        "sym.vocab.n5.lex_01",
        "sym.lp.v.n5.lex_01",
        "sym_ortho_b",
        "sym_reading_b",
        "SYM_READING_B",
        "sym_word_c",
        "sym_word_c_sib",
    ] {
        assert!(!raw.contains(secret), "LEAK: {secret:?} in {raw}");
    }
}

fn exercise_vocab_engine<E: SessionEngine>(engine: E, check_scheduler: bool) {
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("vocab-learner");

    // session.set_mode with idempotency + conflict + payload mismatch.
    let mode_req = Uuid::new_v4();
    let r_mode = call(
        &d,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": mode_req,
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "vocab_standalone"
        }),
    );
    let mode_res = r_mode.result.unwrap();
    assert_eq!(mode_res["session_rev"], 1);
    assert_eq!(mode_res["activity_mode"], "vocab_standalone");
    assert_eq!(mode_res["feedback_code"], FEEDBACK_VOCAB_MODE_ACTIVE);
    assert_eq!(mode_res["idempotent_replay"], false);

    let r_replay = call(
        &d,
        &auth,
        2,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": mode_req,
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "vocab_standalone"
        }),
    );
    assert_eq!(r_replay.result.unwrap()["idempotent_replay"], true);

    let r_tamper = call(
        &d,
        &auth,
        3,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": mode_req,
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "mixed_interleaved"
        }),
    );
    assert_eq!(
        r_tamper.error.unwrap().code,
        ERR_IDEMPOTENCY_PAYLOAD_MISMATCH
    );

    let r_stale = call(
        &d,
        &auth,
        4,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "mixed_interleaved"
        }),
    );
    assert_eq!(r_stale.error.unwrap().code, ERR_SESSION_REV_CONFLICT);

    // Deal item 0 (MeaningToSurface) -> zero leak, collapsed_partial == "___".
    let r_next = call(
        &d,
        &auth,
        5,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_next["activity_mode"], "vocab_standalone");
    assert_eq!(r_next["activity_channel"], "vocab_standalone");
    assert_eq!(r_next["prompt"]["collapsed_partial"], "___");
    assert_eq!(r_next["prompt"]["vocab_quiz_kind"], "meaning_to_surface");
    assert_no_secrets(&r_next);

    // Confusable near-miss rejection via attempt.apply.
    let r_conf = call(
        &d,
        &auth,
        6,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "input": "sym_word_a_conf"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_conf["accepted"], false);
    assert_eq!(r_conf["completed"], false);
    assert_eq!(r_conf["confusable_near_miss"], true);
    assert_eq!(r_conf["feedback_code"], FEEDBACK_VOCAB_CONFUSABLE_NEAR_MISS);
    assert_no_secrets(&r_conf);

    // Retry with valid answer -> assisted completion (not unaided recall).
    let r_ok = call(
        &d,
        &auth,
        7,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "input": "sym_word_a"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_ok["completed"], true);
    assert_eq!(r_ok["feedback_code"], FEEDBACK_VOCAB_ASSISTED_COMPLETE);
    assert_eq!(r_ok["assisted"], true);
    assert_eq!(r_ok["first_attempt_clean"], false);

    // Deal item 1 (SurfaceToReading) and resume mid-turn.
    let _ = call(
        &d,
        &auth,
        8,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    let r_resume = call(
        &d,
        &auth,
        9,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(r_resume["activity_mode"], "vocab_standalone");
    assert_eq!(
        r_resume["active_prompt"]["activity_channel"],
        "vocab_standalone"
    );
    assert_no_secrets(&r_resume);

    // Hint + give_up on item 1.
    let r_hint = call(
        &d,
        &auth,
        10,
        METHOD_SESSION_HINT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 5,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_hint["hint_applied"], true);
    assert_no_secrets(&r_hint);

    let r_gu = call(
        &d,
        &auth,
        11,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 6,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_gu["given_up"], true);

    // Deal item 2 (ConfusableDisambiguation) and pass cleanly on first try via attempt.submit.
    let _ = call(
        &d,
        &auth,
        12,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 7,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    let r_clean = call(
        &d,
        &auth,
        13,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 8,
            "session_id": "s1",
            "input": "sym_word_c"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_clean["completed"], true);
    assert_eq!(r_clean["feedback_code"], FEEDBACK_VOCAB_RECALL_CORRECT);

    // Deal next item and challenge unseen alt via opaque turn_id.
    let r_n3 = call(
        &d,
        &auth,
        14,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 9,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    let turn_id = r_n3["prompt"]["turn_id"].as_str().unwrap();
    let r_fb = call(
        &d,
        &auth,
        15,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 10,
            "session_id": "s1",
            "turn_id": turn_id,
            "kind": "unseen_alt_challenge"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_fb["abstained"], true);

    // profile.summary stays 100% isolated from contextual counters and Track P.
    let summary = call(&d, &auth, 16, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary["total_prompts_completed"], 0);
    assert_eq!(summary["lp_evidence"], json!({}));
    assert_eq!(summary["vocab_standalone_completed_count"], 2);
    assert_eq!(summary["vocab_standalone_unaided_count"], 1);
    if check_scheduler {
        assert_eq!(summary["scheduler"]["tracked_lp_count"], 0);
        assert_eq!(summary["scheduler"]["due_lp_count"], 0);
        assert_eq!(summary["scheduler"]["vocab_tracked_lp_count"], 2);
    }

    // activity_override forces a contextual sentence turn without mutating session mode.
    let r_ovr = call(
        &d,
        &auth,
        17,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 11,
            "session_id": "s1",
            "activity_override": "sentence_production"
        }),
    )
    .result
    .unwrap();
    assert_eq!(r_ovr["activity_channel"], "sentence_production");
    assert_eq!(r_ovr["prompt"]["activity_channel"], "sentence_production");
}

#[test]
fn core_engine_standalone_vocab_rpc_flow_and_isolation() {
    exercise_vocab_engine(CoreSessionEngine::symbolic_smoke(), true);
}

#[test]
fn symbolic_fixture_engine_standalone_vocab_rpc_flow_and_isolation() {
    exercise_vocab_engine(SymbolicFixtureEngine, false);
}

#[test]
fn core_engine_empty_vocab_catalog_returns_no_approved_content() {
    let engine = CoreSessionEngine::new(
        PromptCatalog {
            prompts: symbolic_smoke_catalog().prompts,
        },
        EditionRef::unratified(),
        Seed(0),
    )
    .unwrap();
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("empty-vocab");
    let _ = call(
        &d,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    let res = call(
        &d,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(res["status"], "no_approved_content");
    assert_eq!(res["feedback_code"], FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS);
    assert!(res["prompt"].is_null());

    // Sanity check: attaching symbolic_vocab_catalog works with with_vocab_catalog.
    let populated =
        CoreSessionEngine::new(symbolic_smoke_catalog(), EditionRef::unratified(), Seed(0))
            .unwrap()
            .with_vocab_catalog(symbolic_vocab_catalog());
    assert_eq!(populated.vocab_catalog().len(), 3);
}

#[test]
fn empty_vocab_override_preserves_persisted_mode_and_is_symbolic_flag() {
    use kg_contracts::FixtureKind;

    let mut prompts = symbolic_smoke_catalog().prompts;
    prompts[0].fixture_kind = FixtureKind::Production;
    let engine =
        CoreSessionEngine::new(PromptCatalog { prompts }, EditionRef::unratified(), Seed(0))
            .unwrap();
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("override-empty-vocab");

    // 1-turn override onto empty vocab catalog must fail closed with symbolic_fixture=false
    // and must NOT persist `vocab_standalone` as the session's activity_mode.
    let res = call(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_override": "vocab_standalone"
        }),
    )
    .result
    .unwrap();
    assert_eq!(res["status"], "no_approved_content");
    assert_eq!(res["feedback_code"], FEEDBACK_VOCAB_NO_ELIGIBLE_ITEMS);
    assert_eq!(res["symbolic_fixture"], false);

    let resumed = call(
        &d,
        &auth,
        2,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resumed["activity_mode"], "sentence_production");

    let next_plain = call(
        &d,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(next_plain["activity_mode"], "sentence_production");
    assert_eq!(next_plain["activity_channel"], "sentence_production");
    assert!(next_plain["prompt"].is_object());
}
