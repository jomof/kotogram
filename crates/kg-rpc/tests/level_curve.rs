#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use kg_contracts::{
    ContentDigest, EditionId, EditionRef, FixtureKind, JlptBand, LpId, PromptId, Seed,
};
use kg_core::{PromptCatalog, PromptSpec, SlotSpec, SlotVariant};
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, ERR_INVALID_PARAMS, FixedClock, JSONRPC_VERSION,
    JsonRpcRequest, JsonRpcResponse, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT,
    METHOD_PLACEMENT_EXIT, METHOD_PLACEMENT_START, METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP,
    METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, RpcDispatcher, SessionEngine,
    SymbolicFixtureEngine,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;

const REQUIRED_LEVEL_KEYS: &[&str] = &[
    "level",
    "level_progress_bps",
    "xp",
    "xp_to_next_level",
    "durable_count",
    "total_edition_lps",
    "edition_ratified",
];

fn assert_has_level_fields(val: &Value, label: &str) {
    for key in REQUIRED_LEVEL_KEYS {
        assert!(
            val.get(*key).is_some(),
            "{label}: missing required level field '{key}' in {val}"
        );
    }
}

#[derive(Clone)]
struct SharedClock(Arc<FixedClock>);

impl SharedClock {
    fn new(initial_ms: i64) -> Self {
        Self(Arc::new(FixedClock::new(initial_ms)))
    }

    fn set_ms(&self, ms: i64) {
        self.0.set_ms(ms);
    }
}

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.now_ms()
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

fn build_multi_context_catalog(num_lps: usize, prompts_per_lp: usize) -> PromptCatalog {
    let mut prompts = Vec::new();
    for i in 0..num_lps {
        let lp_id = LpId::new(format!("sym.lp.lv_{i:02}")).unwrap();
        for p in 0..prompts_per_lp {
            let pid = PromptId::new(format!("sym_p_{i:02}_{p}")).unwrap();
            let slot_id = format!("slot_{i:02}_{p}");
            let tok = format!("tok_{i:02}_{p}");
            prompts.push(PromptSpec {
                prompt_id: pid,
                band: JlptBand::N5,
                anchor_lp: lp_id.clone(),
                fixture_kind: FixtureKind::SymbolicFixture,
                rubric_points_eligible: false,
                prompt_token: format!("CUE_{i:02}_{p}"),
                required_register: None,
                slots: vec![SlotSpec {
                    slot_id,
                    label: format!("LBL_{i:02}_{p}"),
                    hint_cues: vec![format!("HINT_{i:02}_{p}")],
                    variants: vec![SlotVariant {
                        accepted_token: tok.clone(),
                        display_token: tok.to_uppercase(),
                        register: None,
                        probed_lps: vec![lp_id.clone()],
                    }],
                }],
            });
        }
    }
    PromptCatalog { prompts }
}

fn build_two_slot_catalog() -> PromptCatalog {
    let lp_a = LpId::new("sym.lp.two_a").unwrap();
    let lp_b = LpId::new("sym.lp.two_b").unwrap();
    PromptCatalog {
        prompts: vec![PromptSpec {
            prompt_id: PromptId::new("sym_two_0").unwrap(),
            band: JlptBand::N5,
            anchor_lp: lp_a.clone(),
            fixture_kind: FixtureKind::SymbolicFixture,
            rubric_points_eligible: false,
            prompt_token: "CUE_TWO_0".to_owned(),
            required_register: None,
            slots: vec![
                SlotSpec {
                    slot_id: "s1".to_owned(),
                    label: "S1".to_owned(),
                    hint_cues: vec!["H1".to_owned()],
                    variants: vec![SlotVariant {
                        accepted_token: "tok_a".to_owned(),
                        display_token: "TOK_A".to_owned(),
                        register: None,
                        probed_lps: vec![lp_a],
                    }],
                },
                SlotSpec {
                    slot_id: "s2".to_owned(),
                    label: "S2".to_owned(),
                    hint_cues: vec!["H2".to_owned()],
                    variants: vec![SlotVariant {
                        accepted_token: "tok_b".to_owned(),
                        display_token: "TOK_B".to_owned(),
                        register: None,
                        probed_lps: vec![lp_b],
                    }],
                },
            ],
        }],
    }
}

fn build_pack_for_level_tests(g_count: usize) -> Vec<u8> {
    let bands = [
        JlptBand::N5,
        JlptBand::N4,
        JlptBand::N3,
        JlptBand::N2,
        JlptBand::N1,
    ];
    let mut items = Vec::new();
    for i in 0..g_count {
        let band = bands[(i * bands.len()) / g_count.max(1)];
        let lp_id = format!("lp:gram.g_{i:03}");
        let ans = format!("あ_{i}");
        let prompt_en = format!("PROMPT_G_{i:03}");
        let prereq_any_of = if i >= 4 {
            vec![vec![format!("lp:gram.g_{:03}", i - 3)]]
        } else {
            Vec::new()
        };
        let support_lps = if i >= 1 {
            vec![format!("lp:gram.g_{:03}", i - 1)]
        } else {
            Vec::new()
        };
        for role in ["intro", "probe", "delayed_1"] {
            let pid = format!("st:g_{i:03}/{role}");
            items.push(json!({
                "id": pid,
                "target_lp": lp_id,
                "domain": "grammar",
                "band": band,
                "role": role,
                "explanation": format!("EXP_G_{i:03}"),
                "example": format!("EX_G_{i:03}"),
                "prompt": prompt_en,
                "support": [format!("SUP_G_{i:03}")],
                "support_lps": support_lps,
                "prereq_any_of": prereq_any_of,
                "hint": format!("HINT_G_{i:03}"),
                "answer": ans,
                "lattice": {
                    "lattice_id": format!("lat:g_{i:03}_{role}"),
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "",
                    "slots": [{
                        "id": format!("SLOT_G_{i:03}_{role}"),
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": format!("REAL_G_{i:03}_{role}"),
                                "accepted_surfaces": [ans],
                                "canonical_display": ans,
                                "probed_lps": [lp_id]
                            },
                            {
                                "id": format!("NM_G_{i:03}_{role}"),
                                "accepted_surfaces": [format!("え_{i}")],
                                "canonical_display": format!("え_{i}"),
                                "is_contrast_near_miss": true,
                                "contrast_failed_lps": [lp_id],
                                "contrast_code": "CONTRAST_NM"
                            }
                        ]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }));
        }
    }
    serde_json::to_vec(&json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "test",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "More",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Duplicate",
            "bind": "Bind",
            "register_mismatch": "Register",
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
        "items": items
    }))
    .unwrap()
}

fn ratified_edition() -> EditionRef {
    EditionRef {
        edition: EditionId::new("v1.0.0").unwrap(),
        digest: Some(ContentDigest::new(format!("sha256:{}", "a".repeat(64))).unwrap()),
    }
}

fn open_pack_dispatcher(
    db_path: &Path,
    bytes: &[u8],
    ts_ms: i64,
) -> RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock> {
    RpcDispatcher::new(
        RedbEventStore::open(db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(bytes).unwrap(),
        FixedClock::new(ts_ms),
    )
    .with_admin_inspector(true)
}

fn token_for_cue(cue_code: &str) -> String {
    let suffix = cue_code.strip_prefix("CUE_").unwrap();
    format!("tok_{}", suffix.to_lowercase())
}

#[test]
fn non_farmable_repeated_same_lp_and_level_100_on_ratified_edition() {
    let catalog = build_multi_context_catalog(2, 3);
    let t0 = 1_700_000_000_000_i64;
    let clock = SharedClock::new(t0);
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::new(catalog, ratified_edition(), Seed(0)).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("farm-user");
    let mut rev = 0u64;
    let mut id = 1u64;

    let init_sum = rpc(&d, &auth, id, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    id += 1;
    assert_has_level_fields(&init_sum, "init summary");
    assert_eq!(init_sum["level"], 1);
    assert_eq!(init_sum["level_progress_bps"], 0);
    assert_eq!(init_sum["xp"], 0);
    assert!(init_sum["xp_to_next_level"].as_u64().unwrap() > 0);
    assert_eq!(init_sum["durable_count"], 0);
    assert_eq!(init_sum["total_edition_lps"], 2);
    assert_eq!(init_sum["edition_ratified"], true);

    // Practice LP 0 repeatedly across >= 2 contexts over 14+ days -> becomes Durable (1 of 2),
    // then keep farming LP 0: score climbs but durable_count stays 1 and level never reaches 100.
    let mut lp0_completed = 0usize;
    let mut saw_level_up = false;
    let mut leveled_up_params: Option<(Value, Value)> = None;
    for step in 0..24 {
        let now_ms = t0 + (step as i64) * 7 * DAY_MS;
        clock.set_ms(now_ms);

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
        id += 1;
        rev += 1;
        assert_has_level_fields(&next, "session.next");

        let cue = next["prompt"]["cue_code"].as_str().unwrap().to_owned();
        if cue.starts_with("CUE_00_") {
            let tok = token_for_cue(&cue);
            let params = json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": tok,
            });
            let sub = rpc(&d, &auth, id, METHOD_ATTEMPT_SUBMIT, params.clone())
                .result
                .unwrap();
            id += 1;
            rev += 1;
            assert_has_level_fields(&sub, "attempt.submit");
            assert_eq!(sub["completed"], true);
            if sub["leveled_up"] == true {
                saw_level_up = true;
                leveled_up_params = Some((params, sub.clone()));
            }
            lp0_completed += 1;
            if lp0_completed >= 5 {
                break;
            }
        } else {
            // Skip LP 1 for now via give_up so only LP 0 receives UnaidedCorrect.
            let gu = rpc(
                &d,
                &auth,
                id,
                METHOD_SESSION_GIVE_UP,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                }),
            )
            .result
            .unwrap();
            id += 1;
            rev += 1;
            assert_has_level_fields(&gu, "session.give_up");
        }
    }

    assert!(saw_level_up, "completing LP 0 to durable must level up");
    let (replay_params, orig_sub) = leveled_up_params.unwrap();
    let replay = rpc(&d, &auth, id, METHOD_ATTEMPT_SUBMIT, replay_params)
        .result
        .unwrap();
    id += 1;
    assert_eq!(replay["idempotent_replay"], true);
    assert_eq!(replay["leveled_up"], true);
    assert_eq!(replay["previous_level"], orig_sub["previous_level"]);
    assert_eq!(replay["level"], orig_sub["level"]);

    let insp = rpc(
        &d,
        &auth,
        id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    id += 1;
    assert_eq!(insp["level"]["durable_count"], 1);
    assert_eq!(insp["level"]["ever_durable_count"], 1);
    assert_eq!(insp["level"]["total_edition_lps"], 2);
    assert_eq!(insp["level"]["edition_ratified"], true);
    assert!(insp["level"]["level"].as_u64().unwrap() < 100);
    assert!(insp["level"]["weighted_progress_sum"].as_f64().unwrap() <= 1.16);

    // Now complete LP 1 across >= 2 contexts and >= 14 days to reach Level 100!
    let base_ms = t0 + 300 * DAY_MS;
    for step in 0..20 {
        let now_ms = base_ms + (step as i64) * 7 * DAY_MS;
        clock.set_ms(now_ms);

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
        id += 1;
        rev += 1;
        let cue = next["prompt"]["cue_code"].as_str().unwrap().to_owned();
        let tok = token_for_cue(&cue);
        let sub = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": tok,
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        if sub["level"] == 100 {
            assert_eq!(sub["level_progress_bps"], 10_000);
            assert_eq!(sub["xp"], 5_000_000);
            assert_eq!(sub["xp_to_next_level"], 0);
            assert_eq!(sub["durable_count"], 2);
            assert_eq!(sub["total_edition_lps"], 2);
            assert_eq!(sub["edition_ratified"], true);
            assert_eq!(sub["leveled_up"], true);
            assert!(sub["previous_level"].as_u64().unwrap() < 100);
            break;
        }
    }

    let final_sum = rpc(&d, &auth, id, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(final_sum["level"], 100);
    assert_eq!(final_sum["level_progress_bps"], 10_000);
    assert_eq!(final_sum["xp"], 5_000_000);
    assert_eq!(final_sum["xp_to_next_level"], 0);
    assert_eq!(final_sum["durable_count"], 2);
}

#[test]
fn partial_rejected_attempt_submit_never_fires_premature_level_up_and_replay_preserves_level_up() {
    let catalog = build_two_slot_catalog();
    let t0 = 1_700_000_000_000_i64;
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::new(catalog, ratified_edition(), Seed(0)).unwrap(),
        FixedClock::new(t0),
    );
    let auth = AuthContext::new("partial-user");

    let next = rpc(
        &d,
        &auth,
        1,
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
    assert_has_level_fields(&next, "session.next");
    assert_eq!(next["level"], 1);

    // Rejected wrong token -> completed: false, leveled_up: false.
    let bad = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "wrong_tok",
        }),
    )
    .result
    .unwrap();
    assert_eq!(bad["completed"], false);
    assert_eq!(bad["leveled_up"], false);
    assert_eq!(bad["previous_level"], bad["level"]);

    // Give up Turn 1 cleanly so Turn 2 starts fresh without prior-error damping.
    let gu = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
        }),
    )
    .result
    .unwrap();
    assert_has_level_fields(&gu, "session.give_up");
    assert_eq!(gu["level"], 1);

    let next2 = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "mode": "practice",
        }),
    )
    .result
    .unwrap();
    assert_eq!(next2["level"], 1);

    // Partial slot fill (1 of 2) -> completed: false, leveled_up: false even though lp_a advances!
    let partial = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1",
            "input": "tok_a",
        }),
    )
    .result
    .unwrap();
    assert_eq!(partial["completed"], false);
    assert_eq!(partial["leveled_up"], false);
    assert_eq!(partial["previous_level"], partial["level"]);
    assert_eq!(partial["level"], 1);

    // Completing slot 2 -> completed: true, leveled_up: true, previous_level: 1!
    let complete_req = Uuid::new_v4();
    let complete_params = json!({
        "request_id": complete_req,
        "session_rev": 5,
        "session_id": "s1",
        "input": "tok_b",
    });
    let done = rpc(&d, &auth, 6, METHOD_ATTEMPT_SUBMIT, complete_params.clone())
        .result
        .unwrap();
    assert_eq!(done["completed"], true, "done={done}");
    assert_eq!(
        done["leveled_up"], true,
        "done={done}, partial={partial}, bad={bad}"
    );
    assert_eq!(done["previous_level"], 1, "done={done}");
    assert!(done["level"].as_u64().unwrap() > 1, "done={done}");

    // Idempotent request_id replay preserves exact leveled_up & previous_level.
    let replayed = rpc(&d, &auth, 7, METHOD_ATTEMPT_SUBMIT, complete_params)
        .result
        .unwrap();
    assert_eq!(replayed["idempotent_replay"], true);
    assert_eq!(replayed["leveled_up"], true);
    assert_eq!(replayed["previous_level"], done["previous_level"]);
    assert_eq!(replayed["level"], done["level"]);
}

#[test]
fn placement_exit_and_completion_jump_multiple_levels_without_granting_durable_or_100() {
    let bytes = build_pack_for_level_tests(40);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("plc_level.redb");
    let t0 = 1_700_000_000_000_i64;
    let d = open_pack_dispatcher(&db_path, &bytes, t0);
    let auth = AuthContext::new("plc-level-user");
    let mut rev = 0u64;
    let mut id = 1u64;

    let start = rpc(
        &d,
        &auth,
        id,
        METHOD_PLACEMENT_START,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
        }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;
    assert_has_level_fields(&start, "placement.start");
    assert_eq!(start["level"], 1);
    assert_eq!(start["total_edition_lps"], 40);
    assert_eq!(start["edition_ratified"], false);

    // Pass 4 placement turns cleanly to establish a settled frontier, then exit early.
    let mut cur_prompt = start["prompt"].clone();
    for _ in 0..4 {
        let prompt_en = cur_prompt["prompt"].as_str().unwrap();
        let idx: usize = prompt_en
            .strip_prefix("PROMPT_G_")
            .unwrap()
            .parse()
            .unwrap();
        let sub = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": format!("あ_{idx}"),
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        assert_has_level_fields(&sub, "placement attempt.submit");
        assert_eq!(sub["completed"], true);

        if sub["placement"]["completed"] == true {
            break;
        }
        let next = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        assert_has_level_fields(&next, "placement session.next");
        cur_prompt = next["prompt"].clone();
    }

    let exited = rpc(
        &d,
        &auth,
        id,
        METHOD_PLACEMENT_EXIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
        }),
    )
    .result
    .unwrap();
    id += 1;
    assert_has_level_fields(&exited, "placement.exit");
    assert_eq!(exited["previous_level"], 1);
    assert_eq!(exited["leveled_up"], true);
    assert!(exited["level"].as_u64().unwrap() > 5);
    assert!(exited["level"].as_u64().unwrap() < 100);
    assert_eq!(exited["durable_count"], 0);
    assert_eq!(exited["edition_ratified"], false);

    // Verify full completion via final attempt.submit on a fresh profile also sets leveled_up.
    let auth2 = AuthContext::new("plc-full-user");
    let mut rev2 = 0u64;
    let s2 = rpc(
        &d,
        &auth2,
        id,
        METHOD_PLACEMENT_START,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev2,
            "session_id": "s2",
        }),
    )
    .result
    .unwrap();
    id += 1;
    rev2 += 1;
    let mut p2 = s2["prompt"].clone();
    let mut final_sub = Value::Null;
    for _ in 0..30 {
        let prompt_en = p2["prompt"].as_str().unwrap();
        let idx: usize = prompt_en
            .strip_prefix("PROMPT_G_")
            .unwrap()
            .parse()
            .unwrap();
        let sub = rpc(
            &d,
            &auth2,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev2,
                "session_id": "s2",
                "input": format!("あ_{idx}"),
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev2 += 1;
        if sub["placement"]["completed"] == true {
            final_sub = sub;
            break;
        }
        assert_eq!(sub["leveled_up"], false);
        let next = rpc(
            &d,
            &auth2,
            id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev2,
                "session_id": "s2",
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev2 += 1;
        if next["placement"]["completed"] == true {
            final_sub = next;
            break;
        }
        p2 = next["prompt"].clone();
    }
    assert_eq!(final_sub["leveled_up"], true);
    assert_eq!(final_sub["previous_level"], 1);
    assert!(final_sub["level"].as_u64().unwrap() > 10);
    assert!(final_sub["level"].as_u64().unwrap() < 100);
    assert_eq!(final_sub["durable_count"], 0);
}

#[test]
fn rusty_demotion_preserves_high_water_mark_and_profile_reset_wipes_all_level_state() {
    let bytes = build_pack_for_level_tests(4);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("rusty_reset.redb");
    let t0 = 1_700_000_000_000_i64;
    let auth = AuthContext::new("rusty-user");

    let clock = SharedClock::new(t0);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let mut rev = 0u64;

    // Commit 3 UnaidedCorrect events on lp:gram.g_000 across 2 non-intro contexts over 14 days
    // to achieve canonical MasteryStatus::Durable cleanly through real RPC turns.
    for (step, (pid, day_off)) in [
        ("st:g_000/probe", 0),
        ("st:g_000/delayed_1", 7),
        ("st:g_000/delayed_1", 14),
    ]
    .into_iter()
    .enumerate()
    {
        let now_ms = t0 + day_off * DAY_MS;
        clock.set_ms(now_ms);
        d.store()
            .commit_command(CommitInput {
                profile_id: auth.profile_id.clone(),
                session_id: "s1".to_owned(),
                request_id: Uuid::new_v4(),
                method: "test.assign".to_owned(),
                request_hash: format!("assign_{step}"),
                expected_session_rev: rev,
                server_timestamp_ms: now_ms,
                content_edition: d.engine().content_edition().to_owned(),
                events: vec![LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: pid.to_owned(),
                    target_lp_ids: vec!["lp:gram.g_000".to_owned()],
                    is_symbolic_fixture: true,
                }],
                response_json: json!({ "ok": true }),
            })
            .unwrap();
        rev += 1;
        let sub = rpc(
            &d,
            &auth,
            (step as u64) * 2 + 1,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "あ_0",
            }),
        )
        .result
        .unwrap();
        rev += 1;
        if step == 2 {
            assert_eq!(sub["durable_count"], 1);
        }
    }

    let peak_insp = rpc(
        &d,
        &auth,
        10,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let peak_level = peak_insp["level"]["level"].as_u64().unwrap();
    let peak_xp = peak_insp["level"]["xp"].as_u64().unwrap();
    assert!(peak_level > 1);
    assert!(peak_xp > 0 && peak_xp < 5_000_000);
    assert!(peak_insp["level"]["xp_to_next_level"].as_u64().unwrap() > 0);
    assert_eq!(peak_insp["level"]["high_water_level"], peak_level);
    assert_eq!(peak_insp["level"]["durable_count"], 1);
    assert_eq!(peak_insp["level"]["ever_durable_count"], 1);

    // 2 consecutive delayed UnaidedErrors (>= 1d apart) transition lp:gram.g_000 to Rusty.
    for (idx, day_off) in [16, 18].into_iter().enumerate() {
        let err_ms = t0 + day_off * DAY_MS;
        clock.set_ms(err_ms);
        d.store()
            .commit_command(CommitInput {
                profile_id: auth.profile_id.clone(),
                session_id: "s1".to_owned(),
                request_id: Uuid::new_v4(),
                method: "test.assign_err".to_owned(),
                request_hash: format!("err_assign_{idx}"),
                expected_session_rev: rev,
                server_timestamp_ms: err_ms,
                content_edition: d.engine().content_edition().to_owned(),
                events: vec![LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "st:g_000/probe".to_owned(),
                    target_lp_ids: vec!["lp:gram.g_000".to_owned()],
                    is_symbolic_fixture: true,
                }],
                response_json: json!({ "ok": true }),
            })
            .unwrap();
        rev += 1;
        let bad = rpc(
            &d,
            &auth,
            20 + (idx as u64),
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": "え_0",
            }),
        )
        .result
        .unwrap();
        rev += 1;
        assert_eq!(bad["leveled_up"], false);
    }

    let after_rusty_insp = rpc(
        &d,
        &auth,
        30,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(after_rusty_insp["level"]["durable_count"], 0);
    assert_eq!(after_rusty_insp["level"]["ever_durable_count"], 1);
    assert_eq!(after_rusty_insp["level"]["level"], peak_level);
    assert_eq!(after_rusty_insp["level"]["high_water_level"], peak_level);
    assert_eq!(after_rusty_insp["level"]["level_progress_bps"], 0);
    assert!(after_rusty_insp["level"]["xp"].as_u64().unwrap() < peak_xp);
    assert!(after_rusty_insp["level"]["xp_to_next_level"].as_u64().unwrap() > 0);
    assert!(
        (after_rusty_insp["level"]["weighted_progress_sum"]
            .as_f64()
            .unwrap()
            - 0.85)
            .abs()
            < 1e-6
    );

    // Incremental ReplayPrefixCache vs fresh reopen from disk parity!
    let fresh_engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
    let proj = d.store().load_projection(&auth.profile_id).unwrap();
    let events = d.store().read_events(&auth.profile_id, 0).unwrap();
    let fresh_insp = fresh_engine
        .build_admin_srs_inspector(&proj, &events, "s1", t0 + 18 * DAY_MS)
        .unwrap();
    assert_eq!(fresh_insp["level"], after_rusty_insp["level"]);
    assert_eq!(
        fresh_engine.build_profile_summary_with_events(&proj, &events, t0 + 18 * DAY_MS),
        rpc(&d, &auth, 31, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap()
    );

    // ProfileReset clears level -> 1, high_water_level -> 1, ever_durable_count -> 0.
    d.store()
        .commit_command(CommitInput {
            profile_id: auth.profile_id.clone(),
            session_id: "s1".to_owned(),
            request_id: Uuid::new_v4(),
            method: "profile.reset".to_owned(),
            request_hash: "reset_level".to_owned(),
            expected_session_rev: rev,
            server_timestamp_ms: t0 + 19 * DAY_MS,
            content_edition: d.engine().content_edition().to_owned(),
            events: vec![LearnerEventPayload::ProfileReset {
                reason: "test_reset".to_owned(),
            }],
            response_json: json!({ "reset": true }),
        })
        .unwrap();

    let reset_sum = rpc(&d, &auth, 32, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(reset_sum["level"], 1);
    assert_eq!(reset_sum["level_progress_bps"], 0);
    assert_eq!(reset_sum["xp"], 0);
    assert!(reset_sum["xp_to_next_level"].as_u64().unwrap() > 0);
    assert_eq!(reset_sum["durable_count"], 0);

    let reset_insp = rpc(
        &d,
        &auth,
        33,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(reset_insp["level"]["level"], 1);
    assert_eq!(reset_insp["level"]["high_water_level"], 1);
    assert_eq!(reset_insp["level"]["xp"], 0);
    assert!(reset_insp["level"]["xp_to_next_level"].as_u64().unwrap() > 0);
    assert_eq!(reset_insp["level"]["ever_durable_count"], 0);
    assert_eq!(reset_insp["level"]["durable_count"], 0);
    assert_eq!(reset_insp["level"]["weighted_progress_sum"], 0.0);

    drop(d);
    let reopened = open_pack_dispatcher(&db_path, &bytes, t0 + 19 * DAY_MS);
    let reopened_insp = rpc(
        &reopened,
        &auth,
        34,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(reopened_insp["level"], reset_insp["level"]);
}

#[test]
fn zero_client_trust_blocks_spoofed_level_and_symbolic_engine_matches_schema() {
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        SymbolicFixtureEngine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("trust-user");

    for (method, params) in [
        (METHOD_PROFILE_SUMMARY, json!({ "level": 99 })),
        (
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s1", "level": 100 }),
        ),
        (
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1", "level": 50 }),
        ),
        (
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1", "level": 42 }),
        ),
    ] {
        let resp = rpc(&d, &auth, 1, method, params);
        let err = resp.error.expect("spoofed level must be rejected");
        assert_eq!(err.code, ERR_INVALID_PARAMS);
        assert_eq!(err.data.unwrap()["code"], "UNTRUSTED_CLIENT_FIELD");
    }

    // SymbolicFixtureEngine exposes the exact same level fields across summary/resume/next/submit/give_up.
    let sum = rpc(&d, &auth, 2, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_has_level_fields(&sum, "symbolic summary");
    assert_eq!(sum["total_edition_lps"], 7);
    assert_eq!(sum["edition_ratified"], false);

    let res = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_has_level_fields(&res, "symbolic resume");

    let next = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
        }),
    )
    .result
    .unwrap();
    assert_has_level_fields(&next, "symbolic next");

    let sub = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "tok_a tok_b",
        }),
    )
    .result
    .unwrap();
    assert_has_level_fields(&sub, "symbolic submit");
    assert!(sub.get("leveled_up").is_some());
    assert!(sub.get("previous_level").is_some());
}

#[test]
fn pack_teach_begin_practice_and_resume_expose_level_without_premature_level_up() {
    let bytes = build_pack_for_level_tests(4);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("teach_level.redb");
    let d = open_pack_dispatcher(&db_path, &bytes, 1_700_000_000_000);
    let auth = AuthContext::new("teach-user");

    let next = rpc(
        &d,
        &auth,
        1,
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
    assert_has_level_fields(&next, "pack session.next teach");
    assert_eq!(next["deal_mode"], "teach");
    assert_eq!(next["level"], 1);

    let begin = rpc(
        &d,
        &auth,
        2,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "input": "",
        }),
    )
    .result
    .unwrap();
    assert_has_level_fields(&begin, "pack attempt.submit begin_practice");
    assert_eq!(begin["feedback_code"], "BEGIN_PRACTICE");
    assert_eq!(begin["completed"], false);
    assert_eq!(begin["leveled_up"], false);
    assert_eq!(begin["previous_level"], begin["level"]);

    let resumed = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_has_level_fields(&resumed, "pack session.resume");
    assert_eq!(resumed["level"], begin["level"]);
}
