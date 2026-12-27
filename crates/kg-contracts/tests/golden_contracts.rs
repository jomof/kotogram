use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use kg_contracts::{
    baseline_snapshot, legacy_dispositions_points, trunc_2dp, ActiveCap, Command, CommandEnvelope,
    CorpusNeed, CorpusTicket, EditionId, EditionRef, Event, EvidenceKind, EvidenceRecord,
    FixtureKind, JlptBand, JsonRpcId, JsonRpcOutcome, JsonRpcRequest, JsonRpcResponse, LetterGrade,
    LpId, LpRef, MutationParams, RegisterFormality, RelaxationLevel, RequestId, RowStatus,
    RpcErrorCode, RpcMethod, RpcResult, ScorecardSnapshot, SessionRev, View, ALL_ROW_SPECS,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/contracts")
        .join(name)
}

fn read_fixture(name: &str) -> String {
    fs::read_to_string(fixture_path(name)).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

fn assert_json_roundtrip<T>(name: &str) -> T
where
    T: for<'de> Deserialize<'de> + Serialize,
{
    let raw = read_fixture(name);
    let parsed: T = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"));
    let expected_val: Value = serde_json::from_str(&raw).unwrap();
    let actual_val: Value = serde_json::to_value(&parsed).unwrap();
    assert_eq!(actual_val, expected_val, "round-trip mismatch for {name}");
    parsed
}

#[derive(Debug, Deserialize, Serialize)]
struct EvidenceFixture {
    all_kinds: Vec<EvidenceKind>,
    sample_record: EvidenceRecord,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
struct AttemptInputPayload {
    input: String,
}

#[test]
fn golden_lp_ref_symbolic() {
    let lp: LpRef = assert_json_roundtrip("lp-ref-symbolic.json");
    lp.validate().expect("symbolic LpRef valid");
    assert_eq!(lp.fixture_kind, FixtureKind::SymbolicFixture);
    assert!(!lp.rubric_points_eligible);
    assert!(lp.id.is_symbolic_prefix());
    assert_eq!(lp.band, JlptBand::N1);

    let mut invalid = lp.clone();
    invalid.rubric_points_eligible = true;
    assert!(
        invalid.validate().is_err(),
        "symbolic_fixture must never be rubric_points_eligible"
    );
}

#[test]
fn golden_evidence_kinds() {
    let fix: EvidenceFixture = assert_json_roundtrip("evidence-kinds.json");
    assert_eq!(fix.all_kinds, EvidenceKind::ALL.to_vec());
    assert!(EvidenceKind::UnaidedCorrect.updates_srs());
    assert!(EvidenceKind::UnaidedError.updates_srs());
    assert!(!EvidenceKind::AssistedOrHint.updates_srs());
    assert!(!EvidenceKind::ExposedOnly.updates_srs());
    assert!(!EvidenceKind::Unobserved.updates_srs());
    assert!(!EvidenceKind::AbstainUnseenAlt.updates_srs());
    assert!(!EvidenceKind::UnaidedError.can_be_erased_by_retry());
    assert_eq!(fix.sample_record.kind, EvidenceKind::UnaidedError);
}

#[test]
fn golden_rpc_request_and_version_validation() {
    let req: JsonRpcRequest<MutationParams<AttemptInputPayload>> =
        assert_json_roundtrip("rpc-request-attempt-apply.json");
    assert_eq!(req.id, Some(JsonRpcId::Number(1)));
    assert_eq!(req.method, RpcMethod::AttemptApply);
    assert!(req.method.is_mutating());
    assert_eq!(
        req.params.request_id.as_str(),
        "11111111-2222-4333-8444-555555555555"
    );
    assert_eq!(req.params.session_rev, SessionRev(1));
    assert_eq!(req.params.payload.input, "sym_time_past");

    // Reject wrong jsonrpc version
    let bad_ver = json!({
        "jsonrpc": "1.0",
        "id": 1,
        "method": "profile.summary",
        "params": {}
    });
    assert!(serde_json::from_value::<JsonRpcRequest<Value>>(bad_ver).is_err());

    // Reject malformed request_id
    assert!(RequestId::new("not-a-uuid").is_err());
    assert!(RequestId::new("11111111-2222-4333-8444-55555555555g").is_err());
}

#[test]
fn golden_rpc_responses_and_xor_outcome() {
    let ok: JsonRpcResponse<RpcResult<View>> = assert_json_roundtrip("rpc-response-ok.json");
    assert!(ok.is_ok());
    if let JsonRpcOutcome::Result(res) = ok.outcome {
        assert_eq!(res.session_rev, SessionRev(2));
        assert!(!res.replayed);
        assert_eq!(res.data.session_rev, SessionRev(2));
        let pv = res.data.active_prompt.as_ref().expect("active prompt");
        assert_eq!(pv.placed_fragments.len(), 1);
        assert!(pv.more_needed);
        let raw_view = serde_json::to_string(&res.data).unwrap();
        assert!(!raw_view.contains("prompt_id"));
        assert!(!raw_view.contains("\"slots\""));
    } else {
        panic!("expected result outcome");
    }

    let err: JsonRpcResponse<RpcResult<View>> = assert_json_roundtrip("rpc-response-error.json");
    assert!(!err.is_ok());
    if let JsonRpcOutcome::Error(e) = err.outcome {
        assert_eq!(e.code, RpcErrorCode::SESSION_REV_CONFLICT);
    } else {
        panic!("expected error outcome");
    }

    // Reject response containing neither result nor error
    let neither = json!({"jsonrpc": "2.0", "id": 1});
    assert!(serde_json::from_value::<JsonRpcResponse<Value>>(neither).is_err());

    // Reject response containing both result and error
    let both = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {},
        "error": {"code": -32600, "message": "bad"}
    });
    assert!(serde_json::from_value::<JsonRpcResponse<Value>>(both).is_err());

    // Accept explicit `result: null` when `error` is absent
    let null_res = json!({"jsonrpc": "2.0", "id": 1, "result": null});
    let parsed_null: JsonRpcResponse<Value> = serde_json::from_value(null_res).unwrap();
    assert!(matches!(
        parsed_null.outcome,
        JsonRpcOutcome::Result(Value::Null)
    ));
}

#[test]
fn golden_command_and_event() {
    let cmd: CommandEnvelope = assert_json_roundtrip("command-envelope.json");
    assert!(matches!(cmd.command, Command::AttemptSubmit { .. }));
    let ev: Event = assert_json_roundtrip("event-slot-filled.json");
    assert!(matches!(ev, Event::SlotFilled { .. }));
}

#[test]
fn golden_corpus_ticket_and_dedup_determinism() {
    let ticket: CorpusTicket = assert_json_roundtrip("corpus-ticket-symbolic.json");
    ticket.validate().expect("corpus ticket dedup key valid");
    assert_eq!(ticket.fixture_kind, FixtureKind::SymbolicFixture);

    // Build equivalent need with reversed insertion order -> identical dedup_key.
    let mut allowed = BTreeSet::new();
    allowed.insert(LpId::new("sym.lp.n5.copula_01").unwrap());
    allowed.insert(LpId::new("sym.lp.n2.clause_frame_01").unwrap());
    let mut due = BTreeMap::new();
    due.insert(LpId::new("sym.lp.n5.time_01").unwrap(), 2500);
    let mut forbidden = BTreeSet::new();
    forbidden.insert(LpId::new("sym.lp.n1.archaic_99").unwrap());
    let mut constraints = BTreeMap::new();
    constraints.insert("slot_style".to_string(), "symbolic_fixture".to_string());
    constraints.insert("max_slots".to_string(), "3".to_string());

    let need = CorpusNeed {
        edition: EditionRef::unratified(),
        anchor_lp: LpId::new("sym.lp.n1.discont_clause_01").unwrap(),
        optional_weighted_due: due,
        allowed_support: allowed,
        forbidden_untaught: forbidden,
        required_register: Some(RegisterFormality::Formal),
        constraints,
        relaxation_level: RelaxationLevel::Strict,
    };
    let rebuilt = CorpusTicket::new_queued(need, FixtureKind::SymbolicFixture, 1_700_000_000_000)
        .expect("build queued ticket");
    assert_eq!(rebuilt, ticket);

    // Privacy check: serialized JSON contains no user/profile PII keys.
    let raw = serde_json::to_string(&ticket).unwrap();
    for forbidden_key in ["user_id", "profile_id", "email", "learner_id"] {
        assert!(
            !raw.contains(forbidden_key),
            "unexpected key {forbidden_key}"
        );
    }
}

#[test]
fn golden_scorecard_baseline() {
    let snap: ScorecardSnapshot = assert_json_roundtrip("scorecard-baseline.json");
    snap.validate().expect("baseline scorecard valid");

    let built = baseline_snapshot("2026-12-26T23:55:00Z", "81cce37");
    assert_eq!(built, snap);
    assert_eq!(snap.rows.len(), 10);
    assert_eq!(snap.rows[0].status, RowStatus::Measured);
    assert_eq!(snap.rows[0].numerator, Some(0));
    assert_eq!(snap.rows[0].denominator, Some(1374));
    assert_eq!(snap.rows[0].earned_points, 0.0);
    for row in &snap.rows[1..] {
        assert_eq!(row.status, RowStatus::Unmeasured);
        assert_eq!(row.earned_points, 0.0);
    }
    assert_eq!(snap.raw_total, 0.0);
    assert_eq!(snap.effective_total, 0.0);
    assert_eq!(snap.letter_grade, LetterGrade::F);
    assert_eq!(snap.lowest_active_cap().unwrap().cap, 89);
    assert_eq!(
        snap.lowest_active_cap().unwrap().reason,
        "content_edition_unratified"
    );

    let max_sum: f64 = ALL_ROW_SPECS.iter().map(|s| s.max_points).sum();
    assert_eq!(max_sum, 100.0);
}

#[test]
fn scorecard_synthetic_worked_example_and_boundaries() {
    // SYNTHETIC EXAMPLE from Kotogram-scorecard.md — NOT real measurements.
    let r1 = legacy_dispositions_points(1300, 1050, 1200);
    assert_eq!(trunc_2dp(r1), 4.62);
    // Zero required imports -> no vacuous pass on second term.
    assert_eq!(trunc_2dp(legacy_dispositions_points(0, 0, 0)), 0.0);

    let mut snap = baseline_snapshot("2026-12-26T23:55:00Z", "81cce37");
    snap.content_edition = EditionId::new("v1.0.0-synthetic").unwrap();
    snap.rows[0].earned_points = 4.62;
    let other_scores = [12.0, 12.0, 10.0, 8.0, 12.0, 12.0, 7.0, 7.60, 6.0];
    for (idx, &pts) in other_scores.iter().enumerate() {
        snap.rows[idx + 1].status = RowStatus::Measured;
        snap.rows[idx + 1].denominator = Some(100);
        snap.rows[idx + 1].earned_points = pts;
    }
    snap.active_caps = vec![ActiveCap {
        cap: 89,
        reason: "absent_real_human_efficacy_evidence".to_string(),
    }];
    snap.recompute();
    assert_eq!(trunc_2dp(snap.raw_total), 91.22);
    assert_eq!(snap.effective_total, 89.0);
    assert_eq!(snap.letter_grade, LetterGrade::B);
    snap.validate().unwrap();

    // Exact 100.0 with no caps -> A+
    for row in &mut snap.rows {
        row.earned_points = row.max_points;
    }
    snap.active_caps.clear();
    snap.recompute();
    assert_eq!(snap.effective_total, 100.0);
    assert_eq!(snap.letter_grade, LetterGrade::APlus);

    // 99.999 -> A (never rounds up to A+)
    snap.rows[9].earned_points = 5.999;
    snap.recompute();
    assert_eq!(snap.letter_grade, LetterGrade::A);

    // Stale row -> 0.0 earned (no vacuous pass)
    snap.rows[9].earned_points = 6.0;
    snap.rows[9].stale = true;
    snap.recompute();
    assert_eq!(snap.rows[9].earned_points, 0.0);
    assert_eq!(snap.raw_total, 94.0);
}

#[test]
fn d9_collapsed_partial_and_oneshot_contract_roundtrip_and_legacy_compat() {
    use kg_contracts::{AttemptId, PromptId};

    // Legacy AttemptCompleted JSON without one_shot_complete / credit_bps deserializes cleanly.
    let legacy_completed = json!({
        "type": "attempt_completed",
        "session_rev": 3,
        "request_id": "11111111-2222-4333-8444-555555555555",
        "tick_ms": 1700000000000i64,
        "attempt_id": "att_0_1",
        "prompt_id": "sym.prompt.n5.copula_01",
        "score_delta": 10,
        "assisted": false,
        "first_attempt_clean": true
    });
    let parsed_legacy: Event =
        serde_json::from_value(legacy_completed).expect("legacy AttemptCompleted parses");
    assert!(matches!(
        parsed_legacy,
        Event::AttemptCompleted {
            one_shot_complete: false,
            credit_bps: 0,
            ..
        }
    ));

    // Full D9 AttemptCompleted round-trips one_shot_complete & credit_bps.
    let d9_ev = Event::AttemptCompleted {
        session_rev: SessionRev(2),
        request_id: RequestId::new("11111111-2222-4333-8444-555555555555").unwrap(),
        tick_ms: 1_700_000_000_000,
        attempt_id: AttemptId::new("att_0_1").unwrap(),
        prompt_id: PromptId::new("sym.prompt.n5.copula_01").unwrap(),
        score_delta: 10,
        assisted: false,
        first_attempt_clean: true,
        one_shot_complete: true,
        credit_bps: 10_000,
    };
    let encoded = serde_json::to_value(&d9_ev).unwrap();
    assert_eq!(encoded["one_shot_complete"], true);
    assert_eq!(encoded["credit_bps"], 10_000);
    let decoded: Event = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded, d9_ev);

    // PromptView collapsed_partial round-trips when populated and omits when empty.
    let ok: JsonRpcResponse<RpcResult<View>> = assert_json_roundtrip("rpc-response-ok.json");
    if let JsonRpcOutcome::Result(mut res) = ok.outcome {
        let pv = res.data.active_prompt.as_mut().unwrap();
        assert_eq!(pv.collapsed_partial, "");
        pv.collapsed_partial = "___SYM_TIME_PAST___".to_string();
        res.data.one_shot_complete_count = 1;
        let val = serde_json::to_value(&res.data).unwrap();
        assert_eq!(
            val["active_prompt"]["collapsed_partial"],
            "___SYM_TIME_PAST___"
        );
        assert_eq!(val["one_shot_complete_count"], 1);
        let round: View = serde_json::from_value(val).unwrap();
        assert_eq!(round, res.data);
    } else {
        panic!("expected ok result");
    }
}
