#![forbid(unsafe_code)]

//! Integration tests for `kg_sim::CorpusSimBackend` (live `CorpusService` + `CoreSessionEngine`).

use kg_sim::corpus_backend::{CorpusSimBackend, CorpusSimConfig};
use kg_sim::fixtures::{
    forced_empty_corpus_misconfig_fixture, SymbolFixture, SymbolLp, SymbolSentence,
};
use kg_sim::protocol::{
    Band, LpId, LpKind, PrivilegedOracle, RequestIdGen, RpcError, SessionNextResult, SessionRev,
    SimBackend, SimMode,
};

fn two_lp_fixture(second_approved: bool) -> SymbolFixture {
    let lp_a = SymbolLp {
        id: LpId("sym.a".to_owned()),
        kind: LpKind::Grammar,
        band: Band::N5,
        prereqs: Vec::new(),
        cue_symbol: "cue:a".to_owned(),
        canonical_input: "tok_a".to_owned(),
        alternate_input: None,
        register_required: Some("polite".to_owned()),
        confusable_with: Vec::new(),
        utility: 1.0,
    };
    let lp_b = SymbolLp {
        id: LpId("sym.b".to_owned()),
        kind: LpKind::Tail,
        band: Band::N4,
        prereqs: vec![vec![LpId("sym.a".to_owned())]],
        cue_symbol: "cue:b".to_owned(),
        canonical_input: "tok_b".to_owned(),
        alternate_input: None,
        register_required: Some("polite".to_owned()),
        confusable_with: Vec::new(),
        utility: 0.8,
    };
    SymbolFixture {
        name: "two-lp-live".to_owned(),
        fixture_marker: "symbolic_fixture",
        rubric_points: 0,
        lps: vec![lp_a, lp_b],
        sentences: vec![
            SymbolSentence {
                id: "sent.a.01".to_owned(),
                anchor_lp: LpId("sym.a".to_owned()),
                slot_lps: vec![LpId("sym.a".to_owned())],
                context_signature: "ctx:a".to_owned(),
                required_register: Some("polite".to_owned()),
                is_intro: true,
                is_holdout_transfer: false,
                initially_approved: true,
            },
            SymbolSentence {
                id: "sent.b.01".to_owned(),
                anchor_lp: LpId("sym.b".to_owned()),
                slot_lps: vec![LpId("sym.b".to_owned())],
                context_signature: "ctx:b".to_owned(),
                required_register: Some("polite".to_owned()),
                is_intro: false,
                is_holdout_transfer: false,
                initially_approved: second_approved,
            },
            SymbolSentence {
                id: "sent.holdout.01".to_owned(),
                anchor_lp: LpId("sym.b".to_owned()),
                slot_lps: vec![LpId("sym.b".to_owned())],
                context_signature: "ctx:holdout".to_owned(),
                required_register: Some("polite".to_owned()),
                is_intro: false,
                is_holdout_transfer: true,
                initially_approved: false,
            },
        ],
    }
}

#[test]
fn corpus_backend_emits_deduped_ticket_serves_fallback_and_promotes_after_latency() {
    let fx = two_lp_fixture(false);
    let mut cfg = CorpusSimConfig::with_seed(1);
    cfg.ticket_latency_secs = 600;
    cfg.required_unaided_correct_for_durable = 1;
    let mut backend =
        CorpusSimBackend::from_symbol_fixture(fx, SimMode::CorpusGrowth, cfg).unwrap();

    // Holdout entry is segregated on HoldoutWall and NOT in the live snapshot.
    {
        let guard = backend.corpus_service().lock().unwrap();
        assert_eq!(guard.holdout_wall().len(), 1);
        assert_eq!(guard.snapshot().len(), 1);
        assert_eq!(guard.snapshot().version(), 1);
    }

    let mut ids = RequestIdGen::new(42);
    let mut rev = SessionRev(0);

    // Seed=1 selects `sym.b` (unapproved) first -> emits ticket + non-blocking fallback `sent.a.01`.
    let (r1, res1) = backend.session_next(&ids.next_id(), rev).unwrap();
    rev = r1;
    match res1 {
        SessionNextResult::Prompt(view) => {
            assert!(view.corpus_fallback_active);
            assert_eq!(view.context_signature, "ctx:a");
            assert_eq!(view.slots.len(), 1);
        }
        other => panic!("expected fallback Prompt, got {other:?}"),
    }
    assert_eq!(backend.open_tickets().len(), 1);
    let ticket_id = backend.open_tickets()[0].id.clone();
    assert_eq!(backend.open_tickets()[0].demand_count, 1);

    // Complete fallback prompt `sent.a.01`.
    let (r2, fb) = backend
        .attempt_submit(&ids.next_id(), rev, "tok_a")
        .unwrap();
    rev = r2;
    assert!(fb.completed);

    // Before ticket latency elapses, requesting `session.next` again deduplicates onto same ticket.
    let (r3, res3) = backend.session_next(&ids.next_id(), rev).unwrap();
    rev = r3;
    assert!(matches!(res3, SessionNextResult::Prompt(_)));
    let open = backend.open_tickets();
    assert_eq!(open.len(), 1);
    assert_eq!(open[0].id, ticket_id);
    assert!(open[0].demand_count >= 2);
    assert_eq!(
        backend
            .oracle_snapshot()
            .stage_snapshot
            .corpus_tickets_enqueued,
        1
    );
    assert!(
        backend
            .oracle_snapshot()
            .stage_snapshot
            .corpus_fallback_serves
            >= 2
    );

    // Close active prompt and advance virtual clock past `ticket_latency_secs`.
    let (r4, _) = backend
        .attempt_submit(&ids.next_id(), rev, "tok_a")
        .unwrap();
    rev = r4;
    backend.advance_clock(600).unwrap();
    assert_eq!(backend.corpus_snapshot_version(), 2);
    assert_eq!(backend.open_tickets().len(), 0);
    assert_eq!(
        backend
            .oracle_snapshot()
            .stage_snapshot
            .corpus_tickets_promoted,
        1
    );

    // Next prompt now hits the promoted `sent.b.01` directly without fallback.
    let (r5, res5) = backend.session_next(&ids.next_id(), rev).unwrap();
    rev = r5;
    match res5 {
        SessionNextResult::Prompt(view) => {
            assert!(!view.corpus_fallback_active);
            assert_eq!(view.context_signature, "ctx:b");
        }
        other => panic!("expected promoted Prompt, got {other:?}"),
    }

    let (r6, fb_b) = backend
        .attempt_submit(&ids.next_id(), rev, "tok_b")
        .unwrap();
    rev = r6;
    assert!(fb_b.completed);

    // Both LPs are now durable (required = 1) -> SessionComplete.
    let (_, done) = backend.session_next(&ids.next_id(), rev).unwrap();
    assert!(matches!(done, SessionNextResult::SessionComplete { .. }));
}

#[test]
fn corpus_backend_reports_misconfigured_empty_corpus_in_frozen_offline() {
    let empty_fx = forced_empty_corpus_misconfig_fixture();
    let mut backend = CorpusSimBackend::from_symbol_fixture(
        empty_fx,
        SimMode::FrozenOffline,
        CorpusSimConfig::default(),
    )
    .unwrap();
    let mut ids = RequestIdGen::new(7);
    let err = backend
        .session_next(&ids.next_id(), SessionRev(0))
        .unwrap_err();
    assert!(matches!(err, RpcError::MisconfiguredEmptyCorpus(_)));
    assert!(backend.open_tickets().is_empty());
}
