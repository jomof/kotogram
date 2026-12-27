//! Integration tests for `kg-sim`.
//!
//! All fixtures are strictly `symbolic_fixture` (`rubric_points = 0`).

use std::cell::RefCell;
use std::rc::Rc;

use kg_sim::blind_learner::{run_blind_learner, BlindLearnerParams};
use kg_sim::clock::{AttendanceRegime, SECONDS_PER_DAY};
use kg_sim::driver::{run_forced_deadlock_repro, run_multi_seed_suite, DEFAULT_SEEDS};
use kg_sim::fixtures::{
    chain_and_tail_fixture, cross_level_smoke_fixture, forced_empty_corpus_misconfig_fixture,
    forced_missing_prereq_fixture,
};
use kg_sim::mock_backend::MockBackend;
use kg_sim::privileged::{run_privileged_coverage, PrivilegedConfig};
use kg_sim::protocol::{
    BlindFeedbackView, BlindPromptView, EvidenceKind, FeedbackKind, LpId, PrivilegedOracle,
    ProfileSummaryView, RequestId, RequestIdGen, RpcError, SessionNextResult, SessionRev,
    SimBackend, SimMode,
};

#[test]
fn privileged_coverage_reaches_all_lps_from_zero_frozen_and_growth() {
    for mode in [SimMode::FrozenOffline, SimMode::CorpusGrowth] {
        let smoke = cross_level_smoke_fixture();
        let mut backend = MockBackend::new(smoke.clone(), mode);
        let cfg = PrivilegedConfig::new(smoke.name, mode, 101);
        let tel = run_privileged_coverage(&mut backend, &cfg);
        assert!(
            tel.completed,
            "expected completion in {mode:?}: {:?}",
            tel.deadlock
        );
        assert!(tel.deadlock.is_none());
        assert_eq!(tel.stages.grammar.reached_lps, tel.stages.grammar.total_lps);
        assert_eq!(tel.stages.vocab.reached_lps, tel.stages.vocab.total_lps);
        assert_eq!(tel.stages.tail.reached_lps, tel.stages.tail.total_lps);
        assert_eq!(tel.stages.grammar.durable_lps, tel.stages.grammar.total_lps);
        assert_eq!(tel.stages.vocab.durable_lps, tel.stages.vocab.total_lps);
        assert_eq!(tel.stages.tail.durable_lps, tel.stages.tail.total_lps);
        assert!(tel.stages.tail.unaided_delayed_transfer_ok >= tel.stages.tail.total_lps as u64);
    }

    // Staged tail items in CorpusGrowth mode MUST enqueue, serve fallback, promote, and complete.
    let staged = chain_and_tail_fixture(true);
    let mut backend = MockBackend::new(staged.clone(), SimMode::CorpusGrowth);
    let cfg = PrivilegedConfig::new(staged.name, SimMode::CorpusGrowth, 202);
    let tel = run_privileged_coverage(&mut backend, &cfg);
    assert!(
        tel.completed,
        "staged corpus growth failed: {:?}",
        tel.deadlock
    );
    assert!(tel.stages.corpus_tickets_enqueued > 0);
    assert_eq!(
        tel.stages.corpus_tickets_enqueued,
        tel.stages.corpus_tickets_promoted
    );
    assert_eq!(tel.stages.tail.durable_lps, tel.stages.tail.total_lps);
    assert!(tel.stages.corpus_fallback_serves > 0);
}

#[test]
fn forced_cycle_deadlock_emits_minimal_reproducer() {
    let tel = run_forced_deadlock_repro(101);
    assert!(!tel.completed);
    let repro = tel.deadlock.expect("expected deadlock reproducer");
    assert_eq!(repro.fixture_name, "forced_cycle_deadlock");
    assert!(repro.reachable_lps.contains(&LpId("root_ok".to_string())));
    assert!(repro.blocked_lps.contains(&LpId("cyc_a".to_string())));
    assert!(repro.blocked_lps.contains(&LpId("cyc_b".to_string())));
    assert!(repro
        .diagnoses
        .iter()
        .any(|d| d.reason == "unsatisfiable_and_or_cycle"));
    assert!(!repro.minimal_commands.is_empty());

    let json = repro.to_json().to_compact_json();
    assert!(json.contains("\"schema\":\"kg-sim-deadlock-repro/v1\""));
    assert!(json.contains("unsatisfiable_and_or_cycle"));
    assert!(json.contains("cyc_a"));
    assert!(json.contains("cyc_b"));
}

#[test]
fn forced_missing_prereq_and_empty_corpus_misconfig_are_distinct() {
    let missing_fx = forced_missing_prereq_fixture();
    let mut b1 = MockBackend::new(missing_fx.clone(), SimMode::FrozenOffline);
    let t1 = run_privileged_coverage(
        &mut b1,
        &PrivilegedConfig::new(missing_fx.name, SimMode::FrozenOffline, 7),
    );
    assert!(!t1.completed);
    let r1 = t1.deadlock.expect("expected missing prereq deadlock");
    assert!(r1.diagnoses.iter().any(|d| d.reason == "missing_prereq"));
    assert!(r1
        .diagnoses
        .iter()
        .any(|d| d.related_lps.contains(&LpId("does_not_exist".to_string()))));

    let empty_fx = forced_empty_corpus_misconfig_fixture();
    let mut b2 = MockBackend::new(empty_fx.clone(), SimMode::FrozenOffline);
    let t2 = run_privileged_coverage(
        &mut b2,
        &PrivilegedConfig::new(empty_fx.name, SimMode::FrozenOffline, 7),
    );
    assert!(!t2.completed);
    let r2 = t2.deadlock.expect("expected empty corpus misconfig");
    assert!(r2.reason.contains("misconfigured_empty_corpus"));
    assert!(r2
        .diagnoses
        .iter()
        .any(|d| d.reason == "empty_corpus_misconfig"));
}

#[test]
fn deterministic_fixed_seed_multi_run_is_byte_identical() {
    let r1 = run_multi_seed_suite(
        DEFAULT_SEEDS,
        &[SimMode::FrozenOffline, SimMode::CorpusGrowth],
    );
    let r2 = run_multi_seed_suite(
        DEFAULT_SEEDS,
        &[SimMode::FrozenOffline, SimMode::CorpusGrowth],
    );
    let j1 = r1.to_json().to_compact_json();
    let j2 = r2.to_json().to_compact_json();
    assert_eq!(
        j1, j2,
        "same fixed seeds must produce byte-identical JSON telemetry"
    );
    assert!(j1.contains("\"fixture_marker\":\"symbolic_fixture\""));
    assert!(j1.contains("\"rubric_points\":0"));
    assert!(j1.contains("NOT empirical evidence"));
    assert_eq!(r1.runs.iter().filter(|r| r.deadlock.is_some()).count(), 0);
}

#[test]
fn blind_learner_models_imperfections_and_stratified_telemetry() {
    let regimes = [
        AttendanceRegime::Regular5m,
        AttendanceRegime::WeekendHeavy,
        AttendanceRegime::MarathonCram,
        AttendanceRegime::Dropout {
            gap_start_day: 6,
            gap_days: 7,
        },
        AttendanceRegime::MixedRealistic,
    ];

    let mut total_typos = 0;
    let mut total_swaps = 0;
    let mut total_forgets = 0;
    let mut total_ctx_penalties = 0;
    let mut total_hints = 0;
    let mut total_give_ups = 0;
    let mut total_weekends = 0;
    let mut total_crams = 0;
    let mut total_dropout_returns = 0;
    let mut total_challenges = 0;

    for (i, regime) in regimes.iter().enumerate() {
        let fx = chain_and_tail_fixture(false);
        let mut backend = MockBackend::new(fx, SimMode::FrozenOffline);
        let params = BlindLearnerParams {
            regime: *regime,
            total_days: 40,
            typo_rate: 0.14,
            confusable_swap_rate: 0.14,
            challenge_unseen_alt_rate: 0.08,
            ..BlindLearnerParams::default()
        };
        let out = run_blind_learner(&mut backend, 900 + i as u64, &params);
        assert!(
            out.completed,
            "blind run failed for regime {regime:?}: {:?}",
            out.error_or_deadlock
        );
        let bb = out.behavior;
        total_typos += bb.typos_injected;
        total_swaps += bb.confusable_swaps_injected;
        total_forgets += bb.forgetting_lapses;
        total_ctx_penalties += bb.context_penalties_triggered;
        total_hints += bb.hints_requested;
        total_give_ups += bb.give_ups;
        total_weekends += bb.weekend_sessions;
        total_crams += bb.cram_sessions;
        total_dropout_returns += bb.dropout_returns;
        total_challenges += bb.challenge_unseen_alt_sent;

        let snap = backend.oracle_snapshot().stage_snapshot;
        assert!(snap.grammar.intro > 0 && snap.vocab.intro > 0);
        assert!(snap.grammar.first_attempt_ok + snap.grammar.first_attempt_err > 0);
    }

    assert!(total_typos > 0, "expected typos to occur");
    assert!(total_swaps > 0, "expected confusable swaps to occur");
    assert!(total_forgets > 0, "expected independent forgetting lapses");
    assert!(
        total_ctx_penalties > 0,
        "expected context dependence penalties"
    );
    assert!(total_hints > 0, "expected hint requests");
    assert!(total_give_ups > 0, "expected give-ups");
    assert!(total_weekends > 0, "expected weekend sessions");
    assert!(total_crams > 0, "expected marathon cram sessions");
    assert!(total_dropout_returns > 0, "expected dropout returns");
    assert!(total_challenges > 0, "expected unseen-alt challenges");
}

#[test]
fn idempotency_duplicate_slot_register_lock_and_retry_laundering_guard() {
    let fx = cross_level_smoke_fixture();
    let mut b = MockBackend::new(fx, SimMode::FrozenOffline);
    let mut ids = RequestIdGen::new(77);

    // 1. Introduce root_a (`symalpha`), submit right answer, replay same request_id.
    let (rev1, next1) = b.session_next(&ids.next_id(), SessionRev(0)).unwrap();
    let SessionNextResult::Prompt(p1) = next1 else {
        panic!("expected intro prompt");
    };
    assert!(p1.is_intro);

    let sub_req = ids.next_id();
    let (rev2, fb1) = b.attempt_submit(&sub_req, rev1, "symalpha").unwrap();
    assert!(fb1.accepted_this_turn && fb1.completed);
    let (rev2_replay, fb1_replay) = b.attempt_submit(&sub_req, rev1, "symalpha").unwrap();
    assert_eq!(rev2, rev2_replay);
    assert_eq!(fb1, fb1_replay);
    assert_eq!(b.oracle_snapshot().stage_snapshot.duplicate_req_replays, 1);

    // Same request_id with different payload must error with IdempotencyConflict.
    assert!(matches!(
        b.attempt_submit(&sub_req, rev1, "different"),
        Err(RpcError::IdempotencyConflict { .. })
    ));

    // Stale session_rev must fail cleanly.
    assert!(matches!(
        b.session_next(&ids.next_id(), rev1),
        Err(RpcError::StaleSessionRev { .. })
    ));

    // 2. Introduce copula (`symdesu`, polite required; alternate `symda` must fail register lock!).
    // Advance past root_b or keep going until we hit `sym_g_copula`.
    let mut rev = rev2;
    let mut hit_copula = false;
    for _ in 0..10 {
        let (nr, res) = b.session_next(&ids.next_id(), rev).unwrap();
        rev = nr;
        if let SessionNextResult::Prompt(p) = res {
            if p.prompt_id == "sent_sym_g_copula_intro" {
                hit_copula = true;
                // Wrong register branch (`symda` vs required `polite` `symdesu`).
                let (nr2, fb_bad) = b.attempt_submit(&ids.next_id(), rev, "symda").unwrap();
                rev = nr2;
                assert!(fb_bad.register_mismatch);
                assert_eq!(fb_bad.evidence_recorded, vec![EvidenceKind::UnaidedError]);
                let err_before = b.oracle_snapshot().stage_snapshot.grammar.first_attempt_err;
                let ok_before = b.oracle_snapshot().stage_snapshot.grammar.first_attempt_ok;

                // Retry with correct `symdesu` must NOT erase UnaidedError or add first_attempt_ok!
                let (nr3, fb_retry) = b.attempt_submit(&ids.next_id(), rev, "symdesu").unwrap();
                rev = nr3;
                assert!(fb_retry.accepted_this_turn && fb_retry.completed);
                assert_eq!(
                    b.oracle_snapshot().stage_snapshot.grammar.first_attempt_err,
                    err_before
                );
                assert_eq!(
                    b.oracle_snapshot().stage_snapshot.grammar.first_attempt_ok,
                    ok_before
                );
                break;
            } else {
                let ans = b.oracle_snapshot().active_optimal_inputs;
                for a in ans {
                    let (nr2, _) = b.attempt_submit(&ids.next_id(), rev, &a).unwrap();
                    rev = nr2;
                }
            }
        }
    }
    assert!(hit_copula, "expected to reach sym_g_copula intro");

    // 3. Test lone fragment rejection and duplicate slot fill no-op on a 2-slot review.
    b.advance_clock(SECONDS_PER_DAY / 2).unwrap();
    let (nr, res) = b.session_next(&ids.next_id(), rev).unwrap();
    rev = nr;
    if let SessionNextResult::Prompt(p) = res {
        if p.slots.len() >= 2 {
            let answers = b.oracle_snapshot().active_optimal_inputs;
            // Lone particle rejected.
            let (nr2, fb_frag) = b.attempt_submit(&ids.next_id(), rev, "wo").unwrap();
            rev = nr2;
            assert!(fb_frag.lone_fragment_rejected);
            // Out-of-order fill of last slot accepted!
            let last = answers.last().unwrap().clone();
            let (nr3, fb_ooo) = b.attempt_submit(&ids.next_id(), rev, &last).unwrap();
            rev = nr3;
            assert!(fb_ooo.accepted_this_turn);
            // Re-submitting same filled slot is a no-op.
            let (_nr4, fb_dup) = b.attempt_submit(&ids.next_id(), rev, &last).unwrap();
            assert!(fb_dup.duplicate_noop);
        }
    }
}

/// Wrapper verifying at runtime that a BlindLearner never sees intro answers on non-intro prompts
/// or receives repair/hint reveals without explicitly requesting them / failing.
struct BarrierAuditProxy<B> {
    inner: B,
    saw_non_intro_examples: Rc<RefCell<bool>>,
    prompt_count: Rc<RefCell<usize>>,
}

impl<B: SimBackend> SimBackend for BarrierAuditProxy<B> {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let out = self.inner.session_next(req_id, expected_rev)?;
        if let SessionNextResult::Prompt(ref p) = out.1 {
            *self.prompt_count.borrow_mut() += 1;
            if !p.is_intro && !p.intro_examples.is_empty() {
                *self.saw_non_intro_examples.borrow_mut() = true;
            }
        }
        Ok(out)
    }
    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.attempt_apply(req_id, expected_rev, input_romaji)
    }
    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner
            .attempt_submit(req_id, expected_rev, input_romaji)
    }
    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.session_hint(req_id, expected_rev)
    }
    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.session_give_up(req_id, expected_rev)
    }
    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        self.inner.session_resume(req_id, expected_rev)
    }
    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.feedback_submit(req_id, expected_rev, kind)
    }
    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        self.inner.profile_summary()
    }
    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        self.inner.advance_clock(new_now_secs)
    }
}

#[test]
fn blind_learner_respects_information_barrier_without_oracle_trait() {
    let saw_leak = Rc::new(RefCell::new(false));
    let count = Rc::new(RefCell::new(0));
    let mut proxy = BarrierAuditProxy {
        inner: MockBackend::new(cross_level_smoke_fixture(), SimMode::FrozenOffline),
        saw_non_intro_examples: Rc::clone(&saw_leak),
        prompt_count: Rc::clone(&count),
    };
    // Note: `BarrierAuditProxy` intentionally does NOT implement `PrivilegedOracle`!
    let out = run_blind_learner(&mut proxy, 1234, &BlindLearnerParams::default());
    assert!(out.completed);
    assert!(*count.borrow() > 0);
    assert!(
        !*saw_leak.borrow(),
        "non-intro prompt leaked intro_examples!"
    );
}

#[test]
fn unused_import_check_blind_prompt_view_has_no_oracle_fields() {
    let fx = cross_level_smoke_fixture();
    let mut b = MockBackend::new(fx, SimMode::FrozenOffline);
    let mut ids = RequestIdGen::new(1);
    let (_, res) = b.session_next(&ids.next_id(), SessionRev(0)).unwrap();
    let SessionNextResult::Prompt(view): SessionNextResult = res else {
        panic!("expected prompt");
    };
    let _: &BlindPromptView = &view;
    assert!(!view.prompt_id.contains("holdout"));
}
