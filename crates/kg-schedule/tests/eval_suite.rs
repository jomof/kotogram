//! Integration tests closing Row 8 frozen subgate gaps:
//! `R8-SRS-11..15` and `R8-ABL-09..13`.
//!
//! All fixtures in this file are `symbolic_fixture` data (0 rubric points) using
//! opaque `sym.*` identifiers and zero human efficacy claims.
//!
//! Note: `crates/kg-schedule/tests/acceptance.rs` is intentionally left untouched
//! because its SHA-256 digest is pinned in `frozen-subgates.json`.

use std::collections::{BTreeMap, BTreeSet};

use fsrs::{DEFAULT_PARAMETERS, FSRS6_DEFAULT_PARAMETERS, ModelVersion, TrainingConfig};
use kg_contracts::{
    ClockTick as ContractClockTick, EvidenceKind as ContractEvidenceKind, EvidenceRecord,
    FixtureKind, JlptBand, LpId, LpKind,
};
use kg_schedule::{
    ChallengeReclassification, ChronologicalDataset, ClockTick, ConfusableEdge,
    ConfusableSiblingState, ConfusableStatus, CostAdrAblationConfig, CuratorResolution,
    DEFAULT_DESIRED_RETENTION, DEFAULT_TIME_SERIES_FOLDS, DebtDampingAblationConfig, DeltaTRegime,
    DependentBundle, DiversityAblationConfig, EvidenceEvent, EvidenceIngestor, EvidenceKind, Fsrs6,
    Fsrs7, GradedAttemptSignals, HardEasyGateConfig, LoggedEvidenceEvent, LpMacroKind,
    MasteryConfig, MasteryObservation, MasteryState, MasteryStatus, PersonalizationConfig,
    PersonalizationTier, ProbedLpInput, RankingConfig, Rating, ReviewObservation, ReviewStage,
    ScheduleError, Scheduler, SentenceCandidate, SentenceComponents, SignaledReviewObservation,
    StabilitySnapshot, TailFairnessCursor, TimeSeriesSplit, blend_parameters, compute_dual_metrics,
    cross_calibration_rmse, evaluate_personalization_decision, evaluate_three_arms,
    fit_personalization_eb, fsrs_upstream_universal_metrics, map_rating_with_hard_easy_gate,
    predict_fsrs_indices, rank_sentence_components, rank_sentences, replay_with_reclassifications,
    run_cost_adr_ablation, run_debt_damping_ablation, run_hard_easy_ablation,
    run_k_diversity_ablation, score_sentence_components, select_intro_sentence_with_tail_fairness,
    shrinkage_alpha,
};

const DAY: i64 = 86_400;

struct SimpleRng(u64);

impl SimpleRng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// Build a deterministic multi-learner, multi-kind, multi-band symbolic dataset
/// simulating FSRS-7 dynamics with a mix of same-day and interday probes.
fn build_synthetic_dataset(
    learners: usize,
    lps_per_learner: usize,
    reviews_per_lp: usize,
    seed: u64,
) -> Vec<ReviewObservation> {
    let mut rng = SimpleRng(seed);
    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let kinds = [
        LpKind::Grammar,
        LpKind::LexemeSense,
        LpKind::MorphologyRule,
        LpKind::RegisterChoice,
    ];
    let bands = [JlptBand::N5, JlptBand::N4, JlptBand::N3, JlptBand::N2];
    let mut out = Vec::new();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let mut seq = 1_u64;

    for l in 0..learners {
        let learner_id = format!("sym.learner.{l:02}");
        for p in 0..lps_per_learner {
            let lp_id = LpId::new(format!("sym.lp.{p:03}")).unwrap();
            let lp_kind = kinds[p % kinds.len()];
            let band = bands[(l + p) % bands.len()];
            let is_rare_tail = p % 5 == 4;
            let mut state = None;
            let mut tick = t0.add_secs((l as i64 * 3_600) + (p as i64 * 900));
            let mut last_tick: Option<ClockTick> = None;

            for r_idx in 0..reviews_per_lp {
                let dt_days = match last_tick {
                    Some(prev) => tick.elapsed_days_since(prev),
                    None => 0.0,
                };
                let prob = match &state {
                    Some(st) => f64::from(f7.current_retrievability(st, dt_days).unwrap()),
                    None => 0.72,
                };
                let rating = if rng.next_f64() < prob {
                    Rating::Good
                } else {
                    Rating::Again
                };
                let res = f7.schedule(state.as_ref(), rating, dt_days, tick).unwrap();
                state = Some(res.state);
                last_tick = Some(tick);

                out.push(ReviewObservation {
                    event_seq: seq,
                    learner_id: learner_id.clone(),
                    lp_id: lp_id.clone(),
                    lp_kind,
                    band,
                    is_rare_tail,
                    tick,
                    rating,
                });
                seq += 1;

                // Mix same-day (2h) and interday (2..10d) gaps.
                let gap = if r_idx == 1 && p % 3 == 0 {
                    2 * 3_600
                } else {
                    (2 + ((r_idx as i64 * 2 + p as i64) % 9)) * DAY
                };
                tick = tick.add_secs(gap);
            }
        }
    }
    out
}

#[test]
fn r8_srs_11_chronological_time_series_split_no_future_leakage() {
    let obs = build_synthetic_dataset(2, 6, 8, 7001);
    let ds = ChronologicalDataset::from_observations(&obs).unwrap();
    assert_eq!(ds.len(), 2 * 6 * 8);

    // Shuffled/out-of-order stream is rejected by strict constructor.
    let mut reversed = obs.clone();
    reversed.reverse();
    assert!(matches!(
        ChronologicalDataset::from_observations_strict_sorted(&reversed),
        Err(ScheduleError::InvalidConfig { .. })
    ));

    // Duplicate event_seq is rejected.
    let mut dup = obs.clone();
    dup[1].event_seq = dup[0].event_seq;
    assert!(matches!(
        ChronologicalDataset::from_observations(&dup),
        Err(ScheduleError::InvalidConfig { .. })
    ));

    // Sorting is deterministic regardless of input permutation.
    let ds_from_rev = ChronologicalDataset::from_observations(&reversed).unwrap();
    assert_eq!(ds, ds_from_rev);

    // 5 expanding-window folds.
    let folds = TimeSeriesSplit::split(&ds, DEFAULT_TIME_SERIES_FOLDS).unwrap();
    assert_eq!(folds.len(), 5);
    let mut prev_train_len = 0;
    let mut covered_test = Vec::new();
    for (idx, fold) in folds.iter().enumerate() {
        assert_eq!(fold.fold_index, idx);
        assert!(fold.train_indices.len() > prev_train_len);
        prev_train_len = fold.train_indices.len();
        fold.verify_no_leakage(&ds).unwrap();
        assert!(
            (fold.train_max_tick, fold.train_max_seq) < (fold.test_min_tick, fold.test_min_seq)
        );
        covered_test.extend_from_slice(&fold.test_indices);

        // Truncated train CardPrefixes must contain zero reviews beyond any train prefix.
        let train_cp = fold.train_card_prefixes(&ds);
        assert_eq!(train_cp.prefixes.len(), fold.train_indices.len());
        let mut expected_max_len: BTreeMap<i64, usize> = BTreeMap::new();
        for &ti in &fold.train_indices {
            let p = ds.prefixes[ti];
            let card_id = ds.cards[p.card_index as usize].card_id;
            expected_max_len
                .entry(card_id)
                .and_modify(|m| *m = (*m).max(p.len as usize))
                .or_insert(p.len as usize);
        }
        for card in &train_cp.cards {
            assert_eq!(card.reviews.len(), expected_max_len[&card.card_id]);
        }
    }
    // Test segments are contiguous and non-overlapping covering [segment_size..total).
    let expected_first_test = ds.len() / 6;
    let expected_covered: Vec<usize> = (expected_first_test..ds.len()).collect();
    assert_eq!(covered_test, expected_covered);

    // Per-learner chronological splits also uphold strict temporal order.
    let by_learner = TimeSeriesSplit::split_by_learner(&ds, 5).unwrap();
    assert_eq!(by_learner.len(), 2);
    for learner_folds in by_learner.values() {
        assert_eq!(learner_folds.len(), 5);
        for f in learner_folds {
            f.verify_no_leakage(&ds).unwrap();
        }
    }
}

#[test]
fn r8_srs_12_calibration_metrics_three_arms_and_upstream_parity() {
    let obs = build_synthetic_dataset(2, 8, 8, 7012);
    let ds = ChronologicalDataset::from_observations(&obs).unwrap();
    let f6 = Fsrs6::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();

    let report_a = evaluate_three_arms(
        &ds,
        DEFAULT_TIME_SERIES_FOLDS,
        &f6,
        &f7,
        FixtureKind::SymbolicFixture,
    )
    .unwrap();
    let report_b = evaluate_three_arms(
        &ds,
        DEFAULT_TIME_SERIES_FOLDS,
        &f6,
        &f7,
        FixtureKind::SymbolicFixture,
    )
    .unwrap();
    assert_eq!(
        report_a, report_b,
        "benchmark must be strictly deterministic"
    );
    assert_eq!(report_a.fixture_kind, FixtureKind::SymbolicFixture);
    assert!(!report_a.contains_human_efficacy_claim);
    assert_eq!(report_a.folds.len(), 5);
    assert_eq!(report_a.pooled.len(), 3);
    assert_eq!(report_a.pairwise_universal_metrics.len(), 3);
    assert!(report_a.fsrs6_vs_fsrs7_upstream_universal.is_some());

    // All metrics are finite and bounded, and all required strata are populated.
    for strat in report_a.pooled.values() {
        for m in [strat.overall.unweighted, strat.overall.recency_weighted] {
            assert!(m.count > 0);
            assert!(m.log_loss.is_finite() && m.log_loss >= 0.0);
            assert!(m.brier.is_finite() && (0.0..=1.0).contains(&m.brier));
            assert!(m.ece_10_quantile.is_finite() && (0.0..=1.0).contains(&m.ece_10_quantile));
            assert!(m.rmse_bins.is_finite() && m.rmse_bins >= 0.0);
        }
        assert_eq!(strat.by_learner.len(), 2);
        assert!(strat.by_lp_kind.contains_key(&LpKind::Grammar));
        assert!(strat.by_lp_kind.contains_key(&LpKind::LexemeSense));
        assert!(strat.by_band.len() >= 2);
        assert!(strat.by_rare_tail.contains_key(&true));
        assert!(strat.by_rare_tail.contains_key(&false));
        assert!(strat.by_delta_t_regime.contains_key(&DeltaTRegime::SameDay));
        assert!(
            strat
                .by_delta_t_regime
                .contains_key(&DeltaTRegime::Interday)
        );
        assert!(
            strat
                .by_review_stage
                .contains_key(&ReviewStage::SubsequentClean)
        );
    }

    // Verify our recency-weighted log_loss & RMSE(bins) match upstream
    // FSRS::evaluate_from_card_prefixes on subsequent (len >= 2) prefixes.
    let sub_indices: Vec<usize> = (0..ds.len()).filter(|&i| ds.prefixes[i].len >= 2).collect();
    let sub_cp = ds.truncated_card_prefixes(&sub_indices);
    let raw_f7 = fsrs::FSRS::new(&DEFAULT_PARAMETERS).unwrap();
    let upstream = raw_f7
        .evaluate_from_card_prefixes(&sub_cp, |_| true)
        .unwrap();
    let preds = predict_fsrs_indices(&raw_f7, &ds, &sub_indices, 0.70).unwrap();
    let meta: Vec<_> = sub_indices.iter().map(|&i| &ds.metadata[i]).collect();
    let ours = compute_dual_metrics(&preds, &meta).unwrap();
    assert!(
        (ours.recency_weighted.log_loss - f64::from(upstream.log_loss)).abs() < 1e-4,
        "log_loss mismatch: ours={} upstream={}",
        ours.recency_weighted.log_loss,
        upstream.log_loss
    );
    assert!(
        (ours.recency_weighted.rmse_bins - f64::from(upstream.rmse_bins)).abs() < 1e-4,
        "rmse_bins mismatch: ours={} upstream={}",
        ours.recency_weighted.rmse_bins,
        upstream.rmse_bins
    );

    // Verify cross_calibration_rmse matches upstream FSRS::universal_metrics.
    let raw_f6 = fsrs::FSRS::new(&FSRS6_DEFAULT_PARAMETERS).unwrap();
    let preds_f6 = predict_fsrs_indices(&raw_f6, &ds, &sub_indices, 0.70).unwrap();
    let labels: Vec<f64> = meta
        .iter()
        .map(|m| if m.recalled { 1.0 } else { 0.0 })
        .collect();
    let (up_67, up_76) = fsrs_upstream_universal_metrics(
        &ds,
        &sub_indices,
        &FSRS6_DEFAULT_PARAMETERS,
        &DEFAULT_PARAMETERS,
    )
    .unwrap();
    let our_67 = cross_calibration_rmse(&preds_f6, &preds, &labels).unwrap();
    let our_76 = cross_calibration_rmse(&preds, &preds_f6, &labels).unwrap();
    assert!((our_67 - f64::from(up_67)).abs() < 1e-4);
    assert!((our_76 - f64::from(up_76)).abs() < 1e-4);
}

#[test]
fn r8_srs_13_empirical_bayes_cold_start_ladder_and_safety_gate() {
    let cfg = PersonalizationConfig::default();
    assert_eq!(shrinkage_alpha(0, &cfg), 0.0);
    assert_eq!(shrinkage_alpha(63, &cfg), 0.0);
    assert_eq!(shrinkage_alpha(64, &cfg), 0.0);
    assert!((shrinkage_alpha(150, &cfg) - (86.0 / 400.0)).abs() < 1e-12);
    assert!((shrinkage_alpha(400, &cfg) - (336.0 / 650.0)).abs() < 1e-12);
    assert!(shrinkage_alpha(5_000, &cfg) > 0.94);

    // Tier 1: N < 64 stays strictly on pooled prior.
    let mut bad_params = DEFAULT_PARAMETERS.to_vec();
    bad_params[2] = 0.05;
    let cold =
        evaluate_personalization_decision(&cfg, 63, &DEFAULT_PARAMETERS, Some(&bad_params), None)
            .unwrap();
    assert_eq!(cold.tier, PersonalizationTier::PooledPrior);
    assert!(!cold.adopted_personalized);
    assert_eq!(cold.adopted_parameters, DEFAULT_PARAMETERS.to_vec());

    // Tier 2: 64 <= N < 400 blends pooled and fitted linearly.
    let mid =
        evaluate_personalization_decision(&cfg, 200, &DEFAULT_PARAMETERS, Some(&bad_params), None)
            .unwrap();
    assert_eq!(mid.tier, PersonalizationTier::Shrinkage);
    assert!(mid.adopted_personalized);
    let expected_mid = blend_parameters(&DEFAULT_PARAMETERS, &bad_params, mid.alpha).unwrap();
    assert_eq!(mid.adopted_parameters, expected_mid);

    // Tier 3: N >= 400 applies the >= 0.002 unweighted holdout log-loss gate.
    let obs = build_synthetic_dataset(1, 10, 8, 7013);
    let ds = ChronologicalDataset::from_observations(&obs).unwrap();
    let holdout: Vec<usize> = (40..ds.len()).collect();

    // Case A: degraded candidate is rejected; pooled prior retained.
    let rejected = evaluate_personalization_decision(
        &cfg,
        500,
        &DEFAULT_PARAMETERS,
        Some(&bad_params),
        Some((&ds, &holdout, 0.72)),
    )
    .unwrap();
    assert_eq!(rejected.tier, PersonalizationTier::FullEmpiricalBayes);
    assert_eq!(rejected.gate_passed, Some(false));
    assert!(!rejected.adopted_personalized);
    assert_eq!(rejected.adopted_parameters, DEFAULT_PARAMETERS.to_vec());

    // Case B: candidate matching data-generating FSRS-7 beats severely miscalibrated pool.
    let mut weak_pool = DEFAULT_PARAMETERS.to_vec();
    weak_pool[2] = 0.05;
    weak_pool[4] = 9.5;
    let accepted = evaluate_personalization_decision(
        &cfg,
        500,
        &weak_pool,
        Some(&DEFAULT_PARAMETERS),
        Some((&ds, &holdout, 0.72)),
    )
    .unwrap();
    assert_eq!(accepted.tier, PersonalizationTier::FullEmpiricalBayes);
    assert!(accepted.holdout_improvement.unwrap() >= 0.002);
    assert_eq!(accepted.gate_passed, Some(true));
    assert!(accepted.adopted_personalized);
    assert_eq!(accepted.adopted_parameters, accepted.blended_parameters);

    // End-to-end offline fitter via CardPrefixes returns PooledPrior below 64 interday probes.
    let small_obs = build_synthetic_dataset(1, 3, 4, 7014);
    let small_ds = ChronologicalDataset::from_observations(&small_obs).unwrap();
    assert!(small_ds.interday_probe_count() < 64);
    let small_dec =
        fit_personalization_eb(&small_ds, ModelVersion::Fsrs7, None, &cfg, None).unwrap();
    assert_eq!(small_dec.tier, PersonalizationTier::PooledPrior);
    assert!(!small_dec.adopted_personalized);

    // End-to-end offline fitter with >= 64 interday probes executes compute_parameters_from_card_prefixes.
    let large_obs = build_synthetic_dataset(1, 14, 7, 7015);
    let large_ds = ChronologicalDataset::from_observations(&large_obs).unwrap();
    assert!(large_ds.interday_probe_count() >= 64);
    let fast_train = TrainingConfig {
        num_epochs: 1,
        ..TrainingConfig::default()
    };
    let fitted_dec = fit_personalization_eb(
        &large_ds,
        ModelVersion::Fsrs7,
        None,
        &PersonalizationConfig {
            require_fsrs_no_outlier_unset: false,
            ..cfg
        },
        Some(fast_train),
    )
    .unwrap();
    assert_eq!(fitted_dec.tier, PersonalizationTier::Shrinkage);
    assert_eq!(fitted_dec.fitted_parameters.as_ref().unwrap().len(), 34);
}

#[test]
fn r8_srs_14_abstain_unseen_alt_replay_reclassification() {
    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let t0 = ClockTick::from_secs(1_700_000_000);

    let log = vec![
        LoggedEvidenceEvent {
            event_seq: 1,
            event: EvidenceEvent {
                opportunity_id: "sym.opp.1".to_string(),
                lp_id: "sym.lp.a".to_string(),
                kind: EvidenceKind::AbstainUnseenAlt,
                tick: t0,
            },
        },
        // Duplicate attempt for same (opp, lp) must remain deduplicated after replay.
        LoggedEvidenceEvent {
            event_seq: 2,
            event: EvidenceEvent {
                opportunity_id: "sym.opp.1".to_string(),
                lp_id: "sym.lp.a".to_string(),
                kind: EvidenceKind::UnaidedError,
                tick: t0.add_secs(5),
            },
        },
        LoggedEvidenceEvent {
            event_seq: 3,
            event: EvidenceEvent {
                opportunity_id: "sym.opp.2".to_string(),
                lp_id: "sym.lp.b".to_string(),
                kind: EvidenceKind::UnaidedError,
                tick: t0.add_secs(100),
            },
        },
        LoggedEvidenceEvent {
            event_seq: 4,
            event: EvidenceEvent {
                opportunity_id: "sym.opp.3".to_string(),
                lp_id: "sym.lp.a".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(4 * DAY),
            },
        },
    ];

    // Pending/no reclassifications: opp.1 is neutral; lp.a only sees 1 review (opp.3).
    let baseline = replay_with_reclassifications(&f7, &log, &[]).unwrap();
    assert_eq!(baseline.rebuilt_lp_ids, BTreeSet::new());
    let rec_a_base = baseline.ingestor.record("sym.lp.a").unwrap();
    assert_eq!(rec_a_base.review_count, 1);
    let rec_b_base = baseline.ingestor.record("sym.lp.b").unwrap().clone();

    // Curator approves opp.1 -> UnaidedCorrect: lp.a rebuilds with 2 reviews and matches
    // direct ingestion of the corrected stream bit-for-bit; lp.b is untouched.
    let approved = replay_with_reclassifications(
        &f7,
        &log,
        &[ChallengeReclassification {
            opportunity_id: "sym.opp.1".to_string(),
            lp_id: "sym.lp.a".to_string(),
            resolution: CuratorResolution::ApprovedTargetUnaided,
            decided_at_seq: 10,
        }],
    )
    .unwrap();
    assert_eq!(
        approved.rebuilt_lp_ids,
        BTreeSet::from(["sym.lp.a".to_string()])
    );
    let rec_a_approved = approved.ingestor.record("sym.lp.a").unwrap();
    assert_eq!(rec_a_approved.review_count, 2);
    assert_eq!(rec_a_approved.unaided_correct_count, 2);
    assert_eq!(rec_a_approved.unaided_error_count, 0);
    assert_eq!(approved.ingestor.record("sym.lp.b").unwrap(), &rec_b_base);

    let mut direct = EvidenceIngestor::new();
    direct
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.1".to_string(),
                lp_id: "sym.lp.a".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0,
            },
        )
        .unwrap();
    direct
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.3".to_string(),
                lp_id: "sym.lp.a".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(4 * DAY),
            },
        )
        .unwrap();
    assert_eq!(rec_a_approved, direct.record("sym.lp.a").unwrap());

    // Curator approves opp.1 as bypassed -> ExposedOnly: no extra SRS review added.
    let bypassed = replay_with_reclassifications(
        &f7,
        &log,
        &[ChallengeReclassification {
            opportunity_id: "sym.opp.1".to_string(),
            lp_id: "sym.lp.a".to_string(),
            resolution: CuratorResolution::ApprovedTargetBypassed,
            decided_at_seq: 11,
        }],
    )
    .unwrap();
    assert_eq!(
        bypassed.ingestor.seen_kind("sym.opp.1", "sym.lp.a"),
        Some(EvidenceKind::ExposedOnly)
    );
    assert_eq!(bypassed.ingestor.record("sym.lp.a").unwrap(), rec_a_base);

    // Attempting to reclassify UnaidedError or missing key is strictly rejected.
    let err_non_abstain = replay_with_reclassifications(
        &f7,
        &log,
        &[ChallengeReclassification {
            opportunity_id: "sym.opp.2".to_string(),
            lp_id: "sym.lp.b".to_string(),
            resolution: CuratorResolution::ApprovedTargetUnaided,
            decided_at_seq: 12,
        }],
    );
    assert!(matches!(
        err_non_abstain,
        Err(ScheduleError::InvalidReclassification { .. })
    ));

    let err_missing = replay_with_reclassifications(
        &f7,
        &log,
        &[ChallengeReclassification {
            opportunity_id: "sym.opp.999".to_string(),
            lp_id: "sym.lp.a".to_string(),
            resolution: CuratorResolution::ApprovedTargetUnaided,
            decided_at_seq: 12,
        }],
    );
    assert!(matches!(
        err_missing,
        Err(ScheduleError::InvalidReclassification { .. })
    ));

    // Reversed log + superseded PendingOrRejected -> ApprovedTargetUnaided gives identical state.
    let mut rev_log = log.clone();
    rev_log.reverse();
    let superseded = replay_with_reclassifications(
        &f7,
        &rev_log,
        &[
            ChallengeReclassification {
                opportunity_id: "sym.opp.1".to_string(),
                lp_id: "sym.lp.a".to_string(),
                resolution: CuratorResolution::PendingOrRejected,
                decided_at_seq: 5,
            },
            ChallengeReclassification {
                opportunity_id: "sym.opp.1".to_string(),
                lp_id: "sym.lp.a".to_string(),
                resolution: CuratorResolution::ApprovedTargetUnaided,
                decided_at_seq: 10,
            },
        ],
    )
    .unwrap();
    assert_eq!(superseded.ingestor, approved.ingestor);
}

#[test]
fn r8_srs_15_kg_contracts_type_alignment_and_wire_parity() {
    // Bijection, updates_srs parity, and JSON wire parity for all 6 EvidenceKind variants.
    assert_eq!(EvidenceKind::ALL.len(), ContractEvidenceKind::ALL.len());
    for (local, contract) in EvidenceKind::ALL
        .iter()
        .copied()
        .zip(ContractEvidenceKind::ALL.iter().copied())
    {
        assert_eq!(ContractEvidenceKind::from(local), contract);
        assert_eq!(EvidenceKind::from(contract), local);
        assert_eq!(local, contract);
        assert_eq!(contract, local);
        assert_eq!(local.updates_memory(), contract.updates_srs());
        assert_eq!(local.updates_srs(), contract.updates_srs());
        assert_eq!(
            serde_json::to_string(&local).unwrap(),
            serde_json::to_string(&contract).unwrap()
        );
    }

    // Explicit ClockTick ms <-> s conversions.
    let c_tick = ContractClockTick(1_700_000_123_999);
    let s_tick = ClockTick::from(c_tick);
    assert_eq!(s_tick.as_secs(), 1_700_000_123);
    assert_eq!(
        ContractClockTick::from(s_tick).as_millis(),
        1_700_000_123_000
    );
    assert_eq!(ClockTick::from(ContractClockTick(-1)).as_secs(), -1);

    // LpKind -> LpMacroKind partition (§6.1).
    for g in [
        LpKind::Grammar,
        LpKind::MorphologyRule,
        LpKind::LexicalException,
        LpKind::RegisterChoice,
        LpKind::Discourse,
    ] {
        assert_eq!(LpMacroKind::from(g), LpMacroKind::Grammar);
    }
    for v in [
        LpKind::LexemeSense,
        LpKind::Collocation,
        LpKind::Orthography,
    ] {
        assert_eq!(LpMacroKind::from(v), LpMacroKind::Vocabulary);
    }

    // EvidenceRecord round-trip and direct ingestion via LpId.
    let lp = LpId::new("sym.lp.contract.1").unwrap();
    let rec = EvidenceRecord {
        lp_id: lp.clone(),
        kind: ContractEvidenceKind::UnaidedCorrect,
        slot_id: Some("slot.0".to_string()),
        tick_ms: 1_700_000_000_500,
    };
    let ev = EvidenceEvent::from_contract_record("sym.opp.c1", &rec);
    assert_eq!(ev.tick.as_secs(), 1_700_000_000);
    let back = ev
        .to_contract_record_with_slot(Some("slot.0".to_string()))
        .unwrap();
    assert_eq!(back.lp_id, lp);
    assert_eq!(back.kind, ContractEvidenceKind::UnaidedCorrect);
    assert_eq!(back.tick_ms, 1_700_000_000_000);

    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let mut ingestor = EvidenceIngestor::new();
    ingestor
        .ingest_contract_record(&f7, "sym.opp.c1", &rec)
        .unwrap();
    let stored = ingestor.record_by_lp(&lp).unwrap();
    assert_eq!(stored.review_count, 1);
    assert_eq!(stored.unaided_correct_count, 1);

    // Invalid empty lp_id fails contract validation on export.
    let invalid = EvidenceEvent {
        opportunity_id: "sym.opp.bad".to_string(),
        lp_id: "   ".to_string(),
        kind: EvidenceKind::Unobserved,
        tick: ClockTick::from_secs(0),
    };
    assert!(invalid.to_contract_record().is_err());
}

#[test]
fn r8_abl_09_marginal_utility_ranker_spec_table_and_tier4_relaxation() {
    let cfg = RankingConfig::default();
    let t0 = ClockTick::from_secs(1_700_000_000);

    // Exact worked table from docs/spec/srs-scheduler.md §5.2.
    let mk = |id: &str,
              du: f64,
              unlock: f64,
              interf: f64,
              dcost: f64,
              secs: f64,
              is_tail: bool,
              is_intro: bool| SentenceComponents {
        sentence_id: id.to_string(),
        anchor_lp_id: format!("sym.anchor.{id}"),
        delta_u: du,
        unlock,
        interf,
        delta_cost_min: dcost,
        expected_active_secs: secs,
        max_wait_age_secs: 0,
        is_contrast_drill: false,
        is_tail,
        is_new_intro: is_intro,
        macro_kind: LpMacroKind::Grammar,
        unlocked_at: t0,
    };

    let table = vec![
        mk(
            "S_intro_tail_reserved",
            0.12,
            0.05,
            0.00,
            0.30,
            26.0,
            true,
            true,
        ),
        mk(
            "S_review_anchor_confusable",
            0.44,
            0.00,
            0.35,
            0.05,
            16.0,
            false,
            false,
        ),
        mk(
            "S_intro_high_unlock",
            0.55,
            0.80,
            0.00,
            0.35,
            28.0,
            false,
            true,
        ),
        mk(
            "S_review_anchor_only",
            0.24,
            0.00,
            0.00,
            0.02,
            9.0,
            false,
            false,
        ),
        mk(
            "S_review_anchor_plus_2due",
            0.42,
            0.00,
            0.02,
            0.04,
            14.0,
            false,
            false,
        ),
    ];

    let ranked = rank_sentence_components(&cfg, &table).unwrap();
    let expected = [
        ("S_review_anchor_plus_2due", 0.4080, 0.029143, 104.91),
        ("S_review_anchor_only", 0.2370, 0.026333, 94.80),
        ("S_intro_high_unlock", 0.6975, 0.024911, 89.68),
        ("S_review_anchor_confusable", 0.3275, 0.020469, 73.69),
        ("S_intro_tail_reserved", 0.0875, 0.003365, 12.12),
    ];
    for (got, (exp_id, exp_num, exp_score, exp_hr)) in ranked.iter().zip(expected.iter()) {
        assert_eq!(got.sentence_id, *exp_id);
        assert!(
            (got.numerator - exp_num).abs() < 1e-6,
            "{exp_id} num={}",
            got.numerator
        );
        assert!(
            (got.score_per_sec - exp_score).abs() < 1e-5,
            "{exp_id} score={}",
            got.score_per_sec
        );
        assert!(
            (got.equivalent_per_hour - exp_hr).abs() < 0.02,
            "{exp_id} hr={}",
            got.equivalent_per_hour
        );
    }

    // Reversing input produces identical deterministic order, including tie-breaks.
    let mut reversed = table.clone();
    reversed.reverse();
    assert_eq!(rank_sentence_components(&cfg, &reversed).unwrap(), ranked);

    let mut tie_a = mk("S_z", 0.30, 0.0, 0.0, 0.0, 10.0, false, false);
    tie_a.anchor_lp_id = "sym.lp.a".to_string();
    tie_a.max_wait_age_secs = 500;
    let mut tie_b = mk("S_a", 0.30, 0.0, 0.0, 0.0, 10.0, false, false);
    tie_b.anchor_lp_id = "sym.lp.a".to_string();
    tie_b.max_wait_age_secs = 500;
    let mut tie_c = mk("S_older", 0.30, 0.0, 0.0, 0.0, 10.0, false, false);
    tie_c.anchor_lp_id = "sym.lp.z".to_string();
    tie_c.max_wait_age_secs = 900;
    let tied = rank_sentence_components(&cfg, &[tie_a, tie_c, tie_b]).unwrap();
    assert_eq!(
        tied.iter()
            .map(|s| s.sentence_id.as_str())
            .collect::<Vec<_>>(),
        vec!["S_older", "S_a", "S_z"]
    );

    // Tier-4 contrast drill sets gamma_i = 0.0, raising confusable sentence score.
    let mut contrast = mk("S_contrast", 0.44, 0.0, 0.35, 0.05, 16.0, false, false);
    contrast.is_contrast_drill = true;
    let scored_contrast = score_sentence_components(&cfg, &contrast).unwrap();
    assert_eq!(scored_contrast.effective_gamma_interf, 0.0);
    assert!((scored_contrast.numerator - 0.4325).abs() < 1e-9);

    // Scheduler-backed rank_sentences rejects Tier-4 contrast drill if neither member
    // has >= 2 delayed unaided_corrects, and succeeds once one member does.
    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let edges = vec![ConfusableEdge {
        source_lp_id: "sym.lp.x".to_string(),
        sibling_lp_id: "sym.lp.y".to_string(),
        weight: 0.35,
    }];
    let siblings = BTreeMap::from([(
        "sym.lp.y".to_string(),
        ConfusableSiblingState {
            status: ConfusableStatus::New,
            last_seen_at: Some(t0.add_secs(-3_600)),
            delayed_unaided_correct: 0,
        },
    )]);
    let cand_ineligible = SentenceCandidate {
        sentence_id: "sym.s.1".to_string(),
        anchor_lp_id: "sym.lp.x".to_string(),
        probed_lps: vec![ProbedLpInput {
            lp_id: "sym.lp.x".to_string(),
            u_freq: 1.0,
            state: None,
            last_review_at: None,
            is_missing_or_rusty_prereq: true,
            dependents: vec![DependentBundle {
                dependent_lp_id: "sym.lp.dep".to_string(),
                dependent_utility: 1.0,
                remaining_in_bundle: 2,
            }],
            wait_age_secs: 600,
            delayed_unaided_correct: 1,
        }],
        mora_count: 10,
        open_slot_count: 2,
        is_new_intro: true,
        is_contrast_drill: true,
        is_tail: false,
        macro_kind: LpMacroKind::Grammar,
        unlocked_at: t0,
    };
    assert!(
        rank_sentences(
            &f7,
            &cfg,
            std::slice::from_ref(&cand_ineligible),
            &edges,
            &siblings,
            1.0,
            t0
        )
        .is_err()
    );
    let mut cand_ok = cand_ineligible;
    cand_ok.probed_lps[0].delayed_unaided_correct = 2;
    let ranked_ok = rank_sentences(&f7, &cfg, &[cand_ok], &edges, &siblings, 1.0, t0).unwrap();
    assert_eq!(ranked_ok[0].effective_gamma_interf, 0.0);
    assert!((ranked_ok[0].unlock - 0.25).abs() < 1e-12);
    assert!((ranked_ok[0].interf - 0.35).abs() < 1e-12);

    // Tail fairness reservation overrides greedy winner when deficit reaches 1.0.
    let intros = vec![
        mk(
            "S_intro_high_unlock",
            0.55,
            0.80,
            0.00,
            0.35,
            28.0,
            false,
            true,
        ),
        mk(
            "S_intro_tail_reserved",
            0.12,
            0.05,
            0.00,
            0.30,
            26.0,
            true,
            true,
        ),
    ];
    let picked = select_intro_sentence_with_tail_fairness(
        &cfg,
        &intros,
        TailFairnessCursor {
            deficit: 0.90,
            last_kind: None,
        },
        t0,
    )
    .unwrap()
    .unwrap();
    assert!(picked.tail_reserved);
    assert_eq!(picked.chosen.sentence_id, "S_intro_tail_reserved");
}

#[test]
fn r8_abl_10_durable_mastery_and_rusty_soft_demotion() {
    let cfg = MasteryConfig::default();
    let t0 = ClockTick::from_secs(1_700_000_000);

    // Same-day cramming with high instantaneous R = 0.99 must stay Learning.
    let mut crammed = MasteryState::new();
    for i in 0..5 {
        let status = crammed
            .record(
                &cfg,
                &MasteryObservation {
                    opportunity_id: format!("sym.cram.{i}"),
                    context_id: "sym.ctx.1".to_string(),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick: t0.add_secs(i * 600),
                    delta_t_secs: if i == 0 { 0 } else { 600 },
                },
                StabilitySnapshot::Fsrs {
                    s90_days: 5.0,
                    instantaneous_r: 0.99,
                },
            )
            .unwrap();
        assert_eq!(status, MasteryStatus::Learning);
    }
    assert!(!crammed.ever_achieved_durable);

    // Full durable mastery promotion requires all 4 gates:
    // >=3 unaided_correct, >=2 distinct non-intro contexts (>=1 delayed),
    // span >= 14d with >=7d delayed, s90 >= 14d.
    let mut state = MasteryState::new();
    // Intro context does NOT count toward distinct non-intro contexts.
    state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.1".to_string(),
                context_id: "sym.ctx.intro".to_string(),
                is_intro_context: true,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0,
                delta_t_secs: 0,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 4.0,
                instantaneous_r: 0.95,
            },
        )
        .unwrap();
    assert_eq!(state.distinct_non_intro_contexts.len(), 0);

    // Second correct in ctx.a at day 6 (not yet >= 7d delayed, only 1 non-intro ctx).
    state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.2".to_string(),
                context_id: "sym.ctx.a".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(6 * DAY),
                delta_t_secs: 6 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 15.0,
                instantaneous_r: 0.92,
            },
        )
        .unwrap();
    assert_eq!(state.status, MasteryStatus::Learning);

    // Third correct at day 14 in same ctx.a (span=14d, delayed=8d, s90=20d) — still only 1 ctx!
    state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.3".to_string(),
                context_id: "sym.ctx.a".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(14 * DAY),
                delta_t_secs: 8 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 20.0,
                instantaneous_r: 0.91,
            },
        )
        .unwrap();
    assert_eq!(state.status, MasteryStatus::Learning);

    // Fourth correct at day 22 in ctx.b with low s90=10d — still Learning.
    state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.4".to_string(),
                context_id: "sym.ctx.b".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(22 * DAY),
                delta_t_secs: 8 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 10.0,
                instantaneous_r: 0.96,
            },
        )
        .unwrap();
    assert_eq!(state.status, MasteryStatus::Learning);

    // Fifth correct at day 30 in ctx.b with s90=18d — promotes to Durable!
    let promoted = state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.5".to_string(),
                context_id: "sym.ctx.b".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(30 * DAY),
                delta_t_secs: 8 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 18.0,
                instantaneous_r: 0.89,
            },
        )
        .unwrap();
    assert_eq!(promoted, MasteryStatus::Durable);
    assert!(state.ever_achieved_durable);

    // 1st delayed lapse stays Durable (even after a same-day correct repair!).
    state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.lapse1".to_string(),
                context_id: "sym.ctx.a".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedError,
                tick: t0.add_secs(40 * DAY),
                delta_t_secs: 10 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 2.0,
                instantaneous_r: 0.50,
            },
        )
        .unwrap();
    assert_eq!(state.status, MasteryStatus::Durable);
    assert_eq!(state.consecutive_delayed_lapses, 1);

    // Same-day correct repair does NOT erase the delayed lapse streak.
    state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.repair".to_string(),
                context_id: "sym.ctx.a".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(40 * DAY + 600),
                delta_t_secs: 600,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 3.0,
                instantaneous_r: 0.80,
            },
        )
        .unwrap();
    assert_eq!(state.consecutive_delayed_lapses, 1);

    // 2nd consecutive delayed lapse demotes Durable -> Rusty without losing ever_achieved_durable.
    let demoted = state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.lapse2".to_string(),
                context_id: "sym.ctx.b".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedError,
                tick: t0.add_secs(43 * DAY),
                delta_t_secs: 3 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 1.0,
                instantaneous_r: 0.45,
            },
        )
        .unwrap();
    assert_eq!(demoted, MasteryStatus::Rusty);
    assert!(state.ever_achieved_durable);

    // Short delayed correct (3d < 7d) does NOT restore Rusty.
    let still_rusty = state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.short".to_string(),
                context_id: "sym.ctx.a".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(46 * DAY),
                delta_t_secs: 3 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 6.0,
                instantaneous_r: 0.85,
            },
        )
        .unwrap();
    assert_eq!(still_rusty, MasteryStatus::Rusty);

    // Single delayed correct at delta_t >= 7d restores Durable.
    let restored = state
        .record(
            &cfg,
            &MasteryObservation {
                opportunity_id: "sym.m.restore".to_string(),
                context_id: "sym.ctx.b".to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(54 * DAY),
                delta_t_secs: 8 * DAY,
            },
            StabilitySnapshot::Fsrs {
                s90_days: 12.0,
                instantaneous_r: 0.88,
            },
        )
        .unwrap();
    assert_eq!(restored, MasteryStatus::Durable);
    assert_eq!(state.consecutive_delayed_lapses, 0);

    // ControlExpanding arm box >= 3 threshold works equivalently.
    let mut ctrl = MasteryState::new();
    for (i, (day, dt, ctx)) in [(0, 0, "sym.c.1"), (6, 6, "sym.c.2"), (14, 8, "sym.c.2")]
        .into_iter()
        .enumerate()
    {
        ctrl.record(
            &cfg,
            &MasteryObservation {
                opportunity_id: format!("sym.cm.{i}"),
                context_id: ctx.to_string(),
                is_intro_context: false,
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0.add_secs(day * DAY),
                delta_t_secs: dt * DAY,
            },
            StabilitySnapshot::ControlExpanding {
                box_index: if i < 2 { 2 } else { 3 },
                instantaneous_r: 0.90,
            },
        )
        .unwrap();
    }
    assert_eq!(ctrl.status, MasteryStatus::Durable);
}

#[test]
fn r8_abl_11_cost_adr_policy_vs_fixed_dr_ablation() {
    let cfg = CostAdrAblationConfig {
        deck_size: 40,
        learn_span_days: 40,
        max_cost_per_day: 600.0,
        cost_weights: vec![4.0, 32.0],
        baseline_desired_retentions: vec![0.80, 0.90],
        seed: 42,
        coefficients: None,
    };
    let r1 = run_cost_adr_ablation(&cfg, FixtureKind::SymbolicFixture).unwrap();
    let r2 = run_cost_adr_ablation(&cfg, FixtureKind::SymbolicFixture).unwrap();
    assert_eq!(r1, r2, "CostAdrPolicy ablation must be deterministic");
    assert!(!r1.contains_human_efficacy_claim);
    assert_eq!(r1.fixture_kind, FixtureKind::SymbolicFixture);

    for cmp in [&r1.fsrs6_comparison, &r1.fsrs7_comparison] {
        assert_eq!(cmp.policy_version, fsrs::COST_ADR_POLICY_VERSION);
        assert!(cmp.baseline_hypervolume.is_finite());
        assert!(cmp.adr_hypervolume.is_finite());
        assert!(cmp.hypervolume_delta.is_finite());
        assert!(
            ((cmp.adr_hypervolume - cmp.baseline_hypervolume) - cmp.hypervolume_delta).abs() < 1e-4
        );
        assert_eq!(cmp.fixed_dr_points.len(), 2);
        assert_eq!(cmp.adr_points.len(), 2);
        assert!(
            (cmp.retention_low_difficulty - cmp.retention_high_difficulty).abs() > 1e-4,
            "CostAdrPolicy should adapt retention across (S, D) states"
        );
    }

    // Invalid coefficient count is rejected.
    let bad = CostAdrAblationConfig {
        coefficients: Some(vec![0.0; 3]),
        ..cfg
    };
    assert!(run_cost_adr_ablation(&bad, FixtureKind::SymbolicFixture).is_err());
}

#[test]
fn r8_abl_12_k_diversity_and_debt_damping_on_vs_off_ablations() {
    // K = 2 vs 4 vs 6 with total reviews held fixed.
    let div_cfg = DiversityAblationConfig::default();
    let d1 = run_k_diversity_ablation(&div_cfg, FixtureKind::SymbolicFixture).unwrap();
    let d2 = run_k_diversity_ablation(&div_cfg, FixtureKind::SymbolicFixture).unwrap();
    assert_eq!(d1, d2);
    assert!(!d1.contains_human_efficacy_claim);
    assert_eq!(d1.seed_count, 5);

    let k2 = d1.by_k[&2];
    let k4 = d1.by_k[&4];
    let k6 = d1.by_k[&6];
    assert_eq!(k2.total_reviews_per_seed, k4.total_reviews_per_seed);
    assert_eq!(k4.total_reviews_per_seed, k6.total_reviews_per_seed);
    assert!((k2.mean_distinct_contexts_seen - 2.0).abs() < 1e-9);
    assert!((k4.mean_distinct_contexts_seen - 4.0).abs() < 1e-9);
    assert!((k6.mean_distinct_contexts_seen - 6.0).abs() < 1e-9);
    assert!(k2.context_repeat_rate > k4.context_repeat_rate);
    assert!(k4.context_repeat_rate > k6.context_repeat_rate);
    assert!(d1.transfer_recall_deltas[&(4, 2)] > 0.0);
    assert!(d1.transfer_recall_deltas[&(6, 4)] > 0.0);
    assert!(d1.transfer_recall_deltas[&(6, 2)] > 0.0);

    // Debt-damping / novelty-cap ON vs OFF under a lapse spike.
    let debt_cfg = DebtDampingAblationConfig::default();
    let b1 = run_debt_damping_ablation(&debt_cfg, FixtureKind::SymbolicFixture).unwrap();
    let b2 = run_debt_damping_ablation(&debt_cfg, FixtureKind::SymbolicFixture).unwrap();
    assert_eq!(b1, b2);
    assert!(!b1.contains_human_efficacy_claim);
    assert_eq!(b1.seed_count, 5);
    assert!(b1.damping_on.damping_enabled);
    assert!(!b1.damping_off.damping_enabled);
    assert!(
        b1.peak_debt_reduction_min > 0.0,
        "expected debt damping ON to reduce peak 7d debt (on={}, off={})",
        b1.damping_on.mean_peak_7d_debt_min,
        b1.damping_off.mean_peak_7d_debt_min
    );
    assert!(
        b1.damping_on.mean_total_new_introduced < b1.damping_off.mean_total_new_introduced,
        "expected damping ON to cap runaway new intros (on={}, off={})",
        b1.damping_on.mean_total_new_introduced,
        b1.damping_off.mean_total_new_introduced
    );
    assert!(
        b1.overdue_lp_days_reduction > 0.0,
        "expected damping ON to reduce overdue LP-days (on={}, off={})",
        b1.damping_on.mean_total_overdue_lp_days,
        b1.damping_off.mean_total_overdue_lp_days
    );

    // Direct lapse-spike isolation: high initial lapse rate (0.34 > lambda_stop=0.30)
    // pauses new intros immediately when damping is ON, while OFF keeps introducing.
    let spike_cfg = DebtDampingAblationConfig {
        days: 10,
        daily_budget_min: 30.0,
        lapse_spike_start_day: 0,
        lapse_spike_end_day: 9,
        lapse_spike_penalty: 0.45,
        initial_lapse_ewma: 0.34,
        ..debt_cfg
    };
    let spike = run_debt_damping_ablation(&spike_cfg, FixtureKind::SymbolicFixture).unwrap();
    assert_eq!(spike.damping_on.mean_lapse_spike_new_introduced, 0.0);
    assert!(
        spike.damping_off.mean_lapse_spike_new_introduced > 0.0,
        "expected damping OFF to keep introducing during lapse spike"
    );
    assert!(spike.spike_intro_reduction > 0.0);
}

#[test]
fn r8_abl_13_hard_easy_off_by_default_and_holdout_ablation_gate() {
    let default_cfg = HardEasyGateConfig::default();
    assert!(
        !default_cfg.enabled,
        "Hard/Easy ratings must be OFF by default"
    );

    // When disabled, every correct attempt maps to Good and incorrect to Again.
    assert_eq!(
        map_rating_with_hard_easy_gate(
            GradedAttemptSignals {
                is_correct: true,
                typo_repaired_within_secs: Some(0.5),
                z_rt: Some(-2.0),
            },
            &default_cfg,
        ),
        Rating::Good
    );
    assert_eq!(
        map_rating_with_hard_easy_gate(
            GradedAttemptSignals {
                is_correct: false,
                typo_repaired_within_secs: None,
                z_rt: Some(-3.0),
            },
            &default_cfg,
        ),
        Rating::Again
    );

    // When enabled, typo-repaired <= 2.0s -> Hard, fast z_rt < -1.0 -> Easy, incorrect -> Again.
    let enabled_cfg = HardEasyGateConfig {
        enabled: true,
        ..default_cfg
    };
    assert_eq!(
        map_rating_with_hard_easy_gate(
            GradedAttemptSignals {
                is_correct: true,
                typo_repaired_within_secs: Some(1.5),
                z_rt: Some(-2.5),
            },
            &enabled_cfg,
        ),
        Rating::Hard
    );
    assert_eq!(
        map_rating_with_hard_easy_gate(
            GradedAttemptSignals {
                is_correct: true,
                typo_repaired_within_secs: Some(3.0),
                z_rt: Some(-1.2),
            },
            &enabled_cfg,
        ),
        Rating::Easy
    );
    assert_eq!(
        map_rating_with_hard_easy_gate(
            GradedAttemptSignals {
                is_correct: true,
                typo_repaired_within_secs: None,
                z_rt: Some(-0.5),
            },
            &enabled_cfg,
        ),
        Rating::Good
    );
    assert_eq!(
        map_rating_with_hard_easy_gate(
            GradedAttemptSignals {
                is_correct: false,
                typo_repaired_within_secs: Some(0.5),
                z_rt: Some(-2.5),
            },
            &enabled_cfg,
        ),
        Rating::Again
    );

    // Noisy/anti-correlated Hard/Easy signals must FAIL the holdout gate (stay OFF).
    let base_obs = build_synthetic_dataset(2, 8, 7, 7099);
    let signaled: Vec<SignaledReviewObservation> = base_obs
        .iter()
        .enumerate()
        .map(|(idx, obs)| {
            let is_correct = obs.rating != Rating::Again;
            SignaledReviewObservation {
                base: obs.clone(),
                signals: GradedAttemptSignals {
                    is_correct,
                    typo_repaired_within_secs: if is_correct && idx % 5 == 0 {
                        Some(0.8)
                    } else {
                        None
                    },
                    z_rt: if is_correct && idx % 5 == 1 {
                        Some(-1.8)
                    } else {
                        Some(0.1)
                    },
                },
            }
        })
        .collect();

    let strict_gate = run_hard_easy_ablation(
        &signaled,
        ModelVersion::Fsrs7,
        DEFAULT_TIME_SERIES_FOLDS,
        &HardEasyGateConfig {
            min_log_loss_improvement: 0.05,
            ..default_cfg
        },
        FixtureKind::SymbolicFixture,
    )
    .unwrap();
    let strict_gate_2 = run_hard_easy_ablation(
        &signaled,
        ModelVersion::Fsrs7,
        DEFAULT_TIME_SERIES_FOLDS,
        &HardEasyGateConfig {
            min_log_loss_improvement: 0.05,
            ..default_cfg
        },
        FixtureKind::SymbolicFixture,
    )
    .unwrap();
    assert_eq!(strict_gate, strict_gate_2);
    assert!(!strict_gate.contains_human_efficacy_claim);
    assert!(strict_gate.hard_count > 0);
    assert!(strict_gate.easy_count > 0);
    assert!(strict_gate.binary_holdout_log_loss.is_finite());
    assert!(strict_gate.graded_holdout_log_loss.is_finite());
    assert!(
        ((strict_gate.binary_holdout_log_loss - strict_gate.graded_holdout_log_loss)
            - strict_gate.log_loss_improvement)
            .abs()
            < 1e-12
    );
    assert!(!strict_gate.gate_passed);
    assert!(!strict_gate.recommended_enabled);

    // Informative Hard/Easy signals generated from true FSRS-7 Hard/Easy dynamics
    // pass the default positive >= 0.002 holdout log-loss gate.
    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let mut rng = SimpleRng(8888);
    let t0 = ClockTick::from_secs(1_700_000_000);
    let mut seq = 1_u64;
    let mut informative = Vec::new();
    for p in 0..80_usize {
        let is_easy = p % 2 == 0;
        let lp_id = LpId::new(format!("sym.he.{p:03}")).unwrap();
        let mut state = None;
        let mut tick = t0.add_secs(p as i64 * 600);
        let mut last_tick: Option<ClockTick> = None;
        for r in 0..5_usize {
            let dt_days = match last_tick {
                Some(prev) => tick.elapsed_days_since(prev),
                None => 0.0,
            };
            let ok = if r == 0 {
                true
            } else {
                let prob = f64::from(
                    f7.current_retrievability(state.as_ref().unwrap(), dt_days)
                        .unwrap(),
                );
                rng.next_f64() < prob
            };
            let (rating, signals) = if ok {
                let rated = if is_easy { Rating::Easy } else { Rating::Hard };
                (
                    rated,
                    GradedAttemptSignals {
                        is_correct: true,
                        typo_repaired_within_secs: if is_easy { None } else { Some(0.7) },
                        z_rt: if is_easy { Some(-2.0) } else { Some(0.5) },
                    },
                )
            } else {
                (
                    Rating::Again,
                    GradedAttemptSignals {
                        is_correct: false,
                        typo_repaired_within_secs: None,
                        z_rt: Some(0.0),
                    },
                )
            };
            let res = f7.schedule(state.as_ref(), rating, dt_days, tick).unwrap();
            state = Some(res.state);
            last_tick = Some(tick);
            informative.push(SignaledReviewObservation {
                base: ReviewObservation {
                    event_seq: seq,
                    learner_id: "sym.learner.he".to_string(),
                    lp_id: lp_id.clone(),
                    lp_kind: LpKind::Grammar,
                    band: JlptBand::N5,
                    is_rare_tail: false,
                    tick,
                    rating,
                },
                signals,
            });
            seq += 1;
            tick = tick.add_secs(10 * DAY);
        }
    }
    let inf_report = run_hard_easy_ablation(
        &informative,
        ModelVersion::Fsrs7,
        DEFAULT_TIME_SERIES_FOLDS,
        &default_cfg,
        FixtureKind::SymbolicFixture,
    )
    .unwrap();
    assert!(
        inf_report.log_loss_improvement >= default_cfg.min_log_loss_improvement,
        "expected informative Hard/Easy signals to improve log loss (delta={}, bin={}, grd={})",
        inf_report.log_loss_improvement,
        inf_report.binary_holdout_log_loss,
        inf_report.graded_holdout_log_loss
    );
    assert!(inf_report.gate_passed);
    assert!(inf_report.recommended_enabled);

    // Gate also evaluates cleanly on FSRS-6.
    let fsrs6_gate = run_hard_easy_ablation(
        &informative,
        ModelVersion::Fsrs6,
        DEFAULT_TIME_SERIES_FOLDS,
        &default_cfg,
        FixtureKind::SymbolicFixture,
    )
    .unwrap();
    assert_eq!(fsrs6_gate.model_version, 6);
    assert!(fsrs6_gate.log_loss_improvement.is_finite());
}
