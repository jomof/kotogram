use kg_contracts::{FixtureKind, LpKind};
use kg_corpus::freq::{
    blend_label, combine_evenness_geometric, compute_dispersion, dispersion_adjusted_score,
    empirical_cdf_quantiles, estimate_sense_rate_mc, evaluate_grammar_opportunity,
    gamma_poisson_delta_zipf_ci, gamma_poisson_posterior, gamma_quantile,
    is_written_only_register_profile, kendall_tau_b, ln_gamma, normalize_zipf,
    partition_scored_vocab, rank_and_partition_vocab, rate_ppm_to_zipf, regularized_gamma_p,
    regularized_gamma_q, run_sensitivity_grid, score_lp, spearman_rho, top_k_jaccard,
    validate_utility_artifact_no_raw_text, wilson_score_interval, AuditTier, BlendStatus, DetPrng,
    DetectorAudit, DispersionAxis, DispersionConfig, FreqEngineConfig, FreqError,
    GammaPoissonPrior, GrammarOpportunityInput, LpFrequencyInput, LpUtilityArtifact, SenseModel,
    SensePriorKind, SourceDispersion, SourceObservation, UtilityArtifactSources, ZipfScaleBounds,
    CANONICAL_SENSITIVITY_WEIGHTS, DEFAULT_CI_ALPHA, DEFAULT_U_MIN, DEFAULT_WILSON_Z,
    LP_UTILITY_SCHEMA,
};
use kg_corpus::obligations::{
    verify_disjoint_buckets, BandStatus, BlendWeights, CanonicalUnit, EditionStatus,
    ExpansionRegister, ExternalLexiconRefs, FrequencyPipelineMode, FrequencyProvenance, LpDomain,
    ObligationBand, ObligationLineage, TierPartitionRule, VocabObligationEntry,
    VocabObligationsManifest, VocabTier, VOCAB_OBLIGATIONS_SCHEMA,
};
use std::collections::{BTreeMap, BTreeSet};

fn assert_approx(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: expected {expected} +/- {tol}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn fixed_obs(count: f64, exposure_m: f64, evenness: f64) -> SourceObservation {
    SourceObservation {
        lemma_count: count,
        exposure_millions: exposure_m,
        dispersion: SourceDispersion::FixedEvenness { evenness },
        digest: None,
    }
}

fn axes_obs(
    count: f64,
    exposure_m: f64,
    part_counts: Vec<f64>,
    part_totals: Vec<f64>,
) -> SourceObservation {
    SourceObservation {
        lemma_count: count,
        exposure_millions: exposure_m,
        dispersion: SourceDispersion::Axes {
            axes: vec![DispersionAxis {
                part_counts,
                part_totals,
            }],
        },
        digest: None,
    }
}

#[test]
fn special_functions_and_exact_gamma_quantiles_match_analytical_truth() {
    assert_approx(ln_gamma(1.0).unwrap(), 0.0, 1e-13, "ln_gamma(1)");
    assert_approx(
        ln_gamma(0.5).unwrap(),
        0.5 * std::f64::consts::PI.ln(),
        1e-13,
        "ln_gamma(0.5)",
    );
    assert_approx(ln_gamma(5.0).unwrap(), 24.0_f64.ln(), 1e-13, "ln_gamma(5)");
    // Reflection check for z < 0.5: Gamma(0.25) = 3.625609908221908...
    assert_approx(
        ln_gamma(0.25).unwrap().exp(),
        3.625_609_908_221_908,
        1e-11,
        "Gamma(0.25)",
    );

    // Gamma(1, rate) is Exp(rate): P(1, x) = 1 - exp(-x), Q(1, x) = exp(-x).
    for &x in &[0.0, 0.05, 0.5, 1.0, 2.5, 10.0] {
        let p = regularized_gamma_p(1.0, x).unwrap();
        let q = regularized_gamma_q(1.0, x).unwrap();
        assert_approx(p, 1.0 - (-x).exp(), 1e-13, "P(1, x)");
        assert_approx(q, (-x).exp(), 1e-13, "Q(1, x)");
        assert_approx(p + q, 1.0, 1e-14, "P + Q == 1");
    }

    // Exact quantiles for Exp(rate = 3.4): F^{-1}(p) = -ln(1 - p) / 3.4.
    let rate = 3.4;
    for &p in &[0.001, 0.025, 0.25, 0.5, 0.75, 0.975, 0.999] {
        let q = gamma_quantile(p, 1.0, rate).unwrap();
        let expected = -(1.0 - p).ln() / rate;
        assert_approx(q, expected, 1e-11 * expected.max(1.0), "Exp quantile");
    }

    // Round-trip accuracy across tiny, moderate, and large shape values.
    for &a in &[0.05, 0.5, 1.0, 2.5, 10.0, 100.0, 10_000.0, 500_000.0] {
        for &p in &[0.001, 0.025, 0.5, 0.975, 0.999] {
            let x = gamma_quantile(p, a, 1.0).unwrap();
            assert!(x.is_finite() && x > 0.0);
            let cdf = regularized_gamma_p(a, x).unwrap();
            assert_approx(cdf, p, 1e-10, &format!("round-trip a={a}, p={p}"));
        }
    }

    // Seam continuity at the Cornish-Fisher threshold (1e6) and very large shapes.
    for &p in &[0.025, 0.5, 0.975] {
        let below = gamma_quantile(p, 999_999.0, 1.0).unwrap() / 999_999.0;
        let at = gamma_quantile(p, 1_000_000.0, 1.0).unwrap() / 1_000_000.0;
        assert_approx(below, at, 1e-5, &format!("CF seam continuity p={p}"));

        let huge = gamma_quantile(p, 1e10, 1.0).unwrap();
        assert!(huge.is_finite() && huge > 0.0);
    }
}

#[test]
fn gamma_exact_quantiles_zero_count_strictly_asymmetric_and_positive() {
    let prior = GammaPoissonPrior::default();
    let bounds = ZipfScaleBounds::default();

    // Spec §3 worked example: c = 0, a0 = 0.5, b0 = 1.0, N_M = 2.4 => a = 0.5, b = 3.4.
    // Exact 2*b*r ~ chi2_1:
    //   p=0.025 -> chi2_1 = 0.000982069 -> z_lo = -0.84037
    //   p=0.975 -> chi2_1 = 5.023886287 -> z_hi =  2.86853
    // (Note: spec prose listed 2.75 using one-sided chi2_1(0.95)=3.8415 instead of 0.975.)
    let est = gamma_poisson_posterior(0.0, 2.4, &prior, &bounds, DEFAULT_CI_ALPHA).unwrap();
    assert_approx(est.rate_ppm, 0.5 / 3.4, 1e-12, "rate_ppm");
    assert_approx(est.zipf, 2.167_491, 1e-4, "zipf at c=0");
    assert_approx(est.zipf_ci_lo, -0.840_37, 1e-4, "exact zipf_ci_lo at c=0");
    assert_approx(est.zipf_ci_hi, 2.868_53, 1e-4, "exact zipf_ci_hi at c=0");
    assert!(est.zipf_ci_lo < est.zipf && est.zipf < est.zipf_ci_hi);

    // Strictly asymmetric: lower tail extends far further than upper tail.
    let lower_span = est.zipf - est.zipf_ci_lo;
    let upper_span = est.zipf_ci_hi - est.zipf;
    assert!(
        lower_span > 4.0 * upper_span,
        "expected strong left asymmetry, got lower={lower_span}, upper={upper_span}"
    );
    // Delta method is suppressed when posterior_a < 10.0 (§3).
    assert!(est.delta_zipf_ci.is_none());

    // Delta sanity check reproduces §3 note `[0.96, 3.37]` (overstated lower bound).
    let delta = gamma_poisson_delta_zipf_ci(est.zipf, est.posterior_a, DEFAULT_CI_ALPHA).unwrap();
    assert_approx(delta[0], 0.9636, 1e-3, "delta lo at c=0");
    assert_approx(delta[1], 3.3714, 1e-3, "delta hi at c=0");
    assert!(delta[0] > est.zipf_ci_lo + 1.5);
}

#[test]
fn eb_monotonicity_and_exposure_ci_narrowing() {
    let prior = GammaPoissonPrior::default();
    let bounds = ZipfScaleBounds::default();

    // Fixed N_M: strictly higher count strictly increases r_hat and zipf.
    let counts = [0.0, 1.0, 5.0, 20.0, 100.0, 900.0, 42_000.0];
    let mut prev_rate = 0.0;
    let mut prev_zipf = f64::NEG_INFINITY;
    let mut prev_norm = -1.0;
    for &c in &counts {
        let est = gamma_poisson_posterior(c, 2.4, &prior, &bounds, DEFAULT_CI_ALPHA).unwrap();
        assert!(est.rate_ppm > prev_rate, "rate_ppm must strictly increase");
        assert!(est.zipf > prev_zipf, "zipf must strictly increase");
        assert!(
            est.zipf_norm >= prev_norm,
            "zipf_norm must be non-decreasing"
        );
        assert!(est.zipf_ci_lo < est.zipf && est.zipf < est.zipf_ci_hi);
        prev_rate = est.rate_ppm;
        prev_zipf = est.zipf;
        prev_norm = est.zipf_norm;
    }

    // Equal raw rate (50 ppm) at larger exposure strictly narrows [zipf_ci_lo, zipf_ci_hi].
    let exposures = [1.0, 2.4, 10.0, 50.0, 104.3];
    let mut prev_width = f64::INFINITY;
    for &n_m in &exposures {
        let est =
            gamma_poisson_posterior(50.0 * n_m, n_m, &prior, &bounds, DEFAULT_CI_ALPHA).unwrap();
        let width = est.zipf_ci_hi - est.zipf_ci_lo;
        assert!(
            width < prev_width,
            "CI width must strictly shrink with exposure: N={n_m}, width={width}, prev={prev_width}"
        );
        prev_width = width;
    }

    // At large counts, delta_zipf_ci is emitted and closely matches exact Gamma CI.
    let large =
        gamma_poisson_posterior(42_000.0, 104.3, &prior, &bounds, DEFAULT_CI_ALPHA).unwrap();
    let delta = large.delta_zipf_ci.expect("a >= 10 emits delta CI");
    assert_approx(large.zipf_ci_lo, delta[0], 1e-3, "large-a lo vs delta");
    assert_approx(large.zipf_ci_hi, delta[1], 1e-3, "large-a hi vs delta");

    // Zipf linear clipping bounds.
    assert_eq!(normalize_zipf(-2.0, &bounds).unwrap(), 0.0);
    assert_eq!(normalize_zipf(1.0, &bounds).unwrap(), 0.0);
    assert_approx(
        normalize_zipf(4.0, &bounds).unwrap(),
        0.5,
        1e-12,
        "midpoint",
    );
    assert_eq!(normalize_zipf(7.0, &bounds).unwrap(), 1.0);
    assert_eq!(normalize_zipf(9.5, &bounds).unwrap(), 1.0);
    assert_approx(rate_ppm_to_zipf(1.0).unwrap(), 3.0, 1e-12, "1 ppm = Zipf 3");
}

#[test]
fn dispersion_reproduces_spec_table_4_3_within_1e4() {
    let totals = [0.40, 0.30, 0.20, 0.10];
    let cfg = DispersionConfig::default();

    let cases: [(&str, [f64; 4], Option<f64>, f64); 6] = [
        (
            "even_core",
            [400.0, 300.0, 200.0, 100.0],
            Some(0.0000),
            0.9960,
        ),
        ("spiky_topic", [0.0, 0.0, 10.0, 990.0], Some(0.9889), 0.0169),
        ("moderate", [50.0, 30.0, 15.0, 5.0], Some(0.1111), 0.8626),
        (
            "tiny_f2_smallest",
            [0.0, 0.0, 0.0, 2.0],
            Some(1.0000),
            0.5000,
        ),
        (
            "tiny_f2_largest",
            [2.0, 0.0, 0.0, 0.0],
            Some(0.6667),
            0.5556,
        ),
        ("zero_obs", [0.0, 0.0, 0.0, 0.0], None, 0.6000),
    ];

    for (name, counts, exp_dp_norm, exp_shrunk) in cases {
        let est = compute_dispersion(&counts, &totals, &cfg).unwrap();
        match exp_dp_norm {
            Some(expected_dp) => {
                let actual_dp = est.dp_norm.expect("non-zero count has dp_norm");
                assert_approx(actual_dp, expected_dp, 1e-4, &format!("{name}.dp_norm"));
                assert!((0.0..=1.0).contains(&actual_dp));
            }
            None => {
                assert!(est.dp_norm.is_none(), "{name} should have dp_norm = None");
                assert!(est.kl_div_bits.is_none());
            }
        }
        assert_approx(
            est.evenness_shrunk,
            exp_shrunk,
            1e-4,
            &format!("{name}.evenness_shrunk"),
        );
        assert!(!est.single_part_fallback);

        // Scale invariance: raw token counts give identical DP_norm and shrunk evenness.
        let scaled_totals: Vec<f64> = totals.iter().map(|t| t * 2_400_000.0).collect();
        let est_scaled = compute_dispersion(&counts, &scaled_totals, &cfg).unwrap();
        assert_eq!(est.dp_norm.is_some(), est_scaled.dp_norm.is_some());
        if let (Some(a), Some(b)) = (est.dp_norm, est_scaled.dp_norm) {
            assert_approx(a, b, 1e-12, &format!("{name} scale invariance"));
        }
        assert_approx(
            est.evenness_shrunk,
            est_scaled.evenness_shrunk,
            1e-12,
            &format!("{name} shrunk scale invariance"),
        );
    }
}

#[test]
fn dp_norm_bounds_and_degenerate_guards() {
    let cfg = DispersionConfig::default();

    // Extreme unequal corpus parts down to min(s_k) = 0.001 and 1e-5.
    let total_sets: &[&[f64]] = &[
        &[0.999, 0.001],
        &[0.5, 0.3, 0.199, 0.001],
        &[0.99999, 0.00001],
        &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    ];
    for &totals in total_sets {
        let p = totals.len();
        // Concentrated entirely in smallest part => DP_norm == 1.0.
        let mut spike_min = vec![0.0; p];
        let min_idx = totals
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        spike_min[min_idx] = 250.0;
        let est_spike = compute_dispersion(&spike_min, totals, &cfg).unwrap();
        assert_approx(
            est_spike.dp_norm.unwrap(),
            1.0,
            1e-12,
            "max clumping == 1.0",
        );
        assert!((0.0..=1.0).contains(&est_spike.evenness_shrunk));
        assert!(est_spike.kl_div_bits.unwrap() >= 0.0);

        // Proportional counts => DP_norm == 0.0, KL_div == 0.0.
        let prop: Vec<f64> = totals.iter().map(|&t| t * 1000.0).collect();
        let est_even = compute_dispersion(&prop, totals, &cfg).unwrap();
        assert_approx(est_even.dp_norm.unwrap(), 0.0, 1e-12, "perfect even == 0.0");
        assert_approx(
            est_even.kl_div_bits.unwrap(),
            0.0,
            1e-12,
            "perfect even KL == 0",
        );
        assert_approx(est_even.contextual_diversity, 1.0, 1e-12, "CD == 1");
    }

    // Degenerate single-register guard (P == 1): no NaN, fallback to E_0.
    let single = compute_dispersion(&[500.0], &[1_000_000.0], &cfg).unwrap();
    assert!(single.single_part_fallback);
    assert!(single.dp_norm.is_none());
    assert!(single.dp_raw.is_none());
    assert_approx(
        single.evenness_shrunk,
        cfg.evenness_prior,
        1e-12,
        "P=1 prior",
    );
    assert_approx(single.contextual_diversity, 1.0, 1e-12, "P=1 CD");

    let single_zero = compute_dispersion(&[0.0], &[1_000_000.0], &cfg).unwrap();
    assert!(single_zero.single_part_fallback);
    assert!(single_zero.dp_norm.is_none());
    assert_approx(
        single_zero.evenness_shrunk,
        cfg.evenness_prior,
        1e-12,
        "P=1 f=0",
    );
    assert_approx(single_zero.contextual_diversity, 0.0, 1e-12, "P=1 f=0 CD");

    // Dual-axis geometric mean and dispersion-adjusted score.
    let combined = combine_evenness_geometric(&[0.81, 0.64]).unwrap();
    assert_approx(combined, 0.72, 1e-12, "sqrt(0.81 * 0.64)");
    assert_approx(
        dispersion_adjusted_score(0.8, 0.0, 0.5).unwrap(),
        0.4,
        1e-12,
        "zero evenness halves score at beta=0.5",
    );
    assert_approx(
        dispersion_adjusted_score(0.8, 1.0, 0.5).unwrap(),
        0.8,
        1e-12,
        "unit evenness preserves score",
    );
}

#[test]
fn dirichlet_multinomial_sense_mc_is_bit_exact_and_matches_beta_truth() {
    let prior = GammaPoissonPrior::default();
    let untagged_k3 = SenseModel::UntaggedPolysemous {
        sense_k: 3,
        alpha_s: 0.5,
    };

    // Bit-exact reproducibility for identical seeds.
    let a = estimate_sense_rate_mc(100.0, 2.4, &prior, &untagged_k3, 2_000, 0.05, 777).unwrap();
    let b = estimate_sense_rate_mc(100.0, 2.4, &prior, &untagged_k3, 2_000, 0.05, 777).unwrap();
    assert_eq!(a.zipf_ci_lo.to_bits(), b.zipf_ci_lo.to_bits());
    assert_eq!(a.zipf_ci_hi.to_bits(), b.zipf_ci_hi.to_bits());
    assert_eq!(a.mc_median_zipf.to_bits(), b.mc_median_zipf.to_bits());
    assert_eq!(
        a.share_summary.share_ci_lo.to_bits(),
        b.share_summary.share_ci_lo.to_bits()
    );
    assert_eq!(
        a.share_summary.share_ci_hi.to_bits(),
        b.share_summary.share_ci_hi.to_bits()
    );

    // Different seed produces distinct stochastic interval endpoints.
    let c = estimate_sense_rate_mc(100.0, 2.4, &prior, &untagged_k3, 2_000, 0.05, 888).unwrap();
    assert_ne!(a.zipf_ci_lo.to_bits(), c.zipf_ci_lo.to_bits());

    // Analytical ground truth for Dirichlet(0.5, 0.5, 0.5):
    // marginal theta ~ Beta(0.5, 1.0) has CDF F(x) = sqrt(x) => q_p = p^2.
    // Exact q_0.025 = 0.000625, q_0.975 = 0.950625, mean = 1/3.
    let large_mc =
        estimate_sense_rate_mc(10_000.0, 100.0, &prior, &untagged_k3, 12_000, 0.05, 12345).unwrap();
    assert_approx(
        large_mc.share_summary.mean_share,
        1.0 / 3.0,
        1e-12,
        "mean share 1/3",
    );
    assert_approx(
        large_mc.share_summary.share_ci_lo,
        0.000_625,
        0.002,
        "Beta(0.5, 1) q_0.025",
    );
    assert_approx(
        large_mc.share_summary.share_ci_hi,
        0.950_625,
        0.015,
        "Beta(0.5, 1) q_0.975",
    );
    assert_eq!(large_mc.share_summary.worst_case_share_envelope, [0.0, 1.0]);
    assert_eq!(
        large_mc.share_summary.sense_prior,
        SensePriorKind::UniformUntagged
    );

    // Polysemous untagged CI is strictly wider than monosemous CI; audited sample narrows CI.
    let mono = estimate_sense_rate_mc(200.0, 2.4, &prior, &SenseModel::Monosemous, 2_000, 0.05, 42)
        .unwrap();
    let poly = estimate_sense_rate_mc(
        200.0,
        2.4,
        &prior,
        &SenseModel::UntaggedPolysemous {
            sense_k: 4,
            alpha_s: 0.5,
        },
        2_000,
        0.05,
        42,
    )
    .unwrap();
    let audited = estimate_sense_rate_mc(
        200.0,
        2.4,
        &prior,
        &SenseModel::AuditedSample {
            target_sense_index: 0,
            sample_counts: vec![140.0, 30.0, 20.0, 10.0],
            alpha_s: 0.5,
        },
        2_000,
        0.05,
        42,
    )
    .unwrap();
    let mono_w = mono.zipf_ci_hi - mono.zipf_ci_lo;
    let poly_w = poly.zipf_ci_hi - poly.zipf_ci_lo;
    let aud_w = audited.zipf_ci_hi - audited.zipf_ci_lo;
    assert!(
        poly_w > mono_w * 5.0,
        "untagged K=4 CI ({poly_w}) must be much wider than monosemous ({mono_w})"
    );
    assert!(
        aud_w < poly_w * 0.25,
        "audited sample (m=200) CI ({aud_w}) must be much narrower than untagged ({poly_w})"
    );
    assert_approx(
        audited.share_summary.mean_share,
        140.5 / 202.0,
        1e-12,
        "Dirichlet-Multinomial posterior mean share",
    );
    assert_eq!(
        audited.share_summary.sense_prior,
        SensePriorKind::AuditedDirichlet
    );

    // Full-vector Dirichlet sampling stays normalized and immune to tiny-alpha underflow.
    let mut prng1 = DetPrng::new(999);
    let mut prng2 = DetPrng::new(999);
    let draw1 = prng1.sample_dirichlet(&[1e-4, 1e-4, 1e-4, 1e-4]).unwrap();
    let draw2 = prng2.sample_dirichlet(&[1e-4, 1e-4, 1e-4, 1e-4]).unwrap();
    assert_eq!(draw1, draw2);
    let sum: f64 = draw1.iter().sum();
    assert_approx(sum, 1.0, 1e-12, "tiny-alpha Dirichlet sum == 1");
    assert!(draw1
        .iter()
        .all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)));
}

#[test]
fn grammar_opportunity_reproduces_spec_table_5_3_and_enforces_guard() {
    let prior = GammaPoissonPrior::default();
    let bounds = ZipfScaleBounds::default();

    // Spec §5.3 worked Wilson CI table.
    let cases = [
        (
            "lp:gram.sym-passive.agent",
            142.0,
            1850.0,
            0.0768,
            0.0655,
            0.0898,
        ),
        (
            "lp:gram.sym-source.transfer",
            38.0,
            920.0,
            0.0413,
            0.0302,
            0.0562,
        ),
        ("lp:gram.sym-rare.idiom", 3.0, 240.0, 0.0125, 0.0043, 0.0361),
    ];
    for (lp_id, c, m, exp_rate, exp_lo, exp_hi) in cases {
        let input = GrammarOpportunityInput {
            lp_id: lp_id.to_string(),
            opportunity_predicate: Some("synthetic_clause_envelope".to_string()),
            realization_predicate: Some("synthetic_realization".to_string()),
            raw_particle_count: false,
            detected_count: c,
            opportunity_count: m,
            total_clauses: 50_000.0,
            exposure_millions: 2.4,
            detector_audit: None,
        };
        let out = evaluate_grammar_opportunity(&input, &prior, &bounds, DEFAULT_CI_ALPHA).unwrap();
        assert_approx(out.conditional_rate, exp_rate, 1e-4, lp_id);
        assert_approx(
            out.wilson_ci[0],
            exp_lo,
            1e-4,
            &format!("{lp_id} wilson lo"),
        );
        assert_approx(
            out.wilson_ci[1],
            exp_hi,
            1e-4,
            &format!("{lp_id} wilson hi"),
        );
        assert_approx(
            out.incidence_per_1k_clauses,
            1000.0 * c / 50_000.0,
            1e-12,
            "incidence per 1k clauses",
        );
        assert_eq!(out.audit_tier, AuditTier::Cleared);
    }

    // Spec §5.2 detector precision/recall adjustment: 180 * (0.78 / 0.85) = 165.1765,
    // precision < 0.80 => LowConfidence.
    let audited_input = GrammarOpportunityInput {
        lp_id: "lp:gram.sym-audited.cxn".to_string(),
        opportunity_predicate: Some("passive_clause".to_string()),
        realization_predicate: Some("overt_agent".to_string()),
        raw_particle_count: false,
        detected_count: 180.0,
        opportunity_count: 2_000.0,
        total_clauses: 100_000.0,
        exposure_millions: 2.4,
        detector_audit: Some(DetectorAudit {
            precision: 0.78,
            recall: 0.85,
            audited_positives: 100,
            audited_negatives: 200,
        }),
    };
    let adjusted =
        evaluate_grammar_opportunity(&audited_input, &prior, &bounds, DEFAULT_CI_ALPHA).unwrap();
    assert_approx(
        adjusted.effective_count,
        180.0 * (0.78 / 0.85),
        1e-9,
        "bias-adjusted count",
    );
    assert_eq!(adjusted.audit_tier, AuditTier::LowConfidence);

    // Hard guard (§8 grammar_opportunity_guard): reject raw particle count and missing predicates.
    let mut raw_particle = audited_input.clone();
    raw_particle.raw_particle_count = true;
    assert!(matches!(
        evaluate_grammar_opportunity(&raw_particle, &prior, &bounds, DEFAULT_CI_ALPHA),
        Err(FreqError::InvalidGrammarObservation { .. })
    ));

    let mut missing_opp = audited_input.clone();
    missing_opp.opportunity_predicate = None;
    assert!(matches!(
        evaluate_grammar_opportunity(&missing_opp, &prior, &bounds, DEFAULT_CI_ALPHA),
        Err(FreqError::InvalidGrammarObservation { .. })
    ));

    let mut blank_real = audited_input.clone();
    blank_real.realization_predicate = Some("   ".to_string());
    assert!(matches!(
        evaluate_grammar_opportunity(&blank_real, &prior, &bounds, DEFAULT_CI_ALPHA),
        Err(FreqError::InvalidGrammarObservation { .. })
    ));

    // Boundary Wilson checks at p = 0 and p = 1.
    let w0 = wilson_score_interval(0.0, 100.0, DEFAULT_WILSON_Z).unwrap();
    assert_eq!(w0[0], 0.0);
    assert!(w0[1] > 0.0 && w0[1] < 0.05);
    let w1 = wilson_score_interval(100.0, 100.0, DEFAULT_WILSON_Z).unwrap();
    assert!(w1[0] > 0.95 && w1[0] < 1.0);
    assert_eq!(w1[1], 1.0);
}

#[test]
fn sensitivity_grid_reproduces_spec_table_6_2_and_detects_boundary_rank_flips() {
    let cfg = FreqEngineConfig {
        top_k_cutoffs: vec![1, 2, 3, 4],
        ..FreqEngineConfig::default()
    };

    // Synthetic worked fixture matching Table §6.2 counts and effective evennesses.
    let inputs = [
        LpFrequencyInput {
            lp_id: "lp:sym:core_balanced".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(fixed_obs(900.0, 2.4, 0.9208)),
            written: Some(fixed_obs(42_000.0, 104.3, 0.9410)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: true,
        },
        LpFrequencyInput {
            lp_id: "lp:sym:spoken_everyday".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(fixed_obs(1_800.0, 2.4, 0.9022)),
            written: Some(fixed_obs(2_500.0, 104.3, 0.7200)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["spoken".to_string()]),
            symbolic_fixture: true,
        },
        LpFrequencyInput {
            lp_id: "lp:sym:written_n1".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(fixed_obs(0.0, 2.4, 0.6000)),
            written: Some(fixed_obs(6_200.0, 104.3, 0.7960)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["written".to_string(), "formal".to_string()]),
            symbolic_fixture: true,
        },
        LpFrequencyInput {
            lp_id: "lp:sym:rare_tail".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(fixed_obs(1.0, 2.4, 0.5600)),
            written: Some(fixed_obs(35.0, 104.3, 0.6200)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: true,
        },
    ];

    let scored: Vec<_> = inputs.iter().map(|i| score_lp(i, &cfg).unwrap()).collect();

    // Structural-zero protection triggers ONLY for written/formal-only LP with spoken count == 0.
    let written_n1 = scored
        .iter()
        .find(|s| s.lp_id == "lp:sym:written_n1")
        .unwrap();
    assert!(written_n1.spoken_structural_zero);
    assert_approx(written_n1.u_freq, 0.279, 0.003, "LP_WRITTEN_N1 70:30");
    assert_approx(
        written_n1.u_written_only.unwrap(),
        0.565,
        0.003,
        "LP_WRITTEN_N1 written-only preserved",
    );

    let grid = run_sensitivity_grid(&scored, &cfg).unwrap();
    assert_eq!(grid.grid_points.len(), CANONICAL_SENSITIVITY_WEIGHTS.len());
    assert_eq!(grid.pairwise_correlations.len(), 21);
    assert_eq!(grid.default_blend_label, "70:30");

    // Interior 50:50..85:15 rank order is completely stable => rank_volatility_50_85 == 0.
    for lp in &scored {
        assert_eq!(
            grid.rank_volatility_50_85[&lp.lp_id], 0,
            "interior 50:50..85:15 rank should be stable for {}",
            lp.lp_id
        );
    }

    // Boundary check at 100:0 (spoken-only): rare_tail overtakes written_n1.
    let spoken_only = grid
        .grid_points
        .iter()
        .find(|gp| gp.label == "100:0")
        .unwrap();
    assert!(
        spoken_only.scores["lp:sym:rare_tail"] > spoken_only.scores["lp:sym:written_n1"],
        "at 100:0 rare_tail must overtake written_n1"
    );
    assert!(spoken_only.ranks["lp:sym:rare_tail"] < spoken_only.ranks["lp:sym:written_n1"]);

    // Boundary check at 0:100 (written-only): written_n1 overtakes spoken_everyday.
    let written_only = grid
        .grid_points
        .iter()
        .find(|gp| gp.label == "0:100")
        .unwrap();
    assert!(
        written_only.scores["lp:sym:written_n1"] > written_only.scores["lp:sym:spoken_everyday"],
        "at 0:100 written_n1 must overtake spoken_everyday"
    );

    // Interior 50:50 vs 85:15 pair has perfect rank correlation (1.0).
    let pair_50_85 = grid
        .pairwise_correlations
        .iter()
        .find(|p| p.blend_a == "50:50" && p.blend_b == "85:15")
        .unwrap();
    assert_approx(
        pair_50_85.kendall_tau_b.unwrap(),
        1.0,
        1e-12,
        "tau 50:50 vs 85:15",
    );
    assert_approx(
        pair_50_85.spearman_rho.unwrap(),
        1.0,
        1e-12,
        "rho 50:50 vs 85:15",
    );

    // Extreme boundary pair 0:100 vs 100:0 shows measurable rank divergence (< 1.0).
    let pair_extremes = grid
        .pairwise_correlations
        .iter()
        .find(|p| p.blend_a == "0:100" && p.blend_b == "100:0")
        .unwrap();
    assert!(pair_extremes.kendall_tau_b.unwrap() < 1.0);
    assert!(pair_extremes.spearman_rho.unwrap() < 1.0);

    // Within-source eCDF cross-check populates all 4 LPs in [0, 1].
    assert_eq!(grid.spoken_ecdf.len(), 4);
    assert_eq!(grid.written_ecdf.len(), 4);
    assert!(grid.spoken_ecdf.values().all(|&q| (0.0..=1.0).contains(&q)));
    assert!(grid
        .written_ecdf
        .values()
        .all(|&q| (0.0..=1.0).contains(&q)));

    // Register profile helper checks.
    assert!(is_written_only_register_profile(&BTreeSet::from([
        "written".to_string(),
        "sonkeigo".to_string(),
    ])));
    assert!(!is_written_only_register_profile(&BTreeSet::from([
        "written".to_string(),
        "spoken".to_string(),
    ])));
    assert!(!is_written_only_register_profile(&BTreeSet::new()));
}

#[test]
fn single_source_degraded_mode_floor_u_min_and_sense_audit_trigger() {
    let cfg = FreqEngineConfig::default();

    // Written-only degraded mode: never fabricates CEJC counts.
    let written_only = LpFrequencyInput {
        lp_id: "lp:lex.sym-written-only.sense-a".to_string(),
        kind: LpKind::LexemeSense,
        alignment_unit: "suw".to_string(),
        spoken: None,
        written: Some(axes_obs(
            12_000.0,
            104.3,
            vec![4_000.0, 3_500.0, 2_500.0, 2_000.0],
            vec![0.40, 0.30, 0.20, 0.10],
        )),
        sense_model: SenseModel::UntaggedPolysemous {
            sense_k: 4,
            alpha_s: 0.5,
        },
        register_profile: BTreeSet::from(["written".to_string()]),
        symbolic_fixture: false,
    };
    let scored = score_lp(&written_only, &cfg).unwrap();
    assert_eq!(scored.blend_status, BlendStatus::SingleSourceProvisional);
    assert!(scored.spoken.is_none());
    let w = scored.written.as_ref().expect("written present");
    assert_approx(w.weight, 1.0, 1e-12, "single source weight == 1.0");
    // Lemma Zipf = log10((12000.5/105.3)) + 3 = 5.057 >= 4.5, untagged K=4 >= 3 => NeedsSenseAudit.
    assert_eq!(scored.audit_tier, AuditTier::NeedsSenseAudit);
    assert!(scored.u_freq >= DEFAULT_U_MIN);
    assert!(scored.u_freq_ci_lo >= DEFAULT_U_MIN);
    assert!(scored.u_freq_ci_lo <= scored.u_freq_ci_hi);

    // Ultra-rare zero-count item with huge exposure floors cleanly at u_min = 0.01.
    let ultra_rare = LpFrequencyInput {
        lp_id: "lp:lex.sym-ultra-rare.sense-a".to_string(),
        kind: LpKind::LexemeSense,
        alignment_unit: "suw".to_string(),
        spoken: Some(SourceObservation {
            lemma_count: 0.0,
            exposure_millions: 100.0,
            dispersion: SourceDispersion::PriorOnly,
            digest: None,
        }),
        written: Some(SourceObservation {
            lemma_count: 0.0,
            exposure_millions: 100.0,
            dispersion: SourceDispersion::PriorOnly,
            digest: None,
        }),
        sense_model: SenseModel::UntaggedPolysemous {
            sense_k: 5,
            alpha_s: 0.5,
        },
        register_profile: BTreeSet::new(),
        symbolic_fixture: false,
    };
    let floored = score_lp(&ultra_rare, &cfg).unwrap();
    assert_eq!(floored.x_blend, 0.0);
    assert_eq!(floored.u_freq, DEFAULT_U_MIN);
    assert_eq!(floored.u_freq_ci_lo, DEFAULT_U_MIN);
    assert!(floored.u_freq_ci_hi >= DEFAULT_U_MIN);
    assert_eq!(floored.audit_tier, AuditTier::Cleared);
}

#[test]
fn end_to_end_rank_and_partition_integrates_with_obligations_and_preserves_order_invariance() {
    let cfg = FreqEngineConfig {
        mc_draws: 500,
        top_k_cutoffs: vec![5, 10, 20],
        ..FreqEngineConfig::default()
    };

    // Build 25 synthetic Row 3 LPs: 19 LexemeSense, 4 Collocation (1 floored at u_min), 2 Orthography.
    let mut inputs = Vec::new();
    for i in 0..19usize {
        let count_s = if i < 3 { 0.0 } else { (i as f64).powi(2) * 3.0 };
        let count_w = if i < 3 {
            0.0
        } else {
            (i as f64).powi(2) * 120.0
        };
        let exp_s = if i < 3 { 100.0 } else { 2.4 };
        let exp_w = if i < 3 { 100.0 } else { 104.3 };
        inputs.push(LpFrequencyInput {
            lp_id: format!("lp:lex.synth-{i:02}.main"),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(axes_obs(
                count_s,
                exp_s,
                vec![count_s * 0.4, count_s * 0.3, count_s * 0.2, count_s * 0.1],
                vec![0.40, 0.30, 0.20, 0.10],
            )),
            written: Some(axes_obs(
                count_w,
                exp_w,
                vec![count_w * 0.5, count_w * 0.3, count_w * 0.2],
                vec![0.50, 0.30, 0.20],
            )),
            sense_model: if i % 5 == 0 {
                SenseModel::UntaggedPolysemous {
                    sense_k: 3,
                    alpha_s: 0.5,
                }
            } else {
                SenseModel::Monosemous
            },
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: false,
        });
    }

    // 1 ultra-rare collocation (floored at u_min -> MUST land in UnweightedTail before Idiom!)
    // + 3 high-frequency collocations (-> MUST land in Idiom).
    for (idx, (cs, cw, es, ew)) in [
        (0.0, 0.0, 100.0, 100.0),
        (500.0, 10_000.0, 2.4, 104.3),
        (800.0, 20_000.0, 2.4, 104.3),
        (1_200.0, 30_000.0, 2.4, 104.3),
    ]
    .into_iter()
    .enumerate()
    {
        inputs.push(LpFrequencyInput {
            lp_id: format!("lp:colloc.synth-{idx:02}.phrase"),
            kind: LpKind::Collocation,
            alignment_unit: "luw".to_string(),
            spoken: Some(fixed_obs(cs, es, 0.75)),
            written: Some(fixed_obs(cw, ew, 0.80)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: false,
        });
    }

    // 2 Orthography entries.
    for (idx, (cs, cw)) in [(250.0, 4_000.0), (1_500.0, 50_000.0)]
        .into_iter()
        .enumerate()
    {
        inputs.push(LpFrequencyInput {
            lp_id: format!("lp:orth.synth-{idx:02}.form"),
            kind: LpKind::Orthography,
            alignment_unit: "suw".to_string(),
            spoken: Some(fixed_obs(cs, 2.4, 0.85)),
            written: Some(fixed_obs(cw, 104.3, 0.85)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: false,
        });
    }

    let edition = rank_and_partition_vocab(&inputs, "unratified", &cfg).unwrap();

    // Zero LPs dropped; strict disjoint 5-tier cover verified by obligations::verify_disjoint_buckets.
    assert_eq!(edition.scored.len(), 25);
    assert_eq!(edition.artifacts.len(), 25);
    assert_eq!(edition.partition.counts.total_v, 25);
    assert_eq!(edition.partition.counts.tier_sum(), Some(25));

    let universe: BTreeSet<String> = inputs.iter().map(|i| i.lp_id.clone()).collect();
    let bucket_vecs: BTreeMap<VocabTier, Vec<String>> = edition
        .partition
        .buckets
        .iter()
        .map(|(&tier, set)| (tier, set.iter().cloned().collect()))
        .collect();
    let violations = verify_disjoint_buckets(&universe, &bucket_vecs);
    assert!(
        violations.is_empty(),
        "expected disjoint cover, got {violations:?}"
    );

    // Rare collocation floored at u_min MUST be UnweightedTail (is_tail == true), not Idiom.
    let rare_colloc = &edition.partition.assignments["lp:colloc.synth-00.phrase"];
    assert_eq!(rare_colloc.tier, VocabTier::UnweightedTail);
    assert!(rare_colloc.is_tail);

    // High-frequency collocations MUST be Idiom (is_tail == false).
    for idx in 1..=3 {
        let id = format!("lp:colloc.synth-{idx:02}.phrase");
        let assign = &edition.partition.assignments[&id];
        assert_eq!(assign.tier, VocabTier::Idiom);
        assert!(!assign.is_tail);
    }

    // All 5 tiers populated and artifacts match partition assignments and pass JSON round-trip.
    for tier in VocabTier::ALL {
        assert!(
            edition.partition.counts.get(tier) > 0,
            "expected non-empty tier {tier:?}"
        );
    }
    for art in &edition.artifacts {
        assert_eq!(art.schema, LP_UTILITY_SCHEMA);
        assert!(art.u_freq >= DEFAULT_U_MIN);
        let assign = &edition.partition.assignments[&art.lp_id];
        assert_eq!(art.tier, assign.tier);
        assert_eq!(art.is_tail, assign.is_tail);
        assert_eq!(art.is_tail, art.tier == VocabTier::UnweightedTail);
        validate_utility_artifact_no_raw_text(art).unwrap();

        let serialized = serde_json::to_string(art).unwrap();
        let roundtrip: LpUtilityArtifact = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip.schema, art.schema);
        assert_eq!(roundtrip.lp_id, art.lp_id);
        assert_eq!(roundtrip.lp_kind, art.lp_kind);
        assert_eq!(roundtrip.edition, art.edition);
        assert_eq!(roundtrip.alignment_unit, art.alignment_unit);
        assert_eq!(roundtrip.sense_k, art.sense_k);
        assert_eq!(roundtrip.sense_prior, art.sense_prior);
        assert_eq!(roundtrip.audit_tier, art.audit_tier);
        assert_eq!(roundtrip.blend_status, art.blend_status);
        assert_eq!(roundtrip.tier, art.tier);
        assert_eq!(roundtrip.is_tail, art.is_tail);
        assert_eq!(roundtrip.rank_volatility_50_85, art.rank_volatility_50_85);
        assert_eq!(roundtrip.symbolic_fixture, art.symbolic_fixture);
        assert_approx(roundtrip.u_freq, art.u_freq, 1e-12, "roundtrip u_freq");
        assert_approx(
            roundtrip.u_freq_ci_lo,
            art.u_freq_ci_lo,
            1e-12,
            "roundtrip u_freq_ci_lo",
        );
        assert_approx(
            roundtrip.u_freq_ci_hi,
            art.u_freq_ci_hi,
            1e-12,
            "roundtrip u_freq_ci_hi",
        );
    }

    // Direct standalone partition_scored_vocab matches rank_and_partition_vocab.
    let standalone_part = partition_scored_vocab(&edition.scored).unwrap();
    assert_eq!(standalone_part, edition.partition);

    // Build a full VocabObligationsManifest directly from RankedVocabEdition and
    // prove it passes obligations.rs validation with zero violations.
    let obligations: Vec<VocabObligationEntry> = edition
        .artifacts
        .iter()
        .enumerate()
        .map(|(idx, art)| VocabObligationEntry {
            lp_id: art.lp_id.clone(),
            slug: format!("synth-vocab-{idx:02}"),
            domain: LpDomain::Vocab,
            kind: art.lp_kind,
            fixture_kind: FixtureKind::Production,
            pos: if art.lp_kind == LpKind::Collocation {
                "collocation_mwe".to_string()
            } else {
                "noun".to_string()
            },
            estimated_jlpt_band: ObligationBand::Unestimated,
            band_status: BandStatus::Unestimated,
            tier: art.tier,
            is_tail: art.is_tail,
            u_freq: Some(art.u_freq),
            u_freq_ci: Some([art.u_freq_ci_lo, art.u_freq_ci_hi]),
            sense_ambiguity_k: art.sense_k,
            external_refs: ExternalLexiconRefs::default(),
            register_tags: BTreeSet::from(["unmarked".to_string()]),
            lineage: ObligationLineage::default(),
        })
        .collect();
    let manifest = VocabObligationsManifest {
        schema: VOCAB_OBLIGATIONS_SCHEMA.to_string(),
        edition_status: EditionStatus::Unratified,
        edition_id: "unratified".to_string(),
        edition_digest: None,
        rubric_eligible: false,
        canonical_unit: CanonicalUnit::LexemeSenseReadingUse,
        tier_partition_rule: TierPartitionRule::canonical(),
        frequency_provenance: FrequencyProvenance {
            pipeline_mode: FrequencyPipelineMode::Ninjal7030,
            blend_weights: Some(BlendWeights {
                spoken: 0.70,
                written: 0.30,
            }),
            sensitivity_grid_complete: true,
            utility_artifact_sha256: None,
            source_data_cards: Vec::new(),
        },
        tier_counts: edition.partition.counts,
        staging_inventory_snapshot: None,
        obligations,
        expansion_register: ExpansionRegister::default(),
    };
    let report = manifest.validate();
    assert!(
        report.valid,
        "manifest populated from RankedVocabEdition failed validation: {:?}",
        report.violations
    );

    // Order invariance: reversing input order yields bit-exact identical edition output.
    let mut reversed = inputs.clone();
    reversed.reverse();
    let edition_rev = rank_and_partition_vocab(&reversed, "unratified", &cfg).unwrap();
    assert_eq!(edition.partition, edition_rev.partition);
    assert_eq!(edition.artifacts.len(), edition_rev.artifacts.len());
    for (a, b) in edition.artifacts.iter().zip(edition_rev.artifacts.iter()) {
        assert_eq!(a.lp_id, b.lp_id);
        assert_eq!(a.u_freq.to_bits(), b.u_freq.to_bits());
        assert_eq!(a.u_freq_ci_lo.to_bits(), b.u_freq_ci_lo.to_bits());
        assert_eq!(a.u_freq_ci_hi.to_bits(), b.u_freq_ci_hi.to_bits());
    }
}

#[test]
fn bootstrap_dispersion_mode_is_deterministic_and_bounded() {
    let mut cfg = FreqEngineConfig {
        mc_draws: 400,
        bootstrap_dispersion: true,
        ..FreqEngineConfig::default()
    };

    let input = LpFrequencyInput {
        lp_id: "lp:lex.sym-boot.main".to_string(),
        kind: LpKind::LexemeSense,
        alignment_unit: "suw".to_string(),
        spoken: Some(axes_obs(
            20.0,
            2.4,
            vec![12.0, 5.0, 2.0, 1.0],
            vec![0.40, 0.30, 0.20, 0.10],
        )),
        written: Some(axes_obs(
            80.0,
            104.3,
            vec![40.0, 25.0, 10.0, 5.0],
            vec![0.40, 0.30, 0.20, 0.10],
        )),
        sense_model: SenseModel::Monosemous,
        register_profile: BTreeSet::new(),
        symbolic_fixture: true,
    };

    let a = score_lp(&input, &cfg).unwrap();
    let b = score_lp(&input, &cfg).unwrap();
    assert_eq!(a.u_freq_ci_lo.to_bits(), b.u_freq_ci_lo.to_bits());
    assert_eq!(a.u_freq_ci_hi.to_bits(), b.u_freq_ci_hi.to_bits());
    assert!(a.u_freq_ci_lo >= cfg.u_min);
    assert!(a.u_freq_ci_lo <= a.u_freq_ci_hi);

    cfg.bootstrap_dispersion = false;
    let fixed = score_lp(&input, &cfg).unwrap();
    assert_eq!(a.u_freq.to_bits(), fixed.u_freq.to_bits());
}

#[test]
fn row2_boundary_and_raw_payload_guard_fail_closed() {
    let cfg = FreqEngineConfig {
        mc_draws: 100,
        ..FreqEngineConfig::default()
    };

    // Passing a Row 2 grammar LP into Row 3 vocab partitioning fails closed via obligations.rs.
    let grammar_lp = LpFrequencyInput {
        lp_id: "lp:gram.sym-clause.agent".to_string(),
        kind: LpKind::Grammar,
        alignment_unit: "pattern".to_string(),
        spoken: Some(fixed_obs(50.0, 2.4, 0.8)),
        written: Some(fixed_obs(500.0, 104.3, 0.8)),
        sense_model: SenseModel::Monosemous,
        register_profile: BTreeSet::new(),
        symbolic_fixture: true,
    };
    let err = rank_and_partition_vocab(&[grammar_lp], "unratified", &cfg).unwrap_err();
    assert!(matches!(err, FreqError::PartitionFailed(_)));

    // Raw JMdict dump marker embedded in an artifact field is rejected (§8 no_raw_text_in_artifact).
    let poisoned = LpUtilityArtifact {
        schema: LP_UTILITY_SCHEMA.to_string(),
        lp_id: "lp:sym:poison".to_string(),
        lp_kind: LpKind::LexemeSense,
        edition: "unratified".to_string(),
        alignment_unit: "<entry><gloss>leaked</gloss></entry>".to_string(),
        sense_k: 1,
        sense_prior: SensePriorKind::Monosemous,
        audit_tier: AuditTier::Cleared,
        blend_status: BlendStatus::DualSource,
        sources: UtilityArtifactSources {
            cejc: None,
            bccwj: None,
        },
        u_freq: 0.2,
        u_freq_ci_lo: 0.1,
        u_freq_ci_hi: 0.3,
        u_written_only: None,
        tier: VocabTier::Core,
        is_tail: false,
        rank_volatility_50_85: 0,
        symbolic_fixture: true,
    };
    assert!(matches!(
        validate_utility_artifact_no_raw_text(&poisoned),
        Err(FreqError::PayloadGuardViolation { .. })
    ));
}

#[test]
fn correlations_jaccard_and_ecdf_handle_ties_and_degeneracies() {
    // Perfect positive and negative correlations.
    assert_approx(
        kendall_tau_b(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0])
            .unwrap()
            .unwrap(),
        1.0,
        1e-12,
        "tau +1",
    );
    assert_approx(
        kendall_tau_b(&[1.0, 2.0, 3.0, 4.0], &[40.0, 30.0, 20.0, 10.0])
            .unwrap()
            .unwrap(),
        -1.0,
        1e-12,
        "tau -1",
    );
    assert_approx(
        spearman_rho(&[1.0, 2.0, 3.0, 4.0], &[40.0, 30.0, 20.0, 10.0])
            .unwrap()
            .unwrap(),
        -1.0,
        1e-12,
        "rho -1",
    );

    // Tied inputs stay well-defined; all-constant returns None (never NaN).
    let tau_tied = kendall_tau_b(&[1.0, 1.0, 2.0, 3.0], &[1.0, 2.0, 2.0, 3.0])
        .unwrap()
        .unwrap();
    assert!((-1.0..=1.0).contains(&tau_tied));
    assert!(kendall_tau_b(&[0.5, 0.5, 0.5], &[1.0, 2.0, 3.0])
        .unwrap()
        .is_none());
    assert!(spearman_rho(&[0.5, 0.5, 0.5], &[1.0, 2.0, 3.0])
        .unwrap()
        .is_none());
    assert!(kendall_tau_b(&[1.0], &[2.0]).unwrap().is_none());
    assert!(spearman_rho(&[1.0], &[2.0]).unwrap().is_none());

    // Top-K Jaccard overlap.
    let a = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    let b = vec!["b".into(), "c".into(), "e".into(), "f".into()];
    assert_approx(
        top_k_jaccard(&a, &b, 3).unwrap(),
        0.5,
        1e-12,
        "top-3 Jaccard",
    );
    assert!(top_k_jaccard(&a, &b, 0).is_none());
    assert!(top_k_jaccard(&[], &b, 3).is_none());

    // Empirical CDF midranks with ties.
    let scores = BTreeMap::from([
        ("a".to_string(), 1.0),
        ("b".to_string(), 2.0),
        ("c".to_string(), 2.0),
        ("d".to_string(), 4.0),
    ]);
    let ecdf = empirical_cdf_quantiles(&scores).unwrap();
    assert_approx(ecdf["a"], 0.0, 1e-12, "ecdf min");
    assert_approx(ecdf["b"], 0.5, 1e-12, "ecdf tie b");
    assert_approx(ecdf["c"], 0.5, 1e-12, "ecdf tie c");
    assert_approx(ecdf["d"], 1.0, 1e-12, "ecdf max");
    assert_eq!(blend_label(0.70), "70:30");
    assert_eq!(blend_label(0.0), "0:100");
    assert_eq!(blend_label(1.0), "100:0");
}

#[test]
fn fail_closed_input_validation_rejects_malformed_inputs() {
    let prior = GammaPoissonPrior::default();
    let bounds = ZipfScaleBounds::default();
    let dcfg = DispersionConfig::default();

    // NaN / Inf / negative counts and exposures.
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.001] {
        assert!(gamma_poisson_posterior(bad, 2.4, &prior, &bounds, 0.05).is_err());
        assert!(
            estimate_sense_rate_mc(bad, 2.4, &prior, &SenseModel::Monosemous, 100, 0.05, 1)
                .is_err()
        );
    }
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        assert!(gamma_poisson_posterior(1.0, bad, &prior, &bounds, 0.05).is_err());
        assert!(gamma_poisson_posterior(
            1.0,
            2.4,
            &GammaPoissonPrior { a0: bad, b0: 1.0 },
            &bounds,
            0.05
        )
        .is_err());
        assert!(gamma_poisson_posterior(
            1.0,
            2.4,
            &GammaPoissonPrior { a0: 0.5, b0: bad },
            &bounds,
            0.05
        )
        .is_err());
        assert!(compute_dispersion(&[1.0, 1.0], &[bad, 1.0], &dcfg).is_err());
        assert!(compute_dispersion(
            &[1.0, 1.0],
            &[1.0, 1.0],
            &DispersionConfig {
                shrinkage_m: bad,
                ..dcfg
            }
        )
        .is_err());
    }

    // Bad Zipf bounds.
    assert!(normalize_zipf(
        3.0,
        &ZipfScaleBounds {
            z_min: 7.0,
            z_max: 7.0
        }
    )
    .is_err());
    assert!(normalize_zipf(
        3.0,
        &ZipfScaleBounds {
            z_min: 7.0,
            z_max: 1.0
        }
    )
    .is_err());
    assert!(normalize_zipf(f64::NAN, &bounds).is_err());

    // Bad dispersion inputs: empty totals, length mismatch, negative part count, out-of-range E0/beta.
    assert!(matches!(
        compute_dispersion(&[], &[], &dcfg),
        Err(FreqError::EmptyPartTotals)
    ));
    assert!(matches!(
        compute_dispersion(&[1.0], &[0.5, 0.5], &dcfg),
        Err(FreqError::PartLengthMismatch { .. })
    ));
    assert!(matches!(
        compute_dispersion(&[-1.0, 2.0], &[0.5, 0.5], &dcfg),
        Err(FreqError::InvalidPartCount { .. })
    ));
    assert!(compute_dispersion(
        &[1.0, 1.0],
        &[0.5, 0.5],
        &DispersionConfig {
            evenness_prior: 1.2,
            ..dcfg
        },
    )
    .is_err());
    assert!(compute_dispersion(
        &[1.0, 1.0],
        &[0.5, 0.5],
        &DispersionConfig {
            dispersion_weight: -0.1,
            ..dcfg
        },
    )
    .is_err());

    // Bad sense models and MC draws.
    assert!(estimate_sense_rate_mc(
        10.0,
        2.4,
        &prior,
        &SenseModel::UntaggedPolysemous {
            sense_k: 0,
            alpha_s: 0.5,
        },
        100,
        0.05,
        1,
    )
    .is_err());
    assert!(estimate_sense_rate_mc(
        10.0,
        2.4,
        &prior,
        &SenseModel::UntaggedPolysemous {
            sense_k: 2,
            alpha_s: 0.0,
        },
        100,
        0.05,
        1,
    )
    .is_err());
    assert!(estimate_sense_rate_mc(
        10.0,
        2.4,
        &prior,
        &SenseModel::AuditedSample {
            target_sense_index: 2,
            sample_counts: vec![10.0, 20.0],
            alpha_s: 0.5,
        },
        100,
        0.05,
        1,
    )
    .is_err());
    assert!(estimate_sense_rate_mc(
        10.0,
        2.4,
        &prior,
        &SenseModel::AuditedSample {
            target_sense_index: 0,
            sample_counts: vec![-1.0, 20.0],
            alpha_s: 0.5,
        },
        100,
        0.05,
        1,
    )
    .is_err());
    assert!(matches!(
        estimate_sense_rate_mc(10.0, 2.4, &prior, &SenseModel::Monosemous, 1, 0.05, 1),
        Err(FreqError::InvalidMcDraws { draws: 1 })
    ));

    // Bad LP inputs: missing both sources, empty Axes, invalid blend weights / u_min, duplicate lp_id.
    let cfg = FreqEngineConfig::default();
    let no_sources = LpFrequencyInput {
        lp_id: "lp:lex.sym-none.a".to_string(),
        kind: LpKind::LexemeSense,
        alignment_unit: "suw".to_string(),
        spoken: None,
        written: None,
        sense_model: SenseModel::Monosemous,
        register_profile: BTreeSet::new(),
        symbolic_fixture: true,
    };
    assert!(matches!(
        score_lp(&no_sources, &cfg),
        Err(FreqError::MissingBothSources { .. })
    ));

    let empty_axes = LpFrequencyInput {
        spoken: Some(SourceObservation {
            lemma_count: 5.0,
            exposure_millions: 2.4,
            dispersion: SourceDispersion::Axes { axes: vec![] },
            digest: None,
        }),
        ..no_sources.clone()
    };
    assert!(matches!(
        score_lp(&empty_axes, &cfg),
        Err(FreqError::EmptyDispersionAxes)
    ));

    let valid_lp = LpFrequencyInput {
        spoken: Some(fixed_obs(10.0, 2.4, 0.7)),
        ..no_sources
    };
    assert!(matches!(
        rank_and_partition_vocab(&[valid_lp.clone(), valid_lp.clone()], "unratified", &cfg),
        Err(FreqError::DuplicateLpId { .. })
    ));

    // Invalid config blend weight / u_min.
    assert!(score_lp(
        &valid_lp,
        &FreqEngineConfig {
            default_spoken_weight: 1.5,
            ..cfg.clone()
        }
    )
    .is_err());
    assert!(score_lp(&valid_lp, &FreqEngineConfig { u_min: 0.0, ..cfg }).is_err());

    // Invalid correlation / quantile probabilities.
    assert!(gamma_quantile(0.0, 1.0, 1.0).is_err());
    assert!(gamma_quantile(1.0, 1.0, 1.0).is_err());
    assert!(gamma_quantile(f64::NAN, 1.0, 1.0).is_err());
    assert!(kendall_tau_b(&[1.0, f64::NAN], &[1.0, 2.0]).is_err());
    assert!(spearman_rho(&[1.0], &[1.0, 2.0]).is_err());
}

#[test]
fn frequency_provenance_permits_personal_use_cataloged_and_blocks_uncataloged_with_cap_59() {
    use kg_contracts::HardCapKind;
    use kg_corpus::freq::{
        audit_frequency_provenance, rank_and_partition_vocab_with_provenance,
        FrequencySourceProvenance,
    };
    use kg_corpus::obligations::{
        ClearanceStatus, DistributionMode, ObligationViolation, SourceRightsRef,
    };
    use std::fs;
    use std::path::Path;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let hash_file = |rel: &str| {
        let bytes = fs::read(repo_root.join(rel)).expect("repo file readable");
        kg_contracts::sha256_hex(&bytes)
    };
    let cejc_sha = "1".repeat(64);
    let bccwj_sha = "2".repeat(64);
    let jmdict_sha = "3".repeat(64);

    let inputs = vec![
        LpFrequencyInput {
            lp_id: "lp:lex.mizu.water".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(SourceObservation {
                lemma_count: 180.0,
                exposure_millions: 2.4,
                dispersion: SourceDispersion::FixedEvenness { evenness: 0.85 },
                digest: Some(cejc_sha.clone()),
            }),
            written: Some(SourceObservation {
                lemma_count: 5200.0,
                exposure_millions: 104.3,
                dispersion: SourceDispersion::FixedEvenness { evenness: 0.80 },
                digest: Some(bccwj_sha.clone()),
            }),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::new(),
            symbolic_fixture: false,
        },
        LpFrequencyInput {
            lp_id: "lp:lex.taberu.eat".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(SourceObservation {
                lemma_count: 420.0,
                exposure_millions: 2.4,
                dispersion: SourceDispersion::FixedEvenness { evenness: 0.90 },
                digest: Some(cejc_sha.clone()),
            }),
            written: Some(SourceObservation {
                lemma_count: 9100.0,
                exposure_millions: 104.3,
                dispersion: SourceDispersion::FixedEvenness { evenness: 0.85 },
                digest: Some(bccwj_sha.clone()),
            }),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::new(),
            symbolic_fixture: false,
        },
    ];

    let valid_provenance = FrequencySourceProvenance {
        spoken_source: Some(SourceRightsRef {
            card_id: "ninjal-cejc".to_string(),
            data_card_ref: "docs/data-cards/cejc.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/cejc.md")),
            license: "Proprietary-NINJAL-Research-Education".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("cejc-wc-202209".to_string()),
            source_sha256: Some(cejc_sha.clone()),
            rights_notes: None,
        }),
        spoken_additional_sha256s: Vec::new(),
        written_source: Some(SourceRightsRef {
            card_id: "ninjal-bccwj".to_string(),
            data_card_ref: "docs/data-cards/bccwj.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/bccwj.md")),
            license: "Proprietary-NINJAL-Research-Education".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("bccwj-suw-1.0".to_string()),
            source_sha256: Some(bccwj_sha.clone()),
            rights_notes: None,
        }),
        written_additional_sha256s: Vec::new(),
        auxiliary_sources: vec![SourceRightsRef {
            card_id: "edrdg-jmdict".to_string(),
            data_card_ref: "docs/data-cards/jmdict-edrdg.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/jmdict-edrdg.md")),
            license: "CC-BY-SA-4.0".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("JMdict_e-2026-12".to_string()),
            source_sha256: Some(jmdict_sha),
            rights_notes: None,
        }],
    };

    let cfg = FreqEngineConfig {
        mc_draws: 100,
        ..FreqEngineConfig::default()
    };
    let ok_audit = audit_frequency_provenance(&inputs, &valid_provenance, Some(&repo_root));
    assert!(ok_audit.valid, "violations: {:?}", ok_audit.violations);
    assert!(ok_audit.active_caps.is_empty());

    let ranked = rank_and_partition_vocab_with_provenance(
        &inputs,
        &valid_provenance,
        Some(&repo_root),
        "unratified",
        &cfg,
    )
    .expect("cataloged personal-use provenance must permit ranking");
    assert_eq!(ranked.artifacts.len(), 2);

    // Negative 1: Uncataloged spoken source fails closed with cap 59.
    let mut uncat_prov = valid_provenance.clone();
    uncat_prov.spoken_source.as_mut().unwrap().card_id = "uncataloged-subtitles".to_string();
    uncat_prov.spoken_source.as_mut().unwrap().data_card_ref =
        "docs/data-cards/uncataloged-subtitles.md".to_string();
    let bad_uncat = audit_frequency_provenance(&inputs, &uncat_prov, Some(&repo_root));
    assert!(!bad_uncat.valid);
    assert!(bad_uncat
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));
    assert!(matches!(
        rank_and_partition_vocab_with_provenance(
            &inputs,
            &uncat_prov,
            Some(&repo_root),
            "unratified",
            &cfg
        ),
        Err(FreqError::RightsViolation { .. })
    ));

    // Negative 2: Missing spoken provenance when inputs include spoken counts fails closed with cap 59.
    let mut missing_spoken = valid_provenance.clone();
    missing_spoken.spoken_source = None;
    let bad_missing = audit_frequency_provenance(&inputs, &missing_spoken, Some(&repo_root));
    assert!(!bad_missing.valid);
    assert!(bad_missing
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // Negative 3: Observation SHA-256 mismatch against cataloged source_sha256 fails closed with cap 59.
    let mut mismatched_inputs = inputs.clone();
    mismatched_inputs[0].spoken.as_mut().unwrap().digest = Some("f".repeat(64));
    let bad_sha =
        audit_frequency_provenance(&mismatched_inputs, &valid_provenance, Some(&repo_root));
    assert!(!bad_sha.valid);
    assert!(bad_sha
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::UncatalogedPersonalUseSource { .. })));
    assert!(bad_sha
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // Negative 4: Rejected Tatoeba source fails closed with cap 59 even under PersonalUseCataloged.
    let mut tatoeba_prov = valid_provenance;
    tatoeba_prov.auxiliary_sources.push(SourceRightsRef {
        card_id: "tatoeba-tanaka-rejected".to_string(),
        data_card_ref: "docs/data-cards/tatoeba-tanaka-rejected.md".to_string(),
        data_card_sha256: Some(hash_file("docs/data-cards/tatoeba-tanaka-rejected.md")),
        license: "CC-BY-2.0-FR".to_string(),
        distribution_mode: DistributionMode::PersonalUseCataloged,
        mit_repo_redistributable: false,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: Some("2026".to_string()),
        source_sha256: Some("9".repeat(64)),
        rights_notes: None,
    });
    let bad_tat = audit_frequency_provenance(&inputs, &tatoeba_prov, Some(&repo_root));
    assert!(!bad_tat.valid);
    assert!(bad_tat.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::RejectedSourceCardProhibited { card_id }
            if card_id == "tatoeba-tanaka-rejected"
    )));
    assert!(bad_tat
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));
}

fn reference_kendall_tau_b_quadratic(xs: &[f64], ys: &[f64]) -> Option<f64> {
    use std::cmp::Ordering;
    let norm = |v: f64| if v == 0.0 { 0.0 } else { v };
    let n = xs.len();
    if n < 2 {
        return None;
    }
    let mut concordant = 0i128;
    let mut discordant = 0i128;
    let mut ties_x = 0i128;
    let mut ties_y = 0i128;
    let mut ties_xy = 0i128;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = norm(xs[i]).total_cmp(&norm(xs[j]));
            let dy = norm(ys[i]).total_cmp(&norm(ys[j]));
            match (dx, dy) {
                (Ordering::Equal, Ordering::Equal) => ties_xy += 1,
                (Ordering::Equal, _) => ties_x += 1,
                (_, Ordering::Equal) => ties_y += 1,
                (a, b) if a == b => concordant += 1,
                _ => discordant += 1,
            }
        }
    }
    let n0 = (n as i128) * ((n as i128) - 1) / 2;
    let n1 = ties_x + ties_xy;
    let n2 = ties_y + ties_xy;
    let denom = (((n0 - n1) as f64) * ((n0 - n2) as f64)).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    let val = (((concordant - discordant) as f64) / denom).clamp(-1.0, 1.0);
    Some(norm(val))
}

#[test]
fn kendall_tau_b_knight_matches_quadratic_reference_randomized_and_tie_heavy() {
    use kg_corpus::freq::DetPrng;

    let edge_cases: Vec<(Vec<f64>, Vec<f64>)> = vec![
        (vec![], vec![]),
        (vec![1.0], vec![2.0]),
        (vec![1.0, 1.0], vec![1.0, 1.0]),
        (vec![1.0, 1.0, 1.0], vec![1.0, 2.0, 3.0]),
        (vec![1.0, 2.0, 3.0], vec![5.0, 5.0, 5.0]),
        (vec![-0.0, 0.0, 1.0, -0.0], vec![0.0, -0.0, 1.0, 0.0]),
        (vec![-0.0, 0.0], vec![1.0, 2.0]),
        (vec![1.0, 1.0, 2.0, 2.0], vec![2.0, 2.0, 1.0, 1.0]),
        (vec![1.0, 1.0, 2.0, 2.0], vec![1.0, 2.0, 1.0, 2.0]),
        (vec![1.0, 1.0, 1.0, 2.0, 2.0], vec![3.0, 1.0, 2.0, 2.0, 1.0]),
        (
            vec![0.01, 0.01, 0.01, 0.01, 0.2, 0.2, 0.9],
            vec![0.01, 0.01, 0.01, 0.1, 0.01, 0.2, 0.9],
        ),
    ];
    for (idx, (xs, ys)) in edge_cases.iter().enumerate() {
        let expected = reference_kendall_tau_b_quadratic(xs, ys);
        let actual = kendall_tau_b(xs, ys).expect("finite equal-length slice");
        assert_eq!(
            actual.map(f64::to_bits),
            expected.map(f64::to_bits),
            "edge case {idx}: actual={actual:?} expected={expected:?}"
        );
        // Symmetry: tau_b(x, y) == tau_b(y, x).
        let swapped = kendall_tau_b(ys, xs).expect("finite swapped slice");
        assert_eq!(
            swapped.map(f64::to_bits),
            expected.map(f64::to_bits),
            "edge case {idx} swapped: swapped={swapped:?} expected={expected:?}"
        );
    }

    let mut rng = DetPrng::new(0x5EED_7A0B_0001);
    for trial in 0..400usize {
        let n = (rng.next_u64() as usize) % 250;
        let mode = trial % 5;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            let (x, y) = match mode {
                // Continuous distinct-ish floats.
                0 => (rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0),
                // Binary heavy ties (lots of x, y, and joint ties).
                1 => ((rng.next_u64() % 2) as f64, (rng.next_u64() % 2) as f64),
                // Small discrete alphabet (3x3).
                2 => ((rng.next_u64() % 3) as f64, (rng.next_u64() % 3) as f64),
                // Asymmetric ties: x heavily tied, y continuous.
                3 => ((rng.next_u64() % 4) as f64, rng.next_f64()),
                // Floor-clamped u_freq-like distribution with -0.0/0.0 mixed in.
                _ => {
                    let rx = rng.next_u64() % 10;
                    let ry = rng.next_u64() % 10;
                    let x = match rx {
                        0..=3 => -0.0,
                        4 => 0.0,
                        _ => (rx as f64) * 0.1,
                    };
                    let y = match ry {
                        0..=3 => 0.0,
                        4 => -0.0,
                        _ => (ry as f64) * 0.1,
                    };
                    (x, y)
                }
            };
            xs.push(x);
            ys.push(y);
        }
        let expected = reference_kendall_tau_b_quadratic(&xs, &ys);
        let actual = kendall_tau_b(&xs, &ys).expect("finite equal-length slice");
        assert_eq!(
            actual.map(f64::to_bits),
            expected.map(f64::to_bits),
            "trial {trial} (n={n}, mode={mode}): actual={actual:?} expected={expected:?}"
        );
    }

    // Error paths remain fail-closed.
    assert!(kendall_tau_b(&[1.0, 2.0], &[1.0]).is_err());
    assert!(kendall_tau_b(&[1.0, f64::INFINITY], &[1.0, 2.0]).is_err());
    assert!(kendall_tau_b(&[1.0, 2.0], &[f64::NEG_INFINITY, 2.0]).is_err());
}

#[test]
fn frequency_provenance_supports_companion_archive_sha256s_and_rejects_unpinned() {
    use kg_contracts::HardCapKind;
    use kg_corpus::freq::{
        audit_frequency_provenance, audit_utility_artifacts_provenance,
        rank_and_partition_vocab_with_provenance, FrequencySourceProvenance,
    };
    use kg_corpus::obligations::{
        ClearanceStatus, DistributionMode, ObligationViolation, SourceRightsRef,
    };
    use std::fs;
    use std::path::Path;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bccwj_card_sha =
        kg_contracts::sha256_hex(&fs::read(repo_root.join("docs/data-cards/bccwj.md")).unwrap());
    let suw_sha = "a".repeat(64);
    let luw_sha = "b".repeat(64);
    let rogue_sha = "c".repeat(64);

    let inputs = vec![
        LpFrequencyInput {
            lp_id: "lp:lex.mizu.water".to_string(),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: None,
            written: Some(SourceObservation {
                lemma_count: 5000.0,
                exposure_millions: 104.3,
                dispersion: SourceDispersion::FixedEvenness { evenness: 0.8 },
                digest: Some(suw_sha.clone()),
            }),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::new(),
            symbolic_fixture: false,
        },
        LpFrequencyInput {
            lp_id: "lp:colloc.ki-ni-naru.on-mind".to_string(),
            kind: LpKind::Collocation,
            alignment_unit: "luw".to_string(),
            spoken: None,
            written: Some(SourceObservation {
                lemma_count: 1200.0,
                exposure_millions: 83.3,
                dispersion: SourceDispersion::FixedEvenness { evenness: 0.75 },
                digest: Some(luw_sha.clone()),
            }),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::new(),
            symbolic_fixture: false,
        },
    ];

    let mut prov = FrequencySourceProvenance {
        written_source: Some(SourceRightsRef {
            card_id: "ninjal-bccwj".to_string(),
            data_card_ref: "docs/data-cards/bccwj.md".to_string(),
            data_card_sha256: Some(bccwj_card_sha),
            license: "CC-BY-NC-ND-3.0-NINJAL-Research-Education".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("bccwj-ver1_0".to_string()),
            source_sha256: Some(suw_sha),
            rights_notes: None,
        }),
        ..FrequencySourceProvenance::default()
    };

    // Without LUW companion SHA-256, LUW observation fails closed with cap 59.
    let missing_luw = audit_frequency_provenance(&inputs, &prov, Some(&repo_root));
    assert!(!missing_luw.valid);
    assert!(missing_luw
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

    // With LUW companion SHA-256 pinned, both SUW and LUW observations pass.
    prov.written_additional_sha256s = vec![luw_sha];
    let ok = audit_frequency_provenance(&inputs, &prov, Some(&repo_root));
    assert!(ok.valid, "violations: {:?}", ok.violations);

    let cfg = FreqEngineConfig {
        mc_draws: 50,
        ..FreqEngineConfig::default()
    };
    let ranked = rank_and_partition_vocab_with_provenance(
        &inputs,
        &prov,
        Some(&repo_root),
        "unratified",
        &cfg,
    )
    .expect("ranking with companion LUW SHA-256 must pass");
    let art_ok = audit_utility_artifacts_provenance(&ranked.artifacts, &prov, Some(&repo_root));
    assert!(art_ok.valid, "violations: {:?}", art_ok.violations);

    // Unpinned digest on an artifact fails closed with cap 59.
    let mut tampered = ranked.artifacts;
    tampered[0].sources.bccwj.as_mut().unwrap().digest = Some(rogue_sha);
    let art_bad = audit_utility_artifacts_provenance(&tampered, &prov, Some(&repo_root));
    assert!(!art_bad.valid);
    assert!(art_bad
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

    // Companion SHA-256 without a written_source card fails closed with cap 59.
    let orphan_prov = FrequencySourceProvenance {
        written_additional_sha256s: vec!["d".repeat(64)],
        ..FrequencySourceProvenance::default()
    };
    let orphan_rep = audit_frequency_provenance(&inputs, &orphan_prov, Some(&repo_root));
    assert!(!orphan_rep.valid);
    assert!(orphan_rep.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::UncatalogedPersonalUseSource { card_id, .. }
            if card_id == "missing-written-source"
    )));

    // Malformed companion SHA-256 fails closed with cap 59.
    let mut bad_hex = prov;
    bad_hex.written_additional_sha256s = vec!["not-a-sha256".to_string()];
    let bad_hex_rep = audit_frequency_provenance(&inputs, &bad_hex, Some(&repo_root));
    assert!(!bad_hex_rep.valid);
    assert!(bad_hex_rep
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::InvalidSha256 { .. })));
    assert!(bad_hex_rep
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));
}
