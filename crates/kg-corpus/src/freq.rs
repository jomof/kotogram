//! Row 3 frequency-ranking and LP utility mathematical engine
//! (`docs/spec/frequency-ranking.md` §2.3, §3–§6; `kotogram-lp-utility/v1`).
//!
//! All computations in this module are pure-Rust (`std` + already-locked
//! `kg-corpus` dependencies only), deterministic (`BTreeMap`/`BTreeSet` and
//! fixed-seed SHA-256-derived `SplitMix64` streams), free of wall-clock or I/O
//! access, and fail-closed on malformed inputs (`NaN`, `±Inf`, negative counts,
//! empty or non-positive register totals, and non-positive hyperparameters).
//!
//! Row 3 disjoint 5-tier assignment delegates read-only to
//! [`crate::obligations::partition_vocab`] and
//! [`crate::obligations::partition_vocab_with_rule`] without altering any
//! obligation contract.

use crate::error::CorpusError;
use crate::obligations::{
    partition_vocab, partition_vocab_with_rule, scan_json_for_embedded_payloads,
    validate_source_rights_card, verify_source_cards_on_disk, ObligationViolation, PartitionInput,
    PartitionResult, SourceRightsRef, TierPartitionRule, VocabTier,
    DEFAULT_U_MIN as OBLIGATIONS_DEFAULT_U_MIN,
};
use kg_contracts::{normalize_sha256, HardCapKind, HardCapSignal, LpKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{LN_10, PI};
use std::path::Path;
use thiserror::Error;

/// Canonical artifact schema identifier for derived LP utility outputs (§6.4).
pub const LP_UTILITY_SCHEMA: &str = "kotogram-lp-utility/v1";

/// Default Gamma-Poisson shape prior `a_0` (`r_0 = 0.5 ppm`, `M_0 = 1.0 M`; §3).
pub const DEFAULT_PRIOR_A0: f64 = 0.5;

/// Default Gamma-Poisson rate prior `b_0` in million-token pseudo-exposure (§3).
pub const DEFAULT_PRIOR_B0: f64 = 1.0;

/// Default lower Zipf normalization bound (`log10` per billion; §3).
pub const DEFAULT_ZIPF_MIN: f64 = 1.0;

/// Default upper Zipf normalization bound (`log10` per billion; §3).
pub const DEFAULT_ZIPF_MAX: f64 = 7.0;

/// Default dispersion evenness stratum prior `E_0` (§4.2).
pub const DEFAULT_EVENNESS_PRIOR: f64 = 0.60;

/// Default dispersion small-count shrinkage pseudo-count `m_d` (§4.2).
pub const DEFAULT_DISPERSION_SHRINKAGE_M: f64 = 10.0;

/// Default dispersion adjustment weight `beta_d` (§4.2).
pub const DEFAULT_DISPERSION_WEIGHT: f64 = 0.50;

/// Default symmetric Dirichlet concentration `alpha_s` for sense shares (§2.3).
pub const DEFAULT_SENSE_ALPHA: f64 = 0.5;

/// Default Zipf threshold triggering Tier-1 sense audit for untagged lemmas (§2.3).
pub const DEFAULT_SENSE_AUDIT_ZIPF_THRESHOLD: f64 = 4.5;

/// Default minimum sense count `K` triggering Tier-1 sense audit (§2.3).
pub const DEFAULT_SENSE_AUDIT_MIN_K: u32 = 3;

/// Default Monte Carlo sample size for uncertainty propagation (§2.3, §6.3).
pub const DEFAULT_MC_DRAWS: usize = 2_000;

/// Default two-sided credible-interval tail mass (`0.05` => 95% CI).
pub const DEFAULT_CI_ALPHA: f64 = 0.05;

/// Default normal multiplier for 95% Wilson score intervals (§5.1).
pub const DEFAULT_WILSON_Z: f64 = 1.96;

/// Default minimum audited precision for grammar detectors (§5.2).
pub const DEFAULT_GRAMMAR_MIN_PRECISION: f64 = 0.80;

/// Default minimum audited recall for grammar detectors (§5.2).
pub const DEFAULT_GRAMMAR_MIN_RECALL: f64 = 0.70;

/// Default provisional spoken weight (`70:30` spoken:written blend; §6.1).
pub const DEFAULT_SPOKEN_WEIGHT: f64 = 0.70;

/// Canonical minimum frequency utility floor (`u_min = 0.01`; §6.3).
pub const DEFAULT_U_MIN: f64 = OBLIGATIONS_DEFAULT_U_MIN;

/// Default deterministic PRNG seed (`"KOTOFREQ"` in ASCII hex).
pub const DEFAULT_FREQ_SEED: u64 = 0x4B4F_544F_4652_4551;

/// Canonical 7-point sensitivity grid spoken weights (§6.2).
pub const CANONICAL_SENSITIVITY_WEIGHTS: [f64; 7] = [0.50, 0.60, 0.70, 0.80, 0.85, 0.00, 1.00];

/// Interior 5-point sensitivity weights used for `rank_volatility_50_85` (§6.2, §6.4).
pub const INTERIOR_SENSITIVITY_WEIGHTS: [f64; 5] = [0.50, 0.60, 0.70, 0.80, 0.85];

/// Default top-`K` cutoffs for Jaccard overlap diagnostics (§6.2).
pub const DEFAULT_TOP_K_CUTOFFS: [usize; 4] = [100, 500, 2_000, 5_000];

/// Register tags designating strictly written or formal-only domains (§6.1).
pub const WRITTEN_ONLY_REGISTER_TAGS: &[&str] = &["written", "formal", "kenjougo", "sonkeigo"];

/// Minimum posterior shape `a` above which delta-method Zipf CI sanity checks
/// are reported alongside exact Gamma quantiles (§3).
const DELTA_METHOD_MIN_SHAPE: f64 = 10.0;

/// Threshold above which `gamma_quantile` switches from exact series/CF Newton
/// to the 5-term Cornish-Fisher expansion (agrees to `< 1e-12` at the seam).
const LARGE_SHAPE_CF_THRESHOLD: f64 = 1_000_000.0;

/// Fail-closed validation and numerical errors from the frequency-ranking engine.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FreqError {
    #[error("invalid hyperparameter `{name}`: {detail}")]
    InvalidHyperparameter { name: &'static str, detail: String },

    #[error("invalid count `{field}`: must be finite and >= 0.0, got {value}")]
    InvalidCount { field: &'static str, value: f64 },

    #[error("invalid exposure `{field}`: must be finite and > 0.0, got {value}")]
    InvalidExposure { field: &'static str, value: f64 },

    #[error("dispersion part_totals must be non-empty")]
    EmptyPartTotals,

    #[error(
        "dispersion length mismatch: part_counts ({counts_len}) != part_totals ({totals_len})"
    )]
    PartLengthMismatch {
        counts_len: usize,
        totals_len: usize,
    },

    #[error(
        "invalid dispersion part total at index {index}: must be finite and > 0.0, got {value}"
    )]
    InvalidPartTotal { index: usize, value: f64 },

    #[error(
        "invalid dispersion part count at index {index}: must be finite and >= 0.0, got {value}"
    )]
    InvalidPartCount { index: usize, value: f64 },

    #[error("invalid evenness value: must be finite and in [0.0, 1.0], got {value}")]
    InvalidEvenness { value: f64 },

    #[error("dispersion axes list must be non-empty (use SourceDispersion::PriorOnly if omitted)")]
    EmptyDispersionAxes,

    #[error("invalid sense model: {detail}")]
    InvalidSenseModel { detail: String },

    #[error("invalid blend weight: must be finite and in [0.0, 1.0], got {value}")]
    InvalidBlendWeight { value: f64 },

    #[error(
        "LP `{lp_id}` must provide at least one corpus source observation (spoken or written)"
    )]
    MissingBothSources { lp_id: String },

    #[error("duplicate lp_id `{lp_id}` in frequency batch")]
    DuplicateLpId { lp_id: String },

    #[error("invalid lp_id `{lp_id}`: {detail}")]
    InvalidLpId { lp_id: String, detail: String },

    #[error("invalid grammar opportunity observation for `{lp_id}`: {detail}")]
    InvalidGrammarObservation { lp_id: String, detail: String },

    #[error("invalid probability `{name}`: must be finite and in (0.0, 1.0), got {value}")]
    InvalidProbability { name: &'static str, value: f64 },

    #[error("invalid Monte Carlo draw count: must be >= 2, got {draws}")]
    InvalidMcDraws { draws: usize },

    #[error("invalid input slice `{name}`: {detail}")]
    InvalidInputSlice { name: &'static str, detail: String },

    #[error("numerical solver failure: {detail}")]
    NumericalFailure { detail: String },

    #[error("utility artifact failed raw-payload/rights guard ({count} violation(s)): {summary}")]
    PayloadGuardViolation { count: usize, summary: String },

    #[error("frequency source provenance failed licensing/catalog guard ({count} violation(s)): {summary}")]
    RightsViolation { count: usize, summary: String },

    #[error("Row 3 vocabulary partition failed: {0}")]
    PartitionFailed(#[from] CorpusError),
}

/// Deterministic 64-bit PRNG (`SplitMix64`) with SHA-256 stream derivation and
/// pure-Rust Marsaglia-Tsang Gamma / log-space Dirichlet samplers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetPrng {
    state: u64,
}

impl DetPrng {
    /// Creates a generator directly from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derives an order-independent sub-stream from `(base_seed, key, domain_tag)`
    /// via SHA-256 so reordering inputs never shifts per-LP Monte Carlo draws.
    pub fn derive(base_seed: u64, key: &str, domain_tag: &str) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"kotogram-freq-prng/v1\0");
        hasher.update(base_seed.to_le_bytes());
        hasher.update((domain_tag.len() as u64).to_le_bytes());
        hasher.update(domain_tag.as_bytes());
        hasher.update(b"\0");
        hasher.update((key.len() as u64).to_le_bytes());
        hasher.update(key.as_bytes());
        let digest = hasher.finalize();
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&digest[..8]);
        Self {
            state: u64::from_le_bytes(bytes),
        }
    }

    /// Returns the next pseudorandom `u64` via SplitMix64.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        let mantissa = self.next_u64() >> 11;
        (mantissa as f64) / ((1u64 << 53) as f64)
    }

    /// Returns a uniform `f64` strictly in `(0.0, 1.0)` (safe for `ln`).
    pub fn next_open01(&mut self) -> f64 {
        let mantissa = self.next_u64() >> 11;
        ((mantissa as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Draws a standard normal variate `N(0, 1)` via Box-Muller.
    pub fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// Samples `ln(X)` where `X ~ Gamma(shape, rate = 1.0)` using Marsaglia-Tsang (2000).
    ///
    /// Operating in log space prevents underflow to `0.0` when `shape` is very small
    /// (`shape << 1`), keeping downstream Dirichlet normalization and Zipf logs finite.
    pub fn sample_ln_gamma_unit(&mut self, shape: f64) -> Result<f64, FreqError> {
        validate_positive_finite("shape", shape)?;
        if shape >= 1.0 {
            let x = self.sample_gamma_ge_one(shape);
            Ok(x.ln())
        } else {
            let boosted = self.sample_gamma_ge_one(shape + 1.0);
            let u = self.next_open01();
            Ok(boosted.ln() + u.ln() / shape)
        }
    }

    /// Samples `X ~ Gamma(shape, rate = 1.0)` via Marsaglia-Tsang (2000).
    pub fn sample_gamma_unit(&mut self, shape: f64) -> Result<f64, FreqError> {
        Ok(self.sample_ln_gamma_unit(shape)?.exp())
    }

    /// Samples `ln(X)` where `X ~ Gamma(shape, rate)` (rate parameterization).
    pub fn sample_ln_gamma(&mut self, shape: f64, rate: f64) -> Result<f64, FreqError> {
        validate_positive_finite("shape", shape)?;
        validate_positive_finite("rate", rate)?;
        Ok(self.sample_ln_gamma_unit(shape)? - rate.ln())
    }

    /// Samples `X ~ Gamma(shape, rate)` (rate parameterization).
    pub fn sample_gamma(&mut self, shape: f64, rate: f64) -> Result<f64, FreqError> {
        Ok(self.sample_ln_gamma(shape, rate)?.exp())
    }

    /// Samples `(ln(theta), theta)` for `theta ~ Beta(alpha, beta)` via log-space
    /// Gammas and log-sum-exp normalization (immune to underflow for tiny `alpha`/`beta`).
    pub fn sample_beta_with_ln(&mut self, alpha: f64, beta: f64) -> Result<(f64, f64), FreqError> {
        validate_positive_finite("alpha", alpha)?;
        validate_positive_finite("beta", beta)?;
        let lg1 = self.sample_ln_gamma_unit(alpha)?;
        let lg2 = self.sample_ln_gamma_unit(beta)?;
        let lse = log_sum_exp_pair(lg1, lg2);
        let ln_theta = (lg1 - lse).min(0.0);
        let theta = ln_theta.exp().clamp(0.0, 1.0);
        Ok((ln_theta, theta))
    }

    /// Samples a full `K`-dimensional vector from `Dirichlet(alphas)` using
    /// log-space Gammas and log-sum-exp normalization.
    pub fn sample_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>, FreqError> {
        if alphas.is_empty() {
            return Err(FreqError::InvalidSenseModel {
                detail: "Dirichlet alpha vector must be non-empty".to_string(),
            });
        }
        let mut log_g = Vec::with_capacity(alphas.len());
        let mut max_lg = f64::NEG_INFINITY;
        for (idx, &a) in alphas.iter().enumerate() {
            if !a.is_finite() || a <= 0.0 {
                return Err(FreqError::InvalidSenseModel {
                    detail: format!("Dirichlet alpha[{idx}] must be finite and > 0.0, got {a}"),
                });
            }
            let lg = self.sample_ln_gamma_unit(a)?;
            if lg > max_lg {
                max_lg = lg;
            }
            log_g.push(lg);
        }
        let sum_exp: f64 = log_g.iter().map(|&lg| (lg - max_lg).exp()).sum();
        let lse = max_lg + sum_exp.ln();
        let mut probs: Vec<f64> = log_g
            .into_iter()
            .map(|lg| (lg - lse).exp().clamp(0.0, 1.0))
            .collect();
        let total: f64 = probs.iter().sum();
        if total > 0.0 && total.is_finite() {
            for p in &mut probs {
                *p /= total;
            }
        }
        Ok(probs)
    }

    /// Samples a Poisson count for optional dispersion bootstrap audits.
    fn sample_poisson(&mut self, lambda: f64) -> f64 {
        if lambda <= 0.0 || !lambda.is_finite() {
            return 0.0;
        }
        if lambda < 30.0 {
            let limit = (-lambda).exp();
            let mut k = 0u64;
            let mut prod = 1.0;
            loop {
                k += 1;
                prod *= self.next_open01();
                if prod <= limit {
                    return (k - 1) as f64;
                }
            }
        } else {
            let z = self.next_standard_normal();
            (lambda + lambda.sqrt() * z).round().max(0.0)
        }
    }

    fn sample_gamma_ge_one(&mut self, shape: f64) -> f64 {
        let d = shape - (1.0 / 3.0);
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }
}

/// Computes `ln(Gamma(z))` for `z > 0` via the Lanczos approximation (`g = 7`, `n = 9`).
pub fn ln_gamma(z: f64) -> Result<f64, FreqError> {
    validate_positive_finite("z", z)?;
    Ok(ln_gamma_unchecked(z))
}

fn ln_gamma_unchecked(z: f64) -> f64 {
    const LANCZOS_G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if z < 0.5 {
        return (PI / (PI * z).sin()).ln() - ln_gamma_unchecked(1.0 - z);
    }

    let z_minus_1 = z - 1.0;
    let mut sum = COEFFS[0];
    for (idx, &coeff) in COEFFS.iter().enumerate().skip(1) {
        sum += coeff / (z_minus_1 + idx as f64);
    }
    let t = z_minus_1 + LANCZOS_G + 0.5;
    0.5 * (2.0 * PI).ln() + (z_minus_1 + 0.5) * t.ln() - t + sum.ln()
}

/// Computes the lower regularized incomplete gamma `P(shape, x) = gamma(shape, x) / Gamma(shape)`.
pub fn regularized_gamma_p(shape: f64, x: f64) -> Result<f64, FreqError> {
    validate_positive_finite("shape", shape)?;
    if !x.is_finite() || x < 0.0 {
        return Err(FreqError::InvalidHyperparameter {
            name: "x",
            detail: format!("must be finite and >= 0.0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < shape + 1.0 {
        gamma_p_series(shape, x)
    } else {
        Ok((1.0 - gamma_q_cf(shape, x)?).clamp(0.0, 1.0))
    }
}

/// Computes the upper regularized incomplete gamma `Q(shape, x) = 1 - P(shape, x)`.
pub fn regularized_gamma_q(shape: f64, x: f64) -> Result<f64, FreqError> {
    validate_positive_finite("shape", shape)?;
    if !x.is_finite() || x < 0.0 {
        return Err(FreqError::InvalidHyperparameter {
            name: "x",
            detail: format!("must be finite and >= 0.0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < shape + 1.0 {
        Ok((1.0 - gamma_p_series(shape, x)?).clamp(0.0, 1.0))
    } else {
        gamma_q_cf(shape, x)
    }
}

fn gamma_p_series(a: f64, x: f64) -> Result<f64, FreqError> {
    let ln_prefactor = a * x.ln() - x - ln_gamma_unchecked(a);
    if ln_prefactor < -745.0 {
        return Ok(0.0);
    }
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    const MAX_ITER: usize = 200_000;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            return Ok((sum * ln_prefactor.exp()).clamp(0.0, 1.0));
        }
    }
    Err(FreqError::NumericalFailure {
        detail: format!("gamma_p_series failed to converge for a={a}, x={x}"),
    })
}

fn gamma_q_cf(a: f64, x: f64) -> Result<f64, FreqError> {
    let ln_prefactor = a * x.ln() - x - ln_gamma_unchecked(a);
    if ln_prefactor < -745.0 {
        return Ok(0.0);
    }
    const TINY: f64 = 1e-300;
    const MAX_ITER: usize = 200_000;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = if b.abs() < TINY { 1.0 / TINY } else { 1.0 / b };
    let mut h = d;
    for i in 1..=MAX_ITER {
        let i_f = i as f64;
        let an = -i_f * (i_f - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= 1e-15 {
            return Ok((ln_prefactor.exp() * h).clamp(0.0, 1.0));
        }
    }
    Err(FreqError::NumericalFailure {
        detail: format!("gamma_q_cf failed to converge for a={a}, x={x}"),
    })
}

/// Inverse standard normal CDF via Acklam's rational approximation.
fn standard_normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.024_25;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Computes the exact quantile `F^{-1}_Gamma(p; shape, rate)` for `p in (0, 1)`.
///
/// Solves `P(shape, exp(u)) = p` (or `Q(shape, exp(u)) = 1 - p` in the upper
/// tail) via safeguarded Newton-Raphson with bisection fallback in `u = ln(x)`
/// space so intermediate iterates remain strictly positive and accurate in
/// extreme left/right tails.
pub fn gamma_quantile(p: f64, shape: f64, rate: f64) -> Result<f64, FreqError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(FreqError::InvalidProbability {
            name: "p",
            value: p,
        });
    }
    validate_positive_finite("shape", shape)?;
    validate_positive_finite("rate", rate)?;

    if shape >= LARGE_SHAPE_CF_THRESHOLD {
        let z = standard_normal_quantile(p);
        let s = shape.sqrt();
        let w = z + (z * z - 1.0) / (3.0 * s) + (z.powi(3) - 7.0 * z) / (36.0 * shape)
            - (3.0 * z.powi(4) + 7.0 * z * z - 16.0) / (810.0 * shape * s)
            + (9.0 * z.powi(5) + 256.0 * z.powi(3) - 433.0 * z) / (38_880.0 * shape * shape);
        let x = (shape + s * w).max(f64::MIN_POSITIVE);
        return Ok(x / rate);
    }

    let use_upper = p > 0.5;
    let q_target = 1.0 - p;
    let ln_g = ln_gamma_unchecked(shape);

    // Build an initial estimate in u = ln(x) space.
    let mut u = if shape > 1.0 {
        let z = standard_normal_quantile(p);
        let one_over_9a = 1.0 / (9.0 * shape);
        let wh = 1.0 - one_over_9a + z * one_over_9a.sqrt();
        if wh > 0.05 {
            (shape * wh * wh * wh).ln()
        } else {
            (p.ln() + ln_gamma_unchecked(shape + 1.0)) / shape
        }
    } else if !use_upper {
        (p.ln() + ln_gamma_unchecked(shape + 1.0)) / shape
    } else {
        (-q_target.ln()).max(1e-6).ln()
    };

    let eval_f = |u_val: f64| -> Result<f64, FreqError> {
        let x = u_val.exp();
        if use_upper {
            Ok(q_target - regularized_gamma_q(shape, x)?)
        } else {
            Ok(regularized_gamma_p(shape, x)? - p)
        }
    };

    // Establish a strict sign-change bracket `[lo, hi]` around the root.
    let mut lo = u;
    let mut hi = u;
    let f_init = eval_f(u)?;
    if f_init.abs() <= 1e-15 {
        return Ok(u.exp() / rate);
    }
    let mut step = 0.5;
    if f_init < 0.0 {
        loop {
            hi += step;
            if hi > 700.0 {
                return Err(FreqError::NumericalFailure {
                    detail: format!("failed to bracket upper gamma quantile for a={shape}, p={p}"),
                });
            }
            if eval_f(hi)? >= 0.0 {
                break;
            }
            lo = hi;
            step *= 2.0;
        }
    } else {
        loop {
            lo -= step;
            if lo < -700.0 {
                return Err(FreqError::NumericalFailure {
                    detail: format!("failed to bracket lower gamma quantile for a={shape}, p={p}"),
                });
            }
            if eval_f(lo)? <= 0.0 {
                break;
            }
            hi = lo;
            step *= 2.0;
        }
    }

    u = 0.5 * (lo + hi);
    for _ in 0..128 {
        let f = eval_f(u)?;
        let scale = if use_upper { q_target } else { p };
        if f.abs() <= 1e-13 * scale.max(1e-15) || (hi - lo) <= 1e-13 {
            break;
        }
        if f < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let x = u.exp();
        let ln_df = shape * u - x - ln_g;
        let df = if ln_df > -700.0 && ln_df < 700.0 {
            ln_df.exp()
        } else {
            0.0
        };
        let next_u = if df > 0.0 && df.is_finite() {
            let cand = u - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        u = next_u;
    }

    let x = u.exp();
    if !x.is_finite() || x <= 0.0 {
        return Err(FreqError::NumericalFailure {
            detail: format!("non-positive gamma quantile computed for a={shape}, p={p}"),
        });
    }
    Ok(x / rate)
}

/// Converts a positive occurrence rate in ppm (occurrences per million tokens)
/// to the van Heuven et al. (2014) Zipf scale (`log10` per billion tokens = `log10(ppm) + 3.0`).
pub fn rate_ppm_to_zipf(rate_ppm: f64) -> Result<f64, FreqError> {
    validate_positive_finite("rate_ppm", rate_ppm)?;
    Ok(normalize_zero(rate_ppm.log10() + 3.0))
}

/// Gamma-Poisson Empirical Bayes prior hyperparameters `(a_0, b_0)` (§3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GammaPoissonPrior {
    /// Prior shape `a_0 = r_0 * M_0` (strictly `> 0.0`).
    pub a0: f64,
    /// Prior rate / pseudo-exposure `b_0 = M_0` in million tokens (strictly `> 0.0`).
    pub b0: f64,
}

impl Default for GammaPoissonPrior {
    fn default() -> Self {
        Self {
            a0: DEFAULT_PRIOR_A0,
            b0: DEFAULT_PRIOR_B0,
        }
    }
}

impl GammaPoissonPrior {
    /// Validates that both hyperparameters are finite and strictly positive.
    pub fn validate(&self) -> Result<(), FreqError> {
        validate_positive_finite("prior.a0", self.a0)?;
        validate_positive_finite("prior.b0", self.b0)?;
        Ok(())
    }
}

/// Within-source Zipf linear-scaling bounds `[z_min, z_max]` (§3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZipfScaleBounds {
    pub z_min: f64,
    pub z_max: f64,
}

impl Default for ZipfScaleBounds {
    fn default() -> Self {
        Self {
            z_min: DEFAULT_ZIPF_MIN,
            z_max: DEFAULT_ZIPF_MAX,
        }
    }
}

impl ZipfScaleBounds {
    /// Validates `z_min` and `z_max` are finite with `z_min < z_max`.
    pub fn validate(&self) -> Result<(), FreqError> {
        if !self.z_min.is_finite() || !self.z_max.is_finite() || self.z_min >= self.z_max {
            return Err(FreqError::InvalidHyperparameter {
                name: "zipf_bounds",
                detail: format!(
                    "expected finite z_min < z_max, got [{}, {}]",
                    self.z_min, self.z_max
                ),
            });
        }
        Ok(())
    }
}

/// Normalizes a Zipf value into `[0.0, 1.0]` using clipped linear bounds (§3).
pub fn normalize_zipf(zipf: f64, bounds: &ZipfScaleBounds) -> Result<f64, FreqError> {
    bounds.validate()?;
    if !zipf.is_finite() {
        return Err(FreqError::InvalidHyperparameter {
            name: "zipf",
            detail: format!("must be finite, got {zipf}"),
        });
    }
    let raw = (zipf - bounds.z_min) / (bounds.z_max - bounds.z_min);
    Ok(normalize_zero(raw.clamp(0.0, 1.0)))
}

/// Gamma-Poisson conjugate posterior summary and exact Zipf credible interval (§3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GammaPoissonEstimate {
    pub count: f64,
    pub exposure_millions: f64,
    pub posterior_a: f64,
    pub posterior_b: f64,
    pub rate_ppm: f64,
    pub zipf: f64,
    pub zipf_ci_lo: f64,
    pub zipf_ci_hi: f64,
    pub zipf_norm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_zipf_ci: Option<[f64; 2]>,
}

/// Computes the symmetric delta-method Zipf CI sanity check (`z +/- z_{alpha/2} / (sqrt(a) * ln 10)`).
pub fn gamma_poisson_delta_zipf_ci(
    zipf: f64,
    posterior_a: f64,
    ci_alpha: f64,
) -> Result<[f64; 2], FreqError> {
    if !zipf.is_finite() {
        return Err(FreqError::InvalidHyperparameter {
            name: "zipf",
            detail: format!("must be finite, got {zipf}"),
        });
    }
    validate_positive_finite("posterior_a", posterior_a)?;
    validate_ci_alpha(ci_alpha)?;
    let z_crit = standard_normal_quantile(1.0 - 0.5 * ci_alpha);
    let half = z_crit / (posterior_a.sqrt() * LN_10);
    Ok([normalize_zero(zipf - half), normalize_zero(zipf + half)])
}

/// Evaluates the Gamma-Poisson Empirical Bayes posterior, Zipf normalization,
/// and exact Gamma posterior quantiles on the Zipf scale (§3).
pub fn gamma_poisson_posterior(
    count: f64,
    exposure_millions: f64,
    prior: &GammaPoissonPrior,
    zipf_bounds: &ZipfScaleBounds,
    ci_alpha: f64,
) -> Result<GammaPoissonEstimate, FreqError> {
    validate_non_negative_count("count", count)?;
    validate_positive_exposure("exposure_millions", exposure_millions)?;
    prior.validate()?;
    zipf_bounds.validate()?;
    validate_ci_alpha(ci_alpha)?;

    let posterior_a = count + prior.a0;
    let posterior_b = exposure_millions + prior.b0;
    let rate_ppm = posterior_a / posterior_b;
    let zipf = rate_ppm_to_zipf(rate_ppm)?;

    let p_lo = 0.5 * ci_alpha;
    let p_hi = 1.0 - p_lo;
    let r_lo = gamma_quantile(p_lo, posterior_a, posterior_b)?;
    let r_hi = gamma_quantile(p_hi, posterior_a, posterior_b)?;
    let zipf_ci_lo = rate_ppm_to_zipf(r_lo)?;
    let zipf_ci_hi = rate_ppm_to_zipf(r_hi)?;
    let zipf_norm = normalize_zipf(zipf, zipf_bounds)?;

    let delta_zipf_ci = if posterior_a >= DELTA_METHOD_MIN_SHAPE {
        Some(gamma_poisson_delta_zipf_ci(zipf, posterior_a, ci_alpha)?)
    } else {
        None
    };

    Ok(GammaPoissonEstimate {
        count: normalize_zero(count),
        exposure_millions,
        posterior_a,
        posterior_b,
        rate_ppm,
        zipf,
        zipf_ci_lo,
        zipf_ci_hi,
        zipf_norm,
        delta_zipf_ci,
    })
}

/// Computes within-source empirical CDF midrank quantiles in `[0.0, 1.0]` (§3 cross-check).
pub fn empirical_cdf_quantiles(
    scores: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, f64>, FreqError> {
    for (id, &val) in scores {
        if !val.is_finite() {
            return Err(FreqError::InvalidInputSlice {
                name: "scores",
                detail: format!("non-finite score for `{id}`: {val}"),
            });
        }
    }
    let n = scores.len();
    if n == 0 {
        return Ok(BTreeMap::new());
    }
    if n == 1 {
        let only_key = scores.keys().next().cloned().expect("n == 1");
        return Ok(BTreeMap::from([(only_key, 0.5)]));
    }

    let mut pairs: Vec<(&str, f64)> = scores
        .iter()
        .map(|(k, &v)| (k.as_str(), normalize_zero(v)))
        .collect();
    pairs.sort_by(|a, b| cmp_f64_total(a.1, b.1).then_with(|| a.0.cmp(b.0)));

    let denom = (n - 1) as f64;
    let mut out = BTreeMap::new();
    let mut idx = 0usize;
    while idx < n {
        let mut end = idx + 1;
        while end < n && cmp_f64_total(pairs[end].1, pairs[idx].1) == Ordering::Equal {
            end += 1;
        }
        let avg_rank = 0.5 * ((idx + end - 1) as f64);
        let q = normalize_zero((avg_rank / denom).clamp(0.0, 1.0));
        for &(id, _) in &pairs[idx..end] {
            out.insert(id.to_string(), q);
        }
        idx = end;
    }
    Ok(out)
}

/// Parameters for Lijffijt-Gries `DP_norm` dispersion and small-count shrinkage (§4.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispersionConfig {
    /// Stratum evenness prior `E_0` in `[0.0, 1.0]` (default `0.60`).
    pub evenness_prior: f64,
    /// Shrinkage pseudo-count `m_d` strictly `> 0.0` (default `10.0`).
    pub shrinkage_m: f64,
    /// Dispersion weighting coefficient `beta_d` in `[0.0, 1.0]` (default `0.50`).
    pub dispersion_weight: f64,
}

impl Default for DispersionConfig {
    fn default() -> Self {
        Self {
            evenness_prior: DEFAULT_EVENNESS_PRIOR,
            shrinkage_m: DEFAULT_DISPERSION_SHRINKAGE_M,
            dispersion_weight: DEFAULT_DISPERSION_WEIGHT,
        }
    }
}

impl DispersionConfig {
    /// Validates `evenness_prior`, `shrinkage_m`, and `dispersion_weight`.
    pub fn validate(&self) -> Result<(), FreqError> {
        if !self.evenness_prior.is_finite() || !(0.0..=1.0).contains(&self.evenness_prior) {
            return Err(FreqError::InvalidHyperparameter {
                name: "evenness_prior",
                detail: format!("must be finite in [0.0, 1.0], got {}", self.evenness_prior),
            });
        }
        validate_positive_finite("shrinkage_m", self.shrinkage_m)?;
        if !self.dispersion_weight.is_finite() || !(0.0..=1.0).contains(&self.dispersion_weight) {
            return Err(FreqError::InvalidHyperparameter {
                name: "dispersion_weight",
                detail: format!(
                    "must be finite in [0.0, 1.0], got {}",
                    self.dispersion_weight
                ),
            });
        }
        Ok(())
    }
}

/// Per-part counts and part sizes (either raw token totals or positive proportions)
/// along one dispersion axis (e.g., speaker, setting, register, or sample).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispersionAxis {
    pub part_counts: Vec<f64>,
    pub part_totals: Vec<f64>,
}

/// Lijffijt-Gries `DP_norm` dispersion estimate with small-count shrinkage and
/// secondary diagnostics (`contextual_diversity`, `kl_div_bits`; §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispersionEstimate {
    pub total_count: f64,
    pub part_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_raw: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evenness_raw: Option<f64>,
    pub evenness_shrunk: f64,
    pub single_part_fallback: bool,
    pub contextual_diversity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_div_bits: Option<f64>,
}

/// Computes Lijffijt-Gries (2012) unequal-part `DP_norm`, shrunk evenness
/// `E_hat = (f * E_norm + m_d * E_0) / (f + m_d)`, contextual diversity, and
/// Gries `KL_div` (in bits) (§4.2).
///
/// Degenerate guards:
/// - Zero total count (`f == 0`): returns `dp_norm = None` and falls back to `E_0`.
/// - Single corpus part (`P == 1`, where `1 - min_k s_k == 0`): no cross-part
///   dispersion evidence exists, so returns `dp_norm = None`, `single_part_fallback = true`,
///   and falls back to `E_0` rather than dividing `0 / 0` or fabricating `E = 1.0`.
pub fn compute_dispersion(
    part_counts: &[f64],
    part_totals: &[f64],
    cfg: &DispersionConfig,
) -> Result<DispersionEstimate, FreqError> {
    cfg.validate()?;
    if part_totals.is_empty() {
        return Err(FreqError::EmptyPartTotals);
    }
    if part_counts.len() != part_totals.len() {
        return Err(FreqError::PartLengthMismatch {
            counts_len: part_counts.len(),
            totals_len: part_totals.len(),
        });
    }

    let mut sum_totals = 0.0;
    for (idx, &t) in part_totals.iter().enumerate() {
        if !t.is_finite() || t <= 0.0 {
            return Err(FreqError::InvalidPartTotal {
                index: idx,
                value: t,
            });
        }
        sum_totals += t;
    }
    if !sum_totals.is_finite() || sum_totals <= 0.0 {
        return Err(FreqError::NumericalFailure {
            detail: format!("sum of part_totals overflowed or non-positive: {sum_totals}"),
        });
    }

    let mut total_count = 0.0;
    let mut nonzero_parts = 0usize;
    for (idx, &v) in part_counts.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(FreqError::InvalidPartCount {
                index: idx,
                value: v,
            });
        }
        total_count += v;
        if v > 0.0 {
            nonzero_parts += 1;
        }
    }
    if !total_count.is_finite() {
        return Err(FreqError::NumericalFailure {
            detail: "sum of part_counts overflowed f64".to_string(),
        });
    }

    let part_count = part_totals.len();
    let contextual_diversity = (nonzero_parts as f64) / (part_count as f64);

    if total_count == 0.0 {
        return Ok(DispersionEstimate {
            total_count: 0.0,
            part_count,
            dp_raw: None,
            dp_norm: None,
            evenness_raw: None,
            evenness_shrunk: normalize_zero(cfg.evenness_prior),
            single_part_fallback: part_count == 1,
            contextual_diversity: 0.0,
            kl_div_bits: None,
        });
    }

    if part_count == 1 {
        return Ok(DispersionEstimate {
            total_count: normalize_zero(total_count),
            part_count: 1,
            dp_raw: None,
            dp_norm: None,
            evenness_raw: None,
            evenness_shrunk: normalize_zero(cfg.evenness_prior),
            single_part_fallback: true,
            contextual_diversity,
            kl_div_bits: Some(0.0),
        });
    }

    let mut min_s = f64::INFINITY;
    let mut abs_diff_sum = 0.0;
    let mut kl_bits = 0.0;
    for (&v, &t) in part_counts.iter().zip(part_totals.iter()) {
        let s_k = t / sum_totals;
        if s_k < min_s {
            min_s = s_k;
        }
        let p_k = v / total_count;
        abs_diff_sum += (p_k - s_k).abs();
        if p_k > 0.0 {
            kl_bits += p_k * (p_k / s_k).log2();
        }
    }

    let denom = 1.0 - min_s;
    if denom <= 0.0 || !denom.is_finite() {
        // Extreme floating-point collapse where one part dominates `1 - min_s == 0`.
        return Ok(DispersionEstimate {
            total_count: normalize_zero(total_count),
            part_count,
            dp_raw: None,
            dp_norm: None,
            evenness_raw: None,
            evenness_shrunk: normalize_zero(cfg.evenness_prior),
            single_part_fallback: true,
            contextual_diversity,
            kl_div_bits: Some(normalize_zero(kl_bits.max(0.0))),
        });
    }

    let dp_raw = normalize_zero((0.5 * abs_diff_sum).clamp(0.0, 1.0));
    let dp_norm = normalize_zero((dp_raw / denom).clamp(0.0, 1.0));
    let evenness_raw = normalize_zero((1.0 - dp_norm).clamp(0.0, 1.0));
    let evenness_shrunk = normalize_zero(
        ((total_count * evenness_raw + cfg.shrinkage_m * cfg.evenness_prior)
            / (total_count + cfg.shrinkage_m))
            .clamp(0.0, 1.0),
    );

    Ok(DispersionEstimate {
        total_count: normalize_zero(total_count),
        part_count,
        dp_raw: Some(dp_raw),
        dp_norm: Some(dp_norm),
        evenness_raw: Some(evenness_raw),
        evenness_shrunk,
        single_part_fallback: false,
        contextual_diversity,
        kl_div_bits: Some(normalize_zero(kl_bits.max(0.0))),
    })
}

/// Combines one or more dispersion axes via geometric mean (e.g., `sqrt(E_1 * E_2)`
/// for CEJC `(speaker, setting)` or BCCWJ `(register, sample)`; §4.1).
pub fn combine_evenness_geometric(evenness_values: &[f64]) -> Result<f64, FreqError> {
    if evenness_values.is_empty() {
        return Err(FreqError::EmptyDispersionAxes);
    }
    let mut prod = 1.0;
    for &e in evenness_values {
        if !e.is_finite() || !(0.0..=1.0).contains(&e) {
            return Err(FreqError::InvalidEvenness { value: e });
        }
        prod *= e;
    }
    if evenness_values.len() == 1 {
        return Ok(normalize_zero(prod));
    }
    let exp = 1.0 / (evenness_values.len() as f64);
    Ok(normalize_zero(prod.powf(exp).clamp(0.0, 1.0)))
}

/// Computes the dispersion-adjusted within-source score
/// `x = z_norm * (1 - beta_d + beta_d * E_eff)` (§4.2).
pub fn dispersion_adjusted_score(
    zipf_norm: f64,
    evenness_eff: f64,
    beta_d: f64,
) -> Result<f64, FreqError> {
    if !zipf_norm.is_finite() || !(0.0..=1.0).contains(&zipf_norm) {
        return Err(FreqError::InvalidHyperparameter {
            name: "zipf_norm",
            detail: format!("must be finite in [0.0, 1.0], got {zipf_norm}"),
        });
    }
    if !evenness_eff.is_finite() || !(0.0..=1.0).contains(&evenness_eff) {
        return Err(FreqError::InvalidEvenness {
            value: evenness_eff,
        });
    }
    if !beta_d.is_finite() || !(0.0..=1.0).contains(&beta_d) {
        return Err(FreqError::InvalidHyperparameter {
            name: "beta_d",
            detail: format!("must be finite in [0.0, 1.0], got {beta_d}"),
        });
    }
    Ok(normalize_zero(
        (zipf_norm * (1.0 - beta_d + beta_d * evenness_eff)).clamp(0.0, 1.0),
    ))
}

/// Sense-allocation provenance label (§2.3, §6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensePriorKind {
    Monosemous,
    UniformUntagged,
    AuditedDirichlet,
}

/// Audit status flag triggered by polysemy or low grammar detector confidence (§2.3, §5.2, §6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditTier {
    Cleared,
    NeedsSenseAudit,
    LowConfidence,
}

/// Sense-allocation model for mapping a lemma count to a specific JMdict sense (§2.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SenseModel {
    /// Unambiguous single-sense lemma (`K = 1`, share = `1.0` deterministically).
    Monosemous,
    /// Tier 2 untagged polysemous lemma (`K >= 1`, symmetric `Dirichlet(alpha_s)` prior).
    UntaggedPolysemous { sense_k: u32, alpha_s: f64 },
    /// Tier 1 sense-audited lemma with observed sample counts `m_1..m_K` and prior `alpha_s`.
    AuditedSample {
        target_sense_index: usize,
        sample_counts: Vec<f64>,
        alpha_s: f64,
    },
}

impl SenseModel {
    /// Returns the number of senses `K` and validated `(alpha_target, alpha_other)`
    /// marginal Beta parameters (or `None` when deterministic `K == 1`).
    fn validated_params(&self) -> Result<ValidatedSenseParams, FreqError> {
        match self {
            Self::Monosemous => Ok(ValidatedSenseParams {
                sense_k: 1,
                prior_kind: SensePriorKind::Monosemous,
                mean_share: 1.0,
                marginal_beta: None,
                total_sample: 0.0,
                is_untagged: false,
            }),
            Self::UntaggedPolysemous { sense_k, alpha_s } => {
                if *sense_k == 0 {
                    return Err(FreqError::InvalidSenseModel {
                        detail: "sense_k must be >= 1".to_string(),
                    });
                }
                validate_positive_finite("alpha_s", *alpha_s)?;
                if *sense_k == 1 {
                    return Ok(ValidatedSenseParams {
                        sense_k: 1,
                        prior_kind: SensePriorKind::Monosemous,
                        mean_share: 1.0,
                        marginal_beta: None,
                        total_sample: 0.0,
                        is_untagged: false,
                    });
                }
                let k_f = f64::from(*sense_k);
                let alpha_other = (k_f - 1.0) * *alpha_s;
                Ok(ValidatedSenseParams {
                    sense_k: *sense_k,
                    prior_kind: SensePriorKind::UniformUntagged,
                    mean_share: 1.0 / k_f,
                    marginal_beta: Some((*alpha_s, alpha_other)),
                    total_sample: 0.0,
                    is_untagged: true,
                })
            }
            Self::AuditedSample {
                target_sense_index,
                sample_counts,
                alpha_s,
            } => {
                if sample_counts.is_empty() {
                    return Err(FreqError::InvalidSenseModel {
                        detail: "sample_counts must be non-empty".to_string(),
                    });
                }
                if *target_sense_index >= sample_counts.len() {
                    return Err(FreqError::InvalidSenseModel {
                        detail: format!(
                            "target_sense_index ({target_sense_index}) >= sample_counts.len() ({})",
                            sample_counts.len()
                        ),
                    });
                }
                validate_positive_finite("alpha_s", *alpha_s)?;
                let mut total_sample = 0.0;
                for (idx, &m) in sample_counts.iter().enumerate() {
                    if !m.is_finite() || m < 0.0 {
                        return Err(FreqError::InvalidSenseModel {
                            detail: format!(
                                "sample_counts[{idx}] must be finite and >= 0.0, got {m}"
                            ),
                        });
                    }
                    total_sample += m;
                }
                if !total_sample.is_finite() {
                    return Err(FreqError::InvalidSenseModel {
                        detail: "sum of sample_counts overflowed f64".to_string(),
                    });
                }
                let k = u32::try_from(sample_counts.len()).map_err(|_| {
                    FreqError::InvalidSenseModel {
                        detail: "sample_counts length exceeds u32::MAX".to_string(),
                    }
                })?;
                if k == 1 {
                    return Ok(ValidatedSenseParams {
                        sense_k: 1,
                        prior_kind: SensePriorKind::Monosemous,
                        mean_share: 1.0,
                        marginal_beta: None,
                        total_sample,
                        is_untagged: false,
                    });
                }
                let alpha_target = *alpha_s + sample_counts[*target_sense_index];
                let alpha_total = (k as f64) * *alpha_s + total_sample;
                let alpha_other = (alpha_total - alpha_target).max(f64::MIN_POSITIVE);
                let is_untagged = total_sample == 0.0;
                Ok(ValidatedSenseParams {
                    sense_k: k,
                    prior_kind: if is_untagged {
                        SensePriorKind::UniformUntagged
                    } else {
                        SensePriorKind::AuditedDirichlet
                    },
                    mean_share: alpha_target / alpha_total,
                    marginal_beta: Some((alpha_target, alpha_other)),
                    total_sample,
                    is_untagged,
                })
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ValidatedSenseParams {
    sense_k: u32,
    prior_kind: SensePriorKind,
    mean_share: f64,
    marginal_beta: Option<(f64, f64)>,
    total_sample: f64,
    is_untagged: bool,
}

impl ValidatedSenseParams {
    fn sample_ln_and_share(&self, rng: &mut DetPrng) -> Result<(f64, f64), FreqError> {
        match self.marginal_beta {
            None => Ok((0.0, 1.0)),
            Some((a, b)) => rng.sample_beta_with_ln(a, b),
        }
    }
}

/// Summary of Dirichlet-Multinomial sense-share posterior and envelope (§2.3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SenseShareSummary {
    pub sense_k: u32,
    pub sense_prior: SensePriorKind,
    pub mean_share: f64,
    pub share_ci_lo: f64,
    pub share_ci_hi: f64,
    pub worst_case_share_envelope: [f64; 2],
    pub total_audited_sample: f64,
}

/// Seeded Monte Carlo estimate combining Gamma-Poisson lemma rate uncertainty
/// with Dirichlet-Multinomial sense-share uncertainty (§2.3, §3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SenseRateMcEstimate {
    pub point_rate_ppm: f64,
    pub point_zipf: f64,
    pub zipf_ci_lo: f64,
    pub zipf_ci_hi: f64,
    pub mc_median_zipf: f64,
    pub share_summary: SenseShareSummary,
    pub mc_draws: usize,
    pub seed: u64,
}

/// Propagates joint Gamma-Poisson lemma rate uncertainty and Dirichlet-Multinomial
/// sense-share ambiguity into a deterministic seeded Monte Carlo Zipf CI (§2.3, §3).
pub fn estimate_sense_rate_mc(
    lemma_count: f64,
    exposure_millions: f64,
    prior: &GammaPoissonPrior,
    sense_model: &SenseModel,
    mc_draws: usize,
    ci_alpha: f64,
    seed: u64,
) -> Result<SenseRateMcEstimate, FreqError> {
    validate_non_negative_count("lemma_count", lemma_count)?;
    validate_positive_exposure("exposure_millions", exposure_millions)?;
    prior.validate()?;
    validate_mc_draws(mc_draws)?;
    validate_ci_alpha(ci_alpha)?;
    let sense = sense_model.validated_params()?;

    let post_a = lemma_count + prior.a0;
    let post_b = exposure_millions + prior.b0;
    let lemma_rate_ppm = post_a / post_b;
    let point_rate_ppm = lemma_rate_ppm * sense.mean_share;
    let point_zipf = rate_ppm_to_zipf(point_rate_ppm)?;

    let mut rng = DetPrng::derive(seed, "single_source", "sense_rate_mc");
    let mut zipf_draws = Vec::with_capacity(mc_draws);
    let mut share_draws = Vec::with_capacity(mc_draws);

    for _ in 0..mc_draws {
        let ln_r = rng.sample_ln_gamma(post_a, post_b)?;
        let (ln_theta, theta) = sense.sample_ln_and_share(&mut rng)?;
        let z = normalize_zero((ln_r + ln_theta) / LN_10 + 3.0);
        zipf_draws.push(z);
        share_draws.push(theta);
    }

    let p_lo = 0.5 * ci_alpha;
    let p_hi = 1.0 - p_lo;
    let zipf_ci_lo = empirical_quantile_mut(&mut zipf_draws, p_lo);
    let mc_median_zipf = empirical_quantile_sorted(&zipf_draws, 0.5);
    let zipf_ci_hi = empirical_quantile_sorted(&zipf_draws, p_hi);

    let share_ci_lo = empirical_quantile_mut(&mut share_draws, p_lo);
    let share_ci_hi = empirical_quantile_sorted(&share_draws, p_hi);
    let worst_case_share_envelope = if sense.sense_k == 1 {
        [1.0, 1.0]
    } else {
        [0.0, 1.0]
    };

    Ok(SenseRateMcEstimate {
        point_rate_ppm,
        point_zipf,
        zipf_ci_lo,
        zipf_ci_hi,
        mc_median_zipf,
        share_summary: SenseShareSummary {
            sense_k: sense.sense_k,
            sense_prior: sense.prior_kind,
            mean_share: sense.mean_share,
            share_ci_lo,
            share_ci_hi,
            worst_case_share_envelope,
            total_audited_sample: sense.total_sample,
        },
        mc_draws,
        seed,
    })
}

/// Computes the Wilson score confidence interval for `successes / trials` (§5.1).
pub fn wilson_score_interval(successes: f64, trials: f64, z: f64) -> Result<[f64; 2], FreqError> {
    validate_non_negative_count("successes", successes)?;
    validate_positive_exposure("trials", trials)?;
    if successes > trials {
        return Err(FreqError::InvalidCount {
            field: "successes_exceeds_trials",
            value: successes,
        });
    }
    validate_positive_finite("z", z)?;

    let z2 = z * z;
    if successes == 0.0 {
        let hi = (z2 / (trials + z2)).clamp(0.0, 1.0);
        return Ok([0.0, normalize_zero(hi)]);
    }
    if (successes - trials).abs() == 0.0 {
        let lo = (trials / (trials + z2)).clamp(0.0, 1.0);
        return Ok([normalize_zero(lo), 1.0]);
    }

    let p = successes / trials;
    let denom = 1.0 + z2 / trials;
    let center = (p + z2 / (2.0 * trials)) / denom;
    let rad = (z * (p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)).sqrt()) / denom;
    Ok([
        normalize_zero((center - rad).clamp(0.0, 1.0)),
        normalize_zero((center + rad).clamp(0.0, 1.0)),
    ])
}

/// Stratified human precision/recall audit for an automated grammar detector (§5.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectorAudit {
    /// Audited precision `P_hat` in `[0.0, 1.0]`.
    pub precision: f64,
    /// Audited recall `R_hat` in `(0.0, 1.0]`.
    pub recall: f64,
    /// Number of audited predicted positives (`n_+`).
    pub audited_positives: u32,
    /// Number of audited predicted negatives inside `O_g` (`n_-`).
    pub audited_negatives: u32,
}

impl DetectorAudit {
    pub fn validate(&self, lp_id: &str) -> Result<(), FreqError> {
        if !self.precision.is_finite() || !(0.0..=1.0).contains(&self.precision) {
            return Err(FreqError::InvalidGrammarObservation {
                lp_id: lp_id.to_string(),
                detail: format!(
                    "detector precision must be finite in [0.0, 1.0], got {}",
                    self.precision
                ),
            });
        }
        if !self.recall.is_finite() || self.recall <= 0.0 || self.recall > 1.0 {
            return Err(FreqError::InvalidGrammarObservation {
                lp_id: lp_id.to_string(),
                detail: format!(
                    "detector recall must be finite in (0.0, 1.0], got {}",
                    self.recall
                ),
            });
        }
        Ok(())
    }
}

/// Input observation for disambiguated grammar construction counts per opportunity (§5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarOpportunityInput {
    pub lp_id: String,
    pub opportunity_predicate: Option<String>,
    pub realization_predicate: Option<String>,
    /// Hard guard (§5, §8): raw particle counts are unconditionally forbidden.
    pub raw_particle_count: bool,
    pub detected_count: f64,
    pub opportunity_count: f64,
    pub total_clauses: f64,
    pub exposure_millions: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_audit: Option<DetectorAudit>,
}

/// Dual grammar frequency metrics: conditional rate per opportunity (with Wilson CI)
/// and absolute incidence per 1,000 clauses + cross-kind Zipf estimate (§5.1–§5.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrammarOpportunityMetrics {
    pub lp_id: String,
    pub effective_count: f64,
    pub opportunity_count: f64,
    pub conditional_rate: f64,
    pub wilson_ci: [f64; 2],
    pub incidence_per_1k_clauses: f64,
    pub rate_estimate: GammaPoissonEstimate,
    pub audit_tier: AuditTier,
}

/// Validates and evaluates a disambiguated grammar construction observation (§5).
///
/// Fails closed if `raw_particle_count == true`, if `opportunity_predicate` or
/// `realization_predicate` is missing/blank, or if counts/denominators are invalid.
pub fn evaluate_grammar_opportunity(
    input: &GrammarOpportunityInput,
    prior: &GammaPoissonPrior,
    zipf_bounds: &ZipfScaleBounds,
    ci_alpha: f64,
) -> Result<GrammarOpportunityMetrics, FreqError> {
    validate_lp_id(&input.lp_id)?;
    if input.raw_particle_count {
        return Err(FreqError::InvalidGrammarObservation {
            lp_id: input.lp_id.clone(),
            detail: "raw particle counts are forbidden for grammar LPs (§5)".to_string(),
        });
    }
    if input
        .opportunity_predicate
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        return Err(FreqError::InvalidGrammarObservation {
            lp_id: input.lp_id.clone(),
            detail: "grammar LP requires a non-empty opportunity_predicate O_g (§5.1)".to_string(),
        });
    }
    if input
        .realization_predicate
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        return Err(FreqError::InvalidGrammarObservation {
            lp_id: input.lp_id.clone(),
            detail: "grammar LP requires a non-empty realization_predicate R_g (§5.1)".to_string(),
        });
    }
    validate_non_negative_count("detected_count", input.detected_count)?;
    validate_positive_exposure("opportunity_count", input.opportunity_count)?;
    validate_positive_exposure("total_clauses", input.total_clauses)?;
    validate_positive_exposure("exposure_millions", input.exposure_millions)?;

    if input.detected_count > input.opportunity_count {
        return Err(FreqError::InvalidGrammarObservation {
            lp_id: input.lp_id.clone(),
            detail: format!(
                "detected_count ({}) exceeds opportunity_count ({})",
                input.detected_count, input.opportunity_count
            ),
        });
    }

    let (effective_count, audit_tier) = match input.detector_audit {
        Some(audit) => {
            audit.validate(&input.lp_id)?;
            let adjusted = (input.detected_count * (audit.precision / audit.recall))
                .clamp(0.0, input.opportunity_count);
            let tier = if audit.precision < DEFAULT_GRAMMAR_MIN_PRECISION
                || audit.recall < DEFAULT_GRAMMAR_MIN_RECALL
            {
                AuditTier::LowConfidence
            } else {
                AuditTier::Cleared
            };
            (normalize_zero(adjusted), tier)
        }
        None => (normalize_zero(input.detected_count), AuditTier::Cleared),
    };

    let conditional_rate =
        normalize_zero((effective_count / input.opportunity_count).clamp(0.0, 1.0));
    let wilson_ci =
        wilson_score_interval(effective_count, input.opportunity_count, DEFAULT_WILSON_Z)?;
    let incidence_per_1k_clauses = normalize_zero(1_000.0 * effective_count / input.total_clauses);
    let rate_estimate = gamma_poisson_posterior(
        effective_count,
        input.exposure_millions,
        prior,
        zipf_bounds,
        ci_alpha,
    )?;

    Ok(GrammarOpportunityMetrics {
        lp_id: input.lp_id.clone(),
        effective_count,
        opportunity_count: input.opportunity_count,
        conditional_rate,
        wilson_ci,
        incidence_per_1k_clauses,
        rate_estimate,
        audit_tier,
    })
}

/// Dispersion input for a single corpus source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SourceDispersion {
    /// One or more corpus partition axes (e.g., speaker + setting, or register + sample).
    /// Must be non-empty; combined via geometric mean (§4.1).
    Axes { axes: Vec<DispersionAxis> },
    /// Pre-computed effective evenness in `[0.0, 1.0]` (useful for synthetic fixtures).
    FixedEvenness { evenness: f64 },
    /// Explicitly omit partition data and fall back to the stratum prior `E_0`.
    PriorOnly,
}

/// Per-source corpus observation for an LP (e.g., CEJC spoken or BCCWJ written).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceObservation {
    /// Observed lemma count `c_{L,s}` in this source (`>= 0.0`, finite).
    pub lemma_count: f64,
    /// Total source exposure in million tokens `N_{s,M}` (`> 0.0`, finite).
    pub exposure_millions: f64,
    /// Dispersion data for this source.
    pub dispersion: SourceDispersion,
    /// Optional source extract SHA-256 digest (`None` prior to ingest).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// Full input record for scoring an LP across spoken and written sources.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LpFrequencyInput {
    pub lp_id: String,
    pub kind: LpKind,
    pub alignment_unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken: Option<SourceObservation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written: Option<SourceObservation>,
    pub sense_model: SenseModel,
    #[serde(default)]
    pub register_profile: BTreeSet<String>,
    #[serde(default)]
    pub symbolic_fixture: bool,
}

/// Configuration for the end-to-end frequency-ranking and sensitivity engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreqEngineConfig {
    pub spoken_prior: GammaPoissonPrior,
    pub written_prior: GammaPoissonPrior,
    pub zipf_bounds: ZipfScaleBounds,
    pub dispersion: DispersionConfig,
    pub default_spoken_weight: f64,
    pub u_min: f64,
    pub mc_draws: usize,
    pub ci_alpha: f64,
    pub seed: u64,
    pub sense_audit_zipf_threshold: f64,
    pub sense_audit_min_k: u32,
    pub top_k_cutoffs: Vec<usize>,
    /// When `true` and `SourceDispersion::Axes` is supplied, resamples part counts
    /// via Poisson bootstrap during Monte Carlo CI propagation (§6.3).
    pub bootstrap_dispersion: bool,
}

impl Default for FreqEngineConfig {
    fn default() -> Self {
        Self {
            spoken_prior: GammaPoissonPrior::default(),
            written_prior: GammaPoissonPrior::default(),
            zipf_bounds: ZipfScaleBounds::default(),
            dispersion: DispersionConfig::default(),
            default_spoken_weight: DEFAULT_SPOKEN_WEIGHT,
            u_min: DEFAULT_U_MIN,
            mc_draws: DEFAULT_MC_DRAWS,
            ci_alpha: DEFAULT_CI_ALPHA,
            seed: DEFAULT_FREQ_SEED,
            sense_audit_zipf_threshold: DEFAULT_SENSE_AUDIT_ZIPF_THRESHOLD,
            sense_audit_min_k: DEFAULT_SENSE_AUDIT_MIN_K,
            top_k_cutoffs: DEFAULT_TOP_K_CUTOFFS.to_vec(),
            bootstrap_dispersion: false,
        }
    }
}

impl FreqEngineConfig {
    /// Validates every hyperparameter fail-closed.
    pub fn validate(&self) -> Result<(), FreqError> {
        self.spoken_prior.validate()?;
        self.written_prior.validate()?;
        self.zipf_bounds.validate()?;
        self.dispersion.validate()?;
        validate_blend_weight(self.default_spoken_weight)?;
        validate_positive_finite("u_min", self.u_min)?;
        if self.u_min > 1.0 {
            return Err(FreqError::InvalidHyperparameter {
                name: "u_min",
                detail: format!("must be in (0.0, 1.0], got {}", self.u_min),
            });
        }
        validate_mc_draws(self.mc_draws)?;
        validate_ci_alpha(self.ci_alpha)?;
        if !self.sense_audit_zipf_threshold.is_finite() {
            return Err(FreqError::InvalidHyperparameter {
                name: "sense_audit_zipf_threshold",
                detail: format!("must be finite, got {}", self.sense_audit_zipf_threshold),
            });
        }
        if self.sense_audit_min_k < 2 {
            return Err(FreqError::InvalidHyperparameter {
                name: "sense_audit_min_k",
                detail: format!("must be >= 2, got {}", self.sense_audit_min_k),
            });
        }
        for &k in &self.top_k_cutoffs {
            if k == 0 {
                return Err(FreqError::InvalidHyperparameter {
                    name: "top_k_cutoffs",
                    detail: "top-K cutoff must be >= 1".to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Blend provenance status (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendStatus {
    DualSource,
    SingleSourceProvisional,
}

/// Detailed within-source scoring breakdown for spoken or written corpus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceScoreDetail {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    pub weight: f64,
    pub lemma_count: f64,
    pub effective_sense_count: f64,
    pub lemma_posterior: GammaPoissonEstimate,
    pub sense_rate_ppm: f64,
    pub sense_zipf: f64,
    pub sense_zipf_norm: f64,
    pub evenness_eff: f64,
    pub axis_dispersions: Vec<DispersionEstimate>,
    pub x: f64,
    pub structural_zero: bool,
}

/// Complete frequency and utility score for a single LP prior to edition tiering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoredLp {
    pub lp_id: String,
    pub kind: LpKind,
    pub alignment_unit: String,
    pub sense_k: u32,
    pub sense_prior: SensePriorKind,
    pub audit_tier: AuditTier,
    pub blend_status: BlendStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken: Option<SourceScoreDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written: Option<SourceScoreDetail>,
    pub x_blend: f64,
    pub u_freq: f64,
    pub u_freq_ci_lo: f64,
    pub u_freq_ci_hi: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u_written_only: Option<f64>,
    pub spoken_structural_zero: bool,
    pub symbolic_fixture: bool,
}

impl ScoredLp {
    /// Evaluates the blended, floor-protected utility `max(u_min, w_s * x_s + (1 - w_s) * x_w)`
    /// at an arbitrary spoken weight `w_spoken in [0.0, 1.0]`.
    ///
    /// In single-source provisional mode (one source absent), preserves the available
    /// source's score without fabricating counts for the missing source (§6.1).
    pub fn utility_at_weight(&self, w_spoken: f64, u_min: f64) -> Result<f64, FreqError> {
        validate_blend_weight(w_spoken)?;
        validate_positive_finite("u_min", u_min)?;
        let blended = match (&self.spoken, &self.written) {
            (Some(s), Some(w)) => w_spoken * s.x + (1.0 - w_spoken) * w.x,
            (Some(s), None) => s.x,
            (None, Some(w)) => w.x,
            (None, None) => {
                return Err(FreqError::MissingBothSources {
                    lp_id: self.lp_id.clone(),
                })
            }
        };
        Ok(normalize_zero(blended.max(u_min)))
    }

    /// Converts this scored LP into a [`PartitionInput`] suitable for
    /// [`crate::obligations::partition_vocab`].
    pub fn to_partition_input(&self) -> PartitionInput {
        PartitionInput {
            lp_id: self.lp_id.clone(),
            kind: self.kind,
            u_freq: self.u_freq,
        }
    }
}

/// Returns `true` when `register_profile` is non-empty and contains exclusively
/// written/formal register tags (`written`, `formal`, `kenjougo`, `sonkeigo`; §6.1).
pub fn is_written_only_register_profile(register_profile: &BTreeSet<String>) -> bool {
    !register_profile.is_empty()
        && register_profile
            .iter()
            .all(|tag| WRITTEN_ONLY_REGISTER_TAGS.contains(&tag.as_str()))
}

/// Scores a single LP across spoken and/or written sources, propagating Gamma rate,
/// Dirichlet sense-share, and optional dispersion uncertainty into `[u_freq_ci_lo, u_freq_ci_hi]`.
pub fn score_lp(input: &LpFrequencyInput, cfg: &FreqEngineConfig) -> Result<ScoredLp, FreqError> {
    cfg.validate()?;
    validate_lp_id(&input.lp_id)?;
    if input.alignment_unit.trim().is_empty() || input.alignment_unit.trim() != input.alignment_unit
    {
        return Err(FreqError::InvalidHyperparameter {
            name: "alignment_unit",
            detail: "alignment_unit must be non-empty without leading/trailing whitespace"
                .to_string(),
        });
    }
    if input.spoken.is_none() && input.written.is_none() {
        return Err(FreqError::MissingBothSources {
            lp_id: input.lp_id.clone(),
        });
    }

    let sense = input.sense_model.validated_params()?;
    let written_only_reg = is_written_only_register_profile(&input.register_profile);

    let (blend_status, eff_w_spoken, eff_w_written) = match (&input.spoken, &input.written) {
        (Some(_), Some(_)) => (
            BlendStatus::DualSource,
            cfg.default_spoken_weight,
            1.0 - cfg.default_spoken_weight,
        ),
        (Some(_), None) => (BlendStatus::SingleSourceProvisional, 1.0, 0.0),
        (None, Some(_)) => (BlendStatus::SingleSourceProvisional, 0.0, 1.0),
        (None, None) => unreachable!("checked above"),
    };

    let spoken_detail = match &input.spoken {
        Some(obs) => Some(evaluate_source(
            obs,
            &cfg.spoken_prior,
            &cfg.zipf_bounds,
            &cfg.dispersion,
            cfg.ci_alpha,
            eff_w_spoken,
            sense.mean_share,
            written_only_reg && obs.lemma_count == 0.0,
        )?),
        None => None,
    };

    let written_detail = match &input.written {
        Some(obs) => Some(evaluate_source(
            obs,
            &cfg.written_prior,
            &cfg.zipf_bounds,
            &cfg.dispersion,
            cfg.ci_alpha,
            eff_w_written,
            sense.mean_share,
            false,
        )?),
        None => None,
    };

    let x_blend = match (&spoken_detail, &written_detail) {
        (Some(s), Some(w)) => normalize_zero(eff_w_spoken * s.x + eff_w_written * w.x),
        (Some(s), None) => s.x,
        (None, Some(w)) => w.x,
        (None, None) => unreachable!("checked above"),
    };
    let u_freq = normalize_zero(x_blend.max(cfg.u_min));
    let u_written_only = written_detail.as_ref().map(|w| w.x);
    let spoken_structural_zero = spoken_detail.as_ref().is_some_and(|s| s.structural_zero);

    // Deterministic seeded Monte Carlo CI combining Gamma rates, Dirichlet share,
    // and optional dispersion bootstrap.
    let mut rng = DetPrng::derive(cfg.seed, &input.lp_id, "lp_u_freq_mc");
    let mut u_draws = Vec::with_capacity(cfg.mc_draws);
    let beta_d = cfg.dispersion.dispersion_weight;

    for _ in 0..cfg.mc_draws {
        let (ln_theta, _) = sense.sample_ln_and_share(&mut rng)?;

        let x_s = match (&input.spoken, &spoken_detail) {
            (Some(obs), Some(det)) => {
                let ln_r = rng.sample_ln_gamma(
                    det.lemma_posterior.posterior_a,
                    det.lemma_posterior.posterior_b,
                )?;
                let z = (ln_r + ln_theta) / LN_10 + 3.0;
                let z_norm = ((z - cfg.zipf_bounds.z_min)
                    / (cfg.zipf_bounds.z_max - cfg.zipf_bounds.z_min))
                    .clamp(0.0, 1.0);
                let e_eff = sample_draw_evenness(
                    &obs.dispersion,
                    det.evenness_eff,
                    &cfg.dispersion,
                    cfg.bootstrap_dispersion,
                    &mut rng,
                )?;
                z_norm * (1.0 - beta_d + beta_d * e_eff)
            }
            _ => 0.0,
        };

        let x_w = match (&input.written, &written_detail) {
            (Some(obs), Some(det)) => {
                let ln_r = rng.sample_ln_gamma(
                    det.lemma_posterior.posterior_a,
                    det.lemma_posterior.posterior_b,
                )?;
                let z = (ln_r + ln_theta) / LN_10 + 3.0;
                let z_norm = ((z - cfg.zipf_bounds.z_min)
                    / (cfg.zipf_bounds.z_max - cfg.zipf_bounds.z_min))
                    .clamp(0.0, 1.0);
                let e_eff = sample_draw_evenness(
                    &obs.dispersion,
                    det.evenness_eff,
                    &cfg.dispersion,
                    cfg.bootstrap_dispersion,
                    &mut rng,
                )?;
                z_norm * (1.0 - beta_d + beta_d * e_eff)
            }
            _ => 0.0,
        };

        let draw_blend = eff_w_spoken * x_s + eff_w_written * x_w;
        u_draws.push(normalize_zero(draw_blend.max(cfg.u_min)));
    }

    let p_lo = 0.5 * cfg.ci_alpha;
    let p_hi = 1.0 - p_lo;
    let u_freq_ci_lo = empirical_quantile_mut(&mut u_draws, p_lo);
    let u_freq_ci_hi = empirical_quantile_sorted(&u_draws, p_hi);

    // Tier-1 audit trigger (§2.3): untagged lemma with K >= 3 and lemma Zipf >= 4.5.
    let max_lemma_zipf = spoken_detail
        .iter()
        .chain(written_detail.iter())
        .map(|d| d.lemma_posterior.zipf)
        .fold(f64::NEG_INFINITY, f64::max);
    let audit_tier = if sense.is_untagged
        && sense.sense_k >= cfg.sense_audit_min_k
        && max_lemma_zipf >= cfg.sense_audit_zipf_threshold
    {
        AuditTier::NeedsSenseAudit
    } else {
        AuditTier::Cleared
    };

    Ok(ScoredLp {
        lp_id: input.lp_id.clone(),
        kind: input.kind,
        alignment_unit: input.alignment_unit.clone(),
        sense_k: sense.sense_k,
        sense_prior: sense.prior_kind,
        audit_tier,
        blend_status,
        spoken: spoken_detail,
        written: written_detail,
        x_blend,
        u_freq,
        u_freq_ci_lo,
        u_freq_ci_hi,
        u_written_only,
        spoken_structural_zero,
        symbolic_fixture: input.symbolic_fixture,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_source(
    obs: &SourceObservation,
    prior: &GammaPoissonPrior,
    zipf_bounds: &ZipfScaleBounds,
    disp_cfg: &DispersionConfig,
    ci_alpha: f64,
    weight: f64,
    mean_sense_share: f64,
    structural_zero: bool,
) -> Result<SourceScoreDetail, FreqError> {
    let lemma_posterior = gamma_poisson_posterior(
        obs.lemma_count,
        obs.exposure_millions,
        prior,
        zipf_bounds,
        ci_alpha,
    )?;

    let (evenness_eff, axis_dispersions) = match &obs.dispersion {
        SourceDispersion::Axes { axes } => {
            if axes.is_empty() {
                return Err(FreqError::EmptyDispersionAxes);
            }
            let mut estimates = Vec::with_capacity(axes.len());
            let mut shrunk = Vec::with_capacity(axes.len());
            for axis in axes {
                let est = compute_dispersion(&axis.part_counts, &axis.part_totals, disp_cfg)?;
                shrunk.push(est.evenness_shrunk);
                estimates.push(est);
            }
            (combine_evenness_geometric(&shrunk)?, estimates)
        }
        SourceDispersion::FixedEvenness { evenness } => {
            if !evenness.is_finite() || !(0.0..=1.0).contains(evenness) {
                return Err(FreqError::InvalidEvenness { value: *evenness });
            }
            (normalize_zero(*evenness), Vec::new())
        }
        SourceDispersion::PriorOnly => (normalize_zero(disp_cfg.evenness_prior), Vec::new()),
    };

    let sense_rate_ppm = lemma_posterior.rate_ppm * mean_sense_share;
    let sense_zipf = rate_ppm_to_zipf(sense_rate_ppm)?;
    let sense_zipf_norm = normalize_zipf(sense_zipf, zipf_bounds)?;
    let x = dispersion_adjusted_score(sense_zipf_norm, evenness_eff, disp_cfg.dispersion_weight)?;

    Ok(SourceScoreDetail {
        digest: obs.digest.clone(),
        weight: normalize_zero(weight),
        lemma_count: normalize_zero(obs.lemma_count),
        effective_sense_count: normalize_zero(obs.lemma_count * mean_sense_share),
        lemma_posterior,
        sense_rate_ppm,
        sense_zipf,
        sense_zipf_norm,
        evenness_eff,
        axis_dispersions,
        x,
        structural_zero,
    })
}

fn sample_draw_evenness(
    dispersion: &SourceDispersion,
    fixed_evenness: f64,
    cfg: &DispersionConfig,
    bootstrap_dispersion: bool,
    rng: &mut DetPrng,
) -> Result<f64, FreqError> {
    if !bootstrap_dispersion {
        return Ok(fixed_evenness);
    }
    let SourceDispersion::Axes { axes } = dispersion else {
        return Ok(fixed_evenness);
    };
    let mut axis_evennesses = Vec::with_capacity(axes.len());
    for axis in axes {
        let sampled_counts: Vec<f64> = axis
            .part_counts
            .iter()
            .map(|&c| rng.sample_poisson(c))
            .collect();
        let est = compute_dispersion(&sampled_counts, &axis.part_totals, cfg)?;
        axis_evennesses.push(est.evenness_shrunk);
    }
    combine_evenness_geometric(&axis_evennesses)
}

/// Formats a spoken weight `w_spoken` as a canonical ratio label (e.g., `0.70 -> "70:30"`).
pub fn blend_label(w_spoken: f64) -> String {
    let sp = (w_spoken * 100.0).round() as i64;
    let wr = 100 - sp;
    format!("{sp}:{wr}")
}

/// Tie-aware Kendall's `tau_b` rank correlation over two equal-length score slices,
/// computed in `O(N log N)` time via Knight's (1966) merge-sort inversion count.
///
/// Returns `Ok(None)` when `n < 2` or either ranking is completely tied (zero variance).
/// Handles `x`-ties, `y`-ties, joint `(x, y)` ties, and `-0.0`/`+0.0` identically to
/// the exact `O(N^2)` pairwise definition.
pub fn kendall_tau_b(xs: &[f64], ys: &[f64]) -> Result<Option<f64>, FreqError> {
    if xs.len() != ys.len() {
        return Err(FreqError::InvalidInputSlice {
            name: "kendall_tau_b",
            detail: format!("slice length mismatch: {} != {}", xs.len(), ys.len()),
        });
    }
    for (idx, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(FreqError::InvalidInputSlice {
                name: "kendall_tau_b",
                detail: format!("non-finite entry at index {idx}: ({x}, {y})"),
            });
        }
    }
    let n = xs.len();
    if n < 2 {
        return Ok(None);
    }

    let mut pairs: Vec<(f64, f64)> = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| (normalize_zero(x), normalize_zero(y)))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut n1 = 0i128;
    let mut ties_xy = 0i128;
    let mut run_x = 1i128;
    let mut run_xy = 1i128;
    for i in 1..n {
        if pairs[i].0.total_cmp(&pairs[i - 1].0) == Ordering::Equal {
            run_x += 1;
            if pairs[i].1.total_cmp(&pairs[i - 1].1) == Ordering::Equal {
                run_xy += 1;
            } else {
                ties_xy += run_xy * (run_xy - 1) / 2;
                run_xy = 1;
            }
        } else {
            n1 += run_x * (run_x - 1) / 2;
            ties_xy += run_xy * (run_xy - 1) / 2;
            run_x = 1;
            run_xy = 1;
        }
    }
    n1 += run_x * (run_x - 1) / 2;
    ties_xy += run_xy * (run_xy - 1) / 2;

    let n_i = n as i128;
    let n0 = n_i * (n_i - 1) / 2;
    if n0 == n1 {
        return Ok(None);
    }

    let mut y_vals: Vec<f64> = pairs.into_iter().map(|(_, y)| y).collect();
    let mut buf = vec![0.0; n];
    // Because equal-x runs are already sorted ascending by y, strict inversions
    // in y_vals equal the exact count of discordant pairs D (x_i < x_j, y_i > y_j).
    let discordant = count_inversions_merge_sort(&mut y_vals, &mut buf);

    let mut n2 = 0i128;
    let mut run_y = 1i128;
    for i in 1..n {
        if y_vals[i].total_cmp(&y_vals[i - 1]) == Ordering::Equal {
            run_y += 1;
        } else {
            n2 += run_y * (run_y - 1) / 2;
            run_y = 1;
        }
    }
    n2 += run_y * (run_y - 1) / 2;

    if n0 == n2 {
        return Ok(None);
    }

    let denom = (((n0 - n1) as f64) * ((n0 - n2) as f64)).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return Ok(None);
    }
    // n0 = C + D + (n1 + n2 - ties_xy)  =>  C - D = n0 - n1 - n2 + ties_xy - 2*D.
    let diff = n0 - n1 - n2 + ties_xy - 2 * discordant;
    Ok(Some(normalize_zero(
        ((diff as f64) / denom).clamp(-1.0, 1.0),
    )))
}

fn count_inversions_merge_sort(values: &mut [f64], buf: &mut [f64]) -> i128 {
    let len = values.len();
    if len <= 1 {
        return 0;
    }
    let mid = len / 2;
    let (left, right) = values.split_at_mut(mid);
    let (buf_left, buf_right) = buf.split_at_mut(mid);
    let mut inv = count_inversions_merge_sort(left, buf_left);
    inv += count_inversions_merge_sort(right, buf_right);

    let mut i = 0usize;
    let mut j = 0usize;
    let mut k = 0usize;
    while i < left.len() && j < right.len() {
        if left[i].total_cmp(&right[j]) != Ordering::Greater {
            buf[k] = left[i];
            i += 1;
        } else {
            buf[k] = right[j];
            j += 1;
            inv += (left.len() - i) as i128;
        }
        k += 1;
    }
    if i < left.len() {
        buf[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        buf[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    values.copy_from_slice(buf);
    inv
}

/// Tie-aware Spearman's `rho` (Pearson correlation of midranks).
///
/// Returns `Ok(None)` when `n < 2` or either ranking has zero variance.
pub fn spearman_rho(xs: &[f64], ys: &[f64]) -> Result<Option<f64>, FreqError> {
    if xs.len() != ys.len() {
        return Err(FreqError::InvalidInputSlice {
            name: "spearman_rho",
            detail: format!("slice length mismatch: {} != {}", xs.len(), ys.len()),
        });
    }
    for (idx, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(FreqError::InvalidInputSlice {
                name: "spearman_rho",
                detail: format!("non-finite entry at index {idx}: ({x}, {y})"),
            });
        }
    }
    let n = xs.len();
    if n < 2 {
        return Ok(None);
    }
    let rx = midranks(xs);
    let ry = midranks(ys);
    let mean_x = rx.iter().sum::<f64>() / (n as f64);
    let mean_y = ry.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for (&a, &b) in rx.iter().zip(ry.iter()) {
        let da = a - mean_x;
        let db = b - mean_y;
        num += da * db;
        sx += da * da;
        sy += db * db;
    }
    let denom = (sx * sy).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return Ok(None);
    }
    Ok(Some(normalize_zero((num / denom).clamp(-1.0, 1.0))))
}

fn midranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cmp_f64_total(values[a], values[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && cmp_f64_total(values[order[j]], values[order[i]]) == Ordering::Equal {
            j += 1;
        }
        let avg = 0.5 * ((i + 1 + j) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg;
        }
        i = j;
    }
    ranks
}

/// Computes the top-`K` Jaccard overlap `|A_k ∩ B_k| / |A_k ∪ B_k|` between two
/// ranked LP lists (capped at `min(k, len)`). Returns `None` when empty or `k == 0`.
pub fn top_k_jaccard(ranked_a: &[String], ranked_b: &[String], k: usize) -> Option<f64> {
    if k == 0 || ranked_a.is_empty() || ranked_b.is_empty() {
        return None;
    }
    let set_a: BTreeSet<&str> = ranked_a.iter().take(k).map(String::as_str).collect();
    let set_b: BTreeSet<&str> = ranked_b.iter().take(k).map(String::as_str).collect();
    let union = set_a.union(&set_b).count();
    if union == 0 {
        return None;
    }
    let inter = set_a.intersection(&set_b).count();
    Some(normalize_zero((inter as f64) / (union as f64)))
}

/// Ranking snapshot at one point of the 7-point blend sensitivity grid (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridPointResult {
    pub w_spoken: f64,
    pub w_written: f64,
    pub label: String,
    pub scores: BTreeMap<String, f64>,
    pub ranked_lp_ids: Vec<String>,
    pub ranks: BTreeMap<String, usize>,
}

/// Pairwise rank correlation between two blend weights in the sensitivity grid (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairwiseRankCorrelation {
    pub blend_a: String,
    pub blend_b: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kendall_tau_b: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spearman_rho: Option<f64>,
}

/// Top-`K` Jaccard overlap of a blend weight against the default `70:30` baseline (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TopKJaccard {
    pub blend_label: String,
    pub k: usize,
    pub effective_k: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jaccard: Option<f64>,
}

/// Full 7-point sensitivity grid report across `50:50, 60:40, 70:30, 80:20, 85:15, 0:100, 100:0` (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensitivityGridReport {
    pub default_blend_label: String,
    pub grid_points: Vec<GridPointResult>,
    pub pairwise_correlations: Vec<PairwiseRankCorrelation>,
    pub top_k_jaccards: Vec<TopKJaccard>,
    pub rank_volatility_50_85: BTreeMap<String, usize>,
    pub spoken_ecdf: BTreeMap<String, f64>,
    pub written_ecdf: BTreeMap<String, f64>,
}

/// Runs the mandatory 7-point blend sensitivity sweep (`50:50..85:15` plus `0:100`
/// and `100:0`), computing all 21 pairwise Kendall/Spearman correlations, top-`K`
/// Jaccard overlaps against `70:30`, per-LP interior rank volatility, and
/// within-source empirical CDF cross-checks (§3, §6.2).
pub fn run_sensitivity_grid(
    scored: &[ScoredLp],
    cfg: &FreqEngineConfig,
) -> Result<SensitivityGridReport, FreqError> {
    cfg.validate()?;

    let mut seen = BTreeSet::new();
    for item in scored {
        validate_lp_id(&item.lp_id)?;
        if !seen.insert(item.lp_id.as_str()) {
            return Err(FreqError::DuplicateLpId {
                lp_id: item.lp_id.clone(),
            });
        }
    }

    let mut canonical_items: Vec<&ScoredLp> = scored.iter().collect();
    canonical_items.sort_by(|a, b| a.lp_id.cmp(&b.lp_id));

    let mut grid_points = Vec::with_capacity(CANONICAL_SENSITIVITY_WEIGHTS.len());
    for &w_s in &CANONICAL_SENSITIVITY_WEIGHTS {
        let mut scores = BTreeMap::new();
        let mut ranking_pairs: Vec<(String, f64)> = Vec::with_capacity(canonical_items.len());
        for item in &canonical_items {
            let u = item.utility_at_weight(w_s, cfg.u_min)?;
            scores.insert(item.lp_id.clone(), u);
            ranking_pairs.push((item.lp_id.clone(), u));
        }
        ranking_pairs.sort_by(|a, b| cmp_f64_total(b.1, a.1).then_with(|| a.0.cmp(&b.0)));

        let mut ranked_lp_ids = Vec::with_capacity(ranking_pairs.len());
        let mut ranks = BTreeMap::new();
        for (rank, (id, _)) in ranking_pairs.into_iter().enumerate() {
            ranks.insert(id.clone(), rank);
            ranked_lp_ids.push(id);
        }

        grid_points.push(GridPointResult {
            w_spoken: normalize_zero(w_s),
            w_written: normalize_zero(1.0 - w_s),
            label: blend_label(w_s),
            scores,
            ranked_lp_ids,
            ranks,
        });
    }

    // All 21 unordered pairs over the 7 grid points.
    let mut pairwise_correlations = Vec::with_capacity(21);
    for i in 0..grid_points.len() {
        let vec_a: Vec<f64> = grid_points[i].scores.values().copied().collect();
        for j in (i + 1)..grid_points.len() {
            let vec_b: Vec<f64> = grid_points[j].scores.values().copied().collect();
            pairwise_correlations.push(PairwiseRankCorrelation {
                blend_a: grid_points[i].label.clone(),
                blend_b: grid_points[j].label.clone(),
                kendall_tau_b: kendall_tau_b(&vec_a, &vec_b)?,
                spearman_rho: spearman_rho(&vec_a, &vec_b)?,
            });
        }
    }

    // Top-K Jaccard overlap against the 70:30 baseline (index 2 in CANONICAL_SENSITIVITY_WEIGHTS).
    let default_label = blend_label(DEFAULT_SPOKEN_WEIGHT);
    let baseline = grid_points
        .iter()
        .find(|gp| gp.label == default_label)
        .expect("CANONICAL_SENSITIVITY_WEIGHTS includes 70:30");

    let mut top_k_jaccards = Vec::new();
    for gp in &grid_points {
        for &k in &cfg.top_k_cutoffs {
            let effective_k = k.min(canonical_items.len());
            top_k_jaccards.push(TopKJaccard {
                blend_label: gp.label.clone(),
                k,
                effective_k,
                jaccard: top_k_jaccard(&baseline.ranked_lp_ids, &gp.ranked_lp_ids, k),
            });
        }
    }

    // Per-LP rank volatility across the interior 50:50..85:15 weights.
    let interior_labels: BTreeSet<String> = INTERIOR_SENSITIVITY_WEIGHTS
        .iter()
        .map(|&w| blend_label(w))
        .collect();
    let interior_points: Vec<&GridPointResult> = grid_points
        .iter()
        .filter(|gp| interior_labels.contains(&gp.label))
        .collect();

    let mut rank_volatility_50_85 = BTreeMap::new();
    for item in &canonical_items {
        let mut min_r = usize::MAX;
        let mut max_r = 0usize;
        for gp in &interior_points {
            if let Some(&r) = gp.ranks.get(&item.lp_id) {
                min_r = min_r.min(r);
                max_r = max_r.max(r);
            }
        }
        let vol = if min_r == usize::MAX {
            0
        } else {
            max_r - min_r
        };
        rank_volatility_50_85.insert(item.lp_id.clone(), vol);
    }

    // Within-source empirical CDF cross-check (§3).
    let spoken_zipfs: BTreeMap<String, f64> = canonical_items
        .iter()
        .filter_map(|item| {
            item.spoken
                .as_ref()
                .map(|s| (item.lp_id.clone(), s.sense_zipf))
        })
        .collect();
    let written_zipfs: BTreeMap<String, f64> = canonical_items
        .iter()
        .filter_map(|item| {
            item.written
                .as_ref()
                .map(|w| (item.lp_id.clone(), w.sense_zipf))
        })
        .collect();

    Ok(SensitivityGridReport {
        default_blend_label: default_label,
        grid_points,
        pairwise_correlations,
        top_k_jaccards,
        rank_volatility_50_85,
        spoken_ecdf: empirical_cdf_quantiles(&spoken_zipfs)?,
        written_ecdf: empirical_cdf_quantiles(&written_zipfs)?,
    })
}

/// Feeds scored Row 3 vocabulary items directly into the canonical read-only
/// [`crate::obligations::partition_vocab`] contract (`disjoint-v1`).
pub fn partition_scored_vocab(scored: &[ScoredLp]) -> Result<PartitionResult, FreqError> {
    let inputs: Vec<PartitionInput> = scored.iter().map(ScoredLp::to_partition_input).collect();
    Ok(partition_vocab(&inputs)?)
}

/// Feeds scored Row 3 vocabulary items directly into
/// [`crate::obligations::partition_vocab_with_rule`] with a custom [`TierPartitionRule`].
pub fn partition_scored_vocab_with_rule(
    scored: &[ScoredLp],
    rule: &TierPartitionRule,
) -> Result<PartitionResult, FreqError> {
    let inputs: Vec<PartitionInput> = scored.iter().map(ScoredLp::to_partition_input).collect();
    Ok(partition_vocab_with_rule(&inputs, rule)?)
}

/// Per-source summary inside a `kotogram-lp-utility/v1` artifact (§6.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UtilityArtifactSource {
    pub digest: Option<String>,
    pub weight: f64,
    pub count: f64,
    pub zipf: f64,
    pub evenness: f64,
    pub x: f64,
    pub structural_zero: bool,
}

/// Container for CEJC (spoken) and BCCWJ (written) source records (§6.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UtilityArtifactSources {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cejc: Option<UtilityArtifactSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bccwj: Option<UtilityArtifactSource>,
}

/// Derived `kotogram-lp-utility/v1` artifact record (§6.4) paired with the
/// canonical Row 3 disjoint 5-tier assignment (`tier` + `is_tail`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LpUtilityArtifact {
    pub schema: String,
    pub lp_id: String,
    pub lp_kind: LpKind,
    pub edition: String,
    pub alignment_unit: String,
    pub sense_k: u32,
    pub sense_prior: SensePriorKind,
    pub audit_tier: AuditTier,
    pub blend_status: BlendStatus,
    pub sources: UtilityArtifactSources,
    pub u_freq: f64,
    pub u_freq_ci_lo: f64,
    pub u_freq_ci_hi: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u_written_only: Option<f64>,
    pub tier: VocabTier,
    pub is_tail: bool,
    pub rank_volatility_50_85: usize,
    pub symbolic_fixture: bool,
}

/// Validates that a serialized [`LpUtilityArtifact`] contains zero forbidden
/// raw-corpus payload keys or dump markers by delegating to
/// [`crate::obligations::scan_json_for_embedded_payloads`] (§8).
pub fn validate_utility_artifact_no_raw_text(
    artifact: &LpUtilityArtifact,
) -> Result<(), FreqError> {
    let val = serde_json::to_value(artifact).map_err(|e| FreqError::NumericalFailure {
        detail: format!("failed to serialize LpUtilityArtifact: {e}"),
    })?;
    let violations = scan_json_for_embedded_payloads(&val);
    if !violations.is_empty() {
        let summary: Vec<String> = violations
            .iter()
            .take(5)
            .map(|v| format!("{v:?}"))
            .collect();
        return Err(FreqError::PayloadGuardViolation {
            count: violations.len(),
            summary: summary.join("; "),
        });
    }
    Ok(())
}

/// End-to-end Row 3 ranked edition output combining per-LP utility scores,
/// 7-point sensitivity diagnostics, disjoint 5-tier partition, and verified
/// `kotogram-lp-utility/v1` artifacts.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedVocabEdition {
    pub scored: Vec<ScoredLp>,
    pub sensitivity: SensitivityGridReport,
    pub partition: PartitionResult,
    pub artifacts: Vec<LpUtilityArtifact>,
}

/// External source provenance binding a frequency-ranking run to cataloged
/// third-party dictionaries and word-frequency tables (Principal Ruling D12).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrequencySourceProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken_source: Option<SourceRightsRef>,
    /// Optional additional pinned SHA-256 digests for companion archives covered
    /// by `spoken_source` (e.g., an LUW table published under the same data card).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spoken_additional_sha256s: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written_source: Option<SourceRightsRef>,
    /// Optional additional pinned SHA-256 digests for companion archives covered
    /// by `written_source` (e.g., `BCCWJ` LUW alongside `BCCWJ` SUW).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub written_additional_sha256s: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auxiliary_sources: Vec<SourceRightsRef>,
}

impl FrequencySourceProvenance {
    /// Returns a cloned provenance record with companion SHA-256 lists and
    /// `auxiliary_sources` sorted into deterministic canonical order.
    pub fn canonicalized(&self) -> Self {
        let mut out = self.clone();
        out.spoken_additional_sha256s.sort();
        out.spoken_additional_sha256s.dedup();
        out.written_additional_sha256s.sort();
        out.written_additional_sha256s.dedup();
        out.auxiliary_sources
            .sort_by(|a, b| a.card_id.cmp(&b.card_id).then_with(|| a.cmp(b)));
        out
    }

    /// Collects normalized allowed SHA-256 digests for the given channel
    /// (`spoken` if `is_spoken`, else `written`).
    pub(crate) fn allowed_channel_sha256s(&self, is_spoken: bool) -> BTreeSet<String> {
        let (card, extras) = if is_spoken {
            (&self.spoken_source, &self.spoken_additional_sha256s)
        } else {
            (&self.written_source, &self.written_additional_sha256s)
        };
        let mut allowed = BTreeSet::new();
        if let Some(raw) = card.as_ref().and_then(|c| c.source_sha256.as_deref()) {
            if let Ok(norm) = normalize_sha256(raw) {
                allowed.insert(norm);
            }
        }
        for raw in extras {
            if let Ok(norm) = normalize_sha256(raw) {
                allowed.insert(norm);
            }
        }
        allowed
    }
}

/// Deterministic audit report produced by [`audit_frequency_provenance`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrequencyRightsAuditReport {
    pub valid: bool,
    pub active_caps: Vec<HardCapSignal>,
    pub violations: Vec<ObligationViolation>,
}

/// Audits frequency-ranking source provenance against D12 `PersonalUseCataloged`,
/// `OfflineReferenceOnly`, `MitDistributable`, rejected-source, and SHA-256
/// digest rules.
///
/// Permits cataloged personal-use datasets (`edrdg-jmdict`, `ninjal-cejc`,
/// `ninjal-bccwj`, `ninjal-unidic`, `worksapp-sudachidict`, `jawiki-ja`,
/// `aozora-bunko`, `jpf-jf-standard-irodori`) backed by
/// `LICENSING_CONSIDERATIONS.md` + `docs/data-cards/<name>.md` + pinned SHA-256,
/// while failing closed with `HardCapKind::UnlicensedContentInRepo` (`cap <= 59`)
/// on any uncataloged source, missing provenance, rejected source, digest
/// mismatch, or missing catalog/data-card file on disk.
pub fn audit_frequency_provenance(
    inputs: &[LpFrequencyInput],
    provenance: &FrequencySourceProvenance,
    repo_root: Option<&Path>,
) -> FrequencyRightsAuditReport {
    let mut violations = Vec::new();
    let mut all_cards = Vec::new();
    if let Some(card) = &provenance.spoken_source {
        all_cards.push(card.clone());
    }
    if let Some(card) = &provenance.written_source {
        all_cards.push(card.clone());
    }
    all_cards.extend(provenance.auxiliary_sources.iter().cloned());

    let mut seen_cards = BTreeSet::new();
    for card in &all_cards {
        if !seen_cards.insert(card.card_id.as_str()) {
            violations.push(ObligationViolation::DuplicateSourceCardId {
                card_id: card.card_id.clone(),
            });
        }
        validate_source_rights_card(card, false, &mut violations);
    }

    if let Some(root) = repo_root {
        violations.extend(verify_source_cards_on_disk(&all_cards, root));
    }

    let check_channel = |channel: &'static str,
                         card: Option<&SourceRightsRef>,
                         additional_shas: &[String],
                         allowed_shas: &BTreeSet<String>,
                         inputs: &[LpFrequencyInput],
                         extract: fn(&LpFrequencyInput) -> Option<&SourceObservation>,
                         violations: &mut Vec<ObligationViolation>| {
        if !additional_shas.is_empty() && card.is_none() {
            violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                card_id: format!("missing-{channel}-source"),
                detail: format!(
                    "{channel}_additional_sha256s requires a cataloged {channel}_source provenance entry"
                ),
            });
        }
        for (idx, raw) in additional_shas.iter().enumerate() {
            if let Err(detail) = normalize_sha256(raw) {
                violations.push(ObligationViolation::InvalidSha256 {
                    field: format!("{channel}_additional_sha256s[{idx}]"),
                    detail: detail.clone(),
                });
                violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                    card_id: card
                        .map(|c| c.card_id.clone())
                        .unwrap_or_else(|| format!("missing-{channel}-source")),
                    detail: format!("invalid {channel}_additional_sha256s[{idx}]: {detail}"),
                });
            }
        }
        let mut any_obs = false;
        for input in inputs {
            let Some(obs) = extract(input) else {
                continue;
            };
            any_obs = true;
            if let Some(obs_raw) = obs.digest.as_deref() {
                match (card, normalize_sha256(obs_raw)) {
                    (Some(c), Ok(_)) if allowed_shas.is_empty() => {
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: c.card_id.clone(),
                            detail: format!(
                                "{channel} observation for `{}` specifies digest but source card lacks valid source_sha256",
                                input.lp_id
                            ),
                        });
                    }
                    (Some(c), Ok(obs_norm)) if !allowed_shas.contains(&obs_norm) => {
                        let expected_list: Vec<&str> =
                            allowed_shas.iter().map(String::as_str).collect();
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: c.card_id.clone(),
                            detail: format!(
                                "{channel} observation digest `{obs_norm}` for `{}` does not match cataloged source_sha256 ({})",
                                input.lp_id,
                                expected_list.join(", ")
                            ),
                        });
                    }
                    (Some(c), Err(err)) => {
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: c.card_id.clone(),
                            detail: format!(
                                "invalid {channel} observation digest for `{}`: {err}",
                                input.lp_id
                            ),
                        });
                    }
                    (None, _) => {}
                    _ => {}
                }
            }
        }
        if any_obs && card.is_none() {
            violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                card_id: format!("missing-{channel}-source"),
                detail: format!(
                    "frequency inputs include {channel} observations without a cataloged {channel}_source provenance entry"
                ),
            });
        }
    };

    let spoken_allowed = provenance.allowed_channel_sha256s(true);
    let written_allowed = provenance.allowed_channel_sha256s(false);
    check_channel(
        "spoken",
        provenance.spoken_source.as_ref(),
        &provenance.spoken_additional_sha256s,
        &spoken_allowed,
        inputs,
        |i| i.spoken.as_ref(),
        &mut violations,
    );
    check_channel(
        "written",
        provenance.written_source.as_ref(),
        &provenance.written_additional_sha256s,
        &written_allowed,
        inputs,
        |i| i.written.as_ref(),
        &mut violations,
    );

    violations.sort();
    violations.dedup();

    let mut active_caps = Vec::new();
    if violations
        .iter()
        .any(ObligationViolation::is_rights_or_payload_violation)
    {
        active_caps.push(HardCapSignal {
            kind: HardCapKind::UnlicensedContentInRepo,
            detail: Some(
                "frequency provenance failed D12 PersonalUseCataloged / licensing guard"
                    .to_string(),
            ),
            evidence_uri: None,
        });
    }

    FrequencyRightsAuditReport {
        valid: violations.is_empty(),
        active_caps,
        violations,
    }
}

/// Audits emitted [`LpUtilityArtifact`] records against [`FrequencySourceProvenance`]
/// and optional on-disk `repo_root` parity (`docs/data-cards/` + `LICENSING_CONSIDERATIONS.md`).
pub fn audit_utility_artifacts_provenance(
    artifacts: &[LpUtilityArtifact],
    provenance: &FrequencySourceProvenance,
    repo_root: Option<&Path>,
) -> FrequencyRightsAuditReport {
    let mut report = audit_frequency_provenance(&[], provenance, repo_root);
    let spoken_allowed = provenance.allowed_channel_sha256s(true);
    let written_allowed = provenance.allowed_channel_sha256s(false);

    let check_channel = |channel: &'static str,
                         card: Option<&SourceRightsRef>,
                         allowed: &BTreeSet<String>,
                         extract: fn(&LpUtilityArtifact) -> Option<&UtilityArtifactSource>,
                         violations: &mut Vec<ObligationViolation>| {
        let mut any_obs = false;
        for art in artifacts {
            let Some(src) = extract(art) else {
                continue;
            };
            any_obs = true;
            if let Some(raw) = src.digest.as_deref() {
                match (card, normalize_sha256(raw)) {
                    (Some(c), Ok(_)) if allowed.is_empty() => {
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: c.card_id.clone(),
                            detail: format!(
                                "{channel} artifact `{}` specifies digest but source card lacks valid source_sha256",
                                art.lp_id
                            ),
                        });
                    }
                    (Some(c), Ok(norm)) if !allowed.contains(&norm) => {
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: c.card_id.clone(),
                            detail: format!(
                                "{channel} artifact digest `{norm}` for `{}` does not match cataloged source_sha256",
                                art.lp_id
                            ),
                        });
                    }
                    (Some(c), Err(err)) => {
                        violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                            card_id: c.card_id.clone(),
                            detail: format!(
                                "invalid {channel} artifact digest for `{}`: {err}",
                                art.lp_id
                            ),
                        });
                    }
                    (None, _) => {}
                    _ => {}
                }
            }
        }
        if any_obs && card.is_none() {
            violations.push(ObligationViolation::UncatalogedPersonalUseSource {
                card_id: format!("missing-{channel}-source"),
                detail: format!(
                    "utility artifacts include {channel} sources without a cataloged {channel}_source provenance entry"
                ),
            });
        }
    };

    check_channel(
        "spoken",
        provenance.spoken_source.as_ref(),
        &spoken_allowed,
        |a| a.sources.cejc.as_ref(),
        &mut report.violations,
    );
    check_channel(
        "written",
        provenance.written_source.as_ref(),
        &written_allowed,
        |a| a.sources.bccwj.as_ref(),
        &mut report.violations,
    );

    report.violations.sort();
    report.violations.dedup();
    report.valid = report.violations.is_empty();
    if report
        .violations
        .iter()
        .any(ObligationViolation::is_rights_or_payload_violation)
        && report.active_caps.is_empty()
    {
        report.active_caps.push(HardCapSignal {
            kind: HardCapKind::UnlicensedContentInRepo,
            detail: Some(
                "utility artifact provenance failed D12 PersonalUseCataloged / licensing guard"
                    .to_string(),
            ),
            evidence_uri: None,
        });
    }
    report
}

/// Runs [`audit_frequency_provenance`] fail-closed before executing
/// [`rank_and_partition_vocab`] under the canonical partition rule.
pub fn rank_and_partition_vocab_with_provenance(
    inputs: &[LpFrequencyInput],
    provenance: &FrequencySourceProvenance,
    repo_root: Option<&Path>,
    edition: &str,
    cfg: &FreqEngineConfig,
) -> Result<RankedVocabEdition, FreqError> {
    rank_and_partition_vocab_with_provenance_and_rule(
        inputs,
        provenance,
        repo_root,
        edition,
        cfg,
        &TierPartitionRule::canonical(),
    )
}

/// Runs [`audit_frequency_provenance`] fail-closed before executing
/// [`rank_and_partition_vocab_with_rule`] with a custom [`TierPartitionRule`].
pub fn rank_and_partition_vocab_with_provenance_and_rule(
    inputs: &[LpFrequencyInput],
    provenance: &FrequencySourceProvenance,
    repo_root: Option<&Path>,
    edition: &str,
    cfg: &FreqEngineConfig,
    rule: &TierPartitionRule,
) -> Result<RankedVocabEdition, FreqError> {
    let report = audit_frequency_provenance(inputs, provenance, repo_root);
    if !report.valid {
        let summary: Vec<String> = report
            .violations
            .iter()
            .take(5)
            .map(|v| format!("{v:?}"))
            .collect();
        return Err(FreqError::RightsViolation {
            count: report.violations.len(),
            summary: summary.join("; "),
        });
    }
    rank_and_partition_vocab_with_rule(inputs, edition, cfg, rule)
}

/// End-to-end Row 3 pipeline: validates and scores every LP, runs the 7-point
/// sensitivity grid, assigns disjoint 5-tier buckets via canonical
/// [`crate::obligations::partition_vocab`], and emits payload-checked
/// `kotogram-lp-utility/v1` artifacts.
pub fn rank_and_partition_vocab(
    inputs: &[LpFrequencyInput],
    edition: &str,
    cfg: &FreqEngineConfig,
) -> Result<RankedVocabEdition, FreqError> {
    rank_and_partition_vocab_with_rule(inputs, edition, cfg, &TierPartitionRule::canonical())
}

/// End-to-end Row 3 pipeline using a custom [`TierPartitionRule`].
pub fn rank_and_partition_vocab_with_rule(
    inputs: &[LpFrequencyInput],
    edition: &str,
    cfg: &FreqEngineConfig,
    rule: &TierPartitionRule,
) -> Result<RankedVocabEdition, FreqError> {
    cfg.validate()?;
    if edition.trim().is_empty() || edition.trim() != edition {
        return Err(FreqError::InvalidHyperparameter {
            name: "edition",
            detail: "edition must be non-empty without leading/trailing whitespace".to_string(),
        });
    }
    if let Err(detail) = rule.validate_math() {
        return Err(FreqError::InvalidHyperparameter {
            name: "tier_partition_rule",
            detail,
        });
    }
    if cfg.u_min < rule.u_min {
        return Err(FreqError::InvalidHyperparameter {
            name: "u_min",
            detail: format!(
                "engine u_min ({}) must be >= partition rule u_min ({})",
                cfg.u_min, rule.u_min
            ),
        });
    }

    let mut seen = BTreeSet::new();
    let mut scored = Vec::with_capacity(inputs.len());
    for input in inputs {
        validate_lp_id(&input.lp_id)?;
        if !seen.insert(input.lp_id.as_str()) {
            return Err(FreqError::DuplicateLpId {
                lp_id: input.lp_id.clone(),
            });
        }
        scored.push(score_lp(input, cfg)?);
    }
    scored.sort_by(|a, b| a.lp_id.cmp(&b.lp_id));

    let sensitivity = run_sensitivity_grid(&scored, cfg)?;
    let partition = partition_scored_vocab_with_rule(&scored, rule)?;

    let mut artifacts = Vec::with_capacity(scored.len());
    for item in &scored {
        let assign = partition
            .assignments
            .get(&item.lp_id)
            .expect("partition_vocab covers every input LP without drops");
        let vol = sensitivity
            .rank_volatility_50_85
            .get(&item.lp_id)
            .copied()
            .unwrap_or(0);
        let artifact = LpUtilityArtifact {
            schema: LP_UTILITY_SCHEMA.to_string(),
            lp_id: item.lp_id.clone(),
            lp_kind: item.kind,
            edition: edition.to_string(),
            alignment_unit: item.alignment_unit.clone(),
            sense_k: item.sense_k,
            sense_prior: item.sense_prior,
            audit_tier: item.audit_tier,
            blend_status: item.blend_status,
            sources: UtilityArtifactSources {
                cejc: item.spoken.as_ref().map(to_artifact_source),
                bccwj: item.written.as_ref().map(to_artifact_source),
            },
            u_freq: item.u_freq,
            u_freq_ci_lo: item.u_freq_ci_lo,
            u_freq_ci_hi: item.u_freq_ci_hi,
            u_written_only: item.u_written_only,
            tier: assign.tier,
            is_tail: assign.is_tail,
            rank_volatility_50_85: vol,
            symbolic_fixture: item.symbolic_fixture,
        };
        validate_utility_artifact_no_raw_text(&artifact)?;
        artifacts.push(artifact);
    }

    Ok(RankedVocabEdition {
        scored,
        sensitivity,
        partition,
        artifacts,
    })
}

fn to_artifact_source(detail: &SourceScoreDetail) -> UtilityArtifactSource {
    UtilityArtifactSource {
        digest: detail.digest.clone(),
        weight: detail.weight,
        count: detail.lemma_count,
        zipf: detail.sense_zipf,
        evenness: detail.evenness_eff,
        x: detail.x,
        structural_zero: detail.structural_zero,
    }
}

fn validate_positive_finite(name: &'static str, value: f64) -> Result<(), FreqError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FreqError::InvalidHyperparameter {
            name,
            detail: format!("must be finite and > 0.0, got {value}"),
        });
    }
    Ok(())
}

fn validate_non_negative_count(field: &'static str, value: f64) -> Result<(), FreqError> {
    if !value.is_finite() || value < 0.0 {
        return Err(FreqError::InvalidCount { field, value });
    }
    Ok(())
}

fn validate_positive_exposure(field: &'static str, value: f64) -> Result<(), FreqError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FreqError::InvalidExposure { field, value });
    }
    Ok(())
}

fn validate_ci_alpha(ci_alpha: f64) -> Result<(), FreqError> {
    if !ci_alpha.is_finite() || ci_alpha <= 0.0 || ci_alpha >= 1.0 {
        return Err(FreqError::InvalidProbability {
            name: "ci_alpha",
            value: ci_alpha,
        });
    }
    Ok(())
}

fn validate_blend_weight(w_spoken: f64) -> Result<(), FreqError> {
    if !w_spoken.is_finite() || !(0.0..=1.0).contains(&w_spoken) {
        return Err(FreqError::InvalidBlendWeight { value: w_spoken });
    }
    Ok(())
}

fn validate_mc_draws(draws: usize) -> Result<(), FreqError> {
    if draws < 2 {
        return Err(FreqError::InvalidMcDraws { draws });
    }
    Ok(())
}

fn validate_lp_id(lp_id: &str) -> Result<(), FreqError> {
    if lp_id.is_empty() || lp_id.trim() != lp_id {
        return Err(FreqError::InvalidLpId {
            lp_id: lp_id.to_string(),
            detail: "must be non-empty without leading/trailing whitespace".to_string(),
        });
    }
    Ok(())
}

fn log_sum_exp_pair(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn empirical_quantile_mut(samples: &mut [f64], p: f64) -> f64 {
    samples.sort_by(|&a, &b| cmp_f64_total(a, b));
    empirical_quantile_sorted(samples, p)
}

fn empirical_quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n == 1 {
        return normalize_zero(sorted[0]);
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo_idx = pos.floor() as usize;
    let hi_idx = pos.ceil() as usize;
    if lo_idx == hi_idx {
        normalize_zero(sorted[lo_idx])
    } else {
        let frac = pos - (lo_idx as f64);
        normalize_zero(sorted[lo_idx] + frac * (sorted[hi_idx] - sorted[lo_idx]))
    }
}

fn cmp_f64_total(a: f64, b: f64) -> Ordering {
    normalize_zero(a).total_cmp(&normalize_zero(b))
}

fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}
