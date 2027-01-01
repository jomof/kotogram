//! Server-computed logarithmic learner level curve (`1..=100`, `k = 30.0`).
//!
//! Decoupled from score and immune to repetition farming: each Learning Point (LP)
//! in the loaded edition contributes a bounded progress weight `p_i in [0.0, 1.0]`
//! derived from canonical Track P [`MasteryStatus`] + [`LpRecord`] + D17 placement,
//! averaged over `total_edition_lps` (`N`), mapped through a front-loaded logarithmic
//! curve (`98 * ln(1 + 30*f) / ln(31)`), and clamped by a monotonic per-profile
//! high-water mark. Level `100` is reachable strictly iff `durable_count == N && N > 0`.

use serde::{Deserialize, Serialize};

use crate::{LpRecord, MasteryState, MasteryStatus};

/// Logarithmic curve shape parameter (`k = 30.0`).
pub const LEVEL_CURVE_K: f64 = 30.0;

/// Target FSRS `s90` stability threshold (days) matching [`crate::MasteryConfig::min_s90_days`].
pub const DURABLE_S90_DAYS: f64 = 14.0;

/// Minimum displayed learner level.
pub const LEVEL_MIN: u32 = 1;

/// Maximum displayed learner level (strictly gated on `durable_count == total_edition_lps`).
pub const LEVEL_MAX: u32 = 100;

/// Maximum sub-level progress in basis points (`100.00%`).
pub const LEVEL_PROGRESS_BPS_MAX: u32 = 10_000;

/// Maximum learner XP (linear in live mastery fraction, reaching `5_000_000` at `Lv 100`).
pub const XP_MAX: u32 = 5_000_000;

/// Progress weight for an unseen LP.
pub const WEIGHT_UNSEEN: f64 = 0.00;

/// Progress weight for an introduced or organically reviewed LP with zero unaided passes.
pub const WEIGHT_INTRODUCED_NO_PASS: f64 = 0.15;

/// Base progress weight for an LP with at least one organic unaided pass.
pub const WEIGHT_LEARNING_BASE: f64 = 0.25;

/// Additional progress span (`0.25 -> 0.75`) scaled by `s90 / DURABLE_S90_DAYS`.
pub const WEIGHT_LEARNING_SPAN: f64 = 0.50;

/// Progress weight for an active, non-demoted D17 placed LP not yet organically durable.
pub const WEIGHT_PLACED: f64 = 0.50;

/// Progress weight for an organically durable LP that has temporarily lapsed to `Rusty`.
pub const WEIGHT_RUSTY: f64 = 0.85;

/// Progress weight for an LP currently at [`MasteryStatus::Durable`].
pub const WEIGHT_DURABLE: f64 = 1.00;

/// Per-LP mastery and scheduling slice fed into [`compute_level_progress`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LevelLpInput {
    /// Canonical organic Track P mastery status from [`MasteryState`].
    pub mastery_status: MasteryStatus,
    /// Whether this LP has ever reached [`MasteryStatus::Durable`] organically.
    pub ever_achieved_durable: bool,
    /// Whether this LP has been introduced (or reviewed organically on Track P).
    pub introduced: bool,
    /// Organic Track P review count (`0` when unseen or placement-only).
    pub organic_review_count: u64,
    /// Organic Track P `unaided_correct` count.
    pub organic_unaided_correct_count: u64,
    /// Current Track P FSRS `s90` stability in days (`0.0` if unseen).
    pub s90_days: f32,
    /// Whether the LP holds an active, non-demoted D17 placement credit.
    pub placed_active: bool,
}

impl LevelLpInput {
    /// Build a [`LevelLpInput`] from optional per-LP mastery, Track P record,
    /// introduction flag, and active (non-demoted) placement flag.
    pub fn from_states(
        mastery: Option<&MasteryState>,
        record: Option<&LpRecord>,
        introduced: bool,
        placed_active: bool,
    ) -> Self {
        let (mastery_status, ever_achieved_durable) = mastery
            .map(|m| (m.status, m.ever_achieved_durable))
            .unwrap_or((MasteryStatus::Learning, false));
        let (organic_review_count, organic_unaided_correct_count, s90_days) = record
            .map(|r| (r.review_count, r.unaided_correct_count, r.last_s90_days))
            .unwrap_or((0, 0, 0.0));
        Self {
            mastery_status,
            ever_achieved_durable,
            introduced,
            organic_review_count,
            organic_unaided_correct_count,
            s90_days,
            placed_active,
        }
    }
}

/// Public server-computed learner level summary exposed via JSON-RPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelProgress {
    pub level: u32,
    pub level_progress_bps: u32,
    pub xp: u32,
    pub xp_to_next_level: u32,
    pub durable_count: u32,
    pub total_edition_lps: u32,
    pub edition_ratified: bool,
    pub high_water_level: u32,
}

/// Detailed level breakdown including diagnostics for `admin.srs_inspector`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LevelBreakdown {
    pub progress: LevelProgress,
    pub raw_level: u32,
    pub weighted_progress_sum: f64,
    pub ever_durable_count: u32,
}

/// Compute bounded per-LP progress weight `p_i in [0.0, 1.0]`.
pub fn lp_progress_weight(input: &LevelLpInput) -> f64 {
    match input.mastery_status {
        MasteryStatus::Durable => WEIGHT_DURABLE,
        MasteryStatus::Rusty => WEIGHT_RUSTY,
        MasteryStatus::Learning => {
            if input.ever_achieved_durable {
                return WEIGHT_RUSTY;
            }
            let placed_w = if input.placed_active {
                WEIGHT_PLACED
            } else {
                WEIGHT_UNSEEN
            };
            let organic_w = if input.organic_unaided_correct_count >= 1 {
                let s90 = if input.s90_days.is_finite() {
                    (f64::from(input.s90_days) / DURABLE_S90_DAYS).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                WEIGHT_LEARNING_BASE + WEIGHT_LEARNING_SPAN * s90
            } else if input.introduced || input.organic_review_count >= 1 {
                WEIGHT_INTRODUCED_NO_PASS
            } else {
                WEIGHT_UNSEEN
            };
            organic_w.max(placed_w)
        }
    }
}

/// Evaluate the logarithmic level curve and diagnostic breakdown from per-LP inputs.
pub fn compute_level_breakdown<'a, I>(
    lp_states: I,
    total_edition_lps: u32,
    edition_ratified: bool,
    prior_high_water_level: u32,
) -> LevelBreakdown
where
    I: IntoIterator<Item = &'a LevelLpInput>,
{
    let mut weighted_progress_sum = 0.0_f64;
    let mut durable_count = 0_u32;
    let mut ever_durable_count = 0_u32;

    for lp in lp_states {
        weighted_progress_sum += lp_progress_weight(lp);
        if lp.mastery_status == MasteryStatus::Durable {
            durable_count = durable_count.saturating_add(1);
            ever_durable_count = ever_durable_count.saturating_add(1);
        } else if lp.ever_achieved_durable || lp.mastery_status == MasteryStatus::Rusty {
            ever_durable_count = ever_durable_count.saturating_add(1);
        }
    }

    if total_edition_lps == 0 {
        let clamped_hw = prior_high_water_level.clamp(LEVEL_MIN, LEVEL_MAX);
        return LevelBreakdown {
            progress: LevelProgress {
                level: clamped_hw,
                level_progress_bps: if clamped_hw == LEVEL_MAX {
                    LEVEL_PROGRESS_BPS_MAX
                } else {
                    0
                },
                xp: 0,
                xp_to_next_level: 0,
                durable_count: 0,
                total_edition_lps: 0,
                edition_ratified,
                high_water_level: clamped_hw,
            },
            raw_level: LEVEL_MIN,
            weighted_progress_sum: 0.0,
            ever_durable_count: 0,
        };
    }

    let capped_durable = durable_count.min(total_edition_lps);
    let capped_ever_durable = ever_durable_count.min(total_edition_lps);
    let capped_sum = weighted_progress_sum.clamp(0.0, f64::from(total_edition_lps));

    let f = (capped_sum / f64::from(total_edition_lps)).clamp(0.0, 1.0);
    let raw = 98.0 * (1.0 + LEVEL_CURVE_K * f).ln() / (1.0 + LEVEL_CURVE_K).ln();
    let curve_level = (1 + (raw.floor() as u32)).clamp(LEVEL_MIN, 99);
    let raw_level = if capped_durable == total_edition_lps {
        LEVEL_MAX
    } else {
        curve_level
    };

    let high_water_level = prior_high_water_level
        .clamp(LEVEL_MIN, LEVEL_MAX)
        .max(raw_level);
    let level = raw_level.max(high_water_level);

    let level_progress_bps = if level == LEVEL_MAX {
        LEVEL_PROGRESS_BPS_MAX
    } else if raw_level < level {
        0
    } else if level == 99 {
        ((f64::from(capped_durable) / f64::from(total_edition_lps.max(1))).clamp(0.0, 1.0)
            * f64::from(LEVEL_PROGRESS_BPS_MAX))
        .floor()
        .clamp(0.0, 9_999.0) as u32
    } else {
        ((raw - raw.floor()).clamp(0.0, 1.0) * f64::from(LEVEL_PROGRESS_BPS_MAX))
            .round()
            .clamp(0.0, 9_999.0) as u32
    };

    let xp = if capped_durable == total_edition_lps {
        XP_MAX
    } else {
        (f * f64::from(XP_MAX))
            .round()
            .clamp(0.0, f64::from(XP_MAX - 1)) as u32
    };

    let xp_to_next_level = if level >= LEVEL_MAX {
        0
    } else if level == 99 {
        XP_MAX.saturating_sub(xp).max(1)
    } else {
        let f_next = (31.0_f64.powf(f64::from(level) / 98.0) - 1.0) / LEVEL_CURVE_K;
        let xp_next = (f_next * f64::from(XP_MAX))
            .round()
            .clamp(0.0, f64::from(XP_MAX - 1)) as u32;
        xp_next.saturating_sub(xp).max(1)
    };

    LevelBreakdown {
        progress: LevelProgress {
            level,
            level_progress_bps,
            xp,
            xp_to_next_level,
            durable_count: capped_durable,
            total_edition_lps,
            edition_ratified,
            high_water_level,
        },
        raw_level,
        weighted_progress_sum: capped_sum,
        ever_durable_count: capped_ever_durable,
    }
}

/// Evaluate the logarithmic level curve from per-LP inputs.
pub fn compute_level_progress<'a, I>(
    lp_states: I,
    total_edition_lps: u32,
    edition_ratified: bool,
    prior_high_water_level: u32,
) -> LevelProgress
where
    I: IntoIterator<Item = &'a LevelLpInput>,
{
    compute_level_breakdown(
        lp_states,
        total_edition_lps,
        edition_ratified,
        prior_high_water_level,
    )
    .progress
}

#[cfg(test)]
mod tests {
    use super::*;

    fn durable_lp() -> LevelLpInput {
        LevelLpInput {
            mastery_status: MasteryStatus::Durable,
            ever_achieved_durable: true,
            introduced: true,
            organic_review_count: 3,
            organic_unaided_correct_count: 3,
            s90_days: 28.0,
            placed_active: false,
        }
    }

    fn rusty_lp() -> LevelLpInput {
        LevelLpInput {
            mastery_status: MasteryStatus::Rusty,
            ever_achieved_durable: true,
            introduced: true,
            organic_review_count: 5,
            organic_unaided_correct_count: 3,
            s90_days: 8.0,
            placed_active: false,
        }
    }

    fn placed_lp() -> LevelLpInput {
        LevelLpInput {
            mastery_status: MasteryStatus::Learning,
            ever_achieved_durable: false,
            introduced: true,
            organic_review_count: 0,
            organic_unaided_correct_count: 0,
            s90_days: 20.0,
            placed_active: true,
        }
    }

    #[test]
    fn zero_edition_lps_guard_and_empty_profile_stay_at_level_one() {
        let empty = compute_level_progress(std::iter::empty(), 0, false, 1);
        assert_eq!(empty.level, 1);
        assert_eq!(empty.level_progress_bps, 0);
        assert_eq!(empty.durable_count, 0);
        assert_eq!(empty.total_edition_lps, 0);
        assert!(!empty.edition_ratified);
        assert_eq!(empty.high_water_level, 1);

        let zero_progress = compute_level_progress(std::iter::empty(), 697, true, 1);
        assert_eq!(zero_progress.level, 1);
        assert_eq!(zero_progress.level_progress_bps, 0);
        assert_eq!(zero_progress.durable_count, 0);
        assert_eq!(zero_progress.total_edition_lps, 697);
        assert!(zero_progress.edition_ratified);
        assert_eq!(zero_progress.high_water_level, 1);
    }

    #[test]
    fn per_lp_weights_and_placement_max_invariant() {
        let unseen = LevelLpInput::default();
        assert!((lp_progress_weight(&unseen) - 0.00).abs() < 1e-12);

        let intro_only = LevelLpInput {
            introduced: true,
            ..Default::default()
        };
        assert!((lp_progress_weight(&intro_only) - 0.15).abs() < 1e-12);

        let failed_only = LevelLpInput {
            organic_review_count: 4,
            ..Default::default()
        };
        assert!((lp_progress_weight(&failed_only) - 0.15).abs() < 1e-12);

        let one_pass_zero_s90 = LevelLpInput {
            introduced: true,
            organic_review_count: 1,
            organic_unaided_correct_count: 1,
            s90_days: 0.0,
            ..Default::default()
        };
        assert!((lp_progress_weight(&one_pass_zero_s90) - 0.25).abs() < 1e-12);

        let one_pass_half = LevelLpInput {
            introduced: true,
            organic_review_count: 1,
            organic_unaided_correct_count: 1,
            s90_days: 7.0,
            ..Default::default()
        };
        assert!((lp_progress_weight(&one_pass_half) - 0.50).abs() < 1e-12);

        let learning_capped = LevelLpInput {
            introduced: true,
            organic_review_count: 2,
            organic_unaided_correct_count: 2,
            s90_days: 100.0,
            ..Default::default()
        };
        assert!((lp_progress_weight(&learning_capped) - 0.75).abs() < 1e-12);

        // Placement grants 0.50 and never regresses when organic learning starts lower.
        let placed = placed_lp();
        assert!((lp_progress_weight(&placed) - 0.50).abs() < 1e-12);
        let placed_plus_early_organic = LevelLpInput {
            organic_review_count: 1,
            organic_unaided_correct_count: 1,
            s90_days: 3.0,
            ..placed
        };
        assert!((lp_progress_weight(&placed_plus_early_organic) - 0.50).abs() < 1e-12);

        // Once organic s90 > 7d, weight climbs smoothly above 0.50 toward 0.75.
        let placed_plus_strong_organic = LevelLpInput {
            organic_review_count: 2,
            organic_unaided_correct_count: 2,
            s90_days: 10.5,
            ..placed
        };
        assert!((lp_progress_weight(&placed_plus_strong_organic) - 0.625).abs() < 1e-12);

        assert!((lp_progress_weight(&rusty_lp()) - 0.85).abs() < 1e-12);
        assert!((lp_progress_weight(&durable_lp()) - 1.00).abs() < 1e-12);
    }

    #[test]
    fn non_farmable_single_lp_repetition_cannot_exceed_weight_one() {
        let farmed = LevelLpInput {
            mastery_status: MasteryStatus::Durable,
            ever_achieved_durable: true,
            introduced: true,
            organic_review_count: 10_000,
            organic_unaided_correct_count: 10_000,
            s90_days: 9_999.0,
            placed_active: true,
        };
        let p = compute_level_progress([&farmed], 697, true, 1);
        assert_eq!(p.level, 2);
        assert_eq!(p.durable_count, 1);
    }

    #[test]
    fn placed_and_rusty_never_reach_level_100_without_full_durable_mastery() {
        let all_placed = vec![placed_lp(); 697];
        let p_placed = compute_level_progress(all_placed.iter(), 697, true, 1);
        assert_eq!(p_placed.durable_count, 0);
        assert_eq!(p_placed.level, 80);
        assert!(p_placed.level < 100);

        let all_rusty = vec![rusty_lp(); 697];
        let p_rusty = compute_level_progress(all_rusty.iter(), 697, true, 1);
        assert_eq!(p_rusty.durable_count, 0);
        assert_eq!(p_rusty.level, 94);
        assert!(p_rusty.level < 100);

        // Even 696 durable + 1 rusty remains strictly below Level 100 until all 697 are durable.
        let mut almost = vec![durable_lp(); 696];
        almost.push(rusty_lp());
        let p_almost = compute_level_progress(almost.iter(), 697, true, 1);
        assert_eq!(p_almost.durable_count, 696);
        assert_eq!(p_almost.level, 98);
        assert!(p_almost.level < 100);
        assert!(p_almost.level_progress_bps < 10_000);

        // If high-water mark was 99, raw_level < 99 reports 0 bps until Level 100.
        let p_hw99 = compute_level_progress(almost.iter(), 697, true, 99);
        assert_eq!(p_hw99.level, 99);
        assert_eq!(p_hw99.level_progress_bps, 0);

        let all_durable = vec![durable_lp(); 697];
        let p_100 = compute_level_progress(all_durable.iter(), 697, true, 1);
        assert_eq!(p_100.durable_count, 697);
        assert_eq!(p_100.level, 100);
        assert_eq!(p_100.level_progress_bps, 10_000);
    }

    #[test]
    fn high_water_mark_prevents_demotion_on_rusty_or_corpus_growth() {
        let durables = vec![durable_lp(); 100];
        let peak = compute_level_progress(durables.iter(), 697, true, 1);
        assert_eq!(peak.level, 48);
        assert_eq!(peak.high_water_level, 48);

        // 50 items turn rusty -> raw_level drops below 48, displayed level holds at 48 with 0 bps.
        let mut lapsed = vec![durable_lp(); 50];
        lapsed.extend(vec![rusty_lp(); 50]);
        let after_lapse = compute_level_breakdown(lapsed.iter(), 697, true, peak.high_water_level);
        assert!(after_lapse.raw_level < peak.level);
        assert_eq!(after_lapse.progress.level, 48);
        assert_eq!(after_lapse.progress.high_water_level, 48);
        assert_eq!(after_lapse.progress.level_progress_bps, 0);
        assert_eq!(after_lapse.ever_durable_count, 100);
        assert_eq!(after_lapse.progress.durable_count, 50);

        // New batch expands N from 697 -> 850: level stays 48.
        let expanded = compute_level_breakdown(durables.iter(), 850, false, peak.high_water_level);
        assert!(expanded.raw_level < 48);
        assert_eq!(expanded.progress.level, 48);
        assert_eq!(expanded.progress.level_progress_bps, 0);
    }

    #[test]
    fn logarithmic_curve_is_monotonic_and_calibrated_for_697_lps() {
        let mut prev_level = 1u32;
        let mut prev_bps = 0u32;
        for durable in 0..=697 {
            let items = vec![durable_lp(); durable];
            let p = compute_level_progress(items.iter(), 697, true, 1);
            assert!(p.level >= 1 && p.level <= 100);
            assert!(p.level_progress_bps <= 10_000);
            if p.level < 100 {
                assert!(p.level_progress_bps < 10_000);
            }
            assert!(
                (p.level, p.level_progress_bps) >= (prev_level, prev_bps),
                "non-monotonic at durable={durable}: ({}, {}) < ({prev_level}, {prev_bps})",
                p.level,
                p.level_progress_bps
            );
            prev_level = p.level;
            prev_bps = p.level_progress_bps;
        }

        let intro_1 = [LevelLpInput {
            introduced: true,
            ..Default::default()
        }];
        let p_intro_1 = compute_level_progress(intro_1.iter(), 697, true, 1);
        assert_eq!((p_intro_1.level, p_intro_1.level_progress_bps), (1, 1837));

        let prog_at_durable = |n: usize| {
            let items = vec![durable_lp(); n];
            let p = compute_level_progress(items.iter(), 697, true, 1);
            (p.level, p.level_progress_bps)
        };
        let p_597 = compute_level_progress(vec![placed_lp(); 597].iter(), 697, true, 1);
        let p_697 = compute_level_progress(vec![placed_lp(); 697].iter(), 697, true, 1);
        let actual = [
            prog_at_durable(1),
            prog_at_durable(5),
            prog_at_durable(25),
            prog_at_durable(100),
            (p_597.level, p_597.level_progress_bps),
            (p_697.level, p_697.level_progress_bps),
            prog_at_durable(697),
        ];
        assert_eq!(
            actual,
            [
                (2, 2026),
                (6, 5625),
                (21, 8461),
                (48, 6158),
                (76, 24),
                (80, 1248),
                (100, 10_000),
            ]
        );
    }

    fn expected_xp_threshold_for_next(level: u32) -> u32 {
        let f_next = (31.0_f64.powf(f64::from(level) / 98.0) - 1.0) / LEVEL_CURVE_K;
        (f_next * f64::from(XP_MAX))
            .round()
            .clamp(0.0, f64::from(XP_MAX - 1)) as u32
    }

    #[test]
    fn xp_and_xp_to_next_level_cover_zero_curves_boundaries_lapse_and_max() {
        // 1. total_edition_lps == 0 -> xp = 0, xp_to_next_level = 0 (even at high-water 100).
        let empty = compute_level_progress(std::iter::empty(), 0, false, 1);
        assert_eq!(empty.xp, 0);
        assert_eq!(empty.xp_to_next_level, 0);
        let empty_hw100 = compute_level_progress(std::iter::empty(), 0, false, 100);
        assert_eq!(empty_hw100.xp, 0);
        assert_eq!(empty_hw100.xp_to_next_level, 0);

        // 2. Lv 1 at 0 progress -> xp = 0, xp_to_next_level = threshold for Lv 2.
        let lv1_zero = compute_level_progress(std::iter::empty(), 697, true, 1);
        assert_eq!(lv1_zero.level, 1);
        assert_eq!(lv1_zero.xp, 0);
        let lv1_next = expected_xp_threshold_for_next(1);
        assert_eq!(lv1_zero.xp_to_next_level, lv1_next);
        assert!(lv1_next > 0);

        // Lv 1 with 1 introduced LP (weight 0.15 / 697).
        let intro_1 = [LevelLpInput {
            introduced: true,
            ..Default::default()
        }];
        let lv1_intro = compute_level_progress(intro_1.iter(), 697, true, 1);
        let expected_intro_xp = ((0.15 / 697.0) * f64::from(XP_MAX)).round() as u32;
        assert_eq!(lv1_intro.level, 1);
        assert_eq!(lv1_intro.xp, expected_intro_xp);
        assert_eq!(lv1_intro.xp_to_next_level, lv1_next - expected_intro_xp);

        // 3. Mid-level (100 durable / 697 -> Lv 48).
        let durables = vec![durable_lp(); 100];
        let peak = compute_level_progress(durables.iter(), 697, true, 1);
        assert_eq!(peak.level, 48);
        let expected_peak_xp = ((100.0 / 697.0) * f64::from(XP_MAX)).round() as u32;
        let lv48_next = expected_xp_threshold_for_next(48);
        assert_eq!(peak.xp, expected_peak_xp);
        assert_eq!(peak.xp_to_next_level, lv48_next - expected_peak_xp);

        // 4. raw_level < level after lapse: level stays 48, xp ticks down, xp_to_next_level increases.
        let mut lapsed = vec![durable_lp(); 50];
        lapsed.extend(vec![rusty_lp(); 50]);
        let after_lapse =
            compute_level_breakdown(lapsed.iter(), 697, true, peak.high_water_level);
        assert!(after_lapse.raw_level < peak.level);
        assert_eq!(after_lapse.progress.level, 48);
        let expected_lapsed_xp = (((50.0 + 50.0 * 0.85) / 697.0) * f64::from(XP_MAX)).round() as u32;
        assert_eq!(after_lapse.progress.xp, expected_lapsed_xp);
        assert!(after_lapse.progress.xp < peak.xp);
        assert_eq!(
            after_lapse.progress.xp_to_next_level,
            lv48_next - expected_lapsed_xp
        );
        assert!(after_lapse.progress.xp_to_next_level > peak.xp_to_next_level);

        // 5. raw_level < level after pack expansion (697 -> 850): xp ticks down proportionally.
        let expanded = compute_level_breakdown(durables.iter(), 850, false, peak.high_water_level);
        assert!(expanded.raw_level < 48);
        assert_eq!(expanded.progress.level, 48);
        let expected_expanded_xp = ((100.0 / 850.0) * f64::from(XP_MAX)).round() as u32;
        assert_eq!(expanded.progress.xp, expected_expanded_xp);
        assert!(expanded.progress.xp < peak.xp);
        assert_eq!(
            expanded.progress.xp_to_next_level,
            lv48_next - expected_expanded_xp
        );

        // 6. Boundary rounding >= 1: even when f rounds xp up to xp_next while raw_level == level,
        // xp_to_next_level must stay >= 1.
        // With N = 10_000_000, f_next(1) * N ≈ 11_887.28; 11_887 durable LPs gives raw < 1.0
        // and xp = (11_887 / 10_000_000 * 5_000_000).round() = 5_944 == xp_next(1).
        let d_lp = durable_lp();
        let big_n = 10_000_000_u32;
        let boundary = compute_level_progress(std::iter::repeat_n(&d_lp, 11_887), big_n, true, 1);
        assert_eq!(boundary.level, 1);
        assert_eq!(boundary.xp, lv1_next);
        assert_eq!(boundary.xp_to_next_level, 1);

        // 7. Lv 99 with durable < N: strictly < XP_MAX and xp_to_next_level >= 1.
        let mut almost_697 = vec![durable_lp(); 696];
        almost_697.push(rusty_lp());
        let lv99 = compute_level_progress(almost_697.iter(), 697, true, 99);
        assert_eq!(lv99.level, 99);
        assert!(lv99.xp < XP_MAX);
        assert_eq!(lv99.xp_to_next_level, XP_MAX - lv99.xp);
        assert!(lv99.xp_to_next_level >= 1);

        // Even at huge N where 9_999_999 / 10_000_000 * 5_000_000 would round to 5_000_000,
        // xp clamps to 4_999_999 and xp_to_next_level stays 1.
        let huge_lv99 = compute_level_progress(
            std::iter::repeat_n(&d_lp, (big_n - 1) as usize),
            big_n,
            true,
            99,
        );
        assert_eq!(huge_lv99.level, 99);
        assert_eq!(huge_lv99.xp, XP_MAX - 1);
        assert_eq!(huge_lv99.xp_to_next_level, 1);

        // 8. Lv 100 (durable == N): xp = 5_000_000, xp_to_next_level = 0.
        let all_durable = vec![durable_lp(); 697];
        let lv100 = compute_level_progress(all_durable.iter(), 697, true, 1);
        assert_eq!(lv100.level, 100);
        assert_eq!(lv100.xp, XP_MAX);
        assert_eq!(lv100.xp_to_next_level, 0);
    }
}
