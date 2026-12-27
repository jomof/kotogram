//! Offline chronological replay evaluation, predictive calibration metrics, and
//! hierarchical Empirical Bayes cold-start personalization (`docs/spec/srs-scheduler.md`
//! §2.1–§2.3, `R8-SRS-11..13`).
//!
//! # Guarantees
//! - **No random splits:** [`TimeSeriesSplit`] supports only expanding-window
//!   chronological folds ordered by `(timestamp_sec, event_seq)` over compact
//!   [`fsrs::CardPrefixes`].
//! - **Zero future leakage:** [`ChronologicalFold::train_card_prefixes`] truncates
//!   each card's `reviews` slice to its maximum training prefix length so future
//!   reviews cannot be read even by direct inspection of `train.cards`.
//! - **Deterministic metrics:** All bin aggregations and stratifications use
//!   `BTreeMap` with explicit tie-breaking. `RMSE(bins)` and cubic recency weights
//!   match `fsrs = "=7.0.0"` (`0.25 + 0.75 * (i / (n - 1))^3`).
//! - **Strictly safe Rust:** Because `kg-schedule` targets Rust 2024 with
//!   strict safety enforced at the crate root, `FSRS_NO_OUTLIER` is checked via
//!   `std::env::var_os` in offline training rather than mutated in-process.

use std::collections::{BTreeMap, BTreeSet};

use fsrs::{
    CardPrefix, CardPrefixes, CardReviews, ComputeParametersInput, ComputeParametersVersion,
    DEFAULT_PARAMETERS, FSRS, FSRS6_DEFAULT_PARAMETERS, FSRSItem, FSRSReview, ModelVersion,
    TrainingConfig, compute_parameters_from_card_prefixes,
};
use kg_contracts::{FixtureKind, JlptBand, LpId, LpKind};
use serde::{Deserialize, Serialize};

use crate::{
    ArmId, CONTROL_EXPANDING_INTERVALS_DAYS, ClockTick, ControlExpanding, ExpandingState, Fsrs6,
    Fsrs7, Rating, ScheduleError, Scheduler, SchedulerState,
};

/// Default number of chronological expanding-window folds (`srs-scheduler.md` §2.2).
pub const DEFAULT_TIME_SERIES_FOLDS: usize = 5;

/// Default clipping floor/ceiling for binary log loss (`srs-scheduler.md` §2.2).
pub const LOG_LOSS_EPS: f64 = 1e-4;

/// Default number of quantile bins for Expected Calibration Error (`ECE`).
pub const DEFAULT_ECE_BINS: usize = 10;

/// Number of log-spaced bins used by `fsrs`'s `measure_a_by_b` universal metric.
const UNIVERSAL_METRIC_BINS: i32 = 20;

/// Starter prior recall probability for first reviews (`len == 1`) where no prior
/// FSRS `MemoryState` exists (`srs-scheduler.md` §5.1, `[prov]`).
pub const DEFAULT_FIRST_REVIEW_PRIOR_P: f64 = 0.70;

/// Elapsed-time regime stratum (`srs-scheduler.md` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaTRegime {
    SameDay,
    Interday,
}

impl DeltaTRegime {
    pub fn from_delta_t_days(delta_t_days: f32) -> Self {
        if delta_t_days < 1.0 {
            Self::SameDay
        } else {
            Self::Interday
        }
    }
}

/// Review stage stratum (`srs-scheduler.md` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewStage {
    FirstReview,
    PostLapse,
    SubsequentClean,
}

/// One unaided review observation for offline chronological evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewObservation {
    pub event_seq: u64,
    pub learner_id: String,
    pub lp_id: LpId,
    pub lp_kind: LpKind,
    pub band: JlptBand,
    pub is_rare_tail: bool,
    pub tick: ClockTick,
    pub rating: Rating,
}

/// Metadata aligned 1:1 with [`ChronologicalDataset::prefixes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixMetadata {
    pub event_seq: u64,
    pub tick: ClockTick,
    pub learner_id: String,
    pub lp_id: String,
    pub lp_kind: LpKind,
    pub band: JlptBand,
    pub is_rare_tail: bool,
    pub delta_t_days: f32,
    pub regime: DeltaTRegime,
    pub stage: ReviewStage,
    pub rating: Rating,
    pub recalled: bool,
    pub r_matrix_bin: (u32, u32, u32),
    /// Box state of [`ControlExpanding`] strictly prior to this review (`None` on first).
    pub control_state_before: Option<ExpandingState>,
}

/// Compact `O(N)` chronologically ordered dataset backed by [`fsrs::CardPrefixes`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChronologicalDataset {
    pub cards: Vec<CardReviews>,
    pub prefixes: Vec<CardPrefix>,
    pub metadata: Vec<PrefixMetadata>,
    pub card_keys: Vec<(String, String)>,
}

impl ChronologicalDataset {
    /// Build a strictly sorted dataset ordered by `(tick, event_seq)`.
    ///
    /// Rejects duplicate `event_seq` values.
    pub fn from_observations(observations: &[ReviewObservation]) -> Result<Self, ScheduleError> {
        let mut ordered: Vec<&ReviewObservation> = observations.iter().collect();
        ordered.sort_by(|a, b| {
            a.tick
                .cmp(&b.tick)
                .then_with(|| a.event_seq.cmp(&b.event_seq))
        });
        Self::build_from_ordered(&ordered)
    }

    /// Build a dataset only if `observations` is already strictly sorted ascending
    /// by `(tick, event_seq)` — rejects shuffled or out-of-order streams.
    pub fn from_observations_strict_sorted(
        observations: &[ReviewObservation],
    ) -> Result<Self, ScheduleError> {
        for pair in observations.windows(2) {
            let k0 = (pair[0].tick, pair[0].event_seq);
            let k1 = (pair[1].tick, pair[1].event_seq);
            if k1 <= k0 {
                return Err(ScheduleError::InvalidConfig {
                    reason: format!(
                        "observations must be strictly chronological by (tick, event_seq); \
                         saw ({}, {}) after ({}, {})",
                        k1.0.as_secs(),
                        k1.1,
                        k0.0.as_secs(),
                        k0.1
                    ),
                });
            }
        }
        let refs: Vec<&ReviewObservation> = observations.iter().collect();
        Self::build_from_ordered(&refs)
    }

    fn build_from_ordered(ordered: &[&ReviewObservation]) -> Result<Self, ScheduleError> {
        let mut seen_seqs = BTreeSet::new();
        for obs in ordered {
            if !seen_seqs.insert(obs.event_seq) {
                return Err(ScheduleError::InvalidConfig {
                    reason: format!(
                        "duplicate event_seq {} in review observations",
                        obs.event_seq
                    ),
                });
            }
        }

        // Assign deterministic unique card indices & i64 card_ids in BTreeMap order.
        let mut unique_keys: BTreeSet<(String, String)> = BTreeSet::new();
        for obs in ordered {
            unique_keys.insert((obs.learner_id.clone(), obs.lp_id.as_str().to_owned()));
        }
        let card_keys: Vec<(String, String)> = unique_keys.into_iter().collect();
        let key_to_idx: BTreeMap<(String, String), usize> = card_keys
            .iter()
            .enumerate()
            .map(|(idx, k)| (k.clone(), idx))
            .collect();

        struct CardTracker {
            reviews: Vec<FSRSReview>,
            last_tick: Option<ClockTick>,
            long_term_cnt: usize,
            prior_lapses: usize,
            had_any_lapse: bool,
            control_state: Option<ExpandingState>,
        }

        let mut trackers: Vec<CardTracker> = (0..card_keys.len())
            .map(|_| CardTracker {
                reviews: Vec::new(),
                last_tick: None,
                long_term_cnt: 0,
                prior_lapses: 0,
                had_any_lapse: false,
                control_state: None,
            })
            .collect();

        let ctrl = ControlExpanding::new();
        let mut prefixes = Vec::with_capacity(ordered.len());
        let mut metadata = Vec::with_capacity(ordered.len());

        for obs in ordered {
            let key = (obs.learner_id.clone(), obs.lp_id.as_str().to_owned());
            let card_index = key_to_idx[&key];
            let tracker = &mut trackers[card_index];

            let is_first = tracker.reviews.is_empty();
            let delta_t_days = match tracker.last_tick {
                Some(prev) => obs.tick.elapsed_days_since(prev),
                None => 0.0,
            };
            let rating_u32 = obs.rating.as_u32();
            tracker.reviews.push(FSRSReview {
                rating: rating_u32,
                delta_t: delta_t_days,
            });
            tracker.last_tick = Some(obs.tick);

            let with_current_long_term = tracker.long_term_cnt + usize::from(delta_t_days >= 1.0);
            let bin = r_matrix_bin(delta_t_days, with_current_long_term, tracker.prior_lapses);
            let stage = if is_first {
                ReviewStage::FirstReview
            } else if tracker.had_any_lapse {
                ReviewStage::PostLapse
            } else {
                ReviewStage::SubsequentClean
            };
            let control_state_before = tracker.control_state;
            let prev_sched_state = control_state_before.map(SchedulerState::ControlExpanding);
            let ctrl_out = ctrl.schedule(
                prev_sched_state.as_ref(),
                obs.rating,
                delta_t_days,
                obs.tick,
            )?;
            tracker.control_state = Some(ctrl_out.state.as_expanding()?);

            tracker.long_term_cnt = with_current_long_term;
            if rating_u32 == 1 {
                tracker.had_any_lapse = true;
                if delta_t_days >= 1.0 {
                    tracker.prior_lapses += 1;
                }
            }

            prefixes.push(CardPrefix {
                card_index: card_index as u32,
                len: tracker.reviews.len() as u32,
            });
            metadata.push(PrefixMetadata {
                event_seq: obs.event_seq,
                tick: obs.tick,
                learner_id: obs.learner_id.clone(),
                lp_id: obs.lp_id.as_str().to_owned(),
                lp_kind: obs.lp_kind,
                band: obs.band,
                is_rare_tail: obs.is_rare_tail,
                delta_t_days,
                regime: DeltaTRegime::from_delta_t_days(delta_t_days),
                stage,
                rating: obs.rating,
                recalled: obs.rating != Rating::Again,
                r_matrix_bin: bin,
                control_state_before,
            });
        }

        let cards = trackers
            .into_iter()
            .enumerate()
            .map(|(idx, t)| CardReviews {
                card_id: idx as i64 + 1,
                reviews: t.reviews,
            })
            .collect();

        Ok(Self {
            cards,
            prefixes,
            metadata,
            card_keys,
        })
    }

    pub fn len(&self) -> usize {
        self.prefixes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prefixes.is_empty()
    }

    /// Count interday (`delta_t >= 1.0 d`) probes across the entire dataset.
    pub fn interday_probe_count(&self) -> usize {
        self.metadata
            .iter()
            .filter(|m| m.regime == DeltaTRegime::Interday)
            .count()
    }

    /// Build a self-contained [`CardPrefixes`] containing only the selected prefix
    /// indices, truncating each card's `reviews` to the largest `len` present in
    /// `indices` so no later review can leak through `cards`.
    pub fn truncated_card_prefixes(&self, indices: &[usize]) -> CardPrefixes {
        let mut max_len_by_card: BTreeMap<u32, u32> = BTreeMap::new();
        for &idx in indices {
            let p = self.prefixes[idx];
            max_len_by_card
                .entry(p.card_index)
                .and_modify(|m| *m = (*m).max(p.len))
                .or_insert(p.len);
        }

        let mut old_to_new: BTreeMap<u32, u32> = BTreeMap::new();
        let mut cards = Vec::with_capacity(max_len_by_card.len());
        for (old_idx, max_len) in max_len_by_card {
            let new_idx = cards.len() as u32;
            old_to_new.insert(old_idx, new_idx);
            let src = &self.cards[old_idx as usize];
            cards.push(CardReviews {
                card_id: src.card_id,
                reviews: src.reviews[..max_len as usize].to_vec(),
            });
        }

        let prefixes = indices
            .iter()
            .map(|&idx| {
                let p = self.prefixes[idx];
                CardPrefix {
                    card_index: old_to_new[&p.card_index],
                    len: p.len,
                }
            })
            .collect();

        CardPrefixes { cards, prefixes }
    }

    /// Expand a subset of subsequent-review (`len >= 2`) indices into `Vec<FSRSItem>`
    /// (for calls into `FSRS::universal_metrics`).
    pub fn to_fsrs_items_subsequent(&self, indices: &[usize]) -> Vec<FSRSItem> {
        indices
            .iter()
            .filter_map(|&idx| {
                let p = self.prefixes[idx];
                if p.len < 2 {
                    return None;
                }
                Some(FSRSItem {
                    reviews: self.cards[p.card_index as usize].reviews[..p.len as usize].to_vec(),
                })
            })
            .collect()
    }
}

/// One expanding-window chronological train/test fold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChronologicalFold {
    pub fold_index: usize,
    pub train_indices: Vec<usize>,
    pub test_indices: Vec<usize>,
    pub train_max_tick: ClockTick,
    pub train_max_seq: u64,
    pub test_min_tick: ClockTick,
    pub test_min_seq: u64,
    /// `true` when `train_max_tick < test_min_tick` (strict timestamp separation,
    /// not merely `event_seq` tie-break separation).
    pub strict_timestamp_gap: bool,
}

impl ChronologicalFold {
    /// Extract leakage-proof truncated [`CardPrefixes`] for this fold's training set.
    pub fn train_card_prefixes(&self, dataset: &ChronologicalDataset) -> CardPrefixes {
        dataset.truncated_card_prefixes(&self.train_indices)
    }

    /// Extract [`CardPrefixes`] for this fold's subsequent (`len >= 2`) test prefixes.
    ///
    /// Note: each `CardPrefix { card_index, len }` retains only the card's strictly
    /// prior `len - 1` reviews plus the target review at `len - 1`, never reviews
    /// beyond `len`.
    pub fn test_subsequent_card_prefixes(&self, dataset: &ChronologicalDataset) -> CardPrefixes {
        let subsequent: Vec<usize> = self
            .test_indices
            .iter()
            .copied()
            .filter(|&idx| dataset.prefixes[idx].len >= 2)
            .collect();
        dataset.truncated_card_prefixes(&subsequent)
    }

    /// Verify strictly zero future leakage between `train_indices` and `test_indices`.
    pub fn verify_no_leakage(&self, dataset: &ChronologicalDataset) -> Result<(), ScheduleError> {
        if self.train_indices.is_empty() || self.test_indices.is_empty() {
            return Err(ScheduleError::InsufficientData {
                reason: "chronological fold must have non-empty train and test splits".to_string(),
            });
        }
        let max_train = self
            .train_indices
            .iter()
            .map(|&i| (dataset.metadata[i].tick, dataset.metadata[i].event_seq))
            .max()
            .unwrap();
        let min_test = self
            .test_indices
            .iter()
            .map(|&i| (dataset.metadata[i].tick, dataset.metadata[i].event_seq))
            .min()
            .unwrap();
        if max_train >= min_test {
            return Err(ScheduleError::InvalidConfig {
                reason: format!(
                    "future leakage detected in fold {}: train max ({}, {}) >= test min ({}, {})",
                    self.fold_index,
                    max_train.0.as_secs(),
                    max_train.1,
                    min_test.0.as_secs(),
                    min_test.1
                ),
            });
        }
        Ok(())
    }
}

/// Chronological expanding-window splitter over [`ChronologicalDataset`] (`CardPrefixes`).
///
/// Intentionally exposes **no** random split or shuffle API (`srs-scheduler.md` §2.2).
pub struct TimeSeriesSplit;

impl TimeSeriesSplit {
    /// Split `dataset` into `n_splits` expanding-window folds following `fsrs`'s
    /// segment layout (`segment_size = total / (n_splits + 1)`):
    /// - Fold 0: train `[0]`, test `[1]`
    /// - Fold 1: train `[0, 1]`, test `[2]`
    /// - ...
    /// - Fold `k-1`: train `[0..k]`, test `[k..end]`
    pub fn split(
        dataset: &ChronologicalDataset,
        n_splits: usize,
    ) -> Result<Vec<ChronologicalFold>, ScheduleError> {
        let all_indices: Vec<usize> = (0..dataset.len()).collect();
        Self::split_indices(dataset, &all_indices, n_splits)
    }

    /// Split each learner's chronological stream independently into `n_splits`
    /// expanding-window folds (ordered deterministically by `learner_id`).
    pub fn split_by_learner(
        dataset: &ChronologicalDataset,
        n_splits: usize,
    ) -> Result<BTreeMap<String, Vec<ChronologicalFold>>, ScheduleError> {
        let mut by_learner: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, meta) in dataset.metadata.iter().enumerate() {
            by_learner
                .entry(meta.learner_id.clone())
                .or_default()
                .push(idx);
        }
        let mut out = BTreeMap::new();
        for (learner_id, indices) in by_learner {
            let folds = Self::split_indices(dataset, &indices, n_splits)?;
            out.insert(learner_id, folds);
        }
        Ok(out)
    }

    fn split_indices(
        dataset: &ChronologicalDataset,
        indices: &[usize],
        n_splits: usize,
    ) -> Result<Vec<ChronologicalFold>, ScheduleError> {
        if n_splits == 0 {
            return Err(ScheduleError::InvalidConfig {
                reason: "n_splits must be >= 1".to_string(),
            });
        }
        let total = indices.len();
        let segment_size = total / (n_splits + 1);
        if segment_size == 0 {
            return Err(ScheduleError::InsufficientData {
                reason: format!(
                    "need at least {} observations for {n_splits} chronological folds, got {total}",
                    n_splits + 1
                ),
            });
        }

        let mut folds = Vec::with_capacity(n_splits);
        for fold_index in 0..n_splits {
            let test_start = (fold_index + 1) * segment_size;
            let test_end = if fold_index == n_splits - 1 {
                total
            } else {
                (fold_index + 2) * segment_size
            };
            let train_indices = indices[..test_start].to_vec();
            let test_indices = indices[test_start..test_end].to_vec();
            let last_train = &dataset.metadata[*train_indices.last().unwrap()];
            let first_test = &dataset.metadata[*test_indices.first().unwrap()];
            let fold = ChronologicalFold {
                fold_index,
                train_indices,
                test_indices,
                train_max_tick: last_train.tick,
                train_max_seq: last_train.event_seq,
                test_min_tick: first_test.tick,
                test_min_seq: first_test.event_seq,
                strict_timestamp_gap: last_train.tick < first_test.tick,
            };
            fold.verify_no_leakage(dataset)?;
            folds.push(fold);
        }
        Ok(folds)
    }
}

/// Deterministic `r_matrix_bin` matching `fsrs-7.0.0/src/dataset.rs:203`.
pub fn r_matrix_bin(delta_t: f32, long_term: usize, lapses: usize) -> (u32, u32, u32) {
    let dt = f64::from(delta_t);
    let delta_t_bin = (2.48 * 3.62_f64.powf(dt.log(3.62).floor()) * 100.0).round() as u32;
    let length = long_term as f64 + 1.0;
    let length_bin = (1.99 * 1.89_f64.powf(length.log(1.89).floor())).round() as u32;
    if lapses == 0 {
        return (delta_t_bin, length_bin, 0);
    }
    let lapse_bin = (1.65 * 1.73_f64.powf((lapses as f64).log(1.73).floor())).round() as u32;
    (delta_t_bin, length_bin, lapse_bin)
}

/// Cubic recency weight matching `fsrs-7.0.0/src/dataset.rs:484`.
pub fn recency_weight(index: usize, count: usize) -> f64 {
    let length = (count as f64 - 1.0).max(1.0);
    0.25 + 0.75 * (index as f64 / length).powi(3)
}

/// Predictive calibration metrics over a set of probability predictions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub count: usize,
    pub log_loss: f64,
    pub brier: f64,
    pub ece_10_quantile: f64,
    pub rmse_bins: f64,
    pub mean_predicted: f64,
    pub mean_actual: f64,
}

/// Unweighted and cubic-recency-weighted metrics (`srs-scheduler.md` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualCalibrationMetrics {
    pub unweighted: CalibrationMetrics,
    pub recency_weighted: CalibrationMetrics,
}

/// Full stratified calibration report (`srs-scheduler.md` §2.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StratifiedCalibration {
    pub overall: DualCalibrationMetrics,
    pub by_learner: BTreeMap<String, DualCalibrationMetrics>,
    pub by_lp_kind: BTreeMap<LpKind, DualCalibrationMetrics>,
    pub by_band: BTreeMap<JlptBand, DualCalibrationMetrics>,
    pub by_rare_tail: BTreeMap<bool, DualCalibrationMetrics>,
    pub by_delta_t_regime: BTreeMap<DeltaTRegime, DualCalibrationMetrics>,
    pub by_review_stage: BTreeMap<ReviewStage, DualCalibrationMetrics>,
}

/// Single scored observation input to calibration calculators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredPrediction {
    pub predicted: f64,
    pub actual: f64,
    pub r_matrix_bin: (u32, u32, u32),
    pub weight: f64,
}

/// Compute weighted calibration metrics deterministically.
pub fn compute_calibration_metrics(
    rows: &[ScoredPrediction],
) -> Result<CalibrationMetrics, ScheduleError> {
    if rows.is_empty() {
        return Err(ScheduleError::InsufficientData {
            reason: "cannot compute calibration metrics on empty predictions".to_string(),
        });
    }

    #[derive(Default)]
    struct BinAccum {
        pred_sum: f64,
        actual_sum: f64,
        count: f64,
        weight_sum: f64,
    }

    let mut weight_sum = 0.0_f64;
    let mut loss_sum = 0.0_f64;
    let mut brier_sum = 0.0_f64;
    let mut pred_weighted_sum = 0.0_f64;
    let mut actual_weighted_sum = 0.0_f64;
    let mut r_matrix: BTreeMap<(u32, u32, u32), BinAccum> = BTreeMap::new();

    for row in rows {
        if !row.predicted.is_finite() || !row.actual.is_finite() || !row.weight.is_finite() {
            return Err(ScheduleError::InvalidConfig {
                reason: "calibration inputs must be finite".to_string(),
            });
        }
        let w = row.weight.max(0.0);
        let p_raw = row.predicted.clamp(0.0, 1.0);
        let p = p_raw.clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS);
        let y = row.actual.clamp(0.0, 1.0);

        weight_sum += w;
        loss_sum += -(y * p.ln() + (1.0 - y) * (1.0 - p).ln()) * w;
        brier_sum += (p_raw - y).powi(2) * w;
        pred_weighted_sum += p_raw * w;
        actual_weighted_sum += y * w;

        let entry = r_matrix.entry(row.r_matrix_bin).or_default();
        entry.pred_sum += p_raw;
        entry.actual_sum += y;
        entry.count += 1.0;
        entry.weight_sum += w;
    }

    if weight_sum <= 0.0 {
        return Err(ScheduleError::InvalidConfig {
            reason: "total calibration weight must be > 0".to_string(),
        });
    }

    let rmse_bins = (r_matrix
        .values()
        .map(|b| {
            let pred_mean = b.pred_sum / b.count;
            let actual_mean = b.actual_sum / b.count;
            (pred_mean - actual_mean).powi(2) * b.weight_sum
        })
        .sum::<f64>()
        / weight_sum)
        .sqrt();

    let ece_10_quantile = compute_quantile_ece(rows, DEFAULT_ECE_BINS, weight_sum);

    Ok(CalibrationMetrics {
        count: rows.len(),
        log_loss: loss_sum / weight_sum,
        brier: brier_sum / weight_sum,
        ece_10_quantile,
        rmse_bins,
        mean_predicted: pred_weighted_sum / weight_sum,
        mean_actual: actual_weighted_sum / weight_sum,
    })
}

fn compute_quantile_ece(rows: &[ScoredPrediction], n_bins: usize, total_weight: f64) -> f64 {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| {
        rows[a]
            .predicted
            .total_cmp(&rows[b].predicted)
            .then_with(|| a.cmp(&b))
    });
    let bins = n_bins.min(rows.len()).max(1);
    let n = rows.len();
    let mut ece = 0.0_f64;
    for b in 0..bins {
        let start = b * n / bins;
        let end = (b + 1) * n / bins;
        if start >= end {
            continue;
        }
        let mut bw = 0.0_f64;
        let mut bp = 0.0_f64;
        let mut by = 0.0_f64;
        for &idx in &order[start..end] {
            let w = rows[idx].weight.max(0.0);
            bw += w;
            bp += rows[idx].predicted.clamp(0.0, 1.0) * w;
            by += rows[idx].actual.clamp(0.0, 1.0) * w;
        }
        if bw > 0.0 {
            ece += (bw / total_weight) * ((bp / bw) - (by / bw)).abs();
        }
    }
    ece
}

/// Compute both unweighted and cubic-recency-weighted metrics in supplied order.
pub fn compute_dual_metrics(
    predictions: &[f64],
    metadata: &[&PrefixMetadata],
) -> Result<DualCalibrationMetrics, ScheduleError> {
    if predictions.len() != metadata.len() {
        return Err(ScheduleError::InvalidConfig {
            reason: "predictions and metadata lengths must match".to_string(),
        });
    }
    let n = predictions.len();
    let unweighted_rows: Vec<ScoredPrediction> = predictions
        .iter()
        .zip(metadata.iter())
        .map(|(&p, m)| ScoredPrediction {
            predicted: p,
            actual: if m.recalled { 1.0 } else { 0.0 },
            r_matrix_bin: m.r_matrix_bin,
            weight: 1.0,
        })
        .collect();
    let weighted_rows: Vec<ScoredPrediction> = unweighted_rows
        .iter()
        .enumerate()
        .map(|(idx, r)| ScoredPrediction {
            weight: recency_weight(idx, n),
            ..*r
        })
        .collect();

    Ok(DualCalibrationMetrics {
        unweighted: compute_calibration_metrics(&unweighted_rows)?,
        recency_weighted: compute_calibration_metrics(&weighted_rows)?,
    })
}

/// Compute full stratified calibration metrics (matching `srs-scheduler.md` §2.2).
pub fn compute_stratified_calibration(
    predictions: &[f64],
    metadata: &[&PrefixMetadata],
) -> Result<StratifiedCalibration, ScheduleError> {
    let overall = compute_dual_metrics(predictions, metadata)?;
    Ok(StratifiedCalibration {
        overall,
        by_learner: stratify_by(predictions, metadata, |m| m.learner_id.clone())?,
        by_lp_kind: stratify_by(predictions, metadata, |m| m.lp_kind)?,
        by_band: stratify_by(predictions, metadata, |m| m.band)?,
        by_rare_tail: stratify_by(predictions, metadata, |m| m.is_rare_tail)?,
        by_delta_t_regime: stratify_by(predictions, metadata, |m| m.regime)?,
        by_review_stage: stratify_by(predictions, metadata, |m| m.stage)?,
    })
}

fn stratify_by<'a, K, F>(
    predictions: &[f64],
    metadata: &[&'a PrefixMetadata],
    key_fn: F,
) -> Result<BTreeMap<K, DualCalibrationMetrics>, ScheduleError>
where
    K: Ord,
    F: Fn(&'a PrefixMetadata) -> K,
{
    let mut groups: BTreeMap<K, (Vec<f64>, Vec<&'a PrefixMetadata>)> = BTreeMap::new();
    for (&p, &m) in predictions.iter().zip(metadata.iter()) {
        let entry = groups.entry(key_fn(m)).or_default();
        entry.0.push(p);
        entry.1.push(m);
    }
    let mut out = BTreeMap::new();
    for (k, (ps, ms)) in groups {
        out.insert(k, compute_dual_metrics(&ps, &ms)?);
    }
    Ok(out)
}

/// Pairwise universal cross-calibration RMSE (`measure_a_by_b` from `fsrs 7.0.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UniversalMetricsPair {
    pub arm_a: ArmId,
    pub arm_b: ArmId,
    /// RMSE of `arm_a` grouped into 20 log-spaced bins of `arm_b`'s predictions.
    /// Smaller than `b_by_a` indicates `arm_a` is better calibrated relative to `arm_b`.
    pub a_by_b: f64,
    pub b_by_a: f64,
}

/// Deterministic `measure_a_by_b` matching `fsrs-7.0.0/src/inference.rs:1096`.
pub fn cross_calibration_rmse(
    pred_a: &[f64],
    pred_b: &[f64],
    labels: &[f64],
) -> Result<f64, ScheduleError> {
    if pred_a.is_empty() || pred_a.len() != pred_b.len() || pred_a.len() != labels.len() {
        return Err(ScheduleError::InsufficientData {
            reason: "cross_calibration_rmse requires non-empty slices of equal length".to_string(),
        });
    }
    let log_base = f64::from(UNIVERSAL_METRIC_BINS + 1).ln();
    let mut groups: BTreeMap<i32, (f64, f64, f64)> = BTreeMap::new();
    for ((&a, &b), &t) in pred_a.iter().zip(pred_b.iter()).zip(labels.iter()) {
        let bin = ((b * log_base).exp().floor() - 1.0)
            .clamp(0.0, f64::from(UNIVERSAL_METRIC_BINS - 1)) as i32;
        let entry = groups.entry(bin).or_insert((0.0, 0.0, 0.0));
        entry.0 += a;
        entry.1 += t;
        entry.2 += 1.0;
    }
    let mut total_sum = 0.0_f64;
    let mut total_count = 0.0_f64;
    for (p_sum, t_sum, count) in groups.values() {
        let diff = (p_sum / count) - (t_sum / count);
        total_sum += diff * diff * count;
        total_count += count;
    }
    Ok((total_sum / total_count).sqrt())
}

/// Call upstream `fsrs::FSRS::universal_metrics` directly between two FSRS parameter sets
/// on subsequent (`len >= 2`) reviews.
pub fn fsrs_upstream_universal_metrics(
    dataset: &ChronologicalDataset,
    indices: &[usize],
    params_a: &[f32],
    params_b: &[f32],
) -> Result<(f32, f32), ScheduleError> {
    let items = dataset.to_fsrs_items_subsequent(indices);
    if items.is_empty() {
        return Err(ScheduleError::InsufficientData {
            reason: "need at least one subsequent (len >= 2) review for universal_metrics"
                .to_string(),
        });
    }
    let model_a = FSRS::new(params_a).map_err(|e| ScheduleError::FsrsEngine {
        detail: format!("{e:?}"),
    })?;
    model_a
        .universal_metrics(items, params_b, |_| true)
        .map_err(|e| ScheduleError::FsrsEngine {
            detail: format!("{e:?}"),
        })
}

/// Box-level exponential decay forecast model for Arm A (`ControlExpanding`),
/// fit strictly on a fold's chronological training indices (`srs-scheduler.md` §2.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlBoxDecayModel {
    pub p_init: f64,
    pub decay_rates: [f64; CONTROL_EXPANDING_INTERVALS_DAYS.len()],
}

impl ControlBoxDecayModel {
    /// Fit per-box decay rates `R(dt) = exp(-k_b * dt)` solely from `train_indices`
    /// via deterministic bounded golden-section minimization of regularized log loss.
    pub fn fit(dataset: &ChronologicalDataset, train_indices: &[usize]) -> Self {
        let p_init = fit_first_review_prior(dataset, train_indices);
        let mut by_box: [Vec<(f64, f64)>; CONTROL_EXPANDING_INTERVALS_DAYS.len()] =
            std::array::from_fn(|_| Vec::new());

        for &idx in train_indices {
            let meta = &dataset.metadata[idx];
            if let Some(st) = meta.control_state_before {
                let b = (st.box_index as usize).min(CONTROL_EXPANDING_INTERVALS_DAYS.len() - 1);
                by_box[b].push((
                    f64::from(meta.delta_t_days.max(0.0)),
                    if meta.recalled { 1.0 } else { 0.0 },
                ));
            }
        }

        let mut decay_rates = [0.0_f64; CONTROL_EXPANDING_INTERVALS_DAYS.len()];
        for (b, samples) in by_box.iter().enumerate() {
            let ladder = f64::from(CONTROL_EXPANDING_INTERVALS_DAYS[b]);
            let prior_k = -(0.9_f64.ln()) / ladder;
            if samples.is_empty() {
                decay_rates[b] = prior_k;
                continue;
            }
            let lo = (prior_k * 0.05).max(1e-5);
            let hi = (prior_k * 20.0).min(10.0);
            decay_rates[b] = golden_section_min(lo, hi, 48, |k| {
                let mut loss = 0.05 * (k / prior_k).ln().powi(2);
                for &(dt, y) in samples {
                    let p = (-k * dt).exp().clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS);
                    loss += -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
                }
                loss
            });
        }

        Self {
            p_init,
            decay_rates,
        }
    }

    /// Predict recall probability for a review metadata record.
    pub fn predict(&self, meta: &PrefixMetadata) -> f64 {
        match meta.control_state_before {
            Some(st) => {
                let b = (st.box_index as usize).min(CONTROL_EXPANDING_INTERVALS_DAYS.len() - 1);
                let dt = f64::from(meta.delta_t_days.max(0.0));
                (-self.decay_rates[b] * dt)
                    .exp()
                    .clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS)
            }
            None => self.p_init,
        }
    }
}

fn fit_first_review_prior(dataset: &ChronologicalDataset, train_indices: &[usize]) -> f64 {
    let prior_strength = 4.0_f64;
    let mut successes = prior_strength * DEFAULT_FIRST_REVIEW_PRIOR_P;
    let mut total = prior_strength;
    for &idx in train_indices {
        let meta = &dataset.metadata[idx];
        if meta.stage == ReviewStage::FirstReview {
            total += 1.0;
            if meta.recalled {
                successes += 1.0;
            }
        }
    }
    (successes / total).clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS)
}

fn golden_section_min<F: Fn(f64) -> f64>(mut a: f64, mut b: f64, iters: usize, f: F) -> f64 {
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iters {
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// Predict recall probabilities for `indices` using an FSRS engine via `CardPrefixes`
/// for `len >= 2` and `p_init` for first reviews (`len == 1`).
pub fn predict_fsrs_indices(
    model: &FSRS,
    dataset: &ChronologicalDataset,
    indices: &[usize],
    p_init: f64,
) -> Result<Vec<f64>, ScheduleError> {
    let mut out = vec![p_init.clamp(LOG_LOSS_EPS, 1.0 - LOG_LOSS_EPS); indices.len()];
    let mut sub_positions = Vec::new();
    let mut sub_prefixes = Vec::new();

    for (pos, &idx) in indices.iter().enumerate() {
        let p = dataset.prefixes[idx];
        if p.len >= 2 {
            sub_positions.push(pos);
            sub_prefixes.push(p);
        }
    }

    if !sub_prefixes.is_empty() {
        let preds = model
            .predict_retrievability_from_card_prefixes(&dataset.cards, &sub_prefixes, |_| true)
            .map_err(|e| ScheduleError::FsrsEngine {
                detail: format!("{e:?}"),
            })?;
        for (pos, pred) in sub_positions.into_iter().zip(preds) {
            out[pos] = f64::from(pred).clamp(0.0, 1.0);
        }
    }

    Ok(out)
}

/// Native upstream `FSRS::evaluate_from_card_prefixes` summary for cross-checking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NativeFsrsEval {
    pub log_loss: f32,
    pub rmse_bins: f32,
}

/// Per-fold benchmark results across Arm A, Arm B, and Arm C.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoldBenchmarkReport {
    pub fold_index: usize,
    pub train_count: usize,
    pub test_count: usize,
    pub strict_timestamp_gap: bool,
    pub metrics: BTreeMap<ArmId, DualCalibrationMetrics>,
    pub native_fsrs_subsequent: BTreeMap<ArmId, NativeFsrsEval>,
}

/// End-to-end deterministic 3-arm chronological calibration benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeArmBenchmarkReport {
    pub fixture_kind: FixtureKind,
    pub contains_human_efficacy_claim: bool,
    pub n_splits: usize,
    pub folds: Vec<FoldBenchmarkReport>,
    pub pooled: BTreeMap<ArmId, StratifiedCalibration>,
    pub pairwise_universal_metrics: Vec<UniversalMetricsPair>,
    pub fsrs6_vs_fsrs7_upstream_universal: Option<(f32, f32)>,
}

/// Evaluate Arm A (`ControlExpanding`), Arm B (`Fsrs6`), and Arm C (`Fsrs7`)
/// across expanding-window chronological folds using `CardPrefixes`.
pub fn evaluate_three_arms(
    dataset: &ChronologicalDataset,
    n_splits: usize,
    fsrs6: &Fsrs6,
    fsrs7: &Fsrs7,
    fixture_kind: FixtureKind,
) -> Result<ThreeArmBenchmarkReport, ScheduleError> {
    let folds = TimeSeriesSplit::split(dataset, n_splits)?;
    let mut fold_reports = Vec::with_capacity(folds.len());

    let mut pooled_indices = Vec::new();
    let mut pooled_preds: BTreeMap<ArmId, Vec<f64>> = BTreeMap::from([
        (ArmId::ControlExpanding, Vec::new()),
        (ArmId::Fsrs6, Vec::new()),
        (ArmId::Fsrs7, Vec::new()),
    ]);

    for fold in &folds {
        let ctrl_model = ControlBoxDecayModel::fit(dataset, &fold.train_indices);
        let p_init = ctrl_model.p_init;
        let test_meta: Vec<&PrefixMetadata> = fold
            .test_indices
            .iter()
            .map(|&i| &dataset.metadata[i])
            .collect();

        let pred_a: Vec<f64> = test_meta.iter().map(|m| ctrl_model.predict(m)).collect();
        let pred_b = predict_fsrs_indices(fsrs6.inner_fsrs(), dataset, &fold.test_indices, p_init)?;
        let pred_c = predict_fsrs_indices(fsrs7.inner_fsrs(), dataset, &fold.test_indices, p_init)?;

        let mut metrics = BTreeMap::new();
        metrics.insert(
            ArmId::ControlExpanding,
            compute_dual_metrics(&pred_a, &test_meta)?,
        );
        metrics.insert(ArmId::Fsrs6, compute_dual_metrics(&pred_b, &test_meta)?);
        metrics.insert(ArmId::Fsrs7, compute_dual_metrics(&pred_c, &test_meta)?);

        let mut native_fsrs_subsequent = BTreeMap::new();
        let test_cp = fold.test_subsequent_card_prefixes(dataset);
        if !test_cp.prefixes.is_empty() {
            let eval_b = fsrs6
                .inner_fsrs()
                .evaluate_from_card_prefixes(&test_cp, |_| true)
                .map_err(|e| ScheduleError::FsrsEngine {
                    detail: format!("{e:?}"),
                })?;
            let eval_c = fsrs7
                .inner_fsrs()
                .evaluate_from_card_prefixes(&test_cp, |_| true)
                .map_err(|e| ScheduleError::FsrsEngine {
                    detail: format!("{e:?}"),
                })?;
            native_fsrs_subsequent.insert(
                ArmId::Fsrs6,
                NativeFsrsEval {
                    log_loss: eval_b.log_loss,
                    rmse_bins: eval_b.rmse_bins,
                },
            );
            native_fsrs_subsequent.insert(
                ArmId::Fsrs7,
                NativeFsrsEval {
                    log_loss: eval_c.log_loss,
                    rmse_bins: eval_c.rmse_bins,
                },
            );
        }

        pooled_indices.extend_from_slice(&fold.test_indices);
        pooled_preds
            .get_mut(&ArmId::ControlExpanding)
            .unwrap()
            .extend(pred_a);
        pooled_preds.get_mut(&ArmId::Fsrs6).unwrap().extend(pred_b);
        pooled_preds.get_mut(&ArmId::Fsrs7).unwrap().extend(pred_c);

        fold_reports.push(FoldBenchmarkReport {
            fold_index: fold.fold_index,
            train_count: fold.train_indices.len(),
            test_count: fold.test_indices.len(),
            strict_timestamp_gap: fold.strict_timestamp_gap,
            metrics,
            native_fsrs_subsequent,
        });
    }

    let pooled_meta: Vec<&PrefixMetadata> = pooled_indices
        .iter()
        .map(|&i| &dataset.metadata[i])
        .collect();
    let pooled_labels: Vec<f64> = pooled_meta
        .iter()
        .map(|m| if m.recalled { 1.0 } else { 0.0 })
        .collect();

    let mut pooled = BTreeMap::new();
    for (&arm, preds) in &pooled_preds {
        pooled.insert(arm, compute_stratified_calibration(preds, &pooled_meta)?);
    }

    let pairs = [
        (ArmId::ControlExpanding, ArmId::Fsrs6),
        (ArmId::ControlExpanding, ArmId::Fsrs7),
        (ArmId::Fsrs6, ArmId::Fsrs7),
    ];
    let mut pairwise_universal_metrics = Vec::with_capacity(pairs.len());
    for (arm_a, arm_b) in pairs {
        let pa = &pooled_preds[&arm_a];
        let pb = &pooled_preds[&arm_b];
        pairwise_universal_metrics.push(UniversalMetricsPair {
            arm_a,
            arm_b,
            a_by_b: cross_calibration_rmse(pa, pb, &pooled_labels)?,
            b_by_a: cross_calibration_rmse(pb, pa, &pooled_labels)?,
        });
    }

    let sub_items = dataset.to_fsrs_items_subsequent(&pooled_indices);
    let fsrs6_vs_fsrs7_upstream_universal = if sub_items.is_empty() {
        None
    } else {
        Some(
            fsrs6
                .inner_fsrs()
                .universal_metrics(sub_items, fsrs7.parameters(), |_| true)
                .map_err(|e| ScheduleError::FsrsEngine {
                    detail: format!("{e:?}"),
                })?,
        )
    };

    Ok(ThreeArmBenchmarkReport {
        fixture_kind,
        contains_human_efficacy_claim: false,
        n_splits,
        folds: fold_reports,
        pooled,
        pairwise_universal_metrics,
        fsrs6_vs_fsrs7_upstream_universal,
    })
}

/// Configuration for the Empirical Bayes cold-start personalization ladder
/// (`srs-scheduler.md` §2.3, `R8-SRS-13`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PersonalizationConfig {
    pub min_shrinkage_probes: usize,
    pub min_full_eb_probes: usize,
    pub shrinkage_denom_offset: f64,
    pub holdout_min_log_loss_improvement: f64,
    pub require_fsrs_no_outlier_unset: bool,
}

impl Default for PersonalizationConfig {
    fn default() -> Self {
        Self {
            min_shrinkage_probes: 64,
            min_full_eb_probes: 400,
            shrinkage_denom_offset: 250.0,
            holdout_min_log_loss_improvement: 0.002,
            require_fsrs_no_outlier_unset: true,
        }
    }
}

impl PersonalizationConfig {
    pub fn validate(&self) -> Result<(), ScheduleError> {
        let valid = self.min_shrinkage_probes >= 1
            && self.min_full_eb_probes >= self.min_shrinkage_probes
            && self.shrinkage_denom_offset.is_finite()
            && self.shrinkage_denom_offset > 0.0
            && self.holdout_min_log_loss_improvement.is_finite()
            && self.holdout_min_log_loss_improvement >= 0.0;
        if valid {
            Ok(())
        } else {
            Err(ScheduleError::InvalidConfig {
                reason: "personalization config thresholds are invalid".to_string(),
            })
        }
    }
}

/// Cold-start personalization tier (`srs-scheduler.md` §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonalizationTier {
    PooledPrior,
    Shrinkage,
    FullEmpiricalBayes,
}

/// Result of applying the Empirical Bayes shrinkage ladder and holdout safety gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonalizationDecision {
    pub tier: PersonalizationTier,
    pub interday_probe_count: usize,
    pub alpha: f64,
    pub pooled_parameters: Vec<f32>,
    pub fitted_parameters: Option<Vec<f32>>,
    pub blended_parameters: Vec<f32>,
    pub adopted_parameters: Vec<f32>,
    pub adopted_personalized: bool,
    pub holdout_pool_log_loss: Option<f64>,
    pub holdout_blended_log_loss: Option<f64>,
    /// `pool_log_loss - blended_log_loss` (positive means blended improved calibration).
    pub holdout_improvement: Option<f64>,
    pub gate_passed: Option<bool>,
}

/// Verify `FSRS_NO_OUTLIER` is unset without mutating the process environment.
pub fn check_fsrs_no_outlier_unset() -> Result<(), ScheduleError> {
    if std::env::var_os("FSRS_NO_OUTLIER").is_some() {
        return Err(ScheduleError::InvalidConfig {
            reason: "FSRS_NO_OUTLIER must be unset for deterministic offline FSRS training"
                .to_string(),
        });
    }
    Ok(())
}

/// Classify a learner's interday probe count into the cold-start ladder tier.
pub fn personalization_tier(
    interday_probes: usize,
    config: &PersonalizationConfig,
) -> PersonalizationTier {
    if interday_probes < config.min_shrinkage_probes {
        PersonalizationTier::PooledPrior
    } else if interday_probes < config.min_full_eb_probes {
        PersonalizationTier::Shrinkage
    } else {
        PersonalizationTier::FullEmpiricalBayes
    }
}

/// Compute Empirical Bayes linear shrinkage weight
/// `alpha = (N - 64) / (N + 250)` for `N >= min_shrinkage_probes`, else `0.0`.
pub fn shrinkage_alpha(interday_probes: usize, config: &PersonalizationConfig) -> f64 {
    if interday_probes < config.min_shrinkage_probes {
        return 0.0;
    }
    let num = (interday_probes - config.min_shrinkage_probes) as f64;
    let den = (interday_probes as f64) + config.shrinkage_denom_offset;
    (num / den).clamp(0.0, 1.0)
}

/// Linearly blend `w_eff = (1 - alpha) * w_pool + alpha * w_hat` and validate via `FSRS::new`.
pub fn blend_parameters(
    pooled: &[f32],
    fitted: &[f32],
    alpha: f64,
) -> Result<Vec<f32>, ScheduleError> {
    if pooled.len() != fitted.len() {
        return Err(ScheduleError::InvalidParameters {
            len: fitted.len(),
            reason: format!(
                "fitted parameter length {} does not match pooled length {}",
                fitted.len(),
                pooled.len()
            ),
        });
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(ScheduleError::InvalidConfig {
            reason: format!("shrinkage alpha must be in [0, 1], got {alpha}"),
        });
    }
    let mut blended = Vec::with_capacity(pooled.len());
    for (&p, &f) in pooled.iter().zip(fitted.iter()) {
        if !p.is_finite() || !f.is_finite() {
            return Err(ScheduleError::InvalidParameters {
                len: pooled.len(),
                reason: "pooled and fitted parameters must be finite".to_string(),
            });
        }
        blended.push(((1.0 - alpha) * f64::from(p) + alpha * f64::from(f)) as f32);
    }
    let _ = FSRS::new(&blended).map_err(|e| ScheduleError::FsrsEngine {
        detail: format!("{e:?}"),
    })?;
    Ok(blended)
}

/// Evaluate the Empirical Bayes ladder and `>= 0.002` unweighted holdout log-loss
/// safety gate given `pooled` and optional pre-fit `fitted` parameters.
pub fn evaluate_personalization_decision(
    config: &PersonalizationConfig,
    interday_probes: usize,
    pooled: &[f32],
    fitted: Option<&[f32]>,
    holdout: Option<(&ChronologicalDataset, &[usize], f64)>,
) -> Result<PersonalizationDecision, ScheduleError> {
    config.validate()?;
    let _ = FSRS::new(pooled).map_err(|e| ScheduleError::FsrsEngine {
        detail: format!("{e:?}"),
    })?;
    let tier = personalization_tier(interday_probes, config);
    let alpha = shrinkage_alpha(interday_probes, config);

    if tier == PersonalizationTier::PooledPrior || fitted.is_none() {
        return Ok(PersonalizationDecision {
            tier,
            interday_probe_count: interday_probes,
            alpha,
            pooled_parameters: pooled.to_vec(),
            fitted_parameters: fitted.map(<[f32]>::to_vec),
            blended_parameters: pooled.to_vec(),
            adopted_parameters: pooled.to_vec(),
            adopted_personalized: false,
            holdout_pool_log_loss: None,
            holdout_blended_log_loss: None,
            holdout_improvement: None,
            gate_passed: None,
        });
    }

    let fitted_slice = fitted.unwrap();
    let blended = blend_parameters(pooled, fitted_slice, alpha)?;

    let (holdout_pool_ll, holdout_blended_ll, improvement) =
        if let Some((dataset, indices, p_init)) = holdout {
            if indices.is_empty() {
                (None, None, None)
            } else {
                let pool_model = FSRS::new(pooled).map_err(|e| ScheduleError::FsrsEngine {
                    detail: format!("{e:?}"),
                })?;
                let blend_model = FSRS::new(&blended).map_err(|e| ScheduleError::FsrsEngine {
                    detail: format!("{e:?}"),
                })?;
                let meta: Vec<&PrefixMetadata> =
                    indices.iter().map(|&i| &dataset.metadata[i]).collect();
                let pred_pool = predict_fsrs_indices(&pool_model, dataset, indices, p_init)?;
                let pred_blend = predict_fsrs_indices(&blend_model, dataset, indices, p_init)?;
                let ll_pool = compute_dual_metrics(&pred_pool, &meta)?.unweighted.log_loss;
                let ll_blend = compute_dual_metrics(&pred_blend, &meta)?
                    .unweighted
                    .log_loss;
                (Some(ll_pool), Some(ll_blend), Some(ll_pool - ll_blend))
            }
        } else {
            (None, None, None)
        };

    let (gate_passed, adopt) = match tier {
        PersonalizationTier::PooledPrior => (None, false),
        PersonalizationTier::Shrinkage => {
            let passed = improvement.map(|d| d >= config.holdout_min_log_loss_improvement);
            // In 64 <= N < 400, adopt shrunk weights when non-degrading (or when no holdout supplied).
            (passed, alpha > 0.0 && improvement.is_none_or(|d| d >= 0.0))
        }
        PersonalizationTier::FullEmpiricalBayes => match improvement {
            Some(delta) => {
                let passed = delta >= config.holdout_min_log_loss_improvement;
                (Some(passed), passed)
            }
            None => (Some(false), false),
        },
    };

    let adopted_parameters = if adopt {
        blended.clone()
    } else {
        pooled.to_vec()
    };

    Ok(PersonalizationDecision {
        tier,
        interday_probe_count: interday_probes,
        alpha,
        pooled_parameters: pooled.to_vec(),
        fitted_parameters: Some(fitted_slice.to_vec()),
        blended_parameters: blended,
        adopted_parameters,
        adopted_personalized: adopt,
        holdout_pool_log_loss: holdout_pool_ll,
        holdout_blended_log_loss: holdout_blended_ll,
        holdout_improvement: improvement,
        gate_passed,
    })
}

/// Full offline Empirical Bayes fitting pipeline using `compute_parameters_from_card_prefixes`
/// on the training portion and gating on the most recent chronological holdout fold.
pub fn fit_personalization_eb(
    dataset: &ChronologicalDataset,
    version: ModelVersion,
    pooled_override: Option<&[f32]>,
    config: &PersonalizationConfig,
    training_config: Option<TrainingConfig>,
) -> Result<PersonalizationDecision, ScheduleError> {
    config.validate()?;
    let pooled: Vec<f32> = match (version, pooled_override) {
        (_, Some(p)) => p.to_vec(),
        (ModelVersion::Fsrs6, None) => FSRS6_DEFAULT_PARAMETERS.to_vec(),
        (ModelVersion::Fsrs7, None) => DEFAULT_PARAMETERS.to_vec(),
    };
    let interday_probes = dataset.interday_probe_count();
    if interday_probes < config.min_shrinkage_probes {
        return evaluate_personalization_decision(config, interday_probes, &pooled, None, None);
    }
    if config.require_fsrs_no_outlier_unset {
        check_fsrs_no_outlier_unset()?;
    }

    let folds = TimeSeriesSplit::split(dataset, DEFAULT_TIME_SERIES_FOLDS)?;
    let last_fold = folds
        .last()
        .expect("n_splits >= 1 yields at least one fold");
    let train_cp = last_fold.train_card_prefixes(dataset);
    let p_init = fit_first_review_prior(dataset, &last_fold.train_indices);

    let input = ComputeParametersInput {
        train_set: Vec::new(),
        card_ids: None,
        progress: None,
        enable_short_term: true,
        enable_sched_penalties: false,
        model_version: match version {
            ModelVersion::Fsrs6 => ComputeParametersVersion::Fsrs6,
            ModelVersion::Fsrs7 => ComputeParametersVersion::Fsrs7,
        },
        num_relearning_steps: None,
        training_config,
    };

    let fitted = compute_parameters_from_card_prefixes(&train_cp, input).map_err(|e| {
        ScheduleError::FsrsEngine {
            detail: format!("{e:?}"),
        }
    })?;

    evaluate_personalization_decision(
        config,
        interday_probes,
        &pooled,
        Some(&fitted),
        Some((dataset, &last_fold.test_indices, p_init)),
    )
}
