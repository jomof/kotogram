//! D17 adaptive fast-forward / placement scheduling helpers (`docs/spec/placement-fast-forward.md`).
//!
//! Provides:
//! - [`ScheduleEvidenceChannel`] and [`PlacementEvidenceKind`] isolating placement from frozen
//!   `kg_contracts::EvidenceKind::ALL` and organic `Durable` / `lambda` / `new_introduced_today`.
//! - 56-step binary-search FSRS-7 (`fsrs = "=7.0.0"`) stability solver (`Sf / S in [6.0, 10.0]`)
//!   targeting staggered `s90` windows across `[10, 42] d`.
//! - Deterministic `splitmix64(fnv1a(salt, lp_id))` capacity-smoothed staggering, bounded
//!   neighbor re-check selection (`<= 3`), and edition lineage migration helpers.

use std::collections::{BTreeMap, BTreeSet};

use kg_contracts::EvidenceChannel;
use serde::{Deserialize, Serialize};

use crate::{
    ClockTick, DEFAULT_T_MIN_SAME_DAY_SECS, Fsrs7, LpRecord, MemoryStateDto, SECONDS_PER_DAY,
    ScheduleError, Scheduler, SchedulerState,
};

pub const PLACEMENT_SOLVER_STEPS: usize = 56;
pub const PLACEMENT_DIRECT_S90_MIN_DAYS: f32 = 28.0;
pub const PLACEMENT_DIRECT_S90_MAX_DAYS: f32 = 42.0;
pub const PLACEMENT_DIRECT_DIFFICULTY: f32 = 2.50;
pub const PLACEMENT_DIRECT_SF_RATIO: f32 = 10.0;

pub const PLACEMENT_DAG_S90_MIN_DAYS: f32 = 18.0;
pub const PLACEMENT_DAG_S90_MAX_DAYS: f32 = 32.0;
pub const PLACEMENT_DAG_DIFFICULTY: f32 = 3.530_724_3;
pub const PLACEMENT_DAG_SF_RATIO: f32 = 10.0;

pub const PLACEMENT_STRATUM_S90_MIN_DAYS: f32 = 10.0;
pub const PLACEMENT_STRATUM_S90_MAX_DAYS: f32 = 42.0;
pub const PLACEMENT_STRATUM_S90_SMALL_MAX_DAYS: f32 = 28.0;
pub const PLACEMENT_STRATUM_LARGE_THRESHOLD: usize = 120;
pub const PLACEMENT_STRATUM_DIFFICULTY: f32 = 4.20;
pub const PLACEMENT_STRATUM_SF_RATIO: f32 = 6.0;

pub const PLACEMENT_NEIGHBOR_RECHECK_MAX: usize = 3;
pub const PLACEMENT_INCIDENTAL_VERIFY_MIN_AGE_SECS: i64 = 2 * 86_400;
pub const PLACEMENT_MIN_RECHECK_DUE_SECS: i64 = 86_400;

/// Scheduling evidence channel isolating `Placement` from `SentenceProduction` and
/// `VocabStandalone` without altering frozen `kg_contracts::EvidenceChannel` or `EvidenceKind::ALL`.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleEvidenceChannel {
    #[default]
    SentenceProduction,
    VocabStandalone,
    Placement,
}

impl ScheduleEvidenceChannel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SentenceProduction => "sentence_production",
            Self::VocabStandalone => "vocab_standalone",
            Self::Placement => "placement",
        }
    }

    pub const fn is_placement(self) -> bool {
        matches!(self, Self::Placement)
    }
}

impl From<EvidenceChannel> for ScheduleEvidenceChannel {
    fn from(channel: EvidenceChannel) -> Self {
        match channel {
            EvidenceChannel::SentenceProduction => Self::SentenceProduction,
            EvidenceChannel::VocabStandalone => Self::VocabStandalone,
        }
    }
}

/// Typed placement outcome / credit tier isolated from `kg_contracts::EvidenceKind::ALL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementEvidenceKind {
    PlacementDirectPass,
    PlacementDirectMiss,
    PlacementDagCredit,
    PlacementStratumCredit,
    PlacementVocabPass,
    PlacementAbstain,
    PlacementDemoted,
}

impl PlacementEvidenceKind {
    pub const ALL: [Self; 7] = [
        Self::PlacementDirectPass,
        Self::PlacementDirectMiss,
        Self::PlacementDagCredit,
        Self::PlacementStratumCredit,
        Self::PlacementVocabPass,
        Self::PlacementAbstain,
        Self::PlacementDemoted,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlacementDirectPass => "placement_direct_pass",
            Self::PlacementDirectMiss => "placement_direct_miss",
            Self::PlacementDagCredit => "placement_dag_credit",
            Self::PlacementStratumCredit => "placement_stratum_credit",
            Self::PlacementVocabPass => "placement_vocab_pass",
            Self::PlacementAbstain => "placement_abstain",
            Self::PlacementDemoted => "placement_demoted",
        }
    }

    pub const fn grants_memory(self) -> bool {
        matches!(
            self,
            Self::PlacementDirectPass
                | Self::PlacementDagCredit
                | Self::PlacementStratumCredit
                | Self::PlacementVocabPass
        )
    }

    pub const fn is_implicit_credit(self) -> bool {
        matches!(
            self,
            Self::PlacementDagCredit | Self::PlacementStratumCredit
        )
    }

    pub const fn is_miss(self) -> bool {
        matches!(self, Self::PlacementDirectMiss | Self::PlacementDemoted)
    }

    pub const fn is_neutral(self) -> bool {
        matches!(self, Self::PlacementAbstain)
    }

    /// Initial `(difficulty, sf_ratio)` parameters for memory-granting placement tiers.
    pub const fn fsrs_init_params(self) -> Option<(f32, f32)> {
        match self {
            Self::PlacementDirectPass | Self::PlacementVocabPass => {
                Some((PLACEMENT_DIRECT_DIFFICULTY, PLACEMENT_DIRECT_SF_RATIO))
            }
            Self::PlacementDagCredit => Some((PLACEMENT_DAG_DIFFICULTY, PLACEMENT_DAG_SF_RATIO)),
            Self::PlacementStratumCredit => {
                Some((PLACEMENT_STRATUM_DIFFICULTY, PLACEMENT_STRATUM_SF_RATIO))
            }
            Self::PlacementDirectMiss | Self::PlacementAbstain | Self::PlacementDemoted => None,
        }
    }
}

/// Deterministic `splitmix64(fnv1a(seed_salt, lp_id))` unit value in `[0.0, 1.0)`.
pub fn placement_unit_hash(seed_salt: u64, lp_id: &str) -> f64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ seed_salt;
    for b in lp_id.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let mut z = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let mixed = z ^ (z >> 31);
    ((mixed >> 11) as f64) / ((1_u64 << 53) as f64)
}

/// Solve an FSRS-7 memory state with mature `Sf = sf_ratio * S` whose `s90` matches
/// `target_s90_days` via 56-step binary search (`docs/spec/placement-fast-forward.md` §4.1).
pub fn solve_fsrs7_state_for_s90(
    sched: &Fsrs7,
    target_s90_days: f32,
    difficulty: f32,
    sf_ratio: f32,
) -> Result<SchedulerState, ScheduleError> {
    if !target_s90_days.is_finite()
        || target_s90_days <= 0.0
        || !difficulty.is_finite()
        || difficulty <= 0.0
        || !sf_ratio.is_finite()
        || sf_ratio <= 0.0
    {
        return Err(ScheduleError::InvalidConfig {
            reason: "placement s90 solver inputs must be finite and positive".to_string(),
        });
    }

    let mut lo = 0.01_f32;
    let mut hi = (target_s90_days * 16.0).max(600.0_f32);
    for _ in 0..PLACEMENT_SOLVER_STEPS {
        let mid = 0.5 * (lo + hi);
        let sf = (mid * sf_ratio).max(0.01);
        let candidate = SchedulerState::Fsrs(MemoryStateDto::new(7, mid, difficulty, sf)?);
        let s90 = sched.s90(&candidate)?;
        if s90 < target_s90_days {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let s = 0.5 * (lo + hi);
    let sf = (s * sf_ratio).max(0.01);
    Ok(SchedulerState::Fsrs(MemoryStateDto::new(
        7, s, difficulty, sf,
    )?))
}

/// Materialize an initial placed [`LpRecord`] with `review_count = 0` and
/// `unaided_error_count = 0` so placement neither enters `lambda` nor increments
/// organic `new_introduced_today`.
pub fn build_placed_lp_record(
    sched: &Fsrs7,
    tier: PlacementEvidenceKind,
    target_s90_days: f32,
    placed_at: ClockTick,
) -> Result<LpRecord, ScheduleError> {
    let Some((difficulty, sf_ratio)) = tier.fsrs_init_params() else {
        return Err(ScheduleError::InvalidConfig {
            reason: format!("tier '{}' does not grant SRS memory", tier.as_str()),
        });
    };
    let state = solve_fsrs7_state_for_s90(sched, target_s90_days, difficulty, sf_ratio)?;
    let actual_s90 = sched.s90(&state)?;
    let due_secs = (f64::from(target_s90_days) * SECONDS_PER_DAY).round() as i64;
    Ok(LpRecord {
        state,
        last_review_at: placed_at,
        raw_due_at: placed_at.add_secs(due_secs.max(1)),
        next_eligible_at: placed_at.add_secs(DEFAULT_T_MIN_SAME_DAY_SECS),
        last_interval_days: target_s90_days,
        last_s90_days: actual_s90,
        review_count: 0,
        unaided_correct_count: 0,
        unaided_error_count: 0,
    })
}

/// Staggered `target_s90_days` assignment for one placed LP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaggeredTarget {
    pub lp_id: String,
    pub tier: PlacementEvidenceKind,
    pub target_s90_days: f32,
    pub difficulty: f32,
    pub sf_ratio: f32,
}

/// Compute capacity-smoothed staggered `target_s90_days` assignments for a batch of
/// `DirectPass`/`VocabPass`, `DagCredit`, and `StratumCredit` LPs.
pub fn assign_staggered_placement_targets(
    seed_salt: u64,
    direct_and_vocab_lps: &[(String, PlacementEvidenceKind)],
    dag_lps: &[String],
    stratum_lps: &[String],
) -> Vec<StaggeredTarget> {
    let mut out =
        Vec::with_capacity(direct_and_vocab_lps.len() + dag_lps.len() + stratum_lps.len());
    let mut seen = BTreeSet::new();

    for (lp_id, tier) in direct_and_vocab_lps {
        if !matches!(
            tier,
            PlacementEvidenceKind::PlacementDirectPass | PlacementEvidenceKind::PlacementVocabPass
        ) {
            continue;
        }
        if !seen.insert(lp_id.clone()) {
            continue;
        }
        let u = placement_unit_hash(seed_salt, lp_id) as f32;
        let span = PLACEMENT_DIRECT_S90_MAX_DAYS - PLACEMENT_DIRECT_S90_MIN_DAYS;
        out.push(StaggeredTarget {
            lp_id: lp_id.clone(),
            tier: *tier,
            target_s90_days: PLACEMENT_DIRECT_S90_MIN_DAYS + span * u,
            difficulty: PLACEMENT_DIRECT_DIFFICULTY,
            sf_ratio: PLACEMENT_DIRECT_SF_RATIO,
        });
    }

    for lp_id in dag_lps {
        if !seen.insert(lp_id.clone()) {
            continue;
        }
        let u = placement_unit_hash(seed_salt, lp_id) as f32;
        let span = PLACEMENT_DAG_S90_MAX_DAYS - PLACEMENT_DAG_S90_MIN_DAYS;
        out.push(StaggeredTarget {
            lp_id: lp_id.clone(),
            tier: PlacementEvidenceKind::PlacementDagCredit,
            target_s90_days: PLACEMENT_DAG_S90_MIN_DAYS + span * u,
            difficulty: PLACEMENT_DAG_DIFFICULTY,
            sf_ratio: PLACEMENT_DAG_SF_RATIO,
        });
    }

    let mut stratum_sorted: Vec<(f64, String)> = stratum_lps
        .iter()
        .filter(|lp_id| !seen.contains(*lp_id))
        .map(|lp_id| (placement_unit_hash(seed_salt, lp_id), lp_id.clone()))
        .collect();
    stratum_sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    stratum_sorted.dedup_by(|a, b| a.1 == b.1);

    let total_sc = stratum_sorted.len();
    let max_window = if total_sc > PLACEMENT_STRATUM_LARGE_THRESHOLD {
        PLACEMENT_STRATUM_S90_MAX_DAYS
    } else {
        PLACEMENT_STRATUM_S90_SMALL_MAX_DAYS
    };
    let span = max_window - PLACEMENT_STRATUM_S90_MIN_DAYS;
    for (rank, (_, lp_id)) in stratum_sorted.into_iter().enumerate() {
        seen.insert(lp_id.clone());
        let frac = (rank as f32 + 0.5) / (total_sc as f32);
        out.push(StaggeredTarget {
            lp_id,
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            target_s90_days: PLACEMENT_STRATUM_S90_MIN_DAYS + frac * span,
            difficulty: PLACEMENT_STRATUM_DIFFICULTY,
            sf_ratio: PLACEMENT_STRATUM_SF_RATIO,
        });
    }

    out
}

/// Candidate unverified placed LP considered for bounded neighbor re-check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeighborRecheckCandidate {
    pub lp_id: String,
    pub domain_key: u8,
    pub band_rank: u8,
    pub tier: PlacementEvidenceKind,
    pub verified: bool,
    pub raw_due_at: ClockTick,
}

/// Resulting due-date pull for one neighbor LP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeighborRecheckPull {
    pub lp_id: String,
    pub new_raw_due_at: ClockTick,
}

/// Select up to [`PLACEMENT_NEIGHBOR_RECHECK_MAX`] (`3`) unverified `PlacementStratumCredit`
/// LPs in `(target_domain_key, target_band_rank)` whose `raw_due_at > now + 1 d` and pull them
/// halfway forward (`now + max(1 d, (raw_due_at - now) / 2)`).
pub fn select_neighbor_rechecks(
    now: ClockTick,
    target_domain_key: u8,
    target_band_rank: u8,
    candidates: &[NeighborRecheckCandidate],
) -> Vec<NeighborRecheckPull> {
    let min_due_threshold = now.add_secs(PLACEMENT_MIN_RECHECK_DUE_SECS);
    let mut matching: Vec<&NeighborRecheckCandidate> = candidates
        .iter()
        .filter(|c| {
            c.tier == PlacementEvidenceKind::PlacementStratumCredit
                && !c.verified
                && c.domain_key == target_domain_key
                && c.band_rank == target_band_rank
                && c.raw_due_at > min_due_threshold
        })
        .collect();
    matching.sort_by(|a, b| a.lp_id.cmp(&b.lp_id));

    matching
        .into_iter()
        .take(PLACEMENT_NEIGHBOR_RECHECK_MAX)
        .map(|cand| {
            let delta = cand.raw_due_at.elapsed_secs_since(now) / 2;
            let pulled = now.add_secs(delta.max(PLACEMENT_MIN_RECHECK_DUE_SECS));
            NeighborRecheckPull {
                lp_id: cand.lp_id.clone(),
                new_raw_due_at: pulled.min(cand.raw_due_at),
            }
        })
        .collect()
}

/// Edition lineage operation applied to placed LP records (`docs/spec/placement-fast-forward.md` §3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementLineageOp {
    /// Split `parent` into children; only `PlacementDirectPass` with matching `span_matched_child`
    /// migrates, while `DagCredit` and `StratumCredit` reset to unseen.
    Split {
        parent: String,
        span_matched_child: Option<String>,
    },
    /// Merge `parents` into `target`; retains the minimum `s90` among placed parents only if
    /// all parents were placed, otherwise resets to unseen.
    Merge {
        parents: Vec<String>,
        target: String,
    },
    /// Retire `lp_id`, removing it from active placed records.
    Retire { lp_id: String },
}

/// Migrate placed `(tier, record)` entries across edition lineage splits, merges, and retirements.
pub fn apply_placement_lineage(
    placed: &BTreeMap<String, (PlacementEvidenceKind, LpRecord)>,
    ops: &[PlacementLineageOp],
) -> BTreeMap<String, (PlacementEvidenceKind, LpRecord)> {
    let mut out = placed.clone();
    for op in ops {
        match op {
            PlacementLineageOp::Split {
                parent,
                span_matched_child,
            } => {
                if let Some((tier, rec)) = out.remove(parent)
                    && tier == PlacementEvidenceKind::PlacementDirectPass
                    && let Some(child) = span_matched_child
                {
                    out.entry(child.clone()).or_insert((tier, rec));
                }
            }
            PlacementLineageOp::Merge { parents, target } => {
                if parents.is_empty() {
                    continue;
                }
                let mut entries = Vec::with_capacity(parents.len());
                let mut all_present = true;
                for p in parents {
                    if let Some(val) = out.get(p) {
                        entries.push(val.clone());
                    } else {
                        all_present = false;
                    }
                }
                for p in parents {
                    out.remove(p);
                }
                if all_present
                    && let Some(min_entry) = entries.into_iter().min_by(|a, b| {
                        a.1.last_s90_days
                            .total_cmp(&b.1.last_s90_days)
                            .then_with(|| a.0.cmp(&b.0))
                    })
                {
                    out.insert(target.clone(), min_entry);
                }
            }
            PlacementLineageOp::Retire { lp_id } => {
                out.remove(lp_id);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DEFAULT_DESIRED_RETENTION, Rating};

    #[test]
    fn solver_matches_spec_tiers_with_high_r1h_and_again_collapse() {
        let sched = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
        let t0 = ClockTick::from_secs(1_700_000_000);

        for (tier, target_s90) in [
            (PlacementEvidenceKind::PlacementDirectPass, 35.0_f32),
            (PlacementEvidenceKind::PlacementDagCredit, 25.0_f32),
            (PlacementEvidenceKind::PlacementStratumCredit, 14.0_f32),
        ] {
            let rec = build_placed_lp_record(&sched, tier, target_s90, t0).unwrap();
            assert_eq!(rec.review_count, 0);
            assert_eq!(rec.unaided_error_count, 0);
            assert!((rec.last_s90_days - target_s90).abs() < 0.05);

            let r_1h = sched
                .current_retrievability(&rec.state, 1.0 / 24.0)
                .unwrap();
            assert!(r_1h >= 0.985, "{tier:?} r_1h={r_1h}");

            let after_again = sched
                .schedule(Some(&rec.state), Rating::Again, 1.0, t0.add_secs(86_400))
                .unwrap();
            assert!(
                after_again.s90_days < 0.25,
                "{tier:?} +Again should collapse s90, got {}",
                after_again.s90_days
            );
        }
    }

    #[test]
    fn assign_staggered_targets_is_deterministic_and_bounded() {
        let direct = vec![(
            "lp:d1".to_owned(),
            PlacementEvidenceKind::PlacementDirectPass,
        )];
        let dag = vec!["lp:g1".to_owned()];
        let stratum: Vec<String> = (0..150).map(|i| format!("lp:s{i:03}")).collect();
        let a = assign_staggered_placement_targets(42, &direct, &dag, &stratum);
        let b = assign_staggered_placement_targets(42, &direct, &dag, &stratum);
        assert_eq!(a, b);
        assert_eq!(a.len(), 152);
        for item in &a {
            match item.tier {
                PlacementEvidenceKind::PlacementDirectPass => {
                    assert!((28.0..=42.0).contains(&item.target_s90_days));
                }
                PlacementEvidenceKind::PlacementDagCredit => {
                    assert!((18.0..=32.0).contains(&item.target_s90_days));
                }
                PlacementEvidenceKind::PlacementStratumCredit => {
                    assert!((10.0..=42.0).contains(&item.target_s90_days));
                }
                other => panic!("unexpected tier {other:?}"),
            }
        }
    }
}
