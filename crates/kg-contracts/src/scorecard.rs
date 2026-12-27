use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{ContentDigest, ContractError, EditionId, SubgateScore};

/// Required schema identifier for published rubric snapshots (`Kotogram-scorecard.md`).
pub const SCORECARD_SCHEMA: &str = "kotogram-scorecard/v1";

/// Fixed legacy grammar YAML file denominator (`N5=217, N4=238, N3=393, N2=305, N1=221`).
pub const LEGACY_YAML_DENOMINATOR: u64 = 1_374;

/// Static definition of each of the 10 rubric rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowSpec {
    pub id: u8,
    pub name: &'static str,
    pub max_points: f64,
}

/// Exact 10-row rubric allocation (`5 + 12 + 12 + 10 + 8 + 12 + 12 + 15 + 8 + 6 = 100`).
pub const ALL_ROW_SPECS: [RowSpec; 10] = [
    RowSpec {
        id: 1,
        name: "legacy_dispositions",
        max_points: 5.0,
    },
    RowSpec {
        id: 2,
        name: "approved_grammar_obligations",
        max_points: 12.0,
    },
    RowSpec {
        id: 3,
        name: "approved_vocabulary_obligations",
        max_points: 12.0,
    },
    RowSpec {
        id: 4,
        name: "sentence_supply_and_growth_loop",
        max_points: 10.0,
    },
    RowSpec {
        id: 5,
        name: "witnessed_teachability",
        max_points: 8.0,
    },
    RowSpec {
        id: 6,
        name: "answer_partial_credit_and_ime_correctness",
        max_points: 12.0,
    },
    RowSpec {
        id: 7,
        name: "end_to_end_play_coverage_and_fairness",
        max_points: 12.0,
    },
    RowSpec {
        id: 8,
        name: "learning_efficiency_and_efficacy",
        max_points: 15.0,
    },
    RowSpec {
        id: 9,
        name: "ux_fun_embed_and_sidecar_flows",
        max_points: 8.0,
    },
    RowSpec {
        id: 10,
        name: "pure_rust_reliability_storage_load_and_lfs",
        max_points: 6.0,
    },
];

/// Measurement status of a rubric row. `Unmeasured` always earns `0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowStatus {
    Measured,
    Unmeasured,
}

/// Letter grade derived strictly without rounding up (`Kotogram-scorecard.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LetterGrade {
    #[serde(rename = "A+")]
    APlus,
    A,
    B,
    C,
    D,
    F,
}

impl fmt::Display for LetterGrade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::APlus => f.write_str("A+"),
            Self::A => f.write_str("A"),
            Self::B => f.write_str("B"),
            Self::C => f.write_str("C"),
            Self::D => f.write_str("D"),
            Self::F => f.write_str("F"),
        }
    }
}

/// Active hard blocker cap (`59`, `89`, or `99`) and its explicit machine-readable reason.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ActiveCap {
    pub cap: u8,
    pub reason: String,
}

/// Single row inside a `kotogram-scorecard/v1` snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScorecardRow {
    pub id: u8,
    pub name: String,
    pub status: RowStatus,
    pub numerator: Option<u64>,
    pub denominator: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict_imported: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quarantined: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub excluded_approved: Option<u64>,
    pub earned_points: f64,
    pub max_points: f64,
    pub failed_checks: Vec<String>,
    pub stale: bool,
    pub evidence_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subgates: Vec<SubgateScore>,
}

/// Complete `kotogram-scorecard/v1` snapshot (decoupled from in-game learner mastery).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScorecardSnapshot {
    pub schema: String,
    pub captured_at: String,
    pub git_commit: String,
    pub content_edition: EditionId,
    pub edition_digest: Option<ContentDigest>,
    pub corpus_snapshot_digest: Option<ContentDigest>,
    pub seeds: Vec<u64>,
    pub rows: Vec<ScorecardRow>,
    pub raw_total: f64,
    pub active_caps: Vec<ActiveCap>,
    pub effective_total: f64,
    pub letter_grade: LetterGrade,
    pub principal_decisions_open: Vec<String>,
}

/// Truncate a non-negative score downward to 2 decimal places (never rounds up).
pub fn trunc_2dp(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        return 0.0;
    }
    (value * 100.0).floor() / 100.0
}

/// Row 1 formula (`Kotogram-scorecard.md`):
/// `3.5 * (audited_dispositions / 1374) + 1.5 * (strict_imported_complete / required_import_total)`.
/// Returns `0.0` for the second term if `required_import_total == 0` (no vacuous pass).
pub fn legacy_dispositions_points(
    audited_dispositions: u64,
    strict_imported_complete: u64,
    required_import_total: u64,
) -> f64 {
    let disp_ratio = (audited_dispositions.min(LEGACY_YAML_DENOMINATOR) as f64)
        / (LEGACY_YAML_DENOMINATOR as f64);
    let import_ratio = if required_import_total == 0 {
        0.0
    } else {
        (strict_imported_complete.min(required_import_total) as f64)
            / (required_import_total as f64)
    };
    (3.5 * disp_ratio + 1.5 * import_ratio).clamp(0.0, 5.0)
}

/// Construct the canonical honest baseline snapshot (`Row 1 = 0/1374`, `Rows 2-10 = unmeasured`).
pub fn baseline_snapshot(
    captured_at: impl Into<String>,
    git_commit: impl Into<String>,
) -> ScorecardSnapshot {
    let mut rows = Vec::with_capacity(ALL_ROW_SPECS.len());
    for spec in ALL_ROW_SPECS {
        if spec.id == 1 {
            rows.push(ScorecardRow {
                id: spec.id,
                name: spec.name.to_string(),
                status: RowStatus::Measured,
                numerator: Some(0),
                denominator: Some(LEGACY_YAML_DENOMINATOR),
                strict_imported: Some(0),
                quarantined: Some(0),
                excluded_approved: Some(0),
                earned_points: 0.0,
                max_points: spec.max_points,
                failed_checks: Vec::new(),
                stale: false,
                evidence_uri: None,
                subgates: Vec::new(),
            });
        } else {
            rows.push(ScorecardRow {
                id: spec.id,
                name: spec.name.to_string(),
                status: RowStatus::Unmeasured,
                numerator: None,
                denominator: None,
                strict_imported: None,
                quarantined: None,
                excluded_approved: None,
                earned_points: 0.0,
                max_points: spec.max_points,
                failed_checks: Vec::new(),
                stale: false,
                evidence_uri: None,
                subgates: Vec::new(),
            });
        }
    }

    let mut snap = ScorecardSnapshot {
        schema: SCORECARD_SCHEMA.to_string(),
        captured_at: captured_at.into(),
        git_commit: git_commit.into(),
        content_edition: EditionId::unratified(),
        edition_digest: None,
        corpus_snapshot_digest: None,
        seeds: Vec::new(),
        rows,
        raw_total: 0.0,
        active_caps: vec![ActiveCap {
            cap: 89,
            reason: "content_edition_unratified".to_string(),
        }],
        effective_total: 0.0,
        letter_grade: LetterGrade::F,
        principal_decisions_open: vec![
            "ratify_all_level_edition_boundary".to_string(),
            "authorize_claude_3p_swarm_role_pins".to_string(),
        ],
    };
    snap.recompute();
    snap
}

impl ScorecardSnapshot {
    /// Recompute row clamping, `raw_total`, `effective_total`, and `letter_grade`
    /// strictly without rounding up and enforcing no vacuous passes.
    pub fn recompute(&mut self) {
        let mut raw = 0.0_f64;
        for row in &mut self.rows {
            if row.status == RowStatus::Unmeasured
                || row.stale
                || row.denominator == Some(0)
                || !row.earned_points.is_finite()
                || row.earned_points < 0.0
            {
                row.earned_points = 0.0;
            } else if row.earned_points > row.max_points {
                row.earned_points = row.max_points;
            }
            raw += row.earned_points;
        }
        self.raw_total = raw.clamp(0.0, 100.0);

        let lowest_cap = self
            .active_caps
            .iter()
            .map(|c| f64::from(c.cap))
            .fold(100.0_f64, f64::min);
        self.effective_total = self.raw_total.min(lowest_cap);

        let exact_perfect = self.active_caps.is_empty()
            && self.rows.len() == ALL_ROW_SPECS.len()
            && self.rows.iter().all(|r| {
                r.status == RowStatus::Measured
                    && !r.stale
                    && r.failed_checks.is_empty()
                    && r.earned_points == r.max_points
            })
            && self.effective_total == 100.0;

        self.letter_grade = if exact_perfect {
            LetterGrade::APlus
        } else if self.effective_total >= 90.0 {
            LetterGrade::A
        } else if self.effective_total >= 80.0 {
            LetterGrade::B
        } else if self.effective_total >= 70.0 {
            LetterGrade::C
        } else if self.effective_total >= 60.0 {
            LetterGrade::D
        } else {
            LetterGrade::F
        };
    }

    /// Return the lowest active cap if any cap is currently active.
    pub fn lowest_active_cap(&self) -> Option<&ActiveCap> {
        self.active_caps.iter().min_by_key(|c| (c.cap, &c.reason))
    }

    /// Validate structural integrity and invariants against `kotogram-scorecard/v1`.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema != SCORECARD_SCHEMA {
            return Err(ContractError::InvalidSchema {
                expected: SCORECARD_SCHEMA,
                actual: self.schema.clone(),
            });
        }
        if self.rows.len() != ALL_ROW_SPECS.len() {
            return Err(ContractError::InvalidScorecard {
                reason: format!(
                    "expected {} rows, got {}",
                    ALL_ROW_SPECS.len(),
                    self.rows.len()
                ),
            });
        }
        let mut seen = BTreeSet::new();
        let mut max_sum = 0.0_f64;
        for row in &self.rows {
            if !seen.insert(row.id) {
                return Err(ContractError::InvalidScorecard {
                    reason: format!("duplicate row id {}", row.id),
                });
            }
            let spec = ALL_ROW_SPECS
                .iter()
                .find(|s| s.id == row.id)
                .ok_or_else(|| ContractError::InvalidScorecard {
                    reason: format!("unknown row id {}", row.id),
                })?;
            if row.name != spec.name {
                return Err(ContractError::InvalidScorecard {
                    reason: format!(
                        "row {} name mismatch: expected {:?}, got {:?}",
                        row.id, spec.name, row.name
                    ),
                });
            }
            if row.max_points != spec.max_points {
                return Err(ContractError::InvalidScorecard {
                    reason: format!(
                        "row {} max_points mismatch: expected {}, got {}",
                        row.id, spec.max_points, row.max_points
                    ),
                });
            }
            if !row.earned_points.is_finite()
                || row.earned_points < 0.0
                || row.earned_points > row.max_points
            {
                return Err(ContractError::InvalidScorecard {
                    reason: format!(
                        "row {} earned_points {} out of range 0..={}",
                        row.id, row.earned_points, row.max_points
                    ),
                });
            }
            if (row.status == RowStatus::Unmeasured || row.stale) && row.earned_points != 0.0 {
                return Err(ContractError::InvalidScorecard {
                    reason: format!(
                        "row {} is unmeasured or stale but has non-zero earned_points {}",
                        row.id, row.earned_points
                    ),
                });
            }
            max_sum += row.max_points;
        }
        if (max_sum - 100.0).abs() > f64::EPSILON {
            return Err(ContractError::InvalidScorecard {
                reason: format!("max_points must sum to 100.0, got {max_sum}"),
            });
        }
        let mut expected = self.clone();
        expected.recompute();
        if !self.raw_total.is_finite()
            || !self.effective_total.is_finite()
            || (expected.raw_total - self.raw_total).abs() > 1e-9
            || (expected.effective_total - self.effective_total).abs() > 1e-9
            || expected.letter_grade != self.letter_grade
        {
            return Err(ContractError::InvalidScorecard {
                reason: format!(
                    "computed totals mismatch: expected raw={} eff={} grade={}, got raw={} eff={} grade={}",
                    expected.raw_total,
                    expected.effective_total,
                    expected.letter_grade,
                    self.raw_total,
                    self.effective_total,
                    self.letter_grade
                ),
            });
        }
        Ok(())
    }
}
