//! Virtual clock and realistic learner attendance schedules.
//!
//! Zero wall-clock reads anywhere in this module. All timestamps are monotonic
//! integer seconds since a synthetic epoch (`t = 0`).

use crate::rng::DetRng;

pub const SECONDS_PER_MIN: u64 = 60;
pub const SECONDS_PER_HOUR: u64 = 3_600;
pub const SECONDS_PER_DAY: u64 = 86_400;

/// Monotonic virtual clock with zero `SystemTime` access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualClock {
    now_secs: u64,
}

impl VirtualClock {
    pub fn new(start_secs: u64) -> Self {
        Self {
            now_secs: start_secs,
        }
    }

    pub fn now_secs(&self) -> u64 {
        self.now_secs
    }

    pub fn day_index(&self) -> u64 {
        self.now_secs / SECONDS_PER_DAY
    }

    /// Day 5 and 6 of every 7-day cycle are weekends (0 = Mon .. 6 = Sun).
    pub fn is_weekend(&self) -> bool {
        matches!(self.day_index() % 7, 5 | 6)
    }

    /// Advances the virtual clock strictly forward by `delta_secs`.
    pub fn advance(&mut self, delta_secs: u64) {
        self.now_secs = self.now_secs.saturating_add(delta_secs);
    }

    /// Jumps forward to `target_secs` if strictly greater than current time.
    pub fn advance_to(&mut self, target_secs: u64) {
        if target_secs > self.now_secs {
            self.now_secs = target_secs;
        }
    }
}

/// Attendance schedule pattern for a simulated learner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttendanceRegime {
    /// Consistent short 5-minute daily sessions.
    Regular5m,
    /// Skips or does tiny check-ins on weekdays, longer sessions on weekends.
    WeekendHeavy,
    /// Occasional marathon cram sessions followed by multi-day gaps.
    MarathonCram,
    /// Normal start, then a multi-day dropout gap before returning (or stopping).
    Dropout { gap_start_day: u64, gap_days: u64 },
    /// Realistic mix: 5m weekdays, weekend variance, rare cram, one dropout gap.
    MixedRealistic,
}

impl AttendanceRegime {
    pub fn as_str(&self) -> &'static str {
        match self {
            AttendanceRegime::Regular5m => "regular_5m",
            AttendanceRegime::WeekendHeavy => "weekend_heavy",
            AttendanceRegime::MarathonCram => "marathon_cram",
            AttendanceRegime::Dropout { .. } => "dropout",
            AttendanceRegime::MixedRealistic => "mixed_realistic",
        }
    }
}

/// A single scheduled study session window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StudySessionPlan {
    pub start_secs: u64,
    pub budget_secs: u64,
    pub is_cram: bool,
    pub is_weekend: bool,
    pub after_dropout_gap: bool,
}

/// Generates a deterministic sequence of study sessions respecting an attendance regime.
pub fn plan_sessions(
    regime: AttendanceRegime,
    total_days: u64,
    rng: &mut DetRng,
) -> Vec<StudySessionPlan> {
    let mut sessions = Vec::new();
    let mut day = 0u64;
    let mut prev_day = 0u64;
    let mut had_gap = false;

    while day < total_days {
        let weekday = day % 7;
        let is_weekend = matches!(weekday, 5 | 6);

        let (skip, budget_secs, is_cram, jump_days) = match regime {
            AttendanceRegime::Regular5m => (false, 5 * SECONDS_PER_MIN, false, 1),
            AttendanceRegime::WeekendHeavy => {
                if is_weekend {
                    (false, 25 * SECONDS_PER_MIN, false, 1)
                } else if rng.chance(0.55) {
                    (true, 0, false, 1)
                } else {
                    (false, 4 * SECONDS_PER_MIN, false, 1)
                }
            }
            AttendanceRegime::MarathonCram => {
                let cram_secs = 45 * SECONDS_PER_MIN + rng.gen_range(20) as u64 * SECONDS_PER_MIN;
                let rest = 3 + rng.gen_range(3) as u64;
                (false, cram_secs, true, rest)
            }
            AttendanceRegime::Dropout {
                gap_start_day,
                gap_days,
            } => {
                if day >= gap_start_day && day < gap_start_day.saturating_add(gap_days) {
                    had_gap = true;
                    (true, 0, false, gap_start_day.saturating_add(gap_days) - day)
                } else {
                    (false, 8 * SECONDS_PER_MIN, false, 1)
                }
            }
            AttendanceRegime::MixedRealistic => {
                if (10..16).contains(&day) {
                    had_gap = true;
                    (true, 0, false, 16 - day)
                } else if is_weekend {
                    if rng.chance(0.25) {
                        (true, 0, false, 1)
                    } else if rng.chance(0.30) {
                        (false, 35 * SECONDS_PER_MIN, true, 1)
                    } else {
                        (false, 15 * SECONDS_PER_MIN, false, 1)
                    }
                } else if rng.chance(0.20) {
                    (true, 0, false, 1)
                } else {
                    (false, 5 * SECONDS_PER_MIN, false, 1)
                }
            }
        };

        if !skip && budget_secs > 0 {
            let offset_secs = if is_weekend {
                10 * SECONDS_PER_HOUR
            } else {
                19 * SECONDS_PER_HOUR
            } + (rng.gen_range(120) as u64) * SECONDS_PER_MIN;
            let start_secs = day * SECONDS_PER_DAY + offset_secs;
            let after_dropout_gap = had_gap && (day.saturating_sub(prev_day) >= 4);
            sessions.push(StudySessionPlan {
                start_secs,
                budget_secs,
                is_cram,
                is_weekend,
                after_dropout_gap,
            });
            prev_day = day;
            if after_dropout_gap {
                had_gap = false;
            }
        }

        day = day.saturating_add(jump_days.max(1));
    }

    sessions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_5m_produces_daily_5m_sessions() {
        let mut rng = DetRng::new(7);
        let plan = plan_sessions(AttendanceRegime::Regular5m, 14, &mut rng);
        assert_eq!(plan.len(), 14);
        assert!(plan.iter().all(|s| s.budget_secs == 300));
        for w in plan.windows(2) {
            assert!(w[1].start_secs > w[0].start_secs);
        }
    }

    #[test]
    fn dropout_regime_leaves_gap_and_marks_return() {
        let mut rng = DetRng::new(11);
        let plan = plan_sessions(
            AttendanceRegime::Dropout {
                gap_start_day: 5,
                gap_days: 7,
            },
            20,
            &mut rng,
        );
        assert!(plan.iter().any(|s| s.after_dropout_gap));
        assert!(plan.iter().all(|s| {
            let d = s.start_secs / SECONDS_PER_DAY;
            !(5..12).contains(&d)
        }));
    }

    #[test]
    fn marathon_cram_has_cram_flags_and_gaps() {
        let mut rng = DetRng::new(13);
        let plan = plan_sessions(AttendanceRegime::MarathonCram, 21, &mut rng);
        assert!(plan.iter().all(|s| s.is_cram && s.budget_secs >= 45 * 60));
        assert!(plan.len() < 10);
    }
}
