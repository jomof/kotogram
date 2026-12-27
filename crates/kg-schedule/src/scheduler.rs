use fsrs::{
    DEFAULT_PARAMETERS, FSRS, FSRS6_DEFAULT_PARAMETERS, FSRSError, ItemState, ModelVersion,
    check_and_fill_parameters,
};

use crate::{
    ArmId, ClockTick, DEFAULT_T_MIN_SAME_DAY_SECS, ExpandingState, MemoryStateDto, Rating,
    SECONDS_PER_DAY, ScheduleError, ScheduleOutcome, SchedulerState,
};

/// Default desired retention for FSRS arms (`srs-scheduler.md` §2.1, `[prov]`).
pub const DEFAULT_DESIRED_RETENTION: f32 = 0.90;

/// Fixed expanding-interval ladder in days (`srs-scheduler.md` §2.1, `[prov]`).
pub const CONTROL_EXPANDING_INTERVALS_DAYS: [u32; 8] = [1, 3, 7, 16, 35, 75, 160, 365];

/// Re-probe cooldown after an `Again` lapse in [`ControlExpanding`] (`10 min`).
pub const CONTROL_LAPSE_COOLDOWN_SECS: i64 = 600;

/// Uniform deterministic interface over the three scheduler benchmark arms.
pub trait Scheduler {
    /// Identifier of this scheduler arm.
    fn arm_id(&self) -> ArmId;

    /// Advance memory state for `rating` after `elapsed_days` fractional days.
    fn schedule(
        &self,
        previous: Option<&SchedulerState>,
        rating: Rating,
        elapsed_days: f32,
        now: ClockTick,
    ) -> Result<ScheduleOutcome, ScheduleError>;

    /// Predicted retrievability after `elapsed_days` fractional days.
    fn current_retrievability(
        &self,
        state: &SchedulerState,
        elapsed_days: f32,
    ) -> Result<f32, ScheduleError>;

    /// Interval in days at which predicted retrievability equals `0.90`.
    fn s90(&self, state: &SchedulerState) -> Result<f32, ScheduleError>;

    /// Interval in days at which predicted retrievability equals `desired_retention`.
    fn next_interval_for_state(
        &self,
        state: &SchedulerState,
        desired_retention: f32,
    ) -> Result<f32, ScheduleError>;
}

/// Non-adaptive fixed expanding-interval control arm (`srs-scheduler.md` §2.1, Arm A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlExpanding {
    t_min_same_day_secs: i64,
}

impl Default for ControlExpanding {
    fn default() -> Self {
        Self {
            t_min_same_day_secs: DEFAULT_T_MIN_SAME_DAY_SECS,
        }
    }
}

impl ControlExpanding {
    /// Construct with the default `120 s [prov]` same-day cooldown floor.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct with an explicit non-negative same-day cooldown in seconds.
    pub fn with_cooldown(t_min_same_day_secs: i64) -> Result<Self, ScheduleError> {
        validate_cooldown(t_min_same_day_secs)?;
        Ok(Self {
            t_min_same_day_secs,
        })
    }

    fn ladder_days(box_index: u8) -> Result<f32, ScheduleError> {
        CONTROL_EXPANDING_INTERVALS_DAYS
            .get(box_index as usize)
            .copied()
            .map(|d| d as f32)
            .ok_or_else(|| ScheduleError::InvalidMemoryState {
                reason: format!(
                    "control box_index {} out of range 0..{}",
                    box_index,
                    CONTROL_EXPANDING_INTERVALS_DAYS.len()
                ),
            })
    }
}

impl Scheduler for ControlExpanding {
    fn arm_id(&self) -> ArmId {
        ArmId::ControlExpanding
    }

    fn schedule(
        &self,
        previous: Option<&SchedulerState>,
        rating: Rating,
        elapsed_days: f32,
        now: ClockTick,
    ) -> Result<ScheduleOutcome, ScheduleError> {
        let dt = sanitize_elapsed_days(elapsed_days)?;
        let prev = match previous {
            Some(state) => Some(state.as_expanding()?),
            None => None,
        };
        let max_box = (CONTROL_EXPANDING_INTERVALS_DAYS.len() - 1) as u8;

        let (next_state, interval_days) = match (prev, rating) {
            (None, Rating::Again) => (
                ExpandingState {
                    box_index: 0,
                    last_was_lapse: true,
                },
                (CONTROL_LAPSE_COOLDOWN_SECS as f64 / SECONDS_PER_DAY) as f32,
            ),
            (None, Rating::Hard | Rating::Good | Rating::Easy) => (
                ExpandingState {
                    box_index: 0,
                    last_was_lapse: false,
                },
                CONTROL_EXPANDING_INTERVALS_DAYS[0] as f32,
            ),
            (Some(st), Rating::Again) => {
                let _ = Self::ladder_days(st.box_index)?;
                let next_box = st.box_index.saturating_sub(2);
                (
                    ExpandingState {
                        box_index: next_box,
                        last_was_lapse: true,
                    },
                    (CONTROL_LAPSE_COOLDOWN_SECS as f64 / SECONDS_PER_DAY) as f32,
                )
            }
            (Some(st), Rating::Hard | Rating::Good | Rating::Easy) => {
                let current_days = Self::ladder_days(st.box_index)?;
                let next_box = if !st.last_was_lapse && dt >= 0.5 * current_days {
                    (st.box_index + 1).min(max_box)
                } else {
                    st.box_index
                };
                let next_days = Self::ladder_days(next_box)?;
                (
                    ExpandingState {
                        box_index: next_box,
                        last_was_lapse: false,
                    },
                    next_days,
                )
            }
        };

        let s90_days = Self::ladder_days(next_state.box_index)?;
        let (raw_due_at, next_eligible_at, cooldown_applied) =
            compute_due_timestamps(now, interval_days, self.t_min_same_day_secs);

        Ok(ScheduleOutcome {
            arm: ArmId::ControlExpanding,
            state: SchedulerState::ControlExpanding(next_state),
            interval_days,
            s90_days,
            raw_due_at,
            next_eligible_at,
            cooldown_applied,
        })
    }

    fn current_retrievability(
        &self,
        state: &SchedulerState,
        elapsed_days: f32,
    ) -> Result<f32, ScheduleError> {
        let dt = sanitize_elapsed_days(elapsed_days)?;
        let st = state.as_expanding()?;
        let ladder = Self::ladder_days(st.box_index)?;
        // Deterministic proxy anchored at R(ladder) = 0.90 for ordering only;
        // offline scoring fits empirical box-level curves on the training fold (§2.1).
        Ok(0.9_f32.powf(dt / ladder).clamp(0.0, 1.0))
    }

    fn s90(&self, state: &SchedulerState) -> Result<f32, ScheduleError> {
        let st = state.as_expanding()?;
        Self::ladder_days(st.box_index)
    }

    fn next_interval_for_state(
        &self,
        state: &SchedulerState,
        desired_retention: f32,
    ) -> Result<f32, ScheduleError> {
        validate_desired_retention(desired_retention)?;
        let st = state.as_expanding()?;
        let ladder = Self::ladder_days(st.box_index)?;
        Ok(ladder * (desired_retention.ln() / 0.9_f32.ln()).max(0.0))
    }
}

/// FSRS-6 (21-parameter; accepts 17/19/21 params) adapter pinned to `fsrs = "=7.0.0"`.
///
/// Upstream FSRS-6 rounds `delta_t` at `0.50 d` (`12 h`); this adapter preserves
/// that behavior faithfully for benchmarking (`srs-scheduler.md` §1.4).
#[derive(Debug, Clone)]
pub struct Fsrs6 {
    inner: FsrsEngine,
}

impl Default for Fsrs6 {
    fn default() -> Self {
        Self::new(DEFAULT_DESIRED_RETENTION).expect("default desired retention is valid")
    }
}

impl Fsrs6 {
    /// Construct an FSRS-6 adapter with `FSRS6_DEFAULT_PARAMETERS` (21 params).
    pub fn new(desired_retention: f32) -> Result<Self, ScheduleError> {
        Self::from_parameters(
            &FSRS6_DEFAULT_PARAMETERS,
            desired_retention,
            DEFAULT_T_MIN_SAME_DAY_SECS,
        )
    }

    /// Construct an FSRS-6 adapter with explicit parameters (`17`, `19`, or `21`).
    pub fn from_parameters(
        parameters: &[f32],
        desired_retention: f32,
        t_min_same_day_secs: i64,
    ) -> Result<Self, ScheduleError> {
        let inner = FsrsEngine::new_checked(
            parameters,
            ModelVersion::Fsrs6,
            desired_retention,
            t_min_same_day_secs,
        )?;
        Ok(Self { inner })
    }

    /// Read-only access to the configured `ModelVersion` (always `Fsrs6`).
    pub const fn version(&self) -> ModelVersion {
        self.inner.engine.version()
    }

    /// Return the configured desired retention.
    pub const fn desired_retention(&self) -> f32 {
        self.inner.desired_retention
    }

    pub(crate) fn inner_fsrs(&self) -> &FSRS {
        &self.inner.engine
    }

    /// Return the filled FSRS parameter vector used to construct this adapter.
    pub fn parameters(&self) -> &[f32] {
        &self.inner.parameters
    }
}

impl Scheduler for Fsrs6 {
    fn arm_id(&self) -> ArmId {
        ArmId::Fsrs6
    }

    fn schedule(
        &self,
        previous: Option<&SchedulerState>,
        rating: Rating,
        elapsed_days: f32,
        now: ClockTick,
    ) -> Result<ScheduleOutcome, ScheduleError> {
        self.inner
            .schedule(ArmId::Fsrs6, previous, rating, elapsed_days, now)
    }

    fn current_retrievability(
        &self,
        state: &SchedulerState,
        elapsed_days: f32,
    ) -> Result<f32, ScheduleError> {
        self.inner.current_retrievability(state, elapsed_days)
    }

    fn s90(&self, state: &SchedulerState) -> Result<f32, ScheduleError> {
        self.inner.s90(state)
    }

    fn next_interval_for_state(
        &self,
        state: &SchedulerState,
        desired_retention: f32,
    ) -> Result<f32, ScheduleError> {
        self.inner.next_interval_for_state(state, desired_retention)
    }
}

/// FSRS-7 (34-parameter dual-stability) adapter pinned to `fsrs = "=7.0.0"`.
#[derive(Debug, Clone)]
pub struct Fsrs7 {
    inner: FsrsEngine,
}

impl Default for Fsrs7 {
    fn default() -> Self {
        Self::new(DEFAULT_DESIRED_RETENTION).expect("default desired retention is valid")
    }
}

impl Fsrs7 {
    /// Construct an FSRS-7 adapter with `DEFAULT_PARAMETERS` (34 params).
    pub fn new(desired_retention: f32) -> Result<Self, ScheduleError> {
        Self::from_parameters(
            &DEFAULT_PARAMETERS,
            desired_retention,
            DEFAULT_T_MIN_SAME_DAY_SECS,
        )
    }

    /// Construct an FSRS-7 adapter with explicit 34-element parameters.
    ///
    /// Rejects empty slices so callers cannot accidentally rely on upstream's
    /// implicit `FSRS::new(&[]) -> Fsrs7` fallback; call [`Fsrs7::new`] for defaults.
    pub fn from_parameters(
        parameters: &[f32],
        desired_retention: f32,
        t_min_same_day_secs: i64,
    ) -> Result<Self, ScheduleError> {
        if parameters.is_empty() {
            return Err(ScheduleError::InvalidParameters {
                len: 0,
                reason: "pass Fsrs7::new() for defaults or an explicit 34-param slice".to_string(),
            });
        }
        let inner = FsrsEngine::new_checked(
            parameters,
            ModelVersion::Fsrs7,
            desired_retention,
            t_min_same_day_secs,
        )?;
        Ok(Self { inner })
    }

    /// Read-only access to the configured `ModelVersion` (always `Fsrs7`).
    pub const fn version(&self) -> ModelVersion {
        self.inner.engine.version()
    }

    /// Return the configured desired retention.
    pub const fn desired_retention(&self) -> f32 {
        self.inner.desired_retention
    }

    pub(crate) fn inner_fsrs(&self) -> &FSRS {
        &self.inner.engine
    }

    /// Return the filled FSRS parameter vector used to construct this adapter.
    pub fn parameters(&self) -> &[f32] {
        &self.inner.parameters
    }
}

impl Scheduler for Fsrs7 {
    fn arm_id(&self) -> ArmId {
        ArmId::Fsrs7
    }

    fn schedule(
        &self,
        previous: Option<&SchedulerState>,
        rating: Rating,
        elapsed_days: f32,
        now: ClockTick,
    ) -> Result<ScheduleOutcome, ScheduleError> {
        self.inner
            .schedule(ArmId::Fsrs7, previous, rating, elapsed_days, now)
    }

    fn current_retrievability(
        &self,
        state: &SchedulerState,
        elapsed_days: f32,
    ) -> Result<f32, ScheduleError> {
        self.inner.current_retrievability(state, elapsed_days)
    }

    fn s90(&self, state: &SchedulerState) -> Result<f32, ScheduleError> {
        self.inner.s90(state)
    }

    fn next_interval_for_state(
        &self,
        state: &SchedulerState,
        desired_retention: f32,
    ) -> Result<f32, ScheduleError> {
        self.inner.next_interval_for_state(state, desired_retention)
    }
}

/// Version-dispatched FSRS adapter matching `fsrs 7.0.0`'s accepted parameter counts
/// (`0`/`34` -> FSRS-7; `17`/`19`/`21` -> FSRS-6; all other lengths rejected).
#[derive(Debug, Clone)]
pub enum FsrsScheduler {
    V6(Fsrs6),
    V7(Fsrs7),
}

impl FsrsScheduler {
    /// Dispatch from a parameter slice following `srs-scheduler.md` §1.3 & §9.1.
    pub fn from_parameters(
        parameters: &[f32],
        desired_retention: f32,
        t_min_same_day_secs: i64,
    ) -> Result<Self, ScheduleError> {
        validate_desired_retention(desired_retention)?;
        validate_cooldown(t_min_same_day_secs)?;
        let engine = build_fsrs(parameters)?;
        let filled = check_and_fill_parameters(parameters).map_err(map_fsrs_error)?;
        let version = engine.version();
        let inner = FsrsEngine {
            engine,
            parameters: filled,
            version,
            desired_retention,
            t_min_same_day_secs,
        };
        match version {
            ModelVersion::Fsrs6 => Ok(Self::V6(Fsrs6 { inner })),
            ModelVersion::Fsrs7 => Ok(Self::V7(Fsrs7 { inner })),
        }
    }

    pub const fn version(&self) -> ModelVersion {
        match self {
            Self::V6(s) => s.version(),
            Self::V7(s) => s.version(),
        }
    }
}

impl Scheduler for FsrsScheduler {
    fn arm_id(&self) -> ArmId {
        match self {
            Self::V6(s) => s.arm_id(),
            Self::V7(s) => s.arm_id(),
        }
    }

    fn schedule(
        &self,
        previous: Option<&SchedulerState>,
        rating: Rating,
        elapsed_days: f32,
        now: ClockTick,
    ) -> Result<ScheduleOutcome, ScheduleError> {
        match self {
            Self::V6(s) => s.schedule(previous, rating, elapsed_days, now),
            Self::V7(s) => s.schedule(previous, rating, elapsed_days, now),
        }
    }

    fn current_retrievability(
        &self,
        state: &SchedulerState,
        elapsed_days: f32,
    ) -> Result<f32, ScheduleError> {
        match self {
            Self::V6(s) => s.current_retrievability(state, elapsed_days),
            Self::V7(s) => s.current_retrievability(state, elapsed_days),
        }
    }

    fn s90(&self, state: &SchedulerState) -> Result<f32, ScheduleError> {
        match self {
            Self::V6(s) => s.s90(state),
            Self::V7(s) => s.s90(state),
        }
    }

    fn next_interval_for_state(
        &self,
        state: &SchedulerState,
        desired_retention: f32,
    ) -> Result<f32, ScheduleError> {
        match self {
            Self::V6(s) => s.next_interval_for_state(state, desired_retention),
            Self::V7(s) => s.next_interval_for_state(state, desired_retention),
        }
    }
}

#[derive(Debug, Clone)]
struct FsrsEngine {
    engine: FSRS,
    parameters: Vec<f32>,
    version: ModelVersion,
    desired_retention: f32,
    t_min_same_day_secs: i64,
}

impl FsrsEngine {
    fn new_checked(
        parameters: &[f32],
        expected_version: ModelVersion,
        desired_retention: f32,
        t_min_same_day_secs: i64,
    ) -> Result<Self, ScheduleError> {
        validate_desired_retention(desired_retention)?;
        validate_cooldown(t_min_same_day_secs)?;
        let engine = build_fsrs(parameters)?;
        let filled = check_and_fill_parameters(parameters).map_err(map_fsrs_error)?;
        let actual = engine.version();
        if actual != expected_version {
            return Err(ScheduleError::VersionMismatch {
                expected: crate::types::version_to_u8(expected_version),
                actual: crate::types::version_to_u8(actual),
            });
        }
        Ok(Self {
            engine,
            parameters: filled,
            version: actual,
            desired_retention,
            t_min_same_day_secs,
        })
    }

    fn schedule(
        &self,
        arm: ArmId,
        previous: Option<&SchedulerState>,
        rating: Rating,
        elapsed_days: f32,
        now: ClockTick,
    ) -> Result<ScheduleOutcome, ScheduleError> {
        let dt = sanitize_elapsed_days(elapsed_days)?;
        let prev_mem = match previous {
            Some(state) => Some(state.as_fsrs()?.to_memory_state(self.version)?),
            None => None,
        };
        let effective_dt = if prev_mem.is_some() { dt } else { 0.0 };

        // Guard: always pass fractional `f32` days; never call `FSRS::next_states(..., u32)`.
        let next_states = self
            .engine
            .next_states_with_elapsed_days(prev_mem, self.desired_retention, effective_dt)
            .map_err(map_fsrs_error)?;

        let chosen: ItemState = match rating {
            Rating::Again => next_states.again,
            Rating::Hard => next_states.hard,
            Rating::Good => next_states.good,
            Rating::Easy => next_states.easy,
        };

        let dto = MemoryStateDto::from_memory_state(self.version, chosen.memory)?;
        // Guard: always use `s90` and `next_interval_for_state` (never raw `stability`
        // or the scalar `FSRS::next_interval` overload that fabricates `D=5, Sf=S`).
        let interval_days = self
            .engine
            .next_interval_for_state(chosen.memory, self.desired_retention);
        let s90_days = self.engine.s90(chosen.memory);
        let (raw_due_at, next_eligible_at, cooldown_applied) =
            compute_due_timestamps(now, interval_days, self.t_min_same_day_secs);

        Ok(ScheduleOutcome {
            arm,
            state: SchedulerState::Fsrs(dto),
            interval_days,
            s90_days,
            raw_due_at,
            next_eligible_at,
            cooldown_applied,
        })
    }

    fn current_retrievability(
        &self,
        state: &SchedulerState,
        elapsed_days: f32,
    ) -> Result<f32, ScheduleError> {
        let dt = sanitize_elapsed_days(elapsed_days)?;
        let mem = state.as_fsrs()?.to_memory_state(self.version)?;
        // Guard: always call the method `FSRS::current_retrievability`, never the free function.
        Ok(self.engine.current_retrievability(mem, dt))
    }

    fn s90(&self, state: &SchedulerState) -> Result<f32, ScheduleError> {
        let mem = state.as_fsrs()?.to_memory_state(self.version)?;
        Ok(self.engine.s90(mem))
    }

    fn next_interval_for_state(
        &self,
        state: &SchedulerState,
        desired_retention: f32,
    ) -> Result<f32, ScheduleError> {
        validate_desired_retention(desired_retention)?;
        let mem = state.as_fsrs()?.to_memory_state(self.version)?;
        Ok(self.engine.next_interval_for_state(mem, desired_retention))
    }
}

fn build_fsrs(parameters: &[f32]) -> Result<FSRS, ScheduleError> {
    if parameters.iter().any(|p| !p.is_finite()) {
        return Err(ScheduleError::InvalidParameters {
            len: parameters.len(),
            reason: "all parameters must be finite".to_string(),
        });
    }
    FSRS::new(parameters).map_err(|err| match err {
        FSRSError::InvalidParameters => ScheduleError::InvalidParameters {
            len: parameters.len(),
            reason: "accepted parameter counts are 0, 17, 19, 21, or 34".to_string(),
        },
        other => map_fsrs_error(other),
    })
}

fn validate_desired_retention(dr: f32) -> Result<(), ScheduleError> {
    if dr.is_finite() && dr > 0.0 && dr < 1.0 {
        Ok(())
    } else {
        Err(ScheduleError::InvalidDesiredRetention { value: dr })
    }
}

fn validate_cooldown(seconds: i64) -> Result<(), ScheduleError> {
    if seconds >= 0 {
        Ok(())
    } else {
        Err(ScheduleError::InvalidCooldown { seconds })
    }
}

fn sanitize_elapsed_days(elapsed_days: f32) -> Result<f32, ScheduleError> {
    if !elapsed_days.is_finite() {
        return Err(ScheduleError::InvalidMemoryState {
            reason: format!("elapsed_days must be finite, got {elapsed_days}"),
        });
    }
    Ok(elapsed_days.max(0.0))
}

fn compute_due_timestamps(
    now: ClockTick,
    interval_days: f32,
    t_min_same_day_secs: i64,
) -> (ClockTick, ClockTick, bool) {
    let raw_secs = (interval_days.max(0.0) as f64 * SECONDS_PER_DAY).round() as i64;
    let raw_due_at = now.add_secs(raw_secs);
    let floor_at = now.add_secs(t_min_same_day_secs);
    if raw_due_at < floor_at {
        (raw_due_at, floor_at, true)
    } else {
        (raw_due_at, raw_due_at, false)
    }
}

fn map_fsrs_error(err: FSRSError) -> ScheduleError {
    ScheduleError::FsrsEngine {
        detail: format!("{err:?}"),
    }
}
