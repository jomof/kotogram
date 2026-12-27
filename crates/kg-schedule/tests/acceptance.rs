//! Integration and acceptance tests for `kg-schedule`.
//!
//! All test fixtures in this file are `symbolic_fixture` data (0 rubric points)
//! using opaque `sym.*` identifiers with zero learner-facing prose.
//!
//! Reference vectors are grounded in `docs/spec/srs-scheduler.md` §1.5 and
//! `scratch/learning/fsrs-7.0.0-vectors.txt` (`fsrs = "=7.0.0"`).

// Preserve verbatim decimal precision from `fsrs-7.0.0-vectors.txt` reference tables.
#![allow(clippy::excessive_precision)]

use fsrs::{
    DEFAULT_PARAMETERS, FSRS, FSRS6_DEFAULT_PARAMETERS, FSRSItem, FSRSReview, ModelVersion,
};
use kg_schedule::{
    ActiveLp, ArmId, CONTROL_EXPANDING_INTERVALS_DAYS, CONTROL_LAPSE_COOLDOWN_SECS, CandidateNewLp,
    ClockTick, ConsolidationReason, ControlExpanding, DEFAULT_DESIRED_RETENTION,
    DEFAULT_T_MIN_SAME_DAY_SECS, DebtBudget, DebtDampingConfig, DueDebtItem, EvidenceEvent,
    EvidenceIngestor, EvidenceKind, Fsrs6, Fsrs7, FsrsScheduler, IngestionOutcome, LpMacroKind,
    MemoryStateDto, MisconfigurationReason, Rating, SECONDS_PER_DAY, ScheduleError,
    ScheduledAction, Scheduler, SchedulerState, SelectionInput, SelectorConfig, TailFairnessCursor,
    project_7d_debt_minutes, select_action,
};

const FIXTURE_KIND: &str = "symbolic_fixture";
const FIXTURE_RUBRIC_POINTS: u32 = 0;

/// Relative tolerance for `f32` `libm` outputs (`srs-scheduler.md` §1.5).
const REL_TOL: f32 = 1e-5;
/// Relative tolerance for FSRS-7 Newton-solved `interval` and `s90` (`§1.5`).
const NEWTON_REL_TOL: f32 = 1e-4;

fn assert_rel_close(label: &str, actual: f32, expected: f32, rel_tol: f32) {
    assert_eq!(FIXTURE_KIND, "symbolic_fixture");
    assert_eq!(FIXTURE_RUBRIC_POINTS, 0);
    let scale = expected.abs().max(1e-7);
    let diff = (actual - expected).abs();
    assert!(
        diff <= scale * rel_tol + 1e-7,
        "{label}: actual={actual:.9}, expected={expected:.9}, diff={diff:.3e}, rel_tol={rel_tol:.1e}"
    );
}

#[test]
fn fsrs_version_dispatch_and_parameter_validation() {
    let f6_default = Fsrs6::new(DEFAULT_DESIRED_RETENTION).unwrap();
    assert_eq!(f6_default.version(), ModelVersion::Fsrs6);
    assert_eq!(f6_default.arm_id(), ArmId::Fsrs6);

    let f7_default = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    assert_eq!(f7_default.version(), ModelVersion::Fsrs7);
    assert_eq!(f7_default.arm_id(), ArmId::Fsrs7);

    // Typed constructors reject mismatched or empty parameter slices.
    assert!(matches!(
        Fsrs6::from_parameters(&[], 0.9, 120),
        Err(ScheduleError::VersionMismatch {
            expected: 6,
            actual: 7
        })
    ));
    assert!(matches!(
        Fsrs6::from_parameters(&DEFAULT_PARAMETERS, 0.9, 120),
        Err(ScheduleError::VersionMismatch {
            expected: 6,
            actual: 7
        })
    ));
    assert!(matches!(
        Fsrs7::from_parameters(&[], 0.9, 120),
        Err(ScheduleError::InvalidParameters { len: 0, .. })
    ));
    assert!(matches!(
        Fsrs7::from_parameters(&FSRS6_DEFAULT_PARAMETERS, 0.9, 120),
        Err(ScheduleError::VersionMismatch {
            expected: 7,
            actual: 6
        })
    ));

    // Dispatched constructor matches `fsrs 7.0.0` accepted lengths: 0/34 -> v7, 17/19/21 -> v6.
    assert_eq!(
        FsrsScheduler::from_parameters(&[], 0.9, 120)
            .unwrap()
            .version(),
        ModelVersion::Fsrs7
    );
    assert_eq!(
        FsrsScheduler::from_parameters(&DEFAULT_PARAMETERS, 0.9, 120)
            .unwrap()
            .version(),
        ModelVersion::Fsrs7
    );
    for len in [17_usize, 19, 21] {
        let dispatched =
            FsrsScheduler::from_parameters(&FSRS6_DEFAULT_PARAMETERS[..len], 0.9, 120).unwrap();
        assert_eq!(dispatched.version(), ModelVersion::Fsrs6, "len={len}");
    }

    for bad_len in [1_usize, 16, 18, 20, 22, 33, 35] {
        let params = vec![0.5_f32; bad_len];
        assert!(
            matches!(
                FsrsScheduler::from_parameters(&params, 0.9, 120),
                Err(ScheduleError::InvalidParameters { len, .. }) if len == bad_len
            ),
            "expected InvalidParameters for len={bad_len}"
        );
    }

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut p7 = DEFAULT_PARAMETERS;
        p7[5] = bad_val;
        assert!(matches!(
            Fsrs7::from_parameters(&p7, 0.9, 120),
            Err(ScheduleError::InvalidParameters { len: 34, .. })
        ));
        let mut p6 = FSRS6_DEFAULT_PARAMETERS;
        p6[3] = bad_val;
        assert!(matches!(
            Fsrs6::from_parameters(&p6, 0.9, 120),
            Err(ScheduleError::InvalidParameters { len: 21, .. })
        ));
    }

    for bad_dr in [0.0_f32, 1.0, -0.1, 1.2, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            Fsrs7::new(bad_dr),
            Err(ScheduleError::InvalidDesiredRetention { .. })
        ));
    }

    assert!(matches!(
        Fsrs7::from_parameters(&DEFAULT_PARAMETERS, 0.9, -1),
        Err(ScheduleError::InvalidCooldown { seconds: -1 })
    ));
}

#[test]
fn fsrs_reference_vectors_table_v1_initial() {
    let f6 = Fsrs6::new(0.9).unwrap();
    let f7 = Fsrs7::new(0.9).unwrap();
    let t0 = ClockTick::from_secs(1_700_000_000);

    let v6_cases = [
        (
            Rating::Again,
            0.2120000,
            6.4133000,
            0.2120000,
            0.21200000,
            1.0000000,
        ),
        (
            Rating::Hard,
            1.2931000,
            5.1121707,
            1.2931000,
            1.29310000,
            0.9166697,
        ),
        (
            Rating::Good,
            2.3065000,
            2.1181040,
            2.3065000,
            2.30649996,
            0.9094932,
        ),
        (
            Rating::Easy,
            8.2955999,
            1.0000000,
            8.2955999,
            8.29559994,
            0.9024733,
        ),
    ];
    for (rating, s, d, sf, ivl, r_ivl) in v6_cases {
        let out = f6.schedule(None, rating, 0.0, t0).unwrap();
        let dto = out.state.as_fsrs().unwrap();
        assert_rel_close("v6 init S", dto.raw_stability(), s, REL_TOL);
        assert_rel_close("v6 init D", dto.difficulty(), d, REL_TOL);
        assert_rel_close("v6 init Sf", dto.stability_fast(), sf, REL_TOL);
        assert_rel_close("v6 init ivl", out.interval_days, ivl, REL_TOL);
        assert_rel_close("v6 init s90", out.s90_days, ivl, REL_TOL);
        let r = f6
            .current_retrievability(&out.state, out.interval_days)
            .unwrap();
        assert_rel_close("v6 init R(ivl)", r, r_ivl, REL_TOL);
        assert!(!out.cooldown_applied);
    }

    let v7_cases = [
        (
            Rating::Again,
            0.1104000,
            6.1686001,
            0.0883200,
            0.00003828,
            0.9000000,
            true,
        ),
        (
            Rating::Hard,
            2.2395000,
            5.2612782,
            1.7916001,
            0.59745979,
            0.9000000,
            false,
        ),
        (
            Rating::Good,
            3.9221001,
            3.5307243,
            3.1376801,
            4.77772474,
            0.9000000,
            false,
        ),
        (
            Rating::Easy,
            11.7840996,
            1.0000000,
            9.4272795,
            53.86939240,
            0.9000000,
            false,
        ),
    ];
    for (rating, s, d, sf, ivl, r_ivl, expect_cooldown) in v7_cases {
        let out = f7.schedule(None, rating, 0.0, t0).unwrap();
        let dto = out.state.as_fsrs().unwrap();
        assert_rel_close("v7 init S", dto.raw_stability(), s, REL_TOL);
        assert_rel_close("v7 init D", dto.difficulty(), d, REL_TOL);
        assert_rel_close("v7 init Sf", dto.stability_fast(), sf, REL_TOL);
        assert_rel_close("v7 init ivl", out.interval_days, ivl, NEWTON_REL_TOL);
        assert_rel_close("v7 init s90", out.s90_days, ivl, NEWTON_REL_TOL);
        assert_eq!(out.cooldown_applied, expect_cooldown, "rating={rating:?}");
        if expect_cooldown {
            assert_eq!(out.raw_due_at, t0.add_secs(3));
            assert_eq!(
                out.next_eligible_at,
                t0.add_secs(DEFAULT_T_MIN_SAME_DAY_SECS)
            );
        }
        let r = f7
            .current_retrievability(&out.state, out.interval_days)
            .unwrap();
        assert_rel_close("v7 init R(ivl)", r, r_ivl, NEWTON_REL_TOL);
    }

    // FSRS-7 s90 diverges sharply from raw `state.stability` on Easy (53.87 d vs 11.78).
    let easy = f7.schedule(None, Rating::Easy, 0.0, t0).unwrap();
    let easy_dto = easy.state.as_fsrs().unwrap();
    assert!((easy.s90_days - easy_dto.raw_stability()).abs() > 40.0);
}

#[test]
fn fsrs_reference_vectors_table_v2_same_day_good_and_v3_again() {
    let f6 = Fsrs6::new(0.9).unwrap();
    let f7 = Fsrs7::new(0.9).unwrap();
    let t0 = ClockTick::from_secs(1_000_000);

    let init_good_6 = f6.schedule(None, Rating::Good, 0.0, t0).unwrap();
    let init_good_7 = f7.schedule(None, Rating::Good, 0.0, t0).unwrap();

    // Table V2 (elapsed_secs exact in seconds matching fsrs-7.0.0-vectors.txt).
    let v2_secs: [(i64, f32, f32, f32, f32, f32, f32); 8] = [
        (
            0, 1.0000000, 2.3065000, 0.9999900, 3.9227545, 3.1376801, 4.84079742,
        ),
        (
            600,
            1.0000000,
            2.3065000,
            0.9734485,
            5.6914878,
            32.2381744,
            10.07141495,
        ),
        (
            3_600,
            1.0000000,
            2.3065000,
            0.9622008,
            6.4608445,
            62.6171799,
            12.52735615,
        ),
        (
            21_600,
            1.0000000,
            2.3065000,
            0.9511589,
            7.2278428,
            101.8681488,
            14.99550629,
        ),
        (
            42_336,
            1.0000000,
            2.3065000,
            0.9455931,
            7.6189294,
            118.0870590,
            16.20695114,
        ),
        (
            43_200,
            0.9468475,
            7.3153000,
            0.9453981,
            7.6326818,
            118.5821228,
            16.24898720,
        ),
        (
            44_064,
            0.9468475,
            7.3153000,
            0.9452050,
            7.6463051,
            119.0677567,
            16.29058266,
        ),
        (
            86_400,
            0.9468475,
            7.3153000,
            0.9371998,
            8.2143927,
            135.7699432,
            18.00463676,
        ),
    ];

    for (secs, r6, s6, r7, s7, sf7, ivl7) in v2_secs {
        let now = t0.add_secs(secs);
        let dt = now.elapsed_days_since(t0);
        assert_rel_close(
            "v6 R",
            f6.current_retrievability(&init_good_6.state, dt).unwrap(),
            r6,
            REL_TOL,
        );
        let out6 = f6
            .schedule(Some(&init_good_6.state), Rating::Good, dt, now)
            .unwrap();
        assert_rel_close(
            "v6 S",
            out6.state.as_fsrs().unwrap().raw_stability(),
            s6,
            REL_TOL,
        );
        assert_rel_close("v6 ivl", out6.interval_days, s6, REL_TOL);

        assert_rel_close(
            "v7 R",
            f7.current_retrievability(&init_good_7.state, dt).unwrap(),
            r7,
            REL_TOL,
        );
        let out7 = f7
            .schedule(Some(&init_good_7.state), Rating::Good, dt, now)
            .unwrap();
        let dto7 = out7.state.as_fsrs().unwrap();
        assert_rel_close("v7 S", dto7.raw_stability(), s7, REL_TOL);
        assert_rel_close("v7 Sf", dto7.stability_fast(), sf7, REL_TOL);
        assert_rel_close("v7 ivl", out7.interval_days, ivl7, NEWTON_REL_TOL);
    }

    // Table V3 after initial Again at 10 min and 1 d on FSRS-7 and FSRS-6.
    let init_again_6 = f6.schedule(None, Rating::Again, 0.0, t0).unwrap();
    let init_again_7 = f7.schedule(None, Rating::Again, 0.0, t0).unwrap();
    let dt_10m = t0.add_secs(600).elapsed_days_since(t0);
    let dt_1d = t0.add_secs(86_400).elapsed_days_since(t0);

    assert_rel_close(
        "v7 again->good 10m ivl",
        f7.schedule(
            Some(&init_again_7.state),
            Rating::Good,
            dt_10m,
            t0.add_secs(600),
        )
        .unwrap()
        .interval_days,
        0.049599,
        NEWTON_REL_TOL,
    );
    assert_rel_close(
        "v7 again->again 10m S",
        f7.schedule(
            Some(&init_again_7.state),
            Rating::Again,
            dt_10m,
            t0.add_secs(600),
        )
        .unwrap()
        .state
        .as_fsrs()
        .unwrap()
        .raw_stability(),
        0.0577006,
        REL_TOL,
    );
    assert_rel_close(
        "v6 again->good 1d ivl",
        f6.schedule(
            Some(&init_again_6.state),
            Rating::Good,
            dt_1d,
            t0.add_secs(86_400),
        )
        .unwrap()
        .interval_days,
        1.8867881,
        REL_TOL,
    );
}

#[test]
fn fsrs_reference_vectors_table_v4_multi_step_and_memory_state_parity() {
    let f6 = Fsrs6::new(0.9).unwrap();
    let f7 = Fsrs7::new(0.9).unwrap();
    let raw6 = FSRS::new(&FSRS6_DEFAULT_PARAMETERS).unwrap();
    let raw7 = FSRS::new(&DEFAULT_PARAMETERS).unwrap();

    struct StepVector {
        rating: Rating,
        dt_secs: i64,
        s6: f32,
        d6: f32,
        ivl6: f32,
        s7: f32,
        d7: f32,
        sf7: f32,
        ivl7: f32,
    }

    let sequence = [
        StepVector {
            rating: Rating::Good,
            dt_secs: 0,
            s6: 2.3065000,
            d6: 2.1181040,
            ivl6: 2.3065000,
            s7: 3.9221001,
            d7: 3.5307243,
            sf7: 3.1376801,
            ivl7: 4.7777247,
        },
        StepVector {
            rating: Rating::Good,
            dt_secs: 600,
            s6: 2.3065000,
            d6: 2.1112142,
            ivl6: 2.3065000,
            s7: 5.6914878,
            d7: 3.4977171,
            sf7: 32.2381744,
            ivl7: 10.0714149,
        },
        StepVector {
            rating: Rating::Good,
            dt_secs: 4 * 86_400,
            s6: 16.1880360,
            d6: 2.1043313,
            ivl6: 16.1880360,
            s7: 12.5126772,
            d7: 3.4650400,
            sf7: 267.5386963,
            ivl7: 31.7436390,
        },
        StepVector {
            rating: Rating::Again,
            dt_secs: 14 * 86_400,
            s6: 1.8294067,
            d6: 7.3899755,
            ivl6: 1.8294067,
            s7: 2.7935991,
            d7: 8.9024477,
            sf7: 0.9455793,
            ivl7: 0.0562817,
        },
        StepVector {
            rating: Rating::Good,
            dt_secs: 86_400,
            s6: 3.8598566,
            d6: 7.3778138,
            ivl6: 3.8598566,
            s7: 5.1302729,
            d7: 8.8157234,
            sf7: 31.7445488,
            ivl7: 1.2491118,
        },
    ];

    let mut state6: Option<SchedulerState> = None;
    let mut state7: Option<SchedulerState> = None;
    let mut now = ClockTick::from_secs(1_700_000_000);
    let mut reviews = Vec::new();

    for step in sequence {
        let StepVector {
            rating,
            dt_secs,
            s6,
            d6,
            ivl6,
            s7,
            d7,
            sf7,
            ivl7,
        } = step;
        let prev = now;
        now = now.add_secs(dt_secs);
        let dt = now.elapsed_days_since(prev);
        reviews.push(FSRSReview {
            rating: rating.as_u32(),
            delta_t: dt,
        });

        let out6 = f6.schedule(state6.as_ref(), rating, dt, now).unwrap();
        let dto6 = out6.state.as_fsrs().unwrap();
        assert_rel_close("seq v6 S", dto6.raw_stability(), s6, REL_TOL);
        assert_rel_close("seq v6 D", dto6.difficulty(), d6, REL_TOL);
        assert_rel_close("seq v6 ivl", out6.interval_days, ivl6, REL_TOL);
        assert_rel_close("seq v6 s90", out6.s90_days, ivl6, REL_TOL);

        let batch6 = raw6
            .memory_state(
                FSRSItem {
                    reviews: reviews.clone(),
                },
                None,
            )
            .unwrap();
        assert_eq!(dto6.raw_stability(), batch6.stability);
        assert_eq!(dto6.difficulty(), batch6.difficulty);
        assert_eq!(dto6.stability_fast(), batch6.stability_fast);
        state6 = Some(out6.state);

        let out7 = f7.schedule(state7.as_ref(), rating, dt, now).unwrap();
        let dto7 = out7.state.as_fsrs().unwrap();
        assert_rel_close("seq v7 S", dto7.raw_stability(), s7, REL_TOL);
        assert_rel_close("seq v7 D", dto7.difficulty(), d7, REL_TOL);
        assert_rel_close("seq v7 Sf", dto7.stability_fast(), sf7, REL_TOL);
        assert_rel_close("seq v7 ivl", out7.interval_days, ivl7, NEWTON_REL_TOL);
        assert_rel_close("seq v7 s90", out7.s90_days, ivl7, NEWTON_REL_TOL);

        let batch7 = raw7
            .memory_state(
                FSRSItem {
                    reviews: reviews.clone(),
                },
                None,
            )
            .unwrap();
        assert_eq!(dto7.raw_stability(), batch7.stability);
        assert_eq!(dto7.difficulty(), batch7.difficulty);
        assert_eq!(dto7.stability_fast(), batch7.stability_fast);
        state7 = Some(out7.state);
    }
}

#[test]
fn fsrs_dr_grid_and_api_trap_guards() {
    let f6 = Fsrs6::new(0.9).unwrap();
    let f7 = Fsrs7::new(0.9).unwrap();
    let raw7 = FSRS::new(&DEFAULT_PARAMETERS).unwrap();
    let t0 = ClockTick::from_secs(0);

    let init6 = f6.schedule(None, Rating::Good, 0.0, t0).unwrap();
    let init7 = f7.schedule(None, Rating::Good, 0.0, t0).unwrap();

    // Table V5 desired-retention grid.
    let grid = [
        (0.80_f32, 7.6482568, 37.6252213),
        (0.85, 4.3971691, 15.0174341),
        (0.90, 2.3065000, 4.7777247),
        (0.95, 0.9285016, 0.2922712),
    ];
    for (dr, exp6, exp7) in grid {
        assert_rel_close(
            "v6 DR grid",
            f6.next_interval_for_state(&init6.state, dr).unwrap(),
            exp6,
            REL_TOL,
        );
        assert_rel_close(
            "v7 DR grid",
            f7.next_interval_for_state(&init7.state, dr).unwrap(),
            exp7,
            NEWTON_REL_TOL,
        );
    }

    // Same-day 0.5 d non-truncation guard: `u32` truncation would return ~4.84 d
    // instead of ~16.25 d.
    let t_half = t0.add_secs(43_200);
    let mut ingestor = EvidenceIngestor::new();
    ingestor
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
    let second = ingestor
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.2".to_string(),
                lp_id: "sym.lp.a".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t_half,
            },
        )
        .unwrap();

    let IngestionOutcome::Updated {
        outcome,
        elapsed_days,
        ..
    } = second
    else {
        panic!("expected Updated outcome, got {second:?}");
    };
    assert_rel_close("elapsed_days 0.5d", elapsed_days, 0.5, 1e-6);
    assert_rel_close(
        "v7 f32(0.5) ivl",
        outcome.interval_days,
        16.2489872,
        NEWTON_REL_TOL,
    );

    let init7_mem = init7
        .state
        .as_fsrs()
        .unwrap()
        .to_memory_state(ModelVersion::Fsrs7)
        .unwrap();
    let truncated_u32 = raw7.next_states(Some(init7_mem), 0.9, 0_u32).unwrap().good;
    assert_rel_close(
        "u32(0) trap ivl",
        truncated_u32.interval,
        4.8407974,
        NEWTON_REL_TOL,
    );
    assert!((outcome.interval_days - truncated_u32.interval).abs() > 11.0);

    // Scalar `next_interval` overload trap (~2.68 d vs ~4.78 d).
    let scalar_trap = raw7.next_interval(Some(init7_mem.stability), 0.9, 3);
    assert_rel_close("scalar trap ivl", scalar_trap, 2.6827672, NEWTON_REL_TOL);
    assert_rel_close(
        "s90 guard ivl",
        init7.interval_days,
        4.7777247,
        NEWTON_REL_TOL,
    );
    assert!((init7.interval_days - scalar_trap).abs() > 2.0);

    // Method `current_retrievability` vs free function `fsrs::current_retrievability` trap.
    let dt_10m = t0.add_secs(600).elapsed_days_since(t0);
    let r_method_v7 = f7.current_retrievability(&init7.state, dt_10m).unwrap();
    let r_free_v6 = fsrs::current_retrievability(init7_mem, dt_10m, fsrs::FSRS6_DEFAULT_DECAY);
    assert_rel_close("v7 method R(10m)", r_method_v7, 0.9734485, REL_TOL);
    assert_rel_close("free fn R(10m)", r_free_v6, 0.9997326, REL_TOL);
    assert!((r_free_v6 - r_method_v7).abs() > 0.02);
}

#[test]
fn memory_state_dto_json_roundtrip_and_rejection() {
    let f7 = Fsrs7::new(0.9).unwrap();
    let out = f7
        .schedule(None, Rating::Good, 0.0, ClockTick::from_secs(100))
        .unwrap();
    let dto = *out.state.as_fsrs().unwrap();

    let json = serde_json::to_string(&dto).unwrap();
    let decoded: MemoryStateDto = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, dto);

    // Tagged SchedulerState round-trip.
    let state_json = serde_json::to_string(&out.state).unwrap();
    let decoded_state: SchedulerState = serde_json::from_str(&state_json).unwrap();
    assert_eq!(decoded_state, out.state);

    // Reject non-finite values in Rust constructors for both v6 and v7.
    for version in [6_u8, 7_u8] {
        assert!(MemoryStateDto::new(version, f32::NAN, 5.0, 1.0).is_err());
        assert!(MemoryStateDto::new(version, 1.0, f32::INFINITY, 1.0).is_err());
        assert!(MemoryStateDto::new(version, 1.0, 5.0, f32::NAN).is_err());
        assert!(MemoryStateDto::new(version, 1.0, 5.0, f32::INFINITY).is_err());
        assert!(MemoryStateDto::new(version, 0.0, 5.0, 1.0).is_err());
        assert!(MemoryStateDto::new(version, 1.0, 0.5, 1.0).is_err());
        assert!(MemoryStateDto::new(version, 1.0, 10.5, 1.0).is_err());
    }
    assert!(MemoryStateDto::new(5, 1.0, 5.0, 1.0).is_err());
    assert!(MemoryStateDto::new(8, 1.0, 5.0, 1.0).is_err());

    // Reject JSON number `1e40` that overflows `f32` to infinity on decode.
    let overflow_json = r#"{"version":7,"stability":3.9,"difficulty":3.5,"stability_fast":1e40}"#;
    assert!(serde_json::from_str::<MemoryStateDto>(overflow_json).is_err());
    let overflow_v6_json =
        r#"{"version":6,"stability":2.3,"difficulty":2.1,"stability_fast":1e40}"#;
    assert!(serde_json::from_str::<MemoryStateDto>(overflow_v6_json).is_err());

    // Cross-version load rejection.
    let f6 = Fsrs6::new(0.9).unwrap();
    assert!(matches!(
        f6.s90(&out.state),
        Err(ScheduleError::VersionMismatch {
            expected: 6,
            actual: 7
        })
    ));
}

#[test]
fn evidence_deduplication_retry_immutability_and_non_evidence_noop() {
    let f7 = Fsrs7::new(0.9).unwrap();
    let mut ingestor = EvidenceIngestor::new();
    let t0 = ClockTick::from_secs(10_000);

    // Verify wire representation matches snake_case spec names.
    assert_eq!(
        serde_json::to_string(&EvidenceKind::AssistedOrHint).unwrap(),
        "\"assisted_or_hint\""
    );
    assert_eq!(
        serde_json::to_string(&EvidenceKind::AbstainUnseenAlt).unwrap(),
        "\"abstain_unseen_alt\""
    );

    // Non-evidence kinds never create or mutate memory state.
    for (idx, kind) in [
        EvidenceKind::AssistedOrHint,
        EvidenceKind::ExposedOnly,
        EvidenceKind::Unobserved,
        EvidenceKind::AbstainUnseenAlt,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(!kind.updates_memory(), "kind={kind:?}");
        let res = ingestor
            .ingest(
                &f7,
                &EvidenceEvent {
                    opportunity_id: format!("sym.opp.pre.{idx}"),
                    lp_id: "sym.lp.1".to_string(),
                    kind,
                    tick: t0.add_secs(idx as i64 * 10),
                },
            )
            .unwrap();
        assert_eq!(res, IngestionOutcome::IgnoredNonEvidence { kind });
        assert!(ingestor.record("sym.lp.1").is_none());
    }

    // First unaided_error creates memory state with Rating::Again.
    let err_tick = t0.add_secs(100);
    let first = ingestor
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.probe.1".to_string(),
                lp_id: "sym.lp.1".to_string(),
                kind: EvidenceKind::UnaidedError,
                tick: err_tick,
            },
        )
        .unwrap();
    assert!(matches!(
        first,
        IngestionOutcome::Updated {
            rating: Rating::Again,
            ..
        }
    ));
    let snapshot_after_error = ingestor.record("sym.lp.1").unwrap().clone();
    assert_eq!(snapshot_after_error.review_count, 1);
    assert_eq!(snapshot_after_error.unaided_error_count, 1);
    assert_eq!(snapshot_after_error.unaided_correct_count, 0);

    // Retry upgrade within same (opportunity_id, lp_id) is ignored.
    let retry = ingestor
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.probe.1".to_string(),
                lp_id: "sym.lp.1".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: err_tick.add_secs(15),
            },
        )
        .unwrap();
    assert_eq!(
        retry,
        IngestionOutcome::Duplicate {
            first_kind: EvidenceKind::UnaidedError,
            ignored_kind: EvidenceKind::UnaidedCorrect,
        }
    );
    assert_eq!(ingestor.record("sym.lp.1").unwrap(), &snapshot_after_error);

    // Post-record non-evidence events on fresh opportunities leave memory untouched.
    for (idx, kind) in [
        EvidenceKind::AssistedOrHint,
        EvidenceKind::ExposedOnly,
        EvidenceKind::Unobserved,
        EvidenceKind::AbstainUnseenAlt,
    ]
    .into_iter()
    .enumerate()
    {
        let res = ingestor
            .ingest(
                &f7,
                &EvidenceEvent {
                    opportunity_id: format!("sym.opp.post.{idx}"),
                    lp_id: "sym.lp.1".to_string(),
                    kind,
                    tick: err_tick.add_secs(600 + idx as i64 * 60),
                },
            )
            .unwrap();
        assert_eq!(res, IngestionOutcome::IgnoredNonEvidence { kind });
        assert_eq!(ingestor.record("sym.lp.1").unwrap(), &snapshot_after_error);
    }

    // Retry after hint within the same opportunity is also blocked (anti-laundering).
    let hint_first = ingestor
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.hint.1".to_string(),
                lp_id: "sym.lp.3".to_string(),
                kind: EvidenceKind::AssistedOrHint,
                tick: err_tick,
            },
        )
        .unwrap();
    assert_eq!(
        hint_first,
        IngestionOutcome::IgnoredNonEvidence {
            kind: EvidenceKind::AssistedOrHint,
        }
    );
    let hint_upgrade = ingestor
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.hint.1".to_string(),
                lp_id: "sym.lp.3".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: err_tick.add_secs(5),
            },
        )
        .unwrap();
    assert_eq!(
        hint_upgrade,
        IngestionOutcome::Duplicate {
            first_kind: EvidenceKind::AssistedOrHint,
            ignored_kind: EvidenceKind::UnaidedCorrect,
        }
    );
    assert!(ingestor.record("sym.lp.3").is_none());

    // Same opportunity_id on a DIFFERENT lp_id is accepted independently.
    let other_lp = ingestor
        .ingest(
            &f7,
            &EvidenceEvent {
                opportunity_id: "sym.opp.probe.1".to_string(),
                lp_id: "sym.lp.2".to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: err_tick,
            },
        )
        .unwrap();
    assert!(matches!(
        other_lp,
        IngestionOutcome::Updated {
            rating: Rating::Good,
            ..
        }
    ));
    assert_eq!(ingestor.record("sym.lp.2").unwrap().review_count, 1);
    assert_eq!(ingestor.record("sym.lp.1").unwrap(), &snapshot_after_error);
}

#[test]
fn control_expanding_ladder_and_lapse_rules() {
    let ctrl = ControlExpanding::new();
    let mut now = ClockTick::from_secs(0);

    // First Good -> box 0 (1 d).
    let mut outcome = ctrl.schedule(None, Rating::Good, 0.0, now).unwrap();
    assert_eq!(outcome.state.as_expanding().unwrap().box_index, 0);
    assert_eq!(outcome.interval_days, 1.0);

    // Early Good (dt = 0.4 d < 0.5 * 1 d) stays at box 0.
    now = now.add_secs((0.4 * SECONDS_PER_DAY) as i64);
    outcome = ctrl
        .schedule(Some(&outcome.state), Rating::Good, 0.4, now)
        .unwrap();
    assert_eq!(outcome.state.as_expanding().unwrap().box_index, 0);

    // Advance cleanly through the entire ladder [1, 3, 7, 16, 35, 75, 160, 365].
    for expected_box in 1..CONTROL_EXPANDING_INTERVALS_DAYS.len() {
        let prev_days = CONTROL_EXPANDING_INTERVALS_DAYS[expected_box - 1] as f32;
        let dt = 0.5 * prev_days;
        now = now.add_secs((dt as f64 * SECONDS_PER_DAY) as i64);
        outcome = ctrl
            .schedule(Some(&outcome.state), Rating::Good, dt, now)
            .unwrap();
        assert_eq!(
            outcome.state.as_expanding().unwrap().box_index,
            expected_box as u8
        );
        assert_eq!(
            outcome.interval_days,
            CONTROL_EXPANDING_INTERVALS_DAYS[expected_box] as f32
        );
    }

    // Stays clamped at box 7 (365 d).
    outcome = ctrl
        .schedule(Some(&outcome.state), Rating::Good, 365.0, now)
        .unwrap();
    assert_eq!(outcome.state.as_expanding().unwrap().box_index, 7);

    // Lapse drops box by 2 (7 -> 5) and sets 10 min re-probe interval.
    let lapse_at = now.add_secs(365 * 86_400);
    let lapsed = ctrl
        .schedule(Some(&outcome.state), Rating::Again, 365.0, lapse_at)
        .unwrap();
    assert_eq!(lapsed.state.as_expanding().unwrap().box_index, 5);
    assert!(lapsed.state.as_expanding().unwrap().last_was_lapse);
    assert_eq!(
        lapsed.raw_due_at,
        lapse_at.add_secs(CONTROL_LAPSE_COOLDOWN_SECS)
    );

    // Re-probe Good after 10 min clears lapse flag and schedules L[5] = 75 d (no instant jump).
    let reprobe_at = lapse_at.add_secs(CONTROL_LAPSE_COOLDOWN_SECS);
    let recovered = ctrl
        .schedule(
            Some(&lapsed.state),
            Rating::Good,
            reprobe_at.elapsed_days_since(lapse_at),
            reprobe_at,
        )
        .unwrap();
    assert_eq!(recovered.state.as_expanding().unwrap().box_index, 5);
    assert!(!recovered.state.as_expanding().unwrap().last_was_lapse);
    assert_eq!(recovered.interval_days, 75.0);
}

#[test]
fn debt_damping_table_and_projection() {
    let cfg = DebtDampingConfig::default();

    // `srs-scheduler.md` §4.2 worked profiles (explicit base ceilings per table).
    let rows = [
        (
            "A", 63.0, 30.0, 0.08, 8, 210.0, 0.300, 1.000, 1.000, 1.000, 8, false,
        ),
        (
            "C", 94.5, 20.0, 0.14, 6, 140.0, 0.675, 0.500, 1.000, 0.500, 3, false,
        ),
        (
            "D", 94.5, 20.0, 0.24, 6, 140.0, 0.675, 0.500, 0.500, 0.250, 1, false,
        ),
        (
            "B",
            62.0,
            10.0,
            0.34,
            4,
            70.0,
            62.0 / 70.0,
            0.000,
            0.000,
            0.000,
            0,
            false,
        ),
        (
            "E",
            50.0,
            30.0,
            0.32,
            8,
            210.0,
            50.0 / 210.0,
            1.000,
            0.000,
            0.000,
            0,
            false,
        ),
        (
            "F",
            180.0,
            15.0,
            0.20,
            5,
            105.0,
            180.0 / 105.0,
            0.000,
            10.0 / 12.0,
            0.000,
            0,
            true,
        ),
    ];

    for (name, d7, daily, lam, base, b7, rho, fd, fl, md, cap, backlog) in rows {
        let out = cfg.evaluate(&DebtBudget {
            projected_7d_debt_min: d7,
            daily_budget_min: daily,
            recent_lapse_rate: lam,
            new_base_override: Some(base),
        });
        assert!((out.weekly_budget_min - b7).abs() < 1e-9, "row {name} b7");
        assert!((out.rho - rho).abs() < 1e-9, "row {name} rho");
        assert!((out.f_debt - fd).abs() < 1e-9, "row {name} f_debt");
        assert!((out.f_lapse - fl).abs() < 1e-9, "row {name} f_lapse");
        assert!(
            (out.damping_multiplier - md).abs() < 1e-9,
            "row {name} m_damp"
        );
        assert_eq!(out.new_cap, cap, "row {name} cap");
        assert_eq!(out.backlog_recovery, backlog, "row {name} backlog");
    }

    // 7-day projection includes due items within 7 d and excludes items beyond 7 d.
    let f7 = Fsrs7::new(0.9).unwrap();
    let t0 = ClockTick::from_secs(0);
    let good = f7.schedule(None, Rating::Good, 0.0, t0).unwrap();
    let easy = f7.schedule(None, Rating::Easy, 0.0, t0).unwrap();
    let d7 = project_7d_debt_minutes(
        &f7,
        &[
            DueDebtItem {
                state: &good.state,
                last_review_at: t0,
                due_at: good.raw_due_at,
                expected_active_secs: 30.0,
            },
            DueDebtItem {
                state: &easy.state,
                last_review_at: t0,
                due_at: easy.raw_due_at,
                expected_active_secs: 30.0,
            },
        ],
        t0,
        1.0,
    )
    .unwrap();
    // Only `good` (~4.78 d) is inside 7 d; `easy` (~53.87 d) is excluded.
    // Expected: (30/60) * (1 + (1 - 0.9) * 1.0) = 0.55 min.
    assert!((d7 - 0.55).abs() < 0.01, "d7={d7}");
}

#[test]
fn debt_damping_pauses_new_intros_and_preserves_tail_cursor() {
    let f7 = Fsrs7::new(0.9).unwrap();
    let cfg = SelectorConfig::default();
    let t0 = ClockTick::from_secs(10_000);
    let init = f7.schedule(None, Rating::Good, 0.0, t0).unwrap();

    let active = vec![ActiveLp {
        lp_id: "sym.active.1".to_string(),
        state: init.state,
        last_review_at: t0,
        raw_due_at: init.raw_due_at,
        next_eligible_at: init.next_eligible_at,
        utility: 1.0,
    }];
    let candidates = vec![
        CandidateNewLp {
            lp_id: "sym.new.head".to_string(),
            macro_kind: LpMacroKind::Grammar,
            utility: 10.0,
            is_tail: false,
            unlocked_at: t0,
        },
        CandidateNewLp {
            lp_id: "sym.new.tail".to_string(),
            macro_kind: LpMacroKind::Vocabulary,
            utility: 0.01,
            is_tail: true,
            unlocked_at: t0,
        },
    ];

    // Cursor already at 0.95 — would trigger tail if a new slot opened,
    // but heavy debt sets new_cap = 0 and must leave cursor untouched.
    let cursor = TailFairnessCursor {
        deficit: 0.95,
        last_kind: None,
    };
    let res = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0.add_secs(3_600),
            approved_content_count: 10,
            active_lps: &active,
            eligible_new_lps: &candidates,
            debt_budget: DebtBudget {
                projected_7d_debt_min: 62.0,
                daily_budget_min: 10.0,
                recent_lapse_rate: 0.34,
                new_base_override: Some(4),
            },
            new_introduced_today: 0,
            tail_cursor: cursor,
        },
    )
    .unwrap();

    assert_eq!(res.damping.new_cap, 0);
    assert_eq!(res.next_cursor, cursor);
    assert!(matches!(
        res.action,
        ScheduledAction::EarlyConsolidation {
            ref lp_id,
            stop_cue: true,
            ..
        } if lp_id == "sym.active.1"
    ));
}

#[test]
fn tail_fairness_rotation_alternates_macro_kinds_and_meets_bound() {
    let f7 = Fsrs7::new(0.9).unwrap();
    let cfg = SelectorConfig::default(); // q_tail = 0.10
    let t0 = ClockTick::from_secs(1_000);

    let mut head_idx = 0_u32;
    let mut pool = Vec::new();
    for k in 0..30_u32 {
        pool.push(CandidateNewLp {
            lp_id: format!("sym.tail.g.{k:02}"),
            macro_kind: LpMacroKind::Grammar,
            utility: 0.01,
            is_tail: true,
            unlocked_at: t0.add_secs(i64::from(k)),
        });
        pool.push(CandidateNewLp {
            lp_id: format!("sym.tail.v.{k:02}"),
            macro_kind: LpMacroKind::Vocabulary,
            utility: 0.01,
            is_tail: true,
            unlocked_at: t0.add_secs(i64::from(k)),
        });
    }
    for _ in 0..550 {
        pool.push(CandidateNewLp {
            lp_id: format!("sym.head.{head_idx:04}"),
            macro_kind: LpMacroKind::Grammar,
            utility: 100.0,
            is_tail: false,
            unlocked_at: t0,
        });
        head_idx += 1;
    }

    let mut cursor = TailFairnessCursor::new();
    let mut tail_picks = Vec::new();

    for slot in 1..=500_usize {
        let res = select_action(
            &f7,
            &cfg,
            &SelectionInput {
                now: t0.add_secs(slot as i64 * 10),
                approved_content_count: 1_000,
                active_lps: &[],
                eligible_new_lps: &pool,
                debt_budget: DebtBudget {
                    projected_7d_debt_min: 0.0,
                    daily_budget_min: 30.0,
                    recent_lapse_rate: 0.05,
                    new_base_override: Some(1_000),
                },
                new_introduced_today: 0,
                tail_cursor: cursor,
            },
        )
        .unwrap();
        cursor = res.next_cursor;

        match res.action {
            ScheduledAction::IntroduceNew {
                lp_id,
                macro_kind,
                is_tail,
                tail_reserved,
                stop_cue,
            } => {
                assert!(!stop_cue);
                pool.retain(|c| c.lp_id != lp_id);
                if is_tail {
                    assert!(tail_reserved);
                    tail_picks.push((slot, lp_id, macro_kind));
                }
            }
            other => panic!("expected IntroduceNew at slot {slot}, got {other:?}"),
        }
    }

    // With q_tail = 0.10 over 500 slots, exactly 50 tail LPs are admitted (slots 10, 20, ...).
    assert_eq!(tail_picks.len(), 50);
    for (idx, (slot, lp_id, kind)) in tail_picks.iter().enumerate() {
        let expected_slot = (idx + 1) * 10;
        assert_eq!(*slot, expected_slot, "tail pick {idx} ({lp_id})");
        let expected_kind = if idx % 2 == 0 {
            LpMacroKind::Grammar
        } else {
            LpMacroKind::Vocabulary
        };
        assert_eq!(
            *kind, expected_kind,
            "tail pick {idx} ({lp_id}) alternation"
        );
        let rank_k = idx / 2 + 1;
        let bound = ((2 * rank_k) as f64 / cfg.tail_quota).ceil() as usize;
        assert!(
            *slot <= bound,
            "tail pick {lp_id} rank {rank_k} admitted at {slot} > bound {bound}"
        );
    }
}

#[test]
fn no_idle_fallback_cooldown_guard_and_deployment_misconfigured() {
    let f7 = Fsrs7::new(0.9).unwrap();
    let cfg = SelectorConfig::default();
    let t0 = ClockTick::from_secs(50_000);
    let healthy = DebtBudget {
        projected_7d_debt_min: 0.0,
        daily_budget_min: 15.0,
        recent_lapse_rate: 0.05,
        new_base_override: Some(5),
    };

    // Zero approved content -> explicit DeploymentMisconfigured.
    let misconfig = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0,
            approved_content_count: 0,
            active_lps: &[],
            eligible_new_lps: &[],
            debt_budget: healthy,
            new_introduced_today: 0,
            tail_cursor: TailFairnessCursor::new(),
        },
    )
    .unwrap();
    assert_eq!(
        misconfig.action,
        ScheduledAction::DeploymentMisconfigured {
            reason: MisconfigurationReason::ZeroApprovedContent,
        }
    );

    // Approved content > 0 with a single LP after initial Again (raw due = 3 s, cooldown = 120 s).
    let again = f7.schedule(None, Rating::Again, 0.0, t0).unwrap();
    let active = vec![ActiveLp {
        lp_id: "sym.lp.solo".to_string(),
        state: again.state,
        last_review_at: t0,
        raw_due_at: again.raw_due_at,
        next_eligible_at: again.next_eligible_at,
        utility: 1.0,
    }];

    // At t0 + 10 s (past 3 s raw due, inside 120 s cooldown): must NOT be DueReview;
    // falls back to EarlyConsolidation with cooldown_active = true, srs_update_eligible = false.
    let during_cooldown = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0.add_secs(10),
            approved_content_count: 1,
            active_lps: &active,
            eligible_new_lps: &[],
            debt_budget: healthy,
            new_introduced_today: 5,
            tail_cursor: TailFairnessCursor::new(),
        },
    )
    .unwrap();
    assert_eq!(
        during_cooldown.action,
        ScheduledAction::EarlyConsolidation {
            lp_id: "sym.lp.solo".to_string(),
            reason: ConsolidationReason::CooldownRefresh,
            cooldown_active: true,
            srs_update_eligible: false,
            stop_cue: true,
        }
    );

    // At t0 + 120 s (cooldown elapsed): immediately becomes DueReview.
    let after_cooldown = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0.add_secs(120),
            approved_content_count: 1,
            active_lps: &active,
            eligible_new_lps: &[],
            debt_budget: healthy,
            new_introduced_today: 5,
            tail_cursor: TailFairnessCursor::new(),
        },
    )
    .unwrap();
    assert_eq!(
        after_cooldown.action,
        ScheduledAction::DueReview {
            lp_id: "sym.lp.solo".to_string(),
            backlog_recovery: false,
            stop_cue: false,
        }
    );

    // High-retrievability voluntary refresh (R >= 0.98) does not farm SRS when dt < 6 h.
    let easy = f7.schedule(None, Rating::Easy, 0.0, t0).unwrap();
    let fresh_active = vec![ActiveLp {
        lp_id: "sym.lp.easy".to_string(),
        state: easy.state,
        last_review_at: t0,
        raw_due_at: easy.raw_due_at,
        next_eligible_at: easy.next_eligible_at,
        utility: 1.0,
    }];
    let early = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0.add_secs(300),
            approved_content_count: 1,
            active_lps: &fresh_active,
            eligible_new_lps: &[],
            debt_budget: healthy,
            new_introduced_today: 5,
            tail_cursor: TailFairnessCursor::new(),
        },
    )
    .unwrap();
    assert_eq!(
        early.action,
        ScheduledAction::EarlyConsolidation {
            lp_id: "sym.lp.easy".to_string(),
            reason: ConsolidationReason::VoluntaryRefresh,
            cooldown_active: false,
            srs_update_eligible: false,
            stop_cue: true,
        }
    );

    // Determinism: reversing input candidate slice yields identical selection.
    let cands_a = vec![
        CandidateNewLp {
            lp_id: "sym.cand.b".to_string(),
            macro_kind: LpMacroKind::Grammar,
            utility: 2.0,
            is_tail: false,
            unlocked_at: t0,
        },
        CandidateNewLp {
            lp_id: "sym.cand.a".to_string(),
            macro_kind: LpMacroKind::Grammar,
            utility: 2.0,
            is_tail: false,
            unlocked_at: t0,
        },
    ];
    let mut cands_b = cands_a.clone();
    cands_b.reverse();

    let pick_a = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0.add_secs(300),
            approved_content_count: 2,
            active_lps: &[],
            eligible_new_lps: &cands_a,
            debt_budget: healthy,
            new_introduced_today: 0,
            tail_cursor: TailFairnessCursor::new(),
        },
    )
    .unwrap();
    let pick_b = select_action(
        &f7,
        &cfg,
        &SelectionInput {
            now: t0.add_secs(300),
            approved_content_count: 2,
            active_lps: &[],
            eligible_new_lps: &cands_b,
            debt_budget: healthy,
            new_introduced_today: 0,
            tail_cursor: TailFairnessCursor::new(),
        },
    )
    .unwrap();
    assert_eq!(pick_a, pick_b);
    assert!(matches!(
        pick_a.action,
        ScheduledAction::IntroduceNew { ref lp_id, .. } if lp_id == "sym.cand.a"
    ));
}
