use std::cell::Cell;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use kg_cli::preview::{
    parse_and_validate_pack_bytes, DealMode, PreviewClock, PreviewEngine, PreviewStageSnapshot,
};
use kg_schedule::ClockTick;
use kg_store::{EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

/// Inline synthetic fixture using non-lexical kana syllables (`ぱぴ`, `ぷぺ`, `ぽぱ`, `ぬね`, `ぴぽ`).
/// Zero real Japanese lesson prose; `rubric_points: 0`.
fn synthetic_pack() -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "LBL_PREVIEW",
            "teach": "LBL_TEACH",
            "example": "LBL_EXAMPLE",
            "practice": "LBL_PRACTICE",
            "so_far": "LBL_SO_FAR",
            "more_needed": "[LBL_MORE]",
            "placed": "LBL_PLACED",
            "not_placed": "LBL_NOT_PLACED",
            "duplicate": "LBL_DUPLICATE",
            "bind": "LBL_BIND",
            "register_mismatch": "LBL_REG_MISMATCH",
            "order": "LBL_ORDER",
            "complete": "LBL_COMPLETE",
            "hint": "LBL_HINT",
            "answer": "LBL_ANSWER",
            "challenge": "LBL_CHALLENGE",
            "actions": "LBL_ACTIONS :hint :giveup :challenge :next :quit Enter",
            "continue": "LBL_CONTINUE",
            "stop": "LBL_STOP",
            "again": "LBL_AGAIN",
            "saved": "LBL_SAVED",
            "review": "LBL_REVIEW"
        },
        "items": [
            {
                "id": "p01",
                "target_lp": "lp:sym.p01",
                "explanation": "EXP_P01",
                "example": "EX_P01",
                "prompt": "PROMPT_P01",
                "support": ["SUP_P01"],
                "hint": "HINT_P01",
                "answer": "ANS_P01_SECRET",
                "lattice": {
                    "lattice_id": "sym:p01_internal",
                    "is_symbolic_fixture": true,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:sym.p01"]
                    },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "INTERNAL_SLOT_FIRST",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_p01_1",
                                    "accepted_surfaces": ["ぱぴ"],
                                    "canonical_display": "ぱぴ",
                                    "probed_lps": ["lp:sym.p01_a"]
                                }
                            ]
                        },
                        {
                            "id": "INTERNAL_SLOT_SECOND",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_p01_2_plain",
                                    "accepted_surfaces": ["ぷぺ"],
                                    "canonical_display": "ぷぺ",
                                    "register": "plain",
                                    "probed_lps": ["lp:sym.p01_plain"]
                                },
                                {
                                    "id": "r_p01_2_polite",
                                    "accepted_surfaces": ["ぽぱ"],
                                    "canonical_display": "ぽぱ",
                                    "register": "polite",
                                    "probed_lps": ["lp:sym.p01"]
                                }
                            ]
                        }
                    ],
                    "ordering": [
                        {"before": "INTERNAL_SLOT_FIRST", "after": "INTERNAL_SLOT_SECOND"}
                    ],
                    "lp_bindings": []
                }
            },
            {
                "id": "p02",
                "target_lp": "lp:sym.p02",
                "explanation": "EXP_P02",
                "example": "EX_P02",
                "prompt": "PROMPT_P02",
                "support": [],
                "hint": "HINT_P02",
                "answer": "ANS_P02_SECRET",
                "lattice": {
                    "lattice_id": "sym:p02_internal",
                    "is_symbolic_fixture": true,
                    "register_policy": {"kind": "any"},
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "INTERNAL_SLOT_P02",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_p02_1",
                                    "accepted_surfaces": ["ぬね"],
                                    "canonical_display": "ぬね",
                                    "probed_lps": ["lp:sym.p02"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "p03",
                "target_lp": "lp:sym.p03",
                "explanation": "EXP_P03",
                "example": "EX_P03",
                "prompt": "PROMPT_P03",
                "support": [],
                "hint": "HINT_P03",
                "answer": "ANS_P03_SECRET",
                "lattice": {
                    "lattice_id": "sym:p03_internal",
                    "is_symbolic_fixture": true,
                    "register_policy": {"kind": "any"},
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "INTERNAL_SLOT_P03",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_p03_1",
                                    "accepted_surfaces": ["ぴぽ"],
                                    "canonical_display": "ぴぽ",
                                    "probed_lps": ["lp:sym.p03"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ]
    })
}

fn write_pack(dir: &Path, name: &str, value: &Value) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    path
}

fn run_preview_stdin(
    pack: &Path,
    state_db: Option<&Path>,
    stdin_text: &str,
) -> std::process::Output {
    let mut cmd = Command::new(kg_bin());
    cmd.args(["play", "--preview"]).arg(pack);
    if let Some(db) = state_db {
        cmd.arg("--state-db").arg(db);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg play --preview");
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(stdin_text.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

#[test]
fn cli_forbids_smoke_and_clock_overrides_in_preview_mode() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack());

    for bad_args in [
        vec!["play", "--smoke", "--preview"],
        vec!["play", "--clock-ms", "123", "--preview"],
        vec!["play", "--step-ms", "50", "--preview"],
        vec!["play", "--seed", "7", "--preview"],
        vec!["play", "--json", "--preview"],
        vec!["play", "--clock-ms", "123", "--check-preview"],
    ] {
        let out = Command::new(kg_bin())
            .args(&bad_args)
            .arg(&pack)
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected failure for args {:?}, stdout={}",
            bad_args,
            String::from_utf8_lossy(&out.stdout)
        );
    }

    let orphan_db = Command::new(kg_bin())
        .args(["play", "--state-db"])
        .arg(tmp.path().join("orphan.redb"))
        .output()
        .unwrap();
    assert!(!orphan_db.status.success());
}

#[test]
fn check_preview_accepts_valid_and_rejects_invalid_packs() {
    let tmp = TempDir::new().unwrap();
    let valid = write_pack(tmp.path(), "valid.json", &synthetic_pack());
    let ok = Command::new(kg_bin())
        .args(["play", "--check-preview"])
        .arg(&valid)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let report: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(report["ok"], true);
    assert_eq!(report["items"], 3);
    assert_eq!(report["rubric_points"], 0);
    assert_eq!(report["sha256"].as_str().unwrap().len(), 64);

    let cases: Vec<(&str, Value)> = vec![
        ("bad_schema.json", {
            let mut v = synthetic_pack();
            v["schema"] = json!("wrong/v1");
            v
        }),
        ("bad_rubric.json", {
            let mut v = synthetic_pack();
            v["rubric_points"] = json!(1);
            v
        }),
        ("bad_esc.json", {
            let mut v = synthetic_pack();
            v["labels"]["placed"] = json!("X\x1b[0m");
            v
        }),
        ("bad_del.json", {
            let mut v = synthetic_pack();
            v["items"][0]["example"] = json!("A\x7fB");
            v
        }),
        ("missing_label.json", {
            let mut v = synthetic_pack();
            v["labels"].as_object_mut().unwrap().remove("bind");
            v
        }),
        ("empty_items.json", {
            let mut v = synthetic_pack();
            v["items"] = json!([]);
            v
        }),
        ("dup_item.json", {
            let mut v = synthetic_pack();
            v["items"][1]["id"] = json!("p01");
            v
        }),
        ("dup_slot.json", {
            let mut v = synthetic_pack();
            v["items"][0]["lattice"]["slots"][1]["id"] = json!("INTERNAL_SLOT_FIRST");
            v
        }),
        ("dup_real.json", {
            let mut v = synthetic_pack();
            v["items"][0]["lattice"]["slots"][1]["realizations"][0]["id"] = json!("r_p01_1");
            v
        }),
        ("bad_cycle.json", {
            let mut v = synthetic_pack();
            v["items"][0]["lattice"]["ordering"] = json!([
                {"before": "INTERNAL_SLOT_FIRST", "after": "INTERNAL_SLOT_SECOND"},
                {"before": "INTERNAL_SLOT_SECOND", "after": "INTERNAL_SLOT_FIRST"}
            ]);
            v
        }),
    ];

    for (name, val) in cases {
        let p = write_pack(tmp.path(), name, &val);
        let res = Command::new(kg_bin())
            .args(["play", "--check-preview"])
            .arg(&p)
            .output()
            .unwrap();
        assert!(
            !res.status.success(),
            "expected --check-preview to reject {name}"
        );
    }
}

#[test]
fn preview_gameplay_out_of_order_register_lone_fragment_dup_hint_challenge_giveup() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack());

    // p01: teach -> practice -> lone particle (`wo` -> `を`) -> ordering violation (`popapapi`)
    //   -> control char in stdin -> register mismatch (`pupe` -> `ぷぺ`)
    //   -> out-of-order fill (`popa` -> `ぽぱ`) -> duplicate no-op (`popa`) -> hint
    //   -> direct kana completion (`ぱぴ`) -> :next
    // p02: teach -> practice -> unrecognized (`zuzu`) -> :challenge -> :next
    // p03: teach -> practice -> :giveup (reveals ANS_P03_SECRET) -> :quit
    let script = "\
\n\
wo\n\
popapapi\n\
bad\x1binput\n\
pupe\n\
popa\n\
popa\n\
:hint\n\
ぱぴ\n\
:next\n\
\n\
zuzu\n\
:challenge\n\
:next\n\
\n\
:giveup\n\
:quit\n";

    let out = run_preview_stdin(&pack, None, script);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();

    assert!(stdout.contains("[LBL_PREVIEW]"));
    assert!(stdout.contains("[LBL_TEACH]"));
    assert!(stdout.contains("EXP_P01"));
    assert!(stdout.contains("LBL_EXAMPLE: EX_P01"));
    assert!(stdout.contains("SUP_P01"));
    assert!(stdout.contains("PROMPT_P01"));
    assert!(stdout.contains("  -> を"));
    assert!(stdout.contains("LBL_BIND"));
    assert!(stdout.contains("LBL_ORDER"));
    assert!(!stdout.contains("bad\x1binput"));
    assert!(stdout.contains("LBL_REG_MISMATCH (polite)"));
    assert!(stdout.contains("LBL_PLACED"));
    assert!(stdout.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(!stdout.contains("[LBL_MORE]"));
    assert!(stdout.contains("LBL_DUPLICATE"));
    assert!(stdout.contains("LBL_HINT: HINT_P01"));
    assert!(stdout.contains("LBL_COMPLETE"));
    assert!(stdout.contains("  ぱぴ ぽぱ。"));
    assert!(stdout.contains("LBL_NOT_PLACED"));
    assert!(stdout.contains("LBL_CHALLENGE"));
    assert!(stdout.contains("LBL_ANSWER: ANS_P03_SECRET"));

    // Answers stay hidden unless :giveup is requested, and internal IDs never leak.
    assert!(!stdout.contains("ANS_P01_SECRET"));
    assert!(!stdout.contains("ANS_P02_SECRET"));
    assert!(!stdout.contains("INTERNAL_SLOT_FIRST"));
    assert!(!stdout.contains("INTERNAL_SLOT_SECOND"));
    assert!(!stdout.contains("p01_internal"));
    // Without --state-db, do not falsely claim state was saved.
    assert!(!stdout.contains("LBL_SAVED"));
}

#[test]
fn state_db_refuses_git_repo_and_resumes_mid_attempt_across_invocations() {
    let tmp = TempDir::new().unwrap();
    let pack = write_pack(tmp.path(), "pack.json", &synthetic_pack());

    // Guard against placing private redb inside a Git repository.
    let fake_repo = tmp.path().join("repo");
    std::fs::create_dir_all(fake_repo.join(".git")).unwrap();
    let bad_db = fake_repo.join("preview.redb");
    let rejected = run_preview_stdin(&pack, Some(&bad_db), ":quit\n");
    assert!(!rejected.status.success());
    assert!(!bad_db.exists());

    // Run 1: advance p01 to practice, place second slot out-of-order (`popa` -> `ぽぱ`), quit.
    let db_path = tmp.path().join("outside/preview.redb");
    let run1 = run_preview_stdin(&pack, Some(&db_path), "\npopa\n:quit\n");
    assert!(
        run1.status.success(),
        "{}",
        String::from_utf8_lossy(&run1.stderr)
    );
    let out1 = String::from_utf8(run1.stdout).unwrap();
    assert!(out1.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(out1.contains("LBL_SAVED"));

    // Verify persisted PreviewCommand events exist, store committed kana (not raw romaji),
    // and never mutate real lp_evidence projection.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let events = store.read_events("dev-preview", 0).unwrap();
        assert_eq!(events.len(), 3);
        let actions: Vec<(&str, Option<&str>)> = events
            .iter()
            .map(|e| match &e.payload {
                LearnerEventPayload::PreviewCommand {
                    action, argument, ..
                } => (action.as_str(), argument.as_deref()),
                other => panic!("unexpected event payload: {other:?}"),
            })
            .collect();
        assert_eq!(
            actions,
            vec![
                ("open_teach", Some("p01")),
                ("begin_practice", None),
                ("submit", Some("ぽぱ")),
            ]
        );
        let proj = store.load_projection("dev-preview").unwrap();
        assert!(proj.lp_evidence.is_empty());
    }

    // Run 2: resume mid-attempt (no Teach stage repeated), finish with `papi`, EOF saves cleanly.
    let run2 = run_preview_stdin(&pack, Some(&db_path), "papi\n");
    assert!(
        run2.status.success(),
        "{}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let out2 = String::from_utf8(run2.stdout).unwrap();
    assert!(!out2.contains("[LBL_TEACH]"));
    assert!(out2.contains("[LBL_PRACTICE]"));
    assert!(out2.contains("LBL_SO_FAR: ___ぽぱ"));
    assert!(out2.contains("LBL_COMPLETE"));
    assert!(out2.contains("  ぱぴ ぽぱ。"));
    assert!(out2.contains("LBL_SAVED"));

    // Run 3 with a modified pack hash starts an isolated session without leaking p01 progress.
    let mut modified = synthetic_pack();
    modified["items"][0]["prompt"] = json!("PROMPT_P01_V2");
    let pack2 = write_pack(tmp.path(), "pack2.json", &modified);
    let run3 = run_preview_stdin(&pack2, Some(&db_path), ":quit\n");
    assert!(
        run3.status.success(),
        "{}",
        String::from_utf8_lossy(&run3.stderr)
    );
    let out3 = String::from_utf8(run3.stdout).unwrap();
    assert!(out3.contains("[LBL_TEACH]"));
    assert!(!out3.contains("ぽぱ"));
}

struct FixedClock {
    now_ms: Cell<i64>,
}

impl FixedClock {
    fn new(secs: i64) -> Self {
        Self {
            now_ms: Cell::new(secs * 1_000),
        }
    }

    fn set_secs(&self, secs: i64) {
        self.now_ms.set(secs * 1_000);
    }
}

impl PreviewClock for FixedClock {
    fn now_ms(&self) -> i64 {
        self.now_ms.get()
    }
}

#[test]
fn repeated_give_ups_trigger_exponential_backoff_and_reteach_across_restart() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("leech-state.redb");
    let mut pack = synthetic_pack();
    let p02 = pack["items"][1].clone();
    pack["items"] = json!([p02]);
    let loaded = parse_and_validate_pack_bytes(&serde_json::to_vec(&pack).unwrap()).unwrap();
    let reopen = || {
        let store = RedbEventStore::open(&db_path).unwrap();
        PreviewEngine::open(loaded.clone(), Some(Box::new(store))).unwrap()
    };

    let clock = FixedClock::new(1_000);
    let mut engine = reopen();
    let mut seq = 1u128;
    let mut next_id = || {
        let id = Uuid::from_u128(seq);
        seq += 1;
        id
    };

    // Initial Teach -> Practice -> 1st give-up (streak 1): standard 120s cooldown, still Review.
    engine.ensure_started(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Teach { item_idx: 0, .. }
    ));
    engine.begin_practice(&clock, next_id()).unwrap();
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(1_120))
    );
    assert!(!engine.has_due_review(1_119_000));

    // At +120s, served as Review -> 2nd consecutive give-up (streak 2): 240s backoff + Teach.
    clock.set_secs(1_120);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Review,
            ..
        }
    ));
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(1_360))
    );

    // At +120s (1_240s) the old flat loop would have fired; now it stays OfferOptional.
    clock.set_secs(1_240);
    assert!(!engine.has_due_review(1_240_000));
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));

    // Optional practice during cooldown must not alter due tick or reset lapse state.
    engine.open_optional_next(&clock, next_id()).unwrap();
    engine.give_up(&clock, next_id()).unwrap();
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(1_360))
    );

    // Restart from persisted event log while in OfferOptional: backoff & Teach re-entry survive.
    drop(engine);
    let mut engine = reopen();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(1_360))
    );
    assert!(!engine.has_due_review(1_359_000));
    clock.set_secs(1_360);
    engine.ensure_started(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Teach { item_idx: 0, .. }
    ));

    // 3rd consecutive give-up during Teach re-entry: 480s backoff (doubled) and stays Teach.
    engine.begin_practice(&clock, next_id()).unwrap();
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(1_840))
    );

    // Restart again while Resolved: Teach re-entry survives advance_after_resolved_id.
    drop(engine);
    let mut engine = reopen();
    clock.set_secs(1_840);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Teach { item_idx: 0, .. }
    ));

    // Completing Teach returns the next due presentation to Review after standard 120s cooldown.
    engine.begin_practice(&clock, next_id()).unwrap();
    engine.submit_committed(&clock, next_id(), "ぬね").unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(1_960))
    );
    clock.set_secs(1_960);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Review,
            ..
        }
    ));

    // Neutral challenge does not escalate backoff or trigger Teach.
    engine.challenge(&clock, next_id(), None).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(2_080))
    );
    clock.set_secs(2_080);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Review,
            ..
        }
    ));

    // Unaided Review pass creates the FSRS record and resets the failure streak to 0.
    engine.submit_committed(&clock, next_id(), "ぬね").unwrap();
    let due_after_pass = engine.earliest_next_due_tick().unwrap().as_secs();
    assert!(due_after_pass > 2_080 + 120);

    // Even with an existing FSRS record, repeated give-ups apply cooldown & Teach re-entry
    // (1st = 120s Review, confirming the streak was reset by the unaided pass; 2nd = 240s Teach).
    clock.set_secs(due_after_pass);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Review,
            ..
        }
    ));
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(due_after_pass + 120))
    );

    let t2 = due_after_pass + 120;
    clock.set_secs(t2);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            mode: DealMode::Review,
            ..
        }
    ));
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(t2 + 240))
    );
    clock.set_secs(t2 + 240);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Teach { item_idx: 0, .. }
    ));
}
