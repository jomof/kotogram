use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, ValueEnum};
use kg_contracts::{
    ClockTick, Command, CommandEnvelope, EditionRef, Event, EvidenceChannel, FeedbackCategory,
    FixtureKind, ProfileSummary, Reducer, RequestId, Seed, StudyActivityMode, View,
};
use kg_core::{
    apply_events, profile_summary, symbolic_smoke_catalog, symbolic_vocab_catalog, CoreEngine,
    SessionState,
};
use serde::Serialize;

/// Color output preference (`kg play` emits plain monochrome text and honours `NO_COLOR`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum ColorChoice {
    #[default]
    Auto,
    Never,
}

/// Startup study activity mode (`docs/spec/standalone-vocab-mode.md` §7.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum ActivityModeArg {
    #[default]
    Sentence,
    Vocab,
    Mixed,
}

impl From<ActivityModeArg> for StudyActivityMode {
    fn from(arg: ActivityModeArg) -> Self {
        match arg {
            ActivityModeArg::Sentence => Self::SentenceProduction,
            ActivityModeArg::Vocab => Self::VocabStandalone,
            ActivityModeArg::Mixed => Self::MixedInterleaved,
        }
    }
}

#[derive(Debug, Args)]
pub struct PlayArgs {
    /// Deterministic reducer seed (symbolic smoke mode only).
    #[arg(long, conflicts_with_all = ["preview", "check_preview"])]
    pub seed: Option<u64>,

    /// Initial virtual clock timestamp in ms since Unix epoch (symbolic smoke mode only).
    #[arg(long, conflicts_with_all = ["preview", "check_preview"])]
    pub clock_ms: Option<i64>,

    /// Virtual clock increment per command in ms (symbolic smoke mode only).
    #[arg(long, conflicts_with_all = ["preview", "check_preview"])]
    pub step_ms: Option<i64>,

    /// Run deterministic scripted cross-level smoke tour (N5 -> N5 conj -> N4 -> N1) and exit.
    #[arg(long, conflicts_with_all = ["preview", "check_preview"])]
    pub smoke: bool,

    /// Emit structured JSON output instead of plain text (symbolic smoke and `--check-preview`).
    #[arg(long, conflicts_with = "preview")]
    pub json: bool,

    /// Run the opt-in dev-preview loop from a `kotogram-dev-preview/v1` JSON pack (0 rubric pts).
    #[arg(long, value_name = "PATH", conflicts_with = "check_preview")]
    pub preview: Option<PathBuf>,

    /// Strictly validate a `kotogram-dev-preview/v1` JSON pack and exit.
    #[arg(long, value_name = "PATH")]
    pub check_preview: Option<PathBuf>,

    /// Optional redb state database path outside any Git repository (preview mode only).
    #[arg(long, value_name = "PATH", requires = "preview")]
    pub state_db: Option<PathBuf>,

    /// Enable linear screen-reader mode (repeats converted kana for Enter confirmation before
    /// grading in `--preview`; also enabled by `KG_UI=linear`).
    #[arg(long, conflicts_with = "check_preview")]
    pub linear: bool,

    /// Color output mode (`NO_COLOR` is always honoured; `kg play` emits zero ANSI color codes).
    #[arg(long, value_enum, value_name = "WHEN", default_value_t = ColorChoice::Auto)]
    pub color: ColorChoice,

    /// Study activity mode (`sentence`, `vocab`, or `mixed`; defaults to `sentence`).
    #[arg(long, value_enum, value_name = "MODE", default_value_t = ActivityModeArg::Sentence, conflicts_with_all = ["check_preview", "smoke", "preview"])]
    pub mode: ActivityModeArg,
}

#[derive(Debug, Serialize)]
struct SmokeStep {
    step: u64,
    tick_ms: i64,
    request_id: RequestId,
    command: Command,
    events: Vec<Event>,
    view: View,
}

#[derive(Debug, Serialize)]
struct SmokeReport {
    fixture_kind: FixtureKind,
    rubric_points_eligible: bool,
    rubric_points_value: u32,
    notice: &'static str,
    seed: u64,
    steps: Vec<SmokeStep>,
    summary: ProfileSummary,
}

struct Driver {
    engine: CoreEngine,
    state: SessionState,
    edition: EditionRef,
    seed: Seed,
    clock_ms: i64,
    step_ms: i64,
    step: u64,
}

impl Driver {
    fn new(seed: u64, clock_ms: i64, step_ms: i64) -> Self {
        let edition = EditionRef::unratified();
        Self {
            engine: CoreEngine::new(symbolic_smoke_catalog())
                .with_vocab_catalog(symbolic_vocab_catalog()),
            state: SessionState::new(edition.clone()),
            edition,
            seed: Seed(seed),
            clock_ms,
            step_ms,
            step: 0,
        }
    }

    fn dispatch(&mut self, command: Command) -> Result<SmokeStep> {
        self.step += 1;
        let tick_ms = self
            .clock_ms
            .saturating_add(self.step_ms.saturating_mul((self.step - 1) as i64));
        let request_id = deterministic_request_id(self.seed.value(), self.step);
        let env = CommandEnvelope {
            request_id: request_id.clone(),
            session_rev: self.state.session_rev,
            command: command.clone(),
        };
        let (events, view) = self.engine.reduce(
            &self.state,
            &env,
            ClockTick(tick_ms),
            self.seed,
            &self.edition,
        )?;
        self.state = apply_events(&self.state, &events);
        Ok(SmokeStep {
            step: self.step,
            tick_ms,
            request_id,
            command,
            events,
            view,
        })
    }
}

pub fn run(args: PlayArgs) -> Result<()> {
    if let Some(pack_path) = args.check_preview.as_deref() {
        return crate::preview::run_check(pack_path, args.json);
    }
    let linear_confirm =
        args.linear || std::env::var_os("KG_UI").is_some_and(|val| val == "linear");
    let color_disabled = args.color == ColorChoice::Never || std::env::var_os("NO_COLOR").is_some();
    if let Some(pack_path) = args.preview.as_deref() {
        let max_columns = crate::preview::display_columns_from_env();
        return crate::preview::run_interactive_with_terminal_options(
            pack_path,
            args.state_db.as_deref(),
            crate::preview::PreviewOptions { linear_confirm },
            max_columns,
            color_disabled,
        );
    }

    let seed = args.seed.unwrap_or(0);
    let clock_ms = args.clock_ms.unwrap_or(1_700_000_000_000);
    let step_ms = args.step_ms.unwrap_or(1_000);
    let mut driver = Driver::new(seed, clock_ms, step_ms);
    let activity_mode = StudyActivityMode::from(args.mode);
    if activity_mode != StudyActivityMode::SentenceProduction {
        let _ = driver.dispatch(Command::SessionSetActivityMode {
            mode: activity_mode,
        })?;
    }
    if args.smoke {
        run_smoke(&mut driver, args.json)
    } else {
        let restore_config = crate::preview::TerminalRestoreConfig::from_env_with_color(
            crate::preview::PreviewOptions { linear_confirm },
            io::stdout().is_terminal(),
            color_disabled || args.json,
        );
        let _restore_guard = crate::preview::TerminalRestoreGuard::for_stdout(restore_config);
        run_interactive(&mut driver, args.json)
    }
}

fn run_smoke(driver: &mut Driver, as_json: bool) -> Result<()> {
    // Scripted cross-level tour visiting all 4 prompts in `symbolic_smoke_catalog()`.
    // Actions are keyed by dealt `prompt_id` so any `--seed` exercises all 4 bands deterministically.
    let mut steps = Vec::new();
    for _ in 0..4 {
        let next_step = driver.dispatch(Command::SessionNext)?;
        // Scripted smoke driver inspects the server-side `SessionAdvanced` event (never
        // leaked inside `View`, which exposes only an opaque `attempt_id`).
        let prompt_id = next_step
            .events
            .iter()
            .find_map(|ev| match ev {
                Event::SessionAdvanced { prompt_id, .. } => Some(prompt_id.as_str().to_string()),
                _ => None,
            })
            .unwrap_or_default();
        steps.push(next_step);

        let actions: Vec<Command> = match prompt_id.as_str() {
            // 1. N5 copula (clean)
            "sym.prompt.n5.copula_01" => vec![submit("sym_topic_a"), submit("sym_copula_polite")],
            // 2. N5 conjugation pair: out-of-order fill, lone fragment, register mismatch, retry, dup no-op
            "sym.prompt.n5.conj_pair_01" => vec![
                submit("sym_time_past"),
                submit("sym_frag_bare"),
                submit("sym_pred_plain_past"),
                submit("sym_pred_polite_past"),
                submit("sym_time_past"),
                submit("sym_obj_bound"),
            ],
            // 3. N4 role contrast: unconstrained register locks on casual branch
            "sym.prompt.n4.role_contrast_01" => vec![
                submit("sym_agent_phrase"),
                submit("sym_passive_plain"),
                submit("sym_end_polite"),
                submit("sym_end_plain"),
            ],
            // 4. N1 discontinuous clause: hint + unseen-alt abstain (neutral, 0 penalty)
            "sym.prompt.n1.discont_clause_01" => vec![
                Command::SessionHint,
                submit("sym_clause_head"),
                Command::FeedbackSubmit {
                    category: FeedbackCategory::UnseenValidAlt,
                    note: Some("symbolic_smoke_abstain".to_string()),
                },
            ],
            other => anyhow::bail!("unexpected symbolic smoke prompt_id: {other}"),
        };

        for cmd in actions {
            steps.push(driver.dispatch(cmd)?);
        }
    }

    let summary = profile_summary(&driver.state);
    if as_json {
        let report = SmokeReport {
            fixture_kind: FixtureKind::SymbolicFixture,
            rubric_points_eligible: false,
            rubric_points_value: 0,
            notice: "SYMBOLIC_FIXTURE ONLY: technical test tokens, earns 0 rubric points, not Japanese lessons.",
            seed: driver.seed.value(),
            steps,
            summary,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("[SYMBOLIC_FIXTURE] Cross-level technical smoke tour (0 rubric pts; not Japanese lessons).");
        for s in &steps {
            let attempt_id = s
                .view
                .active_prompt
                .as_ref()
                .map(|p| p.attempt_id.as_str())
                .unwrap_or("-");
            let fb = s
                .view
                .last_feedback
                .as_ref()
                .map(|f| f.code.as_str())
                .unwrap_or("-");
            println!(
                "step={:02} rev={:02} attempt={:<10} mode={:?} fb={:<30} score={}",
                s.step,
                s.view.session_rev.value(),
                attempt_id,
                s.view.mode,
                fb,
                s.view.score
            );
        }
        println!(
            "SUMMARY fixture_kind=symbolic_fixture rubric_pts=0 completed={} clean={} assisted={} unaided_errors={} abstains={} score={}",
            summary.completed_attempts,
            summary.first_attempt_clean_count,
            summary.assisted_completion_count,
            summary.unaided_error_count,
            summary.abstain_count,
            summary.score
        );
    }
    Ok(())
}

fn run_interactive(driver: &mut Driver, as_json: bool) -> Result<()> {
    let signal = crate::preview::ShutdownSignal::new();
    let (mut reader, _signal_guard) = crate::preview::spawn_stdin_signal_reader(signal.clone())?;

    if !as_json {
        println!("[SYMBOLIC_FIXTURE] Cross-level smoke loop (0 rubric pts; opaque test tokens only, not Japanese lessons).");
        println!(
            "Commands: :next | :hint | :giveup | :challenge | :resume | :mode <sentence|vocab|mixed> | :status | :quit | <token>"
        );
    }

    let first = driver.dispatch(Command::SessionNext)?;
    print_view(&first.view, as_json)?;

    let mut stdout = io::stdout();
    stdout.flush()?;
    let mut line = String::new();
    loop {
        if signal.is_requested() {
            break;
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                if signal.is_requested() {
                    break;
                }
                continue;
            }
            Err(err) => return Err(err.into()),
        }
        let raw = line.trim_end_matches(['\r', '\n']);
        if crate::preview::is_interrupt_or_eof_line(raw) {
            break;
        }
        let trimmed = raw.trim();
        let cmd = match trimmed {
            ":quit" | ":q" | ":exit" | ":stop" | "：quit" | "：stop" | "/quit" | "/q" | "/exit"
            | "/stop" | "／quit" | "／stop" => break,
            ":next" | ":n" => Command::SessionNext,
            ":hint" | ":h" => Command::SessionHint,
            ":giveup" => Command::SessionGiveUp,
            ":resume" => Command::SessionResume,
            ":mode sentence" => Command::SessionSetActivityMode {
                mode: StudyActivityMode::SentenceProduction,
            },
            ":mode vocab" => Command::SessionSetActivityMode {
                mode: StudyActivityMode::VocabStandalone,
            },
            ":mode mixed" => Command::SessionSetActivityMode {
                mode: StudyActivityMode::MixedInterleaved,
            },
            ":challenge" => Command::FeedbackSubmit {
                category: FeedbackCategory::UnseenValidAlt,
                note: None,
            },
            ":status" => {
                let summary = profile_summary(&driver.state);
                if as_json {
                    println!("{}", serde_json::to_string(&summary)?);
                } else {
                    println!(
                        "[STATUS] rev={} score={} completed={} clean={} assisted={} errors={} abstains={} mode={} vocab_completed={} vocab_unaided={}",
                        summary.session_rev.value(),
                        summary.score,
                        summary.completed_attempts,
                        summary.first_attempt_clean_count,
                        summary.assisted_completion_count,
                        summary.unaided_error_count,
                        summary.abstain_count,
                        driver.state.activity_mode.as_str(),
                        summary.vocab_standalone_completed_count,
                        summary.vocab_standalone_unaided_count
                    );
                }
                stdout.flush()?;
                continue;
            }
            other => submit(other),
        };
        let step = driver.dispatch(cmd)?;
        print_view(&step.view, as_json)?;
        stdout.flush()?;
    }
    Ok(())
}

fn print_view(view: &View, as_json: bool) -> Result<()> {
    if as_json {
        println!("{}", serde_json::to_string(view)?);
        return Ok(());
    }
    if let Some(p) = &view.active_prompt {
        let partial = if !p.collapsed_partial.is_empty() {
            p.collapsed_partial.clone()
        } else if p.placed_fragments.is_empty() && p.more_needed {
            "___".to_string()
        } else {
            let mut out: String = p
                .placed_fragments
                .iter()
                .map(|f| f.display.as_str())
                .collect();
            if p.more_needed {
                out.push_str("___");
            }
            out
        };
        let channel_tag = if p.activity_channel == EvidenceChannel::VocabStandalone {
            match p.vocab_quiz_kind {
                Some(kind) => format!(" [vocab_standalone:{}]", kind.as_str()),
                None => " [vocab_standalone]".to_string(),
            }
        } else {
            String::new()
        };
        println!(
            "[rev={}] [{}] [{:?}]{channel_tag} {} (fixture={:?}, rubric_eligible={})",
            view.session_rev.value(),
            p.attempt_id,
            p.band,
            p.prompt_token,
            p.fixture_kind,
            p.rubric_points_eligible
        );
        if let Some(req) = p.required_register {
            println!("  required_register={req:?}");
        }
        if let Some(locked) = p.locked_register {
            println!("  locked_register={locked:?}");
        }
        println!("  placed: {partial}");
        if !p.hint_cues.is_empty() {
            println!("  hints: {}", p.hint_cues.join(" | "));
        }
    } else {
        println!("[rev={}] mode={:?}", view.session_rev.value(), view.mode);
    }
    if let Some(fb) = &view.last_feedback {
        println!("  feedback: [{:?}] {}", fb.tone, fb.code);
    }
    Ok(())
}

fn submit(token: &str) -> Command {
    Command::AttemptSubmit {
        input: token.to_string(),
    }
}

/// Deterministic canonical RFC 9562 UUID string derived from `(seed, step)`.
fn deterministic_request_id(seed: u64, step: u64) -> RequestId {
    let hi = seed ^ 0x4b4f_544f_4752_414d_u64;
    let lo = step.wrapping_mul(0x9e37_79b9_7f4a_7c15_u64);
    let s = format!(
        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
        (hi >> 32) as u32,
        ((hi >> 16) & 0xffff) as u16,
        (hi & 0x0fff) as u16,
        ((lo >> 48) & 0x0fff) as u16,
        lo & 0xffff_ffff_ffff_u64,
    );
    RequestId::new(s).expect("deterministic UUID format is valid")
}
