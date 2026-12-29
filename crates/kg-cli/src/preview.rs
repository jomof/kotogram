use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Once};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use kg_grade::{
    EvidenceKind as GradeEvidenceKind, FluencyMetrics, GradeSession, HostStemPartial, LearnerView,
    RealizationLattice, RegisterPolicy, SentenceAlternative, SessionStatus, SlotId, TurnOutcome,
};
use kg_input::InputEngine;
use kg_schedule::{
    ClockTick, EvidenceEvent, EvidenceIngestor, EvidenceKind as ScheduleEvidenceKind, Fsrs7,
    DEFAULT_T_MIN_SAME_DAY_SECS,
};
use kg_store::{request_fingerprint, CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use uuid::Uuid;

pub const PREVIEW_SCHEMA: &str = "kotogram-dev-preview/v1";
const PREVIEW_PROFILE_ID: &str = "dev-preview";
const PREVIEW_METHOD: &str = "preview.command";
const DESIRED_RETENTION: f32 = 0.90;
/// Consecutive non-optional give-ups or target-LP unaided errors that trigger
/// re-entry into `DealMode::Teach` and exponential cooldown backoff.
const LEECH_RETEACH_THRESHOLD: u32 = 2;
/// Upper bound on exponential backoff cooldown for repeated failures (24 hours).
const MAX_LEECH_BACKOFF_SECS: i64 = 86_400;

const ACTION_OPEN_TEACH: &str = "open_teach";
const ACTION_OPEN_REVIEW: &str = "open_review";
const ACTION_OPEN_OPTIONAL: &str = "open_optional";
const ACTION_BEGIN_PRACTICE: &str = "begin_practice";
const ACTION_SUBMIT: &str = "submit";
const ACTION_HINT: &str = "hint";
const ACTION_GIVE_UP: &str = "give_up";
const ACTION_CHALLENGE: &str = "challenge";
const ACTION_OFFER_OPTIONAL: &str = "offer_optional";

#[derive(Debug, Clone, Deserialize)]
pub struct PreviewLabels {
    pub preview: String,
    pub teach: String,
    pub example: String,
    pub practice: String,
    pub so_far: String,
    pub more_needed: String,
    pub placed: String,
    pub not_placed: String,
    pub duplicate: String,
    pub bind: String,
    pub register_mismatch: String,
    pub order: String,
    pub complete: String,
    pub hint: String,
    pub answer: String,
    pub challenge: String,
    pub actions: String,
    #[serde(rename = "continue")]
    pub continue_label: String,
    pub stop: String,
    pub again: String,
    pub saved: String,
    pub review: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreviewItem {
    pub id: String,
    pub target_lp: String,
    pub explanation: String,
    pub example: String,
    pub prompt: String,
    pub support: Vec<String>,
    pub hint: String,
    pub answer: String,
    #[serde(default)]
    pub slot_host_partials: Vec<HostStemPartial>,
    #[serde(default)]
    pub sentence_alternatives: Vec<SentenceAlternative>,
    pub lattice: RealizationLattice,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreviewPack {
    pub schema: String,
    pub author: String,
    pub rubric_points: u64,
    pub labels: PreviewLabels,
    pub items: Vec<PreviewItem>,
}

#[derive(Debug, Clone)]
pub struct LoadedPack {
    pub pack: PreviewPack,
    pub sha256: String,
}

#[derive(Debug, Serialize)]
struct CheckReport<'a> {
    ok: bool,
    schema: &'a str,
    items: usize,
    rubric_points: u64,
    sha256: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DealMode {
    Teach,
    Review,
    Optional,
}

impl DealMode {
    fn action_name(self) -> &'static str {
        match self {
            DealMode::Teach => ACTION_OPEN_TEACH,
            DealMode::Review => ACTION_OPEN_REVIEW,
            DealMode::Optional => ACTION_OPEN_OPTIONAL,
        }
    }
}

struct AttemptState {
    attempt_seq: u64,
    item_idx: usize,
    mode: DealMode,
    session: GradeSession,
    hint_shown: bool,
    evidence_ingested: bool,
}

struct ResolvedState {
    item_idx: usize,
    status: SessionStatus,
    completed_sentence: Option<String>,
    answer_revealed: bool,
}

enum Stage {
    Unstarted,
    Teach { attempt_seq: u64, item_idx: usize },
    Practice(Box<AttemptState>),
    Resolved(ResolvedState),
    OfferOptional,
}

/// Runtime display/input options for the interactive preview loop.
#[allow(dead_code)] // `preview.rs` is compiled both via `lib.rs` and privately via `main.rs`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PreviewOptions {
    /// Repeat converted romaji kana and require an empty-Enter confirmation before grading
    /// (CLI-08; enabled via `--linear` or `KG_UI=linear`).
    pub linear_confirm: bool,
}

/// Verbatim Opus `cli-ux-spec.md` §4.11 (`CLI-07`) role prefixes for linear mode.
#[allow(dead_code)]
pub const LINEAR_ROLE_PREFIXES: [&str; 5] =
    ["Prompt:", "Register:", "So far:", "Result:", "Answer:"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinearRole {
    Prompt,
    Register,
    SoFar,
    Result,
    Answer,
}

impl LinearRole {
    const fn prefix(self) -> &'static str {
        match self {
            Self::Prompt => "Prompt: ",
            Self::Register => "Register: ",
            Self::SoFar => "So far: ",
            Self::Result => "Result: ",
            Self::Answer => "Answer: ",
        }
    }
}

/// ANSI reset sequence emitted ONLY when interactive ANSI terminal styling was
/// active (`CLI-23`): resets SGR attributes (`\x1b[0m`) and ensures cursor
/// visibility (`\x1b[?25h`). Never emitted in `--linear`, `NO_COLOR`,
/// `TERM=dumb`, or non-TTY modes (`CLI-06`, `CLI-10`).
pub const TERMINAL_RESTORE_SEQUENCE: &str = "\x1b[0m\x1b[?25h";

static ACTIVE_ANSI_RESTORE_GUARDS: AtomicUsize = AtomicUsize::new(0);
static TERMINAL_PANIC_HOOK_ONCE: Once = Once::new();

/// Policy controlling whether ANSI terminal restoration escapes may be emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalRestoreConfig {
    /// Linear mode (`--linear` / `KG_UI=linear`): strictly forbids ANSI escapes (`CLI-06`).
    pub linear: bool,
    /// Color disabled (`NO_COLOR` / `TERM=dumb`): strictly forbids ANSI escapes (`CLI-10`).
    pub no_color: bool,
    /// Interactive ANSI terminal styling is active on stdout.
    pub interactive_ansi: bool,
}

/// Cooperative, lock-free shutdown flag for exiting [`PreviewEngine`] cleanly
/// (`CLI-03`).
///
/// Interactive CLI sessions wire `SIGINT` and `SIGTERM` via pure-Rust
/// `signal-hook` ([`spawn_stdin_signal_reader`]) to call
/// [`ShutdownSignal::request`] and wake the input loop immediately even when
/// `stdin` is blocked under `SA_RESTART`, while unit tests can call
/// [`ShutdownSignal::request`] directly.
#[derive(Debug, Clone, Default)]
pub struct ShutdownSignal {
    requested: Arc<AtomicBool>,
}

impl ShutdownSignal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Request an orderly exit before the next command is processed.
    pub fn request(&self) {
        self.requested.store(true, Ordering::Release);
    }

    /// Returns `true` once [`ShutdownSignal::request`] has been called.
    pub fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }
}

enum StdinEvent {
    Line(String),
    Eof,
    IoError(io::Error),
    Shutdown,
}

/// RAII guard that closes and unregisters the interactive `SIGINT`/`SIGTERM`
/// signal listener when the interactive session exits (`CLI-03`, `CLI-23`).
pub struct InteractiveSignalGuard {
    #[cfg(unix)]
    handle: Option<signal_hook::iterator::Handle>,
    #[cfg(unix)]
    watcher: Option<thread::JoinHandle<()>>,
    #[cfg(not(unix))]
    sig_ids: Vec<signal_hook::SigId>,
}

impl Drop for InteractiveSignalGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            if let Some(handle) = self.handle.take() {
                handle.close();
            }
            if let Some(watcher) = self.watcher.take() {
                let _ = watcher.join();
            }
        }
        #[cfg(not(unix))]
        {
            for id in self.sig_ids.drain(..) {
                signal_hook::low_level::unregister(id);
            }
        }
    }
}

/// `BufRead` adapter fed by a dedicated `stdin` reader thread and woken
/// immediately when `SIGINT` or `SIGTERM` triggers [`ShutdownSignal`] (`CLI-03`).
pub struct StdinSignalReader {
    rx: mpsc::Receiver<StdinEvent>,
    signal: ShutdownSignal,
}

impl Read for StdinSignalReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Ok(0)
    }
}

impl BufRead for StdinSignalReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        Ok(&[])
    }

    fn consume(&mut self, _amt: usize) {}

    fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
        if self.signal.is_requested() {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        match self.rx.recv() {
            Ok(StdinEvent::Line(line)) => {
                if self.signal.is_requested() {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                buf.push_str(&line);
                Ok(line.len())
            }
            Ok(StdinEvent::Eof) => Ok(0),
            Ok(StdinEvent::IoError(err)) => Err(err),
            Ok(StdinEvent::Shutdown) | Err(_) => {
                if self.signal.is_requested() {
                    Err(io::Error::from(io::ErrorKind::Interrupted))
                } else {
                    Ok(0)
                }
            }
        }
    }
}

/// Register pure-Rust `SIGINT`/`SIGTERM` handlers via `signal-hook` and spawn
/// a `stdin` line-reader thread so interactive loops exit cleanly on signal
/// delivery even when `SA_RESTART` keeps `read(0)` blocked (`CLI-03`, `CLI-23`).
///
/// The `stdin` reader thread is intentionally detached so returning from the
/// main loop runs all `Drop` guards (`TerminalRestoreGuard`, `RedbEventStore`,
/// `InteractiveSignalGuard`) and exits cleanly without blocking on an open TTY.
pub fn spawn_stdin_signal_reader(
    signal: ShutdownSignal,
) -> Result<(StdinSignalReader, InteractiveSignalGuard)> {
    let (tx, rx) = mpsc::channel::<StdinEvent>();

    #[cfg(unix)]
    let guard = {
        use signal_hook::consts::signal::{SIGINT, SIGTERM};
        use signal_hook::iterator::Signals;

        let mut signals =
            Signals::new([SIGINT, SIGTERM]).context("failed to register SIGINT/SIGTERM handler")?;
        let handle = signals.handle();
        let tx_sig = tx.clone();
        let sig_flag = signal.clone();
        let watcher = thread::Builder::new()
            .name("kg-signal-watcher".to_owned())
            .spawn(move || {
                for _ in signals.forever() {
                    sig_flag.request();
                    if tx_sig.send(StdinEvent::Shutdown).is_err() {
                        break;
                    }
                }
            })
            .context("failed to spawn signal watcher thread")?;
        InteractiveSignalGuard {
            handle: Some(handle),
            watcher: Some(watcher),
        }
    };

    #[cfg(not(unix))]
    let guard = {
        use signal_hook::consts::signal::{SIGINT, SIGTERM};

        let sig_ids = vec![
            signal_hook::flag::register(SIGINT, Arc::clone(&signal.requested))
                .context("failed to register SIGINT flag")?,
            signal_hook::flag::register(SIGTERM, Arc::clone(&signal.requested))
                .context("failed to register SIGTERM flag")?,
        ];
        InteractiveSignalGuard { sig_ids }
    };

    let stdin_signal = signal.clone();
    thread::Builder::new()
        .name("kg-stdin-reader".to_owned())
        .spawn(move || {
            let stdin = io::stdin();
            let mut reader = stdin.lock();
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(StdinEvent::Eof);
                        break;
                    }
                    Ok(_) => {
                        if tx.send(StdinEvent::Line(line)).is_err() {
                            break;
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                        if stdin_signal.is_requested() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(StdinEvent::IoError(err));
                        break;
                    }
                }
            }
        })
        .context("failed to spawn stdin reader thread")?;

    Ok((StdinSignalReader { rx, signal }, guard))
}

/// Returns `true` when an input line carries an in-band `Ctrl-C` (`0x03`, ETX)
/// or an empty-line `Ctrl-D` (`0x04`, EOT) exit request (`CLI-03`).
///
/// Non-empty text containing `0x04` is rejected by the caller's normal control
/// character check rather than exiting mid-draft.
pub fn is_interrupt_or_eof_line(raw: &str) -> bool {
    raw.contains('\x03') || (!raw.is_empty() && raw.bytes().all(|b| b == 0x04))
}

impl TerminalRestoreConfig {
    /// Derive the terminal restore policy from preview options, environment
    /// variables (`NO_COLOR`, `TERM=dumb`), and whether stdout is a terminal.
    pub fn from_env(options: PreviewOptions, stdout_is_tty: bool) -> Self {
        Self::from_env_with_color(options, stdout_is_tty, false)
    }

    /// Derive the terminal restore policy while also honouring an explicit
    /// CLI color override such as `--color=never` (`CLI-10`, `CLI-23`).
    pub fn from_env_with_color(
        options: PreviewOptions,
        stdout_is_tty: bool,
        color_disabled: bool,
    ) -> Self {
        let no_color = color_disabled
            || std::env::var_os("NO_COLOR").is_some()
            || std::env::var_os("TERM").is_some_and(|val| val == "dumb");
        Self {
            linear: options.linear_confirm,
            no_color,
            interactive_ansi: stdout_is_tty && !options.linear_confirm && !no_color,
        }
    }

    /// Returns `true` only when interactive ANSI styling is active and neither
    /// `--linear` nor `NO_COLOR`/`TERM=dumb` disables escape codes.
    pub const fn allows_ansi_restore(self) -> bool {
        self.interactive_ansi && !self.linear && !self.no_color
    }
}

/// Install the idempotent, safe-Rust process panic hook that resets ANSI SGR
/// and cursor state on `stdout` ONLY when an interactive ANSI terminal guard is
/// currently active (`ACTIVE_ANSI_RESTORE_GUARDS > 0`), chaining cleanly to the
/// previous panic hook without ever emitting escapes in `--linear` / `NO_COLOR`
/// / non-TTY mode or leaking learner data (`CLI-06`, `CLI-10`, `CLI-19`, `CLI-23`).
pub fn install_terminal_restore_panic_hook() {
    TERMINAL_PANIC_HOOK_ONCE.call_once(|| {
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if ACTIVE_ANSI_RESTORE_GUARDS.load(Ordering::Acquire) > 0 {
                let mut stdout = io::stdout();
                let _ = stdout.write_all(TERMINAL_RESTORE_SEQUENCE.as_bytes());
                let _ = stdout.flush();
            }
            prev_hook(info);
        }));
    });
}

/// Number of currently live stdout guards eligible for panic-hook ANSI restoration.
#[allow(dead_code)]
pub fn active_ansi_restore_guard_count() -> usize {
    ACTIVE_ANSI_RESTORE_GUARDS.load(Ordering::Acquire)
}

/// Safe-Rust RAII guard that ensures terminal SGR/cursor state is restored and
/// output is flushed on normal exit or panic unwind (`CLI-23`).
///
/// ANSI restoration bytes (`\x1b[0m\x1b[?25h`) are emitted ONLY when
/// `config.allows_ansi_restore()` is `true` AND either interactive ANSI state
/// was marked active (`mark_ansi_active`) or the thread is unwinding from a
/// panic. In `--linear`, `NO_COLOR`, `TERM=dumb`, or non-TTY modes, zero escape
/// bytes are ever written (`CLI-06`, `CLI-10`).
pub struct TerminalRestoreGuard<W: Write> {
    writer: W,
    config: TerminalRestoreConfig,
    ansi_dirty: bool,
    restored: bool,
    registered_global_hook: bool,
}

impl<W: Write> TerminalRestoreGuard<W> {
    /// Wrap any `Write` sink with panic-safe RAII restoration (does not mutate
    /// process-global `stdout` panic-hook counters; safe for isolated tests).
    pub fn new(writer: W, config: TerminalRestoreConfig) -> Self {
        Self {
            writer,
            config,
            ansi_dirty: false,
            restored: false,
            registered_global_hook: false,
        }
    }

    #[allow(dead_code)]
    pub fn config(&self) -> TerminalRestoreConfig {
        self.config
    }

    pub fn writer_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Record that interactive ANSI SGR/cursor styling was emitted on this
    /// writer. Ignored when `config.allows_ansi_restore()` is `false` so
    /// `--linear` and `NO_COLOR` can never emit escapes.
    #[allow(dead_code)]
    pub fn mark_ansi_active(&mut self) {
        if self.config.allows_ansi_restore() {
            self.ansi_dirty = true;
        }
    }

    /// Idempotently emit `TERMINAL_RESTORE_SEQUENCE` (only if permitted by
    /// `config` and either `ansi_dirty` or unwinding) and flush `writer`.
    /// Never panics on I/O errors so it is safe to call from `Drop`.
    pub fn restore_now(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;
        if self.config.allows_ansi_restore() && (self.ansi_dirty || std::thread::panicking()) {
            let _ = self.writer.write_all(TERMINAL_RESTORE_SEQUENCE.as_bytes());
        }
        let _ = self.writer.flush();
        if self.registered_global_hook {
            self.registered_global_hook = false;
            ACTIVE_ANSI_RESTORE_GUARDS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl TerminalRestoreGuard<io::Stdout> {
    /// Construct a stdout-backed guard and install the idempotent process
    /// panic hook (`CLI-23`). Registers for panic-hook ANSI restoration ONLY
    /// when `config.allows_ansi_restore()` is `true`.
    pub fn for_stdout(config: TerminalRestoreConfig) -> Self {
        install_terminal_restore_panic_hook();
        let registered_global_hook = config.allows_ansi_restore();
        if registered_global_hook {
            ACTIVE_ANSI_RESTORE_GUARDS.fetch_add(1, Ordering::AcqRel);
        }
        Self {
            writer: io::stdout(),
            config,
            ansi_dirty: false,
            restored: false,
            registered_global_hook,
        }
    }
}

impl<W: Write> Drop for TerminalRestoreGuard<W> {
    fn drop(&mut self) {
        self.restore_now();
    }
}

#[derive(Default)]
struct LoopUiState {
    menu_open: bool,
    pending_confirm: Option<String>,
    linear_confirm: bool,
}

pub trait PreviewClock {
    fn now_ms(&self) -> i64;
}

/// Public snapshot of the current [`PreviewEngine`] stage (used by library callers such as `kg-sim`).
#[allow(dead_code)] // `preview.rs` is also compiled privately via `main.rs` (`mod preview;`).
#[derive(Debug, Clone)]
pub enum PreviewStageSnapshot {
    Unstarted,
    Teach {
        attempt_seq: u64,
        item_idx: usize,
    },
    Practice {
        attempt_seq: u64,
        item_idx: usize,
        mode: DealMode,
        hint_shown: bool,
        view: LearnerView,
    },
    Resolved {
        item_idx: usize,
        status: SessionStatus,
        completed_sentence: Option<String>,
        answer_revealed: bool,
    },
    OfferOptional,
}

/// Privileged internal state of the active practice attempt (for oracle harnesses only;
/// never expose to learners).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct PreviewAttemptOracle {
    pub item_idx: usize,
    pub mode: DealMode,
    pub filled_slots: BTreeSet<SlotId>,
    pub locked_branches: BTreeMap<String, String>,
}

struct SystemClock;

impl PreviewClock for SystemClock {
    fn now_ms(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ItemLapseState {
    consecutive_failures: u32,
    pending_reteach: bool,
    backoff_active: bool,
}

pub struct PreviewEngine {
    loaded: LoadedPack,
    item_index: BTreeMap<String, usize>,
    lp_order: Vec<String>,
    lp_items: BTreeMap<String, Vec<usize>>,
    scheduler: Fsrs7,
    ingestor: EvidenceIngestor,
    introduced_items: BTreeSet<String>,
    introduced_lps: BTreeSet<String>,
    last_graded_tick: BTreeMap<String, ClockTick>,
    lapse_state: BTreeMap<String, ItemLapseState>,
    last_served_seq: BTreeMap<String, u64>,
    lp_pending_review_item: BTreeMap<String, usize>,
    last_served_item: Option<String>,
    last_finalized_mode: Option<DealMode>,
    last_finalized_evidence: Vec<(String, ScheduleEvidenceKind)>,
    last_finalized_metrics: Option<FluencyMetrics>,
    optional_cursor: usize,
    next_attempt_seq: u64,
    last_timestamp_ms: i64,
    session_rev: u64,
    stage: Stage,
    store: Option<Box<dyn EventStore>>,
    max_columns: Option<usize>,
}

enum ParsedCommand<'a> {
    Empty,
    Hint,
    GiveUp,
    Challenge(Option<&'a str>),
    Next,
    Quit,
    Input(&'a str),
}

pub fn load_and_validate_pack(path: &Path) -> Result<LoadedPack> {
    let raw_bytes = std::fs::read(path)
        .with_context(|| format!("failed to read preview pack at {}", path.display()))?;
    parse_and_validate_pack_bytes(&raw_bytes)
}

#[derive(Debug, Deserialize)]
struct PreviewHoldoutItemProbe {
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    is_holdout: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PreviewHoldoutVocabProbe {
    #[serde(default)]
    is_holdout: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PreviewHoldoutPackProbe {
    #[serde(default)]
    items: Vec<PreviewHoldoutItemProbe>,
    #[serde(default)]
    vocab_items: Vec<PreviewHoldoutVocabProbe>,
}

#[allow(dead_code)]
pub fn parse_and_validate_pack_bytes(raw_bytes: &[u8]) -> Result<LoadedPack> {
    let text = std::str::from_utf8(raw_bytes).context("preview pack is not valid UTF-8")?;
    let holdout_probe: PreviewHoldoutPackProbe =
        serde_json::from_str(text).context("failed to parse preview pack JSON")?;
    for (idx, item) in holdout_probe.items.iter().enumerate() {
        if item.is_holdout == Some(true) {
            bail!("items[{idx}] is marked is_holdout and cannot be loaded into preview pack");
        }
        if let Some(role) = item.role.as_deref() {
            validate_non_empty_clean(&format!("items[{idx}].role"), role)?;
            if role.trim().eq_ignore_ascii_case("holdout") {
                bail!("items[{idx}] has role \"holdout\" and cannot be loaded into preview pack");
            }
        }
    }
    for (idx, vitem) in holdout_probe.vocab_items.iter().enumerate() {
        if vitem.is_holdout == Some(true) {
            bail!("vocab_items[{idx}] is marked is_holdout and cannot be loaded into preview pack");
        }
    }
    let pack: PreviewPack =
        serde_json::from_str(text).context("failed to parse preview pack JSON")?;
    validate_pack(&pack)?;
    let sha256 = sha256_hex(raw_bytes);
    Ok(LoadedPack { pack, sha256 })
}

fn validate_pack(pack: &PreviewPack) -> Result<()> {
    if pack.schema != PREVIEW_SCHEMA {
        bail!(
            "unsupported preview pack schema {:?}, expected {:?}",
            pack.schema,
            PREVIEW_SCHEMA
        );
    }
    if pack.rubric_points != 0 {
        bail!(
            "preview pack rubric_points must be 0, got {}",
            pack.rubric_points
        );
    }
    validate_non_empty_clean("author", &pack.author)?;
    validate_labels(&pack.labels)?;

    if pack.items.is_empty() {
        bail!("preview pack items must not be empty");
    }

    let mut seen_item_ids = BTreeSet::new();
    for (idx, item) in pack.items.iter().enumerate() {
        let prefix = format!("items[{idx}]");
        validate_non_empty_clean(&format!("{prefix}.id"), &item.id)?;
        if !seen_item_ids.insert(item.id.as_str()) {
            bail!("duplicate preview item id {:?}", item.id);
        }
        validate_non_empty_clean(&format!("{prefix}.target_lp"), &item.target_lp)?;
        validate_non_empty_clean(&format!("{prefix}.explanation"), &item.explanation)?;
        validate_non_empty_clean(&format!("{prefix}.example"), &item.example)?;
        validate_non_empty_clean(&format!("{prefix}.prompt"), &item.prompt)?;
        validate_non_empty_clean(&format!("{prefix}.hint"), &item.hint)?;
        validate_non_empty_clean(&format!("{prefix}.answer"), &item.answer)?;
        for (s_idx, entry) in item.support.iter().enumerate() {
            validate_non_empty_clean(&format!("{prefix}.support[{s_idx}]"), entry)?;
        }
        validate_lattice(&prefix, &item.lattice)?;
        validate_host_partials(&prefix, &item.lattice, &item.slot_host_partials)?;
        validate_sentence_alternatives(&prefix, &item.lattice, &item.sentence_alternatives)?;
    }

    Ok(())
}

fn validate_host_partials(
    prefix: &str,
    lattice: &RealizationLattice,
    partials: &[HostStemPartial],
) -> Result<()> {
    for (p_idx, partial) in partials.iter().enumerate() {
        let pp = format!("{prefix}.slot_host_partials[{p_idx}]");
        validate_non_empty_clean(&format!("{pp}.slot_id"), partial.slot_id.as_str())?;
        validate_non_empty_clean(&format!("{pp}.host_display"), &partial.host_display)?;
        for (s_idx, surf) in partial.host_surfaces.iter().enumerate() {
            validate_non_empty_clean(&format!("{pp}.host_surfaces[{s_idx}]"), surf)?;
        }
    }
    lattice
        .validate_host_partials(partials)
        .map_err(|err| anyhow::anyhow!("{prefix}.slot_host_partials invalid: {err:?}"))?;
    Ok(())
}

fn validate_sentence_alternatives(
    prefix: &str,
    lattice: &RealizationLattice,
    alts: &[SentenceAlternative],
) -> Result<()> {
    for (a_idx, alt) in alts.iter().enumerate() {
        let ap = format!("{prefix}.sentence_alternatives[{a_idx}]");
        validate_non_empty_clean(&format!("{ap}.id"), &alt.id.0)?;
        validate_non_empty_clean(&format!("{ap}.canonical_display"), &alt.canonical_display)?;
        for (s_idx, surf) in alt.accepted_surfaces.iter().enumerate() {
            validate_clean_optional_empty(&format!("{ap}.accepted_surfaces[{s_idx}]"), surf)?;
        }
        for (r_idx, seg) in alt.slot_readings.iter().enumerate() {
            validate_non_empty_clean(&format!("{ap}.slot_readings[{r_idx}]"), seg)?;
        }
        for (lp_idx, lp) in alt.probed_lps.iter().enumerate() {
            validate_non_empty_clean(&format!("{ap}.probed_lps[{lp_idx}]"), lp.as_str())?;
        }
        for (lp_idx, lp) in alt.exposed_lps.iter().enumerate() {
            validate_non_empty_clean(&format!("{ap}.exposed_lps[{lp_idx}]"), lp.as_str())?;
        }
    }
    lattice
        .validate_sentence_alternatives(alts)
        .map_err(|err| anyhow::anyhow!("{prefix}.sentence_alternatives invalid: {err:?}"))?;
    Ok(())
}

fn validate_labels(labels: &PreviewLabels) -> Result<()> {
    let entries = [
        ("preview", &labels.preview),
        ("teach", &labels.teach),
        ("example", &labels.example),
        ("practice", &labels.practice),
        ("so_far", &labels.so_far),
        ("more_needed", &labels.more_needed),
        ("placed", &labels.placed),
        ("not_placed", &labels.not_placed),
        ("duplicate", &labels.duplicate),
        ("bind", &labels.bind),
        ("register_mismatch", &labels.register_mismatch),
        ("order", &labels.order),
        ("complete", &labels.complete),
        ("hint", &labels.hint),
        ("answer", &labels.answer),
        ("challenge", &labels.challenge),
        ("actions", &labels.actions),
        ("continue", &labels.continue_label),
        ("stop", &labels.stop),
        ("again", &labels.again),
        ("saved", &labels.saved),
        ("review", &labels.review),
    ];
    for (key, value) in entries {
        validate_non_empty_clean(&format!("labels.{key}"), value)?;
    }
    Ok(())
}

fn validate_lattice(prefix: &str, lattice: &RealizationLattice) -> Result<()> {
    validate_non_empty_clean(&format!("{prefix}.lattice.lattice_id"), &lattice.lattice_id)?;
    validate_clean_optional_empty(
        &format!("{prefix}.lattice.terminal_punctuation"),
        &lattice.terminal_punctuation,
    )?;

    match &lattice.register_policy {
        RegisterPolicy::Any => {}
        RegisterPolicy::Required {
            required_target_lps,
            ..
        } => {
            for (i, lp) in required_target_lps.iter().enumerate() {
                validate_non_empty_clean(
                    &format!("{prefix}.lattice.register_policy.required_target_lps[{i}]"),
                    lp.as_str(),
                )?;
            }
        }
        RegisterPolicy::PreferredAllowAlternate {
            preferred_target_lps,
            ..
        } => {
            for (i, lp) in preferred_target_lps.iter().enumerate() {
                validate_non_empty_clean(
                    &format!("{prefix}.lattice.register_policy.preferred_target_lps[{i}]"),
                    lp.as_str(),
                )?;
            }
        }
    }

    for (slot_idx, slot) in lattice.slots.iter().enumerate() {
        let sp = format!("{prefix}.lattice.slots[{slot_idx}]");
        validate_non_empty_clean(&format!("{sp}.id"), slot.id.as_str())?;
        validate_clean_optional_empty(&format!("{sp}.placeholder"), &slot.placeholder)?;
        for (real_idx, real) in slot.realizations.iter().enumerate() {
            let rp = format!("{sp}.realizations[{real_idx}]");
            validate_non_empty_clean(&format!("{rp}.id"), &real.id.0)?;
            if real.is_contrast_near_miss {
                validate_clean_optional_empty(
                    &format!("{rp}.canonical_display"),
                    &real.canonical_display,
                )?;
            } else {
                validate_non_empty_clean(
                    &format!("{rp}.canonical_display"),
                    &real.canonical_display,
                )?;
            }
            for (surf_idx, surf) in real.accepted_surfaces.iter().enumerate() {
                validate_clean_optional_empty(
                    &format!("{rp}.accepted_surfaces[{surf_idx}]"),
                    surf,
                )?;
            }
            for (k, v) in &real.branch_constraints {
                validate_non_empty_clean(&format!("{rp}.branch_constraints key"), k)?;
                validate_clean_optional_empty(&format!("{rp}.branch_constraints[{k}]"), v)?;
            }
            for (i, lp) in real.probed_lps.iter().enumerate() {
                validate_non_empty_clean(&format!("{rp}.probed_lps[{i}]"), lp.as_str())?;
            }
            for (i, lp) in real.exposed_lps.iter().enumerate() {
                validate_non_empty_clean(&format!("{rp}.exposed_lps[{i}]"), lp.as_str())?;
            }
            for (i, lp) in real.contrast_failed_lps.iter().enumerate() {
                validate_non_empty_clean(&format!("{rp}.contrast_failed_lps[{i}]"), lp.as_str())?;
            }
            if let Some(code) = &real.contrast_code {
                validate_clean_optional_empty(&format!("{rp}.contrast_code"), code)?;
            }
        }
    }

    for (b_idx, binding) in lattice.lp_bindings.iter().enumerate() {
        let bp = format!("{prefix}.lattice.lp_bindings[{b_idx}]");
        validate_non_empty_clean(&format!("{bp}.lp_id"), binding.lp_id.as_str())?;
        for (k, v) in &binding.required_branch {
            validate_non_empty_clean(&format!("{bp}.required_branch key"), k)?;
            validate_clean_optional_empty(&format!("{bp}.required_branch[{k}]"), v)?;
        }
    }

    lattice
        .validate()
        .map_err(|err| anyhow::anyhow!("{prefix}.lattice invalid: {err:?}"))?;
    Ok(())
}

fn validate_non_empty_clean(field: &str, value: &str) -> Result<()> {
    validate_clean_optional_empty(field, value)?;
    if value.trim().is_empty() {
        bail!("{field} must not be empty");
    }
    Ok(())
}

fn validate_clean_optional_empty(field: &str, value: &str) -> Result<()> {
    if let Some(ch) = value.chars().find(|c| c.is_control()) {
        bail!(
            "{field} contains disallowed control character U+{:04X}",
            ch as u32
        );
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn run_check(pack_path: &Path, as_json: bool) -> Result<()> {
    let loaded = load_and_validate_pack(pack_path)?;
    if as_json {
        let report = CheckReport {
            ok: true,
            schema: &loaded.pack.schema,
            items: loaded.pack.items.len(),
            rubric_points: loaded.pack.rubric_points,
            sha256: &loaded.sha256,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "ok schema={} items={} rubric_points={} sha256={}",
            loaded.pack.schema,
            loaded.pack.items.len(),
            loaded.pack.rubric_points,
            loaded.sha256
        );
    }
    Ok(())
}

#[allow(dead_code)]
pub fn run_interactive(pack_path: &Path, state_db: Option<&Path>) -> Result<()> {
    run_interactive_with_options(pack_path, state_db, PreviewOptions::default())
}

#[allow(dead_code)]
pub fn run_interactive_with_options(
    pack_path: &Path,
    state_db: Option<&Path>,
    options: PreviewOptions,
) -> Result<()> {
    run_interactive_with_columns(pack_path, state_db, options, None)
}

#[allow(dead_code)]
pub fn run_interactive_with_columns(
    pack_path: &Path,
    state_db: Option<&Path>,
    options: PreviewOptions,
    max_columns: Option<usize>,
) -> Result<()> {
    run_interactive_with_terminal_options(pack_path, state_db, options, max_columns, false)
}

#[allow(dead_code)]
pub fn run_interactive_with_terminal_options(
    pack_path: &Path,
    state_db: Option<&Path>,
    options: PreviewOptions,
    max_columns: Option<usize>,
    color_disabled: bool,
) -> Result<()> {
    let loaded = load_and_validate_pack(pack_path)?;
    let store: Option<Box<dyn EventStore>> = match state_db {
        Some(db_path) => Some(Box::new(RedbEventStore::open(db_path).with_context(
            || format!("failed to open preview state db at {}", db_path.display()),
        )?)),
        None => None,
    };

    let stdin_is_tty = io::stdin().is_terminal();
    let stdout_is_tty = io::stdout().is_terminal();
    let track_tty_width = max_columns.is_none() && stdin_is_tty && stdout_is_tty;
    let initial_columns = if track_tty_width {
        tty_columns_from_stdin()
    } else {
        max_columns
    };

    let mut engine = PreviewEngine::open(loaded, store)?;
    engine.set_max_columns(initial_columns);
    let clock = SystemClock;
    let restore_config =
        TerminalRestoreConfig::from_env_with_color(options, stdout_is_tty, color_disabled);
    let mut guard = TerminalRestoreGuard::for_stdout(restore_config);
    let signal = ShutdownSignal::new();
    let (mut reader, _signal_guard) = spawn_stdin_signal_reader(signal.clone())?;
    let mut tty_width = tty_columns_from_stdin;
    let width_provider: Option<&mut dyn FnMut() -> Option<usize>> = if track_tty_width {
        Some(&mut tty_width)
    } else {
        None
    };
    engine.run_loop_inner(
        &clock,
        &mut reader,
        guard.writer_mut(),
        options,
        options.linear_confirm && !stdin_is_tty,
        &signal,
        width_provider,
    )
}

impl PreviewEngine {
    pub fn open(loaded: LoadedPack, store: Option<Box<dyn EventStore>>) -> Result<Self> {
        let scheduler = Fsrs7::new(DESIRED_RETENTION)
            .context("failed to initialize Fsrs7 scheduler for preview")?;
        let mut item_index = BTreeMap::new();
        let mut lp_order = Vec::new();
        let mut lp_items: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, item) in loaded.pack.items.iter().enumerate() {
            item_index.insert(item.id.clone(), idx);
            let entry = lp_items.entry(item.target_lp.clone()).or_insert_with(|| {
                lp_order.push(item.target_lp.clone());
                Vec::new()
            });
            entry.push(idx);
        }

        let mut engine = Self {
            loaded,
            item_index,
            lp_order,
            lp_items,
            scheduler,
            ingestor: EvidenceIngestor::new(),
            introduced_items: BTreeSet::new(),
            introduced_lps: BTreeSet::new(),
            last_graded_tick: BTreeMap::new(),
            lapse_state: BTreeMap::new(),
            last_served_seq: BTreeMap::new(),
            lp_pending_review_item: BTreeMap::new(),
            last_served_item: None,
            last_finalized_mode: None,
            last_finalized_evidence: Vec::new(),
            last_finalized_metrics: None,
            optional_cursor: 0,
            next_attempt_seq: 1,
            last_timestamp_ms: 0,
            session_rev: 0,
            stage: Stage::Unstarted,
            store,
            max_columns: None,
        };
        engine.replay_persisted_events()?;
        Ok(engine)
    }

    #[allow(dead_code)]
    pub fn loaded(&self) -> &LoadedPack {
        &self.loaded
    }

    #[allow(dead_code)]
    pub fn labels(&self) -> &PreviewLabels {
        &self.loaded.pack.labels
    }

    #[allow(dead_code)]
    pub fn ingestor(&self) -> &EvidenceIngestor {
        &self.ingestor
    }

    #[allow(dead_code)]
    pub fn introduced_items(&self) -> &BTreeSet<String> {
        &self.introduced_items
    }

    #[allow(dead_code)]
    pub fn session_rev(&self) -> u64 {
        self.session_rev
    }

    #[allow(dead_code)]
    pub fn last_finalized_mode(&self) -> Option<DealMode> {
        self.last_finalized_mode
    }

    #[allow(dead_code)]
    pub fn last_finalized_evidence(&self) -> &[(String, ScheduleEvidenceKind)] {
        &self.last_finalized_evidence
    }

    #[allow(dead_code)]
    pub fn last_finalized_metrics(&self) -> Option<FluencyMetrics> {
        self.last_finalized_metrics
    }

    #[allow(dead_code)]
    pub fn persisted_event_count(&self) -> Result<usize> {
        match &self.store {
            Some(store) => Ok(store
                .read_events(PREVIEW_PROFILE_ID, 0)
                .context("failed to read persisted preview events")?
                .len()),
            None => Ok(0),
        }
    }

    #[allow(dead_code)]
    pub fn stage_snapshot(&self) -> PreviewStageSnapshot {
        match &self.stage {
            Stage::Unstarted => PreviewStageSnapshot::Unstarted,
            Stage::Teach {
                attempt_seq,
                item_idx,
            } => PreviewStageSnapshot::Teach {
                attempt_seq: *attempt_seq,
                item_idx: *item_idx,
            },
            Stage::Practice(attempt) => PreviewStageSnapshot::Practice {
                attempt_seq: attempt.attempt_seq,
                item_idx: attempt.item_idx,
                mode: attempt.mode,
                hint_shown: attempt.hint_shown,
                view: attempt.session.learner_view(),
            },
            Stage::Resolved(resolved) => PreviewStageSnapshot::Resolved {
                item_idx: resolved.item_idx,
                status: resolved.status,
                completed_sentence: resolved.completed_sentence.clone(),
                answer_revealed: resolved.answer_revealed,
            },
            Stage::OfferOptional => PreviewStageSnapshot::OfferOptional,
        }
    }

    #[allow(dead_code)]
    pub fn active_practice_oracle(&self) -> Option<PreviewAttemptOracle> {
        let Stage::Practice(attempt) = &self.stage else {
            return None;
        };
        Some(PreviewAttemptOracle {
            item_idx: attempt.item_idx,
            mode: attempt.mode,
            filled_slots: attempt.session.filled_slots().keys().cloned().collect(),
            locked_branches: attempt.session.locked_branches().clone(),
        })
    }

    #[allow(dead_code)]
    pub fn has_due_review(&self, now_ms: i64) -> bool {
        self.pick_due_review(now_ms).is_some()
    }

    #[allow(dead_code)]
    pub fn earliest_next_due_tick(&self) -> Option<ClockTick> {
        self.lp_order
            .iter()
            .filter_map(|lp| self.lp_due_tick(lp))
            .min()
    }

    #[allow(dead_code)]
    pub fn ensure_started(&mut self, clock: &dyn PreviewClock, request_id: Uuid) -> Result<()> {
        if matches!(self.stage, Stage::Unstarted) {
            self.advance_after_resolved_with_id(clock, request_id)?;
        } else if matches!(self.stage, Stage::OfferOptional) {
            let now_ms = self.next_timestamp_ms(clock);
            if let Some((mode, due_idx)) = self.pick_due_presentation(now_ms) {
                let item_id = self.loaded.pack.items[due_idx].id.clone();
                self.persist_action_with_id(
                    mode.action_name(),
                    Some(&item_id),
                    now_ms,
                    request_id,
                )?;
                self.apply_action(mode.action_name(), Some(&item_id), now_ms)?;
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn advance_after_resolved_id(
        &mut self,
        clock: &dyn PreviewClock,
        request_id: Uuid,
    ) -> Result<()> {
        self.advance_after_resolved_with_id(clock, request_id)
    }

    #[allow(dead_code)]
    pub fn open_optional_next(&mut self, clock: &dyn PreviewClock, request_id: Uuid) -> Result<()> {
        let now_ms = self.next_timestamp_ms(clock);
        let opt_idx = self.pick_optional_item();
        let item_id = self.loaded.pack.items[opt_idx].id.clone();
        self.persist_action_with_id(ACTION_OPEN_OPTIONAL, Some(&item_id), now_ms, request_id)?;
        self.apply_action(ACTION_OPEN_OPTIONAL, Some(&item_id), now_ms)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn begin_practice(&mut self, clock: &dyn PreviewClock, request_id: Uuid) -> Result<()> {
        self.commit_and_apply_with_id(clock, ACTION_BEGIN_PRACTICE, None, request_id)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn submit_committed(
        &mut self,
        clock: &dyn PreviewClock,
        request_id: Uuid,
        committed_text: &str,
    ) -> Result<TurnOutcome> {
        let outcome =
            self.commit_and_apply_with_id(clock, ACTION_SUBMIT, Some(committed_text), request_id)?;
        outcome.ok_or_else(|| anyhow::anyhow!("submit did not return a TurnOutcome"))
    }

    #[allow(dead_code)]
    pub fn request_hint(&mut self, clock: &dyn PreviewClock, request_id: Uuid) -> Result<bool> {
        let already_shown = match &self.stage {
            Stage::Practice(attempt) => attempt.hint_shown,
            _ => bail!("invalid preview hint request outside practice stage"),
        };
        if !already_shown {
            self.commit_and_apply_with_id(clock, ACTION_HINT, None, request_id)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[allow(dead_code)]
    pub fn give_up(&mut self, clock: &dyn PreviewClock, request_id: Uuid) -> Result<()> {
        self.commit_and_apply_with_id(clock, ACTION_GIVE_UP, None, request_id)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn challenge(
        &mut self,
        clock: &dyn PreviewClock,
        request_id: Uuid,
        committed_arg: Option<&str>,
    ) -> Result<()> {
        self.commit_and_apply_with_id(clock, ACTION_CHALLENGE, committed_arg, request_id)?;
        Ok(())
    }

    fn session_id(&self) -> String {
        format!("preview-{}", self.loaded.sha256)
    }

    fn content_edition(&self) -> String {
        format!("dev-preview:{}", self.loaded.sha256)
    }

    fn replay_persisted_events(&mut self) -> Result<()> {
        let session_id = self.session_id();
        let expected_edition = self.content_edition();
        let expected_hash = self.loaded.sha256.clone();

        let (events, session_rev) = match &self.store {
            Some(store) => {
                let events = store
                    .read_events(PREVIEW_PROFILE_ID, 0)
                    .context("failed to read persisted preview events")?;
                let rev = store
                    .session_rev(PREVIEW_PROFILE_ID, &session_id)
                    .context("failed to read persisted preview session revision")?;
                (events, rev)
            }
            None => return Ok(()),
        };

        self.session_rev = session_rev;
        for ev in events {
            if ev.session_id != session_id {
                continue;
            }
            if ev.content_edition != expected_edition {
                bail!(
                    "preview event seq={} has mismatched content_edition {:?}",
                    ev.seq,
                    ev.content_edition
                );
            }
            let LearnerEventPayload::PreviewCommand {
                pack_sha256,
                action,
                argument,
                ..
            } = ev.payload
            else {
                bail!(
                    "preview session contains unexpected non-preview event at seq={}",
                    ev.seq
                );
            };
            if pack_sha256 != expected_hash {
                bail!(
                    "preview event seq={} has mismatched pack_sha256 {:?}",
                    ev.seq,
                    pack_sha256
                );
            }
            self.last_timestamp_ms = self.last_timestamp_ms.max(ev.server_timestamp_ms);
            self.apply_action(&action, argument.as_deref(), ev.server_timestamp_ms)?;
        }
        Ok(())
    }

    fn next_timestamp_ms(&mut self, clock: &dyn PreviewClock) -> i64 {
        let ts = clock.now_ms().max(self.last_timestamp_ms);
        self.last_timestamp_ms = ts;
        ts
    }

    fn persist_action(
        &mut self,
        action: &str,
        argument: Option<&str>,
        server_ms: i64,
    ) -> Result<()> {
        self.persist_action_with_id(action, argument, server_ms, Uuid::new_v4())
    }

    fn persist_action_with_id(
        &mut self,
        action: &str,
        argument: Option<&str>,
        server_ms: i64,
        request_id: Uuid,
    ) -> Result<()> {
        let Some(store) = self.store.as_ref() else {
            return Ok(());
        };
        let session_id = self.session_id();
        let pack_sha256 = self.loaded.sha256.clone();
        let content_edition = self.content_edition();
        let params = json!({
            "session_id": session_id,
            "pack_sha256": pack_sha256,
            "rev": self.session_rev,
            "action": action,
            "argument": argument,
        });
        let input = CommitInput {
            profile_id: PREVIEW_PROFILE_ID.to_owned(),
            session_id: session_id.clone(),
            request_id,
            method: PREVIEW_METHOD.to_owned(),
            request_hash: request_fingerprint(PREVIEW_METHOD, &params),
            expected_session_rev: self.session_rev,
            server_timestamp_ms: server_ms,
            content_edition,
            events: vec![LearnerEventPayload::PreviewCommand {
                session_id,
                pack_sha256,
                action: action.to_owned(),
                argument: argument.map(str::to_owned),
            }],
            response_json: json!({"ok": true}),
        };
        let outcome = store
            .commit_command(input)
            .context("failed to persist preview command")?;
        self.session_rev = outcome.session_rev;
        Ok(())
    }

    fn commit_and_apply(
        &mut self,
        clock: &dyn PreviewClock,
        action: &str,
        argument: Option<&str>,
    ) -> Result<Option<TurnOutcome>> {
        self.commit_and_apply_with_id(clock, action, argument, Uuid::new_v4())
    }

    fn commit_and_apply_with_id(
        &mut self,
        clock: &dyn PreviewClock,
        action: &str,
        argument: Option<&str>,
        request_id: Uuid,
    ) -> Result<Option<TurnOutcome>> {
        let server_ms = self.next_timestamp_ms(clock);
        self.persist_action_with_id(action, argument, server_ms, request_id)?;
        self.apply_action(action, argument, server_ms)
    }

    fn apply_action(
        &mut self,
        action: &str,
        argument: Option<&str>,
        server_ms: i64,
    ) -> Result<Option<TurnOutcome>> {
        match action {
            ACTION_OPEN_TEACH => {
                let item_idx = self.resolve_item_arg(action, argument)?;
                let attempt_seq = self.next_attempt_seq;
                self.next_attempt_seq += 1;
                self.stage = Stage::Teach {
                    attempt_seq,
                    item_idx,
                };
                Ok(None)
            }
            ACTION_OPEN_REVIEW => {
                let item_idx = self.resolve_item_arg(action, argument)?;
                self.open_practice_stage(item_idx, DealMode::Review)?;
                Ok(None)
            }
            ACTION_OPEN_OPTIONAL => {
                let item_idx = self.resolve_item_arg(action, argument)?;
                self.optional_cursor = (item_idx + 1) % self.loaded.pack.items.len();
                self.open_practice_stage(item_idx, DealMode::Optional)?;
                Ok(None)
            }
            ACTION_BEGIN_PRACTICE => {
                let Stage::Teach {
                    attempt_seq,
                    item_idx,
                } = self.stage
                else {
                    bail!("invalid preview command {action:?} outside teach stage");
                };
                let item = &self.loaded.pack.items[item_idx];
                let session = GradeSession::with_side_tables(
                    item.lattice.clone(),
                    item.slot_host_partials.clone(),
                    item.sentence_alternatives.clone(),
                )
                .map_err(|err| anyhow::anyhow!("failed to start grade session: {err:?}"))?;
                self.stage = Stage::Practice(Box::new(AttemptState {
                    attempt_seq,
                    item_idx,
                    mode: DealMode::Teach,
                    session,
                    hint_shown: false,
                    evidence_ingested: false,
                }));
                Ok(None)
            }
            ACTION_SUBMIT => {
                let input = argument
                    .ok_or_else(|| anyhow::anyhow!("preview command {action:?} missing input"))?;
                let outcome = {
                    let Stage::Practice(attempt) = &mut self.stage else {
                        bail!("invalid preview command {action:?} outside practice stage");
                    };
                    attempt.session.submit(input).outcome
                };
                if let Stage::Practice(attempt) = &self.stage {
                    if attempt.session.status() != SessionStatus::InProgress {
                        self.finalize_practice(server_ms, false)?;
                    }
                }
                Ok(Some(outcome))
            }
            ACTION_HINT => {
                let Stage::Practice(attempt) = &mut self.stage else {
                    bail!("invalid preview command {action:?} outside practice stage");
                };
                // A preview item carries a single item-level hint string, so taint every
                // currently unfilled slot (leaving already-placed slots untouched).
                let mut slots: Vec<_> = self.loaded.pack.items[attempt.item_idx]
                    .lattice
                    .slots
                    .iter()
                    .map(|s| (s.display_order, s.id.clone()))
                    .collect();
                slots.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.as_str().cmp(b.1.as_str())));
                for (_, slot_id) in slots {
                    if !attempt.session.filled_slots().contains_key(&slot_id) {
                        let _ = attempt.session.apply_hint(&slot_id);
                    }
                }
                attempt.hint_shown = true;
                Ok(None)
            }
            ACTION_GIVE_UP => {
                {
                    let Stage::Practice(attempt) = &mut self.stage else {
                        bail!("invalid preview command {action:?} outside practice stage");
                    };
                    let _ = attempt.session.give_up_with_reveal(true);
                }
                self.finalize_practice(server_ms, true)?;
                Ok(None)
            }
            ACTION_CHALLENGE => {
                {
                    let Stage::Practice(attempt) = &mut self.stage else {
                        bail!("invalid preview command {action:?} outside practice stage");
                    };
                    let _ = attempt.session.challenge_unseen_alt(argument);
                }
                self.finalize_practice(server_ms, false)?;
                Ok(None)
            }
            ACTION_OFFER_OPTIONAL => {
                self.stage = Stage::OfferOptional;
                Ok(None)
            }
            other => bail!("unknown preview command action {other:?}"),
        }
    }

    fn resolve_item_arg(&self, action: &str, argument: Option<&str>) -> Result<usize> {
        let item_id = argument
            .ok_or_else(|| anyhow::anyhow!("preview command {action:?} missing item id"))?;
        self.item_index.get(item_id).copied().ok_or_else(|| {
            anyhow::anyhow!("preview command {action:?} references unknown item {item_id:?}")
        })
    }

    fn open_practice_stage(&mut self, item_idx: usize, mode: DealMode) -> Result<()> {
        let attempt_seq = self.next_attempt_seq;
        self.next_attempt_seq += 1;
        let item = &self.loaded.pack.items[item_idx];
        let session = GradeSession::with_side_tables(
            item.lattice.clone(),
            item.slot_host_partials.clone(),
            item.sentence_alternatives.clone(),
        )
        .map_err(|err| anyhow::anyhow!("failed to start grade session: {err:?}"))?;
        self.stage = Stage::Practice(Box::new(AttemptState {
            attempt_seq,
            item_idx,
            mode,
            session,
            hint_shown: false,
            evidence_ingested: false,
        }));
        Ok(())
    }

    fn finalize_practice(&mut self, server_ms: i64, answer_revealed: bool) -> Result<()> {
        let prev = std::mem::replace(&mut self.stage, Stage::OfferOptional);
        let Stage::Practice(mut attempt) = prev else {
            self.stage = prev;
            bail!("finalize_practice called outside practice stage");
        };

        let item_id = self.loaded.pack.items[attempt.item_idx].id.clone();
        let target_lp = self.loaded.pack.items[attempt.item_idx].target_lp.clone();
        self.introduced_items.insert(item_id.clone());
        self.introduced_lps.insert(target_lp.clone());
        self.last_served_seq
            .insert(item_id.clone(), attempt.attempt_seq);
        self.last_served_item = Some(item_id.clone());

        let view = attempt.session.learner_view();
        self.last_finalized_mode = Some(attempt.mode);
        self.last_finalized_metrics = Some(attempt.session.metrics());
        self.last_finalized_evidence.clear();
        if attempt.mode != DealMode::Optional && !attempt.evidence_ingested {
            let tick = ClockTick::from_millis_floor(server_ms);
            let opportunity_id = format!("preview:{}:{}", self.loaded.sha256, attempt.attempt_seq);
            for (lp_id, kind) in attempt.session.evidence() {
                // Keep teaching-on-screen first tries from entering SRS as unaided recall;
                // a delayed Review after cooldown earns UnaidedCorrect.
                let mapped_kind = match (attempt.mode, *kind) {
                    (DealMode::Teach, GradeEvidenceKind::UnaidedCorrect) => {
                        ScheduleEvidenceKind::AssistedOrHint
                    }
                    (_, other) => map_evidence_kind(other),
                };
                let event = EvidenceEvent {
                    opportunity_id: opportunity_id.clone(),
                    lp_id: lp_id.as_str().to_owned(),
                    kind: mapped_kind,
                    tick,
                };
                self.ingestor
                    .ingest(&self.scheduler, &event)
                    .with_context(|| {
                        format!("failed to ingest preview evidence for {}", lp_id.as_str())
                    })?;
                self.last_finalized_evidence
                    .push((lp_id.as_str().to_owned(), mapped_kind));
            }
            self.last_graded_tick.insert(item_id.clone(), tick);
            self.update_lapse_state(&item_id, &target_lp, attempt.mode, view.status);
            self.update_pending_lp_item(&target_lp, attempt.item_idx, attempt.mode, view.status);
            attempt.evidence_ingested = true;
        }

        self.stage = Stage::Resolved(ResolvedState {
            item_idx: attempt.item_idx,
            status: view.status,
            completed_sentence: view.completed_sentence,
            answer_revealed,
        });
        Ok(())
    }

    fn update_lapse_state(
        &mut self,
        item_id: &str,
        target_lp: &str,
        mode: DealMode,
        status: SessionStatus,
    ) {
        let state = self.lapse_state.entry(item_id.to_owned()).or_default();
        let target_kind = self
            .last_finalized_evidence
            .iter()
            .find(|(lp, _)| lp == target_lp)
            .map(|(_, kind)| *kind);

        match status {
            SessionStatus::GivenUp => {
                state.consecutive_failures = state.consecutive_failures.saturating_add(1);
                if state.consecutive_failures >= LEECH_RETEACH_THRESHOLD {
                    state.pending_reteach = true;
                }
                state.backoff_active = true;
            }
            SessionStatus::Completed => match target_kind {
                Some(ScheduleEvidenceKind::UnaidedCorrect) => {
                    state.consecutive_failures = 0;
                    state.pending_reteach = false;
                    state.backoff_active = false;
                }
                Some(ScheduleEvidenceKind::UnaidedError) => {
                    state.consecutive_failures = state.consecutive_failures.saturating_add(1);
                    if state.consecutive_failures >= LEECH_RETEACH_THRESHOLD {
                        state.pending_reteach = true;
                    }
                    state.backoff_active = true;
                }
                _ => {
                    // A completed scaffolded Teach returns the next due turn to Review
                    // after the standard cooldown; only UnaidedCorrect clears the streak.
                    if mode == DealMode::Teach {
                        state.pending_reteach = false;
                    }
                    state.backoff_active = false;
                }
            },
            SessionStatus::Abstained | SessionStatus::InProgress => {
                state.backoff_active = false;
            }
        }
    }

    fn item_cooldown_secs(&self, item_id: &str) -> i64 {
        let Some(state) = self.lapse_state.get(item_id) else {
            return DEFAULT_T_MIN_SAME_DAY_SECS;
        };
        if !state.backoff_active || state.consecutive_failures < LEECH_RETEACH_THRESHOLD {
            return DEFAULT_T_MIN_SAME_DAY_SECS;
        }
        let shift = (state.consecutive_failures - 1).min(20);
        DEFAULT_T_MIN_SAME_DAY_SECS
            .saturating_mul(1_i64 << shift)
            .min(MAX_LEECH_BACKOFF_SECS)
    }

    fn update_pending_lp_item(
        &mut self,
        target_lp: &str,
        item_idx: usize,
        mode: DealMode,
        status: SessionStatus,
    ) {
        let target_kind = self
            .last_finalized_evidence
            .iter()
            .find(|(lp, _)| lp == target_lp)
            .map(|(_, kind)| *kind);
        match (mode, status, target_kind) {
            (
                DealMode::Review,
                SessionStatus::Completed,
                Some(ScheduleEvidenceKind::UnaidedCorrect),
            ) => {
                self.lp_pending_review_item.remove(target_lp);
            }
            (DealMode::Teach | DealMode::Review, _, _) => {
                self.lp_pending_review_item
                    .insert(target_lp.to_owned(), item_idx);
            }
            (DealMode::Optional, _, _) => {}
        }
    }

    fn due_mode_for_item(&self, item_id: &str) -> DealMode {
        if !self.introduced_items.contains(item_id)
            || self
                .lapse_state
                .get(item_id)
                .is_some_and(|state| state.pending_reteach)
        {
            DealMode::Teach
        } else {
            DealMode::Review
        }
    }

    fn lp_cooldown_at(&self, target_lp: &str) -> Option<ClockTick> {
        self.lp_items
            .get(target_lp)?
            .iter()
            .filter_map(|&idx| {
                let id = &self.loaded.pack.items[idx].id;
                self.last_graded_tick
                    .get(id)
                    .map(|prev_tick| prev_tick.add_secs(self.item_cooldown_secs(id)))
            })
            .max()
    }

    fn lp_due_tick(&self, target_lp: &str) -> Option<ClockTick> {
        let cooldown_at = self.lp_cooldown_at(target_lp);
        match (self.ingestor.record(target_lp), cooldown_at) {
            (Some(rec), Some(cd)) => Some(rec.raw_due_at.max(rec.next_eligible_at).max(cd)),
            (Some(rec), None) if self.introduced_lps.contains(target_lp) => {
                Some(rec.raw_due_at.max(rec.next_eligible_at))
            }
            (Some(_), None) | (None, None) => None,
            (None, Some(cd)) => Some(cd),
        }
    }

    fn pick_due_item_for_lp(&self, target_lp: &str) -> Option<usize> {
        let indices = self.lp_items.get(target_lp)?;
        if let Some(&pending_idx) = self.lp_pending_review_item.get(target_lp) {
            return Some(pending_idx);
        }
        // Only surface a fresh sibling variant once the LP already has an FSRS
        // record (a delayed review cycle); before then, keep rotating introduced
        // items until the initial delayed review completes.
        if self.ingestor.record(target_lp).is_some() {
            if let Some(&unseen_idx) = indices.iter().find(|&&idx| {
                !self
                    .introduced_items
                    .contains(&self.loaded.pack.items[idx].id)
            }) {
                return Some(unseen_idx);
            }
        }
        indices
            .iter()
            .copied()
            .filter(|&idx| {
                self.introduced_items
                    .contains(&self.loaded.pack.items[idx].id)
            })
            .min_by_key(|&idx| {
                let id = &self.loaded.pack.items[idx].id;
                (self.last_served_seq.get(id).copied().unwrap_or(0), idx)
            })
            .or_else(|| indices.first().copied())
    }

    fn pick_due_review(&self, now_ms: i64) -> Option<usize> {
        let now_tick = ClockTick::from_millis_floor(now_ms);
        let mut best: Option<(ClockTick, bool, u64, usize)> = None;
        for lp in &self.lp_order {
            let Some(eligible_at) = self.lp_due_tick(lp) else {
                continue;
            };
            if now_tick < eligible_at {
                continue;
            }
            let Some(idx) = self.pick_due_item_for_lp(lp) else {
                continue;
            };
            let due_at = self
                .ingestor
                .record(lp)
                .map_or(eligible_at, |rec| rec.raw_due_at);
            let awaiting_verification = self.lp_pending_review_item.contains_key(lp)
                && self
                    .introduced_items
                    .contains(&self.loaded.pack.items[idx].id);
            let lp_served_seq = self
                .lp_items
                .get(lp)
                .into_iter()
                .flatten()
                .map(|&i| {
                    self.last_served_seq
                        .get(&self.loaded.pack.items[i].id)
                        .copied()
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            let key = (due_at, !awaiting_verification, lp_served_seq, idx);
            if best.is_none_or(|cur| key < cur) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, idx)| idx)
    }

    fn pick_due_presentation(&self, now_ms: i64) -> Option<(DealMode, usize)> {
        let idx = self.pick_due_review(now_ms)?;
        let mode = self.due_mode_for_item(&self.loaded.pack.items[idx].id);
        Some((mode, idx))
    }

    fn pick_scheduled_next(&self, now_ms: i64) -> Option<(DealMode, usize)> {
        if let Some(due) = self.pick_due_presentation(now_ms) {
            return Some(due);
        }
        for lp in &self.lp_order {
            if !self.introduced_lps.contains(lp) {
                if let Some(&idx) = self.lp_items.get(lp).and_then(|v| v.first()) {
                    return Some((DealMode::Teach, idx));
                }
            }
        }
        None
    }

    fn pick_optional_item(&self) -> usize {
        let len = self.loaded.pack.items.len();
        let candidate = self.optional_cursor % len;
        if len > 1
            && self
                .last_served_item
                .as_deref()
                .is_some_and(|id| id == self.loaded.pack.items[candidate].id)
        {
            (candidate + 1) % len
        } else {
            candidate
        }
    }

    fn advance_after_resolved(&mut self, clock: &dyn PreviewClock) -> Result<()> {
        self.advance_after_resolved_with_id(clock, Uuid::new_v4())
    }

    fn advance_after_resolved_with_id(
        &mut self,
        clock: &dyn PreviewClock,
        request_id: Uuid,
    ) -> Result<()> {
        let now_ms = self.next_timestamp_ms(clock);
        if let Some((mode, idx)) = self.pick_scheduled_next(now_ms) {
            let item_id = self.loaded.pack.items[idx].id.clone();
            self.persist_action_with_id(mode.action_name(), Some(&item_id), now_ms, request_id)?;
            self.apply_action(mode.action_name(), Some(&item_id), now_ms)?;
        } else {
            self.persist_action_with_id(ACTION_OFFER_OPTIONAL, None, now_ms, request_id)?;
            self.apply_action(ACTION_OFFER_OPTIONAL, None, now_ms)?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn set_max_columns(&mut self, max_columns: Option<usize>) {
        self.max_columns = max_columns.map(|cols| cols.max(MIN_DISPLAY_COLUMNS));
    }

    #[allow(dead_code)]
    pub fn max_columns(&self) -> Option<usize> {
        self.max_columns
    }

    #[allow(dead_code)]
    pub fn render_stage(&self, out: &mut dyn Write) -> Result<()> {
        let mut emitter = LineEmitter::new(out, self.max_columns, false, false);
        self.render_current_stage(&mut emitter)?;
        emitter.flush()
    }

    #[allow(dead_code)]
    fn run_loop(
        &mut self,
        clock: &dyn PreviewClock,
        reader: &mut dyn BufRead,
        out: &mut dyn Write,
    ) -> Result<()> {
        self.run_loop_with_options(clock, reader, out, PreviewOptions::default())
    }

    #[allow(dead_code)]
    pub fn run_loop_with_options(
        &mut self,
        clock: &dyn PreviewClock,
        reader: &mut dyn BufRead,
        out: &mut dyn Write,
        options: PreviewOptions,
    ) -> Result<()> {
        let signal = ShutdownSignal::new();
        self.run_loop_with_signal(clock, reader, out, options, &signal)
    }

    #[allow(dead_code)]
    pub fn run_loop_with_signal(
        &mut self,
        clock: &dyn PreviewClock,
        reader: &mut dyn BufRead,
        out: &mut dyn Write,
        options: PreviewOptions,
        signal: &ShutdownSignal,
    ) -> Result<()> {
        let restore_config = TerminalRestoreConfig {
            linear: options.linear_confirm,
            no_color: true,
            interactive_ansi: false,
        };
        let mut guard = TerminalRestoreGuard::new(out, restore_config);
        self.run_loop_inner(
            clock,
            reader,
            *guard.writer_mut(),
            options,
            options.linear_confirm,
            signal,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_loop_inner(
        &mut self,
        clock: &dyn PreviewClock,
        reader: &mut dyn BufRead,
        out: &mut dyn Write,
        options: PreviewOptions,
        echo_newline_after_prompt: bool,
        signal: &ShutdownSignal,
        mut width_provider: Option<&mut dyn FnMut() -> Option<usize>>,
    ) -> Result<()> {
        self.ensure_loop_started(clock)?;

        let mut emitter = LineEmitter::new(
            out,
            self.max_columns,
            options.linear_confirm,
            echo_newline_after_prompt,
        );
        emitter.emit_role(LinearRole::Prompt, &format!("[{}]", self.labels().preview))?;
        self.render_current_stage(&mut emitter)?;

        let mut ui = LoopUiState {
            linear_confirm: options.linear_confirm,
            ..LoopUiState::default()
        };
        let mut line = String::new();
        loop {
            if signal.is_requested() {
                break;
            }
            emitter.write_prompt()?;
            let n = loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(n) => break Some(n),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                        if let Some(provider) = width_provider.as_deref_mut() {
                            if let Some(cols) = provider() {
                                self.set_max_columns(Some(cols));
                                emitter.set_max_columns(self.max_columns);
                            }
                        }
                        if signal.is_requested() {
                            break None;
                        }
                    }
                    Err(err) => return Err(err.into()),
                }
            };
            if let Some(provider) = width_provider.as_deref_mut() {
                if let Some(cols) = provider() {
                    self.set_max_columns(Some(cols));
                    emitter.set_max_columns(self.max_columns);
                }
            }
            let Some(n) = n else {
                emitter.finish_prompt_input(true)?;
                break;
            };
            if signal.is_requested() {
                emitter.finish_prompt_input(n == 0)?;
                break;
            }
            if n == 0 {
                emitter.finish_prompt_input(true)?;
                break;
            }
            emitter.finish_prompt_input(false)?;
            let raw = line.trim_end_matches(['\r', '\n']);
            if self.process_raw_line(clock, raw, &mut ui, &mut emitter)? {
                break;
            }
        }

        if self.store.is_some() {
            emitter.emit_role(LinearRole::Result, &self.labels().saved)?;
        }
        emitter.flush()?;
        Ok(())
    }

    fn ensure_loop_started(&mut self, clock: &dyn PreviewClock) -> Result<()> {
        if matches!(self.stage, Stage::Unstarted) {
            self.advance_after_resolved(clock)?;
        } else if matches!(self.stage, Stage::OfferOptional) {
            let now_ms = self.next_timestamp_ms(clock);
            if let Some((mode, due_idx)) = self.pick_due_presentation(now_ms) {
                let item_id = self.loaded.pack.items[due_idx].id.clone();
                self.persist_action(mode.action_name(), Some(&item_id), now_ms)?;
                self.apply_action(mode.action_name(), Some(&item_id), now_ms)?;
            }
        }
        Ok(())
    }

    fn process_raw_line(
        &mut self,
        clock: &dyn PreviewClock,
        raw: &str,
        ui: &mut LoopUiState,
        out: &mut LineEmitter<'_>,
    ) -> Result<bool> {
        if is_interrupt_or_eof_line(raw) {
            ui.pending_confirm = None;
            ui.menu_open = false;
            return Ok(true);
        }
        if raw.chars().any(char::is_control) {
            ui.pending_confirm = None;
            out.emit_role(LinearRole::Result, &self.labels().not_placed)?;
            return Ok(false);
        }

        let trimmed = raw.trim();
        let parsed = parse_command(trimmed);
        if matches!(parsed, ParsedCommand::Quit) {
            return Ok(true);
        }
        if ui.pending_confirm.is_some() {
            if matches!(parsed, ParsedCommand::Empty) {
                if let Some(confirmed) = ui.pending_confirm.take() {
                    self.submit_practice_text(clock, &confirmed, out)?;
                }
                return Ok(false);
            }
            ui.pending_confirm = None;
        }
        if ui.menu_open {
            return self.handle_menu_input(clock, trimmed, parsed, ui, out);
        }
        self.handle_command(clock, parsed, ui, out)
    }

    fn handle_menu_input(
        &mut self,
        clock: &dyn PreviewClock,
        trimmed: &str,
        parsed: ParsedCommand<'_>,
        ui: &mut LoopUiState,
        out: &mut LineEmitter<'_>,
    ) -> Result<bool> {
        if let Some(digit) = parse_menu_digit(trimmed) {
            return self.dispatch_menu_digit(clock, digit, ui, out);
        }
        match parsed {
            ParsedCommand::Empty | ParsedCommand::Input(_) => {
                self.render_menu(out)?;
                Ok(false)
            }
            cmd => {
                ui.menu_open = false;
                self.handle_command(clock, cmd, ui, out)
            }
        }
    }

    fn dispatch_menu_digit(
        &mut self,
        clock: &dyn PreviewClock,
        digit: u8,
        ui: &mut LoopUiState,
        out: &mut LineEmitter<'_>,
    ) -> Result<bool> {
        match &self.stage {
            Stage::Practice(attempt) => match digit {
                1 => {
                    ui.menu_open = false;
                    let view = attempt.session.learner_view();
                    render_so_far(self.labels(), &view, out)?;
                    Ok(false)
                }
                2 => {
                    ui.menu_open = false;
                    self.handle_command(clock, ParsedCommand::Hint, ui, out)
                }
                3 => {
                    ui.menu_open = false;
                    self.handle_command(clock, ParsedCommand::GiveUp, ui, out)
                }
                4 => {
                    ui.menu_open = false;
                    self.handle_command(clock, ParsedCommand::Challenge(None), ui, out)
                }
                5 => Ok(true),
                _ => {
                    self.render_menu(out)?;
                    Ok(false)
                }
            },
            Stage::Resolved(_) => match digit {
                1 => {
                    ui.menu_open = false;
                    self.handle_command(clock, ParsedCommand::Next, ui, out)
                }
                2 => {
                    ui.menu_open = false;
                    self.handle_command(clock, ParsedCommand::GiveUp, ui, out)
                }
                3 => Ok(true),
                _ => {
                    self.render_menu(out)?;
                    Ok(false)
                }
            },
            Stage::OfferOptional => match digit {
                1 => Ok(true),
                2 => {
                    ui.menu_open = false;
                    self.handle_command(clock, ParsedCommand::Next, ui, out)
                }
                _ => {
                    self.render_menu(out)?;
                    Ok(false)
                }
            },
            Stage::Teach { .. } | Stage::Unstarted => {
                ui.menu_open = false;
                Ok(false)
            }
        }
    }

    fn handle_command(
        &mut self,
        clock: &dyn PreviewClock,
        cmd: ParsedCommand<'_>,
        ui: &mut LoopUiState,
        out: &mut LineEmitter<'_>,
    ) -> Result<bool> {
        match &self.stage {
            Stage::Teach { .. } => match cmd {
                ParsedCommand::Empty | ParsedCommand::Next => {
                    self.commit_and_apply(clock, ACTION_BEGIN_PRACTICE, None)?;
                    self.render_current_stage(out)?;
                }
                _ => {
                    out.emit_role(LinearRole::Result, &self.labels().continue_label)?;
                }
            },
            Stage::Practice(_) => match cmd {
                ParsedCommand::Empty => {
                    ui.menu_open = true;
                    self.render_menu(out)?;
                }
                ParsedCommand::Next => {
                    out.emit_role(LinearRole::Result, &self.labels().actions)?;
                }
                ParsedCommand::Hint => {
                    let (item_idx, already_shown) = match &self.stage {
                        Stage::Practice(attempt) => (attempt.item_idx, attempt.hint_shown),
                        _ => unreachable!(),
                    };
                    if !already_shown {
                        self.commit_and_apply(clock, ACTION_HINT, None)?;
                    }
                    let hint = &self.loaded.pack.items[item_idx].hint;
                    out.emit_role(
                        LinearRole::Result,
                        &format!("{}: {hint}", self.labels().hint),
                    )?;
                }
                ParsedCommand::GiveUp => {
                    self.commit_and_apply(clock, ACTION_GIVE_UP, None)?;
                    self.render_resolved_outcome(out)?;
                }
                ParsedCommand::Challenge(opt_arg) => {
                    let converted = opt_arg.map(convert_line_with_input_engine);
                    self.commit_and_apply(clock, ACTION_CHALLENGE, converted.as_deref())?;
                    self.render_resolved_outcome(out)?;
                }
                ParsedCommand::Input(text) => {
                    let converted = convert_line_with_input_engine(text);
                    if converted.trim().is_empty() {
                        out.emit_role(LinearRole::Result, &self.labels().actions)?;
                        return Ok(false);
                    }
                    if converted.chars().any(|c| c.is_ascii_alphabetic()) {
                        out.emit_role(LinearRole::Result, &format!("  -> {converted}"))?;
                        out.emit_role(LinearRole::Result, &self.labels().actions)?;
                        return Ok(false);
                    }
                    if ui.linear_confirm && converted != text {
                        out.emit_role(LinearRole::Result, &format!("  -> {converted}"))?;
                        out.emit_role(LinearRole::Result, &self.labels().continue_label)?;
                        ui.pending_confirm = Some(converted);
                        return Ok(false);
                    }
                    if converted != text {
                        out.emit_role(LinearRole::Result, &format!("  -> {converted}"))?;
                    }
                    self.submit_practice_text(clock, &converted, out)?;
                }
                ParsedCommand::Quit => return Ok(true),
            },
            Stage::Resolved(_) => match cmd {
                ParsedCommand::Empty => {
                    ui.menu_open = true;
                    self.render_menu(out)?;
                }
                ParsedCommand::Next => {
                    self.advance_after_resolved(clock)?;
                    self.render_current_stage(out)?;
                }
                ParsedCommand::GiveUp => {
                    let item_idx = match &mut self.stage {
                        Stage::Resolved(resolved) => {
                            resolved.answer_revealed = true;
                            resolved.item_idx
                        }
                        _ => unreachable!(),
                    };
                    let answer = &self.loaded.pack.items[item_idx].answer;
                    out.emit_role(
                        LinearRole::Result,
                        &format!("{}: {answer}", self.labels().answer),
                    )?;
                }
                _ => {
                    out.emit_role(LinearRole::Result, &self.labels().actions)?;
                }
            },
            Stage::OfferOptional => match cmd {
                ParsedCommand::Empty => {
                    ui.menu_open = true;
                    self.render_menu(out)?;
                }
                ParsedCommand::Next => {
                    self.open_after_optional(clock)?;
                    self.render_current_stage(out)?;
                }
                ParsedCommand::Input(text) => match parse_menu_digit(text) {
                    Some(1) => return Ok(true),
                    Some(2) => {
                        self.open_after_optional(clock)?;
                        self.render_current_stage(out)?;
                    }
                    _ => {
                        self.render_current_stage(out)?;
                    }
                },
                ParsedCommand::Quit => return Ok(true),
                _ => {
                    self.render_current_stage(out)?;
                }
            },
            Stage::Unstarted => {}
        }
        Ok(false)
    }

    fn open_after_optional(&mut self, clock: &dyn PreviewClock) -> Result<()> {
        let now_ms = self.next_timestamp_ms(clock);
        if let Some((mode, due_idx)) = self.pick_due_presentation(now_ms) {
            let item_id = self.loaded.pack.items[due_idx].id.clone();
            self.persist_action(mode.action_name(), Some(&item_id), now_ms)?;
            self.apply_action(mode.action_name(), Some(&item_id), now_ms)?;
        } else {
            let opt_idx = self.pick_optional_item();
            let item_id = self.loaded.pack.items[opt_idx].id.clone();
            self.persist_action(ACTION_OPEN_OPTIONAL, Some(&item_id), now_ms)?;
            self.apply_action(ACTION_OPEN_OPTIONAL, Some(&item_id), now_ms)?;
        }
        Ok(())
    }

    fn submit_practice_text(
        &mut self,
        clock: &dyn PreviewClock,
        converted: &str,
        out: &mut LineEmitter<'_>,
    ) -> Result<()> {
        let outcome = self.commit_and_apply(clock, ACTION_SUBMIT, Some(converted))?;
        match &self.stage {
            Stage::Resolved(_) => self.render_resolved_outcome(out)?,
            Stage::Practice(attempt) => {
                let mut show_valid_action = false;
                if let Some(outcome) = &outcome {
                    render_turn_feedback(self.labels(), outcome, out)?;
                    show_valid_action = is_unplaced_outcome(outcome);
                }
                render_so_far(self.labels(), &attempt.session.learner_view(), out)?;
                if show_valid_action {
                    out.emit_role(LinearRole::Result, "  /valid (:challenge)")?;
                    out.emit_role(LinearRole::Result, &self.labels().actions)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn render_menu(&self, out: &mut LineEmitter<'_>) -> Result<()> {
        let labels = self.labels();
        match &self.stage {
            Stage::Practice(_) => {
                out.emit_role(LinearRole::Prompt, &format!("  1  {}", labels.practice))?;
                out.emit_role(LinearRole::Prompt, &format!("  2  /hint ({})", labels.hint))?;
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("  3  /show ({})", labels.answer),
                )?;
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("  4  /valid ({})", labels.challenge),
                )?;
                out.emit_role(LinearRole::Prompt, &format!("  5  /stop ({})", labels.stop))?;
            }
            Stage::Resolved(_) => {
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("  1  /next ({})", labels.continue_label),
                )?;
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("  2  /show ({})", labels.answer),
                )?;
                out.emit_role(LinearRole::Prompt, &format!("  3  /stop ({})", labels.stop))?;
            }
            Stage::OfferOptional => {
                out.emit_role(LinearRole::Prompt, &format!("  1  /stop ({})", labels.stop))?;
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("  2  /next ({})", labels.again),
                )?;
            }
            Stage::Teach { .. } | Stage::Unstarted => {}
        }
        Ok(())
    }

    fn render_current_stage(&self, out: &mut LineEmitter<'_>) -> Result<()> {
        let labels = self.labels();
        match &self.stage {
            Stage::Teach { item_idx, .. } => {
                let item = &self.loaded.pack.items[*item_idx];
                out.emit_role(LinearRole::Prompt, &format!("[{}]", labels.teach))?;
                out.emit_role(LinearRole::Prompt, &item.explanation)?;
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("{}: {}", labels.example, item.example),
                )?;
                for gloss in &item.support {
                    out.emit_role(LinearRole::Prompt, &format!("  - {gloss}"))?;
                }
                out.emit_role(LinearRole::Prompt, &labels.continue_label)?;
            }
            Stage::Practice(attempt) => {
                let item = &self.loaded.pack.items[attempt.item_idx];
                let header = match attempt.mode {
                    DealMode::Teach => &labels.practice,
                    DealMode::Review => &labels.review,
                    DealMode::Optional => &labels.again,
                };
                out.emit_role(LinearRole::Prompt, &format!("[{header}]"))?;
                out.emit_role(LinearRole::Prompt, &item.prompt)?;
                out.emit_linear_only(
                    LinearRole::Register,
                    &linear_register_body(&item.lattice.register_policy),
                )?;
                if attempt.mode != DealMode::Review {
                    for gloss in &item.support {
                        out.emit_role(LinearRole::Prompt, &format!("  - {gloss}"))?;
                    }
                }
                if attempt.hint_shown {
                    out.emit_role(
                        LinearRole::Result,
                        &format!("{}: {}", labels.hint, item.hint),
                    )?;
                }
                render_so_far(labels, &attempt.session.learner_view(), out)?;
                out.emit_role(LinearRole::Prompt, &labels.actions)?;
            }
            Stage::Resolved(_) => {
                self.render_resolved_outcome(out)?;
            }
            Stage::OfferOptional => {
                out.emit_role(LinearRole::Prompt, &labels.stop)?;
                out.emit_role(LinearRole::Prompt, "  1  /stop")?;
                out.emit_role(
                    LinearRole::Prompt,
                    &format!("  2  /next ({})", labels.again),
                )?;
                out.emit_role(LinearRole::Prompt, &labels.actions)?;
            }
            Stage::Unstarted => {}
        }
        Ok(())
    }

    fn render_resolved_outcome(&self, out: &mut LineEmitter<'_>) -> Result<()> {
        let labels = self.labels();
        let Stage::Resolved(resolved) = &self.stage else {
            return Ok(());
        };
        let item = &self.loaded.pack.items[resolved.item_idx];
        match resolved.status {
            SessionStatus::Completed => {
                out.emit_role(LinearRole::Result, &labels.complete)?;
                if let Some(sentence) = &resolved.completed_sentence {
                    out.emit_role(LinearRole::Result, &format!("  {sentence}"))?;
                }
            }
            SessionStatus::Abstained => {
                out.emit_role(LinearRole::Result, &labels.challenge)?;
            }
            SessionStatus::GivenUp => {
                out.emit_role(
                    LinearRole::Result,
                    &format!("{}: {}", labels.answer, item.answer),
                )?;
            }
            SessionStatus::InProgress => {}
        }
        if resolved.answer_revealed && resolved.status != SessionStatus::GivenUp {
            out.emit_role(
                LinearRole::Result,
                &format!("{}: {}", labels.answer, item.answer),
            )?;
        }
        out.emit_role(LinearRole::Prompt, &labels.actions)?;
        Ok(())
    }
}

fn parse_command(trimmed: &str) -> ParsedCommand<'_> {
    if trimmed.is_empty() {
        return ParsedCommand::Empty;
    }
    if let Some(rest) = trimmed.strip_prefix([':', '：', '/', '／']) {
        let rest = rest.trim();
        match rest {
            "hint" => return ParsedCommand::Hint,
            "giveup" | "show" => return ParsedCommand::GiveUp,
            "next" => return ParsedCommand::Next,
            "quit" | "stop" => return ParsedCommand::Quit,
            "challenge" | "valid" => return ParsedCommand::Challenge(None),
            _ => {}
        }
        if let Some(after) = rest
            .strip_prefix("challenge")
            .or_else(|| rest.strip_prefix("valid"))
        {
            if after.chars().next().is_some_and(char::is_whitespace) {
                let arg = after.trim();
                if !arg.is_empty() {
                    return ParsedCommand::Challenge(Some(arg));
                }
            }
        }
    }
    ParsedCommand::Input(trimmed)
}

fn parse_menu_digit(trimmed: &str) -> Option<u8> {
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    match ch {
        '0'..='9' => Some(ch as u8 - b'0'),
        '\u{FF10}'..='\u{FF19}' => Some((ch as u32 - 0xFF10) as u8),
        _ => None,
    }
}

fn is_unplaced_outcome(outcome: &TurnOutcome) -> bool {
    matches!(
        outcome,
        TurnOutcome::Unrecognized { .. }
            | TurnOutcome::RejectedContrastNearMiss { .. }
            | TurnOutcome::RejectedRegisterMismatch { .. }
            | TurnOutcome::RejectedBranchConflict { .. }
            | TurnOutcome::RejectedOrderingViolation { .. }
            | TurnOutcome::RejectedLoneFragment { .. }
    )
}

fn convert_line_with_input_engine(line: &str) -> String {
    let mut engine = InputEngine::default();
    for ch in line.chars() {
        engine.push_key(ch);
    }
    engine.enter().unwrap_or_default()
}

fn linear_register_body(policy: &RegisterPolicy) -> String {
    match policy {
        RegisterPolicy::Required { required, .. } => {
            format!("{}, required.", required.as_branch_value())
        }
        RegisterPolicy::Any | RegisterPolicy::PreferredAllowAlternate { .. } => {
            "your choice.".to_owned()
        }
    }
}

fn render_so_far(
    labels: &PreviewLabels,
    view: &LearnerView,
    out: &mut LineEmitter<'_>,
) -> Result<()> {
    let partial = if !view.collapsed_partial.is_empty() {
        view.collapsed_partial.as_str()
    } else if view.more_needed {
        "___"
    } else {
        ""
    };
    let body = format!("{}: {}", labels.so_far, partial);
    out.emit_role(LinearRole::SoFar, &body)
}

fn render_turn_feedback(
    labels: &PreviewLabels,
    outcome: &TurnOutcome,
    out: &mut LineEmitter<'_>,
) -> Result<()> {
    match outcome {
        TurnOutcome::Filled { .. } => out.emit_role(LinearRole::Result, &labels.placed)?,
        TurnOutcome::AlreadyFilledNoOp { .. } => {
            out.emit_role(LinearRole::Result, &labels.duplicate)?
        }
        TurnOutcome::RejectedLoneFragment { .. } => {
            out.emit_role(LinearRole::Result, &labels.bind)?
        }
        TurnOutcome::RejectedRegisterMismatch { required, .. } => {
            out.emit_role(
                LinearRole::Result,
                &format!(
                    "{} ({})",
                    labels.register_mismatch,
                    required.as_branch_value()
                ),
            )?;
        }
        TurnOutcome::RejectedBranchConflict { branch_key, .. } => {
            if branch_key == "register" {
                out.emit_role(LinearRole::Result, &labels.register_mismatch)?;
            } else {
                out.emit_role(LinearRole::Result, &labels.not_placed)?;
            }
        }
        TurnOutcome::RejectedOrderingViolation { .. } => {
            out.emit_role(LinearRole::Result, &labels.order)?
        }
        TurnOutcome::RejectedContrastNearMiss { .. } | TurnOutcome::Unrecognized { .. } => {
            out.emit_role(LinearRole::Result, &labels.not_placed)?;
        }
        TurnOutcome::EmptyInputNoOp | TurnOutcome::SessionAlreadyFinalized { .. } => {
            out.emit_role(LinearRole::Result, &labels.actions)?;
        }
    }
    Ok(())
}

fn map_evidence_kind(kind: GradeEvidenceKind) -> ScheduleEvidenceKind {
    match kind {
        GradeEvidenceKind::UnaidedCorrect => ScheduleEvidenceKind::UnaidedCorrect,
        GradeEvidenceKind::UnaidedError => ScheduleEvidenceKind::UnaidedError,
        GradeEvidenceKind::AssistedOrHint => ScheduleEvidenceKind::AssistedOrHint,
        GradeEvidenceKind::ExposedOnly => ScheduleEvidenceKind::ExposedOnly,
        GradeEvidenceKind::Unobserved => ScheduleEvidenceKind::Unobserved,
        GradeEvidenceKind::AbstainUnseenAlt => ScheduleEvidenceKind::AbstainUnseenAlt,
    }
}

/// Minimum supported display width when column-wrapping is active.
pub const MIN_DISPLAY_COLUMNS: usize = 20;

/// Zero-indexed cursor coordinates `(row, col)` within a wrapped terminal viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CursorPosition {
    pub row: usize,
    pub col: usize,
}

/// Parse an optional terminal width (for example from `COLUMNS`).
/// Returns `None` when empty, invalid, or zero; otherwise clamps to `>= MIN_DISPLAY_COLUMNS`.
pub fn parse_display_columns(raw: &str) -> Option<usize> {
    let parsed = raw.trim().parse::<usize>().ok()?;
    if parsed == 0 {
        return None;
    }
    Some(parsed.max(MIN_DISPLAY_COLUMNS))
}

/// Read and clamp the `COLUMNS` environment variable, if present and valid.
pub fn display_columns_from_env() -> Option<usize> {
    let raw = std::env::var("COLUMNS").ok()?;
    parse_display_columns(&raw)
}

/// Parse column count from POSIX `stty size` output (`"<rows> <cols>\n"`).
/// Returns `None` when malformed or zero; otherwise clamps to `>= MIN_DISPLAY_COLUMNS`.
pub fn parse_stty_size_columns(raw: &str) -> Option<usize> {
    let mut parts = raw.split_whitespace();
    let _rows = parts.next()?.parse::<usize>().ok()?;
    let cols = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    parse_display_columns(cols)
}

/// Read the current TTY column width from `stdin` without mutating `termios`
/// or requiring `unsafe` `ioctl` calls (`CLI-16`, `CLI-23`).
///
/// Only runs on Unix when `stdin` is a terminal and delegates to read-only
/// `stty size`. Returns `None` when unavailable, non-TTY, or zero-width.
pub fn tty_columns_from_stdin() -> Option<usize> {
    #[cfg(unix)]
    {
        use std::process::{Command, Stdio};

        if !io::stdin().is_terminal() {
            return None;
        }
        let output = Command::new("stty")
            .arg("size")
            .stdin(Stdio::inherit())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = std::str::from_utf8(&output.stdout).ok()?;
        parse_stty_size_columns(text)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Pure-Rust Unicode terminal cell width following East Asian Width (UAX #11)
/// and standard combining-mark zero-width conventions.
pub fn char_display_width(ch: char) -> usize {
    if is_zero_width_char(ch) {
        return 0;
    }
    if is_wide_char(ch) {
        return 2;
    }
    1
}

/// Split `text` into display grapheme clusters so combining marks, variation
/// selectors, ZWJ sequences, and half-width Katakana voiced marks (`ﾞ`/`ﾟ`)
/// remain attached to their preceding base character.
pub fn grapheme_clusters(text: &str) -> Vec<&str> {
    let mut clusters = Vec::new();
    let mut iter = text.char_indices().peekable();
    while let Some((start, first)) = iter.next() {
        let mut end = start + first.len_utf8();
        if first == '\r' {
            if let Some(&(next_idx, '\n')) = iter.peek() {
                end = next_idx + 1;
                iter.next();
            }
            clusters.push(&text[start..end]);
            continue;
        }
        if first == '\n' {
            clusters.push(&text[start..end]);
            continue;
        }
        let mut prev_ch = first;
        let mut prev_was_zwj = first == '\u{200D}';
        while let Some(&(next_idx, next_ch)) = iter.peek() {
            if next_ch == '\n' || next_ch == '\r' {
                break;
            }
            if prev_was_zwj {
                end = next_idx + next_ch.len_utf8();
                prev_ch = next_ch;
                prev_was_zwj = next_ch == '\u{200D}';
                iter.next();
                continue;
            }
            let attaches_halfwidth_voiced = matches!(next_ch, '\u{FF9E}' | '\u{FF9F}')
                && ('\u{FF66}'..='\u{FF9D}').contains(&prev_ch);
            if attaches_halfwidth_voiced || is_grapheme_extend(next_ch) {
                end = next_idx + next_ch.len_utf8();
                prev_ch = next_ch;
                prev_was_zwj = next_ch == '\u{200D}';
                iter.next();
                continue;
            }
            break;
        }
        clusters.push(&text[start..end]);
    }
    clusters
}

/// Terminal display width of a single grapheme cluster.
pub fn grapheme_display_width(cluster: &str) -> usize {
    cluster.chars().map(char_display_width).sum()
}

/// Total terminal display width of `text` in columns.
pub fn str_display_width(text: &str) -> usize {
    grapheme_clusters(text)
        .into_iter()
        .map(grapheme_display_width)
        .sum()
}

/// Wrap `text` to at most `max_cols` display columns per output line without
/// ever splitting a wide character or a base+combining grapheme cluster.
pub fn wrap_display_columns(text: &str, max_cols: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        lines.extend(wrap_single_line(raw_line, max_cols, max_cols));
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// Compute exact terminal `(row, col)` cursor position after rendering `prefix`
/// followed by `input_buffer` inside a `cols`-column viewport.
pub fn cursor_position_after(prefix: &str, input_buffer: &str, cols: usize) -> CursorPosition {
    let width_limit = cols.max(1);
    let mut combined = String::with_capacity(prefix.len() + input_buffer.len());
    combined.push_str(prefix);
    combined.push_str(input_buffer);

    let mut row = 0usize;
    let mut col = 0usize;
    for cluster in grapheme_clusters(&combined) {
        if cluster == "\n" || cluster == "\r\n" {
            row += 1;
            col = 0;
            continue;
        }
        let w = grapheme_display_width(cluster);
        if w == 0 {
            continue;
        }
        if col > 0 && col + w > width_limit {
            row += 1;
            col = 0;
        }
        col += w;
        if col >= width_limit {
            row += col / width_limit;
            col %= width_limit;
        }
    }
    CursorPosition { row, col }
}

/// Compute the zero-indexed terminal display column after `prefix` and `input_buffer`
/// inside a `cols`-column viewport.
pub fn cursor_column_after(prefix: &str, input_buffer: &str, cols: usize) -> usize {
    cursor_position_after(prefix, input_buffer, cols).col
}

/// Stateful interactive preview viewport combining [`PreviewEngine`] with a live
/// [`InputEngine`] buffer and dynamic terminal width resizing (`CLI-16`).
pub struct PreviewViewport {
    engine: PreviewEngine,
    input: InputEngine,
    ui: LoopUiState,
    cols: usize,
}

impl PreviewViewport {
    pub fn new(mut engine: PreviewEngine, options: PreviewOptions, cols: usize) -> Self {
        let clamped = cols.max(MIN_DISPLAY_COLUMNS);
        engine.set_max_columns(Some(clamped));
        Self {
            engine,
            input: InputEngine::default(),
            ui: LoopUiState {
                linear_confirm: options.linear_confirm,
                ..LoopUiState::default()
            },
            cols: clamped,
        }
    }

    pub fn ensure_started(&mut self, clock: &dyn PreviewClock) -> Result<()> {
        self.engine.ensure_loop_started(clock)
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn engine(&self) -> &PreviewEngine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut PreviewEngine {
        &mut self.engine
    }

    pub fn input(&self) -> &InputEngine {
        &self.input
    }

    pub fn input_mut(&mut self) -> &mut InputEngine {
        &mut self.input
    }

    pub fn pending_confirm(&self) -> Option<&str> {
        self.ui.pending_confirm.as_deref()
    }

    pub fn is_menu_open(&self) -> bool {
        self.ui.menu_open
    }

    pub fn push_key(&mut self, ch: char) {
        self.input.push_key(ch);
    }

    pub fn backspace(&mut self) {
        self.input.backspace();
    }

    pub fn composition_start(&mut self) {
        self.input.composition_start();
    }

    pub fn composition_update(&mut self, preedit: &str) {
        self.input.composition_update(preedit);
    }

    pub fn composition_end(&mut self, text: &str) {
        self.input.composition_end(text);
    }

    pub fn composition_cancel(&mut self) {
        self.input.composition_cancel();
    }

    pub fn cursor_position(&self) -> CursorPosition {
        let prefix = if self.ui.linear_confirm {
            LinearRole::Answer.prefix()
        } else {
            "> "
        };
        cursor_position_after(prefix, &self.input.display_text(), self.cols)
    }

    /// Re-render the active stage, menu/confirm status, and in-progress input line
    /// wrapped to `self.cols` without mutating any input or session state.
    pub fn render_screen(&self) -> Result<String> {
        let mut buf = Vec::new();
        {
            let mut emitter =
                LineEmitter::new(&mut buf, Some(self.cols), self.ui.linear_confirm, false);
            self.engine.render_current_stage(&mut emitter)?;
            if self.ui.menu_open {
                self.engine.render_menu(&mut emitter)?;
            }
            if let Some(pending) = &self.ui.pending_confirm {
                emitter.emit_role(LinearRole::Result, &format!("  -> {pending}"))?;
                emitter.emit_role(LinearRole::Result, &self.engine.labels().continue_label)?;
            }
            if self.ui.linear_confirm {
                emitter.emit_role(LinearRole::Answer, &self.input.display_text())?;
            } else {
                emitter.emit_role(
                    LinearRole::Answer,
                    &format!("> {}", self.input.display_text()),
                )?;
            }
            emitter.flush()?;
        }
        String::from_utf8(buf).context("rendered preview viewport must be valid UTF-8")
    }

    /// Resize the viewport to `new_cols`, re-wrapping output while preserving the
    /// in-progress input buffer, pending confirmation, placed slots, and prompt state.
    pub fn resize(&mut self, new_cols: usize) -> Result<String> {
        self.cols = new_cols.max(MIN_DISPLAY_COLUMNS);
        self.engine.set_max_columns(Some(self.cols));
        self.render_screen()
    }

    /// Commit the live [`InputEngine`] buffer on Enter (no-op while an OS IME
    /// composition is active) and dispatch through the preview loop state machine.
    pub fn submit_enter(&mut self, clock: &dyn PreviewClock, out: &mut dyn Write) -> Result<bool> {
        if self.input.is_composing() {
            return Ok(false);
        }
        let raw = self.input.enter().unwrap_or_default();
        self.submit_raw_line(clock, &raw, out)
    }

    /// Dispatch a raw line (for commands or line-mode romaji) through the preview loop
    /// state machine wrapped at the current viewport width.
    pub fn submit_raw_line(
        &mut self,
        clock: &dyn PreviewClock,
        raw: &str,
        out: &mut dyn Write,
    ) -> Result<bool> {
        let mut emitter = LineEmitter::new(out, Some(self.cols), self.ui.linear_confirm, false);
        let quit = self
            .engine
            .process_raw_line(clock, raw, &mut self.ui, &mut emitter)?;
        emitter.flush()?;
        Ok(quit)
    }
}

struct LineEmitter<'a> {
    out: &'a mut dyn Write,
    max_columns: Option<usize>,
    pending_prompt_width: usize,
    linear: bool,
    echo_newline_after_prompt: bool,
}

impl<'a> LineEmitter<'a> {
    fn new(
        out: &'a mut dyn Write,
        max_columns: Option<usize>,
        linear: bool,
        echo_newline_after_prompt: bool,
    ) -> Self {
        Self {
            out,
            max_columns,
            pending_prompt_width: 0,
            linear,
            echo_newline_after_prompt,
        }
    }

    fn set_max_columns(&mut self, max_columns: Option<usize>) {
        self.max_columns = max_columns;
    }

    fn write_prompt(&mut self) -> Result<()> {
        if self.linear {
            let prefix = LinearRole::Answer.prefix();
            write!(self.out, "{prefix}")?;
            self.out.flush()?;
            self.pending_prompt_width = prefix.len();
        } else {
            write!(self.out, "> ")?;
            self.out.flush()?;
            self.pending_prompt_width = 2;
        }
        Ok(())
    }

    fn finish_prompt_input(&mut self, eof: bool) -> Result<()> {
        if !self.linear {
            return Ok(());
        }
        if (self.echo_newline_after_prompt || eof) && self.pending_prompt_width > 0 {
            writeln!(self.out)?;
        }
        self.pending_prompt_width = 0;
        Ok(())
    }

    fn emit_linear_only(&mut self, role: LinearRole, body: &str) -> Result<()> {
        if self.linear {
            self.emit_role(role, body)?;
        }
        Ok(())
    }

    fn emit_role(&mut self, role: LinearRole, line: &str) -> Result<()> {
        if self.linear {
            let prefix = role.prefix();
            for part in line.split('\n') {
                if part.starts_with(prefix) {
                    self.emit_raw_line(part)?;
                } else {
                    self.emit_raw_line(&format!("{prefix}{part}"))?;
                }
            }
            Ok(())
        } else {
            self.emit_raw_line(line)
        }
    }

    fn emit_raw_line(&mut self, line: &str) -> Result<()> {
        let Some(max_cols) = self.max_columns else {
            writeln!(self.out, "{line}")?;
            self.pending_prompt_width = 0;
            return Ok(());
        };
        let mut first_budget = max_cols.saturating_sub(self.pending_prompt_width).max(1);
        self.pending_prompt_width = 0;
        for raw_line in line.split('\n') {
            for wrapped in wrap_single_line(raw_line, first_budget, max_cols) {
                writeln!(self.out, "{wrapped}")?;
            }
            first_budget = max_cols;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.out.flush()?;
        Ok(())
    }
}

fn is_combining_mark_or_vs(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xE0100..=0xE01EF
    )
}

fn is_zero_width_format(ch: char) -> bool {
    matches!(
        ch as u32,
        0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF
    )
}

fn is_zero_width_char(ch: char) -> bool {
    ch.is_control() || is_combining_mark_or_vs(ch) || is_zero_width_format(ch)
}

fn is_grapheme_extend(ch: char) -> bool {
    is_combining_mark_or_vs(ch) || matches!(ch, '\u{200C}' | '\u{200D}')
}

fn is_wide_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x1100..=0x115F
            | 0x231A..=0x231B
            | 0x2329..=0x232A
            | 0x23E9..=0x23EC
            | 0x23F0
            | 0x23F3
            | 0x25FD..=0x25FE
            | 0x2614..=0x2615
            | 0x2648..=0x2653
            | 0x267F
            | 0x2693
            | 0x26A1
            | 0x26AA..=0x26AB
            | 0x26BD..=0x26BE
            | 0x26C4..=0x26C5
            | 0x26CE
            | 0x26D4
            | 0x26EA
            | 0x26F2..=0x26F3
            | 0x26F5
            | 0x26FA
            | 0x26FD
            | 0x2705
            | 0x270A..=0x270B
            | 0x2728
            | 0x274C
            | 0x274E
            | 0x2753..=0x2755
            | 0x2757
            | 0x2795..=0x2797
            | 0x27B0
            | 0x27BF
            | 0x2B1B..=0x2B1C
            | 0x2B50
            | 0x2B55
            | 0x2E80..=0x2EFF
            | 0x2F00..=0x2FDF
            | 0x2FF0..=0x2FFF
            | 0x3000..=0x303E
            | 0x3041..=0x3096
            | 0x309B..=0x309F
            | 0x30A0..=0x30FF
            | 0x3105..=0x312F
            | 0x3131..=0x318E
            | 0x3190..=0x31EF
            | 0x31F0..=0x321E
            | 0x3220..=0x3247
            | 0x3250..=0x32FE
            | 0x3300..=0x4DBF
            | 0x4E00..=0xA48C
            | 0xA490..=0xA4C6
            | 0xA960..=0xA97C
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6B
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x16FE0..=0x16FE4
            | 0x16FF0..=0x16FF1
            | 0x17000..=0x187F7
            | 0x18800..=0x18CD5
            | 0x18D00..=0x18D08
            | 0x1AFF0..=0x1B2FB
            | 0x1F004
            | 0x1F0CF
            | 0x1F18E
            | 0x1F191..=0x1F19A
            | 0x1F200..=0x1F202
            | 0x1F210..=0x1F23B
            | 0x1F240..=0x1F248
            | 0x1F250..=0x1F251
            | 0x1F260..=0x1F265
            | 0x1F300..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F900..=0x1F9FF
            | 0x1FA70..=0x1FAFF
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
    )
}

fn is_japanese_breakable(cluster: &str) -> bool {
    let Some(first) = cluster.chars().next() else {
        return false;
    };
    char_display_width(first) >= 2 || ('\u{FF61}'..='\u{FF9F}').contains(&first)
}

fn join_clusters(clusters: &[(&str, usize)]) -> String {
    let mut out = String::new();
    for (cluster, _) in clusters {
        out.push_str(cluster);
    }
    out
}

fn wrap_single_line(line: &str, first_max_cols: usize, rest_max_cols: usize) -> Vec<String> {
    let first_limit = first_max_cols.max(1);
    let rest_limit = rest_max_cols.max(1);
    if line.is_empty() {
        return vec![String::new()];
    }
    if str_display_width(line) <= first_limit {
        return vec![line.to_owned()];
    }

    let clusters: Vec<(&str, usize)> = grapheme_clusters(line)
        .into_iter()
        .map(|g| (g, grapheme_display_width(g)))
        .collect();

    let mut out = Vec::new();
    let mut start = 0usize;
    let mut line_idx = 0usize;

    while start < clusters.len() {
        let limit = if line_idx == 0 {
            first_limit
        } else {
            rest_limit
        };
        let mut end = start;
        let mut width = 0usize;
        let mut seen_non_space = false;
        let mut last_space_break: Option<usize> = None;
        let mut last_cjk_break: Option<usize> = None;

        while end < clusters.len() {
            let (g, gw) = clusters[end];
            if width + gw > limit {
                break;
            }
            width += gw;
            if g == " " {
                if seen_non_space {
                    last_space_break = Some(end);
                }
            } else {
                seen_non_space = true;
                if is_japanese_breakable(g) {
                    last_cjk_break = Some(end + 1);
                }
            }
            end += 1;
        }

        if end == clusters.len() {
            out.push(join_clusters(&clusters[start..end]));
            break;
        }

        if end == start {
            out.push(clusters[start].0.to_owned());
            start += 1;
            line_idx += 1;
            continue;
        }

        let (slice_end, next_start) = if clusters[end].0 == " " {
            (end, end + 1)
        } else if clusters[end - 1].0 == " " && seen_non_space {
            (end - 1, end)
        } else if is_japanese_breakable(clusters[end - 1].0) {
            (end, end)
        } else if let Some(sp) = last_space_break.filter(|&sp| sp > start) {
            (sp, sp + 1)
        } else if let Some(cb) = last_cjk_break.filter(|&cb| cb > start) {
            (cb, cb)
        } else {
            (end, end)
        };

        out.push(join_clusters(&clusters[start..slice_end]));
        start = next_start;
        line_idx += 1;
    }

    if out.is_empty() {
        out.push(String::new());
    }
    out
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::io::Cursor;

    use super::*;

    struct TestClock {
        now_ms: Cell<i64>,
        step_ms: i64,
    }

    impl TestClock {
        fn new(start_ms: i64, step_ms: i64) -> Self {
            Self {
                now_ms: Cell::new(start_ms),
                step_ms,
            }
        }

        fn set(&self, ms: i64) {
            self.now_ms.set(ms);
        }
    }

    impl PreviewClock for TestClock {
        fn now_ms(&self) -> i64 {
            let cur = self.now_ms.get();
            self.now_ms.set(cur + self.step_ms);
            cur
        }
    }

    fn synthetic_pack_json() -> serde_json::Value {
        json!({
            "schema": "kotogram-dev-preview/v1",
            "author": "symbolic_fixture",
            "rubric_points": 0,
            "labels": {
                "preview": "SYM_PREVIEW",
                "teach": "SYM_TEACH",
                "example": "SYM_EXAMPLE",
                "practice": "SYM_PRACTICE",
                "so_far": "SYM_SO_FAR",
                "more_needed": "SYM_MORE",
                "placed": "SYM_PLACED",
                "not_placed": "SYM_NOT_PLACED",
                "duplicate": "SYM_DUP",
                "bind": "SYM_BIND",
                "register_mismatch": "SYM_REG_MISMATCH",
                "order": "SYM_ORDER",
                "complete": "SYM_COMPLETE",
                "hint": "SYM_HINT",
                "answer": "SYM_ANSWER",
                "challenge": "SYM_CHALLENGE",
                "actions": "SYM_ACTIONS :hint :giveup :challenge :next :quit Enter",
                "continue": "SYM_CONTINUE",
                "stop": "SYM_STOP",
                "again": "SYM_AGAIN",
                "saved": "SYM_SAVED",
                "review": "SYM_REVIEW"
            },
            "items": [
                {
                    "id": "sym_01",
                    "target_lp": "lp:sym.reg",
                    "explanation": "SYM_EXP_01",
                    "example": "SYM_EX_01",
                    "prompt": "SYM_PROMPT_01",
                    "support": ["SYM_SUP_01"],
                    "hint": "SYM_HINT_01",
                    "answer": "SYM_ANS_01",
                    "lattice": {
                        "lattice_id": "sym:lat_01_secret",
                        "is_symbolic_fixture": true,
                        "register_policy": {
                            "kind": "required",
                            "required": "polite",
                            "required_target_lps": ["lp:sym.reg"]
                        },
                        "terminal_punctuation": "。",
                        "slots": [
                            {
                                "id": "SECRET_SLOT_A",
                                "display_order": 0,
                                "optional": false,
                                "placeholder": "",
                                "requires_bound_host": true,
                                "realizations": [
                                    {
                                        "id": "r_a1",
                                        "accepted_surfaces": ["ぱぴ"],
                                        "canonical_display": "ぱぴ",
                                        "probed_lps": ["lp:sym.a"]
                                    }
                                ]
                            },
                            {
                                "id": "SECRET_SLOT_B",
                                "display_order": 1,
                                "optional": false,
                                "placeholder": "",
                                "requires_bound_host": true,
                                "realizations": [
                                    {
                                        "id": "r_b_plain",
                                        "accepted_surfaces": ["ぷぺ"],
                                        "canonical_display": "ぷぺ",
                                        "register": "plain",
                                        "probed_lps": ["lp:sym.plain"]
                                    },
                                    {
                                        "id": "r_b_polite",
                                        "accepted_surfaces": ["ぽぱ"],
                                        "canonical_display": "ぽぱ",
                                        "register": "polite",
                                        "probed_lps": ["lp:sym.reg"]
                                    }
                                ]
                            }
                        ],
                        "ordering": [
                            {"before": "SECRET_SLOT_A", "after": "SECRET_SLOT_B"}
                        ],
                        "lp_bindings": []
                    }
                },
                {
                    "id": "sym_02",
                    "target_lp": "lp:sym.c",
                    "explanation": "SYM_EXP_02",
                    "example": "SYM_EX_02",
                    "prompt": "SYM_PROMPT_02",
                    "support": [],
                    "hint": "SYM_HINT_02",
                    "answer": "SYM_ANS_02",
                    "lattice": {
                        "lattice_id": "sym:lat_02_secret",
                        "is_symbolic_fixture": true,
                        "register_policy": {"kind": "any"},
                        "terminal_punctuation": "。",
                        "slots": [
                            {
                                "id": "SECRET_SLOT_C",
                                "display_order": 0,
                                "optional": false,
                                "placeholder": "",
                                "requires_bound_host": true,
                                "realizations": [
                                    {
                                        "id": "r_c1",
                                        "accepted_surfaces": ["ぬね"],
                                        "canonical_display": "ぬね",
                                        "probed_lps": ["lp:sym.c"]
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

    fn load_synthetic(val: &serde_json::Value) -> LoadedPack {
        let bytes = serde_json::to_vec(val).unwrap();
        parse_and_validate_pack_bytes(&bytes).unwrap()
    }

    #[test]
    fn ingestion_uses_seconds_not_millis_and_keeps_register_error_sticky() {
        let loaded = load_synthetic(&synthetic_pack_json());
        let store = RedbEventStore::in_memory().unwrap();
        let mut engine = PreviewEngine::open(loaded, Some(Box::new(store))).unwrap();
        let clock = TestClock::new(1_700_000_000_500, 1_000);
        let script = "\npupe\npopa\npapi\n:quit\n";
        let mut input = Cursor::new(script.as_bytes());
        let mut out = Vec::new();
        engine.run_loop(&clock, &mut input, &mut out).unwrap();

        // Teaching-on-screen clean fill is downgraded to AssistedOrHint (never UnaidedCorrect),
        // so Fsrs7 creates no memory record for lp:sym.a until a delayed Review.
        assert!(engine.ingestor.record("lp:sym.a").is_none());
        let opp_id = format!("preview:{}:1", engine.loaded.sha256);
        assert_eq!(
            engine.ingestor.seen_kind(&opp_id, "lp:sym.a"),
            Some(ScheduleEvidenceKind::AssistedOrHint)
        );

        // Register mismatch before polite repair stays sticky as UnaidedError and records seconds.
        let rec_reg = engine.ingestor.record("lp:sym.reg").unwrap();
        assert_eq!(rec_reg.unaided_error_count, 1);
        assert_eq!(rec_reg.unaided_correct_count, 0);
        // Must convert ms -> seconds (1_700_000_004), never pass raw millis (1_700_000_004_500).
        assert!(rec_reg.last_review_at.as_secs() < 2_000_000_000);
        assert!(rec_reg.last_review_at.as_secs() >= 1_700_000_000);

        // Learner output must never leak slot IDs or lattice IDs.
        let rendered = String::from_utf8(out).unwrap();
        assert!(!rendered.contains("SECRET_SLOT_A"));
        assert!(!rendered.contains("SECRET_SLOT_B"));
        assert!(!rendered.contains("lat_01_secret"));
        assert!(!rendered.contains("SYM_ANS_01"));
        assert!(rendered.contains("SYM_REG_MISMATCH (polite)"));
        assert!(rendered.contains("SYM_COMPLETE"));
    }

    #[test]
    fn hint_taints_only_unfilled_slots_and_excludes_them_from_fsrs() {
        let loaded = load_synthetic(&synthetic_pack_json());
        let mut engine = PreviewEngine::open(loaded, None).unwrap();
        let clock = TestClock::new(1_700_000_000_000, 1_000);
        let script = "\npapi\n:hint\npopa\n:quit\n";
        let mut input = Cursor::new(script.as_bytes());
        let mut out = Vec::new();
        engine.run_loop(&clock, &mut input, &mut out).unwrap();

        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("SYM_HINT: SYM_HINT_01"));
        assert!(!rendered.contains("SYM_SAVED"));
        // During Teach, both pre-hint and post-hint clean fills stay AssistedOrHint (no FSRS record).
        assert!(engine.ingestor.record("lp:sym.a").is_none());
        assert!(engine.ingestor.record("lp:sym.reg").is_none());
        let opp_id = format!("preview:{}:1", engine.loaded.sha256);
        assert_eq!(
            engine.ingestor.seen_kind(&opp_id, "lp:sym.reg"),
            Some(ScheduleEvidenceKind::AssistedOrHint)
        );

        // After cooldown, a delayed Review runs without teaching/support on screen:
        // pre-hint slot earns UnaidedCorrect while hinted slot stays AssistedOrHint.
        clock.set(1_700_000_300_000);
        let rev_script = ":next\npapi\n:hint\npopa\n:quit\n";
        let mut rev_in = Cursor::new(rev_script.as_bytes());
        let mut rev_out = Vec::new();
        engine.run_loop(&clock, &mut rev_in, &mut rev_out).unwrap();
        let rev_rendered = String::from_utf8(rev_out).unwrap();
        assert!(rev_rendered.contains("[SYM_REVIEW]"));
        assert!(!rev_rendered.contains("SYM_SUP_01"));
        assert_eq!(
            engine
                .ingestor
                .record("lp:sym.a")
                .unwrap()
                .unaided_correct_count,
            1
        );
        assert!(engine.ingestor.record("lp:sym.reg").is_none());
    }

    #[test]
    fn optional_practice_does_not_ingest_and_due_review_triggers_after_cooldown() {
        let loaded = load_synthetic(&synthetic_pack_json());
        let mut engine = PreviewEngine::open(loaded, None).unwrap();
        let clock = TestClock::new(1_700_000_000_000, 1_000);

        // Complete sym_01 with a register mismatch (Again -> due after 120s cooldown),
        // then complete sym_02 cleanly (Good -> due in > 1 day).
        let script = "\npupe\npopa\npapi\n:next\n\nnune\n:next\n";
        let mut input = Cursor::new(script.as_bytes());
        let mut out = Vec::new();
        engine.run_loop(&clock, &mut input, &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("SYM_STOP"));

        // Inside cooldown, :next enters optional ungraded practice without incrementing review counts.
        let seen_before = engine.ingestor.seen_count();
        let mut opt_in = Cursor::new(b":next\npapi\npopa\n:next\n".as_slice());
        let mut opt_out = Vec::new();
        engine.run_loop(&clock, &mut opt_in, &mut opt_out).unwrap();
        let opt_rendered = String::from_utf8(opt_out).unwrap();
        assert!(opt_rendered.contains("[SYM_AGAIN]"));
        assert_eq!(engine.ingestor.seen_count(), seen_before);

        // Advance clock past the 120s cooldown so sym_01 becomes a due review (raw_due_at < sym_02's
        // cooldown-only eligible_at).
        clock.set(1_700_000_300_000);
        let mut rev_in = Cursor::new(b"papi\npopa\n:quit\n".as_slice());
        let mut rev_out = Vec::new();
        engine.run_loop(&clock, &mut rev_in, &mut rev_out).unwrap();
        let rev_rendered = String::from_utf8(rev_out).unwrap();
        assert!(rev_rendered.contains("[SYM_REVIEW]"));
        assert_eq!(
            engine.ingestor.record("lp:sym.reg").unwrap().review_count,
            2
        );
        assert_eq!(
            engine
                .ingestor
                .record("lp:sym.a")
                .unwrap()
                .unaided_correct_count,
            1
        );
    }

    #[test]
    fn replay_rejects_mismatched_pack_hash_in_same_session() {
        let loaded = load_synthetic(&synthetic_pack_json());
        let session_id = format!("preview-{}", loaded.sha256);
        let edition = format!("dev-preview:{}", loaded.sha256);
        let store = RedbEventStore::in_memory().unwrap();
        store
            .commit_command(CommitInput {
                profile_id: PREVIEW_PROFILE_ID.to_owned(),
                session_id: session_id.clone(),
                request_id: Uuid::new_v4(),
                method: PREVIEW_METHOD.to_owned(),
                request_hash: request_fingerprint(PREVIEW_METHOD, &json!({})),
                expected_session_rev: 0,
                server_timestamp_ms: 1_700_000_000_000,
                content_edition: edition,
                events: vec![LearnerEventPayload::PreviewCommand {
                    session_id,
                    pack_sha256: "deadbeef".to_owned(),
                    action: ACTION_OPEN_TEACH.to_owned(),
                    argument: Some("sym_01".to_owned()),
                }],
                response_json: json!({"ok": true}),
            })
            .unwrap();

        let err = PreviewEngine::open(loaded, Some(Box::new(store)))
            .err()
            .unwrap();
        assert!(err.to_string().contains("mismatched pack_sha256"));
    }

    #[test]
    fn validation_rejects_control_chars_and_missing_fields() {
        let mut bad_esc = synthetic_pack_json();
        bad_esc["labels"]["preview"] = json!("BAD\x1b[31m");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&bad_esc).unwrap()).is_err());

        let mut bad_newline = synthetic_pack_json();
        bad_newline["items"][0]["prompt"] = json!("LINE1\nLINE2");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&bad_newline).unwrap()).is_err());

        let mut bad_c1 = synthetic_pack_json();
        bad_c1["items"][0]["hint"] = json!("BAD\u{009b}H");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&bad_c1).unwrap()).is_err());

        let mut bad_rubric = synthetic_pack_json();
        bad_rubric["rubric_points"] = json!(5);
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&bad_rubric).unwrap()).is_err());

        let mut bad_schema = synthetic_pack_json();
        bad_schema["schema"] = json!("kotogram-dev-preview/v999");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&bad_schema).unwrap()).is_err());

        let mut missing_label = synthetic_pack_json();
        missing_label["labels"]
            .as_object_mut()
            .unwrap()
            .remove("review");
        assert!(
            parse_and_validate_pack_bytes(&serde_json::to_vec(&missing_label).unwrap()).is_err()
        );

        let mut empty_label = synthetic_pack_json();
        empty_label["labels"]["saved"] = json!("   ");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&empty_label).unwrap()).is_err());

        let mut empty_items = synthetic_pack_json();
        empty_items["items"] = json!([]);
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&empty_items).unwrap()).is_err());

        let mut dup_item = synthetic_pack_json();
        dup_item["items"][1]["id"] = json!("sym_01");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&dup_item).unwrap()).is_err());

        let mut dup_slot = synthetic_pack_json();
        dup_slot["items"][0]["lattice"]["slots"][1]["id"] = json!("SECRET_SLOT_A");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&dup_slot).unwrap()).is_err());

        let mut dup_real = synthetic_pack_json();
        dup_real["items"][0]["lattice"]["slots"][1]["realizations"][0]["id"] = json!("r_a1");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&dup_real).unwrap()).is_err());
    }

    #[test]
    fn challenge_records_neutral_abstain_without_fsrs_penalty_and_supports_reveal_after() {
        let loaded = load_synthetic(&synthetic_pack_json());
        let mut engine = PreviewEngine::open(loaded, None).unwrap();
        let clock = TestClock::new(1_700_000_000_000, 1_000);
        // Place slot A cleanly, submit unrecognized, challenge (abstains unresolved target LPs),
        // then request answer via :giveup in Resolved state without mutating evidence.
        let script = "\npapi\nzuzu\n:challenge\n:giveup\n:quit\n";
        let mut input = Cursor::new(script.as_bytes());
        let mut out = Vec::new();
        engine.run_loop(&clock, &mut input, &mut out).unwrap();

        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("SYM_CHALLENGE"));
        assert!(rendered.contains("SYM_ANSWER: SYM_ANS_01"));
        // During Teach, slot A is AssistedOrHint (no FSRS record), and challenged lp:sym.reg is AbstainUnseenAlt.
        assert!(engine.ingestor.record("lp:sym.a").is_none());
        assert!(engine.ingestor.record("lp:sym.reg").is_none());
        let opp_id = format!("preview:{}:1", engine.loaded.sha256);
        assert_eq!(
            engine.ingestor.seen_kind(&opp_id, "lp:sym.reg"),
            Some(ScheduleEvidenceKind::AbstainUnseenAlt)
        );
    }

    #[test]
    fn east_asian_width_wrap_and_cursor_math_unit_checks() {
        assert_eq!(str_display_width("ASCII"), 5);
        assert_eq!(str_display_width("あいう漢。"), 10);
        assert_eq!(str_display_width("ｱｲｳｴｵ"), 5);
        assert_eq!(str_display_width("ｶﾞﾊﾟ"), 4);
        assert_eq!(str_display_width("か\u{3099}は\u{309A}e\u{0301}"), 5);
        assert_eq!(str_display_width("がぱé"), 5);

        let wrapped = wrap_display_columns("ab cd 一二三四五か\u{3099}ｶﾞ", 10);
        for line in &wrapped {
            assert!(str_display_width(line) <= 10, "overflowed: {line:?}");
        }
        assert!(wrapped.iter().any(|l| l.contains("か\u{3099}")));
        assert!(wrapped.iter().any(|l| l.contains("ｶﾞ")));

        assert_eq!(
            cursor_column_after("> ", "あ漢ｱｶﾞか\u{3099}e\u{0301}", 40),
            12
        );
        assert_eq!(
            cursor_position_after("> ", &format!("{}漢", "a".repeat(37)), 40),
            CursorPosition { row: 1, col: 2 }
        );

        let mut buf = Vec::new();
        {
            let mut emitter = LineEmitter::new(&mut buf, Some(20), false, false);
            emitter.write_prompt().unwrap();
            emitter
                .emit_role(LinearRole::Prompt, "一二三四五六七八九十")
                .unwrap();
        }
        let text = String::from_utf8(buf).unwrap();
        for line in text.lines() {
            assert!(
                str_display_width(line) <= 20,
                "prompt-prefixed line overflowed 20 cols: {line:?}"
            );
        }
    }

    #[test]
    fn linear_register_body_and_role_dedup_unit_checks() {
        assert_eq!(
            linear_register_body(&RegisterPolicy::Required {
                required: kg_grade::Register::Polite,
                required_target_lps: vec![],
            }),
            "polite, required."
        );
        assert_eq!(linear_register_body(&RegisterPolicy::Any), "your choice.");
        assert_eq!(
            linear_register_body(&RegisterPolicy::PreferredAllowAlternate {
                preferred: kg_grade::Register::Polite,
                allowed_alternates: vec![kg_grade::Register::Plain],
                preferred_target_lps: vec![],
            }),
            "your choice."
        );

        let mut buf = Vec::new();
        {
            let mut emitter = LineEmitter::new(&mut buf, None, true, true);
            emitter
                .emit_role(LinearRole::SoFar, "So far: ぱぴ___")
                .unwrap();
            emitter
                .emit_role(LinearRole::SoFar, "SYM_SO_FAR: ___ぱぴ___")
                .unwrap();
            emitter.write_prompt().unwrap();
            emitter.finish_prompt_input(true).unwrap();
            emitter.flush().unwrap();
        }
        let rendered = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(
            lines,
            vec![
                "So far: ぱぴ___",
                "So far: SYM_SO_FAR: ___ぱぴ___",
                "Answer: ",
            ]
        );
    }

    #[test]
    fn preview_accepts_and_validates_side_tables() {
        let mut pack = synthetic_pack_json();
        pack["items"][0]["sentence_alternatives"] = json!([
            {
                "id": "sym_01_salt_0",
                "accepted_surfaces": ["ぱぴをぽぱ"],
                "slot_readings": ["ぱぴをぽぱ"],
                "canonical_display": "ぱぴをぽぱ",
                "register": "polite",
                "is_alternate_only": false,
                "probed_lps": ["lp:sym.reg"],
                "exposed_lps": []
            }
        ]);
        let loaded = load_synthetic(&pack);
        let mut engine = PreviewEngine::open(loaded, None).unwrap();
        let clock = TestClock::new(1_700_000_000_000, 1_000);
        let script = "\npapiwopopa\n:quit\n";
        let mut input = Cursor::new(script.as_bytes());
        let mut out = Vec::new();
        engine.run_loop(&clock, &mut input, &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("SYM_COMPLETE"), "{rendered}");

        let mut bad_pack = pack;
        bad_pack["items"][0]["sentence_alternatives"][0]["canonical_display"] = json!("");
        assert!(parse_and_validate_pack_bytes(&serde_json::to_vec(&bad_pack).unwrap()).is_err());
    }
}
