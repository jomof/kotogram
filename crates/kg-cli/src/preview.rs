use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use kg_grade::{
    EvidenceKind as GradeEvidenceKind, GradeSession, LearnerView, RealizationLattice,
    RegisterPolicy, SessionStatus, SlotId, TurnOutcome,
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
    optional_cursor: usize,
    next_attempt_seq: u64,
    last_timestamp_ms: i64,
    session_rev: u64,
    stage: Stage,
    store: Option<Box<dyn EventStore>>,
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

#[allow(dead_code)]
pub fn parse_and_validate_pack_bytes(raw_bytes: &[u8]) -> Result<LoadedPack> {
    let text = std::str::from_utf8(raw_bytes).context("preview pack is not valid UTF-8")?;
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
    }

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
    let loaded = load_and_validate_pack(pack_path)?;
    let store: Option<Box<dyn EventStore>> = match state_db {
        Some(db_path) => Some(Box::new(RedbEventStore::open(db_path).with_context(
            || format!("failed to open preview state db at {}", db_path.display()),
        )?)),
        None => None,
    };

    let mut engine = PreviewEngine::open(loaded, store)?;
    let clock = SystemClock;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    engine.run_loop_with_options(&clock, &mut reader, &mut writer, options)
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
            optional_cursor: 0,
            next_attempt_seq: 1,
            last_timestamp_ms: 0,
            session_rev: 0,
            stage: Stage::Unstarted,
            store,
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
                let lattice = self.loaded.pack.items[item_idx].lattice.clone();
                let session = GradeSession::new(lattice)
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
        let lattice = self.loaded.pack.items[item_idx].lattice.clone();
        let session = GradeSession::new(lattice)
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

        writeln!(out, "[{}]", self.labels().preview)?;
        self.render_current_stage(out)?;

        let mut ui = LoopUiState {
            linear_confirm: options.linear_confirm,
            ..LoopUiState::default()
        };
        let mut line = String::new();
        loop {
            write!(out, "> ")?;
            out.flush()?;
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let raw = line.trim_end_matches(['\r', '\n']);
            if raw.chars().any(char::is_control) {
                ui.pending_confirm = None;
                writeln!(out, "{}", self.labels().not_placed)?;
                continue;
            }

            let trimmed = raw.trim();
            let parsed = parse_command(trimmed);
            if matches!(parsed, ParsedCommand::Quit) {
                break;
            }
            if ui.pending_confirm.is_some() {
                if matches!(parsed, ParsedCommand::Empty) {
                    if let Some(confirmed) = ui.pending_confirm.take() {
                        self.submit_practice_text(clock, &confirmed, out)?;
                    }
                    continue;
                }
                ui.pending_confirm = None;
            }
            if ui.menu_open {
                if self.handle_menu_input(clock, trimmed, parsed, &mut ui, out)? {
                    break;
                }
                continue;
            }
            if self.handle_command(clock, parsed, &mut ui, out)? {
                break;
            }
        }

        if self.store.is_some() {
            writeln!(out, "{}", self.labels().saved)?;
        }
        out.flush()?;
        Ok(())
    }

    fn handle_menu_input(
        &mut self,
        clock: &dyn PreviewClock,
        trimmed: &str,
        parsed: ParsedCommand<'_>,
        ui: &mut LoopUiState,
        out: &mut dyn Write,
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
        out: &mut dyn Write,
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
        out: &mut dyn Write,
    ) -> Result<bool> {
        match &self.stage {
            Stage::Teach { .. } => match cmd {
                ParsedCommand::Empty | ParsedCommand::Next => {
                    self.commit_and_apply(clock, ACTION_BEGIN_PRACTICE, None)?;
                    self.render_current_stage(out)?;
                }
                _ => {
                    writeln!(out, "{}", self.labels().continue_label)?;
                }
            },
            Stage::Practice(_) => match cmd {
                ParsedCommand::Empty => {
                    ui.menu_open = true;
                    self.render_menu(out)?;
                }
                ParsedCommand::Next => {
                    writeln!(out, "{}", self.labels().actions)?;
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
                    writeln!(out, "{}: {hint}", self.labels().hint)?;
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
                        writeln!(out, "{}", self.labels().actions)?;
                        return Ok(false);
                    }
                    if converted.chars().any(|c| c.is_ascii_alphabetic()) {
                        writeln!(out, "  -> {converted}")?;
                        writeln!(out, "{}", self.labels().actions)?;
                        return Ok(false);
                    }
                    if ui.linear_confirm && converted != text {
                        writeln!(out, "  -> {converted}")?;
                        writeln!(out, "{}", self.labels().continue_label)?;
                        ui.pending_confirm = Some(converted);
                        return Ok(false);
                    }
                    if converted != text {
                        writeln!(out, "  -> {converted}")?;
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
                    writeln!(out, "{}: {answer}", self.labels().answer)?;
                }
                _ => {
                    writeln!(out, "{}", self.labels().actions)?;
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
        out: &mut dyn Write,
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
                    writeln!(out, "  /valid (:challenge)")?;
                    writeln!(out, "{}", self.labels().actions)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn render_menu(&self, out: &mut dyn Write) -> Result<()> {
        let labels = self.labels();
        match &self.stage {
            Stage::Practice(_) => {
                writeln!(out, "  1  {}", labels.practice)?;
                writeln!(out, "  2  /hint ({})", labels.hint)?;
                writeln!(out, "  3  /show ({})", labels.answer)?;
                writeln!(out, "  4  /valid ({})", labels.challenge)?;
                writeln!(out, "  5  /stop ({})", labels.stop)?;
            }
            Stage::Resolved(_) => {
                writeln!(out, "  1  /next ({})", labels.continue_label)?;
                writeln!(out, "  2  /show ({})", labels.answer)?;
                writeln!(out, "  3  /stop ({})", labels.stop)?;
            }
            Stage::OfferOptional => {
                writeln!(out, "  1  /stop ({})", labels.stop)?;
                writeln!(out, "  2  /next ({})", labels.again)?;
            }
            Stage::Teach { .. } | Stage::Unstarted => {}
        }
        Ok(())
    }

    fn render_current_stage(&self, out: &mut dyn Write) -> Result<()> {
        let labels = self.labels();
        match &self.stage {
            Stage::Teach { item_idx, .. } => {
                let item = &self.loaded.pack.items[*item_idx];
                writeln!(out, "[{}]", labels.teach)?;
                writeln!(out, "{}", item.explanation)?;
                writeln!(out, "{}: {}", labels.example, item.example)?;
                for gloss in &item.support {
                    writeln!(out, "  - {gloss}")?;
                }
                writeln!(out, "{}", labels.continue_label)?;
            }
            Stage::Practice(attempt) => {
                let item = &self.loaded.pack.items[attempt.item_idx];
                let header = match attempt.mode {
                    DealMode::Teach => &labels.practice,
                    DealMode::Review => &labels.review,
                    DealMode::Optional => &labels.again,
                };
                writeln!(out, "[{header}]")?;
                writeln!(out, "{}", item.prompt)?;
                if attempt.mode != DealMode::Review {
                    for gloss in &item.support {
                        writeln!(out, "  - {gloss}")?;
                    }
                }
                if attempt.hint_shown {
                    writeln!(out, "{}: {}", labels.hint, item.hint)?;
                }
                render_so_far(labels, &attempt.session.learner_view(), out)?;
                writeln!(out, "{}", labels.actions)?;
            }
            Stage::Resolved(_) => {
                self.render_resolved_outcome(out)?;
            }
            Stage::OfferOptional => {
                writeln!(out, "{}", labels.stop)?;
                writeln!(out, "  1  /stop")?;
                writeln!(out, "  2  /next ({})", labels.again)?;
                writeln!(out, "{}", labels.actions)?;
            }
            Stage::Unstarted => {}
        }
        Ok(())
    }

    fn render_resolved_outcome(&self, out: &mut dyn Write) -> Result<()> {
        let labels = self.labels();
        let Stage::Resolved(resolved) = &self.stage else {
            return Ok(());
        };
        let item = &self.loaded.pack.items[resolved.item_idx];
        match resolved.status {
            SessionStatus::Completed => {
                writeln!(out, "{}", labels.complete)?;
                if let Some(sentence) = &resolved.completed_sentence {
                    writeln!(out, "  {sentence}")?;
                }
            }
            SessionStatus::Abstained => {
                writeln!(out, "{}", labels.challenge)?;
            }
            SessionStatus::GivenUp => {
                writeln!(out, "{}: {}", labels.answer, item.answer)?;
            }
            SessionStatus::InProgress => {}
        }
        if resolved.answer_revealed && resolved.status != SessionStatus::GivenUp {
            writeln!(out, "{}: {}", labels.answer, item.answer)?;
        }
        writeln!(out, "{}", labels.actions)?;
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

fn render_so_far(labels: &PreviewLabels, view: &LearnerView, out: &mut dyn Write) -> Result<()> {
    if view.placed_fragments.is_empty() {
        writeln!(out, "{}: {}", labels.so_far, labels.more_needed)?;
    } else if view.more_needed {
        writeln!(
            out,
            "{}: {} {}",
            labels.so_far,
            view.placed_fragments.join(" "),
            labels.more_needed
        )?;
    } else {
        writeln!(
            out,
            "{}: {}",
            labels.so_far,
            view.placed_fragments.join(" ")
        )?;
    }
    Ok(())
}

fn render_turn_feedback(
    labels: &PreviewLabels,
    outcome: &TurnOutcome,
    out: &mut dyn Write,
) -> Result<()> {
    match outcome {
        TurnOutcome::Filled { .. } => writeln!(out, "{}", labels.placed)?,
        TurnOutcome::AlreadyFilledNoOp { .. } => writeln!(out, "{}", labels.duplicate)?,
        TurnOutcome::RejectedLoneFragment { .. } => writeln!(out, "{}", labels.bind)?,
        TurnOutcome::RejectedRegisterMismatch { required, .. } => {
            writeln!(
                out,
                "{} ({})",
                labels.register_mismatch,
                required.as_branch_value()
            )?;
        }
        TurnOutcome::RejectedBranchConflict { branch_key, .. } => {
            if branch_key == "register" {
                writeln!(out, "{}", labels.register_mismatch)?;
            } else {
                writeln!(out, "{}", labels.not_placed)?;
            }
        }
        TurnOutcome::RejectedOrderingViolation { .. } => writeln!(out, "{}", labels.order)?,
        TurnOutcome::RejectedContrastNearMiss { .. } | TurnOutcome::Unrecognized { .. } => {
            writeln!(out, "{}", labels.not_placed)?;
        }
        TurnOutcome::EmptyInputNoOp | TurnOutcome::SessionAlreadyFinalized { .. } => {
            writeln!(out, "{}", labels.actions)?;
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
}
