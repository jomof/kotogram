use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use redb::backends::InMemoryBackend;
use redb::{ConcurrencyMode, Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::StoreError;
use crate::model::{
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CommandCommitRecord, CommitInput, CommitOutcome,
    CommitStatus, ProfileExport, ProfileProjection, StoredEvent,
};
use crate::trait_api::EventStore;

/// Append-only learner event log keyed by `(profile_id, event_seq)`.
const EVENTS_TABLE: TableDefinition<(&str, u64), &[u8]> = TableDefinition::new("learner_events");

/// Append-only command receipts keyed by `(profile_id, commit_seq)`.
const COMMANDS_TABLE: TableDefinition<(&str, u64), &[u8]> = TableDefinition::new("command_commits");

/// Derived idempotency index keyed by `(profile_id, uuid_bytes)`.
const IDEMPOTENCY_TABLE: TableDefinition<(&str, &[u8; 16]), &[u8]> =
    TableDefinition::new("idempotency_index");

/// Derived per-session revision counter keyed by `(profile_id, session_id)`.
const SESSION_REV_TABLE: TableDefinition<(&str, &str), u64> =
    TableDefinition::new("session_revisions");

/// Materialized profile checkpoints keyed by `profile_id`.
const CHECKPOINTS_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("profile_checkpoints");

/// Store metadata table (schema version).
const META_TABLE: TableDefinition<&str, u64> = TableDefinition::new("store_meta");

const SCHEMA_VERSION_KEY: &str = "schema_version";
const CURRENT_SCHEMA_VERSION: u64 = 1;

/// Configuration options for [`RedbEventStore`].
#[derive(Debug, Clone)]
pub struct StoreConfig {
    /// Persist an automatic checkpoint whenever a profile accumulates this many events
    /// past its last checkpoint (`0` disables automatic checkpointing).
    pub auto_checkpoint_every: u64,
    /// `redb` concurrency mode for file-backed databases.
    pub concurrency_mode: ConcurrencyMode,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            auto_checkpoint_every: 64,
            concurrency_mode: ConcurrencyMode::MultiWriter,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IdempotencyEntry {
    request_id: Uuid,
    method: String,
    request_hash: String,
    new_session_rev: u64,
    event_seqs: Vec<u64>,
    response_json: serde_json::Value,
}

/// Pure-Rust `redb` implementation of [`EventStore`].
pub struct RedbEventStore {
    db: Database,
    config: StoreConfig,
}

impl RedbEventStore {
    /// Open or create a file-backed `redb` learner database outside any Git repository.
    ///
    /// Enforces Kotogram's repository hygiene rule: private learner state must never be
    /// created inside a Git worktree (any ancestor containing `.git`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_with_config(path, StoreConfig::default())
    }

    /// Open or create a file-backed `redb` database with explicit configuration.
    pub fn open_with_config(
        path: impl AsRef<Path>,
        config: StoreConfig,
    ) -> Result<Self, StoreError> {
        let path = path.as_ref();
        ensure_outside_git_repo(path)?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let mut builder = Database::builder();
        builder.set_concurrency_mode(config.concurrency_mode);
        let db = builder.create(path)?;
        let store = Self { db, config };
        store.init_tables()?;
        Ok(store)
    }

    /// Create an ephemeral in-memory `redb` store (for hermetic unit/integration tests).
    pub fn in_memory() -> Result<Self, StoreError> {
        Self::in_memory_with_config(StoreConfig::default())
    }

    /// Create an ephemeral in-memory `redb` store with custom configuration.
    pub fn in_memory_with_config(config: StoreConfig) -> Result<Self, StoreError> {
        let db = Database::builder().create_with_backend(InMemoryBackend::new())?;
        let store = Self { db, config };
        store.init_tables()?;
        Ok(store)
    }

    fn init_tables(&self) -> Result<(), StoreError> {
        let write_txn = self.db.begin_write()?;
        {
            let _ = write_txn.open_table(EVENTS_TABLE)?;
            let _ = write_txn.open_table(COMMANDS_TABLE)?;
            let _ = write_txn.open_table(IDEMPOTENCY_TABLE)?;
            let _ = write_txn.open_table(SESSION_REV_TABLE)?;
            let _ = write_txn.open_table(CHECKPOINTS_TABLE)?;
            let mut meta = write_txn.open_table(META_TABLE)?;
            if meta.get(SCHEMA_VERSION_KEY)?.is_none() {
                meta.insert(SCHEMA_VERSION_KEY, CURRENT_SCHEMA_VERSION)?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Disaster-recovery & replay verification primitive:
    /// wipes all derived tables (`idempotency_index`, `session_revisions`, `profile_checkpoints`)
    /// and deterministically rebuilds them strictly from the append-only logs
    /// (`learner_events` and `command_commits`).
    pub fn rebuild_derived_tables_from_logs(&self) -> Result<(), StoreError> {
        let write_txn = self.db.begin_write()?;
        {
            let mut idemp_tbl = write_txn.open_table(IDEMPOTENCY_TABLE)?;
            let idemp_keys: Vec<(String, [u8; 16])> = {
                let iter = idemp_tbl.iter()?;
                let mut keys = Vec::new();
                for item in iter {
                    let (k, _) = item?;
                    let (p, u) = k.value();
                    keys.push((p.to_owned(), *u));
                }
                keys
            };
            for (p, u) in &idemp_keys {
                let _ = idemp_tbl.remove((p.as_str(), u))?;
            }

            let mut rev_tbl = write_txn.open_table(SESSION_REV_TABLE)?;
            let rev_keys: Vec<(String, String)> = {
                let iter = rev_tbl.iter()?;
                let mut keys = Vec::new();
                for item in iter {
                    let (k, _) = item?;
                    let (p, s) = k.value();
                    keys.push((p.to_owned(), s.to_owned()));
                }
                keys
            };
            for (p, s) in &rev_keys {
                let _ = rev_tbl.remove((p.as_str(), s.as_str()))?;
            }

            let mut cp_tbl = write_txn.open_table(CHECKPOINTS_TABLE)?;
            let cp_keys: Vec<String> = {
                let iter = cp_tbl.iter()?;
                let mut keys = Vec::new();
                for item in iter {
                    let (k, _) = item?;
                    keys.push(k.value().to_owned());
                }
                keys
            };
            for p in &cp_keys {
                let _ = cp_tbl.remove(p.as_str())?;
            }

            // Rebuild idempotency and session revisions from append-only command_commits.
            let commands_tbl = write_txn.open_table(COMMANDS_TABLE)?;
            for item in commands_tbl.iter()? {
                let (_, v) = item?;
                let rec: CommandCommitRecord = serde_json::from_slice(v.value())?;
                let entry = IdempotencyEntry {
                    request_id: rec.request_id,
                    method: rec.method.clone(),
                    request_hash: rec.request_hash.clone(),
                    new_session_rev: rec.new_session_rev,
                    event_seqs: rec.event_seqs.clone(),
                    response_json: rec.response_json.clone(),
                };
                let encoded = serde_json::to_vec(&entry)?;
                idemp_tbl.insert(
                    (rec.profile_id.as_str(), rec.request_id.as_bytes()),
                    encoded.as_slice(),
                )?;
                let current_rev = rev_tbl
                    .get((rec.profile_id.as_str(), rec.session_id.as_str()))?
                    .map(|g| g.value())
                    .unwrap_or(0);
                if rec.new_session_rev > current_rev {
                    rev_tbl.insert(
                        (rec.profile_id.as_str(), rec.session_id.as_str()),
                        rec.new_session_rev,
                    )?;
                }
            }

            // Rebuild fresh checkpoints from append-only learner_events.
            let events_tbl = write_txn.open_table(EVENTS_TABLE)?;
            let mut projections: BTreeMap<String, ProfileProjection> = BTreeMap::new();
            for item in events_tbl.iter()? {
                let (_, v) = item?;
                let ev: StoredEvent = serde_json::from_slice(v.value())?;
                let proj = projections
                    .entry(ev.profile_id.clone())
                    .or_insert_with(|| ProfileProjection::empty(ev.profile_id.clone()));
                if ev.seq != proj.last_event_seq + 1 {
                    return Err(StoreError::CorruptLog(format!(
                        "non-monotonic event seq for profile {}: expected {}, got {}",
                        ev.profile_id,
                        proj.last_event_seq + 1,
                        ev.seq
                    )));
                }
                proj.apply_event(&ev);
            }

            for (profile_id, projection) in projections {
                let cp = Checkpoint {
                    schema_version: CHECKPOINT_SCHEMA_VERSION,
                    profile_id: profile_id.clone(),
                    checkpoint_event_seq: projection.last_event_seq,
                    projection,
                };
                let bytes = serde_json::to_vec(&cp)?;
                cp_tbl.insert(profile_id.as_str(), bytes.as_slice())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Delete ONLY a profile's checkpoint (useful in tests to prove delta/full replay parity).
    pub fn clear_checkpoint(&self, profile_id: &str) -> Result<(), StoreError> {
        let write_txn = self.db.begin_write()?;
        {
            let mut cp_tbl = write_txn.open_table(CHECKPOINTS_TABLE)?;
            let _ = cp_tbl.remove(profile_id)?;
        }
        write_txn.commit()?;
        Ok(())
    }

    fn read_commands(&self, profile_id: &str) -> Result<Vec<CommandCommitRecord>, StoreError> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(COMMANDS_TABLE)?;
        let mut out = Vec::new();
        for item in tbl.range((profile_id, 0u64)..=(profile_id, u64::MAX))? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        Ok(out)
    }
}

impl EventStore for RedbEventStore {
    fn lookup_idempotency(
        &self,
        profile_id: &str,
        request_id: Uuid,
        method: &str,
        request_hash: &str,
    ) -> Result<Option<CommitOutcome>, StoreError> {
        let read_txn = self.db.begin_read()?;
        let idemp_tbl = read_txn.open_table(IDEMPOTENCY_TABLE)?;
        let Some(existing) = idemp_tbl.get((profile_id, request_id.as_bytes()))? else {
            return Ok(None);
        };
        let rec: IdempotencyEntry = serde_json::from_slice(existing.value())?;
        if rec.method != method || rec.request_hash != request_hash {
            return Err(StoreError::IdempotencyPayloadMismatch { request_id });
        }
        Ok(Some(CommitOutcome {
            status: CommitStatus::IdempotentReplay,
            session_rev: rec.new_session_rev,
            event_seqs: rec.event_seqs,
            response_json: rec.response_json,
        }))
    }

    fn commit_command(&self, input: CommitInput) -> Result<CommitOutcome, StoreError> {
        validate_id("profile_id", &input.profile_id)?;
        validate_id("session_id", &input.session_id)?;
        validate_id("method", &input.method)?;
        if input.events.is_empty() {
            return Err(StoreError::InvalidArgument(
                "commit_command requires at least one domain event".to_owned(),
            ));
        }

        let write_txn = self.db.begin_write()?;
        let outcome = {
            let mut events_tbl = write_txn.open_table(EVENTS_TABLE)?;
            let mut commands_tbl = write_txn.open_table(COMMANDS_TABLE)?;
            let mut idemp_tbl = write_txn.open_table(IDEMPOTENCY_TABLE)?;
            let mut rev_tbl = write_txn.open_table(SESSION_REV_TABLE)?;
            let mut cp_tbl = write_txn.open_table(CHECKPOINTS_TABLE)?;

            // Step 1: Check request_id idempotency BEFORE session_rev so retries of an
            // already-committed command replay the original response instead of falsely
            // failing with SessionRevConflict.
            let idemp_key = (input.profile_id.as_str(), input.request_id.as_bytes());
            if let Some(existing) = idemp_tbl.get(idemp_key)? {
                let rec: IdempotencyEntry = serde_json::from_slice(existing.value())?;
                if rec.method != input.method || rec.request_hash != input.request_hash {
                    return Err(StoreError::IdempotencyPayloadMismatch {
                        request_id: input.request_id,
                    });
                }
                return Ok(CommitOutcome {
                    status: CommitStatus::IdempotentReplay,
                    session_rev: rec.new_session_rev,
                    event_seqs: rec.event_seqs,
                    response_json: rec.response_json,
                });
            }

            // Step 2: Optimistic concurrency check on session_rev.
            let current_rev = rev_tbl
                .get((input.profile_id.as_str(), input.session_id.as_str()))?
                .map(|g| g.value())
                .unwrap_or(0);
            if current_rev != input.expected_session_rev {
                return Err(StoreError::SessionRevConflict {
                    expected: input.expected_session_rev,
                    actual: current_rev,
                });
            }

            // Step 3: Allocate strictly monotonic per-profile event_seq and commit_seq.
            let last_event_seq = events_tbl
                .range((input.profile_id.as_str(), 0u64)..=(input.profile_id.as_str(), u64::MAX))?
                .next_back()
                .transpose()?
                .map(|(k, _)| k.value().1)
                .unwrap_or(0);

            let last_commit_seq = commands_tbl
                .range((input.profile_id.as_str(), 0u64)..=(input.profile_id.as_str(), u64::MAX))?
                .next_back()
                .transpose()?
                .map(|(k, _)| k.value().1)
                .unwrap_or(0);

            let new_session_rev = current_rev + 1;
            let mut assigned_seqs = Vec::with_capacity(input.events.len());
            let mut stored_batch = Vec::with_capacity(input.events.len());
            let mut next_seq = last_event_seq;

            for payload in input.events {
                next_seq += 1;
                let stored = StoredEvent {
                    seq: next_seq,
                    profile_id: input.profile_id.clone(),
                    session_id: input.session_id.clone(),
                    session_rev: new_session_rev,
                    request_id: input.request_id,
                    server_timestamp_ms: input.server_timestamp_ms,
                    content_edition: input.content_edition.clone(),
                    payload,
                };
                let bytes = serde_json::to_vec(&stored)?;
                events_tbl.insert((input.profile_id.as_str(), next_seq), bytes.as_slice())?;
                assigned_seqs.push(next_seq);
                stored_batch.push(stored);
            }

            let commit_seq = last_commit_seq + 1;
            let commit_record = CommandCommitRecord {
                commit_seq,
                profile_id: input.profile_id.clone(),
                session_id: input.session_id.clone(),
                request_id: input.request_id,
                method: input.method.clone(),
                request_hash: input.request_hash.clone(),
                prev_session_rev: current_rev,
                new_session_rev,
                event_seqs: assigned_seqs.clone(),
                server_timestamp_ms: input.server_timestamp_ms,
                response_json: input.response_json.clone(),
            };
            let commit_bytes = serde_json::to_vec(&commit_record)?;
            commands_tbl.insert(
                (input.profile_id.as_str(), commit_seq),
                commit_bytes.as_slice(),
            )?;

            let idemp_entry = IdempotencyEntry {
                request_id: input.request_id,
                method: input.method,
                request_hash: input.request_hash,
                new_session_rev,
                event_seqs: assigned_seqs.clone(),
                response_json: input.response_json.clone(),
            };
            let idemp_bytes = serde_json::to_vec(&idemp_entry)?;
            idemp_tbl.insert(idemp_key, idemp_bytes.as_slice())?;
            rev_tbl.insert(
                (input.profile_id.as_str(), input.session_id.as_str()),
                new_session_rev,
            )?;

            // Step 4: Automatic periodic checkpointing to bound cold replay work.
            if self.config.auto_checkpoint_every > 0 {
                let existing_cp = cp_tbl
                    .get(input.profile_id.as_str())?
                    .map(|g| serde_json::from_slice::<Checkpoint>(g.value()))
                    .transpose()?;
                let base_seq = existing_cp
                    .as_ref()
                    .map(|c| c.checkpoint_event_seq)
                    .unwrap_or(0);
                if next_seq.saturating_sub(base_seq) >= self.config.auto_checkpoint_every {
                    let mut proj = existing_cp
                        .map(|c| c.projection)
                        .unwrap_or_else(|| ProfileProjection::empty(input.profile_id.clone()));
                    let start = base_seq + 1;
                    for item in events_tbl.range(
                        (input.profile_id.as_str(), start)..=(input.profile_id.as_str(), next_seq),
                    )? {
                        let (_, v) = item?;
                        let ev: StoredEvent = serde_json::from_slice(v.value())?;
                        proj.apply_event(&ev);
                    }
                    let cp = Checkpoint {
                        schema_version: CHECKPOINT_SCHEMA_VERSION,
                        profile_id: input.profile_id.clone(),
                        checkpoint_event_seq: proj.last_event_seq,
                        projection: proj,
                    };
                    let cp_bytes = serde_json::to_vec(&cp)?;
                    cp_tbl.insert(input.profile_id.as_str(), cp_bytes.as_slice())?;
                }
            }

            let _ = stored_batch;
            CommitOutcome {
                status: CommitStatus::Committed,
                session_rev: new_session_rev,
                event_seqs: assigned_seqs,
                response_json: input.response_json,
            }
        };

        write_txn.commit()?;
        Ok(outcome)
    }

    fn session_rev(&self, profile_id: &str, session_id: &str) -> Result<u64, StoreError> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(SESSION_REV_TABLE)?;
        Ok(tbl
            .get((profile_id, session_id))?
            .map(|g| g.value())
            .unwrap_or(0))
    }

    fn read_events(
        &self,
        profile_id: &str,
        after_seq: u64,
    ) -> Result<Vec<StoredEvent>, StoreError> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(EVENTS_TABLE)?;
        let start_seq = after_seq.saturating_add(1);
        let mut events = Vec::new();
        for item in tbl.range((profile_id, start_seq)..=(profile_id, u64::MAX))? {
            let (_, v) = item?;
            events.push(serde_json::from_slice(v.value())?);
        }
        Ok(events)
    }

    fn load_projection(&self, profile_id: &str) -> Result<ProfileProjection, StoreError> {
        let read_txn = self.db.begin_read()?;
        let cp_tbl = read_txn.open_table(CHECKPOINTS_TABLE)?;
        let events_tbl = read_txn.open_table(EVENTS_TABLE)?;

        let (mut projection, after_seq) = match cp_tbl.get(profile_id)? {
            Some(bytes) => {
                let cp: Checkpoint = serde_json::from_slice(bytes.value())?;
                if cp.schema_version == CHECKPOINT_SCHEMA_VERSION {
                    let seq = cp.checkpoint_event_seq;
                    (cp.projection, seq)
                } else {
                    (ProfileProjection::empty(profile_id), 0)
                }
            }
            None => (ProfileProjection::empty(profile_id), 0),
        };

        let start = after_seq.saturating_add(1);
        for item in events_tbl.range((profile_id, start)..=(profile_id, u64::MAX))? {
            let (_, v) = item?;
            let ev: StoredEvent = serde_json::from_slice(v.value())?;
            if ev.seq != projection.last_event_seq + 1 {
                return Err(StoreError::CorruptLog(format!(
                    "expected event seq {}, found {}",
                    projection.last_event_seq + 1,
                    ev.seq
                )));
            }
            projection.apply_event(&ev);
        }

        Ok(projection)
    }

    fn rebuild_projection_from_scratch(
        &self,
        profile_id: &str,
    ) -> Result<ProfileProjection, StoreError> {
        let events = self.read_events(profile_id, 0)?;
        let mut projection = ProfileProjection::empty(profile_id);
        for ev in &events {
            if ev.seq != projection.last_event_seq + 1 {
                return Err(StoreError::CorruptLog(format!(
                    "expected event seq {}, found {}",
                    projection.last_event_seq + 1,
                    ev.seq
                )));
            }
            projection.apply_event(ev);
        }
        Ok(projection)
    }

    fn save_checkpoint(&self, profile_id: &str) -> Result<Checkpoint, StoreError> {
        validate_id("profile_id", profile_id)?;
        let projection = self.load_projection(profile_id)?;
        let checkpoint = Checkpoint {
            schema_version: CHECKPOINT_SCHEMA_VERSION,
            profile_id: profile_id.to_owned(),
            checkpoint_event_seq: projection.last_event_seq,
            projection,
        };
        let bytes = serde_json::to_vec(&checkpoint)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut cp_tbl = write_txn.open_table(CHECKPOINTS_TABLE)?;
            cp_tbl.insert(profile_id, bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(checkpoint)
    }

    fn load_checkpoint(&self, profile_id: &str) -> Result<Option<Checkpoint>, StoreError> {
        let read_txn = self.db.begin_read()?;
        let cp_tbl = read_txn.open_table(CHECKPOINTS_TABLE)?;
        match cp_tbl.get(profile_id)? {
            Some(bytes) => Ok(Some(serde_json::from_slice(bytes.value())?)),
            None => Ok(None),
        }
    }

    fn export_profile(&self, profile_id: &str) -> Result<ProfileExport, StoreError> {
        let projection = self.load_projection(profile_id)?;
        let events = self.read_events(profile_id, 0)?;
        let command_commits = self.read_commands(profile_id)?;
        Ok(ProfileExport {
            schema: "kotogram-profile-export/v1".to_owned(),
            profile_id: profile_id.to_owned(),
            projection,
            events,
            command_commits,
        })
    }

    fn delete_profile(&self, profile_id: &str) -> Result<u64, StoreError> {
        validate_id("profile_id", profile_id)?;
        let mut deleted = 0u64;
        let write_txn = self.db.begin_write()?;
        {
            let mut events_tbl = write_txn.open_table(EVENTS_TABLE)?;
            let ev_keys: Vec<u64> = events_tbl
                .range((profile_id, 0u64)..=(profile_id, u64::MAX))?
                .map(|r| r.map(|(k, _)| k.value().1))
                .collect::<Result<_, _>>()?;
            for seq in ev_keys {
                if events_tbl.remove((profile_id, seq))?.is_some() {
                    deleted += 1;
                }
            }

            let mut commands_tbl = write_txn.open_table(COMMANDS_TABLE)?;
            let cmd_keys: Vec<u64> = commands_tbl
                .range((profile_id, 0u64)..=(profile_id, u64::MAX))?
                .map(|r| r.map(|(k, _)| k.value().1))
                .collect::<Result<_, _>>()?;
            for seq in cmd_keys {
                if commands_tbl.remove((profile_id, seq))?.is_some() {
                    deleted += 1;
                }
            }

            let mut idemp_tbl = write_txn.open_table(IDEMPOTENCY_TABLE)?;
            let idemp_keys: Vec<[u8; 16]> = idemp_tbl
                .range((profile_id, &[0u8; 16])..=(profile_id, &[u8::MAX; 16]))?
                .map(|r| r.map(|(k, _)| *k.value().1))
                .collect::<Result<_, _>>()?;
            for uuid_bytes in &idemp_keys {
                if idemp_tbl.remove((profile_id, uuid_bytes))?.is_some() {
                    deleted += 1;
                }
            }

            let mut rev_tbl = write_txn.open_table(SESSION_REV_TABLE)?;
            let sess_keys: Vec<String> = {
                let mut out = Vec::new();
                for item in rev_tbl.iter()? {
                    let (k, _) = item?;
                    let (p, s) = k.value();
                    if p == profile_id {
                        out.push(s.to_owned());
                    }
                }
                out
            };
            for s in &sess_keys {
                if rev_tbl.remove((profile_id, s.as_str()))?.is_some() {
                    deleted += 1;
                }
            }

            let mut cp_tbl = write_txn.open_table(CHECKPOINTS_TABLE)?;
            if cp_tbl.remove(profile_id)?.is_some() {
                deleted += 1;
            }
        }
        write_txn.commit()?;
        Ok(deleted)
    }
}

fn validate_id(field: &str, value: &str) -> Result<(), StoreError> {
    if value.trim().is_empty() {
        return Err(StoreError::InvalidArgument(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

/// Verify that `path` does not reside inside any Git repository worktree (neither a normal
/// clone with `.git/` nor a worktree with a `.git` file).
pub fn ensure_outside_git_repo(path: &Path) -> Result<(), StoreError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };

    // Walk ancestors from the parent directory (or path itself if it's already an existing dir).
    let start: PathBuf = if abs.is_dir() {
        abs.clone()
    } else {
        abs.parent().unwrap_or_else(|| Path::new("/")).to_path_buf()
    };

    // Canonicalize the deepest existing ancestor to catch symlinks pointing into a repo.
    let mut probe = start.as_path();
    let canonical_anchor = loop {
        if probe.exists() {
            break probe.canonicalize()?;
        }
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break PathBuf::from("/"),
        }
    };

    for ancestor in canonical_anchor.ancestors() {
        if ancestor.join(".git").exists() {
            return Err(StoreError::PrivateStateInsideGitRepo { path: abs });
        }
    }

    Ok(())
}
