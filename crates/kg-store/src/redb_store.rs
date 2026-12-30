use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use redb::backends::InMemoryBackend;
use redb::{
    ConcurrencyMode, Database, ReadOnlyDatabase, ReadTransaction, ReadableDatabase, ReadableTable,
    TableDefinition, WriteTransaction,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::StoreError;
use crate::model::{
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CommandCommitRecord, CommitInput, CommitOutcome,
    CommitStatus, ProfileExport, ProfileProjection, StoredEvent,
};
use crate::trait_api::{EventStore, IncrementalEvents};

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

enum StoreDb {
    ReadWrite(Database),
    ReadOnly(ReadOnlyDatabase),
}

impl StoreDb {
    fn begin_read(&self) -> Result<ReadTransaction, StoreError> {
        match self {
            Self::ReadWrite(db) => Ok(db.begin_read()?),
            Self::ReadOnly(db) => Ok(db.begin_read()?),
        }
    }

    fn begin_write(&self) -> Result<WriteTransaction, StoreError> {
        match self {
            Self::ReadWrite(db) => Ok(db.begin_write()?),
            Self::ReadOnly(_) => Err(StoreError::Transaction(
                "cannot begin write transaction on a read-only store".to_owned(),
            )),
        }
    }
}

/// Pure-Rust `redb` implementation of [`EventStore`].
pub struct RedbEventStore {
    db: StoreDb,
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
        let store = Self {
            db: StoreDb::ReadWrite(db),
            config,
        };
        store.init_tables()?;
        Ok(store)
    }

    /// Open an existing file-backed `redb` learner database read-only via [`ReadOnlyDatabase`]
    /// outside any Git repository, without creating missing files, requiring write permissions,
    /// or running write/repair transactions.
    ///
    /// Uses `StoreConfig::default().concurrency_mode` (`MultiWriter`) so it aligns with live
    /// Kotogram stores; callers scanning potentially active files (such as `kg corpus
    /// export-mistakes`) may still copy to a temporary file first to avoid reading a file
    /// mid-copy, and any write operation on the returned handle fails with
    /// [`StoreError::Transaction`].
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path = path.as_ref();
        ensure_outside_git_repo(path)?;
        let mut builder = Database::builder();
        builder.set_concurrency_mode(StoreConfig::default().concurrency_mode);
        let db = builder.open_read_only(path)?;
        Ok(Self {
            db: StoreDb::ReadOnly(db),
            config: StoreConfig::default(),
        })
    }

    /// Create an ephemeral in-memory `redb` store (for hermetic unit/integration tests).
    pub fn in_memory() -> Result<Self, StoreError> {
        Self::in_memory_with_config(StoreConfig::default())
    }

    /// Create an ephemeral in-memory `redb` store with custom configuration.
    pub fn in_memory_with_config(config: StoreConfig) -> Result<Self, StoreError> {
        let db = Database::builder().create_with_backend(InMemoryBackend::new())?;
        let store = Self {
            db: StoreDb::ReadWrite(db),
            config,
        };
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

    /// Enumerate all distinct `profile_id`s present in `learner_events` in sorted order.
    pub fn list_profiles(&self) -> Result<Vec<String>, StoreError> {
        let read_txn = self.db.begin_read()?;
        let events_tbl = read_txn.open_table(EVENTS_TABLE)?;
        let mut profiles = BTreeSet::new();
        for item in events_tbl.iter()? {
            let (k, _) = item?;
            profiles.insert(k.value().0.to_owned());
        }
        Ok(profiles.into_iter().collect())
    }

    /// Read all append-only events across every profile in `learner_events`, grouped by `profile_id`.
    pub fn read_all_events(&self) -> Result<BTreeMap<String, Vec<StoredEvent>>, StoreError> {
        let read_txn = self.db.begin_read()?;
        let events_tbl = read_txn.open_table(EVENTS_TABLE)?;
        let mut by_profile: BTreeMap<String, Vec<StoredEvent>> = BTreeMap::new();
        for item in events_tbl.iter()? {
            let (k, v) = item?;
            let ev: StoredEvent = serde_json::from_slice(v.value())?;
            by_profile
                .entry(k.value().0.to_owned())
                .or_default()
                .push(ev);
        }
        Ok(by_profile)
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

            // Check request_id idempotency BEFORE session_rev so retries of an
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

            // Verify optimistic concurrency precondition on session_rev.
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

            // Allocate strictly monotonic per-profile event_seq and commit_seq.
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

            // Persist a periodic checkpoint to bound cold replay work.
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

    fn supports_projection_cache(&self) -> bool {
        true
    }

    fn latest_event_seq(&self, profile_id: &str) -> Result<u64, StoreError> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(EVENTS_TABLE)?;
        Ok(tbl
            .range((profile_id, 0u64)..=(profile_id, u64::MAX))?
            .next_back()
            .transpose()?
            .map(|(k, _)| k.value().1)
            .unwrap_or(0))
    }

    fn read_events_incremental(
        &self,
        profile_id: &str,
        expected_first: Option<(u64, Uuid)>,
        expected_last: Option<(u64, Uuid)>,
        target_last_seq: u64,
    ) -> Result<IncrementalEvents, StoreError> {
        if target_last_seq == 0 {
            return Ok(IncrementalEvents::Reset(Vec::new()));
        }
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(EVENTS_TABLE)?;
        redb_read_events_incremental(
            &tbl,
            profile_id,
            expected_first,
            expected_last,
            target_last_seq,
        )
    }

    fn read_latest_events_incremental(
        &self,
        profile_id: &str,
        expected_first: Option<(u64, Uuid)>,
        expected_last: Option<(u64, Uuid)>,
    ) -> Result<(u64, IncrementalEvents), StoreError> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(EVENTS_TABLE)?;
        let target_last_seq = tbl
            .range((profile_id, 0u64)..=(profile_id, u64::MAX))?
            .next_back()
            .transpose()?
            .map(|(k, _)| k.value().1)
            .unwrap_or(0);
        if target_last_seq == 0 {
            return Ok((0, IncrementalEvents::Reset(Vec::new())));
        }
        let inc = redb_read_events_incremental(
            &tbl,
            profile_id,
            expected_first,
            expected_last,
            target_last_seq,
        )?;
        Ok((target_last_seq, inc))
    }

    fn load_projection(&self, profile_id: &str) -> Result<ProfileProjection, StoreError> {
        let read_txn = self.db.begin_read()?;
        let cp_tbl = read_txn.open_table(CHECKPOINTS_TABLE)?;
        let events_tbl = read_txn.open_table(EVENTS_TABLE)?;
        fold_projection(profile_id, &cp_tbl, &events_tbl)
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
        let write_txn = self.db.begin_write()?;
        let checkpoint = {
            let mut cp_tbl = write_txn.open_table(CHECKPOINTS_TABLE)?;
            let events_tbl = write_txn.open_table(EVENTS_TABLE)?;
            let projection = fold_projection(profile_id, &cp_tbl, &events_tbl)?;
            let checkpoint = Checkpoint {
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                profile_id: profile_id.to_owned(),
                checkpoint_event_seq: projection.last_event_seq,
                projection,
            };
            let bytes = serde_json::to_vec(&checkpoint)?;
            cp_tbl.insert(profile_id, bytes.as_slice())?;
            checkpoint
        };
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
        let read_txn = self.db.begin_read()?;
        let cp_tbl = read_txn.open_table(CHECKPOINTS_TABLE)?;
        let events_tbl = read_txn.open_table(EVENTS_TABLE)?;
        let commands_tbl = read_txn.open_table(COMMANDS_TABLE)?;

        let projection = fold_projection(profile_id, &cp_tbl, &events_tbl)?;

        let mut events = Vec::new();
        for item in events_tbl.range((profile_id, 1u64)..=(profile_id, u64::MAX))? {
            let (_, v) = item?;
            events.push(serde_json::from_slice(v.value())?);
        }

        let mut command_commits = Vec::new();
        for item in commands_tbl.range((profile_id, 0u64)..=(profile_id, u64::MAX))? {
            let (_, v) = item?;
            command_commits.push(serde_json::from_slice(v.value())?);
        }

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

fn redb_read_events_incremental<E>(
    tbl: &E,
    profile_id: &str,
    expected_first: Option<(u64, Uuid)>,
    expected_last: Option<(u64, Uuid)>,
    target_last_seq: u64,
) -> Result<IncrementalEvents, StoreError>
where
    E: ReadableTable<(&'static str, u64), &'static [u8]>,
{
    if let (Some((f_seq, f_req)), Some((l_seq, l_req))) = (expected_first, expected_last)
        && f_seq > 0
        && l_seq >= f_seq
        && l_seq <= target_last_seq
    {
        let first_matches = match tbl.get((profile_id, f_seq))? {
            Some(v) => {
                let ev: StoredEvent = serde_json::from_slice(v.value())?;
                ev.seq == f_seq && ev.request_id == f_req
            }
            None => false,
        };
        let last_matches = first_matches
            && match tbl.get((profile_id, l_seq))? {
                Some(v) => {
                    let ev: StoredEvent = serde_json::from_slice(v.value())?;
                    ev.seq == l_seq && ev.request_id == l_req
                }
                None => false,
            };
        if last_matches {
            if l_seq == target_last_seq {
                return Ok(IncrementalEvents::Append(Vec::new()));
            }
            let start_seq = l_seq.saturating_add(1);
            let mut delta = Vec::new();
            let mut expected_seq = start_seq;
            let mut contiguous = true;
            for item in tbl.range((profile_id, start_seq)..=(profile_id, target_last_seq))? {
                let (_, v) = item?;
                let ev: StoredEvent = serde_json::from_slice(v.value())?;
                if ev.seq != expected_seq {
                    contiguous = false;
                    break;
                }
                expected_seq = expected_seq.saturating_add(1);
                delta.push(ev);
            }
            if contiguous && expected_seq == target_last_seq.saturating_add(1) {
                return Ok(IncrementalEvents::Append(delta));
            }
        }
    }

    let mut events = Vec::new();
    for item in tbl.range((profile_id, 1u64)..=(profile_id, target_last_seq))? {
        let (_, v) = item?;
        events.push(serde_json::from_slice(v.value())?);
    }
    Ok(IncrementalEvents::Reset(events))
}

fn validate_id(field: &str, value: &str) -> Result<(), StoreError> {
    if value.trim().is_empty() {
        return Err(StoreError::InvalidArgument(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

fn fold_projection<C, E>(
    profile_id: &str,
    cp_tbl: &C,
    events_tbl: &E,
) -> Result<ProfileProjection, StoreError>
where
    C: ReadableTable<&'static str, &'static [u8]>,
    E: ReadableTable<(&'static str, u64), &'static [u8]>,
{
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

const MAX_SYMLINK_DEPTH: usize = 40;

enum PathStep {
    Prefix(OsString),
    Root,
    Parent,
    Normal(OsString),
}

fn push_components_front(queue: &mut VecDeque<PathStep>, path: &Path) {
    let steps: Vec<PathStep> = path
        .components()
        .filter_map(|comp| match comp {
            Component::Prefix(p) => Some(PathStep::Prefix(p.as_os_str().to_owned())),
            Component::RootDir => Some(PathStep::Root),
            Component::CurDir => None,
            Component::ParentDir => Some(PathStep::Parent),
            Component::Normal(seg) => Some(PathStep::Normal(seg.to_owned())),
        })
        .collect();
    for step in steps.into_iter().rev() {
        queue.push_front(step);
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

fn resolve_with_symlinks(abs: &Path) -> Result<PathBuf, StoreError> {
    let mut current = PathBuf::new();
    let mut queue = VecDeque::new();
    push_components_front(&mut queue, abs);
    let mut symlink_hops = 0usize;

    while let Some(step) = queue.pop_front() {
        match step {
            PathStep::Prefix(p) => current.push(p),
            PathStep::Root => current.push(Component::RootDir.as_os_str()),
            PathStep::Parent => {
                current.pop();
            }
            PathStep::Normal(seg) => {
                let candidate = current.join(seg);
                match std::fs::symlink_metadata(&candidate) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        symlink_hops += 1;
                        if symlink_hops > MAX_SYMLINK_DEPTH {
                            return Err(StoreError::Io(std::io::Error::new(
                                ErrorKind::InvalidInput,
                                format!("too many levels of symbolic links: {}", abs.display()),
                            )));
                        }
                        let target = std::fs::read_link(&candidate)?;
                        if target.is_absolute() {
                            current.clear();
                        }
                        push_components_front(&mut queue, &target);
                    }
                    Ok(_) => current = candidate,
                    Err(err) if err.kind() == ErrorKind::NotFound => current = candidate,
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }

    Ok(current)
}

fn has_git_ancestor(path: &Path) -> Result<bool, StoreError> {
    for ancestor in path.ancestors() {
        if ancestor.as_os_str().is_empty() {
            continue;
        }
        match std::fs::symlink_metadata(ancestor.join(".git")) {
            Ok(_) => return Ok(true),
            Err(err) if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {}
            Err(err) => return Err(err.into()),
        }
    }
    Ok(false)
}

/// Verify that `path` does not reside inside any Git repository worktree (neither a normal
/// clone with `.git/` nor a worktree with a `.git` file), including through existing or
/// dangling symlinks (files or directories) and `..` segments over missing directories.
pub fn ensure_outside_git_repo(path: &Path) -> Result<(), StoreError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };

    if has_git_ancestor(&normalize_lexical(&abs))? {
        return Err(StoreError::PrivateStateInsideGitRepo { path: abs });
    }

    let resolved = resolve_with_symlinks(&abs)?;
    if has_git_ancestor(&resolved)? {
        return Err(StoreError::PrivateStateInsideGitRepo { path: abs });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::model::{LearnerEventPayload, request_fingerprint};

    #[test]
    fn open_read_only_uses_read_only_backend_and_rejects_writes() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("readonly.redb");

        {
            let rw = RedbEventStore::open(&db_path).unwrap();
            let req = Uuid::new_v4();
            let params = serde_json::json!({"session_id": "s1"});
            rw.commit_command(CommitInput {
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                request_id: req,
                method: "session.start".to_owned(),
                request_hash: request_fingerprint("session.start", &params),
                expected_session_rev: 0,
                server_timestamp_ms: 1_700_000_000_000,
                content_edition: "dev-preview:test".to_owned(),
                events: vec![LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "dev-preview:test".to_owned(),
                }],
                response_json: serde_json::json!({"ok": true}),
            })
            .unwrap();
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o444)).unwrap();
        }

        let ro = RedbEventStore::open_read_only(&db_path).unwrap();
        assert_eq!(ro.list_profiles().unwrap(), vec!["p1"]);
        assert_eq!(ro.read_events("p1", 0).unwrap().len(), 1);

        let write_err = ro
            .commit_command(CommitInput {
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                request_id: Uuid::new_v4(),
                method: "session.start".to_owned(),
                request_hash: request_fingerprint("session.start", &serde_json::json!({})),
                expected_session_rev: 1,
                server_timestamp_ms: 1_700_000_001_000,
                content_edition: "dev-preview:test".to_owned(),
                events: vec![LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "dev-preview:test".to_owned(),
                }],
                response_json: serde_json::json!({}),
            })
            .unwrap_err();
        assert!(matches!(write_err, StoreError::Transaction(_)));
        assert!(matches!(
            ro.save_checkpoint("p1"),
            Err(StoreError::Transaction(_))
        ));
        assert!(matches!(
            ro.delete_profile("p1"),
            Err(StoreError::Transaction(_))
        ));
        assert!(matches!(
            ro.clear_checkpoint("p1"),
            Err(StoreError::Transaction(_))
        ));
        assert!(matches!(
            ro.rebuild_derived_tables_from_logs(),
            Err(StoreError::Transaction(_))
        ));
        assert_eq!(ro.read_events("p1", 0).unwrap().len(), 1);

        drop(ro);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
    }

    #[test]
    fn incremental_reads_append_verify_prefix_and_reset_on_mismatch() {
        let store = RedbEventStore::in_memory().unwrap();
        assert_eq!(store.latest_event_seq("p1").unwrap(), 0);
        assert_eq!(
            store
                .read_latest_events_incremental("p1", None, None)
                .unwrap(),
            (0, IncrementalEvents::Reset(Vec::new()))
        );

        let req1 = Uuid::new_v4();
        store
            .commit_command(CommitInput {
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                request_id: req1,
                method: "session.start".to_owned(),
                request_hash: request_fingerprint("session.start", &serde_json::json!({})),
                expected_session_rev: 0,
                server_timestamp_ms: 1_700_000_000_000,
                content_edition: "dev-preview:test".to_owned(),
                events: vec![LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "dev-preview:test".to_owned(),
                }],
                response_json: serde_json::json!({}),
            })
            .unwrap();

        let (seq1, res1) = store
            .read_latest_events_incremental("p1", None, None)
            .unwrap();
        assert_eq!(seq1, 1);
        assert!(matches!(res1, IncrementalEvents::Reset(ref v) if v.len() == 1));

        // Same prefix -> empty Append delta.
        let (seq_same, res_same) = store
            .read_latest_events_incremental("p1", Some((1, req1)), Some((1, req1)))
            .unwrap();
        assert_eq!(seq_same, 1);
        assert_eq!(res_same, IncrementalEvents::Append(Vec::new()));

        // Append second commit -> Append delta of len 1.
        let req2 = Uuid::new_v4();
        store
            .commit_command(CommitInput {
                profile_id: "p1".to_owned(),
                session_id: "s1".to_owned(),
                request_id: req2,
                method: "profile.reset".to_owned(),
                request_hash: request_fingerprint("profile.reset", &serde_json::json!({})),
                expected_session_rev: 1,
                server_timestamp_ms: 1_700_000_001_000,
                content_edition: "dev-preview:test".to_owned(),
                events: vec![LearnerEventPayload::ProfileReset {
                    reason: "test".to_owned(),
                }],
                response_json: serde_json::json!({}),
            })
            .unwrap();
        let (seq2, res2) = store
            .read_latest_events_incremental("p1", Some((1, req1)), Some((1, req1)))
            .unwrap();
        assert_eq!(seq2, 2);
        assert!(matches!(res2, IncrementalEvents::Append(ref v) if v.len() == 1 && v[0].seq == 2));

        // Stale or mismatched cached request_id triggers full Reset.
        let (_, res_mismatch) = store
            .read_latest_events_incremental("p1", Some((1, Uuid::new_v4())), Some((1, req1)))
            .unwrap();
        assert!(matches!(res_mismatch, IncrementalEvents::Reset(ref v) if v.len() == 2));
    }
}
