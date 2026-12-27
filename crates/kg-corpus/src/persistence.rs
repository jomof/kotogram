use crate::error::CorpusError;
use crate::selector::{CorpusService, DeploymentMode};
use crate::snapshot::{CorpusSnapshot, HoldoutWall};
use crate::staging::StagingQueue;
use crate::ticket::TicketQueue;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Schema identifier for digest-verified `TicketQueue` files.
pub const TICKET_QUEUE_SCHEMA: &str = "kotogram-ticket-queue/v1";
/// Schema identifier for digest-verified `HoldoutWall` files.
pub const HOLDOUT_WALL_SCHEMA: &str = "kotogram-holdout-wall/v1";
/// Schema identifier for digest-verified `StagingQueue` files.
pub const STAGING_QUEUE_SCHEMA: &str = "kotogram-staging-queue/v1";

/// Default snapshot filename inside a corpus state directory.
pub const SNAPSHOT_FILE: &str = "snapshot.json";
/// Default ticket queue filename inside a corpus state directory.
pub const TICKET_QUEUE_FILE: &str = "ticket_queue.json";
/// Default holdout wall filename inside a corpus state directory.
pub const HOLDOUT_WALL_FILE: &str = "holdout_wall.json";
/// Default staging queue filename inside a corpus state directory.
pub const STAGING_QUEUE_FILE: &str = "staging_queue.json";

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SignedEnvelope<T> {
    schema: String,
    digest: String,
    payload: T,
}

fn io_err(path: &Path, err: impl ToString) -> CorpusError {
    CorpusError::PersistenceIo {
        path: path.display().to_string(),
        detail: err.to_string(),
    }
}

fn compute_envelope_digest<T: Serialize>(
    artifact: &'static str,
    schema: &str,
    payload: &T,
) -> Result<String, CorpusError> {
    let compact =
        serde_json::to_vec(payload).map_err(|e| CorpusError::PersistenceIntegrityFailed {
            artifact,
            detail: format!("failed to serialize payload: {e}"),
        })?;
    let mut hasher = Sha256::new();
    hasher.update(schema.as_bytes());
    hasher.update(b"\0");
    hasher.update((compact.len() as u64).to_be_bytes());
    hasher.update(&compact);
    Ok(hex::encode(hasher.finalize()))
}

fn next_temp_path(target: &Path) -> Result<PathBuf, CorpusError> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| io_err(target, "target path must have a valid UTF-8 file name"))?;
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let pid = std::process::id();
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!(".{file_name}.{pid}.{seq}.tmp")))
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), CorpusError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| io_err(path, e))?;
    let tmp_path = next_temp_path(path)?;

    let write_result = (|| -> Result<(), CorpusError> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| io_err(&tmp_path, e))?;
        file.write_all(&bytes).map_err(|e| io_err(&tmp_path, e))?;
        file.sync_all().map_err(|e| io_err(&tmp_path, e))?;
        drop(file);
        fs::rename(&tmp_path, path).map_err(|e| io_err(path, e))?;
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

fn save_signed<T: Serialize>(
    path: &Path,
    artifact: &'static str,
    schema: &str,
    payload: &T,
) -> Result<String, CorpusError> {
    let digest = compute_envelope_digest(artifact, schema, payload)?;
    let envelope = SignedEnvelope {
        schema: schema.to_string(),
        digest: digest.clone(),
        payload,
    };
    write_json_atomic(path, &envelope)?;
    Ok(digest)
}

fn load_signed<T: Serialize + DeserializeOwned>(
    path: &Path,
    artifact: &'static str,
    expected_schema: &str,
) -> Result<T, CorpusError> {
    let bytes = fs::read(path).map_err(|e| io_err(path, e))?;
    let envelope: SignedEnvelope<T> =
        serde_json::from_slice(&bytes).map_err(|e| CorpusError::PersistenceIntegrityFailed {
            artifact,
            detail: format!("invalid JSON envelope at `{}`: {e}", path.display()),
        })?;
    if envelope.schema != expected_schema {
        return Err(CorpusError::PersistenceIntegrityFailed {
            artifact,
            detail: format!(
                "schema mismatch: expected `{expected_schema}`, got `{}`",
                envelope.schema
            ),
        });
    }
    let expected_digest = compute_envelope_digest(artifact, expected_schema, &envelope.payload)?;
    if envelope.digest != expected_digest {
        return Err(CorpusError::PersistenceIntegrityFailed {
            artifact,
            detail: format!(
                "digest mismatch: expected `{expected_digest}`, got `{}`",
                envelope.digest
            ),
        });
    }
    Ok(envelope.payload)
}

/// Persists a verified `CorpusSnapshot` atomically to `path`.
pub fn save_snapshot(path: &Path, snapshot: &CorpusSnapshot) -> Result<(), CorpusError> {
    snapshot.verify_integrity(&HoldoutWall::new())?;
    write_json_atomic(path, snapshot)
}

/// Loads a `CorpusSnapshot` from `path` and verifies its SHA-256 digest, secondary indexes,
/// policy rules, span proofs, and isolation against `holdout`.
pub fn load_snapshot(path: &Path, holdout: &HoldoutWall) -> Result<CorpusSnapshot, CorpusError> {
    let bytes = fs::read(path).map_err(|e| io_err(path, e))?;
    let snapshot: CorpusSnapshot =
        serde_json::from_slice(&bytes).map_err(|e| CorpusError::SnapshotIntegrityFailed {
            detail: format!("invalid snapshot JSON at `{}`: {e}", path.display()),
        })?;
    snapshot.verify_integrity(holdout)?;
    Ok(snapshot)
}

/// Persists a verified `TicketQueue` inside a SHA-256-verified envelope and returns its digest.
pub fn save_ticket_queue(path: &Path, queue: &TicketQueue) -> Result<String, CorpusError> {
    queue.verify_integrity()?;
    save_signed(path, "ticket_queue", TICKET_QUEUE_SCHEMA, queue)
}

/// Loads a `TicketQueue` from `path` after verifying envelope schema, SHA-256 digest, and
/// internal ticket-ID/sequence invariants.
pub fn load_ticket_queue(path: &Path) -> Result<TicketQueue, CorpusError> {
    let queue: TicketQueue = load_signed(path, "ticket_queue", TICKET_QUEUE_SCHEMA)?;
    queue.verify_integrity()?;
    Ok(queue)
}

/// Persists a verified `HoldoutWall` inside a SHA-256-verified envelope and returns its digest.
pub fn save_holdout_wall(path: &Path, wall: &HoldoutWall) -> Result<String, CorpusError> {
    wall.verify_integrity()?;
    save_signed(path, "holdout_wall", HOLDOUT_WALL_SCHEMA, wall)
}

/// Loads a `HoldoutWall` from `path` after verifying envelope schema, SHA-256 digest, and
/// normalized content-hash index integrity.
pub fn load_holdout_wall(path: &Path) -> Result<HoldoutWall, CorpusError> {
    let wall: HoldoutWall = load_signed(path, "holdout_wall", HOLDOUT_WALL_SCHEMA)?;
    wall.verify_integrity()?;
    Ok(wall)
}

/// Persists a verified `StagingQueue` inside a SHA-256-verified envelope and returns its digest.
pub fn save_staging_queue(path: &Path, staging: &StagingQueue) -> Result<String, CorpusError> {
    staging.verify_integrity()?;
    save_signed(path, "staging_queue", STAGING_QUEUE_SCHEMA, staging)
}

/// Loads a `StagingQueue` from `path` after verifying envelope schema, SHA-256 digest, and
/// per-draft content hashes.
pub fn load_staging_queue(path: &Path) -> Result<StagingQueue, CorpusError> {
    let staging: StagingQueue = load_signed(path, "staging_queue", STAGING_QUEUE_SCHEMA)?;
    staging.verify_integrity()?;
    Ok(staging)
}

/// Persists all four corpus state artifacts atomically into `dir`.
pub fn save_corpus_dir(dir: &Path, service: &CorpusService) -> Result<(), CorpusError> {
    service.holdout_wall().verify_integrity()?;
    service
        .snapshot()
        .verify_integrity(service.holdout_wall())?;
    service.ticket_queue().verify_integrity()?;
    service.staging_queue().verify_integrity()?;

    save_holdout_wall(&dir.join(HOLDOUT_WALL_FILE), service.holdout_wall())?;
    save_ticket_queue(&dir.join(TICKET_QUEUE_FILE), service.ticket_queue())?;
    save_staging_queue(&dir.join(STAGING_QUEUE_FILE), service.staging_queue())?;
    save_snapshot(&dir.join(SNAPSHOT_FILE), &service.snapshot())?;
    Ok(())
}

/// Reloads and verifies a full `CorpusService` from `dir`.
pub fn load_corpus_dir(
    dir: &Path,
    deployment_mode: DeploymentMode,
) -> Result<CorpusService, CorpusError> {
    let holdout_wall = load_holdout_wall(&dir.join(HOLDOUT_WALL_FILE))?;
    let ticket_queue = load_ticket_queue(&dir.join(TICKET_QUEUE_FILE))?;
    let staging_queue = load_staging_queue(&dir.join(STAGING_QUEUE_FILE))?;
    let snapshot = load_snapshot(&dir.join(SNAPSHOT_FILE), &holdout_wall)?;
    CorpusService::from_parts(
        snapshot,
        holdout_wall,
        ticket_queue,
        staging_queue,
        deployment_mode,
    )
}

impl CorpusService {
    /// Convenience wrapper around `persistence::save_corpus_dir`.
    pub fn save_to_dir(&self, dir: &Path) -> Result<(), CorpusError> {
        save_corpus_dir(dir, self)
    }

    /// Convenience wrapper around `persistence::load_corpus_dir`.
    pub fn load_from_dir(dir: &Path, deployment_mode: DeploymentMode) -> Result<Self, CorpusError> {
        load_corpus_dir(dir, deployment_mode)
    }
}
