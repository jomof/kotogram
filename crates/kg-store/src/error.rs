use std::path::PathBuf;
use thiserror::Error;
use uuid::Uuid;

/// Errors returned by `kg-store` operations.
#[derive(Debug, Error)]
pub enum StoreError {
    /// Optimistic concurrency check failed because the session revision moved.
    #[error("session revision conflict: expected {expected}, actual {actual}")]
    SessionRevConflict { expected: u64, actual: u64 },

    /// A previously committed `request_id` was reused with a different method or payload.
    #[error("idempotency payload mismatch for request_id {request_id}")]
    IdempotencyPayloadMismatch { request_id: Uuid },

    /// Refused to create or open a private learner store inside a Git repository worktree.
    #[error("refusing to open private learner database inside a git repository: {path}")]
    PrivateStateInsideGitRepo { path: PathBuf },

    /// Invalid identifier or argument supplied to the store.
    #[error("invalid store argument: {0}")]
    InvalidArgument(String),

    /// Persisted log data violated an invariant (e.g. non-monotonic sequence).
    #[error("corrupt event log: {0}")]
    CorruptLog(String),

    /// JSON serialization or deserialization failed.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Underlying `redb` database error.
    #[error("redb database error: {0}")]
    Database(String),

    /// `redb` aborted database repair (e.g. `open_read_only` on a snapshot copied from a live writer).
    #[error("redb database error: {0}")]
    DatabaseRepairAborted(String),

    /// Underlying `redb` transaction or table error.
    #[error("redb transaction error: {0}")]
    Transaction(String),

    /// Filesystem error during path validation or parent directory creation.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<redb::DatabaseError> for StoreError {
    fn from(err: redb::DatabaseError) -> Self {
        match err {
            redb::DatabaseError::RepairAborted => Self::DatabaseRepairAborted(err.to_string()),
            other => Self::Database(other.to_string()),
        }
    }
}

impl From<redb::TransactionError> for StoreError {
    fn from(err: redb::TransactionError) -> Self {
        Self::Transaction(err.to_string())
    }
}

impl From<redb::TableError> for StoreError {
    fn from(err: redb::TableError) -> Self {
        Self::Transaction(err.to_string())
    }
}

impl From<redb::StorageError> for StoreError {
    fn from(err: redb::StorageError) -> Self {
        Self::Database(err.to_string())
    }
}

impl From<redb::CommitError> for StoreError {
    fn from(err: redb::CommitError) -> Self {
        Self::Transaction(err.to_string())
    }
}
