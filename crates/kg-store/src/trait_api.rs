use uuid::Uuid;

use crate::error::StoreError;
use crate::model::{
    Checkpoint, CommitInput, CommitOutcome, ProfileExport, ProfileProjection, StoredEvent,
};

/// Result of [`EventStore::read_events_incremental`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncrementalEvents {
    /// Cached prefix `(expected_first, expected_last)` matched; append `delta` events in seq order.
    Append(Vec<StoredEvent>),
    /// Cache was absent or invalidated (reset, gap, rollback, or out-of-band rewrite);
    /// contains the full consistent prefix `1..=target_last_seq`.
    Reset(Vec<StoredEvent>),
}

/// Storage-agnostic interface for Kotogram learner state.
///
/// Implemented locally by [`crate::RedbEventStore`] and specified for web scale in
/// `docs/spec/postgres-scale-adapter.md`.
pub trait EventStore: Send + Sync {
    /// Look up an already-committed `request_id` for `profile_id` before executing
    /// state transitions (so retries of terminal commands like `attempt.submit` or
    /// `session.give_up` replay cleanly even after the active prompt was cleared).
    /// Returns `Err(StoreError::IdempotencyPayloadMismatch)` if `request_id` was
    /// previously committed with a different `method` or `request_hash`.
    fn lookup_idempotency(
        &self,
        profile_id: &str,
        request_id: Uuid,
        method: &str,
        request_hash: &str,
    ) -> Result<Option<CommitOutcome>, StoreError>;

    /// Atomically validate `request_id` idempotency, verify `expected_session_rev`,
    /// append events, advance `session_rev`, and persist the command receipt.
    fn commit_command(&self, input: CommitInput) -> Result<CommitOutcome, StoreError>;

    /// Return the current `session_rev` for `(profile_id, session_id)` (0 if unseen).
    fn session_rev(&self, profile_id: &str, session_id: &str) -> Result<u64, StoreError>;

    /// Read append-only events strictly after `after_seq` for a single profile.
    fn read_events(&self, profile_id: &str, after_seq: u64)
    -> Result<Vec<StoredEvent>, StoreError>;

    /// Return whether `ProfileProjection` can be maintained incrementally from
    /// [`Self::read_latest_events_incremental`] without re-reading persisted checkpoints.
    fn supports_projection_cache(&self) -> bool {
        false
    }

    /// Return the highest stored `event_seq` for `profile_id` (`0` if empty).
    fn latest_event_seq(&self, profile_id: &str) -> Result<u64, StoreError> {
        Ok(self.load_projection(profile_id)?.last_event_seq)
    }

    /// Verify a cached prefix `(expected_first, expected_last)` and return either the
    /// incremental tail strictly after `expected_last` up to `target_last_seq` or a full
    /// reset slice `1..=target_last_seq`.
    fn read_events_incremental(
        &self,
        profile_id: &str,
        _expected_first: Option<(u64, Uuid)>,
        _expected_last: Option<(u64, Uuid)>,
        target_last_seq: u64,
    ) -> Result<IncrementalEvents, StoreError> {
        if target_last_seq == 0 {
            return Ok(IncrementalEvents::Reset(Vec::new()));
        }
        let mut events = self.read_events(profile_id, 0)?;
        events.retain(|ev| ev.seq <= target_last_seq);
        Ok(IncrementalEvents::Reset(events))
    }

    /// Atomically determine `latest_event_seq` and verify/read the incremental delta from
    /// `(expected_first, expected_last)`.
    fn read_latest_events_incremental(
        &self,
        profile_id: &str,
        expected_first: Option<(u64, Uuid)>,
        expected_last: Option<(u64, Uuid)>,
    ) -> Result<(u64, IncrementalEvents), StoreError> {
        let target_last_seq = self.latest_event_seq(profile_id)?;
        let inc = self.read_events_incremental(
            profile_id,
            expected_first,
            expected_last,
            target_last_seq,
        )?;
        Ok((target_last_seq, inc))
    }

    /// Load a profile projection using its latest checkpoint plus bounded delta replay.
    fn load_projection(&self, profile_id: &str) -> Result<ProfileProjection, StoreError>;

    /// Ignore checkpoints and replay all events from `seq = 1` for a profile.
    fn rebuild_projection_from_scratch(
        &self,
        profile_id: &str,
    ) -> Result<ProfileProjection, StoreError>;

    /// Persist a fresh checkpoint for `profile_id` at its current head event sequence.
    fn save_checkpoint(&self, profile_id: &str) -> Result<Checkpoint, StoreError>;

    /// Load the latest persisted checkpoint for `profile_id`, if any.
    fn load_checkpoint(&self, profile_id: &str) -> Result<Option<Checkpoint>, StoreError>;

    /// Export all private state owned by `profile_id` (GDPR data portability).
    fn export_profile(&self, profile_id: &str) -> Result<ProfileExport, StoreError>;

    /// Permanently delete all rows owned by `profile_id` without affecting other profiles.
    fn delete_profile(&self, profile_id: &str) -> Result<u64, StoreError>;
}
