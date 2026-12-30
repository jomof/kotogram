#![forbid(unsafe_code)]

pub mod error;
pub mod model;
pub mod pg_wire;
pub mod postgres_contract;
pub mod postgres_store;
pub mod redb_store;
pub mod trait_api;

pub use error::StoreError;
pub use model::{
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CommandCommitRecord, CommitInput, CommitOutcome,
    CommitStatus, EvidenceKind, LearnerEventPayload, LpEvidenceRecord, LpEvidenceSummary,
    ProfileExport, ProfileProjection, SessionProjection, StoredEvent, request_fingerprint,
};
pub use pg_wire::{
    PgColumn, PgConn, PgConnectOptions, PgEndpoint, PgParam, PgQueryResult, PgRow, PgServerError,
    PgTxStatus, PgWireError,
};
pub use postgres_contract::{
    ConformanceReport, DEFAULT_CHECKPOINT_CADENCE, HASH_PARTITIONED_TABLES, LEARNER_RLS_TABLES,
    POSTGRES_HASH_PARTITIONS, POSTGRES_INIT_SQL, PgBouncerPoolMode, PostgresAdapterConfig,
    PostgresContractError, PostgresDdlReport, PostgresTlsMode, TENANT_SCOPE_SET_CONFIG_SQL,
    TENANT_SETTING_NAME, TenantScopeBinding, build_set_local_profile_sql,
    build_tenant_scope_binding, is_loopback_host, run_event_store_conformance_suite,
    run_event_store_semantic_conformance_suite, validate_profile_id_for_sql,
    verify_postgres_init_sql,
};
pub use postgres_store::{
    InMemoryKeyStore, KeyStore, PostgresCredentials, PostgresEventStore, ProfileDek,
    checkpoint_envelope_aad, envelope_decrypt, envelope_encrypt, event_envelope_aad,
};
pub use redb_store::{RedbEventStore, StoreConfig, ensure_outside_git_repo};
pub use trait_api::{EventStore, IncrementalEvents};

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tempfile::TempDir;
    use uuid::Uuid;

    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn sample_commit(
        profile_id: &str,
        session_id: &str,
        request_id: Uuid,
        expected_session_rev: u64,
        method: &str,
        params: serde_json::Value,
        events: Vec<LearnerEventPayload>,
        response_json: serde_json::Value,
    ) -> CommitInput {
        CommitInput {
            profile_id: profile_id.to_owned(),
            session_id: session_id.to_owned(),
            request_id,
            method: method.to_owned(),
            request_hash: request_fingerprint(method, &params),
            expected_session_rev,
            server_timestamp_ms: 1_700_000_000_000 + (expected_session_rev as i64) * 1_000,
            content_edition: "symbolic_fixture-v0".to_owned(),
            events,
            response_json,
        }
    }

    #[test]
    fn idempotent_retry_replays_response_even_after_session_rev_advanced() {
        let store = RedbEventStore::in_memory().unwrap();
        let req_id = Uuid::new_v4();
        let params = json!({"session_id": "s1", "input": "tok_a"});
        let expected_resp = json!({"accepted": true, "session_rev": 1});

        let first = store
            .commit_command(sample_commit(
                "learner-1",
                "s1",
                req_id,
                0,
                "attempt.apply",
                params.clone(),
                vec![LearnerEventPayload::AttemptApplied {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: "[slot_a] [___]".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_a".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                }],
                expected_resp.clone(),
            ))
            .unwrap();

        assert_eq!(first.status, CommitStatus::Committed);
        assert_eq!(first.session_rev, 1);
        assert_eq!(first.event_seqs, vec![1]);

        // Retry with the exact same request_id and original expected_session_rev=0
        // (even though store is now at session_rev=1) with reordered JSON keys!
        let reordered_params = json!({"input": "tok_a", "session_id": "s1"});
        let retry = store
            .commit_command(sample_commit(
                "learner-1",
                "s1",
                req_id,
                0,
                "attempt.apply",
                reordered_params,
                vec![LearnerEventPayload::AttemptApplied {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: "[slot_a] [___]".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_a".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                }],
                expected_resp.clone(),
            ))
            .unwrap();

        assert_eq!(retry.status, CommitStatus::IdempotentReplay);
        assert_eq!(retry.session_rev, 1);
        assert_eq!(retry.event_seqs, vec![1]);
        assert_eq!(retry.response_json, expected_resp);

        // Must NOT have double-appended or double-credited LP evidence.
        let events = store.read_events("learner-1", 0).unwrap();
        assert_eq!(events.len(), 1);
        let proj = store.load_projection("learner-1").unwrap();
        assert_eq!(proj.lp_evidence["lp:sym_a"].unaided_correct, 1);
    }

    #[test]
    fn reusing_request_id_with_different_payload_fails_with_mismatch() {
        let store = RedbEventStore::in_memory().unwrap();
        let req_id = Uuid::new_v4();

        store
            .commit_command(sample_commit(
                "learner-1",
                "s1",
                req_id,
                0,
                "attempt.apply",
                json!({"input": "tok_a"}),
                vec![LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "symbolic_fixture-v0".to_owned(),
                }],
                json!({"ok": true}),
            ))
            .unwrap();

        let err = store
            .commit_command(sample_commit(
                "learner-1",
                "s1",
                req_id,
                0,
                "attempt.apply",
                json!({"input": "tok_DIFFERENT"}),
                vec![LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "symbolic_fixture-v0".to_owned(),
                }],
                json!({"ok": true}),
            ))
            .unwrap_err();

        assert!(matches!(
            err,
            StoreError::IdempotencyPayloadMismatch { request_id } if request_id == req_id
        ));
    }

    #[test]
    fn stale_session_rev_with_new_request_id_conflicts() {
        let store = RedbEventStore::in_memory().unwrap();
        store
            .commit_command(sample_commit(
                "learner-1",
                "s1",
                Uuid::new_v4(),
                0,
                "session.next",
                json!({"session_id": "s1"}),
                vec![LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    target_lp_ids: vec!["lp:sym_a".to_owned()],
                    is_symbolic_fixture: true,
                }],
                json!({"prompt_id": "sym_001"}),
            ))
            .unwrap();

        let err = store
            .commit_command(sample_commit(
                "learner-1",
                "s1",
                Uuid::new_v4(),
                0, // stale! actual is 1
                "session.hint",
                json!({"session_id": "s1"}),
                vec![LearnerEventPayload::HintIssued {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    hint_level: 1,
                }],
                json!({"hint_level": 1}),
            ))
            .unwrap_err();

        assert!(matches!(
            err,
            StoreError::SessionRevConflict {
                expected: 0,
                actual: 1
            }
        ));
        assert_eq!(store.read_events("learner-1", 0).unwrap().len(), 1);
    }

    #[test]
    fn checkpoint_delta_replay_matches_full_scratch_replay_and_survives_derived_wipe() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("private_learner.redb");
        let store = RedbEventStore::open_with_config(
            &db_path,
            StoreConfig {
                auto_checkpoint_every: 3,
                ..StoreConfig::default()
            },
        )
        .unwrap();

        let req_ids: Vec<Uuid> = (0..7).map(|_| Uuid::new_v4()).collect();

        // Commit a realistic multi-event sequence spanning checkpoint boundaries (3, 6, +1 delta).
        let steps: Vec<(&str, Vec<LearnerEventPayload>)> = vec![
            (
                "session.next",
                vec![
                    LearnerEventPayload::SessionStarted {
                        session_id: "s1".to_owned(),
                        content_edition: "symbolic_fixture-v0".to_owned(),
                    },
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s1".to_owned(),
                        prompt_id: "sym_001".to_owned(),
                        target_lp_ids: vec!["lp:sym_a".to_owned(), "lp:sym_b".to_owned()],
                        is_symbolic_fixture: true,
                    },
                ],
            ),
            (
                "attempt.apply",
                vec![LearnerEventPayload::AttemptApplied {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: "[___] [___]".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_a".to_owned(),
                        kind: EvidenceKind::UnaidedError,
                    }],
                }],
            ),
            (
                "session.hint",
                vec![LearnerEventPayload::HintIssued {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    hint_level: 1,
                }],
            ),
            (
                "attempt.apply",
                vec![LearnerEventPayload::AttemptApplied {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: "[slot_a] [___]".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_a".to_owned(),
                        kind: EvidenceKind::AssistedOrHint,
                    }],
                }],
            ),
            (
                "attempt.submit",
                vec![LearnerEventPayload::AttemptSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    completed: true,
                    display_mask: "[slot_a] [slot_b]".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_b".to_owned(),
                        kind: EvidenceKind::AssistedOrHint,
                    }],
                }],
            ),
            (
                "feedback.submit",
                vec![LearnerEventPayload::FeedbackSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    kind: "unseen_alt_challenge".to_owned(),
                    ticket_id: "tkt_001".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_b".to_owned(),
                        kind: EvidenceKind::AbstainUnseenAlt,
                    }],
                }],
            ),
            (
                "session.next",
                vec![LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_002".to_owned(),
                    target_lp_ids: vec!["lp:sym_c".to_owned()],
                    is_symbolic_fixture: true,
                }],
            ),
        ];

        for (rev, (method, evs)) in steps.into_iter().enumerate() {
            store
                .commit_command(sample_commit(
                    "learner-replay",
                    "s1",
                    req_ids[rev],
                    rev as u64,
                    method,
                    json!({"step": rev}),
                    evs,
                    json!({"step": rev, "session_rev": rev + 1}),
                ))
                .unwrap();
        }

        // Auto-checkpoint should exist and be behind head (delta replay exercised).
        let cp = store.load_checkpoint("learner-replay").unwrap().unwrap();
        assert!(cp.checkpoint_event_seq > 0);
        assert!(cp.checkpoint_event_seq < 8);

        let via_checkpoint = store.load_projection("learner-replay").unwrap();
        let from_scratch = store
            .rebuild_projection_from_scratch("learner-replay")
            .unwrap();
        assert_eq!(via_checkpoint, from_scratch);

        // Retry never erased unaided_error on lp:sym_a.
        assert_eq!(via_checkpoint.lp_evidence["lp:sym_a"].unaided_error, 1);
        assert_eq!(via_checkpoint.lp_evidence["lp:sym_a"].assisted_or_hint, 1);
        assert_eq!(via_checkpoint.lp_evidence["lp:sym_b"].abstain_unseen_alt, 1);
        assert_eq!(via_checkpoint.sessions["s1"].prompts_completed, 1);
        assert_eq!(
            via_checkpoint.sessions["s1"].active_prompt_id.as_deref(),
            Some("sym_002")
        );

        // Clear checkpoint and verify identical projection.
        store.clear_checkpoint("learner-replay").unwrap();
        assert!(store.load_checkpoint("learner-replay").unwrap().is_none());
        assert_eq!(
            store.load_projection("learner-replay").unwrap(),
            from_scratch
        );

        // Wipe ALL derived tables (idempotency, session_rev, checkpoints) and rebuild from logs!
        store.rebuild_derived_tables_from_logs().unwrap();
        assert_eq!(
            store.load_projection("learner-replay").unwrap(),
            from_scratch
        );
        assert_eq!(store.session_rev("learner-replay", "s1").unwrap(), 7);

        // Idempotency must STILL hold after full rebuild from append-only logs!
        let replayed = store
            .commit_command(sample_commit(
                "learner-replay",
                "s1",
                req_ids[0],
                0,
                "session.next",
                json!({"step": 0}),
                vec![LearnerEventPayload::SessionStarted {
                    session_id: "s1".to_owned(),
                    content_edition: "symbolic_fixture-v0".to_owned(),
                }],
                json!({"step": 0, "session_rev": 1}),
            ))
            .unwrap();
        assert_eq!(replayed.status, CommitStatus::IdempotentReplay);
        assert_eq!(replayed.session_rev, 1);

        // Re-open database file from disk to verify crash/restart durability.
        drop(store);
        let reopened = RedbEventStore::open(&db_path).unwrap();
        assert_eq!(
            reopened.load_projection("learner-replay").unwrap(),
            from_scratch
        );
        assert_eq!(reopened.session_rev("learner-replay", "s1").unwrap(), 7);
    }

    #[test]
    fn tenant_isolation_and_privacy_export_delete() {
        let store = RedbEventStore::in_memory().unwrap();
        let shared_uuid = Uuid::new_v4();

        for profile in ["alice", "bob"] {
            store
                .commit_command(sample_commit(
                    profile,
                    "s1",
                    shared_uuid, // Same UUID in two profiles must NOT collide across tenants
                    0,
                    "session.next",
                    json!({"profile_note": profile}),
                    vec![LearnerEventPayload::PromptAssigned {
                        session_id: "s1".to_owned(),
                        prompt_id: format!("sym_{profile}"),
                        target_lp_ids: vec!["lp:sym_1".to_owned()],
                        is_symbolic_fixture: true,
                    }],
                    json!({"owner": profile}),
                ))
                .unwrap();
        }
        store.save_checkpoint("alice").unwrap();
        store.save_checkpoint("bob").unwrap();

        let export_alice = store.export_profile("alice").unwrap();
        assert_eq!(export_alice.profile_id, "alice");
        assert_eq!(export_alice.events.len(), 1);
        assert_eq!(export_alice.command_commits.len(), 1);

        let removed = store.delete_profile("alice").unwrap();
        assert!(removed >= 5); // event + command + idemp + session_rev + checkpoint

        // Alice is completely gone; Bob is untouched.
        assert!(store.read_events("alice", 0).unwrap().is_empty());
        assert_eq!(store.session_rev("alice", "s1").unwrap(), 0);
        assert!(store.load_checkpoint("alice").unwrap().is_none());

        assert_eq!(store.read_events("bob", 0).unwrap().len(), 1);
        assert_eq!(store.session_rev("bob", "s1").unwrap(), 1);
        assert!(store.load_checkpoint("bob").unwrap().is_some());
    }

    #[test]
    fn refuses_opening_private_learner_db_inside_git_repo() {
        let tmp = TempDir::new().unwrap();
        // Case 1: regular clone with `.git/` directory
        let repo_dir = tmp.path().join("fake-repo");
        std::fs::create_dir_all(repo_dir.join(".git")).unwrap();
        let nested_db = repo_dir.join("data/private/learner.redb");
        let err = RedbEventStore::open(&nested_db).err().unwrap();
        assert!(matches!(err, StoreError::PrivateStateInsideGitRepo { .. }));

        // Case 2: git worktree with `.git` file
        let wt_dir = tmp.path().join("fake-worktree");
        std::fs::create_dir_all(&wt_dir).unwrap();
        std::fs::write(wt_dir.join(".git"), "gitdir: /somewhere/else\n").unwrap();
        let wt_db = wt_dir.join("learner.redb");
        let err = RedbEventStore::open(&wt_db).err().unwrap();
        assert!(matches!(err, StoreError::PrivateStateInsideGitRepo { .. }));

        // Case 3: outside any git repo succeeds
        let safe_db = tmp.path().join("outside-repo/learner.redb");
        let ok_store = RedbEventStore::open(&safe_db);
        assert!(ok_store.is_ok());
    }

    #[test]
    fn concurrent_same_request_id_and_session_rev_race_preserve_single_commit() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let store = Arc::new(RedbEventStore::in_memory().unwrap());

        // Eight threads race with the same request_id: expect 1 Committed and 7 IdempotentReplay.
        let shared_req = Uuid::new_v4();
        let barrier1 = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = Arc::clone(&store);
            let b = Arc::clone(&barrier1);
            handles.push(thread::spawn(move || {
                b.wait();
                s.commit_command(sample_commit(
                    "race-learner",
                    "s1",
                    shared_req,
                    0,
                    "session.next",
                    json!({"session_id": "s1"}),
                    vec![LearnerEventPayload::PromptAssigned {
                        session_id: "s1".to_owned(),
                        prompt_id: "sym_001".to_owned(),
                        target_lp_ids: vec!["lp:sym_a".to_owned()],
                        is_symbolic_fixture: true,
                    }],
                    json!({"session_rev": 1}),
                ))
                .unwrap()
            }));
        }
        let mut committed = 0usize;
        let mut replayed = 0usize;
        for h in handles {
            match h.join().unwrap().status {
                CommitStatus::Committed => committed += 1,
                CommitStatus::IdempotentReplay => replayed += 1,
            }
        }
        assert_eq!(committed, 1);
        assert_eq!(replayed, 7);
        assert_eq!(store.read_events("race-learner", 0).unwrap().len(), 1);

        // Eight threads race with distinct request_ids at expected_session_rev=1:
        // expect 1 Committed and 7 SessionRevConflict.
        let barrier2 = Arc::new(Barrier::new(8));
        let mut race_handles = Vec::new();
        for idx in 0..8 {
            let s = Arc::clone(&store);
            let b = Arc::clone(&barrier2);
            race_handles.push(thread::spawn(move || {
                b.wait();
                s.commit_command(sample_commit(
                    "race-learner",
                    "s1",
                    Uuid::new_v4(),
                    1,
                    "session.hint",
                    json!({"session_id": "s1", "worker": idx}),
                    vec![LearnerEventPayload::HintIssued {
                        session_id: "s1".to_owned(),
                        prompt_id: "sym_001".to_owned(),
                        hint_level: 1,
                    }],
                    json!({"session_rev": 2}),
                ))
            }));
        }
        let mut wins = 0usize;
        let mut conflicts = 0usize;
        for h in race_handles {
            match h.join().unwrap() {
                Ok(out) if out.status == CommitStatus::Committed => wins += 1,
                Err(StoreError::SessionRevConflict {
                    expected: 1,
                    actual: 2,
                }) => conflicts += 1,
                other => panic!("unexpected race result: {other:?}"),
            }
        }
        assert_eq!(wins, 1);
        assert_eq!(conflicts, 7);
        assert_eq!(store.read_events("race-learner", 0).unwrap().len(), 2);
        assert_eq!(store.session_rev("race-learner", "s1").unwrap(), 2);
    }

    #[test]
    fn profile_reset_clears_projection_and_matches_full_replay() {
        let store = RedbEventStore::in_memory_with_config(StoreConfig {
            auto_checkpoint_every: 2,
            ..StoreConfig::default()
        })
        .unwrap();

        store
            .commit_command(sample_commit(
                "reset-learner",
                "s1",
                Uuid::new_v4(),
                0,
                "attempt.apply",
                json!({"a": 1}),
                vec![LearnerEventPayload::AttemptApplied {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: "[slot_a] [___]".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_a".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                }],
                json!({"ok": true}),
            ))
            .unwrap();

        store
            .commit_command(sample_commit(
                "reset-learner",
                "s1",
                Uuid::new_v4(),
                1,
                "profile.reset",
                json!({"reason": "user_requested"}),
                vec![LearnerEventPayload::ProfileReset {
                    reason: "user_requested".to_owned(),
                }],
                json!({"reset": true}),
            ))
            .unwrap();

        let proj = store.load_projection("reset-learner").unwrap();
        let rebuilt = store
            .rebuild_projection_from_scratch("reset-learner")
            .unwrap();
        assert_eq!(proj, rebuilt);
        assert_eq!(proj.reset_count, 1);
        assert_eq!(proj.last_event_seq, 2);
        assert!(proj.sessions.is_empty());
        assert!(proj.lp_evidence.is_empty());
    }

    #[test]
    fn preview_command_round_trips_and_never_mutates_lp_evidence() {
        let store = RedbEventStore::in_memory_with_config(StoreConfig {
            auto_checkpoint_every: 1,
            ..StoreConfig::default()
        })
        .unwrap();

        let pack_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        store
            .commit_command(sample_commit(
                "dev-preview",
                "preview-session",
                Uuid::new_v4(),
                0,
                "preview.command",
                json!({"action": "open_teach", "argument": "p01"}),
                vec![LearnerEventPayload::PreviewCommand {
                    session_id: "preview-session".to_owned(),
                    pack_sha256: pack_hash.to_owned(),
                    action: "open_teach".to_owned(),
                    argument: Some("p01".to_owned()),
                }],
                json!({"ok": true}),
            ))
            .unwrap();

        store
            .commit_command(sample_commit(
                "dev-preview",
                "preview-session",
                Uuid::new_v4(),
                1,
                "preview.command",
                json!({"action": "begin_practice"}),
                vec![LearnerEventPayload::PreviewCommand {
                    session_id: "preview-session".to_owned(),
                    pack_sha256: pack_hash.to_owned(),
                    action: "begin_practice".to_owned(),
                    argument: None,
                }],
                json!({"ok": true}),
            ))
            .unwrap();

        let events = store.read_events("dev-preview", 0).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0].payload,
            LearnerEventPayload::PreviewCommand {
                session_id: "preview-session".to_owned(),
                pack_sha256: pack_hash.to_owned(),
                action: "open_teach".to_owned(),
                argument: Some("p01".to_owned()),
            }
        );
        assert_eq!(
            events[1].payload,
            LearnerEventPayload::PreviewCommand {
                session_id: "preview-session".to_owned(),
                pack_sha256: pack_hash.to_owned(),
                action: "begin_practice".to_owned(),
                argument: None,
            }
        );

        let proj = store.load_projection("dev-preview").unwrap();
        let rebuilt = store
            .rebuild_projection_from_scratch("dev-preview")
            .unwrap();
        assert_eq!(proj, rebuilt);
        assert_eq!(proj.total_events, 2);
        assert!(proj.lp_evidence.is_empty());
        let sess = &proj.sessions["preview-session"];
        assert_eq!(sess.session_rev, 2);
        assert_eq!(sess.prompts_completed, 0);
        assert_eq!(sess.given_up_count, 0);
    }
}
