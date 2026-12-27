//! Integration tests verifying Kotogram Scorecard Row 10 `redb` storage guarantees:
//! persistence/reopen replay determinism, optimistic concurrency and idempotency under
//! sequential and multi-threaded contention, strict tenant isolation, outside-git-repo
//! path enforcement, and privacy export/delete/reset semantics.

use std::sync::{Arc, Barrier};
use std::thread;

use kg_store::{
    CommitInput, CommitStatus, EventStore, EvidenceKind, LearnerEventPayload, LpEvidenceRecord,
    RedbEventStore, StoreConfig, StoreError, ensure_outside_git_repo, request_fingerprint,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

fn outside_tempdir() -> TempDir {
    let tmp = TempDir::new().expect("create tempdir");
    assert!(
        ensure_outside_git_repo(tmp.path()).is_ok(),
        "tempdir {} must lie outside any git repository",
        tmp.path().display()
    );
    tmp
}

#[allow(clippy::too_many_arguments)]
fn build_commit(
    profile_id: &str,
    session_id: &str,
    request_id: Uuid,
    expected_session_rev: u64,
    method: &str,
    params: Value,
    events: Vec<LearnerEventPayload>,
    response_json: Value,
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

fn start_event(session_id: &str) -> LearnerEventPayload {
    LearnerEventPayload::SessionStarted {
        session_id: session_id.to_owned(),
        content_edition: "symbolic_fixture-v0".to_owned(),
    }
}

fn apply_event(session_id: &str, lp_id: &str, kind: EvidenceKind) -> LearnerEventPayload {
    LearnerEventPayload::AttemptApplied {
        session_id: session_id.to_owned(),
        prompt_id: "sym_001".to_owned(),
        slot_id: Some("slot_a".to_owned()),
        accepted: matches!(
            kind,
            EvidenceKind::UnaidedCorrect | EvidenceKind::AssistedOrHint
        ),
        display_mask: "[slot_a]".to_owned(),
        evidence: vec![LpEvidenceRecord {
            lp_id: lp_id.to_owned(),
            kind,
        }],
    }
}

#[test]
fn disk_persistence_reopen_preserves_events_export_pagination_and_idempotency() {
    let tmp = outside_tempdir();
    let db_path = tmp.path().join("state/learner.redb");

    let req_s1_start = Uuid::new_v4();
    let req_s1_giveup = Uuid::new_v4();
    let req_s2_start = Uuid::new_v4();

    let (export_before, events_before, proj_before) = {
        let store = RedbEventStore::open_with_config(
            &db_path,
            StoreConfig {
                auto_checkpoint_every: 2,
                ..StoreConfig::default()
            },
        )
        .unwrap();

        let out1 = store
            .commit_command(build_commit(
                "learner-disk",
                "s1",
                req_s1_start,
                0,
                "session.next",
                json!({"session_id": "s1", "seed": 42}),
                vec![
                    start_event("s1"),
                    apply_event("s1", "lp:sym_exposed", EvidenceKind::ExposedOnly),
                ],
                json!({"rev": 1, "session": "s1"}),
            ))
            .unwrap();
        assert_eq!(out1.event_seqs, vec![1, 2]);

        let out2 = store
            .commit_command(build_commit(
                "learner-disk",
                "s1",
                req_s1_giveup,
                1,
                "session.give_up",
                json!({"session_id": "s1"}),
                vec![LearnerEventPayload::PromptGivenUp {
                    session_id: "s1".to_owned(),
                    prompt_id: "sym_001".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:sym_unobs".to_owned(),
                        kind: EvidenceKind::Unobserved,
                    }],
                }],
                json!({"rev": 2, "given_up": true}),
            ))
            .unwrap();
        assert_eq!(out2.event_seqs, vec![3]);

        // Separate session under the same profile maintains its own session_rev counter.
        let out3 = store
            .commit_command(build_commit(
                "learner-disk",
                "s2",
                req_s2_start,
                0,
                "session.next",
                json!({"session_id": "s2"}),
                vec![start_event("s2")],
                json!({"rev": 1, "session": "s2"}),
            ))
            .unwrap();
        assert_eq!(out3.session_rev, 1);
        assert_eq!(out3.event_seqs, vec![4]);

        (
            store.export_profile("learner-disk").unwrap(),
            store.read_events("learner-disk", 0).unwrap(),
            store.load_projection("learner-disk").unwrap(),
        )
    };

    // Reopen fresh from disk with no derived-table rebuild.
    let reopened = RedbEventStore::open(&db_path).unwrap();
    let events_after = reopened.read_events("learner-disk", 0).unwrap();
    assert_eq!(events_after, events_before);
    assert_eq!(
        events_after.iter().map(|e| e.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        reopened
            .read_events("learner-disk", 2)
            .unwrap()
            .iter()
            .map(|e| e.seq)
            .collect::<Vec<_>>(),
        vec![3, 4]
    );
    assert!(reopened.read_events("learner-disk", 4).unwrap().is_empty());

    let export_after = reopened.export_profile("learner-disk").unwrap();
    assert_eq!(export_after.schema, "kotogram-profile-export/v1");
    assert_eq!(export_after, export_before);
    assert_eq!(export_after.command_commits.len(), 3);

    let proj_after = reopened.load_projection("learner-disk").unwrap();
    assert_eq!(proj_after, proj_before);
    assert_eq!(
        reopened
            .rebuild_projection_from_scratch("learner-disk")
            .unwrap(),
        proj_before
    );
    assert_eq!(proj_after.lp_evidence["lp:sym_exposed"].exposed_only, 1);
    assert_eq!(proj_after.lp_evidence["lp:sym_unobs"].unobserved, 1);
    assert_eq!(proj_after.sessions["s1"].given_up_count, 1);
    assert_eq!(proj_after.sessions["s2"].session_rev, 1);
    assert_eq!(reopened.session_rev("learner-disk", "s1").unwrap(), 2);
    assert_eq!(reopened.session_rev("learner-disk", "s2").unwrap(), 1);

    // Idempotent replay, payload mismatch, and session_rev conflict survive reopen directly.
    let replay = reopened
        .commit_command(build_commit(
            "learner-disk",
            "s1",
            req_s1_start,
            0,
            "session.next",
            json!({"seed": 42, "session_id": "s1"}),
            vec![start_event("s1")],
            json!({"ignored": true}),
        ))
        .unwrap();
    assert_eq!(replay.status, CommitStatus::IdempotentReplay);
    assert_eq!(replay.session_rev, 1);
    assert_eq!(replay.event_seqs, vec![1, 2]);
    assert_eq!(replay.response_json, json!({"rev": 1, "session": "s1"}));

    let mismatch = reopened
        .commit_command(build_commit(
            "learner-disk",
            "s1",
            req_s1_start,
            0,
            "session.next",
            json!({"session_id": "s1", "seed": 99}),
            vec![start_event("s1")],
            json!({}),
        ))
        .unwrap_err();
    assert!(matches!(
        mismatch,
        StoreError::IdempotencyPayloadMismatch { request_id } if request_id == req_s1_start
    ));

    let conflict = reopened
        .commit_command(build_commit(
            "learner-disk",
            "s1",
            Uuid::new_v4(),
            1,
            "session.next",
            json!({"session_id": "s1"}),
            vec![start_event("s1")],
            json!({}),
        ))
        .unwrap_err();
    assert!(matches!(
        conflict,
        StoreError::SessionRevConflict {
            expected: 1,
            actual: 2
        }
    ));

    // Derived-table rebuild also preserves payload-mismatch rejection.
    reopened.rebuild_derived_tables_from_logs().unwrap();
    let mismatch_after_rebuild = reopened
        .lookup_idempotency("learner-disk", req_s1_giveup, "session.give_up", "wrong")
        .unwrap_err();
    assert!(matches!(
        mismatch_after_rebuild,
        StoreError::IdempotencyPayloadMismatch { request_id } if request_id == req_s1_giveup
    ));
    assert_eq!(reopened.read_events("learner-disk", 0).unwrap().len(), 4);
}

#[test]
fn idempotency_lookup_method_mismatch_future_rev_and_input_validation() {
    let store = RedbEventStore::in_memory().unwrap();
    let req_id = Uuid::new_v4();
    let params = json!({"session_id": "s1", "token": "a"});
    let hash = request_fingerprint("attempt.apply", &params);

    assert!(
        store
            .lookup_idempotency("p1", req_id, "attempt.apply", &hash)
            .unwrap()
            .is_none()
    );

    store
        .commit_command(build_commit(
            "p1",
            "s1",
            req_id,
            0,
            "attempt.apply",
            params.clone(),
            vec![start_event("s1")],
            json!({"ok": true}),
        ))
        .unwrap();

    // Exact match returns cached outcome as IdempotentReplay.
    let found = store
        .lookup_idempotency("p1", req_id, "attempt.apply", &hash)
        .unwrap()
        .expect("cached entry");
    assert_eq!(found.status, CommitStatus::IdempotentReplay);
    assert_eq!(found.response_json, json!({"ok": true}));

    // Same hash with a different RPC method is rejected by both lookup and commit.
    let lookup_err = store
        .lookup_idempotency("p1", req_id, "attempt.submit", &hash)
        .unwrap_err();
    assert!(matches!(
        lookup_err,
        StoreError::IdempotencyPayloadMismatch { request_id } if request_id == req_id
    ));

    let mut wrong_method = build_commit(
        "p1",
        "s1",
        req_id,
        0,
        "attempt.submit",
        params.clone(),
        vec![start_event("s1")],
        json!({}),
    );
    wrong_method.request_hash = hash.clone();
    assert!(matches!(
        store.commit_command(wrong_method).unwrap_err(),
        StoreError::IdempotencyPayloadMismatch { request_id } if request_id == req_id
    ));

    // Idempotency mismatch takes precedence over stale expected_session_rev.
    let stale_mismatch = store
        .commit_command(build_commit(
            "p1",
            "s1",
            req_id,
            99,
            "attempt.apply",
            json!({"session_id": "s1", "token": "b"}),
            vec![start_event("s1")],
            json!({}),
        ))
        .unwrap_err();
    assert!(matches!(
        stale_mismatch,
        StoreError::IdempotencyPayloadMismatch { request_id } if request_id == req_id
    ));

    // Future expected_session_rev with a new request_id reports actual revision.
    let future_err = store
        .commit_command(build_commit(
            "p1",
            "s1",
            Uuid::new_v4(),
            5,
            "attempt.apply",
            params.clone(),
            vec![start_event("s1")],
            json!({}),
        ))
        .unwrap_err();
    assert!(matches!(
        future_err,
        StoreError::SessionRevConflict {
            expected: 5,
            actual: 1
        }
    ));

    // Empty events and blank identifiers are rejected without mutating the store.
    assert!(matches!(
        store
            .commit_command(build_commit(
                "p1",
                "s1",
                Uuid::new_v4(),
                1,
                "attempt.apply",
                params.clone(),
                vec![],
                json!({}),
            ))
            .unwrap_err(),
        StoreError::InvalidArgument(_)
    ));
    for (profile, session, method) in [
        ("   ", "s1", "attempt.apply"),
        ("p1", "", "attempt.apply"),
        ("p1", "s1", " \t"),
    ] {
        assert!(matches!(
            store
                .commit_command(build_commit(
                    profile,
                    session,
                    Uuid::new_v4(),
                    1,
                    method,
                    params.clone(),
                    vec![start_event("s1")],
                    json!({}),
                ))
                .unwrap_err(),
            StoreError::InvalidArgument(_)
        ));
    }

    assert_eq!(store.session_rev("p1", "s1").unwrap(), 1);
    assert_eq!(store.read_events("p1", 0).unwrap().len(), 1);
}

#[test]
fn disk_multi_threaded_contention_handles_replay_payload_mismatch_and_rev_conflict() {
    let tmp = outside_tempdir();
    let db_path = tmp.path().join("contended.redb");
    let store = Arc::new(RedbEventStore::open(&db_path).unwrap());

    // Eight threads race with the same request_id and identical payload.
    let same_req = Uuid::new_v4();
    let barrier1 = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let s = Arc::clone(&store);
            let b = Arc::clone(&barrier1);
            thread::spawn(move || {
                b.wait();
                s.commit_command(build_commit(
                    "race",
                    "s1",
                    same_req,
                    0,
                    "session.next",
                    json!({"session_id": "s1"}),
                    vec![start_event("s1")],
                    json!({"rev": 1}),
                ))
                .unwrap()
            })
        })
        .collect();
    let mut committed = 0usize;
    let mut replayed = 0usize;
    for h in handles {
        match h.join().unwrap().status {
            CommitStatus::Committed => committed += 1,
            CommitStatus::IdempotentReplay => replayed += 1,
        }
    }
    assert_eq!((committed, replayed), (1, 7));

    // Eight threads race with the same request_id and distinct conflicting payloads.
    let conflict_req = Uuid::new_v4();
    let barrier2 = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|idx| {
            let s = Arc::clone(&store);
            let b = Arc::clone(&barrier2);
            thread::spawn(move || {
                b.wait();
                s.commit_command(build_commit(
                    "race",
                    "s1",
                    conflict_req,
                    1,
                    "attempt.apply",
                    json!({"session_id": "s1", "worker": idx}),
                    vec![apply_event("s1", "lp:sym_a", EvidenceKind::UnaidedCorrect)],
                    json!({"winner": idx}),
                ))
            })
        })
        .collect();
    let mut winning_worker = None;
    let mut mismatches = 0usize;
    for h in handles {
        match h.join().unwrap() {
            Ok(out) if out.status == CommitStatus::Committed => {
                assert!(winning_worker.is_none(), "at most one commit may win");
                winning_worker = out.response_json["winner"].as_u64();
            }
            Err(StoreError::IdempotencyPayloadMismatch { request_id })
                if request_id == conflict_req =>
            {
                mismatches += 1;
            }
            other => panic!("unexpected conflicting-payload race result: {other:?}"),
        }
    }
    let winner = winning_worker.expect("one worker must commit");
    assert_eq!(mismatches, 7);

    // Eight threads race with distinct request_ids at expected_session_rev=2.
    let barrier3 = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|idx| {
            let s = Arc::clone(&store);
            let b = Arc::clone(&barrier3);
            thread::spawn(move || {
                b.wait();
                s.commit_command(build_commit(
                    "race",
                    "s1",
                    Uuid::new_v4(),
                    2,
                    "attempt.apply",
                    json!({"session_id": "s1", "worker": idx}),
                    vec![apply_event("s1", "lp:sym_b", EvidenceKind::UnaidedCorrect)],
                    json!({"rev": 3, "worker": idx}),
                ))
            })
        })
        .collect();
    let mut rev_wins = 0usize;
    let mut rev_conflicts = 0usize;
    for h in handles {
        match h.join().unwrap() {
            Ok(out) if out.status == CommitStatus::Committed => rev_wins += 1,
            Err(StoreError::SessionRevConflict {
                expected: 2,
                actual: 3,
            }) => rev_conflicts += 1,
            other => panic!("unexpected session_rev race result: {other:?}"),
        }
    }
    assert_eq!((rev_wins, rev_conflicts), (1, 7));

    drop(store);

    // Two separate MultiWriter handles targeting the same on-disk DB serialize cleanly.
    let h1 = Arc::new(RedbEventStore::open(&db_path).unwrap());
    let h2 = Arc::new(RedbEventStore::open(&db_path).unwrap());
    let barrier4 = Arc::new(Barrier::new(2));
    let t1 = {
        let s = Arc::clone(&h1);
        let b = Arc::clone(&barrier4);
        thread::spawn(move || {
            b.wait();
            s.commit_command(build_commit(
                "race",
                "s1",
                Uuid::new_v4(),
                3,
                "session.next",
                json!({"handle": 1}),
                vec![start_event("s1")],
                json!({"handle": 1}),
            ))
        })
    };
    let t2 = {
        let s = Arc::clone(&h2);
        let b = Arc::clone(&barrier4);
        thread::spawn(move || {
            b.wait();
            s.commit_command(build_commit(
                "race",
                "s1",
                Uuid::new_v4(),
                3,
                "session.next",
                json!({"handle": 2}),
                vec![start_event("s1")],
                json!({"handle": 2}),
            ))
        })
    };
    let mut handle_wins = 0usize;
    let mut handle_conflicts = 0usize;
    for res in [t1.join().unwrap(), t2.join().unwrap()] {
        match res {
            Ok(out) if out.status == CommitStatus::Committed => handle_wins += 1,
            Err(StoreError::SessionRevConflict {
                expected: 3,
                actual: 4,
            }) => handle_conflicts += 1,
            other => panic!("unexpected multi-handle result: {other:?}"),
        }
    }
    assert_eq!((handle_wins, handle_conflicts), (1, 1));
    drop(h1);
    drop(h2);

    // Reopen and verify exact state with zero duplicate events.
    let reopened = RedbEventStore::open(&db_path).unwrap();
    let events = reopened.read_events("race", 0).unwrap();
    assert_eq!(
        events.iter().map(|e| e.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(reopened.session_rev("race", "s1").unwrap(), 4);
    let winning_hash = request_fingerprint(
        "attempt.apply",
        &json!({"session_id": "s1", "worker": winner}),
    );
    let cached = reopened
        .lookup_idempotency("race", conflict_req, "attempt.apply", &winning_hash)
        .unwrap()
        .expect("winning payload retained");
    assert_eq!(cached.response_json, json!({"winner": winner}));
}

#[test]
fn tenant_isolation_across_prefix_similar_profiles_and_shared_request_ids() {
    let tmp = outside_tempdir();
    let db_path = tmp.path().join("tenants.redb");
    let shared_req = Uuid::new_v4();

    let (export_alice2_before, export_alic_before) = {
        let store = RedbEventStore::open(&db_path).unwrap();

        for (profile, method, lp) in [
            ("alic", "session.next", "lp:alic"),
            ("alice", "attempt.apply", "lp:alice"),
            ("alice-2", "session.hint", "lp:alice2"),
        ] {
            store
                .commit_command(build_commit(
                    profile,
                    "s1",
                    shared_req,
                    0,
                    method,
                    json!({"owner": profile}),
                    vec![apply_event("s1", lp, EvidenceKind::UnaidedCorrect)],
                    json!({"owner": profile, "method": method}),
                ))
                .unwrap();
            store.save_checkpoint(profile).unwrap();
        }

        // Cross-tenant lookup with the same UUID must see only each tenant's own payload/method.
        for (profile, method) in [("alic", "session.next"), ("alice-2", "session.hint")] {
            let hash = request_fingerprint(method, &json!({"owner": profile}));
            let outcome = store
                .lookup_idempotency(profile, shared_req, method, &hash)
                .unwrap()
                .expect("tenant entry present");
            assert_eq!(outcome.response_json["owner"], profile);
        }

        // Export for alice contains zero records from neighbor profiles.
        let export_alice = store.export_profile("alice").unwrap();
        assert_eq!(export_alice.events.len(), 1);
        assert_eq!(export_alice.events[0].profile_id, "alice");
        assert!(export_alice.projection.lp_evidence.contains_key("lp:alice"));
        assert!(!export_alice.projection.lp_evidence.contains_key("lp:alic"));
        assert!(
            !export_alice
                .projection
                .lp_evidence
                .contains_key("lp:alice2")
        );

        let e_alice2 = store.export_profile("alice-2").unwrap();
        let e_alic = store.export_profile("alic").unwrap();

        // Resetting alice leaves neighbor profiles untouched.
        store
            .commit_command(build_commit(
                "alice",
                "s1",
                Uuid::new_v4(),
                1,
                "profile.reset",
                json!({"reason": "user"}),
                vec![LearnerEventPayload::ProfileReset {
                    reason: "user".to_owned(),
                }],
                json!({"reset": true}),
            ))
            .unwrap();
        store.clear_checkpoint("alice").unwrap();
        assert!(store.load_checkpoint("alic").unwrap().is_some());
        assert!(store.load_checkpoint("alice-2").unwrap().is_some());
        assert_eq!(store.export_profile("alic").unwrap(), e_alic);
        assert_eq!(store.export_profile("alice-2").unwrap(), e_alice2);

        // Deleting alice removes only alice.
        let deleted = store.delete_profile("alice").unwrap();
        assert!(deleted >= 6);
        assert_eq!(store.delete_profile("alice").unwrap(), 0);

        (e_alice2, e_alic)
    };

    // Reopen and verify neighbor profiles remain identical and alice stays gone.
    let reopened = RedbEventStore::open(&db_path).unwrap();
    assert!(reopened.read_events("alice", 0).unwrap().is_empty());
    assert_eq!(reopened.export_profile("alic").unwrap(), export_alic_before);
    assert_eq!(
        reopened.export_profile("alice-2").unwrap(),
        export_alice2_before
    );
    assert_eq!(reopened.session_rev("alic", "s1").unwrap(), 1);
    assert_eq!(reopened.session_rev("alice-2", "s1").unwrap(), 1);
    assert!(reopened.load_checkpoint("alic").unwrap().is_some());
    assert!(reopened.load_checkpoint("alice-2").unwrap().is_some());
}

#[test]
fn delete_and_reset_prevent_ghost_replay_across_reopen_and_derived_rebuild() {
    let tmp = outside_tempdir();
    let db_path = tmp.path().join("privacy.redb");
    let old_req_s1 = Uuid::new_v4();
    let old_req_s2 = Uuid::new_v4();
    let reset_pre_req = Uuid::new_v4();

    {
        let store = RedbEventStore::open(&db_path).unwrap();

        // Profile to be hard-deleted spans two sessions and has a checkpoint.
        store
            .commit_command(build_commit(
                "erased",
                "s1",
                old_req_s1,
                0,
                "attempt.apply",
                json!({"v": 1}),
                vec![apply_event("s1", "lp:secret", EvidenceKind::UnaidedCorrect)],
                json!({"old": true}),
            ))
            .unwrap();
        store
            .commit_command(build_commit(
                "erased",
                "s2",
                old_req_s2,
                0,
                "attempt.apply",
                json!({"v": 2}),
                vec![apply_event("s2", "lp:secret", EvidenceKind::UnaidedError)],
                json!({"old": true}),
            ))
            .unwrap();
        store.save_checkpoint("erased").unwrap();
        assert!(store.delete_profile("erased").unwrap() >= 9);

        // Profile to be soft-reset gets evidence, a ProfileReset event, then fresh activity.
        store
            .commit_command(build_commit(
                "soft-reset",
                "s1",
                reset_pre_req,
                0,
                "attempt.apply",
                json!({"v": 1}),
                vec![apply_event(
                    "s1",
                    "lp:before_reset",
                    EvidenceKind::UnaidedError,
                )],
                json!({"before": true}),
            ))
            .unwrap();
        store
            .commit_command(build_commit(
                "soft-reset",
                "s1",
                Uuid::new_v4(),
                1,
                "profile.reset",
                json!({"reason": "fresh_start"}),
                vec![LearnerEventPayload::ProfileReset {
                    reason: "fresh_start".to_owned(),
                }],
                json!({"reset": true}),
            ))
            .unwrap();
        store.save_checkpoint("soft-reset").unwrap();
    }

    let reopened = RedbEventStore::open(&db_path).unwrap();
    reopened.rebuild_derived_tables_from_logs().unwrap();

    // Deleted profile stays completely absent with no ghost idempotency replay.
    assert!(reopened.read_events("erased", 0).unwrap().is_empty());
    assert_eq!(reopened.session_rev("erased", "s1").unwrap(), 0);
    assert_eq!(reopened.session_rev("erased", "s2").unwrap(), 0);
    assert!(reopened.load_checkpoint("erased").unwrap().is_none());
    let erased_export = reopened.export_profile("erased").unwrap();
    assert!(erased_export.events.is_empty());
    assert!(erased_export.command_commits.is_empty());
    assert_eq!(erased_export.projection.last_event_seq, 0);
    let old_hash = request_fingerprint("attempt.apply", &json!({"v": 1}));
    assert!(
        reopened
            .lookup_idempotency("erased", old_req_s1, "attempt.apply", &old_hash)
            .unwrap()
            .is_none()
    );
    let fresh = reopened
        .commit_command(build_commit(
            "erased",
            "s1",
            old_req_s1,
            0,
            "attempt.apply",
            json!({"v": 1}),
            vec![start_event("s1")],
            json!({"reborn": true}),
        ))
        .unwrap();
    assert_eq!(fresh.status, CommitStatus::Committed);
    assert_eq!(fresh.session_rev, 1);
    assert_eq!(fresh.event_seqs, vec![1]);

    // Soft-reset profile projection stays cleared across reopen, checkpoint clear, and rebuild.
    reopened.clear_checkpoint("soft-reset").unwrap();
    let reset_proj = reopened.load_projection("soft-reset").unwrap();
    assert_eq!(reset_proj.reset_count, 1);
    assert_eq!(reset_proj.feedback_submitted, 0);
    assert!(reset_proj.sessions.is_empty());
    assert!(reset_proj.lp_evidence.is_empty());
    let reset_export = reopened.export_profile("soft-reset").unwrap();
    assert_eq!(reset_export.events.len(), 2);
    assert_eq!(reset_export.projection, reset_proj);

    // Pre-reset request_id replays idempotently (append-only audit continuity) without
    // resurrecting pre-reset LP evidence.
    let pre_hash = request_fingerprint("attempt.apply", &json!({"v": 1}));
    let pre_replay = reopened
        .lookup_idempotency("soft-reset", reset_pre_req, "attempt.apply", &pre_hash)
        .unwrap()
        .expect("append-only soft reset preserves audit receipt");
    assert_eq!(pre_replay.status, CommitStatus::IdempotentReplay);

    // New post-reset activity does not resurrect pre-reset LP evidence.
    reopened
        .commit_command(build_commit(
            "soft-reset",
            "s2",
            Uuid::new_v4(),
            0,
            "attempt.apply",
            json!({"v": 2}),
            vec![apply_event(
                "s2",
                "lp:after_reset",
                EvidenceKind::UnaidedCorrect,
            )],
            json!({"after": true}),
        ))
        .unwrap();
    let after_proj = reopened.load_projection("soft-reset").unwrap();
    assert!(!after_proj.lp_evidence.contains_key("lp:before_reset"));
    assert_eq!(after_proj.lp_evidence["lp:after_reset"].unaided_correct, 1);
    assert_eq!(
        reopened
            .rebuild_projection_from_scratch("soft-reset")
            .unwrap(),
        after_proj
    );
}

#[test]
fn outside_git_repo_guard_rejects_traversal_current_repo_and_symlinks() {
    // Opening inside the live workspace Git repo/worktree is refused.
    let workspace_db = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("leak.redb");
    assert!(matches!(
        RedbEventStore::open(&workspace_db).err().unwrap(),
        StoreError::PrivateStateInsideGitRepo { .. }
    ));
    assert!(!workspace_db.exists());

    let tmp = outside_tempdir();
    let repo_dir = tmp.path().join("repo");
    let repo_sub = repo_dir.join("nested");
    let outside_dir = tmp.path().join("outside");
    let safe_target = tmp.path().join("safe-target");
    std::fs::create_dir_all(repo_dir.join(".git")).unwrap();
    std::fs::create_dir_all(&repo_sub).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();
    std::fs::create_dir_all(&safe_target).unwrap();

    // Parent traversal through a missing sibling directory must be refused before mkdir.
    let missing_sibling = outside_dir.join("missing");
    let traversal_db = missing_sibling.join("../../repo/traversal.redb");
    assert!(matches!(
        RedbEventStore::open(&traversal_db).err().unwrap(),
        StoreError::PrivateStateInsideGitRepo { .. }
    ));
    assert!(!missing_sibling.exists());
    assert!(!repo_dir.join("traversal.redb").exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // Symlink directory pointing into the repo (direct and nested nonexistent child).
        let link_dir = outside_dir.join("link_dir");
        symlink(&repo_sub, &link_dir).unwrap();
        assert!(matches!(
            RedbEventStore::open(link_dir.join("db.redb"))
                .err()
                .unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));
        assert!(matches!(
            RedbEventStore::open(link_dir.join("deep/db.redb"))
                .err()
                .unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));

        // Dangling symlink directory pointing to a missing subdir inside the repo.
        let dangling_dir = outside_dir.join("dangling_dir");
        symlink(repo_dir.join("future_sub"), &dangling_dir).unwrap();
        assert!(matches!(
            RedbEventStore::open(dangling_dir.join("db.redb"))
                .err()
                .unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));

        // Dangling symlink file pointing inside the repo must not create the target.
        let dangling_file = outside_dir.join("dangling.redb");
        let repo_dangling_target = repo_dir.join("dangling_target.redb");
        symlink(&repo_dangling_target, &dangling_file).unwrap();
        assert!(matches!(
            RedbEventStore::open(&dangling_file).err().unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));
        assert!(!repo_dangling_target.exists());

        // Existing symlink file pointing inside the repo (via relative chained symlinks).
        let repo_existing_target = repo_dir.join("existing_target.redb");
        std::fs::write(&repo_existing_target, b"").unwrap();
        let hop2 = outside_dir.join("hop2.redb");
        let hop1 = outside_dir.join("hop1.redb");
        symlink("../repo/existing_target.redb", &hop2).unwrap();
        symlink("hop2.redb", &hop1).unwrap();
        assert!(matches!(
            RedbEventStore::open(&hop1).err().unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));

        // Symlink inside the repo pointing outside is still rejected lexically.
        let escape_dir = repo_dir.join("escape");
        symlink(&safe_target, &escape_dir).unwrap();
        assert!(matches!(
            RedbEventStore::open(escape_dir.join("db.redb"))
                .err()
                .unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));

        // Symlink loop fails cleanly with an I/O error instead of looping forever.
        let loop_a = outside_dir.join("loop_a");
        let loop_b = outside_dir.join("loop_b");
        symlink(&loop_b, &loop_a).unwrap();
        symlink(&loop_a, &loop_b).unwrap();
        assert!(matches!(
            RedbEventStore::open(&loop_a).err().unwrap(),
            StoreError::Io(_)
        ));

        // Symlink pointing outside any git repo remains allowed.
        let safe_link_dir = outside_dir.join("safe_link");
        symlink(&safe_target, &safe_link_dir).unwrap();
        assert!(RedbEventStore::open(safe_link_dir.join("ok.redb")).is_ok());

        // Dangling .git symlink still marks a directory as a git repo.
        let broken_git_repo = tmp.path().join("broken-git");
        std::fs::create_dir_all(&broken_git_repo).unwrap();
        symlink("/nonexistent/gitdir", broken_git_repo.join(".git")).unwrap();
        assert!(matches!(
            RedbEventStore::open(broken_git_repo.join("db.redb"))
                .err()
                .unwrap(),
            StoreError::PrivateStateInsideGitRepo { .. }
        ));
    }
}

#[test]
fn export_snapshot_and_checkpoint_stay_consistent_under_concurrent_writes() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = outside_tempdir();
    let db_path = tmp.path().join("snapshot.redb");
    let store = Arc::new(
        RedbEventStore::open_with_config(
            &db_path,
            StoreConfig {
                auto_checkpoint_every: 4,
                ..StoreConfig::default()
            },
        )
        .unwrap(),
    );

    let done = Arc::new(AtomicBool::new(false));
    let writer = {
        let s = Arc::clone(&store);
        let d = Arc::clone(&done);
        thread::spawn(move || {
            for rev in 0..25u64 {
                s.commit_command(build_commit(
                    "snap",
                    "s1",
                    Uuid::new_v4(),
                    rev,
                    "attempt.apply",
                    json!({"rev": rev}),
                    vec![apply_event("s1", "lp:sym_a", EvidenceKind::UnaidedCorrect)],
                    json!({"rev": rev + 1}),
                ))
                .unwrap();
            }
            d.store(true, Ordering::Release);
        })
    };

    let checkpointer = {
        let s = Arc::clone(&store);
        let d = Arc::clone(&done);
        thread::spawn(move || {
            let mut prev_seq = 0u64;
            while !d.load(Ordering::Acquire) {
                let cp = s.save_checkpoint("snap").unwrap();
                assert!(cp.checkpoint_event_seq >= prev_seq);
                assert_eq!(cp.projection.last_event_seq, cp.checkpoint_event_seq);
                prev_seq = cp.checkpoint_event_seq;
            }
        })
    };

    while !done.load(Ordering::Acquire) {
        let export = store.export_profile("snap").unwrap();
        let last_seq = export.events.last().map_or(0, |e| e.seq);
        assert_eq!(export.projection.total_events, export.events.len() as u64);
        assert_eq!(export.projection.last_event_seq, last_seq);
        assert_eq!(export.command_commits.len(), export.events.len());
    }

    writer.join().unwrap();
    checkpointer.join().unwrap();
    assert_eq!(store.load_projection("snap").unwrap().total_events, 25);
}
