#![forbid(unsafe_code)]

//! Pure-Rust `redb` multi-tenant isolation, multi-threaded concurrency, and
//! reopen-replay determinism tests for `kg-store`.
//!
//! These tests exercise local `RedbEventStore` durability, isolation, and
//! concurrency invariants under `kg_tempdir` (`/tmp/`). They do not substitute
//! for the PostgreSQL 50k/500 staging load gate (`R10-LOAD`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use kg_store::{
    CommitInput, CommitStatus, EventStore, EvidenceKind, LearnerEventPayload, LpEvidenceRecord,
    ProfileExport, ProfileProjection, RedbEventStore, StoreConfig, StoreError,
    ensure_outside_git_repo, request_fingerprint,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

fn outside_tempdir() -> TempDir {
    let tmp = TempDir::new().expect("create kg_tempdir under temp_dir");
    assert!(
        tmp.path().starts_with(std::env::temp_dir()),
        "tempdir {} must reside under temp_dir {}",
        tmp.path().display(),
        std::env::temp_dir().display()
    );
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

fn tenant_session_events(
    tenant_idx: usize,
    session_id: &str,
    round: u64,
) -> Vec<LearnerEventPayload> {
    let prompt_id = format!("prompt_t{tenant_idx}_r{round}");
    let lp_primary = format!("lp:tenant_{tenant_idx}:primary");
    let lp_secondary = format!("lp:tenant_{tenant_idx}:secondary");
    vec![
        LearnerEventPayload::SessionStarted {
            session_id: session_id.to_owned(),
            content_edition: "symbolic_fixture-v0".to_owned(),
        },
        LearnerEventPayload::PromptAssigned {
            session_id: session_id.to_owned(),
            prompt_id: prompt_id.clone(),
            target_lp_ids: vec![lp_primary.clone(), lp_secondary.clone()],
            is_symbolic_fixture: true,
        },
        LearnerEventPayload::AttemptApplied {
            session_id: session_id.to_owned(),
            prompt_id: prompt_id.clone(),
            slot_id: Some(format!("slot_{tenant_idx}_{round}")),
            accepted: true,
            display_mask: format!("[t{tenant_idx}:r{round}]"),
            evidence: vec![LpEvidenceRecord {
                lp_id: lp_primary,
                kind: EvidenceKind::UnaidedCorrect,
            }],
        },
        LearnerEventPayload::AttemptSubmitted {
            session_id: session_id.to_owned(),
            prompt_id,
            completed: true,
            display_mask: format!("[t{tenant_idx}:r{round}:done]"),
            evidence: vec![LpEvidenceRecord {
                lp_id: lp_secondary,
                kind: if round.is_multiple_of(2) {
                    EvidenceKind::UnaidedCorrect
                } else {
                    EvidenceKind::AssistedOrHint
                },
            }],
        },
    ]
}

fn fold_from_events(profile_id: &str, export: &ProfileExport) -> ProfileProjection {
    let mut proj = ProfileProjection::empty(profile_id);
    for (idx, ev) in export.events.iter().enumerate() {
        assert_eq!(ev.seq, (idx as u64) + 1);
        assert_eq!(ev.profile_id, profile_id);
        proj.apply_event(ev);
    }
    proj
}

struct LatencySummary {
    samples: usize,
    p50_us: u128,
    p95_us: u128,
    p99_us: u128,
    max_us: u128,
}

fn summarize_latencies(durations: &[Duration]) -> LatencySummary {
    assert!(!durations.is_empty(), "latency samples must be non-empty");
    let mut micros: Vec<u128> = durations.iter().map(Duration::as_micros).collect();
    micros.sort_unstable();
    let n = micros.len();
    let idx = |pct: usize| -> usize { ((n - 1) * pct) / 100 };
    LatencySummary {
        samples: n,
        p50_us: micros[idx(50)],
        p95_us: micros[idx(95)],
        p99_us: micros[idx(99)],
        max_us: micros[n - 1],
    }
}

#[test]
fn multi_tenant_isolation_1000_learners() {
    const TENANT_COUNT: usize = 1_000;
    const EVENTS_PER_TURN: usize = 4;

    let tmp = outside_tempdir();
    let db_path = tmp.path().join("multi_tenant_1000.redb");

    // Reuse one shared UUID across all 1,000 tenants on their initial turn to prove
    // idempotency keys are strictly tenant-scoped even under prefix-similar profile IDs
    // ("learner-1", "learner-10", "learner-100", "learner-1000").
    let shared_turn0_req = Uuid::new_v4();
    let mut expected_events_per_tenant = vec![0usize; TENANT_COUNT];
    let mut expected_revs_per_tenant = vec![0u64; TENANT_COUNT];

    {
        let store = RedbEventStore::open_with_config(
            &db_path,
            StoreConfig {
                auto_checkpoint_every: 4,
                ..StoreConfig::default()
            },
        )
        .unwrap();

        for idx in 0..TENANT_COUNT {
            let profile_id = format!("learner-{}", idx + 1);
            let session_id = format!("sess-{}", idx + 1);
            let turn0 = store
                .commit_command(build_commit(
                    &profile_id,
                    &session_id,
                    shared_turn0_req,
                    0,
                    "attempt.submit",
                    json!({"tenant": idx + 1, "turn": 0}),
                    tenant_session_events(idx + 1, &session_id, 0),
                    json!({"owner": profile_id, "turn": 0}),
                ))
                .unwrap();
            assert_eq!(turn0.status, CommitStatus::Committed);
            assert_eq!(turn0.session_rev, 1);
            assert_eq!(turn0.event_seqs, vec![1, 2, 3, 4]);
            expected_events_per_tenant[idx] = EVENTS_PER_TURN;
            expected_revs_per_tenant[idx] = 1;

            // Give every tenth tenant a second multi-event turn across checkpoint boundaries.
            if (idx + 1) % 10 == 0 {
                let turn1 = store
                    .commit_command(build_commit(
                        &profile_id,
                        &session_id,
                        Uuid::new_v4(),
                        1,
                        "attempt.submit",
                        json!({"tenant": idx + 1, "turn": 1}),
                        tenant_session_events(idx + 1, &session_id, 1),
                        json!({"owner": profile_id, "turn": 1}),
                    ))
                    .unwrap();
                assert_eq!(turn1.status, CommitStatus::Committed);
                assert_eq!(turn1.session_rev, 2);
                assert_eq!(turn1.event_seqs, vec![5, 6, 7, 8]);
                expected_events_per_tenant[idx] += EVENTS_PER_TURN;
                expected_revs_per_tenant[idx] = 2;
            }
        }
    }

    // Reopen from disk and verify zero cross-tenant leakage across all 1,000 learners.
    let reopened = RedbEventStore::open(&db_path).unwrap();
    let mut total_verified_events = 0usize;

    for idx in 0..TENANT_COUNT {
        let tenant_num = idx + 1;
        let profile_id = format!("learner-{tenant_num}");
        let session_id = format!("sess-{tenant_num}");
        let expected_count = expected_events_per_tenant[idx];
        let expected_rev = expected_revs_per_tenant[idx];

        let events = reopened.read_events(&profile_id, 0).unwrap();
        assert_eq!(
            events.len(),
            expected_count,
            "event count mismatch for {profile_id}"
        );
        let expected_prompt_prefix = format!("prompt_t{tenant_num}_r");
        let expected_lp_prefix = format!("lp:tenant_{tenant_num}:");
        for (offset, ev) in events.iter().enumerate() {
            assert_eq!(ev.seq, (offset as u64) + 1);
            assert_eq!(ev.profile_id, profile_id);
            assert_eq!(ev.session_id, session_id);
            match &ev.payload {
                LearnerEventPayload::SessionStarted {
                    session_id: sid, ..
                } => assert_eq!(sid, &session_id),
                LearnerEventPayload::PromptAssigned {
                    session_id: sid,
                    prompt_id,
                    target_lp_ids,
                    ..
                } => {
                    assert_eq!(sid, &session_id);
                    assert!(prompt_id.starts_with(&expected_prompt_prefix));
                    assert!(
                        target_lp_ids
                            .iter()
                            .all(|lp| lp.starts_with(&expected_lp_prefix))
                    );
                }
                LearnerEventPayload::AttemptApplied {
                    session_id: sid,
                    prompt_id,
                    evidence,
                    ..
                }
                | LearnerEventPayload::AttemptSubmitted {
                    session_id: sid,
                    prompt_id,
                    evidence,
                    ..
                } => {
                    assert_eq!(sid, &session_id);
                    assert!(prompt_id.starts_with(&expected_prompt_prefix));
                    assert!(
                        evidence
                            .iter()
                            .all(|rec| rec.lp_id.starts_with(&expected_lp_prefix))
                    );
                }
                other => panic!("unexpected event payload for {profile_id}: {other:?}"),
            }
        }
        total_verified_events += events.len();

        let proj = reopened.load_projection(&profile_id).unwrap();
        let rebuilt = reopened
            .rebuild_projection_from_scratch(&profile_id)
            .unwrap();
        assert_eq!(
            proj, rebuilt,
            "checkpoint vs scratch mismatch for {profile_id}"
        );
        assert_eq!(proj.profile_id, profile_id);
        assert_eq!(proj.total_events, expected_count as u64);
        assert_eq!(proj.last_event_seq, expected_count as u64);
        assert_eq!(proj.sessions.len(), 1);
        assert!(proj.sessions.contains_key(&session_id));
        assert_eq!(proj.sessions[&session_id].session_rev, expected_rev);
        assert_eq!(proj.sessions[&session_id].prompts_completed, expected_rev);
        assert_eq!(
            reopened.session_rev(&profile_id, &session_id).unwrap(),
            expected_rev
        );

        let expected_primary = format!("lp:tenant_{tenant_num}:primary");
        let expected_secondary = format!("lp:tenant_{tenant_num}:secondary");
        let lp_keys: BTreeSet<&str> = proj.lp_evidence.keys().map(String::as_str).collect();
        let expected_keys: BTreeSet<&str> =
            [expected_primary.as_str(), expected_secondary.as_str()]
                .into_iter()
                .collect();
        assert_eq!(
            lp_keys, expected_keys,
            "cross-tenant LP leakage detected for {profile_id}"
        );
        assert_eq!(
            proj.lp_evidence[&expected_primary].unaided_correct,
            expected_rev
        );
    }

    assert_eq!(
        total_verified_events,
        TENANT_COUNT * EVENTS_PER_TURN + (TENANT_COUNT / 10) * EVENTS_PER_TURN
    );

    // Verify prefix-neighbor exports and shared-UUID idempotency lookups remain isolated,
    // and deleting "learner-10" leaves "learner-1", "learner-100", and "learner-1000" intact.
    for neighbor in [1usize, 10, 100, 101, 1000] {
        let profile_id = format!("learner-{neighbor}");
        let hash = request_fingerprint("attempt.submit", &json!({"tenant": neighbor, "turn": 0}));
        let replay = reopened
            .lookup_idempotency(&profile_id, shared_turn0_req, "attempt.submit", &hash)
            .unwrap()
            .expect("tenant-scoped idempotency record");
        assert_eq!(replay.status, CommitStatus::IdempotentReplay);
        assert_eq!(replay.response_json["owner"], profile_id);
    }

    let neighbor_before: BTreeMap<usize, ProfileExport> = [1usize, 100, 101, 1000]
        .into_iter()
        .map(|n| {
            let pid = format!("learner-{n}");
            (n, reopened.export_profile(&pid).unwrap())
        })
        .collect();

    assert!(reopened.delete_profile("learner-10").unwrap() > 0);
    assert!(reopened.read_events("learner-10", 0).unwrap().is_empty());
    assert_eq!(reopened.session_rev("learner-10", "sess-10").unwrap(), 0);

    for (n, before) in neighbor_before {
        let pid = format!("learner-{n}");
        assert_eq!(reopened.export_profile(&pid).unwrap(), before);
    }
}

#[test]
fn concurrent_readers_and_idempotent_writers() {
    const DISJOINT_WRITERS: usize = 8;
    const DISJOINT_TURNS: u64 = 10;
    const HOT_GROUPS: usize = 2;
    const CONTENDERS_PER_GROUP: usize = 4;
    const HOT_ROUNDS: u64 = 6;
    const READER_THREADS: usize = 4;

    let tmp = outside_tempdir();
    let db_path = tmp.path().join("concurrent_pool.redb");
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

    let writers_done = Arc::new(AtomicBool::new(false));
    let reader_passes = Arc::new(AtomicUsize::new(0));
    let start_gate = Arc::new(Barrier::new(
        DISJOINT_WRITERS + HOT_GROUPS * CONTENDERS_PER_GROUP + READER_THREADS,
    ));

    // Pre-generate shared request IDs for hot-tenant idempotent retry and mismatch rounds.
    let hot_shared_reqs: Vec<Vec<Uuid>> = (0..HOT_GROUPS)
        .map(|_| (0..HOT_ROUNDS).map(|_| Uuid::new_v4()).collect())
        .collect();
    let hot_barriers: Vec<Arc<Barrier>> = (0..HOT_GROUPS)
        .map(|_| Arc::new(Barrier::new(CONTENDERS_PER_GROUP)))
        .collect();

    let mut handles = Vec::new();

    // Disjoint writers: each owns a dedicated learner, appends fresh turns, retries both
    // current and stale-rev request_ids, and verifies payload-mismatch rejection.
    for worker_idx in 0..DISJOINT_WRITERS {
        let store = Arc::clone(&store);
        let gate = Arc::clone(&start_gate);
        handles.push(thread::spawn(move || {
            let profile_id = format!("disjoint-{worker_idx}");
            let session_id = "s1";
            let mut committed_reqs: Vec<(Uuid, u64, Value)> = Vec::new();
            gate.wait();

            for rev in 0..DISJOINT_TURNS {
                let req_id = Uuid::new_v4();
                let params = json!({"worker": worker_idx, "rev": rev, "kind": "fresh"});
                let expected_resp = json!({"worker": worker_idx, "session_rev": rev + 1});
                let events = vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: session_id.to_owned(),
                        prompt_id: format!("p_{worker_idx}_{rev}"),
                        target_lp_ids: vec![format!("lp:disjoint:{worker_idx}")],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptApplied {
                        session_id: session_id.to_owned(),
                        prompt_id: format!("p_{worker_idx}_{rev}"),
                        slot_id: Some("slot_0".to_owned()),
                        accepted: true,
                        display_mask: format!("[w{worker_idx}:{rev}]"),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: format!("lp:disjoint:{worker_idx}"),
                            kind: EvidenceKind::UnaidedCorrect,
                        }],
                    },
                ];

                let first = store
                    .commit_command(build_commit(
                        &profile_id,
                        session_id,
                        req_id,
                        rev,
                        "attempt.apply",
                        params.clone(),
                        events.clone(),
                        expected_resp.clone(),
                    ))
                    .unwrap();
                assert_eq!(first.status, CommitStatus::Committed);
                assert_eq!(first.session_rev, rev + 1);
                assert_eq!(first.event_seqs, vec![rev * 2 + 1, rev * 2 + 2]);

                // Deliberate immediate duplicate retry with reordered JSON keys.
                let reordered = json!({"kind": "fresh", "rev": rev, "worker": worker_idx});
                let retry = store
                    .commit_command(build_commit(
                        &profile_id,
                        session_id,
                        req_id,
                        rev,
                        "attempt.apply",
                        reordered,
                        events,
                        json!({"must_be_ignored": true}),
                    ))
                    .unwrap();
                assert_eq!(retry.status, CommitStatus::IdempotentReplay);
                assert_eq!(retry.session_rev, first.session_rev);
                assert_eq!(retry.event_seqs, first.event_seqs);
                assert_eq!(retry.response_json, expected_resp);

                committed_reqs.push((req_id, rev, params));

                // Replay the earliest turn again after session_rev has advanced.
                let (old_req, old_rev, old_params) = &committed_reqs[0];
                let old_retry = store
                    .commit_command(build_commit(
                        &profile_id,
                        session_id,
                        *old_req,
                        *old_rev,
                        "attempt.apply",
                        old_params.clone(),
                        vec![LearnerEventPayload::HintIssued {
                            session_id: session_id.to_owned(),
                            prompt_id: "ignored".to_owned(),
                            hint_level: 1,
                        }],
                        json!({"ignored": true}),
                    ))
                    .unwrap();
                assert_eq!(old_retry.status, CommitStatus::IdempotentReplay);
                assert_eq!(old_retry.session_rev, 1);
                assert_eq!(old_retry.event_seqs, vec![1, 2]);
            }

            // Reusing a committed request_id with a different payload must fail cleanly.
            let (first_req, _, _) = committed_reqs[0];
            let mismatch = store
                .commit_command(build_commit(
                    &profile_id,
                    session_id,
                    first_req,
                    0,
                    "attempt.apply",
                    json!({"worker": worker_idx, "rev": 0, "kind": "tampered"}),
                    vec![LearnerEventPayload::HintIssued {
                        session_id: session_id.to_owned(),
                        prompt_id: "p_tampered".to_owned(),
                        hint_level: 1,
                    }],
                    json!({}),
                ))
                .unwrap_err();
            assert!(matches!(
                mismatch,
                StoreError::IdempotencyPayloadMismatch { request_id } if request_id == first_req
            ));

            committed_reqs
        }));
    }

    // Overlapping hot-tenant contenders: synchronize at barriers to hammer both
    // identical-request_id retries and competing distinct-request_id session_rev races.
    let hot_outcomes = Arc::new(std::sync::Mutex::new(vec![
        vec![
            (0usize, 0usize, 0usize);
            HOT_ROUNDS as usize
        ];
        HOT_GROUPS
    ]));
    let mut hot_handles = Vec::new();
    for group_idx in 0..HOT_GROUPS {
        for contender_idx in 0..CONTENDERS_PER_GROUP {
            let store = Arc::clone(&store);
            let gate = Arc::clone(&start_gate);
            let barrier = Arc::clone(&hot_barriers[group_idx]);
            let shared_reqs = hot_shared_reqs[group_idx].clone();
            let outcomes = Arc::clone(&hot_outcomes);
            hot_handles.push(thread::spawn(move || {
                let profile_id = format!("hot-{group_idx}");
                let session_id = "s1";
                gate.wait();

                for round in 0..HOT_ROUNDS {
                    barrier.wait();
                    let result = if round % 3 == 0 {
                        // All contenders race with the exact same request_id + payload.
                        store.commit_command(build_commit(
                            &profile_id,
                            session_id,
                            shared_reqs[round as usize],
                            round,
                            "attempt.apply",
                            json!({"group": group_idx, "round": round}),
                            vec![LearnerEventPayload::AttemptApplied {
                                session_id: session_id.to_owned(),
                                prompt_id: format!("hot_{group_idx}_{round}"),
                                slot_id: Some(format!("slot_{round}")),
                                accepted: true,
                                display_mask: format!("[hot{group_idx}:{round}]"),
                                evidence: vec![LpEvidenceRecord {
                                    lp_id: format!("lp:hot:{group_idx}"),
                                    kind: EvidenceKind::UnaidedCorrect,
                                }],
                            }],
                            json!({"group": group_idx, "round": round, "rev": round + 1}),
                        ))
                    } else if round % 3 == 1 {
                        // All contenders race with distinct request_ids at the same expected_session_rev.
                        store.commit_command(build_commit(
                            &profile_id,
                            session_id,
                            Uuid::new_v4(),
                            round,
                            "attempt.apply",
                            json!({"group": group_idx, "round": round, "contender": contender_idx}),
                            vec![LearnerEventPayload::AttemptApplied {
                                session_id: session_id.to_owned(),
                                prompt_id: format!("hot_{group_idx}_{round}"),
                                slot_id: Some(format!("slot_{round}")),
                                accepted: true,
                                display_mask: format!("[hot{group_idx}:{round}]"),
                                evidence: vec![LpEvidenceRecord {
                                    lp_id: format!("lp:hot:{group_idx}"),
                                    kind: EvidenceKind::UnaidedCorrect,
                                }],
                            }],
                            json!({"group": group_idx, "round": round, "winner": contender_idx}),
                        ))
                    } else {
                        // All contenders race with the same request_id but conflicting payloads.
                        store.commit_command(build_commit(
                            &profile_id,
                            session_id,
                            shared_reqs[round as usize],
                            round,
                            "attempt.apply",
                            json!({"group": group_idx, "round": round, "contender": contender_idx}),
                            vec![LearnerEventPayload::AttemptApplied {
                                session_id: session_id.to_owned(),
                                prompt_id: format!("hot_{group_idx}_{round}"),
                                slot_id: Some(format!("slot_{round}")),
                                accepted: true,
                                display_mask: format!("[hot{group_idx}:{round}]"),
                                evidence: vec![LpEvidenceRecord {
                                    lp_id: format!("lp:hot:{group_idx}"),
                                    kind: EvidenceKind::UnaidedCorrect,
                                }],
                            }],
                            json!({"group": group_idx, "round": round, "winner": contender_idx}),
                        ))
                    };

                    let mut guard = outcomes.lock().unwrap();
                    let slot = &mut guard[group_idx][round as usize];
                    match result {
                        Ok(out) if out.status == CommitStatus::Committed => {
                            assert_eq!(out.session_rev, round + 1);
                            assert_eq!(out.event_seqs, vec![round + 1]);
                            slot.0 += 1;
                        }
                        Ok(out) if out.status == CommitStatus::IdempotentReplay => {
                            assert_eq!(round % 3, 0);
                            assert_eq!(out.session_rev, round + 1);
                            assert_eq!(out.event_seqs, vec![round + 1]);
                            slot.1 += 1;
                        }
                        Err(StoreError::SessionRevConflict { expected, actual }) => {
                            assert_eq!(round % 3, 1);
                            assert_eq!(expected, round);
                            assert_eq!(actual, round + 1);
                            slot.2 += 1;
                        }
                        Err(StoreError::IdempotencyPayloadMismatch { request_id }) => {
                            assert_eq!(round % 3, 2);
                            assert_eq!(request_id, shared_reqs[round as usize]);
                            slot.2 += 1;
                        }
                        other => panic!("unexpected hot-group race outcome: {other:?}"),
                    }
                    drop(guard);
                    barrier.wait();
                }
            }));
        }
    }

    // Concurrent readers inspect disjoint and overlapping tenants throughout active writes.
    let mut reader_handles = Vec::new();
    for reader_idx in 0..READER_THREADS {
        let store = Arc::clone(&store);
        let done = Arc::clone(&writers_done);
        let passes = Arc::clone(&reader_passes);
        let gate = Arc::clone(&start_gate);
        reader_handles.push(thread::spawn(move || {
            let watched: Vec<String> = (0..DISJOINT_WRITERS)
                .map(|i| format!("disjoint-{i}"))
                .chain((0..HOT_GROUPS).map(|g| format!("hot-{g}")))
                .collect();
            gate.wait();

            let mut local_passes = 0usize;
            while !done.load(Ordering::Acquire) || local_passes < 2 {
                let target = &watched[(reader_idx + local_passes) % watched.len()];
                let export = store.export_profile(target).unwrap();
                let folded = fold_from_events(target, &export);
                assert_eq!(export.projection, folded);

                // Every persisted command receipt must have a unique request_id.
                let unique_reqs: BTreeSet<Uuid> = export
                    .command_commits
                    .iter()
                    .map(|c| c.request_id)
                    .collect();
                assert_eq!(unique_reqs.len(), export.command_commits.len());

                let raw_events = store.read_events(target, 0).unwrap();
                assert!(raw_events.len() >= export.events.len());
                for (i, ev) in raw_events.iter().enumerate() {
                    assert_eq!(ev.seq, (i as u64) + 1);
                    assert_eq!(ev.profile_id, *target);
                }

                let proj = store.load_projection(target).unwrap();
                assert!(proj.last_event_seq >= raw_events.len() as u64);
                let rev = store.session_rev(target, "s1").unwrap();
                assert!(rev >= export.command_commits.len() as u64);

                local_passes += 1;
                passes.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    let mut disjoint_reqs_by_worker = Vec::with_capacity(DISJOINT_WRITERS);
    for h in handles {
        disjoint_reqs_by_worker.push(h.join().expect("disjoint writer must not panic"));
    }
    for h in hot_handles {
        h.join().expect("hot writer must not panic");
    }
    writers_done.store(true, Ordering::Release);
    for h in reader_handles {
        h.join().expect("reader thread must not panic");
    }
    assert!(reader_passes.load(Ordering::Relaxed) >= READER_THREADS * 2);

    // Validate exact contention counts for every hot group and round.
    {
        let guard = hot_outcomes.lock().unwrap();
        for (group_idx, rounds) in guard.iter().enumerate() {
            for (round, &(committed, replayed, rejected)) in rounds.iter().enumerate() {
                assert_eq!(
                    committed, 1,
                    "group {group_idx} round {round} must commit once"
                );
                if round % 3 == 0 {
                    assert_eq!((replayed, rejected), (CONTENDERS_PER_GROUP - 1, 0));
                } else {
                    assert_eq!((replayed, rejected), (0, CONTENDERS_PER_GROUP - 1));
                }
            }
        }
    }

    // Snapshot every tenant before closing the DB, then verify exact reopen parity.
    let all_profiles: Vec<String> = (0..DISJOINT_WRITERS)
        .map(|i| format!("disjoint-{i}"))
        .chain((0..HOT_GROUPS).map(|g| format!("hot-{g}")))
        .collect();
    let before_exports: BTreeMap<String, ProfileExport> = all_profiles
        .iter()
        .map(|p| (p.clone(), store.export_profile(p).unwrap()))
        .collect();
    drop(store);

    let reopened = RedbEventStore::open(&db_path).unwrap();
    assert_eq!(disjoint_reqs_by_worker.len(), DISJOINT_WRITERS);
    for (worker_idx, worker_reqs) in disjoint_reqs_by_worker.iter().enumerate() {
        let profile_id = format!("disjoint-{worker_idx}");
        let events = reopened.read_events(&profile_id, 0).unwrap();
        assert_eq!(events.len(), (DISJOINT_TURNS * 2) as usize);
        assert_eq!(
            reopened.session_rev(&profile_id, "s1").unwrap(),
            DISJOINT_TURNS
        );

        let export_after = reopened.export_profile(&profile_id).unwrap();
        assert_eq!(export_after, before_exports[&profile_id]);
        assert_eq!(export_after.command_commits.len(), DISJOINT_TURNS as usize);
        assert_eq!(
            reopened.load_projection(&profile_id).unwrap(),
            reopened
                .rebuild_projection_from_scratch(&profile_id)
                .unwrap()
        );

        // Retrying a pre-reopen request_id replays cleanly without creating duplicates.
        let (req_id, rev, params) = &worker_reqs[0];
        let replay = reopened
            .commit_command(build_commit(
                &profile_id,
                "s1",
                *req_id,
                *rev,
                "attempt.apply",
                params.clone(),
                vec![LearnerEventPayload::HintIssued {
                    session_id: "s1".to_owned(),
                    prompt_id: "ignored".to_owned(),
                    hint_level: 1,
                }],
                json!({"ignored": true}),
            ))
            .unwrap();
        assert_eq!(replay.status, CommitStatus::IdempotentReplay);
        assert_eq!(
            reopened.read_events(&profile_id, 0).unwrap().len(),
            (DISJOINT_TURNS * 2) as usize
        );
    }

    for group_idx in 0..HOT_GROUPS {
        let profile_id = format!("hot-{group_idx}");
        let events = reopened.read_events(&profile_id, 0).unwrap();
        assert_eq!(events.len(), HOT_ROUNDS as usize);
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.seq, (i as u64) + 1);
            assert_eq!(ev.profile_id, profile_id);
        }
        assert_eq!(reopened.session_rev(&profile_id, "s1").unwrap(), HOT_ROUNDS);

        let export_after = reopened.export_profile(&profile_id).unwrap();
        assert_eq!(export_after, before_exports[&profile_id]);
        assert_eq!(export_after.command_commits.len(), HOT_ROUNDS as usize);
        assert_eq!(
            reopened.load_projection(&profile_id).unwrap(),
            reopened
                .rebuild_projection_from_scratch(&profile_id)
                .unwrap()
        );
    }

    // Derived-table wipe & rebuild must preserve exact parity across all tenants.
    reopened.rebuild_derived_tables_from_logs().unwrap();
    for profile_id in &all_profiles {
        assert_eq!(
            reopened.export_profile(profile_id).unwrap(),
            before_exports[profile_id]
        );
    }
}

#[test]
fn crash_reopen_replay_determinism_under_scale() {
    const LEARNER_COUNT: usize = 40;
    const WAVES: u64 = 5;

    let tmp = outside_tempdir();
    let db_path = tmp.path().join("reopen_waves.redb");

    let mut write_latencies = Vec::new();
    let mut replay_latencies = Vec::new();
    let mut read_proj_latencies = Vec::new();
    let mut read_events_latencies = Vec::new();

    let mut first_wave_receipts: Vec<(String, Uuid, Value, Value)> = Vec::new();
    let mut expected_snapshots: BTreeMap<String, (Vec<u8>, ProfileProjection)> = BTreeMap::new();

    for wave in 0..WAVES {
        {
            let store = RedbEventStore::open_with_config(
                &db_path,
                StoreConfig {
                    auto_checkpoint_every: 6,
                    ..StoreConfig::default()
                },
            )
            .unwrap();

            // Verify every prior wave's persisted state matches byte-for-byte immediately on reopen.
            for (profile_id, (before_bytes, before_proj)) in &expected_snapshots {
                let t_proj = Instant::now();
                let proj = store.load_projection(profile_id).unwrap();
                read_proj_latencies.push(t_proj.elapsed());
                assert_eq!(&proj, before_proj);

                let rebuilt = store.rebuild_projection_from_scratch(profile_id).unwrap();
                assert_eq!(&rebuilt, before_proj);

                let t_ev = Instant::now();
                let events = store.read_events(profile_id, 0).unwrap();
                read_events_latencies.push(t_ev.elapsed());
                assert_eq!(events.len() as u64, before_proj.total_events);

                let export = store.export_profile(profile_id).unwrap();
                let after_bytes = serde_json::to_vec(&export).unwrap();
                assert_eq!(
                    &after_bytes, before_bytes,
                    "byte-for-byte export drift for {profile_id} before wave {wave}"
                );
            }

            // Execute a fresh write wave across all learners.
            for idx in 0..LEARNER_COUNT {
                let profile_id = format!("wave-learner-{idx:03}");
                let session_id = "s1";
                let req_id = Uuid::new_v4();
                let params = json!({"learner": idx, "wave": wave});
                let response = json!({"learner": idx, "wave": wave, "session_rev": wave + 1});

                let events = if wave == 2 && idx % 8 == 0 {
                    vec![LearnerEventPayload::ProfileReset {
                        reason: format!("wave_{wave}_reset"),
                    }]
                } else {
                    tenant_session_events(idx + 1, session_id, wave)
                };

                let t_write = Instant::now();
                let outcome = store
                    .commit_command(build_commit(
                        &profile_id,
                        session_id,
                        req_id,
                        wave,
                        if wave == 2 && idx % 8 == 0 {
                            "profile.reset"
                        } else {
                            "attempt.submit"
                        },
                        params.clone(),
                        events,
                        response.clone(),
                    ))
                    .unwrap();
                write_latencies.push(t_write.elapsed());
                assert_eq!(outcome.status, CommitStatus::Committed);
                assert_eq!(outcome.session_rev, wave + 1);

                if wave == 0 {
                    first_wave_receipts.push((profile_id.clone(), req_id, params, response));
                }

                // Exercise manual checkpoint persistence on a subset every other wave.
                if wave % 2 == 1 && idx % 5 == 0 {
                    let cp = store.save_checkpoint(&profile_id).unwrap();
                    assert_eq!(cp.checkpoint_event_seq, cp.projection.last_event_seq);
                }

                // Clear checkpoints on a subset mid-run to force delta/full replay after reopen.
                if wave == 3 && idx % 4 == 0 {
                    store.clear_checkpoint(&profile_id).unwrap();
                }

                let export = store.export_profile(&profile_id).unwrap();
                let bytes = serde_json::to_vec(&export).unwrap();
                expected_snapshots.insert(profile_id, (bytes, export.projection));
            }
        }
    }

    // Final reopen verification: byte-for-byte parity, idempotent replay of initial-wave
    // receipts across all close/reopen boundaries, and full derived-table reconstruction.
    let reopened = RedbEventStore::open(&db_path).unwrap();
    for (profile_id, (before_bytes, before_proj)) in &expected_snapshots {
        let t_proj = Instant::now();
        let proj = reopened.load_projection(profile_id).unwrap();
        read_proj_latencies.push(t_proj.elapsed());
        assert_eq!(&proj, before_proj);
        assert_eq!(
            &reopened
                .rebuild_projection_from_scratch(profile_id)
                .unwrap(),
            before_proj
        );

        let t_ev = Instant::now();
        let events = reopened.read_events(profile_id, 0).unwrap();
        read_events_latencies.push(t_ev.elapsed());
        assert_eq!(events.len() as u64, before_proj.total_events);
        assert_eq!(
            serde_json::to_vec(&reopened.export_profile(profile_id).unwrap()).unwrap(),
            *before_bytes
        );
    }

    for (profile_id, req_id, params, expected_resp) in &first_wave_receipts {
        let t_replay = Instant::now();
        let replay = reopened
            .commit_command(build_commit(
                profile_id,
                "s1",
                *req_id,
                0,
                "attempt.submit",
                params.clone(),
                vec![LearnerEventPayload::HintIssued {
                    session_id: "s1".to_owned(),
                    prompt_id: "ignored".to_owned(),
                    hint_level: 1,
                }],
                json!({"ignored": true}),
            ))
            .unwrap();
        replay_latencies.push(t_replay.elapsed());
        assert_eq!(replay.status, CommitStatus::IdempotentReplay);
        assert_eq!(replay.session_rev, 1);
        assert_eq!(&replay.response_json, expected_resp);
    }

    reopened.rebuild_derived_tables_from_logs().unwrap();
    drop(reopened);

    let post_rebuild = RedbEventStore::open(&db_path).unwrap();
    for (profile_id, (before_bytes, before_proj)) in &expected_snapshots {
        assert_eq!(
            serde_json::to_vec(&post_rebuild.export_profile(profile_id).unwrap()).unwrap(),
            *before_bytes
        );
        assert_eq!(
            &post_rebuild.load_projection(profile_id).unwrap(),
            before_proj
        );
        assert_eq!(post_rebuild.session_rev(profile_id, "s1").unwrap(), WAVES);
    }

    let write_stats = summarize_latencies(&write_latencies);
    let replay_stats = summarize_latencies(&replay_latencies);
    let proj_stats = summarize_latencies(&read_proj_latencies);
    let events_stats = summarize_latencies(&read_events_latencies);

    assert_eq!(write_stats.samples, LEARNER_COUNT * (WAVES as usize));
    assert_eq!(replay_stats.samples, LEARNER_COUNT);
    assert_eq!(proj_stats.samples, LEARNER_COUNT * (WAVES as usize));
    assert_eq!(events_stats.samples, LEARNER_COUNT * (WAVES as usize));

    eprintln!(
        "redb_scale_metrics write_commit(n={}, p50={}us, p95={}us, p99={}us, max={}us) \
         idempotent_replay(n={}, p50={}us, p95={}us, p99={}us, max={}us) \
         load_projection(n={}, p50={}us, p95={}us, p99={}us, max={}us) \
         read_events(n={}, p50={}us, p95={}us, p99={}us, max={}us)",
        write_stats.samples,
        write_stats.p50_us,
        write_stats.p95_us,
        write_stats.p99_us,
        write_stats.max_us,
        replay_stats.samples,
        replay_stats.p50_us,
        replay_stats.p95_us,
        replay_stats.p99_us,
        replay_stats.max_us,
        proj_stats.samples,
        proj_stats.p50_us,
        proj_stats.p95_us,
        proj_stats.p99_us,
        proj_stats.max_us,
        events_stats.samples,
        events_stats.p50_us,
        events_stats.p95_us,
        events_stats.p99_us,
        events_stats.max_us,
    );
}
