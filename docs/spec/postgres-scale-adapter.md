# Kotogram PostgreSQL Scale Adapter Specification

> **Status:** Architecture & contract specification (unimplemented — local single-user mode uses
> pure-Rust `crates/kg-store` on `redb`). Drop-in target implementing the `kg_store::EventStore`
> trait for web-scale multi-tenant deployment.

## 1. Scale Target, Workload Profile & SLO Budget

| Parameter | Target | Notes |
| :--- | :--- | :--- |
| Registered learner profiles | **50,000** | Multi-tenant isolated (`profile_id` server-owned) |
| Concurrent active learners | **500** | Simultaneous active study sessions |
| Interactive steady-state RPS | **~50–150 RPS** | ~1 RPC every 3–10s per active learner (`attempt.apply`, `attempt.submit`, `session.next`) |
| Peak burst throughput | **500 TPS** | Synchronized submit burst (1 mutating tx/sec per concurrent learner) |
| Latency SLO (Scorecard Row 10) | **`p95 < 150 ms [prov]`** | Read/submit end-to-end; **`p99 < 400 ms [prov]`** |
| Event volume (steady-state 1 yr) | **~500M rows (~150–250 GB)** | Assumes ~10k events/profile average incl. JSONB payloads & indexes |
| Data integrity invariant | **0 double-grades, 0 lost commits, 0 cross-tenant leaks** | Enforced by DB unique constraints + RLS + optimistic concurrency |

### Latency Budget Breakdown (`p95 < 150 ms`)
- Edge TLS + auth token verification: `≤ 15 ms`
- Stateless `kg serve` Rust replica (JSON-RPC parse, zero-trust validation, lattice/SRS reducer CPU): `≤ 10 ms`
- PgBouncer transaction-pool checkout + Postgres primary commit (checkpoint load + bounded delta + single-tx append): `≤ 60 ms`
- Serialization + network egress: `≤ 15 ms`
- Safety headroom: `~50 ms`

---

## 2. Deployment Architecture

```mermaid
flowchart LR
  Clients["Web Component / CLI / Clients"] --> LB["L7 Load Balancer + Auth Gateway"]
  LB --> R1["Stateless `kg serve` Replica 1<br/>(local immutable corpus snapshot)"]
  LB --> R2["Stateless `kg serve` Replica N<br/>(local immutable corpus snapshot)"]
  R1 --> PGB["PgBouncer (transaction pooling)"]
  R2 --> PGB
  PGB --> PGW["PostgreSQL 16+ Primary<br/>(RLS + Hash-Partitioned Event Log)"]
  PGW --> PGR["PostgreSQL Streaming Replica<br/>(analytics / heavy exports)"]
  PGW -->|"SKIP LOCKED outbox"| GEN["Async Corpus Generation Worker<br/>(zero learner PII)"]
  GEN --> PUB["Single Corpus Publisher<br/>(promotes immutable snapshots)"]
  PUB -.->|"atomic versioned rollout"| R1 & R2
```

### Architectural Invariants
1. **Stateless `kg serve` replicas:** No sticky sessions required. Every replica mounts the same
   immutable, read-only versioned corpus snapshot (e.g., local NVMe / read-only volume) pinned by
   `content_edition` digest. Zero runtime Git writes.
2. **Connection pooling (`PgBouncer` in `transaction` mode):** 500 concurrent HTTP clients must
   never open 500+ direct Postgres backends. Pool `kg serve` replicas through PgBouncer to
   `~64–128` Postgres server connections. Use transaction-local `SET LOCAL` (never session-level
   `SET` or prepared-statement state that leaks across pooled clients).
3. **Exact `kg_store::EventStore` parity:** `PostgresEventStore` implements the exact same
   semantics as `RedbEventStore`:
   - `request_id` idempotency checked **before** `session_rev` conflict.
   - Reusing `request_id` with a different `(method, request_hash)` fails with
     `IDEMPOTENCY_PAYLOAD_MISMATCH`.
   - `session_rev` mismatch for a new `request_id` fails with `SESSION_REV_CONFLICT`.
   - Projections are deterministically reconstructible from `learner_events` alone.

---

## 3. PostgreSQL Schema (DDL)

### 3.1 Profiles & Per-Profile Encryption Key Registry

```sql
CREATE TABLE profiles (
    profile_id        TEXT PRIMARY KEY,
    status            TEXT NOT NULL CHECK (status IN ('active', 'deleting', 'deleted')),
    kms_key_ref       TEXT NOT NULL,          -- per-profile envelope DEK ref for crypto-shredding
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at        TIMESTAMPTZ
);
```

### 3.2 Append-Only Learner Event Log (Hash-Partitioned)

Naive unpartitioned `SELECT * FROM learner_events WHERE profile_id = $1` degrades at 500M rows.
Partition by `HASH (profile_id)` into `64` partitions so each partition stays compact (`~8M` rows,
hot index resident in shared buffers) and single-profile range scans stay single-partition:

```sql
CREATE TABLE learner_events (
    profile_id           TEXT        NOT NULL,
    event_seq            BIGINT      NOT NULL,
    session_id           TEXT        NOT NULL,
    session_rev          BIGINT      NOT NULL,
    request_id           UUID        NOT NULL,
    server_timestamp_ms  BIGINT      NOT NULL,
    content_edition      TEXT        NOT NULL,
    payload_enc          BYTEA,      -- optional per-profile encrypted envelope (crypto-shred mode)
    payload_json         JSONB,      -- plaintext structured event when not envelope-encrypted
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (profile_id, event_seq),
    CHECK ((payload_enc IS NOT NULL) <> (payload_json IS NOT NULL))
) PARTITION BY HASH (profile_id);

-- Create 64 hash partitions: learner_events_p00 .. learner_events_p63
-- CREATE TABLE learner_events_p00 PARTITION OF learner_events
--   FOR VALUES WITH (MODULUS 64, REMAINDER 0);
```

### 3.3 Session Revision Heads & Optimistic Concurrency

```sql
CREATE TABLE session_heads (
    profile_id       TEXT        NOT NULL,
    session_id       TEXT        NOT NULL,
    session_rev      BIGINT      NOT NULL DEFAULT 0,
    last_event_seq   BIGINT      NOT NULL DEFAULT 0,
    content_edition  TEXT        NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (profile_id, session_id)
);
```

### 3.4 Idempotency & Command Commit Log

Partitioned by `HASH (profile_id)` (or periodically pruned via TTL after `>= 30 days` for cached
`response_json` while keeping `learner_events` immutable):

```sql
CREATE TABLE command_commits (
    profile_id           TEXT        NOT NULL,
    request_id           UUID        NOT NULL,
    session_id           TEXT        NOT NULL,
    method               TEXT        NOT NULL,
    request_hash         TEXT        NOT NULL,
    prev_session_rev     BIGINT      NOT NULL,
    new_session_rev      BIGINT      NOT NULL,
    event_seqs           BIGINT[]    NOT NULL,
    server_timestamp_ms  BIGINT      NOT NULL,
    response_json        JSONB       NOT NULL,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (profile_id, request_id)
) PARTITION BY HASH (profile_id);
```

### 3.5 Materialized Profile Checkpoints (Bounded Delta Replay)

To guarantee `p95 < 150 ms` even for learners with 50,000+ historical events, every profile
maintains a checkpoint updated every `K = 64` events (same invariant as `kg-store`):

```sql
CREATE TABLE profile_checkpoints (
    profile_id            TEXT        PRIMARY KEY,
    schema_version        INTEGER     NOT NULL,
    checkpoint_event_seq  BIGINT      NOT NULL,
    projection_enc        BYTEA,
    projection_json       JSONB,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((projection_enc IS NOT NULL) <> (projection_json IS NOT NULL))
);
```

On read/dispatch, `load_projection(profile_id)` reads `profile_checkpoints` (1 PK lookup) plus
`learner_events WHERE profile_id = $1 AND event_seq > $2 ORDER BY event_seq ASC` (at most 63 rows
on a single partition index).

### 3.6 Decoupled, Privacy-Safe Corpus Generation Outbox

Crucially, this table has **NO `profile_id` column and NO learner PII**:

```sql
CREATE TABLE corpus_generation_outbox (
    need_hash          TEXT        PRIMARY KEY,  -- canonical SHA-256 of abstract LP need
    content_edition    TEXT        NOT NULL,
    need_spec_json     JSONB       NOT NULL,     -- anchor_lp, constraints, register (zero PII)
    request_count      BIGINT      NOT NULL DEFAULT 1,
    status             TEXT        NOT NULL CHECK (status IN ('queued', 'in_progress', 'approved', 'rejected')),
    lease_expires_at   TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_corpus_outbox_poll
    ON corpus_generation_outbox (status, lease_expires_at, request_count DESC)
    WHERE status IN ('queued', 'in_progress');
```

---

## 4. Atomic Commit, Idempotency & Concurrency Protocol

All mutating RPCs (`session.next`, `attempt.apply`, `attempt.submit`, `session.hint`,
`session.give_up`, `feedback.submit`) execute a short `READ COMMITTED` transaction with **zero
external network calls inside the transaction**:

1. **Bind tenant scope (PgBouncer-safe):**
   ```sql
   BEGIN;
   SELECT set_config('app.current_profile_id', $1, true); -- transaction-local for RLS
   ```
2. **Idempotency check FIRST (before `session_rev` check):**
   ```sql
   SELECT method, request_hash, new_session_rev, event_seqs, response_json
   FROM command_commits
   WHERE profile_id = $1 AND request_id = $2;
   ```
   - If found and `(method, request_hash)` match: `COMMIT` (read-only) and return cached
     `response_json` with `idempotent_replay: true`.
   - If found and `(method, request_hash)` differ: `ROLLBACK` and return `-32002`
     (`IDEMPOTENCY_PAYLOAD_MISMATCH`).
3. **Lock & validate `session_heads` row (single-row lock, millisecond hold time):**
   - If `expected_session_rev = 0`:
     `INSERT INTO session_heads (...) VALUES (...) ON CONFLICT DO NOTHING` followed by
     `SELECT session_rev FROM session_heads WHERE profile_id = $1 AND session_id = $2 FOR UPDATE`.
   - Verify `session_rev = expected_session_rev`. If mismatch: `ROLLBACK` and return `-32001`
     (`SESSION_REV_CONFLICT` with `actual_session_rev`).
   - Also acquire a per-profile sequence lock (e.g. `SELECT last_event_seq` on a dedicated
     `profile_event_heads` counter row or `pg_advisory_xact_lock(hashtextextended($1, 0))`) so
     two concurrent sessions of the *same* profile never race on `(profile_id, event_seq)` while
     different profiles commit completely lock-free in parallel!
4. **Insert events, insert `command_commits`, bump `session_heads.session_rev`:**
   - Insert `command_commits` with `ON CONFLICT (profile_id, request_id) DO NOTHING RETURNING request_id`
     as a final race guard against simultaneous duplicate retries.
   - Append events to `learner_events` with strictly contiguous `event_seq`.
   - Update `session_heads SET session_rev = session_rev + 1`.
   - If `new_last_event_seq - checkpoint_event_seq >= 64`, upsert `profile_checkpoints`.
5. **`COMMIT`.**

### Backpressure for Corpus Generation
- If `select_or_request` misses the immutable snapshot, enqueue/increment `corpus_generation_outbox`
  (`ON CONFLICT (need_hash) DO UPDATE SET request_count = request_count + 1`) asynchronously
  **without blocking the user's turn**.
- Enforce a bounded queue cap (e.g., max `5,000` `queued` tickets) and per-minute worker token
  bucket; shed duplicate low-priority tickets while always serving fallback approved practice.

---

## 5. Multi-Tenant Isolation & Zero-Client-Trust Security

1. **Server-owned identity:** `profile_id` is extracted exclusively from the verified auth
   session/JWT at the gateway or `kg serve` auth middleware. Any client-supplied `profile_id`,
   `tenant_id`, `grade`, `clock`, or `answer_key` in JSON-RPC params is rejected with `-32602`
   (`UNTRUSTED_CLIENT_FIELD`).
2. **Row-Level Security (defense in depth):**
   ```sql
   ALTER TABLE learner_events       ENABLE ROW LEVEL SECURITY;
   ALTER TABLE learner_events       FORCE ROW LEVEL SECURITY;
   ALTER TABLE command_commits      ENABLE ROW LEVEL SECURITY;
   ALTER TABLE command_commits      FORCE ROW LEVEL SECURITY;
   ALTER TABLE session_heads        ENABLE ROW LEVEL SECURITY;
   ALTER TABLE session_heads        FORCE ROW LEVEL SECURITY;
   ALTER TABLE profile_checkpoints  ENABLE ROW LEVEL SECURITY;
   ALTER TABLE profile_checkpoints  FORCE ROW LEVEL SECURITY;

   CREATE POLICY tenant_isolation_events ON learner_events
       USING (profile_id = current_setting('app.current_profile_id', true))
       WITH CHECK (profile_id = current_setting('app.current_profile_id', true));
   -- Identical policy on command_commits, session_heads, profile_checkpoints.
   ```
   Because `current_setting(..., true)` returns `NULL` when unset, any bug that forgets to set
   `app.current_profile_id` **fails closed** (matches 0 rows, rejects inserts).
3. **Database roles:**
   - `kg_app_rw`: `SELECT, INSERT, UPDATE` on learner tables (no `TRUNCATE`, no `BYPASSRLS`, no
     schema DDL). Only `DELETE` on `profile_checkpoints` if needed; full profile deletion runs
     through `kg_privacy_worker`.
   - `kg_corpus_worker`: access ONLY to `corpus_generation_outbox` — **zero privileges** on any
     `learner_*`, `profile_*`, or `command_commits` table.

---

## 6. Privacy Lifecycle: Export, Reset, and Delete

### 6.1 Data Export (`profile.export`)
- Authenticated against caller's verified `profile_id` (rate-limited, e.g. 1/hour).
- Streams a versioned archive (`kotogram-profile-export/v1`) from the read replica containing:
  - Profile metadata (`profile_id`, `created_at`),
  - Materialized `ProfileProjection` (LP evidence counts, session history),
  - Full chronological `learner_events` stream,
  - `command_commits` audit receipts (request IDs, timestamps, methods).
- **Excludes:** other tenants' data, internal holdout answer keys, and unpublished grading internals.

### 6.2 Pedagogical Reset (`profile.reset`)
Two distinct operations (explicitly chosen by the user):
1. **Soft reset (default):** Appends a `LearnerEventPayload::ProfileReset` event to
   `learner_events` and updates `profile_checkpoints`. Resets active sessions and SRS projections
   while preserving append-only audit continuity (and research-study dropout accounting if the
   learner opted into a consented study arm).
2. **Hard state wipe:** Deletes all rows for `profile_id` from `learner_events`,
   `command_commits`, `session_heads`, and `profile_checkpoints` in one transaction while keeping
   the `profiles` account shell active (`status = 'active'`).

### 6.3 Right to Erasure / Hard Delete (`profile.delete`)
1. **Immediate online revocation:** Set `profiles.status = 'deleting'`, revoke active auth
   sessions/tokens, and reject new RPCs for `profile_id` immediately.
2. **Atomic relational purge:** Delete all rows for `profile_id` from `learner_events`,
   `command_commits`, `session_heads`, `profile_checkpoints`, and mark/remove `profiles`.
3. **Backup & WAL immutability (Crypto-Shredding):**
   - Point-in-time recovery (PITR) WAL archives and base backups are immutable for their retention
     window (e.g., 7–30 days).
   - By encrypting `payload_enc` / `projection_enc` with a per-profile DEK wrapped in KMS
     (`profiles.kms_key_ref`), destroying that DEK during `profile.delete` renders historical
     backups cryptographically unreadable immediately rather than waiting for backup expiration.
   - Always disclose exact backup/log retention TTLs in the user-facing privacy policy.
4. **Zero impact on shared corpus:** Because `corpus_generation_outbox` and immutable corpus
   snapshots contain zero `profile_id` references or learner PII, erasing a learner never requires
   rebuilding or mutating shared curriculum/corpus assets.

---

## 7. Load & Fault-Injection Verification Gates (Scorecard Row 10)

Before claiming Row 10 `load_p95_ok`, run the automated load harness against a production-topology
staging environment:

1. **Dataset pre-seeding:** Seed `50,000` synthetic profiles (`100` to `20,000` events each,
   total `~100M+` rows) across all 64 hash partitions with realistic checkpoint lag (`0..63` delta
   events).
2. **500-concurrent workload:** Drive `500` concurrent virtual learners over real HTTP JSON-RPC 2.0
   for `30 minutes` mixing `session.next`, `attempt.apply`, `attempt.submit`, `session.hint`,
   `session.resume`, and `profile.summary` plus `5%` duplicate retry traffic and `2%` dual-tab
   `session_rev` races.
3. **Required Pass Criteria:**
   - Read & mutating submit latency `p95 < 150 ms [prov]`, `p99 < 400 ms [prov]`.
   - `0` double-graded events across all duplicate `request_id` retry storms.
   - `100%` of stale `session_rev` races return `-32001` cleanly with zero corrupted sequences.
   - `0` cross-tenant rows returned under adversarial RLS probe (forgetting `set_config` or
     attempting cross-profile reads).
   - Rolling restart of `kg serve` replicas produces zero lost commits.
   - `profile.export` and `profile.delete` succeed under active 500-concurrent load without
     breaching the `p95 < 150 ms` SLO for unaffected learners.
