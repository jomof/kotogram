-- Kotogram PostgreSQL 16+ Scale Adapter Initial Schema (Idempotent DDL)
-- Implements docs/spec/postgres-scale-adapter.md §3, §4, and §5.
--
-- PgBouncer transaction-pooling invariant:
--   - Zero session-level SET statements.
--   - Tenant scope is bound per transaction via:
--       SELECT set_config('app.current_profile_id', $1, true);
--   - All learner tables enforce ENABLE + FORCE ROW LEVEL SECURITY failing
--     closed when current_setting('app.current_profile_id', true) is unset.
--   - corpus_generation_outbox stores zero learner identifiers or PII.

-- ============================================================================
-- Profiles & Per-Profile Encryption Key Registry (§3.1)
-- ============================================================================

CREATE TABLE IF NOT EXISTS profiles (
    profile_id        TEXT        PRIMARY KEY,
    status            TEXT        NOT NULL CHECK (status IN ('active', 'deleting', 'deleted')),
    kms_key_ref       TEXT        NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at        TIMESTAMPTZ
);

-- ============================================================================
-- Append-Only Learner Event Log: 64-Way Hash-Partitioned (§3.2)
-- ============================================================================

CREATE TABLE IF NOT EXISTS learner_events (
    profile_id           TEXT        NOT NULL,
    event_seq            BIGINT      NOT NULL,
    session_id           TEXT        NOT NULL,
    session_rev          BIGINT      NOT NULL,
    request_id           UUID        NOT NULL,
    server_timestamp_ms  BIGINT      NOT NULL,
    content_edition      TEXT        NOT NULL,
    payload_enc          BYTEA,
    payload_json         JSONB,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (profile_id, event_seq),
    CHECK ((payload_enc IS NOT NULL) <> (payload_json IS NOT NULL))
) PARTITION BY HASH (profile_id);

DO $$
DECLARE
    part_idx  INTEGER;
    part_name TEXT;
BEGIN
    FOR part_idx IN 0..63 LOOP
        part_name := 'learner_events_p' || lpad(part_idx::text, 2, '0');
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS %I PARTITION OF learner_events FOR VALUES WITH (MODULUS 64, REMAINDER %s)',
            part_name,
            part_idx
        );
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', part_name);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', part_name);
    END LOOP;
END $$;

-- ============================================================================
-- Session Revision Heads & Optimistic Concurrency (§3.3)
-- ============================================================================

CREATE TABLE IF NOT EXISTS session_heads (
    profile_id       TEXT        NOT NULL,
    session_id       TEXT        NOT NULL,
    session_rev      BIGINT      NOT NULL DEFAULT 0,
    last_event_seq   BIGINT      NOT NULL DEFAULT 0,
    content_edition  TEXT        NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (profile_id, session_id)
);

-- ============================================================================
-- Idempotency & Command Commit Log: 64-Way Hash-Partitioned (§3.4)
-- ============================================================================

CREATE TABLE IF NOT EXISTS command_commits (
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

DO $$
DECLARE
    part_idx  INTEGER;
    part_name TEXT;
BEGIN
    FOR part_idx IN 0..63 LOOP
        part_name := 'command_commits_p' || lpad(part_idx::text, 2, '0');
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS %I PARTITION OF command_commits FOR VALUES WITH (MODULUS 64, REMAINDER %s)',
            part_name,
            part_idx
        );
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', part_name);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', part_name);
    END LOOP;
END $$;

-- ============================================================================
-- Materialized Profile Checkpoints: Bounded Delta Replay K = 64 (§3.5)
-- ============================================================================

CREATE TABLE IF NOT EXISTS profile_checkpoints (
    profile_id            TEXT        PRIMARY KEY,
    schema_version        INTEGER     NOT NULL,
    checkpoint_event_seq  BIGINT      NOT NULL,
    projection_enc        BYTEA,
    projection_json       JSONB,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((projection_enc IS NOT NULL) <> (projection_json IS NOT NULL))
);

-- ============================================================================
-- Decoupled, Privacy-Safe Corpus Generation Outbox: Zero Learner PII (§3.6)
-- ============================================================================

CREATE TABLE IF NOT EXISTS corpus_generation_outbox (
    need_hash          TEXT        PRIMARY KEY,
    content_edition    TEXT        NOT NULL,
    need_spec_json     JSONB       NOT NULL,
    request_count      BIGINT      NOT NULL DEFAULT 1,
    status             TEXT        NOT NULL CHECK (status IN ('queued', 'in_progress', 'approved', 'rejected')),
    lease_expires_at   TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_corpus_outbox_poll
    ON corpus_generation_outbox (status, lease_expires_at, request_count DESC)
    WHERE status IN ('queued', 'in_progress');

-- ============================================================================
-- Multi-Tenant Row-Level Security Defense-in-Depth (§5)
-- ============================================================================

ALTER TABLE profiles            ENABLE ROW LEVEL SECURITY;
ALTER TABLE profiles            FORCE ROW LEVEL SECURITY;
ALTER TABLE learner_events      ENABLE ROW LEVEL SECURITY;
ALTER TABLE learner_events      FORCE ROW LEVEL SECURITY;
ALTER TABLE session_heads       ENABLE ROW LEVEL SECURITY;
ALTER TABLE session_heads       FORCE ROW LEVEL SECURITY;
ALTER TABLE command_commits     ENABLE ROW LEVEL SECURITY;
ALTER TABLE command_commits     FORCE ROW LEVEL SECURITY;
ALTER TABLE profile_checkpoints ENABLE ROW LEVEL SECURITY;
ALTER TABLE profile_checkpoints FORCE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_policy p
        WHERE p.polrelid = 'profiles'::regclass
          AND p.polname = 'tenant_isolation_profiles'
    ) THEN
        CREATE POLICY tenant_isolation_profiles ON profiles
            USING (profile_id = current_setting('app.current_profile_id', true))
            WITH CHECK (profile_id = current_setting('app.current_profile_id', true));
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_policy p
        WHERE p.polrelid = 'learner_events'::regclass
          AND p.polname = 'tenant_isolation_events'
    ) THEN
        CREATE POLICY tenant_isolation_events ON learner_events
            USING (profile_id = current_setting('app.current_profile_id', true))
            WITH CHECK (profile_id = current_setting('app.current_profile_id', true));
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_policy p
        WHERE p.polrelid = 'session_heads'::regclass
          AND p.polname = 'tenant_isolation_session_heads'
    ) THEN
        CREATE POLICY tenant_isolation_session_heads ON session_heads
            USING (profile_id = current_setting('app.current_profile_id', true))
            WITH CHECK (profile_id = current_setting('app.current_profile_id', true));
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_policy p
        WHERE p.polrelid = 'command_commits'::regclass
          AND p.polname = 'tenant_isolation_command_commits'
    ) THEN
        CREATE POLICY tenant_isolation_command_commits ON command_commits
            USING (profile_id = current_setting('app.current_profile_id', true))
            WITH CHECK (profile_id = current_setting('app.current_profile_id', true));
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_policy p
        WHERE p.polrelid = 'profile_checkpoints'::regclass
          AND p.polname = 'tenant_isolation_profile_checkpoints'
    ) THEN
        CREATE POLICY tenant_isolation_profile_checkpoints ON profile_checkpoints
            USING (profile_id = current_setting('app.current_profile_id', true))
            WITH CHECK (profile_id = current_setting('app.current_profile_id', true));
    END IF;
END $$;
