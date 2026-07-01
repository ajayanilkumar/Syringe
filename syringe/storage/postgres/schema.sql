-- Syringe GraphStore schema (Postgres). Applied idempotently by
-- PostgresGraphStore.ensure_schema() on first connect — no external
-- migration tool required to get started; use a real migration tool
-- (alembic, etc.) in production if you need versioned schema changes.
--
-- All tables are partitioned by session_id (the tenant key). No table has a
-- global unqualified primary key spanning sessions — every lookup filters by
-- session_id first, matching the isolation model in syringe.observability
-- and Syringe.session_id.

CREATE TABLE IF NOT EXISTS syringe_turns (
    session_id              TEXT NOT NULL,
    turn_id                 INTEGER NOT NULL,
    user_query               TEXT NOT NULL,
    resolved_text             TEXT NOT NULL DEFAULT '',
    user_query_embedding       DOUBLE PRECISION[],
    enriched_key_embedding     DOUBLE PRECISION[],
    tool_calls                JSONB NOT NULL DEFAULT '[]',
    artifact_ids              JSONB NOT NULL DEFAULT '[]',
    agent_response            TEXT NOT NULL DEFAULT '',
    turn_summary              TEXT NOT NULL DEFAULT '',
    intent_tags                JSONB NOT NULL DEFAULT '[]',
    "references"               JSONB NOT NULL DEFAULT '[]',
    referenced_artifact_ids    JSONB NOT NULL DEFAULT '[]',
    cluster_id                TEXT,
    prev_turn_id               INTEGER,
    next_turn_id               INTEGER,
    entities                  JSONB NOT NULL DEFAULT '[]',
    keyphrases                 JSONB NOT NULL DEFAULT '[]',
    facts                     JSONB NOT NULL DEFAULT '[]',
    resources                 JSONB NOT NULL DEFAULT '[]',
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    event_date                 TEXT,
    token_count                INTEGER NOT NULL DEFAULT 0,
    messages                  JSONB,
    PRIMARY KEY (session_id, turn_id)
);
CREATE INDEX IF NOT EXISTS ix_syringe_turns_session ON syringe_turns (session_id);
CREATE INDEX IF NOT EXISTS ix_syringe_turns_cluster ON syringe_turns (session_id, cluster_id);

CREATE TABLE IF NOT EXISTS syringe_artifacts (
    session_id     TEXT NOT NULL,
    artifact_id    TEXT NOT NULL,
    turn_id        INTEGER NOT NULL,
    tool_name      TEXT NOT NULL,
    tool_params    JSONB NOT NULL DEFAULT '{}',
    artifact_type  TEXT NOT NULL,
    compact_repr   TEXT NOT NULL DEFAULT '',
    schema         JSONB,
    row_count      INTEGER,
    content_hash   TEXT NOT NULL DEFAULT '',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    derived_from   JSONB,
    blob_ref       TEXT,
    inline_content TEXT,
    PRIMARY KEY (session_id, artifact_id)
);
CREATE INDEX IF NOT EXISTS ix_syringe_artifacts_session ON syringe_artifacts (session_id);
CREATE INDEX IF NOT EXISTS ix_syringe_artifacts_turn ON syringe_artifacts (session_id, turn_id);

CREATE TABLE IF NOT EXISTS syringe_clusters (
    session_id        TEXT NOT NULL,
    cluster_id        TEXT NOT NULL,
    label             TEXT NOT NULL DEFAULT '',
    turn_ids          JSONB NOT NULL DEFAULT '[]',
    centroid          DOUBLE PRECISION[],
    summary           TEXT NOT NULL DEFAULT '',
    key_artifact_ids  JSONB NOT NULL DEFAULT '[]',
    last_updated      TIMESTAMPTZ NOT NULL DEFAULT now(),
    turn_count        INTEGER NOT NULL DEFAULT 0,
    importance_score  DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    PRIMARY KEY (session_id, cluster_id)
);
CREATE INDEX IF NOT EXISTS ix_syringe_clusters_session ON syringe_clusters (session_id);

CREATE TABLE IF NOT EXISTS syringe_edges (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT NOT NULL,
    edge_type   TEXT NOT NULL,
    src_id      TEXT NOT NULL,
    dst_id      TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_syringe_edges_session ON syringe_edges (session_id);
