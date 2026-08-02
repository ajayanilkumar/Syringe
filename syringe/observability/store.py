"""Durable observability store (SQLite) — captures every Syringe run so it can
be browsed after the process (and the UI/backend) shut down.

The existing span tracer captures TRANSIENT per-operation call trees. This store
captures the DURABLE session history the UI needs:

  sessions   — one row per SessionGraph run (id, label, timestamps, counts)
  turns      — one row per ingest (inject): the exchange, summary, cluster, meta
  draws      — one row per draw(): query, resolved query, the assembled Dose,
               the route trace (routed clusters + per-turn scores), cascade trace
  snapshots  — the graph state (clusters + summaries, turn ids) captured AFTER
               each turn, so the UI can scrub to any point in the session
  spans      — the observability span tree (mirrors JSONLSink), keyed by session
  llm_calls  — the PROMPT chain: one row per LLM call (every cascade stage, the
               summarizer, the agent), with the exact prompt text in and the raw
               response out. ``op_id`` joins these back to the draw/turn they
               produced, so "which prompt produced this dose" is one query.

One local .db file (default ``.syringe/observability.db``) survives shutdown and
is fast to query for the run-list + drill-down UI. Large/structured payloads
(embeddings-free doses, traces, message lists) are stored as JSON text columns.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def default_db_path() -> Path:
    env = os.getenv("SYRINGE_OBSERVABILITY_DB")
    if env:
        return Path(env)
    return Path(os.getenv("SYRINGE_HOME", ".syringe")) / "observability.db"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    label        TEXT,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    n_turns      INTEGER NOT NULL DEFAULT 0,
    n_draws      INTEGER NOT NULL DEFAULT 0,
    metadata     TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    session_id   TEXT NOT NULL,
    turn_id      INTEGER NOT NULL,
    created_at   REAL NOT NULL,
    user_query   TEXT,
    resolved_text TEXT,
    agent_response TEXT,
    turn_summary TEXT,
    cluster_id   TEXT,
    event_date   TEXT,
    entities     TEXT,
    keyphrases   TEXT,
    resources    TEXT,
    tool_calls   TEXT,
    messages     TEXT,
    token_count  INTEGER,
    reference_turn_ids TEXT,                   -- [turn_id, ...] (bidirectional; mixes inbound+outbound)
    PRIMARY KEY (session_id, turn_id)
);
CREATE INDEX IF NOT EXISTS ix_turns_session ON turns (session_id);
CREATE TABLE IF NOT EXISTS draws (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    seq           INTEGER NOT NULL,          -- draw order within the session
    at_turn_count INTEGER NOT NULL,          -- how many turns existed when drawn
    created_at    REAL NOT NULL,
    query         TEXT,
    resolved_query TEXT,
    routed_via    TEXT,
    routed_clusters TEXT,
    query_entities TEXT,
    reasoning     TEXT,
    scored_turns  TEXT,                       -- [{turn_id,cluster_id,score,text}]
    cascade_trace TEXT,                       -- {layer: reasoning}
    referenced_turn_ids TEXT,
    referenced_artifact_ids TEXT,
    dose_sections TEXT,                       -- {section: text}
    dose_text     TEXT,                       -- rendered dose (chat view)
    total_tokens  INTEGER,
    used_memory   INTEGER
);
CREATE INDEX IF NOT EXISTS ix_draws_session ON draws (session_id);
CREATE TABLE IF NOT EXISTS snapshots (
    session_id   TEXT NOT NULL,
    turn_count   INTEGER NOT NULL,            -- state AFTER this many turns
    created_at   REAL NOT NULL,
    clusters     TEXT,                        -- [{cluster_id,label,summary,turn_ids,turn_count,importance}]
    n_clusters   INTEGER,
    n_turns      INTEGER,
    n_edges      INTEGER,
    PRIMARY KEY (session_id, turn_count)
);
CREATE INDEX IF NOT EXISTS ix_snap_session ON snapshots (session_id);
CREATE TABLE IF NOT EXISTS artifacts (
    session_id    TEXT NOT NULL,
    artifact_id   TEXT NOT NULL,
    turn_id       INTEGER,
    created_at    REAL NOT NULL,
    tool_name     TEXT,
    artifact_type TEXT,
    compact_repr  TEXT,                        -- lean repr used in the prompt
    schema        TEXT,                        -- {row_count, entities, ...}
    row_count     INTEGER,
    raw_content   TEXT,                        -- full data as JSON (the actual rows)
    PRIMARY KEY (session_id, artifact_id)
);
CREATE INDEX IF NOT EXISTS ix_art_session ON artifacts (session_id);
CREATE INDEX IF NOT EXISTS ix_art_turn ON artifacts (session_id, turn_id);
CREATE TABLE IF NOT EXISTS spans (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT,
    op_id        TEXT,
    span_id      TEXT,
    parent_id    TEXT,
    name         TEXT,
    status       TEXT,
    start_ts     REAL,
    end_ts       REAL,
    duration_ms  REAL,
    error        TEXT,
    fields       TEXT
);
CREATE INDEX IF NOT EXISTS ix_spans_session ON spans (session_id);
CREATE INDEX IF NOT EXISTS ix_spans_op ON spans (op_id);
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id       TEXT PRIMARY KEY,
    created_at   REAL NOT NULL,
    benchmark    TEXT NOT NULL,               -- appworld | tau2 | cosql | convmem | coral | ...
    condition    TEXT NOT NULL,               -- syringe | full_history | mem0 | ablation name...
    split        TEXT,                        -- test_normal | telecom | interleave-N3 | ...
    seed         INTEGER,
    params       TEXT,                        -- JSON: budget, tasks, group_size, max_steps...
    models       TEXT,                        -- JSON: agent/summary/reasoning/embedding/user-sim
    metrics      TEXT,                        -- JSON: the final numbers for the paper table
    session_ids  TEXT,                        -- JSON: captured observability sessions of this run
    git_commit   TEXT,                        -- code identity for reproducibility
    cost_usd     REAL,                        -- measured or estimated spend
    paper_table  TEXT,                        -- which paper table/figure this run feeds (T1..T6,F1..)
    notes        TEXT
);
CREATE INDEX IF NOT EXISTS ix_eval_bench ON eval_runs (benchmark, condition);
CREATE TABLE IF NOT EXISTS llm_calls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT,
    op_id         TEXT,                        -- joins to draws.op_id / turns.op_id
    parent_span_id TEXT,
    call_site     TEXT,                        -- enclosing span: stage_a|router|...
    role          TEXT,                        -- summary | reasoning | agent
    provider      TEXT,
    model         TEXT,
    created_at    REAL NOT NULL,
    latency_ms    REAL,
    kind          TEXT,                        -- generate | structured
    prompt        TEXT,                        -- THE prompt sent to the model
    schema_name   TEXT,                        -- pydantic schema, structured calls
    response      TEXT,                        -- raw text / JSON of parsed object
    parse_ok      INTEGER,                     -- 0 = silently degraded to empty
    fallback_path TEXT,                        -- native | prompt_embedded_json
    error         TEXT
);
CREATE INDEX IF NOT EXISTS ix_llm_session ON llm_calls (session_id);
CREATE INDEX IF NOT EXISTS ix_llm_op ON llm_calls (session_id, op_id);
"""

# Columns added after the first release — existing .db files predate them, and
# SQLite has no "ADD COLUMN IF NOT EXISTS", so they're applied by inspection.
_MIGRATIONS = (
    ("turns", "op_id", "TEXT"),
    ("draws", "op_id", "TEXT"),
    ("turns", "reference_turn_ids", "TEXT"),
)


def _j(obj: Any) -> Optional[str]:
    if obj is None:
        return None
    try:
        return json.dumps(obj, default=str)
    except Exception:
        return None


class SQLiteObservabilityStore:
    """Thread-safe SQLite writer/reader for durable run capture.

    Uses a single connection guarded by a lock (SQLite is fine for this
    write-light, browse-heavy workload) with WAL mode for concurrent reads
    (the FastAPI server reads while a run writes)."""

    def __init__(self, path: Optional[str] = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        # busy_timeout: WAL allows one writer at a time ACROSS PROCESSES. The
        # eval harness runs conditions as parallel subprocesses that all write
        # spans to this one DB; without a busy timeout a concurrent writer gets
        # an immediate "database is locked" and the span is silently dropped.
        # Wait up to 30s for the lock instead so parallel span writes are
        # durable (SQLite retries internally for the duration).
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a .db was first created. Idempotent."""
        for table, column, decl in _MIGRATIONS:
            cols = {r["name"] for r in
                    self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in cols:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    # ----- writes ------------------------------------------------------- #
    def upsert_session(self, session_id: str, label: Optional[str] = None,
                       metadata: Optional[dict] = None) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """INSERT INTO sessions (session_id,label,created_at,updated_at,metadata)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(session_id) DO UPDATE SET updated_at=?,
                     label=COALESCE(?,label), metadata=COALESCE(?,metadata)""",
                (session_id, label, now, now, _j(metadata), now, label, _j(metadata)))
            self._conn.commit()

    def record_turn(self, session_id: str, turn: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO turns (session_id,turn_id,created_at,
                     user_query,resolved_text,agent_response,turn_summary,cluster_id,
                     event_date,entities,keyphrases,resources,tool_calls,messages,
                     token_count,reference_turn_ids,op_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (session_id, turn["turn_id"], time.time(),
                 turn.get("user_query"), turn.get("resolved_text"),
                 turn.get("agent_response"), turn.get("turn_summary"),
                 turn.get("cluster_id"), turn.get("event_date"),
                 _j(turn.get("entities")), _j(turn.get("keyphrases")),
                 _j(turn.get("resources")), _j(turn.get("tool_calls")),
                 _j(turn.get("messages")), turn.get("token_count"),
                 _j(turn.get("references")), turn.get("op_id")))
            self._conn.execute(
                "UPDATE sessions SET n_turns=n_turns+1, updated_at=? WHERE session_id=?",
                (time.time(), session_id))
            self._conn.commit()

    def record_draw(self, session_id: str, draw: Dict[str, Any]) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq),-1)+1 AS s FROM draws WHERE session_id=?",
                (session_id,)).fetchone()
            seq = row["s"]
            self._conn.execute(
                """INSERT INTO draws (session_id,seq,at_turn_count,created_at,query,
                     resolved_query,routed_via,routed_clusters,query_entities,reasoning,
                     scored_turns,cascade_trace,referenced_turn_ids,referenced_artifact_ids,
                     dose_sections,dose_text,total_tokens,used_memory,op_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (session_id, seq, draw.get("at_turn_count", 0), time.time(),
                 draw.get("query"), draw.get("resolved_query"), draw.get("routed_via"),
                 _j(draw.get("routed_clusters")), _j(draw.get("query_entities")),
                 draw.get("reasoning"), _j(draw.get("scored_turns")),
                 _j(draw.get("cascade_trace")), _j(draw.get("referenced_turn_ids")),
                 _j(draw.get("referenced_artifact_ids")), _j(draw.get("dose_sections")),
                 draw.get("dose_text"), draw.get("total_tokens"),
                 1 if draw.get("used_memory") else 0, draw.get("op_id")))
            self._conn.execute(
                "UPDATE sessions SET n_draws=n_draws+1, updated_at=? WHERE session_id=?",
                (time.time(), session_id))
            self._conn.commit()

    def record_snapshot(self, session_id: str, turn_count: int,
                        clusters: List[dict], n_turns: int, n_edges: int) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO snapshots
                     (session_id,turn_count,created_at,clusters,n_clusters,n_turns,n_edges)
                   VALUES (?,?,?,?,?,?,?)""",
                (session_id, turn_count, time.time(), _j(clusters),
                 len(clusters), n_turns, n_edges))
            self._conn.commit()

    def record_artifact(self, session_id: str, artifact: Dict[str, Any]) -> None:
        """Persist a Tier-3 artifact incl. its FULL raw_content (the actual data,
        e.g. SQL result rows) as JSON — so the UI shows the real data, not just
        the row-count shape the lean prompt repr keeps."""
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO artifacts
                     (session_id,artifact_id,turn_id,created_at,tool_name,
                      artifact_type,compact_repr,schema,row_count,raw_content)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (session_id, artifact["artifact_id"], artifact.get("turn_id"),
                 time.time(), artifact.get("tool_name"), artifact.get("artifact_type"),
                 artifact.get("compact_repr"), _j(artifact.get("schema")),
                 artifact.get("row_count"), _j(artifact.get("raw_content"))))
            self._conn.commit()

    def record_llm_call(self, call: Dict[str, Any]) -> None:
        """Persist ONE LLM exchange — the exact prompt in, the raw response out.

        This is the layer the derived records (draws.reasoning, cascade_trace)
        are computed FROM; without it a bad decision is indistinguishable from
        a bad prompt."""
        with self._lock:
            self._conn.execute(
                """INSERT INTO llm_calls (session_id,op_id,parent_span_id,call_site,
                     role,provider,model,created_at,latency_ms,kind,prompt,
                     schema_name,response,parse_ok,fallback_path,error)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (call.get("session_id"), call.get("op_id"), call.get("parent_span_id"),
                 call.get("call_site"), call.get("role"), call.get("provider"),
                 call.get("model"), call.get("created_at") or time.time(),
                 call.get("latency_ms"), call.get("kind"), call.get("prompt"),
                 call.get("schema_name"), call.get("response"),
                 None if call.get("parse_ok") is None else int(bool(call["parse_ok"])),
                 call.get("fallback_path"), call.get("error")))
            self._conn.commit()

    def record_span(self, span: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO spans (session_id,op_id,span_id,parent_id,name,status,
                     start_ts,end_ts,duration_ms,error,fields)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (span.get("session_id"), span.get("op_id"), span.get("span_id"),
                 span.get("parent_id"), span.get("name"), span.get("status"),
                 span.get("start_ts"), span.get("end_ts"), span.get("duration_ms"),
                 span.get("error"), _j(span.get("fields"))))
            self._conn.commit()

    # ----- reads (for the API) ------------------------------------------- #
    def _rows(self, sql: str, params=()) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def list_sessions(self) -> List[dict]:
        return self._rows("SELECT * FROM sessions ORDER BY created_at DESC")

    def get_session(self, session_id: str) -> Optional[dict]:
        rows = self._rows("SELECT * FROM sessions WHERE session_id=?", (session_id,))
        return rows[0] if rows else None

    def get_turns(self, session_id: str) -> List[dict]:
        return self._rows("SELECT * FROM turns WHERE session_id=? ORDER BY turn_id",
                          (session_id,))

    def get_draws(self, session_id: str) -> List[dict]:
        return self._rows("SELECT * FROM draws WHERE session_id=? ORDER BY seq",
                          (session_id,))

    def get_snapshots(self, session_id: str) -> List[dict]:
        return self._rows("SELECT * FROM snapshots WHERE session_id=? ORDER BY turn_count",
                          (session_id,))

    def get_snapshot_at(self, session_id: str, turn_count: int) -> Optional[dict]:
        rows = self._rows(
            "SELECT * FROM snapshots WHERE session_id=? AND turn_count<=? "
            "ORDER BY turn_count DESC LIMIT 1", (session_id, turn_count))
        return rows[0] if rows else None

    def get_artifacts(self, session_id: str) -> List[dict]:
        return self._rows("SELECT * FROM artifacts WHERE session_id=? ORDER BY turn_id, artifact_id",
                          (session_id,))

    def get_spans(self, session_id: str) -> List[dict]:
        return self._rows("SELECT * FROM spans WHERE session_id=? ORDER BY start_ts",
                          (session_id,))

    def get_llm_calls(self, session_id: str) -> List[dict]:
        return self._rows(
            "SELECT * FROM llm_calls WHERE session_id=? ORDER BY created_at, id",
            (session_id,))

    # ----- eval runs (the AAAI results ledger) --------------------------- #

    def record_eval_run(self, run: Dict[str, Any]) -> None:
        """One row per finished eval run: the numbers that feed a paper table,
        plus everything needed to audit them (params, models, git commit, and
        the captured observability sessions the run produced)."""
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO eval_runs (run_id,created_at,benchmark,
                     condition,split,seed,params,models,metrics,session_ids,
                     git_commit,cost_usd,paper_table,notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (run["run_id"], run.get("created_at") or time.time(),
                 run["benchmark"], run["condition"], run.get("split"),
                 run.get("seed"), _j(run.get("params")), _j(run.get("models")),
                 _j(run.get("metrics")), _j(run.get("session_ids")),
                 run.get("git_commit"), run.get("cost_usd"),
                 run.get("paper_table"), run.get("notes")))
            self._conn.commit()

    def list_eval_runs(self, benchmark: Optional[str] = None) -> List[dict]:
        if benchmark:
            return self._rows(
                "SELECT * FROM eval_runs WHERE benchmark=? ORDER BY created_at DESC",
                (benchmark,))
        return self._rows("SELECT * FROM eval_runs ORDER BY created_at DESC")

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            for t in ("turns", "draws", "snapshots", "artifacts", "spans",
                      "llm_calls", "sessions"):
                self._conn.execute(f"DELETE FROM {t} WHERE session_id=?", (session_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
