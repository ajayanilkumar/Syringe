"""SQLite backend: saves sessions to one local file, with nothing to install.

Each turn, artifact, cluster and edge is one row: a JSON record plus its
embeddings as raw float32, so saving a long session rewrites only the rows that
changed. Embeddings are restored as saved and never recomputed.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from .codec import (
    artifact_from_json,
    cluster_from_json,
    edge_from_json,
    to_json,
    turn_from_json,
)
from .interfaces import GraphStore
from .records import (
    ArtifactRecord,
    ClusterRecord,
    EdgeRecord,
    MessageDTO,
    SessionRecords,
    TurnRecord,
)

_FORMAT_VERSION = 1
_BUSY_TIMEOUT_S = 30
_ITEM_TABLES = ("turns", "artifacts", "clusters", "edges")

# Rows are read back in rowid order, which keeps the graph's insertion order.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    revision   INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    data       TEXT
);
""" + "".join(f"""
CREATE TABLE IF NOT EXISTS {table} (
    session_id    TEXT NOT NULL,
    item_id       NOT NULL,
    data          TEXT NOT NULL,
    vector_sizes  TEXT,
    vectors       BLOB,
    PRIMARY KEY (session_id, item_id)
);
""" for table in _ITEM_TABLES)


class SessionConflictError(RuntimeError):
    """The session was saved by someone else first; load it again and retry."""


def default_sessions_path() -> Path:
    return Path(os.getenv("SYRINGE_SESSIONS_DB") or Path.home() / ".syringe" / "sessions.db")


def _pack(vectors: List[Any]) -> Tuple[str, bytes]:
    arrays = [None if v is None else np.asarray(v, dtype=np.float32) for v in vectors]
    return (json.dumps([None if a is None else a.size for a in arrays]),
            b"".join(a.tobytes() for a in arrays if a is not None))


def _unpack(sizes: str, blob: bytes) -> List[Optional[np.ndarray]]:
    flat, vectors, start = np.frombuffer(blob, dtype=np.float32), [], 0
    for size in json.loads(sizes):
        vectors.append(None if size is None else flat[start:start + size].copy())
        start += size or 0
    return vectors


def _to_row(record: Any) -> Tuple[str, Optional[str], Optional[bytes]]:
    """(data, vector_sizes, vectors) for any record type."""
    if isinstance(record, TurnRecord):
        facts = record.fact_embeddings
        vectors = [record.user_query_embedding, record.enriched_key_embedding, *(facts or [])]
        # [] marks "has fact embeddings", which is distinct from None.
        record = replace(record, user_query_embedding=None, enriched_key_embedding=None,
                         fact_embeddings=None if facts is None else [])
    elif isinstance(record, ClusterRecord):
        vectors, record = [record.centroid], replace(record, centroid=None)
    else:
        return to_json(record), None, None
    return (to_json(record), *_pack(vectors))


def _turn_from_row(data: str, sizes: str, blob: bytes) -> TurnRecord:
    record = turn_from_json(data)
    query, key, *facts = _unpack(sizes, blob)
    return replace(record, user_query_embedding=query, enriched_key_embedding=key,
                   fact_embeddings=None if record.fact_embeddings is None else facts)


def _cluster_from_row(data: str, sizes: str, blob: bytes) -> ClusterRecord:
    return replace(cluster_from_json(data), centroid=_unpack(sizes, blob)[0])


_FROM_ROW = {
    "turns": _turn_from_row,
    "clusters": _cluster_from_row,
    "artifacts": lambda data, *_: artifact_from_json(data),
    "edges": lambda data, *_: edge_from_json(data),
}


class SQLiteGraphStore(GraphStore):
    """Local durable store. ``path`` defaults to ``$SYRINGE_SESSIONS_DB``, else
    ``~/.syringe/sessions.db``. The file is created readable only by its owner."""

    def __init__(self, path: Union[str, Path, None] = None):
        self.path = Path(path) if path else default_sessions_path()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        self._lock = threading.RLock()
        # isolation_level=None: transactions are opened explicitly in _transaction.
        self._conn = sqlite3.connect(str(self.path), timeout=_BUSY_TIMEOUT_S,
                                     isolation_level=None, check_same_thread=False)
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version > _FORMAT_VERSION:
            self._conn.close()
            raise RuntimeError(f"{self.path} was written by a newer version of Syringe")
        if version < _FORMAT_VERSION:
            self._conn.executescript(f"{_SCHEMA} PRAGMA user_version = {_FORMAT_VERSION};")

    @contextmanager
    def _transaction(self, mode: str = "IMMEDIATE") -> Iterator[sqlite3.Connection]:
        """All or nothing. IMMEDIATE takes the write lock up front, so nobody can
        save between our revision check and our writes."""
        with self._lock:
            self._conn.execute(f"BEGIN {mode}")
            try:
                yield self._conn
            except BaseException:
                self._conn.rollback()
                raise
            self._conn.commit()

    # -- whole sessions ---------------------------------------------------- #
    def save_session(self, records: SessionRecords) -> int:
        """Make the saved session match ``records`` and return its new revision.

        Raises ``SessionConflictError``, changing nothing, unless
        ``records.revision`` is still the saved one (0 for a new session)."""
        sid = records.session_id
        items = {
            "turns": {t.turn_id: t for t in records.turns},
            "artifacts": {a.artifact_id: a for a in records.artifacts},
            "clusters": {c.cluster_id: c for c in records.clusters},
            "edges": dict(enumerate(records.edges)),
        }
        header = json.dumps({
            "protocol": records.protocol, "embedding_model": records.embedding_model,
            "turn_counter": records.turn_counter,
            "system_messages": [asdict(m) for m in records.system_messages],
            "pending_messages": [asdict(m) for m in records.pending_messages],
        })
        with self._transaction() as conn:
            row = conn.execute("SELECT revision FROM sessions WHERE session_id=?",
                               (sid,)).fetchone()
            saved = row[0] if row else 0
            if saved != records.revision:
                raise SessionConflictError(
                    f"session {sid!r} is at revision {saved} in {self.path}, but this "
                    f"copy is based on revision {records.revision}; load it again")
            for table, wanted in items.items():
                existing = {r[0] for r in conn.execute(
                    f"SELECT item_id FROM {table} WHERE session_id=?", (sid,))}
                conn.executemany(f"DELETE FROM {table} WHERE session_id=? AND item_id=?",
                                 [(sid, item_id) for item_id in existing - wanted.keys()])
                for item_id, record in wanted.items():
                    self._upsert(conn, table, sid, item_id, record)
            self._bump(conn, sid)
            conn.execute("UPDATE sessions SET data=? WHERE session_id=?", (header, sid))
        return saved + 1

    def load_session(self, session_id: str) -> Optional[SessionRecords]:
        """The saved session, or None if ``save_session`` never saved it."""
        with self._transaction("DEFERRED") as conn:     # one consistent view
            row = conn.execute("SELECT revision, data FROM sessions WHERE session_id=?",
                               (session_id,)).fetchone()
            if row is None or row[1] is None:
                return None
            items = {table: self._get_all(table, session_id) for table in _ITEM_TABLES}
        header = json.loads(row[1])
        for key in ("system_messages", "pending_messages"):
            header[key] = [MessageDTO(**m) for m in header[key]]
        return SessionRecords(session_id=session_id, revision=row[0], **header, **items)

    def describe_sessions(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Each saved session's id, turn count, last update (UTC), protocol and
        embedding model, newest first, without loading it. Optionally just one."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, updated_at, data, (SELECT COUNT(*) FROM turns t "
                "WHERE t.session_id = s.session_id) FROM sessions s WHERE data IS NOT NULL "
                "AND (?1 IS NULL OR session_id = ?1) ORDER BY updated_at DESC, rowid DESC",
                (session_id,)).fetchall()
        sessions = []
        for sid, updated_at, data, turns in rows:
            header = json.loads(data)
            sessions.append({"session_id": sid, "turns": turns,
                             "updated_at": updated_at.replace(" ", "T") + "Z",
                             "protocol": header["protocol"],
                             "embedding_model": header["embedding_model"]})
        return sessions

    # -- rows --------------------------------------------------------------- #
    @staticmethod
    def _bump(conn: sqlite3.Connection, session_id: str) -> None:
        conn.execute(
            "INSERT INTO sessions (session_id, revision) VALUES (?, 1) "
            "ON CONFLICT (session_id) DO UPDATE SET revision = revision + 1, "
            "updated_at = CURRENT_TIMESTAMP", (session_id,))

    @staticmethod
    def _upsert(conn: sqlite3.Connection, table: str, session_id: str, item_id: Any,
                record: Any) -> None:
        conn.execute(
            f"INSERT INTO {table} VALUES (?,?,?,?,?) "
            "ON CONFLICT (session_id, item_id) DO UPDATE SET data=excluded.data, "
            "vector_sizes=excluded.vector_sizes, vectors=excluded.vectors "
            "WHERE data IS NOT excluded.data OR vectors IS NOT excluded.vectors",
            (session_id, item_id, *_to_row(record)))

    def _put(self, table: str, item_id: Any, record: Any) -> None:
        with self._transaction() as conn:
            self._upsert(conn, table, record.session_id, item_id, record)
            self._bump(conn, record.session_id)

    def _get(self, table: str, session_id: str, item_id: Any) -> Any:
        with self._lock:
            row = self._conn.execute(
                f"SELECT data, vector_sizes, vectors FROM {table} "
                "WHERE session_id=? AND item_id=?", (session_id, item_id)).fetchone()
        return _FROM_ROW[table](*row) if row else None

    def _get_all(self, table: str, session_id: str) -> List[Any]:
        with self._lock:
            return [_FROM_ROW[table](*row) for row in self._conn.execute(
                f"SELECT data, vector_sizes, vectors FROM {table} "
                "WHERE session_id=? ORDER BY rowid", (session_id,))]

    # -- GraphStore ---------------------------------------------------------- #
    async def put_turn(self, record: TurnRecord) -> None:
        self._put("turns", record.turn_id, record)

    async def get_turn(self, session_id: str, turn_id: int) -> Optional[TurnRecord]:
        return self._get("turns", session_id, turn_id)

    async def get_turns(self, session_id: str) -> List[TurnRecord]:
        return self._get_all("turns", session_id)

    async def put_artifact(self, record: ArtifactRecord) -> None:
        self._put("artifacts", record.artifact_id, record)

    async def get_artifact(self, session_id: str, artifact_id: str) -> Optional[ArtifactRecord]:
        return self._get("artifacts", session_id, artifact_id)

    async def get_artifacts(self, session_id: str) -> List[ArtifactRecord]:
        return self._get_all("artifacts", session_id)

    async def put_cluster(self, record: ClusterRecord) -> None:
        self._put("clusters", record.cluster_id, record)

    async def get_cluster(self, session_id: str, cluster_id: str) -> Optional[ClusterRecord]:
        return self._get("clusters", session_id, cluster_id)

    async def get_clusters(self, session_id: str) -> List[ClusterRecord]:
        return self._get_all("clusters", session_id)

    async def put_edge(self, record: EdgeRecord) -> None:
        with self._transaction() as conn:
            next_id = conn.execute("SELECT COALESCE(MAX(item_id) + 1, 0) FROM edges "
                                   "WHERE session_id=?", (record.session_id,)).fetchone()[0]
            self._upsert(conn, "edges", record.session_id, next_id, record)
            self._bump(conn, record.session_id)

    async def get_edges(self, session_id: str) -> List[EdgeRecord]:
        return self._get_all("edges", session_id)

    async def delete_session(self, session_id: str) -> None:
        with self._transaction() as conn:
            for table in (*_ITEM_TABLES, "sessions"):
                conn.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))

    async def list_sessions(self) -> List[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute(
                "SELECT session_id FROM sessions ORDER BY session_id")]

    async def close(self) -> None:
        self._conn.close()
