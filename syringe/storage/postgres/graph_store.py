"""Postgres-backed GraphStore — durable, long-term session storage.

Uses ``asyncpg`` directly (no ORM): the schema is simple, one row per
turn/artifact/cluster/edge, and an ORM would add a dependency and an
indirection layer for no real benefit here. Requires ``asyncpg`` (optional
dependency, imported lazily so importing ``syringe.storage`` doesn't require
Postgres at all — same lazy-import convention as the Gemini/OpenAI providers).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from ..interfaces import GraphStore
from ..records import ArtifactRecord, ClusterRecord, EdgeRecord, ToolCallRecordDTO, TurnRecord

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _jloads(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (dict, list)):
        return v
    return json.loads(v)


class PostgresGraphStore(GraphStore):
    """``asyncpg``-backed durable store. Construct with a DSN or an existing
    pool; call ``await ensure_schema()`` once (idempotent — safe to call on
    every process start) before use.

    Example::

        store = PostgresGraphStore(dsn="postgresql://user:pass@host/db")
        await store.ensure_schema()
        await store.put_turn(record)
    """

    def __init__(self, dsn: Optional[str] = None, pool: Optional["Any"] = None,
                min_size: int = 1, max_size: int = 10):
        if dsn is None and pool is None:
            raise ValueError("PostgresGraphStore needs dsn= or an existing pool=")
        self._dsn = dsn
        self._pool = pool
        self._min_size = min_size
        self._max_size = max_size

    async def _get_pool(self):
        if self._pool is None:
            import asyncpg
            self._pool = await asyncpg.create_pool(
                self._dsn, min_size=self._min_size, max_size=self._max_size)
        return self._pool

    async def ensure_schema(self) -> None:
        """Create tables/indexes if they don't exist. Idempotent (IF NOT
        EXISTS everywhere) — safe to call on every app startup."""
        pool = await self._get_pool()
        ddl = _SCHEMA_PATH.read_text()
        async with pool.acquire() as conn:
            await conn.execute(ddl)

    # -- turns ------------------------------------------------------------ #
    async def put_turn(self, record: TurnRecord) -> None:
        pool = await self._get_pool()
        tool_calls = [
            {"tool_name": tc.tool_name, "parameters": tc.parameters,
             "result_summary": tc.result_summary, "artifact_id": tc.artifact_id,
             "execution_time_ms": tc.execution_time_ms, "success": tc.success,
             "error_message": tc.error_message}
            for tc in record.tool_calls
        ]
        messages = None
        if record.messages is not None:
            messages = [
                {"role": m.role, "content": m.content, "name": m.name,
                 "tool_call_id": m.tool_call_id, "tool_calls": m.tool_calls,
                 "metadata": m.metadata}
                for m in record.messages
            ]
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO syringe_turns (
                    session_id, turn_id, user_query, resolved_text,
                    user_query_embedding, enriched_key_embedding, tool_calls,
                    artifact_ids, agent_response, turn_summary, intent_tags,
                    "references", referenced_artifact_ids, cluster_id,
                    prev_turn_id, next_turn_id, entities, keyphrases, facts,
                    resources, created_at, event_date, token_count, messages
                ) VALUES (
                    $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,
                    $17,$18,$19,$20,$21,$22,$23,$24
                )
                ON CONFLICT (session_id, turn_id) DO UPDATE SET
                    user_query=$3, resolved_text=$4, user_query_embedding=$5,
                    enriched_key_embedding=$6, tool_calls=$7, artifact_ids=$8,
                    agent_response=$9, turn_summary=$10, intent_tags=$11,
                    "references"=$12, referenced_artifact_ids=$13, cluster_id=$14,
                    prev_turn_id=$15, next_turn_id=$16, entities=$17,
                    keyphrases=$18, facts=$19, resources=$20, event_date=$22,
                    token_count=$23, messages=$24
                """,
                record.session_id, record.turn_id, record.user_query, record.resolved_text,
                record.user_query_embedding, record.enriched_key_embedding,
                json.dumps(tool_calls), json.dumps(record.artifact_ids),
                record.agent_response, record.turn_summary, json.dumps(record.intent_tags),
                json.dumps(record.references), json.dumps(record.referenced_artifact_ids),
                record.cluster_id, record.prev_turn_id, record.next_turn_id,
                json.dumps(record.entities), json.dumps(record.keyphrases),
                json.dumps(record.facts), json.dumps(record.resources),
                record.created_at, record.event_date, record.token_count,
                json.dumps(messages) if messages is not None else None,
            )

    def _row_to_turn(self, row) -> TurnRecord:
        tool_calls = [
            ToolCallRecordDTO(**tc) for tc in (_jloads(row["tool_calls"]) or [])
        ]
        raw_msgs = _jloads(row["messages"])
        messages = None
        if raw_msgs is not None:
            from ..records import MessageDTO
            messages = [MessageDTO(**m) for m in raw_msgs]
        return TurnRecord(
            session_id=row["session_id"], turn_id=row["turn_id"],
            user_query=row["user_query"], resolved_text=row["resolved_text"],
            user_query_embedding=list(row["user_query_embedding"]) if row["user_query_embedding"] else None,
            enriched_key_embedding=list(row["enriched_key_embedding"]) if row["enriched_key_embedding"] else None,
            tool_calls=tool_calls,
            artifact_ids=_jloads(row["artifact_ids"]) or [],
            agent_response=row["agent_response"], turn_summary=row["turn_summary"],
            intent_tags=_jloads(row["intent_tags"]) or [],
            references=_jloads(row["references"]) or [],
            referenced_artifact_ids=_jloads(row["referenced_artifact_ids"]) or [],
            cluster_id=row["cluster_id"], prev_turn_id=row["prev_turn_id"],
            next_turn_id=row["next_turn_id"], entities=_jloads(row["entities"]) or [],
            keyphrases=_jloads(row["keyphrases"]) or [], facts=_jloads(row["facts"]) or [],
            resources=_jloads(row["resources"]) or [], created_at=row["created_at"],
            event_date=row["event_date"], token_count=row["token_count"],
            messages=messages,
        )

    async def get_turn(self, session_id: str, turn_id: int) -> Optional[TurnRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM syringe_turns WHERE session_id=$1 AND turn_id=$2",
                session_id, turn_id)
        return self._row_to_turn(row) if row else None

    async def get_turns(self, session_id: str) -> List[TurnRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM syringe_turns WHERE session_id=$1", session_id)
        return [self._row_to_turn(r) for r in rows]

    # -- artifacts -------------------------------------------------------- #
    async def put_artifact(self, record: ArtifactRecord) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO syringe_artifacts (
                    session_id, artifact_id, turn_id, tool_name, tool_params,
                    artifact_type, compact_repr, schema, row_count,
                    content_hash, created_at, derived_from, blob_ref, inline_content
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                ON CONFLICT (session_id, artifact_id) DO UPDATE SET
                    turn_id=$3, tool_name=$4, tool_params=$5, artifact_type=$6,
                    compact_repr=$7, schema=$8, row_count=$9, content_hash=$10,
                    derived_from=$12, blob_ref=$13, inline_content=$14
                """,
                record.session_id, record.artifact_id, record.turn_id, record.tool_name,
                json.dumps(record.tool_params), record.artifact_type, record.compact_repr,
                json.dumps(record.schema) if record.schema is not None else None,
                record.row_count, record.content_hash, record.created_at,
                json.dumps(record.derived_from) if record.derived_from is not None else None,
                record.blob_ref, record.inline_content,
            )

    def _row_to_artifact(self, row) -> ArtifactRecord:
        return ArtifactRecord(
            session_id=row["session_id"], artifact_id=row["artifact_id"],
            turn_id=row["turn_id"], tool_name=row["tool_name"],
            tool_params=_jloads(row["tool_params"]) or {},
            artifact_type=row["artifact_type"], compact_repr=row["compact_repr"],
            schema=_jloads(row["schema"]), row_count=row["row_count"],
            content_hash=row["content_hash"], created_at=row["created_at"],
            derived_from=_jloads(row["derived_from"]),
            blob_ref=row["blob_ref"], inline_content=row["inline_content"],
        )

    async def get_artifact(self, session_id: str, artifact_id: str) -> Optional[ArtifactRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM syringe_artifacts WHERE session_id=$1 AND artifact_id=$2",
                session_id, artifact_id)
        return self._row_to_artifact(row) if row else None

    async def get_artifacts(self, session_id: str) -> List[ArtifactRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM syringe_artifacts WHERE session_id=$1", session_id)
        return [self._row_to_artifact(r) for r in rows]

    # -- clusters ----------------------------------------------------------- #
    async def put_cluster(self, record: ClusterRecord) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO syringe_clusters (
                    session_id, cluster_id, label, turn_ids, centroid, summary,
                    key_artifact_ids, last_updated, turn_count, importance_score
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                ON CONFLICT (session_id, cluster_id) DO UPDATE SET
                    label=$3, turn_ids=$4, centroid=$5, summary=$6,
                    key_artifact_ids=$7, last_updated=$8, turn_count=$9,
                    importance_score=$10
                """,
                record.session_id, record.cluster_id, record.label,
                json.dumps(record.turn_ids), record.centroid, record.summary,
                json.dumps(record.key_artifact_ids), record.last_updated,
                record.turn_count, record.importance_score,
            )

    def _row_to_cluster(self, row) -> ClusterRecord:
        return ClusterRecord(
            session_id=row["session_id"], cluster_id=row["cluster_id"],
            label=row["label"], turn_ids=_jloads(row["turn_ids"]) or [],
            centroid=list(row["centroid"]) if row["centroid"] else None,
            summary=row["summary"], key_artifact_ids=_jloads(row["key_artifact_ids"]) or [],
            last_updated=row["last_updated"], turn_count=row["turn_count"],
            importance_score=row["importance_score"],
        )

    async def get_cluster(self, session_id: str, cluster_id: str) -> Optional[ClusterRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM syringe_clusters WHERE session_id=$1 AND cluster_id=$2",
                session_id, cluster_id)
        return self._row_to_cluster(row) if row else None

    async def get_clusters(self, session_id: str) -> List[ClusterRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM syringe_clusters WHERE session_id=$1", session_id)
        return [self._row_to_cluster(r) for r in rows]

    # -- edges ------------------------------------------------------------- #
    async def put_edge(self, record: EdgeRecord) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO syringe_edges (session_id, edge_type, src_id, dst_id, metadata)
                   VALUES ($1,$2,$3,$4,$5)""",
                record.session_id, record.edge_type, record.src_id, record.dst_id,
                json.dumps(record.metadata),
            )

    async def get_edges(self, session_id: str) -> List[EdgeRecord]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM syringe_edges WHERE session_id=$1", session_id)
        return [
            EdgeRecord(session_id=r["session_id"], edge_type=r["edge_type"],
                      src_id=r["src_id"], dst_id=r["dst_id"],
                      metadata=_jloads(r["metadata"]) or {})
            for r in rows
        ]

    # -- lifecycle ----------------------------------------------------------- #
    async def delete_session(self, session_id: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                for table in ("syringe_turns", "syringe_artifacts",
                              "syringe_clusters", "syringe_edges"):
                    await conn.execute(
                        f"DELETE FROM {table} WHERE session_id=$1", session_id)

    async def list_sessions(self) -> List[str]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT DISTINCT session_id FROM syringe_turns "
                "UNION SELECT DISTINCT session_id FROM syringe_artifacts "
                "UNION SELECT DISTINCT session_id FROM syringe_clusters")
        return sorted({r["session_id"] for r in rows})

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
