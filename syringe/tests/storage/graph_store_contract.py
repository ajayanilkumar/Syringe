"""Shared GraphStore contract: the same behavioral assertions run against
every backend (InMemory, SQLite, Postgres, Redis) so a passing suite means all
actually implement the same semantics, not just their own idea of it.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from syringe.storage.records import (
    ArtifactRecord, ClusterRecord, EdgeRecord, MessageDTO, ToolCallRecordDTO, TurnRecord,
)


async def _reset(store, *session_ids: str) -> None:
    """Clear sessions a check will touch, so re-running against a PERSISTENT DB
    (e.g. a reused Postgres) doesn't accumulate append-only rows (edges) or see
    stale turns. A no-op cost against a fresh testcontainers DB."""
    for sid in session_ids:
        await store.delete_session(sid)


def _turn(session_id: str, turn_id: int, **overrides) -> TurnRecord:
    base = dict(
        session_id=session_id, turn_id=turn_id,
        user_query=f"query {turn_id}", resolved_text=f"resolved {turn_id}",
        user_query_embedding=[0.1, 0.2, 0.3],
        enriched_key_embedding=[0.4, 0.5, 0.6],
        tool_calls=[ToolCallRecordDTO(tool_name="sql_exec", parameters={"q": "SELECT 1"},
                                      result_summary="ok", artifact_id="art_1")],
        artifact_ids=["art_1"], agent_response="done", turn_summary="summary",
        intent_tags=["analysis"], references=[turn_id - 1] if turn_id > 0 else [],
        referenced_artifact_ids=["art_0"], cluster_id="clu_1",
        prev_turn_id=turn_id - 1 if turn_id > 0 else None, next_turn_id=None,
        entities=["Alice"], keyphrases=["revenue"], facts=["fact1"],
        resources=["db:sales"], created_at=datetime.now(timezone.utc),
        event_date="7 May 2023", token_count=42,
        messages=[
            MessageDTO(role="user", content="hi", metadata={"event_date": "7 May 2023"}),
            MessageDTO(role="assistant", content="hello"),
        ],
    )
    base.update(overrides)
    return TurnRecord(**base)


async def check_turn_roundtrip(store) -> None:
    sid = "ses_contract_turn"
    t = _turn(sid, 1)
    await store.put_turn(t)
    got = await store.get_turn(sid, 1)
    assert got is not None
    assert got.session_id == sid and got.turn_id == 1
    assert got.user_query == "query 1"
    # The two gaps the legacy serializer dropped — must round-trip here.
    assert got.enriched_key_embedding == pytest.approx([0.4, 0.5, 0.6])  # float32 is fine
    assert got.messages is not None and len(got.messages) == 2
    assert got.messages[0].role == "user" and got.messages[0].content == "hi"
    assert got.messages[0].metadata.get("event_date") == "7 May 2023"
    assert got.tool_calls[0].tool_name == "sql_exec"
    assert got.tool_calls[0].artifact_id == "art_1"


async def check_turn_upsert_overwrites(store) -> None:
    sid = "ses_contract_upsert"
    await _reset(store, sid)
    await store.put_turn(_turn(sid, 1, user_query="v1"))
    await store.put_turn(_turn(sid, 1, user_query="v2"))
    got = await store.get_turn(sid, 1)
    assert got.user_query == "v2"
    all_turns = await store.get_turns(sid)
    assert len(all_turns) == 1  # upsert, not append


async def check_missing_turn_returns_none(store) -> None:
    sid = "ses_contract_missing"
    assert await store.get_turn(sid, 999) is None


async def check_get_turns_scoped_by_session(store) -> None:
    a, b = "ses_contract_scope_a", "ses_contract_scope_b"
    await _reset(store, a, b)
    await store.put_turn(_turn(a, 1))
    await store.put_turn(_turn(a, 2))
    await store.put_turn(_turn(b, 1))
    turns_a = await store.get_turns(a)
    turns_b = await store.get_turns(b)
    assert {t.turn_id for t in turns_a} == {1, 2}
    assert {t.turn_id for t in turns_b} == {1}
    assert all(t.session_id == a for t in turns_a)


async def check_artifact_roundtrip(store) -> None:
    sid = "ses_contract_artifact"
    await _reset(store, sid)
    a = ArtifactRecord(
        session_id=sid, artifact_id="art_1", turn_id=1, tool_name="sql_exec",
        tool_params={"query": "SELECT 1"}, artifact_type="dataframe",
        compact_repr="DataFrame(2x3)", schema={"columns": ["a", "b"]},
        row_count=2, content_hash="abc123",
        created_at=datetime.now(timezone.utc), derived_from=["art_0"],
        blob_ref="file:///tmp/x.bin", inline_content=None,
    )
    await store.put_artifact(a)
    got = await store.get_artifact(sid, "art_1")
    assert got is not None
    assert got.compact_repr == "DataFrame(2x3)"
    assert got.schema == {"columns": ["a", "b"]}
    assert got.derived_from == ["art_0"]
    assert got.blob_ref == "file:///tmp/x.bin"

    arts = await store.get_artifacts(sid)
    assert len(arts) == 1


async def check_cluster_roundtrip(store) -> None:
    sid = "ses_contract_cluster"
    await _reset(store, sid)
    c = ClusterRecord(
        session_id=sid, cluster_id="clu_1", label="Sales analysis",
        turn_ids=[1, 2, 3], centroid=[0.1, 0.2, 0.3], summary="talked about sales",
        key_artifact_ids=["art_1"], last_updated=datetime.now(timezone.utc),
        turn_count=3, importance_score=0.9,
    )
    await store.put_cluster(c)
    got = await store.get_cluster(sid, "clu_1")
    assert got is not None
    assert got.turn_ids == [1, 2, 3]
    assert got.centroid == pytest.approx([0.1, 0.2, 0.3])

    clusters = await store.get_clusters(sid)
    assert len(clusters) == 1


async def check_edge_append_and_list(store) -> None:
    sid = "ses_contract_edges"
    await _reset(store, sid)  # edges are append-only; clear before asserting count
    await store.put_edge(EdgeRecord(session_id=sid, edge_type="turn_to_artifact",
                                    src_id="1", dst_id="art_1"))
    await store.put_edge(EdgeRecord(session_id=sid, edge_type="cluster_to_turn",
                                    src_id="clu_1", dst_id="1"))
    edges = await store.get_edges(sid)
    assert len(edges) == 2
    assert {e.edge_type for e in edges} == {"turn_to_artifact", "cluster_to_turn"}


async def check_delete_session_removes_everything(store) -> None:
    sid = "ses_contract_delete"
    await store.put_turn(_turn(sid, 1))
    await store.put_artifact(ArtifactRecord(
        session_id=sid, artifact_id="art_1", turn_id=1, tool_name="x",
        tool_params={}, artifact_type="raw_text"))
    await store.put_cluster(ClusterRecord(session_id=sid, cluster_id="clu_1", label="x"))
    await store.put_edge(EdgeRecord(session_id=sid, edge_type="e", src_id="1", dst_id="2"))

    await store.delete_session(sid)

    assert await store.get_turns(sid) == []
    assert await store.get_artifacts(sid) == []
    assert await store.get_clusters(sid) == []
    assert await store.get_edges(sid) == []


async def check_delete_session_does_not_affect_others(store) -> None:
    a, b = "ses_contract_isolate_a", "ses_contract_isolate_b"
    await store.put_turn(_turn(a, 1))
    await store.put_turn(_turn(b, 1))
    await store.delete_session(a)
    assert await store.get_turns(a) == []
    assert len(await store.get_turns(b)) == 1


async def check_list_sessions_includes_written_sessions(store) -> None:
    sid = "ses_contract_list_unique_9f3c"
    await store.put_turn(_turn(sid, 1))
    sessions = await store.list_sessions()
    assert sid in sessions


ALL_CHECKS = [
    check_turn_roundtrip,
    check_turn_upsert_overwrites,
    check_missing_turn_returns_none,
    check_get_turns_scoped_by_session,
    check_artifact_roundtrip,
    check_cluster_roundtrip,
    check_edge_append_and_list,
    check_delete_session_removes_everything,
    check_delete_session_does_not_affect_others,
    check_list_sessions_includes_written_sessions,
]
