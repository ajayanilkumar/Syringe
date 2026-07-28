"""Serialize / deserialize a Syringe session to a JSON-able dict.

Note: artifact ``raw_content`` may be an arbitrary object (e.g. a DataFrame).
By default we keep the live object in-memory; for JSON export the caller can
pass ``drop_raw=True`` to replace it with its compact repr. Embeddings are
stored as plain lists.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.edges import Edge, EdgeType
from ..core.types import (
    ArtifactNode,
    ArtifactType,
    ToolCallRecord,
    TopicCluster,
    TurnNode,
)


def _emb(x) -> Optional[List[float]]:
    return None if x is None else np.asarray(x).tolist()


def _arr(x) -> Optional[np.ndarray]:
    return None if x is None else np.asarray(x, dtype=np.float32)


def serialize_state(sg, drop_raw: bool = False) -> Dict[str, Any]:
    artifacts = {}
    for aid, a in sg.artifacts.items():
        artifacts[aid] = {
            "artifact_id": a.artifact_id,
            "turn_id": a.turn_id,
            "tool_name": a.tool_name,
            "tool_params": a.tool_params,
            "artifact_type": a.artifact_type.value,
            "raw_content": a.compact_repr if drop_raw else a.raw_content,
            "raw_dropped": drop_raw,
            "schema": a.schema,
            "row_count": a.row_count,
            "content_hash": a.content_hash,
            "compact_repr": a.compact_repr,
            "derived_from": a.derived_from,
            "created_at": a.created_at.isoformat(),
        }

    turns = {}
    for tid, t in sg.turns.items():
        turns[str(tid)] = {
            "turn_id": t.turn_id,
            "user_query": t.user_query,
            "resolved_text": t.resolved_text,
            "entities": t.entities,
            "keyphrases": t.keyphrases,
            "resources": t.resources,
            "user_query_embedding": _emb(t.user_query_embedding),
            # The enriched key (turn + entities + keyphrases + facts) is the
            # PRIMARY vector the turn selector matches against; user_query_embedding
            # is only its fallback. Omitting it made a reloaded graph silently
            # retrieve on the weaker signal.
            "enriched_key_embedding": _emb(t.enriched_key_embedding),
            "event_date": t.event_date,
            "tool_calls": [vars(tc) for tc in t.tool_calls],
            "artifact_ids": t.artifact_ids,
            "agent_response": t.agent_response,
            "turn_summary": t.turn_summary,
            "intent_tags": t.intent_tags,
            "references": t.references,
            "referenced_artifact_ids": t.referenced_artifact_ids,
            "cluster_id": t.cluster_id,
            "token_count": t.token_count,
            "created_at": t.created_at.isoformat(),
        }

    clusters = {}
    for cid, c in sg.clusters.items():
        clusters[cid] = {
            "cluster_id": c.cluster_id,
            "label": c.label,
            "turn_ids": c.turn_ids,
            "centroid": _emb(c.centroid),
            "summary": c.summary,
            "keywords": list(getattr(c, "keywords", []) or []),
            "key_artifact_ids": c.key_artifact_ids,
            "turn_count": c.turn_count,
            "importance_score": c.importance_score,
            "last_updated": c.last_updated.isoformat(),
        }

    edges = [
        {"source_id": e.source_id, "target_id": e.target_id,
         "edge_type": e.edge_type.value, "weight": e.weight, "metadata": e.metadata}
        for e in sg.edges
    ]

    return {
        "version": 1,
        "turn_counter": sg._turn_counter,
        "artifacts": artifacts,
        "turns": turns,
        "clusters": clusters,
        "edges": edges,
    }


def deserialize_state(cls, state, protocol, embedding_model, config, llm):
    sg = cls(protocol=protocol, embedding_model=embedding_model, config=config, llm=llm)
    sg._turn_counter = state.get("turn_counter", 0)

    for aid, d in state.get("artifacts", {}).items():
        art = ArtifactNode(
            artifact_id=d["artifact_id"],
            turn_id=d["turn_id"],
            tool_name=d["tool_name"],
            tool_params=d["tool_params"],
            artifact_type=ArtifactType(d["artifact_type"]),
            raw_content=d["raw_content"],
            schema=d.get("schema"),
            row_count=d.get("row_count"),
            content_hash=d.get("content_hash", ""),
            compact_repr=d.get("compact_repr", ""),
            derived_from=d.get("derived_from"),
            created_at=datetime.fromisoformat(d["created_at"]),
        )
        sg.artifacts[aid] = art

    for tid, d in state.get("turns", {}).items():
        turn = TurnNode(
            turn_id=d["turn_id"],
            user_query=d["user_query"],
            resolved_text=d.get("resolved_text", ""),
            entities=d.get("entities", []),
            keyphrases=d.get("keyphrases", []),
            resources=d.get("resources", []),
            user_query_embedding=_arr(d.get("user_query_embedding")),
            enriched_key_embedding=_arr(d.get("enriched_key_embedding")),
            event_date=d.get("event_date"),
            tool_calls=[ToolCallRecord(**tc) for tc in d.get("tool_calls", [])],
            artifact_ids=d.get("artifact_ids", []),
            agent_response=d.get("agent_response", ""),
            turn_summary=d.get("turn_summary", ""),
            intent_tags=d.get("intent_tags", []),
            references=d.get("references", []),
            referenced_artifact_ids=d.get("referenced_artifact_ids", []),
            cluster_id=d.get("cluster_id"),
            token_count=d.get("token_count", 0),
            created_at=datetime.fromisoformat(d["created_at"]),
        )
        sg.turns[turn.turn_id] = turn

    for cid, d in state.get("clusters", {}).items():
        cluster = TopicCluster(
            cluster_id=d["cluster_id"],
            label=d["label"],
            turn_ids=d.get("turn_ids", []),
            centroid=_arr(d.get("centroid")),
            summary=d.get("summary", ""),
            keywords=d.get("keywords", []),
            key_artifact_ids=d.get("key_artifact_ids", []),
            turn_count=d.get("turn_count", 0),
            importance_score=d.get("importance_score", 1.0),
            last_updated=datetime.fromisoformat(d["last_updated"]),
        )
        sg.clusters[cid] = cluster

    # Older states predate cluster keywords; recompute rather than route without
    # them. Deterministic and free — entities/keyphrases are already on the turns.
    for cluster in sg.clusters.values():
        if not getattr(cluster, "keywords", None):
            sg._refresh_cluster_keywords(cluster)

    for e in state.get("edges", []):
        sg.edges.append(Edge(
            source_id=e["source_id"],
            target_id=e["target_id"],
            edge_type=EdgeType(e["edge_type"]),
            weight=e.get("weight", 1.0),
            metadata=e.get("metadata", {}),
        ))

    return sg
