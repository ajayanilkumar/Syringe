"""Convert a live ``Syringe`` graph to storage records and back.

Records share the graph's numpy embeddings instead of copying them to lists, so
treat the records of a live graph as read-only.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import fields
from typing import Any, List, Optional

import numpy as np

from ..core.edges import Edge, EdgeType
from ..core.messages import Message
from ..core.types import ArtifactNode, ArtifactType, ToolCallRecord, TopicCluster, TurnNode
from .records import (
    ArtifactRecord,
    ClusterRecord,
    EdgeRecord,
    MessageDTO,
    SessionRecords,
    ToolCallRecordDTO,
    TurnRecord,
)


def describe_embedding_model(model: Any) -> str:
    """Identify a model closely enough to tell whether its vectors are comparable."""
    settings = [f"{name}={getattr(model, name)}"
                for name in ("model", "output_dim", "dim", "seed")
                if isinstance(getattr(model, name, None), (str, int))]
    return f"{type(model).__name__}({', '.join(settings)})"


def _json_safe(value: Any) -> Any:
    """Copy ``value``, replacing anything JSON can't hold with its text form."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _copy(source: Any, target: type, **overrides: Any) -> Any:
    """Build ``target`` from ``source``'s same-named fields, plus ``overrides``."""
    values = {f.name: getattr(source, f.name) for f in fields(target)
              if f.name not in overrides and hasattr(source, f.name)}
    return target(**values, **overrides)


def _messages_to_records(messages: Optional[List[Any]]) -> Optional[List[MessageDTO]]:
    if messages is None:
        return None
    return [_copy(m, MessageDTO, tool_calls=_json_safe(m.tool_calls),
                  metadata=_json_safe(m.metadata)) for m in messages]


def _messages_from_records(messages: Optional[List[MessageDTO]]) -> Optional[List[Message]]:
    return None if messages is None else [_copy(m, Message) for m in messages]


def _artifact_to_record(artifact: ArtifactNode, session_id: str) -> ArtifactRecord:
    try:
        content = json.dumps(artifact.raw_content)
    except (TypeError, ValueError):
        content = None      # e.g. a DataFrame; compact_repr stands in on reload
        warnings.warn(
            f"{type(artifact.raw_content).__name__} output of {artifact.tool_name!r} can't "
            "be saved as JSON; after a reload only its short summary is available",
            stacklevel=2)
    return _copy(artifact, ArtifactRecord, session_id=session_id,
                 artifact_type=artifact.artifact_type.value,
                 tool_params=_json_safe(artifact.tool_params),
                 schema=_json_safe(artifact.schema),
                 row_count=_json_safe(artifact.row_count), inline_content=content)


def graph_to_records(sg: Any) -> SessionRecords:
    sid = sg.session_id
    return SessionRecords(
        session_id=sid,
        protocol=type(sg.protocol).__name__,
        embedding_model=describe_embedding_model(sg.embedding_model),
        turn_counter=sg._turn_counter,
        revision=sg._revision,
        system_messages=_messages_to_records(sg.system_messages),
        pending_messages=_messages_to_records(sg._observe_buffer),
        turns=[_copy(t, TurnRecord, session_id=sid,
                     messages=_messages_to_records(t.messages),
                     tool_calls=[_copy(c, ToolCallRecordDTO, parameters=_json_safe(c.parameters))
                                 for c in t.tool_calls])
               for t in sg.turns.values()],
        artifacts=[_artifact_to_record(a, sid) for a in sg.artifacts.values()],
        clusters=[_copy(c, ClusterRecord, session_id=sid) for c in sg.clusters.values()],
        edges=[EdgeRecord(session_id=sid, edge_type=e.edge_type.value, src_id=e.source_id,
                          dst_id=e.target_id, weight=e.weight, metadata=_json_safe(e.metadata))
               for e in sg.edges],
    )


def _artifact_from_record(record: ArtifactRecord) -> ArtifactNode:
    content = (record.compact_repr if record.inline_content is None
               else json.loads(record.inline_content))
    return _copy(record, ArtifactNode, raw_content=content,
                 artifact_type=ArtifactType(record.artifact_type))


def restore_graph(sg: Any, records: SessionRecords) -> None:
    """Fill ``sg``, a newly built graph, with a saved session."""
    sg._turn_counter = records.turn_counter
    sg._revision = records.revision
    sg.system_messages = _messages_from_records(records.system_messages)
    sg._observe_buffer = _messages_from_records(records.pending_messages)
    sg.turns = {t.turn_id: _copy(t, TurnNode, messages=_messages_from_records(t.messages),
                                 tool_calls=[_copy(c, ToolCallRecord) for c in t.tool_calls])
                for t in records.turns}
    sg.artifacts = {a.artifact_id: _artifact_from_record(a) for a in records.artifacts}
    sg.clusters = {c.cluster_id: _copy(c, TopicCluster) for c in records.clusters}
    sg.edges = [Edge(e.src_id, e.dst_id, EdgeType(e.edge_type), e.weight, e.metadata)
                for e in records.edges]
