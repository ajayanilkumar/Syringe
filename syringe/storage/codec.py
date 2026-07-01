"""JSON (de)serialization for storage records — shared by any backend that
needs a wire format (Redis today; useful for a future HTTP/gRPC adapter too).
Postgres uses asyncpg's native row mapping instead (see postgres/graph_store.py)
and does not need this module.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, Type, TypeVar

from .records import ArtifactRecord, ClusterRecord, EdgeRecord, MessageDTO, ToolCallRecordDTO, TurnRecord

T = TypeVar("T")


def _default(o: Any):
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(f"not JSON serializable: {type(o)}")


def to_json(record: Any) -> str:
    return json.dumps(asdict(record), default=_default)


def _parse_dt(v: Any) -> datetime:
    return v if isinstance(v, datetime) else datetime.fromisoformat(v)


def turn_from_json(s: str) -> TurnRecord:
    d: Dict[str, Any] = json.loads(s)
    d["created_at"] = _parse_dt(d["created_at"])
    d["tool_calls"] = [ToolCallRecordDTO(**tc) for tc in d.get("tool_calls", [])]
    if d.get("messages") is not None:
        d["messages"] = [MessageDTO(**m) for m in d["messages"]]
    return TurnRecord(**d)


def artifact_from_json(s: str) -> ArtifactRecord:
    d: Dict[str, Any] = json.loads(s)
    d["created_at"] = _parse_dt(d["created_at"])
    return ArtifactRecord(**d)


def cluster_from_json(s: str) -> ClusterRecord:
    d: Dict[str, Any] = json.loads(s)
    d["last_updated"] = _parse_dt(d["last_updated"])
    return ClusterRecord(**d)


def edge_from_json(s: str) -> EdgeRecord:
    return EdgeRecord(**json.loads(s))
