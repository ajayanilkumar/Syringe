"""Storage-layer record shapes.

These are deliberately SEPARATE from ``syringe.core.types`` (TurnNode,
ArtifactNode, TopicCluster) rather than reusing those dataclasses directly, for
two reasons:

1. The in-memory dataclasses carry live numpy arrays and arbitrary Python
   objects (``raw_content``) that aren't wire-safe. Records here are the
   normalized, backend-agnostic shape every adapter (Postgres row, Redis hash,
   pgvector row) actually persists — plain types, explicit embedding vectors as
   ``List[float]``, explicit foreign keys as strings/ints.
2. The existing ``syringe/utils/serialization.py`` snapshot format silently
   drops ``TurnNode.enriched_key_embedding`` and ``TurnNode.messages`` (verified
   against the current code). This module is the fix: both are first-class
   fields on ``TurnRecord`` from the start, so no adapter built on top of it can
   reintroduce that gap.

Every record is scoped by ``session_id`` — the natural tenant/partition key
(Syringe.session_id already exists on SessionGraph as of the observability
layer). Adapters MUST filter/key by session_id; nothing here assumes a single
global namespace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class ToolCallRecordDTO:
    tool_name: str
    parameters: Dict[str, Any]
    result_summary: str = ""
    artifact_id: Optional[str] = None
    execution_time_ms: int = 0
    success: bool = True
    error_message: Optional[str] = None


@dataclass
class MessageDTO:
    """Wire-safe shape of ``syringe.core.messages.Message`` (role/content/
    metadata/tool fields) — persists ``TurnNode.messages``, the source-of-truth
    exchange that today's serialize_state() drops entirely."""

    role: str
    content: str = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnRecord:
    """Tier 2 — wire-safe TurnNode. ``session_id`` is the partition key every
    adapter must filter/key by."""

    session_id: str
    turn_id: int
    user_query: str
    resolved_text: str = ""
    user_query_embedding: Optional[List[float]] = None
    # Preferred embedding at retrieval time (embed(turn + facts + entities)).
    # Persisted explicitly — dropped by the legacy serializer today.
    enriched_key_embedding: Optional[List[float]] = None
    tool_calls: List[ToolCallRecordDTO] = field(default_factory=list)
    artifact_ids: List[str] = field(default_factory=list)
    agent_response: str = ""
    turn_summary: str = ""
    intent_tags: List[str] = field(default_factory=list)
    references: List[int] = field(default_factory=list)
    referenced_artifact_ids: List[str] = field(default_factory=list)
    cluster_id: Optional[str] = None
    prev_turn_id: Optional[int] = None
    next_turn_id: Optional[int] = None
    entities: List[str] = field(default_factory=list)
    keyphrases: List[str] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)
    # One per fact. Kept by the SQLite store only; Postgres has no column for it yet.
    fact_embeddings: Optional[List[List[float]]] = None
    resources: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    event_date: Optional[str] = None
    token_count: int = 0
    # Source-of-truth exchange — persisted explicitly (see module docstring).
    messages: Optional[List[MessageDTO]] = None


@dataclass
class ArtifactRecord:
    """Tier 3 — wire-safe ArtifactNode.

    ``raw_content`` is intentionally OMITTED here: large/arbitrary tool
    outputs are the BlobStore's job (see blob.py), not the GraphStore's. A
    GraphStore record carries ``blob_ref`` (opaque key into a BlobStore) plus
    the always-inline ``compact_repr`` fallback that's actually read on the hot
    retrieval path. This mirrors the existing hot/cold split already visible in
    ArtifactNode (compact_repr read every draw; raw_content read rarely)."""

    session_id: str
    artifact_id: str
    turn_id: int
    tool_name: str
    tool_params: Dict[str, Any]
    artifact_type: str                 # ArtifactType.value
    compact_repr: str = ""
    schema: Optional[Dict[str, Any]] = None
    row_count: Optional[int] = None
    content_hash: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    derived_from: Optional[List[str]] = None
    blob_ref: Optional[str] = None     # opaque BlobStore key for raw_content, if offloaded
    inline_content: Optional[str] = None  # raw_content kept inline when small enough


@dataclass
class ClusterRecord:
    """Tier 1 — wire-safe TopicCluster."""

    session_id: str
    cluster_id: str
    label: str
    turn_ids: List[int] = field(default_factory=list)
    centroid: Optional[List[float]] = None
    summary: str = ""
    key_artifact_ids: List[str] = field(default_factory=list)
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    turn_count: int = 0
    importance_score: float = 1.0
    keywords: List[str] = field(default_factory=list)     # not in Postgres yet


@dataclass
class EdgeRecord:
    session_id: str
    edge_type: str
    src_id: str
    dst_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0                                   # not in Postgres yet


@dataclass
class SessionRecords:
    """Everything needed to rebuild one live ``Syringe`` graph."""

    session_id: str
    protocol: str                  # identify the setup the session was built
    embedding_model: str           # with, so a reload can refuse a mismatch
    turn_counter: int = 0
    revision: int = 0              # the saved version these records came from
    system_messages: List[MessageDTO] = field(default_factory=list)
    pending_messages: List[MessageDTO] = field(default_factory=list)  # observe() buffer
    turns: List[TurnRecord] = field(default_factory=list)
    artifacts: List[ArtifactRecord] = field(default_factory=list)
    clusters: List[ClusterRecord] = field(default_factory=list)
    edges: List[EdgeRecord] = field(default_factory=list)


@dataclass
class VectorHit:
    """One kNN result from a VectorIndex query."""

    ref_id: str          # turn_id (as str) or cluster_id
    score: float          # similarity (higher = closer; adapters normalize to this)
    kind: str = "turn"    # "turn" | "cluster"
