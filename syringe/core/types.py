"""Core data structures for Syringe's three-tier session memory.

Tier 3 -> ArtifactNode (raw tool outputs)
Tier 2 -> TurnNode    (tool-execution metadata)
Tier 1 -> TopicCluster (rolling topical summaries)

The output of ``Syringe.draw()`` is a ``Dose`` (the assembled context).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set
from uuid import uuid4

import numpy as np


class ArtifactType(Enum):
    DATAFRAME = "dataframe"
    SQL_QUERY = "sql_query"
    CODE_OUTPUT = "code_output"
    DOCUMENT = "document"
    IMAGE = "image"
    JSON_DATA = "json_data"
    PLOT = "plot"
    RAW_TEXT = "raw_text"


@dataclass
class ArtifactNode:
    """Tier 3: a raw tool output with schema and a compact fallback repr."""

    artifact_id: str
    turn_id: int
    tool_name: str
    tool_params: Dict[str, Any]
    artifact_type: ArtifactType
    raw_content: Any
    schema: Optional[Dict] = None
    row_count: Optional[int] = None
    content_hash: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    compact_repr: str = ""
    derived_from: Optional[List[str]] = None

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = self._compute_hash()
        if not self.compact_repr:
            self.compact_repr = self._compute_compact_repr()

    @staticmethod
    def new_id(turn_id: int, tool_name: str) -> str:
        return f"art_{turn_id}_{tool_name}_{uuid4().hex[:6]}"

    def _compute_hash(self) -> str:
        try:
            content_str = str(self.raw_content)
            return hashlib.sha256(content_str.encode()).hexdigest()[:16]
        except Exception:
            return hashlib.sha256(str(id(self.raw_content)).encode()).hexdigest()[:16]

    def _compute_compact_repr(self) -> str:
        """Fallback compact repr. Domain protocols should override this."""
        if self.artifact_type == ArtifactType.DATAFRAME:
            cols = len((self.schema or {}).get("columns", []))
            return f"DataFrame({self.row_count}x{cols})"
        if self.artifact_type == ArtifactType.SQL_QUERY:
            sql = str(self.raw_content)
            return f"SQL: {sql[:200]}..." if len(sql) > 200 else f"SQL: {sql}"
        content_str = str(self.raw_content)
        return content_str[:300] + "..." if len(content_str) > 300 else content_str


@dataclass
class ToolCallRecord:
    tool_name: str
    parameters: Dict[str, Any]
    result_summary: str = ""
    artifact_id: Optional[str] = None
    execution_time_ms: int = 0
    success: bool = True
    error_message: Optional[str] = None


@dataclass
class TurnNode:
    """Tier 2: one conversational turn with its tool executions."""

    turn_id: int
    user_query: str
    # v4: self-contained paraphrase of user_query (ellipsis/pronouns resolved by
    # Stage A). This is what gets embedded + summarized; user_query stays verbatim.
    resolved_text: str = ""
    user_query_embedding: Optional[np.ndarray] = None
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    artifact_ids: List[str] = field(default_factory=list)
    agent_response: str = ""
    turn_summary: str = ""
    intent_tags: List[str] = field(default_factory=list)
    references: List[int] = field(default_factory=list)        # inter-cluster reference links (Win 1b)
    referenced_artifact_ids: List[str] = field(default_factory=list)
    cluster_id: Optional[str] = None
    # Linked-list spine (Win 1a): the linear conversation order, independent of and
    # robust to ANY clustering decision. prev/next always point to the chronological
    # neighbor turn (or None at the ends). Free, deterministic, never wrong.
    prev_turn_id: Optional[int] = None
    next_turn_id: Optional[int] = None
    # Per-turn retrieval metadata (Win 3): cheap features that give extra retrieval
    # pathways beyond the raw-query embedding. All optional / populated at ingest.
    entities: List[str] = field(default_factory=list)
    keyphrases: List[str] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)
    # One embedding per entry in `facts`, same order (extract_facts_llm + use_fact_links).
    # None (not []) when facts weren't extracted, so callers can distinguish
    # "extraction ran, found nothing" from "extraction never ran".
    fact_embeddings: Optional[List[np.ndarray]] = None
    # Named working-context handles the turn operates on (db ids, table names, api
    # namespaces, file paths, task ids), supplied by the protocol. Drives v4
    # resource-grounded clustering: a turn re-entering a resource an existing
    # cluster owns rejoins it across temporal gaps. Empty for pure conversation.
    resources: List[str] = field(default_factory=list)
    enriched_key_embedding: Optional[np.ndarray] = None        # embed(turn + facts + entities)
    created_at: datetime = field(default_factory=datetime.now)
    # Narrative/event date of the turn's CONTENT (e.g. the LoCoMo session date
    # "8 May 2023"), distinct from created_at (ingest wall-clock). Supplied at
    # ingest via the message metadata. Rendered inline at draw time so temporal
    # answers stay grounded even when the summarizer paraphrases away relative
    # references ("yesterday") — the renderer, not the LLM, owns this anchor.
    event_date: Optional[str] = None
    token_count: int = 0
    # The source-of-truth exchange (list[Message]) when ingested via the message
    # path; None for the legacy positional inject(). The derived fields above
    # (user_query/tool_calls/agent_response) are computed from this.
    messages: Optional[List[Any]] = None


@dataclass
class TopicCluster:
    """Tier 1: a dynamic semantic cluster of turns with a rolling summary."""

    cluster_id: str
    label: str
    turn_ids: List[int] = field(default_factory=list)
    centroid: Optional[np.ndarray] = None
    summary: str = ""
    # Lexical coverage of the WHOLE cluster: entities + keyphrases pooled from
    # every member turn, most frequent first. Shown to the router alongside the
    # summary.
    #
    # A summary describes a thread's dominant topic in a sentence or two, which
    # is what makes it a good routing signal — and also means a 13-turn cluster
    # cannot represent its minority content. Observed: a cluster summarised as
    # "a school event where one shared her personal transgender journey" also
    # contained "I've known these friends for 4 years", and a query about
    # friendship duration could not see it. Keywords carry that vocabulary
    # without restoring the key_data inventory that made summaries unroutable.
    #
    # Derived from data already extracted at ingest, so it costs no LLM call.
    keywords: List[str] = field(default_factory=list)
    key_artifact_ids: List[str] = field(default_factory=list)
    last_updated: datetime = field(default_factory=datetime.now)
    turn_count: int = 0
    importance_score: float = 1.0

    def update_centroid(self, new_embedding: np.ndarray):
        if self.centroid is None:
            self.centroid = new_embedding.copy()
        else:
            self.centroid = (
                self.centroid * self.turn_count + new_embedding
            ) / (self.turn_count + 1)
        self.turn_count += 1
        self.last_updated = datetime.now()


@dataclass
class Reference:
    """A detected reference from the current query to past context."""

    ref_type: str  # "explicit_pattern" | "semantic" | "entity_overlap" | "recency"
    turn_id: Optional[int] = None
    artifact_id: Optional[str] = None
    cluster_id: Optional[str] = None
    score: float = 0.0
    pattern: Optional[str] = None
    entities: Optional[Set[str]] = None


@dataclass
class Dose:
    """The assembled context produced by ``Syringe.draw()``.

    Renamed from ``AssembledContext`` in the design spec.
    """

    sections: Dict[str, str] = field(default_factory=dict)
    total_tokens: int = 0
    referenced_turn_ids: List[int] = field(default_factory=list)
    referenced_artifact_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_section(self, name: str, content: str, token_count: int = 0):
        self.sections[name] = content
        self.total_tokens += token_count

    # Default chat-prose section order/headers.
    _CHAT_ORDER = [
        ("session_overview", "## Session Context"),
        ("referenced_turns", "## Relevant Past Interactions"),
        ("referenced_artifacts", "## Referenced Data & Artifacts"),
        ("recent_context", "## Recent Context"),
    ]
    # Compact view: lean, no narrative headers, drops the cluster-summary prose.
    # Good for structured-generation agents (e.g. text-to-SQL) where the useful
    # context is the referenced/recent turns + artifacts, not a session overview.
    _COMPACT_ORDER = [
        ("referenced_artifacts", "# Relevant prior results"),
        ("referenced_turns", "# Relevant prior turns"),
        ("recent_context", "# Recent turns"),
    ]

    def to_string(self, view: str = "chat") -> str:
        """Render the Dose. ``view`` selects a built-in renderer:

        - "chat" (default): narrative sections with markdown headers.
        - "compact": lean prior-turns/results block, no session-overview prose —
          better for structured-generation agents where context format matters.
        """
        order = self._COMPACT_ORDER if view == "compact" else self._CHAT_ORDER
        parts = []
        for key, header in order:
            content = self.sections.get(key, "")
            if content.strip():
                parts.append(f"{header}\n{content}")
        return "\n\n".join(parts)
