"""Pydantic schemas for the v3 smart-retrieval cascade (spec §6.3-NEW).

Every retrieval layer emits a typed decision *with reasoning*, and the final
injected context is a typed ``Memory``. Structured LLM output is parsed into
these models, so each injected piece carries an auditable rationale.

Kept dependency-light: only pydantic. These models are provider-agnostic — the
Gemini structured-output helper builds its response schema from them.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Per-layer decisions
# --------------------------------------------------------------------------- #

class RecencyDecision(BaseModel):
    """Layer 0 — recency gate. Decides whether ANY past memory is needed."""

    needs_memory: bool = Field(
        ..., description="True if answering this turn needs context beyond the "
                         "current user query itself (any past turns/artifacts).")
    sufficient_in_recent: bool = Field(
        ..., description="True if ALL needed context is already in the recent "
                         "turns shown (no deeper retrieval required).")
    recent_turn_ids: List[int] = Field(
        default_factory=list,
        description="Which of the shown recent turn ids are actually relevant.")
    reasoning: str = Field(..., description="Why this decision was made.")


class ClusterRouteDecision(BaseModel):
    """Layer 1 — cluster router. Picks topic cluster(s) to dive into."""

    cluster_ids: List[str] = Field(
        default_factory=list,
        description="Ids of clusters to retrieve from; empty list = none needed "
                    "(a new/unrelated topic).")
    reasoning: str = Field(..., description="Why these clusters (or none).")
    # v4: the router also resolves the query (self-contained) + extracts its entities,
    # consumed by the retriever for the dense embedding and NER-overlap turn ranking.
    resolved_query: str = Field(default="")
    query_entities: List[str] = Field(default_factory=list)


class TurnSelection(BaseModel):
    turn_id: int
    reasoning: str = Field(..., description="Why this turn is relevant to the query.")


class TurnSelectionDecision(BaseModel):
    """Layer 2 — turn selector. Picks specific turns within chosen cluster(s)."""

    selections: List[TurnSelection] = Field(default_factory=list)


class RerankedTurn(BaseModel):
    """One turn scored by the Phase-2 precision reranker."""

    turn_id: int
    relevance: float = Field(
        ..., description="0.0-1.0: how DIRECTLY this turn answers/addresses the "
                         "current query (1.0 = contains the answer; 0.0 = on-topic "
                         "but not actually needed).")


class RerankDecision(BaseModel):
    """Phase-2 precision rerank (spec: recall-then-rerank). Scores the recall
    set (Phase-1 candidates) by direct relevance so the caller can keep only the
    turns a reader actually needs — distinct from the recall-tuned Layer-2
    selector, which is deliberately inclusive."""

    ranked: List[RerankedTurn] = Field(default_factory=list)
    reasoning: str = Field(default="", description="Brief overall rationale.")


class ArtifactFragment(BaseModel):
    """Layer 3 — one artifact's fragment decision (recall-first)."""

    artifact_id: str
    include: bool = Field(..., description="Whether this artifact is needed at all. "
                          "When unsure, INCLUDE it — the agent depends on recall.")
    form: str = Field(
        default="full",
        description="What FORM of the artifact the query needs: "
                    "'full' (the whole artifact — safest default when unsure), "
                    "'query' (just the producing code/SQL, to modify/reference), "
                    "'result' (just the output data/rows, to recall an answer), "
                    "'both' (code + result), or "
                    "'slice' (a specific sub-part named in fragment_spec). "
                    "Prefer a richer form when uncertain.")
    fragment_spec: Optional[str] = Field(
        None, description="Only for form='slice': a protocol-executable spec for "
                          "the sub-part, e.g. 'rows 0-4', 'columns region,revenue', "
                          "'function parse_config', 'fields id,status'.")
    reasoning: str = Field(..., description="Why include (or exclude) and why this form.")
    # Filled by the protocol after rendering (NOT produced by the LLM). Excluded
    # from the response schema so JSON-mode output stays clean.
    rendered_fragment: Optional[str] = Field(default=None, exclude=True)


class ArtifactFragmentDecision(BaseModel):
    """Layer 3 — artifact fragmenter. Decides which artifacts/fragments to inject."""

    fragments: List[ArtifactFragment] = Field(default_factory=list)


class ClusterAssignmentDecision(BaseModel):
    """Write path (inject) — which existing cluster a new turn joins, or new."""

    cluster_id: Optional[str] = Field(
        None, description="Existing cluster id to join; null = start a new cluster.")
    reasoning: str = Field(..., description="Why join this cluster or start new.")
    nearest_similarity: Optional[float] = Field(
        default=None, exclude=True,
        description="Cosine similarity to nearest cluster centroid (set by guardrails, not LLM).")


class SubgroupAssignment(BaseModel):
    """P2 adjudication: where one sub-group should go after a cluster split."""

    subgroup_index: int = Field(..., description="0-based index of the sub-group being assigned.")
    action: str = Field(
        ...,
        description="One of: 'keep' (keep as split of parent, forms a new cluster), "
                    "'merge_into' (merge into an existing cluster), 'new' (form a new cluster).")
    target_cluster_id: Optional[str] = Field(
        None,
        description="Only for action='merge_into': the existing cluster id to merge into.")
    label: str = Field(..., description="Proposed label for the resulting cluster.")
    reasoning: str = Field(..., description="Why this destination.")


class ClusterSplitDecision(BaseModel):
    """Write path — P2 adjudication for a cluster split."""

    assignments: List[SubgroupAssignment] = Field(default_factory=list)


class ClusterSummary(BaseModel):
    """Structured cluster summary (Stage B): fields the router actually routes on,
    instead of free prose that drifts into meta-commentary ("no data references
    were provided..."). Rendered to a compact paragraph for prompts/UI."""

    topic: str = Field(default="", description="What this thread is about, one phrase.")
    state: str = Field(
        default="",
        description="Current state of the thread in 1-2 sentences: what has been "
                    "established, decided, or produced so far.")
    entities: List[str] = Field(
        default_factory=list,
        description="Salient named entities this thread involves (people, tables, "
                    "APIs, products, IDs).")
    key_data: List[str] = Field(
        default_factory=list,
        description="Specific data points worth preserving verbatim: numbers, "
                    "dates, row counts, column names, IDs. Omit if none — never "
                    "state that data is absent.")
    open_threads: List[str] = Field(
        default_factory=list,
        description="Unresolved questions or pending actions in this thread. "
                    "Omit if none.")

    def render(self) -> str:
        """Compact one-paragraph rendering for router prompts and the UI."""
        parts = []
        head = self.topic.strip().rstrip(".")
        if self.state.strip():
            head = f"{head}: {self.state.strip()}" if head else self.state.strip()
        if head:
            parts.append(head)
        if self.entities:
            parts.append(f"[entities: {', '.join(self.entities)}]")
        if self.key_data:
            parts.append(f"[key data: {'; '.join(self.key_data)}]")
        if self.open_threads:
            parts.append(f"[open: {'; '.join(self.open_threads)}]")
        return " ".join(parts)


class CompletenessCheck(BaseModel):
    """Final recall-safety pass: is anything obviously missing from the assembled
    context, given the query? Back-fills additional turns."""

    complete: bool = Field(..., description="Is the assembled context sufficient?")
    missing_turn_ids: List[int] = Field(
        default_factory=list,
        description="Additional past turn ids that should be added for completeness.")
    reasoning: str = Field(..., description="What is missing and why (or why complete).")


class FactExtraction(BaseModel):
    """Sub-turn fact nodes (opt-in, ``extract_facts_llm``): atomic, self-contained
    claims pulled out of one turn so a buried claim can be indexed/linked on its
    own, independent of the turn's dominant topic."""

    facts: List[str] = Field(
        default_factory=list,
        description="0-N atomic, self-contained factual claims stated in the turn. "
                    "Empty if the turn states no durable fact worth remembering.")


# --------------------------------------------------------------------------- #
# Final injected memory
# --------------------------------------------------------------------------- #

class MemoryItem(BaseModel):
    """One justified piece of injected context."""

    kind: str = Field(..., description="'recent' | 'turn' | 'artifact_fragment'")
    source_turn_id: Optional[int] = None
    source_artifact_id: Optional[str] = None
    content: str = Field(..., description="The text injected into the agent prompt.")
    reasoning: str = Field(default="", description="Why this piece is present.")


class ScoredTurn(BaseModel):
    """One ranked turn in the v4 read-path trace (production analogue of the
    spike's draw() per-turn rows)."""

    turn_id: int
    cluster_id: Optional[str] = None
    score: float = Field(default=0.0, description="v4 within-cluster turn score.")
    text: str = Field(default="", description="resolved_text (or raw user_query).")


class RouteTrace(BaseModel):
    """Rich, structured trace of the Clustering-v4 READ path — the production
    single-source-of-truth equivalent of the standalone spike's draw() dict.

    Lets the inspector (and any debug surface) see exactly what the live cascade
    did: how the query was resolved, which entities/clusters it routed to, and how
    each candidate turn scored — without re-running a duplicate spike pipeline.
    """

    resolved_query: str = Field(default="")
    query_entities: List[str] = Field(default_factory=list)
    routed_clusters: List[str] = Field(default_factory=list)
    routed_via: str = Field(
        default="router",
        description="'router' | 'embedding_fallback' | 'no_cluster'")
    reasoning: str = Field(default="")
    scored_turns: List[ScoredTurn] = Field(
        default_factory=list,
        description="Selected turns with their v4 scores, ranked best-first.")


class Memory(BaseModel):
    """The final, reasoned, minimal context produced by the cascade.

    ``used_memory=False`` means the cascade decided the turn needed nothing — we
    inject zero memory tokens (the v3 selling point).
    """

    items: List[MemoryItem] = Field(default_factory=list)
    used_memory: bool = True
    cascade_trace: Dict[str, str] = Field(
        default_factory=dict,
        description="Per-layer reasoning, for audit/debug (layer_name -> reasoning).")
    route_trace: Optional["RouteTrace"] = Field(
        default=None,
        description="Structured v4 read-path trace (resolved query, routed "
                    "clusters, per-turn scores) — uniform debug visibility.")

    def is_empty(self) -> bool:
        return not self.items


# --------------------------------------------------------------------------- #
# draw() projections (spec: sub-methods that re-shape one retrieved Memory)
#
# All three start from the SAME cascade Memory (one retrieval) and differ only
# in how they render it — a user-only history, a plain-text summary, or an
# OpenAI-style role transcript. Pydantic output everywhere so downstream agents
# get a typed surface.
# --------------------------------------------------------------------------- #
class UserQueryItem(BaseModel):
    """One past user ask, resolved back to its source turn."""

    turn_id: int
    event_date: Optional[str] = None
    text: str = Field(..., description="The user's utterance (verbatim, no assistant/tool).")


class UserHistory(BaseModel):
    """draw_user_history() output: purely past USER queries + an LLM-reconstructed
    rephrase of what the user has been exploring. No assistant/tool content."""

    queries: List[UserQueryItem] = Field(default_factory=list)
    summary: str = Field(default="", description="Rephrased/condensed user-intent history.")


class DrawSummary(BaseModel):
    """draw_summary() output: one plain-text summary compressing all three layers
    (user + assistant + tool). Thin wrapper keeps provenance alongside the prose."""

    text: str = Field(default="", description="Plain-text summary of the drawn memory.")
    covered_turn_ids: List[int] = Field(default_factory=list)


class RoleMessage(BaseModel):
    """One OpenAI-style message in a reconstructed transcript."""

    role: Literal["user", "assistant", "tool"]
    content: str
    source_turn_id: Optional[int] = None


class RoleTranscript(BaseModel):
    """draw_roles() output: faithful OpenAI-role reconstruction of the drawn memory
    (no condensation) — user asked / assistant output / tool output, in order."""

    messages: List[RoleMessage] = Field(default_factory=list)
