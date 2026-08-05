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
    # Computed ONCE here (the router already resolves the query) and threaded to
    # every downstream stage (selector, completeness check, narrator) so each one
    # stops re-guessing "is this pointed or aggregating?" cold from raw text --
    # three independent chances to disagree, collapsed to one judgment reused
    # everywhere. See ENGINEERING.md / retriever.py for why this mattered on
    # LoCoMo multi-hop queries (siblings silently dropped downstream).
    query_shape: Literal["pointed", "aggregating"] = Field(
        default="pointed",
        description="POINTED: usually answered by one or two specific turns. "
                    "AGGREGATING ('what activities', 'in what ways', 'list all', "
                    "'how many times', 'has she ever'): answered by EVERY turn "
                    "contributing a distinct item -- dropping one silently "
                    "truncates the answer rather than just shortening it.")


class TurnSelection(BaseModel):
    turn_id: int
    reasoning: str = Field(..., description="Why this turn is relevant to the query.")


class TurnSelectionDecision(BaseModel):
    """Layer 2 — turn selector. Picks specific turns within chosen cluster(s)."""

    selections: List[TurnSelection] = Field(default_factory=list)


class ReferenceLinkVerification(BaseModel):
    """Stage 2 of ingest-time cross-cluster reference linking (Win 1b). Judges
    ONE Stage-1 candidate — the LLM check that replaces blind entity/embedding
    thresholding with an actual relevance judgment."""

    is_reference: bool = Field(
        ..., description="True only if the candidate turn is a genuine reference "
                         "for the new turn, not merely superficially similar.")
    reasoning: str = Field(..., description="Why this is/isn't a genuine reference.")


class NarratedTurn(BaseModel):
    """One piece of evidence, rewritten by the narrator to carry only what the
    query needs. ``turn_id`` is kept so provenance survives narration — recall
    measurement and the observability trace both read it."""

    turn_id: int = Field(description="EXACT id of the source turn")
    content: str = Field(
        default="",
        description="What this turn contributes to answering the query, in one "
                    "or two sentences. Keep names, numbers, dates and quoted "
                    "values EXACTLY as they appear. Omit anything the query "
                    "does not need.")


class NarratedDose(BaseModel):
    """The assembled context, composed by one LLM call against a token contract.

    Replaced three mechanisms, all now deleted: the artifact fragmenter (which
    decided inclusion per artifact in isolation), the completeness back-fill
    (add-only, and it self-disabled on large doses), and the fixed allocation split
    across dose sections. One writer that can see all the evidence at once can
    drop a duplicate, spend its budget where the answer actually is, and say
    what it left out.

    Artifacts are NOT rewritten — the narrator only names the ones worth showing
    and they are rendered verbatim from the store. Paraphrasing a tool result
    would defeat the artifact tier.
    """

    answerable: bool = Field(
        default=True,
        description="FALSE only for a SPECIFIC, nameable mismatch: the turns "
                    "are about a different subject, the query presupposes "
                    "something no turn supports, or the exact attribute asked "
                    "for is absent and cannot be derived from what is there. "
                    "TRUE whenever the turns support a reasonable answer, even "
                    "if the evidence is thin, indirect, partial, or spread "
                    "across turns -- derivable counts as answerable. Do NOT set "
                    "FALSE out of mere uncertainty: a needless refusal loses the "
                    "question just as surely as a wrong answer does.")
    unanswerable_reason: str = Field(
        default="",
        description="When answerable=False: one sentence naming what the "
                    "retrieved turns DO cover and what the query asked for that "
                    "they do not. Empty when answerable=True.")
    summary: str = Field(
        default="",
        description="The answer the evidence supports, stated directly, plus the "
                    "one or two facts that establish it. When answerable=False, "
                    "state plainly that the retrieved evidence does not answer "
                    "the query -- do not offer a near-miss answer anyway. "
                    "(config.narrator_answers=False switches this to a "
                    "non-committal orientation for the ablation arm.)")
    turns: List[NarratedTurn] = Field(
        default_factory=list,
        description="The evidence, most useful first, deduplicated. Two turns "
                    "saying the same thing become one.")
    artifact_ids: List[str] = Field(
        default_factory=list,
        description="EXACT ids of artifacts to render verbatim. Include one only "
                    "if the agent needs the actual values; omit near-duplicates.")
    omitted: str = Field(
        default="",
        description="Brief note on what was deliberately left out. Audit trail, "
                    "not shown to the agent.")





class QueryVariants(BaseModel):
    """Alternative phrasings of one query, for multi-query retrieval.

    The shortlist scores candidates against a single query embedding, so a turn
    that states the same fact in different words scores low and never reaches
    the LLM selector. Retrieving with several phrasings and max-pooling the
    scores means a turn only has to match ONE of them.
    """

    variants: List[str] = Field(
        default_factory=list,
        description="Alternative phrasings that would retrieve the SAME "
                    "evidence. Same meaning, different vocabulary/angle. Proper "
                    "nouns, names and dates preserved exactly. Never an answer.")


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

    topic: str = Field(
        default="",
        description="What this thread is about, one short phrase. The subject "
                    "matter, not what happened in it.")
    state: str = Field(
        default="",
        description="1-2 plain sentences: what the user is trying to do in this "
                    "thread and roughly where it stands. Name the tables / people "
                    "/ systems involved. NO result rows, NO counts, NO IDs, NO "
                    "quoted output.")
    entities: List[str] = Field(
        default_factory=list,
        description="Up to 8 salient named entities (people, tables, APIs, "
                    "products). Routing handles, not an inventory.")

    # Retained so older stored summaries and the ablation arm still deserialize;
    # NOT populated under the default topical style and never rendered.
    key_data: List[str] = Field(default_factory=list, deprecated=True)
    open_threads: List[str] = Field(default_factory=list, deprecated=True)

    def render(self, style: str = "topical") -> str:
        """Compact rendering for the router prompt and UI.

        ``topical`` (default) emits topic + state + a short entity list — the
        signal a router needs to answer "is this thread ABOUT the query".

        ``detailed`` reproduces the previous rendering, including the key_data
        dump, and exists only so the ablation arm is reproducible.

        Why the default changed: key_data inlined every result the thread had
        ever produced (SQL rows, dates, counts), so a cluster summary grew
        without bound and read as an inventory rather than a topic. A router
        comparing a query against several such summaries matches on incidental
        values and opens clusters that merely *mention* a term — the observed
        failure being a camping question that opened four clusters. Routing is a
        topical decision; the evidence itself is fetched later, from the turns.
        """
        parts = []
        head = self.topic.strip().rstrip(".")
        if self.state.strip():
            head = f"{head}: {self.state.strip()}" if head else self.state.strip()
        if head:
            parts.append(head)
        if self.entities:
            parts.append(f"[entities: {', '.join(self.entities[:8])}]")
        if style == "detailed":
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
    cluster_entities: List[str] = Field(
        default_factory=list,
        description=(
            "TOPICAL ANCHORS of the routed cluster(s): salient entities of the "
            "turns those clusters own, most-recent first, excluding terms the "
            "resolved query already states.\n\n"
            "Query resolution fixes *reference* ('the other one' -> 'the second "
            "invoice') but not *grounding*: it faithfully rewrites the question "
            "and leaves out the thread's standing subject, because that subject "
            "is not in the question. A downstream lexical retriever cannot match "
            "a term the query never contains. Measured on CORAL interleaved, the "
            "resolved query reaches recall@10 0.372 against an oracle rewrite's "
            "0.548, and re-adding only the dropped terms scores 0.563 -- the gap "
            "is entirely missing anchors, not noise.\n\n"
            "The cluster IS the topic, so its entities are the anchors, and they "
            "are already in memory. Surfacing them here (rather than in one "
            "harness) makes topical grounding available to every consumer of a "
            "draw."))
    routed_via: str = Field(
        default="router",
        description="'router' | 'embedding_fallback' | 'no_cluster'")
    reasoning: str = Field(default="")
    query_shape: Literal["pointed", "aggregating"] = Field(
        default="pointed",
        description="Router's classification, reused by the selector, "
                    "completeness check, and narrator instead of each "
                    "re-deriving it independently from raw text.")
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
