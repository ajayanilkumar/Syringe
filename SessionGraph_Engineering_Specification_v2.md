# SessionGraph: Complete Engineering Specification

## What This Document Is

This is a **fully self-contained engineering specification** for building the SessionGraph Python library from scratch. It contains everything a developer (or an AI coding assistant) needs to understand what we're building, why we're building it, how every component works, and how to implement it as a working prototype.

**You should be able to read this document alone — with no other context — and produce a complete, tested implementation.**

---

## 1. What SessionGraph Is (and Why It Exists)

### The One-Sentence Summary

SessionGraph is a Python library that provides **hierarchical graph-structured session memory** for LLM agents that use tools (SQL executors, code interpreters, API callers, document retrievers) across long multi-turn conversations.

### The Problem We're Solving

Modern LLM-based agents don't just chat — they execute tools. A data analytics chatbot runs SQL queries, transforms DataFrames, generates plots. A coding assistant executes code, reads files, runs tests. A research agent retrieves documents, extracts passages, cross-references findings.

In multi-turn sessions (20–100+ turns), these agents produce **structured artifacts** — DataFrames, query results, code outputs, retrieved documents — that subsequent turns may reference. The core problem:

**Existing memory systems treat everything as text dialogue and either summarize it (losing the actual data) or keep everything (exceeding context limits). Neither approach works for tool-augmented sessions.**

### The Concrete Failure Mode

Consider a data analytics session:

```
Turn 1:  User: "Load the Q3 sales data from the warehouse"
         Tool: SQL query → returns 500-row DataFrame
         Response: "Loaded 500 records across 12 regions..."

Turn 2:  User: "Show me the top 5 regions by revenue"
         Tool: pandas groupby → returns 5-row summary
         Response: "Here are the top 5 regions..."

Turn 3:  User: "Now load the customer churn dataset"
         Tool: SQL query → returns 800-row DataFrame
         Response: "Loaded 800 customer records..."

Turn 4-8: [Analysis on churn data — correlations, plots, segments]

Turn 9:  User: "Compare the churn rates with the regional revenue from earlier"
         ← Elliptical reference to Turn 1-2 artifacts
         ← Needs: the actual DataFrames, not just "500 records were loaded"

Turn 10: User: "Actually, re-run the revenue query but filter for Q4 instead"
         ← Needs: the exact SQL from Turn 1 to modify it
```

**What happens with existing approaches:**

- **Sliding window (keep last 5 turns):** At Turn 9, Turns 1-2 are gone. The agent hallucinates revenue numbers or asks the user to repeat. Terrible UX.
- **Full summarization:** The system has a summary saying "Q3 sales data was loaded with 500 records across 12 regions." But the actual DataFrame and SQL query are lost. The agent can't compare actual data or modify the SQL.
- **Keep everything:** By Turn 8, the full context is 15K+ tokens of raw DataFrames, SQL, and tool outputs. Context window is exhausted. LLM performance degrades due to attention dilution.

**What SessionGraph does:** It maintains the full artifacts in a separate store (Tier 3), keeps tool-execution metadata and summaries (Tier 2), groups turns into topic clusters with rolling summaries (Tier 1), and assembles a context of exactly the right information within a fixed token budget when a new turn arrives.

### Why Existing Systems Are Insufficient

Understanding these gaps is critical for implementation — they explain every design decision.

**HiAgent (Hu et al., 2024) — Closest Prior Art:**
Uses subgoals as memory chunks. Before generating actions, the LLM formulates a subgoal. Completed subgoal trajectories are summarized and replaced. Includes a trajectory retrieval module. Achieved 2× success rate on long-horizon tasks.

*Why insufficient:* Subgoal decomposition assumes hierarchical task structure. Data analysis sessions are free-form — users jump between topics without clean subgoal boundaries. No concept of "artifacts" — everything is text action-observation pairs. Retrieval is by subgoal ID (the LLM generates `retrieve(subgoal_id)`), not by semantic similarity or entity overlap. No topical clustering.

*What we borrow:* The core insight of hierarchical summarization (keep summaries for old chunks, details for the current one) is sound. We generalize it from subgoal-based to cluster-based and add the artifact tier.

**MemTool (Lumer et al., 2025):**
Manages tool *definitions* (MCP server schemas) in the context window. Three modes for managing which tool schemas are available. Tested across 13+ LLMs on ScaleMCP with 5,000 MCP servers.

*Why insufficient:* Manages which tools are *available*. Never addresses what those tools *produce*. After a tool is removed from context, its outputs vanish entirely. Complementary to our work — MemTool handles "which tools to have," we handle "what those tools produced."

**ReMe (Cao et al., 2025):**
Dynamic procedural memory for cross-trial experience learning. Distills experiences from past task executions, stores in a vector-indexed pool, retrieves for new tasks.

*Why insufficient:* Cross-trial, not within-trial. ReMe learns from past sessions to improve future sessions. It doesn't manage state within a single session. Experience granularity is "keypoint-level" (reusable procedure knowledge), not session-specific data artifacts.

**Mem-PAL / H²Memory (Huang et al., AAAI 2026):**
Hierarchical heterogeneous memory for personalized dialogue. Four components: Log Graph, Background, Topic Outline, Principle. RAG-based retrieval.

*Why insufficient:* Cross-session personalization over months. Their hierarchy is user-trait focused (who is this user, what do they prefer). Ours is data-artifact focused (what data exists right now in this session).

**LangMem (LangChain, 2025):**
Long-term memory with episodic memory extraction. Designed for cross-session learning. Within a session, it's essentially RAG over past dialogue turns without artifact awareness.

---

## 2. Design Principles

These principles should guide every implementation decision:

1. **Tiered Compression:** Raw artifacts are never discarded during a session, but only promoted into the LLM context when specifically needed. Summaries serve as the default representation. We trade storage (cheap) for context tokens (expensive).

2. **Topical Clustering:** Turns are grouped into topic clusters by semantic similarity, not by temporal adjacency or subgoal decomposition. A conversation that revisits a topic (Turn 1-2: sales, Turn 3-8: churn, Turn 9: back to sales) merges the revisiting turn into the original cluster. This enables resolution of elliptical references like "the revenue data from earlier."

3. **Tool-Artifact Awareness:** The memory system has first-class representations for tool invocations and their structured outputs. A DataFrame is not the same as a chat message — it has a schema, row count, column types. An SQL query is not prose — it's executable code. The system understands these distinctions.

4. **Reasoned, Minimal Injection (v3 — primary selling point):** Context is selected by *reasoning*, not heuristics, and only what the turn requires is injected — **nothing** when nothing is required. Retrieval is a coarse-to-fine LLM cascade (§6.3-NEW) where each layer emits a typed decision *with its rationale*. A fixed token budget is retained only as a safety cap; it is no longer the primary selector. We deliberately spend retrieval-side LLM tokens to keep the *agent's* context clean, minimal, and justified.

5. **Domain Agnostic Core, Domain-Specific Adapters:** The graph structure, clustering, retrieval cascade, and artifact fragmenting are domain-agnostic. Domain-specific behavior (how to extract schema from a DataFrame, how to fragment a code output) is injected through adapter interfaces.

6. **Append-Only Within Session:** No information is ever deleted during a session. Summaries are generated alongside raw data, not instead of it. The system compresses what enters the *context window*, not what's stored in *memory*.

7. **No Heuristics in the Selection Decision:** Regex patterns and hand-coded similarity/recency scores are removed from retrieval. Embeddings may *bound* the candidate set (shortlist), but the decision about what to inject is always made by an LLM and is auditable via the schema's reasoning fields.

---

## 3. Three-Tier Architecture

### Tier 1: Topic Layer (Cluster Summaries)

The highest level of abstraction. Groups semantically related turns into clusters, each with a rolling summary, a centroid embedding for similarity matching, and pointers to constituent turns.

**Purpose:** Provides a "table of contents" for the session. When assembling context, all cluster summaries are included (they're short), giving the LLM a map of what has been discussed. Also serves as the index for routing new turns to the right cluster.

**Example cluster summary:** *"Sales Analysis (Turns 1, 2, 10): Loaded Q3 sales data from warehouse (500 records, 12 columns). Identified top 5 regions by revenue — West region leads at $2.1M. User later requested Q3 vs. churn comparison. Key artifacts: sales DataFrame (500×12), top-5 summary (5×3)."*

### Tier 2: Tool Execution Layer (Turn Nodes)

The middle level. Each turn is a node containing the user query, the sequence of tool calls made, a brief summary of what happened, and pointers to the artifacts produced.

**Purpose:** Provides the "what and why" — what the user asked, what tools were used, what parameters were passed, what the agent responded. When the LLM needs to understand a past turn (e.g., to modify a query), the Tier 2 node gives enough context to know what happened without needing the raw data.

**Example turn node summary:** *"Turn 1: User asked to load Q3 sales data. Tool: sql_executor with query 'SELECT * FROM sales WHERE quarter=Q3'. Returned 500 rows, 12 columns. Columns: region, product, revenue, quantity, date, ..."*

### Tier 3: Raw Artifact Layer (Artifact Nodes)

The lowest level. Stores the actual outputs from tool executions — full DataFrames, SQL queries, code snippets, retrieved documents, generated images, etc.

**Purpose:** Provides exact data when needed. When the user says "compare the churn rates with the revenue from earlier," the system retrieves the actual DataFrames from Tier 3. When the user says "re-run that query but for Q4," the system retrieves the exact SQL.

**Key design decision:** Artifacts have both a `raw_content` field (the actual data) and a `compact_repr` field (a short string representation used when the full data doesn't fit the budget). For a DataFrame, the compact representation might be: *"DataFrame(500×12), columns: [region, product, revenue, ...], first 5 rows: [...]"*.

---

## 4. Data Structures

### 4.1 ArtifactNode (Tier 3)

```python
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import hashlib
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
    artifact_id: str
    turn_id: int
    tool_name: str
    tool_params: Dict[str, Any]     # full parameters passed to the tool
    artifact_type: ArtifactType
    raw_content: Any                # the actual object (DataFrame, string, dict, bytes)
    schema: Optional[Dict] = None   # for tabular: {"columns": [...], "dtypes": {...}, "shape": (r,c)}
    row_count: Optional[int] = None
    content_hash: str = ""          # SHA-256 of content for deduplication
    created_at: datetime = field(default_factory=datetime.now)
    compact_repr: str = ""          # short string for when full content doesn't fit budget
    derived_from: Optional[List[str]] = None  # artifact_ids this was derived from (lineage)

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = self._compute_hash()
        if not self.compact_repr:
            self.compact_repr = self._compute_compact_repr()

    def _compute_hash(self) -> str:
        """Compute content hash for deduplication."""
        try:
            content_str = str(self.raw_content)
            return hashlib.sha256(content_str.encode()).hexdigest()[:16]
        except Exception:
            return hashlib.sha256(str(id(self.raw_content)).encode()).hexdigest()[:16]

    def _compute_compact_repr(self) -> str:
        """Generate a compact string representation.
        This is a fallback — domain adapters should override this."""
        if self.artifact_type == ArtifactType.DATAFRAME:
            return f"DataFrame({self.row_count}×{len(self.schema.get('columns', []))})"
        elif self.artifact_type == ArtifactType.SQL_QUERY:
            sql = str(self.raw_content)
            return f"SQL: {sql[:200]}..." if len(sql) > 200 else f"SQL: {sql}"
        else:
            content_str = str(self.raw_content)
            return content_str[:300] + "..." if len(content_str) > 300 else content_str
```

### 4.2 ToolCallRecord

```python
@dataclass
class ToolCallRecord:
    tool_name: str
    parameters: Dict[str, Any]
    result_summary: str             # 1-line summary (generated by adapter or LLM)
    artifact_id: Optional[str] = None  # pointer to ArtifactNode if output was stored
    execution_time_ms: int = 0
    success: bool = True
    error_message: Optional[str] = None
```

### 4.3 TurnNode (Tier 2)

```python
@dataclass
class TurnNode:
    turn_id: int
    user_query: str
    user_query_embedding: Optional[np.ndarray] = None  # set during ingestion
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    artifact_ids: List[str] = field(default_factory=list)
    agent_response: str = ""
    turn_summary: str = ""          # LLM-generated 1-2 sentence summary
    intent_tags: List[str] = field(default_factory=list)  # extracted intent labels
    references: List[int] = field(default_factory=list)   # turn_ids this turn references
    referenced_artifact_ids: List[str] = field(default_factory=list)  # artifact_ids referenced
    cluster_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    token_count: int = 0            # approximate token count for budget calculations
```

### 4.4 TopicCluster (Tier 1)

```python
@dataclass
class TopicCluster:
    cluster_id: str
    label: str                      # auto-generated topic label (2-5 words)
    turn_ids: List[int] = field(default_factory=list)
    centroid: Optional[np.ndarray] = None  # mean embedding of constituent turns
    summary: str = ""               # rolling summary of the cluster
    key_artifact_ids: List[str] = field(default_factory=list)  # most important artifacts
    last_updated: datetime = field(default_factory=datetime.now)
    turn_count: int = 0
    importance_score: float = 1.0   # decayed by recency, boosted by reference frequency

    def update_centroid(self, new_embedding: np.ndarray):
        """Incrementally update centroid with a new turn's embedding."""
        if self.centroid is None:
            self.centroid = new_embedding.copy()
        else:
            # Incremental mean: new_mean = (old_mean * n + new) / (n + 1)
            self.centroid = (self.centroid * self.turn_count + new_embedding) / (self.turn_count + 1)
        self.turn_count += 1
        self.last_updated = datetime.now()
```

### 4.5 Reference

```python
@dataclass
class Reference:
    """A detected reference from the current query to a past turn or artifact."""
    ref_type: str               # "explicit_pattern" | "semantic" | "entity_overlap" | "recency"
    turn_id: Optional[int] = None
    artifact_id: Optional[str] = None
    cluster_id: Optional[str] = None
    score: float = 0.0          # relevance score (higher = more relevant)
    pattern: Optional[str] = None  # regex pattern that matched (for explicit)
    entities: Optional[Set[str]] = None  # overlapping entities (for entity_overlap)
```

### 4.6 AssembledContext

```python
@dataclass
class AssembledContext:
    """The final assembled context to be injected into the LLM prompt."""
    sections: Dict[str, str] = field(default_factory=dict)
    total_tokens: int = 0
    referenced_turn_ids: List[int] = field(default_factory=list)
    referenced_artifact_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_section(self, name: str, content: str, token_count: int = 0):
        self.sections[name] = content
        self.total_tokens += token_count

    def to_string(self) -> str:
        """Render the context as a string for injection into the LLM prompt."""
        parts = []

        # Order matters — this is the order the LLM sees the context
        section_order = [
            ("session_overview", "## Session Context"),
            ("referenced_turns", "## Relevant Past Interactions"),
            ("referenced_artifacts", "## Referenced Data & Artifacts"),
            ("recent_context", "## Recent Context"),
        ]

        for key, header in section_order:
            if key in self.sections and self.sections[key].strip():
                parts.append(f"{header}\n{self.sections[key]}")

        return "\n\n".join(parts)
```

---

## 5. Graph Edges

The nodes are connected by typed edges forming a directed graph. A simple edge list with type annotations is sufficient — no heavyweight graph library needed.

```python
class EdgeType(Enum):
    CLUSTER_CONTAINS_TURN = "cluster_contains_turn"           # Tier1 → Tier2
    TURN_PRODUCED_ARTIFACT = "turn_produced_artifact"         # Tier2 → Tier3
    TURN_REFERENCES_TURN = "turn_references_turn"             # Tier2 → Tier2
    TURN_REFERENCES_ARTIFACT = "turn_references_artifact"     # Tier2 → Tier3
    CLUSTER_RELATED_TO = "cluster_related_to"                 # Tier1 ↔ Tier1
    ARTIFACT_DERIVED_FROM = "artifact_derived_from"           # Tier3 → Tier3


@dataclass
class Edge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
```

**When edges are created:**

- `CLUSTER_CONTAINS_TURN`: When a turn is assigned to a cluster during ingestion.
- `TURN_PRODUCED_ARTIFACT`: When a tool call produces an artifact.
- `TURN_REFERENCES_TURN`: When reference detection finds a connection between the new turn and a past turn.
- `TURN_REFERENCES_ARTIFACT`: When reference detection identifies a specific artifact being referenced.
- `CLUSTER_RELATED_TO`: When two clusters share referenced artifacts or have high centroid similarity.
- `ARTIFACT_DERIVED_FROM`: When an artifact is computed from another artifact (e.g., a filtered DataFrame derived from a loaded DataFrame). The domain adapter determines this.

---

## 6. Core Operations

### 6.1 Ingestion Pipeline (New Turn Processing)

This is the main entry point. When a user turn is processed (user query + tool calls + agent response), the ingestion pipeline runs:

```
Input: user_query, tool_calls[], agent_response
                    │
                    ▼
        ┌───────────────────────┐
        │  1. Embed user query  │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  2. Detect references │ ──── looks at past turns, artifacts, entities
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  3. Assign cluster    │ ──── find matching cluster or create new
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  4. Store artifacts   │ ──── wrap tool outputs in ArtifactNodes
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  5. Create TurnNode   │ ──── link everything, generate summary
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  6. Update cluster    │ ──── update summary and centroid
        │     summary           │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  7. Create edges      │ ──── all graph edges for this turn
        └───────────────────────┘
```

**Implementation pseudocode:**

```python
class SessionGraph:
    def ingest_turn(
        self,
        user_query: str,
        tool_calls: List[ToolCallRecord],
        agent_response: str,
        tool_outputs: Optional[List[Any]] = None,  # raw outputs for artifact storage
    ) -> TurnNode:
        """Process a completed turn and add it to the session graph."""
        turn_id = self._next_turn_id()

        # Step 1: Embed the user query
        query_embedding = self.embedding_model.embed(user_query)

        # Step 2: Detect references to past turns/artifacts
        references = self.reference_detector.detect(
            user_query=user_query,
            query_embedding=query_embedding,
            session_graph=self,
        )

        # Step 3: Assign to a topic cluster
        cluster_id = self._assign_cluster(user_query, query_embedding)

        # Step 4: Store artifacts from tool outputs
        artifact_ids = []
        for i, tc in enumerate(tool_calls):
            raw_output = tool_outputs[i] if tool_outputs and i < len(tool_outputs) else None
            if raw_output is not None:
                artifact = self.adapter.extract_artifact(
                    tool_name=tc.tool_name,
                    tool_params=tc.parameters,
                    tool_output=raw_output,
                    turn_id=turn_id,
                )
                self.artifacts[artifact.artifact_id] = artifact
                artifact_ids.append(artifact.artifact_id)
                tc.artifact_id = artifact.artifact_id

                # Check for derivation lineage
                if artifact.derived_from:
                    for parent_id in artifact.derived_from:
                        self._add_edge(Edge(
                            source_id=artifact.artifact_id,
                            target_id=parent_id,
                            edge_type=EdgeType.ARTIFACT_DERIVED_FROM,
                        ))

        # Step 5: Create TurnNode
        turn_summary = self._generate_turn_summary(user_query, tool_calls, agent_response)
        turn_node = TurnNode(
            turn_id=turn_id,
            user_query=user_query,
            user_query_embedding=query_embedding,
            tool_calls=tool_calls,
            artifact_ids=artifact_ids,
            agent_response=agent_response,
            turn_summary=turn_summary,
            references=[r.turn_id for r in references if r.turn_id is not None],
            referenced_artifact_ids=[r.artifact_id for r in references if r.artifact_id is not None],
            cluster_id=cluster_id,
        )
        self.turns[turn_id] = turn_node

        # Step 6: Update cluster summary
        cluster = self.clusters[cluster_id]
        cluster.turn_ids.append(turn_id)
        cluster.update_centroid(query_embedding)
        cluster.key_artifact_ids.extend(artifact_ids)
        cluster.summary = self._update_cluster_summary(cluster, turn_node)

        # Step 7: Create graph edges
        self._add_edge(Edge(cluster_id, str(turn_id), EdgeType.CLUSTER_CONTAINS_TURN))
        for aid in artifact_ids:
            self._add_edge(Edge(str(turn_id), aid, EdgeType.TURN_PRODUCED_ARTIFACT))
        for ref in references:
            if ref.turn_id is not None:
                self._add_edge(Edge(str(turn_id), str(ref.turn_id), EdgeType.TURN_REFERENCES_TURN, weight=ref.score))
            if ref.artifact_id is not None:
                self._add_edge(Edge(str(turn_id), ref.artifact_id, EdgeType.TURN_REFERENCES_ARTIFACT, weight=ref.score))

        # Periodic maintenance
        if turn_id % self.config.maintenance_interval == 0:
            self._maintain_clusters()

        return turn_node
```

### 6.2 Cluster Assignment

```python
def _assign_cluster(self, user_query: str, embedding: np.ndarray) -> str:
    """Assign a turn to an existing cluster or create a new one."""
    if not self.clusters:
        return self._create_new_cluster(user_query, embedding)

    best_cluster_id = None
    best_similarity = -1.0

    for cluster_id, cluster in self.clusters.items():
        if cluster.centroid is not None:
            sim = self._cosine_similarity(embedding, cluster.centroid)
            if sim > best_similarity:
                best_similarity = sim
                best_cluster_id = cluster_id

    if best_similarity >= self.config.cluster_threshold:
        return best_cluster_id
    else:
        return self._create_new_cluster(user_query, embedding)

def _create_new_cluster(self, user_query: str, embedding: np.ndarray) -> str:
    cluster_id = f"cluster_{len(self.clusters)}"
    label = self._generate_cluster_label(user_query)  # LLM call or keyword extraction
    cluster = TopicCluster(
        cluster_id=cluster_id,
        label=label,
        centroid=embedding.copy(),
        turn_count=0,  # will be incremented in update_centroid
        importance_score=1.0,
    )
    self.clusters[cluster_id] = cluster
    return cluster_id
```

**Config parameter `cluster_threshold`:** Default 0.65. Cosine similarity threshold above which a new turn is merged into an existing cluster. Lower values (0.5) create fewer, broader clusters. Higher values (0.8) create many narrow clusters. This should be tunable.

> **Note (v3 architecture):** Cluster *assignment* on the write path now uses the
> hybrid shortlist→LLM mechanism described in §6.3-NEW (embedding cosine to
> shortlist candidate clusters, LLM to pick the cluster or decide to start a new
> one). The pure-cosine version above is retained as a fallback / ablation.

---

## 6.3-NEW: Smart Hierarchical Retrieval (v3 Architecture)

> **This section supersedes §6.3 (Reference Detection) and §6.4 (Context
> Retrieval & Assembly) below, which are retained for historical/ablation
> reference and marked SUPERSEDED.** The public API is unchanged: `draw(query)`
> still returns a `Dose`. Only the internals change — from a 4-signal heuristic
> scorer to a hierarchical, LLM-driven, schema-constrained retrieval cascade.

### Motivation

The heuristic retriever (regex patterns + fixed cosine/recency scores + greedy
budget filling) is not production-grade and not *reasoned*: scores are
hand-coded constants that aren't comparable across signals, the explicit-pattern
signal pins nothing, evidence isn't fused, and selection is top-k-then-truncate.
It also *always injects something*, even when the current turn needs no memory.

v3 replaces this with a **coarse-to-fine retrieval cascade** that mirrors how a
human analyst recalls context: first check what's immediately at hand, then
narrow to the right topic, then the right turns, then the exact piece of a tool
output. Each layer is an **embedding-shortlist → LLM-decide** step that emits a
**typed (Pydantic) decision with explicit reasoning**. The cascade *compounds*
context layer by layer and can **exit early with empty memory** when the turn is
self-contained.

**Selling point:** the agent receives *only the context it requires* for each
turn — and **nothing** when nothing is required. We trade LLM tokens (spent on
retrieval reasoning) for a clean, minimal, justified agent context. Cost is
explicitly not the headline; *context cleanliness + reasoned minimality* is.

### The hybrid mechanism (used at every layer with a growable candidate set)

> **shortlist-all-if-few, cap-if-many.** If the candidate set (clusters, or turns
> in a cluster) is ≤ a cap, hand the LLM *all* of them (no information lost to a
> filter — full reasoning on small sessions). If it exceeds the cap, use the
> query/turn embedding to cosine-shortlist the top-N candidates, then let the LLM
> decide over that bounded set. Embeddings only **bound the search space; they
> never decide what is injected.** The selection decision is always the LLM's.

This keeps the "no heuristics in the *selection*" claim accurate while scaling to
long sessions with many clusters/turns.

### The cascade

```
draw(query):

  Layer 0 — RECENCY GATE
    Input : query + the last k turns (verbatim)
    LLM   : "Is the context needed to answer this turn already present in these
             recent turns? Does this turn need ANY past memory at all?"
    Out   : RecencyDecision{ needs_memory, sufficient_in_recent, recent_turn_ids,
                             reasoning }
    Exit  : if not needs_memory          -> return EMPTY Dose (zero memory tokens)
            if sufficient_in_recent      -> return Dose with only those recent turns

  Layer 1 — CLUSTER ROUTER
    Input : query + candidate cluster summaries (shortlist-all-if-few/cap-if-many)
    LLM   : "Which topic cluster(s), if any, must we dive into for this query?"
    Out   : ClusterRouteDecision{ cluster_ids[], reasoning }
    Exit  : if cluster_ids == []          -> return EMPTY/recent-only Dose
            (a genuinely new topic -> a new cluster will be created on inject;
             no past memory is injected)

  Layer 2 — TURN SELECTOR  (per chosen cluster)
    Input : query + candidate turn summaries in the cluster (shortlist hybrid)
    LLM   : "Which specific past turns (and their tool calls) does this query
             reference or depend on?"
    Out   : TurnSelectionDecision{ selections: [{turn_id, reasoning}] }

  Layer 3 — ARTIFACT FRAGMENTER  (per selected turn)
    Input : query + the selected turns' tool outputs (artifact contents/summaries)
    LLM   : "For each artifact, is it needed? If yes, return ONLY the relevant
             FRAGMENT (specific rows / columns / a single function / a passage),
             not the whole output."
    Out   : ArtifactFragmentDecision{ fragments: [{artifact_id, include,
                                       fragment_spec, rendered_fragment, reasoning}] }

  COMPOUND -> Memory (Pydantic) -> render into Dose
```

Every layer can shrink the result to nothing. A turn that needs no memory pays
for **one** LLM call (the recency gate) and injects **zero** tokens.

### Early-exit / cost control

- The recency gate short-circuits the entire cascade for self-contained turns.
- An empty cluster route stops before turns/artifacts.
- Layers run only over the candidates the previous layer selected, so cost is
  proportional to *what is actually referenced*, not session size.
- Embedding shortlists cap each LLM prompt regardless of session length.

### Pydantic schemas (`syringe/schemas.py`)

All layer decisions and the final memory use Pydantic models so structured LLM
output can be parsed and validated, and so every injected piece carries its
*why*. Sketch:

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class RecencyDecision(BaseModel):
    needs_memory: bool = Field(..., description="Does this turn need ANY past memory?")
    sufficient_in_recent: bool = Field(..., description="Is all needed context in the recent turns?")
    recent_turn_ids: List[int] = Field(default_factory=list)
    reasoning: str

class ClusterRouteDecision(BaseModel):
    cluster_ids: List[str] = Field(default_factory=list, description="Clusters to dive into; [] = none")
    reasoning: str

class TurnSelection(BaseModel):
    turn_id: int
    reasoning: str

class TurnSelectionDecision(BaseModel):
    selections: List[TurnSelection] = Field(default_factory=list)

class ArtifactFragment(BaseModel):
    artifact_id: str
    include: bool
    fragment_spec: Optional[str] = Field(None, description="e.g. 'rows 0-4', 'function parse_config', 'columns region,revenue'")
    rendered_fragment: Optional[str] = Field(None, description="the extracted fragment text to inject")
    reasoning: str

class ArtifactFragmentDecision(BaseModel):
    fragments: List[ArtifactFragment] = Field(default_factory=list)

class ClusterAssignmentDecision(BaseModel):   # write path (inject)
    cluster_id: Optional[str] = Field(None, description="existing cluster to join; None = start new")
    reasoning: str

# --- final injected memory ---
class MemoryItem(BaseModel):
    source_turn_id: int
    kind: str                      # "recent" | "turn" | "artifact_fragment"
    content: str
    reasoning: str                 # why this piece is in the context

class Memory(BaseModel):
    items: List[MemoryItem] = Field(default_factory=list)
    used_memory: bool = True       # False when the cascade injected nothing
    cascade_trace: dict = Field(default_factory=dict)  # per-layer decisions for audit
    def is_empty(self) -> bool: ...
    def to_string(self, view: str = "chat") -> str: ...
```

`Dose` wraps a `Memory` (or *is* refactored to carry these fields) so
`dose.to_string()` / `to_string(view="compact")` continue to work for all
existing benchmark harnesses unchanged.

### Modularity

Each layer implements a small, swappable interface so layers can be tested,
replaced, reordered, or ablated independently:

```python
class RetrievalLayer(ABC):
    @abstractmethod
    def run(self, query: str, state: "RetrievalState") -> "BaseModel": ...

class Retriever:
    """Runs the cascade. layers = [RecencyGate, ClusterRouter, TurnSelector,
    ArtifactFragmenter]; each may short-circuit via RetrievalState."""
    def retrieve(self, query: str, sg: "Syringe") -> Memory: ...
```

A shared `structured_generate(prompt, schema) -> BaseModel` helper wraps the
LLM's JSON / `response_schema` mode (Gemini supports this natively) and is the
single place structured parsing lives.

### Protocol extension: artifact fragmenting

Layer 3 needs domain-specific sub-extraction. The `Protocol`/adapter interface
gains:

```python
@abstractmethod
def fragment(self, artifact: ArtifactNode, fragment_spec: str) -> str:
    """Return only the requested fragment of an artifact (e.g. specific
    DataFrame rows/columns, one function from a code blob, a document passage)."""
```

The LLM proposes a `fragment_spec`; the protocol *executes* it against the real
artifact (so we don't trust the LLM to reproduce data verbatim — it selects,
the protocol extracts). For a DataFrame: row/column slicing; for code: function
extraction; for documents: passage selection.

### Config (additions)

```python
recency_gate_k: int = 4            # turns shown to the recency gate
cluster_shortlist_cap: int = 8     # if <= cap, show LLM all clusters; else embed-shortlist top-N
turn_shortlist_cap: int = 12       # same, for turns within a cluster
retrieval_model: str = "gemini-2.5-flash"   # LLM used for cascade decisions
enable_fragmenting: bool = True    # Layer 3 fragment extraction (else whole-artifact)
```

### Worked example (the elliptical-reference turn)

Query: *"Compare the churn rates with the regional revenue from earlier"* after
turns 0-1 (sales/revenue) and turn 2 (churn):

- **L0 Recency gate:** last 2 turns are churn-loading; revenue is *not* present
  → `needs_memory=True, sufficient_in_recent=False`.
- **L1 Cluster router:** sees "Sales Revenue" and "Customer Churn" cluster
  summaries → picks **both** (`reasoning`: query compares across both topics).
- **L2 Turn selector:** in Sales cluster picks turn 1 (the by-region revenue
  table); in Churn cluster picks turn 2 (the churn data).
- **L3 Artifact fragmenter:** for turn 1's artifact, returns the 3-row
  `region,revenue` table (whole — it's small & exactly relevant); for turn 2,
  returns only the `region,churn` columns (fragment, not all 80 customer rows).
- **Memory:** two small, justified fragments + reasoning. The 80-row customer
  dump that the old assembler injected is **gone**.

Contrast with a self-contained query (*"What's 2+2 in SQL?"*): L0 returns
`needs_memory=False` → **empty Dose**, one LLM call, zero injected tokens.

---

### 6.3 Reference Detection — SUPERSEDED (see §6.3-NEW)

This is one of the most important components. It determines what past context to pull in for a new turn.

```python
class ReferenceDetector:
    """Detects explicit and implicit references from a user query to past context."""

    # Patterns that indicate explicit back-references
    EXPLICIT_PATTERNS = [
        (r"(from|in)\s+(earlier|before|previous|above)", "temporal_back_reference"),
        (r"(that|the)\s+(table|data|query|result|analysis|chart|output|dataframe)", "artifact_reference"),
        (r"(go\s+back\s+to|return\s+to|revisit)", "topic_return"),
        (r"(same|original)\s+(data|dataset|query|table)", "same_artifact"),
        (r"(compare|combine|merge|join|correlate)\s+.*\s+(with|and|to|against)", "cross_reference"),
        (r"(re-?run|modify|update|change|edit|tweak)\s+(the|that)\s+(query|analysis|code|script)", "modification"),
        (r"(like|similar\s+to)\s+(what|the)\s+(we|you)\s+(did|ran|computed)", "similarity_reference"),
        (r"(again|also|too)\s*$", "repeat_request"),
    ]

    def __init__(self, config: 'SessionGraphConfig'):
        self.config = config

    def detect(
        self,
        user_query: str,
        query_embedding: np.ndarray,
        session_graph: 'SessionGraph',
    ) -> List[Reference]:
        references = []

        # 1. Explicit pattern matching
        references.extend(self._detect_explicit_patterns(user_query))

        # 2. Semantic similarity to past turns
        references.extend(self._detect_semantic_similarity(
            query_embedding, session_graph
        ))

        # 3. Entity overlap (table names, column names, dataset names)
        references.extend(self._detect_entity_overlap(
            user_query, session_graph
        ))

        # 4. Recency bonus — last 1-2 turns are always softly referenced
        references.extend(self._detect_recency(session_graph))

        return self._deduplicate_and_rank(references)

    def _detect_explicit_patterns(self, user_query: str) -> List[Reference]:
        refs = []
        for pattern, ref_subtype in self.EXPLICIT_PATTERNS:
            if re.search(pattern, user_query, re.IGNORECASE):
                refs.append(Reference(
                    ref_type="explicit_pattern",
                    pattern=pattern,
                    score=0.9,  # high confidence for explicit patterns
                ))
        return refs

    def _detect_semantic_similarity(
        self, query_embedding: np.ndarray, session_graph: 'SessionGraph'
    ) -> List[Reference]:
        refs = []
        for turn_id, turn in session_graph.turns.items():
            if turn.user_query_embedding is not None:
                sim = cosine_similarity(query_embedding, turn.user_query_embedding)
                if sim >= self.config.reference_similarity_threshold:  # default 0.7
                    refs.append(Reference(
                        ref_type="semantic",
                        turn_id=turn_id,
                        score=float(sim),
                    ))
                    # Also reference the artifacts from that turn
                    for aid in turn.artifact_ids:
                        refs.append(Reference(
                            ref_type="semantic",
                            turn_id=turn_id,
                            artifact_id=aid,
                            score=float(sim) * 0.9,
                        ))
        return refs

    def _detect_entity_overlap(
        self, user_query: str, session_graph: 'SessionGraph'
    ) -> List[Reference]:
        """Find past artifacts whose schema entities overlap with the current query."""
        refs = []
        current_entities = session_graph.adapter.extract_entities(user_query)

        if not current_entities:
            return refs

        for turn_id, turn in session_graph.turns.items():
            for artifact_id in turn.artifact_ids:
                artifact = session_graph.artifacts.get(artifact_id)
                if artifact and artifact.schema:
                    artifact_entities = set()
                    # Extract entities from schema (column names, table names)
                    if "columns" in artifact.schema:
                        artifact_entities.update(
                            col.lower() for col in artifact.schema["columns"]
                        )
                    if "table_name" in artifact.schema:
                        artifact_entities.add(artifact.schema["table_name"].lower())

                    overlap = current_entities & artifact_entities
                    if overlap:
                        overlap_score = len(overlap) / max(len(current_entities), 1)
                        refs.append(Reference(
                            ref_type="entity_overlap",
                            turn_id=turn_id,
                            artifact_id=artifact_id,
                            score=min(overlap_score + 0.3, 0.95),
                            entities=overlap,
                        ))
        return refs

    def _detect_recency(self, session_graph: 'SessionGraph') -> List[Reference]:
        """Always include a soft reference to the last 1-2 turns."""
        refs = []
        sorted_turns = sorted(session_graph.turns.keys(), reverse=True)
        for turn_id in sorted_turns[:2]:
            refs.append(Reference(
                ref_type="recency",
                turn_id=turn_id,
                score=0.6 if turn_id == sorted_turns[0] else 0.4,
            ))
        return refs

    def _deduplicate_and_rank(self, references: List[Reference]) -> List[Reference]:
        """Deduplicate by (turn_id, artifact_id) keeping highest score, then rank."""
        seen = {}
        for ref in references:
            key = (ref.turn_id, ref.artifact_id)
            if key not in seen or ref.score > seen[key].score:
                seen[key] = ref
        ranked = sorted(seen.values(), key=lambda r: r.score, reverse=True)
        return ranked[:self.config.max_references]  # default 10
```

### 6.4 Context Retrieval & Assembly — SUPERSEDED (see §6.3-NEW)

```python
class ContextAssembler:
    """Assembles context from the session graph within a token budget."""

    def __init__(self, config: 'SessionGraphConfig'):
        self.config = config

    def assemble(
        self,
        user_query: str,
        query_embedding: np.ndarray,
        references: List[Reference],
        session_graph: 'SessionGraph',
    ) -> AssembledContext:
        budget = self.config.context_budget
        context = AssembledContext()

        # Budget allocation
        alloc = self.config.budget_allocation
        cluster_budget = int(budget * alloc["cluster_summaries"])     # 15%
        recent_budget = int(budget * alloc["recent_context"])         # 15%
        ref_turn_budget = int(budget * alloc["referenced_turns"])     # 35%
        ref_artifact_budget = int(budget * alloc["referenced_artifacts"])  # 25%
        # remaining 10% is for system prompt overhead, not managed here

        # 1. Cluster summaries — always included (they're the "table of contents")
        cluster_text = self._assemble_cluster_summaries(session_graph, cluster_budget)
        context.add_section("session_overview", cluster_text, self._count_tokens(cluster_text))

        # 2. Recent context — last 1-2 turns for conversational continuity
        recent_text = self._assemble_recent_turns(session_graph, recent_budget)
        context.add_section("recent_context", recent_text, self._count_tokens(recent_text))

        # 3. Referenced turns — detailed Tier 2 info for referenced turns
        ref_turn_ids = self._collect_referenced_turn_ids(references)
        ref_turn_text = self._assemble_referenced_turns(
            ref_turn_ids, session_graph, ref_turn_budget
        )
        context.add_section("referenced_turns", ref_turn_text, self._count_tokens(ref_turn_text))
        context.referenced_turn_ids = ref_turn_ids

        # 4. Referenced artifacts — Tier 3 data, compact or full depending on budget
        ref_artifact_ids = self._collect_referenced_artifact_ids(references, ref_turn_ids, session_graph)
        ref_artifact_text = self._assemble_referenced_artifacts(
            ref_artifact_ids, session_graph, ref_artifact_budget
        )
        context.add_section("referenced_artifacts", ref_artifact_text, self._count_tokens(ref_artifact_text))
        context.referenced_artifact_ids = ref_artifact_ids

        return context

    def _assemble_cluster_summaries(self, sg: 'SessionGraph', budget: int) -> str:
        """Build the session overview from all cluster summaries."""
        parts = []
        # Sort by importance (most important first)
        clusters = sorted(
            sg.clusters.values(),
            key=lambda c: c.importance_score,
            reverse=True
        )
        remaining = budget
        for cluster in clusters:
            entry = f"**{cluster.label}** (Turns {', '.join(map(str, cluster.turn_ids))}): {cluster.summary}"
            tokens = self._count_tokens(entry)
            if tokens <= remaining:
                parts.append(entry)
                remaining -= tokens
            else:
                truncated = entry[:remaining * 4]  # rough char-to-token ratio
                parts.append(truncated + "...")
                break
        return "\n".join(parts)

    def _assemble_referenced_artifacts(
        self, artifact_ids: List[str], sg: 'SessionGraph', budget: int
    ) -> str:
        """Retrieve artifacts, using compact repr first, upgrading to full if budget allows."""
        parts = []
        remaining = budget

        for aid in artifact_ids:
            artifact = sg.artifacts.get(aid)
            if not artifact:
                continue

            # Try compact representation first
            compact = artifact.compact_repr
            compact_tokens = self._count_tokens(compact)

            if compact_tokens <= remaining:
                # Use the adapter to generate the best possible representation
                # that fits the remaining budget
                best_repr = sg.adapter.render_artifact_for_context(
                    artifact, max_tokens=remaining
                )
                repr_tokens = self._count_tokens(best_repr)
                parts.append(f"[Artifact {aid} from Turn {artifact.turn_id}]\n{best_repr}")
                remaining -= repr_tokens
            else:
                # Even compact repr doesn't fit — add a minimal pointer
                pointer = f"[Artifact {aid}: {artifact.artifact_type.value}, Turn {artifact.turn_id}]"
                parts.append(pointer)
                remaining -= self._count_tokens(pointer)

            if remaining <= 0:
                break

        return "\n\n".join(parts)

    def _count_tokens(self, text: str) -> int:
        """Approximate token count. Use tiktoken if available, else rough estimate."""
        # Rough estimate: 1 token ≈ 4 characters for English
        return len(text) // 4
```

### 6.5 Cluster Maintenance

```python
def _maintain_clusters(self):
    """Periodic maintenance: merge similar clusters, decay importance."""
    # 1. Merge clusters that have converged
    cluster_ids = list(self.clusters.keys())
    merged = set()
    for i, c1_id in enumerate(cluster_ids):
        if c1_id in merged:
            continue
        for c2_id in cluster_ids[i+1:]:
            if c2_id in merged:
                continue
            c1 = self.clusters[c1_id]
            c2 = self.clusters[c2_id]
            if c1.centroid is not None and c2.centroid is not None:
                sim = self._cosine_similarity(c1.centroid, c2.centroid)
                if sim > self.config.cluster_merge_threshold:  # default 0.85
                    self._merge_clusters(c1, c2)
                    merged.add(c2_id)

    for cid in merged:
        del self.clusters[cid]

    # 2. Decay importance scores based on recency
    for cluster in self.clusters.values():
        age_seconds = (datetime.now() - cluster.last_updated).total_seconds()
        cluster.importance_score *= math.exp(-self.config.decay_rate * age_seconds / 3600)

def _merge_clusters(self, keep: TopicCluster, absorb: TopicCluster):
    """Merge the 'absorb' cluster into 'keep'."""
    keep.turn_ids.extend(absorb.turn_ids)
    keep.key_artifact_ids.extend(absorb.key_artifact_ids)
    keep.turn_count += absorb.turn_count
    # Weighted centroid merge
    if keep.centroid is not None and absorb.centroid is not None:
        total = keep.turn_count
        keep.centroid = (
            keep.centroid * (total - absorb.turn_count) + absorb.centroid * absorb.turn_count
        ) / total
    # Regenerate summary covering both
    keep.summary = self._regenerate_cluster_summary(keep)
    keep.label = self._generate_cluster_label_from_summary(keep.summary)
    # Update turn nodes to point to the merged cluster
    for tid in absorb.turn_ids:
        if tid in self.turns:
            self.turns[tid].cluster_id = keep.cluster_id
```

### 6.6 Summary Generation

Summaries are generated via LLM calls. Two types needed:

```python
def _generate_turn_summary(
    self, user_query: str, tool_calls: List[ToolCallRecord], agent_response: str
) -> str:
    """Generate a 1-2 sentence summary of a turn."""
    prompt = f"""Summarize this interaction in 1-2 concise sentences.
Preserve specific data references (table names, column names, numbers, IDs).

User asked: {user_query}
Tools used: {', '.join(tc.tool_name + '(' + tc.result_summary + ')' for tc in tool_calls)}
Response: {agent_response[:300]}

Summary:"""
    return self.llm.generate(prompt, max_tokens=100)

def _update_cluster_summary(self, cluster: TopicCluster, new_turn: TurnNode) -> str:
    """Incrementally update a cluster's summary to include a new turn."""
    prompt = f"""Update this topic summary to include the new interaction.
Keep specific data references (table names, columns, row counts, key numbers).
Keep it concise (3-5 sentences max).

Current summary: {cluster.summary if cluster.summary else '(no previous summary)'}
New turn (Turn {new_turn.turn_id}): {new_turn.turn_summary}

Updated summary:"""
    return self.llm.generate(prompt, max_tokens=200)
```

---

## 7. Domain Adapters

### 7.1 Abstract Interface

```python
from abc import ABC, abstractmethod

class DomainAdapter(ABC):
    """Abstract interface for domain-specific behavior.
    Implement this for each domain (data analytics, software engineering, etc.)."""

    @abstractmethod
    def extract_artifact(
        self, tool_name: str, tool_params: Dict[str, Any],
        tool_output: Any, turn_id: int
    ) -> ArtifactNode:
        """Convert a raw tool output into a structured ArtifactNode."""
        pass

    @abstractmethod
    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        """Generate a compact string representation of an artifact."""
        pass

    @abstractmethod
    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        """Render an artifact for inclusion in the LLM context.
        Should scale the detail level based on max_tokens."""
        pass

    @abstractmethod
    def extract_entities(self, text: str) -> Set[str]:
        """Extract domain-specific entities for reference detection.
        Returns lowercase entity strings."""
        pass

    @abstractmethod
    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        """Generate a human-readable 1-line summary of a tool execution."""
        pass

    def detect_derivation(
        self, artifact: ArtifactNode, existing_artifacts: Dict[str, ArtifactNode]
    ) -> Optional[List[str]]:
        """Detect if this artifact is derived from existing artifacts.
        Returns list of parent artifact_ids, or None."""
        return None
```

### 7.2 Data Analytics Adapter (Full Implementation)

```python
class DataAnalyticsAdapter(DomainAdapter):
    """Adapter for conversational data analytics (SQL, pandas, plotting)."""

    TOOL_TO_ARTIFACT_TYPE = {
        "sql_executor": ArtifactType.DATAFRAME,
        "sql_query": ArtifactType.SQL_QUERY,
        "pandas_transform": ArtifactType.DATAFRAME,
        "pandas_query": ArtifactType.DATAFRAME,
        "plot_generator": ArtifactType.PLOT,
        "code_executor": ArtifactType.CODE_OUTPUT,
        "csv_loader": ArtifactType.DATAFRAME,
    }

    def extract_artifact(
        self, tool_name: str, tool_params: Dict, tool_output: Any, turn_id: int
    ) -> ArtifactNode:
        artifact_type = self.TOOL_TO_ARTIFACT_TYPE.get(tool_name, ArtifactType.RAW_TEXT)

        schema = None
        row_count = None

        # Extract schema for DataFrames
        if artifact_type == ArtifactType.DATAFRAME and hasattr(tool_output, 'columns'):
            schema = {
                "columns": list(tool_output.columns),
                "dtypes": {str(k): str(v) for k, v in tool_output.dtypes.items()},
                "shape": tool_output.shape,
            }
            row_count = len(tool_output)

        artifact = ArtifactNode(
            artifact_id=f"art_{turn_id}_{tool_name}_{uuid4().hex[:6]}",
            turn_id=turn_id,
            tool_name=tool_name,
            tool_params=tool_params,
            artifact_type=artifact_type,
            raw_content=tool_output,
            schema=schema,
            row_count=row_count,
        )
        artifact.compact_repr = self.compact_representation(artifact)
        return artifact

    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        if artifact.artifact_type == ArtifactType.DATAFRAME:
            df = artifact.raw_content
            parts = [f"DataFrame: {df.shape[0]} rows × {df.shape[1]} columns"]
            parts.append(f"Columns: {', '.join(df.columns[:15])}")
            if len(df.columns) > 15:
                parts.append(f"  ... and {len(df.columns) - 15} more columns")
            parts.append(f"First 3 rows:\n{df.head(3).to_string()}")
            return "\n".join(parts)

        elif artifact.artifact_type == ArtifactType.SQL_QUERY:
            sql = str(artifact.raw_content)
            return f"SQL Query:\n{sql[:500]}"

        elif artifact.artifact_type == ArtifactType.CODE_OUTPUT:
            output = str(artifact.raw_content)
            return f"Code Output:\n{output[:400]}"

        else:
            return str(artifact.raw_content)[:300]

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        """Render with graduated detail based on budget."""
        if artifact.artifact_type == ArtifactType.DATAFRAME:
            df = artifact.raw_content
            parts = [f"DataFrame: {df.shape[0]} rows × {df.shape[1]} columns"]
            parts.append(f"Columns: {', '.join(df.columns)}")

            if max_tokens > 300:
                # Include descriptive statistics for numeric columns
                numeric_cols = df.select_dtypes(include='number').columns
                if len(numeric_cols) > 0:
                    parts.append(f"Stats:\n{df[numeric_cols].describe().to_string()}")

            # Show as many rows as budget allows
            max_rows = min(len(df), max(3, max_tokens // 50))
            parts.append(f"Data (first {max_rows} rows):\n{df.head(max_rows).to_string()}")

            # Include the SQL that produced it if available
            if "query" in artifact.tool_params:
                parts.append(f"Source query: {artifact.tool_params['query']}")

            return "\n".join(parts)

        else:
            return self.compact_representation(artifact, max_tokens)

    def extract_entities(self, text: str) -> Set[str]:
        """Extract data-related entities from user query."""
        entities = set()
        text_lower = text.lower()

        words = re.findall(r'\b[a-z_][a-z0-9_]*\b', text_lower)

        data_keywords = {
            'revenue', 'sales', 'profit', 'cost', 'price', 'quantity', 'count',
            'date', 'region', 'product', 'customer', 'order', 'churn', 'rate',
            'segment', 'category', 'status', 'amount', 'total', 'average', 'mean',
            'id', 'name', 'type', 'score', 'value',
        }
        for word in words:
            if word in data_keywords or '_' in word:
                entities.add(word)

        # Quoted strings (table names, dataset names)
        quoted = re.findall(r'["\']([^"\']+)["\']', text)
        for q in quoted:
            entities.add(q.lower())

        return entities

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        if tool_call.tool_name in ("sql_executor", "sql_query"):
            query = tool_call.parameters.get("query", "")
            return f"Executed SQL: {query[:100]}..."
        elif tool_call.tool_name in ("pandas_transform", "pandas_query"):
            op = tool_call.parameters.get("operation", "transform")
            return f"Pandas {op}"
        else:
            return f"{tool_call.tool_name}({', '.join(f'{k}={v}' for k, v in list(tool_call.parameters.items())[:3])})"

    def detect_derivation(
        self, artifact: ArtifactNode, existing_artifacts: Dict[str, ArtifactNode]
    ) -> Optional[List[str]]:
        """Detect if a DataFrame is derived from an existing one."""
        if artifact.artifact_type != ArtifactType.DATAFRAME:
            return None
        if not artifact.schema or "columns" not in artifact.schema:
            return None

        new_cols = set(artifact.schema["columns"])
        parents = []

        for aid, existing in existing_artifacts.items():
            if existing.artifact_type != ArtifactType.DATAFRAME:
                continue
            if not existing.schema or "columns" not in existing.schema:
                continue
            existing_cols = set(existing.schema["columns"])

            # If the new artifact's columns are a subset, it's likely derived
            if new_cols.issubset(existing_cols) and len(new_cols) < len(existing_cols):
                parents.append(aid)
            # If there's significant column overlap, might be a join/merge result
            elif len(new_cols & existing_cols) / max(len(existing_cols), 1) > 0.5:
                parents.append(aid)

        return parents if parents else None
```

### 7.3 Software Engineering Adapter (Sketch — Implement Fully)

```python
class SoftwareEngineeringAdapter(DomainAdapter):
    """Adapter for coding assistants (code execution, file ops, testing)."""

    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id):
        # Map: code_executor → CODE_OUTPUT, file_reader → DOCUMENT,
        # test_runner → CODE_OUTPUT, git_diff → RAW_TEXT
        ...

    def extract_entities(self, text):
        # Extract: file paths, function names, class names, error types,
        # package names, variable names
        ...

    def compact_representation(self, artifact, max_tokens=200):
        # Code: language + line count + key function signatures
        # Test results: pass/fail counts + failing test names
        # File contents: path + first/last 10 lines
        ...
```

### 7.4 Research Assistant Adapter (Sketch — Implement Fully)

```python
class ResearchAdapter(DomainAdapter):
    """Adapter for research assistants (document retrieval, citation, analysis)."""

    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id):
        # Map: search → DOCUMENT, pdf_reader → DOCUMENT,
        # citation_extractor → JSON_DATA
        ...

    def extract_entities(self, text):
        # Extract: paper titles, author names, concepts, methodology terms,
        # year references, venue names
        ...
```

---

## 8. Public API Design

```python
from sessiongraph import SessionGraph, DataAnalyticsAdapter, SessionGraphConfig

# Configuration
config = SessionGraphConfig(
    context_budget=8000,              # max tokens for assembled context
    cluster_threshold=0.65,           # cosine similarity for cluster assignment
    cluster_merge_threshold=0.85,     # threshold for merging two clusters
    reference_similarity_threshold=0.70,  # semantic similarity for reference detection
    max_references=10,                # max references to detect per turn
    maintenance_interval=5,           # run maintenance every N turns
    decay_rate=0.01,                  # importance decay rate per hour
    budget_allocation={
        "cluster_summaries": 0.15,
        "recent_context": 0.15,
        "referenced_turns": 0.35,
        "referenced_artifacts": 0.25,
    },
    embedding_model="text-embedding-3-small",  # or any sentence-transformers model
    summary_model="gpt-4o-mini",               # for generating summaries
)

# Initialize
sg = SessionGraph(
    adapter=DataAnalyticsAdapter(),
    config=config,
)

# --- Main usage pattern ---

# 1. BEFORE a turn: get context for the LLM prompt
context = sg.get_context(user_query="Compare churn rates with regional revenue from earlier")
prompt = f"""You are a data analyst assistant.

{context.to_string()}

User: Compare churn rates with regional revenue from earlier
Assistant:"""

# 2. AFTER a turn: ingest the completed turn
turn = sg.ingest_turn(
    user_query="Compare churn rates with regional revenue from earlier",
    tool_calls=[
        ToolCallRecord(
            tool_name="pandas_transform",
            parameters={"operation": "merge", "left": "churn_rates", "right": "revenue_by_region"},
            result_summary="Merged churn rates with revenue data, 12 rows",
        )
    ],
    agent_response="Here's the comparison of churn rates vs. regional revenue...",
    tool_outputs=[merged_dataframe],  # the actual pandas DataFrame
)

# --- Utility methods ---

# Get session overview
overview = sg.get_session_overview()  # returns all cluster summaries

# Get specific turn details
turn = sg.get_turn(turn_id=3)

# Get a specific artifact
artifact = sg.get_artifact("art_1_sql_executor_a3b2c1")

# Get data lineage for an artifact
lineage = sg.get_lineage("art_10_pandas_transform_d4e5f6")
# Returns: [parent_artifact_id, grandparent_artifact_id, ...]

# Export session graph for debugging/visualization
graph_data = sg.export_graph()  # returns networkx-compatible dict

# Serialize/deserialize (for session persistence)
state = sg.serialize()  # returns JSON-serializable dict
sg2 = SessionGraph.deserialize(state, adapter=DataAnalyticsAdapter())
```

---

## 9. Worked Example: 12-Turn Data Analytics Session

This section traces through the full lifecycle to show exactly how each component behaves. **Use this as your primary integration test — if your implementation produces the correct behavior for this example, it's working.**

```
Turn 1: "Load the Q3 sales data from the warehouse"
  Embedding: [0.23, 0.45, ...] (1536-dim)
  Cluster assignment: No clusters exist → create Cluster_0 "Sales data loading"
  Tool: sql_executor(query="SELECT * FROM sales WHERE quarter='Q3'")
  Artifact A1: DataFrame(500×12), schema={columns: [region, product, revenue, ...]}
  TurnNode: summary="Loaded Q3 sales data, 500 records across 12 columns including region and revenue"
  Cluster_0 summary: "Loaded Q3 sales data from warehouse, 500 records, 12 columns."

Turn 2: "Show me the top 5 regions by revenue"
  Embedding: [0.25, 0.44, ...]
  Cluster assignment: cosine_sim with Cluster_0 = 0.88 → assign to Cluster_0
  Reference detection: semantic similarity to Turn 1 = 0.82 → references Turn 1
  Tool: pandas_transform(operation="groupby", columns=["region"], agg="sum(revenue)")
  Artifact A2: DataFrame(5×3), derived_from=[A1]
  TurnNode: summary="Grouped sales by region, top 5: West ($2.1M), East ($1.9M), ..."
  Cluster_0 summary updated: "Sales data analysis: loaded Q3 data (500 rows), identified top 5 regions by revenue — West leads at $2.1M."

Turn 3: "Now load the customer churn dataset"
  Embedding: [0.67, 0.12, ...]
  Cluster assignment: cosine_sim with Cluster_0 = 0.31 → below threshold → create Cluster_1 "Churn analysis"
  Reference detection: no significant references
  Tool: sql_executor(query="SELECT * FROM customer_churn")
  Artifact B1: DataFrame(800×8)
  Cluster_1 summary: "Loaded customer churn dataset, 800 records."

Turns 4-8: [Various churn analyses, all assigned to Cluster_1]
  Cluster_1 summary evolves: "Churn analysis: loaded 800 customer records. Overall churn rate 23%. Correlated with tenure (r=-0.45) and support tickets (r=0.62). Segmented into 4 groups by risk level."

Turn 9: "Compare the churn rates with the regional revenue from earlier"

  *** THIS IS THE CRITICAL TURN ***

  get_context() is called BEFORE the turn executes:

  Embedding: [0.44, 0.33, ...]
  Reference detection:
    - explicit_pattern: "from earlier" matches temporal_back_reference (score=0.9)
    - semantic: similarity to Turn 2 = 0.73 (score=0.73)
    - entity_overlap: "revenue" and "region" overlap with A2's schema (score=0.72)
    - recency: Turn 8 (score=0.6)

  Context assembly (budget=8000 tokens):
    cluster_summaries (1200 tokens):
      "Sales Analysis (Turns 1,2): Loaded Q3 data, top 5 regions, West leads at $2.1M"
      "Churn Analysis (Turns 3-8): 800 customers, 23% churn, correlated with tenure..."
    referenced_turns (2800 tokens):
      Turn 2: "User asked top 5 regions by revenue. Tool: pandas groupby. Result: 5 regions."
      Turn 5: "User asked churn rate by segment. Tool: pandas groupby. Result: 4 segments."
    referenced_artifacts (2000 tokens):
      A2: DataFrame(5×3) [FULL DATA — only 5 rows, fits easily]
        Region | Revenue  | Count
        West   | 2100000  | 145
        East   | 1890000  | 132
        ...
      Churn_by_segment artifact: DataFrame(4×2) [FULL DATA]
        Segment | ChurnRate
        Premium | 0.12
        ...
    recent_context (1200 tokens):
      Turn 8: summary + response

  This context gives the LLM everything it needs to correctly join/compare the data.

Turn 10: "Actually, re-run the revenue query but filter for Q4 instead"
  Reference detection:
    - explicit_pattern: "re-run" + "query" matches modification (score=0.9)
    - entity_overlap: "revenue" overlaps with A1 and A2 (score=0.75)

  Context assembly includes:
    - A1's tool_params: {"query": "SELECT * FROM sales WHERE quarter='Q3'"}
    → The LLM can see the exact SQL and modify Q3 → Q4
```

---

## 10. Configuration & Hyperparameters

```python
@dataclass
class SessionGraphConfig:
    # Context budget
    context_budget: int = 8000           # tokens for assembled context

    # Clustering
    cluster_threshold: float = 0.65      # min similarity to join existing cluster
    cluster_merge_threshold: float = 0.85 # min similarity to merge two clusters
    max_clusters: int = 20               # max clusters before forced merging

    # Reference detection
    reference_similarity_threshold: float = 0.70
    max_references: int = 10

    # Maintenance
    maintenance_interval: int = 5        # run maintenance every N turns
    decay_rate: float = 0.01             # importance decay per hour

    # Budget allocation (must sum to ≤ 0.90, leaving 10% for overhead)
    budget_allocation: Dict[str, float] = field(default_factory=lambda: {
        "cluster_summaries": 0.15,
        "recent_context": 0.15,
        "referenced_turns": 0.35,
        "referenced_artifacts": 0.25,
    })

    # Models
    embedding_model: str = "text-embedding-3-small"
    summary_model: str = "gpt-4o-mini"

    # Artifact storage
    max_artifact_size_bytes: int = 50_000_000  # 50MB per artifact
    compact_repr_max_tokens: int = 200
```

---

## 11. Package Structure

```
sessiongraph/
├── __init__.py              # public API exports
├── core/
│   ├── __init__.py
│   ├── graph.py             # SessionGraph main class
│   ├── config.py            # SessionGraphConfig
│   ├── types.py             # all dataclasses (ArtifactNode, TurnNode, etc.)
│   └── edges.py             # Edge, EdgeType
├── schemas.py               # (v3) Pydantic decision + Memory schemas
├── operations/
│   ├── __init__.py
│   ├── ingestion.py         # turn processing pipeline
│   ├── clustering.py        # cluster assignment (hybrid shortlist->LLM) + maintenance
│   ├── retrieval/           # (v3) the smart retrieval cascade — replaces reference.py/assembly.py
│   │   ├── __init__.py
│   │   ├── retriever.py     # Retriever: runs the layer cascade -> Memory
│   │   ├── recency_gate.py  # Layer 0
│   │   ├── cluster_router.py# Layer 1
│   │   ├── turn_selector.py # Layer 2
│   │   ├── fragmenter.py    # Layer 3 (artifact fragment extraction)
│   │   └── shortlist.py     # shortlist-all-if-few / cap-if-many helper
│   ├── reference.py         # SUPERSEDED (kept for ablation/back-compat)
│   ├── assembly.py          # SUPERSEDED (kept for ablation/back-compat)
│   └── summarization.py     # LLM-based summary generation
├── adapters/
│   ├── __init__.py
│   ├── base.py              # DomainAdapter ABC
│   ├── data_analytics.py    # DataAnalyticsAdapter
│   ├── software_eng.py      # SoftwareEngineeringAdapter
│   └── research.py          # ResearchAdapter
├── embeddings/
│   ├── __init__.py
│   ├── base.py              # EmbeddingModel ABC
│   ├── openai.py            # OpenAI embeddings
│   └── sentence_transformers.py  # local models
├── llm/
│   ├── __init__.py
│   ├── base.py              # LLMInterface ABC
│   ├── openai.py            # OpenAI chat completions
│   └── anthropic.py         # Anthropic Claude
├── utils/
│   ├── __init__.py
│   ├── tokens.py            # token counting
│   ├── serialization.py     # serialize/deserialize
│   └── visualization.py     # graph visualization helpers
└── tests/
    ├── test_graph.py
    ├── test_clustering.py
    ├── test_reference.py
    ├── test_assembly.py
    ├── test_adapters.py
    └── fixtures/             # test data (sample sessions, DataFrames)
```

---

## 12. Dependencies

```
# Core
numpy>=1.24
dataclasses-json>=0.6     # for serialization
pydantic>=2.7             # (v3) structured retrieval decisions + Memory schema

# Embeddings (one of)
openai>=1.0               # for OpenAI embeddings
sentence-transformers>=2.2  # for local embeddings

# LLM (one of)
openai>=1.0               # for OpenAI summaries
anthropic>=0.20           # for Claude summaries

# Optional
pandas>=2.0               # for DataAnalyticsAdapter
tiktoken>=0.5             # for accurate token counting
networkx>=3.0             # for graph export/visualization
```

---

## 13. Testing Strategy

### Unit Tests
- `test_clustering.py`: Test cluster creation, assignment, merging, splitting with synthetic embeddings
- `test_reference.py`: Test each reference detection method (explicit patterns, semantic similarity, entity overlap) independently
- `test_assembly.py`: Test budget allocation, truncation, artifact rendering at different budget levels
- `test_adapters.py`: Test each adapter's extract_artifact, compact_representation, entity extraction

### Integration Tests
- `test_graph.py`: Full 12-turn session walkthrough (the worked example from Section 9)
- Test that context at Turn 9 contains the correct artifacts from Turn 1-2
- Test that context at Turn 10 contains the SQL query from Turn 1
- Test context budget is never exceeded

### Property Tests
- Context token count never exceeds budget
- Every artifact is reachable from its producing turn via graph edges
- Cluster assignments are deterministic given the same embeddings
- Serialization round-trips produce identical graphs

### Benchmark Tests
- Measure retrieval latency at 10, 50, 100 turns
- Measure memory usage at 10, 50, 100 turns
- Measure context assembly time at different budget levels

---

## 14. Research Context (Why This Matters)

This library is the core contribution of an **AAAI 2027 paper submission** (deadline: July 28, 2026). The paper will evaluate SessionGraph against multiple baselines (Sliding Window, Window+Summary, HiAgent, ReSum, LangMem, A-Mem) on a new benchmark (ToolTurnBench) and existing benchmarks (BFCL-V3, AppWorld).

The key claims we need the prototype to support:
1. SessionGraph retrieves the right context (high context recall) within a fixed token budget
2. Hallucination rate stays flat as sessions grow (baselines degrade)
3. Each component (clustering, reference detection, artifacts, budget allocation) is necessary (ablation study)
4. The system works across domains (data analytics, software engineering, research)

**Implementation priority:** Get the core pipeline working end-to-end first (ingest → detect → assemble → retrieve), then optimize. The 12-turn worked example passing is the first milestone.
