"""Syringe: the top-level session-memory object.

Public surface:
    draw(user_query) -> Dose          # before a turn: assemble context
    inject(...) -> TurnNode           # after a turn: ingest it
    get_session_overview(), get_turn(), get_artifact(), get_lineage()
    serialize() / deserialize()
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from ..embeddings.base import EmbeddingModel
from ..llm.base import LLMInterface
from ..llm.extractive import ExtractiveLLM
from ..operations.summarization import Summarizer
from ..protocols.base import Protocol
from ..utils.similarity import cosine_similarity
from ..utils.tokens import count_tokens
from .config import SyringeConfig
from .edges import Edge, EdgeType
from .types import (
    ArtifactNode,
    Dose,
    ToolCallRecord,
    TopicCluster,
    TurnNode,
)


class Syringe:
    def __init__(
        self,
        protocol: Protocol,
        embedding_model: EmbeddingModel,
        config: Optional[SyringeConfig] = None,
        llm: Optional[LLMInterface] = None,
        summary_llm: Optional[LLMInterface] = None,
        reasoning_llm: Optional[LLMInterface] = None,
        retrieval_llm: Optional[LLMInterface] = None,
    ):
        """Two-tier LLM routing (v3):

        - ``summary_llm`` (light): turn/cluster summaries + cheap cascade
          decisions (recency gate, cluster routing & assignment).
        - ``reasoning_llm`` (heavier): turn selection + artifact fragmenting.

        Back-compat: ``llm`` seeds both tiers if the specific ones aren't given;
        ``retrieval_llm`` is an alias that seeds both cascade tiers.
        """
        self.protocol = protocol
        self.embedding_model = embedding_model
        self.config = config or SyringeConfig()

        base = llm or ExtractiveLLM()
        self.llm = base
        self.summary_llm = summary_llm or retrieval_llm or base
        self.reasoning_llm = reasoning_llm or retrieval_llm or base
        # Back-compat attribute used by older call sites/tests.
        self.retrieval_llm = self.reasoning_llm

        self.turns: Dict[int, TurnNode] = {}
        self.artifacts: Dict[str, ArtifactNode] = {}
        self.clusters: Dict[str, TopicCluster] = {}
        self.edges: List[Edge] = []
        self.system_messages: List[Any] = []      # session metadata, excluded from memory
        self._observe_buffer: List[Any] = []       # streaming-ingestion buffer (observe/flush)
        self._turn_counter = 0

        # v3 smart-retrieval cascade (spec §6.3-NEW).
        from ..operations.retrieval import Retriever
        self.retriever = Retriever()
        # Summaries use the light tier.
        self.summarizer = Summarizer(self.summary_llm, self.config)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def draw(self, user_query: str) -> Dose:
        """Assemble a context Dose for an upcoming turn (read-only).

        v3: runs the hierarchical LLM retrieval cascade and renders the resulting
        ``Memory`` into a ``Dose``. A self-contained turn yields an empty Dose
        (zero injected memory)."""
        memory = self.retriever.retrieve(user_query, self)
        return self._memory_to_dose(memory)

    def _memory_to_dose(self, memory) -> Dose:
        """Render a cascade Memory into the stable Dose surface."""
        from ..utils.tokens import count_tokens
        dose = Dose()
        dose.metadata["memory"] = memory
        dose.metadata["used_memory"] = memory.used_memory
        dose.metadata["cascade_trace"] = memory.cascade_trace
        if memory.is_empty():
            return dose  # nothing injected

        turn_lines, artifact_blocks, recent_lines = [], [], []
        for item in memory.items:
            if item.kind == "artifact_fragment":
                artifact_blocks.append(
                    f"[Artifact {item.source_artifact_id} from Turn {item.source_turn_id}]\n"
                    f"{item.content}")
                if item.source_turn_id is not None:
                    dose.referenced_artifact_ids.append(item.source_artifact_id)
            elif item.kind == "recent":
                recent_lines.append(item.content)
                if item.source_turn_id is not None:
                    dose.referenced_turn_ids.append(item.source_turn_id)
            else:  # "turn"
                turn_lines.append(item.content)
                if item.source_turn_id is not None:
                    dose.referenced_turn_ids.append(item.source_turn_id)

        if turn_lines:
            txt = "\n\n".join(turn_lines)
            dose.add_section("referenced_turns", txt, count_tokens(txt))
        if artifact_blocks:
            txt = "\n\n".join(artifact_blocks)
            dose.add_section("referenced_artifacts", txt, count_tokens(txt))
        if recent_lines:
            txt = "\n\n".join(recent_lines)
            dose.add_section("recent_context", txt, count_tokens(txt))
        dose.referenced_turn_ids = list(dict.fromkeys(dose.referenced_turn_ids))
        dose.referenced_artifact_ids = list(dict.fromkeys(dose.referenced_artifact_ids))
        return dose

    def inject(
        self,
        user_query: str,
        tool_calls: Optional[List[ToolCallRecord]] = None,
        agent_response: str = "",
        tool_outputs: Optional[List[Any]] = None,
    ) -> TurnNode:
        """Ingest a completed turn (LEGACY positional shape).

        Back-compat shim: kept so every existing adapter/test keeps working. New
        code should prefer ``inject_messages`` (the open message-list path). This
        builds the same TurnNode via the shared ``_ingest_exchange`` core."""
        return self._ingest_exchange(
            user_query=user_query,
            tool_calls=tool_calls or [],
            agent_response=agent_response,
            tool_outputs=tool_outputs,
            messages=None,
        )

    def inject_messages(self, messages: "list") -> TurnNode:
        """Ingest ONE exchange given as a message list (the primary path).

        ``messages`` is a list of ``Message`` (or OpenAI-shape dicts) forming one
        exchange (user -> chained assistant/tool steps -> final assistant). Artifact
        tier activates iff a ``tool`` message is present (schema-driven). System
        messages, if any, are stored as session metadata and excluded from memory."""
        from .messages import (coerce_message, extract_system_messages,
                               exchange_user_text, exchange_final_response,
                               exchange_tool_messages, exchange_tool_calls)
        exchange = [coerce_message(m) for m in messages]
        for sysm in extract_system_messages(exchange):
            self.system_messages.append(sysm)
        exchange = [m for m in exchange if m.role != "system"]
        if not exchange:
            raise ValueError("inject_messages: exchange has no non-system messages")

        user_query = exchange_user_text(exchange)
        agent_response = exchange_final_response(exchange)
        # Build ToolCallRecords + paired raw outputs from the exchange's tool msgs
        # (schema-driven activation: only tool messages yield artifacts).
        tool_msgs = exchange_tool_messages(exchange)
        raw_calls = exchange_tool_calls(exchange)
        tool_calls: List[ToolCallRecord] = []
        tool_outputs: List[Any] = []
        for i, tm in enumerate(tool_msgs):
            name = tm.name or (_call_name(raw_calls[i]) if i < len(raw_calls) else "tool")
            params = _call_args(raw_calls[i]) if i < len(raw_calls) else {}
            tool_calls.append(ToolCallRecord(tool_name=name, parameters=params))
            # prefer a raw output object (metadata) over the text content
            tool_outputs.append(tm.metadata.get("raw_output", tm.content))

        return self._ingest_exchange(
            user_query=user_query, tool_calls=tool_calls,
            agent_response=agent_response, tool_outputs=tool_outputs or None,
            messages=exchange,
        )

    def observe(self, message: "object") -> Optional[TurnNode]:
        """Streaming ingestion: buffer messages, flush a TurnNode when the next
        ``user`` message starts a new exchange. Returns the flushed TurnNode (the
        PREVIOUS exchange) or None while still buffering. Call ``flush()`` at end."""
        from .messages import coerce_message
        m = coerce_message(message)
        if m.role == "system":
            self.system_messages.append(m)
            return None
        flushed = None
        if m.role == "user" and self._observe_buffer:
            flushed = self.inject_messages(self._observe_buffer)
            self._observe_buffer = []
        self._observe_buffer.append(m)
        return flushed

    def flush(self) -> Optional[TurnNode]:
        """Flush any buffered ``observe`` messages as a final exchange."""
        if self._observe_buffer:
            turn = self.inject_messages(self._observe_buffer)
            self._observe_buffer = []
            return turn
        return None

    def _ingest_exchange(
        self,
        user_query: str,
        tool_calls: List[ToolCallRecord],
        agent_response: str,
        tool_outputs: Optional[List[Any]],
        messages: "Optional[list]",
    ) -> TurnNode:
        """Shared ingestion core for both inject() and inject_messages(). Identical
        behavior to the original inject() — this is the single source of truth."""
        turn_id = self._next_turn_id()

        query_embedding = self.embedding_model.embed(user_query)
        cluster_id = self._assign_cluster(user_query, query_embedding)

        artifact_ids = self._store_artifacts(turn_id, tool_calls, tool_outputs)

        for tc in tool_calls:
            if not tc.result_summary:
                tc.result_summary = self.protocol.summarize_tool_call(tc)

        turn_summary = self._generate_turn_summary(user_query, tool_calls,
                                                    agent_response, messages)
        turn = TurnNode(
            turn_id=turn_id,
            user_query=user_query,
            user_query_embedding=query_embedding,
            tool_calls=tool_calls,
            artifact_ids=artifact_ids,
            agent_response=agent_response,
            turn_summary=turn_summary,
            cluster_id=cluster_id,
            token_count=count_tokens(user_query + agent_response),
        )
        turn.messages = messages  # source-of-truth exchange (None for legacy path)

        # Per-turn metadata (Win 3): cheap extractive entities + keyphrases (no LLM by
        # default) + a multi-vector KEY embedding = embed(turn + entities + keyphrases),
        # so entity/keyphrase matches get a retrieval pathway beyond the raw query.
        if getattr(self.config, "extract_metadata", True):
            from ..operations.metadata import extract_turn_metadata, build_enriched_key
            ents, kps = extract_turn_metadata(user_query)
            turn.entities, turn.keyphrases = ents, kps
            key_text = build_enriched_key(user_query, ents, kps)
            try:
                turn.enriched_key_embedding = self.embedding_model.embed(key_text)
            except Exception:
                turn.enriched_key_embedding = None

        # Linked-list spine (Win 1a): point this turn back to the immediately prior
        # turn and forward-link that prior turn to this one. This linear order is
        # independent of clustering, so retrieval can always walk the real
        # conversation flow regardless of how turns scattered across clusters.
        if self.turns:
            prev_id = max(self.turns)        # most-recently ingested turn id
            turn.prev_turn_id = prev_id
            self.turns[prev_id].next_turn_id = turn_id
        self.turns[turn_id] = turn

        cluster = self.clusters[cluster_id]
        cluster.turn_ids.append(turn_id)
        cluster.update_centroid(query_embedding)
        cluster.key_artifact_ids.extend(artifact_ids)
        cluster.importance_score = 1.0
        if self.config.generate_summaries:
            cluster.summary = self.summarizer.update_cluster_summary(cluster, turn)
        else:
            cluster.summary = self._extractive_cluster_summary(cluster)

        from ..utils.tracelog import log_step
        log_step("inject", turn_id=turn_id, cluster_id=cluster_id,
                 user_query=user_query, turn_summary=turn_summary,
                 n_clusters=len(self.clusters), n_turns=len(self.turns))

        self._wire_edges(turn_id, cluster_id, artifact_ids)
        self._wire_reference_links(turn)

        if self.config.use_clustering and turn_id % self.config.maintenance_interval == 0:
            self._maintain_clusters()

        return turn

    def _wire_reference_links(self, turn: "TurnNode") -> None:
        """Inter-cluster reference links (Win 1b): connect this turn to the most
        embedding-similar PRIOR turns above a threshold (bidirectional). These links
        bridge clusters — one conversation thread scatters across clusters as its topic
        drifts, but pairwise similarity links survive that drift, so retrieval can reach
        related evidence regardless of which cluster it landed in (the N3 scatter fix;
        A-Mem's linking insight). Domain-general: same mechanism connects conversational
        entity-mentions and tool data-flow (similar tool outputs/queries)."""
        if not getattr(self.config, "use_reference_links", True):
            return
        emb = turn.user_query_embedding
        if emb is None or len(self.turns) <= 1:
            return
        m = getattr(self.config, "reference_link_m", 3)
        thr = getattr(self.config, "reference_link_threshold", 0.5)
        my_ents = {e.lower() for e in turn.entities}
        scored = []
        for tid, other in self.turns.items():
            if tid == turn.turn_id or other.user_query_embedding is None:
                continue
            sim = cosine_similarity(emb, other.user_query_embedding)
            # ENTITY-OVERLAP boost (Win 3 feeds Win 1b): turns naming the same entity
            # ("Caroline") are linked even if embeddings drifted — directly bridges a
            # thread that scattered by topic but shares a subject.
            shared = my_ents & {e.lower() for e in other.entities}
            if shared:
                sim = max(sim, thr)  # ensure an entity-shared pair clears the bar
            if sim >= thr:
                scored.append((sim, tid))
        scored.sort(reverse=True)
        for _sim, tid in scored[:m]:
            if tid not in turn.references:
                turn.references.append(tid)
            if turn.turn_id not in self.turns[tid].references:   # bidirectional
                self.turns[tid].references.append(turn.turn_id)

    # Backwards-friendly aliases.
    get_context = draw
    ingest = inject
    ingest_turn = inject

    def get_session_overview(self) -> str:
        clusters = sorted(self.clusters.values(), key=lambda c: c.importance_score, reverse=True)
        return "\n".join(
            f"**{c.label}** (Turns {', '.join(map(str, c.turn_ids))}): {c.summary}"
            for c in clusters
        )

    def get_turn(self, turn_id: int) -> Optional[TurnNode]:
        return self.turns.get(turn_id)

    def get_artifact(self, artifact_id: str) -> Optional[ArtifactNode]:
        return self.artifacts.get(artifact_id)

    def get_lineage(self, artifact_id: str) -> List[str]:
        """Return ancestor artifact_ids (parents, grandparents, ...)."""
        lineage: List[str] = []
        frontier = [artifact_id]
        seen = {artifact_id}
        while frontier:
            current = frontier.pop(0)
            artifact = self.artifacts.get(current)
            if not artifact or not artifact.derived_from:
                continue
            for parent in artifact.derived_from:
                if parent not in seen:
                    seen.add(parent)
                    lineage.append(parent)
                    frontier.append(parent)
        return lineage

    def export_graph(self) -> Dict[str, Any]:
        """Return a networkx-compatible node/edge dict for visualization."""
        nodes = []
        for cid, c in self.clusters.items():
            nodes.append({"id": cid, "tier": 1, "label": c.label})
        for tid, t in self.turns.items():
            nodes.append({"id": str(tid), "tier": 2, "label": t.turn_summary[:40]})
        for aid, a in self.artifacts.items():
            nodes.append({"id": aid, "tier": 3, "label": a.artifact_type.value})
        edges = [
            {"source": e.source_id, "target": e.target_id,
             "type": e.edge_type.value, "weight": e.weight}
            for e in self.edges
        ]
        return {"nodes": nodes, "edges": edges}

    # ------------------------------------------------------------------ #
    # Ingestion helpers
    # ------------------------------------------------------------------ #

    def _next_turn_id(self) -> int:
        tid = self._turn_counter
        self._turn_counter += 1
        return tid

    def _store_artifacts(self, turn_id, tool_calls, tool_outputs) -> List[str]:
        artifact_ids: List[str] = []
        if not tool_outputs:
            return artifact_ids
        for i, tc in enumerate(tool_calls):
            raw_output = tool_outputs[i] if i < len(tool_outputs) else None
            if raw_output is None:
                continue
            artifact = self.protocol.extract_artifact(
                tool_name=tc.tool_name,
                tool_params=tc.parameters,
                tool_output=raw_output,
                turn_id=turn_id,
            )
            # Derivation detection (against artifacts that already exist).
            # Ablation: w/o lineage -> skip derived-from tracking.
            if self.config.use_lineage:
                parents = self.protocol.detect_derivation(artifact, self.artifacts)
                if parents:
                    artifact.derived_from = parents

            self.artifacts[artifact.artifact_id] = artifact
            artifact_ids.append(artifact.artifact_id)
            tc.artifact_id = artifact.artifact_id

            if artifact.derived_from:
                for parent_id in artifact.derived_from:
                    self.edges.append(Edge(artifact.artifact_id, parent_id,
                                           EdgeType.ARTIFACT_DERIVED_FROM))
        return artifact_ids

    def _generate_turn_summary(self, user_query, tool_calls, agent_response,
                               messages=None) -> str:
        if self.config.generate_summaries:
            return self.summarizer.turn_summary(user_query, tool_calls,
                                                agent_response, messages)
        # extractive fallback (no LLM): render the exchange if present, else fields
        if messages:
            from .messages import render_exchange
            return render_exchange(messages, max_chars=300)
        tools = "; ".join(tc.result_summary or tc.tool_name for tc in tool_calls)
        base = user_query
        if tools:
            base += f" | tools: {tools}"
        if agent_response:
            base += f" | {agent_response[:120]}"
        return base[:300]

    def _extractive_cluster_summary(self, cluster: TopicCluster) -> str:
        turn_summaries = [self.turns[tid].turn_summary for tid in cluster.turn_ids if tid in self.turns]
        return " ".join(turn_summaries)[:600]

    def _wire_edges(self, turn_id, cluster_id, artifact_ids):
        # Structural edges only. v3 retrieval is decided at draw() time by the
        # cascade, so we no longer precompute reference edges at ingest. (Lineage
        # / ARTIFACT_DERIVED_FROM edges are created in _store_artifacts.)
        self.edges.append(Edge(cluster_id, str(turn_id), EdgeType.CLUSTER_CONTAINS_TURN))
        for aid in artifact_ids:
            self.edges.append(Edge(str(turn_id), aid, EdgeType.TURN_PRODUCED_ARTIFACT))

    # ------------------------------------------------------------------ #
    # Clustering
    # ------------------------------------------------------------------ #

    def _assign_cluster(self, user_query: str, embedding: np.ndarray) -> str:
        # Ablation: w/o clustering -> a single flat bucket holds every turn.
        if not self.config.use_clustering:
            if not self.clusters:
                cid = self._create_new_cluster(user_query, embedding)
                self.clusters[cid].label = "Session"
                return cid
            return next(iter(self.clusters))

        if not self.clusters:
            return self._create_new_cluster(user_query, embedding)

        # v3: hybrid shortlist -> LLM decides which cluster to join (or new).
        if self.config.llm_cluster_assignment:
            from ..operations.retrieval.cluster_assign import decide_cluster_assignment
            decision = decide_cluster_assignment(user_query, embedding, self)
            if decision.cluster_id and decision.cluster_id in self.clusters:
                return decision.cluster_id
            return self._create_new_cluster(user_query, embedding)

        # Fallback: cosine-threshold assignment (offline / ablation).
        best_cluster_id = None
        best_similarity = -1.0
        for cluster_id, cluster in self.clusters.items():
            if cluster.centroid is not None:
                sim = cosine_similarity(embedding, cluster.centroid)
                if sim > best_similarity:
                    best_similarity = sim
                    best_cluster_id = cluster_id

        if best_similarity >= self.config.cluster_threshold and best_cluster_id is not None:
            return best_cluster_id
        return self._create_new_cluster(user_query, embedding)

    def _create_new_cluster(self, user_query: str, embedding: np.ndarray) -> str:
        cluster_id = f"cluster_{len(self.clusters)}"
        # ensure uniqueness even after merges/deletes
        while cluster_id in self.clusters:
            cluster_id += "_"
        cluster = TopicCluster(
            cluster_id=cluster_id,
            label=self.summarizer.cluster_label(user_query),
            turn_count=0,
            importance_score=1.0,
        )
        self.clusters[cluster_id] = cluster
        return cluster_id

    def _maintain_clusters(self):
        cluster_ids = list(self.clusters.keys())
        merged = set()
        for i, c1_id in enumerate(cluster_ids):
            if c1_id in merged:
                continue
            for c2_id in cluster_ids[i + 1:]:
                if c2_id in merged:
                    continue
                c1, c2 = self.clusters[c1_id], self.clusters[c2_id]
                if c1.centroid is not None and c2.centroid is not None:
                    if cosine_similarity(c1.centroid, c2.centroid) > self.config.cluster_merge_threshold:
                        self._merge_clusters(c1, c2)
                        merged.add(c2_id)
        for cid in merged:
            del self.clusters[cid]

        # Split oversized clusters AFTER merge (so we don't split a just-merged one on the same pass).
        if getattr(self.config, "enable_cluster_split", True):
            self._split_oversized_clusters()

        for cluster in self.clusters.values():
            age_hours = (datetime.now() - cluster.last_updated).total_seconds() / 3600
            cluster.importance_score *= math.exp(-self.config.decay_rate * age_hours)

    # ------------------------------------------------------------------ #
    # Re-clustering split
    # ------------------------------------------------------------------ #

    _SPLIT_P2_PROMPT = """A topic cluster has grown too large and been split into sub-groups. \
Decide where each sub-group should go.

PARENT CLUSTER: [{parent_id}] {parent_label}
{parent_summary}

SUB-GROUPS (candidate sub-divisions):
{subgroups}

OTHER EXISTING CLUSTERS (possible merge targets):
{others}

For each sub-group, choose one action:
  "keep"       → keep as a new distinct cluster (split off from parent)
  "merge_into" → absorb into an existing cluster (set target_cluster_id)
  "new"        → form a brand-new cluster on a genuinely distinct topic

Rules:
- Merge into an existing cluster only when the sub-group is clearly on the same topic.
- Prefer "keep" (new split) when in doubt.
- Every sub-group must get exactly one assignment.
- For "merge_into", target_cluster_id must be one of the OTHER EXISTING CLUSTERS above.
- Provide a short label and reasoning for each."""

    def _split_oversized_clusters(self):
        """P1 + P2: split any cluster exceeding split_turn_limit."""
        limit = getattr(self.config, "split_turn_limit", 30)
        max_sg = getattr(self.config, "split_max_subgroups", 3)
        # Collect candidates (snapshot; we may mutate self.clusters during loop).
        candidates = [
            c for c in list(self.clusters.values()) if len(c.turn_ids) >= limit
        ]
        for parent in candidates:
            if parent.cluster_id not in self.clusters:
                continue  # already deleted by a prior iteration
            self._do_split(parent, max_sg)

    def _do_split(self, parent: TopicCluster, max_subgroups: int):
        """Split one oversized cluster via P1 (2-means) + P2 (1 LLM call)."""
        turn_ids = [t for t in parent.turn_ids if t in self.turns]
        if len(turn_ids) < 4:
            return  # too small to split meaningfully

        # ---- P1: deterministic sub-grouping via 2-means on embeddings ----
        embs = []
        valid_ids = []
        for tid in turn_ids:
            t = self.turns[tid]
            e = t.enriched_key_embedding if t.enriched_key_embedding is not None else t.user_query_embedding
            if e is not None:
                embs.append(e)
                valid_ids.append(tid)

        if len(embs) < 4:
            return

        emb_matrix = np.array(embs)
        k = min(max_subgroups, 2)  # start with 2-means; could extend to 3 later

        # Simple k-means (max 20 iters) — no sklearn dependency.
        rng = np.random.default_rng(seed=42)
        indices = rng.choice(len(emb_matrix), size=k, replace=False)
        centroids = emb_matrix[indices].copy()
        labels = np.zeros(len(emb_matrix), dtype=int)
        for _ in range(20):
            # assign
            sims = emb_matrix @ centroids.T  # (n, k)
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            # update centroids
            for j in range(k):
                mask = labels == j
                if mask.any():
                    centroids[j] = emb_matrix[mask].mean(axis=0)

        # Build sub-groups: list of (turn_id list, centroid, extractive summary).
        subgroups = []
        for j in range(k):
            sg_ids = [valid_ids[i] for i, lbl in enumerate(labels) if lbl == j]
            if not sg_ids:
                continue
            sg_turns = [self.turns[tid] for tid in sg_ids]
            sg_centroid = centroids[j]
            # Extractive summary: first non-empty user query from the group.
            first_query = next(
                (t.user_query[:120] for t in sg_turns if t.user_query), "no summary"
            )
            subgroups.append({"ids": sg_ids, "centroid": sg_centroid, "summary": first_query})

        if len(subgroups) < 2:
            return  # degenerate split — all turns in one group, nothing to do

        # ---- P2: one LLM call to adjudicate destinations ----
        other_clusters = [
            c for cid, c in self.clusters.items() if cid != parent.cluster_id
        ]
        sg_rendered = "\n".join(
            f"[SG{i}] ({len(sg['ids'])} turns) \"{sg['summary']}\""
            for i, sg in enumerate(subgroups)
        )
        others_rendered = "\n".join(
            f"[{c.cluster_id}] {c.label}: {c.summary or '(no summary)'}"
            for c in other_clusters[:10]  # cap at 10 to keep prompt bounded
        ) or "(none)"
        prompt = self._SPLIT_P2_PROMPT.format(
            parent_id=parent.cluster_id,
            parent_label=parent.label,
            parent_summary=parent.summary or "(no summary)",
            subgroups=sg_rendered,
            others=others_rendered,
        )
        from ..schemas import ClusterSplitDecision
        decision = self.summary_llm.generate_structured(
            prompt, ClusterSplitDecision, max_tokens=self.config.retrieval_max_tokens
        )

        valid_other_ids = {c.cluster_id for c in other_clusters}
        assignments = {a.subgroup_index: a for a in decision.assignments}

        # Build id→subgroup map for bulk reassignment.
        new_cluster_ids: Dict[int, Optional[str]] = {}  # sg_index → destination cluster_id or None=new
        for i, sg in enumerate(subgroups):
            assignment = assignments.get(i)
            if assignment is None:
                # LLM didn't assign this sub-group → default keep (form new cluster).
                action = "keep"
                target_id = None
                label = f"{parent.label} (split {i})"
            else:
                action = assignment.action
                target_id = assignment.target_cluster_id if action == "merge_into" else None
                label = assignment.label or f"{parent.label} (split {i})"

            # Hallucination guard on target.
            if action == "merge_into" and target_id not in valid_other_ids:
                action = "keep"
                target_id = None

            if action == "merge_into" and target_id:
                new_cluster_ids[i] = target_id
            else:
                # Create a new cluster for this sub-group.
                new_cid = f"cluster_{len(self.clusters)}"
                while new_cid in self.clusters:
                    new_cid += "_"
                new_cluster = TopicCluster(
                    cluster_id=new_cid,
                    label=label,
                    turn_count=0,
                    importance_score=parent.importance_score,
                )
                new_cluster.centroid = sg["centroid"]
                self.clusters[new_cid] = new_cluster
                new_cluster_ids[i] = new_cid

        # Reassign turns in bulk.
        for i, sg in enumerate(subgroups):
            dest_id = new_cluster_ids.get(i)
            if dest_id is None:
                continue
            dest = self.clusters[dest_id]
            for tid in sg["ids"]:
                if tid in parent.turn_ids:
                    parent.turn_ids.remove(tid)
                if tid not in dest.turn_ids:
                    dest.turn_ids.append(tid)
                dest.turn_count = len(dest.turn_ids)
                if tid in self.turns:
                    self.turns[tid].cluster_id = dest_id
            # Recompute centroid as mean of member embeddings.
            member_embs = []
            for tid in dest.turn_ids:
                t = self.turns.get(tid)
                if t:
                    e = t.enriched_key_embedding if t.enriched_key_embedding is not None else t.user_query_embedding
                    if e is not None:
                        member_embs.append(e)
            if member_embs:
                dest.centroid = np.mean(member_embs, axis=0)
            # Regenerate summary for the destination cluster.
            dest_turns = [self.turns[t] for t in dest.turn_ids if t in self.turns]
            if self.config.generate_summaries and dest_turns:
                dest.summary = self.summarizer.regenerate_cluster_summary(dest, dest_turns)
            dest.label = self.summarizer.cluster_label(dest.summary or dest.label)

        # Remove parent if it's now empty.
        if not parent.turn_ids:
            del self.clusters[parent.cluster_id]

    def _merge_clusters(self, keep: TopicCluster, absorb: TopicCluster):
        keep.turn_ids.extend(absorb.turn_ids)
        keep.key_artifact_ids.extend(absorb.key_artifact_ids)
        prev_count = keep.turn_count
        keep.turn_count += absorb.turn_count
        if keep.centroid is not None and absorb.centroid is not None and keep.turn_count > 0:
            keep.centroid = (
                keep.centroid * prev_count + absorb.centroid * absorb.turn_count
            ) / keep.turn_count
        turns = [self.turns[t] for t in keep.turn_ids if t in self.turns]
        if self.config.generate_summaries and turns:
            keep.summary = self.summarizer.regenerate_cluster_summary(keep, turns)
        else:
            keep.summary = self._extractive_cluster_summary(keep)
        keep.label = self.summarizer.cluster_label(keep.summary or keep.label)
        for tid in absorb.turn_ids:
            if tid in self.turns:
                self.turns[tid].cluster_id = keep.cluster_id

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #

    def serialize(self) -> Dict[str, Any]:
        from ..utils.serialization import serialize_state
        return serialize_state(self)

    @classmethod
    def deserialize(
        cls,
        state: Dict[str, Any],
        protocol: Protocol,
        embedding_model: EmbeddingModel,
        config: Optional[SyringeConfig] = None,
        llm: Optional[LLMInterface] = None,
    ) -> "Syringe":
        from ..utils.serialization import deserialize_state
        return deserialize_state(cls, state, protocol, embedding_model, config, llm)


# --------------------------------------------------------------------------- #
# Module helpers (OpenAI-shape tool_call parsing) — kept at module scope so they
# don't split the Syringe class body.
# --------------------------------------------------------------------------- #

def _call_name(tc: Any) -> str:
    """Extract a tool name from an OpenAI-shape tool_call dict (or object)."""
    if isinstance(tc, dict):
        return tc.get("name") or (tc.get("function") or {}).get("name") or "tool"
    return getattr(tc, "name", "tool")


def _call_args(tc: Any) -> Dict[str, Any]:
    """Extract tool arguments from an OpenAI-shape tool_call dict (or object)."""
    if isinstance(tc, dict):
        args = tc.get("arguments")
        if args is None:
            args = (tc.get("function") or {}).get("arguments")
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            try:
                import json
                return json.loads(args)
            except Exception:
                return {"_raw": args}
        return {}
    return {}
