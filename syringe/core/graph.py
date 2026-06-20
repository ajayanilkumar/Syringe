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
        """Ingest a completed turn into the session graph."""
        tool_calls = tool_calls or []
        turn_id = self._next_turn_id()

        query_embedding = self.embedding_model.embed(user_query)
        cluster_id = self._assign_cluster(user_query, query_embedding)

        artifact_ids = self._store_artifacts(turn_id, tool_calls, tool_outputs)

        for tc in tool_calls:
            if not tc.result_summary:
                tc.result_summary = self.protocol.summarize_tool_call(tc)

        turn_summary = self._generate_turn_summary(user_query, tool_calls, agent_response)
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

        if self.config.use_clustering and turn_id % self.config.maintenance_interval == 0:
            self._maintain_clusters()

        return turn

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

    def _generate_turn_summary(self, user_query, tool_calls, agent_response) -> str:
        if self.config.generate_summaries:
            return self.summarizer.turn_summary(user_query, tool_calls, agent_response)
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

        for cluster in self.clusters.values():
            age_hours = (datetime.now() - cluster.last_updated).total_seconds() / 3600
            cluster.importance_score *= math.exp(-self.config.decay_rate * age_hours)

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
