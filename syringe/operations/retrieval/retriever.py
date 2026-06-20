"""Retriever — orchestrates the v3 cascade into a Memory (spec §6.3-NEW).

    Layer 0 recency gate -> (early exit)
    Layer 1 cluster router -> (early exit if no clusters)
    Layer 2 turn selector
    Layer 3 artifact fragmenter
    -> compound into Memory (items + per-layer reasoning trace)

Early exits keep cost proportional to what's actually referenced and let a
self-contained turn inject NOTHING.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from ...schemas import Memory, MemoryItem
from ...utils.tracelog import log_step
from .cluster_router import run_cluster_router
from .fragmenter import run_fragmenter
from .recency_gate import run_recency_gate
from .turn_selector import run_turn_selector

if TYPE_CHECKING:
    from ...core.graph import Syringe


class Retriever:
    def retrieve(self, query: str, syringe: "Syringe") -> Memory:
        mem = Memory(items=[], used_memory=False, cascade_trace={})
        log_step("draw_begin", query=query, n_turns=len(syringe.turns),
                 n_clusters=len(syringe.clusters))

        # --- Layer 0: recency gate ---
        gate = run_recency_gate(query, syringe)
        mem.cascade_trace["recency_gate"] = gate.reasoning
        log_step("recency_gate", needs_memory=gate.needs_memory,
                 sufficient_in_recent=gate.sufficient_in_recent,
                 recent_turn_ids=gate.recent_turn_ids, reasoning=gate.reasoning)
        if not gate.needs_memory:
            log_step("draw_exit", via="recency_gate.needs_memory=False",
                     injected_turns=0)
            return mem  # self-contained turn -> ZERO memory injected

        recent_ids = [t for t in gate.recent_turn_ids if t in syringe.turns]
        if gate.sufficient_in_recent:
            self._add_turns(mem, recent_ids, syringe, kind="recent",
                            reasoning="present in recent turns")
            self._maybe_fragments(mem, query, recent_ids, syringe)
            # Recall backstop: the gate runs on the light tier with only the last
            # k turns in view, so it can wrongly judge recent-sufficient and miss
            # a distant reference. Run the completeness pass here too (it was
            # previously only on the Layer-2 path), so every memory-injecting exit
            # has the same recall safety net.
            self._run_completeness(mem, query, syringe)
            mem.used_memory = not mem.is_empty()
            log_step("draw_exit", via="sufficient_in_recent",
                     injected_turns=len(mem.items), recent_ids=recent_ids)
            return mem

        # --- Layer 1: cluster router ---
        q_emb = syringe.embedding_model.embed(query)
        route = run_cluster_router(query, q_emb, syringe)
        mem.cascade_trace["cluster_router"] = route.reasoning
        log_step("cluster_router", cluster_ids=route.cluster_ids,
                 reasoning=route.reasoning)
        if not route.cluster_ids:
            # The router declined every cluster. This is a RECALL HOLE: at higher
            # accumulation N the router sometimes rejects the correct (on-topic)
            # cluster because its lossy summary doesn't state the queried fact. Rather
            # than inject nothing, fall back to the embedding-nearest cluster(s) and
            # let the turn_selector do its job — the answer lives in the turns, not
            # the summary. Favors recall over the token-savings of bailing out.
            fb_clusters = self._nearest_clusters(q_emb, syringe,
                                                 k=syringe.config.cluster_router_fallback_k)
            if fb_clusters:
                route.cluster_ids = fb_clusters
                log_step("cluster_router_fallback", cluster_ids=fb_clusters,
                         reasoning="router returned []; embedding-nearest backstop")
            else:
                # Truly no clusters to fall back to — keep recent + completeness.
                if recent_ids:
                    self._add_turns(mem, recent_ids, syringe, kind="recent",
                                    reasoning="recent context; no matching cluster")
                self._run_completeness(mem, query, syringe)
                mem.used_memory = not mem.is_empty()
                log_step("draw_exit", via="no_cluster",
                         injected_turns=len(mem.items), recent_ids=recent_ids)
                return mem

        # --- Layer 2: turn selector ---
        turn_dec = run_turn_selector(query, q_emb, route.cluster_ids, syringe)
        selected_ids = [s.turn_id for s in turn_dec.selections]
        reason_by_turn = {s.turn_id: s.reasoning for s in turn_dec.selections}
        # always fold in the recency-relevant turns the gate flagged
        for tid in recent_ids:
            if tid not in selected_ids:
                selected_ids.append(tid)
                reason_by_turn.setdefault(tid, "recent context")
        mem.cascade_trace["turn_selector"] = "; ".join(
            f"{s.turn_id}: {s.reasoning}" for s in turn_dec.selections) or "none"

        for tid in selected_ids:
            turn = syringe.turns.get(tid)
            if not turn:
                continue
            mem.items.append(MemoryItem(
                kind="turn", source_turn_id=tid,
                content=self._turn_text(turn),
                reasoning=reason_by_turn.get(tid, ""),
            ))

        # --- Layer 3: artifact fragmenter ---
        self._maybe_fragments(mem, query, selected_ids, syringe)

        log_step("turn_selector", selected_ids=selected_ids,
                 n_selected=len(turn_dec.selections))

        # --- Completeness check (recall safety): back-fill missing turns + their
        #     artifacts. Runs last so it sees the full assembled context. ---
        self._run_completeness(mem, query, syringe)

        mem.used_memory = not mem.is_empty()
        log_step("draw_exit", via="full_cascade", injected_turns=len(mem.items),
                 final_turn_ids=[it.source_turn_id for it in mem.items])
        return mem

    # -- helpers --

    def _run_completeness(self, mem: Memory, query: str, syringe) -> None:
        """Recall-safety pass: back-fill any turns the cascade under-selected, then
        pull fragments for the newly added turns. Shared by every memory-injecting
        exit (the two early-exits and the deep Layer-2 path) so recall safety is
        uniform — not only on the deepest path. No-op when disabled or empty."""
        if not getattr(syringe.config, "completeness_check", True):
            return
        from .completeness import run_completeness_check
        before = {it.source_turn_id for it in mem.items}
        run_completeness_check(query, mem, syringe)
        new_ids = [it.source_turn_id for it in mem.items
                   if it.source_turn_id not in before and it.source_turn_id is not None]
        if new_ids:
            self._maybe_fragments(mem, query, new_ids, syringe)

    def _nearest_clusters(self, q_emb, syringe, k: int) -> List[str]:
        """Embedding-nearest cluster ids (cosine to centroid), recall backstop for
        when the LLM router returns []. Reuses the write-path shortlist util."""
        from .shortlist import shortlist
        clusters = list(syringe.clusters.values())
        if not clusters:
            return []
        ranked = shortlist(clusters, max(1, k), query_embedding=q_emb,
                           candidate_embeddings=[c.centroid for c in clusters])
        return [c.cluster_id for c in ranked]

    def _add_turns(self, mem: Memory, turn_ids: List[int], syringe, kind, reasoning):
        for tid in turn_ids:
            turn = syringe.turns.get(tid)
            if turn:
                mem.items.append(MemoryItem(
                    kind=kind, source_turn_id=tid,
                    content=self._turn_text(turn), reasoning=reasoning))

    def _maybe_fragments(self, mem: Memory, query, turn_ids, syringe):
        frag_dec = run_fragmenter(query, turn_ids, syringe)
        if frag_dec.fragments:
            mem.cascade_trace["fragmenter"] = "; ".join(
                f"{f.artifact_id}: {f.reasoning}" for f in frag_dec.fragments)
        for f in frag_dec.fragments:
            if f.rendered_fragment:
                mem.items.append(MemoryItem(
                    kind="artifact_fragment", source_artifact_id=f.artifact_id,
                    source_turn_id=syringe.artifacts[f.artifact_id].turn_id,
                    content=f.rendered_fragment, reasoning=f.reasoning))

    @staticmethod
    def _turn_text(turn) -> str:
        tools = "; ".join(
            f"{tc.tool_name}({tc.result_summary or ''})" for tc in turn.tool_calls)
        parts = [f"Turn {turn.turn_id}: {turn.user_query}"]
        if tools:
            parts.append(f"tools: {tools}")
        if turn.agent_response:
            parts.append(f"response: {turn.agent_response[:200]}")
        return " | ".join(parts)
