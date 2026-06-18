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
from .cluster_router import run_cluster_router
from .fragmenter import run_fragmenter
from .recency_gate import run_recency_gate
from .turn_selector import run_turn_selector

if TYPE_CHECKING:
    from ...core.graph import Syringe


class Retriever:
    def retrieve(self, query: str, syringe: "Syringe") -> Memory:
        mem = Memory(items=[], used_memory=False, cascade_trace={})

        # --- Layer 0: recency gate ---
        gate = run_recency_gate(query, syringe)
        mem.cascade_trace["recency_gate"] = gate.reasoning
        if not gate.needs_memory:
            return mem  # self-contained turn -> ZERO memory injected

        recent_ids = [t for t in gate.recent_turn_ids if t in syringe.turns]
        if gate.sufficient_in_recent:
            self._add_turns(mem, recent_ids, syringe, kind="recent",
                            reasoning="present in recent turns")
            self._maybe_fragments(mem, query, recent_ids, syringe)
            mem.used_memory = not mem.is_empty()
            return mem

        # --- Layer 1: cluster router ---
        q_emb = syringe.embedding_model.embed(query)
        route = run_cluster_router(query, q_emb, syringe)
        mem.cascade_trace["cluster_router"] = route.reasoning
        if not route.cluster_ids:
            # No relevant cluster — but recent turns may still matter.
            if recent_ids:
                self._add_turns(mem, recent_ids, syringe, kind="recent",
                                reasoning="recent context; no matching cluster")
            mem.used_memory = not mem.is_empty()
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

        # --- Completeness check (recall safety): back-fill missing turns + their
        #     artifacts. Runs last so it sees the full assembled context. ---
        if getattr(syringe.config, "completeness_check", True):
            from .completeness import run_completeness_check
            before = {it.source_turn_id for it in mem.items}
            run_completeness_check(query, mem, syringe)
            new_ids = [it.source_turn_id for it in mem.items
                       if it.source_turn_id not in before and it.source_turn_id is not None]
            if new_ids:
                self._maybe_fragments(mem, query, new_ids, syringe)

        mem.used_memory = not mem.is_empty()
        return mem

    # -- helpers --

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
