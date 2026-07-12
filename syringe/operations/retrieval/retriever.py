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

from ...schemas import Memory, MemoryItem, RouteTrace, ScoredTurn
from ...utils.similarity import cosine_similarity
from ...utils.tracelog import log_step
from .cluster_assign_v4 import run_v4_router
from .fragmenter import run_fragmenter
from .turn_selector import run_turn_selector

if TYPE_CHECKING:
    from ...core.graph import Syringe


class Retriever:
    def retrieve(self, query: str, syringe: "Syringe") -> Memory:
        mem = Memory(items=[], used_memory=False, cascade_trace={})
        log_step("draw_begin", query=query, n_turns=len(syringe.turns),
                 n_clusters=len(syringe.clusters))

        # --- Layer 0: ALWAYS include the last-k turns verbatim (no LLM gate) ---
        # The recency gate (an LLM call guessing "is the answer recent / is it
        # sufficient in recent?") was removed: it added a whole class of recall bugs
        # (e.g. it early-exited to recent turns when the real evidence was OLD ->
        # open_domain recall=0.00). We now unconditionally seed the dose with the
        # most recent k turns AND always run deep retrieval for older evidence. The
        # selector can still return nothing, so self-contained queries just get the
        # cheap recent window. recent_k is configurable at Syringe init.
        recent_k = getattr(syringe.config, "always_include_recent_k", 4)
        ordered_ids = sorted(syringe.turns.keys())
        recent_ids = ordered_ids[-recent_k:] if recent_k > 0 else []

        # --- Query enrichment layer (Win 2) ---
        # Build ONE enriched query (current query + last-k turns) and reuse it across
        # all retrieval signals. An anaphoric query ("what did she research?") is
        # near-meaningless alone; the recent context anchors it to the live thread. We
        # reuse the enriched text for BOTH the dense embedding (router + shortlist) AND
        # the BM25 side of the hybrid selector — so exact terms from recent context
        # (names, IDs) help lexical matching too. The LLM prompts still get the CLEAN
        # query so their reasoning isn't muddied.
        # Clustering v4 read-path: resolve the query + route over ALL cluster summaries
        # (one LLM call, global view — no centroid shortlist). The router returns a
        # self-contained resolved_query + query_entities; we embed the resolved query
        # (enriched with recent turns) for the dense signals, and feed query_entities
        # into the within-cluster NER-overlap ranking below.
        route = run_v4_router(query, syringe)
        resolved_query = getattr(route, "resolved_query", query) or query
        query_entities = {e.lower() for e in getattr(route, "query_entities", [])}
        enriched_query = self._enrich_query(resolved_query, recent_ids, syringe)
        q_emb = syringe.embedding_model.embed(enriched_query)
        mem.cascade_trace["cluster_router"] = route.reasoning
        # Uniform v4 read-path visibility: one structured trace, populated here (the
        # single source of truth) — the production analogue of the spike's draw() dict.
        mem.route_trace = RouteTrace(
            resolved_query=resolved_query,
            query_entities=list(getattr(route, "query_entities", [])),
            routed_clusters=list(route.cluster_ids),
            routed_via="router" if route.cluster_ids else "no_cluster",
            reasoning=route.reasoning,
        )
        log_step("cluster_router", cluster_ids=route.cluster_ids,
                 resolved_query=resolved_query, reasoning=route.reasoning)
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
                mem.route_trace.routed_clusters = list(fb_clusters)
                mem.route_trace.routed_via = "embedding_fallback"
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
        turn_dec = run_turn_selector(query, q_emb, route.cluster_ids, syringe,
                                     hybrid_query=enriched_query)
        selected_ids = [s.turn_id for s in turn_dec.selections]
        reason_by_turn = {s.turn_id: s.reasoning for s in turn_dec.selections}
        # always fold in the recency-relevant turns the gate flagged
        for tid in recent_ids:
            if tid not in selected_ids:
                selected_ids.append(tid)
                reason_by_turn.setdefault(tid, "recent context")
        # ADJACENCY expansion: pull +-k neighbors of each selected turn. Evidence in
        # conversation is temporally local — the answer to "what happened" is often in
        # the next turn, and a turn referencing "yesterday" needs its session
        # neighbors. Turn ids are sequential, so this is a free temporal-edge expansion
        # that's robust to cluster scatter (neighbors come regardless of cluster).
        adj_k = getattr(syringe.config, "adjacency_expand_k", 1)
        if adj_k > 0:
            for tid in list(selected_ids):
                for d in range(1, adj_k + 1):
                    for nb in (tid - d, tid + d):
                        if nb in syringe.turns and nb not in selected_ids:
                            selected_ids.append(nb)
                            reason_by_turn.setdefault(nb, "adjacent to selected turn")
        # LINK TRAVERSAL (Win 1c): expand each selected turn along its reference links
        # (the inter-cluster bridges built at ingest). This is the cross-cluster reach
        # that fixes scatter: a selected Caroline turn pulls in its linked Caroline
        # turns even if they landed in a DIFFERENT cluster the router didn't pick.
        # Unlike adjacency (temporal), links are SEMANTIC and cross cluster boundaries.
        hops = getattr(syringe.config, "link_traversal_hops", 1)
        frontier = list(selected_ids)
        for _ in range(max(0, hops)):
            nxt = []
            for tid in frontier:
                turn = syringe.turns.get(tid)
                for ref in (turn.references if turn else []):
                    if ref in syringe.turns and ref not in selected_ids:
                        selected_ids.append(ref)
                        reason_by_turn.setdefault(ref, "linked to selected turn")
                        nxt.append(ref)
            frontier = nxt
            if not frontier:
                break
        mem.cascade_trace["turn_selector"] = "; ".join(
            f"{s.turn_id}: {s.reasoning}" for s in turn_dec.selections) or "none"

        # Rank selected turns by relevance to the query before rendering.
        # Temporal/insertion order buries the most relevant turn when 20-35 turns
        # are injected — CoN reads top-first, so ranking puts the gold turn first.
        # Recent turns (kind="recent") are kept at the end (they're already anchored).
        def _turn_sim(tid: int) -> float:
            t = syringe.turns.get(tid)
            if t is None:
                return -1.0
            emb = t.enriched_key_embedding if t.enriched_key_embedding is not None else t.user_query_embedding
            return self._v4_turn_score(t, q_emb, emb, query_entities, syringe)

        selected_ids = sorted(selected_ids, key=_turn_sim, reverse=True)

        # Record the ranked, scored turns into the read-path trace (best-first) —
        # same per-turn rows the spike's draw() returned, now from the live cascade.
        # Trace records the FULL recall set (before any precision trim) — this is
        # what recall@k / provenance / audit read, so Phase 2 never games it.
        mem.route_trace.scored_turns = [
            ScoredTurn(
                turn_id=tid,
                cluster_id=getattr(syringe.turns.get(tid), "cluster_id", None),
                score=round(_turn_sim(tid), 4),
                text=(syringe.turns[tid].resolved_text or syringe.turns[tid].user_query)
                if tid in syringe.turns else "",
            )
            for tid in selected_ids
        ]

        # --- Phase 2: precision rerank (recall-then-rerank; opt-in) ---
        # selected_ids is the RECALL set. When enabled, an LLM scores each by
        # direct relevance and we render only the turns clearing the threshold —
        # recent-k stay exempt (they anchor the live thread). The recall set above
        # is untouched, so recall@k is measured on Phase 1.
        render_ids = self._apply_rerank(selected_ids, set(recent_ids), query, syringe, mem)

        for tid in render_ids:
            turn = syringe.turns.get(tid)
            if not turn:
                continue
            mem.items.append(MemoryItem(
                kind="turn", source_turn_id=tid,
                content=self._turn_text(turn),
                reasoning=reason_by_turn.get(tid, ""),
            ))

        # --- Layer 3: artifact fragmenter ---
        # Follow the rerank decision: only pull artifacts for turns that actually
        # render, so a trimmed turn doesn't leave its tool output behind.
        self._maybe_fragments(mem, query, render_ids, syringe)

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

    def _apply_rerank(self, selected_ids, recent_set, query, syringe, mem):
        """Phase-2 precision trim. Returns the subset of ``selected_ids`` to
        RENDER, preserving order. No-op (returns all) unless config.rerank is on.

        Keeps: recent-k turns (exempt) ∪ turns scoring >= rerank_min_score, with
        a rerank_min_keep floor so a mis-scored draw never yields an empty Dose.
        The reranker's failure fallback (empty scores) also keeps all — recall
        stays the safe default."""
        cfg = syringe.config
        if not getattr(cfg, "rerank", False) or not selected_ids:
            return selected_ids

        exempt_recent = getattr(cfg, "rerank_exempt_recent", True)
        # Only score the non-exempt candidates (recent-k always kept).
        to_score = [t for t in selected_ids
                    if not (exempt_recent and t in recent_set)]
        if not to_score:
            return selected_ids

        from .reranker import rerank_turns
        scores = rerank_turns(query, to_score, syringe)
        if not scores:
            return selected_ids  # rerank failed -> keep all (recall-first)

        thr = getattr(cfg, "rerank_min_score", 0.3)
        kept = [t for t in selected_ids
                if (exempt_recent and t in recent_set) or scores.get(t, 1.0) >= thr]

        # Safety floor: never drop below rerank_min_keep — if the threshold nuked
        # everything, keep the highest-scored ones (selected_ids is already
        # relevance-sorted, so the prefix is the best).
        min_keep = max(1, getattr(cfg, "rerank_min_keep", 1))
        if len(kept) < min_keep:
            kept = selected_ids[:min_keep]

        mem.cascade_trace["precision_rerank"] = (
            f"kept {len(kept)}/{len(selected_ids)} turns "
            f"(threshold {thr}, recent exempt={exempt_recent})")
        log_step("precision_rerank", kept=kept, n_kept=len(kept),
                 n_candidates=len(selected_ids), threshold=thr)
        # Preserve original (relevance-sorted) order.
        kept_set = set(kept)
        return [t for t in selected_ids if t in kept_set]

    def _run_completeness(self, mem: Memory, query: str, syringe) -> None:
        """Recall-safety pass: back-fill any turns the cascade under-selected, then
        pull fragments for the newly added turns. Shared by every memory-injecting
        exit (the two early-exits and the deep Layer-2 path) so recall safety is
        uniform — not only on the deepest path. No-op when disabled or empty.

        Gated on dose fill: only fires when the assembled memory is small
        relative to the budget (completeness_trigger_ratio). A well-filled dose
        means the cascade already found plenty — a second recall pass there only
        back-fills noise that the budget trim would cut anyway."""
        if not getattr(syringe.config, "completeness_check", True):
            return
        ratio = getattr(syringe.config, "completeness_trigger_ratio", 0.5)
        if ratio < 1.0 and mem.items:
            from ...utils.tokens import count_tokens
            est = sum(count_tokens(it.content) for it in mem.items)
            if est >= ratio * syringe.config.context_budget:
                mem.cascade_trace["completeness_check"] = (
                    f"skipped: dose already {est} tokens >= "
                    f"{ratio:.0%} of budget {syringe.config.context_budget}")
                return
        from .completeness import run_completeness_check
        before = {it.source_turn_id for it in mem.items}
        run_completeness_check(query, mem, syringe)
        new_ids = [it.source_turn_id for it in mem.items
                   if it.source_turn_id not in before and it.source_turn_id is not None]
        if new_ids:
            self._maybe_fragments(mem, query, new_ids, syringe)

    @staticmethod
    def _v4_turn_score(turn, q_emb, turn_emb, query_entities, syringe) -> float:
        """Clustering v4 within-cluster turn score: length-normalized cosine + NER
        overlap bonus. Short/elliptical turns (unreliable embeddings) are damped by a
        sqrt length curve that saturates at length_norm_cap; turns naming the same
        entities as the query get a bonus so entity-anchored evidence ranks first."""
        import math
        sim = 0.0
        if q_emb is not None and turn_emb is not None:
            sim = float(cosine_similarity(q_emb, turn_emb))
        cap = getattr(syringe.config, "length_norm_cap", 40)
        text = turn.resolved_text or turn.user_query or ""
        tok = max(1, len(text.split()))
        sim *= math.sqrt(min(tok, cap) / cap)
        if query_entities:
            overlap = query_entities & {e.lower() for e in turn.entities}
            if overlap:
                sim += getattr(syringe.config, "ner_overlap_weight", 0.25) * (
                    len(overlap) / len(query_entities))
        return sim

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

    def _enrich_query(self, query: str, recent_ids, syringe) -> str:
        """Win 2: query enrichment layer. Returns the current query prefixed with the
        last-k recent turns' text, so anaphoric/under-specified queries carry the live
        thread context. Reused for the dense embedding AND the hybrid BM25 text."""
        enrich_k = getattr(syringe.config, "query_enrich_recent_k", 2)
        if enrich_k <= 0 or not recent_ids:
            return query
        ctx = [self._turn_text(syringe.turns[t])
               for t in recent_ids[-enrich_k:] if t in syringe.turns]
        return " ".join(ctx + [query]) if ctx else query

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
        # v4: prefer the self-contained resolved_text (ellipsis/pronouns resolved) so
        # CoN reads evidence without needing neighboring turns for context.
        body = turn.resolved_text or turn.user_query
        parts = [f"Turn {turn.turn_id}: {body}"]
        if tools:
            parts.append(f"tools: {tools}")
        if turn.agent_response:
            parts.append(f"response: {turn.agent_response[:200]}")
        return " | ".join(parts)
