"""Retriever — orchestrates the v3 cascade into a Memory (spec §6.3-NEW).

    Layer 0 recency gate -> (early exit)
    Layer 1 cluster router -> (early exit if no clusters)
    Layer 2 turn selector
    -> compound into Memory (items + per-layer reasoning trace)

Early exits keep cost proportional to what's actually referenced and let a
self-contained turn inject NOTHING.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ...schemas import Memory, MemoryItem, RouteTrace, ScoredTurn
from ...utils.similarity import cosine_similarity
from ...utils.tracelog import log_step
from .cluster_assign_v4 import run_cluster_router
from .turn_selector import (
    _candidate_turn_ids,
    run_turn_selector,
    _candidate_turn_ids,
    run_turn_selector_iteration2,
)

if TYPE_CHECKING:
    from ...core.graph import Syringe


def _reference_candidate_ids(selected_ids: List[int], syringe: "Syringe") -> List[int]:
    """Iteration-2 candidates: each iteration-1-selected turn's own reference
    link (at most one, per graph.py::_wire_reference_link), deduped against
    selected_ids itself. Order-preserving, first-seen."""
    out: List[int] = []
    seen = set(selected_ids)
    for tid in selected_ids:
        turn = syringe.turns.get(tid)
        for ref in (turn.references if turn else []):
            if ref in syringe.turns and ref not in seen:
                out.append(ref)
                seen.add(ref)
    return out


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
        route = run_cluster_router(query, syringe)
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
            cluster_entities=self._cluster_entities(
                route.cluster_ids, syringe,
                exclude=f"{resolved_query} {' '.join(getattr(route, 'query_entities', []))}"),
            routed_via="router" if route.cluster_ids else "no_cluster",
            reasoning=route.reasoning,
            query_shape=getattr(route, "query_shape", "pointed"),
        )
        log_step("cluster_router", cluster_ids=route.cluster_ids,
                 resolved_query=resolved_query, reasoning=route.reasoning)
        if not route.cluster_ids:
            # The router declined every cluster. That is now a FINAL answer:
            # routing is an LLM decision and an embedding-nearest backstop would
            # silently overrule it. Keep the recent window and exit.
            if recent_ids:
                self._add_turns(mem, recent_ids, syringe, kind="recent",
                                reasoning="recent context; router selected no cluster")
            # No cluster was routed, so there is nothing to scope to —
            # candidate_turn_ids stays None (whole-session fallback).
            self._run_completeness(mem, resolved_query, syringe,
                                   query_shape=route.query_shape)
            mem.used_memory = not mem.is_empty()
            log_step("draw_exit", via="no_cluster",
                     injected_turns=len(mem.items), recent_ids=recent_ids)
            return mem

        # --- Layer 2: turn selector ---
        # resolved_query, NOT the raw query: the router already resolved pronouns/
        # ellipsis ("it" -> "the Network for Animals") -- passing the raw query
        # here threw that resolution away and made the selector reason over the
        # same ambiguous pronoun the router had just fixed. Measured on CORAL:
        # every "How does it ..." query resolved correctly at the router but the
        # selector still saw "it", and fixated on whichever candidate merely
        # NAMES the entity (the introductory turn) since nothing distinguished it
        # from the turn that actually answers the specific sub-question.
        # ABLATION (use_turn_selector=False): skip scored LLM selection inside the
        # routed clusters and fall back to plain recency -- the most recent
        # `always_include_recent_k` turns of those clusters. This is the arm that
        # reduces the read path to a recent-history baseline, so the remaining
        # stages (router above, narrator below) stay exactly as they are.
        if not getattr(syringe.config, "use_turn_selector", True):
            _k = int(getattr(syringe.config, "always_include_recent_k", 4)) or 4
            _cands = sorted(_candidate_turn_ids(route.cluster_ids, syringe))
            selected_ids = _cands[-_k:]
            reason_by_turn = {t: "recency fallback (turn selector ablated)"
                              for t in selected_ids}
            mem.cascade_trace["turn_selector"] = (
                f"ABLATED (use_turn_selector=False): took the {len(selected_ids)} "
                f"most recent of {len(_cands)} routed turns")
            mem.cascade_trace["selected_turn_ids"] = list(selected_ids)
        else:
            turn_dec = run_turn_selector(resolved_query, q_emb, route.cluster_ids, syringe,
                                         hybrid_query=enriched_query,
                                         query_entities=query_entities,
                                         trace=mem.cascade_trace,
                                         router_reasoning=route.reasoning,
                                         query_shape=route.query_shape)
            selected_ids = [s.turn_id for s in turn_dec.selections]
            reason_by_turn = {s.turn_id: s.reasoning for s in turn_dec.selections}
        # always fold in the recency-relevant turns the gate flagged
        for tid in recent_ids:
            if tid not in selected_ids:
                selected_ids.append(tid)
                reason_by_turn.setdefault(tid, "recent context")
        # ADJACENCY expansion (OFF by default; adjacency_expand_k=0).
        # Rationale when it was on: evidence in conversation is temporally local, so
        # a turn's neighbours often complete it. In practice turn ids are GLOBAL
        # insertion order, so under interleaving the neighbours belong to other
        # conversations entirely — and this admitted them with no relevance test at
        # all. Measured across 3,349 draws, adjacency and link traversal together
        # supplied 74% of the dose on CoSQL/CORAL and 94% on LoCoMo: turns no LLM
        # ever selected. Set >0 to restore (ablation arm).
        adj_k = getattr(syringe.config, "adjacency_expand_k", 0)
        if adj_k > 0:
            for tid in list(selected_ids):
                for d in range(1, adj_k + 1):
                    for nb in (tid - d, tid + d):
                        if nb in syringe.turns and nb not in selected_ids:
                            selected_ids.append(nb)
                            reason_by_turn.setdefault(nb, "adjacent to selected turn")
        # ITERATION 2: cross-cluster reference expansion (replaces the old flat,
        # unjudged link-traversal BFS — see turn_selector.run_turn_selector_iteration2
        # for the full rationale). Each iteration-1-selected turn's (at most one,
        # per graph.py::_wire_reference_link) cross-cluster reference is collected
        # as a candidate and put through a SECOND turn-selector call that judges
        # each one against the query — iteration 1's own selections are never
        # revisited. Off via config.reference_expand=False (ablation arm; replaces
        # link_traversal_hops).
        if getattr(syringe.config, "reference_expand", True):
            ref_cand_ids = _reference_candidate_ids(selected_ids, syringe)
            if ref_cand_ids:
                iter2_dec = run_turn_selector_iteration2(
                    resolved_query, ref_cand_ids, turn_dec.selections, syringe,
                    trace=mem.cascade_trace,
                    router_reasoning=route.reasoning,
                    query_shape=route.query_shape)
                for s in iter2_dec.selections:
                    if s.turn_id not in selected_ids:
                        selected_ids.append(s.turn_id)
                        reason_by_turn[s.turn_id] = (
                            f"pulled in via cross-cluster reference from a "
                            f"selected turn, judged useful: {s.reasoning}")
                mem.cascade_trace["turn_selector_iteration2"] = "; ".join(
                    f"{s.turn_id}: {s.reasoning}" for s in iter2_dec.selections
                ) or "none accepted"
            else:
                mem.cascade_trace["turn_selector_iteration2"] = "skipped: no reference candidates"
        else:
            mem.cascade_trace["turn_selector_iteration2"] = "skipped: reference_expand=False"
        mem.cascade_trace["turn_selector"] = "; ".join(
            f"{s.turn_id}: {s.reasoning}" for s in turn_dec.selections) or "none"
        # Record what Tier 2 actually chose, HERE rather than in _budget_trim.
        # The narrator bypasses the trim entirely, so recording it there left
        # every narrated draw reporting "selected: []" -- an instrumentation
        # blind spot that reads exactly like a selector failure.
        mem.cascade_trace["selected_turn_ids"] = sorted(
            {s.turn_id for s in turn_dec.selections})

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

        render_ids = selected_ids

        for tid in render_ids:
            turn = syringe.turns.get(tid)
            if not turn:
                continue
            mem.items.append(MemoryItem(
                kind="turn", source_turn_id=tid,
                content=self._turn_text(turn, syringe.config),
                reasoning=reason_by_turn.get(tid, ""),
            ))


        log_step("turn_selector", selected_ids=selected_ids,
                 n_selected=len(turn_dec.selections))

        # --- Completeness check (recall safety): back-fill missing turns + their
        #     artifacts. Runs last so it sees the full assembled context. Scoped to
        #     the ROUTED cluster(s)' own candidates (same set the selector saw) --
        #     once routing has committed to a cluster, "anything missing" means
        #     missing from THIS cluster, not the whole session. resolved_query so
        #     this reasons over the same self-contained form the selector did.
        self._run_completeness(mem, resolved_query, syringe,
                               candidate_turn_ids=_candidate_turn_ids(route.cluster_ids, syringe),
                               query_shape=route.query_shape)

        mem.used_memory = not mem.is_empty()
        log_step("draw_exit", via="full_cascade", injected_turns=len(mem.items),
                 final_turn_ids=[it.source_turn_id for it in mem.items])
        return mem

    # -- helpers --

    def _run_completeness(self, mem: Memory, query: str, syringe,
                         candidate_turn_ids: Optional[List[int]] = None,
                         query_shape: str = "pointed") -> None:
        """Recall-safety pass: back-fill any turns the cascade under-selected.
        Their artifacts ride along automatically — the narrator collects every
        artifact carried by a retrieved turn. Shared by every memory-injecting
        exit (the two early-exits and the deep Layer-2 path) so recall safety is
        uniform — not only on the deepest path. No-op when disabled or empty.

        ``candidate_turn_ids``: scope the check to these turns (the routed
        cluster's own candidates) rather than the ENTIRE session. Once routing
        has already committed to a cluster, "is anything missing" should mean
        "anything missing from what this cluster actually contains" — checking
        the whole session both wastes tokens re-considering turns from unrelated
        threads and dilutes the one LLM call across far more candidates than are
        ever going to matter. ``None`` (the no-cluster early-exit path, where
        there IS no cluster to scope to) falls back to the whole session.

        Gated on dose fill (``completeness_trigger_ratio``) for a POINTED query —
        a well-filled dose there means the cascade already found plenty. An
        AGGREGATING query bypasses the gate entirely: a query asking "what
        activities" can produce a dose that already LOOKS full (several turns,
        healthy token count) while still having silently dropped one sibling
        item, and that failure is exactly invisible to a token-count heuristic —
        the fix has to look at content, not size."""
        if not getattr(syringe.config, "completeness_check", True):
            return
        ratio = getattr(syringe.config, "completeness_trigger_ratio", 0.5)
        if query_shape != "aggregating" and ratio < 1.0 and mem.items:
            from ...utils.tokens import count_tokens
            est = sum(count_tokens(it.content) for it in mem.items)
            if est >= ratio * syringe.config.context_budget:
                mem.cascade_trace["completeness_check"] = (
                    f"skipped: dose already {est} tokens >= "
                    f"{ratio:.0%} of budget {syringe.config.context_budget}")
                return
        from .completeness import run_completeness_check
        run_completeness_check(query, mem, syringe,
                               candidate_turn_ids=candidate_turn_ids,
                               query_shape=query_shape)

    @staticmethod
    def _v4_turn_score(turn, q_emb, turn_emb, query_entities, syringe) -> float:
        """Turn relevance, in [0, 1]: a weighted blend of semantic similarity and
        lexical overlap on the terms extracted at ingest.

            score = w_emb · cos(query, turn) + (1 − w_emb) · overlap
            overlap = |query_terms ∩ (turn.entities ∪ turn.keyphrases)| / |query_terms|

        Both components are normalised to [0, 1] and the weights sum to 1, so the
        result is directly comparable ACROSS turns and across draws — which is what
        makes a threshold meaningful. The previous form added an unbounded cosine to
        an un-normalised bonus and multiplied by a sqrt length curve, so its output
        had no stable scale: it could rank correctly while being impossible to
        threshold, which is why it was only ever used to sort.

        Keyphrases join entities on the lexical side: NER alone misses the
        non-named terms a query often turns on ("adoption agencies", "degree
        program id"), and both are already extracted at ingest.

        Set ``score_legacy = True`` for the previous length-damped formula
        (ablation arm).
        """
        cfg = syringe.config
        if getattr(cfg, "score_legacy", False):
            import math
            sim = float(cosine_similarity(q_emb, turn_emb)) if (
                q_emb is not None and turn_emb is not None) else 0.0
            cap = getattr(cfg, "length_norm_cap", 40)
            tok = max(1, len((turn.resolved_text or turn.user_query or "").split()))
            sim *= math.sqrt(min(tok, cap) / cap)
            if query_entities:
                ov = query_entities & {e.lower() for e in turn.entities}
                if ov:
                    sim += getattr(cfg, "ner_overlap_weight", 0.25) * (
                        len(ov) / len(query_entities))
            return sim

        w = float(getattr(cfg, "score_embedding_weight", 0.8))
        # cosine is [-1,1]; fold to [0,1] so a negative similarity cannot cancel
        # out a genuine lexical match.
        cos = float(cosine_similarity(q_emb, turn_emb)) if (
            q_emb is not None and turn_emb is not None) else 0.0
        cos = max(0.0, min(1.0, (cos + 1.0) / 2.0))

        overlap = 0.0
        if query_entities:
            lex = {e.lower() for e in (turn.entities or [])}
            lex |= {k.lower() for k in (getattr(turn, "keyphrases", None) or [])}
            if lex:
                overlap = len(query_entities & lex) / len(query_entities)
        return w * cos + (1.0 - w) * overlap

    def _enrich_query(self, query: str, recent_ids, syringe) -> str:
        """Win 2: query enrichment layer. Returns the current query prefixed with the
        last-k recent turns' text, so anaphoric/under-specified queries carry the live
        thread context. Reused for the dense embedding AND the hybrid BM25 text."""
        enrich_k = getattr(syringe.config, "query_enrich_recent_k", 2)
        if enrich_k <= 0 or not recent_ids:
            return query
        ctx = [self._turn_text(syringe.turns[t], syringe.config)
               for t in recent_ids[-enrich_k:] if t in syringe.turns]
        return " ".join(ctx + [query]) if ctx else query

    def _add_turns(self, mem: Memory, turn_ids: List[int], syringe, kind, reasoning):
        for tid in turn_ids:
            turn = syringe.turns.get(tid)
            if turn:
                mem.items.append(MemoryItem(
                    kind=kind, source_turn_id=tid,
                    content=self._turn_text(turn, syringe.config), reasoning=reasoning))


    @staticmethod
    def _cluster_entities(cluster_ids, syringe, exclude: str = "") -> List[str]:
        """Topical anchors of the routed cluster(s) — see RouteTrace.cluster_entities.

        Entities of the clusters' turns, most-recent first, minus anything the
        query already says (re-stating a term the retriever has buys nothing).
        Capped by ``config.cluster_entity_budget``: this is grounding, not query
        stuffing, and on CORAL four anchors performed as well as twelve.
        """
        budget = getattr(syringe.config, "cluster_entity_budget", 4)
        if budget <= 0 or not cluster_ids:
            return []
        # Compare on bare word tokens: the resolved query routinely quotes or
        # punctuates a title ("the track 'Singappenney'"), and a raw whitespace
        # split would treat that as a different term and re-add it, spending the
        # budget on a duplicate instead of a genuinely new anchor.
        import re as _re
        _words = lambda s: {w for w in _re.findall(r"[a-z0-9]+", (s or "").lower())}
        have = _words(exclude)
        out: List[str] = []
        for cid in cluster_ids:
            cluster = syringe.clusters.get(cid)
            if cluster is None:
                continue
            for tid in sorted(getattr(cluster, "turn_ids", []) or [], reverse=True):
                turn = syringe.turns.get(tid)
                for ent in (getattr(turn, "entities", None) or []):
                    ent = (ent or "").strip()
                    if not ent or ent in out:
                        continue
                    if _words(ent) <= have:
                        continue          # query already carries this term
                    out.append(ent)
                    if len(out) >= budget:
                        return out
        return out

    def _turn_text(self, turn, config=None) -> str:
        """Render one retrieved turn as evidence.

        Evidence is rendered VERBATIM by default. The v4 Stage-A paraphrase
        (``resolved_text``) is self-contained, which is why it used to be
        preferred here — but it is generated prose, and prose drops the
        specifics an answer is graded on. On LoCoMo this made Syringe decline
        49% of answerable questions, 38% of those with the gold evidence sitting
        in the dose in paraphrased form. Rendering the original turn keeps
        Tier 2 as lossless as Tier 3.

        Self-containment is not lost: the paraphrase is appended after the
        original when the two genuinely differ, so ellipsis is still resolved —
        it supplements the evidence instead of replacing it. Set
        ``config.verbatim_turn_evidence = False`` for the previous behaviour
        (the ablation arm).
        """
        verbatim = getattr(config, "verbatim_turn_evidence", True)
        resp_chars = getattr(config, "turn_response_chars", 400)

        tools = "; ".join(
            f"{tc.tool_name}({tc.result_summary or ''})" for tc in turn.tool_calls)

        if verbatim:
            body = turn.user_query or turn.resolved_text or ""
        else:
            body = turn.resolved_text or turn.user_query or ""
        parts = [f"Turn {turn.turn_id}: {body}"]

        # Keep the resolved form only when it adds disambiguation the original
        # lacks -- never as a duplicate of it.
        if verbatim and turn.resolved_text and turn.resolved_text.strip() != (turn.user_query or "").strip():
            parts.append(f"(refers to: {turn.resolved_text})")
        if tools:
            parts.append(f"tools: {tools}")
        if turn.agent_response:
            parts.append(f"response: {turn.agent_response[:resp_chars]}")
        return " | ".join(parts)
