"""Layer 2 — turn selector (spec §6.3-NEW).

Within the chosen cluster(s), shows the LLM the query + candidate turn summaries
(shortlist hybrid) and asks which specific turns the query references/depends on.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from ...schemas import TurnSelectionDecision
from ...utils.similarity import cosine_similarity
from .shortlist import shortlist, hybrid_shortlist

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """Within the relevant topic(s), pick the specific past turns that would \
help handle the CURRENT query. Each turn shows its id, what was said or asked, and \
(if any) the tools it ran and what it produced.

CANDIDATE TURNS:
{turns}

CURRENT QUERY:
{query}

Select every turn that is RELEVANT to answering or addressing the current query — \
this includes BOTH:
  (a) turns the query explicitly references or depends on (follow-ups, "those", \
"the previous result"), AND
  (b) turns whose content is EVIDENCE for the query — i.e. they state, mention, or \
imply a fact the query asks about, even if the query does not literally refer back \
to them. A question like "What is X's status?" is answered by any earlier turn \
where X discusses or reveals that status.

HOW MANY TURNS depends on the SHAPE of the query:

  POINTED ("what did she say about X", "when did Y happen", "re-run that query") \
  — usually one or two, rarely more than three. Every extra turn dilutes the \
  context, so do not include one "just in case": being on-topic is not enough, it \
  must carry information the query needs.

  AGGREGATING ("what activities", "in what WAYS", "list all", "how many times", \
  "has she ever") — pick EVERY turn contributing a DISTINCT item to the answer, \
  however many that is. Missing one turn here does not make the answer shorter, \
  it makes it WRONG: the agent reports part of the list as though it were all of \
  it. Judge each turn by "does this add an item I do not already have?"

In both shapes, if two turns say the SAME thing, pick the better one — dedupe is \
always right; truncation is only right for pointed queries. It is rarely correct \
to select NOTHING when a relevant thread was found. Give a brief reasoning per \
selected turn."""


def _candidate_turn_ids(cluster_ids: List[str], syringe: "Syringe") -> List[int]:
    ids: List[int] = []
    for cid in cluster_ids:
        c = syringe.clusters.get(cid)
        if c:
            ids.extend(c.turn_ids)
    # dedup, keep order
    seen = set()
    return [t for t in ids if not (t in seen or seen.add(t))]


def run_turn_selector(query: str, query_embedding: np.ndarray,
                      cluster_ids: List[str], syringe: "Syringe",
                      hybrid_query: Optional[str] = None,
                      query_entities: Optional[set] = None,
                      trace: Optional[dict] = None) -> TurnSelectionDecision:
    """``trace`` (usually ``memory.cascade_trace``) is filled with the id sets at
    each narrowing step. Without it a missed gold turn is unattributable: it could
    have been lost to routing, to the shortlist, to the selector, or to the floor,
    and those have opposite fixes."""
    cfg = syringe.config
    tr = trace if trace is not None else {}
    turn_ids = _candidate_turn_ids(cluster_ids, syringe)
    turns = [syringe.turns[t] for t in turn_ids if t in syringe.turns]
    if not turns:
        return TurnSelectionDecision(selections=[])

    from ...core.messages import render_turn
    # Hybrid (semantic + BM25) recall-tuned shortlist: BM25 over the turn TEXT rescues
    # exact terms (proper nouns, specific phrases) that pure embeddings smear, and the
    # threshold keeps anything plausibly relevant rather than a fixed top-k. This is
    # the within-cluster filter — the place a big cluster's many turns get narrowed
    # before the LLM selector reasons over them. ``hybrid_query`` (the enriched query,
    # Win 2) feeds BM25 so recent-context terms help lexical matching; falls back to the
    # clean query. The LLM prompt below always gets the CLEAN query.
    cand_texts = [render_turn(t, max_chars=220) for t in turns]
    # Prefer each turn's multi-vector KEY embedding (turn + entities + keyphrases,
    # Win 3) for semantic matching when present; fall back to the raw-query embedding.
    cand_embs = [(t.enriched_key_embedding if t.enriched_key_embedding is not None
                  else t.user_query_embedding) for t in turns]
    cands = hybrid_shortlist(
        turns, cfg.turn_shortlist_cap,
        query=hybrid_query or query,
        query_embedding=query_embedding,
        candidate_embeddings=cand_embs,
        candidate_texts=cand_texts,
        semantic_weight=cfg.hybrid_semantic_weight,
        keep_threshold=cfg.hybrid_keep_threshold,
    )
    tr["cluster_turn_ids"] = sorted(t.turn_id for t in turns)
    tr["shortlist_turn_ids"] = sorted(t.turn_id for t in cands)
    rendered = [render_turn(t, max_chars=220) for t in cands]
    prompt = _PROMPT.format(turns="\n".join(rendered), query=query)
    decision = syringe.reasoning_llm.generate_structured(
        prompt, TurnSelectionDecision, max_tokens=cfg.retrieval_max_tokens)
    valid = {t.turn_id for t in cands}
    decision.selections = [s for s in decision.selections if s.turn_id in valid]
    tr["selector_raw_turn_ids"] = sorted(s.turn_id for s in decision.selections)

    # Recall backstop: the router already judged this cluster relevant, so injecting
    # NOTHING is almost always a selector miss (esp. on fact-recall QA over dialogue,
    # where evidence turns don't "depend on" the query). Fall back to the most
    # query-similar candidate turns — deterministic, on-topic, no extra LLM call.
    fallback_k = int(getattr(cfg, "turn_selector_fallback_k", 0))
    if fallback_k > 0 and not decision.selections and cands:
        from ...schemas import TurnSelection
        ranked = sorted(
            cands,
            key=lambda t: (cosine_similarity(query_embedding, t.user_query_embedding)
                           if t.user_query_embedding is not None else -1.0),
            reverse=True,
        )
        k = max(1, min(fallback_k, len(ranked)))
        decision.selections = [
            TurnSelection(turn_id=t.turn_id,
                          reasoning="embedding-similarity fallback (selector returned empty)")
            for t in ranked[:k]
        ]

    # --- optional hard cap (OFF by default) --------------------------------------
    # A fixed top-k assumes the ranking is informative. On a query with no
    # discriminating content ("run that earlier Owners query again") several turns
    # score alike, so a cap of 3 is a coin flip -- measured at 0/4 source-turn
    # recall against 2/4 for the uncapped path on CoSQL callbacks. Set
    # turn_select_top_k > 0 to restore it (ablation arm).
    top_k = int(getattr(cfg, "turn_select_top_k", 0))
    if top_k > 0 and decision.selections:
        from .retriever import Retriever
        q_ents = {e.lower() for e in (query_entities or [])}
        by_id = {t.turn_id: t for t in cands}

        def _score(sel):
            t = by_id.get(sel.turn_id)
            if t is None:
                return -1.0
            emb = (t.enriched_key_embedding if t.enriched_key_embedding is not None
                   else t.user_query_embedding)
            return Retriever._v4_turn_score(t, query_embedding, emb, q_ents, syringe)

        scored = sorted(((_score(s), s) for s in decision.selections),
                        key=lambda p: p[0], reverse=True)
        kept = [s for _, s in scored][:top_k]
        # Never return empty from the gate: the selector and router both judged
        # this thread relevant, so dropping everything would be a worse failure
        # than keeping the single best candidate.
        decision.selections = kept or [scored[0][1]]
    return decision
