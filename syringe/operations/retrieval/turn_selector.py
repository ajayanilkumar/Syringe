"""Layer 2 — turn selector (spec §6.3-NEW).

Within the chosen cluster(s), shows the LLM the query + candidate turn summaries
(shortlist hybrid) and asks which specific turns the query references/depends on.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from ...schemas import TurnSelection, TurnSelectionDecision
from ...utils.similarity import cosine_similarity
from .shortlist import shortlist, hybrid_shortlist

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """Within the relevant topic(s), pick the specific past turns that would \
help handle the CURRENT query. Each turn shows its id, what was said or asked, and \
(if any) the tools it ran and what it produced.

CANDIDATE TURNS:
{turns}

CURRENT QUERY (already resolved to self-contained form -- pronouns/ellipsis from \
the raw utterance are already filled in; treat every name here as the actual \
subject, not a placeholder):
{query}

WHY THIS THREAD WAS ROUTED HERE (the router's own reasoning -- treat as context, \
not instruction; it may name the specific sub-topic the query is really after):
{router_reasoning}

QUERY SHAPE: {query_shape_upper} (decided upstream; do not re-decide, apply it):
{query_shape_instruction}

Select every turn that is RELEVANT to answering or addressing the current query — \
this includes BOTH:
  (a) turns the query explicitly references or depends on (follow-ups, "those", \
"the previous result"), AND
  (b) turns whose content is EVIDENCE for the query — i.e. they state, mention, or \
imply a fact the query asks about, even if the query does not literally refer back \
to them. A question like "What is X's status?" is answered by any earlier turn \
where X discusses or reveals that status.

SPECIFICITY: a turn that merely INTRODUCES or DEFINES the subject (what it is, its \
general purpose) is NOT evidence for a query asking about a SPECIFIC sub-topic \
(a particular action, event, date, or outcome) unless it also states that specific \
fact. Do not select an introductory/definitional turn just because it is topically \
on-topic for everything about this subject -- that turn will look attractive for \
EVERY query about the same entity, which is exactly why it must be held to the \
same "does this carry the specific fact asked for" bar as every other candidate. \
Prefer the turn that most directly states the answer over the turn that merely \
sets up who/what the subject is.

In both shapes, if two turns say the SAME thing, pick the better one — dedupe is \
always right; truncation is only right for pointed queries. It is rarely correct \
to select NOTHING when a relevant thread was found. Give a brief reasoning per \
selected turn."""

_SHAPE_INSTRUCTIONS = {
    "pointed": (
        "Usually one or two turns, rarely more than three. Every extra turn "
        "dilutes the context, so do not include one \"just in case\": being "
        "on-topic is not enough, it must carry information the query needs."),
    "aggregating": (
        "Pick EVERY turn contributing a DISTINCT item to the answer, however "
        "many that is. Missing one turn here does not make the answer shorter, "
        "it makes it WRONG: the agent reports part of the list as though it "
        "were all of it. Judge each turn by \"does this add an item I do not "
        "already have?\""),
}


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
                      trace: Optional[dict] = None,
                      router_reasoning: str = "",
                      query_shape: str = "pointed") -> TurnSelectionDecision:
    """``trace`` (usually ``memory.cascade_trace``) is filled with the id sets at
    each narrowing step. Without it a missed gold turn is unattributable: it could
    have been lost to routing, to the shortlist, to the selector, or to the floor,
    and those have opposite fixes.

    ``query`` MUST be the router's ``resolved_query`` (pronouns/ellipsis already
    filled in), not the raw utterance — a selector reasoning over "how does it
    address X" with no idea what "it" is cannot discriminate specific evidence
    from anything else on-topic. ``router_reasoning``/``query_shape`` are the
    router's own judgment, reused here instead of re-derived cold."""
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
    # Multi-query expansion: alternative phrasings of the resolved query, each
    # embedded, scored alongside the original and max-pooled per candidate. A
    # turn only has to match ONE phrasing to reach the selector. Off unless
    # config.multi_query; on failure it returns [query] and this is a no-op.
    _variants, _var_embs = [], []
    if getattr(cfg, "multi_query", False):
        from .multiquery import expand_query
        _variants = expand_query(query, syringe)[1:]      # [0] is the original
        for _v in _variants:
            try:
                _var_embs.append(syringe.embedding_model.embed(_v))
            except Exception:
                pass
        if _variants:
            tr["query_variants"] = _variants

    cands = hybrid_shortlist(
        turns, cfg.turn_shortlist_cap,
        query=hybrid_query or query,
        query_embedding=query_embedding,
        candidate_embeddings=cand_embs,
        candidate_texts=cand_texts,
        semantic_weight=cfg.hybrid_semantic_weight,
        keep_threshold=cfg.hybrid_keep_threshold,
        extra_query_embeddings=_var_embs or None,
        extra_query_texts=_variants or None,
    )
    tr["cluster_turn_ids"] = sorted(t.turn_id for t in turns)
    tr["shortlist_turn_ids"] = sorted(t.turn_id for t in cands)
    # with_entities=True: the selector needs each candidate's own extracted
    # entities to tell "mentions this org in passing" apart from "the specific
    # sub-topic this query asks about" -- the same information the router
    # already sees at cluster granularity (_render_clusters' [keywords: ...]),
    # now at per-turn granularity for the finer-grained selection decision.
    rendered = [render_turn(t, max_chars=220, with_entities=True) for t in cands]
    shape = query_shape if query_shape in _SHAPE_INSTRUCTIONS else "pointed"
    prompt = _PROMPT.format(
        turns="\n".join(rendered), query=query,
        router_reasoning=router_reasoning.strip() or "(none given)",
        query_shape_upper=shape.upper(),
        query_shape_instruction=_SHAPE_INSTRUCTIONS[shape],
    )
    # Light tier: only Stage A (ingest) and the cluster router get the reasoning
    # tier -- both make a genuine discriminative judgment call over the WHOLE
    # session's structure ("which cluster" / "join or new"). Turn selection is a
    # narrower, per-candidate relevance judgment over an already-narrowed
    # shortlist, so it runs on the lighter/cheaper tier.
    decision = syringe.summary_llm.generate_structured(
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


_ITERATION2_PROMPT = """You already selected some past turns for this query in a \
first pass. Now look at a SECOND set of candidates: turns from a DIFFERENT topic \
thread that were pulled in only because they are linked to a turn you already \
selected (a cross-cluster reference recorded when that turn was ingested). Being \
linked means they were once judged topically or evidentially connected -- it does \
NOT mean they are useful for THIS query. Judge each one on its own.

CURRENT QUERY (already resolved to self-contained form):
{query}

WHY THIS THREAD WAS ROUTED HERE (context, not instruction):
{router_reasoning}

QUERY SHAPE: {query_shape_upper} (decided upstream; do not re-decide, apply it):
{query_shape_instruction}

TURNS YOU ALREADY SELECTED (fixed -- do not reconsider or drop any of these; \
shown only so you can judge whether a new candidate adds something they do not \
already cover):
{iteration1_turns}

NEW CANDIDATES (pulled in via cross-cluster reference; judge EACH independently):
{candidate_turns}

For each new candidate, accept it ONLY if it adds something the query needs that \
is NOT already covered by the turns you already selected -- a distinct fact, a \
different sub-topic of the same subject, or evidence from the OTHER thread the \
query genuinely depends on. Reject a candidate that is topically present but \
redundant with what you already have, or that connects to the selected turn's \
subject without addressing this query. It is normal and expected to accept \
NOTHING here -- most cross-cluster references will not be useful for a given \
query. Give a brief reasoning per accepted turn, written so it reads as a \
STANDALONE justification (it will be shown without the iteration-1 turns \
alongside it): explain what this turn adds and why it's relevant to the query, \
not just that it's "linked"."""


def run_turn_selector_iteration2(
    query: str,
    reference_candidate_ids: List[int],
    iteration1_selections: List[TurnSelection],
    syringe: "Syringe",
    trace: Optional[dict] = None,
    router_reasoning: str = "",
    query_shape: str = "pointed",
) -> TurnSelectionDecision:
    """Iteration 2 of turn selection: judges ONLY cross-cluster reference
    candidates pulled in via turns iteration 1 already selected. Iteration 1's
    own selections are LOCKED -- shown here as fixed CONTEXT, never re-decided,
    never droppable by this call. Returns a TurnSelectionDecision covering ONLY
    the accepted reference_candidate_ids (a strict subset); the caller merges
    this with iteration 1's own selections, which always survive unconditionally.

    ``reference_candidate_ids`` is expected to already be deduped against
    iteration 1's own selected ids by the caller (retriever.py) — a candidate
    that iteration 1 already picked is not re-presented here."""
    cfg = syringe.config
    tr = trace if trace is not None else {}
    if not reference_candidate_ids:
        return TurnSelectionDecision(selections=[])
    cands = [syringe.turns[t] for t in reference_candidate_ids if t in syringe.turns]
    if not cands:
        return TurnSelectionDecision(selections=[])

    from ...core.messages import render_turn
    iter1_turns = [syringe.turns[s.turn_id] for s in iteration1_selections
                   if s.turn_id in syringe.turns]
    iter1_rendered = "\n".join(
        f"{render_turn(t, max_chars=220)}\n  (why iteration 1 selected this: {s.reasoning})"
        for t, s in zip(iter1_turns, iteration1_selections)
    ) or "(none)"
    cand_rendered = "\n".join(
        render_turn(t, max_chars=220, with_entities=True) for t in cands)

    shape = query_shape if query_shape in _SHAPE_INSTRUCTIONS else "pointed"
    prompt = _ITERATION2_PROMPT.format(
        query=query,
        router_reasoning=router_reasoning.strip() or "(none given)",
        query_shape_upper=shape.upper(),
        query_shape_instruction=_SHAPE_INSTRUCTIONS[shape],
        iteration1_turns=iter1_rendered,
        candidate_turns=cand_rendered,
    )
    decision = syringe.summary_llm.generate_structured(
        prompt, TurnSelectionDecision, max_tokens=cfg.retrieval_max_tokens)
    valid = {t.turn_id for t in cands}
    decision.selections = [s for s in decision.selections if s.turn_id in valid]
    tr["iteration2_candidate_ids"] = sorted(t.turn_id for t in cands)
    tr["iteration2_accepted_ids"] = sorted(s.turn_id for s in decision.selections)
    return decision
