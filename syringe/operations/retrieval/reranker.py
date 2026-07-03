"""Phase-2 precision reranker (spec: recall-then-rerank).

The read path's Phase 1 (router → selector → recent/adjacency/links →
completeness) is deliberately RECALL-maximizing: it casts a wide net so the
gold turn is almost always in the candidate set (high recall@k), at the cost of
a large, noisy set (~30-40 turns). Phase 2 is the PRECISION counterweight: one
LLM call scores each candidate for how DIRECTLY it answers the query, so the
caller keeps only the turns a reader actually needs.

Design contract:
  - Non-destructive: this returns per-turn relevance scores; the retriever
    decides what to keep (threshold), and preserves the full Phase-1 set for
    recall@k / provenance. The metric is never gamed.
  - Distinct question from the selector: the selector asks "could this be
    relevant?" (inclusive); the reranker asks "rank by direct answer-value"
    (discriminative).
  - Graceful: on any LLM/parse failure, returns empty scores and the retriever
    falls back to keeping the full set (recall-first default preserved).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

from ...schemas import RerankDecision

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """You are ranking candidate memory turns by how DIRECTLY each one \
helps answer the CURRENT query. This is a precision pass: the candidates were \
already filtered for topical relevance, so most are on-topic — your job is to \
separate the turns that actually CONTAIN or DIRECTLY SUPPORT the answer from \
the merely-related ones.

CANDIDATE TURNS:
{turns}

CURRENT QUERY:
{query}

For EACH candidate, give a relevance score from 0.0 to 1.0:
  1.0 = states or directly implies the answer to the query
  0.6-0.9 = provides evidence needed to derive the answer (multi-hop link)
  0.1-0.5 = on-topic / same entities but not needed to answer
  0.0 = not useful for this query
Score every listed turn_id. Be discriminative — do not give everything a high \
score; the point is to surface the few turns a reader truly needs."""


def rerank_turns(query: str, candidate_ids: List[int],
                 syringe: "Syringe") -> Dict[int, float]:
    """Score each candidate turn 0-1 by direct relevance to ``query``. Returns
    ``{turn_id: relevance}``; empty dict on failure (caller keeps all)."""
    from ...core.messages import render_turn
    from ...observability import safe_call

    turns = [syringe.turns[t] for t in candidate_ids if t in syringe.turns]
    if not turns:
        return {}

    rendered = "\n".join(
        f"[turn {t.turn_id}] {render_turn(t, max_chars=220)}" for t in turns)
    prompt = _PROMPT.format(turns=rendered, query=query)

    decision = safe_call(
        syringe.reasoning_llm.generate_structured, prompt, RerankDecision,
        max_tokens=getattr(syringe.config, "retrieval_max_tokens", 1024),
        fallback=RerankDecision(ranked=[]), name="precision_rerank")

    valid = {t.turn_id for t in turns}
    scores: Dict[int, float] = {}
    for r in decision.ranked:
        if r.turn_id in valid:
            # clamp to [0,1] — models occasionally drift outside
            scores[r.turn_id] = max(0.0, min(1.0, float(r.relevance)))
    return scores
