"""Layer 2 — turn selector (spec §6.3-NEW).

Within the chosen cluster(s), shows the LLM the query + candidate turn summaries
(shortlist hybrid) and asks which specific turns the query references/depends on.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np

from ...schemas import TurnSelectionDecision
from ...utils.similarity import cosine_similarity
from .shortlist import shortlist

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

PRIORITIZE RECALL: include any turn that plausibly contains relevant information; a \
missed turn causes failure, while a little extra is harmless. When uncertain, \
INCLUDE it. It is rarely correct to select NOTHING when a relevant topic was \
found — if turns are on-topic, pick the ones most likely to hold the answer. Give \
a brief reasoning per selected turn."""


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
                      cluster_ids: List[str], syringe: "Syringe") -> TurnSelectionDecision:
    cfg = syringe.config
    turn_ids = _candidate_turn_ids(cluster_ids, syringe)
    turns = [syringe.turns[t] for t in turn_ids if t in syringe.turns]
    if not turns:
        return TurnSelectionDecision(selections=[])

    cands = shortlist(
        turns, cfg.turn_shortlist_cap,
        query_embedding=query_embedding,
        candidate_embeddings=[t.user_query_embedding for t in turns],
    )
    rendered = []
    for t in cands:
        tools = "; ".join(
            f"{tc.tool_name}({tc.result_summary or ''})" for tc in t.tool_calls
        )
        rendered.append(
            f"Turn {t.turn_id}: asked '{t.user_query[:120]}'"
            + (f" | tools: {tools}" if tools else "")
            + (f" | result: {t.agent_response[:100]}" if t.agent_response else "")
        )
    prompt = _PROMPT.format(turns="\n".join(rendered), query=query)
    decision = syringe.reasoning_llm.generate_structured(
        prompt, TurnSelectionDecision, max_tokens=cfg.retrieval_max_tokens)
    valid = {t.turn_id for t in cands}
    decision.selections = [s for s in decision.selections if s.turn_id in valid]

    # Recall backstop: the router already judged this cluster relevant, so injecting
    # NOTHING is almost always a selector miss (esp. on fact-recall QA over dialogue,
    # where evidence turns don't "depend on" the query). Fall back to the most
    # query-similar candidate turns — deterministic, on-topic, no extra LLM call.
    if not decision.selections and cands:
        from ...schemas import TurnSelection
        ranked = sorted(
            cands,
            key=lambda t: (cosine_similarity(query_embedding, t.user_query_embedding)
                           if t.user_query_embedding is not None else -1.0),
            reverse=True,
        )
        k = max(1, min(getattr(cfg, "turn_selector_fallback_k", 3), len(ranked)))
        decision.selections = [
            TurnSelection(turn_id=t.turn_id,
                          reasoning="embedding-similarity fallback (selector returned empty)")
            for t in ranked[:k]
        ]
    return decision
