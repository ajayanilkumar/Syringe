"""Layer 2 — turn selector (spec §6.3-NEW).

Within the chosen cluster(s), shows the LLM the query + candidate turn summaries
(shortlist hybrid) and asks which specific turns the query references/depends on.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np

from ...schemas import TurnSelectionDecision
from .shortlist import shortlist

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """Within the relevant topic(s), pick the specific past turns the agent \
needs to handle the CURRENT query. Each turn shows its id, what the user asked, \
the tools it ran, and what it produced.

CANDIDATE TURNS:
{turns}

CURRENT QUERY:
{query}

Select the turns whose content (queries, tool calls, or outputs) the current \
query references or depends on. PRIORITIZE RECALL: include any turn that is \
plausibly referenced — the agent depends on having the right context and can \
ignore a little extra, but a missed turn causes failure. When uncertain whether \
a turn is needed, INCLUDE it. Give a brief reasoning per selected turn."""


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
    return decision
