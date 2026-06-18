"""Layer 0 — recency gate (spec §6.3-NEW).

Shows the LLM the current query + the last k turns and asks whether ANY past
memory is needed, and if so whether the recent turns already suffice. This is the
early-exit that lets a self-contained turn inject ZERO memory.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from ...schemas import RecencyDecision

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """You manage the working memory of a tool-using agent. Decide what \
past context (if any) the agent needs to handle the CURRENT user query.

You are shown the most recent turns of the session. Each turn has a summary and \
the tools it ran.

RECENT TURNS:
{recent}

CURRENT QUERY:
{query}

Decide (PRIORITIZE RECALL — when uncertain, retrieve; a missing-context failure
is far worse than including a little extra):
- needs_memory: does answering this query plausibly require ANY context beyond \
the query itself (any past turn or tool output)? Only false when the query is \
CLEARLY self-contained (a fresh unrelated request or general knowledge). If there \
is any chance it references prior context, set true.
- sufficient_in_recent: true ONLY if you are confident ALL needed context is in \
the recent turns shown; if any needed context might be older, set false so the \
deeper search runs.
- recent_turn_ids: which of the shown recent turn ids are relevant.
- reasoning: one or two sentences."""


def _render_recent(syringe: "Syringe", k: int) -> List[str]:
    ids = sorted(syringe.turns.keys(), reverse=True)[:k]
    ids = sorted(ids)
    lines = []
    for tid in ids:
        t = syringe.turns[tid]
        tools = "; ".join(
            f"{tc.tool_name}({tc.result_summary or ''})" for tc in t.tool_calls
        )
        summary = t.turn_summary or t.user_query
        lines.append(f"Turn {tid}: {summary}" + (f" | tools: {tools}" if tools else ""))
    return lines


def run_recency_gate(query: str, syringe: "Syringe") -> RecencyDecision:
    cfg = syringe.config
    recent_lines = _render_recent(syringe, cfg.recency_gate_k)
    if not recent_lines:
        # First turn of the session — nothing to retrieve.
        return RecencyDecision(needs_memory=False, sufficient_in_recent=False,
                               recent_turn_ids=[], reasoning="No prior turns.")
    prompt = _PROMPT.format(recent="\n".join(recent_lines), query=query)
    return syringe.summary_llm.generate_structured(
        prompt, RecencyDecision, max_tokens=cfg.retrieval_max_tokens)
