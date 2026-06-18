"""Completeness check — final recall-safety pass (recall-first design).

After the cascade assembles a Memory, this asks the LLM whether anything the
query obviously needs is missing, and back-fills additional turns. This is the
recall guarantee: even if an earlier layer under-selected, this catches it.

Runs on the light tier (it's a yes/no + a short list). Skipped when memory is
empty (a self-contained turn that legitimately needs nothing).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Set

from ...schemas import CompletenessCheck, MemoryItem

if TYPE_CHECKING:
    from ...core.graph import Syringe
    from ...schemas import Memory

_PROMPT = """An agent is about to handle the CURRENT query using the assembled \
context below. Your job is a RECALL safety check: is anything the query plainly \
needs MISSING from this context?

CURRENT QUERY:
{query}

ASSEMBLED CONTEXT (turn ids already included: {included}):
{context}

AVAILABLE PAST TURNS NOT YET INCLUDED:
{candidates}

If the assembled context is sufficient, set complete=true. Otherwise list \
missing_turn_ids from the available turns that should be added. Bias toward \
completeness — if a turn is plausibly needed and isn't included, add it. Do not \
add turns that are clearly irrelevant."""


def run_completeness_check(query: str, memory: "Memory", syringe: "Syringe") -> None:
    """Mutate ``memory`` in place, adding any missing turns the LLM flags."""
    if memory.is_empty():
        return
    included: Set[int] = {it.source_turn_id for it in memory.items
                          if it.source_turn_id is not None}
    candidates = [t for tid, t in sorted(syringe.turns.items()) if tid not in included]
    if not candidates:
        return

    cand_lines = "\n".join(
        f"Turn {t.turn_id}: {t.turn_summary or t.user_query[:100]}"
        for t in candidates[-30:]  # cap the prompt
    )
    ctx = memory.to_string() if hasattr(memory, "to_string") else "\n".join(
        it.content for it in memory.items)
    prompt = _PROMPT.format(query=query, included=sorted(included),
                            context=ctx[:4000], candidates=cand_lines)
    try:
        check = syringe.summary_llm.generate_structured(
            prompt, CompletenessCheck, max_tokens=syringe.config.retrieval_max_tokens)
    except Exception:
        return

    memory.cascade_trace["completeness_check"] = check.reasoning
    if check.complete:
        return
    for tid in check.missing_turn_ids:
        if tid in included or tid not in syringe.turns:
            continue
        turn = syringe.turns[tid]
        memory.items.append(MemoryItem(
            kind="turn", source_turn_id=tid,
            content=_turn_text(turn),
            reasoning=f"back-filled by completeness check: {check.reasoning[:80]}"))
        included.add(tid)


def _turn_text(turn) -> str:
    tools = "; ".join(
        f"{tc.tool_name}({tc.result_summary or ''})" for tc in turn.tool_calls)
    parts = [f"Turn {turn.turn_id}: {turn.user_query}"]
    if tools:
        parts.append(f"tools: {tools}")
    if turn.agent_response:
        parts.append(f"response: {turn.agent_response[:200]}")
    return " | ".join(parts)
