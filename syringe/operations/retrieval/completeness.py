"""Completeness check — final recall-safety pass (recall-first design).

After the cascade assembles a Memory, this asks the LLM whether anything the
query obviously needs is missing, and back-fills additional turns. This is the
recall guarantee: even if an earlier layer under-selected, this catches it.

Runs on the light tier (it's a yes/no + a short list). Skipped when memory is
empty (a self-contained turn that legitimately needs nothing).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

from ...schemas import CompletenessCheck, MemoryItem

if TYPE_CHECKING:
    from ...core.graph import Syringe
    from ...schemas import Memory

_PROMPT = """An agent is about to handle the CURRENT query using the assembled \
context below. Your job is a RECALL safety check: is anything the query plainly \
needs MISSING from this context? This is an ADVERSARIAL re-check of the turn \
selector's own decision -- the selector already rejected every "AVAILABLE" turn \
below once; your job is to catch it if that rejection was wrong for even one of \
them, not to rubber-stamp it.

CURRENT QUERY:
{query}

QUERY SHAPE: {query_shape_upper}
{query_shape_instruction}

ASSEMBLED CONTEXT (turn ids already included: {included}):
{context}

EVERY OTHER TURN IN THIS CLUSTER, NOT YET INCLUDED (the selector saw these and \
chose not to select them -- check each one specifically: does it state, imply, \
or contribute a fact this query needs that the assembled context above does not \
already have?):
{candidates}

If the assembled context is sufficient, set complete=true. Otherwise list \
missing_turn_ids from the available turns that should be added. Bias toward \
completeness — if a turn is plausibly needed and isn't included, add it. Do not \
add turns that are clearly irrelevant."""

_SHAPE_INSTRUCTIONS = {
    "pointed": "One missed turn here is a wrong answer, not a short one -- check "
              "carefully, but do not add turns just because they mention the "
              "same entity.",
    "aggregating": "This query's answer is the FULL set of distinct items the "
                   "evidence supports. A dose that already looks complete "
                   "(several turns, reasonable length) can still be silently "
                   "missing one sibling item -- that failure does NOT show up "
                   "as an empty or short context, so judge each candidate "
                   "individually: does it add an item not already covered?",
}


def run_completeness_check(query: str, memory: "Memory", syringe: "Syringe",
                          candidate_turn_ids: Optional[List[int]] = None,
                          query_shape: str = "pointed") -> None:
    """Mutate ``memory`` in place, adding any missing turns the LLM flags.

    ``candidate_turn_ids``: restrict the "not yet included" pool to these turns
    (the routed cluster's own candidates) rather than every turn in the session.
    Once routing has committed to a cluster, checking turns from unrelated
    threads both wastes budget and dilutes the one LLM call across candidates
    that were never in play. ``None`` keeps the old whole-session behavior (used
    only when no cluster was routed at all, so there is nothing to scope to).

    This is the "no way we can miss any context within the correct cluster" recall
    backstop: framed adversarially (re-check the selector's OWN rejections, not a
    generic "is anything missing"), shows every within-cluster candidate the
    selector saw rather than a truncated/undifferentiated slice, and — for an
    AGGREGATING query — runs on the REASONING tier (not the light summary tier):
    "did we drop a sibling item" is exactly the judgment call the light tier was
    shown to get wrong (LoCoMo multi-hop/temporal doses missing gold siblings)."""
    if memory.is_empty():
        return
    included: Set[int] = {it.source_turn_id for it in memory.items
                          if it.source_turn_id is not None}
    if candidate_turn_ids is not None:
        pool = [(tid, syringe.turns[tid]) for tid in candidate_turn_ids
                if tid in syringe.turns]
    else:
        pool = list(syringe.turns.items())
    candidates = [t for tid, t in sorted(pool) if tid not in included]
    if not candidates:
        return

    from ...core.messages import render_turn
    # Cluster-scoped candidates are the routed cluster's OWN turns, already a
    # small pool by construction -- show all of them rather than truncating to
    # the most-recent 30 (the old whole-session cap), since a dropped-but-real
    # candidate from earlier in a long cluster is exactly what this check exists
    # to catch. Still cap defensively against a pathologically huge cluster.
    shown = candidates if len(candidates) <= 60 else candidates[-60:]
    cand_lines = "\n".join(render_turn(t, max_chars=140, with_entities=True) for t in shown)
    # Include WHY each already-included item is there (the selector's own
    # reasoning), not just its text -- so this check can weigh "the selector
    # kept this because X" against a rejected candidate, instead of judging
    # both sides on raw content alone.
    ctx = "\n".join(
        f"{it.content}" + (f"  (kept because: {it.reasoning})" if it.reasoning else "")
        for it in memory.items)
    shape = query_shape if query_shape in _SHAPE_INSTRUCTIONS else "pointed"
    prompt = _PROMPT.format(query=query, included=sorted(included),
                            context=ctx[:4000], candidates=cand_lines,
                            query_shape_upper=shape.upper(),
                            query_shape_instruction=_SHAPE_INSTRUCTIONS[shape])
    from ...observability import safe_call
    # Light tier: only Stage A (ingest) and the cluster router use the
    # reasoning tier. This check re-examines an already-narrowed candidate set
    # (the routed cluster's own turns), a narrower task than deciding the
    # session's structure.
    check = safe_call(
        syringe.summary_llm.generate_structured, prompt, CompletenessCheck,
        max_tokens=syringe.config.retrieval_max_tokens, fallback=None,
        name="completeness_check")
    if check is None:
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
    from ...core.messages import render_turn
    return render_turn(turn, max_chars=240)
