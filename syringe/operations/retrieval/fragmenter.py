"""Layer 3 — artifact fragmenter (spec §6.3-NEW).

For the artifacts produced by the selected turns, the LLM decides which are
needed and proposes a ``fragment_spec`` for the relevant slice. The PROTOCOL then
executes that spec against the real artifact (we never trust the LLM to reproduce
data verbatim — it selects, the protocol extracts). This yields minimal,
faithful artifact context.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from ...schemas import ArtifactFragment, ArtifactFragmentDecision

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """You are assembling the working memory an agent needs to handle the \
CURRENT query. Below are artifacts (tool outputs) produced by earlier turns, each \
with a preview showing what FORMS are available (e.g. a query/code AND a result).

ARTIFACTS:
{artifacts}

CURRENT QUERY:
{query}

For each artifact decide:
- include: does the agent plausibly need it? PRIORITIZE RECALL — the agent \
depends on having everything it needs and can ignore extra context, but MISSING \
context causes failure. When in doubt, INCLUDE.
- form: what form of the artifact the query needs —
    'full'   = the whole artifact (the safe default when unsure),
    'query'  = just the producing query/code (to modify or reference it),
    'result' = just the output data/rows (to recall or reuse an answer/value),
    'both'   = query + result,
    'slice'  = a specific sub-part you name in fragment_spec.
  Choose 'result' or 'both' when the query asks to RECALL/REUSE a value or answer \
("show that again", "use the count from before", "what was X"). Choose 'query' \
when it asks to MODIFY/RE-RUN a query. Prefer a RICHER form when uncertain.
- fragment_spec: only for form='slice' (e.g. 'rows 0-4', 'columns a,b', \
'function f', 'fields id,status').
- reasoning: why included and why this form.
Mark clearly-irrelevant artifacts include=false. Err toward inclusion."""


def _candidate_artifacts(turn_ids: List[int], syringe: "Syringe"):
    seen = set()
    arts = []
    for tid in turn_ids:
        turn = syringe.turns.get(tid)
        if not turn:
            continue
        for aid in turn.artifact_ids:
            if aid in seen:
                continue
            seen.add(aid)
            art = syringe.artifacts.get(aid)
            if art:
                arts.append(art)
    return arts


def run_fragmenter(query: str, turn_ids: List[int],
                   syringe: "Syringe") -> ArtifactFragmentDecision:
    cfg = syringe.config
    arts = _candidate_artifacts(turn_ids, syringe)
    if not arts:
        return ArtifactFragmentDecision(fragments=[])

    # Rich preview so the LLM can see what FORMS are available (query AND result).
    rendered = "\n".join(
        f"[{a.artifact_id}] type={a.artifact_type.value} from turn {a.turn_id}:\n"
        f"{syringe.protocol.fragment_preview(a)}"
        for a in arts
    )
    prompt = _PROMPT.format(artifacts=rendered, query=query)
    decision = syringe.reasoning_llm.generate_structured(
        prompt, ArtifactFragmentDecision, max_tokens=cfg.retrieval_max_tokens)

    valid = {a.artifact_id for a in arts}
    out: List[ArtifactFragment] = []
    for frag in decision.fragments:
        if frag.artifact_id not in valid or not frag.include:
            continue
        # The LLM chose a FORM; the protocol renders it faithfully (recall-first:
        # on any error, fall back to the whole artifact rather than dropping it).
        art = syringe.artifacts[frag.artifact_id]
        form = (frag.form or "full").lower()
        if not cfg.enable_fragmenting:
            form = "full"
        from ...observability import safe_call
        frag.rendered_fragment = safe_call(
            syringe.protocol.fragment, art, form=form,
            fragment_spec=frag.fragment_spec,
            fallback=syringe.protocol.render_artifact_for_context(
                art, max_tokens=cfg.fragment_max_tokens),
            name="protocol.fragment")
        out.append(frag)
    decision.fragments = out
    return decision
