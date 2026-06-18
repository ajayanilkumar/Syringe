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

_PROMPT = """The agent may need data produced by earlier tool calls. Below are \
the available artifacts (tool outputs) with a compact preview. For EACH, decide \
whether it is needed for the CURRENT query, and if so specify ONLY the relevant \
fragment — not the whole output.

ARTIFACTS:
{artifacts}

CURRENT QUERY:
{query}

For each artifact:
- include: whether the agent needs it.
- fragment_spec: a precise, executable description of the relevant slice, e.g. \
"rows 0-4", "columns region,revenue", "function parse_config", "first 200 chars". \
Leave empty to include the whole (small) artifact.
- reasoning: why included/excluded and why this fragment.
Only return entries for artifacts you considered; omit irrelevant ones or mark \
include=false."""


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

    rendered = "\n".join(
        f"[{a.artifact_id}] type={a.artifact_type.value} from turn {a.turn_id}: "
        f"{a.compact_repr[:300]}"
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
        # Execute the fragment spec against the real artifact via the protocol
        # (the LLM selects; the protocol extracts -> faithful data).
        art = syringe.artifacts[frag.artifact_id]
        if cfg.enable_fragmenting and frag.fragment_spec:
            try:
                frag.rendered_fragment = syringe.protocol.fragment(art, frag.fragment_spec)
            except Exception:
                frag.rendered_fragment = syringe.protocol.render_artifact_for_context(
                    art, max_tokens=cfg.fragment_max_tokens)
        else:
            frag.rendered_fragment = syringe.protocol.render_artifact_for_context(
                art, max_tokens=cfg.fragment_max_tokens)
        out.append(frag)
    decision.fragments = out
    return decision
