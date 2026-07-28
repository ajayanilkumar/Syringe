"""Deterministic stub LLM for testing the retrieval cascade offline.

The v3 cascade is LLM-driven, so it can't be exercised with the extractive
fallback (which can't make structured decisions). ``StubRetrievalLLM`` returns
schema-valid decisions using simple, deterministic rules so cascade *logic* can
be unit-tested without a real model:

- recency gate: needs_memory if the query has any back-reference cue; never
  "sufficient_in_recent" (forces the full cascade) unless configured.
- cluster router: selects ALL shown clusters (recall-maximal, deterministic).
- turn selector: selects ALL shown turns.
- fragmenter: includes every artifact, whole (no fragment_spec).

This is a TEST DOUBLE, not a production path. Real runs use Gemini.
"""
from __future__ import annotations

import re
from typing import Type, TypeVar

from pydantic import BaseModel

from .base import LLMInterface
from ..schemas import (
    ArtifactFragment,
    ArtifactFragmentDecision,
    ClusterAssignmentDecision,
    ClusterRouteDecision,
    RecencyDecision,
    TurnSelection,
    TurnSelectionDecision,
)

T = TypeVar("T", bound=BaseModel)

_BACKREF = re.compile(
    r"\b(earlier|before|previous|that|those|again|re-?run|compare|combine|"
    r"the\s+\w+\s+(data|query|table|result|analysis))\b", re.IGNORECASE)
_CLUSTER_ID = re.compile(r"\[([\w-]+)\]")
_TURN_ID = re.compile(r"Turn (\d+):")
_ART_ID = re.compile(r"\[(art_[\w]+)\]")


class StubRetrievalLLM(LLMInterface):
    def __init__(self, needs_memory_default: bool = True):
        self.needs_memory_default = needs_memory_default

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        return ""

    def generate_structured(self, prompt: str, schema: Type[T], max_tokens: int = 1024) -> T:
        if schema is RecencyDecision:
            needs = bool(_BACKREF.search(prompt)) or self.needs_memory_default
            return RecencyDecision(needs_memory=needs, sufficient_in_recent=False,
                                   recent_turn_ids=[], reasoning="stub")  # type: ignore[return-value]
        if schema is ClusterRouteDecision:
            ids = _CLUSTER_ID.findall(prompt)
            return ClusterRouteDecision(cluster_ids=ids, reasoning="stub: all")  # type: ignore[return-value]
        if schema is TurnSelectionDecision:
            ids = [int(x) for x in _TURN_ID.findall(prompt)]
            return TurnSelectionDecision(  # type: ignore[return-value]
                selections=[TurnSelection(turn_id=i, reasoning="stub") for i in ids])
        if schema is ArtifactFragmentDecision:
            ids = _ART_ID.findall(prompt)
            return ArtifactFragmentDecision(  # type: ignore[return-value]
                fragments=[ArtifactFragment(artifact_id=a, include=True,
                                            fragment_spec=None, reasoning="stub")
                           for a in ids])
        if schema is ClusterAssignmentDecision:
            return self._assign_cluster_stub(prompt)
        if schema.__name__ == "StageADecision":
            # v4 write-path Stage A: deterministic assignment (content-word overlap),
            # resolved_text == raw turn, entities == its content words.
            return self._stage_a_stub(prompt, schema)
        if schema.__name__ == "_RouteDecision":
            # v4 read-path router: route to ALL shown clusters (recall-maximal), echo
            # the query as resolved, extract its content words as entities.
            ids = _CLUSTER_ID.findall(prompt)
            qparts = prompt.split("CURRENT QUERY:")
            qtext = (qparts[1] if len(qparts) > 1 else "").split("Instructions:")[0].strip()
            ents = sorted({w for w in re.findall(r"[a-z]{3,}", qtext.lower())
                           if w not in _GENERIC})
            return schema(resolved_query=qtext.strip(), query_entities=ents,
                          cluster_ids=ids, reasoning="stub: all")
        if schema.__name__ == "CompletenessCheck":
            # deterministic: assume the cascade's selection was complete
            return schema(complete=True, missing_turn_ids=[], reasoning="stub")
        if schema.__name__ == "NarratedDose":
            # Deterministic narration: pass every retrieved turn through with its
            # rendered text, and name every artifact. Keep-all mirrors the other
            # stubs, so a test that asserts on dose contents sees the same turns
            # it would without narration.
            #
            # This must exist. Without it the stub returns an empty NarratedDose,
            # the narrator correctly rejects it as unusable, and EVERY test draw
            # silently falls back to the deterministic path -- so the suite would
            # pass while exercising none of the narrator, and burn its retries
            # doing it.
            from ..schemas import NarratedTurn
            turns = []
            for m in re.finditer(r"^\[turn (\d+)\] (.*)$", prompt, re.M):
                turns.append(NarratedTurn(turn_id=int(m.group(1)),
                                          content=m.group(2).strip()[:400]))
            arts = re.findall(r"^\[(art_[^\]]+)\]", prompt, re.M)
            return schema(summary="stub narration", turns=turns,
                          artifact_ids=arts, omitted="stub")
        # default: empty instance
        from .base import _empty_instance
        return _empty_instance(schema)

    def _stage_a_stub(self, prompt: str, schema):
        """v4 Stage A proxy: pick the cluster whose summary shares the most content
        words with the CURRENT TURN (generic words excluded); else 'new'. Resolved
        text is the raw turn; entities are its content words."""
        parts = prompt.split("CURRENT TURN:")
        clusters_blob = parts[0].split("PREVIOUS")[0]  # only the cluster summaries
        # The turn is the text after the marker, up to the trailing Instructions block.
        tail = (parts[1] if len(parts) > 1 else "")
        # strip the trailing Instructions block AND the CURRENT TURN DATE /
        # RESOURCES lines -- their boilerplate words would otherwise land in
        # turn_words and skew the content-overlap assignment.
        turn_text = tail.split("Instructions:")[0]
        turn_text = turn_text.split("CURRENT TURN DATE:")[0]
        turn_text = turn_text.split("CURRENT TURN RESOURCES:")[0].strip()
        # Entities are drawn from the WHOLE exchange, mirroring the real Stage A:
        # a response routinely introduces alternate names ("also called BE-B")
        # that a later query will be phrased in, and reading the user side alone
        # drops them. Assignment still keys off the turn text only.
        exch = ""
        if "FULL EXCHANGE DETAIL" in tail:
            exch = tail.split("FULL EXCHANGE DETAIL", 1)[1]
            exch = exch.split("Instructions:")[0]
            exch = exch.split(":", 1)[-1].strip()

        def content_words(text):
            return {w for w in re.findall(r"[a-z]{3,}", text.lower())
                    if w not in _GENERIC}

        turn_words = content_words(turn_text)
        best_id, best_overlap = None, 0
        for line in clusters_blob.splitlines():
            m = _CLUSTER_ID.search(line)
            if not m:
                continue
            overlap = len(turn_words & content_words(line))
            if overlap > best_overlap:
                best_overlap, best_id = overlap, m.group(1)
        decision = best_id if (best_id and best_overlap >= 1) else "new"
        return schema(decision=decision, reasoning="stub",
                      resolved_text=turn_text,
                      entities=sorted(turn_words | content_words(exch)))

    def _assign_cluster_stub(self, prompt: str) -> ClusterAssignmentDecision:
        """Deterministic proxy: join the candidate cluster sharing the most
        *content* words with the NEW TURN (generic verbs/nouns excluded so a new
        topic like 'churn' doesn't join 'sales' just because both say 'load
        data'); start new if no meaningful overlap."""
        parts = prompt.split("NEW TURN:")
        clusters_blob = parts[0]
        turn_text = parts[1] if len(parts) > 1 else ""

        def content_words(text):
            return {w for w in re.findall(r"[a-z]{3,}", text.lower())
                    if w not in _GENERIC}

        turn_words = content_words(turn_text)
        best_id, best_overlap = None, 0
        for line in clusters_blob.splitlines():
            m = _CLUSTER_ID.search(line)
            if not m:
                continue
            overlap = len(turn_words & content_words(line))
            if overlap > best_overlap:
                best_overlap, best_id = overlap, m.group(1)
        return ClusterAssignmentDecision(
            cluster_id=best_id if best_overlap >= 1 else None, reasoning="stub")


# Generic words that shouldn't drive a topic-join decision in the stub.
_GENERIC = {
    "load", "show", "data", "dataset", "the", "and", "now", "all", "from",
    "get", "give", "list", "into", "with", "for", "this", "that", "turn",
    "tools", "response", "loaded", "warehouse", "records", "rows", "summary",
    "cluster", "topic", "query", "result", "tool", "executed", "sql",
}
