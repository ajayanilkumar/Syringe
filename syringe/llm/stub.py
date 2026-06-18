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
        # default: empty instance
        from .base import _empty_instance
        return _empty_instance(schema)
