"""Phase 2 (mid-turn cross-reference fix): sub-turn fact nodes.

Tests written first (TDD) against the planned API:
  - ``LLMFactExtractor`` in ``operations/metadata.py``
  - ``TurnNode.facts`` / ``TurnNode.fact_embeddings``
  - ``config.extract_facts_llm`` wired into ingest (Run 3: facts_nolink)
  - ``config.use_fact_links`` wired into ``_wire_reference_link`` (Run 4: facts_link)

All offline: ``HashingEmbeddingModel`` (deterministic, no API) + small local fake
LLMs. No network calls.
"""
from __future__ import annotations

from typing import List, Optional, Type, TypeVar

import numpy as np
import pytest
from pydantic import BaseModel

from syringe import Syringe, SyringeConfig, ResearchProtocol
from syringe.core.types import TurnNode
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm.base import LLMInterface
from syringe.operations.metadata import LLMFactExtractor
from syringe.schemas import FactExtraction

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------- #
# Local fake LLMs (no network) — deterministic, minimal
# --------------------------------------------------------------------------- #

class _FakeFactLLM(LLMInterface):
    """Returns a fixed FactExtraction for any prompt; records calls made."""

    def __init__(self, facts: Optional[List[str]] = None):
        self.facts = facts if facts is not None else []
        self.calls: List[str] = []

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        return ""

    def generate_structured(self, prompt: str, schema: Type[T], max_tokens: int = 1024) -> T:
        self.calls.append(prompt)
        if schema is FactExtraction:
            return FactExtraction(facts=list(self.facts))  # type: ignore[return-value]
        return schema.model_construct()


class _BrokenLLM(LLMInterface):
    """Raises on every call — exercises the extractor's failure path."""

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        raise RuntimeError("boom")

    def generate_structured(self, prompt: str, schema: Type[T], max_tokens: int = 1024) -> T:
        raise RuntimeError("boom")


class _AlwaysVerifyLLM(LLMInterface):
    """Confirms every Stage-2 reference-link candidate — for tests exercising
    Stage 1's candidate selection (embedding/fact similarity) in isolation."""

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        return ""

    def generate_structured(self, prompt: str, schema: Type[T], max_tokens: int = 1024) -> T:
        from syringe.schemas import ReferenceLinkVerification
        if schema is ReferenceLinkVerification:
            return ReferenceLinkVerification(is_reference=True, reasoning="test")  # type: ignore[return-value]
        return schema.model_construct()


# --------------------------------------------------------------------------- #
# LLMFactExtractor unit tests
# --------------------------------------------------------------------------- #

def test_extractor_returns_facts_from_structured_output():
    llm = _FakeFactLLM(facts=["fact one", "fact two"])
    extractor = LLMFactExtractor(llm)
    facts = extractor.extract("some turn text")
    assert facts == ["fact one", "fact two"]
    assert len(llm.calls) == 1


def test_extractor_caps_at_max_facts_per_turn():
    llm = _FakeFactLLM(facts=["a", "b", "c", "d", "e", "f"])
    extractor = LLMFactExtractor(llm, max_facts=3)
    assert extractor.extract("text") == ["a", "b", "c"]


def test_extractor_degrades_to_empty_list_on_llm_failure():
    extractor = LLMFactExtractor(_BrokenLLM())
    assert extractor.extract("some turn text") == []


def test_extractor_returns_empty_on_empty_text():
    llm = _FakeFactLLM(facts=["should not appear"])
    extractor = LLMFactExtractor(llm)
    assert extractor.extract("") == []
    assert extractor.extract("   ") == []
    assert llm.calls == []  # never even calls the LLM on empty input


def test_extractor_strips_and_drops_blank_facts():
    llm = _FakeFactLLM(facts=["  real fact  ", "", "   ", "another"])
    extractor = LLMFactExtractor(llm)
    assert extractor.extract("text") == ["real fact", "another"]


# --------------------------------------------------------------------------- #
# Ingest wiring (Run 3: facts_nolink — extract_facts_llm folds facts into the
# enriched-key embedding, config.py:build_enriched_key already accepted facts=)
# --------------------------------------------------------------------------- #

def _make_syringe(extract_facts_llm: bool, llm) -> Syringe:
    return Syringe(
        protocol=ResearchProtocol(),
        embedding_model=HashingEmbeddingModel(dim=256),
        config=SyringeConfig(
            context_budget=8000,
            generate_summaries=False,       # no LLM call for summaries
            llm_cluster_assignment=False,   # no LLM call for Stage A; cosine fallback
            extract_facts_llm=extract_facts_llm,
        ),
        llm=llm,
    )


def test_extract_facts_llm_off_by_default_no_facts_no_extra_calls():
    llm = _FakeFactLLM(facts=["should never appear"])
    sg = _make_syringe(extract_facts_llm=False, llm=llm)
    turn = sg.inject_messages([
        {"role": "user", "content": "Let's talk about the billing webhook rollout."},
        {"role": "assistant", "content": "Sounds good, let's plan the rollout."},
    ])
    assert turn.facts == []
    assert turn.fact_embeddings is None
    assert llm.calls == []  # fact extraction never invoked when the flag is off


def test_extract_facts_llm_on_populates_turn_facts():
    llm = _FakeFactLLM(facts=["the webhook must not collide with the nightly rotation"])
    sg = _make_syringe(extract_facts_llm=True, llm=llm)
    turn = sg.inject_messages([
        {"role": "user", "content": "Let's talk about the billing webhook rollout."},
        {"role": "assistant", "content": "Sounds good, let's plan the rollout."},
    ])
    assert turn.facts == ["the webhook must not collide with the nightly rotation"]
    assert len(llm.calls) == 1


def test_fact_extraction_sees_the_assistant_message():
    """F15 regression: a buried back-reference often lives in the ASSISTANT message.
    The extractor must be fed the agent response, not just user-derived resolved_text,
    or the connecting fact is never extracted at all."""
    llm = _FakeFactLLM(facts=["placeholder"])
    sg = _make_syringe(extract_facts_llm=True, llm=llm)
    sg.inject_messages([
        {"role": "user", "content": "Let's talk about the onboarding redesign."},
        {"role": "assistant",
         "content": "Sure — note it reuses the SAME_ROLLOUT_MECHANISM that gates payments."},
    ])
    assert len(llm.calls) == 1
    # The one distinctive token from the ASSISTANT message must reach the extractor.
    assert "SAME_ROLLOUT_MECHANISM" in llm.calls[0], (
        "fact extractor was not given the assistant message — back-references in the "
        "assistant turn would be silently dropped")


def test_facts_change_the_enriched_key_embedding():
    """The whole point of Run 3: folding facts into build_enriched_key(...) should
    change the indexed vector vs. the same turn with facts off — proving the fact
    text actually reaches the index, not just sitting unused on the TurnNode."""
    text_user = "Let's talk about the billing webhook rollout."
    text_asst = "Sounds good, let's plan the rollout."

    llm_off = _FakeFactLLM(facts=[])
    sg_off = _make_syringe(extract_facts_llm=False, llm=llm_off)
    turn_off = sg_off.inject_messages(
        [{"role": "user", "content": text_user}, {"role": "assistant", "content": text_asst}])

    llm_on = _FakeFactLLM(facts=["the webhook must not collide with the nightly rotation"])
    sg_on = _make_syringe(extract_facts_llm=True, llm=llm_on)
    turn_on = sg_on.inject_messages(
        [{"role": "user", "content": text_user}, {"role": "assistant", "content": text_asst}])

    assert turn_off.enriched_key_embedding is not None
    assert turn_on.enriched_key_embedding is not None
    assert not np.array_equal(turn_off.enriched_key_embedding, turn_on.enriched_key_embedding)


# --------------------------------------------------------------------------- #
# Fact-level linking (Run 4: facts_link — Stage 1 of _wire_reference_link scores
# a candidate as max(turn_sim, best_fact_sim), so a fact match can clear the bar
# even when the whole-turn embeddings don't)
# --------------------------------------------------------------------------- #

def _turn(turn_id: int, *, query_vec: np.ndarray,
          fact_vecs: Optional[List[np.ndarray]] = None) -> TurnNode:
    return TurnNode(
        turn_id=turn_id,
        user_query=f"turn {turn_id}",
        resolved_text=f"turn {turn_id}",
        user_query_embedding=query_vec,
        fact_embeddings=fact_vecs,
    )


def test_use_fact_links_off_forms_no_edge_when_turn_embeddings_are_far():
    sg = Syringe(protocol=ResearchProtocol(), embedding_model=HashingEmbeddingModel(dim=8),
                config=SyringeConfig(use_fact_links=False),
                retrieval_llm=_AlwaysVerifyLLM())
    far_a = np.array([1.0, 0.0, 0.0, 0.0])
    far_b = np.array([-1.0, 0.0, 0.0, 0.0])       # cosine = -1, well below threshold
    close_fact = np.array([0.0, 1.0, 0.0, 0.0])

    anchor = _turn(0, query_vec=far_a, fact_vecs=[close_fact])
    bridge = _turn(1, query_vec=far_b, fact_vecs=[close_fact.copy()])  # identical fact
    sg.turns[0] = anchor
    sg.turns[1] = bridge

    sg._wire_reference_link(bridge)

    assert 0 not in bridge.references
    assert 1 not in anchor.references


def test_use_fact_links_on_forms_edge_when_facts_match_but_turns_dont():
    sg = Syringe(protocol=ResearchProtocol(), embedding_model=HashingEmbeddingModel(dim=8),
                config=SyringeConfig(use_fact_links=True),
                retrieval_llm=_AlwaysVerifyLLM())
    far_a = np.array([1.0, 0.0, 0.0, 0.0])
    far_b = np.array([-1.0, 0.0, 0.0, 0.0])       # turn-level cosine = -1: no bridge here
    close_fact = np.array([0.0, 1.0, 0.0, 0.0])   # identical fact vectors: cosine = 1.0

    anchor = _turn(0, query_vec=far_a, fact_vecs=[close_fact])
    bridge = _turn(1, query_vec=far_b, fact_vecs=[close_fact.copy()])
    sg.turns[0] = anchor
    sg.turns[1] = bridge

    sg._wire_reference_link(bridge)

    assert 0 in bridge.references, "fact similarity should bridge turns whose embeddings don't"
    assert 1 in anchor.references, "the edge must be bidirectional"


def test_use_fact_links_on_but_no_facts_present_behaves_like_off():
    """Guard: turns with no facts (the common case when extract_facts_llm=False)
    must not crash or spuriously link just because use_fact_links=True."""
    sg = Syringe(protocol=ResearchProtocol(), embedding_model=HashingEmbeddingModel(dim=8),
                config=SyringeConfig(use_fact_links=True),
                retrieval_llm=_AlwaysVerifyLLM())
    far_a = np.array([1.0, 0.0, 0.0, 0.0])
    far_b = np.array([-1.0, 0.0, 0.0, 0.0])

    anchor = _turn(0, query_vec=far_a, fact_vecs=None)
    bridge = _turn(1, query_vec=far_b, fact_vecs=None)
    sg.turns[0] = anchor
    sg.turns[1] = bridge

    sg._wire_reference_link(bridge)  # must not raise

    assert 0 not in bridge.references
    assert 1 not in anchor.references
