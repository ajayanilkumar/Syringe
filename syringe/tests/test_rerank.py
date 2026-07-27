"""Phase-2 precision reranker (recall-then-rerank).

Verifies the reranker trims the Dose by direct relevance WITHOUT touching the
Phase-1 recall set (recall@k / route_trace stay honest), that it's a no-op when
off, keeps recent-k exempt, honors the min_keep floor, and degrades to keep-all
on failure.
"""
import re

import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.schemas import RerankDecision, RerankedTurn


def _mkgraph(config, llm=None):
    # These tests isolate the RERANK stage. The Tier-2 precision gate
    # (turn_select_top_k) runs earlier and would cap selection to a handful of
    # turns that are all recent-exempt, leaving rerank nothing to score — it would
    # then return before recording its trace. Neutralise it so the assertions
    # measure rerank rather than the gate.
    if getattr(config, "turn_select_top_k", 0):
        config.turn_select_top_k = 0
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                config, retrieval_llm=llm or StubRetrievalLLM())
    for i in range(6):
        s.inject(f"Turn about topic {i} with distinctive term term{i}",
                 agent_response=f"response {i}")
    return s


def _turn_ids_in_dose(dose):
    return set(dose.referenced_turn_ids)


# --- off by default = unchanged ---

def test_rerank_off_is_noop():
    s = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3))
    assert s.config.rerank is False
    dose = s.draw("tell me about term2")
    # cascade trace must NOT contain a rerank entry
    assert "precision_rerank" not in dose.metadata.get("cascade_trace", {})


def test_rerank_on_keepall_stub_matches_off():
    """With the keep-all stub (every turn scored 1.0), rerank ON must inject the
    same turns as rerank OFF — the trim only removes below-threshold turns."""
    off = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3))
    on = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3,
                                rerank=True, rerank_min_score=0.3))
    d_off = off.draw("tell me about term2")
    d_on = on.draw("tell me about term2")
    assert _turn_ids_in_dose(d_off) == _turn_ids_in_dose(d_on)
    assert "precision_rerank" in d_on.metadata["cascade_trace"]


# --- selective scoring actually trims ---

class _ScoringLLM(StubRetrievalLLM):
    """Scores rerank candidates from a {turn_id: score} map; delegates every
    other cascade decision to the base stub."""
    def __init__(self, score_map):
        super().__init__()
        self._score_map = score_map

    def generate_structured(self, prompt, schema, max_tokens=1024):
        if schema.__name__ == "RerankDecision":
            ids = [int(x) for x in re.findall(r"\[turn (\d+)\]", prompt)]
            return RerankDecision(
                ranked=[RerankedTurn(turn_id=i, relevance=self._score_map.get(i, 1.0))
                        for i in ids],
                reasoning="test scoring")
        return super().generate_structured(prompt, schema, max_tokens)


def test_rerank_trims_below_threshold_but_keeps_recall_set():
    # score turn 2 high, everything else low -> only high-scorers survive the trim
    score_map = {i: (0.9 if i == 2 else 0.05) for i in range(6)}
    s = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3,
                               rerank=True, rerank_min_score=0.3,
                               always_include_recent_k=0),  # isolate rerank effect
                 llm=_ScoringLLM(score_map))
    dose = s.draw("tell me about term2")
    memory = dose.metadata["memory"]
    # recall set (Phase 1, on the trace) is the FULL selection...
    full_recall = {st.turn_id for st in memory.route_trace.scored_turns}
    rendered = _turn_ids_in_dose(dose)
    # ...and the rendered Dose is a SUBSET (trimmed)
    assert rendered <= full_recall
    assert len(rendered) < len(full_recall)  # something was actually trimmed
    assert 2 in rendered  # the high-scored turn survived


def test_recent_turns_exempt_from_trim():
    # everything scores 0 -> without exemption all would be trimmed to min_keep;
    # with recent exemption, the recent-k turns stay regardless of score.
    score_map = {i: 0.0 for i in range(6)}
    s = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3,
                               rerank=True, rerank_min_score=0.3,
                               always_include_recent_k=2,
                               rerank_exempt_recent=True),
                 llm=_ScoringLLM(score_map))
    dose = s.draw("anything")
    rendered = _turn_ids_in_dose(dose)
    # the 2 most-recent turn ids (4,5) must be present despite scoring 0
    assert {4, 5} <= rendered


def test_min_keep_floor_prevents_empty_dose():
    # all zero scores, no recent exemption -> floor keeps rerank_min_keep turns
    score_map = {i: 0.0 for i in range(6)}
    s = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3,
                               rerank=True, rerank_min_score=0.3,
                               always_include_recent_k=0,
                               rerank_exempt_recent=False,
                               rerank_min_keep=2),
                 llm=_ScoringLLM(score_map))
    dose = s.draw("tell me about term2")
    rendered = _turn_ids_in_dose(dose)
    assert len(rendered) >= 2  # floor honored, never empty


def test_rerank_failure_keeps_all():
    """If the reranker LLM raises, we keep the full recall set (recall-first)."""
    class _BoomLLM(StubRetrievalLLM):
        def generate_structured(self, prompt, schema, max_tokens=1024):
            if schema.__name__ == "RerankDecision":
                raise RuntimeError("rerank model down")
            return super().generate_structured(prompt, schema, max_tokens)

    off = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3))
    boom = _mkgraph(SyringeConfig(generate_summaries=False, cluster_threshold=0.3,
                                  rerank=True, rerank_min_score=0.3),
                    llm=_BoomLLM())
    # graceful: same turns as rerank-off (safe_call fallback -> empty scores -> keep all)
    assert _turn_ids_in_dose(off.draw("term2")) == _turn_ids_in_dose(boom.draw("term2"))
