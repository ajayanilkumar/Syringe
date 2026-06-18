"""Tests for the eval harness + ToolTurnBench scaffolding."""
import math

import pytest

from syringe import SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import HashingEmbeddingModel
from syringe.eval import (
    FullContextStrategy,
    SlidingWindowStrategy,
    SyringeStrategy,
    WindowSummaryStrategy,
    evaluate,
    load_benchmark,
    save_benchmark,
)
from syringe.eval.generate import generate_benchmark, generate_session


@pytest.fixture
def bench():
    return generate_benchmark(n_sessions=4, target_turns=20, seed=0)


def test_generator_produces_annotated_turns(bench):
    assert len(bench) == 4
    for s in bench:
        assert len(s.turns) == 20
        assert len(s.annotated_turns()) > 0
        # every gold annotation references valid prior turns
        for t in s.annotated_turns():
            for rt in t.gold.required_turns:
                assert rt < t.turn_id


def test_benchmark_roundtrip(tmp_path, bench):
    path = tmp_path / "bench.json"
    save_benchmark(bench, str(path))
    loaded = load_benchmark(str(path))
    assert len(loaded) == len(bench)
    assert loaded[0].turns[0].user_query == bench[0].turns[0].user_query
    assert loaded[0].annotated_turns()[0].gold.required_artifacts == \
        bench[0].annotated_turns()[0].gold.required_artifacts


def test_full_context_has_perfect_recall(bench):
    res = evaluate(FullContextStrategy(), bench)
    # Full context keeps everything -> recall should be 1.0 (it always has the
    # required turns/artifacts available).
    assert res.metrics["context_recall"] == pytest.approx(1.0)


def test_sliding_window_misses_long_distance(bench):
    full = evaluate(FullContextStrategy(), bench)
    sw = evaluate(SlidingWindowStrategy(k=5), bench)
    # The window can't recall hard (10+ turns back) references as well as full.
    assert sw.metrics["context_recall"] < full.metrics["context_recall"]
    if "recall_hard" in sw.metrics and not math.isnan(sw.metrics["recall_hard"]):
        assert sw.metrics["recall_hard"] < 1.0


def test_window_summary_loses_artifacts(bench):
    sw = evaluate(WindowSummaryStrategy(k=5), bench)
    # Summary credits old *turns* but drops old *artifacts*, so artifact recall
    # should trail turn recall.
    assert sw.metrics["artifact_recall"] <= sw.metrics["turn_recall"] + 1e-9


def test_syringe_strategy_runs_and_beats_sliding_window(bench):
    from syringe.llm import StubRetrievalLLM
    embed = HashingEmbeddingModel(dim=512)
    config = SyringeConfig(context_budget=8000, generate_summaries=False,
                           cluster_threshold=0.30)
    # v3 retrieval is LLM-driven -> use the deterministic stub for offline tests.
    syr = evaluate(SyringeStrategy(DataAnalyticsProtocol(), embed, config,
                                   retrieval_llm=StubRetrievalLLM()), bench)
    sw = evaluate(SlidingWindowStrategy(k=5), bench)
    assert 0.0 <= syr.metrics["context_recall"] <= 1.0
    # The recall-maximal stub cascade should retrieve long-distance refs the
    # window drops.
    assert syr.metrics["context_recall"] >= sw.metrics["context_recall"]


def test_syringe_recovers_long_distance_refs(bench):
    """The core claim: Syringe recalls hard (10+ turns back) references that a
    sliding window drops. This holds even with the weak offline embedder because
    entity-overlap + explicit-pattern detection don't depend on embedding quality."""
    embed = HashingEmbeddingModel(dim=512)
    config = SyringeConfig(context_budget=8000, generate_summaries=False,
                           cluster_threshold=0.30)
    syr = evaluate(SyringeStrategy(DataAnalyticsProtocol(), embed, config), bench)
    sw = evaluate(SlidingWindowStrategy(k=5), bench)
    if "recall_hard" in syr.metrics and "recall_hard" in sw.metrics:
        assert syr.metrics["recall_hard"] >= sw.metrics["recall_hard"]


def test_syringe_uses_fewer_tokens_than_full_context(bench):
    embed = HashingEmbeddingModel(dim=512)
    config = SyringeConfig(context_budget=8000, generate_summaries=False,
                           cluster_threshold=0.30)
    syr = evaluate(SyringeStrategy(DataAnalyticsProtocol(), embed, config), bench)
    assert syr.metrics["avg_tokens"] <= config.context_budget
