"""Tests for ablation, sweep, scaling, cross-domain, and metric upgrades."""
import pytest

from syringe import SyringeConfig, DataAnalyticsProtocol
from syringe import ResearchProtocol, SoftwareEngineeringProtocol
from syringe.embeddings import HashingEmbeddingModel
from syringe.eval import (
    SlidingWindowStrategy,
    SyringeStrategy,
    build_ablation_strategies,
    evaluate,
    scaling_curve,
    sweep_budget_allocation,
)
from syringe.eval.generate import generate_benchmark
from syringe.eval.generate_domains import (
    generate_research_benchmark,
    generate_software_benchmark,
)


@pytest.fixture
def embed():
    return HashingEmbeddingModel(dim=512)


@pytest.fixture
def base_config():
    return SyringeConfig(context_budget=8000, generate_summaries=False,
                         cluster_threshold=0.30)


@pytest.fixture
def da_bench():
    return generate_benchmark(n_sessions=4, target_turns=20, seed=0)


# --- ablation ---

def test_ablation_builds_all_variants(embed, base_config, da_bench):
    strategies = build_ablation_strategies(
        DataAnalyticsProtocol, embed, base_config)
    names = {s.name for s in strategies}
    assert "full" in names
    assert "wo_tier3_artifacts" in names
    assert len(strategies) == 8


def test_wo_artifacts_has_zero_artifact_recall(embed, base_config, da_bench):
    strategies = {s.name: s for s in build_ablation_strategies(
        DataAnalyticsProtocol, embed, base_config)}
    res = evaluate(strategies["wo_tier3_artifacts"], da_bench)
    # With Tier 3 removed, no artifacts are ever surfaced.
    assert res.metrics["artifact_recall"] == 0.0


def test_wo_clustering_collapses_to_one_cluster(embed, base_config, da_bench):
    strategies = {s.name: s for s in build_ablation_strategies(
        DataAnalyticsProtocol, embed, base_config)}
    strat = strategies["wo_tier1_clustering"]
    strat.reset()
    for t in da_bench[0].turns:
        strat.observe(t)
    assert len(strat.sg.clusters) == 1


def test_full_ablation_matches_plain_syringe(embed, base_config, da_bench):
    strategies = {s.name: s for s in build_ablation_strategies(
        DataAnalyticsProtocol, embed, base_config)}
    full = evaluate(strategies["full"], da_bench)
    plain = evaluate(SyringeStrategy(DataAnalyticsProtocol(), embed, base_config), da_bench)
    assert full.metrics["context_recall"] == pytest.approx(plain.metrics["context_recall"])


# --- metric upgrade: targeted precision ---

def test_targeted_precision_at_least_combined(embed, base_config, da_bench):
    from syringe.llm import StubRetrievalLLM
    res = evaluate(SyringeStrategy(DataAnalyticsProtocol(), embed, base_config,
                                   retrieval_llm=StubRetrievalLLM()), da_bench)
    # v3: the cascade already does targeted selection (no recency-noise split),
    # so targeted precision == combined precision; never lower.
    assert res.metrics["targeted_precision"] >= res.metrics["context_precision"] - 1e-9


# --- budget sweep ---

def test_budget_sweep_runs(embed, base_config, da_bench):
    results = sweep_budget_allocation(
        DataAnalyticsProtocol, embed, base_config, da_bench)
    assert len(results) == 5
    names = {name for name, _ in results}
    assert "default_15_15_35_25" in names
    # sorted by recall desc
    recalls = [m["context_recall"] for _, m in results]
    assert recalls == sorted(recalls, reverse=True)


# --- scaling curve ---

def test_scaling_curve_returns_bins(embed, base_config, da_bench):
    curve = scaling_curve(
        lambda: SyringeStrategy(DataAnalyticsProtocol(), embed, base_config),
        da_bench)
    assert curve["bins"]
    assert len(curve["bins"]) == len(curve["recall"])
    assert all(0.0 <= r <= 1.0 for r in curve["recall"])


# --- cross-domain ---

def test_software_domain_runs(embed, base_config):
    bench = generate_software_benchmark(n_sessions=3, target_turns=18, seed=0)
    assert all(s.domain == "software_eng" for s in bench)
    res = evaluate(SyringeStrategy(SoftwareEngineeringProtocol(), embed, base_config), bench)
    sw = evaluate(SlidingWindowStrategy(k=5), bench)
    assert 0.0 <= res.metrics["context_recall"] <= 1.0
    if "recall_hard" in res.metrics and "recall_hard" in sw.metrics:
        assert res.metrics["recall_hard"] >= sw.metrics["recall_hard"]


def test_research_domain_runs(embed, base_config):
    bench = generate_research_benchmark(n_sessions=3, target_turns=18, seed=0)
    assert all(s.domain == "research" for s in bench)
    res = evaluate(SyringeStrategy(ResearchProtocol(), embed, base_config), bench)
    assert 0.0 <= res.metrics["context_recall"] <= 1.0
