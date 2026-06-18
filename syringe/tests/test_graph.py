"""Integration tests: the worked 12-turn data analytics session (spec Section 9)."""
import pandas as pd
import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM


@pytest.fixture
def session():
    # v3 retrieval is LLM-driven; use the deterministic stub so the cascade logic
    # (route -> select -> fragment) is exercised offline without a real model.
    sg = Syringe(
        protocol=DataAnalyticsProtocol(),
        embedding_model=HashingEmbeddingModel(dim=512),
        config=SyringeConfig(context_budget=8000, generate_summaries=False,
                             cluster_threshold=0.35),
        retrieval_llm=StubRetrievalLLM(),
    )

    sales = pd.DataFrame({
        "region": ["West", "East", "North", "South", "Central"] * 100,
        "product": ["A"] * 500,
        "revenue": list(range(500)),
        "quantity": list(range(500)),
        "date": ["2024-07-01"] * 500,
    })
    # A true column-subset of `sales` -> derivation (lineage) should be detected.
    top5 = pd.DataFrame({
        "region": ["West", "East", "North", "South", "Central"],
        "revenue": [2100000, 1890000, 1500000, 1200000, 900000],
    })
    churn = pd.DataFrame({
        "customer": list(range(800)),
        "churn": [0, 1] * 400,
        "tenure": list(range(800)),
    })

    # Turn 0: load Q3 sales. (Queries are worded to share sales/revenue/region
    # vocabulary so the offline hashing embedder clusters turns 0 & 1 together.)
    sg.inject(
        user_query="Load the Q3 sales revenue by region data from the warehouse",
        tool_calls=[ToolCallRecord("sql_executor", {"query": "SELECT * FROM sales WHERE quarter='Q3'"}, "")],
        agent_response="Loaded 500 records across 12 regions.",
        tool_outputs=[sales],
    )
    # Turn 1: top 5 regions by revenue
    sg.inject(
        user_query="Show me the top 5 sales regions by revenue",
        tool_calls=[ToolCallRecord("pandas_transform", {"operation": "groupby", "columns": ["region"]}, "")],
        agent_response="Top 5 regions: West $2.1M, East $1.9M...",
        tool_outputs=[top5],
    )
    # Turn 2: load churn
    sg.inject(
        user_query="Now load the customer churn dataset",
        tool_calls=[ToolCallRecord("sql_executor", {"query": "SELECT * FROM customer_churn"}, "")],
        agent_response="Loaded 800 customer records.",
        tool_outputs=[churn],
    )
    return sg


def test_turns_and_artifacts_stored(session):
    assert len(session.turns) == 3
    assert len(session.artifacts) == 3


def test_clustering_separates_sales_and_churn(session):
    sales_cluster = session.turns[0].cluster_id
    top5_cluster = session.turns[1].cluster_id
    churn_cluster = session.turns[2].cluster_id
    assert sales_cluster == top5_cluster      # same topic
    assert churn_cluster != sales_cluster     # different topic


def test_critical_turn9_draws_revenue_artifacts(session):
    """The elliptical-reference turn must surface the earlier revenue data."""
    dose = session.draw("Compare the churn rates with the regional revenue from earlier")
    text = dose.to_string().lower()
    # The top-5 revenue DataFrame (Turn 1) should be retrievable.
    top5_id = session.turns[1].artifact_ids[0]
    assert top5_id in dose.referenced_artifact_ids
    assert "revenue" in text


def test_turn10_exposes_original_sql(session):
    """Re-run/modify query must expose the exact SQL from the load turn."""
    dose = session.draw("Actually, re-run the revenue query but filter for Q4 instead")
    text = dose.to_string()
    assert "SELECT * FROM sales" in text


def test_budget_never_exceeded(session):
    dose = session.draw("Compare the churn rates with the regional revenue from earlier")
    assert dose.total_tokens <= session.config.context_budget


def test_lineage_tracking(session):
    # top5 (Turn 1) is a subset-column DataFrame derived from sales (Turn 0)
    top5_id = session.turns[1].artifact_ids[0]
    lineage = session.get_lineage(top5_id)
    sales_id = session.turns[0].artifact_ids[0]
    assert sales_id in lineage


def test_serialization_roundtrip(session):
    state = session.serialize()
    restored = Syringe.deserialize(
        state,
        protocol=DataAnalyticsProtocol(),
        embedding_model=HashingEmbeddingModel(dim=512),
        config=SyringeConfig(generate_summaries=False),
    )
    assert len(restored.turns) == len(session.turns)
    assert len(restored.artifacts) == len(session.artifacts)
    assert len(restored.clusters) == len(session.clusters)
    assert restored.turns[1].cluster_id == session.turns[1].cluster_id
