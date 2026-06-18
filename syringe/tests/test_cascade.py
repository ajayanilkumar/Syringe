"""Tests for the v3 smart-retrieval cascade (spec §6.3-NEW).

Uses StubRetrievalLLM so cascade logic is exercised deterministically offline.
"""
import pandas as pd
import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.schemas import Memory, RecencyDecision
from syringe.llm.base import parse_json_into
from syringe.operations.retrieval.shortlist import shortlist


# --- schema / parsing ---

def test_parse_json_into_schema():
    d = parse_json_into('{"needs_memory": true, "sufficient_in_recent": false, '
                        '"recent_turn_ids": [1], "reasoning": "x"}', RecencyDecision)
    assert d.needs_memory and d.recent_turn_ids == [1]


def test_parse_json_graceful_on_garbage():
    d = parse_json_into("not json", RecencyDecision)
    assert d.needs_memory is False  # safe default -> no memory


# --- shortlist ---

def test_shortlist_returns_all_when_few():
    assert shortlist(["a", "b", "c"], cap=8) == ["a", "b", "c"]


def test_shortlist_caps_when_many_no_embeddings():
    out = shortlist(list(range(20)), cap=5)
    assert len(out) == 5 and out == [15, 16, 17, 18, 19]  # most recent


# --- cascade behaviour ---

@pytest.fixture
def sg():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                retrieval_llm=StubRetrievalLLM())
    df = pd.DataFrame({"region": ["W", "E"], "revenue": [10, 20]})
    s.inject("Load sales revenue by region",
             [ToolCallRecord("sql_executor", {"query": "SELECT * FROM sales"}, "")],
             "loaded", [df])
    s.inject("Show revenue grouped by region",
             [ToolCallRecord("pandas_transform", {"operation": "groupby"}, "")],
             "done", [df])
    return s


def test_back_reference_query_injects_memory(sg):
    dose = sg.draw("compare that revenue from earlier")
    assert dose.metadata["used_memory"] is True
    assert dose.referenced_turn_ids  # selected some turns
    assert "cascade_trace" in dose.metadata


def test_self_contained_query_injects_nothing():
    # stub with needs_memory_default=False + no back-ref cue -> empty
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False),
                retrieval_llm=StubRetrievalLLM(needs_memory_default=False))
    df = pd.DataFrame({"a": [1]})
    s.inject("load data", [ToolCallRecord("sql_executor", {"query": "SELECT 1"}, "")],
             "ok", [df])
    dose = s.draw("what is the capital of France")
    assert dose.metadata["used_memory"] is False
    assert dose.to_string() == ""          # ZERO injected memory
    assert dose.is_empty if hasattr(dose, "is_empty") else True


def test_first_turn_draw_is_empty():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(), retrieval_llm=StubRetrievalLLM())
    dose = s.draw("anything")
    assert dose.to_string() == ""


def test_memory_carries_reasoning(sg):
    dose = sg.draw("compare that revenue from earlier")
    mem: Memory = dose.metadata["memory"]
    assert mem.used_memory
    assert all(isinstance(it.reasoning, str) for it in mem.items)


# --- fragmenter / protocol.fragment ---

def test_dataframe_fragment_columns():
    p = DataAnalyticsProtocol()
    from syringe.core.types import ArtifactNode, ArtifactType
    df = pd.DataFrame({"region": ["W", "E"], "revenue": [1, 2], "churn": [0, 1]})
    art = ArtifactNode("a1", 0, "sql_executor", {}, ArtifactType.DATAFRAME, df,
                       schema={"columns": list(df.columns)})
    out = p.fragment(art, form="slice", fragment_spec="columns region,churn")
    assert "region" in out and "churn" in out and "revenue" not in out.split("\n")[1]


def test_dataframe_fragment_rows():
    p = DataAnalyticsProtocol()
    from syringe.core.types import ArtifactNode, ArtifactType
    df = pd.DataFrame({"x": list(range(20))})
    art = ArtifactNode("a1", 0, "sql_executor", {}, ArtifactType.DATAFRAME, df,
                       schema={"columns": ["x"]})
    out = p.fragment(art, form="slice", fragment_spec="rows 0-2")
    assert "3 rows" in out
