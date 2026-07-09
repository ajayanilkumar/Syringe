"""Integration: opt-in capture writes a SessionGraph's history to the store."""
import os
import tempfile

import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.observability.store import SQLiteObservabilityStore
from syringe.observability import recorder as rec


@pytest.fixture
def temp_store():
    db = tempfile.mktemp(suffix=".db")
    s = SQLiteObservabilityStore(db)
    rec.set_store(s)
    yield s
    s.close()
    rec.set_store(None)
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db + ext):
            os.unlink(db + ext)


def _graph(observe):
    return Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                   SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                   retrieval_llm=StubRetrievalLLM(), observe=observe,
                   observe_label="test run")


def test_off_by_default_no_recorder():
    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=False), retrieval_llm=StubRetrievalLLM())
    assert sg._recorder is None


def test_capture_records_turns_draws_snapshots(temp_store):
    sg = _graph(observe=True)
    sg.inject("Load sales revenue by region",
              [ToolCallRecord("sql", {"q": "SELECT 1"}, "ok")], "loaded")
    sg.inject("Group revenue by region", agent_response="grouped")
    sg.draw("compare that revenue from earlier")

    sess = temp_store.get_session(sg.session_id)
    assert sess["label"] == "test run"
    assert sess["n_turns"] == 2 and sess["n_draws"] == 1

    turns = temp_store.get_turns(sg.session_id)
    assert [t["turn_id"] for t in turns] == [0, 1]
    assert "revenue" in turns[0]["user_query"]
    # tool_calls persisted as JSON
    assert "sql" in (turns[0]["tool_calls"] or "")

    draws = temp_store.get_draws(sg.session_id)
    assert len(draws) == 1
    assert draws[0]["referenced_turn_ids"]  # some turns were injected

    # a snapshot after each turn, capturing cluster state
    snaps = temp_store.get_snapshots(sg.session_id)
    assert [s["turn_count"] for s in snaps] == [1, 2]
    assert snaps[-1]["n_clusters"] >= 1


def test_captures_artifacts_with_full_rows(temp_store):
    """Tier-3 artifacts must store the ACTUAL data (rows), not just a shape."""
    import json
    from syringe.eval.cosql.protocol import CoSQLProtocol
    from syringe.core.messages import Message
    sg = Syringe(protocol=CoSQLProtocol(), embedding_model=HashingEmbeddingModel(dim=64),
                 config=SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                 retrieval_llm=StubRetrievalLLM(), observe=True)
    sql = "SELECT Model, COUNT(*) FROM cars GROUP BY Model"
    rows = [("Civic", 12), ("Accord", 8)]
    sg.inject_messages([
        Message("user", "count by model"),
        Message("assistant", sql, tool_calls=[{"name": "sql_executor",
                "arguments": json.dumps({"sql": sql})}]),
        Message("tool", str(rows), name="sql_executor", metadata={"raw_output": rows}),
    ])
    arts = temp_store.get_artifacts(sg.session_id)
    assert len(arts) == 1
    a = arts[0]
    assert a["row_count"] == 2
    raw = json.loads(a["raw_content"])
    # the REAL rows are stored, not just the "(2,)"-style shape
    assert raw["rows"] == [["Civic", 12], ["Accord", 8]]
    assert a["tool_name"] == "sql_executor"


def test_env_flag_enables_capture(temp_store, monkeypatch):
    monkeypatch.setenv("SYRINGE_OBSERVE", "1")
    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=False), retrieval_llm=StubRetrievalLLM())
    assert sg._recorder is not None
    sg.inject("hello", agent_response="hi")
    assert temp_store.get_session(sg.session_id)["n_turns"] == 1


def test_capture_never_raises_on_bad_store(monkeypatch):
    # a store whose writes raise must not break the run (best-effort capture)
    class _BoomStore:
        def upsert_session(self, *a, **k): pass
        def record_turn(self, *a, **k): raise RuntimeError("db down")
        def record_snapshot(self, *a, **k): raise RuntimeError("db down")
        def record_draw(self, *a, **k): raise RuntimeError("db down")
    rec.set_store(_BoomStore())
    try:
        sg = _graph(observe=True)
        sg.inject("hello", agent_response="hi")   # must not raise
        sg.draw("anything")                        # must not raise
    finally:
        rec.set_store(None)
