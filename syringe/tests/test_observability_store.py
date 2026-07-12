"""Tests for the durable SQLite observability store."""
import os
import tempfile

import pytest

from syringe.observability.store import SQLiteObservabilityStore, default_db_path


@pytest.fixture
def store():
    db = tempfile.mktemp(suffix=".db")
    s = SQLiteObservabilityStore(db)
    yield s
    s.close()
    if os.path.exists(db):
        os.unlink(db)


def test_session_roundtrip(store):
    store.upsert_session("ses_1", label="run A", metadata={"provider": "gguf"})
    sess = store.get_session("ses_1")
    assert sess["label"] == "run A"
    assert "gguf" in sess["metadata"]
    assert len(store.list_sessions()) == 1


def test_turn_recording_increments_count(store):
    store.upsert_session("ses_1")
    store.record_turn("ses_1", {"turn_id": 0, "user_query": "hi", "cluster_id": "c0",
                                "entities": ["Alice"], "tool_calls": [], "token_count": 3})
    store.record_turn("ses_1", {"turn_id": 1, "user_query": "bye", "cluster_id": "c0",
                                "tool_calls": [], "token_count": 2})
    turns = store.get_turns("ses_1")
    assert [t["turn_id"] for t in turns] == [0, 1]
    assert store.get_session("ses_1")["n_turns"] == 2


def test_draw_recording_orders_by_seq(store):
    store.upsert_session("ses_1")
    for i in range(3):
        store.record_draw("ses_1", {"at_turn_count": i, "query": f"q{i}",
                                    "routed_clusters": ["c0"], "scored_turns": [],
                                    "referenced_turn_ids": [i], "dose_text": f"d{i}",
                                    "used_memory": True})
    draws = store.get_draws("ses_1")
    assert [d["seq"] for d in draws] == [0, 1, 2]
    assert [d["query"] for d in draws] == ["q0", "q1", "q2"]
    assert store.get_session("ses_1")["n_draws"] == 3


def test_snapshot_at_returns_latest_leq(store):
    store.upsert_session("ses_1")
    store.record_snapshot("ses_1", 1, [{"cluster_id": "c0"}], n_turns=1, n_edges=0)
    store.record_snapshot("ses_1", 3, [{"cluster_id": "c0"}, {"cluster_id": "c1"}],
                          n_turns=3, n_edges=2)
    # scrubbing to turn 2 gets the snapshot at turn 1 (latest <= 2)
    snap = store.get_snapshot_at("ses_1", 2)
    assert snap["turn_count"] == 1 and snap["n_clusters"] == 1
    # turn 3+ gets the 2-cluster snapshot
    assert store.get_snapshot_at("ses_1", 5)["n_clusters"] == 2


def test_span_recording(store):
    store.upsert_session("ses_1")
    store.record_span({"session_id": "ses_1", "op_id": "op_1", "span_id": "s1",
                       "name": "draw", "status": "ok", "duration_ms": 12.0,
                       "fields": {"query": "x"}})
    spans = store.get_spans("ses_1")
    assert len(spans) == 1 and spans[0]["name"] == "draw"


def test_persistence_across_reopen():
    db = tempfile.mktemp(suffix=".db")
    try:
        s1 = SQLiteObservabilityStore(db)
        s1.upsert_session("ses_persist", label="keeps")
        s1.record_turn("ses_persist", {"turn_id": 0, "user_query": "x", "tool_calls": []})
        s1.close()
        # reopen: data survives (the whole point — browse after shutdown)
        s2 = SQLiteObservabilityStore(db)
        assert s2.get_session("ses_persist")["label"] == "keeps"
        assert len(s2.get_turns("ses_persist")) == 1
        s2.close()
    finally:
        for ext in ("", "-wal", "-shm"):
            p = db + ext
            if os.path.exists(p):
                os.unlink(p)


def test_delete_session(store):
    store.upsert_session("ses_1")
    store.record_turn("ses_1", {"turn_id": 0, "user_query": "x", "tool_calls": []})
    store.delete_session("ses_1")
    assert store.get_session("ses_1") is None
    assert store.get_turns("ses_1") == []


def test_default_db_path_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SYRINGE_OBSERVABILITY_DB", str(tmp_path / "custom.db"))
    assert str(default_db_path()).endswith("custom.db")


def test_eval_runs_ledger(store):
    """AAAI results ledger: metrics + params + git identity, listable per benchmark."""
    store.record_eval_run({
        "run_id": "run_x1", "benchmark": "coral", "condition": "syringe",
        "split": "interleave-g4", "seed": 13,
        "params": {"sessions": 3, "budget": 2000},
        "models": {"reasoning": "gpt-5.4-mini"},
        "metrics": {"r@10": 0.539, "n": 64},
        "session_ids": ["ses_a", "ses_b"],
        "git_commit": "abc1234", "cost_usd": 1.5, "paper_table": "T4",
    })
    runs = store.list_eval_runs()
    assert len(runs) == 1 and runs[0]["run_id"] == "run_x1"
    assert store.list_eval_runs("coral")[0]["paper_table"] == "T4"
    assert store.list_eval_runs("appworld") == []
    import json
    assert json.loads(runs[0]["metrics"])["r@10"] == 0.539
