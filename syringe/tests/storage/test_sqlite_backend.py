"""SQLite backend: the shared GraphStore contract, plus saving and restoring a
whole Syringe session across processes."""
from __future__ import annotations

import sqlite3
import stat
import subprocess
import sys

import numpy as np
import pytest

from syringe import DataAnalyticsProtocol, ResearchProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel
from syringe.storage import SessionConflictError, SQLiteGraphStore

from .conftest import aiotest
from .graph_store_contract import ALL_CHECKS

SID = "ses_test"
QUERY = "compare revenue by month with churn"


def _kwargs(**overrides):
    return {
        "protocol": DataAnalyticsProtocol(),
        "embedding_model": HashingEmbeddingModel(dim=64),
        "config": SyringeConfig(context_budget=8000, generate_summaries=False),
        **overrides,
    }


def _exchange(question, answer, **metadata):
    return [
        {"role": "user", "content": question, **metadata},
        {"role": "assistant", "content": "Checking the ledger.",
         "tool_calls": [{"id": "c1", "function": {"name": "sql", "arguments": '{"q": 1}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "sql", "content": answer},
        {"role": "assistant", "content": answer},
    ]


@pytest.fixture
def store(tmp_path):
    s = SQLiteGraphStore(tmp_path / "sessions.db")
    yield s
    aiotest(s.close)()


@pytest.fixture
def graph():
    sg = Syringe(session_id=SID, **_kwargs())
    sg.inject_messages([{"role": "system", "content": "Be brief."},
                        *_exchange("Revenue by month?", "Jan 10, Feb 12",
                                   event_date="7 May 2023")])
    sg.inject_messages(_exchange("And churn by month?", "Jan 3%, Feb 2%"))
    first = sg.turns[0]
    first.facts = ["Jan revenue was 10"]
    first.fact_embeddings = [sg.embedding_model.embed(first.facts[0])]
    return sg


def _plain(value):
    """Nested dataclasses/arrays as comparable plain values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "__dataclass_fields__"):
        return {k: _plain(v) for k, v in vars(value).items()}
    return value


def _state(sg):
    return {name: _plain(getattr(sg, name)) for name in (
        "session_id", "turns", "artifacts", "clusters", "edges",
        "system_messages", "_observe_buffer", "_turn_counter")}


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda f: f.__name__)
def test_sqlite_graph_store_contract(check, store):
    aiotest(check)(store)


def test_reloaded_session_keeps_every_field_and_the_same_draw(graph, store):
    graph.save(store)
    loaded = Syringe.load(store, SID, **_kwargs())
    assert _state(loaded) == _state(graph)
    assert loaded.turns[0].messages and loaded.turns[0].fact_embeddings
    assert list(loaded.clusters) == list(graph.clusters)
    assert loaded.draw(QUERY).to_string() == graph.draw(QUERY).to_string()
    assert loaded.draw_roles(QUERY) == graph.draw_roles(QUERY)


def test_loaded_session_can_continue(graph, store):
    graph.save(store)
    loaded = Syringe.load(store, SID, **_kwargs())
    turn = loaded.inject_messages(_exchange("Profit?", "Jan 4, Feb 5"))
    loaded.save(store)
    again = Syringe.load(store, SID, **_kwargs())
    assert turn.turn_id == 2 and sorted(again.turns) == [0, 1, 2]
    assert again.turns[1].next_turn_id == 2
    assert _state(again) == _state(loaded)


def test_half_streamed_exchange_survives(store):
    sg = Syringe(session_id=SID, **_kwargs())
    sg.observe({"role": "user", "content": "Revenue?"})
    sg.save(store)
    loaded = Syringe.load(store, SID, **_kwargs())
    assert loaded.flush().user_query == "Revenue?"


def test_works_in_a_new_process(graph, store):
    graph.save(store)
    code = f"""
from syringe import DataAnalyticsProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel
from syringe.storage import SQLiteGraphStore
sg = Syringe.load(SQLiteGraphStore({str(store.path)!r}), {SID!r},
                  protocol=DataAnalyticsProtocol(),
                  embedding_model=HashingEmbeddingModel(dim=64),
                  config=SyringeConfig(context_budget=8000, generate_summaries=False))
print(sg.draw({QUERY!r}).to_string(), end="")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout == graph.draw(QUERY).to_string()


def test_second_writer_is_refused(graph, store):
    graph.save(store)
    other = SQLiteGraphStore(store.path)
    a, b = Syringe.load(store, SID, **_kwargs()), Syringe.load(other, SID, **_kwargs())
    a.inject_messages(_exchange("From A", "a"))
    b.inject_messages(_exchange("From B", "b"))
    a.save(store)
    with pytest.raises(SessionConflictError):
        b.save(other)
    assert Syringe.load(store, SID, **_kwargs()).turns[2].user_query == "From A"


def test_new_session_cannot_overwrite_an_existing_id(graph, store):
    graph.save(store)
    with pytest.raises(SessionConflictError):
        Syringe(session_id=SID, **_kwargs()).save(store)
    assert len(Syringe.load(store, SID, **_kwargs()).turns) == 2


def test_failed_save_changes_nothing_and_can_be_retried(graph, store):
    graph.save(store)
    before = _state(Syringe.load(store, SID, **_kwargs()))
    graph.inject_messages(_exchange("Profit?", "Jan 4"))
    # Edges are written after turns, so this fails halfway through the save.
    store._conn.execute("CREATE TRIGGER boom BEFORE INSERT ON edges "
                        "BEGIN SELECT RAISE(ABORT, 'disk died'); END")
    with pytest.raises(sqlite3.Error):
        graph.save(store)
    assert _state(Syringe.load(store, SID, **_kwargs())) == before
    store._conn.execute("DROP TRIGGER boom")
    graph.save(store)
    assert len(Syringe.load(store, SID, **_kwargs()).turns) == 3


def test_save_writes_only_changed_rows(graph, store):
    graph.save(store)
    before = store._conn.total_changes
    graph.save(store)
    assert store._conn.total_changes - before == 2  # only the session row: revision, header


def test_removed_items_are_removed_from_disk(graph, store):
    graph.save(store)
    graph.edges = graph.edges[:1]
    graph.save(store)
    assert len(Syringe.load(store, SID, **_kwargs()).edges) == 1


def test_content_that_is_not_json_falls_back(graph, store):
    artifact = next(iter(graph.artifacts.values()))
    artifact.raw_content = object()
    graph.turns[0].messages[0].metadata["raw"] = object()
    graph.turns[0].tool_calls[0].parameters = {"n": np.int64(3)}
    with pytest.warns(UserWarning, match="can't be saved"):
        graph.save(store)
    loaded = Syringe.load(store, SID, **_kwargs())
    assert loaded.artifacts[artifact.artifact_id].raw_content == artifact.compact_repr
    assert loaded.turns[0].tool_calls[0].parameters == {"n": 3}


def test_missing_session(store):
    with pytest.raises(LookupError, match="nope"):
        Syringe.load(store, "nope", **_kwargs())


@pytest.mark.parametrize("override, message", [
    ({"embedding_model": HashingEmbeddingModel(dim=32)}, "embedding model"),
    ({"protocol": ResearchProtocol()}, "protocol"),
])
def test_mismatched_setup_is_refused(graph, store, override, message):
    graph.save(store)
    with pytest.raises(ValueError, match=message):
        Syringe.load(store, SID, **_kwargs(**override))


def test_path_from_env_and_private_file(tmp_path, monkeypatch):
    path = tmp_path / "new" / "mine.db"
    monkeypatch.setenv("SYRINGE_SESSIONS_DB", str(path))
    store = SQLiteGraphStore()
    assert store.path == path
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_newer_database_format_is_refused(store):
    store._conn.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="newer"):
        SQLiteGraphStore(store.path)
