"""Tests for the FastAPI observability server (via TestClient)."""
import os
import tempfile

import pytest

from syringe.observability.store import SQLiteObservabilityStore

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from syringe.observability.server.app import create_app  # noqa: E402


@pytest.fixture
def client():
    db = tempfile.mktemp(suffix=".db")
    # seed a session
    s = SQLiteObservabilityStore(db)
    s.upsert_session("ses_api", label="api run", metadata={"provider": "gguf"})
    s.record_turn("ses_api", {"turn_id": 0, "user_query": "hi there",
                              "cluster_id": "c0", "entities": ["Alice"],
                              "tool_calls": [{"tool_name": "sql", "parameters": {}}],
                              "messages": [{"role": "user", "content": "hi"}]})
    s.record_snapshot("ses_api", 1, [{"cluster_id": "c0", "summary": "greeting",
                                      "turn_ids": [0]}], n_turns=1, n_edges=0)
    s.record_draw("ses_api", {"at_turn_count": 1, "query": "what did i say",
                              "routed_clusters": ["c0"],
                              "scored_turns": [{"turn_id": 0, "score": 0.9}],
                              "referenced_turn_ids": [0], "dose_text": "Turn 0: hi",
                              "dose_sections": {"referenced_turns": "Turn 0: hi"},
                              "used_memory": True, "op_id": "op_1"})
    s.record_llm_call({"session_id": "ses_api", "op_id": "op_1",
                       "call_site": "router", "role": "reasoning",
                       "provider": "gguf", "model": "e4b", "kind": "structured",
                       "prompt": "route: what did i say", "schema_name": "Decision",
                       "response": '{"cluster_ids": ["c0"]}', "parse_ok": True,
                       "fallback_path": "native", "latency_ms": 12.5})
    s.close()
    app = create_app(db)
    yield TestClient(app)
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db + ext):
            os.unlink(db + ext)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_list_sessions(client):
    r = client.get("/api/sessions")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1 and data[0]["session_id"] == "ses_api"
    assert data[0]["metadata"]["provider"] == "gguf"  # JSON decoded


def test_get_turns_decodes_json(client):
    r = client.get("/api/sessions/ses_api/turns")
    t = r.json()[0]
    assert t["entities"] == ["Alice"]                 # decoded list
    assert t["tool_calls"][0]["tool_name"] == "sql"    # decoded objects
    assert t["messages"][0]["role"] == "user"


def test_get_draws_decodes_trace(client):
    d = client.get("/api/sessions/ses_api/draws").json()[0]
    assert d["routed_clusters"] == ["c0"]
    assert d["scored_turns"][0]["turn_id"] == 0
    assert d["referenced_turn_ids"] == [0]
    assert d["dose_sections"]["referenced_turns"] == "Turn 0: hi"


def test_snapshot_at_scrubbing(client):
    r = client.get("/api/sessions/ses_api/snapshot", params={"turn_count": 1})
    snap = r.json()
    assert snap["clusters"][0]["summary"] == "greeting"


def test_full_bundle(client):
    r = client.get("/api/sessions/ses_api/full")
    b = r.json()
    assert b["session"]["label"] == "api run"
    assert len(b["turns"]) == 1 and len(b["draws"]) == 1 and len(b["snapshots"]) == 1
    assert len(b["llm_calls"]) == 1


def test_llm_calls_endpoint_serves_the_prompt_chain(client):
    r = client.get("/api/sessions/ses_api/llm_calls")
    assert r.status_code == 200
    calls = r.json()
    assert len(calls) == 1
    assert calls[0]["prompt"] == "route: what did i say"
    assert calls[0]["call_site"] == "router"
    # the join key the UI uses to show a draw's prompts inline
    assert calls[0]["op_id"] == client.get("/api/sessions/ses_api/draws").json()[0]["op_id"]


def test_404_unknown_session(client):
    assert client.get("/api/sessions/nope").status_code == 404


def test_delete(client):
    assert client.delete("/api/sessions/ses_api").status_code == 200
    assert client.get("/api/sessions") .json() == []
