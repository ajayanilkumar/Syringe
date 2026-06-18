"""Tests for the AppWorld integration that don't require network/LLM.

The sandbox itself (appworld package) is optional; tests that need it are
skipped when it isn't installed.
"""
import pytest

from syringe.core.types import ArtifactType
from syringe.eval.appworld.protocol import AppWorldProtocol
from syringe.eval.appworld.agent import (
    AgentAction,
    FullHistoryContext,
    SyringeContext,
    extract_code,
    next_code,
    _clean_code,
)
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM

import os

import requests

# The AppWorld sandbox runs as a separate server (pydantic-v1 venv). These tests
# hit it over REST only when it's reachable; otherwise they skip.
_SERVER = os.getenv("APPWORLD_SERVER_URL", "http://localhost:8123")


def _server_up() -> bool:
    try:
        requests.get(_SERVER + "/", timeout=2)
        return True
    except Exception:
        return False


def test_extract_code_fenced():
    assert extract_code("blah\n```python\nprint(1)\n```\nmore") == "print(1)"


def test_extract_code_fallback():
    assert "apis.spotify" in extract_code("apis.spotify.login()")


def test_agent_action_schema_requires_code():
    a = AgentAction(plan="do x", code="print(1)")
    assert a.code == "print(1)"


def test_clean_code_strips_stray_fences():
    assert _clean_code("```python\nprint(1)\n```") == "print(1)"
    assert _clean_code("print(2)") == "print(2)"


class _StructLLM:
    """LLM returning a structured AgentAction (simulates Gemini response_schema)."""
    def __init__(self, code): self._code = code
    def generate(self, prompt, max_tokens=512): return "garbage no code here"
    def generate_structured(self, prompt, schema, max_tokens=1024):
        return schema(plan="p", code=self._code)


def test_next_code_prefers_structured_output():
    # even when generate() would return un-parseable prose, structured wins
    assert next_code(_StructLLM("apis.spotify.login()"), "task") == "apis.spotify.login()"


class _TextLLM:
    """LLM with no usable structured output -> falls back to text+regex."""
    def generate(self, prompt, max_tokens=512): return "```python\nprint(9)\n```"
    def generate_structured(self, prompt, schema, max_tokens=1024):
        raise RuntimeError("no structured support")


def test_next_code_falls_back_to_text():
    assert next_code(_TextLLM(), "task") == "print(9)"


def test_protocol_parses_json_output():
    p = AppWorldProtocol()
    out = '[{"id": 1, "title": "Song A"}, {"id": 2, "title": "Song B"}]'
    art = p.extract_artifact("repl", {"code": "print(apis.spotify.show_playlists())"},
                             out, turn_id=0)
    assert art.artifact_type == ArtifactType.JSON_DATA
    assert art.row_count == 2
    assert "title" in art.schema["keys"]
    assert "spotify.show_playlists" in art.schema["apis"]


def test_protocol_entities_pick_up_apis():
    p = AppWorldProtocol()
    ents = p.extract_entities("result = apis.venmo.show_transactions(access_token=tok)")
    assert "venmo" in ents
    assert "show_transactions" in ents


def test_full_history_context_records_and_truncates():
    cm = FullHistoryContext(max_chars=100)
    cm.reset("task")
    assert cm.context() == ""
    cm.record("print(1)", "1")
    ctx = cm.context()
    assert "print(1)" in ctx and "Output" in ctx
    cm.record("x" * 200, "y" * 200)
    assert len(cm.context()) <= 110  # truncated to ~max_chars


def test_syringe_context_builds_dose():
    cm = SyringeContext(HashingEmbeddingModel(dim=256))
    cm.reset("How many playlists do I have?")
    cm.record("print(apis.spotify.show_playlists())",
              '[{"id":1,"name":"Chill"}]')
    ctx = cm.context()
    assert isinstance(ctx, str)
    # the artifact tier should retain the playlist output
    assert len(cm.sg.artifacts) == 1


@pytest.mark.skipif(not _server_up(), reason="AppWorld server not running")
def test_appworld_rest_sandbox_smoke():
    from syringe.eval.appworld.client import RemoteAppWorld, remote_task_ids
    tid = remote_task_ids(split="train")[0]
    with RemoteAppWorld(tid, base_url=_SERVER, experiment_name="syringe_pytest") as world:
        assert "4" in world.execute("print(2 + 2)")
        assert world.task_completed() in (True, False)
        assert world.task.instruction  # non-empty instruction loaded
