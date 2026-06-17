"""Tests for the tau-bench integration that don't need network/LLM.

The tau_bench package is optional; tests needing it skip when absent.
"""
import pytest

from syringe.core.types import ArtifactType
from syringe.embeddings import HashingEmbeddingModel
from syringe.eval.taubench.protocol import TauBenchProtocol
from syringe.eval.taubench.agent import (
    FullHistoryTauContext,
    SyringeTauContext,
)

_HAS_TAU = True
try:
    import tau_bench  # noqa: F401
except Exception:
    _HAS_TAU = False


def test_protocol_parses_json_record():
    p = TauBenchProtocol()
    out = '{"order_id": "W123", "status": "delivered", "items": ["kbd"]}'
    art = p.extract_artifact("get_order_details", {"order_id": "W123"}, out, turn_id=0)
    assert art.artifact_type == ArtifactType.JSON_DATA
    assert "status" in art.schema["keys"]
    assert art.schema["params"]["order_id"] == "W123"


def test_protocol_entities_capture_ids():
    p = TauBenchProtocol()
    ents = p.extract_entities('{"order_id": "W2378156", "zip": "19122"}')
    assert "order_id" in ents
    assert "w2378156" in ents


def test_full_history_context_grows():
    cm = FullHistoryTauContext()
    cm.reset("WIKI", "hi I want a refund")
    assert cm.messages()[0]["role"] == "system"
    cm.record_assistant({"role": "assistant", "content": "sure"})
    cm.record_user("order W1")
    roles = [m["role"] for m in cm.messages()]
    assert roles == ["system", "user", "assistant", "user"]


def test_syringe_context_builds_messages_and_stores_artifacts():
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256))
    cm.reset("POLICY WIKI", "I want to exchange order W123")
    # simulate a tool call + result
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c1", "function": {"name": "get_order_details", "arguments": "{}"}}]})
    cm.record_tool_result("get_order_details", "c1", {"order_id": "W123"},
                          '{"order_id":"W123","status":"delivered"}')
    msgs = cm.messages()
    assert msgs[0]["role"] == "system"
    assert "POLICY WIKI" in msgs[0]["content"]
    assert len(cm.sg.artifacts) == 1  # tool output stored as artifact


@pytest.mark.skipif(not _HAS_TAU, reason="tau_bench not installed")
def test_env_builds_and_resets():
    import os
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        pytest.skip("needs Gemini key for the user simulator")
    if os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
    from tau_bench.envs import get_env
    env = get_env("retail", user_strategy="llm", user_model="gemini-2.5-flash",
                  user_provider="gemini", task_split="test", task_index=0)
    assert len(env.tools_info) > 0
    assert len(env.wiki) > 0
