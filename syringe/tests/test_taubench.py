"""Tests for the tau-bench integration that don't need network/LLM.

The tau_bench package is optional; tests needing it skip when absent.
"""
import os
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


def test_syringe_context_keeps_recent_threading_verbatim():
    # Generous recency budget -> recent tool-call thread stays verbatim, NOT
    # collapsed into the system prompt (so native tool-calling still works).
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256), recent_token_budget=10000)
    cm.reset("POLICY WIKI", "I want to exchange order W123")
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c1", "function": {"name": "get_order_details", "arguments": "{}"}}]})
    cm.record_tool_result("get_order_details", "c1", {"order_id": "W123"},
                          '{"order_id":"W123","status":"delivered"}')
    msgs = cm.messages()
    assert msgs[0]["role"] == "system"
    assert "POLICY WIKI" in msgs[0]["content"]
    # The assistant tool_call and its tool result are present and threaded.
    roles = [m["role"] for m in msgs]
    assert "assistant" in roles and "tool" in roles
    asst = next(m for m in msgs if m["role"] == "assistant")
    tool = next(m for m in msgs if m["role"] == "tool")
    assert tool["tool_call_id"] == asst["tool_calls"][0]["id"]


def test_syringe_context_compresses_older_turns():
    # Zero recency budget -> older turns compressed into the Dose, artifacts
    # ingested. But the LIVE user turn must still survive (recall-first).
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256), recent_token_budget=0)
    cm.reset("WIKI", "exchange order W123")
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c1", "function": {"name": "get_order_details",
                                  "arguments": '{"order_id": "W123"}'}}]})
    cm.record_tool_result("get_order_details", "c1", {"order_id": "W123"},
                          '{"order_id":"W123","status":"delivered"}')
    cm.record_user("now also check order W999")
    msgs = cm.messages()
    assert msgs[0]["role"] == "system"
    assert len(cm.sg.artifacts) >= 1            # the tool output was ingested
    assert msgs[-1]["role"] == "user"           # live user turn survives
    assert "W999" in msgs[-1]["content"]


def test_recency_window_keeps_recent_tool_results_whole():
    """Recall-first: recent tool RESULTS (the agent's working data) are kept whole
    within a generous budget; only pathologically huge bodies are truncated."""
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256))  # default generous budget
    cm.reset("WIKI", "exchange my order")
    # a normal-sized order-details result must survive intact
    order = '{"order_id":"W1","items":[{"name":"keyboard","id":1},{"name":"mouse","id":2}]}'
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c0", "function": {"name": "get_order_details", "arguments": "{}"}}]})
    cm.record_tool_result("get_order_details", "c0", {}, order)
    cm.record_user("exchange the keyboard")
    msgs = cm.messages()
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert tool_msgs and "keyboard" in tool_msgs[0]["content"]  # result kept WHOLE
    assert "truncated" not in tool_msgs[0]["content"]


def test_recency_window_truncates_only_pathological_bodies():
    """A genuinely huge body (>> any single record) is still capped, but normal
    results are not."""
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256))
    cm.reset("WIKI", "start")
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c0", "function": {"name": "f", "arguments": "{}"}}]})
    cm.record_tool_result("f", "c0", {}, "X" * 20000)  # pathological
    cm.record_user("continue")
    tool_msgs = [m for m in cm.messages() if m["role"] == "tool"]
    assert "truncated" in tool_msgs[0]["content"]
    assert cm.messages()[-1]["content"] == "continue"  # live user survives


def test_recency_window_never_strands_the_agent():
    """Regression: the window must NEVER collapse to empty even after a long
    action sequence with a tiny budget — the agent always sees the live user
    turn to act on. (This bug zeroed tau-bench: window -> [] -> agent loops.)"""
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256), recent_token_budget=50)
    cm.reset("WIKI", "start")
    # long threaded action sequence with big tool outputs (won't fit the budget)
    for k in range(8):
        cm.record_assistant({"role": "assistant", "tool_calls": [
            {"id": f"c{k}", "function": {"name": "f", "arguments": "{}"}}]})
        cm.record_tool_result("f", f"c{k}", {}, "x" * 400)
    cm.record_user("please finish the task now")
    msgs = cm.messages()
    tail = [m for m in msgs if m["role"] != "system"]
    assert tail, "recency window collapsed to empty -> agent stranded"
    assert tail[-1]["role"] == "user" and "finish" in tail[-1]["content"]


def test_recent_window_starts_on_user_boundary():
    # Gemini requires an assistant tool_call to follow a user/tool-response turn.
    # The recency window (after system) must therefore begin on a user message,
    # never an orphan tool message or an orphan assistant tool_call.
    cm = SyringeTauContext(HashingEmbeddingModel(dim=256), recent_token_budget=1)
    cm.reset("WIKI", "hello")
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{}"}}]})
    cm.record_tool_result("f", "c1", {}, "result")
    cm.record_user("follow up")
    cm.record_assistant({"role": "assistant", "tool_calls": [
        {"id": "c2", "function": {"name": "g", "arguments": "{}"}}]})
    cm.record_tool_result("g", "c2", {}, "result2")
    msgs = cm.messages()
    non_system = [m for m in msgs if m["role"] != "system"]
    if non_system:
        assert non_system[0]["role"] == "user"
        # and no orphan tool message appears before its assistant parent
        assert non_system[0]["role"] != "tool"


@pytest.mark.skipif(not _HAS_TAU or not os.getenv("SYRINGE_LIVE_TESTS"),
                    reason="live tau env (user-sim LLM call): set SYRINGE_LIVE_TESTS=1")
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
