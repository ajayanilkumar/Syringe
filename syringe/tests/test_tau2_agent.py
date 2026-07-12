"""tau2-bench Syringe agent port — offline (stub LLM, no API calls).

Skips unless tau2 is installed (it lives in .venv-tau2; the main venv's suite
skips these). Run in the tau2 venv:
    source .venv-tau2/bin/activate
    TAU2_DATA_DIR=$PWD/data/tau2-bench/data/tau2 \
        python -m pytest syringe/tests/test_tau2_agent.py -q
"""
import os
from unittest.mock import patch

import pytest

tau2 = pytest.importorskip("tau2")

os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "data", "tau2-bench", "data", "tau2"))

from tau2.data_model.message import (AssistantMessage, SystemMessage,  # noqa: E402
                                     ToolMessage, UserMessage)
from tau2.registry import registry  # noqa: E402

from syringe import SyringeConfig  # noqa: E402
from syringe.embeddings import HashingEmbeddingModel  # noqa: E402
from syringe.llm import StubRetrievalLLM  # noqa: E402
from syringe.eval.tau2.agent import SyringeLLMAgent, _to_openai_dict  # noqa: E402


def _agent(recent_token_budget=60):
    env = registry.get_env_constructor("telecom")()
    stub = StubRetrievalLLM()
    return SyringeLLMAgent(
        tools=env.get_tools(), domain_policy=env.get_policy(),
        llm="stub-model", llm_args={},
        embedding_model=HashingEmbeddingModel(dim=64),
        config=SyringeConfig(context_budget=400, generate_summaries=False,
                             cluster_threshold=0.3),
        summary_llm=stub, reasoning_llm=stub,
        recent_token_budget=recent_token_budget)


_CONVO = [
    UserMessage(role="user", content="My phone has no data connection, user id U100"),
    AssistantMessage(role="assistant", content="Let me check your line, one moment."),
    UserMessage(role="user", content="I already rebooted it twice yesterday"),
    AssistantMessage(role="assistant", content="Thanks. Checking account status now."),
    UserMessage(role="user", content="Also my roaming was on when I was in Canada"),
]


def _drive(agent, msgs):
    """Feed msgs through generate_next_message with the LLM call mocked."""
    captured = {}

    def fake_generate(model, tools, messages, call_name, **kw):
        captured["messages"] = messages
        return AssistantMessage(role="assistant", content="ok")

    state = agent.get_init_state()
    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)
    return captured["messages"], state


def test_fresh_graph_per_conversation():
    agent = _agent()
    agent.get_init_state()
    sid1 = agent.sg.session_id
    agent.get_init_state()
    assert agent.sg.session_id != sid1
    assert agent._ingested == 0


def test_overflow_ingests_older_and_injects_dose():
    agent = _agent(recent_token_budget=60)  # tiny -> forces overflow
    sent, _ = _drive(agent, _CONVO)
    assert isinstance(sent[0], SystemMessage)
    # older messages were compressed into Syringe...
    assert len(agent.sg.turns) >= 1
    # ...and the dose rides in the system prompt
    assert "# Earlier conversation (compressed memory)" in sent[0].content
    # live tail: window head snapped to a user message
    assert isinstance(sent[1], UserMessage)


def test_no_overflow_keeps_everything_verbatim():
    agent = _agent(recent_token_budget=100_000)  # generous -> nothing overflows
    sent, _ = _drive(agent, _CONVO)
    assert len(agent.sg.turns) == 0          # memory never engaged
    assert "compressed memory" not in sent[0].content
    assert len(sent) == 1 + len(_CONVO) + 4  # sys + convo + our 4 fake replies...
    # (agent replies are appended to state; just check no message was dropped)


def test_tool_body_compression_caps_only_tools():
    agent = _agent()
    big = ToolMessage(id="t1", role="tool", content="x" * 10_000, requestor="assistant")
    out = agent._compress_tool_body(big)
    assert len(out.content) < 10_000 and "truncated" in out.content
    user = UserMessage(role="user", content="y" * 10_000)
    assert agent._compress_tool_body(user).content == user.content


def test_message_conversion_shapes():
    d = _to_openai_dict(UserMessage(role="user", content="hi"))
    assert d == {"role": "user", "content": "hi"}
    t = _to_openai_dict(ToolMessage(id="t2", role="tool", content="42",
                                    requestor="assistant"))
    assert t["role"] == "tool" and t["content"] == "42"
    # name deliberately unset: inject_messages pairs it from assistant tool_calls
    assert "name" not in t
