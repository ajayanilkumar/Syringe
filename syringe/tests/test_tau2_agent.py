"""tau2-bench Syringe agent — offline (stub LLM, no API calls).

Tests the HARNESS CONTRACT (ENGINEERING.md): eager per-exchange ingestion,
draw once per user turn, dose cache reused for intra-turn steps, verbatim
window excluded from the dose. Skips unless tau2 is installed (it lives in
.venv-tau2; the main venv's suite skips these). Run in the tau2 venv:
    source .venv-tau2/bin/activate
    TAU2_DATA_DIR=$PWD/data/tau2-bench/data \
        python -m pytest syringe/tests/test_tau2_agent.py -q
"""
import os
from unittest.mock import patch

import pytest

tau2 = pytest.importorskip("tau2")

os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "data", "tau2-bench", "data"))

from tau2.data_model.message import (AssistantMessage, SystemMessage,  # noqa: E402
                                     ToolMessage, UserMessage)
from tau2.registry import registry  # noqa: E402

from syringe import SyringeConfig  # noqa: E402
from syringe.embeddings import HashingEmbeddingModel  # noqa: E402
from syringe.llm import StubRetrievalLLM  # noqa: E402
from syringe.eval.tau2.agent import SyringeLLMAgent, _to_openai_dict  # noqa: E402


def _agent(recent_token_budget=10_000, **cfg):
    env = registry.get_env_constructor("telecom")()
    stub = StubRetrievalLLM()
    return SyringeLLMAgent(
        tools=env.get_tools(), domain_policy=env.get_policy(),
        llm="stub-model", llm_args={},
        embedding_model=HashingEmbeddingModel(dim=64),
        config=SyringeConfig(context_budget=400, generate_summaries=False,
                             cluster_threshold=0.3, **cfg),
        summary_llm=stub, reasoning_llm=stub,
        recent_token_budget=recent_token_budget)


def _drive(agent, msgs, state=None):
    """Feed msgs through generate_next_message with the LLM call mocked.
    Returns (last outbound message list, state, per-call message lists)."""
    calls = []

    def fake_generate(model, tools, messages, call_name, **kw):
        calls.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    state = state or agent.get_init_state()
    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)
    return calls[-1], state, calls


_TOOL = ToolMessage(id="t1", role="tool", content="lookup result: line active",
                    requestor="assistant")


def test_fresh_graph_per_conversation():
    agent = _agent()
    agent.get_init_state()
    sid1 = agent.sg.session_id
    agent.get_init_state()
    assert agent.sg.session_id != sid1
    assert agent._ingested_upto == 0 and agent._exchange_spans == []


def test_eager_ingest_on_each_new_user_turn():
    """A new user message completes the previous exchange -> ingested
    IMMEDIATELY, regardless of any window budget (no overflow gating)."""
    agent = _agent(recent_token_budget=10_000)  # generous window: old design
    #                                             would never have ingested
    msgs = [
        UserMessage(role="user", content="My data is broken, id U100"),
        UserMessage(role="user", content="I also rebooted twice already"),
        UserMessage(role="user", content="And roaming was on in Canada"),
    ]
    _, _, _ = _drive(agent, msgs)
    # first two exchanges are complete (each closed by the next user msg);
    # the third is still open
    assert len(agent.sg.turns) == 2


def test_draw_once_per_user_turn_and_cached_for_tool_steps():
    """Intra-turn tool steps must NOT re-draw: memory only changes on ingest,
    so the turn's dose is cached and reused (sequence lint stays quiet)."""
    agent = _agent()
    draw_calls = []
    orig_draw = None

    state = agent.get_init_state()
    orig_draw = agent.sg.draw

    def counting_draw(query, exclude_turn_ids=None):
        draw_calls.append(query)
        return orig_draw(query, exclude_turn_ids=exclude_turn_ids)

    agent.sg.draw = counting_draw
    msgs = [
        UserMessage(role="user", content="My data is broken, id U100"),
        _TOOL,                                        # intra-turn step
        _TOOL.model_copy(update={"id": "t2"}),        # intra-turn step
        UserMessage(role="user", content="ok what next?"),
        _TOOL.model_copy(update={"id": "t3"}),        # intra-turn step
    ]
    _drive(agent, msgs, state=state)
    # user turn 1: graph empty -> _draw_for_turn short-circuits (no call);
    # user turn 2: exactly ONE draw. Tool steps add zero draws.
    assert len(draw_calls) == 1


def test_window_exclusion_passed_to_draw():
    """Turns the frozen verbatim window shows must be excluded from the dose."""
    agent = _agent(recent_token_budget=10_000)  # everything stays in window
    captured = {}
    state = agent.get_init_state()
    orig_draw = agent.sg.draw

    def spy_draw(query, exclude_turn_ids=None):
        captured["exclude"] = exclude_turn_ids
        return orig_draw(query, exclude_turn_ids=exclude_turn_ids)

    agent.sg.draw = spy_draw
    msgs = [
        UserMessage(role="user", content="My data is broken, id U100"),
        UserMessage(role="user", content="I also rebooted twice already"),
    ]
    _drive(agent, msgs, state=state)
    # exchange 1 was ingested (turn 0) AND is still inside the generous
    # window -> it must be excluded from the dose
    assert captured["exclude"] == {0}


def test_small_window_does_not_exclude_evicted_turns():
    """With a tiny window, older ingested exchanges fall OUT of the verbatim
    window -> they must NOT be excluded (the dose is their only way in)."""
    agent = _agent(recent_token_budget=1)  # window = live tail only
    captured = {}
    state = agent.get_init_state()
    orig_draw = agent.sg.draw

    def spy_draw(query, exclude_turn_ids=None):
        captured["exclude"] = exclude_turn_ids
        return orig_draw(query, exclude_turn_ids=exclude_turn_ids)

    agent.sg.draw = spy_draw
    msgs = [
        UserMessage(role="user", content="My data is broken, id U100 " + "x" * 200),
        UserMessage(role="user", content="I also rebooted twice already " + "y" * 200),
        UserMessage(role="user", content="And roaming was on in Canada"),
    ]
    _drive(agent, msgs, state=state)
    # window starts at the last user msg; both prior exchanges are evicted
    # from the window -> nothing excluded (None), dose carries them
    assert captured["exclude"] is None


def test_dose_lands_in_system_prompt_and_window_stays_threaded():
    agent = _agent(recent_token_budget=1)
    msgs = [
        UserMessage(role="user", content="My mobile data does not work, id U100 " + "x" * 200),
        UserMessage(role="user", content="what should I check next?"),
    ]
    sent, _, _ = _drive(agent, msgs)
    assert isinstance(sent[0], SystemMessage)
    assert "# Earlier conversation (compressed memory)" in sent[0].content
    assert isinstance(sent[1], UserMessage)  # window head is a user msg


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


def test_agent_greeting_never_becomes_a_memory_turn():
    """tau2 conversations OPEN with the agent's greeting. That pure-assistant
    block must not be ingested: it created a junk turn 0 that then dominated
    every dose (the only turn outside the window's exclusion set) — observed
    live as 'dose = greeting on every draw'."""
    agent = _agent(recent_token_budget=10_000)
    state = agent.get_init_state()
    msgs = [
        # the agent's own greeting arrives in-stream before any user content
        AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
        UserMessage(role="user", content="My mobile data is broken, id U100"),
        UserMessage(role="user", content="the number is 555-123-2002"),
        UserMessage(role="user", content="ok what should I check next?"),
    ]
    _drive(agent, msgs, state=state)
    # exchanges 1 and 2 (real user turns) ingested; the greeting is NOT a turn
    queries = [t.user_query for t in agent.sg.turns.values()]
    assert len(agent.sg.turns) == 2
    assert not any("How can I help" in q for q in queries), queries
