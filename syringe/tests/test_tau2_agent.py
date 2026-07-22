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


# --------------------------------------------------------------------------- #
# B3 baseline agents (RecentHistoryLLMAgent, ResumLLMAgent, LangMemLLMAgent)
# --------------------------------------------------------------------------- #

from syringe.eval.tau2.agent import (  # noqa: E402
    LangMemLLMAgent, RecentHistoryLLMAgent, ResumLLMAgent, SlidingWindowLLMAgent,
    _lc_to_tau2_message, register_baseline_agents)


def _env():
    return registry.get_env_constructor("telecom")()


def test_register_baseline_agents_installs_all_nine():
    names = register_baseline_agents()
    assert set(names) == {"full_history", "sliding_window_k3", "recent_history", "resum",
                          "langmem", "amem", "llamaindex", "mem0", "zep"}
    assert set(names) <= set(registry.get_agents())


def test_recent_history_drops_old_exchanges_keeps_recent_verbatim():
    """Tiny budget forces truncation; must snap to a user-message boundary
    (never orphan a tool result / assistant reply from its user turn) and
    must always retain at least the latest exchange."""
    env = _env()
    agent = RecentHistoryLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                  llm="stub-model", llm_args={}, recent_token_budget=15)
    state = agent.get_init_state()
    msgs = [
        UserMessage(role="user", content="first user message with enough padding text " * 3),
        UserMessage(role="user", content="second user message also padded out quite a bit " * 3),
        UserMessage(role="user", content="third short one"),
    ]
    calls = []

    def fake_generate(model, tools, messages, call_name, **kw):
        calls.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)

    last_call = calls[-1]
    non_system = [m for m in last_call if not isinstance(m, SystemMessage)]
    assert isinstance(non_system[0], UserMessage)          # snapped to a user boundary
    assert non_system[-1].content == "third short one"     # latest exchange always present
    assert "first user message" not in " ".join(
        getattr(m, "content", "") or "" for m in non_system)  # oldest genuinely dropped


def test_sliding_window_keeps_last_k_user_exchanges():
    """k=2: after 4 user turns, only the last 2 exchanges' worth of history
    should survive -- an EXCHANGE-COUNT window (mirrors CoSQL's
    SlidingWindowCoSQLContext), distinct from RecentHistoryLLMAgent's
    TOKEN-BUDGET window above."""
    env = _env()
    agent = SlidingWindowLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                  llm="stub-model", llm_args={}, k=2)
    state = agent.get_init_state()
    msgs = [UserMessage(role="user", content=f"turn {i}") for i in range(4)]
    calls = []

    def fake_generate(model, tools, messages, call_name, **kw):
        calls.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)

    last_call = calls[-1]
    non_system = [m for m in last_call if not isinstance(m, SystemMessage)]
    assert isinstance(non_system[0], UserMessage)
    assert non_system[0].content == "turn 2"   # k=2 back from "turn 3" (the last message)
    assert non_system[-1].content == "turn 3"
    assert "turn 0" not in [getattr(m, "content", None) for m in non_system]
    assert "turn 1" not in [getattr(m, "content", None) for m in non_system]


def test_sliding_window_keeps_everything_when_fewer_than_k_exchanges():
    env = _env()
    agent = SlidingWindowLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                  llm="stub-model", llm_args={}, k=5)
    state = agent.get_init_state()
    msgs = [UserMessage(role="user", content=f"turn {i}") for i in range(2)]
    calls = []

    def fake_generate(model, tools, messages, call_name, **kw):
        calls.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)

    last_call = calls[-1]
    non_system = [m for m in last_call if not isinstance(m, SystemMessage)]
    assert non_system[0].content == "turn 0"   # nothing dropped -- fewer than k exchanges


def test_resum_triggers_fresh_summary_each_over_budget_turn():
    """ReSum re-summarizes the FULL history fresh at every trigger (not an
    incremental fold) -- Wu et al. 2026 Algorithm 1, same contract as every
    other benchmark's ReSum arm."""
    env = _env()
    calls = {"n": 0}

    class _StubSummarizer:
        def summarize(self, question, conversation):
            calls["n"] += 1
            return f"summary #{calls['n']}"

    agent = ResumLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                          llm="stub-model", llm_args={},
                          summary_llm=None, summary_trigger_tokens=5)
    agent._summarizer = _StubSummarizer()  # swap in the stub post-construction
    state = agent.get_init_state()

    def fake_generate(model, tools, messages, call_name, **kw):
        return AssistantMessage(role="assistant", content="ok")

    msgs = [
        UserMessage(role="user", content="first task, long enough to exceed the tiny trigger budget"),
        UserMessage(role="user", content="second message, also comfortably over budget"),
    ]
    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)

    assert calls["n"] == 2, "must re-summarize on every over-budget turn, not just the first"


def test_langmem_conversion_never_mislabels_plain_reply_as_summary():
    """Regression: an early version of _lc_to_tau2_message treated ANY
    ai-typed message with no tool_calls as langmem's summary injection,
    silently prefixing every ordinary assistant reply with
    '[Earlier conversation summary]'. Only genuinely system-typed messages
    (langmem's actual summary) should get that treatment."""
    from langchain_core.messages import AIMessage, SystemMessage as LCSystemMessage

    plain = _lc_to_tau2_message(AIMessage(content="just a normal reply"))
    assert isinstance(plain, AssistantMessage)
    assert plain.content == "just a normal reply"
    assert "[Earlier conversation summary]" not in plain.content

    summary = _lc_to_tau2_message(LCSystemMessage(content="the running summary"))
    assert isinstance(summary, AssistantMessage)
    assert "[Earlier conversation summary]" in summary.content


def test_langmem_conversion_never_returns_none():
    """Regression: the original fallthrough had no terminal return for a
    plain ai-typed message with no tool_calls -- silently returned None,
    which would crash downstream when treated as a message object."""
    from langchain_core.messages import AIMessage

    r = _lc_to_tau2_message(AIMessage(content="reply with no tool calls"))
    assert r is not None
    assert isinstance(r, AssistantMessage)


def test_langmem_agent_runs_end_to_end_with_stubbed_summarizer():
    """Full generate_next_message loop through LangMemLLMAgent with langmem's
    summarize_messages call itself stubbed (offline: no LLM call needed to
    verify the message-shape round-trip and history feed work)."""
    env = _env()
    agent = LangMemLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                            llm="stub-model", llm_args={})

    def fake_summarize(messages):
        # identity passthrough via the real _to_lc converter, proving the
        # dict -> LangChain -> tau2 round trip survives real conversion.
        return [agent._summarizer._to_lc(m) for m in messages]
    agent._summarizer.summarize = fake_summarize

    state = agent.get_init_state()
    calls = []

    def fake_generate(model, tools, messages, call_name, **kw):
        calls.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    msgs = [UserMessage(role="user", content="hello, my line is down")]
    with patch("syringe.eval.tau2.agent.generate", fake_generate):
        for m in msgs:
            _, state = agent.generate_next_message(m, state)

    assert calls, "generate must have been invoked"
    non_system = [m for m in calls[-1] if not isinstance(m, SystemMessage)]
    assert any(isinstance(m, UserMessage) and "line is down" in (m.content or "")
              for m in non_system)


def test_baseline_agents_start_an_observability_session():
    """Every baseline agent (full_history/sliding_window_k3/recent_history/
    resum/langmem/amem/llamaindex/mem0/zep) gets a real observability
    session via get_init_state -> start_baseline_session -- these have no
    Syringe graph, so without this hook their agent_exchange spans would
    silently no-op (no active tracer). AMemLLMAgent/LlamaIndexLLMAgent/
    Mem0LLMAgent/ZepLLMAgent's get_init_state also construct a real memory
    object (embedding model, Qdrant client, embedded Kuzu graph), so this
    test implicitly covers that construction path too (patched out below via
    a stub to avoid a real network/model dependency)."""
    import os
    import tempfile
    from unittest.mock import patch as _patch
    from syringe.observability import current_tracer, set_tracer
    from syringe.observability.recorder import set_store
    from syringe.observability.store import SQLiteObservabilityStore
    from syringe.eval.tau2.agent import (ObservedFullHistoryLLMAgent,
                                          SlidingWindowLLMAgent,
                                          RecentHistoryLLMAgent, ResumLLMAgent,
                                          LangMemLLMAgent, AMemLLMAgent,
                                          LlamaIndexLLMAgent, Mem0LLMAgent,
                                          ZepLLMAgent)

    os.environ["SYRINGE_OBSERVE"] = "1"
    set_tracer(None)
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteObservabilityStore(os.path.join(tmpdir, "obs.db"))
            set_store(store)
            env = registry.get_env_constructor("telecom")()

            agents = [
                ObservedFullHistoryLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                            llm="stub-model", llm_args={}),
                SlidingWindowLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                      llm="stub-model", llm_args={}),
                RecentHistoryLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                      llm="stub-model", llm_args={}),
                ResumLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                             llm="stub-model", llm_args={}, summary_llm=None),
                LangMemLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                               llm="stub-model", llm_args={}),
            ]
            for agent in agents:
                set_tracer(None)
                agent.get_init_state()
                assert current_tracer() is not None, f"{type(agent).__name__} started no session"

            # AMemLLMAgent constructs a real AMemMemory (loads a local embedding
            # model + agentic_memory) in get_init_state -- stub it out here so
            # this test stays cheap, matching test_convmem.py's
            # test_amem_adapter_importable_and_named precedent ("construction is
            # cheap" is a property of the TEST, not of AMemMemory itself).
            with _patch("syringe.eval.memory_baselines.AMemMemory"):
                amem_agent = AMemLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                          llm="stub-model", llm_args={})
                set_tracer(None)
                amem_agent.get_init_state()
                assert current_tracer() is not None, "AMemLLMAgent started no session"

            with _patch("syringe.eval.memory_baselines.LlamaIndexMemory"):
                li_agent = LlamaIndexLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                              llm="stub-model", llm_args={})
                set_tracer(None)
                li_agent.get_init_state()
                assert current_tracer() is not None, "LlamaIndexLLMAgent started no session"

            with _patch("syringe.eval.memory_baselines.Mem0Memory"):
                mem0_agent = Mem0LLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                          llm="stub-model", llm_args={})
                set_tracer(None)
                mem0_agent.get_init_state()
                assert current_tracer() is not None, "Mem0LLMAgent started no session"

            with _patch("syringe.eval.memory_baselines.ZepGraphitiMemory"):
                zep_agent = ZepLLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                                        llm="stub-model", llm_args={})
                set_tracer(None)
                zep_agent.get_init_state()
                assert current_tracer() is not None, "ZepLLMAgent started no session"
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)
