"""Tests for the message-list schema (SCHEMA_REDESIGN.md step 1)."""
import pytest

from syringe.core.messages import (
    Message, coerce_message, split_into_exchanges, extract_system_messages,
    exchange_user_text, exchange_final_response, exchange_tool_messages,
    exchange_tool_calls, render_exchange, ROLES)


def test_role_vocabulary_is_closed():
    for r in ROLES:
        Message(role=r)  # ok
    with pytest.raises(ValueError):
        Message(role="summary")  # inventing a role is rejected


def test_coerce_from_openai_dict():
    m = coerce_message({"role": "assistant", "content": "hi",
                        "tool_calls": [{"name": "sql"}]})
    assert m.role == "assistant" and m.content == "hi"
    assert m.tool_calls == [{"name": "sql"}]


# --- exchange segmentation: user -> next user boundary ---

def test_exchange_boundary_on_user():
    msgs = [Message("user", "q1"), Message("assistant", "a1"),
            Message("user", "q2"), Message("assistant", "a2")]
    ex = split_into_exchanges(msgs)
    assert len(ex) == 2
    assert [m.content for m in ex[0]] == ["q1", "a1"]
    assert [m.content for m in ex[1]] == ["q2", "a2"]


def test_exchange_spans_chained_tool_calls():
    """One exchange = user -> assistant(tool) -> tool -> assistant(tool) -> tool ->
    assistant(final), all before the next user message."""
    msgs = [
        Message("user", "do the thing"),
        Message("assistant", "", tool_calls=[{"name": "search"}]),
        Message("tool", "result A", name="search"),
        Message("assistant", "", tool_calls=[{"name": "fetch"}]),
        Message("tool", "result B", name="fetch"),
        Message("assistant", "done, here it is"),
        Message("user", "next question"),
    ]
    ex = split_into_exchanges(msgs)
    assert len(ex) == 2
    # the whole tool chain is ONE exchange
    assert len(ex[0]) == 6
    assert len(exchange_tool_messages(ex[0])) == 2          # two tool msgs
    assert len(exchange_tool_calls(ex[0])) == 2             # two flattened calls
    assert exchange_final_response(ex[0]) == "done, here it is"
    assert exchange_user_text(ex[0]) == "do the thing"


def test_system_messages_excluded_from_exchanges():
    msgs = [Message("system", "you are an agent"),
            Message("user", "q1"), Message("assistant", "a1")]
    ex = split_into_exchanges(msgs)
    assert all(m.role != "system" for e in ex for m in e)
    assert [m.content for m in extract_system_messages(msgs)] == ["you are an agent"]


def test_leading_nonuser_not_dropped():
    msgs = [Message("assistant", "preamble"), Message("user", "q")]
    ex = split_into_exchanges(msgs)
    # nothing dropped — preamble forms the first exchange
    assert ex[0][0].content == "preamble"


# --- ARTIFACT ACTIVATION IS SCHEMA-DRIVEN ---

def test_artifact_activation_only_when_tool_message_present():
    chat = [Message("user", "hi"), Message("assistant", "hello")]
    tool = [Message("user", "run it"),
            Message("assistant", "", tool_calls=[{"name": "sql"}]),
            Message("tool", "42 rows", name="sql")]
    # chat exchange -> NO tool messages -> artifact tier dormant (two-tier)
    assert exchange_tool_messages(chat) == []
    # tool exchange -> tool message present -> artifact tier active (three-tier)
    assert len(exchange_tool_messages(tool)) == 1
    # activation never inspects domain/content — purely the presence of role=tool


# --- rendering: no empty scaffolding, role-adaptive ---

def test_render_chat_exchange():
    ex = [Message("user", "What's your favorite color?"),
          Message("assistant", "Blue")]
    out = render_exchange(ex)
    assert "User: What's your favorite color?" in out
    assert "Assistant: Blue" in out
    assert "tool" not in out.lower()  # no empty tool scaffolding


def test_render_tool_exchange():
    ex = [Message("user", "rows?"),
          Message("assistant", "", tool_calls=[{"name": "sql_executor"}]),
          Message("tool", "42 rows", name="sql_executor"),
          Message("assistant", "There are 42.")]
    out = render_exchange(ex)
    assert "User: rows?" in out
    assert "sql_executor" in out
    assert "Assistant: There are 42." in out


def test_render_never_emits_empty_response_line():
    # the old bug: empty assistant/tool -> "please provide the content"
    ex = [Message("user", "Caroline went to a support group")]
    out = render_exchange(ex)
    assert out == "User: Caroline went to a support group"
    assert "Response:" not in out and "Tools used:" not in out


# --- end-to-end: inject_messages / observe / artifact activation (step 2) ---

def _mk_syringe():
    from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
    from syringe.embeddings import HashingEmbeddingModel
    from syringe.llm import StubRetrievalLLM
    return Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=128),
                   SyringeConfig(generate_summaries=False),
                   retrieval_llm=StubRetrievalLLM())


def test_inject_messages_chat_is_two_tier():
    s = _mk_syringe()
    t = s.inject_messages([Message("user", "fav color?"), Message("assistant", "Blue")])
    assert t.artifact_ids == []                 # no tool msg -> no artifacts
    assert t.user_query == "fav color?"
    assert t.agent_response == "Blue"
    assert t.messages is not None               # source-of-truth exchange stored


def test_inject_messages_tool_chain_activates_artifacts():
    s = _mk_syringe()
    t = s.inject_messages([
        Message("user", "rows?"),
        Message("assistant", "", tool_calls=[{"name": "sql_executor",
                                              "arguments": {"sql": "SELECT 1"}}]),
        Message("tool", "[[1]]", name="sql_executor", metadata={"raw_output": [[1]]}),
        Message("assistant", "Here."),
    ])
    assert len(t.artifact_ids) >= 1             # tool msg -> artifact tier active
    assert t.tool_calls and t.tool_calls[0].tool_name == "sql_executor"
    assert t.agent_response == "Here."


def test_inject_messages_system_is_metadata():
    s = _mk_syringe()
    s.inject_messages([Message("system", "you are an agent"),
                       Message("user", "hi"), Message("assistant", "hello")])
    assert len(s.system_messages) == 1
    assert all(m.role != "system" for m in s.turns[0].messages)


def test_observe_streaming_segments_on_user():
    s = _mk_syringe()
    assert s.observe(Message("user", "q1")) is None
    assert s.observe(Message("assistant", "a1")) is None
    flushed = s.observe(Message("user", "q2"))   # new user flushes previous exchange
    assert flushed is not None and flushed.user_query == "q1"
    last = s.flush()
    assert last.user_query == "q2"


def test_legacy_inject_still_works_identically():
    from syringe.core.types import ToolCallRecord
    s = _mk_syringe()
    t = s.inject(user_query="q", tool_calls=[ToolCallRecord("sql", {"x": 1})],
                 agent_response="a", tool_outputs=[[[1]]])
    assert t.user_query == "q" and t.agent_response == "a"
    assert len(t.artifact_ids) >= 1
    assert t.messages is None                    # legacy path -> no message list


# --- render_turn: single render path for both legacy + message turns (step 3) ---

def test_render_turn_message_path():
    from syringe.core.messages import render_turn
    s = _mk_syringe()
    t = s.inject_messages([Message("user", "rows?"),
                           Message("assistant", "", tool_calls=[{"name": "sql_executor"}]),
                           Message("tool", "42 rows", name="sql_executor"),
                           Message("assistant", "There are 42.")])
    out = render_turn(t)
    assert f"Turn {t.turn_id}" in out
    assert "sql_executor" in out or "There are 42" in out


def test_render_turn_legacy_path():
    from syringe.core.messages import render_turn
    from syringe.core.types import ToolCallRecord
    s = _mk_syringe()
    t = s.inject(user_query="show stores", tool_calls=[ToolCallRecord("sql", {})],
                 agent_response="done", tool_outputs=[[[1]]])
    out = render_turn(t)
    assert f"Turn {t.turn_id}" in out
    # legacy turn has no .messages but still renders user/assistant
    assert "show stores" in out or "done" in out


def test_cascade_still_injects_after_render_migration():
    """End-to-end: after routing all prompt sites through render_turn, a
    back-reference query still retrieves prior turns (no regression)."""
    s = _mk_syringe()
    for i in range(4):
        s.inject_messages([Message("user", f"Caroline mentioned fact {i}"),
                           Message("assistant", "noted")])
    dose = s.draw("What did Caroline mention?")
    # stub LLM routes through the full cascade; should inject >0 turns
    assert dose.to_string(view="compact").strip() != ""


# --- intent anchors for user-less exchanges (step 4 adapter migration) ---

def test_anchor_prefers_code_over_tool_output():
    from syringe.core.messages import exchange_user_text
    # AppWorld-style: assistant runs code, tool returns output. Anchor = the CODE
    # (the intent), never the output (an effect).
    ex = [Message("assistant", "", tool_calls=[{"name": "repl",
                  "arguments": {"code": "orders = get_orders()"}}]),
          Message("tool", "[order1, order2]", name="repl")]
    anchor = exchange_user_text(ex)
    assert "get_orders" in anchor
    assert "order1" not in anchor


def test_anchor_prefers_user_question_when_present():
    from syringe.core.messages import exchange_user_text
    ex = [Message("user", "how many stores?"),
          Message("assistant", "SELECT count(*)",
                  tool_calls=[{"name": "sql_executor", "arguments": {"sql": "SELECT count(*)"}}]),
          Message("tool", "[[5]]", name="sql_executor")]
    assert exchange_user_text(ex) == "how many stores?"
