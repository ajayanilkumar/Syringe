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
