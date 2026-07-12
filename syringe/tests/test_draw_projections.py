"""Tests for the draw() projections: draw_user_history / draw_summary / draw_roles.

Offline tests (HashingEmbedding + StubRetrievalLLM/ExtractiveLLM) assert the
STRUCTURAL contracts that hold with no live model:
  - draw_roles reconstructs faithfully (exact substrings, roles preserved, no
    condensation) and never leaks a paraphrase.
  - draw_user_history carries ONLY user text (no assistant/tool content).
  - draw_summary returns the thin wrapper with correct provenance.

A live-Gemini test (skipped without a key) exercises the LLM reconstruction
path of draw_user_history — the one projection that actually rephrases.
"""
import os

import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.schemas import DrawSummary, RoleTranscript, UserHistory


@pytest.fixture
def sg():
    """A small graph with distinctive user asks + assistant/tool content so we can
    prove projections keep (or drop) each role."""
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                retrieval_llm=StubRetrievalLLM())
    s.inject("Load sales revenue by region",
             [ToolCallRecord("sql_executor", {"query": "SELECT * FROM sales"}, "ROWS=2")],
             "Loaded 2 regions into the frame.")
    s.inject("Show revenue grouped by region",
             [ToolCallRecord("pandas_transform", {"operation": "groupby"}, "GROUPED_OK")],
             "Here is the grouped revenue.")
    return s


# --- draw_roles: faithful, no condensation ---

def test_draw_roles_returns_transcript(sg):
    t = sg.draw_roles("compare that revenue from earlier")
    assert isinstance(t, RoleTranscript)
    assert t.messages, "expected some reconstructed messages"
    assert all(m.role in ("user", "assistant", "tool") for m in t.messages)
    assert all(m.source_turn_id is not None for m in t.messages)


def test_draw_roles_preserves_user_text_verbatim(sg):
    t = sg.draw_roles("compare that revenue from earlier")
    user_texts = [m.content for m in t.messages if m.role == "user"]
    # Faithful: the exact user utterance survives (no paraphrase).
    assert any("revenue by region" in c for c in user_texts)


def test_draw_roles_keeps_all_three_roles(sg):
    t = sg.draw_roles("compare that revenue from earlier")
    roles = {m.role for m in t.messages}
    # Legacy positional inject rebuilds user + tool + assistant per turn.
    assert {"user", "assistant", "tool"} <= roles
    tool_texts = [m.content for m in t.messages if m.role == "tool"]
    assert any("ROWS=2" in c or "GROUPED_OK" in c for c in tool_texts)


# --- draw_user_history: user-only ---

def test_draw_user_history_is_user_only(sg):
    h = sg.draw_user_history("compare that revenue from earlier")
    assert isinstance(h, UserHistory)
    assert h.queries, "expected reconstructed user queries"
    blob = " ".join(q.text for q in h.queries)
    # Only user utterances — never assistant answers or tool result markers.
    assert "revenue" in blob
    assert "ROWS=2" not in blob and "GROUPED_OK" not in blob
    assert "Loaded 2 regions" not in blob and "grouped revenue" not in blob


def test_draw_user_history_queries_carry_turn_ids(sg):
    h = sg.draw_user_history("compare that revenue from earlier")
    assert all(q.turn_id is not None for q in h.queries)


# --- draw_summary: thin wrapper + provenance ---

def test_draw_summary_returns_wrapper_with_provenance(sg):
    d = sg.draw_summary("compare that revenue from earlier")
    assert isinstance(d, DrawSummary)
    assert d.text  # ExtractiveLLM still returns non-empty text
    assert d.covered_turn_ids  # provenance preserved alongside prose


def test_draw_summary_empty_on_first_turn():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False), retrieval_llm=StubRetrievalLLM())
    d = s.draw_summary("anything")
    assert d.text == "" and d.covered_turn_ids == []


# --- single retrieval, three projections share it ---

def test_projections_share_one_retrieval(monkeypatch, sg):
    calls = {"n": 0}
    real = sg.retriever.retrieve

    def counting(query, graph):
        calls["n"] += 1
        return real(query, graph)

    monkeypatch.setattr(sg.retriever, "retrieve", counting)
    sg.draw_roles("q")
    sg.draw_user_history("q")
    sg.draw_summary("q")
    assert calls["n"] == 3  # one cascade run per projection call, not per item


# --- live Gemini: the LLM reconstruction path of draw_user_history ---

def _load_key() -> bool:
    try:
        from dotenv import load_dotenv, find_dotenv
        load_dotenv(find_dotenv(usecwd=True))
    except Exception:
        pass
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


@pytest.mark.skipif(not os.getenv("SYRINGE_LIVE_TESTS") or not _load_key(),
                    reason="live-LLM test: set SYRINGE_LIVE_TESTS=1 (+key with quota)")
def test_draw_user_history_llm_rephrase_live():
    from syringe.llm import GeminiLLM

    llm = GeminiLLM()
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=256),
                SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                llm=llm, retrieval_llm=StubRetrievalLLM())
    s.inject("How do I load sales revenue by region?", agent_response="Use read_csv.")
    s.inject("Now group that revenue by region", agent_response="Use groupby.")
    h = s.draw_user_history("what have I been asking about revenue?")
    assert h.queries, "grounded queries must survive"
    assert h.summary.strip(), "live LLM must produce a non-empty rephrased history"
    # The rephrase should mention the domain, not echo assistant answers.
    assert "revenue" in h.summary.lower()
