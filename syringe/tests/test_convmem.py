"""Tests for the conversational-memory harness (LongMemEval + LoCoMo)."""
import json
import os
import tempfile

import pytest

from syringe.eval.convmem import (
    load_longmemeval, load_locomo,
    FullHistoryConvContext, RecentHistoryConvContext, judge_answer)


def _write(obj):
    p = os.path.join(tempfile.mkdtemp(), "d.json")
    json.dump(obj, open(p, "w"))
    return p


# --- loaders normalize both schemas to ConvSample ---

def test_load_longmemeval_normalizes():
    p = _write([{
        "question_id": "q1", "question": "What pet?", "answer": "a cat",
        "question_type": "single-session-user",
        "haystack_sessions": [[{"role": "user", "content": "I got a cat"},
                               {"role": "assistant", "content": "nice"}]],
        "haystack_dates": ["2024-01-01"]}])
    s = load_longmemeval(p)
    assert len(s) == 1
    assert s[0].source == "longmemeval"
    assert len(s[0].sessions) == 1 and s[0].n_turns == 2
    assert s[0].qa[0].question == "What pet?" and s[0].qa[0].answer == "a cat"


def test_load_locomo_normalizes_and_orders_sessions():
    p = _write([{
        "sample_id": "c1",
        "conversation": {
            "session_2_date_time": "2pm", "session_2": [{"speaker": "Bob", "text": "later"}],
            "session_1_date_time": "1pm", "session_1": [{"speaker": "Alice", "text": "I moved to Paris"}]},
        "qa": [{"question": "Where?", "answer": "Paris", "category": "single_hop"}]}])
    s = load_locomo(p)
    assert len(s) == 1 and s[0].source == "locomo"
    # sessions ordered 1 then 2
    assert s[0].sessions[0].session_id.endswith("session_1")
    assert s[0].sessions[1].session_id.endswith("session_2")
    assert s[0].qa[0].answer == "Paris"


def test_locomo_skip_adversarial():
    p = _write([{
        "sample_id": "c", "conversation": {"session_1": [{"speaker": "A", "text": "hi"}]},
        "qa": [{"question": "q1", "answer": "x", "category": "single_hop"},
               {"question": "q2", "answer": "", "category": "adversarial", "adversarial_answer": "no answer"}]}])
    assert len(load_locomo(p, skip_adversarial=True)[0].qa) == 1
    assert len(load_locomo(p, skip_adversarial=False)[0].qa) == 2


def test_locomo_keeps_image_captions_as_text():
    p = _write([{
        "sample_id": "c", "conversation": {"session_1": [
            {"speaker": "A", "text": "look", "blip_caption": "a red car"}]},
        "qa": []}])
    content = load_locomo(p)[0].sessions[0].turns[0]["content"]
    assert "red car" in content
    assert content.startswith("A:")           # speaker preserved in content


def test_locomo_drops_empty_turns():
    p = _write([{
        "sample_id": "c", "conversation": {"session_1": [
            {"speaker": "A", "text": ""}, {"speaker": "B", "text": "hello"}]},
        "qa": []}])
    turns = load_locomo(p)[0].sessions[0].turns
    assert len(turns) == 1 and "hello" in turns[0]["content"]


# --- offline context managers (no API) ---

def test_full_and_recent_conv_contexts():
    full = FullHistoryConvContext()
    full.reset()
    for i in range(5):
        full.record("user", f"turn {i} " * 5)
    assert "turn 0" in full.context("?") and "turn 4" in full.context("?")

    recent = RecentHistoryConvContext(budget_tokens=20)
    recent.reset()
    for i in range(8):
        recent.record("user", f"line {i} " * 6)
    ctx = recent.context("?")
    assert "line 7" in ctx          # newest kept
    assert "line 0" not in ctx       # oldest dropped under budget


# --- judge (no judge_llm -> None) ---

def test_judge_answer_without_llm_is_none():
    assert judge_answer("q", "gold", "pred", judge_llm=None) is None


def test_judge_answer_empty_pred_is_zero():
    class _Stub:
        def generate(self, *a, **k): return '{"correct": true}'
    assert judge_answer("q", "gold", "", judge_llm=_Stub()) == 0.0


# --- Zep/Graphiti availability gate (skipped if not installed) ---

def test_zep_available_probe():
    from syringe.eval.memory_baselines import zep_graphiti_available
    assert isinstance(zep_graphiti_available(), bool)


def test_logged_conv_context_logs_record_and_context(tmp_path):
    """LoggedConvContext gives baselines the same store/retrieve visibility as the
    syringe cascade trace."""
    from syringe.utils import enable_trace_log, disable_trace_log
    from syringe.eval.convmem import LoggedConvContext, FullHistoryConvContext
    logp = str(tmp_path / "io.log")
    enable_trace_log(logp)
    try:
        cm = LoggedConvContext(FullHistoryConvContext())
        cm.reset()
        cm.record("user", "Caroline went to a support group")
        out = cm.context("What did Caroline do?")
        assert "support group" in out               # inner CM still works
        log = open(logp).read()
        assert "baseline.record" in log and "condition=full_history" in log
        assert "baseline.context" in log and "retrieved_tokens" in log
    finally:
        disable_trace_log()


def test_syringe_conv_context_record_path_works():
    """Exercises SyringeConvContext.record() end-to-end — the path the live eval
    hit (a relative-import bug there crashed every syringe block but unit tests,
    which import Message directly, missed it). Guards against regressions."""
    from syringe.eval.convmem.agent import SyringeConvContext
    from syringe.embeddings import HashingEmbeddingModel
    from syringe.llm import StubRetrievalLLM
    from syringe.core.config import SyringeConfig
    cm = SyringeConvContext(HashingEmbeddingModel(dim=128),
                            SyringeConfig(generate_summaries=False),
                            summary_llm=StubRetrievalLLM(), reasoning_llm=StubRetrievalLLM())
    cm.reset()
    cm.record("user", "Caroline went to a support group")
    cm.record("user", "Melanie painted a sunrise")
    ctx = cm.context("What did Caroline do?")
    assert isinstance(ctx, str) and ctx.strip() != ""
