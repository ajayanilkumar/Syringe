"""Tests for syringe.observability: IDs, span trees, sinks, and graceful
degradation — the "LangSmith for Syringe" layer.

Offline (ExtractiveLLM + HashingEmbedding) covers:
  - zero-overhead when no tracer is active,
  - session_id / op_id / span_id wiring across draw()/inject()/projections,
  - MemorySink span-tree shape (parent/child, one op_id per operation),
  - JSONLSink actually persists spans,
  - degrade()/safe_call() fall back instead of raising, and mark the span
    'degraded' (not 'error') so it doesn't look like a crash.

A live Gemini smoke test confirms tracing survives a real LLM call and that a
genuinely bad LLM (raises) degrades draw_user_history() to its fallback.
"""
import json
import os

import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.llm.base import LLMInterface
from syringe.observability import (
    Tracer, MemorySink, JSONLSink, span, use_tracer, current_tracer,
    safe_call, degrade, new_id,
)


# --- IDs ---

def test_session_graph_has_session_id():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False))
    assert s.session_id and s.session_id.startswith("ses_")


def test_session_id_is_stable_across_calls():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False))
    sid = s.session_id
    s.inject("hello", agent_response="hi")
    assert s.session_id == sid


def test_explicit_session_id_honored():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False), session_id="ses_custom")
    assert s.session_id == "ses_custom"


def test_new_id_is_prefixed_and_unique():
    a, b = new_id("op"), new_id("op")
    assert a.startswith("op_") and b.startswith("op_")
    assert a != b


# --- zero overhead when tracing is off ---

def test_span_is_noop_without_tracer():
    assert current_tracer() is None
    with span("whatever", foo=1) as sp:
        sp.set(bar=2)          # must not raise
        sp.mark_degraded(ValueError("x"))  # must not raise
    assert current_tracer() is None  # nothing leaked


def test_draw_and_inject_work_with_no_tracer():
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False), retrieval_llm=StubRetrievalLLM())
    s.inject("Load sales revenue by region", agent_response="done")
    dose = s.draw("anything")
    assert dose is not None  # unchanged behavior with tracing off


# --- span tree shape with an active tracer ---

@pytest.fixture
def traced_sg():
    sink = MemorySink()
    tracer = Tracer(session_id="ses_test", sink=sink)
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False), retrieval_llm=StubRetrievalLLM(),
                session_id="ses_test")
    return s, tracer, sink


def test_inject_produces_a_root_span(traced_sg):
    s, tracer, sink = traced_sg
    with use_tracer(tracer):
        s.inject("Load sales revenue by region",
                 [ToolCallRecord("sql_executor", {"query": "SELECT 1"}, "")],
                 "done")
    names = [sp.name for sp in sink.spans]
    assert "ingest" in names
    ingest_spans = [sp for sp in sink.spans if sp.name == "ingest"]
    assert all(sp.session_id == "ses_test" for sp in ingest_spans)
    assert all(sp.status == "ok" for sp in ingest_spans)


def test_draw_produces_a_root_span_with_op_id(traced_sg):
    s, tracer, sink = traced_sg
    s.inject("Load sales revenue by region", agent_response="done")
    sink.clear()
    with use_tracer(tracer):
        s.draw("what did I load?")
    draw_spans = [sp for sp in sink.spans if sp.name == "draw"]
    assert len(draw_spans) == 1
    assert draw_spans[0].op_id is not None
    assert draw_spans[0].parent_id is None  # root of its own operation


def test_each_projection_gets_its_own_op_id(traced_sg):
    s, tracer, sink = traced_sg
    s.inject("Load sales revenue by region", agent_response="done")
    sink.clear()
    with use_tracer(tracer):
        s.draw_roles("q")
        s.draw_user_history("q")
        s.draw_summary("q")
    names = {sp.name for sp in sink.spans}
    assert {"draw_roles", "draw_user_history", "draw_summary"} <= names
    op_ids = {sp.op_id for sp in sink.spans
              if sp.name in ("draw_roles", "draw_user_history", "draw_summary")}
    assert len(op_ids) == 3  # each projection call is its own operation


def test_nested_log_step_becomes_a_child_span(traced_sg):
    """The cascade's existing log_step('inject', ...) call (graph.py) must show
    up as a child of the 'ingest' root span once a tracer is active — proving
    the tracelog bridge works without modifying cascade call sites."""
    s, tracer, sink = traced_sg
    with use_tracer(tracer):
        s.inject("Load sales revenue by region", agent_response="done")
    ingest_root = next(sp for sp in sink.spans if sp.name == "ingest")
    child = next((sp for sp in sink.spans if sp.name == "inject"), None)
    assert child is not None
    assert child.op_id == ingest_root.op_id
    assert child.parent_id == ingest_root.span_id


# --- sinks ---

def test_jsonl_sink_persists_spans(tmp_path):
    path = str(tmp_path / "trace.jsonl")
    sink = JSONLSink(path)
    tracer = Tracer(session_id="ses_x", sink=sink)
    with use_tracer(tracer):
        with span("demo", foo="bar"):
            pass
    sink.close()
    lines = open(path).read().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["name"] == "demo"
    assert rec["session_id"] == "ses_x"
    assert rec["fields"]["foo"] == "bar"


def test_memory_sink_respects_capacity():
    sink = MemorySink(capacity=3)
    tracer = Tracer(sink=sink)
    with use_tracer(tracer):
        for i in range(5):
            with span(f"s{i}"):
                pass
    assert len(sink.spans) == 3
    assert [sp.name for sp in sink.spans] == ["s2", "s3", "s4"]


# --- graceful degradation ---

def test_safe_call_falls_back_on_exception():
    def boom():
        raise ValueError("nope")
    result = safe_call(boom, fallback="ok", log=False)
    assert result == "ok"


def test_safe_call_marks_span_degraded_not_error(tmp_path):
    sink = MemorySink()
    tracer = Tracer(sink=sink)

    def boom():
        raise ValueError("nope")

    with use_tracer(tracer):
        safe_call(boom, fallback=None, name="boom_step", log=False)
    degrade_spans = [sp for sp in sink.spans if sp.name == "degrade.boom_step"]
    assert len(degrade_spans) == 1
    assert degrade_spans[0].status == "degraded"
    assert "ValueError" in degrade_spans[0].error


def test_degrade_decorator_uses_call_args_for_fallback():
    @degrade(fallback_factory=lambda x: x * 2, log=False)
    def risky(x):
        raise RuntimeError("fail")
    assert risky(21) == 42


def test_uncaught_exception_in_span_marks_error_and_reraises():
    sink = MemorySink()
    tracer = Tracer(sink=sink)
    with use_tracer(tracer):
        with pytest.raises(ValueError):
            with span("will_fail"):
                raise ValueError("boom")
    sp = next(s for s in sink.spans if s.name == "will_fail")
    assert sp.status == "error"
    assert "boom" in sp.error


def test_draw_survives_a_cascade_crash():
    """If the retriever itself raises, draw() must still return a valid
    (empty) Dose rather than propagating — the outermost read-path safety net."""
    class ExplodingLLM(LLMInterface):
        def generate(self, prompt, max_tokens=256):
            raise RuntimeError("cascade LLM is down")

    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False), retrieval_llm=StubRetrievalLLM())
    s.inject("Load sales revenue by region", agent_response="done")
    # Force the reasoning tier to explode mid-cascade.
    s.reasoning_llm = ExplodingLLM()
    s.retrieval_llm = s.reasoning_llm
    dose = s.draw("compare that revenue from earlier")
    assert dose is not None
    assert dose.metadata.get("used_memory") in (False, None) or dose.referenced_turn_ids == []


# --- live Gemini: tracing survives a real call, and a real degrade path fires ---

def _load_key() -> bool:
    try:
        from dotenv import load_dotenv, find_dotenv
        load_dotenv(find_dotenv(usecwd=True))
    except Exception:
        pass
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


@pytest.mark.skipif(not os.getenv("SYRINGE_LIVE_TESTS") or not _load_key(),
                    reason="live-LLM test: set SYRINGE_LIVE_TESTS=1 (+key with quota)")
def test_live_gemini_draw_user_history_traces_and_degrades_on_bad_model():
    from syringe.llm import GeminiLLM

    sink = MemorySink()
    tracer = Tracer(session_id="ses_live", sink=sink)
    llm = GeminiLLM()
    s = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                llm=llm, retrieval_llm=StubRetrievalLLM(), session_id="ses_live")
    s.inject("How do I load sales revenue by region?", agent_response="Use read_csv.")

    with use_tracer(tracer):
        h = s.draw_user_history("what have I been asking about revenue?")
    assert h.summary.strip()
    history_spans = [sp for sp in sink.spans if sp.name == "draw_user_history"]
    assert history_spans and history_spans[0].session_id == "ses_live"
    assert history_spans[0].status == "ok"

    # Now force the rephrase call itself to fail -> must degrade, not crash.
    class BrokenModel(LLMInterface):
        def generate(self, prompt, max_tokens=256):
            raise RuntimeError("simulated model outage")

        def generate_structured(self, prompt, schema, max_tokens=1024):
            raise RuntimeError("simulated model outage")

    s.llm = BrokenModel()
    sink.clear()
    with use_tracer(tracer):
        h2 = s.draw_user_history("what have I been asking about revenue?")
    assert h2.queries  # grounded query list survives even though rephrase failed
    degrade_spans = [sp for sp in sink.spans if sp.status == "degraded"]
    assert degrade_spans, "expected a degraded span when the rephrase model fails"
