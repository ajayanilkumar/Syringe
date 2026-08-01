"""Prompt-chain capture: TracingLLM records the prompt behind every derived
record, and op_id joins those calls back to the draw/turn they produced."""
import os
import tempfile

import pytest
from pydantic import BaseModel

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.llm.base import LLMInterface
from syringe.llm.tracing import TracingLLM, unwrap
from syringe.observability import recorder as rec
from syringe.observability.recorder import _StoreSpanSink
from syringe.observability.store import SQLiteObservabilityStore
from syringe.observability.trace import Tracer, span, use_tracer


class Decision(BaseModel):
    cluster_ids: list[str] = []
    reasoning: str = ""


class _ScriptedLLM(LLMInterface):
    """Returns whatever text it was given — the knob for parse behaviour."""

    def __init__(self, text: str, model: str = "test-model"):
        self.model = model
        self.text = text
        self.prompts: list[str] = []

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        self.prompts.append(prompt)
        return self.text


class _NativeStructuredLLM(_ScriptedLLM):
    """Mimics a provider with native structured output (OpenAI parse / Gemini
    response_schema): builds the object itself, never touching the base class's
    prompt-embedded-JSON path."""

    def generate_structured(self, prompt, schema, max_tokens: int = 1024):
        self.prompts.append(prompt)
        return schema(cluster_ids=["c1"], reasoning="native")


@pytest.fixture
def observed_store(monkeypatch):
    """A temp store with observability on, plus an active tracer/session."""
    monkeypatch.setenv("SYRINGE_OBSERVE", "1")
    monkeypatch.delenv("SYRINGE_CAPTURE_PROMPTS", raising=False)
    db = tempfile.mktemp(suffix=".db")
    store = SQLiteObservabilityStore(db)
    rec.set_store(store)
    store.upsert_session("ses_test", label="prompt capture")
    yield store
    store.close()
    rec.set_store(None)
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db + ext):
            os.unlink(db + ext)


def _tracer(store):
    return Tracer(session_id="ses_test", sink=_StoreSpanSink(store))


def test_generate_records_prompt_and_call_site(observed_store):
    llm = TracingLLM(_ScriptedLLM("the answer"), role="reasoning", provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            assert llm.generate("what did we decide?") == "the answer"

    calls = observed_store.get_llm_calls("ses_test")
    assert len(calls) == 1
    call = calls[0]
    assert call["prompt"] == "what did we decide?"
    assert call["response"] == "the answer"
    assert call["kind"] == "generate"
    assert call["model"] == "test-model"
    assert call["role"] == "reasoning"
    assert call["latency_ms"] is not None
    # named by the CALLING function, not the enclosing span — the cascade
    # stages all run inside one "draw" span, so the span cannot tell them apart
    assert call["call_site"] == "test_generate_records_prompt_and_call_site"
    assert call["op_id"] is not None


def test_distinct_callers_get_distinct_call_sites(observed_store):
    """The point of frame-derived labelling: the router and the narrator run
    inside the same draw span, so only the caller distinguishes them."""
    llm = TracingLLM(_ScriptedLLM("x"), provider="test")

    def fake_router():
        llm.generate("route this")

    def fake_narrator():
        llm.generate("narrate this")

    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            fake_router()
            fake_narrator()

    calls = observed_store.get_llm_calls("ses_test")
    assert [c["call_site"] for c in calls] == ["fake_router", "fake_narrator"]
    # ...and both still join to the one draw they belong to
    assert calls[0]["op_id"] == calls[1]["op_id"]


def test_degrade_wrapper_does_not_mask_the_caller(observed_store):
    """``safe_call`` is handed a bound LLM method directly, so without skipping
    its frame every guarded call would be labelled 'safe_call'."""
    from syringe.observability.degrade import safe_call

    llm = TracingLLM(_ScriptedLLM("x"), provider="test")

    def extract_facts():
        return safe_call(llm.generate, "pull the facts", fallback="")

    with use_tracer(_tracer(observed_store)):
        with span("ingest"):
            extract_facts()

    assert observed_store.get_llm_calls("ses_test")[0]["call_site"] == "extract_facts"


def test_structured_parse_failure_is_visible(observed_store):
    """The gap this closes: an unparseable response yields an all-defaults
    schema instance, so a router 'decision' of no-clusters is otherwise
    indistinguishable from a real one."""
    llm = TracingLLM(_ScriptedLLM("not json at all"), provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            out = llm.generate_structured("route this", Decision)

    assert out.cluster_ids == []            # silently degraded, as before
    call = observed_store.get_llm_calls("ses_test")[0]
    assert call["parse_ok"] == 0            # ...but now it is on the record
    assert call["fallback_path"] == "prompt_embedded_json"
    assert call["schema_name"] == "Decision"


def test_structured_parse_success_via_fallback(observed_store):
    llm = TracingLLM(_ScriptedLLM('{"cluster_ids": ["c1"], "reasoning": "ok"}'),
                     provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            out = llm.generate_structured("route this", Decision)

    assert out.cluster_ids == ["c1"]
    call = observed_store.get_llm_calls("ses_test")[0]
    assert call["parse_ok"] == 1
    assert call["fallback_path"] == "prompt_embedded_json"


def test_native_structured_output_is_marked_native(observed_store):
    llm = TracingLLM(_NativeStructuredLLM(""), provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            out = llm.generate_structured("route this", Decision)

    assert out.cluster_ids == ["c1"]
    call = observed_store.get_llm_calls("ses_test")[0]
    assert call["fallback_path"] == "native"
    assert call["parse_ok"] == 1


def test_error_is_recorded_and_reraised(observed_store):
    class _Boom(_ScriptedLLM):
        def generate(self, prompt, max_tokens=256):
            raise RuntimeError("upstream 500")

    llm = TracingLLM(_Boom(""), provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            with pytest.raises(RuntimeError):
                llm.generate("anything")

    call = observed_store.get_llm_calls("ses_test")[0]
    assert "upstream 500" in call["error"]
    assert call["prompt"] == "anything"


def test_captures_when_enabled_by_constructor_flag_not_env(observed_store,
                                                           monkeypatch):
    """Regression: capture is gated on an active tracer, not on SYRINGE_OBSERVE.
    Gating on the env var captured NOTHING for runs enabled the normal way,
    via ``Syringe(observe=True)``."""
    monkeypatch.delenv("SYRINGE_OBSERVE", raising=False)

    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                 retrieval_llm=TracingLLM(_ScriptedLLM("prose"), provider="test"),
                 observe=True, observe_label="flag-enabled run")
    sg.inject("Load the revenue numbers", agent_response="loaded")
    sg.draw("what were those numbers")

    calls = observed_store.get_llm_calls(sg.session_id)
    assert calls, "observe=True must capture prompts even with SYRINGE_OBSERVE unset"
    assert any(c["call_site"] == "run_cluster_router" for c in calls)


def test_opt_out_of_prompts_only(observed_store, monkeypatch):
    """Prompts are the bulk of the bytes, so they can be dropped without
    turning the rest of observability off."""
    monkeypatch.setenv("SYRINGE_CAPTURE_PROMPTS", "0")
    llm = TracingLLM(_ScriptedLLM("x"), provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            assert llm.generate("quiet please") == "x"
    assert observed_store.get_llm_calls("ses_test") == []


def test_no_tracer_means_no_capture_and_no_crash(observed_store):
    """A wrapped LLM used outside any session still works — it just has
    nowhere to attach the call."""
    llm = TracingLLM(_ScriptedLLM("fine"), provider="test")
    assert llm.generate("no session here") == "fine"
    assert observed_store.get_llm_calls("ses_test") == []


def test_prompt_is_truncated(observed_store, monkeypatch):
    monkeypatch.setattr("syringe.llm.tracing._MAX_TEXT", 100)
    llm = TracingLLM(_ScriptedLLM("y"), provider="test")
    with use_tracer(_tracer(observed_store)):
        with span("draw"):
            llm.generate("x" * 5000)
    call = observed_store.get_llm_calls("ses_test")[0]
    assert len(call["prompt"]) < 200
    assert call["prompt"].endswith("[truncated]")


def test_wrapper_passes_attributes_through():
    inner = _ScriptedLLM("z", model="gpt-test")
    llm = TracingLLM(inner, provider="test")
    assert llm.model == "gpt-test"          # attribute passthrough
    assert unwrap(llm) is inner             # isinstance escape hatch
    assert unwrap(inner) is inner           # safe on an unwrapped client


# --- the join: prompts back to the draw they produced --------------------- #

def test_draw_records_op_id_joining_to_its_llm_calls(observed_store):
    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                 retrieval_llm=StubRetrievalLLM(), observe=True,
                 observe_label="join test")
    sg.inject("Load sales revenue by region", agent_response="loaded")
    sg.draw("what was that revenue")

    draws = observed_store.get_draws(sg.session_id)
    turns = observed_store.get_turns(sg.session_id)
    assert draws and draws[0]["op_id"], "draw must carry the op_id to join on"
    assert turns and turns[0]["op_id"], "turn must carry the op_id to join on"
    assert draws[0]["op_id"] != turns[0]["op_id"]
