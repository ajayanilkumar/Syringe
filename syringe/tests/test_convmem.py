"""Tests for the conversational-memory harness (LongMemEval + LoCoMo)."""
import json
import os
import tempfile

import pytest

from syringe.eval.convmem import (
    load_longmemeval, load_locomo,
    FullHistoryConvContext, RecentHistoryConvContext, SlidingWindowConvContext,
    judge_answer)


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


def test_sliding_window_conv_context_keeps_last_k_exchanges():
    """k=2: an EXCHANGE-COUNT window (mirrors CoSQL's
    SlidingWindowCoSQLContext / tau2's SlidingWindowLLMAgent), distinct
    from RecentHistoryConvContext's TOKEN-BUDGET window above."""
    sw = SlidingWindowConvContext(k=2)
    sw.reset()
    for i in range(4):
        sw.record("user", f"turn {i}")
        sw.record("assistant", f"reply {i}")
    ctx = sw.context("?")
    assert "turn 3" in ctx and "turn 2" in ctx   # last 2 exchanges kept
    assert "turn 0" not in ctx and "turn 1" not in ctx   # older dropped

    # fewer than k exchanges so far -> keep everything
    sw2 = SlidingWindowConvContext(k=5)
    sw2.reset()
    sw2.record("user", "only turn")
    sw2.record("assistant", "only reply")
    ctx2 = sw2.context("?")
    assert "only turn" in ctx2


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


def test_amem_available_probe():
    from syringe.eval.memory_baselines import amem_available
    assert isinstance(amem_available(), bool)


def test_amem_adapter_importable_and_named():
    """A-Mem adapter follows the ConvContextManager contract (reset/record/context)
    and is exported. Construction is cheap (no A-Mem import until reset())."""
    from syringe.eval.convmem import AMemConvContext
    a = AMemConvContext()
    assert a.name == "amem"
    assert hasattr(a, "reset") and hasattr(a, "record") and hasattr(a, "context")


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


def test_syringe_conv_context_reports_provenance_by_dia_id():
    """recall@k fix: SyringeConvContext rewrites turn text (Stage A / summaries), so
    substring-matching gold content against the paraphrased context structurally
    scores ~0. Instead it threads each turn's dia_id and reports, from the drawn
    Dose's referenced_turn_ids, which gold-evidence turns were actually injected."""
    from syringe.eval.convmem.agent import SyringeConvContext
    from syringe.embeddings import HashingEmbeddingModel
    from syringe.llm import StubRetrievalLLM
    from syringe.core.config import SyringeConfig
    cm = SyringeConvContext(HashingEmbeddingModel(dim=128),
                            SyringeConfig(generate_summaries=False),
                            summary_llm=StubRetrievalLLM(), reasoning_llm=StubRetrievalLLM())
    cm.reset()
    # before any draw, provenance is an empty set (not None — Syringe CAN report it)
    cm.record("user", "Caroline went to a support group", dia_id="D1:3")
    cm.record("user", "Melanie painted a sunrise", dia_id="D1:7")
    cm.context("What did Caroline do?")
    prov = cm.injected_provenance()
    assert prov is not None                      # Syringe reports structural provenance
    assert prov <= {"D1:3", "D1:7"}              # only ingested dia_ids ever surface
    assert prov                                  # at least one evidence turn was injected


def test_syringe_renders_event_date_inline_and_keeps_embedded_text_clean():
    """Temporal grounding (structural fix): the session date rides as message
    metadata, is stored on the TurnNode, and is re-rendered INLINE at draw time —
    so 'yesterday' gets an absolute anchor even though Stage A / summaries never
    see the date. The embedded/resolved text must stay clean (no [date] prefix),
    or it would pollute the geometry the cascade retrieves on."""
    from syringe.eval.convmem.agent import SyringeConvContext
    from syringe.embeddings import HashingEmbeddingModel
    from syringe.llm import StubRetrievalLLM
    from syringe.core.config import SyringeConfig
    cm = SyringeConvContext(HashingEmbeddingModel(dim=128),
                            SyringeConfig(generate_summaries=False),
                            summary_llm=StubRetrievalLLM(), reasoning_llm=StubRetrievalLLM())
    cm.reset()
    # harness inline-stamps "[date] " AND passes date= ; Syringe must dedupe.
    cm.record("user", "[7 May 2023] Caroline went to a support group yesterday",
              dia_id="D1:3", date="7 May 2023")
    ctx = cm.context("When did Caroline go to the support group?")
    assert "[7 May 2023]" in ctx                 # date rendered inline at draw time
    turn = next(iter(cm.sg.turns.values()))
    assert turn.event_date == "7 May 2023"       # stored on the TurnNode
    # embedded/summarized surface is clean — the bracket was stripped before ingest
    assert not turn.resolved_text.lstrip().startswith("[")


# --- LoCoMo metric fixes: F1 partial-match, adversarial, recall@k, categories ---

def test_locomo_category_names_and_adversarial():
    from syringe.eval.convmem import load_locomo, default_path
    s = load_locomo(default_path("locomo"), limit=10)
    cats = {q.category for sm in s for q in sm.qa}
    assert cats <= {"multi_hop", "temporal", "open_domain", "single_hop", "adversarial"}
    adv = [q for sm in s for q in sm.qa if q.adversarial]
    assert len(adv) > 0
    # adversarial gold is the abstain target, NOT the distractor adversarial_answer
    assert all("answerable" in q.answer.lower() or "no information" in q.answer.lower()
               for q in adv)


def test_f1_partial_match():
    from syringe.eval.convmem import f1_partial_match
    assert f1_partial_match("7 May 2023", "7 May 2023") == 1.0
    assert f1_partial_match("the dog", "dog") == 1.0          # article-insensitive
    assert 0 < f1_partial_match("May 7th 2023", "7 May 2023") < 1.0
    assert f1_partial_match("blue", "7 May 2023") == 0.0


def test_score_qa_adversarial_abstain_vs_trick():
    from syringe.eval.convmem import score_qa
    good = score_qa("Q", "Not answerable", "I can't determine that from the conversation.",
                    adversarial=True)
    bad = score_qa("Q", "Not answerable", "She realized self-care is important.",
                   adversarial=True)
    assert good["f1"] == 1.0 and bad["f1"] == 0.0


def test_recall_at_k():
    from syringe.eval.convmem import recall_at_k
    assert recall_at_k(["D1:3", "D1:5"], ["D1:3"]) == 1.0
    assert recall_at_k(["D1:5"], ["D1:3", "D1:5"]) == 0.5
    assert recall_at_k([], ["D1:3"]) == 0.0
    assert recall_at_k(["D1:3"], []) is None       # no gold evidence -> None (skip)


def test_skip_adversarial_now_works():
    from syringe.eval.convmem import load_locomo, default_path
    s = load_locomo(default_path("locomo"), limit=10, skip_adversarial=True)
    assert not any(q.adversarial for sm in s for q in sm.qa)


# --- LongMemEval: paper-faithful loader (evidence, abstention, dates) ----------

def test_longmemeval_loader_evidence_abstention_dates():
    from syringe.eval.convmem import load_longmemeval, default_path
    s = load_longmemeval(default_path("longmemeval"), limit=500)
    assert len(s) == 500
    adv = [q for sm in s for q in sm.qa if q.adversarial]
    assert len(adv) == 30                       # paper: 30 false-premise questions
    assert all(q.category == "abstention" for q in adv)
    # every QA has session-level evidence (answer_session_ids) for recall@k
    assert all(q.evidence for sm in s for q in sm.qa)
    # evidence ids match real haystack session ids (recall@k is computable)
    sm0 = s[0]
    sess_ids = {se.session_id for se in sm0.sessions}
    assert set(sm0.qa[0].evidence) & sess_ids
    # sessions carry dates (haystack_dates) for the temporal-reasoning subset
    assert sm0.sessions[0].timestamp


def test_abstention_phrasings_score_correct():
    from syringe.eval.convmem.score import score_qa
    for pred in ("You did not mention a 30-gallon tank.",
                 "I don't have any record of that.",
                 "That wasn't mentioned in our conversation."):
        assert score_qa("Q", "Not answerable", pred, adversarial=True)["f1"] == 1.0


def test_longmemeval_per_type_judge_prompts():
    """LME (Wu et al. 2025 Fig 10) grades with type-specific rubrics. judge_prompt
    must route by category; abstention overrides all."""
    from syringe.eval.convmem.score import judge_prompt
    assert "off-by-one" in judge_prompt("q", "18 days", "19 days",
                                        category="temporal-reasoning")
    assert "updated answer" in judge_prompt("q", "g", "p", category="knowledge-update")
    assert "rubric" in judge_prompt("q", "g", "p",
                                    category="single-session-preference").lower()
    # unlisted type -> generic prompt (no special rule leaks in)
    assert "off-by-one" not in judge_prompt("q", "g", "p", category="single-session-user")
    # abstention wins regardless of category
    assert "ABSTAIN" in judge_prompt("q", "g", "p", abstention=True, category="temporal")
