"""Tests for memory baselines + compression-quality metrics."""
import pytest

from syringe.eval.compression import (
    CompressionScore, compression_ratio, info_retention, rouge_l,
    score_compression, extract_key_items,
)
from syringe.eval.taubench import ReSumTauContext
from syringe.eval.memory_baselines import ReSumSummarizer
from syringe.llm import ExtractiveLLM


# --- compression metrics ---

def test_compression_ratio():
    r, ft, ct = compression_ratio("a b c d e f g h", "a b c")
    assert ct < ft and 0 < r < 1


def test_info_retention_counts_key_items():
    comp = "order W123 for user yusuf, exchanged keyboard"
    # 2 of 3 present (mouse missing) -> 0.667
    assert abs(info_retention(comp, ["W123", "yusuf", "mouse"]) - 2/3) < 1e-6
    assert info_retention(comp, []) is None  # no items -> undefined


def test_rouge_l_in_range():
    full = "the quick brown fox jumps over the lazy dog"
    assert 0.0 <= rouge_l(full, "the quick brown fox") <= 1.0
    assert rouge_l(full, full) == pytest.approx(1.0)


def test_score_compression_combines():
    sc = score_compression("loaded order W123 with keyboard and mouse",
                           "order W123: keyboard", key_items=["W123", "mouse"],
                           judge_llm=None)
    assert isinstance(sc, CompressionScore)
    assert sc.compression_ratio < 1
    assert sc.info_retention == 0.5     # W123 kept, mouse dropped
    assert sc.faithfulness is None      # no judge given
    assert sc.rouge_l is not None


def test_extract_key_items_finds_ids_and_fields():
    items = extract_key_items('order "W2378156" for user_id 9620 field order_status')
    assert "w2378156" in items
    assert "user_id" in items or "order_status" in items


# --- ReSum baseline (offline, structural — faithful to Wu et al. 2026) ---

def test_resum_summarizer_strips_tags_and_summarizes_full_history():
    s = ReSumSummarizer(ExtractiveLLM(), max_summary_tokens=128)
    out = s.summarize("what is the order id?", "user: order W123\nassistant: noted")
    assert isinstance(out, str)
    # the <summary> wrapper must be stripped for prompt embedding
    assert "<summary>" not in out and "</summary>" not in out


def test_resum_tau_triggers_summary_and_hard_resets():
    # Tiny trigger so a couple of turns force a summarize+reset.
    cm = ReSumTauContext(ExtractiveLLM(), summary_trigger_tokens=20)
    cm.reset("WIKI", "find order W123 for user yusuf")
    for i in range(6):
        cm.record_assistant({"role": "assistant", "content": f"step {i} " * 10})
        cm.record_user(f"more info {i} " * 10)
    msgs = cm.messages()
    assert msgs[0]["role"] == "system"
    # After a trigger, the summary rides in the system block (ReSum, not Recent
    # History), and the live window was hard-reset to the question q.
    assert "Summary of earlier exploration" in msgs[0]["content"]
    # The hard reset re-seeds with the original question as the first user turn.
    assert any(m["role"] == "user" and "W123" in (m.get("content") or "")
               for m in msgs[1:])


# --- Recent History baseline (tau): drop old, no summary ---

def test_recent_history_tau_truncates_and_anchors_question():
    from syringe.eval.taubench import RecentHistoryTauContext
    cm = RecentHistoryTauContext(budget_tokens=30)
    cm.reset("WIKI", "cancel order W555")
    for i in range(8):
        cm.record_assistant({"role": "assistant", "content": f"step {i} " * 8})
        cm.record_user(f"reply {i} " * 8)
    msgs = cm.messages()
    assert msgs[0]["role"] == "system"
    # truncated (not all 17 turns) but the task request is always re-anchored
    assert len(msgs) < 17
    assert any("W555" in (m.get("content") or "") for m in msgs[1:])
    # no summary block — Recent History only drops, never summarizes
    assert "Summary" not in msgs[0]["content"]


# --- CoSQL + AppWorld ports (offline, structural) ---

def test_resum_and_recent_history_cosql():
    from syringe.eval.cosql.agent import ReSumCoSQLContext, RecentHistoryCoSQLContext
    rh = RecentHistoryCoSQLContext(budget_tokens=40)
    rs = ReSumCoSQLContext(ExtractiveLLM(), summary_trigger_tokens=40)
    for cm in (rh, rs):
        cm.reset("db", None)
        for i in range(6):
            cm.record(f"question {i} " * 6, f"SELECT {i} " * 6, [(i,)])
        ctx = cm.context("what now? " * 6)
        assert isinstance(ctx, str)
    # ReSum should have triggered a reset, leaving only the summary (no raw turns)
    assert rs._summary != "" and rs._turns == []


def test_resum_and_recent_history_appworld():
    from syringe.eval.appworld.agent import ReSumContext, RecentHistoryContext
    rh = RecentHistoryContext(budget_tokens=60)
    rs = ReSumContext(ExtractiveLLM(), summary_trigger_tokens=60)
    for cm in (rh, rs):
        cm.reset("Find my latest Spotify playlist")
        for i in range(6):
            cm.record(f"print(api.call_{i}())", f"result {i} " * 10)
        ctx = cm.context()
        assert isinstance(ctx, str)
    assert rs._summary != "" and rs._steps == []


# --- LangMem-everywhere adapters (structural; no LLM call) ---

def test_langmem_cosql_maps_turns_to_message_pairs():
    from syringe.eval.cosql.agent import LangMemCoSQLContext
    cm = LangMemCoSQLContext.__new__(LangMemCoSQLContext)  # skip LLM construction
    cm._turns = [("how many cars?", "SELECT count(*) FROM cars", [(42,)])]
    msgs = cm._messages()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "how many cars?" in msgs[0]["content"]
    assert "SELECT count(*)" in msgs[1]["content"]
    assert "42" in msgs[1]["content"]          # result rows carried into assistant turn
    # empty history -> empty context (no spurious LLM call)
    cm._turns = []
    assert cm.context("q") == ""


def test_langmem_appworld_maps_steps_to_message_pairs():
    from syringe.eval.appworld.agent import LangMemContext
    cm = LangMemContext.__new__(LangMemContext)
    cm._steps = [("print(api.list_orders())", "['W123', 'W456']")]
    msgs = cm._messages()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "api.list_orders()" in msgs[0]["content"]
    assert "W123" in msgs[1]["content"]
    cm._steps = []
    assert cm.context() == ""


# --- LlamaIndex Memory baseline (availability + structural) ---

def test_llamaindex_available_or_skips():
    from syringe.eval.memory_baselines import llamaindex_available
    assert isinstance(llamaindex_available(), bool)


def test_llamaindex_block_mode_validated():
    from syringe.eval.memory_baselines import LlamaIndexMemory, llamaindex_available
    if not llamaindex_available():
        pytest.skip("llama-index not installed")
    with pytest.raises(ValueError):
        LlamaIndexMemory(block_mode="bogus")


def test_llamaindex_context_names_reflect_block_mode():
    # construction of the context wrappers is lazy (LLM built in reset), so we can
    # check the naming contract without a key.
    from syringe.eval.cosql.agent import LlamaIndexCoSQLContext
    from syringe.eval.appworld.agent import LlamaIndexContext as AWLlama
    from syringe.eval.taubench.agent import LlamaIndexTauContext
    assert LlamaIndexCoSQLContext(block_mode="vector").name == "llamaindex_vector"
    assert AWLlama(block_mode="facts").name == "llamaindex_facts"
    assert LlamaIndexTauContext(block_mode="facts").name == "llamaindex_facts"


# --- Mem0 baseline (availability + structural) ---

def test_mem0_available_or_skips():
    from syringe.eval.memory_baselines import mem0_available
    assert isinstance(mem0_available(), bool)


def test_mem0_context_managers_construct_lazily():
    # construction is lazy (Mem0 built in reset), so these need no key.
    from syringe.eval.cosql.agent import Mem0CoSQLContext
    from syringe.eval.appworld.agent import Mem0Context
    from syringe.eval.taubench.agent import Mem0TauContext
    assert Mem0CoSQLContext().name == "mem0"
    assert Mem0Context().name == "mem0"
    assert Mem0TauContext().name == "mem0"


# --- LangMem availability (skipped if not installed) ---

def test_langmem_available_or_skips():
    from syringe.eval.memory_baselines import langmem_available
    # just exercise the probe; real summarization tested live (needs a key)
    assert isinstance(langmem_available(), bool)
