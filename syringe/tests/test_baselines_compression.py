"""Tests for memory baselines + compression-quality metrics."""
import pytest

from syringe.eval.compression import (
    CompressionScore, compression_ratio, info_retention, rouge_l,
    score_compression, extract_key_items,
)
from syringe.eval.taubench import ReSumTauContext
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


# --- ReSum baseline (offline, structural) ---

def test_resum_tau_keeps_recent_and_summarizes_older():
    cm = ReSumTauContext(ExtractiveLLM(), recent_keep=2)
    cm.reset("WIKI", "hello")
    for i in range(5):
        cm.record_assistant({"role": "assistant", "content": f"did step {i}"})
        cm.record_user(f"user said {i}")
    msgs = cm.messages()
    assert msgs[0]["role"] == "system"
    assert "Summary of earlier turns" in msgs[0]["content"]  # older folded in
    # recent window kept (not all 11 raw messages)
    assert len(msgs) < 11
    assert msgs[-1]["role"] in ("user", "assistant")


# --- LangMem availability (skipped if not installed) ---

def test_langmem_available_or_skips():
    from syringe.eval.memory_baselines import langmem_available
    # just exercise the probe; real summarization tested live (needs a key)
    assert isinstance(langmem_available(), bool)
