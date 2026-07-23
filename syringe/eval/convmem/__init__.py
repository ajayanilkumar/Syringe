"""Conversational-memory benchmark harness: LongMemEval + LoCoMo.

These are the field's *de-facto yardstick* for LLM agent memory — Mem0, Zep, and
LangMem all report on them — so we adopt them as a SECONDARY external-validity /
framework-comparison axis (strategy doc §9.4b), explicitly distinct from the
in-session *tool-output* thesis that AppWorld/CoSQL/tau carry. Both benchmarks are
**cross-session** and **purely conversational** (no tool outputs).

How SessionGraph generalizes here: with no artifacts, the Tier-3 artifact node is
dormant and Syringe runs as a TWO-tier system (TopicCluster -> TurnNode). The
claim is narrower and honest — budget-bounded, topic-clustered, reasoned turn
retrieval beats flat summarization / truncation / fact-store / block / graph
memory at equal token budget. We report accuracy AND tokens, like everywhere else.

Design: every memory method is a ``ConvContextManager`` exposing the same
``record()`` / ``context(query)`` surface as the other harnesses, so the existing
baselines drop straight in. The runner feeds each conversation's sessions to the
context manager, then at question time assembles context and answers with Gemini,
LLM-judged against gold.
"""
from .loader import (
    ConvQA, ConvSession, ConvSample, load_longmemeval, load_locomo,
    convmem_dir, default_path)
from .agent import (
    ConvContextManager, LoggedConvContext, FullHistoryConvContext, RecentHistoryConvContext,
    SlidingWindowConvContext, LangMemConvContext, ReSumConvContext, LlamaIndexConvContext,
    Mem0ConvContext, ZepConvContext, AMemConvContext, SyringeConvContext, ConvQAResult)
from .runner import run_convmem_checkpointed, answer_question
from .accumulate import run_accumulation_checkpointed, run_block
from .score import judge_answer, f1_partial_match, score_qa, recall_at_k

__all__ = [
    "ConvQA", "ConvSession", "ConvSample",
    "load_longmemeval", "load_locomo", "convmem_dir", "default_path",
    "ConvContextManager", "LoggedConvContext", "FullHistoryConvContext", "RecentHistoryConvContext",
    "SlidingWindowConvContext", "LangMemConvContext", "ReSumConvContext", "LlamaIndexConvContext",
    "Mem0ConvContext", "ZepConvContext", "AMemConvContext", "SyringeConvContext", "ConvQAResult",
    "run_convmem_checkpointed", "answer_question", "judge_answer",
    "run_accumulation_checkpointed", "run_block",
    "f1_partial_match", "score_qa", "recall_at_k",
]
