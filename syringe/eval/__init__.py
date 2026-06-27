"""Syringe evaluation harness.

Live subpackages:
- convmem/   : LongMemEval + LoCoMo conversational memory benchmarks
- cosql/     : CoSQL conversational text-to-SQL benchmark
- appworld/  : AppWorld interactive coding-agent benchmark
- taubench/  : τ-bench customer-service agent benchmark
- checkpoint : Resumable JSONL checkpoint (shared by all runners)
- memory_baselines : All framework baselines (LangMem, ReSum, Mem0, LlamaIndex, Zep)
"""
from .checkpoint import CheckpointRecord, JSONLCheckpoint

__all__ = ["CheckpointRecord", "JSONLCheckpoint"]
