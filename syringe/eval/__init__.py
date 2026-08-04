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

# Auto-arm the USD meter when the environment asks for it, so every driver
# (CORAL / CoSQL / tau2 / convmem) is metered without needing its own flag.
# No-op unless SYRINGE_SPEND_FILE is set. Import is lazy-safe: it only patches
# OpenAILLM, it does not construct any client or make a call.
def _install_spend_meter():
    import os
    if not os.getenv("SYRINGE_SPEND_FILE"):
        return
    try:
        from .spend import install
        install()
    except Exception:
        pass          # accounting must never prevent a run from starting


_install_spend_meter()

__all__ = ["CheckpointRecord", "JSONLCheckpoint"]
