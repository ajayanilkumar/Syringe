"""CORAL (NAACL 2025 Findings) — conversational-RAG retrieval benchmark.

External per-turn gold-evidence benchmark (golden passage ids per turn over a
200K Wikipedia passage corpus). We use it for the Axis-2 claim: does Syringe's
memory (query resolution + routed context) produce better RETRIEVAL queries
under multi-conversation interference than full-history / recent-window
context, measured as recall@k against the published gold passages.

Data (data/coral/): https://huggingface.co/datasets/ariya2357/CORAL
Paper: https://aclanthology.org/2025.findings-naacl.72/
"""
from .loader import load_coral, interleave_sessions, CoralTurn, CoralSession

__all__ = ["load_coral", "interleave_sessions", "CoralTurn", "CoralSession"]
