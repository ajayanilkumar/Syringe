"""v3 smart-retrieval cascade (spec §6.3-NEW).

A coarse-to-fine, LLM-driven, schema-constrained retrieval pipeline that replaces
the heuristic ReferenceDetector + ContextAssembler. ``Retriever.retrieve(query)``
returns a ``Memory`` (which ``draw()`` wraps into a ``Dose``).
"""
from .retriever import Retriever
from .shortlist import shortlist

__all__ = ["Retriever", "shortlist"]
