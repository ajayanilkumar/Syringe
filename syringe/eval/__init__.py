"""Evaluation harness + ToolTurnBench scaffolding.

This subpackage provides:
- ``schema``:    ToolTurnBench data model (sessions, turns, gold annotations)
- ``baselines``: context strategies to compare against Syringe
- ``metrics``:   context recall/precision + efficiency
- ``runner``:    drives a strategy over a benchmark and aggregates results

It is import-light (only numpy + the core library) so it can run offline.
"""
from .schema import (
    BenchSession,
    BenchTurn,
    DifficultyLevel,
    GoldAnnotation,
    ReferenceType,
    load_benchmark,
    save_benchmark,
)
from .baselines import (
    ContextStrategy,
    FullContextStrategy,
    SlidingWindowStrategy,
    SyringeStrategy,
    WindowSummaryStrategy,
)
from .metrics import TurnScore, aggregate, score_turn
from .runner import EvalResult, evaluate

__all__ = [
    "BenchSession",
    "BenchTurn",
    "GoldAnnotation",
    "ReferenceType",
    "DifficultyLevel",
    "load_benchmark",
    "save_benchmark",
    "ContextStrategy",
    "SyringeStrategy",
    "FullContextStrategy",
    "SlidingWindowStrategy",
    "WindowSummaryStrategy",
    "TurnScore",
    "score_turn",
    "aggregate",
    "evaluate",
    "EvalResult",
]
