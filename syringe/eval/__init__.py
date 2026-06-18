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
from .runner import EvalResult, evaluate, evaluate_all
from .checkpoint import CheckpointRecord, JSONLCheckpoint
from .results import (
    AppWorldEvalReport,
    AppWorldTaskResult,
    CoSQLDialogueResult,
    ScoredRecord,
    TauTaskResult,
    TurnScore,
)
from .ablation import ABLATIONS, build_ablation_strategies
from .sweep import ALLOCATION_GRID, scaling_curve, sweep_budget_allocation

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
    "evaluate_all",
    "EvalResult",
    "ABLATIONS",
    "build_ablation_strategies",
    "ALLOCATION_GRID",
    "sweep_budget_allocation",
    "scaling_curve",
    "JSONLCheckpoint",
    "CheckpointRecord",
    "ScoredRecord",
    "AppWorldEvalReport",
    "AppWorldTaskResult",
    "TauTaskResult",
    "CoSQLDialogueResult",
    "TurnScore",
]
