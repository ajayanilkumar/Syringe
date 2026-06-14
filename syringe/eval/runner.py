"""Drive a ContextStrategy over a benchmark and aggregate scores."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

from .baselines import ContextStrategy
from .metrics import TurnScore, aggregate, score_turn
from .schema import BenchSession


@dataclass
class EvalResult:
    strategy: str
    metrics: Dict[str, float] = field(default_factory=dict)
    turn_scores: List[TurnScore] = field(default_factory=list)
    wall_seconds: float = 0.0

    def __str__(self) -> str:
        m = self.metrics
        return (
            f"{self.strategy:>22} | "
            f"recall {m.get('context_recall', float('nan')):.3f} | "
            f"prec {m.get('context_precision', float('nan')):.3f} | "
            f"tokens {m.get('avg_tokens', 0):7.0f} | "
            f"{self.wall_seconds:5.1f}s"
        )


def evaluate(strategy: ContextStrategy, sessions: List[BenchSession]) -> EvalResult:
    """Replay each session: select() before annotated turns, observe() after all."""
    all_scores: List[TurnScore] = []
    t0 = time.perf_counter()

    for session in sessions:
        strategy.reset()
        for turn in session.turns:
            if turn.gold is not None:
                selection = strategy.select(turn.user_query)
                all_scores.append(score_turn(session.session_id, turn, turn.gold, selection))
            strategy.observe(turn)

    wall = time.perf_counter() - t0
    return EvalResult(
        strategy=strategy.name,
        metrics=aggregate(all_scores),
        turn_scores=all_scores,
        wall_seconds=wall,
    )


def evaluate_all(strategies: List[ContextStrategy],
                 sessions: List[BenchSession]) -> List[EvalResult]:
    return [evaluate(s, sessions) for s in strategies]
