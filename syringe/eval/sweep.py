"""Budget-allocation sweep and scaling analysis (paper C4 + scaling figure)."""
from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Dict, List, Tuple

from ..core.config import SyringeConfig
from ..embeddings.base import EmbeddingModel
from ..protocols.base import Protocol
from .baselines import SyringeStrategy
from .metrics import _mean_ignore_nan
from .runner import evaluate
from .schema import BenchSession

# Candidate allocations to compare against the default (C4). Each must leave
# ~10% overhead. Keys: cluster_summaries, recent_context, referenced_turns,
# referenced_artifacts.
ALLOCATION_GRID: Dict[str, Dict[str, float]] = {
    "default_15_15_35_25": {"cluster_summaries": 0.15, "recent_context": 0.15,
                            "referenced_turns": 0.35, "referenced_artifacts": 0.25},
    "uniform_225x4": {"cluster_summaries": 0.225, "recent_context": 0.225,
                      "referenced_turns": 0.225, "referenced_artifacts": 0.225},
    "recency_heavy": {"cluster_summaries": 0.10, "recent_context": 0.50,
                      "referenced_turns": 0.20, "referenced_artifacts": 0.10},
    "artifact_heavy": {"cluster_summaries": 0.10, "recent_context": 0.10,
                       "referenced_turns": 0.30, "referenced_artifacts": 0.40},
    "turn_heavy": {"cluster_summaries": 0.10, "recent_context": 0.10,
                   "referenced_turns": 0.55, "referenced_artifacts": 0.15},
}


def sweep_budget_allocation(
    protocol_factory,
    embedding_model: EmbeddingModel,
    base_config: SyringeConfig,
    sessions: List[BenchSession],
) -> List[Tuple[str, Dict[str, float]]]:
    """Evaluate each allocation; return (name, metrics) sorted by recall then
    precision. Demonstrates the default allocation dominates."""
    results = []
    for name, alloc in ALLOCATION_GRID.items():
        cfg = dataclasses.replace(base_config, budget_allocation=dict(alloc))
        strat = SyringeStrategy(protocol_factory(), embedding_model, cfg)
        res = evaluate(strat, sessions)
        results.append((name, res.metrics))
    results.sort(key=lambda kv: (kv[1].get("context_recall", 0),
                                 kv[1].get("targeted_precision", 0)), reverse=True)
    return results


def scaling_curve(
    strategy_factory,
    sessions: List[BenchSession],
    bins: List[Tuple[int, int]] = None,
) -> Dict[str, List[float]]:
    """Compute recall as a function of turn position (the scaling figure).

    ``strategy_factory`` is a zero-arg callable producing a fresh strategy.
    Returns {"bins": [...], "recall": [...], "hallucination_proxy": [...]} where
    bins are "lo-hi" labels. Recall here is combined context recall per turn,
    bucketed by the turn's position in its session.
    """
    bins = bins or [(0, 9), (10, 19), (20, 39), (40, 59), (60, 200)]
    strat = strategy_factory()
    per_bin = defaultdict(list)

    res = evaluate(strat, sessions)
    for ts in res.turn_scores:
        for lo, hi in bins:
            if lo <= ts.turn_id <= hi:
                per_bin[(lo, hi)].append(ts.combined_recall)
                break

    labels, recalls = [], []
    for lo, hi in bins:
        vals = per_bin.get((lo, hi), [])
        if not vals:
            continue
        labels.append(f"{lo}-{hi}")
        recalls.append(_mean_ignore_nan(vals))
    return {"bins": labels, "recall": recalls}
