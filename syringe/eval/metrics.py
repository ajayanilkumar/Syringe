"""Context-retrieval and efficiency metrics for ToolTurnBench.

Per paper strategy Section 9.3:
- Context Recall:    fraction of gold-required items present in the selection
- Context Precision: fraction of the selection that is gold-required
Both are computed over the union of required turns + artifacts, then reported
separately and combined. Efficiency = tokens used by the selection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Optional

from .baselines import Selection
from .schema import BenchTurn, DifficultyLevel, GoldAnnotation, ReferenceType


@dataclass
class TurnScore:
    session_id: str
    turn_id: int
    reference_type: ReferenceType
    difficulty: DifficultyLevel
    turn_recall: float
    artifact_recall: float
    combined_recall: float
    combined_precision: float
    targeted_precision: float   # precision excluding the always-on recency window
    tokens: int


def _recall(required: set, selected: set) -> Optional[float]:
    if not required:
        return None  # nothing required -> recall undefined for this turn
    return len(required & selected) / len(required)


def _precision(required: set, selected: set) -> Optional[float]:
    if not selected:
        return None
    return len(required & selected) / len(selected)


def score_turn(session_id: str, turn: BenchTurn, gold: GoldAnnotation,
               selection: Selection) -> TurnScore:
    req_turns = set(gold.required_turns)
    req_arts = set(gold.required_artifacts)
    sel_turns = selection.turn_ids
    sel_arts = selection.artifact_ids

    req_all = {("t", x) for x in req_turns} | {("a", x) for x in req_arts}
    sel_all = {("t", x) for x in sel_turns} | {("a", x) for x in sel_arts}

    turn_recall = _recall(req_turns, sel_turns)
    artifact_recall = _recall(req_arts, sel_arts)
    combined_recall = _recall(req_all, sel_all)
    combined_precision = _precision(req_all, sel_all)

    tgt_all = {("t", x) for x in selection.targeted_turns()} | \
              {("a", x) for x in selection.targeted_artifacts()}
    targeted_precision = _precision(req_all, tgt_all)

    return TurnScore(
        session_id=session_id,
        turn_id=turn.turn_id,
        reference_type=gold.reference_type,
        difficulty=gold.difficulty,
        turn_recall=turn_recall if turn_recall is not None else float("nan"),
        artifact_recall=artifact_recall if artifact_recall is not None else float("nan"),
        combined_recall=combined_recall if combined_recall is not None else float("nan"),
        combined_precision=combined_precision if combined_precision is not None else float("nan"),
        targeted_precision=targeted_precision if targeted_precision is not None else float("nan"),
        tokens=selection.tokens,
    )


def _mean_ignore_nan(values: List[float]) -> float:
    vals = [v for v in values if v == v]  # filter NaN
    return mean(vals) if vals else float("nan")


def aggregate(scores: List[TurnScore]) -> Dict[str, float]:
    """Aggregate turn scores into headline numbers + per-difficulty recall."""
    if not scores:
        return {}
    out = {
        "n_turns": len(scores),
        "context_recall": _mean_ignore_nan([s.combined_recall for s in scores]),
        "context_precision": _mean_ignore_nan([s.combined_precision for s in scores]),
        "targeted_precision": _mean_ignore_nan([s.targeted_precision for s in scores]),
        "turn_recall": _mean_ignore_nan([s.turn_recall for s in scores]),
        "artifact_recall": _mean_ignore_nan([s.artifact_recall for s in scores]),
        "avg_tokens": mean([s.tokens for s in scores]),
    }
    for level in DifficultyLevel:
        subset = [s.combined_recall for s in scores if s.difficulty == level]
        if subset:
            out[f"recall_{level.value}"] = _mean_ignore_nan(subset)
    for rtype in ReferenceType:
        subset = [s.combined_recall for s in scores if s.reference_type == rtype]
        if subset:
            out[f"recall_{rtype.value}"] = _mean_ignore_nan(subset)
    return out
