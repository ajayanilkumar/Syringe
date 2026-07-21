"""Early-stop red-flag checks for eval notebooks running live API calls.

A broken harness/config (wrong env var, unregistered condition, expired key)
usually fails LOUD on the first task — but a subtler failure (a parsing bug
that silently returns empty predictions, a rate-limited API degrading to
mostly-errors) can burn an entire task budget before anyone notices. This
module gives notebooks a cheap, deterministic gate to check after each task
(or block) and abort BEFORE spending more budget on a run that's already
broken.

Single rule, deliberately narrow: error rate over a trailing window exceeds
a threshold. Not: exact-zero-accuracy detection, cross-condition-identical
detection — those were considered and explicitly deferred (see the AAAI
session notes); false-positive risk on legitimate hard-task runs outweighed
the benefit for now. Add rules here (not per-notebook) if that changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RedFlagResult:
    should_stop: bool
    reason: Optional[str] = None
    error_rate: Optional[float] = None
    n_checked: int = 0


def check_error_rate(records: Sequence[Dict[str, Any]],
                     error_rate_threshold: float = 0.4,
                     min_n_for_check: int = 3,
                     error_key: str = "error") -> RedFlagResult:
    """Check a trailing window of task/dialogue records for a runaway error
    rate. ``records`` — dicts with a truthy ``error_key`` when that unit
    failed (matches ``CheckpointRecord``/notebook-local dict shapes).

    Returns ``should_stop=False`` until at least ``min_n_for_check`` records
    are available (too few to judge — a single early failure should not
    abort a run) — this is what keeps the rule from being trigger-happy on
    the very first task, while still catching a genuinely broken run within
    a handful of tasks rather than burning the whole budget."""
    n = len(records)
    if n < min_n_for_check:
        return RedFlagResult(should_stop=False, n_checked=n)
    n_errors = sum(1 for r in records if r.get(error_key))
    error_rate = n_errors / n
    if error_rate > error_rate_threshold:
        return RedFlagResult(
            should_stop=True, error_rate=error_rate, n_checked=n,
            reason=(f"error rate {error_rate:.0%} over last {n} tasks "
                    f"({n_errors}/{n} errored) exceeds "
                    f"{error_rate_threshold:.0%} threshold"))
    return RedFlagResult(should_stop=False, error_rate=error_rate, n_checked=n)


def checkpoint_records_for_condition(checkpoint, condition: str,
                                     window: Optional[int] = None) -> List[Dict[str, Any]]:
    """Pull a condition's records out of a ``JSONLCheckpoint`` in insertion
    order, as plain dicts (``{"error": ...}``) — the shape ``check_error_rate``
    expects. ``window``: only the LAST N records (a trailing window; an early
    bad patch that later recovers shouldn't keep tripping the check forever)."""
    recs = [{"error": r.error} for r in checkpoint.records() if r.condition == condition]
    if window is not None:
        recs = recs[-window:]
    return recs


def abort_message(result: RedFlagResult, condition: str, benchmark: str) -> str:
    """Human-readable abort banner for a notebook cell to print before
    raising/breaking — states what tripped, where, and what to check first."""
    return (f"\n{'!' * 70}\n"
           f"EARLY STOP — {benchmark} · {condition}\n"
           f"{result.reason}\n"
           f"Check: API key / quota, --conditions spelling, dataset path, "
           f"the harness's own error messages in the cell output above.\n"
           f"{'!' * 70}\n")
