"""Append-only JSONL checkpoint for long, resumable eval runs.

Each completed unit of work (one task under one condition) is written as a single
JSON line keyed by ``(condition, task_id)``. On resume, already-recorded keys are
skipped, so a run that dies partway can be restarted and only does the remaining
work. Writes are flushed + fsync'd per line so a crash loses at most the
in-flight task.

This is intentionally tiny and benchmark-agnostic — AppWorld and tau-bench
runners both use it.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class CheckpointRecord:
    condition: str
    task_id: str
    metrics: Dict[str, Any] = field(default_factory=dict)  # reward, steps, tokens, ...
    error: Optional[str] = None

    def key(self) -> Tuple[str, str]:
        return (self.condition, str(self.task_id))


class JSONLCheckpoint:
    def __init__(self, path: str):
        self.path = path
        self._done: Dict[Tuple[str, str], CheckpointRecord] = {}
        if os.path.exists(path):
            self._load()

    # -- query --
    def _load(self):
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue  # tolerate a torn final line from a hard crash
                rec = CheckpointRecord(
                    condition=d["condition"], task_id=str(d["task_id"]),
                    metrics=d.get("metrics", {}), error=d.get("error"),
                )
                self._done[rec.key()] = rec

    def is_done(self, condition: str, task_id: Any) -> bool:
        """True if this unit was RECORDED — successfully or with an error.

        Prefer :meth:`is_complete` for resume decisions: a unit that failed
        (spend cap, crash, transient API error) is recorded with a placeholder
        reward so the run can continue, and treating that as finished means it
        is never retried and its zero silently becomes the reported result.
        """
        return (condition, str(task_id)) in self._done

    def is_complete(self, condition: str, task_id: Any) -> bool:
        """True only if the unit finished WITHOUT an error.

        This is the correct resume predicate: skip work that genuinely
        succeeded, retry work that did not.
        """
        rec = self._done.get((condition, str(task_id)))
        return rec is not None and not rec.error

    def failed(self, condition: str, task_id: Any) -> bool:
        rec = self._done.get((condition, str(task_id)))
        return rec is not None and bool(rec.error)

    def records(self) -> List[CheckpointRecord]:
        return list(self._done.values())

    def for_condition(self, condition: str) -> List[CheckpointRecord]:
        return [r for r in self._done.values() if r.condition == condition]

    def pending(self, condition: str, task_ids: Iterable[Any]) -> List[Any]:
        """Units still needing work: never-run AND previously-failed."""
        return [t for t in task_ids if not self.is_complete(condition, t)]

    # -- write --
    def append(self, record: CheckpointRecord, validate: bool = True):
        # Pydantic-validate the scored payload before persisting, so a malformed
        # reward (nan / out of [0,1]) raises loudly instead of silently
        # corrupting the checkpoint. A record carrying an error is exempt (the
        # reward is a placeholder for a failed unit).
        if validate and not record.error:
            from .results import ScoredRecord
            ScoredRecord(condition=record.condition, unit_id=str(record.task_id),
                         reward=float(record.metrics.get("reward", 0.0)),
                         metrics=record.metrics, error=record.error)
        self._done[record.key()] = record
        with open(self.path, "a") as f:
            f.write(json.dumps({
                "condition": record.condition,
                "task_id": str(record.task_id),
                "metrics": record.metrics,
                "error": record.error,
            }) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # -- convenience --
    def summary(self) -> Dict[str, Dict[str, float]]:
        """Per-condition aggregate: count, pass@1, avg reward/steps/tokens."""
        out: Dict[str, Dict[str, float]] = {}
        by_cond: Dict[str, List[CheckpointRecord]] = {}
        for r in self._done.values():
            by_cond.setdefault(r.condition, []).append(r)
        for cond, recs in by_cond.items():
            rewards = [r.metrics.get("reward", 0.0) for r in recs]
            steps = [r.metrics.get("steps", 0) for r in recs]
            toks = [r.metrics.get("avg_prompt_tokens") for r in recs
                    if r.metrics.get("avg_prompt_tokens") is not None]
            n = len(recs)
            out[cond] = {
                "n": n,
                "pass@1": sum(1.0 for x in rewards if x > 0) / n if n else float("nan"),
                "avg_reward": sum(rewards) / n if n else float("nan"),
                "avg_steps": sum(steps) / n if n else float("nan"),
                "avg_prompt_tokens": (sum(toks) / len(toks)) if toks else float("nan"),
                "errors": sum(1 for r in recs if r.error),
            }
        return out
