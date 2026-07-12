"""AAAI eval-run ledger — one auditable record per eval run.

Every final (paper-feeding) run logs its numbers here, tied to the code
version, the exact params/models, and the observability sessions it produced.
Reviewers get the full chain: paper table cell -> eval_runs row -> captured
sessions -> per-turn ingests/draws/artifacts/spans in the UI.

Written to BOTH:
  - the observability SQLite store (eval_runs table; browsable via /api/runs)
  - results/aaai_runs.jsonl (append-only, portable, diff-able artifact)

Usage (end of any eval script/notebook):
    from syringe.observability.evallog import log_eval_run
    log_eval_run(benchmark="coral", condition="syringe", split="interleave-g4",
                 params={"sessions": 3, "group_size": 4, "budget": 2000},
                 models={"summary": "gpt-5.4-nano", "reasoning": "gpt-5.4-mini"},
                 metrics={"r@10": 0.539, "mrr": 0.393, "n": 64},
                 paper_table="T4", seed=13, cost_usd=1.5,
                 since_ts=t0)   # links sessions captured after t0
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional

JSONL_PATH = os.path.join("results", "aaai_runs.jsonl")


def _git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def _sessions_since(ts: float) -> List[str]:
    """Session ids captured since ``ts`` (best-effort linkage for runs that
    didn't thread session ids through explicitly)."""
    try:
        from .recorder import get_store
        rows = get_store().list_sessions()
        return [r["session_id"] for r in rows if (r.get("created_at") or 0) >= ts]
    except Exception:
        return []


def log_eval_run(benchmark: str, condition: str, metrics: Dict[str, Any],
                 split: Optional[str] = None, seed: Optional[int] = None,
                 params: Optional[Dict[str, Any]] = None,
                 models: Optional[Dict[str, Any]] = None,
                 session_ids: Optional[List[str]] = None,
                 since_ts: Optional[float] = None,
                 cost_usd: Optional[float] = None,
                 paper_table: Optional[str] = None,
                 notes: Optional[str] = None,
                 jsonl_path: Optional[str] = None) -> str:
    """Record one eval run. Returns the run_id. Never raises (best-effort:
    a logging failure must not lose an expensive finished run — the JSONL
    write is attempted even if the store write fails)."""
    from . import new_id
    run = {
        "run_id": new_id("run"),
        "created_at": time.time(),
        "benchmark": benchmark,
        "condition": condition,
        "split": split,
        "seed": seed,
        "params": params or {},
        "models": models or {},
        "metrics": metrics,
        "session_ids": session_ids if session_ids is not None else (
            _sessions_since(since_ts) if since_ts else []),
        "git_commit": _git_commit(),
        "cost_usd": cost_usd,
        "paper_table": paper_table,
        "notes": notes,
    }
    try:
        from .recorder import get_store
        get_store().record_eval_run(run)
    except Exception:
        pass
    try:
        path = jsonl_path or JSONL_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(run, default=str) + "\n")
    except Exception:
        pass
    return run["run_id"]
