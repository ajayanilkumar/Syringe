"""Run-ID utility for reproducible, non-clobbering eval runs.

Usage in a notebook:

    from syringe.eval.run_id import new_run_id, resume_run_id, ckpt_path, log_path

    # Start a new run (generates a fresh timestamped ID):
    RUN_ID = new_run_id()

    # OR resume an existing run (pass the ID from a previous cell output):
    # RUN_ID = resume_run_id("20260627_143201")

    CKPT = ckpt_path("convmem", RUN_ID, "locomo", "gemini-3.5-flash")
    # -> results/convmem/20260627_143201_locomo_gemini-3.5-flash.jsonl

    LOG  = log_path("convmem", RUN_ID)
    # -> results/convmem/20260627_143201_cascade.log

Each run ID is a UTC timestamp (YYYYMMDD_HHMMSS).  Starting a new notebook cell
with ``new_run_id()`` always produces a fresh run; passing an existing ID to
``resume_run_id()`` lets the JSONLCheckpoint skip already-completed work.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone


def new_run_id() -> str:
    """Generate a fresh UTC-timestamped run ID."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def resume_run_id(run_id: str) -> str:
    """Return an existing run ID (pass-through for resume workflows)."""
    return run_id


def ckpt_path(benchmark: str, run_id: str, *tags: str) -> str:
    """Return the checkpoint JSONL path for this run.

    Args:
        benchmark: one of "appworld", "cosql", "taubench", "convmem", "experiments"
        run_id:    from new_run_id() or resume_run_id()
        *tags:     extra labels (dataset name, model name, mode, …)
                   joined with underscores in the filename

    Example:
        ckpt_path("convmem", RUN_ID, "locomo", "gemini-3.5-flash")
        -> "results/convmem/20260627_143201_locomo_gemini-3.5-flash.jsonl"
    """
    tag_str = ("_" + "_".join(tags)) if tags else ""
    path = os.path.join("results", benchmark, f"{run_id}{tag_str}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def log_path(benchmark: str, run_id: str, label: str = "cascade") -> str:
    """Return the trace-log path for this run.

    Example:
        log_path("convmem", RUN_ID)
        -> "results/convmem/20260627_143201_cascade.log"
    """
    path = os.path.join("results", benchmark, f"{run_id}_{label}.log")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
