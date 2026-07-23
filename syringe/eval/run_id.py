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

Checkpoint root (Colab persistence): ``ckpt_path``/``log_path``/
``latest_run_id`` all resolve their base directory from the
``SYRINGE_RESULTS_DIR`` env var (default: ``"results"``, i.e. today's
behavior, unchanged for local/CI runs). On Colab, ``/content/Syringe`` is
the VM's ephemeral local disk -- wiped on every runtime disconnect or
recycle -- so a checkpoint written under the default "results" is real
DURING the session but gone the moment the session ends. Set
``SYRINGE_RESULTS_DIR`` to a path under a mounted Google Drive
(e.g. ``/content/drive/MyDrive/syringe_results``) BEFORE calling
``ckpt_path``/``new_run_id``/etc. to make checkpoints survive a Colab
disconnect. See the Colab setup cells in notebooks/aaai_evals/B2-B5 for the
mount + env var pattern.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone


def _results_root() -> str:
    return os.environ.get("SYRINGE_RESULTS_DIR", "results")


def new_run_id() -> str:
    """Generate a fresh UTC-timestamped run ID."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def resume_run_id(run_id: str) -> str:
    """Return an existing run ID (pass-through for resume workflows)."""
    return run_id


def latest_run_id(benchmark: str, *tags: str) -> "str | None":
    """Return the most recent run ID whose checkpoint matches ``benchmark`` + ``tags``.

    Scans ``results/<benchmark>/`` for checkpoint files ending in the same tag
    suffix that ``ckpt_path`` would produce (dataset/mode/model), and returns the
    newest leading timestamp, or None if no matching run exists. This lets a
    notebook auto-resume the previous run instead of forking a fresh one and
    orphaning earlier (e.g. baseline) results.
    """
    folder = os.path.join(_results_root(), benchmark)
    if not os.path.isdir(folder):
        return None
    suffix = (("_" + "_".join(tags)) if tags else "") + ".jsonl"
    ids = []
    for fn in os.listdir(folder):
        if fn.endswith(suffix):
            run_id = fn[: -len(suffix)] if suffix else fn[: -len(".jsonl")]
            if _is_timestamp_id(run_id):  # ignore stray/manual scratch checkpoints
                ids.append(run_id)
    return max(ids) if ids else None  # IDs are sortable UTC timestamps


def _is_timestamp_id(run_id: str) -> bool:
    """True iff ``run_id`` is a YYYYMMDD_HHMMSS stamp from ``new_run_id``."""
    try:
        datetime.strptime(run_id, "%Y%m%d_%H%M%S")
        return True
    except ValueError:
        return False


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
    path = os.path.join(_results_root(), benchmark, f"{run_id}{tag_str}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def log_path(benchmark: str, run_id: str, label: str = "cascade") -> str:
    """Return the trace-log path for this run.

    Example:
        log_path("convmem", RUN_ID)
        -> "results/convmem/20260627_143201_cascade.log"
    """
    path = os.path.join(_results_root(), benchmark, f"{run_id}_{label}.log")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
