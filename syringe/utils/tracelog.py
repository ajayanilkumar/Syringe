"""Lightweight per-step trace logging for the Syringe cascade.

Off by default (zero overhead). Call ``enable_trace_log(path)`` once to start
writing a ``.log`` file with one structured line per cascade step, so we can see
*exactly* what each layer decided and why a draw() injected little/no memory.

Why this exists: in the convmem accumulation diagnostic, syringe injected ~67
tokens (vs full-history's ~3500) and scored ~0 — i.e. retrieval was returning
near-empty. The cascade has 4 sequential LLM gates, any of which can withhold
context (recency gate "self-contained" early-exit, router picking no cluster,
selector picking nothing). This log makes the decision path visible.

Format: each line is ``ISO_TS  LEVEL  STEP  | key=val key=val ...`` plus an
optional JSON payload, so it greps cleanly and parses if needed.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

_LOGGER_NAME = "syringe.trace"
_enabled = False


def enable_trace_log(path: str = "syringe_trace.log", level: int = logging.DEBUG,
                     also_stderr: bool = False) -> logging.Logger:
    """Turn on cascade trace logging to ``path``. Idempotent-ish: re-calling
    replaces handlers so you get a clean file per run. Returns the logger."""
    global _enabled
    log = logging.getLogger(_LOGGER_NAME)
    log.setLevel(level)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(path, mode="w")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    if also_stderr:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        log.addHandler(sh)
    _enabled = True
    log.info("STEP=trace_start | path=%s", path)
    return log


def disable_trace_log() -> None:
    global _enabled
    _enabled = False
    log = logging.getLogger(_LOGGER_NAME)
    for h in list(log.handlers):
        log.removeHandler(h)


def trace_enabled() -> bool:
    return _enabled


def log_step(step: str, payload: Optional[dict] = None, **fields: Any) -> None:
    """Emit one trace line/span. Dual-emits to (a) the legacy file logger, only
    when ``enable_trace_log()`` was called, and (b) the structured span tracer
    (``syringe.observability``), whenever one is active via ``use_tracer``. This
    lets every existing call site light up in the new tracer for free.

    ``step`` is a short tag (e.g. 'recency_gate', 'inject', 'draw_result').
    ``fields`` are inline key=val pairs; ``payload`` is an optional JSON blob for
    bigger structures (e.g. the assembled context preview)."""
    _emit_span(step, payload, fields)
    if not _enabled:
        return
    log = logging.getLogger(_LOGGER_NAME)
    parts = " ".join(f"{k}={_short(v)}" for k, v in fields.items())
    msg = f"STEP={step} | {parts}"
    if payload is not None:
        try:
            msg += " | " + json.dumps(payload, default=str)[:2000]
        except Exception:
            msg += " | <unserializable payload>"
    log.debug(msg)


def _emit_span(step: str, payload: Optional[dict], fields: dict) -> None:
    """Record ``step`` as a leaf span under the currently-open span (if any),
    when a Tracer is active. No-op (and side-effect free) otherwise — this is
    what makes every existing log_step call site observability-aware without
    modification."""
    try:
        from ..observability.trace import current_tracer, span
    except Exception:
        return
    if current_tracer() is None:
        return
    with span(step, **fields) as sp:
        if payload is not None:
            sp.set(payload=payload)


def _short(v: Any, n: int = 160) -> str:
    s = str(v).replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + "…"


def log_method_io(method_name: str, condition: str, **fields: Any) -> None:
    """Log a baseline method's input/output (what it STORED on record / RETRIEVED on
    context). Same trace surface as the syringe cascade, so we get equal visibility
    across conditions (langmem/mem0/llamaindex/resum/zep). No-op when disabled."""
    if not _enabled:
        return
    log_step(f"baseline.{method_name}", condition=condition, **fields)

