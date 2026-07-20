"""Span tree + Tracer — the core of Syringe's in-house observability.

Design:
  - ``Tracer`` owns one ``session_id`` and a sink; it's attached via a
    contextvar so nested code (cascade tiers, projections) can find "the
    current tracer" without threading it through every function signature.
  - ``span(name, **fields)`` is a context manager. With no active tracer it's a
    free no-op (returns a ``_NullSpan``) — zero overhead when observability is
    off, matching the existing tracelog contract.
  - Spans nest via a contextvar stack: opening a span while another is active
    makes it the parent automatically.
  - Status is first-class: ``ok`` (default), ``degraded`` (caught + fell back,
    see ``syringe.observability.degrade``), ``error`` (re-raised after record).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from .ids import new_id

_current_tracer: ContextVar[Optional["Tracer"]] = ContextVar("syringe_tracer", default=None)
_span_stack: ContextVar[List["Span"]] = ContextVar("syringe_span_stack", default=[])


@dataclass
class Span:
    name: str
    span_id: str
    op_id: str
    session_id: Optional[str]
    parent_id: Optional[str] = None
    start_ts: float = field(default_factory=time.time)
    end_ts: Optional[float] = None
    status: str = "ok"                          # ok | degraded | error
    fields: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_ts is None:
            return None
        return (self.end_ts - self.start_ts) * 1000.0

    def set(self, **fields: Any) -> None:
        """Attach/overwrite fields on this span (inputs, outputs, counts…)."""
        self.fields.update(fields)

    def mark_degraded(self, error: BaseException, **fields: Any) -> None:
        """Record that this span fell back gracefully instead of propagating."""
        self.status = "degraded"
        self.error = f"{type(error).__name__}: {error}"[:500]
        self.fields.update(fields)

    def mark_error(self, error: BaseException) -> None:
        self.status = "error"
        self.error = f"{type(error).__name__}: {error}"[:500]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "span_id": self.span_id,
            "op_id": self.op_id,
            "session_id": self.session_id,
            "parent_id": self.parent_id,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "fields": _safe_preview(self.fields),
        }


# Fields prefixed ``payload_`` carry agent I/O (composed prompts, model
# output) and keep far more content than ordinary span fields — the whole
# point of the agent_exchange span is reading them in the UI.
_PAYLOAD_PREFIX = "payload_"
_PAYLOAD_MAX_LEN = 20000


def _safe_preview(d: Dict[str, Any], max_len: int = 300) -> Dict[str, Any]:
    """Stringify+truncate field values so the sink never chokes on an
    unserializable object (dataframes, LLM clients, etc.)."""
    out = {}
    for k, v in d.items():
        try:
            s = v if isinstance(v, (int, float, bool, type(None))) else str(v)
            cap = _PAYLOAD_MAX_LEN if k.startswith(_PAYLOAD_PREFIX) else max_len
            if isinstance(s, str) and len(s) > cap:
                s = s[:cap] + "…"
            out[k] = s
        except Exception:
            out[k] = "<unrepr>"
    return out


class Tracer:
    """Owns a session_id + sink. One Tracer per SessionGraph (or per test/run)."""

    def __init__(self, session_id: Optional[str] = None, sink: Optional["object"] = None):
        from .sinks import MemorySink
        self.session_id = session_id
        self.sink = sink if sink is not None else MemorySink()

    def new_op_id(self, prefix: str = "op") -> str:
        return new_id(prefix)

    def emit(self, sp: Span) -> None:
        try:
            self.sink.emit(sp)
        except Exception:
            pass  # observability must never break traced code

    def close(self) -> None:
        try:
            self.sink.close()
        except Exception:
            pass


def get_tracer() -> Optional[Tracer]:
    return _current_tracer.get()


def set_tracer(tracer: Optional[Tracer]):
    """Set the active tracer and return a token for ``ContextVar.reset``."""
    return _current_tracer.set(tracer)


@contextmanager
def use_tracer(tracer: Optional[Tracer]) -> Iterator[Optional[Tracer]]:
    """Scope a tracer to a ``with`` block (the normal way to enable tracing)."""
    token = _current_tracer.set(tracer)
    try:
        yield tracer
    finally:
        _current_tracer.reset(token)


def current_tracer() -> Optional[Tracer]:
    return _current_tracer.get()


class _NullSpan:
    """Zero-overhead stand-in used when no tracer is active. Every method is a
    no-op so call sites don't need to branch on 'is tracing on'."""

    __slots__ = ()

    def set(self, **_fields: Any) -> None:
        pass

    def mark_degraded(self, *_a: Any, **_k: Any) -> None:
        pass

    def mark_error(self, *_a: Any, **_k: Any) -> None:
        pass


_NULL_SPAN = _NullSpan()


@contextmanager
def span(name: str, op_id: Optional[str] = None, **fields: Any) -> Iterator[Any]:
    """Open a span. No-op (returns ``_NullSpan``) if no tracer is active.

    ``op_id`` should be passed at the ROOT of an operation (draw/inject); nested
    spans inherit it from the currently-open parent automatically. Any
    uncaught exception marks the span ``error`` and re-raises — pair with
    ``syringe.observability.degrade.safe`` at call sites that want a fallback
    instead of propagation."""
    tracer = _current_tracer.get()
    if tracer is None:
        yield _NULL_SPAN
        return

    stack = _span_stack.get()
    parent = stack[-1] if stack else None
    resolved_op_id = op_id or (parent.op_id if parent else tracer.new_op_id())
    sp = Span(
        name=name,
        span_id=new_id("spn"),
        op_id=resolved_op_id,
        session_id=tracer.session_id,
        parent_id=parent.span_id if parent else None,
        fields=dict(fields),
    )
    new_stack = stack + [sp]
    token = _span_stack.set(new_stack)
    try:
        yield sp
    except BaseException as e:  # noqa: BLE001 - deliberately broad: record then re-raise
        sp.mark_error(e)
        raise
    finally:
        sp.end_ts = time.time()
        _span_stack.reset(token)
        tracer.emit(sp)


def emit_agent_exchange(benchmark: str, payload_input: str, payload_output: str,
                        started_at: Optional[float] = None,
                        **fields: Any) -> None:
    """Record ONE agent LLM exchange — the final composed prompt going in and
    the model's text coming out — as a standalone ``agent_exchange`` span on
    the active session.

    This is the harness-side complement to the ingest/draw records: draws show
    what memory was retrieved; this shows exactly what the agent saw (dose +
    recent window + instructions, post-assembly) and what it produced.

    Imperative (not a context manager) because several harnesses learn the
    output in a different callback than the one that composed the input
    (e.g. tau-bench's lib calls the LLM between our messages() and
    record_assistant()). ``started_at`` back-dates the span start to prompt
    composition time when the caller tracked it.

    No-op without an active tracer — which also means baseline conditions
    (no Syringe, no Recorder) never emit. Callers in SHARED runner code must
    still scope baselines with ``use_tracer(None)`` so a stale tracer from a
    prior syringe condition cannot misattribute their spans."""
    tracer = _current_tracer.get()
    if tracer is None:
        return
    sp = Span(
        name="agent_exchange",
        span_id=new_id("spn"),
        op_id=tracer.new_op_id("agent"),
        session_id=tracer.session_id,
        fields={"benchmark": benchmark,
                "payload_input": payload_input,
                "payload_output": payload_output,
                **fields},
    )
    if started_at is not None:
        sp.start_ts = started_at
    sp.end_ts = time.time()
    tracer.emit(sp)
