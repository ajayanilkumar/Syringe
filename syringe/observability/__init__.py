"""Syringe observability: IDs, span trees, and traces — a lightweight
"LangSmith for Syringe".

Every operation (draw / inject / a cascade tier / a projection) runs inside a
``Span``. Spans nest into a tree per operation, each carrying:

  - stable IDs: ``session_id`` (the graph), ``op_id`` (one draw/inject),
    ``span_id``/``parent_id`` (the tree), plus domain ids (turn_id, cluster_id…),
  - timing (start/end/duration_ms),
  - status: ``ok`` | ``degraded`` | ``error`` (degradation is first-class),
  - typed inputs/outputs previews and free-form fields.

Off by default = zero overhead: with no active tracer, ``span()`` is a cheap
no-op context manager and ``current_tracer()`` returns None.

Usage::

    from syringe.observability import Tracer, JSONLSink, use_tracer, span

    with use_tracer(Tracer(session_id=sg.session_id, sink=JSONLSink("trace.jsonl"))):
        with span("draw", op="draw", query=q) as sp:
            ...            # nested span(...) calls attach as children
            sp.set(injected_turns=3)
"""
from .ids import new_id, short_id
from .trace import (
    Span,
    Tracer,
    span,
    emit_agent_exchange,
    current_tracer,
    use_tracer,
    set_tracer,
    get_tracer,
)
from .sinks import Sink, JSONLSink, MemorySink, NullSink
from .degrade import safe_call, degrade

__all__ = [
    "new_id",
    "short_id",
    "Span",
    "Tracer",
    "span",
    "emit_agent_exchange",
    "current_tracer",
    "use_tracer",
    "set_tracer",
    "get_tracer",
    "Sink",
    "JSONLSink",
    "MemorySink",
    "NullSink",
    "safe_call",
    "degrade",
]
