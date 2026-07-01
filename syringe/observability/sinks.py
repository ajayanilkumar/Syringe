"""Trace sinks: where finished spans go.

A ``Sink`` receives each ``Span`` as it closes (``emit``) and can be flushed/
closed at end of run. Sinks must never raise into the traced code — observability
is best-effort and must not break the thing it observes.
"""
from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:  # avoid import cycle at runtime
    from .trace import Span


class Sink:
    """Base sink. Override ``emit``."""

    def emit(self, span: "Span") -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.flush()


class NullSink(Sink):
    """Drops everything (explicit no-op sink)."""

    def emit(self, span: "Span") -> None:
        return


class MemorySink(Sink):
    """Keeps finished spans in a bounded in-memory ring — the default surface for
    tests and interactive inspection (the 'trace explorer' buffer)."""

    def __init__(self, capacity: int = 10_000):
        self.capacity = capacity
        self.spans: List["Span"] = []
        self._lock = threading.Lock()

    def emit(self, span: "Span") -> None:
        with self._lock:
            self.spans.append(span)
            if len(self.spans) > self.capacity:
                del self.spans[: len(self.spans) - self.capacity]

    def by_op(self, op_id: str) -> List["Span"]:
        """All spans belonging to one operation (draw/inject), tree order."""
        with self._lock:
            return [s for s in self.spans if s.op_id == op_id]

    def roots(self) -> List["Span"]:
        with self._lock:
            return [s for s in self.spans if s.parent_id is None]

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()


class JSONLSink(Sink):
    """Appends one JSON object per finished span to a ``.jsonl`` file — greppable,
    streamable, and trivially loadable into a dataframe or a trace UI later.

    Best-effort: any I/O/serialization error is swallowed (observability must not
    break traced code). Thread-safe."""

    def __init__(self, path: str = "syringe_trace.jsonl", mode: str = "a"):
        self.path = path
        self._lock = threading.Lock()
        try:
            self._fh = open(path, mode, encoding="utf-8")
        except Exception:
            self._fh = None

    def emit(self, span: "Span") -> None:
        if self._fh is None:
            return
        try:
            line = json.dumps(span.to_dict(), default=str)
        except Exception:
            return
        try:
            with self._lock:
                self._fh.write(line + "\n")
                self._fh.flush()
        except Exception:
            return

    def flush(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
            except Exception:
                pass

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
