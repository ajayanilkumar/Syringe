"""Graceful degradation: catch, record on the trace, fall back — never crash the
caller's turn because one non-critical step misbehaved.

This is the single seam every "except Exception" in Syringe should route
through, so a degradation is always (a) visible on the trace and (b) produces a
*typed*, valid fallback rather than None/partial state.

Two shapes:
  - ``safe_call(fn, *a, fallback=..., name=..., **k)`` — wrap one call.
  - ``@degrade(fallback_factory=..., name=...)`` — wrap a whole method.

Both open a span (name defaults to the function's qualname) and, on exception,
call ``span.mark_degraded(e)`` instead of letting the span end in ``error``, so
a degradation never LOOKS like a crash on the trace — it's a distinct, expected
status alongside ok/error.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional, TypeVar

from .trace import span

logger = logging.getLogger("syringe.degrade")

T = TypeVar("T")


def safe_call(fn: Callable[..., T], *args: Any,
              fallback: T, name: Optional[str] = None,
              log: bool = True, **kwargs: Any) -> T:
    """Call ``fn(*args, **kwargs)``; on ANY exception, record a degraded span and
    return ``fallback`` instead of propagating.

    Use at a call site rather than wrapping a whole method when you only need to
    guard one risky call inline (e.g. one LLM request inside a larger method)."""
    step = name or getattr(fn, "__qualname__", getattr(fn, "__name__", "call"))
    with span(f"degrade.{step}") as sp:
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - intentional: this IS the safety net
            sp.mark_degraded(e)
            if log:
                logger.warning("degraded: %s failed (%s: %s) -> fallback",
                              step, type(e).__name__, e)
            return fallback


def degrade(fallback_factory: Callable[..., Any], name: Optional[str] = None,
           log: bool = True):
    """Decorator form of ``safe_call`` for wrapping an entire method.

    ``fallback_factory`` is called with the SAME (self, *args, **kwargs) the
    wrapped method received, so the fallback can depend on the call (e.g. an
    empty ``Memory`` vs. an empty ``UserHistory``) without hardcoding a constant.

    Example::

        @degrade(fallback_factory=lambda self, query: Memory(items=[]))
        def retrieve(self, query, graph):
            ...
    """
    def deco(fn: Callable[..., T]) -> Callable[..., T]:
        step = name or fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            with span(f"degrade.{step}") as sp:
                try:
                    return fn(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    sp.mark_degraded(e)
                    if log:
                        logger.warning("degraded: %s failed (%s: %s) -> fallback",
                                      step, type(e).__name__, e)
                    return fallback_factory(*args, **kwargs)
        return wrapper
    return deco
