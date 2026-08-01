"""``TracingLLM`` — records the PROMPT behind every LLM-derived record.

The store already keeps what the cascade *decided* (``draws.reasoning``,
``routed_clusters``, ``cascade_trace``) but never what it was *asked*. Every
call in the system funnels through ``LLMInterface.generate`` /
``generate_structured``, so wrapping that one interface captures the whole
prompt chain with no call-site changes — ``create_llm`` installs this
automatically when observability is on.

Correlation is free: the tracer and span stack are contextvars, so at call
time we can read the active ``session_id`` and the enclosing ``op_id``, which
joins the call back to the draw or turn it produced. What the call IS gets
named from the calling stack frame (see ``_call_site``) rather than the span,
because the cascade stages share one ``draw``/``ingest`` span.

Off unless observability is on; ``SYRINGE_CAPTURE_PROMPTS=0`` disables prompt
capture while leaving the rest of observability alone (prompts carry full
cluster summaries + recent window, so they are the bulk of the bytes).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Optional, Type

from .base import LLMInterface, last_parse_ok, reset_parse_state

# Prompts embed whole cluster summaries and the recent-turn window; cap them so
# one pathological call can't write a multi-MB row.
_MAX_TEXT = int(os.getenv("SYRINGE_PROMPT_MAX_CHARS", "20000"))

# Frames that sit between the real caller and the provider: this module, the
# base class, and ``degrade.safe_call`` (which is handed a bound LLM method
# directly, so it would otherwise name every guarded call "safe_call").
_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERNAL_FILES = {
    os.path.abspath(__file__),
    os.path.join(_HERE, "base.py"),
    os.path.abspath(os.path.join(_HERE, "..", "observability", "degrade.py")),
}


def unwrap(llm: LLMInterface) -> LLMInterface:
    """The underlying provider client, unwrapping ``TracingLLM`` if present.

    Attribute access already passes through, so this is only needed for
    ``isinstance`` checks against a concrete provider class."""
    return getattr(llm, "_inner", llm)


def capture_enabled() -> bool:
    """Capture when we're inside an observed session, minus an explicit opt-out.

    Gated on an ACTIVE TRACER rather than ``observe_enabled()``: a tracer only
    exists once a ``Recorder`` or a baseline session installed one, which covers
    BOTH switches — ``SYRINGE_OBSERVE=1`` and the per-run ``Syringe(observe=True)``.
    Reading the env var alone would silently capture nothing for every run that
    used the constructor flag."""
    if os.getenv("SYRINGE_CAPTURE_PROMPTS", "1").lower() in ("0", "false", "off", "no"):
        return False
    from ..observability.trace import current_tracer
    tracer = current_tracer()
    return tracer is not None and tracer.session_id is not None


def _clip(text: Any) -> Optional[str]:
    if text is None:
        return None
    s = text if isinstance(text, str) else str(text)
    return s if len(s) <= _MAX_TEXT else s[:_MAX_TEXT] + "…[truncated]"


def _call_site() -> Optional[str]:
    """Name the function that asked for this completion.

    The cascade stages don't open their own spans, so the span stack only ever
    says "draw" or "ingest" — which would label the router, the turn selector
    and the narrator identically. The calling frame names them exactly
    (``run_cluster_router``, ``select_turns``, …) with no call-site changes."""
    try:
        frame = sys._getframe(1)
        while frame is not None:
            if os.path.abspath(frame.f_code.co_filename) not in _INTERNAL_FILES:
                return frame.f_code.co_name
            frame = frame.f_back
    except Exception:
        pass
    return None


def _context() -> dict:
    """Ambient session/op ids from the active tracer + span stack."""
    from ..observability.trace import _span_stack, current_tracer
    tracer = current_tracer()
    if tracer is None:
        return {}
    stack = _span_stack.get()
    innermost = stack[-1] if stack else None
    return {
        "session_id": tracer.session_id,
        "op_id": innermost.op_id if innermost else None,
        "parent_span_id": innermost.span_id if innermost else None,
    }


class TracingLLM(LLMInterface):
    """Wraps any ``LLMInterface`` and writes each exchange to the store.

    Delegates everything else by attribute passthrough so wrapped clients stay
    drop-in (call sites read ``.model``, harnesses reach for provider-specific
    helpers). Capture failures are swallowed — observability must never break
    a run, matching the ``Recorder`` contract."""

    def __init__(self, inner: LLMInterface, role: str = "reasoning",
                 provider: Optional[str] = None):
        self._inner = inner
        self._role = role
        self._provider = provider

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes TracingLLM itself doesn't define. Guard
        # against the copy/pickle path, where an attribute can be requested
        # before __init__ has set _inner — self._inner would re-enter here and
        # recurse until the stack blows.
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def _record(self, *, kind: str, prompt: str, response: Any, started: float,
                schema_name: Optional[str] = None, parse_ok: Optional[bool] = None,
                fallback_path: Optional[str] = None,
                error: Optional[str] = None) -> None:
        try:
            ctx = _context()
            if not ctx.get("session_id"):
                return  # no active session — nothing to attach the call to
            from ..observability.recorder import record_llm_call
            record_llm_call({
                **ctx,
                "call_site": _call_site(),
                "role": self._role,
                "provider": self._provider,
                "model": getattr(self._inner, "model", None),
                "created_at": started,
                "latency_ms": (time.time() - started) * 1000.0,
                "kind": kind,
                "prompt": _clip(prompt),
                "schema_name": schema_name,
                "response": _clip(response),
                "parse_ok": parse_ok,
                "fallback_path": fallback_path,
                "error": error,
            })
        except Exception:
            pass

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        if not capture_enabled():
            return self._inner.generate(prompt, max_tokens=max_tokens)
        started = time.time()
        try:
            out = self._inner.generate(prompt, max_tokens=max_tokens)
        except Exception as e:
            self._record(kind="generate", prompt=prompt, response=None,
                         started=started, error=f"{type(e).__name__}: {e}"[:500])
            raise
        self._record(kind="generate", prompt=prompt, response=out, started=started)
        return out

    def generate_structured(self, prompt: str, schema: Type[Any],
                            max_tokens: int = 1024) -> Any:
        if not capture_enabled():
            return self._inner.generate_structured(prompt, schema, max_tokens=max_tokens)
        started = time.time()
        # Providers with native structured output (OpenAI parse, Gemini
        # response_schema) never touch parse_json_into; the base-class
        # prompt-embedded-JSON fallback does. Clearing the flag first therefore
        # tells us afterwards WHICH path ran and whether it parsed.
        reset_parse_state()
        try:
            out = self._inner.generate_structured(prompt, schema, max_tokens=max_tokens)
        except Exception as e:
            self._record(kind="structured", prompt=prompt, response=None,
                         started=started, schema_name=getattr(schema, "__name__", None),
                         error=f"{type(e).__name__}: {e}"[:500])
            raise
        parsed = last_parse_ok()
        try:
            rendered = out.model_dump_json(indent=2)
        except Exception:
            rendered = str(out)
        self._record(
            kind="structured", prompt=prompt, response=rendered, started=started,
            schema_name=getattr(schema, "__name__", None),
            parse_ok=True if parsed is None else parsed,
            fallback_path="native" if parsed is None else "prompt_embedded_json")
        return out
