"""Process-wide USD meter for eval runs, read from the API's own ``usage``.

Why this exists
---------------
Only ``scripts/run_syringe_probe.py`` had a spend meter; the CORAL / CoSQL /
tau2 / convmem drivers had none, so a multi-benchmark campaign could not
answer "what has this cost so far" without guessing from call counts. This
module lifts that meter into one shared place and activates it from the
environment, so **no driver needs changing** — the notebooks export two env
vars and every Syringe LLM call is counted.

Activation (env, read once at ``install()``):
    SYRINGE_SPEND_FILE   path to the persisted JSON tally (required)
    SYRINGE_SPEND_CAP    USD hard cap; the run aborts when crossed (optional)

Call ``install()`` early — ``syringe.eval`` does it automatically on import
when ``SYRINGE_SPEND_FILE`` is set.

SCOPE — read this before quoting a number
-----------------------------------------
This meters calls made through Syringe's own ``OpenAILLM`` (the whole memory
cascade: Stage A, resummarization, router, turn selectors, narrator, plus the
eval harness's answer/judge calls where those use Syringe's LLM layer). That is
all of CoSQL, CORAL and LoCoMo spend.

It does **not** see tau2's agent / user-simulator traffic: tau2 drives those
through its own litellm stack, which never touches ``OpenAILLM``. For tau2 the
number here covers the Syringe memory cascade only, and the agent/user side
must be read from tau2's own per-simulation usage. ``report()`` labels this so
a partial figure is never mistaken for the total.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Optional

# USD per 1M tokens: (input, output), uncached rates. OpenAI auto-caches prompt
# prefixes over ~1024 tokens and our cascade repeats the cluster block verbatim
# across calls, so realized spend tends to land BELOW these — pricing at the
# uncached rate keeps the cap conservative rather than optimistic.
PRICES = {
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-4o-mini":  (0.15, 0.60),
    # Embeddings bill input only (no completion), so the output rate is 0.
    # One embed call happens per ingested turn AND per draw, so leaving these
    # unpriced understated real campaign spend.
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}
_DEFAULT_PRICE = (0.20, 1.25)


class BudgetExceeded(RuntimeError):
    """Raised in-flight when the cap is crossed, so the driver's own
    checkpointing stops the run at a resumable boundary."""


class Meter:
    def __init__(self, path: str, cap: Optional[float] = None):
        self.path, self.cap = path, cap
        self._lock = threading.Lock()
        self.calls = 0
        self.by_model: dict = {}          # model -> {"in": int, "out": int, "calls": int}
        if path and os.path.exists(path):
            try:
                d = json.load(open(path))
                self.calls = d.get("calls", 0)
                self.by_model = d.get("by_model", {})
            except Exception:
                pass                       # a torn tally must not kill a resume

    @property
    def usd(self) -> float:
        total = 0.0
        for model, t in self.by_model.items():
            pin, pout = PRICES.get(model, _DEFAULT_PRICE)
            total += t.get("in", 0) / 1e6 * pin + t.get("out", 0) / 1e6 * pout
        return total

    def record(self, model: str, usage) -> None:
        """Tally one BILLABLE response.

        Only ever called after a response came back, so a call that raised
        (rate limit, timeout, auth) is never counted — an API error costs
        nothing and must not appear as spend.
        """
        if usage is None:
            return
        # Embedding responses carry prompt_tokens/total_tokens and no
        # completion_tokens; chat responses carry both. Fall back to
        # total_tokens so an embedding's input is not silently dropped.
        tin = getattr(usage, "prompt_tokens", None)
        if tin is None:
            tin = getattr(usage, "total_tokens", 0) or 0
        tout = getattr(usage, "completion_tokens", 0) or 0
        if not tin and not tout:
            return
        with self._lock:
            t = self.by_model.setdefault(model, {"in": 0, "out": 0, "calls": 0})
            t["in"] += tin
            t["out"] += tout
            t["calls"] += 1
            self.calls += 1
            over = self.cap is not None and self.usd >= self.cap
        self.flush()
        if over:
            raise BudgetExceeded(
                f"spend ${self.usd:.4f} reached cap ${self.cap:.2f} — run halted "
                f"at a checkpointed boundary; raise the cap and re-run to resume.")

    def flush(self) -> None:
        if not self.path:
            return
        tmp = self.path + ".tmp"
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(tmp, "w") as f:
            json.dump({"usd": round(self.usd, 6), "calls": self.calls,
                       "cap": self.cap, "by_model": self.by_model}, f, indent=2)
        os.replace(tmp, self.path)         # atomic: never a half-written tally

    def line(self) -> str:
        return f"[spend] {self.calls} calls  ${self.usd:.4f}" + (
            f" / ${self.cap:.2f}" if self.cap else "")


METER: Optional[Meter] = None
_installed = False


def _wrap_client(client, meter: "Meter", model_of):
    """Proxy the OpenAI client so every response's ``usage`` is tallied.

    Wraps at the client (not the method) so both ``chat.completions.create``
    and ``beta.chat.completions.parse`` are covered without naming either.
    """
    class _Proxy:
        def __init__(self, inner):
            self.__inner = inner

        def __getattr__(self, name):
            attr = getattr(self.__inner, name)
            if callable(attr) and name in ("create", "parse"):
                def metered(*a, **kw):
                    resp = attr(*a, **kw)
                    try:
                        meter.record(kw.get("model") or model_of(), getattr(resp, "usage", None))
                    except BudgetExceeded:
                        raise
                    except Exception:
                        pass               # never let accounting break a run
                    return resp
                return metered
            # Non-callable sub-resources (chat, completions, beta, ...) recurse.
            if hasattr(attr, "__dict__") or hasattr(attr, "create") or hasattr(attr, "parse"):
                return _Proxy(attr)
            return attr

    return _Proxy(client)


def install(path: Optional[str] = None, cap: Optional[float] = None) -> Optional[Meter]:
    """Patch ``OpenAILLM`` so every instance's client is metered. Idempotent."""
    global METER, _installed
    path = path or os.getenv("SYRINGE_SPEND_FILE")
    if not path:
        return None
    if cap is None:
        env_cap = os.getenv("SYRINGE_SPEND_CAP")
        cap = float(env_cap) if env_cap else None
    if _installed and METER is not None:
        return METER
    METER = Meter(path, cap)

    from ..llm.openai import OpenAILLM
    _orig_init = OpenAILLM.__init__

    def __init__(self, *a, **kw):
        _orig_init(self, *a, **kw)
        self.client = _wrap_client(self.client, METER, lambda: self.model)

    OpenAILLM.__init__ = __init__
    _installed = True
    return METER


def report() -> dict:
    """Current tally. ``partial_for_tau2`` flags the documented blind spot."""
    if METER is None:
        return {"installed": False, "usd": 0.0, "calls": 0}
    return {"installed": True, "usd": round(METER.usd, 4), "calls": METER.calls,
            "cap": METER.cap, "by_model": METER.by_model,
            "note": "Syringe LLM-layer calls only; tau2 agent/user (litellm) "
                    "traffic is NOT included."}
