"""Bounded API retry with a hard stop, shared by every benchmark.

Problem this solves
-------------------
``OpenAILLM._call_with_retry`` retried transient errors 4 times and then let
the exception escape into the harness, where each runner's own try/except
recorded the unit as a 0.0 failure and moved on. A sustained outage therefore
did not stop a run -- it quietly converted every remaining unit into a
scored zero, burning the rest of the budget producing results that look like
model failures but are actually API failures.

Policy implemented here (applies to CORAL / CoSQL / LoCoMo / tau2 alike, since
all of them reach OpenAI through ``OpenAILLM`` or ``OpenAIEmbeddingModel``):

  * A transient error is retried at most ``max_retries`` times (default 2, so
    3 attempts total) with exponential backoff.
  * If those are exhausted, raise :class:`APIUnavailable`, which is NOT a
    per-unit failure -- runners let it propagate so the whole run halts at its
    last checkpoint. Re-running resumes; nothing is scored as a false zero.
  * A non-transient error (bad request, auth) is not retried at all.

Configuration (env, read per call so a notebook can change it mid-session):
    SYRINGE_API_MAX_RETRIES   default 2

Spend accounting: a call that raises is never recorded, because the meter only
records after a response is returned. Only attempts that actually produced a
billable response count.
"""
from __future__ import annotations

import os
import time

_TRANSIENT = ("429", "500", "502", "503", "rate limit", "overloaded",
              "timeout", "timed out", "unavailable", "connection",
              "temporarily", "try again")


class APIUnavailable(RuntimeError):
    """Retries exhausted. Fatal by design: halt the run, do not score a zero."""


def max_retries() -> int:
    try:
        return max(0, int(os.getenv("SYRINGE_API_MAX_RETRIES", "2")))
    except ValueError:
        return 2


def is_transient(exc: BaseException) -> bool:
    return any(k in str(exc).lower() for k in _TRANSIENT)


def call_with_policy(fn, *, what: str = "openai call"):
    """Run ``fn`` under the bounded-retry policy.

    Returns fn()'s value, or raises APIUnavailable once retries are spent.
    Non-transient errors propagate immediately and unchanged.
    """
    attempts = max_retries() + 1
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:                     # noqa: BLE001 - re-raised below
            if not is_transient(e):
                raise                              # bad request / auth: fail loudly now
            last = e
            if i < attempts - 1:
                time.sleep(2 ** i)
    raise APIUnavailable(
        f"{what}: {attempts} attempts failed, last error: {last}. "
        f"Halting so the remaining units are not scored as false zeros — "
        f"re-run to resume from the last checkpoint.") from last
