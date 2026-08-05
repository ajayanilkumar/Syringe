"""Bounded API retry with a hard stop (syringe/eval/api_guard.py).

A sustained outage used to be indistinguishable from model failure: the
exception escaped into each runner's per-unit try/except, which scored the
unit 0.0 and continued, so the rest of the budget went on manufacturing false
zeros. The policy here retries a bounded number of times and then halts.
"""
import os

import pytest

from syringe.eval.api_guard import APIUnavailable, call_with_policy, is_transient, max_retries


def _flaky(n_failures, exc=None):
    """Fails n times with a transient error, then succeeds."""
    state = {"calls": 0}

    def fn():
        state["calls"] += 1
        if state["calls"] <= n_failures:
            raise (exc or RuntimeError("503 service unavailable"))
        return "ok"

    return fn, state


def test_succeeds_without_retry_when_healthy(monkeypatch):
    monkeypatch.setenv("SYRINGE_API_MAX_RETRIES", "2")
    fn, st = _flaky(0)
    assert call_with_policy(fn) == "ok"
    assert st["calls"] == 1


def test_retries_transient_then_succeeds(monkeypatch):
    monkeypatch.setenv("SYRINGE_API_MAX_RETRIES", "2")
    fn, st = _flaky(2)                       # fails twice, ok on the 3rd
    assert call_with_policy(fn) == "ok"
    assert st["calls"] == 3                  # 1 initial + 2 retries


def test_halts_after_two_retries(monkeypatch):
    """The requested policy: at most 2 retries, then stop the run."""
    monkeypatch.setenv("SYRINGE_API_MAX_RETRIES", "2")
    fn, st = _flaky(99)
    with pytest.raises(APIUnavailable) as ei:
        call_with_policy(fn, what="unit test")
    assert st["calls"] == 3                  # never more than 3 attempts
    assert "re-run to resume" in str(ei.value)


def test_non_transient_error_is_not_retried(monkeypatch):
    """A bad request or auth failure must fail immediately, not burn retries."""
    monkeypatch.setenv("SYRINGE_API_MAX_RETRIES", "2")
    fn, st = _flaky(99, exc=ValueError("invalid_api_key"))
    with pytest.raises(ValueError):
        call_with_policy(fn)
    assert st["calls"] == 1


def test_retry_budget_is_configurable(monkeypatch):
    monkeypatch.setenv("SYRINGE_API_MAX_RETRIES", "0")
    assert max_retries() == 0
    fn, st = _flaky(99)
    with pytest.raises(APIUnavailable):
        call_with_policy(fn)
    assert st["calls"] == 1                  # no retries at all


def test_transient_classification():
    assert is_transient(RuntimeError("429 rate limit exceeded"))
    assert is_transient(RuntimeError("Connection reset"))
    assert is_transient(RuntimeError("Request timed out"))
    assert not is_transient(RuntimeError("invalid_api_key"))
    assert not is_transient(RuntimeError("model_not_found"))


def test_failed_calls_are_never_charged(monkeypatch):
    """An API error costs nothing, so it must not appear as spend."""
    import tempfile
    from syringe.eval.spend import Meter

    monkeypatch.setenv("SYRINGE_API_MAX_RETRIES", "1")
    m = Meter(os.path.join(tempfile.mkdtemp(), "spend.json"))
    fn, _ = _flaky(99)

    def metered():
        resp = call_with_policy(fn)          # raises before any record()
        m.record("gpt-5.4-nano", getattr(resp, "usage", None))

    with pytest.raises(APIUnavailable):
        metered()
    assert m.calls == 0 and m.usd == 0.0
