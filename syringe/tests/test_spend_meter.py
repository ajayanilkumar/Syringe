"""Cost accounting for eval runs (syringe/eval/spend.py).

The pricing table drives a hard kill-switch, so a wrong number is expensive in
both directions: too high silently overspends, too low aborts a run that had
budget left. Commit 45f02cb shipped exactly that bug (prices 4x too cheap =>
cap 4x too permissive AND every reported figure understated), so the formula
and the table are pinned here.
"""
import json
import os
import tempfile

import pytest

from syringe.eval.spend import PRICES, BudgetExceeded, Meter


class _Usage:
    def __init__(self, prompt, completion):
        self.prompt_tokens = prompt
        self.completion_tokens = completion


def _meter(cap=None, path=None):
    return Meter(path or os.path.join(tempfile.mkdtemp(), "spend.json"), cap=cap)


def test_formula_matches_worked_example():
    """(prompt/1M * in_price) + (completion/1M * out_price).

    Uses the canonical GPT-4o worked example ($2.50/$10.00 per 1M, 1500 prompt
    + 500 completion => $0.00875) rather than one of our own models, so the
    arithmetic is checked independently of the table under test.
    """
    m = _meter()
    m.by_model["_example"] = {"in": 1500, "out": 500, "calls": 1}
    from syringe.eval import spend as spend_mod
    spend_mod.PRICES["_example"] = (2.50, 10.00)
    try:
        assert m.usd == pytest.approx(0.00875)
        # and the two halves independently
        assert 1500 / 1e6 * 2.50 == pytest.approx(0.00375)
        assert 500 / 1e6 * 10.00 == pytest.approx(0.00500)
    finally:
        spend_mod.PRICES.pop("_example", None)


def test_pricing_table_is_the_corrected_one():
    """Regression guard for 45f02cb. These are USD per 1M (input, output)."""
    assert PRICES["gpt-5.4-nano"] == (0.20, 1.25)
    assert PRICES["gpt-5.4-mini"] == (0.75, 4.50)
    assert PRICES["gpt-4o-mini"] == (0.15, 0.60)


def test_records_usage_from_the_api_object():
    m = _meter()
    m.record("gpt-5.4-nano", _Usage(150, 250))       # the shape OpenAI returns
    assert m.calls == 1
    assert m.by_model["gpt-5.4-nano"] == {"in": 150, "out": 250, "calls": 1}
    assert m.usd == pytest.approx(150 / 1e6 * 0.20 + 250 / 1e6 * 1.25)


def test_mixed_models_are_priced_separately():
    """A campaign spans tiers; each must bill at its own rate, not a blend."""
    m = _meter()
    m.record("gpt-5.4-nano", _Usage(1_000_000, 0))   # $0.20
    m.record("gpt-5.4-mini", _Usage(1_000_000, 0))   # $0.75
    assert m.usd == pytest.approx(0.95)


def test_none_usage_is_ignored():
    """Some responses carry no usage; that must not count as a zero-cost call."""
    m = _meter()
    m.record("gpt-5.4-nano", None)
    assert m.calls == 0 and m.usd == 0.0


def test_cap_raises_once_crossed():
    m = _meter(cap=0.01)
    m.record("gpt-5.4-nano", _Usage(10_000, 2_000))  # $0.0045
    m.record("gpt-5.4-nano", _Usage(10_000, 2_000))  # $0.0090
    with pytest.raises(BudgetExceeded):
        m.record("gpt-5.4-nano", _Usage(10_000, 2_000))   # $0.0135 > cap


def test_spend_over_cap_is_still_persisted():
    """The aborting call must be on disk, or a resume under-counts prior spend."""
    path = os.path.join(tempfile.mkdtemp(), "spend.json")
    m = Meter(path, cap=0.001)
    with pytest.raises(BudgetExceeded):
        m.record("gpt-5.4-nano", _Usage(10_000, 2_000))
    saved = json.load(open(path))
    assert saved["calls"] == 1
    assert saved["usd"] == pytest.approx(0.0045)


def test_resume_carries_prior_spend_forward():
    """A new Meter over an existing tally continues it — an interrupted run
    must not silently reset its budget to zero on resume."""
    path = os.path.join(tempfile.mkdtemp(), "spend.json")
    m1 = Meter(path)
    m1.record("gpt-5.4-nano", _Usage(1_000_000, 0))
    m2 = Meter(path)
    assert m2.usd == pytest.approx(0.20)
    assert m2.calls == 1
    m2.record("gpt-5.4-nano", _Usage(1_000_000, 0))
    assert m2.usd == pytest.approx(0.40)


def test_torn_tally_does_not_block_a_resume():
    path = os.path.join(tempfile.mkdtemp(), "spend.json")
    with open(path, "w") as f:
        f.write('{"usd": 1.0, "calls":')      # truncated by a hard crash
    m = Meter(path)                            # must not raise
    assert m.usd == 0.0


# --------------------------------------------------------------------------
# Resume semantics: a FAILED unit must be retried, not treated as finished.
# Regression test for a bug found by the rerun_v2 smoke: a block that tripped
# the spend cap was recorded with a placeholder 0.0, and because the resume
# predicate was is_done() (which is true for errored records too) the next run
# skipped it -- permanently reporting 0.0 for a block that never ran.
# --------------------------------------------------------------------------

def test_failed_unit_is_not_complete_and_is_retried():
    from syringe.eval.checkpoint import CheckpointRecord, JSONLCheckpoint
    path = os.path.join(tempfile.mkdtemp(), "ckpt.jsonl")
    cp = JSONLCheckpoint(path)
    cp.append(CheckpointRecord("syringe", "N1", metrics={"reward": 0.0},
                               error="spend cap"))
    assert cp.is_done("syringe", "N1")          # it WAS recorded
    assert not cp.is_complete("syringe", "N1")  # but it did not succeed
    assert cp.failed("syringe", "N1")
    assert cp.pending("syringe", ["N1", "N3"]) == ["N1", "N3"]


def test_successful_retry_supersedes_the_failed_record():
    from syringe.eval.checkpoint import CheckpointRecord, JSONLCheckpoint
    path = os.path.join(tempfile.mkdtemp(), "ckpt.jsonl")
    cp = JSONLCheckpoint(path)
    cp.append(CheckpointRecord("syringe", "N1", metrics={"reward": 0.0},
                               error="spend cap"))
    cp.append(CheckpointRecord("syringe", "N1", metrics={"reward": 0.9, "f1": 0.64}))
    assert cp.is_complete("syringe", "N1")
    assert not cp.failed("syringe", "N1")
    # and re-reading from disk keeps the SUCCESS, not the earlier failure
    fresh = JSONLCheckpoint(path)
    assert fresh.is_complete("syringe", "N1")
    assert fresh.records()[0].metrics["f1"] == 0.64


def test_completed_unit_is_skipped():
    from syringe.eval.checkpoint import CheckpointRecord, JSONLCheckpoint
    path = os.path.join(tempfile.mkdtemp(), "ckpt.jsonl")
    cp = JSONLCheckpoint(path)
    cp.append(CheckpointRecord("syringe", "N1", metrics={"reward": 1.0}))
    assert cp.pending("syringe", ["N1", "N3"]) == ["N3"]
