"""Early-stop red-flag checks (syringe/eval/early_stop.py) — the notebook
guard that aborts a live-API run before it burns its whole budget on a
broken harness/config."""
import os
import tempfile

from syringe.eval.checkpoint import CheckpointRecord, JSONLCheckpoint
from syringe.eval.early_stop import (
    abort_message,
    check_error_rate,
    checkpoint_records_for_condition,
)


def test_too_few_records_never_stops():
    records = [{"error": "boom"}, {"error": "boom"}]  # 2 < default min_n_for_check=3
    result = check_error_rate(records)
    assert result.should_stop is False
    assert result.n_checked == 2


def test_high_error_rate_stops():
    records = [{"error": "boom"}] * 4 + [{"error": None}] * 1   # 4/5 = 80%
    result = check_error_rate(records)
    assert result.should_stop is True
    assert result.error_rate == 0.8
    assert "80%" in result.reason


def test_low_error_rate_does_not_stop():
    records = [{"error": "boom"}] * 1 + [{"error": None}] * 4   # 1/5 = 20%
    result = check_error_rate(records)
    assert result.should_stop is False
    assert result.error_rate == 0.2


def test_threshold_boundary_is_exclusive():
    """Exactly AT the threshold must not stop (uses > not >=) -- a run at
    precisely the configured tolerance is, by definition, tolerated."""
    records = [{"error": "boom"}] * 2 + [{"error": None}] * 3   # exactly 40%
    result = check_error_rate(records, error_rate_threshold=0.4)
    assert result.should_stop is False


def test_custom_min_n_for_check():
    records = [{"error": "boom"}]
    result = check_error_rate(records, min_n_for_check=1)
    assert result.should_stop is True   # 1/1 = 100% > 40%, and min_n=1 allows the check


def test_custom_error_key():
    records = [{"failed": True}] * 4 + [{"failed": False}]
    result = check_error_rate(records, error_key="failed")
    assert result.should_stop is True


def test_checkpoint_records_for_condition_filters_and_orders():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "ckpt.jsonl")
        ck = JSONLCheckpoint(path)
        ck.append(CheckpointRecord("mem0", "t0", {"reward": 1.0}, error=None))
        ck.append(CheckpointRecord("full_history", "t0", {"reward": 0.5}, error=None))
        ck.append(CheckpointRecord("mem0", "t1", {"reward": 0.0}, error="APIError"))
        ck.append(CheckpointRecord("mem0", "t2", {"reward": 0.0}, error="APIError"))

        recs = checkpoint_records_for_condition(ck, "mem0")
        assert len(recs) == 3
        assert [r["error"] for r in recs] == [None, "APIError", "APIError"]


def test_checkpoint_records_windowed():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "ckpt.jsonl")
        ck = JSONLCheckpoint(path)
        for i in range(10):
            ck.append(CheckpointRecord("mem0", f"t{i}", {"reward": 1.0},
                                       error="boom" if i < 8 else None))
        # last 3 records: indices 7,8,9 -> errors [boom, None, None]
        recs = checkpoint_records_for_condition(ck, "mem0", window=3)
        assert len(recs) == 3
        result = check_error_rate(recs)
        assert result.should_stop is False   # 1/3 errored in the trailing window


def test_end_to_end_checkpoint_triggers_stop():
    """Realistic path: append records to a real checkpoint as a run would,
    check after each append, confirm the stop fires at the right point."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "ckpt.jsonl")
        ck = JSONLCheckpoint(path)
        errors = ["APIError", "APIError", "APIError", None, "APIError"]
        stopped_at = None
        for i, err in enumerate(errors):
            ck.append(CheckpointRecord("mem0", f"t{i}", {"reward": 0.0}, error=err))
            recs = checkpoint_records_for_condition(ck, "mem0")
            result = check_error_rate(recs)
            if result.should_stop:
                stopped_at = i
                break
        assert stopped_at == 2   # 3/3 errored -> stops right after the 3rd task


def test_abort_message_is_human_readable():
    result = check_error_rate([{"error": "x"}] * 5)
    msg = abort_message(result, condition="mem0", benchmark="cosql")
    assert "mem0" in msg and "cosql" in msg and result.reason in msg
