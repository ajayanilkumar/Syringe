"""Tests for Pydantic eval-result validation (deterministic scoring)."""
import pytest

from syringe.eval import (
    AppWorldEvalReport,
    CheckpointRecord,
    JSONLCheckpoint,
    ScoredRecord,
    TauTaskResult,
)


# --- AppWorld eval report validation (the bug that scored everything 0) ---

def test_appworld_report_parses_dict():
    r = AppWorldEvalReport.from_server_output(
        {"success": True, "num_tests": 2, "passes": [{"x": 1}], "failures": []})
    assert r.success and r.num_tests == 2


def test_appworld_report_rejects_string_report():
    # report=True string form must raise loudly, not silently score 0
    with pytest.raises(ValueError, match="STRING report"):
        AppWorldEvalReport.from_server_output("──── formatted report ────")


def test_appworld_report_rejects_missing_success():
    with pytest.raises(Exception):
        AppWorldEvalReport.from_server_output({"num_tests": 2})  # no 'success'


# --- ScoredRecord reward validation ---

def test_scored_record_rejects_nan_reward():
    with pytest.raises(Exception):
        ScoredRecord(condition="syringe", unit_id="t", reward=float("nan"))


def test_scored_record_rejects_out_of_range():
    with pytest.raises(Exception):
        ScoredRecord(condition="syringe", unit_id="t", reward=1.5)


def test_scored_record_accepts_valid():
    r = ScoredRecord(condition="full_history", unit_id="t1", reward=1.0,
                     metrics={"steps": 9})
    assert r.reward == 1.0 and r.metrics["steps"] == 9


# --- TauTaskResult ---

def test_tau_result_passed_property():
    assert TauTaskResult(condition="syringe", task_index=0, reward=1.0).passed
    assert not TauTaskResult(condition="syringe", task_index=1, reward=0.0).passed


# --- checkpoint validates on append ---

def test_checkpoint_append_validates_reward(tmp_path):
    cp = JSONLCheckpoint(str(tmp_path / "ck.jsonl"))
    # a good record persists
    cp.append(CheckpointRecord("syringe", 0, {"reward": 1.0, "steps": 5}))
    assert cp.is_done("syringe", 0)
    # a malformed reward (no error) is rejected
    with pytest.raises(Exception):
        cp.append(CheckpointRecord("syringe", 1, {"reward": float("nan")}))
    # a record carrying an error is exempt (reward is a placeholder)
    cp.append(CheckpointRecord("syringe", 2, {"reward": 0.0}, error="server died"))
    assert cp.is_done("syringe", 2)
