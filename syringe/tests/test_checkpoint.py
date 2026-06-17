"""Tests for the resumable JSONL checkpoint."""
from syringe.eval import JSONLCheckpoint, CheckpointRecord


def test_append_and_is_done(tmp_path):
    cp = JSONLCheckpoint(str(tmp_path / "ck.jsonl"))
    assert not cp.is_done("syringe", 3)
    cp.append(CheckpointRecord("syringe", 3, {"reward": 1.0, "steps": 5}))
    assert cp.is_done("syringe", 3)
    assert not cp.is_done("full_history", 3)  # different condition, same task


def test_resume_reloads_done_set(tmp_path):
    path = str(tmp_path / "ck.jsonl")
    cp = JSONLCheckpoint(path)
    cp.append(CheckpointRecord("syringe", 0, {"reward": 0.0, "steps": 8}))
    cp.append(CheckpointRecord("syringe", 1, {"reward": 1.0, "steps": 4}))
    # simulate restart
    cp2 = JSONLCheckpoint(path)
    assert cp2.is_done("syringe", 0)
    assert cp2.is_done("syringe", 1)
    assert cp2.pending("syringe", [0, 1, 2, 3]) == [2, 3]


def test_torn_final_line_is_tolerated(tmp_path):
    path = str(tmp_path / "ck.jsonl")
    cp = JSONLCheckpoint(path)
    cp.append(CheckpointRecord("syringe", 0, {"reward": 1.0}))
    # append a partial/garbage line as if the process died mid-write
    with open(path, "a") as f:
        f.write('{"condition": "syringe", "task_id": "1", "metr')
    cp2 = JSONLCheckpoint(path)
    assert cp2.is_done("syringe", 0)      # good record survives
    assert not cp2.is_done("syringe", 1)  # torn record ignored


def test_summary_aggregates(tmp_path):
    cp = JSONLCheckpoint(str(tmp_path / "ck.jsonl"))
    cp.append(CheckpointRecord("syringe", 0, {"reward": 1.0, "steps": 4, "avg_prompt_tokens": 1000}))
    cp.append(CheckpointRecord("syringe", 1, {"reward": 0.0, "steps": 8, "avg_prompt_tokens": 1200}))
    cp.append(CheckpointRecord("full_history", 0, {"reward": 1.0, "steps": 6, "avg_prompt_tokens": 3000}))
    s = cp.summary()
    assert s["syringe"]["n"] == 2
    assert s["syringe"]["pass@1"] == 0.5
    assert s["syringe"]["avg_prompt_tokens"] == 1100
    assert s["full_history"]["pass@1"] == 1.0
