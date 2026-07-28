"""AAAI harness plumbing: ablation env hook + OpenAI batch helper (offline)."""
import json

import pytest

from syringe import SyringeConfig
from syringe.core.config import apply_env_ablation


def test_ablation_hook_applies_overrides(monkeypatch):
    monkeypatch.setenv("SYRINGE_ABLATION",
                       json.dumps({"enforce_budget": False, "use_narrator": False}))
    cfg = apply_env_ablation(SyringeConfig())
    assert cfg.enforce_budget is False and cfg.use_narrator is False


def test_ablation_hook_noop_when_unset(monkeypatch):
    monkeypatch.delenv("SYRINGE_ABLATION", raising=False)
    cfg = apply_env_ablation(SyringeConfig())
    assert cfg.enforce_budget is True  # untouched defaults


def test_ablation_hook_rejects_unknown_field(monkeypatch):
    monkeypatch.setenv("SYRINGE_ABLATION", json.dumps({"enforce_budgett": False}))
    with pytest.raises(ValueError, match="unknown config field"):
        apply_env_ablation(SyringeConfig())


class _FakeFiles:
    def __init__(self):
        self.uploaded = None

    def create(self, file, purpose):
        self.uploaded = file.read()
        return type("F", (), {"id": "file_1"})()

    def content(self, file_id):
        lines = [json.dumps({
            "custom_id": cid,
            "response": {"body": {"choices": [
                {"message": {"content": f"answer-{cid}"}}]}},
        }) for cid in ("a", "b")]
        return type("C", (), {"text": "\n".join(lines)})()


class _FakeBatches:
    def create(self, **kw):
        return type("B", (), {"id": "batch_1"})()

    def retrieve(self, batch_id):
        return type("B", (), {"status": "completed",
                              "output_file_id": "out_1"})()


class _FakeClient:
    def __init__(self):
        self.files = _FakeFiles()
        self.batches = _FakeBatches()


def test_batch_runner_roundtrip_offline():
    from syringe.llm.openai_batch import OpenAIBatchRunner
    client = _FakeClient()
    runner = OpenAIBatchRunner(model="gpt-5.4-nano", client=client)
    res = runner.run({"a": "judge A", "b": "judge B"}, poll_s=0)
    assert res == {"a": "answer-a", "b": "answer-b"}
    # the uploaded JSONL is one valid chat request per prompt
    lines = [json.loads(x) for x in client.files.uploaded.decode().splitlines()]
    assert [x["custom_id"] for x in lines] == ["a", "b"]
    assert all(x["url"] == "/v1/chat/completions" for x in lines)
    assert lines[0]["body"]["model"] == "gpt-5.4-nano"
