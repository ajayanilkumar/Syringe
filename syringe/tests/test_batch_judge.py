"""Tests for batch judging (offline: a fake batch client, no API).

Verifies batch_judge (1) matches sync judge_answer verdicts, (2) scores empty
predictions 0.0 without a call, (3) preserves order, (4) reuses the shared
prompt/parser so sync and batch can never drift.
"""
from syringe.eval.convmem.score import (
    batch_judge, judge_answer, judge_prompt, parse_verdict)


class _FakeBatchClient:
    """Echoes a verdict per prompt by reading the PREDICTED ANSWER line: a pred
    containing 'RIGHT' -> correct, else incorrect. Records call count."""
    def __init__(self):
        self.calls = 0

    def generate_many(self, prompts, max_tokens=200, progress=False):
        self.calls += 1
        out = []
        for p in prompts:
            correct = "RIGHT" in p
            out.append('{"correct": %s, "reasoning": "x"}' % ("true" if correct else "false"))
        return out


class _SyncFromBatch:
    """Adapt the fake batch client to the sync judge_llm.generate() surface, so we
    can prove sync and batch produce identical verdicts on the same inputs."""
    def __init__(self, batch):
        self._b = batch

    def generate(self, prompt, max_tokens=200):
        return self._b.generate_many([prompt])[0]


def test_parse_verdict():
    assert parse_verdict('{"correct": true}') == 1.0
    assert parse_verdict('{"correct": false}') == 0.0
    assert parse_verdict("no json here") is None


def test_batch_judge_matches_sync():
    triples = [
        ("q1", "gold1", "RIGHT answer"),
        ("q2", "gold2", "wrong answer"),
        ("q3", "gold3", "another RIGHT one"),
    ]
    batch = _FakeBatchClient()
    batch_scores = batch_judge(triples, batch)

    sync_llm = _SyncFromBatch(_FakeBatchClient())
    sync_scores = [judge_answer(q, g, p, sync_llm) for q, g, p in triples]

    assert batch_scores == sync_scores == [1.0, 0.0, 1.0]


def test_batch_judge_empty_pred_scores_zero_without_call():
    triples = [("q1", "g1", ""), ("q2", "g2", "RIGHT")]
    batch = _FakeBatchClient()
    scores = batch_judge(triples, batch)
    assert scores == [0.0, 1.0]
    # only ONE batch call issued (the empty pred shortcut never hit the client)
    assert batch.calls == 1


def test_batch_judge_preserves_order():
    # interleave empties so a naive impl would misalign
    triples = [("q%d" % i, "g", "RIGHT" if i % 2 else "") for i in range(6)]
    scores = batch_judge(triples, _FakeBatchClient())
    assert scores == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]


def test_batch_judge_all_empty_makes_no_call():
    batch = _FakeBatchClient()
    scores = batch_judge([("q", "g", ""), ("q2", "g2", "  ")], batch)
    assert scores == [0.0, 0.0]
    assert batch.calls == 0


def test_shared_prompt_used():
    # judge_prompt is the single source of truth for both paths
    p = judge_prompt("question", "gold", "pred")
    assert "question" in p and "gold" in p and "pred" in p
