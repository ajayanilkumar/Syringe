"""Tests for the multi-session accumulation axis (strategy §9.4c).

Offline: a fake context manager records what it ingests, fake LLMs make answering
deterministic, so we test the harness mechanics (interleave ordering, cumulative
nesting, checkpoint sweep + resume) without any API calls.
"""
import os
import tempfile

from syringe.eval.convmem.loader import ConvSample, ConvSession, ConvQA
from syringe.eval.convmem.accumulate import (
    _interleave_turns, _stack_turns, run_block, run_accumulation_checkpointed)


def _sample(sid, n_sessions=2, turns_per=2):
    sessions = []
    for s in range(n_sessions):
        turns = [{"role": "user", "content": f"{sid}-s{s}-t{t}"}
                 for t in range(turns_per)]
        sessions.append(ConvSession(session_id=f"{sid}-{s}", turns=turns))
    qa = [ConvQA(question=f"q-{sid}", answer=f"a-{sid}", category="single", qid=f"{sid}-q")]
    return ConvSample(sample_id=sid, sessions=sessions, qa=qa, source="test")


class _RecordingCM:
    """Captures every (role, content) recorded; context() echoes them back."""
    name = "recording"

    def reset(self):
        self.seen = []

    def record(self, role, content, dia_id=None, date=None):
        self.seen.append(content)

    def context(self, query):
        return " | ".join(self.seen)

    def injected_provenance(self):
        return None


class _FakeAgentLLM:
    def generate(self, prompt, max_tokens=256):
        return "some answer"


class _FakeJudge:
    """judge_answer parses strict JSON {"correct": bool}; return a valid verdict.
    Tests assert on harness MECHANICS (n_qa, n_turns, ordering, resume), not on
    accuracy values, so the verdict content is irrelevant here."""
    def generate(self, prompt, max_tokens=64):
        return '{"correct": true}'


# --- interleave vs stack ordering ---------------------------------------- #

def test_interleave_weaves_topics():
    a, b = _sample("A"), _sample("B")
    woven = [c for (_r, c, _d, _dt) in _interleave_turns([a, b])]
    # session 0 of A then session 0 of B then session 1 of A then session 1 of B
    assert woven == ["A-s0-t0", "A-s0-t1", "B-s0-t0", "B-s0-t1",
                     "A-s1-t0", "A-s1-t1", "B-s1-t0", "B-s1-t1"]
    # topics genuinely interleave: a B turn sits between A's two sessions
    assert woven.index("B-s0-t0") < woven.index("A-s1-t0")


def test_stack_keeps_samples_contiguous():
    a, b = _sample("A"), _sample("B")
    stacked = [c for (_r, c, _d, _dt) in _stack_turns([a, b])]
    # all of A precedes all of B (no weaving)
    assert max(i for i, c in enumerate(stacked) if c.startswith("A")) < \
           min(i for i, c in enumerate(stacked) if c.startswith("B"))


def test_interleave_drops_empty_turns():
    s = _sample("A")
    s.sessions[0].turns.append({"role": "user", "content": "   "})
    woven = [c for (_r, c, _d, _dt) in _interleave_turns([s])]
    assert all(c.strip() for c in woven)


# --- block ingests all N samples (probe-after-accumulate) ------------------ #

def test_run_block_ingests_all_samples_but_probes_fixed_set():
    samples = [_sample("A"), _sample("B"), _sample("C")]
    cm = _RecordingCM()
    m = run_block(samples, _FakeAgentLLM(), _FakeJudge(), cm, mode="interleave")
    assert m["n_accumulated"] == 3
    # ALL samples are INGESTED (interference is real)...
    assert any("A-" in c for c in cm.seen)
    assert any("C-" in c for c in cm.seen)
    # ...but only the FIRST sample's QA is PROBED (fixed probe set), so the
    # question set doesn't grow with N. A has 1 QA.
    assert m["n_qa"] == 1
    assert m["n_probe_samples"] == 1


def test_n_probe_samples_widens_probe_set():
    samples = [_sample("A"), _sample("B"), _sample("C")]
    m = run_block(samples, _FakeAgentLLM(), _FakeJudge(), _RecordingCM(),
                  n_probe_samples=2)
    assert m["n_qa"] == 2             # A's + B's QA (1 each)


def test_max_turns_caps_ingestion_but_keeps_qa_and_N_axis():
    from syringe.eval.convmem.accumulate import _truncate_sample, _interleave_turns
    # sample with 4 sessions x 3 turns = 12 turns; cap at 5
    s = _sample("A", n_sessions=4, turns_per=3)
    t = _truncate_sample(s, max_turns=5)
    n_turns = sum(len(se.turns) for se in t.sessions)
    assert n_turns == 5                      # capped
    assert t.qa == s.qa                      # QA preserved (still probed)
    # N-axis preserved: total ingested grows with N even under the cap
    samples = [_sample(c, n_sessions=4, turns_per=3) for c in "ABC"]
    capped = [_truncate_sample(x, 5) for x in samples]
    assert len(_interleave_turns(capped[:1])) == 5
    assert len(_interleave_turns(capped[:3])) == 15   # grows with N


def test_run_block_max_turns_bounds_ingestion():
    samples = [_sample(c, n_sessions=10, turns_per=3) for c in "ABCDE"]  # 30 turns each
    cm = _RecordingCM()
    run_block(samples, _FakeAgentLLM(), _FakeJudge(), cm,
              mode="interleave", max_turns=8)
    # each of 5 samples capped to 8 -> <= 40 recorded (vs 150 uncapped)
    assert len(cm.seen) <= 40


def test_max_qa_caps_probe_set():
    s = _sample("A", n_sessions=1)
    s.qa = [ConvQA(question=f"q{i}", answer=f"a{i}", qid=f"A-{i}") for i in range(5)]
    m = run_block([s], _FakeAgentLLM(), _FakeJudge(), _RecordingCM(), max_qa=2)
    assert m["n_qa"] == 2


# --- cumulative nesting: N grows, earlier turns remain --------------------- #

def test_checkpoint_sweep_is_cumulative_and_nested():
    samples = [_sample(chr(ord("A") + i)) for i in range(4)]  # A..D
    with tempfile.TemporaryDirectory() as d:
        from syringe.eval.checkpoint import JSONLCheckpoint
        cp = JSONLCheckpoint(os.path.join(d, "acc.jsonl"))
        run_accumulation_checkpointed(
            cp, {"recording": _RecordingCM},
            samples, _FakeAgentLLM(), _FakeJudge(),
            n_grid=[1, 2, 4], mode="interleave", progress=False)
        recs = {r.task_id: r.metrics for r in cp.records()}
        assert set(recs) == {"interleave_N1", "interleave_N2", "interleave_N4"}
        # FIXED probe set: n_qa is CONSTANT across N (the curve isolates
        # interference, not question count). Default probes sample A's 1 QA.
        assert recs["interleave_N1"]["n_qa"] == 1
        assert recs["interleave_N2"]["n_qa"] == 1
        assert recs["interleave_N4"]["n_qa"] == 1
        # but more samples ARE ingested -> more turns of interference
        assert recs["interleave_N4"]["n_turns"] > recs["interleave_N1"]["n_turns"]


def test_checkpoint_sweep_resumes():
    samples = [_sample("A"), _sample("B")]
    with tempfile.TemporaryDirectory() as d:
        from syringe.eval.checkpoint import JSONLCheckpoint
        path = os.path.join(d, "acc.jsonl")
        cp = JSONLCheckpoint(path)
        run_accumulation_checkpointed(
            cp, {"recording": _RecordingCM}, samples,
            _FakeAgentLLM(), _FakeJudge(), n_grid=[1, 2], progress=False)
        n_first = len(cp.records())
        # re-open + re-run: everything already done, no new records
        cp2 = JSONLCheckpoint(path)
        run_accumulation_checkpointed(
            cp2, {"recording": _RecordingCM}, samples,
            _FakeAgentLLM(), _FakeJudge(), n_grid=[1, 2], progress=False)
        assert len(cp2.records()) == n_first


def test_n_grid_clamped_to_available_samples():
    samples = [_sample("A"), _sample("B")]
    with tempfile.TemporaryDirectory() as d:
        from syringe.eval.checkpoint import JSONLCheckpoint
        cp = JSONLCheckpoint(os.path.join(d, "acc.jsonl"))
        run_accumulation_checkpointed(
            cp, {"recording": _RecordingCM}, samples,
            _FakeAgentLLM(), _FakeJudge(), n_grid=[1, 5, 10], progress=False)
        # N=5,10 exceed 2 samples -> clamped away; only N=1 survives
        assert {r.task_id for r in cp.records()} == {"interleave_N1"}


def test_session_date_is_stamped_into_content():
    """LoCoMo answers are temporal (computed from per-session timestamps). The date
    must reach memory via content, or every condition is capped on 'when' questions."""
    from syringe.eval.convmem.accumulate import _interleave_turns, _stack_turns
    from syringe.eval.convmem.loader import ConvSample, ConvSession
    sess = ConvSession(session_id="s0",
                       turns=[{"role": "user", "content": "I went yesterday"}],
                       timestamp="8 May, 2023")
    sample = ConvSample(sample_id="A", sessions=[sess],
                        qa=[], source="test")
    for fn in (_interleave_turns, _stack_turns):
        turns = fn([sample])
        # Date stamped inline on EVERY turn (selective retrieval may surface a
        # later evidence turn without the session head) — and the dia_id/date
        # travel alongside as the 3rd/4th tuple fields for provenance scoring.
        assert turns and "[8 May, 2023]" in turns[0][1]
        assert "I went yesterday" in turns[0][1]
        assert turns[0][3] == "8 May, 2023"


def test_run_block_computes_recall_against_ingestible_evidence():
    """Axis 2: recall@k must be present in accumulate metrics, and a full-context CM
    (injects everything ingested) must score recall 1.0 — proving the metric measures
    retrieval failure, not the harness's max_turns truncation."""
    from syringe.eval.convmem.loader import ConvSample, ConvSession, ConvQA

    class FullCM:
        name = "full"
        def reset(self): self.seen = []
        def record(self, role, content, dia_id=None, date=None):
            self.seen.append(content)
        def context(self, q): return " ".join(self.seen)
        def injected_provenance(self): return None

    # two sessions, each with a dia_id; QA evidence points at session s1
    s0 = ConvSession(session_id="s0", timestamp="1 May 2023",
                     turns=[{"role": "user", "content": "alpha turn here",
                             "dia_id": "D1:0"}])
    s1 = ConvSession(session_id="s1", timestamp="2 May 2023",
                     turns=[{"role": "user", "content": "beta evidence turn",
                             "dia_id": "D1:1"}])
    qa = ConvQA(question="q", answer="a", category="single", qid="A-q",
                evidence=["D1:1"])
    sample = ConvSample(sample_id="A", sessions=[s0, s1], qa=[qa], source="test")
    m = run_block([sample], _FakeAgentLLM(), _FakeJudge(), FullCM(), mode="interleave")
    assert m["recall_at_k"] == 1.0          # full context retrieves all ingested evidence
    assert m["n_qa_recall"] == 1            # the one QA had gold evidence
