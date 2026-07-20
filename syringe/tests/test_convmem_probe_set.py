"""Accumulation-sweep probe-set invariant: the SAME questions must be scored
at every N in the grid, so the curve isolates interference (not question-count
growth). Regression coverage for a real measurement-validity bug: LME samples
carry exactly 1 QA each, so n_probe_samples=1 (LoCoMo's correct default)
silently caps every LME run at n=1 regardless of --max-qa/--n-grid, and a
per-N-varying n_probe_samples partly measures a growing question set instead
of growing interference.
"""
from syringe.eval.convmem.accumulate import run_accumulation_checkpointed
from syringe.eval.convmem.loader import ConvQA, ConvSample, ConvSession
from syringe.eval.convmem.agent import ConvContextManager
from syringe.eval.checkpoint import JSONLCheckpoint


def _sample(i: int, n_qa: int = 1) -> ConvSample:
    sess = ConvSession(session_id=f"s{i}",
                       turns=[{"role": "user", "content": f"turn from sample {i}"}])
    qa = [ConvQA(question=f"q{i}_{j}", answer=f"a{i}_{j}", qid=f"{i}_{j}")
          for j in range(n_qa)]
    return ConvSample(sample_id=f"sample{i}", sessions=[sess], qa=qa, source="test")


class _RecordingContext(ConvContextManager):
    """No-op memory: records exactly which questions run_block asked it."""

    def __init__(self):
        self.asked: list = []

    def reset(self):
        self.asked = []

    def record(self, role, content, dia_id=None, date=None):
        pass

    def context(self, query):
        self.asked.append(query)
        return ""

    def injected_provenance(self):
        return None


class _StubLLM:
    def generate(self, prompt, max_tokens=None):
        return "I don't know."

    def generate_structured(self, prompt, schema, max_tokens=None):
        raise NotImplementedError  # forces the plain-text fallback path


def _run(samples, n_grid, n_probe_samples, tmp_path):
    ctxs = {}

    def factory():
        c = _RecordingContext()
        ctxs.setdefault("last", []).append(c)
        return c

    ckpt = JSONLCheckpoint(str(tmp_path / "ckpt.jsonl"))
    run_accumulation_checkpointed(
        ckpt, {"test_cond": factory}, samples, _StubLLM(), _StubLLM(),
        n_grid=n_grid, mode="interleave", n_probe_samples=n_probe_samples,
        max_qa=None, max_turns=None, progress=False)
    # one _RecordingContext instance per N point, in n_grid order
    return ctxs["last"]


def test_lme_shaped_samples_probe_set_identical_at_every_n(tmp_path):
    """1-QA-per-sample data (LME's shape): probe set must be IDENTICAL text
    at every N once n_probe_samples is sized correctly (min(n_grid))."""
    samples = [_sample(i, n_qa=1) for i in range(6)]
    contexts = _run(samples, n_grid=[1, 3, 6], n_probe_samples=1, tmp_path=tmp_path)
    questions_per_n = [set(c.asked) for c in contexts]
    assert questions_per_n[0] == questions_per_n[1] == questions_per_n[2]
    assert questions_per_n[0] == {"q0_0"}   # exactly the first sample's QA


def test_oversized_n_probe_samples_clamps_and_stays_identical(tmp_path):
    """The bug this fix targets: passing n_probe_samples > min(n_grid) (e.g.
    naively sizing it off len(samples)==max(n_grid)) must NOT let the probe
    set grow with N — accumulate.py must clamp to min(n_grid)."""
    samples = [_sample(i, n_qa=1) for i in range(6)]
    contexts = _run(samples, n_grid=[1, 3, 6], n_probe_samples=6, tmp_path=tmp_path)
    questions_per_n = [set(c.asked) for c in contexts]
    # Without the clamp, N=1 would ask samples[:6] truncated to 1 -> {"q0_0"},
    # N=3 -> {"q0_0","q1_0","q2_0"}, N=6 -> all 6: a GROWING probe set, which
    # is exactly the confound the design forbids.
    assert questions_per_n[0] == questions_per_n[1] == questions_per_n[2]
    assert len(questions_per_n[0]) == 1   # clamped to min(n_grid)=1, not 6


def test_locomo_shaped_samples_unaffected_by_lme_fix(tmp_path):
    """~200-QA-per-sample data (LoCoMo's shape): n_probe_samples=1 is correct
    and untouched by the LME-oriented default change in run_convmem_local.py
    (this test exercises accumulate.py directly, provider-agnostic)."""
    samples = [_sample(i, n_qa=4) for i in range(3)]
    contexts = _run(samples, n_grid=[1, 2, 3], n_probe_samples=1, tmp_path=tmp_path)
    questions_per_n = [set(c.asked) for c in contexts]
    assert questions_per_n[0] == questions_per_n[1] == questions_per_n[2]
    assert questions_per_n[0] == {"q0_0", "q0_1", "q0_2", "q0_3"}
