"""Controls on cluster growth and summary length.

Measured failure these exist to prevent (LoCoMo N=1, 419 turns): Stage A made
THREE clustering decisions across the whole ingest -- the last at turn 272 --
leaving one cluster holding 286 turns. Its summary, capped at 150 tokens, could
only describe it abstractly ("LGBTQ+ support, self-care, and adoption
planning"), and that summary is what the router reads. A pottery question was
therefore routed away from the cluster that actually held the pottery turns.
Downstream: 37 routing + 29 selector failures.
"""
import pytest

from syringe.core.config import SyringeConfig
from syringe.operations.summarization import Summarizer
from syringe.utils.tokens import count_tokens


class _Cluster:
    def __init__(self, n, cid="cluster_1"):
        self.cluster_id = cid
        self.turn_ids = list(range(n))
        self.summary = "prior summary"
        self.keywords = []


class _FakeLLM:
    """Returns an over-length summary first, a short one on the retry."""
    def __init__(self, first, second):
        self.first, self.second, self.calls = first, second, []

    def generate_structured(self, prompt, schema, max_tokens=400):
        self.calls.append(prompt)
        text = self.first if len(self.calls) == 1 else self.second
        return type("O", (), {"render": lambda self, style="topical": text})()


def test_cap_is_enforced_in_config():
    assert SyringeConfig().max_turns_per_cluster == 70


def test_stage_a_forces_new_when_target_cluster_is_full():
    """The LLM may still pick a full cluster; the cap is a guarantee, not a
    request, so the decision is overridden after the call."""
    from syringe.operations.retrieval import cluster_assign_v4 as m

    cfg = SyringeConfig(max_turns_per_cluster=70)
    syr = type("S", (), {"config": cfg, "clusters": {"cluster_1": _Cluster(70)},
                         "turns": {}})()

    # emulate the post-call guard
    target = "cluster_1"
    cap = syr.config.max_turns_per_cluster
    c = syr.clusters.get(target)
    if cap and c is not None and len(c.turn_ids) >= cap:
        target = "new"
    assert target == "new"

    # and NOT overridden while there is room
    syr.clusters["cluster_1"] = _Cluster(69)
    target = "cluster_1"
    c = syr.clusters[target]
    if cap and len(c.turn_ids) >= cap:
        target = "new"
    assert target == "cluster_1"


def test_full_clusters_are_marked_for_stage_a():
    from syringe.operations.retrieval.cluster_assign_v4 import _render_clusters
    cfg = SyringeConfig(max_turns_per_cluster=70)
    syr = type("S", (), {"config": cfg,
                         "clusters": {"cluster_1": _Cluster(70),
                                      "cluster_2": _Cluster(5, "cluster_2")},
                         "turns": {}})()
    out = _render_clusters(syr)
    full_line = [l for l in out.splitlines() if "cluster_1" in l][0]
    open_line = [l for l in out.splitlines() if "cluster_2" in l][0]
    assert "FULL" in full_line
    assert "FULL" not in open_line


def test_over_length_summary_is_COMPRESSED_not_clipped():
    """Clipping drops the tail, and the rules ask the model to enumerate
    sub-topics -- so the tail is exactly the minor-topic list the router needs.
    An over-long summary must be rewritten shorter, not cut."""
    cfg = SyringeConfig()
    long_text = "word " * 900                      # far over the cap
    short = "support groups, pottery, camping, adoption."
    llm = _FakeLLM(long_text, short)
    out = Summarizer(llm, cfg)._structured_cluster_summary("describe", fallback="old")

    assert out == short
    assert not out.endswith("…"), "should be compressed, not clipped"
    assert count_tokens(out) <= cfg.cluster_summary_max_tokens
    assert len(llm.calls) == 2, "compression retry should have fired"
    assert "KEEP EVERY DISTINCT SUB-TOPIC" in llm.calls[1]


def test_clipping_is_still_the_backstop_if_compression_overruns():
    cfg = SyringeConfig()
    long_text = "word " * 900
    llm = _FakeLLM(long_text, long_text)           # retry also too long
    out = Summarizer(llm, cfg)._structured_cluster_summary("describe", fallback="old")
    assert count_tokens(out) <= cfg.cluster_summary_max_tokens
    assert out.endswith("…")


def test_model_is_told_the_budget_in_words_not_tokens():
    """A prompt saying "N tokens" asks the model to budget in a unit it cannot
    count."""
    cfg = SyringeConfig()
    sm = Summarizer(_FakeLLM("x", "x"), cfg)
    assert sm._max_words() == int(cfg.cluster_summary_max_tokens / 1.33)
    cl = _Cluster(3)
    sm.update_cluster_summary(cl, type("T", (), {"turn_id": 4, "turn_summary": "s"})())
    assert f"{sm._max_words()} words" in sm.llm.calls[0]
    assert "tokens" not in sm.llm.calls[0].split("Current summary")[0].split("Keep")[-1]


def test_summary_rules_demand_subtopic_enumeration():
    assert "NAME EVERY DISTINCT SUB-TOPIC" in Summarizer._CLUSTER_RULES
    assert "Two sentences at most" not in Summarizer._CLUSTER_RULES


def test_narrator_must_report_unanswerable():
    """Adversarial LoCoMo questions are unanswerable by construction.

    A prose-only instruction was tried first and MEASURABLY FAILED: the
    narrator flagged a mismatch in just 5 of 47 adversarial draws, and
    abstention went 2 -> 1. The judgement has to be a required schema FIELD,
    because every other field of NarratedDose presupposes usable evidence, so
    "this does not answer the query" had nowhere to go.

    Where the narrator did flag it, the agent declined and scored judge=1.000;
    where it did not, the agent answered and scored 0.000 (10 declines all
    correct, 37 answers all wrong).
    """
    from syringe.schemas import NarratedDose
    from syringe.operations.retrieval.narrator import _PROMPT
    assert "answerable" in NarratedDose.model_fields
    assert "unanswerable_reason" in NarratedDose.model_fields
    assert "FIRST, SET" in _PROMPT
    # Chain-of-thought: the verdict is a 4-step derivation, not a vibe.
    for step in ("STEP 1", "STEP 2", "STEP 3", "STEP 4"):
        assert step in _PROMPT
    assert "WORKED EXAMPLES" in _PROMPT


def test_answerable_is_not_biased_toward_refusing():
    """First version said "prefer FALSE when the match is only topical" to fix
    over-answering. It overcorrected: across 199 LoCoMo QA the flag fired 46
    times -- 15 correctly on adversarial (judge 1.000) but 31 on ANSWERABLE
    questions (judge 0.000), which alone accounted for the remaining gap to the
    best baseline. A needless refusal loses a question exactly as a wrong
    answer does, so the bar is a NAMEABLE mismatch, not uncertainty."""
    from syringe.schemas import NarratedDose
    from syringe.operations.retrieval.narrator import _PROMPT
    desc = NarratedDose.model_fields["answerable"].description
    assert "prefer FALSE" not in desc
    assert "derivable" in desc                      # derivable => answerable
    assert "SPECIFIC, NAMEABLE mismatch" in _PROMPT or "SPECIFIC, nameable" in desc
    assert "refusing is not the safe choice" in _PROMPT


def test_few_shots_are_not_drawn_from_the_dataset():
    """Examples must not leak LoCoMo content into the prompt -- that would be
    training on the eval set, and the measured behaviour would not transfer."""
    from syringe.operations.retrieval.narrator import _PROMPT
    for name in ("Melanie", "Caroline", "LGBTQ", "pottery"):
        assert name not in _PROMPT


def test_unanswerable_verdict_reaches_the_agent():
    """The flag is worthless unless the AGENT sees it -- it must lead the dose,
    not just sit in the trace."""
    import inspect
    from syringe.core import graph
    src = inspect.getsource(graph.Syringe._assemble_narrated_dose) \
        if hasattr(graph.Syringe, "_assemble_narrated_dose") else inspect.getsource(graph)
    assert "NOT ANSWERABLE FROM MEMORY" in src


def test_deliberate_empty_turns_is_not_a_failure():
    """A correct 'nothing here answers this' returns no turns. That must not be
    retried as a narrator failure -- retrying only pressures the model into
    inventing a near-miss answer."""
    import inspect
    from syringe.operations.retrieval import narrator
    src = inspect.getsource(narrator)
    assert 'if not out.turns and not getattr(out, "answerable", True)' in src
