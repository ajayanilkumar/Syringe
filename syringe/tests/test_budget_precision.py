"""Budget-as-precision: the dose is filled in relevance order until
context_budget is spent (deterministic trim, recent-k exempt), completeness is
gated on dose fill, Stage A writes the turn summary, Stage B skips singletons,
and cluster summaries are structured."""
import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM
from syringe.schemas import ClusterSummary
from syringe.utils.tokens import count_tokens


def _graph(**cfg_overrides):
    # These tests isolate the BUDGET stage, so every other narrowing stage is
    # neutralised: adjacency/link expansion (which would add turns) and the Tier-2
    # precision gate (which would cap them at turn_select_top_k before the budget
    # ever runs). Without turn_select_top_k=0 these assert on the gate's output
    # rather than the trim's.
    cfg = dict(generate_summaries=False, cluster_threshold=0.3,
               always_include_recent_k=1, adjacency_expand_k=0,
               reference_expand=False, turn_select_top_k=0,
               # The narrator OWNS the budget when it runs -- _budget_trim is
               # bypassed entirely. These tests are about the deterministic trim,
               # so narration is off here; A5 §6 covers the narrator's own
               # token contract.
               use_narrator=False)
    cfg.update(cfg_overrides)
    return Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                   SyringeConfig(**cfg), retrieval_llm=StubRetrievalLLM())


def _fill(sg, n=10):
    for i in range(n):
        sg.inject(f"analyze the quarterly revenue metric number {i} across all "
                  f"regional markets with detailed breakdowns of segment {i} "
                  f"performance including channel {i} distribution figures",
                  agent_response=f"revenue metric {i} computed: {i * 1000} units")


def test_budget_trim_caps_dose_tokens():
    sg = _graph(context_budget=120, budget_min_keep=1)
    _fill(sg)
    dose = sg.draw("compare that revenue from the earlier analysis")
    # The stub selects ALL candidate turns; without the trim the dose would
    # carry every turn (~10x the budget). With it, tokens stay near budget
    # (recent-k exempt + at most one min_keep overshoot as slack).
    recent_slack = 80
    assert dose.total_tokens <= 120 + recent_slack
    assert 0 < len(dose.referenced_turn_ids) < len(sg.turns)
    mem = dose.metadata["memory"]
    assert "budget_trim" in mem.cascade_trace


def test_budget_trim_keeps_most_relevant_first():
    sg = _graph(context_budget=150, budget_min_keep=1)
    _fill(sg)
    dose = sg.draw("compare that revenue from the earlier analysis")
    mem = dose.metadata["memory"]
    # Kept non-recent items must be a prefix of the relevance-ranked recall set
    # (route_trace.scored_turns records the full pre-trim ranking).
    recent_id = max(sg.turns)
    ranked = [st.turn_id for st in mem.route_trace.scored_turns
              if st.turn_id != recent_id]
    kept = [it.source_turn_id for it in mem.items
            if it.kind != "artifact_fragment" and it.source_turn_id != recent_id]
    assert kept == ranked[: len(kept)]


def test_enforce_budget_off_keeps_everything():
    sg = _graph(context_budget=120, enforce_budget=False)
    _fill(sg)
    dose = sg.draw("compare that revenue from the earlier analysis")
    # Ablation arm: stub selects all -> everything renders, budget ignored.
    assert len(dose.referenced_turn_ids) == len(sg.turns)
    assert dose.total_tokens > 120


def test_min_keep_floor_survives_tiny_budget():
    sg = _graph(context_budget=1, budget_min_keep=2)
    _fill(sg, n=6)
    dose = sg.draw("compare that revenue from the earlier analysis")
    # recent-k (1) is exempt and min_keep (2) non-recent items are forced in.
    assert len(dose.referenced_turn_ids) >= 3


def test_completeness_skipped_when_dose_full():
    # completeness_check is OFF by default now; this test is ABOUT that stage.
    sg = _graph(context_budget=200, completeness_trigger_ratio=0.5,
                completeness_check=True)
    _fill(sg)
    dose = sg.draw("compare that revenue from the earlier analysis")
    mem = dose.metadata["memory"]
    # Stub selects all 10 long turns -> assembled memory far exceeds 50% of 200.
    assert mem.cascade_trace.get("completeness_check", "").startswith("skipped")


def test_completeness_runs_when_dose_small():
    # turn_shortlist_cap=2 leaves one turn out of the selector's view, so the
    # completeness pass has a real candidate; the huge budget keeps the gate open.
    sg = _graph(context_budget=100_000, completeness_trigger_ratio=0.5,
                always_include_recent_k=0, turn_shortlist_cap=2,
                completeness_check=True)   # OFF by default; this test is about it
    _fill(sg, n=4)
    dose = sg.draw("compare that revenue from the earlier analysis")
    mem = dose.metadata["memory"]
    # Tiny fill relative to a huge budget -> the gate lets completeness run
    # (stub answers complete=True, so the trace is the stub's reasoning).
    assert mem.cascade_trace.get("completeness_check") == "stub"


class _StageASummaryLLM(StubRetrievalLLM):
    """Stub whose Stage A decision carries a summary (like the real model)."""

    def generate_structured(self, prompt, schema, max_tokens=1024):
        out = super().generate_structured(prompt, schema, max_tokens=max_tokens)
        if schema.__name__ == "StageADecision":
            out.summary = "STAGE A WROTE THIS SUMMARY"
        return out


def test_stage_a_summary_becomes_turn_summary():
    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=True, cluster_threshold=0.3),
                 retrieval_llm=_StageASummaryLLM())
    turn = sg.inject("load the sales table", agent_response="loaded 42 rows")
    assert turn.turn_summary == "STAGE A WROTE THIS SUMMARY"


def test_stage_a_empty_summary_falls_back_to_summarizer():
    # Plain stub returns summary="" from Stage A; the summarizer fallback then
    # runs (stub generate() -> "" -> guard returns the raw utterance).
    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=True, cluster_threshold=0.3),
                 retrieval_llm=StubRetrievalLLM())
    turn = sg.inject("load the sales table", agent_response="loaded")
    assert turn.turn_summary  # never empty
    assert "load the sales table" in turn.turn_summary


def test_singleton_cluster_summary_is_turn_summary():
    sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                 SyringeConfig(generate_summaries=True, cluster_threshold=0.3),
                 retrieval_llm=_StageASummaryLLM())
    turn = sg.inject("load the sales table", agent_response="loaded 42 rows")
    cluster = sg.clusters[turn.cluster_id]
    assert len(cluster.turn_ids) == 1
    # No Stage B LLM call for a singleton: the turn's summary IS the summary.
    assert cluster.summary == turn.turn_summary


def test_cluster_summary_render_omits_empty_fields():
    cs = ClusterSummary(topic="Sales analysis", state="42 rows loaded from sales.",
                        entities=["sales"], key_data=["42 rows"])
    text = cs.render()
    assert "Sales analysis" in text and "42 rows" in text
    assert "open:" not in text          # empty field never rendered
    assert "absent" not in text.lower()  # no meta-commentary by construction


def test_structured_cluster_summary_degrades_to_previous():
    from syringe.operations.summarization import Summarizer

    class _Boom:
        def generate_structured(self, *a, **k):
            raise RuntimeError("model down")

    s = Summarizer(_Boom(), SyringeConfig())
    out = s._structured_cluster_summary("prompt", fallback="previous summary")
    assert out == "previous summary"
