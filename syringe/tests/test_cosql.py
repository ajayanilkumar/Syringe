"""Tests for the CoSQL integration (offline: no LLM, uses the local dataset).

Gated on COSQL_DIR pointing at a downloaded cosql_dataset. The user's known
local path is used as a fallback so these run in this environment.
"""
import os

import pytest

from syringe.core.types import ArtifactType
from syringe.embeddings import HashingEmbeddingModel
from syringe.eval.cosql.agent import (
    AMemCoSQLContext,
    FullHistoryCoSQLContext,
    RecentHistoryCoSQLContext,
    SQLAction,
    SlidingWindowCoSQLContext,
    SyringeCoSQLContext,
    ZepCoSQLContext,
    extract_sql,
    next_sql,
)
from syringe.eval.cosql.protocol import CoSQLProtocol
from syringe.llm import StubRetrievalLLM

_FALLBACK = "/Users/anilrao/Documents/GitHub/GRASP/dataset_generation/cosql_dataset"
_COSQL = os.getenv("COSQL_DIR") or (_FALLBACK if os.path.isdir(_FALLBACK) else None)
_has = pytest.mark.skipif(_COSQL is None, reason="CoSQL dataset not available")


# --- pure-Python units (no dataset) ---

def test_extract_sql_from_fence():
    assert extract_sql("here:\n```sql\nSELECT 1\n```").lower() == "select 1"


def test_extract_sql_strips_prose():
    assert extract_sql("Sure! SELECT a FROM t;").lower() == "select a from t"


def test_sql_action_schema():
    assert SQLAction(sql="SELECT 1").sql == "SELECT 1"


class _StructSQL:
    """Simulates Gemini structured output returning a SQLAction."""
    def __init__(self, sql): self._sql = sql
    def generate(self, p, max_tokens=512): return "prose, no sql block"
    def generate_structured(self, p, schema, max_tokens=512):
        return schema(sql=self._sql)


def test_next_sql_prefers_structured():
    assert next_sql(_StructSQL("SELECT count(*) FROM cars"), "q") == "SELECT count(*) FROM cars"


class _TextSQL:
    def generate(self, p, max_tokens=512): return "```sql\nSELECT 2\n```"
    def generate_structured(self, p, schema, max_tokens=512):
        raise RuntimeError("no structured support")


def test_next_sql_falls_back_to_text():
    assert next_sql(_TextSQL(), "q") == "SELECT 2"


def test_protocol_artifact_and_entities():
    p = CoSQLProtocol()
    art = p.extract_artifact("sql_executor",
                             {"sql": "SELECT FullName FROM car_makers"},
                             [("Toyota",), ("Ford",)], turn_id=0)
    assert art.artifact_type == ArtifactType.SQL_QUERY
    assert art.row_count == 2
    ents = p.extract_entities("which makers produce the most models")
    assert "makers" in ents and "models" in ents


def test_amem_cosql_context_importable_and_named():
    """A-Mem adapter follows the CoSQLContext contract (reset/context/record)
    and is exported. Construction is cheap (no A-Mem import until reset()) --
    matches test_convmem.py's AMemConvContext precedent."""
    cm = AMemCoSQLContext()
    assert cm.name == "amem"
    assert hasattr(cm, "reset") and hasattr(cm, "context") and hasattr(cm, "record")


def test_zep_cosql_context_importable_and_named():
    """Zep/Graphiti adapter follows the CoSQLContext contract and is
    exported. Added for cross-table consistency with B3/tau2's 9-baseline
    set. Construction is cheap (no graphiti_core/kuzu import until
    reset())."""
    cm = ZepCoSQLContext()
    assert cm.name == "zep"
    assert hasattr(cm, "reset") and hasattr(cm, "context") and hasattr(cm, "record")


def test_syringe_cosql_context_stores_turns():
    cm = SyringeCoSQLContext(HashingEmbeddingModel(dim=128))
    cm.reset("car_1", None)
    cm.record("how many makers?", "SELECT count(*) FROM car_makers", [(22,)])
    ctx = cm.context("which is biggest?")
    assert isinstance(ctx, str)
    assert len(cm.sg.artifacts) == 1


# --- referenced_turn_indices (recall@k on CoSQL-Long callbacks) ---

def test_full_history_references_every_prior_turn():
    cm = FullHistoryCoSQLContext()
    cm.reset("car_1", None)
    for i in range(4):
        cm.record(f"q{i}", f"SELECT {i}", [])
    cm.context("q4")  # 4 prior turns recorded so far
    assert cm.referenced_turn_indices("q4") == [0, 1, 2, 3]


def test_sliding_window_references_only_the_last_k():
    cm = SlidingWindowCoSQLContext(k=2)
    cm.reset("car_1", None)
    for i in range(5):
        cm.record(f"q{i}", f"SELECT {i}", [])
    cm.context("q5")
    assert cm.referenced_turn_indices("q5") == [3, 4]


def test_recent_history_references_match_the_rendered_context():
    cm = RecentHistoryCoSQLContext(budget_tokens=1)  # tiny budget -> at most 1 turn
    cm.reset("car_1", None)
    for i in range(3):
        cm.record(f"question number {i}", f"SELECT {i} FROM t", [])
    ctx = cm.context("q3")
    idx = cm.referenced_turn_indices("q3")
    # whatever the budget kept, the index list must match what was rendered
    for i in idx:
        assert f"Q{i + 1}:" in ctx


def test_syringe_context_references_reflect_the_dose():
    cm = SyringeCoSQLContext(HashingEmbeddingModel(dim=64),
                             retrieval_llm=StubRetrievalLLM())
    cm.reset("car_1", None)
    cm.record("how many makers?", "SELECT count(*) FROM car_makers", [(22,)])
    cm.record("and models?", "SELECT count(*) FROM model_list", [(50,)])
    cm.context("compare those two counts")
    refs = cm.referenced_turn_indices("compare those two counts")
    assert refs is not None
    # every referenced index must be a turn Syringe actually ingested
    assert all(0 <= i < len(cm.sg.turns) for i in refs)


def test_base_context_referenced_turn_indices_defaults_to_none():
    from syringe.eval.cosql.agent import CoSQLContext
    assert CoSQLContext().referenced_turn_indices("anything") is None


# --- dataset-backed units ---

@_has
def test_load_dialogues():
    from syringe.eval.cosql import load_dialogues
    ds = load_dialogues("dev", cosql=_COSQL, limit=5)
    assert len(ds) == 5
    assert ds[0].turns and ds[0].database_id


@_has
def test_schema_text_includes_column_types():
    """Columns render as name:type (e.g. 'Id:number') so the SQL-generation
    agent doesn't have to guess whether a WHERE-clause value needs a string
    literal or a bare number -- previously only column names were injected."""
    from syringe.eval.cosql.loader import schema_text
    text = schema_text("car_1", cosql=_COSQL)
    assert "Database: car_1" in text
    assert ":" in text  # at least one col:type pair rendered
    assert "Id:number" in text or "ContId:number" in text


@_has
def test_execution_match_gold_matches_itself():
    from syringe.eval.cosql import load_dialogues, execution_match
    ds = load_dialogues("dev", cosql=_COSQL, limit=20)
    # a gold query must execution-match itself
    checked = 0
    for d in ds:
        for t in d.turns:
            if t.query:
                assert execution_match(d.database_id, t.query, t.query, cosql=_COSQL)
                checked += 1
                break
        if checked >= 5:
            break
    assert checked >= 5


@_has
def test_execution_match_wrong_query_fails():
    from syringe.eval.cosql import execution_match
    # a clearly wrong query should not match
    assert not execution_match("car_1", "SELECT 1", "SELECT count(*) FROM car_makers",
                               cosql=_COSQL)


@_has
def test_build_cosql_long_interleaves_and_adds_distant_callbacks():
    from syringe.eval.cosql import load_dialogues, build_cosql_long
    ds = load_dialogues("dev", cosql=_COSQL)
    longs = build_cosql_long(ds, dialogues_per_session=4, callbacks_per_session=3,
                             min_callback_distance=6, max_sessions=5, seed=0)
    assert longs, "expected at least one long session"
    s = longs[0]
    assert len(s.turns) > 8
    cbs = [t for t in s.turns if t.is_callback]
    assert cbs, "expected callbacks"
    # every callback references a turn at least min_callback_distance back
    for t in cbs:
        assert t.callback_distance is not None and t.callback_distance >= 6
    # interleaved from multiple source dialogues
    srcs = {t.source_dialogue for t in s.turns if t.source_dialogue is not None}
    assert len(srcs) >= 2
    # source_turn_index resolves to the turn's FINAL position and its gold SQL
    # matches the callback's gold SQL (recall@k needs the real position, not
    # the pre-insertion-shift index).
    for t in cbs:
        assert t.source_turn_index is not None
        assert s.turns[t.source_turn_index].query == t.query


class _OracleSQLLLM:
    """Always returns the gold SQL for the CURRENT question — isolates
    recall@k wiring end-to-end from SQL-generation quality (covered by the
    live-model tests). Matches ONLY the trailing "Current question: ..."
    line (not substring-anywhere), since an utterance can otherwise appear
    as a substring of another turn's utterance in the rendered history block."""

    def __init__(self, gold_by_question: dict):
        self._gold = gold_by_question

    def _current_question(self, prompt: str) -> str:
        marker = "Current question: "
        i = prompt.rfind(marker)
        return prompt[i + len(marker):].split("\n", 1)[0].strip() if i >= 0 else ""

    def generate_structured(self, prompt, schema, max_tokens=512):
        q = self._current_question(prompt)
        return schema(sql=self._gold.get(q, "SELECT 1"))

    def generate(self, prompt, max_tokens=512):
        return "SELECT 1"


@_has
def test_agent_run_scores_source_in_context_for_callbacks():
    """End-to-end: a SlidingWindowCoSQLContext with a window too short to
    still hold the callback's distant source turn must score
    source_in_context=False for that callback, even though (with the oracle
    LLM) the SQL prediction is still correct -- Axis-2 (recall) and Axis-1
    (accuracy) are independent, exactly the point of tracking both."""
    from syringe.eval.cosql import load_dialogues, build_cosql_long
    from syringe.eval.cosql.agent import CoSQLAgent

    ds = load_dialogues("dev", cosql=_COSQL)
    longs = build_cosql_long(ds, dialogues_per_session=4, callbacks_per_session=3,
                             min_callback_distance=8, max_sessions=10, seed=0)
    # find a session with a callback whose distance exceeds a small window
    session = next((s for s in longs
                    if any(t.is_callback and t.callback_distance and
                          t.callback_distance > 3 for t in s.turns)), None)
    assert session is not None, "expected a session with a distant callback"

    gold_by_question = {t.utterance: t.query for t in session.turns if t.query}
    llm = _OracleSQLLLM(gold_by_question)
    cm = SlidingWindowCoSQLContext(k=3)  # window shorter than the distant callback
    trace = CoSQLAgent(llm, cm, cosql_dir=_COSQL).run(session)

    far_callbacks = [t for t in trace.turns
                     if t.is_callback and t.callback_distance and t.callback_distance > 3]
    assert far_callbacks, "expected at least one far callback in the trace"
    for t in far_callbacks:
        assert t.source_in_context is False  # outside the k=3 window
        assert t.correct is True             # oracle still got the SQL right


def test_callback_source_turn_index_survives_insertion_shift():
    """Regression: a naive pre-shift index can drift onto the WRONG turn once
    later (smaller-position) callbacks are inserted ahead of it. source_turn_index
    must resolve by identity, post-augmentation, not by the sampling-time index."""
    import random
    from syringe.eval.cosql.longify import _insert_distant_callbacks
    from syringe.eval.cosql.loader import CoSQLTurn

    turns = [CoSQLTurn(utterance=f"q{i}", query=f"SELECT * FROM t{i}",
                       source_dialogue=0) for i in range(20)]
    out = _insert_distant_callbacks(turns, random.Random(7),
                                    n_callbacks=5, min_distance=4)
    cbs = [t for t in out if t.is_callback]
    assert cbs, "expected at least one callback in this synthetic run"
    for cb in cbs:
        assert cb.source_turn_index is not None
        source = out[cb.source_turn_index]
        assert source.query == cb.query, (
            f"source_turn_index={cb.source_turn_index} points at the wrong "
            f"turn: source.query={source.query!r} != callback.query={cb.query!r}")


def test_dose_compact_view_drops_session_overview():
    from syringe.core.types import Dose
    d = Dose()
    d.add_section("session_overview", "lots of cluster prose", 10)
    d.add_section("referenced_artifacts", "SQL: SELECT 1 [1 rows]", 5)
    d.add_section("recent_context", "Q: ...", 5)
    chat = d.to_string("chat")
    compact = d.to_string("compact")
    assert "cluster prose" in chat            # chat keeps overview
    assert "cluster prose" not in compact     # compact drops it
    assert "SELECT 1" in compact              # compact keeps artifacts
    assert "## Session Context" not in compact  # no chat headers
