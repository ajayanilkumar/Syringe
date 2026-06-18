"""Tests for the CoSQL integration (offline: no LLM, uses the local dataset).

Gated on COSQL_DIR pointing at a downloaded cosql_dataset. The user's known
local path is used as a fallback so these run in this environment.
"""
import os

import pytest

from syringe.core.types import ArtifactType
from syringe.embeddings import HashingEmbeddingModel
from syringe.eval.cosql.agent import (
    FullHistoryCoSQLContext,
    SQLAction,
    SyringeCoSQLContext,
    extract_sql,
    next_sql,
)
from syringe.eval.cosql.protocol import CoSQLProtocol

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


def test_syringe_cosql_context_stores_turns():
    cm = SyringeCoSQLContext(HashingEmbeddingModel(dim=128))
    cm.reset("car_1", None)
    cm.record("how many makers?", "SELECT count(*) FROM car_makers", [(22,)])
    ctx = cm.context("which is biggest?")
    assert isinstance(ctx, str)
    assert len(cm.sg.artifacts) == 1


# --- dataset-backed units ---

@_has
def test_load_dialogues():
    from syringe.eval.cosql import load_dialogues
    ds = load_dialogues("dev", cosql=_COSQL, limit=5)
    assert len(ds) == 5
    assert ds[0].turns and ds[0].database_id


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
