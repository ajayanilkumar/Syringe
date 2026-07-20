"""Unit tests for the draw-triage reducer (scripts/triage_draws.py) — no API.

Covers the deterministic core: deixis classification (including the documented
named-entity false-positive the skill's judgment layer is meant to catch), the
condition selector, and the DB-join key reconstruction that mirrors the runner's
`details["query"] = (resolved + " " + entities)[:300]`.
"""
import importlib.util
import json
import os
import sqlite3
import sys

import pytest

# scripts/ is not a package — load the module by path. Register it in sys.modules
# before exec so its @dataclass can resolve string annotations under Python 3.11.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SPEC = importlib.util.spec_from_file_location(
    "triage_draws", os.path.join(_ROOT, "scripts", "triage_draws.py"))
triage = importlib.util.module_from_spec(_SPEC)
sys.modules["triage_draws"] = triage
_SPEC.loader.exec_module(triage)


def test_unresolved_deixis_is_resolver():
    # A genuine dangling reference — no entity named.
    assert triage.classify("what about the second one?") == "resolver"


def test_clean_entity_query_is_retriever_ceiling():
    assert triage.classify("Brian Davies early life education") == "retriever-ceiling"


def test_named_entity_possessive_is_a_known_false_positive():
    # "his" here is grammatical, not an unresolved reference — the helper still
    # flags it (deterministic), and the skill's Step 2 reclassifies it by hand.
    assert triage.classify("What has Dario Argento done throughout his career?") == "resolver"


def test_load_condition_selects_the_named_arm(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([
        {"condition": "recent_window", "details": []},
        {"condition": "syringe", "details": [{"sample_id": "x"}]},
    ]))
    item = triage.load_condition(str(p), "syringe")
    assert item["details"][0]["sample_id"] == "x"


def test_load_condition_missing_raises(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([{"condition": "syringe", "details": []}]))
    with pytest.raises(SystemExit):
        triage.load_condition(str(p), "nope")


def test_task_completion_file_is_rejected_cleanly(tmp_path):
    # An AppWorld-shaped run (tasks/tgc, no details/gold/rank) must SystemExit with a
    # helpful message, not KeyError deep in the reducer.
    p = tmp_path / "appworld.json"
    p.write_text(json.dumps({"benchmark": "appworld", "condition": "syringe",
                             "tasks": [{"task_id": "t1", "tgc": 1.0, "steps": []}]}))
    with pytest.raises(SystemExit) as ei:
        triage.load_condition(str(p), "syringe")
    assert "task-completion" in str(ei.value).lower()


def test_db_join_key_matches_runner_query(tmp_path):
    # The runner stores q = f"{resolved} {ents}".strip()[:300]; the DB stores
    # resolved_query + query_entities separately. The index must reconstruct the
    # exact same key so a captured draw joins to its results row.
    db = tmp_path / "obs.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE draws (resolved_query TEXT, query_entities TEXT, "
                 "dose_text TEXT, total_tokens INT)")
    conn.execute("INSERT INTO draws VALUES (?,?,?,?)",
                 ("Who is Ada Lovelace?", json.dumps(["Ada Lovelace"]), "dose", 42))
    conn.commit()
    conn.close()

    index = triage.build_db_index(str(db))
    key = "Who is Ada Lovelace? Ada Lovelace"  # what details["query"] would hold
    assert key in index
    assert index[key].dose_tokens == 42
    assert index[key].entities == ["Ada Lovelace"]