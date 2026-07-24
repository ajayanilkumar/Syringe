"""Tests for CoSQL-Long elliptical-callback resolution (syringe.eval.cosql.reference)
and its wiring into SyringeCoSQLContext. All offline — HashingEmbeddingModel, no LLM,
no dataset — mirroring the existing test_cosql.py style."""
from syringe.embeddings import HashingEmbeddingModel
from syringe.eval.cosql.agent import SyringeCoSQLContext
from syringe.eval.cosql.longify import _sql_anchor
from syringe.eval.cosql.reference import (
    QueryKey, detect_reference, norm_table, parse_query_key,
    render_reference_block, resolve,
)


# --------------------------------------------------------------------------- #
# parse_query_key
# --------------------------------------------------------------------------- #
def test_parse_key_extracts_table_agg_filters():
    k = parse_query_key("SELECT max(killed), min(killed) FROM death WHERE region = 'X'", 5)
    assert k.table == "death"
    assert k.aggregation == ("max", "min")   # sorted, deduped
    assert k.filters == "region = 'X'"
    assert k.turn_id == 5


def test_parse_key_join_when_no_from_first():
    # Falls back to JOIN target when a plain FROM table is absent.
    k = parse_query_key("SELECT * FROM a JOIN b ON a.id = b.id", 0)
    assert k.table == "a"          # first FROM wins
    k2 = parse_query_key("DELETE JOIN battle ON x", 0)
    assert k2.table == "battle"


def test_parse_key_no_aggregation_is_empty_tuple():
    k = parse_query_key("SELECT name FROM battle", 1)
    assert k.aggregation == ()
    assert k.filters is None


# --------------------------------------------------------------------------- #
# norm_table — the multi-word anchor <-> stored identifier fix
# --------------------------------------------------------------------------- #
def test_norm_table_bridges_space_and_underscore():
    assert norm_table("battle death") == norm_table("battle_death") == "battle_death"
    assert norm_table("  Candidate   Assessments ") == "candidate_assessments"


# --------------------------------------------------------------------------- #
# detect_reference — fires on callbacks, silent on ordinary follow-ups
# --------------------------------------------------------------------------- #
def test_detect_reference_matches_all_callback_templates():
    # The three templates longify actually emits, with a multi-word anchor.
    anchor = _sql_anchor("SELECT count(*) FROM battle_death")   # -> "battle death"
    for utt in [
        f"Run that earlier {anchor} query again — the same one from before.",
        f"Go back to that {anchor} question I asked earlier and give me the same result.",
        f"Show me that {anchor} result once more, like earlier.",
    ]:
        assert detect_reference(utt) == "battle_death", utt


def test_detect_reference_ignores_ordinary_followups():
    # No false positives on normal elliptical follow-ups (no "that X query" pointer).
    for utt in ["which is biggest?",
                "Which of those have stock below 50?",
                "Now show their average GPA.",
                "List all products in the Electronics category."]:
        assert detect_reference(utt) is None, utt


def test_detect_reference_requires_a_backward_cue():
    # "that battle query" with no cue word is treated as a fresh mention, not a recall.
    assert detect_reference("Show me that battle query.") is None


# --------------------------------------------------------------------------- #
# resolve — recency default among same-table candidates
# --------------------------------------------------------------------------- #
def test_resolve_picks_most_recent_same_table():
    keys = [
        parse_query_key("SELECT id FROM death", 2),
        parse_query_key("SELECT max(killed) FROM death", 5),
        parse_query_key("SELECT name FROM battle", 6),
        parse_query_key("SELECT avg(injured) FROM death", 7),
    ]
    hit = resolve("death", keys)
    assert hit is not None and hit.turn_id == 7      # most-recent death-table query


def test_resolve_returns_none_when_no_table_matches():
    keys = [parse_query_key("SELECT name FROM battle", 0)]
    assert resolve("ship", keys) is None


# --------------------------------------------------------------------------- #
# end-to-end wiring in SyringeCoSQLContext (offline)
# --------------------------------------------------------------------------- #
def _ctx():
    cm = SyringeCoSQLContext(HashingEmbeddingModel(dim=128))
    cm.reset("battle_death", cosql_dir=None)
    return cm


def test_callback_injects_verbatim_sql_and_marks_source_referenced():
    cm = _ctx()
    cm.record("how many ships were captured?",
              "SELECT count(*) FROM ship WHERE disposition = 'Captured'", [(3,)])          # turn 0
    cm.record("max and min killed?",
              "SELECT max(killed), min(killed) FROM death", [(10, 2)])                       # turn 1 (source)
    cm.record("list battle names",
              "SELECT name FROM battle", [("A",), ("B",)])                                   # turn 2

    anchor = _sql_anchor("SELECT max(killed), min(killed) FROM death")   # "death"
    ctx = cm.context(f"Run that earlier {anchor} query again — the same one from before.")

    # verbatim SQL of the referenced turn is injected as a labelled block...
    assert "REFERENCED PRIOR QUERY (turn 1)" in ctx
    assert "SELECT max(killed), min(killed) FROM death" in ctx
    # ...and the bound source turn is counted as referenced (Axis-2 recall@k).
    assert 1 in cm.referenced_turn_indices("q")


def test_multiword_table_callback_resolves():
    cm = _ctx()
    cm.record("captured ships?", "SELECT count(*) FROM ship", [(3,)])                        # turn 0
    cm.record("battle+death rows",
              "SELECT * FROM battle_death WHERE note LIKE '%gun%'", [(1,)])                  # turn 1 (source)
    anchor = _sql_anchor("SELECT * FROM battle_death WHERE note LIKE '%gun%'")   # "battle death"
    assert anchor == "battle death"
    ctx = cm.context(f"Show me that {anchor} result once more, like earlier.")
    assert "REFERENCED PRIOR QUERY (turn 1)" in ctx           # bridged despite the space/underscore gap


def test_non_callback_turn_injects_no_block_and_is_a_noop():
    cm = _ctx()
    cm.record("how many makers?", "SELECT count(*) FROM car_makers", [(22,)])                # turn 0
    ctx = cm.context("which is the biggest?")
    assert "REFERENCED PRIOR QUERY" not in ctx                # ordinary follow-up untouched
    assert isinstance(ctx, str)


def test_unresolvable_anchor_falls_back_cleanly():
    cm = _ctx()
    cm.record("battle names", "SELECT name FROM battle", [("A",)])                           # turn 0
    # anchor names a table never queried -> no injection, no crash.
    ctx = cm.context("Run that earlier ship query again — the same one from before.")
    assert "REFERENCED PRIOR QUERY" not in ctx


def test_render_reference_block_is_verbatim_and_labelled():
    k = QueryKey(table="death", columns="max(killed)", filters=None,
                 aggregation=("max",), turn_id=4)
    block = render_reference_block(k, "SELECT   max(killed)\n  FROM death")
    assert "turn 4" in block
    assert "SELECT max(killed) FROM death" in block           # whitespace collapsed
