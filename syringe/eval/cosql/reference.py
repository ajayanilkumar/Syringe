"""Typed query-entity keys + elliptical-callback resolution for CoSQL.

CoSQL-Long injects *callbacks* that point back to an earlier query by its SUBJECT
TABLE only (``longify._sql_anchor`` deliberately strips filters/columns/aggregation
to avoid leaking the answer): ``"Run that earlier battle death query again."``
Resolving one requires (a) finding the referenced prior query among possibly several
on the same table and (b) reproducing its EXACT SQL.

Text memory stores turns as prose and lets the model re-derive the reference, which
fails two ways (both confirmed against the real code): a multi-word table anchor
(``"battle death"``) never token-matches the stored identifier (``battle_death``),
and a single-word anchor ties across every same-table turn. This module makes the
binding explicit and cheap:

* ``parse_query_key`` turns an emitted SQL string into a typed :class:`QueryKey`
  ``(table, columns, filters, aggregation, turn_id)``.
* ``detect_reference`` recognises the (narrow) callback phrasing and returns the
  normalised anchor table — ``None`` for ordinary follow-ups, so there are no
  false positives on non-callback turns.
* ``resolve`` picks the most-recent same-table query (recency default).
* ``render_reference_block`` emits the referenced query's verbatim SQL for the
  agent to re-run, converting a generation problem into a copy problem.

Pure string/regex work — no LLM, no embeddings, no dataset. Scoped entirely to the
CoSQL adapter; nothing here is imported by the Syringe core or other protocols.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

_AGG_RE = re.compile(r"\b(count|sum|avg|min|max)\s*\(", re.IGNORECASE)
_FROM_RE = re.compile(r"\bfrom\s+([A-Za-z_][\w]*)", re.IGNORECASE)
_JOIN_RE = re.compile(r"\bjoin\s+([A-Za-z_][\w]*)", re.IGNORECASE)
_SELECT_RE = re.compile(r"\bselect\s+(.+?)\s+\bfrom\b", re.IGNORECASE | re.DOTALL)
_WHERE_RE = re.compile(
    r"\bwhere\s+(.+?)(?:\bgroup\s+by\b|\border\s+by\b|\blimit\b|$)",
    re.IGNORECASE | re.DOTALL,
)

# Callback phrasing recogniser. Deliberately NARROW: requires an explicit
# ``that <anchor> (query|question|result)`` pointer plus a backward cue word, so
# ordinary elliptical follow-ups ("which of those...", "which is biggest?") do
# NOT match — resolution only fires when a prior query is genuinely being recalled.
_CUE_RE = re.compile(r"\b(earlier|again|before|once\s+more|go\s+back|same\s+one)\b",
                     re.IGNORECASE)
_ANCHOR_RE = re.compile(
    r"\bthat\s+(?:earlier\s+)?(.+?)\s+(?:query|question|result)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryKey:
    """A typed handle on one emitted SQL turn. ``aggregation`` is a sorted tuple
    of the aggregate functions used (``()`` when none). Frozen so keys are safe to
    reuse/hash and never mutate under the caller."""
    table: Optional[str]
    columns: Optional[str]
    filters: Optional[str]
    aggregation: Tuple[str, ...]
    turn_id: int


def norm_table(name: str) -> str:
    """Normalise a table reference so an anchor ("battle death") and a stored
    identifier ("battle_death") compare equal: lowercase, collapse runs of spaces
    or underscores to a single underscore, strip edges."""
    return re.sub(r"[\s_]+", "_", name.strip().lower()).strip("_")


def parse_query_key(sql: str, turn_id: int) -> QueryKey:
    """Extract the typed key from an emitted SQL string. Regex-level (no SQL
    parser dependency) — the subject table is the first ``FROM`` (else first
    ``JOIN``); good enough for CoSQL's single-statement queries and cheap."""
    sql = sql or ""
    m = _FROM_RE.search(sql) or _JOIN_RE.search(sql)
    table = m.group(1) if m else None
    aggs = tuple(sorted({a.lower() for a in _AGG_RE.findall(sql)}))
    cols = _SELECT_RE.search(sql)
    where = _WHERE_RE.search(sql)
    return QueryKey(
        table=table,
        columns=" ".join(cols.group(1).split()) if cols else None,
        filters=" ".join(where.group(1).split()) if where else None,
        aggregation=aggs,
        turn_id=turn_id,
    )


def detect_reference(utterance: str) -> Optional[str]:
    """Return the normalised anchor table if ``utterance`` is an elliptical
    callback recalling a prior query, else ``None``. Requires BOTH a backward cue
    word and a ``that <anchor> query/question/result`` pointer."""
    if not utterance or not _CUE_RE.search(utterance):
        return None
    m = _ANCHOR_RE.search(utterance)
    if not m:
        return None
    anchor = norm_table(m.group(1))
    return anchor or None


def resolve(anchor: str, keys: Sequence[QueryKey]) -> Optional[QueryKey]:
    """Pick the referenced query: most-recent key whose table matches ``anchor``
    (recency default). ``None`` if no table matches — caller then falls back to
    ordinary retrieval rather than injecting a wrong reference."""
    matches = [k for k in keys if k.table and norm_table(k.table) == anchor]
    if not matches:
        return None
    return max(matches, key=lambda k: k.turn_id)


def render_reference_block(key: QueryKey, sql: str) -> str:
    """The verbatim-SQL block prepended to context for a resolved callback. Names
    the turn and instructs re-running the exact query unless the new question
    modifies it — so the agent copies rather than regenerates."""
    return (
        f"REFERENCED PRIOR QUERY (turn {key.turn_id}) — the current question refers "
        f"back to this exact earlier query. Re-run it as-is unless the new question "
        f"asks to modify it:\nSQL: {' '.join((sql or '').split())}\n"
    )