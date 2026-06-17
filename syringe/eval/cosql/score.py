"""Execution-accuracy scoring for CoSQL: run predicted vs gold SQL on SQLite.

Execution match = the predicted query returns the same result set as the gold
query (order-insensitive by default, matching common text-to-SQL practice). This
avoids brittle string matching and is the metric CoSQL/Spider report.
"""
from __future__ import annotations

import sqlite3
from typing import Any, List, Optional, Tuple

from .loader import db_path


def execute_sql(database_id: str, sql: str, cosql: Optional[str] = None,
                timeout: float = 30.0) -> Tuple[bool, Any]:
    """Execute ``sql`` against the db. Returns (ok, rows_or_error)."""
    path = db_path(database_id, cosql)
    try:
        conn = sqlite3.connect(path, timeout=timeout)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        cur = conn.execute(sql)
        rows = cur.fetchall()
        conn.close()
        return True, rows
    except Exception as e:  # malformed SQL, missing column, etc.
        return False, str(e)


def _normalize(rows: List[Tuple], order_sensitive: bool = False):
    norm = [tuple(str(v) for v in row) for row in rows]
    return norm if order_sensitive else sorted(norm)


def execution_match(database_id: str, pred_sql: str, gold_sql: str,
                    cosql: Optional[str] = None,
                    order_sensitive: bool = False) -> bool:
    """True iff predicted SQL executes to the same result set as gold SQL."""
    if not pred_sql or not pred_sql.strip():
        return False
    gold_ok, gold_rows = execute_sql(database_id, gold_sql, cosql)
    if not gold_ok:
        # Gold itself failed (rare data issue) -> can't credit; treat as no-match.
        return False
    pred_ok, pred_rows = execute_sql(database_id, pred_sql, cosql)
    if not pred_ok:
        return False
    # If gold ORDER BY is present, compare order-sensitively.
    osens = order_sensitive or ("order by" in gold_sql.lower())
    return _normalize(pred_rows, osens) == _normalize(gold_rows, osens)
