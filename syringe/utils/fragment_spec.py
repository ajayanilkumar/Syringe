"""Parse LLM-proposed fragment specs into structured slice intents.

Specs are natural-ish strings the LLM emits, e.g.:
  "rows 0-4", "first 5 rows", "columns region,revenue", "last 200 chars",
  "function parse_config", "lines 10-30".
Protocols call these parsers to extract faithfully from the real artifact.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

_ROW_RANGE = re.compile(r"rows?\s+(\d+)\s*[-:to]+\s*(\d+)", re.IGNORECASE)
_FIRST_N_ROWS = re.compile(r"first\s+(\d+)\s+rows?", re.IGNORECASE)
_LAST_N_ROWS = re.compile(r"last\s+(\d+)\s+rows?", re.IGNORECASE)
_COLUMNS = re.compile(r"columns?\s+([\w,\s]+)", re.IGNORECASE)
_FUNCTION = re.compile(r"(?:function|def|func)\s+([A-Za-z_]\w*)", re.IGNORECASE)
_FIRST_N_CHARS = re.compile(r"first\s+(\d+)\s+chars?", re.IGNORECASE)
_LINES = re.compile(r"lines?\s+(\d+)\s*[-:to]+\s*(\d+)", re.IGNORECASE)


def parse_rows(spec: str) -> Optional[Tuple[int, int]]:
    """Return (start, end_inclusive) row range, or None."""
    m = _ROW_RANGE.search(spec)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = _FIRST_N_ROWS.search(spec)
    if m:
        return 0, int(m.group(1)) - 1
    return None


def parse_last_rows(spec: str) -> Optional[int]:
    m = _LAST_N_ROWS.search(spec)
    return int(m.group(1)) if m else None


def parse_columns(spec: str) -> Optional[List[str]]:
    m = _COLUMNS.search(spec)
    if not m:
        return None
    cols = [c.strip() for c in m.group(1).split(",") if c.strip()]
    return cols or None


def parse_function_name(spec: str) -> Optional[str]:
    m = _FUNCTION.search(spec)
    return m.group(1) if m else None


def parse_first_chars(spec: str) -> Optional[int]:
    m = _FIRST_N_CHARS.search(spec)
    return int(m.group(1)) if m else None


def parse_line_range(spec: str) -> Optional[Tuple[int, int]]:
    m = _LINES.search(spec)
    return (int(m.group(1)), int(m.group(2))) if m else None
