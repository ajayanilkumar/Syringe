"""Fragment a JSON-ish tool output by selected fields or item range.

Shared by the AppWorld and tau-bench protocols, whose outputs are JSON strings
(records, lists of records). The LLM proposes a spec like "fields id,status",
"first 3 items", or "rows 0-4"; we extract faithfully from the parsed structure.
"""
from __future__ import annotations

import json
import re
from typing import Any

from . import fragment_spec as fs

_FIELDS = re.compile(r"(?:fields?|columns?|keys?)\s+([\w,\s]+)", re.IGNORECASE)


def _parse(content: Any):
    if isinstance(content, (list, dict)):
        return content
    s = str(content).strip()
    if s.startswith("[") or s.startswith("{"):
        try:
            return json.loads(s)
        except Exception:
            return None
    return None


def _select_fields(obj: dict, fields):
    return {k: obj[k] for k in fields if k in obj}


def fragment_json_output(content: Any, spec: str) -> str:
    parsed = _parse(content)
    if parsed is None:
        n = fs.parse_first_chars(spec)
        text = content if isinstance(content, str) else str(content)
        return text[:n] if n else text[:1200]

    fields = None
    m = _FIELDS.search(spec)
    if m:
        fields = [f.strip() for f in m.group(1).split(",") if f.strip()]

    # list of records
    if isinstance(parsed, list):
        items = parsed
        rng = fs.parse_rows(spec)
        if rng:
            lo, hi = rng
            items = items[max(0, lo):hi + 1]
        else:
            items = items[:5]
        if fields:
            items = [_select_fields(it, fields) if isinstance(it, dict) else it
                     for it in items]
        return json.dumps(items)[:1500]

    # single record
    if isinstance(parsed, dict):
        obj = _select_fields(parsed, fields) if fields else parsed
        return json.dumps(obj)[:1500]

    return str(parsed)[:1200]
