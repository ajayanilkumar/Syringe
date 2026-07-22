"""Load CoSQL dialogues, database paths, and schemas from a local dataset dir.

Expects the standard CoSQL layout::

    cosql_dataset/
      sql_state_tracking/cosql_train.json, cosql_dev.json
      tables.json
      database/<db_id>/<db_id>.sqlite
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional


@dataclass
class CoSQLTurn:
    utterance: str
    query: str                       # gold SQL (may be empty for some turns)
    is_callback: bool = False        # set by the CoSQL-Long augmenter
    source_dialogue: Optional[int] = None  # original dialogue index (augmenter)
    callback_distance: Optional[int] = None  # turns back to the referenced turn
    source_turn_index: Optional[int] = None  # FINAL 0-based index (post-augmentation)
    # of the referenced source turn within the built session -- for recall@k
    # scoring (was the source turn actually in the assembled context).


@dataclass
class CoSQLDialogue:
    database_id: str
    turns: List[CoSQLTurn] = field(default_factory=list)
    final_query: str = ""
    dialogue_id: str = ""


def cosql_dir(explicit: Optional[str] = None) -> str:
    """Resolve the CoSQL dataset directory: explicit arg > COSQL_DIR env."""
    d = explicit or os.getenv("COSQL_DIR")
    if not d:
        raise ValueError(
            "CoSQL dataset dir not set. Pass cosql_dir= or set COSQL_DIR to the "
            "downloaded 'cosql_dataset' directory."
        )
    if not os.path.isdir(d):
        raise FileNotFoundError(f"CoSQL dir not found: {d}")
    return d


def db_path(database_id: str, cosql: Optional[str] = None) -> str:
    base = cosql_dir(cosql)
    p = os.path.join(base, "database", database_id, f"{database_id}.sqlite")
    return p


@lru_cache(maxsize=8)
def load_schemas(cosql: Optional[str] = None) -> Dict[str, Dict]:
    """Map db_id -> a compact schema dict {tables: {name: [(col, type)]}}."""
    base = cosql_dir(cosql)
    with open(os.path.join(base, "tables.json")) as f:
        raw = json.load(f)
    out: Dict[str, Dict] = {}
    for db in raw:
        tnames = db["table_names_original"]
        col_types = db.get("column_types") or []
        tables: Dict[str, List[tuple]] = {t: [] for t in tnames}
        for i, (tbl_idx, col) in enumerate(db["column_names_original"]):
            if tbl_idx >= 0:
                ctype = col_types[i] if i < len(col_types) else ""
                tables[tnames[tbl_idx]].append((col, ctype))
        out[db["db_id"]] = {"tables": tables}
    return out


def schema_text(database_id: str, cosql: Optional[str] = None, max_chars: int = 6000) -> str:
    """Render a db schema as compact text for the SQL-generation prompt, with
    each column's type inline (col:type) -- without it the agent has to guess
    whether e.g. a filter column is comparable numerically or needs a string
    literal, which showed up as silently wrong WHERE-clause SQL in the UI."""
    schemas = load_schemas(cosql)
    s = schemas.get(database_id)
    if not s:
        return f"(schema for {database_id} unavailable)"
    lines = [f"Database: {database_id}"]
    for tbl, cols in s["tables"].items():
        col_strs = [f"{c}:{t}" if t else c for c, t in cols]
        lines.append(f"  {tbl}({', '.join(col_strs)})")
    return "\n".join(lines)[:max_chars]


def load_dialogues(split: str = "dev", cosql: Optional[str] = None,
                   limit: Optional[int] = None) -> List[CoSQLDialogue]:
    """Load CoSQL dialogues from sql_state_tracking/cosql_<split>.json."""
    base = cosql_dir(cosql)
    path = os.path.join(base, "sql_state_tracking", f"cosql_{split}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CoSQL split not found: {path}")
    with open(path) as f:
        raw = json.load(f)
    dialogues: List[CoSQLDialogue] = []
    for i, d in enumerate(raw):
        turns = [CoSQLTurn(utterance=t.get("utterance", ""),
                           query=t.get("query", ""))
                 for t in d.get("interaction", [])]
        dialogues.append(CoSQLDialogue(
            database_id=d["database_id"],
            turns=turns,
            final_query=(d.get("final") or {}).get("query", ""),
            dialogue_id=f"{split}_{i}",
        ))
        if limit and len(dialogues) >= limit:
            break
    return dialogues
