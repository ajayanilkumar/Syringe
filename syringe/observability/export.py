"""Reconstruct per-QA RAW detail (question, retrieved passages, model answer)
from the observability store — the detail the aggregate ``.jsonl`` checkpoints
throw away (they keep only block-level judge/f1/recall metrics).

Each baseline condition runs under its own labeled session
(``"<benchmark> <split> · <condition> · N<n>"``) and every scored QA emits one
``agent_exchange`` span whose ``fields`` carry ``question`` / ``payload_input``
(the full prompt incl. retrieved memory) / ``payload_output`` (the answer).

De-dup happens HERE, at read time, so the store is never mutated: a
crash-then-resume can leave a block's QA split across TWO sessions with the
SAME label (partial + resume), and re-runs can leave an older orphaned session.
We union all sessions sharing a label and keep one row per unique question
(newest span wins), so a block that really scored N QA yields exactly N rows
regardless of how many sessions recorded it.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Iterator, Optional

from .store import SQLiteObservabilityStore, default_db_path


def _store(db_path: Optional[str] = None) -> SQLiteObservabilityStore:
    return SQLiteObservabilityStore(db_path or default_db_path())


def raw_qa_exchanges(label_prefix: str,
                     db_path: Optional[str] = None) -> Iterator[dict]:
    """Yield de-duplicated raw QA rows for every session whose label starts with
    ``label_prefix`` (e.g. ``"convmem interleave · "`` for B2, or narrow it to a
    single condition with ``"convmem interleave · zep · "``).

    Each row: ``{label, condition, split, N, question, input, answer, reader,
    start_ts}``. ``condition``/``N`` are parsed from the label
    ``"... · <condition> · N<n>"`` when present.
    """
    st = _store(db_path)
    conn = st._conn  # read-only use; store owns the connection + lock
    with st._lock:
        sess = conn.execute(
            "SELECT session_id, label FROM sessions WHERE label LIKE ?",
            (label_prefix + "%",),
        ).fetchall()
    # group sessions by label so a split/resumed block is unioned
    by_label: dict[str, list[str]] = defaultdict(list)
    labels: dict[str, str] = {}
    for row in sess:
        by_label[row["label"]].append(row["session_id"])
        labels[row["label"]] = row["label"]

    for label, session_ids in by_label.items():
        cond, n = _parse_label(label)
        # newest span per question wins (a resume re-emits nothing, but be safe)
        best: dict[str, dict] = {}
        for sid in session_ids:
            with st._lock:
                spans = conn.execute(
                    "SELECT fields, start_ts FROM spans "
                    "WHERE session_id=? AND name='agent_exchange'",
                    (sid,),
                ).fetchall()
            for sp in spans:
                try:
                    f = json.loads(sp["fields"])
                except (TypeError, json.JSONDecodeError):
                    continue
                q = f.get("question")
                key = q if q is not None else f"__noq__{sp['start_ts']}"
                prev = best.get(key)
                if prev is None or (sp["start_ts"] or 0) > (prev["_ts"] or 0):
                    best[key] = {
                        "label": label, "condition": cond, "N": n,
                        "question": q,
                        "input": f.get("payload_input"),
                        "answer": f.get("payload_output"),
                        "reader": f.get("reader"),
                        "start_ts": sp["start_ts"],
                        "_ts": sp["start_ts"],
                    }
        for row in best.values():
            row.pop("_ts", None)
            yield row


def _parse_label(label: str):
    """``"convmem interleave · zep · N6"`` -> ("zep", "6"). Tolerates labels
    without the ``· N<n>`` suffix (returns None for the missing part)."""
    parts = [p.strip() for p in label.split("·")]
    cond = parts[1] if len(parts) > 1 else None
    n = None
    if len(parts) > 2 and parts[2].upper().startswith("N"):
        n = parts[2][1:]
    return cond, n


def export_raw_qa(label_prefix: str, out_dir: str,
                  db_path: Optional[str] = None,
                  per_condition: bool = True) -> dict:
    """Write the de-duplicated raw QA rows to JSONL under ``out_dir``.

    ``per_condition=True`` -> one file per ``<condition>_N<n>`` block
    (``<out_dir>/raw_<condition>_N<n>.jsonl``); else one combined
    ``<out_dir>/raw_qa.jsonl``. Returns ``{path: n_rows}``.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = list(raw_qa_exchanges(label_prefix, db_path=db_path))
    written: dict[str, int] = defaultdict(int)
    if per_condition:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            tag = f"{r['condition'] or 'unknown'}_N{r['N'] or '?'}"
            buckets[tag].append(r)
        for tag, group in buckets.items():
            path = os.path.join(out_dir, f"raw_{tag}.jsonl")
            with open(path, "w") as f:
                for r in group:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            written[path] = len(group)
    else:
        path = os.path.join(out_dir, "raw_qa.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        written[path] = len(rows)
    return dict(written)
