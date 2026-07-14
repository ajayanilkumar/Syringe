"""CoSQL-Long result analysis — the F2 distance figure + Axis-2 recall@k.

The checkpointed runner already persists per-callback ``(distance, correct,
source_in_context)`` triples in each dialogue's metrics. Two independent
aggregates over the same data:

- ``bucket_callbacks_by_distance``: exec-ACCURACY by reference distance (F2,
  Axis-1 — did the agent get the SQL right). The signature long-range-
  retrieval figure: sliding window dies at a predictable d, summarization
  decays, Syringe stays flat.
- ``recall_at_k_by_condition`` / ``recall_by_distance_bucket``: RECALL@k
  (Axis-2 — independent of SQL correctness, did the assembled context
  actually CONTAIN the callback's source turn). This isolates retrieval
  quality from generation quality, same two-axis split as convmem/CORAL.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

DEFAULT_BUCKETS: Sequence[Tuple[int, float]] = ((5, 5), (10, 10), (20, 20),
                                                (10 ** 9, float("inf")))


def _bucket_label(d: int, edges: Sequence[int]) -> str:
    lo = 0
    for hi in edges:
        if d <= hi:
            return f"{lo + 1}-{hi}" if hi < 10 ** 9 else f">{lo}"
        lo = hi
    return f">{lo}"


def bucket_callbacks_by_distance(
        results_jsonl: str,
        edges: Sequence[int] = (5, 10, 20),
) -> Dict[str, Dict[str, dict]]:
    """condition -> bucket -> {n, acc} from a cosql checkpoint JSONL.

    Buckets are (0,e1], (e1,e2], ..., (eN, inf) over ``callback_distance``.
    Rows without callbacks are skipped; errored dialogues keep whatever
    callbacks they scored (their absence is already reflected in accuracy)."""
    hits: Dict[str, Dict[str, List[bool]]] = defaultdict(lambda: defaultdict(list))
    with open(results_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cond = rec.get("condition") or rec.get("cond")
            for cb in (rec.get("metrics") or {}).get("callbacks", []) or []:
                d = cb.get("distance")
                if d is None:
                    continue
                hits[cond][_bucket_label(int(d), edges)].append(bool(cb["correct"]))

    out: Dict[str, Dict[str, dict]] = {}
    for cond, buckets in hits.items():
        out[cond] = {}
        for label, arr in buckets.items():
            out[cond][label] = {"n": len(arr), "acc": sum(arr) / len(arr)}
    return out


def recall_at_k_by_condition(results_jsonl: str) -> Dict[str, dict]:
    """condition -> {n, recall_at_k} — fraction of callbacks whose source turn
    was in the assembled context, over callbacks the condition actually
    exposes referenced-turn tracking for (``source_in_context is not None``).
    A condition with zero trackable callbacks (e.g. a fact-store baseline
    that never exposes ``referenced_turn_indices``) is OMITTED, not zeroed —
    absence here means "not measurable for this condition", not "0 recall"."""
    hits: Dict[str, List[bool]] = defaultdict(list)
    with open(results_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cond = rec.get("condition") or rec.get("cond")
            for cb in (rec.get("metrics") or {}).get("callbacks", []) or []:
                sic = cb.get("source_in_context")
                if sic is None:
                    continue
                hits[cond].append(bool(sic))
    return {cond: {"n": len(arr), "recall_at_k": sum(arr) / len(arr)}
            for cond, arr in hits.items() if arr}


def recall_by_distance_bucket(
        results_jsonl: str,
        edges: Sequence[int] = (5, 10, 20),
) -> Dict[str, Dict[str, dict]]:
    """condition -> bucket -> {n, recall_at_k}: the Axis-2 companion to
    ``bucket_callbacks_by_distance`` — same buckets, but scoring whether the
    source turn was retrieved rather than whether the SQL was correct."""
    hits: Dict[str, Dict[str, List[bool]]] = defaultdict(lambda: defaultdict(list))
    with open(results_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cond = rec.get("condition") or rec.get("cond")
            for cb in (rec.get("metrics") or {}).get("callbacks", []) or []:
                d, sic = cb.get("distance"), cb.get("source_in_context")
                if d is None or sic is None:
                    continue
                hits[cond][_bucket_label(int(d), edges)].append(bool(sic))

    out: Dict[str, Dict[str, dict]] = {}
    for cond, buckets in hits.items():
        out[cond] = {label: {"n": len(arr), "recall_at_k": sum(arr) / len(arr)}
                     for label, arr in buckets.items()}
    return out


def print_distance_table(by_cond: Dict[str, Dict[str, dict]],
                         edges: Sequence[int] = (5, 10, 20),
                         metric: str = "acc") -> None:
    """Print any bucket table produced above. ``metric`` selects the value
    key: "acc" for ``bucket_callbacks_by_distance``, "recall_at_k" for
    ``recall_by_distance_bucket``."""
    labels = [_bucket_label(e, edges) for e in list(edges) + [10 ** 9]]
    # dedupe while preserving order (last edge may repeat)
    labels = list(dict.fromkeys(labels))
    header = f"{'condition':>16} | " + " | ".join(f"{b:>8}" for b in labels)
    print(header)
    print("-" * len(header))
    for cond, buckets in sorted(by_cond.items()):
        cells = []
        for b in labels:
            v = buckets.get(b)
            cells.append(f"{v[metric]:.2f}({v['n']})" if v else "   -    ")
        print(f"{cond:>16} | " + " | ".join(f"{c:>8}" for c in cells))
