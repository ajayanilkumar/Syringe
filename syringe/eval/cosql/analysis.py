"""CoSQL-Long result analysis — the F2 distance figure.

The checkpointed runner already persists per-callback ``(distance, correct)``
pairs in each dialogue's metrics; this aggregates a results JSONL into
accuracy-by-reference-distance buckets per condition (the signature
long-range-retrieval figure: sliding window dies at a predictable d,
summarization decays, Syringe stays flat).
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


def print_distance_table(by_cond: Dict[str, Dict[str, dict]],
                         edges: Sequence[int] = (5, 10, 20)) -> None:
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
            cells.append(f"{v['acc']:.2f}({v['n']})" if v else "   -    ")
        print(f"{cond:>16} | " + " | ".join(f"{c:>8}" for c in cells))
