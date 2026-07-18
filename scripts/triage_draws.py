"""Deterministic draw-triage reducer — NO API, NO re-run.

Reads a CORAL recall-harness results file (`results/coral_smoke.json` shape) and
classifies every *missed* gold draw into one of three fix sites, so "half the gold
turns missed" becomes "N resolver candidates, M retriever-ceiling, K fit bugs" and
you know where NOT to spend time:

    resolver           — the retrieval query still carries deixis ("it", "the second")
                         => query resolution under-resolved the reference.
    retriever-ceiling  — the query is clean & entity-expanded but BM25 still didn't
                         surface the gold passage (lexical recall limit, not a defect).
    adapter/fit        — structural junk in the dose (greeting/duplicate domination).
                         Surfaced only with --db (needs the captured dose_text).

The expensive work (embeddings + summary/reasoning cascade) already ran and is banked
in `results/*.json` + `.syringe/observability.db`; this only *reads* it. With --db it
joins each scored draw to its captured `resolved_query` / `query_entities` / `dose_text`
by reconstructing the retrieval query the harness stored (`resolved + " " + entities`).

Usage:
    python scripts/triage_draws.py results/coral_smoke.json
    python scripts/triage_draws.py results/coral_smoke.json --db .syringe/observability.db
    python scripts/triage_draws.py results/coral_smoke.json --condition syringe --near 10
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Optional

# Deictic / anaphoric markers. A hit in the *resolved* retrieval query means query
# resolution left a dangling reference — the resolver fix site. Conservative on the
# clearest markers; this is a triage flag, not ground truth.
DEIXIS = re.compile(
    r"\b(it|its|it's|they|them|their|theirs|this|that|these|those"
    r"|he|him|his|she|her|hers"
    r"|the (?:second|first|former|latter|above|same|one)"
    r"|aforementioned|previously|earlier one)\b",
    re.I,
)

QUERY_TRUNC = 300  # runner stores details["query"] = retrieval_query[:300]


@dataclass(frozen=True)
class DrawInfo:
    """Captured draw internals joined from the observability DB."""

    resolved_query: str
    entities: list[str]
    dose_text: str
    dose_tokens: int


def load_condition(path: str, condition: str) -> dict:
    data = json.load(open(path))
    if isinstance(data, dict):  # tolerate a single-condition dict
        data = [data]
    for item in data:
        if item.get("condition") == condition:
            return _require_recall_shape(item, path)
    have = ", ".join(sorted(x.get("condition", "?") for x in data))
    raise SystemExit(f"condition {condition!r} not found in {path} (have: {have})")


def _require_recall_shape(item: dict, path: str) -> dict:
    """This tool triages RECALL runs (per-draw gold/rank). A task-completion file
    (e.g. AppWorld: `tasks:[{tgc, steps...}]`, no `details`/`gold`/`rank`) has nothing
    to triage — fail with a clear message instead of a KeyError deep in the reducer."""
    if "details" in item:
        return item
    if "tasks" in item:
        raise SystemExit(
            f"{path} looks like a TASK-COMPLETION run (benchmark="
            f"{item.get('benchmark', '?')}), not a recall run: it has 'tasks' with "
            "TGC/steps but no per-draw 'details' with gold/rank. This tool only triages "
            "retrieval-recall benchmarks (CORAL, LongMemEval). Diagnose AppWorld by "
            "comparing syringe vs full_history on task success + token cost, and inspect "
            "per-step doses in the observability UI.")
    raise SystemExit(
        f"{path} has no 'details' (per-draw gold/rank) — not a recall results file this "
        "tool can triage.")


def build_db_index(db_path: str) -> dict[str, DrawInfo]:
    """Map reconstructed retrieval-query (resolved + entities, truncated) -> DrawInfo.

    This mirrors the runner: `q = f"{resolved} {ents}".strip()` then `q[:QUERY_TRUNC]`,
    which is exactly the string stored in details["query"] for the syringe arm.
    """
    conn = sqlite3.connect(db_path)
    index: dict[str, DrawInfo] = {}
    rows = conn.execute(
        "SELECT resolved_query, query_entities, dose_text, total_tokens FROM draws"
    )
    for resolved_query, entities_json, dose_text, tokens in rows:
        entities = json.loads(entities_json or "[]")
        expanded = f"{resolved_query or ''} {' '.join(entities)}".strip()[:QUERY_TRUNC]
        index[expanded] = DrawInfo(
            resolved_query=resolved_query or "",
            entities=entities,
            dose_text=dose_text or "",
            dose_tokens=int(tokens or 0),
        )
    conn.close()
    return index


def classify(query: str) -> str:
    """A miss is a resolver candidate if the retrieval query still carries deixis,
    otherwise a retriever-ceiling case (clean query, BM25 just missed)."""
    return "resolver" if DEIXIS.search(query) else "retriever-ceiling"


def triage(item: dict, db_index: Optional[dict[str, DrawInfo]], near: int) -> None:
    details = item["details"]
    scored = len(details)
    misses = [d for d in details if d.get("rank") is None]
    near_misses = [d for d in details if d.get("rank") and d["rank"] > near]
    hits = scored - len(misses)

    print("=" * 78)
    print(f"condition: {item['condition']}   scored={scored}   "
          f"hits(gold in top-K)={hits}   misses(rank=null)={len(misses)}")
    rec = item.get("recall", {})
    rec_str = "  ".join(f"r@{k}={v:.3f}" for k, v in sorted(rec.items(), key=lambda x: int(x[0])))
    print(f"recall: {rec_str}   mrr={item.get('mrr', 0.0):.3f}")
    print("=" * 78)

    counts: dict[str, int] = {"resolver": 0, "retriever-ceiling": 0}
    joined = 0
    rows: list[tuple[str, str, int, str]] = []
    for d in misses:
        cls = classify(d["query"])
        counts[cls] += 1
        info = db_index.get(d["query"]) if db_index else None
        if info:
            joined += 1
        tokens = info.dose_tokens if info else -1
        rows.append((d["sample_id"], cls, tokens, d["query"]))

    print(f"\nMISS CLASSIFICATION ({len(misses)} misses):")
    print(f"  resolver candidates (deixis in query) : {counts['resolver']}")
    print(f"  retriever-ceiling (clean query, BM25)  : {counts['retriever-ceiling']}")
    if db_index is not None:
        print(f"  (joined to captured dose: {joined}/{len(misses)})")

    print("\n  sample_id                 class              dose_tok  query")
    print("  " + "-" * 74)
    for sid, cls, tok, q in rows:
        tok_s = str(tok) if tok >= 0 else "  -"
        print(f"  {sid:<24}  {cls:<17}  {tok_s:>7}  {q[:52]}")

    # The resolver candidates are the short list worth opening individually.
    resolvers = [d for d in misses if classify(d["query"]) == "resolver"]
    if resolvers:
        print(f"\nRESOLVER CANDIDATES ({len(resolvers)}) — inspect these in the portal:")
        for d in resolvers:
            print(f"\n  [{d['sample_id']}]  gold={d['gold']}")
            info = db_index.get(d["query"]) if db_index else None
            if info:
                print(f"    resolved_query : {info.resolved_query}")
                print(f"    query_entities : {info.entities}")
                print(f"    dose ({info.dose_tokens} tok): {info.dose_text[:160].strip()}")
            else:
                print(f"    retrieval_query: {d['query']}")

    if near_misses:
        print(f"\nNEAR-MISSES (retrieved but rank>{near}): {len(near_misses)} "
              "— gold surfaced late; a rerank/threshold knob may lift these.")

    print("\nFIX SITES:  resolver -> query rewrite  |  retriever-ceiling -> BM25 limit "
          "(usually no fix)  |  adapter/fit -> ingest shaping (check dose junk).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="path to a CORAL results JSON")
    ap.add_argument("--condition", default="syringe",
                    help="which condition's details to triage (default: syringe)")
    ap.add_argument("--db", default=None,
                    help="observability DB to join captured resolved_query/dose_text")
    ap.add_argument("--near", type=int, default=10,
                    help="rank threshold above which a hit is a 'near-miss' (default 10)")
    args = ap.parse_args()

    item = load_condition(args.results, args.condition)
    db_index = build_db_index(args.db) if args.db else None
    triage(item, db_index, args.near)


if __name__ == "__main__":
    main()