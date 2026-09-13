#!/usr/bin/env python3
"""Recompute every number that appears in the AAAI-27 demo paper, from the
demo database that ships with the repo.

The rule this enforces: no figure enters the paper except through this script.
A reviewer can run it against demo/observability.db and get the paper's numbers
back. Nothing is copied forward from an earlier run or an aggregate field.

    python scripts/demo_stats.py                       # human-readable
    python scripts/demo_stats.py --tex paper/demo_numbers.tex   # \newcommand defs
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from pathlib import Path

DB_DEFAULT = Path("demo/observability.db")
HERO = "ses_796e88b451b1473c993e0af036f94537"


def q1(con, sql, args=()):
    r = con.execute(sql, args).fetchone()
    return r[0] if r else None


def collect(db: Path) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    s: dict[str, object] = {}

    s["n_sessions"] = q1(con, "SELECT count(*) FROM sessions")
    s["n_turns"] = q1(con, "SELECT count(*) FROM turns")
    s["n_draws"] = q1(con, "SELECT count(*) FROM draws")
    s["n_artifacts"] = q1(con, "SELECT count(*) FROM artifacts")
    s["n_llm_calls"] = q1(con, "SELECT count(*) FROM llm_calls")
    s["n_spans"] = q1(con, "SELECT count(*) FROM spans")
    s["db_mb"] = round(db.stat().st_size / 1e6, 1)

    # --- dose size -----------------------------------------------------------
    # Two denominators, both reported. "All draws" includes recency-only draws
    # that returned nothing; "non-empty" counts only draws that retrieved. The
    # distinction matters and is the kind of thing a reviewer checks.
    toks = [r[0] for r in con.execute(
        "SELECT total_tokens FROM draws WHERE total_tokens IS NOT NULL")]
    s["dose_tokens_mean"] = round(statistics.mean(toks), 0) if toks else 0
    s["dose_tokens_median"] = round(statistics.median(toks), 0) if toks else 0
    s["dose_tokens_max"] = max(toks) if toks else 0

    refs = [json.loads(r[0] or "[]") for r in con.execute(
        "SELECT referenced_turn_ids FROM draws")]
    s["mean_ref_turns_all"] = round(statistics.mean([len(r) for r in refs]), 2)
    nonempty = [len(r) for r in refs if r]
    s["mean_ref_turns_nonempty"] = round(statistics.mean(nonempty), 2) if nonempty else 0
    s["n_draws_nonempty"] = len(nonempty)

    # --- context reduction -------------------------------------------------
    # The only comparison this project makes: the assembled context against the
    # session prefix it stands in for, both from STORED token counts. This
    # compares Syringe to the same session without memory, not to another
    # system, so it carries no ranking claim and no baseline is implied.
    ratios = []
    for dose, full in con.execute("""
            SELECT d.total_tokens,
                   (SELECT SUM(t.token_count) FROM turns t
                     WHERE t.session_id = d.session_id
                       AND t.turn_id < d.at_turn_count)
            FROM draws d WHERE d.total_tokens > 0"""):
        if dose and full:
            ratios.append(full / dose)
    if ratios:
        s["ctx_reduction_mean"] = round(statistics.mean(ratios), 1)
        s["ctx_reduction_max"] = round(max(ratios), 1)
    s["full_prefix_tokens_mean"] = round(q1(con, """
        SELECT AVG(f) FROM (SELECT (SELECT SUM(t.token_count) FROM turns t
            WHERE t.session_id = d.session_id AND t.turn_id < d.at_turn_count) AS f
          FROM draws d WHERE d.total_tokens > 0)""") or 0, 0)

    # How often retrieval had to reach past the recent window at all.
    s["draws_reaching_ge10"] = q1(con, """
        SELECT count(*) FROM draws
        WHERE json_array_length(referenced_turn_ids) > 0
          AND at_turn_count - (SELECT MIN(value)
              FROM json_each(referenced_turn_ids)) >= 10""")

    # --- cost: LLM calls per write and per read ------------------------------
    # op_id joins an llm_call to the ingest/draw that issued it, so these are
    # counted, not estimated.
    # op_id is an opaque uuid, so join through turns/draws rather than matching
    # a prefix -- the turn is the write op, the draw is the read op.
    per_write = q1(con, """
        SELECT AVG(c) FROM (SELECT count(l.id) AS c FROM turns t
        JOIN llm_calls l ON l.op_id = t.op_id GROUP BY t.op_id)""")
    per_read = q1(con, """
        SELECT AVG(c) FROM (SELECT count(l.id) AS c FROM draws d
        JOIN llm_calls l ON l.op_id = d.op_id GROUP BY d.op_id)""")
    s["llm_calls_per_write"] = round(per_write or 0, 2)
    s["llm_calls_per_read"] = round(per_read or 0, 2)
    lat = [r[0] for r in con.execute(
        "SELECT latency_ms FROM llm_calls WHERE latency_ms IS NOT NULL AND latency_ms > 0")]
    s["llm_latency_median_ms"] = round(statistics.median(lat), 0) if lat else 0

    # Per-stage cost profile: which pipeline stage issues how many calls. This
    # is the answer to "what does the memory layer actually cost per turn".
    s["cost_profile"] = [
        f"{r['call_site']}:{r['n']}" for r in con.execute(
            "SELECT call_site, count(*) AS n FROM llm_calls "
            "GROUP BY call_site ORDER BY n DESC LIMIT 6")]

    # --- clusters ------------------------------------------------------------
    s["max_clusters"] = q1(con, "SELECT MAX(n_clusters) FROM snapshots")
    s["mean_routed_clusters"] = round(q1(con, """
        SELECT AVG(json_array_length(routed_clusters)) FROM draws
        WHERE routed_clusters IS NOT NULL""") or 0, 2)

    # --- the hero draw: the one the video and figure are built on ------------
    hero = con.execute("""
        SELECT seq, at_turn_count, query, resolved_query, routed_clusters,
               referenced_turn_ids, total_tokens
        FROM draws WHERE session_id=? AND seq=35""", (HERO,)).fetchone()
    if hero:
        ref = json.loads(hero["referenced_turn_ids"] or "[]")
        s["hero_turn"] = hero["at_turn_count"]
        s["hero_query"] = hero["query"]
        s["hero_resolved"] = hero["resolved_query"]
        s["hero_ref_turns"] = ref
        s["hero_reach"] = hero["at_turn_count"] - min(ref) if ref else 0
        s["hero_tokens"] = hero["total_tokens"]
        s["hero_session_turns"] = q1(
            con, "SELECT n_turns FROM sessions WHERE session_id=?", (HERO,))
    con.close()
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB_DEFAULT)
    ap.add_argument("--tex", type=Path, default=None)
    args = ap.parse_args()

    s = collect(args.db)
    width = max(len(k) for k in s)
    print(f"\n=== demo numbers from {args.db} ===\n")
    for k, v in s.items():
        print(f"  {k:<{width}}  {v}")

    if args.tex:
        # LaTeX macro names cannot contain digits or underscores.
        def camel(k):
            parts = k.split("_")
            return "".join([parts[0]] + [p.capitalize() for p in parts[1:]])
        trans = str.maketrans("0123456789", "OneTwoThrFrFvSxSvEgNn"[:10])
        lines = ["% Generated by scripts/demo_stats.py -- do not edit by hand.",
                 "% Every number in the demo paper comes from here.\n"]
        for k, v in s.items():
            if isinstance(v, (list, dict)):
                v = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            name = camel(k).translate(trans)
            lines.append(f"\\newcommand{{\\{name}}}{{{v}}}")
        args.tex.parent.mkdir(parents=True, exist_ok=True)
        args.tex.write_text("\n".join(lines) + "\n")
        print(f"\nwrote {args.tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
