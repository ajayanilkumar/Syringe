#!/usr/bin/env python3
"""Freeze a small, self-contained observability DB for the AAAI-27 demo.

Why this exists: the full v3 capture is 310 MB across 401 sessions. The demo
needs a handful of curated sessions that ship with the repo, load instantly at a
conference booth with no network, and -- critically -- are the SAME artifact the
paper's numbers are computed from. One DB, one set of numbers.

    python scripts/build_demo_db.py            # writes demo/observability.db

Pick sessions by id with --session (repeatable); defaults to the curated set.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

SRC_DEFAULT = Path("_local/results/runs/v3/syringe_home/observability.db")
OUT_DEFAULT = Path("demo/observability.db")

# Curated demo set. The hero session is first: a 37-turn interleaved CoSQL
# session where a 3-word query at turn 36 ("what are those?") resolves against a
# turn-4 artifact. Others give the walkthrough variety (different databases, and
# one session per topic count) without bloating the file.
CURATED = [
    "ses_796e88b451b1473c993e0af036f94537",  # hero: car_1, 37 turns, 32-turn reach
    "ses_354c756691834d3f9f86e55a678264fa",  # world_1, 39 turns, 8 clusters
    "ses_6b3ec7b26e8246f2aaa478d606c765f3",  # car_1, 37 turns
    "ses_319fbf4134b24f30ab83a66eb49c3e63",  # battle_death, 34 turns
]

# Every table that is keyed by session_id, so a copy is complete per session.
SESSION_TABLES = ["turns", "draws", "snapshots", "artifacts", "spans", "llm_calls"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--session", action="append", default=None,
                    help="session id to include (repeatable); defaults to the curated set")
    args = ap.parse_args()

    if not args.src.exists():
        print(f"source DB not found: {args.src}", file=sys.stderr)
        return 1
    sessions = args.session or CURATED

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()

    # Start from a schema-only copy so the demo DB is byte-compatible with the
    # store the server expects -- no migration, no schema drift.
    src = sqlite3.connect(f"file:{args.src}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    schema = [r[0] for r in src.execute(
        "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL").fetchall()]

    out = sqlite3.connect(str(args.out))
    for stmt in schema:
        try:
            out.execute(stmt)
        except sqlite3.OperationalError:
            pass  # sqlite_sequence and friends are created implicitly

    placeholders = ",".join("?" for _ in sessions)
    total = 0
    for table in ["sessions"] + SESSION_TABLES:
        cols = [r["name"] for r in src.execute(f"PRAGMA table_info({table})")]
        if not cols:
            continue
        rows = src.execute(
            f"SELECT * FROM {table} WHERE session_id IN ({placeholders})", sessions
        ).fetchall()
        if rows:
            out.executemany(
                f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                [tuple(r[c] for c in cols) for r in rows],
            )
        print(f"  {table:12s} {len(rows):6d}")
        total += len(rows)

    out.commit()
    out.execute("VACUUM")
    out.close()
    src.close()

    size_mb = args.out.stat().st_size / 1e6
    print(f"\n{args.out}  {size_mb:.1f} MB  ({len(sessions)} sessions, {total} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
