#!/usr/bin/env python3
"""Give a captured session's topic clusters readable names.

Syringe labels a cluster with `summarization.cluster_label`, which is keyword
extraction over the first turn's text and needs no model call. That is the right
default at write time -- it costs nothing and runs on every turn -- but it
produces labels like "How Many Models Does" and "Can You List How", which are
question fragments rather than topic names and read badly on screen.

This runs ONCE over a finished capture and asks a model to name each cluster from
its summary and its turns. It rewrites only the label; summaries, membership and
every recorded decision are untouched, so nothing a viewer inspects is altered.

    python scripts/relabel_clusters.py --session ses_...            # one session
    python scripts/relabel_clusters.py --db demo/observability.db   # all of them
    python scripts/relabel_clusters.py --dry-run                    # show only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

PROMPT = """Name this topic from a conversation, in 2-4 words.

It is one thread of a longer session, and the name is shown inside a small
circle in a diagram, so it must be short, specific, and read as a noun phrase.

Rules:
- Title Case. No trailing punctuation.
- Never phrase it as a question ("How Many Rooms" is wrong; "Room Capacity" is right).
- Name the SUBJECT, not the action ("Querying Instructors" is wrong;
  "Instructor Workloads" is right).
- Be specific to this thread so it is distinguishable from sibling topics.

Summary of the thread:
{summary}

What the turns asked:
{turns}

Reply with the name only."""


def load_key() -> str | None:
    k = os.environ.get("OPENAI_API_KEY")
    if k:
        return k
    env = Path(".env")
    if env.exists():
        m = re.search(r'OPENAI_API_KEY\s*=\s*["\']?([^"\'\s]+)', env.read_text())
        if m:
            return m.group(1)
    return None


def name_topic(key: str, summary: str, turns: list[str], model: str) -> str | None:
    import urllib.request
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(
            summary=(summary or "")[:700],
            turns="\n".join(f"- {t[:110]}" for t in turns[:8]) or "(none)")}],
        "max_completion_tokens": 24,
    }).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=60))
        name = (d["choices"][0]["message"]["content"] or "").strip().strip('".')
        # A model that ignores the length rule would break the bubble layout.
        return name if name and len(name) <= 40 else None
    except Exception as e:
        print(f"    ! {e}", file=sys.stderr)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="demo/observability.db")
    ap.add_argument("--session", action="append", default=None)
    ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = load_key()
    if not key and not args.dry_run:
        print("OPENAI_API_KEY not found", file=sys.stderr)
        return 1

    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    sessions = args.session or [r["session_id"] for r in
                                con.execute("SELECT session_id FROM sessions")]

    for sid in sessions:
        # The newest snapshot holds the final cluster set; earlier snapshots are
        # the same clusters at earlier points, so one naming pass serves them all.
        row = con.execute("""SELECT clusters FROM snapshots WHERE session_id=?
                             ORDER BY turn_count DESC LIMIT 1""", (sid,)).fetchone()
        if not row:
            continue
        clusters = json.loads(row["clusters"] or "[]")
        turns = {r["turn_id"]: (r["user_query"] or "")
                 for r in con.execute(
                     "SELECT turn_id, user_query FROM turns WHERE session_id=?", (sid,))}

        print(f"\n{sid}  ({len(clusters)} topics)")
        renames: dict[str, str] = {}
        for c in clusters:
            cid, old = c.get("cluster_id"), c.get("label") or ""
            qs = [turns.get(t, "") for t in (c.get("turn_ids") or [])]
            new = None if args.dry_run else name_topic(key, c.get("summary", ""), qs, args.model)
            print(f"   {cid:12s} {old:34s} -> {new or '(unchanged)'}")
            if new:
                renames[cid] = new

        if not renames:
            continue

        # Rewrite the label in EVERY snapshot, so a cluster keeps its name while
        # the timeline is scrubbed rather than changing as you move.
        for snap in con.execute(
                "SELECT rowid, clusters FROM snapshots WHERE session_id=?", (sid,)).fetchall():
            cs = json.loads(snap["clusters"] or "[]")
            touched = False
            for c in cs:
                if c.get("cluster_id") in renames:
                    c["label"] = renames[c["cluster_id"]]
                    touched = True
            if touched:
                con.execute("UPDATE snapshots SET clusters=? WHERE rowid=?",
                            (json.dumps(cs), snap["rowid"]))
        con.commit()
        print(f"   updated {len(renames)} labels across all snapshots")

    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
