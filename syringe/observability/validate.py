"""Sequence validator — enforce the harness contract over captured sessions.

The contract (ENGINEERING.md -> "Harness contract"): at most ONE draw between
consecutive ingests. Memory state only changes on ingest, so a second draw
with no intervening ingest is a redundant call and almost always a harness
bug (draw-per-agent-step instead of draw-per-user-turn).

Consecutive INGESTS are allowed: a harness may legitimately ingest several
completed exchanges between draws (e.g. CORAL draws only on gold-annotated
turns for cost reasons, ingesting every turn — memory stays complete, which
is the load-bearing half of the contract).

Run over the whole store:
    python -m syringe.observability.validate            # default db
    python -m syringe.observability.validate path/to.db
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SequenceReport:
    session_id: str
    label: Optional[str]
    sequence: List[str]                  # e.g. ["I0", "D0", "I1", ...]
    double_draws: int = 0                # draws with no intervening ingest
    violations: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.double_draws == 0


def validate_session(db_path: str, session_id: str,
                     label: Optional[str] = None) -> SequenceReport:
    """Reconstruct the interleaved ingest/draw event order (by wall-clock
    capture time) and check the one-draw-per-ingest-interval invariant."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    events = []
    for t in con.execute(
            "SELECT created_at, turn_id FROM turns WHERE session_id=?",
            (session_id,)):
        events.append((t["created_at"], "I", t["turn_id"]))
    for d in con.execute(
            "SELECT created_at, seq FROM draws WHERE session_id=?",
            (session_id,)):
        events.append((d["created_at"], "D", d["seq"]))
    con.close()
    events.sort()

    report = SequenceReport(session_id=session_id, label=label,
                            sequence=[f"{k}{i}" for _, k, i in events])
    last_kind = None
    for _, kind, idx in events:
        if kind == "D" and last_kind == "D":
            report.double_draws += 1
            report.violations.append(
                f"draw seq={idx} follows a draw with no intervening ingest")
        last_kind = kind
    return report


def validate_store(db_path: str, limit: Optional[int] = None,
                   ) -> List[SequenceReport]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    q = "SELECT session_id, label FROM sessions ORDER BY created_at DESC"
    if limit:
        q += f" LIMIT {int(limit)}"
    sessions = [(r["session_id"], r["label"]) for r in con.execute(q)]
    con.close()
    return [validate_session(db_path, sid, label) for sid, label in sessions]


def main(argv: Optional[List[str]] = None) -> int:
    import sys
    args = argv if argv is not None else sys.argv[1:]
    from .store import default_db_path
    db = args[0] if args else str(default_db_path())
    reports = validate_store(db)
    bad = [r for r in reports if not r.ok]
    for r in reports:
        mark = "OK  " if r.ok else "FAIL"
        seq = " ".join(r.sequence[:24]) + (" ..." if len(r.sequence) > 24 else "")
        print(f"[{mark}] {r.label or r.session_id:<32} {seq}")
        for v in r.violations[:3]:
            print(f"        {v}")
    print(f"\n{len(reports) - len(bad)}/{len(reports)} sessions conform "
          f"to the harness contract")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
