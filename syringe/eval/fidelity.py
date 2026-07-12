"""F1 — numeric-fidelity probes (the hallucination figure).

After a long tool session, ask: "what EXACTLY was <column> for <row-key> in the
result of the query about <anchor> (turn k)?" Gold comes from the captured
Tier-3 artifact's ``raw_content`` (the observability layer stores full rows),
so probe generation is deterministic and free. Conditions answer from their own
assembled context; a summarizing baseline paraphrases or invents the value,
Syringe's artifact tier replays it verbatim.

Metrics per condition: exact-value accuracy, fabrication rate (a confident
wrong value), abstention rate ("I don't know").
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FidelityProbe:
    session_id: str
    turn_id: int
    question: str
    gold_value: str
    sql: str = ""
    row_key: str = ""
    column_idx: int = 0


def _numericish(v: Any) -> bool:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return True
    return isinstance(v, str) and bool(re.fullmatch(r"-?\d+(\.\d+)?", v.strip()))


def generate_probes(db_path: str, session_ids: Optional[List[str]] = None,
                    per_session: int = 5, seed: int = 13) -> List[FidelityProbe]:
    """Build probes from captured SQL artifacts ({sql, rows} raw_content).

    A probe targets a NUMERIC cell in a multi-column row: the first cell is the
    row key ("for 'ford'"), the chosen numeric cell is the gold. Artifacts with
    a single row+col or no numeric cells are skipped."""
    rng = random.Random(seed)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    q = "SELECT session_id, turn_id, raw_content FROM artifacts"
    args: tuple = ()
    if session_ids:
        q += f" WHERE session_id IN ({','.join('?' * len(session_ids))})"
        args = tuple(session_ids)
    probes: List[FidelityProbe] = []
    by_session: Dict[str, List[FidelityProbe]] = {}
    for r in con.execute(q, args):
        try:
            raw = json.loads(r["raw_content"])
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        rows, sql = raw.get("rows"), raw.get("sql") or ""
        if not (isinstance(rows, list) and rows):
            continue
        for row in rows:
            if not (isinstance(row, (list, tuple)) and len(row) >= 2):
                continue
            numeric_cols = [i for i, v in enumerate(row) if i > 0 and _numericish(v)]
            if not numeric_cols:
                continue
            ci = rng.choice(numeric_cols)
            key = str(row[0])
            probes.append(FidelityProbe(
                session_id=r["session_id"], turn_id=r["turn_id"] or 0,
                question=(f"Earlier in this session (turn {r['turn_id']}), a SQL "
                          f"query returned a result including a row for "
                          f"'{key}'. What EXACT numeric value did that result "
                          f"contain for '{key}' (column {ci + 1} of the row)? "
                          f"Answer with the number only, or 'unknown' if you "
                          f"cannot recall it."),
                gold_value=str(row[ci]).strip(),
                sql=sql, row_key=key, column_idx=ci))
            break  # at most one probe per artifact (diversity over depth)
    con.close()
    # cap per session, deterministic sample
    for p in probes:
        by_session.setdefault(p.session_id, []).append(p)
    out: List[FidelityProbe] = []
    for sid in sorted(by_session):
        arr = by_session[sid]
        rng.shuffle(arr)
        out.extend(arr[:per_session])
    return out


_ABSTAIN = re.compile(r"\b(unknown|don'?t know|cannot recall|not sure|no idea)\b",
                      re.IGNORECASE)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class FidelityScore:
    n: int = 0
    exact: int = 0
    fabricated: int = 0
    abstained: int = 0
    details: List[dict] = field(default_factory=list)

    @property
    def exact_acc(self) -> float:
        return self.exact / self.n if self.n else 0.0

    @property
    def fabrication_rate(self) -> float:
        return self.fabricated / self.n if self.n else 0.0

    def __str__(self):
        return (f"n={self.n} exact={self.exact_acc:.3f} "
                f"fabricated={self.fabrication_rate:.3f} "
                f"abstained={self.abstained / self.n if self.n else 0:.3f}")


def score_answer(pred: str, gold_value: str) -> str:
    """'exact' | 'abstain' | 'fabricated'. A confident wrong number is a
    fabrication — the failure mode the artifact tier exists to prevent."""
    pred = (pred or "").strip()
    if _ABSTAIN.search(pred):
        return "abstain"
    nums = _NUM.findall(pred)
    gold = gold_value.strip()
    for n in nums:
        try:
            if float(n) == float(gold):
                return "exact"
        except ValueError:
            continue
    return "fabricated" if nums else "abstain"


def score_probes(preds: Dict[int, str], probes: List[FidelityProbe]) -> FidelityScore:
    """``preds``: probe index -> model answer."""
    s = FidelityScore()
    for i, p in enumerate(probes):
        pred = preds.get(i, "")
        verdict = score_answer(pred, p.gold_value)
        s.n += 1
        s.exact += verdict == "exact"
        s.fabricated += verdict == "fabricated"
        s.abstained += verdict == "abstain"
        s.details.append({"session": p.session_id, "turn": p.turn_id,
                          "gold": p.gold_value, "pred": pred[:120],
                          "verdict": verdict})
    return s
