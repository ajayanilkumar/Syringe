"""CORAL loader — conversations, per-turn gold passage ids (qrel), gold
rewrites, and the passage corpus.

Files (data/coral/):
  new_test_conversation.json  list[{conv_id, turns:[{turn_id, question,
                              response, golden_docs_pids}]}]
  new_test_qrel.trec          "{conv_id}_{turn_id} 0 {pid} 1" per gold passage
  test_rewrite_new.jsonl      {"sample_id": "{conv_id}_{turn_id}", "rewrite": ...}
                              (the benchmark's gold standalone rewrite — used as
                              an upper-bound condition, never fed to Syringe)
  passage_corpus.json         the 200K-passage retrieval corpus
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_DIR = os.path.join("data", "coral")


@dataclass
class CoralTurn:
    conv_id: str
    turn_id: int                      # 1-based within its source conversation
    question: str
    response: str
    gold_pids: List[str] = field(default_factory=list)
    gold_rewrite: Optional[str] = None

    @property
    def sample_id(self) -> str:
        return f"{self.conv_id}_{self.turn_id}"


@dataclass
class CoralSession:
    """One eval session: a sequence of turns (possibly interleaved from several
    source conversations)."""
    session_id: str
    turns: List[CoralTurn]
    n_sources: int = 1


def _load_qrels(path: str) -> Dict[str, List[str]]:
    gold: Dict[str, List[str]] = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                gold.setdefault(parts[0], []).append(parts[2])
    return gold


def _load_rewrites(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["sample_id"]] = (r.get("rewrite") or "").strip()
    return out


def load_coral(data_dir: str = DEFAULT_DIR, limit: Optional[int] = None,
               ) -> List[CoralSession]:
    """Load CORAL test conversations as single-source sessions.

    Gold pids come from the qrel file (authoritative), falling back to the
    inline golden_docs_pids. Turns without gold are kept (they still form the
    conversational context) but are skipped at scoring time."""
    conv_path = os.path.join(data_dir, "new_test_conversation.json")
    with open(conv_path) as f:
        raw = json.load(f)
    qrels = _load_qrels(os.path.join(data_dir, "new_test_qrel.trec"))
    rewrites = _load_rewrites(os.path.join(data_dir, "test_rewrite_new.jsonl"))

    sessions: List[CoralSession] = []
    for conv in raw[: limit or len(raw)]:
        cid = conv["conv_id"]
        turns = []
        for t in conv.get("turns", []):
            sample = f"{cid}_{t['turn_id']}"
            pids = qrels.get(sample) or [str(p) for p in (t.get("golden_docs_pids") or [])]
            turns.append(CoralTurn(
                conv_id=cid, turn_id=t["turn_id"],
                question=(t.get("question") or "").strip(),
                response=(t.get("response") or "").strip(),
                gold_pids=pids,
                gold_rewrite=rewrites.get(sample),
            ))
        if turns:
            sessions.append(CoralSession(session_id=cid, turns=turns))
    return sessions


def interleave_sessions(sessions: List[CoralSession], group_size: int = 4,
                        seed: int = 13) -> List[CoralSession]:
    """Weave ``group_size`` source conversations into one long session,
    round-robin (the CoSQL-Long interleave design): consecutive turns belong to
    DIFFERENT topics, so answering/retrieving for a turn requires recovering
    its own thread across the interference. Turn identity (conv_id, turn_id)
    is preserved, so the published gold passages still map."""
    import random
    rng = random.Random(seed)
    pool = list(sessions)
    rng.shuffle(pool)
    out: List[CoralSession] = []
    for i in range(0, len(pool) - group_size + 1, group_size):
        group = pool[i:i + group_size]
        queues = [list(s.turns) for s in group]
        woven: List[CoralTurn] = []
        while any(queues):
            for q in queues:
                if q:
                    woven.append(q.pop(0))
        out.append(CoralSession(
            session_id="+".join(s.session_id for s in group),
            turns=woven, n_sources=len(group)))
    return out


def load_corpus(data_dir: str = DEFAULT_DIR) -> Dict[str, str]:
    """pid -> passage text for the ~200K-passage retrieval corpus.

    File is JSONL: one {"ref_id": int, "ref_string": str} per line; ref_id is
    the pid space the qrels reference."""
    path = os.path.join(data_dir, "passage_corpus.json")
    corpus: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            corpus[str(row["ref_id"])] = row.get("ref_string") or ""
    return corpus
