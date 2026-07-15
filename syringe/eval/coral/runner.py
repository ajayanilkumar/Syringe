"""CORAL runner — conversational-retrieval recall@k under interference.

The task: at each gold-annotated turn, form a RETRIEVAL QUERY from the
conversation so far and retrieve from the 200K-passage corpus (BM25). The
context-management condition is the only variable — the retriever is fixed —
so recall@k isolates how well each condition recovers the turn's thread:

  raw            question only (no context; lower bound)
  full_history   every prior turn + question
  recent_window  last-k turns + question
  syringe        Syringe ingests the stream; the query is the v4 router's
                 resolved_query (+ query entities) — memory-informed rewriting
  gold_rewrite   the benchmark's human-quality standalone rewrite (upper bound)

Interleaved sessions (group_size source conversations woven round-robin) make
recent_window actively misleading (neighbors are other topics) — the
interference regime the paper's thesis lives on.

DRAW POLICY (harness contract, ENGINEERING.md rule 5): every turn is INGESTED
(memory stays complete), but draws fire only on gold-annotated turns — the
draw is the measurement here, and drawing on unannotated turns is API spend
with zero metric value. This is a documented protocol choice, not a
sequencing bug; the captured sequence legitimately shows I-runs between draws.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .loader import CoralSession, CoralTurn


# --------------------------------------------------------------------------- #
# Fixed retriever (BM25 over the passage corpus)
# --------------------------------------------------------------------------- #

_TOK = re.compile(r"[a-z0-9']+")


def _tok(text: str) -> List[str]:
    return _TOK.findall((text or "").lower())


class BM25Index:
    """Vectorized Okapi BM25 over a scipy CSR doc-term matrix.

    rank_bm25's per-query get_scores is O(corpus) in Python — ~minutes/query at
    200K passages. Here scoring is one sparse-column gather per query term
    (milliseconds), and the built index is cached to disk beside the corpus so
    repeat runs skip the ~1-2 min build."""

    K1, B = 1.5, 0.75

    def __init__(self, corpus: Dict[str, str], cache_path: str | None = None):
        import numpy as np
        import pickle
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                state = pickle.load(f)
            self.pids, self.vocab, self.idf, self.tf, self.norm = state
            return
        from scipy.sparse import csr_matrix
        self.pids = list(corpus.keys())
        self.vocab: Dict[str, int] = {}
        indptr, indices, data = [0], [], []
        doc_lens = []
        for pid in self.pids:
            counts: Dict[int, int] = {}
            toks = _tok(corpus[pid])
            doc_lens.append(len(toks))
            for t in toks:
                tid = self.vocab.setdefault(t, len(self.vocab))
                counts[tid] = counts.get(tid, 0) + 1
            indices.extend(counts.keys())
            data.extend(counts.values())
            indptr.append(len(indices))
        n_docs = len(self.pids)
        tf = csr_matrix((data, indices, indptr), dtype=np.float32,
                        shape=(n_docs, len(self.vocab))).tocsc()
        doc_lens = np.asarray(doc_lens, dtype=np.float32)
        avgdl = max(1.0, float(doc_lens.mean()))
        # Okapi idf (floored at 0 to avoid negative common-term scores).
        df = np.diff(tf.indptr)
        self.idf = np.maximum(
            0.0, np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)).astype(np.float32)
        # Per-doc length normalization denominator component.
        self.norm = (self.K1 * (1.0 - self.B + self.B * doc_lens / avgdl)).astype(np.float32)
        self.tf = tf
        if cache_path:
            import pickle
            with open(cache_path, "wb") as f:
                pickle.dump((self.pids, self.vocab, self.idf, self.tf, self.norm), f)

    def search(self, query: str, k: int = 20) -> List[str]:
        import numpy as np
        scores = np.zeros(len(self.pids), dtype=np.float32)
        for t in set(_tok(query)):
            tid = self.vocab.get(t)
            if tid is None:
                continue
            col = self.tf.getcol(tid)
            rows = col.indices
            f = col.data
            scores[rows] += self.idf[tid] * f * (self.K1 + 1.0) / (f + self.norm[rows])
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]
        return [self.pids[i] for i in top]


# --------------------------------------------------------------------------- #
# Context-management conditions -> retrieval query
# --------------------------------------------------------------------------- #

class QueryContext:
    """Contract: observe every turn in stream order; produce a retrieval query
    for the current question BEFORE its turn is recorded."""

    def reset(self) -> None: ...

    def query(self, turn: CoralTurn) -> str:
        return turn.question

    def record(self, turn: CoralTurn) -> None: ...


class RawQuestion(QueryContext):
    pass


class FullHistory(QueryContext):
    def __init__(self, max_chars: int = 8000):
        self.max_chars = max_chars
        self._hist: List[str] = []

    def reset(self):
        self._hist = []

    def query(self, turn: CoralTurn) -> str:
        ctx = " ".join(self._hist)[-self.max_chars:]
        return f"{ctx} {turn.question}".strip()

    def record(self, turn: CoralTurn):
        self._hist.append(f"{turn.question} {turn.response}")


class RecentWindow(QueryContext):
    def __init__(self, k: int = 3):
        self.k = k
        self._hist: List[str] = []

    def reset(self):
        self._hist = []

    def query(self, turn: CoralTurn) -> str:
        ctx = " ".join(self._hist[-self.k:])
        return f"{ctx} {turn.question}".strip()

    def record(self, turn: CoralTurn):
        self._hist.append(f"{turn.question} {turn.response}")


class GoldRewrite(QueryContext):
    def query(self, turn: CoralTurn) -> str:
        return turn.gold_rewrite or turn.question


class SyringeQuery(QueryContext):
    """Syringe as the query-former: ingest the stream; at question time the v4
    router resolves the question to self-contained form over the routed memory.
    The retrieval query = resolved_query + query entities (exact terms help
    BM25). Uses draw() so the full read path (routing + resolution) runs."""

    def __init__(self, embedding_model, config, summary_llm=None,
                 reasoning_llm=None, observe_label: Optional[str] = None,
                 use_entities: bool = True):
        self._embed = embedding_model
        self._config = config
        self._summary_llm = summary_llm
        self._reasoning_llm = reasoning_llm
        self._observe_label = observe_label
        # Ablation arm (syringe_no_entities): retrieval query = resolved_query
        # only, no query-entity expansion — attributes how much of the win is
        # resolution vs exact-term expansion.
        self.use_entities = use_entities
        self.sg = None

    def reset(self):
        from syringe import Syringe
        from syringe.protocols.research import ResearchProtocol
        self.sg = Syringe(protocol=ResearchProtocol(),
                          embedding_model=self._embed, config=self._config,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=self._observe_label)

    def query(self, turn: CoralTurn) -> str:
        dose = self.sg.draw(turn.question)
        rt = (dose.metadata or {}).get("route_trace")
        resolved = getattr(rt, "resolved_query", None) or turn.question
        if not self.use_entities:
            return resolved.strip()
        ents = " ".join(getattr(rt, "query_entities", []) or [])
        return f"{resolved} {ents}".strip()

    def record(self, turn: CoralTurn):
        self.sg.inject(turn.question, agent_response=turn.response)


# --------------------------------------------------------------------------- #
# Eval loop
# --------------------------------------------------------------------------- #

@dataclass
class CoralResult:
    condition: str
    n_scored: int = 0
    recall: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    details: List[dict] = field(default_factory=list)

    def __str__(self):
        rec = " ".join(f"r@{k}={v:.3f}" for k, v in sorted(self.recall.items()))
        return f"{self.condition:>14} | {rec} | mrr={self.mrr:.3f} | n={self.n_scored}"


def run_condition(name: str, ctx: QueryContext, sessions: List[CoralSession],
                  index: BM25Index, ks=(5, 10, 20), verbose: bool = True,
                  ) -> CoralResult:
    res = CoralResult(condition=name)
    hits = {k: 0.0 for k in ks}
    rr_sum = 0.0
    for si, sess in enumerate(sessions):
        ctx.reset()
        for turn in sess.turns:
            if turn.gold_pids:
                q = ctx.query(turn)
                top = index.search(q, k=max(ks))
                gold = set(turn.gold_pids)
                for k in ks:
                    hits[k] += len(gold & set(top[:k])) / len(gold)
                rank = next((i + 1 for i, p in enumerate(top) if p in gold), None)
                rr_sum += (1.0 / rank) if rank else 0.0
                res.n_scored += 1
                res.details.append({
                    "sample_id": turn.sample_id, "session": sess.session_id,
                    "query": q[:300], "gold": sorted(gold),
                    "top10": top[:10], "rank": rank,
                })
            ctx.record(turn)
        if verbose:
            r10 = hits.get(10, 0.0) / max(1, res.n_scored)
            print(f"  [{si + 1}/{len(sessions)}] {name}: "
                  f"scored={res.n_scored} r@10={r10:.3f}")
    n = max(1, res.n_scored)
    res.recall = {k: hits[k] / n for k in ks}
    res.mrr = rr_sum / n
    return res
