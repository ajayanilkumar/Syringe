"""shortlist-all-if-few / embed-cap-if-many (spec §6.3-NEW).

Given a list of candidates and an optional embedding for each, return a bounded
subset to hand the LLM:

- if len(candidates) <= cap: return ALL (no information lost; full LLM reasoning).
- else: cosine-rank against the query embedding and return the top ``cap``.

Embeddings only *bound* the candidate set; the LLM still makes the selection.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, TypeVar

import numpy as np

from ...utils.similarity import cosine_similarity

C = TypeVar("C")


def shortlist(candidates: Sequence[C], cap: int,
              query_embedding: Optional[np.ndarray] = None,
              candidate_embeddings: Optional[Sequence[Optional[np.ndarray]]] = None,
              ) -> List[C]:
    """Return at most ``cap`` candidates.

    If the set already fits, return it unchanged. Otherwise rank by cosine
    similarity to ``query_embedding`` (candidates without an embedding sort last).
    """
    items = list(candidates)
    if len(items) <= cap:
        return items
    if query_embedding is None or candidate_embeddings is None:
        # No embeddings to rank with -> keep the most recent ``cap`` (stable, cheap).
        return items[-cap:]

    scored: List[Tuple[float, int]] = []
    for i, emb in enumerate(candidate_embeddings):
        sim = cosine_similarity(query_embedding, emb) if emb is not None else -1.0
        scored.append((sim, i))
    scored.sort(key=lambda t: t[0], reverse=True)
    keep_idx = sorted(i for _, i in scored[:cap])  # preserve original order
    return [items[i] for i in keep_idx]


def _tokenize(text: str) -> List[str]:
    """Cheap word tokenizer for BM25 (lowercase alphanumeric runs)."""
    import re
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _bm25_scores(query: str, docs: Sequence[str],
                 k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Standard BM25 score of ``query`` against each doc. Returns a raw score array
    (not normalized). Pure-Python, no deps — the candidate sets here are small."""
    from collections import Counter
    import math
    q_terms = set(_tokenize(query))
    tok_docs = [_tokenize(d) for d in docs]
    n = len(tok_docs)
    if n == 0:
        return np.zeros(0)
    avgdl = sum(len(d) for d in tok_docs) / n or 1.0
    # document frequency per query term
    df = {t: sum(1 for d in tok_docs if t in d) for t in q_terms}
    scores = np.zeros(n)
    for i, d in enumerate(tok_docs):
        if not d:
            continue
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for t in q_terms:
            if df.get(t, 0) == 0:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            freq = tf.get(t, 0)
            s += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avgdl))
        scores[i] = s
    return scores


def _minmax(x: np.ndarray) -> np.ndarray:
    """Scale to [0,1]; flat arrays -> zeros (no signal)."""
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def hybrid_shortlist(candidates: Sequence[C], cap: int, *,
                     query: str,
                     query_embedding: Optional[np.ndarray],
                     candidate_embeddings: Sequence[Optional[np.ndarray]],
                     candidate_texts: Sequence[str],
                     semantic_weight: float = 0.65,
                     keep_threshold: float = 0.0) -> List[C]:
    """Recall-tuned hybrid shortlist: blend semantic (cosine) and lexical (BM25)
    scores, then keep candidates whose blended score is >= ``keep_threshold`` (up to
    a safety ``cap``). Unlike the plain top-k ``shortlist``, this is tuned for RECALL:
    a low threshold lets through anything plausibly relevant, and BM25 rescues exact
    terms (proper nouns, specific phrases) that embeddings smear together.

    If the set already fits within ``cap``, returns it unchanged (no info lost).
    Falls back to pure semantic if texts/query are unavailable.
    """
    items = list(candidates)
    if len(items) <= cap:
        return items

    n = len(items)
    sem = np.array([
        cosine_similarity(query_embedding, e) if (query_embedding is not None and e is not None)
        else 0.0 for e in candidate_embeddings
    ]) if query_embedding is not None else np.zeros(n)
    lex = _bm25_scores(query, candidate_texts) if query else np.zeros(n)

    blended = semantic_weight * _minmax(sem) + (1 - semantic_weight) * _minmax(lex)

    order = sorted(range(n), key=lambda i: blended[i], reverse=True)
    # threshold-first (recall), then cap as a safety bound
    kept = [i for i in order if blended[i] >= keep_threshold][:cap]
    if not kept:                       # threshold too strict -> fall back to top-cap
        kept = order[:cap]
    return [items[i] for i in sorted(kept)]   # preserve original order
