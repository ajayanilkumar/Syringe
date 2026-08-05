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


def hybrid_shortlist(candidates: Sequence[C], cap: int = 0, *,
                     query: str,
                     query_embedding: Optional[np.ndarray],
                     candidate_embeddings: Sequence[Optional[np.ndarray]],
                     candidate_texts: Sequence[str],
                     semantic_weight: float = 0.65,
                     keep_threshold: float = 0.3,
                     extra_query_embeddings: Optional[Sequence[np.ndarray]] = None,
                     extra_query_texts: Optional[Sequence[str]] = None) -> List[C]:
    """THRESHOLD filter, not a top-k. Everything scoring >= ``keep_threshold``
    reaches the selector; nothing is truncated.

    The selector is the stage authorised to choose turns, so this stage's only
    job is to drop what is not about the query at all. A cap would mean an
    embedding+BM25 score silently deciding what the LLM never gets to see --
    which is the same failure as embedding-based routing, one layer down.
    ``cap`` is retained only as an explicit escape hatch (0 = no cap) and is
    off by default.

    SCORING, and why it is not min-max on both sides:

        blended = w * cosine + (1 - w) * minmax(bm25)

    Cosine enters RAW so the threshold means something absolute. Min-maxing it
    would make the best candidate 1.0 and the worst 0.0 *regardless of whether
    either is relevant*, so a "0.3 threshold" would keep a fixed fraction of
    whatever was passed in rather than everything genuinely related -- on a
    cluster of uniformly irrelevant turns it would still admit the top 70%.
    BM25 has no natural scale, so it is min-maxed and contributes only as a
    relative lexical boost; a turn cannot pass on BM25 alone unless it is also
    semantically close, which is what we want from an exact-term rescue.

    With w=0.65 and no lexical match, a turn needs cosine >= ~0.46 to pass at
    0.3. A strong lexical match adds up to 0.35, so an exact-term hit can carry
    a turn whose embedding is weaker -- the proper-noun rescue this blend exists
    for.
    """
    items = list(candidates)
    if not items:
        return items
    # No usable signal on either side -> the filter cannot judge, so it must not
    # filter. Dropping candidates here would be arbitrary, not selective.
    if query_embedding is None and not (query or "").strip():
        return items

    n = len(items)
    # MULTI-QUERY: score against the original query AND any alternative
    # phrasings, keeping the BEST match per candidate (max-pool). A turn that
    # states the same fact in different words scores low against one phrasing
    # and never reaches the selector; it only has to match ONE variant to
    # survive. Max rather than mean on purpose -- averaging over the variants a
    # turn does NOT match would bury exactly the candidate this rescues.
    _q_embs = [query_embedding] if query_embedding is not None else []
    if extra_query_embeddings:
        _q_embs += [e for e in extra_query_embeddings if e is not None]
    if _q_embs:
        sem = np.max(np.vstack([
            np.array([cosine_similarity(qe, e) if e is not None else 0.0
                      for e in candidate_embeddings])
            for qe in _q_embs]), axis=0)
    else:
        sem = np.zeros(n)
    _q_texts = [query] if query else []
    if extra_query_texts:
        _q_texts += [t for t in extra_query_texts if t]
    if _q_texts:
        lex = np.max(np.vstack([_bm25_scores(t, candidate_texts) for t in _q_texts]), axis=0)
    else:
        lex = np.zeros(n)

    blended = semantic_weight * sem + (1 - semantic_weight) * _minmax(lex)

    kept = [i for i in range(n) if blended[i] >= keep_threshold]
    if not kept:
        # Nothing cleared the bar. The router already judged this thread
        # relevant, so returning an empty candidate set would guarantee an empty
        # dose -- keep the single best rather than nothing.
        kept = [int(np.argmax(blended))]
    if cap and len(kept) > cap:
        kept = sorted(kept, key=lambda i: blended[i], reverse=True)[:cap]
    return [items[i] for i in sorted(kept)]
