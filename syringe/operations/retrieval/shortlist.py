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
