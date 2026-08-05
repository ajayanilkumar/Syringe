"""Multi-query expansion for the within-cluster turn shortlist.

The problem this solves
-----------------------
The shortlist scores every candidate turn against ONE query embedding. A turn
that says the same thing in different words scores low and never reaches the
LLM selector, which then cannot pick it. Measured on LoCoMo N=1 (419 turns,
199 QA): 29 of 62 non-adversarial failures were SELECTOR failures -- the gold
turn was in the routed cluster but did not survive into the selector's view,
or was not chosen from it. multi_hop was worst (12 of 18 zero-scores), which
is the expected shape: a multi-hop question phrases the link differently from
either turn it needs.

The approach
------------
Generate a handful of alternative phrasings of the resolved query, embed each,
and score every candidate against ALL of them, keeping the best score per
candidate (max-pooling). A turn only has to match ONE phrasing to survive, so
lexical/semantic near-misses stop being fatal. This is the standard
multi-query retrieval trick (RAG-Fusion / MultiQueryRetriever), applied at the
shortlist stage rather than over a whole corpus.

Cost: ONE extra summary-tier LLM call per draw (the paraphrases) plus one
embedding call. Both are cheap relative to the router + selector + narrator
calls already in the draw path.

Deliberate choices
------------------
* Max-pool, not mean. A turn that matches variant 3 strongly and variants 1-2
  weakly SHOULD survive -- averaging would bury it, which is the exact failure
  being fixed.
* The ORIGINAL query is always variant 0, so expansion can only add candidates,
  never lose one the single-query path would have found.
* Paraphrases are generated from the RESOLVED query (anaphora already filled),
  otherwise variants inherit the ambiguity instead of clarifying it.
* Failure is non-fatal: any error returns just the original query, degrading to
  exactly the previous behaviour.
"""
from __future__ import annotations

from typing import List, Optional

_PROMPT = """A retrieval system will search a conversation history for turns \
relevant to this query. Different turns may express the same fact in very \
different words, so one phrasing alone misses evidence.

QUERY: {query}

Write {n} ALTERNATIVE phrasings that would retrieve the SAME evidence. Vary the \
vocabulary and the angle, not the meaning:
- use synonyms and everyday paraphrases for the key terms
- if the query names a specific thing, add a phrasing using the broader category \
(and vice versa)
- if it asks WHEN/WHERE/WHY/HOW OFTEN, add a phrasing that states the fact being \
asked about rather than asking for it, since the source turn is a statement
- keep every proper noun, name, and date EXACTLY as written -- those are the \
strongest retrieval signal and must not be paraphrased away

Do NOT answer the query. Do NOT narrow it or add facts not in it. Each variant \
must stand alone as a search query."""


def expand_query(query: str, syringe, n: int = 3) -> List[str]:
    """Return [original] + up to n paraphrases. Never raises."""
    if not query or not str(query).strip():
        return [query]
    cfg = getattr(syringe, "config", None)
    if not getattr(cfg, "multi_query", False):
        return [query]
    n = max(1, int(getattr(cfg, "multi_query_variants", n)))
    try:
        from ...schemas import QueryVariants
        llm = getattr(syringe, "summary_llm", None) or getattr(syringe, "llm", None)
        if llm is None:
            return [query]
        out = llm.generate_structured(
            _PROMPT.format(query=query, n=n), QueryVariants,
            max_tokens=64 + 48 * n)
        seen = {str(query).strip().lower()}
        variants = [query]
        for v in (out.variants or []):
            v = (v or "").strip()
            if v and v.lower() not in seen:
                seen.add(v.lower())
                variants.append(v)
            if len(variants) > n:
                break
        return variants
    except Exception:
        return [query]                       # degrade to single-query retrieval


def pooled_scores(variant_embeddings: List, candidate_embeddings: List,
                  cosine) -> Optional[List[float]]:
    """Best similarity to ANY variant, per candidate (max-pool).

    Max, not mean: a candidate that matches one phrasing strongly is exactly
    what expansion is for, and averaging over variants it does NOT match would
    bury it.
    """
    if not variant_embeddings or not candidate_embeddings:
        return None
    best: List[float] = []
    for ce in candidate_embeddings:
        if ce is None:
            best.append(-1.0)
            continue
        s = -1.0
        for ve in variant_embeddings:
            if ve is None:
                continue
            try:
                s = max(s, float(cosine(ve, ce)))
            except Exception:
                continue
        best.append(s)
    return best
