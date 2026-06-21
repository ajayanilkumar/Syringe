"""Layer 1 — cluster router (spec §6.3-NEW).

Shows the LLM the query + candidate cluster summaries (shortlist-all-if-few /
embed-cap-if-many) and asks which cluster(s), if any, to dive into. An empty
result means a new/unrelated topic — no past memory is injected.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np

from ...schemas import ClusterRouteDecision
from .shortlist import shortlist

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """You are routing a user query to the right topic(s) in a session's \
memory. Below are the topic clusters discovered so far, each with a label and a \
rolling summary.

CLUSTERS:
{clusters}

CURRENT QUERY:
{query}

Decide which cluster id(s) the agent must retrieve from to handle this query. \
PRIORITIZE RECALL: if a query could plausibly span or reference MULTIPLE topics, \
include ALL of them — over-including a cluster is cheap, missing the one that \
holds the referenced context causes failure.

CRITICAL: the summaries are LOSSY abstracts — they do NOT list every fact in a \
cluster. Route by whether a cluster is about the right PEOPLE / TOPIC / ENTITIES the \
query concerns, NOT by whether the summary already states the specific answer. If a \
cluster is about the person or subject the query asks about, INCLUDE it even if its \
summary doesn't mention the exact detail — the detail lives in the underlying turns, \
which is exactly what retrieval will fetch. Do NOT reject a clearly on-topic cluster \
just because its summary omits the queried fact. Return an empty list ONLY if NO \
cluster concerns the query's people/topic at all (a genuinely new, unrelated topic). \
Include a brief reasoning."""


def run_cluster_router(query: str, query_embedding: np.ndarray,
                       syringe: "Syringe") -> ClusterRouteDecision:
    cfg = syringe.config
    clusters = list(syringe.clusters.values())
    if not clusters:
        return ClusterRouteDecision(cluster_ids=[], reasoning="No clusters yet.")

    cands = shortlist(
        clusters, cfg.cluster_shortlist_cap,
        query_embedding=query_embedding,
        candidate_embeddings=[c.centroid for c in clusters],
    )
    rendered = "\n".join(
        f"[{c.cluster_id}] {c.label} (turns {', '.join(map(str, c.turn_ids))}): "
        f"{c.summary or '(no summary)'}"
        for c in cands
    )
    prompt = _PROMPT.format(clusters=rendered, query=query)
    decision = syringe.summary_llm.generate_structured(
        prompt, ClusterRouteDecision, max_tokens=cfg.retrieval_max_tokens)
    # keep only ids that actually exist (LLM hallucination guard)
    valid = {c.cluster_id for c in cands}
    decision.cluster_ids = [cid for cid in decision.cluster_ids if cid in valid]

    # MULTI-CLUSTER backstop for thread SCATTER: a single conversation thread drifts
    # across clusters as its topic evolves (the N3 collapse — Caroline's turns split
    # 96/38/10 across 3 clusters), so the LLM routing to one "Caroline cluster" misses
    # the sibling cluster holding the evidence. Always UNION in the embedding-nearest
    # top-N clusters so scattered evidence stays reachable. Clusters bound the pool;
    # they no longer gate it to a single pick.
    n = max(1, getattr(cfg, "router_top_n_clusters", 2))
    nearest = shortlist(clusters, n, query_embedding=query_embedding,
                        candidate_embeddings=[c.centroid for c in clusters])
    for c in nearest:
        if c.cluster_id not in decision.cluster_ids:
            decision.cluster_ids.append(c.cluster_id)
    return decision
