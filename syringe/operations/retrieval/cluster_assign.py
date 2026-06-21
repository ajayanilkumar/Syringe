"""Write-path cluster assignment (spec §6.3-NEW, hybrid shortlist -> LLM).

When a new turn is ingested, decide which existing cluster it joins (or whether
to start a new one). Mirrors the read-path cluster router: embedding cosine
shortlists candidate clusters (all-if-few / cap-if-many), the LLM makes the
decision with reasoning. Embeddings only bound the candidate set.

Guardrails (avoids 360-turns→1-cluster degeneracy from join-biased LLM):
  CEILING (cluster_assign_ceiling, default 0.85): nearest cosine ≥ ceiling
    → join nearest without LLM call (clearly same topic, save tokens).
  FLOOR   (cluster_assign_floor,   default 0.30): nearest cosine < floor
    → force new cluster without LLM call (clearly different topic).
  MIDDLE  band → LLM adjudicates with a balanced prompt (not join-biased).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from ...schemas import ClusterAssignmentDecision
from ...utils.similarity import cosine_similarity
from .shortlist import shortlist

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """A new turn just occurred in a tool-using session. Decide whether it \
belongs to one of the existing topic clusters or starts a NEW topic.

EXISTING CLUSTERS:
{clusters}

NEW TURN:
{turn}

Instructions:
- Join an existing cluster ONLY if this turn is clearly on the same topic or \
continues the same thread. Topic similarity alone is not enough — the turn must \
genuinely extend the cluster's discussion.
- Start a NEW cluster if the turn introduces a meaningfully different subject, \
task, or focus area, even if loosely related. Prefer new when in doubt.
- Return the cluster_id to join, or null to start a new cluster. Include a brief \
reasoning."""


def decide_cluster_assignment(user_query: str, embedding: np.ndarray,
                              syringe: "Syringe") -> ClusterAssignmentDecision:
    cfg = syringe.config
    clusters = list(syringe.clusters.values())
    if not clusters:
        return ClusterAssignmentDecision(cluster_id=None, reasoning="No clusters yet.")

    # Compute cosine similarity to all cluster centroids.
    sims = []
    for c in clusters:
        if c.centroid is not None:
            sim = float(cosine_similarity(embedding, c.centroid))
        else:
            sim = 0.0
        sims.append((sim, c))
    sims.sort(key=lambda x: x[0], reverse=True)
    best_sim, best_cluster = sims[0]

    ceiling = getattr(cfg, "cluster_assign_ceiling", 0.85)
    floor = getattr(cfg, "cluster_assign_floor", 0.30)

    # CEILING: clearly same topic — join without LLM.
    if best_sim >= ceiling:
        decision = ClusterAssignmentDecision(
            cluster_id=best_cluster.cluster_id,
            reasoning=f"Ceiling guardrail: cosine {best_sim:.3f} ≥ {ceiling} → join nearest cluster.",
        )
        decision.nearest_similarity = best_sim
        return decision

    # FLOOR: clearly different topic — force new cluster without LLM.
    if best_sim < floor:
        decision = ClusterAssignmentDecision(
            cluster_id=None,
            reasoning=f"Floor guardrail: cosine {best_sim:.3f} < {floor} → new cluster (too dissimilar).",
        )
        decision.nearest_similarity = best_sim
        return decision

    # MIDDLE band: let the LLM adjudicate over a shortlist of candidates.
    cands = shortlist(
        clusters, cfg.cluster_shortlist_cap,
        query_embedding=embedding,
        candidate_embeddings=[c.centroid for c in clusters],
    )
    rendered = "\n".join(
        f"[{c.cluster_id}] {c.label}: {c.summary or '(no summary)'}" for c in cands
    )
    prompt = _PROMPT.format(clusters=rendered, turn=user_query)
    decision = syringe.summary_llm.generate_structured(
        prompt, ClusterAssignmentDecision, max_tokens=cfg.retrieval_max_tokens)
    valid = {c.cluster_id for c in cands}
    if decision.cluster_id not in valid:
        decision.cluster_id = None  # hallucination guard -> start new
    decision.nearest_similarity = best_sim
    return decision
