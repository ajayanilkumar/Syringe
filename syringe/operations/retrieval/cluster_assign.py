"""Write-path cluster assignment (spec §6.3-NEW, hybrid shortlist -> LLM).

When a new turn is ingested, decide which existing cluster it joins (or whether
to start a new one). Mirrors the read-path cluster router: embedding cosine
shortlists candidate clusters (all-if-few / cap-if-many), the LLM makes the
decision with reasoning. Embeddings only bound the candidate set.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from ...schemas import ClusterAssignmentDecision
from .shortlist import shortlist

if TYPE_CHECKING:
    from ...core.graph import Syringe

_PROMPT = """A new turn just occurred in a tool-using session. Decide whether it \
belongs to one of the existing topic clusters or starts a NEW topic.

EXISTING CLUSTERS:
{clusters}

NEW TURN:
{turn}

Return the cluster_id this turn should join, or null if it starts a genuinely \
new/distinct topic. Prefer joining an existing cluster when the new turn \
continues or references its topic; start new only for a real topic shift. \
Include a brief reasoning."""


def decide_cluster_assignment(user_query: str, embedding: np.ndarray,
                              syringe: "Syringe") -> ClusterAssignmentDecision:
    cfg = syringe.config
    clusters = list(syringe.clusters.values())
    if not clusters:
        return ClusterAssignmentDecision(cluster_id=None, reasoning="No clusters yet.")

    cands = shortlist(
        clusters, cfg.cluster_shortlist_cap,
        query_embedding=embedding,
        candidate_embeddings=[c.centroid for c in clusters],
    )
    rendered = "\n".join(
        f"[{c.cluster_id}] {c.label}: {c.summary or '(no summary)'}" for c in cands
    )
    prompt = _PROMPT.format(clusters=rendered, turn=user_query)
    decision = syringe.retrieval_llm.generate_structured(
        prompt, ClusterAssignmentDecision, max_tokens=cfg.retrieval_max_tokens)
    valid = {c.cluster_id for c in cands}
    if decision.cluster_id not in valid:
        decision.cluster_id = None  # hallucination guard -> start new
    return decision
