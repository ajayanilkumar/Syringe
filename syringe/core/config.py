"""Configuration for Syringe (renamed from SessionGraphConfig)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class SyringeConfig:
    # Context budget
    context_budget: int = 8000

    # Clustering
    cluster_threshold: float = 0.65
    cluster_merge_threshold: float = 0.85
    max_clusters: int = 20

    # Reference detection
    reference_similarity_threshold: float = 0.70
    max_references: int = 10

    # Maintenance
    maintenance_interval: int = 5
    decay_rate: float = 0.01

    # Budget allocation (should sum to <= 0.90, leaving headroom for overhead)
    budget_allocation: Dict[str, float] = field(default_factory=lambda: {
        "cluster_summaries": 0.15,
        "recent_context": 0.15,
        "referenced_turns": 0.35,
        "referenced_artifacts": 0.25,
    })

    # Models (interpreted by the chosen provider)
    embedding_model: str = "gemini-embedding-001"
    summary_model: str = "gemini-2.5-flash"

    # Artifact storage
    max_artifact_size_bytes: int = 50_000_000
    compact_repr_max_tokens: int = 200

    # Behaviour toggles
    generate_summaries: bool = True   # if False, use cheap extractive summaries
    recent_turn_count: int = 2
