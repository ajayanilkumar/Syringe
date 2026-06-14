"""Typed graph edges connecting the three tiers."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict


class EdgeType(Enum):
    CLUSTER_CONTAINS_TURN = "cluster_contains_turn"       # Tier1 -> Tier2
    TURN_PRODUCED_ARTIFACT = "turn_produced_artifact"     # Tier2 -> Tier3
    TURN_REFERENCES_TURN = "turn_references_turn"         # Tier2 -> Tier2
    TURN_REFERENCES_ARTIFACT = "turn_references_artifact"  # Tier2 -> Tier3
    CLUSTER_RELATED_TO = "cluster_related_to"             # Tier1 <-> Tier1
    ARTIFACT_DERIVED_FROM = "artifact_derived_from"       # Tier3 -> Tier3


@dataclass
class Edge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
