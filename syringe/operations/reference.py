"""Multi-signal reference detection."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, List

import numpy as np

from ..core.config import SyringeConfig
from ..core.types import Reference
from ..utils.similarity import cosine_similarity

if TYPE_CHECKING:
    from ..core.graph import Syringe


class ReferenceDetector:
    """Detects explicit and implicit references from a query to past context."""

    EXPLICIT_PATTERNS = [
        (r"(from|in)\s+(earlier|before|previous|above)", "temporal_back_reference"),
        (r"(that|the)\s+(table|data|query|result|analysis|chart|output|dataframe)", "artifact_reference"),
        (r"(go\s+back\s+to|return\s+to|revisit)", "topic_return"),
        (r"(same|original)\s+(data|dataset|query|table)", "same_artifact"),
        (r"(compare|combine|merge|join|correlate)\s+.*\s+(with|and|to|against)", "cross_reference"),
        (r"(re-?run|modify|update|change|edit|tweak)\s+(the|that)\s+(query|analysis|code|script)", "modification"),
        (r"(like|similar\s+to)\s+(what|the)\s+(we|you)\s+(did|ran|computed)", "similarity_reference"),
        (r"(again|also|too)\s*$", "repeat_request"),
    ]

    def __init__(self, config: SyringeConfig):
        self.config = config

    def detect(self, user_query: str, query_embedding: np.ndarray, syringe: "Syringe") -> List[Reference]:
        references: List[Reference] = []
        # Ablation: w/o reference detection -> recency only.
        if not self.config.use_reference_detection:
            references.extend(self._detect_recency(syringe))
            return self._deduplicate_and_rank(references)

        references.extend(self._detect_explicit_patterns(user_query))
        if self.config.use_semantic_refs:
            references.extend(self._detect_semantic_similarity(query_embedding, syringe))
        if self.config.use_entity_overlap:
            references.extend(self._detect_entity_overlap(user_query, syringe))
        references.extend(self._detect_recency(syringe))
        return self._deduplicate_and_rank(references)

    def _detect_explicit_patterns(self, user_query: str) -> List[Reference]:
        refs = []
        for pattern, _subtype in self.EXPLICIT_PATTERNS:
            if re.search(pattern, user_query, re.IGNORECASE):
                refs.append(Reference(ref_type="explicit_pattern", pattern=pattern, score=0.9))
        return refs

    def _detect_semantic_similarity(self, query_embedding, syringe) -> List[Reference]:
        refs = []
        threshold = self.config.reference_similarity_threshold
        for turn_id, turn in syringe.turns.items():
            if turn.user_query_embedding is None:
                continue
            sim = cosine_similarity(query_embedding, turn.user_query_embedding)
            if sim >= threshold:
                refs.append(Reference(ref_type="semantic", turn_id=turn_id, score=float(sim)))
                for aid in turn.artifact_ids:
                    refs.append(Reference(ref_type="semantic", turn_id=turn_id,
                                          artifact_id=aid, score=float(sim) * 0.9))
        return refs

    def _detect_entity_overlap(self, user_query, syringe) -> List[Reference]:
        refs = []
        current_entities = syringe.protocol.extract_entities(user_query)
        if not current_entities:
            return refs
        for turn_id, turn in syringe.turns.items():
            for artifact_id in turn.artifact_ids:
                artifact = syringe.artifacts.get(artifact_id)
                if not (artifact and artifact.schema):
                    continue
                artifact_entities = set()
                if "columns" in artifact.schema:
                    artifact_entities.update(str(c).lower() for c in artifact.schema["columns"])
                if "table_name" in artifact.schema:
                    artifact_entities.add(str(artifact.schema["table_name"]).lower())
                if "symbols" in artifact.schema:
                    artifact_entities.update(str(s).lower() for s in artifact.schema["symbols"])
                if "titles" in artifact.schema:
                    artifact_entities.update(str(t).lower() for t in artifact.schema["titles"])
                if "path" in artifact.schema:
                    artifact_entities.add(str(artifact.schema["path"]).lower())
                overlap = current_entities & artifact_entities
                if overlap:
                    overlap_score = len(overlap) / max(len(current_entities), 1)
                    refs.append(Reference(
                        ref_type="entity_overlap", turn_id=turn_id, artifact_id=artifact_id,
                        score=min(overlap_score + 0.3, 0.95), entities=overlap,
                    ))
        return refs

    def _detect_recency(self, syringe) -> List[Reference]:
        refs = []
        sorted_turns = sorted(syringe.turns.keys(), reverse=True)
        for i, turn_id in enumerate(sorted_turns[: self.config.recent_turn_count]):
            refs.append(Reference(ref_type="recency", turn_id=turn_id,
                                  score=0.6 if i == 0 else 0.4))
        return refs

    def _deduplicate_and_rank(self, references: List[Reference]) -> List[Reference]:
        seen = {}
        for ref in references:
            key = (ref.turn_id, ref.artifact_id, ref.ref_type if ref.turn_id is None else None)
            if key not in seen or ref.score > seen[key].score:
                seen[key] = ref
        ranked = sorted(seen.values(), key=lambda r: r.score, reverse=True)
        return ranked[: self.config.max_references]
