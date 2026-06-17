"""Budget-constrained context assembly -> produces a Dose."""
from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np

from ..core.config import SyringeConfig
from ..core.types import Dose, Reference
from ..utils.tokens import count_tokens

if TYPE_CHECKING:
    from ..core.graph import Syringe


class ContextAssembler:
    def __init__(self, config: SyringeConfig):
        self.config = config

    def assemble(self, user_query: str, query_embedding: np.ndarray,
                 references: List[Reference], syringe: "Syringe") -> Dose:
        budget = self.config.context_budget
        dose = Dose()

        # Ablation: w/o budget allocation -> split the budget uniformly across
        # the (possibly reduced) set of active sections.
        use_artifacts = self.config.use_artifacts
        if self.config.use_budget_allocation:
            alloc = self.config.budget_allocation
            cluster_budget = int(budget * alloc.get("cluster_summaries", 0.15))
            recent_budget = int(budget * alloc.get("recent_context", 0.15))
            ref_turn_budget = int(budget * alloc.get("referenced_turns", 0.35))
            ref_artifact_budget = int(budget * alloc.get("referenced_artifacts", 0.25))
        else:
            n_sections = 4 if use_artifacts else 3
            even = int(budget * 0.9 / n_sections)  # leave 10% overhead headroom
            cluster_budget = recent_budget = ref_turn_budget = even
            ref_artifact_budget = even

        cluster_text = self._assemble_cluster_summaries(syringe, cluster_budget)
        dose.add_section("session_overview", cluster_text, count_tokens(cluster_text))

        recent_text = self._assemble_recent_turns(syringe, recent_budget)
        dose.add_section("recent_context", recent_text, count_tokens(recent_text))

        ref_turn_ids = self._collect_referenced_turn_ids(references)
        ref_turn_text = self._assemble_referenced_turns(ref_turn_ids, syringe, ref_turn_budget)
        dose.add_section("referenced_turns", ref_turn_text, count_tokens(ref_turn_text))
        dose.referenced_turn_ids = ref_turn_ids

        # Record which turns/artifacts came purely from the recency signal, so
        # evaluation can compute a precision that excludes conversational
        # continuity (recency is not a retrieval claim against the gold).
        recency_turns = {r.turn_id for r in references
                         if r.ref_type == "recency" and r.turn_id is not None}
        non_recency_turns = {r.turn_id for r in references
                             if r.ref_type != "recency" and r.turn_id is not None}
        dose.metadata["recency_only_turn_ids"] = list(recency_turns - non_recency_turns)
        dose.metadata["targeted_turn_ids"] = list(non_recency_turns)
        dose.metadata["targeted_artifact_ids"] = [
            r.artifact_id for r in references
            if r.ref_type != "recency" and r.artifact_id is not None
        ]

        # Ablation: w/o Tier 3 -> no raw artifacts in context at all.
        if use_artifacts:
            ref_artifact_ids = self._collect_referenced_artifact_ids(references, ref_turn_ids, syringe)
            ref_artifact_text = self._assemble_referenced_artifacts(ref_artifact_ids, syringe, ref_artifact_budget)
            dose.add_section("referenced_artifacts", ref_artifact_text, count_tokens(ref_artifact_text))
            dose.referenced_artifact_ids = ref_artifact_ids

        return dose

    # --- collectors ---

    def _collect_referenced_turn_ids(self, references: List[Reference]) -> List[int]:
        seen = []
        for ref in references:
            if ref.turn_id is not None and ref.turn_id not in seen:
                seen.append(ref.turn_id)
        return seen

    def _collect_referenced_artifact_ids(self, references, ref_turn_ids, syringe) -> List[str]:
        ids: List[str] = []
        for ref in references:
            if ref.artifact_id and ref.artifact_id not in ids:
                ids.append(ref.artifact_id)
        # Also pull artifacts produced by referenced turns.
        for tid in ref_turn_ids:
            turn = syringe.turns.get(tid)
            if turn:
                for aid in turn.artifact_ids:
                    if aid not in ids:
                        ids.append(aid)
        return ids

    # --- section builders ---

    def _assemble_cluster_summaries(self, syringe, budget: int) -> str:
        parts = []
        clusters = sorted(syringe.clusters.values(), key=lambda c: c.importance_score, reverse=True)
        remaining = budget
        for cluster in clusters:
            turns_str = ", ".join(map(str, cluster.turn_ids))
            entry = f"**{cluster.label}** (Turns {turns_str}): {cluster.summary}"
            tokens = count_tokens(entry)
            if tokens <= remaining:
                parts.append(entry)
                remaining -= tokens
            else:
                parts.append(entry[: max(0, remaining * 4)] + "...")
                break
        return "\n".join(parts)

    def _assemble_recent_turns(self, syringe, budget: int) -> str:
        parts = []
        remaining = budget
        sorted_ids = sorted(syringe.turns.keys(), reverse=True)
        for tid in sorted_ids[: self.config.recent_turn_count]:
            turn = syringe.turns[tid]
            entry = f"Turn {tid}: {turn.turn_summary or turn.user_query}\nResponse: {turn.agent_response[:300]}"
            tokens = count_tokens(entry)
            if tokens > remaining:
                break
            parts.append(entry)
            remaining -= tokens
        return "\n\n".join(reversed(parts))

    def _assemble_referenced_turns(self, turn_ids, syringe, budget: int) -> str:
        parts = []
        remaining = budget
        for tid in turn_ids:
            turn = syringe.turns.get(tid)
            if not turn:
                continue
            tools = "; ".join(
                f"{tc.tool_name}({tc.result_summary})" for tc in turn.tool_calls
            )
            entry = f"Turn {tid}: {turn.turn_summary}"
            if tools:
                entry += f"\n  Tools: {tools}"
            tokens = count_tokens(entry)
            if tokens > remaining:
                continue
            parts.append(entry)
            remaining -= tokens
            if remaining <= 0:
                break
        return "\n\n".join(parts)

    def _assemble_referenced_artifacts(self, artifact_ids, syringe, budget: int) -> str:
        parts = []
        remaining = budget
        for aid in artifact_ids:
            artifact = syringe.artifacts.get(aid)
            if not artifact:
                continue
            compact_tokens = count_tokens(artifact.compact_repr)
            if compact_tokens <= remaining:
                best = syringe.protocol.render_artifact_for_context(artifact, max_tokens=remaining)
                entry = f"[Artifact {aid} from Turn {artifact.turn_id}]\n{best}"
                remaining -= count_tokens(best)
                parts.append(entry)
            else:
                pointer = f"[Artifact {aid}: {artifact.artifact_type.value}, Turn {artifact.turn_id}]"
                parts.append(pointer)
                remaining -= count_tokens(pointer)
            if remaining <= 0:
                break
        return "\n\n".join(parts)
