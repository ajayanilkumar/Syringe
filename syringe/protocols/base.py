"""Protocol: the domain-specific behaviour interface (renamed DomainAdapter).

The core graph, clustering, reference detection, and context assembly are
domain-agnostic. Each Protocol injects how to: turn a tool output into an
ArtifactNode, render an artifact for context, and extract entities for
reference detection.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set

from ..core.types import ArtifactNode, ToolCallRecord


class Protocol(ABC):
    @abstractmethod
    def extract_artifact(
        self, tool_name: str, tool_params: Dict[str, Any],
        tool_output: Any, turn_id: int,
    ) -> ArtifactNode:
        """Convert a raw tool output into a structured ArtifactNode."""

    @abstractmethod
    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        """Short string representation of an artifact."""

    @abstractmethod
    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        """Render an artifact for the LLM context, scaling detail to max_tokens."""

    @abstractmethod
    def extract_entities(self, text: str) -> Set[str]:
        """Extract lowercase domain entities for reference detection."""

    @abstractmethod
    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        """Human-readable one-line summary of a tool execution."""

    def extract_resources(
        self, text: str, tool_calls: "Optional[List[ToolCallRecord]]" = None,
    ) -> List[str]:
        """Named working-context handles this turn operates on — the *resources*
        a tool-calling / data agent grounds itself in: database ids, table names,
        API namespaces (``apis.spotify``), file paths, task ids, etc.

        This is the cross-domain signal that lets clustering recognise when a turn
        RE-ENTERS a prior working context after an interleaving gap (the failure
        mode where ``world_1`` queries scattered across many clusters because the
        temporal gap looked like a topic break). A turn sharing a resource with an
        existing cluster is *continuing that thread* regardless of intervening
        turns — resource continuity overrides the gap.

        Default: ``[]`` — pure-conversation domains (no named resources) are
        unaffected and keep clustering on LLM topic reasoning alone. Tool/data
        protocols override to surface their resource identifiers.
        """
        return []

    def detect_derivation(
        self, artifact: ArtifactNode, existing_artifacts: Dict[str, ArtifactNode],
    ) -> Optional[List[str]]:
        """Detect parent artifact_ids this artifact was derived from."""
        return None

    def fragment_preview(self, artifact: ArtifactNode, max_chars: int = 600) -> str:
        """A RICH preview of an artifact for the fragmenter LLM to choose a form.

        Unlike ``compact_repr`` (which may be deliberately lean), this should
        reveal what *forms* are available — e.g. that there is both a query AND a
        result, the result shape, a small sample — so the LLM can pick the right
        form. The actual injected content is produced by ``fragment`` once the
        LLM chooses. Default: the in-context render, capped.
        """
        return self.render_artifact_for_context(artifact, max_tokens=max_chars // 4)[:max_chars]

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec: Optional[str] = None) -> str:
        """Render the artifact in the FORM the cascade chose (spec §6.3-NEW L3).

        ``form`` is one of: 'full', 'query', 'result', 'both', 'slice'. For
        'slice', ``fragment_spec`` names the sub-part. The LLM chooses; the
        protocol renders faithfully (it never trusts the LLM to reproduce data).

        Default: render the whole artifact for any form (recall-first — when a
        protocol doesn't distinguish forms, include everything). Domain protocols
        override to honor query/result/slice distinctions.
        """
        return self.render_artifact_for_context(artifact)
