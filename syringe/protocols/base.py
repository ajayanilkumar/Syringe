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

    def detect_derivation(
        self, artifact: ArtifactNode, existing_artifacts: Dict[str, ArtifactNode],
    ) -> Optional[List[str]]:
        """Detect parent artifact_ids this artifact was derived from."""
        return None

    def fragment(self, artifact: ArtifactNode, fragment_spec: str) -> str:
        """Return only the requested fragment of an artifact (spec §6.3-NEW L3).

        ``fragment_spec`` is an LLM-proposed, protocol-executable description of
        the relevant slice (e.g. "rows 0-4", "columns region,revenue",
        "function parse_config", "first 200 chars"). The protocol *executes* it
        against the real artifact so injected data is faithful (the LLM selects,
        the protocol extracts).

        Default: ignore the spec and render the whole artifact. Domain protocols
        override this to do real sub-extraction.
        """
        return self.render_artifact_for_context(artifact)
