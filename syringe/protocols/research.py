"""ResearchProtocol: document retrieval, citation, analysis."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set

from ..core.types import ArtifactNode, ArtifactType, ToolCallRecord
from .base import Protocol

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_TITLE_RE = re.compile(r'"([^"]{6,})"')
_CAP_PHRASE_RE = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\b")


class ResearchProtocol(Protocol):
    TOOL_TO_ARTIFACT_TYPE = {
        "search": ArtifactType.DOCUMENT,
        "web_search": ArtifactType.DOCUMENT,
        "pdf_reader": ArtifactType.DOCUMENT,
        "doc_retriever": ArtifactType.DOCUMENT,
        "citation_extractor": ArtifactType.JSON_DATA,
    }

    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        artifact_type = self.TOOL_TO_ARTIFACT_TYPE.get(tool_name, ArtifactType.DOCUMENT)
        schema: Dict[str, Any] = {}
        if "query" in tool_params:
            schema["query"] = tool_params["query"]

        if isinstance(tool_output, (list, tuple)):
            schema["num_documents"] = len(tool_output)
            schema["titles"] = [_doc_title(d) for d in tool_output][:10]
        elif isinstance(tool_output, str):
            titles = _TITLE_RE.findall(tool_output)
            if titles:
                schema["titles"] = titles[:10]

        artifact = ArtifactNode(
            artifact_id=ArtifactNode.new_id(turn_id, tool_name),
            turn_id=turn_id,
            tool_name=tool_name,
            tool_params=tool_params,
            artifact_type=artifact_type,
            raw_content=tool_output,
            schema=schema or None,
            row_count=schema.get("num_documents"),
        )
        artifact.compact_repr = self.compact_representation(artifact)
        return artifact

    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        schema = artifact.schema or {}
        parts = []
        if "query" in schema:
            parts.append(f"Query: {schema['query']}")
        if "num_documents" in schema:
            parts.append(f"{schema['num_documents']} documents")
        titles = schema.get("titles")
        if titles:
            parts.append("Titles: " + "; ".join(titles[:5]))
        if not parts:
            parts.append(str(artifact.raw_content)[:300])
        return "\n".join(parts)

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        char_budget = max_tokens * 4
        base = self.compact_representation(artifact, max_tokens)
        content = artifact.raw_content
        if isinstance(content, (list, tuple)):
            snippets = []
            for d in content[:5]:
                snippets.append(_doc_snippet(d, 300))
            body = "\n---\n".join(snippets)
        else:
            body = str(content)[:char_budget]
        return f"{base}\n\nExcerpts:\n{body[:char_budget]}"

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec=None) -> str:
        """Documents. form='slice' selects specific docs/passage via spec; other
        forms (recall-first) render the documents."""
        from ..utils import fragment_spec as fs

        content = artifact.raw_content
        if form != "slice" or not fragment_spec:
            return self.render_artifact_for_context(artifact)
        spec_low = fragment_spec.lower()

        if isinstance(content, (list, tuple)):
            # title-match: pick docs whose title appears in the spec
            matched = [d for d in content
                       if _doc_title(d) and _doc_title(d).lower() in spec_low]
            if not matched:
                rng = fs.parse_rows(fragment_spec)  # "rows 0-2" reused as doc index
                if rng:
                    lo, hi = rng
                    matched = list(content)[max(0, lo):hi + 1]
            if not matched:
                matched = list(content)[:2]  # minimal default
            return "\n---\n".join(_doc_snippet(d, 400) for d in matched)

        n = fs.parse_first_chars(fragment_spec)
        text = str(content)
        return text[:n] if n else text[:1200]

    def extract_entities(self, text: str) -> Set[str]:
        entities: Set[str] = set()
        for t in _TITLE_RE.findall(text):
            entities.add(t.lower())
        for y in _YEAR_RE.findall(text):
            entities.add(y)
        for phrase in _CAP_PHRASE_RE.findall(text):
            entities.add(phrase.lower())
        return entities

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        q = tool_call.parameters.get("query")
        if q:
            return f"{tool_call.tool_name}: '{str(q)[:80]}'"
        params = ", ".join(f"{k}={v}" for k, v in list(tool_call.parameters.items())[:3])
        return f"{tool_call.tool_name}({params})"


def _doc_title(doc: Any) -> str:
    if isinstance(doc, dict):
        return str(doc.get("title") or doc.get("name") or doc.get("id") or "")[:120]
    return str(doc)[:80]


def _doc_snippet(doc: Any, n: int) -> str:
    if isinstance(doc, dict):
        title = _doc_title(doc)
        text = str(doc.get("text") or doc.get("content") or doc.get("snippet") or "")[:n]
        return f"{title}: {text}" if title else text
    return str(doc)[:n]
