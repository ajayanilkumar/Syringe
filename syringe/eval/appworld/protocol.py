"""Protocol for AppWorld: turn REPL outputs into artifacts and entities.

Each agent step executes a Python code block against the AppWorld sandbox; the
string output is the artifact. We parse light structure (JSON lists/dicts the
APIs return) so the artifact tier can store schemas and the reference detector
can match entities (api names, ids, keys) across steps.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set

from ...core.types import ArtifactNode, ArtifactType, ToolCallRecord
from ...protocols.base import Protocol

_API_CALL_RE = re.compile(r"apis\.([a-z_]+)\.([a-z_]+)\s*\(", re.IGNORECASE)
_IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
# Resource grounding: the task id — the stable, task-unique working-context handle
# (tagged "[Task <id>]" on each turn of a task).
_TASK_RE = re.compile(r"\bTask\s+([A-Za-z0-9_]+)", re.IGNORECASE)
_KEYISH_RE = re.compile(r'"([a-z_]+)"\s*:', re.IGNORECASE)


class AppWorldProtocol(Protocol):
    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        text = tool_output if isinstance(tool_output, str) else str(tool_output)
        schema: Dict[str, Any] = {}

        # Record the API calls made in this code block.
        code = tool_params.get("code", "")
        apis = [f"{a}.{b}" for a, b in _API_CALL_RE.findall(code)]
        if apis:
            schema["apis"] = apis[:20]

        # Try to parse JSON-ish output to capture record keys / list length.
        parsed = _try_parse(text)
        atype = ArtifactType.CODE_OUTPUT
        if parsed is not None:
            atype = ArtifactType.JSON_DATA
            if isinstance(parsed, list):
                schema["count"] = len(parsed)
                if parsed and isinstance(parsed[0], dict):
                    schema["keys"] = list(parsed[0].keys())[:30]
            elif isinstance(parsed, dict):
                schema["keys"] = list(parsed.keys())[:30]
        else:
            keys = _KEYISH_RE.findall(text)
            if keys:
                schema["keys"] = list(dict.fromkeys(keys))[:30]

        artifact = ArtifactNode(
            artifact_id=ArtifactNode.new_id(turn_id, tool_name),
            turn_id=turn_id,
            tool_name=tool_name,
            tool_params=tool_params,
            artifact_type=atype,
            raw_content=tool_output,
            schema=schema or None,
            row_count=schema.get("count"),
        )
        artifact.compact_repr = self.compact_representation(artifact)
        return artifact

    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        schema = artifact.schema or {}
        head = []
        if schema.get("apis"):
            head.append("apis: " + ", ".join(schema["apis"][:5]))
        if "count" in schema:
            head.append(f"{schema['count']} records")
        if schema.get("keys"):
            head.append("keys: " + ", ".join(schema["keys"][:10]))
        prefix = (" | ".join(head) + "\n") if head else ""
        return prefix + text[:400]

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        char_budget = max_tokens * 4
        schema = artifact.schema or {}
        head = []
        if schema.get("apis"):
            head.append("Called: " + ", ".join(schema["apis"]))
        if "count" in schema:
            head.append(f"Returned {schema['count']} records")
        if schema.get("keys"):
            head.append("Fields: " + ", ".join(schema["keys"]))
        prefix = ("\n".join(head) + "\n") if head else ""
        return prefix + text[:char_budget]

    def fragment_preview(self, artifact: ArtifactNode, max_chars: int = 600) -> str:
        # Rich preview: which APIs produced it + record count/fields + a sample,
        # so the fragmenter can choose the right form/slice.
        schema = artifact.schema or {}
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        bits = []
        if schema.get("apis"):
            bits.append("apis: " + ", ".join(schema["apis"][:4]))
        if "count" in schema:
            bits.append(f"{schema['count']} records")
        if schema.get("keys"):
            bits.append("fields: " + ", ".join(schema["keys"][:12]))
        bits.append("sample: " + text[:300])
        return " | ".join(bits)[:max_chars]

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec=None) -> str:
        # form='slice' selects JSON fields/records; other forms render the output
        # (recall-first -- the agent often needs the full tool result downstream).
        if form == "slice" and fragment_spec:
            from ...utils.json_fragment import fragment_json_output
            return fragment_json_output(artifact.raw_content, fragment_spec)
        return self.render_artifact_for_context(artifact)

    def extract_entities(self, text: str) -> Set[str]:
        ents: Set[str] = set()
        for a, b in _API_CALL_RE.findall(text):
            ents.add(a.lower())
            ents.add(b.lower())
        # snake_case identifiers (likely api/field names) and quoted strings
        for ident in _IDENT_RE.findall(text.lower()):
            if "_" in ident:
                ents.add(ident)
        for q in re.findall(r'"([^"]{2,40})"', text):
            ents.add(q.lower())
        return ents

    def extract_resources(
        self, text: str, tool_calls: "Optional[List[ToolCallRecord]]" = None,
    ) -> List[str]:
        """Resource grounding for the AppWorld agent: the **task id** — the stable,
        task-unique working-context handle. A turn that resumes a task rejoins its
        cluster across interleaving steps from other tasks. No task tag -> ``[]``.

        Note: we deliberately do NOT ground on the api app namespace (``apis.spotify``).
        AppWorld tasks lean on shared scaffolding apps (``apis.supervisor``,
        ``apis.api_docs``) that EVERY task touches, so an ``api:<app>`` resource is not a
        distinguishing working context — grounding on it merges boilerplate steps ACROSS
        unrelated tasks (the inverse of the fragmentation we set out to fix). The api
        namespace is still captured as a per-turn ENTITY (extract_entities), which is the
        right layer for it: entities inform ranking, resources define cluster identity."""
        m = _TASK_RE.search(text or "")
        return [f"task:{m.group(1).lower()}"] if m else []

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        code = tool_call.parameters.get("code", "")
        apis = [f"{a}.{b}" for a, b in _API_CALL_RE.findall(code)]
        if apis:
            return "called " + ", ".join(apis[:4])
        first = code.strip().splitlines()[0] if code.strip() else ""
        return first[:80]


def _try_parse(text: str):
    s = text.strip()
    if not (s.startswith("[") or s.startswith("{")):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None
