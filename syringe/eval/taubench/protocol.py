"""Protocol for tau-bench: turn tool observations into artifacts/entities.

tau-bench tool outputs are JSON-ish strings (order details, user records, product
info). We store them as artifacts so later turns can reference "that order" /
"the user's address" without re-fetching, and extract entities (ids, names,
field keys) for cross-turn reference detection.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set

from ...core.types import ArtifactNode, ArtifactType, ToolCallRecord
from ...protocols.base import Protocol

_ID_RE = re.compile(r"\b[A-Z]?#?[A-Z0-9]{4,}\b")
_KEYISH_RE = re.compile(r'"([a-z_]+)"\s*:', re.IGNORECASE)

# Resource grounding: the business-entity id a tool call operates on — the stable,
# task-unique working-context handle (order/reservation/user/payment/product). A
# turn that re-touches the same id is re-entering that entity's thread. We ground on
# *_id params (plus user_id) but deliberately NOT on the user_id alone path below.
_ID_PARAM_RE = re.compile(r"(?:^|_)id$|_id$", re.IGNORECASE)


class TauBenchProtocol(Protocol):
    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        text = tool_output if isinstance(tool_output, str) else str(tool_output)
        schema: Dict[str, Any] = {"tool": tool_name}
        # capture the param values that identify what was fetched (e.g. order_id)
        for k, v in (tool_params or {}).items():
            if isinstance(v, (str, int)):
                schema.setdefault("params", {})[k] = v

        parsed = _try_parse(text)
        atype = ArtifactType.JSON_DATA if parsed is not None else ArtifactType.RAW_TEXT
        if isinstance(parsed, dict):
            schema["keys"] = list(parsed.keys())[:30]
        elif isinstance(parsed, list):
            schema["count"] = len(parsed)
            if parsed and isinstance(parsed[0], dict):
                schema["keys"] = list(parsed[0].keys())[:30]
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
        head = [f"{schema.get('tool', 'tool')}"]
        if schema.get("params"):
            head.append("(" + ", ".join(f"{k}={v}" for k, v in schema["params"].items()) + ")")
        if "count" in schema:
            head.append(f"-> {schema['count']} items")
        if schema.get("keys"):
            head.append("fields: " + ", ".join(schema["keys"][:10]))
        return " ".join(head) + "\n" + text[:300]

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        return self.compact_representation(artifact)[:80] + "\n" + text[: max_tokens * 4]

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec=None) -> str:
        head = f"{(artifact.schema or {}).get('tool', 'tool')}: "
        if form == "slice" and fragment_spec:
            from ...utils.json_fragment import fragment_json_output
            return head + fragment_json_output(artifact.raw_content, fragment_spec)
        return head + self.render_artifact_for_context(artifact)

    def extract_entities(self, text: str) -> Set[str]:
        ents: Set[str] = set()
        for tok in _ID_RE.findall(text):
            ents.add(tok.lower().lstrip("#"))
        for k in _KEYISH_RE.findall(text):
            ents.add(k.lower())
        for q in re.findall(r'"([^"]{2,40})"', text):
            ents.add(q.lower())
        # snake_case identifiers
        for ident in re.findall(r"[a-z_][a-z0-9_]+", text.lower()):
            if "_" in ident:
                ents.add(ident)
        return ents

    def extract_resources(
        self, text: str, tool_calls: "Optional[List[ToolCallRecord]]" = None,
    ) -> List[str]:
        """Resource grounding for the tau-bench agent: the **business-entity id** a
        tool call operates on (``order_id``, ``reservation_id``, ``payment_method_id``,
        ``product_id``). These are the stable working-context handles — a turn that
        re-touches the same order after intervening user/product lookups is
        RE-ENTERING that order's thread, so it rejoins its cluster across the gap.

        We deliberately do NOT ground on ``user_id``. Within one tau task the user is
        the session's single customer, touched by almost every step — so ``user_id`` is
        not a *distinguishing* working context; grounding on it would merge the whole
        task into one cluster (the same failure mode as grounding AppWorld on the shared
        ``apis.supervisor`` scaffolding). ``user_id`` remains a per-turn ENTITY, which is
        the right layer for it: entities inform ranking, resources define cluster identity.
        """
        out: List[str] = []
        seen: Set[str] = set()
        for tc in tool_calls or []:
            for k, v in (getattr(tc, "parameters", None) or {}).items():
                if k == "user_id" or not _ID_PARAM_RE.search(k):
                    continue
                if not isinstance(v, (str, int)):
                    continue
                kind = k[:-3] if k.endswith("_id") else k  # order_id -> order
                res = f"{kind}:{str(v).lstrip('#').lower()}"
                if res not in seen:
                    seen.add(res)
                    out.append(res)
        return out

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        params = ", ".join(f"{k}={v}" for k, v in list(tool_call.parameters.items())[:3])
        return f"{tool_call.tool_name}({params})"


def _try_parse(text: str):
    s = text.strip()
    if not (s.startswith("[") or s.startswith("{")):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None
