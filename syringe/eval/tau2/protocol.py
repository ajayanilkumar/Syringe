"""Protocol for tau2-bench (Sierra, arXiv:2506.07982).

tau2 is the dual-control successor to tau-bench. Its telecom domain is
**diagnostic**, not entity-CRUD: the agent reads device/line state via
``check_*``/``get_*`` tools, reasons over policy, and applies a corrective
action (``toggle_airplane_mode``, ``enable_roaming``). Success is scored on the
resulting *environment state* (env-assertions like ``assert_mobile_data_status``),
not on a business-entity's final record.

That makes tau2 a poor fit for tau-bench's retail/airline protocol, which grounds
cluster identity on ``*_id`` handles (order/reservation/product). Two consequences,
both confirmed on the telecom runs:

* **Grounding on every ``*_id`` fragments the single diagnostic thread.** One task
  is one customer, one line under diagnosis, but touches many sub-entities (the
  line's plan, device, bills). Per-id grounding splits that coherent thread into
  customer/line/plan/device/bill clusters.
* **The scored facts are (attribute -> value) state, not ids.** ``status=Suspended``,
  ``airplane_mode=on``, ``data_used_gb=8.7`` — these live inside tool JSON and must
  survive to the corrective-action turn. Retail-style entity/id extraction drops
  them (the failure mode that collapses lossy fact-stores on this benchmark).

``Tau2Protocol`` therefore (P1) grounds only on the **line under diagnosis** — the
single stable thread handle — ignoring the session-constant customer and the
sub-entity detail lookups; and (P2) extracts **(attribute -> value) state pairs**
from tool outputs as first-class entities kept verbatim in the compact view.

Self-contained: no dependency on ``eval.taubench`` (tau-bench keeps its own
protocol for its retail/airline domains).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ...core.types import ArtifactNode, ArtifactType, ToolCallRecord
from ...protocols.base import Protocol

_ID_RE = re.compile(r"\b[A-Z]?#?[A-Z0-9]{4,}\b")
_KEYISH_RE = re.compile(r'"([a-z_]+)"\s*:', re.IGNORECASE)
_LINE_ID_VALUE_RE = re.compile(r"^L\d+$", re.IGNORECASE)  # telecom line ids: L1001

# Field-name hints for state values worth retaining even when the value is a
# plain string (booleans/numbers are kept regardless).
_STATE_NAME_HINTS = ("status", "mode", "state", "enabled", "active", "roaming",
                     "airplane", "data", "restriction", "permission")
_SKIP_STATE_KEYS = {"imei", "email", "address", "phone_number", "full_name",
                    "date_of_birth", "dob", "name"}
_MAX_STATE_PAIRS = 12


class Tau2Protocol(Protocol):
    # ------------------------------------------------------------------ #
    # artifact construction
    # ------------------------------------------------------------------ #
    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        text = tool_output if isinstance(tool_output, str) else str(tool_output)
        schema: Dict[str, Any] = {"tool": tool_name}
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

        # P2: retain the diagnostic (attribute -> value) state, verbatim.
        pairs = _state_pairs(parsed)
        if pairs:
            schema["state"] = [f"{k}={v}" for k, v in pairs]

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
        schema = artifact.schema or {}
        head = [f"{schema.get('tool', 'tool')}"]
        if schema.get("params"):
            head.append("(" + ", ".join(f"{k}={v}" for k, v in schema["params"].items()) + ")")
        if "count" in schema:
            head.append(f"-> {schema['count']} items")
        # P2: lead with the state pairs (the scored facts), not raw JSON.
        if schema.get("state"):
            return " ".join(head) + " | " + ", ".join(schema["state"][:_MAX_STATE_PAIRS])
        if schema.get("keys"):
            head.append("fields: " + ", ".join(schema["keys"][:10]))
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        return " ".join(head) + "\n" + text[:300]

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        # State pairs are the useful carry; fall back to raw for un-parsed output.
        schema = artifact.schema or {}
        if schema.get("state"):
            return self.compact_representation(artifact)
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        return self.compact_representation(artifact)[:80] + "\n" + text[: max_tokens * 4]

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec=None) -> str:
        head = f"{(artifact.schema or {}).get('tool', 'tool')}: "
        if form == "slice" and fragment_spec:
            from ...utils.json_fragment import fragment_json_output
            return head + fragment_json_output(artifact.raw_content, fragment_spec)
        return head + self.render_artifact_for_context(artifact)

    # ------------------------------------------------------------------ #
    # entities & resources
    # ------------------------------------------------------------------ #
    def extract_entities(self, text: str) -> Set[str]:
        ents: Set[str] = set()
        for tok in _ID_RE.findall(text):
            ents.add(tok.lower().lstrip("#"))
        for k in _KEYISH_RE.findall(text):
            ents.add(k.lower())
        for q in re.findall(r'"([^"]{2,40})"', text):
            ents.add(q.lower())
        for ident in re.findall(r"[a-z_][a-z0-9_]+", text.lower()):
            if "_" in ident:
                ents.add(ident)
        # P2: (attribute=value) bindings, so ranking sees the diagnostic state,
        # not just its field names.
        for k, v in _state_pairs(_try_parse(text)):
            ents.add(f"{k}={v}".lower())
        return ents

    def extract_resources(
        self, text: str, tool_calls: "Optional[List[ToolCallRecord]]" = None,
    ) -> List[str]:
        """P1: ground on the **line under diagnosis** only — the single stable
        thread handle for a telecom task. We deliberately do NOT ground on the
        session-constant ``customer_id``/``user_id`` (would collapse the task) nor
        on the sub-entity detail lookups reached via the generic ``id`` param —
        plan/device/bill ids (would fragment the one diagnostic thread). Returns
        at most one ``line:<id>`` resource; ``[]`` when no line is identifiable
        (recency + state entities carry the thread)."""
        for tc in tool_calls or []:
            params = getattr(tc, "parameters", None) or {}
            line = params.get("line_id")
            if not line:
                gid = params.get("id")
                if isinstance(gid, str) and _LINE_ID_VALUE_RE.match(gid):
                    line = gid
            if isinstance(line, (str, int)):
                return [f"line:{str(line).lstrip('#').lower()}"]
        return []

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        params = ", ".join(f"{k}={v}" for k, v in list(tool_call.parameters.items())[:3])
        return f"{tool_call.tool_name}({params})"


# ---------------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------------- #
def _try_parse(text: Any):
    if not isinstance(text, str):
        return text if isinstance(text, (dict, list)) else None
    s = text.strip()
    if not (s.startswith("[") or s.startswith("{")):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _looks_like_id(v: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]?#?[A-Za-z0-9]{4,}", v)) and any(c.isdigit() for c in v)


def _state_pairs(parsed: Any) -> List[Tuple[str, str]]:
    """Salient (attribute -> value) diagnostic-state pairs from a parsed tool
    output. Booleans and numbers are always kept (they are the toggles/usage the
    env-assertions score); strings are kept only when short and enum/status-ish
    (never ids, emails, addresses, names, long free text)."""
    rec = parsed[0] if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) else parsed
    if not isinstance(rec, dict):
        return []
    out: List[Tuple[str, str]] = []
    for k, v in rec.items():
        kl = k.lower()
        if kl in _SKIP_STATE_KEYS:
            continue
        if isinstance(v, bool):
            out.append((kl, "true" if v else "false"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((kl, str(v)))
        elif isinstance(v, str):
            hinted = any(h in kl for h in _STATE_NAME_HINTS)
            # short enum/status strings ("Active", "Suspended"); never ids unless
            # the field name itself says it's state (e.g. sim_status="ACTIVE-123").
            if v and len(v) <= 20 and "@" not in v and (hinted or not _looks_like_id(v)):
                out.append((kl, v.lower()))
        if len(out) >= _MAX_STATE_PAIRS:
            break
    return out
