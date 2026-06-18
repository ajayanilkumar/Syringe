"""SoftwareEngineeringProtocol: code execution, file ops, testing."""
from __future__ import annotations

import re
from typing import Any, Dict, Set

from ..core.types import ArtifactNode, ArtifactType, ToolCallRecord
from .base import Protocol

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_PATH_RE = re.compile(r"[\w./-]+\.[A-Za-z]{1,6}")
_FUNC_DEF_RE = re.compile(r"^\s*(?:def|class|func|function)\s+([A-Za-z_]\w*)", re.MULTILINE)
_TEST_RE = re.compile(r"(\d+)\s+passed|(\d+)\s+failed|(\d+)\s+error", re.IGNORECASE)

_CODE_KEYWORDS = {
    "function", "class", "method", "module", "package", "import", "test",
    "error", "exception", "bug", "file", "variable", "type", "interface",
}


class SoftwareEngineeringProtocol(Protocol):
    TOOL_TO_ARTIFACT_TYPE = {
        "code_executor": ArtifactType.CODE_OUTPUT,
        "python_executor": ArtifactType.CODE_OUTPUT,
        "shell": ArtifactType.CODE_OUTPUT,
        "test_runner": ArtifactType.CODE_OUTPUT,
        "file_reader": ArtifactType.DOCUMENT,
        "file_writer": ArtifactType.DOCUMENT,
        "git_diff": ArtifactType.RAW_TEXT,
    }

    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        artifact_type = self.TOOL_TO_ARTIFACT_TYPE.get(tool_name, ArtifactType.RAW_TEXT)
        text = tool_output if isinstance(tool_output, str) else str(tool_output)
        schema: Dict[str, Any] = {}
        if "path" in tool_params:
            schema["path"] = tool_params["path"]
        funcs = _FUNC_DEF_RE.findall(text)
        if funcs:
            schema["symbols"] = funcs[:30]
        if tool_name == "test_runner":
            schema["test_summary"] = _summarize_tests(text)

        artifact = ArtifactNode(
            artifact_id=ArtifactNode.new_id(turn_id, tool_name),
            turn_id=turn_id,
            tool_name=tool_name,
            tool_params=tool_params,
            artifact_type=artifact_type,
            raw_content=tool_output,
            schema=schema or None,
        )
        artifact.compact_repr = self.compact_representation(artifact)
        return artifact

    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        path = (artifact.schema or {}).get("path")
        head = f"{artifact.tool_name}" + (f" [{path}]" if path else "")
        if artifact.tool_name == "test_runner":
            summary = (artifact.schema or {}).get("test_summary", "")
            return f"{head}: {summary}\n{text[:200]}"
        lines = text.splitlines()
        if len(lines) > 20:
            body = "\n".join(lines[:10] + ["..."] + lines[-10:])
        else:
            body = text
        return f"{head}:\n{body[:400]}"

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        char_budget = max_tokens * 4
        path = (artifact.schema or {}).get("path")
        head = f"{artifact.tool_name}" + (f" [{path}]" if path else "")
        symbols = (artifact.schema or {}).get("symbols")
        parts = [head]
        if symbols:
            parts.append(f"Symbols: {', '.join(symbols)}")
        parts.append(text[:char_budget])
        return "\n".join(parts)

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec=None) -> str:
        """Code/test output. form='slice' extracts a function/line-range/summary
        via fragment_spec; other forms (recall-first) render the whole output."""
        from ..utils import fragment_spec as fs

        text = artifact.raw_content if isinstance(artifact.raw_content, str) else str(artifact.raw_content)
        path = (artifact.schema or {}).get("path")
        head = f"{artifact.tool_name}" + (f" [{path}]" if path else "")

        if form != "slice" or not fragment_spec:
            return self.render_artifact_for_context(artifact)
        fragment_spec = fragment_spec or ""

        # test summary
        if "test" in fragment_spec.lower() and (artifact.schema or {}).get("test_summary"):
            return f"{head}: {artifact.schema['test_summary']}"

        # a single function/class body
        func = fs.parse_function_name(fragment_spec)
        if func:
            body = _extract_block(text, func)
            if body:
                return f"{head} — {func}:\n{body}"

        # a line range
        rng = fs.parse_line_range(fragment_spec)
        if rng:
            lines = text.splitlines()
            lo, hi = rng
            snippet = "\n".join(lines[max(0, lo - 1):hi])
            return f"{head} [lines {lo}-{hi}]:\n{snippet}"

        n = fs.parse_first_chars(fragment_spec)
        if n:
            return f"{head}:\n{text[:n]}"
        return self.render_artifact_for_context(artifact)

    def extract_entities(self, text: str) -> Set[str]:
        entities: Set[str] = set()
        for path in _PATH_RE.findall(text):
            entities.add(path.lower())
        lowered = text.lower()
        for ident in _IDENT_RE.findall(lowered):
            if ident in _CODE_KEYWORDS or "_" in ident:
                entities.add(ident)
        # CamelCase identifiers (likely class names)
        for ident in _IDENT_RE.findall(text):
            if any(c.isupper() for c in ident[1:]):
                entities.add(ident.lower())
        return entities

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        if tool_call.tool_name == "test_runner":
            return "Ran tests"
        if tool_call.tool_name in ("file_reader", "file_writer"):
            return f"{tool_call.tool_name} {tool_call.parameters.get('path', '')}"
        params = ", ".join(f"{k}={v}" for k, v in list(tool_call.parameters.items())[:3])
        return f"{tool_call.tool_name}({params})"


def _extract_block(text: str, name: str) -> str:
    """Best-effort extraction of a def/class/function block by name.

    Finds the line declaring ``name`` and returns it plus the following lines
    that are more-indented than the declaration (Python-style); for brace
    languages, falls back to a small window after the declaration."""
    lines = text.splitlines()
    decl = re.compile(rf"^(\s*)(?:def|class|func|function)\s+{re.escape(name)}\b")
    for i, line in enumerate(lines):
        m = decl.match(line)
        if not m:
            continue
        indent = len(m.group(1))
        out = [line]
        pending_blanks = []
        for nxt in lines[i + 1:]:
            if not nxt.strip():
                pending_blanks.append(nxt)  # hold blanks; don't let them extend the block
                continue
            cur_indent = len(nxt) - len(nxt.lstrip())
            if cur_indent <= indent:
                break  # dedented to declaration level -> block ended
            out.extend(pending_blanks)
            pending_blanks = []
            out.append(nxt)
        return "\n".join(out).rstrip()
    return ""


def _summarize_tests(text: str) -> str:
    passed = failed = errors = 0
    for m in _TEST_RE.finditer(text):
        if m.group(1):
            passed = int(m.group(1))
        elif m.group(2):
            failed = int(m.group(2))
        elif m.group(3):
            errors = int(m.group(3))
    return f"{passed} passed, {failed} failed, {errors} errors"
