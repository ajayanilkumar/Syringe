"""Protocol for CoSQL: each turn produces a SQL query + its result set.

We store the generated SQL and a compact view of its result as the artifact, and
extract entities (table/column names, the literal SQL) so later context-dependent
turns can resolve references like "the makers from earlier".
"""
from __future__ import annotations

import re
from typing import Any, Dict, Set

from ...core.types import ArtifactNode, ArtifactType, ToolCallRecord
from ...protocols.base import Protocol

_IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
_SQL_KEYWORDS = {
    "select", "from", "where", "join", "on", "group", "by", "order", "having",
    "limit", "count", "sum", "avg", "min", "max", "as", "and", "or", "desc",
    "asc", "distinct", "in", "not", "like", "between", "inner", "left", "outer",
}


class CoSQLProtocol(Protocol):
    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        sql = tool_params.get("sql", "")
        schema: Dict[str, Any] = {}
        # tables/columns referenced (rough — identifiers minus SQL keywords)
        entities = self._sql_entities(sql)
        if entities:
            schema["entities"] = sorted(entities)[:30]
        rows = tool_output
        row_count = len(rows) if isinstance(rows, (list, tuple)) else None
        if row_count is not None:
            schema["row_count"] = row_count

        artifact = ArtifactNode(
            artifact_id=ArtifactNode.new_id(turn_id, "sql"),
            turn_id=turn_id,
            tool_name="sql_executor",
            tool_params={"sql": sql},
            artifact_type=ArtifactType.SQL_QUERY,
            raw_content={"sql": sql, "rows": rows},
            schema=schema or None,
            row_count=row_count,
        )
        artifact.compact_repr = self.compact_representation(artifact)
        return artifact

    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        # For context-dependent SQL, the useful prior context is the QUERY and a
        # tiny sense of the result SHAPE -- not the result data. Dumping result
        # rows bloats the prompt without helping the next query, so we keep only
        # the row count and one tiny sample value.
        c = artifact.raw_content or {}
        sql = " ".join(str(c.get("sql", "")).split())  # collapse whitespace
        line = f"SQL: {sql[:300]}"
        rows = c.get("rows")
        if isinstance(rows, (list, tuple)):
            shape = f" [{len(rows)} rows"
            if rows and isinstance(rows[0], (list, tuple)):
                shape += f" x {len(rows[0])} cols"
            shape += "]"
            line += shape
        return line

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        # Same lean representation in-context: query first, result shape only.
        return self.compact_representation(artifact, max_tokens)

    def fragment(self, artifact: ArtifactNode, fragment_spec: str) -> str:
        """For SQL artifacts, the relevant fragment is almost always the QUERY
        (so a follow-up can reference/modify it). Result rows are returned only
        when the spec explicitly asks for them."""
        from ...utils import fragment_spec as fs  # noqa
        c = artifact.raw_content or {}
        sql = " ".join(str(c.get("sql", "")).split())
        out = f"SQL: {sql}"
        rng = fs.parse_rows(fragment_spec)
        rows = c.get("rows")
        if rng and isinstance(rows, (list, tuple)):
            lo, hi = rng
            out += f"\nResult rows {lo}-{hi}: {rows[lo:hi+1]}"
        elif "result" in fragment_spec.lower() and isinstance(rows, (list, tuple)):
            out += f"\nResult ({len(rows)} rows): {str(rows[:5])[:300]}"
        return out

    def extract_entities(self, text: str) -> Set[str]:
        # data-ish identifiers from the user utterance + any SQL fragments
        ents: Set[str] = set()
        for w in _IDENT_RE.findall(text.lower()):
            if w not in _SQL_KEYWORDS and (len(w) > 3 or "_" in w):
                ents.add(w)
        return ents

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        return f"SQL: {str(tool_call.parameters.get('sql', ''))[:80]}"

    def _sql_entities(self, sql: str) -> Set[str]:
        ents = set()
        for w in _IDENT_RE.findall(sql.lower()):
            if w not in _SQL_KEYWORDS:
                ents.add(w)
        return ents
