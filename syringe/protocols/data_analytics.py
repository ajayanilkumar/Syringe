"""DataAnalyticsProtocol: SQL / pandas / plotting sessions."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from ..core.types import ArtifactNode, ArtifactType, ToolCallRecord
from .base import Protocol

_WORD_RE = re.compile(r"\b[a-z_][a-z0-9_]*\b")
_QUOTED_RE = re.compile(r"""["']([^"']+)["']""")
# Resource-grounding patterns (extract_resources): an explicit "Database: <id>"
# schema-snippet marker, and FROM/JOIN table references in SQL.
_DB_MARKER_RE = re.compile(r"\bDatabase:\s*([A-Za-z_][\w]*)", re.IGNORECASE)
_SQL_TABLE_RE = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_][\w]*)", re.IGNORECASE)

_DATA_KEYWORDS = {
    "revenue", "sales", "profit", "cost", "price", "quantity", "count",
    "date", "region", "product", "customer", "order", "churn", "rate",
    "segment", "category", "status", "amount", "total", "average", "mean",
    "id", "name", "type", "score", "value",
}


class DataAnalyticsProtocol(Protocol):
    TOOL_TO_ARTIFACT_TYPE = {
        "sql_executor": ArtifactType.DATAFRAME,
        "sql_query": ArtifactType.SQL_QUERY,
        "pandas_transform": ArtifactType.DATAFRAME,
        "pandas_query": ArtifactType.DATAFRAME,
        "plot_generator": ArtifactType.PLOT,
        "code_executor": ArtifactType.CODE_OUTPUT,
        "csv_loader": ArtifactType.DATAFRAME,
    }

    def extract_artifact(self, tool_name, tool_params, tool_output, turn_id) -> ArtifactNode:
        artifact_type = self.TOOL_TO_ARTIFACT_TYPE.get(tool_name, ArtifactType.RAW_TEXT)
        schema = None
        row_count = None

        if artifact_type == ArtifactType.DATAFRAME and hasattr(tool_output, "columns"):
            schema = {
                "columns": list(tool_output.columns),
                "dtypes": {str(k): str(v) for k, v in tool_output.dtypes.items()},
                "shape": tuple(tool_output.shape),
            }
            row_count = len(tool_output)

        artifact = ArtifactNode(
            artifact_id=ArtifactNode.new_id(turn_id, tool_name),
            turn_id=turn_id,
            tool_name=tool_name,
            tool_params=tool_params,
            artifact_type=artifact_type,
            raw_content=tool_output,
            schema=schema,
            row_count=row_count,
        )
        artifact.compact_repr = self.compact_representation(artifact)
        return artifact

    def compact_representation(self, artifact: ArtifactNode, max_tokens: int = 200) -> str:
        if artifact.artifact_type == ArtifactType.DATAFRAME and hasattr(artifact.raw_content, "shape"):
            df = artifact.raw_content
            parts = [f"DataFrame: {df.shape[0]} rows x {df.shape[1]} columns"]
            cols = list(df.columns)
            parts.append(f"Columns: {', '.join(map(str, cols[:15]))}")
            if len(cols) > 15:
                parts.append(f"  ... and {len(cols) - 15} more columns")
            parts.append(f"First 3 rows:\n{df.head(3).to_string()}")
            return "\n".join(parts)
        if artifact.artifact_type == ArtifactType.SQL_QUERY:
            return f"SQL Query:\n{str(artifact.raw_content)[:500]}"
        if artifact.artifact_type == ArtifactType.CODE_OUTPUT:
            return f"Code Output:\n{str(artifact.raw_content)[:400]}"
        return str(artifact.raw_content)[:300]

    def render_artifact_for_context(self, artifact: ArtifactNode, max_tokens: int = 500) -> str:
        if artifact.artifact_type == ArtifactType.DATAFRAME and hasattr(artifact.raw_content, "shape"):
            df = artifact.raw_content
            parts = [f"DataFrame: {df.shape[0]} rows x {df.shape[1]} columns"]
            parts.append(f"Columns: {', '.join(map(str, df.columns))}")

            if max_tokens > 300:
                numeric_cols = df.select_dtypes(include="number").columns
                if len(numeric_cols) > 0:
                    parts.append(f"Stats:\n{df[numeric_cols].describe().to_string()}")

            max_rows = min(len(df), max(3, max_tokens // 50))
            parts.append(f"Data (first {max_rows} rows):\n{df.head(max_rows).to_string()}")

            if "query" in artifact.tool_params:
                parts.append(f"Source query: {artifact.tool_params['query']}")
            return "\n".join(parts)
        return self.compact_representation(artifact, max_tokens)

    def fragment(self, artifact: ArtifactNode, form: str = "full",
                 fragment_spec=None) -> str:
        """Render a DataFrame artifact in the chosen FORM. 'query' = the source
        SQL; 'result'/'both'/'full' = the data (a slice if form='slice')."""
        from ..utils import fragment_spec as fs

        df = artifact.raw_content
        src_query = artifact.tool_params.get("query")
        if form == "query":
            return f"Source query: {src_query}" if src_query else self.compact_representation(artifact)
        if artifact.artifact_type != ArtifactType.DATAFRAME or not hasattr(df, "shape"):
            return self.render_artifact_for_context(artifact)

        view = df
        if form == "slice" and fragment_spec:
            cols = fs.parse_columns(fragment_spec)
            if cols:
                keep = [c for c in cols if c in view.columns]
                if keep:
                    view = view[keep]
            rng = fs.parse_rows(fragment_spec)
            if rng:
                lo, hi = rng
                view = view.iloc[max(0, lo): hi + 1]
            else:
                last = fs.parse_last_rows(fragment_spec)
                if last:
                    view = view.tail(last)
        else:
            # full / result / both: recall-first -> include the data (capped to a
            # sane row count so huge frames don't blow the prompt).
            view = view.head(min(len(view), 40))

        header = f"DataFrame ({view.shape[0]} rows x {view.shape[1]} cols)"
        src = f"\nSource query: {src_query}" if (src_query and form in ("both", "full")) else ""
        return f"{header}:\n{view.to_string()}{src}"

    def extract_entities(self, text: str) -> Set[str]:
        entities: Set[str] = set()
        text_lower = text.lower()
        for word in _WORD_RE.findall(text_lower):
            if word in _DATA_KEYWORDS or "_" in word:
                entities.add(word)
        for q in _QUOTED_RE.findall(text):
            entities.add(q.lower())
        return entities

    def extract_resources(
        self, text: str, tool_calls: "Optional[List[ToolCallRecord]]" = None,
    ) -> List[str]:
        """Resource grounding for data agents: the database the turn works against
        (primary, stable handle) plus the SQL tables it touches. A later turn hitting
        the same database re-enters that working context and should rejoin its cluster
        across any interleaving gap.

        Domain-general (not tied to one eval's wording): we read a ``Database: <id>``
        marker if a schema snippet provides one, and pull FROM/JOIN table names out of
        any SQL in the turn / tool calls. No marker + no SQL → ``[]`` (no resource
        signal, clustering falls back to topic reasoning)."""
        res: List[str] = []
        # Primary handle: an explicit database/schema id from a schema snippet.
        m = _DB_MARKER_RE.search(text or "")
        if m:
            res.append(f"db:{m.group(1).lower()}")
        # Secondary: SQL tables referenced (FROM/JOIN) in the turn text or tool calls.
        sql_blobs = [text or ""]
        for tc in (tool_calls or []):
            q = tc.parameters.get("query") if isinstance(tc.parameters, dict) else None
            if q:
                sql_blobs.append(str(q))
        for blob in sql_blobs:
            for tbl in _SQL_TABLE_RE.findall(blob):
                res.append(f"table:{tbl.lower()}")
        # Dedupe, preserve order.
        seen: Set[str] = set()
        return [r for r in res if not (r in seen or seen.add(r))]

    def summarize_tool_call(self, tool_call: ToolCallRecord) -> str:
        if tool_call.tool_name in ("sql_executor", "sql_query"):
            return f"Executed SQL: {str(tool_call.parameters.get('query', ''))[:100]}..."
        if tool_call.tool_name in ("pandas_transform", "pandas_query"):
            return f"Pandas {tool_call.parameters.get('operation', 'transform')}"
        params = ", ".join(f"{k}={v}" for k, v in list(tool_call.parameters.items())[:3])
        return f"{tool_call.tool_name}({params})"

    def detect_derivation(
        self, artifact: ArtifactNode, existing_artifacts: Dict[str, ArtifactNode],
    ) -> Optional[List[str]]:
        if artifact.artifact_type != ArtifactType.DATAFRAME:
            return None
        if not artifact.schema or "columns" not in artifact.schema:
            return None
        new_cols = set(artifact.schema["columns"])
        parents: List[str] = []
        for aid, existing in existing_artifacts.items():
            if existing.artifact_type != ArtifactType.DATAFRAME:
                continue
            if not existing.schema or "columns" not in existing.schema:
                continue
            existing_cols = set(existing.schema["columns"])
            if new_cols.issubset(existing_cols) and len(new_cols) < len(existing_cols):
                parents.append(aid)
            elif existing_cols and len(new_cols & existing_cols) / len(existing_cols) > 0.5:
                parents.append(aid)
        return parents or None
