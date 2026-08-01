"""FastAPI app serving the durable observability store to the UI.

Read-only REST over the SQLite capture: list runs, drill into a session's turns,
draws (dose + route/cascade trace), cluster snapshots at any point, and spans.
JSON columns are decoded so the UI gets real objects, not strings.

Run:
    python -m syringe.observability.server         # uvicorn on :8848
    # or: uvicorn syringe.observability.server.app:app
"""
from __future__ import annotations

import json
from typing import Any, Optional

from ..store import SQLiteObservabilityStore, default_db_path

# JSON-text columns to decode back into objects per table.
_JSON_COLS = {
    "sessions": {"metadata"},
    "turns": {"entities", "keyphrases", "resources", "tool_calls", "messages"},
    "draws": {"routed_clusters", "query_entities", "scored_turns", "cascade_trace",
              "referenced_turn_ids", "referenced_artifact_ids", "dose_sections"},
    "snapshots": {"clusters"},
    "artifacts": {"schema", "raw_content"},
    "spans": {"fields"},
    "eval_runs": {"params", "models", "metrics", "session_ids"},
}


def _decode(row: dict, table: str) -> dict:
    if not row:
        return row
    cols = _JSON_COLS.get(table, set())
    out = dict(row)
    for c in cols:
        v = out.get(c)
        if isinstance(v, str):
            try:
                out[c] = json.loads(v)
            except Exception:
                pass
    return out


def create_app(db_path: Optional[str] = None):
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware

    store = SQLiteObservabilityStore(db_path or str(default_db_path()))
    app = FastAPI(title="Syringe Observability", version="1.0")
    # Dev UI runs on a separate Vite port; allow it.
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "db": str(store.path)}

    @app.get("/api/sessions")
    def sessions():
        return [_decode(s, "sessions") for s in store.list_sessions()]

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str):
        s = store.get_session(session_id)
        if not s:
            raise HTTPException(404, "session not found")
        return _decode(s, "sessions")

    @app.get("/api/sessions/{session_id}/turns")
    def turns(session_id: str):
        return [_decode(t, "turns") for t in store.get_turns(session_id)]

    @app.get("/api/sessions/{session_id}/draws")
    def draws(session_id: str):
        return [_decode(d, "draws") for d in store.get_draws(session_id)]

    @app.get("/api/sessions/{session_id}/snapshots")
    def snapshots(session_id: str):
        return [_decode(s, "snapshots") for s in store.get_snapshots(session_id)]

    @app.get("/api/sessions/{session_id}/snapshot")
    def snapshot_at(session_id: str, turn_count: int):
        """Cluster/summary state as it was AFTER ``turn_count`` turns (scrubbing)."""
        s = store.get_snapshot_at(session_id, turn_count)
        if not s:
            raise HTTPException(404, "no snapshot")
        return _decode(s, "snapshots")

    @app.get("/api/sessions/{session_id}/artifacts")
    def artifacts(session_id: str):
        return [_decode(a, "artifacts") for a in store.get_artifacts(session_id)]

    @app.get("/api/sessions/{session_id}/spans")
    def spans(session_id: str):
        return [_decode(s, "spans") for s in store.get_spans(session_id)]

    @app.get("/api/sessions/{session_id}/llm_calls")
    def llm_calls(session_id: str):
        """The prompt chain: every LLM call, with the exact prompt and response.
        ``op_id`` joins each call to the draw/turn it produced."""
        return store.get_llm_calls(session_id)

    @app.get("/api/sessions/{session_id}/full")
    def full(session_id: str):
        """Everything for one session in one payload (convenience for the UI)."""
        s = store.get_session(session_id)
        if not s:
            raise HTTPException(404, "session not found")
        return {
            "session": _decode(s, "sessions"),
            "turns": [_decode(t, "turns") for t in store.get_turns(session_id)],
            "draws": [_decode(d, "draws") for d in store.get_draws(session_id)],
            "snapshots": [_decode(sn, "snapshots") for sn in store.get_snapshots(session_id)],
            "artifacts": [_decode(a, "artifacts") for a in store.get_artifacts(session_id)],
            "spans": [_decode(sp, "spans") for sp in store.get_spans(session_id)],
            "llm_calls": store.get_llm_calls(session_id),
        }

    @app.get("/api/runs")
    def eval_runs(benchmark: Optional[str] = None):
        """The AAAI results ledger: one row per finished eval run (metrics +
        params + models + git commit + linked captured sessions)."""
        return [_decode(r, "eval_runs") for r in store.list_eval_runs(benchmark)]

    @app.delete("/api/sessions/{session_id}")
    def delete(session_id: str):
        store.delete_session(session_id)
        return {"deleted": session_id}

    # Serve the built UI (syringe/observability/ui/dist) if present, so the whole
    # thing runs from one process: python -m syringe.observability.server.
    from pathlib import Path
    dist = Path(__file__).resolve().parents[1] / "ui" / "dist"
    if dist.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="ui")

    app.state.store = store
    return app


# Module-level app for `uvicorn ...app:app`
app = create_app()
