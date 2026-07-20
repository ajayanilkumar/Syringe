"""Opt-in run recorder — captures a SessionGraph's history into the durable
SQLite store so the observability UI can browse it after shutdown.

Off by default (zero overhead). Enable per-run via ``Syringe(observe=True)`` or
globally via ``SYRINGE_OBSERVE=1``. When on, the SessionGraph calls this
recorder after each ingest and each draw; the recorder extracts the wire-safe
detail (NO embeddings — they're large and not UI-useful) and writes:
  - the turn (exchange, summary, cluster, entities, messages),
  - a cluster snapshot (clusters + summaries + membership after this turn),
  - the draw (query, resolved query, route trace, cascade trace, the Dose).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .store import SQLiteObservabilityStore

# One shared store process-wide (all recorded sessions land in the same .db).
_STORE: Optional[SQLiteObservabilityStore] = None


def observe_enabled(flag: Optional[bool] = None) -> bool:
    """Resolve whether capture is on: explicit flag wins, else SYRINGE_OBSERVE env."""
    if flag is not None:
        return flag
    return os.getenv("SYRINGE_OBSERVE", "").lower() in ("1", "true", "yes", "on")


def get_store() -> SQLiteObservabilityStore:
    global _STORE
    if _STORE is None:
        _STORE = SQLiteObservabilityStore()
    return _STORE


def set_store(store: Optional[SQLiteObservabilityStore]) -> None:
    """Override the shared store (tests point this at a temp db)."""
    global _STORE
    _STORE = store


def _tool_calls(turn) -> List[dict]:
    out = []
    for tc in getattr(turn, "tool_calls", []) or []:
        out.append({"tool_name": getattr(tc, "tool_name", ""),
                    "parameters": getattr(tc, "parameters", {}),
                    "result_summary": getattr(tc, "result_summary", ""),
                    "artifact_id": getattr(tc, "artifact_id", None)})
    return out


def _messages(turn) -> Optional[List[dict]]:
    msgs = getattr(turn, "messages", None)
    if not msgs:
        return None
    out = []
    for m in msgs:
        out.append({"role": getattr(m, "role", "user"),
                    "content": getattr(m, "content", "") or "",
                    "metadata": getattr(m, "metadata", {}) or {}})
    return out


def _artifact_record(art) -> dict:
    """Wire-safe artifact incl. FULL raw_content (the actual data, e.g. SQL
    rows). raw_content may be an arbitrary object (DataFrame, dict, tuples) —
    JSON-serialize best-effort, falling back to str() so nothing is lost."""
    raw = getattr(art, "raw_content", None)
    try:
        import json as _json
        _json.dumps(raw, default=str)   # probe serializability
        raw_json = raw
    except Exception:
        raw_json = str(raw)
    at = getattr(art, "artifact_type", None)
    return {
        "artifact_id": getattr(art, "artifact_id", ""),
        "turn_id": getattr(art, "turn_id", None),
        "tool_name": getattr(art, "tool_name", None),
        "artifact_type": getattr(at, "value", at),
        "compact_repr": getattr(art, "compact_repr", ""),
        "schema": getattr(art, "schema", None),
        "row_count": getattr(art, "row_count", None),
        "raw_content": raw_json,
    }


def _clusters_snapshot(graph) -> List[dict]:
    snap = []
    for cid, c in graph.clusters.items():
        snap.append({
            "cluster_id": cid,
            "label": getattr(c, "label", ""),
            "summary": getattr(c, "summary", ""),
            "turn_ids": list(getattr(c, "turn_ids", [])),
            "turn_count": getattr(c, "turn_count", 0),
            "importance": getattr(c, "importance_score", 1.0),
        })
    return snap


class _StoreSpanSink:
    """A tracer Sink that persists finished spans into the observability store,
    so the UI can show the full timing/decision tree per session."""

    def __init__(self, store):
        self.store = store

    def emit(self, span) -> None:
        try:
            self.store.record_span(span.to_dict())
        except Exception:
            pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class Recorder:
    """Bound to one SessionGraph; writes its history to the shared store."""

    def __init__(self, graph, store: Optional[SQLiteObservabilityStore] = None,
                 label: Optional[str] = None):
        self.graph = graph
        self.store = store or get_store()
        self.session_id = graph.session_id
        meta = {
            "context_budget": getattr(graph.config, "context_budget", None),
            "rerank": getattr(graph.config, "rerank", None),
            "summary_llm": getattr(getattr(graph, "summary_llm", None), "model", None),
            "reasoning_llm": getattr(getattr(graph, "reasoning_llm", None), "model", None),
            "embedding_model": type(getattr(graph, "embedding_model", None)).__name__,
        }
        self.store.upsert_session(self.session_id, label=label, metadata=meta)
        # Sequence lint (harness contract): the expected cadence is one draw
        # per turn, ingest-invalidated. A second draw with NO intervening ingest
        # is almost always a harness bug (draw-per-agent-step instead of
        # draw-per-user-turn) — warn loudly, once per session.
        self._last_event: Optional[str] = None
        self._double_draws = 0
        # Attach a per-session tracer so spans (cascade decisions, timings) are
        # captured too. Uses the ambient contextvar tracer if the caller already
        # set one; otherwise installs ours for this graph's session.
        self._install_tracer()

    def _install_tracer(self):
        try:
            from .trace import Tracer, current_tracer, set_tracer
            cur = current_tracer()
            # Respect a tracer the CALLER explicitly scoped (tests, custom
            # sinks) — but a tracer installed by a PREVIOUS session's Recorder
            # must be replaced, or every session after the first in a process
            # would keep emitting spans (cascade decisions, agent_exchange
            # I/O) into that first session forever.
            if cur is not None and not getattr(cur, "_recorder_owned", False):
                return
            tracer = Tracer(session_id=self.session_id,
                            sink=_StoreSpanSink(self.store))
            tracer._recorder_owned = True
            set_tracer(tracer)
        except Exception:
            pass

    def on_turn(self, turn) -> None:
        """After an ingest: record the turn + a fresh cluster snapshot."""
        self._last_event = "turn"
        try:
            self.store.record_turn(self.session_id, {
                "turn_id": turn.turn_id,
                "user_query": getattr(turn, "user_query", ""),
                "resolved_text": getattr(turn, "resolved_text", ""),
                "agent_response": getattr(turn, "agent_response", ""),
                "turn_summary": getattr(turn, "turn_summary", ""),
                "cluster_id": getattr(turn, "cluster_id", None),
                "event_date": getattr(turn, "event_date", None),
                "entities": list(getattr(turn, "entities", []) or []),
                "keyphrases": list(getattr(turn, "keyphrases", []) or []),
                "resources": list(getattr(turn, "resources", []) or []),
                "tool_calls": _tool_calls(turn),
                "messages": _messages(turn),
                "token_count": getattr(turn, "token_count", 0),
            })
            # Tier 3: persist this turn's artifacts with their FULL data (rows),
            # so the UI shows real results, not just the row-count shape.
            for aid in getattr(turn, "artifact_ids", []) or []:
                art = self.graph.artifacts.get(aid)
                if art is not None:
                    self.store.record_artifact(self.session_id, _artifact_record(art))
            self.store.record_snapshot(
                self.session_id, turn_count=len(self.graph.turns),
                clusters=_clusters_snapshot(self.graph),
                n_turns=len(self.graph.turns), n_edges=len(self.graph.edges))
        except Exception:
            pass  # capture must never break a run

    def on_draw(self, query: str, dose) -> None:
        """After a draw: record the query, route/cascade trace, and the Dose."""
        if self._last_event == "draw":
            self._double_draws += 1
            if self._double_draws == 1:  # once per session, not per violation
                import warnings
                warnings.warn(
                    f"[syringe sequence lint] session {self.session_id}: draw() "
                    f"called again with no intervening ingest. Memory state has "
                    f"not changed, so this dose is redundant — the harness "
                    f"should draw once per turn and reuse the dose until the "
                    f"next ingest (see ENGINEERING.md harness contract).",
                    stacklevel=3)
        self._last_event = "draw"
        try:
            meta = dose.metadata or {}
            rt = meta.get("route_trace")
            scored = []
            routed_clusters, resolved_query, routed_via, query_entities, reasoning = \
                [], query, None, [], None
            if rt is not None:
                resolved_query = getattr(rt, "resolved_query", query) or query
                routed_via = getattr(rt, "routed_via", None)
                routed_clusters = list(getattr(rt, "routed_clusters", []) or [])
                query_entities = list(getattr(rt, "query_entities", []) or [])
                reasoning = getattr(rt, "reasoning", None)
                for st in getattr(rt, "scored_turns", []) or []:
                    scored.append({"turn_id": st.turn_id, "cluster_id": st.cluster_id,
                                   "score": st.score, "text": st.text})
            try:
                dose_text = dose.to_string(view="chat")
            except Exception:
                dose_text = ""
            self.store.record_draw(self.session_id, {
                "at_turn_count": len(self.graph.turns),
                "query": query,
                "resolved_query": resolved_query,
                "routed_via": routed_via,
                "routed_clusters": routed_clusters,
                "query_entities": query_entities,
                "reasoning": reasoning,
                "scored_turns": scored,
                "cascade_trace": meta.get("cascade_trace") or {},
                "referenced_turn_ids": list(dose.referenced_turn_ids),
                "referenced_artifact_ids": list(dose.referenced_artifact_ids),
                "dose_sections": dict(dose.sections),
                "dose_text": dose_text,
                "total_tokens": dose.total_tokens,
                "used_memory": meta.get("used_memory", False),
            })
        except Exception:
            pass
