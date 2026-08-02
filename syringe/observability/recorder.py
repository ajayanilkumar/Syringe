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


def record_llm_call(call: Dict[str, Any]) -> None:
    """Write one captured LLM exchange (see ``syringe.llm.tracing``) to the
    shared store. Never raises.

    Reaching here means an observed session is active (the caller gates on a
    live tracer), so this deliberately does NOT re-check ``observe_enabled()``
    — that only reads the env var and would drop every call from a run enabled
    via ``Syringe(observe=True)``."""
    if not call.get("session_id"):
        return
    try:
        get_store().record_llm_call(call)
    except Exception:
        pass  # capture must never break a run


def _current_op_id() -> Optional[str]:
    """op_id of the enclosing draw/ingest span — the join key from a turn or
    draw to the LLM calls that produced it."""
    try:
        from .trace import _span_stack
        stack = _span_stack.get()
        return stack[-1].op_id if stack else None
    except Exception:
        return None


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


def observed_baseline_session(label: str, benchmark: Optional[str] = None,
                              store: Optional[SQLiteObservabilityStore] = None):
    """Give a BASELINE condition (no Syringe graph) its own real observability
    session — a session row in the store plus a tracer, so its
    ``emit_agent_exchange`` calls actually land instead of silently no-op'ing.

    Baselines never construct a ``Syringe``/``Recorder``, so without this
    there is nothing to install a tracer and nowhere for a session row to
    come from — every shared runner (cosql/appworld/tau-bench) deliberately
    scopes non-syringe conditions to ``use_tracer(None)`` (so a stale tracer
    left by a PRIOR syringe condition in the same process can't misattribute
    their spans), which correctly means zero capture, by design, for a
    baseline run today.

    Use as a context manager around one baseline condition's work:
        with observed_baseline_session("cosql long · mem0", benchmark="cosql"):
            ... run the condition, calling emit_agent_exchange as usual ...

    Not a no-op unless observability is off: mirrors ``observe_enabled()`` so
    a call site can use this unconditionally and it costs nothing when
    SYRINGE_OBSERVE is unset."""
    from contextlib import contextmanager
    from .ids import new_id
    from .trace import Tracer, use_tracer

    @contextmanager
    def _cm():
        if not observe_enabled():
            yield None
            return
        st = store or get_store()
        session_id = new_id("ses")
        st.upsert_session(session_id, label=label,
                          metadata={"benchmark": benchmark, "kind": "baseline"})
        tracer = Tracer(session_id=session_id, sink=_StoreSpanSink(st))
        with use_tracer(tracer):
            yield session_id

    return _cm()


def start_baseline_session(label: str, benchmark: Optional[str] = None,
                           store: Optional[SQLiteObservabilityStore] = None
                           ) -> Optional[str]:
    """Long-lived variant of ``observed_baseline_session`` for a conversation
    that spans many separate calls with no single enclosing ``with`` block
    (e.g. tau2's ``LLMAgent.get_init_state()`` fires once per conversation,
    then ``_generate_next_message`` fires many times afterward — there is no
    natural place to close a context manager between them).

    Installs a tracer directly via ``set_tracer`` (never restored), marked
    ``_recorder_owned`` — same ownership contract as ``Recorder._install_tracer``,
    so the NEXT session's ``start_baseline_session`` or ``Recorder`` correctly
    takes over instead of respecting a stale tracer from THIS one (the exact
    bug fixed earlier for Syringe-side sessions: every conversation after the
    first in a process was silently misattributed onto it). A caller-scoped
    tracer (tests, a `with use_tracer(...)` block) is still respected and
    left untouched.

    Call once per conversation (typically from ``get_init_state``). Returns
    the session_id, or None when observability is off — check for None if
    the caller wants to skip other observability work."""
    from .ids import new_id
    from .trace import Tracer, current_tracer, set_tracer

    if not observe_enabled():
        return None
    cur = current_tracer()
    if cur is not None and not getattr(cur, "_recorder_owned", False):
        return getattr(cur, "session_id", None)  # respect a caller-scoped tracer
    st = store or get_store()
    session_id = new_id("ses")
    st.upsert_session(session_id, label=label,
                      metadata={"benchmark": benchmark, "kind": "baseline"})
    tracer = Tracer(session_id=session_id, sink=_StoreSpanSink(st))
    tracer._recorder_owned = True
    set_tracer(tracer)
    return session_id


class Recorder:
    """Bound to one SessionGraph; writes its history to the shared store."""

    def __init__(self, graph, store: Optional[SQLiteObservabilityStore] = None,
                 label: Optional[str] = None):
        self.graph = graph
        self.store = store or get_store()
        self.session_id = graph.session_id
        meta = {
            "context_budget": getattr(graph.config, "context_budget", None),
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
                "references": list(getattr(turn, "references", []) or []),
                "op_id": _current_op_id(),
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
                "op_id": _current_op_id(),
            })
        except Exception:
            pass
