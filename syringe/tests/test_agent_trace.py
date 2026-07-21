"""agent_exchange span: emission, payload limits, and tracer-guard behavior.

The agent I/O trace shows exactly what each benchmark agent saw (composed
prompt: dose + recent window + instructions) and what it produced. Contract:
  * emit_agent_exchange records ONE span named "agent_exchange" on the active
    session; payload_* fields keep up to 20k chars at serialization time
    (not the 300-char default);
  * without a tracer it is a silent no-op (baselines never emit);
  * shared runners scope baselines with use_tracer(None) so a stale tracer
    from a prior syringe condition cannot misattribute their spans.
"""
import time

from syringe.observability import (
    MemorySink,
    Tracer,
    current_tracer,
    emit_agent_exchange,
    set_tracer,
    use_tracer,
)


def _exchanges(sink):
    return [s for s in sink.spans if s.name == "agent_exchange"]


def test_emit_records_span_with_full_payload():
    sink = MemorySink()
    set_tracer(Tracer(session_id="ses_test", sink=sink))
    try:
        big_prompt = "P" * 5000          # far beyond the 300-char default cap
        emit_agent_exchange("cosql", big_prompt, "SELECT 1", turn_index=3)
        spans = _exchanges(sink)
        assert len(spans) == 1
        sp = spans[0]
        assert sp.session_id == "ses_test"
        assert sp.fields["benchmark"] == "cosql"
        assert sp.fields["payload_output"] == "SELECT 1"
        assert sp.fields["turn_index"] == 3
        assert sp.end_ts is not None
        # Serialized form (what SQLite/JSONL sinks store): payload survives
        # far past the 300-char default field cap.
        d = sp.to_dict()
        assert d["fields"]["payload_input"] == big_prompt
    finally:
        set_tracer(None)


def test_payload_cap_is_20k_not_unbounded():
    sink = MemorySink()
    set_tracer(Tracer(session_id="ses_cap", sink=sink))
    try:
        emit_agent_exchange("appworld", "X" * 50000, "ok")
        d = _exchanges(sink)[0].to_dict()
        stored = d["fields"]["payload_input"]
        assert len(stored) == 20000 + 1          # cap + ellipsis char
        assert stored.endswith("…")
        # Ordinary fields keep the tight default cap.
        assert len(d["fields"]["benchmark"]) < 300
    finally:
        set_tracer(None)


def test_noop_without_tracer():
    set_tracer(None)
    # Must not raise and must not require any setup.
    emit_agent_exchange("convmem", "prompt", "answer")


def test_started_at_backdates_span():
    sink = MemorySink()
    set_tracer(Tracer(session_id="ses_t0", sink=sink))
    try:
        t0 = time.time() - 5.0
        emit_agent_exchange("taubench", "in", "out", started_at=t0)
        sp = _exchanges(sink)[0]
        assert abs(sp.start_ts - t0) < 0.01
        assert sp.duration_ms >= 4900
    finally:
        set_tracer(None)


def test_use_tracer_none_suppresses_emission():
    """The baseline guard: inside use_tracer(None), a stale outer tracer must
    not receive agent exchanges."""
    sink = MemorySink()
    set_tracer(Tracer(session_id="ses_stale", sink=sink))
    try:
        with use_tracer(None):
            emit_agent_exchange("cosql", "baseline prompt", "baseline sql")
        assert not _exchanges(sink)
        # And back outside the scope, emission works again.
        emit_agent_exchange("cosql", "syringe prompt", "syringe sql")
        assert len(_exchanges(sink)) == 1
    finally:
        set_tracer(None)


def test_second_session_recorder_takes_over_tracer(tmp_path):
    """Regression: a Recorder-installed tracer from session A must be REPLACED
    when session B's Recorder binds — otherwise every span after the first
    session in a process is misattributed to session A."""
    import os
    from syringe.observability import current_tracer, set_tracer
    from syringe.observability.recorder import Recorder, set_store
    from syringe.observability.store import SQLiteObservabilityStore

    store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
    set_store(store)
    set_tracer(None)
    try:
        class _G:  # minimal graph stand-in for Recorder
            def __init__(self, sid):
                self.session_id = sid
                self.config = type("C", (), {"context_budget": 100})()
        Recorder(_G("ses_A"), store=store)
        assert current_tracer().session_id == "ses_A"
        emit_agent_exchange("x", "inA", "outA")
        Recorder(_G("ses_B"), store=store)
        assert current_tracer().session_id == "ses_B"     # took over
        emit_agent_exchange("x", "inB", "outB")
        a = [s for s in store.get_spans("ses_A") if s["name"] == "agent_exchange"]
        b = [s for s in store.get_spans("ses_B") if s["name"] == "agent_exchange"]
        assert len(a) == 1 and len(b) == 1                # no leakage
    finally:
        set_tracer(None)
        set_store(None)


def test_caller_scoped_tracer_still_respected(tmp_path):
    """A tracer the CALLER installed (not recorder-owned) must survive a new
    Recorder binding — the original 'respect the caller' contract."""
    from syringe.observability import Tracer, MemorySink, current_tracer, set_tracer
    from syringe.observability.recorder import Recorder, set_store
    from syringe.observability.store import SQLiteObservabilityStore

    store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
    set_store(store)
    mine = Tracer(session_id="ses_mine", sink=MemorySink())
    set_tracer(mine)
    try:
        class _G:
            def __init__(self, sid):
                self.session_id = sid
                self.config = type("C", (), {"context_budget": 100})()
        Recorder(_G("ses_new"), store=store)
        assert current_tracer() is mine                   # untouched
    finally:
        set_tracer(None)
        set_store(None)


# --------------------------------------------------------------------------- #
# observed_baseline_session — gives a BASELINE condition (no Syringe graph)
# its own real session + tracer, so its agent_exchange calls actually land.
# --------------------------------------------------------------------------- #

import json

from syringe.observability.recorder import observed_baseline_session, set_store
from syringe.observability.store import SQLiteObservabilityStore


def test_baseline_session_captures_a_real_span(tmp_path):
    import os
    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        with observed_baseline_session("cosql long · mem0", benchmark="cosql") as sid:
            assert sid is not None
            emit_agent_exchange("cosql", "test prompt", "test output")
        spans = [s for s in store.get_spans(sid) if s["name"] == "agent_exchange"]
        assert len(spans) == 1
        fields = json.loads(spans[0]["fields"])
        assert fields["payload_input"] == "test prompt"
        assert fields["payload_output"] == "test output"
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)


def test_baseline_session_is_true_noop_when_observe_disabled(tmp_path):
    import os
    os.environ.pop("SYRINGE_OBSERVE", None)
    set_store(None)
    with observed_baseline_session("cosql long · mem0") as sid:
        assert sid is None
        assert current_tracer() is None
        emit_agent_exchange("cosql", "x", "y")   # must not raise


def test_sequential_baseline_sessions_do_not_cross_contaminate(tmp_path):
    import os
    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        with observed_baseline_session("cosql · full_history") as sid_a:
            emit_agent_exchange("cosql", "A prompt", "A output")
        with observed_baseline_session("cosql · mem0") as sid_b:
            emit_agent_exchange("cosql", "B prompt", "B output")
        assert sid_a != sid_b
        fa = json.loads([s for s in store.get_spans(sid_a)
                         if s["name"] == "agent_exchange"][0]["fields"])
        fb = json.loads([s for s in store.get_spans(sid_b)
                         if s["name"] == "agent_exchange"][0]["fields"])
        assert fa["payload_input"] == "A prompt"
        assert fb["payload_input"] == "B prompt"
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)


def test_baseline_session_tracer_scope_exits_cleanly(tmp_path):
    import os
    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        assert current_tracer() is None
        with observed_baseline_session("x") as sid:
            assert current_tracer() is not None
            assert current_tracer().session_id == sid
        assert current_tracer() is None
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)


# --------------------------------------------------------------------------- #
# start_baseline_session — long-lived variant for a conversation spanning
# many separate calls (tau2's get_init_state / _generate_next_message split)
# --------------------------------------------------------------------------- #

from syringe.observability.recorder import start_baseline_session


def test_start_baseline_session_captures_across_multiple_calls(tmp_path):
    import os
    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        set_tracer(None)
        sid = start_baseline_session("tau2 recent_history")
        assert sid is not None
        emit_agent_exchange("tau2", "turn 1", "out 1")
        emit_agent_exchange("tau2", "turn 2", "out 2")
        spans = [s for s in store.get_spans(sid) if s["name"] == "agent_exchange"]
        assert len(spans) == 2
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_start_baseline_session_takes_over_from_prior_conversation(tmp_path):
    """Same ownership contract as Recorder._install_tracer: a second
    conversation's session must REPLACE the first's recorder-owned tracer,
    or every conversation after the first in a process gets misattributed."""
    import os
    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        set_tracer(None)
        sid_a = start_baseline_session("conv A")
        emit_agent_exchange("tau2", "A", "A-out")
        sid_b = start_baseline_session("conv B")
        assert sid_b != sid_a
        assert current_tracer().session_id == sid_b
        emit_agent_exchange("tau2", "B", "B-out")
        a_spans = [s for s in store.get_spans(sid_a) if s["name"] == "agent_exchange"]
        b_spans = [s for s in store.get_spans(sid_b) if s["name"] == "agent_exchange"]
        assert len(a_spans) == 1 and len(b_spans) == 1
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_start_baseline_session_respects_caller_scoped_tracer(tmp_path):
    import os
    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        mine = Tracer(session_id="ses_mine", sink=MemorySink())
        set_tracer(mine)
        start_baseline_session("should not replace mine")
        assert current_tracer() is mine
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_start_baseline_session_returns_none_when_observe_disabled():
    import os
    os.environ.pop("SYRINGE_OBSERVE", None)
    set_tracer(None)
    set_store(None)
    sid = start_baseline_session("x")
    assert sid is None
    assert current_tracer() is None
