"""Harness contract enforcement — the one-time sequencing audit, made permanent.

Contract (ENGINEERING.md): per user turn, draw at most once BEFORE acting;
ingest exactly once AFTER the exchange completes; a dose is stale only after
an ingest (intra-turn agent steps reuse it); consecutive ingests are allowed,
consecutive draws are not.

Covers: (1) the sequence validator over a synthetic capture DB, (2) the
recorder's double-draw lint, (3) spy-context-manager call-order audits for
the CoSQL and CORAL harness loops (every condition shares the same loop, so
one spy per harness proves the loop shape for all conditions), (4) the
tau-bench v1 context manager's eager-ingest + draw-once behavior.
"""
import os
import sqlite3
import tempfile
import warnings

import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import HashingEmbeddingModel
from syringe.llm import StubRetrievalLLM


# ------------------------------------------------------ sequence validator

def _fake_capture_db(events_by_session):
    """events_by_session: {sid: [("I"|"D", idx), ...]} in intended order."""
    path = tempfile.mktemp(suffix=".db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE sessions (session_id TEXT, label TEXT, created_at REAL)")
    con.execute("CREATE TABLE turns (session_id TEXT, turn_id INT, created_at REAL)")
    con.execute("CREATE TABLE draws (session_id TEXT, seq INT, created_at REAL)")
    t = 1000.0
    for sid, events in events_by_session.items():
        con.execute("INSERT INTO sessions VALUES (?,?,?)", (sid, sid, t))
        for kind, idx in events:
            t += 1.0
            table = "turns" if kind == "I" else "draws"
            col = "turn_id" if kind == "I" else "seq"
            con.execute(f"INSERT INTO {table} (session_id,{col},created_at) "
                        f"VALUES (?,?,?)", (sid, idx, t))
    con.commit(); con.close()
    return path


def test_validator_passes_alternating_and_consecutive_ingests():
    from syringe.observability.validate import validate_session
    db = _fake_capture_db({
        "alt": [("I", 0), ("D", 0), ("I", 1), ("D", 1), ("I", 2)],
        # consecutive ingests are LEGAL (CORAL gold-turn-only draws)
        "multi_ingest": [("I", 0), ("I", 1), ("D", 0), ("I", 2), ("I", 3), ("D", 1)],
    })
    assert validate_session(db, "alt").ok
    assert validate_session(db, "multi_ingest").ok
    os.unlink(db)


def test_validator_flags_double_draws():
    from syringe.observability.validate import validate_session
    db = _fake_capture_db({
        # the old tau2 pathology: one ingest, then a draw spray
        "tau2_bug": [("I", 0), ("D", 0), ("D", 1), ("D", 2)],
    })
    rep = validate_session(db, "tau2_bug")
    assert not rep.ok and rep.double_draws == 2
    os.unlink(db)


# ------------------------------------------------------ recorder lint

def test_recorder_warns_on_double_draw(tmp_path):
    from syringe.observability import recorder as rec
    from syringe.observability.store import SQLiteObservabilityStore
    store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
    rec.set_store(store)
    try:
        sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                     SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                     retrieval_llm=StubRetrievalLLM(), observe=True)
        sg.inject("load the sales table", agent_response="loaded")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sg.draw("what did we load?")   # fine: ingest -> draw
            sg.draw("what did we load?")   # VIOLATION: draw -> draw
        lint = [w for w in caught if "sequence lint" in str(w.message)]
        assert len(lint) == 1, "exactly one warning per session"
        # a third violation must not spam another warning
        with warnings.catch_warnings(record=True) as caught2:
            warnings.simplefilter("always")
            sg.draw("again?")
        assert not [w for w in caught2 if "sequence lint" in str(w.message)]
    finally:
        rec.set_store(None)
        store.close()
        from syringe.observability.trace import set_tracer
        set_tracer(None)   # recorder installed a session tracer; don't leak it


def test_recorder_quiet_on_conformant_sequence(tmp_path):
    from syringe.observability import recorder as rec
    from syringe.observability.store import SQLiteObservabilityStore
    store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
    rec.set_store(store)
    try:
        sg = Syringe(DataAnalyticsProtocol(), HashingEmbeddingModel(dim=64),
                     SyringeConfig(generate_summaries=False, cluster_threshold=0.3),
                     retrieval_llm=StubRetrievalLLM(), observe=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for i in range(3):
                sg.inject(f"query number {i}", agent_response="ok")
                sg.draw(f"question about {i}")
        assert not [w for w in caught if "sequence lint" in str(w.message)]
    finally:
        rec.set_store(None)
        store.close()
        from syringe.observability.trace import set_tracer
        set_tracer(None)   # recorder installed a session tracer; don't leak it


# ------------------------------------------------------ CoSQL loop shape

_FALLBACK = "/Users/anilrao/Documents/GitHub/GRASP/dataset_generation/cosql_dataset"
_COSQL = os.getenv("COSQL_DIR") or (_FALLBACK if os.path.isdir(_FALLBACK) else None)
_has_cosql = pytest.mark.skipif(_COSQL is None, reason="CoSQL dataset not available")


class _SpyCoSQLContext:
    """Records the call order the harness loop actually makes."""
    name = "spy"

    def __init__(self):
        self.calls = []

    def reset(self, database_id, cosql_dir):
        self.calls.append("reset")

    def context(self, question):
        self.calls.append("context")
        return ""

    def record(self, question, sql, rows):
        self.calls.append("record")

    def referenced_turn_indices(self, question):
        return None


class _FixedSQL:
    def generate_structured(self, prompt, schema, max_tokens=512):
        return schema(sql="SELECT 1")

    def generate(self, prompt, max_tokens=512):
        return "SELECT 1"


@_has_cosql
def test_cosql_loop_alternates_context_record_per_turn():
    from syringe.eval.cosql import load_dialogues
    from syringe.eval.cosql.agent import CoSQLAgent
    d = load_dialogues("dev", cosql=_COSQL, limit=1)[0]
    spy = _SpyCoSQLContext()
    CoSQLAgent(_FixedSQL(), spy, cosql_dir=_COSQL).run(d)
    n = len(d.turns)
    assert spy.calls == ["reset"] + ["context", "record"] * n


# ------------------------------------------------------ CORAL loop shape

def test_coral_loop_ingests_every_turn_and_draws_only_gold():
    from syringe.eval.coral.loader import CoralSession, CoralTurn
    from syringe.eval.coral.runner import run_condition

    class _SpyQueryContext:
        def __init__(self):
            self.calls = []

        def reset(self):
            self.calls.append("reset")

        def query(self, turn):
            self.calls.append(f"query:{turn.turn_id}")
            return turn.question

        def record(self, turn):
            self.calls.append(f"record:{turn.turn_id}")

    class _FakeIndex:
        def search(self, query, k=20):
            return ["p1"]

    turns = [
        CoralTurn("c1", 1, "who is X?", "X is ...", gold_pids=[]),
        CoralTurn("c1", 2, "what team?", "team ...", gold_pids=["p1"]),
        CoralTurn("c1", 3, "since when?", "since ...", gold_pids=[]),
        CoralTurn("c1", 4, "any trophies?", "yes ...", gold_pids=["p2"]),
    ]
    sess = CoralSession(session_id="c1", turns=turns)
    spy = _SpyQueryContext()
    run_condition("spy", spy, [sess], _FakeIndex(), verbose=False)
    # every turn recorded IN ORDER; query fired only on gold turns (2, 4),
    # and always BEFORE that turn's record
    assert spy.calls == ["reset", "record:1", "query:2", "record:2",
                         "record:3", "query:4", "record:4"]


# ------------------------------------------------------ tau v1 contract

def test_tau_v1_eager_ingest_and_draw_once_per_user_turn():
    from syringe.eval.taubench.agent import SyringeTauContext
    cm = SyringeTauContext(HashingEmbeddingModel(dim=64),
                           SyringeConfig(context_budget=400,
                                         generate_summaries=False,
                                         cluster_threshold=0.3),
                           retrieval_llm=StubRetrievalLLM(),
                           recent_token_budget=10_000)
    cm.reset("WIKI", "my order w123 is missing")
    draw_calls = []
    orig = cm.sg.draw

    def spy_draw(q, exclude_turn_ids=None):
        draw_calls.append(q)
        return orig(q, exclude_turn_ids=exclude_turn_ids)

    cm.sg.draw = spy_draw

    cm.messages()                       # turn 1: empty graph -> no draw
    cm.record_assistant({"role": "assistant", "content": "checking"})
    cm.messages()                       # intra-turn: still no draw
    assert len(cm.sg.turns) == 0 and draw_calls == []

    cm.record_user("also check order w456")   # completes exchange 1 -> ingest
    assert len(cm.sg.turns) == 1, "eager ingest on user-turn boundary"
    cm.messages()                       # turn 2 starts -> exactly one draw
    cm.messages()                       # repeat call, same turn -> cached
    cm.record_assistant({"role": "assistant", "content": "on it"})
    cm.messages()                       # intra-turn step -> cached
    assert len(draw_calls) == 1
    assert draw_calls[0] == "also check order w456"


# ------------------------------------------------------ cosql baseline observability

def test_cosql_checkpointed_gives_baseline_conditions_their_own_session():
    """Regression: baseline conditions (no Syringe graph) used to be scoped to
    use_tracer(None) -- correct to prevent misattributing onto a stale
    syringe tracer, but it also meant zero observability capture for
    baselines. run_cosql_checkpointed now wraps each baseline dialogue in
    observed_baseline_session, giving it the SAME per-dialogue session
    granularity syringe gets natively via its own reset()."""
    import os
    from unittest.mock import patch

    from syringe.eval.checkpoint import JSONLCheckpoint
    from syringe.eval.cosql.loader import CoSQLDialogue, CoSQLTurn
    from syringe.eval.cosql.agent import DialogueTrace, TurnResult
    from syringe.eval.cosql import runner as cosql_runner
    from syringe.observability import current_tracer, emit_agent_exchange
    from syringe.observability.recorder import set_store
    from syringe.observability.store import SQLiteObservabilityStore

    os.environ["SYRINGE_OBSERVE"] = "1"
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteObservabilityStore(os.path.join(tmpdir, "obs.db"))
            set_store(store)

            dialogue = CoSQLDialogue(
                database_id="car_1", dialogue_id="d0",
                turns=[CoSQLTurn(utterance="how many cars?", query="SELECT COUNT(*) FROM cars")])

            def fake_run_dialogue(d, llm, ctx, cosql_dir=None):
                # Emit an agent_exchange the way CoSQLAgent.run really does,
                # so the test proves the SESSION plumbing works end-to-end,
                # not just that a session row gets created.
                emit_agent_exchange("cosql", "fake prompt", "SELECT COUNT(*) FROM cars")
                return DialogueTrace(db=d.database_id, turns=[
                    TurnResult(question="how many cars?", pred_sql="SELECT COUNT(*) FROM cars",
                              correct=True, prompt_tokens=42)])

            checkpoint = JSONLCheckpoint(os.path.join(tmpdir, "ckpt.jsonl"))
            with patch.object(cosql_runner, "run_dialogue", fake_run_dialogue):
                cosql_runner.run_cosql_checkpointed(
                    checkpoint, {"mem0": lambda: object()}, [dialogue], llm=None,
                    progress=False)

            assert current_tracer() is None  # scope exited cleanly, nothing leaked

            sessions = store.list_sessions() if hasattr(store, "list_sessions") else None
            # Find the session via its recorded span instead of relying on a
            # possibly-absent list_sessions() helper.
            import sqlite3
            conn = sqlite3.connect(os.path.join(tmpdir, "obs.db"))
            rows = conn.execute(
                "SELECT session_id, label FROM sessions WHERE label LIKE 'cosql mem0%'").fetchall()
            assert len(rows) == 1
            session_id, label = rows[0]
            assert label == "cosql mem0 · car_1"

            spans = [s for s in store.get_spans(session_id) if s["name"] == "agent_exchange"]
            assert len(spans) == 1
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
