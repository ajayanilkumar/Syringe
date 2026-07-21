"""Post-run coverage verification (syringe/observability/verify.py) — did
every condition a notebook ran actually get a populated observability
session, or does one have a silent tracer-scoping gap."""
import os

from syringe.observability import emit_agent_exchange, set_tracer
from syringe.observability.recorder import observed_baseline_session, set_store
from syringe.observability.store import SQLiteObservabilityStore
from syringe.observability.verify import check_coverage, print_coverage_report


def test_fully_covered_conditions_report_ok(tmp_path):
    os.environ["SYRINGE_OBSERVE"] = "1"
    set_tracer(None)
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        for cond in ("mem0", "langmem"):
            with observed_baseline_session(f"cosql {cond} · car_1", benchmark="cosql"):
                emit_agent_exchange("cosql", "prompt", "output")

        coverage = check_coverage(store, ["mem0", "langmem"], label_prefix="cosql ")
        assert coverage["mem0"].fully_covered
        assert coverage["langmem"].fully_covered
        assert coverage["mem0"].n_sessions == 1
        assert coverage["mem0"].n_sessions_with_spans == 1
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_missing_condition_reports_zero_sessions(tmp_path):
    os.environ["SYRINGE_OBSERVE"] = "1"
    set_tracer(None)
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        with observed_baseline_session("cosql mem0 · car_1", benchmark="cosql"):
            emit_agent_exchange("cosql", "prompt", "output")

        # "zep" never ran -> zero sessions, not covered
        coverage = check_coverage(store, ["mem0", "zep"], label_prefix="cosql ")
        assert coverage["mem0"].fully_covered
        assert not coverage["zep"].fully_covered
        assert coverage["zep"].n_sessions == 0
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_session_with_no_spans_reports_partial(tmp_path):
    """A session got created but no agent_exchange landed -- the exact
    tracer-scoping gap this check exists to catch."""
    os.environ["SYRINGE_OBSERVE"] = "1"
    set_tracer(None)
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        with observed_baseline_session("cosql mem0 · car_1", benchmark="cosql"):
            pass   # no emit_agent_exchange call inside the scope

        coverage = check_coverage(store, ["mem0"], label_prefix="cosql ")
        assert coverage["mem0"].n_sessions == 1
        assert coverage["mem0"].n_sessions_with_spans == 0
        assert not coverage["mem0"].fully_covered
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_print_coverage_report_returns_overall_status(tmp_path, capsys):
    os.environ["SYRINGE_OBSERVE"] = "1"
    set_tracer(None)
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        with observed_baseline_session("cosql mem0 · car_1", benchmark="cosql"):
            emit_agent_exchange("cosql", "p", "o")

        coverage = check_coverage(store, ["mem0", "zep"], label_prefix="cosql ")
        all_ok = print_coverage_report(coverage)
        assert all_ok is False   # zep never ran
        out = capsys.readouterr().out
        assert "mem0" in out and "zep" in out and "MISSING" in out
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)


def test_multiple_sessions_per_condition_all_counted(tmp_path):
    """Realistic shape: one condition runs across several dialogues/tasks,
    each getting its own session (observed_baseline_session's per-unit
    granularity) -- coverage must count all of them, not just the first."""
    os.environ["SYRINGE_OBSERVE"] = "1"
    set_tracer(None)
    try:
        store = SQLiteObservabilityStore(str(tmp_path / "obs.db"))
        set_store(store)
        for db_id in ("car_1", "concert_singer", "cre_Doc_Template_Mgt"):
            with observed_baseline_session(f"cosql mem0 · {db_id}", benchmark="cosql"):
                emit_agent_exchange("cosql", "p", "o")

        coverage = check_coverage(store, ["mem0"], label_prefix="cosql ")
        assert coverage["mem0"].n_sessions == 3
        assert coverage["mem0"].n_sessions_with_spans == 3
        assert coverage["mem0"].fully_covered
    finally:
        os.environ.pop("SYRINGE_OBSERVE", None)
        set_store(None)
        set_tracer(None)
