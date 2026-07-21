"""Post-run verification: did the observability DB actually get populated for
every condition a notebook just ran? A silent gap here (a condition that
never got a session, or got a session with zero agent_exchange spans) means
that condition's run is invisible in the observability UI even though it
scored fine — usually a tracer-scoping bug, not a scoring bug, so it needs
its own check rather than hiding behind the accuracy numbers looking sane.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .store import SQLiteObservabilityStore


@dataclass
class ConditionCoverage:
    condition: str
    n_sessions: int = 0
    n_sessions_with_spans: int = 0
    session_ids: List[str] = field(default_factory=list)

    @property
    def fully_covered(self) -> bool:
        return self.n_sessions > 0 and self.n_sessions_with_spans == self.n_sessions


def check_coverage(store: SQLiteObservabilityStore, conditions: List[str],
                   label_prefix: str = "", span_name: str = "agent_exchange"
                   ) -> Dict[str, ConditionCoverage]:
    """For each condition, find its sessions (by label containing
    ``f"{label_prefix} {condition}"`` or ``f"{label_prefix}{condition}"`` —
    matches the "<benchmark> <condition> · <unit>" label convention used by
    ``observed_baseline_session``/``start_baseline_session`` call sites) and
    count how many have at least one ``span_name`` span recorded.

    Returns one ``ConditionCoverage`` per condition, in the order given, so a
    notebook can print a stable table and flag any row with
    ``fully_covered=False``."""
    all_sessions = store.list_sessions()
    out: Dict[str, ConditionCoverage] = {}
    for cond in conditions:
        cov = ConditionCoverage(condition=cond)
        needle = f"{label_prefix}{cond}" if label_prefix else cond
        cov.session_ids = [s["session_id"] for s in all_sessions
                          if needle in (s.get("label") or "")]
        cov.n_sessions = len(cov.session_ids)
        for sid in cov.session_ids:
            spans = store.get_spans(sid)
            if any(sp.get("name") == span_name for sp in spans):
                cov.n_sessions_with_spans += 1
        out[cond] = cov
    return out


def print_coverage_report(coverage: Dict[str, ConditionCoverage]) -> bool:
    """Print a per-condition table; returns True iff every condition is
    fully covered (use as a notebook assertion / red flag)."""
    header = f"{'condition':>16} | {'sessions':>8} | {'with spans':>10} | status"
    print(header)
    print("-" * len(header))
    all_ok = True
    for cond, cov in coverage.items():
        ok = cov.fully_covered
        all_ok = all_ok and ok
        status = "OK" if ok else ("MISSING (0 sessions)" if cov.n_sessions == 0
                                  else "PARTIAL (some sessions have no spans)")
        print(f"{cond:>16} | {cov.n_sessions:>8} | {cov.n_sessions_with_spans:>10} | {status}")
    return all_ok
