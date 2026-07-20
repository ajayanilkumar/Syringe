"""Run the ReAct agent over AppWorld tasks and score Task Goal Completion.

Keeps the ``appworld`` import local so the rest of Syringe doesn't depend on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Callable, List, Optional

from .agent import AgentTrace, ReactCodeAgent, ContextManager


def scenario_goal_completion(task_ids: List[str], tgcs: List[float]) -> float:
    """SGC — AppWorld's scenario-level metric, reported alongside TGC.

    A scenario groups the task variants sharing an id prefix ("82e2fac_1/_2/_3"
    -> scenario "82e2fac"); it counts as completed only if EVERY evaluated task
    in it passed. The stricter of the two official metrics (robustness)."""
    by_scenario: dict = {}
    for tid, tgc in zip(task_ids, tgcs):
        sc = str(tid).rsplit("_", 1)[0]
        by_scenario.setdefault(sc, []).append(tgc)
    if not by_scenario:
        return float("nan")
    return mean(1.0 if all(t >= 1.0 for t in ts) else 0.0
                for ts in by_scenario.values())


@dataclass
class AppWorldRunResult:
    condition: str
    task_ids: List[str] = field(default_factory=list)
    tgc: List[float] = field(default_factory=list)          # per-task goal completion
    test_pass_rate: List[float] = field(default_factory=list)  # per-task unit-test pass fraction
    steps: List[int] = field(default_factory=list)
    avg_prompt_tokens: List[float] = field(default_factory=list)
    errors: List[Optional[str]] = field(default_factory=list)
    # Full per-task conversation (code/output per step) + the observability
    # session it maps to — persisted to a standalone transcript file so a
    # recorded baseline run is a portable, diffable reference artifact.
    transcripts: List[dict] = field(default_factory=list)
    session_ids: List[str] = field(default_factory=list)

    @property
    def task_goal_completion(self) -> float:
        return mean(self.tgc) if self.tgc else float("nan")

    @property
    def scenario_goal_completion(self) -> float:
        return scenario_goal_completion(self.task_ids, self.tgc)

    @property
    def avg_steps(self) -> float:
        return mean(self.steps) if self.steps else float("nan")

    @property
    def mean_prompt_tokens(self) -> float:
        flat = [t for t in self.avg_prompt_tokens if t == t]
        return mean(flat) if flat else float("nan")

    def __str__(self) -> str:
        return (f"{self.condition:>14} | TGC {self.task_goal_completion:.3f} | "
                f"SGC {self.scenario_goal_completion:.3f} | "
                f"steps {self.avg_steps:4.1f} | prompt_toks {self.mean_prompt_tokens:7.0f}")


def _task_prompt(world) -> str:
    t = world.task
    sup = getattr(t, "supervisor", None)
    who = ""
    if sup is not None:
        first = getattr(sup, "first_name", "")
        last = getattr(sup, "last_name", "")
        email = getattr(sup, "email", "")
        phone = getattr(sup, "phone_number", "")
        who = f"My name is {first} {last}. Email {email}, phone {phone}.\n"
    return f"{who}Task: {t.instruction}"


def _open_world(task_id, experiment_name, max_steps, server_url):
    """Open a task world. Prefer the remote REST server (keeps AppWorld's
    pydantic-v1 deps out of the main venv); fall back to a local in-process
    AppWorld if the package happens to be importable here."""
    if server_url:
        from .client import RemoteAppWorld
        return RemoteAppWorld(task_id, base_url=server_url,
                              experiment_name=experiment_name,
                              max_interactions=max_steps * 3)
    from appworld import AppWorld
    return AppWorld(task_id=task_id, experiment_name=experiment_name)


def run_task(task_id: str, llm, context_manager: ContextManager,
             experiment_name: str = "syringe", max_steps: int = 25,
             server_url: Optional[str] = "http://localhost:8123") -> tuple:
    """Run one task. Returns (tgc: float, trace: AgentTrace)."""
    with _open_world(task_id, experiment_name, max_steps, server_url) as world:
        agent = ReactCodeAgent(llm, context_manager, max_steps=max_steps)
        trace = agent.run(world, _task_prompt(world))
        # Goal completion via AppWorld's evaluator (DB-state unit tests). The
        # client Pydantic-validates the server payload; if scoring itself is
        # broken (not the agent), we SURFACE it as a trace error instead of
        # silently scoring 0 (which masks measurement bugs).
        try:
            ev = world.evaluate()
            tgc = 1.0 if ev.success else 0.0
            # per-task unit-test pass fraction (partial credit; feeds T1's
            # test-pass-rate column). raw carries passes/failures lists.
            raw = getattr(ev, "raw", None) or {}
            n_pass = len(raw.get("passes") or [])
            n_fail = len(raw.get("failures") or [])
            n_tests = raw.get("num_tests") or (n_pass + n_fail)
            test_rate = (n_pass / n_tests) if n_tests else float("nan")
        except Exception as e:
            tgc, test_rate = 0.0, float("nan")
            trace.error = (trace.error or "") + f" | scoring error: {e}"[:200]
    return tgc, trace, test_rate


def run_tasks(task_ids: List[str], llm,
              context_manager_factory: Callable[[], ContextManager],
              experiment_name: str = "syringe", max_steps: int = 25,
              server_url: Optional[str] = "http://localhost:8123",
              progress: bool = True) -> AppWorldRunResult:
    """Run a set of tasks under one condition. ``context_manager_factory`` makes
    a fresh ContextManager per task."""
    cm = context_manager_factory()
    res = AppWorldRunResult(condition=cm.name)
    from contextlib import nullcontext
    from ...observability import use_tracer
    # Baselines install no tracer; without this guard their spans (incl. the
    # agent_exchange I/O trace) would attach to a stale syringe session left
    # in the tracer contextvar by a previous condition in the same process.
    _is_syringe = cm.name.startswith("syringe")
    for i, tid in enumerate(task_ids):
        cm = context_manager_factory()
        with (nullcontext() if _is_syringe else use_tracer(None)):
            tgc, trace, test_rate = run_task(tid, llm, cm, experiment_name=experiment_name,
                                             max_steps=max_steps, server_url=server_url)
        res.task_ids.append(tid)
        res.tgc.append(tgc)
        res.test_pass_rate.append(test_rate)
        res.steps.append(len(trace.steps))
        toks = [s.prompt_tokens for s in trace.steps]
        res.avg_prompt_tokens.append(mean(toks) if toks else float("nan"))
        res.errors.append(trace.error)
        # Capture the recorded conversation + its observability session id (the
        # Syringe graph exposes session_id; full_history has no graph -> None).
        sid = getattr(getattr(cm, "sg", None), "session_id", None)
        if sid:
            res.session_ids.append(sid)
        res.transcripts.append({
            "task_id": tid,
            "tgc": tgc,
            "test_pass_rate": test_rate,
            "completed": trace.completed,
            "error": trace.error,
            "session_id": sid,
            "steps": [
                {"step": s.step, "code": s.code,
                 "output": (s.output or "")[:4000],
                 "prompt_tokens": s.prompt_tokens}
                for s in trace.steps
            ],
        })
        if progress:
            print(f"  [{i+1}/{len(task_ids)}] {tid}: TGC={tgc} "
                  f"steps={len(trace.steps)}" + (f" err={trace.error[:40]}" if trace.error else ""))
    return res


def run_appworld_checkpointed(checkpoint, conditions: dict, task_ids: List[str],
                              llm, experiment_name: str = "syringe",
                              max_steps: int = 25,
                              server_url: Optional[str] = "http://localhost:8123",
                              progress: bool = True):
    """Resumable run over (condition x task) for AppWorld. Appends a checkpoint
    record after every task; skips any (condition, task) already recorded.

    ``conditions`` maps condition-name -> a zero-arg context-manager factory.
    Requires the AppWorld environment server (see the two-venv setup). Returns
    the checkpoint (use ``.summary()`` for aggregates; "reward" == TGC).
    """
    from ..checkpoint import CheckpointRecord
    from statistics import mean as _mean

    total = len(conditions) * len(task_ids)
    done_count = 0
    for cond_name, factory in conditions.items():
        for tid in task_ids:
            if checkpoint.is_done(cond_name, tid):
                done_count += 1
                continue
            from contextlib import nullcontext
            from ...observability import span, use_tracer
            # Same stale-tracer guard as run_tasks: baseline spans must not
            # attach to a previous syringe condition's session.
            _scope = (nullcontext() if cond_name.startswith("syringe")
                      else use_tracer(None))
            with _scope, span("eval.appworld.task", condition=cond_name,
                              task_id=tid) as _sp:
                try:
                    cm = factory()
                    tgc, trace, test_rate = run_task(
                        tid, llm, cm,
                        experiment_name=f"{experiment_name}_{cond_name}",
                        max_steps=max_steps, server_url=server_url)
                    toks = [s.prompt_tokens for s in trace.steps]
                    # did the agent SUBMIT an answer via complete_task(answer=)?
                    submitted = any("complete_task" in s.code and "answer" in s.code
                                    for s in trace.steps)
                    rec = CheckpointRecord(
                        condition=cond_name, task_id=tid,
                        metrics={"reward": tgc, "tgc": tgc,
                                 "test_pass_rate": test_rate,
                                 "steps": len(trace.steps),
                                 "answer_submitted": submitted,
                                 "avg_prompt_tokens": _mean(toks) if toks else float("nan")},
                        error=trace.error,
                    )
                    if trace.error:
                        _sp.mark_degraded(RuntimeError(trace.error), task_id=tid)
                except Exception as e:  # never lose the run on one bad task
                    _sp.mark_degraded(e, task_id=tid)
                    rec = CheckpointRecord(condition=cond_name, task_id=tid,
                                           metrics={"reward": 0.0, "tgc": 0.0, "steps": 0},
                                           error=f"runner exception: {e}"[:200])
            checkpoint.append(rec)
            done_count += 1
            if progress:
                m = rec.metrics
                print(f"[{done_count}/{total}] {cond_name} {tid}: "
                      f"TGC={m.get('tgc')} steps={m.get('steps')}"
                      + (f" ERR={rec.error[:50]}" if rec.error else ""))
    return checkpoint
