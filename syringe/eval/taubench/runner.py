"""Run the tau-bench tool-calling agent and score pass@1 (task success)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from statistics import mean
from typing import Callable, List, Optional

from .agent import TauContextManager, TauToolCallingAgent


def _quiet_litellm():
    """Silence litellm's per-call deprecation/info spam (e.g. Gemini 3+ sampling
    param warnings) so eval logs stay readable."""
    try:
        import litellm
        litellm.suppress_debug_info = True
    except Exception:
        pass
    logging.getLogger("LiteLLM").setLevel(logging.ERROR)


_quiet_litellm()


@dataclass
class TauRunResult:
    condition: str
    env_name: str
    task_indices: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    steps: List[int] = field(default_factory=list)
    avg_prompt_tokens: List[float] = field(default_factory=list)
    errors: List[Optional[str]] = field(default_factory=list)

    @property
    def pass_at_1(self) -> float:
        # tau-bench reward is in [0,1]; success is reward > 0 (often exactly 1).
        return mean(1.0 if r > 0 else 0.0 for r in self.rewards) if self.rewards else float("nan")

    @property
    def avg_reward(self) -> float:
        return mean(self.rewards) if self.rewards else float("nan")

    @property
    def avg_steps(self) -> float:
        return mean(self.steps) if self.steps else float("nan")

    @property
    def mean_prompt_tokens(self) -> float:
        vals = [t for t in self.avg_prompt_tokens if t == t]
        return mean(vals) if vals else float("nan")

    def __str__(self) -> str:
        return (f"{self.condition:>14} | pass@1 {self.pass_at_1:.3f} | "
                f"reward {self.avg_reward:.3f} | steps {self.avg_steps:4.1f} | "
                f"prompt_toks {self.mean_prompt_tokens:7.0f}")


def run_tau_task(env, agent: TauToolCallingAgent, task_index: int):
    trace = agent.solve(env, task_index)
    return trace


def run_one(env_name: str, task_index: int, agent_model: str, agent_provider: str,
            context_manager_factory: Callable[[], TauContextManager],
            user_model: str = "gemini-2.5-flash", user_provider: str = "gemini",
            task_split: str = "test", max_steps: int = 30, temperature: float = 0.0):
    """Run a single (condition, task) and return its trace. Fresh env per call."""
    from tau_bench.envs import get_env

    env = get_env(env_name, user_strategy="llm", user_model=user_model,
                  user_provider=user_provider, task_split=task_split,
                  task_index=task_index)
    cm = context_manager_factory()
    agent = TauToolCallingAgent(agent_model, agent_provider, env.tools_info, cm,
                                temperature=temperature, max_steps=max_steps)
    return run_tau_task(env, agent, task_index)


def run_tau_checkpointed(checkpoint, conditions: dict, env_name: str,
                         task_indices: List[int], agent_model: str,
                         agent_provider: str = "gemini",
                         user_model: str = "gemini-2.5-flash",
                         user_provider: str = "gemini", task_split: str = "test",
                         max_steps: int = 30, temperature: float = 0.0,
                         progress: bool = True):
    """Resumable run over (condition x task). Appends a checkpoint record after
    every task; skips any (condition, task) already recorded.

    ``conditions`` maps condition-name -> a zero-arg context-manager factory.
    Returns the checkpoint (use ``.summary()`` for aggregates).
    """
    from ..checkpoint import CheckpointRecord

    total = len(conditions) * len(task_indices)
    done_count = 0
    for cond_name, factory in conditions.items():
        for ti in task_indices:
            if checkpoint.is_done(cond_name, ti):
                done_count += 1
                continue
            from contextlib import nullcontext
            from ...observability import span, use_tracer
            # Stale-tracer guard: baseline spans must not attach to a previous
            # syringe condition's session (same pattern as cosql/appworld).
            _scope = (nullcontext() if cond_name.startswith("syringe")
                      else use_tracer(None))
            with _scope, span("eval.taubench.task", condition=cond_name,
                              task_id=ti) as _sp:
                try:
                    trace = run_one(env_name, ti, agent_model, agent_provider, factory,
                                    user_model=user_model, user_provider=user_provider,
                                    task_split=task_split, max_steps=max_steps,
                                    temperature=temperature)
                    rec = CheckpointRecord(
                        condition=cond_name, task_id=ti,
                        metrics={"reward": trace.reward, "steps": trace.steps,
                                 "avg_prompt_tokens": trace.avg_prompt_tokens},
                        error=trace.error,
                    )
                    if trace.error:
                        _sp.mark_degraded(RuntimeError(trace.error), task_id=ti)
                except Exception as e:  # never lose the run on one bad task
                    _sp.mark_degraded(e, task_id=ti)
                    rec = CheckpointRecord(condition=cond_name, task_id=ti,
                                           metrics={"reward": 0.0, "steps": 0},
                                           error=f"runner exception: {e}"[:200])
            checkpoint.append(rec)
            done_count += 1
            if progress:
                m = rec.metrics
                print(f"[{done_count}/{total}] {cond_name} task {ti}: "
                      f"reward={m.get('reward')} steps={m.get('steps')}"
                      + (f" ERR={rec.error[:50]}" if rec.error else ""))
    return checkpoint


def run_tau_tasks(env_name: str, task_indices: List[int],
                  agent_model: str, agent_provider: str,
                  context_manager_factory: Callable[[], TauContextManager],
                  user_model: str = "gemini-2.5-flash",
                  user_provider: str = "gemini",
                  task_split: str = "test", max_steps: int = 30,
                  temperature: float = 0.0, progress: bool = True) -> TauRunResult:
    """Run a set of tau-bench tasks under one condition.

    A fresh env per task keeps the user simulator + DB state isolated.
    """
    from tau_bench.envs import get_env

    cm = context_manager_factory()
    res = TauRunResult(condition=cm.name, env_name=env_name)

    for i, ti in enumerate(task_indices):
        env = get_env(env_name, user_strategy="llm", user_model=user_model,
                      user_provider=user_provider, task_split=task_split,
                      task_index=ti)
        cm = context_manager_factory()
        agent = TauToolCallingAgent(agent_model, agent_provider, env.tools_info,
                                    cm, temperature=temperature, max_steps=max_steps)
        trace = run_tau_task(env, agent, ti)
        res.task_indices.append(ti)
        res.rewards.append(trace.reward)
        res.steps.append(trace.steps)
        res.avg_prompt_tokens.append(trace.avg_prompt_tokens)
        res.errors.append(trace.error)
        if progress:
            print(f"  [{i+1}/{len(task_indices)}] task {ti}: reward={trace.reward} "
                  f"steps={trace.steps}" + (f" err={trace.error[:40]}" if trace.error else ""))
    return res
