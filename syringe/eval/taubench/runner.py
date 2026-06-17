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
