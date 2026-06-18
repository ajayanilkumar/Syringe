"""tau-bench integration: Syringe-managed context in a tool-calling agent.

tau-bench (Yao et al., 2024, MIT) evaluates tool-agent-user interaction in the
retail and airline domains. A user simulator (an LLM) plays the customer; the
agent calls domain APIs to satisfy the request under a policy ``wiki``. Reward
is task success (-> pass@1).

This is Syringe's SECONDARY external benchmark: it stresses in-session
dialogue/policy state and a long, growing message history rather than structured
data artifacts, so it exercises reference detection + budget allocation more than
the artifact tier.

We adapt tau-bench's official ``ToolCallingAgent`` loop and swap only how prior
turns are represented to the agent: full message history (baseline) vs. a
Syringe-assembled, budget-bounded context.

Requires the optional ``tau_bench`` package (git+https://github.com/sierra-research/tau-bench).
Runs in the main venv (pydantic v2 compatible, unlike AppWorld).
"""
from .protocol import TauBenchProtocol
from .agent import (
    TauContextManager, FullHistoryTauContext, SyringeTauContext,
    LangMemTauContext, ReSumTauContext, RecentHistoryTauContext,
    LlamaIndexTauContext, Mem0TauContext)
from .runner import run_tau_task, run_tau_tasks, TauRunResult

__all__ = [
    "TauBenchProtocol",
    "TauContextManager",
    "FullHistoryTauContext",
    "SyringeTauContext",
    "LangMemTauContext",
    "ReSumTauContext",
    "RecentHistoryTauContext",
    "LlamaIndexTauContext",
    "Mem0TauContext",
    "run_tau_task",
    "run_tau_tasks",
    "TauRunResult",
]
