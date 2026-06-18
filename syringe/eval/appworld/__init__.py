"""AppWorld integration: Syringe-in-the-loop ReAct agent + TGC scoring.

AppWorld (Trivedi et al., 2024, Apache-2.0) is the primary external benchmark
for Syringe: long interactive coding sessions (avg ~42 API calls/task) where
later code reuses results (tokens, IDs, records) produced by earlier calls --
exactly the cross-step artifact-reuse pattern Syringe targets.

This subpackage adapts AppWorld's official ``react_code_agent`` baseline and
swaps only the context-management layer (full history vs. Syringe).

Requires the optional ``appworld`` package and a one-time data download:
    pip install appworld && appworld install && appworld download data
"""
from .protocol import AppWorldProtocol
from .agent import (ReactCodeAgent, ContextManager, FullHistoryContext,
                    SyringeContext, ReSumContext, RecentHistoryContext,
                    LangMemContext, LlamaIndexContext, Mem0Context)
from .runner import run_task, run_tasks, AppWorldRunResult

__all__ = [
    "AppWorldProtocol",
    "ReactCodeAgent",
    "ContextManager",
    "FullHistoryContext",
    "SyringeContext",
    "ReSumContext",
    "RecentHistoryContext",
    "LangMemContext",
    "LlamaIndexContext",
    "Mem0Context",
    "run_task",
    "run_tasks",
    "AppWorldRunResult",
]
