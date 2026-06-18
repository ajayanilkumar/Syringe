"""ReAct code agent for AppWorld, with a pluggable context-management layer.

The agent mirrors AppWorld's official ``react_code_agent`` contract: a multi-step
Python REPL where the model emits a fenced ```python Code block, the environment
executes it, and the Output is fed back. The ONLY thing we vary between
conditions is how prior steps are represented in the prompt:

- ``FullHistoryContext``: concatenate every (code, output) pair (the baseline).
- ``SyringeContext``:     Syringe assembles a budget-bounded Dose; raw outputs
                          live in the artifact tier and are drawn in on demand.

This isolates the memory variable so any TGC difference is attributable to
context management, not agent design.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from ...core.config import SyringeConfig
from ...core.graph import Syringe
from ...core.types import ToolCallRecord
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from .protocol import AppWorldProtocol

_CODE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


class AgentAction(BaseModel):
    """Structured agent step. Using Gemini response_schema for this removes the
    brittle regex parsing of free-text code blocks (which silently dropped valid
    code and caused 'no code at step N' failures)."""

    plan: str = Field(default="", description="One line: the next concrete step.")
    code: str = Field(..., description="The Python code to execute this step. "
                      "Just the code — no markdown fences, no prose.")

SYSTEM_INSTRUCTIONS = """You complete a day-to-day task by writing Python that \
calls app APIs in a REPL. Each step you return one short plan + the Python code; \
the environment runs it and returns the Output, which you use for the next step. \
You only see what you print().

Discover APIs (don't guess names/params):
  apis.api_docs.show_app_descriptions()
  apis.api_docs.show_api_descriptions(app_name='spotify')
  apis.api_docs.show_api_doc(app_name='spotify', api_name='login')
Credentials: apis.supervisor.show_profile() and show_account_passwords(); then \
log in before using an app.

Tips: list APIs are often PAGINATED — page through all items before computing an \
answer. Use exact field names from the api_doc. Print and read intermediate \
results; on an error, read it and adjust.

FINISH: you MUST call apis.supervisor.complete_task(...) to finish. If the task \
asks a question, submit the answer with the right type/format: \
apis.supervisor.complete_task(answer=<answer>) — printing it is NOT enough \
(unsubmitted scores zero)."""


def extract_code(text: str) -> Optional[str]:
    m = _CODE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    # Fallback: if the whole response looks like code, use it.
    if text and ("apis." in text or "print(" in text):
        return text.strip()
    return None


def _clean_code(code: str) -> str:
    """Strip stray markdown fences the model may include even in structured mode."""
    code = (code or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
    return code.strip()


def next_code(llm: LLMInterface, prompt: str, max_tokens: int = 1024) -> Optional[str]:
    """Get the next code block, preferring Pydantic structured output (no brittle
    regex parsing) and falling back to text+regex if the LLM lacks structured
    output or returns something off."""
    try:
        action = llm.generate_structured(prompt, AgentAction, max_tokens=max_tokens)
        code = _clean_code(getattr(action, "code", "") or "")
        if code:
            return code
    except Exception:
        pass
    # Fallback: free-text + fenced-block extraction.
    return extract_code(llm.generate(prompt, max_tokens=max_tokens))


# --------------------------------------------------------------------------- #
# Context managers
# --------------------------------------------------------------------------- #

class ContextManager:
    """Represents prior REPL steps as prompt context."""

    name = "base"

    def reset(self, task_prompt: str) -> None:
        raise NotImplementedError

    def context(self) -> str:
        raise NotImplementedError

    def record(self, code: str, output: str) -> None:
        raise NotImplementedError


class FullHistoryContext(ContextManager):
    name = "full_history"

    def __init__(self, max_chars: int = 60000):
        self.max_chars = max_chars

    def reset(self, task_prompt: str):
        self._steps: List[Tuple[str, str]] = []

    def context(self) -> str:
        parts = []
        for code, out in self._steps:
            parts.append(f"Code:\n```python\n{code}\n```\nOutput:\n```\n{out}\n```")
        text = "\n\n".join(parts)
        # Truncate from the front if it overflows (keeps most recent steps).
        if len(text) > self.max_chars:
            text = "...\n" + text[-self.max_chars:]
        return text

    def record(self, code: str, output: str):
        self._steps.append((code, output))


class SyringeContext(ContextManager):
    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None,
                 retrieval_llm: Optional[LLMInterface] = None,
                 summary_llm: Optional[LLMInterface] = None,
                 reasoning_llm: Optional[LLMInterface] = None):
        self._embedding_model = embedding_model
        # Summaries on so the cluster router routes on real (light) summaries.
        self._config = config or SyringeConfig(context_budget=6000,
                                               generate_summaries=True)
        self._llm = llm
        self._summary_llm = summary_llm or retrieval_llm or llm
        self._reasoning_llm = reasoning_llm or retrieval_llm or llm

    def reset(self, task_prompt: str):
        self.sg = Syringe(protocol=AppWorldProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config, llm=self._llm,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm)
        self._task_prompt = task_prompt
        # Verbatim recent-step window (code, output) pairs. Recall-first lesson
        # from tau-bench: a REPL agent's RECENT outputs (tokens, ids, records it
        # just produced) are working data it must see whole -- never compress
        # them away. Older steps go to the Syringe Dose.
        self._recent_steps: list = []
        # how many recent (code,output) cycles to keep verbatim
        self._recent_keep = getattr(self._config, "appworld_recent_keep", 4)

    def context(self) -> str:
        # Older steps: Syringe-assembled, budget-bounded memory (drawn against the
        # most recent code, i.e. "what I'm working on now").
        last_code = self._recent_steps[-1][0] if self._recent_steps else self._task_prompt
        dose = self.sg.draw(last_code)
        older = dose.to_string()

        parts = []
        if older.strip():
            parts.append("# Earlier steps (compressed memory)\n" + older)
        # Recent steps kept verbatim (whole outputs).
        recent = self._recent_steps[-self._recent_keep:]
        if recent:
            block = "\n\n".join(
                f"Code:\n```python\n{c}\n```\nOutput:\n```\n{o[:4000]}\n```"
                for c, o in recent)
            parts.append("# Recent steps\n" + block)
        return "\n\n".join(parts)

    def record(self, code: str, output: str):
        self._recent_steps.append((code, output))
        # Each REPL step is a turn: the "user query" is the code intent, the
        # tool output is the execution result (stored as an artifact for recall).
        self.sg.inject(
            user_query=code,
            tool_calls=[ToolCallRecord("repl", {"code": code}, "")],
            agent_response="",
            tool_outputs=[output],
        )


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

@dataclass
class StepTrace:
    step: int
    code: str
    output: str
    prompt_tokens: int


@dataclass
class AgentTrace:
    steps: List[StepTrace] = field(default_factory=list)
    completed: bool = False
    error: Optional[str] = None


class ReactCodeAgent:
    """Drives the ReAct loop against an AppWorld task world."""

    def __init__(self, llm: LLMInterface, context_manager: ContextManager,
                 max_steps: int = 25):
        self.llm = llm
        self.ctx = context_manager
        self.max_steps = max_steps

    def run(self, world, task_prompt: str) -> AgentTrace:
        """``world`` is an appworld.AppWorld instance. Returns the trace."""
        self.ctx.reset(task_prompt)
        trace = AgentTrace()
        no_code_streak = 0

        for step in range(self.max_steps):
            prior = self.ctx.context()
            prompt = (
                f"{SYSTEM_INSTRUCTIONS}\n\n"
                f"TASK:\n{task_prompt}\n\n"
                + (f"PRIOR STEPS / CONTEXT:\n{prior}\n\n" if prior.strip() else "")
                + "Decide the next step and return its Python code."
            )
            prompt_tokens = count_tokens(prompt)
            # Structured output -> a validated {plan, code}; no regex parse failure.
            code = next_code(self.llm, prompt, max_tokens=1024)

            if not code:
                no_code_streak += 1
                trace.steps.append(StepTrace(step, "", "[no code emitted]", prompt_tokens))
                if no_code_streak >= 3:
                    trace.error = f"no code at step {step}"
                    break
                continue
            no_code_streak = 0
            trace.error = None  # a later good step clears a transient miss

            try:
                output = world.execute(code)
            except Exception as e:  # sandbox execution error -> feed back
                output = f"ExecutionError: {e}"

            output = output if isinstance(output, str) else str(output)
            self.ctx.record(code, output)
            trace.steps.append(StepTrace(step, code, output[:4000], prompt_tokens))

            if world.task_completed():
                trace.completed = True
                break

        return trace
