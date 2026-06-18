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

from ...core.config import SyringeConfig
from ...core.graph import Syringe
from ...core.types import ToolCallRecord
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from .protocol import AppWorldProtocol

_CODE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)

SYSTEM_INSTRUCTIONS = """You are a highly capable AI assistant that completes a \
user's day-to-day task by writing Python that calls real app APIs in a REPL. You \
work in a loop: you write ONE python code block, the environment runs it and \
shows the Output, and you use that Output to decide the next code block.

# How to work
- EVERY reply MUST be exactly one fenced ```python ... ``` block and nothing \
else (no prose outside the block). Put any planning as a `# comment` on the \
first line INSIDE the block, then the code.
- Keep each step small and verifiable — call one or two APIs, print the result, \
then react to it. ALWAYS print() the results you need; you only see what you print.

# Discovering and using APIs (do this — do not guess API names/params)
  print(apis.api_docs.show_app_descriptions())                 # list apps
  print(apis.api_docs.show_api_descriptions(app_name='spotify'))  # list an app's APIs
  print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))  # exact params
Authenticate before using an app that needs login. Get the supervisor's own info \
and credentials with:
  print(apis.supervisor.show_profile())
  print(apis.supervisor.show_account_passwords())
Then log in, e.g. token = apis.spotify.login(username=..., password=...).

# Practical tips (these cause most failures)
- Many list APIs are PAGINATED. Loop over pages (page_index / page_limit per the \
api_doc) until you have all items before computing an answer.
- Re-read the api_doc for the exact parameter names and the exact field names in \
the returned records; don't assume.
- Verify intermediate results by printing them; if an output is truncated in your \
context, re-print just the specific field/value you need rather than re-deriving it.
- Handle errors: if a call errors, print the error, read it, and adjust — don't \
repeat the same failing call.

# Finishing — the task is NOT complete until you submit
- End by calling apis.supervisor.complete_task(...).
- If the task asks a QUESTION, you MUST pass the answer with the correct TYPE and \
FORMAT the task asks for (a title string, a number, a list of ids, etc):
      apis.supervisor.complete_task(answer=<your_answer>)
  Printing the answer is NOT enough — an unsubmitted answer scores ZERO.
- For an action task (no question), call apis.supervisor.complete_task() once the \
action is done and verified.
- Do not stop, idle, or keep exploring after you have the answer — submit it.

# One worked step (illustrative)
TASK: "How many playlists do I have in Spotify?"
PLAN: discover spotify APIs.
```python
print(apis.api_docs.show_api_descriptions(app_name='spotify'))
```
(Output lists login, show_playlist_library, ...) -> next you'd check the login \
doc, log in, page through show_playlist_library to count, then:
```python
apis.supervisor.complete_task(answer=playlist_count)
```

Reply with EXACTLY ONE ```python ... ``` block and no text outside it."""


def extract_code(text: str) -> Optional[str]:
    m = _CODE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    # Fallback: if the whole response looks like code, use it.
    if text and ("apis." in text or "print(" in text):
        return text.strip()
    return None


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
                + "Write the next python code block."
            )
            prompt_tokens = count_tokens(prompt)
            response = self.llm.generate(prompt, max_tokens=1024)
            code = extract_code(response)

            if not code:
                # One forceful retry this step; record the wasted step so its
                # tokens are counted (no NaN), then continue or give up.
                no_code_streak += 1
                retry = (
                    f"{SYSTEM_INSTRUCTIONS}\n\nTASK:\n{task_prompt}\n\n"
                    + (f"PRIOR STEPS / CONTEXT:\n{prior}\n\n" if prior.strip() else "")
                    + "Your previous reply had NO ```python``` code block. You must "
                    "reply with EXACTLY ONE fenced ```python ... ``` block and no "
                    "other text. Write your next code now."
                )
                response = self.llm.generate(retry, max_tokens=1024)
                code = extract_code(response)
                if not code:
                    trace.steps.append(StepTrace(step, "", "[no code emitted]", prompt_tokens))
                    if no_code_streak >= 3:
                        trace.error = f"no code at step {step}: {response[:120]}"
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
