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
  apis.api_docs.show_api_descriptions(app_name='<app>')
  apis.api_docs.show_api_doc(app_name='<app>', api_name='<api>')
Credentials: apis.supervisor.show_profile() and show_account_passwords(); then \
log in before using an app.

Tips: list APIs are often PAGINATED — page through all items before computing an \
answer. Use exact field names from the api_doc. Print and read intermediate \
results; on an error, read it and adjust.

FINISH: you MUST call apis.supervisor.complete_task(...) to finish. If the task \
asks a question, submit the answer with the right type/format: \
apis.supervisor.complete_task(answer=<answer>) — printing it is NOT enough \
(unsubmitted scores zero).

EXAMPLES (DIFFERENT tasks — not your task):

--- Example 1: Cross-app query (Contacts + Venmo) ---
TASK: "How much in total did I send to my roommate on Venmo last month?"
Step plan: "discover venmo APIs"
  code: print(apis.api_docs.show_api_descriptions(app_name='venmo'))
Step plan: "check the login + transactions API docs"
  code: print(apis.api_docs.show_api_doc(app_name='venmo', api_name='login')); print(apis.api_docs.show_api_doc(app_name='venmo', api_name='show_transactions'))
Step plan: "get my credentials and log in"
  code: creds = apis.supervisor.show_account_passwords(); pw = next(c['password'] for c in creds if c['account_name']=='venmo'); prof = apis.supervisor.show_profile(); token = apis.venmo.login(username=prof['email'], password=pw); print(token)
Step plan: "find the roommate's user id"
  code: print(apis.phone.search_contacts(query='roommate'))
Step plan: "page through last month's transactions to that user and sum amounts"
  code: total = 0.0; page = 1
        while True:
            res = apis.venmo.show_transactions(access_token=token, page_index=page, page_limit=20)
            if not res: break
            for tx in res:
                if tx['receiver_id'] == roommate_id and tx['date'].startswith('2023-05'):
                    total += tx['amount']
            page += 1
        print('total:', total)
Step plan: "submit the answer"
  code: apis.supervisor.complete_task(answer=total)

--- Example 2: Shopping + order history (Amazon) ---
TASK: "What is the total I spent on orders placed in March this year on Amazon?"
Step plan: "discover amazon APIs"
  code: print(apis.api_docs.show_api_descriptions(app_name='amazon'))
Step plan: "check order history API doc"
  code: print(apis.api_docs.show_api_doc(app_name='amazon', api_name='get_orders'))
Step plan: "log in to amazon"
  code: creds = apis.supervisor.show_account_passwords(); prof = apis.supervisor.show_profile()
        pw = next(c['password'] for c in creds if c['account_name']=='amazon')
        token = apis.amazon.login(username=prof['email'], password=pw); print(token)
Step plan: "page through orders and sum March totals"
  code: total = 0.0; page = 1
        while True:
            orders = apis.amazon.get_orders(access_token=token, page_index=page, page_limit=20)
            if not orders: break
            for o in orders:
                if o['order_date'].startswith('2023-03'):
                    total += o['total_price']
            page += 1
        print('march total:', total)
Step plan: "submit answer"
  code: apis.supervisor.complete_task(answer=round(total, 2))

--- Example 3: Calendar + multi-step lookup ---
TASK: "Add a 1-hour dentist appointment on the first free weekday morning next week to my Google Calendar."
Step plan: "discover calendar APIs"
  code: print(apis.api_docs.show_api_descriptions(app_name='google_calendar'))
Step plan: "check create_event and list_events docs"
  code: print(apis.api_docs.show_api_doc(app_name='google_calendar', api_name='list_events'))
        print(apis.api_docs.show_api_doc(app_name='google_calendar', api_name='create_event'))
Step plan: "log in and get next week's events"
  code: creds = apis.supervisor.show_account_passwords(); prof = apis.supervisor.show_profile()
        pw = next(c['password'] for c in creds if c['account_name']=='google_calendar')
        token = apis.google_calendar.login(username=prof['email'], password=pw)
        events = apis.google_calendar.list_events(access_token=token, start_date='2023-05-08', end_date='2023-05-12')
        print(events)
Step plan: "find first free 9-10am slot and create event"
  code: busy_days = {e['date'] for e in events if e['start_time'] < '10:00' and e['end_time'] > '09:00'}
        for day in ['2023-05-08','2023-05-09','2023-05-10','2023-05-11','2023-05-12']:
            if day not in busy_days:
                free_day = day; break
        result = apis.google_calendar.create_event(access_token=token, title='Dentist appointment',
                     date=free_day, start_time='09:00', end_time='10:00')
        print(result)
Step plan: "submit confirmation"
  code: apis.supervisor.complete_task(answer=f"Dentist appointment added on {free_day} at 9am")

(End of examples.)"""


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


def _format_step(code: str, output: str, out_cap: int = 4000) -> str:
    return f"Code:\n```python\n{code}\n```\nOutput:\n```\n{output[:out_cap]}\n```"


class RecentHistoryContext(ContextManager):
    """Recent History baseline (Wu et al., 2026): keep the most recent REPL steps
    that fit ``budget_tokens``; drop older ones with no summary. Isolates "drop
    old" from "summarize old" (ReSum) for a clean comparison."""

    name = "recent_history"

    def __init__(self, budget_tokens: int = 6000):
        self._budget = budget_tokens

    def reset(self, task_prompt: str):
        self._task_prompt = task_prompt
        self._steps: List[Tuple[str, str]] = []

    def context(self) -> str:
        kept, total = [], 0
        for code, out in reversed(self._steps):
            block = _format_step(code, out)
            t = count_tokens(block)
            if total + t > self._budget and kept:
                break
            kept.append((code, out)); total += t
        kept.reverse()
        return "\n\n".join(_format_step(c, o) for c, o in kept)

    def record(self, code: str, output: str):
        self._steps.append((code, output))


class LangMemContext(ContextManager):
    """LangMem baseline for AppWorld, run as its own pass.

    AppWorld's history is (code, output) REPL steps; LangMem is message-native, so
    we map each step to a (user, assistant) pair — user = the code that ran,
    assistant = its output — and let the REAL ``langmem.summarize_messages``
    compress the stream into ``[running_summary] + recent_verbatim``, flattened to
    a string. A separate run compared to Syringe on the same metrics."""

    name = "langmem"

    def __init__(self, model_name: str = "gemini-3.1-flash-lite",
                 max_tokens: int = 6000):
        self._model_name = model_name
        self._max_tokens = max_tokens

    def reset(self, task_prompt: str):
        from ..memory_baselines import LangMemSummarizer
        self._task_prompt = task_prompt
        self._summarizer = LangMemSummarizer(model_name=self._model_name,
                                             max_tokens=self._max_tokens)
        self._steps: List[Tuple[str, str]] = []

    def _messages(self):
        msgs = []
        for code, out in self._steps:
            msgs.append({"role": "user", "content": f"Code:\n{code}"})
            msgs.append({"role": "assistant", "content": f"Output:\n{out[:4000]}"})
        return msgs

    def context(self) -> str:
        if not self._steps:
            return ""
        return self._summarizer.summarize_to_text(self._messages())

    def record(self, code: str, output: str):
        self._steps.append((code, output))


class LlamaIndexContext(ContextManager):
    """LlamaIndex ``Memory`` baseline for AppWorld — the closest external system to
    Syringe. Each REPL step maps to (user=code, assistant=output) and is fed to the
    real LlamaIndex Memory (FIFO buffer + fact-extraction or embedded-Chroma vector
    block); ``context()`` returns its assembled output. A separate run compared to
    Syringe on the same metrics."""

    name = "llamaindex"

    def __init__(self, llm_model: str = "gemini-2.5-flash", token_limit: int = 6000,
                 block_mode: str = "facts"):
        self._llm_model = llm_model
        self._token_limit = token_limit
        self._block_mode = block_mode
        self.name = f"llamaindex_{block_mode}"

    def reset(self, task_prompt: str):
        from ..memory_baselines import LlamaIndexMemory
        self._task_prompt = task_prompt
        self._mem = LlamaIndexMemory(llm_model=self._llm_model,
                                     token_limit=self._token_limit,
                                     block_mode=self._block_mode)

    def context(self) -> str:
        return self._mem.context()

    def record(self, code: str, output: str):
        self._mem.add_turns([{"role": "user", "content": f"Code:\n{code}"},
                            {"role": "assistant", "content": f"Output:\n{output[:4000]}"}])


class Mem0Context(ContextManager):
    """Mem0 baseline for AppWorld — the *structured store + retrieve* philosophy.
    Each REPL step maps to (user=code, assistant=output) and is fed to the real
    Mem0, which LLM-fact-extracts it (storing paraphrased facts, NOT raw outputs/
    ids — the gap Syringe fills) into in-memory Qdrant (fully local Gemini).
    ``context()`` retrieves the facts, query-ranked against the task when
    ``query_mode``."""

    name = "mem0"

    def __init__(self, llm_model: str = "gemini-2.5-flash", top_k: int = 20,
                 query_mode: bool = True):
        self._llm_model = llm_model
        self._top_k = top_k
        self._query_mode = query_mode

    def reset(self, task_prompt: str):
        from ..memory_baselines import Mem0Memory
        self._task_prompt = task_prompt
        self._mem = Mem0Memory(llm_model=self._llm_model, top_k=self._top_k,
                               query_mode=self._query_mode)

    def context(self) -> str:
        return self._mem.context(query=self._task_prompt)

    def record(self, code: str, output: str):
        self._mem.add_turns([{"role": "user", "content": f"Code:\n{code}"},
                            {"role": "assistant", "content": f"Output:\n{output[:4000]}"}])


class ReSumContext(ContextManager):
    """ReSum baseline (Wu et al., 2026) for AppWorld: append REPL steps until the
    rendered history exceeds ``summary_trigger_tokens``, then summarize the FULL
    step history (essential evidence: what was loaded/computed, ids, values,
    intermediate results) and hard-reset, carrying only the summary forward. No
    verbatim-recent window (that is Recent History). The task prompt plays the
    role of ReSum's question ``q``."""

    name = "resum"

    def __init__(self, llm: LLMInterface, summary_trigger_tokens: int = 6000,
                 max_summary_tokens: int = 768):
        self._llm = llm
        self._trigger = summary_trigger_tokens
        self._max_summary_tokens = max_summary_tokens

    def reset(self, task_prompt: str):
        from ..memory_baselines import ReSumSummarizer
        self._task_prompt = task_prompt
        self._summarizer = ReSumSummarizer(self._llm, self._max_summary_tokens)
        self._summary = ""
        self._steps: List[Tuple[str, str]] = []

    def context(self) -> str:
        block = "\n\n".join(_format_step(c, o) for c, o in self._steps)
        if self._summary:
            block = (f"<summary>{self._summary}</summary>\n\n{block}"
                     if block else self._summary)
        if count_tokens(block) >= self._trigger:
            self._summary = self._summarizer.summarize(self._task_prompt, block)
            self._steps = []
            block = self._summary
        return block

    def record(self, code: str, output: str):
        self._steps.append((code, output))


class SyringeContext(ContextManager):
    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None,
                 retrieval_llm: Optional[LLMInterface] = None,
                 summary_llm: Optional[LLMInterface] = None,
                 reasoning_llm: Optional[LLMInterface] = None,
                 observe_label: Optional[str] = None):
        self._embedding_model = embedding_model
        # Summaries on so the cluster router routes on real (light) summaries.
        self._config = config or SyringeConfig(context_budget=6000,
                                               generate_summaries=True)
        self._llm = llm
        self._summary_llm = summary_llm or retrieval_llm or llm
        self._reasoning_llm = reasoning_llm or retrieval_llm or llm
        self._observe_label = observe_label

    def reset(self, task_prompt: str):
        self.sg = Syringe(protocol=AppWorldProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config, llm=self._llm,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=self._observe_label)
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
        # Each REPL step is one exchange: assistant runs code -> tool returns output
        # (the artifact, tier-3, schema-activated). AppWorld has no per-step user
        # message — the task instruction is the standing context — so the exchange
        # is assistant+tool only (the schema handles a user-less exchange fine).
        from ...core.messages import Message
        self.sg.inject_messages([
            Message("assistant", "", tool_calls=[{"name": "repl",
                                                  "arguments": {"code": code}}]),
            Message("tool", str(output)[:500], name="repl",
                    metadata={"raw_output": output}),
        ])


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
            import time as _time
            _t0 = _time.time()
            # Structured output -> a validated {plan, code}; no regex parse failure.
            code = next_code(self.llm, prompt, max_tokens=1024)
            from ...observability import emit_agent_exchange
            emit_agent_exchange("appworld", prompt, code or "[no code emitted]",
                                started_at=_t0, step=step,
                                prompt_tokens=prompt_tokens)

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
