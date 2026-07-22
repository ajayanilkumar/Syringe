"""Syringe agent for tau2-bench — hybrid recent-window + compressed memory.

Port of taubench/agent.py's ``SyringeTauContext`` onto tau2's agent API: a
``LLMAgent`` subclass whose message assembly keeps the recent conversation
verbatim/threaded (tool_call ids intact) and compresses everything older into
a Syringe Dose placed in the system prompt. The action LLM, tools, policy,
and the tau2 loop are untouched — the only variable is context management,
same isolation as the v1 harness.

HARNESS CONTRACT (see ENGINEERING.md → "Harness contract"):
  * Turn unit  = one user exchange (user msg + all intra-turn agent/tool
    steps). A new UserMessage arriving marks the PREVIOUS exchange complete.
  * Ingestion  = EAGER: the completed exchange is injected immediately, so
    memory is complete at all times (never gated on window overflow — the
    old lazy design made anything that never overflowed unretrievable).
  * Draw       = ONCE per user turn, when the turn starts. Intra-turn steps
    (tool results) REUSE the cached dose: memory only changes on ingest, so
    a re-draw between ingests is redundant by construction.
  * Dedup      = at read time: the verbatim window's exchanges are passed to
    ``draw(exclude_turn_ids=...)`` so the prompt never shows a turn twice.
  * Window     = frozen at turn start (walk-back within the token budget,
    snapped to a user boundary); intra-turn messages extend it forward, so
    the live thread always stays whole and threaded.

Dual-control note: tau2's user simulator also acts on the environment, so the
stream can carry user-side tool results; they flow through the same message
path and are ingested like any other message.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from tau2.agent.llm_agent import (
    AGENT_INSTRUCTION,
    LLMAgent,
    LLMAgentState,
)
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.utils.llm_utils import generate

from syringe import Syringe, SyringeConfig
from syringe.eval.taubench.protocol import TauBenchProtocol
from syringe.utils.tokens import count_tokens


def _to_openai_dict(m) -> Dict[str, Any]:
    """tau2 pydantic message -> OpenAI-shape dict.

    Carries the real tool_call id through on both sides (assistant's
    tool_calls[].id and the paired ToolMessage's tool_call_id) -- omitting
    these is fine for Syringe's own ingestion (it never re-serializes to a
    real chat-completions call), but LangMemLLMAgent feeds this dict shape
    into memory_baselines.LangMemSummarizer, whose _to_lc() falls back to
    fresh random uuids for any missing id. Two independently-random uuids on
    the assistant/tool sides can never match, so every tool-calling exchange
    was structurally broken before it ever reached langmem's summarization
    logic (OpenAI's "'tool_call_id' ... not found in 'tool_calls' of
    previous message" error) -- caught live testing B3's langmem condition,
    100% reproducible even on the very first, unsummarized exchange."""
    if isinstance(m, UserMessage):
        return {"role": "user", "content": m.content or ""}
    if isinstance(m, AssistantMessage):
        d: Dict[str, Any] = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in m.tool_calls
            ]
        return d
    if isinstance(m, ToolMessage):
        # tau2 ToolMessage has no tool-name field; leave name unset so
        # inject_messages' positional pairing fills it from the assistant's
        # tool_calls (name = tm.name or raw_calls[i].name).
        return {"role": "tool", "content": str(m.content or ""), "tool_call_id": m.id}
    return {"role": "user", "content": str(getattr(m, "content", "") or "")}


def _msg_tokens(m) -> int:
    parts = [str(getattr(m, "content", "") or "")]
    for tc in getattr(m, "tool_calls", None) or []:
        parts.append(f"{tc.name}({tc.arguments})")
    return count_tokens(" ".join(parts))


class SyringeLLMAgent(LLMAgent):
    """tau2 LLMAgent with Syringe-managed context (contract in module doc)."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 embedding_model=None, config: Optional[SyringeConfig] = None,
                 summary_llm=None, reasoning_llm=None,
                 recent_token_budget: Optional[int] = None,
                 observe_label: Optional[str] = None,
                 tool_body_char_cap: int = 6000):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._embedding_model = embedding_model
        self._config = config or SyringeConfig(context_budget=16000,
                                               generate_summaries=True)
        self._summary_llm = summary_llm
        self._reasoning_llm = reasoning_llm
        self._observe_label = observe_label
        self._recent_token_budget = (
            recent_token_budget if recent_token_budget is not None
            else max(int(self._config.context_budget * 0.7), 4000))
        self._tool_body_char_cap = tool_body_char_cap
        self.sg: Optional[Syringe] = None
        self._reset_turn_state()

    def _reset_turn_state(self) -> None:
        self._ingested_upto = 0            # messages[:idx] are in memory
        # (start_msg_idx, end_msg_idx_exclusive, [syringe turn ids]) per ingest
        self._exchange_spans: List[Tuple[int, int, List[int]]] = []
        self._window_start = 0             # frozen at each user-turn start
        self._dose_text: str = ""          # cached; stale only after ingest

    # -- conversation lifecycle --

    def get_init_state(self, message_history=None) -> LLMAgentState:
        state = super().get_init_state(message_history)
        # Fresh graph per conversation (same contract as v1's reset()).
        self.sg = Syringe(protocol=TauBenchProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=self._observe_label)
        self._reset_turn_state()
        return state

    # -- message assembly (the only override that changes behavior) --

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        new_user_turn = isinstance(message, UserMessage)
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages

        if new_user_turn:
            # 1. The previous exchange just completed -> ingest it (eager).
            self._ingest_completed(history, upto=len(history) - 1)
            # 2. Freeze this turn's verbatim window boundary.
            self._window_start = self._recent_start(history)
            # 3. Draw ONCE for this turn, excluding turns the window shows.
            self._dose_text = self._draw_for_turn(message.content or "")
        # Intra-turn steps (tool results): reuse the cached dose — memory has
        # not changed since the turn's draw, so a re-draw is redundant.

        sys_content = self.system_prompt
        if self._dose_text.strip():
            sys_content = (f"{self.system_prompt}\n\n"
                           f"# Earlier conversation (compressed memory)\n"
                           f"{self._dose_text}")

        recent = [self._compress_tool_body(m)
                  for m in history[self._window_start:]]
        messages = [SystemMessage(role="system", content=sys_content)] + recent
        import time as _time
        _t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                        call_name="agent_response", **self.llm_args)
        from syringe.observability import emit_agent_exchange
        emit_agent_exchange(
            "tau2",
            "\n".join(f"[{m.role}] {m.content or ''}" for m in messages),
            (reply.content or "") + (
                " | tool_calls: " + "; ".join(
                    f"{tc.name}({tc.arguments})" for tc in reply.tool_calls)
                if getattr(reply, "tool_calls", None) else ""),
            started_at=_t0, n_messages=len(messages),
            new_user_turn=new_user_turn)
        return reply

    def _draw_for_turn(self, user_query: str) -> str:
        if self.sg is None or not self.sg.turns:
            return ""
        # Exclude every ingested exchange the frozen window still shows
        # verbatim (any span overlapping [window_start, end)).
        excluded: set = set()
        for start, end, turn_ids in self._exchange_spans:
            if end > self._window_start:
                excluded.update(turn_ids)
        dose = self.sg.draw(user_query, exclude_turn_ids=excluded or None)
        return dose.to_string()

    # -- recent window --

    def _recent_start(self, history: List[Any]) -> int:
        """Index where the verbatim recent window begins. Walk back from the
        end within the token budget; always keep from the last user message
        onward; snap forward to a user boundary so tool threading stays valid."""
        last_user = self._last_user_index(history)
        if last_user is None:
            return 0
        budget = self._recent_token_budget
        if budget <= 0:
            return last_user
        used, start = 0, len(history)
        for i in range(len(history) - 1, -1, -1):
            t = _msg_tokens(history[i])
            if i >= last_user or used + t <= budget:
                start = i
                used += t
            else:
                break
        # snap forward to a user message so the API sees a valid thread head
        while start < last_user and not isinstance(history[start], UserMessage):
            start += 1
        return start

    @staticmethod
    def _last_user_index(history: List[Any]) -> Optional[int]:
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], UserMessage):
                return i
        return None

    def _compress_tool_body(self, m):
        """Truncate pathologically large tool bodies (head kept — it holds the
        key ids/fields); other messages pass through untouched."""
        if not isinstance(m, ToolMessage):
            return m
        content = str(m.content or "")
        cap = self._tool_body_char_cap
        if len(content) <= cap:
            return m
        return m.model_copy(update={
            "content": content[:cap] + f"\n...[+{len(content) - cap} chars truncated]"})

    # -- ingestion (eager, per completed exchange) --

    def _ingest_completed(self, history: List[Any], upto: int) -> None:
        """Ingest messages[self._ingested_upto:upto] — the exchange(s) that
        completed when a new user message arrived. Records the span -> turn-id
        mapping used for window exclusion at draw time."""
        from syringe.core.messages import split_into_exchanges, coerce_message
        start = self._ingested_upto
        window = history[start:upto]
        if window and self.sg is not None:
            msgs = [coerce_message(_to_openai_dict(m)) for m in window]
            turn_ids: List[int] = []
            for exchange in split_into_exchanges(msgs):
                # A pure-assistant block (no user message, no tool step) is a
                # greeting, not memory — tau2 conversations OPEN with the
                # agent's "Hi! How can I help you today?", and ingesting it
                # created a junk turn that then dominated every dose (it was
                # the only turn outside the verbatim window's exclusion set).
                if not exchange or not any(
                        m.role in ("user", "tool") for m in exchange):
                    continue
                node = self.sg.inject_messages(exchange)
                turn_ids.append(node.turn_id)
            if turn_ids:
                self._exchange_spans.append((start, upto, turn_ids))
        self._ingested_upto = max(self._ingested_upto, upto)


def register_syringe_agent(embedding_model=None, config=None, summary_llm=None,
                           reasoning_llm=None, recent_token_budget=None,
                           observe_label=None, name: str = "syringe_agent"):
    """Register the Syringe agent factory with tau2's registry under ``name``.

    tau2 factories are called as factory(tools, domain_policy, **kwargs) where
    kwargs carry llm/llm_args from the run config; Syringe wiring is closed
    over from this call."""
    from tau2.registry import registry

    def factory(tools, domain_policy, **kwargs):
        return SyringeLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            embedding_model=embedding_model, config=config,
            summary_llm=summary_llm, reasoning_llm=reasoning_llm,
            recent_token_budget=recent_token_budget,
            observe_label=observe_label)

    registry.register_agent_factory(factory, name)
    return name


# --------------------------------------------------------------------------- #
# Baseline agents (B3 notebook — tau2 needs real context-management baselines
# beyond the built-in llm_agent (full-history); tau-bench v1 has
# RecentHistoryTauContext/ReSumTauContext/LangMemTauContext but those are
# built on a different interface (TauContextManager.messages()/record_*),
# not tau2's LLMAgent. These three port the SAME mechanisms onto tau2's
# actual API: get_init_state + _generate_next_message, same as
# SyringeLLMAgent above — the only variable across all conditions (including
# the built-in llm_agent) is how much/what of the history the agent sees.
# --------------------------------------------------------------------------- #

def _emit_and_return(reply, messages, t0, new_user_turn, benchmark_tag):
    from syringe.observability import emit_agent_exchange
    emit_agent_exchange(
        benchmark_tag,
        "\n".join(f"[{m.role}] {m.content or ''}" for m in messages),
        (reply.content or "") + (
            " | tool_calls: " + "; ".join(
                f"{tc.name}({tc.arguments})" for tc in reply.tool_calls)
            if getattr(reply, "tool_calls", None) else ""),
        started_at=t0, n_messages=len(messages), new_user_turn=new_user_turn)
    return reply


class SlidingWindowLLMAgent(LLMAgent):
    """Truncation baseline: keep only the last ``k`` USER exchanges (each
    exchange = one UserMessage plus every assistant/tool step that answered
    it), drop everything older -- a fixed EXCHANGE-COUNT window, distinct
    from RecentHistoryLLMAgent's TOKEN-BUDGET window. Mirrors
    ``cosql.agent.SlidingWindowCoSQLContext``'s k-turn semantics onto tau2's
    interface, so B1 and B3 report the same 8 baselines rather than B3
    silently missing one (B1: full_history, sliding_window_k3,
    recent_history, resum, langmem, llamaindex, mem0, amem)."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None, k: int = 3,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._k = k
        self._observe_label = observe_label or f"tau2 · sliding_window_k{k}"

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        return super().get_init_state(message_history)

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages
        start = self._window_start(history)
        recent = history[start:]
        messages = [SystemMessage(role="system", content=self.system_prompt)] + recent
        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_sliding_window")

    def _window_start(self, history: List[Any]) -> int:
        """Index of the k-th-from-last UserMessage -- everything before it
        is dropped. Fewer than k user exchanges so far -> keep everything."""
        user_idxs = [i for i, m in enumerate(history) if isinstance(m, UserMessage)]
        if len(user_idxs) <= self._k:
            return 0
        return user_idxs[-self._k]


class RecentHistoryLLMAgent(LLMAgent):
    """Truncation baseline: keep only the most recent ``recent_token_budget``
    tokens of history (snapped to a user-message boundary so tool-call
    threading stays valid), drop everything older. No summary, no memory —
    isolates "just forget the old stuff" from Syringe/ReSum/LangMem's
    compress-instead-of-drop mechanisms. Mirrors
    ``taubench.agent.RecentHistoryTauContext`` on tau2's interface."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 recent_token_budget: int = 4000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._recent_token_budget = recent_token_budget
        self._observe_label = observe_label or "tau2 · recent_history"

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        return super().get_init_state(message_history)

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages
        start = self._recent_start(history)
        recent = history[start:]
        messages = [SystemMessage(role="system", content=self.system_prompt)] + recent
        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_recent_history")

    def _recent_start(self, history: List[Any]) -> int:
        last_user = None
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], UserMessage):
                last_user = i
                break
        if last_user is None:
            return 0
        used, start = 0, len(history)
        for i in range(len(history) - 1, -1, -1):
            t = _msg_tokens(history[i])
            if i >= last_user or used + t <= self._recent_token_budget:
                start = i
                used += t
            else:
                break
        while start < last_user and not isinstance(history[start], UserMessage):
            start += 1
        return start


class ResumLLMAgent(LLMAgent):
    """ReSum baseline (Wu et al., 2026) on tau2: append-all until the history
    approaches the trigger budget, then summarize the FULL accumulated
    history fresh and hard-reset to (task, summary) — no verbatim-recent
    window (that's RecentHistoryLLMAgent's job, not ReSum's). Reuses
    ``memory_baselines.ReSumSummarizer`` so the summarization prompt is
    identical to every other benchmark's ReSum arm."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 summary_llm=None, summary_trigger_tokens: int = 3000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        from ..memory_baselines import ReSumSummarizer
        self._summarizer = ReSumSummarizer(summary_llm)
        self._trigger = summary_trigger_tokens
        self._task_content: Optional[str] = None
        self._summary: Optional[str] = None
        self._observe_label = observe_label or "tau2 · resum"

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        state = super().get_init_state(message_history)
        self._task_content = None
        self._summary = None
        return state

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages
        if isinstance(message, UserMessage) and self._task_content is None:
            self._task_content = message.content or ""

        total_tok = sum(_msg_tokens(m) for m in history)
        if total_tok > self._trigger:
            convo_text = "\n".join(f"[{m.role}] {getattr(m, 'content', '') or ''}"
                                   for m in history)
            self._summary = self._summarizer.summarize(
                self._task_content or "", convo_text)

        if self._summary:
            sys_content = (f"{self.system_prompt}\n\n"
                           f"# Summary of progress so far\n{self._summary}")
            last_user = None
            for i in range(len(history) - 1, -1, -1):
                if isinstance(history[i], UserMessage):
                    last_user = i
                    break
            tail = history[last_user:] if last_user is not None else history[-1:]
            messages = [SystemMessage(role="system", content=sys_content)] + tail
        else:
            messages = [SystemMessage(role="system", content=self.system_prompt)] + history

        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_resum")


class LangMemLLMAgent(LLMAgent):
    """LangMem baseline on tau2: real ``langmem.summarize_messages`` — a
    running summary once history exceeds budget, verbatim recent turns
    otherwise. Reuses ``memory_baselines.LangMemSummarizer`` so the
    summarization mechanism is identical to every other benchmark's LangMem
    arm; only the message-shape adapter (tau2 pydantic <-> dict) differs."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 model_name: str = "gpt-5.4-nano", max_tokens: int = 3000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        from ..memory_baselines import LangMemSummarizer
        self._summarizer = LangMemSummarizer(model_name=model_name, max_tokens=max_tokens)
        self._observe_label = observe_label or "tau2 · langmem"

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        return super().get_init_state(message_history)

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages
        dicts = [_to_openai_dict(m) for m in history]
        lc = self._summarizer.summarize(dicts)
        recent = [_lc_to_tau2_message(m) for m in lc]
        recent = _snap_to_user_boundary(recent)
        messages = [SystemMessage(role="system", content=self.system_prompt)] + recent
        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_langmem")


class AMemLLMAgent(LLMAgent):
    """A-Mem baseline on tau2 — the link-based (Zettelkasten) memory
    philosophy, on its least favorable turf: tau2's tool-calling loop has no
    natural "note" unit the way a conversational QA turn does, so each
    completed exchange (user message + the agent/tool steps that answered it)
    is stored as one note, query-ranked notes are retrieved for the CURRENT
    user turn, and injected as a system-prompt addendum ahead of a short
    verbatim recent window (so tool_call ids stay threaded for the in-flight
    turn). Reuses ``memory_baselines.AMemMemory`` so the underlying mechanism
    is identical to every other benchmark's A-Mem arm."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 llm_backend: str = "openai", llm_model: str = "gpt-5.4-nano",
                 top_k: int = 15, recent_token_budget: int = 2000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._llm_backend = llm_backend
        self._llm_model = llm_model
        self._top_k = top_k
        self._recent_token_budget = recent_token_budget
        self._observe_label = observe_label or "tau2 · amem"
        self._mem = None
        self._last_ingested = 0  # index into state.messages already stored as notes

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        from ..memory_baselines import AMemMemory
        self._mem = AMemMemory(llm_backend=self._llm_backend,
                               llm_model=self._llm_model, top_k=self._top_k)
        self._last_ingested = 0
        return super().get_init_state(message_history)

    def _ingest_new(self, history: List[Any]) -> None:
        """Store every message not yet noted (best-effort per exchange, same
        add_turns() contract every other A-Mem arm uses)."""
        new = history[self._last_ingested:]
        if new:
            self._mem.add_turns([_to_openai_dict(m) for m in new])
            self._last_ingested = len(history)

    def _recent_start(self, history: List[Any]) -> int:
        last_user = None
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], UserMessage):
                last_user = i
                break
        if last_user is None:
            return len(history)
        used, start = 0, len(history)
        for i in range(len(history) - 1, -1, -1):
            t = _msg_tokens(history[i])
            if i >= last_user or used + t <= self._recent_token_budget:
                start = i
                used += t
            else:
                break
        while start < last_user and not isinstance(history[start], UserMessage):
            start += 1
        return start

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages

        # Ingest everything up to (not including) the verbatim window we're
        # about to keep -- notes cover what's about to be dropped, mirroring
        # RecentHistoryLLMAgent's cut point so nothing is noted AND kept
        # verbatim, and nothing falls through unrecorded either.
        start = self._recent_start(history)
        self._ingest_new(history[:start])
        recent = history[start:]

        query = message.content if isinstance(message, UserMessage) else (
            next((m.content for m in reversed(history) if isinstance(m, UserMessage)), ""))
        notes = self._mem.context(query=query or "")
        sys_content = self.system_prompt
        if notes:
            sys_content = f"{sys_content}\n\n# Relevant prior notes\n{notes}"
        messages = [SystemMessage(role="system", content=sys_content)] + recent

        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_amem")


class LlamaIndexLLMAgent(LLMAgent):
    """LlamaIndex ``Memory`` baseline on tau2 — the closest external system to
    Syringe: a token-limited FIFO chat buffer that flushes overflow into a
    priority-ranked fact-extraction block. No query ranking (LlamaIndexMemory
    .context() takes no query — it's system-managed, not retrieval-driven),
    so unlike amem/mem0 there's no "current turn" bias in what surfaces;
    everything the buffer currently holds is injected. Same recent-window
    snap as AMemLLMAgent so tool_call ids stay threaded for the in-flight
    turn. Reuses ``memory_baselines.LlamaIndexMemory`` so the underlying
    mechanism is identical to every other benchmark's LlamaIndex arm."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 llm_model: str = "gpt-5.4-nano", token_limit: int = 3000,
                 block_mode: str = "facts", recent_token_budget: int = 2000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._llm_model = llm_model
        self._token_limit = token_limit
        self._block_mode = block_mode
        self._recent_token_budget = recent_token_budget
        self._observe_label = observe_label or "tau2 · llamaindex"
        self._mem = None
        self._last_ingested = 0

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        from ..memory_baselines import LlamaIndexMemory
        self._mem = LlamaIndexMemory(llm_model=self._llm_model,
                                     token_limit=self._token_limit,
                                     block_mode=self._block_mode)
        self._last_ingested = 0
        return super().get_init_state(message_history)

    def _ingest_new(self, history: List[Any]) -> None:
        new = history[self._last_ingested:]
        if new:
            self._mem.add_turns([_to_openai_dict(m) for m in new])
            self._last_ingested = len(history)

    def _recent_start(self, history: List[Any]) -> int:
        last_user = None
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], UserMessage):
                last_user = i
                break
        if last_user is None:
            return len(history)
        used, start = 0, len(history)
        for i in range(len(history) - 1, -1, -1):
            t = _msg_tokens(history[i])
            if i >= last_user or used + t <= self._recent_token_budget:
                start = i
                used += t
            else:
                break
        while start < last_user and not isinstance(history[start], UserMessage):
            start += 1
        return start

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages

        start = self._recent_start(history)
        self._ingest_new(history[:start])
        recent = history[start:]

        assembled = self._mem.context()
        sys_content = self.system_prompt
        if assembled:
            sys_content = f"{sys_content}\n\n# Memory\n{assembled}"
        messages = [SystemMessage(role="system", content=sys_content)] + recent

        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_llamaindex")


class Mem0LLMAgent(LLMAgent):
    """Mem0 baseline on tau2 — the *structured store + retrieve* philosophy:
    each completed exchange is LLM-fact-extracted (paraphrased facts, not raw
    tool outputs -- the gap Syringe fills) and stored; query-ranked facts are
    retrieved for the CURRENT user turn. Same recent-window snap as
    AMemLLMAgent. Reuses ``memory_baselines.Mem0Memory`` so the underlying
    mechanism is identical to every other benchmark's Mem0 arm."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 llm_model: str = "gpt-5.4-nano", top_k: int = 15,
                 recent_token_budget: int = 2000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._llm_model = llm_model
        self._top_k = top_k
        self._recent_token_budget = recent_token_budget
        self._observe_label = observe_label or "tau2 · mem0"
        self._mem = None
        self._last_ingested = 0

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        from ..memory_baselines import Mem0Memory
        self._mem = Mem0Memory(llm_model=self._llm_model, top_k=self._top_k,
                               query_mode=True)
        self._last_ingested = 0
        return super().get_init_state(message_history)

    def _ingest_new(self, history: List[Any]) -> None:
        new = history[self._last_ingested:]
        if new:
            self._mem.add_turns([_to_openai_dict(m) for m in new])
            self._last_ingested = len(history)

    def _recent_start(self, history: List[Any]) -> int:
        last_user = None
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], UserMessage):
                last_user = i
                break
        if last_user is None:
            return len(history)
        used, start = 0, len(history)
        for i in range(len(history) - 1, -1, -1):
            t = _msg_tokens(history[i])
            if i >= last_user or used + t <= self._recent_token_budget:
                start = i
                used += t
            else:
                break
        while start < last_user and not isinstance(history[start], UserMessage):
            start += 1
        return start

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages

        start = self._recent_start(history)
        self._ingest_new(history[:start])
        recent = history[start:]

        query = message.content if isinstance(message, UserMessage) else (
            next((m.content for m in reversed(history) if isinstance(m, UserMessage)), ""))
        facts = self._mem.context(query=query or "")
        sys_content = self.system_prompt
        if facts:
            sys_content = f"{sys_content}\n\n# Relevant stored facts\n{facts}"
        messages = [SystemMessage(role="system", content=sys_content)] + recent

        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_mem0")


class ZepLLMAgent(LLMAgent):
    """Zep/Graphiti baseline on tau2 — the temporal-knowledge-graph
    philosophy, on turf its own docstring never claimed
    (ZepGraphitiMemory was originally scoped to the conversational-memory
    harness only): each completed exchange becomes an episode, an LLM
    extracts entities/facts as graph edges, hybrid search retrieves
    query-ranked results for the CURRENT user turn. Same recent-window snap
    as AMemLLMAgent/Mem0LLMAgent so tool_call ids stay threaded. Added for
    B1/B3 cross-table consistency (all 9 baselines reported identically
    across benchmarks) rather than because tool-calling is Zep's best fit --
    expect this to be the weakest-fitting baseline on tau2, same caveat as
    B1's CoSQL arm."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 llm_model: str = "gpt-5.4-nano", top_k: int = 15,
                 recent_token_budget: int = 2000,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._llm_model = llm_model
        self._top_k = top_k
        self._recent_token_budget = recent_token_budget
        self._observe_label = observe_label or "tau2 · zep"
        self._mem = None
        self._last_ingested = 0

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        from ..memory_baselines import ZepGraphitiMemory
        self._mem = ZepGraphitiMemory(llm_model=self._llm_model, top_k=self._top_k,
                                      provider="openai")
        self._last_ingested = 0
        return super().get_init_state(message_history)

    def _ingest_new(self, history: List[Any]) -> None:
        new = history[self._last_ingested:]
        if new:
            self._mem.add_turns([_to_openai_dict(m) for m in new])
            self._last_ingested = len(history)

    def _recent_start(self, history: List[Any]) -> int:
        last_user = None
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], UserMessage):
                last_user = i
                break
        if last_user is None:
            return len(history)
        used, start = 0, len(history)
        for i in range(len(history) - 1, -1, -1):
            t = _msg_tokens(history[i])
            if i >= last_user or used + t <= self._recent_token_budget:
                start = i
                used += t
            else:
                break
        while start < last_user and not isinstance(history[start], UserMessage):
            start += 1
        return start

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        history = state.messages

        start = self._recent_start(history)
        self._ingest_new(history[:start])
        recent = history[start:]

        query = message.content if isinstance(message, UserMessage) else (
            next((m.content for m in reversed(history) if isinstance(m, UserMessage)), ""))
        facts = self._mem.context(query=query or "")
        sys_content = self.system_prompt
        if facts:
            sys_content = f"{sys_content}\n\n# Relevant graph facts\n{facts}"
        messages = [SystemMessage(role="system", content=sys_content)] + recent

        import time as _time
        t0 = _time.time()
        reply = generate(model=self.llm, tools=self.tools, messages=messages,
                         call_name="agent_response", **self.llm_args)
        return _emit_and_return(reply, messages, t0,
                                isinstance(message, UserMessage), "tau2_zep")


def _snap_to_user_boundary(messages: List[Any]) -> List[Any]:
    """langmem's summarize_messages cuts the verbatim tail wherever the token
    budget lands, with no awareness of tool-call/tool-result pairing -- it can
    keep an AssistantMessage's tool_calls entry while dropping the matching
    ToolMessage (or vice versa), which OpenAI rejects outright
    ("'tool_call_id' ... not found in 'tool_calls' of previous message").
    Snap the verbatim portion forward to the next UserMessage so a partial
    tool-call sequence never survives at the front -- same fix
    RecentHistoryLLMAgent/AMemLLMAgent already apply to their own windows.

    The leading synthetic summary message (see _lc_to_tau2_message's "system"
    role handling) has no tool_calls of its own, so it's always safe to keep
    regardless of where the verbatim tail gets trimmed."""
    if not messages:
        return messages
    summary_prefix = []
    i = 0
    if (isinstance(messages[0], AssistantMessage)
            and (messages[0].content or "").startswith("[Earlier conversation summary]")):
        summary_prefix = [messages[0]]
        i = 1
    tail = messages[i:]
    start = 0
    while start < len(tail) and not isinstance(tail[start], UserMessage):
        start += 1
    return summary_prefix + tail[start:]


def _lc_to_tau2_message(m):
    """LangChain message -> tau2 pydantic message (inverse of _to_openai_dict
    -> LangMemSummarizer's internal _to_lc). Summary messages arrive as
    SystemMessage/AIMessage from langmem; recent verbatim turns round-trip
    through their original type where distinguishable."""
    role = getattr(m, "type", None)
    content = getattr(m, "content", "") or ""
    if role == "system":
        # ONLY langmem's injected running-summary message is "system"-typed
        # here (this function never sees the real tau2 system prompt, which
        # is prepended separately) -- it has no clean tau2 role mapping, so
        # surface it as an assistant note rather than impersonating a real
        # tool-calling turn. A genuine "ai"-typed message with no tool_calls
        # is an ordinary assistant reply and must NOT get this treatment.
        return AssistantMessage(role="assistant", content=f"[Earlier conversation summary]\n{content}")
    if role == "human":
        return UserMessage(role="user", content=content)
    if role == "tool":
        return ToolMessage(role="tool", id=getattr(m, "tool_call_id", "unknown"), content=content)
    tool_calls = getattr(m, "tool_calls", None)
    if tool_calls:
        return AssistantMessage(role="assistant", content=content or None, tool_calls=[
            ToolCall(id=tc.get("id", "unknown"), name=tc.get("name", ""),
                     arguments=tc.get("args", {})) for tc in tool_calls])
    # Ordinary assistant reply, no tool calls, not a summary injection.
    return AssistantMessage(role="assistant", content=content)
    return AssistantMessage(role="assistant", content=content)


class ObservedFullHistoryLLMAgent(LLMAgent):
    """tau2's built-in ``llm_agent`` (plain append-all, no truncation/summary)
    is entirely tau2 library code (``create_llm_agent`` -> a bare
    ``LLMAgent``) — nothing to hook without monkeypatching the library. This
    is functionally identical (no override of ``_generate_next_message``,
    same behavior as the base class) with ONLY a ``get_init_state`` hook
    added, so it gets the same observability session every other baseline
    gets. Registered under 'full_history', NOT 'llm_agent' — the real
    ``llm_agent`` name stays untouched and un-observed; use this name when
    you want the observed variant."""

    def __init__(self, tools, domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None,
                 observe_label: Optional[str] = None):
        super().__init__(tools=tools, domain_policy=domain_policy,
                         llm=llm, llm_args=llm_args)
        self._observe_label = observe_label or "tau2 · full_history"

    def get_init_state(self, message_history=None) -> LLMAgentState:
        from syringe.observability.recorder import start_baseline_session
        start_baseline_session(self._observe_label, benchmark="tau2")
        return super().get_init_state(message_history)


def register_baseline_agents(summary_llm=None, langmem_model: str = "gpt-5.4-nano",
                             recent_token_budget: int = 4000,
                             resum_trigger_tokens: int = 3000,
                             amem_model: str = "gpt-5.4-nano",
                             llamaindex_model: str = "gpt-5.4-nano",
                             mem0_model: str = "gpt-5.4-nano",
                             zep_model: str = "gpt-5.4-nano",
                             sliding_window_k: int = 3):
    """Register the nine tau2 baseline agents (B3 notebook) under
    'full_history', 'sliding_window_k3', 'recent_history', 'resum',
    'langmem', 'amem', 'llamaindex', 'mem0', 'zep' -- deliberately the SAME
    9 conditions B1/CoSQL reports (full_history, sliding_window_k3,
    recent_history, resum, langmem, llamaindex, mem0, amem + zep), so no
    baseline is silently present in one benchmark's table and absent from
    another's. ``summary_llm`` powers ReSum's summarization call (an
    LLMInterface, matching every other ReSum arm); LangMem/A-Mem/
    LlamaIndex/Mem0/Zep each drive their own internal model via
    ``langmem_model``/``amem_model``/``llamaindex_model``/``mem0_model``/
    ``zep_model``. zep is included for cross-table consistency even though
    its temporal-graph design is a poor fit for tool-calling turns -- expect
    it to be the weakest baseline here, same caveat noted on its own class.

    'full_history' is an OBSERVED wrapper around tau2's own bare LLMAgent
    (see ObservedFullHistoryLLMAgent) — use it instead of the un-observed
    built-in 'llm_agent' when you want this baseline to show up in the
    observability UI too."""
    from tau2.registry import registry

    def full_history_factory(tools, domain_policy, **kwargs):
        return ObservedFullHistoryLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"))

    def sliding_window_factory(tools, domain_policy, **kwargs):
        return SlidingWindowLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            k=sliding_window_k)

    def recent_factory(tools, domain_policy, **kwargs):
        return RecentHistoryLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            recent_token_budget=recent_token_budget)

    def resum_factory(tools, domain_policy, **kwargs):
        return ResumLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            summary_llm=summary_llm, summary_trigger_tokens=resum_trigger_tokens)

    def langmem_factory(tools, domain_policy, **kwargs):
        return LangMemLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            model_name=langmem_model)

    def amem_factory(tools, domain_policy, **kwargs):
        return AMemLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            llm_backend="openai", llm_model=amem_model)

    def llamaindex_factory(tools, domain_policy, **kwargs):
        return LlamaIndexLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            llm_model=llamaindex_model)

    def mem0_factory(tools, domain_policy, **kwargs):
        return Mem0LLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            llm_model=mem0_model)

    def zep_factory(tools, domain_policy, **kwargs):
        return ZepLLMAgent(
            tools=tools, domain_policy=domain_policy,
            llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"),
            llm_model=zep_model)

    registry.register_agent_factory(full_history_factory, "full_history")
    registry.register_agent_factory(sliding_window_factory, f"sliding_window_k{sliding_window_k}")
    registry.register_agent_factory(recent_factory, "recent_history")
    registry.register_agent_factory(resum_factory, "resum")
    registry.register_agent_factory(langmem_factory, "langmem")
    registry.register_agent_factory(amem_factory, "amem")
    registry.register_agent_factory(llamaindex_factory, "llamaindex")
    registry.register_agent_factory(mem0_factory, "mem0")
    registry.register_agent_factory(zep_factory, "zep")
    return ["full_history", f"sliding_window_k{sliding_window_k}", "recent_history",
           "resum", "langmem", "amem", "llamaindex", "mem0", "zep"]
