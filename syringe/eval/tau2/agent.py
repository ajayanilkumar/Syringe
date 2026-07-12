"""Syringe agent for tau2-bench — hybrid recent-window + compressed memory.

Port of taubench/agent.py's ``SyringeTauContext`` onto tau2's agent API: a
``LLMAgent`` subclass whose message assembly keeps the recent conversation
verbatim/threaded (tool_call ids intact) and compresses everything older into
a Syringe Dose placed in the system prompt. The action LLM, tools, policy,
and the tau2 loop are untouched — the only variable is context management,
same isolation as the v1 harness.

Dual-control note: tau2's user simulator also acts on the environment, so the
stream can carry user-side tool results; they flow through the same message
path and are ingested like any other message.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from tau2.agent.llm_agent import (
    AGENT_INSTRUCTION,
    LLMAgent,
    LLMAgentState,
)
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.utils.llm_utils import generate

from syringe import Syringe, SyringeConfig
from syringe.eval.taubench.protocol import TauBenchProtocol
from syringe.utils.tokens import count_tokens


def _to_openai_dict(m) -> Dict[str, Any]:
    """tau2 pydantic message -> OpenAI-shape dict for Syringe ingestion."""
    if isinstance(m, UserMessage):
        return {"role": "user", "content": m.content or ""}
    if isinstance(m, AssistantMessage):
        d: Dict[str, Any] = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            d["tool_calls"] = [
                {"name": tc.name, "arguments": tc.arguments}
                for tc in m.tool_calls
            ]
        return d
    if isinstance(m, ToolMessage):
        # tau2 ToolMessage has no tool-name field; leave name unset so
        # inject_messages' positional pairing fills it from the assistant's
        # tool_calls (name = tm.name or raw_calls[i].name).
        return {"role": "tool", "content": str(m.content or "")}
    return {"role": "user", "content": str(getattr(m, "content", "") or "")}


def _msg_tokens(m) -> int:
    parts = [str(getattr(m, "content", "") or "")]
    for tc in getattr(m, "tool_calls", None) or []:
        parts.append(f"{tc.name}({tc.arguments})")
    return count_tokens(" ".join(parts))


class SyringeLLMAgent(LLMAgent):
    """tau2 LLMAgent with Syringe-managed context.

    Recent messages stay verbatim (recall-first: recent tool results ARE the
    working data); older messages are ingested into Syringe and drawn back as
    a budget-bounded Dose in the system prompt."""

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
        self._config = config or SyringeConfig(context_budget=4000,
                                               generate_summaries=True)
        self._summary_llm = summary_llm
        self._reasoning_llm = reasoning_llm
        self._observe_label = observe_label
        self._recent_token_budget = (
            recent_token_budget if recent_token_budget is not None
            else max(int(self._config.context_budget * 0.7), 4000))
        self._tool_body_char_cap = tool_body_char_cap
        self.sg: Optional[Syringe] = None
        self._ingested = 0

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
        self._ingested = 0
        return state

    # -- message assembly (the only override that changes behavior) --

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        history = state.messages
        recent_start = self._recent_start(history)
        older = history[:recent_start]
        self._ingest_through(history, recent_start)

        sys_content = self.system_prompt
        if older and self.sg is not None:
            dose = self.sg.draw(self._last_user_text(history))
            ctx = dose.to_string()
            if ctx.strip():
                sys_content = (f"{self.system_prompt}\n\n"
                               f"# Earlier conversation (compressed memory)\n{ctx}")

        recent = [self._compress_tool_body(m) for m in history[recent_start:]]
        messages = [SystemMessage(role="system", content=sys_content)] + recent
        return generate(model=self.llm, tools=self.tools, messages=messages,
                        call_name="agent_response", **self.llm_args)

    # -- recent window (ported from v1's _recent_window) --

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

    @staticmethod
    def _last_user_text(history: List[Any]) -> str:
        for m in reversed(history):
            if isinstance(m, UserMessage):
                return m.content or ""
        return ""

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

    # -- ingestion (ported from v1's _ingest_through) --

    def _ingest_through(self, history: List[Any], upto: int) -> None:
        from syringe.core.messages import split_into_exchanges, coerce_message
        window = history[self._ingested:upto]
        if window and self.sg is not None:
            msgs = [coerce_message(_to_openai_dict(m)) for m in window]
            for exchange in split_into_exchanges(msgs):
                if exchange:
                    self.sg.inject_messages(exchange)
        self._ingested = max(self._ingested, upto)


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
