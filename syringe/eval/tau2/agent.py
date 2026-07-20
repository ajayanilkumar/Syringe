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
