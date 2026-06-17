"""Tool-calling agent for tau-bench with a pluggable context layer.

Mirrors tau-bench's official ``ToolCallingAgent.solve`` loop (litellm
``completion`` with native tool-calling), varying ONLY how prior turns are
represented to the agent:

- ``FullHistoryTauContext``: the full growing message list (the baseline).
- ``SyringeTauContext``:     system wiki + a Syringe-assembled, budget-bounded
                             context summarizing prior turns + the live last
                             user/tool message.

The reward (task success) comes from the env, unchanged, so any difference is
attributable to context management.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ...core.config import SyringeConfig
from ...core.graph import Syringe
from ...core.types import ToolCallRecord
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from .protocol import TauBenchProtocol

RESPOND = "respond"


def message_to_action(message: Dict[str, Any]):
    """Convert a litellm assistant message into a tau-bench Action."""
    from tau_bench.types import Action

    tool_calls = message.get("tool_calls")
    if tool_calls:
        tc = tool_calls[0]
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
        except Exception:
            args = {}
        return Action(name=tc["function"]["name"], kwargs=args)
    return Action(name=RESPOND, kwargs={"content": message.get("content") or ""})


class TauContextManager:
    """Builds the messages list passed to the agent LLM each step."""

    name = "base"

    def reset(self, wiki: str, first_user_obs: str) -> None:
        raise NotImplementedError

    def messages(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def record_assistant(self, message: Dict[str, Any]) -> None:
        raise NotImplementedError

    def record_tool_result(self, tool_name: str, tool_call_id: str,
                           args: Dict[str, Any], content: str) -> None:
        raise NotImplementedError

    def record_user(self, content: str) -> None:
        raise NotImplementedError


class FullHistoryTauContext(TauContextManager):
    name = "full_history"

    def reset(self, wiki: str, first_user_obs: str):
        self._messages: List[Dict[str, Any]] = [
            {"role": "system", "content": wiki},
            {"role": "user", "content": first_user_obs},
        ]

    def messages(self):
        return self._messages

    def record_assistant(self, message):
        self._messages.append(message)

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._messages.append({
            "role": "tool", "tool_call_id": tool_call_id,
            "name": tool_name, "content": content,
        })

    def record_user(self, content):
        self._messages.append({"role": "user", "content": content})


class SyringeTauContext(TauContextManager):
    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None):
        self._embedding_model = embedding_model
        self._config = config or SyringeConfig(context_budget=4000,
                                               generate_summaries=False)
        self._llm = llm

    def reset(self, wiki: str, first_user_obs: str):
        self.wiki = wiki
        self.sg = Syringe(protocol=TauBenchProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config, llm=self._llm)
        self._last_user = first_user_obs
        # pending assistant turn being assembled (code/tool + result)
        self._pending_assistant: Optional[Dict[str, Any]] = None

    def messages(self):
        # System wiki stays verbatim (it's the policy the agent must follow).
        # Prior interactions are compressed into a Syringe Dose; the latest user
        # message stays live so the agent answers the current ask precisely.
        dose = self.sg.draw(self._last_user)
        ctx = dose.to_string()
        sys = self.wiki
        if ctx.strip():
            sys = f"{self.wiki}\n\n# Conversation memory (assembled)\n{ctx}"
        return [
            {"role": "system", "content": sys},
            {"role": "user", "content": self._last_user},
        ]

    def record_assistant(self, message):
        # If the assistant just made a tool call, hold it until the result lands.
        if message.get("tool_calls"):
            self._pending_assistant = message
        else:
            # a plain respond -> a turn whose "query" is the prior user msg
            self.sg.inject(
                user_query=self._last_user,
                tool_calls=[],
                agent_response=message.get("content") or "",
                tool_outputs=[],
            )

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        # A complete agent turn: user asked -> agent called tool -> got result.
        self.sg.inject(
            user_query=self._last_user,
            tool_calls=[ToolCallRecord(tool_name, args or {}, "")],
            agent_response=f"called {tool_name}",
            tool_outputs=[content],
        )
        self._pending_assistant = None

    def record_user(self, content):
        self._last_user = content


@dataclass
class TauTrace:
    steps: int = 0
    reward: float = 0.0
    prompt_tokens: List[int] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def avg_prompt_tokens(self) -> float:
        return sum(self.prompt_tokens) / len(self.prompt_tokens) if self.prompt_tokens else float("nan")


class TauToolCallingAgent:
    """Runs the tau-bench loop with a pluggable context manager."""

    def __init__(self, model: str, provider: str, tools_info: List[Dict[str, Any]],
                 context_manager: TauContextManager, temperature: float = 0.0,
                 max_steps: int = 30):
        self.model = model
        self.provider = provider
        self.tools_info = tools_info
        self.ctx = context_manager
        self.temperature = temperature
        self.max_steps = max_steps

    def solve(self, env, task_index: int) -> TauTrace:
        from litellm import completion

        reset = env.reset(task_index=task_index)
        self.ctx.reset(env.wiki, reset.observation)
        trace = TauTrace()

        for _ in range(self.max_steps):
            messages = self.ctx.messages()
            trace.prompt_tokens.append(
                count_tokens("\n".join(m.get("content") or "" for m in messages))
            )
            try:
                res = completion(messages=messages, model=self.model,
                                 custom_llm_provider=self.provider,
                                 tools=self.tools_info, temperature=self.temperature)
            except Exception as e:
                trace.error = f"completion error: {e}"
                break

            msg = res.choices[0].message.model_dump()
            action = message_to_action(msg)
            env_response = env.step(action)
            trace.reward = env_response.reward
            trace.steps += 1

            if action.name != RESPOND:
                tc = msg["tool_calls"][0]
                self.ctx.record_assistant(msg)
                self.ctx.record_tool_result(
                    tc["function"]["name"], tc["id"], action.kwargs,
                    env_response.observation,
                )
            else:
                self.ctx.record_assistant(msg)
                self.ctx.record_user(env_response.observation)

            if env_response.done:
                break

        return trace
