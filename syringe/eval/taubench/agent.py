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
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from .protocol import TauBenchProtocol

RESPOND = "respond"

# Appended to the tau-bench wiki to ground the agent in the tool-call → observe
# → respond pattern before the live conversation starts.
_TAU_FEW_SHOT = """

---
## Example interactions (for illustration — not real user data)

### Retail: cancel a pending order
User: I need to cancel my order W1234567.
[think] I need to verify identity first before any action.
call: find_user_id_by_email(email="user@example.com")
result: {"user_id": "U999"}
call: get_order_details(order_id="W1234567")
result: {"order_id": "W1234567", "status": "pending", "total": 49.99, "payment_method": "credit_card"}
Response: I found order W1234567 for $49.99 (status: pending). May I ask your reason for cancelling — "no longer needed" or "ordered by mistake"?
User: No longer needed.
Response: To confirm: cancel order W1234567 ($49.99, credit card refund in 5–7 business days). Shall I proceed?
User: Yes.
call: cancel_order(order_id="W1234567", reason="no longer needed")
result: {"status": "cancelled"}
Response: Done — order W1234567 has been cancelled. Your refund will appear in 5–7 business days.

### Retail: modify item in a pending order
User: I want to change the shirt in my order W7654321 from size M to size L.
call: find_user_id_by_email(email="user@example.com")
result: {"user_id": "U888"}
call: get_order_details(order_id="W7654321")
result: {"order_id": "W7654321", "status": "pending", "items": [{"item_id": "IT001", "name": "T-shirt", "option": "blue, M", "price": 25.99}]}
call: get_product_details(item_id="IT001")
result: {"available_options": ["blue, S", "blue, M", "blue, L", "blue, XL"], "item_id_L": "IT002"}
Response: I can change your T-shirt (blue, M → blue, L, price unchanged). Confirm?
User: Yes please.
call: modify_pending_order_items(order_id="W7654321", item_ids=["IT001"], new_item_ids=["IT002"])
result: {"status": "ok"}
Response: Done — your order now has a blue T-shirt in size L.

### Airline: rebook a cancelled flight
User: My flight was cancelled. I need to rebook on the next available flight to JFK.
call: find_user_id_by_email(email="flyer@example.com")
result: {"user_id": "UA77"}
call: get_reservation(reservation_id="R555")
result: {"flights": [{"flight_number": "HA101", "origin": "LAX", "destination": "JFK", "date": "2024-05-10", "status": "cancelled"}], "cabin": "economy", "payment": "credit_card_visa"}
call: search_direct_flight(origin="LAX", destination="JFK", date="2024-05-10")
result: [{"flight_number": "HA205", "date": "2024-05-10", "price": 210.00, "available_seats": {"economy": 4}}]
Response: The next available direct LAX→JFK flight is HA205 on 2024-05-10 at $210 (economy, 4 seats left). Rebook onto this flight?
User: Yes.
call: update_reservation(reservation_id="R555", flights=["HA205"], cabin="economy", payment_id="credit_card_visa")
result: {"status": "confirmed"}
Response: Your reservation R555 is now on flight HA205 (LAX→JFK, 2024-05-10, economy). Is there anything else I can help you with?
---
"""


def augment_wiki(wiki: str) -> str:
    """Append few-shot examples to the tau-bench wiki."""
    return wiki + _TAU_FEW_SHOT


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
            {"role": "system", "content": augment_wiki(wiki)},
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


class RecentHistoryTauContext(TauContextManager):
    """Recent History baseline (Wu et al., 2026): truncate the conversation to the
    most recent ``budget_tokens`` whenever the history exceeds the limit. Unlike
    ReSum, no summary is produced — the older turns are simply dropped. This is the
    paper's distinct truncation baseline; it isolates "drop old" from "summarize
    old" so the ReSum comparison is clean.

    The first user observation (the task request ``q``) is always retained so the
    agent never loses the goal, and we snap the truncation to a user/assistant
    boundary so tool-call/tool-result pairs stay threaded.
    """

    name = "recent_history"

    def __init__(self, budget_tokens: int = 4000):
        self._budget = budget_tokens

    def reset(self, wiki: str, first_user_obs: str):
        self.wiki = augment_wiki(wiki)
        self._first_user = {"role": "user", "content": first_user_obs}
        self._messages: List[Dict[str, Any]] = [dict(self._first_user)]

    def messages(self):
        kept: List[Dict[str, Any]] = []
        total = 0
        # Walk from the newest backward, keeping turns until the budget is hit.
        for m in reversed(self._messages):
            t = count_tokens(_msg_text(m))
            if total + t > self._budget and kept:
                break
            kept.append(m)
            total += t
        kept.reverse()
        # Never start on an orphaned tool result (would break threading).
        while kept and kept[0].get("role") == "tool":
            kept = kept[1:]
        # Always re-anchor the original task request if it was truncated away.
        if not kept or kept[0].get("content") != self._first_user["content"]:
            kept = [dict(self._first_user)] + kept
        return [{"role": "system", "content": self.wiki}] + kept

    def record_assistant(self, message):
        self._messages.append(message)

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._messages.append({"role": "tool", "tool_call_id": tool_call_id,
                               "name": tool_name, "content": content})

    def record_user(self, content):
        self._messages.append({"role": "user", "content": content})


class LangMemTauContext(TauContextManager):
    """LangMem baseline: real langmem.summarize_messages (running summary +
    verbatim recent messages). The canonical short-term-memory mechanism."""

    name = "langmem"

    def __init__(self, model_name: str = "gemini-3.1-flash-lite", max_tokens: int = 3000):
        from ..memory_baselines import LangMemSummarizer
        self._summarizer = LangMemSummarizer(model_name=model_name, max_tokens=max_tokens)

    def reset(self, wiki: str, first_user_obs: str):
        self.wiki = augment_wiki(wiki)
        self._messages: List[Dict[str, Any]] = [
            {"role": "user", "content": first_user_obs}]

    def messages(self):
        # langmem compresses older turns into a summary, keeps recent verbatim.
        lc = self._summarizer.summarize(self._messages)
        out = [{"role": "system", "content": self.wiki}] + [
            _lc_to_dict(m) for m in lc]
        return out

    def record_assistant(self, message):
        self._messages.append(message)

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._messages.append({"role": "tool", "tool_call_id": tool_call_id,
                               "name": tool_name, "content": content})

    def record_user(self, content):
        self._messages.append({"role": "user", "content": content})


class ReSumTauContext(TauContextManager):
    """ReSum baseline (Wu et al., 2026), faithful to the paper.

    ReSum mirrors ReAct (append-all-history) until a *budget trigger* fires, then
    invokes the summary tool over the FULL accumulated history, producing a
    goal-oriented summary, and HARD-RESETS the working state to ``(q, summary)``;
    exploration resumes ReAct-style from there (Algorithm 1). There is no
    verbatim-recent window — that is the paper's distinct *Recent History*
    baseline, not ReSum.

    Adaptation to tau-bench's message-native loop: the "question" ``q`` is the
    task's first user observation, and the summary is carried as a system block.
    The trigger fires when the live (post-reset) turn tokens exceed
    ``summary_trigger_tokens``. To keep tool-call threading valid after a reset,
    we snap the carried-over window to a user/assistant boundary.
    """

    name = "resum"

    def __init__(self, llm: "LLMInterface", summary_trigger_tokens: int = 3000,
                 max_summary_tokens: int = 512):
        self._llm = llm
        self._trigger = summary_trigger_tokens
        self._max_summary_tokens = max_summary_tokens

    def reset(self, wiki: str, first_user_obs: str):
        from ..memory_baselines import ReSumSummarizer
        self.wiki = augment_wiki(wiki)
        self._question = first_user_obs            # the ReSum query q
        self._summarizer = ReSumSummarizer(self._llm, self._max_summary_tokens)
        self._summary = ""                          # current compressed state s
        # Live ReAct window accumulated since the last trigger (H after reset).
        self._live: List[Dict[str, Any]] = [
            {"role": "user", "content": first_user_obs}]

    def _live_tokens(self) -> int:
        return sum(count_tokens(_msg_text(m)) for m in self._live)

    def _maybe_summarize(self):
        """Budget trigger: condense full history into a fresh summary, reset."""
        if self._live_tokens() < self._trigger:
            return
        # Build the full conversation transcript H_t (summary so far + live turns)
        # and re-summarize it fresh — recomputed, not folded.
        prior = f"<summary>{self._summary}</summary>\n" if self._summary else ""
        transcript = prior + "\n".join(
            f"{m.get('role')}: {_msg_text(m)}" for m in self._live)
        self._summary = self._summarizer.summarize(self._question, transcript)
        # Hard reset working history to q' = (q, s): re-seed with the question;
        # the summary rides in the system block via messages().
        self._live = [{"role": "user", "content": self._question}]

    def messages(self):
        self._maybe_summarize()
        sys = self.wiki
        if self._summary.strip():
            sys = (f"{self.wiki}\n\n# Summary of earlier exploration\n"
                   "This condenses essential evidence from prior steps; assess "
                   "whether it suffices and continue reasoning from it.\n"
                   f"{self._summary}")
        return [{"role": "system", "content": sys}] + self._live

    def record_assistant(self, message):
        self._live.append(message)

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._live.append({"role": "tool", "tool_call_id": tool_call_id,
                           "name": tool_name, "content": content})

    def record_user(self, content):
        self._live.append({"role": "user", "content": content})


class LlamaIndexTauContext(TauContextManager):
    """LlamaIndex ``Memory`` baseline — the closest external system to Syringe.

    In-session, system-controlled: a token-limited FIFO buffer that flushes
    overflow into priority-ranked long-term blocks (fact-extraction or embedded-
    Chroma vector). Every turn is fed to the real LlamaIndex Memory; its assembled
    output rides as a system memory block. A small verbatim recent window is kept
    so tau's tool-call/tool-result pairs stay threaded (LlamaIndex's assembled
    output is flattened text and does not preserve tool_call_id pairing).

    ``block_mode``: 'facts' (FIFO + LLM fact extraction, in-process) or 'vector'
    (FIFO + embedded Chroma vector retrieval, in-process, no server)."""

    name = "llamaindex"

    def __init__(self, llm_model: str = "gemini-2.5-flash", token_limit: int = 4000,
                 block_mode: str = "facts", recent_keep: int = 4):
        self._llm_model = llm_model
        self._token_limit = token_limit
        self._block_mode = block_mode
        self._recent_keep = recent_keep
        self.name = f"llamaindex_{block_mode}"

    def reset(self, wiki: str, first_user_obs: str):
        from ..memory_baselines import LlamaIndexMemory
        self.wiki = augment_wiki(wiki)
        self._mem = LlamaIndexMemory(llm_model=self._llm_model,
                                     token_limit=self._token_limit,
                                     block_mode=self._block_mode)
        first = {"role": "user", "content": first_user_obs}
        self._mem.add_turns([first])
        self._recent: List[Dict[str, Any]] = [first]

    def _push(self, msg: Dict[str, Any]):
        # text-only view to LlamaIndex (it stores ChatMessage text); keep the full
        # dict in the recent window for valid tool threading.
        self._mem.add_turns([{"role": msg.get("role", "user"),
                              "content": _msg_text(msg)}])
        self._recent.append(msg)

    def messages(self):
        assembled = self._mem.context()
        sys = self.wiki
        if assembled.strip():
            sys = (f"{self.wiki}\n\n# Working memory (LlamaIndex)\n"
                   "Assembled from earlier turns; use it to answer follow-ups.\n"
                   f"{assembled}")
        # snap recent window to a non-tool boundary so threading stays valid
        recent = self._recent[-self._recent_keep:]
        while recent and recent[0].get("role") == "tool":
            recent = recent[1:]
        return [{"role": "system", "content": sys}] + recent

    def record_assistant(self, message):
        self._push(message)

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._push({"role": "tool", "tool_call_id": tool_call_id,
                    "name": tool_name, "content": content})

    def record_user(self, content):
        self._push({"role": "user", "content": content})


class Mem0TauContext(TauContextManager):
    """Mem0 baseline — the *structured store + retrieve* philosophy.

    Each turn is fed to the real Mem0, which LLM-fact-extracts it into
    natural-language facts and stores them in an in-memory Qdrant (fully local,
    Gemini LLM + embedder, no hosted key). The retrieved facts ride as a system
    memory block; a small verbatim recent window is kept for tau's tool-call
    threading. Mem0 stores paraphrased facts, never raw tool outputs — the gap
    this baseline measures.

    ``query_mode=True`` ranks facts by the latest user turn (Mem0's intended
    search); default returns the session's facts (recall-first)."""

    name = "mem0"

    def __init__(self, llm_model: str = "gemini-2.5-flash", top_k: int = 20,
                 query_mode: bool = False, recent_keep: int = 4):
        self._llm_model = llm_model
        self._top_k = top_k
        self._query_mode = query_mode
        self._recent_keep = recent_keep

    def reset(self, wiki: str, first_user_obs: str):
        from ..memory_baselines import Mem0Memory
        self.wiki = augment_wiki(wiki)
        self._mem = Mem0Memory(llm_model=self._llm_model, top_k=self._top_k,
                               query_mode=self._query_mode)
        first = {"role": "user", "content": first_user_obs}
        self._mem.add_turns([first])
        self._recent: List[Dict[str, Any]] = [first]
        self._last_user = first_user_obs

    def _push(self, msg: Dict[str, Any]):
        self._mem.add_turns([{"role": msg.get("role", "user"),
                              "content": _msg_text(msg)}])
        self._recent.append(msg)
        if msg.get("role") == "user":
            self._last_user = _msg_text(msg)

    def messages(self):
        facts = self._mem.context(query=self._last_user)
        sys = self.wiki
        if facts.strip():
            sys = (f"{self.wiki}\n\n# Working memory (Mem0 facts)\n"
                   "Facts extracted from earlier turns; use them for follow-ups.\n"
                   f"{facts}")
        recent = self._recent[-self._recent_keep:]
        while recent and recent[0].get("role") == "tool":
            recent = recent[1:]
        return [{"role": "system", "content": sys}] + recent

    def record_assistant(self, message):
        self._push(message)

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._push({"role": "tool", "tool_call_id": tool_call_id,
                    "name": tool_name, "content": content})

    def record_user(self, content):
        self._push({"role": "user", "content": content})


def _lc_to_dict(m) -> Dict[str, Any]:
    """Convert a LangChain message back to the litellm dict format."""
    t = getattr(m, "type", "human")
    content = m.content if isinstance(m.content, str) else str(m.content)
    if t == "system":
        return {"role": "system", "content": content}
    if t == "ai":
        d = {"role": "assistant", "content": content}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = m.tool_calls
        return d
    if t == "tool":
        return {"role": "tool", "content": content,
                "tool_call_id": getattr(m, "tool_call_id", "")}
    return {"role": "user", "content": content}


class SyringeTauContext(TauContextManager):
    """Hybrid context: a verbatim recent window + a compressed older tail.

    Native tool-calling agents need threaded ``assistant -> tool`` messages (with
    ``tool_call_id``) to track what they've already done. So we keep the most
    recent messages *verbatim and threaded* (up to ``recent_token_budget``) and
    compress everything older into a Syringe Dose placed in the system prompt.

    This mirrors Syringe's core design (recency window + paged-in older context)
    at the message level. Set ``recent_token_budget=0`` to recover the naive
    full-compression behaviour (an ablation: "w/o recency window").
    """

    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None,
                 recent_token_budget: Optional[int] = None,
                 retrieval_llm: Optional[LLMInterface] = None,
                 summary_llm: Optional[LLMInterface] = None,
                 reasoning_llm: Optional[LLMInterface] = None,
                 observe_label: Optional[str] = None):
        self._embedding_model = embedding_model
        self._observe_label = observe_label
        # Summaries on so the cluster router routes on real (light) summaries.
        self._config = config or SyringeConfig(context_budget=16000,
                                               generate_summaries=True)
        self._llm = llm
        # Two-tier cascade LLMs. tau-bench's agent runs on litellm (not a
        # GeminiLLM object), so these must be passed for the cascade to use
        # Gemini; otherwise it falls back to the extractive LLM.
        self._summary_llm = summary_llm or retrieval_llm or llm
        self._reasoning_llm = reasoning_llm or retrieval_llm or llm
        # Recall-first: for a tool-calling agent the RECENT tool results (order
        # details, product lists) ARE the working data it must act on -- they are
        # not disposable. So the recency window is generous and keeps recent tool
        # bodies WHOLE; only OLDER turns get pushed to compressed memory. (An
        # earlier version truncated recent bodies to 500 chars and the agent then
        # complained "the order details were truncated" and looped hunting for the
        # data -- exactly the recall failure we must avoid.)
        self._recent_token_budget = (
            recent_token_budget if recent_token_budget is not None
            else max(int(self._config.context_budget * 0.7), 4000)
        )
        # Only truncate PATHOLOGICALLY large tool bodies (far bigger than any
        # single record the agent needs); normal results pass through whole.
        self._tool_body_char_cap = 6000

    def reset(self, wiki: str, first_user_obs: str):
        self.wiki = augment_wiki(wiki)
        self.sg = Syringe(protocol=TauBenchProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config, llm=self._llm,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=self._observe_label)
        self._last_user = first_user_obs
        # Raw threaded message list (after the system msg), kept for fidelity.
        self._history: List[Dict[str, Any]] = [
            {"role": "user", "content": first_user_obs}
        ]
        # HARNESS CONTRACT state (ENGINEERING.md -> "Harness contract"):
        # eager per-exchange ingestion; draw once per user turn; dose cached
        # until the next ingest; verbatim window frozen per turn and its
        # ingested exchanges excluded from the dose (dedup at read time).
        self._ingested = 0                 # history[:idx] are in memory
        self._exchange_spans: List[tuple] = []   # (start, end, [turn_ids])
        self._window_start = 0             # frozen at each user-turn start
        self._dose_text = ""               # cached; stale only after ingest
        self._needs_draw = False           # set by record_user
        self._pending_exchange = None      # (composed_input, t0) awaiting reply

    # -- message assembly --

    def messages(self):
        if self._needs_draw:
            # New user turn: freeze this turn's verbatim window boundary and
            # draw ONCE (memory just changed via record_user's eager ingest).
            self._window_start = self._recent_start()
            self._dose_text = self._draw_for_turn()
            self._needs_draw = False
        # Intra-turn agent steps reuse the cached dose: memory only changes
        # on ingest, so a re-draw between ingests is redundant by construction.

        sys = self.wiki
        if self._dose_text.strip():
            sys = (f"{self.wiki}\n\n# Earlier conversation (compressed memory)\n"
                   f"{self._dose_text}")
        recent = [self._compress_tool_body(m)
                  for m in self._history[self._window_start:]]
        composed = [{"role": "system", "content": sys}] + recent
        # Agent I/O trace, phase 1: tau-bench's lib calls the LLM between our
        # messages() and record_assistant(), so stash the composed input here
        # and emit the exchange when the response comes back.
        import time as _time
        self._pending_exchange = (
            "\n".join(f"[{m.get('role')}] {_msg_text(m)}" for m in composed),
            _time.time())
        return composed

    def _draw_for_turn(self) -> str:
        if not self.sg.turns:
            return ""
        # Exclude ingested exchanges the frozen window still shows verbatim.
        excluded: set = set()
        for start, end, turn_ids in self._exchange_spans:
            if end > self._window_start:
                excluded.update(turn_ids)
        dose = self.sg.draw(self._last_user, exclude_turn_ids=excluded or None)
        return dose.to_string()

    def _recent_start(self) -> int:
        """Index where the verbatim recent window begins (recall-first).

        Two principles for a tool-calling agent:
        1. NEVER strand the agent — always keep the live conversation tail.
        2. Keep the recent ACTION SKELETON intact so the agent knows what it
           has already done; only oversized ``tool`` bodies get compressed at
           render time (``_compress_tool_body``).

        Walk back from the end within the token budget; always keep from the
        last user message onward; snap forward to a user boundary so tool
        threading stays valid."""
        last_user = self._last_user_index()
        if last_user is None:
            return 0
        budget = self._recent_token_budget
        if budget <= 0:
            # Ablation: keep only the live tail from the last user message.
            return last_user
        used, start = 0, len(self._history)
        for i in range(len(self._history) - 1, -1, -1):
            msg = self._compress_tool_body(self._history[i])
            t = count_tokens(_msg_text(msg))
            if i >= last_user or used + t <= budget:
                start = i
                used += t
            else:
                break
        # snap forward to a user message so the API sees a valid thread head
        while start < last_user and self._history[start].get("role") != "user":
            start += 1
        return start

    def _compress_tool_body(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Truncate an oversized ``tool`` result body, preserving its head (which
        holds the key fields/ids the agent needs). assistant/user msgs untouched."""
        if msg.get("role") != "tool":
            return msg
        content = msg.get("content") or ""
        cap = self._tool_body_char_cap
        if len(content) <= cap:
            return msg
        compressed = content[:cap] + f"\n...[+{len(content) - cap} chars truncated]"
        out = dict(msg)
        out["content"] = compressed
        return out

    def _last_user_index(self):
        for i in range(len(self._history) - 1, -1, -1):
            if self._history[i].get("role") == "user":
                return i
        return None

    def _ingest_completed(self, upto: int):
        """EAGERLY ingest messages [self._ingested:upto) — the exchange(s) that
        completed when a new user message arrived. tau's ``_history`` is already
        OpenAI-shape dicts, so segment on user boundaries and inject each
        exchange; Syringe pairs chained tool calls with their results and
        activates the artifact tier (schema-driven). Records the span ->
        turn-id mapping used for window exclusion at draw time.

        Eager (not overflow-gated): memory must be COMPLETE at all times — the
        old lazy design left anything that never overflowed the window
        unretrievable, so recall metrics measured window luck, not memory."""
        from ...core.messages import split_into_exchanges, coerce_message

        start = self._ingested
        window = self._history[start:upto]
        if window:
            msgs = [coerce_message(m) for m in window]
            turn_ids: List[int] = []
            for exchange in split_into_exchanges(msgs):
                # Skip pure-assistant blocks (no user message, no tool step):
                # greetings/filler are not memory (see tau2 adapter for the
                # junk-turn-dominates-the-dose failure this prevents).
                if not exchange or not any(
                        m.role in ("user", "tool") for m in exchange):
                    continue
                node = self.sg.inject_messages(exchange)
                turn_ids.append(node.turn_id)
            if turn_ids:
                self._exchange_spans.append((start, upto, turn_ids))
        self._ingested = max(self._ingested, upto)

    # -- recording (append to the raw threaded history) --

    def record_assistant(self, message):
        self._history.append(message)
        # Agent I/O trace, phase 2: pair the response with the stashed input.
        pending = getattr(self, "_pending_exchange", None)
        if pending is not None:
            from ...observability import emit_agent_exchange
            emit_agent_exchange("taubench", pending[0], _msg_text(message),
                                started_at=pending[1])
            self._pending_exchange = None

    def record_tool_result(self, tool_name, tool_call_id, args, content):
        self._history.append({
            "role": "tool", "tool_call_id": tool_call_id,
            "name": tool_name, "content": content,
        })

    def record_user(self, content):
        # A new user message marks the PREVIOUS exchange complete -> ingest it
        # now (eager), then schedule this turn's single draw for the next
        # messages() call.
        self._ingest_completed(len(self._history))
        self._last_user = content
        self._history.append({"role": "user", "content": content})
        self._needs_draw = True


def _msg_text(msg: Dict[str, Any]) -> str:
    parts = [msg.get("content") or ""]
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        parts.append(f"{fn.get('name', '')}({fn.get('arguments', '')})")
    return " ".join(parts)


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
                 max_steps: int = 30, reasoning_effort: Optional[str] = "disable"):
        self.model = model
        self.provider = provider
        self.tools_info = tools_info
        self.ctx = context_manager
        self.temperature = temperature
        self.max_steps = max_steps
        # Thinking/reasoning control for thinking models (e.g. gemini-3.x). litellm
        # maps reasoning_effort to provider thinking budgets; "disable" turns it
        # off for decisive, cheap tool-calling. None leaves provider defaults.
        self.reasoning_effort = reasoning_effort

    def _complete(self, completion, messages):
        """Call litellm with retries. Falls back by dropping reasoning_effort,
        then retries transient errors with backoff. Returns None on hard failure.
        """
        import time

        for attempt in range(4):
            kwargs = dict(messages=messages, model=self.model,
                          custom_llm_provider=self.provider,
                          tools=self.tools_info, temperature=self.temperature)
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            try:
                return completion(**kwargs)
            except Exception as e:
                msg = str(e).lower()
                # If the model rejects reasoning_effort, drop it and retry now.
                if self.reasoning_effort and "reasoning" in msg:
                    self.reasoning_effort = None
                    continue
                # Transient errors -> backoff and retry.
                if attempt < 3 and any(k in msg for k in
                                       ("rate", "429", "timeout", "500", "503",
                                        "overloaded", "unavailable", "internal")):
                    time.sleep(2 ** attempt)
                    continue
                self._last_error = str(e)[:200]
                return None
        return None

    def solve(self, env, task_index: int) -> TauTrace:
        from litellm import completion

        reset = env.reset(task_index=task_index)
        self.ctx.reset(env.wiki, reset.observation)
        trace = TauTrace()
        self._last_error = None

        for _ in range(self.max_steps):
            messages = self.ctx.messages()
            trace.prompt_tokens.append(
                count_tokens("\n".join(m.get("content") or "" for m in messages))
            )
            res = self._complete(completion, messages)
            if res is None:
                trace.error = self._last_error or "completion failed after retries"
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
