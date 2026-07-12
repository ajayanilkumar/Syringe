"""LLM-backed summary generation for turns and clusters."""
from __future__ import annotations

import re
from typing import List

from ..core.config import SyringeConfig
from ..core.types import ToolCallRecord, TopicCluster, TurnNode
from ..llm.base import LLMInterface

_STOPWORDS = {"the", "a", "an", "of", "to", "and", "for", "with", "me", "show",
              "please", "from", "this", "that", "now", "load", "get"}


class Summarizer:
    def __init__(self, llm: LLMInterface, config: SyringeConfig):
        self.llm = llm
        self.config = config

    def turn_summary(self, user_query: str, tool_calls: List[ToolCallRecord],
                     agent_response: str, messages=None) -> str:
        # Message path (preferred): render the whole exchange — handles chained
        # tool calls / multiple assistant steps richly, via the single renderer.
        if messages:
            from ..core.messages import render_exchange
            body = render_exchange(messages, max_chars=600, include_tool_output=True)
        else:
            # Legacy path: build the prompt from ONLY the fields that exist.
            # Tool-agent turns have tools+response; conversational turns have
            # neither — including empty "Tools used:"/"Response:" lines makes the
            # LLM reply "please provide the content...", poisoning the router/gate
            # that read this summary. Conditional scaffolding keeps it task-agnostic.
            tools = ", ".join(f"{tc.tool_name}({tc.result_summary})" for tc in tool_calls)
            resp = (agent_response or "").strip()
            lines = [f"Utterance: {user_query}"]
            if tools:
                lines.append(f"Tools used: {tools}")
            if resp:
                lines.append(f"Response: {resp[:300]}")
            body = "\n".join(lines)
        prompt = (
            "Summarize this interaction in 1-2 concise sentences, capturing the key "
            "facts stated (who/what/when, names, numbers, IDs, table/column names). "
            "PRESERVE any time expressions exactly as stated — both absolute dates "
            "AND relative ones like 'yesterday', 'last week', 'two years ago', "
            "'this morning'. Never drop or generalize a time reference (e.g. keep "
            "'went yesterday', do not rewrite it as 'went'); downstream answers "
            "resolve these against the turn's date. "
            "Write the summary directly; do not ask for more content.\n\n"
            f"{body}\n\nSummary:"
        )
        out = (self.llm.generate(prompt, max_tokens=100) or "").strip()
        # Last-resort guard: if the model still degenerates into a meta-reply,
        # fall back to the raw utterance (always better than "please provide...").
        low = out.lower()
        if not out or "provide the content" in low or low.startswith("please provide"):
            return user_query[:200]
        return out

    # Structured Stage B (cluster summaries): the LLM fills a schema (topic /
    # state / entities / key_data / open_threads) which we render to one compact
    # paragraph. Free-prose summaries drifted into meta-commentary ("no concrete
    # data references were provided, so there is nothing to summarize") and led
    # with error minutiae instead of thread state — the router routes on these,
    # so that noise directly costs recall.
    _CLUSTER_RULES = (
        "Describe the THREAD, not individual messages: what it is about, where it "
        "stands now, and what specific data it has produced. Preserve concrete "
        "values (names, numbers, dates, IDs, table/column names) verbatim in "
        "key_data. Leave a field EMPTY if it does not apply — NEVER write that "
        "information is absent or missing. Do not narrate errors unless the error "
        "is the thread's current state."
    )

    def update_cluster_summary(self, cluster: TopicCluster, new_turn: TurnNode) -> str:
        prompt = (
            f"Update this topic-thread summary to include the new interaction.\n"
            f"{self._CLUSTER_RULES}\n\n"
            f"Current summary: {cluster.summary or '(no previous summary)'}\n"
            f"New turn (Turn {new_turn.turn_id}): {new_turn.turn_summary}"
        )
        return self._structured_cluster_summary(prompt, fallback=cluster.summary or "")

    def regenerate_cluster_summary(self, cluster: TopicCluster, turns: List[TurnNode]) -> str:
        joined = "\n".join(f"Turn {t.turn_id}: {t.turn_summary}" for t in turns)
        prompt = (
            f"Summarize this topic thread from its turns.\n"
            f"{self._CLUSTER_RULES}\n\n{joined}"
        )
        return self._structured_cluster_summary(prompt, fallback=cluster.summary or "")

    def _structured_cluster_summary(self, prompt: str, fallback: str) -> str:
        """One structured call -> rendered paragraph; degrades to the previous
        summary (never a meta-reply) if the model/schema call fails."""
        from ..schemas import ClusterSummary
        try:
            out = self.llm.generate_structured(prompt, ClusterSummary, max_tokens=400)
            rendered = out.render().strip()
            return rendered if rendered else fallback
        except Exception:
            return fallback

    def cluster_label(self, text: str) -> str:
        """Cheap 2-5 word label via keyword extraction (no LLM call needed)."""
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower())
        keywords = [w for w in words if w not in _STOPWORDS and len(w) > 2]
        if not keywords:
            return "Topic"
        seen = []
        for w in keywords:
            if w not in seen:
                seen.append(w)
            if len(seen) == 4:
                break
        return " ".join(w.capitalize() for w in seen)
