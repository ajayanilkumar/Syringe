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

    def update_cluster_summary(self, cluster: TopicCluster, new_turn: TurnNode) -> str:
        prompt = (
            "Update this topic summary to include the new interaction. "
            "Keep specific data references (table names, columns, row counts, key numbers). "
            "Keep it concise (3-5 sentences max).\n\n"
            f"Current summary: {cluster.summary or '(no previous summary)'}\n"
            f"New turn (Turn {new_turn.turn_id}): {new_turn.turn_summary}\n\nUpdated summary:"
        )
        return self.llm.generate(prompt, max_tokens=200)

    def regenerate_cluster_summary(self, cluster: TopicCluster, turns: List[TurnNode]) -> str:
        joined = "\n".join(f"Turn {t.turn_id}: {t.turn_summary}" for t in turns)
        prompt = (
            "Write a concise 3-5 sentence summary of this topic, preserving specific "
            "data references (tables, columns, row counts, key numbers).\n\n"
            f"{joined}\n\nSummary:"
        )
        return self.llm.generate(prompt, max_tokens=200)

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
