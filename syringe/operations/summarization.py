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

    def turn_summary(self, user_query: str, tool_calls: List[ToolCallRecord], agent_response: str) -> str:
        tools = ", ".join(f"{tc.tool_name}({tc.result_summary})" for tc in tool_calls)
        prompt = (
            "Summarize this interaction in 1-2 concise sentences. "
            "Preserve specific data references (table names, column names, numbers, IDs).\n\n"
            f"User asked: {user_query}\n"
            f"Tools used: {tools}\n"
            f"Response: {agent_response[:300]}\n\nSummary:"
        )
        return self.llm.generate(prompt, max_tokens=100)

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
