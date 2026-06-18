"""Short-term memory baselines for comparison against Syringe.

Implements the in-session memory baselines named in the strategy doc:
- LangMem (the REAL ``langmem.short_term.summarize_messages`` — running summary +
  verbatim recent messages, the canonical short-term-memory mechanism).
- ReSum (recursive summarization of the full history).
- Window+Summary is already in eval/baselines.py for ToolTurnBench; the
  per-harness context managers below provide it where needed.

These are deliberately model-agnostic helpers; each benchmark's agent wraps them
in its own ContextManager (tau-bench is message-native and the cleanest fit).

A-Mem (cross-session, ChromaDB) and HiAgent (subgoal-structured) are DEFERRED:
they target the cross-session / subgoal quadrant Syringe explicitly is not, and
pull heavy deps. Cited as related work; built later if needed.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# LangMem (real package)
# --------------------------------------------------------------------------- #

def langmem_available() -> bool:
    try:
        import langmem.short_term  # noqa: F401
        import langchain_google_genai  # noqa: F401
        return True
    except Exception:
        return False


def _summary_text(running_summary) -> str:
    """Extract plain text from a langmem RunningSummary (its .summary may be a
    string or a list of content blocks, e.g. Gemini-3 thinking output)."""
    if running_summary is None:
        return ""
    s = running_summary.summary
    if isinstance(s, str):
        return s
    if isinstance(s, list):
        parts = []
        for blk in s:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(blk.get("text", ""))
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts)
    return str(s)


class LangMemSummarizer:
    """Wraps the real langmem ``summarize_messages`` with a running summary.

    Feed it LangChain-style messages (dicts with role/content are converted);
    it returns ``[summary_message] + recent_verbatim`` once the history exceeds
    ``max_tokens_before_summary``. Stateful across calls via a running summary.
    """

    def __init__(self, model_name: str = "gemini-3.1-flash-lite",
                 max_tokens: int = 3000, max_tokens_before_summary: Optional[int] = None,
                 max_summary_tokens: Optional[int] = None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model = ChatGoogleGenerativeAI(model=model_name)
        self.max_tokens = max_tokens
        self.max_tokens_before_summary = max_tokens_before_summary or max_tokens
        # langmem requires max_summary_tokens < max_tokens.
        self.max_summary_tokens = (max_summary_tokens
                                   if max_summary_tokens is not None
                                   else min(512, max(64, max_tokens // 3)))
        self.running_summary = None

    def summarize(self, messages: List[Any]) -> List[Any]:
        """``messages`` may be LangChain messages or {role, content} dicts.
        Returns the (possibly summarized) LangChain message list."""
        from langmem.short_term import summarize_messages
        lc = [self._to_lc(m) for m in messages]
        res = summarize_messages(
            lc, running_summary=self.running_summary, model=self.model,
            max_tokens=self.max_tokens,
            max_tokens_before_summary=self.max_tokens_before_summary,
            max_summary_tokens=self.max_summary_tokens)
        self.running_summary = res.running_summary
        return res.messages

    def summary_text(self) -> str:
        return _summary_text(self.running_summary)

    @staticmethod
    def _to_lc(m):
        # already a LangChain message?
        if hasattr(m, "type") and hasattr(m, "content"):
            if not getattr(m, "id", None):
                m.id = str(uuid.uuid4())
            return m
        from langchain_core.messages import (
            AIMessage, HumanMessage, SystemMessage, ToolMessage)
        role = m.get("role", "user")
        content = m.get("content") or ""
        mid = str(uuid.uuid4())
        if role == "assistant":
            return AIMessage(content=content, id=mid,
                             tool_calls=m.get("tool_calls") or [])
        if role == "system":
            return SystemMessage(content=content, id=mid)
        if role == "tool":
            return ToolMessage(content=content, id=mid,
                               tool_call_id=m.get("tool_call_id", mid))
        return HumanMessage(content=content, id=mid)


# --------------------------------------------------------------------------- #
# ReSum (recursive summarization)
# --------------------------------------------------------------------------- #

class ReSumSummarizer:
    """Recursive summarization (ReSum baseline): maintain ONE rolling summary of
    the entire history (no verbatim recent window). Each new chunk is folded into
    the running summary via the LLM. No artifact awareness — by design, this is
    the lossy-summarization baseline.
    """

    def __init__(self, llm, summarize_every: int = 1, max_summary_tokens: int = 400):
        self.llm = llm
        self.summary = ""
        self.summarize_every = summarize_every
        self.max_summary_tokens = max_summary_tokens
        self._pending: List[str] = []

    def add(self, text: str):
        self._pending.append(text)
        if len(self._pending) >= self.summarize_every:
            self._fold()

    def _fold(self):
        if not self._pending:
            return
        new = "\n".join(self._pending)
        self._pending = []
        prompt = (
            "Recursively update the running summary of a tool-using session to "
            "include the new turns. Preserve specific data references (ids, "
            "values, table/field names, queries). Keep it concise.\n\n"
            f"Running summary:\n{self.summary or '(none yet)'}\n\n"
            f"New turns:\n{new}\n\nUpdated summary:")
        try:
            self.summary = self.llm.generate(prompt, max_tokens=self.max_summary_tokens)
        except Exception:
            # fall back to concatenation if the LLM errors
            self.summary = (self.summary + "\n" + new)[:self.max_summary_tokens * 4]

    def context(self) -> str:
        self._fold()
        return self.summary
