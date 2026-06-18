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


def _lc_text(m) -> str:
    """Plain text of a LangChain message (handles Gemini-3 content-block lists)."""
    c = getattr(m, "content", m)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for blk in c:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(blk.get("text", ""))
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts)
    return str(c)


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

    def summarize_to_text(self, messages: List[Any]) -> str:
        """Run LangMem over ``messages`` and flatten the result to a plain-text
        context block. This is the harness-agnostic entry point: a harness whose
        history is NOT a chat stream (CoSQL triples, AppWorld REPL steps) maps its
        turns to {role, content} dicts and gets back the compressed context as a
        string, exactly like every other baseline's ``context()``."""
        out = self.summarize(messages)
        lines = []
        for m in out:
            txt = _lc_text(m)
            if txt.strip():
                lines.append(txt)
        return "\n\n".join(lines)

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

# The ReSum context-summarization prompt, verbatim from the paper (Wu et al.,
# 2026, ReSum, Appendix C). We keep it faithful so the baseline is the *actual*
# ReSum mechanism, not a generic running summary. The paper deliberately does NOT
# ask the tool to list info gaps or action plans (relying on emergent behaviour);
# we preserve that choice.
RESUM_SUMMARY_PROMPT = """You are an expert at analyzing conversation history and extracting relevant information. Your task is to thoroughly evaluate the conversation history and current question to provide a comprehensive summary that will help answer the question.

Task Guidelines:
1. Information Analysis
   - Carefully analyze the conversation history to identify truly useful information.
   - Focus on information that directly contributes to answering the question.
   - Do NOT make assumptions, guesses, or inferences beyond what is explicitly stated in the conversation.
   - If information is missing or unclear, do NOT include it in your summary.
2. Summary Requirements
   - Extract only the most relevant information that is explicitly present in the conversation.
   - Synthesize information from multiple exchanges when relevant. Only include information that is certain and clearly stated in the conversation.
   - Do NOT output or mention any information that is uncertain, insufficient, or cannot be confirmed from the conversation.
3. Output Format Your response should be structured as follows:
<summary>
- Essential Information: [Organize the relevant and certain information from the conversation history that helps address the question.]
</summary>

Strictly avoid fabricating, inferring, or exaggerating any information not present in the conversation. Only output information that is certain and explicitly stated.

Question {question}
Conversation {conversation}
Please generate a comprehensive and useful summary."""


class ReSumSummarizer:
    """ReSum baseline (Wu et al., 2026), faithful to the paper.

    ReSum is NOT a per-turn running summary. It mirrors ReAct (append-all) until a
    *trigger* fires (the paper triggers when the history approaches the context
    limit), then invokes a summary tool over the ENTIRE accumulated history to
    produce a goal-oriented ``<summary>`` of essential evidence, and HARD-RESETS
    the working state to ``q' = (q, s)`` — original query + summary. Exploration
    then resumes ReAct-style from that compressed state (Algorithm 1).

    Two faithfulness points vs. a generic running summary:
      * The summary is recomputed FRESH from the full history at each trigger
        (``summarize(question, history)``), not incrementally folded each turn.
      * There is NO verbatim-recent window — that is the paper's separate *Recent
        History* baseline, not ReSum. The agent re-explores from ``(q, s)``.

    ``_strip_tags`` removes the ``<summary>`` wrapper for embedding into a prompt.
    """

    def __init__(self, llm, max_summary_tokens: int = 512):
        self.llm = llm
        self.max_summary_tokens = max_summary_tokens

    def summarize(self, question: str, conversation: str) -> str:
        """Summarize the full accumulated history into goal-oriented essential
        evidence (the ReSum summary tool π_sum over H_t)."""
        prompt = RESUM_SUMMARY_PROMPT.format(question=question, conversation=conversation)
        try:
            text = self.llm.generate(prompt, max_tokens=self.max_summary_tokens)
        except Exception:
            # On LLM error, degrade to a truncated transcript rather than crash.
            return conversation[: self.max_summary_tokens * 4]
        return self._strip_tags(text)

    @staticmethod
    def _strip_tags(text: str) -> str:
        t = (text or "").strip()
        for open_t, close_t in (("<summary>", "</summary>"),):
            if open_t in t:
                t = t.split(open_t, 1)[1]
            if close_t in t:
                t = t.split(close_t, 1)[0]
        return t.strip()


# --------------------------------------------------------------------------- #
# LlamaIndex Memory (real package)
# --------------------------------------------------------------------------- #

def llamaindex_available() -> bool:
    try:
        import llama_index.core  # noqa: F401
        from llama_index.llms.google_genai import GoogleGenAI  # noqa: F401
        return True
    except Exception:
        return False


class LlamaIndexMemory:
    """Wraps the REAL LlamaIndex ``Memory`` as a harness-agnostic working memory.

    LlamaIndex Memory is the closest external system to Syringe: an *in-session,
    system-controlled* token-limited FIFO chat buffer that flushes overflow into
    priority-ranked long-term blocks. We expose it behind the same simple surface
    every other baseline uses — feed it ``{role, content}`` turns, ask for the
    assembled context string — so it drops into each harness's ContextManager.

    Two block configs (the paper-relevant ones), selected by ``block_mode``:
      - ``"facts"``  : FIFO buffer + ``FactExtractionMemoryBlock`` (LLM extracts
        durable facts from evicted turns). No vector store, fully in-process.
      - ``"vector"`` : FIFO buffer + ``VectorMemoryBlock`` backed by an EMBEDDED
        Chroma store (``chromadb.EphemeralClient`` — in-process, NO server). The
        in-memory ``SimpleVectorStore`` cannot back this block (its ``stores_text``
        is hardwired False), so embedded Chroma is the in-process path.

    Neither block represents tool outputs as first-class — that is the gap Syringe
    fills, and exactly what this baseline is here to make measurable.
    """

    def __init__(self, llm_model: str = "gemini-2.5-flash",
                 embed_model: str = "gemini-embedding-001",
                 token_limit: int = 4000, chat_history_token_ratio: float = 0.7,
                 block_mode: str = "facts", max_facts: int = 50,
                 session_id: str = "syringe_baseline"):
        from llama_index.core.memory import (
            Memory, FactExtractionMemoryBlock, VectorMemoryBlock)
        from llama_index.llms.google_genai import GoogleGenAI

        if block_mode not in ("facts", "vector"):
            raise ValueError("block_mode must be 'facts' or 'vector'")
        self.block_mode = block_mode
        llm = GoogleGenAI(model=llm_model)

        if block_mode == "facts":
            blocks = [FactExtractionMemoryBlock(
                name="extracted_facts", llm=llm, max_facts=max_facts, priority=0)]
        else:
            import chromadb
            from llama_index.vector_stores.chroma import ChromaVectorStore
            from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
            # Embedded Chroma — in-process, no server. Unique collection name per
            # instance so concurrent sessions don't cross-contaminate.
            client = chromadb.EphemeralClient()
            coll = client.get_or_create_collection(f"{session_id}_{uuid.uuid4().hex[:8]}")
            blocks = [VectorMemoryBlock(
                name="vector_memory", vector_store=ChromaVectorStore(chroma_collection=coll),
                embed_model=GoogleGenAIEmbedding(model_name=embed_model), priority=0)]

        self._memory = Memory.from_defaults(
            session_id=session_id, token_limit=token_limit,
            chat_history_token_ratio=chat_history_token_ratio, memory_blocks=blocks)

    def add_turns(self, messages: List[Dict[str, Any]]) -> None:
        """Insert ``{role, content}`` turns (overflow flushes into the blocks)."""
        from llama_index.core.llms import ChatMessage
        lc = [ChatMessage(role=m.get("role", "user"), content=m.get("content") or "")
              for m in messages if (m.get("content") or "").strip()]
        if lc:
            self._run(self._memory.aput_messages(lc))

    def context(self) -> str:
        """The assembled memory (FIFO recent + long-term blocks) as a string."""
        assembled = self._run(self._memory.aget())
        parts = []
        for m in assembled:
            c = getattr(m, "content", "")
            txt = c if isinstance(c, str) else str(c)
            if txt.strip():
                parts.append(f"{getattr(m, 'role', 'user')}: {txt}")
        return "\n\n".join(parts)

    @staticmethod
    def _run(coro):
        """Drive LlamaIndex's async API from our sync ContextManager interface.
        Uses a private loop so it is safe whether or not one is already running."""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            return asyncio.run(coro)
        # Already inside a loop (e.g. a notebook): run on a fresh loop in a thread.
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, coro).result()


# --------------------------------------------------------------------------- #
# Mem0 (real package)
# --------------------------------------------------------------------------- #

def mem0_available() -> bool:
    try:
        import mem0  # noqa: F401
        return True
    except Exception:
        return False


class Mem0Memory:
    """Wraps the REAL Mem0 (``mem0ai``) as an in-session working memory.

    Mem0 is the *structured store + retrieve* philosophy: ``add()`` runs an LLM
    **fact-extraction** step that distills each turn into natural-language facts,
    embeds them, and stores them in a vector DB; ``search()`` retrieves the
    top-relevant facts. We scope to a single session via ``run_id`` (Mem0's
    within-session layer) and run **fully local** — Gemini LLM + Gemini embedder +
    an in-memory Qdrant store (``on_disk=False``), no hosted mem0.ai key.

    Crucially, Mem0 stores **paraphrased facts, not raw tool outputs** — e.g.
    "order W1001 shipped $25, 4 items" becomes "Order W1001, valued at $25 and
    containing 4 items, has been shipped." That lossy text distillation (it even
    labels "working memory (tool outputs)" as a category yet still fact-extracts
    it) is exactly the gap Syringe's artifact tier fills. This baseline makes that
    measurable.

    Recall-first: ``context()`` returns the session's stored facts, optionally
    ranked by a query (``search``) but defaulting to the full set (``get_all``),
    so the agent — which assembles its own prompt — sees what it needs.
    """

    # gemini-embedding-001 default output dim; the vector store must match it.
    _EMBED_DIMS = 768

    def __init__(self, llm_model: str = "gemini-2.5-flash",
                 embed_model: str = "models/gemini-embedding-001",
                 session_id: str = "syringe_baseline", top_k: int = 20,
                 query_mode: bool = False):
        from mem0 import Memory
        from qdrant_client import QdrantClient

        self._session = f"{session_id}_{uuid.uuid4().hex[:8]}"  # isolate sessions
        # Mem0's local Qdrant otherwise defaults every instance to a shared on-disk
        # path (~/.mem0, /tmp/qdrant) and collides on the file lock when >1 session
        # runs in a process. Passing our OWN in-memory client (location=":memory:")
        # bypasses all path logic -> truly in-process, isolated, no server.
        self._qdrant_client = QdrantClient(location=":memory:")
        self._top_k = top_k
        # query_mode=False -> recall-first: return ALL session facts (get_all).
        # query_mode=True  -> rank by the current query (search), Mem0's intended
        # retrieval; useful as a precision-leaning variant.
        self._query_mode = query_mode
        cfg = {
            "llm": {"provider": "gemini", "config": {"model": llm_model}},
            "embedder": {"provider": "gemini",
                         "config": {"model": embed_model,
                                    "embedding_dims": self._EMBED_DIMS}},
            "vector_store": {"provider": "qdrant",
                             "config": {"client": self._qdrant_client,
                                        "collection_name": self._session,
                                        "embedding_model_dims": self._EMBED_DIMS}},
        }
        self._mem = Memory.from_config(cfg)

    def add_turns(self, messages: List[Dict[str, Any]]) -> None:
        """Fact-extract + store the turns (Mem0's ``add`` over a run/session)."""
        lc = [{"role": m.get("role", "user"), "content": m.get("content") or ""}
              for m in messages if (m.get("content") or "").strip()]
        if lc:
            self._mem.add(lc, run_id=self._session)

    def context(self, query: Optional[str] = None) -> str:
        """Assembled memory as a string: the session's stored facts (recall-first
        ``get_all``), or query-ranked facts when ``query_mode`` and a query given."""
        try:
            if self._query_mode and query:
                res = self._mem.search(query, filters={"run_id": self._session},
                                       limit=self._top_k)
            else:
                res = self._mem.get_all(filters={"run_id": self._session},
                                        limit=self._top_k)
        except Exception:
            return ""
        items = res.get("results", res) if isinstance(res, dict) else res
        facts = []
        for it in (items or []):
            txt = it.get("memory") if isinstance(it, dict) else str(it)
            if txt and txt.strip():
                facts.append(f"- {txt.strip()}")
        return "\n".join(facts)
