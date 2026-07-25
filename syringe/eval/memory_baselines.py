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

import os
import uuid
from typing import Any, Dict, List, Optional


_VALID_ROLES = {"user", "assistant", "system", "tool"}


def _norm_msg_role(role: str) -> str:
    """Coerce an arbitrary role/speaker to a valid chat role. Real datasets
    (e.g. LoCoMo) use speaker NAMES as roles ("Caroline"), which message-native
    backends (LlamaIndex ChatMessage, LangChain) reject. Map anything unknown to
    'user' so the speaker is preserved in content, not the (invalid) role slot."""
    r = (role or "user").lower()
    if r in _VALID_ROLES:
        return r
    if r in ("ai", "bot", "model", "chatbot"):
        return "assistant"
    return "user"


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
        # Provider by model-name prefix: gpt-* -> OpenAI (honors OPENAI_BASE_URL,
        # so a Colab vLLM endpoint works too); anything else -> Gemini (legacy).
        if model_name.startswith("gpt"):
            from langchain_openai import ChatOpenAI
            self.model = ChatOpenAI(model=model_name)
        else:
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
            # LangChain wants {name, args, id} tool calls; tool-calling
            # harnesses (tau-bench) carry OpenAI-shape entries with a nested
            # "function" key — convert, parsing arguments JSON when present.
            tool_calls = []
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                if "function" in tc:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            import json as _json
                            raw_args = _json.loads(raw_args or "{}")
                        except Exception:
                            raw_args = {"_raw": raw_args}
                    tool_calls.append({"name": fn.get("name") or "",
                                       "args": raw_args or {},
                                       "id": tc.get("id") or str(uuid.uuid4())})
                else:  # already langchain-shaped
                    tool_calls.append({"name": tc.get("name") or "",
                                       "args": tc.get("args") or {},
                                       "id": tc.get("id") or str(uuid.uuid4())})
            return AIMessage(content=content, id=mid, tool_calls=tool_calls)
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

        if block_mode not in ("facts", "vector"):
            raise ValueError("block_mode must be 'facts' or 'vector'")
        self.block_mode = block_mode
        # Provider by model-name prefix: gpt-* -> OpenAI; else Gemini (legacy
        # default). Unlike langchain's ChatOpenAI, LIOpenAI does NOT read
        # OPENAI_BASE_URL from the environment on its own (confirmed live: it
        # silently falls back to the real OpenAI API and 401s on a fake local
        # key) -- api_base must be passed explicitly for a Colab vLLM
        # endpoint or a local llama.cpp server to actually be used.
        if llm_model.startswith("gpt"):
            import os as _os
            from llama_index.llms.openai import OpenAI as LIOpenAI
            kw = {}
            base = _os.getenv("OPENAI_BASE_URL")
            if base:
                kw["api_base"] = base
            llm = LIOpenAI(model=llm_model, **kw)
        else:
            from llama_index.llms.google_genai import GoogleGenAI
            llm = GoogleGenAI(model=llm_model)

        if block_mode == "facts":
            blocks = [FactExtractionMemoryBlock(
                name="extracted_facts", llm=llm, max_facts=max_facts, priority=0)]
        else:
            import chromadb
            from llama_index.vector_stores.chroma import ChromaVectorStore
            # Embedder follows the LLM's provider (gpt-* -> OpenAI embeddings).
            if llm_model.startswith("gpt"):
                from llama_index.embeddings.openai import OpenAIEmbedding
                embedder = OpenAIEmbedding(model="text-embedding-3-small")
            else:
                from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
                embedder = GoogleGenAIEmbedding(model_name=embed_model)
            # Embedded Chroma — in-process, no server. Unique collection name per
            # instance so concurrent sessions don't cross-contaminate.
            client = chromadb.EphemeralClient()
            coll = client.get_or_create_collection(f"{session_id}_{uuid.uuid4().hex[:8]}")
            blocks = [VectorMemoryBlock(
                name="vector_memory", vector_store=ChromaVectorStore(chroma_collection=coll),
                embed_model=embedder, priority=0)]

        self._memory = Memory.from_defaults(
            session_id=session_id, token_limit=token_limit,
            chat_history_token_ratio=chat_history_token_ratio, memory_blocks=blocks)

    def add_turns(self, messages: List[Dict[str, Any]]) -> None:
        """Insert ``{role, content}`` turns (overflow flushes into the blocks)."""
        from llama_index.core.llms import ChatMessage
        lc = [ChatMessage(role=_norm_msg_role(m.get("role", "user")),
                          content=m.get("content") or "")
              for m in messages if (m.get("content") or "").strip()]
        if not lc:
            return
        try:
            self._run(self._memory.aput_messages(lc))
        except Exception as e:
            # best-effort: an internal empty-Part embed error on a flush should not
            # crash the sample (same Gemini-embedder quirk Mem0 hits).
            if "empty part" in str(e).lower():
                return
            raise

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

    def __init__(self, llm_model: str = "gemini-3.5-flash",
                 embed_model: str = "models/gemini-embedding-001",
                 session_id: str = "syringe_baseline", top_k: int = 20,
                 query_mode: bool = False, backend: str = "gemini",
                 local_gguf: str = "models/gemma-4-e4b-it-qat-q4_0.gguf",
                 local_embed: str = "models/bge-large-en-v1.5"):
        """``backend``: 'gemini' (default, API) or 'local' (fully offline).

        In 'local' mode mem0's fact-extraction LLM runs against a llama.cpp
        OpenAI-compatible server serving ``local_gguf`` (Gemma), and its embedder
        is the local ``local_embed`` SentenceTransformer (bge-large) — no API key,
        no quota, consistent with a fully-local Syringe run."""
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

        if backend == "local":
            from ..utils.model_cache import resolve_gguf_path
            from ..utils.llama_server import get_llama_server
            from sentence_transformers import SentenceTransformer
            # mem0's own fact-extraction prompt (running summary + recent
            # turns + up to 2000 completion tokens) can exceed
            # get_llama_server's 8192 default (seen live: 10210 tokens
            # requested -> context_length_exceeded). Same env var
            # run_convmem_local.py already uses for the main gguf LLM, so
            # one knob controls both instead of silently disagreeing.
            n_ctx = int(os.getenv("SYRINGE_GGUF_N_CTX", "8192"))
            srv = get_llama_server(resolve_gguf_path(local_gguf), n_ctx=n_ctx)
            # CPU, not GPU: this embedder is small and embeddings are cheap, but
            # by the time mem0 is instantiated the GPU may already be holding the
            # gguf LLM plus residue from earlier framework conditions in the same
            # process (nothing frees CUDA memory between conditions) -- confirmed
            # via a live OOM here (CUDA OOM loading this exact SentenceTransformer,
            # ~39GB GPU essentially full from prior conditions). Loading on CPU
            # sidesteps the contention entirely.
            dims = SentenceTransformer(local_embed, device="cpu").get_sentence_embedding_dimension()
            cfg = {
                "llm": {"provider": "openai",
                        "config": {"model": "gemma-local",
                                   "openai_base_url": srv.base_url,
                                   "api_key": "sk-local"}},
                "embedder": {"provider": "huggingface",
                             "config": {"model": local_embed,
                                        "embedding_dims": dims,
                                        "model_kwargs": {"device": "cpu"}}},
                "vector_store": {"provider": "qdrant",
                                 "config": {"client": self._qdrant_client,
                                            "collection_name": self._session,
                                            "embedding_model_dims": dims}},
            }
        elif backend == "openai" or llm_model.startswith("gpt"):
            # OpenAI (or any OPENAI_BASE_URL-compatible endpoint, e.g. Colab
            # vLLM). text-embedding-3-small = 1536 dims.
            import os as _os
            oa_dims = 1536
            llm_cfg = {"model": llm_model if llm_model.startswith("gpt")
                       else "gpt-5.4-nano"}
            base = _os.getenv("OPENAI_BASE_URL")
            if base:
                llm_cfg["openai_base_url"] = base
            cfg = {
                "llm": {"provider": "openai", "config": llm_cfg},
                "embedder": {"provider": "openai",
                             "config": {"model": "text-embedding-3-small",
                                        "embedding_dims": oa_dims}},
                "vector_store": {"provider": "qdrant",
                                 "config": {"client": self._qdrant_client,
                                            "collection_name": self._session,
                                            "embedding_model_dims": oa_dims}},
            }
        else:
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
        """Fact-extract + store the turns (Mem0's ``add`` over a run/session).

        Mem0's internal fact-extraction can occasionally emit an empty string that
        its embedder then rejects ("content contains an empty Part"). That is a
        Mem0-internal artifact, not our input (we filter empties); a single
        unstoreable turn must not crash the whole sample, so we treat ``add`` as
        best-effort and swallow that specific embed error.
        """
        # Mem0's parse_messages only reads user/assistant entries — tool and
        # system roles are silently dropped, and a batch that parses to
        # nothing embeds an empty string (OpenAI 400: "input cannot be an
        # empty string"). Represent tool results as user-visible text so the
        # fact extractor actually sees them, and skip system entries.
        lc = []
        for m in messages:
            content = (m.get("content") or "").strip()
            if not content:
                continue
            role = _norm_msg_role(m.get("role", "user"))
            if role == "system":
                continue
            if role == "tool":
                role, content = "user", f"[tool result] {content}"
            lc.append({"role": role, "content": content})
        if not lc:
            return
        try:
            self._mem.add(lc, run_id=self._session)
        except Exception as e:
            msg = str(e).lower()
            if ("empty part" in msg or "empty content" in msg
                    or "empty string" in msg or "invalid_argument" in msg):
                return  # best-effort: drop this turn's memory, keep going
            raise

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


# --------------------------------------------------------------------------- #
# Zep / Graphiti (real package, embedded Kuzu)
# --------------------------------------------------------------------------- #

def _parse_conv_date(date):
    """Parse a conversation-turn date string into a tz-aware datetime for
    Graphiti's ``reference_time``. Returns None if ``date`` is empty/unparseable
    (caller falls back to now()).

    Handles LoCoMo's ``'1:56 pm on 8 May, 2023'``, LongMemEval's
    ``'2023/05/20 (Sat) 02:21'`` (the ``(Sat)`` weekday is stripped first), and
    common ISO/date-only variants. zep is the only baseline with a first-class
    temporal field, so getting this right is what its temporal-reasoning score
    depends on -- a format that falls through to None silently reverts zep to
    ingestion-wall-clock, the exact bug this exists to prevent."""
    if not date or not str(date).strip():
        return None
    import re
    from datetime import datetime, timezone
    s = str(date).strip()
    # LongMemEval embeds a weekday in parens ("2023/05/20 (Sat) 02:21") that
    # strptime can't match -- drop it (and collapse the doubled space).
    s = re.sub(r"\s*\([A-Za-z]{3}\)\s*", " ", s).strip()
    fmts = [
        "%I:%M %p on %d %B, %Y",   # LoCoMo: "1:56 pm on 8 May, 2023"
        "%I:%M %p on %d %b, %Y",   # abbreviated month
        "%Y/%m/%d %H:%M",          # LongMemEval: "2023/05/20 02:21" (post weekday-strip)
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%Y-%m-%dT%H:%M:%S",       # ISO
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",                # date only
        "%d %B %Y", "%d %b %Y",
    ]
    for f in fmts:
        try:
            dt = datetime.strptime(s, f)
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
        except ValueError:
            continue
    # last resort: python-dateutil if present (tolerant of odd formats)
    try:
        from dateutil import parser as _dp
        dt = _dp.parse(s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
    except Exception:
        return None


def zep_graphiti_available() -> bool:
    try:
        import graphiti_core  # noqa: F401
        from graphiti_core.driver.kuzu_driver import KuzuDriver  # noqa: F401
        from graphiti_core.llm_client.gemini_client import GeminiClient  # noqa: F401
        return True
    except Exception:
        return False


# FTS indices Graphiti's search ops require but KuzuDriver.build_indices does NOT
# create (upstream bug getzep/graphiti#1360). We create them ourselves after
# build_indices. (table, index_name, [columns]); Community_ only exists once
# communities are built, so it is best-effort.
_KUZU_FTS_INDICES = [
    ("Entity", "node_name_and_summary", ["name", "summary"]),
    ("RelatesToNode_", "edge_name_and_fact", ["name", "fact"]),
    ("Episodic", "episode_content", ["content", "source_description"]),
    ("Community_", "community_name", ["name"]),
]


class ZepGraphitiMemory:
    """Wraps the REAL Graphiti (Zep's open core) on an EMBEDDED Kuzu graph DB.

    The *temporal knowledge graph* philosophy: each turn is an **episode**; an LLM
    extracts **entities** (nodes) and **facts/relationships** (edges) with
    bi-temporal validity windows; retrieval is hybrid (semantic + BM25/FTS + graph)
    over edges. Runs fully in-process — `KuzuDriver(db=<file>)`, no Neo4j, no
    server — with Gemini for LLM, embeddings, AND reranking.

    Zep Community Edition (the self-hostable Zep with `get_user_context`) was
    deprecated April 2025, so we drive the open Graphiti engine directly; this is
    Zep's actual memory substrate. Like Mem0, it stores LLM-extracted facts, never
    raw tool outputs — the gap Syringe fills, here graph-shaped.

    Built for the conversational-memory harness (§9.4b) only. Async under the hood;
    a sync bridge mirrors the other helpers so it drops into a ContextManager.

    ``base_url`` routes the ``provider="openai"`` path at a local OpenAI-
    compatible endpoint (e.g. a local llama.cpp server on Colab) instead of
    the real OpenAI API -- graphiti_core's LLMConfig/OpenAIEmbedderConfig
    both already support this, it just wasn't threaded through here before.
    Only meaningful for provider="openai"; the gemini path has no local route.
    """

    _EMBED_DIM = 768  # gemini-embedding-001

    def __init__(self, llm_model: Optional[str] = None,
                 reranker_model: Optional[str] = None,
                 embed_model: Optional[str] = None,
                 top_k: int = 15, db_path: Optional[str] = None,
                 provider: str = "openai",
                 base_url: Optional[str] = None):
        import tempfile
        self._top_k = top_k
        self._db_path = db_path or os.path.join(
            tempfile.mkdtemp(prefix="zep_kuzu_"), "g.kuzu")
        self._graphiti = None
        self._provider = provider
        self._base_url = base_url
        if provider == "openai":
            self._llm_model = llm_model or "gpt-5.4-nano"
            self._reranker_model = reranker_model or "gpt-5.4-nano"
            self._embed_model = embed_model or "text-embedding-3-small"
            self._embed_dim = 1536
        else:  # gemini (legacy path)
            self._llm_model = llm_model or "gemini-2.5-flash"
            self._reranker_model = reranker_model or "gemini-2.5-flash-lite"
            self._embed_model = embed_model or "models/gemini-embedding-001"
            self._embed_dim = self._EMBED_DIM
        self._ready = False
        # Ingest buffer: turns are recorded one-at-a-time by the harness, but
        # add_episode (one round-trip each) serializes ingest and starves
        # Graphiti's internal concurrency (SEMAPHORE_LIMIT=20). We buffer the
        # per-turn episodes and flush them in ONE add_episode_bulk before the
        # first query, so the semaphore actually parallelizes. Behavior-
        # preserving: same episodes, same reference_times, same extraction —
        # only the dispatch is batched. (bulk falls back to sequential
        # add_episode if the installed graphiti lacks add_episode_bulk.)
        self._pending = []          # list[(episode_body, reference_time)]
        self._episode_seq = 0

    def _build(self):
        from graphiti_core import Graphiti
        from graphiti_core.driver.kuzu_driver import KuzuDriver
        from graphiti_core.llm_client.config import LLMConfig

        driver = KuzuDriver(db=self._db_path)
        self._driver = driver
        if self._provider == "openai":
            from graphiti_core.llm_client.openai_client import OpenAIClient
            from graphiti_core.embedder.openai import (OpenAIEmbedder,
                                                       OpenAIEmbedderConfig)
            from graphiti_core.cross_encoder.openai_reranker_client import (
                OpenAIRerankerClient)
            # A local llama-server doesn't check the key, but the openai SDK
            # client still requires a non-empty string to construct.
            key = os.environ.get("OPENAI_API_KEY") or ("local" if self._base_url else None)
            # reasoning='auto' resolves to 'minimal' for the gpt-5 family,
            # which gpt-5.4-* rejects (supported: none/low/medium/high/xhigh).
            # A local server ignores `reasoning` (not an OpenAI-protocol param
            # llama.cpp understands), so only pass it against the real API.
            llm_client = OpenAIClient(
                config=LLMConfig(api_key=key, model=self._llm_model, base_url=self._base_url),
                **({} if self._base_url else {"reasoning": "low"}))
            embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
                api_key=key, embedding_model=self._embed_model,
                embedding_dim=self._embed_dim, base_url=self._base_url))
            cross_encoder = OpenAIRerankerClient(config=LLMConfig(
                api_key=key, model=self._reranker_model, base_url=self._base_url))
        else:
            from graphiti_core.llm_client.gemini_client import GeminiClient
            from graphiti_core.embedder.gemini import (GeminiEmbedder,
                                                       GeminiEmbedderConfig)
            from graphiti_core.cross_encoder.gemini_reranker_client import (
                GeminiRerankerClient)
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            llm_client = GeminiClient(config=LLMConfig(api_key=key, model=self._llm_model))
            embedder = GeminiEmbedder(config=GeminiEmbedderConfig(
                api_key=key, embedding_model=self._embed_model,
                embedding_dim=self._embed_dim))
            cross_encoder = GeminiRerankerClient(config=LLMConfig(
                api_key=key, model=self._reranker_model))
        self._graphiti = Graphiti(graph_driver=driver, llm_client=llm_client,
                                  embedder=embedder, cross_encoder=cross_encoder)

    async def _ensure_ready(self):
        if self._ready:
            return
        if self._graphiti is None:
            self._build()
        await self._graphiti.build_indices_and_constraints()
        # Work around getzep/graphiti#1360: create the FTS indices search needs.
        try:
            await self._driver.execute_query("INSTALL FTS; LOAD FTS;")
        except Exception:
            pass
        for tbl, idx, cols in _KUZU_FTS_INDICES:
            collist = ", ".join(f"'{c}'" for c in cols)
            try:
                await self._driver.execute_query(
                    f"CALL CREATE_FTS_INDEX('{tbl}', '{idx}', [{collist}])")
            except Exception:
                pass  # Community_ absent until communities built; harmless
        self._ready = True

    async def _add_async(self, name: str, body: str, reference_time=None):
        import asyncio
        from datetime import datetime, timezone
        from graphiti_core.nodes import EpisodeType
        await self._ensure_ready()
        # reference_time is the episode's point on Graphiti's temporal axis --
        # the WHOLE POINT of a temporal KG. It MUST be the turn's real
        # conversation date (LoCoMo/LongMemEval are heavily temporal: "when did
        # X happen?"), not ingestion wall-clock. A missing date falls back to
        # now() only so a dateless corpus still ingests.
        ref = reference_time or datetime.now(timezone.utc)
        # Graphiti's extraction makes several LLM calls; a transient 503/429
        # would silently drop the turn (entity never stored -> later search empty).
        # Retry transient errors so episodes actually land.
        last = None
        for attempt in range(4):
            try:
                await self._graphiti.add_episode(
                    name=name, episode_body=body, source=EpisodeType.text,
                    source_description="conversation",
                    reference_time=ref)
                return
            except Exception as e:
                msg = str(e).lower()
                last = e
                if "empty part" in msg:
                    return  # best-effort: skip an unembeddable episode
                if any(t in msg for t in ("503", "429", "500", "unavailable",
                                          "timeout", "deadline", "overloaded")):
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                raise
        if last:
            raise last

    async def _search_async(self, query: str) -> str:
        await self._ensure_ready()
        # Flush any buffered episodes before the first search so the graph is
        # complete (bulk ingest is deferred from add_turns to here).
        if self._pending:
            await self._flush_async()
        # Retrieve BOTH edge facts AND entity-node summaries — a single-entity
        # utterance ("a dog named Pixel") yields a node with no edge, so edge-only
        # retrieval misses it. Use the prebuilt EDGE/NODE hybrid recipes (correctly
        # configured), run separately so neither touches the Community FTS index
        # (not created until communities are built). Combine the results.
        from graphiti_core.search.search_config_recipes import (
            EDGE_HYBRID_SEARCH_RRF, NODE_HYBRID_SEARCH_RRF)
        lines: List[str] = []
        errors: List[str] = []
        try:
            ecfg = EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True); ecfg.limit = self._top_k
            er = await self._graphiti.search_(query, config=ecfg)
            for e in getattr(er, "edges", []) or []:
                fact = getattr(e, "fact", "")
                if fact and fact.strip():
                    lines.append(f"- {fact.strip()}")
        except Exception as e:
            errors.append(f"edge search: {type(e).__name__}: {e}")
        try:
            ncfg = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True); ncfg.limit = self._top_k
            nr = await self._graphiti.search_(query, config=ncfg)
            for n in getattr(nr, "nodes", []) or []:
                name = getattr(n, "name", "")
                summary = (getattr(n, "summary", "") or "").strip()
                if name:
                    lines.append(f"- {name}: {summary}" if summary else f"- {name}")
        except Exception as e:
            errors.append(f"node search: {type(e).__name__}: {e}")
        # Surface real failures instead of returning empty text indistinguishable
        # from "graph genuinely has nothing relevant" (smoke-found: this used to
        # be a bare `except Exception: pass`, so a broken search call and a truly
        # empty graph produced the SAME zero-recall result — a measurement bug,
        # not just a quality one). Only warn if BOTH searches failed; one failing
        # while the other returns real hits is not evidence of a broken run.
        if errors and not lines:
            import warnings
            warnings.warn(f"[ZepGraphitiMemory] search returned nothing AND "
                          f"errored: {'; '.join(errors)}")
        self.last_search_errors = errors
        return "\n".join(lines)

    def add_turns(self, messages: List[Dict[str, Any]],
                  date: Optional[str] = None) -> None:
        text = "\n".join(f"{m.get('role','user')}: {m.get('content') or ''}"
                         for m in messages if (m.get("content") or "").strip())
        if text.strip():
            # Buffer instead of ingesting now — flushed in bulk before the first
            # query (see _flush). Preserves the per-turn reference_time.
            from datetime import datetime, timezone
            self._pending.append(
                (text, _parse_conv_date(date) or datetime.now(timezone.utc)))

    async def _flush_async(self):
        """Bulk-ingest all buffered episodes so Graphiti's SEMAPHORE_LIMIT
        parallelizes extraction, instead of one blocking add_episode per turn.
        Falls back to sequential add_episode if add_episode_bulk is unavailable
        or a bulk call raises (never drop episodes silently)."""
        if not self._pending:
            return
        import asyncio
        from datetime import datetime, timezone
        from graphiti_core.nodes import EpisodeType
        await self._ensure_ready()
        pending, self._pending = self._pending, []
        bulk_ok = False
        try:
            from graphiti_core.utils.bulk_utils import RawEpisode
            eps = []
            for body, ref in pending:
                self._episode_seq += 1
                eps.append(RawEpisode(
                    name=f"turn_{self._episode_seq}", content=body,
                    source=EpisodeType.text, source_description="conversation",
                    reference_time=ref))
            await self._graphiti.add_episode_bulk(eps)
            bulk_ok = True
        except Exception:
            bulk_ok = False   # fall back below — do NOT lose the episodes
        if not bulk_ok:
            for body, ref in pending:
                # reuse the single-episode path (with its own retry logic)
                await self._add_async("turn", body, reference_time=ref)

    def context(self, query: Optional[str] = None) -> str:
        try:
            return self._run(self._search_async(query or ""))
        except Exception as e:
            # Outer layer: covers _ensure_ready() / the async bridge itself,
            # not just the two per-search-type excepts inside _search_async.
            # Same rationale as there — a crash here previously looked
            # identical to "no relevant memory," which is a correctness bug
            # for anyone reading recall@0 as a real number.
            import warnings
            warnings.warn(f"[ZepGraphitiMemory] context() crashed: "
                          f"{type(e).__name__}: {e}")
            self.last_search_errors = [f"context(): {type(e).__name__}: {e}"]
            return ""

    def _run(self, coro):
        # One PERSISTENT background loop for this instance's whole lifetime. The
        # embedded Kuzu connection lives on that loop; using a fresh `asyncio.run`
        # per call would create a new connection each time and writes would not be
        # visible to later reads (add_turns then context returned empty).
        import asyncio, threading
        loop = getattr(self, "_loop", None)
        if loop is None:
            loop = asyncio.new_event_loop()
            t = threading.Thread(target=loop.run_forever, daemon=True)
            t.start()
            self._loop = loop
            self._loop_thread = t
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result()


# --------------------------------------------------------------------------- #
# A-Mem (agiresearch/A-mem) — agentic memory, Zettelkasten linking + evolution
# --------------------------------------------------------------------------- #
def amem_available() -> bool:
    """True iff A-Mem (``agentic_memory``) is importable. Install:
    ``pip install git+https://github.com/agiresearch/A-mem.git``"""
    try:
        import agentic_memory.memory_system  # noqa: F401
        return True
    except Exception:
        return False


class AMemMemory:
    """Wraps the REAL A-Mem (agiresearch/A-mem) as an in-session memory baseline.

    A-Mem (Xu et al. 2025, arXiv:2502.12110) turns each interaction into a "note"
    with LLM-generated keywords/tags/contextual-description, then weaves notes into a
    growing graph via DYNAMIC LINKING (Zettelkasten) and self-updates linked notes as
    new ones arrive. Retrieval (``search_agentic``) ranks notes for a query. This is
    the canonical LINK-BASED memory system — the closest published analog to the
    reference-graph direction we're exploring, so it MUST be a benchmarked baseline
    (else "isn't this just A-Mem?" is unanswered). It is conversation-oriented and has
    no tool/artifact tier, which is part of the delta Syringe must demonstrate.

    A-Mem's ``llm_backend`` supports "openai"/"ollama". For local, cost-free parity we
    default to ollama; pass ``llm_backend="openai"`` (+ OPENAI_API_KEY) to use that.
    Each instance is isolated (A-Mem keeps its notes in a per-process ChromaDB).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 llm_backend: str = "openai", llm_model: str = "gpt-4o-mini",
                 top_k: int = 15):
        from agentic_memory.memory_system import AgenticMemorySystem
        self._top_k = top_k
        self._mem = AgenticMemorySystem(
            model_name=model_name, llm_backend=llm_backend, llm_model=llm_model)
        self._shim_openai_params()

    def _shim_openai_params(self):
        """A-Mem's OpenAIController hardcodes ``max_tokens=1000``, which
        current OpenAI models (gpt-5.x) reject in favor of
        ``max_completion_tokens`` — every note-evolution call then 400s and
        the Zettelkasten linking silently degrades to plain storage. Patch
        the controller's client instance (not the openai library) to
        translate the parameter."""
        try:
            ctrl = getattr(self._mem, "llm_controller", None)
            inner = getattr(ctrl, "llm", None)
            client = getattr(inner, "client", None)
            if client is None:
                return
            orig = client.chat.completions.create

            def _create(*args, **kwargs):
                if "max_tokens" in kwargs:
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                try:
                    return orig(*args, **kwargs)
                except Exception as e:
                    # gpt-5.x also rejects non-default temperature; retry bare.
                    if "temperature" in kwargs and "temperature" in str(e):
                        kwargs.pop("temperature")
                        return orig(*args, **kwargs)
                    raise

            client.chat.completions.create = _create
        except Exception:
            pass  # best-effort: the baseline still runs, evolution degraded

    def add_turns(self, messages: List[Dict[str, Any]]) -> None:
        """Add each non-empty turn as an A-Mem note (its add_note runs the LLM
        keyword/tag/link-generation pipeline). Best-effort per turn so one bad note
        doesn't abort the sample."""
        for m in messages:
            content = (m.get("content") or "").strip()
            if not content:
                continue
            try:
                # content already carries the speaker (the loader prefixes "Speaker:
                # ..."); A-Mem has no role slot, so store verbatim — do NOT re-prefix
                # (that caused "Caroline: Caroline: ..." double-speaker).
                self._mem.add_note(content=content)
            except Exception:
                continue  # one unstoreable note must not crash the run

    def context(self, query: Optional[str] = None) -> str:
        """Query-ranked notes assembled as a string (A-Mem's intended retrieval)."""
        if not query:
            return ""
        try:
            results = self._mem.search_agentic(query, k=self._top_k)
        except Exception:
            return ""
        parts = []
        for r in results or []:
            c = r.get("content") if isinstance(r, dict) else str(r)
            if c and str(c).strip():
                parts.append(str(c))
        return "\n\n".join(parts)
