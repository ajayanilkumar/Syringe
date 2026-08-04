"""Conversational-memory context managers + QA answering.

Every memory method exposes the same minimal surface so the existing baselines
drop straight in:
  - ``record(role, content)``   — ingest one conversation turn
  - ``context(query)``          — assemble memory for the question (a string)

The runner replays each conversation's sessions via ``record``, then calls
``context(question)`` and answers with Gemini. Conditions covered:
full_history, recent_history, langmem, resum, llamaindex, mem0, zep, syringe.

SessionGraph runs in its TWO-tier conversational mode here: each turn is injected
with NO tool_calls/outputs, so the artifact tier (Tier-3) is dormant and only
TopicCluster (Tier-1) -> TurnNode (Tier-2) operate. This is the honest
generalization — budget-bounded, topic-clustered turn retrieval — not a claim
that the artifact tier helps where there are no artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ...core.config import SyringeConfig
from ...core.graph import Syringe
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from ...protocols.research import ResearchProtocol


@dataclass
class ConvQAResult:
    qid: str
    category: Optional[str]
    correct: float                       # LLM-judge 0/1 (back-compat "reward")
    prompt_tokens: int
    pred: str = ""
    f1: Optional[float] = None           # paper-comparable token F1 partial-match
    recall_at_k: Optional[float] = None  # gold evidence turns retrieved (None if no gold)


class ConvContextManager:
    name = "base"

    def reset(self) -> None:
        raise NotImplementedError

    def record(self, role: str, content: str,
               dia_id: "Optional[str]" = None, date: "Optional[str]" = None) -> None:
        """Record one conversation turn.

        ``dia_id`` is the gold evidence ref (e.g. "D1:3") and ``date`` the session's
        absolute timestamp — optional structured metadata used for provenance-based
        recall@k and temporal grounding. Baselines that don't need them ignore them
        (verbatim stores recover provenance by content match); systems that paraphrase
        (Syringe) carry them on the stored turn so recall is scored on real provenance,
        not lossy substring matching."""
        raise NotImplementedError

    def context(self, query: str) -> str:
        raise NotImplementedError

    def injected_provenance(self) -> "Optional[set]":
        """dia_ids of the turns that appeared in the LAST ``context()`` call, when the
        system can report it from its own structure (Syringe). ``None`` means 'no
        structural provenance — score recall by content match' (verbatim baselines)."""
        return None

    def turn_ids_for(self, dia_ids) -> "Optional[list]":
        """Graph turn_ids for the given gold dia_ids, when the system keeps that
        mapping (Syringe). Needed to attribute a recall MISS to a cascade stage:
        the cascade trace speaks in turn_ids, the gold speaks in dia_ids, and
        dia_ids are only unique WITHIN a sample so the strings cannot be joined
        directly under interleaving. ``None`` = not trackable for this condition."""
        return None

    # -- ingest checkpointing (optional; see accumulate.run_block) -----------
    # Ingest is the expensive half of a block: at N=6 with a ~6-call cascade per
    # turn it is thousands of sequential LLM calls, and until these hooks existed
    # a pause mid-ingest threw ALL of it away (the block checkpoint only fires
    # once ingest AND every QA finish). A context manager that can serialize its
    # own state opts in by overriding these two; returning None means "not
    # snapshottable" and the caller silently falls back to re-ingesting.
    def snapshot_ingest(self) -> "Optional[dict]":
        """JSON-serializable state after the turns ingested so far, or None."""
        return None

    def restore_ingest(self, blob: dict) -> None:
        """Rebuild from a ``snapshot_ingest()`` blob. Only called when that
        returned non-None."""
        raise NotImplementedError


class LoggedConvContext(ConvContextManager):
    """Wraps any ConvContextManager and logs what it STORED (record) and RETRIEVED
    (context) to the trace log — same visibility we have for the syringe cascade,
    so we can debug langmem/mem0/llamaindex/resum/zep on equal footing. Opt-in:
    use only when a trace log is enabled. Transparent baselines (full_history,
    recent_history) don't need it but wrapping them is harmless."""

    def __init__(self, inner: "ConvContextManager"):
        self._inner = inner
        self.name = inner.name

    def reset(self):
        self._inner.reset()

    def record(self, role, content, dia_id=None, date=None):
        from ...utils.tracelog import log_method_io
        log_method_io("record", self.name, role=role,
                      content_chars=len((content or "")), content=(content or "")[:120])
        return self._inner.record(role, content, dia_id=dia_id, date=date)

    def context(self, query):
        from ...utils.tracelog import log_method_io
        from ...utils.tokens import count_tokens
        ctx = self._inner.context(query)
        log_method_io("context", self.name, query=query[:80],
                      retrieved_tokens=count_tokens(ctx or ""),
                      retrieved_preview=(ctx or "")[:200])
        return ctx

    def injected_provenance(self):
        return self._inner.injected_provenance()

    def turn_ids_for(self, dia_ids):
        return self._inner.turn_ids_for(dia_ids)


# --------------------------------------------------------------------------- #
# Baselines (wrap the shared helpers)
# --------------------------------------------------------------------------- #

class FullHistoryConvContext(ConvContextManager):
    """Upper bound: the entire conversation verbatim (front-truncated if huge)."""
    name = "full_history"

    def __init__(self, max_tokens: int = 120000):
        self._max = max_tokens

    def reset(self):
        self._turns: List[str] = []

    def record(self, role, content, dia_id=None, date=None):
        self._turns.append(f"{role}: {content}")

    def context(self, query):
        text = "\n".join(self._turns)
        if count_tokens(text) > self._max:           # keep most-recent tail
            text = "...\n" + text[-self._max * 4:]
        return text


class RecentHistoryConvContext(ConvContextManager):
    """Truncation: keep the most recent turns that fit the token budget."""
    name = "recent_history"

    def __init__(self, budget_tokens: int = 4000):
        self._budget = budget_tokens

    def reset(self):
        self._turns: List[str] = []

    def record(self, role, content, dia_id=None, date=None):
        self._turns.append(f"{role}: {content}")

    def context(self, query):
        kept, total = [], 0
        for t in reversed(self._turns):
            tk = count_tokens(t)
            if total + tk > self._budget and kept:
                break
            kept.append(t); total += tk
        kept.reverse()
        return "\n".join(kept)


class SlidingWindowConvContext(ConvContextManager):
    """Truncation baseline: keep only the last ``k`` USER exchanges (each
    exchange = one user turn plus whatever assistant turn(s) followed it),
    drop everything older -- a fixed EXCHANGE-COUNT window, distinct from
    RecentHistoryConvContext's TOKEN-BUDGET window. Mirrors
    cosql.agent.SlidingWindowCoSQLContext / tau2.agent.SlidingWindowLLMAgent's
    k-exchange semantics onto convmem's ConvContextManager interface, so
    B2/B5 report the same 9 baselines B1/B3 do rather than silently missing
    this one."""
    name = "sliding_window_k3"

    def __init__(self, k: int = 3):
        self._k = k

    def reset(self):
        self._turns: List[str] = []
        self._is_user: List[bool] = []

    def record(self, role, content, dia_id=None, date=None):
        self._turns.append(f"{role}: {content}")
        # LoCoMo/LongMemEval carry the SPEAKER NAME as the role ("Caroline",
        # "Melanie"), not "user" -- the loader keeps it so "who said it"
        # survives. `role == "user"` was therefore False for every line, leaving
        # user_idxs empty, which fell into the `<= k` branch and returned the
        # WHOLE conversation: this baseline was silently identical to
        # full_history on every convmem run (byte-identical contexts, and
        # recall 1.000 vs 0.990 in the published LoCoMo table).
        self._is_user.append(role not in ("assistant", "system", "tool"))

    def context(self, query):
        user_idxs = [i for i, is_u in enumerate(self._is_user) if is_u]
        if len(user_idxs) <= self._k:
            start = 0
        else:
            start = user_idxs[-self._k]
        return "\n".join(self._turns[start:])


class LangMemConvContext(ConvContextManager):
    """LangMem running summary + verbatim recent."""
    name = "langmem"

    def __init__(self, model_name: str = "gemini-3.1-flash-lite", max_tokens: int = 4000):
        self._model_name = model_name
        self._max_tokens = max_tokens

    def reset(self):
        from ..memory_baselines import LangMemSummarizer
        self._s = LangMemSummarizer(model_name=self._model_name, max_tokens=self._max_tokens)
        self._msgs: List[Dict[str, Any]] = []

    def record(self, role, content, dia_id=None, date=None):
        self._msgs.append({"role": role, "content": content})

    def context(self, query):
        return self._s.summarize_to_text(self._msgs)


class ReSumConvContext(ConvContextManager):
    """ReSum: summarize the full history on a budget trigger, hard-reset."""
    name = "resum"

    def __init__(self, llm: LLMInterface, summary_trigger_tokens: int = 4000):
        self._llm = llm
        self._trigger = summary_trigger_tokens

    def reset(self):
        from ..memory_baselines import ReSumSummarizer
        self._s = ReSumSummarizer(self._llm)
        self._summary = ""
        self._turns: List[str] = []
        self._question = ""

    def record(self, role, content, dia_id=None, date=None):
        self._turns.append(f"{role}: {content}")

    def context(self, query):
        self._question = query or self._question
        block = "\n".join(self._turns)
        if self._summary:
            block = f"<summary>{self._summary}</summary>\n{block}"
        if count_tokens(block) >= self._trigger:
            self._summary = self._s.summarize(self._question or query or "the conversation", block)
            self._turns = []
            block = self._summary
        return block


class LlamaIndexConvContext(ConvContextManager):
    """LlamaIndex Memory (FIFO + fact-extraction block)."""
    name = "llamaindex"

    def __init__(self, llm_model: str = "gemini-2.5-flash", token_limit: int = 4000,
                 block_mode: str = "facts"):
        self._llm_model = llm_model
        self._token_limit = token_limit
        self._block_mode = block_mode
        self.name = f"llamaindex_{block_mode}"

    def reset(self):
        from ..memory_baselines import LlamaIndexMemory
        self._mem = LlamaIndexMemory(llm_model=self._llm_model,
                                     token_limit=self._token_limit,
                                     block_mode=self._block_mode)

    def record(self, role, content, dia_id=None, date=None):
        self._mem.add_turns([{"role": role, "content": content}])

    def context(self, query):
        return self._mem.context()


class Mem0ConvContext(ConvContextManager):
    """Mem0 fact-extraction store, query-ranked retrieval.

    ``backend='local'`` runs mem0 fully offline (llama.cpp Gemma server +
    local bge-large embedder) — use it in a fully-local run so mem0 doesn't
    hit an API. Default 'gemini' preserves the original API behavior."""
    name = "mem0"

    def __init__(self, llm_model: str = "gemini-2.5-flash", top_k: int = 20,
                 backend: str = "gemini",
                 local_gguf: Optional[str] = None,
                 local_embed: Optional[str] = None):
        self._llm_model = llm_model
        self._top_k = top_k
        self._backend = backend
        # Mem0Memory's backend="local" defaults are e4b + bge-LARGE. A run that
        # downloaded a different pair (e.g. e2b + bge-base) must say so, or mem0
        # hunts for a model that isn't on disk -- and if it were, it would boot a
        # SECOND llama-server instead of reusing the one already serving.
        self._local_gguf = local_gguf
        self._local_embed = local_embed

    def reset(self):
        from ..memory_baselines import Mem0Memory
        kw = {}
        if self._local_gguf:
            kw["local_gguf"] = self._local_gguf
        if self._local_embed:
            kw["local_embed"] = self._local_embed
        self._mem = Mem0Memory(llm_model=self._llm_model, top_k=self._top_k,
                               query_mode=True, backend=self._backend, **kw)

    def record(self, role, content, dia_id=None, date=None):
        self._mem.add_turns([{"role": role, "content": content}])

    def context(self, query):
        return self._mem.context(query=query)


class ZepConvContext(ConvContextManager):
    """Zep / Graphiti temporal knowledge graph (embedded Kuzu; OpenAI or
    Gemini clients per ``provider``). The graph-memory baseline on its home
    turf (conversational memory).

    Reads ``OPENAI_BASE_URL`` from the environment (same convention
    langmem/llamaindex/mem0 already use for local-gguf routing) so this
    condition picks up a local llama-server automatically when one is set,
    without every caller needing to plumb it through explicitly."""
    name = "zep"

    def __init__(self, llm_model: str = None, top_k: int = 15,
                 provider: str = "openai"):
        self._llm_model = llm_model
        self._top_k = top_k
        self._provider = provider

    def reset(self):
        import os
        from ..memory_baselines import ZepGraphitiMemory
        # ZepGraphitiMemory's `provider` means "which CLIENT LIBRARY" (only
        # "openai" or "gemini" -- see its _build()), not this repo's usual
        # gguf/openai/gemini BACKEND enum. self._provider is args.provider
        # verbatim (e.g. "gguf"), which _build() doesn't recognize and falls
        # through to the Gemini branch -- a live crash confirmed this: gguf
        # runs hit the real Gemini API and failed on a missing key. gguf is
        # served via the OpenAI-compatible llama.cpp server, so it maps to
        # "openai" (base_url below then redirects it off the real API);
        # only an actual "gemini" backend should map to "gemini".
        _zep_provider = "gemini" if self._provider == "gemini" else "openai"
        self._mem = ZepGraphitiMemory(llm_model=self._llm_model,
                                      top_k=self._top_k,
                                      provider=_zep_provider,
                                      base_url=os.environ.get("OPENAI_BASE_URL"))

    def record(self, role, content, dia_id=None, date=None):
        # date threads into Graphiti's reference_time (its temporal axis) -- zep
        # is the ONLY baseline with a first-class temporal field, and LoCoMo/
        # LongMemEval are heavily temporal, so this is the signal zep exists to
        # use. (The other framework baselines drop date here on purpose: they
        # have no temporal field and rely only on the harness's inline "[date]"
        # content prefix.)
        self._mem.add_turns([{"role": role, "content": content}], date=date)

    def context(self, query):
        return self._mem.context(query=query)


class AMemConvContext(ConvContextManager):
    """A-Mem (agiresearch/A-mem) — agentic memory with Zettelkasten linking. The
    canonical link-based memory baseline; conversation-oriented, no artifact tier."""
    name = "amem"

    def __init__(self, llm_backend: str = "openai", llm_model: str = "gpt-4o-mini",
                 top_k: int = 15):
        self._llm_backend = llm_backend
        self._llm_model = llm_model
        self._top_k = top_k

    def reset(self):
        from ..memory_baselines import AMemMemory
        self._mem = AMemMemory(llm_backend=self._llm_backend,
                               llm_model=self._llm_model, top_k=self._top_k)

    def record(self, role, content, dia_id=None, date=None):
        self._mem.add_turns([{"role": role, "content": content}])

    def context(self, query):
        return self._mem.context(query=query)


class SyringeConvContext(ConvContextManager):
    """SessionGraph in TWO-tier conversational mode (artifact tier dormant).
    Each turn injected with no tool_calls -> TopicCluster -> TurnNode only."""
    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None,
                 summary_llm: Optional[LLMInterface] = None,
                 reasoning_llm: Optional[LLMInterface] = None,
                 cluster: bool = True, observe_label: Optional[str] = None):
        self._embedding_model = embedding_model
        self._config = config or SyringeConfig(context_budget=4000, generate_summaries=True)
        self._llm = llm
        self._summary_llm = summary_llm or llm
        self._reasoning_llm = reasoning_llm or llm
        # cluster=False -> ablation: no Tier-1 topic clustering (flat turns).
        self._cluster = cluster
        self._observe_label = observe_label
        self.name = "syringe" if cluster else "syringe_no_cluster"

    def reset(self):
        cfg = self._config
        if not self._cluster:
            # huge threshold -> every turn its own cluster == effectively no clustering
            cfg = SyringeConfig(**{**self._config.__dict__, "cluster_threshold": 2.0})
        self.sg = Syringe(protocol=ResearchProtocol(),
                          embedding_model=self._embedding_model, config=cfg,
                          llm=self._llm, summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=self._observe_label)
        # turn_id -> dia_id, so recall@k reads REAL provenance (which evidence turns
        # the cascade injected) instead of substring-matching paraphrased text.
        self._turn_dia: Dict[int, str] = {}
        self._last_provenance: Optional[set] = None

    def record(self, role, content, dia_id=None, date=None):
        # Each dialogue line is its own single-message exchange. LoCoMo uses speaker
        # NAMES (Caroline/Melanie), not user/assistant pairs, so each utterance is a
        # standalone `user` message (the speaker is preserved in the content). This
        # is the message-schema path; the artifact tier stays dormant (no tool msgs).
        # The session ``date`` rides as message metadata (event_date): the graph
        # stores it on the TurnNode and re-renders it INLINE at draw time, so temporal
        # answers stay grounded even after Stage A / summaries reword the turn. We do
        # NOT bake it into ``content`` — that would pollute the embedded/summarized text.
        text = (content or "").strip()
        if not text:
            return
        # The harness inline-stamps "[date] " on content for the verbatim baselines
        # (no renderer). Syringe grounds via metadata + draw-time render instead, so
        # strip the redundant prefix to keep embedded/summarized text clean.
        if date and text.startswith(f"[{date}]"):
            text = text[len(f"[{date}]"):].strip()
        from ...core.messages import Message
        meta = {"event_date": date} if date else {}
        turn = self.sg.inject_messages([Message(role="user", content=text, metadata=meta)])
        if dia_id is not None and turn is not None:
            self._turn_dia[turn.turn_id] = dia_id

    def context(self, query):
        dose = self.sg.draw(query)
        # Record which gold-evidence turns this draw actually injected (real
        # provenance), for provenance-based recall@k.
        self._last_provenance = {
            self._turn_dia[t] for t in getattr(dose, "referenced_turn_ids", [])
            if t in self._turn_dia
        }
        return dose.to_string(view="compact")

    def injected_provenance(self):
        return self._last_provenance

    def turn_ids_for(self, dia_ids):
        want = set(dia_ids or [])
        return sorted(t for t, d in self._turn_dia.items() if d in want)

    # -- ingest checkpointing ------------------------------------------------
    def snapshot_ingest(self):
        # _turn_dia rides along with the graph: it is rebuilt only during
        # record(), so a graph restored without it would score recall@k against
        # an empty provenance map (every gold turn a miss) rather than crashing
        # — a silent wrong answer, which is worse than no checkpoint at all.
        return {"graph": self.sg.serialize(),
                "turn_dia": {str(k): v for k, v in self._turn_dia.items()}}

    def restore_ingest(self, blob):
        self.sg = Syringe.deserialize(blob["graph"], protocol=ResearchProtocol(),
                                      embedding_model=self._embedding_model,
                                      config=self._config, llm=self._llm)
        # deserialize() takes only the base llm; restore both tiers explicitly or
        # a resumed run retrieves on a different model than it ingested with.
        self.sg.summary_llm = self._summary_llm
        self.sg.reasoning_llm = self._reasoning_llm
        self.sg.retrieval_llm = self._reasoning_llm
        self._turn_dia = {int(k): v for k, v in (blob.get("turn_dia") or {}).items()}
        self._last_provenance = None
