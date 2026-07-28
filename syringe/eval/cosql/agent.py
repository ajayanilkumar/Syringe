"""Context-dependent SQL generation agent for CoSQL.

For each user turn the agent sees: the DB schema, prior-turn context (varied by
condition), and the current question; it emits a SQL query. We execute it and
score execution match vs. gold. The ONLY thing that varies across conditions is
how prior turns are represented:

- ``FullHistoryCoSQLContext``: all prior (question, SQL, result) triples.
- ``SyringeCoSQLContext``:     a Syringe-assembled, budget-bounded Dose.
- ``SlidingWindowCoSQLContext``: last k prior turns only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from pydantic import BaseModel, Field

from ...core.config import SyringeConfig
from ...core.graph import Syringe
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from ...protocols.sql import SQLProtocol
from .loader import CoSQLDialogue, schema_text
from .reference import (QueryKey, detect_reference, parse_query_key,
                        render_reference_block, resolve)
from .score import execute_sql, execution_match

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class SQLAction(BaseModel):
    """Structured SQL answer. response_schema output removes the brittle regex
    parsing of free-text SQL (which could drop/mangle the query)."""

    sql: str = Field(..., description="The single SQLite query answering the "
                     "current question. Just the SQL — no markdown fences, no prose.")


def next_sql(llm: LLMInterface, prompt: str, max_tokens: int = 512) -> str:
    """Get the predicted SQL, preferring Pydantic structured output (no brittle
    regex) and falling back to text+regex extraction."""
    try:
        action = llm.generate_structured(prompt, SQLAction, max_tokens=max_tokens)
        sql = extract_sql(getattr(action, "sql", "") or "")
        if sql:
            return sql
    except Exception:
        pass
    return extract_sql(llm.generate(prompt, max_tokens=max_tokens))


def extract_sql(text: str) -> str:
    m = _SQL_FENCE_RE.search(text or "")
    cand = m.group(1) if m else (text or "")
    cand = cand.strip().rstrip(";").strip()
    # keep from the first SELECT/WITH if the model added prose
    low = cand.lower()
    for kw in ("select", "with"):
        i = low.find(kw)
        if i >= 0:
            return cand[i:].strip()
    return cand


# --------------------------------------------------------------------------- #
# Context managers
# --------------------------------------------------------------------------- #

class CoSQLContext:
    name = "base"

    def reset(self, database_id: str, cosql_dir: Optional[str]) -> None:
        raise NotImplementedError

    def context(self, question: str) -> str:
        raise NotImplementedError

    def record(self, question: str, sql: str, rows) -> None:
        raise NotImplementedError

    def referenced_turn_indices(self, question: str) -> Optional[List[int]]:
        """0-based indices of prior turns the last ``context()`` call actually
        included, for recall@k scoring on CoSQL-Long callbacks (was the
        referenced SOURCE turn in the assembled context, independent of
        whether the SQL prediction was correct). ``None`` = not applicable /
        not trackable for this condition (e.g. a fact-store baseline that
        doesn't retain turn identity) — such conditions are skipped in the
        recall@k aggregate rather than counted as a miss."""
        return None


class FullHistoryCoSQLContext(CoSQLContext):
    name = "full_history"

    def reset(self, database_id, cosql_dir):
        self._turns: List[tuple] = []

    def context(self, question):
        parts = []
        for i, (q, sql, rows) in enumerate(self._turns):
            line = f"Q{i+1}: {q}\nSQL{i+1}: {sql}"
            if isinstance(rows, (list, tuple)):
                line += f"\nResult{i+1}: {str(rows[:3])[:200]} ({len(rows)} rows)"
            parts.append(line)
        return "\n\n".join(parts)

    def record(self, question, sql, rows):
        self._turns.append((question, sql, rows))

    def referenced_turn_indices(self, question):
        # Everything is always in context -> recall@k is trivially 1.0 here,
        # but we report it explicitly (rather than None) so the oracle ceiling
        # is visible in the same table as the conditions that actually forget.
        return list(range(len(self._turns)))


class SlidingWindowCoSQLContext(CoSQLContext):
    def __init__(self, k: int = 3):
        self.k = k
        self.name = f"sliding_window_k{k}"

    def reset(self, database_id, cosql_dir):
        self._turns: List[tuple] = []

    def context(self, question):
        parts = []
        for i, (q, sql, rows) in list(enumerate(self._turns))[-self.k:]:
            line = f"Q{i+1}: {q}\nSQL{i+1}: {sql}"
            if isinstance(rows, (list, tuple)):
                line += f"\nResult{i+1}: {str(rows[:3])[:200]} ({len(rows)} rows)"
            parts.append(line)
        return "\n\n".join(parts)

    def record(self, question, sql, rows):
        self._turns.append((question, sql, rows))

    def referenced_turn_indices(self, question):
        return list(range(max(0, len(self._turns) - self.k), len(self._turns)))


def _format_turns(turns, indices=None) -> str:
    """Render (question, sql, rows) triples as the prior-turns block."""
    parts = []
    seq = enumerate(turns) if indices is None else zip(indices, turns)
    for i, (q, sql, rows) in seq:
        line = f"Q{i+1}: {q}\nSQL{i+1}: {sql}"
        if isinstance(rows, (list, tuple)):
            line += f"\nResult{i+1}: {str(rows[:3])[:200]} ({len(rows)} rows)"
        parts.append(line)
    return "\n\n".join(parts)


class RecentHistoryCoSQLContext(CoSQLContext):
    """Recent History baseline (Wu et al., 2026), token-budgeted: keep the most
    recent prior turns that fit ``budget_tokens``, drop older ones (no summary).
    The turn-count ``SlidingWindowCoSQLContext`` is the simpler k-window variant;
    this matches the paper's token-budget truncation for a clean ReSum contrast."""

    name = "recent_history"

    def __init__(self, budget_tokens: int = 2000):
        self._budget = budget_tokens

    def reset(self, database_id, cosql_dir):
        self._turns: List[tuple] = []
        self._last_idx: List[int] = []

    def context(self, question):
        kept, idx, total = [], [], 0
        for i in range(len(self._turns) - 1, -1, -1):
            block = _format_turns([self._turns[i]], indices=[i])
            t = count_tokens(block)
            if total + t > self._budget and kept:
                break
            kept.append(self._turns[i]); idx.append(i); total += t
        kept.reverse(); idx.reverse()
        self._last_idx = idx
        return _format_turns(kept, indices=idx)

    def record(self, question, sql, rows):
        self._turns.append((question, sql, rows))

    def referenced_turn_indices(self, question):
        return list(self._last_idx)


class LangMemCoSQLContext(CoSQLContext):
    """LangMem baseline for CoSQL, run as its own pass.

    LangMem is message-native, so we map each prior turn to a (user, assistant)
    message pair — user = the question, assistant = the SQL it ran and the result
    it returned — then let the REAL ``langmem.summarize_messages`` compress the
    stream into ``[running_summary] + recent_verbatim`` and flatten that to a
    prior-turns string. This is a separate run compared head-to-head with Syringe
    on the same metrics; it does not need a shared per-turn API."""

    name = "langmem"

    def __init__(self, model_name: str = "gemini-3.1-flash-lite",
                 max_tokens: int = 3000):
        self._model_name = model_name
        self._max_tokens = max_tokens

    def reset(self, database_id, cosql_dir):
        from ..memory_baselines import LangMemSummarizer
        self._summarizer = LangMemSummarizer(model_name=self._model_name,
                                             max_tokens=self._max_tokens)
        self._turns: List[tuple] = []

    def _messages(self):
        msgs = []
        for q, sql, rows in self._turns:
            msgs.append({"role": "user", "content": q})
            ans = f"SQL: {sql}"
            if isinstance(rows, (list, tuple)):
                ans += f"\nResult: {str(rows[:3])[:200]} ({len(rows)} rows)"
            msgs.append({"role": "assistant", "content": ans})
        return msgs

    def context(self, question):
        if not self._turns:
            return ""
        return self._summarizer.summarize_to_text(self._messages())

    def record(self, question, sql, rows):
        self._turns.append((question, sql, rows))


class LlamaIndexCoSQLContext(CoSQLContext):
    """LlamaIndex ``Memory`` baseline for CoSQL — the closest external system to
    Syringe. Each turn maps to (user=question, assistant=SQL+result) and is fed to
    the real LlamaIndex Memory (FIFO buffer + fact-extraction or embedded-Chroma
    vector block); ``context()`` returns its assembled output. Run as its own pass,
    compared head-to-head with Syringe on the same metrics."""

    name = "llamaindex"

    def __init__(self, llm_model: str = "gemini-2.5-flash", token_limit: int = 3000,
                 block_mode: str = "facts"):
        self._llm_model = llm_model
        self._token_limit = token_limit
        self._block_mode = block_mode
        self.name = f"llamaindex_{block_mode}"

    def reset(self, database_id, cosql_dir):
        from ..memory_baselines import LlamaIndexMemory
        self._mem = LlamaIndexMemory(llm_model=self._llm_model,
                                     token_limit=self._token_limit,
                                     block_mode=self._block_mode)

    def context(self, question):
        return self._mem.context()

    def record(self, question, sql, rows):
        ans = f"SQL: {sql}"
        if isinstance(rows, (list, tuple)):
            ans += f"\nResult: {str(rows[:3])[:200]} ({len(rows)} rows)"
        self._mem.add_turns([{"role": "user", "content": question},
                             {"role": "assistant", "content": ans}])


class Mem0CoSQLContext(CoSQLContext):
    """Mem0 baseline for CoSQL — the *structured store + retrieve* philosophy.
    Each turn maps to (user=question, assistant=SQL+result) and is fed to the real
    Mem0, which LLM-fact-extracts it (storing paraphrased facts, NOT the raw SQL or
    result rows — the gap Syringe fills) into in-memory Qdrant (fully local Gemini).
    ``context(question)`` retrieves the facts, query-ranked when ``query_mode``."""

    name = "mem0"

    def __init__(self, llm_model: str = "gemini-2.5-flash", top_k: int = 20,
                 query_mode: bool = True):
        self._llm_model = llm_model
        self._top_k = top_k
        self._query_mode = query_mode

    def reset(self, database_id, cosql_dir):
        from ..memory_baselines import Mem0Memory
        self._mem = Mem0Memory(llm_model=self._llm_model, top_k=self._top_k,
                               query_mode=self._query_mode)

    def context(self, question):
        return self._mem.context(query=question)

    def record(self, question, sql, rows):
        ans = f"SQL: {sql}"
        if isinstance(rows, (list, tuple)):
            ans += f"\nResult: {str(rows[:3])[:200]} ({len(rows)} rows)"
        self._mem.add_turns([{"role": "user", "content": question},
                             {"role": "assistant", "content": ans}])


class ZepCoSQLContext(CoSQLContext):
    """Zep/Graphiti baseline for CoSQL — the temporal-knowledge-graph
    philosophy, added for cross-table consistency with B2/convmem's baseline
    set rather than because CoSQL's short QA-style turns are Zep's best fit
    (its own docstring originally scoped it to conversational memory only).
    Each turn maps to (user=question, assistant=SQL+result) and becomes an
    episode; an LLM extracts entities/facts as graph edges; hybrid search
    retrieves query-ranked results. ``context(question)`` retrieves the
    graph facts relevant to the current question."""

    name = "zep"

    def __init__(self, llm_model: str = "gpt-5.4-nano", top_k: int = 20):
        self._llm_model = llm_model
        self._top_k = top_k

    def reset(self, database_id, cosql_dir):
        from ..memory_baselines import ZepGraphitiMemory
        self._mem = ZepGraphitiMemory(llm_model=self._llm_model, top_k=self._top_k,
                                      provider="openai")

    def context(self, question):
        return self._mem.context(query=question)

    def record(self, question, sql, rows):
        ans = f"SQL: {sql}"
        if isinstance(rows, (list, tuple)):
            ans += f"\nResult: {str(rows[:3])[:200]} ({len(rows)} rows)"
        self._mem.add_turns([{"role": "user", "content": question},
                             {"role": "assistant", "content": ans}])


class AMemCoSQLContext(CoSQLContext):
    """A-Mem baseline for CoSQL — the link-based (Zettelkasten) memory
    philosophy. Each turn maps to (user=question, assistant=SQL+result) and is
    fed to the real A-Mem, which notes it with LLM-generated keywords/tags and
    weaves it into a growing linked graph; ``context(question)`` retrieves the
    query-ranked notes via ``search_agentic``."""

    name = "amem"

    def __init__(self, llm_backend: str = "openai", llm_model: str = "gpt-5.4-nano",
                 top_k: int = 15):
        self._llm_backend = llm_backend
        self._llm_model = llm_model
        self._top_k = top_k

    def reset(self, database_id, cosql_dir):
        from ..memory_baselines import AMemMemory
        self._mem = AMemMemory(llm_backend=self._llm_backend,
                               llm_model=self._llm_model, top_k=self._top_k)

    def context(self, question):
        return self._mem.context(query=question)

    def record(self, question, sql, rows):
        ans = f"SQL: {sql}"
        if isinstance(rows, (list, tuple)):
            ans += f"\nResult: {str(rows[:3])[:200]} ({len(rows)} rows)"
        self._mem.add_turns([{"role": "user", "content": question},
                             {"role": "assistant", "content": ans}])


class ReSumCoSQLContext(CoSQLContext):
    """ReSum baseline (Wu et al., 2026) for CoSQL: append prior turns until the
    rendered block exceeds ``summary_trigger_tokens``, then summarize the FULL
    prior history (essential evidence: which queries ran, what they returned, key
    ids/values) and hard-reset, carrying only the summary forward. No
    verbatim-recent window (that is Recent History)."""

    name = "resum"

    def __init__(self, llm: LLMInterface, summary_trigger_tokens: int = 2000,
                 max_summary_tokens: int = 512):
        self._llm = llm
        self._trigger = summary_trigger_tokens
        self._max_summary_tokens = max_summary_tokens

    def reset(self, database_id, cosql_dir):
        from ..memory_baselines import ReSumSummarizer
        self._summarizer = ReSumSummarizer(self._llm, self._max_summary_tokens)
        self._summary = ""
        self._turns: List[tuple] = []

    def context(self, question):
        block = _format_turns(self._turns)
        if self._summary:
            block = (f"<summary>{self._summary}</summary>\n\n{block}"
                     if block else self._summary)
        if count_tokens(block) >= self._trigger:
            # Re-summarize the full prior history fresh and hard-reset.
            self._summary = self._summarizer.summarize(question, block)
            self._turns = []
            block = self._summary
        return block

    def record(self, question, sql, rows):
        self._turns.append((question, sql, rows))


class SyringeCoSQLContext(CoSQLContext):
    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None,
                 retrieval_llm: Optional[LLMInterface] = None,
                 summary_llm: Optional[LLMInterface] = None,
                 reasoning_llm: Optional[LLMInterface] = None,
                 observe_label: Optional[str] = None):
        self._embedding_model = embedding_model
        # generate_summaries=True: the cluster ROUTER reads cluster summaries to
        # route, so good (light-model) summaries matter for correct retrieval.
        self._config = config or SyringeConfig(
            context_budget=3000, generate_summaries=True,
        )
        self._llm = llm
        # Two-tier cascade LLMs. Back-compat: retrieval_llm or llm seeds both.
        self._summary_llm = summary_llm or retrieval_llm or llm
        self._reasoning_llm = reasoning_llm or retrieval_llm or llm
        self._observe_label = observe_label

    def reset(self, database_id, cosql_dir):
        self.sg = Syringe(protocol=SQLProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config, llm=self._llm,
                          summary_llm=self._summary_llm,
                          reasoning_llm=self._reasoning_llm,
                          observe_label=(f"{self._observe_label} · {database_id}"
                                         if self._observe_label else None))
        self._last_referenced_turn_ids: List[int] = []
        # Typed query-entity registry for elliptical-callback resolution. One
        # (QueryKey, verbatim_sql) per recorded turn; turn_id == record() index,
        # matching the 0-based dialogue turn ids Syringe assigns on inject.
        self._queries: List[tuple[QueryKey, str]] = []
        self._turn = 0

    def context(self, question):
        # Compact view: lean prior-queries/result-shape block, no chat-prose
        # session overview (which is noise for SQL generation).
        dose = self.sg.draw(question)
        referenced = list(dose.referenced_turn_ids)
        compact = dose.to_string(view="compact")

        # Elliptical callback ("run that earlier <table> query again")? Bind it to
        # the referenced prior query by table anchor and inject its VERBATIM SQL, so
        # the agent copies the exact query instead of regenerating from prose. The
        # detector is narrow (see reference.detect_reference) — ordinary follow-ups
        # don't match, so this is a no-op on non-callback turns.
        anchor = detect_reference(question)
        if anchor:
            hit = resolve(anchor, [k for k, _ in self._queries])
            if hit is not None:
                sql = next(s for k, s in self._queries if k.turn_id == hit.turn_id)
                compact = render_reference_block(hit, sql) + compact
                # Count the bound source as referenced (Axis-2 recall@k): we DID
                # surface it, whether or not the base retrieval already had it.
                referenced = list(dict.fromkeys([*referenced, hit.turn_id]))

        self._last_referenced_turn_ids = referenced
        return compact

    def referenced_turn_indices(self, question):
        # Syringe turn ids are assigned 0-based in inject order, one per
        # ``record()`` call below -> they already align with the dialogue's
        # 0-based turn indices 1:1, no remapping needed.
        return list(self._last_referenced_turn_ids)

    def record(self, question, sql, rows):
        # One exchange: user asks -> assistant runs SQL -> tool returns rows.
        # The tool message carries the raw rows (raw_output) so the protocol can
        # type/fragment the DataFrame artifact (schema-driven tier-3 activation).
        from ...core.messages import Message
        self.sg.inject_messages([
            Message("user", question),
            Message("assistant", sql, tool_calls=[{"name": "sql_executor",
                                                   "arguments": {"sql": sql}}]),
            Message("tool", str(rows)[:500], name="sql_executor",
                    metadata={"raw_output": rows}),
        ])
        # Register this turn's emitted SQL as a typed query entity for later
        # callback resolution. turn_id == this record()'s 0-based index.
        self._queries.append((parse_query_key(sql, self._turn), sql))
        self._turn += 1


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

_PROMPT = """You are a text-to-SQL assistant for a conversational database session.
Given the database schema, the prior turns, and the current question, output the
single SQLite query that answers the CURRENT question. The question may depend on
earlier turns (follow-ups, references like "those", "the previous result").

{schema}

---
Example A (standalone question):
Schema: employees(id, name, department, salary); departments(id, name, budget)
History: (none)
Current question: What is the average salary in the Engineering department?
```sql
SELECT AVG(salary) FROM employees WHERE department = 'Engineering'
```

Example B (elliptical follow-up referencing a prior result):
Schema: products(id, name, category, price, stock); orders(id, product_id, quantity, date)
History:
User: List all products in the Electronics category with price above 500.
SQL:  SELECT name, price FROM products WHERE category = 'Electronics' AND price > 500
Current question: Which of those have stock below 50?
```sql
SELECT name, price, stock FROM products WHERE category = 'Electronics' AND price > 500 AND stock < 50
```

Example C (callback turn — re-applying a prior filter to a new metric):
Schema: students(id, name, major, gpa); courses(id, title, credits, department)
History:
User: Show students majoring in Computer Science.
SQL:  SELECT id, name FROM students WHERE major = 'Computer Science'
User: Now show their average GPA.
SQL:  SELECT AVG(gpa) FROM students WHERE major = 'Computer Science'
Current question: How many of them have a GPA above 3.5?
```sql
SELECT COUNT(*) FROM students WHERE major = 'Computer Science' AND gpa > 3.5
```
---

{history_block}Current question: {question}

Respond with ONLY the SQL query in a ```sql ... ``` block."""


@dataclass
class TurnResult:
    question: str
    pred_sql: str
    correct: bool
    prompt_tokens: int
    is_callback: bool = False
    callback_distance: Optional[int] = None
    # Recall@k (Axis-2, independent of whether the SQL prediction was
    # correct): did the context assembled for this turn include the
    # callback's SOURCE turn? None when the condition doesn't expose
    # referenced_turn_indices (e.g. a fact-store baseline) -- not a miss.
    source_in_context: Optional[bool] = None
    # The gold source turn's 0-based index, and what the condition actually
    # referenced. Recorded so a post-hoc report can attribute a MISS to a
    # cascade stage rather than only counting it.
    source_turn_index: Optional[int] = None
    referenced_turn_indices: Optional[List[int]] = None


@dataclass
class DialogueTrace:
    db: str = ""
    turns: List[TurnResult] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def accuracy(self) -> float:
        return (sum(1 for t in self.turns if t.correct) / len(self.turns)
                if self.turns else float("nan"))

    @property
    def avg_prompt_tokens(self) -> float:
        toks = [t.prompt_tokens for t in self.turns]
        return sum(toks) / len(toks) if toks else float("nan")


class CoSQLAgent:
    def __init__(self, llm: LLMInterface, context_manager: CoSQLContext,
                 cosql_dir: Optional[str] = None):
        self.llm = llm
        self.ctx = context_manager
        self.cosql_dir = cosql_dir

    def run(self, dialogue: CoSQLDialogue) -> DialogueTrace:
        self.ctx.reset(dialogue.database_id, self.cosql_dir)
        trace = DialogueTrace(db=dialogue.database_id)
        schema = schema_text(dialogue.database_id, self.cosql_dir)

        for turn in dialogue.turns:
            hist = self.ctx.context(turn.utterance)

            # Recall@k (Axis-2): for a callback, did the JUST-ASSEMBLED context
            # include the source turn? Read immediately after context() so we
            # capture what that specific call actually referenced, before the
            # next context() call overwrites the condition's cached state.
            source_in_context: Optional[bool] = None
            refs: Optional[List[int]] = None
            if getattr(turn, "is_callback", False) and turn.source_turn_index is not None:
                refs = self.ctx.referenced_turn_indices(turn.utterance)
                if refs is not None:
                    source_in_context = turn.source_turn_index in refs

            history_block = f"Prior turns:\n{hist}\n\n" if hist.strip() else ""
            prompt = _PROMPT.format(schema=schema, history_block=history_block,
                                    question=turn.utterance)
            prompt_tokens = count_tokens(prompt)
            import time as _time
            _t0 = _time.time()
            try:
                # Structured output (validated {sql}) -> deterministic, no regex
                # parse failure; GeminiLLM retries transient errors internally.
                pred_sql = next_sql(self.llm, prompt, max_tokens=512)
            except Exception as e:
                trace.error = f"gen error: {e}"
                pred_sql = ""
            from ...observability import emit_agent_exchange
            emit_agent_exchange("cosql", prompt, pred_sql, started_at=_t0,
                                turn_index=len(trace.turns),
                                prompt_tokens=prompt_tokens)

            correct = False
            if turn.query:  # only score turns that have a gold SQL
                try:
                    correct = execution_match(dialogue.database_id, pred_sql,
                                              turn.query, self.cosql_dir)
                except Exception:
                    correct = False

            # execute pred (or gold as fallback) to give the next turn a real result
            ok, rows = execute_sql(dialogue.database_id, pred_sql, self.cosql_dir)
            if not ok and turn.query:
                ok, rows = execute_sql(dialogue.database_id, turn.query, self.cosql_dir)
            rows = rows if ok else []

            self.ctx.record(turn.utterance, pred_sql, rows)
            trace.turns.append(TurnResult(
                question=turn.utterance, pred_sql=pred_sql, correct=correct,
                prompt_tokens=prompt_tokens,
                is_callback=getattr(turn, "is_callback", False),
                callback_distance=getattr(turn, "callback_distance", None),
                source_in_context=source_in_context,
                source_turn_index=getattr(turn, "source_turn_index", None),
                referenced_turn_indices=(list(refs) if refs is not None else None),
            ))
        return trace
