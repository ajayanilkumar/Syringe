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

from ...core.config import SyringeConfig
from ...core.graph import Syringe
from ...core.types import ToolCallRecord
from ...embeddings.base import EmbeddingModel
from ...llm.base import LLMInterface
from ...utils.tokens import count_tokens
from .loader import CoSQLDialogue, schema_text
from .protocol import CoSQLProtocol
from .score import execute_sql, execution_match

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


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


class SyringeCoSQLContext(CoSQLContext):
    name = "syringe"

    def __init__(self, embedding_model: EmbeddingModel,
                 config: Optional[SyringeConfig] = None,
                 llm: Optional[LLMInterface] = None,
                 retrieval_llm: Optional[LLMInterface] = None):
        self._embedding_model = embedding_model
        # The compact view drops the cluster-summary section, so don't waste
        # budget assembling it — reallocate to referenced turns/artifacts (the
        # prior queries the next SQL turn actually needs).
        self._config = config or SyringeConfig(
            context_budget=3000, generate_summaries=False,
            budget_allocation={
                "cluster_summaries": 0.0,
                "recent_context": 0.30,
                "referenced_turns": 0.40,
                "referenced_artifacts": 0.30,
            },
        )
        self._llm = llm
        # v3 cascade reasoning LLM; defaults to the generation LLM so notebooks
        # that already pass a Gemini llm exercise the cascade with no extra wiring.
        self._retrieval_llm = retrieval_llm or llm

    def reset(self, database_id, cosql_dir):
        self.sg = Syringe(protocol=CoSQLProtocol(),
                          embedding_model=self._embedding_model,
                          config=self._config, llm=self._llm,
                          retrieval_llm=self._retrieval_llm)

    def context(self, question):
        # Compact view: lean prior-queries/result-shape block, no chat-prose
        # session overview (which is noise for SQL generation).
        return self.sg.draw(question).to_string(view="compact")

    def record(self, question, sql, rows):
        self.sg.inject(
            user_query=question,
            tool_calls=[ToolCallRecord("sql_executor", {"sql": sql}, "")],
            agent_response=sql,
            tool_outputs=[rows],
        )


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

_PROMPT = """You are a text-to-SQL assistant for a conversational database session.
Given the database schema, the prior turns, and the current question, output the
single SQLite query that answers the CURRENT question. The question may depend on
earlier turns (follow-ups, references like "those", "the previous result").

{schema}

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
            history_block = f"Prior turns:\n{hist}\n\n" if hist.strip() else ""
            prompt = _PROMPT.format(schema=schema, history_block=history_block,
                                    question=turn.utterance)
            prompt_tokens = count_tokens(prompt)
            try:
                pred_sql = extract_sql(self.llm.generate(prompt, max_tokens=512))
            except Exception as e:
                trace.error = f"gen error: {e}"
                pred_sql = ""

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
            ))
        return trace
