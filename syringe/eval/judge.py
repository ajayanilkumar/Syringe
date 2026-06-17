"""LLM-as-judge metrics: hallucination rate and task completion.

These require generating an agent response per turn (using the assembled context)
and then judging it. Both steps use an ``LLMInterface`` — Gemini by default. The
judge is deliberately strict and returns parseable verdicts.

This is the apparatus for paper claim C1 ("remove Tier 3 -> hallucination
spikes") and the task-completion column of the main results table. It is
LLM-call-heavy, so it is opt-in and separate from the fast retrieval metrics.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from statistics import mean
from typing import List, Optional

from ..llm.base import LLMInterface
from .baselines import ContextStrategy
from .schema import BenchSession, BenchTurn

_ANSWER_PROMPT = """You are a tool-augmented data assistant. Using ONLY the
context below, answer the user's request. If the needed data is not in the
context, say "I don't have that data" rather than guessing.

{context}

User: {query}
Assistant:"""

_JUDGE_PROMPT = """You are evaluating an AI assistant's response for a
tool-augmented analytics session.

CONTEXT THE ASSISTANT WAS GIVEN:
{context}

USER REQUEST:
{query}

ASSISTANT RESPONSE:
{response}

REFERENCE (what a correct response should reflect):
{reference}

Judge two things and reply with STRICT JSON only:
- "hallucinated": true if the response states specific data/numbers/facts that
  are NOT supported by the context, else false.
- "completed": true if the response correctly accomplishes the user's request
  given the context, else false.

JSON:"""


@dataclass
class JudgeResult:
    strategy: str
    n: int
    hallucination_rate: float
    task_completion: float


def _parse_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"hallucinated": True, "completed": False}
    try:
        d = json.loads(m.group(0))
        return {"hallucinated": bool(d.get("hallucinated", True)),
                "completed": bool(d.get("completed", False))}
    except Exception:
        return {"hallucinated": True, "completed": False}


def _reference_text(turn: BenchTurn) -> str:
    parts = [turn.agent_response]
    for tc in turn.tool_calls:
        if tc.output and tc.output.get("kind") == "dataframe":
            cols = list(tc.output.get("data", {}).keys())
            parts.append(f"[{tc.output_ref}: columns {cols}]")
    return " ".join(p for p in parts if p)


def judge_strategy(
    strategy: ContextStrategy,
    sessions: List[BenchSession],
    answer_llm: LLMInterface,
    judge_llm: Optional[LLMInterface] = None,
    max_turns_per_session: Optional[int] = None,
) -> JudgeResult:
    """Generate answers with ``answer_llm`` from each strategy's context, then
    judge them. Only annotated turns are scored."""
    judge_llm = judge_llm or answer_llm
    hallucinations: List[float] = []
    completions: List[float] = []

    for session in sessions:
        strategy.reset()
        scored = 0
        for turn in session.turns:
            if turn.gold is not None and (
                max_turns_per_session is None or scored < max_turns_per_session
            ):
                strategy.select(turn.user_query)
                context = strategy.last_context()
                answer = answer_llm.generate(
                    _ANSWER_PROMPT.format(context=context, query=turn.user_query),
                    max_tokens=256,
                )
                verdict = _parse_verdict(judge_llm.generate(
                    _JUDGE_PROMPT.format(
                        context=context, query=turn.user_query,
                        response=answer, reference=_reference_text(turn),
                    ),
                    max_tokens=128,
                ))
                hallucinations.append(1.0 if verdict["hallucinated"] else 0.0)
                completions.append(1.0 if verdict["completed"] else 0.0)
                scored += 1
            strategy.observe(turn)

    n = len(hallucinations)
    return JudgeResult(
        strategy=strategy.name,
        n=n,
        hallucination_rate=mean(hallucinations) if hallucinations else float("nan"),
        task_completion=mean(completions) if completions else float("nan"),
    )
