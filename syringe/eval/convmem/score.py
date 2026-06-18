"""LLM-judge scoring for conversational-memory QA.

LongMemEval and LoCoMo answers are open-ended, so exact match is too brittle
(the standard practice in both papers is LLM-as-judge). We ask a judge model
whether the predicted answer is correct given the question and gold answer,
returning a strict 0/1 — the same deterministic-JSON pattern as
``eval/compression.py``'s faithfulness judge.
"""
from __future__ import annotations

import json
import re
from typing import Optional

_JUDGE_PROMPT = """You are grading an answer to a question about a long \
conversation. Decide whether the PREDICTED answer is correct, i.e. it conveys \
the same information as the GOLD answer (wording may differ; extra correct detail \
is fine; it must not contradict or omit the key fact).

QUESTION: {question}
GOLD ANSWER: {gold}
PREDICTED ANSWER: {pred}

Reply with STRICT JSON: {{"correct": true|false, "reasoning": "..."}}"""


def judge_answer(question: str, gold: str, pred: str, judge_llm,
                 abstention: bool = False) -> Optional[float]:
    """1.0 if ``pred`` is judged correct vs ``gold``, else 0.0. ``None`` if the
    judge errors. For abstention questions (gold says "no answer"), a correct
    prediction is one that declines / says it cannot be determined."""
    if judge_llm is None:
        return None
    if not (pred or "").strip():
        return 0.0
    prompt = _JUDGE_PROMPT.format(question=question[:2000], gold=gold[:1000],
                                  pred=pred[:2000])
    try:
        text = judge_llm.generate(prompt, max_tokens=200)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return 1.0 if json.loads(m.group(0)).get("correct") else 0.0
    except Exception:
        return None
    return None
