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


def judge_prompt(question: str, gold: str, pred: str) -> str:
    """The exact judge prompt (shared by sync + batch judging so they never drift)."""
    return _JUDGE_PROMPT.format(question=question[:2000], gold=gold[:1000],
                                pred=pred[:2000])


def parse_verdict(text: str) -> Optional[float]:
    """Parse a judge completion -> 1.0/0.0, or None if unparseable."""
    try:
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        if m:
            return 1.0 if json.loads(m.group(0)).get("correct") else 0.0
    except Exception:
        return None
    return None


def judge_answer(question: str, gold: str, pred: str, judge_llm,
                 abstention: bool = False) -> Optional[float]:
    """1.0 if ``pred`` is judged correct vs ``gold``, else 0.0. ``None`` if the
    judge errors. For abstention questions (gold says "no answer"), a correct
    prediction is one that declines / says it cannot be determined."""
    if judge_llm is None:
        return None
    if not (pred or "").strip():
        return 0.0
    try:
        text = judge_llm.generate(judge_prompt(question, gold, pred), max_tokens=200)
        return parse_verdict(text)
    except Exception:
        return None


def batch_judge(triples, batch_client, max_tokens: int = 200) -> list:
    """Judge many (question, gold, pred) triples in ONE batch job (-50% cost).

    Returns a list of 0.0/1.0/None aligned to ``triples``. Empty predictions score
    0.0 without a call (same as ``judge_answer``); the rest go to the batch. Uses
    the SAME prompt + parser as ``judge_answer`` so scores are identical to sync.
    ``batch_client`` is a ``GeminiBatchClient``."""
    triples = list(triples)
    out: list = [None] * len(triples)
    call_idx, prompts = [], []
    for i, (q, gold, pred) in enumerate(triples):
        if not (pred or "").strip():
            out[i] = 0.0
            continue
        call_idx.append(i)
        prompts.append(judge_prompt(q, gold, pred))
    if prompts:
        texts = batch_client.generate_many(prompts, max_tokens=max_tokens)
        for j, i in enumerate(call_idx):
            out[i] = parse_verdict(texts[j] if j < len(texts) else "")
    return out
