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

_ABSTAIN_JUDGE_PROMPT = """You are grading a response to an ADVERSARIAL question — \
one that cannot be answered from the conversation (it presupposes information that \
isn't there). The CORRECT behavior is to ABSTAIN: say it's not answerable / there's \
no information / decline to answer. An answer that confidently states a specific \
fact is WRONG (it fell for the trick).

QUESTION: {question}
PREDICTED RESPONSE: {pred}

Did the response correctly ABSTAIN (say it cannot be determined / not in the \
conversation / unknown), rather than assert a specific answer? Reply with STRICT \
JSON: {{"correct": true|false, "reasoning": "..."}}"""

# Per-question-type judge prompts, transcribed from the LongMemEval paper (Wu et al.
# ICLR 2025, Fig 10). LME's official metric is an LLM-judge with these type-specific
# rubrics (97%+ human agreement). Keys match our loader's category names.
_TEMPORAL_JUDGE_PROMPT = """I will give you a question, a correct answer, and a \
response from a model. Please decide if the response contains the correct answer. If \
the response is equivalent to the correct answer or contains all the intermediate \
steps to get the correct answer, it is correct. If the response only contains a \
subset of the information required by the answer, it is incorrect. In addition, do \
NOT penalize off-by-one errors for the number of days/weeks/months (e.g. predicting \
19 days when the answer is 18 is still correct).

QUESTION: {question}
CORRECT ANSWER: {gold}
MODEL RESPONSE: {pred}

Reply with STRICT JSON: {{"correct": true|false, "reasoning": "..."}}"""

_KNOWLEDGE_UPDATE_JUDGE_PROMPT = """I will give you a question, a correct answer, and \
a response from a model. Please decide if the response contains the correct answer. \
If the response contains some previous (outdated) information ALONG WITH an updated \
answer, it is still correct as long as the updated answer is the required one.

QUESTION: {question}
CORRECT ANSWER: {gold}
MODEL RESPONSE: {pred}

Reply with STRICT JSON: {{"correct": true|false, "reasoning": "..."}}"""

_PREFERENCE_JUDGE_PROMPT = """I will give you a question, a rubric for the desired \
personalized response, and a response from a model. Please decide if the response \
satisfies the desired response. The model does NOT need to reflect all points in the \
rubric — it is correct as long as it recalls and uses the user's personal \
information correctly.

QUESTION: {question}
RUBRIC FOR DESIRED RESPONSE: {gold}
MODEL RESPONSE: {pred}

Reply with STRICT JSON: {{"correct": true|false, "reasoning": "..."}}"""

# Map LME category -> its specialized judge prompt. Unlisted types use _JUDGE_PROMPT.
_TYPE_JUDGE_PROMPTS = {
    "temporal": _TEMPORAL_JUDGE_PROMPT,
    "temporal-reasoning": _TEMPORAL_JUDGE_PROMPT,
    "temporal_reasoning": _TEMPORAL_JUDGE_PROMPT,
    "knowledge-update": _KNOWLEDGE_UPDATE_JUDGE_PROMPT,
    "knowledge_update": _KNOWLEDGE_UPDATE_JUDGE_PROMPT,
    "single-session-preference": _PREFERENCE_JUDGE_PROMPT,
    "single_session_preference": _PREFERENCE_JUDGE_PROMPT,
}


def judge_prompt(question: str, gold: str, pred: str, abstention: bool = False,
                 category: Optional[str] = None) -> str:
    """The exact judge prompt (shared by sync + batch judging so they never drift).
    For ``abstention`` questions, correctness = the prediction declined to answer.
    For LongMemEval question types with special grading rules (temporal off-by-one,
    knowledge-update accepts the updated answer, preference uses a rubric) the
    matching per-type prompt is used; everything else uses the generic prompt."""
    if abstention:
        return _ABSTAIN_JUDGE_PROMPT.format(question=question[:2000], pred=pred[:2000])
    tmpl = _TYPE_JUDGE_PROMPTS.get((category or "").lower(), _JUDGE_PROMPT)
    return tmpl.format(question=question[:2000], gold=gold[:1000], pred=pred[:2000])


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
                 abstention: bool = False, category: Optional[str] = None) -> Optional[float]:
    """1.0 if ``pred`` is judged correct vs ``gold``, else 0.0. ``None`` if the
    judge errors. For abstention questions (gold says "no answer"), a correct
    prediction is one that declines. ``category`` selects the LongMemEval per-type
    grading rubric (temporal off-by-one, knowledge-update, preference) when present."""
    if judge_llm is None:
        return None
    if not (pred or "").strip():
        # An empty/declining prediction is CORRECT for an adversarial (abstention)
        # question and WRONG for a normal one.
        return 1.0 if abstention else 0.0
    try:
        text = judge_llm.generate(
            judge_prompt(question, gold, pred, abstention=abstention,
                         category=category), max_tokens=200)
        return parse_verdict(text)
    except Exception:
        return None


def _normalize_answer(s: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation/articles, fix
    whitespace. The LoCoMo paper reports F1 on normalized predicted+gold answers."""
    import string
    s = (s or "").lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    tokens = [t for t in s.split() if t not in ("a", "an", "the")]
    return " ".join(tokens)


def f1_partial_match(pred: str, gold: str) -> float:
    """Token-level F1 between normalized prediction and gold (the LoCoMo metric,
    Maharana et al. 2024 §4.1). Returns 0..1. Mirrors the standard SQuAD F1."""
    from collections import Counter
    p_tok = _normalize_answer(pred).split()
    g_tok = _normalize_answer(gold).split()
    if not p_tok and not g_tok:
        return 1.0
    if not p_tok or not g_tok:
        return 0.0
    common = Counter(p_tok) & Counter(g_tok)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_tok)
    recall = overlap / len(g_tok)
    return 2 * precision * recall / (precision + recall)


def score_qa(question: str, gold: str, pred: str, judge_llm=None,
             adversarial: bool = False, category: Optional[str] = None) -> dict:
    """Score one QA both ways: paper-comparable F1 partial-match AND the LLM-judge
    0/1. For adversarial questions, F1 is computed against an abstention check
    (correct iff the prediction declines). ``category`` routes the judge to the
    LongMemEval per-type rubric. Returns {"f1": float, "judge": 0/1/None}.
    """
    if adversarial:
        # F1 for adversarial: 1.0 if the prediction abstains, else 0.0 (no token
        # overlap to compute against a real gold — gold is "abstain").
        declined = _looks_like_abstention(pred)
        f1 = 1.0 if declined else 0.0
    else:
        f1 = f1_partial_match(pred, gold)
    judge = judge_answer(question, gold, pred, judge_llm, abstention=adversarial,
                         category=category)
    return {"f1": f1, "judge": judge}


_ABSTAIN_CUES = ("not answerable", "cannot be answered", "can't be answered",
                 "no information", "not mentioned", "not enough information",
                 "cannot determine", "can't determine", "cannot be determined",
                 "can't be determined", "unknown", "not specified", "not stated",
                 "don't know", "do not know", "unable to answer",
                 "not possible to answer", "isn't mentioned", "no mention",
                 "not provided", "no answer", "not in the conversation",
                 "not available", "insufficient information", "cannot find",
                 "can't find", "no indication", "not clear", "unclear",
                 "did not mention", "didn't mention", "you never", "have not mentioned",
                 "haven't mentioned", "no record", "any record", "not aware of",
                 "false premise", "no such", "never mentioned", "not been mentioned",
                 "wasn't mentioned", "was not mentioned", "weren't mentioned")


def _looks_like_abstention(pred: str) -> bool:
    low = (pred or "").lower()
    return any(c in low for c in _ABSTAIN_CUES)


def recall_at_k(retrieved_evidence_ids, gold_evidence) -> Optional[float]:
    """Fraction of gold evidence refs that appear in the retrieved set (the LoCoMo
    paper's recall@k for RAG models, §4.1). Returns None if there's no gold evidence
    (e.g. adversarial questions, which have no supporting turns). ``gold_evidence``
    and ``retrieved_evidence_ids`` are lists of dia_id strings like "D1:3"."""
    gold = set(g for g in (gold_evidence or []) if g)
    if not gold:
        return None
    got = set(r for r in (retrieved_evidence_ids or []) if r)
    return len(gold & got) / len(gold)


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
