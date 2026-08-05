"""Checkpointed convmem runner: replay sessions -> assemble context -> answer -> judge.

One checkpoint record per (condition, sample). The metric ``reward`` is the
sample's mean QA accuracy (LLM-judged); we also record per-category breakdown and
avg prompt tokens, so we can report accuracy AND token efficiency (the expected
SessionGraph win on long multi-session histories).
"""
from __future__ import annotations

import re
from statistics import mean
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from ...utils.tokens import count_tokens
from .agent import ConvContextManager, ConvQAResult
from .loader import ConvSample
from .score import judge_answer


class ConAnswer(BaseModel):
    """Structured Chain-of-Note answer. Keeps the CoN reasoning benefit (the
    model still annotates passages via ``notes``) but returns the final answer
    in a TYPED field — no free-text parsing, so the [Note N] scratchpad can
    never leak in as the answer.

    ``abstain`` handles the adversarial 'never happened' case explicitly; when
    True the scorer treats it as an abstention regardless of ``answer``."""

    notes: List[str] = Field(
        default_factory=list,
        description="One short note per passage: the relevant fact it holds, or "
                    "'not relevant'. This is the chain-of-note reasoning.")
    date_resolution: str = Field(
        default="",
        description="If the question is about WHEN something happened and the "
                    "relevant passage describes it relative to the passage's own "
                    "date tag (e.g. a passage dated [8 May 2023] says the event "
                    "happened 'yesterday'), compute the ABSOLUTE date here by "
                    "shifting from that tag: 'yesterday' = tag minus 1 day, "
                    "'last week' = tag minus ~7 days, 'N years ago' = tag year "
                    "minus N. State the arithmetic, e.g. 'tag 8 May 2023, "
                    "yesterday -> 7 May 2023'. Leave empty for non-temporal "
                    "questions. NEVER answer a date question with the tag date "
                    "when the event was described as relative to it.")
    abstain: bool = Field(
        default=False,
        description="True iff the question asks about something that did NOT "
                    "happen / has no support in the passages.")
    answer: str = Field(
        default="",
        description="The concise factual answer — a short phrase, name, date, or "
                    "comma-separated list. NOT a full sentence. For date "
                    "questions, use the absolute date from date_resolution (not "
                    "the raw passage tag). Empty if abstaining or if the passages "
                    "don't contain the answer.")

_ANSWER_PROMPT = """You are answering a question about a long conversation, using \
the assembled memory below. Answer concisely and factually. If the memory does \
not contain the answer, say you don't know.

# Memory
{context}

# Question
{question}

# Answer"""

# Chain-of-Note reading prompt (LongMemEval §5.5 / CoN-RAG).
# Two-step: (1) annotate each passage with a note → (2) synthesize the answer.
# Even with perfect recall, structured reading gives +10 points over flat prompting.
_CON_PROMPT = """You are given retrieved memory passages and a question. \
Read each passage carefully and write a short note about whether and how it helps \
answer the question. Then give your final answer.

# Memory Passages
{context}

# Question
{question}

Instructions:
1. For each passage, write one note: what relevant fact (if any) it contains for the question.
   Format: [Note N]: <what this passage tells us relevant to the question, or "not relevant">
2. After ALL notes, write:
   ANSWER: <your concise factual answer — a short phrase or date, not a full sentence>
   If no passage contains the answer, write: ANSWER: I don't know.
   If the question asks about something that didn't happen, write: ANSWER: [abstain]

---
Example A (single-hop, fact recall):
Passage 1: "Alex mentioned he started a new job at a hospital as a nurse."
Passage 2: "Alex talked about his weekend hiking trip to Yosemite."
Question: Where does Alex work?
[Note 1]: Alex started a job at a hospital as a nurse — directly answers the question.
[Note 2]: Not relevant — hiking trip, no job information.
ANSWER: A hospital (as a nurse)

Example B (temporal, date recall):
Passage 1: "On 12 March 2023, Maya said she submitted her PhD thesis."
Passage 2: "Maya mentioned she defended her thesis successfully."
Question: When did Maya submit her PhD thesis?
[Note 1]: Maya submitted on 12 March 2023 — exact date provided.
[Note 2]: Mentions defence success but no submission date.
ANSWER: 12 March 2023

Example C (multi-hop, evidence chaining):
Passage 1: "Sam runs the local youth soccer league every Saturday."
Passage 2: "The soccer league raises money for the city children's hospital."
Question: What cause does Sam's weekend activity support?
[Note 1]: Sam's Saturday soccer league is mentioned — connects to the cause indirectly.
[Note 2]: The soccer league raises money for the children's hospital — completes the chain.
ANSWER: The city children's hospital

Example D (knowledge-update — use the most recent fact):
Passage 1: "In January, Jordan's best 5K time was 28 minutes."
Passage 2: "Jordan ran a personal best of 24 minutes 10 seconds at the April race."
Question: What is Jordan's personal best 5K time?
[Note 1]: January time of 28 minutes — an earlier record, now superseded.
[Note 2]: April result of 24:10 — the more recent personal best.
ANSWER: 24 minutes 10 seconds

Example E (adversarial / never happened — abstain):
Passage 1: "Lisa talked about planning a trip to Japan next year."
Passage 2: "Lisa said she's been saving money for the trip."
Question: Did Lisa visit Japan?
[Note 1]: Lisa planned a future trip to Japan — not yet taken.
[Note 2]: Saving money for the trip — still future.
ANSWER: [abstain]

Example F (temporal — GROUND a relative reference to the passage's [date] tag):
Passage 1: "[7 May 2023] Caroline: I went to a support group yesterday."
Question: When did Caroline go to the support group?
[Note 1]: The turn is dated 7 May 2023. When the event is described relative to
that turn ("yesterday"/"last week"), answer with the turn's own [date] as the
absolute anchor. Give the absolute date; never answer "yesterday".
ANSWER: 7 May 2023

Example G (be TERSE — give only the asked-for fact, no restating the question):
Passage 1: "Marcus said he adopted a rescue greyhound named Pixel in the spring."
Question: What is the name of Marcus's dog?
[Note 1]: The dog's name is Pixel.
[Note 2]: (no other passage)
ANSWER: Pixel

Example H (aggregation — gather ALL matching items into a short list):
Passage 1: "Nadia said she finished reading 'Dune' last month."
Passage 2: "Nadia mentioned she's now halfway through 'Project Hail Mary'."
Question: What books has Nadia read or been reading?
[Note 1]: 'Dune' — finished.
[Note 2]: 'Project Hail Mary' — in progress.
ANSWER: "Dune", "Project Hail Mary"
---

Notes and answer:"""


# Matches an ANSWER marker anywhere on a line, tolerating markdown/format noise:
# "ANSWER:", "**Answer:**", "Final answer -", "### ANSWER —", etc.
_ANSWER_RE = re.compile(
    r"(?:\*{0,2})\s*(?:final\s+)?answer\s*(?:\*{0,2})\s*[:\-—]\s*(.+)",
    re.IGNORECASE)
_NOTE_RE = re.compile(r"^\s*(?:\[?\s*note\s*\d+\s*\]?|\*|-)\s*[:.\)]?", re.IGNORECASE)


def _parse_con_answer(output: str):
    """Extract the final answer from Chain-of-Note output.

    Robust to formatting drift (markdown bold, 'Final answer -', mid-line
    markers) that gpt-5.x/other models introduce. Returns the answer string, or
    ``None`` to signal the caller that no answer marker was found — the caller
    must NOT fall back to raw output, since that leaks the [Note N] scratchpad
    as the 'answer' (the parser-leak bug)."""
    if not output:
        return None
    # Prefer the LAST answer marker (the synthesized answer comes after notes).
    for line in reversed(output.splitlines()):
        m = _ANSWER_RE.search(line)
        if m:
            ans = m.group(1).strip().strip("*").strip()
            if ans:
                return ans
    return None


def _strip_notes(text: str) -> str:
    """Drop [Note N]/bullet scratchpad lines, keeping only prose — a last-resort
    cleanup when no ANSWER marker was produced, so we return the model's actual
    content rather than its reasoning notes. If EVERYTHING is notes, returns ""
    (the caller then defaults to "I don't know." rather than leaking notes)."""
    if not text:
        return ""
    kept = [ln.strip() for ln in text.splitlines()
            if ln.strip() and not _NOTE_RE.match(ln)]
    return " ".join(kept).strip()


_CON_RETRY_PROMPT = """Your previous response did not include an ANSWER: line. \
Based on your notes, give a final answer now.

ANSWER: <your concise answer, or "I don't know" if the memory doesn't contain it>"""


def answer_question(agent_llm, context: str, question: str,
                    max_tokens: int = 512,
                    use_chain_of_note: bool = True,
                    con_top_k: Optional[int] = None) -> str:
    """Answer ``question`` from assembled ``context`` with the agent LLM.

    When ``use_chain_of_note=True`` (default), uses the Chain-of-Note reading
    strategy: annotate each passage → synthesize answer.

    ``con_top_k``: OPTIONAL hard cap on the number of context lines the reader
    sees. Default ``None`` (no cap): ``draw()`` already budget-selects the
    relevant turns (``context_budget``), so an extra line-cap here just discards
    evidence Syringe deliberately retrieved — the root cause of the
    high-recall/low-answer gap in accumulation runs (many turns/draw → the gold
    turn fell past the old cap of 12 and the reader answered "I don't know").
    Set an int only to deliberately stress a smaller reading window.
    """
    import time as _time
    from ...observability import emit_agent_exchange

    if not use_chain_of_note:
        prompt = _ANSWER_PROMPT.format(context=context or "(empty)", question=question)
        _t0 = _time.time()
        try:
            ans = agent_llm.generate(prompt, max_tokens=max_tokens).strip()
        except Exception as e:
            ans = f"[answer error: {e}]"
        emit_agent_exchange("convmem", prompt, ans, started_at=_t0,
                            question=question, reader="plain")
        return ans

    ctx = context or "(empty)"
    if con_top_k is not None:
        lines = [l for l in ctx.splitlines() if l.strip()]
        if len(lines) > con_top_k:
            ctx = "\n".join(lines[:con_top_k])
    prompt = _CON_PROMPT.format(context=ctx, question=question)

    def _con_answer() -> str:
        # Structured path (preferred): the model returns a typed ConAnswer, so the
        # answer arrives in a dedicated field — no free-text parsing, the [Note N]
        # scratchpad can never leak in. generate_structured is native for
        # OpenAI/Gemini and degrades to prompt-embedded-JSON for other providers.
        try:
            result = agent_llm.generate_structured(prompt, ConAnswer, max_tokens=max_tokens)
            if isinstance(result, ConAnswer):
                if result.abstain:
                    return "[abstain]"
                ans = (result.answer or "").strip()
                if ans:
                    return ans
                # Empty answer without abstain -> the model found nothing usable.
                return "I don't know."
        except Exception:
            pass  # fall through to the text path below

        # Fallback: plain generate + robust text parse (for LLMs whose structured
        # mode is unavailable/unreliable, e.g. the offline ExtractiveLLM).
        try:
            raw = agent_llm.generate(prompt, max_tokens=max_tokens).strip()
            answer = _parse_con_answer(raw)
            if answer is None:
                retry = agent_llm.generate(
                    prompt + "\n\n" + raw + "\n\n" + _CON_RETRY_PROMPT,
                    max_tokens=64).strip()
                answer = _parse_con_answer(retry)
                if answer is None:
                    answer = _strip_notes(retry) or _strip_notes(raw) or "I don't know."
            return answer
        except Exception as e:
            return f"[answer error: {e}]"

    _t0 = _time.time()
    ans = _con_answer()
    emit_agent_exchange("convmem", prompt, ans, started_at=_t0,
                        question=question, reader="chain_of_note")
    return ans


def run_sample(sample: ConvSample, agent_llm, judge_llm,
               cm: ConvContextManager) -> List[ConvQAResult]:
    """Replay the sample's sessions into ``cm``, then answer + score each QA with
    THREE metrics: LLM-judge 0/1 (back-compat), F1 partial-match (the LoCoMo paper
    metric), and retrieval recall@k vs gold evidence turns."""
    from .score import score_qa, recall_at_k

    cm.reset()
    # content -> dia_id substring map: the FALLBACK recall probe for verbatim baselines
    # (they store text as-is). Systems that paraphrase (Syringe) report real provenance
    # via injected_provenance(), bypassing this. Keyed on a distinctive content prefix.
    content_to_dia = {}
    for sess in sample.sessions:
        date = getattr(sess, "timestamp", None)
        for turn in sess.turns:
            content = (turn.get("content") or "").strip()
            if not content:
                continue  # never feed empty content (embedders reject it)
            dia = turn.get("dia_id")
            # Date stamped INLINE on EVERY turn (not just the session head): LoCoMo
            # answers are temporal and selective retrieval may surface a later evidence
            # turn without the head, leaving "yesterday" unanchored otherwise.
            stamped = f"[{date}] {content}" if date else content
            if dia:
                content_to_dia[stamped[:60]] = dia
            cm.record(turn.get("role", "user"), stamped,
                      dia_id=dia, date=date)

    results: List[ConvQAResult] = []
    for qa in sample.qa:
        ctx = cm.context(qa.question)
        prompt_tokens = count_tokens(ctx) + count_tokens(qa.question)
        pred = answer_question(agent_llm, ctx, qa.question)
        is_abst = bool(getattr(qa, "adversarial", False))
        sc = score_qa(qa.question, qa.answer, pred, judge_llm, adversarial=is_abst,
                      category=qa.category)
        # recall@k: which gold-evidence turns' content appears in the retrieved ctx?
        retrieved_dia = [dia for pref, dia in content_to_dia.items() if pref in ctx]
        rec = recall_at_k(retrieved_dia, getattr(qa, "evidence", None))
        results.append(ConvQAResult(
            qid=qa.qid or "", category=qa.category,
            correct=(sc["judge"] if sc["judge"] is not None else 0.0),
            prompt_tokens=prompt_tokens, pred=pred,
            f1=sc["f1"], recall_at_k=rec))
    return results


def run_convmem_checkpointed(checkpoint, conditions: Dict[str, Callable[[], ConvContextManager]],
                             samples: List[ConvSample], agent_llm, judge_llm,
                             progress: bool = True):
    """Resumable run over (condition x sample). ``conditions`` maps name -> a
    zero-arg ConvContextManager factory. Returns the checkpoint."""
    from ..api_guard import APIUnavailable
    from ..spend import BudgetExceeded
    from ..checkpoint import CheckpointRecord

    total = len(conditions) * len(samples)
    done = 0
    for cond_name, factory in conditions.items():
        for s in samples:
            tid = s.sample_id
            # is_complete: retry samples whose previous attempt errored
            # (see JSONLCheckpoint.is_complete).
            if checkpoint.is_complete(cond_name, tid):
                done += 1
                continue
            from ...observability import span
            with span("eval.convmem.sample", condition=cond_name, sample_id=tid) as _sp:
                try:
                    res = run_sample(s, agent_llm, judge_llm, factory())
                    accs = [r.correct for r in res]
                    f1s = [r.f1 for r in res if r.f1 is not None]
                    recs = [r.recall_at_k for r in res if r.recall_at_k is not None]
                    by_cat: Dict[str, List[float]] = {}
                    by_cat_f1: Dict[str, List[float]] = {}
                    for r in res:
                        by_cat.setdefault(r.category or "all", []).append(r.correct)
                        if r.f1 is not None:
                            by_cat_f1.setdefault(r.category or "all", []).append(r.f1)
                    metrics = {
                        "reward": mean(accs) if accs else 0.0,         # LLM-judge (back-compat)
                        "f1": mean(f1s) if f1s else 0.0,               # paper metric
                        "recall_at_k": mean(recs) if recs else None,   # retrieval recall
                        "n_qa": len(res),
                        "avg_prompt_tokens": mean([r.prompt_tokens for r in res]) if res else 0.0,
                        "by_category": {k: mean(v) for k, v in by_cat.items()},
                        "by_category_f1": {k: mean(v) for k, v in by_cat_f1.items()},
                        "n_turns": s.n_turns,
                    }
                    checkpoint.append(CheckpointRecord(cond_name, tid, metrics=metrics))
                except (APIUnavailable, BudgetExceeded):
                    # Fatal by design: the API is down or the cap is spent.
                    # Recording these as a per-unit 0.0 would convert an
                    # infrastructure failure into a scored model failure and
                    # burn the rest of the run doing it. Halt at the last
                    # checkpoint instead; re-running resumes.
                    raise
                except Exception as e:
                    _sp.mark_degraded(e, sample_id=tid)
                    checkpoint.append(CheckpointRecord(cond_name, tid, metrics={"reward": 0.0},
                                                       error=str(e)[:300]))
            done += 1
            if progress:
                last = checkpoint.records()[-1]
                m = last.metrics
                r = m.get("reward"); f1 = m.get("f1"); rec = m.get("recall_at_k")
                rec_s = f" recall@k={rec:.2f}" if rec is not None else ""
                print(f"[{done}/{total}] {cond_name} {tid}: "
                      f"f1={f1:.2f} judge={r:.2f}{rec_s} "
                      f"qa={m.get('n_qa')} turns={m.get('n_turns')}"
                      + (f" ERR={last.error}" if last.error else ""))
    return checkpoint
