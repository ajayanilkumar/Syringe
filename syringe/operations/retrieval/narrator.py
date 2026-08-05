"""Context narrator — the final read-path stage.

One structured LLM call sees every retrieved turn and artifact at once and
composes the dose against a token contract.

WHY THIS EXISTS
Dose assembly used to be three separate mechanisms, none of which could see the
whole picture:

  * the artifact fragmenter judged each artifact in isolation, so it could not
    tell that two of them were byte-identical — it recorded "duplicate of the
    same result; include for recall redundancy" and shipped both;
  * the completeness check could only ADD turns, and self-skipped once the dose
    passed 15% of budget — disabling itself on exactly the bloated doses where a
    missing turn mattered;
  * ``budget_allocation`` split the budget by fixed fractions (turns .35,
    artifacts .25, clusters .15, recent .15) regardless of where the answer was,
    then a greedy fill dropped whatever hung off the end.

A single writer that can see all the evidence can drop the duplicate, spend the
budget where the answer actually is, and record what it left out.

WHAT IT DOES NOT DO
It never rewrites an artifact. It names the artifacts worth showing and they are
rendered verbatim from the store — paraphrasing a tool result would defeat the
artifact tier, which is the one part of the system that is demonstrably working.

FAILURE
The narrator is load-bearing, so it is not written with a lazy fallback:
malformed output is repaired where possible, the call is retried, and only after
that does behaviour depend on ``config.narrator_strict``. Either way the outcome
is recorded loudly in the cascade trace — a draw that silently fell back to
concatenation while claiming to be narrated is the failure mode worth avoiding.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from ...schemas import NarratedDose, NarratedTurn
from ...observability import safe_call
from ...utils.tokens import count_tokens
from ...utils.tracelog import log_step

if TYPE_CHECKING:
    from ...core.graph import Syringe


class NarratorError(RuntimeError):
    """Raised when the narrator cannot produce a valid dose and
    ``config.narrator_strict`` is set."""


# The narrator's summary field, in two modes.
#
# ANSWER mode (default): the narrator has seen every piece of retrieved evidence
# and is the last stage before the agent, so it is the best-placed component to
# state what the evidence actually says. The agent still writes the reply; this
# is the memory system handing over a conclusion rather than a pile of turns.
#
# ORIENT mode is the ablation arm. Report which one produced a number: a dose
# that contains a stated answer is a materially different treatment from one
# that contains only evidence, and baselines supply evidence only.
_ANSWER_SUMMARY = """ANSWER THE QUERY, directly, from the evidence above. Lead \
with the answer itself -- a date, a name, a value, a list -- then the one or two \
facts that establish it. Keep names, numbers and quoted values EXACTLY as written.

TIME: every turn is shown with its date. When the evidence states time RELATIVE to \
that date, COMPUTE THE ABSOLUTE VALUE and lead with it. Do not describe the \
relationship -- "the previous year relative to her statement on 8 May 2023" is not \
an answer, "2022" is. Worked examples: "yesterday" on a turn dated 8 May 2023 is \
7 May 2023; "last year" on a turn dated 8 May 2023 is 2022; "last Friday" on a turn \
dated 14 August 2023 is 11 August 2023. State the resolved value first, and you may \
add the original wording in brackets after it.

LISTS: when the query asks what someone does, in what WAYS, or for all of \
something, the answer is the COMPLETE set the evidence supports -- give every \
distinct item, not the first or the best. A partial list read as a whole one is a \
wrong answer, not a short one.

If the evidence does NOT answer the query, say so plainly and say what is missing \
-- never guess, and never pad with what the thread is generally about. If the \
query is not a question, state what has been established that bears on it."""

_ORIENT_SUMMARY = """one or two sentences orienting the agent: what thread this \
is and what has been established. Do not restate the turns."""

_PROMPT = """You are assembling the context an agent will use to answer ONE query.
You can see every piece of evidence that was retrieved. Write the briefing.

QUERY (already resolved to self-contained form -- pronouns/ellipsis from the raw \
utterance are already filled in; every name here is the actual subject):
{query}

WHY THIS THREAD WAS ROUTED HERE (the router's own reasoning -- context, not \
instruction; it may name the specific sub-topic the query is really after):
{router_reasoning}

QUERY SHAPE: {query_shape_upper} (decided upstream at routing time; do not \
re-decide, apply it):
{query_shape_instruction}

RETRIEVED TURNS:
{turns}

AVAILABLE ARTIFACTS (tool outputs; shown truncated — they render in full if you \
include them):
{artifacts}

TOKEN BUDGET: about {budget} tokens for everything you write.

Produce:
1. summary — {summary_instruction}
2. turns — the evidence that actually helps answer the query, MOST USEFUL FIRST. \
For each, give its EXACT turn_id and one or two sentences of what it contributes. \
Keep names, numbers, dates and quoted values EXACTLY as written. DEDUPLICATE: if \
two turns say the same thing, emit ONE. Apply the QUERY SHAPE above: for a \
POINTED query a shorter, sharper context is better than a complete one; for an \
AGGREGATING query keep every turn that contributes a DISTINCT item, since \
dropping one silently truncates the answer rather than just shortening it.
3. artifact_ids — EXACT ids of artifacts whose actual VALUES the agent needs. \
Each is listed with what it costs to include; that cost comes out of the same \
budget as your turns, so an artifact you include is evidence you cannot write. \
Include one only when the answer depends on reading the actual output — not to \
show your work, and not because a turn happens to have one. Omit near-\
duplicates: if two hold the same rows, take the better one. Artifacts are \
rendered VERBATIM from the store, so you never need to copy their contents into \
a turn.
4. omitted — one line on what you deliberately left out.

Turns marked (recent) are the latest turns in the conversation.{recent_policy} \
You are the last stage — whatever you leave out does not reach the agent.

FIRST, SET `answerable`. Before writing anything else, decide whether the \
retrieved turns answer THIS query, and record it in the `answerable` field. \
Reason it through in this order:

  STEP 1 - What exactly is being asked? Name the SUBJECT (who/what), the \
ATTRIBUTE (the specific fact wanted), and any TIME or PLACE constraint.
  STEP 2 - For each retrieved turn, does it state that attribute, about that \
subject, within that constraint? A turn can be on-topic and still not do this.
  STEP 3 - Can the attribute be derived by combining turns, or by simple \
arithmetic on dates/counts they state? Derivable counts as answerable.
  STEP 4 - Only if no turn states it and it cannot be derived, set \
answerable=False.

Set answerable=False for a SPECIFIC, NAMEABLE mismatch -- wrong subject, \
unsupported premise, or the attribute simply absent. Do NOT set it False \
merely because the evidence is thin, indirect, partial, or you feel unsure: if \
a turn supports a reasonable answer, ANSWER IT. A wrong answer costs one \
question; a needless refusal also costs one question, so refusing is not the \
safe choice.

WORKED EXAMPLES (illustrative; unrelated to any real conversation):

  Query: "How long has Priya worked at the bakery?"
  Turns: Priya says she started at the bakery in March 2019; the turn is dated \
June 2023.
  -> answerable=TRUE. Not stated outright, but derivable: about 4 years.

  Query: "What did Priya say about her sister's wedding?"
  Turns: Priya discusses her BROTHER's wedding in detail.
  -> answerable=FALSE. Wrong subject -- brother, not sister. \
unanswerable_reason: "The turns describe Priya's brother's wedding; nothing \
mentions a sister's wedding."

  Query: "Why did Priya quit her job at the bakery?"
  Turns: Priya mentions she now works at a bookshop.
  -> answerable=FALSE. Unsupported premise: a job change is recorded, but no \
turn gives a REASON, and 'quit' is not established.

  Query: "What kind of bread does Priya bake?"
  Turns: Priya mentions baking sourdough on Fridays and says rye is harder to \
get right.
  -> answerable=TRUE. Partial and scattered, but the turns do state it. \
Thin evidence is still evidence.

  Query: "How often does Priya visit her parents?"
  Turns: Priya mentions visiting her parents last weekend and that she misses \
them.
  -> answerable=FALSE. The attribute asked for is FREQUENCY; the turns give a \
single occasion. One instance is not a rate.

When answerable=False, fill `unanswerable_reason` with one sentence naming what \
the turns DO cover versus what was asked, make `summary` say plainly that memory \
does not answer this, and keep only turns that show what IS known (an empty \
`turns` list is acceptable here -- it will not be treated as a failure).
Reporting "not answerable from memory" is a CORRECT outcome when the mismatch is \
real. An agent that declines on a genuine mismatch is right; one that answers \
from mismatched evidence is confidently wrong. But an agent that declines when \
the evidence DOES support an answer has simply lost the question.

Be dense and specific. Every sentence must earn its place."""

_SHAPE_INSTRUCTIONS = {
    "pointed": (
        "Usually one or two turns earn a place. Every extra turn dilutes the "
        "briefing, so do not keep one \"just in case\" — it must carry "
        "information the query needs."),
    "aggregating": (
        "Keep EVERY turn contributing a DISTINCT item to the answer, however "
        "many that is. Dropping one does not make the answer shorter, it makes "
        "it WRONG — the agent reports part of the list as though it were all "
        "of it."),
}


_RECENT_POLICY_JUDGE = (
    " They are NOT privileged: keep one only if it helps answer THIS query, and"
    " drop it otherwise.")

# Short sessions (tau2 median 5 turns, 94% single-cluster) have no long-range
# structure to retrieve -- recency IS the signal, which is why a plain
# recent-history baseline outscores retrieval there (0.254 vs 0.184). Telling
# the narrator to drop recent turns unless they "earn" a place discards the
# only context that exists. Below this many turns in memory, keep them.
_RECENT_POLICY_KEEP = (
    " Memory is SHORT here, so these are the main context that exists: KEEP them"
    " unless a turn is plainly irrelevant to the query, and prefer them over"
    " dropping context to save budget.")


def _render_turn_for_narrator(turn, max_chars: int = 400) -> str:
    """Render a turn for the narrator, PREFIXED WITH ITS DATE when it has one.

    The dose renderer stamps the date on its own, so the narrator never saw it --
    which made "resolve relative time against the dates shown" impossible to
    follow. Measured: asked "When did Caroline go to the LGBTQ support group?"
    with the turn dated 8 May 2023 reading "...support group yesterday", the
    narrator answered "yesterday" because that was genuinely all it had.
    """
    from ...core.messages import render_turn
    return render_turn(turn, max_chars=max_chars)   # render_turn owns the date prefix


def _collect(memory, syringe: "Syringe") -> Tuple[List, List]:
    """(turn_items, artifact_ids) — EVERY artifact carried by a retrieved turn.

    There is no upstream artifact filter any more: the fragmenter is deleted, so
    the narrator sees every candidate and decides. Nothing reaches the dose that
    it did not name.
    """
    turn_items, artifact_ids = [], []
    for it in memory.items:
        if it.source_turn_id is not None:
            turn_items.append(it)
    for it in turn_items:
        t = syringe.turns.get(it.source_turn_id)
        for aid in (getattr(t, "artifact_ids", None) or []):
            if aid not in artifact_ids:
                artifact_ids.append(aid)
    return turn_items, artifact_ids


def _validate(out: NarratedDose, valid_turn_ids: set, valid_artifact_ids: set
              ) -> Tuple[NarratedDose, List[str]]:
    """Repair what can be repaired; report what was wrong.

    A model that invents a turn_id or an artifact id would otherwise put
    unsourceable text in front of the agent, so anything unrecognised is dropped
    rather than trusted.
    """
    problems: List[str] = []
    kept: List[NarratedTurn] = []
    seen = set()
    for nt in (out.turns or []):
        if nt.turn_id not in valid_turn_ids:
            problems.append(f"unknown turn_id {nt.turn_id}")
            continue
        if nt.turn_id in seen:
            problems.append(f"duplicate turn_id {nt.turn_id}")
            continue
        if not (nt.content or "").strip():
            problems.append(f"empty content for turn {nt.turn_id}")
            continue
        seen.add(nt.turn_id)
        kept.append(nt)
    out.turns = kept

    aids, seen_a = [], set()
    for aid in (out.artifact_ids or []):
        if aid not in valid_artifact_ids:
            problems.append(f"unknown artifact id {aid}")
            continue
        if aid in seen_a:
            continue
        seen_a.add(aid)
        aids.append(aid)
    out.artifact_ids = aids
    return out, problems


def _enforce_budget(out: NarratedDose, budget: int,
                    art_cost: Optional[Dict[str, int]] = None) -> Tuple[NarratedDose, int]:
    """Trim narrated turns (most-useful-first order) until the dose fits.

    The prompt states the budget, but a token limit expressed in a prompt is a
    request. Turns are ordered by usefulness, so truncation drops the least
    useful — and the summary is never cut, since it carries the answer.

    Artifacts are charged FIRST, at their real rendered cost. They are added to
    the dose after narration, so leaving them out of the accounting let a
    4000-token contract ship 5500 tokens — and on a benchmark where every turn
    carries a result table that is most of the dose arriving unbudgeted.
    """
    art_cost = art_cost or {}
    spent = count_tokens(out.summary or "")
    kept_arts, art_spend = [], 0
    for aid in out.artifact_ids:
        c = art_cost.get(aid, 0)
        if spent + art_spend + c > budget and kept_arts:
            break
        kept_arts.append(aid)
        art_spend += c
    out.artifact_ids = kept_arts
    spent += art_spend
    kept: List[NarratedTurn] = []
    for nt in out.turns:
        cost = count_tokens(nt.content) + 4          # id/formatting overhead
        if spent + cost > budget and kept:
            break
        kept.append(nt)
        spent += cost
    out.turns = kept
    return out, spent


def run_narrator(query: str, memory, syringe: "Syringe",
                 budget: Optional[int] = None,
                 router_reasoning: str = "",
                 query_shape: str = "pointed") -> Optional[NarratedDose]:
    """Compose the dose. Returns ``None`` when narration is off or there is
    nothing to narrate; raises ``NarratorError`` only under ``narrator_strict``.

    ``query`` MUST be the router's ``resolved_query`` (see graph.py's
    ``_memory_to_dose``) — a narrator composing against a raw pronoun-laden
    query cannot judge relevance any better than the selector could.
    ``router_reasoning``/``query_shape`` are the router's own judgment, passed
    through instead of the narrator re-deriving "is this aggregating?" cold."""
    cfg = syringe.config
    if not getattr(cfg, "use_narrator", False) or memory.is_empty():
        return None

    turn_items, artifact_ids = _collect(memory, syringe)
    if not turn_items:
        return None

    budget = int(budget or getattr(cfg, "narrator_budget", 0)
                 or getattr(cfg, "context_budget", 8000))

    rendered_turns, valid_turn_ids = [], set()
    for it in turn_items:
        t = syringe.turns.get(it.source_turn_id)
        if t is None:
            continue
        valid_turn_ids.add(it.source_turn_id)
        reason = (it.reasoning or "").strip()
        tag = " (recent)" if reason.startswith("recent") else ""
        # Selector reasoning propagated forward, not just logged: WHY the
        # selector kept this turn is exactly what the narrator needs to decide
        # whether it still earns a place under a token budget -- without it the
        # narrator re-derives relevance from the turn text alone, blind to what
        # the prior stage already concluded.
        reason_tag = f" (selector: {reason})" if reason and not tag else ""
        rendered_turns.append(
            f"[turn {it.source_turn_id}]{tag}{reason_tag} {_render_turn_for_narrator(t)}")

    # Each artifact is offered with the EXACT token cost of including it, since
    # that is what it will cost in the dose -- rendered verbatim from the store,
    # never paraphrased. Without the number "include one only if the answer
    # depends on it" is a blind choice: a preview looks the same whether the
    # artifact behind it is 40 tokens or 600.
    rendered_arts, valid_artifact_ids, art_cost = [], set(), {}
    for aid in artifact_ids:
        a = syringe.artifacts.get(aid)
        if a is None:
            continue
        valid_artifact_ids.add(aid)
        cost = count_tokens(safe_call(
            syringe.protocol.render_artifact_for_context, a,
            fallback=(a.compact_repr or ""), name="render_artifact_for_context"))
        art_cost[aid] = cost
        rendered_arts.append(
            f"[{aid}] (from turn {a.turn_id}; ~{cost} tokens to include) "
            f"{(a.compact_repr or '')[:200]}")

    shape = query_shape if query_shape in _SHAPE_INSTRUCTIONS else "pointed"
    prompt = _PROMPT.format(
        query=query,
        router_reasoning=router_reasoning.strip() or "(none given)",
        query_shape_upper=shape.upper(),
        query_shape_instruction=_SHAPE_INSTRUCTIONS[shape],
        turns="\n".join(rendered_turns) or "(none)",
        artifacts="\n".join(rendered_arts) or "(none)",
        budget=budget,
        summary_instruction=(_ANSWER_SUMMARY
                             if getattr(cfg, "narrator_answers", True)
                             else _ORIENT_SUMMARY),
        # Recency policy depends on how much memory there IS. Below the
        # threshold the recent turns are essentially all the context available,
        # so instructing the narrator to drop them unless they earn a place
        # throws away the only signal -- which is why a plain recent-history
        # baseline beats retrieval on short-session benchmarks.
        recent_policy=(_RECENT_POLICY_KEEP
                       if len(getattr(syringe, "turns", {}) or {}) <=
                          int(getattr(cfg, "short_memory_turns", 12))
                       else _RECENT_POLICY_JUDGE),
    )

    attempts = max(1, int(getattr(cfg, "narrator_retries", 2)))
    last_err = ""
    for attempt in range(attempts):
        try:
            # Light tier: the narrator composes/trims already-retrieved evidence
            # against a token budget -- a narrower task than the reasoning tier's
            # job (Stage A ingest, cluster routing), which decide the SESSION's
            # structure. See turn_selector.py for the same tier choice.
            out = syringe.summary_llm.generate_structured(
                prompt, NarratedDose,
                max_tokens=int(getattr(cfg, "narrator_max_tokens", 1200)))
            out, problems = _validate(out, valid_turn_ids, valid_artifact_ids)
            if not out.turns and not getattr(out, "answerable", True):
                # A deliberate "memory does not answer this" is a RESULT, not a
                # failure: retrying would only pressure the model into inventing
                # a near-miss. Keep the verdict and let it through.
                pass
            elif not out.turns:
                last_err = "narrator returned no usable turns"
                continue
            out, spent = _enforce_budget(out, budget, art_cost)
            memory.cascade_trace["narrator_kept_turn_ids"] = sorted(
                t.turn_id for t in out.turns)
            memory.cascade_trace["narrator_dropped_turn_ids"] = sorted(
                valid_turn_ids - {t.turn_id for t in out.turns})
            memory.cascade_trace["narrator"] = (
                f"attempt {attempt + 1}/{attempts}: {len(out.turns)} turns, "
                f"{len(out.artifact_ids)} artifacts, ~{spent} tokens"
                + (f"; repaired: {'; '.join(problems[:4])}" if problems else ""))
            if out.omitted:
                memory.cascade_trace["narrator_omitted"] = out.omitted
            if not getattr(out, "answerable", True):
                memory.cascade_trace["narrator_answerable"] = False
                memory.cascade_trace["narrator_unanswerable_reason"] = (
                    out.unanswerable_reason or "")
                log_step("narrator_unanswerable",
                         reason=(out.unanswerable_reason or "")[:200])
            log_step("narrator", n_turns=len(out.turns),
                     n_artifacts=len(out.artifact_ids), tokens=spent)
            return out
        except Exception as e:                      # provider error / schema miss
            last_err = f"{type(e).__name__}: {e}"

    # Exhausted. Never silent: the trace records it and strict mode refuses to
    # pretend the dose was narrated.
    msg = f"narrator FAILED after {attempts} attempts ({last_err})"
    memory.cascade_trace["narrator"] = msg
    log_step("narrator_failed", error=last_err, attempts=attempts)
    if getattr(cfg, "narrator_strict", False):
        raise NarratorError(msg)
    return None
