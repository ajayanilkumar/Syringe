"""Clustering v4 — LLM-reasoned self-contained clusters (CURRENT DESIGN).

Replaces the v3 geometric cluster-assign (cosine-to-centroid + floor/ceiling/
middle-band LLM) and the v3 cluster_router. Validated GREEN in the inspector
spike (40 LoCoMo turns: v3 gave 2 collapsed clusters, v4 gave 4 clean ones).

WRITE path — one structured LLM call per turn (Stage A):
    stage_a(raw_text, syringe) -> StageADecision
      decision      : exact existing cluster_id to JOIN, or "new"
      resolved_text : self-contained paraphrase (ellipsis/pronouns resolved)
      entities      : salient NER on the RESOLVED text (no greeting/regex noise)
    Stage B (cluster resummarization) lives in graph.py (_resummarize_cluster):
    incremental most turns, periodic full re-read to fight summary drift.

READ path — query resolution + global routing (run_cluster_router):
    resolve the query to self-contained form, then reason over ALL cluster
    summaries (no centroid shortlist) to pick relevant clusters. Returns a
    ClusterRouteDecision (drop-in for the v3 router) with resolved_query/
    query_entities attached so the retriever can embed the resolved query and
    apply the NER-overlap bonus during within-cluster ranking.

No merge / no split / no decomposition / no decay: clusters are self-contained
by construction because Stage A reasons with global cluster visibility.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Literal, Optional

from pydantic import BaseModel, Field

from ...schemas import ClusterRouteDecision

if TYPE_CHECKING:
    from ...core.graph import Syringe


# --------------------------------------------------------------------------- #
# Structured LLM outputs
# --------------------------------------------------------------------------- #

class StageADecision(BaseModel):
    """Stage A: assignment + ellipsis resolution + NER + turn summary, one call."""
    decision: str = Field(default="new",
                          description="'new' or the EXACT existing cluster_id to join")
    reasoning: str = Field(default="", description="why this decision")
    resolved_text: str = Field(
        default="",
        description="self-contained paraphrase of the turn with ellipsis/references resolved")
    entities: List[str] = Field(default_factory=list,
                                description="salient entities in resolved_text")
    summary: str = Field(
        default="",
        description="1-2 sentence summary of the FULL EXCHANGE (empty if no "
                    "exchange detail was provided), preserving key facts, names, "
                    "numbers, IDs, and time expressions exactly as stated")


class _RouteDecision(BaseModel):
    """draw() Step 1+2: resolve the query and pick relevant clusters."""
    resolved_query: str = Field(default="")
    query_entities: List[str] = Field(default_factory=list)
    cluster_ids: List[str] = Field(default_factory=list,
                                   description="relevant cluster_ids, most relevant first")
    reasoning: str = Field(default="")
    # Computed here because the router already has to reason about "how many
    # clusters does this need" (the exact same pointed-vs-aggregating judgment);
    # reused downstream by the selector, completeness check, and narrator instead
    # of each re-deriving it cold from raw text.
    query_shape: Literal["pointed", "aggregating"] = Field(default="pointed")


# --------------------------------------------------------------------------- #
# Prompts (ported verbatim from the validated v4 spike)
# --------------------------------------------------------------------------- #

_STAGE_A_PROMPT = """You are maintaining a set of topic clusters over a multi-turn \
conversation/session. A new turn just arrived. Decide whether it JOINS one of the \
existing clusters or starts a NEW one, resolve any ellipsis/references in the turn, \
and extract its salient entities.

EXISTING CLUSTERS (summary + turn count; [res:...] = named resources it owns):
{clusters}

PREVIOUS {k} TURNS (most recent last; each tagged with the cluster it went to):
{recent}

CURRENT TURN:
{turn}
CURRENT TURN DATE: {event_date}
CURRENT TURN RESOURCES: {resources}
FULL EXCHANGE DETAIL (user + tools + response; may be empty):
{exchange}

Instructions:
1. decision: return the EXACT cluster_id to join if this turn continues/extends that \
cluster's thread, OR "new" if it introduces a meaningfully different subject. \
Topic similarity alone is NOT enough — it must genuinely extend the thread. Prefer \
"new" when in doubt. If there are no clusters, return "new".
   RESOURCE CONTINUITY OVERRIDES TEMPORAL GAPS: if CURRENT TURN RESOURCES names a \
database/table/api/file/task that an existing cluster already owns (shown as \
[res:...]), the turn is RE-ENTERING that working context — JOIN that cluster even if \
many unrelated turns intervened since it was last touched. Working on the same named \
resource is the same thread; do not start a new cluster just because of the gap.
2. resolved_text: rewrite the current turn as a SELF-CONTAINED statement. Resolve \
pronouns, "the same thing", "that one", and elliptical references using the previous \
turns. If the turn is already self-contained, return it largely unchanged. Never \
invent facts not present in the turn or recent context.
   RESOLVE RELATIVE TIME AGAINST CURRENT TURN DATE. When the turn says \
"yesterday", "last year", "two weeks ago", "last Saturday", compute the absolute \
date from CURRENT TURN DATE and write BOTH: "... yesterday (7 May 2023)". Keep the \
original wording so nothing is lost, and add the absolute form beside it. Worked \
examples, all against a turn dated 8 May 2023: "yesterday" -> 7 May 2023; "last \
year" -> 2022; "last Saturday" -> 6 May 2023; "two weeks ago" -> 24 April 2023. \
A YEAR is a valid absolute value -- resolve "last year" to the year, not to a \
description of the offset. A later \
question asks "WHEN did X happen" and is answered from this text alone — the reader \
does not have the turn date and cannot do the arithmetic. If CURRENT TURN DATE is \
"(unknown)", leave relative expressions as they are.
3. entities: list the salient named entities / key noun phrases from the WHOLE \
exchange — the resolved turn AND the response/tool output above. Include:
   - people, organizations, places, events
   - named things this exchange is ABOUT: products, tables, tasks, files, ids, \
titles, campaigns
   - the SPECIFIC sub-topic if one is named (not just the parent entity) — \
"horse fighting", "wildlife poaching", "the Michaelis-Menten equation" are each \
their own entity alongside the org/person they belong to, not folded into it.
   Do NOT include: greetings, filler, pronouns, generic common nouns with no \
identifying value ("the organization", "the report", "an event").
   CASING: write each entity in its natural, title/proper-noun casing as it \
normally appears ("Network for Animals", not "NETWORK FOR ANIMALS" or "network \
for animals") — downstream matching is case-insensitive, so casing only affects \
readability, not correctness; consistency is not required across turns.
   INCLUDE ALTERNATE NAMES. When something is introduced with other names, \
abbreviations, codes, or a parent entity — "Explorer 22 (known as S-66B; also \
called BE-B or Beacon Explorer-B)", "the First Bulgarian Empire" — list EACH of \
those forms as its own entity. A later question will name the thing one way while \
the source that answers it uses another, and only the forms listed here can bridge \
that gap.
   Aim for the smallest list that covers everything a later, differently-worded \
question about THIS exchange would need to match against — usually 3-8 entries; \
do not pad with restatements of the same entity.
4. summary: ONE short sentence (two only if unavoidable) saying what this exchange \
was about. This feeds the thread-level summary, not the answer — the turn's own \
text is kept verbatim elsewhere, so do NOT restate its content, list its results, \
or reproduce values. PRESERVE time expressions exactly as stated — absolute dates \
AND relative ones like 'yesterday' or 'two years ago'; never drop or generalize \
them, and apply the same absolute-date resolution as in step 2. If the exchange \
detail is empty, summarize the current turn instead. Describe THIS exchange only — \
never copy or restate the cluster summaries or previous turns shown above."""

_ROUTE_PROMPT = """A new user query arrived. Resolve it to a self-contained form using \
the recent turns, then pick which existing topic clusters are relevant to answering it.

EXISTING CLUSTERS (summary + turn count):
{clusters}

PREVIOUS {k} TURNS (most recent last):
{recent}

CURRENT QUERY:
{query}

Instructions:
1. resolved_query: rewrite the query as self-contained (resolve "the other one", \
"that", pronouns) using recent turns.
2. query_entities: salient entities/noun phrases in the resolved query.
3. cluster_ids: the cluster_id of the thread this query belongs to. Use the EXACT \
ids shown above.
4. query_shape: "pointed" or "aggregating" (see below). Every downstream stage \
(turn selection, completeness, narration) reuses THIS judgment instead of \
re-deciding it, so get it right once here.

Each cluster line may carry [keywords: ...] — vocabulary pooled from EVERY turn \
in that thread, so it can reveal content the one-line summary had no room for. \
Treat it as EVIDENCE, not instruction. A keyword that ANSWERS what the query \
asks about is strong evidence even when the summary looks unrelated, and the \
match does not have to be a shared word: a query about someone's IDENTITY is \
answered by a thread whose keywords include "transgender".

HOW MANY CLUSTERS: exactly as many as the query needs, and no more. There is no \
cap — you decide. Two shapes of query, and they need opposite answers:

  POINTED ("what did she say about X", "re-run that query", "when did Y happen") \
  — usually ONE thread. A cluster that merely MENTIONS a word from the query is \
  not relevant; ask "is this query a continuation of THIS thread?", not "does this \
  thread share any vocabulary?". Do not add a second for safety: extra clusters \
  dilute the context and make the answer harder to find.

  AGGREGATING ("what activities does she do", "in what WAYS", "list all", "how \
  many times", "has she ever") — return EVERY thread that contributes even ONE \
  item to the answer, however many that is. The answer to "what activities does \
  Melanie do" is pottery AND camping AND painting AND swimming, and those live in \
  four different threads. Returning one thread here does not give a focused \
  answer, it gives a WRONG one, because the agent will report a quarter of the \
  list as if it were the whole.

Summaries describe what a thread is ABOUT — route on subject matter, not on whether \
the summary happens to state the answer."""


# --------------------------------------------------------------------------- #
# Shared rendering helpers (operate on the production Syringe)
# --------------------------------------------------------------------------- #

def _cluster_resources(syringe: "Syringe", cluster) -> List[str]:
    """Union of the named resources owned by a cluster's turns (order-preserving)."""
    seen, out = set(), []
    for tid in cluster.turn_ids:
        t = syringe.turns.get(tid)
        for r in (getattr(t, "resources", None) or []):
            if r not in seen:
                seen.add(r)
                out.append(r)
    return out


def _render_clusters(syringe: "Syringe") -> str:
    """Render clusters for the router.

    Each line carries two TEXT signals, and the LLM weighs them:

      summary   — what the thread is ABOUT (topical, deliberately short)
      keywords  — vocabulary pooled from EVERY member turn

    There is deliberately no embedding signal here. Routing is a decision the
    LLM makes from text. A cosine marker was tried and removed: on "What is
    Caroline's identity?" it marked the greeting and career threads as nearest
    and left the LGBTQ thread -- whose keywords literally contain "transgender"
    -- unmarked, because the embedding does not place "identity" near
    "transgender". A wrong hint is worse than no hint: it competes with the
    keyword evidence that was correct.

    Summary alone is not enough. It describes a thread's dominant topic, so a
    13-turn cluster summarised as "a school event where she shared her
    transgender journey" gives the router no way to see that it also contains
    "I've known these friends for 4 years" — a query about friendship duration
    routes elsewhere and the evidence is unreachable from then on.

    Keywords are EVIDENCE, not overrides: nothing is force-added to the route,
    and nothing is truncated away from it either — the router alone decides how
    many threads the query needs. The narrator downstream is the precision
    counterweight: it sees everything retrieved and cuts to a token contract, so
    a wide route costs candidates to consider, not dose bloat.
    """
    if not syringe.clusters:
        return "(none yet)"

    cap = getattr(syringe.config, "max_turns_per_cluster", 0) or 0
    lines = []
    for c in syringe.clusters.values():
        res = _cluster_resources(syringe, c)
        res_tag = f" [res: {', '.join(res)}]" if res else ""
        kw = getattr(c, "keywords", None) or []
        kw_tag = f" [keywords: {', '.join(kw)}]" if kw else ""
        # Mark full clusters so Stage A stops proposing them. The cap is
        # enforced after the call regardless, but a forced override wastes the
        # model's reasoning and leaves resolved_text/entities written as if the
        # turn were continuing a thread it will not join.
        full_tag = " [FULL — cannot accept more turns]" if (
            cap and len(c.turn_ids) >= cap) else ""
        lines.append(
            f"[{c.cluster_id}] (turns={len(c.turn_ids)}){res_tag}{full_tag} "
            f"{c.summary or '(no summary)'}{kw_tag}")
    return "\n".join(lines)


def _render_recent(syringe: "Syringe", k: int) -> str:
    ordered = sorted(syringe.turns.keys())[-k:]
    if not ordered:
        return "(none)"
    out = []
    for tid in ordered:
        t = syringe.turns[tid]
        text = t.resolved_text or t.user_query
        res = getattr(t, "resources", None) or []
        res_tag = f" [res: {', '.join(res)}]" if res else ""
        out.append(f"  ({t.cluster_id}){res_tag} {text}")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# WRITE: Stage A (assign + resolve + NER)
# --------------------------------------------------------------------------- #

def stage_a(raw_text: str, syringe: "Syringe",
            resources: "Optional[List[str]]" = None,
            exchange_body: "Optional[str]" = None,
            event_date: "Optional[str]" = None) -> StageADecision:
    """One structured LLM call: assignment + ellipsis-resolution + NER + turn
    summary, all on the raw turn with global cluster visibility. Hallucination-
    guarded against unknown cluster ids (forces 'new').

    ``resources`` are the named working-context handles the protocol extracted for
    this turn (db/table/api/file/task); shown to the LLM so it can rejoin a cluster
    that owns the same resource across an interleaving gap (resource continuity).

    ``exchange_body`` is a compact rendering of the full exchange (user + tool
    outputs + response). When provided, the same call also writes the 1-2 sentence
    turn summary — folding what used to be a separate summarizer LLM call into
    Stage A. The assignment still reasons over the raw turn text; the exchange
    detail feeds the summary (and gives assignment extra context for tool turns)."""
    k = getattr(syringe.config, "k_prev_turns", 6)
    res_str = ", ".join(resources) if resources else "(none)"
    prompt = _STAGE_A_PROMPT.format(
        clusters=_render_clusters(syringe), k=k,
        recent=_render_recent(syringe, k), turn=raw_text,
        resources=res_str,
        event_date=(event_date or "(unknown)"),
        exchange=(exchange_body or "(none)"),
    )
    # Stage A is reasoning-heavy ("prefer new when in doubt" discrimination) — the lite
    # summary tier collapses everything into one cluster. Use the reasoning tier (matches
    # the validated spike's assign_llm). Resolution + NER ride along on the same call.
    dec = syringe.reasoning_llm.generate_structured(prompt, StageADecision, max_tokens=768)
    dec.resolved_text = (dec.resolved_text or raw_text).strip()
    dec.entities = [e.strip() for e in (dec.entities or []) if e.strip()]
    dec.summary = (dec.summary or "").strip()
    target = (dec.decision or "new").strip()
    if target != "new" and target not in syringe.clusters:
        target = "new"  # hallucination guard
    # Size cap. Stage A is pure LLM judgement -- it has no notion of how big a
    # cluster has grown, and the prompt's "prefer new when in doubt" loses to a
    # cluster whose summary has widened to cover everything. Measured on LoCoMo
    # N=1: 419 turns -> 3 clusters, one holding 286. Enforced here rather than
    # in the prompt because a prompt is a request; this is a guarantee.
    cap = getattr(syringe.config, "max_turns_per_cluster", 0) or 0
    if cap and target != "new":
        c = syringe.clusters.get(target)
        if c is not None and len(c.turn_ids) >= cap:
            target = "new"
    dec.decision = target
    return dec


# --------------------------------------------------------------------------- #
# READ: query resolution + global routing
# --------------------------------------------------------------------------- #

def run_cluster_router(query: str, syringe: "Syringe") -> ClusterRouteDecision:
    """Resolve the query + route over ALL cluster summaries (no centroid shortlist).
    Returns a ClusterRouteDecision (drop-in for the v3 router) with resolved_query
    and query_entities attached as attributes for the retriever's embed + NER step."""
    if not syringe.clusters:
        out = ClusterRouteDecision(cluster_ids=[], reasoning="No clusters yet.")
        out.resolved_query = query
        out.query_entities = []
        out.query_shape = "pointed"
        return out

    k = getattr(syringe.config, "k_prev_turns", 6)
    prompt = _ROUTE_PROMPT.format(
        clusters=_render_clusters(syringe), k=k,
        recent=_render_recent(syringe, k), query=query,
    )
    # Routing also resolves the query (anaphora) — reasoning tier, matching the spike.
    route = syringe.reasoning_llm.generate_structured(prompt, _RouteDecision, max_tokens=512)
    valid = set(syringe.clusters)
    cluster_ids = [cid for cid in route.cluster_ids if cid in valid]

    out = ClusterRouteDecision(cluster_ids=cluster_ids, reasoning=route.reasoning or "")
    out.resolved_query = (route.resolved_query or query).strip()
    out.query_entities = [e.strip() for e in (route.query_entities or []) if e.strip()]
    out.query_shape = route.query_shape if route.query_shape in ("pointed", "aggregating") else "pointed"
    return out
