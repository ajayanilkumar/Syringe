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

READ path — query resolution + global routing (run_v4_router):
    resolve the query to self-contained form, then reason over ALL cluster
    summaries (no centroid shortlist) to pick relevant clusters. Returns a
    ClusterRouteDecision (drop-in for the v3 router) with resolved_query/
    query_entities attached so the retriever can embed the resolved query and
    apply the NER-overlap bonus during within-cluster ranking.

No merge / no split / no decomposition / no decay: clusters are self-contained
by construction because Stage A reasons with global cluster visibility.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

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
original wording so nothing is lost, and add the absolute form beside it. A later \
question asks "WHEN did X happen" and is answered from this text alone — the reader \
does not have the turn date and cannot do the arithmetic. If CURRENT TURN DATE is \
"(unknown)", leave relative expressions as they are.
3. entities: list the salient named entities / key noun phrases from the WHOLE \
exchange — the resolved turn AND the response/tool output above (people, orgs, \
places, events, tables, tasks, products). Do NOT include greetings, filler, or \
pronouns.
   INCLUDE ALTERNATE NAMES. When something is introduced with other names, \
abbreviations, codes, or a parent entity — "Explorer 22 (known as S-66B; also \
called BE-B or Beacon Explorer-B)", "the First Bulgarian Empire" — list EACH of \
those forms as its own entity. A later question will name the thing one way while \
the source that answers it uses another, and only the forms listed here can bridge \
that gap.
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

Each cluster line may carry extra signals: [keywords: ...] is vocabulary pooled \
from EVERY turn in that thread, so it can reveal content the one-line summary had \
no room for; [~similar to the query] marks the threads closest to the query by \
embedding. Both are EVIDENCE, not instructions — weigh them against the summary \
and decide yourself. A keyword match on the exact thing the query asks about is \
strong evidence even when the summary looks unrelated.

BE STRICT. Return exactly ONE cluster — the thread the query continues — unless the \
query genuinely cannot be answered without a second thread, in which case return at \
most {max_clusters}. A cluster that merely MENTIONS a word from the query is not \
relevant; ask "is this query a continuation of THIS thread?", not "does this thread \
share any vocabulary?". Extra clusters flood the context with unrelated turns and \
make the answer harder to find, so do not add one for safety. Summaries describe \
what a thread is ABOUT — route on subject matter, not on whether the summary happens \
to state the answer."""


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


def _topic_embedding(cluster, syringe):
    """Embedding of "<summary> | <keywords>", cached per cluster and invalidated
    when either changes. Falls back to the centroid when embedding fails."""
    text = f"{cluster.summary or ''} | {', '.join(getattr(cluster, 'keywords', None) or [])}"
    if not text.strip(" |"):
        return getattr(cluster, "centroid", None)
    if getattr(cluster, "_topic_key", None) != text:
        from ...observability import safe_call
        emb = safe_call(syringe.embedding_model.embed, text, fallback=None,
                        name="embedding_model.embed(cluster_topic)")
        if emb is None:
            return getattr(cluster, "centroid", None)
        cluster._topic_key = text
        cluster._topic_emb = emb
    return getattr(cluster, "_topic_emb", None)


def _render_clusters(syringe: "Syringe", q_emb=None) -> str:
    """Render clusters for the router.

    Each line carries three independent signals, and the LLM weighs them:

      summary   — what the thread is ABOUT (topical, deliberately short)
      keywords  — vocabulary pooled from EVERY member turn
      ~similar  — marks the clusters nearest the query embedding

    Summary alone is not enough. It describes a thread's dominant topic, so a
    13-turn cluster summarised as "a school event where she shared her
    transgender journey" gives the router no way to see that it also contains
    "I've known these friends for 4 years" — a query about friendship duration
    routes elsewhere and the evidence is unreachable from then on.

    Keywords and the similarity marker are EVIDENCE, not overrides: nothing is
    force-added to the route. The router still chooses, and route_max_clusters
    still bounds what it may choose.
    """
    if not syringe.clusters:
        return "(none yet)"

    near: set = set()
    top_n = int(getattr(syringe.config, "router_top_n_clusters", 0))
    if q_emb is not None and top_n > 0:
        from ...utils.similarity import cosine_similarity
        # Score against the cluster's TOPIC vector (summary + keywords), not its
        # centroid. The centroid is the mean of member-turn embeddings, so on a
        # 6-turn thread that opens with "Hey Mel! Good to see you!" it points at
        # dialogue chatter. Measured live: "What is Caroline's identity?" marked
        # the career and painting clusters as ~similar and left the LGBTQ thread
        # -- whose keywords literally contain "transgender" -- unmarked, and the
        # router followed the marker.
        sims = []
        for c in syringe.clusters.values():
            emb = _topic_embedding(c, syringe)
            if emb is not None:
                sims.append((cosine_similarity(q_emb, emb), c.cluster_id))
        near = {cid for _, cid in sorted(sims, reverse=True)[:top_n]}

    lines = []
    for c in syringe.clusters.values():
        res = _cluster_resources(syringe, c)
        res_tag = f" [res: {', '.join(res)}]" if res else ""
        kw = getattr(c, "keywords", None) or []
        kw_tag = f" [keywords: {', '.join(kw)}]" if kw else ""
        near_tag = " [~similar to the query]" if c.cluster_id in near else ""
        lines.append(
            f"[{c.cluster_id}] (turns={len(c.turn_ids)}){res_tag}{near_tag} "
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
    dec.decision = target
    return dec


# --------------------------------------------------------------------------- #
# READ: query resolution + global routing
# --------------------------------------------------------------------------- #

def run_v4_router(query: str, syringe: "Syringe") -> ClusterRouteDecision:
    """Resolve the query + route over ALL cluster summaries (no centroid shortlist).
    Returns a ClusterRouteDecision (drop-in for the v3 router) with resolved_query
    and query_entities attached as attributes for the retriever's embed + NER step."""
    if not syringe.clusters:
        out = ClusterRouteDecision(cluster_ids=[], reasoning="No clusters yet.")
        out.resolved_query = query
        out.query_entities = []
        return out

    k = getattr(syringe.config, "k_prev_turns", 6)
    max_clusters = max(1, int(getattr(syringe.config, "route_max_clusters", 2)))
    # Embedding of the RAW query: the resolved form is not available until this
    # same call returns, and the similarity marker only has to be roughly right
    # to be useful as a hint.
    q_emb = None
    if int(getattr(syringe.config, "router_top_n_clusters", 0)) > 0:
        from ...observability import safe_call
        q_emb = safe_call(syringe.embedding_model.embed, query, fallback=None,
                          name="embedding_model.embed(router_hint)")
    prompt = _ROUTE_PROMPT.format(
        clusters=_render_clusters(syringe, q_emb), k=k,
        recent=_render_recent(syringe, k), query=query,
        max_clusters=max_clusters,
    )
    # Routing also resolves the query (anaphora) — reasoning tier, matching the spike.
    route = syringe.reasoning_llm.generate_structured(prompt, _RouteDecision, max_tokens=512)
    valid = set(syringe.clusters)
    cluster_ids = [cid for cid in route.cluster_ids if cid in valid]
    # Enforce the cap in code. The prompt asks for one thread, but a model that
    # over-routes anyway would flood the dose with unrelated turns — and every
    # downstream stage draws its candidates from these clusters. Ordering is
    # MOST-relevant-first per the prompt, so truncation keeps the best.
    if len(cluster_ids) > max_clusters:
        cluster_ids = cluster_ids[:max_clusters]

    out = ClusterRouteDecision(cluster_ids=cluster_ids, reasoning=route.reasoning or "")
    out.resolved_query = (route.resolved_query or query).strip()
    out.query_entities = [e.strip() for e in (route.query_entities or []) if e.strip()]
    return out
