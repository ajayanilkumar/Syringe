"""Clustering v4 spike — LLM-reasoned self-contained clusters.

Self-contained prototype for the inspector notebook. Does NOT touch graph.py.
Implements the design recorded in ENGINEERING.md ("Clustering v4"):

  WRITE path (ingest one turn):
    Stage A  — Assign + Resolve + NER       (one structured LLM call)
    Stage B  — Cluster resummarization       (incremental + periodic full re-read)

  READ path (draw):
    Step 1   — Query resolution              (lite LLM)
    Step 2   — Cluster routing (global view) (LLM over all summaries)
    Step 3   — Within-cluster turn ranking   (top-k-mean, length-normalized + NER)
    Step 4   — reference-link expansion is left to the real graph; spike returns turns.

Embeddings are used ONLY for within-cluster turn ranking (Step 3). Assignment and
routing are pure LLM reasoning over summaries + previous-k-turn context.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from syringe.utils.similarity import cosine_similarity


# --------------------------------------------------------------------------- #
# Structured LLM outputs
# --------------------------------------------------------------------------- #

class StageADecision(BaseModel):
    """Stage A: assignment + ellipsis resolution + NER, one call."""
    decision: str = Field(description="'new' or the exact existing cluster_id to join")
    reasoning: str = Field(default="", description="why this decision")
    resolved_text: str = Field(
        default="",
        description="self-contained paraphrase of the turn with all ellipsis/references resolved",
    )
    entities: List[str] = Field(default_factory=list, description="salient entities in resolved_text")


class RouteDecision(BaseModel):
    """draw() Step 1+2: resolve the query and pick relevant clusters."""
    resolved_query: str = Field(default="", description="self-contained version of the query")
    query_entities: List[str] = Field(default_factory=list)
    cluster_ids: List[str] = Field(default_factory=list, description="relevant cluster_ids, most relevant first")
    reasoning: str = Field(default="")


# --------------------------------------------------------------------------- #
# In-memory cluster / turn state (spike-local, mirrors Tier-1/Tier-2)
# --------------------------------------------------------------------------- #

@dataclass
class V4Turn:
    turn_id: int
    raw_text: str
    resolved_text: str
    entities: List[str]
    cluster_id: str
    embedding: Optional[np.ndarray] = None

    @property
    def token_len(self) -> int:
        return max(1, len(self.resolved_text.split()))


@dataclass
class V4Cluster:
    cluster_id: str
    summary: str = ""
    turn_ids: List[int] = field(default_factory=list)

    @property
    def turn_count(self) -> int:
        return len(self.turn_ids)


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

_STAGE_A_PROMPT = """You are maintaining a set of topic clusters over a multi-turn \
conversation/session. A new turn just arrived. Decide whether it JOINS one of the \
existing clusters or starts a NEW one, resolve any ellipsis/references in the turn, \
and extract its salient entities.

EXISTING CLUSTERS (summary + turn count):
{clusters}

PREVIOUS {k} TURNS (most recent last; each tagged with the cluster it went to):
{recent}

CURRENT TURN:
{turn}

Instructions:
1. decision: return the EXACT cluster_id to join if this turn continues/extends that \
cluster's thread, OR "new" if it introduces a meaningfully different subject. \
Topic similarity alone is NOT enough — it must genuinely extend the thread. Prefer \
"new" when in doubt. If there are no clusters, return "new".
2. resolved_text: rewrite the current turn as a SELF-CONTAINED statement. Resolve \
pronouns, "the same thing", "that one", and elliptical references using the previous \
turns. If the turn is already self-contained, return it largely unchanged. Never \
invent facts not present in the turn or recent context.
3. entities: list the salient named entities / key noun phrases in resolved_text \
(people, orgs, places, events, tables, tasks, products). Do NOT include greetings, \
filler, or pronouns."""

_RESUMMARY_INCREMENTAL_PROMPT = """Update the topic-cluster summary to incorporate a \
new turn. Keep it a tight, faithful description of what this cluster is about — do NOT \
let it balloon into a generic catch-all. 2-4 sentences.

CURRENT SUMMARY:
{summary}

NEW TURN (resolved):
{turn}

Updated summary:"""

_RESUMMARY_FULL_PROMPT = """Write a tight, faithful topic-cluster summary from scratch \
based on ALL its turns below. Capture the specific thread(s) this cluster covers; do \
NOT produce a generic catch-all. 2-4 sentences.

TURNS (resolved, in order):
{turns}

Summary:"""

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
3. cluster_ids: the cluster_ids relevant to answering this query, MOST relevant first. \
Usually 1-3. Use the EXACT ids shown above."""


# --------------------------------------------------------------------------- #
# The spike engine
# --------------------------------------------------------------------------- #

class ClusteringV4:
    def __init__(self, assign_llm, summary_llm, embedding_model,
                 k_prev_turns: int = 6,
                 resummary_full_interval: int = 8,
                 full_reread_boundaries=(15, 30, 50),
                 draw_topk_turns: int = 5,
                 ner_overlap_weight: float = 0.25,
                 length_norm_cap: int = 40):
        self.assign_llm = assign_llm
        self.summary_llm = summary_llm
        self.embed = embedding_model
        self.k = k_prev_turns
        self.full_interval = resummary_full_interval
        self.full_boundaries = set(full_reread_boundaries)
        self.draw_topk = draw_topk_turns
        self.ner_w = ner_overlap_weight
        self.len_cap = length_norm_cap

        self.clusters: Dict[str, V4Cluster] = {}
        self.turns: Dict[int, V4Turn] = {}
        self._order: List[int] = []          # ingestion order of turn_ids
        self._next_id = 0
        self._cluster_seq = 0

    # ---- helpers ----------------------------------------------------------- #

    def _render_clusters(self) -> str:
        if not self.clusters:
            return "(none yet)"
        return "\n".join(
            f"[{c.cluster_id}] (turns={c.turn_count}) {c.summary or '(no summary)'}"
            for c in self.clusters.values()
        )

    def _render_recent(self) -> str:
        recent_ids = self._order[-self.k:]
        if not recent_ids:
            return "(none)"
        return "\n".join(
            f"  ({self.turns[tid].cluster_id}) {self.turns[tid].resolved_text}"
            for tid in recent_ids
        )

    def _new_cluster_id(self) -> str:
        cid = f"c{self._cluster_seq}"
        self._cluster_seq += 1
        return cid

    def _embed_safe(self, text: str) -> Optional[np.ndarray]:
        try:
            return self.embed.embed(text)
        except Exception:
            return None

    # ---- WRITE: Stage A + Stage B ----------------------------------------- #

    def ingest(self, raw_text: str) -> V4Turn:
        # Stage A — assign + resolve + NER
        prompt = _STAGE_A_PROMPT.format(
            clusters=self._render_clusters(),
            k=self.k, recent=self._render_recent(),
            turn=raw_text,
        )
        if self.clusters:
            dec = self.assign_llm.generate_structured(prompt, StageADecision, max_tokens=512)
        else:
            # cold start — no LLM needed for the decision, but still resolve+NER cheaply
            dec = self.assign_llm.generate_structured(prompt, StageADecision, max_tokens=512)
            dec.decision = "new"

        resolved = (dec.resolved_text or raw_text).strip()
        entities = [e.strip() for e in (dec.entities or []) if e.strip()]

        # hallucination guard
        target = dec.decision.strip()
        if target != "new" and target not in self.clusters:
            target = "new"

        if target == "new":
            cid = self._new_cluster_id()
            self.clusters[cid] = V4Cluster(cluster_id=cid)
        else:
            cid = target

        turn = V4Turn(
            turn_id=self._next_id, raw_text=raw_text, resolved_text=resolved,
            entities=entities, cluster_id=cid,
            embedding=self._embed_safe(resolved),
        )
        self.turns[turn.turn_id] = turn
        self._order.append(turn.turn_id)
        self._next_id += 1

        cl = self.clusters[cid]
        cl.turn_ids.append(turn.turn_id)

        # Stage B — resummarize the affected cluster
        self._resummarize(cl)
        return turn

    def _resummarize(self, cl: V4Cluster) -> None:
        n = cl.turn_count
        do_full = (not cl.summary) or (n in self.full_boundaries) or (n % self.full_interval == 0)
        if do_full:
            turns_block = "\n".join(
                f"  - {self.turns[tid].resolved_text}" for tid in cl.turn_ids
            )
            cl.summary = self.summary_llm.generate(
                _RESUMMARY_FULL_PROMPT.format(turns=turns_block), max_tokens=256
            ).strip()
        else:
            last = self.turns[cl.turn_ids[-1]].resolved_text
            cl.summary = self.summary_llm.generate(
                _RESUMMARY_INCREMENTAL_PROMPT.format(summary=cl.summary, turn=last),
                max_tokens=256,
            ).strip()

    # ---- READ: draw() ----------------------------------------------------- #

    def draw(self, query: str, max_turns: int = 10) -> dict:
        # Step 1+2 — resolve query + route over all cluster summaries
        prompt = _ROUTE_PROMPT.format(
            clusters=self._render_clusters(), k=self.k,
            recent=self._render_recent(), query=query,
        )
        route = self.assign_llm.generate_structured(prompt, RouteDecision, max_tokens=512)
        resolved_q = (route.resolved_query or query).strip()
        q_ents = {e.lower() for e in (route.query_entities or [])}
        routed = [cid for cid in route.cluster_ids if cid in self.clusters]
        if not routed:  # recall fallback: embedding-nearest cluster by best turn
            routed = self._embedding_fallback_clusters(resolved_q, top=2)

        q_emb = self._embed_safe(resolved_q)

        # Step 3 — within-cluster top-k-mean (length-normalized) + NER overlap
        scored_turns = []
        for cid in routed:
            for tid in self.clusters[cid].turn_ids:
                t = self.turns[tid]
                s = self._turn_score(t, q_emb, q_ents)
                scored_turns.append((s, tid, cid))
        scored_turns.sort(reverse=True)
        picked = scored_turns[:max_turns]

        return {
            "resolved_query": resolved_q,
            "query_entities": list(q_ents),
            "routed_clusters": routed,
            "reasoning": route.reasoning,
            "turns": [
                {"score": round(s, 4), "turn_id": tid, "cluster_id": cid,
                 "text": self.turns[tid].resolved_text}
                for s, tid, cid in picked
            ],
        }

    def _turn_score(self, t: V4Turn, q_emb, q_ents) -> float:
        sim = 0.0
        if q_emb is not None and t.embedding is not None:
            sim = float(cosine_similarity(q_emb, t.embedding))
        # length-normalization: damp very short turns (unreliable embeddings) toward 0,
        # saturate at len_cap so long turns don't get an unfair boost.
        ln = min(t.token_len, self.len_cap) / self.len_cap
        length_weight = math.sqrt(ln)             # gentle, sqrt curve
        sim *= length_weight
        # NER overlap bonus
        if q_ents:
            overlap = q_ents & {e.lower() for e in t.entities}
            if overlap:
                sim += self.ner_w * (len(overlap) / len(q_ents))
        return sim

    def _cluster_topk_mean(self, cid: str, q_emb) -> float:
        """Cluster-level score = mean of its top-k length-normalized turn sims."""
        sims = []
        for tid in self.clusters[cid].turn_ids:
            t = self.turns[tid]
            if q_emb is not None and t.embedding is not None:
                ln = min(t.token_len, self.len_cap) / self.len_cap
                sims.append(float(cosine_similarity(q_emb, t.embedding)) * math.sqrt(ln))
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        topk = sims[: self.draw_topk]
        return sum(topk) / len(topk)

    def _embedding_fallback_clusters(self, resolved_q: str, top: int = 2) -> List[str]:
        q_emb = self._embed_safe(resolved_q)
        if q_emb is None:
            return list(self.clusters)[:top]
        ranked = sorted(
            self.clusters, key=lambda cid: self._cluster_topk_mean(cid, q_emb), reverse=True
        )
        return ranked[:top]

    # ---- inspection -------------------------------------------------------- #

    def cluster_table(self):
        import pandas as pd
        rows = []
        for c in self.clusters.values():
            ents = []
            for tid in c.turn_ids:
                ents.extend(self.turns[tid].entities)
            seen, uniq = set(), []
            for e in ents:
                if e.lower() not in seen:
                    seen.add(e.lower()); uniq.append(e)
            rows.append({
                "cluster_id": c.cluster_id,
                "n_turns": c.turn_count,
                "top_entities": ", ".join(uniq[:8]),
                "summary": (c.summary or "")[:160].replace("\n", " "),
            })
        return pd.DataFrame(rows).sort_values("n_turns", ascending=False).reset_index(drop=True)

    def browse(self, cluster_id: str, max_turns: int = 8):
        c = self.clusters.get(cluster_id)
        if not c:
            print(f"{cluster_id!r} not found"); return
        print(f"\n{'='*72}\nCluster {cluster_id} | {c.turn_count} turns\nSummary: {c.summary}\n{'='*72}")
        for tid in c.turn_ids[:max_turns]:
            t = self.turns[tid]
            print(f"  Turn {tid:>3} ents=[{', '.join(t.entities[:5])}]")
            print(f"           raw: {t.raw_text[:90]}")
            if t.resolved_text.strip() != t.raw_text.strip():
                print(f"           res: {t.resolved_text[:90]}")
        if c.turn_count > max_turns:
            print(f"  ... and {c.turn_count - max_turns} more")
