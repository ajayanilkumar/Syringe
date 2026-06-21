# Evaluation of the "Cluster-Agents + Orchestrator" Architecture (v2 brainstorm)

Date: 2026-06-21. Status: **honest pros/cons review — NOT an endorsement to build.**
Evaluates the user's v2 idea against the current code, cost reality, and 2025-26 literature.

---

## The idea (restated)
1. **Query enrichment layer**: each new user turn → enriched query (current + last-k turns).
2. **Cluster centroids become AGENTS**: an orchestrator passes the enriched query to the
   **nearest** cluster-agents; each does its own hybrid search + judges which turn-series
   to return; orchestrator consolidates turns + metadata + artifacts into a rich output.
3. **Cluster formation/decomposition = LLM-decided** (not rule-based): persona shift,
   topic shift, analytic back-and-forth — orchestrator/cluster-agents decide.
4. **Linear turn-edges** (linked-list `next` pointer) always maintained.
5. **Inter-cluster links** (clusters overlap; we must connect them).
6. **Metadata extraction** per turn.

---

## What's clearly RIGHT (keep these regardless)

| Idea | Verdict | Why |
|---|---|---|
| **Linear turn-edge (linked list)** | ✅ DO IT | Free, deterministic, never wrong. The one structure that survives ALL clustering decisions. Already half-there (sequential ids + adjacency). Make `next/prev` explicit. |
| **Query enrichment** | ✅ DO IT (started) | Validated by LongMemEval §5.4. We shipped a v0 (embedding enrichment). Worth making it a real layer (enriched query reused by router + selector). Low cost (1 embed, optional 1 cheap LLM). |
| **Metadata extraction** | ✅ DO IT | Dense-X + LongMemEval §5.3: +9.4% recall. Entities/facts/keyphrases per turn. |
| **Inter-cluster links** | ✅ THE REAL FIX | This is the A-Mem insight and the answer to the N3 scatter: clusters overlap, so LINK them. The user correctly identified our wrong assumption (clusters disjoint). |

These four are the **Phase 2/3** of ARCH_PROPOSAL.md and need no multi-agent machinery.

---

## What's RISKY: "every centroid is an agent + orchestrator"

### Cost (measured against our code)
- Current per draw: ~3.5 LLM calls (router + selector + completeness + maybe fragmenter).
- Proposed per draw: enrich(1) + orchestrate-route(1) + **C_near cluster-agents** (1 each,
  each doing search+judge) + consolidate(1) = **3 + C_near calls**.
- At C_near=3 → ~6 calls/draw = **~1.7× read cost**. Plus per-turn metadata at write =
  ~1.5× write cost. Net **~1.6× total LLM calls, and MORE wall-clock** (agents are an
  extra sequential hop unless parallelized).
- On a 168-task AppWorld / 500-Q LongMemEval run, 1.6× is real money + latency.

### Literature says (the exact pitfalls)  [MAO-ARAG, Agent-Orchestrated RAG, 2025-26]
- **"The orchestrator becomes the latency floor AND the single point of failure."** Every
  draw now depends on an extra LLM reasoning hop that can mis-route.
- **Reflection/multi-hop loops blow up latency** (one paper: 17s → 104s, 6×, adding
  reflection). Cluster-agents that "judge" are a reflection loop in disguise.
- **The win is conditional:** multi-agent beats single-retriever on *hard* multi-hop
  queries, WASTES cost on easy ones. Well-tuned systems route easy→1 hop, hard→4. So a
  flat "always ask N cluster-agents" is the un-tuned, expensive version.
- **Mitigation that works:** query only the *nearest* sources (the user already said
  this — good) AND **broadcast in parallel**, fuse with one LLM (not sequential agents).

### The deeper concern: are cluster-AGENTS doing anything a function can't?
A "cluster-agent that does hybrid search within its turns and judges relevance" is...
**exactly what `turn_selector` already does over a cluster.** Wrapping it as an LLM
"agent" with its own reasoning prompt adds a call without obviously adding capability —
unless the agent maintains *persistent state/persona* that a stateless function can't.
**Open question: what does agent-framing buy over `turn_selector(cluster_ids=[c])`?** If
the answer is "nothing concrete," it's cost for vibes. If it's "the agent holds a
running understanding of its cluster's sub-topics," that's real — but then it's a
*stateful summarizer*, which we can do without the orchestrator overhead.

---

## What's UNDER-SPECIFIED: LLM-decided cluster decomposition
- "Let the orchestrator/agents decide when to split" sounds elegant but is **the hardest,
  least-bounded, most-expensive, least-reproducible** part. An LLM deciding cluster
  topology on every turn = high cost + non-determinism + hard to debug/ablate.
- CLAG (the SOTA agent-clustering paper) STILL uses **size limits + cohesion/drift
  thresholds** as guardrails around the LLM decision. Pure-LLM topology is not what
  SOTA does.
- **Recommendation:** hybrid — cheap signals TRIGGER a decision (size cap, cohesion
  drop, speaker/persona change = free to detect), LLM only ADJUDICATES the boundary.
  This bounds cost and keeps it reproducible. The user's persona/topic-shift examples
  are exactly cheap triggers, not things needing an always-on agent.

---

## Honest synthesis: a CHEAPER design that captures 80% of the vision

The vision's GOAL — "reach evidence across overlapping clusters, consolidated richly" —
does NOT require per-cluster LLM agents + an orchestrator. It requires:

1. **Linked-list turn edges** + **inter-cluster links** (entity/embedding/temporal).
   → cross-cluster reach via graph traversal, not via N agent calls. (A-Mem proves this.)
2. **Enriched query** → ONE hybrid search over the whole graph (clusters = ranking
   signal), seeded turns then **traverse links** to pull connected evidence.
   → this IS "consolidate across clusters" — for ~1 LLM call, not C_near+2.
3. **One consolidation/selection call** (today's `turn_selector` over the unioned
   candidate set) → the "rich output structure."
4. **Cheap-triggered, LLM-adjudicated** cluster split (size/cohesion/persona triggers).

This delivers cross-cluster retrieval + consolidation at **~today's cost** (maybe +1
call for enrichment), vs the agent design's ~1.6-2×. It's also fully ablatable.

**The agent/orchestrator framing earns its keep ONLY if** we find graph-traversal +
single-selector is insufficient on the benchmarks. That's a Phase-4 escalation, gated on
evidence — same discipline as deferring CluStream.

---

## Feasibility verdict
- **Feasible? Yes**, all of it. None is exotic.
- **Worth it? The 4 "clearly right" items: yes, now (Phase 2/3).** The multi-agent
  orchestrator: **not yet** — it's a 1.6-2× cost bet whose marginal value over
  link-traversal is unproven, and the literature's own conclusion is "use it adaptively
  for hard queries only, never flat-broadcast." Build links first; escalate to agents
  only if links + hybrid leave residual misses.

---

## Where we use embeddings/similarity TODAY (for the user's accounting)
- `_assign_cluster` (write): cosine(query, centroids) → pick/spawn cluster.
- `cluster_router` (read): embedding-shortlist clusters + LLM pick + nearest-N union.
- `turn_selector` (read): `hybrid_shortlist` = cosine + BM25 over a cluster's turns.
- `retriever`: query enrichment embed; adjacency uses ids (no embed).
- `cluster.update_centroid` (write): incremental centroid mean per turn.
Embeddings are CHEAP (one model, batched). The cost driver is LLM CALLS, which is why
the agent multiplier matters and the embedding count doesn't.

---

## Sources
- MAO-ARAG: Multi-Agent Orchestration for Adaptive RAG — https://arxiv.org/pdf/2508.01005
- Agent-Orchestrated Adaptive RAG (comparative study) — https://arxiv.org/html/2606.05658v1
- Experience as a Compass: Multi-agent RAG w/ evolving orchestration — https://arxiv.org/pdf/2604.00901
- Agentic RAG developer guide (routing easy→1 / hard→4) — https://futureagi.com/blog/agentic-rag-systems-2025/
- A-Mem (link-based memory) — https://arxiv.org/pdf/2502.12110
- CLAG (agent clustering w/ size+cohesion guardrails) — https://arxiv.org/pdf/2603.15421
