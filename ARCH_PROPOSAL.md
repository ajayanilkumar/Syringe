# Architecture Proposal — Clustering & Retrieval Rework

Date: 2026-06-21. Status: **PROPOSAL for review — not yet approved.**
Companion to [CLUSTERING_RESEARCH.md](CLUSTERING_RESEARCH.md) (the SOTA evidence).

This doc exists to answer one question honestly before we build anything:
**"Is this re-architecting everything we've done?"** Short answer: **no.** Below,
every part of the system is explicitly marked KEEP / CHANGE / REPLACE, with the *why*
for each change and the *cost of NOT* changing it.

---

## 0. First: what we are NOT touching (the bulk of the work is safe)

These are DONE and this proposal does **not** alter them:

| Component | Status | Why it's safe |
|---|---|---|
| Message-list schema (`core/messages.py`) | KEEP | The open-role exchange ingestion is orthogonal to how turns relate. |
| 3-tier store shape (Cluster/Turn/Artifact) | KEEP | We change *how turns link*, not the tiers themselves. |
| Schema-driven artifact activation | KEEP | Unchanged. |
| Eval harnesses (convmem/cosql/appworld/tau) | KEEP | Two-axis metrics (judge + F1 + recall@k) are the measurement substrate for THIS work. |
| All benchmarks + paper-faithful loaders | KEEP | LoCoMo + LongMemEval fixes stay. |
| Baselines (mem0/langmem/zep/llamaindex/resum) | KEEP | + we ADD A-Mem (see §5). |
| `inject_messages` / `observe` / `flush` write API | KEEP | We add metadata *inside* ingest, not a new API. |

**Surface area of the proposed change:** ~3 files in `operations/retrieval/` + small
additions to `core/types.py` (TurnNode fields) and the ingest core in `core/graph.py`.
NOT a rewrite. The retrieval layer is ~750 LOC total; we touch a fraction.

---

## 1. The ONE thing that's actually wrong

A turn gets **a single hard cluster assignment at write-time**, decided by one drifting
embedding (`_assign_cluster`, graph.py:398). Read-time routing then trusts that
assignment. When a thread drifts topic, its turns scatter across clusters and
single-cluster routing misses the evidence (N3: recall 0.00).

Everything else in retrieval is downstream of this one decision. So the proposal is
**not** "rebuild retrieval" — it's "**stop relying on a single hard cluster assignment
as the retrieval boundary**," via the smallest changes that achieve it.

---

## 2. Proposed changes — KEEP / CHANGE / REPLACE, with why-for-each

### Change 1 — Turn metadata enrichment  [CHANGE, additive]
**What:** at ingest, attach to each `TurnNode`: `entities` (LLM/NER),
`facts` (1-3 atomic propositions), `keyphrases`, and a **multi-vector key** =
embed(`turn_text + facts + entities`) instead of embed(raw query).
**Why:** Dense-X + LongMemEval §5.3 show key-expansion gives +9.4% recall@k. Proper
nouns ("Yamaha FG800") and entities are the exact-match signals embeddings smear and
the thing our multi_hop misses depend on.
**Cost of NOT doing it:** retrieval keeps missing entity/fact-anchored evidence.
**Blast radius:** `_ingest_exchange` (add fields) + `TurnNode` (+4 optional fields) +
shortlist uses them. **Back-compat:** all fields Optional; nothing breaks if absent.
**Reversible:** yes (config flag `enrich_turns`).

### Change 2 — Reference edges (the real scatter fix)  [CHANGE, activates latent field]
**What:** populate the ALREADY-EXISTING `TurnNode.references: List[int]` at write-time:
- tools: explicit artifact lineage (turn that *produced* an artifact ↔ turn that
  *consumes* it) — deterministic, free.
- conversation: link to prior turns sharing an entity (entity-overlap) and/or above a
  similarity threshold (A-Mem style), + temporal adjacency (±1).
Retrieval **traverses these edges** from seed turns.
**Why:** A-Mem shows link-traversal is scatter-PROOF — links are pairwise so topic
drift can't break them. This reaches evidence regardless of which cluster it landed in.
This is the principled version of "multi-cluster retrieval."
**Cost of NOT doing it:** scatter persists; we keep band-aiding with router top-N.
**Blast radius:** ingest (populate edges) + retriever (traverse). `references` field
already exists — we're activating it, not adding structure.
**Reversible:** yes (config `use_reference_edges`).

### Change 3 — Clusters become a RANKING HINT, not a hard gate  [CHANGE, behavior]
**What:** retrieval seeds via hybrid search over the whole graph (dense multi-vector +
BM25), then expands via reference edges + adjacency. Cluster membership becomes a
**ranking boost** ("in the routed cluster → +score"), not an exclusion filter.
**Why:** removes the single-cluster gate that causes the collapse, while keeping
clusters useful for ranking/efficiency. (Phase-1 router top-N was a crude first step
toward this.)
**Cost of NOT doing it:** evidence in non-routed clusters stays unreachable.
**Blast radius:** `turn_selector` candidate sourcing + `retriever` flow. Router still
runs, just no longer gates.
**Reversible:** yes (config `cluster_as_gate` true = old behavior).

### Change 4 — CluStream micro/macro clustering  [REPLACE, BIGGEST — DEFERRED]
**What:** replace hard `_assign_cluster` with online **micro-clusters** (additive CF
vectors, O(1) merge/split, boundary-factor absorb-or-spawn) + **on-demand
macro-clustering** (k-means over micro-centroids at routing time).
**Why:** makes split/merge principled (your "split at turn limit" falls out of boundary
+ budget) and macro-clusters always fresh → never stale-scattered.
**Cost of NOT doing it:** if Changes 1-3 fully fix scatter, ZERO — this may be
unnecessary.
**Blast radius:** LARGEST — replaces `cluster_assign.py`, changes `TopicCluster`,
touches maintenance. This is why it's **deferred and gated on evidence.**
**Decision rule:** only build if N1/N3/N6 recall is STILL not flat after Changes 1-3.

---

## 3. Why this is NOT "re-arching everything"

- **3 of 4 changes are additive or behavioral** (new optional fields, activate a latent
  field, flip a gate to a boost). None rewrites a subsystem.
- **The big rewrite (Change 4) is explicitly deferred** and may never be needed.
- **Everything in §0 is untouched.** The schema, tiers, harnesses, metrics, baselines,
  benchmarks — the 80% of the work — stand.
- Every change is **config-gated and reversible**, so we ablate each one's effect on
  recall@k and roll back any that doesn't pay.

The honest framing: we built a memory framework whose ONE weak joint is "single hard
cluster assignment." This proposal reinforces that joint with SOTA techniques, smallest
change first, biggest/riskiest change last and only if proven necessary.

---

## 4. Migration & measurement (runs-as-method)

| Phase | Change(s) | Re-run | Stop condition |
|---|---|---|---|
| done | router top-N + adjacency + query-enrich | N1/N3/N6 | (in progress) |
| P2 | Change 1 (metadata/multi-vector) | N1/N3/N6 + per-cat recall | — |
| P3 | Change 2 + 3 (edges + cluster-as-hint) | N1/N3/N6 | **scatter fixed? → stop** |
| P4 | Change 4 (CluStream) | N1/N3/N6 | only if P3 leaves residual scatter |

After EACH phase: per-category recall@k on LoCoMo (+ a tool benchmark for
domain-generality). Build the next phase only if the curve isn't flat yet.

---

## 5. A-Mem as a baseline  [NEW BASELINE — required]
Since Change 2 borrows A-Mem's linking idea, **A-Mem must be a benchmarked baseline** or
reviewers will ask "isn't this just A-Mem?". 
- Add `AMemConvContext(ConvContextManager)` adapter (same pattern as mem0/zep).
- Run it on LoCoMo + LongMemEval with the same two-axis metrics (judge/F1 + recall@k).
- **The contribution claim must then be explicit:** what Syringe does that A-Mem
  doesn't — e.g. schema-driven tiers + artifact activation for TOOL agents (A-Mem is
  conversation-only), hybrid+threshold retrieval, two-axis eval, domain-generality
  across tool + conversational benchmarks. If we can't articulate the delta over A-Mem,
  that's a finding we need to know NOW, not at review.

---

## 6. Open questions for you (decide before P2)
1. Entity/fact extraction = extra LLM call per turn at ingest. Acceptable cost, or
   cheaper (spaCy NER + keyphrase) first, LLM-facts only if needed?
2. Reference edges at write-time (cost, but stable) vs read-time (cheap, recomputed)?
3. Do we want A-Mem baseline FIRST (to know the bar) before building Changes 1-3?
4. Is "domain-general across tool + conversation" still the hard requirement that
   should veto any LoCoMo-only fix? (I'm assuming YES.)
