# Clustering & Retrieval Re-Architecture — SOTA Research Synthesis

Date: 2026-06-21. Purpose: redesign Syringe's clustering + retrieval to fix the N3
thread-scatter collapse with a **domain-general** mechanism (conversation AND tools),
grounded in current literature.

---

## 1. The problem (recap)

Embedding-centroid "topic clustering" assigns each turn to the nearest cluster at
write-time. As one conversation thread drifts topic (LGBTQ → career → adoption →
necklace), its turns SCATTER across clusters (Caroline: 96/38/10 across 3 clusters).
Single-cluster routing then misses the sibling cluster holding the evidence → recall 0.
The same failure is *latent* in tools: an embedding centroid can't represent "step 14
used the variable step 6 produced."

**Root insight:** a single hard cluster assignment per turn, decided at write-time by
one drifting embedding, is the wrong primitive. The literature converges on three
fixes, which compose.

---

## 2. What SOTA does (4 relevant lines of work)

### (A) A-Mem — agentic memory via linking, NOT hard clustering  [arxiv 2502.12110]
- Each note carries LLM-generated **keywords + tags + a contextual description**
  (intent/outcome), plus the embedding.
- **Link generation:** a new note forms **bidirectional links** to existing notes above
  a similarity threshold — building an interconnected graph, not buckets.
- **Memory evolution:** arrival of a new note can **update** linked notes (supplement,
  refresh recency, reconcile conflicts), so structure adapts over time.
- **Retrieval:** embedding similarity → then **graph traversal over links** → clusters
  only as a tertiary efficiency layer.
- **Why it matters to us:** this is exactly the reference-graph traversal we hypothesized.
  Links survive topic drift because they're pairwise, not centroid-based. **Scatter-proof
  by construction.**

### (B) CLAG — agent-driven adaptive clustering  [arxiv 2603.15421]
- An **LLM agent** decides assign-vs-new-cluster (not pure cosine threshold).
- **Dynamic reorganization:** size limits + **cohesion/drift monitoring** trigger
  re-clustering; **fallback to secondary clusters** so evidence in a sibling cluster
  isn't missed (we already added a crude version of this = router top-N union).
- Centroids/summaries updated incrementally per turn.
- **Why it matters:** validates that our exact knobs (size-limit split, drift re-cluster,
  secondary-cluster fallback) are the SOTA-recognized levers. Confirms direction.

### (C) CluStream — online micro-clusters + offline macro-clustering  [VLDB'03, classic]
THE algorithmic backbone. Two-phase decouples write-stability from read-topics:
- **Micro-cluster** = a Cluster Feature vector: `(CF2^x, CF1^x, CF2^t, CF1^t, N)`
  = sum-of-squares of points, sum of points, sum-sq of timestamps, sum of timestamps,
  count. **Additive** → merging two micro-clusters is just **CF_a + CF_b** (O(1)).
- **Online absorb:** new point → nearest micro-cluster; absorbed if within its
  **maximal boundary** (= f × std-dev of members' distance to centroid); else **spawn a
  new micro-cluster**.
- **Bounded count:** when over budget, **delete a stale** micro-cluster (old timestamp
  centroid via CF^t) **or merge the two closest** (additive CF). O(1) maintenance.
- **Offline macro-cluster:** ON DEMAND (at query time / periodically), run k-means or
  similar over the micro-cluster centroids to derive the *current* topic structure.
- **Centroid from CF (no raw data needed):** `centroid = CF1^x / N`,
  `radius = sqrt(CF2^x/N − (CF1^x/N)^2)`, `mean_timestamp = CF1^t / N`.
- **Why it matters:** micro-clusters give STABLE fine-grained units (a thread's turns
  stay together in micro-clusters); macro-clustering re-derives topics fresh each time
  so it never goes stale → kills scatter without expensive global re-clustering. Split
  and merge are O(1) via additive CF vectors.

### (D) Proposition/metadata key-expansion — richer per-turn retrieval keys
  [Dense X Retrieval 2312.06648; LongMemEval key-expansion; metadata-RAG 2510.24402]
- **Propositions:** index atomic claim-level statements (best retrieval granularity in
  Dense X). For us: a turn → a few atomic facts, each independently retrievable.
- **Key expansion (LongMemEval §5.3):** key = value **+ extracted facts/keyphrases**
  → +9.4% recall@k, +5.4% QA. Don't just embed the raw turn; embed
  turn + facts + entities.
- **Metadata per unit:** entities (who/what), timestamp (when), keyphrases, content
  type — enables **filtered/hybrid retrieval** (entity match, time-range, BM25 on
  proper nouns) alongside dense.
- **Why it matters:** directly answers "what features/metadata to attach per turn for
  easier retrieval." Multi-vector (value + fact + entity + time) gives multiple
  retrieval pathways → robust to any single signal failing.

---

## 3. Proposed Syringe architecture (compose A+C+D, keep B's spirit)

The unifying move: **turns get rich metadata + reference links at write-time; retrieval
traverses links + uses micro/macro clusters as a routing hint, not a hard gate.**

### Write-time, per turn (TurnNode enrichment — answers your metadata question)
Attach, at ingest:
1. **entities** (LLM/NER: people, objects, places) — `["Caroline","LGBTQ support group"]`
2. **keyphrases** (cheap) and **atomic facts** (1-3 propositions) for key-expansion
3. **timestamp** (already have it) + **mean-timestamp** for time-aware retrieval
4. **multi-vector key:** embed `turn_text + facts + entities` (not just raw turn)
5. **reference edges** (populate the LATENT `TurnNode.references`):
   - tools: explicit artifact lineage (produced@A → consumed@B) — FREE, deterministic
   - conversation: link to prior turns sharing an entity (entity-overlap) and/or
     above-threshold embedding similarity (A-Mem style), + temporal adjacency (±1)

### Clustering (CluStream two-phase, replaces hard single-assignment)
- **Online micro-clusters** with additive CF vectors. A turn absorbs into nearest
  micro-cluster within boundary `f`; else spawns one. Maintenance (merge closest /
  delete stale) is O(1). A thread's turns co-locate in a handful of stable
  micro-clusters even as topic drifts (because micro-clusters are fine-grained).
- **Macro-clusters on demand:** when routing, derive topic clusters from micro-cluster
  centroids (cheap k-means over centroids). Always fresh → no stale scatter. This is
  also the principled version of your "split at a turn limit" — split/merge fall out of
  micro-cluster boundary + budget, not an ad-hoc threshold.

### Retrieval (graph-traversal + hybrid, clusters as hint)
1. **Seed:** hybrid (dense multi-vector + BM25) over micro-cluster reps → candidate turns.
2. **Expand:** traverse **reference links** (entity/dep edges) + **temporal adjacency**
   from seeds → pulls connected evidence regardless of which macro-cluster it's in.
   (This is the scatter fix: evidence reached via links, not via routing to its cluster.)
3. **Cluster as ranking signal, not gate:** boost turns in the query's macro-cluster;
   don't exclude others.
4. LLM selector reasons over the assembled candidate set (as today).

---

## 4. Migration path (incremental, measurable — keep the runs-as-method discipline)

Phase 1 (cheap, done): router top-N union + adjacency + query enrichment. [shipped]
Phase 2 (metadata): add entities/facts/keyphrases + multi-vector key at write-time;
  hybrid uses them. Localized to ingest + shortlist. Measurable on recall@k by category.
Phase 3 (links): populate TurnNode.references (entity-overlap + adjacency + tool
  lineage); retrieval traverses them. This is the real scatter fix — test if it
  subsumes the need for cluster surgery.
Phase 4 (CluStream): replace hard `_assign_cluster` with online micro-clusters +
  on-demand macro-clustering ONLY if Phase 3 leaves residual scatter. Biggest change;
  do last, with evidence it's needed.

Decision rule: after each phase, re-run N1/N3/N6 + per-category recall@k. Stop when the
accumulation curve is flat and recall is high — don't build Phase 4 if Phase 2+3 fix it.

---

## 5. Why this is domain-general (the bar the user set)
- **Reference links** unify tools (explicit data deps) and conversation (entity/topic
  mentions) under one traversal mechanism.
- **Micro/macro clusters** are domain-agnostic (operate on embeddings + CF stats).
- **Multi-vector metadata keys** help both (proper-noun tool names AND conversational
  entities via BM25; facts via propositions).
- **Nothing here is LoCoMo-specific** — the same code path serves AppWorld artifact
  reuse, CoSQL callbacks, tau-bench tool deps.

---

## Sources
- A-Mem: Agentic Memory for LLM Agents — https://arxiv.org/pdf/2502.12110
- CLAG: Adaptive Memory Organization via Agent-Driven Clustering — https://arxiv.org/pdf/2603.15421
- CluStream (Aggarwal et al., VLDB'03) — http://www.cs.albany.edu/~jhh/courses/readings/aggarwal.vldb03.clustering.pdf
- DenStream / stream-clustering survey — https://www.getfocal.co/post/comparing-data-stream-clustering-algorithms
- Dense X Retrieval (proposition granularity) — https://arxiv.org/pdf/2312.06648
- Metadata-Driven RAG — https://arxiv.org/html/2510.24402v1
- Beyond a Million Tokens (long-term memory benchmark) — https://arxiv.org/pdf/2510.27246
