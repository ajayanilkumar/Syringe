# Re-Clustering (Cluster Split) — Logical Design

Date: 2026-06-21. Status: **design for review.** Sequenced AFTER the 4 clear wins
(linked-list edges · inter-cluster links · query enrichment · metadata). Do not build
until those land and we re-measure.

Goal: when a cluster exceeds a turn limit `k`, split it so its turns regroup into
existing or new clusters — **LLM decides the grouping, but bounded so it's cheap and
reproducible.** Avoid the trap of "re-embed + LLM-judge every turn on every split."

---

## 1. The trap to avoid
Naive version: on split, ask an LLM "which cluster does each of these k turns belong
to?" — that's O(k) LLM calls per split, non-deterministic, unablatable. With splits
firing repeatedly under accumulation, this dominates cost. **Rejected.**

## 2. The logical decomposition (cheap signal → bounded LLM adjudication)

A split is two separable problems:
- **(P1) Find the candidate sub-groups WITHIN the cluster** — cheap, deterministic,
  NO LLM (embeddings + free signals).
- **(P2) Decide the FINAL boundary + naming** — ONE bounded LLM call over the sub-group
  *summaries*, not the raw turns.

### P1 — propose sub-groups (no LLM)
When `len(cluster.turn_ids) >= split_turn_limit` (default e.g. 30), partition its turns
into 2-3 sub-groups using a blend of CHEAP signals (all already computable):
- **semantic:** 2-means on the turns' embeddings (we have them) → natural topic break.
- **temporal:** the linked-list edges give contiguous spans; prefer splits that keep
  contiguous runs together (a thread is usually temporally local).
- **persona/speaker:** speaker change is a free signal (we have role per turn) — a
  user→user handoff or speaker flip is a natural boundary (user's persona-shift idea).
- **metadata/entity:** turns sharing an entity set cohere (once metadata lands).
Output: 2-3 proposed sub-groups + each one's centroid + a 1-line extractive summary.
Cost: embeddings only. Deterministic. Ablatable (turn each signal on/off).

### P2 — adjudicate (ONE LLM call)
Give the LLM: the parent cluster summary + the 2-3 sub-group summaries + the
labels/summaries of OTHER existing clusters. Ask it to decide, FOR EACH SUB-GROUP, one
of: `{keep_as_split_of_parent, merge_into_<existing_cluster>, form_new_cluster}`.
- This is **1 call per split**, not O(k). The LLM reasons over ~5-6 summaries, not k
  raw turns.
- Output is a small assignment map: sub-group → destination. We then move turn_ids in
  bulk (reuse `_merge_clusters` centroid math; add a `_split_cluster` dual).
- Hallucination guard: only existing/parent/new ids accepted (like cluster_router).

## 3. When does it fire (trigger — cheap, no LLM)
- **Primary:** `len(turn_ids) >= split_turn_limit`. Hard, simple, reproducible.
- **Secondary (optional, later):** cohesion drop — if intra-cluster embedding variance
  (computable from the CF-style sums) exceeds a threshold, the cluster has drifted and
  is splittable even under the limit. CLAG uses exactly this guardrail.
- Fires inside `_maintain_clusters` (already runs every `maintenance_interval` turns),
  so split + existing merge are co-located and run on the same cadence — NOT per turn.

## 4. What it touches (blast radius — small, mirrors existing merge)
- `_maintain_clusters`: add a split pass (mirror of the merge pass).
- new `_split_cluster(parent, subgroups, assignment)`: reuse `_merge_clusters` centroid
  recompute; reassign `turn.cluster_id` in bulk; regenerate summaries for affected
  clusters (already have `regenerate_cluster_summary`).
- `config`: `split_turn_limit: int = 30`, `split_max_subgroups: int = 3`,
  `split_cohesion_threshold: float` (secondary trigger, default off).
- **Inter-cluster LINKS (from the 4 wins) make split SAFE:** even if a split scatters
  related turns, the links preserve cross-cluster reach. So split correctness becomes a
  ranking/efficiency concern, not a recall cliff. **This is why links come first.**

## 5. Cost
- Trigger: free (length check).
- P1: embeddings only (cheap, already computed for these turns).
- P2: **1 LLM call per split event** (over summaries). Splits are rare (every time a
  cluster crosses k turns), so amortized cost is ~1 extra call per k turns ≈ negligible
  vs the per-turn write cost.
- Contrast with the rejected naive design (O(k)/split) and the agent design (C_near/draw).

## 6. Reproducibility & ablation
- P1 is deterministic → same sub-groups every run (given embeddings).
- P2 is the only stochastic step; log its assignment decisions to the trace so splits
  are auditable.
- Each signal (semantic/temporal/persona/entity) is a config flag → we can measure which
  actually helps recall@k, per the runs-as-method discipline.

## 7. Open questions (decide before building)
1. `split_turn_limit` value — needs tuning; start at 30, sweep against recall@k.
2. Do we split into exactly 2, or let P1 propose 2-3? (Start with 2-means → 2; allow 3.)
3. Should a sub-group be allowed to merge into an EXISTING cluster (cross-thread
   consolidation), or only split-off / new? (Allowing merge is more powerful but risks
   re-introducing scatter — gate it.)
4. Does split even help once inter-cluster LINKS exist? **Must re-measure after the 4
   wins — split may be a refinement, not a necessity** (same gate we applied to
   CluStream). Build only if big clusters still hurt recall WITH links in place.

---

## Summary
Re-clustering = **cheap deterministic sub-grouping (P1, no LLM) + one bounded LLM
adjudication over summaries (P2)**, triggered by a hard turn-limit inside the existing
maintenance pass. Cost ≈ 1 LLM call per split (rare), not O(k). It's the dual of the
merge we already have. Crucially it's **gated on evidence**: build it only if, after the
4 clear wins (esp. inter-cluster links), oversized clusters still measurably hurt recall.
