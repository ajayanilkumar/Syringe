# Experiment: Mid-Turn Cross-Reference Recall

**Status:** design (pre-build) · **Owner:** Mitul · **Date:** 2026-06-29

## 0. One-line hypothesis

> When a turn is *primarily* about topic D but contains a **single weak clause**
> referencing an earlier fact from topic A, Syringe-as-is fails to surface the
> A-evidence on a later query that depends on that bridge — and **sub-turn fact
> nodes** (atomic facts extracted per turn, indexed and linked independently of
> the turn's dominant embedding) recover it.

This is the *hard-reference* case the README already measures, pushed one level
harder: the reference is not the user's explicit query ("from earlier…"), it's a
**buried clause inside an intermediate turn** that must be chained.

## 1. Why this is the right test (and what it must avoid)

Syringe already has three mechanisms that attack cluster-scatter cross-references:

| Mechanism | Where | Granularity |
|---|---|---|
| Reference links (`turn.references`, bidirectional, entity-boosted) | `graph.py:_wire_reference_links` | **turn** |
| Link traversal at read (cross-cluster hop) | `retriever.py:124` | **turn** |
| Entity-overlap ranking bonus + enriched-key embedding | `retriever.py:_v4_turn_score`, `metadata.py` | **turn / entity** |

So the experiment is **not** "does Syringe do cross-references" — it already does,
at turn granularity. The experiment isolates the **one regime those mechanisms
miss**: a reference whose signal is *too weak at the whole-turn level* to form a
link or clear the router.

**Design trap to avoid:** if the bridge clause cleanly names a shared entity
(`infra-cron`), the existing entity-overlap link (`graph.py:336`) will already
bridge it → **no delta**, false-negative result. To make the gap real, the bridge
mention must be **semantically dependent but lexically weak** — elliptical /
pronominal ("that cron job we set up", "the same rotation thing") so:

- the turn embedding is dominated by topic D (low cosine to the A-query),
- NER on the resolved turn may not re-surface the A-entity,
- the D-cluster summary (lossy) drops the clause entirely.

That is precisely the regime a **fact-level** node wins: the atomic fact
"billing webhook must not collide with the staging-DB password rotation" is
extracted as its own indexed unit and embeds near the A-query even though the
host turn does not.

## 2. The synthetic conversation (generation spec)

Generate **60–80 turns**, conversational (no tools required — this is a pure
memory-recall test; artifact tier stays dormant). Structure:

```
Turns  1– 3   Topic A setup (small talk + anchor introduction)
Turn   4– 8   ANCHOR FACT planted in cluster A:
              "the staging-DB password rotation runs nightly under the
               infra-cron service; rotating it restarts the auth pods"
Turns  9–38   ~30 turns across UNRELATED topics B,C,D,E (travel, a hiring
              thread, a frontend refactor, weekend plans). Pushes A out of the
              recency window (always_include_recent_k=4) into its own cluster.
Turn  ~40     BRIDGE TURN — primarily topic D (billing webhook), with ONE weak
              trailing clause: "...and let's make sure this doesn't step on that
              nightly cron thing from before." (no entity named, elliptical)
Turns 41–58   more unrelated topics (bridge turn also scrolls out of recency)
Turn  ~60     FINAL QUERY (the measured draw):
              "Could shipping the billing webhook accidentally break the auth
               pods?"  --> answerable ONLY by chaining bridge(40) -> anchor(4-8)
```

Gold context for the final query = **the anchor turns (4–8)** and ideally the
bridge turn (40).

**Two symmetric leaks must both be closed or the result is invalid:**
- *Bridge leak* (§1): if the bridge clause names the anchor entity, the existing
  entity link bridges it → baseline passes for the wrong reason → **false negative**.
- *Query leak* (just as fatal): if the final query shares vocabulary with the
  **anchor** (e.g. query says "auth pods", which only the anchor states), the
  retriever reaches the anchor *directly*, skipping the bridge → baseline passes,
  gap understated. The final query must be **bridge-reachable but anchor-disjoint**:
  it shares words only with the bridge topic (e.g. "billing webhook") and names
  *no* anchor term, so surfacing the anchor *requires* the bridge→anchor hop.

The natural phrasing is also the correct one: a real person asking the follow-up
does **not** remember the anchor's specifics (if they did they wouldn't need
memory) — they ask the generic risk question about the thing they were just
discussing ("what should we watch out for when we deploy the webhook?"). That is
maximally natural *and* forces the chain. Note this deliberately avoids the easy
"from earlier…" cue (§0) — the reference lives in the buried bridge clause, not
in the query.

**Generation method:** one LLM call (Gemini/Claude) with the structure above as a
template, emitting a JSON list of `{role, content}` exchanges. Plant the anchor,
bridge, and final query as fixed strings; let the model fill the ~50 filler turns
with varied, natural, genuinely-unrelated topics. Store at
`scripts/data/midturn_crossref_convo.json`. **Manually eyeball** that the bridge
clause stays elliptical and the final query stays lexically disjoint from the
anchor — the whole result hinges on this.

## 3. Baseline run (Syringe as-is)

```python
sg = Syringe(protocol=ResearchProtocol(),     # conversation domain
             embedding_model=..., llm=...,
             config=SyringeConfig())           # all defaults, full system
for exchange in convo[:-1]:
    sg.inject_messages(exchange)              # ingest 1..N-1
dose = sg.draw(final_query)                    # the measured retrieval
```

**Instrumentation (all already in the codebase — no new plumbing):**
- `dose.metadata["route_trace"]` → `RouteTrace`: `routed_clusters`, `routed_via`,
  `scored_turns` (per-turn score, best-first), `reasoning`.
- `dose.referenced_turn_ids` → did the **anchor turn ids (4–8)** make it in?
- `dose.metadata["cascade_trace"]` → router / turn_selector / fragmenter reasoning.

**Primary metric — hard-ref recall (binary, then averaged over seeds):**
```
hit = any(anchor_turn_id in dose.referenced_turn_ids for anchor_turn_id in [4..8])
```
**Secondary:** rank of the first anchor turn in `scored_turns`; total injected
tokens (precision/cost); whether the **bridge turn (40)** was selected (tells us
*why* it failed — no bridge vs. bridge-but-no-hop).

**Predicted baseline result:** miss (`hit=False`) in the elliptical-bridge
condition — the router won't pick cluster A (its summary never mentions billing
or auth pods), no reference link formed from turn 40 to the anchor (cosine too
low, no shared entity), so link traversal has no edge to follow. *We must
confirm this empirically, not assume it.* Run a **control** condition too: same
convo but with the bridge clause naming `infra-cron` explicitly — expect the
baseline to *pass* there, which validates that the existing machinery works and
the elliptical case is the true gap.

## 4. The fix: sub-turn fact nodes

Land in the seam the codebase already left open:
- `config.extract_facts_llm` (exists, unwired)
- `build_enriched_key(..., facts=...)` (already accepts facts)
- `metadata.py` docstring already names an `LLMExtractor` that doesn't exist yet

**Mechanism (minimal, additive, behind the flag — keeps baseline intact):**

1. **Extract** at ingest: per turn, an LLM (or GLiNER2) call emits 0–N *atomic
   facts* — self-contained claims, each resolved like `resolved_text` is. The
   bridge turn yields a fact: *"the billing webhook must not collide with the
   nightly staging-DB password rotation."* Store as `turn.facts: List[Fact]`,
   each with its own embedding.
2. **Index**: fold fact text into the enriched-key embedding (already supported),
   AND give each fact its own vector so a fact can match a query its host turn
   can't.
3. **Link**: extend `_wire_reference_links` to also link on **fact↔fact** and
   **fact↔anchor-turn** similarity. The bridge fact embeds near the anchor fact
   ("password rotation … restarts auth pods") → an edge forms that the
   whole-turn embedding never would.
4. **Traverse**: at read, the final query "break the auth pods" matches the
   anchor fact directly (strong cosine), and/or the bridge fact, whose link now
   reaches the anchor turn via the new edge. Existing link-traversal (hops=1)
   does the rest.

Toggle: `SyringeConfig(extract_facts_llm=True, ...)`. The **only** difference
between baseline and treatment runs is this flag — clean ablation.

## 5. Treatment run + the delta

Identical harness, identical convo/seeds, flip the flag:
```python
config = SyringeConfig(extract_facts_llm=True)
# ... same inject loop, same draw(final_query) ...
```

**Report table — the deliverable for Ajay. Four first-class runs, not two.**
The headline number is only credible if the two diagnostic runs (control +
linking-off ablation) bracket it: the control proves the machinery isn't broken,
the ablation proves the win is the *edge*, not just extra vectors.

| # | Run | Bridge style | facts | linking | hard-ref recall | anchor rank | bridge-40 hit | tokens | What it proves |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Baseline (as-is) | elliptical | off | off | _expect 0_ | — | ? | — | the gap is real |
| 2 | Baseline control | explicit-entity | off | off | _expect 1_ | — | ? | — | machinery works → dilution is the cause |
| 3 | Facts, no link (ablation) | elliptical | on | **off** | _expect ~0_ | — | ? | — | extra text alone doesn't bridge |
| 4 | **Facts + linking (treatment)** | elliptical | on | on | _expect 1_ | — | ? | — | the **fact edge** is what recovers it |

A clean result is the full pattern, not just run 4 passing:
- Run 1 **misses** (gap confirmed),
- Run 2 **hits** (existing system isn't simply broken — elliptical dilution is
  the true variable),
- Run 3 still **misses** or barely moves (the win is *not* "more vectors help
  everything"),
- Run 4 **hits** (the fact-level edge is the mechanism).

If run 3 already hits, the story changes from "linking bridges it" to "fact text
in the enriched key bridges it" — still a win, but a *different* claim; report it
honestly rather than forcing run 4 to look special.

Run **5–10 generated seeds** (different filler topics, different anchor/bridge
surface forms) and report mean recall ± spread per run — a single convo can pass
or fail by luck of the router.

## 6. Threats to validity / things that would sink the result

- **No-delta because baseline already passes** → bridge clause leaked an entity.
  Mitigation: the explicit-entity control + manual inspection in §2.
- **Win comes from generic recall, not facts** → the extra fact embeddings just
  add more vectors that help everything. Mitigation: ablate — fact extraction ON
  but fact-linking OFF (`build_enriched_key` only) vs. full fact-linking, to show
  the **linking**, not just the extra text, is what bridges.
- **LLM fact extraction is non-deterministic** → fix seed/temperature=0 on the
  extractor; log the extracted facts per turn so the bridge fact's presence is
  auditable.
- **Offline mode (`ExtractiveLLM`) can't extract real facts** → this experiment
  needs a real LLM for extraction + a real embedding model; the hashing/offline
  stack will not reproduce it. Use Gemini (already first-class) end-to-end.
- **Shared collision-object entity path (two natural sub-regimes)** → a real
  collision *inherently shares the resource* (the replica / cache / payment path),
  so the bridge turn and anchor often share a concrete noun even when the *back-
  reference itself* is weak (pronominal/elliptical). That shared noun can form an
  entity-overlap reference link → **baseline may already bridge it**. This is not a
  generation defect to massage away (doing so would engineer the gap); it splits
  the regime into *shared-object* (medium) and *no-shared-object* (hard, e.g.
  `infra`'s "that nightly thing"). Mitigation: **measure it, don't tamper** — the
  harness logs bridge↔anchor and query↔anchor token/entity overlap per seed, so
  every baseline pass/miss is explainable, and we report which sub-regime each
  seed lands in rather than forcing all seeds into the hard case.

**Implementation reality check (verified against the code, 2026-07-01):**
- `config.extract_facts_llm` is declared but **read nowhere** — fully unwired;
  `LLMExtractor` exists only as a docstring name in `metadata.py`. So runs **3 and
  4 both require the fix**; only runs **1–2 (baseline + control) are runnable on
  the current codebase**. Build order below reflects this.
- `build_enriched_key(text, entities, keyphrases, facts=None)` **does** already
  accept `facts=` (folds them into the enriched-key string) — so run 3's "extra
  text, no link" behavior is a *small* wiring job; run 4 needs a new fact-level
  edge pass + a `use_fact_links` toggle in `_wire_reference_links`.

## 7. Anti-overfitting protocol (committed constraints, not vibes)

The fatal risk here is *self-dealing*: we author both the test convo and the fix,
so it is trivially easy to tune the bridge clause until the fix wins on the one
sentence we wrote. That produces a rigged delta that vanishes on real data. The
goal is to be **slightly surprised when the fix wins** — if every seed's outcome
is predictable before running, we built a demo, not an experiment. The following
are hard rules, frozen before the first run.

**7.1 Generate structurally, don't hand-write the bridge to be beatable.**
Feed Gemini a *structural* spec (anchor topic, ~30 unrelated turns, one trailing
reference, final query) and let it write the natural language. We do **not**
hand-author the elliptical clause tuned to clear our extractor but trip the
baseline. Read the output once to confirm it reads like a real person trailing
off mid-thought — **not** to confirm it's winnable. If a clause has to be
massaged to make the delta appear, the delta isn't real; discard that seed.

**7.2 Freeze gold labels and the extractor prompt before any run.**
Gold context (which turns are the anchor) is fixed at *generation* time by the
convo's logic, committed to the JSON, and never redrawn after seeing what the
retriever returned. The Gemini fact-extraction prompt is written generically
("extract atomic, self-contained claims from this turn") and frozen **before**
we check whether it catches the bridge — no per-convo prompt tuning.

**7.3 Seeds must vary the *failure mechanism*, not the topic skin.**
Swapping filler topics (travel → hiring → frontend) is fake diversity. Real
diversity varies *how the reference goes weak*: pronominal ("that thing we set
up"), elliptical ("the same rotation, basically"), synonym-substituted ("the
nightly key-cycling job"), tense/aspect-shifted ("what we'd been rotating").
A win must hold across these, or it's a win against one surface form.

**7.4 Keep a held-out seed we never inspect** until the final run. If the fix
only works on convos we eyeballed, that's the tell — report it.

**7.5 Report the losses.** Accidental baseline hits, treatment misses on some
seeds, high variance — all go in the §5 table. An honest 6/8 beats a suspicious
8/8. Per-seed rows, not just the mean.

**7.6 Decouple the two sides.** The person/prompt generating convos should not be
reasoning about the extractor internals at generation time, and vice versa. In
practice: generate and commit *all* seeds first, then build the extractor against
the frozen prompt, then run — never iterate one against the other.

## 8. Build order (once this doc is approved)

**Progress (2026-07-08 — see `FINDINGS_midturn_crossref.md` §0 for the live tracker):**
steps 1-3 DONE (validity gate passed, F8); step 4 NOT STARTED; step 5 blocked on step 4.

1. ✅ `scripts/gen_midturn_convo.py` — generate + cache the convo(s) (elliptical +
   control variants, N seeds). *Since approval:* added a concept-noun leak gate
   (F6) — the original raw-overlap metric F4 flagged was mostly filler noise.
2. ✅ `scripts/run_midturn_crossref.py` — the harness: ingest loop, `draw()`, pull
   `route_trace`, compute recall/rank/tokens, emit the §5 table as JSON + md.
   *Since approval:* backend moved off Anthropic (credit exhausted) onto the
   codebase's default OpenAI provider factory for the LLM; Gemini embeddings kept
   constant (F5's threshold-coupling caveat).
3. ✅ Run **baseline** (both bridge styles), record numbers, confirm the predicted
   miss. *Gate:* if baseline already hits the elliptical case, stop and redesign
   the bridge — the gap isn't where we think. **Result: gate passed (F8)** —
   `mobile`/synonym (0 concept-noun leak) genuinely misses under `baseline_strict`
   (`completeness_check=False`; F7 found the non-strict baseline was masking the
   gap via the recall back-fill). `infra` is a shared-object sub-regime, not the
   hard case. `datapipe`/`ml` not yet re-probed on the new backend.
4. ⬜ **NOT STARTED.** Implement `LLMFactExtractor` in `metadata.py` + wire
   `extract_facts_llm` into `_ingest_exchange` (`turn.facts`, fact embeddings) and
   `_wire_reference_links` (fact-level edges). Tests first (`tests/test_facts.py`).
   Target: `mobile`/synonym on `baseline_strict` recall 0→1 with non-null anchor_rank.
5. ⬜ Run **treatment**, fill the table, write up the delta. Blocked on step 4.

## 9. Open question for reviewer

The original pitch was a **cluster-summary graph** (`CLUSTER_RELATED_TO`, defined
but unwired). We are deliberately *not* building that first, because the summary
tier is the lossiest place to catch a buried clause (if it survived into the
summary, routing would already work). Sub-turn facts attack the gap at the tier
where the signal still exists. The cluster-graph remains a possible *secondary*
ablation if fact nodes prove insufficient at high turn counts.