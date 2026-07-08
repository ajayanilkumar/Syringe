# Findings Log — Mid-Turn Cross-Reference Experiment

**Companion to:** `EXPERIMENT_midturn_crossref.md`
**Purpose:** a running, append-only record of every concrete finding uncovered while
building and running the experiment. Each entry is dated, states what we observed,
*why it matters*, and what it changes about the plan. Newest findings at the top of
§2. Do not delete entries — supersede them (mark `SUPERSEDED BY Fxx`) so the reasoning
trail stays intact.

**How to use:** every time we learn something non-obvious — a seam that's wired or
unwired, a result that flips, a quota wall, a validity threat — add an entry. This is
the artifact that answers "what did we actually learn?" for Ajay, distinct from the
raw numbers in `scripts/data/midturn/results/`.

---

## 0. Phase progress tracker (update in place)

Maps to the build order in `EXPERIMENT_midturn_crossref.md` §8 (steps 1-3 = Phase 0/1
here, step 4 = Phase 2, step 5 = Phase 3).

- [x] **Phase 0 — Provider wiring.** Harness (`run_midturn_crossref.py`) rewired off the
      dead Anthropic key onto the codebase's default provider factory: **OpenAI cascade
      LLM** (`make_summary_llm`/`make_reasoning_llm`, `gpt-5.4-nano`/`gpt-5.4-mini`) +
      **Gemini embeddings held constant** (`gemini-embedding-001`, keeps the reference-link
      cosine threshold calibrated — F5). Smoke-tested end-to-end (construct → ingest →
      draw, `unsupported=[]`). Env-key checks updated (needs `OPENAI_API_KEY` +
      `GOOGLE_API_KEY`).
- [x] **Phase 1 — Close the leak + confirm a genuine miss (validity gate).** Built a
      concept-noun leak gate in `gen_midturn_convo.py` (gates elliptical bridges against
      the frozen `anchor_fact`/`anchor_entity` spec, not raw generated text — F6 corrected
      F4's inflated metric). Ran the baseline probe on the new backend. **Gate result:
      PASSED (F8)** — `mobile`/synonym (0 concept-noun leak) genuinely misses under
      `baseline_strict`. `infra` (2-noun leak) hits via the entity-overlap link — logged as
      the shared-object sub-regime, not the hard case (F7 also surfaced: `baseline`
      non-strict was masking this via the `completeness_check` back-fill).
- [ ] **Phase 2 — Build the fix (NOT STARTED).** Additive, flag-gated, seams pre-cut (F1):
      1. `LLMFactExtractor` in `operations/metadata.py` (structured OpenAI call, frozen
         generic prompt, temp=0, per-turn fact logging).
      2. Wire into ingest (`graph.py:492`): `turn.facts` populated, passed into the
         existing `build_enriched_key(..., facts=)` call → **Run 3** (`facts_nolink`).
      3. Per-fact embedding field + `config.use_fact_links` + fact-edge pass in
         `_wire_reference_links` → **Run 4** (`facts_link`). Read-path link traversal
         (`retriever.py:129-142`) needs no change — it already follows `turn.references`
         generically.
      4. Tests first (`tests/test_facts.py`).
      5. Measurement config: `baseline_strict` (`completeness_check=False`) is mandatory
         per F7, or a real fact-edge win is invisible.
      **Target:** `mobile`/synonym on `baseline_strict`, recall 0→1 with a **non-null**
      `anchor_rank` (proves the fact edge reached the anchor, not the back-fill).
- [ ] **Phase 3 — Full 4-run table** across all 5 mechanisms + held-out `oncall` seed
      (not yet generated). Not started; blocked on Phase 2.

---

## 1. Current status (update in place)

- **Experiment scripts:** built (`scripts/gen_midturn_convo.py`, `scripts/run_midturn_crossref.py`).
- **Convos generated:** 4 seeds × 2 styles (infra, datapipe, mobile, ml — elliptical + explicit). Held-out `oncall` not yet generated. Originals backed up to `scripts/data/midturn/_leaky_backup/`.
- **Backend in use (2026-07-08):** **OpenAI cascade LLM (`gpt-5.4-nano`/`gpt-5.4-mini`, the codebase-default provider) + Gemini embeddings (`gemini-embedding-001`).** Built via the provider factory in the harness. Anthropic path retired (credit exhausted); embeddings held on Gemini to keep the reference-link cosine threshold calibrated (F5). Requires OPENAI_API_KEY + GOOGLE_API_KEY.
- **Leak gate:** built + **corrected to concept-noun overlap** vs the frozen anchor spec (F6). Gates elliptical bridges; explicit control exempt.
- **Validity gate: PASSED (F8).** `mobile`/synonym (0 concept-noun leak) genuinely MISSES under `baseline_strict`. The gap is real; building the fix is justified.
- **The fix (sub-turn fact nodes):** NOT built. Runs 3–4 (`facts_nolink`, `facts_link`) still pending (see F1). Measurement target: `mobile`/synonym on **`baseline_strict`** must go recall 0→1 with a non-null anchor_rank.
- **Runnable now:** `baseline`, `baseline_strict` (+ `explicit` control).
- **Latest numbers:** `scripts/data/midturn/results/probe_openai_gemini.json` (baseline) + `probe_strict.json` (baseline_strict).

---

## 2. Findings (newest first)

### F8 — Validity gate PASSED: the gap is genuine on the 0-leak seed under strict; infra is shared-object
**Date:** 2026-07-08 · **Severity:** high (this is the go/no-go for building the fix) · **Backend:** OpenAI LLM + Gemini embeddings

**Observation.** Baseline probe on the two cleanest seeds, both bridge styles elliptical:

| seed | mechanism | concept-leak | baseline (net ON) | baseline_strict (net OFF) | anchor reached via |
|---|---|---|---|---|---|
| mobile | synonym | **0** | recall=1, rank=**null** | **recall=0 (MISS)**, rank=null | back-fill only (net); nothing under strict |
| infra | elliptical | 2 | recall=1, rank=6 | recall=1, rank=5 | entity-overlap link on 2 shared nouns |

In both baseline (net-ON) rows the anchor is surfaced, but `mobile`'s `anchor_rank=null` means it was **never scored** by routing/selection/linking — it entered `referenced_turn_ids` only through the `completeness_check` back-fill. Turn off that net (`baseline_strict`) and `mobile` **misses outright** (recall=0). The bridge turn is still selected (`bridge_hit=1`) but no hop reaches the anchor — the doc's exact "bridge-selected-but-no-hop" failure.

**Why it matters.** This is a **clean, genuine gap** on a seed with **zero** anchor concept-noun leak (mobile/synonym) — not an artifact of a rigged convo (F6) nor of a masking safety-net (F7). It justifies building the fact-node fix and gives a precise measurement target: **`mobile`/synonym under `baseline_strict`, recall 0→1 with a non-null anchor_rank** (a non-null rank proves the fact *edge* reached the anchor, not the back-fill). `infra` (2 shared nouns) hits under strict via the entity-overlap link — the **shared-object sub-regime** (§6 threat #5); report it as such, do not count it as the hard case.

**What it changes.** GO on Phase 2 (build `LLMFactExtractor` + fact edges). Measure on `baseline_strict`, primary seed `mobile`/synonym; use `infra` as the shared-object contrast.

---

### F7 — `completeness_check` back-fill MASKS the routing/linking gap; `baseline_strict` is the only honest condition
**Date:** 2026-07-08 · **Severity:** high (reframes what "baseline passes" means, here and possibly system-wide)

**Observation.** On normal `baseline`, `mobile` scored `recall=1` but `anchor_rank=null` — the anchor is in the final Dose yet absent from `scored_turns`. The only path that produces this is the `completeness_check` recall-safety back-fill (`config.completeness_check=True`, `retriever._run_completeness`), which sweeps in missing turns *after* the scored cascade. With `completeness_check=False` (`baseline_strict`), `mobile` drops to `recall=0`.

**Why it matters.** A `baseline` "pass" does **not** imply the routing/linking machinery found the evidence — the brute-force net can carry it. Any recall number measured with the net ON conflates "the architecture reached it" with "the back-fill grabbed it." **The baseline-vs-treatment delta for this experiment must be measured on `baseline_strict`**, or a real fact-edge win is invisible (the net already returns recall=1 both ways). **Corollary (worth a separate check):** the README/convmem hard-ref baselines are measured with the net ON — some of that headline recall may be the completeness sweep, not the linking intelligence the architecture claims. Not investigated here, but flagged.

**What it changes.** All fix measurement uses `baseline_strict`. Consider a system-wide ablation of `completeness_check` on the main benchmarks to size how much recall the net (vs. routing/linking) is actually carrying.

---

### F6 — F4's "7-11 word leak" was ~80% conversational filler; real concept-noun leak is 0-2. Gate corrected.
**Date:** 2026-07-08 · **Severity:** high (F4's premise for "rigged baseline" was inflated) · **Supersedes the metric in:** F4

**Observation.** F4 measured `bridge∩anchor = 7-11` raw content words and concluded the elliptical bridges leaked the anchor's vocabulary, rigging the baseline to pass. But that raw metric counts conversational filler (`hey`, `thing`, `way`, `definitely`, `set`, `want`) as "leaks." Re-measured against the anchor's **concept nouns only** (the frozen `anchor_fact` + `anchor_entity` spec, not the LLM-worded anchor exchanges):

| seed | mechanism | F4 raw overlap | concept-noun leak | leaked concept words |
|---|---|---|---|---|
| infra | elliptical | 7 | 2 | `nightly`, `service` |
| datapipe | pronominal | 11 | 2 | `analytics`, `replica` |
| mobile | synonym | 6 | **0** | — |
| ml | tense_shift | 7 | 2 | `cache`, `prediction` |

**Why it matters.** The seeds were **never as rigged as F4 claimed** — the worst genuine leak is 2 concept nouns, and `mobile`/synonym leaks **zero**. F4's proposed fix (regenerate until raw overlap ≤ 2) is also unachievable *because* the raw metric counts filler — the generator kept hitting best=3-4 on filler words alone, never the concepts. The correct gate scores **concept-noun overlap vs the frozen spec** (deterministic, §7.2-compliant), and records both the concept-leak (gating) and raw-overlap (harness-continuity) numbers per bridge.

**What it changes.** `gen_midturn_convo.py` leak gate now gates on concept-noun overlap (`_concept_words` from the frozen spec; expanded filler stop-set); each convo carries a `leak_gate` block with `concept_leak`, `raw_overlap`, and a `sub_regime` label (`hard` vs `shared_object`). Seeds that can't clear the bar (elliptical/pronominal inherently reuse the referring noun) are labelled shared-object and reported, not tampered further (§6 threat #5).

---

### F5 — The baseline result is EMBEDDING-DEPENDENT: it flips hit→miss when we swap the embedding model
**Date:** 2026-07-02 · **Severity:** high (reframes the whole "does Syringe already handle it?" question)

**Observation.** The *exact same convo* (`infra/elliptical`, identical bridge, identical
leak) gives opposite baseline outcomes depending only on the embedding model:

| Backend | embedding dim | baseline recall | anchor rank | bridge_hit | bridge∩anchor |
|---|---|---|---|---|---|
| Gemini `gemini-embedding-001` | 3072 | **1 (HIT)** | 14 | 1 | 7 |
| Local `all-MiniLM-L6-v2` | 384 | **0 (MISS)** | None | 1 | 7 |

In both, the **bridge turn is selected** (`bridge_hit=1`) but under MiniLM the hop to the
anchor never happens — the anchor doesn't even score (`rank=None`). That is precisely the
doc's "bridge-selected-but-no-hop" failure mode.

**Why it matters.**
1. **"Syringe already handles it" is not a stable fact — it's contingent on the embedding
   space.** The earlier impression that the system copes with this cross-reference came from
   a Gemini run. On a different (smaller) embedding model the same case *fails*. So the
   cross-reference recovery is **fragile, not robust** — which is itself a gap worth
   reporting even before the fact-node fix.
2. **Root cause is threshold coupling.** Syringe forms inter-cluster reference links with a
   fixed cosine cutoff (`reference_link_threshold = 0.5`, `graph.py:_wire_reference_links`).
   That constant was tuned against Gemini's cosine distribution. MiniLM's 384-d cosines are
   distributed differently (typically lower/compressed for unrelated text, different scale
   for related text), so the bridge→anchor pair that cleared 0.5 under Gemini falls short
   under MiniLM and no edge forms. No edge → link-traversal has nothing to follow → miss.
3. **Validity guard for the delta.** Because thresholds are embedding-coupled, **absolute
   numbers are not comparable across backends.** The baseline-vs-treatment *delta* stays
   valid only when both runs use the *same* backend. The harness now documents this caveat
   inline (`_build_syringe` docstring). Do NOT compare a MiniLM baseline against a Gemini
   treatment, or vice versa.

**What it changes.** The gap can be demonstrated cleanly on the MiniLM backend (baseline
already misses), which is convenient. But we must caveat that a real deployment on Gemini
embeddings might already pass on *this* seed via the leak (F4) — so a fully honest write-up
reports the result *per backend* and treats "the threshold is hard-coded for one embedding
model" as a first-class finding in its own right.

---

### F4 — The "elliptical" bridges leak the anchor's vocabulary (bridge∩anchor = 7 words)
**Date:** 2026-07-01 / 2026-07-02 · **Severity:** high (a baseline HIT here is "for the wrong reason")

**Observation.** The Gemini-generated "elliptical" bridge for the `infra` seed says
*"set up the new **nightly job**"* while the anchor is the *"**nightly** password rotation …
under the infra-cron **service**."* The harness measures `bridge_anchor_overlap = 7` shared
content words (`nightly`, `service`, `job`, `production`, `set`, `want`, `way`) with
`query_anchor_overlap = 0`.

**Why it matters.** The experiment's entire validity rests on the bridge being *lexically
weak* (doc §1 "design trap", §6 threat #1). A 7-word overlap means the existing
**entity/keyword-overlap link** (`graph.py:355–357`, which force-clears the similarity bar
when turns share an entity) can bridge the turn *without any fact-level machinery*. So when
the Gemini baseline "passed" (F5, top row), it likely passed **for the wrong reason** — the
leak, not genuine cross-reference intelligence. This is the classic self-dealing risk the
doc's §7 anti-overfitting protocol warns about, but inverted: instead of rigging the fix to
win, the generator accidentally rigged the *baseline* to win.

**What it changes.**
- The convo generator needs tightening: the elliptical bridge must share **zero** anchor
  content nouns (the `synonym`/`conceptual` mechanisms are designed for this but even they
  are leaking). Consider a post-generation lexical-overlap gate that *rejects and
  regenerates* any bridge whose `bridge∩anchor` exceeds a small threshold (e.g. > 2 stop-
  filtered words).
- Until then, `bridge∩anchor` must be reported per seed so every pass/miss is explainable
  (the harness already logs it). A baseline hit on a high-overlap seed is not evidence the
  system solved cross-referencing.

---

### F3 — Gemini's own retry handler gives up too early on 429s
**Date:** 2026-07-02 · **Severity:** medium (fixed) · **File:** `syringe/llm/gemini.py`

**Observation.** `_call_with_retry` retried transient errors with backoff `2**i` over 4
attempts = **~7s total wait**. But Gemini 429s return `retryDelay: 31s`. So the handler
exhausted all attempts inside 7s and crashed the whole ingest on the first quota bump.

**Fix applied.** Handler now parses the server-advised delay (`retry in Ns` / `retryDelay`)
and waits that long (padded, capped at 65s), with 6 attempts. A momentary rate-limit no
longer kills a long multi-turn run.

**Why it matters.** This is a real robustness bug independent of the experiment — any
long-running Gemini eval (LoCoMo, etc.) would die on the first rate bump. Worth keeping
regardless of which backend the experiment ends up using.

---

### F2 — Gemini free-tier quota (5 req/min) cannot carry this experiment
**Date:** 2026-07-02 · **Severity:** high (blocker; resolved by switching backend)

**Observation.** Both provided Google keys are free-tier: `limit: 5, model:
gemini-2.5-flash` (5 requests/minute), plus a ~250 requests/day cap. A single 51-turn ingest
fires ~150 LLM calls (per-turn summary + Stage-A resolution + cluster resummary), and the
full 16-cycle sweep needs ~2,400 calls — roughly **10× the daily free cap**. On the second
key, every call started returning 429 within seconds (quota exhausted mid-run).

**Why it matters.** The experiment is not runnable end-to-end on free-tier Gemini, full
stop. This forced the backend decision.

**What it changes.** Switched to **Anthropic Claude Sonnet (LLM) + local MiniLM
(embeddings)** — the embedding side then has *no API rate limit at all*, and only the Claude
LLM calls hit a (much higher) quota. Also hardened two things so a future quota event is
survivable: the Gemini retry (F3) and the harness now **checkpoints results after every
cycle** and catches per-cycle errors, so a mid-sweep failure leaves partial data on disk
instead of losing everything.

---

### F1 — The fact-node seams exist but the machinery is empty (unwired)
**Date:** 2026-07-01 (verified against code) · **Severity:** informational (defines build scope)

**Observation.** The codebase already reserves the shape of the fix, but the working parts
are absent:

| Seam | State |
|---|---|
| `config.extract_facts_llm` | Declared (`config.py:80`) but **read nowhere** outside config — fully unwired. |
| `LLMExtractor` | Only a **docstring name** (`metadata.py:8`). No class implements it. Only `RegexExtractor` + `GLiNERExtractor` exist (entities/keyphrases, no facts). |
| `config.use_fact_links` | **Does not exist** on `SyringeConfig` at all. The harness references it and correctly reports the run as `pending-fix` via an unsupported-keys check. |
| `TurnNode.facts: List[str]` | Field **exists** (`types.py:116`), default empty — nothing populates it. |
| `build_enriched_key(..., facts=None)` | **Already accepts** `facts=` and folds them into the enriched-key string (`metadata.py:216–229`). |
| Per-fact embedding | **No field** on `TurnNode` for an individual fact vector (only the whole-turn `enriched_key_embedding`). |
| `_wire_reference_links` | Links only on turn-level embedding + entity overlap. **No fact↔fact / fact↔anchor edge pass.** |

**Why it matters.** Confirms the doc §6 "implementation reality check": only runs 1–2
(baseline + control) are runnable on the current code. Runs 3–4 both require building the
fix. But the build is *small and additive* because the seams are pre-cut:
- Run 3 (`facts_nolink`) ≈ implement a fact extractor + pass `facts=` into
  `build_enriched_key` at ingest (`graph.py:289`). A few lines once the extractor exists.
- Run 4 (`facts_link`) ≈ add a per-fact embedding field + a `use_fact_links` config flag +
  a fact-level edge pass in `_wire_reference_links`.

**What it changes.** Build order is: extractor → wire into ingest (run 3) → fact edges
(run 4), tests first (`tests/test_facts.py`). Nothing in the harness needs to change — it
already defines all four runs and detects unbuilt config keys.

---

## 3. Open questions / things still to resolve

- **RESOLVED (F6):** ~~Tighten the generator to eliminate the bridge leak~~ — leak gate
  built, corrected to concept-noun overlap, validated against the frozen spec.
- **RESOLVED (F8):** ~~Confirm baseline genuinely misses on a clean seed~~ — `mobile`/
  synonym misses under `baseline_strict`. Validity gate passed.
- **MOOT (backend changed):** ~~Should we re-tune `reference_link_threshold` for MiniLM~~
  / ~~is a MiniLM-based result credible~~ — superseded. The experiment now runs on OpenAI
  LLM + Gemini embeddings (Phase 0), not the Anthropic+MiniLM hybrid F2/F5 describe.
  F5's underlying point (the threshold is embedding-coupled) still stands as a general
  finding, just not the active backend risk.
- **Does the gap hold across all four failure mechanisms + `datapipe`/`ml`** on the new
  backend? Only `mobile` + `infra` have been probed so far (F8). Need `datapipe`
  (pronominal), `ml` (tense_shift) re-run before trusting the pattern generalizes.
- **New (Phase 2 scope):** does `facts_nolink` (Run 3, enriched-key text only, no edges)
  already move `mobile` off recall=0, or does it need the fact **edge** (Run 4)? This is
  the ablation the whole doc's honesty rests on (§5) — don't skip Run 3 to save time.
- **New:** generate the held-out `oncall` seed (conceptual mechanism) — still never
  generated, must stay uninspected until the final run (§7.4).
- **New:** `.gitignore` has a blanket `data/` rule that currently ignores
  `scripts/data/midturn/**` — so the "frozen, committed" convo JSONs the doc's protocol
  requires (§7.2) are NOT actually in git history yet. Needs an explicit un-ignore or a
  `-f` add before the convos are truly frozen/shareable.